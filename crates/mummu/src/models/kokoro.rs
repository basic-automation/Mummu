//! Kokoro-82M text-to-speech (`StyleTTS2` + iSTFTNet).
//!
//! Input: phoneme token ids (Kokoro's 178-symbol vocab, **without** the two
//! `0` pads: [`Kokoro::synth`] adds them), a 256-float voice style row
//! (`ref_s`; its first half drives the decoder, the second the prosody
//! predictor) and a speed. Output: 24 kHz mono PCM plus the per-token frame
//! durations (one frame = 600 samples = 25 ms at 1×, pads included).
//!
//! The network is three graphs of the shared blocks, built by
//! [`crate::onboard::speech`] off a converted Kokoro-82M: its file of experts
//! ([`crate::onboard::voice`]; the official `kokoro-v1_0.pth` is dense and is
//! not loaded), after `hexgrad/kokoro`'s `KModel.forward_with_tokens`; they
//! run, and are tuned, like any graph.
//! What is here is what surrounds them: the inputs and their checks, the
//! host's excitation between them, windows for streaming, the output stage,
//! the sample they are tuned on, and a bounded cache of finished audio, so a
//! fixed phrase (a greeting, an announcement) is synthesized once and then
//! replayed. Batch size is 1.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::{Device, Tensor, TensorData};

use crate::audio::source::{Rng, harmonics};
use crate::onboard::speech::{Facts, Speaker};
use crate::onboard::Graph;
use crate::onboard::knobs::{Sampled, Tuner};

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Floats per voice style row.
pub const STYLE_DIM: usize = 256;
/// Output samples per duration frame (2 × 10 × 6 × 5).
pub const SAMPLES_PER_FRAME: usize = 600;
/// Most token ids per call, pads included (the text encoder's position table).
pub const MAX_TOKENS: usize = 512;

const STYLE_HALF: usize = 128;
/// Samples per pitch frame (two per duration frame): 10 × 6 × 5.
const UPSAMPLE: usize = 300;

/// What `kokoro-v1_0.pth` leaves to its `config.json`.
const FACTS: Facts = Facts {
    text: "albert",
    text_layers: 12,
    text_heads: 12,
    stages: &[[10, 5, 6, 3], [6, 3, 1, 0]],
    dilations: &[1, 3, 5],
    n_fft: 20,
    hop: 5,
};

/// Errors from loading or running Kokoro.
#[derive(Debug, thiserror::Error)]
pub enum KokoroError {
    #[error("kokoro weights: {0}")]
    Weights(String),
    #[error("kokoro input: {0}")]
    Input(String),
    #[error("kokoro readback: {0}")]
    Readback(String),
}

type Res<T> = Result<T, KokoroError>;

/// One synthesis result.
#[derive(Clone)]
pub struct Speech {
    /// 24 kHz mono samples (`durations.sum() * 600`).
    pub pcm: Vec<f32>,
    /// Frames per input token, pads included (`ids.len() + 2` entries).
    pub durations: Vec<u32>,
}

/// Context steps on each side of a [`Kokoro::synth_stream`] window.
pub const STREAM_MARGIN: usize = 32;

/// Most finished audio one model keeps for replay: at 24 kHz mono f32 this
/// is about three minutes of phrases, and the least recently replayed go
/// first. In memory only, on purpose: what was said is not written to disk,
/// and a new model (or a restart) starts with an empty cache rather than
/// audio another model's settings made.
const AUDIO_CACHE_BYTES: usize = 16 << 20;

/// Everything about one [`Kokoro::synth`] call that can change its audio,
/// besides the model itself (the cache lives in one model, so a different
/// model has a different cache) and its tuned settings (changing those
/// clears the cache: [`Kokoro::poll_tune`], [`Kokoro::set_post_processing`]).
/// The style row is kept whole, by bits, rather than hashed: a voice is
/// 256 floats, and a collision would replay the wrong voice.
#[derive(Clone, PartialEq)]
struct PhraseKey {
    ids: Vec<u32>,
    style: Vec<u32>,
    speed: u32,
    noise_seed: Option<u64>,
    post: bool,
}

impl PhraseKey {
    fn bytes(&self) -> usize {
        (self.ids.len() + self.style.len()) * 4
    }
}

struct Phrase {
    key: PhraseKey,
    speech: Speech,
}

impl Phrase {
    fn bytes(&self) -> usize {
        self.key.bytes() + (self.speech.pcm.len() + self.speech.durations.len()) * 4
    }
}

/// Finished phrases, least recently replayed first, bounded by bytes.
struct PhraseCache {
    cap: usize,
    bytes: usize,
    phrases: Vec<Phrase>,
}

impl PhraseCache {
    fn new(cap: usize) -> Self {
        Self { cap, bytes: 0, phrases: Vec::new() }
    }

    fn get(&mut self, key: &PhraseKey) -> Option<Speech> {
        let at = self.phrases.iter().position(|p| &p.key == key)?;
        let phrase = self.phrases.remove(at);
        let speech = phrase.speech.clone();
        self.phrases.push(phrase);
        Some(speech)
    }

    fn put(&mut self, key: PhraseKey, speech: &Speech) {
        if let Some(at) = self.phrases.iter().position(|p| p.key == key) {
            self.bytes -= self.phrases.remove(at).bytes();
        }
        let phrase = Phrase { key, speech: speech.clone() };
        if phrase.bytes() > self.cap {
            return;
        }
        self.bytes += phrase.bytes();
        self.phrases.push(phrase);
        while self.bytes > self.cap {
            self.bytes -= self.phrases.remove(0).bytes();
        }
    }

    fn clear(&mut self) {
        self.phrases.clear();
        self.bytes = 0;
    }
}

/// A sentence through everything before the vocoder ([`Kokoro::prepare`]):
/// hand it to [`Kokoro::vocode`]. Lets a caller overlap the next sentence's
/// front end with this one's vocoder.
pub struct Prepared {
    /// Decoder features `[1, c, 2 frames]`.
    x: Tensor<3>,
    f0: Vec<f32>,
    /// Predicted energy, one a pitch frame.
    energy: Vec<f32>,
    durations: Vec<u32>,
    voice: Tensor<3>,
    t_dur: f64,
    t_pros: f64,
}

impl Prepared {
    /// Frames per input token, pads included.
    #[must_use]
    pub fn durations(&self) -> &[u32] {
        &self.durations
    }
}

/// Where the time went in one [`Kokoro::synth_timed`] call (seconds).
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    /// Text encoder + duration encoder + duration head, to the duration readback.
    pub durations: f64,
    /// F0/energy, text encoder, decoder blocks, to the F0 readback.
    pub prosody: f64,
    /// Vocoder, to the PCM readback.
    pub vocoder: f64,
}

/// A loaded Kokoro-82M.
pub struct Kokoro {
    net: Speaker,
    device: Device,
    /// [`crate::auto::file_id`] of the weights.
    id: String,
    /// Output stage ([`crate::audio::post`]) on: loudness and limiter.
    post: bool,
    /// Whether [`crate::auto::tune`] finished or is deferred to
    /// [`crate::init`]'s background tune (see [`Kokoro::poll_tune`]). Picks
    /// timed on a busy machine are deferred too, though they serve as they
    /// are: they are gone over again in a quiet moment.
    tuned: crate::auto::Tuned,
    /// Where it was loaded from, to queue that redo.
    path: std::path::PathBuf,
    /// When [`Self::poll_tune`] last looked for a quiet moment.
    looked: Option<std::time::Instant>,
    /// Finished phrases for replay ([`Self::synth`]).
    phrases: Mutex<PhraseCache>,
    /// Replay finished phrases ([`Self::set_audio_cache`]).
    audio_cache: bool,
    /// A tune is running on this model: its sample sentences are synthesized
    /// under settings that are still being chosen, so they neither replay
    /// nor are kept.
    tuning: AtomicBool,
}

/// What the lines of `kokoro-sample-ids.txt` say, in order.
/// Rows of `eval-speech.tsv` added to the tuning sample.
const HARD_SAMPLE: [usize; 6] = [1, 11, 18, 22, 32, 40];

pub const SAMPLE_TEXT: [&str; 6] = [
    "Your package was sent to the front porch this afternoon.",
    "Remind me to call the dentist before lunch on Friday.",
    "The meeting with the design team moved to half past three.",
    "Battery is low, so I turned on power saving for you.",
    "Three new messages came while you were driving home.",
    "Your package.",
];

impl Sampled<3> for Kokoro {
    fn weights_id(&self) -> String {
        format!("kokoro-{}-{}", crate::auto::AUDIO_JUDGE, self.id)
    }

    /// Five short assistant-style sentences and one two-word one (short
    /// utterances are where pauses weigh most), then the hard ones, each
    /// with the `af_heart` style row its length takes in use: the row decides
    /// how loud a short sentence is, and so what a lossy setting does to it.
    fn sample(&self) -> Result<crate::auto::Output, String> {
        let styles: Vec<f32> = include_bytes!("kokoro-sample-style.f32")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut styles = styles.chunks_exact(STYLE_DIM);
        let mut say = |ids: &str| {
            let ids: Vec<u32> = ids.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            let style = styles.next().ok_or("a sample line without its style row")?;
            self.synth(&ids, style, 1.0, None).map(|s| s.pcm).map_err(|e| e.to_string())
        };
        let mut clips = Vec::new();
        let mut texts: Vec<String> = SAMPLE_TEXT.iter().map(|t| (*t).to_string()).collect();
        for line in include_str!("kokoro-sample-ids.txt").lines() {
            clips.push(say(line)?);
        }
        // Plus hard items from the speech eval set (minimal pairs, a
        // tongue-twister, rare names, numbers, near-homophones, a consonant
        // cluster): the easy sentences alone let lossy settings through.
        let hard: Vec<(&str, &str)> = include_str!("../eval-speech.tsv")
            .lines()
            .filter_map(|l| l.split_once('\t'))
            .collect();
        for i in HARD_SAMPLE {
            let (text, ids) = hard[i];
            clips.push(say(ids)?);
            texts.push(text.to_string());
        }
        Ok(crate::auto::Output::Clips { clips, texts, rate: SAMPLE_RATE })
    }

    fn graphs(&self) -> [&Graph; 3] {
        [&self.net.durations, &self.net.prosody, &self.net.vocoder]
    }

    fn graphs_mut(&mut self) -> [&mut Graph; 3] {
        [&mut self.net.durations, &mut self.net.prosody, &mut self.net.vocoder]
    }
}

fn readback<const D: usize>(t: Tensor<D>) -> Res<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| KokoroError::Readback(format!("{e:?}")))
}

impl Kokoro {
    /// Load a converted Kokoro-82M v1.0: its file of experts (a GGUF, or a
    /// directory holding one), the only form it loads from. It never waits
    /// for a tune: with none known it runs on safe defaults while one goes on
    /// in the background ([`Self::poll_tune`] switches over;
    /// [`crate::init::tuning_first`] waits instead).
    ///
    /// # Errors
    ///
    /// When the file can't be read, is dense (no experts), or a tensor is
    /// missing or mis-shaped.
    pub fn load(pth: &Path, device: &Device) -> Res<Self> {
        let bad = |e: String| KokoroError::Weights(format!("{}: {e}", pth.display()));
        let file = model_file(pth).map_err(bad)?;
        let mut net = Speaker::open(&file, &FACTS, device).map_err(bad)?;
        for g in [&mut net.durations, &mut net.prosody] {
            (g.pool, g.host) = (std::sync::Arc::clone(&net.vocoder.pool), std::sync::Arc::clone(&net.vocoder.host));
        }
        let mut m = Self {
            net,
            device: device.clone(),
            id: crate::auto::file_id(&file),
            post: true,
            tuned: crate::auto::Tuned::Done,
            path: pth.into(),
            looked: None,
            phrases: Mutex::new(PhraseCache::new(AUDIO_CACHE_BYTES)),
            audio_cache: true,
            tuning: AtomicBool::new(true),
        };
        let cpu = crate::backend::is_flex(device);
        if cpu && !crate::auto::in_background() {
            crate::init::behind(crate::init::InitModel::Kokoro(pth.into()));
        }
        let tuned = {
            let mut tuner = Tuner::<_, 3>(&mut m);
            let tune = crate::auto::ToTune::sample(&mut tuner, cpu, true);
            crate::auto::tune_one(tune)
        }.map(crate::auto::TuneOutcome::into_sample).map_err(KokoroError::Input);
        m.tuning.store(false, Ordering::Relaxed);
        m.tuned = tuned?;
        if cpu && m.busy_picks() {
            m.tuned = crate::auto::Tuned::Deferred;
        }
        Ok(m)
    }

    /// Its picks were timed on a busy machine and auto is on: they serve,
    /// and are gone over again while idle.
    fn busy_picks(&self) -> bool {
        !std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") && crate::auto::busy_picks(&self.weights_id())
    }

    /// When this model was loaded while [`crate::init`] was still tuning
    /// its weights (it runs on safe defaults meanwhile) and that tune has
    /// now finished, switch to the tuned settings (all from the cache, no
    /// sample runs) and return `true`. Picks timed on a busy machine join
    /// the same list: in a quiet moment between utterances this queues
    /// their redo in the background (looking once a minute, as a served
    /// graph's idle races do), and switches when it lands. Cheap
    /// otherwise: call it between utterances.
    ///
    /// # Errors
    /// Applying the cached tune fails.
    pub fn poll_tune(&mut self) -> Res<bool> {
        if self.tuned == crate::auto::Tuned::Done {
            return Ok(false);
        }
        let cpu = crate::backend::is_flex(&self.device);
        let id = self.weights_id();
        if crate::auto::tune_ready(&id) {
            crate::auto::tune_seen(&id);
            // The settings are about to change: audio the old ones made goes,
            // and the tune's sample sentences neither replay nor are kept.
            self.clear_audio_cache();
            self.tuning.store(true, Ordering::Relaxed);
            let tuned = {
                let mut tuner = Tuner::<_, 3>(self);
                let tune = crate::auto::ToTune::sample(&mut tuner, cpu, true);
                crate::auto::tune_one(tune)
            }.map(crate::auto::TuneOutcome::into_sample).map_err(KokoroError::Input);
            self.tuning.store(false, Ordering::Relaxed);
            self.tuned = tuned?;
            if cpu && self.busy_picks() {
                // Timed busy again: still to be gone over, in a quieter one.
                self.tuned = crate::auto::Tuned::Deferred;
            }
            return Ok(true);
        }
        if !cpu || crate::auto::background_pending(&id) || !self.busy_picks() {
            // A redo another copy of these weights landed is taken up even
            // though its landing was seen there.
            if cpu && !crate::auto::background_pending(&id) && crate::auto::tune_cached(&id) && !self.busy_picks() {
                // The settings are about to change: as above.
                self.clear_audio_cache();
                self.tuning.store(true, Ordering::Relaxed);
                let tuned = {
                    let mut tuner = Tuner::<_, 3>(self);
                    let tune = crate::auto::ToTune::sample(&mut tuner, cpu, true);
                    crate::auto::tune_one(tune)
                }.map(crate::auto::TuneOutcome::into_sample).map_err(KokoroError::Input);
                self.tuning.store(false, Ordering::Relaxed);
                self.tuned = tuned?;
                return Ok(self.tuned == crate::auto::Tuned::Done);
            }
            return Ok(false);
        }
        if self.looked.is_some_and(|t| t.elapsed().as_secs() < 60) {
            return Ok(false);
        }
        self.looked = Some(std::time::Instant::now());
        if crate::auto::quiet_now() {
            crate::init::behind(crate::init::InitModel::Kokoro(self.path.clone()));
        }
        Ok(false)
    }

    /// Is this model on its tuned settings (not [`crate::init`]'s
    /// interim defaults)?
    #[must_use]
    pub fn is_tuned(&self) -> bool {
        self.tuned == crate::auto::Tuned::Done
    }

    /// Load for [`crate::init`]'s background tune: tunes on the caller's
    /// (slow, low-priority) thread and pool.
    pub(crate) fn load_for_tune(pth: &Path, pool: std::sync::Arc<rayon::ThreadPool>) -> Res<()> {
        crate::auto::with_background_pool(pool, || Self::load(pth, &crate::backend::cpu_device())).map(drop)
    }

    /// The weights id [`crate::auto`] tunes `pth` under, without loading it:
    /// that of the file it resolves to ([`model_file`]), so a directory whose
    /// file is replaced does not keep the old file's tune (int8 ranges and
    /// statistics taken in another unit order).
    pub(crate) fn weights_id_of(pth: &Path) -> String {
        let file = model_file(pth).unwrap_or_else(|_| pth.to_path_buf());
        format!("kokoro-{}-{}", crate::auto::AUDIO_JUDGE, crate::auto::file_id(&file))
    }

    /// The style row Kokoro uses for `n_tokens` phonemes (pads excluded) from
    /// a voice pack of `rows × 256` floats.
    #[must_use]
    pub fn style_row(voice: &[f32], n_tokens: usize) -> &[f32] {
        let rows = voice.len() / STYLE_DIM;
        let r = n_tokens.min(rows).saturating_sub(1);
        &voice[r * STYLE_DIM..(r + 1) * STYLE_DIM]
    }

    /// Synthesize `ids` (phoneme tokens, no pads) with `style` (256 floats).
    /// `noise_seed: None` turns the vocoder's excitation noise off (the parity
    /// configuration); `Some(seed)` matches upstream's noisy source.
    ///
    /// A phrase this model has already finished under the same voice, speed,
    /// seed and settings is replayed from its audio cache instead of being
    /// synthesized again, so greetings and other fixed texts cost a copy.
    /// The cache is bounded and least-recently-replayed phrases go first
    /// ([`Self::set_audio_cache`] turns it off); [`Self::synth_timed`] and
    /// [`Self::synth_stream`] always synthesize.
    ///
    /// # Errors
    ///
    /// On a bad input size or a failed device readback.
    pub fn synth(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<Speech> {
        // The diagnostic hooks change what a forward computes without
        // changing any input here, so a phrase finished under one must not
        // answer for the other: while either is on, nothing is replayed or
        // kept. The same goes for a tune's sample sentences.
        let caching = self.audio_cache
            && !self.tuning.load(Ordering::Relaxed)
            && !crate::nn::moe::experts_only()
            && !crate::nn::refarith::enabled()
            && !crate::nn::refarith::perturbation_active();
        if !caching {
            return self.synth_timed(ids, style, speed, noise_seed).map(|(s, _)| s);
        }
        let key = PhraseKey {
            ids: ids.to_vec(),
            style: style.iter().map(|v| v.to_bits()).collect(),
            speed: speed.to_bits(),
            noise_seed,
            post: self.post,
        };
        if let Some(speech) = self.phrase_cache().get(&key) {
            return Ok(speech);
        }
        let speech = self.synth_timed(ids, style, speed, noise_seed).map(|(s, _)| s)?;
        self.phrase_cache().put(key, &speech);
        Ok(speech)
    }

    fn phrase_cache(&self) -> std::sync::MutexGuard<'_, PhraseCache> {
        self.phrases.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Keep finished phrases for replay, or not: turning it off also drops
    /// what is kept. On by default. A benchmark that repeats a phrase to
    /// time synthesis wants it off (or [`Self::synth_timed`], which never
    /// replays).
    pub fn set_audio_cache(&mut self, on: bool) {
        self.audio_cache = on;
        if !on {
            self.clear_audio_cache();
        }
    }

    /// Drop every finished phrase kept for replay. Changing the voice or
    /// the speed needs no call: those are part of what a phrase is kept
    /// under, so the old audio is simply not replayed for the new ones.
    pub fn clear_audio_cache(&self) {
        self.phrase_cache().clear();
    }

    fn up(&self, shape: [usize; 3], v: Vec<f32>) -> Tensor<3> {
        Tensor::from_data(TensorData::new(v, shape), (&self.device, crate::backend::float_dtype(&self.device)))
    }

    /// The front end alone: durations, prosody, decoder.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn prepare(&self, ids: &[u32], style: &[f32], speed: f32) -> Res<Prepared> {
        if style.len() != STYLE_DIM {
            return Err(KokoroError::Input(format!("style has {} floats, want {STYLE_DIM}", style.len())));
        }
        let n = ids.len() + 2;
        if n > MAX_TOKENS {
            return Err(KokoroError::Input(format!("{n} tokens > {MAX_TOKENS}")));
        }
        if !(speed.is_finite() && speed > 0.0) {
            return Err(KokoroError::Input(format!("speed {speed}")));
        }
        if let Some(i) = ids.iter().find(|&&i| i32::try_from(i).is_err()) {
            return Err(KokoroError::Input(format!("token {i}")));
        }
        let ids: Vec<u32> = std::iter::once(0).chain(ids.iter().copied()).chain([0]).collect();
        let (voice, manner) = style.split_at(STYLE_HALF);
        let [voice, manner] = [voice, manner].map(|s| self.up([1, 1, s.len()], s.to_vec()));
        let t0 = std::time::Instant::now();
        let out = self.net.durations.run_all(&ids, &[manner.clone(), self.up([1, 1, 1], vec![speed])], &self.device);
        let [tokens, counts]: [Tensor<3>; 2] = out.try_into().map_err(|_| KokoroError::Readback("durations".into()))?;
        // The graph already rounded lengths to counts (its `Counts` step);
        // the host only reads them back for the report.
        let durations = crate::nn::expand::counts(&readback(counts.clone())?);
        let t1 = std::time::Instant::now();
        let out = self.net.prosody.run_all(&ids, &[tokens, counts, manner, voice.clone()], &self.device);
        let [x, f0, energy]: [Tensor<3>; 3] = out.try_into().map_err(|_| KokoroError::Readback("prosody".into()))?;
        let (f0, energy) = (readback(f0)?, readback(energy)?);
        Ok(Prepared { x, f0, energy, durations, voice, t_dur: (t1 - t0).as_secs_f64(), t_pros: t1.elapsed().as_secs_f64() })
    }

    /// The excitation of a whole sentence.
    fn excitation(&self, p: &Prepared, noise_seed: Option<u64>) -> Vec<f32> {
        let mut rng = noise_seed.map(Rng::new);
        harmonics(&p.f0, (&self.net.mix.0, self.net.mix.1), SAMPLE_RATE, UPSAMPLE, rng.as_mut())
    }

    /// Steps `at` of a sentence through the vocoder.
    fn samples(&self, p: &Prepared, excitation: &[f32], at: std::ops::Range<usize>) -> Res<Vec<f32>> {
        let source = excitation[at.start * UPSAMPLE..at.end * UPSAMPLE].to_vec();
        let energy = p.energy[at.start.min(p.energy.len())..at.end.min(p.energy.len())].to_vec();
        let side = [
            p.x.clone().narrow(2, at.start, at.len()),
            p.voice.clone(),
            self.up([1, 1, source.len()], source),
            self.up([1, 1, energy.len()], energy),
        ];
        readback(self.net.vocoder.run_all(&[], &side, &self.device).remove(0))
    }

    /// The vocoder on a [`Self::prepare`]d sentence; with [`Self::prepare`]
    /// equal to [`Self::synth`].
    ///
    /// # Errors
    ///
    /// A device readback fails.
    pub fn vocode(&self, p: Prepared, noise_seed: Option<u64>) -> Res<Speech> {
        let pcm = self.samples(&p, &self.excitation(&p, noise_seed), 0..p.x.dims()[2])?;
        debug_assert_eq!(pcm.len(), p.durations.iter().map(|&d| d as usize).sum::<usize>() * SAMPLES_PER_FRAME);
        Ok(Speech { pcm: self.post_process(pcm), durations: p.durations })
    }

    /// [`Self::synth`] with a per-stage time split.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn synth_timed(&self, ids: &[u32], style: &[f32], speed: f32, noise_seed: Option<u64>) -> Res<(Speech, Timings)> {
        let p = self.prepare(ids, style, speed)?;
        let (durations, prosody, t) = (p.t_dur, p.t_pros, std::time::Instant::now());
        let speech = self.vocode(p, noise_seed)?;
        Ok((speech, Timings { durations, prosody, vocoder: t.elapsed().as_secs_f64() }))
    }

    /// [`Self::synth`], handing PCM to `sink` as the vocoder produces it, so
    /// playback can start after the first chunk instead of the whole
    /// sentence. The vocoder runs on windows of decoder steps (300 samples
    /// each): the first `first` steps, then doubling up to 512, each with
    /// [`STREAM_MARGIN`] steps of context on both sides that are cropped.
    /// The harmonic source is built once for the whole sentence, so phases
    /// and noise match [`Self::synth`]. Audio differs from it only through
    /// the vocoder's instance norms (AdaIN), which see a window instead of
    /// the sentence: **not parity-clean**. On the golden set a 40–400-step
    /// first window gives SNR 4–11 dB, spectral convergence 0.16–0.26 against
    /// the reference (`tests/parity_kokoro.rs`, `MUMMU_KOKORO_STREAM`); with
    /// a window covering the sentence the output equals [`Self::synth`].
    /// Experimental.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn synth_stream(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
        first: usize,
        mut sink: impl FnMut(&[f32]) + Send,
    ) -> Res<(Speech, Timings)> {
        let f = self.prepare(ids, style, speed)?;
        let t2 = std::time::Instant::now();
        let har = self.excitation(&f, noise_seed);
        let steps = f.x.dims()[2];
        let mut pcm = Vec::with_capacity(steps * UPSAMPLE);
        let cfg = self.post_config();
        let mut post = (!cfg.is_empty()).then(|| crate::audio::post::Post::new(&cfg, SAMPLE_RATE));
        let mut ready = Vec::new();
        for w in crate::nn::stream::windows(steps, first, 512, STREAM_MARGIN) {
            let (from, a, b) = (w.ctx.start, w.keep.start, w.keep.end);
            let y = self.samples(&f, &har, w.ctx)?;
            let chunk = &y[(a - from) * UPSAMPLE..(b - from) * UPSAMPLE];
            let chunk = match &mut post {
                Some(p) => {
                    ready.clear();
                    p.push(chunk, &mut ready);
                    if b >= steps {
                        p.finish(&mut ready);
                    }
                    &ready[..]
                }
                None => chunk,
            };
            if !chunk.is_empty() {
                sink(chunk);
                pcm.extend_from_slice(chunk);
            }
        }
        let tm = Timings { durations: f.t_dur, prosody: f.t_pros, vocoder: t2.elapsed().as_secs_f64() };
        Ok((Speech { pcm, durations: f.durations }, tm))
    }

    /// The device this model lives on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }
}

impl Kokoro {
    /// Turn the output stage off (raw vocoder output, as the reference
    /// implementation produces it: what parity tests compare) or back on.
    /// A change drops the finished phrases kept for replay: they were made
    /// under the other setting.
    pub fn set_post_processing(&mut self, on: bool) {
        if self.post != on {
            self.post = on;
            self.clear_audio_cache();
        }
    }

    /// The output stage in use: loudness and limiter on every output (the
    /// vocoder alone is about −30 dBFS).
    fn post_config(&self) -> crate::audio::post::Config {
        use crate::audio::post::Config;
        if self.post { Config::level() } else { Config::default() }
    }

    fn post_process(&self, pcm: Vec<f32>) -> Vec<f32> {
        let cfg = self.post_config();
        if cfg.is_empty() { pcm } else { crate::audio::post::process(&cfg, &pcm, SAMPLE_RATE) }
    }
}

/// The model file at `path`: itself, or the one `.gguf` in the directory.
pub(crate) fn model_file(path: &Path) -> Result<std::path::PathBuf, String> {
    if !path.is_dir() {
        return Ok(path.to_path_buf());
    }
    let mut found: Vec<_> = std::fs::read_dir(path)
        .map_err(|e| e.to_string())?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "gguf"))
        .collect();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err("no .gguf in the directory".into()),
        n => Err(format!("{n} .gguf files in the directory: which is the model?")),
    }
}

/// Read a Tang/kokoro-onnx voice pack: little-endian `f32`, `rows × 256`.
///
/// # Errors
///
/// When the file can't be read or isn't a whole number of rows.
pub fn read_voice(path: &Path) -> Res<Vec<f32>> {
    let b =
        std::fs::read(path).map_err(|e| KokoroError::Input(format!("{}: {e}", path.display())))?;
    if b.is_empty() || b.len() % (STYLE_DIM * 4) != 0 {
        return Err(KokoroError::Input(format!(
            "{}: {} bytes is not rows × 256 f32",
            path.display(),
            b.len()
        )));
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn style_row_clamps() {
        let v: Vec<f32> = (0..3 * STYLE_DIM).map(|i| (i / STYLE_DIM) as f32).collect();
        assert_eq!(Kokoro::style_row(&v, 1)[0], 0.0);
        assert_eq!(Kokoro::style_row(&v, 2)[0], 1.0);
        assert_eq!(Kokoro::style_row(&v, 99)[0], 2.0);
    }

    fn phrase_key(ids: &[u32], style: &[f32], speed: f32, noise_seed: Option<u64>, post: bool) -> PhraseKey {
        PhraseKey { ids: ids.to_vec(), style: style.iter().map(|v| v.to_bits()).collect(), speed: speed.to_bits(), noise_seed, post }
    }

    #[test]
    fn a_repeated_phrase_replays_without_synthesis() {
        let style = [0.5f32; STYLE_DIM];
        let key = phrase_key(&[10, 20, 30], &style, 1.0, Some(7), true);
        let mut cache = PhraseCache::new(AUDIO_CACHE_BYTES);
        let mut syntheses = 0;
        for _ in 0..3 {
            if cache.get(&key).is_none() {
                syntheses += 1;
                cache.put(key.clone(), &Speech { pcm: vec![0.25; 600], durations: vec![1, 1, 1, 1, 1] });
            }
        }
        assert_eq!(syntheses, 1, "the phrase is synthesized once, then replayed");
        let replayed = cache.get(&key).expect("kept");
        assert_eq!(replayed.pcm, vec![0.25; 600]);
        assert_eq!(replayed.durations, vec![1, 1, 1, 1, 1]);
        // Another voice, speed, seed or output setting is another phrase:
        // none of them replays this audio.
        let mut other_voice = style;
        other_voice[0] = 0.75;
        for other in [
            phrase_key(&[10, 20, 30], &other_voice, 1.0, Some(7), true),
            phrase_key(&[10, 20, 30], &style, 1.25, Some(7), true),
            phrase_key(&[10, 20, 30], &style, 1.0, Some(8), true),
            phrase_key(&[10, 20, 30], &style, 1.0, None, true),
            phrase_key(&[10, 20, 30], &style, 1.0, Some(7), false),
            phrase_key(&[10, 20], &style, 1.0, Some(7), true),
        ] {
            assert!(cache.get(&other).is_none(), "changed input must not replay");
        }
        cache.clear();
        assert!(cache.get(&key).is_none(), "cleared, as when the settings change");
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn the_phrase_cache_is_bounded_and_keeps_the_recent() {
        // Room for two phrases of 100 samples beside their keys, not three.
        let speech = Speech { pcm: vec![0.0; 100], durations: vec![1] };
        let key = |id: u32| phrase_key(&[id], &[0.0; 4], 1.0, None, true);
        let one = Phrase { key: key(1), speech: speech.clone() }.bytes();
        let mut cache = PhraseCache::new(one * 2);
        cache.put(key(1), &speech);
        cache.put(key(2), &speech);
        assert!(cache.get(&key(1)).is_some(), "replayed, so it is the recent one");
        cache.put(key(3), &speech);
        assert!(cache.bytes <= one * 2, "never over its bound");
        assert!(cache.get(&key(2)).is_none(), "the least recently replayed went first");
        assert!(cache.get(&key(1)).is_some() && cache.get(&key(3)).is_some());
        // Replacing a phrase does not count it twice, and one too large for
        // the whole cache is not kept at the others' expense.
        cache.put(key(3), &speech);
        assert_eq!(cache.bytes, one * 2);
        cache.put(key(4), &Speech { pcm: vec![0.0; 10_000], durations: vec![1] });
        assert!(cache.get(&key(4)).is_none(), "oversize is not kept");
        assert!(cache.get(&key(1)).is_some(), "and evicts nothing");
    }
}
