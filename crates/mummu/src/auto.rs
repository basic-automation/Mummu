//! **Automatic per-model optimisation.** A model describes itself through
//! [`AutoModel`] (a sample input, its quantisable layers, where its pool
//! goes); [`tune_one`] then picks and caches, per (weights, machine):
//!
//! - the worker count and CPU pinning (fastest CPUs first, timed on the
//!   sample),
//! - int8 calibration for every [`QuantSite`] (per-channel activation maxima
//!   recorded on the sample, used for SmoothQuant migration),
//! - every [`Knob`] ([`tune_knobs`]): lossy shortcuts (frame gating, conv
//!   channel experts, LSTM pruning, MoE top-k, …) and lossless placements
//!   (prefetch, hot staging, …), each at the most aggressive setting whose
//!   sample output stays [`Output::acceptable`] against full precision and
//!   that is measurably faster, timed back-to-back with the incumbent.
//!
//! What a language model's choices lose, here and in the captured step and
//! speculation, comes out of one budget: [`crate::ledger`].
//!
//! Results live in [`crate::persist`], so the first load pays for the tune
//! and later loads read it. New models get every rule here by implementing
//! the trait; a rule added here reaches every model that implements it.

use crate::flex::switches::judged;
use crate::ledger::{self, Ledger};
use std::sync::Arc;

/// A layer that can run in int8 after calibration.
pub trait QuantSite: Send {
    /// Start recording per-input-channel `max |x|`.
    fn begin_calibration(&mut self);
    /// Stop recording (or install `amax` from a cache) and switch int8 on.
    ///
    /// # Errors
    /// The layer can't be quantised.
    fn quantise(&mut self, amax: Option<Vec<f32>>) -> Result<(), String>;
    /// [`Self::quantise`], with the packed int8 form kept on disk under
    /// `key` (weights identity + site, from [`tune`]): a later load reads
    /// the layout back instead of rebuilding it from the float weights.
    /// The default keeps nothing.
    ///
    /// # Errors
    /// The layer can't be quantised.
    fn quantise_packed(&mut self, amax: Option<Vec<f32>>, key: Option<&str>) -> Result<(), String> {
        let _ = key;
        self.quantise(amax)
    }
    /// The calibration in use.
    fn calibration(&self) -> Option<Vec<f32>>;
    /// Can the layer take `amax`, which comes from a file?
    fn fits(&self, _amax: &[f32]) -> bool {
        true
    }
    /// Back to full precision (keeps the calibration).
    fn release(&mut self);
    /// The choices are made: let go of what the form in use does not read,
    /// where it can be had again.
    fn settle(&mut self) {}
}

/// A model's sample output, by kind: decides how [`tune`] judges whether an
/// optimisation kept the output good (not closeness to any reference: each
/// kind's measure is what a listener / reader would notice).
#[derive(Debug, Clone)]
pub enum Output {
    /// Mono audio at `rate` Hz, optionally of speech meant to say `text`;
    /// judged as one [`Self::Clips`] item.
    Audio { pcm: Vec<f32>, rate: u32, text: Option<String> },
    /// Several mono clips at `rate` Hz (e.g. one per sentence), each
    /// optionally with the text it should say (`texts` empty or one per
    /// clip). Judged by the worst clip, so a loss confined to a short
    /// utterance is not averaged away by long ones: every clip has to stay
    /// within [`AUDIO_MAX_LSD_DB`] of the full-precision one. Where clips
    /// have text and there is a Whisper checkpoint ([`crate::eval::asr`]),
    /// their word error rate may also rise by at most
    /// [`AUDIO_MAX_WER_RISE`] in the mean.
    Clips { clips: Vec<Vec<f32>>, texts: Vec<String>, rate: u32 },
    /// Next-token logits, `vocab` per row: judged by top-1 agreement.
    Logits { rows: Vec<f32>, vocab: usize },
    /// Embeddings, `dim` per row: judged by cosine.
    Embeddings { rows: Vec<f32>, dim: usize },
    /// Per-probe correctness of a task set ([`crate::eval::run_probes`]):
    /// at most [`TASK_MAX_DROP`] fewer probes right than full precision.
    Task { correct: Vec<bool> },
    /// Several outputs of one sample judged separately, the worst one
    /// deciding: a loss confined to one part (e.g. a causal LM's batched
    /// prefill rows vs its one-token decode rows) is never averaged away by
    /// the parts it does not touch.
    Parts(Vec<Output>),
}

/// Largest acceptable rise in speech word error rate (absolute, 5 points).
pub const AUDIO_MAX_WER_RISE: f64 = crate::eval::SPEECH_MAX_WER_RISE;

/// Largest acceptable drop in correctly answered task probes.
pub const TASK_MAX_DROP: usize = 1;

/// Largest acceptable log-spectral distance (dB) of any one audio clip.
/// Another seed of a vocoder's noise is 0.8 to 1.0 dB away from the same
/// sentence, int8 convs 0.4 to 0.6 dB; a frame gate that swallowed the
/// consonants of one-word sentences 6 to 7 dB (Kokoro, 2026-12-24).
/// So: no further away than another seed.
pub const AUDIO_MAX_LSD_DB: f64 = 1.0;

/// Which judge an audio model's picks were accepted by, for its
/// [`AutoModel::weights_id`]: picks of an older one are judged again.
pub const AUDIO_JUDGE: &str = "j2";

impl Output {
    /// Is `self` (optimised) as good as `base` (full precision)?
    #[must_use]
    pub fn acceptable(&self, base: &Self) -> bool {
        self.distance(base) <= 1.0
    }

    /// Normalised distance: ≤ 1 acceptable.
    #[must_use]
    pub fn distance(&self, base: &Self) -> f64 {
        match (self, base) {
            (Self::Audio { pcm: a, rate, text }, Self::Audio { pcm: b, .. }) => {
                audio_distance(&[(a, b, text.as_deref())], *rate)
            }
            (Self::Clips { clips: a, texts, rate }, Self::Clips { clips: b, .. }) if a.len() == b.len() => {
                let items: Vec<_> =
                    a.iter().zip(b).enumerate().map(|(i, (a, b))| (a, b, texts.get(i).map(String::as_str))).collect();
                audio_distance(&items, *rate)
            }
            (Self::Parts(a), Self::Parts(b)) if a.len() == b.len() => {
                a.iter().zip(b).map(|(a, b)| a.distance(b)).fold(0.0, f64::max)
            }
            (Self::Task { correct: a }, Self::Task { correct: b }) => {
                let n = |v: &[bool]| v.iter().filter(|c| **c).count();
                n(b).saturating_sub(n(a)) as f64 / TASK_MAX_DROP as f64
            }
            (Self::Logits { rows: a, vocab }, Self::Logits { rows: b, .. }) => {
                // Graded, not exact text: the teacher-forced next-token
                // divergence from the reference, per token. A flipped
                // near-tie top-1 costs what it costs in probability, not the
                // whole budget (one flip in 50 rows used to score 1.0).
                // The 3% PPL budget ([`QUALITY_BUDGET`], see [`charged`]).
                charged(logits_ppl_loss(a, b, *vocab)) / QUALITY_BUDGET
            }
            (Self::Embeddings { rows: a, dim }, Self::Embeddings { rows: b, .. }) => {
                let n = a.len() / dim;
                let worst = (0..n)
                    .map(|i| {
                        let (x, y) = (&a[i * dim..(i + 1) * dim], &b[i * dim..(i + 1) * dim]);
                        let d: f64 = x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
                        let nx: f64 = x.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
                        let ny: f64 = y.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
                        d / (nx * ny).max(1e-12)
                    })
                    .fold(1.0f64, f64::min);
                // cosine ≥ 0.99.
                (1.0 - worst) / 0.01
            }
            _ => f64::INFINITY,
        }
    }
}

impl Output {
    /// Estimated relative perplexity loss of `self` against `base` and its
    /// paired one-sigma noise, for outputs measured in log-probs (logits,
    /// or parts of them: the worst part). `None` for other outputs.
    #[must_use]
    pub fn ppl_loss(&self, base: &Self) -> Option<(f64, f64)> {
        match (self, base) {
            (Self::Logits { rows: a, vocab }, Self::Logits { rows: b, .. }) => Some(logits_ppl_loss(a, b, *vocab)),
            (Self::Parts(a), Self::Parts(b)) if a.len() == b.len() => {
                let mut worst: Option<(f64, f64)> = None;
                for (x, y) in a.iter().zip(b) {
                    let l = x.ppl_loss(y)?;
                    if worst.is_none_or(|w| l.0 - l.1 > w.0 - w.1) {
                        worst = Some(l);
                    }
                }
                worst
            }
            _ => None,
        }
    }
}

/// Quality budget (user rule, 2026-12-19): accumulated quality loss may
/// raise perplexity by at most 3%. The exact reference is Mummu's own
/// full-precision path, which `examples/xkl` measures at parity with
/// llama.cpp on the same file (within its paired sigma), so the budget
/// against the reference is the budget against llama.cpp.
pub const QUALITY_BUDGET: f64 = 0.03;

/// Speed budget (the same rule, vice versa): accumulated end-to-end speed
/// given up for quality is at most 3% of the fastest arm.
pub const SPEED_BUDGET: f64 = 0.03;

/// The paired sigma at which a sample resolves the quality budget (user
/// rule: the paired standard error of the PPL ratio at most one third of
/// the budget). Inside one sigma of a resolved sample is a tie (goes to
/// the faster arm, at its measured loss); an unresolved sample cannot call a tie, so a loss it
/// measures is charged at its one-sigma upper bound. Without this a short
/// tuning sample (sigma of several percent) "tied" a 4.5% loss (OLMoE's
/// `moe-top-k` 8 -> 7 on the host, 2026-12-20).
pub const RESOLVED_SIGMA: f64 = QUALITY_BUDGET / 3.0;

/// The quality loss a measured `(loss, sigma)` is charged against the budget:
/// the loss itself on a resolved sample, its one-sigma upper bound on one
/// that does not resolve the budget ([`RESOLVED_SIGMA`]). A tie is charged
/// too: sigma decides who wins, not whether something was lost, and ties
/// charged nothing add up to a loss nobody counted. A gain counts only
/// beyond one sigma, and only in the judging: the ledger enters it at zero
/// ([`crate::ledger`]), so no other choice spends against it.
#[must_use]
pub fn charged((loss, sigma): (f64, f64)) -> f64 {
    if sigma > RESOLVED_SIGMA {
        loss + sigma
    } else if loss < 0.0 && -loss <= sigma {
        0.0
    } else {
        loss
    }
}

/// `loss` as a share of the budget `left`: at most 1 passes.
fn share(loss: f64, left: f64) -> f64 {
    if loss <= 0.0 {
        0.0
    } else if ledger::fits(loss, left) {
        (loss / left).min(1.0)
    } else if left > 0.0 {
        (loss / left).max(1.0 + f64::EPSILON)
    } else {
        f64::INFINITY
    }
}

/// `(relative PPL loss, paired sigma)` of per-row KLs: see
/// [`logits_ppl_loss`]. A row that is infinitely wrong makes the loss so.
fn ppl_loss_of(rows: &[f64]) -> (f64, f64) {
    if rows.iter().any(|k| !k.is_finite()) {
        return (f64::INFINITY, 0.0);
    }
    let n = rows.len().max(1) as f64;
    let mean = rows.iter().sum::<f64>() / n;
    let var = rows.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean.exp() - 1.0, mean.exp() * (var / n).sqrt())
}

/// [`ppl_loss_of`] over several texts: rows of one text share its context
/// and are correlated, so sigma is the larger of the per-row standard error
/// and the one between texts (as `examples/xkl` measures it).
fn ppl_loss_clustered(texts: &[Vec<f64>]) -> (f64, f64) {
    let rows = texts.concat();
    let (loss, by_row) = ppl_loss_of(&rows);
    let c = texts.len() as f64;
    if !loss.is_finite() || texts.len() < 2 {
        return (loss, by_row);
    }
    let mean = rows.iter().sum::<f64>() / rows.len() as f64;
    let ss = texts.iter().map(|t| t.iter().map(|k| k - mean).sum::<f64>().powi(2)).sum::<f64>();
    let by_text = mean.exp() * (ss * c / (c - 1.0)).sqrt() / rows.len() as f64;
    (loss, by_row.max(by_text))
}

/// Teacher-forced relative perplexity loss of `cand` vs `base` and its
/// paired sigma. Under the reference's own next-token distribution the
/// expected rise in mean NLL per token is exactly KL(base ‖ cand), so the
/// expected PPL ratio is `exp(mean KL)`; sigma is the paired standard
/// error of that mean over rows (same tokens on both sides).
#[must_use]
pub fn logits_ppl_loss(cand: &[f32], base: &[f32], vocab: usize) -> (f64, f64) {
    ppl_loss_of(&logits_kl_rows(cand, base, vocab))
}

/// Per-row KL(base ‖ cand) in nats; infinite for a non-finite candidate
/// row where the reference is finite (`NaN.max(0.0)` would score it 0).
fn logits_kl_rows(cand: &[f32], base: &[f32], vocab: usize) -> Vec<f64> {
    let n = (base.len() / vocab.max(1)).min(cand.len() / vocab.max(1));
    let log_softmax = |r: &[f32]| -> Vec<f64> {
        let m = r.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
        let z = r.iter().map(|&v| (f64::from(v) - m).exp()).sum::<f64>().ln() + m;
        r.iter().map(|&v| f64::from(v) - z).collect()
    };
    (0..n)
        .map(|i| {
            let (a, b) = (&cand[i * vocab..(i + 1) * vocab], &base[i * vocab..(i + 1) * vocab]);
            // Broken output, not zero divergence: every NaN comparison below
            // is false, and `max(0.0)` drops a NaN sum.
            if a.iter().any(|v| !v.is_finite()) && b.iter().all(|v| v.is_finite()) {
                return f64::INFINITY;
            }
            let (la, lb) = (log_softmax(a), log_softmax(b));
            lb.iter().zip(&la).map(|(p, q)| p.exp() * (p - q)).sum::<f64>().max(0.0)
        })
        .collect()
}

/// Teacher-forced next-token divergence of `cand` from `base` (rows of
/// `vocab` logits over the same token sequence): the mean KL(base ‖ cand)
/// per row in nats, and the share of rows whose top-1 token agrees.
#[must_use]
pub fn logits_divergence(cand: &[f32], base: &[f32], vocab: usize) -> (f64, f64) {
    let n = (base.len() / vocab.max(1)).min(cand.len() / vocab.max(1));
    let log_softmax = |r: &[f32]| -> Vec<f64> {
        let m = r.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
        let z = r.iter().map(|&v| (f64::from(v) - m).exp()).sum::<f64>().ln() + m;
        r.iter().map(|&v| f64::from(v) - z).collect()
    };
    let am = |r: &[f32]| r.iter().enumerate().fold((0, f32::MIN), |m, (i, v)| if *v > m.1 { (i, *v) } else { m }).0;
    let (mut kl, mut agree) = (0.0f64, 0usize);
    for i in 0..n {
        let (a, b) = (&cand[i * vocab..(i + 1) * vocab], &base[i * vocab..(i + 1) * vocab]);
        // A non-finite candidate row where the reference is finite is
        // infinitely wrong: `NaN.max(0.0)` below would score it 0.
        if a.iter().any(|v| !v.is_finite()) && b.iter().all(|v| v.is_finite()) {
            return (f64::INFINITY, 0.0);
        }
        let (la, lb) = (log_softmax(a), log_softmax(b));
        kl += lb.iter().zip(&la).map(|(p, q)| p.exp() * (p - q)).sum::<f64>().max(0.0);
        agree += usize::from(am(a) == am(b));
    }
    (kl / n.max(1) as f64, agree as f64 / n.max(1) as f64)
}

/// Normalised distance over `(optimised, full precision, text)` clips: the
/// worst clip's log-spectral distance, or the mean rise in recognition
/// errors where clips have text and Whisper is available, whichever is
/// larger. The recogniser alone let damage through: on a one-word sentence
/// it already mishears the full-precision clip, so nothing rises.
fn audio_distance(items: &[(&Vec<f32>, &Vec<f32>, Option<&str>)], rate: u32) -> f64 {
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    // Speech scores are judged on their mean (one clip's ASR score is
    // noisy); spectral distance on the worst clip.
    let (mut speech, mut spectral) = (Vec::new(), Vec::new());
    let mut notes = Vec::new();
    // The recogniser comes when the model's activations have gone, and goes
    // before the next sample runs: they are never in memory together.
    struct Unload;
    impl Drop for Unload {
        fn drop(&mut self) {
            crate::eval::forget_asr();
            rayon::broadcast(|_| crate::flex::empty_heap());
            crate::flex::give_back();
        }
    }
    let _unload = items.iter().any(|(_, _, t)| t.is_some()).then(|| {
        if let Some(p) = TUNE_POOL.with_borrow(Clone::clone) {
            p.broadcast(|_| crate::flex::empty_heap());
        }
        crate::flex::give_back();
        crate::init::room_for(crate::eval::asr_bytes());
        Unload
    });
    for (a, b, text) in items {
        let l = log_spectral_distance(a, b, rate);
        spectral.push(l);
        // Intelligibility (WER, CER and the ASR's surprise at the
        // full-precision transcript, each a margin over full precision).
        let d = text.and_then(|t| crate::eval::speech_distance(a, b, rate, t));
        speech.extend(d);
        if trace {
            notes.push(d.map_or_else(|| format!("{l:.2} dB"), |d| format!("{l:.2} dB, speech {d:.2}")));
        }
    }
    if trace {
        eprintln!("mummu::auto: audio per clip (optimised/full precision): {}", notes.join("; "));
    }
    audio_verdict(&spectral, &speech)
}

/// [`audio_distance`] from every clip's log-spectral distance (dB) and the
/// recognition rises there are.
fn audio_verdict(spectral: &[f64], speech: &[f64]) -> f64 {
    let worst = spectral.iter().copied().fold(0.0, f64::max) / AUDIO_MAX_LSD_DB;
    worst.max(speech.iter().sum::<f64>() / speech.len().max(1) as f64)
}

/// Mean log-spectral distance (dB) over 25 ms frames, 40 log-spaced bands
/// up to 8 kHz (speech-relevant), ignoring near-silent frames.
#[must_use]
pub fn log_spectral_distance(a: &[f32], b: &[f32], rate: u32) -> f64 {
    let n = a.len().min(b.len());
    let win = (rate as usize / 40).max(64);
    let hop = win / 2;
    let bands: Vec<f64> = (0..=40).map(|i| 80.0 * (8000.0f64 / 80.0).powf(f64::from(i) / 40.0)).collect();
    let spec = |x: &[f32]| -> Vec<f64> {
        bands
            .windows(2)
            .map(|w| {
                let (lo, hi) = (w[0], w[1]);
                let k0 = (lo * win as f64 / f64::from(rate)).floor() as usize;
                let k1 = ((hi * win as f64 / f64::from(rate)).ceil() as usize).max(k0 + 1);
                let mut e = 0.0;
                for k in k0..k1 {
                    let (mut re, mut im) = (0.0f64, 0.0f64);
                    for (t, v) in x.iter().enumerate() {
                        let h = 0.5 - 0.5 * (std::f64::consts::TAU * t as f64 / win as f64).cos();
                        let ph = std::f64::consts::TAU * (k * t) as f64 / win as f64;
                        re += f64::from(*v) * h * ph.cos();
                        im -= f64::from(*v) * h * ph.sin();
                    }
                    e += re * re + im * im;
                }
                e
            })
            .collect()
    };
    let (mut sum, mut cnt) = (0.0, 0usize);
    let mut s = 0;
    while s + win <= n {
        let (fa, fb) = (&a[s..s + win], &b[s..s + win]);
        if fb.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / win as f64 > 1e-6 {
            let (sa, sb) = (spec(fa), spec(fb));
            let d: f64 = sa
                .iter()
                .zip(&sb)
                .map(|(p, q)| (10.0 * ((p + 1e-10) / (q + 1e-10)).log10()).powi(2))
                .sum::<f64>()
                / sa.len() as f64;
            sum += d.sqrt();
            cnt += 1;
        }
        s += hop * 4; // every 4th hop: plenty for a mean
    }
    if cnt == 0 { 0.0 } else { sum / cnt as f64 }
}

/// What [`tune`] needs from a model.
pub trait AutoModel {
    /// Stable id of the weights (changes when they do).
    fn weights_id(&self) -> String;
    /// Run the model's representative sample input once.
    ///
    /// # Errors
    /// The model fails.
    fn run_sample(&self) -> Result<Output, String>;
    /// Run the work a [`Knob::raced_inside`] setting speeds up (a prefill
    /// arm: a long prompt), for timing its end-to-end gain when the judge
    /// finds a loss to trade it against. Default: the sample.
    ///
    /// # Errors
    /// The model fails.
    fn run_affected(&self) -> Result<(), String> {
        self.run_sample().map(|_| ())
    }
    /// Layers that may run in int8 (empty: none), each with a group id:
    /// [`tune`] keeps or drops whole groups (layers that must switch
    /// together, or a block).
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)>;
    /// Run future work on `pool` (None: the caller's).
    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>);
    /// The device its samples are timed on, by name: picks timed on another
    /// are not its own. Default: not said, and any will do.
    fn timed_on(&self) -> String {
        String::new()
    }
    /// Where its weights are. Default: in one place, and nothing guessed.
    fn whereabouts(&self) -> crate::onboard::place::Where {
        crate::onboard::place::Where::default()
    }
    /// Lossy (or placement) knobs [`tune_knobs`] may turn. Default: none.
    fn knobs(&self) -> Vec<Knob> {
        Vec::new()
    }
    /// Put knob `knob` at `setting` (`0` = exact / off).
    fn set_knob(&mut self, _knob: usize, _setting: usize) {}
    /// Make `setting` of knob `knob` available (fetch its weights, …)
    /// before it is set; an error makes the setting unavailable here and
    /// it is skipped. Default: always available.
    ///
    /// # Errors
    /// The setting cannot be made available.
    fn load_knob(&mut self, _knob: usize, _setting: usize) -> Result<(), String> {
        Ok(())
    }
    /// What `setting` of knob `knob` means, for traces.
    fn describe_knob(&self, _knob: usize, setting: usize) -> String {
        format!("setting {setting}")
    }
    /// The budget the knobs' losses come out of, and their entry in it
    /// ([`crate::ledger`]). Default: all of [`QUALITY_BUDGET`], shared with
    /// nothing.
    fn ledger(&self) -> Option<(Ledger, &str)> {
        None
    }
    /// Gather what the knobs need (calibration statistics, clusterings,
    /// routers) from a run of the sample, or restore it from `cached` (a
    /// string this returned before). Returns the state to cache. Called
    /// before [`Self::knobs`], whose settings counts may depend on it.
    ///
    /// # Errors
    /// The model fails.
    fn prepare_knobs(&mut self, _cached: Option<&str>) -> Result<Option<String>, String> {
        Ok(None)
    }
    /// Take the reference for [`Self::more_rows`]: called once per tune,
    /// before any knob leaves exact (default: nothing to take).
    ///
    /// # Errors
    /// The model fails.
    fn prepare_judge(&self) -> Result<(), String> {
        Ok(())
    }
    /// [`Self::run_sample`] with every knob exact, which all of them are now:
    /// what a tune judges by. Default: run for each.
    ///
    /// # Errors
    /// The sample fails.
    fn reference(&self) -> Result<Output, String> {
        self.run_sample()
    }
    /// More judged rows, for a sample too short to resolve the quality
    /// budget: per-row KL(reference ‖ current settings) of part `part` of
    /// the sample ([`Output::Parts`]) on extra chunk `chunk`. `None`: the
    /// model has no more (default).
    ///
    /// # Errors
    /// The model fails.
    fn more_rows(&self, _part: usize, _chunk: usize) -> Result<Option<Vec<f64>>, String> {
        Ok(None)
    }
}

/// One optimisation a model exposes: settings `0..settings`, `0` exact (or
/// off), higher more aggressive. [`tune_knobs`] picks the most aggressive
/// setting whose sample [`Output`] is still [`Output::acceptable`] against
/// the all-exact run AND that is measurably faster than setting 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Knob {
    /// Stable name (part of the cache key).
    pub name: String,
    /// Number of settings (≥ 1).
    pub settings: usize,
    /// The settings only unlock alternatives that race themselves where
    /// they run (per site, on the shapes that site sees), so the sample
    /// race would time the wrong thing (a short prompt cannot show a
    /// prefill arm's gain): a setting whose quality ties is taken without a
    /// race; one with a loss is traded against its gain on the work it
    /// affects ([`AutoModel::run_affected`]).
    pub raced_inside: bool,
}

/// A setting must be faster than the incumbent by this share to count as
/// faster, whether it loses quality or not (user rule: differences under 1%
/// are noise; a best-of-two interleaved race repeats within ~0.5%).
pub const KNOB_SPEED_MARGIN: f64 = 0.01;

/// Is an arm `gain` faster (0.02: 2%) taken, `loss` its quality loss against
/// the incumbent (`None`, or not above 0: as good) and `given_up` the speed
/// already given up for quality? It has to be measurably faster, and any
/// loss smaller than the gain, unless keeping quality would pass
/// [`SPEED_BUDGET`].
#[must_use]
pub(crate) fn take_faster(gain: f64, loss: Option<f64>, given_up: f64) -> bool {
    gain >= KNOB_SPEED_MARGIN && loss.is_none_or(|l| l <= 0.0 || gain > l || gain > SPEED_BUDGET - given_up)
}

/// A setting whose sample takes this many times the incumbent's, twice in
/// a row (the first run may build its weights or kernels), cannot win any
/// race: it is dropped before its quality is judged, the dear part.
pub const HOPELESS_SLOWDOWN: f64 = 2.0;

thread_local! {
    /// End-to-end speed given up for quality so far this tune (share of the
    /// faster arm), against [`SPEED_BUDGET`].
    static SPEED_GIVEN_UP: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    /// Relative PPL loss of the picks so far this tune (vs the reference).
    static QUALITY_USED: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    /// The setting the search running now has judged and found faster last:
    /// what is left of it when its time is up ([`knob_limit`]).
    static PROVEN: std::cell::Cell<Option<Proven>> = const { std::cell::Cell::new(None) };
    /// The least time a knob has for its search ([`knob_limit`]).
    static KNOB_LIMIT: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::from_secs(120)) };
    /// What this tune may lose: what the model's other choices leave
    /// ([`crate::ledger`]).
    static QUALITY_LEFT: std::cell::Cell<f64> = const { std::cell::Cell::new(QUALITY_BUDGET) };
    /// The incumbent's sample time this tune (seconds; infinite: unknown).
    static INCUMBENT_S: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::INFINITY) };
}

/// A setting a search took, and what the picks so far cost and gain with it.
#[derive(Clone, Copy)]
struct Proven {
    setting: usize,
    loss: f64,
    given_up: f64,
    incumbent_s: f64,
}

/// `setting` won in a search, `loss` with everything before it.
fn proven(setting: usize, loss: f64) {
    PROVEN.set(Some(Proven { setting, loss, given_up: SPEED_GIVEN_UP.get(), incumbent_s: INCUMBENT_S.get() }));
}

/// A knob whose search takes longer keeps the best setting it has proven, or
/// its default, and that is saved:
/// one slow race (kernels built anew for every token) must not keep the
/// knobs after it from theirs. A race that is interrupted starts over, and its
/// time counts on; what it is then left at is as provisional as a pick
/// from a loaded machine. A search judges and races each of a few
/// settings on a handful of samples, so the time goes with a sample's, `run_s`.
fn knob_limit(run_s: f64) -> std::time::Duration {
    const SAMPLES: f64 = 60.0;
    KNOB_LIMIT.get().max(std::time::Duration::from_secs_f64(run_s.clamp(0.0, 600.0) * SAMPLES))
}

/// `out`'s distance from `base` on the sample alone, in what this tune may
/// lose where the output is measured in log-probs.
fn sample_distance(out: &Output, base: &Output) -> f64 {
    out.ppl_loss(base).map_or_else(|| out.distance(base), |l| share(charged(l), QUALITY_LEFT.get()))
}

/// Prefix of the persisted knob picks. Bump only when the judging or the
/// saved form changes for every knob at once, so no saved pick can be
/// trusted; a knob whose own settings change meaning gets an entry in
/// [`KNOB_VERSIONS`] instead, and a changed number of settings is caught
/// by the stamp saved with its pick ([`stale`]). Either way only that
/// knob is raced again, not the whole model: every machine tuning Kokoro
/// once more after an update was the cost of the one key.
/// v9: `weights-precision` plus `ffn-router-sample` and keep-all as a timed
/// candidate, in one bump. v10: `moe-miss-split` / placement target the
/// GPU for a host-run row pool and the host for a sequence pool
/// (`gpu-placement` only for row pools) — picks timed before were timed
/// on other devices. v12 (v11 is another branch's): `weights-precision`
/// no longer offers a setting holding more than 4x the native bytes, so a
/// 4-bit group's setting 1 is now Q8, not f32. v13: `host-vnni-limit`'s
/// settings were new limits.
/// v14: `host-prefill-8bit` (quality-judged gate on the k-quant prefill
/// integer / panel arms; `host-prefill-int` until its panels took ordinary
/// rows in one part). v15: text knobs judged by the 3% PPL / 3% speed
/// budgets and the % speed vs % quality trade (picks judged by mean KL before).
/// v16: the trade carries the accumulated loss across knobs (v15 charged
/// each knob with the earlier picks' loss). v17: an unresolved sample
/// (sigma above [`RESOLVED_SIGMA`]) no longer calls a loss a tie. v18: every
/// lossy decision is judged on several drawn texts until its sigma resolves
/// the budget ([`AutoModel::more_rows`]), batched rows included on the host
/// (they were silently missing on a tuned pool), and a
/// non-finite row is infinitely wrong (it scored as no loss). v21: that judge
/// with `gpu-prefill-half`, whose arm is forced on in every judged run, and
/// main's host prefill arms. v23: that switch has a third setting, the
/// integer tensor cores. v24: a fourth one before it, sums in f16.
pub const KNOBS_KEY: &str = "knobs-v24";

/// Knobs whose settings have changed meaning since they were first
/// offered, and how many times: bump a knob's entry here (add it at 1)
/// when what its settings do changes under the same name and number, so
/// its saved pick is raced again and no other knob's is. A knob not
/// listed is at version 0, as every pick saved before stamps is taken to
/// be.
const KNOB_VERSIONS: &[(&str, u32)] = &[];

/// The version of `name`'s meaning now ([`KNOB_VERSIONS`]).
fn knob_version(name: &str) -> u32 {
    KNOB_VERSIONS.iter().find(|(n, _)| *n == name).map_or(0, |(_, v)| *v)
}

pub(crate) fn trace_on() -> bool {
    std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace")
}

thread_local! {
    /// The pool the model this thread tunes runs its samples on.
    static TUNE_POOL: std::cell::RefCell<Option<Arc<rayon::ThreadPool>>> = const { std::cell::RefCell::new(None) };
}

/// Puts [`TUNE_POOL`] back.
struct TunePool(Option<Arc<rayon::ThreadPool>>);

impl Drop for TunePool {
    fn drop(&mut self) {
        TUNE_POOL.set(self.0.take());
    }
}

/// [`crate::flex::tidy`] over the pool in use.
fn tidy() {
    let pool = TUNE_POOL.with_borrow(Clone::clone);
    crate::flex::tidy(pool.as_deref());
}

/// One sample run and its wall time. A panicking sample (an arm that cannot
/// allocate on the device, a kernel the device lacks) is an `Err`, so the
/// search rejects that arm and falls back instead of aborting the process.
fn timed<M: AutoModel>(m: &M) -> Result<(f64, Output), String> {
    tidy();
    let t = clock::now();
    let o = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.run_sample())).map_err(|p| {
        let p = crate::init::not_cancelled(p);
        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()));
        format!("sample panicked: {}", msg.unwrap_or_default())
    })??;
    Ok((clock::now().duration_since(t).as_secs_f64(), o))
}

/// `out` judged against `base`: its normalised distance (≤ 1 acceptable)
/// and, for log-prob outputs, its `(relative PPL loss, paired sigma)`. A
/// log-prob part that shows any loss is measured on more texts
/// ([`AutoModel::more_rows`]): at least [`JUDGE_MIN_CHUNKS`], then until
/// sigma resolves the budget ([`RESOLVED_SIGMA`]) or the loss is over it by
/// more than a sigma, at most [`JUDGE_CHUNKS`].
fn judge<M: AutoModel>(m: &M, out: &Output, base: &Output) -> Result<(f64, Option<(f64, f64)>), String> {
    let pairs: Vec<(&Output, &Output)> = match (out, base) {
        (Output::Parts(a), Output::Parts(b)) if a.len() == b.len() => a.iter().zip(b).collect(),
        _ => vec![(out, base)],
    };
    let mut worst: Option<(f64, f64)> = None;
    let clearly_over = |l: (f64, f64)| l.0 - l.1 > QUALITY_LEFT.get();
    for (part, (a, b)) in pairs.into_iter().enumerate() {
        let (Output::Logits { rows: a, vocab }, Output::Logits { rows: b, .. }) = (a, b) else {
            return Ok((out.distance(base), out.ppl_loss(base)));
        };
        // The sample is one easy text (the model's greedy answer to one
        // prompt): it screens (no loss at all, or clearly over the budget),
        // the drawn texts decide, when the model has them.
        let screen = logits_kl_rows(a, b, *vocab);
        let mut l = ppl_loss_of(&screen);
        let mut rows = screen.len();
        let mut texts: Vec<Vec<f64>> = Vec::new();
        for chunk in 0..JUDGE_CHUNKS {
            crate::init::checkpoint();
            if screen.iter().all(|k| *k == 0.0) || clearly_over(l) && (texts.is_empty() || texts.len() >= JUDGE_MIN_CHUNKS) {
                break;
            }
            if texts.len() >= JUDGE_MIN_CHUNKS && l.1 <= RESOLVED_SIGMA {
                break;
            }
            let more = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| judged(|| m.more_rows(part, chunk))))
                .map_err(|p| {
                    drop(crate::init::not_cancelled(p));
                    "judging more rows panicked".to_string()
                })??;
            let Some(more) = more else { break };
            if more.is_empty() {
                break;
            }
            texts.push(more);
            l = ppl_loss_clustered(&texts);
            rows = texts.iter().map(Vec::len).sum();
        }
        if trace_on() && (l.0 > 0.0 || l.1 > 0.0) {
            eprintln!("mummu::auto: part {part}: loss {:.3}% +/- {:.3}% on {} rows of {} drawn texts", l.0 * 100.0, l.1 * 100.0, rows, texts.len());
        }
        if worst.is_none_or(|w| charged(l) > charged(w)) {
            worst = Some(l);
        }
    }
    let l = worst.unwrap_or((0.0, 0.0));
    Ok((share(charged(l), QUALITY_LEFT.get()), Some(l)))
}

/// A race is decided after one pair when the held setting beats the
/// challenger by at least this share: a second pair, whose only role is to
/// absorb drift between trials, has never reversed a gap that wide. The
/// challenger ahead by that much decides nothing yet — one disturbed
/// sample of the held setting reads exactly like that (24 Dec 2026:
/// setting 2 read 103.4 ms against its own 28.9 ms before, and setting 3's
/// 62.7 ms was taken) — so it always gets a confirming pair.
pub const RACE_CLEAR_GAP: f64 = 0.15;

/// Most pairs a race runs while its answer is unproven: the held setting's
/// own time moved by more than the claimed gain (against `held_before`, or
/// between its two best samples), so the gain may be the disturbance.
const RACE_MAX_PAIRS: usize = 4;

/// Best times of settings `a` (held) and `b` (challenger) of `knob`,
/// interleaved (a, b, a, b, ...): load on a shared machine drifts between
/// trials, so each pair sees the same conditions. Also the race's own
/// spread: how far the held setting's second-best sample sits above its
/// best, as a share of the best (`f64::INFINITY` on one sample). A gain
/// inside that spread is not proven, however the best samples read.
///
/// Pairs repeat, up to [`RACE_MAX_PAIRS`], while the challenger is ahead
/// but unproven: its gain does not clear the spread, or the held setting
/// reads slower than `held_before` (its time when last measured, where
/// known) by more than the gain — the held setting is timed again rather
/// than the setting taken from one disturbed sample.
///
/// `inside` ([`Knob::raced_inside`]): the work timed is the one the setting
/// speeds up ([`AutoModel::run_affected`]), after one untimed run of each
/// side so that the setting's own per-shape races are not in the timing.
fn race<M: AutoModel>(m: &mut M, knob: usize, a: usize, b: usize, inside: bool, held_before: Option<f64>) -> Result<(f64, f64, f64), String> {
    let run = |m: &M| -> Result<f64, String> {
        if !inside {
            return Ok(timed(m)?.0);
        }
        let t = clock::now();
        m.run_affected()?;
        Ok(clock::now().duration_since(t).as_secs_f64())
    };
    if inside {
        for s in [a, b] {
            m.set_knob(knob, s);
            run(m)?;
        }
    }
    let (mut sa, mut sb) = (Vec::new(), Vec::new());
    for pair in 0..RACE_MAX_PAIRS {
        m.set_knob(knob, a);
        sa.push(run(m)?);
        m.set_knob(knob, b);
        sb.push(run(m)?);
        let (ta, tb) = (best(&sa), best(&sb));
        if ta < tb && tb - ta >= tb * RACE_CLEAR_GAP {
            break; // the held setting clear ahead: nothing to confirm
        }
        if pair == 0 {
            continue; // the challenger ahead, or no clear gap: a second pair
        }
        let gain = ta / tb - 1.0;
        if gain <= 0.0 {
            break; // the challenger not ahead after two pairs
        }
        let moved = held_before.map_or(0.0, |h| (ta - h) / h);
        if gain > spread(&sa) && moved <= gain {
            break; // proven: past the race's spread, held setting steady
        }
    }
    Ok((best(&sa), best(&sb), spread(&sa)))
}

/// The least of a race side's samples.
fn best(samples: &[f64]) -> f64 {
    samples.iter().copied().fold(f64::MAX, f64::min)
}

/// How far a race side's second-best sample sits above its best, as a
/// share of the best: the best two agreeing is what proves the best.
/// One sample proves nothing.
fn spread(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    match sorted[..] {
        [best, second, ..] if best > 0.0 => (second - best) / best,
        _ => f64::INFINITY,
    }
}

/// How [`search_knob`] orders its two checks per setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeOrder {
    /// Judge, then race only an acceptable setting (cheap judges: text).
    JudgeFirst,
    /// Race first and judge only a setting that wins — plus, in order, the
    /// milder ones skipped before it, so an unacceptable milder setting still
    /// ends the family exactly where judging first would have. Same picks;
    /// no judge is run for a setting that could never be picked. Chosen
    /// when one judgement costs more than a race (speech judged by ASR).
    RaceFirst,
}

impl JudgeOrder {
    /// The cheaper order, from one sample run's and one judgement's cost.
    #[must_use]
    pub fn for_costs(run_s: f64, judge_s: f64) -> Self {
        // A race is up to four runs; judging first saves races only for
        // settings that fail, racing first saves judgements for all that
        // do not win.
        if judge_s > 2.0 * run_s { Self::RaceFirst } else { Self::JudgeFirst }
    }
}

/// Search one knob with every other knob where it is: returns the chosen
/// setting (left applied). `base` is the full-precision output.
///
/// Settings are tried mildest first. An unacceptable one ends the search
/// (more aggressive only gets worse). An acceptable one is raced against
/// the incumbent and becomes it when [`KNOB_SPEED_MARGIN`] faster by a
/// gain past the race's own spread ([`race`]). If the
/// mildest setting is not faster at all, the family is skipped. `order`
/// only changes which check runs first ([`JudgeOrder`]), never the pick.
///
/// # Errors
/// The sample fails.
pub fn search_knob<M: AutoModel>(m: &mut M, knob: usize, settings: usize, base: &Output) -> Result<usize, String> {
    search_knob_ordered(m, knob, settings, base, JudgeOrder::JudgeFirst)
}

/// [`search_knob`] with an explicit [`JudgeOrder`].
///
/// # Errors
/// The sample fails.
pub fn search_knob_ordered<M: AutoModel>(
    m: &mut M,
    knob: usize,
    settings: usize,
    base: &Output,
    order: JudgeOrder,
) -> Result<usize, String> {
    search_knob_among(m, knob, 1..settings, base, order)
}

/// [`search_knob_ordered`] over some of the settings, against 0.
fn search_knob_among<M: AutoModel>(m: &mut M, knob: usize, settings: std::ops::Range<usize>, base: &Output, order: JudgeOrder) -> Result<usize, String> {
    let first = settings.start;
    let trace = trace_on();
    let mut cur = 0;
    // Race-first: outputs of settings raced but not yet judged, in order.
    let mut pending: Vec<(usize, Output)> = Vec::new();
    let inside = m.knobs().get(knob).is_some_and(|k| k.raced_inside);
    // The incumbent's time when last measured, on the work races time: the
    // sample's for an ordinary knob, the affected work's for an inside one
    // (unknown until its first race). A race whose held setting reads far
    // slower than this is repeated, not taken ([`race`]).
    let mut held_s = if inside { None } else { Some(INCUMBENT_S.with(std::cell::Cell::get)).filter(|t| t.is_finite()) };
    // The incumbent's (PPL loss, sigma) vs `base`: setting 0 is the reference.
    // Earlier knobs' picks are applied, so setting 0 here already carries
    // their accumulated loss: start from it, not from zero.
    let mut cur_loss = (QUALITY_USED.with(std::cell::Cell::get), 0.0f64);
    for s in settings {
        crate::init::checkpoint();
        if let Err(e) = m.load_knob(knob, s) {
            if trace {
                eprintln!("mummu::auto: knob {knob} {}: unavailable ({e})", m.describe_knob(knob, s));
            }
            continue;
        }
        m.set_knob(knob, s);
        // A setting whose sample fails (cannot allocate, panics) is not a
        // candidate: back to the incumbent, try the next.
        let hopeless = HOPELESS_SLOWDOWN * INCUMBENT_S.with(std::cell::Cell::get);
        // The judged run has every accepted lossy arm forced on ([`judged`]);
        // a slow one is timed again as it would really run.
        let sampled = judged(|| timed(m)).and_then(|(t, out)| Ok((if !inside && t > hopeless { t.min(timed(m)?.0) } else { t }, out)));
        let out = match sampled {
            Ok((t, _)) if !inside && t > hopeless => {
                if trace {
                    eprintln!("mummu::auto: knob {knob} {}: {:.1} ms, hopeless", m.describe_knob(knob, s), t * 1e3);
                }
                if s == first {
                    break; // the mildest step buys nothing: skip the family
                }
                continue;
            }
            Ok((_, out)) => out,
            Err(e) => {
                if trace {
                    eprintln!("mummu::auto: knob {knob} {}: failed ({e})", m.describe_knob(knob, s));
                }
                m.set_knob(knob, cur);
                continue;
            }
        };
        // Judge now, or (race-first) only once the setting won its race.
        let unacceptable = |m: &M, s: usize, d: f64| {
            if d > 1.0 && trace {
                eprintln!("mummu::auto: knob {knob} {}: distance {d:.3} (not acceptable)", m.describe_knob(knob, s));
            }
            d > 1.0
        };
        // Quality of this setting and of the incumbent (relative PPL loss
        // beyond one paired sigma; `None` for non-log-prob outputs).
        let loss = if order == JudgeOrder::JudgeFirst || inside {
            match judge(m, &out, base) {
                Ok((d, _)) if unacceptable(m, s, d) => break,
                Ok((_, loss)) => loss,
                Err(e) => {
                    if trace {
                        eprintln!("mummu::auto: knob {knob} {}: failed ({e})", m.describe_knob(knob, s));
                    }
                    m.set_knob(knob, cur);
                    continue;
                }
            }
        } else {
            out.ppl_loss(base)
        };
        let dq = match loss {
            Some((l, sg)) => {
                let (lc, sc) = cur_loss;
                let d = l - lc;
                let sigma = sg.max(sc);
                // Inside one paired sigma of a resolved sample: a tie (goes
                // to the faster arm). Unresolved: a loss is charged at its
                // one-sigma upper bound ([`RESOLVED_SIGMA`]).
                if d.abs() <= sigma && sigma <= RESOLVED_SIGMA {
                    Some(0.0)
                } else if d > 0.0 && sigma > RESOLVED_SIGMA {
                    Some(d + sigma)
                } else {
                    Some(d)
                }
            }
            None => None,
        };
        if inside && dq.is_none_or(|d| d <= 0.0) {
            // Speed is raced where the setting runs (a short sample cannot
            // show a prefill arm's gain); quality tied or better.
            cur = s;
            cur_loss = loss.unwrap_or(cur_loss);
            held_s = None; // taken unraced: its time is not known
            proven(cur, cur_loss.0);
            continue;
        }
        let (tc, t, race_spread) = match race(m, knob, cur, s, inside, held_s) {
            Ok(r) => r,
            Err(e) => {
                if trace {
                    eprintln!("mummu::auto: knob {knob} {}: race failed ({e})", m.describe_knob(knob, s));
                }
                m.set_knob(knob, cur);
                continue;
            }
        };
        held_s = Some(tc);
        // The trade (user rule, 2026-12-19): % speed vs % quality. The gain
        // must also clear the race's own spread: inside it, the faster
        // reading may be one disturbed sample of the held setting.
        let gain = tc / t - 1.0;
        let proven_gain = gain > race_spread;
        let take = proven_gain && take_faster(gain, dq, SPEED_GIVEN_UP.get());
        let trade = dq.filter(|d| *d > 0.0 && t < tc);
        if let Some(d) = trade {
            if trace {
                eprintln!(
                    "mummu::auto: knob {knob} {}: speed +{:.2}% vs quality -{:.2}% -> {}",
                    m.describe_knob(knob, s),
                    gain * 100.0,
                    d * 100.0,
                    if take { "faster" } else { "better quality" },
                );
            }
            if !take && proven_gain && gain >= KNOB_SPEED_MARGIN {
                SPEED_GIVEN_UP.with(|c| c.set(c.get() + gain));
            }
        }
        if trace {
            eprintln!(
                "mummu::auto: knob {knob} {}: {:.1} ms vs {} {:.1} ms",
                m.describe_knob(knob, s),
                t * 1e3,
                m.describe_knob(knob, cur),
                tc * 1e3,
            );
        }
        if trade.is_some() && !take {
            continue;
        }
        if take {
            if order == JudgeOrder::RaceFirst {
                pending.push((s, out));
                // Judge the skipped milder settings first, then this one:
                // the first unacceptable one ends the family.
                if pending.iter().any(|(ps, po)| unacceptable(m, *ps, sample_distance(po, base))) {
                    break;
                }
                pending.clear();
            }
            cur = s;
            cur_loss = loss.unwrap_or(cur_loss);
            held_s = Some(t);
            // The affected work's time is not the sample's.
            if !inside {
                INCUMBENT_S.with(|c| c.set(t));
            }
            proven(cur, cur_loss.0);
        } else if s == first && t >= tc {
            break; // the mildest step buys nothing: skip the family
        } else if order == JudgeOrder::RaceFirst {
            pending.push((s, out));
        }
    }
    m.set_knob(knob, cur);
    QUALITY_USED.with(|c| c.set(cur_loss.0));
    Ok(cur)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct KnobCache {
    /// [`AutoModel::prepare_knobs`]'s state.
    state: Option<String>,
    /// Chosen setting per knob name.
    picks: Vec<(String, usize)>,
    /// What each pick was tuned under: knob name, the version of its
    /// meaning ([`knob_version`]) and how many settings it had. A pick
    /// whose stamp no longer matches the knob as offered is raced again
    /// alone ([`stale`]). Empty in tunes saved before stamps: those
    /// picks stand as they are, and are stamped when next saved.
    #[serde(default)]
    stamps: Vec<(String, u32, usize)>,
    /// Tuned on a loaded machine: used like any other, and redone when a
    /// server on a quiet one has nothing to do ([`KnobTuning`]).
    busy: bool,
    /// The relative PPL loss the picks were measured to have together
    /// (`None`: never recorded, or not an output measured so).
    #[serde(default)]
    loss: Option<f64>,
    /// Where they were timed ([`AutoModel::timed_on`]; empty: not recorded).
    #[serde(default)]
    on: String,
    /// How far from the reference they were judged to be together (`None`:
    /// all exact, or never recorded).
    #[serde(default)]
    distance: Option<f64>,
    /// Taken from another tune ([`crate::known`]) and not checked here yet
    /// (empty: this machine's own).
    #[serde(default)]
    from: String,
    /// Where a guess had put the weights when they were timed
    /// ([`crate::onboard::place::Where::plan`]; empty: it was no guess).
    #[serde(default)]
    guess: String,
}

/// Picks timed where a guess had put the weights, on weights that a timing
/// has put elsewhere since.
fn elsewhere(guess: &str, now: &crate::onboard::place::Where) -> bool {
    !guess.is_empty() && !now.guess && guess != now.plan
}

/// [`Partial::guess`] of picks timed on more than one guess: no placement's.
const SEVERAL: &str = "several";

impl KnobCache {
    /// Good until there is a better time for them: [`Self::provisional`], or
    /// of a guessed placement, which the timed one may still agree with.
    fn passing(&self, now: &crate::onboard::place::Where) -> bool {
        self.provisional() || (now.guess && !self.guess.is_empty()) || elsewhere(&self.guess, now)
    }

    /// Used like any other, and gone over again when there is time.
    fn provisional(&self) -> bool {
        self.busy || !self.from.is_empty()
    }
}

/// Were the picks of the knobs tuned under `id` taken from another tune, and
/// not checked or raced here yet?
pub(crate) fn borrowed(id: &str) -> bool {
    saved_knobs(id, "").is_some_and(|c| !c.from.is_empty())
}

/// Were the picks of the knobs tuned under `id` timed on a busy machine?
/// They serve as they are, and are raced again when the machine is quiet
/// ([`KnobTuning`] for a served graph; [`crate::init`]'s background queue
/// for the voice, which no server idles).
pub(crate) fn busy_picks(id: &str) -> bool {
    saved_knobs(id, "").is_some_and(|c| c.busy)
}

/// Do the borrowed `picks` hold here? Judged once together, then timed once
/// against every knob exact: they stand unless that is clearly faster.
fn picks_hold<M: AutoModel>(m: &mut M, knobs: &[Knob], picks: &[usize], quant: Option<&[bool]>) -> Result<bool, String> {
    let quant = quant.filter(|on| on.contains(&true));
    let exact = picks.iter().all(|&s| s == 0);
    if exact && quant.is_none() {
        return Ok(true);
    }
    if picks.len() != knobs.len() || picks.iter().zip(knobs).any(|(s, k)| *s >= k.settings) {
        return Ok(false);
    }
    (0..picks.len()).for_each(|i| m.set_knob(i, 0));
    if quant.is_some() {
        m.quant_sites().into_iter().for_each(|(_, s)| s.release());
    }
    let base = m.run_sample()?;
    if let Some(on) = quant {
        apply(m, on)?;
    }
    m.prepare_judge()?;
    for (i, &s) in picks.iter().enumerate() {
        if s > 0 && m.load_knob(i, s).is_err() {
            return Ok(false);
        }
        m.set_knob(i, s);
    }
    let (_, out) = judged(|| timed(m))?;
    if judge(m, &out, &base)?.0 > 1.0 {
        return Ok(false);
    }
    let (mut ours, mut plain) = (f64::MAX, f64::MAX);
    for _ in 0..if exact { 0 } else { 2 } {
        (0..picks.len()).for_each(|i| m.set_knob(i, 0));
        plain = plain.min(timed(m)?.0);
        picks.iter().enumerate().for_each(|(i, &s)| m.set_knob(i, s));
        ours = ours.min(timed(m)?.0);
    }
    if trace_on() {
        eprintln!("mummu::auto: known picks {:.1} ms, every knob exact {:.1} ms", ours * 1e3, plain * 1e3);
    }
    Ok(exact || ours <= plain * (1.0 + RACE_CLEAR_GAP))
}

/// [`search_knob_ordered`], starting at the setting `at` that won on similar
/// hardware: if it wins here too, and the one after it does not, that is the
/// pick. Otherwise every setting is searched.
fn search_knob_from<M: AutoModel>(m: &mut M, knob: usize, settings: usize, base: &Output, order: JudgeOrder, at: Option<usize>) -> Result<usize, String> {
    if let Some(at) = at.filter(|s| *s < settings) {
        let before = (SPEED_GIVEN_UP.get(), QUALITY_USED.get(), INCUMBENT_S.get());
        let s = search_knob_among(m, knob, at.max(1)..settings.min(at + 2), base, order)?;
        if s == at {
            return Ok(s);
        }
        SPEED_GIVEN_UP.set(before.0);
        QUALITY_USED.set(before.1);
        INCUMBENT_S.set(before.2);
    }
    search_knob_ordered(m, knob, settings, base, order)
}

/// What a tune that was stopped had settled, knob after knob.
#[derive(serde::Serialize, serde::Deserialize)]
struct Partial {
    /// As [`KnobCache::on`].
    on: String,
    /// Some of it was timed on a loaded machine.
    busy: bool,
    picks: Vec<(String, usize)>,
    /// As [`KnobCache::stamps`], for the picks settled so far.
    #[serde(default)]
    stamps: Vec<(String, u32, usize)>,
    /// Seconds the knob after them has had so far ([`knob_limit`]).
    #[serde(default)]
    spent: f64,
    /// As [`KnobCache::guess`].
    #[serde(default)]
    guess: String,
}

/// Where the picks of the knobs tuned under `id` are kept.
fn knobs_key(id: &str) -> String {
    format!("{KNOBS_KEY}-{id}-{}", crate::persist::cpu_fingerprint())
}

/// Saved picks as the knobs are now ([`crate::flex::switches::still_offered`]).
fn offered(picks: &mut [(String, usize)]) {
    picks.iter_mut().for_each(|(n, s)| *s = crate::flex::switches::still_offered(n, *s));
}

/// The stamp of each of `knobs` as they are now ([`KnobCache::stamps`]).
fn stamps_of(knobs: &[Knob]) -> Vec<(String, u32, usize)> {
    knobs.iter().map(|k| (k.name.clone(), knob_version(&k.name), k.settings)).collect()
}

/// Was `k`'s pick saved under another meaning, or another number of
/// settings, than it has now? Then it is raced again, alone. No stamp
/// (a tune saved before stamps) is not stale: the pick stands.
fn stale(stamps: &[(String, u32, usize)], k: &Knob) -> bool {
    stamps.iter().find(|(n, _, _)| n == &k.name).is_some_and(|(_, v, settings)| *v != knob_version(&k.name) || *settings != k.settings)
}

/// The picks saved under `id`, unless they are known to have been timed on
/// another device than `on` (empty: any).
fn saved_knobs(id: &str, on: &str) -> Option<KnobCache> {
    let mut c: KnobCache = serde_json::from_str(&crate::persist::read(&knobs_key(id))?).ok()?;
    offered(&mut c.picks);
    (on.is_empty() || c.on.is_empty() || c.on == on).then_some(c)
}

/// Pick and apply every knob's setting (cached per weights × machine with
/// the knobs' prepared state). A finished tune is final: a load that finds
/// one races nothing but a knob it does not have. (One 100 ms look at the
/// load decided whether a tune counted, and a start after it took 217 s
/// again: qwen2.5, 2026-12-24.) Runs on any device. `MUMMU_AUTO=off` leaves
/// every knob at 0.
///
/// # Errors
/// The sample fails.
pub fn tune_knobs<M: AutoModel>(m: &mut M) -> Result<Vec<usize>, String> {
    tune_knobs_with(m, None, None)
}

/// [`tune_knobs`]; with `quant` (the int8 groups [`tune`] kept on), the
/// full-precision reference is taken with every [`QuantSite`] released.
///
/// `reference`: a full-precision sample output already taken this tune
/// (calibration's), reused as the reference instead of running it again —
/// the same output, and the judge's memo of its transcripts carries over.
fn tune_knobs_with<M: AutoModel>(m: &mut M, quant: Option<&[bool]>, reference: Option<Output>) -> Result<Vec<usize>, String> {
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    let trace = trace_on();
    let key = knobs_key(&m.weights_id());
    let on = m.timed_on();
    let now = m.whereabouts();
    let cached = if off { None } else { saved_knobs(&m.weights_id(), &on) };
    if off {
        let n = m.knobs().len();
        (0..n).for_each(|i| m.set_knob(i, 0));
        return Ok(vec![0; n]);
    }
    let book = m.ledger().map(|(l, c)| (l, c.to_string()));
    let debit = |loss: Option<f64>| {
        if let Some((ledger, choice)) = &book {
            ledger.debit(choice, loss.unwrap_or(0.0));
        }
    };
    // What another machine calibrated serves until there is time to do it here.
    let afresh = |c: &&KnobCache| !(REDO.get() && c.from == crate::known::SIMILAR);
    let state = m.prepare_knobs(cached.as_ref().filter(afresh).and_then(|c| c.state.as_deref()))?;
    let knobs = m.knobs();
    if knobs.is_empty() {
        debit(None);
        return Ok(Vec::new());
    }
    QUALITY_LEFT.set(book.as_ref().map_or(QUALITY_BUDGET, |(l, c)| l.left(c)));
    let mut cached = cached;
    // Where the races start.
    let mut hints: Vec<(String, usize)> = Vec::new();
    if let Some(c) = cached.as_mut().filter(|c| REDO.get() && !c.from.is_empty()) {
        // Those for this hardware too: raced again if they were timed on a
        // busy machine, or do not hold.
        hints.clone_from(&c.picks);
        hints.retain(|(n, _)| knobs.iter().any(|k| &k.name == n && !stale(&c.stamps, k)));
        if c.from != crate::known::SIMILAR {
            let picks: Vec<usize> = knobs.iter().filter_map(|k| c.picks.iter().find(|(n, _)| *n == k.name).map(|(_, s)| *s)).collect();
            if picks_hold(m, &knobs, &picks, quant)? {
                c.from.clear();
                if let Ok(j) = serde_json::to_string(c) {
                    crate::persist::write(&key, &j);
                }
            }
            if trace {
                eprintln!("mummu::auto: known picks for this hardware {}", if c.from.is_empty() { "hold" } else { "do not hold: raced" });
            }
        }
    }
    if let Some(c) = cached.as_mut().filter(|c| !now.guess && !c.guess.is_empty()) {
        if elsewhere(&c.guess, &now) {
            hints.clone_from(&c.picks);
            hints.retain(|(n, _)| knobs.iter().any(|k| &k.name == n && !stale(&c.stamps, k)));
        } else {
            // The timing agrees with the guess: they are what they would be.
            c.guess.clear();
            if let Ok(j) = serde_json::to_string(c) {
                crate::persist::write(&key, &j);
            }
        }
    }
    let cached = cached.filter(|c| settled(c.passing(&now)));
    // Picks of knobs the cache has, should another one be missing or have
    // changed since its pick was saved: those keep theirs, and only the
    // missing or changed knob is raced.
    let mut had: Vec<(String, usize)> =
        cached.as_ref().map(|c| c.picks.iter().filter(|(n, _)| knobs.iter().any(|k| &k.name == n && !stale(&c.stamps, k))).cloned().collect()).unwrap_or_default();
    let had_busy = cached.as_ref().is_some_and(|c| c.provisional() || elsewhere(&c.guess, &now));
    // A load somebody waits for answers first: a knob without a pick, or
    // picks whose loss is unmeasured or no longer fits, are raced and judged
    // when the server is idle, as drafted steps already were. What the cache
    // has is applied meanwhile, a missing knob exact; picks whose loss does
    // not fit beside the other choices do not run meanwhile either.
    if AT_LOAD.get() {
        let picks: Vec<usize> = knobs.iter().map(|k| had.iter().find(|(n, s)| *n == k.name && *s < k.settings).map_or(0, |(_, s)| *s)).collect();
        let complete = cached.as_ref().is_some_and(|c| knobs.iter().all(|k| c.picks.iter().any(|(n, _)| *n == k.name)));
        let loss = cached.as_ref().and_then(|c| c.loss);
        let clean = complete && (picks.iter().all(|&s| s == 0) || book.is_none() || loss.is_some_and(|l| ledger::still_fits(l, QUALITY_LEFT.get())));
        if !clean {
            let fits = loss.is_none_or(|l| ledger::still_fits(l, QUALITY_LEFT.get()));
            let mut picks = if fits { picks } else { vec![0; knobs.len()] };
            for (i, s) in picks.iter_mut().enumerate() {
                if m.load_knob(i, *s).is_err() {
                    *s = 0; // e.g. offline now: exact until it loads again
                }
                m.set_knob(i, *s);
            }
            debit(Some(if fits { loss.unwrap_or(0.0) } else { 0.0 }));
            PROVISIONAL.set(true);
            return Ok(picks);
        }
    }
    if let Some(mut c) = cached {
        let picks: Option<Vec<usize>> = knobs
            .iter()
            .map(|k| c.picks.iter().find(|(n, _)| *n == k.name).filter(|_| !stale(&c.stamps, k)).map(|(_, s)| if *s < k.settings { *s } else { 0 }))
            .collect();
        if let Some(mut picks) = picks {
            had.clear();
            // What the picks lose has to fit beside the model's other
            // choices. Picks from before losses were recorded are judged
            // once, not raced again; so are those that no longer fit, and
            // the latest goes back to exact until the rest does.
            let lossy = picks.iter().any(|&s| s > 0);
            let known = if lossy && book.is_some() { c.loss } else { Some(0.0) };
            let mut loss = known.unwrap_or(f64::INFINITY);
            while !ledger::still_fits(loss, QUALITY_LEFT.get()) {
                // They fail to run: nothing to keep.
                let (l, all) = judge_picks(m, &picks).unwrap_or((f64::INFINITY, false));
                loss = l;
                if !l.is_finite() {
                    break;
                }
                if ledger::fits(l, QUALITY_LEFT.get()) {
                    if all {
                        c.loss = Some(l);
                        c.picks = knobs.iter().map(|k| k.name.clone()).zip(picks.iter().copied()).collect();
                        c.stamps = stamps_of(&knobs);
                        if let Ok(j) = serde_json::to_string(&c) {
                            crate::persist::write(&key, &j);
                        }
                    }
                    break;
                }
                let Some(i) = picks.iter().rposition(|&s| s > 0) else { break };
                if trace {
                    eprintln!(
                        "mummu::auto: cached picks lose {:.3}%, {:.3}% is left beside the other choices: knob {} back to {}",
                        l * 100.0,
                        QUALITY_LEFT.get() * 100.0,
                        knobs[i].name,
                        m.describe_knob(i, 0)
                    );
                }
                picks[i] = 0;
            }
            if ledger::still_fits(loss, QUALITY_LEFT.get()) {
                for (i, s) in picks.iter_mut().enumerate() {
                    if m.load_knob(i, *s).is_err() {
                        *s = 0; // e.g. offline now: exact until it loads again
                    }
                    m.set_knob(i, *s);
                    if trace && *s > 0 {
                        eprintln!("mummu::auto: knob {} at {} (cached)", knobs[i].name, m.describe_knob(i, *s));
                    }
                }
                // Picks saved before stamps stand as they are; stamp them
                // as tuned under the knobs as they are now, so a later
                // change to one knob is caught and raced alone.
                if knobs.iter().any(|k| !c.stamps.iter().any(|(n, _, _)| n == &k.name)) {
                    c.stamps = stamps_of(&knobs);
                    if let Ok(j) = serde_json::to_string(&c) {
                        crate::persist::write(&key, &j);
                    }
                }
                debit(Some(loss));
                return Ok(picks);
            }
        }
    }
    // Exact until the race is over, and if it fails.
    debit(None);
    let t0 = std::time::Instant::now();
    SPEED_GIVEN_UP.with(|c| c.set(0.0));
    QUALITY_USED.with(|c| c.set(0.0));
    (0..knobs.len()).for_each(|i| m.set_knob(i, 0));
    // Full-precision reference: the quality bar every knob is judged by.
    let base = match (quant, reference) {
        (_, Some(base)) => base,
        (Some(on), None) => {
            m.quant_sites().into_iter().for_each(|(_, s)| s.release());
            let base = m.run_sample()?;
            apply(m, on)?;
            base
        }
        (None, None) => m.reference()?,
    };
    m.prepare_judge()?;
    let mut load = Load::watch();
    // One sample run's and one judgement's cost decide the check order
    // (the self-judgement also warms the judge's memo of the reference).
    let (run_s, _) = timed(m)?;
    INCUMBENT_S.with(|c| c.set(run_s));
    let t = clock::now();
    let _ = base.distance(&base);
    let judge_s = clock::now().duration_since(t).as_secs_f64();
    let order = JudgeOrder::for_costs(run_s, judge_s);
    if trace {
        eprintln!("mummu::auto: sample {run_s:.2} s, judge {judge_s:.2} s -> {order:?}");
    }
    // What a tune that was stopped had settled: the search goes on behind it.
    let partial = format!("{key}-partial");
    let stopped = crate::persist::read(&partial).and_then(|s| serde_json::from_str::<Partial>(&s).ok()).filter(|p| p.on == on);
    let stopped = stopped.map(|mut p| {
        offered(&mut p.picks);
        p
    });
    // One on a guessed placement is where to start on the timed one.
    let stopped = stopped.and_then(|p| {
        if elsewhere(&p.guess, &now) {
            hints.clone_from(&p.picks);
            hints.retain(|(n, _)| knobs.iter().any(|k| &k.name == n && !stale(&p.stamps, k)));
            return None;
        }
        Some(p)
    });
    let guess = match &stopped {
        _ if !now.guess => String::new(),
        Some(p) if !p.picks.is_empty() && p.guess != now.plan => SEVERAL.into(),
        _ => now.plan.clone(),
    };
    let (settled, settled_busy, spent, settled_stamps) = stopped.map_or_else(Default::default, |p| (p.picks, p.busy, p.spent, p.stamps));
    let save = |picks: &[usize], busy: bool, spent: f64| {
        let so_far = Partial {
            on: on.clone(),
            busy,
            picks: knobs.iter().map(|k| k.name.clone()).zip(picks.iter().copied()).collect(),
            stamps: stamps_of(&knobs[..picks.len()]),
            spent,
            guess: guess.clone(),
        };
        if let Ok(j) = serde_json::to_string(&so_far) {
            crate::persist::note(&partial, &j);
        }
    };
    // A pick used again is as provisional as when it was timed.
    let mut carried = false;
    // Lossy picks were put on that no search has measured in this tune.
    let mut unmeasured = false;
    let mut picks = Vec::with_capacity(knobs.len());
    for (i, k) in knobs.iter().enumerate() {
        let known = had.iter().find(|(n, s)| *n == k.name && *s < k.settings).map(|(_, s)| (*s, had_busy));
        let known = known.or_else(|| {
            let same = |(n, s): &&(String, usize)| *n == k.name && *s < k.settings && !stale(&settled_stamps, k) && settled[..i].iter().zip(&knobs).all(|(a, b)| a.0 == b.name);
            settled.get(i).filter(same).map(|(_, s)| (*s, settled_busy))
        });
        crate::init::room_for(0);
        let s = if let Some((s, busy)) = known.filter(|(s, _)| *s == 0 || m.load_knob(i, *s).is_ok()) {
            m.set_knob(i, s);
            carried |= busy;
            unmeasured |= s > 0;
            s
        } else {
            if std::mem::take(&mut unmeasured) {
                // The next knob starts from what those lose and take, or it
                // is charged for them.
                let (t, out) = judged(|| timed(m))?;
                if let Some((l, _)) = judge(m, &out, &base)?.1 {
                    QUALITY_USED.with(|c| c.set(l));
                }
                INCUMBENT_S.with(|c| c.set(t));
            }
            let hint = hints.iter().find(|(n, _)| *n == k.name).map(|(_, s)| *s);
            let before = if i == settled.len() { spent } else { 0.0 };
            let limit = knob_limit(run_s);
            let default = Proven { setting: 0, loss: QUALITY_USED.get(), given_up: SPEED_GIVEN_UP.get(), incumbent_s: INCUMBENT_S.get() };
            PROVEN.set(None);
            let t = std::time::Instant::now();
            let search = std::panic::AssertUnwindSafe(|| {
                crate::init::within(limit.saturating_sub(std::time::Duration::from_secs_f64(before)), || search_knob_from(m, i, k.settings, &base, order, hint))
            });
            let found = std::panic::catch_unwind(search).unwrap_or_else(|p| {
                // Somebody wants the model: the next tune goes on here, with
                // the time that is left.
                save(&picks, carried || load.passing(), before + t.elapsed().as_secs_f64());
                std::panic::resume_unwind(p)
            });
            load.look();
            if let Some(s) = found {
                s?
            } else {
                // One that kept being interrupted had no whole race: only so far.
                carried |= before > 0.0;
                let how_long = if before > 0.0 { " for now" } else { "" };
                // The setting it was at is not judged, but one before it may be.
                let kept = PROVEN.take().unwrap_or(default);
                let at = if kept.setting == 0 { "stays at its default".into() } else { format!("keeps the best it had proven, {}", m.describe_knob(i, kept.setting)) };
                eprintln!("[mummu] {}: its race took over {:.0} s; it {at}{how_long}", k.name, limit.as_secs_f64());
                // It ended anywhere, also with every knob exact for a moment.
                picks.iter().chain([&kept.setting]).enumerate().for_each(|(j, s)| m.set_knob(j, *s));
                QUALITY_USED.set(kept.loss);
                SPEED_GIVEN_UP.set(kept.given_up);
                INCUMBENT_S.set(kept.incumbent_s);
                kept.setting
            }
        };
        if trace {
            eprintln!("mummu::auto: knob {} -> {}", k.name, m.describe_knob(i, s));
        }
        picks.push(s);
        save(&picks, carried || load.passing(), 0.0);
    }
    // Each knob was judged with the earlier picks set, but small losses
    // add up and a judged sample is noisy near the bar: the combination
    // itself must pass. While it does not, the latest non-zero pick goes
    // back to exact.
    let mut loss = book.is_some().then_some(0.0);
    let mut distance = None;
    while picks.iter().any(|&s| s > 0) {
        let out = judged(|| m.run_sample())?;
        let (d, l) = judge(m, &out, &base)?;
        if d <= 1.0 {
            loss = l.map(charged);
            distance = Some(d);
            break;
        }
        let i = picks.iter().rposition(|&s| s > 0).expect("a non-zero pick");
        if trace {
            eprintln!("mummu::auto: combined picks at distance {d:.3}: knob {} back to {}", knobs[i].name, m.describe_knob(i, 0));
        }
        picks[i] = 0;
        m.set_knob(i, 0);
    }
    let busy = !load.mark().is_empty() || carried;
    if busy || now.guess {
        PROVISIONAL.set(true);
    }
    if trace {
        let how = match (busy, now.guess) {
            (_, true) => " (on a guessed placement: provisional)",
            (true, _) => " (busy: provisional)",
            _ => "",
        };
        eprintln!("mummu::auto: knobs tuned in {:.1} s{how}", t0.elapsed().as_secs_f64());
    }
    let c = KnobCache {
        state,
        picks: knobs.iter().map(|k| k.name.clone()).zip(picks.iter().copied()).collect(),
        stamps: stamps_of(&knobs),
        busy,
        loss,
        on,
        distance,
        from: String::new(),
        guess,
    };
    if let Ok(j) = serde_json::to_string(&c) {
        crate::persist::write(&key, &j);
        crate::persist::remove(&partial);
    }
    debit(loss);
    Ok(picks)
}

/// The loss of `picks` together against every knob exact, as the end of a
/// tune measures it, and whether all of them were available to measure.
/// Leaves them set.
fn judge_picks<M: AutoModel>(m: &mut M, picks: &[usize]) -> Result<(f64, bool), String> {
    (0..picks.len()).for_each(|i| m.set_knob(i, 0));
    let (_, base) = timed(m)?;
    m.prepare_judge()?;
    let mut all = true;
    for (i, &s) in picks.iter().enumerate() {
        if m.load_knob(i, s).is_ok() {
            m.set_knob(i, s);
        } else {
            all = false;
        }
    }
    let (_, out) = judged(|| timed(m))?;
    Ok((judge(m, &out, &base)?.1.map_or(f64::INFINITY, charged), all))
}

/// Linux `MemAvailable` in bytes, the free and long unused pages on macOS
/// (`None` elsewhere): what placement sizes its fast tier from.
#[must_use]
pub fn mem_available_bytes() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    return crate::apple::mem_available();
    #[cfg(not(target_vendor = "apple"))]
    mem_available_proc()
}

#[cfg(not(target_vendor = "apple"))]
fn mem_available_proc() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// A causal LM's sample for [`AutoModel::run_sample`]: the prompt, then a
/// fixed continuation (the model's own greedy output, recorded on the first
/// call, which [`tune_knobs`] makes with every knob exact) fed one token at
/// a time; one logits row per position. Teacher-forced, so one changed
/// token never cascades.
///
/// Two parts, judged separately ([`Output::Parts`]): the decode rows (the
/// prompt's last row, then one row per continuation token) and the batched
/// rows (prompt and continuation in one multi-row forward from an empty
/// cache, every position's logits). The second is what prefill-only
/// alternatives (activation-quantizing prefill kernels, …) change, so they
/// are judged on the rows they produce, not only through the cache the
/// decode rows read; a decode-only loss is not diluted by unaffected
/// prefill rows either.
#[derive(Debug)]
pub struct LmSample {
    pub prompt: Vec<u32>,
    pub steps: usize,
    seq: std::sync::OnceLock<Vec<u32>>,
    /// Extra judge chunks taken so far, with the reference's rows.
    more: std::sync::Mutex<Vec<JudgeChunk>>,
    /// The reference itself ([`AutoModel::reference`]).
    exact: std::sync::OnceLock<Output>,
}

/// Tokens per extra judge chunk, and how many a judgement may use: 1016
/// rows, enough to resolve a loss near the 3% budget to 1%.
const JUDGE_CHUNK: usize = 128;
const JUDGE_CHUNKS: usize = 8;

/// Independent texts any lossy decision needs, however tight its per-row
/// sigma: one text's rows agree with each other, not with other texts.
/// OLMoE's `moe-top-k` 7 read 1.1% +/- 0.3% on one greedy answer and cost
/// 4.5% on wikitext.
const JUDGE_MIN_CHUNKS: usize = 3;

/// Tokens of a reference row kept individually ([`RefRow`]).
const REF_TOP: usize = 1024;

/// One reference row: its [`REF_TOP`] likeliest tokens' log-probs and the
/// mass of the rest as one outcome. KL over this partition never exceeds
/// the full KL and differs only by the divergence inside a tail that holds
/// (typically) well under 1% of the mass; a whole row would be 0.6 MB.
#[derive(Debug)]
struct RefRow {
    top: Vec<(u32, f32)>,
    tail: f64,
}

impl RefRow {
    fn new(row: &[f32]) -> Self {
        let mut idx: Vec<u32> = (0..u32::try_from(row.len()).unwrap_or(0)).collect();
        let k = REF_TOP.min(idx.len());
        if k < idx.len() {
            idx.select_nth_unstable_by(k, |a, b| row[*b as usize].total_cmp(&row[*a as usize]));
            idx.truncate(k);
        }
        let z = lse(row);
        let top: Vec<(u32, f32)> = idx.into_iter().map(|i| (i, (f64::from(row[i as usize]) - z) as f32)).collect();
        let tail = (1.0 - top.iter().map(|(_, l)| f64::from(*l).exp()).sum::<f64>()).max(0.0);
        Self { top, tail }
    }

    /// KL(self ‖ `row`) in nats over the partition; infinite for a
    /// non-finite row.
    fn kl(&self, row: &[f32]) -> f64 {
        if row.iter().any(|v| !v.is_finite()) {
            return f64::INFINITY;
        }
        let z = lse(row);
        let (mut kl, mut q_top) = (0.0f64, 0.0f64);
        for (i, lp) in &self.top {
            let lq = f64::from(row[*i as usize]) - z;
            kl += f64::from(*lp).exp() * (f64::from(*lp) - lq);
            q_top += lq.exp();
        }
        if self.tail > 1e-6 {
            kl += self.tail * (self.tail / (1.0 - q_top).max(1e-9)).ln();
        }
        kl.max(0.0)
    }
}

/// `ln Σ exp(row)`.
fn lse(row: &[f32]) -> f64 {
    let m = f64::from(row.iter().fold(f32::MIN, |a, &b| a.max(b)));
    row.iter().map(|&v| (f64::from(v) - m).exp()).sum::<f64>().ln() + m
}

/// An extra judge chunk: text drawn from the reference model itself, with
/// its rows on both paths a causal LM runs.
#[derive(Debug)]
struct JudgeChunk {
    tokens: Vec<u32>,
    /// One-token decode rows after tokens `1..`.
    decode: Vec<RefRow>,
    /// Batched rows after every token (empty: no all-rows head).
    batched: Vec<RefRow>,
}

fn host_rows(t: burn::tensor::Tensor<2>) -> Result<Vec<f32>, String> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))
}

/// Token drawn from `row`'s softmax at temperature 1.
fn draw(row: &[f32], seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    let u = (*seed >> 11) as f64 / (1u64 << 53) as f64;
    let z = lse(row);
    let mut acc = 0.0;
    for (i, v) in row.iter().enumerate() {
        acc += (f64::from(*v) - z).exp();
        if acc >= u {
            return u32::try_from(i).unwrap_or(0);
        }
    }
    0
}

impl LmSample {
    #[must_use]
    pub const fn new(prompt: Vec<u32>, steps: usize) -> Self {
        Self { prompt, steps, seq: std::sync::OnceLock::new(), more: std::sync::Mutex::new(Vec::new()), exact: std::sync::OnceLock::new() }
    }

    /// Extra judge chunk `chunk` on `m`, which must be running exact: it
    /// starts from the prompt's first token and continues with tokens drawn
    /// (fixed seed) from the model's own distribution, the one under which
    /// expected PPL loss is KL ([`logits_ppl_loss`]). Self-generated text
    /// needs no corpus or tokenizer (as data-free quantization calibrates).
    fn draw_chunk<M: crate::models::CausalLm>(
        &self,
        m: &M,
        chunk: usize,
        device: &burn::tensor::Device,
    ) -> Result<JudgeChunk, String> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(chunk as u64 + 1);
        let mut tokens = vec![*self.prompt.first().ok_or("empty sample prompt")?];
        let mut cache = m.new_cache();
        let mut decode = Vec::with_capacity(JUDGE_CHUNK - 1);
        let mut row = host_rows(m.forward(&tokens, 0, &mut cache, device))?;
        let vocab = row.len();
        while tokens.len() < JUDGE_CHUNK {
            let t = draw(&row, &mut seed);
            row = host_rows(m.forward(&[t], tokens.len(), &mut cache, device))?;
            tokens.push(t);
            decode.push(RefRow::new(&row));
        }
        let all = host_rows(m.forward_rows(&tokens, 0, &mut m.new_cache(), device))?;
        let batched = if all.len() == tokens.len() * vocab { all.chunks(vocab).map(RefRow::new).collect() } else { Vec::new() };
        Ok(JudgeChunk { tokens, decode, batched })
    }

    /// Per-row KL of `m` as it is set now against the reference's rows of
    /// extra chunk `chunk`: decode rows (`part` 0) or batched (1). `exact`
    /// runs a closure with every knob exact, to draw a missing chunk.
    fn more_rows<M: crate::models::CausalLm>(
        &self,
        m: &M,
        part: usize,
        chunk: usize,
        device: &burn::tensor::Device,
        exact: &dyn Fn(&mut dyn FnMut()),
    ) -> Result<Vec<f64>, String> {
        let mut more = self.more.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if more.len() <= chunk {
            // Going exact and back can be dear (a precision knob rebuilds
            // every weight): once, for all the chunks a judgement may use.
            let mut drawn = Ok(Err(String::new()));
            // Caught here so `exact` always puts the knobs back.
            exact(&mut || {
                let rest = more.len()..JUDGE_CHUNKS;
                drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rest.map(|c| self.draw_chunk(m, c, device)).collect::<Result<Vec<_>, _>>()
                }));
            });
            more.extend(drawn.map_err(|p| {
                drop(crate::init::not_cancelled(p));
                "drawing a judge chunk panicked".to_string()
            })??);
        }
        let c = &more[chunk];
        if part == 1 {
            let all = host_rows(m.forward_rows(&c.tokens, 0, &mut m.new_cache(), device))?;
            let vocab = all.len() / c.tokens.len();
            return Ok(c.batched.iter().zip(all.chunks(vocab.max(1))).map(|(r, row)| r.kl(row)).collect());
        }
        let mut cache = m.new_cache();
        m.forward(&c.tokens[..1], 0, &mut cache, device);
        c.decode
            .iter()
            .enumerate()
            .map(|(i, r)| Ok(r.kl(&host_rows(m.forward(&c.tokens[i + 1..i + 2], i + 1, &mut cache, device))?)))
            .collect()
    }

    /// Run the sample on `m`.
    ///
    /// # Errors
    /// Empty prompt or a logits read-back failure.
    pub fn run<M: crate::models::CausalLm>(&self, m: &M, device: &burn::tensor::Device) -> Result<Output, String> {
        if self.prompt.is_empty() {
            return Err("empty sample prompt".into());
        }
        let host = host_rows;
        let argmax = |r: &[f32]| -> u32 {
            let i = r.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
            u32::try_from(i).unwrap_or(0)
        };
        let mut cache = m.new_cache();
        let mut rows = host(m.forward(&self.prompt, 0, &mut cache, device))?;
        let vocab = rows.len();
        let recorded = self.seq.get().is_some();
        let cont: Vec<u32> = match self.seq.get() {
            Some(s) => s.clone(),
            None => {
                let mut s = Vec::with_capacity(self.steps);
                let mut last = argmax(&rows);
                for i in 0..self.steps {
                    s.push(last);
                    let r = host(m.forward(&[last], self.prompt.len() + i, &mut cache, device))?;
                    last = argmax(&r);
                    rows.extend(r);
                }
                let _ = self.seq.set(s.clone());
                s
            }
        };
        if recorded {
            for (i, t) in cont.iter().enumerate() {
                rows.extend(host(m.forward(&[*t], self.prompt.len() + i, &mut cache, device))?);
            }
        }
        let decode = Output::Logits { rows, vocab };
        // The batched part: one multi-row forward over prompt + continuation.
        let all: Vec<u32> = self.prompt.iter().chain(&cont).copied().collect();
        let batched = host(m.forward_rows(&all, 0, &mut m.new_cache(), device))?;
        if batched.len() != all.len() * vocab {
            return Ok(decode); // the model has no all-rows head: decode rows only
        }
        Ok(Output::Parts(vec![decode, Output::Logits { rows: batched, vocab }]))
    }
}

/// Prompt length an accelerator prefill arm's end-to-end gain is timed on
/// (the arm itself is still raced per shape bucket where it runs).
const PREFILL_AFFECTED: usize = 1024;

/// [`AutoModel`] for a graph-run language model, whose only tunables are
/// knobs. Private: [`tune_graph`] is the one way to tune a language model.
struct LmKnobs<'a, M: crate::models::CausalLm> {
    model: &'a M,
    id: String,
    sample: Arc<LmSample>,
    device: burn::tensor::Device,
    knobs: Vec<(Knob, Box<dyn Fn(usize) + 'a>)>,
    /// What the knobs' losses are entered in, and as what.
    book: (Ledger, &'static str),
    /// Is `setting` of a knob worth trying (`None`: always)?
    may: Option<Box<dyn Fn(usize) -> Result<(), String> + 'a>>,
    /// Where each knob is set now (to go exact and back).
    set: std::cell::RefCell<Vec<usize>>,
    whereabouts: crate::onboard::place::Where,
}

impl<'a, M: crate::models::CausalLm> LmKnobs<'a, M> {
    /// `model` with `knobs` over it, judged on `sample`.
    fn new(
        model: &'a M,
        id: String,
        sample: Arc<LmSample>,
        device: burn::tensor::Device,
        knobs: Vec<(Knob, Box<dyn Fn(usize) + 'a>)>,
        book: (Ledger, &'static str),
    ) -> Self {
        let set = std::cell::RefCell::new(vec![0; knobs.len()]);
        Self { model, id, sample, device, knobs, book, may: None, set, whereabouts: crate::onboard::place::Where::default() }
    }
}

impl<M: crate::models::CausalLm> AutoModel for LmKnobs<'_, M> {
    fn weights_id(&self) -> String {
        self.id.clone()
    }
    fn run_sample(&self) -> Result<Output, String> {
        // Timed as a request for the best token runs; judged on every logit.
        let _best = crate::models::BestOnly::carry(!crate::flex::switches::judging());
        self.sample.run(self.model, &self.device)
    }
    fn run_affected(&self) -> Result<(), String> {
        if crate::backend::is_flex(&self.device) {
            return self.run_sample().map(|_| ());
        }
        let long: Vec<u32> = self.sample.prompt.iter().copied().cycle().take(PREFILL_AFFECTED).collect();
        let y = self.model.forward(&long, 0, &mut self.model.new_cache(), &self.device);
        y.into_data().convert::<f32>().try_into_vec::<f32>().map(|_| ()).map_err(|e| format!("{e:?}"))
    }
    fn timed_on(&self) -> String {
        crate::backend::runtime_name(&self.device).to_string()
    }
    fn whereabouts(&self) -> crate::onboard::place::Where {
        self.whereabouts.clone()
    }
    fn ledger(&self) -> Option<(Ledger, &str)> {
        Some((self.book.0.clone(), self.book.1))
    }
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
        Vec::new()
    }
    fn set_pool(&mut self, _pool: Option<Arc<rayon::ThreadPool>>) {}
    fn knobs(&self) -> Vec<Knob> {
        self.knobs.iter().map(|(k, _)| k.clone()).collect()
    }
    fn set_knob(&mut self, knob: usize, setting: usize) {
        crate::init::checkpoint();
        if let Some((_, f)) = self.knobs.get(knob) {
            f(setting);
            self.set.borrow_mut()[knob] = setting;
        }
    }
    fn load_knob(&mut self, _knob: usize, setting: usize) -> Result<(), String> {
        self.may.as_ref().filter(|_| setting > 0).map_or(Ok(()), |f| f(setting))
    }
    fn prepare_judge(&self) -> Result<(), String> {
        let mut more = self.sample.more.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while more.len() < JUDGE_MIN_CHUNKS {
            let c = self.sample.draw_chunk(self.model, more.len(), &self.device)?;
            more.push(c);
        }
        Ok(())
    }
    fn reference(&self) -> Result<Output, String> {
        if let Some(o) = self.sample.exact.get() {
            return Ok(o.clone());
        }
        let o = self.run_sample()?;
        Ok(self.sample.exact.get_or_init(|| o).clone())
    }
    fn more_rows(&self, part: usize, chunk: usize) -> Result<Option<Vec<f64>>, String> {
        let exact = |work: &mut dyn FnMut()| {
            let set = self.set.borrow().clone();
            let on = || set.iter().zip(&self.knobs).filter(|(s, _)| **s > 0);
            on().for_each(|(_, (_, f))| f(0));
            work();
            on().for_each(|(s, (_, f))| f(*s));
        };
        self.sample.more_rows(self.model, part, chunk, &self.device, &exact).map(Some)
    }
}

/// The text an LM's tuning sample starts from (tokenized by the model's
/// own tokenizer): ordinary assistant prose, so the judged continuation is
/// the kind of output a reader sees.
pub const LM_SAMPLE_TEXT: &str = "The water cycle describes how water moves between the oceans, the air and the land. Explain it simply, step by step:";

/// prompt's), judged by their perplexity loss ([`QUALITY_BUDGET`]).
/// prompt's: one disagreement is the 98 % bar).
pub const LM_SAMPLE_STEPS: usize = 49;

/// Keep-fractions the FFN router knob steps through (setting 0 exact).
pub const FFN_KEEP_STEPS: [f32; 7] = [1.0, 0.97, 0.94, 0.9, 0.85, 0.8, 0.7];

/// The shared FFN-router knob over `pool`.
#[must_use]
pub fn ffn_router_knob(pool: Arc<crate::nn::ExpertPool>) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "ffn-keep".into(), settings: FFN_KEEP_STEPS.len(), raced_inside: false },
        Box::new(move |s| pool.set_keep_fraction(FFN_KEEP_STEPS[s.min(FFN_KEEP_STEPS.len() - 1)])),
    )
}

/// The setting auto chose (and cached on this machine) for knob `knob` of
/// the weights tuned under `id` (`None`: not tuned here yet, or the knob's
/// settings have changed meaning since, so the pick is not this knob's).
#[must_use]
pub fn cached_pick(id: &str, knob: &str) -> Option<usize> {
    let c = saved_knobs(id, "")?;
    if c.stamps.iter().find(|(n, _, _)| n == knob).is_some_and(|(_, v, _)| *v != knob_version(knob)) {
        return None;
    }
    c.picks.iter().find(|(n, _)| n == knob).map(|(_, s)| *s)
}

/// Has [`tune_knobs`] cached a choice for the weights tuned under `id` on
/// this machine?
#[must_use]
pub fn knobs_cached(id: &str) -> bool {
    saved_knobs(id, "").is_some()
}

/// What a graph's knobs are cached under: whole on the host, whole on the
/// card, or split over them, where both sides' kernels run. A knob they share
/// is not as fast on one as on the other, so the picks of each are its own.
fn graph_key(id: &str, split: bool, device: &burn::tensor::Device) -> String {
    match (split, crate::backend::is_flex(device)) {
        (true, _) => format!("graph-{id}-split"),
        (false, true) => format!("graph-{id}"),
        (false, false) => format!("graph-{id}-card"),
    }
}

/// The host and the card once shared one entry, the last one's to be tuned.
/// If that was the card, it is moved to the card's own, and stays final.
fn part_shared_picks(id: &str) {
    let shared = format!("graph-{id}");
    // Every host is offered one of these, no card is.
    let hosts = |c: &KnobCache| c.picks.iter().any(|(n, _)| n.starts_with("host-"));
    let Some(c) = saved_knobs(&shared, "").filter(|c| c.on.is_empty() && !hosts(c)) else { return };
    let card = format!("graph-{id}-card");
    if saved_knobs(&card, "").is_none()
        && let Ok(j) = serde_json::to_string(&c)
    {
        crate::persist::write(&knobs_key(&card), &j);
    }
    // A tune that was cancelled writes nothing.
    if saved_knobs(&card, "").is_some() {
        crate::persist::remove(&knobs_key(&shared));
    }
}

/// What [`tune_one`] is given: a model judged on its sample, or a language
/// model's graph judged on a prompt. The two shared one thread race and one
/// knob search since #175; this is the one way in, and calibration is the
/// step only the sample form may take (a graph's int8 sites are its knobs'
/// own business).
pub struct ToTune<'a>(ToTuneKind<'a>);

enum ToTuneKind<'a> {
    Sample(Box<dyn FnOnce() -> Result<Tuned, String> + 'a>),
    Graph { graph: &'a mut crate::onboard::Graph, id: &'a str, prompt: Vec<u32>, device: &'a burn::tensor::Device },
}

impl<'a> ToTune<'a> {
    /// A model tuned on its representative sample: the thread race and the
    /// knob search, with int8 calibration first when `calibrate` (speech
    /// wants it; without it no calibration is run or applied from the
    /// cache, and only threads and knobs are picked). On a non-CPU device pass
    /// `cpu = false`: nothing host-side is changed.
    #[must_use]
    pub fn sample<M: AutoModel>(model: &'a mut M, cpu: bool, calibrate: bool) -> Self {
        Self(ToTuneKind::Sample(Box::new(move || tune_sample(model, cpu, calibrate))))
    }

    /// A language model's graph tuned on `prompt` (placement, threads,
    /// knobs, then the batch and captured-step races).
    #[must_use]
    pub fn graph(graph: &'a mut crate::onboard::Graph, id: &'a str, prompt: Vec<u32>, device: &'a burn::tensor::Device) -> Self {
        Self(ToTuneKind::Graph { graph, id, prompt, device })
    }
}

/// How [`tune_one`] left what it was given, in the form it was given.
#[derive(Debug)]
pub enum TuneOutcome {
    /// A sample tune's answer ([`Tuned::Deferred`] included).
    Sample(Tuned),
    /// A graph tune's knob picks.
    Graph(Vec<usize>),
}

impl TuneOutcome {
    /// The sample answer; a graph tune never answers as one.
    ///
    /// # Panics
    /// On a graph tune's outcome, which [`ToTune::sample`] cannot produce.
    #[must_use]
    pub fn into_sample(self) -> Tuned {
        match self {
            Self::Sample(t) => t,
            Self::Graph(_) => unreachable!("a sample tune answers as a sample"),
        }
    }

    /// The graph picks; a sample tune never answers with any.
    ///
    /// # Panics
    /// On a sample tune's outcome, which [`ToTune::graph`] cannot produce.
    #[must_use]
    pub fn into_graph(self) -> Vec<usize> {
        match self {
            Self::Graph(picks) => picks,
            Self::Sample(_) => unreachable!("a graph tune answers with its picks"),
        }
    }
}

/// Tune one model, whichever form it comes in ([`ToTune`]): the one entry
/// point, where [`tune`] and [`tune_graph`] are its thin wrappers for the
/// callers that already hold one form.
///
/// # Errors
/// The sample or prompt fails.
pub fn tune_one(what: ToTune<'_>) -> Result<TuneOutcome, String> {
    match what.0 {
        ToTuneKind::Sample(tune) => tune().map(TuneOutcome::Sample),
        ToTuneKind::Graph { graph, id, prompt, device } => tune_graph_full(graph, id, prompt, device).map(TuneOutcome::Graph),
    }
}

/// Tune a language model's graph: every knob it is offered ([`graph_knobs`])
/// through the standard text judge, then speculation's lossy acceptance
/// ([`crate::spec::tune_acceptance`]) and lazy verify head
/// ([`crate::spec::tune_lazy_head`]). What each of them loses comes out of
/// one budget ([`crate::ledger`]).
///
/// # Errors
/// The sample fails.
pub fn tune_graph(
    graph: &mut crate::onboard::Graph,
    id: &str,
    prompt: Vec<u32>,
    device: &burn::tensor::Device,
) -> Result<Vec<usize>, String> {
    tune_one(ToTune::graph(graph, id, prompt, device)).map(TuneOutcome::into_graph)
}

/// [`tune_graph`] itself, for [`tune_one`].
fn tune_graph_full(
    graph: &mut crate::onboard::Graph,
    id: &str,
    prompt: Vec<u32>,
    device: &burn::tensor::Device,
) -> Result<Vec<usize>, String> {
    let redo = redo_provisional(&graph_key(id, crate::onboard::place::split(graph), device));
    let picks = redoing(redo, || tune_graph_settings(graph, id, &prompt, device, false))?;
    // On the knobs as picked: the prefill arms decide what a row costs.
    if let Some(race) = BatchRace::start(graph, id, &prompt, device).filter(|r| !r.quiet.waits()) {
        race.finish(graph)?;
    }
    // And on an accelerator, whether decode replays the captured static
    // step (`capture::generate_auto`) or runs the ordinary one.
    if !crate::backend::is_flex(device) {
        crate::onboard::static_step::tune(graph, id, &prompt, 16, device)?;
    }
    Ok(picks)
}

/// [`tune_graph`] short of the races a server leaves for idle time
/// ([`Races`]). `waiting`: somebody waits for this load, so the races of
/// [`tune_placed`] that have no saved choice wait for idle time too
/// ([`defer_at_load`]); where the weights run is still decided here, as the
/// idle races do not move them.
fn tune_graph_settings(
    graph: &mut crate::onboard::Graph,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
    waiting: bool,
) -> Result<Vec<usize>, String> {
    part_shared_picks(id);
    graph.host.set_ways(None);
    graph.host.set_draft_ways(None);
    graph.host.set_wide_draft_ways(None);
    // Where the weights run comes first: every later race times the model as
    // it will be served.
    let provisional = PROVISIONAL.get();
    redoing(false, || tune_placement(graph, id, prompt, device))?;
    PROVISIONAL.set(provisional);
    let sample = Arc::new(LmSample::new(prompt.to_vec(), LM_SAMPLE_STEPS));
    if waiting {
        at_load(|| tune_placed(graph, id, &sample, device))
    } else {
        tune_placed(graph, id, &sample, device)
    }
}

/// The routed pools of `graph`, each once, with their rows' layer numbers
/// and how many experts a token runs in each.
fn routed_pools(graph: &crate::onboard::Graph) -> Vec<(Arc<crate::nn::ExpertPool>, Vec<(usize, usize)>)> {
    let mut out: Vec<(Arc<crate::nn::ExpertPool>, Vec<(usize, usize)>)> = Vec::new();
    for n in &graph.nodes {
        let Some(r) = n.block.routed() else { continue };
        match out.iter_mut().find(|(pool, _)| Arc::ptr_eq(pool, &r.pool)) {
            Some((_, rows)) => rows.push((r.layer, r.way().top_k)),
            None => out.push((Arc::clone(&r.pool), vec![(r.layer, r.way().top_k)])),
        }
    }
    out
}

/// [`tune_graph_settings`] with the weights where they are: on a served model
/// moving them is the placement's.
fn tune_placed(
    graph: &mut crate::onboard::Graph,
    id: &str,
    sample: &Arc<LmSample>,
    device: &burn::tensor::Device,
) -> Result<Vec<usize>, String> {
    let prompt = &sample.prompt[..];
    graph.host.set_ways(None);
    graph.host.set_draft_ways(None);
    graph.host.set_wide_draft_ways(None);
    // Host threads matter to whatever has work on the host.
    if crate::backend::is_flex(device) {
        tune_graph_threads(graph, id, prompt, device)?;
    } else if crate::onboard::place::split(graph) {
        tune_graph_threads(graph, &format!("{id}-split"), prompt, device)?;
    }
    let knobs = graph_knobs(graph, id, device);
    // The sample runs below are the one look at whether the routers choose:
    // counts start here, so placement's races are not in them. Knob arms
    // only ever cap how many experts run, so a union no wider than one
    // token's pick is the same set every time (`mixture::check_hits`).
    let pools = routed_pools(graph);
    pools.iter().for_each(|(pool, _)| drop(pool.take_uses()));
    let graph = &*graph;
    let book = (Ledger::of(id, device), ledger::KNOBS);
    let mut knobs = LmKnobs::new(graph, graph_key(id, crate::onboard::place::split(graph), device), Arc::clone(sample), device.clone(), knobs, book);
    knobs.whereabouts = crate::onboard::place::whereabouts(graph);
    let picks = tune_knobs(&mut knobs)?;
    // Racing the two-pass output layer made a copy of it.
    graph.settle_head();
    let layers: Vec<(usize, Vec<u64>, u64, usize)> = pools
        .iter()
        .flat_map(|(pool, rows)| {
            let (hits, counted) = pool.take_uses();
            rows.iter().map(move |&(l, top_k)| (l, hits.get(l).cloned().unwrap_or_default(), counted.get(l).copied().unwrap_or_default(), top_k))
        })
        .collect();
    crate::onboard::check_hits(&format!("'{id}'"), &layers)?;
    if crate::backend::is_flex(device) {
        tune_team(graph, id, prompt, device)?;
        tune_draft_steps(graph, id, prompt, device)?;
        // On the threads decode runs with.
        tune_kv_cache(graph, id, prompt, device, (knobs, &picks))?;
    }
    // Racing the two-pass output layer, and judging the cache with the picks
    // played again, made a copy of it.
    graph.settle_head();
    // Then speculation's lossy acceptance, on the weights as tuned.
    crate::spec::tune_acceptance(graph, id, prompt, device)?;
    // And whether verification runs the output layer lazily.
    crate::spec::tune_lazy_head(graph, prompt, device)?;
    keep_ways(graph, device)?;
    Ok(picks)
}

/// From here on the graph's decode steps, and those that verify a draft,
/// check the picked threads and team themselves ([`crate::flex::ways`]).
fn keep_ways(graph: &crate::onboard::Graph, device: &burn::tensor::Device) -> Result<(), String> {
    use crate::flex::ways::Ways;
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    if off || !crate::backend::is_flex(device) || std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
        return Ok(());
    }
    let held = |slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>| slot.read().ok().and_then(|p| p.clone());
    let fewer = |pool: &rayon::ThreadPool| {
        let n = pool.current_num_threads();
        (n > 2)
            .then(|| {
                let cpus = crate::backend::cpus_ranked().into_iter().take(n).collect();
                crate::backend::pool_on(cpus, n - 1, pool.install(crate::backend::demoted)).map(Arc::new)
            })
            .transpose()
            .map_err(|e| format!("thread pool: {e}"))
    };
    // Half the threads, and two.
    let few = |pool: &rayon::ThreadPool, other: &Option<Arc<rayon::ThreadPool>>| {
        let n = pool.current_num_threads();
        let mut sizes = vec![n / 2, 2];
        sizes.dedup();
        sizes.retain(|&k| k >= 2 && k + 1 < n && other.as_ref().is_none_or(|p| p.current_num_threads() != k));
        let idle = pool.install(crate::backend::demoted);
        sizes.into_iter().map(|k| pool_of_with(&crate::backend::cpus_ranked(), k, idle).map(Arc::new)).collect::<Result<Vec<_>, _>>()
    };
    let Some(pool) = held(&graph.pool) else { return Ok(()) };
    let less = fewer(&pool)?;
    // Another number of threads is on other cores too: four that lost one of
    // theirs have nowhere to go among themselves.
    let beside = |pool: &rayon::ThreadPool, others: [Option<Arc<rayon::ThreadPool>>; 2]| {
        others.into_iter().flatten().find(|p| p.current_num_threads() != pool.current_num_threads())
    };
    let other = beside(&pool, [held(&graph.draft_pool), held(&graph.prefill_pool)]);
    let small = few(&pool, &other)?;
    graph.host.set_ways(Some(Arc::new(Ways::around(&pool, graph.host.team(), less.clone(), other, small))));
    let Some(draft) = held(&graph.draft_pool) else { return Ok(()) };
    let less_draft = if Arc::ptr_eq(&draft, &pool) { less.clone() } else { fewer(&draft)? };
    let other = beside(&draft, [held(&graph.prefill_pool), Some(Arc::clone(&pool))]);
    let small = few(&draft, &other)?;
    graph.host.set_draft_ways(Some(Arc::new(Ways::around(&draft, graph.host.draft_team(), less_draft, other, small))));
    let Some(wide) = held(&graph.wide_draft_pool) else { return Ok(()) };
    let less = if Arc::ptr_eq(&wide, &pool) { less } else { fewer(&wide)? };
    let other = beside(&wide, [Some(draft), Some(pool)]);
    let small = few(&wide, &other)?;
    graph.host.set_wide_draft_ways(Some(Arc::new(Ways::around(&wide, graph.host.wide_draft_team(), less, other, small))));
    Ok(())
}

/// [`tune_graph`] for a model about to serve, without holding up its first
/// load for a full tune. Weights this machine has tuned: the cached choices
/// are applied to `graph` (a choice the cache lacks, because this graph
/// offers one the tuned copy did not, stays at its default until the idle
/// races). Weights not tuned
/// on the host yet: `queue` puts the full tune in the background
/// ([`crate::init`]) unless one is already pending, and `graph` serves exact
/// settings until the next load.
///
/// The races of the served copy itself never run here: on a busy machine the
/// captured step's held a model's first answer back for nine minutes. Those
/// without a cached verdict are returned, for the caller to advance while
/// nothing wants the model; the default walk and the ordinary step serve
/// meanwhile. So are the knobs of a graph on the card, whole or split between
/// it and the host ([`KnobTuning`]): only the served copy runs its kernels,
/// and what a copy on the host would pick was not timed there. A split
/// model's idle tune is the whole placed tune — its host threads and
/// speculation too, which nothing else ever races for it. How a prompt is best walked depends on the knobs, so weights not
/// tuned yet leave that race to the load that has them.
///
/// # Errors
/// The sample fails.
pub fn tune_served(
    graph: &mut crate::onboard::Graph,
    id: &str,
    prompt: Vec<u32>,
    device: &burn::tensor::Device,
    queue: impl FnOnce(),
) -> Result<Races, String> {
    let mut left = Races::default();
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    part_shared_picks(id);
    if crate::onboard::place::split(graph) {
        // A split model is tuned where it serves, in idle time, like one
        // wholly on the card: no copy elsewhere runs its kernels. Its knobs
        // may already stand final (borrowed, or raced in an earlier load)
        // while its host threads and speculation were never raced at all, so
        // the idle tune is left until a whole one has landed quiet
        // ([`split_tuned`]), not only until the knobs stand.
        let knobs = KnobTuning::new(id, &prompt, device);
        left.knobs = match knobs.put_on(graph) {
            Some((all, busy)) => {
                knobs.quiet.set(all && busy);
                split_idle_left(all, busy, split_tuned(id)).then_some(knobs)
            }
            None => None,
        };
    } else if saved_knobs(&graph_key(id, false, device), crate::backend::runtime_name(device)).is_some() {
        PROVISIONAL.set(false);
        tune_graph_settings(graph, id, &prompt, device, true)?;
        left.knobs = PROVISIONAL.take().then(|| KnobTuning { quiet: Quiet::new(true), ..KnobTuning::new(id, &prompt, device) });
        left.batch = BatchRace::start(graph, id, &prompt, device);
    } else if !crate::backend::is_flex(device) {
        left.knobs = (!off).then(|| KnobTuning::new(id, &prompt, device));
    } else if !background_pending(id) {
        queue();
    }
    if !crate::backend::is_flex(device) {
        left.step = crate::onboard::static_step::Tuning::start(graph, id, &prompt, 16, device).err();
    }
    Ok(left)
}

/// Has a split model's whole idle tune landed on this machine, timed quiet?
/// Its knobs standing final does not say so: they may be borrowed, and its
/// host threads and speculation have no other race. The mark is written by
/// [`KnobTuning::run`] when such a tune ends not provisional; a busy ending
/// leaves it unwritten and the tune queued again.
fn split_tuned(id: &str) -> bool {
    crate::persist::read(&split_tuned_key(id)).is_some()
}

fn split_tuned_key(id: &str) -> String {
    format!("split-tuned-v1-{id}-{}", crate::persist::machine_fingerprint())
}

/// Is a split model's idle tune still owed? `all`: every knob has a pick;
/// `busy`: the picks were timed on a busy machine; `tuned`: [`split_tuned`].
const fn split_idle_left(all: bool, busy: bool, tuned: bool) -> bool {
    !all || busy || !tuned
}

/// Whether an idle server's race has something to go on with, chosen while the
/// machine was busy: only a quiet machine can improve on it, so it waits for
/// one, for as long as the model is loaded.
#[derive(Debug)]
struct Quiet {
    wait: std::sync::atomic::AtomicBool,
    /// When [`Self::ready`] last looked at the load.
    looked: std::sync::Mutex<Option<std::time::Instant>>,
}

impl Quiet {
    const fn new(wait: bool) -> Self {
        Self { wait: std::sync::atomic::AtomicBool::new(wait), looked: std::sync::Mutex::new(None) }
    }

    fn set(&self, wait: bool) {
        self.wait.store(wait, std::sync::atomic::Ordering::Relaxed);
    }

    fn waits(&self) -> bool {
        self.wait.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Is this a time for it? Looks at the load once a minute.
    fn ready(&self) -> bool {
        if !self.waits() {
            return true;
        }
        let mut looked = self.looked.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if looked.is_some_and(|t| t.elapsed().as_secs() < 60) {
            return false;
        }
        *looked = Some(std::time::Instant::now());
        quiet_now()
    }
}

/// What is raced on the served graph itself: the whole placed tune of one on
/// the card, whole or split between it and the host, not yet raced there (it
/// answers with every knob exact until they are), or every choice of
/// [`tune_graph`] that was timed while the machine was busy (it answers with
/// what was chosen then). Those timed on a quiet one are final.
#[derive(Debug)]
pub struct KnobTuning {
    id: String,
    prompt: Vec<u32>,
    device: burn::tensor::Device,
    quiet: Quiet,
    /// What a run that was stopped had of the reference, for the next one, and
    /// where the weights were. Taking it is hundreds of steps: a run that took
    /// it anew each time would be stopped before it got to the first knob.
    kept: std::sync::Mutex<Option<(String, Arc<LmSample>)>>,
}

impl KnobTuning {
    fn new(id: &str, prompt: &[u32], device: &burn::tensor::Device) -> Self {
        Self { id: id.to_string(), prompt: prompt.to_vec(), device: device.clone(), quiet: Quiet::new(false), kept: std::sync::Mutex::default() }
    }

    /// Is this a time for it? What only a quiet machine can improve waits for
    /// one, looking once a minute.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.quiet.ready()
    }

    /// Is something still to be raced, now that [`Self::run`] went through?
    /// Whatever the machine was busy for again: it was quiet when that run
    /// began, not all the way.
    #[must_use]
    pub fn again(&self) -> bool {
        self.quiet.waits()
    }

    /// Put `graph` at the cached picks (a knob without one at exact) without
    /// timing anything. Whether that is all there is to do: picks from a busy
    /// machine are to be raced again, whatever it is now.
    #[cfg(test)]
    fn apply(&self, graph: &mut crate::onboard::Graph) -> bool {
        match self.put_on(graph) {
            Some((all, busy)) => {
                self.quiet.set(all && busy);
                all && !busy
            }
            None => true,
        }
    }

    /// Put `graph` at the cached picks without timing anything, telling
    /// apart what there is: does every knob have a pick, and were they timed
    /// on a busy machine? `None`: auto is off.
    fn put_on(&self, graph: &mut crate::onboard::Graph) -> Option<(bool, bool)> {
        if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        let knobs = graph_knobs(graph, &self.id, &self.device);
        let key = graph_key(&self.id, crate::onboard::place::split(graph), &self.device);
        let left = Ledger::of(&self.id, &self.device).left(ledger::KNOBS);
        let cached = saved_knobs(&key, crate::backend::runtime_name(&self.device))
            .filter(|c| c.picks.iter().all(|(_, s)| *s == 0) || c.loss.is_some_and(|l| ledger::still_fits(l, left)));
        // A knob changed since its pick was saved has no pick: exact
        // until its race, and the race is still to do.
        let pick = |k: &Knob| {
            cached.as_ref().filter(|c| !stale(&c.stamps, k)).and_then(|c| c.picks.iter().find(|(n, _)| *n == k.name)).map(|(_, s)| if *s < k.settings { *s } else { 0 })
        };
        for (k, set) in &knobs {
            set(pick(k).unwrap_or(0));
        }
        // A race that was stopped had taken them out.
        Ledger::of(&self.id, &self.device).debit(ledger::KNOBS, cached.as_ref().and_then(|c| c.loss).unwrap_or(0.0));
        Some((cached.is_some() && knobs.iter().all(|(k, _)| pick(k).is_some()), cached.as_ref().is_some_and(|c| c.passing(&crate::onboard::place::whereabouts(graph)))))
    }

    /// Race them on `graph` itself until `stop` says that something wants the
    /// model; asked before every part of a run. Nothing moves meanwhile.
    /// `None`: stopped, to be run again, and the graph as it was.
    ///
    /// # Errors
    /// A sample fails.
    pub fn run(&self, graph: &mut crate::onboard::Graph, stop: fn() -> bool) -> Result<Option<Vec<usize>>, String> {
        let split = crate::onboard::place::split(graph);
        let before = Before::of(graph, Ledger::of(&self.id, &self.device));
        let plan = crate::onboard::place::whereabouts(graph).plan;
        let kept = |new| std::mem::replace(&mut *self.kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner), new);
        let sample = kept(None).filter(|(p, _)| *p == plan).map_or_else(|| Arc::new(LmSample::new(self.prompt.clone(), LM_SAMPLE_STEPS)), |k| k.1);
        PROVISIONAL.set(false);
        crate::onboard::place::hold(graph, true);
        // The whole placed tune, split or not: a split model's host threads
        // and speculation are raced nowhere else, and leaving them out kept
        // its first choices for good. Each leg reads its own saved pick
        // first, so a redo for busy knobs does not re-race what stands.
        let done = crate::init::interruptible(stop, || redoing(true, || tune_placed(graph, &self.id, &sample, &self.device)));
        crate::onboard::place::release(graph);
        if matches!(done, Some(Ok(_))) {
            let provisional = PROVISIONAL.take();
            self.quiet.set(provisional);
            if split && !provisional {
                crate::persist::write(&split_tuned_key(&self.id), "1");
            }
        } else {
            if done.is_none() {
                kept(Some((plan, sample)));
            }
            // Somebody waits for it: nothing is built or run for this.
            let t = std::time::Instant::now();
            before.put_back(graph);
            self.put_on(graph);
            graph.settle_head();
            if trace_on() {
                eprintln!("auto: a redo gave way; as it was in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
        done.transpose()
    }
}

/// What a graph decodes with besides its knobs, as [`KnobTuning::run`]
/// found it.
struct Before {
    pool: Option<Arc<rayon::ThreadPool>>,
    prefill_pool: Option<Arc<rayon::ThreadPool>>,
    draft_pool: Option<Arc<rayon::ThreadPool>>,
    wide_draft_pool: Option<Arc<rayon::ThreadPool>>,
    team: bool,
    draft_team: bool,
    wide_draft_team: bool,
    kv_half_from: usize,
    kv_e4m3_from: usize,
    /// What that cache loses, in the ledger it is entered in.
    kv_loss: (Ledger, f64),
    ways: Option<Arc<crate::flex::ways::Ways>>,
    draft_ways: Option<Arc<crate::flex::ways::Ways>>,
    wide_draft_ways: Option<Arc<crate::flex::ways::Ways>>,
}

impl Before {
    fn of(graph: &crate::onboard::Graph, ledger: Ledger) -> Self {
        let pool = |slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>| slot.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        Self {
            pool: pool(&graph.pool),
            prefill_pool: pool(&graph.prefill_pool),
            draft_pool: pool(&graph.draft_pool),
            wide_draft_pool: pool(&graph.wide_draft_pool),
            team: graph.host.team(),
            draft_team: graph.host.draft_team(),
            wide_draft_team: graph.host.wide_draft_team(),
            kv_half_from: graph.host.kv_half_from(),
            kv_e4m3_from: graph.host.kv_e4m3_from(),
            kv_loss: { let loss = ledger.entry(ledger::KV_CACHE); (ledger, loss) },
            ways: graph.host.ways(),
            draft_ways: graph.host.draft_ways(),
            wide_draft_ways: graph.host.wide_draft_ways(),
        }
    }

    fn put_back(self, graph: &crate::onboard::Graph) {
        *graph.pool.write().unwrap_or_else(std::sync::PoisonError::into_inner) = self.pool;
        *graph.prefill_pool.write().unwrap_or_else(std::sync::PoisonError::into_inner) = self.prefill_pool;
        *graph.draft_pool.write().unwrap_or_else(std::sync::PoisonError::into_inner) = self.draft_pool;
        *graph.wide_draft_pool.write().unwrap_or_else(std::sync::PoisonError::into_inner) = self.wide_draft_pool;
        graph.host.set_team(self.team);
        graph.host.set_draft_team(self.draft_team);
        graph.host.set_wide_draft_team(self.wide_draft_team);
        graph.host.set_kv_half_from(self.kv_half_from);
        graph.host.set_kv_e4m3_from(self.kv_e4m3_from);
        self.kv_loss.0.debit(ledger::KV_CACHE, self.kv_loss.1);
        graph.host.set_ways(self.ways);
        graph.host.set_draft_ways(self.draft_ways);
        graph.host.set_wide_draft_ways(self.wide_draft_ways);
    }
}

/// The graph's host pools: the fastest of pinned pools over the fastest
/// 2, 4, 8, … CPUs (V-cache CCD first, see [`crate::backend::cpus_ranked`])
/// and the whole machine, raced twice: on the sample's decode for
/// [`crate::onboard::Graph::pool`] and on a prompt-sized prefill for
/// [`crate::onboard::Graph::prefill_pool`] (a decode step is bandwidth-bound
/// and may tie at half the cores; a prompt is compute-bound and must not
/// inherit that verdict). Cached per weights × machine. Run from [`crate::init`]'s
/// idle-priority background the timing would be meaningless: there the
/// pools are left alone and nothing is persisted.
fn tune_graph_threads(
    graph: &crate::onboard::Graph,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
) -> Result<(), String> {
    if std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
        return Ok(());
    }
    let fp = crate::persist::cpu_fingerprint();
    let ranked = crate::backend::cpus_ranked();
    let sample = LmSample::new(prompt.to_vec(), LM_SAMPLE_STEPS);
    let (n, normal) = race_threads(&|p| graph.use_pool(&graph.pool, p), &format!("threads-graph-v3-{id}-{fp}"), "graph decode", &|| {
        sample.run(graph, device).map(|_| ())
    })?;
    let pool = Arc::new(pool_of_with(&ranked, n, !normal)?);
    graph.use_pool(&graph.pool, &pool);
    // Until they are timed themselves ([`tune_draft_steps`]).
    graph.use_pool(&graph.draft_pool, &pool);
    graph.host.set_draft_team(false);
    graph.use_pool(&graph.wide_draft_pool, &pool);
    graph.host.set_wide_draft_team(false);
    // A prompt of PREFILL_SAMPLE tokens (the sample prompt repeated): the
    // shape whose throughput prefill needs.
    let long: Vec<u32> = prompt.iter().copied().cycle().take(PREFILL_SAMPLE).collect();
    let (n, normal) =
        race_threads(&|p| graph.use_pool(&graph.prefill_pool, p), &format!("threads-prefill-graph-v2-{id}-{fp}"), "graph prefill", &|| {
            use crate::models::CausalLm as _;
            let mut c = graph.new_cache();
            graph
                .forward(&long, 0, &mut c, device)
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .map(|_| ())
                .map_err(|e| format!("{e:?}"))
        })?;
    graph.set_pool(&graph.prefill_pool, pool_of_with(&ranked, n, !normal)?);
    Ok(())
}

/// One way of sharing a step's work out, as raced and as saved: `<threads>`,
/// then `team` (one parallel region, [`crate::flex::team`]) and `idle` (the
/// idle priority) where they hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StepWay {
    threads: usize,
    team: bool,
    idle: bool,
}

impl StepWay {
    fn parse(v: &str) -> Option<Self> {
        let mut it = v.split_whitespace();
        let threads = it.next()?.parse().ok().filter(|n| *n > 0)?;
        let words: Vec<&str> = it.collect();
        Some(Self { threads, team: words.contains(&"team"), idle: words.contains(&"idle") })
    }
}

impl std::fmt::Display for StepWay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}{}", self.threads, if self.team { " team" } else { "" }, if self.idle { " idle" } else { "" })
    }
}

/// Ways this close to the fastest are as fast: a race on a machine in use
/// tells no less apart.
const STEP_TIE: f64 = 0.03;

/// Of `ways` with their times: the fastest, or one on fewer threads that is
/// as fast ([`STEP_TIE`]). It leaves other programs more cores, and loses
/// less when one of them is taken: every kernel waits for the slowest thread.
/// On as many threads rayon calls go before a team, which spins.
fn best_step_way(ways: &[StepWay], times: &[f64]) -> usize {
    let best = times.iter().copied().fold(f64::MAX, f64::min);
    (0..ways.len()).filter(|&i| times[i] <= best * (1.0 + STEP_TIE)).min_by_key(|&i| (ways[i].threads, ways[i].team)).unwrap_or(0)
}

/// Thread counts a team is raced at: a region's cost per kernel does not
/// grow with its width, so its best one can differ from that of rayon calls.
/// One and two short of every core are in: the thread driving the card and
/// the host's own work need somewhere to run, and on a split model every
/// kernel waits for the slowest thread (llama.cpp on 16 cores: 16 threads
/// 1.4 to 1.8 tok/s, 8 threads 42.6 to 46.2).
fn team_sizes() -> impl Iterator<Item = usize> {
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let mut sizes: Vec<usize> = std::iter::successors(Some(4usize), |n| n.checked_mul(2)).take_while(|n| *n < all).collect();
    sizes.extend([all.saturating_sub(2), all.saturating_sub(1), all]);
    sizes.retain(|&n| n >= 1);
    sizes.sort_unstable();
    sizes.dedup();
    sizes.into_iter()
}

/// Thread counts [`race_threads`] races on `all` cores: powers of two, every
/// core, and one and two short of every core, for the driver thread and the
/// host's work beside the pool ([`team_sizes`] says why).
fn thread_counts(all: usize) -> Vec<usize> {
    let mut counts: Vec<usize> = std::iter::successors(Some(2usize), |n| n.checked_mul(2)).take_while(|n| *n < all).collect();
    counts.extend([all.saturating_sub(2), all.saturating_sub(1), all]);
    counts.retain(|&n| (1..=all).contains(&n));
    counts.sort_unstable();
    counts.dedup();
    counts
}

/// Each arm's best time for its steps of `widths` rows after the prompt, with
/// what the load was meanwhile. `set` puts an arm on the graph. In turns,
/// there and back, so what else the machine does falls on all of them; one
/// that is hopeless is not run again.
fn time_steps(
    graph: &crate::onboard::Graph,
    prompt: &[u32],
    device: &burn::tensor::Device,
    widths: &[usize],
    (arms, set): (usize, &dyn Fn(usize)),
) -> Result<(Vec<f64>, Load), String> {
    use crate::{models::CausalLm as _, spec::SpecCache as _};
    const ROUNDS: usize = 4;
    /// Rounds that do not count: threads start, and the kernels race their
    /// own variants per thread count, which took a fast arm three times as
    /// long as it takes afterwards.
    const COLD: usize = 1;
    /// Slower than the best by this: out.
    const HOPELESS: f64 = 1.5;
    let host = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"));
    let ids: Vec<u32> = prompt.iter().copied().cycle().take(prompt.len() + crate::spec::MAX_WINDOW + 1).collect();
    set(0);
    let mut filled = graph.new_cache();
    host(graph.forward(prompt, 0, &mut filled, device))?;
    let run = || -> Result<f64, String> {
        let mut c = filled.snapshot();
        let (mut at, mut secs) = (prompt.len(), 0.0);
        // The first step wakes the threads and copies the cache.
        for (i, &rows) in widths[..1].iter().chain(widths).enumerate() {
            let ids = &ids[i % prompt.len()..][..rows];
            let t = std::time::Instant::now();
            host(if rows == 1 { graph.forward(ids, at, &mut c, device) } else { graph.forward_rows(ids, at, &mut c, device) })?;
            if i > 0 {
                secs += t.elapsed().as_secs_f64();
            }
            at += rows;
        }
        Ok(secs)
    };
    let mut times = vec![f64::MAX; arms];
    let mut load = Load::watch();
    for round in 0..COLD + ROUNDS {
        let best = times.iter().copied().fold(f64::MAX, f64::min);
        for i in 0..arms {
            let i = if round % 2 == 0 { i } else { arms - 1 - i };
            if round <= COLD || times[i] < best * HOPELESS {
                set(i);
                let secs = run()?;
                if round >= COLD {
                    times[i] = times[i].min(secs);
                }
            }
        }
        load.look();
    }
    Ok((times, load))
}

/// Race one parallel region per decode step ([`crate::flex::team`]) against
/// separate rayon calls: the calls on the raced decode pool, the region at
/// every one of [`team_sizes`]. Same kernels, same results, so time alone
/// decides ([`best_step_way`]). Cached like the thread counts.
fn tune_team(
    graph: &crate::onboard::Graph,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
) -> Result<(), String> {
    /// Decode steps per timed run.
    const STEPS: usize = 16;
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    if off || prompt.is_empty() || std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
        return Ok(());
    }
    let key = format!("decode-team-v2-{id}-{}", crate::persist::cpu_fingerprint());
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let ranked = crate::backend::cpus_ranked();
    if let Some(v) = crate::persist::read(&key) {
        let mut it = v.split_whitespace();
        if let Some(n) = it.next().and_then(|n| n.parse::<usize>().ok())
            && settled(it.next().is_some())
        {
            // On the cores there are now.
            let n = n.min(all);
            if n > 0 {
                graph.set_pool(&graph.pool, pool_of(&ranked, n)?);
            }
            graph.host.set_team(n > 0);
            return Ok(());
        }
    }
    if defer_at_load() {
        return Ok(());
    }
    let raced = graph.pool.read().ok().and_then(|p| p.clone());
    let calls = raced.as_ref().map_or(all, |p| p.current_num_threads());
    let mut ways = vec![StepWay { threads: calls, team: false, idle: false }];
    let mut pools = vec![raced];
    for threads in team_sizes() {
        ways.push(StepWay { threads, team: true, idle: false });
        pools.push(Some(Arc::new(pool_of(&ranked, threads)?)));
    }
    let set = |i: usize| {
        if let Ok(mut g) = graph.pool.write() {
            g.clone_from(&pools[i]);
        }
        graph.host.set_team(ways[i].team);
    };
    let (times, load) = time_steps(graph, prompt, device, &[1; STEPS], (ways.len(), &set))?;
    let i = best_step_way(&ways, &times);
    set(i);
    if trace_on() {
        eprintln!("auto: decode steps {} -> {}", trace_ways(&ways, &times), ways[i]);
    }
    // 0: rayon calls on the raced pool.
    crate::persist::write(&key, &format!("{}{}", if i > 0 { ways[i].threads } else { 0 }, load.mark()));
    Ok(())
}

fn trace_ways(ways: &[StepWay], times: &[f64]) -> String {
    ways.iter().zip(times).map(|(w, t)| format!("[{w}: {:.1} ms]", t * 1e3)).collect::<Vec<_>>().join(" ")
}

/// Race the threads and the team of the steps that verify a draft. A step of
/// one row is over once memory has delivered the weights, on four threads
/// about as soon as on eight; one of several rows computes more on the same
/// bytes and takes half as long again on the four (LFM2.5 and qwen2.5 on eight
/// cores, 2026-12-25). Racing only the former gave the latter its threads too.
///
/// The wide steps (six rows and more, up to [`crate::spec::MAX_WINDOW`] plus
/// one) are raced apart from the short ones: they compute more still on the
/// same bytes, so a larger team can pay there where it does not for a short
/// draft, and one pick for both would be a compromise neither chose. On
/// LFM2.5 the larger team won at nine rows as at five; whether another
/// model's picks differ between the bands is what the two races now say.
///
/// Rayon calls on the raced decode pool, and calls and a team at each of
/// [`team_sizes`]; [`best_step_way`] decides each band. A load never waits
/// for this: a tune saved before there was such a race goes on with the
/// decode pool until the server is idle, and one saved before the wide band
/// keeps its short pick meanwhile and races only the wide steps when idle.
/// Cached like the thread counts, both picks in the one entry.
fn tune_draft_steps(
    graph: &crate::onboard::Graph,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
) -> Result<(), String> {
    /// Rows of the timed short steps: short drafts are the common ones.
    const WIDTHS: [usize; 9] = [2, 3, 5, 2, 3, 5, 2, 3, 5];
    /// Rows of the timed wide steps, the band's ends and between: each is
    /// longer than a short one, so fewer of them time as much work.
    const WIDE_WIDTHS: [usize; 4] = [6, 9, 7, 9];
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    if off || prompt.is_empty() || std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
        return Ok(());
    }
    let fp = crate::persist::cpu_fingerprint();
    let key = format!("draft-steps-v2-{id}-{fp}");
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let ranked = crate::backend::cpus_ranked();
    // The same threads as plain steps have where it is the same way: they
    // stay awake from one step to the next.
    let pool = |w: &StepWay| -> Result<Arc<rayon::ThreadPool>, String> {
        let plain = graph.pool.read().ok().and_then(|p| p.clone());
        match plain.filter(|p| p.current_num_threads() == w.threads && p.install(crate::backend::demoted) == w.idle) {
            Some(p) => Ok(p),
            None => pool_of_with(&ranked, w.threads, w.idle).map(Arc::new),
        }
    };
    let apply = |slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>, set_team: &dyn Fn(bool), way: &StepWay| -> Result<(), String> {
        graph.use_pool(slot, &pool(way)?);
        set_team(way.team);
        Ok(())
    };
    let clamp = |w: StepWay| StepWay { threads: w.threads.min(all), ..w };
    // A wide pick of `None` is a tune from before the wide band: its short
    // pick stands, and the wide steps run with it until they are raced.
    let saved = crate::persist::read(&key)
        .and_then(|v| parse_draft_steps(&v).map(|p| (v, p)))
        .or_else(|| crate::persist::read(&format!("draft-steps-v1-{id}-{fp}")).and_then(|v| parse_draft_steps(&v).map(|p| (v, p))));
    let mut kept = None;
    if let Some((v, (short, wide))) = saved {
        if settled(v.ends_with(" busy")) {
            let (short, wide) = (clamp(short), wide.map(clamp));
            apply(&graph.draft_pool, &|on| graph.host.set_draft_team(on), &short)?;
            apply(&graph.wide_draft_pool, &|on| graph.host.set_wide_draft_team(on), &wide.unwrap_or(short))?;
            if wide.is_some() {
                return Ok(());
            }
            if AT_LOAD.get() {
                PROVISIONAL.set(true);
                return Ok(());
            }
            kept = Some(short);
        }
    } else if defer_at_load() {
        return Ok(());
    }
    let raced = graph.draft_pool.read().ok().and_then(|p| p.clone());
    // Their priority is the decode pool's, as raced; a team has the normal one.
    let idle = raced.as_ref().is_some_and(|p| p.install(crate::backend::demoted));
    let mut ways: Vec<StepWay> = team_sizes().flat_map(|threads| [StepWay { threads, team: false, idle }, StepWay { threads, team: true, idle: false }]).collect();
    if let Some(p) = &raced
        && !team_sizes().any(|n| n == p.current_num_threads())
    {
        ways.push(StepWay { threads: p.current_num_threads(), team: false, idle });
    }
    let pools = ways.iter().map(pool).collect::<Result<Vec<_>, _>>()?;
    let race = |widths: &[usize], slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>, set_team: &dyn Fn(bool), what: &str| -> Result<(StepWay, Load), String> {
        let set = |i: usize| {
            graph.use_pool(slot, &pools[i]);
            set_team(ways[i].team);
        };
        let (times, load) = time_steps(graph, prompt, device, widths, (ways.len(), &set))?;
        let i = best_step_way(&ways, &times);
        set(i);
        if trace_on() {
            eprintln!("auto: {what} {} -> {}", trace_ways(&ways, &times), ways[i]);
        }
        Ok((ways[i], load))
    };
    let mut busy = false;
    let short = match kept {
        Some(short) => short,
        None => {
            let (way, load) = race(&WIDTHS, &graph.draft_pool, &|on| graph.host.set_draft_team(on), "steps that verify a draft")?;
            busy |= load.mark() == " busy";
            way
        }
    };
    let (wide, load) = race(&WIDE_WIDTHS, &graph.wide_draft_pool, &|on| graph.host.set_wide_draft_team(on), "wide steps that verify a draft")?;
    busy |= load.mark() == " busy";
    crate::persist::write(&key, &format!("{short} | {wide}{}", if busy { " busy" } else { "" }));
    Ok(())
}

/// The picks [`tune_draft_steps`] saved: the short steps' and the wide
/// steps', the latter `None` in an entry from before the wide band.
fn parse_draft_steps(v: &str) -> Option<(StepWay, Option<StepWay>)> {
    let mut it = v.split('|');
    let short = StepWay::parse(it.next()?)?;
    match it.next() {
        None => Some((short, None)),
        Some(wide) if it.next().is_none() => Some((short, Some(StepWay::parse(wide)?))),
        Some(_) => None,
    }
}

/// Cache lengths [`tune_kv_cache`] times a decode step at.
const KV_LENGTHS: [usize; 5] = [128, 512, 1024, 2048, 4096];

/// From how many tokens on the host keeps the key/value cache in f16
/// ([`crate::flex::switches::Profile::kv_half_from`]). Rounding is judged
/// once, with every row f16, and has to fit in what the model's other
/// choices leave of the quality budget ([`crate::ledger::KV_CACHE`]): it is
/// charged what it adds to the loss of the `knobs` as picked against the
/// exact model. Not its distance from the picked model, where whatever moves
/// the last bits moves the rounding of the activations: noise of a millionth
/// on the cache measured the same 0.8% as f16 (OLMoE, qwen2.5). Speed is timed
/// on decode steps, plain ones and ones that verify a draft, at each of
/// [`KV_LENGTHS`]: a short cache lies in the processor's caches, where
/// widening is an extra, a long one is streamed from memory, where half the
/// bytes are half the time. f16 is taken from the shortest length from which
/// it is nowhere slower; at the same speed too, for half the memory.
/// Cached like the thread counts.
fn tune_kv_cache(
    graph: &crate::onboard::Graph,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
    (mut knobs, picks): (LmKnobs<'_, crate::onboard::Graph>, &[usize]),
) -> Result<(), String> {
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    if off || prompt.is_empty() || std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
        return Ok(());
    }
    let key = format!("kv-cache-v1-{id}-{}", crate::persist::cpu_fingerprint());
    let ledger = Ledger::of(id, device);
    if let Some(v) = crate::persist::read(&key) {
        let mut it = v.split_whitespace();
        if let (Some(from), Some(loss)) = (it.next().and_then(|n| n.parse().ok()), it.next().and_then(|n| n.parse::<f64>().ok()))
            && settled(it.next().is_some())
            && (from == usize::MAX || ledger.still_fits(ledger::KV_CACHE, loss))
        {
            graph.host.set_kv_half_from(from);
            ledger.debit(ledger::KV_CACHE, if from == usize::MAX { 0.0 } else { loss });
            return Ok(());
        }
    }
    if defer_at_load() {
        graph.host.set_kv_half_from(usize::MAX);
        ledger.debit(ledger::KV_CACHE, 0.0);
        return Ok(());
    }
    let set = |half: bool| graph.host.set_kv_half_from(if half { 0 } else { usize::MAX });
    set(false);
    ledger.debit(ledger::KV_CACHE, 0.0);
    let left = ledger.left(ledger::KV_CACHE);
    // Speed first, it is the cheaper of the two.
    let mut load = Load::watch();
    let times = time_kv_cache(graph, prompt, device, &set)?;
    load.look();
    let gains: Vec<(usize, f64)> = times.iter().map(|&(rows, full, half)| (rows, full / half - 1.0)).collect();
    let mut loss = 0.0;
    let mut from = half_from(&gains, 0.0);
    if from < usize::MAX {
        // Both against exact, so within what the knobs may lose.
        QUALITY_LEFT.set(ledger.left(ledger::KNOBS));
        let host = Arc::clone(&graph.host);
        knobs.knobs.push((
            Knob { name: "host-kv-half".into(), settings: 2, raced_inside: false },
            Box::new(move |s| host.set_kv_half_from(if s == 1 { 0 } else { usize::MAX })),
        ));
        knobs.set.borrow_mut().push(0);
        let mut lost = |half: usize| {
            let picks: Vec<usize> = picks.iter().copied().chain([half]).collect();
            judge_picks(&mut knobs, &picks).map(|l| l.0)
        };
        // One that fails to run is not taken.
        loss = match (lost(0), lost(1)) {
            (Ok(full), Ok(half)) if half.is_finite() => (half - full).max(0.0),
            _ => f64::INFINITY,
        };
        from = if ledger::fits(loss, left) { half_from(&gains, loss) } else { usize::MAX };
    }
    graph.host.set_kv_half_from(from);
    if trace_on() {
        eprintln!("auto: kv cache (tokens, f32 ms, f16 ms a step) {times:.2?}, f16 loses {:.3}% of {:.3}% left -> f16 from {from}", loss * 100.0, left * 100.0);
    }
    if from == usize::MAX {
        loss = 0.0;
    }
    ledger.debit(ledger::KV_CACHE, loss);
    load.look();
    crate::persist::write(&key, &format!("{from} {loss}{}", load.mark()));
    Ok(())
}

/// The tokens to keep a cache in f16 from, given its gain in speed at
/// several lengths (shortest first) and its quality loss: the first length
/// from which on every gain pays for the loss or, at a loss of nothing
/// measurable, is no slowdown. 0 if that is the first of them all.
fn half_from(gains: &[(usize, f64)], loss: f64) -> usize {
    let pays = |gain: f64| take_faster(gain, Some(loss), 0.0) || gain > -KNOB_SPEED_MARGIN && loss < KNOB_SPEED_MARGIN;
    let short = gains.iter().rposition(|&(_, g)| !pays(g)).map_or(0, |i| i + 1);
    match gains.get(short) {
        Some(_) if short == 0 => 0,
        Some(&(rows, _)) => rows,
        None => usize::MAX,
    }
}

/// Milliseconds of a plain step and one that verifies a draft, together, with
/// an f32 and an f16 cache of each of [`KV_LENGTHS`] the model was trained for
/// and memory has room for. Both read the one cache, each row all of it.
fn time_kv_cache(graph: &crate::onboard::Graph, prompt: &[u32], device: &burn::tensor::Device, set: &dyn Fn(bool)) -> Result<Vec<(usize, f64, f64)>, String> {
    use crate::models::CausalLm as _;
    use crate::spec::SpecCache as _;
    /// Steps of an arm before the other's turn, and turns.
    const STEPS: usize = 4;
    const TURNS: usize = 6;
    /// Rows of the two kinds: a short draft is the common one.
    const KINDS: [usize; 2] = [1, 3];
    const TURN_ROWS: usize = STEPS * (KINDS[0] + KINDS[1]);
    let mut seed = graph.new_cache();
    host_rows(graph.forward(prompt, 0, &mut seed, device))?;
    let per_row = seed.bytes() / prompt.len() as u64;
    let mut times = Vec::new();
    for rows in KV_LENGTHS {
        let long = rows + TURN_ROWS * TURNS;
        // Both arms' caches, and as much again while they are made.
        let fits = mem_available_bytes().is_none_or(|free| 3 * per_row * long as u64 <= free / 2);
        if !fits || graph.max_positions.is_some_and(|m| long > m) {
            break;
        }
        let mut arms = Vec::new();
        for half in [false, true] {
            set(half);
            let Some(mut cache) = seed.stretched(rows) else { return Ok(Vec::new()) };
            cache.reserve(long);
            arms.push((half, cache, [f64::MAX; KINDS.len()]));
        }
        for turn in 0..TURNS {
            for (half, cache, best) in &mut arms {
                set(*half);
                let mut at = rows + turn * TURN_ROWS;
                for (kind, best) in KINDS.into_iter().zip(best) {
                    for i in 0..STEPS {
                        let ids: Vec<u32> = prompt.iter().copied().cycle().skip(at % prompt.len()).take(kind).collect();
                        let t = std::time::Instant::now();
                        host_rows(if kind == 1 { graph.forward(&ids, at, cache, device) } else { graph.forward_rows(&ids, at, cache, device) })?;
                        // The first step after the other arm's finds that one's
                        // rows in the processor's caches, the first of a kind
                        // its threads asleep.
                        if i > 0 {
                            *best = best.min(t.elapsed().as_secs_f64() * 1e3);
                        }
                        at += kind;
                    }
                }
            }
        }
        set(false);
        times.push((rows, arms[0].2.iter().sum(), arms[1].2.iter().sum()));
    }
    Ok(times)
}

/// The race of how many prompt rows one forward walks the graph with at a
/// time: [`crate::flex::switches::MICRO_BATCH_STEPS`] on the host,
/// [`crate::flex::switches::DEVICE_BATCH_STEPS`] on an accelerator, up to the
/// pieces the decode drivers cut a prompt into
/// ([`crate::decode::prefill_chunk_len`]), or on a card that holds the whole
/// model up to the widest its free memory has room for
/// ([`crate::onboard::place::widest`]). Lossless (the same rows in smaller
/// walks), so time alone decides.
///
/// One piece weeds out the sizes more than [`RACE_CLEAR_GAP`] behind. The
/// rest take turns over a prompt of [`Self::ROWS`], most of which reads
/// cached rows as a first piece does not, until one is resolved ahead of the
/// others or [`Self::ROUNDS`] are over; then the best median has it. (The
/// best of two first pieces changed its mind between two runs of the same
/// code, and long prompts lost 8%.)
///
/// Cached per weights x device x machine; what was timed on a busy machine
/// serves until a quiet server has the time to do it again, never a load. It runs in pieces
/// ([`Self::advance`]), so that a server can race it while nobody wants the
/// model.
#[derive(Debug)]
pub struct BatchRace {
    pub(crate) key: String,
    device: burn::tensor::Device,
    pub(crate) steps: Vec<usize>,
    /// The timed prompt, and the piece of it a driver feeds at once.
    long: Vec<u32>,
    chunk: usize,
    warm: bool,
    /// Seconds of the first piece, size by size.
    first: Vec<f64>,
    /// Seconds of the whole prompt in every round, by size.
    times: Vec<Vec<f64>>,
    /// Sizes (places in `steps`) still in the race.
    left: Vec<usize>,
    load: Load,
    quiet: Quiet,
}

impl BatchRace {
    /// Rows of the timed prompt: a long one, as sessions time them.
    const ROWS: usize = 4096;
    /// Fewest and most rounds over it.
    const ROUNDS: (usize, usize) = (3, 7);

    /// Applies the size this machine has for the weights `id` on `device`,
    /// and returns the race still to be run: there is none yet, or it was
    /// timed while the machine was busy ([`Self::ready`]). `None`: nothing to
    /// race. Left alone in the idle-priority background, like the thread
    /// counts.
    fn start(graph: &crate::onboard::Graph, id: &str, prompt: &[u32], device: &burn::tensor::Device) -> Option<Self> {
        if std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) {
            return None;
        }
        Self::start_on(graph, id, prompt, device)
    }

    /// [`Self::start`] on whatever thread.
    pub(crate) fn start_on(graph: &crate::onboard::Graph, id: &str, prompt: &[u32], device: &burn::tensor::Device) -> Option<Self> {
        let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
        let host = crate::backend::is_flex(device);
        // A model whose weights are not all on the card keeps its placement's
        // piece size.
        if off || prompt.is_empty() || !(host || graph.advances_in_pieces()) || (!host && crate::onboard::place::split(graph)) {
            return None;
        }
        let rows = Self::ROWS.min(graph.max_positions.unwrap_or(usize::MAX));
        let chunk = if host { None } else { crate::onboard::place::widest(graph) };
        let chunk = chunk.unwrap_or_else(crate::decode::prefill_chunk_len).min(rows);
        let steps = Self::sizes(host, chunk);
        let machine = if host { crate::persist::cpu_fingerprint() } else { crate::persist::machine_fingerprint().to_string() };
        let what = if host { "prompt-batch-v1" } else { "prompt-piece-v1" };
        let key = format!("{what}-{id}-{chunk}-{}-{machine}", crate::backend::runtime_name(device));
        let had = crate::persist::read(&key).as_deref().and_then(|v| Self::saved(v, &steps));
        if let Some((n, was_busy)) = had {
            Self::set(graph, host, n);
            if !was_busy {
                return None;
            }
        }
        if steps.len() < 2 {
            return None;
        }
        let long = prompt.iter().copied().cycle().take(rows).collect();
        let mut race = Self { key, device: device.clone(), steps, long, chunk, warm: false, first: Vec::new(), times: Vec::new(), left: Vec::new(), load: Load::default(), quiet: Quiet::new(had.is_some()) };
        race.restart();
        Some(race)
    }

    /// The sizes worth timing on pieces of `chunk` rows: one of those that
    /// hold a piece whole is enough.
    fn sizes(host: bool, chunk: usize) -> Vec<usize> {
        use crate::flex::switches::{DEVICE_BATCH_STEPS, MICRO_BATCH_STEPS};
        let all: &[usize] = if host { &MICRO_BATCH_STEPS } else { &DEVICE_BATCH_STEPS };
        let smaller = all.iter().take_while(|&&n| n < chunk).count();
        all[..all.len().min(smaller + 1)].to_vec()
    }

    /// `"<rows>"`, or `"<rows> busy"` timed on a busy machine.
    fn saved(v: &str, steps: &[usize]) -> Option<(usize, bool)> {
        let mut it = v.split_whitespace();
        let n = it.next()?.parse().ok().filter(|n| steps.contains(n))?;
        Some((n, it.next().is_some()))
    }

    /// Walk `n` rows at a time. A placed graph is fed pieces of that size and
    /// has its reserve made for them, which the card may lack the room for:
    /// whether it is `n` now.
    fn set(graph: &crate::onboard::Graph, host: bool, n: usize) -> bool {
        if host {
            graph.host.set_micro_batch(n);
        } else if let Some(fed) = crate::onboard::place::feed(graph, n) {
            return fed == n;
        } else {
            graph.host.set_device_batch(n);
        }
        true
    }

    /// Is this a time for it? Once it has begun it goes on: whether the
    /// machine stayed quiet is seen at its end.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.warm || self.quiet.ready()
    }

    /// Is it to be run once more, now that it settled on a size? The machine
    /// was busy meanwhile.
    #[must_use]
    pub fn again(&self) -> bool {
        self.quiet.waits()
    }

    /// Start over: the graph's weights moved, so what was timed no longer
    /// holds.
    pub fn restart(&mut self) {
        self.warm = false;
        self.first.clear();
        self.times = vec![Vec::new(); self.steps.len()];
        self.left = (0..self.steps.len()).collect();
    }

    /// Run on: the warm-up (the kernels each size meets first are raced
    /// around it), then the timed passes, until `stop` says so. It is asked
    /// at every walk of the graph; the pass it interrupts is run again.
    /// `Some`: the size it settled on, set and saved. Until then `graph`
    /// walks as it did before.
    ///
    /// # Errors
    /// A forward fails, or the model's weights are no longer together on the
    /// card and its placement sets the pieces: nothing is cached.
    pub fn advance(&mut self, graph: &crate::onboard::Graph, stop: &dyn Fn() -> bool) -> Result<Option<usize>, String> {
        let host = crate::backend::is_flex(&self.device);
        if !host && crate::onboard::place::split(graph) {
            return Err("the weights are on two devices now".into());
        }
        let before = if host { graph.host.micro_batch() } else { crate::onboard::place::fed(graph).unwrap_or_else(|| graph.host.device_batch()) };
        let r = self.piece(graph, host, stop);
        if let Ok(Some(n)) = r {
            Self::set(graph, host, n);
            if trace_on() {
                eprintln!("auto: graph prompt micro-batch {:?}: first piece {:?} s, {} rows {:?} s -> {n}", self.steps, self.first, self.long.len(), self.times);
            }
            let mark = self.load.mark();
            crate::persist::write(&self.key, &format!("{n}{mark}"));
            self.quiet.set(!mark.is_empty());
            if self.again() {
                self.restart();
            }
        } else {
            Self::set(graph, host, before);
        }
        r
    }

    /// Seconds the first `rows` of the prompt take `n` at a time, fed as the
    /// decode drivers feed them; `None`: stopped.
    fn pass(&self, graph: &crate::onboard::Graph, host: bool, rows: usize, n: usize, stop: &dyn Fn() -> bool) -> Result<Option<f64>, String> {
        use crate::models::CausalLm as _;
        if !Self::set(graph, host, n) {
            return Err(format!("the card no longer has room for prompt pieces of {n} tokens"));
        }
        if !host {
            // The size before took other pages: the first walk opens this
            // one's, and is not timed.
            graph.forward(&self.long[..n.min(rows)], 0, &mut graph.new_cache(), &self.device).into_data();
        }
        let t = std::time::Instant::now();
        let (mut cache, mut past) = (graph.new_cache(), 0);
        // Walk by walk, as one forward of the whole piece would.
        for walk in self.long[..rows].chunks(self.chunk).flat_map(|piece| piece.chunks(n)) {
            if stop() {
                return Ok(None);
            }
            if past + walk.len() < rows {
                graph.forward_advance(walk, past, &mut cache, &self.device);
            } else {
                graph.forward(walk, past, &mut cache, &self.device).into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("{e:?}"))?;
            }
            past += walk.len();
        }
        let took = t.elapsed().as_secs_f64();
        Ok((!stop()).then_some(took))
    }

    /// The winner, once it is settled.
    fn piece(&mut self, graph: &crate::onboard::Graph, host: bool, stop: &dyn Fn() -> bool) -> Result<Option<usize>, String> {
        if !self.warm {
            // Not at the load that left it waiting.
            self.load = Load::watch();
            for &n in &self.steps {
                if self.pass(graph, host, self.chunk, n, stop)?.is_none() {
                    return Ok(None);
                }
            }
            self.warm = true;
            return Ok(None);
        }
        while self.first.len() < self.steps.len() {
            let Some(t) = self.pass(graph, host, self.chunk, self.steps[self.first.len()], stop)? else { return Ok(None) };
            self.first.push(t);
            if self.first.len() == self.steps.len() {
                let best = self.first.iter().copied().fold(f64::MAX, f64::min);
                self.left.retain(|&i| self.first[i] <= best * (1.0 + RACE_CLEAR_GAP));
                self.load.look();
            }
        }
        while self.left.len() > 1 {
            let round = self.left.iter().map(|&i| self.times[i].len()).min().unwrap_or(0);
            if round >= Self::ROUNDS.1 {
                break;
            }
            // Turn about, so that none always runs on what the other left.
            let mut order = self.left.clone();
            if round % 2 == 1 {
                order.reverse();
            }
            for i in order {
                if self.times[i].len() == round {
                    let Some(t) = self.pass(graph, host, self.long.len(), self.steps[i], stop)? else { return Ok(None) };
                    self.times[i].push(t);
                }
            }
            self.load.look();
            if round + 1 >= Self::ROUNDS.0 {
                Self::drop_beaten(&self.times, &mut self.left);
            }
        }
        Ok(Some(self.steps[Self::ahead(&self.times, &self.left)]))
    }

    /// Whichever of `left` has the best median.
    fn ahead(times: &[Vec<f64>], left: &[usize]) -> usize {
        let median = |i: usize| {
            let mut t = times[i].clone();
            t.sort_by(f64::total_cmp);
            t.get(t.len() / 2).copied().unwrap_or(f64::MAX)
        };
        left.iter().copied().min_by(|&a, &b| median(a).total_cmp(&median(b))).unwrap_or(0)
    }

    /// Leaves those of `left` that the best of them has not clearly beaten,
    /// round for round.
    fn drop_beaten(times: &[Vec<f64>], left: &mut Vec<usize>) {
        let best = Self::ahead(times, left);
        left.retain(|&i| i == best || !crate::onboard::static_step::clearly_faster(&times[best], &times[i]));
    }

    /// The whole race, here and now.
    fn finish(mut self, graph: &crate::onboard::Graph) -> Result<(), String> {
        while self.advance(graph, &|| false)?.is_none() {}
        Ok(())
    }
}

/// What [`tune_served`] leaves to be raced on the served model itself, while
/// nothing wants it.
#[derive(Debug, Default)]
pub struct Races {
    /// The knobs of a graph on the card nobody has raced there, or whatever
    /// was tuned while the machine was busy.
    pub knobs: Option<KnobTuning>,
    /// How many rows of a prompt it walks at a time.
    pub batch: Option<BatchRace>,
    /// Whether decode replays the captured static step.
    pub step: Option<crate::onboard::static_step::Tuning>,
}

impl Races {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.knobs.is_none() && self.batch.is_none() && self.step.is_none()
    }

    /// Start over: the model's weights moved, so what was timed no longer
    /// holds.
    pub fn restart(&mut self) {
        if let Some(b) = &mut self.batch {
            b.restart();
        }
        if let Some(s) = &mut self.step {
            s.restart();
        }
    }
}

/// Prompt length the prefill pool is raced on.
const PREFILL_SAMPLE: usize = 128;

/// The thread count and priority (`true` = normal) `work` should run on:
/// cached under `key`, else raced (best of two rounds per candidate, `set`
/// given each in turn), then the winner's priority raced: demoted
/// (the compute herd's default) unless normal is measurably faster.
fn race_threads(
    set: &dyn Fn(&Arc<rayon::ThreadPool>),
    key: &str,
    what: &str,
    work: &dyn Fn() -> Result<(), String>,
) -> Result<(usize, bool), String> {
    let ranked = crate::backend::cpus_ranked();
    let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let cached = crate::persist::read(key).and_then(|v| {
        let mut it = v.split_whitespace();
        let n: usize = it.next()?.parse().ok()?;
        let flags: Vec<&str> = it.collect();
        Some((n, flags.contains(&"busy"), flags.contains(&"normal"), flags.contains(&"near")))
    });
    if let Some((n, busy, normal, _)) = cached
        && settled(busy)
    {
        // On the cores there are now.
        return Ok((n.clamp(1, all), normal));
    }
    // No choice saved: every core at the herd's priority until idle time.
    if defer_at_load() {
        return Ok((all, false));
    }
    let mut cands = thread_counts(all);
    // Every performance-tier boundary (big | mid | little, P | E).
    cands.extend(crate::backend::core_tiers().iter().scan(0, |acc, &n| {
        *acc += n;
        Some(*acc)
    }));
    cands.retain(|&n| n >= 1 && n <= all);
    cands.sort_unstable();
    cands.dedup();
    // What won on similar hardware only meets its neighbours, at first.
    let start = cached.filter(|c| c.3).and_then(|c| cands.iter().position(|&n| n == c.0));
    if let Some(i) = start {
        cands = cands[i.saturating_sub(1)..cands.len().min(i + 2)].to_vec();
    }
    let start = start.and(cached).map(|c| c.0);
    // Warm-up (caches, kernels, the fixed continuation).
    set(&Arc::new(pool_of(&ranked, all)?));
    work()?;
    let mut best = (f64::MAX, all);
    // Two rounds, best of each: the order effects of a loaded machine fall
    // on every candidate alike.
    let pools: Vec<(usize, Arc<rayon::ThreadPool>)> =
        cands.iter().map(|&n| pool_of(&ranked, n).map(|p| (n, Arc::new(p)))).collect::<Result<_, _>>()?;
    // Each candidate's best time so far, persisted as it lands so a tune
    // killed part-way resumes where it stopped instead of starting over.
    let mut load = Load::watch();
    let partial = format!("{key}-partial{}", if load.busy() { "-busy" } else { "" });
    let mut times = vec![f64::MAX; pools.len()];
    let mut rounds = vec![0u8; pools.len()];
    if let Some(v) = crate::persist::read(&partial) {
        for e in v.split_whitespace() {
            let mut f = e.split(':');
            if let (Some(n), Some(r), Some(t)) = (f.next(), f.next(), f.next())
                && let (Ok(n), Ok(r), Ok(t)) = (n.parse::<usize>(), r.parse::<u8>(), t.parse::<f64>())
                && let Some(i) = pools.iter().position(|(c, _)| *c == n)
            {
                rounds[i] = r;
                times[i] = t;
            }
        }
    }
    let save = |rounds: &[u8], times: &[f64]| {
        let v: Vec<String> =
            pools.iter().enumerate().filter(|(i, _)| rounds[*i] > 0).map(|(i, (n, _))| format!("{n}:{}:{}", rounds[i], times[i])).collect();
        crate::persist::write(&partial, &v.join(" "));
    };
    for round in 1..=2u8 {
        for (i, (_, p)) in pools.iter().enumerate() {
            if rounds[i] >= round {
                continue;
            }
            p.broadcast(|_| ());
            set(p);
            let t = std::time::Instant::now();
            work()?;
            times[i] = times[i].min(t.elapsed().as_secs_f64());
            rounds[i] = round;
            save(&rounds, &times);
            load.look();
        }
    }
    for (i, (n, _)) in pools.iter().enumerate() {
        if times[i] < best.0 {
            best = (times[i], *n);
        }
    }
    if trace_on() {
        eprintln!("auto: {what} threads {:?} -> {}", cands.iter().zip(&times).collect::<Vec<_>>(), best.1);
    }
    if start.is_some_and(|n| n != best.1) {
        // Not here: all of them, with the times there are.
        crate::persist::write(key, &format!("{} busy", best.1));
        return race_threads(set, key, what, work);
    }
    // Then the winner's priority. Interleaved, best of two.
    let (mut td, mut tn) = (f64::MAX, f64::MAX);
    let demoted = Arc::new(pool_of_with(&ranked, best.1, true)?);
    let plain = Arc::new(pool_of(&ranked, best.1)?);
    for _ in 0..2 {
        for (p, t) in [(&demoted, &mut td), (&plain, &mut tn)] {
            p.broadcast(|_| ());
            set(p);
            let t0 = std::time::Instant::now();
            work()?;
            *t = t.min(t0.elapsed().as_secs_f64());
        }
    }
    let normal = pool_priority_normal(td, tn);
    if trace_on() {
        eprintln!(
            "auto: {what} pool priority demoted {:.1} ms, normal {:.1} ms -> {}",
            td * 1e3,
            tn * 1e3,
            if normal { "normal" } else { "demoted" }
        );
    }
    let mut v = best.1.to_string();
    v.push_str(load.mark());
    if normal {
        v.push_str(" normal");
    }
    crate::persist::write(key, &v);
    crate::persist::remove(&partial);
    Ok((best.1, normal))
}

/// Race the placements worth it ([`crate::onboard::place::set_arm`]) end to
/// end, on `graph` itself: a copy of a model that does not fit the card
/// could not be timed beside it. Nothing to do when everything fits, unless
/// its file stores the weights at several levels: those are raced and judged
/// before it ([`crate::onboard::place::set_level`]).
///
/// The use the hottest experts are chosen by is measured on drawn texts, not
/// on the sample the arms are timed on, and nothing moves while they are.
/// The pick saved here is the one the next load starts from.
fn tune_placement(graph: &mut crate::onboard::Graph, id: &str, prompt: &[u32], device: &burn::tensor::Device) -> Result<(), String> {
    use crate::onboard::place;
    let ledger = Ledger::of(id, device);
    // Which of the levels their file stores the weights run at, first: it
    // decides what fits.
    if let Some((settings, id)) = place::levels(graph) {
        race_moves(graph, id, prompt, device, (place::LEVEL_KNOB, settings, (ledger.clone(), ledger::LEVELS)), place::set_level, |_, _| Ok(()))?;
    } else {
        ledger.debit(ledger::LEVELS, 0.0);
    }
    let settings = place::arms(graph);
    if settings == 0 {
        ledger.debit(ledger::PLACEMENT, 0.0);
        return Ok(());
    }
    let id = place::race_id(id, device);
    if !knobs_cached(&id) {
        let sample = LmSample::new(prompt.to_vec(), LM_SAMPLE_STEPS);
        for chunk in 0..PLACEMENT_CHUNKS {
            sample.draw_chunk(&*graph, JUDGE_CHUNKS + chunk, device)?;
        }
    }
    race_moves(graph, id, prompt, device, (place::KNOB, settings, (ledger, ledger::PLACEMENT)), place::set_arm, place::worth)
}

/// Tune one knob whose settings (`set`) move the weights of `graph` between
/// runs of it, nothing else moving them meanwhile.
fn race_moves(
    graph: &mut crate::onboard::Graph,
    id: String,
    prompt: &[u32],
    device: &burn::tensor::Device,
    (name, settings, book): (&str, usize, (Ledger, &'static str)),
    set: fn(&mut crate::onboard::Graph, usize),
    worth: fn(&crate::onboard::Graph, usize) -> Result<(), String>,
) -> Result<(), String> {
    use crate::onboard::place;
    place::hold(graph, true);
    let cell = Moving(std::sync::RwLock::new(&mut *graph));
    let knob = Knob { name: name.into(), settings, raced_inside: false };
    let mut m = LmKnobs::new(&cell, id, Arc::new(LmSample::new(prompt.to_vec(), LM_SAMPLE_STEPS)), device.clone(), vec![(knob, Box::new(|s| set(&mut cell.write(), s)))], book);
    m.may = Some(Box::new(|s| worth(&cell.read(), s)));
    let r = tune_knobs(&mut m);
    drop(m);
    drop(cell);
    place::hold(graph, false);
    r.map(|_| ())
}

/// A graph whose weights a knob moves while a sample runner holds it.
struct Moving<'a>(std::sync::RwLock<&'a mut crate::onboard::Graph>);

impl<'a> Moving<'a> {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, &'a mut crate::onboard::Graph> {
        self.0.read().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn write(&self) -> std::sync::RwLockWriteGuard<'_, &'a mut crate::onboard::Graph> {
        self.0.write().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl crate::models::CausalLm for Moving<'_> {
    type Cache = crate::onboard::GraphCache;
    fn new_cache(&self) -> Self::Cache {
        self.read().new_cache()
    }
    fn forward(&self, ids: &[u32], past: usize, cache: &mut Self::Cache, device: &burn::tensor::Device) -> burn::tensor::Tensor<2> {
        self.read().forward(ids, past, cache, device)
    }
    fn forward_advance(&self, ids: &[u32], past: usize, cache: &mut Self::Cache, device: &burn::tensor::Device) {
        self.read().forward_advance(ids, past, cache, device);
    }
    fn is_eos(&self, id: u32) -> bool {
        self.read().is_eos(id)
    }
}

/// Drawn texts (of [`JUDGE_CHUNK`] tokens) expert use is first measured on.
const PLACEMENT_CHUNKS: usize = 4;

/// One retrieval probe: a query, its candidate documents, and which of them
/// answers it. The set is small and fixed, so a tune's sample is the same
/// work a request does — embed a query and its documents, or score the
/// pairs — and its ranking is judged, not only its numbers' closeness:
/// a setting that keeps every vector within cosine of exact but puts a
/// wrong document first has lost what the model is for.
pub struct RetrievalProbe {
    pub query: &'static str,
    pub docs: &'static [&'static str],
    /// Index of the document that answers `query`.
    pub correct: usize,
}

/// The probes a retrieval tune is judged on ([`tune_retrieval`]): distinct
/// topics, the right document in a different place each time, distractors
/// that share words with the query without answering it.
pub const RETRIEVAL_PROBES: &[RetrievalProbe] = &[
    RetrievalProbe {
        query: "How does water move between the oceans, the air and the land?",
        docs: &[
            "Ocean tides rise and fall twice a day as the Moon's gravity pulls on the seas.",
            "Water evaporates from oceans and land, condenses into clouds, falls as rain, and runs back to the sea.",
            "Rivers carry dissolved salts to the ocean, which is why seawater is salty.",
        ],
        correct: 1,
    },
    RetrievalProbe {
        query: "Why does the Moon change shape in the sky over a month?",
        docs: &[
            "The Moon's phases come from sunlight lighting different parts of its face as it orbits Earth.",
            "A lunar eclipse happens when Earth's shadow falls across the Moon.",
            "The Moon is slowly drifting away from Earth, a few centimetres a year.",
        ],
        correct: 0,
    },
    RetrievalProbe {
        query: "What makes bread dough rise before it is baked?",
        docs: &[
            "Kneading dough develops gluten, the protein network that gives bread its chew.",
            "A hot oven sets the crust first, which is why loaves are scored before baking.",
            "Yeast feeds on sugars in the flour and releases carbon dioxide, inflating the dough.",
        ],
        correct: 2,
    },
    RetrievalProbe {
        query: "How do vaccines train the immune system?",
        docs: &[
            "Antibiotics kill bacteria directly and do nothing against viruses.",
            "A vaccine shows the immune system a harmless form of a germ, so it learns to recognise the real one.",
            "Fever is the body raising its temperature to slow an infection down.",
        ],
        correct: 1,
    },
    RetrievalProbe {
        query: "Why do we see lightning before we hear thunder?",
        docs: &[
            "Light travels far faster than sound, so the flash arrives long before the thunder does.",
            "Thunder is the sound of air expanding explosively around a lightning bolt.",
            "Lightning forms when charge builds up between a storm cloud and the ground.",
        ],
        correct: 0,
    },
    RetrievalProbe {
        query: "What causes the seasons on Earth?",
        docs: &[
            "Earth's distance from the Sun changes slightly over its elliptical orbit.",
            "Ocean currents carry warm water toward the poles and cold water back.",
            "Earth's axis is tilted, so each hemisphere leans toward the Sun for part of the year.",
        ],
        correct: 2,
    },
];

/// Place of the right document (1 first) in `scores`: ahead of it every
/// document scored higher, and those scored the same that come before it.
#[must_use]
pub fn retrieval_rank(scores: &[f32], correct: usize) -> usize {
    let c = scores[correct];
    1 + scores.iter().enumerate().filter(|&(j, &s)| j != correct && (s > c || (s == c && j < correct))).count()
}

/// Mean reciprocal rank of the right document over the probes, and whether
/// it came first in each: the ranking a retrieval tune is judged by beside
/// the closeness of its numbers ([`Output::Task`]).
#[must_use]
pub fn retrieval_ranking(scores: &[Vec<f32>]) -> (f64, Vec<bool>) {
    let mut mrr = 0.0;
    let mut top1 = Vec::with_capacity(scores.len());
    for (probe, s) in RETRIEVAL_PROBES.iter().zip(scores) {
        let rank = retrieval_rank(s, probe.correct);
        mrr += 1.0 / rank as f64;
        top1.push(rank == 1);
    }
    (if scores.is_empty() { 0.0 } else { mrr / scores.len() as f64 }, top1)
}

/// The cache id a retrieval model's tune is kept under: its own, so the
/// same file loaded as a chat model (or as the other retrieval kind) keeps
/// that tune apart from this one. The knobs themselves are offered under
/// the plain weights id, where the file's native precision sites are
/// registered.
fn retrieval_id(id: &str, kind: &str) -> String {
    format!("retrieval-{kind}-{id}")
}

/// [`AutoModel`] for a retrieval graph (an embedder's or reranker's trunk):
/// the graph's knobs ([`graph_knobs`]), judged on the sample its owner
/// runs over [`RETRIEVAL_PROBES`]. No ledger: what it may lose is the
/// sample's own bar (cosine, ranking), not a share of a language model's
/// perplexity budget, and no placement: where a retrieval model runs is
/// its server's decision, made against the chat model's card.
struct GraphKnobs<'a> {
    graph: &'a crate::onboard::Graph,
    id: String,
    knobs: Vec<(Knob, Box<dyn Fn(usize)>)>,
    sample: Box<dyn Fn(&crate::onboard::Graph) -> Result<Output, String> + 'a>,
}

impl AutoModel for GraphKnobs<'_> {
    fn weights_id(&self) -> String {
        self.id.clone()
    }
    fn run_sample(&self) -> Result<Output, String> {
        (self.sample)(self.graph)
    }
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
        Vec::new()
    }
    fn set_pool(&mut self, _pool: Option<Arc<rayon::ThreadPool>>) {}
    fn knobs(&self) -> Vec<Knob> {
        self.knobs.iter().map(|(k, _)| k.clone()).collect()
    }
    fn set_knob(&mut self, knob: usize, setting: usize) {
        crate::init::checkpoint();
        if let Some((_, f)) = self.knobs.get(knob) {
            f(setting);
        }
    }
}

/// Tune a retrieval model's graph: every knob it is offered
/// ([`graph_knobs`] — precision, the host kernels' switches, a routed
/// pool's), raced and judged on `sample`, which runs [`RETRIEVAL_PROBES`]
/// through the model as a request would and answers with its ranking
/// ([`Output::Task`]) beside its numbers ([`Output::Embeddings`] or the
/// answer logits). Picks are cached under the weights' retrieval id, so a
/// later load applies them without racing ([`apply_retrieval_picks`]).
/// `id` is the weights' [`file_id`].
///
/// The sample is timed where it runs; picks timed on the host are applied
/// on an accelerator too (their quality was judged, and a precision or
/// top-k pick does not run slower there), while a knob only one side is
/// offered keeps its exact setting on the other.
///
/// # Errors
/// The sample fails.
pub fn tune_retrieval(
    graph: &mut crate::onboard::Graph,
    id: &str,
    kind: &str,
    device: &burn::tensor::Device,
    sample: impl Fn(&crate::onboard::Graph) -> Result<Output, String>,
) -> Result<Vec<usize>, String> {
    let knobs = graph_knobs(graph, id, device);
    let mut m = GraphKnobs { graph: &*graph, id: retrieval_id(id, kind), knobs, sample: Box::new(sample) };
    tune_knobs(&mut m)
}

/// Put a retrieval graph at its cached picks ([`tune_retrieval`]) without
/// timing anything, a knob the cache lacks at exact. Whether a tune is
/// cached at all: `false` leaves every knob exact, and the caller queues
/// the tune behind the load ([`crate::init::tune_in_background`]), as a
/// served chat model's first load does. `MUMMU_AUTO=off` counts as cached:
/// nothing is to be queued.
#[must_use]
pub fn apply_retrieval_picks(graph: &mut crate::onboard::Graph, id: &str, kind: &str, device: &burn::tensor::Device) -> bool {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return true;
    }
    let knobs = graph_knobs(graph, id, device);
    let cached = saved_knobs(&retrieval_id(id, kind), "").filter(|c| c.distance.is_none_or(|d| d <= 1.0));
    for (k, set) in &knobs {
        let pick = cached.as_ref().and_then(|c| c.picks.iter().find(|(n, _)| *n == k.name)).map_or(0, |(_, s)| if *s < k.settings { *s } else { 0 });
        set(pick);
    }
    cached.is_some()
}

/// Every setting `graph` is offered, by the blocks and weights it has and
/// where they are; what they belong to is not asked:
///
/// - native k-quant weights, float linears: their precision;
/// - work on the host: its kernels' switches, the fused recurrence only with
///   a `DeltaNet`;
/// - routed layers: their pool's ([`pool_knobs`], with the top-k).
pub(crate) fn graph_knobs(graph: &mut crate::onboard::Graph, id: &str, device: &burn::tensor::Device) -> Vec<(Knob, Box<dyn Fn(usize)>)> {
    use crate::onboard::Block;
    // Precision first: the other knobs then race on the weights that will
    // actually run. Float linears (an f32 / bf16 checkpoint's) may go to Q8
    // or Q4 at load, judged like any lossy knob; those of a file that stores
    // the levels were placed at one.
    let floats = format!("graph-{id}");
    if graph.sources.is_none() {
        graph.register_float_linears(&floats);
    }
    let has_gdn = graph.nodes.iter().any(|n| matches!(n.block, Block::Delta { .. }));
    // Experts at home on the host run its kernels and those on the card its
    // own: a graph in both places is offered the switches of both.
    let cpu = crate::backend::cpu_device();
    let sides = if crate::onboard::place::split(graph) && !crate::backend::is_flex(device) { vec![&cpu, device] } else { vec![device] };
    let mut knobs: Vec<(Knob, Box<dyn Fn(usize)>)> = crate::nn::kquant::precision_knob(id)
        .into_iter()
        .chain(crate::nn::precision::precision_knob(&floats))
        .map(|(k, f)| (k, f as Box<dyn Fn(usize)>))
        .chain(sides.into_iter().flat_map(|side| crate::flex::switches::host_knobs(&graph.host, side, has_gdn)))
        .chain(graph.two_pass_head_fits().then(|| crate::flex::switches::two_pass_head_knob(&graph.host)))
        .chain(graph.bounded_head_fits().then(|| crate::flex::switches::bounded_head_knob(&graph.host)))
        .collect();
    let routed = graph.nodes.iter().find_map(|n| n.block.routed().map(|r| (Arc::clone(&r.pool), r.way().top_k)));
    if let Some((pool, k)) = routed {
        knobs.extend(pool_knobs(&pool, Some(k), device));
    }
    knobs
}

/// Where a routed pool on an accelerator routes the layers whose experts are
/// all there: where its own race over its first calls says (setting 0, also
/// what a model without saved picks runs), or on the device in one grouped
/// launch. Setting 0 once meant the host: a split model that nothing had tuned
/// then routed there against its own race, and its step was cut at every row
/// that is wholly on the card.
#[must_use]
pub fn moe_route_knob(pool: Arc<crate::nn::ExpertPool>) -> (Knob, Box<dyn Fn(usize)>) {
    (
        Knob { name: "moe-device-route".into(), settings: 2, raced_inside: false },
        Box::new(move |s| if s == 1 { pool.set_device_routed(true) } else { pool.race_device_routed() }),
    )
}

/// Every auto knob a shared expert pool gets — the same set for every
/// model, offered by what the pool can do:
///
/// - routed pools (`top_k` = the model's k): the top-k cap (lossy) and, on an
///   accelerator, where the routing runs;
/// - a speech model's sequence layers, with more than one expert each: the
///   keep-fraction (lossy);
///
/// Every lossy setting is judged by the model's own sample through the
/// standard judge ([`Output::acceptable`]); nothing bypasses it.
#[must_use]
pub fn pool_knobs(
    pool: &Arc<crate::nn::ExpertPool>,
    top_k: Option<usize>,
    device: &burn::tensor::Device,
) -> Vec<(Knob, Box<dyn Fn(usize)>)> {
    let mut knobs = Vec::new();
    match top_k {
        Some(k) => {
            if !crate::backend::is_flex(device) {
                knobs.push(moe_route_knob(Arc::clone(pool)));
            }
            knobs.push(moe_top_k_knob(Arc::clone(pool), k));
        }
        None if (0..pool.num_layers()).any(|l| pool.row_len(l) > 1) => {
            knobs.push(ffn_router_knob(Arc::clone(pool)));
        }
        None => {}
    }
    knobs
}

/// The GPU a model running on the host may also use (`None`: the run
/// device is already an accelerator, the machine has none, or a served
/// model has it ([`crate::home::card_is_taken`]).
#[must_use]
pub fn accelerator(device: &burn::tensor::Device) -> Option<burn::tensor::Device> {
    (crate::backend::is_flex(device) && crate::backend::use_gpu() && !crate::home::card_is_taken()).then(crate::backend::gpu_device)
}

/// [`pool_knobs`] for a model whose layers each have their own pool (a
/// model whose every layer is a pool of its own): the same knob set, each
/// knob setting every pool that offers it at once (one knob per name, not
/// one per layer).
#[must_use]
pub fn joint_pool_knobs(
    pools: &[Arc<crate::nn::ExpertPool>],
) -> Vec<(Knob, Box<dyn Fn(usize)>)> {
    let mut joint: Vec<(Knob, Vec<(usize, Box<dyn Fn(usize)>)>)> = Vec::new();
    for pool in pools {
        for (k, f) in pool_knobs(pool, None, &crate::backend::cpu_device()) {
            match joint.iter_mut().find(|(j, _)| j.name == k.name) {
                Some((j, fs)) => {
                    j.settings = j.settings.max(k.settings);
                    fs.push((k.settings, f));
                }
                None => joint.push((k.clone(), vec![(k.settings, f)])),
            }
        }
    }
    joint
        .into_iter()
        .map(|(k, fs)| {
            let set: Box<dyn Fn(usize)> = Box::new(move |s| fs.iter().for_each(|(n, f)| f(s.min(n - 1))));
            (k, set)
        })
        .collect()
}

/// The routed-MoE top-k knob: setting `s` caps k at `k - s`, down to `k/2`.
#[must_use]
pub fn moe_top_k_knob(pool: Arc<crate::nn::ExpertPool>, k: usize) -> (Knob, Box<dyn Fn(usize)>) {
    let k = k.max(1);
    (
        Knob { name: format!("moe-top-k-{k}"), settings: k - k / 2 + usize::from(k > 1), raced_inside: false },
        Box::new(move |s| pool.set_top_k_cap(if s == 0 { 0 } else { (k - s).max(1) })),
    )
}

/// A content id for a weights file: its length plus a hash of its first and
/// last MiB (cheap on multi-GB files, changes with any re-export).
#[must_use]
pub fn file_id(path: &std::path::Path) -> String {
    use std::io::{Read, Seek, SeekFrom};
    const MIB: usize = 1 << 20;
    let word = |n: usize| (n as u64).to_le_bytes();
    let mut b = Vec::new();
    if let Ok(mut f) = std::fs::File::open(path) {
        let len = f.metadata().map_or(0, |m| m.len());
        b.extend(len.to_le_bytes());
        let mut buf = vec![0u8; MIB];
        let n = f.read(&mut buf).unwrap_or(0);
        b.extend(word(n));
        b.extend(&buf[..n]);
        if f.seek(SeekFrom::End(-(MIB as i64).min(len as i64))).is_ok() {
            let n = f.read(&mut buf).unwrap_or(0);
            b.extend(word(n));
            b.extend(&buf[..n]);
        }
    }
    let id = format!("{:016x}", crate::known::stable_hash(&[&b]));
    if !b.is_empty() {
        crate::known::seen(path, &id);
    }
    id
}

/// Is this the background tune of weights whose picks under `id` are only
/// provisional — borrowed, or timed on a busy machine? Then it goes over
/// them, instead of finding them settled. A load in front of somebody never
/// does: it answers with them as they are.
fn redo_provisional(id: &str) -> bool {
    let background = std::thread::current().name().is_some_and(|n| n.starts_with("mummu-init")) || BG_POOL.with(|p| p.borrow().is_some());
    REDO.get() || background && (borrowed(id) || busy_picks(id))
}

/// How [`tune`] left a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tuned {
    /// Fully tuned (from the cache or just now).
    Done,
    /// [`crate::init`] is tuning these weights in the background: the model
    /// runs on safe defaults (cached int8 calibration if any, the caller's
    /// pool, every knob exact) until [`tune_ready`] says the tune landed;
    /// then calling [`tune`] again applies it from the cache.
    Deferred,
}

/// Background-tune bookkeeping for [`crate::init`]: weights ids queued or
/// running, and those finished.
#[derive(Default)]
struct Background {
    /// With what stops each ([`crate::init::cancel`]).
    pending: std::collections::HashMap<String, crate::init::Stop>,
    done: std::collections::HashSet<String>,
}

fn background() -> &'static std::sync::Mutex<Background> {
    static B: std::sync::OnceLock<std::sync::Mutex<Background>> = std::sync::OnceLock::new();
    B.get_or_init(Default::default)
}

thread_local! {
    /// Set on [`crate::init`]'s tuning thread: tune in the foreground of
    /// that thread, on `pool` (the slow cores), and skip the thread-count
    /// search (timings on the slow cores say nothing about the fast ones).
    static BG_POOL: std::cell::RefCell<Option<Arc<rayon::ThreadPool>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn background_queue(id: &str) -> crate::init::Stop {
    let stop = crate::init::Stop::default();
    if let Ok(mut b) = background().lock() {
        // A tune of the same weights again (a busy one redone): the last
        // one's landing is not this one's.
        b.done.remove(id);
        b.pending.insert(id.to_string(), Arc::clone(&stop));
    }
    stop
}

pub(crate) fn background_finish(id: &str, stop: &crate::init::Stop) {
    if let Ok(mut b) = background().lock() {
        // Not a newer tune of the same weights.
        if b.pending.get(id).is_some_and(|s| Arc::ptr_eq(s, stop)) {
            b.pending.remove(id);
        }
        b.done.insert(id.to_string());
    }
}

/// Forget that `id` waits or runs; what stops it, if it did.
pub(crate) fn background_cancel(id: &str) -> Option<crate::init::Stop> {
    background().lock().ok()?.pending.remove(id)
}

/// Is this [`crate::init`]'s tuning thread?
pub(crate) fn in_background() -> bool {
    BG_POOL.with(|p| p.borrow().is_some())
}

pub(crate) fn with_background_pool<T>(pool: Arc<rayon::ThreadPool>, f: impl FnOnce() -> T) -> T {
    BG_POOL.with(|p| *p.borrow_mut() = Some(pool));
    let r = f();
    BG_POOL.with(|p| *p.borrow_mut() = None);
    r
}

/// Has [`crate::init`]'s background tune of `weights_id` finished (so a
/// [`Tuned::Deferred`] model can call [`tune`] again and pick it up)?
#[must_use]
pub fn tune_ready(weights_id: &str) -> bool {
    background().lock().is_ok_and(|b| b.done.contains(weights_id))
}

/// The landed background tune of `weights_id` has been taken up: a later
/// [`tune_ready`] is a later tune's.
pub(crate) fn tune_seen(weights_id: &str) {
    if let Ok(mut b) = background().lock() {
        b.done.remove(weights_id);
    }
}

pub(crate) fn background_pending(weights_id: &str) -> bool {
    background().lock().is_ok_and(|b| b.pending.contains_key(weights_id))
}

/// Where [`tune`] keeps its choices for `weights_id`: the int8 calibration,
/// the threads, the knobs.
fn tune_keys(weights_id: &str) -> [String; 3] {
    let key = format!("{weights_id}-{}", crate::persist::cpu_fingerprint());
    ["calib", "threads-v2", KNOBS_KEY].map(|k| format!("{k}-{key}"))
}

/// Has [`tune`] left all of its choices for `weights_id` on this machine?
pub(crate) fn tune_cached(weights_id: &str) -> bool {
    tune_keys(weights_id).iter().all(|k| crate::persist::read(k).is_some())
}

/// Tune `m` for this machine (cached). On a non-CPU device pass
/// `cpu = false`: nothing host-side is changed.
///
/// Never blocks on a tune [`crate::init`] is running in the background:
/// then the model gets safe defaults and [`Tuned::Deferred`].
///
/// # Errors
/// Sampling, quantising or building the pool fails.
pub fn tune<M: AutoModel>(m: &mut M, cpu: bool) -> Result<Tuned, String> {
    tune_one(ToTune::sample(m, cpu, true)).map(TuneOutcome::into_sample)
}

/// [`tune`] itself, for [`tune_one`]: calibration is the optional step.
fn tune_sample<M: AutoModel>(m: &mut M, cpu: bool, calibrate: bool) -> Result<Tuned, String> {
    // `MUMMU_AUTO=off`: diagnostic baseline (no tuning, fp32 everywhere).
    if !cpu || std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(Tuned::Done);
    }
    let [ckey, tkey, _] = tune_keys(&m.weights_id());
    let bg = BG_POOL.with(|p| p.borrow().clone());
    if bg.is_none() && background_pending(&m.weights_id()) && !tune_cached(&m.weights_id()) {
        // Safe defaults: int8 only from a cached calibration, every knob
        // exact, the caller's pool.
        if calibrate && crate::persist::read(&ckey).is_some() {
            self::calibrate(m, &ckey)?;
        }
        let n = m.knobs().len();
        (0..n).for_each(|i| m.set_knob(i, 0));
        return Ok(Tuned::Deferred);
    }
    if let Some(p) = &bg {
        m.set_pool(Some(Arc::clone(p)));
    }
    let _pool = TunePool(TUNE_POOL.replace(bg.clone()));
    let redo = redo_provisional(&m.weights_id());
    let (on, reference) = if calibrate {
        redoing(redo, || calibrate_with_reference(m, &ckey))?
    } else {
        // No calibration step: every site stays full precision, and the
        // knob search judges against the sample as it stands.
        (vec![false; m.quant_sites().len()], None)
    };
    // The rest of the tune runs on these: not beside the floats.
    m.quant_sites().into_iter().for_each(|(_, s)| s.settle());
    untimed_threads(&tkey, bg.is_some(), borrowed(&m.weights_id()));
    let ranked = crate::backend::cpus_ranked();
    if bg.is_none() {
        let model = std::cell::RefCell::new(&mut *m);
        let set = |p: &Arc<rayon::ThreadPool>| {
            // Before the pool is changed: what the last one holds.
            tidy();
            TUNE_POOL.set(Some(Arc::clone(p)));
            model.borrow_mut().set_pool(Some(Arc::clone(p)));
        };
        let (n, normal) = race_threads(&set, &tkey, "sample", &|| model.borrow().run_sample().map(drop))?;
        set(&Arc::new(pool_of_with(&ranked, n, !normal)?));
    }
    redoing(redo, || tune_knobs_with(m, Some(&on), reference))?;
    m.quant_sites().into_iter().for_each(|(_, s)| s.settle());
    // The threads that made the int8 forms, without waiting for them: they
    // may be busy with another model.
    rayon::spawn_broadcast(|_| crate::flex::empty_heap());
    crate::flex::give_back();
    // Provisional picks serve until the background has gone over them.
    let waits = bg.is_none() && background_pending(&m.weights_id()) && (borrowed(&m.weights_id()) || busy_picks(&m.weights_id()));
    Ok(if waits { Tuned::Deferred } else { Tuned::Done })
}

/// The thread count under `key` where it cannot be timed: in the background
/// (a timing on the slow cores says nothing about the fast ones, see
/// [`BG_POOL`]), and in front of a model that came with known picks but no
/// count, which is to answer at once. One lent by similar hardware stays,
/// as this machine's own from here on; else it is the fast cluster's size, of
/// all the machine's cores, whichever of them this process has now.
fn untimed_threads(key: &str, background: bool, borrowed: bool) {
    match crate::persist::read(key) {
        Some(v) if background && v.contains(" near") => crate::persist::write(key, &v.replace(" near", "")),
        None if background || borrowed => {
            crate::persist::write(key, &format!("{} normal", fast_cluster(&crate::backend::all_cpus_ranked()).max(2)));
        }
        _ => {}
    }
}

/// CPUs in the fastest frequency cluster (all of them when uniform).
fn fast_cluster(ranked: &[usize]) -> usize {
    let freq = |c: usize| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).unwrap_or_default()
    };
    match ranked.first() {
        Some(&f) => ranked.iter().take_while(|&&c| freq(c) == freq(f)).count(),
        None => std::thread::available_parallelism().map_or(4, std::num::NonZero::get),
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Calib {
    amax: Vec<Option<Vec<f32>>>,
    on: Vec<bool>,
    /// As judged against full precision (`None`: not recorded).
    #[serde(default)]
    distance: Option<f64>,
}

fn apply<M: AutoModel>(m: &mut M, on: &[bool], key: &str) -> Result<(), String> {
    for (i, ((_, s), on)) in m.quant_sites().into_iter().zip(on).enumerate() {
        if *on { s.quantise_packed(None, Some(&format!("packed-{key}-{i}")))? } else { s.release() }
    }
    Ok(())
}

/// Calibrate every site on the sample, quantise, and if the output is no
/// longer acceptable drop (back to full precision) the group whose int8
/// costs the most, until it is. Cached with the calibration.
fn calibrate<M: AutoModel>(m: &mut M, key: &str) -> Result<Vec<bool>, String> {
    calibrate_with_reference(m, key).map(|(on, _)| on)
}

/// [`calibrate`], also returning the full-precision sample output a fresh
/// calibration ran (`None` from the cache), for [`tune_knobs_with`].
fn calibrate_with_reference<M: AutoModel>(m: &mut M, key: &str) -> Result<(Vec<bool>, Option<Output>), String> {
    let n = m.quant_sites().len();
    if n == 0 {
        return Ok((Vec::new(), None));
    }
    if let Some(c) = crate::persist::read(key)
        .and_then(|s| serde_json::from_str::<Calib>(&s).ok())
        .filter(|c| c.amax.len() == n && c.on.len() == n)
        .filter(|c| m.quant_sites().iter().zip(&c.amax).all(|((_, s), a)| a.as_ref().is_none_or(|a| s.fits(a))))
        // Another machine's is made anew when its picks are raced.
        .filter(|_| !(REDO.get() && saved_knobs(&m.weights_id(), "").is_some_and(|c| c.from == crate::known::SIMILAR)))
    {
        // Each site quantises its own weights, once: together on every core.
        use rayon::prelude::*;
        let sites: Vec<_> = m.quant_sites().into_iter().zip(c.amax).zip(&c.on).enumerate().collect();
        sites.into_par_iter().try_for_each(|(i, (((_, s), a), on))| {
            s.quantise_packed(a, Some(&format!("packed-{key}-{i}")))?;
            if !on {
                s.release();
            }
            s.settle();
            Ok::<_, String>(())
        })?;
        return Ok((c.on, None));
    }
    m.quant_sites().into_iter().for_each(|(_, s)| s.begin_calibration());
    let base = m.run_sample()?; // full precision while recording
    let groups: Vec<usize> = m.quant_sites().iter().map(|(g, _)| *g).collect();
    let mut on = vec![true; n];
    for (i, (_, s)) in m.quant_sites().into_iter().enumerate() {
        s.quantise_packed(None, Some(&format!("packed-{key}-{i}")))?;
    }
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    let mut dist = m.run_sample()?.distance(&base);
    if trace {
        eprintln!("mummu::auto: all {n} sites int8 -> distance {dist:.3}");
    }
    let mut ids: Vec<usize> = groups.clone();
    ids.sort_unstable();
    ids.dedup();
    while dist > 1.0 {
        // The group whose return to full precision helps most.
        let mut best: Option<(f64, usize)> = None;
        for &g in &ids {
            let trial: Vec<bool> = on.iter().zip(&groups).map(|(o, gg)| *o && *gg != g).collect();
            if trial == on {
                continue;
            }
            apply(m, &trial, key)?;
            let d = m.run_sample()?.distance(&base);
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, g));
            }
        }
        let Some((d, g)) = best else { break };
        on.iter_mut().zip(&groups).filter(|(_, gg)| **gg == g).for_each(|(o, _)| *o = false);
        dist = d;
        if trace {
            eprintln!("mummu::auto: group {g} back to full precision -> distance {dist:.3}");
        }
    }
    apply(m, &on, key)?;
    let amax = m.quant_sites().iter().map(|(_, s)| s.calibration()).collect();
    if let Ok(j) = serde_json::to_string(&Calib { amax, on: on.clone(), distance: Some(dist) }) {
        crate::persist::write(key, &j);
    }
    Ok((on, Some(base)))
}

/// Is this a time a timing can be trusted, as far as one look says?
pub(crate) fn quiet_now() -> bool {
    !crate::known::restricted() && !machine_busy()
}

/// Is the machine too loaded for a timing to be trusted: other processes keep
/// over half of the CPUs this process may run on busy (measured on those
/// cores, see [`crate::spec::others_busy`]). False where unknown.
pub(crate) fn machine_busy() -> bool {
    load_now() > BUSY
}

/// The share of the CPUs others may take before a timing is not trusted.
const BUSY: f64 = 0.5;

/// [`machine_busy`] over the stretch `w` watched.
pub(crate) fn was_busy(w: &crate::spec::LoadWatch) -> bool {
    #[cfg(test)]
    if let Some(l) = LOAD.get() {
        return l > BUSY;
    }
    w.share().is_some_and(|f| f > BUSY)
}

/// The share of this process's CPUs others keep busy, over the next 100 ms.
fn load_now() -> f64 {
    #[cfg(test)]
    if let Some(l) = LOAD.get() {
        return l;
    }
    crate::spec::others_busy().unwrap_or(0.0)
}

#[cfg(test)]
thread_local! {
    /// The load a test says there is.
    pub(crate) static LOAD: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

/// Looks at the load spread over a race. The middle one says whether what it
/// timed is provisional: one look of 100 ms at a blip marked a whole tune,
/// and the next start repeated it.
#[derive(Debug, Default)]
pub(crate) struct Load(Vec<f64>);

impl Load {
    /// With a first look.
    pub(crate) fn watch() -> Self {
        let mut l = Self::default();
        l.look();
        l
    }

    pub(crate) fn look(&mut self) {
        self.0.push(load_now());
    }

    pub(crate) fn busy(&self) -> bool {
        let mut l = self.0.clone();
        l.sort_by(f64::total_cmp);
        l.get(l.len() / 2).is_some_and(|l| *l > 0.5)
    }

    /// Is what was timed meanwhile only good until it can be timed again: on
    /// a busy machine, or on some of its cores?
    fn passing(&self) -> bool {
        self.busy() || crate::known::restricted()
    }

    /// What a choice timed meanwhile is saved with: a word of its own if it
    /// is provisional ([`settled`]).
    pub(crate) fn mark(&self) -> &'static str {
        if self.passing() {
            PROVISIONAL.set(true);
            " busy"
        } else {
            ""
        }
    }
}

thread_local! {
    /// This thread races provisional choices once more ([`KnobTuning::run`]).
    static REDO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A provisional choice was put to use on this thread.
    static PROVISIONAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread loads a model that somebody waits for ([`tune_served`]).
    static AT_LOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with [`AT_LOAD`] on.
fn at_load<T>(f: impl FnOnce() -> T) -> T {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            AT_LOAD.set(false);
        }
    }
    AT_LOAD.set(true);
    let _off = Off;
    f()
}

/// A load somebody waits for ([`AT_LOAD`]) does not race what it has no
/// saved choice for: it answers with the default, and the idle server races
/// it ([`KnobTuning`], left by the provisional mark). `true`: deferred.
pub(crate) fn defer_at_load() -> bool {
    if AT_LOAD.get() {
        PROVISIONAL.set(true);
        true
    } else {
        false
    }
}

/// Is a saved choice to be used as it is? One timed on a busy machine
/// (`busy`) is at a load, which never races what it has a choice for, and
/// not when an idle server goes over them again.
pub(crate) fn settled(busy: bool) -> bool {
    if busy && !REDO.get() {
        PROVISIONAL.set(true);
    }
    !busy || !REDO.get()
}

/// Run `f` with [`REDO`] at `on`.
fn redoing<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            REDO.set(self.0);
        }
    }
    let _restore = Restore(REDO.replace(on));
    f()
}

fn pool_of(ranked: &[usize], n: usize) -> Result<rayon::ThreadPool, String> {
    pool_of_with(ranked, n, false)
}

/// The graph pool's priority race: normal priority only when it beats the
/// demoted pool by 3%, more than noise: a normal pool takes the machine from
/// whoever is using it, so a tie is no reason for one (`td`, `tn`: their best times).
fn pool_priority_normal(td: f64, tn: f64) -> bool {
    tn < td * 0.97
}

fn pool_of_with(ranked: &[usize], n: usize, demote: bool) -> Result<rayon::ThreadPool, String> {
    crate::backend::pinned_pool_with(ranked.iter().take(n).copied().collect(), n, demote)
        .map_err(|e| format!("thread pool: {e}"))
}

/// The clock sample races read. Tests of the race logic spend made-up time on
/// it instead of sleeping: a sleep on a busy machine takes as long as it likes,
/// and three such tests failed at random (2026-12-22).
pub(crate) mod clock {
    use std::time::Instant;

    #[cfg(test)]
    thread_local!(static FAKE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) });

    pub fn now() -> Instant {
        #[cfg(test)]
        if let Some(t) = FAKE.with(std::cell::Cell::get) {
            return t;
        }
        Instant::now()
    }

    /// Let `d` pass on this thread's clock, which only moves by this from now on.
    #[cfg(test)]
    pub fn spend(d: std::time::Duration) {
        FAKE.with(|c| c.set(Some(c.get().unwrap_or_else(Instant::now) + d)));
    }
}

#[cfg(test)]
mod knob_tests {
    use super::*;

    #[test]
    fn one_damaged_clip_fails_the_audio_judge() {
        // The recogniser hears no change, the mean distance is small, and one
        // clip of twelve lost its consonants.
        let mut spectral = vec![0.5; 12];
        assert!(audio_verdict(&spectral, &[0.0; 12]) < 1.0);
        spectral[11] = 6.7;
        assert!(audio_verdict(&spectral, &[0.0; 12]) > 1.0);
        assert!(audio_verdict(&spectral, &[]) > 1.0);
        // Damage the spectrum does not show still counts.
        assert!(audio_verdict(&[0.5; 2], &[0.0, 5.0]) > 1.0);
    }

    /// The retrieval sample's ranking: MRR and top-1 from per-probe scores,
    /// ties counting against the document that comes later.
    #[test]
    fn retrieval_ranking_counts_mrr_and_top1() {
        // Every probe's right document first, by construction of the scores.
        let first: Vec<Vec<f32>> = RETRIEVAL_PROBES
            .iter()
            .map(|p| (0..p.docs.len()).map(|i| if i == p.correct { 1.0 } else { 0.0 }).collect())
            .collect();
        let (mrr, top1) = retrieval_ranking(&first);
        assert_eq!(mrr, 1.0);
        assert!(top1.iter().all(|t| *t));
        // The right document last in the first probe, first in the rest.
        let mut last = first.clone();
        last[0] = vec![3.0, 2.0, 1.0];
        assert_eq!(RETRIEVAL_PROBES[0].correct, 1, "the scores above put it second");
        let (mrr, top1) = retrieval_ranking(&last);
        let n = RETRIEVAL_PROBES.len() as f64;
        assert!((mrr - (0.5 + (n - 1.0)) / n).abs() < 1e-12, "{mrr}");
        assert_eq!(top1.iter().filter(|t| **t).count(), RETRIEVAL_PROBES.len() - 1);
        // A tie ahead of the right document counts against it; behind, not.
        assert_eq!(retrieval_rank(&[1.0, 1.0, 0.0], 1), 2);
        assert_eq!(retrieval_rank(&[0.0, 1.0, 1.0], 1), 1);
    }

    /// The probe set the judge relies on: every probe has a right document
    /// among its candidates, and the right place varies, so a sample cannot
    /// rank well by position alone.
    #[test]
    fn retrieval_probes_are_well_formed() {
        assert!(RETRIEVAL_PROBES.len() >= 4);
        for probe in RETRIEVAL_PROBES {
            assert!(probe.docs.len() >= 3 && probe.correct < probe.docs.len());
            assert!(!probe.query.is_empty() && probe.docs.iter().all(|d| !d.is_empty()));
        }
        let places: std::collections::HashSet<usize> = RETRIEVAL_PROBES.iter().map(|p| p.correct).collect();
        assert!(places.len() >= 3, "{places:?}");
    }

    /// A retrieval sample is judged by its worst part: vectors within
    /// cosine of exact do not excuse a lost ranking, and a kept ranking
    /// does not excuse moved vectors.
    #[test]
    fn a_retrieval_sample_is_judged_by_ranking_and_cosine() {
        let exact = Output::Parts(vec![
            Output::Task { correct: vec![true; 6] },
            Output::Embeddings { rows: vec![1.0, 0.0, 0.0, 1.0], dim: 2 },
        ]);
        let same = exact.clone();
        assert_eq!(same.distance(&exact), 0.0);
        // Two probes lost: over the one-probe bar, however close the vectors.
        let lost = Output::Parts(vec![
            Output::Task { correct: vec![true, true, true, true, false, false] },
            Output::Embeddings { rows: vec![1.0, 0.0, 0.0, 1.0], dim: 2 },
        ]);
        assert!(lost.distance(&exact) > 1.0);
        // One probe lost is the bar itself; a vector turned past cosine
        // 0.99 fails on its own.
        let turned = Output::Parts(vec![
            Output::Task { correct: vec![true; 6] },
            Output::Embeddings { rows: vec![0.0, 1.0, 0.0, 1.0], dim: 2 },
        ]);
        assert!(turned.distance(&exact) > 1.0);
    }

    /// What went wrong on 2026-12-24: one lucky pass put a size ahead that is
    /// 8% slower over long prompts. Rounds settle that, and leave sizes the
    /// noise cannot tell apart to the better median.
    #[test]
    fn prompt_batches_are_settled_round_for_round() {
        let close = [vec![8.6, 8.7, 7.9], vec![7.95, 8.0, 8.05], vec![9.0, 9.1, 8.9]];
        let mut left = vec![0, 1, 2];
        BatchRace::drop_beaten(&close, &mut left);
        assert!(left.contains(&1) && !left.contains(&2), "{left:?}");
        assert_eq!(BatchRace::ahead(&close, &[0, 1]), 1, "the best pass is the other's, the median is not");
        let steady = [vec![8.6, 8.7, 8.65], vec![7.95, 8.0, 8.05]];
        let mut left = vec![0, 1];
        BatchRace::drop_beaten(&steady, &mut left);
        assert_eq!(left, [1], "8% in every round is settled");
        let even = [vec![8.0, 8.1, 7.9], vec![8.05, 7.95, 8.0]];
        let mut left = vec![0, 1];
        BatchRace::drop_beaten(&even, &mut left);
        assert_eq!(left, [0, 1], "noise is not");
        assert_eq!(BatchRace::sizes(true, 1024), [128, 256, 512, 1024]);
        assert_eq!(BatchRace::sizes(false, 4096), [1024, 2048, 4096]);
        assert_eq!(BatchRace::sizes(false, 1500), [1024, 2048], "2048 holds such a piece whole");
        assert_eq!(BatchRace::sizes(false, 1024), [1024], "nothing to race");
    }

    /// A fake model: knob setting `s` takes `20 - 4·s` ms (or flat when
    /// `flat`), and its argmax goes wrong on every row past `bad_from`.
    struct Fake {
        s: usize,
        bad_from: usize,
        flat: bool,
    }

    impl AutoModel for Fake {
        fn weights_id(&self) -> String {
            "fake".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            let ms = if self.flat { 12 } else { 20 - 4 * self.s as u64 };
            clock::spend(std::time::Duration::from_millis(ms));
            let n = 50;
            let mut rows = vec![0f32; n * 2];
            for i in 0..n {
                let wrong = self.s >= self.bad_from && i < 5;
                rows[i * 2 + usize::from(wrong)] = 1.0;
            }
            Ok(Output::Logits { rows, vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 5, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    #[test]
    fn a_cache_is_half_from_where_that_stops_costing() {
        let g = |x: [f64; 4]| [128, 512, 1024, 2048].into_iter().zip(x).collect::<Vec<_>>();
        // Slower while short, faster once it is streamed.
        assert_eq!(half_from(&g([-0.04, 0.0, 0.05, 0.1]), 0.0), 512);
        // Never slower: always. A tie is taken for the memory.
        assert_eq!(half_from(&g([0.0, -0.005, 0.0, 0.0]), 0.0), 0);
        // Slower at the longest measured: never.
        assert_eq!(half_from(&g([0.1, 0.1, 0.1, -0.03]), 0.0), usize::MAX);
        // A loss is paid for by speed alone.
        assert_eq!(half_from(&g([0.0, 0.01, 0.05, 0.1]), 0.02), 1024);
        // Nothing could be timed.
        assert_eq!(half_from(&[], 0.0), usize::MAX);
    }

    /// The one entry's calibration step is optional: without it no site is
    /// begun or quantised and the sample never runs for calibration; with
    /// it, both happen. (On the background pool, so no thread race: the
    /// model offers no knobs either, and what is left is calibration.)
    #[test]
    fn calibration_is_the_optional_step_of_the_one_entry() {
        #[derive(Default)]
        struct Site {
            began: bool,
            quantised: bool,
        }
        impl QuantSite for Site {
            fn begin_calibration(&mut self) {
                self.began = true;
            }
            fn quantise(&mut self, _: Option<Vec<f32>>) -> Result<(), String> {
                self.quantised = true;
                Ok(())
            }
            fn calibration(&self) -> Option<Vec<f32>> {
                Some(vec![1.0])
            }
            fn release(&mut self) {
                self.quantised = false;
            }
        }
        struct Model {
            id: String,
            site: Site,
        }
        impl AutoModel for Model {
            fn weights_id(&self) -> String {
                self.id.clone()
            }
            fn run_sample(&self) -> Result<Output, String> {
                Ok(Output::Logits { rows: vec![1.0, 0.0], vocab: 2 })
            }
            fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
                vec![(0, &mut self.site)]
            }
            fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        }
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        let mut m = Model { id: format!("tune-one-test-{}", std::process::id()), site: Site::default() };
        let done = with_background_pool(Arc::clone(&pool), || tune_one(ToTune::sample(&mut m, true, false))).unwrap().into_sample();
        assert_eq!(done, Tuned::Done);
        assert!(!m.site.began && !m.site.quantised, "no calibration step ran");
        let done = with_background_pool(pool, || tune_one(ToTune::sample(&mut m, true, true))).unwrap().into_sample();
        assert_eq!(done, Tuned::Done);
        assert!(m.site.began && m.site.quantised, "the calibration step ran");
    }

    #[test]
    fn knob_search_picks_most_aggressive_acceptable_and_faster() {
        let mut m = Fake { s: 0, bad_from: 4, flat: false };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 3);
        assert_eq!(m.s, 3);
    }

    /// Setting 1 loses ~2.7% PPL (every row's logit gap 1 -> 0.5) at
    /// `ms[s]` ms per sample.
    struct Trade {
        s: usize,
        ms: [u64; 2],
    }

    impl AutoModel for Trade {
        fn weights_id(&self) -> String {
            "trade".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            clock::spend(std::time::Duration::from_micros(self.ms[self.s]));
            let gap = if self.s == 1 { 0.5 } else { 1.0 };
            let rows = (0..50).flat_map(|_| [gap, 0.0]).collect();
            Ok(Output::Logits { rows, vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    /// Setting 1 is faster but its sample panics (an arm that cannot
    /// allocate); setting 2 is faster still and works.
    struct Oom {
        s: usize,
    }

    impl AutoModel for Oom {
        fn weights_id(&self) -> String {
            "oom".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            assert!(self.s != 1, "out of device memory");
            std::thread::sleep(std::time::Duration::from_millis(if self.s == 0 { 20 } else { 2 }));
            Ok(Output::Logits { rows: vec![1.0, 0.0, 0.0, 1.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 3, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    #[test]
    fn an_arm_that_panics_is_rejected_not_fatal() {
        let mut m = Oom { s: 0 };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 3, &base).unwrap(), 2);
    }

    /// Three knobs. The second has a setting that looks far faster, and one
    /// whose race never ends.
    struct Endless {
        id: &'static str,
        set: [usize; 3],
    }

    impl AutoModel for Endless {
        fn weights_id(&self) -> String {
            self.id.into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            while self.set[1] == 2 {
                crate::init::checkpoint();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let ms = [24, 12, 6][self.set[0] + self.set[2]] / if self.set[1] == 1 { 3 } else { 1 };
            std::thread::sleep(std::time::Duration::from_millis(ms));
            Ok(Output::Logits { rows: vec![1.0, 0.0, 0.0, 1.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            [("first", 2), ("endless", 3), ("last", 2)].map(|(n, settings)| Knob { name: n.into(), settings, raced_inside: false }).to_vec()
        }
        fn set_knob(&mut self, k: usize, s: usize) {
            self.set[k] = s;
        }
    }

    /// A race that does not end leaves its knob at the best setting it had
    /// proven, saved so, and the knobs after it get theirs. (Gemma 3 4B lost a
    /// three times faster prompt to the default.)
    #[test]
    fn an_endless_race_does_not_hold_up_the_others() {
        KNOB_LIMIT.set(std::time::Duration::from_millis(3000));
        let mut m = Endless { id: "endless-race", set: [0; 3] };
        LOAD.set(Some(0.0));
        PROVISIONAL.set(false);
        assert_eq!(tune_knobs(&mut m).unwrap(), [1, 1, 1]);
        assert_eq!(m.set, [1, 1, 1]);
        assert!(!PROVISIONAL.take(), "for good");
        let t = std::time::Instant::now();
        assert_eq!(tune_knobs(&mut Endless { id: "endless-race", set: [0; 3] }).unwrap(), [1, 1, 1], "saved");
        assert!(t.elapsed() < std::time::Duration::from_millis(3000), "not raced again");
    }

    /// Neither does one that somebody interrupts each time before its limit;
    /// but it is raced again some time.
    #[test]
    fn an_interrupted_race_gets_no_new_limit() {
        use std::time::{Duration, Instant};
        static UNTIL: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
        KNOB_LIMIT.set(Duration::from_secs(2));
        LOAD.set(Some(0.0));
        PROVISIONAL.set(false);
        let mut turns = 0;
        let picks = loop {
            turns += 1;
            assert!(turns < 20, "never over");
            *UNTIL.lock().unwrap() = Some(Instant::now() + Duration::from_millis(700));
            let mut m = Endless { id: "endless-interrupted", set: [0; 3] };
            if let Some(p) = crate::init::interruptible(|| UNTIL.lock().unwrap().is_some_and(|t| Instant::now() >= t), || tune_knobs(&mut m)) {
                break p.unwrap();
            }
        };
        assert_eq!((picks[0], picks[2]), (1, 1));
        assert!(turns > 1, "it was interrupted");
        assert!(PROVISIONAL.take(), "not for good");
    }

    #[test]
    fn unresolved_sample_charges_the_upper_bound() {
        // Eight rows, one of them far off: a mean loss under the budget, but
        // a paired sigma above a third of it. No tie; judged at loss + sigma.
        let base = Output::Logits { rows: vec![0.0; 16], vocab: 2 };
        let mut rows = vec![0.0; 16];
        rows[15] = 1.0;
        let cand = Output::Logits { rows, vocab: 2 };
        let (l, sg) = cand.ppl_loss(&base).unwrap();
        assert!(l < QUALITY_BUDGET && sg > RESOLVED_SIGMA, "loss {l} sigma {sg}");
        assert!((cand.distance(&base) - (l + sg) / QUALITY_BUDGET).abs() < 1e-12);
    }

    #[test]
    fn a_non_finite_row_is_infinitely_wrong() {
        let base = Output::Logits { rows: vec![0.0; 8], vocab: 2 };
        let mut rows = vec![0.0; 8];
        rows[3] = f32::NAN;
        let cand = Output::Logits { rows, vocab: 2 };
        assert!(!cand.acceptable(&base));
        assert_eq!(cand.ppl_loss(&base).unwrap().0, f64::INFINITY);
        assert_eq!(RefRow::new(&[0.0, 1.0]).kl(&[f32::NAN, 0.0]), f64::INFINITY);
    }

    #[test]
    fn ref_row_kl_matches_the_full_row() {
        // Fewer tokens than kept: exact. More: a lower bound close to it.
        for vocab in [500usize, 8000] {
            let row = |a: f32| (0..vocab).map(|i| -0.02 * i as f32 + (i as f32 * a).sin()).collect::<Vec<f32>>();
            let (p, q) = (row(0.7), row(0.71));
            let full = logits_kl_rows(&q, &p, vocab)[0];
            let kl = RefRow::new(&p).kl(&q);
            assert!(kl <= full + 1e-6 && kl > 0.99 * full, "vocab {vocab}: {kl} vs {full}");
        }
    }

    #[test]
    fn a_hopelessly_slow_setting_is_not_judged() {
        // The incumbent samples in 20 ms; setting 1 takes 10 ms, far under
        // twice that, and is judged. Against a 1 ms incumbent it is not.
        for (incumbent, judged) in [(0.02, true), (0.001, false)] {
            QUALITY_USED.with(|c| c.set(0.0));
            SPEED_GIVEN_UP.with(|c| c.set(0.0));
            let mut m = Short { s: 0, loss: 0.005, chunks: std::cell::Cell::new(0) };
            let base = m.run_sample().unwrap();
            INCUMBENT_S.with(|c| c.set(incumbent));
            let pick = search_knob(&mut m, 0, 2, &base).unwrap();
            INCUMBENT_S.with(|c| c.set(f64::INFINITY));
            assert_eq!((pick, m.chunks.get() > 0), (usize::from(judged), judged));
        }
    }

    #[test]
    fn sigma_counts_texts_not_only_rows() {
        // Two texts that agree inside and differ from each other.
        let t = [vec![0.0; 100], vec![0.04; 100]];
        let (l, s) = ppl_loss_clustered(&t);
        assert!((l - (0.02f64.exp() - 1.0)).abs() < 1e-12);
        assert!((s - 0.02 * 0.02f64.exp()).abs() < 1e-9, "{s}");
        assert!(ppl_loss_of(&t.concat()).1 < 0.1 * s);
    }

    /// Setting 1 is faster and truly loses `loss`; the short sample (two
    /// rows, one far off) cannot tell, the extra rows can.
    struct Short {
        s: usize,
        loss: f64,
        chunks: std::cell::Cell<usize>,
    }

    impl AutoModel for Short {
        fn weights_id(&self) -> String {
            "short".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            std::thread::sleep(std::time::Duration::from_millis(if self.s == 0 { 20 } else { 10 }));
            let x = if self.s == 0 { 0.0 } else { 0.4 };
            Ok(Output::Logits { rows: vec![0.0, 0.0, 0.0, x], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
        fn more_rows(&self, _: usize, _: usize) -> Result<Option<Vec<f64>>, String> {
            self.chunks.set(self.chunks.get() + 1);
            Ok(Some(vec![self.loss; 127]))
        }
    }

    #[test]
    fn an_unresolved_sample_is_enlarged_until_it_resolves() {
        for (loss, pick) in [(0.005, 1), (0.08, 0)] {
            QUALITY_USED.with(|c| c.set(0.0));
            SPEED_GIVEN_UP.with(|c| c.set(0.0));
            let mut m = Short { s: 0, loss, chunks: std::cell::Cell::new(0) };
            let base = m.run_sample().unwrap();
            assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), pick, "loss {loss}");
            assert!((JUDGE_MIN_CHUNKS..=JUDGE_CHUNKS).contains(&m.chunks.get()));
        }
    }

    #[test]
    fn ppl_loss_is_exp_kl_and_ties_inside_sigma() {
        let base = Trade { s: 0, ms: [0, 0] }.run_sample().unwrap();
        let worse = Trade { s: 1, ms: [0, 0] }.run_sample().unwrap();
        let (l, sg) = worse.ppl_loss(&base).unwrap();
        assert!((0.02..0.03).contains(&l), "loss {l}");
        assert!(sg < 1e-9, "identical rows have no spread");
        // Inside the 3% budget.
        assert!(worse.acceptable(&base));
        assert_eq!(base.distance(&base), 0.0);
    }

    /// Non-finite logits are the worst output, never a zero-KL match.
    #[test]
    fn non_finite_logits_are_not_acceptable() {
        let out = |rows: Vec<f32>| Output::Logits { rows, vocab: 2 };
        let base = out(vec![0.0, 1.0, 1.0, 0.0]);
        assert!(!out(vec![f32::NAN; 4]).acceptable(&base));
        assert!(!out(vec![0.0, 1.0, f32::INFINITY, 0.0]).acceptable(&base));
        assert!(base.acceptable(&base));
    }

    #[test]
    fn trade_takes_faster_arm_when_gain_beats_loss() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        // +150% speed for -2.7% quality: faster arm.
        let mut m = Trade { s: 0, ms: [20_000, 8_000] };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 1);
    }

    /// Knob 0 is `gpu-prefill-half` on a machine whose per-shape races never
    /// pick the half arm at the judge's lengths: only a forced run shows its
    /// `loss`. Knob 1 is lossless and faster.
    struct HalfArm {
        profile: Arc<crate::flex::switches::Profile>,
        half: (Knob, Box<dyn Fn(usize)>),
        s: [usize; 2],
        loss: f64,
    }

    impl HalfArm {
        fn forced(&self) -> bool {
            crate::flex::switches::scoped(Some(Arc::clone(&self.profile)), crate::flex::switches::half_prefill_forced)
        }
        fn new(loss: f64) -> Self {
            QUALITY_USED.with(|c| c.set(0.0));
            SPEED_GIVEN_UP.with(|c| c.set(0.0));
            let profile = Arc::new(crate::flex::switches::Profile::default());
            let half = crate::flex::switches::half_prefill_knob(&profile);
            Self { profile, half, s: [0; 2], loss }
        }
    }

    impl AutoModel for HalfArm {
        fn weights_id(&self) -> String {
            "half-arm".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            clock::spend(std::time::Duration::from_millis(if self.s[1] == 1 { 8 } else { 20 }));
            // A trace of a difference: the drawn texts decide.
            Ok(Output::Logits { rows: vec![0.0, 0.0, 0.0, if self.forced() { 0.01 } else { 0.0 }], vocab: 2 })
        }
        fn run_affected(&self) -> Result<(), String> {
            clock::spend(std::time::Duration::from_millis(if self.s[0] == 1 { 8 } else { 20 }));
            Ok(())
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![self.half.0.clone(), Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, k: usize, s: usize) {
            self.s[k] = s;
            if k == 0 {
                (self.half.1)(s);
            }
        }
        fn more_rows(&self, _: usize, _: usize) -> Result<Option<Vec<f64>>, String> {
            Ok(Some(vec![if self.forced() { self.loss } else { 0.0 }; 127]))
        }
    }

    /// The integer tensor cores were setting 3 of `gpu-prefill-half`. A tune
    /// that chose them, finished or stopped, runs at setting 2, and nothing
    /// is raced again for it.
    #[test]
    fn a_saved_choice_of_the_integer_cores_is_not_used() {
        let level = |m: &HalfArm| crate::flex::switches::scoped(Some(Arc::clone(&m.profile)), crate::flex::switches::lossy_prefill);
        let key = knobs_key("half-arm");
        let picks = |k: &str| format!("\"picks\":[[\"gpu-prefill-half\",3]{k}],\"busy\":false,\"on\":\"\"");
        crate::persist::write(&key, &format!("{{\"state\":null,\"loss\":0.001,{}}}", picks(",[\"k\",1]")));
        let mut m = HalfArm::new(0.0);
        assert_eq!(tune_knobs(&mut m).unwrap(), [2, 1], "the saved picks");
        assert_eq!(level(&m), 2);
        assert_eq!(cached_pick("half-arm", "gpu-prefill-half"), Some(2));
        crate::persist::remove(&key);
        crate::persist::write(&format!("{key}-partial"), &format!("{{{}}}", picks("")));
        let mut m = HalfArm::new(0.0);
        assert_eq!(tune_knobs(&mut m).unwrap(), [2, 1], "a stopped tune");
        assert_eq!(level(&m), 2);
        // Nor by whoever sets it past what is offered.
        (m.half.1)(3);
        assert_eq!(level(&m), 2);
        crate::persist::remove(&key);
    }

    /// Three knobs no setting of which is worth it; says which were tried,
    /// and is stopped when it comes to `stop_at`.
    struct Stopped {
        id: &'static str,
        stop_at: Option<usize>,
        tried: Vec<usize>,
        on: bool,
    }
    impl AutoModel for Stopped {
        fn weights_id(&self) -> String {
            self.id.into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            clock::spend(std::time::Duration::from_millis(if self.on { 20 } else { 5 }));
            Ok(Output::Logits { rows: vec![1.0, 0.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            (0..3).map(|i| Knob { name: format!("k{i}"), settings: 2, raced_inside: false }).collect()
        }
        fn set_knob(&mut self, k: usize, s: usize) {
            assert!(s == 0 || self.stop_at != Some(k), "stopped");
            self.on = s == 1;
            if s == 1 && !self.tried.contains(&k) {
                self.tried.push(k);
            }
        }
    }

    /// A tune that is stopped goes on where it was, so one that is stopped
    /// often still ends.
    #[test]
    fn a_stopped_tune_keeps_what_it_settled() {
        let mut m = Stopped { id: "stopped-tune", stop_at: Some(1), tried: Vec::new(), on: false };
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tune_knobs(&mut m)));
        assert!(stopped.is_err() && m.tried == [0]);
        let mut m = Stopped { id: "stopped-tune", stop_at: None, tried: Vec::new(), on: false };
        assert_eq!(tune_knobs(&mut m).unwrap(), [0, 0, 0]);
        assert_eq!(m.tried, [1, 2], "the first is settled");
        let mut m = Stopped { id: "stopped-tune", stop_at: Some(0), tried: Vec::new(), on: false };
        assert_eq!(tune_knobs(&mut m).unwrap(), [0, 0, 0], "cached");
        // A knob the saved picks lack is raced alone.
        let key = format!("{KNOBS_KEY}-{}-{}", m.weights_id(), crate::persist::cpu_fingerprint());
        let mut c: KnobCache = serde_json::from_str(&crate::persist::read(&key).unwrap()).unwrap();
        c.picks.retain(|(n, _)| n != "k1");
        crate::persist::write(&key, &serde_json::to_string(&c).unwrap());
        let mut m = Stopped { id: "stopped-tune", stop_at: Some(0), tried: Vec::new(), on: false };
        assert_eq!(tune_knobs(&mut m).unwrap(), [0, 0, 0]);
        assert_eq!(m.tried, [1]);
    }

    impl Stopped {
        fn new(id: &'static str, stop_at: Option<usize>) -> Self {
            Self { id, stop_at, tried: Vec::new(), on: false }
        }
        fn saved(&self) -> KnobCache {
            serde_json::from_str(&crate::persist::read(&format!("{KNOBS_KEY}-{}-{}", self.id, crate::persist::cpu_fingerprint())).unwrap()).unwrap()
        }
    }

    /// A pick timed on a busy machine is as provisional in the tune that uses
    /// it again, however quiet that one is, and an idle server races it.
    #[test]
    fn a_pick_used_again_keeps_its_busy_mark() {
        let redone = |id: &'static str| {
            let mut m = Stopped::new(id, None);
            redoing(true, || tune_knobs(&mut m)).unwrap();
            assert_eq!(m.tried, [0, 1, 2], "{id}: all of it");
            assert!(!m.saved().busy, "{id}: final");
            let mut m = Stopped::new(id, Some(0));
            redoing(true, || tune_knobs(&mut m)).unwrap();
        };
        // Stopped on a busy machine, ended on a quiet one.
        LOAD.set(Some(0.9));
        let mut m = Stopped::new("busy-stopped", Some(1));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tune_knobs(&mut m))).is_err());
        LOAD.set(Some(0.0));
        PROVISIONAL.set(false);
        let mut m = Stopped::new("busy-stopped", None);
        tune_knobs(&mut m).unwrap();
        assert_eq!(m.tried, [1, 2], "the first is settled");
        assert!(m.saved().busy && PROVISIONAL.take());
        redone("busy-stopped");
        // A knob more than the busy tune had.
        let mut m = Stopped::new("busy-lacking", None);
        tune_knobs(&mut m).unwrap();
        let mut c = m.saved();
        assert!(!c.busy);
        c.busy = true;
        c.picks.retain(|(n, _)| n != "k1");
        crate::persist::write(&format!("{KNOBS_KEY}-busy-lacking-{}", crate::persist::cpu_fingerprint()), &serde_json::to_string(&c).unwrap());
        let mut m = Stopped::new("busy-lacking", None);
        tune_knobs(&mut m).unwrap();
        assert_eq!(m.tried, [1]);
        assert!(m.saved().busy && PROVISIONAL.take());
        redone("busy-lacking");
        LOAD.set(None);
    }

    /// Knob 0 halves the time for 2.5%, knob 1 is 2% faster for nothing.
    struct Carried {
        id: &'static str,
        stop: bool,
        s: [usize; 2],
    }
    impl AutoModel for Carried {
        fn weights_id(&self) -> String {
            self.id.into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            clock::spend(std::time::Duration::from_micros([[10_000, 9_800], [5_000, 4_900]][self.s[0]][self.s[1]]));
            Ok(Output::Logits { rows: vec![0.0, 0.0, 0.0, 0.01 * self.s[0] as f32], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            (0..2).map(|i| Knob { name: format!("k{i}"), settings: 2, raced_inside: false }).collect()
        }
        fn set_knob(&mut self, k: usize, s: usize) {
            assert!(!(self.stop && k == 1 && s == 1), "stopped");
            self.s[k] = s;
        }
        fn more_rows(&self, _: usize, _: usize) -> Result<Option<Vec<f64>>, String> {
            Ok(Some(vec![0.025 * self.s[0] as f64; 127]))
        }
    }

    /// What a pick used again loses is not charged to the knob after it: the
    /// picks are those of a tune that ran through.
    #[test]
    fn a_pick_used_again_is_not_charged_to_the_next_knob() {
        let tune = |id| tune_knobs(&mut Carried { id, stop: false, s: [0; 2] }).unwrap();
        assert_eq!(tune("carried"), [1, 1]);
        let mut m = Carried { id: "carried-stopped", stop: true, s: [0; 2] };
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tune_knobs(&mut m))).is_err());
        assert_eq!(tune("carried-stopped"), [1, 1], "stopped before knob 1");
        let key = |id| format!("{KNOBS_KEY}-{id}-{}", crate::persist::cpu_fingerprint());
        let mut c: KnobCache = serde_json::from_str(&crate::persist::read(&key("carried")).unwrap()).unwrap();
        c.picks.pop();
        crate::persist::write(&key("carried-lacking"), &serde_json::to_string(&c).unwrap());
        assert_eq!(tune("carried-lacking"), [1, 1], "knob 1 is new");
    }

    /// Busy picks are gone over by a background tune (the voice's idle
    /// list), never by a load in front of somebody; quiet picks are final
    /// in both.
    #[test]
    fn busy_picks_are_redone_in_the_background_only() {
        let id = "busy-voice-picks";
        for busy in [true, false] {
            let c = serde_json::json!({ "state": null, "picks": [], "busy": busy, "loss": 0.0 });
            crate::persist::write(&format!("{KNOBS_KEY}-{id}-{}", crate::persist::cpu_fingerprint()), &c.to_string());
            assert_eq!(busy_picks(id), busy);
            assert!(!redo_provisional(id), "a load answers with them as they are");
            let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap());
            assert_eq!(with_background_pool(pool, || redo_provisional(id)), busy, "busy {busy}");
        }
    }

    /// A choice from a busy machine is on an idle server's list whatever the
    /// load is when the model is loaded.
    #[test]
    fn a_busy_choice_is_redone_after_a_busy_load_too() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let mut g = crate::onboard::toys::Toy::plain().graph(&device);
        let (id, prompt) = ("busy-at-load", [3u32, 1, 4, 1, 5]);
        LOAD.set(Some(1.0));
        let race = BatchRace::start(&g, id, &prompt, &device).expect("no pick yet");
        crate::persist::write(&race.key, "256 busy");
        let batch = BatchRace::start(&g, id, &prompt, &device).is_some();
        crate::persist::write(&race.key, "256");
        assert!(BatchRace::start(&g, id, &prompt, &device).is_none(), "final");
        let knobs = KnobTuning::new(id, &prompt, &device);
        let names: Vec<(String, usize)> = graph_knobs(&mut g, id, &device).into_iter().map(|(k, _)| (k.name, 0)).collect();
        let mut kept = Vec::new();
        for busy in [true, false] {
            let c = serde_json::json!({ "state": null, "picks": names, "busy": busy, "loss": 0.0 });
            crate::persist::write(&format!("{KNOBS_KEY}-graph-{id}-{}", crate::persist::cpu_fingerprint()), &c.to_string());
            kept.push(!knobs.apply(&mut g));
        }
        LOAD.set(None);
        assert_eq!((batch, kept), (true, vec![true, false]), "batch, knobs from a busy and a quiet tune");
    }

    #[test]
    fn near_ties_go_to_the_smaller_team() {
        let way = |threads, team| StepWay { threads, team, idle: false };
        let ways = [way(4, false), way(4, true), way(8, false), way(8, true)];
        // LFM2.5's steps of one row and of five, in ms.
        assert_eq!(best_step_way(&ways, &[17.1, 15.7, 15.5, 15.4]), 1);
        assert_eq!(best_step_way(&ways, &[42.9, 43.5, 27.9, 26.5]), 3);
        assert_eq!(best_step_way(&ways, &[43.0, 43.5, 27.0, 26.5]), 2, "a team spins");
        assert_eq!(best_step_way(&ways, &[f64::MAX; 4]), 0);
    }

    #[test]
    fn a_step_way_is_saved_and_read_back() {
        for threads in [1, 6] {
            for (team, idle) in [(false, false), (true, false), (false, true)] {
                let w = StepWay { threads, team, idle };
                assert_eq!(StepWay::parse(&w.to_string()), Some(w));
                assert_eq!(StepWay::parse(&format!("{w} busy")), Some(w));
            }
        }
        for bad in ["", "0", "team 4", "-1 team", "{}"] {
            assert_eq!(StepWay::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn draft_step_picks_are_saved_and_read_back_by_band() {
        let (short, wide) = (StepWay { threads: 4, team: true, idle: false }, StepWay { threads: 8, team: true, idle: false });
        assert_eq!(parse_draft_steps(&format!("{short} | {wide}")), Some((short, Some(wide))));
        assert_eq!(parse_draft_steps(&format!("{short} | {wide} busy")), Some((short, Some(wide))));
        // From before the wide band: the short pick alone.
        assert_eq!(parse_draft_steps(&short.to_string()), Some((short, None)));
        for bad in ["", "garbage", "4 team |", "| 8 team", "4 team | 8 team | 2"] {
            assert_eq!(parse_draft_steps(bad), None, "{bad}");
        }
        // The bands may pick differently, and each is kept: on LFM2.5 the
        // larger team won at nine rows as at five, but a model whose short
        // steps tie at four and whose wide ones do not keeps both answers.
        let way = |threads, team| StepWay { threads, team, idle: false };
        let ways = [way(4, false), way(4, true), way(8, false), way(8, true)];
        assert_eq!(best_step_way(&ways, &[17.1, 15.7, 15.5, 15.4]), 1, "short");
        assert_eq!(best_step_way(&ways, &[60.0, 55.0, 45.0, 42.0]), 3, "wide");
    }

    /// A finished tune from before drafted steps had a race: the load does not
    /// wait for it, the idle server runs that one and no other.
    #[test]
    fn a_tune_without_drafted_steps_races_only_those_when_idle() {
        const ID: &str = "drafts-missing";
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let prompt = vec![3u32, 1, 4, 1, 5];
        let toy = || crate::onboard::toys::Toy::plain().graph(&device);
        LOAD.set(Some(0.0));
        tune_graph(&mut toy(), ID, prompt.clone(), &device).unwrap();
        let fp = crate::persist::cpu_fingerprint();
        let (drafts, team) = (format!("draft-steps-v2-{ID}-{fp}"), format!("decode-team-v2-{ID}-{fp}"));
        assert!(crate::persist::read(&drafts).is_some(), "raced with the others");
        // Nothing else may touch what is final: a pick no race would write.
        crate::persist::write(&team, "0 ");
        let _ = std::fs::remove_file(crate::persist::dir().join(&drafts));
        let mut g = toy();
        let knobs = tune_served(&mut g, ID, prompt.clone(), &device, || panic!("tuned")).unwrap().knobs.expect("left for idle time");
        assert!(crate::persist::read(&drafts).is_none(), "not at the load");
        assert!(g.draft_pool.read().unwrap().is_some() && g.host.draft_ways().is_some(), "runs meanwhile, and is checked");
        assert!(knobs.run(&mut g, || false).unwrap().is_some());
        assert!(!knobs.again() && crate::persist::read(&drafts).is_some());
        assert_eq!(std::fs::read_to_string(crate::persist::dir().join(&team)).unwrap(), "0 ");
        // One this version cannot read is raced again, not trusted.
        crate::persist::write(&drafts, "garbage");
        assert!(tune_served(&mut toy(), ID, prompt, &device, || panic!("tuned")).unwrap().knobs.is_some());
        LOAD.set(None);
    }

    /// A split model is owed its whole idle tune — host threads and
    /// speculation, not only its knobs — even when its knobs already stand
    /// final, and only a quiet landing of that tune settles the debt. The
    /// split graph itself needs a card, so what is shown here is the owing
    /// and that an idle run races the legs beyond the knobs.
    #[test]
    fn a_split_model_is_owed_its_whole_idle_tune() {
        const ID: &str = "split-owed";
        // Owed while any leg is unraced or was timed busy; settled only when
        // the knobs stand and a whole tune has landed quiet.
        assert!(split_idle_left(false, false, false), "nothing raced");
        assert!(split_idle_left(true, false, false), "knobs final, the rest never raced");
        assert!(split_idle_left(true, true, true), "timed busy");
        assert!(!split_idle_left(true, false, true), "landed quiet");
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let fp = crate::persist::cpu_fingerprint();
        let threads = format!("threads-graph-v3-{ID}-{fp}");
        for key in [&threads, &split_tuned_key(ID)] {
            crate::persist::remove(key);
        }
        assert!(!split_tuned(ID));
        LOAD.set(Some(0.0));
        let mut g = crate::onboard::toys::Toy::plain().graph(&device);
        let knobs = KnobTuning::new(ID, &[3, 1, 4, 1, 5], &device);
        assert!(knobs.run(&mut g, || false).unwrap().is_some());
        assert!(crate::persist::read(&threads).is_some(), "the idle run races the host threads too");
        assert!(!split_tuned(ID), "the mark is a split model's alone");
        crate::persist::write(&split_tuned_key(ID), "1");
        assert!(split_tuned(ID));
        LOAD.set(None);
    }

    /// qwen2.5 on the processor, 24 December: tuned for 420 s, then for
    /// 217 s at the next start, because one busy tenth of a second had
    /// marked the whole tune. A second start now races nothing it has a
    /// choice for, busy-marked or not: the choices serve as they are, and
    /// only an idle server goes over the busy ones again.
    #[test]
    fn a_second_start_on_the_processor_races_nothing() {
        use crate::models::CausalLm as _;
        const ID: &str = "second-start";
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let prompt = vec![3u32, 1, 4, 1, 5];
        let toy = || crate::onboard::toys::Toy::plain().graph(&device);
        LOAD.set(Some(0.0));
        tune_graph(&mut toy(), ID, prompt.clone(), &device).unwrap();
        let g = toy();
        let vocab = g.forward(&prompt[..1], 0, &mut g.new_cache(), &device).dims()[1];
        let driver = crate::decode::spec_key(&g, vocab, &device);
        // Every choice a start could race again: a race on this quiet
        // machine would rewrite its value and drop a busy mark.
        let saved = || -> Vec<(String, String)> {
            let mut all: Vec<_> = std::fs::read_dir(crate::persist::dir())
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .filter(|n| n.contains(ID) && ["threads-", "decode-team-", "draft-steps-", "kv-cache-", "knobs-", "prompt-batch-", "specdec-"].iter().any(|k| n.starts_with(k)))
                .chain([format!("{driver}-lazyhead")])
                .filter_map(|n| Some((n.clone(), crate::persist::read(&n)?)))
                .collect();
            all.sort();
            all
        };
        let marked = |v: &str| v.contains("\"busy\":true") || v.contains(" busy");
        assert!(saved().len() >= 8, "{:?}", saved());
        for busy in [true, false] {
            for (name, v) in saved() {
                let v = match (v.starts_with('{'), busy) {
                    (true, true) => v.replace("\"busy\":false", "\"busy\":true"),
                    (true, false) => v.replace("\"busy\":true", "\"busy\":false"),
                    (false, true) if !marked(&v) => format!("{v} busy"),
                    (false, false) => v.replace(" busy", ""),
                    _ => v,
                };
                crate::persist::write(&name, &v);
            }
            let before = saved();
            let mut g = toy();
            let races = tune_served(&mut g, ID, prompt.clone(), &device, || panic!("already tuned")).unwrap();
            assert_eq!(saved(), before, "tuned on a busy machine: {busy}");
            assert!(g.pool.read().unwrap().is_some(), "the choices serve as they are");
            // Busy choices are left for an idle server, final ones for nobody.
            assert_eq!((races.knobs.is_some(), races.batch.is_some()), (busy, busy), "busy: {busy}");
        }
        LOAD.set(None);
    }

    /// A finished tune from before several races existed, and a knob it never
    /// met: the load answers with what it has and races none of them, the
    /// idle server races each.
    #[test]
    fn a_tune_missing_races_answers_first_and_races_when_idle() {
        const ID: &str = "races-missing";
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let prompt = vec![3u32, 1, 4, 1, 5];
        let toy = || crate::onboard::toys::Toy::plain().graph(&device);
        LOAD.set(Some(0.0));
        tune_graph(&mut toy(), ID, prompt.clone(), &device).unwrap();
        let fp = crate::persist::cpu_fingerprint();
        let keys: Vec<String> = ["threads-graph-v3", "threads-prefill-graph-v2", "decode-team-v2", "kv-cache-v1", "draft-steps-v1"].iter().map(|k| format!("{k}-{ID}-{fp}")).collect();
        for k in &keys {
            assert!(crate::persist::read(k).is_some(), "{k} raced with the others");
            let _ = std::fs::remove_file(crate::persist::dir().join(k));
        }
        // And a knob the saved tune has no pick for.
        let knobs_key = format!("{KNOBS_KEY}-graph-{ID}-{fp}");
        let mut c: serde_json::Value = serde_json::from_str(&crate::persist::read(&knobs_key).expect("saved")).unwrap();
        let picks = c["picks"].as_array_mut().expect("picks");
        assert!(!picks.is_empty(), "the toy is offered a knob");
        picks.remove(0);
        let n_picks = picks.len();
        crate::persist::write(&knobs_key, &c.to_string());
        let mut g = toy();
        let knobs = tune_served(&mut g, ID, prompt, &device, || panic!("tuned")).unwrap().knobs.expect("left for idle time");
        for k in &keys {
            assert!(crate::persist::read(k).is_none(), "{k} not at the load");
        }
        assert_eq!(g.host.kv_half_from(), usize::MAX, "the cache stays exact meanwhile");
        assert!(knobs.run(&mut g, || false).unwrap().is_some());
        assert!(!knobs.again());
        for k in &keys {
            assert!(crate::persist::read(k).is_some(), "{k} raced when idle");
        }
        let c: serde_json::Value = serde_json::from_str(&crate::persist::read(&knobs_key).expect("saved again")).unwrap();
        assert_eq!(c["picks"].as_array().expect("picks").len(), n_picks + 1, "the missing knob has its pick");
        LOAD.set(None);
    }

    /// A redo that gives way in the race of the f16 cache leaves the cache as
    /// it was, and what it loses in the ledger.
    #[test]
    fn a_stopped_cache_race_keeps_its_loss_in_the_ledger() {
        const ID: &str = "kv-stopped";
        // Made once: on a pinned thread the machine looks like another one.
        static BOOK: std::sync::OnceLock<Ledger> = std::sync::OnceLock::new();
        fn book() -> &'static Ledger {
            BOOK.get_or_init(|| Ledger::of(ID, &crate::backend::cpu_device()))
        }
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let mut g = crate::onboard::toys::Toy::plain().graph(&device);
        g.host.set_kv_half_from(0);
        book().debit(ledger::KV_CACHE, 0.008);
        LOAD.set(Some(0.0));
        // Somebody wants the model once that race has taken its entry out.
        let done = KnobTuning::new(ID, &[3, 1, 4, 1, 5], &device).run(&mut g, || !book().entries().contains_key(ledger::KV_CACHE)).unwrap();
        LOAD.set(None);
        assert!(done.is_none(), "stopped");
        let team = format!("decode-team-v2-{ID}-{}", crate::persist::cpu_fingerprint());
        assert!(crate::persist::read(&team).is_some(), "in that race: the one before it is over");
        assert_eq!(g.host.kv_half_from(), 0);
        assert_eq!(book().entries().get(ledger::KV_CACHE), Some(&0.008));
        assert!(!book().fits(ledger::KNOBS, 0.029), "the knobs may not have it as well");
    }

    #[test]
    fn drawn_texts_are_judged_with_the_half_arm_forced() {
        // Over the budget on the drawn texts only: rejected.
        let mut m = HalfArm::new(0.08);
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 0);
        // Inside it: taken, and a later lossless knob keeps the loss charged.
        let mut m = HalfArm::new(0.01);
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 1);
        assert!((QUALITY_USED.with(std::cell::Cell::get) - 0.01).abs() < 1e-3);
        assert_eq!(search_knob(&mut m, 1, 2, &base).unwrap(), 1);
        assert!((QUALITY_USED.with(std::cell::Cell::get) - 0.01).abs() < 1e-3);
        // The combined judgement sees it as well; an exact setting never
        // runs the arm, forced or not (the reference chunks are drawn so).
        let out = judged(|| m.run_sample()).unwrap();
        assert!(judge(&m, &out, &base).unwrap().0 > 0.0);
        m.set_knob(0, 0);
        assert!(!judged(|| m.forced()));
    }

    /// The affected work's time (a long prompt) is not the sample's: it must
    /// not become the bar a later setting is called hopeless against.
    #[test]
    fn an_inside_race_leaves_the_sample_time_alone() {
        let mut m = HalfArm::new(0.01);
        let base = m.run_sample().unwrap();
        INCUMBENT_S.with(|c| c.set(0.02));
        search_knob(&mut m, 0, 2, &base).unwrap();
        assert!((INCUMBENT_S.with(std::cell::Cell::get) - 0.02).abs() < 1e-12);
        INCUMBENT_S.with(|c| c.set(f64::INFINITY));
    }

    /// A setting raced where it runs (its sample is slower, the work it
    /// speeds up is faster): judged on the sample, traded on that work.
    struct Inside(Trade);
    impl AutoModel for Inside {
        fn weights_id(&self) -> String {
            self.0.weights_id()
        }
        fn run_sample(&self) -> Result<Output, String> {
            self.0.run_sample()
        }
        fn run_affected(&self) -> Result<(), String> {
            clock::spend(std::time::Duration::from_millis(if self.0.s == 1 { 4 } else { 20 }));
            Ok(())
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: true }]
        }
        fn set_knob(&mut self, k: usize, s: usize) {
            self.0.set_knob(k, s);
        }
    }

    #[test]
    fn inside_knob_trades_on_the_work_it_affects() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        let mut m = Inside(Trade { s: 0, ms: [8_000, 20_000] });
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 1);
    }

    /// One knob, exact at both settings, each setting's samples scripted
    /// in milliseconds (the last repeats): a disturbed sample is a slow
    /// entry in the held setting's script.
    struct Disturbed {
        s: usize,
        script: [Vec<u64>; 2],
        runs: [std::cell::Cell<usize>; 2],
    }

    impl Disturbed {
        fn new(held: Vec<u64>, challenger: Vec<u64>) -> Self {
            Self { s: 0, script: [held, challenger], runs: [std::cell::Cell::new(0), std::cell::Cell::new(0)] }
        }
    }

    impl AutoModel for Disturbed {
        fn weights_id(&self) -> String {
            "disturbed".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            let n = self.runs[self.s].get();
            self.runs[self.s].set(n + 1);
            let ms = self.script[self.s][n.min(self.script[self.s].len() - 1)];
            clock::spend(std::time::Duration::from_millis(ms));
            Ok(Output::Logits { rows: vec![1.0, 0.0, 0.0, 1.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    /// 24 Dec 2026 replayed: the held setting reads 103 ms once against
    /// the challenger's 63, its own time 29. One pair must not take the
    /// challenger; the confirming pair times the held setting again.
    #[test]
    fn a_setting_is_not_taken_from_one_disturbed_sample() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        INCUMBENT_S.with(|c| c.set(f64::INFINITY));
        // Held script: the base run, the disturbed race sample, then true.
        let mut m = Disturbed::new(vec![29, 103, 29], vec![63]);
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 0);
        assert!(m.runs[0].get() >= 3, "held setting timed again: {}", m.runs[0].get());
    }

    /// The disturbance outlasts a pair, but the held setting's own time
    /// moved by more than the claimed gain against its last measurement:
    /// the race repeats until it reads true again.
    #[test]
    fn a_held_setting_that_moved_more_than_the_gain_is_raced_again() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        INCUMBENT_S.with(|c| c.set(0.029));
        let mut m = Disturbed::new(vec![29, 103, 103, 29], vec![63]);
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 0);
        INCUMBENT_S.with(|c| c.set(f64::INFINITY));
    }

    /// Best samples favour the challenger by 3%, but the held setting's
    /// own samples disagree by a third and never settle: a gain inside
    /// the race's spread is not taken.
    #[test]
    fn a_gain_inside_the_races_spread_is_not_taken() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        INCUMBENT_S.with(|c| c.set(f64::INFINITY));
        let mut m = Disturbed::new(vec![40, 40, 30, 41, 42], vec![29]);
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 0);
        assert!((spread(&[0.029, 0.0291]) - 0.1 / 29.0).abs() < 1e-9);
        assert_eq!(spread(&[0.029]), f64::INFINITY);
    }

    #[test]
    fn trade_keeps_quality_when_loss_beats_gain() {
        SPEED_GIVEN_UP.with(|c| c.set(0.0));
        QUALITY_USED.with(|c| c.set(0.0));
        // +2% speed for -2.7% quality: better-quality arm, and the 2% given
        // up is charged to the speed budget.
        let mut m = Trade { s: 0, ms: [40_800, 40_000] };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 0);
        let used = SPEED_GIVEN_UP.with(std::cell::Cell::get);
        assert!(used > 0.0 && used < 0.03, "speed given up {used}");
        // With the speed budget spent, the faster arm wins inside the
        // quality budget.
        SPEED_GIVEN_UP.with(|c| c.set(0.03));
        QUALITY_USED.with(|c| c.set(0.0));
        let mut m = Trade { s: 0, ms: [40_800, 40_000] };
        assert_eq!(search_knob(&mut m, 0, 2, &base).unwrap(), 1);
    }

    #[test]
    fn one_bar_for_arms_that_lose_and_arms_that_do_not() {
        let search = |m: &mut dyn FnMut() -> usize| {
            SPEED_GIVEN_UP.with(|c| c.set(0.0));
            QUALITY_USED.with(|c| c.set(0.0));
            m()
        };
        // 2% faster, nothing lost: taken. Half a percent is noise.
        for (us, pick) in [(9_800, 1), (9_950, 0)] {
            let mut m = Booked::new("one-bar", ledger::KNOBS, 0.0, us);
            let base = m.run_sample().unwrap();
            assert_eq!(search(&mut || search_knob(&mut m, 0, 2, &base).unwrap()), pick, "{us} us");
        }
        // 2% faster at a loss of 0.5%: taken; of 2.5%: not.
        for (kl, pick) in [(0.005, 1), (0.025, 0)] {
            let mut m = Booked::new("one-bar", ledger::KNOBS, kl, 9_800);
            let base = m.run_sample().unwrap();
            assert_eq!(search(&mut || search_knob(&mut m, 0, 2, &base).unwrap()), pick, "{kl}");
        }
    }

    /// One choice of a model that makes several: setting 0 samples in 10 ms,
    /// setting 1 in `us` and gives up `kl` nats a token on the drawn texts
    /// (`tie`: all of it on the first text, so inside one sigma).
    struct Booked {
        id: &'static str,
        choice: &'static str,
        kl: f64,
        tie: bool,
        us: u64,
        s: usize,
        samples: std::cell::Cell<usize>,
    }

    impl Booked {
        fn new(id: &'static str, choice: &'static str, kl: f64, us: u64) -> Self {
            Self { id, choice, kl, tie: false, us, s: 0, samples: std::cell::Cell::new(0) }
        }
        fn book(&self) -> Ledger {
            Ledger::of(self.id, &crate::backend::cpu_device())
        }
        fn key(&self) -> String {
            format!("{KNOBS_KEY}-{}-{}", self.weights_id(), crate::persist::cpu_fingerprint())
        }
        fn save(&self, pick: usize, loss: Option<f64>) {
            let c = KnobCache { state: None, picks: vec![("k".into(), pick)], stamps: Vec::new(), busy: false, loss, on: String::new(), distance: None, guess: String::new(), from: String::new() };
            crate::persist::write(&self.key(), &serde_json::to_string(&c).unwrap());
        }
        fn entry(&self) -> f64 {
            self.book().entries().get(self.choice).copied().unwrap_or(0.0)
        }
    }

    impl AutoModel for Booked {
        fn weights_id(&self) -> String {
            format!("{}-{}", self.id, self.choice)
        }
        fn run_sample(&self) -> Result<Output, String> {
            self.samples.set(self.samples.get() + 1);
            clock::spend(std::time::Duration::from_micros(if self.s == 1 { self.us } else { 10_000 }));
            let x = if self.s == 1 && self.kl > 0.0 { 0.01 } else { 0.0 };
            Ok(Output::Logits { rows: vec![0.0, 0.0, 0.0, x], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
        fn ledger(&self) -> Option<(Ledger, &str)> {
            Some((self.book(), self.choice))
        }
        fn more_rows(&self, _: usize, chunk: usize) -> Result<Option<Vec<f64>>, String> {
            let kl = match (self.s, self.tie) {
                (0, _) => 0.0,
                (_, false) => self.kl,
                (_, true) => if chunk == 0 { self.kl * JUDGE_MIN_CHUNKS as f64 } else { 0.0 },
            };
            Ok(Some(vec![kl; 127]))
        }
    }

    #[test]
    fn two_choices_that_fit_alone_do_not_fit_together() {
        // Each is twice as fast for 2%, whichever is raced first.
        for (id, first, second) in [("book-a", ledger::PLACEMENT, ledger::KNOBS), ("book-b", ledger::KNOBS, ledger::PLACEMENT)] {
            let mut a = Booked::new(id, first, 0.02, 5_000);
            let mut b = Booked::new(id, second, 0.02, 5_000);
            assert_eq!(tune_knobs(&mut a).unwrap(), [1]);
            assert!((a.entry() - 0.02f64.exp_m1()).abs() < 1e-9);
            assert_eq!(tune_knobs(&mut b).unwrap(), [0]);
            assert_eq!(b.entry(), 0.0);
            // What is left is there to be used.
            let mut c = Booked::new(id, ledger::LEVELS, 0.009, 5_000);
            assert_eq!(tune_knobs(&mut c).unwrap(), [1]);
        }
    }

    #[test]
    fn a_tie_is_entered_at_its_measured_loss() {
        let mut m = Booked { tie: true, ..Booked::new("book-tie", ledger::KNOBS, 0.008, 9_800) };
        assert_eq!(tune_knobs(&mut m).unwrap(), [1], "a tie goes to the faster arm");
        assert!((m.entry() - 0.008f64.exp_m1()).abs() < 1e-9, "{}", m.entry());
        assert!(m.book().left(ledger::PLACEMENT) < 0.0221);
        // Unresolved: its upper bound. A gain only counts beyond the noise.
        assert_eq!(charged((0.004, 0.02)), 0.024);
        assert_eq!((charged((-0.004, 0.005)), charged((-0.006, 0.005))), (0.0, -0.006));
    }

    #[test]
    fn saved_picks_are_kept_while_they_fit_and_judged_again_when_not() {
        let mut m = Booked::new("book-saved", ledger::KNOBS, 0.01, 5_000);
        m.save(1, Some(0.02));
        // It fits: used as it is, without a run, and entered.
        assert_eq!(tune_knobs(&mut m).unwrap(), [1]);
        assert_eq!((m.samples.get(), m.entry()), (0, 0.02));
        // Another choice has taken 1.5% since: judged again, not raced, and
        // what it is measured to lose now does fit.
        m.book().debit(ledger::CAPTURED_STEP, 0.015);
        assert_eq!(tune_knobs(&mut m).unwrap(), [1]);
        assert_eq!(m.samples.get(), 2, "the reference and the picks");
        assert!((m.entry() - 0.01f64.exp_m1()).abs() < 1e-9);
        // With 2.5% taken it does not.
        m.book().debit(ledger::CAPTURED_STEP, 0.025);
        assert_eq!(tune_knobs(&mut m).unwrap(), [0]);
        assert_eq!((m.s, m.entry()), (0, 0.0));
    }

    /// A finished tune is final: the next start runs nothing, with the budget
    /// spent to the last digit, choices made after it, and on whatever load
    /// it was tuned.
    #[test]
    fn a_finished_tune_is_not_run_again() {
        let mut first = Booked::new("book-final", ledger::KNOBS, 1.03f64.ln(), 5_000);
        assert_eq!(tune_knobs(&mut first).unwrap(), [1]);
        assert!((first.entry() - QUALITY_BUDGET).abs() < 1e-9);
        // What later choices may still take: a rounding each.
        let book = first.book();
        for c in [ledger::CAPTURED_STEP, ledger::KV_CACHE, ledger::ACCEPTANCE] {
            assert!(book.fits(c, 0.9e-9));
            book.debit(c, 0.9e-9);
        }
        assert!(!book.fits(ledger::KNOBS, first.entry()), "the slack is used up");
        for busy in [false, true] {
            let saved = crate::persist::read(&first.key()).unwrap().replace("\"busy\":false", &format!("\"busy\":{busy}"));
            crate::persist::write(&first.key(), &saved);
            let mut next = Booked::new("book-final", ledger::KNOBS, 1.03f64.ln(), 5_000);
            assert_eq!(tune_knobs(&mut next).unwrap(), [1]);
            assert_eq!((next.samples.get(), next.s), (0, 1), "tuned on a busy machine: {busy}");
            assert_eq!(crate::persist::read(&first.key()).unwrap(), saved);
        }
    }

    #[test]
    fn a_blip_does_not_mark_a_tune() {
        let busy = |l: &[f64]| Load(l.to_vec()).busy();
        assert!(!busy(&[]) && !busy(&[0.1]) && busy(&[0.9]));
        assert!(!busy(&[0.9, 0.0, 0.1]) && !busy(&[0.0, 0.1, 1.0, 0.0, 0.2]));
        assert!(busy(&[0.9, 0.0, 0.8]) && busy(&[0.9, 0.8, 0.1, 0.7, 0.2]));
    }

    #[test]
    fn picks_saved_without_a_loss_are_judged_once() {
        let mut m = Booked::new("book-old", ledger::KNOBS, 0.01, 5_000);
        m.save(1, None);
        // As an older version wrote it.
        let old = crate::persist::read(&m.key()).unwrap().replace(",\"loss\":null", "");
        assert!(!old.contains("loss"));
        crate::persist::write(&m.key(), &old);
        assert_eq!(tune_knobs(&mut m).unwrap(), [1]);
        assert_eq!(m.samples.get(), 2, "the reference and the picks, no race");
        assert!((m.entry() - 0.01f64.exp_m1()).abs() < 1e-9);
        assert_eq!(tune_knobs(&mut m).unwrap(), [1]);
        assert_eq!(m.samples.get(), 2, "recorded now");
        // Exact picks lose nothing: no judgement either.
        m.save(0, None);
        assert_eq!((tune_knobs(&mut m).unwrap(), m.samples.get(), m.entry()), (vec![0], 2, 0.0));
    }

    /// An update that changes one knob races that knob alone: the other
    /// keeps its saved pick, even one a race would now take back. A tune
    /// saved before stamps stands as it is, and is stamped as it stands.
    #[test]
    fn only_a_changed_knob_is_tuned_again() {
        struct Two {
            s: [usize; 2],
            samples: std::cell::Cell<usize>,
        }
        impl AutoModel for Two {
            fn weights_id(&self) -> String {
                "changed-knob".into()
            }
            fn run_sample(&self) -> Result<Output, String> {
                self.samples.set(self.samples.get() + 1);
                // `a` at 1 is slower than exact now; `b` is faster the
                // higher it goes. Neither loses anything.
                let us = 10_000 + 5_000 * self.s[0] as u64 - 2_000 * self.s[1] as u64;
                clock::spend(std::time::Duration::from_micros(us));
                Ok(Output::Logits { rows: vec![0.0, 0.0], vocab: 2 })
            }
            fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
                Vec::new()
            }
            fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
            fn knobs(&self) -> Vec<Knob> {
                vec![Knob { name: "a".into(), settings: 2, raced_inside: false }, Knob { name: "b".into(), settings: 3, raced_inside: false }]
            }
            fn set_knob(&mut self, knob: usize, s: usize) {
                self.s[knob] = s;
            }
        }
        let key = format!("{KNOBS_KEY}-changed-knob-{}", crate::persist::cpu_fingerprint());
        let save = |picks: Vec<(String, usize)>, stamps: Vec<(String, u32, usize)>| {
            let c = KnobCache { state: None, picks, stamps, busy: false, loss: Some(0.0), on: String::new(), distance: Some(0.0), guess: String::new(), from: String::new() };
            crate::persist::write(&key, &serde_json::to_string(&c).unwrap());
        };
        // `b` had two settings when its pick was saved; it has three now.
        save(vec![("a".into(), 1), ("b".into(), 0)], vec![("a".into(), 0, 2), ("b".into(), 0, 2)]);
        let mut m = Two { s: [0, 0], samples: std::cell::Cell::new(0) };
        assert_eq!(tune_knobs(&mut m).unwrap(), [1, 2], "`a` kept, `b` raced to its new setting");
        assert_eq!(saved_knobs("changed-knob", "").unwrap().stamps, [("a".into(), 0, 2), ("b".into(), 0, 3)]);
        // As an older version wrote it, without stamps: used as it is,
        // without a run, and stamped for next time.
        save(vec![("a".into(), 1), ("b".into(), 0)], Vec::new());
        let old = crate::persist::read(&key).unwrap().replace(",\"stamps\":[]", "");
        assert!(!old.contains("stamps"));
        crate::persist::write(&key, &old);
        let mut m = Two { s: [0, 0], samples: std::cell::Cell::new(0) };
        assert_eq!(tune_knobs(&mut m).unwrap(), [1, 0]);
        assert_eq!(m.samples.get(), 0, "no race, no judgement");
        assert_eq!(saved_knobs("changed-knob", "").unwrap().stamps, [("a".into(), 0, 2), ("b".into(), 0, 3)]);
    }

    #[test]
    fn knob_search_keeps_exact_when_not_faster() {
        let mut m = Fake { s: 0, bad_from: 9, flat: true };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 0);
    }

    #[test]
    fn knob_search_keeps_exact_when_first_step_degrades() {
        let mut m = Fake { s: 0, bad_from: 1, flat: false };
        let base = m.run_sample().unwrap();
        assert_eq!(search_knob(&mut m, 0, 5, &base).unwrap(), 0);
    }

    #[test]
    fn pool_priority_race_picks_each_side() {
        // Normal measurably faster (a loaded machine starves idle-class
        // workers): normal. A tie or a demoted win: demoted.
        assert!(pool_priority_normal(0.100, 0.080));
        assert!(!pool_priority_normal(0.100, 0.099));
        assert!(!pool_priority_normal(0.080, 0.100));
    }

    /// The two-pass output layer is timed as a request for the best token
    /// runs it and judged on the one pass's logits, which is what every
    /// other choice made with it on is judged on too.
    #[test]
    fn a_two_pass_head_is_timed_and_never_judged_by() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let mut toy = crate::onboard::toys::Toy::plain();
        (toy.x.hidden, toy.x.table, toy.x.vocab) = (256, 256, 2048);
        let stored = crate::disk::Stored::open_gguf(&toy.file(true), &device).unwrap();
        let g = &stored.graph;
        let sample = Arc::new(LmSample::new(vec![3, 1, 4], 4));
        let m = LmKnobs::new(g, "two-pass-toy".into(), sample, device.clone(), Vec::new(), (Ledger::of("two-pass-toy", &device), ledger::KNOBS));
        let same = |a: &Output, b: &Output| a.ppl_loss(b).is_none_or(|l| l == (0.0, 0.0)) && a.distance(b) == 0.0;
        let base = m.run_sample().unwrap();
        crate::flex::switches::two_pass_head_knob(&g.host).1(1);
        assert!(same(&crate::flex::switches::judged(|| m.run_sample()).unwrap(), &base));
        // Another test may be judging, which all of the process sees.
        use crate::flex::switches::judging;
        let timed = (0..100).find_map(|_| {
            let free = !judging();
            let out = m.run_sample().unwrap();
            (free && !judging()).then_some(out)
        });
        assert!(timed.is_none_or(|t| !same(&t, &base)), "the race times two passes");
    }

    #[test]
    fn graph_knobs_offer_the_host_switches_on_the_host_only() {
        let cpu = crate::backend::cpu_device();
        let names: Vec<String> =
            crate::flex::switches::host_knobs(&std::sync::Arc::default(), &cpu, true).into_iter().map(|(k, _)| k.name).collect();
        assert!(names.contains(&"host-fused-gdn".to_string()));
        assert!(names.contains(&"host-prefill-8bit".to_string()), "the prefill integer arms are judged per model");
        assert!(!names.contains(&"host-vnni-limit".to_string()), "no limit to what the packed kernels may round: they round twice");
        assert!(!names.contains(&"host-twin-gemv".to_string()), "a twin is another rounding of the weight, not a kernel for it");
        let names: Vec<String> =
            crate::flex::switches::host_knobs(&std::sync::Arc::default(), &cpu, false).into_iter().map(|(k, _)| k.name).collect();
        assert!(!names.contains(&"host-fused-gdn".to_string()));
    }

    /// A graph in two places runs both sides' kernels in one prompt.
    #[test]
    fn both_sides_have_switches_of_their_own() {
        let p = std::sync::Arc::default();
        let of = |d: &burn::tensor::Device| crate::flex::switches::host_knobs(&p, d, false).into_iter().map(|(k, _)| k.name).collect::<Vec<_>>();
        let host = of(&crate::backend::cpu_device());
        let card = [crate::flex::switches::half_prefill_knob(&p)].map(|(k, _)| k.name);
        assert!(card.iter().all(|k| !host.contains(k)), "one name for two switches would share a pick");
    }

    /// Where experts live is the placement's to decide: no pool knob moves
    /// them, whether the pool's units are on one device or on several.
    #[test]
    fn no_pool_knob_moves_experts() {
        use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};
        let dev = crate::backend::cpu_device();
        let pool = |second: usize| {
            let unit = |device| {
                let w = |d| burn::module::Param::from_tensor(burn::tensor::Tensor::<2>::zeros(d, &dev));
                let weights = ExpertWeights { gate: w([8, 4]), up: w([8, 4]), down: w([4, 8]), act: crate::nn::Activation::Silu };
                let tier = crate::tier::Tier { device, precision: crate::pack::Precision::F32 };
                Arc::new(DeviceExpert::new(weights, dev.clone(), tier, 64)) as Arc<dyn ExpertExec>
            };
            Arc::new(ExpertPool::new(vec![vec![unit(0), unit(second)]]))
        };
        let names = |p: &Arc<ExpertPool>| pool_knobs(p, Some(2), &dev).into_iter().map(|(k, _)| k.name).collect::<Vec<_>>();
        assert_eq!(names(&pool(0)), ["moe-top-k-2"]);
        assert_eq!(names(&pool(1)), ["moe-top-k-2"]);
    }

    #[test]
    fn top_k_knob_spans_k_down_to_half() {
        let pool = Arc::new(crate::nn::ExpertPool::new(vec![vec![]]));
        let (k, f) = moe_top_k_knob(Arc::clone(&pool), 8);
        assert_eq!(k.settings, 5);
        f(4);
        assert_eq!(pool.top_k(8), 4);
        f(0);
        assert_eq!(pool.top_k(8), 8);
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    /// One knob, faster on `on` than exact; counts its samples.
    struct Placed {
        id: &'static str,
        on: &'static str,
        s: usize,
        samples: std::cell::Cell<usize>,
        at: crate::onboard::place::Where,
    }
    impl AutoModel for Placed {
        fn whereabouts(&self) -> crate::onboard::place::Where {
            self.at.clone()
        }
        fn weights_id(&self) -> String {
            self.id.into()
        }
        fn timed_on(&self) -> String {
            self.on.into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            self.samples.set(self.samples.get() + 1);
            clock::spend(std::time::Duration::from_millis(if (self.s == 1) == (self.on == "a") { 5 } else { 10 }));
            Ok(Output::Logits { rows: vec![1.0, 0.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 2, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    #[test]
    fn picks_are_used_on_the_device_they_were_timed_on() {
        let tune = |on| {
            let mut m = Placed { id: "placed", on, s: 0, samples: std::cell::Cell::new(0), at: crate::onboard::place::Where::default() };
            (tune_knobs(&mut m).unwrap()[0], m.samples.get() > 0)
        };
        assert_eq!((tune("a"), tune("a")), ((1, true), (1, false)));
        assert_eq!((tune("b"), tune("b")), ((0, true), (0, false)), "raced there");
        // From before that was recorded: final, as it was.
        let old = crate::persist::read(&knobs_key("placed")).unwrap().replace(",\"on\":\"b\"", "");
        assert!(!old.contains("\"on\""));
        crate::persist::write(&knobs_key("placed"), &old);
        assert_eq!(tune("a"), (0, false));
        // What a stopped tune left in the old format is not read.
        crate::persist::remove(&knobs_key("placed"));
        let partial = format!("{}-partial", knobs_key("placed"));
        crate::persist::write(&partial, "[[\"k\",0]]");
        assert_eq!(tune("a"), (1, true));
    }

    /// Picks raced where a guess had put the weights serve there. They are
    /// kept if the timing puts them in the same place, and raced again, from
    /// where they were, if it does not.
    #[test]
    fn picks_of_a_guessed_placement_are_raced_again_on_another() {
        // Whoever else is at work beside the tests.
        LOAD.set(Some(0.0));
        let tune = |id, plan: &str, guess, redo| {
            let at = crate::onboard::place::Where { plan: plan.into(), guess };
            let mut m = Placed { id, on: "a", s: 0, samples: std::cell::Cell::new(0), at };
            PROVISIONAL.set(false);
            let pick = redoing(redo, || tune_knobs(&mut m)).unwrap()[0];
            (pick, m.samples.get() > 0, PROVISIONAL.take())
        };
        let mark = |id| saved_knobs(id, "a").unwrap().guess;
        for id in ["guess-same", "guess-other"] {
            assert_eq!(tune(id, "x", true, true), (1, true, true), "raced, but not for good");
            assert_eq!(mark(id), "x");
            assert_eq!(tune(id, "x", true, false), (1, false, true), "used meanwhile");
        }
        assert_eq!(tune("guess-same", "x", false, true), (1, false, false), "the timing agrees");
        assert_eq!(mark("guess-same"), "");
        assert_eq!(tune("guess-same", "y", false, true), (1, false, false), "as any other now");
        assert_eq!(tune("guess-other", "y", false, false), (1, false, true), "a load races nothing");
        assert_eq!(tune("guess-other", "y", false, true), (1, true, false), "raced there, for good");
        assert_eq!(mark("guess-other"), "");
        // A stopped race on two guesses is of neither.
        let partial = Partial { on: "a".into(), busy: false, picks: vec![("k".into(), 1)], stamps: Vec::new(), spent: 0.0, guess: "x".into() };
        crate::persist::write(&format!("{}-partial", knobs_key("guess-moved")), &serde_json::to_string(&partial).unwrap());
        assert_eq!(tune("guess-moved", "y", true, true).0, 1);
        assert_eq!(mark("guess-moved"), SEVERAL);
        LOAD.set(None);
    }

    /// A real model on a machine that is not quiet for two looks: its settings
    /// are raced in slices where a guess put its weights, none raced twice;
    /// once a timing has put them elsewhere, they are raced there. Minutes on
    /// a busy machine, so it is not among those every merge runs (`gpu_`).
    #[test]
    #[ignore = "needs MUMMU_OLMOE_GGUF and a CUDA card"]
    #[cfg(feature = "cuda")]
    fn settings_are_raced_in_slices_on_a_guessed_placement() {
        use crate::onboard::place::{self, Patience};
        use std::time::{Duration, Instant};
        static END: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
        struct Restore(Duration);
        impl Drop for Restore {
            fn drop(&mut self) {
                LOAD.set(None);
                KNOB_LIMIT.set(self.0);
            }
        }
        let over = || END.lock().unwrap().is_some_and(|t| Instant::now() >= t);
        let _restore = Restore(KNOB_LIMIT.replace(Duration::from_secs(10)));
        let Some(path) = std::env::var_os("MUMMU_OLMOE_GGUF").map(std::path::PathBuf::from) else {
            eprintln!("skipped: set MUMMU_OLMOE_GGUF to a local OLMoE GGUF");
            return;
        };
        assert!(path.is_file(), "MUMMU_OLMOE_GGUF is not a file: {}", path.display());
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let id = format!("sliced-{}", std::process::id());
        let mut stored = crate::disk::Stored::open_gguf(&path, &host).expect("the model loads");
        let g = &mut stored.graph;
        let key = graph_key(&id, true, &card);
        let partial = || crate::persist::read(&format!("{}-partial", knobs_key(&key))).map(|p| serde_json::from_str::<Partial>(&p).unwrap());

        LOAD.set(Some(1.0));
        place::place_within(g, &id, &card, 950 << 20).expect("placed");
        let guess = place::whereabouts(g);
        assert!(guess.guess && place::split(g) && !guess.plan.is_empty(), "{guess:?}");
        let prompt: Vec<u32> = (0..24).map(|i| 1000 + i * 37 % 5000).collect();
        let knobs = KnobTuning::new(&id, &prompt, &card);
        // A short sample: beside other work a step can take half a second.
        *knobs.kept.lock().unwrap() = Some((guess.plan.clone(), Arc::new(LmSample::new(prompt.clone(), 8))));
        let patience = Patience { looks: 2, slice: Duration::from_secs(20), longest: Duration::from_secs(120) };
        let turn = |g: &crate::onboard::Graph, k: &KnobTuning| patience.turn(place::guessed(g), k.again(), Instant::now());

        let (mut slices, mut settled, mut resumed, mut had) = (0, Vec::new(), 0, 0);
        for look in 1.. {
            assert!(look < 60, "it never ends");
            assert_eq!(turn(g, &knobs), None, "the look comes first");
            assert!(!place::retime(g, &|| false), "busy");
            let Some(slice) = turn(g, &knobs) else {
                assert!(look < 2, "two looks are enough");
                place::look_again(g);
                continue;
            };
            let slice = slice.expect("not to its end");
            *END.lock().unwrap() = Some(Instant::now() + slice);
            let t = Instant::now();
            let done = knobs.run(g, over).expect("it runs");
            slices += 1;
            let judged = knobs.kept.lock().unwrap().as_ref().map_or(0, |k| k.1.more.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len());
            assert!(done.is_some() || judged >= had, "the reference is kept");
            had = judged;
            eprintln!("slice {slices}: {:.1} s of {:.1}, done {}, {judged} texts, {:?}", t.elapsed().as_secs_f64(), slice.as_secs_f64(), done.is_some(), partial().map(|p| (p.picks.len(), p.spent.round())));
            assert_eq!(place::whereabouts(g), guess, "nothing moved");
            let kept = done.is_none().then(partial).map_or_else(
                || saved_knobs(&key, "").map(|c| (c.picks, c.guess)),
                |p| p.map(|p| (p.picks, p.guess)),
            );
            // One that ended before it settled anything left nothing.
            if let Some((picks, of)) = kept {
                assert!(picks.starts_with(&settled) || done.is_some(), "{settled:?} went on as {picks:?}");
                assert_eq!(of, guess.plan, "marked with where it was raced");
                resumed += usize::from(!settled.is_empty());
                settled = picks;
            }
            if done.is_some() {
                break;
            }
            place::look_again(g);
        }
        eprintln!("{slices} slices, {resumed} of them on what one before had settled: {settled:?}");
        assert!(slices > 1 && resumed > 0, "it was cut off and went on");
        assert!(partial().is_none() && knobs.again(), "raced, but not for good");
        assert_eq!(turn(g, &knobs), None);
        place::look_again(g);
        assert!(!place::retime(g, &|| false));
        assert_eq!(turn(g, &knobs), None, "not a second time on the guess");

        // Quiet at last, and with more room.
        LOAD.set(Some(0.0));
        place::limit(g, 1500 << 20);
        place::look_again(g);
        assert!(place::retime(g, &|| false), "timed");
        let timed = place::whereabouts(g);
        assert!(!timed.guess && place::split(g) && timed.plan != guess.plan, "{timed:?}");
        assert_eq!(turn(g, &knobs), Some(None), "to its end");
        assert!(!knobs.apply(g) && knobs.again(), "what the guess had serves, and is not trusted");
        // Only a race leaves something half done.
        *knobs.kept.lock().unwrap() = Some((timed.plan.clone(), Arc::new(LmSample::new(prompt.clone(), 8))));
        for s in (30..).step_by(20) {
            *END.lock().unwrap() = Some(Instant::now() + Duration::from_secs(s));
            let done = knobs.run(g, over).expect("it runs");
            assert!(done.is_none() && s <= 130, "it is raced again");
            if let Some(p) = partial().filter(|p| !p.picks.is_empty()) {
                eprintln!("raced again: {:?} of {} knobs", p.picks, settled.len());
                assert_eq!(p.guess, "", "of the timed placement");
                break;
            }
        }
        assert_eq!(saved_knobs(&key, "").expect("saved").guess, guess.plan, "until that race is over");
    }

    /// A knob of eight settings, faster up to `best` and slower after it;
    /// `runs`: how often the sample ran.
    struct Slope {
        id: &'static str,
        best: usize,
        s: usize,
        runs: std::cell::Cell<usize>,
    }

    impl Slope {
        const fn new(id: &'static str, best: usize) -> Self {
            Self { id, best, s: 0, runs: std::cell::Cell::new(0) }
        }
    }

    impl AutoModel for Slope {
        fn weights_id(&self) -> String {
            self.id.into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            self.runs.set(self.runs.get() + 1);
            clock::spend(std::time::Duration::from_millis(100 + 20 * self.s.abs_diff(self.best) as u64));
            Ok(Output::Logits { rows: vec![1.0, 0.0], vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![Knob { name: "k".into(), settings: 8, raced_inside: false }]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            self.s = s;
        }
    }

    /// Borrowed picks serve at once without a run. Of the same hardware they
    /// are checked and stay; of similar hardware the race starts at them, and
    /// ends where one made from nothing does, sooner if they were right.
    #[test]
    fn borrowed_picks_serve_and_are_gone_over_once() {
        LOAD.set(Some(0.0));
        let tune = |id, best, redo| {
            let mut m = Slope::new(id, best);
            PROVISIONAL.set(false);
            let picks = redoing(redo, || tune_knobs(&mut m)).unwrap();
            (picks[0], m.runs.get(), PROVISIONAL.take())
        };
        let lend = |to: &str, setting: usize, from: &str| {
            let mut c = saved_knobs("slope", "").unwrap();
            c.picks[0].1 = setting;
            (c.from, c.busy) = (from.into(), from == crate::known::SIMILAR);
            crate::persist::write(&knobs_key(to), &serde_json::to_string(&c).unwrap());
        };
        let (pick, cold, again) = tune("slope", 5, false);
        assert_eq!((pick, again), (5, false));
        assert!(saved_knobs("slope", "").unwrap().distance.is_some_and(|d| d <= 1.0), "with what it was judged to be");

        lend("slope-exact", 5, crate::known::EXACT);
        assert!(borrowed("slope-exact"));
        assert_eq!(tune("slope-exact", 5, false), (5, 0, true), "at once, to be looked at");
        let (pick, runs, again) = tune("slope-exact", 5, true);
        assert_eq!((pick, again), (5, false));
        assert!(runs * 3 < cold, "checked in {runs} runs, raced in {cold}");
        assert!(!borrowed("slope-exact"));
        assert_eq!(tune("slope-exact", 5, false), (5, 0, false), "its own now");

        lend("slope-near", 5, crate::known::SIMILAR);
        assert_eq!(tune("slope-near", 5, false), (5, 0, true));
        let (pick, runs, again) = tune("slope-near", 5, true);
        assert_eq!((pick, again), (5, false));
        assert!(runs * 2 < cold, "raced from there in {runs} runs, from nothing in {cold}");
        // It was another setting's hardware.
        lend("slope-far", 5, crate::known::SIMILAR);
        assert_eq!(tune("slope-far", 1, true).0, tune("slope-one", 1, false).0);
        // Not as fast here as nothing at all: raced from the start.
        lend("slope-wrong", 7, crate::known::EXACT);
        assert_eq!(tune("slope-wrong", 1, true).0, 1);
        assert!(!borrowed("slope-wrong"));
        // A setting there is not is the exact one, not the last.
        lend("slope-none", 200, "");
        assert_eq!(tune("slope-none", 5, false).0, 0);
        LOAD.set(None);
    }

    /// The thread races offer counts that leave cores for the driver, not
    /// only powers of two and every core there is.
    #[test]
    fn thread_races_leave_cores_for_the_driver() {
        assert_eq!(thread_counts(16), [2, 4, 8, 14, 15, 16]);
        assert_eq!(thread_counts(8), [2, 4, 6, 7, 8]);
        assert_eq!(thread_counts(4), [2, 3, 4]);
        assert_eq!(thread_counts(2), [1, 2]);
        assert_eq!(thread_counts(1), [1]);
    }

    /// A pick for more cores than an app has in the background runs on those
    /// it has, and stays saved; one timed on those is raced again on all.
    #[test]
    fn a_thread_count_fits_the_cores_there_are() {
        let all = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        let race = |key: &str| race_threads(&|_| (), key, "test", &|| Ok(())).unwrap();
        crate::persist::write("threads-test-fit", "4000 normal");
        assert_eq!(race("threads-test-fit"), (all, true));
        assert_eq!(crate::persist::read("threads-test-fit").as_deref(), Some("4000 normal"));
        LOAD.set(Some(0.0));
        crate::known::RESTRICTED.set(true);
        race("threads-test-some");
        assert!(crate::persist::read("threads-test-some").unwrap().contains(" busy"));
        assert!(!Quiet::new(true).ready(), "not on some of them");
        crate::known::RESTRICTED.set(false);
        assert!(Quiet::new(true).ready());
        redoing(true, || race("threads-test-some"));
        assert!(!crate::persist::read("threads-test-some").unwrap().contains("busy"));
        // Where none can be timed: one lent stays and is its own, so that it
        // is handed on; none at all is no reason to keep the first answer.
        let read = || crate::persist::read("threads-test-lent");
        crate::persist::write("threads-test-lent", "2 normal busy near");
        untimed_threads("threads-test-lent", false, true);
        assert_eq!(read().as_deref(), Some("2 normal busy near"));
        untimed_threads("threads-test-lent", true, true);
        assert_eq!(read().as_deref(), Some("2 normal busy"));
        untimed_threads("threads-test-bare", false, false);
        assert!(crate::persist::read("threads-test-bare").is_none(), "timed, as ever");
        untimed_threads("threads-test-bare", false, true);
        assert!(crate::persist::read("threads-test-bare").unwrap().ends_with(" normal"));
        // Borrowed: raced, whatever is right here, and its own then.
        crate::persist::write("threads-test-near", "2 busy near");
        redoing(true, || race("threads-test-near"));
        let v = crate::persist::read("threads-test-near").unwrap();
        assert!(!v.contains("near") && !v.contains("busy"), "{v}");
        LOAD.set(None);
    }

    /// The one entry the host and the card shared goes to whichever was tuned.
    #[test]
    fn a_shared_entry_goes_to_the_device_it_was_timed_on() {
        let (host, card) = (|id: &str| knobs_key(&format!("graph-{id}")), |id: &str| knobs_key(&format!("graph-{id}-card")));
        let save = |key: &str, knob: &str| crate::persist::write(key, &format!("{{\"state\":null,\"picks\":[[\"weights-precision\",1],[\"{knob}\",0]],\"busy\":false,\"loss\":0.0}}"));
        save(&host("shared-host"), "host-prefill-8bit");
        part_shared_picks("shared-host");
        assert!(crate::persist::read(&host("shared-host")).is_some() && crate::persist::read(&card("shared-host")).is_none());
        save(&host("shared-card"), "gpu-prefill-half");
        part_shared_picks("shared-card");
        assert!(crate::persist::read(&host("shared-card")).is_none());
        assert_eq!(cached_pick("graph-shared-card-card", "weights-precision"), Some(1), "final still");
        // Not a tune: nothing is there, and nothing crashes.
        crate::persist::write(&host("shared-not"), "[1, 2]");
        part_shared_picks("shared-not");
        assert!(!knobs_cached("graph-shared-not"));
    }

    /// A model on the card races its settings there, whatever a copy on the
    /// host was given, and leaves the host's alone.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_card_model_does_not_take_the_hosts_picks() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (cpu, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let toy = |d: &burn::tensor::Device| crate::onboard::toys::Toy::plain().graph(d);
        let (id, prompt) = ("host-then-card", vec![3u32, 1, 4, 1, 5]);
        let saved = |key: &str| crate::persist::read(&format!("{KNOBS_KEY}-{key}-{}", crate::persist::cpu_fingerprint()));
        LOAD.set(Some(0.0));
        tune_graph(&mut toy(&cpu), id, prompt.clone(), &cpu).unwrap();
        let hosts = saved(&format!("graph-{id}"));
        assert!(hosts.is_some());
        let mut g = toy(&gpu);
        let left = tune_served(&mut g, id, prompt.clone(), &gpu, || panic!("a tune on the host is of no use to it")).unwrap();
        let knobs = left.knobs.expect("not raced on the card yet");
        assert!(knobs.ready());
        assert!(knobs.run(&mut g, || true).unwrap().is_none());
        assert!(knobs.run(&mut g, || false).unwrap().is_some() && !knobs.again());
        assert!(saved(&format!("graph-{id}-card")).is_some_and(|v| v.contains("\"on\":\"cuda\"")));
        assert_eq!(saved(&format!("graph-{id}")), hosts);
        let left = tune_served(&mut toy(&gpu), id, prompt, &gpu, || panic!("tuned")).unwrap();
        assert!(left.knobs.is_none(), "final");
        LOAD.set(None);
    }
}
