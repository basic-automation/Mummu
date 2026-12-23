//! **Whisper** (openai/whisper, HF `WhisperForConditionalGeneration`
//! checkpoints such as `openai/whisper-tiny.en`): speech → text, used by
//! [`crate::eval`] to judge synthesised speech by whether it is
//! *intelligible* (word error rate of a transcript), not by closeness to a
//! reference waveform.
//!
//! Its encoder and its decoder are two graphs of the shared blocks, loaded
//! like any checkpoint ([`crate::onboard::onboard_pair`]). What is here is
//! what surrounds them: the spectrogram, the prompt, and a greedy decode
//! under its suppress lists.

use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData};

use crate::audio::mel::{N_FRAMES, log_mel, mel_filters};
use crate::import::{ImportError, required_file};
use crate::onboard::Graph;

/// What decoding needs from the checkpoint's `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct WhisperConfig {
    pub num_mel_bins: usize,
    pub max_target_positions: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
    #[serde(default)]
    pub forced_decoder_ids: Option<Vec<(usize, u32)>>,
}

/// A loaded Whisper.
pub struct Whisper {
    pub config: WhisperConfig,
    /// Frames → hidden states.
    pub encoder: Graph,
    /// Tokens → logits, with cross-attention over those.
    pub decoder: Graph,
    tokenizer: tokenizers::Tokenizer,
    device: Device,
    mel_filters: Vec<f32>,
}

fn f32s<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap_or_default()
}

impl Whisper {
    /// Load `dir/{config.json, model.safetensors, tokenizer.json}`.
    ///
    /// # Errors
    /// A file is missing or malformed, or the checkpoint doesn't fit.
    pub fn load(dir: &Path, device: &Device) -> Result<Self, ImportError> {
        let parse = |file: std::path::PathBuf, reason: String| ImportError::Parse { file, reason };
        let cfg_path = required_file(dir, "config.json")?;
        let bytes = std::fs::read(&cfg_path).map_err(|e| parse(cfg_path.clone(), e.to_string()))?;
        let config: WhisperConfig = serde_json::from_slice(&bytes).map_err(|e| parse(cfg_path, e.to_string()))?;
        let tok_path = required_file(dir, "tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| parse(tok_path, e.to_string()))?;
        let (encoder, decoder) = crate::onboard::onboard_pair(dir, device)?;
        let mel_filters = mel_filters(config.num_mel_bins);
        Ok(Self { config, encoder, decoder, tokenizer, device: device.clone(), mel_filters })
    }

    /// Log-mel features `[1, n_mels, frames]` of 16 kHz mono `pcm`.
    fn mel(&self, pcm: &[f32]) -> Tensor<3> {
        let n_mels = self.config.num_mel_bins;
        let mel = log_mel(pcm, &self.mel_filters, n_mels);
        Tensor::<1>::from_data(
            TensorData::new(mel, [n_mels * N_FRAMES]),
            (&self.device, crate::backend::float_dtype(&self.device)),
        )
        .reshape([1, n_mels, N_FRAMES])
    }

    /// Encoder output `[1, frames/2, d]` for 16 kHz mono `pcm` (≤ 30 s; the
    /// rest is cut).
    #[must_use]
    pub fn encode(&self, pcm: &[f32]) -> Tensor<3> {
        self.encoder.encode(self.mel(pcm), &self.device)
    }

    /// The decoder prompt: start token plus the forced ids.
    fn prompt(&self) -> Vec<u32> {
        let c = &self.config;
        let mut prompt = vec![c.decoder_start_token_id];
        if let Some(forced) = &c.forced_decoder_ids {
            let mut f = forced.clone();
            f.sort_unstable();
            for (pos, id) in f {
                if pos == prompt.len() {
                    prompt.push(id);
                }
            }
        }
        prompt
    }

    /// Decode over the onboarded graphs — greedily, or along `force` (then
    /// EOS) — calling `step` with each step's logits (before the pick):
    /// `(ids, log-probs)`, EOS's log-prob last when reached.
    fn decode_with(
        &self,
        pcm: &[f32],
        force: Option<&[u32]>,
        max_tokens: usize,
        mut step: impl FnMut(&[f32]),
    ) -> (Vec<u32>, Vec<f32>) {
        use crate::models::CausalLm;
        let dec_g = &self.decoder;
        let enc = self.encoder.encode(self.mel(pcm), &self.device);
        let c = &self.config;
        let mut cache = dec_g.fresh_cache();
        dec_g.set_memory(&mut cache, &enc);
        let prompt = self.prompt();
        let mut out: Vec<u32> = Vec::new();
        let mut lps: Vec<f32> = Vec::new();
        let mut new = prompt.clone();
        let mut past = 0usize;
        let limit = max_tokens.min(c.max_target_positions.saturating_sub(prompt.len()));
        while lps.len() < limit {
            let logits = f32s(dec_g.forward(&new, past, &mut cache, &self.device));
            step(&logits);
            past += new.len();
            let id = match force {
                Some(f) => f.get(out.len()).copied().unwrap_or(c.eos_token_id),
                None => pick(&logits, c, out.is_empty()),
            };
            lps.push(log_softmax_at(&logits, id as usize));
            if id == c.eos_token_id {
                break;
            }
            out.push(id);
            new = vec![id];
        }
        (out, lps)
    }
}

/// `log softmax(logits)[i]`.
fn log_softmax_at(logits: &[f32], i: usize) -> f32 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|v| f64::from(v - m).exp()).sum();
    (f64::from(logits.get(i).copied().unwrap_or(f32::NEG_INFINITY) - m) - z.ln()) as f32
}

impl Whisper {
    /// Greedy transcript of 16 kHz mono `pcm` (≤ 30 s).
    ///
    /// # Errors
    /// Token decoding fails.
    pub fn transcribe(&self, pcm: &[f32]) -> Result<String, String> {
        let ids = self.transcribe_ids(pcm, 128);
        self.tokenizer.decode(&ids, true).map(|s| s.trim().to_string()).map_err(|e| e.to_string())
    }

    /// Greedy token ids (no prompt, no EOS).
    #[must_use]
    pub fn transcribe_ids(&self, pcm: &[f32], max_tokens: usize) -> Vec<u32> {
        self.decode_with(pcm, None, max_tokens, |_| {}).0
    }

    /// Greedy transcript of 16 kHz mono `pcm` (≤ 30 s) with each emitted
    /// token's log-probability (full softmax), EOS included last.
    ///
    /// # Errors
    /// Token decoding fails.
    pub fn transcribe_scored(&self, pcm: &[f32]) -> Result<(String, Vec<f32>), String> {
        let (ids, lp) = self.decode_with(pcm, None, 128, |_| {});
        let t = self.tokenizer.decode(&ids, true).map_err(|e| e.to_string())?;
        Ok((t.trim().to_string(), lp))
    }

    /// Text tokens of `text` as a transcript (leading space, no specials).
    ///
    /// # Errors
    /// Tokenising fails.
    pub fn text_ids(&self, text: &str) -> Result<Vec<u32>, String> {
        let enc = self.tokenizer.encode(format!(" {}", text.trim()), false).map_err(|e| e.to_string())?;
        Ok(enc.get_ids().to_vec())
    }

    /// Teacher-forced log-probabilities of `ids` (then EOS) as the
    /// transcript of 16 kHz `pcm` (≤ 30 s): `ids.len() + 1` values.
    #[must_use]
    pub fn force_logprobs(&self, pcm: &[f32], ids: &[u32]) -> Vec<f32> {
        self.decode_with(pcm, Some(ids), ids.len() + 1, |_| {}).1
    }
}

/// Greedy pick under Whisper's suppression: the configured suppress list,
/// the begin-suppress list on the first step, and every special token
/// (> EOS: SOT, language, task, timestamps) since text is all we want.
fn pick(logits: &[f32], c: &WhisperConfig, first: bool) -> u32 {
    let mut best = (f32::NEG_INFINITY, c.eos_token_id);
    for (i, &v) in logits.iter().enumerate() {
        let id = i as u32;
        if id > c.eos_token_id
            || c.suppress_tokens.contains(&id)
            || (first && c.begin_suppress_tokens.contains(&id))
        {
            continue;
        }
        if v > best.0 {
            best = (v, id);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::mel::{SAMPLE_RATE, resample};

    /// The checkpoint (`whisper_dir`) against the plain forward: encoder
    /// output and the logits of every greedy step, over a vowel-like signal.
    #[test]
    fn the_graphs_run_as_the_plain_forward() {
        use crate::onboard::reference::Reference;
        let Some(dir) = crate::eval::whisper_dir() else {
            eprintln!("skipped: no whisper checkpoint");
            return;
        };
        let pcm: Vec<f32> = (0..3 * SAMPLE_RATE as usize)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let tone = |hz: f32| (std::f32::consts::TAU * hz * t).sin();
                (t * 3.0 * std::f32::consts::PI).sin().abs() * (0.3 * tone(140.0) + 0.2 * tone(700.0) + 0.1 * tone(1200.0))
            })
            .collect();
        let w = Whisper::load(&dir, &crate::backend::cpu_device()).expect("load whisper");
        let memory = Reference(&w.encoder).encode(&[], Some(w.mel(&pcm)), &w.device);
        let apart = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let enc = apart(&f32s(memory.clone()), &f32s(w.encode(&pcm)));
        let mut steps = Vec::new();
        let ids = w.decode_with(&pcm, None, 64, |l| steps.push(l.to_vec())).0;
        let mut cache = w.decoder.fresh_cache();
        w.decoder.set_memory(&mut cache, &memory);
        let (mut new, mut past, mut worst) = (w.prompt(), 0, 0f32);
        for (i, got) in steps.iter().enumerate() {
            use crate::models::CausalLm;
            let want = f32s(Reference(&w.decoder).forward(&new, past, &mut cache, &w.device));
            worst = worst.max(apart(&want, got) / want.iter().fold(1f32, |m, v| m.max(v.abs())));
            assert_eq!(pick(&want, &w.config, i == 0), ids.get(i).copied().unwrap_or(w.config.eos_token_id), "step {i}");
            past += new.len();
            new = ids.get(i).map(|&i| vec![i]).unwrap_or_default();
        }
        eprintln!("whisper: encoder apart by {enc:.1e}, logits by {worst:.1e} of their peak over {} steps", steps.len());
        assert!(steps.len() > 1 && enc < 1e-2 && worst < 1e-4, "encoder {enc}, logits {worst}");
    }

    /// The decoder graph's static step (cross-attention memory and causal
    /// self-attention per slot, sliced positions gathered per slot) equals
    /// its dynamic decode. Needs a checkpoint.
    #[test]
    fn decoder_static_step_matches_dynamic() {
        let Some(dir) = crate::eval::whisper_dir() else {
            eprintln!("skipped: no whisper checkpoint");
            return;
        };
        let w = Whisper::load(&dir, &crate::backend::cpu_device()).expect("load whisper");
        let pcm: Vec<f32> = (0..SAMPLE_RATE as usize).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        let memory = w.encode(&pcm);
        let dec = &w.decoder;
        let mut cache = dec.fresh_cache();
        dec.set_memory(&mut cache, &memory);
        let worst = crate::onboard::tests::static_parity(dec, cache, &[50258, 50259, 50359], &[50363, 400, 401, 402]);
        eprintln!("whisper decoder static vs dynamic: {worst:e}");
        assert!(worst < 1e-4, "static vs dynamic {worst}");
    }

    /// Transcribes a Kokoro clip of a Tang sentence. Needs the checkpoint
    /// (`MUMMU_WHISPER_DIR` or a known location, see [`crate::eval`]), a
    /// 24 kHz f32 clip at `MUMMU_WHISPER_CLIP`, and its text in a sidecar
    /// `.txt` next to it (`clip-s1.f32` → `clip-s1.txt`); skips otherwise.
    #[test]
    fn transcribes_a_kokoro_clip() {
        let (Some(dir), Some(clip)) = (crate::eval::whisper_dir(), std::env::var_os("MUMMU_WHISPER_CLIP")) else {
            eprintln!("skipped: no whisper checkpoint / MUMMU_WHISPER_CLIP");
            return;
        };
        let sidecar = std::path::Path::new(&clip).with_extension("txt");
        let Ok(want) = std::fs::read_to_string(&sidecar) else {
            eprintln!("skipped: no clip text at {}", sidecar.display());
            return;
        };
        let want = want.trim();
        let pcm: Vec<f32> = std::fs::read(&clip)
            .expect("clip")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let w = Whisper::load(&dir, &crate::backend::cpu_device()).expect("load whisper");
        let text = w.transcribe(&resample(&pcm, 24_000, SAMPLE_RATE)).expect("transcribe");
        eprintln!("transcript: {text:?}");
        let wer = crate::eval::wer(want, &text);
        assert!(wer <= 0.25, "WER {wer:.2} for {text:?}");
    }
}
