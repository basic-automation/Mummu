//! **Whisper** (openai/whisper, HF `WhisperForConditionalGeneration`
//! checkpoints such as `openai/whisper-tiny.en`): speech → text, used by
//! [`crate::eval`] to judge synthesised speech by whether it is
//! *intelligible* (word error rate of a transcript), not by closeness to a
//! reference waveform.
//!
//! Its encoder and its decoder are two graphs of the shared blocks, loaded
//! like any checkpoint ([`crate::onboard::onboard_pair`]). What is here is
//! what surrounds them: the spectrogram and the prompt. The greedy decode
//! is the general loop ([`crate::decode::generate_loop`]) under its
//! suppress lists, log-probabilities included; only teacher forcing
//! ([`Whisper::force_logprobs`]) keeps a loop of its own, since it scores
//! given ids rather than picking any.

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

impl WhisperConfig {
    /// The general loop's options for a transcript: greedy, the configured
    /// suppress list, the begin-suppress list on the first token, every
    /// special token past EOS (SOT, language, task, timestamps — text is
    /// all we want), and each token's log-probability.
    fn decode_options(&self) -> crate::decode::SamplerOptions {
        crate::decode::SamplerOptions {
            suppress: self.suppress_tokens.clone(),
            begin_suppress: self.begin_suppress_tokens.clone(),
            suppress_above: Some(self.eos_token_id),
            logprobs: true,
            ..crate::decode::SamplerOptions::greedy()
        }
    }

    /// Timestamp-aware decoding options using the shared
    /// [`crate::decode::SuppressAndTimestamp`] logit rule.
    #[must_use]
    pub fn decode_options_with_timestamps(
        &self,
        timestamps: crate::decode::TimestampRules,
    ) -> crate::decode::SamplerOptions {
        let rule = crate::decode::SuppressAndTimestamp::with_timestamps(
            self.suppress_tokens.clone(),
            self.begin_suppress_tokens.clone(),
            timestamps,
        );
        crate::decode::SamplerOptions {
            logprobs: true,
            logit_rules: vec![std::sync::Arc::new(rule)],
            ..crate::decode::SamplerOptions::greedy()
        }
    }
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
    /// Load `dir/{config.json, tokenizer.json}` and the model: the one GGUF
    /// in `dir` when there is one (both halves in one file,
    /// [`crate::onboard::onboard_pair_gguf`]), else its safetensors.
    ///
    /// # Errors
    /// A file is missing or malformed, more than one GGUF, or the checkpoint
    /// doesn't fit.
    pub fn load(dir: &Path, device: &Device) -> Result<Self, ImportError> {
        let parse = |file: std::path::PathBuf, reason: String| ImportError::Parse { file, reason };
        let cfg_path = required_file(dir, "config.json")?;
        let bytes = std::fs::read(&cfg_path).map_err(|e| parse(cfg_path.clone(), e.to_string()))?;
        let config: WhisperConfig = serde_json::from_slice(&bytes).map_err(|e| parse(cfg_path, e.to_string()))?;
        let tok_path = required_file(dir, "tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| parse(tok_path, e.to_string()))?;
        let (encoder, decoder) = match model_gguf(dir)? {
            Some(path) => crate::onboard::onboard_pair_gguf(&path, device).map_err(|reason| parse(path, reason))?,
            None => crate::onboard::onboard_pair(dir, device)?,
        };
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

    /// Greedy decode over the onboarded graphs through the general loop:
    /// `(ids, log-probs)`, EOS's log-prob last when reached.
    fn decode_greedy(&self, pcm: &[f32], max_tokens: usize) -> (Vec<u32>, Vec<f32>) {
        use crate::models::CausalLm;
        let c = &self.config;
        let prompt = self.prompt();
        let limit = max_tokens.min(c.max_target_positions.saturating_sub(prompt.len()));
        if limit == 0 {
            return (Vec::new(), Vec::new());
        }
        let enc = self.encoder.encode(self.mel(pcm), &self.device);
        let dec_g = &self.decoder;
        let mut cache = dec_g.fresh_cache();
        dec_g.set_memory(&mut cache, &enc);
        let device = &self.device;
        let out = pollster::block_on(crate::decode::generate_loop(
            |ids, past, need_logits| {
                if need_logits {
                    Some(dec_g.forward(ids, past, &mut cache, device))
                } else {
                    dec_g.forward_advance(ids, past, &mut cache, device);
                    None
                }
            },
            &prompt,
            limit,
            &c.decode_options(),
            |id| id == c.eos_token_id,
            |_| std::ops::ControlFlow::Continue(()),
            None,
        ))
        .expect("whisper decode: logits readback");
        (out.ids, out.logprobs)
    }

    /// Teacher-forced log-probabilities of `force` (then EOS):
    /// `force.len() + 1` values, capped by the decoder's positions.
    fn decode_forced(&self, pcm: &[f32], force: &[u32]) -> Vec<f32> {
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
        let limit = (force.len() + 1).min(c.max_target_positions.saturating_sub(prompt.len()));
        while lps.len() < limit {
            let logits = f32s(dec_g.forward(&new, past, &mut cache, &self.device));
            past += new.len();
            let id = force.get(out.len()).copied().unwrap_or(c.eos_token_id);
            lps.push(crate::decode::log_softmax_at(&logits, id as usize));
            if id == c.eos_token_id {
                break;
            }
            out.push(id);
            new = vec![id];
        }
        lps
    }
}

/// The GGUF in `dir`, if it has one.
fn model_gguf(dir: &Path) -> Result<Option<std::path::PathBuf>, ImportError> {
    let read = |e: std::io::Error| ImportError::Parse { file: dir.to_path_buf(), reason: e.to_string() };
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(read)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .collect();
    found.sort();
    match found.len() {
        0 | 1 => Ok(found.pop()),
        _ => Err(ImportError::Parse { file: dir.to_path_buf(), reason: format!("{} GGUF files, one model is loaded: {found:?}", found.len()) }),
    }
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
        self.decode_greedy(pcm, max_tokens).0
    }

    /// Greedy transcript of 16 kHz mono `pcm` (≤ 30 s) with each emitted
    /// token's log-probability (full softmax), EOS included last.
    ///
    /// # Errors
    /// Token decoding fails.
    pub fn transcribe_scored(&self, pcm: &[f32]) -> Result<(String, Vec<f32>), String> {
        let (ids, lp) = self.decode_greedy(pcm, 128);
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
        self.decode_forced(pcm, ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The suppress lists reach the general loop as Whisper means them:
    /// EOS itself is pickable, everything past it is not, and the
    /// begin-suppress list binds only the first token.
    #[test]
    fn decode_options_suppress_as_whisper_means() {
        let c = WhisperConfig {
            num_mel_bins: 80,
            max_target_positions: 448,
            decoder_start_token_id: 50258,
            eos_token_id: 50257,
            suppress_tokens: vec![220],
            begin_suppress_tokens: vec![50257],
            forced_decoder_ids: None,
        };
        let opts = c.decode_options();
        assert_eq!(opts.temperature, 0.0);
        assert!(opts.logprobs);
        assert!(opts.suppressed(220, false), "suppress list always");
        assert!(opts.suppressed(50258, false), "specials past EOS");
        assert!(opts.suppressed(50257, true), "begin-suppress on the first token");
        assert!(!opts.suppressed(50257, false), "EOS pickable after the first token");
        assert!(!opts.suppressed(1000, true), "ordinary text");

        let ts_opts = c.decode_options_with_timestamps(crate::decode::TimestampRules {
            timestamp_begin: 50364,
            timestamp_end: None,
            eos_id: 50257,
            no_timestamps_id: Some(50363),
            max_initial_timestamp_id: Some(50414),
            enabled: true,
        });
        assert_eq!(ts_opts.temperature, 0.0);
        assert!(ts_opts.logprobs);
        assert!(ts_opts.adjusts_logits());
        assert_eq!(ts_opts.logit_rules.len(), 1);
    }

    /// A converted Whisper (a GGUF of both halves with experts, beside its
    /// `config.json` and `tokenizer.json`: `MUMMU_WHISPER_MOE_DIR`) transcribes
    /// the clips `MUMMU_WHISPER_PCM_DIR/<id>.f32` (16 kHz f32le), each id of
    /// `MUMMU_WHISPER_TRANSCRIPTS` (`[{id, text}]`) once. Prints the word
    /// error rate over all their words; `MUMMU_WHISPER_WANT_WER` (percent),
    /// when set, is what it must be within `MUMMU_WHISPER_WITHIN` (default
    /// 0.1) points of. `MUMMU_WHISPER_DEVICE=cuda` runs the rest on the card.
    /// Loads as floats (nothing packed) unless `MUMMU_WHISPER_AS_STORED` is set.
    #[test]
    #[ignore = "needs a converted Whisper and LibriSpeech clips"]
    fn a_converted_whisper_transcribes_as_the_whole_model() {
        let var = |k: &str| std::env::var_os(k).map(std::path::PathBuf::from);
        let (Some(dir), Some(pcm), Some(refs)) = (var("MUMMU_WHISPER_MOE_DIR"), var("MUMMU_WHISPER_PCM_DIR"), var("MUMMU_WHISPER_TRANSCRIPTS")) else {
            eprintln!("skipped: MUMMU_WHISPER_MOE_DIR, MUMMU_WHISPER_PCM_DIR and MUMMU_WHISPER_TRANSCRIPTS say where");
            return;
        };
        let device = match std::env::var("MUMMU_WHISPER_DEVICE").as_deref() {
            #[cfg(feature = "cuda")]
            Ok("cuda") => crate::backend::cuda_device(),
            Ok("cpu") | Err(_) => crate::backend::cpu_device(),
            Ok(other) => panic!("MUMMU_WHISPER_DEVICE {other}: cpu or cuda"),
        };
        // As floats unless MUMMU_WHISPER_AS_STORED: nothing is packed, so no
        // quantized host shortcut (host-vnni-limit, host-twin-gemv) runs.
        let floats = std::env::var_os("MUMMU_WHISPER_AS_STORED").is_none();
        let t0 = std::time::Instant::now();
        let load = || Whisper::load(&dir, &device).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let w = if floats { crate::import::with_float_load(load) } else { load() };
        eprintln!("loaded {} in {:.1} s", if floats { "as floats" } else { "as stored" }, t0.elapsed().as_secs_f64());
        for (half, g) in [("encoder", &w.encoder), ("decoder", &w.decoder)] {
            if let Some(pool) = crate::onboard::moe::pool(g) {
                let on = (0..pool.num_layers()).filter(|&l| pool.bank(l).is_some()).count();
                eprintln!("{half}: experts of {on} of {} rows resident on the run device", pool.num_layers());
            }
        }
        let all: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&refs).unwrap()).unwrap();
        let mut seen = std::collections::HashSet::new();
        let (mut errors, mut words, mut clips) = (0f64, 0usize, 0usize);
        let t0 = std::time::Instant::now();
        for clip in &all {
            let id = clip["id"].as_str().unwrap();
            if !seen.insert(id.to_string()) {
                continue;
            }
            let text = clip["text"].as_str().unwrap();
            let bytes = std::fs::read(pcm.join(format!("{id}.f32"))).unwrap_or_else(|e| panic!("{id}: {e}"));
            let samples: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let heard = w.transcribe(&samples).unwrap();
            let n = crate::eval::normalize_words(text).len();
            #[allow(clippy::cast_precision_loss)]
            let e = crate::eval::wer(text, &heard) * n as f64;
            if e > 0.0 {
                eprintln!("{id}: {e} of {n} words\n  said:  {text}\n  heard: {heard}");
            }
            errors += e;
            words += n;
            clips += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let rate = 100.0 * errors / words as f64;
        println!("word error rate {rate:.2}% ({errors} errors over {words} words of {clips} clips) in {:.1} s on {device:?}", t0.elapsed().as_secs_f64());
        if let Some(want) = std::env::var("MUMMU_WHISPER_WANT_WER").ok().and_then(|v| v.parse::<f64>().ok()) {
            let within = std::env::var("MUMMU_WHISPER_WITHIN").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.1);
            assert!((rate - want).abs() <= within, "{rate:.2}% against {want}%");
        }
    }

    /// The checkpoints of this family are dense: one that is here is refused.
    #[test]
    fn a_dense_checkpoint_is_refused() {
        let Some(dir) = crate::eval::whisper_dir() else {
            eprintln!("skipped: no whisper checkpoint");
            return;
        };
        let e = Whisper::load(&dir, &crate::backend::cpu_device()).err().expect("refused").to_string();
        assert!(e.contains("must be converted to a mixture of experts first"), "{e}");
    }
}
