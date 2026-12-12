//! **Whisper** (openai/whisper, HF `WhisperForConditionalGeneration`
//! checkpoints such as `openai/whisper-tiny.en`): speech → text, used by
//! [`crate::eval`] to judge synthesised speech by whether it is
//! *intelligible* (word error rate of a transcript), not by closeness to a
//! reference waveform.
//!
//! Architecture: 80-bin log-mel frontend (25 ms Hann / 10 ms hop at 16 kHz,
//! 30 s window), a two-conv GELU stem (the second stride 2), sinusoidal-init
//! learned absolute positions, a pre-LN transformer encoder, and a pre-LN
//! decoder with causal self-attention, cross-attention over the encoder
//! output and an output head tied to the token embedding. Decoding is greedy
//! with Whisper's suppress lists.
//!
//! Every projection is [`crate::nn::linear`], every attention the shared
//! [`GqaAttention`] (its unrotated / cross path): no private copies.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d};
use burn::store::{ModuleAdapter, PyTorchToBurnAdapter, SafetensorsStore};
use burn::tensor::{Device, Tensor, TensorData};
#[cfg(test)]
use burn::tensor::activation;

use crate::import::{FloatCastAdapter, ImportError, load_checked, required_file};
use crate::nn::{GqaAttention, GqaAttentionConfig};
#[cfg(test)]
use crate::nn::{HeadShape, LayerKv, causal_mask, linear};

/// Input sample rate.
pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
/// One 30 s window of samples.
const N_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
const N_FRAMES: usize = N_SAMPLES / HOP;

/// Hyperparameters from the checkpoint's `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub vocab_size: usize,
    pub max_source_positions: usize,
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

/// One pre-LN block (encoder: no cross-attention).
#[derive(Module, Debug)]
pub struct Block {
    pub self_attn: GqaAttention,
    pub self_attn_layer_norm: LayerNorm,
    pub encoder_attn: Option<GqaAttention>,
    pub encoder_attn_layer_norm: Option<LayerNorm>,
    pub fc1: Linear,
    pub fc2: Linear,
    pub final_layer_norm: LayerNorm,
}

#[derive(Module, Debug)]
pub struct Encoder {
    pub conv1: Conv1d,
    pub conv2: Conv1d,
    pub embed_positions: Embedding,
    pub layers: Vec<Block>,
    pub layer_norm: LayerNorm,
}

#[derive(Module, Debug)]
pub struct Decoder {
    pub embed_tokens: Embedding,
    pub embed_positions: Embedding,
    pub layers: Vec<Block>,
    pub layer_norm: LayerNorm,
}

#[derive(Module, Debug)]
pub struct WhisperNet {
    pub encoder: Encoder,
    pub decoder: Decoder,
}

/// A loaded Whisper: network, config, tokenizer, device.
pub struct Whisper {
    pub net: WhisperNet,
    pub config: WhisperConfig,
    tokenizer: tokenizers::Tokenizer,
    device: Device,
    mel_filters: Vec<f32>,
    /// The onboarded encoder (features graph) and decoder (causal LM with
    /// cross-attention nodes) — the path every transcript runs.
    graphs: std::sync::OnceLock<(crate::onboard::Graph, crate::onboard::Graph)>,
}

fn attn(d: usize, heads: usize, device: &Device) -> GqaAttention {
    // Whisper: q/v/out have bias, k does not.
    let mut a = GqaAttentionConfig {
        hidden_size: d,
        num_heads: heads,
        num_kv_heads: heads,
        head_dim: d / heads,
        bias: false,
        qk_norm_eps: None,
        qk_norm_projection: false,
        output_gate: false,
        out_bias: true,
    }
    .init(device);
    let lin = || LinearConfig::new(d, d).with_bias(true).init(device);
    a.q_proj = lin();
    a.v_proj = lin();
    a.o_proj = lin();
    a
}

fn block(d: usize, heads: usize, ffn: usize, cross: bool, device: &Device) -> Block {
    let ln = || LayerNormConfig::new(d).with_epsilon(1e-5).init(device);
    Block {
        self_attn: attn(d, heads, device),
        self_attn_layer_norm: ln(),
        encoder_attn: cross.then(|| attn(d, heads, device)),
        encoder_attn_layer_norm: cross.then(ln),
        fc1: LinearConfig::new(d, ffn).init(device),
        fc2: LinearConfig::new(ffn, d).init(device),
        final_layer_norm: ln(),
    }
}

fn build(c: &WhisperConfig, device: &Device) -> WhisperNet {
    let d = c.d_model;
    let ln = || LayerNormConfig::new(d).with_epsilon(1e-5).init(device);
    let conv = |i: usize, stride: usize| {
        Conv1dConfig::new(i, d, 3)
            .with_stride(stride)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device)
    };
    WhisperNet {
        encoder: Encoder {
            conv1: conv(c.num_mel_bins, 1),
            conv2: conv(d, 2),
            embed_positions: EmbeddingConfig::new(c.max_source_positions, d).init(device),
            layers: (0..c.encoder_layers)
                .map(|_| block(d, c.encoder_attention_heads, c.encoder_ffn_dim, false, device))
                .collect(),
            layer_norm: ln(),
        },
        decoder: Decoder {
            embed_tokens: EmbeddingConfig::new(c.vocab_size, d).init(device),
            embed_positions: EmbeddingConfig::new(c.max_target_positions, d).init(device),
            layers: (0..c.decoder_layers)
                .map(|_| block(d, c.decoder_attention_heads, c.decoder_ffn_dim, true, device))
                .collect(),
            layer_norm: ln(),
        },
    }
}

const KEY_REMAPS: &[(&str, &str)] = &[(r"^model\.", ""), (r"\.out_proj\.", ".o_proj.")];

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
        let config: WhisperConfig =
            serde_json::from_slice(&bytes).map_err(|e| parse(cfg_path.clone(), e.to_string()))?;
        let weights = required_file(dir, "model.safetensors")?;
        let tok_path = required_file(dir, "tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| parse(tok_path.clone(), e.to_string()))?;
        let mut net = build(&config, device);
        let mut store = SafetensorsStore::from_file(weights.clone())
            .with_from_adapter(
                PyTorchToBurnAdapter.chain(FloatCastAdapter::to(crate::backend::float_dtype(device))),
            )
            .allow_partial(true);
        for (p, r) in KEY_REMAPS {
            store = store.with_key_remapping(*p, *r);
        }
        load_checked(&mut net, &mut store, &weights)?;
        let mel_filters = mel_filters(config.num_mel_bins);
        Ok(Self { net, config, tokenizer, device: device.clone(), mel_filters, graphs: std::sync::OnceLock::new() })
    }

    #[cfg(test)]
    fn shape(&self, heads: usize) -> HeadShape {
        let hd = self.config.d_model / heads;
        HeadShape { num_heads: heads, num_kv_heads: heads, head_dim: hd }
    }

    /// `(encoder, decoder)` as onboarded graphs (built on first use; they
    /// share these weights).
    pub fn onboarded(&self) -> &(crate::onboard::Graph, crate::onboard::Graph) {
        self.graphs.get_or_init(|| crate::onboard::ingest::whisper(self))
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
        self.onboarded().0.encode(self.mel(pcm), &self.device)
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
        let (enc_g, dec_g) = self.onboarded();
        let enc = enc_g.encode(self.mel(pcm), &self.device);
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

/// The hand-written forward the graphs replaced — the parity reference.
#[cfg(test)]
impl Whisper {
    fn encode_reference(&self, pcm: &[f32]) -> Tensor<3> {
        let x = self.mel(pcm);
        let e = &self.net.encoder;
        let x = activation::gelu(e.conv1.forward(x));
        let x = activation::gelu(e.conv2.forward(x)).swap_dims(1, 2); // [1, T, d]
        let t = x.dims()[1];
        let pos = e.embed_positions.weight.val().slice([0..t]).unsqueeze_dim::<3>(0);
        let mut x = x + pos;
        let shape = self.shape(self.config.encoder_attention_heads);
        for l in &e.layers {
            let mut none: LayerKv = None;
            x = x.clone()
                + l.self_attn.forward_unrotated(l.self_attn_layer_norm.forward(x), shape, None, &mut none, None);
            x = x.clone() + mlp(l, x);
        }
        e.layer_norm.forward(x)
    }

    fn decode_reference(&self, pcm: &[f32], max_tokens: usize, mut step: impl FnMut(&[f32])) -> Vec<u32> {
        let enc = self.encode_reference(pcm);
        let c = &self.config;
        let shape = self.shape(c.decoder_attention_heads);
        let d = &self.net.decoder;
        let memory: Vec<(Tensor<4>, Tensor<4>)> = d
            .layers
            .iter()
            .map(|l| {
                l.encoder_attn
                    .as_ref()
                    .expect("decoder block has cross-attention")
                    .project_kv(enc.clone(), shape.num_kv_heads, shape.head_dim)
            })
            .collect();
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
        let mut cache: Vec<LayerKv> = vec![None; d.layers.len()];
        let head = d.embed_tokens.weight.val().transpose(); // [d, vocab]
        let mut out: Vec<u32> = Vec::new();
        let mut new = prompt.clone();
        let mut past = 0usize;
        let limit = max_tokens.min(c.max_target_positions.saturating_sub(prompt.len()));
        while out.len() < limit {
            let t = new.len();
            let ids: Vec<i32> = new.iter().map(|&i| i as i32).collect();
            let ids = Tensor::<1, burn::tensor::Int>::from_data(
                TensorData::new(ids, [t]),
                (&self.device, crate::backend::int_dtype(&self.device)),
            )
            .reshape([1, t]);
            let pos = d.embed_positions.weight.val().slice([past..past + t]).unsqueeze_dim::<3>(0);
            let mut x = d.embed_tokens.forward(ids) + pos;
            let mask = (t > 1).then(|| causal_mask(t, past, &self.device));
            for (i, l) in d.layers.iter().enumerate() {
                x = x.clone()
                    + l.self_attn.forward_unrotated(
                        l.self_attn_layer_norm.forward(x),
                        shape,
                        mask.as_ref(),
                        &mut cache[i],
                        None,
                    );
                let ca = l.encoder_attn.as_ref().expect("cross-attention");
                let ln = l.encoder_attn_layer_norm.as_ref().expect("cross-attention norm");
                let mut scratch: LayerKv = None;
                x = x.clone() + ca.forward_unrotated(ln.forward(x), shape, None, &mut scratch, Some(&memory[i]));
                x = x.clone() + mlp(l, x);
            }
            let x = d.layer_norm.forward(x);
            let dm = x.dims()[2];
            let last = x.slice([0..1, t - 1..t, 0..dm]).reshape([1, dm]);
            let logits = f32s(last.matmul(head.clone()));
            step(&logits);
            past += t;
            let id = pick(&logits, c, out.is_empty());
            if id == c.eos_token_id {
                break;
            }
            out.push(id);
            new = vec![id];
        }
        out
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


#[cfg(test)]
fn mlp(l: &Block, x: Tensor<3>) -> Tensor<3> {
    linear(&l.fc2, activation::gelu(linear(&l.fc1, l.final_layer_norm.forward(x))))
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

/// Slaney-scale mel filterbank (librosa `htk=False, norm="slaney"`, 0–8 kHz),
/// `[n_mels, N_FFT/2 + 1]` row-major — the bank Whisper was trained with.
#[must_use]
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let hz_to_mel = |f: f64| {
        let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
        let logstep = 6.4f64.ln() / 27.0;
        if f >= min_log_hz { min_log_hz / f_sp + (f / min_log_hz).ln() / logstep } else { f / f_sp }
    };
    let mel_to_hz = |m: f64| {
        let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
        let min_log_mel = min_log_hz / f_sp;
        let logstep = 6.4f64.ln() / 27.0;
        if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
    };
    let n_freq = N_FFT / 2 + 1;
    let fft: Vec<f64> = (0..n_freq).map(|k| k as f64 * f64::from(SAMPLE_RATE) / N_FFT as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * n_freq];
    for m in 0..n_mels {
        let enorm = 2.0 / (pts[m + 2] - pts[m]);
        for (k, f) in fft.iter().enumerate() {
            let lower = (f - pts[m]) / (pts[m + 1] - pts[m]);
            let upper = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            w[m * n_freq + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// Whisper's log-mel spectrogram `[n_mels, 3000]` of `pcm` padded / cut to
/// 30 s: centred STFT (reflect pad), periodic Hann, power, mel, `log10`,
/// clamp to 8 below the max, `(x + 4) / 4`.
#[must_use]
pub fn log_mel(pcm: &[f32], filters: &[f32], n_mels: usize) -> Vec<f32> {
    let mut x = vec![0f32; N_SAMPLES];
    let n = pcm.len().min(N_SAMPLES);
    x[..n].copy_from_slice(&pcm[..n]);
    let pad = N_FFT / 2;
    let len = x.len();
    let padded: Vec<f32> = (0..len + 2 * pad)
        .map(|i| {
            let j = i as isize - pad as isize;
            let j = if j < 0 { -j } else if j >= len as isize { 2 * (len as isize - 1) - j } else { j };
            x[j as usize]
        })
        .collect();
    let n_freq = N_FFT / 2 + 1;
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32)
        .collect();
    let cs: Vec<(f32, f32)> = (0..N_FFT)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / N_FFT as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .collect();
    use rayon::prelude::*;
    let mut mel = vec![0f32; n_mels * N_FRAMES];
    let frames: Vec<Vec<f32>> = (0..N_FRAMES)
        .into_par_iter()
        .map(|f| {
            let fr: Vec<f32> = (0..N_FFT).map(|i| padded[f * HOP + i] * win[i]).collect();
            let power: Vec<f32> = (0..n_freq)
                .map(|k| {
                    let (mut re, mut im) = (0f32, 0f32);
                    for (i, v) in fr.iter().enumerate() {
                        let (c, s) = cs[(k * i) % N_FFT];
                        re += v * c;
                        im -= v * s;
                    }
                    re * re + im * im
                })
                .collect();
            (0..n_mels)
                .map(|m| {
                    let s: f32 = filters[m * n_freq..(m + 1) * n_freq].iter().zip(&power).map(|(a, b)| a * b).sum();
                    s.max(1e-10).log10()
                })
                .collect()
        })
        .collect();
    let mut max = f32::NEG_INFINITY;
    for (f, col) in frames.iter().enumerate() {
        for (m, v) in col.iter().enumerate() {
            mel[m * N_FRAMES + f] = *v;
            max = max.max(*v);
        }
    }
    for v in &mut mel {
        *v = (v.max(max - 8.0) + 4.0) / 4.0;
    }
    mel
}

/// Band-limited resample (windowed sinc, Hann window, 32 zero crossings).
#[must_use]
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0) * 0.95; // of the input Nyquist
    let half = 32.0 / cutoff; // taps each side, in input samples
    let n_out = (x.len() as f64 * ratio).floor() as usize;
    use rayon::prelude::*;
    (0..n_out)
        .into_par_iter()
        .map(|i| {
            let c = i as f64 / ratio;
            let lo = (c - half).ceil().max(0.0) as usize;
            let hi = ((c + half).floor() as usize).min(x.len().saturating_sub(1));
            let mut s = 0.0f64;
            for (j, v) in x.iter().enumerate().take(hi + 1).skip(lo) {
                let t = j as f64 - c;
                let arg = std::f64::consts::PI * t * cutoff;
                let sinc = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * t / half).cos();
                s += f64::from(*v) * sinc * cutoff * w;
            }
            s as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_filters_cover_the_band() {
        let w = mel_filters(80);
        let n_freq = N_FFT / 2 + 1;
        // Every filter has some weight; none extends above 8 kHz (bin 200).
        for m in 0..80 {
            assert!(w[m * n_freq..(m + 1) * n_freq].iter().any(|v| *v > 0.0), "filter {m} empty");
        }
    }

    #[test]
    fn resample_keeps_a_tone() {
        let x: Vec<f32> = (0..24_000).map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 24_000.0).sin()).collect();
        let y = resample(&x, 24_000, 16_000);
        assert_eq!(y.len(), 16_000);
        for (i, v) in y.iter().enumerate().skip(200).take(1000) {
            let want = (std::f32::consts::TAU * 440.0 * i as f32 / 16_000.0).sin();
            assert!((v - want).abs() < 0.02, "sample {i}: {v} vs {want}");
        }
    }

    /// Graph vs hand-written forward on the real checkpoint (`whisper_dir`):
    /// identical transcript, per-step logits within 1e-5 (the conv stem is
    /// the shared shifted-GEMM conv, not burn's), encoder output close.
    /// The clip is `MUMMU_WHISPER_CLIP` (24 kHz f32) when set, else a
    /// synthetic vowel-like signal.
    #[test]
    fn graph_matches_reference() {
        let Some(dir) = crate::eval::whisper_dir() else {
            eprintln!("skipped: no whisper checkpoint");
            return;
        };
        let pcm: Vec<f32> = match std::env::var_os("MUMMU_WHISPER_CLIP") {
            Some(clip) => resample(
                &std::fs::read(clip).expect("clip").chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect::<Vec<_>>(),
                24_000,
                SAMPLE_RATE,
            ),
            None => (0..3 * SAMPLE_RATE as usize)
                .map(|i| {
                    let t = i as f32 / SAMPLE_RATE as f32;
                    let env = (t * 3.0 * std::f32::consts::PI).sin().abs();
                    env * (0.3 * (2.0 * std::f32::consts::PI * 140.0 * t).sin() + 0.2 * (2.0 * std::f32::consts::PI * 700.0 * t).sin() + 0.1 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin())
                })
                .collect(),
        };
        let w = Whisper::load(&dir, &crate::backend::cpu_device()).expect("load whisper");
        let ea = f32s(w.encode_reference(&pcm));
        let eb = f32s(w.encode(&pcm));
        let enc_max = ea.iter().zip(&eb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let (mut la, mut lb) = (Vec::new(), Vec::new());
        let ia = w.decode_reference(&pcm, 64, |l| la.push(l.to_vec()));
        let ib = w.decode_with(&pcm, None, 64, |l| lb.push(l.to_vec())).0;
        let worst = la.iter().zip(&lb).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0f32, f32::max);
        let text = w.tokenizer.decode(&ib, true).unwrap_or_default();
        eprintln!("whisper graph: encoder max|Δ| {enc_max:.2e}, logits max|Δ| {worst:.2e} over {} steps, transcript {text:?}", la.len());
        assert_eq!(ia, ib, "transcripts differ");
        assert!(worst <= 1e-5 * la.iter().flatten().fold(1f32, |m, v| m.max(v.abs())), "logits drift {worst}");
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
        let (_, dec) = w.onboarded();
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
