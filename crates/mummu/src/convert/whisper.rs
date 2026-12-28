//! Whisper, whole, for its conversion: an encoder over the spectrogram and a
//! decoder that writes the transcript with cross-attention over it. Every
//! feed-forward part, the encoder's then the decoder's, is a layer of the
//! conversion (`0..enc` and `enc..enc + dec`), so paths run through both.
//!
//! Judged by word error rate on real speech ([`crate::eval::wer`]).

use std::path::Path;

use burn::tensor::{Bool, Device, Int, Tensor, TensorData, activation};

use super::teacher::{Ffn, Watch};
use crate::gguf::GgufFile;

fn weight<const D: usize>(f: &GgufFile, name: &str, device: &Device) -> Result<Tensor<D>, String> {
    let info = f.tensor(name).ok_or_else(|| format!("{name} is not in {}", f.path.display()))?;
    let mut dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).rev().collect();
    while dims.len() < D {
        dims.insert(0, 1);
    }
    let shape: [usize; D] = dims.try_into().map_err(|_| format!("{name} has more than {D} dimensions"))?;
    let values = f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

/// A layer norm's weight and bias.
#[derive(Clone)]
pub struct Ln(pub Tensor<1>, pub Tensor<1>);

#[derive(Clone)]
struct Attn {
    q: (Tensor<2>, Tensor<1>),
    k: Tensor<2>,
    v: (Tensor<2>, Tensor<1>),
    o: (Tensor<2>, Tensor<1>),
}

#[derive(Clone)]
struct Layer {
    attn_norm: Ln,
    attn: Attn,
    cross: Option<(Ln, Attn)>,
    ffn_norm: Ln,
    /// `up` and `down` with their biases; `Ffn::gate` is unused (no gate here).
    ffn: Ffn,
    up_b: Tensor<1>,
    down_b: Tensor<1>,
}

/// The decoding settings of the checkpoint's `config.json`.
pub type Config = crate::models::whisper::WhisperConfig;

pub struct Whisper {
    pub width: usize,
    pub inter: usize,
    heads: usize,
    conv: [(Tensor<3>, Tensor<1>); 2],
    enc_pos: Tensor<2>,
    enc: Vec<Layer>,
    enc_norm: Ln,
    embed: Tensor<2>,
    dec_pos: Tensor<2>,
    dec: Vec<Layer>,
    dec_norm: Ln,
    pub config: Config,
    pub tokenizer: tokenizers::Tokenizer,
    filters: Vec<f32>,
    pub device: Device,
}

fn lin(x: &Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    x.clone().matmul(w.clone().transpose().unsqueeze())
}

fn lin_b(x: &Tensor<3>, (w, b): &(Tensor<2>, Tensor<1>)) -> Tensor<3> {
    let n = b.dims()[0];
    lin(x, w) + b.clone().reshape([1, 1, n])
}

impl Whisper {
    /// # Errors
    /// The directory is not a Whisper checkpoint.
    pub fn open(dir: &Path, device: &Device) -> Result<Self, String> {
        let f = crate::onboard::hf::open(dir, false).map_err(|e| e.to_string())?;
        let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let n = |k: &str| match f.get(&format!("whisper.{k}")) {
            Some(crate::gguf::GgufValue::U64(v)) => Ok(*v as usize),
            Some(crate::gguf::GgufValue::U32(v)) => Ok(*v as usize),
            _ => Err(format!("whisper.{k} is not in the header")),
        };
        let w1 = |s: &str| weight::<1>(&f, s, device);
        let w2 = |s: &str| weight::<2>(&f, s, device);
        let ln = |s: &str| Ok::<_, String>(Ln(w1(&format!("{s}.weight"))?, w1(&format!("{s}.bias"))?));
        let wb = |s: &str| Ok::<_, String>((w2(&format!("{s}.weight"))?, w1(&format!("{s}.bias"))?));
        let attn = |p: &str| Ok::<_, String>(Attn { q: wb(&format!("{p}_q"))?, k: w2(&format!("{p}_k.weight"))?, v: wb(&format!("{p}_v"))?, o: wb(&format!("{p}_output"))? });
        let layer = |half: &str, l: usize, cross: bool| -> Result<Layer, String> {
            let p = format!("{half}.blk.{l}");
            let up = w2(&format!("{p}.ffn_up.weight"))?;
            Ok(Layer {
                attn_norm: ln(&format!("{p}.attn_norm"))?,
                attn: attn(&format!("{p}.attn"))?,
                cross: if cross { Some((ln(&format!("{p}.cross_attn_norm"))?, attn(&format!("{p}.cross_attn"))?)) } else { None },
                ffn_norm: ln(&format!("{p}.ffn_norm"))?,
                ffn: Ffn { gate: up.clone(), up, down: w2(&format!("{p}.ffn_down.weight"))? },
                up_b: w1(&format!("{p}.ffn_up.bias"))?,
                down_b: w1(&format!("{p}.ffn_down.bias"))?,
            })
        };
        let enc = (0..n("encoder.block_count")?).map(|l| layer("enc", l, false)).collect::<Result<Vec<_>, _>>()?;
        let dec = (0..n("decoder.block_count")?).map(|l| layer("dec", l, true)).collect::<Result<Vec<_>, _>>()?;
        let conv = |i: usize| Ok::<_, String>((weight::<3>(&f, &format!("enc.conv1d.{i}.weight"), device)?, w1(&format!("enc.conv1d.{i}.bias"))?));
        Ok(Self {
            width: n("embedding_length")?,
            inter: n("encoder.feed_forward_length")?,
            heads: n("encoder.attention.head_count")?,
            conv: [conv(0)?, conv(1)?],
            enc_pos: w2("enc.position_embd.weight")?,
            enc,
            enc_norm: ln("enc.output_norm")?,
            embed: w2("dec.token_embd.weight")?,
            dec_pos: w2("dec.position_embd.weight")?,
            dec,
            dec_norm: ln("dec.output_norm")?,
            filters: crate::audio::mel::mel_filters(config.num_mel_bins),
            config,
            tokenizer,
            device: device.clone(),
        })
    }

    /// Feed-forward layers in all: the encoder's, then the decoder's.
    pub fn layers(&self) -> usize {
        self.enc.len() + self.dec.len()
    }

    pub fn encoder_layers(&self) -> usize {
        self.enc.len()
    }

    pub fn ffn(&self, l: usize) -> &Ffn {
        if l < self.enc.len() { &self.enc[l].ffn } else { &self.dec[l - self.enc.len()].ffn }
    }

    fn norm(w: &Ln, x: Tensor<3>) -> Tensor<3> {
        let d = w.0.dims()[0];
        let mean = x.clone().mean_dim(2);
        let c = x - mean;
        let var = c.clone().powi_scalar(2).mean_dim(2);
        c * (var + 1e-5).sqrt().recip() * w.0.clone().reshape([1, 1, d]) + w.1.clone().reshape([1, 1, d])
    }

    fn attend(&self, w: &Attn, x: &Tensor<3>, mem: &Tensor<3>, causal: bool) -> Tensor<3> {
        let ([n, t, d], s) = (x.dims(), mem.dims()[1]);
        let (h, hd) = (self.heads, d / self.heads);
        let split = |y: Tensor<3>, len: usize| y.reshape([n, len, h, hd]).swap_dims(1, 2);
        let q = split(lin_b(x, &w.q), t) / (hd as f64).sqrt();
        let k = split(lin(mem, &w.k), s);
        let v = split(lin_b(mem, &w.v), s);
        let mut sc = q.matmul(k.swap_dims(2, 3));
        if causal {
            let m = Tensor::<2, Bool>::tril_mask([t, s], 0, &self.device).unsqueeze::<4>(); // true above the diagonal
            sc = sc.mask_fill(m, f32::NEG_INFINITY);
        }
        let y = activation::softmax(sc, 3).matmul(v).swap_dims(1, 2).reshape([n, t, d]);
        lin_b(&y, &w.o)
    }

    /// The neurons of feed-forward layer `l` for its normed input.
    pub fn fire(&self, l: usize, x: &Tensor<3>) -> Tensor<3> {
        let w = if l < self.enc.len() { &self.enc[l] } else { &self.dec[l - self.enc.len()] };
        activation::gelu(lin_b(x, &(w.ffn.up.clone(), w.up_b.clone())))
    }

    fn block(&self, l: usize, x: Tensor<3>, mem: Option<&Tensor<3>>, watch: &mut impl Watch) -> Tensor<3> {
        let w = if l < self.enc.len() { &self.enc[l] } else { &self.dec[l - self.enc.len()] };
        let h = Self::norm(&w.attn_norm, x.clone());
        let x = x + self.attend(&w.attn, &h, &h, mem.is_some());
        let x = match (&w.cross, mem) {
            (Some((cn, ca)), Some(m)) => {
                let h = Self::norm(cn, x.clone());
                x.clone() + self.attend(ca, &h, m, false)
            }
            _ => x,
        };
        let h = Self::norm(&w.ffn_norm, x.clone());
        let f = watch.nudge(l, self.fire(l, &h));
        watch.fired(l, &h, &f);
        let d = w.down_b.dims()[0];
        let x = x + f.matmul(w.ffn.down.clone().transpose().unsqueeze()) + w.down_b.clone().reshape([1, 1, d]);
        watch.after(l, &x);
        x
    }

    /// Log-mel features `[1, mels, frames]` of 16 kHz mono `pcm` (≤ 30 s).
    pub fn mel(&self, pcm: &[f32]) -> Tensor<3> {
        let m = self.config.num_mel_bins;
        let v = crate::audio::mel::log_mel(pcm, &self.filters, m);
        let frames = v.len() / m;
        Tensor::from_data(TensorData::new(v, [1, m, frames]), &self.device)
    }

    /// Encoder states `[1, frames / 2, width]`.
    pub fn encode(&self, mel: Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let conv = |x: Tensor<3>, (w, b): &(Tensor<3>, Tensor<1>), stride: usize| {
            let o = burn::tensor::ops::ConvOptions::new([stride], [1], [1], 1);
            activation::gelu(burn::tensor::module::conv1d(x, w.clone(), Some(b.clone()), o))
        };
        let x = conv(conv(mel, &self.conv[0], 1), &self.conv[1], 2).swap_dims(1, 2);
        let t = x.dims()[1];
        let mut x = x + self.enc_pos.clone().slice([0..t, 0..self.width]).unsqueeze();
        for l in 0..self.enc.len() {
            x = self.block(l, x, None, watch);
        }
        Self::norm(&self.enc_norm, x)
    }

    /// Log-probabilities `[n, t, vocab]` of the next token after each of `ids` `[n, t]`.
    pub fn decode(&self, ids: &Tensor<2, Int>, mem: &Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let [n, t] = ids.dims();
        let mut x = self.embed.clone().select(0, ids.clone().reshape([n * t])).reshape([n, t, self.width])
            + self.dec_pos.clone().slice([0..t, 0..self.width]).unsqueeze();
        for l in 0..self.dec.len() {
            x = self.block(self.enc.len() + l, x, Some(mem), watch);
        }
        let x = Self::norm(&self.dec_norm, x);
        activation::log_softmax(x.matmul(self.embed.clone().transpose().unsqueeze()), 2)
    }

    /// The start of every transcript: the start token and the forced ids.
    pub fn prompt(&self) -> Vec<i32> {
        let c = &self.config;
        let mut p = vec![c.decoder_start_token_id as i32];
        let mut f = c.forced_decoder_ids.clone().unwrap_or_default();
        f.sort_unstable();
        for (pos, id) in f {
            if pos == p.len() {
                p.push(id as i32);
            }
        }
        p
    }

    /// Text tokens of a transcript (leading space, no specials).
    pub fn text_ids(&self, text: &str) -> Vec<i32> {
        self.tokenizer.encode(format!(" {}", text.trim()), false).map(|e| e.get_ids().iter().map(|&i| i as i32).collect()).unwrap_or_default()
    }

    /// Greedy transcript of `pcm`, under Whisper's suppress lists; the
    /// decoder runs with feed-forward parts `ffn` (the whole model's when it
    /// leaves them as they are).
    pub fn transcribe(&self, pcm: &[f32], watch: &mut impl Watch) -> String {
        let c = &self.config;
        let mem = self.encode(self.mel(pcm), watch);
        let mut ids = self.prompt();
        let start = ids.len();
        while ids.len() < (start + 128).min(c.max_target_positions) {
            let t = Tensor::<2, Int>::from_data(TensorData::new(ids.clone(), [1, ids.len()]), &self.device);
            let lp = self.decode(&t, &mem, watch);
            let v = lp.dims()[2];
            let last: Vec<f32> = lp.slice([0..1, ids.len() - 1..ids.len(), 0..v]).into_data().convert::<f32>().into_vec().unwrap_or_default();
            let first = ids.len() == start;
            let mut best = (f32::NEG_INFINITY, c.eos_token_id);
            for (i, &x) in last.iter().enumerate() {
                let id = i as u32;
                if id > c.eos_token_id || c.suppress_tokens.contains(&id) || (first && c.begin_suppress_tokens.contains(&id)) {
                    continue;
                }
                if x > best.0 {
                    best = (x, id);
                }
            }
            if best.1 == c.eos_token_id {
                break;
            }
            ids.push(best.1 as i32);
        }
        let out: Vec<u32> = ids[start..].iter().map(|&i| i as u32).collect();
        self.tokenizer.decode(&out, true).map(|s| s.trim().to_string()).unwrap_or_default()
    }
}

/// One clip of the judge: 16 kHz samples and what was said.
pub struct Clip {
    pub pcm: Vec<f32>,
    pub text: String,
}

/// The clips of `transcripts.json` (`[{id, text}]`) with `<id>.f32` beside them in `pcm_dir`, each once.
///
/// # Errors
/// A file is missing or malformed.
pub fn clips(transcripts: &Path, pcm_dir: &Path) -> Result<Vec<Clip>, String> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(transcripts).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for r in v.as_array().ok_or("not a list")? {
        let id = r["id"].as_str().ok_or("no id")?;
        if !seen.insert(id.to_string()) {
            continue;
        }
        let b = std::fs::read(pcm_dir.join(format!("{id}.f32"))).map_err(|e| format!("{id}: {e}"))?;
        let pcm = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.push(Clip { pcm, text: r["text"].as_str().unwrap_or_default().to_string() });
    }
    Ok(out)
}

/// Word error rate over `clips` of the transcripts `hear` writes: edits over reference words, all clips together.
pub fn judge(clips: &[Clip], mut hear: impl FnMut(&[f32]) -> String) -> (f64, Vec<String>) {
    let (mut edits, mut words, mut said) = (0f64, 0usize, Vec::new());
    for c in clips {
        let h = hear(&c.pcm);
        let n = crate::eval::normalize_words(&c.text).len();
        edits += crate::eval::wer(&c.text, &h) * n as f64;
        words += n;
        said.push(h);
    }
    (edits / words.max(1) as f64, said)
}
