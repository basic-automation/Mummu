//! The whole model a conversion learns from: the dense feed-forward layers it
//! splits, run only here, as the teacher of [`super`]. Nothing outside the
//! conversion can reach it, and the loader still refuses the file it reads.
//!
//! Gemma 3 first (`gemma3` in a GGUF header): gelu-tanh gated feed-forward,
//! normed queries and keys, norms after attention and after the feed-forward
//! part, global attention every sixth layer and a sliding window elsewhere.

use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use crate::gguf::{GgufFile, GgufValue};

/// A weight by name, as f32 on `device`.
fn weight<const D: usize>(f: &GgufFile, name: &str, device: &Device) -> Result<Tensor<D>, String> {
    let info = f.tensor(name).ok_or_else(|| format!("{name} is not in {}", f.path.display()))?;
    // GGUF lists dimensions innermost first; a tensor here is outermost first.
    let mut dims: Vec<usize> = info.dims.iter().map(|&d| d as usize).rev().collect();
    while dims.len() < D {
        dims.insert(0, 1);
    }
    let shape: [usize; D] = dims.try_into().map_err(|_| format!("{name} has more than {D} dimensions"))?;
    let values = f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

fn number(f: &GgufFile, key: &str) -> Result<f64, String> {
    match f.get(key) {
        Some(GgufValue::U32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::I32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::U64(v)) => Ok(*v as f64),
        Some(GgufValue::F32(v)) => Ok(f64::from(*v)),
        Some(GgufValue::F64(v)) => Ok(*v),
        _ => Err(format!("{key} is not a number in {}", f.path.display())),
    }
}

/// One layer's feed-forward weights: `gate`, `up` `[inter, width]`, `down` `[width, inter]`.
#[derive(Clone)]
pub struct Ffn {
    pub gate: Tensor<2>,
    pub up: Tensor<2>,
    pub down: Tensor<2>,
}

struct Layer {
    attn_norm: Tensor<1>,
    q: Tensor<2>,
    k: Tensor<2>,
    v: Tensor<2>,
    o: Tensor<2>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    post_attn_norm: Tensor<1>,
    ffn_norm: Tensor<1>,
    post_ffn_norm: Tensor<1>,
    ffn: Ffn,
}

/// Gemma 3, whole, in f32.
pub struct Gemma {
    pub width: usize,
    pub inter: usize,
    heads: usize,
    kv: usize,
    head_dim: usize,
    eps: f64,
    theta: f64,
    window: usize,
    embed: Tensor<2>,
    out_norm: Tensor<1>,
    layers: Vec<Layer>,
    pub device: Device,
}

/// What a forward pass leaves at each layer, for the conversion to read.
pub trait Watch {
    /// The feed-forward part of layer `l` saw `x` (normed, `[n, t, width]`) and fired `fire` (`[n, t, inter]`).
    fn fired(&mut self, _l: usize, _x: &Tensor<3>, _fire: &Tensor<3>) {}
    /// The state after layer `l`.
    fn after(&mut self, _l: usize, _x: &Tensor<3>) {}
}

impl Watch for () {}

impl Gemma {
    /// # Errors
    /// The file is not Gemma 3, or a weight is missing.
    pub fn open(f: &GgufFile, device: &Device) -> Result<Self, String> {
        match f.get("general.architecture").and_then(GgufValue::as_str) {
            Some("gemma3") => {}
            other => return Err(format!("conversion knows gemma3, not {other:?}")),
        }
        let n = |k: &str| number(f, &format!("gemma3.{k}"));
        let count = n("block_count")? as usize;
        let mut layers = Vec::with_capacity(count);
        for l in 0..count {
            let w2 = |s: &str| weight::<2>(f, &format!("blk.{l}.{s}.weight"), device);
            let w1 = |s: &str| weight::<1>(f, &format!("blk.{l}.{s}.weight"), device);
            layers.push(Layer {
                attn_norm: w1("attn_norm")?,
                q: w2("attn_q")?,
                k: w2("attn_k")?,
                v: w2("attn_v")?,
                o: w2("attn_output")?,
                q_norm: w1("attn_q_norm")?,
                k_norm: w1("attn_k_norm")?,
                post_attn_norm: w1("post_attention_norm")?,
                ffn_norm: w1("ffn_norm")?,
                post_ffn_norm: w1("post_ffw_norm")?,
                ffn: Ffn { gate: w2("ffn_gate")?, up: w2("ffn_up")?, down: w2("ffn_down")? },
            });
        }
        let embed = weight::<2>(f, "token_embd.weight", device)?;
        let [_, width] = embed.dims();
        let inter = layers[0].ffn.gate.dims()[0];
        Ok(Self {
            width,
            inter,
            heads: n("attention.head_count")? as usize,
            kv: n("attention.head_count_kv")? as usize,
            head_dim: n("attention.key_length")? as usize,
            eps: n("attention.layer_norm_rms_epsilon")?,
            theta: n("rope.freq_base")?,
            window: n("attention.sliding_window")? as usize,
            embed,
            out_norm: weight::<1>(f, "output_norm.weight", device)?,
            layers,
            device: device.clone(),
        })
    }

    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    #[must_use]
    pub fn ffn(&self, l: usize) -> &Ffn {
        &self.layers[l].ffn
    }

    fn is_global(l: usize) -> bool {
        (l + 1) % 6 == 0
    }

    /// RMS norm over the last dimension, times `w`.
    pub fn norm<const D: usize>(&self, w: &Tensor<1>, x: Tensor<D>) -> Tensor<D> {
        let ms = x.clone().powi_scalar(2).mean_dim(D - 1);
        let mut shape = [1usize; D];
        shape[D - 1] = w.dims()[0];
        x * (ms + self.eps).sqrt().recip() * w.clone().reshape(shape)
    }

    /// Token ids `[n, t]` to the first state `[n, t, width]`.
    pub fn embed(&self, ids: &Tensor<2, Int>) -> Tensor<3> {
        let [n, t] = ids.dims();
        self.embed.clone().select(0, ids.clone().reshape([n * t])).reshape([n, t, self.width]) * (self.width as f64).sqrt()
    }

    fn rope(&self, l: usize, t: usize) -> (Tensor<4>, Tensor<4>) {
        let base = if Self::is_global(l) { self.theta } else { 10_000.0 };
        let half = self.head_dim / 2;
        let mut cos = Vec::with_capacity(t * self.head_dim);
        let mut sin = Vec::with_capacity(t * self.head_dim);
        for p in 0..t {
            for _ in 0..2 {
                for i in 0..half {
                    let a = p as f64 / base.powf((2 * i) as f64 / self.head_dim as f64);
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                }
            }
        }
        let shape = [1, 1, t, self.head_dim];
        (Tensor::from_data(TensorData::new(cos, shape), &self.device), Tensor::from_data(TensorData::new(sin, shape), &self.device))
    }

    fn mask(&self, l: usize, t: usize) -> Tensor<4, burn::tensor::Bool> {
        let mut m = Vec::with_capacity(t * t);
        for i in 0..t {
            for j in 0..t {
                let seen = j <= i && (Self::is_global(l) || i - j < self.window);
                m.push(!seen);
            }
        }
        Tensor::<4, burn::tensor::Bool>::from_data(TensorData::new(m, [1, 1, t, t]), &self.device)
    }

    /// Attention of layer `l` on its normed input `[n, t, width]`.
    pub fn attention(&self, l: usize, x: Tensor<3>) -> Tensor<3> {
        let w = &self.layers[l];
        let [n, t, _] = x.dims();
        let (hd, h, kv) = (self.head_dim, self.heads, self.kv);
        let part = |m: &Tensor<2>, heads: usize| x.clone().matmul(m.clone().transpose().unsqueeze()).reshape([n, t, heads, hd]).swap_dims(1, 2);
        let (cos, sin) = self.rope(l, t);
        let turn = |v: Tensor<4>| {
            let a = v.clone().slice([0..n, 0..v.dims()[1], 0..t, 0..hd / 2]);
            let c = v.clone().slice([0..n, 0..v.dims()[1], 0..t, hd / 2..hd]);
            v * cos.clone() + Tensor::cat(vec![c.neg(), a], 3) * sin.clone()
        };
        let q = turn(self.norm(&w.q_norm, part(&w.q, h)));
        let k = turn(self.norm(&w.k_norm, part(&w.k, kv)));
        let v = part(&w.v, kv);
        let rep = |y: Tensor<4>| y.unsqueeze_dim::<5>(2).repeat_dim(2, h / kv).reshape([n, h, t, hd]);
        let (k, v) = (rep(k), rep(v));
        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt();
        let p = activation::softmax(scores.mask_fill(self.mask(l, t), f32::NEG_INFINITY), 3);
        p.matmul(v).swap_dims(1, 2).reshape([n, t, h * hd]).matmul(w.o.clone().transpose().unsqueeze())
    }

    /// The neurons of layer `l`'s feed-forward part for its normed input.
    pub fn fire(ffn: &Ffn, x: Tensor<3>) -> Tensor<3> {
        let g = x.clone().matmul(ffn.gate.clone().transpose().unsqueeze());
        let u = x.matmul(ffn.up.clone().transpose().unsqueeze());
        crate::nn::Activation::GeluTanh.apply(g) * u
    }

    /// Layer `l` with its attention, around a feed-forward part `ffn` of the normed state.
    pub fn layer(&self, l: usize, x: Tensor<3>, ffn: impl FnOnce(Tensor<3>) -> Tensor<3>) -> Tensor<3> {
        let w = &self.layers[l];
        let x = x.clone() + self.norm(&w.post_attn_norm, self.attention(l, self.norm(&w.attn_norm, x)));
        x.clone() + self.norm(&w.post_ffn_norm, ffn(self.norm(&w.ffn_norm, x)))
    }

    /// The state after the last layer, `[n, t, width]`.
    pub fn body(&self, ids: &Tensor<2, Int>, watch: &mut impl Watch) -> Tensor<3> {
        let mut x = self.embed(ids);
        for l in 0..self.layers() {
            let ffn = &self.layers[l].ffn;
            x = self.layer(l, x, |h| {
                let f = Self::fire(ffn, h.clone());
                watch.fired(l, &h, &f);
                f.matmul(ffn.down.clone().transpose().unsqueeze())
            });
            watch.after(l, &x);
        }
        x
    }

    /// Log-probabilities of the next token from a state `[n, t, width]`.
    pub fn head(&self, x: Tensor<3>) -> Tensor<3> {
        let logits = self.norm(&self.out_norm, x).matmul(self.embed.clone().transpose().unsqueeze());
        activation::log_softmax(logits, 2)
    }
}
