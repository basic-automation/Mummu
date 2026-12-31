//! The whole model a conversion learns from: the dense feed-forward layers it
//! splits, run only here, as the teacher of [`super`]. Nothing outside the
//! conversion can reach it, and the loader still refuses the file it reads.
//!
//! The families, by `general.architecture`:
//! - `gemma3`: gelu-tanh gated feed-forward, normed queries and keys, norms
//!   after attention and after the feed-forward part, global attention every
//!   sixth layer and a sliding window elsewhere, the embedding scaled.
//! - `qwen2`: biased queries, keys and values, silu.
//! - `qwen3`: normed queries and keys, no biases, silu (also the embedders
//!   and rerankers built on it: [`super::rank`]).
//! - `lfm2`: short convolutions (`shortconv`) where a layer has no key heads,
//!   attention with normed queries and keys elsewhere, the last norm
//!   `token_embd_norm`.
//! - `qwen35`: gated `DeltaNet` layers and, every `full_attention_interval`th,
//!   attention with an output gate and rotation on part of each head.

use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData, activation};

use crate::gguf::{GgufFile, GgufValue};

/// Where weights are read: a file, with some tensors given in place of its
/// own (a converted file's feed-forward parts, rebuilt dense).
struct Src<'a> {
    f: &'a GgufFile,
    over: Option<&'a super::kokoro::Dict>,
}

/// A weight by name, as f32 on `device`.
/// `CONVERT_WEIGHTS=bf16`: large matrices (a million values or more) are
/// kept in bf16 on the device and turned back into f32 where they are used
/// ([`f32w`]), so a model twice the size fits (Qwen3-Reranker-4B on the
/// card). Exact for a bf16 checkpoint: its values are bf16 to begin with.
fn compact<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    let big = D == 2 && t.dims().iter().product::<usize>() >= 1 << 20;
    if big && std::env::var("CONVERT_WEIGHTS").is_ok_and(|v| v == "bf16") { t.cast(DType::BF16) } else { t }
}

/// A weight as f32 for the maths, whatever [`compact`] stored it as.
fn f32w(w: &Tensor<2>) -> Tensor<2> {
    if w.dtype() == DType::F32 { w.clone() } else { w.clone().cast(DType::F32) }
}

/// `x · wᵀ`. With `CONVERT_MATMUL=bf16` and a bf16 weight the product is
/// taken in bf16, so a traced backward keeps the stored weight, not an f32
/// copy of it (the 4B's trace ran out of card on those copies).
fn mmw(x: Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    if w.dtype() == DType::BF16 && std::env::var("CONVERT_MATMUL").is_ok_and(|v| v == "bf16") {
        x.cast(DType::BF16).matmul(w.clone().transpose().unsqueeze()).cast(DType::F32)
    } else {
        x.matmul(f32w(w).transpose().unsqueeze())
    }
}

fn weight<const D: usize>(src: &Src, name: &str, device: &Device) -> Result<Tensor<D>, String> {
    weight_f32(src, name, device).map(compact)
}

fn weight_f32<const D: usize>(src: &Src, name: &str, device: &Device) -> Result<Tensor<D>, String> {
    if let Some((dims, v)) = src.over.and_then(|o| o.get(name)) {
        let mut dims = dims.clone();
        while dims.len() < D {
            dims.insert(0, 1);
        }
        let shape: [usize; D] = dims.try_into().map_err(|_| format!("{name} has more than {D} dimensions"))?;
        return Ok(Tensor::from_data(TensorData::new(v.clone(), shape), device));
    }
    let f = src.f;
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

/// A number per layer: an array's entry, or the one number for all.
fn per_layer(f: &GgufFile, key: &str, l: usize) -> Result<f64, String> {
    match f.get(key) {
        Some(GgufValue::Array(a)) => match a.get(l) {
            Some(GgufValue::U32(v)) => Ok(f64::from(*v)),
            Some(GgufValue::I32(v)) => Ok(f64::from(*v)),
            _ => Err(format!("{key}[{l}] is not a number")),
        },
        _ => number(f, key),
    }
}

/// The gate of a gated feed-forward part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    GeluTanh,
    Silu,
    /// Exact gelu on an ungated part (`fire = gelu(up x + b)`, Whisper).
    Gelu,
    /// No nonlinearity between the pre-activation and what is traced (a
    /// conv channel's output, Kokoro).
    Linear,
    /// `tanh` of the pre-activation (an LSTM unit's cell candidate, Kokoro).
    Tanh,
    /// One of the above per layer (Kokoro's sites), every layer ungated.
    PerLayer(&'static [Act]),
}

impl Act {
    #[must_use]
    pub fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Self::GeluTanh => crate::nn::Activation::GeluTanh.apply(x),
            Self::Silu => activation::silu(x),
            Self::Gelu => activation::gelu(x),
            Self::Linear => x,
            Self::Tanh => activation::tanh(x),
            Self::PerLayer(_) => panic!("a per-layer activation applies layer by layer (Act::at)"),
        }
    }

    /// The activation of layer `l`.
    #[must_use]
    pub fn at(self, l: usize) -> Self {
        match self {
            Self::PerLayer(v) => v[l],
            a => a,
        }
    }

    /// Fires on one pre-activation (no gate beside it).
    #[must_use]
    pub const fn ungated(self) -> bool {
        matches!(self, Self::Gelu | Self::Linear | Self::Tanh | Self::PerLayer(_))
    }

    /// The name a GGUF header gives it (`{arch}.feed_forward.activation`... as llama.cpp's families do).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::GeluTanh => "gelu_pytorch_tanh",
            Self::Silu => "silu",
            Self::Gelu => "gelu",
            Self::Linear => "identity",
            Self::Tanh => "tanh",
            Self::PerLayer(_) => "per-layer",
        }
    }
}

/// One layer's feed-forward weights: `gate`, `up` `[inter, width]`, `down` `[width, inter]`.
#[derive(Clone)]
pub struct Ffn {
    pub gate: Tensor<2>,
    pub up: Tensor<2>,
    pub down: Tensor<2>,
}

struct Attn {
    q: Tensor<2>,
    k: Tensor<2>,
    v: Tensor<2>,
    o: Tensor<2>,
    bias: Option<[Tensor<1>; 3]>,
    norms: Option<[Tensor<1>; 2]>,
    kv: usize,
    /// Queries carry a gate per head after them (`qwen35`).
    gated: bool,
    theta: f64,
    /// Sees every earlier token (else a window).
    global: bool,
}

struct Delta {
    qkv: Tensor<2>,
    z: Tensor<2>,
    alpha: Tensor<2>,
    beta: Tensor<2>,
    /// `-exp(A_log)` per value head.
    a: Tensor<1>,
    dt: Tensor<1>,
    /// `[channels, kernel]`.
    conv: Tensor<2>,
    norm: Tensor<1>,
    out: Tensor<2>,
}

enum Mixer {
    Attn(Attn),
    /// `in_proj` `[3 width, width]`, the depthwise kernel `[width, kernel]`, `out_proj`.
    Conv { inp: Tensor<2>, conv: Tensor<2>, out: Tensor<2> },
    Delta(Delta),
}

struct Layer {
    attn_norm: Tensor<1>,
    mixer: Mixer,
    post_attn_norm: Option<Tensor<1>>,
    ffn_norm: Tensor<1>,
    post_ffn_norm: Option<Tensor<1>>,
    ffn: Ffn,
}

/// A whole dense model, in f32.
pub struct Teacher {
    pub width: usize,
    pub inter: usize,
    pub act: Act,
    /// The token every text starts with, if the family puts one there.
    pub bos: Option<i32>,
    pub arch: String,
    heads: usize,
    head_dim: usize,
    /// Dimensions of each head the rotation turns.
    rot: usize,
    eps: f64,
    window: Option<usize>,
    embed_scale: f64,
    embed: Tensor<2>,
    output: Option<Tensor<2>>,
    out_norm: Tensor<1>,
    layers: Vec<Layer>,
    /// `DeltaNet` key heads, value heads and state size.
    delta: (usize, usize, usize),
    pub device: Device,
}

/// What a forward pass leaves at each layer, for the conversion to read.
pub trait Watch {
    /// The feed-forward part of layer `l` saw `x` (normed, `[n, t, width]`) and fired `fire` (`[n, t, inter]`).
    fn fired(&mut self, _l: usize, _x: &Tensor<3>, _fire: &Tensor<3>) {}
    /// What the feed-forward part of layer `l` passes on in place of `fire`
    /// (a probe added for gradients); `fire` itself by default.
    fn nudge(&mut self, _l: usize, fire: Tensor<3>) -> Tensor<3> {
        fire
    }
    /// The state after layer `l`.
    fn after(&mut self, _l: usize, _x: &Tensor<3>) {}
    /// Cross-attention of layer `l` (`[n, heads, t, frames]`), in models that have one.
    fn crossed(&mut self, _l: usize, _p: &Tensor<4>) {}
}

impl Watch for () {}

fn lin(x: &Tensor<3>, w: &Tensor<2>) -> Tensor<3> {
    mmw(x.clone(), w)
}

impl Teacher {
    /// # Errors
    /// The family is not one of the module's, or a weight is missing.
    pub fn open(f: &GgufFile, device: &Device) -> Result<Self, String> {
        Self::open_over(f, None, device)
    }

    /// [`Self::open`] with the tensors of `over` in place of the file's own
    /// (a converted file and its feed-forward parts rebuilt dense).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_over(f: &GgufFile, over: Option<&super::kokoro::Dict>, device: &Device) -> Result<Self, String> {
        let src = Src { f, over };
        let has = |s: &str| f.tensor(s).is_some() || over.is_some_and(|o| o.contains_key(s));
        let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
        let n = |k: &str| number(f, &format!("{arch}.{k}"));
        let count = n("block_count")? as usize;
        let heads = n("attention.head_count")? as usize;
        let embed = weight::<2>(&src, "token_embd.weight", device)?;
        let [_, width] = embed.dims();
        let head_dim = n("attention.key_length").map_or(width / heads, |v| v as usize);
        let theta = n("rope.freq_base").unwrap_or(10_000.0);
        let (act, embed_scale, out_norm_name) = match arch.as_str() {
            "gemma2" | "gemma3" => (Act::GeluTanh, (width as f64).sqrt(), "output_norm.weight"),
            "qwen2" | "qwen3" | "qwen35" => (Act::Silu, 1.0, "output_norm.weight"),
            "lfm2" => (Act::Silu, 1.0, "token_embd_norm.weight"),
            other => return Err(format!("conversion knows gemma2, gemma3, qwen2, qwen3, lfm2 and qwen35, not {other:?}")),
        };
        let interval = n("full_attention_interval").unwrap_or(1.0) as usize;
        let mut layers = Vec::with_capacity(count);
        for l in 0..count {
            let w2 = |s: &str| weight::<2>(&src, &format!("blk.{l}.{s}.weight"), device);
            let w1 = |s: &str| weight::<1>(&src, &format!("blk.{l}.{s}.weight"), device);
            let b1 = |s: &str| weight::<1>(&src, &format!("blk.{l}.{s}.bias"), device);
            let p = |s: &str| has(&format!("blk.{l}.{s}.weight"));
            let mixer = if p("shortconv.in_proj") {
                Mixer::Conv { inp: w2("shortconv.in_proj")?, conv: w2("shortconv.conv")?, out: w2("shortconv.out_proj")? }
            } else if p("ssm_out") {
                Mixer::Delta(Delta {
                    qkv: w2("attn_qkv")?,
                    z: w2("attn_gate")?,
                    alpha: w2("ssm_alpha")?,
                    beta: w2("ssm_beta")?,
                    a: weight::<1>(&src, &format!("blk.{l}.ssm_a"), device)?,
                    dt: b1("ssm_dt")?,
                    conv: w2("ssm_conv1d")?,
                    norm: w1("ssm_norm")?,
                    out: w2("ssm_out")?,
                })
            } else {
                let global = match arch.as_str() {
                    "gemma3" => (l + 1) % 6 == 0,
                    "gemma2" => l % 2 == 1,
                    _ => true,
                };
                Mixer::Attn(Attn {
                    q: w2("attn_q")?,
                    k: w2("attn_k")?,
                    v: w2("attn_v")?,
                    o: w2("attn_output")?,
                    bias: if has(&format!("blk.{l}.attn_q.bias")) { Some([b1("attn_q")?, b1("attn_k")?, b1("attn_v")?]) } else { None },
                    norms: if p("attn_q_norm") { Some([w1("attn_q_norm")?, w1("attn_k_norm")?]) } else { None },
                    kv: per_layer(f, &format!("{arch}.attention.head_count_kv"), l)? as usize,
                    gated: arch == "qwen35",
                    theta: if global { theta } else { 10_000.0 },
                    global,
                })
            };
            if arch == "qwen35" && matches!(mixer, Mixer::Attn(_)) != ((l + 1) % interval == 0) {
                return Err(format!("blk.{l}: attention does not fall every {interval}th layer"));
            }
            // qwen35 names its feed-forward norm post_attention_norm.
            let (ffn_norm, post_attn_norm) = if p("ffn_norm") { (w1("ffn_norm")?, if p("post_attention_norm") { Some(w1("post_attention_norm")?) } else { None }) } else { (w1("post_attention_norm")?, None) };
            layers.push(Layer {
                attn_norm: w1("attn_norm")?,
                mixer,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm: if p("post_ffw_norm") { Some(w1("post_ffw_norm")?) } else { None },
                ffn: Ffn { gate: w2("ffn_gate")?, up: w2("ffn_up")?, down: w2("ffn_down")? },
            });
        }
        let inter = layers[0].ffn.gate.dims()[0];
        let add_bos = f.get("tokenizer.ggml.add_bos_token").and_then(GgufValue::as_bool).unwrap_or(!matches!(arch.as_str(), "qwen2" | "qwen3" | "qwen35"));
        let bos = f.get("tokenizer.ggml.bos_token_id").and_then(|v| match v {
            GgufValue::U32(x) => i32::try_from(*x).ok(),
            GgufValue::I32(x) => Some(*x),
            _ => None,
        });
        Ok(Self {
            width,
            inter,
            act,
            bos: bos.filter(|_| add_bos),
            heads,
            head_dim,
            rot: n("rope.dimension_count").map_or(head_dim, |v| v as usize),
            eps: n("attention.layer_norm_rms_epsilon")?,
            window: n("attention.sliding_window").ok().map(|v| v as usize),
            embed_scale,
            output: if has("output.weight") { Some(weight::<2>(&src, "output.weight", device)?) } else { None },
            embed,
            out_norm: weight::<1>(&src, out_norm_name, device)?,
            layers,
            delta: (n("ssm.group_count").unwrap_or(0.0) as usize, n("ssm.time_step_rank").unwrap_or(0.0) as usize, n("ssm.state_size").unwrap_or(0.0) as usize),
            arch,
            device: device.clone(),
        })
    }

    /// The same model on the autodiff device over the same buffers (no
    /// second copy of the weights): what the split model's gradients flow through.
    #[must_use]
    pub fn on_autodiff(&self) -> Self {
        fn a<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
            Tensor::from_inner(t.clone())
        }
        fn o<const D: usize>(t: Option<&Tensor<D>>) -> Option<Tensor<D>> {
            t.map(a)
        }
        let layers = self
            .layers
            .iter()
            .map(|w| Layer {
                attn_norm: a(&w.attn_norm),
                mixer: match &w.mixer {
                    Mixer::Attn(x) => Mixer::Attn(Attn {
                        q: a(&x.q),
                        k: a(&x.k),
                        v: a(&x.v),
                        o: a(&x.o),
                        bias: x.bias.as_ref().map(|b| b.each_ref().map(a)),
                        norms: x.norms.as_ref().map(|b| b.each_ref().map(a)),
                        kv: x.kv,
                        gated: x.gated,
                        theta: x.theta,
                        global: x.global,
                    }),
                    Mixer::Conv { inp, conv, out } => Mixer::Conv { inp: a(inp), conv: a(conv), out: a(out) },
                    Mixer::Delta(d) => Mixer::Delta(Delta { qkv: a(&d.qkv), z: a(&d.z), alpha: a(&d.alpha), beta: a(&d.beta), a: a(&d.a), dt: a(&d.dt), conv: a(&d.conv), norm: a(&d.norm), out: a(&d.out) }),
                },
                post_attn_norm: o(w.post_attn_norm.as_ref()),
                ffn_norm: a(&w.ffn_norm),
                post_ffn_norm: o(w.post_ffn_norm.as_ref()),
                ffn: Ffn { gate: a(&w.ffn.gate), up: a(&w.ffn.up), down: a(&w.ffn.down) },
            })
            .collect();
        Self {
            width: self.width,
            inter: self.inter,
            act: self.act,
            bos: self.bos,
            arch: self.arch.clone(),
            heads: self.heads,
            head_dim: self.head_dim,
            rot: self.rot,
            eps: self.eps,
            window: self.window,
            embed_scale: self.embed_scale,
            embed: a(&self.embed),
            output: o(self.output.as_ref()),
            out_norm: a(&self.out_norm),
            layers,
            delta: self.delta,
            device: self.device.clone().autodiff(),
        }
    }

    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    #[must_use]
    pub fn ffn(&self, l: usize) -> Ffn {
        let f = &self.layers[l].ffn;
        Ffn { gate: f32w(&f.gate), up: f32w(&f.up), down: f32w(&f.down) }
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
        let x = self.embed.clone().select(0, ids.clone().reshape([n * t])).reshape([n, t, self.width]);
        let x = if x.dtype() == DType::F32 { x } else { x.cast(DType::F32) };
        if self.embed_scale == 1.0 { x } else { x * self.embed_scale }
    }

    /// Cosines and sines of the rotation, `[1, 1, t, rot]`, turning pairs `(i, i + rot/2)`.
    fn rope(&self, theta: f64, t: usize) -> (Tensor<4>, Tensor<4>) {
        let half = self.rot / 2;
        let mut cos = Vec::with_capacity(t * self.rot);
        let mut sin = Vec::with_capacity(t * self.rot);
        for p in 0..t {
            for _ in 0..2 {
                for i in 0..half {
                    let a = p as f64 / theta.powf((2 * i) as f64 / self.rot as f64);
                    cos.push(a.cos() as f32);
                    sin.push(a.sin() as f32);
                }
            }
        }
        let shape = [1, 1, t, self.rot];
        (Tensor::from_data(TensorData::new(cos, shape), &self.device), Tensor::from_data(TensorData::new(sin, shape), &self.device))
    }

    fn mask(&self, global: bool, t: usize) -> Tensor<4, Bool> {
        let mut m = Vec::with_capacity(t * t);
        for i in 0..t {
            for j in 0..t {
                let seen = j <= i && (global || self.window.is_none_or(|w| i - j < w));
                m.push(!seen);
            }
        }
        Tensor::<4, Bool>::from_data(TensorData::new(m, [1, 1, t, t]), &self.device)
    }

    fn attention(&self, w: &Attn, x: Tensor<3>) -> Tensor<3> {
        let [n, t, _] = x.dims();
        let (hd, h, kv, rot) = (self.head_dim, self.heads, w.kv, self.rot);
        let part = |m: &Tensor<2>, b: Option<&Tensor<1>>, heads: usize, per: usize| {
            let y = lin(&x, m);
            let y = match b {
                Some(b) => y + b.clone().reshape([1, 1, heads * per]),
                None => y,
            };
            y.reshape([n, t, heads, per]).swap_dims(1, 2)
        };
        let bias = |i: usize| w.bias.as_ref().map(|b| &b[i]);
        let (q, gate) = if w.gated {
            let both = part(&w.q, None, h, 2 * hd);
            (both.clone().slice([0..n, 0..h, 0..t, 0..hd]), Some(both.slice([0..n, 0..h, 0..t, hd..2 * hd])))
        } else {
            (part(&w.q, bias(0), h, hd), None)
        };
        let k = part(&w.k, bias(1), kv, hd);
        let v = part(&w.v, bias(2), kv, hd);
        let (q, k) = match &w.norms {
            Some([qn, kn]) => (self.norm(qn, q), self.norm(kn, k)),
            None => (q, k),
        };
        let (cos, sin) = self.rope(w.theta, t);
        let turn = |v: Tensor<4>| {
            let hs = v.dims()[1];
            let r = v.clone().slice([0..n, 0..hs, 0..t, 0..rot]);
            let a = r.clone().slice([0..n, 0..hs, 0..t, 0..rot / 2]);
            let c = r.clone().slice([0..n, 0..hs, 0..t, rot / 2..rot]);
            let r = r * cos.clone() + Tensor::cat(vec![c.neg(), a], 3) * sin.clone();
            if rot == hd { r } else { Tensor::cat(vec![r, v.slice([0..n, 0..hs, 0..t, rot..hd])], 3) }
        };
        let (q, k) = (turn(q), turn(k));
        let rep = |y: Tensor<4>| y.unsqueeze_dim::<5>(2).repeat_dim(2, h / kv).reshape([n, h, t, hd]);
        let (k, v) = (rep(k), rep(v));
        let scores = q.matmul(k.swap_dims(2, 3)) / (hd as f64).sqrt();
        let p = activation::softmax(scores.mask_fill(self.mask(w.global, t), f32::NEG_INFINITY), 3);
        let y = p.matmul(v);
        let y = match gate {
            Some(g) => y * activation::sigmoid(g),
            None => y,
        };
        mmw(y.swap_dims(1, 2).reshape([n, t, h * hd]), &w.o)
    }

    /// A causal depthwise convolution of `x` `[n, t, c]` with `kernel` `[c, k]`.
    fn causal_conv(x: Tensor<3>, kernel: &Tensor<2>) -> Tensor<3> {
        let [n, t, c] = x.dims();
        let k = kernel.dims()[1];
        let padded = Tensor::cat(vec![Tensor::zeros([n, k - 1, c], &x.device()), x], 1);
        let mut y: Option<Tensor<3>> = None;
        for j in 0..k {
            let tap = kernel.clone().slice([0..c, j..j + 1]).reshape([1, 1, c]);
            let term = padded.clone().slice([0..n, j..j + t, 0..c]) * tap;
            y = Some(match y {
                Some(s) => s + term,
                None => term,
            });
        }
        y.expect("a kernel has taps")
    }

    fn short_conv(x: &Tensor<3>, inp: &Tensor<2>, conv: &Tensor<2>, out: &Tensor<2>) -> Tensor<3> {
        let [n, t, _] = x.dims();
        let bcx = lin(x, inp);
        let d = bcx.dims()[2] / 3;
        let b = bcx.clone().slice([0..n, 0..t, 0..d]);
        let c = bcx.clone().slice([0..n, 0..t, d..2 * d]);
        let xx = bcx.slice([0..n, 0..t, 2 * d..3 * d]);
        lin(&(c * Self::causal_conv(b * xx, conv)), out)
    }

    fn delta_net(&self, w: &Delta, x: &Tensor<3>) -> Tensor<3> {
        let [n, t, _] = x.dims();
        let (hk, hv, ds) = self.delta;
        let kd = hk * ds;
        let mixed = activation::silu(Self::causal_conv(lin(x, &w.qkv), &w.conv));
        let z = lin(x, &w.z);
        let beta = activation::sigmoid(lin(x, &w.beta)); // [n, t, hv]
        let g = activation::softplus(lin(x, &w.alpha) + w.dt.clone().reshape([1, 1, hv]), 1.0) * w.a.clone().reshape([1, 1, hv]);
        let eps = self.eps as f32;
        let l2 = |y: Tensor<4>| {
            let norm = y.clone().powi_scalar(2).sum_dim(3).sqrt().clamp_min(eps);
            y / norm
        };
        let tile = |y: Tensor<4>| if hv == hk { y } else { y.repeat_dim(2, hv / hk) };
        let q = tile(l2(mixed.clone().slice([0..n, 0..t, 0..kd]).reshape([n, t, hk, ds]))).swap_dims(1, 2);
        let k = tile(l2(mixed.clone().slice([0..n, 0..t, kd..2 * kd]).reshape([n, t, hk, ds]))).swap_dims(1, 2);
        let v = mixed.slice([0..n, 0..t, 2 * kd..2 * kd + hv * ds]).reshape([n, t, hv, ds]).swap_dims(1, 2);
        let o = recurrence(q * (1.0 / (ds as f64).sqrt()), k, v, g, beta, std::env::var("DELTA_CHUNK").map_or(8, |v| v.parse().unwrap())); // [n, hv, t, ds]; chunks of 8: at 32 the card's rounding in the series inverse put Qwen3.5 0.37 nats off llama.cpp (8: 0.077)
        let normed = self.norm(&w.norm, o.swap_dims(1, 2)); // [n, t, hv, ds]
        let gated = normed * activation::silu(z.reshape([n, t, hv, ds]));
        lin(&gated.reshape([n, t, hv * ds]), &w.out)
    }

    /// The neurons of a feed-forward part for its normed input.
    pub fn fire(&self, ffn: &Ffn, x: Tensor<3>) -> Tensor<3> {
        self.act.apply(lin(&x, &ffn.gate)) * lin(&x, &ffn.up)
    }

    /// Layer `l` with its mixer, around a feed-forward part `ffn` of the normed state.
    pub fn layer(&self, l: usize, x: Tensor<3>, ffn: impl FnOnce(Tensor<3>) -> Tensor<3>) -> Tensor<3> {
        let w = &self.layers[l];
        let h = self.norm(&w.attn_norm, x.clone());
        let m = match &w.mixer {
            Mixer::Attn(a) => self.attention(a, h),
            Mixer::Conv { inp, conv, out } => Self::short_conv(&h, inp, conv, out),
            Mixer::Delta(d) => self.delta_net(d, &h),
        };
        let m = match &w.post_attn_norm {
            Some(p) => self.norm(p, m),
            None => m,
        };
        let x = x + m;
        let y = ffn(self.norm(&w.ffn_norm, x.clone()));
        let y = match &w.post_ffn_norm {
            Some(p) => self.norm(p, y),
            None => y,
        };
        x + y
    }

    /// The state after the last layer, `[n, t, width]`.
    pub fn body(&self, ids: &Tensor<2, Int>, watch: &mut impl Watch) -> Tensor<3> {
        let mut x = self.embed(ids);
        for l in 0..self.layers() {
            x = self.one_layer(l, x, watch);
        }
        x
    }

    /// Layer `l` of [`Self::body`] alone.
    pub fn one_layer(&self, l: usize, x: Tensor<3>, watch: &mut impl Watch) -> Tensor<3> {
        let ffn = &self.layers[l].ffn;
        let x = self.layer(l, x, |h| {
            let f = watch.nudge(l, self.fire(ffn, h.clone()));
            watch.fired(l, &h, &f);
            mmw(f, &ffn.down)
        });
        watch.after(l, &x);
        x
    }

    /// The last norm of a state `[n, t, width]`: what an embedder pools.
    pub fn final_norm(&self, x: Tensor<3>) -> Tensor<3> {
        self.norm(&self.out_norm, x)
    }

    /// The head's rows, one a token (the token table when tied).
    #[must_use]
    pub fn head_weight(&self) -> Tensor<2> {
        f32w(self.output.as_ref().unwrap_or(&self.embed))
    }

    /// Logits of only the tokens `rows` from a state `[n, t, width]`:
    /// `[n, t, rows]` (a reranker reads two).
    pub fn head_rows(&self, x: Tensor<3>, rows: &[i64]) -> Tensor<3> {
        let out = self.output.as_ref().unwrap_or(&self.embed);
        let w = out.clone().select(0, Tensor::<1, Int>::from_data(TensorData::new(rows.to_vec(), [rows.len()]), &self.device));
        mmw(self.final_norm(x), &w)
    }

    /// Log-probabilities of the next token from a state `[n, t, width]`.
    pub fn head(&self, x: Tensor<3>) -> Tensor<3> {
        let out = self.output.as_ref().unwrap_or(&self.embed);
        let logits = mmw(self.norm(&self.out_norm, x), out);
        activation::log_softmax(logits, 2)
    }
}

/// The gated delta rule over `[n, h, t, d]` queries (already scaled), keys
/// and values, with per-token log-decays `g` and update gates `beta`
/// (`[n, t, h]`), in chunks of `c` tokens: within a chunk, the pseudo-values
/// solve a unit lower-triangular system whose inverse is the exact product
/// `(I - A)(I + A^2)(I + A^4)...` (`A` is nilpotent), so every step is a
/// plain tensor operation the autodiff backend differentiates.
fn recurrence(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, g: Tensor<3>, beta: Tensor<3>, c: usize) -> Tensor<4> {
    let [n, h, t, d] = q.dims();
    let dev = q.device();
    let g = g.swap_dims(1, 2).reshape([n, h, t, 1]);
    let beta = beta.swap_dims(1, 2).reshape([n, h, t, 1]);
    let mut state = Tensor::<4>::zeros([n, h, d, d], &dev);
    let mut outs = Vec::new();
    let mut start = 0;
    while start < t {
        let len = c.min(t - start);
        let r = start..start + len;
        let (qc, kc, vc) = (q.clone().slice([0..n, 0..h, r.clone(), 0..d]), k.clone().slice([0..n, 0..h, r.clone(), 0..d]), v.clone().slice([0..n, 0..h, r.clone(), 0..d]));
        let (gc, bc) = (g.clone().slice([0..n, 0..h, r.clone(), 0..1]), beta.clone().slice([0..n, 0..h, r, 0..1]));
        let l = gc.cumsum(2); // [n, h, c, 1]
        let p = l.clone().exp();
        let lower = Tensor::<2, Bool>::tril_mask([len, len], 0, &dev).unsqueeze::<4>(); // true above the diagonal
        let strict = Tensor::<2, Bool>::tril_mask([len, len], -1, &dev).unsqueeze::<4>(); // true on and above
        let diff = l.clone() - l.clone().swap_dims(2, 3); // L_i - L_j
        let decay = diff.clone().mask_fill(lower.clone(), f32::NEG_INFINITY).exp(); // causal, unit diagonal
        let kk = kc.clone().matmul(kc.clone().swap_dims(2, 3));
        let a = (kk * diff.mask_fill(strict.clone(), f32::NEG_INFINITY).exp() * bc.clone()).mask_fill(strict, 0.0);
        // (I + A)^-1 = (I - A)(I + A^2)(I + A^4)... while the power is not zero.
        let eye = Tensor::<2>::eye(len, &dev).unsqueeze::<4>();
        let mut inv = eye.clone() - a.clone();
        let mut pw = a.clone().matmul(a);
        let mut span = 2;
        while span < len {
            inv = inv.matmul(eye.clone() + pw.clone());
            pw = pw.clone().matmul(pw);
            span *= 2;
        }
        let u0 = bc.clone() * vc - (bc * p.clone() * kc.clone()).matmul(state.clone());
        let u = inv.matmul(u0); // [n, h, c, d]
        let qk = qc.clone().matmul(kc.clone().swap_dims(2, 3)) * decay;
        outs.push((p * qc).matmul(state.clone()) + qk.matmul(u.clone()));
        let last = l.clone().slice([0..n, 0..h, len - 1..len, 0..1]);
        let to_end = (last.clone() - l).exp();
        state = state * last.exp() + (kc * to_end).swap_dims(2, 3).matmul(u);
        start += len;
    }
    Tensor::cat(outs, 2)
}
