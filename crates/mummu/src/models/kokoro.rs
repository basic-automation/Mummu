//! Kokoro-82M text-to-speech (StyleTTS2 + iSTFTNet), from scratch.
//!
//! Input: phoneme token ids (Kokoro's 178-symbol vocab, **without** the two
//! `0` pads — [`Kokoro::synth`] adds them), a 256-float voice style row
//! (`ref_s`; rows 0..128 drive the decoder, 128..256 the prosody predictor) and
//! a speed. Output: 24 kHz mono PCM plus the per-token frame durations
//! (one frame = 600 samples = 25 ms at 1×, pads included).
//!
//! The graph follows `hexgrad/kokoro` `KModel.forward_with_tokens` op for op:
//!
//! 1. **PL-BERT** (ALBERT: 128-dim embeddings → 768, one shared layer run 12×,
//!    `gelu_new`) → `bert_encoder` (768 → 512).
//! 2. **Duration encoder**: 3 × (BiLSTM → `AdaLayerNorm`), style concatenated
//!    on every step; a BiLSTM + linear head gives 50 sigmoid bins per token,
//!    summed and divided by speed, rounded half-to-even, clamped ≥ 1.
//! 3. The alignment is a hard repeat of each token's column: the shared
//!    expand op ([`crate::nn::expand`], the graph's `Block::Expand`).
//! 4. **F0 / energy**: shared BiLSTM → 3 `AdainResBlk1d` each (one upsamples
//!    ×2) → 1×1 conv.
//! 5. **Text encoder**: embedding → 3 × (conv5, `LayerNorm`, leaky 0.2) → BiLSTM.
//! 6. **Decoder**: `AdainResBlk1d` stack → iSTFTNet generator (two transposed
//!    conv upsamples ×10 ×6, three `AdaINResBlock1` per stage with Snake
//!    activations, harmonic-plus-noise source from F0, STFT 20/5 in and
//!    iSTFT 20/5 out).
//!
//! Weight-norm (`weight_g`/`weight_v`) is folded at load. The checkpoint is
//! the official `kokoro-v1_0.pth` (nested `{bert, bert_encoder, predictor,
//! text_encoder, decoder}` state dicts, `module.` prefixed), read with
//! burn-store's PyTorch reader — no conversion step.
//!
//! The sine source runs on the host (it needs F0 on the host anyway, and is
//! ~10 flops per output sample); everything else is device tensors, so the
//! same code runs on burn-flex and wgpu. Batch size is 1.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

use crate::flex::conv_i8::{LANE, Moments, Plan};
use crate::nn::conv_moe::{ConvMoe, ConvMoeCalib, ConvMoeSpec, FrameGate, Teal, dilate, router_features};
use crate::nn::lstm::{BiLstm, LstmCalib};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use burn::nn::{LayerNorm, Linear};
use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use crate::nn::{HeadShape, layer_norm_from, linear_from, norm_last};
use crate::onboard::layers as onboard;

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 24_000;
/// Floats per voice style row.
pub const STYLE_DIM: usize = 256;
/// Output samples per duration frame (2 × 10 × 6 × 5).
pub const SAMPLES_PER_FRAME: usize = 600;
/// Most token ids per call, pads included (ALBERT's position table).
pub const MAX_TOKENS: usize = 512;

const STYLE_HALF: usize = 128;
const N_FFT: usize = 20;
const HOP: usize = 5;
const UPSAMPLE: usize = 300; // 10 * 6 * 5: F0 frames (2 per duration frame) → samples
const HARMONICS: usize = 9;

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

// ---------------------------------------------------------------- weights

struct Weights {
    map: HashMap<String, (Vec<usize>, Vec<f32>)>,
    device: Device,
    /// Every layer's expert pool, as loaded: the shared pool knobs tune them.
    pools: Vec<std::sync::Arc<crate::nn::ExpertPool>>,
}

impl Weights {
    fn pooled<L>(&mut self, l: onboard::MoeLayer<L>) -> onboard::MoeLayer<L> {
        self.pools.push(std::sync::Arc::clone(l.pool()));
        l
    }
}

impl Weights {
    fn open(path: &Path, device: &Device) -> Res<Self> {
        let err = |e: String| KokoroError::Weights(format!("{}: {e}", path.display()));
        let reader =
            burn_store::pytorch::PytorchReader::new(path).map_err(|e| err(e.to_string()))?;
        let mut map = HashMap::new();
        for (key, t) in reader.into_tensors() {
            let data =
                burn_store::bridge::into_data(t).map_err(|e| err(format!("{key}: {e:?}")))?;
            let shape = data.shape.to_vec();
            let vals = data
                .convert::<f32>()
                .try_into_vec::<f32>()
                .map_err(|e| err(format!("{key}: {e:?}")))?;
            // `bert.module.embeddings...` → `bert.embeddings...`
            map.insert(key.replacen(".module.", ".", 1), (shape, vals));
        }
        Ok(Self {
            map,
            device: device.clone(),
            pools: Vec::new(),
        })
    }

    fn raw(&mut self, key: &str) -> Res<(Vec<usize>, Vec<f32>)> {
        self.map
            .remove(key)
            .ok_or_else(|| KokoroError::Weights(format!("missing tensor `{key}`")))
    }

    fn has(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    fn up<const D: usize>(&self, shape: [usize; D], v: Vec<f32>) -> Tensor<D> {
        Tensor::from_data(
            TensorData::new(v, shape),
            (&self.device, crate::backend::float_dtype(&self.device)),
        )
    }

    fn t1(&mut self, key: &str) -> Res<Tensor<1>> {
        let (s, v) = self.raw(key)?;
        let n = s.iter().product();
        Ok(self.up([n], v))
    }

    fn t3(&mut self, key: &str) -> Res<Tensor<3>> {
        let (s, v) = self.raw(key)?;
        let shape: [usize; 3] = s
            .clone()
            .try_into()
            .map_err(|_| KokoroError::Weights(format!("`{key}`: expected rank 3, got {s:?}")))?;
        Ok(self.up(shape, v))
    }

    /// A rank-2 `[out, in]` matrix, uploaded transposed as `[in, out]`.
    fn mat_t(&mut self, key: &str) -> Res<Tensor<2>> {
        let (s, v) = self.raw(key)?;
        if s.len() != 2 {
            return Err(KokoroError::Weights(format!(
                "`{key}`: expected rank 2, got {s:?}"
            )));
        }
        let (o, i) = (s[0], s[1]);
        let mut t = vec![0.0; v.len()];
        for r in 0..o {
            for c in 0..i {
                t[c * o + r] = v[r * i + c];
            }
        }
        Ok(self.up([i, o], t))
    }

    /// A conv weight: plain `.weight`, or weight-norm `.weight_g`/`.weight_v`
    /// folded as `g * v / ||v||` (norm over every dim but 0, PyTorch's default).
    fn conv_w(&mut self, prefix: &str) -> Res<Tensor<3>> {
        let plain = format!("{prefix}.weight");
        if self.has(&plain) {
            return self.t3(&plain);
        }
        let (gs, g) = self.raw(&format!("{prefix}.weight_g"))?;
        let (vs, mut v) = self.raw(&format!("{prefix}.weight_v"))?;
        let rows = vs[0];
        if gs.iter().product::<usize>() != rows || vs.len() != 3 {
            return Err(KokoroError::Weights(format!(
                "`{prefix}`: weight-norm shapes {gs:?} / {vs:?}"
            )));
        }
        crate::nn::conv::fold_weight_norm(&g, &mut v);
        Ok(self.up([vs[0], vs[1], vs[2]], v))
    }
}

// ---------------------------------------------------------------- layers

/// A projection `{p}.weight` (`[out, in]`, transposed at load) + optional
/// `{p}.bias`, run through the shared [`linear2`].
fn load_lin(w: &mut Weights, p: &str) -> Res<Lin> {
    let b = format!("{p}.bias");
    let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
    let l = onboard::linear(linear_from(w.mat_t(&format!("{p}.weight"))?, bias), onboard::EXPERTS);
    Ok(w.pooled(l))
}

/// Every Kokoro layer runs on the shared expert path ([`onboard`]).
type Lin = onboard::MoeLayer<Linear>;
type Lstm = onboard::MoeLayer<BiLstm>;

/// Kokoro's convs: the shared [`crate::nn::conv`] layers, loaded by prefix.
type Conv = onboard::MoeLayer<crate::nn::conv::Conv>;
type ConvT = onboard::MoeLayer<crate::nn::conv::ConvT>;

trait ConvLoad: Sized {
    fn load(w: &mut Weights, p: &str, stride: usize, pad: usize, dil: usize) -> Res<Self>;
    fn same(w: &mut Weights, p: &str, k: usize, dil: usize) -> Res<Self> {
        Self::load(w, p, 1, (k * dil - dil) / 2, dil)
    }
    fn fwd(&self, x: Tensor<3>) -> Tensor<3>;
}

impl ConvLoad for Conv {
    fn load(w: &mut Weights, p: &str, stride: usize, pad: usize, dil: usize) -> Res<Self> {
        let b = format!("{p}.bias");
        let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
        let wt = w.conv_w(p)?;
        let spec = crate::nn::conv::ConvSpec::new(wt.dims()[2])
            .with_stride(stride)
            .with_dilation(dil)
            .with_pad(crate::nn::conv::Pad::Explicit(pad, pad));
        let l = onboard::conv(crate::nn::conv::Conv::new(wt, bias, spec), onboard::EXPERTS);
        Ok(w.pooled(l))
    }

    fn fwd(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

trait ConvTLoad: Sized {
    fn load(w: &mut Weights, p: &str, stride: usize, pad: usize, pad_out: usize, groups: usize) -> Res<Self>;
    fn fwd(&self, x: Tensor<3>) -> Tensor<3>;
}

impl ConvTLoad for ConvT {
    fn load(w: &mut Weights, p: &str, stride: usize, pad: usize, pad_out: usize, groups: usize) -> Res<Self> {
        let b = format!("{p}.bias");
        let bias = if w.has(&b) { Some(w.t1(&b)?) } else { None };
        let l = onboard::conv_t(crate::nn::conv::ConvT::new(w.conv_w(p)?, bias, stride, pad, pad_out, groups), onboard::EXPERTS);
        Ok(w.pooled(l))
    }

    fn fwd(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

/// `{p}.{wname}` / `{p}.{bname}` as the shared [`LayerNorm`].
fn load_ln(w: &mut Weights, p: &str, wname: &str, bname: &str, eps: f64) -> Res<LayerNorm> {
    Ok(layer_norm_from(
        w.t1(&format!("{p}.{wname}"))?,
        Some(w.t1(&format!("{p}.{bname}"))?),
        eps,
    ))
}

/// Style-conditioned affine: `fc(s)` → `(gamma, beta)`, each `[C]` as `[1, C]`.
fn style_affine(fc: &Lin, s: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let h = fc.fwd2(s.clone()); // [1, 2C]
    let c = h.dims()[1] / 2;
    (h.clone().slice([0..1, 0..c]), h.slice([0..1, c..2 * c]))
}

/// `AdaIN1d`: instance norm over time (eps 1e-5; the checkpoint's affine is
/// identity), then `(1 + gamma) * x + beta`. `x`: `[1, C, T]`.
fn adain(fc: &Lin, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
    let (g, b) = style_affine(fc, s);
    let c = g.dims()[1];
    // Fold norm and affine into a per-channel scale and shift so the
    // full-length tensor is touched twice (stats, then one mul-add) instead of
    // four times.
    let (var, mean) = x.clone().var_mean_bias(2);
    let scale = g.add_scalar(1.0).reshape([1, c, 1]) / var.add_scalar(1e-5).sqrt();
    let shift = b.reshape([1, c, 1]) - mean * scale.clone();
    x * scale + shift
}

/// `AdaLayerNorm` over channels. `x`: `[T, C]`.
fn ada_layer_norm(fc: &Lin, x: Tensor<2>, s: &Tensor<2>) -> Tensor<2> {
    let (g, b) = style_affine(fc, s);
    norm_last(x, 1e-5) * g.add_scalar(1.0) + b
}

/// Snake: `x + sin(a x)^2 / a`, `a`: `[1, C, 1]`.
fn snake(x: Tensor<3>, a: &Tensor<3>) -> Tensor<3> {
    let s = (x.clone() * a.clone()).sin();
    x + s.clone() * s * a.clone().recip()
}

/// Nearest-neighbour ×2 along time. `[1, C, T]` → `[1, C, 2T]`.
fn nearest2(x: Tensor<3>) -> Tensor<3> {
    let [b, c, t] = x.dims();
    x.unsqueeze_dim::<4>(3)
        .expand([b, c, t, 2])
        .reshape([b, c, 2 * t])
}

/// `[T, C]` ↔ `[1, C, T]`.
fn to_nct(x: Tensor<2>) -> Tensor<3> {
    x.transpose().unsqueeze::<3>()
}
fn to_tc(x: Tensor<3>) -> Tensor<2> {
    let [_, c, t] = x.dims();
    x.reshape([c, t]).transpose()
}

/// Bidirectional single-layer LSTM ([`BiLstm`]) from `{p}.weight_ih_l0`, … .
fn load_lstm(w: &mut Weights, p: &str) -> Res<Lstm> {
    let f = w.mat_t(&format!("{p}.weight_ih_l0"))?;
    let r = w.mat_t(&format!("{p}.weight_ih_l0_reverse"))?;
    let hf = w.mat_t(&format!("{p}.weight_hh_l0"))?;
    let hr = w.mat_t(&format!("{p}.weight_hh_l0_reverse"))?;
    let b = Tensor::cat(
        vec![
            w.t1(&format!("{p}.bias_ih_l0"))? + w.t1(&format!("{p}.bias_hh_l0"))?,
            w.t1(&format!("{p}.bias_ih_l0_reverse"))? + w.t1(&format!("{p}.bias_hh_l0_reverse"))?,
        ],
        0,
    );
    let h = hf.dims()[0];
    let whh = Tensor::stack::<3>(vec![hf, hr], 0);
    let l = onboard::lstm(BiLstm::new(Tensor::cat(vec![f, r], 1), b, readback(whh)?, h));
    Ok(w.pooled(l))
}

/// StyleTTS2 `AdainResBlk1d`.
struct AdainResBlk {
    norm1: Lin,
    norm2: Lin,
    conv1: Conv,
    conv2: Conv,
    conv1x1: Option<Conv>,
    pool: Option<ConvT>,
}

impl AdainResBlk {
    fn load(w: &mut Weights, p: &str, upsample: bool) -> Res<Self> {
        let sc = format!("{p}.conv1x1");
        let conv1x1 = if w.has(&format!("{sc}.weight_v")) || w.has(&format!("{sc}.weight")) {
            Some(Conv::load(w, &sc, 1, 0, 1)?)
        } else {
            None
        };
        let pool = if upsample {
            let (s, _) = w
                .map
                .get(&format!("{p}.pool.weight_v"))
                .ok_or_else(|| KokoroError::Weights(format!("missing `{p}.pool`")))?;
            let groups = s[0];
            Some(ConvT::load(w, &format!("{p}.pool"), 2, 1, 1, groups)?)
        } else {
            None
        };
        Ok(Self {
            norm1: load_lin(w, &format!("{p}.norm1.fc"))?,
            norm2: load_lin(w, &format!("{p}.norm2.fc"))?,
            conv1: Conv::same(w, &format!("{p}.conv1"), 3, 1)?,
            conv2: Conv::same(w, &format!("{p}.conv2"), 3, 1)?,
            conv1x1,
            pool,
        })
    }

    fn fwd(&self, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
        let mut r = activation::leaky_relu(adain(&self.norm1, x.clone(), s), 0.2);
        if let Some(p) = &self.pool {
            r = p.fwd(r);
        }
        let r = self.conv1.fwd(r);
        let r = activation::leaky_relu(adain(&self.norm2, r, s), 0.2);
        let r = self.conv2.fwd(r);
        let mut sc = if self.pool.is_some() { nearest2(x) } else { x };
        if let Some(c) = &self.conv1x1 {
            sc = c.fwd(sc);
        }
        // torch.rsqrt(torch.tensor(2)) in f32
        (r + sc).mul_scalar(std::f32::consts::FRAC_1_SQRT_2)
    }
}

/// iSTFTNet `AdaINResBlock1` (Snake activations, dilations 1/3/5).
struct AdaInResBlock1 {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    adain1: Vec<Lin>,
    adain2: Vec<Lin>,
    alpha1: Vec<Tensor<3>>,
    alpha2: Vec<Tensor<3>>,
    /// Host copies of `alpha1`/`alpha2`, set with the int8 path.
    alpha_host: Option<[Vec<Vec<f32>>; 2]>,
    /// Channel-expert form of each `(convs1[j], convs2[j])` pair.
    moe: Vec<Option<ConvMoe>>,
    /// Input-magnitude distributions of `convs1[j]` / `convs2[j]`.
    teal: Vec<[Teal; 2]>,
    /// While calibrating the knobs: per pair, expert and magnitude statistics.
    rec: Option<Vec<(Mutex<ConvMoeCalib>, [Mutex<Teal>; 2])>>,
    /// Per pair: column norms of `convs2[j]` (calibration only).
    w2norm: Vec<Vec<f32>>,
}

/// Knob settings for one call of the vocoder's residual blocks at one
/// stage. See [`crate::nn::conv_moe`].
#[derive(Default)]
struct Ctx {
    /// Frame gate: per output chunk, run it?
    run: Option<Vec<bool>>,
    /// Per chunk: mean predicted energy (router feature).
    energy: Vec<f32>,
    /// Fraction of routed channel experts dropped per chunk.
    moe_drop: f32,
    /// Input-group sparsity target (TEAL).
    teal: f32,
}

/// Per-channel AdaIN scale and shift for moments `st` and style affine `(g, b)`.
fn adain_coeffs(st: &Moments, (g, b): (&[f32], &[f32])) -> (Vec<f32>, Vec<f32>) {
    let c = g.len();
    let var = st.var();
    let scale: Vec<f32> = (0..c).map(|ch| (1.0 + g[ch]) / ((var[ch] as f32) + 1e-5).sqrt()).collect();
    let shift = (0..c).map(|ch| b[ch] - st.mean[ch] as f32 * scale[ch]).collect();
    (scale, shift)
}

/// Fast `sin` for the host Snake: reduce to `[-π/2, π/2]` branch-free, then a
/// degree-9 odd polynomial (|error| < 4e-6). Plain arithmetic and selects, so
/// LLVM vectorises the loops that call it.
#[inline(always)]
fn fast_sin(x: f32) -> f32 {
    const INV_2PI: f32 = 0.159_154_94;
    const PI2_HI: f32 = 6.283_185_5;
    const PI2_LO: f32 = -1.748_455_5e-7;
    const MAGIC: f32 = 12_582_912.0; // 1.5 · 2^23: round to nearest
    let k = (x * INV_2PI + MAGIC) - MAGIC;
    let r = (x - k * PI2_HI) - k * PI2_LO; // [-π, π]
    let half = std::f32::consts::FRAC_PI_2;
    let r = if r > half {
        std::f32::consts::PI - r
    } else if r < -half {
        -std::f32::consts::PI - r
    } else {
        r
    };
    let r2 = r * r;
    r * (1.0
        + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))))
}

/// Upload a host `[c][t]` buffer as `[1, c, t]`.
fn upload_ct(x: &[f32], c: usize, t: usize, device: &Device) -> Tensor<3> {
    Tensor::<1>::from_data(
        TensorData::new(x.to_vec(), [c * t]),
        (device, crate::backend::float_dtype(device)),
    )
    .reshape([1, c, t])
}

/// `[c][t]` → time-major `[t][c]`.
fn to_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c * t];
    y.par_chunks_mut(c * 64).enumerate().for_each(|(b, out)| {
        for (i, row) in out.chunks_mut(c).enumerate() {
            let s = b * 64 + i;
            for (ch, v) in row.iter_mut().enumerate() {
                *v = x[ch * t + s];
            }
        }
    });
    y
}

/// Time-major `[t][c]` → `[c][t]`.
fn from_tm(x: &[f32], c: usize, t: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut y = vec![0.0f32; c * t];
    y.par_chunks_mut(t).enumerate().for_each(|(ch, row)| {
        for (s, v) in row.iter_mut().enumerate() {
            *v = x[s * c + ch];
        }
    });
    y
}

/// `snake(adain(x))` of a time-major `[t][c]` buffer (row stride `stride`)
/// with moments `st`, quantised straight into `q`'s input rows in one pass.
fn snake_quant(
    q: &crate::flex::conv_i8::QConv1d,
    x: &[f32],
    stride: usize,
    t: usize,
    st: &Moments,
    (g, b): (&[f32], &[f32]),
    alpha: &[f32],
    active: Option<&[bool]>,
) -> (Vec<i8>, Vec<f32>) {
    let c = q.ci();
    let (scale, shift) = adain_coeffs(st, (&g[..c], &b[..c]));
    let inv_a: Vec<f32> = alpha.iter().map(|a| 1.0 / a).collect();
    q.quantise_tm_active(t, active, |s, row| {
        let src = &x[s * stride..s * stride + c];
        for ch in 0..c {
            let y = src[ch] * scale[ch] + shift[ch];
            let sn = fast_sin(alpha[ch] * y);
            row[ch] = y + sn * sn * inv_a[ch];
        }
    })
}

impl AdaInResBlock1 {
    fn load(w: &mut Weights, p: &str, k: usize) -> Res<Self> {
        let mut b = Self {
            convs1: vec![],
            convs2: vec![],
            adain1: vec![],
            adain2: vec![],
            alpha1: vec![],
            alpha2: vec![],
            alpha_host: None,
            moe: vec![None, None, None],
            teal: vec![[Teal::default(), Teal::default()], [Teal::default(), Teal::default()], [Teal::default(), Teal::default()]],
            rec: None,
            w2norm: vec![],
        };
        for (j, d) in [1, 3, 5].into_iter().enumerate() {
            b.convs1
                .push(Conv::same(w, &format!("{p}.convs1.{j}"), k, d)?);
            b.convs2
                .push(Conv::same(w, &format!("{p}.convs2.{j}"), k, 1)?);
            b.adain1.push(load_lin(w, &format!("{p}.adain1.{j}.fc"))?);
            b.adain2.push(load_lin(w, &format!("{p}.adain2.{j}.fc"))?);
            b.alpha1.push(w.t3(&format!("{p}.alpha1.{j}"))?);
            b.alpha2.push(w.t3(&format!("{p}.alpha2.{j}"))?);
        }
        let host = |v: &[Tensor<3>]| v.iter().map(|a| readback(a.clone())).collect::<Res<Vec<_>>>();
        b.alpha_host = Some([host(&b.alpha1)?, host(&b.alpha2)?]);
        Ok(b)
    }

    /// On the int8 host path once its convs are quantised.
    fn host(&self) -> bool {
        self.convs1[0].int8().is_some()
    }

    fn convs_mut(&mut self) -> impl Iterator<Item = &mut Conv> {
        self.convs1.iter_mut().chain(&mut self.convs2)
    }

    /// Int8 path on a time-major `[t][c]` host buffer with moments `st`:
    /// adain + Snake fused with quantisation, convs on the int8 kernel, the
    /// residual and the next norm's moments in the conv epilogue. `ctx`'s
    /// knobs turn into the kernel's per-chunk [`Plan`]s.
    #[allow(clippy::too_many_lines)]
    fn fwd_tm(&self, x: &[f32], t: usize, st: &Moments, s: &Tensor<2>, ctx: &Ctx) -> Vec<f32> {
        let alpha = self.alpha_host.as_ref().expect("int8 block");
        let mut xh = x.to_vec();
        let mut st = st.clone();
        let affine = |fc: &Lin| {
            let h = readback(fc.fwd2(s.clone())).expect("style readback");
            let n = h.len() / 2;
            (h[..n].to_vec(), h[n..].to_vec())
        };
        // Frame gate: conv2 (the residual) runs the gated chunks, conv1 their
        // halo, each conv's input its own halo.
        let run2 = ctx.run.as_deref();
        let run1 = run2.map(|r| dilate(r, 1));
        let in1 = run1.as_deref().map(|r| dilate(r, 1));
        for j in 0..3 {
            let moe = self.moe[j].as_ref().filter(|_| ctx.moe_drop > 0.0);
            let (q1, q2) = match moe {
                Some(m) => (&m.q1, &m.q2),
                None => (
                    self.convs1[j].int8().expect("int8 conv"),
                    self.convs2[j].int8().expect("int8 conv"),
                ),
            };
            let c = q1.ci();
            assert!(q2.co_padded() == c, "channels not a multiple of 8");
            let (g, b) = affine(&self.adain1[j]);
            let (xq, xs) = snake_quant(q1, &xh, c, t, &st, (&g, &b), &alpha[0][j], in1.as_deref());
            let rec = self.rec.as_ref().map(|r| &r[j]);
            let mag1 = (ctx.teal > 0.0 || moe.is_some() || rec.is_some()).then(|| q1.group_magnitude(&xq, &xs, t));
            let teal_mask = |mag: &[f32], tl: &Teal, groups: usize| {
                (ctx.teal > 0.0).then(|| Teal::masks(mag, groups, tl.threshold(ctx.teal)))
            };
            let mask1 = mag1.as_deref().and_then(|m| teal_mask(m, &self.teal[j][0], q1.in_groups()));
            let feats: Option<Vec<Vec<f32>>> = mag1.as_deref().map(|m| {
                m.chunks(q1.in_groups())
                    .enumerate()
                    .map(|(b, gm)| router_features(gm, ctx.energy.get(b).copied().unwrap_or(0.0)))
                    .collect()
            });
            // Channel experts: per chunk the shared group + the top routed.
            let omask = moe.map(|m| {
                let r = m.spec.routed();
                let keep = r - ((r as f32 * ctx.moe_drop).round() as usize).min(r);
                m.spec.masks(&m.spec.route(feats.as_deref().expect("features"), keep))
            });
            let cop1 = q1.co_padded();
            let mut y = vec![0.0f32; t * cop1];
            let plan1 = Plan {
                run: run1.as_deref(),
                in_groups: mask1.as_deref(),
                in_fill: None,
                out_groups: omask.as_deref(),
                out_group: LANE,
                out_fill: moe.map(|m| m.spec.fill_y.as_slice()),
            };
            let st1 = self.convs1[j].run_int8(q1, &xq, &xs, t, &mut y, false, &plan1);
            let (mut g2, mut b2) = affine(&self.adain2[j]);
            let mut a2 = alpha[1][j].clone();
            if let Some(m) = moe {
                g2 = m.spec.gather(&g2);
                b2 = m.spec.gather(&b2);
                a2 = m.spec.gather(&a2);
            }
            let (xq2, xs2) = snake_quant(q2, &y, cop1, t, &st1, (&g2, &b2), &a2, run1.as_deref());
            let mag2 = (ctx.teal > 0.0 || rec.is_some()).then(|| q2.group_magnitude(&xq2, &xs2, t));
            if let Some((mc, tl)) = rec {
                // Expert statistics on the dense pass: per chunk, how far each
                // middle channel's activation strays from its mean, weighted
                // by what conv2 does with it.
                let (sc, sh) = adain_coeffs(&st1, (&g2, &b2));
                let snake1 = |v: f32, a: f32| {
                    let s = (a * v).sin();
                    v + s * s / a
                };
                let mut zbar = vec![0.0f64; c];
                for r in y.chunks(cop1) {
                    for ch in 0..c {
                        zbar[ch] += f64::from(snake1(r[ch] * sc[ch] + sh[ch], a2[ch]));
                    }
                }
                zbar.iter_mut().for_each(|z| *z /= t as f64);
                let mut m = mc.lock().expect("calib");
                if m.ysum.is_empty() {
                    m.ysum = vec![0.0; c];
                }
                for (bi, chunk) in y.chunks(cop1 * crate::flex::conv_i8::CHUNK).enumerate() {
                    let mut imp = vec![0.0f32; c];
                    let rows = chunk.len() / cop1;
                    for r in chunk.chunks(cop1) {
                        for ch in 0..c {
                            let z = snake1(r[ch] * sc[ch] + sh[ch], a2[ch]);
                            imp[ch] += (z - zbar[ch] as f32).abs();
                            m.ysum[ch] += f64::from(r[ch]);
                        }
                    }
                    imp.iter_mut().zip(&self.w2norm[j]).for_each(|(v, w)| *v = *v / rows as f32 * w);
                    m.imp.push(imp);
                    m.feats.push(feats.as_ref().expect("features")[bi].clone());
                }
                m.yn += t as f64;
                drop(m);
                tl[0].lock().expect("calib").record(mag1.as_deref().expect("mag"));
                tl[1].lock().expect("calib").record(mag2.as_deref().expect("mag"));
            }
            let tmask2 = mag2.as_deref().and_then(|m| teal_mask(m, &self.teal[j][1], q2.in_groups()));
            let mask2: Option<Vec<u64>> = match (&omask, &tmask2) {
                (Some(a), Some(b)) => Some(a.iter().zip(b).map(|(a, b)| a & b).collect()),
                (Some(a), None) => Some(a.clone()),
                (None, b) => b.clone(),
            };
            // A dropped expert channel is taken to hold its calibrated value
            // through this AdaIN + Snake.
            let fill2: Option<Vec<f32>> = moe.map(|m| {
                let (sc, sh) = adain_coeffs(&st1, (&g2, &b2));
                (0..c)
                    .map(|ch| {
                        let v = m.spec.fill_y[ch] * sc[ch] + sh[ch];
                        let s = (a2[ch] * v).sin();
                        v + s * s / a2[ch]
                    })
                    .collect()
            });
            let plan2 = Plan {
                run: run2,
                in_groups: mask2.as_deref(),
                in_fill: fill2.as_deref(),
                ..Plan::default()
            };
            st = self.convs2[j].run_int8(q2, &xq2, &xs2, t, &mut xh, true, &plan2);
        }
        xh
    }

    /// Int8 path for one block on a device tensor.
    fn fwd_host(&self, x: Tensor<3>, s: &Tensor<2>, ctx: &Ctx) -> Tensor<3> {
        let device = x.device();
        let [_, c, t] = x.dims();
        let xh = to_tm(&readback(x).expect("resblock readback"), c, t);
        let st = Moments::of_tm(&xh, c, c, t);
        upload_ct(&from_tm(&self.fwd_tm(&xh, t, &st, s, ctx), c, t), c, t, &device)
    }

    fn fwd(&self, mut x: Tensor<3>, s: &Tensor<2>, ctx: &Ctx) -> Tensor<3> {
        if self.host() {
            return self.fwd_host(x, s, ctx);
        }
        for j in 0..3 {
            let t = snake(adain(&self.adain1[j], x.clone(), s), &self.alpha1[j]);
            let t = self.convs1[j].fwd(t);
            let t = snake(adain(&self.adain2[j], t, s), &self.alpha2[j]);
            x = self.convs2[j].fwd(t) + x;
        }
        x
    }
}

// ---------------------------------------------------------------- blocks

struct Albert {
    word: Tensor<2>,
    pos: Tensor<2>,
    tok_type: Tensor<2>,
    emb_ln: LayerNorm,
    mapping: Lin,
    /// query/key/value + output `dense`, all biased.
    attn: [Lin; 4],
    attn_ln: LayerNorm,
    ffn: Lin,
    ffn_out: Lin,
    full_ln: LayerNorm,
    layers: usize,
    heads: usize,
}

impl Albert {
    fn load(w: &mut Weights, layers: usize, heads: usize) -> Res<Self> {
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let e2 = |w: &mut Weights, k: &str| -> Res<Tensor<2>> {
            let (s, v) = w.raw(k)?;
            Ok(w.up([s[0], s[1]], v))
        };
        Ok(Self {
            word: e2(w, "bert.embeddings.word_embeddings.weight")?,
            pos: e2(w, "bert.embeddings.position_embeddings.weight")?,
            tok_type: e2(w, "bert.embeddings.token_type_embeddings.weight")?,
            emb_ln: load_ln(w, "bert.embeddings.LayerNorm", "weight", "bias", 1e-12)?,
            mapping: load_lin(w, "bert.encoder.embedding_hidden_mapping_in")?,
            attn: [
                load_lin(w, &format!("{l}.attention.query"))?,
                load_lin(w, &format!("{l}.attention.key"))?,
                load_lin(w, &format!("{l}.attention.value"))?,
                load_lin(w, &format!("{l}.attention.dense"))?,
            ],
            attn_ln: load_ln(
                w,
                &format!("{l}.attention.LayerNorm"),
                "weight",
                "bias",
                1e-12,
            )?,
            ffn: load_lin(w, &format!("{l}.ffn"))?,
            ffn_out: load_lin(w, &format!("{l}.ffn_output"))?,
            full_ln: load_ln(
                w,
                &format!("{l}.full_layer_layer_norm"),
                "weight",
                "bias",
                1e-12,
            )?,
            layers,
            heads,
        })
    }

    /// Bidirectional self-attention, every projection an expert layer.
    fn attention(&self, x: Tensor<3>, shape: HeadShape) -> Tensor<3> {
        let [q, k, v, o] = &self.attn;
        let ctx = crate::nn::attend_bidirectional(q.fwd3(x.clone()), k.fwd3(x.clone()), v.fwd3(x), shape, None);
        o.fwd3(ctx)
    }

    fn fwd(&self, ids: &Tensor<1, Int>) -> Tensor<2> {
        let n = ids.dims()[0];
        let e = self.word.clone().select(0, ids.clone())
            + self.pos.clone().slice([0..n, 0..self.pos.dims()[1]])
            + self
                .tok_type
                .clone()
                .slice([0..1, 0..self.tok_type.dims()[1]]);
        let mut x = self.mapping.fwd2(self.emb_ln.forward(e)).unsqueeze::<3>(); // [1, n, hid]
        let hid = x.dims()[2];
        let shape = HeadShape {
            num_heads: self.heads,
            num_kv_heads: self.heads,
            head_dim: hid / self.heads,
        };
        for _ in 0..self.layers {
            let a = self
                .attn_ln
                .forward(self.attention(x.clone(), shape) + x);
            let f = self.ffn_out.fwd3(activation::gelu_approximate(self.ffn.fwd3(a.clone())));
            x = self.full_ln.forward(f + a);
        }
        x.reshape([n, hid])
    }
}

struct Predictor {
    dur_lstms: Vec<Lstm>,
    dur_norms: Vec<Lin>,
    lstm: Lstm,
    dur_proj: Lin,
    shared: Lstm,
    f0: Vec<AdainResBlk>,
    n: Vec<AdainResBlk>,
    f0_proj: Conv,
    n_proj: Conv,
}

impl Predictor {
    fn load(w: &mut Weights, n_layer: usize) -> Res<Self> {
        let mut dur_lstms = vec![];
        let mut dur_norms = vec![];
        for l in 0..n_layer {
            dur_lstms.push(load_lstm(
                w,
                &format!("predictor.text_encoder.lstms.{}", 2 * l),
            )?);
            dur_norms.push(load_lin(
                w,
                &format!("predictor.text_encoder.lstms.{}.fc", 2 * l + 1),
            )?);
        }
        let blocks = |w: &mut Weights, n: &str| -> Res<Vec<AdainResBlk>> {
            (0..3)
                .map(|i| AdainResBlk::load(w, &format!("predictor.{n}.{i}"), i == 1))
                .collect()
        };
        Ok(Self {
            dur_lstms,
            dur_norms,
            lstm: load_lstm(w, "predictor.lstm")?,
            dur_proj: load_lin(w, "predictor.duration_proj.linear_layer")?,
            shared: load_lstm(w, "predictor.shared")?,
            f0: blocks(w, "F0")?,
            n: blocks(w, "N")?,
            f0_proj: Conv::load(w, "predictor.F0_proj", 1, 0, 1)?,
            n_proj: Conv::load(w, "predictor.N_proj", 1, 0, 1)?,
        })
    }
}

struct TextEncoder {
    emb: Tensor<2>,
    convs: Vec<(Conv, LayerNorm)>,
    lstm: Lstm,
}

impl TextEncoder {
    fn load(w: &mut Weights, depth: usize, k: usize) -> Res<Self> {
        let (s, v) = w.raw("text_encoder.embedding.weight")?;
        let emb = w.up([s[0], s[1]], v);
        let convs = (0..depth)
            .map(|i| {
                Ok((
                    Conv::same(w, &format!("text_encoder.cnn.{i}.0"), k, 1)?,
                    load_ln(w, &format!("text_encoder.cnn.{i}.1"), "gamma", "beta", 1e-5)?,
                ))
            })
            .collect::<Res<_>>()?;
        Ok(Self {
            emb,
            convs,
            lstm: load_lstm(w, "text_encoder.lstm")?,
        })
    }

    /// `[T, 512]`.
    fn fwd(&self, ids: &Tensor<1, Int>) -> Tensor<2> {
        let mut x = to_nct(self.emb.clone().select(0, ids.clone()));
        for (c, ln) in &self.convs {
            x = to_nct(activation::leaky_relu(ln.forward(to_tc(c.fwd(x))), 0.2));
        }
        self.lstm.fwd(to_tc(x))
    }
}

struct Generator {
    ups: Vec<ConvT>,
    resblocks: Vec<AdaInResBlock1>,
    noise_convs: Vec<Conv>,
    noise_res: Vec<AdaInResBlock1>,
    conv_post: Conv,
    src_w: [f32; HARMONICS],
    src_b: f32,
    /// The source's STFT and the output's iSTFT (shared [`crate::nn::stft`]).
    stft: crate::nn::stft::Stft,
    /// Frame-gate thresholds per knob level (calibrated energy quantiles).
    gate_levels: Vec<f32>,
    /// Distillation: per stage, the noise branch's output then the resblock
    /// input, each `([c][t], c, t)`.
    capture: Option<Mutex<Vec<(Vec<f32>, usize, usize)>>>,
}

/// Frame-gate levels: the fraction of calibration frames below the threshold.
const GATE_QUANTILES: [f32; 5] = [0.02, 0.05, 0.1, 0.2, 0.3];
/// Magnitude-threshold levels: input-group sparsity target.
const TEAL_SPARSITY: [f32; 6] = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3];
/// LSTM unit-pruning levels: fraction of hidden units kept.
const LSTM_KEEP: [f32; 5] = [1.0, 0.95, 0.9, 0.8, 0.7];
/// LSTM low-rank levels: rank as a fraction of the input width (0: full).
const LSTM_RANK: [f32; 4] = [0.0, 0.75, 0.5, 0.25];

/// Knob levels (see [`crate::auto::Knob`]); atomics so the knobs can be
/// switched on a shared model.
#[derive(Default)]
struct KnobLevels {
    gate: AtomicUsize,
    branch: AtomicUsize,
    teal: AtomicUsize,
    lstm_keep: AtomicUsize,
    lstm_rank: AtomicUsize,
    dur_stream: AtomicUsize,
}

impl KnobLevels {
    fn get(a: &AtomicUsize) -> usize {
        a.load(Ordering::Relaxed)
    }
}

fn hann() -> [f32; N_FFT] {
    // torch.hann_window(20, periodic=True)
    std::array::from_fn(|n| {
        let x = (PI * n as f32 / N_FFT as f32).sin();
        x * x
    })
}

impl Generator {
    fn load(w: &mut Weights) -> Res<Self> {
        let g = "decoder.generator";
        let ups = vec![
            ConvT::load(w, &format!("{g}.ups.0"), 10, 5, 0, 1)?,
            ConvT::load(w, &format!("{g}.ups.1"), 6, 3, 0, 1)?,
        ];
        let mut resblocks = vec![];
        for i in 0..6 {
            resblocks.push(AdaInResBlock1::load(
                w,
                &format!("{g}.resblocks.{i}"),
                [3, 7, 11][i % 3],
            )?);
        }
        let noise_convs = vec![
            Conv::load(w, &format!("{g}.noise_convs.0"), 6, 3, 1)?,
            Conv::load(w, &format!("{g}.noise_convs.1"), 1, 0, 1)?,
        ];
        let noise_res = vec![
            AdaInResBlock1::load(w, &format!("{g}.noise_res.0"), 7)?,
            AdaInResBlock1::load(w, &format!("{g}.noise_res.1"), 11)?,
        ];
        let conv_post = Conv::same(w, &format!("{g}.conv_post"), 7, 1)?;
        let (_, sw) = w.raw(&format!("{g}.m_source.l_linear.weight"))?;
        let (_, sb) = w.raw(&format!("{g}.m_source.l_linear.bias"))?;
        Ok(Self {
            ups,
            resblocks,
            noise_convs,
            noise_res,
            conv_post,
            src_w: sw
                .try_into()
                .map_err(|_| KokoroError::Weights("m_source.l_linear: not 9 weights".into()))?,
            src_b: sb[0],
            stft: crate::nn::stft::Stft::new(N_FFT, HOP, &hann(), &w.device),
            gate_levels: Vec::new(),
            capture: None,
        })
    }

    /// Harmonic source on the host: `f0` (one value per F0 frame) → `f0.len() * 300`
    /// samples of `tanh(linear(sum of 9 harmonics))`, following `SineGen`.
    fn source(&self, f0: &[f32], rng: Option<&mut Rng>) -> Vec<f32> {
        let m = f0.len();
        let len = m * UPSAMPLE;
        // Noise drawn in torch's order: `rand(1, 9)` initial phases (the
        // fundamental's zeroed), then `randn_like` over `[len, 9]`.
        let ((), noise) = match rng {
            Some(r) => {
                for _ in 0..HARMONICS {
                    r.uniform();
                }
                (
                    (),
                    Some(
                        (0..len * HARMONICS)
                            .map(|_| r.normal())
                            .collect::<Vec<f32>>(),
                    ),
                )
            }
            None => ((), None),
        };
        let mut out = vec![self.src_b; len];
        let scale = (1.0f64 / UPSAMPLE as f64) as f32;
        let up = UPSAMPLE as f32;
        let mut phase = vec![0.0f32; m];
        for k in 0..HARMONICS {
            let mul = (k + 1) as f32;
            // torch's CPU cumsum accumulates f32 in f64.
            let mut acc = 0.0f64;
            for t in 0..m {
                // Upstream adds `ini[k]` to upsampled sample 0 only, which the
                // ×1/300 linear downsample (taps 149/150 for frame 0) drops:
                // the draws are consumed, the phases stay unshifted.
                acc += f64::from((f0[t] * mul / SAMPLE_RATE as f32).rem_euclid(1.0));
                phase[t] = acc as f32 * 2.0 * PI * up;
            }
            for (j, o) in out.iter_mut().enumerate() {
                let src = ((j as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (src as usize).min(m - 1);
                let i1 = (i0 + 1).min(m - 1);
                let l1 = src - i0 as f32;
                let p = (1.0 - l1) * phase[i0] + l1 * phase[i1];
                let voiced = f0[j / UPSAMPLE] > 10.0;
                let mut v = if voiced { p.sin() * 0.1 } else { 0.0 };
                if let Some(n) = &noise {
                    let amp = if voiced { 0.003 } else { 0.1 / 3.0 };
                    v += amp * n[j * HARMONICS + k];
                }
                *o += self.src_w[k] * v;
            }
        }
        out.iter_mut().for_each(|x| *x = x.tanh());
        out
    }

    /// Knob settings for a stage of `t` steps, from the per-frame energy.
    fn ctx(&self, kl: &KnobLevels, energy: &[f32], t: usize) -> Ctx {
        let gate = KnobLevels::get(&kl.gate);
        let run = (gate > 0)
            .then(|| self.gate_levels.get(gate - 1))
            .flatten()
            .and_then(|&threshold| FrameGate { threshold }.plan(energy, t));
        // The channel-expert drop is the vocoder pools' keep-fraction (the
        // shared `ffn-keep` pool knob): the int8 host path routes its
        // calibrated channel experts per chunk at the same fraction.
        let moe_drop = self.resblocks.first().map_or(0.0, |r| 1.0 - r.convs1[0].pool().keep_fraction());
        let teal = TEAL_SPARSITY[KnobLevels::get(&kl.teal).min(TEAL_SPARSITY.len() - 1)];
        let energy = if energy.is_empty() {
            Vec::new()
        } else {
            let per = t as f64 / energy.len() as f64;
            (0..t.div_ceil(crate::flex::conv_i8::CHUNK))
                .map(|b| {
                    let c = crate::flex::conv_i8::CHUNK;
                    let f0 = ((b * c) as f64 / per) as usize;
                    let f1 = ((((b + 1) * c).min(t) as f64 / per).ceil() as usize).clamp(f0 + 1, energy.len());
                    let f0 = f0.min(f1 - 1);
                    energy[f0..f1].iter().sum::<f32>() / (f1 - f0) as f32
                })
                .collect()
        };
        Ctx { run, energy, moe_drop, teal }
    }

    fn fwd(&self, mut x: Tensor<3>, s: &Tensor<2>, har_src: Vec<f32>, energy: &[f32], kl: &KnobLevels) -> Tensor<1> {
        let device = x.device();
        let bins = N_FFT / 2 + 1;
        // STFT (center=True, reflect pad n_fft/2) of the source → [1, 22, frames].
        let (mag, phase) = self.stft.forward(&har_src, &device);
        let har = Tensor::cat(vec![mag, phase], 1);

        // Branch drop: level 1 drops the kernel-11 resblock at the last
        // stage, level 2 at both.
        let branch = KnobLevels::get(&kl.branch);
        for i in 0..2 {
            x = activation::leaky_relu(x, 0.1);
            let nx = self.noise_convs[i].fwd(har.clone());
            let nctx = self.ctx(kl, energy, nx.dims()[2]);
            let xs = self.noise_res[i].fwd(nx, s, &nctx);
            x = self.ups[i].fwd(x);
            if i == 1 {
                // ReflectionPad1d((1, 0))
                let [b, c, _] = x.dims();
                x = Tensor::cat(vec![x.clone().slice([0..b, 0..c, 1..2]), x], 2);
            }
            if let Some(c) = &self.capture {
                let [_, ch, t] = xs.dims();
                c.lock().expect("capture").push((readback(xs.clone()).expect("capture readback"), ch, t));
            }
            x = x + xs;
            if let Some(c) = &self.capture {
                let [_, ch, t] = x.dims();
                c.lock().expect("capture").push((readback(x.clone()).expect("capture readback"), ch, t));
            }
            if self.resblocks[3 * i].host() {
                // Int8: one readback, the three blocks on the host, one upload.
                let [_, c, t] = x.dims();
                let xh = to_tm(&readback(x).expect("resblock readback"), c, t);
                // The three blocks read the same input: one moments pass.
                let st = Moments::of_tm(&xh, c, c, t);
                let ctx = self.ctx(kl, energy, t);
                let mut acc = vec![0.0f32; c * t];
                let n = if branch >= 2 - i { 2 } else { 3 };
                for j in 0..n {
                    let y = self.resblocks[3 * i + j].fwd_tm(&xh, t, &st, s, &ctx);
                    acc.iter_mut().zip(&y).for_each(|(a, y)| *a += y);
                }
                let inv = 1.0 / n as f32;
                acc.iter_mut().for_each(|a| *a *= inv);
                x = upload_ct(&from_tm(&acc, c, t), c, t, &device);
                continue;
            }
            let ctx = Ctx::default();
            let n = if branch >= 2 - i { 2 } else { 3 };
            let mut acc = self.resblocks[3 * i].fwd(x.clone(), s, &ctx);
            for j in 1..n {
                acc = acc + self.resblocks[3 * i + j].fwd(x.clone(), s, &ctx);
            }
            x = acc.div_scalar(n as f32);
        }
        x = activation::leaky_relu(x, 0.01);
        let x = self.conv_post.fwd(x);
        let fr = x.dims()[2];
        let mag = x.clone().slice([0..1, 0..bins, 0..fr]).exp();
        let ph = x.slice([0..1, bins..2 * bins, 0..fr]).sin();
        self.stft.inverse(mag, ph)
    }
}

struct Decoder {
    encode: AdainResBlk,
    decode: Vec<AdainResBlk>,
    f0_conv: Conv,
    n_conv: Conv,
    asr_res: Conv,
    generator: Generator,
}

impl Decoder {
    fn load(w: &mut Weights) -> Res<Self> {
        Ok(Self {
            encode: AdainResBlk::load(w, "decoder.encode", false)?,
            decode: (0..4)
                .map(|i| AdainResBlk::load(w, &format!("decoder.decode.{i}"), i == 3))
                .collect::<Res<_>>()?,
            f0_conv: Conv::load(w, "decoder.F0_conv", 2, 1, 1)?,
            n_conv: Conv::load(w, "decoder.N_conv", 2, 1, 1)?,
            asr_res: Conv::load(w, "decoder.asr_res.0", 1, 0, 1)?,
            generator: Generator::load(w)?,
        })
    }
}

// ---------------------------------------------------------------- model

/// Tiny deterministic RNG for the vocoder's excitation noise.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

/// One synthesis result.
pub struct Speech {
    /// 24 kHz mono samples (`durations.sum() * 600`).
    pub pcm: Vec<f32>,
    /// Frames per input token, pads included (`ids.len() + 2` entries).
    pub durations: Vec<u32>,
}

/// Context steps on each side of a [`Kokoro::synth_stream`] window.
pub const STREAM_MARGIN: usize = 32;

/// A sentence through everything before the vocoder ([`Kokoro::prepare`]):
/// hand it to [`Kokoro::vocode`]. Lets a caller overlap the next sentence's
/// front end with this one's vocoder.
pub struct Prepared(Front);

impl Prepared {
    /// Frames per input token, pads included.
    #[must_use]
    pub fn durations(&self) -> &[u32] {
        &self.0.durations
    }
}

struct Front {
    x: Tensor<3>,
    f0: Vec<f32>,
    /// Predicted energy (`N`), one per F0 frame.
    energy: Vec<f32>,
    durations: Vec<u32>,
    s_dec: Tensor<2>,
    frames: usize,
    t_dur: f64,
    t_pros: f64,
}

/// Where the time went in one [`Kokoro::synth_timed`] call (seconds).
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    /// ALBERT + duration encoder + duration head, to the duration readback.
    pub durations: f64,
    /// F0/energy, text encoder, decoder blocks, to the F0 readback.
    pub prosody: f64,
    /// Generator + iSTFT, to the PCM readback.
    pub vocoder: f64,
}

/// A loaded Kokoro-82M.
pub struct Kokoro {
    bert: Albert,
    bert_encoder: Lin,
    predictor: Predictor,
    text_encoder: TextEncoder,
    decoder: Decoder,
    device: Device,
    /// Pinned worker pool chosen by [`Self::load`]'s tune (CPU only).
    pool: crate::nn::stream::WorkPool,
    /// [`crate::auto::file_id`] of the weights.
    id: String,
    /// Lossy knob levels ([`crate::auto::Knob`]).
    knob: KnobLevels,
    /// While calibrating the knobs: every predicted energy value.
    energy_rec: Option<Mutex<Vec<f32>>>,
    /// The vocoder variant's convs ([`PRUNED_ASSET`]) once fetched, or,
    /// while the variant is installed, the original convs it replaced.
    pruned: Option<Vec<SwapConv>>,
    /// The fine-tuned pruned vocoder is installed (branch-drop level 3).
    variant: bool,
    /// Output stage ([`crate::audio::post`]) on: loudness and limiter, plus
    /// the cleanup chain with the variant.
    post: bool,
    /// Whether [`crate::auto::tune`] finished or is deferred to
    /// [`crate::init`]'s background tune (see [`Kokoro::poll_tune`]).
    tuned: crate::auto::Tuned,
    /// Every layer's expert pool (the shared pool knobs tune them).
    pools: Vec<std::sync::Arc<crate::nn::ExpertPool>>,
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

impl crate::auto::AutoModel for Kokoro {
    fn weights_id(&self) -> String {
        format!("kokoro-{}", self.id)
    }

    /// Five short assistant-style sentences and one two-word one (short
    /// utterances are where pauses weigh most) with one `af_heart` style row.
    fn run_sample(&self) -> Result<crate::auto::Output, String> {
        let style: Vec<f32> = include_bytes!("kokoro-sample-style.f32")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let mut clips = Vec::new();
        let mut texts: Vec<String> = SAMPLE_TEXT.iter().map(|t| (*t).to_string()).collect();
        for line in include_str!("kokoro-sample-ids.txt").lines() {
            let ids: Vec<u32> = line.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            clips.push(self.synth(&ids, &style, 1.0, None).map_err(|e| e.to_string())?.pcm);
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
            let ids: Vec<u32> = ids.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            clips.push(self.synth(&ids, &style, 1.0, None).map_err(|e| e.to_string())?.pcm);
            texts.push(text.to_string());
        }
        Ok(crate::auto::Output::Clips { clips, texts, rate: SAMPLE_RATE })
    }

    /// Stride-1 convs of the decoder blocks (one group each) and of each
    /// vocoder residual block (one group each: its host path needs all six).
    fn quant_sites(&mut self) -> Vec<(usize, &mut dyn crate::auto::QuantSite)> {
        let d = &mut self.decoder;
        let mut v: Vec<(usize, &mut dyn crate::auto::QuantSite)> = Vec::new();
        let mut g = 0;
        for b in std::iter::once(&mut d.encode).chain(&mut d.decode) {
            for c in [&mut b.conv1, &mut b.conv2].into_iter().chain(b.conv1x1.as_mut()) {
                v.push((g, c));
            }
            g += 1;
        }
        let gr = &mut d.generator;
        for r in gr.resblocks.iter_mut().chain(&mut gr.noise_res) {
            for c in r.convs_mut() {
                v.push((g, c));
            }
            g += 1;
        }
        v
    }

    fn set_pool(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.pool.set(pool);
    }

    /// Kokoro's own knobs, then the shared pool knobs over every layer's
    /// pool ([`crate::auto::joint_pool_knobs`]), judged by the speech judge
    /// like every other.
    fn knobs(&self) -> Vec<crate::auto::Knob> {
        self.level_knobs()
            .iter()
            .map(|k| crate::auto::Knob { name: k.name.into(), settings: k.count })
            .chain(self.pool_knobs().into_iter().map(|(k, _)| k))
            .collect()
    }

    fn set_knob(&mut self, knob: usize, setting: usize) {
        let mut setting = setting;
        if knob == BRANCH_KNOB {
            let on = setting == BRANCH_LEVELS.len() - 1;
            if self.set_vocoder_variant(on).is_err() {
                // Not available (offline): exact.
                setting = 0;
            }
        }
        let levels = self.level_knobs().len();
        if let Some(k) = self.level_knobs().get(knob) {
            k.set(setting);
        } else if let Some((_, f)) = self.pool_knobs().get(knob - levels) {
            f(setting);
        }
    }

    fn load_knob(&mut self, knob: usize, setting: usize) -> Result<(), String> {
        if knob == BRANCH_KNOB && setting == BRANCH_LEVELS.len() - 1 {
            self.fetch_pruned().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn describe_knob(&self, knob: usize, setting: usize) -> String {
        let levels = self.level_knobs();
        match levels.get(knob) {
            Some(k) => (k.desc)(setting),
            None => self.pool_knobs().get(knob - levels.len()).map_or_else(String::new, |(k, _)| format!("{} {setting}", k.name)),
        }
    }

    fn prepare_knobs(&mut self, cached: Option<&str>) -> Result<Option<String>, String> {
        let state = match cached.and_then(|c| serde_json::from_str::<KnobState>(c).ok()) {
            Some(s) => s,
            None => {
                self.begin_knob_calibration().map_err(|e| e.to_string())?;
                let r = self.run_sample();
                let s = self.end_knob_calibration();
                r?;
                s
            }
        };
        self.install_knobs(&state).map_err(|e| e.to_string())?;
        Ok(serde_json::to_string(&state).ok())
    }
}

/// `kokoro.vocoder.branch_drop` levels. The last is the fine-tuned variant:
/// the kernel-11 branch dropped with the rest fine-tuned to match
/// ([`PRUNED_ASSET`]), through the cleanup chain. An ordinary level: auto
/// judges it on the sample and races it like the others. It scores ~6 %
/// WER on plain sentences but is unintelligible on the hard eval items.
const BRANCH_LEVELS: [&str; 4] = [
    "all branches",
    "no kernel-11 branch at stage 2",
    "no kernel-11 branch",
    "no kernel-11 branch, fine-tuned (mummu-models kokoro-v1) + cleanup chain",
];

/// The streaming duration student (`examples/duration-distill.rs`): a
/// [`crate::nn::lookdelta::LookDelta`] for `predictor.lstm`, kept in
/// Mummu's model cache. `kokoro.duration.stream` is offered only when it is
/// there; auto judges and races it like every other level.
fn duration_student_path() -> std::path::PathBuf {
    crate::persist::models_dir().join("kokoro-v1").join("duration-stream.safetensors")
}

/// Index of `kokoro.vocoder.branch_drop` in [`Kokoro::level_knobs`].
const BRANCH_KNOB: usize = 1;

/// A knob whose level lives in an atomic the model reads at run time.
struct LevelKnob<'a> {
    name: &'static str,
    level: &'a AtomicUsize,
    count: usize,
    desc: Box<dyn Fn(usize) -> String + 'a>,
    on_set: Option<Box<dyn Fn(usize) + 'a>>,
    /// Lowest level stored (a setting pinned by the weights).
    floor: usize,
}

impl LevelKnob<'_> {
    fn set(&self, level: usize) {
        self.level.store(level.max(self.floor), Ordering::Relaxed);
        if let Some(f) = &self.on_set {
            f(level);
        }
    }
}

impl Kokoro {
    /// The shared pool knobs over every layer's pool.
    fn pool_knobs(&self) -> Vec<(crate::auto::Knob, Box<dyn Fn(usize)>)> {
        crate::auto::joint_pool_knobs(&self.pools, &self.device, &format!("kokoro-{}", self.id))
    }

    /// The lossy knobs, in tuning order.
    fn level_knobs(&self) -> Vec<LevelKnob<'_>> {
        let k = &self.knob;
        let g = &self.decoder.generator;
        let gate = g.gate_levels.clone();
        let lstms = [&self.predictor.shared, &self.text_encoder.lstm];
        let lstm_set = move |kl: &KnobLevels| {
            let keep = LSTM_KEEP[KnobLevels::get(&kl.lstm_keep).min(LSTM_KEEP.len() - 1)];
            let rank = LSTM_RANK[KnobLevels::get(&kl.lstm_rank).min(LSTM_RANK.len() - 1)];
            for l in lstms {
                let kept = (l.hidden() as f32 * keep).round() as usize;
                l.configure(kept, (rank > 0.0).then(|| (l.input_dim() as f32 * rank) as usize));
            }
        };
        vec![
            LevelKnob {
                name: "kokoro.vocoder.frame_gate",
                level: &k.gate,
                count: gate.len() + 1,
                desc: Box::new(move |l| match l {
                    0 => "off".into(),
                    l => format!("skip below energy {:.3} ({:.0} % of sample frames)", gate[l - 1], GATE_QUANTILES[l - 1] * 100.0),
                }),
                on_set: None,
                floor: 0,
            },
            LevelKnob {
                name: "kokoro.vocoder.branch_drop",
                level: &k.branch,
                count: BRANCH_LEVELS.len(),
                desc: Box::new(|l| BRANCH_LEVELS[l].into()),
                on_set: None,
                floor: 0,
            },
            LevelKnob {
                name: "kokoro.vocoder.magnitude_threshold",
                level: &k.teal,
                count: if g.resblocks.iter().any(|r| !r.teal[0][0].dist.is_empty()) { TEAL_SPARSITY.len() } else { 1 },
                desc: Box::new(|l| format!("input-group sparsity {:.0} %", TEAL_SPARSITY[l] * 100.0)),
                on_set: None,
                floor: 0,
            },
            LevelKnob {
                name: "kokoro.lstm.prune",
                level: &k.lstm_keep,
                count: if lstms.iter().all(|l| l.stats.is_some()) { LSTM_KEEP.len() } else { 1 },
                desc: Box::new(|l| format!("keep {:.0} % of hidden units", LSTM_KEEP[l] * 100.0)),
                on_set: Some(Box::new(move |_| lstm_set(k))),
                floor: 0,
            },
            LevelKnob {
                name: "kokoro.lstm.low_rank",
                level: &k.lstm_rank,
                count: if lstms.iter().all(|l| l.stats.is_some()) { LSTM_RANK.len() } else { 1 },
                desc: Box::new(|l| match LSTM_RANK[l] {
                    r if r == 0.0 => "full rank".into(),
                    r => format!("W_ih rank = {:.0} % of input width", r * 100.0),
                }),
                on_set: Some(Box::new(move |_| lstm_set(k))),
                floor: 0,
            },
            LevelKnob {
                name: "kokoro.duration.stream",
                level: &k.dur_stream,
                count: if duration_student_path().is_file() { 2 } else { 1 },
                desc: Box::new(|l| if l == 0 { "duration LSTM".into() } else { "streaming duration student (causal DeltaNet, bounded lookahead)".into() }),
                on_set: Some(Box::new(move |l| {
                    let t = (l > 0).then(|| crate::nn::bidelta::read_tensors(&duration_student_path()).ok()).flatten();
                    if crate::nn::lookdelta::install(&self.predictor.lstm, "predictor.lstm", t.as_ref(), &self.device).is_err() {
                        let _ = crate::nn::lookdelta::install(&self.predictor.lstm, "predictor.lstm", None, &self.device);
                    }
                })),
                floor: 0,
            },
        ]
    }

}

/// Everything the knobs need, gathered on the sample (cacheable).
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct KnobState {
    /// Frame-gate thresholds, one per level above 0.
    gate: Vec<f32>,
    /// Per vocoder residual block (`resblocks` then `noise_res`), per pair.
    moe: Vec<Vec<Option<ConvMoeSpec>>>,
    teal: Vec<Vec<[Teal; 2]>>,
    /// `predictor.shared`, `text_encoder.lstm`.
    lstm: Vec<Option<LstmCalib>>,
}

/// Host `[co, ci, k]` weights, bias and the int8 form's settings of a conv.
fn conv_host(c: &Conv) -> Res<(Vec<f32>, Option<Vec<f32>>, [usize; 3])> {
    let w = c.weight();
    let sh = w.dims();
    Ok((readback(w)?, c.bias().map(readback).transpose()?, sh))
}

fn qconv(c: &Conv, w: &[f32], b: Option<&[f32]>, amax: Option<&[f32]>) -> crate::flex::conv_i8::QConv1d {
    let ((ci, co), k) = (c.channels(), c.spec().kernel);
    let (dil, pad) = (c.spec().dilation, c.spec().pads().0);
    match amax {
        Some(a) if a.iter().any(|v| *v > 0.0) => {
            crate::flex::conv_i8::QConv1d::new_smoothed(w, b, co, ci, k, dil, pad, a, crate::nn::conv::SMOOTH_ALPHA)
        }
        _ => crate::flex::conv_i8::QConv1d::new(w, b, co, ci, k, dil, pad),
    }
}

impl AdaInResBlock1 {
    /// Pair `j` as channel experts under `spec`.
    fn build_moe(&self, j: usize, spec: ConvMoeSpec) -> Res<ConvMoe> {
        let (c1, c2) = (&self.convs1[j], &self.convs2[j]);
        let (w1, b1, [co1, ci1, k1]) = conv_host(c1)?;
        let w1 = spec.permute(&w1, co1, ci1, k1, true);
        let b1 = b1.map(|b| spec.gather(&b));
        let q1 = qconv(c1, &w1, b1.as_deref(), c1.amax());
        let (w2, b2, [co2, ci2, k2]) = conv_host(c2)?;
        let w2 = spec.permute(&w2, co2, ci2, k2, false);
        let a2 = c2.amax().map(|a| spec.gather(a));
        let q2 = qconv(c2, &w2, b2.as_deref(), a2.as_deref());
        Ok(ConvMoe { spec, q1, q2 })
    }
}

impl Kokoro {
    #[allow(dead_code)]
    fn vocoder_blocks(&self) -> impl Iterator<Item = &AdaInResBlock1> {
        let g = &self.decoder.generator;
        g.resblocks.iter().chain(&g.noise_res)
    }

    fn vocoder_blocks_mut(&mut self) -> impl Iterator<Item = &mut AdaInResBlock1> {
        let g = &mut self.decoder.generator;
        g.resblocks.iter_mut().chain(&mut g.noise_res)
    }

    /// Knobs off, recorders on.
    fn begin_knob_calibration(&mut self) -> Res<()> {
        self.set_vocoder_variant(false)?;
        for k in [&self.knob.gate, &self.knob.branch, &self.knob.teal, &self.knob.lstm_keep, &self.knob.lstm_rank] {
            k.store(0, Ordering::Relaxed);
        }
        for l in [&self.predictor.shared, &self.text_encoder.lstm] {
            l.configure(usize::MAX, None);
        }
        self.energy_rec = Some(Mutex::new(Vec::new()));
        for b in self.vocoder_blocks_mut() {
            b.moe = vec![None, None, None];
            b.w2norm = b
                .convs2
                .iter()
                .map(|c| {
                    let (w, _, [co, ci, k]) = conv_host(c)?;
                    Ok((0..ci)
                        .map(|ch| {
                            (0..co)
                                .map(|o| w[(o * ci + ch) * k..(o * ci + ch + 1) * k].iter().map(|v| v * v).sum::<f32>())
                                .sum::<f32>()
                                .sqrt()
                        })
                        .collect())
                })
                .collect::<Res<_>>()?;
            b.rec = b.host().then(|| {
                (0..3)
                    .map(|_| (Mutex::new(ConvMoeCalib::default()), [Mutex::new(Teal::default()), Mutex::new(Teal::default())]))
                    .collect()
            });
        }
        self.predictor.shared.begin_calibration();
        self.text_encoder.lstm.begin_calibration();
        Ok(())
    }

    fn end_knob_calibration(&mut self) -> KnobState {
        let mut e = self.energy_rec.take().map(|m| m.into_inner().expect("energy calib")).unwrap_or_default();
        e.retain(|v| v.is_finite());
        e.sort_by(f32::total_cmp);
        let gate = if e.is_empty() {
            Vec::new()
        } else {
            GATE_QUANTILES.iter().map(|q| e[((e.len() as f32 * q) as usize).min(e.len() - 1)]).collect()
        };
        let mut moe = Vec::new();
        let mut teal = Vec::new();
        for b in self.vocoder_blocks_mut() {
            b.w2norm = Vec::new();
            let Some(rec) = b.rec.take() else {
                moe.push(vec![None, None, None]);
                teal.push(vec![[Teal::default(), Teal::default()], [Teal::default(), Teal::default()], [Teal::default(), Teal::default()]]);
                continue;
            };
            let (mut ms, mut ts) = (Vec::new(), Vec::new());
            for (j, (mc, tl)) in rec.into_iter().enumerate() {
                let cal = mc.into_inner().expect("calib");
                ms.push(ConvMoeSpec::build(&cal, b.convs1[j].channels().1));
                let [mut t0, mut t1] = tl.map(|m| m.into_inner().expect("calib"));
                t0.finish();
                t1.finish();
                ts.push([t0, t1]);
            }
            moe.push(ms);
            teal.push(ts);
        }
        self.predictor.shared.end_calibration();
        self.text_encoder.lstm.end_calibration();
        let lstm = vec![self.predictor.shared.stats.clone(), self.text_encoder.lstm.stats.clone()];
        KnobState { gate, moe, teal, lstm }
    }

    fn install_knobs(&mut self, st: &KnobState) -> Res<()> {
        self.decoder.generator.gate_levels = st.gate.clone();
        for ((b, ms), ts) in self.vocoder_blocks_mut().zip(&st.moe).zip(&st.teal) {
            b.teal = ts.clone();
            let mut built = Vec::new();
            for (j, m) in ms.iter().enumerate() {
                built.push(match m {
                    Some(spec) if b.host() => Some(b.build_moe(j, spec.clone())?),
                    _ => None,
                });
            }
            b.moe = built;
        }
        for (l, c) in [&mut self.predictor.shared, &mut self.text_encoder.lstm].into_iter().zip(&st.lstm) {
            l.stats = c.clone();
        }
        Ok(())
    }
}

fn readback<const D: usize>(t: Tensor<D>) -> Res<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .try_into_vec::<f32>()
        .map_err(|e| KokoroError::Readback(format!("{e:?}")))
}

impl Kokoro {
    /// Load the official `kokoro-v1_0.pth` (Kokoro-82M v1.0 hyperparameters).
    ///
    /// # Errors
    ///
    /// When the file can't be read or a tensor is missing or mis-shaped.
    pub fn load(pth: &Path, device: &Device) -> Res<Self> {
        let mut w = Weights::open(pth, device)?;
        let m = Self {
            bert: Albert::load(&mut w, 12, 12)?,
            bert_encoder: load_lin(&mut w, "bert_encoder")?,
            predictor: Predictor::load(&mut w, 3)?,
            text_encoder: TextEncoder::load(&mut w, 3, 5)?,
            decoder: Decoder::load(&mut w)?,
            device: device.clone(),
            pool: crate::nn::stream::WorkPool::default(),
            id: String::new(),
            knob: KnobLevels::default(),
            energy_rec: None,
            pruned: None,
            variant: false,
            post: true,
            tuned: crate::auto::Tuned::Done,
            pools: Vec::new(),
        };
        // Unused by inference: ALBERT's pooler, InstanceNorm running stats.
        w.map.retain(|k, _| !k.starts_with("bert.pooler"));
        if !w.map.is_empty() {
            let mut left: Vec<_> = w.map.keys().cloned().collect();
            left.sort();
            return Err(KokoroError::Weights(format!(
                "{} unused tensors, e.g. {:?}",
                left.len(),
                &left[..left.len().min(5)]
            )));
        }
        let mut m = m;
        m.pools = std::mem::take(&mut w.pools);
        m.id = crate::auto::file_id(pth);
        let cpu = crate::backend::is_flex(device);
        m.tuned = crate::auto::tune(&mut m, cpu).map_err(KokoroError::Input)?;
        Ok(m)
    }

    /// When this model was loaded while [`crate::init`] was still tuning
    /// its weights (it runs on safe defaults meanwhile) and that tune has
    /// now finished, switch to the tuned settings (all from the cache, no
    /// sample runs) and return `true`. Cheap otherwise: call it between
    /// utterances.
    ///
    /// # Errors
    /// Applying the cached tune fails.
    pub fn poll_tune(&mut self) -> Res<bool> {
        use crate::auto::AutoModel;
        if self.tuned == crate::auto::Tuned::Done || !crate::auto::tune_ready(&self.weights_id()) {
            return Ok(false);
        }
        let cpu = crate::backend::is_flex(&self.device);
        self.tuned = crate::auto::tune(self, cpu).map_err(KokoroError::Input)?;
        Ok(self.tuned == crate::auto::Tuned::Done)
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

    /// The weights id [`crate::auto`] tunes `pth` under, without loading it.
    pub(crate) fn weights_id_of(pth: &Path) -> String {
        format!("kokoro-{}", crate::auto::file_id(pth))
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
        self.synth_timed(ids, style, speed, noise_seed)
            .map(|(s, _)| s)
    }

    /// PL-BERT → duration encoder: the duration LSTM's input `[n, 640]`
    /// (`n` = padded token count), from padded ids and the predictor style
    /// half `[1, 128]`.
    fn duration_input(&self, ids_t: &Tensor<1, Int>, s_pred: &Tensor<2>) -> Tensor<2> {
        let n = ids_t.dims()[0];
        let d_en = self.bert_encoder.fwd2(self.bert.fwd(ids_t)); // [n, 512]
        let s_rep = s_pred.clone().expand([n, STYLE_HALF]);
        let mut x = Tensor::cat(vec![d_en, s_rep.clone()], 1);
        let p = &self.predictor;
        for (lstm, norm) in p.dur_lstms.iter().zip(&p.dur_norms) {
            let h = ada_layer_norm(norm, lstm.fwd(x), s_pred);
            x = Tensor::cat(vec![h, s_rep.clone()], 1);
        }
        x
    }

    /// The duration head's teacher signals for distillation: the duration
    /// LSTM's input `[n, 640]` (host, row-major) and the head's continuous
    /// durations (`Σ σ(logits)`, speed 1; [`Self::synth`] rounds these), for
    /// `ids` (unpadded) and a full `style` row.
    ///
    /// # Errors
    /// Bad input or a readback failure.
    pub fn duration_teacher(&self, ids: &[u32], style: &[f32]) -> Res<(Vec<f32>, Vec<f32>)> {
        if style.len() != STYLE_DIM || ids.len() + 2 > MAX_TOKENS {
            return Err(KokoroError::Input(format!("{} ids / {} style floats", ids.len(), style.len())));
        }
        self.run(|| {
            let dev = &self.device;
            let mut padded = vec![0i32];
            for &i in ids {
                padded.push(i32::try_from(i).map_err(|_| KokoroError::Input(format!("token {i}")))?);
            }
            padded.push(0);
            let n = padded.len();
            let ids_t = Tensor::<1, Int>::from_data(TensorData::new(padded, [n]), (dev, crate::backend::int_dtype(dev)));
            let s_pred = Tensor::<2>::from_data(
                TensorData::new(style[STYLE_HALF..STYLE_DIM].to_vec(), [1, STYLE_HALF]),
                (dev, crate::backend::float_dtype(dev)),
            );
            let d = self.duration_input(&ids_t, &s_pred);
            let p = &self.predictor;
            let dur = activation::sigmoid(p.dur_proj.fwd2(p.lstm.fwd(d.clone()))).sum_dim(1);
            Ok((readback(d)?, readback(dur)?))
        })
    }

    /// The duration head after its LSTM ([`Self::lstms`]' `predictor.lstm`):
    /// a linear `[2H] → [50]`; durations are `Σ σ(x·W + b)`. What an
    /// end-to-end student of that LSTM trains through (frozen).
    #[must_use]
    pub fn duration_head(&self) -> &Linear {
        self.predictor.dur_proj.inner()
    }

    /// Everything before the vocoder: decoder features `[1, C, 2F]`, F0 on the
    /// host, durations, the decoder style, and the stage times.
    #[allow(clippy::too_many_lines)]
    fn front(&self, ids: &[u32], style: &[f32], speed: f32) -> Res<Front> {
        if style.len() != STYLE_DIM {
            return Err(KokoroError::Input(format!(
                "style has {} floats, want {STYLE_DIM}",
                style.len()
            )));
        }
        let n = ids.len() + 2;
        if n > MAX_TOKENS {
            return Err(KokoroError::Input(format!("{n} tokens > {MAX_TOKENS}")));
        }
        if !(speed.is_finite() && speed > 0.0) {
            return Err(KokoroError::Input(format!("speed {speed}")));
        }
        let dev = &self.device;
        let fdt = crate::backend::float_dtype(dev);
        let idt = crate::backend::int_dtype(dev);
        let mut padded: Vec<i32> = Vec::with_capacity(n);
        padded.push(0);
        for &i in ids {
            padded.push(i32::try_from(i).map_err(|_| KokoroError::Input(format!("token {i}")))?);
        }
        padded.push(0);
        let ids_t = Tensor::<1, Int>::from_data(TensorData::new(padded, [n]), (dev, idt));
        let st = |a: usize, b: usize| {
            Tensor::<2>::from_data(
                TensorData::new(style[a..b].to_vec(), [1, b - a]),
                (dev, fdt),
            )
        };
        let s_dec = st(0, STYLE_HALF);
        let s_pred = st(STYLE_HALF, STYLE_DIM);
        let t0 = std::time::Instant::now();

        // 1-2. PL-BERT → duration encoder → durations.
        let d = self.duration_input(&ids_t, &s_pred); // [n, 640]
        let p = &self.predictor;
        let logits = p.dur_proj.fwd2(p.lstm.fwd(d.clone())); // [n, 50]
        let dur = activation::sigmoid(logits).sum_dim(1).div_scalar(speed);
        let durations = crate::nn::expand::counts_from(&readback(dur)?, 1);
        let t1 = std::time::Instant::now();

        // 3. Hard alignment: the shared expand (repeat rows by counts).
        let idx = crate::nn::expand::index_tensor(&d, &durations);
        let frames = idx.dims()[0];

        // 4. F0 / energy.
        let en = d.select(0, idx.clone()); // [F, 640]
        let sh = to_nct(p.shared.fwd(en)); // [1, 512, F]
        let mut f0 = sh.clone();
        let mut nn = sh;
        for (bf, bn) in p.f0.iter().zip(&p.n) {
            f0 = bf.fwd(f0, &s_pred);
            nn = bn.fwd(nn, &s_pred);
        }
        let f0 = p.f0_proj.fwd(f0); // [1, 1, 2F]
        let nn = p.n_proj.fwd(nn);

        // 5. Text encoder, aligned.
        let asr = to_nct(self.text_encoder.fwd(&ids_t).select(0, idx)); // [1, 512, F]

        // 6. Decoder.
        let dc = &self.decoder;
        let f0d = dc.f0_conv.fwd(f0.clone());
        let nn_e = nn.clone();
        let nd = dc.n_conv.fwd(nn);
        let mut x = dc.encode.fwd(
            Tensor::cat(vec![asr.clone(), f0d.clone(), nd.clone()], 1),
            &s_dec,
        );
        let asr_res = dc.asr_res.fwd(asr);
        let mut res = true;
        for b in &dc.decode {
            if res {
                x = Tensor::cat(vec![x, asr_res.clone(), f0d.clone(), nd.clone()], 1);
            }
            x = b.fwd(x, &s_dec);
            if b.pool.is_some() {
                res = false;
            }
        }
        let f0_host = readback(f0)?;
        let energy = readback(nn_e)?;
        if let Some(r) = &self.energy_rec {
            r.lock().expect("energy calib").extend_from_slice(&energy);
        }
        let t2 = std::time::Instant::now();
        Ok(Front {
            x,
            f0: f0_host,
            energy,
            durations,
            s_dec,
            frames,
            t_dur: (t1 - t0).as_secs_f64(),
            t_pros: (t2 - t1).as_secs_f64(),
        })
    }
    /// [`Self::synth`] with a per-stage time split.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn synth_timed(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<(Speech, Timings)> {
        self.run(|| self.synth_timed_here(ids, style, speed, noise_seed))
    }

    /// Run `f` on the tuned pool (or here when there is none).
    fn run<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.run(f)
    }

    fn synth_timed_here(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Res<(Speech, Timings)> {
        let f = self.front(ids, style, speed)?;
        let t2 = std::time::Instant::now();
        let dc = &self.decoder;
        let mut rng = noise_seed.map(Rng::new);
        let har = dc.generator.source(&f.f0, rng.as_mut());
        let pcm = readback(dc.generator.fwd(f.x, &f.s_dec, har, &f.energy, &self.knob))?;
        debug_assert_eq!(pcm.len(), f.frames * SAMPLES_PER_FRAME);
        let pcm = self.post_process(pcm);
        let tm = Timings {
            durations: f.t_dur,
            prosody: f.t_pros,
            vocoder: t2.elapsed().as_secs_f64(),
        };
        Ok((Speech { pcm, durations: f.durations }, tm))
    }

    /// The front end alone: ALBERT, durations, prosody, decoder.
    ///
    /// # Errors
    ///
    /// See [`Self::synth`].
    pub fn prepare(&self, ids: &[u32], style: &[f32], speed: f32) -> Res<Prepared> {
        self.run(|| self.front(ids, style, speed).map(Prepared))
    }

    /// The vocoder on a [`Self::prepare`]d sentence; with [`Self::prepare`]
    /// equal to [`Self::synth`].
    ///
    /// # Errors
    ///
    /// A device readback fails.
    pub fn vocode(&self, p: Prepared, noise_seed: Option<u64>) -> Res<Speech> {
        self.run(|| self.vocode_here(p, noise_seed))
    }

    fn vocode_here(&self, p: Prepared, noise_seed: Option<u64>) -> Res<Speech> {
        let f = p.0;
        let g = &self.decoder.generator;
        let mut rng = noise_seed.map(Rng::new);
        let har = g.source(&f.f0, rng.as_mut());
        let pcm = self.post_process(readback(g.fwd(f.x, &f.s_dec, har, &f.energy, &self.knob))?);
        Ok(Speech { pcm, durations: f.durations })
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
        self.run(|| self.synth_stream_here(ids, style, speed, noise_seed, first, &mut sink))
    }

    fn synth_stream_here(
        &self,
        ids: &[u32],
        style: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
        first: usize,
        sink: &mut (dyn FnMut(&[f32]) + Send),
    ) -> Res<(Speech, Timings)> {
        let f = self.front(ids, style, speed)?;
        let t2 = std::time::Instant::now();
        let g = &self.decoder.generator;
        let mut rng = noise_seed.map(Rng::new);
        let har = g.source(&f.f0, rng.as_mut());
        let [_, c, steps] = f.x.dims();
        let mut pcm = Vec::with_capacity(steps * UPSAMPLE);
        let cfg = self.post_config();
        let mut post = (!cfg.is_empty()).then(|| crate::audio::post::Post::new(&cfg, SAMPLE_RATE));
        let mut ready = Vec::new();
        for w in crate::nn::stream::windows(steps, first, 512, STREAM_MARGIN) {
            let (lo, hi, a, b) = (w.ctx.start, w.ctx.end, w.keep.start, w.keep.end);
            let x = f.x.clone().slice([0..1, 0..c, lo..hi]);
            let src = har[lo * UPSAMPLE..hi * UPSAMPLE].to_vec();
            let y = readback(g.fwd(x, &f.s_dec, src, &f.energy[lo.min(f.energy.len())..hi.min(f.energy.len())], &self.knob))?;
            let chunk = &y[(a - lo) * UPSAMPLE..(b - lo) * UPSAMPLE];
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
        let tm = Timings {
            durations: f.t_dur,
            prosody: f.t_pros,
            vocoder: t2.elapsed().as_secs_f64(),
        };
        Ok((Speech { pcm, durations: f.durations }, tm))
    }

    /// The device this model lives on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

}

/// One vocoder `AdaINResBlock1`'s parameters, on the host (for the offline
/// distillation tool). Convs `[co, ci, k]` with weight norm folded; AdaIN
/// affines as the style-dependent `(gamma, beta)` for a given style.
#[doc(hidden)]
pub struct ResBlockParams {
    pub k: usize,
    pub dil: [usize; 3],
    /// Per layer `j`: (weight, bias, [co, ci, k]).
    pub convs1: Vec<(Vec<f32>, Vec<f32>, [usize; 3])>,
    pub convs2: Vec<(Vec<f32>, Vec<f32>, [usize; 3])>,
    /// Per layer: (gamma, beta) for the style.
    pub adain1: Vec<(Vec<f32>, Vec<f32>)>,
    pub adain2: Vec<(Vec<f32>, Vec<f32>)>,
    pub alpha1: Vec<Vec<f32>>,
    pub alpha2: Vec<Vec<f32>>,
}

#[doc(hidden)]
impl Kokoro {
    /// Distillation: for both vocoder stages, the noise branch's output and
    /// the resblock input (`[noise0, input0, noise1, input1]`) for one
    /// sentence (full model, as configured), and the decoder style row.
    ///
    /// # Errors
    /// See [`Self::synth`].
    pub fn distill_stage_inputs(&mut self, ids: &[u32], style: &[f32]) -> Res<(Vec<f32>, Vec<(Vec<f32>, usize, usize)>)> {
        self.decoder.generator.capture = Some(Mutex::new(Vec::new()));
        let r = self.synth(ids, style, 1.0, None);
        let cap = self.decoder.generator.capture.take().map(|m| m.into_inner().expect("capture")).unwrap_or_default();
        r?;
        Ok((style[..STYLE_HALF].to_vec(), cap))
    }

    /// Distillation: vocoder resblock `idx` (0..6, stage `idx / 3`, kernel
    /// 3/7/11 for `idx % 3`) with its AdaIN affines for `style`.
    ///
    /// # Errors
    /// A readback fails.
    pub fn distill_resblock(&self, idx: usize, style: &[f32]) -> Res<ResBlockParams> {
        let b = &self.decoder.generator.resblocks[idx];
        let s = Tensor::<2>::from_data(
            TensorData::new(style[..STYLE_HALF].to_vec(), [1, STYLE_HALF]),
            (&self.device, crate::backend::float_dtype(&self.device)),
        );
        let aff = |fc: &Lin| -> Res<(Vec<f32>, Vec<f32>)> {
            let h = readback(fc.fwd2(s.clone()))?;
            let n = h.len() / 2;
            Ok((h[..n].to_vec(), h[n..].to_vec()))
        };
        let convs = |v: &[Conv]| -> Res<Vec<(Vec<f32>, Vec<f32>, [usize; 3])>> {
            v.iter()
                .map(|c| {
                    let (w, b, sh) = conv_host(c)?;
                    Ok((w, b.unwrap_or_else(|| vec![0.0; sh[0]]), sh))
                })
                .collect()
        };
        Ok(ResBlockParams {
            k: b.convs1[0].spec().kernel,
            dil: [0, 1, 2].map(|j| b.convs1[j].spec().dilation),
            convs1: convs(&b.convs1)?,
            convs2: convs(&b.convs2)?,
            adain1: b.adain1.iter().map(aff).collect::<Res<_>>()?,
            adain2: b.adain2.iter().map(aff).collect::<Res<_>>()?,
            alpha1: b.alpha_host.as_ref().map_or_else(Vec::new, |a| a[0].clone()),
            alpha2: b.alpha_host.as_ref().map_or_else(Vec::new, |a| a[1].clone()),
        })
    }

    /// Distillation: the vocoder tail after stage 1's resblocks, as
    /// `(ups1 [ci, co, k] weight, bias, shape)` (stride 6, padding 3, then a
    /// left reflection pad of 1) and `(conv_post weight, bias, shape)`
    /// (padding 3).
    ///
    /// # Errors
    /// A readback fails.
    #[allow(clippy::type_complexity)]
    pub fn distill_tail(&self) -> Res<[(Vec<f32>, Vec<f32>, [usize; 3]); 2]> {
        let g = &self.decoder.generator;
        let u = &g.ups[1];
        let uw = u.weight();
        let ush = uw.dims();
        let ups = (readback(uw)?, u.bias().map(readback).transpose()?.unwrap_or_default(), ush);
        let (w, b, sh) = conv_host(&g.conv_post)?;
        Ok([ups, (w, b.unwrap_or_else(|| vec![0.0; sh[0]]), sh)])
    }
}

/// The fine-tuned pruned vocoder (branch-drop level 3): a GitHub release
/// asset of `basic-automation/mummu-models` (tag `kokoro-v1`; see that
/// repo's `kokoro/manifest.json`), cached under
/// [`crate::persist::models_dir`] and checked against [`PRUNED_SHA256`].
pub const PRUNED_ASSET: &str = "kokoro-vocoder-pruned-k11.safetensors";
const PRUNED_URL: &str =
    "https://github.com/basic-automation/mummu-models/releases/download/kokoro-v1/kokoro-vocoder-pruned-k11.safetensors";
/// sha256 of [`PRUNED_ASSET`].
pub const PRUNED_SHA256: &str = "7459a578c8783c27d16bc3a8967a760c30a38ce3f6f61ce7ff19896a271cb7e0";

/// One vocoder conv the variant replaces: `(resblock, convs2?, layer)` and
/// the weights that are not installed right now.
struct SwapConv {
    blk: usize,
    second: bool,
    layer: usize,
    w: Tensor<3>,
    b: Tensor<1>,
}

impl Kokoro {
    /// Fetch (once; cached and sha256-checked) and parse the variant's convs.
    fn fetch_pruned(&mut self) -> Res<()> {
        if self.pruned.is_some() {
            return Ok(());
        }
        let path = crate::persist::models_dir().join("kokoro-v1").join(PRUNED_ASSET);
        crate::hub::fetch_file_sha256(PRUNED_URL, &path, PRUNED_SHA256, |_| {})
            .map_err(|e| KokoroError::Weights(e.to_string()))?;
        self.pruned = Some(self.read_pruned(&path)?);
        Ok(())
    }

    /// Parse the variant's safetensors: `decoder.generator.resblocks.{i}.
    /// convs{1,2}.{j}.{weight,bias}`, shapes checked against the model.
    fn read_pruned(&self, path: &Path) -> Res<Vec<SwapConv>> {
        let bad = |m: &str| KokoroError::Weights(format!("{}: {m}", path.display()));
        let h = crate::safetensors::SafetensorsHeader::open(path).map_err(|e| bad(&e.to_string()))?;
        let bytes = std::fs::read(path).map_err(|e| bad(&e.to_string()))?;
        let data = |name: &str| -> Res<(Vec<f32>, Vec<usize>)> {
            let (_, e) = h.tensors.iter().find(|(n, _)| n == name).ok_or_else(|| bad(&format!("missing {name}")))?;
            if e.dtype != "F32" {
                return Err(bad(&format!("{name}: dtype {}", e.dtype)));
            }
            let (a, b) = (h.data_offset + e.offsets.0, h.data_offset + e.offsets.1);
            let raw = bytes.get(a as usize..b as usize).ok_or_else(|| bad("data"))?;
            Ok((
                raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                e.shape.iter().map(|d| *d as usize).collect(),
            ))
        };
        let dev = &self.device;
        let mut out = Vec::new();
        for (name, _) in &h.tensors {
            let Some(stem) = name.strip_suffix(".weight") else { continue };
            let parts: Vec<&str> = stem.split('.').collect();
            let [_, _, "resblocks", blk, which, layer] = parts[..] else {
                return Err(bad(&format!("unexpected tensor {name}")));
            };
            let (blk, layer): (usize, usize) = (blk.parse().map_err(|_| bad(name))?, layer.parse().map_err(|_| bad(name))?);
            let second = which == "convs2";
            let rb = self.decoder.generator.resblocks.get(blk).ok_or_else(|| bad("resblock"))?;
            let c = if second { rb.convs2.get(layer) } else { rb.convs1.get(layer) }.ok_or_else(|| bad("conv"))?;
            let sh = c.weight().dims();
            let (w, wsh) = data(name)?;
            let (b, bsh) = data(&format!("{stem}.bias"))?;
            if wsh != sh || bsh != [sh[0]] {
                return Err(bad(&format!("{name}: shape {wsh:?}, model {sh:?}")));
            }
            out.push(SwapConv {
                blk,
                second,
                layer,
                w: upload_ct(&w, sh[0], sh[1] * sh[2], dev).reshape(sh),
                b: Tensor::<1>::from_data(TensorData::new(b, [sh[0]]), (dev, crate::backend::float_dtype(dev))),
            });
        }
        if out.is_empty() {
            return Err(bad("no convs"));
        }
        Ok(out)
    }
}

impl Kokoro {
    /// Install (`true`) or remove the fine-tuned pruned vocoder: the
    /// kernel-11 branch dropped, the other branches fine-tuned to match the
    /// full vocoder (`examples/vocoder-distill.rs`, complex-spectrum loss),
    /// with the full cleanup chain ([`crate::audio::post::Config::clean`])
    /// on its output. This is level 3 of the `kokoro.vocoder.branch_drop`
    /// knob, which [`crate::auto`] picks only when it passes the speech
    /// judge on the tuning sample and is faster on this machine; call this
    /// to force it either way. The weights are fetched
    /// on first use ([`PRUNED_ASSET`]).
    ///
    /// # Errors
    /// The weights cannot be fetched, verified or parsed, or an int8 or
    /// expert rebuild fails.
    pub fn set_vocoder_variant(&mut self, on: bool) -> Res<()> {
        if on {
            self.fetch_pruned()?;
        }
        if on != self.variant {
            let g = &mut self.decoder.generator;
            let mut touched = Vec::new();
            for s in self.pruned.iter_mut().flatten() {
                let rb = &mut g.resblocks[s.blk];
                let c = if s.second { &mut rb.convs2[s.layer] } else { &mut rb.convs1[s.layer] };
                let had_int8 = c.int8().is_some();
                let (w, b) = (c.weight(), c.bias().ok_or_else(|| KokoroError::Weights("conv without bias".into()))?);
                c.set_weights(std::mem::replace(&mut s.w, w), Some(std::mem::replace(&mut s.b, b)));
                if had_int8 {
                    let amax = c.amax().map(<[f32]>::to_vec);
                    crate::auto::QuantSite::quantise(c, amax).map_err(KokoroError::Weights)?;
                }
                touched.push((s.blk, s.layer));
            }
            touched.sort_unstable();
            touched.dedup();
            for (blk, j) in touched {
                let rb = &mut g.resblocks[blk];
                if let Some(spec) = rb.moe.get(j).and_then(|m| m.as_ref()).map(|m| m.spec.clone()) {
                    rb.moe[j] = Some(rb.build_moe(j, spec)?);
                }
            }
            self.variant = on;
        }
        let top = BRANCH_LEVELS.len() - 1;
        // Off from the variant: back to all branches (a lower drop level
        // without the fine-tune is a different, judged setting).
        let level = match KnobLevels::get(&self.knob.branch) {
            _ if on => top,
            l if l >= top => 0,
            l => l,
        };
        self.knob.branch.store(level, Ordering::Relaxed);
        Ok(())
    }

    /// Is the fine-tuned pruned vocoder installed?
    #[must_use]
    pub const fn vocoder_variant(&self) -> bool {
        self.variant
    }

    /// Turn the output stage off (raw vocoder output, as the reference
    /// implementation produces it: what parity tests compare) or back on.
    pub const fn set_post_processing(&mut self, on: bool) {
        self.post = on;
    }

    /// The output stage in use: loudness and limiter on every output (the
    /// vocoder alone is about −30 dBFS), the whole chain with the variant.
    fn post_config(&self) -> crate::audio::post::Config {
        use crate::audio::post::Config;
        match (self.post, self.variant) {
            (false, _) => Config::default(),
            (true, false) => Config::level(),
            (true, true) => Config::clean(),
        }
    }

    fn post_process(&self, pcm: Vec<f32>) -> Vec<f32> {
        let cfg = self.post_config();
        if cfg.is_empty() { pcm } else { crate::audio::post::process(&cfg, &pcm, SAMPLE_RATE) }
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
    fn hann_matches_torch_periodic() {
        let w = hann();
        assert!((w[0]).abs() < 1e-7);
        assert!((w[10] - 1.0).abs() < 1e-6);
        assert!((w[5] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn style_row_clamps() {
        let v: Vec<f32> = (0..3 * STYLE_DIM).map(|i| (i / STYLE_DIM) as f32).collect();
        assert_eq!(Kokoro::style_row(&v, 1)[0], 0.0);
        assert_eq!(Kokoro::style_row(&v, 2)[0], 1.0);
        assert_eq!(Kokoro::style_row(&v, 99)[0], 2.0);
    }
}

impl Kokoro {
    /// Every LSTM by its checkpoint name: the duration encoder's, the
    /// duration head's, the shared F0/N one and the text encoder's. What
    /// layer-wise distillation ([`crate::nn::tap`]) taps and replaces.
    #[must_use]
    pub fn lstms(&self) -> Vec<(String, &BiLstm)> {
        let p = &self.predictor;
        let mut v: Vec<(String, &BiLstm)> =
            p.dur_lstms.iter().enumerate().map(|(l, x)| (format!("predictor.text_encoder.lstms.{}", 2 * l), &**x)).collect();
        v.push(("predictor.lstm".into(), &*p.lstm));
        v.push(("predictor.shared".into(), &*p.shared));
        v.push(("text_encoder.lstm".into(), &*self.text_encoder.lstm));
        v
    }
}
