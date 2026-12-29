//! **Style-conditioned blocks**: norms whose scale and shift come from a
//! style vector ([`adain`], [`ada_layer_norm`]), and the residual conv stacks
//! built on them ([`Stacks`]). Any graph can hold them
//! ([`super::Block::AdaIn`], [`super::Block::AdaNorm`],
//! [`super::Block::Stacks`]).
//!
//! On the host, once its convs run in int8, a stack is one pass over host
//! buffers: norm and `Snake` fused with quantisation, the residual and the
//! next norm's moments in the conv's epilogue. That pass takes the lossy
//! shortcuts of [`crate::nn::conv_moe`] ([`Levels`]).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use burn::nn::Linear;
use burn::tensor::{Device, Tensor, TensorData};

use super::layers::MoeLayer;
use crate::flex::conv_i8::{LANE, Moments, Plan};
use crate::nn::conv::Conv;
use crate::nn::conv_moe::{ConvMoe, ConvMoeCalib, ConvMoeSpec, FrameGate, Teal, dilate, router_features};
use crate::nn::norm_last;

fn readback<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("a float tensor reads back")
}

fn read<T>(l: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One layer of a [`ResStack`].
pub struct Layer {
    pub convs: [MoeLayer<Conv>; 2],
    pub norms: [MoeLayer<Linear>; 2],
    pub slopes: [Tensor<3>; 2],
    /// The router of a file's pair (the first conv's channels, read by the
    /// second), when experts may be left out ([`super::voice::Gate`]).
    pub gate: Option<Arc<super::voice::Gate>>,
}

/// Style-conditioned affine: `fc(s)` → `(gamma, beta)`, each `[C]` as `[1, C]`.
fn style_affine(fc: &MoeLayer<Linear>, s: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let h = fc.fwd2(s.clone()); // [1, 2C]
    let c = h.dims()[1] / 2;
    (h.clone().slice([0..1, 0..c]), h.slice([0..1, c..2 * c]))
}

/// A style `[1, 1, S]` as `[1, S]`.
fn row(style: Tensor<3>) -> Tensor<2> {
    let [_, one, width] = style.dims();
    style.reshape([one, width])
}

/// [`adain_by`] over a style `[1, 1, S]`.
pub fn adain(fc: &MoeLayer<Linear>, x: Tensor<3>, style: Tensor<3>) -> Tensor<3> {
    adain_by(fc, x, &row(style))
}

/// `AdaIN1d`: instance norm over time (eps 1e-5; the checkpoint's affine is
/// identity), then `(1 + gamma) * x + beta`. `x`: `[1, C, T]`.
fn adain_by(fc: &MoeLayer<Linear>, x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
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

/// `AdaLayerNorm` over channels. `x`: `[1, T, C]`.
pub fn ada_layer_norm(fc: &MoeLayer<Linear>, x: Tensor<3>, style: Tensor<3>) -> Tensor<3> {
    let (g, b) = style_affine(fc, &row(style));
    norm_last(x, 1e-5) * g.add_scalar(1.0).unsqueeze::<3>() + b.unsqueeze::<3>()
}

/// Snake: `x + sin(a x)^2 / a`, `a`: `[1, C, 1]`.
fn snake(x: Tensor<3>, a: &Tensor<3>) -> Tensor<3> {
    let s = (x.clone() * a.clone()).sin();
    x + s.clone() * s * a.clone().recip()
}

/// One residual stack: per layer a style-conditioned norm, `Snake`, a
/// dilated conv, the same again undilated, and the residual (iSTFTNet's
/// `AdaINResBlock1`).
pub struct ResStack {
    /// Its convs switch to int8 together, under this number ([`crate::auto`]).
    pub group: usize,
    convs1: Vec<MoeLayer<Conv>>,
    convs2: Vec<MoeLayer<Conv>>,
    adain1: Vec<MoeLayer<Linear>>,
    adain2: Vec<MoeLayer<Linear>>,
    alpha1: Vec<Tensor<3>>,
    alpha2: Vec<Tensor<3>>,
    /// Host copies of `alpha1`/`alpha2`, for the int8 path.
    alpha_host: [Vec<Vec<f32>>; 2],
    /// Channel-expert form of each `(convs1[j], convs2[j])` pair.
    moe: Vec<Option<Routed>>,
    /// Input-magnitude distributions of `convs1[j]` / `convs2[j]`.
    teal: Vec<[Teal; 2]>,
    /// While calibrating the knobs: per pair, expert and magnitude statistics.
    rec: Option<Vec<(Mutex<ConvMoeCalib>, [Mutex<Teal>; 2])>>,
    /// Per pair: column norms of `convs2[j]` (calibration only).
    w2norm: Vec<Vec<f32>>,
    /// Per pair: a file's router, when experts may be left out.
    gates: Vec<Option<Arc<super::voice::Gate>>>,
}

/// The channel experts of a pair of convs. Their int8 weights are a second
/// copy of the pair's, so they are built when experts are first dropped.
struct Routed {
    spec: ConvMoeSpec,
    built: OnceLock<ConvMoe>,
}

impl From<ConvMoeSpec> for Routed {
    fn from(spec: ConvMoeSpec) -> Self {
        Self { spec, built: OnceLock::new() }
    }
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
fn upload_ct(x: Vec<f32>, c: usize, t: usize, device: &Device) -> Tensor<3> {
    Tensor::<1>::from_data(
        TensorData::new(x, [c * t]),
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

/// `snake(adain_by(x))` of a time-major `[t][c]` buffer (row stride `stride`)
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

impl ResStack {
    /// `layers`: per layer the first conv, the second, the two norms' affine
    /// projections and the two `Snake`s' slopes `[1, C, 1]`. `group`: see
    /// [`Self::group`].
    #[must_use]
    pub fn new(layers: Vec<Layer>, group: usize) -> Self {
        let n = layers.len();
        let mut b = Self { group, convs1: vec![], convs2: vec![], adain1: vec![], adain2: vec![], alpha1: vec![], alpha2: vec![], alpha_host: [vec![], vec![]], moe: vec![], teal: vec![], rec: None, w2norm: vec![], gates: vec![] };
        for Layer { convs: [c1, c2], norms: [n1, n2], slopes: [a1, a2], gate } in layers {
            b.gates.push(gate);
            b.convs1.push(c1);
            b.convs2.push(c2);
            b.adain1.push(n1);
            b.adain2.push(n2);
            b.alpha_host[0].push(readback(a1.clone()));
            b.alpha_host[1].push(readback(a2.clone()));
            b.alpha1.push(a1);
            b.alpha2.push(a2);
        }
        b.moe.resize_with(n, || None);
        b.teal.resize_with(n, Default::default);
        b
    }

    /// On the int8 host path once its convs are quantised (never while a
    /// file's router may leave experts out: that is the float path's).
    /// Every conv must hold its 8-bit weights: calibration may keep them
    /// for one conv and drop them for a later one (a conv that cannot take
    /// them, a cached verdict that releases one site), and `fwd_tm` reads
    /// them all — a stack quantised in part runs float, whole.
    fn host(&self) -> bool {
        self.convs1.iter().chain(&self.convs2).all(|c| c.int8().is_some()) && self.gates.iter().all(Option::is_none)
    }

    /// Int8 path on a time-major `[t][c]` host buffer with moments `st`:
    /// adain + Snake fused with quantisation, convs on the int8 kernel, the
    /// residual and the next norm's moments in the conv epilogue. `ctx`'s
    /// knobs turn into the kernel's per-chunk [`Plan`]s.
    #[allow(clippy::too_many_lines)]
    fn fwd_tm(&self, x: &[f32], t: usize, st: &Moments, s: &Tensor<2>, ctx: &Ctx) -> Vec<f32> {
        let alpha = &self.alpha_host;
        let mut xh = x.to_vec();
        let mut st = st.clone();
        let affine = |fc: &MoeLayer<Linear>| {
            let h = readback(fc.fwd2(s.clone()));
            let n = h.len() / 2;
            (h[..n].to_vec(), h[n..].to_vec())
        };
        // Frame gate: conv2 (the residual) runs the gated chunks, conv1 their
        // halo, each conv's input its own halo.
        let run2 = ctx.run.as_deref();
        let run1 = run2.map(|r| dilate(r, 1));
        let in1 = run1.as_deref().map(|r| dilate(r, 1));
        for j in 0..self.convs1.len() {
            let moe = if ctx.moe_drop > 0.0 { self.experts(j) } else { None };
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

    /// On the device, as any other tensor code.
    fn fwd(&self, mut x: Tensor<3>, s: &Tensor<2>) -> Tensor<3> {
        for j in 0..self.convs1.len() {
            let t = snake(adain_by(&self.adain1[j], x.clone(), s), &self.alpha1[j]);
            let t = if let Some(gate) = &self.gates[j] {
                // The units its router leaves out: no part of the norm's
                // statistics, and nothing (or their fill) to the second conv.
                let mask = gate.mask(&t);
                let t = self.convs1[j].forward(t);
                gate.off(snake(super::voice::masked_adain(&self.adain2[j], t, s.clone(), &mask), &self.alpha2[j]), &mask)
            } else {
                let t = self.convs1[j].inner().forward_float(t);
                snake(adain_by(&self.adain2[j], t, s), &self.alpha2[j])
            };
            x = if self.gates[j].is_none() {
                self.convs2[j].inner().forward_float(t)
            } else {
                self.convs2[j].forward(t)
            } + x;
        }
        x
    }
}

/// Host `[co, ci, k]` weights, bias and the int8 form's settings of a conv.
fn conv_host(c: &MoeLayer<Conv>) -> (Vec<f32>, Option<Vec<f32>>, [usize; 3]) {
    let w = c.weight();
    let sh = w.dims();
    (readback(w), c.bias().map(readback), sh)
}

fn qconv(c: &MoeLayer<Conv>, w: &[f32], b: Option<&[f32]>, amax: Option<&[f32]>) -> crate::flex::conv_i8::QConv1d {
    let ((ci, co), k) = (c.channels(), c.spec().kernel);
    let (dil, pad) = (c.spec().dilation, c.spec().pads().0);
    match amax {
        Some(a) if a.iter().any(|v| *v > 0.0) => {
            crate::flex::conv_i8::QConv1d::new_smoothed(w, b, co, ci, k, dil, pad, a, crate::nn::conv::SMOOTH_ALPHA)
        }
        _ => crate::flex::conv_i8::QConv1d::new(w, b, co, ci, k, dil, pad),
    }
}

impl ResStack {
    /// The channel experts of pair `j`, if it was calibrated for them.
    fn experts(&self, j: usize) -> Option<&ConvMoe> {
        self.moe[j].as_ref().map(|m| crate::init::once(&m.built, || self.build_moe(j, m.spec.clone())))
    }

    /// Build the channel experts now, not in the run that first drops some.
    pub fn build_experts(&self) {
        (0..self.moe.len()).for_each(|j| drop(self.experts(j)));
    }

    /// Pair `j` as channel experts under `spec`.
    fn build_moe(&self, j: usize, spec: ConvMoeSpec) -> ConvMoe {
        let (c1, c2) = (&self.convs1[j], &self.convs2[j]);
        let (w1, b1, [co1, ci1, k1]) = conv_host(c1);
        let w1 = spec.permute(&w1, co1, ci1, k1, true);
        let b1 = b1.map(|b| spec.gather(&b));
        let q1 = qconv(c1, &w1, b1.as_deref(), c1.amax());
        let (w2, b2, [co2, ci2, k2]) = conv_host(c2);
        let w2 = spec.permute(&w2, co2, ci2, k2, false);
        let a2 = c2.amax().map(|a| spec.gather(a));
        let q2 = qconv(c2, &w2, b2.as_deref(), a2.as_deref());
        ConvMoe { spec, q1, q2 }
    }
}

/// Frame-gate levels: the fraction of calibration frames below the threshold.
pub const GATE_QUANTILES: [f32; 5] = [0.02, 0.05, 0.1, 0.2, 0.3];
/// Magnitude-threshold levels: input-group sparsity target.
pub const TEAL_SPARSITY: [f32; 6] = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3];
/// Settings of every [`Stacks`] of a graph, all exact at 0; atomics, so they
/// can be switched on a shared model.
#[derive(Default)]
pub struct Levels {
    /// Skip chunks quieter than `thresholds[gate - 1]`.
    pub gate: AtomicUsize,
    /// How many of the nodes with several stacks leave out their last,
    /// counted from the graph's end.
    pub branch: AtomicUsize,
    /// Index into [`TEAL_SPARSITY`].
    pub teal: AtomicUsize,
    /// Per gate level: the calibrated energy quantile.
    pub thresholds: RwLock<Vec<f32>>,
}

/// Residual stacks over one input, averaged: `(x [1, C, T], style [1, 1, S],
/// energy [1, 1, F])` → `[1, C, T]`. The energy curve spans the same time as
/// `x`; it only says which chunks are quiet, and is not read unless asked.
pub struct Stacks {
    pub stacks: Vec<ResStack>,
    pub levels: Arc<Levels>,
    /// The branch level from which the last stack is left out (none: never).
    pub drop_at: Option<usize>,
    /// While calibrating: every energy value seen.
    energy: Option<Mutex<Vec<f32>>>,
}

impl Stacks {
    #[must_use]
    pub const fn new(stacks: Vec<ResStack>, levels: Arc<Levels>, drop_at: Option<usize>) -> Self {
        Self { stacks, levels, drop_at, energy: None }
    }

    /// Knob settings for a stage of `t` steps, from the per-frame energy.
    fn ctx(&self, energy: &[f32], t: usize) -> Ctx {
        let gate = self.levels.gate.load(Ordering::Relaxed);
        let run = (gate > 0)
            .then(|| read(&self.levels.thresholds).get(gate - 1).copied())
            .flatten()
            .and_then(|threshold| FrameGate { threshold }.plan(energy, t));
        // The channel-expert drop is the vocoder pools' keep-fraction (the
        // shared `ffn-keep` pool knob): the int8 host path routes its
        // calibrated channel experts per chunk at the same fraction.
        let moe_drop = self.stacks.first().map_or(0.0, |r| 1.0 - r.convs1[0].pool().keep_fraction());
        let teal = TEAL_SPARSITY[self.levels.teal.load(Ordering::Relaxed).min(TEAL_SPARSITY.len() - 1)];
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

    /// How many stacks run at the current branch level.
    fn running(&self) -> usize {
        let drops = self.drop_at.is_some_and(|at| self.levels.branch.load(Ordering::Relaxed) >= at);
        self.stacks.len() - usize::from(drops)
    }

    #[must_use]
    pub fn forward(&self, x: Tensor<3>, style: Tensor<3>, energy: Tensor<3>) -> Tensor<3> {
        let s = row(style);
        let n = self.running();
        #[allow(clippy::cast_precision_loss)]
        let share = n as f32;
        // The host path reads no router: one stack whose file may leave
        // experts out sends them all through the float path.
        if !self.stacks[..n].iter().all(ResStack::host) {
            let mut acc = self.stacks[0].fwd(x.clone(), &s);
            for b in &self.stacks[1..n] {
                acc = acc + b.fwd(x.clone(), &s);
            }
            return if n > 1 { acc.div_scalar(share) } else { acc };
        }
        // Int8: one readback, every stack on the host, one upload. They read
        // the same input, so its moments are taken once.
        let energy = readback(energy);
        if let Some(r) = &self.energy {
            r.lock().expect("energy calib").extend_from_slice(&energy);
        }
        let device = x.device();
        let [_, c, t] = x.dims();
        let xh = to_tm(&readback(x), c, t);
        let st = Moments::of_tm(&xh, c, c, t);
        let ctx = self.ctx(&energy, t);
        let mut acc = vec![0.0f32; c * t];
        for b in &self.stacks[..n] {
            let y = b.fwd_tm(&xh, t, &st, &s, &ctx);
            acc.iter_mut().zip(&y).for_each(|(a, y)| *a += y);
        }
        let inv = 1.0 / share;
        acc.iter_mut().for_each(|a| *a *= inv);
        // Each of these is the largest buffer of the sentence: not all at once.
        drop(xh);
        let y = from_tm(&acc, c, t);
        drop(acc);
        upload_ct(y, c, t, &device)
    }

    /// Record what the settings need on the following runs.
    pub fn begin_calibration(&mut self) {
        self.energy = Some(Mutex::default());
        for b in &mut self.stacks {
            b.moe.iter_mut().for_each(|m| *m = None);
            b.w2norm = b
                .convs2
                .iter()
                .map(|c| {
                    let (w, _, [co, ci, k]) = conv_host(c);
                    let norm = |ch: usize| (0..co).map(|o| w[(o * ci + ch) * k..(o * ci + ch + 1) * k].iter().map(|v| v * v).sum::<f32>()).sum::<f32>().sqrt();
                    (0..ci).map(norm).collect()
                })
                .collect();
            let n = b.convs1.len();
            b.rec = b.host().then(|| (0..n).map(|_| Default::default()).collect());
        }
    }

    /// Stop recording: the energies seen, and what each stack recorded.
    pub fn end_calibration(&mut self) -> (Vec<f32>, Vec<StackCalib>) {
        let energy = self.energy.take().map(|m| m.into_inner().expect("energy calib")).unwrap_or_default();
        let each = self.stacks.iter_mut().map(ResStack::end_calibration).collect();
        (energy, each)
    }

    /// Were the input magnitudes of its convs calibrated?
    #[must_use]
    pub fn has_magnitudes(&self) -> bool {
        self.stacks.iter().any(|r| r.teal.first().is_some_and(|t| !t[0].dist.is_empty()))
    }
}

/// What a [`ResStack`]'s lossy settings were calibrated to, per layer.
#[derive(Clone, Default)]
pub struct StackCalib {
    pub moe: Vec<Option<ConvMoeSpec>>,
    pub teal: Vec<[Teal; 2]>,
}

impl ResStack {
    /// Its convs that can switch to int8, all together.
    pub fn sites(&mut self) -> impl Iterator<Item = &mut MoeLayer<Conv>> {
        self.convs1.iter_mut().chain(&mut self.convs2)
    }

    /// Every layer of it, for gathering into one pool
    /// ([`super::knobs::unify_pools`]).
    pub fn layers_mut(&mut self) -> Vec<&mut dyn super::layers::Pooled> {
        let mut out: Vec<&mut dyn super::layers::Pooled> = Vec::new();
        out.extend(self.convs1.iter_mut().map(|c| c as &mut dyn super::layers::Pooled));
        out.extend(self.convs2.iter_mut().map(|c| c as &mut dyn super::layers::Pooled));
        out.extend(self.adain1.iter_mut().map(|c| c as &mut dyn super::layers::Pooled));
        out.extend(self.adain2.iter_mut().map(|c| c as &mut dyn super::layers::Pooled));
        out
    }

    /// Every layer's expert pool.
    pub fn pools(&self) -> impl Iterator<Item = &Arc<crate::nn::ExpertPool>> {
        let convs = self.convs1.iter().chain(&self.convs2).map(MoeLayer::pool);
        convs.chain(self.adain1.iter().chain(&self.adain2).map(MoeLayer::pool))
    }

    /// Is what a file has for it of its shape?
    #[must_use]
    pub fn takes(&self, moe: &[Option<ConvMoeSpec>], teal: &[[Teal; 2]]) -> bool {
        moe.len() == self.convs1.len()
            && teal.len() == moe.len()
            && moe.iter().zip(&self.convs1).all(|(m, c)| m.as_ref().is_none_or(|m| m.fits(c.channels().1)))
            && teal.iter().flatten().flat_map(|t| &t.dist).all(|v| v.is_finite())
    }

    /// Install what [`Stacks::end_calibration`] gave.
    pub fn install(&mut self, c: &StackCalib) {
        self.teal.clone_from(&c.teal);
        self.moe = c.moe.iter().map(|m| m.clone().filter(|_| self.host()).map(Routed::from)).collect();
    }

    fn end_calibration(&mut self) -> StackCalib {
        self.w2norm = Vec::new();
        let Some(rec) = self.rec.take() else {
            let n = self.convs1.len();
            return StackCalib { moe: vec![None; n], teal: vec![Default::default(); n] };
        };
        let mut out = StackCalib::default();
        for ((mc, tl), c) in rec.into_iter().zip(&self.convs1) {
            out.moe.push(ConvMoeSpec::build(&mc.into_inner().expect("calib"), c.channels().1));
            out.teal.push(tl.map(|m| {
                let mut t = m.into_inner().expect("calib");
                t.finish();
                t
            }));
        }
        out
    }
}
