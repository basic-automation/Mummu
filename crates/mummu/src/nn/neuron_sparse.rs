//! Training-free **neuron-level** FFN sparsity over any pool layer that keeps
//! its whole `SwiGLU` weights ([`ExpertPool::set_whole`], i.e. every converted
//! dense FFN): an experimental quality harness, not a fast path.
//!
//! Each mode computes the layer's intermediate activation `a = SiLU(x·G) ⊙
//! (x·U)` in full, zeroes the neurons the mode would skip, and projects the
//! rest through `D` — the output a skipping kernel would produce, so the
//! measured quality is exact while speed is not. The FLOP share a real kernel
//! would skip is accounted per call ([`take_flops`]).
//!
//! Modes ([`Mode`]):
//! - **oracle clusters**: per row, the top fraction of the pool's units
//!   (cluster views) by their true output energy `‖a_c·D_c‖²` (computed as
//!   `a_cᵀ (D_c D_cᵀ) a_c`, the Gram cached per layer);
//! - **oracle neurons**: per row, the top fraction of neurons by `|a_j|`;
//! - **gate threshold** (CATS/TEAL-style): skip `up`/`down` where
//!   `|SiLU(x·G)_j|` is below a per-layer threshold calibrated on separate
//!   text ([`begin_calibration`]) to a target sparsity;
//! - **input threshold** (TEAL-style input side): zero the input channels
//!   with `|x_i|` below a calibrated per-layer threshold (skips those columns
//!   of `G` and `U`);
//! - **per-prompt** (GRIFFIN-style): a multi-row call (prefill) runs dense and
//!   scores neurons by `‖a_{:,j}/‖a_t‖‖₂` over its rows; single-row calls
//!   (decode) then use that layer's fixed top fraction.
//!
//! - **predict** (Prox-style two-stage, [`Mode::Predict`]): stage 1 estimates
//!   `|ũ ⊙ SiLU(g̃)|` per neuron with a cheap [`Estimator`] (low-bit shadow
//!   of `G`/`U`, low-rank `G`/`U`, and/or a top-`|x|` input subset), keeps
//!   the top fraction per row (plus an optional always-on set); stage 2 is
//!   the exact SwiGLU on the kept neurons. The estimator's own cost and its
//!   recall of the oracle top-k are accounted ([`take_predict_stats`]).
//!
//! Keyed by pool like [`super::router`]; nothing is installed by default.
//!
//! A fast kernel would need, per row, a gather of the kept neurons' columns of
//! `U` (and `G` when the mode decides before the gate) and rows of `D`. With
//! Q4_K that is a gather over whole 32-neuron quant groups along the neuron
//! axis of `G`/`U` (columns, fine: groups run along `hidden`) — but `D`'s
//! groups run along the neuron axis, so a neuron-sparse `down` must either
//! re-pack `D` transposed (blocks along `hidden`) or skip only whole
//! 32-neuron groups.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use burn::tensor::{DType, Tensor, TensorData, activation};

use super::linear::project;
use super::{ExpertExec, ExpertPool};

/// The per-neuron (or per-input-channel) signal a threshold mode compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// `|SiLU(x·G)_j|` (CATS): skips `up` and `down` rows.
    Gate,
    /// `|(x·U)_j|` (M-COUNTDOWN): skips `gate` and `down` rows.
    Up,
    /// `|a_j|` = `|SiLU(g)⊙u|`: needs both, skips `down` only (an upper
    /// bound for a cheap proxy of the true activation, Prox-style).
    Product,
    /// Input channel `|x_i|` (TEAL input side): skips `gate`/`up` columns.
    Input,
    /// Input channel `|x_i|·‖[G;U]_i‖` (WINA): skips `gate`/`up` columns.
    Wina,
}

/// What to skip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Keep this fraction of units (clusters) per row, by true output energy.
    OracleClusters(f32),
    /// Keep this fraction of neurons per row, by `|a_j|`.
    OracleNeurons(f32),
    /// Skip where `signal` is under the per-layer threshold calibrated to
    /// `sparsity`; `dense_edges` leaves the first and last two layers dense;
    /// `always_on` keeps that fraction of each layer's neurons (highest mean
    /// `|a|` on calibration, CMoE-style shared set) regardless (neuron
    /// signals only).
    Threshold { signal: Signal, sparsity: f32, dense_edges: bool, always_on: f32 },
    /// Per-prompt fixed set: keep this fraction of neurons per layer.
    PerPrompt(f32),
    /// Prox-style two-stage: per row keep the `keep` fraction of neurons
    /// ranked by `est`'s `|ũ⊙SiLU(g̃)|`, of which `always_on` (fraction of
    /// the layer) is the calibration hot set; `dense_edges` leaves the first
    /// and last two layers dense.
    Predict { est: Estimator, keep: f32, always_on: f32, dense_edges: bool },
}

/// Stage-1 estimator of the gate/up projections ([`Mode::Predict`]). The
/// three parts compose: input subset first, then low-rank (if `rank > 0`,
/// full precision factors) or a `bits`-bit shadow of `G`/`U` (`0`: the real
/// weights).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimator {
    /// Shadow weight bits: 1 (sign × group mean `|w|`), 2–8 (asymmetric
    /// min/max per 32 weights along `hidden`, like a Q4 block's high bits),
    /// 0 = exact weights.
    pub bits: u8,
    /// Rank of the SVD factors `G ≈ V_g B_g`, `U ≈ V_u B_u` (0: none).
    pub rank: usize,
    /// Fraction of input channels used per row (largest `|x|`), 1 = all.
    pub input_keep: f32,
    /// Low-rank factors from the data-whitened SVD (SVDP: Cholesky of the
    /// calibration input covariance) instead of the plain SVD.
    pub whiten: bool,
    /// Score by the estimated gate `|SiLU(g̃)|` alone (no `up` estimate).
    pub gate_only: bool,
    /// When > 1: the estimate picks `candidates × k` neurons, whose exact
    /// `|u⊙SiLU(g)|` then picks the `k` (exact gate/up rows of the extra
    /// candidates are counted as estimator cost).
    pub candidates: f32,
}

impl Estimator {
    /// Stage-1 multiply-adds per row for `hidden`×`inter` gate+up.
    #[must_use]
    pub fn macs(&self, hidden: usize, inter: usize) -> f64 {
        let m = (self.input_keep.clamp(0.0, 1.0) * hidden as f32).round() as f64;
        let n = if self.gate_only { 1.0 } else { 2.0 };
        if self.rank > 0 {
            n * (m * self.rank as f64 + (self.rank * inter) as f64)
        } else {
            n * m * inter as f64
        }
    }

    /// Extra exact gate+up multiply-adds per row for the candidates beyond
    /// `k` (and their bytes at Q4_K): `(macs, bytes)`.
    #[must_use]
    pub fn rerank(&self, hidden: usize, inter: usize, k: usize) -> (f64, f64) {
        if self.candidates <= 1.0 {
            return (0.0, 0.0);
        }
        let c = ((self.candidates * k as f32).round() as usize).min(inter);
        let m = 2.0 * (hidden * c.saturating_sub(k)) as f64;
        (m, m * 4.5 / 8.0)
    }

    /// Stage-1 weight bytes read per row (rows read once per call; shadow
    /// carries an f16 scale+min per 32 weights, low-rank factors are f16,
    /// exact = Q4_K at 4.5 bits).
    #[must_use]
    pub fn bytes(&self, hidden: usize, inter: usize) -> f64 {
        let m = (self.input_keep.clamp(0.0, 1.0) * hidden as f32).round() as f64;
        let n = if self.gate_only { 1.0 } else { 2.0 };
        if self.rank > 0 {
            n * 2.0 * (m * self.rank as f64 + (self.rank * inter) as f64)
        } else {
            let bits = match self.bits {
                0 => 4.5,
                1 => 1.5,
                b => f64::from(b) + 1.0,
            };
            n * m * inter as f64 * bits / 8.0
        }
    }
}

#[derive(Default)]
struct Calib {
    /// Per layer, sampled `|SiLU(gate)|` and `|x|` values.
    samples: HashMap<(usize, usize), Vec<f32>>,
    /// Per layer, per-neuron Σ|a| and rows.
    mean_act: HashMap<usize, (Vec<f64>, usize)>,
    /// Per layer, `Σ xᵀx` (`[hidden, hidden]`) and rows.
    cov: HashMap<usize, (Vec<f64>, usize)>,
}

struct State {
    mode: Option<Mode>,
    calib: Option<Calib>,
    /// Per (layer, signal index), sorted calibration samples.
    sorted: HashMap<(usize, usize), Vec<f32>>,
    /// Per layer, neurons ranked by calibration mean `|a|` (descending).
    hot: HashMap<usize, Vec<usize>>,
    /// Per layer, `‖[G;U]_i‖` per input channel (WINA).
    norms: HashMap<usize, Arc<Vec<f32>>>,
    /// Per layer, per unit: neuron list and Gram `D_c D_cᵀ` (row-major).
    grams: HashMap<usize, Arc<Vec<(Vec<usize>, Vec<f32>)>>>,
    /// Per layer: per-prompt score accumulator, and the frozen kept mask.
    prompt: HashMap<usize, (Vec<f32>, Option<Vec<f32>>)>,
    /// Per (layer, bits, rank): stage-1 shadows.
    shadows: HashMap<(usize, u8, usize, bool), Arc<Shadow>>,
    /// Per layer, the calibration input covariance `E[xᵀx]`.
    cov: HashMap<usize, Arc<Vec<f64>>>,
}

/// FLOPs (multiply-adds) skipped and offered since [`take_flops`].
static FLOPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// [`Mode::Predict`] stats since [`take_predict_stats`]: estimator MACs,
/// estimator bytes, oracle-top-k hits, oracle k, kept |a| mass, oracle mass
/// (masses ×1e3 fixed point).
static PRED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`Mode::Predict`] totals since the last call (resets).
#[derive(Clone, Copy, Debug, Default)]
pub struct PredictStats {
    /// Stage-1 multiply-adds.
    pub est_macs: u64,
    /// Stage-1 weight bytes.
    pub est_bytes: u64,
    /// Fraction of the oracle top-k (same k, by exact `|a|`) selected.
    pub recall: f64,
    /// Kept `Σ|a|` over the oracle top-k's `Σ|a|`.
    pub mass: f64,
}

/// [`Mode::Predict`] stats since the last call; resets.
pub fn take_predict_stats() -> PredictStats {
    let v: Vec<u64> = PRED.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let div = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    PredictStats { est_macs: v[0], est_bytes: v[1], recall: div(v[2], v[3]), mass: div(v[4], v[5]) }
}

/// A stage-1 shadow of one layer's gate/up.
enum Shadow {
    /// Dequantized low-bit `G`, `U` (`[hidden, inter]`).
    Quant(Tensor<2>, Tensor<2>),
    /// `(V_g [hidden, r], B_g [r, inter], V_u, B_u)`.
    LowRank(Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>),
}
static STATES: RwLock<Option<HashMap<usize, Arc<Mutex<State>>>>> = RwLock::new(None);

/// Gate samples keep every `GATE_STRIDE`-th neuron (memory bound).
const GATE_STRIDE: usize = 7;
/// Calibration samples kept per (layer, signal).
const SAMPLE_CAP: usize = 2_000_000;

fn key(pool: &ExpertPool) -> usize {
    std::ptr::from_ref(pool) as usize
}

fn state(pool: &ExpertPool) -> Arc<Mutex<State>> {
    let mut g = STATES.write().expect("neuron sparse lock");
    Arc::clone(g.get_or_insert_with(HashMap::new).entry(key(pool)).or_insert_with(|| {
        Arc::new(Mutex::new(State { mode: None, calib: None, sorted: HashMap::new(), hot: HashMap::new(), norms: HashMap::new(), grams: HashMap::new(), prompt: HashMap::new(), shadows: HashMap::new(), cov: HashMap::new() }))
    }))
}

fn existing(pool: &ExpertPool) -> Option<Arc<Mutex<State>>> {
    STATES.read().ok()?.as_ref()?.get(&key(pool)).cloned()
}

/// Install `mode` on `pool` (`None`: off). Clears per-prompt sets.
pub fn set(pool: &ExpertPool, mode: Option<Mode>) {
    let s = state(pool);
    let mut s = s.lock().expect("neuron sparse state");
    s.mode = mode;
    s.prompt.clear();
}

/// Start sampling gate/input magnitudes on `pool`'s forwards (dense output).
pub fn begin_calibration(pool: &ExpertPool) {
    state(pool).lock().expect("neuron sparse state").calib = Some(Calib::default());
}

/// Stop sampling and keep the sorted samples for the threshold modes.
pub fn end_calibration(pool: &ExpertPool) {
    let s = state(pool);
    let mut s = s.lock().expect("neuron sparse state");
    let Some(c) = s.calib.take() else { return };
    for (k, mut v) in c.samples {
        v.sort_unstable_by(f32::total_cmp);
        s.sorted.insert(k, v);
    }
    for (l, (sum, _)) in c.mean_act {
        let mut idx: Vec<usize> = (0..sum.len()).collect();
        idx.sort_unstable_by(|&a, &b| sum[b].total_cmp(&sum[a]));
        s.hot.insert(l, idx);
    }
    for (l, (sum, n)) in c.cov {
        let n = n.max(1) as f64;
        s.cov.insert(l, Arc::new(sum.iter().map(|v| v / n).collect()));
    }
    s.shadows.clear();
}

const fn sig_index(s: Signal) -> usize {
    match s {
        Signal::Gate => 0,
        Signal::Up => 1,
        Signal::Product => 2,
        Signal::Input => 3,
        Signal::Wina => 4,
    }
}

fn wina_norms(layer: usize, w: &super::ExpertWeights, s: &mut State) -> Arc<Vec<f32>> {
    Arc::clone(s.norms.entry(layer).or_insert_with(|| {
        let sq = |t: Tensor<2>| host(float(t).powf_scalar(2.0).sum_dim(1).transpose());
        let (g, u) = (sq(w.gate.val()), sq(w.up.val()));
        Arc::new(g.iter().zip(&u).map(|(a, b)| (a + b).sqrt()).collect())
    }))
}

/// `(skipped, offered)` multiply-adds since the last call; resets.
pub fn take_flops() -> (u64, u64) {
    (FLOPS[0].swap(0, Ordering::Relaxed), FLOPS[1].swap(0, Ordering::Relaxed))
}

fn quantile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f32 * q.clamp(0.0, 1.0)) as usize).min(sorted.len() - 1);
    sorted[i]
}

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("neuron sparse read back")
}

fn float(t: Tensor<2>) -> Tensor<2> {
    match t.dtype() {
        DType::QFloat(_) => t.dequantize(),
        _ => t,
    }
}

/// Per row, a 0/1 mask keeping the `k` largest `score`s.
fn top_k_mask(score: &[f32], rows: usize, n: usize, k: usize) -> Vec<f32> {
    let mut mask = vec![0f32; rows * n];
    let mut idx: Vec<usize> = Vec::with_capacity(n);
    for r in 0..rows {
        let s = &score[r * n..(r + 1) * n];
        idx.clear();
        idx.extend(0..n);
        if k < n {
            idx.select_nth_unstable_by(k, |&a, &b| s[b].total_cmp(&s[a]));
        }
        for &j in &idx[..k.min(n)] {
            mask[r * n + j] = 1.0;
        }
    }
    mask
}

fn grams(layer: usize, execs: &[Arc<dyn ExpertExec>], w: &super::ExpertWeights, s: &mut State) -> Option<Arc<Vec<(Vec<usize>, Vec<f32>)>>> {
    if let Some(g) = s.grams.get(&layer) {
        return Some(Arc::clone(g));
    }
    let down = float(w.down.val());
    let device = down.device();
    let mut out = Vec::with_capacity(execs.len());
    for e in execs {
        let n = e.neurons()?.to_vec();
        let idx: Vec<i32> = n.iter().map(|&j| i32::try_from(j).expect("neuron fits i32")).collect();
        let it = Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(idx, [n.len()]), (&device, crate::backend::int_dtype(&device)));
        let dc = down.clone().select(0, it);
        out.push((n, host(dc.clone().matmul(dc.transpose()))));
    }
    let g = Arc::new(out);
    s.grams.insert(layer, Arc::clone(&g));
    Some(g)
}

/// `w` (`[hidden, inter]`, row-major) quantized per 32 weights along
/// `hidden` for each column to `bits` and dequantized back.
#[must_use]
pub fn quant_shadow(w: &[f32], hidden: usize, inter: usize, bits: u8) -> Vec<f32> {
    let mut out = vec![0f32; w.len()];
    let levels = if bits >= 2 { ((1u32 << bits.min(16)) - 1) as f32 } else { 1.0 };
    let mut grp = Vec::with_capacity(32);
    for j in 0..inter {
        for g0 in (0..hidden).step_by(32) {
            let g1 = (g0 + 32).min(hidden);
            grp.clear();
            grp.extend((g0..g1).map(|i| w[i * inter + j]));
            if bits <= 1 {
                let s = grp.iter().map(|v| v.abs()).sum::<f32>() / grp.len() as f32;
                for (k, i) in (g0..g1).enumerate() {
                    out[i * inter + j] = if grp[k] >= 0.0 { s } else { -s };
                }
                continue;
            }
            let lo = grp.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let d = (hi - lo) / levels;
            for (k, i) in (g0..g1).enumerate() {
                out[i * inter + j] = if d > 0.0 { lo + ((grp[k] - lo) / d).round().clamp(0.0, levels) * d } else { lo };
            }
        }
    }
    out
}

/// Orthonormalise the columns of `q` (`[n, r]` row-major), modified Gram–Schmidt.
fn orthonormalise(q: &mut [f32], n: usize, r: usize) {
    for c in 0..r {
        for p in 0..c {
            let dot: f32 = (0..n).map(|i| q[i * r + c] * q[i * r + p]).sum();
            for i in 0..n {
                q[i * r + c] -= dot * q[i * r + p];
            }
        }
        let nrm = (0..n).map(|i| q[i * r + c] * q[i * r + c]).sum::<f32>().sqrt().max(1e-20);
        for i in 0..n {
            q[i * r + c] /= nrm;
        }
    }
}

/// Rank-`r` factors `(V [hidden, r], B [r, inter])` of `w` with `V` the top
/// left singular vectors (subspace iteration on `w wᵀ`), `B = Vᵀ w`.
fn low_rank(w: &Tensor<2>, r: usize) -> (Tensor<2>, Tensor<2>) {
    let [h, _] = w.dims();
    let device = w.device();
    let r = r.min(h);
    let m = w.clone().matmul(w.clone().transpose());
    let mut q: Vec<f32> = (0..h * r).map(|i| ((i as f32 * 0.618_034).fract() - 0.5) + if i % (r + 1) == 0 { 1.0 } else { 0.0 }).collect();
    orthonormalise(&mut q, h, r);
    let to = |v: Vec<f32>, s: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, s), (&device, crate::backend::float_dtype(&device)));
    for _ in 0..12 {
        let z = host(m.clone().matmul(to(q.clone(), [h, r])));
        q = z;
        orthonormalise(&mut q, h, r);
    }
    let v = to(q, [h, r]);
    let b = v.clone().transpose().matmul(w.clone());
    (v, b)
}

/// Lower Cholesky factor of `c` (`[n, n]`, ridge-regularised).
fn cholesky(c: &[f64], n: usize) -> Vec<f64> {
    let ridge = 1e-4 * (0..n).map(|i| c[i * n + i]).sum::<f64>() / n as f64 + 1e-12;
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut v = c[i * n + j] + if i == j { ridge } else { 0.0 };
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j { v.max(1e-20).sqrt() } else { v / l[j * n + j] };
        }
    }
    l
}

/// Whitened rank-`r` factors (SVDP): with `C = L Lᵀ`, the top left singular
/// vectors `E` of `Lᵀ w`, `V = L⁻ᵀ E`, `B = Eᵀ Lᵀ w` — so `x V B` is the
/// rank-`r` approximation of `x w` with least error on calibration inputs.
fn low_rank_whitened(w: &Tensor<2>, cov: &[f64], r: usize) -> (Tensor<2>, Tensor<2>) {
    let [h, _] = w.dims();
    let device = w.device();
    let l = cholesky(cov, h);
    let to = |v: Vec<f32>, s: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, s), (&device, crate::backend::float_dtype(&device)));
    let lt: Vec<f32> = (0..h * h).map(|i| l[(i % h) * h + i / h] as f32).collect(); // Lᵀ
    let a = to(lt, [h, h]).matmul(w.clone());
    let (e, b) = low_rank(&a, r);
    let r = e.dims()[1];
    // Solve Lᵀ V = E (back substitution, Lᵀ upper triangular).
    let e = host(e);
    let mut v = vec![0f64; h * r];
    for c in 0..r {
        for i in (0..h).rev() {
            let mut t = f64::from(e[i * r + c]);
            for k in i + 1..h {
                t -= l[k * h + i] * v[k * r + c];
            }
            v[i * r + c] = t / l[i * h + i];
        }
    }
    (to(v.iter().map(|x| *x as f32).collect(), [h, r]), b)
}

fn shadow(layer: usize, est: Estimator, w: &super::ExpertWeights, s: &mut State) -> Option<Arc<Shadow>> {
    if est.rank == 0 && est.bits == 0 {
        return None;
    }
    let whiten = est.rank > 0 && est.whiten && s.cov.contains_key(&layer);
    let k = (layer, if est.rank > 0 { 0 } else { est.bits }, est.rank, whiten);
    let cov = s.cov.get(&layer).cloned();
    Some(Arc::clone(s.shadows.entry(k).or_insert_with(|| {
        let (g, u) = (float(w.gate.val()), float(w.up.val()));
        if est.rank > 0 {
            let lr = |t: &Tensor<2>| match (&cov, whiten) {
                (Some(c), true) => low_rank_whitened(t, c, est.rank),
                _ => low_rank(t, est.rank),
            };
            let (vg, bg) = lr(&g);
            let (vu, bu) = if est.gate_only { (vg.clone(), bg.clone()) } else { lr(&u) };
            return Arc::new(Shadow::LowRank(vg, bg, vu, bu));
        }
        let [h, inter] = g.dims();
        let device = g.device();
        let q = |t: Tensor<2>| Tensor::<2>::from_data(TensorData::new(quant_shadow(&host(t), h, inter, est.bits), [h, inter]), (&device, crate::backend::float_dtype(&device)));
        Arc::new(Shadow::Quant(q(g), q(u)))
    })))
}

/// The pool's hook: `Some(output)` when a mode (or calibration) handles
/// `layer`, `None` to run the pool's own path.
#[allow(clippy::too_many_lines)]
pub fn run(pool: &ExpertPool, layer: usize, execs: &[Arc<dyn ExpertExec>], xt: &Tensor<2>) -> Option<Tensor<2>> {
    let st = existing(pool)?;
    let mut s = st.lock().expect("neuron sparse state");
    if s.mode.is_none() && s.calib.is_none() {
        return None;
    }
    if pool.whole_folds(layer).is_some() {
        return None; // folded bases: the activation is not in the neuron basis
    }
    let w = pool.whole_weights(layer)?;
    let [rows, h] = xt.dims();
    let device = xt.device();
    let inter = w.gate.val().dims()[1];
    let layers = pool.num_layers();
    let edge = layer < 2 || layer + 2 >= layers;
    let mac = (3 * h * inter * rows) as u64;
    let mut skipped = 0f64;

    // Calibration: sample every signal, run dense.
    if s.calib.is_some() {
        let norms = wina_norms(layer, &w, &mut s);
        let g = activation::silu(project(xt.clone(), w.gate.val()));
        let u = project(xt.clone(), w.up.val());
        let a = g.clone().mul(u.clone());
        let (g, u, a, x) = (host(g), host(u), host(a), host(xt.clone()));
        let c = s.calib.as_mut().expect("calibrating");
        // Bounded: long calibration runs stop sampling at SAMPLE_CAP.
        let mut put = |k: usize, v: &[f32], stride: usize| {
            let e = c.samples.entry((layer, k)).or_default();
            if e.len() < SAMPLE_CAP {
                e.extend(v.iter().step_by(stride).map(|v| v.abs()));
            }
        };
        put(0, &g, GATE_STRIDE);
        put(1, &u, GATE_STRIDE);
        put(2, &a, GATE_STRIDE);
        put(3, &x, 1);
        let wx: Vec<f32> = x.iter().enumerate().map(|(i, v)| v * norms[i % h]).collect();
        put(4, &wx, 1);
        let m = c.mean_act.entry(layer).or_insert_with(|| (vec![0f64; inter], 0));
        for r in 0..rows {
            for (acc, v) in m.0.iter_mut().zip(&a[r * inter..(r + 1) * inter]) {
                *acc += f64::from(v.abs());
            }
        }
        m.1 += rows;
        let xx = host(float(xt.clone()).transpose().matmul(float(xt.clone())));
        let cv = c.cov.entry(layer).or_insert_with(|| (vec![0f64; h * h], 0));
        for (acc, v) in cv.0.iter_mut().zip(&xx) {
            *acc += f64::from(*v);
        }
        cv.1 += rows;
        drop(s);
        return Some(w.swiglu(xt.clone()));
    }
    let mode = s.mode?;
    let to_t = |v: Vec<f32>, shape: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, shape), (&device, crate::backend::float_dtype(&device)));

    // Input side: zero small channels, then the dense SwiGLU on what is left.
    let mut x = xt.clone();
    if let Mode::Threshold { signal: sig @ (Signal::Input | Signal::Wina), sparsity, dense_edges, .. } = mode
        && !(dense_edges && edge)
    {
        let t = s.sorted.get(&(layer, sig_index(sig))).map_or(0.0, |v| quantile(v, sparsity));
        let norms = wina_norms(layer, &w, &mut s);
        let mut xs = host(xt.clone());
        let mut zeroed = 0usize;
        for (i, v) in xs.iter_mut().enumerate() {
            let score = if sig == Signal::Wina { v.abs() * norms[i % h] } else { v.abs() };
            if score < t {
                *v = 0.0;
                zeroed += 1;
            }
        }
        // gate + up columns skipped for the zeroed channels.
        skipped = (2 * inter * zeroed) as f64;
        x = to_t(xs, [rows, h]);
    }
    let u = project(x.clone(), w.up.val());
    let g = activation::silu(project(x.clone(), w.gate.val()));
    let a = g.clone().mul(u.clone());
    let mask: Option<Vec<f32>> = match mode {
        Mode::Threshold { signal: Signal::Input | Signal::Wina, .. } => None,
        Mode::Threshold { signal, sparsity, dense_edges, always_on } => {
            if dense_edges && edge {
                None
            } else {
                let t = s.sorted.get(&(layer, sig_index(signal))).map_or(0.0, |v| quantile(v, sparsity));
                let v = host(match signal {
                    Signal::Gate => g,
                    Signal::Up => u,
                    _ => a.clone(),
                });
                let mut m: Vec<f32> = v.iter().map(|v| if v.abs() < t { 0.0 } else { 1.0 }).collect();
                if always_on > 0.0
                    && let Some(hot) = s.hot.get(&layer)
                {
                    let n = (always_on * inter as f32).round() as usize;
                    for r in 0..rows {
                        for &j in &hot[..n.min(inter)] {
                            m[r * inter + j] = 1.0;
                        }
                    }
                }
                let off = m.iter().filter(|v| **v == 0.0).count();
                // Rows of the two projections the signal does not need.
                let per = if signal == Signal::Product { h } else { 2 * h };
                skipped = (per * off) as f64;
                Some(m)
            }
        }
        Mode::OracleNeurons(keep) => {
            let ah: Vec<f32> = host(a.clone()).iter().map(|v| v.abs()).collect();
            let k = ((keep * inter as f32).round() as usize).min(inter);
            skipped = (3 * h * (inter - k) * rows) as f64;
            Some(top_k_mask(&ah, rows, inter, k))
        }
        Mode::OracleClusters(keep) => {
            let gr = grams(layer, execs, &w, &mut s)?;
            let ah = host(a.clone());
            let n = gr.len();
            let mut energy = vec![0f32; rows * n];
            for r in 0..rows {
                let ar = &ah[r * inter..(r + 1) * inter];
                for (c, (ns, gm)) in gr.iter().enumerate() {
                    let m = ns.len();
                    let v: Vec<f32> = ns.iter().map(|&j| ar[j]).collect();
                    let mut e = 0f32;
                    for i in 0..m {
                        let row = &gm[i * m..(i + 1) * m];
                        e += v[i] * row.iter().zip(&v).map(|(p, q)| p * q).sum::<f32>();
                    }
                    energy[r * n + c] = e;
                }
            }
            let k = ((keep * n as f32).round() as usize).clamp(1, n);
            let cm = top_k_mask(&energy, rows, n, k);
            let mut m = vec![0f32; rows * inter];
            for r in 0..rows {
                for (c, (ns, _)) in gr.iter().enumerate() {
                    if cm[r * n + c] > 0.0 {
                        for &j in ns {
                            m[r * inter + j] = 1.0;
                        }
                        continue;
                    }
                    skipped += (3 * h * ns.len()) as f64;
                }
            }
            Some(m)
        }
        Mode::Predict { dense_edges: true, .. } if edge => None,
        Mode::Predict { est, keep, always_on, .. } => {
            let sh = shadow(layer, est, &w, &mut s);
            // Stage 1 input: the top-|x| channels per row.
            let mi = (est.input_keep.clamp(0.0, 1.0) * h as f32).round() as usize;
            let xe = if mi < h {
                let xs = host(x.clone());
                let xa: Vec<f32> = xs.iter().map(|v| v.abs()).collect();
                let m = top_k_mask(&xa, rows, h, mi);
                to_t(xs.iter().zip(&m).map(|(v, k)| v * k).collect(), [rows, h])
            } else {
                x.clone()
            };
            let (ge, ue) = match sh.as_deref() {
                None => (project(xe.clone(), w.gate.val()), (!est.gate_only).then(|| project(xe, w.up.val()))),
                Some(Shadow::Quant(gq, uq)) => (xe.clone().matmul(gq.clone()), (!est.gate_only).then(|| xe.matmul(uq.clone()))),
                Some(Shadow::LowRank(vg, bg, vu, bu)) => (xe.clone().matmul(vg.clone()).matmul(bg.clone()), (!est.gate_only).then(|| xe.matmul(vu.clone()).matmul(bu.clone()))),
            };
            let ge = activation::silu(ge);
            let score: Vec<f32> = host(match ue {
                Some(ue) => ge.mul(ue),
                None => ge,
            })
            .iter()
            .map(|v| v.abs())
            .collect();
            let k = ((keep * inter as f32).round() as usize).min(inter);
            let (rr_mac, rr_b) = est.rerank(h, inter, k);
            let n_on = ((always_on * inter as f32).round() as usize).min(k);
            let hot: &[usize] = s.hot.get(&layer).map_or(&[], |v| &v[..n_on.min(v.len())]);
            let mut sc = score;
            for r in 0..rows {
                for &j in hot {
                    sc[r * inter + j] = f32::INFINITY;
                }
            }
            let ah: Vec<f32> = host(a.clone()).iter().map(|v| v.abs()).collect();
            let m = if est.candidates > 1.0 {
                // Candidates by the estimate, then the exact top-k among them.
                let c = ((est.candidates * k as f32).round() as usize).min(inter);
                let cm = top_k_mask(&sc, rows, inter, c);
                let re: Vec<f32> = ah.iter().zip(&cm).zip(&sc).map(|((v, c), s)| if *c > 0.0 { if s.is_infinite() { f32::INFINITY } else { *v } } else { -1.0 }).collect();
                top_k_mask(&re, rows, inter, k)
            } else {
                top_k_mask(&sc, rows, inter, k)
            };
            // Recall against the exact top-k.
            let om = top_k_mask(&ah, rows, inter, k);
            let hits = m.iter().zip(&om).filter(|(p, q)| **p > 0.0 && **q > 0.0).count();
            let km: f64 = ah.iter().zip(&m).map(|(v, k)| f64::from(v * k)).sum();
            let om_mass: f64 = ah.iter().zip(&om).map(|(v, k)| f64::from(v * k)).sum();
            let r = rows as f64;
            PRED[0].fetch_add(((est.macs(h, inter) + rr_mac) * r) as u64, Ordering::Relaxed);
            PRED[1].fetch_add(((est.bytes(h, inter) + rr_b) * r) as u64, Ordering::Relaxed);
            PRED[2].fetch_add(hits as u64, Ordering::Relaxed);
            PRED[3].fetch_add((k * rows) as u64, Ordering::Relaxed);
            PRED[4].fetch_add((km * 1e3) as u64, Ordering::Relaxed);
            PRED[5].fetch_add((om_mass * 1e3) as u64, Ordering::Relaxed);
            skipped = (3 * h * (inter - k) * rows) as f64;
            Some(m)
        }
        Mode::PerPrompt(keep) => {
            let ah = host(a.clone());
            let entry = s.prompt.entry(layer).or_insert_with(|| (vec![0f32; inter], None));
            if rows > 1 || entry.1.is_none() {
                if rows > 1 && entry.1.is_some() {
                    *entry = (vec![0f32; inter], None); // a new prompt
                }
                for r in 0..rows {
                    let ar = &ah[r * inter..(r + 1) * inter];
                    let nrm = ar.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                    for (acc, v) in entry.0.iter_mut().zip(ar) {
                        *acc += (v / nrm) * (v / nrm);
                    }
                }
                if rows > 1 {
                    // Prefill runs dense; the set freezes from it.
                    let k = ((keep * inter as f32).round() as usize).min(inter);
                    entry.1 = Some(top_k_mask(&entry.0, 1, inter, k));
                }
                None
            } else {
                let m = entry.1.clone().expect("frozen set");
                skipped = (3 * h) as f64 * m.iter().filter(|v| **v == 0.0).count() as f64;
                Some(m)
            }
        }
    };
    drop(s);
    FLOPS[0].fetch_add(skipped as u64, Ordering::Relaxed);
    FLOPS[1].fetch_add(mac, Ordering::Relaxed);
    let a = match mask {
        Some(m) => {
            let shape = if m.len() == inter { [1, inter] } else { [rows, inter] };
            let mt = to_t(m, shape);
            if shape[0] == rows { a.mul(mt) } else { a.mul(mt.expand([rows, inter])) }
        }
        None => a,
    };
    Some(project(a, w.down.val()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_shadow_bits() {
        let (h, n) = (64, 3);
        let w: Vec<f32> = (0..h * n).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        let err = |b| quant_shadow(&w, h, n, b).iter().zip(&w).map(|(p, q)| (p - q).powi(2)).sum::<f32>();
        assert!(err(8) < err(4) && err(4) < err(2) && err(2) < err(1));
        assert!(err(8) < 1e-3);
        // Sign shadow keeps signs.
        assert!(quant_shadow(&w, h, n, 1).iter().zip(&w).all(|(p, q)| *q == 0.0 || p.signum() == q.signum()));
    }

    #[test]
    fn estimator_cost() {
        let e = Estimator { bits: 2, rank: 0, input_keep: 0.5, whiten: false, gate_only: false, candidates: 0.0 };
        assert!((e.macs(100, 10) - 1000.0).abs() < 1e-9);
        assert!((e.bytes(100, 10) - 2.0 * 50.0 * 10.0 * 3.0 / 8.0).abs() < 1e-9);
        let l = Estimator { bits: 0, rank: 4, input_keep: 1.0, whiten: true, gate_only: true, candidates: 2.0 };
        assert!((l.macs(100, 10) - (400.0 + 40.0)).abs() < 1e-9);
        assert!((l.rerank(100, 10, 3).0 - 2.0 * 100.0 * 3.0).abs() < 1e-9);
    }

    #[test]
    fn cholesky_factor() {
        let c = [4.0, 2.0, 2.0, 3.0];
        let l = cholesky(&c, 2);
        let back = [l[0] * l[0], l[0] * l[2], l[2] * l[0], l[2] * l[2] + l[3] * l[3]];
        assert!(back.iter().zip(&c).all(|(a, b)| (a - b).abs() < 1e-3));
        assert_eq!(l[1], 0.0);
    }

    #[test]
    fn whitened_low_rank_fits_inputs() {
        // Inputs live mostly in a few channels: the whitened factors must
        // reconstruct x·w better on them than the plain SVD.
        let dev = crate::backend::cpu_device();
        let (h, n, r, rows) = (16usize, 24usize, 3usize, 256usize);
        let wv: Vec<f32> = (0..h * n).map(|i| ((i * 7919 % 113) as f32 / 56.0) - 1.0).collect();
        let xv: Vec<f32> = (0..rows * h).map(|i| { let c = i % h; let v = ((i * 104_729 % 97) as f32 / 48.0) - 1.0; if c < 4 { 10.0 * v } else { 0.1 * v } }).collect();
        let t = |v: Vec<f32>, s: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, s), (&dev, crate::backend::float_dtype(&dev)));
        let (w, x) = (t(wv, [h, n]), t(xv.clone(), [rows, h]));
        let mut cov = vec![0f64; h * h];
        for row in xv.chunks(h) {
            for i in 0..h {
                for j in 0..h {
                    cov[i * h + j] += f64::from(row[i] * row[j]) / rows as f64;
                }
            }
        }
        let y = host(x.clone().matmul(w.clone()));
        let err = |(v, b): (Tensor<2>, Tensor<2>)| host(x.clone().matmul(v).matmul(b)).iter().zip(&y).map(|(p, q)| (p - q).powi(2)).sum::<f32>();
        let (plain, white) = (err(low_rank(&w, r)), err(low_rank_whitened(&w, &cov, r)));
        assert!(white < plain, "whitened {white} plain {plain}");
    }

    #[test]
    fn orthonormal() {
        let (n, r) = (6, 3);
        let mut q: Vec<f32> = (0..n * r).map(|i| (i as f32).sin() + 0.1).collect();
        orthonormalise(&mut q, n, r);
        for a in 0..r {
            for b in 0..r {
                let d: f32 = (0..n).map(|i| q[i * r + a] * q[i * r + b]).sum();
                assert!((d - f32::from(u8::from(a == b))).abs() < 1e-4);
            }
        }
    }
}
