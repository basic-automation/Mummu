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
}

#[derive(Default)]
struct Calib {
    /// Per layer, sampled `|SiLU(gate)|` and `|x|` values.
    samples: HashMap<(usize, usize), Vec<f32>>,
    /// Per layer, per-neuron Σ|a| and rows.
    mean_act: HashMap<usize, (Vec<f64>, usize)>,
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
}

/// FLOPs (multiply-adds) skipped and offered since [`take_flops`].
static FLOPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static STATES: RwLock<Option<HashMap<usize, Arc<Mutex<State>>>>> = RwLock::new(None);

/// Gate samples keep every `GATE_STRIDE`-th neuron (memory bound).
const GATE_STRIDE: usize = 7;

fn key(pool: &ExpertPool) -> usize {
    std::ptr::from_ref(pool) as usize
}

fn state(pool: &ExpertPool) -> Arc<Mutex<State>> {
    let mut g = STATES.write().expect("neuron sparse lock");
    Arc::clone(g.get_or_insert_with(HashMap::new).entry(key(pool)).or_insert_with(|| {
        Arc::new(Mutex::new(State { mode: None, calib: None, sorted: HashMap::new(), hot: HashMap::new(), norms: HashMap::new(), grams: HashMap::new(), prompt: HashMap::new() }))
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
        let mut put = |k: usize, v: &[f32], stride: usize| c.samples.entry((layer, k)).or_default().extend(v.iter().step_by(stride).map(|v| v.abs()));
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
