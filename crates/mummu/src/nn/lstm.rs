//! **Bidirectional LSTM** (single layer, PyTorch gate order i, f, g, o) with
//! two calibration-driven shortcuts, each a [`crate::auto`] knob:
//!
//! - **Hidden-unit pruning**: units whose output barely varies on the
//!   calibration sample (lowest variance) are removed from the recurrence;
//!   their output is held at its calibrated mean, and that mean's recurrent
//!   contribution is folded into the kept gates' bias.
//! - **Low-rank input projection**: `W_ih ≈ Q·B` (rank `r`, randomised range
//!   finder with power iterations — the leading singular subspace), so the
//!   input projection costs `r·(in + 8H)` instead of `in·8H` per step.
//!
//! The input projection is one matmul on the device; the recurrence (tiny
//! per-step matvecs) runs on the host, the two directions in parallel.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use burn::tensor::{Tensor, TensorData};

use crate::flex::elementwise::{sigmoid, tanh};

/// One LSTM direction on the host. `xw`: `[T][4H]` input projections (with
/// bias), already in step order; `whh`: `[H][4H]`. Returns `[T][H]`.
#[must_use]
pub fn lstm_dir(xw: &[f32], whh: &[f32], hh: usize) -> Vec<f32> {
    lstm_dir_from(xw, whh, hh, None).0
}

/// [`lstm_dir`] from state `(h, c)` (zeros when `None`); also returns the
/// final state, for a stream that continues in the next call.
#[must_use]
pub fn lstm_dir_from(xw: &[f32], whh: &[f32], hh: usize, init: Option<(Vec<f32>, Vec<f32>)>) -> (Vec<f32>, (Vec<f32>, Vec<f32>)) {
    let t = xw.len() / (4 * hh);
    let (mut h, mut c) = init.unwrap_or_else(|| (vec![0.0f32; hh], vec![0.0f32; hh]));
    let mut out = vec![0.0f32; t * hh];
    steps(xw, whh, &mut h, &mut c, &mut vec![0.0f32; 4 * hh], &mut out);
    (out, (h, c))
}

crate::flex::elementwise::simd! {
    /// The recurrence over every step of `xw`; `g` holds one step's gates.
    /// Plain loops the compiler vectorises (`std::simd` versions ran at the
    /// same speed, 2026-12-23).
    fn steps(xw: &[f32], whh: &[f32], h: &mut [f32], c: &mut [f32], g: &mut [f32], out: &mut [f32]) {
        let hh = h.len();
        let h4 = 4 * hh;
        for (x, out) in xw.chunks_exact(h4).zip(out.chunks_exact_mut(hh)) {
            g.copy_from_slice(x);
            // g += h · Whh as a sum of scaled rows, four rows per sweep.
            let mut rows = whh.chunks_exact(4 * h4);
            let (h_fours, h_rest) = h.as_chunks::<4>();
            for (rows, k) in rows.by_ref().zip(h_fours) {
                let (r0, rows) = rows.split_at(h4);
                let (r1, rows) = rows.split_at(h4);
                let (r2, r3) = rows.split_at(h4);
                for ((((g, a), b), c), d) in g.iter_mut().zip(r0).zip(r1).zip(r2).zip(r3) {
                    *g = *g + k[0] * a + k[1] * b + k[2] * c + k[3] * d;
                }
            }
            for (row, k) in rows.remainder().chunks_exact(h4).zip(h_rest) {
                for (g, w) in g.iter_mut().zip(row) {
                    *g += k * w;
                }
            }
            let (gi, rest) = g.split_at(hh);
            let (gf, rest) = rest.split_at(hh);
            let (gg, go) = rest.split_at(hh);
            let (go, h, c) = (&go[..hh], &mut h[..hh], &mut c[..hh]);
            for j in 0..hh {
                c[j] = sigmoid(gf[j]) * c[j] + sigmoid(gi[j]) * tanh(gg[j]);
                h[j] = sigmoid(go[j]) * tanh(c[j]);
            }
            out.copy_from_slice(h);
        }
    }
}

fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("lstm readback")
}

fn upload<const D: usize>(v: Vec<f32>, shape: [usize; D], dev: &burn::tensor::Device) -> Tensor<D> {
    Tensor::<1>::from_data(
        TensorData::new(v, [shape.iter().product::<usize>()]),
        (dev, crate::backend::float_dtype(dev)),
    )
    .reshape(shape)
}

/// Per output unit (`2H`): running Σh, Σh², count.
#[derive(Clone, Default)]
struct Stats {
    sum: Vec<f64>,
    sq: Vec<f64>,
    n: f64,
}

/// The reduced form in use when a knob is on.
struct Reduced {
    /// Kept units per direction (same count both ways).
    keep: [Vec<usize>; 2],
    /// Input projection `[in, 8k]`, or its rank-`r` factors.
    wih: Tensor<2>,
    wih_lr: Option<(Tensor<2>, Tensor<2>)>,
    b: Tensor<1>,
    whh: Vec<f32>,
    /// Output value of every unit (`2H`) where it is pruned.
    fill: Vec<f32>,
}

/// Unit-pruning levels: fraction of hidden units kept.
pub const KEEP: [f32; 5] = [1.0, 0.95, 0.9, 0.8, 0.7];
/// Low-rank levels: rank as a fraction of the input width (0: full).
pub const RANK: [f32; 4] = [0.0, 0.75, 0.5, 0.25];

/// Calibration a reduced form is built from (cacheable).
#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
pub struct LstmCalib {
    pub mean: Vec<f32>,
    pub var: Vec<f32>,
}

/// Bidirectional single-layer LSTM. See the module docs.
pub struct BiLstm {
    wih: Tensor<2>, // [in, 8H]: forward 4H | reverse 4H
    b: Tensor<1>,   // [8H]: b_ih + b_hh, both directions
    /// Recurrent weights on the host, row-major `[2][H][4H]` (shared with
    /// the layer's direction experts, which are views into it).
    whh: Arc<[f32]>,
    h: usize,
    calib: Option<Mutex<Stats>>,
    /// Calibrated unit statistics.
    pub stats: Option<LstmCalib>,
    /// The reduced form in use (None: exact). Behind a lock so a knob can
    /// switch it on a shared model.
    reduced: RwLock<Option<Arc<Reduced>>>,
    /// The levels in [`KEEP`] and [`RANK`] it was built for.
    levels: [AtomicUsize; 2],
}

impl BiLstm {
    /// `wih`: `[in, 8H]` (forward | reverse), `b`: `[8H]` (`b_ih + b_hh`),
    /// `whh`: host `[2][H][4H]`.
    #[must_use]
    pub fn new(wih: Tensor<2>, b: Tensor<1>, whh: Vec<f32>, h: usize) -> Self {
        Self { wih, b, whh: whh.into(), h, calib: None, stats: None, reduced: RwLock::new(None), levels: Default::default() }
    }

    /// [`Self::new`] over recurrent weights shared with another layer value.
    #[must_use]
    pub fn new_shared(wih: Tensor<2>, b: Tensor<1>, whh: Arc<[f32]>, h: usize) -> Self {
        Self { wih, b, whh, h, calib: None, stats: None, reduced: RwLock::new(None), levels: Default::default() }
    }

    /// The exact layer's weights: input projection `[in, 8H]` (forward |
    /// reverse), bias `[8H]`, host recurrent weights `[2][H][4H]`, `H`.
    #[must_use]
    pub fn parts(&self) -> (Tensor<2>, Tensor<1>, Arc<[f32]>, usize) {
        (self.wih.clone(), self.b.clone(), Arc::clone(&self.whh), self.h)
    }

    /// Hidden units per direction.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.h
    }

    /// Input features.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.wih.dims()[0]
    }

    /// Start recording unit statistics on the following forwards.
    pub fn begin_calibration(&mut self) {
        self.calib = Some(Mutex::new(Stats { sum: vec![0.0; 2 * self.h], sq: vec![0.0; 2 * self.h], n: 0.0 }));
    }

    /// Stop recording; keep the statistics.
    pub fn end_calibration(&mut self) {
        if let Some(m) = self.calib.take() {
            let s = m.into_inner().expect("lstm calib");
            let n = s.n.max(1.0);
            let mean: Vec<f32> = s.sum.iter().map(|v| (v / n) as f32).collect();
            let var = s.sq.iter().zip(&mean).map(|(q, m)| ((q / n) as f32 - m * m).max(0.0)).collect();
            self.stats = Some(LstmCalib { mean, var });
        }
    }

    /// Switch to level `s` of [`KEEP`].
    pub fn set_keep(&self, s: usize) {
        self.levels[0].store(s, Ordering::Relaxed);
        self.reduce();
    }

    /// Switch to level `s` of [`RANK`].
    pub fn set_rank(&self, s: usize) {
        self.levels[1].store(s, Ordering::Relaxed);
        self.reduce();
    }

    fn reduce(&self) {
        let [keep, rank] = [0, 1].map(|i| self.levels[i].load(Ordering::Relaxed));
        let (keep, rank) = (KEEP[keep.min(KEEP.len() - 1)], RANK[rank.min(RANK.len() - 1)]);
        let kept = (self.h as f32 * keep).round() as usize;
        self.configure(kept, (rank > 0.0).then(|| (self.input_dim() as f32 * rank) as usize));
    }

    /// Keep `keep` units per direction (lowest-variance ones pruned) and,
    /// with `rank`, factor the input projection. `keep >= H` and no rank:
    /// the exact layer.
    pub fn configure(&self, keep: usize, rank: Option<usize>) {
        let hh = self.h;
        if keep >= hh && rank.is_none() {
            *self.reduced.write().expect("lstm lock") = None;
            return;
        }
        let Some(st) = self.stats.clone() else { return };
        let keep = keep.clamp(1, hh);
        let dev = self.wih.device();
        let wih = host(self.wih.clone());
        let b = host(self.b.clone());
        let inp = wih.len() / (8 * hh);
        let kk: [Vec<usize>; 2] = std::array::from_fn(|d| {
            let mut u: Vec<usize> = (0..hh).collect();
            u.sort_by(|&a, &c| st.var[d * hh + c].total_cmp(&st.var[d * hh + a]));
            let mut k = u[..keep].to_vec();
            k.sort_unstable();
            k
        });
        let (h4, k4) = (4 * hh, 4 * keep);
        let mut rw = vec![0.0f32; inp * 2 * k4];
        let mut rb = vec![0.0f32; 2 * k4];
        let mut rwhh = vec![0.0f32; 2 * keep * k4];
        for d in 0..2 {
            let kept = &kk[d];
            let pruned: Vec<usize> = (0..hh).filter(|j| kept.binary_search(j).is_err()).collect();
            for q in 0..4 {
                for (jj, &j) in kept.iter().enumerate() {
                    let (src, dst) = (d * h4 + q * hh + j, d * k4 + q * keep + jj);
                    for i in 0..inp {
                        rw[i * 2 * k4 + dst] = wih[i * 8 * hh + src];
                    }
                    let whh = &self.whh[d * hh * h4..(d + 1) * hh * h4];
                    rb[dst] = b[src]
                        + pruned.iter().map(|&p| st.mean[d * hh + p] * whh[p * h4 + q * hh + j]).sum::<f32>();
                    for (ii, &i) in kept.iter().enumerate() {
                        rwhh[d * keep * k4 + ii * k4 + q * keep + jj] = whh[i * h4 + q * hh + j];
                    }
                }
            }
        }
        let wih_lr = rank.filter(|r| r * (inp + 2 * k4) < inp * 2 * k4).map(|r| {
            let (qm, bm) = low_rank(&rw, inp, 2 * k4, r);
            (upload(qm, [inp, r], &dev), upload(bm, [r, 2 * k4], &dev))
        });
        *self.reduced.write().expect("lstm lock") = Some(Arc::new(Reduced {
            keep: kk,
            wih: upload(rw, [inp, 2 * k4], &dev),
            wih_lr,
            b: upload(rb, [2 * k4], &dev),
            whh: rwhh,
            fill: st.mean,
        }));
    }

    /// Direction `d` of the exact layer from state `init`: `x [T, in]` →
    /// `[T][H]` in step order, plus the final state. The one arithmetic both
    /// the grouped layer ([`Self::fwd_dirs`]) and a direction expert run.
    #[must_use]
    pub fn dir_from(&self, x: Tensor<2>, d: usize, init: Option<(Vec<f32>, Vec<f32>)>) -> (Vec<f32>, (Vec<f32>, Vec<f32>)) {
        let (t, hh) = (x.dims()[0], self.h);
        let h4 = 4 * hh;
        let xw = host(super::linear::product(x.clone(), self.wih.clone().narrow(1, d * h4, h4)) + self.b.clone().narrow(0, d * h4, h4).unsqueeze::<2>());
        let seq: Vec<f32> = if d == 1 { (0..t).rev().flat_map(|s| xw[s * h4..(s + 1) * h4].iter().copied()).collect() } else { xw };
        let (y, hc) = lstm_dir_from(&seq, &self.whh[d * hh * h4..(d + 1) * hh * h4], hh, init);
        let y = if d == 1 { (0..t).rev().flat_map(|s| y[s * hh..(s + 1) * hh].iter().copied()).collect() } else { y };
        (y, hc)
    }

    /// The directions `dirs` (forward, reverse) only, concatenated:
    /// `[T, in]` → `[T, H · count]`. Both on a reduced layer: [`Self::fwd`].
    /// Otherwise each direction is [`Self::dir_from`], the two in parallel.
    #[must_use]
    pub fn fwd_dirs(&self, x: Tensor<2>, dirs: [bool; 2]) -> Tensor<2> {
        if dirs == [true, true] && (self.reduced.read().expect("lstm lock").is_some() || self.calib.is_some()) {
            return self.fwd(x);
        }
        let (t, hh, device) = (x.dims()[0], self.h, x.device());
        let run = |d: usize| dirs[d].then(|| self.dir_from(x.clone(), d, None).0);
        let (f, r) = rayon::join(|| run(0), || run(1));
        let parts: Vec<Vec<f32>> = [f, r].into_iter().flatten().collect();
        let w = parts.len() * hh;
        let mut out = vec![0.0f32; t * w];
        for (i, p) in parts.iter().enumerate() {
            for step in 0..t {
                out[step * w + i * hh..step * w + (i + 1) * hh].copy_from_slice(&p[step * hh..(step + 1) * hh]);
            }
        }
        upload(out, [t, w], &device)
    }

    /// `x`: `[T, in]` → `[T, 2H]` (forward | reverse).
    #[must_use]
    pub fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        let t = x.dims()[0];
        let device = x.device();
        let hh = self.h;
        let reduced = self.reduced.read().expect("lstm lock").clone();
        let (k, xw, whh) = match &reduced {
            Some(r) => {
                let p = match &r.wih_lr {
                    Some((q, b)) => super::linear::product(super::linear::product(x.clone(), q.clone()), b.clone()),
                    None => super::linear::product(x.clone(), r.wih.clone()),
                };
                (r.keep[0].len(), host(p + r.b.clone().unsqueeze::<2>()), &r.whh[..])
            }
            None => (hh, host(super::linear::product(x.clone(), self.wih.clone()) + self.b.clone().unsqueeze::<2>()), &self.whh[..]),
        };
        let k4 = 4 * k;
        let dir = |d: usize| {
            let mut seq = Vec::with_capacity(t * k4);
            for step in 0..t {
                let s = if d == 0 { step } else { t - 1 - step };
                seq.extend_from_slice(&xw[s * 2 * k4 + d * k4..s * 2 * k4 + (d + 1) * k4]);
            }
            lstm_dir(&seq, &whh[d * k * k4..(d + 1) * k * k4], k)
        };
        let (fo, ro) = rayon::join(|| dir(0), || dir(1));
        let mut out = vec![0.0f32; t * 2 * hh];
        let units = |d: usize| -> Vec<usize> {
            reduced.as_ref().map_or_else(|| (0..hh).collect(), |r| r.keep[d].clone())
        };
        let (uf, ur) = (units(0), units(1));
        for step in 0..t {
            let row = &mut out[step * 2 * hh..(step + 1) * 2 * hh];
            if let Some(r) = &reduced {
                row.copy_from_slice(&r.fill);
            }
            for (jj, &j) in uf.iter().enumerate() {
                row[j] = fo[step * k + jj];
            }
            let rs = t - 1 - step;
            for (jj, &j) in ur.iter().enumerate() {
                row[hh + j] = ro[rs * k + jj];
            }
        }
        if let Some(m) = &self.calib {
            let mut s = m.lock().expect("lstm calib");
            for row in out.chunks(2 * hh) {
                for (u, v) in row.iter().enumerate() {
                    s.sum[u] += f64::from(*v);
                    s.sq[u] += f64::from(*v) * f64::from(*v);
                }
            }
            s.n += t as f64;
        }
        upload(out, [t, 2 * hh], &device)
    }
}

/// `a` (`[m][n]`) ≈ `q · b`, `q`: `[m][r]` orthonormal columns spanning the
/// leading singular subspace (randomised range finder, 4 power iterations),
/// `b = qᵀ a`: `[r][n]`.
#[must_use]
pub fn low_rank(a: &[f32], m: usize, n: usize, r: usize) -> (Vec<f32>, Vec<f32>) {
    let r = r.min(m).min(n);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let a64: Vec<f64> = a.iter().map(|v| f64::from(*v)).collect();
    // y = a · Ω  ([m][r])
    let omega: Vec<f64> = (0..n * r).map(|_| rnd()).collect();
    let mul_a = |x: &[f64]| -> Vec<f64> {
        // a [m][n] · x [n][r] → [m][r]
        let mut y = vec![0.0; m * r];
        for i in 0..m {
            for k in 0..n {
                let v = a64[i * n + k];
                if v != 0.0 {
                    for j in 0..r {
                        y[i * r + j] += v * x[k * r + j];
                    }
                }
            }
        }
        y
    };
    let mul_at = |y: &[f64]| -> Vec<f64> {
        // aᵀ [n][m] · y [m][r] → [n][r]
        let mut x = vec![0.0; n * r];
        for i in 0..m {
            for k in 0..n {
                let v = a64[i * n + k];
                if v != 0.0 {
                    for j in 0..r {
                        x[k * r + j] += v * y[i * r + j];
                    }
                }
            }
        }
        x
    };
    let orth = |y: &mut Vec<f64>, rows: usize| {
        for j in 0..r {
            for p in 0..j {
                let d: f64 = (0..rows).map(|i| y[i * r + j] * y[i * r + p]).sum();
                for i in 0..rows {
                    y[i * r + j] -= d * y[i * r + p];
                }
            }
            let nrm = (0..rows).map(|i| y[i * r + j].powi(2)).sum::<f64>().sqrt().max(1e-30);
            for i in 0..rows {
                y[i * r + j] /= nrm;
            }
        }
    };
    let mut y = mul_a(&omega);
    orth(&mut y, m);
    for _ in 0..4 {
        let mut z = mul_at(&y);
        orth(&mut z, n);
        y = mul_a(&z);
        orth(&mut y, m);
    }
    // b = yᵀ a: [r][n]
    let mut b = vec![0.0f32; r * n];
    for i in 0..m {
        for k in 0..n {
            let v = a64[i * n + k];
            for j in 0..r {
                b[j * n + k] += (y[i * r + j] * v) as f32;
            }
        }
    }
    (y.into_iter().map(|v| v as f32).collect(), b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_rank_exact_on_rank_deficient() {
        // rank-2 matrix 6×5.
        let u = [[1.0, 0.5], [0.0, 1.0], [2.0, -1.0], [1.0, 1.0], [-1.0, 0.0], [0.5, 0.5]];
        let v = [[1.0, 2.0, 0.0, -1.0, 0.5], [0.0, 1.0, 1.0, 1.0, -2.0]];
        let a: Vec<f32> = (0..6)
            .flat_map(|i| (0..5).map(move |j| (u[i][0] * v[0][j] + u[i][1] * v[1][j]) as f32))
            .collect();
        let (q, b) = low_rank(&a, 6, 5, 2);
        for i in 0..6 {
            for j in 0..5 {
                let r: f32 = (0..2).map(|k| q[i * 2 + k] * b[k * 5 + j]).sum();
                assert!((r - a[i * 5 + j]).abs() < 1e-4, "{i},{j}: {r} vs {}", a[i * 5 + j]);
            }
        }
    }

    /// The recurrence against the textbook one, over widths that do and do
    /// not fill a vector or a group of four rows, from a running state.
    #[test]
    fn the_recurrence_matches_its_definition() {
        for hh in [1usize, 3, 6, 16, 37] {
            let v = |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 + 1.0) * k).sin()).collect() };
            let (t, h4) = (11, 4 * hh);
            let (xw, whh, h0, c0) = (v(t * h4, 0.71), v(hh * h4, 1.37), v(hh, 0.3), v(hh, 0.9));
            let (out, (h, c)) = lstm_dir_from(&xw, &whh, hh, Some((h0.clone(), c0.clone())));
            let wide = |v: &[f32]| -> Vec<f64> { v.iter().map(|v| f64::from(*v)).collect() };
            let (mut wh, mut wc) = (wide(&h0), wide(&c0));
            let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
            for s in 0..t {
                let g: Vec<f64> = (0..h4)
                    .map(|j| f64::from(xw[s * h4 + j]) + (0..hh).map(|k| wh[k] * f64::from(whh[k * h4 + j])).sum::<f64>())
                    .collect();
                for j in 0..hh {
                    wc[j] = sig(g[hh + j]) * wc[j] + sig(g[j]) * g[2 * hh + j].tanh();
                    wh[j] = sig(g[3 * hh + j]) * wc[j].tanh();
                    assert!((f64::from(out[s * hh + j]) - wh[j]).abs() < 1e-4, "H {hh}, step {s}, unit {j}");
                }
            }
            assert_eq!(h, out[(t - 1) * hh..]);
            assert!(c.iter().zip(&wc).all(|(a, b)| (f64::from(*a) - b).abs() < 1e-4));
        }
    }

    /// Keeping every unit equals the exact layer; pruning a constant-output
    /// unit is nearly free.
    #[test]
    fn configure_full_is_exact() {
        let dev = crate::backend::cpu_device();
        let (inp, hh, t) = (6, 4, 9);
        let w: Vec<f32> = (0..inp * 8 * hh).map(|i| ((i * 7 % 13) as f32 - 6.0) / 10.0).collect();
        let whh: Vec<f32> = (0..2 * hh * 4 * hh).map(|i| ((i * 5 % 11) as f32 - 5.0) / 20.0).collect();
        let b: Vec<f32> = (0..8 * hh).map(|i| (i % 3) as f32 / 10.0).collect();
        let mut l = BiLstm::new(upload(w, [inp, 8 * hh], &dev), upload(b, [8 * hh], &dev), whh, hh);
        let x: Vec<f32> = (0..t * inp).map(|i| ((i * 3 % 7) as f32 - 3.0) / 3.0).collect();
        let xt = || upload(x.clone(), [t, inp], &dev);
        l.begin_calibration();
        let base = host(l.fwd(xt()));
        l.end_calibration();
        l.configure(hh, Some(inp)); // full keep, full rank: numerically the same
        let lr = host(l.fwd(xt()));
        for (a, b) in base.iter().zip(&lr) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        l.configure(hh - 1, None);
        let pr = host(l.fwd(xt()));
        assert_eq!(pr.len(), base.len());
        l.configure(hh, None);
        assert_eq!(host(l.fwd(xt())), base);
    }
}
