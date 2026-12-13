//! **Learned routers** for converted dense→MoE pools (Deja Vu / CMoE
//! style): per layer, a small linear predictor of each unit's gate energy
//! from the layer input, fitted on calibration activations. It stands in
//! for the training-free router signal ([`super::moe::ExpertExec`]'s
//! `gate_energy`, which costs the whole gate projection) inside the pool's
//! coverage router ([`super::moe::coverage_route`]): the keep fraction
//! means the same thing, only the energy estimate is cheaper.
//!
//! Generic: any [`super::ExpertPool`] layer whose units report a gate
//! energy can be calibrated ([`begin_calibration`] → run a sample →
//! [`fit`]). The predictor is `√E ≈ x·W + b` (a magnitude, so linear in the
//! input's scale), fitted by ridge regression from streamed normal
//! equations — no activations are stored. Fitted routers are stored per
//! weights in Mummu's cache ([`store`] / [`restore`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::{AtomicBool, Ordering};

use super::moe::{ExpertExec, ExpertPool};

/// One layer's fitted predictor: `w` `[h][n]`, `b` `[n]`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LearnedRouter {
    pub h: usize,
    pub n: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    /// Each unit's calibrated mean output `[n][h]` (mean-fill recovery).
    #[serde(default)]
    pub mean: Vec<f32>,
}

impl LearnedRouter {
    /// Predicted gate energy per unit, `[n][rows]` (the layout
    /// `coverage_route` takes).
    #[must_use]
    pub fn energies(&self, x: &[f32], rows: usize) -> Vec<Vec<f32>> {
        let (h, n) = (self.h, self.n);
        let mut out = vec![vec![0f32; rows]; n];
        let mut acc = vec![0f32; n];
        for r in 0..rows {
            acc.copy_from_slice(&self.b);
            for (k, &xv) in x[r * h..(r + 1) * h].iter().enumerate() {
                if xv != 0.0 {
                    for (a, w) in acc.iter_mut().zip(&self.w[k * n..(k + 1) * n]) {
                        *a += xv * w;
                    }
                }
            }
            for (e, a) in acc.iter().enumerate() {
                out[e][r] = a.max(0.0).powi(2);
            }
        }
        out
    }
}

/// Streamed normal equations of one layer: `XᵀX` (with the bias column)
/// and `XᵀY`, in f64.
struct Accum {
    h: usize,
    n: usize,
    xtx: Vec<f64>,
    xty: Vec<f64>,
    rows: usize,
    /// Σ of each unit's output rows, `[n][h]` (the mean-fill recovery).
    out_sum: Vec<f64>,
}

type Key = (usize, usize);

fn pool_key(pool: &ExpertPool, layer: usize) -> Key {
    (std::ptr::from_ref(pool) as usize, layer)
}

static ROUTERS: RwLock<Option<HashMap<Key, Arc<LearnedRouter>>>> = RwLock::new(None);
static CALIB: Mutex<Option<HashMap<Key, Accum>>> = Mutex::new(None);
static CALIBRATING: AtomicBool = AtomicBool::new(false);
static ANY: AtomicBool = AtomicBool::new(false);

/// The router in use for `(pool, layer)`, if any.
#[must_use]
pub fn get(pool: &ExpertPool, layer: usize) -> Option<Arc<LearnedRouter>> {
    if !ANY.load(Ordering::Relaxed) {
        return None;
    }
    ROUTERS.read().ok()?.as_ref()?.get(&pool_key(pool, layer)).cloned()
}

/// Install (`Some`) or remove routers for every layer of `pool`.
pub fn set(pool: &ExpertPool, routers: Option<Vec<Option<LearnedRouter>>>) {
    let mut g = ROUTERS.write().expect("router lock");
    let m = g.get_or_insert_with(HashMap::new);
    let me = std::ptr::from_ref(pool) as usize;
    m.retain(|k, _| k.0 != me);
    for (l, r) in routers.into_iter().flatten().enumerate() {
        if let Some(r) = r {
            m.insert((me, l), Arc::new(r));
        }
    }
    ANY.store(!m.is_empty(), Ordering::Relaxed);
}

/// Start collecting calibration statistics on every pool.
pub fn begin_calibration() {
    *CALIB.lock().expect("router calib") = Some(HashMap::new());
    CALIBRATING.store(true, Ordering::Relaxed);
}

/// The pool's hook: when calibrating, add `x` (host `[rows][h]`) and every
/// unit's gate energy to `(pool, layer)`'s normal equations.
pub fn observe(pool: &ExpertPool, layer: usize, execs: &[Arc<dyn ExpertExec>], x: &burn::tensor::Tensor<2>) {
    if !CALIBRATING.load(Ordering::Relaxed) {
        return;
    }
    let [rows, h] = x.dims();
    let host: Vec<f32> = x.clone().into_data().convert::<f32>().try_to_vec::<f32>().expect("router calib read back");
    let e: Vec<Vec<f32>> = execs.iter().map(|ex| ex.gate_energy(&host, rows, h)).collect();
    if e.iter().any(|v| v.iter().any(|x| !x.is_finite())) {
        return; // units without a gate-energy signal: nothing to learn
    }
    let n = e.len();
    let mut g = CALIB.lock().expect("router calib");
    let Some(m) = g.as_mut() else { return };
    let a = m.entry(pool_key(pool, layer)).or_insert_with(|| Accum { h, n, xtx: vec![0.0; (h + 1) * (h + 1)], xty: vec![0.0; (h + 1) * n], rows: 0, out_sum: vec![0.0; n * h] });
    let d = h + 1;
    // Rows as f64 with the bias column; targets √E.
    let xs: Vec<f64> = (0..rows).flat_map(|r| host[r * h..(r + 1) * h].iter().map(|&v| f64::from(v)).chain([1.0])).collect();
    let ys: Vec<f64> = (0..rows).flat_map(|r| e.iter().map(move |u| f64::from(u[r].max(0.0).sqrt()))).collect();
    // XᵀX and XᵀY, one output row `i` per task (rayon).
    use rayon::prelude::*;
    a.xtx.par_chunks_mut(d).zip(a.xty.par_chunks_mut(n)).enumerate().for_each(|(i, (xrow, yrow))| {
        for r in 0..rows {
            let ri = xs[r * d + i];
            if ri == 0.0 {
                continue;
            }
            for (o, rj) in xrow.iter_mut().zip(&xs[r * d..(r + 1) * d]) {
                *o += ri * rj;
            }
            for (o, y) in yrow.iter_mut().zip(&ys[r * n..(r + 1) * n]) {
                *o += ri * y;
            }
        }
    });
    // Each unit's output (what skipping it loses), summed over rows.
    let outs: Vec<Vec<f32>> = execs.iter().map(|ex| ex.run(&host, rows, h)).collect();
    for (u, y) in outs.iter().enumerate() {
        let dst = &mut a.out_sum[u * h..(u + 1) * h];
        for row in y.chunks(h) {
            for (d, &v) in dst.iter_mut().zip(row) {
                *d += f64::from(v);
            }
        }
    }
    a.rows += rows;
}

/// Stop calibrating and fit one router per observed layer of `pool` (ridge
/// `λ` relative to the mean diagonal), with each layer's mean-fill
/// ([`Fill`]). Layers never observed get `None`.
#[must_use]
pub fn fit(pool: &ExpertPool, layers: usize, lambda: f64) -> Vec<Option<LearnedRouter>> {
    CALIBRATING.store(false, Ordering::Relaxed);
    let mut g = CALIB.lock().expect("router calib");
    let me = std::ptr::from_ref(pool) as usize;
    (0..layers)
        .map(|l| {
            let a = g.as_mut()?.remove(&(me, l))?;
            let mean: Vec<f32> = a.out_sum.iter().map(|v| (v / a.rows.max(1) as f64) as f32).collect();
            let mut r = solve(a, lambda);
            r.mean = mean;
            Some(r)
        })
        .collect()
}

/// Layers whose skipped units are filled with their calibrated mean output
/// (the recovery for lossy keep): `(pool, layer)` → `[n][h]` means.
static FILLS: RwLock<Option<HashMap<Key, Arc<Vec<f32>>>>> = RwLock::new(None);
static ANY_FILL: AtomicBool = AtomicBool::new(false);

/// Turn mean-fill on (from `routers`' means) or off for every layer of `pool`.
pub fn set_fill(pool: &ExpertPool, routers: Option<&[Option<LearnedRouter>]>) {
    let mut g = FILLS.write().expect("fill lock");
    let m = g.get_or_insert_with(HashMap::new);
    let me = std::ptr::from_ref(pool) as usize;
    m.retain(|k, _| k.0 != me);
    for (l, r) in routers.into_iter().flatten().enumerate() {
        if let Some(r) = r.as_ref().filter(|r| !r.mean.is_empty()) {
            m.insert((me, l), Arc::new(r.mean.clone()));
        }
    }
    ANY_FILL.store(!m.is_empty(), Ordering::Relaxed);
}

/// The pool's hook after a lossy layer: add each skipped unit's mean output
/// to the rows it skipped (`out` `[rows][h]`).
pub fn fill(pool: &ExpertPool, layer: usize, kept: &[Vec<i32>], rows: usize, h: usize, out: &mut [f32]) {
    if !ANY_FILL.load(Ordering::Relaxed) {
        return;
    }
    let Some(mean) = FILLS.read().ok().and_then(|g| g.as_ref()?.get(&pool_key(pool, layer)).cloned()) else { return };
    let mut ran = vec![false; rows];
    for (u, k) in kept.iter().enumerate() {
        ran.iter_mut().for_each(|v| *v = false);
        for &r in k {
            ran[r as usize] = true;
        }
        let m = &mean[u * h..(u + 1) * h];
        for (r, _) in ran.iter().enumerate().filter(|(_, v)| !**v) {
            for (d, &v) in out[r * h..(r + 1) * h].iter_mut().zip(m) {
                *d += v;
            }
        }
    }
}

/// Ridge solve by Cholesky: `(XᵀX + λI) W = XᵀY`.
fn solve(mut a: Accum, lambda: f64) -> LearnedRouter {
    let (h, n, d) = (a.h, a.n, a.h + 1);
    let mean_diag = (0..h).map(|i| a.xtx[i * d + i]).sum::<f64>() / h as f64;
    for i in 0..h {
        a.xtx[i * d + i] += lambda * mean_diag.max(1e-12);
    }
    a.xtx[h * d + h] += 1e-9;
    // Cholesky L Lᵀ in place (lower).
    let m = &mut a.xtx;
    for j in 0..d {
        let mut s = m[j * d + j];
        for k in 0..j {
            s -= m[j * d + k] * m[j * d + k];
        }
        let l = s.max(1e-12).sqrt();
        m[j * d + j] = l;
        for i in j + 1..d {
            let mut s = m[i * d + j];
            for k in 0..j {
                s -= m[i * d + k] * m[j * d + k];
            }
            m[i * d + j] = s / l;
        }
    }
    let mut w = vec![0f32; h * n];
    let mut b = vec![0f32; n];
    let mut y = vec![0f64; d];
    for u in 0..n {
        for i in 0..d {
            let mut s = a.xty[i * n + u];
            for k in 0..i {
                s -= m[i * d + k] * y[k];
            }
            y[i] = s / m[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = y[i];
            for k in i + 1..d {
                s -= m[k * d + i] * y[k];
            }
            y[i] = s / m[i * d + i];
        }
        for i in 0..h {
            w[i * n + u] = y[i] as f32;
        }
        b[u] = y[h] as f32;
    }
    LearnedRouter { h, n, w, b, mean: Vec::new() }
}

/// Store fitted routers under `id` (the weights' cache id) in Mummu's cache.
pub fn store(id: &str, routers: &[Option<LearnedRouter>]) {
    if let Ok(s) = serde_json::to_string(routers) {
        crate::persist::write(&format!("router-v1-{id}"), &s);
    }
}

/// Routers stored under `id`, if any.
#[must_use]
pub fn restore(id: &str) -> Option<Vec<Option<LearnedRouter>>> {
    serde_json::from_str(&crate::persist::read(&format!("router-v1-{id}"))?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A linear magnitude is recovered exactly.
    #[test]
    fn ridge_recovers_linear_magnitude() {
        let (h, n, rows) = (5, 3, 200);
        let wt: Vec<f32> = (0..h * n).map(|i| ((i * 7 % 11) as f32 - 5.0) / 5.0).collect();
        let mut a = Accum { h, n, xtx: vec![0.0; (h + 1) * (h + 1)], xty: vec![0.0; (h + 1) * n], rows: 0, out_sum: vec![] };
        let d = h + 1;
        for r in 0..rows {
            let x: Vec<f64> = (0..h).map(|k| (((r * 31 + k * 17) % 23) as f64 - 11.0) / 7.0).chain([1.0]).collect();
            for i in 0..d {
                for j in 0..d {
                    a.xtx[i * d + j] += x[i] * x[j];
                }
                for u in 0..n {
                    let y: f64 = (0..h).map(|k| x[k] * f64::from(wt[k * n + u])).sum::<f64>() + 0.5;
                    a.xty[i * n + u] += x[i] * y;
                }
            }
        }
        let r = solve(a, 0.0);
        for (p, q) in r.w.iter().zip(&wt) {
            assert!((p - q).abs() < 1e-3, "{p} vs {q}");
        }
        assert!(r.b.iter().all(|b| (b - 0.5).abs() < 1e-3));
    }
}
