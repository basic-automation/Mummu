//! Splines through the whole model: each neuron's firing written as a sum of
//! the firings of a few other neurons, in any layer before or after it.
//!
//! A neuron's helpers are chosen one at a time, the one that adds most first
//! (least squares over the ones chosen so far), from the `m` neurons whose
//! patterns are most like it either way round. How much of its firing the
//! curve holds is judged on text the curve was not fitted on.

use burn::tensor::{DType, Device, Tensor};
use rayon::prelude::*;

use super::util::{host, host_int, ints, pad16, padded, tensor, tensor_f16};

/// Patterns scaled to length `sqrt(tokens)` (so half precision would hold them), on the card,
/// tokens padded with zeros to a multiple of 16 (the card's matmuls need it; zeros add nothing).
pub struct Patterns {
    pub fit: Tensor<2>,
    pub held: Tensor<2>,
    /// Each neuron's length before scaling.
    pub long: Vec<f32>,
    pub root: f32,
    pub n: usize,
    /// Per neuron and token, how much its firing moves the answers (back-
    /// propagated), each row of mean square one: a curve is fitted closest
    /// where its neuron matters. `None`: every token alike.
    pub weight: Option<(Tensor<2>, Tensor<2>)>,
    /// Tokens fitted and held out, before padding.
    pub tokens: (usize, usize),
}

impl Patterns {
    #[must_use]
    pub fn new(mut fit: Vec<f32>, fit_tokens: usize, mut held: Vec<f32>, held_tokens: usize, device: &Device) -> Self {
        let n = fit.len() / fit_tokens;
        let root = (fit_tokens as f32).sqrt();
        let long: Vec<f32> = fit.par_chunks(fit_tokens).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12)).collect();
        fit.par_chunks_mut(fit_tokens).zip(&long).for_each(|(r, l)| r.iter_mut().for_each(|v| *v = *v / l * root));
        held.par_chunks_mut(held_tokens).zip(&long).for_each(|(r, l)| r.iter_mut().for_each(|v| *v = *v / l * root));
        let (pf, ph) = (pad16(fit_tokens), pad16(held_tokens));
        Self {
            fit: tensor_f16(&padded(&fit, fit_tokens, pf, 0), [n, pf], device),
            held: tensor_f16(&padded(&held, held_tokens, ph, 0), [n, ph], device),
            long,
            root,
            n,
            weight: None,
            tokens: (fit_tokens, held_tokens),
        }
    }

    /// Fit curves where each neuron matters: `gfit`, `gheld` are the
    /// back-propagated gradients by firing, laid out like the patterns.
    #[must_use]
    pub fn weighted(mut self, mut gfit: Vec<f32>, mut gheld: Vec<f32>) -> Self {
        let dev = self.fit.device();
        let (tf, th) = self.tokens;
        let scale = |v: &mut [f32], t: usize| {
            v.par_chunks_mut(t).for_each(|r| {
                let ms = (r.iter().map(|x| x * x).sum::<f32>() / t as f32).sqrt().max(1e-20);
                r.iter_mut().for_each(|x| *x = x.abs() / ms);
            });
        };
        scale(&mut gfit, tf);
        scale(&mut gheld, th);
        let (pf, ph) = (self.fit.dims()[1], self.held.dims()[1]);
        self.weight = Some((tensor_f16(&padded(&gfit, tf, pf, 0), [self.n, pf], &dev), tensor_f16(&padded(&gheld, th, ph, 0), [self.n, ph], &dev)));
        self
    }

    /// For each of `these`, the `m` of `among` most like it, either way round, itself left out.
    #[must_use]
    pub fn near(&self, these: &[usize], among: &[usize], m: usize) -> Vec<Vec<usize>> {
        let dev = self.fit.device();
        let mut out = Vec::with_capacity(these.len());
        for part in these.chunks(2048) {
            let pi = ints(part.iter().map(|&i| i as i64).collect(), [part.len()], &dev);
            let y = self.fit.clone().select(0, pi).cast(DType::F32);
            let mut best: Vec<Vec<(f32, usize)>> = vec![Vec::new(); part.len()];
            for some in among.chunks(16384) {
                // Columns padded to a multiple of 16 with repeats of the first (left unread).
                let w = pad16(some.len());
                let si = ints((0..w).map(|j| some[if j < some.len() { j } else { 0 }] as i64).collect(), [w], &dev);
                let x = self.fit.clone().select(0, si).cast(DType::F32);
                // Picked on the host: burn's top-k over long rows is far slower than reading them back.
                let c = host(y.clone().matmul(x.transpose()).abs() / f64::from(self.root * self.root));
                let k = m.min(some.len());
                best.par_iter_mut().enumerate().for_each(|(r, b)| {
                    let row = &c[r * w..r * w + some.len()];
                    let mut idx: Vec<usize> = (0..some.len()).filter(|&j| some[j] != part[r]).collect();
                    if idx.len() > k {
                        idx.select_nth_unstable_by(k - 1, |&a, &b| row[b].total_cmp(&row[a]));
                        idx.truncate(k);
                    }
                    b.extend(idx.into_iter().map(|j| (row[j], some[j])));
                    b.sort_by(|x, y| y.0.total_cmp(&x.0));
                    b.truncate(m);
                });
            }
            for b in best {
                // Itself comes in when there is nobody else: the nearest again instead.
                let mut w: Vec<usize> = b.iter().map(|&(v, i)| if v < 0.0 { b[0].1 } else { i }).collect();
                let first = w[0];
                w.resize(m, first);
                out.push(w);
            }
        }
        out
    }

    /// Curves for `these` through those of `near` that may carry one
    /// (`may[neuron]`), at most `k` helpers each: the shares (`[these, m]`)
    /// and the part of each neuron's firing held on the other text.
    #[must_use]
    pub fn fitted(&self, these: &[usize], near: &[Vec<usize>], may: &[bool], k: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
        let dev = self.fit.device();
        let m = near[0].len();
        let (t_fit, t_held) = (self.fit.dims()[1], self.held.dims()[1]);
        let (mut shares, mut held) = (Vec::with_capacity(these.len()), Vec::with_capacity(these.len()));
        // SPLINE_CHUNK: neurons fitted at once (default 256); smaller needs less
        // of the card ([chunk, near, tokens] f32 a piece).
        let chunk = std::env::var("SPLINE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize);
        for (t, nn) in these.chunks(chunk).zip(near.chunks(chunk)) {
            let b = t.len();
            let ti = ints(t.iter().map(|&i| i as i64).collect(), [b], &dev);
            let ni = ints(nn.iter().flatten().map(|&i| i as i64).collect(), [b * m], &dev);
            let mut x = self.fit.clone().select(0, ni.clone()).cast(DType::F32).reshape([b, m, t_fit]) / f64::from(self.root);
            let mut y = self.fit.clone().select(0, ti.clone()).cast(DType::F32).reshape([b, t_fit, 1]) / f64::from(self.root);
            if let Some((wf, _)) = &self.weight {
                let w = wf.clone().select(0, ti.clone()).cast(DType::F32);
                x = x * w.clone().reshape([b, 1, t_fit]);
                y = y * w.reshape([b, t_fit, 1]);
            }
            let g = host(x.clone().matmul(x.clone().swap_dims(1, 2)));
            let xy = host(x.matmul(y));
            let w: Vec<Vec<f32>> = (0..b)
                .into_par_iter()
                .map(|r| {
                    let open: Vec<bool> = nn[r].iter().map(|&j| may[j]).collect();
                    curve(&g[r * m * m..(r + 1) * m * m], &xy[r * m..(r + 1) * m], &open, m, k)
                })
                .collect();
            let wt = tensor(w.iter().flatten().copied().collect(), [b, 1, m], &dev);
            let mut h = self.held.clone().select(0, ni).cast(DType::F32).reshape([b, m, t_held]);
            let mut yh = self.held.clone().select(0, ti.clone()).cast(DType::F32).reshape([b, 1, t_held]);
            if let Some((_, wh)) = &self.weight {
                let w = wh.clone().select(0, ti).cast(DType::F32).reshape([b, 1, t_held]);
                h = h * w.clone();
                yh = yh * w;
            }
            let left = host((yh.clone() - wt.matmul(h)).powi_scalar(2).sum_dim(2));
            let own = host(yh.powi_scalar(2).sum_dim(2));
            for r in 0..b {
                held.push(if own[r] > 0.0 { 1.0 - left[r] / own[r].max(1e-12) } else { 0.0 });
            }
            shares.extend(w);
        }
        (shares, held)
    }
}

/// One curve: of the `m` candidates (Gram matrix `g`, products with the
/// target `xy`, `open` ones allowed), up to `k`, each the one that adds most;
/// their shares by least squares, zero for the rest.
fn curve(g: &[f32], xy: &[f32], open: &[bool], m: usize, k: usize) -> Vec<f32> {
    let own: Vec<f32> = (0..m).map(|j| g[j * m + j]).collect();
    let mut left = own.clone();
    let mut with = xy.to_vec();
    let mut open: Vec<bool> = (0..m).map(|j| open[j] && own[j] > 0.0).collect();
    let (mut rows, mut along, mut picks): (Vec<Vec<f32>>, Vec<f32>, Vec<Option<usize>>) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..k.min(m) {
        let gain = |j: usize| if open[j] && left[j] > 1e-3 * own[j] { with[j] * with[j] / left[j].max(1e-12) } else { 0.0 };
        let p = (0..m).fold(0, |b, j| if gain(j) > gain(b) { j } else { b });
        let good = gain(p) > 0.0;
        let mut row: Vec<f32> = g[p * m..(p + 1) * m].to_vec();
        for r in &rows {
            let s = r[p];
            row.iter_mut().zip(r).for_each(|(a, b)| *a -= s * b);
        }
        let size = left[p].max(1e-12).sqrt();
        let q = if good { with[p] / size } else { 0.0 };
        if good {
            row.iter_mut().for_each(|a| *a /= size);
        } else {
            row.iter_mut().for_each(|a| *a = 0.0);
        }
        for j in 0..m {
            with[j] -= q * row[j];
            left[j] = (left[j] - row[j] * row[j]).max(0.0);
        }
        if good {
            open[p] = false;
        }
        rows.push(row);
        along.push(q);
        picks.push(good.then_some(p));
    }
    // Upper-triangular u[s][s'] = rows[s][picks[s']]; solve u w = along.
    let s = picks.len();
    let mut w = vec![0.0f32; s];
    for i in (0..s).rev() {
        let Some(_) = picks[i] else { continue };
        let mut v = along[i];
        for j in i + 1..s {
            if let Some(pj) = picks[j] {
                v -= rows[i][pj] * w[j];
            }
        }
        w[i] = v / rows[i][picks[i].unwrap()];
    }
    let mut out = vec![0.0f32; m];
    for (i, p) in picks.iter().enumerate() {
        if let Some(p) = p {
            out[*p] += w[i];
        }
    }
    out
}
