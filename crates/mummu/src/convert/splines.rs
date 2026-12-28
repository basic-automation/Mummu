//! Splines through the whole model: each neuron's firing written as a sum of
//! the firings of a few other neurons, in any layer before or after it.
//!
//! A neuron's helpers are chosen one at a time, the one that adds most first
//! (least squares over the ones chosen so far), from the `m` neurons whose
//! patterns are most like it either way round. How much of its firing the
//! curve holds is judged on text the curve was not fitted on.

use burn::tensor::{DType, Device, Tensor};
use rayon::prelude::*;

use super::util::{host, pad16, tensor};

/// Rows of a matrix kept on the host in half precision, `w` wide (tokens padded
/// with zeros to a multiple of 16: the card's matmuls need it; zeros add nothing).
/// Only the rows a step reads go to the card, so no buffer there grows with
/// neurons x tokens (cubecl takes at most a quarter of the card in one buffer).
pub struct Rows {
    pub v: Vec<half::f16>,
    pub w: usize,
}

impl Rows {
    /// `v` (`tokens` a row), each row times `scale[row]`.
    fn new(v: &[f32], tokens: usize, scale: impl Fn(usize, &[f32]) -> f32 + Sync) -> Self {
        let w = pad16(tokens);
        let n = if tokens == 0 { 0 } else { v.len() / tokens };
        let mut out = vec![half::f16::ZERO; n * w];
        out.par_chunks_mut(w).zip(v.par_chunks(tokens.max(1))).enumerate().for_each(|(i, (o, r))| {
            let s = scale(i, r);
            o.iter_mut().zip(r).for_each(|(o, &x)| *o = half::f16::from_f32(x * s));
        });
        Self { v: out, w }
    }

    /// The rows `idx` on the card, f32: `[idx.len(), w]`.
    #[must_use]
    pub fn get(&self, idx: &[usize], device: &Device) -> Tensor<2> {
        let w = self.w;
        let mut out = vec![half::f16::ZERO; idx.len() * w];
        out.par_chunks_mut(w).zip(idx.par_iter()).for_each(|(o, &i)| o.copy_from_slice(&self.v[i * w..(i + 1) * w]));
        Tensor::<2>::from_data(burn::tensor::TensorData::new(out, [idx.len(), w]), device).cast(DType::F32)
    }
}

/// At most this many f32 values in one buffer on the card (1 GB).
const MAX_BUF: usize = 1 << 28;

/// Patterns scaled to length `sqrt(tokens)` (so half precision holds them), on the host;
/// steps take the rows they read to the card.
pub struct Patterns {
    pub fit: Rows,
    pub held: Rows,
    /// Each neuron's length before scaling.
    pub long: Vec<f32>,
    pub root: f32,
    pub n: usize,
    /// Per neuron and token, how much its firing moves the answers (back-
    /// propagated), each row of mean square one: a curve is fitted closest
    /// where its neuron matters. `None`: every token alike.
    pub weight: Option<(Rows, Rows)>,
    /// Tokens fitted and held out, before padding.
    pub tokens: (usize, usize),
    device: Device,
}

impl Patterns {
    #[must_use]
    pub fn new(fit: &[f32], fit_tokens: usize, held: &[f32], held_tokens: usize, device: &Device) -> Self {
        let n = fit.len() / fit_tokens;
        let root = (fit_tokens as f32).sqrt();
        let long: Vec<f32> = fit.par_chunks(fit_tokens).map(|r| r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12)).collect();
        Self {
            fit: Rows::new(fit, fit_tokens, |i, _| root / long[i]),
            held: Rows::new(held, held_tokens, |i, _| root / long[i]),
            long,
            root,
            n,
            weight: None,
            tokens: (fit_tokens, held_tokens),
            device: device.clone(),
        }
    }

    /// Fit curves where each neuron matters: `gfit`, `gheld` are the
    /// back-propagated gradients by firing, laid out like the patterns.
    #[must_use]
    pub fn weighted(mut self, gfit: &[f32], gheld: &[f32]) -> Self {
        let (tf, th) = self.tokens;
        let ms = |t: usize| move |_: usize, r: &[f32]| 1.0 / (r.iter().map(|x| x * x).sum::<f32>() / t as f32).sqrt().max(1e-20);
        let abs = |v: &[f32]| v.par_iter().map(|x| x.abs()).collect::<Vec<f32>>();
        self.weight = Some((Rows::new(&abs(gfit), tf, ms(tf)), Rows::new(&abs(gheld), th, ms(th))));
        self
    }

    /// For each of `these`, the `m` of `among` most like it, either way round, itself left out.
    #[must_use]
    pub fn near(&self, these: &[usize], among: &[usize], m: usize) -> Vec<Vec<usize>> {
        let dev = &self.device;
        let mut out = Vec::with_capacity(these.len());
        // Rows a buffer: at most 2048 / 16384 as before, fewer when the patterns are long.
        let fits = (MAX_BUF / self.fit.w) / 16 * 16;
        let (pn, an) = (fits.clamp(16, 2048), fits.clamp(16, 16384));
        for part in these.chunks(pn) {
            let y = self.fit.get(part, dev);
            let mut best: Vec<Vec<(f32, usize)>> = vec![Vec::new(); part.len()];
            for some in among.chunks(an) {
                // Columns padded to a multiple of 16 with repeats of the first (left unread).
                let w = pad16(some.len());
                let si: Vec<usize> = (0..w).map(|j| some[if j < some.len() { j } else { 0 }]).collect();
                let x = self.fit.get(&si, dev);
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
        let dev = &self.device;
        let m = near[0].len();
        let (t_fit, t_held) = (self.fit.w, self.held.w);
        let (mut shares, mut held) = (Vec::with_capacity(these.len()), Vec::with_capacity(these.len()));
        // SPLINE_CHUNK: neurons fitted at once (default 256), fewer when a
        // [chunk, near, tokens] f32 piece would pass MAX_BUF.
        let chunk = std::env::var("SPLINE_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).min((MAX_BUF / (m * t_fit.max(t_held))).max(1));
        for (t, nn) in these.chunks(chunk).zip(near.chunks(chunk)) {
            let b = t.len();
            let flat: Vec<usize> = nn.iter().flatten().copied().collect();
            let mut x = self.fit.get(&flat, dev).reshape([b, m, t_fit]) / f64::from(self.root);
            let mut y = self.fit.get(t, dev).reshape([b, t_fit, 1]) / f64::from(self.root);
            if let Some((wf, _)) = &self.weight {
                let w = wf.get(t, dev);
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
            let wt = tensor(w.iter().flatten().copied().collect(), [b, 1, m], dev);
            let mut h = self.held.get(&flat, dev).reshape([b, m, t_held]);
            let mut yh = self.held.get(t, dev).reshape([b, 1, t_held]);
            if let Some((_, wh)) = &self.weight {
                let w = wh.get(t, dev).reshape([b, 1, t_held]);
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
