//! **Convolutions as experts.** The conv-side half of Mummu's one expert
//! path: every lossy conv shortcut is a per-chunk routing decision executed
//! by the int8 conv kernel's [`Plan`] ([`crate::flex::conv_i8`]), in units of
//! [`CHUNK`] time steps (the kernel's unit of parallel work).
//!
//! - [`FrameGate`]: skip whole chunks (identity residual) where a per-frame
//!   energy curve says the signal is near-silent. Any conv stack can use it.
//! - [`ConvMoe`]: CMoE-style channel experts for a `conv → act → conv` pair,
//!   training-free. The pair's middle channels are clustered (on calibration
//!   activation statistics) into an always-on shared group plus routed
//!   groups of [`LANE`] channels, made contiguous by a permutation (exact:
//!   the same function when every group runs). A linear router fitted by
//!   least squares on calibration chunks predicts each routed group's
//!   importance from pooled input energy; per chunk the top `keep` routed
//!   groups run, the first conv skips the others' output channels, the
//!   second skips their input lanes and adds the constant a dropped channel
//!   is taken to hold. Decisions are a [`Routing`], the same type the FFN
//!   experts are routed with.
//! - [`Teal`]: TEAL-style magnitude thresholding on conv inputs, per input
//!   lane group per chunk, threshold = a calibrated quantile of the group
//!   magnitudes.
//!
//! The FFN [`super::ExpertExec`] contract (`rows → rows`, self-contained)
//! does not fit a conv group: its output depends on a halo of neighbouring
//! steps and on the norm state of the whole sequence. So conv experts run
//! fused in the kernel; what is shared with the FFN path is the routing
//! decision ([`Routing`]), the calibration-energy signal, and [`crate::auto`]'s
//! knob tuning.

use crate::flex::conv_i8::{CHUNK, LANE, QConv1d};
use super::Routing;

/// Mark chunks within `by` chunks of a marked one (a conv's input halo).
#[must_use]
pub fn dilate(run: &[bool], by: usize) -> Vec<bool> {
    (0..run.len())
        .map(|i| run[i.saturating_sub(by)..(i + by + 1).min(run.len())].iter().any(|r| *r))
        .collect()
}

/// Per-chunk run flags from a per-frame energy curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameGate {
    /// Chunks whose (padded) energy stays below this are skipped.
    pub threshold: f32,
}

impl FrameGate {
    /// `energy`: one value per frame, spanning the same time as the `t` conv
    /// steps. A chunk runs when any frame it touches, widened by one frame
    /// each side, reaches the threshold. Returns `None` when nothing is
    /// skipped.
    #[must_use]
    pub fn plan(&self, energy: &[f32], t: usize) -> Option<Vec<bool>> {
        if energy.is_empty() || t == 0 {
            return None;
        }
        let per = t as f64 / energy.len() as f64; // steps per frame
        let n = t.div_ceil(CHUNK);
        let run: Vec<bool> = (0..n)
            .map(|b| {
                let f0 = ((b * CHUNK) as f64 / per).floor() as usize;
                let f1 = (((b + 1) * CHUNK).min(t) as f64 / per).ceil() as usize;
                energy[f0.saturating_sub(1)..(f1 + 1).min(energy.len())]
                    .iter()
                    .any(|e| *e >= self.threshold)
            })
            .collect();
        run.iter().any(|r| !r).then_some(run)
    }
}

/// Least-squares fit `y ≈ X·w` with ridge `lambda` (`x`: rows of `d`).
fn ridge(x: &[Vec<f32>], y: &[f32], lambda: f64) -> Vec<f32> {
    let d = x.first().map_or(0, Vec::len);
    let mut a = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d];
    for (r, t) in x.iter().zip(y) {
        for i in 0..d {
            b[i] += f64::from(r[i]) * f64::from(*t);
            for j in 0..d {
                a[i * d + j] += f64::from(r[i]) * f64::from(r[j]);
            }
        }
    }
    for i in 0..d {
        a[i * d + i] += lambda * (1.0 + a[i * d + i]);
    }
    // Gaussian elimination with partial pivoting.
    for c in 0..d {
        let p = (c..d).max_by(|&i, &j| a[i * d + c].abs().total_cmp(&a[j * d + c].abs())).unwrap_or(c);
        if p != c {
            for j in 0..d {
                a.swap(c * d + j, p * d + j);
            }
            b.swap(c, p);
        }
        let piv = a[c * d + c];
        if piv.abs() < 1e-12 {
            continue;
        }
        for r in c + 1..d {
            let f = a[r * d + c] / piv;
            for j in c..d {
                a[r * d + j] -= f * a[c * d + j];
            }
            b[r] -= f * b[c];
        }
    }
    let mut w = vec![0.0f64; d];
    for c in (0..d).rev() {
        let s: f64 = (c + 1..d).map(|j| a[c * d + j] * w[j]).sum();
        let piv = a[c * d + c];
        w[c] = if piv.abs() < 1e-12 { 0.0 } else { (b[c] - s) / piv };
    }
    w.into_iter().map(|v| v as f32).collect()
}

/// Calibration statistics for one [`ConvMoe`] pair, gathered on a dense run.
#[derive(Default, Clone)]
pub struct ConvMoeCalib {
    /// Per chunk: router features.
    pub feats: Vec<Vec<f32>>,
    /// Per chunk: per middle channel importance (how far the second conv's
    /// input strays from its typical value, times the channel's weight norm).
    pub imp: Vec<Vec<f32>>,
    /// Per middle channel: Σ of the first conv's output, and the count.
    pub ysum: Vec<f64>,
    pub yn: f64,
}

/// Router features for one chunk: pooled per-lane-group input magnitude,
/// log frame energy and a bias. The conditioning (style) vector enters
/// through the input itself (AdaIN-modulated before the first conv); with one
/// calibration voice it cannot be fitted as a separate term.
#[must_use]
pub fn router_features(group_mag: &[f32], energy: f32) -> Vec<f32> {
    let mut f: Vec<f32> = group_mag.iter().map(|m| (m + 1e-4).ln()).collect();
    f.push((energy.max(1e-4)).ln());
    f.push(1.0);
    f
}

/// Channel-expert form of a `conv1 → act → conv2` pair. See the module docs.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
pub struct ConvMoeSpec {
    /// Middle channel order: new index → original channel.
    pub perm: Vec<usize>,
    /// Channels per expert group.
    pub group: usize,
    /// Leading groups that always run.
    pub shared: usize,
    /// `[routed][features]` router weights.
    pub router: Vec<Vec<f32>>,
    /// Per (permuted) middle channel: calibrated mean of conv1's output.
    pub fill_y: Vec<f32>,
}

impl ConvMoeSpec {
    /// Cluster the middle channels and fit the router from `cal`.
    #[must_use]
    pub fn build(cal: &ConvMoeCalib, channels: usize) -> Option<Self> {
        let group = LANE;
        if channels % group != 0 || channels / group < 2 || cal.imp.len() < 8 {
            return None;
        }
        let groups = channels / group;
        let n = cal.imp.len();
        let mean: Vec<f64> = (0..channels)
            .map(|c| cal.imp.iter().map(|r| f64::from(r[c])).sum::<f64>() / n as f64)
            .collect();
        // Shared group: the most important channels on average.
        let mut order: Vec<usize> = (0..channels).collect();
        order.sort_by(|&a, &b| mean[b].total_cmp(&mean[a]));
        let mut perm: Vec<usize> = order[..group].to_vec();
        // Routed groups: balanced k-means on normalised per-chunk profiles
        // (channels that are busy in the same chunks share a group).
        let rest: Vec<usize> = order[group..].to_vec();
        let prof: Vec<Vec<f32>> = rest
            .iter()
            .map(|&c| {
                let v: Vec<f32> = cal.imp.iter().map(|r| r[c]).collect();
                let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                v.into_iter().map(|x| x / nrm).collect()
            })
            .collect();
        let k = groups - 1;
        let mut cent: Vec<Vec<f32>> = (0..k).map(|i| prof[i * rest.len() / k].clone()).collect();
        let mut assign = vec![0usize; rest.len()];
        for _ in 0..12 {
            // Balanced assignment: greedily by best similarity, capacity `group`.
            let mut pairs: Vec<(f32, usize, usize)> = Vec::with_capacity(rest.len() * k);
            for (i, p) in prof.iter().enumerate() {
                for (g, c) in cent.iter().enumerate() {
                    pairs.push((p.iter().zip(c).map(|(a, b)| a * b).sum(), i, g));
                }
            }
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut cap = vec![group; k];
            let mut done = vec![false; rest.len()];
            for (_, i, g) in pairs {
                if !done[i] && cap[g] > 0 {
                    done[i] = true;
                    cap[g] -= 1;
                    assign[i] = g;
                }
            }
            for (g, c) in cent.iter_mut().enumerate() {
                c.iter_mut().for_each(|v| *v = 0.0);
                for (i, p) in prof.iter().enumerate() {
                    if assign[i] == g {
                        c.iter_mut().zip(p).for_each(|(a, b)| *a += b);
                    }
                }
                let nrm = c.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                c.iter_mut().for_each(|v| *v /= nrm);
            }
        }
        for g in 0..k {
            perm.extend(rest.iter().zip(&assign).filter(|(_, a)| **a == g).map(|(c, _)| *c));
        }
        // Router: per routed group, predict its mean importance.
        let router = (0..k)
            .map(|g| {
                let ch = &perm[(g + 1) * group..(g + 2) * group];
                let y: Vec<f32> = cal
                    .imp
                    .iter()
                    .map(|r| (ch.iter().map(|&c| r[c]).sum::<f32>() / group as f32 + 1e-6).ln())
                    .collect();
                ridge(&cal.feats, &y, 1e-3)
            })
            .collect();
        let fill_y = perm.iter().map(|&c| (cal.ysum[c] / cal.yn.max(1.0)) as f32).collect();
        Some(Self { perm, group, shared: 1, router, fill_y })
    }

    /// Could [`Self::build`] have made this for that many middle channels?
    /// Asked of one that comes from a file.
    #[must_use]
    pub fn fits(&self, channels: usize) -> bool {
        let mut seen = vec![false; channels];
        self.group == LANE
            && self.shared == 1
            && (self.router.len() + 1) * LANE == channels
            && self.router.iter().flatten().chain(&self.fill_y).all(|v| v.is_finite())
            && self.fill_y.len() == channels
            && self.perm.len() == channels
            && self.perm.iter().all(|&c| seen.get_mut(c).is_some_and(|s| !std::mem::replace(s, true)))
    }

    /// Routed groups.
    #[must_use]
    pub fn routed(&self) -> usize {
        self.router.len()
    }

    /// Route every chunk: the top `keep` routed groups by predicted
    /// importance. Experts in the [`Routing`] are routed groups (shared ones
    /// always run); "tokens" are chunks.
    #[must_use]
    pub fn route(&self, feats: &[Vec<f32>], keep: usize) -> Routing {
        let mut per_expert = vec![(Vec::new(), Vec::new()); self.routed()];
        for (b, f) in feats.iter().enumerate() {
            let mut s: Vec<(f32, usize)> = self
                .router
                .iter()
                .enumerate()
                .map(|(g, w)| (w.iter().zip(f).map(|(a, b)| a * b).sum(), g))
                .collect();
            s.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (score, g) in s.into_iter().take(keep) {
                per_expert[g].0.push(b as i32);
                per_expert[g].1.push(score);
            }
        }
        Routing { tokens: feats.len(), per_expert }
    }

    /// Per-chunk group bitmasks (shared groups always set) from a routing.
    #[must_use]
    pub fn masks(&self, r: &Routing) -> Vec<u64> {
        let shared = (1u64 << self.shared) - 1;
        let mut m = vec![shared; r.tokens];
        for (g, (rows, _)) in r.per_expert.iter().enumerate() {
            for &b in rows {
                m[b as usize] |= 1 << (g + self.shared);
            }
        }
        m
    }

    /// Permute a `[co, ci, k]` weight's output channels (`rows`) or input
    /// channels (`!rows`) into this spec's order.
    #[must_use]
    pub fn permute(&self, w: &[f32], co: usize, ci: usize, k: usize, rows: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; w.len()];
        for o in 0..co {
            for c in 0..ci {
                let (so, sc) = if rows { (self.perm[o], c) } else { (o, self.perm[c]) };
                out[(o * ci + c) * k..(o * ci + c + 1) * k]
                    .copy_from_slice(&w[(so * ci + sc) * k..(so * ci + sc + 1) * k]);
            }
        }
        out
    }

    /// Gather a per-middle-channel vector into this spec's order.
    #[must_use]
    pub fn gather(&self, v: &[f32]) -> Vec<f32> {
        self.perm.iter().map(|&c| v[c]).collect()
    }
}

/// A built [`ConvMoeSpec`] with its permuted int8 convs.
pub struct ConvMoe {
    pub spec: ConvMoeSpec,
    pub q1: QConv1d,
    pub q2: QConv1d,
}

/// TEAL-style input-group thresholding for one conv.
#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
pub struct Teal {
    /// Sorted calibration group magnitudes (subsampled).
    pub dist: Vec<f32>,
}

impl Teal {
    /// The magnitude below which a fraction `sparsity` of calibration groups fell.
    #[must_use]
    pub fn threshold(&self, sparsity: f32) -> f32 {
        if self.dist.is_empty() || sparsity <= 0.0 {
            return 0.0;
        }
        let i = ((self.dist.len() as f32 * sparsity) as usize).min(self.dist.len() - 1);
        self.dist[i]
    }

    /// Record a call's `[chunk][group]` magnitudes.
    pub fn record(&mut self, mag: &[f32]) {
        self.dist.extend_from_slice(mag);
    }

    /// Sort and subsample to at most 4096 values.
    pub fn finish(&mut self) {
        self.dist.retain(|v| v.is_finite());
        self.dist.sort_by(f32::total_cmp);
        let n = self.dist.len();
        if n > 4096 {
            self.dist = (0..4096).map(|i| self.dist[i * n / 4096]).collect();
        }
    }

    /// Per-chunk masks keeping groups at or above `thr` (`groups` lanes).
    #[must_use]
    pub fn masks(mag: &[f32], groups: usize, thr: f32) -> Vec<u64> {
        mag.chunks(groups)
            .map(|g| g.iter().enumerate().filter(|(_, m)| **m >= thr).fold(0u64, |a, (i, _)| a | 1 << i))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_skips_quiet_chunks() {
        let mut e = vec![1.0f32; 40];
        e[10..30].iter_mut().for_each(|v| *v = 0.0);
        // 40 frames over 40·16 steps: frames 10..30 = steps 160..480.
        let run = FrameGate { threshold: 0.5 }.plan(&e, 640).expect("some skipped");
        assert_eq!(run.len(), 10);
        assert!(run[0] && run[1] && run[2]);
        assert!(!run[4] && !run[5]);
        assert!(run[8] && run[9]);
        assert!(FrameGate { threshold: -1.0 }.plan(&e, 640).is_none());
    }

    #[test]
    fn ridge_recovers_line() {
        let x: Vec<Vec<f32>> = (0..50).map(|i| vec![i as f32 / 10.0, 1.0]).collect();
        let y: Vec<f32> = x.iter().map(|r| 3.0 * r[0] - 2.0).collect();
        let w = ridge(&x, &y, 1e-9);
        assert!((w[0] - 3.0).abs() < 1e-3 && (w[1] + 2.0).abs() < 1e-3, "{w:?}");
    }

    #[test]
    fn dilate_widens() {
        assert_eq!(dilate(&[false, false, true, false, false], 1), vec![false, true, true, true, false]);
    }

    /// The kernel under a plan equals the dense kernel where everything
    /// runs, and a dropped input group equals feeding its fill value.
    #[test]
    fn plan_matches_dense_and_fill() {
        let (co, ci, k, t) = (16, 64, 3, 150);
        let w: Vec<f32> = (0..co * ci * k).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        let q = QConv1d::new(&w, None, co, ci, k, 1, 1);
        let x: Vec<f32> = (0..t * ci).map(|i| ((i * 13 % 29) as f32 / 14.0) - 1.0).collect();
        let quant = |x: &Vec<f32>| q.quantise_tm(t, |s, row| row.copy_from_slice(&x[s * ci..(s + 1) * ci]));
        let (xq, xs) = quant(&x);
        let cop = q.co_padded();
        let mut dense = vec![0.0f32; t * cop];
        q.conv_into(&xq, &xs, t, &mut dense, false);
        // Group 1 replaced by 0.25 in the input …
        let mut x2 = x.clone();
        for s in 0..t {
            x2[s * ci + 32..s * ci + 64].iter_mut().for_each(|v| *v = 0.25);
        }
        let (xq2, xs2) = quant(&x2);
        let mut want = vec![0.0f32; t * cop];
        q.conv_into(&xq2, &xs2, t, &mut want, false);
        // … ≈ group 1 dropped with fill 0.25 (away from the zero-padded ends).
        let n = q.chunks(t);
        let groups = vec![1u64; n];
        let fill = vec![0.25f32; ci];
        let mut got = vec![0.0f32; t * cop];
        let plan = crate::flex::conv_i8::Plan { in_groups: Some(&groups), in_fill: Some(&fill), ..Default::default() };
        q.conv_plan(&xq, &xs, t, &mut got, false, &plan);
        for s in 1..t - 1 {
            for o in 0..co {
                let (a, b) = (got[s * cop + o], want[s * cop + o]);
                assert!((a - b).abs() < 0.05 * (1.0 + b.abs()), "step {s} ch {o}: {a} vs {b}");
            }
        }
        // Everything on: identical to dense.
        let all = vec![u64::MAX; n];
        let plan = crate::flex::conv_i8::Plan { in_groups: Some(&all), ..Default::default() };
        let mut same = vec![0.0f32; t * cop];
        q.conv_plan(&xq, &xs, t, &mut same, false, &plan);
        assert_eq!(same, dense);
        // Skipped chunk with accumulate: untouched.
        let run = vec![false, true, true];
        let plan = crate::flex::conv_i8::Plan { run: Some(&run), ..Default::default() };
        let mut acc = vec![1.0f32; t * cop];
        q.conv_plan(&xq, &xs, t, &mut acc, true, &plan);
        assert!(acc[..CHUNK * cop].iter().all(|v| *v == 1.0));
        assert!((acc[CHUNK * cop] - (1.0 + dense[CHUNK * cop])).abs() < 1e-5);
    }
}
