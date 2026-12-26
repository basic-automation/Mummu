//! Turning experts of a dense model off without training: which neurons stay
//! on as a core, what the core gives in place of the ones that are off, and how
//! the rest are put into experts.
//!
//! A dense FFN is a sum over its neurons, so any grouping of them into experts
//! is the model itself while every expert runs. The core is chosen by pivoted
//! QR of the firing patterns, each as long as its output weights make it, and
//! gives a neuron that is off the least-squares blend of its own patterns:
//! what is lost is the blend's miss alone (`mummu-prove`,
//! `proofs/33-neuron-splines`).

use mummu_num::{f32_from_usize, f64_from_usize, narrow};

/// Added to each neuron's own product, as a part of it.
const RIDGE: f32 = 1e-3;

/// The first neurons of pivoted QR and what every neuron has along them.
pub struct Core {
    n: usize,
    /// The neurons, the one to keep first in front.
    pub order: Vec<usize>,
    /// `[order.len(), n]`: rows of the factor `R`.
    rows: Vec<f32>,
    /// The length of each neuron's output weights.
    out: Vec<f32>,
}

impl Core {
    /// `gram [n, n]`: products of the firing patterns; `out`: the lengths of
    /// the neurons' output weights; `most`: the largest core that is wanted.
    ///
    /// # Panics
    /// `gram` is not `n x n`.
    #[must_use]
    pub fn new(gram: &[f32], out: &[f32], most: usize) -> Self {
        let n = out.len();
        assert_eq!(gram.len(), n * n, "a square table");
        let own = |i: usize| gram[i * n + i] * out[i] * out[i] * (1.0 + RIDGE);
        let mut left: Vec<f32> = (0..n).map(own).collect();
        let floor = left.iter().copied().fold(0.0, f32::max) * 1e-9;
        let mut open = vec![true; n];
        let (mut order, mut rows) = (Vec::new(), Vec::with_capacity(most.min(n) * n));
        while order.len() < most.min(n) {
            let p = (0..n).filter(|&i| open[i]).max_by(|&a, &b| left[a].total_cmp(&left[b])).expect("one is open");
            open[p] = false;
            let mut row: Vec<f32> = (0..n).map(|j| if j == p { own(p) } else { gram[p * n + j] * out[p] * out[j] }).collect();
            for before in rows.chunks_exact(n) {
                let by: f32 = before[p];
                row.iter_mut().zip(before).for_each(|(r, b): (&mut f32, &f32)| *r -= by * b);
            }
            // One that never fires, or is all covered, covers nothing.
            let size = if row[p] > floor { row[p].sqrt() } else { f32::INFINITY };
            row.iter_mut().for_each(|r| *r /= size);
            if size.is_infinite() {
                row[p] = 1.0;
            }
            left.iter_mut().zip(&row).for_each(|(l, r)| *l -= r * r);
            // Those chosen already are spanned: what is there is rounding.
            order.iter().for_each(|&q: &usize| row[q] = 0.0);
            rows.extend(row);
            order.push(p);
        }
        Self { n, order, rows, out: out.to_vec() }
    }

    /// The shares `[k, n]` in which the first `k` neurons give every neuron's
    /// firing; a core neuron's column is its own.
    ///
    /// # Panics
    /// `k` is more than the core was made for.
    #[must_use]
    pub fn shares(&self, k: usize) -> Vec<f32> {
        assert!(k <= self.order.len(), "a core of {}", self.order.len());
        let n = self.n;
        let mut s = self.rows[..k * n].to_vec();
        for j in (0..k).rev() {
            let (up, below) = s.split_at_mut((j + 1) * n);
            let mine = &mut up[j * n..];
            for (l, row) in below.chunks_exact(n).enumerate() {
                let by = self.rows[j * n + self.order[j + 1 + l]];
                if by != 0.0 {
                    mine.iter_mut().zip(row).for_each(|(m, r)| *m -= by * r);
                }
            }
            let own = self.rows[j * n + self.order[j]];
            mine.iter_mut().for_each(|m| *m /= own);
        }
        // From patterns as long as their output weights make them to firing.
        for (row, &c) in s.chunks_exact_mut(n).zip(&self.order) {
            row.iter_mut().zip(&self.out).for_each(|(s, w)| *s = if *w > 0.0 { *s * self.out[c] / w } else { 0.0 });
        }
        for (j, &c) in self.order[..k].iter().enumerate() {
            (0..k).for_each(|i| s[i * n + c] = if i == j { 1.0 } else { 0.0 });
        }
        s
    }
}

/// How alike two neurons are, from a table of products: cosines, or with
/// `sums` (each pattern's sum over `rows` tokens) correlations.
pub struct Alike<'a> {
    pub n: usize,
    pub gram: &'a [f32],
    pub sums: Option<(&'a [f32], usize)>,
}

impl Alike<'_> {
    fn product(&self, i: usize, j: usize) -> f64 {
        let raw = f64::from(self.gram[i * self.n + j]);
        self.sums.map_or(raw, |(s, rows)| raw - f64::from(s[i]) * f64::from(s[j]) / f64_from_usize(rows))
    }

    /// All of `among`'s likeness to `i`, given each one's own product.
    fn to(&self, i: usize, among: &[usize], own: &[f64]) -> Vec<f32> {
        among
            .iter()
            .map(|&j| {
                let both = own[i] * own[j];
                if both > 0.0 { narrow(self.product(i, j) / both.sqrt()) } else { 0.0 }
            })
            .collect()
    }

    fn own(&self) -> Vec<f64> {
        (0..self.n).map(|i| self.product(i, i).max(0.0)).collect()
    }

    /// `among` as the spline tree puts them side by side: the shortest tree
    /// over `1 - likeness²`, its links joined from the nearest to the furthest,
    /// each joining two runs into one. Cut into equal runs, neurons near each
    /// other on the splines share an expert.
    #[must_use]
    pub fn along_tree(&self, among: &[usize]) -> Vec<usize> {
        let (m, own) = (among.len(), self.own());
        if m < 2 {
            return among.to_vec();
        }
        let mut near = vec![(f32::INFINITY, 0usize); m];
        let mut open = vec![true; m];
        let mut links: Vec<(f32, usize, usize)> = Vec::with_capacity(m);
        let mut at = 0;
        for _ in 1..m {
            open[at] = false;
            for (b, c) in self.to(among[at], among, &own).into_iter().enumerate() {
                let far = c.mul_add(-c, 1.0);
                if open[b] && far < near[b].0 {
                    near[b] = (far, at);
                }
            }
            at = (0..m).filter(|&b| open[b]).min_by(|&a, &b| near[a].0.total_cmp(&near[b].0)).expect("one is open");
            let (far, to) = near[at];
            links.push((far, at, to));
        }
        links.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut run_of: Vec<usize> = (0..m).collect();
        let mut runs: Vec<Vec<usize>> = (0..m).map(|b| vec![b]).collect();
        for (_, a, b) in links {
            let (mut to, mut from) = (run_of[a], run_of[b]);
            if runs[to].len() < runs[from].len() {
                std::mem::swap(&mut to, &mut from);
            }
            let moved = std::mem::take(&mut runs[from]);
            moved.iter().for_each(|&c| run_of[c] = to);
            runs[to].extend(moved);
        }
        runs.swap_remove(run_of[0]).into_iter().map(|b| among[b]).collect()
    }

    /// `among` in runs of `size`: each the open neuron with the most of its
    /// own, and those most like it.
    #[must_use]
    pub fn by_seed(&self, among: &[usize], size: usize) -> Vec<usize> {
        let own = self.own();
        let mut open = among.to_vec();
        open.sort_by(|&a, &b| own[b].total_cmp(&own[a]));
        let mut out = Vec::with_capacity(open.len());
        while !open.is_empty() {
            let like = self.to(open[0], &open, &own);
            let mut by: Vec<usize> = (1..open.len()).collect();
            by.sort_by(|&a, &b| like[b].total_cmp(&like[a]));
            by.truncate(size - 1);
            let mut take = vec![false; open.len()];
            take[0] = true;
            by.iter().for_each(|&i| take[i] = true);
            out.extend(open.iter().zip(&take).filter(|(_, t)| **t).map(|(i, _)| *i));
            open = open.iter().zip(&take).filter(|(_, t)| !**t).map(|(i, _)| *i).collect();
        }
        out
    }
}

/// The `most` largest of `scores`.
#[must_use]
pub fn largest(scores: &[f32], most: usize) -> Vec<usize> {
    let mut by: Vec<usize> = (0..scores.len()).collect();
    if most < by.len() {
        by.select_nth_unstable_by(most, |&a, &b| scores[b].total_cmp(&scores[a]));
        by.truncate(most);
    }
    by
}

/// Which of the next layer's experts a token will go to, from those it went to
/// in this one: counted on some tokens, asked on others.
pub struct Follows {
    next: usize,
    /// `[this, next]`: tokens that went to both.
    both: Vec<f32>,
    this: Vec<f32>,
    /// The part of the tokens that each of the next layer's experts served.
    share: Vec<f32>,
}

impl Follows {
    /// `this` and `next`: for each token, the experts it went to.
    #[must_use]
    pub fn new(this: &[Vec<usize>], next: &[Vec<usize>], experts: [usize; 2]) -> Self {
        let [a, b] = experts;
        let (mut both, mut count, mut share) = (vec![0.0; a * b], vec![0.0; a], vec![0.0; b]);
        for (p, q) in this.iter().zip(next) {
            q.iter().for_each(|&j| share[j] += 1.0);
            for &i in p {
                count[i] += 1.0;
                q.iter().for_each(|&j| both[i * b + j] += 1.0);
            }
        }
        let rows = f32_from_usize(this.len().max(1));
        share.iter_mut().for_each(|s: &mut f32| *s = (*s + 0.5) / rows);
        Self { next: b, both, this: count, share }
    }

    /// The next layer's experts by how likely a token at `this` ones goes there
    /// (each of `this` taken for itself); by their share alone for none.
    #[must_use]
    pub fn scores(&self, this: &[usize]) -> Vec<f32> {
        /// Tokens' worth of trust in the plain share.
        const TRUST: f32 = 20.0;
        let mut s: Vec<f32> = self.share.iter().map(|p| p.ln()).collect();
        for &i in this {
            for (j, s) in s.iter_mut().enumerate() {
                let p = TRUST.mul_add(self.share[j], self.both[i * self.next + j]) / (self.this[i] + TRUST);
                *s += (p / self.share[j]).ln();
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bell(seed: &mut u64) -> f32 {
        (0..12)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                mummu_num::f32_from_u64(*seed >> 40) / 16_777_216.0
            })
            .sum::<f32>()
            - 6.0
    }

    /// 6 signals; neuron `j` fires signal `j % 6`, the later ones with a
    /// little of their own. Patterns `[400, 24]` and their products.
    fn planted(own: f32) -> (Vec<f32>, Vec<f32>) {
        let mut s = 7u64;
        let mut a = Vec::new();
        for _ in 0..400 {
            let sig: Vec<f32> = (0..6).map(|_| bell(&mut s)).collect();
            for j in 0..24 {
                let sign = if j % 2 == 0 { 1.0 } else { -0.5 };
                a.push(own.mul_add(bell(&mut s), sign * sig[(j / 2) % 6]));
            }
        }
        let mut g = vec![0.0; 24 * 24];
        for row in a.chunks(24) {
            for i in 0..24 {
                for j in 0..24 {
                    g[i * 24 + j] += row[i] * row[j];
                }
            }
        }
        (a, g)
    }

    #[test]
    fn a_core_gives_what_repeats_it() {
        let (a, g) = planted(0.01);
        let out: Vec<f32> = (0..24).map(|i| 1.0 + f32_from_usize(i) / 24.0).collect();
        let core = Core::new(&g, &out, 12);
        let mut first: Vec<usize> = core.order[..6].iter().map(|j| (j / 2) % 6).collect();
        first.sort_unstable();
        assert_eq!(first, [0, 1, 2, 3, 4, 5], "one neuron of each signal");
        for k in [6, 12] {
            let s = core.shares(k);
            let (mut off, mut all) = (0.0, 0.0);
            for row in a.chunks(24) {
                for (j, want) in row.iter().enumerate() {
                    let got: f32 = core.order[..k].iter().enumerate().map(|(i, &c)| row[c] * s[i * 24 + j]).sum();
                    off += (got - want).powi(2);
                    all += want * want;
                }
            }
            assert!(off / all < 1e-3, "a core of {k} misses {}", off / all);
        }
    }

    /// The core's blend is the least-squares one: no other shares, tried by
    /// moving each a little, miss less.
    #[test]
    fn shares_are_the_best_there_are() {
        let (_, g) = planted(0.8);
        let core = Core::new(&g, &[1.0; 24], 5);
        let s = core.shares(5);
        let miss = |v: &[f32], j: usize| {
            let own = (0..5).map(|a| (0..5).map(|b| v[a] * v[b] * g[core.order[a] * 24 + core.order[b]]).sum::<f32>()).sum::<f32>();
            (0..5).map(|a| v[a] * g[core.order[a] * 24 + j]).sum::<f32>().mul_add(-2.0, g[j * 24 + j]) + own
        };
        for j in (0..24).filter(|j| !core.order.contains(j)) {
            let v: Vec<f32> = (0..5).map(|a| s[a * 24 + j]).collect();
            for a in 0..5 {
                for by in [-0.05, 0.05] {
                    let mut w = v.clone();
                    w[a] += by;
                    assert!(miss(&w, j) > miss(&v, j), "neuron {j}, share {a}");
                }
            }
        }
    }

    #[test]
    fn neurons_that_fire_together_share_a_run() {
        let (_, g) = planted(0.1);
        let alike = Alike { n: 24, gram: &g, sums: None };
        let all: Vec<usize> = (0..24).collect();
        for order in [alike.along_tree(&all), alike.by_seed(&all, 4)] {
            let mut every = order.clone();
            every.sort_unstable();
            assert_eq!(every, all, "each neuron once");
            // `by_seed` goes by likeness with its sign: two of each signal's
            // four neurons are upside down.
            for run in order.chunks(4).take(1) {
                assert!(run.iter().filter(|&&j| (j / 2) % 6 == (run[0] / 2) % 6).count() >= 2);
            }
        }
        for run in alike.along_tree(&all).chunks(4) {
            assert!(run.iter().all(|&j| (j / 2) % 6 == (run[0] / 2) % 6), "{run:?}");
        }
    }

    #[test]
    fn neurons_that_never_fire_do_no_harm() {
        let mut g = vec![0.0; 16];
        g[0] = 1.0;
        let core = Core::new(&g, &[1.0; 4], 3);
        assert!(core.shares(3).iter().all(|v| v.is_finite()));
        let mut order = Alike { n: 4, gram: &g, sums: None }.along_tree(&[0, 1, 2, 3]);
        order.sort_unstable();
        assert_eq!(order, [0, 1, 2, 3]);
    }

    #[test]
    fn what_follows_is_learned() {
        // The next layer goes one further, one time in four to 0 instead.
        let this: Vec<Vec<usize>> = (0..400).map(|t| vec![t % 7, 7]).collect();
        let next: Vec<Vec<usize>> = (0..400).map(|t| if t % 4 == 0 { vec![0] } else { vec![t % 7 + 1] }).collect();
        let f = Follows::new(&this, &next, [8, 9]);
        for e in 0..7 {
            assert_eq!(largest(&f.scores(&[e, 7]), 1), [e + 1]);
        }
        assert_eq!(largest(&f.scores(&[]), 1), [0], "with nothing to go by, the commonest");
    }

    #[test]
    fn largest_of_a_few() {
        let mut l = largest(&[0.1, 3.0, -2.0, 2.0], 2);
        l.sort_unstable();
        assert_eq!(l, [1, 3]);
        assert_eq!(largest(&[1.0, 2.0], 5).len(), 2);
    }
}
