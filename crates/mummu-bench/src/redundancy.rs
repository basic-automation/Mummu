//! How many of an expert's neurons could go, before anything is built that
//! removes them. The mathematics is proved in `mummu-prove`,
//! `proofs/33-neuron-splines`; this measures the numbers it asks for.
//!
//! A neuron's firing pattern is `silu(gate·x) · (up·x)` over the tokens its
//! expert served, times the router's weight in each. The expert's output is
//! those patterns times `down`. Removing a neuron and folding it into the
//! survivors `S` changes `down` alone, so everything here follows from three
//! `n x n` tables: the patterns' products on the tokens that are fitted, the
//! same on tokens held out, and the products of the neurons' `down` weights.

use mummu_num::{f64_from_usize, trunc_usize};

/// Added to a table's diagonal, as a part of it: keeps a fit over neurons that
/// repeat each other finite.
const RIDGE: f64 = 1e-6;

/// A square table, row by row.
#[derive(Debug, Clone)]
pub struct Table {
    pub n: usize,
    pub v: Vec<f64>,
}

impl Table {
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self { n, v: vec![0.0; n * n] }
    }

    /// `AᵀA` of `a [rows, n]`.
    ///
    /// # Panics
    /// `a` is not whole rows.
    #[must_use]
    pub fn of_columns(a: &[f32], n: usize) -> Self {
        assert!(a.len().is_multiple_of(n), "whole rows of {n}");
        let mut t = Self::zeros(n);
        for row in a.chunks_exact(n) {
            for (i, &x) in row.iter().enumerate().filter(|(_, x)| **x != 0.0) {
                let x = f64::from(x);
                t.v[i * n + i..(i + 1) * n].iter_mut().zip(&row[i..]).for_each(|(o, &y)| *o += x * f64::from(y));
            }
        }
        for i in 0..n {
            for j in 0..i {
                t.v[i * n + j] = t.v[j * n + i];
            }
        }
        t
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.n + j]
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.v[i * self.n..(i + 1) * self.n]
    }

    fn times(&self, o: &Self) -> Self {
        let n = self.n;
        let mut t = Self::zeros(n);
        for i in 0..n {
            let out = &mut t.v[i * n..(i + 1) * n];
            for (k, &x) in self.row(i).iter().enumerate().filter(|(_, x)| **x != 0.0) {
                out.iter_mut().zip(o.row(k)).for_each(|(o, y)| *o += x * y);
            }
        }
        t
    }

    fn turned(&self) -> Self {
        let mut t = Self::zeros(self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                t.v[j * self.n + i] = self.at(i, j);
            }
        }
        t
    }

    /// The part over `keep`, its diagonal raised by [`RIDGE`].
    fn part(&self, keep: &[usize]) -> Self {
        let mut t = Self::zeros(keep.len());
        let floor = RIDGE * (0..self.n).map(|i| self.at(i, i)).sum::<f64>() / f64_from_usize(self.n);
        for (a, &i) in keep.iter().enumerate() {
            for (b, &j) in keep.iter().enumerate() {
                t.v[a * keep.len() + b] = self.at(i, j);
            }
            t.v[a * keep.len() + a] += RIDGE * self.at(i, i) + RIDGE * floor + f64::MIN_POSITIVE;
        }
        t
    }

    /// The lower factor `L` with `L Lᵀ` this table.
    fn factor(&self) -> Self {
        let n = self.n;
        let mut l = Self::zeros(n);
        for i in 0..n {
            for j in 0..=i {
                let dot: f64 = l.row(i)[..j].iter().zip(&l.row(j)[..j]).map(|(a, b)| a * b).sum();
                let left = self.at(i, j) - dot;
                l.v[i * n + j] = if i == j {
                    left.max(self.at(i, i) * 1e-14).max(f64::MIN_POSITIVE).sqrt()
                } else {
                    left / l.at(j, j)
                };
            }
        }
        l
    }

    /// `L⁻¹ b` in place, `self` a lower factor.
    fn forward(&self, b: &mut [f64]) {
        for i in 0..self.n {
            let dot: f64 = self.row(i)[..i].iter().zip(&b[..i]).map(|(a, b)| a * b).sum();
            b[i] = (b[i] - dot) / self.at(i, i);
        }
    }

    /// The eigenvalues of a symmetric table, largest first: Householder to
    /// three diagonals, then QL steps with shifts.
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<f64> {
        let n = self.n;
        let mut a = self.v.clone();
        let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
        for k in 0..n.saturating_sub(2) {
            let mut v: Vec<f64> = (k + 1..n).map(|i| a[i * n + k]).collect();
            let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let alpha = if v[0] > 0.0 { -size } else { size };
            e[k] = alpha;
            v[0] -= alpha;
            let len = v.iter().map(|x| x * x).sum::<f64>();
            if len <= f64::MIN_POSITIVE {
                continue;
            }
            // What is left, less v pᵀ and p vᵀ: the reflection by v from both sides.
            let half = len / 2.0;
            let mut p: Vec<f64> =
                (0..v.len()).map(|i| a[(k + 1 + i) * n + k + 1..(k + 2 + i) * n].iter().zip(&v).map(|(a, v)| a * v).sum::<f64>() / half).collect();
            let c = p.iter().zip(&v).map(|(p, v)| p * v).sum::<f64>() / len;
            p.iter_mut().zip(&v).for_each(|(p, v)| *p -= c * v);
            for i in 0..v.len() {
                let (vi, pi) = (v[i], p[i]);
                let row = &mut a[(k + 1 + i) * n + k + 1..(k + 2 + i) * n];
                row.iter_mut().zip(v.iter().zip(&p)).for_each(|(a, (v, p))| *a -= vi * p + pi * v);
            }
        }
        for i in 0..n {
            d[i] = a[i * n + i];
        }
        if n >= 2 {
            e[n - 2] = a[(n - 1) * n + n - 2];
        }
        three_diagonals(&mut d, &mut e);
        d.sort_by(|a, b| b.total_cmp(a));
        d
    }
}

/// `d` becomes the eigenvalues of the symmetric table with diagonal `d` and
/// `e[i]` beside `d[i]` and `d[i + 1]`.
fn three_diagonals(d: &mut [f64], e: &mut [f64]) {
    let n = d.len();
    for l in 0..n {
        for _ in 0..60 {
            let m = (l..n.saturating_sub(1)).find(|&m| e[m].abs() <= f64::EPSILON * (d[m].abs() + d[m + 1].abs())).unwrap_or(n - 1);
            if m == l {
                break;
            }
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            let mut g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut whole = true;
            for i in (l..m).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    whole = false;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let r = (d[i] - g).mul_add(s, 2.0 * c * b);
                p = s * r;
                d[i + 1] = g + p;
                g = c.mul_add(r, -b);
            }
            if whole {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

/// One expert, as far as removing neurons goes.
pub struct Expert {
    pub n: usize,
    /// Products of the firing patterns on the fitted tokens.
    pub fit: Table,
    /// The same on the held-out tokens.
    pub held: Table,
    /// Products of the neurons' output weights.
    pub out: Table,
}

/// Which neurons to keep: a way to put them in order, the first to keep first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// Pivoted QR of the patterns, each as long as its output weights make it.
    Qr,
    /// The spline tree: join the neurons by the shortest tree, drop the one
    /// its neighbours there cover best, then join the rest up again.
    Tree,
    /// The same tree, but through a neuron runs one cubic for each two of its
    /// branches, each over two neurons before it and two after: drop the one
    /// that all its cubics together, each scaled freely, cover best.
    Cubics,
    /// The same tree: drop the neuron that all its neighbours together, each
    /// scaled freely, cover best. No curve.
    Fork,
    /// Drop the neuron its best single partner covers best.
    Pair,
    /// Any order (by this seed).
    Random(u64),
}

impl Expert {
    /// `fit` and `held` are firing patterns `[tokens, n]`, `down` the output
    /// weights as a file has them, `[width, n]`.
    #[must_use]
    pub fn new(n: usize, fit: &[f32], held: &[f32], down: &[f32]) -> Self {
        Self { n, fit: Table::of_columns(fit, n), held: Table::of_columns(held, n), out: Table::of_columns(down, n) }
    }

    /// Patterns' products with each neuron as long as its output weights make
    /// it: a neuron's length is what losing it costs.
    fn scaled(&self) -> Table {
        let w: Vec<f64> = (0..self.n).map(|i| self.out.at(i, i).sqrt()).collect();
        let mut t = self.fit.clone();
        for i in 0..self.n {
            for j in 0..self.n {
                t.v[i * self.n + j] *= w[i] * w[j];
            }
        }
        t
    }

    /// Eigenvalues of the output over the tokens of `fired`, largest first.
    fn spectrum(&self, fired: &Table) -> Vec<f64> {
        let l = self.out.part(&(0..self.n).collect::<Vec<_>>()).factor();
        l.turned().times(fired).times(&l).eigenvalues()
    }

    /// Dimensions that hold `part` of the output's energy on the fitted
    /// tokens.
    #[must_use]
    pub fn dimensions(&self, part: f64) -> usize {
        let s = self.spectrum(&self.fit);
        let all: f64 = s.iter().sum();
        let mut left = all;
        s.iter().take_while(|v| { let more = left > (1.0 - part) * all; left -= **v; more }).count()
    }

    /// The least error, as a part of the output, that any `keep` survivors
    /// could leave on the held-out tokens: what lies outside the output's own
    /// first `keep` directions there.
    #[must_use]
    pub fn floors(&self, keep: &[usize]) -> Vec<f64> {
        let s = self.spectrum(&self.held);
        let all: f64 = s.iter().sum();
        keep.iter().map(|&k| (s.iter().skip(k).sum::<f64>() / all).max(0.0)).collect()
    }

    /// For every neuron the part of its pattern that its best single partner
    /// misses, and the part that all the others together miss.
    #[must_use]
    pub fn misses(&self) -> Vec<(f64, f64)> {
        let n = self.n;
        let l = self.fit.part(&(0..n).collect::<Vec<_>>()).factor();
        // The inverse's diagonal: the squared lengths of L⁻¹'s columns.
        let mut inverse = vec![0.0; n];
        for (i, v) in inverse.iter_mut().enumerate() {
            let mut b = vec![0.0; n];
            b[i] = 1.0;
            l.forward(&mut b);
            *v = b.iter().map(|x| x * x).sum::<f64>();
        }
        (0..n)
            .filter(|&i| self.fit.at(i, i) > 0.0)
            .map(|i| {
                let own = self.fit.at(i, i);
                let best = (0..n).filter(|&j| j != i && self.fit.at(j, j) > 0.0).map(|j| self.fit.at(i, j).powi(2) / (own * self.fit.at(j, j))).fold(0.0, f64::max);
                ((1.0 - best).max(0.0), (1.0 / (inverse[i] * own)).clamp(0.0, 1.0))
            })
            .collect()
    }

    /// The leverage of each held-out token `[tokens, n]` on the fitted ones:
    /// how much larger its miss can be than all of theirs, squared.
    #[must_use]
    pub fn leverages(&self, held: &[f32]) -> Vec<f64> {
        let l = self.fit.part(&(0..self.n).collect::<Vec<_>>()).factor();
        held.chunks_exact(self.n)
            .map(|row| {
                let mut b: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
                l.forward(&mut b);
                b.iter().map(|x| x * x).sum()
            })
            .collect()
    }

    /// Keep the neurons `keep`, give each lost one's output weights to them in
    /// the shares that fit best on the fitted tokens, and return the error on
    /// the fitted and on the held-out ones, as parts of the output.
    #[must_use]
    pub fn error(&self, keep: &[usize]) -> (f64, f64) {
        let (n, k) = (self.n, keep.len());
        let l = self.fit.part(keep).factor();
        // L⁻¹ (survivors' products with all), then Lᵀ x = that: the shares.
        let mut c = vec![0.0; k * n];
        for (a, &i) in keep.iter().enumerate() {
            c[a * n..(a + 1) * n].copy_from_slice(self.fit.row(i));
        }
        let less = |c: &mut [f64], to: usize, from: usize, by: f64| {
            let (lo, hi) = c.split_at_mut(to.max(from) * n);
            let (to, from) = if to > from { (&mut hi[..n], &lo[from * n..(from + 1) * n]) } else { (&mut lo[to * n..(to + 1) * n], &hi[..n]) };
            to.iter_mut().zip(from).for_each(|(t, f)| *t -= by * f);
        };
        for a in 0..k {
            for b in 0..a {
                less(&mut c, a, b, l.at(a, b));
            }
            c[a * n..(a + 1) * n].iter_mut().for_each(|x| *x /= l.at(a, a));
        }
        for a in (0..k).rev() {
            for b in a + 1..k {
                less(&mut c, a, b, l.at(b, a));
            }
            c[a * n..(a + 1) * n].iter_mut().for_each(|x| *x /= l.at(a, a));
        }
        // What every pattern loses: itself less its shares of the survivors.
        // A survivor loses nothing.
        let mut lost = Table::zeros(n);
        for i in 0..n {
            lost.v[i * n + i] = 1.0;
        }
        for (a, &i) in keep.iter().enumerate() {
            lost.v[i * n..(i + 1) * n].iter_mut().zip(&c[a * n..(a + 1) * n]).for_each(|(l, c)| *l -= c);
        }
        for &i in keep {
            for j in 0..n {
                lost.v[j * n + i] = 0.0;
            }
        }
        let weigh = lost.times(&self.out).times(&lost.turned());
        let over = |t: &Table| {
            let sum = |a: &Table| a.v.iter().zip(&t.v).map(|(a, b)| a * b).sum::<f64>();
            (sum(&weigh) / sum(&self.out)).max(0.0)
        };
        (over(&self.fit), over(&self.held))
    }

    /// Every neuron, the first to keep first. The first `least` are in no
    /// order by the choices that only drop (all but QR and random): read
    /// no fewer than that many.
    #[must_use]
    pub fn order(&self, by: Choice, least: usize) -> Vec<usize> {
        match by {
            Choice::Qr => qr_order(&self.scaled()),
            Choice::Tree => drop_order(&self.scaled(), least, tree_drop),
            Choice::Cubics => drop_order(&self.scaled(), least, cubics_drop),
            Choice::Fork => drop_order(&self.scaled(), least, fork_drop),
            Choice::Pair => drop_order(&self.scaled(), least, pair_drop),
            Choice::Random(seed) => {
                let mut order: Vec<usize> = (0..self.n).collect();
                let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                for i in (1..self.n).rev() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    order.swap(i, usize::try_from(s % (i as u64 + 1)).expect("below n"));
                }
                order
            }
        }
    }
}

/// Pivoted QR's order, from the products alone: each time the neuron with the
/// most left that the chosen ones do not span.
fn qr_order(t: &Table) -> Vec<usize> {
    let n = t.n;
    let mut left: Vec<f64> = (0..n).map(|i| t.at(i, i)).collect();
    let mut chosen: Vec<usize> = Vec::with_capacity(n);
    let mut open = vec![true; n];
    let mut l: Vec<Vec<f64>> = Vec::with_capacity(n);
    for _ in 0..n {
        let p = (0..n).filter(|&i| open[i]).max_by(|&a, &b| left[a].total_cmp(&left[b])).expect("one is open");
        open[p] = false;
        chosen.push(p);
        let size = left[p].max(f64::MIN_POSITIVE).sqrt();
        let mut col = t.row(p).to_vec();
        for before in &l {
            let by = before[p];
            col.iter_mut().zip(before).for_each(|(c, b)| *c -= by * b);
        }
        // Nothing left to span: what follows is rounding.
        let live = left[p] > t.at(p, p) * 1e-12;
        col.iter_mut().for_each(|c| *c = if live { *c / size } else { 0.0 });
        left.iter_mut().zip(&col).for_each(|(l, c)| *l -= c * c);
        l.push(col);
    }
    chosen
}

/// Drop one neuron at a time by `pick` (a place among those alive) until
/// `least` are left; the dropped ones follow, the last dropped first.
fn drop_order(t: &Table, least: usize, pick: fn(&Table, &[usize]) -> usize) -> Vec<usize> {
    let mut alive: Vec<usize> = (0..t.n).collect();
    let mut gone = Vec::new();
    while alive.len() > least.max(1) {
        let at = pick(t, &alive);
        gone.push(alive.remove(at));
    }
    alive.extend(gone.into_iter().rev());
    alive
}

/// What a neuron's best single partner leaves of it.
fn pair_drop(t: &Table, alive: &[usize]) -> usize {
    let cost = |&i: &usize| {
        let own = t.at(i, i);
        let best = alive.iter().filter(|&&j| j != i && t.at(j, j) > 0.0).map(|&j| t.at(i, j).powi(2) / t.at(j, j)).fold(0.0, f64::max);
        own - best
    };
    let costs: Vec<f64> = alive.iter().map(cost).collect();
    least_of(&costs)
}

fn least_of(costs: &[f64]) -> usize {
    (0..costs.len()).min_by(|&a, &b| costs[a].total_cmp(&costs[b])).expect("one is alive")
}

/// The shortest tree over the neurons `alive`: each one's neighbours.
///
/// Links are as long as what one neuron leaves of the other, `1 - cos²`:
/// neither strength nor sign keeps two apart, as neither keeps one from
/// taking over the other's output weights.
fn shortest_tree(t: &Table, alive: &[usize]) -> Vec<Vec<usize>> {
    let n = alive.len();
    let far = |a: usize, b: usize| 1.0 - cosine(t, alive[a], alive[b]).powi(2);
    let mut near: Vec<(f64, usize)> = (0..n).map(|b| (far(0, b), 0)).collect();
    let mut open = vec![true; n];
    open[0] = false;
    let mut links: Vec<Vec<usize>> = vec![Vec::new(); n];
    for _ in 1..n {
        let j = (0..n).filter(|&j| open[j]).min_by(|&a, &b| near[a].0.total_cmp(&near[b].0)).expect("one is open");
        open[j] = false;
        links[j].push(near[j].1);
        links[near[j].1].push(j);
        for b in (0..n).filter(|&b| open[b]) {
            let d = far(j, b);
            if d < near[b].0 {
                near[b] = (d, j);
            }
        }
    }
    links
}

/// The cosine between two neurons' patterns; none with one that never fires.
fn cosine(t: &Table, i: usize, j: usize) -> f64 {
    let both = t.at(i, i) * t.at(j, j);
    if both > 0.0 { t.at(i, j) / both.sqrt() } else { 0.0 }
}

/// What is left of a pattern of length one after the best mix of others: `h`
/// holds their products with each other, `v` theirs with the pattern. One that
/// the others before it already make adds nothing.
fn left_by(h: &Table, v: &[f64]) -> f64 {
    let mut rows: Vec<(Vec<f64>, f64)> = Vec::with_capacity(h.n);
    let mut left = 1.0;
    for k in 0..h.n {
        let mut row = h.row(k).to_vec();
        let mut with = v[k];
        for (before, b) in &rows {
            let by = before[k];
            row.iter_mut().zip(before).for_each(|(r, x)| *r -= by * x);
            with -= by * b;
        }
        if row[k] > 1e-9 * h.at(k, k) {
            let size = row[k].sqrt();
            row.iter_mut().for_each(|r| *r /= size);
            left -= (with / size).powi(2);
            rows.push((row, with / size));
        }
    }
    left
}

/// Branches of one neuron that are looked at, the nearest first: a hub of
/// hundreds would otherwise have tens of thousands of cubics.
const BRANCHES: usize = 12;

/// `b`'s neighbours in the tree, the nearest first, no more than [`BRANCHES`].
fn branches(t: &Table, alive: &[usize], links: &[Vec<usize>], b: usize) -> Vec<usize> {
    let mut ends = links[b].clone();
    ends.sort_by(|&x, &y| cosine(t, alive[b], alive[y]).abs().total_cmp(&cosine(t, alive[b], alive[x]).abs()));
    ends.truncate(BRANCHES);
    ends
}

/// The neuron that all its neighbours in the tree together cover best.
fn fork_drop(t: &Table, alive: &[usize]) -> usize {
    let links = shortest_tree(t, alive);
    let costs: Vec<f64> = (0..alive.len())
        .map(|b| {
            let ends = branches(t, alive, &links, b);
            let mut h = Table::zeros(ends.len());
            for (x, &a) in ends.iter().enumerate() {
                for (y, &c) in ends.iter().enumerate() {
                    h.v[x * ends.len() + y] = cosine(t, alive[a], alive[c]);
                }
            }
            let v: Vec<f64> = ends.iter().map(|&a| cosine(t, alive[a], alive[b])).collect();
            t.at(alive[b], alive[b]) * left_by(&h, &v)
        })
        .collect();
    least_of(&costs)
}

/// The shares of the four neurons around a removed one in the centripetal
/// Catmull-Rom cubic at its place, from the four steps between the five.
fn cubic_shares(steps: [f64; 4]) -> [f64; 4] {
    let mut at = [0.0; 5];
    for (i, s) in steps.into_iter().enumerate() {
        at[i + 1] = at[i] + s.max(1e-6).sqrt();
    }
    let [t0, t1, t, t2, t3] = at;
    // Each neuron's share is the curve with that one at 1 and the rest at 0.
    std::array::from_fn(|k| {
        let p: [f64; 4] = std::array::from_fn(|i| f64::from(u8::from(i == k)));
        let mix = |a: f64, b: f64, x: f64, y: f64| (y - t).mul_add(a, (t - x) * b) / (y - x);
        let (a, b, c) = (mix(p[0], p[1], t0, t1), mix(p[1], p[2], t1, t2), mix(p[2], p[3], t2, t3));
        mix(mix(a, b, t0, t2), mix(b, c, t1, t3), t1, t2)
    })
}

/// The neuron that the cubics through it together cover best, one for each
/// two of its branches. Past a branch's first neuron a cubic goes to the
/// nearest next; where there is none, straight on. An end has no cubic, only
/// its neighbour.
fn cubics_drop(t: &Table, alive: &[usize]) -> usize {
    let links = shortest_tree(t, alive);
    let cos = |a: usize, b: usize| cosine(t, alive[a], alive[b]);
    // Unit patterns, each turned to its neighbour's side.
    let step = |a: usize, b: usize| 2.0f64.mul_add(-cos(a, b).abs(), 2.0).max(0.0).sqrt();
    let side = |a: usize, b: usize| if cos(a, b) < 0.0 { -1.0 } else { 1.0 };
    let costs: Vec<f64> = (0..alive.len())
        .map(|b| {
            let ends = branches(t, alive, &links, b);
            let next: Vec<Option<usize>> = ends
                .iter()
                .map(|&a| links[a].iter().copied().filter(|&c| c != b).max_by(|&x, &y| cos(a, x).abs().total_cmp(&cos(a, y).abs())))
                .collect();
            let mut curves: Vec<Vec<(usize, f64)>> = Vec::new();
            if let [only] = ends[..] {
                curves.push(vec![(only, 1.0)]);
            }
            for (x, &a) in ends.iter().enumerate() {
                for (y, &c) in ends.iter().enumerate().take(x) {
                    let past = |end: usize, next: Option<usize>| next.map_or_else(|| step(end, b), |n| step(end, n));
                    let [a2, a1, c1, c2] = cubic_shares([past(a, next[x]), step(a, b), step(b, c), past(c, next[y])]);
                    let (sa, sc) = (side(a, b), side(c, b));
                    let mut curve = vec![(a, a1 * sa), (c, c1 * sc)];
                    match next[x] {
                        Some(n) => curve.push((n, a2 * sa * side(a, n))),
                        None => curve.extend([(a, 2.0 * a2 * sa), (c, -a2 * sc)]),
                    }
                    match next[y] {
                        Some(n) => curve.push((n, c2 * sc * side(c, n))),
                        None => curve.extend([(c, 2.0 * c2 * sc), (a, -c2 * sa)]),
                    }
                    curves.push(curve);
                }
            }
            let mut h = Table::zeros(curves.len());
            for (x, p) in curves.iter().enumerate() {
                for (y, q) in curves.iter().enumerate().take(x + 1) {
                    let dot: f64 = p.iter().flat_map(|&(a, u)| q.iter().map(move |&(c, w)| (a, c, u * w))).map(|(a, c, w)| w * cos(a, c)).sum();
                    h.v[x * curves.len() + y] = dot;
                    h.v[y * curves.len() + x] = dot;
                }
            }
            let v: Vec<f64> = curves.iter().map(|p| p.iter().map(|&(a, w)| w * cos(a, b)).sum()).collect();
            t.at(alive[b], alive[b]) * left_by(&h, &v)
        })
        .collect();
    least_of(&costs)
}

/// The neuron that its neighbours in the shortest tree cover best: a middle
/// one by the two of them that leave the least of it, each scaled freely, an
/// end by its only one.
fn tree_drop(t: &Table, alive: &[usize]) -> usize {
    let n = alive.len();
    let g = |a: usize, b: usize| t.at(alive[a], alive[b]);
    let links = shortest_tree(t, alive);
    let cost = |b: usize| {
        let ends = &links[b];
        // Left of `b` by one neighbour, and by two.
        let one = |a: usize| if g(a, a) > 0.0 { g(b, b) - g(a, b).powi(2) / g(a, a) } else { g(b, b) };
        let mut best = ends.iter().map(|&a| one(a)).fold(g(b, b), f64::min);
        for (x, &a) in ends.iter().enumerate() {
            for &c in &ends[..x] {
                // What `a` leaves of `c`, and of `b` in `c`'s direction.
                if g(a, a) <= 0.0 {
                    continue;
                }
                let rest = g(c, c) - g(a, c).powi(2) / g(a, a);
                if rest > 1e-9 * g(c, c) {
                    let along = g(b, c) - g(a, b) * g(a, c) / g(a, a);
                    best = best.min(one(a) - along * along / rest);
                }
            }
        }
        best
    };
    let costs: Vec<f64> = (0..n).map(cost).collect();
    least_of(&costs)
}

/// The value a `part` of the way up the sorted `v`.
///
/// # Panics
/// `v` is empty.
#[must_use]
pub fn quantile(mut v: Vec<f64>, part: f64) -> f64 {
    assert!(!v.is_empty(), "a quantile of nothing");
    v.sort_by(f64::total_cmp);
    v[trunc_usize(part * f64_from_usize(v.len() - 1) + 0.5)]
}

/// `v` rounded to `bits` in runs of 32 that share one scale: the plain form of
/// what a file's block quantization does, and somewhat worse than it.
#[must_use]
pub fn rounded(v: &[f32], bits: u32) -> Vec<f32> {
    let top = f32::from(i16::try_from((1i32 << (bits - 1)) - 1).expect("a few bits"));
    v.chunks(32)
        .flat_map(|run| {
            let scale = run.iter().fold(0f32, |m, x| m.max(x.abs())) / top;
            run.iter().map(move |x| if scale > 0.0 { (x / scale).round() * scale } else { 0.0 })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers spread like a bell, the same every run.
    struct Bell(u64);
    impl Bell {
        fn next(&mut self) -> f32 {
            let mut sum = 0.0;
            for _ in 0..12 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                sum += mummu_num::f32_from_u64(self.0 >> 40) / 16_777_216.0;
            }
            sum - 6.0
        }
        fn many(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    const N: usize = 32;
    const T: usize = 600;

    /// `mix [sources, N]`: every neuron a mix of `sources` hidden signals.
    fn planted(mix: &[f32], seed: u64) -> (Expert, Vec<f32>) {
        let sources = mix.len() / N;
        let mut g = Bell(seed);
        let mut fire = || -> Vec<f32> {
            (0..T)
                .flat_map(|_| {
                    let s = g.many(sources);
                    (0..N).map(|j| s.iter().enumerate().map(|(i, s)| s * mix[i * N + j]).sum()).collect::<Vec<f32>>()
                })
                .collect()
        };
        let (fit, held) = (fire(), fire());
        let down = Bell(seed + 99).many(48 * N);
        (Expert::new(N, &fit, &held, &down), held)
    }

    fn unrelated() -> Vec<f32> {
        (0..N * N).map(|i| if i / N == i % N { 1.0 } else { 0.0 }).collect()
    }

    /// 16 unrelated neurons, and 16 that each mix all of those.
    fn joint() -> Vec<f32> {
        let mut g = Bell(5);
        (0..16 * N).map(|i| if i % N < 16 { f32::from(u8::from(i / N == i % N)) } else { g.next() / 4.0 }).collect()
    }

    /// 16 signals, each fired by two neurons, one of them upside down.
    fn twins() -> Vec<f32> {
        (0..16 * N).map(|i| if i % N == i / N { 1.0 } else if i % N == i / N + 16 { -0.5 } else { 0.0 }).collect()
    }

    #[test]
    fn eigenvalues_of_known_tables() {
        let t = Table { n: 3, v: vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0] };
        let r = 2f64.sqrt();
        for (got, want) in t.eigenvalues().iter().zip([2.0 + r, 2.0, 2.0 - r]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        // Any table: the eigenvalues' sum and sum of squares are its own.
        let t = Table::of_columns(&Bell(3).many(40 * 40), 40);
        let e = t.eigenvalues();
        let (sum, squares) = ((0..40).map(|i| t.at(i, i)).sum::<f64>(), t.v.iter().map(|v| v * v).sum::<f64>());
        assert!((e.iter().sum::<f64>() / sum - 1.0).abs() < 1e-10);
        assert!((e.iter().map(|v| v * v).sum::<f64>() / squares - 1.0).abs() < 1e-10);
        assert!(e.iter().all(|&v| v > -1e-9), "products have no negative direction");
    }

    /// The tables' error is the error: the survivors' new output weights
    /// applied token by token leave the same.
    #[test]
    fn error_is_what_the_tokens_show() {
        let (fit, down) = (Bell(1).many(T * N), Bell(2).many(48 * N));
        let x = Expert::new(N, &fit, &fit, &down);
        // Drop neuron 0 alone, folding by the normal equations worked by hand
        // over one survivor: its share is <0, 1> / <1, 1>.
        let share = x.fit.at(0, 1) / x.fit.at(1, 1);
        let two = Expert::new(2, &pairs(&fit), &pairs(&fit), &pairs(&down));
        let (mut lost, mut all) = (0.0, 0.0);
        for row in fit.chunks(N) {
            for d in down.chunks(N) {
                let (a, b, p, q) = (f64::from(row[0]), f64::from(row[1]), f64::from(d[0]), f64::from(d[1]));
                lost += (b.mul_add(-share, a) * p).powi(2);
                all += a.mul_add(p, b * q).powi(2);
            }
        }
        let (got, held) = two.error(&[1]);
        assert!((got / (lost / all) - 1.0).abs() < 1e-4, "{got} vs {}", lost / all);
        assert!((got - held).abs() < 1e-12, "the same tokens");
    }

    fn pairs(v: &[f32]) -> Vec<f32> {
        v.chunks(N).flat_map(|r| [r[0], r[1]]).collect()
    }

    #[test]
    fn unrelated_neurons_cannot_go() {
        let (x, held) = planted(&unrelated(), 11);
        assert!(x.dimensions(0.995) > 28, "{}", x.dimensions(0.995));
        assert!(x.misses().iter().all(|&(one, all)| one > 0.8 && all > 0.8));
        for by in [Choice::Qr, Choice::Tree, Choice::Cubics, Choice::Fork, Choice::Pair, Choice::Random(1)] {
            assert!(x.error(&x.order(by, 16)[..16]).1 > 0.2, "{by:?}");
        }
        // Leverage sums to n over the fitted tokens; new ones are alike.
        let mean = x.leverages(&held).iter().sum::<f64>() / f64_from_usize(T);
        let want = f64_from_usize(N) / f64_from_usize(T);
        assert!((mean / want - 1.0).abs() < 0.3, "{mean} vs {want}");
    }

    #[test]
    fn twins_are_found_by_every_choice() {
        let (x, _) = planted(&twins(), 12);
        assert_eq!(x.dimensions(0.9999), 16);
        assert!(x.misses().iter().all(|&(one, all)| one < 1e-6 && all < 1e-4));
        for by in [Choice::Qr, Choice::Tree, Choice::Cubics, Choice::Fork, Choice::Pair] {
            assert!(x.error(&x.order(by, 16)[..16]).1 < 1e-6, "{by:?}");
        }
        assert!(x.floors(&[16])[0] < 1e-6);
    }

    /// Redundancy no pair shows (`pairwise_gravity_can_miss_redundancy`).
    #[test]
    fn joint_redundancy_is_seen_by_all_together_only() {
        let (x, _) = planted(&joint(), 13);
        assert_eq!(x.dimensions(0.9999), 16);
        let of = |f: fn(&(f64, f64)) -> f64| quantile(x.misses().iter().map(f).collect(), 0.5);
        assert!(of(|m| m.0) > 0.4, "one partner misses {}", of(|m| m.0));
        assert!(of(|m| m.1) < 1e-3, "all together miss {}", of(|m| m.1));
        assert!(x.error(&x.order(Choice::Qr, 16)[..16]).1 < 1e-6);
    }

    #[test]
    fn no_choice_goes_below_the_floor() {
        for mix in [unrelated(), twins(), joint()] {
            let (x, _) = planted(&mix, 14);
            for (k, floor) in [8, 16, 24].into_iter().zip(x.floors(&[8, 16, 24])) {
                for by in [Choice::Qr, Choice::Tree, Choice::Cubics, Choice::Fork, Choice::Pair, Choice::Random(2)] {
                    let mut order = x.order(by, 8);
                    let e = x.error(&order[..k]).1;
                    assert!(e >= floor - 1e-9, "{by:?} at {k}: {e} below {floor}");
                    order.sort_unstable();
                    assert!(order.iter().copied().eq(0..N), "{by:?} names every neuron once");
                }
            }
        }
    }

    /// Neurons along one bent line: the tree drops middles and keeps the bend.
    #[test]
    fn the_tree_keeps_a_curve() {
        let mix: Vec<f32> = (0..3 * N)
            .map(|i| {
                let t = mummu_num::f32_from_usize(i % N) / mummu_num::f32_from_usize(N - 1) * std::f32::consts::PI;
                [t.cos(), t.sin(), 1.0][i / N]
            })
            .collect();
        let (x, _) = planted(&mix, 15);
        for by in [Choice::Tree, Choice::Cubics, Choice::Fork] {
            assert!(x.error(&x.order(by, 6)[..6]).1 < 1e-6, "{by:?}");
        }
    }

    /// Between even steps the shares are Catmull-Rom's own; whatever the steps,
    /// they add up to one.
    #[test]
    fn shares_of_a_cubic() {
        // Steps whose square roots are 2, 1, 1, 2: the removed one half way.
        for (got, want) in cubic_shares([4.0, 1.0, 1.0, 4.0]).iter().zip([-0.0625, 0.5625, 0.5625, -0.0625]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        assert!((cubic_shares([0.3, 1.2, 0.1, 2.0]).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// What is left after a mix, against numbers worked by hand; a repeat
    /// changes nothing.
    #[test]
    fn left_by_a_mix() {
        let h = Table { n: 3, v: vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0] };
        assert!((left_by(&h, &[0.6, 0.6, 0.6]) - 0.28).abs() < 1e-12);
        assert!((left_by(&Table::zeros(0), &[]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rounding_costs_less_with_more_bits() {
        let v = Bell(4).many(3200);
        let off = |bits| rounded(&v, bits).iter().zip(&v).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>();
        assert!(off(8) < off(4) / 50.0 && off(4) < off(3) && off(3) < off(2));
        assert!(rounded(&[0.0; 5], 4).iter().all(|v| *v == 0.0));
    }
}
