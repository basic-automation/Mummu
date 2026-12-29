//! Which FFN neurons a model can do without, found with splines through the
//! whole model.
//!
//! A neuron's *pattern* is how hard it fires, `act(gate·x) · (up·x)`, on every
//! token of a calibration text. Through the patterns of up to
//! [`Rule::helpers`] others, taken from its [`Rule::alike`] most alike
//! anywhere in the model, runs a curve that gives its own as nearly as it can.
//! What the curve fails to give, judged on tokens it was not fitted on and
//! weighed by how much of its group's output is the neuron's, is what losing
//! the neuron costs. The cheapest go, for as long as each group (a layer)
//! keeps [`Rule::hold`] of its output; and when a neuron goes that curves ran
//! through, those are fitted anew, to the original patterns.
//!
//! Nothing here knows what a group is: a dense layer's neurons are one, and so
//! would a routed expert's be, its pattern nothing on the tokens it is not
//! given.

use std::time::Instant;

use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use half::f16;
use half::slice::HalfFloatSliceExt;
use mummu_num::f32_from_usize;
use rayon::prelude::*;

/// No neuron.
pub const NONE: u32 = u32::MAX;
/// A helper of which the ones before it leave less than this is not taken.
const REPEATS: f32 = 1e-3;
/// The search is over when a turn takes fewer than this part of those left.
const TOO_FEW: f64 = 0.002;
/// Those most alike are looked up anew when this part of all has gone since.
const REDRAW: f64 = 0.1;

fn at(i: u32) -> usize {
    usize::try_from(i).expect("an index fits")
}

fn id(i: usize) -> u32 {
    u32::try_from(i).expect("fewer than four thousand million neurons")
}

/// Every neuron's pattern, on the tokens curves are fitted on and on those
/// they are judged on.
///
/// Both are scaled by the same number, that which makes the fitted ones one on
/// average (squared), and kept in half precision.
pub struct Patterns {
    n: usize,
    /// `[n, fitted tokens]`.
    fit: Vec<f16>,
    /// `[n, held-out tokens]`.
    held: Vec<f16>,
    /// The lengths of the fitted patterns before they were scaled.
    long: Vec<f32>,
}

impl Patterns {
    /// Of `fit [n, tokens]` and `held [n, other tokens]`.
    ///
    /// # Panics
    /// Either is not `n` whole rows.
    #[must_use]
    pub fn new(n: usize, mut fit: Vec<f16>, mut held: Vec<f16>) -> Self {
        assert!(n > 0 && !fit.is_empty() && fit.len().is_multiple_of(n) && held.len().is_multiple_of(n), "whole rows of {n} neurons");
        let (t, u) = (fit.len() / n, held.len() / n);
        let root = f32_from_usize(t).sqrt();
        let scale = |row: &mut [f16], long: f32| row.iter_mut().for_each(|v| *v = f16::from_f32(v.to_f32() / long * root));
        let long: Vec<f32> = fit
            .par_chunks_mut(t)
            .map(|row| {
                let long = row.iter().map(|v| v.to_f32().powi(2)).sum::<f32>().sqrt().max(1e-12);
                scale(row, long);
                long
            })
            .collect();
        held.par_chunks_mut(u.max(1)).zip(&long).for_each(|(row, &long)| scale(row, long));
        Self { n, fit, held, long }
    }

    /// Of patterns that are scaled already, `long` as they were before.
    ///
    /// # Panics
    /// The sizes do not go together.
    #[must_use]
    pub fn scaled(fit: Vec<f16>, held: Vec<f16>, long: Vec<f32>) -> Self {
        let n = long.len();
        assert!(n > 0 && !fit.is_empty() && fit.len().is_multiple_of(n) && held.len().is_multiple_of(n), "whole rows of {n} neurons");
        Self { n, fit, held, long }
    }

    /// How many neurons.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.n
    }

    /// How many tokens curves are fitted on.
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.fit.len() / self.n
    }

    /// The length of neuron `i`'s pattern, before it was scaled.
    #[must_use]
    pub fn length(&self, i: usize) -> f32 {
        self.long[i]
    }

    /// How hard neuron `i` fires on a usual token.
    #[must_use]
    pub fn usual(&self, i: usize) -> f32 {
        self.long[i] / f32_from_usize(self.tokens()).sqrt()
    }

    fn fitted(&self, i: u32) -> &[f16] {
        let t = self.tokens();
        &self.fit[at(i) * t..][..t]
    }

    fn judged(&self, i: u32) -> &[f16] {
        let u = self.held.len() / self.n;
        &self.held[at(i) * u..][..u]
    }
}

/// What the search is told of the neurons beside their patterns.
pub struct Neurons<'a> {
    /// The group of each: what is held as a whole.
    pub group: &'a [u32],
    /// Its part of its group's output, squared.
    pub weigh: &'a [f32],
    /// Never taken.
    pub stays: &'a [bool],
    /// No curve runs through one of these.
    pub never: &'a [bool],
}

/// How far the search goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// The part of its output that each group keeps.
    pub hold: f32,
    /// The most neurons one curve runs through.
    pub helpers: usize,
    /// How many of those most alike it chooses them from.
    pub alike: usize,
    /// When to stop with what there is.
    pub until: Option<Instant>,
}

impl Rule {
    /// The rule as it was measured, for groups that keep `hold`.
    #[must_use]
    pub const fn holding(hold: f32) -> Self {
        Self { hold, helpers: 16, alike: 64, until: None }
    }
}

/// One turn of the search.
#[derive(Debug, Clone, Copy)]
pub struct Turn {
    pub turn: usize,
    /// How many went in it.
    pub went: usize,
    /// How many are gone.
    pub gone: usize,
}

/// What the search found.
pub struct Picked {
    pub alive: Vec<bool>,
    /// `[n, alike]`: whom a gone neuron's curve may run through, or [`NONE`].
    pub near: Vec<u32>,
    /// `[n, alike]`: and how much of each it takes, of the patterns as scaled.
    pub shares: Vec<f32>,
    /// The part of each gone neuron's pattern its curve gives, on the tokens
    /// it was not fitted on. One that no curve gives anything of is at 0: it
    /// went because it gives next to nothing itself.
    pub kept: Vec<f32>,
    /// The gone ones in the order they went: the first of them are what a
    /// milder choice takes. One that was brought back is not among them.
    pub order: Vec<u32>,
    /// The search ended by itself, not because of [`Rule::until`].
    pub finished: bool,
}

impl Picked {
    #[must_use]
    pub fn gone(&self) -> usize {
        self.alive.iter().filter(|a| !**a).count()
    }

    /// The most that any group loses, as a part of its output.
    #[must_use]
    pub fn worst(&self, all: &Neurons<'_>) -> f32 {
        lost(all, &self.alive, &self.kept).into_iter().fold(0.0, f32::max)
    }
}

/// Who fires most like whom.
pub trait Alike {
    /// For each of `these` the `m` of `among` whose patterns are most like
    /// its own, either way round, the nearest first; itself left out, and
    /// [`NONE`] where there are no more. Both are in ascending order.
    fn nearest(&mut self, p: &Patterns, these: &[u32], among: &[u32], m: usize) -> Vec<u32>;
}

/// The best so far of one neuron.
struct Best {
    of: Vec<(f32, u32)>,
    most: usize,
}

impl Best {
    const fn new(most: usize) -> Self {
        Self { of: Vec::new(), most }
    }

    /// `products` of neuron `own` with those `who`.
    fn see(&mut self, own: u32, products: &[f32], who: &[u32]) {
        const LOOK: usize = 32;
        for (some, who) in products.chunks(LOOK).zip(who.chunks(LOOK)) {
            let bar = if self.of.len() < self.most { -1.0 } else { self.bar() };
            // Hardly any chunk has one, later on.
            if !some.iter().fold(false, |any, v| any | (v.abs() > bar)) {
                continue;
            }
            for (&v, &j) in some.iter().zip(who) {
                if j != own && (self.of.len() < self.most || v.abs() > self.bar()) {
                    let place = self.of.partition_point(|(b, _)| *b >= v.abs());
                    self.of.insert(place, (v.abs(), j));
                    self.of.truncate(self.most);
                }
            }
        }
    }

    fn bar(&self) -> f32 {
        self.of.last().map_or(-1.0, |b| b.0)
    }

    fn row(self) -> impl Iterator<Item = u32> {
        let most = self.most;
        self.of.into_iter().map(|b| b.1).chain(std::iter::repeat(NONE)).take(most)
    }
}

/// `a [m, t] · bᵀ`, `b [n, t]`: `[m, n]`.
fn products(a: &[f32], b: &[f32], t: usize, out: &mut [f32]) {
    let (m, n) = (a.len() / t, b.len() / t);
    assert!(a.len() == m * t && b.len() == n * t && out.len() == m * n, "whole rows");
    let step = |n: usize| isize::try_from(n).expect("a stride");
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: the three slices are as long as the shapes say, checked above,
    // and `out` is borrowed for this call alone.
    unsafe {
        gemm::gemm(m, n, t, out.as_mut_ptr(), 1, step(n), false, a.as_ptr(), 1, step(t), b.as_ptr(), step(t), 1, 0.0, 1.0, false, false, false, gemm::Parallelism::None);
    }
}

/// [`Alike`] on the processor.
pub struct Host;

impl Alike for Host {
    fn nearest(&mut self, p: &Patterns, these: &[u32], among: &[u32], m: usize) -> Vec<u32> {
        const ROWS: usize = 256;
        const COLS: usize = 1024;
        let t = p.tokens();
        let floats = |ids: &[u32], to: &mut Vec<f32>| {
            to.resize(ids.len() * t, 0.0);
            to.chunks_exact_mut(t).zip(ids).for_each(|(row, &i)| p.fitted(i).convert_to_f32_slice(row));
        };
        these
            .par_chunks(ROWS)
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(y, x, c), part| {
                    floats(part, y);
                    let mut best: Vec<Best> = part.iter().map(|_| Best::new(m)).collect();
                    for some in among.chunks(COLS) {
                        floats(some, x);
                        c.resize(part.len() * some.len(), 0.0);
                        products(y, x, t, c);
                        for ((b, &own), row) in best.iter_mut().zip(part).zip(c.chunks_exact(some.len())) {
                            b.see(own, row, some);
                        }
                    }
                    best.into_iter().flat_map(Best::row).collect::<Vec<u32>>()
                },
            )
            .flatten_iter()
            .collect()
    }
}

/// [`Alike`] on an accelerator, which holds the fitted patterns meanwhile, in
/// half precision.
pub struct Card {
    device: Device,
    /// [`Self::HELD`] neurons each: some devices take no larger a tensor.
    parts: Vec<Tensor<2>>,
}

impl Card {
    const HELD: usize = 16_384;
    const ROWS: usize = 2048;

    #[must_use]
    pub fn new(p: &Patterns, device: &Device) -> Self {
        let t = p.tokens();
        let part = |v: &[f16]| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [v.len() / t, t]), (device, DType::F16));
        Self { device: device.clone(), parts: p.fit.chunks(Self::HELD * t).map(part).collect() }
    }

    /// `ids` cut where a part ends, and after `most`.
    fn cut(ids: &[u32], most: usize) -> impl Iterator<Item = &[u32]> {
        ids.chunk_by(|a, b| at(*a) / Self::HELD == at(*b) / Self::HELD).flat_map(move |same| same.chunks(most))
    }

    /// The patterns of `ids`, all of one part, in single precision.
    fn rows(&self, ids: &[u32]) -> Tensor<2> {
        let part = at(ids[0]) / Self::HELD;
        let held = &self.parts[part];
        let whole = held.dims()[0] == ids.len();
        let rows = if whole {
            held.clone()
        } else {
            let v: Vec<i32> = ids.iter().map(|&i| i32::try_from(at(i) - part * Self::HELD).expect("a row")).collect();
            held.clone().select(0, Tensor::<1, Int>::from_data(TensorData::new(v, [ids.len()]), (&self.device, crate::backend::int_dtype(&self.device))))
        };
        rows.cast(DType::F32)
    }
}

impl Alike for Card {
    fn nearest(&mut self, _: &Patterns, these: &[u32], among: &[u32], m: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(these.len() * m);
        for part in Self::cut(these, Self::ROWS) {
            let y = self.rows(part);
            let mut best: Vec<Best> = part.iter().map(|_| Best::new(m)).collect();
            for some in Self::cut(among, Self::HELD) {
                let c = y.clone().matmul(self.rows(some).transpose());
                let c = c.into_data().try_into_vec::<f32>().expect("products read back");
                best.par_iter_mut().zip(part).zip(c.par_chunks_exact(some.len())).for_each(|((b, &own), row)| b.see(own, row, some));
            }
            out.extend(best.into_iter().flat_map(Best::row));
        }
        out
    }
}

/// The curve for a pattern through up to `k` others, each the one that adds
/// most to those before it: how much it takes of each, by least squares.
/// `g` holds the products of all of them with each other, `[m + 1, m + 1]`,
/// the pattern itself before the `m` others.
fn curve(g: &[f32], m: usize, k: usize) -> Vec<f32> {
    let own = |j: usize| g[(j + 1) * (m + 1) + j + 1];
    let mut left: Vec<f32> = (0..m).map(own).collect();
    let mut with: Vec<f32> = g[1..=m].to_vec();
    let mut open: Vec<bool> = left.iter().map(|&l| l > 0.0).collect();
    // The rows of the factor, what each gives of the pattern, and whose it is.
    let (mut rows, mut along, mut picks): (Vec<Vec<f32>>, Vec<f32>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..k.min(m) {
        let gain = |j: usize| if open[j] && left[j] > REPEATS * own(j) { with[j].powi(2) / left[j].max(1e-12) } else { 0.0 };
        let Some((p, most)) = (0..m).map(|j| (j, gain(j))).reduce(|a, b| if b.1 > a.1 { b } else { a }) else { break };
        if most <= 0.0 {
            break;
        }
        let size = left[p].max(1e-12).sqrt();
        let mut row = g[(p + 1) * (m + 1) + 1..][..m].to_vec();
        for r in &rows {
            let by = r[p];
            row.iter_mut().zip(r).for_each(|(a, b)| *a -= by * b);
        }
        row.iter_mut().for_each(|a| *a /= size);
        let q = with[p] / size;
        with.iter_mut().zip(&row).for_each(|(w, r)| *w -= q * r);
        left.iter_mut().zip(&row).for_each(|(l, r)| *l = r.mul_add(-r, *l).max(0.0));
        open[p] = false;
        rows.push(row);
        along.push(q);
        picks.push(p);
    }
    let mut shares = vec![0f32; m];
    for a in (0..picks.len()).rev() {
        let after: f32 = (a + 1..picks.len()).map(|b| rows[a][picks[b]] * shares[picks[b]]).sum();
        shares[picks[a]] = (along[a] - after) / rows[a][picks[a]];
    }
    shares
}

/// Curves for `these`, each through those of its row of `near [these, m]` that
/// `may` be used: the shares, `[these, m]`, and the part of each pattern they
/// give on the held-out tokens.
fn curves(p: &Patterns, these: &[u32], near: &[u32], may: &[bool], m: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    let t = p.tokens();
    let made: Vec<(Vec<f32>, f32)> = these
        .par_iter()
        .zip(near.par_chunks_exact(m))
        .map_init(
            || (Vec::new(), Vec::new()),
            |(x, g), (&i, near)| {
                let through: Vec<(usize, u32)> = near.iter().copied().enumerate().filter(|&(_, j)| j != NONE && may[at(j)]).collect();
                assert!(through.iter().all(|&(_, j)| j != i), "a neuron on its own curve");
                let rows = through.len() + 1;
                x.resize(rows * t, 0.0);
                x.chunks_exact_mut(t).zip(std::iter::once(i).chain(through.iter().map(|h| h.1))).for_each(|(row, j)| p.fitted(j).convert_to_f32_slice(row));
                g.resize(rows * rows, 0.0);
                products(x, x, t, g);
                let some = curve(g, rows - 1, k);
                let mut off: Vec<f32> = p.judged(i).to_f32_vec();
                let own: f32 = off.iter().map(|v| v * v).sum();
                let mut shares = vec![0f32; m];
                for (&(place, j), &w) in through.iter().zip(&some).filter(|(_, w)| **w != 0.0) {
                    shares[place] = w;
                    off.iter_mut().zip(p.judged(j)).for_each(|(o, v)| *o -= w * v.to_f32());
                }
                let held = if own > 0.0 { 1.0 - off.iter().map(|v| v * v).sum::<f32>() / own.max(1e-12) } else { 0.0 };
                (shares, held)
            },
        )
        .collect();
    let held = made.iter().map(|c| c.1).collect();
    (made.into_iter().flat_map(|c| c.0).collect(), held)
}

/// What each group loses, as a part of its output.
fn lost(all: &Neurons<'_>, alive: &[bool], kept: &[f32]) -> Vec<f32> {
    let mut lost = vec![0f32; all.group.iter().max().map_or(0, |&g| at(g) + 1)];
    for i in (0..alive.len()).filter(|&i| !alive[i]) {
        lost[at(all.group[i])] += (1.0 - kept[i]) * all.weigh[i];
    }
    lost
}

/// The state of the search.
struct Search<'a> {
    p: &'a Patterns,
    all: &'a Neurons<'a>,
    rule: Rule,
    alive: Vec<bool>,
    /// Never taken, or brought back.
    stays: Vec<bool>,
    near: Vec<u32>,
    shares: Vec<f32>,
    kept: Vec<f32>,
    order: Vec<u32>,
}

impl Search<'_> {
    fn ids(&self, f: impl Fn(usize) -> bool) -> Vec<u32> {
        (0..self.p.n).filter(|&i| f(i)).map(id).collect()
    }

    /// Whom a curve may run through.
    fn through(&self) -> Vec<bool> {
        self.alive.iter().zip(self.all.never).map(|(a, n)| *a && !n).collect()
    }

    fn row(&self, i: u32) -> std::ops::Range<usize> {
        at(i) * self.rule.alike..(at(i) + 1) * self.rule.alike
    }

    /// Whom the curve of `i` runs through.
    fn uses(&self, i: u32) -> impl Iterator<Item = u32> {
        let r = self.row(i);
        self.near[r.clone()].iter().zip(&self.shares[r]).filter(|(_, w)| **w != 0.0).map(|(j, _)| *j)
    }

    fn broken(&self, i: u32) -> bool {
        self.uses(i).any(|j| !self.alive[at(j)])
    }

    /// One turn: the cheapest go. How many did.
    fn turn(&mut self, alike: &mut dyn Alike) -> usize {
        let (n, m, k) = (self.p.n, self.rule.alike, self.rule.helpers);
        let may = self.ids(|i| self.alive[i] && !self.stays[i]);
        let near: Vec<u32> = may.iter().flat_map(|&i| self.near[self.row(i)].iter().copied()).collect();
        let (shares, held) = curves(self.p, &may, &near, &self.through(), m, k);
        // A curve worse than none is none.
        let held: Vec<f32> = held.into_iter().map(|h| h.max(0.0)).collect();
        let cost: Vec<f32> = may.iter().zip(&held).map(|(&i, h)| (1.0 - h) * self.all.weigh[at(i)]).collect();
        // No more than a third of what a group has left in one turn: the
        // curves are drawn anew before the rest.
        let give = 1.0 - self.rule.hold;
        let mut room: Vec<f32> = lost(self.all, &self.alive, &self.kept)
            .into_iter()
            .map(|spent| (give - spent).max(0.0))
            .map(|room| if room > 0.1 * give { room / 3.0 } else { room })
            .collect();
        let mut order: Vec<usize> = (0..may.len()).collect();
        order.sort_by(|&a, &b| cost[a].total_cmp(&cost[b]));
        // One that another going now leans on stays this turn.
        let (mut go, mut lean) = (vec![false; n], vec![false; n]);
        let mut leave: Vec<usize> = Vec::new();
        for c in order {
            if leave.len() >= (n / 40).max(64) {
                break;
            }
            let (i, group) = (at(may[c]), at(self.all.group[at(may[c])]));
            let uses = || near[c * m..][..m].iter().zip(&shares[c * m..][..m]).filter(|(_, w)| **w != 0.0 && held[c] > 0.0).map(|(j, _)| at(*j));
            if lean[i] || uses().any(|j| go[j]) || cost[c] > room[group] {
                continue;
            }
            room[group] -= cost[c];
            go[i] = true;
            uses().for_each(|j| lean[j] = true);
            leave.push(c);
        }
        let before = self.alive.clone();
        for &c in &leave {
            let r = self.row(may[c]);
            if held[c] > 0.0 {
                self.shares[r].copy_from_slice(&shares[c * m..][..m]);
            } else {
                self.shares[r].fill(0.0);
            }
            self.kept[at(may[c])] = held[c];
            self.alive[at(may[c])] = false;
            self.order.push(may[c]);
        }
        if !leave.is_empty() {
            self.mend(&before, alike);
            let alive = &self.alive;
            self.order.retain(|&i| !alive[at(i)]);
        }
        before.iter().zip(&self.alive).filter(|(b, a)| **b && !**a).count()
    }

    /// Curves that ran through one that went: fitted anew to their original,
    /// or that one stays after all.
    fn mend(&mut self, before: &[bool], alike: &mut dyn Alike) {
        let m = self.rule.alike;
        // Ends: every round but the last brings one back at least.
        loop {
            let old: Vec<u32> = self.ids(|i| !before[i]).into_iter().filter(|&i| self.broken(i)).collect();
            if old.is_empty() {
                break;
            }
            let through = self.through();
            let fresh = alike.nearest(self.p, &old, &self.ids(|i| through[i]), m);
            let (shares, held) = curves(self.p, &old, &fresh, &through, m, self.rule.helpers);
            let good: Vec<bool> = old.iter().zip(&held).map(|(&i, &h)| h >= 0.9 * self.kept[at(i)]).collect();
            let back: std::collections::BTreeSet<u32> = old.iter().zip(&good).filter(|(_, g)| !**g).flat_map(|(&i, _)| self.uses(i).filter(|&j| !self.alive[at(j)])).collect();
            if back.is_empty() {
                for (c, &i) in old.iter().enumerate() {
                    let r = self.row(i);
                    self.near[r.clone()].copy_from_slice(&fresh[c * m..][..m]);
                    self.shares[r].copy_from_slice(&shares[c * m..][..m]);
                    self.kept[at(i)] = held[c];
                }
                break;
            }
            for i in back {
                let r = self.row(i);
                self.shares[r].fill(0.0);
                (self.alive[at(i)], self.stays[at(i)], self.kept[at(i)]) = (true, true, 1.0);
            }
        }
        assert!(self.ids(|i| !self.alive[i]).into_iter().all(|i| !self.broken(i)), "a curve runs through one that went");
    }
}

/// Which of `all` go under `rule`, and the curve of each that does. `say` is
/// told after every turn.
///
/// # Panics
/// `all` is not one entry for each of `p`'s neurons.
pub fn pick(p: &Patterns, all: &Neurons<'_>, rule: Rule, alike: &mut dyn Alike, mut say: impl FnMut(Turn)) -> Picked {
    let (n, m) = (p.n, rule.alike);
    assert!([all.group.len(), all.weigh.len(), all.stays.len(), all.never.len()] == [n; 4], "one entry a neuron");
    let mut s = Search { p, all, rule, alive: vec![true; n], stays: all.stays.to_vec(), near: vec![NONE; n * m], shares: vec![0.0; n * m], kept: vec![1.0; n], order: Vec::new() };
    let (mut gone, mut drawn) = (0, None);
    let part = |a: usize, b: usize| mummu_num::f64_from_usize(a) / mummu_num::f64_from_usize(b.max(1));
    let mut finished = false;
    for turn in 0.. {
        if rule.until.is_some_and(|t| Instant::now() >= t) {
            break;
        }
        if drawn.is_none_or(|at| part(gone - at, n) > REDRAW) {
            let (may, through) = (s.ids(|i| s.alive[i] && !s.stays[i]), s.through());
            let near = alike.nearest(p, &may, &s.ids(|i| through[i]), m);
            for (&i, near) in may.iter().zip(near.chunks_exact(m)) {
                let r = s.row(i);
                s.near[r].copy_from_slice(near);
            }
            drawn = Some(gone);
        }
        let went = s.turn(alike);
        gone += went;
        if went > 0 {
            say(Turn { turn, went, gone });
        }
        if went == 0 || part(went, n - gone + went) < TOO_FEW {
            finished = true;
            break;
        }
    }
    Picked { alive: s.alive, near: s.near, shares: s.shares, kept: s.kept, order: s.order, finished }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that look drawn from a bell curve.
    struct Bell(u64);
    impl Bell {
        fn one(&mut self) -> f32 {
            let sum: f32 = (0..12)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    mummu_num::f32_from_u64(self.0 >> 40) / mummu_num::f32_from_u64(1 << 24)
                })
                .sum();
            sum - 6.0
        }
        fn row(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.one()).collect()
        }
    }

    const FIT: usize = 1100;
    const ALL: usize = 1500;

    fn patterns(rows: &[Vec<f32>]) -> Patterns {
        let half = |r: std::ops::Range<usize>| rows.iter().flat_map(|v| v[r.clone()].iter().map(|&x| f16::from_f32(x))).collect();
        Patterns::new(rows.len(), half(0..FIT), half(FIT..ALL))
    }

    /// 150 mixes of 12 patterns, then 20 that nothing makes, all of any length.
    fn planted() -> Vec<Vec<f32>> {
        let mut b = Bell(7);
        let base: Vec<Vec<f32>> = (0..12).map(|_| b.row(ALL)).collect();
        (0..170)
            .map(|i| {
                let mut row = b.row(ALL);
                if i < 150 {
                    row.iter_mut().for_each(|v| *v *= 0.05);
                    for of in &base {
                        let by = b.one();
                        row.iter_mut().zip(of).for_each(|(v, o)| *v += by * o);
                    }
                }
                let long = 0.1 + b.one().abs();
                row.iter().map(|v| v * long).collect()
            })
            .collect()
    }

    fn weighed(raw: &[f32], group: &[u32]) -> Vec<f32> {
        let mut sums = vec![0f32; 1 + group.iter().max().map_or(0, |&g| at(g))];
        raw.iter().zip(group).for_each(|(w, &g)| sums[at(g)] += w);
        raw.iter().zip(group).map(|(w, &g)| w / sums[at(g)]).collect()
    }

    /// Every curve of a gone neuron runs through neurons that are there, that
    /// may be used, and gives what it says it gives.
    fn sound(p: &Patterns, all: &Neurons<'_>, m: usize, got: &Picked) {
        for i in (0..p.count()).filter(|&i| !got.alive[i]) {
            assert!(!all.stays[i], "{i} was to stay");
            let mut off = p.judged(id(i)).to_f32_vec();
            let own: f32 = off.iter().map(|v| v * v).sum();
            for (&j, &w) in got.near[i * m..][..m].iter().zip(&got.shares[i * m..][..m]).filter(|(_, w)| **w != 0.0) {
                assert!(got.alive[at(j)] && !all.never[at(j)] && at(j) != i, "{i} through {j}");
                off.iter_mut().zip(p.judged(j)).for_each(|(o, v)| *o -= w * v.to_f32());
            }
            let held = 1.0 - off.iter().map(|v| v * v).sum::<f32>() / own;
            assert!((held - got.kept[i]).abs() < 1e-3, "{i}: {held} and not {}", got.kept[i]);
        }
    }

    /// Greedy picks and their shares are what least squares gives on the picks.
    #[test]
    fn a_curve_is_the_best_there_is_through_its_neurons() {
        let rows = planted();
        let (m, t) = (40, FIT);
        let x: Vec<f32> = std::iter::once(&rows[100]).chain(&rows[..m]).flat_map(|r| r[..t].iter().copied()).collect();
        let mut g = vec![0f32; (m + 1) * (m + 1)];
        products(&x, &x, t, &mut g);
        let shares = curve(&g, m, 12);
        assert_eq!(shares.iter().filter(|w| **w != 0.0).count(), 12);
        // The best there is leaves nothing along any it runs through.
        let mut off = rows[100][..t].to_vec();
        for (r, w) in rows.iter().zip(&shares) {
            off.iter_mut().zip(r).for_each(|(o, v)| *o -= w * v);
        }
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let long = |a: &[f32]| dot(a, a).sqrt();
        for (r, _) in rows.iter().zip(&shares).filter(|(_, w)| **w != 0.0) {
            assert!((dot(&off, &r[..t]) / (long(&rows[100][..t]) * long(&r[..t]))).abs() < 1e-3);
        }
        assert!(long(&off) < 0.1 * long(&rows[100][..t]), "twelve make a mix of twelve");
    }

    #[test]
    fn the_nearest_are_the_nearest() {
        let p = patterns(&planted());
        let among: Vec<u32> = (0..170).filter(|i| i % 3 != 0).collect();
        let these = [1, 3, 160];
        let got = Host.nearest(&p, &these, &among, 5);
        for (i, got) in these.iter().zip(got.chunks(5)) {
            let like = |j: u32| p.fitted(*i).iter().zip(p.fitted(j)).map(|(a, b)| a.to_f32() * b.to_f32()).sum::<f32>().abs();
            let mut want: Vec<u32> = among.iter().copied().filter(|j| j != i).collect();
            want.sort_by(|&a, &b| like(b).total_cmp(&like(a)));
            assert_eq!(got, &want[..5]);
        }
        assert_eq!(Host.nearest(&p, &[2], &[1, 2, 4], 5)[2..], [NONE; 3], "there are only two others");
        let on = Card::new(&p, &crate::backend::cpu_device()).nearest(&p, &these, &among, 5);
        assert_eq!(on, Host.nearest(&p, &these, &among, 5), "and on a device");
    }

    /// Two groups; what others make goes, what nothing makes goes only when it
    /// gives next to nothing.
    #[test]
    fn what_others_make_goes_and_what_nothing_makes_stays() {
        let p = patterns(&planted());
        let group: Vec<u32> = (0..170).map(|i| i / 85).collect();
        let raw: Vec<f32> = (0..170u8).map(|i| if i < 160 { 1.0 } else { 1e-4 }).collect();
        let weigh = weighed(&raw, &group);
        let stays: Vec<bool> = (0..170).map(|i| i == 3).collect();
        let never: Vec<bool> = (0..170).map(|i| i == 5 || i == 60).collect();
        let all = Neurons { group: &group, weigh: &weigh, stays: &stays, never: &never };
        let rule = Rule::holding(0.98);
        let mut told = 0;
        let got = pick(&p, &all, rule, &mut Host, |t| told = t.gone);
        sound(&p, &all, rule.alike, &got);
        assert!(got.finished && told == got.gone());
        assert!(got.alive[3], "the one that must stay does");
        assert!(got.alive[150..160].iter().all(|a| *a), "what nothing makes stays");
        assert!(got.alive[160..].iter().filter(|a| !**a).count() >= 8, "unless it gives next to nothing");
        assert!(got.gone() >= 90, "{} gone", got.gone());
        assert!(got.worst(&all) <= 0.023, "{}", got.worst(&all));
        let mut order = got.order.clone();
        order.sort_unstable();
        assert_eq!(order, (0..170).filter(|&i| !got.alive[at(i)]).collect::<Vec<_>>(), "the order is of all that went, once each");
        assert!(got.order.iter().take(8).any(|&i| i >= 160), "the cheapest first");
    }

    /// Three patterns and their copies: one of each is all that is needed.
    #[test]
    fn copies_go_and_one_of_each_stays() {
        let mut b = Bell(3);
        let base: Vec<Vec<f32>> = (0..3).map(|_| b.row(ALL)).collect();
        // Louder and quieter, and the wrong way round.
        let rows: Vec<Vec<f32>> = (0..12u8).map(|i| base[usize::from(i % 3)].iter().map(|v| v * (f32::from(i) - 5.5)).collect()).collect();
        let p = patterns(&rows);
        let (group, no) = (vec![0u32; 12], vec![false; 12]);
        let weigh = vec![1.0 / 12.0; 12];
        let got = pick(&p, &Neurons { group: &group, weigh: &weigh, stays: &no, never: &no }, Rule::holding(0.95), &mut Host, |_| {});
        for of in 0..3 {
            assert_eq!((0..12).filter(|i| i % 3 == of && got.alive[*i]).count(), 1, "pattern {of}");
        }
    }

    /// Neurons that never fire do no harm, and are the first to go.
    #[test]
    fn one_that_never_fires_goes() {
        let mut rows = planted();
        rows.truncate(20);
        rows[4].fill(0.0);
        let p = patterns(&rows);
        let (group, no) = (vec![0u32; 20], vec![false; 20]);
        let raw: Vec<f32> = rows.iter().map(|r| r.iter().map(|v| v * v).sum()).collect();
        let weigh = weighed(&raw, &group);
        let got = pick(&p, &Neurons { group: &group, weigh: &weigh, stays: &no, never: &no }, Rule::holding(0.9999), &mut Host, |_| {});
        assert!(!got.alive[4]);
        assert!(got.shares.iter().chain(&got.kept).all(|v| v.is_finite()));
    }

    #[test]
    fn a_search_out_of_time_says_so() {
        let p = patterns(&planted());
        let (group, no, weigh) = (vec![0u32; 170], vec![false; 170], vec![1.0 / 170.0; 170]);
        let rule = Rule { until: Some(Instant::now()), ..Rule::holding(0.95) };
        let got = pick(&p, &Neurons { group: &group, weigh: &weigh, stays: &no, never: &no }, rule, &mut Host, |_| {});
        assert!(!got.finished && got.gone() == 0);
    }
}
