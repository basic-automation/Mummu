//! Back-propagation of the neurons that stay, in Rust: the PyTorch
//! `adjust.py` experiment (see `docs/backprop-in-rust.md`) on the same
//! machinery the conversion already trains with ([`super::train`],
//! [`super::teacher`]).
//!
//! A level switches some neurons off in every layer. Only the output
//! (`down`) weights of the neurons that stay learn; everything else —
//! gate and up (they move the firing), attention, embeddings, norms, the
//! head, and the switched-off columns — is frozen. The loss is the
//! PyTorch one: KL from the whole model's next-token distribution plus
//! each layer's relative distance from the whole model's residual
//! stream, first token left out. Training stops on held-out text and
//! keeps the best state seen, since memorising starts within one turn.
//!
//! What comes out is a set of corrections: the change to each layer's
//! `down` weights, zero in every switched-off column. Whether one set
//! serves several levels is [`Corrections::for_level`] plus a held-out
//! measurement ([`held_out`]) at each level — the code makes the test
//! possible; the numbers want a card and a real removal order.

use burn::tensor::{DType, Tensor};

use super::teacher::{Teacher, Watch};
use super::util::{host, ints, tensor};

/// Which neurons run, per layer: `keep[layer][neuron]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Level {
    pub keep: Vec<Vec<bool>>,
}

impl Level {
    /// A level from per-layer lists of switched-off neurons.
    #[must_use]
    pub fn from_removed(layers: usize, inter: usize, removed: &[Vec<usize>]) -> Self {
        let mut keep = vec![vec![true; inter]; layers];
        for (l, off) in removed.iter().enumerate().take(layers) {
            for &n in off {
                if n < inter {
                    keep[l][n] = false;
                }
            }
        }
        Self { keep }
    }

    /// The whole model: nothing switched off.
    #[must_use]
    pub fn whole(layers: usize, inter: usize) -> Self {
        Self { keep: vec![vec![true; inter]; layers] }
    }

    #[must_use]
    pub fn kept(&self, l: usize) -> usize {
        self.keep[l].iter().filter(|&&k| k).count()
    }

    /// Share of all neurons switched off, 0..1.
    #[must_use]
    pub fn removed_fraction(&self) -> f64 {
        let total: usize = self.keep.iter().map(Vec::len).sum();
        if total == 0 {
            return 0.0;
        }
        let kept: usize = (0..self.keep.len()).map(|l| self.kept(l)).sum();
        1.0 - kept as f64 / total as f64
    }

    /// The keep mask of layer `l` as a `[1, 1, inter]` multiplier.
    fn mask(&self, l: usize, device: &burn::tensor::Device) -> Tensor<3> {
        let v: Vec<f32> = self.keep[l].iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
        tensor(v, [1, 1, self.keep[l].len()], device)
    }
}

/// Zero the switched-off columns of a `[width, inter]` tensor (a gradient
/// or a correction): they must not move, whatever the loss says.
#[must_use]
pub fn mask_columns(t: Tensor<2>, keep: &[bool]) -> Tensor<2> {
    let [width, inter] = t.dims();
    debug_assert_eq!(inter, keep.len());
    let v: Vec<f32> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
    let m = tensor(v, [1, inter], &t.device());
    let m = if t.device().is_autodiff() { Tensor::from_inner(m) } else { m };
    t * m.repeat_dim(0, width)
}

/// The change to each layer's `down` weights (`[width, inter]` each),
/// zero in switched-off columns: what a level carries beside the
/// unchanged model.
#[derive(Clone)]
pub struct Corrections {
    pub delta: Vec<Tensor<2>>,
}

impl Corrections {
    /// These corrections read at another level: columns that level
    /// switches off are dropped, the rest carried over unchanged. One
    /// set serving several levels stands or falls on the held-out KL of
    /// this at each of them.
    #[must_use]
    pub fn for_level(&self, level: &Level) -> Self {
        Self { delta: self.delta.iter().enumerate().map(|(l, d)| mask_columns(d.clone(), &level.keep[l])).collect() }
    }

    /// Bytes if only the kept columns are stored, f32: the size of the
    /// file a level carries. (Stored dense by [`Corrections::save`]
    /// today; packing is the carrying item's work, not this one's.)
    #[must_use]
    pub fn packed_bytes(&self, level: &Level) -> usize {
        self.delta.iter().enumerate().map(|(l, d)| d.dims()[0] * level.kept(l) * 4).sum()
    }

    /// Keep the corrections in `dir` (`delta.<l>.bin`, raw f32).
    ///
    /// # Errors
    /// A file cannot be written.
    pub fn save(&self, dir: &std::path::Path) -> Result<(), String> {
        super::util::save_list(dir, "delta", &self.delta)
    }

    /// Read back what [`Corrections::save`] kept, shaped like `like`.
    ///
    /// # Errors
    /// A file is missing or the wrong size.
    pub fn load(dir: &std::path::Path, like: &[Tensor<2>]) -> Result<Self, String> {
        Ok(Self { delta: super::util::load_list(dir, "delta", like)? })
    }
}

/// How adjusting goes. The defaults are the PyTorch run's: Adam at
/// 5e-5, and stopping on held-out text rather than a step count.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub steps: usize,
    pub rate: f64,
    pub warmup: usize,
    /// Held-out KL is measured every this many steps (and at step 0).
    pub eval_every: usize,
    /// Stop after this many held-out measurements without improvement.
    pub patience: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Self { steps: 3000, rate: 5e-5, warmup: 100, eval_every: 100, patience: 3 }
    }
}

/// Early stopping on held-out loss: keep the best, stop when it has not
/// improved for `patience` measurements. Pure, so the rule is testable
/// without a model.
#[derive(Debug, Clone)]
pub struct Stopper {
    patience: usize,
    best: f32,
    best_step: usize,
    stale: usize,
}

/// What one held-out measurement decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// A new best: snapshot the weights.
    Best,
    /// No improvement, but keep going.
    Wait,
    /// No improvement for long enough: stop, restore the best.
    Stop,
}

impl Stopper {
    #[must_use]
    pub fn new(patience: usize) -> Self {
        Self { patience, best: f32::INFINITY, best_step: 0, stale: 0 }
    }

    pub fn observe(&mut self, step: usize, held_kl: f32) -> Verdict {
        if held_kl < self.best {
            self.best = held_kl;
            self.best_step = step;
            self.stale = 0;
            Verdict::Best
        } else {
            self.stale += 1;
            if self.stale >= self.patience { Verdict::Stop } else { Verdict::Wait }
        }
    }

    #[must_use]
    pub fn best(&self) -> (usize, f32) {
        (self.best_step, self.best)
    }
}

/// One Adam update (betas 0.9, 0.99, as [`super::train`] runs), moments
/// kept in `kept` precision. Returns the new parameter and moments.
fn adam_update(p: Tensor<2>, g: Tensor<2>, m: Tensor<2>, v: Tensor<2>, step: usize, rate: f64, kept: DType) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let (b1, b2, eps) = (0.9f64, 0.99f64, 1e-8f64);
    let m = m.cast(DType::F32) * b1 + g.clone() * (1.0 - b1);
    let v = v.cast(DType::F32) * b2 + g.powi_scalar(2) * (1.0 - b2);
    let mh = m.clone() / (1.0 - b1.powi(step as i32));
    let vh = v.clone() / (1.0 - b2.powi(step as i32));
    (p - mh / (vh.sqrt() + eps) * rate, m.cast(kept), v.cast(kept))
}

/// The state after every layer, kept for the shape term.
struct Keep(Vec<Tensor<3>>);
impl Watch for Keep {
    fn after(&mut self, _l: usize, x: &Tensor<3>) {
        self.0.push(x.clone());
    }
}

/// The level's forward pass: the teacher's layers with switched-off
/// neurons zeroed and `downs` in place of its output weights. Runs on
/// whichever device `m` and `downs` sit on — plain for measuring, the
/// autodiff device for training. When `whole` states are given, also
/// returns the mean per-layer relative distance from them.
fn forward(m: &Teacher, level: &Level, downs: &[Tensor<2>], ids: &[i32], whole: Option<&[Tensor<3>]>) -> (Tensor<3>, Option<Tensor<1>>) {
    let t = ids.len();
    let mut x = m.embed(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device));
    let mut shape = whole.map(|_| Tensor::<1>::zeros([1], &m.device));
    for l in 0..m.layers() {
        let ffn = m.ffn(l);
        let mask = level.mask(l, &m.device);
        let mask = if m.device.is_autodiff() { Tensor::from_inner(mask) } else { mask };
        let down = downs[l].clone();
        x = m.layer(l, x, |h| {
            let fire = m.fire(&ffn, h) * mask;
            fire.matmul(down.transpose().unsqueeze())
        });
        if let (Some(s), Some(w)) = (&mut shape, whole) {
            let b = Tensor::from_inner(w[l].clone()).slice([0..1, 1..t, 0..m.width]);
            let a = x.clone().slice([0..1, 1..t, 0..m.width]);
            let rel = (a - b.clone()).powi_scalar(2).sum_dim(2) / b.powi_scalar(2).sum_dim(2);
            *s = s.clone() + rel.mean().reshape([1]) / m.layers() as f64;
        }
    }
    (x, shape)
}

/// KL from the whole model's next-token distribution to the level's, and
/// the shape term, over `passages` — no gradient, on the plain device.
/// This is the held-out measurement stopping and cross-level tests read.
#[must_use]
pub fn held_out(m: &Teacher, level: &Level, downs: &[Tensor<2>], passages: &[Vec<i32>]) -> (f32, f32) {
    let (mut kl, mut shape) = (0.0f32, 0.0f32);
    for seq in passages {
        let t = seq.len();
        let ids = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
        let mut kept = Keep(Vec::new());
        let whole = m.body(&ids, &mut kept);
        let want = m.head(whole.slice([0..1, 1..t - 1, 0..m.width]));
        let (x, s) = forward(m, level, downs, seq, Some(&kept.0));
        let mut i = 1;
        while i < t - 1 {
            let j = (i + 64).min(t - 1);
            let got = m.head(x.clone().slice([0..1, i..j, 0..m.width]));
            let w = want.clone().slice([0..1, i - 1..j - 1, 0..want.dims()[2]]);
            kl += host(((w.clone().exp() * (w - got)).sum() / (t - 2) as f64).reshape([1]))[0] / passages.len() as f32;
            i = j;
        }
        shape += host(s.expect("shape asked for"))[0] / passages.len() as f32;
    }
    (kl, shape)
}

/// The adjusting run's weights and Adam state. `downs` starts as the
/// whole model's output weights; only kept columns ever move.
pub struct Adjust {
    pub downs: Vec<Tensor<2>>,
    m: Vec<Tensor<2>>,
    v: Vec<Tensor<2>>,
    kept: DType,
    pub step: usize,
}

impl Adjust {
    #[must_use]
    pub fn new(m: &Teacher) -> Self {
        let downs: Vec<Tensor<2>> = (0..m.layers()).map(|l| m.ffn(l).down).collect();
        // Moments in bf16 once the parameters pass a gibibyte in f32,
        // as in `train`: so the larger models fit the card.
        let bytes: usize = downs.iter().map(|t| t.dims().iter().product::<usize>() * 4).sum();
        let kept = if bytes > 1 << 30 { DType::BF16 } else { DType::F32 };
        let zeros = |downs: &[Tensor<2>]| downs.iter().map(|t| Tensor::zeros_like(t).cast(kept)).collect();
        Self { m: zeros(&downs), v: zeros(&downs), downs, kept, step: 0 }
    }

    /// The corrections against the whole model's output weights.
    #[must_use]
    pub fn corrections(&self, m: &Teacher) -> Corrections {
        Corrections { delta: self.downs.iter().enumerate().map(|(l, d)| d.clone() - m.ffn(l).down).collect() }
    }

    /// One step on `batch` (each passage BOS first): the whole model
    /// `m` teaches; `ad` is the same model on the autodiff device.
    /// Returns the batch's KL and shape term.
    pub fn step(&mut self, m: &Teacher, ad: &Teacher, level: &Level, batch: &[Vec<i32>], s: &Schedule) -> (f32, f32) {
        let mut grads: Vec<Tensor<2>> = self.downs.iter().map(Tensor::zeros_like).collect();
        let (mut kl_sum, mut shape_sum) = (0.0f32, 0.0f32);
        for seq in batch {
            let t = seq.len();
            let ids = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
            let mut kept = Keep(Vec::new());
            let whole = m.body(&ids, &mut kept);
            let want = m.head(whole.slice([0..1, 1..t - 1, 0..m.width]));
            let leaves: Vec<Tensor<2>> = self.downs.iter().map(|p| Tensor::from_inner(p.clone()).require_grad()).collect();
            let (x, shape) = forward(ad, level, &leaves, seq, Some(&kept.0));
            let shape = shape.expect("shape asked for");
            // The answers' gradient at the last state, 64 positions at a
            // time (the logits of all of them do not fit), then back
            // through every layer in one pass — as in `train::step`.
            let xd = Tensor::from_inner(x.clone().no_grad()).require_grad();
            let mut gx = Tensor::<3>::zeros([1, t, m.width], &m.device);
            let mut i = 1;
            while i < t - 1 {
                let j = (i + 64).min(t - 1);
                let got = ad.head(xd.clone().slice([0..1, i..j, 0..m.width]));
                let w = Tensor::from_inner(want.clone().slice([0..1, i - 1..j - 1, 0..want.dims()[2]]));
                let kc = (w.clone().exp() * (w - got)).sum() / (t - 2) as f64;
                let g = kc.backward();
                if let Some(d) = xd.grad(&g) {
                    gx = gx + d.no_grad();
                }
                kl_sum += host(kc.no_grad().reshape([1]))[0] / batch.len() as f32;
                i = j;
            }
            shape_sum += host(shape.clone().no_grad())[0] / batch.len() as f32;
            let loss = (x * Tensor::from_inner(gx)).sum().reshape([1]) + shape;
            let g = loss.backward();
            for (l, (acc, leaf)) in grads.iter_mut().zip(&leaves).enumerate() {
                if let Some(d) = leaf.grad(&g) {
                    // Switched-off columns do not move. (Their gradient
                    // is already zero — the firing is masked — but the
                    // freeze is stated, not inherited.)
                    let d = mask_columns(d.no_grad(), &level.keep[l]);
                    *acc = acc.clone() + d / batch.len() as f64;
                }
            }
        }
        // Clip the whole gradient to length 1, then Adam.
        let norm: f32 = grads.iter().map(|g| host(g.clone().powi_scalar(2).sum().reshape([1]))[0]).sum::<f32>().sqrt();
        let clip = if norm > 1.0 { 1.0 / f64::from(norm) } else { 1.0 };
        self.step += 1;
        let st = self.step;
        let f = (st as f64 / s.warmup as f64).min(1.0) * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * (st - 1) as f64 / s.steps as f64).cos()));
        for l in 0..self.downs.len() {
            let (p, mm, vv) = adam_update(self.downs[l].clone(), grads[l].clone() * clip, self.m[l].clone(), self.v[l].clone(), st, s.rate * f, self.kept);
            self.downs[l] = p;
            self.m[l] = mm;
            self.v[l] = vv;
        }
        (kl_sum, shape_sum)
    }
}

/// What a run did: steps run, where the best held-out KL sat, and the
/// held-out history `(step, kl)` it stopped on.
#[derive(Debug, Clone)]
pub struct Report {
    pub steps_run: usize,
    pub best_step: usize,
    pub best_held_kl: f32,
    pub history: Vec<(usize, f32)>,
}

/// Adjust `level` against the whole model: train on `data`, measure on
/// `held` (never trained on), stop when held-out KL stops improving,
/// and leave the best state in the returned [`Adjust`]. Passages are
/// BOS first; `batch` of them a step.
pub fn train(m: &Teacher, ad: &Teacher, level: &Level, data: &[Vec<i32>], held: &[Vec<i32>], batch: usize, s: &Schedule) -> (Adjust, Report) {
    let mut adj = Adjust::new(m);
    let mut stopper = Stopper::new(s.patience);
    let mut history = Vec::new();
    let mut best_downs = adj.downs.clone();
    let (kl0, _) = held_out(m, level, &adj.downs, held);
    history.push((0, kl0));
    stopper.observe(0, kl0);
    let mut stopped = false;
    while adj.step < s.steps && !stopped {
        let at = (batch * adj.step) % data.len();
        let take: Vec<Vec<i32>> = (0..batch).map(|i| data[(at + i) % data.len()].clone()).collect();
        adj.step(m, ad, level, &take, s);
        if adj.step % s.eval_every == 0 || adj.step == s.steps {
            let (kl, _) = held_out(m, level, &adj.downs, held);
            history.push((adj.step, kl));
            match stopper.observe(adj.step, kl) {
                Verdict::Best => best_downs = adj.downs.clone(),
                Verdict::Wait => {}
                Verdict::Stop => stopped = true,
            }
        }
    }
    let (best_step, best_held_kl) = stopper.best();
    let steps_run = adj.step;
    adj.downs = best_downs;
    (adj, Report { steps_run, best_step, best_held_kl, history })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopper_keeps_the_best_and_stops_after_patience() {
        let mut s = Stopper::new(2);
        assert_eq!(s.observe(0, 0.30), Verdict::Best);
        assert_eq!(s.observe(100, 0.25), Verdict::Best);
        assert_eq!(s.observe(200, 0.26), Verdict::Wait);
        assert_eq!(s.observe(300, 0.27), Verdict::Stop);
        assert_eq!(s.best(), (100, 0.25));
    }

    #[test]
    fn level_counts_what_it_switches_off() {
        let level = Level::from_removed(2, 4, &[vec![0, 2], vec![1]]);
        assert_eq!(level.kept(0), 2);
        assert_eq!(level.kept(1), 3);
        assert!((level.removed_fraction() - 3.0 / 8.0).abs() < 1e-12);
        assert_eq!(Level::whole(2, 4).removed_fraction(), 0.0);
    }

    #[test]
    fn corrections_drop_columns_another_level_switches_off() {
        let dev = crate::backend::cpu_device();
        let delta = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], &dev);
        let c = Corrections { delta: vec![delta] };
        let level = Level::from_removed(1, 3, &[vec![1]]);
        let carried = c.for_level(&level);
        assert_eq!(host(carried.delta[0].clone()), vec![1.0, 0.0, 3.0, 4.0, 0.0, 6.0]);
        assert_eq!(c.packed_bytes(&level), 2 * 2 * 4);
    }

    /// The PyTorch toy, in miniature: a spoiled output matrix trained
    /// against the whole one's answers recovers, and a switched-off
    /// column never moves. One linear layer, fixed firings.
    #[test]
    fn spoiled_down_weights_recover_and_frozen_columns_stay() {
        let dev = crate::backend::cpu_device();
        // [tokens, inter] firings; whole down [width, inter].
        let fire = tensor(vec![0.5, -1.0, 2.0, 1.5, 0.25, -0.75, -2.0, 1.0, 0.0, 0.75, 1.25, -0.5], [4, 3], &dev);
        let whole = tensor(vec![1.0, -2.0, 0.5, 0.25, 1.5, -1.0], [2, 3], &dev);
        let want = fire.clone().matmul(whole.clone().transpose());
        let keep = [true, true, false];
        let mut down = tensor(vec![0.0, 0.0, 9.0, 0.0, 0.0, -9.0], [2, 3], &dev);
        let (mut m, mut v) = (Tensor::zeros_like(&down), Tensor::zeros_like(&down));
        let loss = |d: &Tensor<2>| host((fire.clone().matmul(d.clone().transpose()) - want.clone()).powi_scalar(2).sum().reshape([1]))[0];
        let before = loss(&down);
        for step in 1..=300 {
            let leaf = Tensor::from_inner(down.clone()).require_grad();
            let fire_ad = Tensor::from_inner(fire.clone());
            let want_ad = Tensor::from_inner(want.clone());
            let l = (fire_ad.matmul(leaf.clone().transpose()) - want_ad).powi_scalar(2).sum();
            let g = l.backward();
            let grad = mask_columns(leaf.grad(&g).expect("gradient").no_grad(), &keep);
            let (p, mm, vv) = adam_update(down, grad, m, v, step, 0.05, DType::F32);
            down = p;
            m = mm;
            v = vv;
        }
        let got = host(down);
        assert_eq!(got[2], 9.0, "switched-off column moved");
        assert_eq!(got[5], -9.0, "switched-off column moved");
        assert!(loss(&tensor(got, [2, 3], &dev)) < before * 0.01, "did not recover: {before}");
    }
}
