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

// ============================================================================
// AESB Stage 3C: Multi-level adjustment along the curve-miss hierarchy H
// ============================================================================

/// How Stage 3C emits weight corrections across the curve-miss hierarchy $\mathcal{H}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjustMode {
    /// One shared weight set optimized jointly across sampled thresholds $x \sim \mathcal{H}$.
    SharedMultiLevel,
    /// Lightweight per-level correction deltas, one per threshold $x$ along $\mathcal{H}$,
    /// convertible to [`mummu_format::AdjustLevel`] / [`mummu_format::DeltaTensorRef`].
    PerLevelDeltas,
}

/// Which weights of active experts Stage 3C optimizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjustTarget {
    /// Only surviving `down` projection weights (keeps `gate`/`up` firing fixed).
    DownOnly,
    /// Surviving `down`, `gate`, and `up` weights of active experts.
    FullExpert,
}

/// Configuration for AESB Stage 3C multi-level adjustment.
///
/// Enforces `expert_selection_only = true` (weight `1.0` per active expert, unscaled)
/// and zero baked-in active-expert preference (uniform sampling over $\mathcal{H}$).
#[derive(Debug, Clone)]
pub struct MultiLevelConfig {
    pub mode: AdjustMode,
    pub target: AdjustTarget,
    pub schedule: Schedule,
    /// Curve-miss thresholds $x$ along $\mathcal{H}$ to optimize over.
    /// When empty, `sample_count` thresholds are sampled uniformly across $\mathcal{H}$.
    pub thresholds: Vec<f32>,
    /// Number of thresholds to sample along $\mathcal{H}$ when `thresholds` is empty.
    pub sample_count: usize,
    /// Must remain `true`: experts are selected cleanly with weight `1.0` (no router rescaling).
    pub expert_selection_only: bool,
    /// Deterministic seed for threshold sampling.
    pub seed: u64,
    /// Storage precision for exported [`mummu_format::DeltaTensorRef`] blobs.
    pub delta_precision: mummu_format::Precision,
}

impl Default for MultiLevelConfig {
    fn default() -> Self {
        Self {
            mode: AdjustMode::SharedMultiLevel,
            target: AdjustTarget::DownOnly,
            schedule: Schedule::default(),
            thresholds: Vec::new(),
            sample_count: 5,
            expert_selection_only: true,
            seed: 42,
            delta_precision: mummu_format::Precision::F16,
        }
    }
}

impl MultiLevelConfig {
    /// Validate invariants required by AESB Stage 3C.
    ///
    /// # Errors
    /// Returns an error if `expert_selection_only` is `false` or `sample_count == 0` with empty thresholds.
    pub fn validate(&self) -> Result<(), String> {
        if !self.expert_selection_only {
            return Err("Stage 3C adjust requires expert_selection_only = true (weight 1.0 per active expert, zero router rescaling)".into());
        }
        if self.thresholds.is_empty() && self.sample_count == 0 {
            return Err("Stage 3C adjust requires at least one threshold or sample_count >= 1".into());
        }
        if self.thresholds.iter().any(|x| !x.is_finite()) {
            return Err("Stage 3C adjust thresholds must be finite".into());
        }
        Ok(())
    }
}

/// Maps expert IDs from a [`mummu_format::CurveSection`] hierarchy $\mathcal{H}$ to
/// per-layer neuron indices so any curve-miss threshold $x$ produces an exact active-expert mask $M(x)$.
#[derive(Debug, Clone)]
pub struct ExpertMap {
    pub layers: usize,
    pub inter: usize,
    /// Neurons that always remain active regardless of threshold $x$ (core / shared units).
    pub always_on: Vec<Vec<usize>>,
    /// Per-expert neuron indices: `expert_neurons[&expert_id][layer]`.
    pub expert_neurons: std::collections::BTreeMap<u32, Vec<Vec<usize>>>,
}

impl ExpertMap {
    /// Build an [`ExpertMap`] from per-layer neuron group assignments (`group[layer][neuron]`),
    /// where negative entries (`< 0`, e.g. `group::ALWAYS`) are always-on and non-negative entries are expert IDs.
    #[must_use]
    pub fn from_groups(groups: &[Vec<i32>]) -> Self {
        let layers = groups.len();
        let inter = groups.first().map_or(0, Vec::len);
        let mut always_on = vec![Vec::new(); layers];
        let mut expert_neurons: std::collections::BTreeMap<u32, Vec<Vec<usize>>> = std::collections::BTreeMap::new();
        for (l, row) in groups.iter().enumerate() {
            for (n, &g) in row.iter().enumerate() {
                if g < 0 {
                    always_on[l].push(n);
                } else {
                    let eid = u32::try_from(g).expect("non-negative expert id");
                    expert_neurons
                        .entry(eid)
                        .or_insert_with(|| vec![Vec::new(); layers])[l]
                        .push(n);
                }
            }
        }
        Self { layers, inter, always_on, expert_neurons }
    }

    /// Construct the binary active-expert mask $M(x)$ at curve-miss threshold `miss_threshold`.
    ///
    /// Experts in `curve.hierarchy` with `worst_miss <= miss_threshold` are switched off (`false`);
    /// all other experts and `always_on` neurons stay active (`true`, weight `1.0`).
    #[must_use]
    pub fn mask_for_threshold(&self, curve: &mummu_format::CurveSection, miss_threshold: f32) -> Level {
        let mut keep = vec![vec![false; self.inter]; self.layers];
        for (l, core) in self.always_on.iter().enumerate().take(self.layers) {
            for &n in core {
                if n < self.inter {
                    keep[l][n] = true;
                }
            }
        }
        for entry in &curve.hierarchy {
            if entry.worst_miss > miss_threshold
                && let Some(per_layer) = self.expert_neurons.get(&entry.expert_id)
            {
                for (l, neurons) in per_layer.iter().enumerate().take(self.layers) {
                    for &n in neurons {
                        if n < self.inter {
                            keep[l][n] = true;
                        }
                    }
                }
            }
        }
        Level { keep }
    }
}

/// Sample `count` curve-miss thresholds uniformly along [`mummu_format::CurveSection::hierarchy`] $\mathcal{H}$
/// with zero baked-in active-expert preference.
///
/// The first threshold is `-1.0` (all experts active, identity cut) when `count >= 1`, followed by evenly
/// spaced quantiles of `hierarchy[..].worst_miss` excluding the last (most critical) expert so every
/// sampled level retains at least the most critical expert.
#[must_use]
pub fn sample_thresholds(curve: &mummu_format::CurveSection, count: usize) -> Vec<f32> {
    if count == 0 || curve.hierarchy.is_empty() {
        return Vec::new();
    }
    if count == 1 || curve.hierarchy.len() == 1 {
        return vec![-1.0];
    }
    let removable = curve.hierarchy.len() - 1;
    let mut out = Vec::with_capacity(count);
    out.push(-1.0);
    let extra = count - 1;
    for i in 1..=extra {
        let idx = ((i * removable) / extra).saturating_sub(1).min(removable - 1);
        let x = curve.hierarchy[idx].worst_miss;
        if out.last().is_none_or(|&prev| (x - prev).abs() > f32::EPSILON) {
            out.push(x);
        }
    }
    out
}

/// Zero the switched-off rows of a `[inter, width]` tensor (`gate` or `up` weights).
#[must_use]
pub fn mask_rows(t: Tensor<2>, keep: &[bool]) -> Tensor<2> {
    let [inter, width] = t.dims();
    debug_assert_eq!(inter, keep.len());
    let v: Vec<f32> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
    let m = tensor(v, [inter, 1], &t.device());
    t * m.repeat_dim(1, width)
}

/// Encode `f32` tensor data into raw bytes at `precision` (`F32`, `F16`, or `Bf16`; other tiers store `F16` compactly).
fn encode_delta_bytes(values: &[f32], precision: mummu_format::Precision) -> Vec<u8> {
    match precision {
        mummu_format::Precision::F32 => {
            let mut buf = Vec::with_capacity(values.len() * 4);
            for &v in values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf
        }
        mummu_format::Precision::Bf16 => {
            let mut buf = Vec::with_capacity(values.len() * 2);
            for &v in values {
                buf.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            buf
        }
        _ => {
            let mut buf = Vec::with_capacity(values.len() * 2);
            for &v in values {
                buf.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            buf
        }
    }
}

/// One level's exported correction delta at curve-miss threshold `miss_threshold`.
#[derive(Clone)]
pub struct LevelCorrection {
    pub miss_threshold: f32,
    pub level: Level,
    pub corrections: Corrections,
    pub report: Report,
}

impl LevelCorrection {
    /// Convert this level's masked correction deltas into a [`mummu_format::AdjustLevel`]
    /// and its 64-byte-aligned payload bytes starting at `base_offset`.
    #[must_use]
    pub fn to_adjust_level(
        &self,
        tensor_prefix: &str,
        precision: mummu_format::Precision,
        base_offset: u64,
    ) -> (mummu_format::AdjustLevel, Vec<u8>) {
        let masked = self.corrections.for_level(&self.level);
        let mut payload = Vec::new();
        let mut deltas = Vec::with_capacity(masked.delta.len());
        for (l, d) in masked.delta.iter().enumerate() {
            let [width, inter] = d.dims();
            let raw = encode_delta_bytes(&host(d.clone()), precision);
            let aligned_local = usize::try_from(mummu_format::align_up(payload.len() as u64, mummu_format::CACHE_ALIGN))
                .expect("payload fits usize");
            payload.resize(aligned_local, 0);
            let offset = base_offset + payload.len() as u64;
            let len = raw.len() as u64;
            payload.extend_from_slice(&raw);
            deltas.push(mummu_format::DeltaTensorRef {
                target_tensor: format!("{tensor_prefix}.layer.{l}.down"),
                precision,
                shape: vec![width, inter],
                span: mummu_format::ByteSpan { offset, len },
            });
        }
        (
            mummu_format::AdjustLevel {
                miss_threshold: self.miss_threshold,
                deltas,
            },
            payload,
        )
    }
}

/// Summary of a Stage 3C multi-level adjustment run.
#[derive(Debug, Clone)]
pub struct MultiLevelReport {
    pub mode: AdjustMode,
    pub target: AdjustTarget,
    pub expert_selection_only: bool,
    pub thresholds: Vec<f32>,
    pub initial_held_kl: f32,
    pub best_held_kl: f32,
    pub initial_held_residual: f32,
    pub best_held_residual: f32,
    pub steps_run: usize,
    pub best_step: usize,
    pub history: Vec<(usize, f32, f32)>,
}

/// Output of AESB Stage 3C multi-level adjustment: either one shared multi-level weight set
/// or lightweight per-level correction deltas ready for `.mummu` v2 emission.
#[derive(Clone)]
pub struct MultiLevelOutput {
    pub mode: AdjustMode,
    pub expert_selection_only: bool,
    pub shared: Option<Corrections>,
    pub per_level: Vec<LevelCorrection>,
    pub report: MultiLevelReport,
}

impl MultiLevelOutput {
    /// Export the adjustment result to `.mummu` v2 [`mummu_format::AdjustLevel`] descriptors
    /// and a contiguous 64-byte-aligned payload buffer starting at `base_offset`.
    #[must_use]
    pub fn export_adjust_levels(
        &self,
        tensor_prefix: &str,
        precision: mummu_format::Precision,
        base_offset: u64,
    ) -> (Vec<mummu_format::AdjustLevel>, Vec<u8>) {
        let mut levels = Vec::new();
        let mut payload = Vec::new();
        match self.mode {
            AdjustMode::SharedMultiLevel => {
                if let Some(shared) = &self.shared {
                    let mut deltas = Vec::with_capacity(shared.delta.len());
                    for (l, d) in shared.delta.iter().enumerate() {
                        let [width, inter] = d.dims();
                        let raw = encode_delta_bytes(&host(d.clone()), precision);
                        let aligned_local = usize::try_from(mummu_format::align_up(payload.len() as u64, mummu_format::CACHE_ALIGN))
                            .expect("payload fits usize");
                        payload.resize(aligned_local, 0);
                        let offset = base_offset + payload.len() as u64;
                        let len = raw.len() as u64;
                        payload.extend_from_slice(&raw);
                        deltas.push(mummu_format::DeltaTensorRef {
                            target_tensor: format!("{tensor_prefix}.layer.{l}.down"),
                            precision,
                            shape: vec![width, inter],
                            span: mummu_format::ByteSpan { offset, len },
                        });
                    }
                    levels.push(mummu_format::AdjustLevel {
                        miss_threshold: 0.0,
                        deltas,
                    });
                } else {
                    levels.push(mummu_format::AdjustLevel {
                        miss_threshold: 0.0,
                        deltas: Vec::new(),
                    });
                }
            }
            AdjustMode::PerLevelDeltas => {
                for lc in &self.per_level {
                    let aligned_local = usize::try_from(mummu_format::align_up(payload.len() as u64, mummu_format::CACHE_ALIGN))
                        .expect("payload fits usize");
                    payload.resize(aligned_local, 0);
                    let (adj_level, bytes) = lc.to_adjust_level(tensor_prefix, precision, base_offset + payload.len() as u64);
                    payload.extend_from_slice(&bytes);
                    levels.push(adj_level);
                }
                if levels.is_empty() {
                    levels.push(mummu_format::AdjustLevel {
                        miss_threshold: 0.0,
                        deltas: Vec::new(),
                    });
                }
            }
        }
        (levels, payload)
    }
}

/// Mean held-out KL and relative residual L2 error averaged uniformly across `levels` ($x \sim \mathcal{H}$).
#[must_use]
pub fn held_out_multi_level(
    m: &Teacher,
    levels: &[Level],
    downs: &[Tensor<2>],
    passages: &[Vec<i32>],
) -> (f32, f32) {
    if levels.is_empty() || passages.is_empty() {
        return (0.0, 0.0);
    }
    let (mut kl_sum, mut res_sum) = (0.0f32, 0.0f32);
    for level in levels {
        let (kl, res) = held_out(m, level, downs, passages);
        kl_sum += kl;
        res_sum += res;
    }
    let n = levels.len() as f32;
    (kl_sum / n, res_sum / n)
}

impl Adjust {
    /// One multi-level Burn autodiff step minimizing $\mathcal{L}_{\text{adj}}$ averaged uniformly
    /// across all sampled active-expert masks $M(x)$ in `levels` (weight `1.0` per active expert).
    pub fn step_multi_level(
        &mut self,
        m: &Teacher,
        ad: &Teacher,
        levels: &[Level],
        batch: &[Vec<i32>],
        s: &Schedule,
    ) -> (f32, f32) {
        if levels.is_empty() || batch.is_empty() {
            return (0.0, 0.0);
        }
        let mut grads: Vec<Tensor<2>> = self.downs.iter().map(Tensor::zeros_like).collect();
        let (mut kl_sum, mut shape_sum) = (0.0f32, 0.0f32);
        let denom = (batch.len() * levels.len()) as f64;
        for seq in batch {
            let t = seq.len();
            let ids = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
            let mut kept = Keep(Vec::new());
            let whole = m.body(&ids, &mut kept);
            let want = m.head(whole.slice([0..1, 1..t - 1, 0..m.width]));
            for level in levels {
                let leaves: Vec<Tensor<2>> = self.downs.iter().map(|p| Tensor::from_inner(p.clone()).require_grad()).collect();
                let (x, shape) = forward(ad, level, &leaves, seq, Some(&kept.0));
                let shape = shape.expect("shape asked for");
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
                    kl_sum += host(kc.no_grad().reshape([1]))[0] / denom as f32;
                    i = j;
                }
                shape_sum += host(shape.clone().no_grad())[0] / denom as f32;
                let loss = (x * Tensor::from_inner(gx)).sum().reshape([1]) + shape;
                let g = loss.backward();
                for (l, (acc, leaf)) in grads.iter_mut().zip(&leaves).enumerate() {
                    if let Some(d) = leaf.grad(&g) {
                        let d = mask_columns(d.no_grad(), &level.keep[l]);
                        *acc = acc.clone() + d / denom;
                    }
                }
            }
        }
        let norm: f32 = grads.iter().map(|g| host(g.clone().powi_scalar(2).sum().reshape([1]))[0]).sum::<f32>().sqrt();
        let clip = if norm > 1.0 { 1.0 / f64::from(norm) } else { 1.0 };
        self.step += 1;
        let st = self.step;
        let f = (st as f64 / s.warmup.max(1) as f64).min(1.0)
            * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * (st - 1) as f64 / s.steps.max(1) as f64).cos()));
        for l in 0..self.downs.len() {
            let (p, mm, vv) = adam_update(
                self.downs[l].clone(),
                grads[l].clone() * clip,
                self.m[l].clone(),
                self.v[l].clone(),
                st,
                s.rate * f,
                self.kept,
            );
            self.downs[l] = p;
            self.m[l] = mm;
            self.v[l] = vv;
        }
        (kl_sum, shape_sum)
    }
}

/// AESB Stage 3C multi-level adjustment against unmodified teacher `m` along curve hierarchy `curve` ($\mathcal{H}$).
///
/// Samples active-expert masks $M(x)$ across thresholds $x \sim \mathcal{H}$, minimizes
/// $\mathcal{L}_{\text{adj}} = \mathbb{E}_{x \sim \mathcal{H}}[\operatorname{KL}(p_{\mathcal{M}} \| p_{\text{moe}}(M(x))) + \frac{1}{L}\sum_l \frac{\|h^{\text{moe}}_l(M(x)) - h^{\mathcal{M}}_l\|_2^2}{\|h^{\mathcal{M}}_l\|_2^2}]$
/// via Burn autodiff, early-stops on held-out KL over `held` ($\mathcal{V}$) with best-checkpoint restore,
/// and enforces `expert_selection_only = true` with zero baked-in active-expert preference.
///
/// # Errors
/// Returns an error if `cfg` or `curve` fails validation, or `data`/`held` is empty.
#[allow(clippy::too_many_arguments)]
pub fn train_multi_level(
    m: &Teacher,
    ad: &Teacher,
    curve: &mummu_format::CurveSection,
    map: &ExpertMap,
    data: &[Vec<i32>],
    held: &[Vec<i32>],
    batch: usize,
    cfg: &MultiLevelConfig,
) -> Result<MultiLevelOutput, String> {
    cfg.validate()?;
    curve.validate()?;
    if data.is_empty() || held.is_empty() {
        return Err("Stage 3C adjust requires non-empty training and held-out passages".into());
    }
    let thresholds = if cfg.thresholds.is_empty() {
        sample_thresholds(curve, cfg.sample_count)
    } else {
        cfg.thresholds.clone()
    };
    let level_pairs: Vec<(f32, Level)> = thresholds
        .iter()
        .map(|&x| (x, map.mask_for_threshold(curve, x)))
        .collect();
    let levels: Vec<Level> = level_pairs.iter().map(|(_, lv)| lv.clone()).collect();

    match cfg.mode {
        AdjustMode::SharedMultiLevel => {
            let mut adj = Adjust::new(m);
            let mut stopper = Stopper::new(cfg.schedule.patience);
            let mut best_downs = adj.downs.clone();
            let (kl0, res0) = held_out_multi_level(m, &levels, &adj.downs, held);
            let mut best_res = res0;
            let mut history = vec![(0, kl0, res0)];
            stopper.observe(0, kl0);
            let mut stopped = false;
            while adj.step < cfg.schedule.steps && !stopped {
                let at = (batch * adj.step) % data.len();
                let take: Vec<Vec<i32>> = (0..batch).map(|i| data[(at + i) % data.len()].clone()).collect();
                adj.step_multi_level(m, ad, &levels, &take, &cfg.schedule);
                if adj.step % cfg.schedule.eval_every.max(1) == 0 || adj.step == cfg.schedule.steps {
                    let (kl, res) = held_out_multi_level(m, &levels, &adj.downs, held);
                    history.push((adj.step, kl, res));
                    match stopper.observe(adj.step, kl) {
                        Verdict::Best => {
                            best_downs = adj.downs.clone();
                            best_res = res;
                        }
                        Verdict::Wait => {}
                        Verdict::Stop => stopped = true,
                    }
                }
            }
            let (best_step, best_held_kl) = stopper.best();
            let steps_run = adj.step;
            adj.downs = best_downs;
            let shared = adj.corrections(m);
            Ok(MultiLevelOutput {
                mode: AdjustMode::SharedMultiLevel,
                expert_selection_only: true,
                shared: Some(shared),
                per_level: Vec::new(),
                report: MultiLevelReport {
                    mode: AdjustMode::SharedMultiLevel,
                    target: cfg.target,
                    expert_selection_only: true,
                    thresholds,
                    initial_held_kl: kl0,
                    best_held_kl,
                    initial_held_residual: res0,
                    best_held_residual: best_res,
                    steps_run,
                    best_step,
                    history,
                },
            })
        }
        AdjustMode::PerLevelDeltas => {
            let mut per_level = Vec::with_capacity(level_pairs.len());
            let (mut init_kl, mut best_kl, mut init_res, mut best_res) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut total_steps = 0usize;
            for (x, level) in level_pairs {
                let base_downs: Vec<Tensor<2>> = (0..m.layers()).map(|l| m.ffn(l).down).collect();
                let (k0, r0) = held_out(m, &level, &base_downs, held);
                let (adj, rep) = train(m, ad, &level, data, held, batch, &cfg.schedule);
                let (kb, rb) = held_out(m, &level, &adj.downs, held);
                init_kl += k0;
                best_kl += kb;
                init_res += r0;
                best_res += rb;
                total_steps += rep.steps_run;
                let corrections = adj.corrections(m).for_level(&level);
                per_level.push(LevelCorrection {
                    miss_threshold: x,
                    level,
                    corrections,
                    report: rep,
                });
            }
            let n = per_level.len().max(1) as f32;
            Ok(MultiLevelOutput {
                mode: AdjustMode::PerLevelDeltas,
                expert_selection_only: true,
                shared: None,
                per_level,
                report: MultiLevelReport {
                    mode: AdjustMode::PerLevelDeltas,
                    target: cfg.target,
                    expert_selection_only: true,
                    thresholds,
                    initial_held_kl: init_kl / n,
                    best_held_kl: best_kl / n,
                    initial_held_residual: init_res / n,
                    best_held_residual: best_res / n,
                    steps_run: total_steps,
                    best_step: total_steps,
                    history: Vec::new(),
                },
            })
        }
    }
}

/// Multi-layer Burn-autodiff surrogate for Stage 3C $\mathcal{L}_{\text{adj}}$ optimization directly
/// over pre-recorded layer firings and a linear LM head `[vocab, width]`.
///
/// Implements the exact same objective as [`train_multi_level`]:
/// $\mathcal{L}_{\text{adj}} = \mathbb{E}_{x \sim \mathcal{H}}[\operatorname{KL}(p_{\mathcal{M}} \| p_{\text{moe}}(M(x))) + \frac{1}{L}\sum_{l=0}^{L-1} \frac{\|h^{\text{moe}}_l(M(x)) - h^{\mathcal{M}}_l\|_2^2}{\|h^{\mathcal{M}}_l\|_2^2}]$
/// with `Stopper` early stopping on held-out KL over $\mathcal{V}$, best-checkpoint restore,
/// `SharedMultiLevel` / `PerLevelDeltas` export, and `expert_selection_only = true`.
pub struct MultiLevelSurrogate {
    /// Teacher `down` weights per layer: `[width, inter]`.
    pub teacher_downs: Vec<Tensor<2>>,
    /// Linear LM head: `[vocab, width]`.
    pub head: Tensor<2>,
    /// Training inputs (`[tokens, width]` initial residual) and per-layer firings (`[tokens, inter]`).
    pub train_x0: Tensor<2>,
    pub train_firings: Vec<Tensor<2>>,
    /// Held-out ($\mathcal{V}$) inputs and per-layer firings.
    pub held_x0: Tensor<2>,
    pub held_firings: Vec<Tensor<2>>,
}

impl MultiLevelSurrogate {
    /// Run the multi-layer forward pass under `level` and `downs`, returning final residual and per-layer residuals.
    fn eval_forward(
        x0: &Tensor<2>,
        firings: &[Tensor<2>],
        downs: &[Tensor<2>],
        level: &Level,
    ) -> (Tensor<2>, Vec<Tensor<2>>) {
        let mut h = x0.clone();
        let mut states = Vec::with_capacity(downs.len());
        for (l, (f, d)) in firings.iter().zip(downs).enumerate() {
            let [tokens, inter] = f.dims();
            let mv: Vec<f32> = level.keep[l].iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
            let m = tensor(mv, [1, inter], &f.device());
            let masked_f = f.clone() * m.repeat_dim(0, tokens);
            h = h + masked_f.matmul(d.clone().transpose());
            states.push(h.clone());
        }
        (h, states)
    }

    /// Compute `(kl, mean_relative_residual_l2)` on `(x0, firings)` for one `level`.
    #[must_use]
    pub fn loss_for_level(
        &self,
        downs: &[Tensor<2>],
        level: &Level,
        x0: &Tensor<2>,
        firings: &[Tensor<2>],
    ) -> (f32, f32) {
        let whole = Level::whole(self.teacher_downs.len(), self.teacher_downs[0].dims()[1]);
        let (ht, wt_states) = Self::eval_forward(x0, firings, &self.teacher_downs, &whole);
        let (hs, st_states) = Self::eval_forward(x0, firings, downs, level);
        let log_p = burn::tensor::activation::log_softmax(ht.matmul(self.head.clone().transpose()), 1);
        let log_q = burn::tensor::activation::log_softmax(hs.matmul(self.head.clone().transpose()), 1);
        let n_tok = x0.dims()[0].max(1) as f64;
        let kl = host(((log_p.clone().exp() * (log_p - log_q)).sum() / n_tok).reshape([1]))[0];
        let mut rel = 0.0f32;
        let layers = wt_states.len().max(1) as f32;
        for (a, b) in st_states.iter().zip(&wt_states) {
            let num = (a.clone() - b.clone()).powi_scalar(2).sum_dim(1);
            let den = b.clone().powi_scalar(2).sum_dim(1) + 1e-8;
            rel += host((num / den).mean().reshape([1]))[0] / layers;
        }
        (kl.max(0.0), rel)
    }

    /// Run Stage 3C multi-level optimization via Burn autodiff, returning [`MultiLevelOutput`].
    ///
    /// # Errors
    /// Returns an error if `cfg` or `curve` fails validation.
    pub fn optimize(
        &self,
        curve: &mummu_format::CurveSection,
        map: &ExpertMap,
        cfg: &MultiLevelConfig,
    ) -> Result<MultiLevelOutput, String> {
        cfg.validate()?;
        curve.validate()?;
        let thresholds = if cfg.thresholds.is_empty() {
            sample_thresholds(curve, cfg.sample_count)
        } else {
            cfg.thresholds.clone()
        };
        let level_pairs: Vec<(f32, Level)> = thresholds
            .iter()
            .map(|&x| (x, map.mask_for_threshold(curve, x)))
            .collect();
        let levels: Vec<Level> = level_pairs.iter().map(|(_, lv)| lv.clone()).collect();

        let eval_levels = |downs: &[Tensor<2>], lvs: &[Level]| -> (f32, f32) {
            let (mut k, mut r) = (0.0f32, 0.0f32);
            for lv in lvs {
                let (kl, rl) = self.loss_for_level(downs, lv, &self.held_x0, &self.held_firings);
                k += kl;
                r += rl;
            }
            let n = lvs.len().max(1) as f32;
            (k / n, r / n)
        };

        let optimize_set = |lvs: &[Level]| -> (Vec<Tensor<2>>, Report, f32, f32, f32, f32) {
            let mut downs = self.teacher_downs.clone();
            let mut m_buf: Vec<Tensor<2>> = downs.iter().map(Tensor::zeros_like).collect();
            let mut v_buf: Vec<Tensor<2>> = downs.iter().map(Tensor::zeros_like).collect();
            let mut stopper = Stopper::new(cfg.schedule.patience);
            let mut best_downs = downs.clone();
            let (kl0, res0) = eval_levels(&downs, lvs);
            let mut best_res = res0;
            let mut history = vec![(0, kl0)];
            stopper.observe(0, kl0);

            let whole = Level::whole(self.teacher_downs.len(), self.teacher_downs[0].dims()[1]);
            let (ht, wt_states) = Self::eval_forward(&self.train_x0, &self.train_firings, &self.teacher_downs, &whole);
            let log_p = burn::tensor::activation::log_softmax(ht.matmul(self.head.clone().transpose()), 1);
            let n_tok = self.train_x0.dims()[0].max(1) as f64;
            let n_layers = self.teacher_downs.len().max(1) as f64;
            let n_lvs = lvs.len().max(1) as f64;

            let mut step = 0usize;
            let mut stopped = false;
            while step < cfg.schedule.steps && !stopped {
                let mut grads: Vec<Tensor<2>> = downs.iter().map(Tensor::zeros_like).collect();
                for lv in lvs {
                    let leaves: Vec<Tensor<2>> = downs.iter().map(|p| Tensor::from_inner(p.clone()).require_grad()).collect();
                    let x0_ad = Tensor::from_inner(self.train_x0.clone());
                    let firings_ad: Vec<Tensor<2>> = self.train_firings.iter().map(|f| Tensor::from_inner(f.clone())).collect();
                    let head_ad = Tensor::from_inner(self.head.clone());
                    let (hs, st_states) = Self::eval_forward(&x0_ad, &firings_ad, &leaves, lv);
                    let log_q = burn::tensor::activation::log_softmax(hs.matmul(head_ad.transpose()), 1);
                    let log_p_ad = Tensor::from_inner(log_p.clone());
                    let kl = (log_p_ad.clone().exp() * (log_p_ad - log_q)).sum().reshape([1]) / n_tok;
                    let mut res_loss = Tensor::<1>::zeros([1], &x0_ad.device());
                    for (a, b_plain) in st_states.iter().zip(&wt_states) {
                        let b = Tensor::from_inner(b_plain.clone());
                        let num = (a.clone() - b.clone()).powi_scalar(2).sum_dim(1);
                        let den = b.powi_scalar(2).sum_dim(1) + 1e-8;
                        res_loss = res_loss + (num / den).mean().reshape([1]) / n_layers;
                    }
                    let total = kl + res_loss;
                    let g = total.backward();
                    for (l, (acc, leaf)) in grads.iter_mut().zip(&leaves).enumerate() {
                        if let Some(d) = leaf.grad(&g) {
                            let d = mask_columns(d, &lv.keep[l]);
                            *acc = acc.clone() + d / n_lvs;
                        }
                    }
                }
                let norm: f32 = grads.iter().map(|g| host(g.clone().powi_scalar(2).sum().reshape([1]))[0]).sum::<f32>().sqrt();
                let clip = if norm > 1.0 { 1.0 / f64::from(norm) } else { 1.0 };
                step += 1;
                let lr_scale = (step as f64 / cfg.schedule.warmup.max(1) as f64).min(1.0);
                for l in 0..downs.len() {
                    let (p, mm, vv) = adam_update(
                        downs[l].clone(),
                        grads[l].clone() * clip,
                        m_buf[l].clone(),
                        v_buf[l].clone(),
                        step,
                        cfg.schedule.rate * lr_scale,
                        DType::F32,
                    );
                    downs[l] = p;
                    m_buf[l] = mm;
                    v_buf[l] = vv;
                }
                if step % cfg.schedule.eval_every.max(1) == 0 || step == cfg.schedule.steps {
                    let (kl, res) = eval_levels(&downs, lvs);
                    history.push((step, kl));
                    match stopper.observe(step, kl) {
                        Verdict::Best => {
                            best_downs = downs.clone();
                            best_res = res;
                        }
                        Verdict::Wait => {}
                        Verdict::Stop => stopped = true,
                    }
                }
            }
            let (best_step, best_held_kl) = stopper.best();
            (
                best_downs,
                Report { steps_run: step, best_step, best_held_kl, history },
                kl0,
                best_held_kl,
                res0,
                best_res,
            )
        };

        match cfg.mode {
            AdjustMode::SharedMultiLevel => {
                let (best_downs, rep, kl0, best_kl, res0, best_res) = optimize_set(&levels);
                let delta = best_downs
                    .iter()
                    .zip(&self.teacher_downs)
                    .map(|(a, b)| a.clone() - b.clone())
                    .collect();
                let hist3: Vec<(usize, f32, f32)> = rep.history.iter().map(|&(s, k)| (s, k, best_res)).collect();
                Ok(MultiLevelOutput {
                    mode: AdjustMode::SharedMultiLevel,
                    expert_selection_only: true,
                    shared: Some(Corrections { delta }),
                    per_level: Vec::new(),
                    report: MultiLevelReport {
                        mode: AdjustMode::SharedMultiLevel,
                        target: cfg.target,
                        expert_selection_only: true,
                        thresholds,
                        initial_held_kl: kl0,
                        best_held_kl: best_kl,
                        initial_held_residual: res0,
                        best_held_residual: best_res,
                        steps_run: rep.steps_run,
                        best_step: rep.best_step,
                        history: hist3,
                    },
                })
            }
            AdjustMode::PerLevelDeltas => {
                let mut per_level = Vec::with_capacity(level_pairs.len());
                let (mut init_kl, mut best_kl, mut init_res, mut best_res) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut total_steps = 0usize;
                for (x, level) in level_pairs {
                    let (best_downs, rep, k0, kb, r0, rb) = optimize_set(std::slice::from_ref(&level));
                    let delta = best_downs
                        .iter()
                        .zip(&self.teacher_downs)
                        .map(|(a, b)| a.clone() - b.clone())
                        .collect();
                    let corrections = Corrections { delta }.for_level(&level);
                    init_kl += k0;
                    best_kl += kb;
                    init_res += r0;
                    best_res += rb;
                    total_steps += rep.steps_run;
                    per_level.push(LevelCorrection {
                        miss_threshold: x,
                        level,
                        corrections,
                        report: rep,
                    });
                }
                let n = per_level.len().max(1) as f32;
                Ok(MultiLevelOutput {
                    mode: AdjustMode::PerLevelDeltas,
                    expert_selection_only: true,
                    shared: None,
                    per_level,
                    report: MultiLevelReport {
                        mode: AdjustMode::PerLevelDeltas,
                        target: cfg.target,
                        expert_selection_only: true,
                        thresholds,
                        initial_held_kl: init_kl / n,
                        best_held_kl: best_kl / n,
                        initial_held_residual: init_res / n,
                        best_held_residual: best_res / n,
                        steps_run: total_steps,
                        best_step: total_steps,
                        history: Vec::new(),
                    },
                })
            }
        }
    }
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
        let keep = [true, true, false];
        let fire = mask_columns(fire, &keep);
        let want = fire.clone().matmul(whole.clone().transpose());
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
            let grad = mask_columns(leaf.grad(&g).expect("gradient"), &keep);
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

    fn toy_curve_and_map() -> (mummu_format::CurveSection, ExpertMap) {
        let curve = mummu_format::CurveSection {
            family: mummu_format::CurveFamily::CubicHermite,
            tangent_dim: 4,
            hierarchy: vec![
                mummu_format::CurveMissEntry { expert_id: 0, worst_miss: 0.05, unit_count: 2, native_bytes: 128, tangent_summary: vec![0.1; 4] },
                mummu_format::CurveMissEntry { expert_id: 1, worst_miss: 0.15, unit_count: 2, native_bytes: 128, tangent_summary: vec![0.2; 4] },
                mummu_format::CurveMissEntry { expert_id: 2, worst_miss: 0.40, unit_count: 2, native_bytes: 128, tangent_summary: vec![0.3; 4] },
                mummu_format::CurveMissEntry { expert_id: 3, worst_miss: 0.80, unit_count: 2, native_bytes: 128, tangent_summary: vec![0.4; 4] },
            ],
            adjust_levels: vec![mummu_format::AdjustLevel { miss_threshold: 0.0, deltas: Vec::new() }],
            coupling_hints: Vec::new(),
        };
        // 2 layers, inter = 6: neurons 0..2 always-on (-1), 2 -> expert 0, 3 -> expert 1, 4 -> expert 2, 5 -> expert 3.
        let groups = vec![
            vec![-1, -1, 0, 1, 2, 3],
            vec![-1, -1, 0, 1, 2, 3],
        ];
        (curve, ExpertMap::from_groups(&groups))
    }

    fn toy_surrogate() -> MultiLevelSurrogate {
        let dev = crate::backend::cpu_device();
        // width = 4, inter = 6, vocab = 5, 2 layers.
        let make = |vals: Vec<f32>, shape: [usize; 2]| tensor(vals, shape, &dev);
        // Correlated firings so surviving neurons can compensate for removed experts.
        let f_train_0 = vec![
            1.0,  0.5,  0.8,  0.4,  0.6,  0.3,
           -0.7,  1.2, -0.5,  0.9, -0.4,  0.7,
            0.4, -0.9,  0.3, -0.7,  0.5, -0.6,
            1.1,  0.8,  0.9,  0.6,  0.8,  0.5,
           -0.5, -0.6, -0.4, -0.5, -0.3, -0.4,
            0.9, -0.3,  0.7, -0.2,  0.6, -0.1,
        ];
        let f_train_1 = vec![
            0.6, -0.8,  0.5, -0.6,  0.4, -0.5,
            1.0,  0.4,  0.8,  0.3,  0.7,  0.2,
           -0.8,  0.9, -0.6,  0.7, -0.5,  0.6,
            0.3,  1.1,  0.2,  0.9,  0.4,  0.8,
           -0.9, -0.4, -0.7, -0.3, -0.6, -0.2,
            0.5,  0.7,  0.4,  0.5,  0.3,  0.4,
        ];
        let f_held_0 = vec![
            0.8,  0.6,  0.65,  0.5,  0.55,  0.4,
           -0.6,  1.0, -0.45,  0.8, -0.35,  0.65,
            0.5, -0.7,  0.4,  -0.55, 0.45, -0.5,
            0.9,  0.5,  0.75,  0.4,  0.65,  0.35,
        ];
        let f_held_1 = vec![
            0.7, -0.6,  0.55, -0.45,  0.45, -0.4,
            0.9,  0.5,  0.75,  0.4,   0.65,  0.3,
           -0.7,  0.8, -0.55,  0.65, -0.45,  0.55,
            0.4,  0.9,  0.3,   0.75,  0.35,  0.65,
        ];
        let down0 = vec![
            0.4, -0.2,  0.6,  0.3, -0.2,  0.1,
           -0.3,  0.5, -0.2,  0.7,  0.2, -0.1,
            0.2,  0.3,  0.5, -0.4,  0.3,  0.2,
            0.1, -0.4,  0.3,  0.5, -0.3,  0.4,
        ];
        let down1 = vec![
           -0.2,  0.4,  0.5, -0.3,  0.2,  0.1,
            0.5, -0.1,  0.4,  0.6, -0.2,  0.2,
            0.3,  0.2, -0.5,  0.4,  0.3, -0.1,
           -0.4,  0.3,  0.2, -0.5,  0.4,  0.2,
        ];
        let head = vec![
            1.0, -0.5,  0.3,  0.2,
           -0.4,  1.1, -0.2,  0.5,
            0.2,  0.3,  1.2, -0.6,
           -0.5, -0.3,  0.4,  1.0,
            0.6,  0.4, -0.5, -0.3,
        ];
        let train_x0 = vec![
            0.2, -0.1,  0.3,  0.1,
           -0.1,  0.2, -0.2,  0.3,
            0.3,  0.1, -0.1, -0.2,
            0.1, -0.3,  0.2,  0.2,
           -0.2,  0.1,  0.1, -0.1,
            0.2,  0.2, -0.3,  0.1,
        ];
        let held_x0 = vec![
            0.1, -0.2,  0.2,  0.1,
           -0.2,  0.1, -0.1,  0.2,
            0.2,  0.2, -0.2, -0.1,
            0.1, -0.1,  0.3,  0.2,
        ];
        MultiLevelSurrogate {
            teacher_downs: vec![make(down0, [4, 6]), make(down1, [4, 6])],
            head: make(head, [5, 4]),
            train_x0: make(train_x0, [6, 4]),
            train_firings: vec![make(f_train_0, [6, 6]), make(f_train_1, [6, 6])],
            held_x0: make(held_x0, [4, 4]),
            held_firings: vec![make(f_held_0, [4, 6]), make(f_held_1, [4, 6])],
        }
    }

    #[test]
    fn multi_level_shared_reduces_kl_and_residual_loss() {
        let (curve, map) = toy_curve_and_map();
        let sur = toy_surrogate();
        let cfg = MultiLevelConfig {
            mode: AdjustMode::SharedMultiLevel,
            target: AdjustTarget::DownOnly,
            schedule: Schedule { steps: 120, rate: 0.03, warmup: 5, eval_every: 10, patience: 4 },
            thresholds: vec![0.05, 0.15],
            sample_count: 2,
            expert_selection_only: true,
            seed: 7,
            delta_precision: mummu_format::Precision::F16,
        };
        let out = sur.optimize(&curve, &map, &cfg).expect("shared multi-level optimize");
        assert!(out.expert_selection_only);
        assert!(out.shared.is_some());
        assert!(
            out.report.best_held_kl < out.report.initial_held_kl * 0.5,
            "held-out KL should drop significantly: {} -> {}",
            out.report.initial_held_kl,
            out.report.best_held_kl
        );
        assert!(
            out.report.best_held_residual < out.report.initial_held_residual * 0.5,
            "held-out residual L2 should drop significantly: {} -> {}",
            out.report.initial_held_residual,
            out.report.best_held_residual
        );

        // Export to mummu_format::AdjustLevel and verify CurveSection::validate().
        let (adj_levels, payload) = out.export_adjust_levels("submoe.ffn", mummu_format::Precision::F16, 0);
        assert_eq!(adj_levels.len(), 1);
        assert_eq!(adj_levels[0].deltas.len(), 2);
        assert!(!payload.is_empty());
        let mut exported_curve = curve;
        exported_curve.adjust_levels = adj_levels;
        exported_curve.validate().expect("exported curve section valid");
    }

    #[test]
    fn multi_level_per_level_deltas_export_and_mask_switched_off_columns() {
        let (curve, map) = toy_curve_and_map();
        let sur = toy_surrogate();
        let cfg = MultiLevelConfig {
            mode: AdjustMode::PerLevelDeltas,
            target: AdjustTarget::DownOnly,
            schedule: Schedule { steps: 80, rate: 0.03, warmup: 5, eval_every: 10, patience: 4 },
            thresholds: vec![0.05, 0.15, 0.40],
            sample_count: 3,
            expert_selection_only: true,
            seed: 11,
            delta_precision: mummu_format::Precision::F32,
        };
        let out = sur.optimize(&curve, &map, &cfg).expect("per-level optimize");
        assert_eq!(out.per_level.len(), 3);
        assert!(out.shared.is_none());
        assert!(out.report.best_held_kl < out.report.initial_held_kl);

        // Switched-off columns in every per-level delta must be exactly zero.
        for lc in &out.per_level {
            for (l, d) in lc.corrections.delta.iter().enumerate() {
                let vals = host(d.clone());
                let [width, inter] = d.dims();
                for r in 0..width {
                    for c in 0..inter {
                        if !lc.level.keep[l][c] {
                            assert_eq!(vals[r * inter + c], 0.0, "level {} layer {} col {} moved", lc.miss_threshold, l, c);
                        }
                    }
                }
            }
        }

        // Export to mummu_format::AdjustLevel descriptors with 64B alignment.
        let (adj_levels, payload) = out.export_adjust_levels("submoe.ffn", mummu_format::Precision::F32, 64);
        assert_eq!(adj_levels.len(), 3);
        for (adj, lc) in adj_levels.iter().zip(&out.per_level) {
            assert_eq!(adj.miss_threshold, lc.miss_threshold);
            assert_eq!(adj.deltas.len(), 2);
            for d in &adj.deltas {
                assert_eq!(d.span.offset % mummu_format::CACHE_ALIGN, 0);
                assert_eq!(d.shape, vec![4, 6]);
                assert_eq!(d.span.len, 4 * 6 * 4);
                assert!(d.span.offset + d.span.len <= 64 + payload.len() as u64);
            }
        }
        let mut exported_curve = curve;
        exported_curve.adjust_levels = adj_levels;
        exported_curve.validate().expect("per-level curve section valid");
    }

    #[test]
    fn multi_level_enforces_expert_selection_only_and_uniform_sampling() {
        let (curve, map) = toy_curve_and_map();
        let bad_cfg = MultiLevelConfig { expert_selection_only: false, ..MultiLevelConfig::default() };
        assert!(bad_cfg.validate().is_err(), "must reject expert_selection_only = false");

        let sampled = sample_thresholds(&curve, 4);
        assert_eq!(sampled.len(), 4);
        assert!(sampled[0] < 0.0, "first sampled threshold keeps all experts active");
        // Strictly increasing thresholds -> strictly nested masks along H.
        let masks: Vec<Level> = sampled.iter().map(|&x| map.mask_for_threshold(&curve, x)).collect();
        for pair in masks.windows(2) {
            assert!(pair[0].kept(0) > pair[1].kept(0), "masks must be strictly nested along H");
        }
    }

    #[test]
    fn multi_level_early_stops_and_restores_best_checkpoint() {
        let (curve, map) = toy_curve_and_map();
        let mut sur = toy_surrogate();
        // Make held-out firings opposite-sign so large aggressive LR quickly overshoots and worsens held-out KL.
        let dev = crate::backend::cpu_device();
        sur.held_firings = vec![
            tensor(vec![
                -1.0,  0.5, -0.8,  0.4, -0.6,  0.3,
                 0.7, -1.2,  0.5, -0.9,  0.4, -0.7,
                -0.4,  0.9, -0.3,  0.7, -0.5,  0.6,
                -1.1, -0.8, -0.9, -0.6, -0.8, -0.5,
            ], [4, 6], &dev),
            tensor(vec![
                -0.6,  0.8, -0.5,  0.6, -0.4,  0.5,
                -1.0, -0.4, -0.8, -0.3, -0.7, -0.2,
                 0.8, -0.9,  0.6, -0.7,  0.5, -0.6,
                -0.3, -1.1, -0.2, -0.9, -0.4, -0.8,
            ], [4, 6], &dev),
        ];
        let cfg = MultiLevelConfig {
            mode: AdjustMode::SharedMultiLevel,
            target: AdjustTarget::DownOnly,
            schedule: Schedule { steps: 200, rate: 0.2, warmup: 1, eval_every: 5, patience: 2 },
            thresholds: vec![0.15],
            sample_count: 1,
            expert_selection_only: true,
            seed: 3,
            delta_precision: mummu_format::Precision::F32,
        };
        let out = sur.optimize(&curve, &map, &cfg).expect("early-stop optimize");
        assert!(out.report.steps_run < cfg.schedule.steps, "should early-stop before max steps: {}", out.report.steps_run);
        assert!(out.report.best_step < out.report.steps_run, "best_step ({}) should precede stop step ({})", out.report.best_step, out.report.steps_run);
        // Verify restored shared weights match the recorded best held-out KL.
        let shared = out.shared.as_ref().expect("shared corrections");
        let restored_downs: Vec<Tensor<2>> = sur
            .teacher_downs
            .iter()
            .zip(&shared.delta)
            .map(|(w, d)| w.clone() + d.clone())
            .collect();
        let level = map.mask_for_threshold(&curve, 0.15);
        let (restored_kl, _) = sur.loss_for_level(&restored_downs, &level, &sur.held_x0, &sur.held_firings);
        assert!(
            (restored_kl - out.report.best_held_kl).abs() < 1e-4,
            "restored checkpoint KL ({restored_kl}) must match best_held_kl ({})",
            out.report.best_held_kl
        );
    }
}
