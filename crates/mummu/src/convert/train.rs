//! Training the split model against the whole one. The router and every
//! feed-forward weight learn together by back-propagation (burn's autodiff):
//! the whole model's answers (KL) and its state after every layer. A term
//! keeps every path in use. An expert the router does not pick contributes
//! nothing; during training every expert is computed so its gradient exists,
//! but only the chosen ones reach the output.

use burn::tensor::{DType, Tensor, activation};

use super::group::ALWAYS;
use super::teacher::{Teacher, Watch};
use super::util::{host, ints, tensor};

/// The split model's own weights, on the plain (non-autodiff) device.
pub struct Moe {
    pub experts: usize,
    pub k: usize,
    /// Layers one router choice covers.
    pub block: usize,
    /// Per layer: core gate, up `[core, width]`, down `[width, core]`; expert
    /// gate, up, down `[e, h, width]`.
    pub weights: Vec<[Tensor<3>; 6]>,
    /// Per block: `[e, width]`.
    pub routers: Vec<Tensor<2>>,
}

/// Indices of the neurons of `g` equal to `v`.
fn of(g: &[i32], v: i32) -> Vec<i64> {
    g.iter().enumerate().filter(|&(_, &x)| x == v).map(|(i, _)| i as i64).collect()
}

impl Moe {
    /// Split `m`'s feed-forward weights by `group`; each expert's down weights
    /// start multiplied by `k`, so the start is a plain sum of the chosen experts.
    #[must_use]
    pub fn new(m: &Teacher, group: &[Vec<i32>], experts: usize, k: usize, block: usize) -> Self {
        let dev = &m.device;
        let weights = group
            .iter()
            .enumerate()
            .map(|(l, g)| {
                let f = m.ffn(l);
                let core = of(g, ALWAYS);
                // Widths padded with all-zero neurons to a multiple of 8, so the
                // card's matmuls get rows aligned to 16 bytes.
                let align = |n: usize| n.div_ceil(8) * 8;
                let (cg, cu, cd) = if core.is_empty() {
                    // Purely routed v2 groups have zero forced ALWAYS neurons;
                    // a 1-row all-zero stub contributes exact 0.0 without empty-tensor reshape panics.
                    (
                        Tensor::<3>::zeros([1, 1, m.width], dev),
                        Tensor::<3>::zeros([1, 1, m.width], dev),
                        Tensor::<3>::zeros([1, m.width, 1], dev),
                    )
                } else {
                    let ci = ints(core.clone(), [core.len()], dev);
                    let cpad = align(core.len()) - core.len();
                    let zrows = |r: usize| Tensor::<2>::zeros([r, m.width], dev);
                    let pad_rows = |t: Tensor<2>| if cpad == 0 { t } else { Tensor::cat(vec![t, zrows(cpad)], 0) };
                    (
                        pad_rows(f.gate.clone().select(0, ci.clone())).unsqueeze::<3>(),
                        pad_rows(f.up.clone().select(0, ci.clone())).unsqueeze::<3>(),
                        pad_rows(f.down.clone().select(1, ci).transpose()).transpose().unsqueeze::<3>(),
                    )
                };
                // Experts of any width: each padded with neurons that give nothing
                // (all-zero rows) up to the widest, so the banks stay rectangular.
                let each: Vec<Vec<i64>> = (0..experts as i32).map(|e| of(g, e)).collect();
                let h = align(each.iter().map(Vec::len).max().unwrap_or(0).max(1));
                let width = m.width;
                let pad = |w: &Tensor<2>, rows: &[i64]| -> Tensor<2> {
                    let got: Option<Tensor<2>> = (!rows.is_empty()).then(|| w.clone().select(0, ints(rows.to_vec(), [rows.len()], dev)));
                    let zero = (rows.len() < h).then(|| Tensor::<2>::zeros([h - rows.len(), width], dev));
                    match (got, zero) {
                        (Some(a), Some(z)) => Tensor::cat(vec![a, z], 0),
                        (Some(a), None) => a,
                        (None, Some(z)) => z,
                        (None, None) => unreachable!(),
                    }
                };
                let down_t = f.down.clone().transpose();
                let eg = Tensor::stack::<3>(each.iter().map(|r| pad(&f.gate, r)).collect(), 0);
                let eu = Tensor::stack::<3>(each.iter().map(|r| pad(&f.up, r)).collect(), 0);
                let ed = Tensor::stack::<3>(each.iter().map(|r| pad(&down_t, r)).collect(), 0);
                [cg, cu, cd, eg, eu, ed]
            })
            .collect();
        let routers = (0..group.len().div_ceil(block)).map(|_| Tensor::zeros([experts, m.width], dev)).collect();
        Self { experts, k, block, weights, routers }
    }

    /// Every tensor that learns, in one list (routers last).
    #[must_use]
    pub fn params(&self) -> Vec<Tensor<3>> {
        let mut v: Vec<Tensor<3>> = self.weights.iter().flat_map(|w| w.iter().cloned()).collect();
        v.extend(self.routers.iter().map(|r| r.clone().unsqueeze::<3>()));
        v
    }

    /// Put back a list in the order of [`Moe::params`].
    pub fn set(&mut self, v: Vec<Tensor<3>>) {
        let mut it = v.into_iter();
        for w in &mut self.weights {
            for t in w.iter_mut() {
                *t = it.next().unwrap();
            }
        }
        for r in &mut self.routers {
            *r = it.next().unwrap().squeeze_dim(0);
        }
    }
}

/// The split model's feed-forward part on one forward pass: its weights (on
/// whatever device the pass runs), and the last router choice.
struct Pass<'a> {
    act: super::teacher::Act,
    w: &'a [Vec<Tensor<3>>],
    routers: &'a [Tensor<2>],
    k: usize,
    block: usize,
    cur: Option<Tensor<3>>,
    /// Per block: chosen share (no gradient) and mean score, `[e]` each.
    seen: Vec<(Tensor<1>, Tensor<1>)>,
}

impl Pass<'_> {
    fn ffn(&mut self, l: usize, x: Tensor<3>) -> Tensor<3> {
        let [n, t, d] = x.dims();
        let w = &self.w[l];
        let gate = self.act;
        let act = |a: Tensor<3>| gate.apply(a);
        let lin = |x: &Tensor<3>, m: &Tensor<3>| x.clone().matmul(m.clone().squeeze_dim::<2>(0).transpose().unsqueeze());
        let core = (act(lin(&x, &w[0])) * lin(&x, &w[1])).matmul(w[2].clone().squeeze_dim::<2>(0).transpose().unsqueeze());
        if l % self.block == 0 {
            let logits = x.clone().matmul(self.routers[l / self.block].clone().transpose().unsqueeze());
            let e = logits.dims()[2];
            // Which experts: chosen without a gradient (burn's autodiff has no top-k), as in PyTorch.
            let det = logits.clone().no_grad();
            let kth = det.clone().topk(self.k, 2).min_dim(2);
            let pick = det.greater_equal(kth.repeat_dim(2, e)).float();
            let chosen = if logits.device().is_autodiff() { Tensor::from_inner(pick) } else { pick }.greater_elem(0.5);
            // Mummu v2 `selection_only = true`: router selects top-k experts with exact weight 1.0
            // (zero softmax amplification/attenuation; guarantees exact dense parity at k == E).
            let p = chosen.clone().float();
            let share = chosen.float().detach().mean_dim(0).mean_dim(1).reshape([e]);
            let mean = activation::softmax(logits, 2).mean_dim(0).mean_dim(1).reshape([e]);
            self.seen.push((share, mean));
            self.cur = Some(p);
        }
        let p = self.cur.clone().unwrap();
        let e = w[3].dims()[0];
        // [n*t, d] against every expert: [e, n*t, h].
        let xs = x.reshape([1, n * t, d]);
        let h = act(xs.clone().matmul(w[3].clone().swap_dims(1, 2))) * xs.matmul(w[4].clone().swap_dims(1, 2));
        let h = if std::env::var("ORACLE").is_ok_and(|v| v == "neuron") {
            // The ceiling for any grouping: per token, the k/e share of routed
            // neurons with the largest contribution, wherever they sit.
            let (eh, hh) = (h.dims()[0], h.dims()[2]);
            let dn = w[5].clone().no_grad().powf_scalar(2.0).sum_dim(2).sqrt().swap_dims(1, 2); // [e, 1, h]
            let size = (h.clone().no_grad().abs() * dn).swap_dims(0, 1).reshape([n * t, eh * hh]);
            let keep = eh * hh * self.k / eh;
            let kth = size.clone().topk(keep, 1).min_dim(1);
            let mask = size.greater_equal(kth.repeat_dim(1, eh * hh)).float().reshape([n * t, eh, hh]).swap_dims(0, 1);
            h * mask
        } else {
            h
        };
        let y = h.matmul(w[5].clone()); // [e, n*t, d]
        let mut pe = p.reshape([n * t, e]).transpose().unsqueeze_dim::<3>(2); // [e, n*t, 1]
        if std::env::var("ORACLE").is_ok_and(|v| v == "neuron") {
            pe = pe.ones_like(); // every expert, each kept neuron counted once
        }
        if std::env::var("ORACLE").is_ok_and(|v| v == "budget") {
            // The best this grouping could do with experts of any width: per
            // token and layer, experts by output per neuron, kept until k/e of
            // the routed neurons run (at least two experts).
            let widths: Vec<f32> = host(w[3].clone().no_grad().abs().sum_dim(2).greater_elem(0.0).float().sum_dim(1).reshape([e]));
            let total: f32 = widths.iter().sum();
            let budget = total * self.k as f32 / e as f32;
            let size = host(y.clone().no_grad().powf_scalar(2.0).sum_dim(2).sqrt().reshape([e, n * t]));
            let rows = n * t;
            let mut mask = vec![0.0f32; e * rows];
            for r in 0..rows {
                let mut order: Vec<usize> = (0..e).filter(|&j| widths[j] > 0.0).collect();
                order.sort_by(|&a, &b| (size[b * rows + r] / widths[b]).total_cmp(&(size[a * rows + r] / widths[a])));
                let mut used = 0.0;
                for (c, &j) in order.iter().enumerate() {
                    if c > 1 && used + widths[j] > budget {
                        continue;
                    }
                    used += widths[j];
                    mask[j * rows + r] = 1.0;
                }
            }
            let m = super::util::tensor(mask, [e, rows, 1], &y.device());
            pe = if y.device().is_autodiff() { Tensor::from_inner(m) } else { m };
        } else if std::env::var("ORACLE").is_ok_and(|v| v != "neuron") {
            // The best this grouping could do: per token and layer, the k experts
            // with the largest output, each counted once.
            let size = y.clone().no_grad().powf_scalar(2.0).sum_dim(2); // [e, n*t, 1]
            let kth = size.clone().topk(self.k, 0).min_dim(0);
            pe = size.greater_equal(kth.repeat_dim(0, e)).float();
        }
        core + (y * pe).sum_dim(0).reshape([n, t, d])
    }
}

struct Keep(Vec<Tensor<3>>);
impl Watch for Keep {
    fn after(&mut self, _l: usize, x: &Tensor<3>) {
        self.0.push(x.clone());
    }
}

/// How training goes.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub steps: usize,
    pub rate: f64,
    pub router_rate: f64,
    pub warmup: usize,
    pub balance: f64,
}

impl Default for Schedule {
    fn default() -> Self {
        Self { steps: 4000, rate: 3e-5, router_rate: 1e-3, warmup: 100, balance: 0.01 }
    }
}

/// Adam's running moments, one pair a parameter, kept in bf16 when the
/// parameters pass a gibibyte in f32 (so the larger models fit the card).
pub struct Adam {
    m: Vec<Tensor<3>>,
    v: Vec<Tensor<3>>,
    pub step: usize,
    kept: DType,
}

fn kept_type(p: &[Tensor<3>]) -> DType {
    let bytes: usize = p.iter().map(|t| t.dims().iter().product::<usize>() * 4).sum();
    if bytes > 1 << 30 { DType::BF16 } else { DType::F32 }
}

impl Adam {
    #[must_use]
    pub fn new(moe: &Moe) -> Self {
        let p = moe.params();
        let kept = kept_type(&p);
        Self { m: p.iter().map(|t| Tensor::zeros_like(t).cast(kept)).collect(), v: p.iter().map(|t| Tensor::zeros_like(t).cast(kept)).collect(), step: 0, kept }
    }
}

impl Adam {
    /// Keep the moments and the step in `dir` (`adam.m.<i>.bin`, `adam.v.<i>.bin`, `adam.txt`).
    ///
    /// # Errors
    /// A file cannot be written.
    pub fn save(&self, dir: &std::path::Path) -> Result<(), String> {
        super::util::save_list(dir, "adam.m", &self.m)?;
        super::util::save_list(dir, "adam.v", &self.v)?;
        std::fs::write(dir.join("adam.txt"), self.step.to_string()).map_err(|e| e.to_string())
    }

    /// Read back what [`Adam::save`] kept; the shapes come from `moe`.
    ///
    /// # Errors
    /// A file is missing or the wrong size.
    pub fn load(dir: &std::path::Path, moe: &Moe) -> Result<Self, String> {
        let p = moe.params();
        let step = std::fs::read_to_string(dir.join("adam.txt")).map_err(|e| e.to_string())?.trim().parse().map_err(|e| format!("adam.txt: {e}"))?;
        let kept = kept_type(&p);
        let back = |v: Vec<Tensor<3>>| v.into_iter().map(|t| t.cast(kept)).collect();
        Ok(Self { m: back(super::util::load_list(dir, "adam.m", &p)?), v: back(super::util::load_list(dir, "adam.v", &p)?), step, kept })
    }
}

impl Moe {
    /// Keep every learned tensor in `dir` (`moe.<i>.bin`, raw f32).
    ///
    /// # Errors
    /// A file cannot be written.
    pub fn save(&self, dir: &std::path::Path) -> Result<(), String> {
        super::util::save_list(dir, "moe", &self.params())
    }

    /// Read back what [`Moe::save`] kept into this (already split) model.
    ///
    /// # Errors
    /// A file is missing or the wrong size.
    pub fn load(&mut self, dir: &std::path::Path) -> Result<(), String> {
        let v = super::util::load_list(dir, "moe", &self.params())?;
        self.set(v);
        Ok(())
    }

    /// Weights trained with `trained_k` experts on, used with `self.k`: the
    /// chosen weights sum to one, so each expert's down part was scaled by the
    /// count it was trained at; scale it to the count now.
    pub fn rescale_from(&mut self, trained_k: usize) {
        let f = self.k as f64 / trained_k as f64;
        for w in &mut self.weights {
            w[5] = w[5].clone() * f;
        }
    }
}

/// Log-probabilities of the next token after `ids` (BOS first), from the
/// split model: only the chosen experts reach the output.
#[must_use]
pub fn next_logprobs(m: &Teacher, moe: &Moe, ids: &[i32]) -> Vec<f32> {
    let t = ids.len();
    let dev = &m.device;
    let w: Vec<Vec<Tensor<3>>> = moe.weights.iter().map(|w| w.to_vec()).collect();
    let mut pass = Pass { act: m.act, w: &w, routers: &moe.routers, k: moe.k, block: moe.block, cur: None, seen: Vec::new() };
    let mut x = m.embed(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], dev));
    for l in 0..m.layers() {
        x = m.layer(l, x, |h| pass.ffn(l, h));
    }
    host(m.head(x.slice([0..1, t - 1..t, 0..m.width])))
}

/// Log-probabilities at every position of `ids`, `[t, vocab]`, from the split model.
#[must_use]
pub fn all_logprobs(m: &Teacher, moe: &Moe, ids: &[i32]) -> Vec<f32> {
    let t = ids.len();
    let w: Vec<Vec<Tensor<3>>> = moe.weights.iter().map(|w| w.to_vec()).collect();
    let mut pass = Pass { act: m.act, w: &w, routers: &moe.routers, k: moe.k, block: moe.block, cur: None, seen: Vec::new() };
    let mut x = m.embed(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device));
    for l in 0..m.layers() {
        x = m.layer(l, x, |h| pass.ffn(l, h));
    }
    host(m.head(x))
}

/// The state after the last layer, `[1, t, width]`, from the split model
/// (what an embedder pools and a reranker reads).
#[must_use]
pub fn split_body(m: &Teacher, moe: &Moe, ids: &[i32]) -> Tensor<3> {
    let t = ids.len();
    let w: Vec<Vec<Tensor<3>>> = moe.weights.iter().map(|w| w.to_vec()).collect();
    let mut pass = Pass { act: m.act, w: &w, routers: &moe.routers, k: moe.k, block: moe.block, cur: None, seen: Vec::new() };
    let mut x = m.embed(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device));
    for l in 0..m.layers() {
        x = m.layer(l, x, |h| pass.ffn(l, h));
    }
    x
}

/// The same from the whole model.
#[must_use]
pub fn whole_logprobs(m: &Teacher, ids: &[i32]) -> Vec<f32> {
    struct Quiet;
    impl Watch for Quiet {}
    let t = ids.len();
    let x = m.body(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device), &mut Quiet);
    host(m.head(x.slice([0..1, t - 1..t, 0..m.width])))
}

/// What a step measured.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub kl: f32,
    pub shape: f32,
    pub least_used: f32,
}

/// One step on `batch` (each passage BOS first): the whole model `m` (plain
/// device) teaches; `ad` is the same model opened on `m.device.autodiff()`.
pub fn step(m: &Teacher, ad: &Teacher, moe: &mut Moe, adam: &mut Adam, batch: &[Vec<i32>], s: &Schedule) -> Step {
    let dev = &m.device;
    let addev = &ad.device;
    let params = moe.params();
    let n_router = moe.routers.len();
    let mut grads: Vec<Tensor<3>> = params.iter().map(Tensor::zeros_like).collect();
    let (mut kl_sum, mut shape_sum, mut least) = (0.0f32, 0.0f32, 1.0f32);
    for seq in batch {
        let t = seq.len();
        let ids = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], dev);
        let mut kept = Keep(Vec::new());
        let whole = m.body(&ids, &mut kept);
        let want = m.head(whole.slice([0..1, 1..t - 1, 0..m.width])); // [1, t-2, vocab] on the plain device
        // Leaves on the autodiff device.
        let leaves: Vec<Tensor<3>> = params.iter().map(|p| Tensor::from_inner(p.clone()).require_grad()).collect();
        let per = 6;
        let w: Vec<Vec<Tensor<3>>> = leaves[..leaves.len() - n_router].chunks(per).map(<[Tensor<3>]>::to_vec).collect();
        let routers: Vec<Tensor<2>> = leaves[leaves.len() - n_router..].iter().map(|r| r.clone().squeeze_dim(0)).collect();
        let mut pass = Pass { act: m.act, w: &w, routers: &routers, k: moe.k, block: moe.block, cur: None, seen: Vec::new() };
        let ids_ad = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], addev);
        let mut x = ad.embed(&ids_ad);
        let mut shape = Tensor::<1>::zeros([1], addev);
        let layers = ad.layers();
        for l in 0..layers {
            x = ad.layer(l, x, |h| pass.ffn(l, h));
            let b = Tensor::from_inner(kept.0[l].clone()).slice([0..1, 1..t, 0..m.width]);
            let a = x.clone().slice([0..1, 1..t, 0..m.width]);
            let rel = (a - b.clone()).powi_scalar(2).sum_dim(2) / b.powi_scalar(2).sum_dim(2);
            shape = shape + rel.mean().reshape([1]) / layers as f64;
        }
        // The answers' gradient at the last state, 64 positions at a time (the
        // logits of all 510 at once do not fit), then sent back through every
        // layer in one pass: the same gradient as one whole backward.
        let xd = Tensor::from_inner(x.clone().no_grad()).require_grad();
        let mut gx = Tensor::<3>::zeros([1, t, m.width], dev);
        let mut kl_val = 0.0f32;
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
            kl_val += host(kc.no_grad().reshape([1]))[0];
            i = j;
        }
        let kl = (x * Tensor::from_inner(gx)).sum();
        let mut spread = Tensor::<1>::zeros([1], addev);
        for (share, mean) in &pass.seen {
            spread = spread + (share.clone() * mean.clone()).sum().reshape([1]) * (moe.experts as f64 / moe.k as f64);
        }
        let loss = kl.clone().reshape([1]) + shape.clone() + spread * s.balance;
        let g = loss.backward();
        for (acc, leaf) in grads.iter_mut().zip(&leaves) {
            if let Some(d) = leaf.grad(&g) {
                *acc = acc.clone() + d.no_grad() / batch.len() as f64;
            }
        }
        kl_sum += kl_val / batch.len() as f32;
        shape_sum += host(shape.no_grad())[0] / batch.len() as f32;
        for (share, _) in pass.seen {
            least = least.min(host(share.no_grad().min())[0]);
        }
    }
    // Clip the whole gradient to length 1, then Adam (betas 0.9, 0.99).
    let norm: f32 = grads.iter().map(|g| host(g.clone().powi_scalar(2).sum())[0]).sum::<f32>().sqrt();
    let clip = if norm > 1.0 { 1.0 / f64::from(norm) } else { 1.0 };
    adam.step += 1;
    let st = adam.step;
    let f = (st as f64 / s.warmup as f64).min(1.0) * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * (st - 1) as f64 / s.steps as f64).cos()));
    let (b1, b2, eps) = (0.9f64, 0.99f64, 1e-8f64);
    let n = params.len();
    let mut new = Vec::with_capacity(n);
    for (i, (p, g)) in params.into_iter().zip(grads).enumerate() {
        let g = g * clip;
        let m = adam.m[i].clone().cast(DType::F32) * b1 + g.clone() * (1.0 - b1);
        let v = adam.v[i].clone().cast(DType::F32) * b2 + g.powi_scalar(2) * (1.0 - b2);
        let mh = m.clone() / (1.0 - b1.powi(st as i32));
        let vh = v.clone() / (1.0 - b2.powi(st as i32));
        adam.m[i] = m.cast(adam.kept);
        adam.v[i] = v.cast(adam.kept);
        let rate = if i >= n - n_router { s.router_rate } else { s.rate } * f;
        new.push(p - mh / (vh.sqrt() + eps) * rate);
    }
    moe.set(new);
    Step { kl: kl_sum, shape: shape_sum, least_used: least }
}

/// Start each router from a least-squares fit of the log-size of every
/// path's output summed over its block, on `runs`.
pub fn fit_router(m: &Teacher, moe: &mut Moe, runs: &[Vec<i32>]) {
    let (layers, d, e, b) = (m.layers(), m.width, moe.experts, moe.block);
    let blocks = layers.div_ceil(b);
    let mut ata = vec![vec![0.0f64; d * d]; blocks];
    let mut aty = vec![vec![0.0f64; d * e]; blocks];
    struct Look<'a> {
        moe: &'a Moe,
        act: super::teacher::Act,
        b: usize,
        xs: Vec<Vec<f32>>,
        give: Option<Tensor<2>>,
        ys: Vec<Vec<f32>>,
    }
    impl Watch for Look<'_> {
        fn fired(&mut self, l: usize, x: &Tensor<3>, _fire: &Tensor<3>) {
            let [_, t, d] = x.dims();
            // Include position 0 (BOS / attention-sink token!) so a purely routed
            // router learns to route position 0 to the expert(s) holding sink neurons
            // instead of dropping them and corrupting the KV cache for the entire sequence.
            let xs: Tensor<2> = x.clone().slice([0..1, 0..t, 0..d]).reshape([t, d]);
            if l % self.b == 0 {
                self.xs.push(host(xs.clone()));
                self.give = None;
            }
            let w = &self.moe.weights[l];
            let x3 = xs.unsqueeze::<3>();
            let h = self.act.apply(x3.clone().matmul(w[3].clone().swap_dims(1, 2))) * x3.matmul(w[4].clone().swap_dims(1, 2));
            let norm: Tensor<2> = h.matmul(w[5].clone()).powi_scalar(2).sum_dim(2).sqrt().squeeze_dim(2).transpose(); // [t-1, e]
            self.give = Some(match self.give.take() {
                Some(g) => g + norm,
                None => norm,
            });
            if (l + 1) % self.b == 0 || l + 1 == self.moe.weights.len() {
                let y = self.give.take().unwrap().clamp_min(1e-6).log();
                let y = y.clone() - y.mean_dim(1);
                self.ys.push(host(y));
            }
        }
    }
    for seq in runs {
        let t = seq.len();
        let ids = ints(seq.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
        let mut look = Look { moe, act: m.act, b, xs: Vec::new(), give: None, ys: Vec::new() };
        let _ = m.body(&ids, &mut look);
        for blk in 0..blocks {
            let (x, y) = (&look.xs[blk], &look.ys[blk]);
            let rows = x.len() / d;
            for r in 0..rows {
                let xr = &x[r * d..(r + 1) * d];
                let yr = &y[r * e..(r + 1) * e];
                for i in 0..d {
                    let xi = f64::from(xr[i]);
                    for j in 0..d {
                        ata[blk][i * d + j] += xi * f64::from(xr[j]);
                    }
                    for j in 0..e {
                        aty[blk][i * e + j] += xi * f64::from(yr[j]);
                    }
                }
            }
        }
    }
    for blk in 0..blocks {
        let bad = ata[blk].iter().chain(&aty[blk]).filter(|v| !v.is_finite()).count();
        if bad > 0 {
            // A state or an expert's output that is not a number on some token: left out of the fit.
            eprintln!("router fit, block {blk}: {bad} sums not finite, set to zero");
            ata[blk].iter_mut().chain(aty[blk].iter_mut()).filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
        }
        let w = solve(&mut ata[blk], &aty[blk], d, e, 1.0);
        // w is [d, e]; the router is [e, d].
        let mut r = vec![0.0f32; e * d];
        for i in 0..d {
            for j in 0..e {
                r[j * d + i] = w[i * e + j] as f32;
            }
        }
        // Scaled down so the chosen experts start with almost equal weights
        // (each then counts once, as in the whole model); the order, and so
        // the choice, is the fit's.
        let scale: f32 = std::env::var("ROUTER_SCALE").ok().map_or(1.0, |v| v.parse().unwrap());
        moe.routers[blk] = tensor(r.into_iter().map(|v| v * scale).collect(), [e, d], &m.device);
    }
}

/// `(A + ridge I) X = B` by Cholesky, `A` `[d, d]` symmetric, `B` `[d, e]`.
fn solve(a: &mut [f64], b: &[f64], d: usize, e: usize, ridge: f64) -> Vec<f64> {
    for i in 0..d {
        a[i * d + i] += ridge;
    }
    for j in 0..d {
        let mut s = a[j * d + j];
        for k in 0..j {
            s -= a[j * d + k] * a[j * d + k];
        }
        let l = s.max(1e-12).sqrt();
        a[j * d + j] = l;
        for i in j + 1..d {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= a[i * d + k] * a[j * d + k];
            }
            a[i * d + j] = s / l;
        }
    }
    let mut x = b.to_vec();
    for c in 0..e {
        for i in 0..d {
            let mut s = x[i * e + c];
            for k in 0..i {
                s -= a[i * d + k] * x[k * e + c];
            }
            x[i * e + c] = s / a[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = x[i * e + c];
            for k in i + 1..d {
                s -= a[k * d + i] * x[k * e + c];
            }
            x[i * e + c] = s / a[i * d + i];
        }
    }
    x
}

/// Per layer, how far the split feed-forward part is from the whole one on
/// the whole model's own states: `|split - whole| / |whole|` over `ids`.
#[must_use]
pub fn ffn_gap(m: &Teacher, moe: &Moe, ids: &[i32]) -> Vec<f32> {
    struct Gap<'a, 'b> {
        m: &'a Teacher,
        pass: Pass<'b>,
        out: Vec<f32>,
    }
    impl Watch for Gap<'_, '_> {
        fn fired(&mut self, l: usize, x: &Tensor<3>, fire: &Tensor<3>) {
            let whole = fire.clone().matmul(self.m.ffn(l).down.clone().transpose().unsqueeze());
            let split = self.pass.ffn(l, x.clone());
            let num = host((split - whole.clone()).powi_scalar(2).sum().sqrt())[0];
            let den = host(whole.powi_scalar(2).sum().sqrt())[0];
            self.out.push(num / den.max(1e-20));
        }
    }
    let t = ids.len();
    let w: Vec<Vec<Tensor<3>>> = moe.weights.iter().map(|w| w.to_vec()).collect();
    let pass = Pass { act: m.act, w: &w, routers: &moe.routers, k: moe.k, block: moe.block, cur: None, seen: Vec::new() };
    let mut gap = Gap { m, pass, out: Vec::new() };
    let _ = m.body(&ints(ids.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device), &mut gap);
    gap.out
}


// ============================================================================
// Mummu v2 — AESB Stage 3A: adaptive `expert_route_block` boundary discovery
// & ridge router fit.
//
// Partition {0, ..., L-1} into contiguous routed blocks B_0, ..., B_{M-1}.
// A block starting at l_0 keeps absorbing layer l > l_0 while a closed-form
// ridge router fitted on the block-entry states x̂_{l_0,s} (fit stream),
// predicting layer l's centered log L2 expert output norms, captures almost
// as much expert importance on the validation stream V as a local router
// fitted on x̂_{l,s} itself: the capture gap (local minus block-entry, mean
// per-token top-k share of expert output norm on V) stays at or below
// epsilon_block. The first layer whose gap exceeds epsilon_block closes the
// block and starts the next one. Each block's final router R_m in R^{E x d}
// is then refit by pooled ridge regression over every layer in B_m (entry
// states repeated per layer), warm-started from the Stage 2B prototypes
// r_{m,e}: for a closed-form ridge the warm start is the prior mean, i.e.
// the penalty is lambda * ||R_m - R_0||_F^2 with R_0's rows r_{m,e}, giving
// R_m^T = (X^T X + lambda I)^{-1} (X^T Y + lambda R_0^T).
// ============================================================================

use faer::linalg::solvers::Solve as _;
use faer::{Mat, Side};

/// Configuration for Stage 3A adaptive `expert_route_block` discovery.
#[derive(Debug, Clone, Copy)]
pub struct RouteBlockConfig {
    /// Capture-gap threshold epsilon_block: layer `l` joins the open block
    /// while its validation capture gap does not exceed this fraction.
    pub epsilon_block: f64,
    /// Experts the router picks per token when measuring importance capture.
    pub top_k: usize,
    /// Ridge penalty lambda in the normal equations. Entry states are unit
    /// rows, so the Gram trace is the fit-token count and the effective
    /// shrinkage is roughly `ridge_lambda / fit_tokens`. Floored at `1e-8`
    /// so the Cholesky factor always exists.
    pub ridge_lambda: f64,
}

impl Default for RouteBlockConfig {
    fn default() -> Self {
        Self { epsilon_block: 0.01, top_k: 2, ridge_lambda: 1.0 }
    }
}

/// One layer's Stage 3A inputs: entry states and per-expert output norms on
/// the fit stream and on the held-out validation stream V. Token `s` is the
/// same token at every layer (aligned streams), and every layer shares the
/// fit/held token counts, the expert count `E`, and the hidden dim `d`.
#[derive(Debug, Clone)]
pub struct RouteBlockLayer {
    pub layer: usize,
    /// Normalized entry states x̂_{l,s} on the fit stream, `[fit_tokens, d]`
    /// (re-normalized defensively, so raw `x` is also accepted).
    pub fit_x_hat: Vec<f32>,
    /// Normalized entry states x̂_{l,s} on V, `[held_tokens, d]`.
    pub held_x_hat: Vec<f32>,
    /// L2 expert output norms ||y_{l,e,s}||_2 on the fit stream,
    /// `[fit_tokens, E]`. Zero for a width-0 expert at this layer.
    pub fit_expert_norms: Vec<f32>,
    /// L2 expert output norms on V, `[held_tokens, E]`; these are the
    /// importance weights the capture gap is measured against.
    pub held_expert_norms: Vec<f32>,
}

/// One discovered routed block B_m = `[start_layer, end_layer)` with its
/// final pooled ridge router.
#[derive(Debug, Clone)]
pub struct ExpertRouteBlock {
    pub start_layer: usize,
    /// Exclusive, matching `mummu_format::AdaptiveBlock::end_layer`.
    pub end_layer: usize,
    /// Final router R_m in R^{E x d}, row-major `[E, d]`: row `e` scores
    /// expert `e` as `R_m[e] . x̂_{start_layer,s}` for every layer in B_m.
    pub router: Vec<f32>,
    /// Mean validation capture gap of the *final* pooled router over the
    /// layers of B_m, against each layer's local router. This can exceed
    /// `epsilon_block` even though every per-layer probe passed: the pooled
    /// fit is one compromise router, the probes were per-layer fits.
    pub held_capture_gap: f64,
}

impl ExpertRouteBlock {
    /// Router row `r_e` for expert `e`.
    #[must_use]
    pub fn router_row(&self, expert: usize, hidden_dim: usize) -> &[f32] {
        &self.router[expert * hidden_dim..(expert + 1) * hidden_dim]
    }
}

/// The Stage 3A partition of `{0, ..., L-1}` into contiguous routed blocks.
#[derive(Debug, Clone)]
pub struct RouteBlockPartition {
    pub blocks: Vec<ExpertRouteBlock>,
    pub num_experts: usize,
    pub hidden_dim: usize,
    /// Per layer, the probe gap that decided its placement: for a layer kept
    /// in a block, its gap against that block's entry; for a layer that
    /// opened a new block, the (exceeding) gap against the previous block's
    /// entry. `probe_gaps[0]` is 0.
    pub probe_gaps: Vec<f64>,
}

impl RouteBlockPartition {
    /// Index `m` of the block containing `layer`, if any.
    #[must_use]
    pub fn block_of(&self, layer: usize) -> Option<usize> {
        self.blocks.iter().position(|b| (b.start_layer..b.end_layer).contains(&layer))
    }

    /// Start layer of every block, in order (the `expert_route_block`
    /// schedule's boundaries; block lengths may all differ).
    #[must_use]
    pub fn boundaries(&self) -> Vec<usize> {
        self.blocks.iter().map(|b| b.start_layer).collect()
    }
}

/// Centered log L2 expert output norms: per token, `log max(||y_e||, 1e-6)`
/// minus its mean over experts, `[tokens, E]` in f64. The `1e-6` floor
/// matches [`fit_router`]'s clamp; a width-0 expert (norm 0) gets a strongly
/// negative target, teaching the router to avoid it at that layer.
/// Non-finite or negative norms are treated as 0.
#[must_use]
pub fn centered_log_expert_norms(expert_norms: &[f32], tokens: usize, num_experts: usize) -> Vec<f64> {
    assert_eq!(expert_norms.len(), tokens * num_experts, "expert_norms must be [tokens, E]");
    let mut out = vec![0.0f64; tokens * num_experts];
    for s in 0..tokens {
        let row = &expert_norms[s * num_experts..(s + 1) * num_experts];
        let dst = &mut out[s * num_experts..(s + 1) * num_experts];
        let mut mean = 0.0f64;
        for (o, &n) in dst.iter_mut().zip(row) {
            let n = if n.is_finite() && n > 0.0 { f64::from(n) } else { 0.0 };
            *o = n.max(1e-6).ln();
            mean += *o;
        }
        if num_experts > 0 {
            mean /= num_experts as f64;
            for o in dst.iter_mut() {
                *o -= mean;
            }
        }
    }
    out
}

/// Mean per-token importance capture of `router` on held-out tokens: the
/// share of total expert output norm sitting in the router's top-`top_k`
/// experts (scores `R[e] . x̂_s`, ties broken by expert index), averaged
/// over tokens with positive total norm. Returns 0 if no such token exists.
#[must_use]
pub fn importance_capture(router: &[f32], x_hat: &[f32], expert_norms: &[f32], tokens: usize, num_experts: usize, hidden_dim: usize, top_k: usize) -> f64 {
    assert_eq!(router.len(), num_experts * hidden_dim, "router must be [E, d]");
    assert_eq!(x_hat.len(), tokens * hidden_dim, "x_hat must be [tokens, d]");
    assert_eq!(expert_norms.len(), tokens * num_experts, "expert_norms must be [tokens, E]");
    let k = top_k.clamp(1, num_experts.max(1));
    let x = super::trace::normalize_rows(x_hat, hidden_dim);
    let (mut sum, mut counted) = (0.0f64, 0usize);
    let mut order: Vec<usize> = (0..num_experts).collect();
    let mut scores = vec![0.0f64; num_experts];
    for s in 0..tokens {
        let norms = &expert_norms[s * num_experts..(s + 1) * num_experts];
        let weight = |e: usize| if norms[e].is_finite() && norms[e] > 0.0 { f64::from(norms[e]) } else { 0.0 };
        let total: f64 = (0..num_experts).map(&weight).sum();
        if total <= 0.0 {
            continue;
        }
        let xs = &x[s * hidden_dim..(s + 1) * hidden_dim];
        for (e, score) in scores.iter_mut().enumerate() {
            let r = &router[e * hidden_dim..(e + 1) * hidden_dim];
            *score = r.iter().zip(xs).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
        }
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        sum += order[..k].iter().map(|&e| weight(e)).sum::<f64>() / total;
        counted += 1;
    }
    if counted == 0 { 0.0 } else { sum / counted as f64 }
}

/// Gram matrix `X^T X` (`[d, d]` row-major, f64) of unit rows `x` `[tokens, d]`.
fn gram(x: &[f32], tokens: usize, hidden_dim: usize) -> Vec<f64> {
    let mut g = vec![0.0f64; hidden_dim * hidden_dim];
    for s in 0..tokens {
        let row = &x[s * hidden_dim..(s + 1) * hidden_dim];
        for i in 0..hidden_dim {
            let xi = f64::from(row[i]);
            if xi == 0.0 {
                continue;
            }
            for j in i..hidden_dim {
                g[i * hidden_dim + j] += xi * f64::from(row[j]);
            }
        }
    }
    for i in 0..hidden_dim {
        for j in i + 1..hidden_dim {
            g[j * hidden_dim + i] = g[i * hidden_dim + j];
        }
    }
    g
}

/// Cross matrix `X^T Y` (`[d, E]` row-major, f64): `x` is `[tokens, d]`,
/// `y` is centered log norms `[tokens, E]`.
fn cross(x: &[f32], y: &[f64], tokens: usize, hidden_dim: usize, num_experts: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; hidden_dim * num_experts];
    for s in 0..tokens {
        let xr = &x[s * hidden_dim..(s + 1) * hidden_dim];
        let yr = &y[s * num_experts..(s + 1) * num_experts];
        for i in 0..hidden_dim {
            let xi = f64::from(xr[i]);
            if xi == 0.0 {
                continue;
            }
            for (dst, &yv) in c[i * num_experts..(i + 1) * num_experts].iter_mut().zip(yr) {
                *dst += xi * yv;
            }
        }
    }
    c
}

/// Right-hand side `X^T Y + lambda * R_0^T` as a `faer` matrix `[d, E]`;
/// `warm_start` rows are the prototypes `r_e` (`[E, d]`), absent = shrink to 0.
fn ridge_rhs(cross: &[f64], hidden_dim: usize, num_experts: usize, lambda: f64, warm_start: Option<&[f32]>) -> Mat<f64> {
    Mat::<f64>::from_fn(hidden_dim, num_experts, |i, e| {
        cross[i * num_experts + e] + warm_start.map_or(0.0, |r0| lambda * f64::from(r0[e * hidden_dim + i]))
    })
}

/// Router `[E, d]` row-major from the solution `R^T` (`[d, E]`) of the
/// normal equations.
fn router_from_solution(sol: &Mat<f64>, hidden_dim: usize, num_experts: usize) -> Vec<f32> {
    let mut router = vec![0.0f32; num_experts * hidden_dim];
    for e in 0..num_experts {
        for i in 0..hidden_dim {
            router[e * hidden_dim + i] = sol[(i, e)] as f32;
        }
    }
    router
}

/// Closed-form ridge router from sufficient statistics: solves
/// `(gram + lambda I) R^T = cross + lambda R_0^T` by `faer` Cholesky.
/// `gram` is `[d, d]`, `cross` is `[d, E]`, both row-major f64; the result
/// is `R` as `[E, d]` f32.
fn ridge_from_stats(gram: &[f64], cross: &[f64], hidden_dim: usize, num_experts: usize, lambda: f64, warm_start: Option<&[f32]>) -> Vec<f32> {
    let lambda = lambda.max(1e-8);
    let a = Mat::<f64>::from_fn(hidden_dim, hidden_dim, |i, j| gram[i * hidden_dim + j] + if i == j { lambda } else { 0.0 });
    let chol = a.llt(Side::Lower).expect("ridge Gram + lambda I is SPD");
    router_from_solution(&chol.solve(&ridge_rhs(cross, hidden_dim, num_experts, lambda, warm_start)), hidden_dim, num_experts)
}

/// Fit one closed-form ridge router `R in R^{E x d}` on entry states `x_hat`
/// `[tokens, d]` predicting centered log L2 expert output norms derived from
/// `expert_norms` `[tokens, E]`, warm-started from prototypes `r_e`
/// (`warm_start`, `[E, d]`) as the ridge prior mean. This is the per-layer
/// probe fit and the local-router fit of Stage 3A; the pooled final refit
/// goes through [`discover_expert_route_blocks`].
///
/// # Panics
/// On shape mismatches between the slices and the given dimensions.
#[must_use]
pub fn fit_ridge_router(
    x_hat: &[f32], expert_norms: &[f32], tokens: usize, num_experts: usize, hidden_dim: usize, ridge_lambda: f64, warm_start: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(x_hat.len(), tokens * hidden_dim, "x_hat must be [tokens, d]");
    if let Some(r0) = warm_start {
        assert_eq!(r0.len(), num_experts * hidden_dim, "warm_start must be [E, d]");
    }
    let x = super::trace::normalize_rows(x_hat, hidden_dim);
    let y = centered_log_expert_norms(expert_norms, tokens, num_experts);
    ridge_from_stats(&gram(&x, tokens, hidden_dim), &cross(&x, &y, tokens, hidden_dim, num_experts), hidden_dim, num_experts, ridge_lambda, warm_start)
}

/// Discover the adaptive `expert_route_block` partition of `layers`
/// (`layers[l].layer == l`, contiguous `0..L-1`) and fit each block's final
/// router, per the Stage 3A walk described at the top of this section.
///
/// `warm_start`, when given, holds one prototype set `r_{l_0,e}` per
/// candidate entry layer (`[E, d]` each, empty entry = none for that entry);
/// the set indexed by a discovered block's start layer warm-starts that
/// block's final refit. Stage 2B's per-block prototypes expand to this by
/// indexing each layer with its Stage 2B block's prototypes.
///
/// Cost is one `d x d` Cholesky per layer (local routers) plus one per
/// discovered block (probe factor, reused across the block's probes, and
/// the pooled refit): conversion-time work, `O(L d^3)` worst case.
///
/// # Panics
/// On a negative or non-finite `epsilon_block`, `top_k == 0`, non-contiguous
/// layer indices, empty fit/held streams, or shape mismatches.
#[must_use]
pub fn discover_expert_route_blocks(
    layers: &[RouteBlockLayer], num_experts: usize, hidden_dim: usize, warm_start: Option<&[Vec<f32>]>, cfg: RouteBlockConfig,
) -> RouteBlockPartition {
    assert!(cfg.epsilon_block.is_finite() && cfg.epsilon_block >= 0.0, "epsilon_block must be finite and >= 0");
    assert!(cfg.top_k >= 1, "top_k must be >= 1");
    assert!(num_experts >= 1 && hidden_dim >= 1, "E and d must be >= 1");
    if layers.is_empty() {
        return RouteBlockPartition { blocks: Vec::new(), num_experts, hidden_dim, probe_gaps: Vec::new() };
    }
    if let Some(w) = warm_start {
        assert_eq!(w.len(), layers.len(), "warm_start is indexed by candidate entry layer");
        for r0 in w {
            assert!(r0.is_empty() || r0.len() == num_experts * hidden_dim, "warm_start entry must be empty or [E, d]");
        }
    }
    let fit_tokens = layers[0].fit_x_hat.len() / hidden_dim;
    let held_tokens = layers[0].held_x_hat.len() / hidden_dim;
    assert!(fit_tokens > 0 && held_tokens > 0, "fit stream and validation stream V must both be non-empty");
    // Normalized states and centered targets, once per layer.
    let mut fit_x: Vec<Vec<f32>> = Vec::with_capacity(layers.len());
    let mut held_x: Vec<Vec<f32>> = Vec::with_capacity(layers.len());
    let mut fit_y: Vec<Vec<f64>> = Vec::with_capacity(layers.len());
    for (l, layer) in layers.iter().enumerate() {
        assert_eq!(layer.layer, l, "layers must be contiguous 0..L-1 in order");
        assert_eq!(layer.fit_x_hat.len(), fit_tokens * hidden_dim, "layer {l} fit_x_hat must be [fit_tokens, d]");
        assert_eq!(layer.held_x_hat.len(), held_tokens * hidden_dim, "layer {l} held_x_hat must be [held_tokens, d]");
        assert_eq!(layer.fit_expert_norms.len(), fit_tokens * num_experts, "layer {l} fit_expert_norms must be [fit_tokens, E]");
        assert_eq!(layer.held_expert_norms.len(), held_tokens * num_experts, "layer {l} held_expert_norms must be [held_tokens, E]");
        fit_x.push(super::trace::normalize_rows(&layer.fit_x_hat, hidden_dim));
        held_x.push(super::trace::normalize_rows(&layer.held_x_hat, hidden_dim));
        fit_y.push(centered_log_expert_norms(&layer.fit_expert_norms, fit_tokens, num_experts));
    }
    // Local routers and their validation capture: the per-layer reference
    // every block-entry probe is judged against.
    let lambda = cfg.ridge_lambda.max(1e-8);
    let local_capture: Vec<f64> = (0..layers.len())
        .map(|l| {
            let local_cross = cross(&fit_x[l], &fit_y[l], fit_tokens, hidden_dim, num_experts);
            let local = ridge_from_stats(&gram(&fit_x[l], fit_tokens, hidden_dim), &local_cross, hidden_dim, num_experts, lambda, None);
            importance_capture(&local, &held_x[l], &layers[l].held_expert_norms, held_tokens, num_experts, hidden_dim, cfg.top_k)
        })
        .collect();
    let mut blocks: Vec<ExpertRouteBlock> = Vec::new();
    let mut probe_gaps = vec![0.0f64; layers.len()];
    let mut start = 0usize;
    while start < layers.len() {
        // Probe factor for this block entry, reused for every candidate
        // layer: the Gram of x̂_{l_0} is shared, only X^T Y changes.
        let entry_gram = gram(&fit_x[start], fit_tokens, hidden_dim);
        let a = Mat::<f64>::from_fn(hidden_dim, hidden_dim, |i, j| entry_gram[i * hidden_dim + j] + if i == j { lambda } else { 0.0 });
        let chol = a.llt(Side::Lower).expect("ridge Gram + lambda I is SPD");
        let mut end = start + 1;
        while end < layers.len() {
            let probe_cross = cross(&fit_x[start], &fit_y[end], fit_tokens, hidden_dim, num_experts);
            let probe = router_from_solution(&chol.solve(&ridge_rhs(&probe_cross, hidden_dim, num_experts, lambda, None)), hidden_dim, num_experts);
            let capture = importance_capture(&probe, &held_x[start], &layers[end].held_expert_norms, held_tokens, num_experts, hidden_dim, cfg.top_k);
            probe_gaps[end] = local_capture[end] - capture;
            if probe_gaps[end] > cfg.epsilon_block {
                break;
            }
            end += 1;
        }
        // Final refit: pooled ridge over all layers in B_m. The entry states
        // repeat per layer, so the pooled Gram is |B_m| * entry Gram and the
        // pooled cross sums each layer's X^T Y_l.
        let mut pooled_cross = vec![0.0f64; hidden_dim * num_experts];
        for l in start..end {
            for (dst, src) in pooled_cross.iter_mut().zip(cross(&fit_x[start], &fit_y[l], fit_tokens, hidden_dim, num_experts)) {
                *dst += src;
            }
        }
        let pooled_gram: Vec<f64> = entry_gram.iter().map(|g| g * (end - start) as f64).collect();
        let warm = warm_start.and_then(|w| w.get(start)).filter(|r0| !r0.is_empty()).map(Vec::as_slice);
        let router = ridge_from_stats(&pooled_gram, &pooled_cross, hidden_dim, num_experts, lambda, warm);
        let held_capture_gap = (start..end)
            .map(|l| {
                local_capture[l]
                    - importance_capture(&router, &held_x[start], &layers[l].held_expert_norms, held_tokens, num_experts, hidden_dim, cfg.top_k)
            })
            .sum::<f64>()
            / (end - start) as f64;
        blocks.push(ExpertRouteBlock { start_layer: start, end_layer: end, router, held_capture_gap });
        start = end;
    }
    RouteBlockPartition { blocks, num_experts, hidden_dim, probe_gaps }
}


#[cfg(test)]
mod stage3a_tests {
    use super::*;
    use crate::convert::trace::normalize_rows;
    use crate::convert::util::Rng;

    fn rand_rows(rng: &mut Rng, tokens: usize, d: usize) -> Vec<f32> {
        normalize_rows(&(0..tokens * d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>(), d)
    }

    /// Expert norms `exp(scale * x . r_e)` for a fixed true router `r` `[E, d]`.
    fn norms_of(x: &[f32], tokens: usize, r: &[f32], experts: usize, d: usize, scale: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; tokens * experts];
        for s in 0..tokens {
            for e in 0..experts {
                let dot: f32 = (0..d).map(|i| x[s * d + i] * r[e * d + i]).sum();
                out[s * experts + e] = (scale * dot).exp();
            }
        }
        out
    }

    /// `regimes` groups of `per` identical layers; each regime has its own
    /// entry states (fit and held drawn separately), so a router fitted on
    /// one regime's entry state carries no information about another's norms.
    fn regime_layers(regimes: usize, per: usize) -> (Vec<RouteBlockLayer>, usize, usize) {
        let (d, experts, fit_tokens, held_tokens) = (8usize, 4usize, 64usize, 32usize);
        let mut rng = Rng::new(7);
        let r_true: Vec<f32> = (0..experts * d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0).collect();
        let mut layers = Vec::new();
        for _regime in 0..regimes {
            let fit_x = rand_rows(&mut rng, fit_tokens, d);
            let held_x = rand_rows(&mut rng, held_tokens, d);
            let fit_norms = norms_of(&fit_x, fit_tokens, &r_true, experts, d, 4.0);
            let held_norms = norms_of(&held_x, held_tokens, &r_true, experts, d, 4.0);
            for _ in 0..per {
                layers.push(RouteBlockLayer {
                    layer: layers.len(),
                    fit_x_hat: fit_x.clone(),
                    held_x_hat: held_x.clone(),
                    fit_expert_norms: fit_norms.clone(),
                    held_expert_norms: held_norms.clone(),
                });
            }
        }
        (layers, experts, d)
    }

    #[test]
    fn identical_layers_form_one_block_with_zero_gaps() {
        let (layers, experts, d) = regime_layers(1, 4);
        let cfg = RouteBlockConfig { epsilon_block: 0.02, top_k: 1, ridge_lambda: 0.01 };
        let part = discover_expert_route_blocks(&layers, experts, d, None, cfg);
        assert_eq!(part.boundaries(), vec![0]);
        assert_eq!((part.blocks[0].start_layer, part.blocks[0].end_layer), (0, 4));
        assert_eq!(part.blocks[0].router.len(), experts * d);
        assert!(part.probe_gaps.iter().all(|g| g.abs() < 1e-9), "gaps: {:?}", part.probe_gaps);
        assert!(part.blocks[0].held_capture_gap.abs() < 0.01);
        assert_eq!(part.block_of(3), Some(0));
        assert_eq!(part.block_of(4), None);
    }

    #[test]
    fn regime_change_closes_block_at_first_unpredictable_layer() {
        let (layers, experts, d) = regime_layers(2, 3);
        let cfg = RouteBlockConfig { epsilon_block: 0.02, top_k: 1, ridge_lambda: 0.01 };
        let part = discover_expert_route_blocks(&layers, experts, d, None, cfg);
        assert_eq!(part.boundaries(), vec![0, 3], "gaps: {:?}", part.probe_gaps);
        assert_eq!((part.blocks[1].start_layer, part.blocks[1].end_layer), (3, 6));
        // Within a regime the entry state is the local state: no gap. Across
        // the regime change the entry state is independent of the norms, so
        // capture falls to near chance against the local router.
        for l in [1, 2, 4, 5] {
            assert!(part.probe_gaps[l].abs() < 1e-9, "gap[{l}] = {}", part.probe_gaps[l]);
        }
        assert!(part.probe_gaps[3] > 0.1, "gap[3] = {}", part.probe_gaps[3]);
        assert!(part.blocks.iter().all(|b| b.held_capture_gap.abs() < 0.01));
    }

    #[test]
    fn huge_epsilon_keeps_one_block_and_warm_start_pulls_final_router() {
        let (layers, experts, d) = regime_layers(2, 2);
        let warm: Vec<Vec<f32>> = (0..layers.len()).map(|l| if l == 0 { vec![0.25f32; experts * d] } else { Vec::new() }).collect();
        let cfg = RouteBlockConfig { epsilon_block: 10.0, top_k: 1, ridge_lambda: 1e12 };
        let part = discover_expert_route_blocks(&layers, experts, d, Some(&warm), cfg);
        assert_eq!(part.boundaries(), vec![0]);
        // Lambda -> infinity: the pooled refit tends to the warm-start prior
        // mean r_{0,e}, whatever the targets say.
        assert!(part.blocks[0].router.iter().all(|v| (v - 0.25).abs() < 1e-5), "router: {:?}", part.blocks[0].router);
    }

    #[test]
    fn ridge_router_recovers_true_router_and_shrinks_to_prior() {
        let (d, experts, tokens) = (4usize, 3usize, 128usize);
        let mut rng = Rng::new(11);
        let x = rand_rows(&mut rng, tokens, d);
        // Rows sum to the zero vector, so centered log norms are exactly x . r_e.
        let r0 = [0.5f32, -0.25, 0.75, 0.0];
        let r1 = [-0.5f32, 0.5, 0.25, -0.75];
        let r2: Vec<f32> = r0.iter().zip(&r1).map(|(a, b)| -(a + b)).collect();
        let r_true: Vec<f32> = r0.iter().chain(&r1).chain(&r2).copied().collect();
        let norms = norms_of(&x, tokens, &r_true, experts, d, 1.0);
        let fit = fit_ridge_router(&x, &norms, tokens, experts, d, 1e-10, None);
        let worst = fit.iter().zip(&r_true).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "recovery error {worst}");
        // No warm start and huge lambda: shrink to zero. With one: to r_e.
        let zero = fit_ridge_router(&x, &norms, tokens, experts, d, 1e12, None);
        assert!(zero.iter().all(|v| v.abs() < 1e-8));
        let prior = vec![0.5f32; experts * d];
        let pulled = fit_ridge_router(&x, &norms, tokens, experts, d, 1e12, Some(&prior));
        assert!(pulled.iter().all(|v| (v - 0.5).abs() < 1e-5));
    }

    #[test]
    fn pooled_refit_equals_ridge_on_stacked_layers() {
        // Two layers sharing entry states but with different expert norms;
        // one block (huge epsilon), so the final router is the pooled fit,
        // which must equal a single ridge fit on the stacked dataset.
        let (d, experts, tokens) = (6usize, 3usize, 48usize);
        let mut rng = Rng::new(13);
        let fit_x = rand_rows(&mut rng, tokens, d);
        let held_x = rand_rows(&mut rng, 16, d);
        let mk_r = |rng: &mut Rng| (0..experts * d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>();
        let (ra, rb) = (mk_r(&mut rng), mk_r(&mut rng));
        let norms_a = norms_of(&fit_x, tokens, &ra, experts, d, 2.0);
        let norms_b = norms_of(&fit_x, tokens, &rb, experts, d, 2.0);
        let layer = |l: usize, fit_norms: Vec<f32>| RouteBlockLayer {
            layer: l,
            fit_x_hat: fit_x.clone(),
            held_x_hat: held_x.clone(),
            fit_expert_norms: fit_norms,
            held_expert_norms: vec![1.0; 16 * experts],
        };
        let layers = vec![layer(0, norms_a.clone()), layer(1, norms_b.clone())];
        let cfg = RouteBlockConfig { epsilon_block: 10.0, top_k: 1, ridge_lambda: 0.5 };
        let part = discover_expert_route_blocks(&layers, experts, d, None, cfg);
        assert_eq!(part.blocks.len(), 1);
        let stacked_x: Vec<f32> = fit_x.iter().chain(&fit_x).copied().collect();
        let stacked_norms: Vec<f32> = norms_a.iter().chain(&norms_b).copied().collect();
        let stacked = fit_ridge_router(&stacked_x, &stacked_norms, 2 * tokens, experts, d, 0.5, None);
        let worst = part.blocks[0].router.iter().zip(&stacked).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "pooled vs stacked diff {worst}");
    }

    #[test]
    fn capture_and_centering_are_exact_on_known_values() {
        // Router scores [1, 0, -1] on x = [1, 0]; norms [2, 1, 1].
        let router = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0];
        let x = vec![1.0f32, 0.0];
        let norms = vec![2.0f32, 1.0, 1.0];
        assert!((importance_capture(&router, &x, &norms, 1, 3, 2, 1) - 0.5).abs() < 1e-12);
        assert!((importance_capture(&router, &x, &norms, 1, 3, 2, 2) - 0.75).abs() < 1e-12);
        // top_k >= E captures everything; zero-norm tokens are skipped.
        assert!((importance_capture(&router, &x, &norms, 1, 3, 2, 9) - 1.0).abs() < 1e-12);
        assert_eq!(importance_capture(&router, &x, &[0.0, 0.0, 0.0], 1, 3, 2, 1), 0.0);
        let centered = centered_log_expert_norms(&[1.0, std::f32::consts::E, std::f32::consts::E * std::f32::consts::E], 1, 3);
        for (got, want) in centered.iter().zip([-1.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-5, "centered {centered:?}");
        }
        // Width-0 expert: floored log norm, strongly negative after centering.
        let floored = centered_log_expert_norms(&[0.0, 1.0], 1, 2);
        assert!(floored[0] < -6.9 && floored[1] > 6.9, "floored {floored:?}");
    }

    #[test]
    fn empty_input_partitions_to_nothing() {
        let part = discover_expert_route_blocks(&[], 4, 8, None, RouteBlockConfig::default());
        assert!(part.blocks.is_empty() && part.probe_gaps.is_empty());
    }

    #[test]
    #[should_panic(expected = "held_expert_norms")]
    fn mismatched_shapes_panic() {
        let (mut layers, experts, d) = regime_layers(1, 2);
        layers[1].held_expert_norms.pop();
        let _ = discover_expert_route_blocks(&layers, experts, d, None, RouteBlockConfig::default());
    }
}
