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
                let ci = ints(core.clone(), [core.len()], dev);
                // Widths padded with all-zero neurons to a multiple of 8, so the
                // card's matmuls get rows aligned to 16 bytes.
                let align = |n: usize| n.div_ceil(8) * 8;
                let cpad = align(core.len()) - core.len();
                let zrows = |r: usize| Tensor::<2>::zeros([r, m.width], dev);
                let pad_rows = |t: Tensor<2>| if cpad == 0 { t } else { Tensor::cat(vec![t, zrows(cpad)], 0) };
                let cg = pad_rows(f.gate.clone().select(0, ci.clone())).unsqueeze::<3>();
                let cu = pad_rows(f.up.clone().select(0, ci.clone())).unsqueeze::<3>();
                let cd = pad_rows(f.down.clone().select(1, ci).transpose()).transpose().unsqueeze::<3>();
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
                let ed = Tensor::stack::<3>(each.iter().map(|r| pad(&down_t, r)).collect(), 0) * k as f64;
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
            let p = activation::softmax(logits.clone().mask_fill(chosen.clone().bool_not(), f32::NEG_INFINITY), 2);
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
            pe = pe.ones_like() / self.k as f64; // every expert, each kept neuron counted once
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
                    mask[j * rows + r] = 1.0 / self.k as f32;
                }
            }
            let m = super::util::tensor(mask, [e, rows, 1], &y.device());
            pe = if y.device().is_autodiff() { Tensor::from_inner(m) } else { m };
        } else if std::env::var("ORACLE").is_ok_and(|v| v != "neuron") {
            // The best this grouping could do: per token and layer, the k experts
            // with the largest output, each counted once (down parts carry k).
            let size = y.clone().no_grad().powf_scalar(2.0).sum_dim(2); // [e, n*t, 1]
            let kth = size.clone().topk(self.k, 0).min_dim(0);
            pe = size.greater_equal(kth.repeat_dim(0, e)).float() / self.k as f64;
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
            let xs: Tensor<2> = x.clone().slice([0..1, 1..t, 0..d]).reshape([t - 1, d]);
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
        let w = solve(&mut ata[blk], &aty[blk], d, e, 1e-2);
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
