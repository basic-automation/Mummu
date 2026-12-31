//! The grouping learned by back-propagation along the splines (after the
//! curves pick a first one). Nothing is turned off here: every expert runs,
//! so the model is the same whatever the grouping; the grouping is learned
//! for the tuning that turns experts off later. Each neuron's importance on a
//! token is its firing times the gradient of the answers by that firing
//! (back-propagated through the whole model); a grouping is good when, token
//! by token, that importance sits in few experts. The curves tie a neuron to
//! the neurons it runs with, in every layer, both ways: neurons joined by a
//! curve are drawn to the same path.

use burn::tensor::{DType, Device, Tensor, activation};

use super::group::balanced;
use super::trace::Traced;
use super::util::{host, ints, pad16, tensor};

/// Shares of importance left outside the `k` largest experts, per token,
/// averaged over the `real` tokens (rows past them are zero padding).
fn outside(m: Tensor<2>, k: usize, real: usize) -> Tensor<1> {
    let e = m.dims()[1];
    let det = m.clone().no_grad();
    let kth = det.clone().topk(k, 1).min_dim(1);
    let pick = det.greater_equal(kth.repeat_dim(1, e)).float();
    let keep = if m.device().is_autodiff() { Tensor::from_inner(pick) } else { pick };
    ((keep.neg() + 1.0) * m).sum().reshape([1]) / real as f64
}

/// Shares left outside what runs when each token keeps its experts by
/// importance per neuron until `budget` neurons run (at least two experts);
/// `widths`: each expert's neurons; averaged over the `real` tokens (rows
/// past them are zero padding).
fn outside_budget(m: Tensor<2>, widths: &[f32], budget: f32, real: usize) -> Tensor<1> {
    let [rows, e] = m.dims();
    let det = host(m.clone().no_grad());
    let mut keep = vec![0.0f32; rows * e];
    for r in 0..rows {
        let mut order: Vec<usize> = (0..e).filter(|&j| widths[j] > 0.5).collect();
        order.sort_by(|&a, &b| (det[r * e + b] / widths[b]).total_cmp(&(det[r * e + a] / widths[a])));
        let mut used = 0.0;
        let mut picked = Vec::new();
        for (c, &j) in order.iter().enumerate() {
            if c > 1 && used + widths[j] > budget {
                continue;
            }
            used += widths[j];
            picked.push(j);
        }
        // Two experts that together run more than the budget are charged for
        // it: what they keep counts in proportion to the budget they fit in,
        // so no width limit is needed and a giant expert does not pay.
        let fair = (budget / used).min(1.0);
        picked.into_iter().for_each(|j| keep[r * e + j] = fair);
    }
    let k = tensor(keep, [rows, e], &m.clone().no_grad().device());
    let keep = if m.device().is_autodiff() { Tensor::from_inner(k) } else { k };
    ((keep.neg() + 1.0) * m).sum().reshape([1]) / real as f64
}

/// Importance `[tokens, routed]` of layer `l`'s routed neurons `rows`.
/// Every expert keeps at least `min` neurons: an expert short of them takes
/// the neurons that score it highest from experts above `min`.
fn fill_min(score: &[f32], hard: &mut [i32], e: usize, min: usize) {
    let mut count = vec![0usize; e];
    hard.iter().filter(|&&j| j >= 0).for_each(|&j| count[j as usize] += 1);
    for j in 0..e {
        if count[j] >= min {
            continue;
        }
        let mut cand: Vec<usize> = (0..hard.len()).filter(|&i| hard[i] >= 0 && hard[i] as usize != j).collect();
        cand.sort_by(|&a, &b| (score[b * e + j] - score[b * e + hard[b] as usize]).total_cmp(&(score[a * e + j] - score[a * e + hard[a] as usize])));
        for i in cand {
            if count[j] >= min {
                break;
            }
            let from = hard[i] as usize;
            if count[from] > min {
                count[from] -= 1;
                hard[i] = j as i32;
                count[j] += 1;
            }
        }
    }
}

/// Widths made a power of two or the sum of two (each at least `min`, by default two neurons), so
/// experts pack: each expert goes to the nearest such width, the largest
/// overshoots step down until they fit in the routed neurons, the largest
/// shortfalls step up while room is left; neurons then move by score to fill
/// each expert to its width, and the few left over join the always-on expert.
fn pow2_widths(score: &[f32], hard: &mut [i32], e: usize, min: usize) {
    let n = hard.len();
    let mut want = vec![0usize; e];
    hard.iter().filter(|&&j| j >= 0).for_each(|&j| want[j as usize] += 1);
    let mut sizes: Vec<usize> = Vec::new();
    let mut a = min.next_power_of_two();
    while a <= 2 * n.max(1) {
        sizes.push(a);
        let mut b = min.next_power_of_two();
        while b < a {
            sizes.push(a + b);
            b *= 2;
        }
        a *= 2;
    }
    sizes.sort_unstable();
    sizes.dedup();
    let at = |w: usize| sizes.partition_point(|&s| s < w);
    let near = |w: usize| -> usize {
        let i = at(w.max(sizes[0]));
        if i >= sizes.len() {
            return *sizes.last().unwrap();
        }
        if i == 0 || sizes[i] - w <= w - sizes[i - 1] { sizes[i] } else { sizes[i - 1] }
    };
    let ratio = |p: usize, w: usize| p as f64 / w.max(1) as f64;
    let mut p: Vec<usize> = want.iter().map(|&w| near(w)).collect();
    while p.iter().sum::<usize>() > n {
        let j = (0..e).filter(|&j| p[j] > sizes[0]).max_by(|&x, &y| ratio(p[x], want[x]).total_cmp(&ratio(p[y], want[y])));
        let Some(j) = j else { break };
        p[j] = sizes[at(p[j]) - 1];
    }
    loop {
        let room = n - p.iter().sum::<usize>();
        let up = |j: usize| sizes.get(at(p[j]) + 1).copied();
        let j = (0..e).filter(|&j| up(j).is_some_and(|u| u - p[j] <= room)).min_by(|&x, &y| ratio(p[x], want[x]).total_cmp(&ratio(p[y], want[y])));
        match j {
            Some(j) if p[j] < want[j] => p[j] = up(j).unwrap(),
            _ => break,
        }
    }
    // Fill: every neuron by its best score margin, experts take until full.
    let mut order: Vec<(usize, usize)> = (0..n).flat_map(|i| (0..e).map(move |j| (i, j))).collect();
    order.sort_by(|&(a, x), &(b, y)| score[b * e + y].total_cmp(&score[a * e + x]));
    let (mut got, mut room) = (vec![-2i32; n], p.clone());
    for (i, j) in order {
        if got[i] == -2 && room[j] > 0 {
            got[i] = j as i32;
            room[j] -= 1;
        }
    }
    for (h, g) in hard.iter_mut().zip(got) {
        *h = if g >= 0 { g } else { super::group::ALWAYS };
    }
}

/// Both sides padded with zeros to multiples of 16 (the card's matmuls need
/// it): `[pad16(tokens), pad16(rows)]`.
fn importance(fire: &[f32], grad: &[f32], tokens: usize, off: usize, rows: &[usize], device: &Device) -> Tensor<2> {
    let (pt, nr) = (pad16(tokens), pad16(rows.len()));
    let mut v = vec![0.0f32; pt * nr];
    for (c, &i) in rows.iter().enumerate() {
        let o = (off + i) * tokens;
        for s in 0..tokens {
            v[s * nr + c] = (fire[o + s] * grad[o + s]).abs();
        }
    }
    // Stored bf16 (f32's range: products with gradients are tiny), f32 at use: all layers stay on the card.
    tensor(v, [pt, nr], device).cast(DType::BF16)
}

/// Regroup `g` (experts of equal width `cap`, `ALWAYS` kept) by `steps` of Adam.
#[must_use]
pub fn learn(t: &Traced, g: Vec<Vec<i32>>, near: &[Vec<usize>], shares: &[Vec<f32>], e: usize, steps: usize, device: &Device) -> Vec<Vec<i32>> {
    let l_n = t.layers;
    let cap = g.iter().map(|r| r.iter().filter(|&&v| v == 0).count()).max().unwrap_or(0);
    let rows: Vec<Vec<usize>> = (0..l_n).map(|l| (0..t.units[l]).filter(|&i| g[l][i] >= 0).collect()).collect();
    let mut offset = vec![0usize; l_n + 1];
    for l in 0..l_n {
        offset[l + 1] = offset[l] + rows[l].len();
    }
    let total = offset[l_n];
    let mut pos = vec![usize::MAX; t.total()];
    for l in 0..l_n {
        let o = t.off(l);
        for (c, &i) in rows[l].iter().enumerate() {
            pos[o + i] = offset[l] + c;
        }
    }
    let fit: Vec<Tensor<2>> = (0..l_n).map(|l| importance(&t.fit, &t.gfit, t.fit_tokens, t.off(l), &rows[l], device)).collect();
    let held: Vec<Tensor<2>> = (0..l_n).map(|l| importance(&t.held, &t.gheld, t.held_tokens, t.off(l), &rows[l], device)).collect();
    // Curves between routed neurons, each neuron's shares summing to one.
    let (mut pi, mut pj, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..t.total() {
        let sum: f32 = shares[i].iter().map(|v| v.abs()).sum::<f32>().max(1e-12);
        for (&j, &s) in near[i].iter().zip(&shares[i]) {
            if s != 0.0 && pos[i] != usize::MAX && pos[j] != usize::MAX {
                pi.push(pos[i] as i64);
                pj.push(pos[j] as i64);
                pw.push(s.abs() / sum);
            }
        }
    }
    let wsum: f32 = pw.iter().sum::<f32>().max(1e-12);
    let np = pw.len();
    let mut z0 = vec![0.0f32; total * e];
    for l in 0..l_n {
        for (c, &i) in rows[l].iter().enumerate() {
            z0[(offset[l] + c) * e + g[l][i] as usize] = 2.0;
        }
    }
    let mut z = tensor(z0, [total, e], device);
    let (mut m1, mut m2) = (z.zeros_like(), z.zeros_like());
    let env = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    // RAGGED (default on): experts of any width up to LEARN_CAP times the
    // mean, judged by importance kept per neuron run, not per expert.
    let ragged = std::env::var("RAGGED").map_or(true, |v| v != "0");
    let (rate, lb, lc) = (env("LEARN_RATE", 0.05), env("LEARN_BALANCE", if ragged { 0.0 } else { 1.0 }), env("LEARN_CURVES", 0.1));
    // Experts of any width (LEARN_CAP, times the mean, limits them if set).
    let cap = if ragged { std::env::var("LEARN_CAP").map_or(usize::MAX / 2, |v| (cap as f64 * v.parse::<f64>().unwrap()) as usize) } else { cap };
    let min_w = std::env::var("LEARN_MIN").map_or(2, |v| v.parse().unwrap());
    let active = rows.iter().filter(|r| !r.is_empty()).count().max(1);
    let mean_w = (total / active) as f32 / e as f32;
    let ks: &[usize] = if ragged { &[4, 8] } else { &[2, 4, 8] };
    let measure = |z: &Tensor<2>, data: &[Tensor<2>], real: usize| -> f32 {
        // Hard groups, as they will be used.
        let mut s = 0.0f32;
        for l in 0..l_n {
            if rows[l].is_empty() {
                continue;
            }
            let a = z.clone().slice([offset[l]..offset[l + 1], 0..e]);
            let sc = host(a);
            let mut hard = balanced(&sc, e, cap);
            if ragged {
                fill_min(&sc, &mut hard, e, min_w);
            }
            let nr = rows[l].len();
            let onehot = tensor((0..pad16(nr) * e).map(|q| if q / e < nr && hard[q / e] == (q % e) as i32 { 1.0 } else { 0.0 }).collect(), [pad16(nr), e], device);
            let m = data[l].clone().cast(DType::F32).matmul(onehot);
            let m = m.clone() / m.sum_dim(1).clamp_min(1e-12);
            s += if ragged {
                let mut w = vec![0.0f32; e];
                hard.iter().filter(|&&j| j >= 0).for_each(|&j| w[j as usize] += 1.0);
                host(outside_budget(m, &w, 4.0 * mean_w, real))[0]
            } else {
                host(outside(m, 4, real))[0]
            } / active as f32;
        }
        s
    };
    eprintln!("learning the grouping: importance outside what runs at 4 of {e} experts' neurons on other text {:.1}% before", 100.0 * measure(&z, &held, t.held_tokens));
    let (ii, jj, ww) = (ints(pi, [np], device), ints(pj, [np], device), tensor(pw, [np, 1], device));
    let addev = device.clone().autodiff();
    for step in 1..=steps {
        let za = Tensor::<2>::from_inner(z.clone()).require_grad();
        let a = activation::softmax(za.clone(), 1);
        let mut off = Tensor::<1>::zeros([1], &addev);
        let mut bal = Tensor::<1>::zeros([1], &addev);
        for l in 0..l_n {
            if rows[l].is_empty() {
                continue;
            }
            let al = a.clone().slice([offset[l]..offset[l + 1], 0..e]);
            // Zero rows for the padded neurons (the importance is padded the same way).
            let nr = offset[l + 1] - offset[l];
            let alp = if pad16(nr) > nr { Tensor::cat(vec![al.clone(), Tensor::<2>::zeros([pad16(nr) - nr, e], &addev)], 0) } else { al.clone() };
            let m = Tensor::<2>::from_inner(fit[l].clone().cast(DType::F32)).matmul(alp);
            let m = m.clone() / m.sum_dim(1).clamp_min(1e-12);
            if ragged {
                let w: Vec<f32> = host(al.clone().no_grad().sum_dim(0).reshape([e]));
                for &k in ks {
                    off = off + outside_budget(m.clone(), &w, k as f32 * mean_w, t.fit_tokens) / (ks.len() * active) as f64;
                }
            } else {
                for &k in ks {
                    off = off + outside(m.clone(), k, t.fit_tokens) / (ks.len() * active) as f64;
                }
            }
            bal = bal + ((al.sum_dim(0) / cap as f64) - 1.0).powi_scalar(2).mean().reshape([1]) / active as f64;
        }
        let d = a.clone().select(0, Tensor::from_inner(ii.clone())) - a.select(0, Tensor::from_inner(jj.clone()));
        let coh = (d.powi_scalar(2).sum_dim(1) * Tensor::from_inner(ww.clone())).sum().reshape([1]) / f64::from(wsum);
        let loss = off.clone() + bal.clone() * lb + coh.clone() * lc;
        let grads = loss.backward();
        let gz = za.grad(&grads).expect("grouping gradient");
        m1 = m1 * 0.9 + gz.clone() * 0.1;
        m2 = m2 * 0.999 + gz.powi_scalar(2) * 0.001;
        let (b1, b2) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.999f64.powi(step as i32));
        z = z - (m1.clone() / b1) / ((m2.clone() / b2).sqrt() + 1e-8) * rate;
        if step % 50 == 0 || step == steps {
            eprintln!(
                "learning the grouping, step {step}: outside the best 2/4/8 {:.1}%, balance {:.4}, curves {:.4}; on other text, outside the best 4 {:.1}%",
                100.0 * host(off.no_grad())[0],
                host(bal.no_grad())[0],
                host(coh.no_grad())[0],
                100.0 * measure(&z, &held, t.held_tokens)
            );
        }
    }
    let mut out = g;
    for l in 0..l_n {
        if rows[l].is_empty() {
            continue;
        }
        let sc = host(z.clone().slice([offset[l]..offset[l + 1], 0..e]));
        let mut hard = balanced(&sc, e, cap);
        if ragged {
            fill_min(&sc, &mut hard, e, min_w);
            pow2_widths(&sc, &mut hard, e, min_w);
        }
        for (c, &i) in rows[l].iter().enumerate() {
            out[l][i] = hard[c];
        }
    }
    out
}

// ============================================================================
// Mummu v2 — AESB Stage 2B: Fine-Grained Natural Expert Clustering,
// Router-Coupled Differentiable Refinement, Exact ExpertWidth Snapping,
// and 5M-Neuron Hierarchical Coarse-MoE Re-Splitting
// ============================================================================

use std::collections::{BTreeMap, HashMap};

use mummu_format::ExpertWidth;
use petgraph::graph::{NodeIndex, UnGraph};
use petgraph::visit::EdgeRef;
use rayon::prelude::*;

use super::splines::{NeuralPathway, NeuronId, PathwayDag};

/// Per-neuron Stage 1 + Stage 2A geometric features used to construct the
/// Stage 2B neuron affinity graph.
#[derive(Debug, Clone)]
pub struct NeuronFeatures {
    pub id: NeuronId,
    /// Accumulated token importance $S_{l,i} \ge 0$.
    pub importance: f32,
    /// Mean active input direction $\bar{x}_{l,i} \in S^{d-1}$.
    pub mean_dir: Vec<f32>,
    /// Optional flattened tangent signature $\Theta_i$ from Stage 2A `TangentModel`.
    pub tangent: Option<Vec<f32>>,
}

/// Configuration for Stage 2B neuron affinity graph construction.
#[derive(Debug, Clone, Copy)]
pub struct AffinityConfig {
    /// Weight for cross-layer pathway co-membership (scaled by curve-fit fidelity and $S_{l,i}$).
    pub pathway_weight: f32,
    /// Weight for direct `PathwayDag` cross-layer edges.
    pub dag_edge_weight: f32,
    /// Weight for within-layer $N$-D angular similarity $\max(0, \langle \bar{x}_{l,i}, \bar{x}_{l,j} \rangle)$.
    pub angular_weight: f32,
    /// Weight for within-layer tangent similarity $\max(0, \langle \hat{\Theta}_i, \hat{\Theta}_j \rangle)$.
    pub tangent_weight: f32,
    /// Minimum undirected edge weight retained in the affinity graph.
    pub min_edge_weight: f32,
    /// Maximum within-layer neighbors retained per neuron (keeps graph sparse).
    pub top_k_within_layer: usize,
}

impl Default for AffinityConfig {
    fn default() -> Self {
        Self {
            pathway_weight: 1.0,
            dag_edge_weight: 0.5,
            angular_weight: 1.0,
            tangent_weight: 0.5,
            min_edge_weight: 0.05,
            top_k_within_layer: 16,
        }
    }
}

/// Undirected weighted neuron affinity graph backed by `petgraph::graph::UnGraph`.
pub struct AffinityGraph {
    pub graph: UnGraph<NeuronId, f32>,
    pub index: HashMap<NeuronId, NodeIndex>,
    pub nodes: Vec<NeuronId>,
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        ab += xf * yf;
        aa += xf * xf;
        bb += yf * yf;
    }
    let denom = (aa * bb).sqrt();
    if denom > 1e-12 { (ab / denom) as f32 } else { 0.0 }
}

fn add_edge_weight(edges: &mut HashMap<(usize, usize), f32>, u: usize, v: usize, w: f32) {
    if u == v || w <= 0.0 || !w.is_finite() {
        return;
    }
    let key = if u < v { (u, v) } else { (v, u) };
    *edges.entry(key).or_insert(0.0) += w;
}

impl AffinityGraph {
    /// Build the neuron affinity graph combining:
    /// 1. Cross-layer pathway co-membership (weighted by curve-fit fidelity and $S_{l,i}$),
    /// 2. Optional direct `PathwayDag` edges,
    /// 3. Within-layer $N$-D angular similarity $\langle \bar{x}_{l,i}, \bar{x}_{l,j} \rangle$,
    /// 4. Within-layer tangent similarity $\langle \Theta_i, \Theta_j \rangle$.
    #[must_use]
    pub fn build(
        neurons: &[NeuronFeatures],
        dag: Option<&PathwayDag>,
        pathways: &[(NeuralPathway, f32)],
        cfg: AffinityConfig,
    ) -> Self {
        let n = neurons.len();
        let mut graph = UnGraph::with_capacity(n, n * cfg.top_k_within_layer.min(8));
        let mut index = HashMap::with_capacity(n);
        let mut nodes = Vec::with_capacity(n);

        let mean_imp = if n > 0 {
            (neurons.iter().map(|nf| f64::from(nf.importance.max(0.0))).sum::<f64>() / n as f64) as f32
        } else {
            1.0
        }
        .max(1e-12);

        let mut imp_norm = Vec::with_capacity(n);
        let mut by_layer: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (pos, nf) in neurons.iter().enumerate() {
            let idx = graph.add_node(nf.id);
            debug_assert_eq!(idx.index(), pos);
            index.insert(nf.id, idx);
            nodes.push(nf.id);
            imp_norm.push((nf.importance.max(0.0) / mean_imp).max(1e-6));
            by_layer.entry(nf.id.layer).or_default().push(pos);
        }

        let mut edge_acc: HashMap<(usize, usize), f32> = HashMap::new();

        // 1. Cross-layer pathway co-membership weighted by curve-fit fidelity and S_{l,i}.
        if cfg.pathway_weight > 0.0 {
            for (pathway, fidelity) in pathways {
                let fid = fidelity.clamp(0.0, 1.0);
                if fid <= 0.0 || pathway.knots.len() < 2 {
                    continue;
                }
                let knot_pos: Vec<usize> = pathway
                    .knots
                    .iter()
                    .filter_map(|id| index.get(id).map(|ni| ni.index()))
                    .collect();
                for a in 0..knot_pos.len() {
                    let u = knot_pos[a];
                    for &v in &knot_pos[a + 1..] {
                        let w = cfg.pathway_weight * fid * (imp_norm[u] * imp_norm[v]).sqrt();
                        add_edge_weight(&mut edge_acc, u, v, w);
                    }
                }
            }
        }

        // 2. Direct PathwayDag edges (if provided).
        if let Some(dag) = dag {
            if cfg.dag_edge_weight > 0.0 {
                for e in dag.graph.edge_references() {
                    let src_id = dag.graph[e.source()];
                    let dst_id = dag.graph[e.target()];
                    if let (Some(&u), Some(&v)) = (index.get(&src_id), index.get(&dst_id)) {
                        let (ui, vi) = (u.index(), v.index());
                        let w = cfg.dag_edge_weight * e.weight().alignment.max(0.0) * (imp_norm[ui] * imp_norm[vi]).sqrt();
                        add_edge_weight(&mut edge_acc, ui, vi, w);
                    }
                }
            }
        }

        // 3 & 4. Within-layer N-D angular similarity + tangent similarity (parallel per layer).
        if cfg.top_k_within_layer > 0 && (cfg.angular_weight > 0.0 || cfg.tangent_weight > 0.0) {
            for layer_nodes in by_layer.values() {
                if layer_nodes.len() < 2 {
                    continue;
                }
                let top_k = cfg.top_k_within_layer;
                let per_node: Vec<Vec<(usize, usize, f32)>> = layer_nodes
                    .par_iter()
                    .map(|&u| {
                        let nu = &neurons[u];
                        let mut cand: Vec<(usize, f32)> = Vec::new();
                        for &v in layer_nodes {
                            if u == v {
                                continue;
                            }
                            let nv = &neurons[v];
                            let mut sim = 0.0f32;
                            if cfg.angular_weight > 0.0 {
                                sim += cfg.angular_weight * cosine_f32(&nu.mean_dir, &nv.mean_dir).max(0.0);
                            }
                            if cfg.tangent_weight > 0.0 {
                                if let (Some(tu), Some(tv)) = (nu.tangent.as_deref(), nv.tangent.as_deref()) {
                                    sim += cfg.tangent_weight * cosine_f32(tu, tv).max(0.0);
                                }
                            }
                            if sim >= cfg.min_edge_weight {
                                cand.push((v, sim));
                            }
                        }
                        if cand.len() > top_k {
                            cand.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
                            cand.truncate(top_k);
                        }
                        cand.into_iter().map(|(v, sim)| (u, v, sim)).collect()
                    })
                    .collect();

                // Symmetrize within-layer kNN edges (average if directed both ways, half if one-way).
                let mut layer_edges: HashMap<(usize, usize), (f32, u8)> = HashMap::new();
                for list in per_node {
                    for (u, v, sim) in list {
                        let key = if u < v { (u, v) } else { (v, u) };
                        let entry = layer_edges.entry(key).or_insert((0.0, 0));
                        entry.0 += sim;
                        entry.1 += 1;
                    }
                }
                for ((u, v), (sum, cnt)) in layer_edges {
                    add_edge_weight(&mut edge_acc, u, v, sum / f32::from(cnt));
                }
            }
        }

        // Insert edges in deterministic order.
        let mut sorted_edges: Vec<((usize, usize), f32)> = edge_acc
            .into_iter()
            .filter(|&(_, w)| w >= cfg.min_edge_weight)
            .collect();
        sorted_edges.sort_unstable_by_key(|&(k, _)| k);
        for ((u, v), w) in sorted_edges {
            graph.add_edge(NodeIndex::new(u), NodeIndex::new(v), w);
        }

        Self { graph, index, nodes }
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    #[must_use]
    pub fn edge_weight(&self, a: NeuronId, b: NeuronId) -> Option<f32> {
        let u = *self.index.get(&a)?;
        let v = *self.index.get(&b)?;
        self.graph.find_edge(u, v).and_then(|e| self.graph.edge_weight(e).copied())
    }
}

/// Configuration for natural expert count $E$ discovery via modularity-guided
/// community detection on `petgraph`.
#[derive(Debug, Clone, Copy)]
pub struct ClusterDiscoveryConfig {
    /// Modularity resolution parameter $\gamma > 0$ (`1.0` = standard Newman-Girvan modularity;
    /// larger values discover finer-grained experts).
    pub resolution: f64,
    /// Minimum total neurons in a discovered community before merging into its best neighbor.
    pub min_cluster_neurons: usize,
    /// Optional upper bound on discovered experts (`None` = unconstrained natural count).
    pub max_experts: Option<usize>,
    /// Maximum local-moving passes per Louvain level.
    pub max_iters: usize,
}

impl Default for ClusterDiscoveryConfig {
    fn default() -> Self {
        Self {
            resolution: 1.0,
            min_cluster_neurons: 2,
            max_experts: None,
            max_iters: 64,
        }
    }
}

/// Result of natural expert count $E$ discovery.
#[derive(Debug, Clone)]
pub struct ClusterDiscoveryResult {
    /// Naturally discovered expert count $E$ (no hardcoded $E=16$, no forced `ALWAYS`).
    pub num_experts: usize,
    /// Expert ID `0..num_experts` for each neuron in `AffinityGraph::nodes`.
    pub node_labels: Vec<usize>,
    /// Lookup map `NeuronId -> expert_id`.
    pub labels: HashMap<NeuronId, usize>,
    /// Final Newman-Girvan modularity $Q$ of the discovered partition.
    pub modularity: f64,
    /// Per-layer neuron counts per expert (`layer -> vec![count; E]`), naturally allowing
    /// `0` in layers a pathway skips.
    pub layer_counts: BTreeMap<usize, Vec<usize>>,
}

/// Compute modularity $Q$ for an adjacency list `adj[u] = [(v, w)]` (undirected, may include self-loops)
/// and community assignment `comm[u]`.
fn compute_modularity(adj: &[Vec<(usize, f64)>], comm: &[usize], resolution: f64) -> f64 {
    let n = adj.len();
    if n == 0 {
        return 0.0;
    }
    let mut deg = vec![0.0f64; n];
    let mut two_m = 0.0f64;
    for (u, nbrs) in adj.iter().enumerate() {
        for &(v, w) in nbrs {
            if u == v {
                deg[u] += w;
                two_m += w;
            } else {
                deg[u] += w;
                two_m += w;
            }
        }
    }
    if two_m <= 1e-12 {
        return 0.0;
    }
    let mut in_w: HashMap<usize, f64> = HashMap::new();
    let mut tot_w: HashMap<usize, f64> = HashMap::new();
    for (u, nbrs) in adj.iter().enumerate() {
        let cu = comm[u];
        *tot_w.entry(cu).or_insert(0.0) += deg[u];
        for &(v, w) in nbrs {
            if comm[v] == cu {
                *in_w.entry(cu).or_insert(0.0) += w;
            }
        }
    }
    let mut q = 0.0f64;
    for (&c, &tot) in &tot_w {
        let internal = in_w.get(&c).copied().unwrap_or(0.0);
        q += internal / two_m - resolution * (tot / two_m).powi(2);
    }
    q
}

/// Discover the natural expert count $E$ and initial cluster labels from `affinity`
/// using multi-level Louvain modularity optimization on `petgraph::UnGraph`.
///
/// Never hardcodes $E=16$, never uses a BOS-giant heuristic, never creates a forced
/// `ALWAYS` shared expert, and naturally produces width `0` in layers a pathway skips.
#[must_use]
pub fn discover_natural_clusters(
    affinity: &AffinityGraph,
    cfg: ClusterDiscoveryConfig,
) -> ClusterDiscoveryResult {
    let n = affinity.node_count();
    if n == 0 {
        return ClusterDiscoveryResult {
            num_experts: 0,
            node_labels: Vec::new(),
            labels: HashMap::new(),
            modularity: 0.0,
            layer_counts: BTreeMap::new(),
        };
    }

    // Build initial adjacency list from petgraph UnGraph.
    let mut base_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for e in affinity.graph.edge_references() {
        let u = e.source().index();
        let v = e.target().index();
        let w = f64::from((*e.weight()).max(0.0));
        if w > 0.0 {
            if u == v {
                base_adj[u].push((u, w));
            } else {
                base_adj[u].push((v, w));
                base_adj[v].push((u, w));
            }
        }
    }

    let resolution = cfg.resolution.max(1e-6);
    let mut cur_adj = base_adj.clone();
    let mut node_to_cur: Vec<usize> = (0..n).collect();

    // Multi-level Louvain: Phase 1 (local moving) + Phase 2 (super-node aggregation).
    for _level in 0..16 {
        let m_nodes = cur_adj.len();
        let mut deg = vec![0.0f64; m_nodes];
        let mut two_m = 0.0f64;
        for (u, nbrs) in cur_adj.iter().enumerate() {
            for &(_, w) in nbrs {
                deg[u] += w;
                two_m += w;
            }
        }
        if two_m <= 1e-12 {
            break;
        }

        let mut comm: Vec<usize> = (0..m_nodes).collect();
        let mut sigma_tot = deg.clone();
        let mut moved_any_level = false;

        for _iter in 0..cfg.max_iters.max(1) {
            let mut moved = false;
            for u in 0..m_nodes {
                let cu = comm[u];
                let ku = deg[u];
                if ku <= 1e-12 {
                    continue;
                }
                // Temporarily remove u from its current community.
                sigma_tot[cu] -= ku;

                let mut nbr_comm_w: BTreeMap<usize, f64> = BTreeMap::new();
                for &(v, w) in &cur_adj[u] {
                    if v != u {
                        *nbr_comm_w.entry(comm[v]).or_insert(0.0) += w;
                    }
                }
                // Ensure current community is always considered as a candidate.
                nbr_comm_w.entry(cu).or_insert(0.0);

                let mut best_c = cu;
                let mut best_gain = f64::NEG_INFINITY;
                for (&c, &k_u_c) in &nbr_comm_w {
                    // Modularity gain of placing u into community c (up to common scale 1 / two_m).
                    let gain = k_u_c - resolution * (sigma_tot[c] * ku) / two_m;
                    if gain > best_gain + 1e-12 || ((gain - best_gain).abs() <= 1e-12 && c < best_c) {
                        best_gain = gain;
                        best_c = c;
                    }
                }

                comm[u] = best_c;
                sigma_tot[best_c] += ku;
                if best_c != cu {
                    moved = true;
                    moved_any_level = true;
                }
            }
            if !moved {
                break;
            }
        }

        if !moved_any_level {
            break;
        }

        // Compact communities into 0..num_c.
        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut next_id = 0usize;
        for c in &mut comm {
            let id = *remap.entry(*c).or_insert_with(|| {
                let v = next_id;
                next_id += 1;
                v
            });
            *c = id;
        }

        // Update original node -> super-node mapping.
        for x in &mut node_to_cur {
            *x = comm[*x];
        }

        if next_id >= m_nodes {
            break;
        }

        // Phase 2: aggregate graph into `next_id` super-nodes, preserving exact degrees and 2m.
        let mut super_edges: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        for (u, nbrs) in cur_adj.iter().enumerate() {
            let cu = comm[u];
            for &(v, w) in nbrs {
                let cv = comm[v];
                if cu == cv {
                    // Every directed half-edge inside community cu adds w to the self-loop,
                    // preserving deg[cu] = sum_{u in cu} deg[u] and 2m.
                    *super_edges.entry((cu, cu)).or_insert(0.0) += w;
                } else if u < v {
                    let key = if cu < cv { (cu, cv) } else { (cv, cu) };
                    *super_edges.entry(key).or_insert(0.0) += w;
                }
            }
        }
        let mut next_adj = vec![Vec::new(); next_id];
        for ((a, b), w) in super_edges {
            if a == b {
                next_adj[a].push((a, w));
            } else {
                next_adj[a].push((b, w));
                next_adj[b].push((a, w));
            }
        }
        cur_adj = next_adj;
    }

    // Compact final labels.
    let mut node_labels = compact_labels(&node_to_cur);
    let mut num_experts = node_labels.iter().copied().max().map_or(0, |m| m + 1);

    // Merge tiny clusters (< min_cluster_neurons) into their strongest connected neighbor.
    if cfg.min_cluster_neurons > 1 && num_experts > 1 {
        loop {
            let mut sizes = vec![0usize; num_experts];
            for &c in &node_labels {
                sizes[c] += 1;
            }
            let Some((small_c, _)) = sizes
                .iter()
                .enumerate()
                .filter(|&(_, &sz)| sz > 0 && sz < cfg.min_cluster_neurons)
                .min_by_key(|&(_, &sz)| sz)
            else {
                break;
            };
            // Find strongest neighboring community.
            let mut nbr_w: HashMap<usize, f64> = HashMap::new();
            for (u, &cu) in node_labels.iter().enumerate() {
                if cu == small_c {
                    for &(v, w) in &base_adj[u] {
                        let cv = node_labels[v];
                        if cv != small_c {
                            *nbr_w.entry(cv).or_insert(0.0) += w;
                        }
                    }
                }
            }
            let target = nbr_w
                .into_iter()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(c, _)| c);
            let Some(target_c) = target else {
                // Disconnected tiny component: merge into smallest remaining cluster if any.
                let fallback = sizes
                    .iter()
                    .enumerate()
                    .filter(|&(c, &sz)| c != small_c && sz > 0)
                    .min_by_key(|&(_, &sz)| sz)
                    .map(|(c, _)| c);
                let Some(fc) = fallback else { break };
                for c in &mut node_labels {
                    if *c == small_c {
                        *c = fc;
                    }
                }
                node_labels = compact_labels(&node_labels);
                num_experts = node_labels.iter().copied().max().map_or(0, |m| m + 1);
                continue;
            };
            for c in &mut node_labels {
                if *c == small_c {
                    *c = target_c;
                }
            }
            node_labels = compact_labels(&node_labels);
            num_experts = node_labels.iter().copied().max().map_or(0, |m| m + 1);
            if num_experts <= 1 {
                break;
            }
        }
    }

    // Optional upper bound on E: greedily merge highest inter-community weight pair.
    if let Some(max_e) = cfg.max_experts {
        let cap = max_e.max(1);
        while num_experts > cap {
            let mut pair_w: HashMap<(usize, usize), f64> = HashMap::new();
            for (u, nbrs) in base_adj.iter().enumerate() {
                let cu = node_labels[u];
                for &(v, w) in nbrs {
                    let cv = node_labels[v];
                    if cu < cv {
                        *pair_w.entry((cu, cv)).or_insert(0.0) += w;
                    }
                }
            }
            let (a, b) = pair_w
                .into_iter()
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .map(|(k, _)| k)
                .unwrap_or((num_experts - 2, num_experts - 1));
            for c in &mut node_labels {
                if *c == b {
                    *c = a;
                }
            }
            node_labels = compact_labels(&node_labels);
            num_experts = node_labels.iter().copied().max().map_or(0, |m| m + 1);
        }
    }

    let modularity = compute_modularity(&base_adj, &node_labels, resolution);

    let mut labels = HashMap::with_capacity(n);
    let mut layer_counts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&id, &c) in affinity.nodes.iter().zip(&node_labels) {
        labels.insert(id, c);
        let counts = layer_counts.entry(id.layer).or_insert_with(|| vec![0usize; num_experts]);
        counts[c] += 1;
    }

    ClusterDiscoveryResult {
        num_experts,
        node_labels,
        labels,
        modularity,
        layer_counts,
    }
}

fn compact_labels(raw: &[usize]) -> Vec<usize> {
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut next_id = 0usize;
    raw.iter()
        .map(|&c| {
            *remap.entry(c).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            })
        })
        .collect()
}

/// Configuration for Stage 2B router-coupled differentiable refinement.
#[derive(Debug, Clone, Copy)]
pub struct RouterCoupledConfig {
    /// Number of top-$k$ router-predicted experts evaluated in $\mathcal{L}_{\text{route-top-}k}$.
    pub top_k: usize,
    /// Weight $\lambda_{\text{cone}}$ on angular cone tightness $\mathcal{L}_{\text{cone}}(A, r)$.
    pub lambda_cone: f32,
    /// Weight $\lambda_{\text{path}}$ on spline/pathway coherence $\mathcal{L}_{\text{path}}(A, \mathcal{G})$.
    pub lambda_path: f32,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Maximum optimization steps.
    pub max_steps: usize,
    /// Initial logit value placed on the discovered cluster label ($0$ elsewhere).
    pub init_logit: f32,
    /// Straight-through sigmoid sharpness $\beta$ for router top-$k$ gradient flow.
    pub ste_sharpness: f32,
    /// Evaluate held-out router-predicted outside-importance every `eval_every` steps.
    pub eval_every: usize,
    /// Early-stopping patience in number of evaluations without held-out improvement.
    pub patience: usize,
    /// Minimum held-out improvement required to reset early-stopping patience.
    pub min_delta: f32,
}

impl Default for RouterCoupledConfig {
    fn default() -> Self {
        Self {
            top_k: 2,
            lambda_cone: 0.25,
            lambda_path: 0.1,
            learning_rate: 0.1,
            max_steps: 200,
            init_logit: 1.5,
            ste_sharpness: 10.0,
            eval_every: 1,
            patience: 25,
            min_delta: 1e-5,
        }
    }
}

/// Per-layer token importance and neuron directional statistics for router-coupled refinement.
#[derive(Debug, Clone)]
pub struct RefinementLayerData {
    pub layer: usize,
    /// Number of neurons $U_l$ in this layer.
    pub units: usize,
    /// Routing block index $b$ to which this layer belongs.
    pub block: usize,
    /// Per-neuron accumulated importance $S_{l,i}$, length `units`.
    pub importance: Vec<f32>,
    /// Per-neuron mean active input direction $\bar{x}_{l,i} \in S^{d-1}$, flattened `[units, d]`.
    pub mean_dirs: Vec<f32>,
    /// Training token importance $I_{l,i,s}$, flattened `[fit_tokens, units]`.
    pub fit_importance: Vec<f32>,
    /// Held-out validation ($\mathcal{V}$) token importance $I_{l,i,s}$, flattened `[held_tokens, units]`.
    pub held_importance: Vec<f32>,
}

/// Routing block token hidden states for training and held-out validation $\mathcal{V}$.
#[derive(Debug, Clone)]
pub struct RefinementBlockStates {
    pub hidden_dim: usize,
    pub fit_tokens: usize,
    pub held_tokens: usize,
    /// Normalized block-entry hidden states $\hat{x}_{l_0, s}$ for training, flattened `[fit_tokens, d]`.
    pub fit_x_hat: Vec<f32>,
    /// Normalized block-entry hidden states $\hat{x}_{l_0, s}$ for validation $\mathcal{V}$, flattened `[held_tokens, d]`.
    pub held_x_hat: Vec<f32>,
}

/// Output of Stage 2B router-coupled differentiable refinement.
#[derive(Debug, Clone)]
pub struct RefinementResult {
    /// Best soft assignment logits $Z \in \mathbb{R}^{N \times E}$ (flattened row-major)
    /// selected by lowest held-out router-predicted outside-importance on $\mathcal{V}$.
    pub logits: Vec<f32>,
    /// Number of neurons $N = \sum_l U_l$.
    pub num_neurons: usize,
    /// Number of experts $E$.
    pub num_experts: usize,
    /// Held-out router-predicted outside-importance before optimization (step 0).
    pub initial_held_outside: f32,
    /// Best held-out router-predicted outside-importance achieved.
    pub best_held_outside: f32,
    /// Step index at which `best_held_outside` was achieved.
    pub best_step: usize,
    /// Total Adam steps executed before completion or early stopping.
    pub steps_run: usize,
    /// Closed-form linear router prototypes $r_{b,e}$ per block, each flattened `[E, d]`.
    pub router_prototypes: Vec<Vec<f32>>,
}

/// Evaluate exact held-out router-predicted outside-importance over $\mathcal{V}$
/// using hard discretized assignments (`argmax_e Z`) and closed-form linear router prototypes $r_{b,e}$.
fn eval_held_router_outside(
    z_host: &[f32],
    layers: &[RefinementLayerData],
    offsets: &[usize],
    blocks: &[RefinementBlockStates],
    num_experts: usize,
    top_k: usize,
) -> (f32, Vec<Vec<f32>>) {
    let e = num_experts;
    let num_blocks = blocks.len();

    // Hard assignments per neuron.
    let total_n = *offsets.last().unwrap_or(&0);
    let mut hard = vec![0usize; total_n];
    for i in 0..total_n {
        let row = &z_host[i * e..(i + 1) * e];
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (j, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_e = j;
            }
        }
        hard[i] = best_e;
    }

    // Closed-form linear router prototypes r_{b,e} = normalize(sum_{(l,i) in b, hard=e} mu_{l,i}).
    let mut prototypes: Vec<Vec<f32>> = blocks.iter().map(|b| vec![0.0f32; e * b.hidden_dim]).collect();
    for (li, layer) in layers.iter().enumerate() {
        let b = layer.block;
        let d = blocks[b].hidden_dim;
        let off = offsets[li];
        for i in 0..layer.units {
            let ex = hard[off + i];
            let s = layer.importance[i].max(0.0);
            let dir = &layer.mean_dirs[i * d..(i + 1) * d];
            let proto = &mut prototypes[b][ex * d..(ex + 1) * d];
            for k in 0..d {
                proto[k] += s * dir[k];
            }
        }
    }
    for (b, proto) in prototypes.iter_mut().enumerate() {
        let d = blocks[b].hidden_dim;
        for ex in 0..e {
            let row = &mut proto[ex * d..(ex + 1) * d];
            let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
            if norm > 1e-12 {
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
        }
    }

    if top_k >= e {
        return (0.0, prototypes);
    }

    // Precompute router top-k expert masks per block on held-out tokens.
    let mut block_keep: Vec<Vec<bool>> = Vec::with_capacity(num_blocks);
    for (b, bs) in blocks.iter().enumerate() {
        let t = bs.held_tokens;
        let d = bs.hidden_dim;
        let mut keep = vec![false; t * e];
        for s in 0..t {
            let x = &bs.held_x_hat[s * d..(s + 1) * d];
            let mut scored: Vec<(usize, f32)> = (0..e)
                .map(|ex| {
                    let r = &prototypes[b][ex * d..(ex + 1) * d];
                    let dot: f32 = x.iter().zip(r.iter()).map(|(&a, &c)| a * c).sum();
                    (ex, dot)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(ex, _) in scored.iter().take(top_k) {
                keep[s * e + ex] = true;
            }
        }
        block_keep.push(keep);
    }

    // Compute average held-out outside-importance across active layers.
    let mut total_outside = 0.0f64;
    let mut active_layers = 0usize;
    for (li, layer) in layers.iter().enumerate() {
        let b = layer.block;
        let t = blocks[b].held_tokens;
        if layer.units == 0 || t == 0 {
            continue;
        }
        active_layers += 1;
        let off = offsets[li];
        let keep = &block_keep[b];
        let mut layer_out = 0.0f64;
        for s in 0..t {
            let imp_row = &layer.held_importance[s * layer.units..(s + 1) * layer.units];
            let mut tot_imp = 0.0f64;
            let mut out_imp = 0.0f64;
            for i in 0..layer.units {
                let v = f64::from(imp_row[i].max(0.0));
                tot_imp += v;
                let ex = hard[off + i];
                if !keep[s * e + ex] {
                    out_imp += v;
                }
            }
            if tot_imp > 1e-12 {
                layer_out += out_imp / tot_imp;
            }
        }
        total_outside += layer_out / t as f64;
    }

    let mean_outside = if active_layers > 0 { (total_outside / active_layers as f64) as f32 } else { 0.0 };
    (mean_outside, prototypes)
}

/// Refine soft expert assignment logits $Z \in \mathbb{R}^{N \times E}$ ($A = \operatorname{softmax}(Z, \dim=1)$)
/// under Adam with closed-form linear router prototypes $r_{b,e}$ minimizing:
/// $$\mathcal{L}_{\text{group}} = \mathcal{L}_{\text{route-top-}k}(A, r) + \lambda_{\text{cone}}\mathcal{L}_{\text{cone}}(A, r) + \lambda_{\text{path}}\mathcal{L}_{\text{path}}(A, \mathcal{G})$$
/// Early-stopped on held-out router-predicted outside-importance over $\mathcal{V}$, keeping best $Z$.
#[must_use]
pub fn refine_grouping(
    layers: &[RefinementLayerData],
    blocks: &[RefinementBlockStates],
    initial_labels: &[usize],
    num_experts: usize,
    path_edges: &[(usize, usize, f32)],
    cfg: RouterCoupledConfig,
    device: &Device,
) -> RefinementResult {
    let mut offsets = vec![0usize; layers.len() + 1];
    for (l, ld) in layers.iter().enumerate() {
        offsets[l + 1] = offsets[l] + ld.units;
    }
    let total_n = offsets[layers.len()];
    let e = num_experts.max(1);

    if total_n == 0 || blocks.is_empty() {
        return RefinementResult {
            logits: Vec::new(),
            num_neurons: 0,
            num_experts: e,
            initial_held_outside: 0.0,
            best_held_outside: 0.0,
            best_step: 0,
            steps_run: 0,
            router_prototypes: Vec::new(),
        };
    }

    // Initialize Z from cluster labels.
    let mut z0 = vec![0.0f32; total_n * e];
    for i in 0..total_n {
        let c = initial_labels.get(i).copied().unwrap_or(0).min(e - 1);
        z0[i * e + c] = cfg.init_logit;
    }

    let (initial_held, initial_protos) = eval_held_router_outside(&z0, layers, &offsets, blocks, e, cfg.top_k);
    let mut best_held = initial_held;
    let mut best_z = z0.clone();
    let mut best_protos = initial_protos;
    let mut best_step = 0usize;

    if cfg.max_steps == 0 || e <= 1 {
        return RefinementResult {
            logits: best_z,
            num_neurons: total_n,
            num_experts: e,
            initial_held_outside: initial_held,
            best_held_outside: best_held,
            best_step,
            steps_run: 0,
            router_prototypes: best_protos,
        };
    }

    // Pre-build per-block neuron index lists and constant tensors on `device`.
    let num_blocks = blocks.len();
    let mut block_layers: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    for (li, ld) in layers.iter().enumerate() {
        block_layers[ld.block].push(li);
    }

    let mut block_node_idx: Vec<Vec<i64>> = vec![Vec::new(); num_blocks];
    let mut block_mu: Vec<Tensor<2>> = Vec::with_capacity(num_blocks);
    let mut block_xbar: Vec<Tensor<2>> = Vec::with_capacity(num_blocks);
    let mut block_s: Vec<Tensor<2>> = Vec::with_capacity(num_blocks);
    let mut block_fit_x: Vec<Tensor<2>> = Vec::with_capacity(num_blocks);

    let mut total_s = 0.0f64;
    for (b, bs) in blocks.iter().enumerate() {
        let d = bs.hidden_dim;
        let mut mu_v = Vec::new();
        let mut xbar_v = Vec::new();
        let mut s_v = Vec::new();
        for &li in &block_layers[b] {
            let ld = &layers[li];
            let off = offsets[li];
            for i in 0..ld.units {
                block_node_idx[b].push((off + i) as i64);
                let si = ld.importance[i].max(0.0);
                total_s += f64::from(si);
                s_v.push(si);
                let dir = &ld.mean_dirs[i * d..(i + 1) * d];
                xbar_v.extend_from_slice(dir);
                for &v in dir {
                    mu_v.push(si * v);
                }
            }
        }
        let nb = s_v.len().max(1);
        if s_v.is_empty() {
            mu_v.resize(d, 0.0);
            xbar_v.resize(d, 0.0);
            s_v.push(0.0);
        }
        block_mu.push(tensor(mu_v, [nb, d], device));
        block_xbar.push(tensor(xbar_v, [nb, d], device));
        block_s.push(tensor(s_v, [nb, 1], device));
        block_fit_x.push(tensor(bs.fit_x_hat.clone(), [bs.fit_tokens.max(1), d], device));
    }
    let total_s = total_s.max(1e-12);

    let block_idx_t: Vec<Option<burn::tensor::Tensor<1, burn::tensor::Int>>> = block_node_idx
        .iter()
        .map(|idx| if idx.is_empty() { None } else { Some(ints(idx.clone(), [idx.len()], device)) })
        .collect();

    let layer_fit_imp: Vec<Option<Tensor<2>>> = layers
        .iter()
        .map(|ld| {
            let t = blocks[ld.block].fit_tokens;
            if ld.units == 0 || t == 0 {
                None
            } else {
                Some(tensor(ld.fit_importance.clone(), [t, ld.units], device))
            }
        })
        .collect();

    let active_layers = layer_fit_imp.iter().filter(|x| x.is_some()).count().max(1);

    // Pathway edges for L_path.
    let (pi, pj, pw): (Vec<i64>, Vec<i64>, Vec<f32>) = path_edges
        .iter()
        .filter(|&&(u, v, w)| u < total_n && v < total_n && u != v && w > 0.0)
        .fold((Vec::new(), Vec::new(), Vec::new()), |(mut a, mut b, mut c), &(u, v, w)| {
            a.push(u as i64);
            b.push(v as i64);
            c.push(w);
            (a, b, c)
        });
    let np = pw.len();
    let wsum: f64 = pw.iter().map(|&w| f64::from(w)).sum::<f64>().max(1e-12);
    let path_tensors = if np > 0 && cfg.lambda_path > 0.0 {
        Some((ints(pi, [np], device), ints(pj, [np], device), tensor(pw, [np, 1], device)))
    } else {
        None
    };

    let mut z = tensor(z0, [total_n, e], device);
    let (mut m1, mut m2) = (z.zeros_like(), z.zeros_like());
    let addev = device.clone().autodiff();
    let eval_every = cfg.eval_every.max(1);
    let mut no_improve = 0usize;
    let mut steps_run = 0usize;

    for step in 1..=cfg.max_steps {
        steps_run = step;
        let za = Tensor::<2>::from_inner(z.clone()).require_grad();
        let a = activation::softmax(za.clone(), 1);

        let mut loss_route = Tensor::<1>::zeros([1], &addev);
        let mut loss_cone = Tensor::<1>::zeros([1], &addev);

        for b in 0..num_blocks {
            let Some(ref idx_t) = block_idx_t[b] else { continue };
            let bs = &blocks[b];
            let a_b = a.clone().select(0, Tensor::from_inner(idx_t.clone()));

            // Closed-form linear router prototypes r_{b,e} = normalize(A_b^T M_b).
            let r_raw = a_b.clone().transpose().matmul(Tensor::from_inner(block_mu[b].clone()));
            let r_norm = r_raw.clone().powi_scalar(2).sum_dim(1).clamp_min(1e-12).sqrt();
            let r_b = r_raw / r_norm; // [E, d]

            // L_cone = -sum_{l,i,e} A_{l,i,e} S_{l,i} <xbar_{l,i}, r_{b,e}> / total_s
            if cfg.lambda_cone > 0.0 {
                let cos_mat = Tensor::from_inner(block_xbar[b].clone()).matmul(r_b.clone().transpose());
                let weighted = a_b * Tensor::from_inner(block_s[b].clone()) * cos_mat;
                loss_cone = loss_cone - weighted.sum().reshape([1]) / total_s;
            }

            // L_route-top-k via Straight-Through Estimator on router scores x_hat * r_{b,e}.
            if bs.fit_tokens > 0 && cfg.top_k < e {
                let t = bs.fit_tokens;
                let scores = Tensor::from_inner(block_fit_x[b].clone()).matmul(r_b.transpose()); // [T, E]
                let scores_host = host(scores.clone().no_grad());
                let mut hard_keep = vec![0.0f32; t * e];
                let mut tau = vec![0.0f32; t];
                for s in 0..t {
                    let row = &scores_host[s * e..(s + 1) * e];
                    let mut order: Vec<usize> = (0..e).collect();
                    order.sort_by(|&x, &y| row[y].total_cmp(&row[x]));
                    for &ex in order.iter().take(cfg.top_k) {
                        hard_keep[s * e + ex] = 1.0;
                    }
                    tau[s] = if cfg.top_k == 0 {
                        row[order[0]] + 1.0
                    } else {
                        0.5 * (row[order[cfg.top_k - 1]] + row[order[cfg.top_k]])
                    };
                }
                let hard_t = Tensor::from_inner(tensor(hard_keep, [t, e], device));
                let tau_t = Tensor::from_inner(tensor(tau, [t, 1], device));
                let soft_t = activation::sigmoid((scores - tau_t) * f64::from(cfg.ste_sharpness));
                let keep_t = soft_t.clone() + (hard_t - Tensor::from_inner(soft_t.no_grad()));
                let drop_t = keep_t.neg() + 1.0;

                for &li in &block_layers[b] {
                    let Some(ref imp_t) = layer_fit_imp[li] else { continue };
                    let a_l = a.clone().slice([offsets[li]..offsets[li + 1], 0..e]);
                    let m_l = Tensor::from_inner(imp_t.clone()).matmul(a_l);
                    let m_norm = m_l.clone() / m_l.sum_dim(1).clamp_min(1e-12);
                    loss_route = loss_route + (drop_t.clone() * m_norm).sum().reshape([1]) / (t * active_layers) as f64;
                }
            }
        }

        let mut total_loss = loss_route + loss_cone * f64::from(cfg.lambda_cone);

        if let Some((ref ii, ref jj, ref ww)) = path_tensors {
            let d = a.clone().select(0, Tensor::from_inner(ii.clone())) - a.select(0, Tensor::from_inner(jj.clone()));
            let loss_path = (d.powi_scalar(2).sum_dim(1) * Tensor::from_inner(ww.clone())).sum().reshape([1]) / wsum;
            total_loss = total_loss + loss_path * f64::from(cfg.lambda_path);
        }

        let grads = total_loss.backward();
        let gz = za.grad(&grads).expect("stage2b grouping gradient");
        m1 = m1 * 0.9 + gz.clone() * 0.1;
        m2 = m2 * 0.999 + gz.powi_scalar(2) * 0.001;
        let (b1, b2) = (1.0 - 0.9f64.powi(step as i32), 1.0 - 0.999f64.powi(step as i32));
        z = z - (m1.clone() / b1) / ((m2.clone() / b2).sqrt() + 1e-8) * cfg.learning_rate;

        if step % eval_every == 0 || step == cfg.max_steps {
            let z_host = host(z.clone());
            let (held_out, protos) = eval_held_router_outside(&z_host, layers, &offsets, blocks, e, cfg.top_k);
            if held_out + cfg.min_delta < best_held {
                best_held = held_out;
                best_z = z_host;
                best_protos = protos;
                best_step = step;
                no_improve = 0;
            } else {
                no_improve += 1;
                if no_improve >= cfg.patience {
                    break;
                }
            }
        }
    }

    RefinementResult {
        logits: best_z,
        num_neurons: total_n,
        num_experts: e,
        initial_held_outside: initial_held,
        best_held_outside: best_held,
        best_step,
        steps_run,
        router_prototypes: best_protos,
    }
}

/// Ragged partition across layers with validated `mummu_format::ExpertWidth` widths
/// ($0$, $2^a$, or $2^a + 2^b \ge 2$) preserving exact $\sum_{e=0}^{E-1} w_{l,e} = U_l$.
#[derive(Debug, Clone)]
pub struct RaggedPartition {
    /// Per-layer validated widths `[layers][num_experts]`.
    pub widths: Vec<Vec<ExpertWidth>>,
    /// Per-layer neuron-to-expert assignment `[layers][U_l]`.
    pub assignments: Vec<Vec<usize>>,
    /// Number of experts $E$.
    pub num_experts: usize,
}

/// Generate all sorted valid `ExpertWidth` values in `0..=max_w`.
/// When `even_only` is true, restricts non-zero widths to even `2^a` / `2^a + 2^b` ($b \ge 1$).
fn valid_widths_up_to(max_w: usize, even_only: bool) -> Vec<usize> {
    let mut out = vec![0usize];
    let mut a = 2usize;
    while a <= max_w {
        out.push(a);
        let mut b = if even_only { 2usize } else { 1usize };
        while b < a {
            let s = a + b;
            if s <= max_w && ExpertWidth::is_valid(s) {
                out.push(s);
            }
            b *= 2;
        }
        a = match a.checked_mul(2) {
            Some(v) => v,
            None => break,
        };
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn nearest_in_sorted(vals: &[usize], target: usize) -> usize {
    let i = vals.partition_point(|&s| s < target);
    if i == 0 {
        vals[0]
    } else if i >= vals.len() {
        *vals.last().unwrap()
    } else if vals[i] - target <= target - vals[i - 1] {
        vals[i]
    } else {
        vals[i - 1]
    }
}

/// Attempt to snap `want` (length `e`, sum `u_l`) to exact `vals` summing to `u_l`.
fn snap_counts_exact(want: &[usize], u_l: usize, vals: &[usize]) -> Option<Vec<usize>> {
    let e = want.len();
    if u_l == 0 {
        return Some(vec![0; e]);
    }
    if e == 0 {
        return None;
    }

    // 1. Initial nearest valid width for each expert.
    let mut w: Vec<usize> = want
        .iter()
        .map(|&wt| if wt == 0 { 0 } else { nearest_in_sorted(vals, wt) })
        .collect();

    let pos_in_vals = |x: usize| vals.binary_search(&x).unwrap();

    // 2. Greedy single-expert steps toward exact sum.
    let max_steps = 4 * (e + u_l) + 16;
    for _ in 0..max_steps {
        let sum: usize = w.iter().sum();
        if sum == u_l {
            return Some(w);
        }
        if sum > u_l {
            let excess = sum - u_l;
            // Prefer a step down that does not overshoot below u_l, minimizing distortion.
            let mut best: Option<(usize, usize, i64)> = None;
            for j in 0..e {
                if w[j] == 0 {
                    continue;
                }
                let p = pos_in_vals(w[j]);
                if p == 0 {
                    continue;
                }
                let prev = vals[p - 1];
                let step = w[j] - prev;
                let overshoot_penalty = if step <= excess { 0 } else { 1_000_000 };
                let dist_delta = (prev as i64 - want[j] as i64).abs() - (w[j] as i64 - want[j] as i64).abs();
                let cost = overshoot_penalty + dist_delta * 1024 - (step.min(excess) as i64);
                if best.is_none_or(|b| cost < b.2) {
                    best = Some((j, prev, cost));
                }
            }
            match best {
                Some((j, prev, _)) => w[j] = prev,
                None => break,
            }
        } else {
            let deficit = u_l - sum;
            // Step up an expert by at most `deficit`.
            let mut best: Option<(usize, usize, i64)> = None;
            for j in 0..e {
                let p = pos_in_vals(w[j]);
                if p + 1 >= vals.len() {
                    continue;
                }
                let next = vals[p + 1];
                let step = next - w[j];
                if step > deficit {
                    continue;
                }
                let zero_penalty = if want[j] == 0 && w[j] == 0 { 100_000 } else { 0 };
                let dist_delta = (next as i64 - want[j] as i64).abs() - (w[j] as i64 - want[j] as i64).abs();
                let cost = zero_penalty + dist_delta * 1024 - (step as i64);
                if best.is_none_or(|b| cost < b.2) {
                    best = Some((j, next, cost));
                }
            }
            if let Some((j, next, _)) = best {
                w[j] = next;
            } else {
                // 3. Pairwise exact two-pointer adjustment (handles e.g. [48, 48] -> [64, 36] for U_l = 100).
                let mut best_pair: Option<(usize, usize, usize, usize, i64)> = None;
                for i in 0..e {
                    for j in (i + 1)..e {
                        let target = w[i] + w[j] + deficit;
                        let mut lo = 0usize;
                        let mut hi = vals.len() - 1;
                        while lo <= hi {
                            let s = vals[lo] + vals[hi];
                            if s == target {
                                for &(vi, vj) in &[(vals[lo], vals[hi]), (vals[hi], vals[lo])] {
                                    let cost = (vi as i64 - want[i] as i64).abs()
                                        + (vj as i64 - want[j] as i64).abs()
                                        - (w[i] as i64 - want[i] as i64).abs()
                                        - (w[j] as i64 - want[j] as i64).abs();
                                    if best_pair.is_none_or(|bp| cost < bp.4) {
                                        best_pair = Some((i, j, vi, vj, cost));
                                    }
                                }
                                lo += 1;
                                if hi == 0 {
                                    break;
                                }
                                hi -= 1;
                            } else if s < target {
                                lo += 1;
                            } else {
                                if hi == 0 {
                                    break;
                                }
                                hi -= 1;
                            }
                        }
                    }
                }
                if let Some((i, j, vi, vj, _)) = best_pair {
                    w[i] = vi;
                    w[j] = vj;
                    return Some(w);
                }
                break;
            }
        }
    }

    if w.iter().sum::<usize>() == u_l {
        return Some(w);
    }

    // 4. Exact fallback: decompose `u_l` directly into valid widths across the top-wanted experts.
    let mut order: Vec<usize> = (0..e).collect();
    order.sort_by(|&a, &b| want[b].cmp(&want[a]));
    let mut rem = u_l;
    let mut exact = vec![0usize; e];
    for (pos, &j) in order.iter().enumerate() {
        if rem == 0 {
            break;
        }
        let slots_left = e - pos;
        if slots_left == 1 {
            if vals.binary_search(&rem).is_ok() {
                exact[j] = rem;
                rem = 0;
            }
            break;
        }
        // Pick the largest valid width <= rem that leaves a representable remainder
        // (at least 0 or >= 2).
        let ideal = want[j].min(rem);
        let mut pick = 0usize;
        for &v in vals.iter().rev() {
            if v <= rem {
                let left = rem - v;
                if left == 0 || left >= 2 {
                    if pick == 0 || (v as isize - ideal as isize).abs() < (pick as isize - ideal as isize).abs() {
                        pick = v;
                    }
                }
            }
        }
        exact[j] = pick;
        rem -= pick;
    }
    if rem == 0 { Some(exact) } else { None }
}

/// Discretize per-layer soft assignment logits `[num_neurons, num_experts]`, snap every
/// non-zero width to a valid `mummu_format::ExpertWidth` ($0$, $2^a$, or $2^a + 2^b \ge 2$)
/// preserving exact $\sum_{e=0}^{E-1} w_{l,e} = U_l$, and reassign neurons by highest
/// soft-logit margin to fill each expert to its exact width.
///
/// # Errors
/// Returns an error if `logits.len() != num_neurons * num_experts` or if `(num_neurons, num_experts)`
/// cannot be decomposed into valid `ExpertWidth`s (e.g., `num_neurons == 1` or `num_experts == 0` with `num_neurons > 0`).
pub fn snap_layer_widths(
    logits: &[f32],
    num_neurons: usize,
    num_experts: usize,
) -> Result<(Vec<ExpertWidth>, Vec<usize>), String> {
    if logits.len() != num_neurons * num_experts {
        return Err(format!(
            "logits length {} != num_neurons ({num_neurons}) * num_experts ({num_experts})",
            logits.len()
        ));
    }
    if num_neurons == 0 {
        return Ok((vec![ExpertWidth::SKIP; num_experts], Vec::new()));
    }
    if num_experts == 0 {
        return Err("cannot assign neurons with num_experts == 0".to_string());
    }

    // 1. Initial argmax discretization to measure desired widths.
    let mut want = vec![0usize; num_experts];
    for i in 0..num_neurons {
        let row = &logits[i * num_experts..(i + 1) * num_experts];
        let mut best_e = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (e, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_e = e;
            }
        }
        want[best_e] += 1;
    }

    // 2. Snap counts to exact valid ExpertWidths summing to num_neurons.
    // Prefer even 2^a / 2^a + 2^b (b >= 1) when num_neurons is even; fall back to all valid ExpertWidths.
    let snapped = if num_neurons % 2 == 0 {
        let even_vals = valid_widths_up_to(num_neurons, true);
        snap_counts_exact(&want, num_neurons, &even_vals).or_else(|| {
            let all_vals = valid_widths_up_to(num_neurons, false);
            snap_counts_exact(&want, num_neurons, &all_vals)
        })
    } else {
        let all_vals = valid_widths_up_to(num_neurons, false);
        snap_counts_exact(&want, num_neurons, &all_vals)
    };

    let raw_widths = snapped.ok_or_else(|| {
        format!("cannot decompose U_l={num_neurons} into {num_experts} valid ExpertWidths")
    })?;

    let widths: Vec<ExpertWidth> = raw_widths
        .iter()
        .map(|&w| ExpertWidth::new(w).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;

    // 3. Reassign neurons by highest soft-logit margin among active experts (w_e > 0).
    let active_experts: Vec<usize> = (0..num_experts).filter(|&e| raw_widths[e] > 0).collect();
    let mut neuron_order: Vec<(usize, f32)> = (0..num_neurons)
        .map(|i| {
            let row = &logits[i * num_experts..(i + 1) * num_experts];
            let mut top1 = f32::NEG_INFINITY;
            let mut top2 = f32::NEG_INFINITY;
            for &e in &active_experts {
                let v = row[e];
                if v > top1 {
                    top2 = top1;
                    top1 = v;
                } else if v > top2 {
                    top2 = v;
                }
            }
            let margin = if active_experts.len() > 1 { top1 - top2 } else { top1 };
            (i, margin)
        })
        .collect();
    neuron_order.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut remaining = raw_widths;
    let mut assignments = vec![0usize; num_neurons];
    for (i, _) in neuron_order {
        let row = &logits[i * num_experts..(i + 1) * num_experts];
        let best_e = active_experts
            .iter()
            .copied()
            .filter(|&e| remaining[e] > 0)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("sum of widths equals num_neurons");
        assignments[i] = best_e;
        remaining[best_e] -= 1;
    }

    Ok((widths, assignments))
}

/// Snap a multi-layer soft assignment matrix `[sum_l U_l, num_experts]` into a
/// validated [`RaggedPartition`].
///
/// # Errors
/// Propagates any error from [`snap_layer_widths`].
pub fn snap_partition(
    logits: &[f32],
    layer_units: &[usize],
    num_experts: usize,
) -> Result<RaggedPartition, String> {
    let total: usize = layer_units.iter().sum();
    if logits.len() != total * num_experts {
        return Err(format!(
            "logits length {} != total_neurons ({total}) * num_experts ({num_experts})",
            logits.len()
        ));
    }
    let mut widths = Vec::with_capacity(layer_units.len());
    let mut assignments = Vec::with_capacity(layer_units.len());
    let mut offset = 0usize;
    for &u_l in layer_units {
        let slice = &logits[offset * num_experts..(offset + u_l) * num_experts];
        let (wl, al) = snap_layer_widths(slice, u_l, num_experts)?;
        widths.push(wl);
        assignments.push(al);
        offset += u_l;
    }
    Ok(RaggedPartition { widths, assignments, num_experts })
}

/// A coarse native MoE expert (e.g. from OLMoE, Qwen3-MoE, Qwen4-35B) whose internal
/// neurons will be hierarchically re-split into fine-grained experts.
#[derive(Debug, Clone)]
pub struct CoarseMoEExpert {
    pub coarse_id: usize,
    pub neurons: Vec<NeuronFeatures>,
    /// Optional local pathways within this coarse expert (pathway, curve-fit fidelity).
    pub pathways: Vec<(NeuralPathway, f32)>,
}

/// Configuration for 5M-neuron hierarchical scaling and coarse native MoE re-splitting.
#[derive(Debug, Clone, Copy)]
pub struct ResplitConfig {
    /// Affinity graph configuration used inside each coarse expert.
    pub intra_affinity: AffinityConfig,
    /// Community discovery configuration used inside each coarse expert.
    pub intra_cluster: ClusterDiscoveryConfig,
    /// Minimum prototype cosine similarity $\langle \bar{x}_u, \bar{x}_v \rangle$
    /// to link/merge fine sub-experts across co-active coarse experts.
    pub merge_similarity_threshold: f32,
    /// Modularity resolution for the cross-coarse-expert merge pass.
    pub merge_resolution: f64,
}

impl Default for ResplitConfig {
    fn default() -> Self {
        Self {
            intra_affinity: AffinityConfig::default(),
            intra_cluster: ClusterDiscoveryConfig::default(),
            merge_similarity_threshold: 0.75,
            merge_resolution: 1.0,
        }
    }
}

/// Result of hierarchical coarse native MoE re-splitting.
#[derive(Debug, Clone)]
pub struct ResplitResult {
    /// Final number of unified fine-grained experts across the model.
    pub num_fine_experts: usize,
    /// Total fine sub-experts discovered inside coarse experts before cross-expert merging.
    pub sub_experts_before_merge: usize,
    /// For each input `CoarseMoEExpert` (in input order), the global fine-grained expert ID
    /// assigned to each of its local neurons.
    pub coarse_neuron_assignments: Vec<Vec<usize>>,
    /// Importance-weighted unit direction prototype per global fine-grained expert.
    pub fine_prototypes: Vec<Vec<f32>>,
}

/// Hierarchically re-split coarse native MoE experts (scaling to ~5M neurons for OLMoE,
/// Qwen3-MoE, Qwen4-35B):
/// 1. Cluster within each coarse expert independently in parallel (`rayon`),
/// 2. Build a super-graph over fine sub-expert prototypes across co-active coarse experts
///    and merge/align strongly similar sub-experts via `petgraph` modularity clustering.
///
/// `coactive_pairs` lists `(coarse_idx_a, coarse_idx_b, coactivity_weight)` between co-active
/// coarse experts (indices into `coarse_experts`); if empty, all pairs of coarse experts are eligible.
#[must_use]
pub fn resplit_coarse_experts(
    coarse_experts: &[CoarseMoEExpert],
    coactive_pairs: &[(usize, usize, f32)],
    cfg: ResplitConfig,
) -> ResplitResult {
    let num_coarse = coarse_experts.len();
    if num_coarse == 0 {
        return ResplitResult {
            num_fine_experts: 0,
            sub_experts_before_merge: 0,
            coarse_neuron_assignments: Vec::new(),
            fine_prototypes: Vec::new(),
        };
    }

    // Stage A: Cluster within each coarse native expert in parallel.
    struct SubExpertProto {
        coarse_idx: usize,
        mean_dir: Vec<f32>,
        tangent: Option<Vec<f32>>,
        importance: f32,
    }

    let intra_results: Vec<(Vec<usize>, Vec<SubExpertProto>)> = coarse_experts
        .par_iter()
        .enumerate()
        .map(|(c_idx, ce)| {
            if ce.neurons.is_empty() {
                return (Vec::new(), Vec::new());
            }
            let aff = AffinityGraph::build(&ce.neurons, None, &ce.pathways, cfg.intra_affinity);
            let disc = discover_natural_clusters(&aff, cfg.intra_cluster);
            let d = ce.neurons[0].mean_dir.len();
            let t_dim = ce.neurons.iter().find_map(|nf| nf.tangent.as_ref().map(Vec::len));
            let mut protos: Vec<SubExpertProto> = (0..disc.num_experts)
                .map(|_| SubExpertProto {
                    coarse_idx: c_idx,
                    mean_dir: vec![0.0; d],
                    tangent: t_dim.map(|td| vec![0.0; td]),
                    importance: 0.0,
                })
                .collect();
            for (i, nf) in ce.neurons.iter().enumerate() {
                let s_id = disc.node_labels[i];
                let p = &mut protos[s_id];
                let w = nf.importance.max(1e-6);
                p.importance += w;
                for k in 0..d.min(nf.mean_dir.len()) {
                    p.mean_dir[k] += w * nf.mean_dir[k];
                }
                if let (Some(pt), Some(nt)) = (p.tangent.as_mut(), nf.tangent.as_deref()) {
                    for k in 0..pt.len().min(nt.len()) {
                        pt[k] += w * nt[k];
                    }
                }
            }
            for p in &mut protos {
                let norm = p.mean_dir.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
                if norm > 1e-12 {
                    p.mean_dir.iter_mut().for_each(|v| *v /= norm);
                }
            }
            (disc.node_labels, protos)
        })
        .collect();

    // Flatten sub-experts and track per-coarse offsets.
    let mut sub_offsets = Vec::with_capacity(num_coarse + 1);
    sub_offsets.push(0usize);
    let mut all_subs: Vec<SubExpertProto> = Vec::new();
    let mut local_labels: Vec<Vec<usize>> = Vec::with_capacity(num_coarse);
    for (lbls, protos) in intra_results {
        local_labels.push(lbls);
        all_subs.extend(protos);
        sub_offsets.push(all_subs.len());
    }
    let total_subs = all_subs.len();
    if total_subs == 0 {
        return ResplitResult {
            num_fine_experts: 0,
            sub_experts_before_merge: 0,
            coarse_neuron_assignments: local_labels,
            fine_prototypes: Vec::new(),
        };
    }

    // Build co-activity lookup map (coarse_a, coarse_b) -> weight.
    let mut coact_map: HashMap<(usize, usize), f32> = HashMap::new();
    for &(a, b, w) in coactive_pairs {
        if a < num_coarse && b < num_coarse && a != b && w > 0.0 {
            let key = if a < b { (a, b) } else { (b, a) };
            *coact_map.entry(key).or_insert(0.0) += w;
        }
    }

    // Stage B: Super-graph over sub-experts across co-active coarse experts.
    let mut super_graph = UnGraph::<NeuronId, f32>::with_capacity(total_subs, total_subs * 4);
    let mut super_index = HashMap::with_capacity(total_subs);
    let mut super_nodes = Vec::with_capacity(total_subs);
    for s in 0..total_subs {
        let id = NeuronId { layer: all_subs[s].coarse_idx, neuron: s };
        let ni = super_graph.add_node(id);
        super_index.insert(id, ni);
        super_nodes.push(id);
    }

    let pairs_to_check: Vec<(usize, usize, f32)> = if coact_map.is_empty() {
        let mut v = Vec::new();
        for a in 0..num_coarse {
            for b in (a + 1)..num_coarse {
                v.push((a, b, 1.0));
            }
        }
        v
    } else {
        coact_map.into_iter().map(|((a, b), w)| (a, b, w)).collect()
    };

    for (ca, cb, co_w) in pairs_to_check {
        for sa in sub_offsets[ca]..sub_offsets[ca + 1] {
            for sb in sub_offsets[cb]..sub_offsets[cb + 1] {
                let sim = cosine_f32(&all_subs[sa].mean_dir, &all_subs[sb].mean_dir);
                if sim >= cfg.merge_similarity_threshold {
                    let t_bonus = match (all_subs[sa].tangent.as_deref(), all_subs[sb].tangent.as_deref()) {
                        (Some(ta), Some(tb)) => 0.25 * cosine_f32(ta, tb).max(0.0),
                        _ => 0.0,
                    };
                    super_graph.add_edge(NodeIndex::new(sa), NodeIndex::new(sb), co_w * (sim + t_bonus));
                }
            }
        }
    }

    let super_aff = AffinityGraph { graph: super_graph, index: super_index, nodes: super_nodes };
    let merged = discover_natural_clusters(
        &super_aff,
        ClusterDiscoveryConfig {
            resolution: cfg.merge_resolution,
            min_cluster_neurons: 1,
            max_experts: None,
            max_iters: 64,
        },
    );

    let num_fine = merged.num_experts;
    let coarse_neuron_assignments: Vec<Vec<usize>> = local_labels
        .into_iter()
        .enumerate()
        .map(|(c_idx, lbls)| {
            let off = sub_offsets[c_idx];
            lbls.into_iter().map(|local_s| merged.node_labels[off + local_s]).collect()
        })
        .collect();

    // Compute final unit prototypes per global fine-grained expert.
    let d = all_subs[0].mean_dir.len();
    let mut fine_prototypes = vec![vec![0.0f32; d]; num_fine];
    for (s, proto) in all_subs.iter().enumerate() {
        let g = merged.node_labels[s];
        let w = proto.importance.max(1e-6);
        for k in 0..d {
            fine_prototypes[g][k] += w * proto.mean_dir[k];
        }
    }
    for fp in &mut fine_prototypes {
        let norm = fp.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
        if norm > 1e-12 {
            fp.iter_mut().for_each(|v| *v /= norm);
        }
    }

    ResplitResult {
        num_fine_experts: num_fine,
        sub_experts_before_merge: total_subs,
        coarse_neuron_assignments,
        fine_prototypes,
    }
}

#[cfg(test)]
mod stage2b_tests {
    use super::*;

    #[test]
    fn natural_cluster_discovery_finds_true_e_with_width_zero_layer_skips() {
        // Construct 3 distinct pathways in 4D:
        // - Expert A (along e0): layers 0, 1, 2 (4 neurons per layer)
        // - Expert B (along e1): layers 0, 2 ONLY — skips layer 1 (width 0 in layer 1!)
        // - Expert C (along e2): layers 0, 1, 2 (4 neurons per layer)
        let mut neurons = Vec::new();
        let mut pathways = Vec::new();

        // Group A: e0 across layers 0, 1, 2
        for l in 0..3 {
            for i in 0..4 {
                neurons.push(NeuronFeatures {
                    id: NeuronId { layer: l, neuron: i },
                    importance: 2.0,
                    mean_dir: vec![1.0, 0.0, 0.0, 0.0],
                    tangent: Some(vec![1.0, 0.0]),
                });
            }
        }
        for i in 0..4 {
            pathways.push((
                NeuralPathway {
                    knots: vec![
                        NeuronId { layer: 0, neuron: i },
                        NeuronId { layer: 1, neuron: i },
                        NeuronId { layer: 2, neuron: i },
                    ],
                },
                0.95,
            ));
        }

        // Group B: e1 across layers 0 and 2 ONLY (skipping layer 1!)
        for &l in &[0usize, 2usize] {
            for i in 4..8 {
                neurons.push(NeuronFeatures {
                    id: NeuronId { layer: l, neuron: i },
                    importance: 2.5,
                    mean_dir: vec![0.0, 1.0, 0.0, 0.0],
                    tangent: Some(vec![0.0, 1.0]),
                });
            }
        }
        for i in 4..8 {
            pathways.push((
                NeuralPathway {
                    knots: vec![
                        NeuronId { layer: 0, neuron: i },
                        NeuronId { layer: 2, neuron: i },
                    ],
                },
                0.92,
            ));
        }

        // Group C: e2 across layers 0, 1, 2
        for l in 0..3 {
            let base = if l == 1 { 4 } else { 8 };
            for k in 0..4 {
                neurons.push(NeuronFeatures {
                    id: NeuronId { layer: l, neuron: base + k },
                    importance: 1.8,
                    mean_dir: vec![0.0, 0.0, 1.0, 0.0],
                    tangent: Some(vec![-1.0, 0.0]),
                });
            }
        }
        for k in 0..4 {
            pathways.push((
                NeuralPathway {
                    knots: vec![
                        NeuronId { layer: 0, neuron: 8 + k },
                        NeuronId { layer: 1, neuron: 4 + k },
                        NeuronId { layer: 2, neuron: 8 + k },
                    ],
                },
                0.90,
            ));
        }

        let aff = AffinityGraph::build(&neurons, None, &pathways, AffinityConfig::default());
        assert_eq!(aff.node_count(), 32);
        assert!(aff.edge_count() > 0);

        let res = discover_natural_clusters(&aff, ClusterDiscoveryConfig::default());
        assert_eq!(res.num_experts, 3, "expected 3 natural experts, got {}", res.num_experts);
        assert!(res.modularity > 0.5, "expected high modularity, got {}", res.modularity);

        // Verify layer 1 has width 0 for Group B's expert!
        let group_b_expert = res.labels[&NeuronId { layer: 0, neuron: 4 }];
        assert_eq!(res.labels[&NeuronId { layer: 2, neuron: 4 }], group_b_expert);
        assert_eq!(res.layer_counts[&1][group_b_expert], 0, "Group B should skip layer 1 with width 0");
        assert_eq!(res.layer_counts[&0][group_b_expert], 4);
        assert_eq!(res.layer_counts[&2][group_b_expert], 4);
    }

    #[test]
    fn router_coupled_refinement_reduces_held_out_outside_importance() {
        let dev = Device::flex();
        // 2 experts (E=2), 1 block, 2 layers, 4 neurons per layer, d=2, top_k=1.
        // True specialization:
        // - Neurons 0, 1 in each layer fire strongly on tokens with x_hat = [1, 0]
        // - Neurons 2, 3 in each layer fire strongly on tokens with x_hat = [0, 1]
        let t_fit = 8usize;
        let t_held = 8usize;
        let make_x = |t: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(t * 2);
            for s in 0..t {
                if s < t / 2 {
                    v.extend_from_slice(&[1.0, 0.0]);
                } else {
                    v.extend_from_slice(&[0.0, 1.0]);
                }
            }
            v
        };
        let make_imp = |t: usize| -> Vec<f32> {
            let mut v = vec![0.01f32; t * 4];
            for s in 0..t {
                if s < t / 2 {
                    v[s * 4] = 5.0;
                    v[s * 4 + 1] = 5.0;
                } else {
                    v[s * 4 + 2] = 5.0;
                    v[s * 4 + 3] = 5.0;
                }
            }
            v
        };

        let mean_dirs = vec![
            1.0, 0.0, // n0
            1.0, 0.0, // n1
            0.0, 1.0, // n2
            0.0, 1.0, // n3
        ];
        let layers = vec![
            RefinementLayerData {
                layer: 0,
                units: 4,
                block: 0,
                importance: vec![1.0, 1.0, 1.0, 1.0],
                mean_dirs: mean_dirs.clone(),
                fit_importance: make_imp(t_fit),
                held_importance: make_imp(t_held),
            },
            RefinementLayerData {
                layer: 1,
                units: 4,
                block: 0,
                importance: vec![1.0, 1.0, 1.0, 1.0],
                mean_dirs,
                fit_importance: make_imp(t_fit),
                held_importance: make_imp(t_held),
            },
        ];
        let blocks = vec![RefinementBlockStates {
            hidden_dim: 2,
            fit_tokens: t_fit,
            held_tokens: t_held,
            fit_x_hat: make_x(t_fit),
            held_x_hat: make_x(t_held),
        }];

        // Intentionally scramble initial labels: swap neuron 1 and neuron 2 in layer 1
        // and neuron 1 in layer 0 so initial held-out outside-importance is high (~37%).
        let bad_init = vec![0, 1, 1, 1, 0, 1, 0, 1];
        let path_edges = vec![(0, 4, 1.0), (1, 5, 1.0), (2, 6, 1.0), (3, 7, 1.0)];

        let res = refine_grouping(
            &layers,
            &blocks,
            &bad_init,
            2,
            &path_edges,
            RouterCoupledConfig {
                top_k: 1,
                lambda_cone: 0.5,
                lambda_path: 0.2,
                learning_rate: 0.2,
                max_steps: 100,
                init_logit: 1.0,
                ste_sharpness: 8.0,
                eval_every: 1,
                patience: 30,
                min_delta: 1e-5,
            },
            &dev,
        );

        assert!(
            res.best_held_outside < res.initial_held_outside - 0.15,
            "expected router-coupled refinement to decrease held-out outside-importance: before={}, after={}",
            res.initial_held_outside,
            res.best_held_outside
        );
        assert!(res.best_held_outside < 0.05, "expected near-zero held-out outside-importance, got {}", res.best_held_outside);
    }

    #[test]
    fn exact_expert_width_snapping_preserves_sum_across_diverse_ul() {
        let u_cases = [16usize, 48, 96, 100, 128, 256, 384, 512];
        let e_cases = [2usize, 3, 5, 7, 12, 16];

        for &u_l in &u_cases {
            for &e in &e_cases {
                // Deterministic pseudo-random logits with non-uniform expert preferences
                // (including one expert that gets 0 initial votes when e >= 5).
                let mut logits = vec![0.0f32; u_l * e];
                for i in 0..u_l {
                    let active_e = if e >= 5 { e - 1 } else { e };
                    let pref = (i * 7 + (i * i) % 13) % active_e;
                    for j in 0..e {
                        logits[i * e + j] = if j == pref {
                            2.0 + (i % 5) as f32 * 0.1
                        } else {
                            ((i + j) % 7) as f32 * 0.05
                        };
                    }
                }

                let (widths, assign) = snap_layer_widths(&logits, u_l, e)
                    .unwrap_or_else(|err| panic!("snap failed for U_l={u_l}, E={e}: {err}"));

                assert_eq!(widths.len(), e);
                assert_eq!(assign.len(), u_l);

                // Every width must be a valid ExpertWidth (0, or 2^a / 2^a + 2^b >= 2).
                let sum: usize = widths.iter().map(|w| w.get()).sum();
                assert_eq!(sum, u_l, "sum of widths must equal U_l={u_l} for E={e}, got {widths:?}");
                for &w in &widths {
                    assert!(ExpertWidth::is_valid(w.get()), "invalid ExpertWidth {w:?}");
                }

                // Exact neuron counts must match snapped widths.
                let mut counts = vec![0usize; e];
                for &ex in &assign {
                    counts[ex] += 1;
                }
                for j in 0..e {
                    assert_eq!(counts[j], widths[j].get(), "assignment count mismatch for U_l={u_l}, E={e}, expert {j}");
                }
            }
        }
    }

    #[test]
    fn coarse_native_moe_resplitting_clusters_intra_and_merges_across_coactive_experts() {
        // Simulate 2 co-active coarse native MoE experts, each containing 2 internal specialist clusters:
        // - Coarse 0 has internal sub-experts along e0 (4 neurons) and e1 (4 neurons).
        // - Coarse 1 has internal sub-experts along e0 (4 neurons, aligned with Coarse 0's e0!) and e2 (4 neurons).
        // Stage A discovers 2 + 2 = 4 sub-experts; Stage B merges the two e0 sub-experts -> 3 global fine experts!
        let make_coarse = |coarse_id: usize, dir_a: Vec<f32>, dir_b: Vec<f32>| -> CoarseMoEExpert {
            let mut neurons = Vec::new();
            for i in 0..4 {
                neurons.push(NeuronFeatures {
                    id: NeuronId { layer: 0, neuron: i },
                    importance: 2.0,
                    mean_dir: dir_a.clone(),
                    tangent: None,
                });
            }
            for i in 4..8 {
                neurons.push(NeuronFeatures {
                    id: NeuronId { layer: 0, neuron: i },
                    importance: 2.0,
                    mean_dir: dir_b.clone(),
                    tangent: None,
                });
            }
            CoarseMoEExpert { coarse_id, neurons, pathways: Vec::new() }
        };

        let c0 = make_coarse(0, vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]);
        let c1 = make_coarse(1, vec![0.99, 0.14, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0]);

        let res = resplit_coarse_experts(&[c0, c1], &[(0, 1, 1.0)], ResplitConfig::default());
        assert_eq!(res.sub_experts_before_merge, 4);
        assert_eq!(res.num_fine_experts, 3, "expected 4 sub-experts to merge into 3 fine experts");

        // Neurons 0..4 of coarse 0 and neurons 0..4 of coarse 1 should share the same global fine expert!
        let e0_id = res.coarse_neuron_assignments[0][0];
        for i in 0..4 {
            assert_eq!(res.coarse_neuron_assignments[0][i], e0_id);
            assert_eq!(res.coarse_neuron_assignments[1][i], e0_id);
        }
        // Neurons 4..8 of coarse 0 (e1) and coarse 1 (e2) must be distinct from e0 and from each other.
        let e1_id = res.coarse_neuron_assignments[0][4];
        let e2_id = res.coarse_neuron_assignments[1][4];
        assert_ne!(e1_id, e0_id);
        assert_ne!(e2_id, e0_id);
        assert_ne!(e1_id, e2_id);
    }
}
