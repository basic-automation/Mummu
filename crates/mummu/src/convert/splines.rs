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

// ============================================================================
// Mummu v2 — AESB Stage 2A: Norm-Aware Pathway DAG & Pluggable N-D Curve Engine
// ============================================================================

use curvo::prelude::KnotVector;
use faer::linalg::solvers::Solve as _;
use faer::{Mat, Side};
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use std::collections::{HashMap, HashSet};

/// Node identity inside the cross-layer pathway DAG: `(layer, neuron)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NeuronId {
    pub layer: usize,
    pub neuron: usize,
}

/// Directed weighted edge `(l1, i) -> (l2, j)` in the norm-aware pathway DAG.
#[derive(Debug, Clone, Copy)]
pub struct PathwayEdge {
    /// Norm-aware directional alignment $c(l_1, i \to l_2, j) \in [0, 1]$.
    pub alignment: f32,
    /// Importance-weighted edge score $c \cdot \sqrt{S_{l_1,i} \cdot S_{l_2,j}}$.
    pub weight: f32,
    /// Layer hop span $l_2 - l_1 \ge 1$ (`> 1` is a residual skip hop).
    pub hop: usize,
}

/// How cross-layer edges are scored when building the pathway DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkMode {
    /// Norm-aware weight directional alignment:
    /// $c(l_1,i \to l_2,j) = \max(|\langle \widehat{w^{\text{down}}_{l_1,i}\odot\gamma^{\text{norm}}_{l_2}}, \hat{w}^{\text{gate}}_{l_2,j}\rangle|, |\langle \widehat{w^{\text{down}}_{l_1,i}\odot\gamma^{\text{norm}}_{l_2}}, \hat{w}^{\text{up}}_{l_2,j}\rangle|)$.
    NormAwareWeights,
    /// Empirical firing-correlation alignment across calibration tokens.
    FiringCorrelation,
}

/// Per-layer weight and importance view used to build the Stage 2A pathway DAG.
#[derive(Debug, Clone)]
pub struct LayerGeometry {
    pub layer: usize,
    /// Output write vectors $w^{\text{down}}_{l,i} \in \mathbb{R}^d$, flattened `[U_l, d]`.
    pub down: Vec<f32>,
    /// Gate read vectors $w^{\text{gate}}_{l,j} \in \mathbb{R}^d$, flattened `[U_l, d]` (empty if ungated).
    pub gate: Vec<f32>,
    /// Up read vectors $w^{\text{up}}_{l,j} \in \mathbb{R}^d$, flattened `[U_l, d]`.
    pub up: Vec<f32>,
    /// Pre-FFN norm gain vector $\gamma^{\text{norm}}_l \in \mathbb{R}^d$ (`None` => $\mathbf{1}$).
    pub norm_gain: Option<Vec<f32>>,
    /// Per-neuron accumulated importance $S_{l,i} \ge 0$, length `U_l`.
    pub importance: Vec<f32>,
    /// Optional mean active input directions $\bar{x}_{l,i} \in S^{d-1}$, flattened `[U_l, d]`.
    pub mean_dirs: Option<Vec<f32>>,
    /// Optional firing matrix `[U_l, T]` for `LinkMode::FiringCorrelation`.
    pub firings: Option<(Vec<f32>, usize)>,
    pub hidden_dim: usize,
}

impl LayerGeometry {
    #[must_use]
    pub fn units(&self) -> usize {
        self.importance.len()
    }
}

/// Configuration for Stage 2A pathway DAG construction.
#[derive(Debug, Clone, Copy)]
pub struct PathwayDagConfig {
    /// Maximum layer skip hop $H_{\max} \ge 1$ (`1` = adjacent only, `> 1` = residual skip hops).
    pub max_hop: usize,
    /// Minimum alignment score required to add a directed edge.
    pub min_alignment: f32,
    /// Maximum outgoing edges retained per source neuron.
    pub top_out_per_neuron: usize,
    /// Edge scoring mode.
    pub link_mode: LinkMode,
}

impl Default for PathwayDagConfig {
    fn default() -> Self {
        Self {
            max_hop: 3,
            min_alignment: 0.15,
            top_out_per_neuron: 4,
            link_mode: LinkMode::NormAwareWeights,
        }
    }
}

/// A traced neural pathway with non-uniform knot positions $t_k = l_k$.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NeuralPathway {
    pub knots: Vec<NeuronId>,
}

impl NeuralPathway {
    #[must_use]
    pub fn knot_positions(&self) -> Vec<f64> {
        self.knots.iter().map(|n| n.layer as f64).collect()
    }

    #[must_use]
    pub fn has_skip_hop(&self) -> bool {
        self.knots.windows(2).any(|w| w[1].layer > w[0].layer + 1)
    }
}

/// Directed weighted cross-layer pathway DAG backed by `petgraph`.
pub struct PathwayDag {
    pub graph: DiGraph<NeuronId, PathwayEdge>,
    pub index: HashMap<NeuronId, NodeIndex>,
}

fn dot_norm(a: &[f32], b: &[f32]) -> f32 {
    let mut ab = 0.0f64;
    let mut aa = 0.0f64;
    let mut bb = 0.0f64;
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

/// Compute norm-aware leaving-to-entering directional alignment $c(l_1, i \to l_2, j)$.
#[must_use]
pub fn norm_aware_alignment(
    down_src: &[f32],
    norm_gain_dst: Option<&[f32]>,
    gate_dst: Option<&[f32]>,
    up_dst: &[f32],
) -> f32 {
    let scaled: Vec<f32> = match norm_gain_dst {
        Some(g) => down_src.iter().zip(g.iter()).map(|(&w, &gn)| w * gn).collect(),
        None => down_src.to_vec(),
    };
    let up_cos = dot_norm(&scaled, up_dst).abs();
    let gate_cos = gate_dst.map_or(0.0, |g| dot_norm(&scaled, g).abs());
    up_cos.max(gate_cos)
}

impl PathwayDag {
    /// Build the norm-aware directed weighted pathway DAG across `layers`.
    #[must_use]
    pub fn build(layers: &[LayerGeometry], cfg: PathwayDagConfig) -> Self {
        let mut graph = DiGraph::new();
        let mut index = HashMap::new();
        for lg in layers {
            for u in 0..lg.units() {
                let id = NeuronId { layer: lg.layer, neuron: u };
                let idx = graph.add_node(id);
                index.insert(id, idx);
            }
        }
        let max_hop = cfg.max_hop.max(1);
        for (a_pos, src) in layers.iter().enumerate() {
            let d = src.hidden_dim;
            let u_src = src.units();
            for dst in layers.iter().skip(a_pos + 1) {
                if dst.layer <= src.layer || dst.layer - src.layer > max_hop {
                    continue;
                }
                let hop = dst.layer - src.layer;
                let u_dst = dst.units();
                let has_gate = !dst.gate.is_empty();
                let candidates: Vec<(usize, Vec<(usize, PathwayEdge)>)> = (0..u_src)
                    .into_par_iter()
                    .map(|i| {
                        let s_i = src.importance[i].max(0.0);
                        let effective_min_align = match cfg.link_mode {
                            LinkMode::NormAwareWeights => cfg.min_alignment.min(2.0 / (d as f32).sqrt()),
                            LinkMode::FiringCorrelation => cfg.min_alignment,
                        };
                        let mut edges = Vec::new();
                        for j in 0..u_dst {
                            let align = match cfg.link_mode {
                                LinkMode::NormAwareWeights => {
                                    let down_i = &src.down[i * d..(i + 1) * d];
                                    let up_j = &dst.up[j * d..(j + 1) * d];
                                    let gate_j = has_gate.then(|| &dst.gate[j * d..(j + 1) * d]);
                                    norm_aware_alignment(down_i, dst.norm_gain.as_deref(), gate_j, up_j)
                                }
                                LinkMode::FiringCorrelation => {
                                    match (&src.firings, &dst.firings) {
                                        (Some((fs, ts)), Some((fd, td))) if ts == td && *ts > 0 => {
                                            dot_norm(&fs[i * ts..(i + 1) * ts], &fd[j * td..(j + 1) * td]).abs()
                                        }
                                        _ => 0.0,
                                    }
                                }
                            };
                            if align >= effective_min_align {
                                let s_j = dst.importance[j].max(0.0);
                                let weight = align * (s_i * s_j).sqrt().max(1e-12);
                                edges.push((j, PathwayEdge { alignment: align, weight, hop }));
                            }
                        }
                        edges.sort_by(|a, b| b.1.weight.total_cmp(&a.1.weight));
                        edges.truncate(cfg.top_out_per_neuron);
                        (i, edges)
                    })
                    .collect();
                for (i, edges) in candidates {
                    let u_idx = index[&NeuronId { layer: src.layer, neuron: i }];
                    for (j, edge) in edges {
                        let v_idx = index[&NeuronId { layer: dst.layer, neuron: j }];
                        graph.add_edge(u_idx, v_idx, edge);
                    }
                }
            }
        }
        Self { graph, index }
    }

    /// Trace maximal-alignment chains forward and backward from every neuron, deduplicated.
    #[must_use]
    pub fn trace_pathways(&self) -> Vec<NeuralPathway> {
        let mut seen: HashSet<NeuralPathway> = HashSet::new();
        let mut out = Vec::new();
        for start in self.graph.node_indices() {
            let mut back = Vec::new();
            let mut cur = start;
            while let Some(best_in) = self
                .graph
                .edges_directed(cur, petgraph::Direction::Incoming)
                .max_by(|a, b| a.weight().weight.total_cmp(&b.weight().weight))
            {
                cur = best_in.source();
                back.push(self.graph[cur]);
            }
            back.reverse();
            back.push(self.graph[start]);
            let mut cur = start;
            while let Some(best_out) = self
                .graph
                .edges_directed(cur, petgraph::Direction::Outgoing)
                .max_by(|a, b| a.weight().weight.total_cmp(&b.weight().weight))
            {
                cur = best_out.target();
                back.push(self.graph[cur]);
            }
            if back.len() >= 2 {
                let p = NeuralPathway { knots: back };
                if seen.insert(p.clone()) {
                    out.push(p);
                }
            }
        }
        out.sort_by(|a, b| a.knots.cmp(&b.knots));
        out
    }
}

/// Adaptive $N$-D residual subspace $U_{P,:D} \in \mathbb{R}^{d \times D}$ computed via `faer` thin SVD.
#[derive(Debug, Clone)]
pub struct PathwaySubspace {
    pub hidden_dim: usize,
    pub rank: usize,
    /// Orthonormal basis columns $U_{P,:D}$, stored row-major `[hidden_dim, rank]`.
    pub basis: Vec<f64>,
    /// Singular values from thin SVD.
    pub singular_values: Vec<f64>,
    /// Fraction of pathway spectral energy captured by `rank`.
    pub captured_energy: f64,
}

impl PathwaySubspace {
    /// Fit adaptive subspace rank $D$ capturing $\ge (1 - \tau)$ of pathway energy via `faer` thin SVD.
    ///
    /// Columns of `write_vectors` are $S_{l_k, i_k} w^{\text{down}}_{l_k, i_k} \in \mathbb{R}^d$
    /// (optionally augmented with $\bar{x}_{l_k, i_k}$).
    #[must_use]
    pub fn fit(write_vectors: &[Vec<f32>], energy_tol_tau: f64, max_rank: usize) -> Self {
        let m = write_vectors.len();
        let d = write_vectors.first().map_or(0, Vec::len);
        if m == 0 || d == 0 {
            return Self { hidden_dim: d, rank: 0, basis: Vec::new(), singular_values: Vec::new(), captured_energy: 1.0 };
        }
        let mat = Mat::<f64>::from_fn(d, m, |r, c| f64::from(write_vectors[c][r]));
        let svd = mat.thin_svd().expect("faer thin_svd");
        let s_col = svd.S().column_vector();
        let k_all = s_col.nrows();
        let singular_values: Vec<f64> = (0..k_all).map(|i| s_col[i]).collect();
        let total_e: f64 = singular_values.iter().map(|s| s * s).sum();
        let target = (1.0 - energy_tol_tau.clamp(0.0, 0.999)) * total_e;
        let mut acc = 0.0f64;
        let mut rank = 1usize.min(k_all);
        for (idx, &sv) in singular_values.iter().enumerate() {
            acc += sv * sv;
            rank = idx + 1;
            if total_e <= 1e-18 || acc >= target {
                break;
            }
        }
        rank = rank.min(max_rank.max(1)).min(k_all);
        let captured_energy = if total_e > 1e-18 {
            singular_values[..rank].iter().map(|s| s * s).sum::<f64>() / total_e
        } else {
            1.0
        };
        let u = svd.U();
        let mut basis = vec![0.0f64; d * rank];
        for r in 0..d {
            for c in 0..rank {
                basis[r * rank + c] = u[(r, c)];
            }
        }
        Self { hidden_dim: d, rank, basis, singular_values, captured_energy }
    }

    /// Project a residual write vector $f_{l_k, i_k, s} w^{\text{down}}_{l_k, i_k} \in \mathbb{R}^d$
    /// to a $D$-dimensional control point $\mathbf{p}_k(s) = U_{P,:D}^\top (f w^{\text{down}}) \in \mathbb{R}^D$.
    #[must_use]
    pub fn project(&self, firing: f32, down_vec: &[f32]) -> Vec<f64> {
        let f = f64::from(firing);
        let mut out = vec![0.0f64; self.rank];
        for r in 0..self.hidden_dim {
            let v = f * f64::from(down_vec[r]);
            let row = &self.basis[r * self.rank..(r + 1) * self.rank];
            for c in 0..self.rank {
                out[c] += row[c] * v;
            }
        }
        out
    }
}

/// Linear / ridge map $\Theta \in \mathbb{R}^{D \times F}$ mapping local features $\phi_k(s)$
/// to entering/leaving $N$-D tangents $\mathbf{m}_k^{\text{in}}(s), \mathbf{m}_k^{\text{out}}(s)$.
#[derive(Debug, Clone)]
pub struct TangentModel {
    pub dim: usize,
    pub feat_dim: usize,
    /// Row-major `[dim, feat_dim]`.
    pub theta_in: Vec<f64>,
    /// Row-major `[dim, feat_dim]`.
    pub theta_out: Vec<f64>,
}

fn ridge_solve(x_rows: &[Vec<f64>], y_rows: &[Vec<f64>], lambda: f64) -> Vec<f64> {
    let n = x_rows.len();
    let f = x_rows.first().map_or(0, Vec::len);
    let d = y_rows.first().map_or(0, Vec::len);
    if n == 0 || f == 0 || d == 0 {
        return vec![0.0; d * f];
    }
    let mut xtx = Mat::<f64>::zeros(f, f);
    let mut xty = Mat::<f64>::zeros(f, d);
    for s in 0..n {
        for i in 0..f {
            let xi = x_rows[s][i];
            for j in 0..f {
                xtx[(i, j)] += xi * x_rows[s][j];
            }
            for c in 0..d {
                xty[(i, c)] += xi * y_rows[s][c];
            }
        }
    }
    for i in 0..f {
        xtx[(i, i)] += lambda.max(1e-8);
    }
    let chol = xtx.llt(Side::Lower).expect("ridge SPD Cholesky");
    let sol = chol.solve(&xty);
    // Return `[d, f]` row-major.
    let mut out = vec![0.0f64; d * f];
    for c in 0..d {
        for i in 0..f {
            out[c * f + i] = sol[(i, c)];
        }
    }
    out
}

impl TangentModel {
    /// Fit separate entering and leaving tangent ridge maps from feature/target pairs.
    #[must_use]
    pub fn fit(features: &[Vec<f64>], targets_in: &[Vec<f64>], targets_out: &[Vec<f64>], lambda: f64) -> Self {
        let feat_dim = features.first().map_or(0, Vec::len);
        let dim = targets_in.first().map_or(0, Vec::len);
        let theta_in = ridge_solve(features, targets_in, lambda);
        let theta_out = ridge_solve(features, targets_out, lambda);
        Self { dim, feat_dim, theta_in, theta_out }
    }

    #[must_use]
    pub fn eval_in(&self, phi: &[f64]) -> Vec<f64> {
        (0..self.dim)
            .map(|c| (0..self.feat_dim).map(|j| self.theta_in[c * self.feat_dim + j] * phi[j]).sum())
            .collect()
    }

    #[must_use]
    pub fn eval_out(&self, phi: &[f64]) -> Vec<f64> {
        (0..self.dim)
            .map(|c| (0..self.feat_dim).map(|j| self.theta_out[c * self.feat_dim + j] * phi[j]).sum())
            .collect()
    }
}

/// Pluggable curve family evaluated along a pathway's non-uniform knots $t_0 < t_1 < \dots < t_{m-1}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveFamily {
    /// Cubic Hermite / Catmull-Rom with explicit entering and leaving $N$-D tangents.
    CubicHermite,
    /// Quadratic B-spline / Bézier curve.
    QuadraticBSpline,
    /// Piecewise polynomial of degree `1..=8` powered by `splimes`.
    PiecewisePoly { degree: usize },
    /// Importance-weighted rational NURBS powered by `curvo::prelude::KnotVector`.
    Nurbs { degree: usize },
    /// Global least-squares / ridge polynomial basis powered by `faer`.
    RidgeBestFit { degree: usize },
}

/// A fitted $N$-D curve over non-uniform knot positions $t_k$.
#[derive(Debug, Clone)]
pub struct FittedCurve {
    pub family: CurveFamily,
    pub knots: Vec<f64>,
    pub points: Vec<Vec<f64>>,
    pub tangents_in: Vec<Vec<f64>>,
    pub tangents_out: Vec<Vec<f64>>,
    pub weights: Vec<f64>,
    /// Precomputed ridge polynomial coefficients `[dim, degree + 1]` for `RidgeBestFit`.
    ridge_coeffs: Option<(Vec<f64>, usize)>,
}

/// Compute finite-difference Catmull-Rom tangents on non-uniform knots when explicit tangents are omitted.
#[must_use]
pub fn default_catmull_rom_tangents(knots: &[f64], points: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let m = knots.len();
    let dim = points.first().map_or(0, Vec::len);
    let mut tin = vec![vec![0.0; dim]; m];
    let mut tout = vec![vec![0.0; dim]; m];
    if m < 2 {
        return (tin, tout);
    }
    for k in 0..m {
        for d in 0..dim {
            let slope = if k == 0 {
                (points[1][d] - points[0][d]) / (knots[1] - knots[0]).max(1e-9)
            } else if k + 1 == m {
                (points[m - 1][d] - points[m - 2][d]) / (knots[m - 1] - knots[m - 2]).max(1e-9)
            } else {
                (points[k + 1][d] - points[k - 1][d]) / (knots[k + 1] - knots[k - 1]).max(1e-9)
            };
            tin[k][d] = slope;
            tout[k][d] = slope;
        }
    }
    (tin, tout)
}

impl FittedCurve {
    /// Fit a curve of `family` to non-uniform knots `knots` and $D$-D control points `points`.
    /// Optional `tangents_in` / `tangents_out` override Catmull-Rom defaults; `weights` holds
    /// per-control-point importance weights $I_{l_k,i_k,s}$ for `CurveFamily::Nurbs`.
    #[must_use]
    pub fn fit(
        family: CurveFamily,
        knots: Vec<f64>,
        points: Vec<Vec<f64>>,
        tangents: Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>,
        weights: Option<Vec<f64>>,
    ) -> Self {
        let m = knots.len();
        let (tangents_in, tangents_out) = tangents.unwrap_or_else(|| default_catmull_rom_tangents(&knots, &points));
        let weights = weights.unwrap_or_else(|| vec![1.0; m]);
        let ridge_coeffs = if let CurveFamily::RidgeBestFit { degree } = family {
            let deg = degree.min(m.saturating_sub(1)).max(1);
            let t0 = knots.first().copied().unwrap_or(0.0);
            let span = (knots.last().copied().unwrap_or(1.0) - t0).max(1e-9);
            let x_rows: Vec<Vec<f64>> = knots
                .iter()
                .map(|&t| {
                    let u = (t - t0) / span;
                    (0..=deg).map(|p| u.powi(p as i32)).collect()
                })
                .collect();
            Some((ridge_solve(&x_rows, &points, 1e-6), deg))
        } else {
            None
        };
        Self { family, knots, points, tangents_in, tangents_out, weights, ridge_coeffs }
    }

    /// Evaluate the fitted $N$-D curve at arbitrary continuous parameter $t$.
    #[must_use]
    pub fn eval(&self, t: f64) -> Vec<f64> {
        let m = self.knots.len();
        let dim = self.points.first().map_or(0, Vec::len);
        if m == 0 || dim == 0 {
            return Vec::new();
        }
        if m == 1 {
            return self.points[0].clone();
        }
        let t_clamped = t.clamp(self.knots[0], self.knots[m - 1]);
        match self.family {
            CurveFamily::CubicHermite => {
                let seg = self.knots.partition_point(|&tk| tk <= t_clamped).saturating_sub(1).min(m - 2);
                let dt = (self.knots[seg + 1] - self.knots[seg]).max(1e-9);
                let tau = ((t_clamped - self.knots[seg]) / dt).clamp(0.0, 1.0);
                let t2 = tau * tau;
                let t3 = t2 * tau;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + tau;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                (0..dim)
                    .map(|d| {
                        h00 * self.points[seg][d]
                            + h10 * dt * self.tangents_out[seg][d]
                            + h01 * self.points[seg + 1][d]
                            + h11 * dt * self.tangents_in[seg + 1][d]
                    })
                    .collect()
            }
            CurveFamily::QuadraticBSpline => {
                let deg = 2usize.min(m - 1);
                let kv = KnotVector::uniform(m - deg, deg);
                let u = ((t_clamped - self.knots[0]) / (self.knots[m - 1] - self.knots[0]).max(1e-9)).clamp(0.0, 1.0);
                let span = kv.find_knot_span_index(m - 1, deg, u);
                let basis = kv.basis_functions(span, u, deg);
                let mut out = vec![0.0; dim];
                for j in 0..=deg {
                    let idx = (span + j).saturating_sub(deg).min(m - 1);
                    for d in 0..dim {
                        out[d] += basis[j] * self.points[idx][d];
                    }
                }
                out
            }
            CurveFamily::PiecewisePoly { degree } => {
                // Use `splimes` on integer-scaled irregular ticks (1000 ticks/layer for sub-layer queries).
                const SCALE: f64 = 1000.0;
                let ticks: Vec<i64> = self.knots.iter().map(|&k| (k * SCALE).round() as i64).collect();
                let q = (t_clamped * SCALE).round() as i64;
                let spline = match degree.clamp(1, splimes::MAX_POLYNOMIAL_DEGREE) {
                    1 => splimes::Spline::Linear,
                    2 => splimes::Spline::Quadratic,
                    3 => splimes::Spline::Cubic,
                    deg => splimes::Spline::Polynomial(deg, None),
                };
                let interp = splimes::Interpolator::new(spline, splimes::Resolution::Seconds)
                    .backend(splimes::Backend::Cpu);
                (0..dim)
                    .map(|d| {
                        let vals: Vec<f64> = self.points.iter().map(|p| p[d]).collect();
                        interp
                            .run_epoch(&ticks, splimes::TickUnit::SECONDS, &vals, q, q)
                            .ok()
                            .and_then(|res| res.values().first().copied())
                            .unwrap_or(self.points[0][d])
                    })
                    .collect()
            }
            CurveFamily::Nurbs { degree } => {
                let deg = degree.clamp(1, m - 1);
                let kv = KnotVector::uniform(m - deg, deg);
                let u = ((t_clamped - self.knots[0]) / (self.knots[m - 1] - self.knots[0]).max(1e-9)).clamp(0.0, 1.0);
                let span = kv.find_knot_span_index(m - 1, deg, u);
                let basis = kv.basis_functions(span, u, deg);
                let mut num = vec![0.0; dim];
                let mut den = 0.0f64;
                for j in 0..=deg {
                    let idx = (span + j).saturating_sub(deg).min(m - 1);
                    let w = self.weights[idx].max(1e-6);
                    let bw = basis[j] * w;
                    den += bw;
                    for d in 0..dim {
                        num[d] += bw * self.points[idx][d];
                    }
                }
                if den > 1e-12 {
                    num.iter_mut().for_each(|v| *v /= den);
                }
                num
            }
            CurveFamily::RidgeBestFit { .. } => {
                let (coeffs, deg) = self.ridge_coeffs.as_ref().expect("ridge_coeffs");
                let t0 = self.knots[0];
                let span = (self.knots[m - 1] - t0).max(1e-9);
                let u = (t_clamped - t0) / span;
                let f = deg + 1;
                (0..dim)
                    .map(|d| (0..= *deg).map(|p| coeffs[d * f + p] * u.powi(p as i32)).sum())
                    .collect()
            }
        }
    }
}

/// Turning-angle histogram (in degrees, `[0, 180]`) across consecutive pathway segments.
#[must_use]
pub fn turning_angle_histogram(path_points: &[Vec<Vec<f64>>], bins: usize) -> Vec<usize> {
    let bins = bins.max(1);
    let mut hist = vec![0usize; bins];
    for pts in path_points {
        for w in pts.windows(3) {
            let mut v1 = vec![0.0f64; w[0].len()];
            let mut v2 = vec![0.0f64; w[0].len()];
            let (mut n1, mut n2, mut dot) = (0.0f64, 0.0f64, 0.0f64);
            for d in 0..w[0].len() {
                v1[d] = w[1][d] - w[0][d];
                v2[d] = w[2][d] - w[1][d];
                n1 += v1[d] * v1[d];
                n2 += v2[d] * v2[d];
                dot += v1[d] * v2[d];
            }
            let denom = (n1 * n2).sqrt();
            if denom > 1e-12 {
                let deg = (dot / denom).clamp(-1.0, 1.0).acos().to_degrees();
                let b = ((deg / 180.0) * bins as f64).floor() as usize;
                hist[b.min(bins - 1)] += 1;
            }
        }
    }
    hist
}

/// Effective output dimension $r$ of a layer's output matrix `[tokens, hidden_dim]`
/// capturing at least `energy_fraction` (default `0.995` = 99.5%) of spectral energy.
#[must_use]
pub fn effective_output_rank(outputs: &[f32], rows: usize, cols: usize, energy_fraction: f64) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    let mat = Mat::<f64>::from_fn(rows, cols, |r, c| f64::from(outputs[r * cols + c]));
    let svd = mat.thin_svd().expect("faer thin_svd");
    let s = svd.S().column_vector();
    let total: f64 = (0..s.nrows()).map(|i| s[i] * s[i]).sum();
    if total <= 1e-18 {
        return 0;
    }
    let target = energy_fraction.clamp(0.0, 1.0) * total;
    let mut acc = 0.0f64;
    for i in 0..s.nrows() {
        acc += s[i] * s[i];
        if acc >= target {
            return i + 1;
        }
    }
    s.nrows()
}

#[cfg(test)]
mod stage2a_tests {
    use super::*;

    #[test]
    fn pathway_dag_traces_skip_hops_with_norm_gain() {
        // Layer 0 neuron 0 writes along +e0; Layer 1 ignores e0 (reads e1);
        // Layer 2 reads e0 with norm_gain [2.0, 0.5] => residual skip hop 0 -> 2!
        let l0 = LayerGeometry {
            layer: 0,
            down: vec![1.0, 0.0, 0.0, 1.0],
            gate: vec![],
            up: vec![1.0, 0.0, 0.0, 1.0],
            norm_gain: None,
            importance: vec![2.0, 1.0],
            mean_dirs: None,
            firings: None,
            hidden_dim: 2,
        };
        let l1 = LayerGeometry {
            layer: 1,
            down: vec![0.0, 1.0],
            gate: vec![],
            up: vec![0.0, 1.0],
            norm_gain: Some(vec![1.0, 1.0]),
            importance: vec![1.5],
            mean_dirs: None,
            firings: None,
            hidden_dim: 2,
        };
        let l2 = LayerGeometry {
            layer: 2,
            down: vec![1.0, 0.0],
            gate: vec![1.0, 0.0],
            up: vec![0.0, 1.0],
            norm_gain: Some(vec![2.0, 0.5]),
            importance: vec![3.0],
            mean_dirs: None,
            firings: None,
            hidden_dim: 2,
        };
        let dag = PathwayDag::build(&[l0, l1, l2], PathwayDagConfig::default());
        let paths = dag.trace_pathways();
        assert!(paths.iter().any(|p| p.has_skip_hop()), "expected a 0 -> 2 residual skip hop: {paths:?}");
    }

    #[test]
    fn faer_thin_svd_selects_adaptive_subspace_rank_and_projects() {
        // Rank-2 signal embedded in 6D space.
        let vecs = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            vec![2.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let sub = PathwaySubspace::fit(&vecs, 1e-3, 6);
        assert_eq!(sub.rank, 2);
        assert!(sub.captured_energy > 0.999);
        let p = sub.project(1.5, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(p.len(), 2);
        let norm = (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!((norm - 1.5).abs() < 1e-5);
    }

    #[test]
    fn all_five_curve_families_evaluate_on_non_uniform_skip_hop_knots() {
        // Smooth quadratic ground truth in 2D: p(t) = [t^2, 2*t + 1] at non-uniform knots [0, 1, 3, 4, 7].
        let knots = vec![0.0, 1.0, 3.0, 4.0, 7.0];
        let points: Vec<Vec<f64>> = knots.iter().map(|&t| vec![t * t, 2.0 * t + 1.0]).collect();
        let weights = vec![1.0, 2.0, 1.5, 3.0, 1.0];
        let families = [
            CurveFamily::CubicHermite,
            CurveFamily::QuadraticBSpline,
            CurveFamily::PiecewisePoly { degree: 2 },
            CurveFamily::Nurbs { degree: 2 },
            CurveFamily::RidgeBestFit { degree: 2 },
        ];
        for fam in families {
            let curve = FittedCurve::fit(fam, knots.clone(), points.clone(), None, Some(weights.clone()));
            let mid = curve.eval(2.0);
            assert_eq!(mid.len(), 2);
            assert!(mid[0].is_finite() && mid[1].is_finite());
            // PiecewisePoly(2) and RidgeBestFit(2) reproduce a degree-2 polynomial exactly.
            if matches!(fam, CurveFamily::PiecewisePoly { degree: 2 } | CurveFamily::RidgeBestFit { degree: 2 }) {
                assert!((mid[0] - 4.0).abs() < 1e-3, "{fam:?}: got {:?}", mid);
                assert!((mid[1] - 5.0).abs() < 1e-3, "{fam:?}: got {:?}", mid);
            }
        }
    }

    #[test]
    fn tangent_model_turning_angles_and_effective_rank_work() {
        // Straight line has 0-degree turning angle.
        let straight = vec![vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![2.0, 2.0]]];
        let hist = turning_angle_histogram(&straight, 6);
        assert_eq!(hist[0], 1);

        // Rank-2 matrix in 4D has effective_output_rank == 2.
        let outputs = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            1.0, 1.0, 0.0, 0.0,
            2.0, -1.0, 0.0, 0.0,
        ];
        assert_eq!(effective_output_rank(&outputs, 4, 4, 0.995), 2);

        // TangentModel ridge fit recovers exact linear map.
        let feats = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let tin = vec![vec![2.0], vec![3.0], vec![5.0]];
        let tout = vec![vec![-1.0], vec![4.0], vec![3.0]];
        let tm = TangentModel::fit(&feats, &tin, &tout, 1e-8);
        assert!((tm.eval_in(&[2.0, 1.0])[0] - 7.0).abs() < 1e-4);
        assert!((tm.eval_out(&[2.0, 1.0])[0] - 2.0).abs() < 1e-4);
    }
}
