//! Compiler-style `op_graph` pattern-matching fusion (`petgraph`) with zero
//! semantic `kind` tags, plus the unified `SubMoE` kernel race table.
//!
//! Every `SubMoE` in a `.mummu` v2 graph describes its computation purely via
//! primitive [`mummu_format::Op`] sequences, [`mummu_format::StateSpec`], and
//! [`mummu_format::RouterSpec`]. This module lifts an `op_graph` into a
//! [`petgraph::graph::DiGraph`], structurally pattern-matches canonical fused
//! kernels, and keys kernel selection through a single thread-safe
//! [`UnifiedRaceTable`] indexed by `(FusedPattern, TileKey, Precision, DeviceClass)`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use mummu_format::{
    ActivationKind, ElementwiseKind, ExpertWidth, Op, Precision, RouterSpec, StateSpec, SubMoE,
};
use petgraph::algo::has_path_connecting;
use petgraph::graph::{DiGraph, NodeIndex};

/// Minimum output dimension for a standalone `Linear` to be classified
/// structurally as a discrete vocabulary projection (`Linear(vocab)`).
const VOCAB_MIN_OUT_DIM: usize = 4096;
/// Minimum expansion ratio (`out_dim / in_dim`) for smaller toy vocabularies.
const VOCAB_TOY_MIN_OUT_DIM: usize = 1024;
const VOCAB_TOY_MIN_RATIO: usize = 8;

/// A node inside the lifted `op_graph` DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpNode {
    /// Original position in the `SubMoE::op_graph` slice.
    pub index: usize,
    /// Primitive compute operation.
    pub op: Op,
}

/// Directed dataflow edge inside [`OpDiGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataEdge {
    /// Standard sequential tensor flow from one op to the next.
    Sequential,
    /// Input forks into parallel branches (e.g. gate and up projections).
    BranchFork,
    /// Parallel branch converges into an elementwise merge (e.g. `Mul`).
    GateMerge,
}

/// Directed acyclic dataflow graph built from a `SubMoE`'s `op_graph`.
pub type OpDiGraph = DiGraph<OpNode, DataEdge>;

/// Canonical fused kernel pattern derived purely from structural `op_graph`
/// topology (zero semantic `kind` tags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FusedPattern {
    /// Gated `Linear + Silu + Mul + Linear` feed-forward subgraph.
    SwiGlu,
    /// Gated `Linear + Gelu/GeluTanh + Mul + Linear` feed-forward subgraph.
    GeGlu,
    /// Ungated `Linear + Activation + Linear` feed-forward subgraph.
    UngatedFfn,
    /// Attention subgraph with optional QK-norm, RoPE, SWA, QSA, soft-cap, or borrowed KV.
    FusedAttn,
    /// `Conv1d + Recurrence` (DeltaNet / linear-recurrent sequence mixer).
    FusedDeltaNet,
    /// Final wide `Linear(vocab)` discrete output projection.
    FusedVocabExpert,
    /// Generalized $N$-D indexed gather (`Op::Lookup`).
    ZeroCopyLookup,
    /// Fallback for unrecognized or un-fusable `op_graph` topologies.
    GenericOpSequence,
}

/// Structural attributes extracted for [`FusedPattern::FusedAttn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AttnAttrs {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub causal: bool,
    pub qk_norm: bool,
    pub rope: bool,
    pub swa: bool,
    pub window: Option<usize>,
    pub qsa: bool,
    pub borrowed_kv: bool,
    pub soft_cap: bool,
}

/// Result of structurally analyzing an `op_graph` via [`petgraph`].
#[derive(Debug, Clone)]
pub struct FusionPlan {
    /// Canonical fused kernel family matched by topology.
    pub pattern: FusedPattern,
    /// Lifted `petgraph` dataflow DAG.
    pub graph: OpDiGraph,
    /// Extracted attention attributes when `pattern == FusedPattern::FusedAttn`.
    pub attn_attrs: Option<AttnAttrs>,
    /// Extracted lookup rank when `pattern == FusedPattern::ZeroCopyLookup`.
    pub lookup_ndim: Option<usize>,
    /// Extracted vocab output dimension when `pattern == FusedPattern::FusedVocabExpert`.
    pub vocab_dim: Option<usize>,
    /// Extracted `(in_dim, hidden_dim, out_dim)` when matching an FFN pattern.
    pub ffn_dims: Option<(usize, usize, usize)>,
}

/// Build a [`petgraph::graph::DiGraph`] from a primitive `op_graph` slice.
///
/// Sequential ops are linked by [`DataEdge::Sequential`]. When two `Linear`
/// projections share the same `in_dim` and feed an `Elementwise(Mul)` gate,
/// the graph wires them as parallel branches (`BranchFork` -> `GateMerge`) so
/// graph-based pattern matchers see the true fork-join topology.
#[must_use]
pub fn build_op_digraph(ops: &[Op]) -> OpDiGraph {
    let mut graph = DiGraph::with_capacity(ops.len(), ops.len().saturating_add(2));
    let nodes: Vec<NodeIndex> = ops
        .iter()
        .enumerate()
        .map(|(index, op)| graph.add_node(OpNode { index, op: op.clone() }))
        .collect();

    // Detect fork-join gated pair:
    //   Pattern A: Linear_a(d, u) -> Act -> Linear_b(d, u) -> Mul
    //   Pattern B: Linear_a(d, u) -> Linear_b(d, u) -> Act -> Mul
    let mut handled_edges = vec![false; ops.len()];

    for i in 0..ops.len() {
        // Pattern A: [i]=Linear(d,u), [i+1]=Act, [i+2]=Linear(d,u), [i+3]=Mul
        if i + 3 < ops.len()
            && let (
                Op::Linear { in_dim: d1, out_dim: u1, .. },
                Op::Activation { .. },
                Op::Linear { in_dim: d2, out_dim: u2, .. },
                Op::Elementwise { name: ElementwiseKind::Mul },
            ) = (&ops[i], &ops[i + 1], &ops[i + 2], &ops[i + 3])
            && d1 == d2
            && u1 == u2
        {
            if i > 0 {
                graph.add_edge(nodes[i - 1], nodes[i], DataEdge::BranchFork);
                graph.add_edge(nodes[i - 1], nodes[i + 2], DataEdge::BranchFork);
                handled_edges[i - 1] = true;
            }
            graph.add_edge(nodes[i], nodes[i + 1], DataEdge::Sequential);
            graph.add_edge(nodes[i + 1], nodes[i + 3], DataEdge::GateMerge);
            graph.add_edge(nodes[i + 2], nodes[i + 3], DataEdge::GateMerge);
            handled_edges[i] = true;
            handled_edges[i + 1] = true;
            handled_edges[i + 2] = true;
            continue;
        }

        // Pattern B: [i]=Linear(d,u), [i+1]=Linear(d,u), [i+2]=Act, [i+3]=Mul
        if i + 3 < ops.len()
            && let (
                Op::Linear { in_dim: d1, out_dim: u1, .. },
                Op::Linear { in_dim: d2, out_dim: u2, .. },
                Op::Activation { .. },
                Op::Elementwise { name: ElementwiseKind::Mul },
            ) = (&ops[i], &ops[i + 1], &ops[i + 2], &ops[i + 3])
            && d1 == d2
            && u1 == u2
        {
            if i > 0 {
                graph.add_edge(nodes[i - 1], nodes[i], DataEdge::BranchFork);
                graph.add_edge(nodes[i - 1], nodes[i + 1], DataEdge::BranchFork);
                handled_edges[i - 1] = true;
            }
            graph.add_edge(nodes[i], nodes[i + 2], DataEdge::Sequential);
            graph.add_edge(nodes[i + 2], nodes[i + 3], DataEdge::GateMerge);
            graph.add_edge(nodes[i + 1], nodes[i + 3], DataEdge::GateMerge);
            handled_edges[i] = true;
            handled_edges[i + 1] = true;
            handled_edges[i + 2] = true;
        }
    }

    for i in 0..ops.len().saturating_sub(1) {
        if !handled_edges[i] {
            graph.add_edge(nodes[i], nodes[i + 1], DataEdge::Sequential);
        }
    }

    graph
}

/// Structurally pattern-match an `op_graph` slice with zero `kind` tags.
#[must_use]
pub fn match_op_graph(ops: &[Op]) -> FusionPlan {
    let graph = build_op_digraph(ops);
    match_graph_internal(graph, None, None)
}

/// Structurally pattern-match a [`SubMoE`] using its `op_graph`, `state_spec`,
/// and `router` (zero semantic `kind` tags).
#[must_use]
pub fn match_sub_moe(sub_moe: &SubMoE) -> FusionPlan {
    let graph = build_op_digraph(&sub_moe.op_graph);
    match_graph_internal(graph, Some(&sub_moe.state_spec), Some(&sub_moe.router))
}

/// Convenience wrapper returning only the matched [`FusedPattern`] for `ops`.
#[must_use]
pub fn classify_op_graph(ops: &[Op]) -> FusedPattern {
    match_op_graph(ops).pattern
}

fn match_graph_internal(
    graph: OpDiGraph,
    state_spec: Option<&StateSpec>,
    router: Option<&RouterSpec>,
) -> FusionPlan {
    // 1. Attention subgraph: `Op::Attention` with optional QK-norm, RoPE, SWA,
    //    QSA (`Lookup -> Attention` or discrete router), soft-cap, borrowed KV.
    if let Some((attn_idx, num_heads, num_kv_heads, head_dim, causal, rope, window)) =
        graph.node_indices().find_map(|idx| match graph[idx].op {
            Op::Attention { num_heads, num_kv_heads, head_dim, causal, rope, window } => {
                Some((idx, num_heads, num_kv_heads, head_dim, causal, rope, window))
            }
            _ => None,
        })
    {
        let qk_norm = graph.node_indices().any(|idx| {
            idx != attn_idx
                && matches!(graph[idx].op, Op::Norm { .. })
                && has_path_connecting(&graph, idx, attn_idx, None)
        });
        let soft_cap = graph.node_indices().any(|idx| {
            idx != attn_idx
                && matches!(graph[idx].op, Op::Elementwise { name: ElementwiseKind::SoftCap })
                && has_path_connecting(&graph, attn_idx, idx, None)
        });
        let qsa = matches!(router, Some(RouterSpec::DiscreteIndex { .. }))
            || graph.node_indices().any(|idx| {
                idx != attn_idx
                    && matches!(graph[idx].op, Op::Lookup { .. })
                    && has_path_connecting(&graph, idx, attn_idx, None)
            });
        let borrowed_kv = num_kv_heads == 0 || matches!(state_spec, Some(StateSpec::Stateless));

        return FusionPlan {
            pattern: FusedPattern::FusedAttn,
            graph,
            attn_attrs: Some(AttnAttrs {
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                qk_norm,
                rope,
                swa: window.is_some(),
                window,
                qsa,
                borrowed_kv,
                soft_cap,
            }),
            lookup_ndim: None,
            vocab_dim: None,
            ffn_dims: None,
        };
    }

    // 2. DeltaNet / recurrent sequence mixer: `Conv1d` feeding `Recurrence`.
    let conv_nodes: Vec<NodeIndex> = graph
        .node_indices()
        .filter(|&idx| matches!(graph[idx].op, Op::Conv1d { .. }))
        .collect();
    let rec_nodes: Vec<NodeIndex> = graph
        .node_indices()
        .filter(|&idx| matches!(graph[idx].op, Op::Recurrence { .. }))
        .collect();
    if conv_nodes
        .iter()
        .any(|&c| rec_nodes.iter().any(|&r| has_path_connecting(&graph, c, r, None)))
    {
        return FusionPlan {
            pattern: FusedPattern::FusedDeltaNet,
            graph,
            attn_attrs: None,
            lookup_ndim: None,
            vocab_dim: None,
            ffn_dims: None,
        };
    }

    // 3. $N$-D indexed gather: `Op::Lookup`.
    if let Some(ndim) = graph.node_indices().find_map(|idx| match graph[idx].op {
        Op::Lookup { ndim } => Some(ndim),
        _ => None,
    }) {
        return FusionPlan {
            pattern: FusedPattern::ZeroCopyLookup,
            graph,
            attn_attrs: None,
            lookup_ndim: Some(ndim),
            vocab_dim: None,
            ffn_dims: None,
        };
    }

    // 4. Feed-forward subgraph: `Linear -> ... -> Activation -> ... -> Linear`.
    let linear_nodes: Vec<(NodeIndex, usize, usize)> = graph
        .node_indices()
        .filter_map(|idx| match graph[idx].op {
            Op::Linear { in_dim, out_dim, .. } => Some((idx, in_dim, out_dim)),
            _ => None,
        })
        .collect();
    let act_nodes: Vec<(NodeIndex, ActivationKind)> = graph
        .node_indices()
        .filter_map(|idx| match graph[idx].op {
            Op::Activation { name } => Some((idx, name)),
            _ => None,
        })
        .collect();
    let mul_nodes: Vec<NodeIndex> = graph
        .node_indices()
        .filter(|&idx| matches!(graph[idx].op, Op::Elementwise { name: ElementwiseKind::Mul }))
        .collect();

    for &(act_idx, act_kind) in &act_nodes {
        let up_linear = linear_nodes
            .iter()
            .copied()
            .find(|&(l_idx, _, _)| l_idx != act_idx && has_path_connecting(&graph, l_idx, act_idx, None));
        let down_linear = linear_nodes
            .iter()
            .copied()
            .rev()
            .find(|&(l_idx, _, _)| l_idx != act_idx && has_path_connecting(&graph, act_idx, l_idx, None));

        if let (Some((up_idx, in_dim, up_out)), Some((down_idx, down_in, out_dim))) =
            (up_linear, down_linear)
            && up_idx != down_idx
        {
            let has_mul_gate = mul_nodes.iter().any(|&m| {
                has_path_connecting(&graph, act_idx, m, None)
                    && has_path_connecting(&graph, m, down_idx, None)
            });
            let fused_double_proj = up_out == down_in.saturating_mul(2) && down_in > 0;
            let is_gated = has_mul_gate || fused_double_proj;

            let pattern = if is_gated {
                match act_kind {
                    ActivationKind::Silu => FusedPattern::SwiGlu,
                    ActivationKind::Gelu | ActivationKind::GeluTanh => FusedPattern::GeGlu,
                    _ => FusedPattern::UngatedFfn,
                }
            } else {
                FusedPattern::UngatedFfn
            };

            return FusionPlan {
                pattern,
                graph,
                attn_attrs: None,
                lookup_ndim: None,
                vocab_dim: None,
                ffn_dims: Some((in_dim, down_in, out_dim)),
            };
        }
    }

    // 5. Discrete output / vocabulary projection: single `Linear(vocab)` with no
    //    activation, recurrence, conv, or lookup.
    if linear_nodes.len() == 1 && act_nodes.is_empty() && conv_nodes.is_empty() && rec_nodes.is_empty() {
        let (_, in_dim, out_dim) = linear_nodes[0];
        let discrete_router = matches!(router, Some(RouterSpec::DiscreteIndex { .. }));
        let wide_vocab_shape = (out_dim >= VOCAB_MIN_OUT_DIM && out_dim > in_dim)
            || (out_dim >= VOCAB_TOY_MIN_OUT_DIM && out_dim >= in_dim.saturating_mul(VOCAB_TOY_MIN_RATIO));

        if discrete_router || wide_vocab_shape {
            return FusionPlan {
                pattern: FusedPattern::FusedVocabExpert,
                graph,
                attn_attrs: None,
                lookup_ndim: None,
                vocab_dim: Some(out_dim),
                ffn_dims: None,
            };
        }
    }

    // 6. Fallback: generic op sequence.
    FusionPlan {
        pattern: FusedPattern::GenericOpSequence,
        graph,
        attn_attrs: None,
        lookup_ndim: None,
        vocab_dim: None,
        ffn_dims: None,
    }
}

/// Ragged $2^a / 2^a + 2^b$ tile decomposition key for the unified race table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    /// Primary power-of-2 tile width ($2^a$, or `0` for skipped / scalar).
    pub tile_a: u32,
    /// Secondary power-of-2 tile width ($2^b$ with $b < a$, or `0` for single-tile).
    pub tile_b: u32,
    /// Batch / token-count bucket (`1` for single-token decode, power-of-2 for prefill).
    pub batch_bucket: u32,
}

impl TileKey {
    /// Construct a [`TileKey`] from a validated [`ExpertWidth`] and batch size.
    #[must_use]
    pub fn from_expert_width(width: ExpertWidth, batch: usize) -> Self {
        let (a, b) = width.tiles();
        Self {
            tile_a: u32::try_from(a).unwrap_or(u32::MAX),
            tile_b: u32::try_from(b).unwrap_or(u32::MAX),
            batch_bucket: Self::bucket_batch(batch),
        }
    }

    /// Construct a [`TileKey`] by decomposing an arbitrary width into its top
    /// two power-of-2 tiles `(2^a, 2^b)`.
    #[must_use]
    pub fn from_width(width: usize, batch: usize) -> Self {
        if width == 0 {
            return Self { tile_a: 0, tile_b: 0, batch_bucket: Self::bucket_batch(batch) };
        }
        let high = 1usize << (usize::BITS - 1 - width.leading_zeros());
        let rem = width - high;
        let low = if rem == 0 {
            0
        } else {
            1usize << (usize::BITS - 1 - rem.leading_zeros())
        };
        Self {
            tile_a: u32::try_from(high).unwrap_or(u32::MAX),
            tile_b: u32::try_from(low).unwrap_or(u32::MAX),
            batch_bucket: Self::bucket_batch(batch),
        }
    }

    /// Single-token decode tile key for `width`.
    #[must_use]
    pub fn decode(width: ExpertWidth) -> Self {
        Self::from_expert_width(width, 1)
    }

    /// Bucket a token/batch count into `0`, `1`, or the next power of two.
    #[must_use]
    pub fn bucket_batch(batch: usize) -> u32 {
        if batch <= 1 {
            batch as u32
        } else {
            let p2 = batch.checked_next_power_of_two().unwrap_or(usize::MAX);
            u32::try_from(p2).unwrap_or(u32::MAX)
        }
    }

    /// Combined width `tile_a + tile_b`.
    #[must_use]
    pub const fn total_width(self) -> usize {
        self.tile_a as usize + self.tile_b as usize
    }

    /// Whether this tile uses a two-tile ragged ($2^a + 2^b$) decomposition.
    #[must_use]
    pub const fn is_ragged(self) -> bool {
        self.tile_b > 0
    }
}

/// Hardware device class for kernel racing and prior selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceClass {
    Cuda,
    Vulkan,
    Metal,
    Rocm,
    CpuAvx512,
    CpuAvx2,
    CpuNeon,
    CpuGeneric,
}

impl DeviceClass {
    /// Infer a [`DeviceClass`] from a backend device debug string (e.g. from `launch::Shape::device`).
    #[must_use]
    pub fn from_device_str(device: &str) -> Self {
        let lower = device.to_ascii_lowercase();
        if lower.contains("cuda") {
            Self::Cuda
        } else if lower.contains("vulkan") || lower.contains("wgpu") {
            Self::Vulkan
        } else if lower.contains("metal") || lower.contains("mps") {
            Self::Metal
        } else if lower.contains("rocm") || lower.contains("hip") {
            Self::Rocm
        } else if lower.contains("avx512") {
            Self::CpuAvx512
        } else if lower.contains("avx2") {
            Self::CpuAvx2
        } else if lower.contains("neon") || lower.contains("arm") {
            Self::CpuNeon
        } else {
            Self::CpuGeneric
        }
    }

    /// Whether this device class represents a discrete or integrated GPU.
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Cuda | Self::Vulkan | Self::Metal | Self::Rocm)
    }
}

/// Unified key for all `SubMoE` kernel races across the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RaceKey {
    pub pattern: FusedPattern,
    pub tile: TileKey,
    pub precision: Precision,
    pub device: DeviceClass,
}

/// Winning kernel launch configuration stored in [`UnifiedRaceTable`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelPick {
    /// Kernel-specific launch parameters (matches `launch::Config = [u32; 3]`).
    pub config: [u32; 3],
    /// Measured median/best latency in milliseconds (`None` for unmeasured priors).
    pub latency_ms: Option<f64>,
    /// `true` if empirically raced on this machine; `false` if seeded from hardware priors.
    pub measured: bool,
    /// Table generation at the time this entry was written.
    pub generation: u64,
}

impl KernelPick {
    /// Construct an unmeasured hardware-prior pick.
    #[must_use]
    pub const fn prior(config: [u32; 3], generation: u64) -> Self {
        Self { config, latency_ms: None, measured: false, generation }
    }

    /// Construct an empirically measured race winner.
    #[must_use]
    pub const fn raced(config: [u32; 3], latency_ms: f64, generation: u64) -> Self {
        Self { config, latency_ms: Some(latency_ms), measured: true, generation }
    }
}

/// Thread-safe unified kernel race table collapsing all per-site `SubMoE`
/// kernel races behind `(FusedPattern, TileKey, Precision, DeviceClass)`.
pub struct UnifiedRaceTable {
    entries: RwLock<HashMap<RaceKey, KernelPick>>,
    generation: AtomicU64,
}

impl Default for UnifiedRaceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedRaceTable {
    /// Create a new [`UnifiedRaceTable`] pre-seeded with hardware priors.
    #[must_use]
    pub fn new() -> Self {
        let table = Self {
            entries: RwLock::new(HashMap::new()),
            generation: AtomicU64::new(1),
        };
        table.seed_hardware_priors();
        table
    }

    /// Create an empty unseeded [`UnifiedRaceTable`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            entries: RwLock::new(HashMap::new()),
            generation: AtomicU64::new(1),
        }
    }

    /// Deterministic hardware prior for any [`RaceKey`] so first-token serving
    /// never blocks on cold races.
    #[must_use]
    pub const fn hardware_prior(key: &RaceKey) -> [u32; 3] {
        let is_prefill = key.tile.batch_bucket >= 32;
        match (key.pattern, key.device) {
            // Fused FFN (SwiGLU / GeGLU / UngatedFfn):
            // [warps_or_threads, vec_width, tile_strategy]
            (FusedPattern::SwiGlu | FusedPattern::GeGlu | FusedPattern::UngatedFfn, DeviceClass::Cuda) => {
                if is_prefill {
                    [8, 4, if key.tile.is_ragged() { 2 } else { 1 }]
                } else {
                    match key.precision {
                        Precision::Q2 | Precision::Q4 => [4, 4, if key.tile.is_ragged() { 2 } else { 1 }],
                        Precision::Q5 | Precision::Q6 | Precision::Q8 => [4, 2, 1],
                        Precision::F16 | Precision::Bf16 | Precision::F32 => [4, 4, 0],
                    }
                }
            }
            (
                FusedPattern::SwiGlu | FusedPattern::GeGlu | FusedPattern::UngatedFfn,
                DeviceClass::Vulkan | DeviceClass::Metal | DeviceClass::Rocm,
            ) => {
                if is_prefill { [4, 4, 1] } else { [4, 2, 1] }
            }
            (
                FusedPattern::SwiGlu | FusedPattern::GeGlu | FusedPattern::UngatedFfn,
                DeviceClass::CpuAvx512,
            ) => [64, 16, if is_prefill { 1 } else { 0 }],
            (
                FusedPattern::SwiGlu | FusedPattern::GeGlu | FusedPattern::UngatedFfn,
                DeviceClass::CpuAvx2 | DeviceClass::CpuNeon,
            ) => [32, 8, if is_prefill { 1 } else { 0 }],
            (FusedPattern::SwiGlu | FusedPattern::GeGlu | FusedPattern::UngatedFfn, DeviceClass::CpuGeneric) => {
                [16, 4, 0]
            }

            // Fused Attention (GQA / QSA / SWA / borrowed-KV):
            // [planes_or_block_q, kv_split, flash_mode]
            (FusedPattern::FusedAttn, DeviceClass::Cuda) => {
                if is_prefill { [4, 64, 2] } else { [4, 32, 1] }
            }
            (FusedPattern::FusedAttn, DeviceClass::Vulkan | DeviceClass::Metal | DeviceClass::Rocm) => {
                if is_prefill { [4, 32, 1] } else { [2, 16, 1] }
            }
            (FusedPattern::FusedAttn, _) => [1, 64, 0],

            // Fused DeltaNet (`Conv1d + Recurrence`):
            // [chunk_size, heads_per_group, mode]
            (FusedPattern::FusedDeltaNet, DeviceClass::Cuda | DeviceClass::Rocm) => {
                if is_prefill { [32, 4, 1] } else { [1, 4, 0] }
            }
            (FusedPattern::FusedDeltaNet, DeviceClass::Vulkan | DeviceClass::Metal) => {
                if is_prefill { [16, 2, 1] } else { [1, 2, 0] }
            }
            (FusedPattern::FusedDeltaNet, _) => [1, 1, 0],

            // Fused Vocab expert (`Linear(vocab)`):
            // [rows_per_group, vec_width, split_k]
            (FusedPattern::FusedVocabExpert, DeviceClass::Cuda) => [8, 4, 1],
            (FusedPattern::FusedVocabExpert, DeviceClass::Vulkan | DeviceClass::Metal | DeviceClass::Rocm) => {
                [4, 4, 1]
            }
            (FusedPattern::FusedVocabExpert, DeviceClass::CpuAvx512) => [64, 16, 1],
            (FusedPattern::FusedVocabExpert, _) => [32, 8, 1],

            // Zero-copy $N$-D Lookup:
            (FusedPattern::ZeroCopyLookup, _) => [1, 1, 0],

            // Generic fallback:
            (FusedPattern::GenericOpSequence, DeviceClass::Cuda) => [4, 2, 0],
            (FusedPattern::GenericOpSequence, _) => [1, 1, 0],
        }
    }

    /// Populate canonical hardware priors for common `(FusedPattern, TileKey, Precision, DeviceClass)`
    /// tuples without overwriting any already-measured entries.
    pub fn seed_hardware_priors(&self) {
        let generation = self.generation.load(Ordering::Relaxed);
        let patterns = [
            FusedPattern::SwiGlu,
            FusedPattern::GeGlu,
            FusedPattern::UngatedFfn,
            FusedPattern::FusedAttn,
            FusedPattern::FusedDeltaNet,
            FusedPattern::FusedVocabExpert,
            FusedPattern::ZeroCopyLookup,
        ];
        let tiles = [
            TileKey { tile_a: 64, tile_b: 0, batch_bucket: 1 },
            TileKey { tile_a: 128, tile_b: 0, batch_bucket: 1 },
            TileKey { tile_a: 128, tile_b: 64, batch_bucket: 1 },
            TileKey { tile_a: 256, tile_b: 0, batch_bucket: 1 },
            TileKey { tile_a: 256, tile_b: 0, batch_bucket: 32 },
        ];
        let precisions = [Precision::Q2, Precision::Q4, Precision::Q8, Precision::F16];
        let devices = [
            DeviceClass::Cuda,
            DeviceClass::Vulkan,
            DeviceClass::Metal,
            DeviceClass::CpuAvx512,
            DeviceClass::CpuAvx2,
            DeviceClass::CpuNeon,
        ];

        let mut map = self.entries.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        for &pattern in &patterns {
            for &tile in &tiles {
                for &precision in &precisions {
                    for &device in &devices {
                        let key = RaceKey { pattern, tile, precision, device };
                        map.entry(key).or_insert_with(|| {
                            KernelPick::prior(Self::hardware_prior(&key), generation)
                        });
                    }
                }
            }
        }
    }

    /// Look up the current pick for `key`, falling back to its deterministic
    /// hardware prior if not yet present in the table.
    #[must_use]
    pub fn get_or_prior(&self, key: &RaceKey) -> KernelPick {
        let map = self.entries.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&pick) = map.get(key) {
            return pick;
        }
        let generation = self.generation.load(Ordering::Relaxed);
        KernelPick::prior(Self::hardware_prior(key), generation)
    }

    /// Look up an empirically raced winner for `key`, returning `None` if only
    /// an unmeasured prior exists or the key is absent.
    #[must_use]
    pub fn get_measured(&self, key: &RaceKey) -> Option<KernelPick> {
        let map = self.entries.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        map.get(key).copied().filter(|p| p.measured)
    }

    /// Record an empirically measured race winner for `key`.
    pub fn record_race(&self, key: RaceKey, config: [u32; 3], latency_ms: f64) -> KernelPick {
        let generation = self.generation.load(Ordering::Relaxed);
        let pick = KernelPick::raced(config, latency_ms, generation);
        let mut map = self.entries.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        map.insert(key, pick);
        pick
    }

    /// Race `candidates` for `key` using `measure`, pick the lowest finite
    /// latency candidate, record it in the table, and return the winner.
    ///
    /// Returns `None` if `candidates` is empty or `measure` returns `None` (or
    /// non-finite latency) for every candidate.
    pub fn race_candidates<F>(
        &self,
        key: RaceKey,
        candidates: &[[u32; 3]],
        mut measure: F,
    ) -> Option<KernelPick>
    where
        F: FnMut([u32; 3]) -> Option<f64>,
    {
        let mut best: Option<([u32; 3], f64)> = None;
        for &cfg in candidates {
            if let Some(ms) = measure(cfg)
                && ms.is_finite()
                && best.is_none_or(|(_, best_ms)| ms < best_ms)
            {
                best = Some((cfg, ms));
            }
        }
        let (winner, latency_ms) = best?;
        Some(self.record_race(key, winner, latency_ms))
    }

    /// Invalidate all cached entries (stale-cache recovery), increment the
    /// generation counter, and re-seed hardware priors.
    pub fn invalidate_all(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        {
            let mut map = self.entries.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            map.clear();
        }
        self.seed_hardware_priors();
    }

    /// Number of entries currently stored (both priors and measured picks).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Whether the table has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of empirically measured race winners currently stored.
    #[must_use]
    pub fn measured_count(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .filter(|p| p.measured)
            .count()
    }

    /// Current generation counter (incremented on every [`Self::invalidate_all`]).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

/// Process-wide unified `SubMoE` kernel race table.
#[must_use]
pub fn global_race_table() -> &'static UnifiedRaceTable {
    static TABLE: OnceLock<UnifiedRaceTable> = OnceLock::new();
    TABLE.get_or_init(UnifiedRaceTable::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_format::{
        AlignmentAnchor, ByteSpan, CurveFamily, CurveSection, NormKind, RouteRate, canonical_v1_id,
    };

    fn dummy_sub_moe(ops: Vec<Op>, router: RouterSpec, state_spec: StateSpec) -> SubMoE {
        SubMoE {
            id: "test_node".into(),
            in_dim: 64,
            out_dim: 64,
            route_rate: RouteRate::Token,
            op_graph: ops,
            router,
            state_spec,
            blocks: Vec::new(),
            expert_widths: vec![vec![ExpertWidth::new(64).unwrap()]],
            expert_tensors: vec![vec![vec!["w".into()]]],
            alignment_anchor: AlignmentAnchor {
                probe_set_id: canonical_v1_id(),
                basis_dim: 4,
                basis_span: ByteSpan { offset: 0, len: 0 },
            },
            curve: CurveSection {
                family: CurveFamily::CubicHermite,
                tangent_dim: 4,
                hierarchy: Vec::new(),
                adjust_levels: Vec::new(),
                coupling_hints: Vec::new(),
            },
        }
    }

    #[test]
    fn matches_swiglu_geglu_and_ungated_ffn_without_kind_tags() {
        // 1a. Fork-join SwiGLU: Linear(gate) -> Silu -> Mul <- Linear(up) -> Linear(down)
        let swiglu_fork = vec![
            Op::Linear { in_dim: 1024, out_dim: 256, bias: false },
            Op::Activation { name: ActivationKind::Silu },
            Op::Linear { in_dim: 1024, out_dim: 256, bias: false },
            Op::Elementwise { name: ElementwiseKind::Mul },
            Op::Linear { in_dim: 256, out_dim: 1024, bias: false },
        ];
        let plan = match_op_graph(&swiglu_fork);
        assert_eq!(plan.pattern, FusedPattern::SwiGlu);
        assert_eq!(plan.ffn_dims, Some((1024, 256, 1024)));
        assert_eq!(plan.graph.node_count(), 5);

        // 1b. Fused gate+up SwiGLU: Linear(d, 2u) -> Silu -> Linear(u, d)
        let swiglu_fused = vec![
            Op::Linear { in_dim: 1024, out_dim: 512, bias: false },
            Op::Activation { name: ActivationKind::Silu },
            Op::Linear { in_dim: 256, out_dim: 1024, bias: false },
        ];
        assert_eq!(classify_op_graph(&swiglu_fused), FusedPattern::SwiGlu);

        // 1c. GeGLU: Linear(gate) -> Linear(up) -> GeluTanh -> Mul -> Linear(down)
        let geglu = vec![
            Op::Linear { in_dim: 1024, out_dim: 256, bias: false },
            Op::Linear { in_dim: 1024, out_dim: 256, bias: false },
            Op::Activation { name: ActivationKind::GeluTanh },
            Op::Elementwise { name: ElementwiseKind::Mul },
            Op::Linear { in_dim: 256, out_dim: 1024, bias: false },
        ];
        assert_eq!(classify_op_graph(&geglu), FusedPattern::GeGlu);

        // 1d. Ungated FFN: Linear -> Relu -> Linear
        let ungated = vec![
            Op::Linear { in_dim: 512, out_dim: 2048, bias: true },
            Op::Activation { name: ActivationKind::Relu },
            Op::Linear { in_dim: 2048, out_dim: 512, bias: true },
        ];
        assert_eq!(classify_op_graph(&ungated), FusedPattern::UngatedFfn);
    }

    #[test]
    fn matches_fused_attn_and_extracts_structural_attributes() {
        let ops = vec![
            Op::Linear { in_dim: 1024, out_dim: 1024, bias: false },
            Op::Norm { kind: NormKind::Rms, eps_bits: 1e-6f32.to_bits() },
            Op::Lookup { ndim: 2 }, // QSA sparse attention indices
            Op::Attention {
                num_heads: 16,
                num_kv_heads: 4,
                head_dim: 64,
                causal: true,
                rope: true,
                window: Some(1024),
            },
            Op::Elementwise { name: ElementwiseKind::SoftCap },
            Op::Linear { in_dim: 1024, out_dim: 1024, bias: false },
        ];

        // With Stateless state_spec -> borrowed KV detected structurally.
        let sub = dummy_sub_moe(
            ops,
            RouterSpec::Linear { in_dim: 1024, expert_count: 1, selection_only: true },
            StateSpec::Stateless,
        );
        let plan = match_sub_moe(&sub);
        assert_eq!(plan.pattern, FusedPattern::FusedAttn);
        let attrs = plan.attn_attrs.expect("attn_attrs present");
        assert!(attrs.qk_norm);
        assert!(attrs.rope);
        assert!(attrs.swa);
        assert_eq!(attrs.window, Some(1024));
        assert!(attrs.qsa);
        assert!(attrs.borrowed_kv);
        assert!(attrs.soft_cap);
        assert!(attrs.causal);
        assert_eq!((attrs.num_heads, attrs.num_kv_heads, attrs.head_dim), (16, 4, 64));
    }

    #[test]
    fn matches_fused_deltanet_conv1d_plus_recurrence() {
        let ops = vec![
            Op::Linear { in_dim: 1024, out_dim: 1024, bias: false },
            Op::Conv1d { kernel: 4, stride: 1, dilation: 1, padding: 3 },
            Op::Activation { name: ActivationKind::Silu },
            Op::Recurrence { state_dim: 128, heads: 8 },
            Op::Norm { kind: NormKind::Rms, eps_bits: 1e-6f32.to_bits() },
            Op::Linear { in_dim: 1024, out_dim: 1024, bias: false },
        ];
        assert_eq!(classify_op_graph(&ops), FusedPattern::FusedDeltaNet);
    }

    #[test]
    fn matches_fused_vocab_expert_structurally() {
        // Large vocab output projection: Linear(vocab)
        let vocab_ops = vec![
            Op::Norm { kind: NormKind::Rms, eps_bits: 1e-6f32.to_bits() },
            Op::Linear { in_dim: 1024, out_dim: 128_256, bias: false },
            Op::Elementwise { name: ElementwiseKind::SoftCap },
        ];
        let plan = match_op_graph(&vocab_ops);
        assert_eq!(plan.pattern, FusedPattern::FusedVocabExpert);
        assert_eq!(plan.vocab_dim, Some(128_256));

        // Discrete-index router on a small Linear also matches structurally.
        let sub = dummy_sub_moe(
            vec![Op::Linear { in_dim: 32, out_dim: 256, bias: false }],
            RouterSpec::DiscreteIndex { table_size: 256, expert_count: 1 },
            StateSpec::Stateless,
        );
        assert_eq!(match_sub_moe(&sub).pattern, FusedPattern::FusedVocabExpert);
    }

    #[test]
    fn matches_zero_copy_lookup_and_generic_fallback() {
        let lookup_2d = vec![Op::Lookup { ndim: 2 }];
        let plan_2d = match_op_graph(&lookup_2d);
        assert_eq!(plan_2d.pattern, FusedPattern::ZeroCopyLookup);
        assert_eq!(plan_2d.lookup_ndim, Some(2));

        let lookup_3d = vec![
            Op::Lookup { ndim: 3 },
            Op::Elementwise { name: ElementwiseKind::Mul },
        ];
        let plan_3d = match_op_graph(&lookup_3d);
        assert_eq!(plan_3d.pattern, FusedPattern::ZeroCopyLookup);
        assert_eq!(plan_3d.lookup_ndim, Some(3));

        // Unrecognized / empty graphs fall back to GenericOpSequence.
        assert_eq!(classify_op_graph(&[]), FusedPattern::GenericOpSequence);
        assert_eq!(
            classify_op_graph(&[Op::Linear { in_dim: 64, out_dim: 64, bias: false }]),
            FusedPattern::GenericOpSequence
        );
        assert_eq!(
            classify_op_graph(&[Op::Norm { kind: NormKind::Layer, eps_bits: 1e-5f32.to_bits() }]),
            FusedPattern::GenericOpSequence
        );
    }

    #[test]
    fn tile_key_captures_ragged_power_of_two_decomposition() {
        let single = TileKey::decode(ExpertWidth::new(128).unwrap());
        assert_eq!((single.tile_a, single.tile_b, single.batch_bucket), (128, 0, 1));
        assert!(!single.is_ragged());
        assert_eq!(single.total_width(), 128);

        let ragged = TileKey::from_expert_width(ExpertWidth::new(192).unwrap(), 48);
        assert_eq!((ragged.tile_a, ragged.tile_b, ragged.batch_bucket), (128, 64, 64));
        assert!(ragged.is_ragged());
        assert_eq!(ragged.total_width(), 192);
    }

    #[test]
    fn unified_race_table_priors_racing_and_invalidation() {
        let table = UnifiedRaceTable::new();
        assert!(!table.is_empty(), "hardware priors must be seeded on init");
        assert_eq!(table.measured_count(), 0);

        let key = RaceKey {
            pattern: FusedPattern::SwiGlu,
            tile: TileKey::from_expert_width(ExpertWidth::new(192).unwrap(), 1),
            precision: Precision::Q4,
            device: DeviceClass::Cuda,
        };

        // Prior is returned immediately without blocking.
        let prior = table.get_or_prior(&key);
        assert!(!prior.measured);
        assert_eq!(prior.latency_ms, None);
        assert_eq!(prior.config, UnifiedRaceTable::hardware_prior(&key));
        assert_eq!(table.get_measured(&key), None);

        // Race candidates and verify lowest-latency winner is recorded.
        let candidates = [[2, 4, 1], [4, 4, 2], [8, 2, 2]];
        let winner = table
            .race_candidates(key, &candidates, |cfg| match cfg[0] {
                2 => Some(1.45),
                4 => Some(0.62),
                8 => Some(0.91),
                _ => None,
            })
            .expect("race must pick a winner");
        assert!(winner.measured);
        assert_eq!(winner.config, [4, 4, 2]);
        assert_eq!(winner.latency_ms, Some(0.62));
        assert_eq!(table.measured_count(), 1);
        assert_eq!(table.get_or_prior(&key), winner);
        assert_eq!(table.get_measured(&key), Some(winner));

        // Direct record_race overwrites with a newer winner.
        let updated = table.record_race(key, [8, 4, 2], 0.41);
        assert_eq!(table.get_or_prior(&key), updated);

        // Stale-cache recovery: invalidate_all bumps generation, clears measured picks, re-seeds priors.
        let gen_before = table.generation();
        table.invalidate_all();
        assert_eq!(table.generation(), gen_before + 1);
        assert_eq!(table.measured_count(), 0);
        assert_eq!(table.get_measured(&key), None);
        let after = table.get_or_prior(&key);
        assert!(!after.measured);
        assert_eq!(after.generation, gen_before + 1);
    }
}
