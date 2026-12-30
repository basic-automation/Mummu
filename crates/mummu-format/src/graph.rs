//! Architecture-agnostic graph topology and the universal kind-less `SubMoE` primitive.
//!
//! No semantic `kind` tags (`Ffn`, `Attention`, `Vision`, `Audio`, `Vocab`) exist here:
//! kernel fusion, caching/rollback, and cross-model composability are all derived
//! structurally from `op_graph`, `router`, `state_spec`, and tensor shapes.

use serde::{Deserialize, Serialize};

use crate::capsule::AlignmentAnchor;
use crate::curve::CurveSection;
use crate::layout::ExpertWidth;

/// Primitive compute operation inside a `SubMoE` expert's `op_graph`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    Linear { in_dim: usize, out_dim: usize, bias: bool },
    Activation { name: ActivationKind },
    Norm { kind: NormKind, eps_bits: u32 },
    Attention { num_heads: usize, num_kv_heads: usize, head_dim: usize, causal: bool, rope: bool, window: Option<usize> },
    Conv1d { kernel: usize, stride: usize, dilation: usize, padding: usize },
    Recurrence { state_dim: usize, heads: usize },
    Lookup { ndim: usize },
    Elementwise { name: ElementwiseKind },
    Reshape { dims: Vec<isize> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    Silu,
    Gelu,
    GeluTanh,
    Relu,
    Sigmoid,
    Tanh,
    Snake,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    Rms,
    Layer,
    AdaIn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElementwiseKind {
    Add,
    Mul,
    SoftCap,
}

/// Structural router definition for a `SubMoE`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RouterSpec {
    /// Linear hidden-state router (`r_e · x`), with `selection_only = true`
    /// (unscaled expert outputs, weight `1.0` per active expert).
    Linear { in_dim: usize, expert_count: usize, selection_only: bool },
    /// Exact discrete-index router (e.g., `token_id` directly indexing lookup/embedding experts).
    DiscreteIndex { table_size: usize, expert_count: usize },
}

/// Structural state contract for a `SubMoE` — drives caching, rollback, and VRAM priority
/// automatically without semantic `kind` labels.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum StateSpec {
    Stateless,
    KvCache { num_kv_heads: usize, head_dim: usize, window: Option<usize> },
    Recurrent { state_shape: Vec<usize> },
}

/// Execution cadence for a `SubMoE` (used by adaptive routing & audio/vision graphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteRate {
    Token,
    Frame,
    Sample,
    Patch,
}

/// One adaptive routing block covering layers `[start_layer, end_layer)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveBlock {
    pub start_layer: usize,
    pub end_layer: usize,
    pub router_tensor: String,
}

/// Universal kind-less `SubMoE` node in the `.mummu` v2 graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubMoE {
    pub id: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub route_rate: RouteRate,
    pub op_graph: Vec<Op>,
    pub router: RouterSpec,
    pub state_spec: StateSpec,
    /// Adaptive routing blocks (`expert_route_block` schedule).
    pub blocks: Vec<AdaptiveBlock>,
    /// Per-layer, per-expert validated ragged widths (`0` or `2^a` / `2^a + 2^b`).
    pub expert_widths: Vec<Vec<ExpertWidth>>,
    /// Tensor names belonging to each expert (`[layer][expert]` -> list of tensor names).
    pub expert_tensors: Vec<Vec<Vec<String>>>,
    /// Canonical probe-set alignment anchor for cross-model composition.
    pub alignment_anchor: AlignmentAnchor,
    /// Required $N$-D curve-miss hierarchy, `adjust` deltas, and coupling hints.
    pub curve: CurveSection,
}

impl SubMoE {
    /// Validate structural invariants of this `SubMoE`.
    ///
    /// # Errors
    /// Returns a descriptive error string if widths, blocks, or the required curve section are invalid.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.is_empty() {
            return Err("SubMoE id must not be empty".into());
        }
        if self.op_graph.is_empty() {
            return Err(format!("SubMoE '{}' op_graph must not be empty", self.id));
        }
        if self.expert_widths.is_empty() {
            return Err(format!("SubMoE '{}' must have at least one layer", self.id));
        }
        let expected_experts = match self.router {
            RouterSpec::Linear { expert_count, .. } | RouterSpec::DiscreteIndex { expert_count, .. } => expert_count,
        };
        for (l, layer_widths) in self.expert_widths.iter().enumerate() {
            if layer_widths.len() != expected_experts {
                return Err(format!(
                    "SubMoE '{}' layer {l} has {} widths, router expects {expected_experts}",
                    self.id,
                    layer_widths.len()
                ));
            }
            for &w in layer_widths {
                if !ExpertWidth::is_valid(w.get()) {
                    return Err(format!("SubMoE '{}' layer {l} has invalid expert width {}", self.id, w.get()));
                }
            }
        }
        self.curve.validate().map_err(|e| format!("SubMoE '{}': {e}", self.id))?;
        Ok(())
    }
}

/// Architecture-agnostic embedded tokenizer definition (replaces `header.gguf` tokenizer keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerBlock {
    /// Raw `tokenizer.json` bytes (UTF-8 JSON) or empty for non-text models.
    pub tokenizer_json: String,
    pub bos_id: Option<u32>,
    pub eos_ids: Vec<u32>,
    pub chat_template: Option<String>,
}

/// Complete architecture-agnostic graph topology stored in `.mummu` v2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphTopology {
    /// Ordered execution edges connecting `SubMoE` and skeleton norm IDs.
    pub execution_order: Vec<String>,
    pub sub_moes: Vec<SubMoE>,
    /// Skeleton 1D norm tensor names (<0.05% of model bytes).
    pub norm_tensors: Vec<String>,
    pub tokenizer: TokenizerBlock,
}
