//! Required $N$-dimensional spline/curve metadata, curve-miss removal hierarchy $\mathcal{H}$,
//! multi-level `adjust` correction deltas, and cross-subsystem coupling hints.

use serde::{Deserialize, Serialize};

use crate::layout::{ByteSpan, Precision};

/// Pluggable parametric curve family used for AESB grouping and runtime simplification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveFamily {
    CubicHermite,
    QuadraticBSpline,
    PiecewisePoly,
    Nurbs,
    BestFit,
}

/// One entry in the curve-miss removal hierarchy $\mathcal{H}$ for an expert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveMissEntry {
    pub expert_id: u32,
    /// Worst-case held-out relative curve miss across all pathways through this expert.
    pub worst_miss: f32,
    /// Total neurons/units owned by this expert across the `SubMoE`.
    pub unit_count: usize,
    /// Total resident byte size at native precision.
    pub native_bytes: u64,
    /// Compact $N$-D entering/leaving tangent summary for portability and live re-tuning.
    pub tangent_summary: Vec<f32>,
}

/// Reference to an `adjust` correction delta tensor stored in the payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaTensorRef {
    pub target_tensor: String,
    pub precision: Precision,
    pub shape: Vec<usize>,
    pub span: ByteSpan,
}

/// Multi-level `adjust` weight corrections for a given curve-miss threshold $x$.
/// An empty `deltas` list represents the identity/shared-weight level cleanly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjustLevel {
    pub miss_threshold: f32,
    pub deltas: Vec<DeltaTensorRef>,
}

/// Cross-subsystem coupling hint seeding the runtime $\text{MoE}^2$ auto-tuner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingHint {
    pub from_sub_moe: String,
    pub to_sub_moe: String,
    pub strength: f32,
}

/// Required curve metadata section embedded in every `SubMoE` and portable capsule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurveSection {
    pub family: CurveFamily,
    /// Adaptive $N$-D residual subspace / tangent dimensionality $D$.
    pub tangent_dim: usize,
    /// Experts ordered from lowest `worst_miss` (safest to deactivate) to highest (most critical).
    pub hierarchy: Vec<CurveMissEntry>,
    /// Multi-level `adjust` corrections (required; may contain a single shared/identity level).
    pub adjust_levels: Vec<AdjustLevel>,
    /// Cross-subsystem coupling hints (required; empty only for standalone single-SubMoE capsules).
    pub coupling_hints: Vec<CouplingHint>,
}

impl CurveSection {
    /// Validate that the hierarchy is non-empty, sorted by non-decreasing `worst_miss`,
    /// and carries a valid `tangent_dim >= 1`.
    ///
    /// # Errors
    /// Returns a descriptive error string if any invariant is violated.
    pub fn validate(&self) -> Result<(), String> {
        if self.tangent_dim == 0 {
            return Err("curve section tangent_dim must be >= 1".into());
        }
        if self.hierarchy.is_empty() {
            return Err("curve section hierarchy must not be empty".into());
        }
        if self.adjust_levels.is_empty() {
            return Err("curve section adjust_levels must contain at least one level (use identity level if shared)".into());
        }
        for pair in self.hierarchy.windows(2) {
            if pair[0].worst_miss > pair[1].worst_miss {
                return Err(format!(
                    "curve hierarchy out of order: expert {} ({}) > expert {} ({})",
                    pair[0].expert_id, pair[0].worst_miss, pair[1].expert_id, pair[1].worst_miss
                ));
            }
        }
        Ok(())
    }
}
