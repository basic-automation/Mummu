//! Content-addressed portable capsules, canonical alignment anchors,
//! first-class required `Bridge` transforms, and runtime `Overlay` mounts.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::curve::CurveSection;
use crate::graph::{Op, RouteRate, StateSpec};
use crate::layout::{ByteSpan, ExpertWidth, Precision};

/// Versioned SHA-256 identifier of Mummu's canonical alignment probe set.
pub type ProbeSetId = [u8; 32];

/// Errors encountered when validating or mounting portable capsules.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CapsuleError {
    #[error("op_graph mismatch between capsule and target SubMoE")]
    OpGraphMismatch,
    #[error("state_spec mismatch: capsule has {capsule:?}, target has {target:?}")]
    StateMismatch { capsule: StateSpec, target: StateSpec },
    #[error("route_rate mismatch: capsule has {capsule:?}, target has {target:?}")]
    RouteRateMismatch { capsule: RouteRate, target: RouteRate },
    #[error("dimension mismatch for identity bridge: capsule ({cap_in}->{cap_out}) vs target ({tgt_in}->{tgt_out})")]
    IdentityDimensionMismatch { cap_in: usize, cap_out: usize, tgt_in: usize, tgt_out: usize },
    #[error("alignment probe_set_id mismatch between capsule and target SubMoE")]
    ProbeSetMismatch,
}

/// Compact probe-set residual basis stored per `SubMoE` / capsule (a few KiB)
/// so any two `.mummu` models can compute a Procrustes / low-rank bridge without
/// re-running the source model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlignmentAnchor {
    pub probe_set_id: ProbeSetId,
    pub basis_dim: usize,
    pub basis_span: ByteSpan,
}

/// Portable $N$-D active input-cone prototype for self-routing on mount.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterPrototype {
    pub expert_id: u32,
    /// Unit-normalized mean active input direction $\bar{x}_e$.
    pub direction: Vec<f32>,
    /// von Mises-Fisher angular concentration in `[0, 1]`.
    pub concentration: f32,
}

/// Purely structural I/O & geometry contract for a portable expert or `SubMoE` capsule
/// (zero semantic `kind` labels).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterfaceSpec {
    pub op_graph: Vec<Op>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub width: ExpertWidth,
    pub state_spec: StateSpec,
    pub precisions: Vec<Precision>,
    pub route_rate: RouteRate,
}

/// First-class, required coordinate bridge for every mounted capsule.
///
/// - Same-base checkpoints use [`Bridge::Identity`] (zero-shot drop-in).
/// - Cross-base or cross-dimension (`d_a != d_b`) compositions use [`Bridge::Procrustes`]
///   or [`Bridge::LowRank`], fitted from [`AlignmentAnchor`]s and refined via `adjust`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Bridge {
    Identity,
    Procrustes { in_proj: ByteSpan, out_proj: ByteSpan },
    LowRank { rank: usize, in_a: ByteSpan, in_b: ByteSpan, out_a: ByteSpan, out_b: ByteSpan },
}

/// Manifest for a standalone or embedded content-addressed expert / `SubMoE` capsule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapsuleManifest {
    /// Content-addressed SHA-256 ID of this capsule's weights and spec.
    pub content_id: [u8; 32],
    pub interface: InterfaceSpec,
    pub anchor: AlignmentAnchor,
    pub prototypes: Vec<RouterPrototype>,
    /// Required curve-miss and $N$-D tangent metadata.
    pub curve: CurveSection,
    /// Non-binding capability hints (e.g. `code`, `math`, `lang:ja`).
    pub hints: Vec<String>,
}

/// Overlay operation when mounting a capsule onto an immutable base `.mummu` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayMode {
    Add,
    Replace,
    Remove,
}

/// Runtime overlay mount entry binding a capsule to a target `SubMoE` with a required [`Bridge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayMount {
    pub capsule_id: [u8; 32],
    pub target_sub_moe: String,
    pub mode: OverlayMode,
    pub bridge: Bridge,
}

impl CapsuleManifest {
    /// Structurally verify whether this capsule can be mounted onto `target` with `bridge`.
    ///
    /// # Errors
    /// Returns [`CapsuleError`] if `op_graph`, `state_spec`, `route_rate`, `probe_set_id`,
    /// or identity-bridge dimensions are incompatible.
    pub fn check_compatible(&self, target: &crate::graph::SubMoE, bridge: &Bridge) -> Result<(), CapsuleError> {
        if self.interface.op_graph != target.op_graph {
            return Err(CapsuleError::OpGraphMismatch);
        }
        if self.interface.state_spec != target.state_spec {
            return Err(CapsuleError::StateMismatch {
                capsule: self.interface.state_spec.clone(),
                target: target.state_spec.clone(),
            });
        }
        if self.interface.route_rate != target.route_rate {
            return Err(CapsuleError::RouteRateMismatch {
                capsule: self.interface.route_rate,
                target: target.route_rate,
            });
        }
        if self.anchor.probe_set_id != target.alignment_anchor.probe_set_id {
            return Err(CapsuleError::ProbeSetMismatch);
        }
        if matches!(bridge, Bridge::Identity)
            && (self.interface.in_dim != target.in_dim || self.interface.out_dim != target.out_dim)
        {
            return Err(CapsuleError::IdentityDimensionMismatch {
                cap_in: self.interface.in_dim,
                cap_out: self.interface.out_dim,
                tgt_in: target.in_dim,
                tgt_out: target.out_dim,
            });
        }
        Ok(())
    }
}
