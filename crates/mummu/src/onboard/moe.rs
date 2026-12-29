//! What a graph's feed-forward layers run on: the rows of an [`ExpertPool`],
//! with the experts a router picks and those every token runs
//! ([`with_shared`]).

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::Tensor;

use super::ir::Graph;
use crate::nn::{AlwaysOn, ExpertExec, ExpertPool, ExpertWeights, SwiGluMlp};

fn whole_of(m: &SwiGluMlp) -> ExpertWeights {
    ExpertWeights {
        gate: m.gate_proj.weight.clone(),
        up: m.up_proj.weight.clone(),
        down: m.down_proj.weight.clone(),
        act: m.act,
    }
}

/// The pool `g` routes in (one row per routed layer, routed and shared experts
/// alike).
#[must_use]
pub fn pool(g: &Graph) -> Option<Arc<ExpertPool>> {
    g.nodes.iter().find_map(|n| n.block.routed().map(|r| Arc::clone(&r.pool)))
}

/// A routed pool (`slots`, `[layer][expert]`) with the experts every token of
/// a layer runs beside those it is routed to (`shared[layer]`: each with its
/// gate, if it has one).
#[must_use]
pub fn with_shared(slots: Vec<Vec<Arc<dyn ExpertExec>>>, shared: Vec<Vec<(SwiGluMlp, Option<Param<Tensor<1>>>)>>) -> ExpertPool {
    assert_eq!(slots.len(), shared.len(), "one list of shared experts a routed layer");
    let pool = ExpertPool::new(slots);
    for (l, experts) in shared.into_iter().enumerate() {
        pool.set_always(l, experts.into_iter().map(|(m, gate)| AlwaysOn { weights: whole_of(&m), gate }).collect());
    }
    pool
}
