//! Shared transformer blocks, generic over `B: Backend`.
//!
//! Extracted from laurelane's parity-validated model ports (Qwen2 and the
//! LFM2.5 hybrid — byte-identical single-forward logits and greedy sequences
//! vs Candle / Ollama references). Every model in the zoo composes these; the
//! per-model files own only architecture wiring and weight-key remaps.

mod attention;
pub mod attn_host;
pub mod conv;
pub mod conv_moe;
pub mod expand;
mod cell;
mod float_row;
pub mod hyper;
pub(crate) mod hyper_gpu;
pub mod ple;
pub mod precision;
pub mod qsa;
pub mod framed_gpu;
pub use framed_gpu::Around;
pub mod gdn;
mod gdn_gpu;
pub mod lstm;
mod linear;
pub(crate) use linear::product;
mod layer_rows;
mod mlp;
pub(crate) mod moe;
mod norm;

pub mod stft;
pub mod stream;
mod rope;
pub mod static_kv;

pub use attention::{
    GqaAttention, GqaAttentionConfig, HeadShape, KvEntry, LayerKv, PositionTables, Sight, band_mask, both_ways_mask, causal_mask, in_reach, key_padding_mask, kv_append, kv_append_as, soft_cap,
    repeat_kv,
};
pub use conv::{
    Conv, ConvSpec, ConvState, ConvT, Pad, ShortConv, ShortConvConfig, causal_conv, conv1d, fold_batch_norm,
    fold_weight_norm,
};
pub use gdn::{
    DeltaState, GatedDeltaNet, GatedDeltaNetConfig, GdnGate, GdnL2,
};
pub use linear::{linear, linear2, linear_copied_to, linear_from, project_param};
/// The packed-aware projection, for [`crate::backend::gpu_race`]'s probe.
pub(crate) use linear::project as project_for_race;
pub use norm::{layer_norm_from, norm_last};
pub(crate) use mlp::GELU_TANH;
pub use layer_rows::{LayerInput, LayerRows};
pub use mlp::{Activation, SwiGluMlp};
pub mod hadamard;
pub mod placement;
pub mod residency;
pub mod packed;
pub mod packed_gemv;
pub mod packed_gpu;
pub mod fresh;
pub mod kquant;
pub mod kquant_gpu;
pub mod launch;
pub mod attn_gpu;
pub mod full_gpu;
pub mod early_read;
pub mod heads_gpu;
pub mod tile_gpu;
pub mod moe_tiles_gpu;
#[cfg(feature = "cuda")]
mod tile_int_gpu;
pub mod step_gpu;
pub mod refarith;
#[cfg(test)]
pub mod routing;
pub use moe::{
    AlwaysOn, Choice, DeviceExpert, ExpertExec, ExpertPool, ExpertWeights, Gate, PlainExpert, Routing, Score, Shares, SeqLayout, route_by, route_logits, route_rows, softmax_route, SeqState,
    set_experts_only,
    coverage_route,
};
pub use packed_gemv::{
    Q4GemmOps, Q4GemvOps, Q4HeadOps, bounded_head_fits, packed_gemv_enabled, try_q4s_gemv, try_q4s_head,
};
pub use rope::{QueryTemp, Rope, Stretch, apply_rope, rope_tables, rotate_half};

/// An `RMSNorm` over `dim` at epsilon `eps` — the one constructor every
/// model's norms come from.
#[must_use]
pub fn rms_norm(dim: usize, eps: f64, device: &burn::tensor::Device) -> burn::nn::RmsNorm {
    burn::nn::RmsNormConfig::new(dim)
        .with_epsilon(eps)
        .init(device)
}

/// Hard ceiling on `past + t` everywhere a sequence position is materialized.
///
/// Nothing in the zoo has a longer trained context; a position beyond this is
/// a caller bug (e.g. a decode loop that forgot its stop condition), not a
/// workload.
pub const MAX_CONTEXT_TOKENS: usize = 131_072;

/// Debug: print a tensor's row-0 head under `MUMMU_TRACE=layer`.
pub(crate) fn trace_tensor<const D: usize>(name: &str, t: &burn::tensor::Tensor<D>) {
    if !layer_trace() {
        return;
    }
    let dims = t.dims();
    let v = t
        .clone()
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap_or_default();
    let sum: f64 = v.iter().map(|&a| f64::from(a)).sum();
    let last = dims[D - 1];
    eprintln!(
        "[layer-trace] {name}: dims={dims:?} sum={sum:.6} row0={:?} row0_tail={:?}",
        &v[..v.len().min(4)],
        &v[last.saturating_sub(3).min(v.len())..last.min(v.len())]
    );
}

/// Per-layer residual dump (`MUMMU_TRACE=layer`) — debug only.
pub(crate) fn layer_trace() -> bool {
    crate::trace::on("layer")
}
