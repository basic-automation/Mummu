//! **Onboarding**: any model into the standard blocks, one execution path.
//!
//! 1. [`ir`] — the block IR: a [`Graph`] of [`Node`]s over the canonical
//!    `nn` blocks (linear, GQA attention incl. bidirectional / output-gate,
//!    Gated `DeltaNet`, `SwiGLU`, `MoE`/expert pool, short conv, norms,
//!    embedding, head, elementwise), each with its [`Origin`] (exact /
//!    distilled / partitioned + score). `Conv1d`/`ConvT1d` and `Lstm` are
//!    recorded but not yet runnable.
//! 2. [`ingest`] — graphs from the existing per-family loaders (no second
//!    weight parse).
//! 3. [`run`] — the one runner over a graph, with per-node state (KV,
//!    `DeltaNet`, conv); a [`Graph`] is a [`crate::models::CausalLm`]
//!    (speculative rollback included).
//! 4. [`moe`] — every dense FFN converted to experts on onboarding; the
//!    expert pool is the only FFN path (keep-all exact).
//! 5. [`layers`] — every conv, transposed conv, LSTM and projection
//!    converted to experts the same way (Kokoro's layers, any model's).

pub mod bank;
pub mod diag;
pub mod ingest;
pub mod ir;
pub mod layers;
pub mod moe;
pub mod mtp;
pub mod pool;
pub mod static_step;
pub mod teacher;
pub mod run;

pub use ir::{AttnKind, Block, Graph, Head, Modality, Node, Origin, Slot, StateKind};
pub use run::{GraphCache, NodeState, PleState};

use std::path::Path;

use burn::tensor::Device;

/// A GGUF onboarded: its graph, plus the tokenizer the file carries.
pub struct Onboarded {
    pub graph: Graph,
    pub tokenizer: Option<tokenizers::Tokenizer>,
}

/// Options of [`onboard_gguf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Re-quantize float linear weights after load; `Off` (the default)
    /// keeps what the loader produced — a quantized GGUF's linears already
    /// packed ([`crate::import::load_policy`]), a float one's float.
    pub quant: crate::quant::QuantPolicy,
}

impl Default for Options {
    fn default() -> Self {
        Self { quant: crate::quant::QuantPolicy::Off }
    }
}

/// Load a GGUF through its family loader and ingest it — every dense FFN
/// converted to experts on the way ([`moe`]). Families onboarded so far:
/// qwen2, qwen3, lfm2, olmoe, qwen35, qwen35moe, qwen4exp (a split set by
/// its first shard).
///
/// # Errors
/// An unsupported architecture or a load failure.
pub fn onboard_gguf(path: &Path, device: &Device, opts: Options) -> Result<Onboarded, String> {
    crate::backend::configure_runtime();
    let f = crate::gguf::GgufFile::open(path).map_err(|e| e.to_string())?;
    let tokenizer = crate::tokenizer::tokenizer_from_gguf(&f).ok();
    let graph = match f.architecture() {
        Some("qwen2") => {
            let mut m = crate::models::qwen2::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            m.quantize_linears(opts.quant);
            ingest::qwen2(&m)
        }
        Some("qwen3") => {
            let mut m = crate::models::qwen3::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            m.quantize_linears(opts.quant);
            ingest::qwen3(&m)
        }
        Some("lfm2") => {
            let m = crate::models::lfm2::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            ingest::lfm2(&m)
        }
        Some("olmoe") => {
            // Per-expert experts at the load policy (a quantized source keeps
            // them packed), so the routed MoE reads the packed blocks.
            let policy = crate::import::load_policy(&f);
            let m = crate::models::olmoe::load_from_gguf_quantized(path, device, policy).map_err(|e| e.to_string())?.pooled();
            ingest::olmoe(&m)
        }
        Some("qwen35" | "qwen35moe") => {
            let m = crate::models::qwen35::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            ingest::qwen35(&m)
        }
        Some("qwen4exp") => {
            let m = crate::models::qwen4exp::load_from_gguf(path, device).map_err(|e| e.to_string())?;
            ingest::qwen4exp(&m)
        }
        other => return Err(format!("onboard: architecture {other:?} not onboarded yet")),
    };
    Ok(Onboarded { graph, tokenizer })
}

#[cfg(test)]
pub(crate) mod tests;
