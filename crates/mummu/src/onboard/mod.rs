//! **Onboarding**: any model into the standard blocks, one execution path.
//!
//! 1. [`ir`] — the block IR: a [`Graph`] of [`Node`]s over the canonical
//!    `nn` blocks (linear, GQA attention incl. bidirectional / output-gate,
//!    Gated `DeltaNet`, `SwiGLU`, `MoE`/expert pool, short conv, norms,
//!    embedding, head, elementwise), each with its origin.
//! 2. [`features`] — what a language model is made of, read off its header;
//!    [`build`] turns that into a graph over some [`weights`].
//!    One path for every architecture: names appear in [`arch`] alone. An
//!    encoder-decoder is two of them ([`parts`]).
//! 3. [`run`] — the one runner over a graph, with per-node state (KV,
//!    `DeltaNet`, conv); a [`Graph`] is a [`crate::models::CausalLm`]
//!    (speculative rollback included).
//! 4. [`moe`] — the expert pool is the only feed-forward path. Only mixtures
//!    of experts are run: [`mixture`] refuses every other model.
//! 5. [`layers`] — every conv, transposed conv, LSTM and projection
//!    converted to experts the same way (Kokoro's layers, any model's).

pub mod arch;
pub mod bank;
pub mod build;
pub mod cold_experts;
pub mod diag;
pub mod features;
#[cfg(feature = "convert")]
pub mod finetune;
pub mod fires;
pub mod gptq;
pub mod hf;
pub(crate) mod ir;
pub mod knobs;
pub mod layers;
pub mod lora;
pub mod moe;
mod mixture;
pub mod mtp;
pub mod parts;
mod pieces;
pub mod place;
pub mod pool;
pub mod rehome;
pub mod skip_load;
pub mod skip_auto;
pub mod skip_drop;
pub mod skip_switch;
pub mod skip;
pub mod skip_cut;
pub mod skip_down;
pub mod source;
pub mod speech;
pub mod skip_file;
pub mod skip_correct;
pub mod skip_experts;
pub mod spline;
pub mod static_step;
pub mod styled;
pub mod teacher;
pub mod v2;
pub mod voice;
pub mod run;
pub mod watch;
pub mod weights;

pub(crate) use mixture::check_hits;
pub(crate) use ir::Block;
pub use ir::Graph;
pub use run::{GraphCache, NodeState, PleState};
pub use v2::{
    ExpertBank, ExpertSlot, ExpertTensorView, V2Graph, V2Lookup, V2Norm, V2Pair, V2SubMoE,
    ZeroCopySlice, open_mummu, open_mummu_pair,
};

use std::path::Path;

use burn::tensor::Device;

use crate::gguf::GgufFile;
use crate::import::ImportError;

/// A GGUF onboarded: its graph, plus the tokenizer the file carries.
pub struct Onboarded {
    pub graph: Graph,
    pub tokenizer: Option<tokenizers::Tokenizer>,
}

/// Options of [`onboard_gguf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Pack every projection worth packing again at this level instead of
    /// keeping the file's own form (`Off`, the default).
    pub quant: crate::quant::QuantPolicy,
    /// Keep a matrix the file stores in half precision (f16/bf16) in half
    /// precision on the device, widened only when a product uses it
    /// ([`crate::nn::project`]), instead of widening it at load. For the
    /// image tower, whose matrices are most of its card memory and which
    /// no placement, recording or race reads as floats.
    pub keep_half: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { quant: crate::quant::QuantPolicy::Off, keep_half: false }
    }
}

/// Direct GGUF runtime loading has been removed (Phase 1, zero backward
/// compatibility). Convert models to `.mummu` v2 single-file format first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn onboard_gguf(path: &Path, _device: &Device, _opts: Options) -> Result<Onboarded, String> {
    Err(format!(
        "direct GGUF runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
        path.display()
    ))
}

/// Direct safetensors / PyTorch checkpoint directory runtime loading has been
/// removed (Phase 1, zero backward compatibility). Source-format readers remain
/// available strictly to `crate::convert::*` importers.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn onboard_dir(dir: &Path, _device: &Device) -> Result<Graph, ImportError> {
    Err(ImportError::Parse {
        file: dir.to_path_buf(),
        reason: "direct safetensors/PyTorch directory runtime loading is removed; convert the model to `.mummu` v2 single-file format first".into(),
    })
}

/// Direct safetensors / PyTorch checkpoint directory trunk runtime loading has
/// been removed; convert to `.mummu` v2 first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn onboard_trunk(dir: &Path, _device: &Device) -> Result<Graph, ImportError> {
    Err(ImportError::Parse {
        file: dir.to_path_buf(),
        reason: "direct safetensors/PyTorch directory runtime loading is removed; convert the model to `.mummu` v2 single-file format first".into(),
    })
}

/// Direct GGUF trunk runtime loading has been removed; convert to `.mummu` v2
/// first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub(crate) fn trunk_of(f: &GgufFile, _id: &str, _device: &Device) -> Result<Graph, String> {
    Err(format!(
        "direct GGUF runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
        f.path.display()
    ))
}

/// Direct safetensors / PyTorch encoder-decoder runtime loading has been
/// removed; convert to `.mummu` v2 first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn onboard_pair(dir: &Path, _device: &Device) -> Result<(Graph, Graph), ImportError> {
    Err(ImportError::Parse {
        file: dir.to_path_buf(),
        reason: "direct safetensors/PyTorch encoder-decoder runtime loading is removed; convert the model to `.mummu` v2 single-file format first".into(),
    })
}

/// Direct GGUF encoder-decoder runtime loading has been removed; convert to
/// `.mummu` v2 first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn onboard_pair_gguf(path: &Path, _device: &Device) -> Result<(Graph, Graph), String> {
    Err(format!(
        "direct GGUF runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
        path.display()
    ))
}

/// Direct GGUF / checkpoint directory runtime loading has been removed;
/// convert to `.mummu` v2 first.
///
/// # Errors
/// Always returns an error directing callers to convert to `.mummu` v2.
pub fn open(path: &Path, _device: &Device) -> Result<Graph, String> {
    Err(format!(
        "direct runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
        path.display()
    ))
}

/// The model `x` describes, over the weights of `f`.
pub(crate) fn load(f: &GgufFile, x: &features::Features, device: &Device, opts: Options) -> Result<Graph, String> {
    let mut g = build::build(x, &mut weights::FileWeights::new(f, x, device, opts.quant, opts.keep_half)?)?;
    place::place_loaded(&mut g);
    Ok(g)
}

#[cfg(test)]
mod graph_tests;
pub mod elastic_v2;
pub mod split_v2;
pub mod unified_cache;
#[cfg(test)]
mod loader_tests;
#[cfg(test)]
mod packed_tests;
#[cfg(any(test, feature = "convert"))]
pub(crate) mod reference;
#[cfg(any(test, feature = "toy-models"))]
#[doc(hidden)]
pub mod toys;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod voice_tests;
