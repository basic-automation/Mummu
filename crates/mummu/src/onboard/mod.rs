//! **Onboarding**: any model into the standard blocks, one execution path.
//!
//! 1. [`ir`] — the block IR: a [`Graph`] of [`Node`]s over the canonical
//!    `nn` blocks (linear, GQA attention incl. bidirectional / output-gate,
//!    Gated `DeltaNet`, `SwiGLU`, `MoE`/expert pool, short conv, norms,
//!    embedding, head, elementwise), each with its [`Origin`] (exact /
//!    distilled / partitioned + score). `Conv1d`/`ConvT1d` and `Lstm` are
//!    recorded but not yet runnable.
//! 2. [`features`] — what a language model is made of, read off its header;
//!    [`build`] turns that into a graph over some [`weights`].
//!    One path for every architecture: names appear in [`arch`] alone.
//!    ([`ingest`]: the encoders whose loaders are their own.)
//! 3. [`run`] — the one runner over a graph, with per-node state (KV,
//!    `DeltaNet`, conv); a [`Graph`] is a [`crate::models::CausalLm`]
//!    (speculative rollback included).
//! 4. [`moe`] — every dense FFN converted to experts on onboarding; the
//!    expert pool is the only FFN path (keep-all exact).
//! 5. [`layers`] — every conv, transposed conv, LSTM and projection
//!    converted to experts the same way (Kokoro's layers, any model's).

pub mod arch;
pub mod bank;
pub mod build;
pub mod diag;
pub mod features;
pub mod hf;
pub mod ingest;
pub mod ir;
pub mod layers;
pub mod moe;
pub mod mtp;
pub mod place;
pub mod pool;
pub mod rehome;
pub mod source;
pub mod static_step;
pub mod teacher;
pub mod run;
pub mod weights;

pub use ir::{AttnKind, Block, Graph, Head, Modality, Node, Origin, Slot, StateKind};
pub use run::{GraphCache, NodeState, PleState};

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
}

impl Default for Options {
    fn default() -> Self {
        Self { quant: crate::quant::QuantPolicy::Off }
    }
}

/// Load the language model of a GGUF (a split set by its first shard),
/// whatever its architecture: its features are read off the header
/// ([`features`]) and built into a graph ([`build`]).
///
/// # Errors
/// A file that does not read, a header no features match (the message names
/// the tensor or key), or a weight that does not load.
pub fn onboard_gguf(path: &Path, device: &Device, opts: Options) -> Result<Onboarded, String> {
    crate::backend::configure_runtime();
    let f = GgufFile::open_sharded(path).map_err(|e| e.to_string())?;
    let x = features::Features::of(&f)?;
    let tokenizer = crate::tokenizer::tokenizer_from_gguf(&f).ok();
    // Loading maps the file; what goes to an accelerator is decided once the
    // whole graph is known ([`place`]).
    let host = crate::backend::cpu_device();
    let later = !crate::backend::is_flex(device) && crate::nn::kquant::supported(device);
    let mut graph = load(&f, &x, if later { &host } else { device }, opts)?;
    if later && let Err(e) = place::place(&mut graph, &crate::auto::file_id(path), device) {
        eprintln!("[mummu] placement: {e}; the whole model is loaded on the accelerator");
        graph = load(&f, &x, device, opts)?;
    }
    Ok(Onboarded { graph, tokenizer })
}

/// Load the language model of a Hugging Face checkpoint directory
/// (`config.json` and safetensors, sharded or not), by the same path.
///
/// # Errors
/// As [`hf::open`], then as [`onboard_gguf`].
pub fn onboard_dir(dir: &Path, device: &Device) -> Result<Graph, ImportError> {
    let f = hf::open(dir, true)?;
    let in_dir = |reason| ImportError::Parse { file: dir.to_path_buf(), reason };
    let x = features::Features::of(&f).map_err(in_dir)?;
    load(&f, &x, device, Options::default()).map_err(in_dir)
}

/// [`onboard_dir`] up to the final norm: an encoder whose hidden states are
/// pooled ([`pool`]).
///
/// # Errors
/// As [`onboard_dir`].
pub fn onboard_trunk(dir: &Path, device: &Device) -> Result<Graph, ImportError> {
    let f = hf::open(dir, false)?;
    let in_dir = |reason| ImportError::Parse { file: dir.to_path_buf(), reason };
    let x = features::Features::of(&f).map_err(in_dir)?.headless();
    load(&f, &x, device, Options::default()).map_err(in_dir)
}

/// A language model from a GGUF or a checkpoint directory.
///
/// # Errors
/// As [`onboard_gguf`] or [`onboard_dir`].
pub fn open(path: &Path, device: &Device) -> Result<Graph, String> {
    if path.is_dir() { onboard_dir(path, device).map_err(|e| e.to_string()) } else { Ok(onboard_gguf(path, device, Options::default())?.graph) }
}

fn load(f: &GgufFile, x: &features::Features, device: &Device, opts: Options) -> Result<Graph, String> {
    let mut g = build::build(x, &mut weights::FileWeights::new(f, x, device, opts.quant)?)?;
    place::place_loaded(&mut g);
    Ok(g)
}

#[cfg(test)]
pub(crate) fn load_old(f: &crate::gguf::GgufFile, path: &Path, device: &Device, opts: Options) -> Result<Graph, String> {
    Ok(match f.architecture() {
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
            let m = crate::models::olmoe::load_from_gguf(path, device).map_err(|e| e.to_string())?;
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
    })
}

#[cfg(test)]
mod compare;
#[cfg(test)]
mod loader_tests;
#[cfg(test)]
mod reference;
#[cfg(any(test, feature = "toy-models"))]
#[doc(hidden)]
pub mod toys;
#[cfg(test)]
pub(crate) mod tests;
