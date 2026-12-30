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
pub mod voice;
pub mod run;
pub mod watch;
pub mod weights;

pub(crate) use mixture::{check_hits, check_pack, named_pack};
pub(crate) use ir::Block;
pub use ir::Graph;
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
    let graph = placed(&f, &x, &crate::auto::file_id(path), device, opts)?;
    Ok(Onboarded { graph, tokenizer })
}

/// The model `x` describes, placed like a chat model whatever it is for:
/// loaded at home on the host, then [`place::place`] decides what of it an
/// accelerator holds — trunk parts and expert rows alike — and can move it
/// later ([`place::limit`], [`place::after_request`]). A retrieval trunk, a
/// checkpoint directory and each half of an encoder-decoder go through
/// here too (scheduler stage 4), so none of them is whole on one device by
/// construction. `id` is the weights' ([`crate::auto::file_id`]), what the
/// placement's saved rates are keyed by. A graph placement cannot move
/// (a positional table, a conv stack) loads whole on `device`, as before.
fn placed(f: &GgufFile, x: &features::Features, id: &str, device: &Device, opts: Options) -> Result<Graph, String> {
    // Loading maps the file; what goes to an accelerator is decided once the
    // whole graph is known ([`place`]).
    let host = crate::backend::cpu_device();
    let later = !crate::backend::is_flex(device) && crate::nn::kquant::supported(device);
    let mut graph = load(f, x, if later { &host } else { device }, opts)?;
    if later && let Err(e) = place::place(&mut graph, id, device) {
        eprintln!("[mummu] placement: {e}; the whole model is loaded on the accelerator");
        graph = load(f, x, device, opts)?;
    }
    Ok(graph)
}

/// The weights' id of a checkpoint directory: its first safetensors shard,
/// or its `config.json` when it has none — the retrieval tune's rule, so a
/// model's placement and its tune are keyed by the same weights.
fn id_of_dir(dir: &Path) -> String {
    let first = std::fs::read_dir(dir)
        .ok()
        .and_then(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).min())
        .unwrap_or_else(|| dir.join("config.json"));
    crate::auto::file_id(&first)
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
    placed(&f, &x, &id_of_dir(dir), device, Options::default()).map_err(in_dir)
}

/// [`onboard_dir`] up to the final norm: an encoder whose hidden states are
/// pooled ([`pool`]).
///
/// # Errors
/// As [`onboard_dir`].
pub fn onboard_trunk(dir: &Path, device: &Device) -> Result<Graph, ImportError> {
    trunk_of(&hf::open(dir, false)?, &id_of_dir(dir), device).map_err(|reason| ImportError::Parse { file: dir.to_path_buf(), reason })
}

/// The trunk in an open file, placed as [`placed`] places any graph; `id`
/// is the weights' ([`crate::auto::file_id`] of the file it came from).
pub(crate) fn trunk_of(f: &GgufFile, id: &str, device: &Device) -> Result<Graph, String> {
    placed(f, &features::Features::of(f)?.headless(), id, device, Options::default())
}

/// The encoder and the decoder of a checkpoint directory that holds both.
///
/// # Errors
/// As [`onboard_dir`], or a checkpoint of one half.
pub fn onboard_pair(dir: &Path, device: &Device) -> Result<(Graph, Graph), ImportError> {
    let f = hf::open(dir, false)?;
    pair_of(&f, &id_of_dir(dir), device).map_err(|reason| ImportError::Parse { file: dir.to_path_buf(), reason })
}

/// The encoder and the decoder of a GGUF that holds both, its tensors named
/// as [`hf::open`] names a checkpoint's (`enc.blk.0.…`, `dec.token_embd.weight`)
/// and its keys `{arch}.encoder.…` and `{arch}.decoder.…` ([`parts`]).
///
/// # Errors
/// A file that does not read, then as [`onboard_pair`].
pub fn onboard_pair_gguf(path: &Path, device: &Device) -> Result<(Graph, Graph), String> {
    crate::backend::configure_runtime();
    pair_of(&GgufFile::open_sharded(path).map_err(|e| e.to_string())?, &crate::auto::file_id(path), device)
}

/// Both halves of `f`, each held to the one check and placed like any
/// model; the second half is placed against the room the first left.
fn pair_of(f: &GgufFile, id: &str, device: &Device) -> Result<(Graph, Graph), String> {
    let part = |h: parts::Half, half: &str| -> Result<Graph, String> {
        let f = parts::half(f, h)?;
        placed(&f, &features::Features::of(&f)?, &format!("{id}-{half}"), device, Options::default())
    };
    Ok((part(parts::Half::Encoder, "enc")?, part(parts::Half::Decoder, "dec")?))
}

/// A language model from a GGUF or a checkpoint directory.
///
/// # Errors
/// As [`onboard_gguf`] or [`onboard_dir`].
pub fn open(path: &Path, device: &Device) -> Result<Graph, String> {
    if path.is_dir() { onboard_dir(path, device).map_err(|e| e.to_string()) } else { Ok(onboard_gguf(path, device, Options::default())?.graph) }
}

/// The model `x` describes, over the weights of `f`.
pub(crate) fn load(f: &GgufFile, x: &features::Features, device: &Device, opts: Options) -> Result<Graph, String> {
    let mut g = build::build(x, &mut weights::FileWeights::new(f, x, device, opts.quant, opts.keep_half)?)?;
    place::place_loaded(&mut g);
    Ok(g)
}

#[cfg(test)]
mod graph_tests;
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
