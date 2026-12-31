//! Mummu — a from-scratch [Burn](https://burn.dev) model runner.
//!
//! One library that imports open models (LLM, embeddings, later vision),
//! quantizes them to fit, and runs them natively in Rust on whatever hardware
//! is present — CPU, one GPU, or several. All model code is generic over
//! `B: Backend`; consumers (laurelane, Nanna) pick a device at runtime and
//! keep their domain glue out of this crate.
//!
//! # App startup
//!
//! Call [`init`] once at startup with the cache directory and the models
//! the app will use (e.g. `mummu::init(Some(dir), vec![InitModel::at(pth)])`).
//! It returns at once; any per-machine tune not yet cached (thread count,
//! int8 calibration, [`auto`] knobs) runs on a background thread at idle
//! priority on the slowest cores. Later runs find the cache and do nothing.
//! A model loaded before its tune lands runs on safe defaults and switches
//! over at its next `poll_tune` (see [`models::kokoro::Kokoro::poll_tune`]);
//! nothing ever waits on the tune. Without `init`, a model's first load
//! tunes in the foreground.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]
// Burn's `fusion` feature wraps backends in deeply nested generic types.
#![recursion_limit = "512"]

// The bare `///` line under some of the `pub mod` docs below is load-bearing:
// rustdoc concatenates the outer `///` here with the module's own `//!` header,
// and without the paragraph break the merged first paragraph trips
// `clippy::too_long_first_doc_paragraph` (whose report carries no span, so it is
// a long hunt from scratch).

#[cfg(target_vendor = "apple")]
pub mod apple;
pub mod attn_config;
/// Wall-clock attribution machinery: exact Shapley values over togglable
/// components, with repeated-measure confidence intervals (SPEC 2).
///
pub mod attrib;
pub mod audio;
pub mod auto;
pub mod backend;
pub mod batch;
pub mod cache;
pub mod capture;
pub mod chat;
pub mod constrain;
pub mod decode;
pub mod diskcache;
/// Sentence embeddings over every embedder in the zoo, conventions read from
/// the checkpoint's sentence-transformers files.
///
pub mod embed;
pub mod eval;
/// Host CPU kernels: the packed-nibble Q4 GEMV at the DRAM roofline
/// (AVX-512 VNNI) and its calibration machinery (SPEC 1).
pub mod flex;
pub mod gguf;
pub mod init;
pub mod joint_opt;
pub use init::{InitHandle, InitModel, init};
/// Generated IQ-quant codebook tables (see the module header).
mod gguf_iq_grids;
pub mod disk;
pub mod capture_v2;
pub mod home;
pub mod known;
pub mod hub;
pub mod import;
pub mod ledger;
pub mod discover;
pub mod manage;
pub mod onboard;
#[cfg(feature = "onnx")]
pub mod onnx;
#[cfg(feature = "convert")]
pub mod convert;
/// Synchronous-dataflow model of the decode step: priced DAG, the maximum
/// cycle ratio, and the T* period floor (SPEC 2).
///
pub mod sdf;
pub mod source;
pub mod spec;
/// Scheduler B — per-tensor precision placement (crate `mummu-mix`).
pub use mummu_mix as mix;
pub mod models;
pub mod nn;
pub mod pack;
/// Planner introspection: the placement projection and readiness checks
/// (`plan` / `doctor`) as API, from a model's header alone.
///
pub mod plan;
pub mod persist;
pub mod trace;
pub mod prof;
/// Structured load progress — what a progress bar reads instead of scraping
/// the loader's once-per-15-seconds log line (SPEC: see the module header).
///
pub mod progress;
pub mod pytorch;
pub mod quant;
/// Retrieval-augmented generation, the model-free half: chunking, an exact
/// vector index, grounded prompts.
///
pub mod rag;
pub mod registry;
pub mod release;
/// Cross-encoder reranking with the Qwen3-Reranker family.
///
pub mod rerank;
pub mod reuse;
pub mod safetensors;
/// Scheduler A — dividing work across devices (crate `mummu-schedule`).
pub use mummu_schedule as schedule;
/// Render a checkpoint's own imported chat template (feature `jinja-template`).
///
#[cfg(feature = "jinja-template")]
pub mod template;
pub mod tier;
pub mod tok_config;
pub mod tokenizer;
pub mod tune;
pub mod vision;
pub mod vram;
