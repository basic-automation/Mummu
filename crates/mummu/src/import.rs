//! Weight import: checkpoint files → Burn modules, checked and loud.
//!
//! The pieces every model load shares (P3): a dtype-cast adapter (HF ships
//! bf16, which wgpu can't ingest directly), a weights-file picker
//! (**safetensors** preferred, the `PyTorch` state dict `pytorch_model.bin` as
//! the fallback for models never re-shipped as safetensors), and a
//! checked-load wrapper that **fails on missing or errored params** instead
//! of silently zero-initing — a partial load is a quietly broken model.

use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::store::{
    ModuleAdapter, ModuleSnapshot, ModuleStore, PyTorchToBurnAdapter, SafetensorsStore,
};

use crate::gguf::{GgufFile, GgufMap, GgufTensorInfo};

/// Everything that can go wrong turning files on disk into a loaded model.
#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("required file missing: {0}")]
    MissingFile(PathBuf),
    #[error("parse {file}: {reason}")]
    Parse { file: PathBuf, reason: String },
    #[error("load weights ({file}): {reason}")]
    Load { file: PathBuf, reason: String },
    #[error(
        "weight load incomplete ({file}): {applied} applied, {missing} missing, {errors} errors\n{report}"
    )]
    Incomplete {
        file: PathBuf,
        applied: usize,
        missing: usize,
        errors: usize,
        report: String,
    },
    /// A checkpoint's own metadata files disagree with each other (e.g.
    /// `tokenizer_config.json` names an EOS `config.json` does not, or a
    /// chat-template whose tool-call convention is not the one this family's
    /// byte-verified renderer speaks). A repackaging bug that a checked *weight*
    /// load cannot see; surfaced loudly at load rather than mis-stopping or
    /// mis-templating at generate time.
    #[error("inconsistent metadata ({file}): {reason}")]
    Inconsistent { file: PathBuf, reason: String },
}

/// Why a freshly-imported model failed its post-load **sanity smoke** (one
/// forward, checked for liveness).
///
/// These are the silent-broken-import failure modes a checked *load* cannot
/// see — the weights all applied, but the model does not actually compute.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SanityError {
    /// Logits contain NaN or ±Inf — the classic signature of a wrong dtype
    /// (e.g. an f16 overflow that should have been an f32 island) or corrupt
    /// weight bytes that still deserialized to the right shape.
    #[error(
        "{count} non-finite logit(s) (first at index {first_index}) — bad dtype or corrupt weights"
    )]
    NonFinite { count: usize, first_index: usize },
    /// The logits width does not equal the expected vocabulary — a config /
    /// tokenizer / checkpoint mismatch (the model and its tokenizer disagree
    /// on how many tokens exist).
    #[error("logits width {logits_len} != expected vocab {expected} — config/tokenizer mismatch")]
    WrongVocab { logits_len: usize, expected: usize },
    /// Every logit is (near-)identical — a dead forward: zero-initialized
    /// weights, or an all-masked/zeroed activation path that a checked load
    /// still reports as fully applied.
    #[error("degenerate logits (spread {spread:e} < {threshold:e}) — dead/zero-init forward")]
    Degenerate { spread: f32, threshold: f32 },
}

/// The healthy result of a [`logit_sanity`] smoke: the winning token and how
/// sharply the distribution favors it (a coarse confidence signal for logs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SanitySmoke {
    /// argmax token id.
    pub top_id: u32,
    /// The winning logit.
    pub top_logit: f32,
    /// max − min over the logits (the dynamic range; large for a live model).
    pub spread: f32,
}

/// Logits below this spread (max − min) are treated as a dead/uniform forward.
/// A live LM's first-token logits span tens; a zero-init forward spans ~0. The
/// gap is enormous, so a tiny threshold never false-positives a real model.
const DEGENERATE_SPREAD: f32 = 1e-4;

/// Post-load **sanity smoke** over one forward's logits: finite, the expected
/// width, and not degenerate.
///
/// This is *liveness*, not parity — an arbitrary user import has no
/// reference to compare against (catalog models get the P7 parity gates);
/// this only proves the model actually computes rather than silently
/// returning garbage a checked load reported as fully applied.
///
/// # Errors
///
/// [`SanityError::WrongVocab`] when `logits.len() != expected_vocab`;
/// [`SanityError::NonFinite`] when any logit is NaN or infinite;
/// [`SanityError::Degenerate`] when `max − min` is below `1e-4`.
///
/// # Panics
///
/// If `expected_vocab` is 0, or if the argmax index does not fit a `u32`
/// (a vocabulary past four billion tokens). The emptiness check after the
/// width test is an internal invariant.
pub fn logit_sanity(logits: &[f32], expected_vocab: usize) -> Result<SanitySmoke, SanityError> {
    assert!(
        expected_vocab > 0,
        "logit_sanity: expected_vocab must be positive"
    );
    if logits.len() != expected_vocab {
        return Err(SanityError::WrongVocab {
            logits_len: logits.len(),
            expected: expected_vocab,
        });
    }
    assert!(
        !logits.is_empty(),
        "logit_sanity: width matched a positive vocab"
    );

    if let Some((first_index, _)) = logits.iter().enumerate().find(|(_, l)| !l.is_finite()) {
        let count = logits.iter().filter(|l| !l.is_finite()).count();
        return Err(SanityError::NonFinite { count, first_index });
    }

    // All finite: min/max define the spread and the argmax.
    let (mut min, mut max, mut top_id) = (f32::INFINITY, f32::NEG_INFINITY, 0usize);
    for (i, &l) in logits.iter().enumerate() {
        if l < min {
            min = l;
        }
        if l > max {
            (max, top_id) = (l, i);
        }
    }
    let spread = max - min;
    if spread < DEGENERATE_SPREAD {
        return Err(SanityError::Degenerate {
            spread,
            threshold: DEGENERATE_SPREAD,
        });
    }
    debug_assert!(
        spread > 0.0 && max.is_finite(),
        "healthy smoke has positive finite spread"
    );
    Ok(SanitySmoke {
        top_id: u32::try_from(top_id).expect("a vocabulary index fits u32"),
        top_logit: max,
        spread,
    })
}

/// Cast bf16/f16/f64 float tensors to a target dtype on load. HF checkpoints
/// are commonly stored in **bf16**; `burn-store` keeps the source dtype, which
/// the wgpu backend can't ingest.
///
/// Was Mummu's own `CastFloatAdapter` until burn 0.22.0-pre.3, which ships the
/// same thing upstream — same rule (non-float and already-target tensors pass
/// through), same lazy composition onto the byte source, and it tracks the
/// store's own `PackTensor` redesign for free. Re-exported here so the ports
/// keep importing their adapters from one place.
pub use burn::store::FloatCastAdapter;

/// Load `store` (any format: safetensors, `PyTorch` state dict, …) into
/// `module`, refusing partial results.
///
/// Any missing param or per-tensor error is an [`ImportError::Incomplete`]
/// carrying the store's own readable report. Unused checkpoint tensors are
/// *allowed* (e.g. BERT's intentionally-skipped `pooler.*`) — callers that
/// care inspect the report.
///
/// # This call cannot feed the progress bar, and that is not an oversight
///
/// It is one call into burn's store and one result back: the store walks the
/// module and the checkpoint itself, with no per-tensor hook to report
/// through and no count available before it starts. So a load whose bytes
/// come through here — every `load_from_dir`, i.e. the safetensors path for
/// qwen2, qwen3, lfm2, olmoe and minilm — renders **indeterminate** rather
/// than as a percentage invented from nothing. The GGUF paths are counted,
/// because their dequant pass is ours to instrument
/// ([`GgufFile::dequant_into`](crate::gguf::GgufFile)); the safetensors
/// checkpoints this serves are also the small ones (a `model.safetensors`
/// that fits one file), where the wait being explained is seconds rather
/// than the minutes a packed 27B takes.
///
/// # Errors
///
/// [`ImportError::Load`] when the store itself fails (an unreadable or
/// malformed checkpoint file); [`ImportError::Incomplete`] when any module
/// param is missing from the checkpoint or errored while being applied.
pub fn load_checked<M, S>(
    module: &mut M,
    store: &mut S,
    weights_path: &Path,
) -> Result<(), ImportError>
where
    M: Module + ModuleSnapshot,
    S: ModuleStore,
{
    let report = module.load_from(store).map_err(|e| ImportError::Load {
        file: weights_path.to_path_buf(),
        reason: e.to_string(),
    })?;
    if !report.errors.is_empty() || !report.missing.is_empty() {
        return Err(ImportError::Incomplete {
            file: weights_path.to_path_buf(),
            applied: report.applied.len(),
            missing: report.missing.len(),
            errors: report.errors.len(),
            report: format!("{report}"),
        });
    }
    debug_assert!(
        !report.applied.is_empty(),
        "load_checked: a successful load must have applied at least one tensor"
    );
    Ok(())
}

/// [`load_checked`] over a checkpoint split across safetensors shards.
///
/// Each store is one shard, built with `allow_partial(true)`: on its own it
/// applies what it holds and reports the rest missing, which for a shard is
/// the normal case rather than an error. A param is missing from the
/// *checkpoint* only when **no** shard supplied it, so the verdict is the
/// intersection of the per-shard missing sets — the same fail-loud contract
/// as [`load_checked`], without fusing the shards into one file first (which
/// would cost the checkpoint's size again in temp space). One shard is
/// exactly [`load_checked`].
///
/// # Errors
///
/// [`ImportError::Load`] when a shard's store fails; [`ImportError::Incomplete`]
/// when any shard reports an errored param, or when some module param is
/// supplied by no shard.
///
/// # Panics
///
/// When `shards` is empty: a checkpoint has at least one weights file.
pub fn load_checked_shards<M, S>(
    module: &mut M,
    shards: Vec<(S, PathBuf)>,
) -> Result<(), ImportError>
where
    M: Module + ModuleSnapshot,
    S: ModuleStore,
{
    assert!(!shards.is_empty(), "load_checked_shards: no shards");
    if shards.len() == 1 {
        let (mut store, path) = shards.into_iter().next().expect("one shard");
        return load_checked(module, &mut store, &path);
    }
    let first = shards[0].1.clone();
    let mut applied = 0usize;
    let mut errors: Vec<String> = Vec::new();
    let mut missing: Option<std::collections::BTreeSet<String>> = None;
    for (mut store, path) in shards {
        let report = module
            .load_from(&mut store)
            .map_err(|e| ImportError::Load {
                file: path.clone(),
                reason: e.to_string(),
            })?;
        applied += report.applied.len();
        errors.extend(
            report
                .errors
                .iter()
                .map(|e| format!("{}: {e}", path.display())),
        );
        let here: std::collections::BTreeSet<String> =
            report.missing.iter().map(|(p, _)| p.clone()).collect();
        missing = Some(match missing {
            None => here,
            Some(before) => before.intersection(&here).cloned().collect(),
        });
    }
    let missing = missing.unwrap_or_default();
    if !errors.is_empty() || !missing.is_empty() {
        let mut report = String::new();
        for m in missing.iter().take(32) {
            report.push_str("missing: ");
            report.push_str(m);
            report.push('\n');
        }
        for e in errors.iter().take(32) {
            report.push_str("error: ");
            report.push_str(e);
            report.push('\n');
        }
        return Err(ImportError::Incomplete {
            file: first,
            applied,
            missing: missing.len(),
            errors: errors.len(),
            report,
        });
    }
    debug_assert!(applied > 0, "a successful sharded load applied something");
    Ok(())
}

/// Largest f32 payload [`DequantSink::Auto`] will let a dequant hold in RAM.
///
/// The in-memory sink's peak is ~2x the payload (the blob, plus the model
/// being built from it), so this ceiling is really a ~1 GiB peak — small
/// enough to be free on any machine that could run the model at all. Above
/// it, [`DequantSink::Scratch`] costs one f32 write plus an mmap read-back
/// and halves the peak; measured on Qwen2.5-1.5B (6.2 GB of f32), that trade
/// is inside the run-to-run noise of the load it is part of, so there is no
/// reason to keep paying the doubled peak for anything of real size.
pub const MAX_IN_MEMORY_DEQUANT_BYTES: u64 = 512 << 20;

/// Where a GGUF dequant's f32 payload lands on its way into a
/// [`SafetensorsStore`].
///
/// The two sinks are byte-identical by construction — `gguf::dequant_into` is
/// ONE function behind both, pinned by a unit test — so this is a resource
/// trade, never a correctness one. [`Self::Memory`] peaks at ~2x the payload
/// and needs nothing; [`Self::Scratch`] peaks at ~1x (the payload becomes
/// file-backed mmap) and needs payload-sized free disk beside the weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DequantSink {
    /// Hold the whole f32 payload in RAM and hand it to the store as bytes.
    Memory,
    /// Stream it to a scratch file beside the weights; `burn-store` mmaps
    /// that back and materializes tensors lazily, so the payload is never
    /// charged to commit.
    Scratch,
    /// Pick by payload size: [`Self::Memory`] only up to
    /// [`MAX_IN_MEMORY_DEQUANT_BYTES`], [`Self::Scratch`] above it.
    Auto,
}

impl DequantSink {
    /// Resolve [`Self::Auto`] against a payload size; the other two answer
    /// for themselves. Never returns `Auto`.
    #[must_use]
    pub fn resolve(self, total_f32_bytes: u64) -> Self {
        let picked = match self {
            Self::Auto if total_f32_bytes > MAX_IN_MEMORY_DEQUANT_BYTES => Self::Scratch,
            Self::Auto => Self::Memory,
            explicit => explicit,
        };
        debug_assert!(picked != Self::Auto, "resolve must decide");
        debug_assert!(
            picked != Self::Memory
                || total_f32_bytes <= MAX_IN_MEMORY_DEQUANT_BYTES
                || self == Self::Memory,
            "Auto never picks Memory above the ceiling"
        );
        picked
    }
}

/// Owns a scratch file for the life of one load.
///
/// The file is as large as the weights it carries (~28 GB dequantizing
/// OLMoE-1B-7B's `Q4_K_M`), so leaving one behind on a failed load would
/// quietly fill the disk over a few retries. `Drop` removes it on every exit
/// path, success or `?` — and because the store reads it lazily, the guard
/// must outlive `load_checked`, which holding it as a local does.
#[derive(Debug)]
pub struct ScratchFile {
    path: PathBuf,
}

impl ScratchFile {
    /// Placed beside the weights, so the scratch write lands on the same
    /// volume as the model rather than on a small system temp drive.
    ///
    /// The name carries a process-unique counter as well as the pid: two
    /// concurrent loads in one process must not choose the same file and
    /// interleave their writes into it.
    ///
    /// # Errors
    ///
    /// [`ImportError::Parse`] when a stale scratch file of the same name
    /// exists and cannot be removed.
    ///
    /// # Panics
    ///
    /// If `dir` is the empty path.
    pub fn new(dir: &Path) -> Result<Self, ImportError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        assert!(!dir.as_os_str().is_empty(), "scratch dir must be named");
        let path = dir.join(format!(
            "mummu-scratch-{}-{}.safetensors.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        // A leftover from a killed process must never be mistaken for ours.
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| ImportError::Parse {
                file: path.clone(),
                reason: format!("could not clear a stale scratch file: {e}"),
            })?;
        }
        Ok(Self { path })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        debug_assert!(!self.path.as_os_str().is_empty(), "scratch path is named");
        &self.path
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        // Best effort by construction: a Drop that can fail has nowhere to
        // report to, and a stranded scratch file is not worth a panic.
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The packed format a linear weight is kept in at load, from its source.
///
/// A quantized checkpoint (at most 8.5 bits per weight on average, e.g.
/// `Q4_K_M`, `Q8_0`) keeps every eligible linear weight **quantized**: each
/// tensor is dequantized on its way out of the store and re-packed at once
/// into block-32 Q8 ([`crate::quant::QuantPolicy::Q8`]), the format the packed
/// GEMV/GEMM of [`crate::nn::linear`] reads on every backend. The f32 copy
/// lives for one tensor only, so the model is never resident at f32.
///
/// Q8, not Q4: GGUF's k-quants carry per-sub-block minima and scales that a
/// symmetric block-32 Q4 cannot hold, so a Q4 re-pack rounds a second time.
/// Measured on qwen2.5-1.5B `Q4_K_M` (`examples/load-bench.rs`, prefill +
/// 16 greedy steps against the f32 dequant): Q4 agreed on 0 of 17 argmaxes
/// (max|Δlogit| 31), Q8 on 17 of 17 (max|Δlogit| 0.35). Float
/// sources stay float (nothing to keep; quantizing would only lose).
/// Embeddings, norms, biases and tiny or non-block-divisible tensors stay
/// float ([`crate::quant::QuantPolicy::eligible`]).
#[must_use]
pub fn load_policy(f: &GgufFile) -> crate::quant::QuantPolicy {
    if FLOAT_LOAD.with(std::cell::Cell::get) {
        return crate::quant::QuantPolicy::Off;
    }
    let (bits, elems) = f
        .tensors
        .iter()
        .filter(|t| t.dims.len() == 2)
        .fold((0u64, 0u64), |(b, e), t| (b + t.byte_len() * 8, e + t.element_count()));
    if elems > 0 && bits as f64 / elems as f64 <= 8.5 {
        crate::quant::QuantPolicy::Q8
    } else {
        crate::quant::QuantPolicy::Off
    }
}

/// Hand every `Linear` weight of `model` whose GGUF source is a native
/// k-quant ([`crate::nn::kquant::Kind`]) to the native kernels: the file's
/// own blocks, registered under the param's id in group `group` (the
/// weights id the precision knob is tuned under). `map` is the loader's
/// GGUF→HF name map; module paths match HF names without the `model.`
/// prefix, then through `rename` (the loader's own key remaps).
///
/// Runs on the freshly built (lazy) model BEFORE the store load: a taken
/// param is replaced by a zero-stride placeholder without ever being
/// initialized, and the returned map (module path → GGUF tensor name) is
/// what [`load_gguf`] leaves out of the dequant. `host_table` keeps the
/// token table on the host whatever `device` is. A no-op off the host or
/// inside [`with_float_load`].
pub(crate) fn nativize<M: Module>(
    model: M,
    f: &GgufFile,
    map: &dyn Fn(&GgufTensorInfo) -> Option<GgufMap>,
    rename: &dyn Fn(String) -> String,
    group: &str,
    device: &burn::tensor::Device,
    host_table: bool,
) -> (M, std::collections::HashMap<String, String>) {
    use crate::nn::kquant;
    if FLOAT_LOAD.with(std::cell::Cell::get) || !kquant::supported(device) {
        return (model, std::collections::HashMap::new());
    }
    // Module path → the tensor.
    let table: std::collections::HashMap<String, &GgufTensorInfo> = f
        .tensors
        .iter()
        .filter(|t| t.dims.len() == 2 && kquant::Kind::of(t.dtype).is_some())
        .filter_map(|t| {
            let hf = match map(t)? {
                GgufMap::Rename(n) | GgufMap::Reshape(n, _) => n,
                GgufMap::Skip => return None,
            };
            let src = hf.strip_prefix("model.").unwrap_or(&hf).to_string();
            Some((rename(src), t))
        })
        .collect();
    struct Nat<'a> {
        path: Vec<String>,
        linear: Vec<bool>,
        embedding: Vec<bool>,
        table: std::collections::HashMap<String, &'a GgufTensorInfo>,
        taken: std::collections::HashMap<String, String>,
        f: &'a GgufFile,
        group: &'a str,
        device: &'a burn::tensor::Device,
        host_table: bool,
    }
    impl burn::module::ModuleMapper for Nat<'_> {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            self.path.push(name.to_string());
            self.linear.push(container_type == "Struct:Linear");
            self.embedding.push(container_type == "Struct:Embedding");
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.pop();
            self.linear.pop();
            self.embedding.pop();
        }
        fn map_float<const D: usize>(&mut self, param: burn::module::Param<burn::tensor::Tensor<D>>) -> burn::module::Param<burn::tensor::Tensor<D>> {
            // `enter_module` names a field with its CONTAINER's type, so a
            // Linear's `weight` arrives as ("weight", "Struct:Linear").
            let under_linear = self.linear.last().copied().unwrap_or(false);
            // A token table on the host (the model's device, or asked for by
            // a loader whose untied, uncapturable model has better uses for
            // the accelerator's memory than an f32 vocabulary): gathers dequantize only the rows
            // they read, and a tied head runs the native kernels over the
            // same blocks — no f32 copy of the vocabulary is ever resident.
            // Accelerators keep the device tensor (their gathers and graph
            // capture read it there).
            let in_embedding = self.embedding.last().copied().unwrap_or(false);
            let under_embedding = in_embedding && (self.host_table || crate::backend::is_flex(self.device));
            if D != 2 || !(under_linear || in_embedding) || self.path.last().map(String::as_str) != Some("weight") {
                return param;
            }
            if in_embedding && !under_embedding {
                return self.device_table(param);
            }
            let key = self.path.join(".");
            let Some(&t) = self.table.get(&key) else { return param };
            let (inp, out) = (t.dims[0] as usize, t.dims[1] as usize);
            // The lazy shape: checking it must not initialize the param.
            let shape = param.lazy_shape();
            let want = if under_embedding { [out, inp] } else { [inp, out] };
            if shape.as_slice() != want {
                return param;
            }
            let Some(kind) = crate::nn::kquant::Kind::of(t.dtype) else { return param };
            let Ok(bytes) = self.f.tensor_mapped(&t.name) else { return param };
            let Some(w) = crate::nn::kquant::KQuantWeight::new(kind, out, inp, bytes) else { return param };
            let id = param.id;
            drop(param);
            // A table is its own group: the precision knob over the
            // linears never materializes a float vocabulary.
            let group = if under_embedding { format!("{}#embed", self.group) } else { self.group.to_string() };
            let home = if under_embedding { crate::backend::cpu_device() } else { self.device.clone() };
            let _ = crate::nn::kquant::register(id, w, &home, &group);
            self.taken.insert(key, t.name.clone());
            let ph = burn::tensor::Tensor::<D>::zeros([1; D], (&home, crate::backend::float_dtype(&home))).expand(shape);
            burn::module::Param::initialized(id, ph)
        }
    }
    impl Nat<'_> {
        /// An accelerator's token table, dequantized from the file's blocks
        /// a slice of rows at a time and uploaded as it goes: the host
        /// never holds more than one slice of f32 (the store path would
        /// hold the whole vocabulary, twice, on its way to the device).
        fn device_table<const D: usize>(&mut self, param: burn::module::Param<burn::tensor::Tensor<D>>) -> burn::module::Param<burn::tensor::Tensor<D>> {
            const SLICE_BYTES: usize = 32 << 20;
            let key = self.path.join(".");
            let Some(&t) = self.table.get(&key) else { return param };
            let (inp, out) = (t.dims[0] as usize, t.dims[1] as usize);
            if param.lazy_shape().as_slice() != [out, inp] {
                return param;
            }
            let Some(kind) = crate::nn::kquant::Kind::of(t.dtype) else { return param };
            let Ok(bytes) = self.f.tensor_mapped(&t.name) else { return param };
            let Some(w) = crate::nn::kquant::KQuantWeight::new(kind, out, inp, bytes) else { return param };
            let rows = (SLICE_BYTES / (4 * inp)).max(1);
            let dtype = crate::backend::float_dtype(self.device);
            let parts: Vec<burn::tensor::Tensor<2>> = (0..out)
                .step_by(rows)
                .map(|r0| {
                    let r1 = (r0 + rows).min(out);
                    let v = w.dequantize_rows(r0..r1);
                    burn::tensor::Tensor::<2>::from_data(burn::tensor::TensorData::new(v, [r1 - r0, inp]), (self.device, dtype))
                })
                .collect();
            w.release_resident();
            let table = burn::tensor::Tensor::cat(parts, 0).reshape(param.lazy_shape());
            let id = param.id;
            drop(param);
            self.taken.insert(key, t.name.clone());
            burn::module::Param::initialized(id, table)
        }
    }
    let mut nat = Nat { path: Vec::new(), linear: Vec::new(), embedding: Vec::new(), table, taken: std::collections::HashMap::new(), f, group, device, host_table };
    let model = model.map(&mut nat);
    (model, nat.taken)
}

/// The one GGUF load every arch shares: [`nativize`] the built (lazy)
/// model, dequantize only what the native kernels did not take
/// ([`gguf_store`]), apply the loader's key remaps (`remap`) and load,
/// failing loud ([`ImportError::Incomplete`]) on any param neither the
/// store nor the native kernels supplied.
///
/// The native linears are never expanded to f32, never written to the
/// scratch sink and never initialized: their only copy is the file's own
/// blocks.
///
/// # Errors
///
/// [`gguf_store`]'s errors; [`ImportError::Load`] when the store fails;
/// [`ImportError::Incomplete`] on a missing or errored param.
pub fn load_gguf<M>(
    model: M,
    f: &GgufFile,
    map: &dyn Fn(&GgufTensorInfo) -> Option<GgufMap>,
    rename: &dyn Fn(String) -> String,
    group: &str,
    device: &burn::tensor::Device,
    remap: impl FnOnce(SafetensorsStore) -> SafetensorsStore,
) -> Result<M, ImportError>
where
    M: Module + ModuleSnapshot,
{
    let (mut model, native) = nativize(model, f, map, rename, group, device, false);
    let skip: std::collections::HashSet<String> = native.values().cloned().collect();
    // The scratch guard (Some only when the payload went to disk) must
    // outlive the load: the store reads that file lazily.
    let (base, _scratch) = gguf_store(f, map, DequantSink::Auto, device, &skip)?;
    let mut store = remap(base);
    let mut report = model.load_from(&mut store).map_err(|e| ImportError::Load {
        file: f.path.clone(),
        reason: e.to_string(),
    })?;
    report.missing.retain(|(p, _)| !native.contains_key(p));
    if !report.errors.is_empty() || !report.missing.is_empty() {
        return Err(ImportError::Incomplete {
            file: f.path.clone(),
            applied: report.applied.len(),
            missing: report.missing.len(),
            errors: report.errors.len(),
            report: format!("{report}"),
        });
    }
    Ok(model)
}

thread_local! {
    static FLOAT_LOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Is this thread inside [`with_float_load`]?
#[must_use]
pub fn float_load() -> bool {
    FLOAT_LOAD.with(std::cell::Cell::get)
}

/// Run `f` with GGUF loads on this thread dequantizing to float (the
/// reference the kept-quantized path is compared against in parity tests
/// and benches; never a runtime setting).
pub fn with_float_load<T>(f: impl FnOnce() -> T) -> T {
    let prev = FLOAT_LOAD.with(|c| c.replace(true));
    let out = f();
    FLOAT_LOAD.with(|c| c.set(prev));
    out
}

/// Store adapter that re-packs eligible `Linear` weights into the packed
/// format of [`load_policy`] as the store materializes them (one tensor's
/// f32 at a time). Chained after the layout and dtype adapters, so it sees
/// burn's `[in, out]` weight.
#[derive(Debug, Clone)]
pub struct KeepQuantized {
    policy: crate::quant::QuantPolicy,
}

impl KeepQuantized {
    /// The adapter for a GGUF source ([`load_policy`]).
    #[must_use]
    pub fn for_source(f: &GgufFile) -> Self {
        Self { policy: load_policy(f) }
    }
}

impl ModuleAdapter for KeepQuantized {
    fn adapt(
        &self,
        tensor: burn::store::burn_pack::Tensor,
        ctx: burn::store::ModuleContext<'_>,
    ) -> burn::store::burn_pack::Tensor {
        use crate::quant::{QuantPolicy, SchemeExt};
        let precision = match self.policy {
            QuantPolicy::Q8 => crate::pack::Precision::Q8,
            QuantPolicy::Q4 => crate::pack::Precision::Q4,
            _ => return tensor,
        };
        let dims: Vec<usize> = tensor.shape.iter().copied().collect();
        if ctx.module_type() != Some("Struct:Linear")
            || !tensor.name.ends_with("weight")
            || !self.policy.eligible(&dims)
            || !matches!(tensor.dtype.is_float(), true)
        {
            return tensor;
        }
        let Some(scheme) = self.policy.scheme() else { return tensor };
        let name = tensor.name.clone();
        let shape = tensor.shape.clone();
        let cols = dims[1];
        burn::store::bridge::map_data(
            tensor,
            name,
            burn::tensor::DType::QFloat(scheme),
            shape.clone(),
            move |d| {
                let v = d.convert::<f32>().try_into_vec::<f32>().expect("float weight reads as f32");
                let (q, s) = crate::pack::quantize_blocks(&v, cols, precision);
                crate::pack::quantized_tensor_data(&q, &s, shape.clone(), scheme)
            },
        )
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Dequantize `f` to f32 safetensors and return the store every GGUF loader
/// then adds its own key remaps to, plus the scratch guard (if any) that must
/// stay alive until the load finishes.
///
/// This is the one place the four GGUF ports share: the sink choice, the
/// adapter chain, and — the part worth centralizing — taking the target float
/// dtype from `device`. Under burn 0.22 the float element type is a per-device
/// runtime setting rather than a backend type parameter, so the dtype a load
/// casts to is decided by the device the caller hands in.
///
/// # What the progress bar shows across this call
///
/// The dequant pass counts itself, per tensor, inside
/// [`GgufFile::dequant_into`] — that is the counted bar qwen2, qwen3, lfm2 and
/// olmoe get, and it is the part that reads the disk. What follows it, in the
/// caller, is burn's `load_checked` installing weights that are already
/// written out, and burn's store gives no per-tensor hook to count: it is one
/// call in and one result back. So this hands the bar back as an
/// **indeterminate** `loading` rather than leaving a finished 320/320 on
/// screen for the seconds that install takes. An honest sweep beats a bar
/// that says 100% and is not done.
///
/// # Errors
///
/// [`ImportError::Parse`] wrapping whatever the dequant reports — `map`
/// leaving a tensor unmapped, a reshape that changes the element count, a
/// rename collision, a tensor or payload over its size bound, a payload
/// that cannot be read or dequantized, or (scratch sink) a scratch file
/// that cannot be written — plus [`ScratchFile::new`]'s error when a stale
/// scratch file cannot be cleared.
///
/// # Panics
///
/// Only on internal invariants: a parsed GGUF always dequantizes to a
/// non-empty blob or payload, and [`DequantSink::resolve`] never returns
/// `Auto`.
pub fn gguf_store(
    f: &GgufFile,
    map: &dyn Fn(&GgufTensorInfo) -> Option<GgufMap>,
    sink: DequantSink,
    device: &burn::tensor::Device,
    skip: &std::collections::HashSet<String>,
) -> Result<(SafetensorsStore, Option<ScratchFile>), ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: f.path.clone(),
        reason,
    };
    // The GGUF tensors in `skip` (held natively) are left out of the
    // payload: never dequantized, never sized into the sink.
    let map = &|t: &GgufTensorInfo| if skip.contains(&t.name) { Some(GgufMap::Skip) } else { map(t) };
    let total_f32_bytes: u64 = f.tensors.iter().filter(|t| !skip.contains(&t.name)).map(|t| t.element_count() * 4).sum();
    let target_float = crate::backend::float_dtype(device);
    let adapter = PyTorchToBurnAdapter
        .chain(FloatCastAdapter::to(target_float))
        .chain(KeepQuantized::for_source(f));

    match sink.resolve(total_f32_bytes) {
        DequantSink::Memory => {
            let blob = f
                .dequant_to_safetensors(map)
                .map_err(|e| parse(e.to_string()))?;
            assert!(blob.len() > 8, "a parsed GGUF yields a non-empty blob");
            crate::progress::phase(crate::progress::Phase::Loading);
            let store = SafetensorsStore::from_bytes(Some(blob))
                .with_from_adapter(adapter)
                .allow_partial(true);
            Ok((store, None))
        }
        DequantSink::Scratch => {
            // Beside the gguf, so the scratch write lands on the volume the
            // weights already live on.
            let scratch = ScratchFile::new(f.path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new(".")))?;
            let bytes = f
                .dequant_to_safetensors_file(map, scratch.path())
                .map_err(|e| parse(e.to_string()))?;
            assert!(bytes > 0, "a parsed GGUF yields a non-empty payload");
            crate::progress::phase(crate::progress::Phase::Loading);
            let store = SafetensorsStore::from_file(scratch.path().to_path_buf())
                .with_from_adapter(adapter)
                .allow_partial(true);
            Ok((store, Some(scratch)))
        }
        DequantSink::Auto => unreachable!("resolve never returns Auto"),
    }
}

/// `dir/file`, or [`ImportError::MissingFile`] if absent.
///
/// # Errors
///
/// [`ImportError::MissingFile`] when `dir/file` is not a regular file.
///
/// # Panics
///
/// If `file` is empty.
pub fn required_file(dir: &Path, file: &str) -> Result<PathBuf, ImportError> {
    assert!(!file.is_empty(), "required_file: empty file name");
    let path = dir.join(file);
    if path.is_file() {
        Ok(path)
    } else {
        Err(ImportError::MissingFile(path))
    }
}

/// The weights checkpoint found in a model dir.
#[derive(Debug, Clone)]
pub enum WeightsFile {
    /// `model.safetensors` — the primary format.
    Safetensors(PathBuf),
    /// `pytorch_model.bin` — the `PyTorch` state dict older checkpoints ship.
    PytorchBin(PathBuf),
}

/// Pick the weights file in `dir`: `model.safetensors` when present, else
/// `pytorch_model.bin`. Reports the *safetensors* name when neither exists
/// (it's the file a fresh download would produce).
///
/// # Errors
///
/// [`ImportError::MissingFile`] (naming `model.safetensors`) when neither
/// file exists in `dir`.
pub fn weights_file(dir: &Path) -> Result<WeightsFile, ImportError> {
    let safetensors = dir.join("model.safetensors");
    if safetensors.is_file() {
        return Ok(WeightsFile::Safetensors(safetensors));
    }
    let bin = dir.join("pytorch_model.bin");
    if bin.is_file() {
        return Ok(WeightsFile::PytorchBin(bin));
    }
    Err(ImportError::MissingFile(safetensors))
}

// ---- Shared GGUF loader helpers (every GGUF-loading model) ----

/// Build a device tensor from row-major f32 `values` of `shape`, cast to the
/// backend float dtype.
pub(crate) fn device_tensor<const D: usize>(
    values: Vec<f32>,
    shape: [usize; D],
    device: &burn::tensor::Device,
) -> burn::tensor::Tensor<D> {
    let dtype = crate::backend::float_dtype(device);
    burn::tensor::Tensor::from_data(burn::tensor::TensorData::new(values, shape), (device, dtype))
}

/// A 2-D **linear weight**: GGUF row-major is `[out, in]`, burn's `Linear`
/// wants `[in, out]` — transpose on device, then quantize when the policy
/// takes it.
pub(crate) fn linear_weight(
    values: Vec<f32>,
    shape: &[usize],
    policy: crate::quant::QuantPolicy,
    device: &burn::tensor::Device,
) -> Result<burn::tensor::Tensor<2>, String> {
    let &[out, inp] = shape else {
        return Err(format!("linear weight must be 2-D, got {shape:?}"));
    };
    Ok(packed_or_float(&values, out, inp, policy, device))
}

/// A GGUF-layout `[out, in]` weight as burn's `[in, out]`: packed at
/// `policy` when eligible — transposed and block-quantized on the host
/// (the same quantizer as [`KeepQuantized`]; no f32 copy on the device) —
/// else float.
pub(crate) fn packed_or_float(
    values: &[f32],
    out: usize,
    inp: usize,
    policy: crate::quant::QuantPolicy,
    device: &burn::tensor::Device,
) -> burn::tensor::Tensor<2> {
    use crate::quant::SchemeExt;
    let precision = match policy {
        crate::quant::QuantPolicy::Q8 => Some(crate::pack::Precision::Q8),
        crate::quant::QuantPolicy::Q4 => Some(crate::pack::Precision::Q4),
        _ => None,
    };
    match (precision, policy.scheme()) {
        (Some(p), Some(scheme)) if policy.eligible(&[inp, out]) => {
            let mut t = vec![0f32; values.len()];
            for (o, row) in values.chunks_exact(inp).enumerate() {
                for (i, v) in row.iter().enumerate() {
                    t[i * out + o] = *v;
                }
            }
            let (q, sc) = crate::pack::quantize_blocks(&t, out, p);
            let data = crate::pack::quantized_tensor_data(&q, &sc, [inp, out], scheme);
            burn::tensor::Tensor::from_data(data, (device, burn::tensor::DType::QFloat(scheme)))
        }
        _ => device_tensor::<2>(values.to_vec(), [out, inp], device).swap_dims(0, 1),
    }
}


#[cfg(test)]
mod tests {
    use super::{DequantSink, MAX_IN_MEMORY_DEQUANT_BYTES, ScratchFile};

    #[test]
    fn auto_picks_the_scratch_sink_exactly_above_the_ceiling() {
        // The boundary is the whole point: `Auto` must never leave a payload
        // in RAM whose 2x peak is what this ceiling exists to cap.
        assert_eq!(DequantSink::Auto.resolve(0), DequantSink::Memory);
        assert_eq!(
            DequantSink::Auto.resolve(MAX_IN_MEMORY_DEQUANT_BYTES),
            DequantSink::Memory
        );
        assert_eq!(
            DequantSink::Auto.resolve(MAX_IN_MEMORY_DEQUANT_BYTES + 1),
            DequantSink::Scratch
        );
        // An explicit choice is honoured in BOTH directions, including the
        // one `Auto` would never make — the A/B that set the ceiling needs it.
        assert_eq!(DequantSink::Memory.resolve(u64::MAX), DequantSink::Memory);
        assert_eq!(DequantSink::Scratch.resolve(0), DequantSink::Scratch);
    }

    #[test]
    fn scratch_files_are_unique_per_instance_and_deleted_on_drop() {
        let dir = std::env::temp_dir().join("mummu-scratch-tests");
        std::fs::create_dir_all(&dir).expect("temp dir");

        let a = ScratchFile::new(&dir).expect("names a scratch file");
        let b = ScratchFile::new(&dir).expect("names a second one");
        assert_ne!(
            a.path(),
            b.path(),
            "two live loads must not share one scratch file"
        );

        let path = a.path().to_path_buf();
        std::fs::write(&path, b"payload").expect("writes");
        assert!(path.is_file());
        drop(a);
        assert!(!path.exists(), "Drop removes the scratch file");

        // And a stale file at the same name is cleared, not adopted: write
        // one at b's path, then re-create a guard for it.
        let stale = b.path().to_path_buf();
        std::fs::write(&stale, b"stale").expect("writes");
        drop(b);
        assert!(!stale.exists());
    }

    use super::*;
    use burn::tensor::DType;

    #[test]
    fn required_file_finds_present_and_rejects_absent() {
        let dir = std::env::temp_dir().join("mummu_import_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert!(required_file(&dir, "config.json").is_ok());
        let err = required_file(&dir, "nope.bin").unwrap_err();
        assert!(matches!(err, ImportError::MissingFile(_)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[should_panic(expected = "float dtype")]
    fn cast_adapter_rejects_non_float_target() {
        let _ = FloatCastAdapter::to(DType::I32);
    }

    #[test]
    fn logit_sanity_accepts_a_live_distribution() {
        let logits = [0.1, 2.5, -1.0, 9.0, 0.3];
        let smoke = logit_sanity(&logits, 5).expect("live logits pass");
        assert_eq!(smoke.top_id, 3);
        assert_eq!(smoke.top_logit, 9.0);
        assert!(
            (smoke.spread - 10.0).abs() < 1e-6,
            "spread = max-min = 9-(-1)"
        );
    }

    #[test]
    fn logit_sanity_catches_non_finite() {
        let nan = [1.0, f32::NAN, 3.0, 2.0];
        assert_eq!(
            logit_sanity(&nan, 4),
            Err(SanityError::NonFinite {
                count: 1,
                first_index: 1
            })
        );
        let inf = [f32::INFINITY, 0.0, f32::NEG_INFINITY];
        assert_eq!(
            logit_sanity(&inf, 3),
            Err(SanityError::NonFinite {
                count: 2,
                first_index: 0
            })
        );
    }

    #[test]
    fn logit_sanity_catches_wrong_vocab() {
        // The finiteness check must not run before the width check — a short
        // vector is a mismatch, reported as such (not an index panic).
        assert_eq!(
            logit_sanity(&[1.0, 2.0, 3.0], 4),
            Err(SanityError::WrongVocab {
                logits_len: 3,
                expected: 4
            })
        );
    }

    #[test]
    fn logit_sanity_catches_degenerate_forward() {
        // Zero-init / dead forward: all (near-)equal.
        let flat = [0.5f32; 8];
        assert!(matches!(
            logit_sanity(&flat, 8),
            Err(SanityError::Degenerate { .. })
        ));
        // A spread just above the threshold is live.
        let mut live = [0.0f32; 8];
        live[7] = 1e-3;
        assert!(logit_sanity(&live, 8).is_ok());
    }

    #[test]
    #[should_panic(expected = "expected_vocab must be positive")]
    fn logit_sanity_rejects_zero_vocab() {
        let _ = logit_sanity(&[], 0);
    }

    #[test]
    fn weights_file_prefers_safetensors_falls_back_to_pytorch() {
        let dir = std::env::temp_dir().join("mummu_weights_file_test");
        std::fs::create_dir_all(&dir).unwrap();
        // Neither present: missing, reported by the safetensors name.
        assert!(matches!(
            weights_file(&dir),
            Err(ImportError::MissingFile(p)) if p.ends_with("model.safetensors")
        ));
        // Only the state dict: the PyTorch path.
        std::fs::write(dir.join("pytorch_model.bin"), b"pt").unwrap();
        assert!(matches!(weights_file(&dir), Ok(WeightsFile::PytorchBin(_))));
        // Both: safetensors wins.
        std::fs::write(dir.join("model.safetensors"), b"st").unwrap();
        assert!(matches!(
            weights_file(&dir),
            Ok(WeightsFile::Safetensors(_))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
