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
use burn::store::{ModuleSnapshot, ModuleStore};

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

// ---- Values onto a device ----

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
