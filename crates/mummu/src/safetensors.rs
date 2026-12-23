//! Safetensors header reader: where each tensor of a checkpoint is, across its
//! shards. The values are read by the loader every format shares
//! ([`crate::onboard::hf`] gives them their GGUF names).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// Largest safetensors JSON header accepted, per shard. Real headers are a
/// few hundred KB (one entry per tensor); 64 MiB is a corrupt or hostile file.
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// Largest tensor count accepted across a whole checkpoint. A 64-expert `MoE`
/// at 16 layers already declares ~3 000; 1M is a runaway index.
const MAX_TENSORS: usize = 1 << 20;

/// Largest number of shards in an index (mirrors `hub::MAX_SHARDS`).
const MAX_SHARDS: usize = 256;

/// What went wrong reading a safetensors checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum SafetensorsError {
    #[error("safetensors {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("safetensors {path}: header is not valid JSON: {reason}")]
    BadHeader { path: String, reason: String },
    #[error("safetensors {path}: {what} {count} exceeds the {bound} bound")]
    OverBound {
        path: String,
        what: &'static str,
        count: u64,
        bound: u64,
    },
    #[error("safetensors {path}: tensor '{name}': {reason}")]
    BadTensor {
        path: String,
        name: String,
        reason: String,
    },
    #[error("no safetensors checkpoint in {0} (looked for model.safetensors and *.index.json)")]
    NoCheckpoint(PathBuf),
    /// The index names a shard that is not on disk. A sibling `.part` means an
    /// interrupted download, which is worth saying out loud: the alternative is
    /// this surfacing as a bare `os error 2` from deep inside the load.
    #[error("incomplete checkpoint {dir}: index names {missing}, which is not present{hint}")]
    MissingShard {
        dir: PathBuf,
        missing: String,
        hint: &'static str,
    },
}

/// `u64` -> `usize` as an error rather than a panic.
///
/// Every caller has already bounded `value` against a file length or one of
/// the `MAX_*` ceilings, so on a 64-bit target this cannot fail — but an
/// import path is exactly where "cannot fail" should still be an `Err`
/// instead of an `.expect()`, so a 32-bit build degrades to a clean error.
fn to_usize(value: u64, path: &Path, what: &'static str) -> Result<usize, SafetensorsError> {
    debug_assert!(
        usize::try_from(value).is_ok(),
        "{what} fits usize on this target"
    );
    usize::try_from(value).map_err(|_| SafetensorsError::OverBound {
        path: path.display().to_string(),
        what,
        count: value,
        bound: usize::MAX as u64,
    })
}

/// One tensor as the on-disk header describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    /// Safetensors dtype token, verbatim (`BF16`, `F32`, `I64`, …).
    pub dtype: String,
    /// Row-major shape.
    pub shape: Vec<u64>,
    /// `[start, end)` within the shard's payload region.
    pub offsets: (u64, u64),
}

impl TensorEntry {
    /// Payload length in bytes.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        debug_assert!(
            self.offsets.1 >= self.offsets.0,
            "offsets validated on read"
        );
        self.offsets.1 - self.offsets.0
    }

    /// Elements implied by the shape (1 for a scalar — an empty shape).
    #[must_use]
    pub fn element_count(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// A parsed safetensors header: the tensor table plus where its payload starts.
#[derive(Debug)]
pub struct SafetensorsHeader {
    pub path: PathBuf,
    /// Entries in **file order** (the order payload bytes appear), which is
    /// what makes a sequential read cheap.
    pub tensors: Vec<(String, TensorEntry)>,
    /// Absolute file offset where the payload region begins.
    pub data_offset: u64,
}

impl SafetensorsHeader {
    /// Read and validate one shard's header. No payload bytes are read.
    ///
    /// # Errors
    ///
    /// [`SafetensorsError::Io`] when the file cannot be opened, stat'ed, or
    /// read through the end of its header; [`SafetensorsError::OverBound`]
    /// when the header length exceeds 64 MiB or runs past the file, or when
    /// the table declares more than 1M tensors;
    /// [`SafetensorsError::BadHeader`] when the header is not a JSON object;
    /// [`SafetensorsError::BadTensor`] for an entry that is not an object,
    /// lacks `dtype`/`shape`/`data_offsets`, names an unsupported dtype, has
    /// a non-integer dim or offset, offsets that are reversed or outside the
    /// payload, or a shape whose byte size overflows or disagrees with the
    /// offsets.
    ///
    /// # Panics
    ///
    /// Only on an internal invariant: the header was bounded against the
    /// file length just above, so the payload starts inside the file.
    pub fn open(path: &Path) -> Result<Self, SafetensorsError> {
        let io = |source: std::io::Error| SafetensorsError::Io {
            path: path.display().to_string(),
            source,
        };
        let mut file = BufReader::new(File::open(path).map_err(io)?);
        let file_len = file.get_ref().metadata().map_err(io)?.len();

        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(io)?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len > MAX_HEADER_BYTES || header_len.saturating_add(8) > file_len {
            return Err(SafetensorsError::OverBound {
                path: path.display().to_string(),
                what: "header bytes",
                count: header_len,
                bound: MAX_HEADER_BYTES.min(file_len),
            });
        }
        let mut header = vec![0u8; to_usize(header_len, path, "header bytes")?];
        file.read_exact(&mut header).map_err(io)?;

        let data_offset = 8 + header_len;
        assert!(data_offset <= file_len, "payload starts inside the file");
        let payload_len = file_len - data_offset;

        let parsed = Self::parse_header(&header, path, payload_len)?;
        Ok(Self {
            path: path.to_path_buf(),
            tensors: parsed,
            data_offset,
        })
    }

    /// Parse the JSON header into a file-ordered tensor table, validating every
    /// entry against the payload region it claims.
    fn parse_header(
        header: &[u8],
        path: &Path,
        payload_len: u64,
    ) -> Result<Vec<(String, TensorEntry)>, SafetensorsError> {
        let bad_header = |reason: String| SafetensorsError::BadHeader {
            path: path.display().to_string(),
            reason,
        };
        let json: serde_json::Value =
            serde_json::from_slice(header).map_err(|e| bad_header(e.to_string()))?;
        let object = json
            .as_object()
            .ok_or_else(|| bad_header("header is not a JSON object".into()))?;
        if object.len() > MAX_TENSORS {
            return Err(SafetensorsError::OverBound {
                path: path.display().to_string(),
                what: "tensor entries",
                count: object.len() as u64,
                bound: MAX_TENSORS as u64,
            });
        }

        let mut tensors = Vec::with_capacity(object.len());
        for (name, value) in object {
            // `__metadata__` is a free-form string map, not a tensor.
            if name == "__metadata__" {
                continue;
            }
            let bad = |reason: String| SafetensorsError::BadTensor {
                path: path.display().to_string(),
                name: name.clone(),
                reason,
            };
            let entry = value
                .as_object()
                .ok_or_else(|| bad("entry is not an object".into()))?;
            let dtype = entry
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| bad("missing 'dtype'".into()))?
                .to_string();
            let element_bytes =
                dtype_bytes(&dtype).ok_or_else(|| bad(format!("unsupported dtype '{dtype}'")))?;
            let shape: Vec<u64> = entry
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| bad("missing 'shape'".into()))?
                .iter()
                .map(|d| d.as_u64().ok_or_else(|| bad("non-integer dim".into())))
                .collect::<Result<_, _>>()?;
            let offsets = entry
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| bad("missing 'data_offsets'".into()))?;
            if offsets.len() != 2 {
                return Err(bad(format!("data_offsets has {} entries", offsets.len())));
            }
            let start = offsets[0]
                .as_u64()
                .ok_or_else(|| bad("non-integer data_offset".into()))?;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| bad("non-integer data_offset".into()))?;
            if end < start || end > payload_len {
                return Err(bad(format!(
                    "data_offsets [{start}, {end}) outside the {payload_len}-byte payload"
                )));
            }
            // Positive AND negative space: the declared shape must be exactly
            // the bytes claimed — a mismatch is a corrupt or mis-declared
            // tensor, never something to load and hope about.
            let expected = shape
                .iter()
                .try_fold(element_bytes, |acc: u64, d| acc.checked_mul(*d))
                .ok_or_else(|| bad("shape overflows u64 bytes".into()))?;
            if expected != end - start {
                return Err(bad(format!(
                    "shape {shape:?} of {dtype} implies {expected} bytes, header claims {}",
                    end - start
                )));
            }
            tensors.push((
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    offsets: (start, end),
                },
            ));
        }
        // File order (by payload offset) makes the copy pass a sequential read.
        tensors.sort_by_key(|(_, t)| t.offsets.0);
        Ok(tensors)
    }

}

/// Bytes per element for a safetensors dtype token, or `None` if unsupported.
#[must_use]
pub fn dtype_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}

/// Every safetensors shard of a checkpoint dir, in index order.
///
/// A single `model.safetensors` is the one-shard case; otherwise
/// `model.safetensors.index.json`'s weight map names the shards.
///
/// # Errors
///
/// [`SafetensorsError::NoCheckpoint`] when `dir` holds neither file;
/// [`SafetensorsError::Io`] when the index cannot be read;
/// [`SafetensorsError::BadHeader`] when the index is not JSON, has no
/// `weight_map`, or names no shards or more than 256;
/// [`SafetensorsError::MissingShard`] when a shard the index names is not
/// on disk (a `.part` sibling is called out as an interrupted download).
///
/// # Panics
///
/// Only on an internal invariant: `hub::shards_from_index` already bounds
/// the shard count to `1..=256`.
pub fn checkpoint_shards(dir: &Path) -> Result<Vec<PathBuf>, SafetensorsError> {
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let index_path = dir.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Err(SafetensorsError::NoCheckpoint(dir.to_path_buf()));
    }
    let bytes = std::fs::read(&index_path).map_err(|source| SafetensorsError::Io {
        path: index_path.display().to_string(),
        source,
    })?;
    let names = crate::hub::shards_from_index(&bytes, &index_path).map_err(|e| {
        SafetensorsError::BadHeader {
            path: index_path.display().to_string(),
            reason: e.to_string(),
        }
    })?;
    assert!(
        !names.is_empty() && names.len() <= MAX_SHARDS,
        "shards_from_index bounds the count"
    );

    // The index is a manifest, not evidence. Check every shard is actually on
    // disk HERE, so a half-fetched checkpoint is one clear error at planning
    // time rather than an `os error 2` raised after the first shards have
    // already been opened — and so callers can use this function as the
    // "is the checkpoint complete?" question it looks like.
    let paths: Vec<PathBuf> = names.into_iter().map(|n| dir.join(n)).collect();
    for path in &paths {
        if path.is_file() {
            continue;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let interrupted = path.with_file_name(format!("{name}.part")).is_file();
        return Err(SafetensorsError::MissingShard {
            dir: dir.to_path_buf(),
            missing: name.into_owned(),
            hint: if interrupted {
                " — a .part sibling is present, so the download was interrupted"
            } else {
                ""
            },
        });
    }
    debug_assert!(
        paths.iter().all(|p| p.is_file()),
        "every shard verified present before returning"
    );
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    /// Build a synthetic safetensors file: `(name, dtype, shape, bytes)`.
    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
        let mut header = String::from("{");
        let mut data: Vec<u8> = Vec::new();
        for (i, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let start = data.len();
            data.extend_from_slice(bytes);
            write!(
                header,
                "{:?}:{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
                name,
                data.len()
            )
            .expect("formatting into a String cannot fail");
        }
        header.push('}');
        let mut blob = (header.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(header.as_bytes());
        blob.extend_from_slice(&data);
        std::fs::write(path, blob).unwrap();
    }

    /// A fresh empty scratch dir under the OS temp root.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mummu_st_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One f32 tensor's little-endian bytes.
    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn header_parses_shape_dtype_and_offsets() {
        let dir = scratch("header");
        let path = dir.join("model.safetensors");
        write_st(
            &path,
            &[
                ("a", "F32", vec![2, 2], f32s(&[1.0, 2.0, 3.0, 4.0])),
                ("b", "F32", vec![3], f32s(&[5.0, 6.0, 7.0])),
            ],
        );
        let h = SafetensorsHeader::open(&path).unwrap();
        assert_eq!(h.tensors.len(), 2);
        assert_eq!(h.tensors[0].0, "a");
        assert_eq!(h.tensors[0].1.shape, vec![2, 2]);
        assert_eq!(h.tensors[0].1.byte_len(), 16);
        assert_eq!(h.tensors[0].1.element_count(), 4);
        assert_eq!(h.tensors[1].1.offsets, (16, 28));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_rejects_a_shape_that_disagrees_with_its_bytes() {
        let dir = scratch("badshape");
        let path = dir.join("model.safetensors");
        // Declares [4] f32 (16 B) but only 8 B of payload are claimed.
        let mut blob = Vec::new();
        let header = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#.to_string();
        blob.extend_from_slice(&(header.len() as u64).to_le_bytes());
        blob.extend_from_slice(header.as_bytes());
        blob.extend_from_slice(&[0u8; 8]);
        std::fs::write(&path, blob).unwrap();

        let err = SafetensorsHeader::open(&path).unwrap_err();
        assert!(
            matches!(&err, SafetensorsError::BadTensor { reason, .. }
                if reason.contains("implies 16 bytes")),
            "got {err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_rejects_an_unsupported_dtype() {
        let dir = scratch("baddtype");
        let path = dir.join("model.safetensors");
        write_st(&path, &[("a", "COMPLEX128", vec![1], vec![0u8; 16])]);
        let err = SafetensorsHeader::open(&path).unwrap_err();
        assert!(
            matches!(&err, SafetensorsError::BadTensor { reason, .. }
                if reason.contains("unsupported dtype")),
            "got {err}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shards_are_discovered_from_the_index() {
        let dir = scratch("shards");
        write_st(
            &dir.join("model-00001-of-00002.safetensors"),
            &[("e.1", "F32", vec![1], f32s(&[11.0]))],
        );
        write_st(
            &dir.join("model-00002-of-00002.safetensors"),
            &[("e.0", "F32", vec![1], f32s(&[10.0]))],
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"e.1":"model-00001-of-00002.safetensors",
                              "e.0":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let shards = checkpoint_shards(&dir).unwrap();
        assert_eq!(shards.len(), 2, "both shards discovered from the index");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_dir_with_no_checkpoint_is_a_loud_error() {
        let dir = scratch("empty");
        assert!(matches!(
            checkpoint_shards(&dir),
            Err(SafetensorsError::NoCheckpoint(_))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An index is a manifest, not evidence. A half-fetched checkpoint must
    /// fail HERE — before any shard is opened — or it surfaces as a bare
    /// `os error 2` from inside the load, and any caller using
    /// `checkpoint_shards(..).is_ok()` as "is this checkpoint complete?"
    /// silently believes an interrupted download is ready to use.
    #[test]
    fn an_index_naming_a_missing_shard_is_a_loud_error_not_a_late_os_error() {
        let dir = scratch("missing_shard");
        write_st(
            &dir.join("model-00001-of-00002.safetensors"),
            &[("e.0", "F32", vec![1], f32s(&[10.0]))],
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"e.0":"model-00001-of-00002.safetensors",
                               "e.1":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        // Shard 2 is absent entirely: named, no hint.
        match checkpoint_shards(&dir) {
            Err(SafetensorsError::MissingShard { missing, hint, .. }) => {
                assert_eq!(missing, "model-00002-of-00002.safetensors");
                assert!(
                    hint.is_empty(),
                    "no .part sibling, so no interrupted-download hint"
                );
            }
            other => panic!("expected MissingShard, got {other:?}"),
        }

        // The same shard as an interrupted download: the error says so, which
        // is the difference between "re-fetch me" and "this repo is broken".
        std::fs::write(
            dir.join("model-00002-of-00002.safetensors.part"),
            b"partial",
        )
        .unwrap();
        match checkpoint_shards(&dir) {
            Err(SafetensorsError::MissingShard { hint, .. }) => {
                assert!(
                    hint.contains("interrupted"),
                    "hint names the .part sibling: {hint:?}"
                );
            }
            other => panic!("expected MissingShard, got {other:?}"),
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dtype_bytes_covers_the_float_and_int_tokens() {
        assert_eq!(dtype_bytes("BF16"), Some(2));
        assert_eq!(dtype_bytes("F32"), Some(4));
        assert_eq!(dtype_bytes("I64"), Some(8));
        assert_eq!(dtype_bytes("BOOL"), Some(1));
        assert_eq!(dtype_bytes("NOPE"), None);
    }
}
