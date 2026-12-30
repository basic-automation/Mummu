//! Shared quantization helpers and `.mummu` v2 single-file zero-copy pack loader.
//!
//! Legacy v1 directory packs (`manifest.json`, zero-payload `header.gguf`,
//! `q2.bin`/`q4.bin`/`q8.bin`/`f16.bin`/`f32.bin`, `FfnPartition`) are refused
//! unconditionally. All runtime pack reads go through `mummu_format::MummuFile`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::tensor::quantization::QuantScheme;
use burn::tensor::TensorData;
use mummu_format::{FORMAT_VERSION, MummuFile, PAGE_ALIGN};

use mummu_num::trunc_i8;

use crate::quant::QuantPolicy;

/// Block width of the quantized levels (must match `QuantPolicy::scheme`).
pub const BLOCK: usize = 32;

/// Input rows per scale of the [`Precision::Q2`] level.
pub use crate::nn::packed_gemv::KBLOCK;

/// A stored precision level.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// A ternary source's own values, stored natively: 2-bit codes with
    /// one f32 scale per [`KBLOCK`] INPUT rows of each output column
    /// (burn `Q2S`, `[KBLOCK, 1]` blocks — `nn::packed_gemv::is_kblock`).
    Q2,
    Q4,
    Q8,
    F16,
    F32,
}

impl Precision {
    pub const ALL: [Self; 5] = [Self::Q2, Self::Q4, Self::Q8, Self::F16, Self::F32];

    /// The quant policy this level corresponds to (`Off` for floats).
    #[must_use]
    pub const fn policy(self) -> QuantPolicy {
        match self {
            Self::Q2 => QuantPolicy::Q2,
            Self::Q4 => QuantPolicy::Q4,
            Self::Q8 => QuantPolicy::Q8,
            Self::F16 | Self::F32 => QuantPolicy::Off,
        }
    }

    /// Parse `q2,q4,q8,f16,f32` lists (tool arguments).
    ///
    /// # Errors
    ///
    /// When an item is not one of `q2`/`ternary`, `q4`/`int4`, `q8`/`int8`, `f16`/`half`,
    /// `f32`/`float` (case-insensitive), or when the list holds no items
    /// once blanks are trimmed.
    pub fn parse_list(s: &str) -> Result<Vec<Self>, String> {
        let mut out = Vec::new();
        for item in s.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            out.push(match item.to_ascii_lowercase().as_str() {
                "q2" | "ternary" => Self::Q2,
                "q4" | "int4" => Self::Q4,
                "q8" | "int8" => Self::Q8,
                "f16" | "half" => Self::F16,
                "f32" | "float" => Self::F32,
                other => return Err(format!("unknown precision {other:?}")),
            });
        }
        if out.is_empty() {
            return Err("no precisions given".into());
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Convert to the corresponding [`mummu_format::Precision`] tier.
    #[must_use]
    pub const fn to_format(self) -> mummu_format::Precision {
        match self {
            Self::Q2 => mummu_format::Precision::Q2,
            Self::Q4 => mummu_format::Precision::Q4,
            Self::Q8 => mummu_format::Precision::Q8,
            Self::F16 => mummu_format::Precision::F16,
            Self::F32 => mummu_format::Precision::F32,
        }
    }

    /// Map a [`mummu_format::Precision`] tier to this crate's [`Precision`], if directly representable.
    #[must_use]
    pub const fn from_format(p: mummu_format::Precision) -> Option<Self> {
        match p {
            mummu_format::Precision::Q2 => Some(Self::Q2),
            mummu_format::Precision::Q4 => Some(Self::Q4),
            mummu_format::Precision::Q8 => Some(Self::Q8),
            mummu_format::Precision::F16 => Some(Self::F16),
            mummu_format::Precision::F32 => Some(Self::F32),
            mummu_format::Precision::Q5
            | mummu_format::Precision::Q6
            | mummu_format::Precision::Bf16 => None,
        }
    }
}

/// Summary metadata extracted from a `.mummu` v2 manifest.
#[derive(Debug, Clone, Default)]
pub struct Manifest {
    /// Cross-lane placeholder for `onboard::mixture::check_pack` (always `None` in v2).
    pub ffn_partition: Option<()>,
    /// Model name recorded in the `.mummu` v2 manifest.
    pub model_name: String,
    /// Container format version (always [`FORMAT_VERSION`] = 2).
    pub version: u32,
}

/// Zero-copy `mmap`-backed handle to a single-file `.mummu` v2 model.
///
/// Legacy v1 directory packs (`manifest.json` + `header.gguf` + `*.bin`) are
/// refused unconditionally.
pub struct Pack {
    /// Path to the opened `.mummu` v2 file.
    pub dir: PathBuf,
    /// Summary manifest metadata.
    pub manifest: Manifest,
    file: Arc<MummuFile>,
}

impl std::fmt::Debug for Pack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pack")
            .field("path", &self.dir)
            .field("model_name", &self.manifest.model_name)
            .field("version", &self.manifest.version)
            .finish_non_exhaustive()
    }
}

impl Pack {
    /// Open and validate a single-file `.mummu` v2 model via zero-copy `mmap`.
    ///
    /// Verifies magic (`MUMMU\0\0\0`), version `2`, 4 KiB payload alignment,
    /// SHA-256 `content_id`, and manifest invariants. Legacy v1 directory packs
    /// (`manifest.json` / `header.gguf`) are refused.
    ///
    /// # Errors
    /// Returns a clear error if `path` is a directory (legacy v1 pack), cannot
    /// be opened, is not `.mummu` v2, fails SHA-256 verification, or violates
    /// alignment/manifest invariants.
    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_dir() {
            return Err(format!(
                "'{}' is a directory: legacy v1 directory packs (manifest.json / header.gguf) are no longer supported; convert to the `.mummu` v2 single-file format instead",
                path.display()
            ));
        }
        let file = MummuFile::open(path).map_err(|e| {
            format!("cannot open `.mummu` v2 file '{}': {e}", path.display())
        })?;
        let hdr = file.header();
        if hdr.version != FORMAT_VERSION {
            return Err(format!(
                "'{}' has unsupported format version {} (expected `.mummu` v{FORMAT_VERSION})",
                path.display(),
                hdr.version
            ));
        }
        if !hdr.payload_offset.is_multiple_of(PAGE_ALIGN) {
            return Err(format!(
                "'{}' payload offset {} is not aligned to {PAGE_ALIGN} bytes",
                path.display(),
                hdr.payload_offset
            ));
        }
        file.verify_checksum().map_err(|e| {
            format!("`.mummu` v2 checksum verification failed for '{}': {e}", path.display())
        })?;
        let manifest = Manifest {
            ffn_partition: None,
            model_name: file.manifest().model_name.clone(),
            version: hdr.version,
        };
        Ok(Self {
            dir: path.to_path_buf(),
            manifest,
            file: Arc::new(file),
        })
    }

    /// Underlying zero-copy `mmap`-backed [`MummuFile`].
    #[must_use]
    pub const fn file(&self) -> &Arc<MummuFile> {
        &self.file
    }

    /// Full `.mummu` v2 [`mummu_format::Manifest`].
    #[must_use]
    pub fn format_manifest(&self) -> &mummu_format::Manifest {
        self.file.manifest()
    }

    /// Zero-copy `mmap` byte view for `name` at `precision`.
    ///
    /// # Errors
    /// Returns an error if the tensor or precision tier is missing or out of bounds.
    pub fn tensor_bytes(
        &self,
        name: &str,
        precision: mummu_format::Precision,
    ) -> Result<&[u8], String> {
        self.file
            .tensor_bytes(name, precision)
            .map_err(|e| format!("tensor '{name}' ({precision:?}) in '{}': {e}", self.dir.display()))
    }
}

// ---------------------------------------------------------------------------
// Quantizer: block-32 symmetric, the same semantics as burn's Q8S/Q4S
// min-max calibration (scale = max|block| / range_max).
// ---------------------------------------------------------------------------

/// Quantize a row-major tensor whose LAST dim is a multiple of [`BLOCK`]:
/// returns (i8 values, f32 scale per block). Blocks run along rows — a
/// block never straddles two rows.
///
/// # Panics
///
/// If `last_dim` is not a multiple of [`BLOCK`] or does not divide
/// `values.len()`, or if `precision` is a float level (only `Q4`/`Q8`
/// quantize).
#[must_use]
pub fn quantize_blocks(
    values: &[f32],
    last_dim: usize,
    precision: Precision,
) -> (Vec<i8>, Vec<f32>) {
    assert!(
        last_dim.is_multiple_of(BLOCK) && values.len().is_multiple_of(last_dim),
        "quantize_blocks: last dim {last_dim} must divide by {BLOCK} and the length"
    );
    let range_max: f32 = match precision {
        Precision::Q8 => 127.0,
        Precision::Q4 => 7.0,
        _ => panic!("quantize_blocks: {precision:?} is not a quantized level"),
    };
    let mut q = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / BLOCK);
    for block in values.as_chunks::<BLOCK>().0 {
        let alpha = block.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if alpha > 0.0 { alpha / range_max } else { 1.0 };
        scales.push(scale);
        let inv = 1.0 / scale;
        q.extend(
            block
                .iter()
                .map(|&x| trunc_i8((x * inv).round().clamp(-range_max, range_max))),
        );
    }
    (q, scales)
}

/// The exact [`Precision::Q2`] encoding of a `[rows, cols]` (`[in, out]`)
/// weight, or `None` when it has none.
///
/// Per column and per group of [`KBLOCK`] rows, the scale is the smallest
/// nonzero magnitude and every value must be that scale times a code in
/// `−2..=1` — bit for bit, no rounding.
#[must_use]
pub fn ternary_codes(values: &[f32], rows: usize, cols: usize) -> Option<(Vec<i8>, Vec<f32>)> {
    if rows == 0 || !rows.is_multiple_of(KBLOCK) || values.len() != rows * cols {
        return None;
    }
    let groups = rows / KBLOCK;
    let mut scales = vec![0.0f32; groups * cols];
    for g in 0..groups {
        let srow = &mut scales[g * cols..(g + 1) * cols];
        for r in g * KBLOCK..(g + 1) * KBLOCK {
            for (s, &v) in srow.iter_mut().zip(&values[r * cols..(r + 1) * cols]) {
                let a = v.abs();
                if a > 0.0 && (*s == 0.0 || a < *s) {
                    *s = a;
                }
            }
        }
        for s in srow.iter_mut().filter(|s| **s == 0.0) {
            *s = 1.0; // an all-zero group: any scale reproduces it
        }
    }
    let mut codes = Vec::with_capacity(values.len());
    for (i, &v) in values.iter().enumerate() {
        let d = scales[(i / cols) / KBLOCK * cols + i % cols];
        let code = (v / d).round();
        let back = code * d;
        if !v.is_finite() || !(-2.0..=1.0).contains(&code) || (back - v).abs() > 0.0 {
            return None;
        }
        codes.push(trunc_i8(code));
    }
    Some((codes, scales))
}

/// Burn's canonical quantized `TensorData` bytes for block-quantized i8/i4/i2
/// values: the values packed little-endian into u32 words (16 2-bit codes,
/// 8 nibbles or 4 bytes per word, element `j` at bits `j·bits`), then the
/// f32 block scales appended — what every backend's `q_from_data` consumes.
///
/// # Panics
///
/// If `scheme.value` is not one of `Q8S`/`Q8F`/`Q4S`/`Q4F`/`Q2S`/`Q2F` — the only
/// value types this packing is defined for.
pub fn quantized_tensor_data(
    values: &[i8],
    scales: &[f32],
    shape: impl Into<burn::tensor::Shape>,
    scheme: QuantScheme,
) -> TensorData {
    use burn::tensor::quantization::QuantValue;
    let shape: burn::tensor::Shape = shape.into();
    let bits = match scheme.value {
        QuantValue::Q8S | QuantValue::Q8F => 8,
        QuantValue::Q4S | QuantValue::Q4F => 4,
        QuantValue::Q2S | QuantValue::Q2F => 2,
        other => panic!("quantized_tensor_data: unsupported value type {other:?}"),
    };
    let per_word = 32 / bits;
    let mask = (1u32 << bits) - 1;
    let mut words: Vec<u32> = Vec::with_capacity(values.len().div_ceil(per_word) + scales.len());
    for chunk in values.chunks(per_word) {
        let mut w = 0u32;
        for (j, &v) in chunk.iter().enumerate() {
            w |= (u32::from(u8::from_ne_bytes(v.to_ne_bytes())) & mask) << (j * bits);
        }
        words.push(w);
    }
    words.extend(scales.iter().map(|s| s.to_bits()));
    TensorData::from_bytes(
        burn::tensor::Bytes::from_elems(words),
        shape,
        burn::tensor::DType::QFloat(scheme),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::SchemeExt;
    use burn::tensor::Tensor;
    use mummu_num::{f32_from_u32, f32_from_usize};

    #[test]
    fn pack_open_refuses_legacy_v1_directory_packs() {
        let err = Pack::open(&std::env::temp_dir()).expect_err("directory pack must be refused");
        assert!(err.contains("v1") && err.contains(".mummu"), "{err}");
    }

    #[test]
    fn ternary_codes_are_exact_or_refused() {
        let (rows, cols) = (2 * KBLOCK, 16);
        let scale = |r: usize, c: usize| 0.25 * f32_from_usize(1 + c + 3 * (r / KBLOCK));
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                f32_from_u32(u32::try_from((r * 7 + c * 3) % 3).expect("small")) - 1.0
            })
            .enumerate()
            .map(|(i, code)| code * scale(i / cols, i % cols))
            .collect();
        let (codes, scales) = ternary_codes(&vals, rows, cols).expect("ternary");
        assert_eq!(scales.len(), rows / KBLOCK * cols);
        let back: Vec<f32> = codes
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q) * scales[(i / cols) / KBLOCK * cols + i % cols])
            .collect();
        assert_eq!(back, vals);

        let mut off = vals.clone();
        off[5] *= 1.001;
        assert!(ternary_codes(&off, rows, cols).is_none());
        let mut plus_two = vals;
        plus_two[0] = 2.0 * scale(0, 0);
        plus_two[cols] = scale(0, 0);
        assert!(ternary_codes(&plus_two, rows, cols).is_none());
        assert!(ternary_codes(&[0.0; 64], 4, 16).is_none());
    }

    #[test]
    fn block_quantizer_roundtrips_within_half_scale() {
        let vals: Vec<f32> = (0..256u16)
            .map(|i| (f32::from(i) * 0.37).sin() * 3.0)
            .collect();
        for p in [Precision::Q8, Precision::Q4] {
            let (q, scales) = quantize_blocks(&vals, 64, p);
            assert_eq!(scales.len(), 8);
            let range_max = if p == Precision::Q8 { 127.0 } else { 7.0 };
            for (i, (&v, &qq)) in vals.iter().zip(&q).enumerate() {
                let back = f32::from(qq) * scales[i / BLOCK];
                assert!(
                    (v - back).abs() <= scales[i / BLOCK] / 2.0 + 1e-6,
                    "{p:?} elem {i}: {v} vs {back} (scale {})",
                    scales[i / BLOCK]
                );
                assert!(f32::from(qq.abs()) <= range_max);
            }
        }
    }

    #[test]
    fn precision_list_parses_and_dedups() {
        assert_eq!(
            Precision::parse_list("f32,q4,q8,q4").unwrap(),
            vec![Precision::Q4, Precision::Q8, Precision::F32]
        );
        assert!(Precision::parse_list("q3").is_err());
    }

    #[test]
    fn canonical_quantized_tensor_data_roundtrip() {
        let device = crate::backend::cpu_device();
        for (p, rows, cols) in [
            (Precision::Q8, 32, 64),
            (Precision::Q4, 32, 64),
            (Precision::Q4, 2048, 6144),
        ] {
            let n = rows * cols;
            let vals: Vec<f32> = (0..n).map(|i| (f32_from_usize(i) * 0.11).cos()).collect();
            let (q, scales) = quantize_blocks(&vals, cols, p);
            let scheme = p.policy().scheme().unwrap();
            let data = quantized_tensor_data(&q, &scales, [rows, cols], scheme);
            let t = Tensor::<2>::from_data(data, &device);
            let back = t.dequantize().into_data().try_to_vec::<f32>().unwrap();
            assert_eq!(back.len(), n, "{p:?} [{rows}, {cols}]");
            for (i, (&qq, &b)) in q.iter().zip(&back).enumerate().step_by(97) {
                let ours = f32::from(qq) * scales[i / BLOCK];
                assert!((ours - b).abs() < 1e-5, "{p:?} elem {i}: {ours} vs {b}");
            }
        }
    }
}
