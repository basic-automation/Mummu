//! The `.mummu` pack — mummu's own multi-precision model artifact (P9
//! stage 3).
//!
//! Import converts a source checkpoint **once** into a directory
//! holding every tensor at every stored precision, so any device can pull
//! exactly the tensors and the precision it runs best — per `MoE` **expert** —
//! without re-importing, and the planner can re-tier at will.
//!
//! Layout of `<model>.mummu/`:
//!
//! - `manifest.json` — version, source, per-tensor entries: pack name,
//!   role, stored shape, and per-precision `{values, scales}` byte ranges.
//! - `header.gguf` — the source GGUF's header bytes (metadata + tensor table,
//!   no payload): `GgufFile::open` parses it, so every config / tokenizer
//!   reader the GGUF path already has works on a pack unchanged.
//! - `q2.bin`, `q4.bin`, `q8.bin`, `f16.bin`, `f32.bin` — one blob per
//!   stored precision; each tensor's bytes are contiguous within it.
//!   `q2.bin` exists only for ternary sources (see [`Precision::Q2`]).
//!
//! Stored precisions stop at f32: weights born bf16/Q4 carry no more
//! information, so f64 is a *compute* option derived from f32 where a
//! backend supports it, not a storage level. Quantized levels use block-32
//! symmetric scales (burn's `Q8S`/`Q4S` semantics) in **burn's canonical
//! quantized `TensorData` layout** (`TensorData::quantized`), which every
//! backend ingests via `q_from_data` — loading is a copy, never a
//! re-quantization. Linear weights are stored already transposed to burn's
//! `[in, out]`; expert banks are split into per-expert members on import.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use burn::tensor::quantization::QuantScheme;
use burn::tensor::{Device, Tensor, TensorData};

use mummu_num::trunc_i8;

use crate::gguf::{GgufFile, GgufTensorInfo};
use crate::quant::QuantPolicy;
use crate::source::SourceId;
// `scheme()` is an extension trait: the ladder lives in `mummu-mix`, which
// has no burn dependency, so the burn binding is bolted on here.
use crate::quant::SchemeExt;

/// Pack format version (bump on any incompatible manifest/blob change).
pub const PACK_VERSION: u32 = 1;
/// Block width of the quantized levels (must match `QuantPolicy::scheme`).
pub const BLOCK: usize = 32;

/// A stored precision level.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// A ternary source's own values, stored natively: 2-bit codes with
    /// one f32 scale per [`KBLOCK`] INPUT rows of each output column
    /// (burn `Q2S`, `[KBLOCK, 1]` blocks — `nn::packed_gemv::is_kblock`).
    /// Exact, not a re-quantization: written only when every weight of a
    /// projection is its group's scale times −2..1, which a ternary
    /// checkpoint (Bonsai's `PQ2_0`/`PTQ1_0`) always is. Unlike the other
    /// integer levels its blocks run along the INPUT axis — the source's
    /// own groups — so it cannot be column-sliced at [`BLOCK`] granularity.
    Q2,
    Q4,
    Q8,
    F16,
    F32,
}

/// Input rows per scale of the [`Precision::Q2`] level.
pub use crate::nn::packed_gemv::KBLOCK;

impl Precision {
    pub const ALL: [Self; 5] = [Self::Q2, Self::Q4, Self::Q8, Self::F16, Self::F32];

    /// Blob file name inside the pack.
    #[must_use]
    pub const fn blob_name(self) -> &'static str {
        match self {
            Self::Q2 => "q2.bin",
            Self::Q4 => "q4.bin",
            Self::Q8 => "q8.bin",
            Self::F16 => "f16.bin",
            Self::F32 => "f32.bin",
        }
    }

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
}

/// What a tensor is to the model — what the loaders need to place it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Role {
    /// A 2-D projection weight, stored `[in, out]` (burn Linear layout).
    Linear,
    /// The token embedding, stored `[vocab, hidden]`; never quantized.
    Embedding,
    /// A 1-D vector (norm gamma, bias, per-head scalars).
    Vector,
    /// A depthwise conv kernel `[channels, 1, k]`.
    Conv,
    /// One member of a split `MoE` expert bank, stored `[in, out]`.
    Expert {
        layer: usize,
        index: usize,
        proj: String,
    },
}

/// Where one precision of one tensor lives inside its blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Blob {
    pub values_offset: u64,
    pub values_len: u64,
    /// Zero-length for float levels.
    pub scales_offset: u64,
    pub scales_len: u64,
}

/// One tensor in the pack.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TensorEntry {
    /// The pack name — the source tensor name, with `/e{index}` appended for
    /// split expert members. Loaders map it to their module paths.
    pub name: String,
    pub role: Role,
    /// Row-major shape AS STORED (linears already `[in, out]`).
    pub shape: Vec<usize>,
    pub precisions: BTreeMap<Precision, Blob>,
}

/// The pack manifest.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub source_file: String,
    pub source_bytes: u64,
    /// The file it was made from. Absent on packs from before it was kept
    /// (see [`find`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceId>,
    pub architecture: String,
    pub precisions: Vec<Precision>,
    pub tensors: Vec<TensorEntry>,
    /// P9 stage 3(c): the dense FFNs partitioned into neuron clusters (see
    /// `crate::partition`). Absent on packs imported before partitioning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn_partition: Option<FfnPartition>,
}

/// One contiguous cluster of a (permuted) FFN intermediate dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ClusterSpan {
    pub start: usize,
    pub len: usize,
}

/// One measured point of the skip trade-off: at energy threshold `tau`,
/// how far the skipped model strays from the exact one.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SkipPoint {
    pub tau: f32,
    /// Max |Δ log-prob| over the vocabulary at the measured positions.
    pub max_delta_logprob: f32,
    /// Fraction of measured positions whose argmax was unchanged.
    pub argmax_agreement: f32,
    /// Mean fraction of clusters actually computed.
    pub kept_fraction: f32,
}

/// The FFN partition of a dense model: per layer, the cluster spans of the
/// permuted intermediate dim and the three entry names; plus, once
/// calibrated, a hotness prior per cluster and the skip table.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct FfnPartition {
    pub layers: Vec<Vec<ClusterSpan>>,
    /// `[gate, up, down]` pack names per layer.
    pub names: Vec<[String; 3]>,
    /// Per-layer, per-cluster activation energy share from calibration
    /// (empty until `pack-calibrate` ran).
    #[serde(default)]
    pub hotness: Vec<Vec<f32>>,
    /// Measured skip trade-off (empty until calibrated) — the planner may
    /// only pick a `tau` that appears here.
    #[serde(default)]
    pub skip_table: Vec<SkipPoint>,
}

/// How the importer should treat one source tensor.
#[derive(Debug, Clone)]
pub enum ImportAction {
    /// Drop it (e.g. NextN/MTP blocks).
    Skip,
    /// A 2-D linear weight: transpose GGUF's `[out, in]` to `[in, out]`.
    Linear,
    /// The embedding table: keep `[vocab, hidden]`, float only.
    Embedding,
    /// A 1-D vector: float only.
    Vector,
    /// A squeezed depthwise conv kernel `[k, channels]` → `[channels, 1, k]`.
    Conv,
    /// A fused expert bank `[experts, out, in]`: split into members, each
    /// stored `[in, out]` as `Role::Expert`.
    ExpertBank { layer: usize, proj: String },
}

// ---------------------------------------------------------------------------
// Quantizer: block-32 symmetric, the same semantics as burn's Q8S/Q4S
// min-max calibration (scale = max|block| / range_max). These values + scales
// ARE the model at that level; burn reconstructs tensors from them verbatim.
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

/// Pack i8 values holding 4-bit range into nibbles (two per byte, low
/// nibble first) for the on-disk Q4 blob.
fn pack_nibbles(values: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().div_ceil(2));
    for pair in values.chunks(2) {
        let lo = u8::from_ne_bytes(pair[0].to_ne_bytes()) & 0x0F;
        let hi = pair
            .get(1)
            .map_or(0, |&v| u8::from_ne_bytes(v.to_ne_bytes()) & 0x0F);
        out.push(lo | (hi << 4));
    }
    out
}

/// Inverse of [`pack_nibbles`]: sign-extend each nibble back to i8.
fn unpack_nibbles(bytes: &[u8], n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    for &b in bytes {
        for nib in [b & 0x0F, b >> 4] {
            if out.len() == n {
                break;
            }
            // 4-bit two's complement sign extension.
            out.push(if nib & 0x8 != 0 {
                i8::from_ne_bytes([nib | 0xF0])
            } else {
                i8::from_ne_bytes([nib])
            });
        }
    }
    out
}

/// The exact [`Precision::Q2`] encoding of a `[rows, cols]` (`[in, out]`)
/// weight, or `None` when it has none.
///
/// Per column and per group of [`KBLOCK`] rows, the scale is the smallest
/// nonzero magnitude and every value must be that scale times a code in
/// `−2..=1` — bit for bit, no rounding. Any group that is not makes the
/// whole tensor `None` (not ternary at this grouping), so a caller can
/// never store a lossy Q2.
///
/// A ternary source's values are `code · d` with `d` an f16 widened to f32
/// and `code ∈ {−1, 0, 1}` (`PQ2_0` reserves a `+2` slot that this layout
/// cannot hold; a group using it is refused, not clamped). Exactness is
/// checked with `==` on purpose — the codec's output is exactly
/// representable, and anything else is a different tensor.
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
        // A zero difference, not `==`: a negative source scale times a zero
        // code is −0.0, the same weight as our +0.0.
        let back = code * d;
        if !v.is_finite() || !(-2.0..=1.0).contains(&code) || (back - v).abs() > 0.0 {
            return None;
        }
        codes.push(trunc_i8(code));
    }
    Some((codes, scales))
}

/// Pack i8 values holding 2-bit range four per byte, element `j` at bits
/// `2·(j % 4)` — byte-for-byte burn's `Q2S` u32 words (16 per word, little
/// endian), so loading is a copy.
fn pack_crumbs(values: &[i8]) -> Vec<u8> {
    values
        .chunks(4)
        .map(|c| {
            c.iter().enumerate().fold(0u8, |b, (j, &v)| {
                b | ((u8::from_ne_bytes(v.to_ne_bytes()) & 0x3) << (2 * j))
            })
        })
        .collect()
}

/// Inverse of [`pack_crumbs`]: sign-extend each 2-bit field back to i8.
fn unpack_crumbs(bytes: &[u8], n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    for &b in bytes {
        for j in 0..4 {
            if out.len() == n {
                break;
            }
            let c = (b >> (2 * j)) & 0x3;
            out.push(if c & 0x2 != 0 {
                i8::from_ne_bytes([c | 0xFC])
            } else {
                i8::from_ne_bytes([c])
            });
        }
    }
    out
}

/// The [`Precision::Q2`] bytes of a `[rows, cols]` weight: packed codes and
/// their f32 scales, or an error naming why the tensor is not exactly
/// ternary.
fn q2_level_bytes(data: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    let (codes, scales) = ternary_codes(data, rows, cols)
        .ok_or_else(|| format!("[{rows}, {cols}] is not exactly ternary at {KBLOCK}-row groups"))?;
    Ok((
        pack_crumbs(&codes),
        scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
    ))
}

/// Each i8 as its raw byte (two's complement) — the Q8 blob encoding.
fn i8_bytes(values: &[i8]) -> Vec<u8> {
    values
        .iter()
        .map(|&v| u8::from_ne_bytes(v.to_ne_bytes()))
        .collect()
}

/// The on-disk bytes of a quantized level's values: nibbles for Q4, the
/// i8 values' own bytes for Q8.
fn quant_bytes(q: &[i8], p: Precision) -> Vec<u8> {
    if p == Precision::Q4 {
        pack_nibbles(q)
    } else {
        i8_bytes(q)
    }
}

// ---------------------------------------------------------------------------
// Writer / importer
// ---------------------------------------------------------------------------

struct BlobWriter {
    file: std::io::BufWriter<std::fs::File>,
    len: u64,
    /// Bytes written since the last `sync_data` — a multi-hundred-GB import
    /// must not leave that much dirty page cache behind (a Docker VM's OOM
    /// killer counts it against the process long before writeback catches
    /// up on a bind mount), so blobs are synced every [`SYNC_EVERY`] bytes.
    unsynced: u64,
}

/// Dirty-bytes bound per blob between `sync_data` calls.
const SYNC_EVERY: u64 = 1 << 30;

impl BlobWriter {
    fn append(&mut self, bytes: &[u8]) -> std::io::Result<(u64, u64)> {
        let off = self.len;
        self.file.write_all(bytes)?;
        self.len += bytes.len() as u64;
        self.unsynced += bytes.len() as u64;
        if self.unsynced >= SYNC_EVERY {
            self.file.flush()?;
            self.file.get_ref().sync_data()?;
            self.unsynced = 0;
        }
        Ok((off, bytes.len() as u64))
    }
}

/// One tensor in the pack's stored layout, before its levels are written:
/// `(pack name, role, stored shape, row-major f32 values)`.
type PackItem = (String, Role, Vec<usize>, Vec<f32>);

/// Copy the source header (the first `data_offset` bytes: metadata + tensor
/// table, no payload) into the pack as `header.gguf` — a valid payload-less
/// GGUF for every header reader.
fn copy_header(gguf_path: &Path, out_dir: &Path, data_offset: u64) -> Result<(), String> {
    let mut src = std::fs::File::open(gguf_path).map_err(|e| e.to_string())?;
    let len = usize::try_from(data_offset)
        .map_err(|_| format!("header of {data_offset} bytes does not fit usize"))?;
    let mut header = vec![0u8; len];
    src.read_exact(&mut header)
        .map_err(|e| format!("read header: {e}"))?;
    std::fs::write(out_dir.join("header.gguf"), &header).map_err(|e| e.to_string())
}

/// The requested levels sorted and deduplicated; the float levels among
/// them (f32 when none was asked for); and the union of the two, sorted.
fn resolve_levels(requested: &[Precision]) -> (Vec<Precision>, Vec<Precision>, Vec<Precision>) {
    let mut precisions: Vec<Precision> = requested.to_vec();
    precisions.sort();
    precisions.dedup();
    let mut float_levels: Vec<Precision> = precisions
        .iter()
        .copied()
        .filter(|p| matches!(p, Precision::F16 | Precision::F32))
        .collect();
    if float_levels.is_empty() {
        float_levels.push(Precision::F32);
    }
    let mut all_levels = precisions.clone();
    for p in &float_levels {
        if !all_levels.contains(p) {
            all_levels.push(*p);
        }
    }
    all_levels.sort();
    (precisions, float_levels, all_levels)
}

/// One empty blob writer per stored level, created in `out_dir`.
fn open_writers(
    out_dir: &Path,
    levels: &[Precision],
) -> Result<BTreeMap<Precision, BlobWriter>, String> {
    let mut writers = BTreeMap::new();
    for &p in levels {
        let file = std::fs::File::create(out_dir.join(p.blob_name())).map_err(|e| e.to_string())?;
        writers.insert(
            p,
            BlobWriter {
                file: std::io::BufWriter::with_capacity(8 << 20, file),
                len: 0,
                unsynced: 0,
            },
        );
    }
    Ok(writers)
}

/// Lay one source tensor out for the loaders: a single item, or one per
/// expert for a bank. `values` are the tensor's f32 in ggml order and
/// `dims_rev` its dims in row-major order.
fn materialize(
    info: &GgufTensorInfo,
    action: ImportAction,
    dims_rev: &[usize],
    values: Vec<f32>,
) -> Result<Vec<PackItem>, String> {
    let mut items: Vec<PackItem> = Vec::new();
    match action {
        ImportAction::Skip => unreachable!("skipped tensors are never laid out"),
        ImportAction::Linear => {
            let &[out, inp] = dims_rev else {
                return Err(format!(
                    "'{}' linear must be 2-D, got {dims_rev:?}",
                    info.name
                ));
            };
            items.push((
                info.name.clone(),
                Role::Linear,
                vec![inp, out],
                transpose(&values, out, inp),
            ));
        }
        ImportAction::Embedding => {
            items.push((
                info.name.clone(),
                Role::Embedding,
                dims_rev.to_vec(),
                values,
            ));
        }
        ImportAction::Vector => {
            items.push((info.name.clone(), Role::Vector, dims_rev.to_vec(), values));
        }
        ImportAction::Conv => {
            // ggml ne = [k, ch] ⇒ row-major [ch, k] == checkpoint [ch, 1, k] bytes.
            let &[ch, k] = dims_rev else {
                return Err(format!(
                    "'{}' conv must be 2-D squeezed, got {dims_rev:?}",
                    info.name
                ));
            };
            items.push((info.name.clone(), Role::Conv, vec![ch, 1, k], values));
        }
        ImportAction::ExpertBank { layer, proj } => {
            let &[e, out, inp] = dims_rev else {
                return Err(format!(
                    "'{}' expert bank must be 3-D, got {dims_rev:?}",
                    info.name
                ));
            };
            let stride = out * inp;
            for expert in 0..e {
                let member = &values[expert * stride..(expert + 1) * stride];
                items.push((
                    format!("{}/e{expert}", info.name),
                    Role::Expert {
                        layer,
                        index: expert,
                        proj: proj.clone(),
                    },
                    vec![inp, out],
                    transpose(member, out, inp),
                ));
            }
        }
    }
    Ok(items)
}

/// Append one tensor's bytes at level `p` to its blob: float values
/// verbatim, or block-quantized values followed by their f32 scales.
fn write_level(
    w: &mut BlobWriter,
    p: Precision,
    data: &[f32],
    last_dim: usize,
) -> Result<Blob, String> {
    let blob = match p {
        Precision::F32 => {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (o, l) = w.append(&bytes).map_err(|e| e.to_string())?;
            Blob {
                values_offset: o,
                values_len: l,
                scales_offset: 0,
                scales_len: 0,
            }
        }
        Precision::F16 => {
            let bytes: Vec<u8> = data
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect();
            let (o, l) = w.append(&bytes).map_err(|e| e.to_string())?;
            Blob {
                values_offset: o,
                values_len: l,
                scales_offset: 0,
                scales_len: 0,
            }
        }
        Precision::Q2 => {
            let (vbytes, sbytes) = q2_level_bytes(data, data.len() / last_dim, last_dim)?;
            let (vo, vl) = w.append(&vbytes).map_err(|e| e.to_string())?;
            let (so, sl) = w.append(&sbytes).map_err(|e| e.to_string())?;
            Blob {
                values_offset: vo,
                values_len: vl,
                scales_offset: so,
                scales_len: sl,
            }
        }
        Precision::Q8 | Precision::Q4 => {
            let (q, scales) = quantize_blocks(data, last_dim, p);
            let vbytes = quant_bytes(&q, p);
            let (vo, vl) = w.append(&vbytes).map_err(|e| e.to_string())?;
            let sbytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            let (so, sl) = w.append(&sbytes).map_err(|e| e.to_string())?;
            Blob {
                values_offset: vo,
                values_len: vl,
                scales_offset: so,
                scales_len: sl,
            }
        }
    };
    Ok(blob)
}

/// Import a GGUF into a pack at `out_dir` with the given stored precisions.
///
/// `map` classifies every source tensor; the importer reads each tensor
/// once (dequantizing whatever the source stored), lays it out for the
/// loaders, and writes every requested level. Float-only roles (embedding,
/// vectors, convs) get only the float levels requested (f16/f32; if neither
/// was requested, f32 is added for them). Quantized levels apply only where
/// `QuantPolicy::eligible` would.
///
/// # Errors
///
/// When the GGUF header fails to parse or its first `data_offset` bytes
/// cannot be read back; when `out_dir`, a blob, `header.gguf` or
/// `manifest.json` cannot be created or written; when `map` leaves a tensor
/// unmapped; when a tensor's dims do not fit its role (a linear or conv
/// that is not 2-D, an expert bank that is not 3-D, a dim past `usize`);
/// when a payload cannot be read or dequantized; or when the manifest does
/// not serialize.
///
/// # Panics
///
/// Only on internal invariants: the float level list always holds at least
/// f32, every stored level has a writer, and every laid-out shape is
/// non-empty. A quantized level is written only for shapes
/// `QuantPolicy::eligible` accepts, whose last dim is a whole number of
/// [`BLOCK`]s, so [`quantize_blocks`]'s assertion cannot trip here.
pub fn import_gguf(
    gguf_path: &Path,
    out_dir: &Path,
    precisions: &[Precision],
    map: &dyn Fn(&GgufTensorInfo) -> Option<ImportAction>,
    mut on_progress: impl FnMut(usize, usize, &str),
) -> Result<Manifest, String> {
    let source = source_of(gguf_path);
    let f = GgufFile::open(gguf_path).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("create {}: {e}", out_dir.display()))?;
    copy_header(gguf_path, out_dir, f.data_offset)?;

    let (precisions, float_levels, all_levels) = resolve_levels(precisions);
    let mut writers = open_writers(out_dir, &all_levels)?;
    let integer_requested = precisions
        .iter()
        .any(|p| matches!(p, Precision::Q2 | Precision::Q4 | Precision::Q8));
    let narrowest_float = float_levels
        .iter()
        .copied()
        .min()
        .expect("float_levels always holds at least f32");

    let mut entries: Vec<TensorEntry> = Vec::new();
    let total = f.tensors.len();
    for (i, info) in f.tensors.iter().enumerate() {
        on_progress(i, total, &info.name);
        let action = map(info).ok_or_else(|| format!("unmapped tensor name '{}'", info.name))?;
        if matches!(action, ImportAction::Skip) {
            continue;
        }
        let dims_rev = info
            .dims
            .iter()
            .rev()
            .map(|&d| {
                usize::try_from(d)
                    .map_err(|_| format!("'{}' dim {d} does not fit usize", info.name))
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let values = f.read_tensor_f32(&info.name).map_err(|e| e.to_string())?;
        let items = materialize(info, action, &dims_rev, values)?;

        // A ternary-family source (Bonsai's PQ2_0/PTQ1_0/Q2_0/Q1_0, every
        // value a scale times −1/0/+1) carries two bits per value, so the
        // integer levels are all a projection stores (Q8 holds it to 0.3%,
        // Q4 to 5% — the blocks run along the output axis, mixing rows with
        // different scales; see `GgmlType::is_ternary_family`), and a
        // float-only role (the embedding) keeps the narrowest float level
        // asked for. Wider copies are bytes without information: for the
        // 27B, f16+f32 of a 2-bit checkpoint would be 160 GB written and
        // re-read for nothing.
        let ternary = info.dtype.is_ternary_family();
        for (name, role, shape, data) in items {
            let quantizable = matches!(role, Role::Linear | Role::Expert { .. })
                && QuantPolicy::Q8.eligible(&shape);
            let mut per: BTreeMap<Precision, Blob> = BTreeMap::new();
            for &p in &all_levels {
                let stored = match p {
                    Precision::F32 | Precision::F16 if ternary => {
                        (!quantizable || !integer_requested) && p == narrowest_float
                    }
                    Precision::F32 | Precision::F16 => {
                        float_levels.contains(&p) || !quantizable && p == Precision::F32
                    }
                    Precision::Q4 | Precision::Q8 => quantizable && precisions.contains(&p),
                    // The native ternary level: only for a ternary source,
                    // and only where the input axis splits into whole
                    // source groups and the output into whole 2-bit words.
                    Precision::Q2 => {
                        ternary
                            && quantizable
                            && precisions.contains(&p)
                            && shape[0].is_multiple_of(KBLOCK)
                            && shape[1].is_multiple_of(16)
                    }
                };
                if !stored {
                    continue;
                }
                let w = writers.get_mut(&p).expect("writer exists");
                let last = *shape.last().expect("non-empty shape");
                per.insert(p, write_level(w, p, &data, last)?);
            }
            entries.push(TensorEntry {
                name,
                role,
                shape,
                precisions: per,
            });
        }
    }
    for w in writers.values_mut() {
        w.file.flush().map_err(|e| e.to_string())?;
        w.file.get_ref().sync_all().map_err(|e| e.to_string())?;
    }

    if source_of(gguf_path) != source {
        return Err(format!("{} changed while its pack was made", gguf_path.display()));
    }
    let manifest = Manifest {
        version: PACK_VERSION,
        source: Some(source),
        source_file: gguf_path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        source_bytes: std::fs::metadata(gguf_path).map_or(0, |m| m.len()),
        architecture: f.architecture().unwrap_or("").to_string(),
        precisions: all_levels,
        tensors: entries,
        ffn_partition: None,
    };
    write_manifest(out_dir, &manifest)?;
    Ok(manifest)
}

/// The pack the weights at `path` run from: the one they are in, or the one
/// made from them in their folder. Looks only.
pub(crate) fn made_from(path: &Path) -> Option<PathBuf> {
    let folder = path.parent()?;
    if Pack::is_pack(folder) {
        return Some(folder.into());
    }
    let dir = folder.join(CURRENT);
    (Pack::is_pack(&dir) && Pack::uncached(&dir).ok()?.manifest.source? == source_of(path)).then_some(dir)
}

fn source_of(gguf_path: &Path) -> SourceId {
    SourceId::of(&[gguf_path.to_path_buf()])
}

/// Where a model's pack is in its folder.
const CURRENT: &str = "pack";
/// The packs of files that were in the folder before: `pack.of-<source>`.
const ASIDE: &str = "pack.of-";

/// The pack made from `gguf_path` in `model_dir`, if there is one: the
/// current one, or one set aside when its file was replaced and now is back.
///
/// A pack from before [`Manifest::source`] was kept is compared with the
/// file itself ([`Pack::holds`]), and gets its id when it is the file's.
/// One that is not stays where it is, for [`make_current`] to set aside.
///
/// # Errors
///
/// When the current pack cannot be opened or read (see [`Pack::open`]), or
/// one that was set aside cannot be moved back.
pub fn find(model_dir: &Path, gguf_path: &Path) -> Result<Option<PathBuf>, String> {
    let (dir, wanted) = (model_dir.join(CURRENT), source_of(gguf_path));
    if Pack::is_pack(&dir) {
        let mut pack = Pack::uncached(&dir)?;
        let its = match &pack.manifest.source {
            Some(s) => *s == wanted,
            None => {
                let holds = pack.holds(gguf_path)?;
                if holds {
                    pack.manifest.source = Some(wanted.clone());
                    // Without it the pack is compared again next time.
                    if let Err(e) = pack.save_manifest() {
                        eprintln!("[mummu] {}: its source could not be noted: {e}", dir.display());
                    }
                }
                holds
            }
        };
        if its {
            return Ok(Some(dir));
        }
    }
    let aside = std::fs::read_dir(model_dir).into_iter().flatten().flatten().map(|e| e.path()).find(|p| {
        p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(ASIDE))
            && Pack::is_pack(p)
            && Pack::uncached(p).is_ok_and(|k| k.manifest.source.as_ref() == Some(&wanted))
    });
    aside.map(|p| make_current(&p, model_dir)).transpose()
}

/// Make the pack at `from` the current one of `model_dir`. The one that was
/// is not deleted, it took long to make and its file may come back: it is
/// set aside, and the log says where.
///
/// # Errors
///
/// When either cannot be moved.
pub fn make_current(from: &Path, model_dir: &Path) -> Result<PathBuf, String> {
    let dir = model_dir.join(CURRENT);
    if dir.exists() {
        let source = Pack::uncached(&dir).ok().and_then(|p| p.manifest.source);
        let name = format!("{ASIDE}{}", source.as_ref().map_or("unknown", SourceId::short));
        let aside = (1..)
            .map(|n| model_dir.join(if n == 1 { name.clone() } else { format!("{name}-{n}") }))
            .find(|p| !p.exists())
            .expect("some name is free");
        std::fs::rename(&dir, &aside).map_err(|e| format!("set {} aside: {e}", dir.display()))?;
        eprintln!(
            "[mummu] the pack in {} was made from another file: kept as {} ({:.1} GB), which can be deleted if that file is not coming back",
            model_dir.display(),
            aside.display(),
            mummu_num::f64_from_u64(crate::manage::dir_size(&aside)) / 1e9
        );
    }
    std::fs::rename(from, &dir).map_err(|e| format!("finalize pack: {e}"))?;
    Ok(dir)
}

/// Add the native ternary level ([`Precision::Q2`]) to a pack imported
/// before it existed, in place.
///
/// Every linear whose SOURCE tensor is ternary-family is re-read from
/// `gguf_path`, encoded exactly, and appended to `q2.bin`; the level's
/// index is written last (temp file + rename), so a crash leaves the pack
/// as it was.
///
/// Why not re-import: the 27B's pack is 44 GB on a contended HDD array; the
/// new level is ~6.5 GB and needs only the 7.2 GB GGUF read once. Returns
/// how many tensors gained the level (0 when the pack already has it, or
/// the source has nothing ternary).
///
/// # Errors
///
/// When the pack or GGUF cannot be opened, a source tensor cannot be read,
/// a ternary-family tensor is not exactly ternary at [`KBLOCK`]-row groups
/// (a codec bug — refused rather than stored lossy), or a write fails.
pub fn add_ternary_level(
    pack_dir: &Path,
    gguf_path: &Path,
    mut on_progress: impl FnMut(usize, usize, &str),
) -> Result<usize, String> {
    let pack = Pack::open(pack_dir)?;
    if pack.manifest.precisions.contains(&Precision::Q2) {
        return Ok(0);
    }
    // The pack's own header copy answers "anything ternary?" without
    // touching the source file, which may sit on a contended disk.
    if !pack
        .header()?
        .tensors
        .iter()
        .any(|t| t.dtype.is_ternary_family())
    {
        return Ok(0);
    }
    let f = GgufFile::open(gguf_path).map_err(|e| e.to_string())?;
    let ternary: BTreeMap<&str, &GgufTensorInfo> = f
        .tensors
        .iter()
        .filter(|t| t.dtype.is_ternary_family())
        .map(|t| (t.name.as_str(), t))
        .collect();
    let todo: Vec<usize> = pack
        .manifest
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            e.role == Role::Linear
                && ternary.contains_key(e.name.as_str())
                && e.shape.len() == 2
                && e.shape[0].is_multiple_of(KBLOCK)
                && e.shape[1].is_multiple_of(16)
        })
        .map(|(i, _)| i)
        .collect();
    if todo.is_empty() {
        return Ok(0);
    }
    let mut manifest = pack.manifest.clone();
    drop(pack);
    let blob = pack_dir.join(Precision::Q2.blob_name());
    let file =
        std::fs::File::create(&blob).map_err(|e| format!("create {}: {e}", blob.display()))?;
    let mut w = BlobWriter {
        file: std::io::BufWriter::with_capacity(8 << 20, file),
        len: 0,
        unsynced: 0,
    };
    for (n, &i) in todo.iter().enumerate() {
        let entry = &mut manifest.tensors[i];
        on_progress(n, todo.len(), &entry.name);
        let (inp, out) = (entry.shape[0], entry.shape[1]);
        let values = f.read_tensor_f32(&entry.name).map_err(|e| e.to_string())?;
        let data = transpose(&values, out, inp);
        let level = write_level(&mut w, Precision::Q2, &data, out)
            .map_err(|e| format!("'{}': {e}", entry.name))?;
        entry.precisions.insert(Precision::Q2, level);
    }
    w.file.flush().map_err(|e| e.to_string())?;
    w.file.get_ref().sync_all().map_err(|e| e.to_string())?;
    manifest.precisions.push(Precision::Q2);
    manifest.precisions.sort();
    write_manifest(pack_dir, &manifest)?;
    Ok(todo.len())
}

/// The sidecar index of the [`Precision::Q2`] level: tensor name → blob.
const Q2_INDEX: &str = "q2.json";

/// Write `manifest` to `dir` as `manifest.json` WITHOUT the native ternary
/// level, plus that level's blobs in [`Q2_INDEX`] — so a binary that
/// predates the level (the deploy rollback image) still parses the
/// manifest and opens the pack, never seeing a variant it cannot name.
/// Both files go through a temp file and a rename; the sidecar first, so a
/// crash between them leaves at worst an index the manifest does not
/// mention, which [`Pack::open`] only merges for entries it finds.
fn write_manifest(dir: &Path, manifest: &Manifest) -> Result<(), String> {
    let q2: BTreeMap<&str, Blob> = manifest
        .tensors
        .iter()
        .filter_map(|e| {
            e.precisions
                .get(&Precision::Q2)
                .map(|b| (e.name.as_str(), *b))
        })
        .collect();
    if !q2.is_empty() {
        let tmp = dir.join("q2.json.tmp");
        let json = serde_json::to_string(&q2).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, json).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, dir.join(Q2_INDEX)).map_err(|e| e.to_string())?;
    }
    let mut legacy = manifest.clone();
    legacy.precisions.retain(|&p| p != Precision::Q2);
    for e in &mut legacy.tensors {
        e.precisions.remove(&Precision::Q2);
    }
    let json = serde_json::to_string_pretty(&legacy).map_err(|e| e.to_string())?;
    let tmp = dir.join("manifest.json.tmp");
    std::fs::write(&tmp, json).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, dir.join("manifest.json")).map_err(|e| e.to_string())
}

/// Row-major `[out, in]` → `[in, out]`.
fn transpose(values: &[f32], out: usize, inp: usize) -> Vec<f32> {
    debug_assert_eq!(values.len(), out * inp);
    let mut t = vec![0.0f32; values.len()];
    for o in 0..out {
        for i in 0..inp {
            t[i * out + o] = values[o * inp + i];
        }
    }
    t
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// An opened pack: manifest + lazily-read blobs.
///
/// Burn's canonical quantized `TensorData` bytes for block-quantized i8/i4/i2
/// values: the values packed little-endian into u32 words (16 2-bit codes,
/// 8 nibbles or 4 bytes per word, element `j` at bits `j·bits`), then the
/// f32 block scales appended — exactly what `Tensor::quantize(..).into_data()` yields and
/// what every backend's `q_from_data` consumes. (`TensorData::quantized`
/// itself only handles 8-bit values under the default `PackedU32` store:
/// its Q4 reader unpacks nibbles the constructor never packed.)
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

/// `read_exact` at an absolute offset through a shared handle. Positional
/// only — no seek state on the handle — so probe threads and the loader can
/// read through the same file object concurrently. (Windows `seek_read`
/// does move the OS cursor, but nothing here ever reads through it.)
fn read_exact_at(file: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
        #[cfg(windows)]
        return std::os::windows::fs::FileExt::seek_read(file, buf, offset);
        #[cfg(unix)]
        return std::os::unix::fs::FileExt::read_at(file, buf, offset);
    }
    while !buf.is_empty() {
        match read_at(file, buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "blob ended before the requested range",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub struct Pack {
    pub dir: PathBuf,
    pub manifest: Manifest,
    /// One long-lived read handle per blob, opened on first touch. The
    /// Windows cache manager tracks read-ahead history per file object, so
    /// a fresh handle per range (the old shape of `read_range`) restarted
    /// the ramp on every tensor and a cold 20 GB load off an HDD ran
    /// seek-bound at ~16 MB/s. The loaders walk tensors in manifest order —
    /// append order — so on a kept handle the reads are forward-sequential
    /// and the sequential-scan hint lets read-ahead go wide.
    blobs: Mutex<BTreeMap<Precision, Arc<std::fs::File>>>,
    /// Blob bytes read through this pack, for load-progress reporting.
    bytes_read: AtomicU64,
    /// Optional `NVMe` cache in front of the blobs (see [`crate::diskcache`]).
    /// Managed by Mummu ([`crate::diskcache::managed`]): on only where it
    /// can help, sized from free space.
    disk_cache: Option<crate::diskcache::DiskCache>,
}

impl Pack {
    /// Is `dir` a pack (has a readable manifest)?
    #[must_use]
    pub fn is_pack(dir: &Path) -> bool {
        dir.join("manifest.json").is_file() && dir.join("header.gguf").is_file()
    }

    /// Wrap an already-parsed manifest (tests assemble packs by hand;
    /// `open` is the production path).
    #[must_use]
    pub fn new(dir: PathBuf, manifest: Manifest) -> Self {
        Self {
            dir,
            manifest,
            blobs: Mutex::new(BTreeMap::new()),
            bytes_read: AtomicU64::new(0),
            disk_cache: None,
        }
    }

    /// Open the pack at `dir` by parsing its manifest (blobs are opened
    /// lazily on first read).
    ///
    /// # Errors
    ///
    /// When `manifest.json` cannot be read or parsed, or declares a pack
    /// version other than [`PACK_VERSION`].
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut pack = Self::uncached(dir)?;
        pack.disk_cache = crate::diskcache::managed(dir);
        Ok(pack)
    }

    /// [`Self::open`] without the disk cache in front.
    fn uncached(dir: &Path) -> Result<Self, String> {
        let json = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("read manifest: {e}"))?;
        let manifest: Manifest =
            serde_json::from_str(&json).map_err(|e| format!("parse manifest: {e}"))?;
        if manifest.version != PACK_VERSION {
            return Err(format!(
                "pack version {} is not the supported {PACK_VERSION}",
                manifest.version
            ));
        }
        let mut manifest = manifest;
        if let Ok(json) = std::fs::read_to_string(dir.join(Q2_INDEX)) {
            let q2: BTreeMap<String, Blob> =
                serde_json::from_str(&json).map_err(|e| format!("parse {Q2_INDEX}: {e}"))?;
            let mut any = false;
            for e in &mut manifest.tensors {
                if let Some(b) = q2.get(&e.name) {
                    e.precisions.insert(Precision::Q2, *b);
                    any = true;
                }
            }
            if any && !manifest.precisions.contains(&Precision::Q2) {
                manifest.precisions.insert(0, Precision::Q2);
            }
        }
        Ok(Self::new(dir.to_path_buf(), manifest))
    }

    /// Was this pack made from the file at `gguf_path`? For packs that do
    /// not say so themselves: the size and the whole header are compared,
    /// and the values of the last matrices, a layer's worth. (Matrices the
    /// FFN partitioner reordered are left out.)
    fn holds(&self, gguf_path: &Path) -> Result<bool, String> {
        const MATRICES: usize = 8;
        let f = GgufFile::open(gguf_path).map_err(|e| e.to_string())?;
        let header = std::fs::read(self.dir.join("header.gguf")).map_err(|e| format!("read header: {e}"))?;
        let mut same = vec![0u8; header.len()];
        let mut file = std::fs::File::open(gguf_path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        if len != self.manifest.source_bytes || header.len() as u64 != f.data_offset || file.read_exact(&mut same).is_err() || same != header {
            return Ok(false);
        }
        let moved: Vec<&String> = self.manifest.ffn_partition.iter().flat_map(|p| p.names.iter().flatten()).collect();
        let matrices = self.manifest.tensors.iter().rev().filter(|e| e.role == Role::Linear && !moved.contains(&&e.name));
        for e in matrices.take(MATRICES) {
            let &[inp, out] = e.shape.as_slice() else { return Ok(false) };
            let want = f.read_tensor_f32(&e.name).map_err(|e| e.to_string())?;
            let got = self.read_f32(e)?;
            if want.len() != inp * out || got.len() != want.len() {
                return Ok(false);
            }
            let want = transpose(&want, out, inp);
            // Float levels are the file's values; what only has integer ones
            // is ternary, which Q8 keeps to a third of a percent.
            let (mut off, mut all) = (0f64, 0f64);
            for (a, b) in want.iter().zip(&got) {
                off += f64::from(a - b).powi(2);
                all += f64::from(*a).powi(2);
            }
            let slack = if e.precisions.contains_key(&Precision::F32) { 0.0 } else { 0.01 };
            let close = off.sqrt() <= slack * all.sqrt();
            if !close {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Total blob bytes read through this pack so far. Counted at
    /// `read_range`, so a progress line built on it cannot drift from what
    /// was actually pulled off the disk.
    #[must_use]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    /// Write the manifest back (after partitioning / calibration).
    ///
    /// # Errors
    ///
    /// When the manifest does not serialize, the temporary file cannot be
    /// written, or the rename over `manifest.json` fails.
    pub fn save_manifest(&self) -> Result<(), String> {
        write_manifest(&self.dir, &self.manifest)
    }

    /// Overwrite every stored level of `entry` from new f32 values of the
    /// same shape, **in place** (same byte sizes — the quantized levels are
    /// re-quantized along the same last dim). Used by the FFN partitioner,
    /// whose permutation keeps shapes.
    ///
    /// # Errors
    ///
    /// When `values.len()` is not the entry's element count, when a level's
    /// re-encoded bytes differ in size from what the manifest records, or
    /// when a blob cannot be opened for writing, seeked, written, or synced.
    ///
    /// # Panics
    ///
    /// If the entry's shape is empty, or — for a quantized level — if its
    /// last dim is not a multiple of [`BLOCK`] ([`quantize_blocks`]'s
    /// precondition, which the importer guaranteed when it stored the level).
    pub fn rewrite_entry(&self, entry: &TensorEntry, values: &[f32]) -> Result<(), String> {
        let numel: usize = entry.shape.iter().product();
        if values.len() != numel {
            return Err(format!(
                "rewrite '{}': {} values for shape {:?}",
                entry.name,
                values.len(),
                entry.shape
            ));
        }
        let last = *entry.shape.last().expect("non-empty shape");
        for (&p, blob) in &entry.precisions {
            let (vbytes, sbytes): (Vec<u8>, Vec<u8>) = match p {
                Precision::F32 => (
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    Vec::new(),
                ),
                Precision::F16 => (
                    values
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    Vec::new(),
                ),
                Precision::Q8 | Precision::Q4 => {
                    let (q, scales) = quantize_blocks(values, last, p);
                    (
                        quant_bytes(&q, p),
                        scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
                    )
                }
                Precision::Q2 => q2_level_bytes(values, numel / last, last)
                    .map_err(|e| format!("rewrite '{}': {e}", entry.name))?,
            };
            if vbytes.len() as u64 != blob.values_len || sbytes.len() as u64 != blob.scales_len {
                return Err(format!(
                    "rewrite '{}' {p:?}: size changed ({} / {} vs {} / {})",
                    entry.name,
                    vbytes.len(),
                    sbytes.len(),
                    blob.values_len,
                    blob.scales_len
                ));
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .open(self.dir.join(p.blob_name()))
                .map_err(|e| format!("open {} for write: {e}", p.blob_name()))?;
            file.seek(SeekFrom::Start(blob.values_offset))
                .map_err(|e| e.to_string())?;
            file.write_all(&vbytes).map_err(|e| e.to_string())?;
            if !sbytes.is_empty() {
                file.seek(SeekFrom::Start(blob.scales_offset))
                    .map_err(|e| e.to_string())?;
                file.write_all(&sbytes).map_err(|e| e.to_string())?;
            }
            file.sync_data().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// A 2-D entry's **columns** `ranges` (each `(start, len)`, concatenated
    /// in order) as a tensor at `precision`: `[rows, Σ len]`. Quantized
    /// levels are sliced at block granularity (ranges must be block-aligned)
    /// straight from the stored bytes — no re-quantization.
    ///
    /// # Errors
    ///
    /// When the entry is not 2-D, when a quantized level is asked for with a
    /// range that is not [`BLOCK`]-aligned, or when the level cannot be read
    /// (not stored for this entry, blob I/O failure, size mismatch against
    /// the shape).
    ///
    /// # Panics
    ///
    /// If a range reaches past the entry's column count (the slice bounds
    /// are taken from `ranges` as given). The scheme lookup for a quantized
    /// level is an internal invariant: `Q4`/`Q8` always have one.
    pub fn tensor_cols(
        &self,
        entry: &TensorEntry,
        precision: Precision,
        ranges: &[(usize, usize)],
        device: &Device,
    ) -> Result<Tensor<2>, String> {
        let &[rows, cols] = entry.shape.as_slice() else {
            return Err(format!("'{}' is not 2-D", entry.name));
        };
        let width: usize = ranges.iter().map(|r| r.1).sum();
        match precision {
            Precision::Q2 => Err(format!(
                "'{}': the ternary level's blocks run along the input axis and are not column-sliced",
                entry.name
            )),
            Precision::Q4 | Precision::Q8 => {
                if ranges
                    .iter()
                    .any(|&(s, l)| !s.is_multiple_of(BLOCK) || !l.is_multiple_of(BLOCK))
                {
                    return Err("column ranges must be block-aligned for quantized levels".into());
                }
                let (values, scales) = self.read_quant(entry, precision)?;
                let bpr = cols / BLOCK; // blocks per row
                let mut v = Vec::with_capacity(rows * width);
                let mut s = Vec::with_capacity(rows * width / BLOCK);
                for r in 0..rows {
                    for &(start, len) in ranges {
                        v.extend_from_slice(&values[r * cols + start..r * cols + start + len]);
                        s.extend_from_slice(
                            &scales[r * bpr + start / BLOCK..r * bpr + (start + len) / BLOCK],
                        );
                    }
                }
                let scheme = precision.policy().scheme().expect("quantized level");
                Ok(Tensor::from_data(
                    quantized_tensor_data(&v, &s, [rows, width], scheme),
                    device,
                ))
            }
            Precision::F16 | Precision::F32 => {
                let all = self.read_floats(entry, precision)?;
                let mut v = Vec::with_capacity(rows * width);
                for r in 0..rows {
                    for &(start, len) in ranges {
                        v.extend_from_slice(&all[r * cols + start..r * cols + start + len]);
                    }
                }
                let dtype = crate::backend::float_dtype(device);
                Ok(Tensor::from_data(
                    TensorData::new(v, [rows, width]),
                    (device, dtype),
                ))
            }
        }
    }

    /// A 2-D entry's **rows** `ranges` (concatenated) as a tensor at
    /// `precision`: `[Σ len, cols]`.
    ///
    /// # Errors
    ///
    /// When the entry is not 2-D, or when the level cannot be read (not
    /// stored for this entry, blob I/O failure, size mismatch against the
    /// shape).
    ///
    /// # Panics
    ///
    /// If a range reaches past the entry's row count (the slice bounds are
    /// taken from `ranges` as given). The scheme lookup for a quantized
    /// level is an internal invariant: `Q4`/`Q8` always have one.
    pub fn tensor_rows(
        &self,
        entry: &TensorEntry,
        precision: Precision,
        ranges: &[(usize, usize)],
        device: &Device,
    ) -> Result<Tensor<2>, String> {
        let &[_rows, cols] = entry.shape.as_slice() else {
            return Err(format!("'{}' is not 2-D", entry.name));
        };
        let height: usize = ranges.iter().map(|r| r.1).sum();
        match precision {
            Precision::Q2 => Err(format!(
                "'{}': the ternary level is not row-sliced",
                entry.name
            )),
            Precision::Q4 | Precision::Q8 => {
                let (values, scales) = self.read_quant(entry, precision)?;
                let bpr = cols / BLOCK;
                let mut v = Vec::with_capacity(height * cols);
                let mut s = Vec::with_capacity(height * bpr);
                for &(start, len) in ranges {
                    v.extend_from_slice(&values[start * cols..(start + len) * cols]);
                    s.extend_from_slice(&scales[start * bpr..(start + len) * bpr]);
                }
                let scheme = precision.policy().scheme().expect("quantized level");
                Ok(Tensor::from_data(
                    quantized_tensor_data(&v, &s, [height, cols], scheme),
                    device,
                ))
            }
            Precision::F16 | Precision::F32 => {
                let all = self.read_floats(entry, precision)?;
                let mut v = Vec::with_capacity(height * cols);
                for &(start, len) in ranges {
                    v.extend_from_slice(&all[start * cols..(start + len) * cols]);
                }
                let dtype = crate::backend::float_dtype(device);
                Ok(Tensor::from_data(
                    TensorData::new(v, [height, cols]),
                    (device, dtype),
                ))
            }
        }
    }

    /// The source header as a payload-less GGUF — config + tokenizer readers
    /// take it as-is.
    ///
    /// # Errors
    ///
    /// When `header.gguf` is missing from the pack or fails
    /// [`GgufFile::open`]'s validation.
    pub fn header(&self) -> Result<GgufFile, String> {
        GgufFile::open(&self.dir.join("header.gguf")).map_err(|e| e.to_string())
    }

    pub fn entry(&self, name: &str) -> Option<&TensorEntry> {
        self.manifest.tensors.iter().find(|t| t.name == name)
    }

    /// The long-lived read handle for a blob (see the `blobs` field for why
    /// handles are kept rather than reopened per range).
    fn blob(&self, precision: Precision) -> Result<Arc<std::fs::File>, String> {
        let mut blobs = self.blobs.lock().expect("blob handle cache lock");
        if let Some(f) = blobs.get(&precision) {
            return Ok(Arc::clone(f));
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // `FILE_FLAG_SEQUENTIAL_SCAN`: the cache manager doubles its
            // read-ahead and evicts behind the cursor — the access pattern
            // a manifest-order load actually has.
            const FILE_FLAG_SEQUENTIAL_SCAN: u32 = 0x0800_0000;
            opts.custom_flags(FILE_FLAG_SEQUENTIAL_SCAN);
        }
        let f = Arc::new(
            opts.open(self.dir.join(precision.blob_name()))
                .map_err(|e| format!("open {}: {e}", precision.blob_name()))?,
        );
        blobs.insert(precision, Arc::clone(&f));
        drop(blobs);
        Ok(f)
    }

    fn read_range(&self, precision: Precision, offset: u64, len: u64) -> Result<Vec<u8>, String> {
        // NVMe tier first, when one is configured. A pack on bulk storage
        // (this host's is a 4-disk spinning array) pays a seek for every
        // range; the same range is read again on every token, so a hit here
        // is the difference between HDD and NVMe latency for the bytes that
        // are actually hot. A miss costs one failed lookup and nothing else.
        let blob = precision.blob_name();
        if let Some(cache) = &self.disk_cache
            && let Some(bytes) = cache.get(blob, offset, len)
        {
            // Counted as read: `bytes_read` reports what the LOAD pulled, and
            // a progress line that stopped advancing on cache hits would read
            // as a stall.
            self.bytes_read.fetch_add(len, Ordering::Relaxed);
            return Ok(bytes);
        }
        let file = self.blob(precision)?;
        let mut buf = vec![
            0u8;
            usize::try_from(len).map_err(|_| format!(
                "{blob}: range of {len} bytes does not fit usize"
            ))?
        ];
        read_exact_at(&file, &mut buf, offset).map_err(|e| format!("read {blob}: {e}"))?;
        self.bytes_read.fetch_add(len, Ordering::Relaxed);
        if let Some(cache) = &self.disk_cache {
            cache.put(blob, offset, len, &buf);
        }
        Ok(buf)
    }

    /// The `NVMe` cache in front of this pack's blobs, when one is configured.
    #[must_use]
    pub const fn disk_cache(&self) -> Option<&crate::diskcache::DiskCache> {
        self.disk_cache.as_ref()
    }

    /// The f32 values of a tensor read from the REQUESTED float level when
    /// stored: `F16` reads the half-width blob and widens — same tensor in
    /// RAM, half the bytes off the disk, which matters because the pack
    /// lives on an HDD RAID that runs at 100% for the whole load. Falls back
    /// to [`Self::read_f32`]'s best-available order when the requested level
    /// is absent.
    ///
    /// Exists because the float arms of `tensor`/`tensor_cols`/`tensor_rows`
    /// used to funnel through `read_f32`, which prefers f32 — so every
    /// "F16" load silently read `f32.bin`, including the probe that once
    /// "measured" F16 speed on flex.
    ///
    /// # Errors
    ///
    /// When the entry has no stored level at all, or when a blob range
    /// cannot be read (blob missing, short read, range past `usize`).
    pub fn read_floats(&self, entry: &TensorEntry, prefer: Precision) -> Result<Vec<f32>, String> {
        if prefer == Precision::F16
            && let Some(b) = entry.precisions.get(&Precision::F16)
        {
            let bytes = self.read_range(Precision::F16, b.values_offset, b.values_len)?;
            return Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect());
        }
        self.read_f32(entry)
    }

    /// The f32 values of a tensor at its best float level (f32, else f16
    /// widened, else a quantized level dequantized).
    ///
    /// # Errors
    ///
    /// When the entry has no stored level at all, when a blob range cannot
    /// be read (blob missing, short read, range past `usize`), or when a
    /// quantized level's decoded sizes disagree with the shape.
    pub fn read_f32(&self, entry: &TensorEntry) -> Result<Vec<f32>, String> {
        if let Some(b) = entry.precisions.get(&Precision::F32) {
            let bytes = self.read_range(Precision::F32, b.values_offset, b.values_len)?;
            return Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect());
        }
        if let Some(b) = entry.precisions.get(&Precision::F16) {
            let bytes = self.read_range(Precision::F16, b.values_offset, b.values_len)?;
            return Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect());
        }
        if entry.precisions.contains_key(&Precision::Q2) {
            let (q, scales) = self.read_quant(entry, Precision::Q2)?;
            let cols = *entry.shape.last().unwrap_or(&1);
            return Ok(q
                .iter()
                .enumerate()
                .map(|(i, &v)| f32::from(v) * scales[(i / cols) / KBLOCK * cols + i % cols])
                .collect());
        }
        for p in [Precision::Q8, Precision::Q4] {
            if entry.precisions.contains_key(&p) {
                let (q, scales) = self.read_quant(entry, p)?;
                let mut out = Vec::with_capacity(q.len());
                for (i, &v) in q.iter().enumerate() {
                    out.push(f32::from(v) * scales[i / BLOCK]);
                }
                return Ok(out);
            }
        }
        Err(format!("'{}' has no stored precision", entry.name))
    }

    /// The (i8 values, f32 block scales) of a quantized level.
    ///
    /// # Errors
    ///
    /// When the entry has no `precision` level, when `precision` is a float
    /// level, when the blob cannot be read (missing, short read, a length
    /// past `usize`), or when the decoded value / scale counts disagree
    /// with the entry's shape.
    pub fn read_quant(
        &self,
        entry: &TensorEntry,
        precision: Precision,
    ) -> Result<(Vec<i8>, Vec<f32>), String> {
        let b = entry
            .precisions
            .get(&precision)
            .ok_or_else(|| format!("'{}' has no {precision:?} level", entry.name))?;
        let n: usize = entry.shape.iter().product();
        // The importer appends a tensor's values and scales back-to-back
        // (`import_gguf`), so one read covers both and the second disk
        // round-trip per tensor goes away. The layout check keeps any
        // pack that disagrees on the two-read path rather than corrupt.
        let (vbytes, sbytes) = if b.scales_offset == b.values_offset + b.values_len {
            let mut joined =
                self.read_range(precision, b.values_offset, b.values_len + b.scales_len)?;
            let values_len = usize::try_from(b.values_len).map_err(|_| {
                format!(
                    "'{}' {precision:?}: values_len {} does not fit usize",
                    entry.name, b.values_len
                )
            })?;
            let sbytes = joined.split_off(values_len);
            (joined, sbytes)
        } else {
            (
                self.read_range(precision, b.values_offset, b.values_len)?,
                self.read_range(precision, b.scales_offset, b.scales_len)?,
            )
        };
        let values: Vec<i8> = match precision {
            Precision::Q2 => unpack_crumbs(&vbytes, n),
            Precision::Q4 => unpack_nibbles(&vbytes, n),
            Precision::Q8 => vbytes.iter().map(|&b| i8::from_ne_bytes([b])).collect(),
            _ => return Err(format!("{precision:?} is not a quantized level")),
        };
        let scales: Vec<f32> = sbytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let per_scale = if precision == Precision::Q2 {
            KBLOCK
        } else {
            BLOCK
        };
        if values.len() != n || scales.len() != n / per_scale {
            return Err(format!("'{}' {precision:?} blob size mismatch", entry.name));
        }
        Ok((values, scales))
    }

    /// Build a device tensor for `entry` at `precision`. Quantized levels
    /// arrive through burn's canonical quantized `TensorData` (no
    /// re-quantization); float levels through the backend's float dtype.
    ///
    /// # Errors
    ///
    /// When the entry's rank is not `D`, or when the level cannot be read
    /// (see [`Self::read_quant`] and [`Self::read_floats`]).
    ///
    /// # Panics
    ///
    /// Only on an internal invariant: `Q4`/`Q8` always have a quant scheme.
    pub fn tensor<const D: usize>(
        &self,
        entry: &TensorEntry,
        precision: Precision,
        device: &Device,
    ) -> Result<Tensor<D>, String> {
        let shape: [usize; D] = entry.shape.clone().try_into().map_err(|_| {
            format!(
                "'{}' is rank {}, asked for {D}",
                entry.name,
                entry.shape.len()
            )
        })?;
        match precision {
            Precision::Q2 => {
                let (values, scales) = self.read_quant(entry, precision)?;
                let data = quantized_tensor_data(
                    &values,
                    &scales,
                    shape,
                    crate::nn::packed_gemv::kblock_scheme(),
                );
                Ok(Tensor::from_data(data, device))
            }
            Precision::Q4 | Precision::Q8 => {
                let (values, scales) = self.read_quant(entry, precision)?;
                let scheme: QuantScheme = precision
                    .policy()
                    .scheme()
                    .expect("quantized level has a scheme");
                let data = quantized_tensor_data(&values, &scales, shape, scheme);
                Ok(Tensor::from_data(data, device))
            }
            Precision::F16 | Precision::F32 => {
                let values = self.read_floats(entry, precision)?;
                let dtype = crate::backend::float_dtype(device);
                Ok(Tensor::from_data(
                    TensorData::new(values, shape),
                    (device, dtype),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_num::{f32_from_u32, f32_from_usize, trunc_i32};

    /// A tiny ternary checkpoint: one `PQ2_0` linear `blk.0.ffn_up.weight`
    /// [256, 256] (512 blocks of 34 B), one `PQ2_0` embedding [16, 128], one
    /// `F32` linear `blk.0.ffn_down.weight` [256, 256]; every offset lands
    /// 32-aligned. Returns the scratch root, the GGUF path, and the `PQ2_0`
    /// payload of the first linear.
    fn ternary_fixture(tag: &str) -> (PathBuf, PathBuf, Vec<u8>) {
        use crate::gguf::tests::TestGguf;
        let scale_bits = half::f16::from_f32(0.5).to_bits().to_le_bytes();
        let mut payload = Vec::new();
        for _ in 0..512 {
            payload.extend_from_slice(&scale_bits);
            payload.extend(std::iter::repeat_n(0b1001_0110u8, 32));
        }
        let emb_off = payload.len() as u64; // 17408, 32-aligned
        for _ in 0..16 {
            payload.extend_from_slice(&scale_bits);
            payload.extend(std::iter::repeat_n(0b0110_1001u8, 32));
        }
        let f32_off = payload.len() as u64; // 17952, 32-aligned
        payload.extend((0..65536u32).flat_map(|i| {
            let scaled = f32_from_u32(i % 17) * 0.1;
            (scaled - 0.8).to_le_bytes()
        }));
        let bytes = TestGguf::new()
            .kv_str("general.architecture", "test")
            .tensor("blk.0.ffn_up.weight", &[256, 256], 142, 0)
            .tensor("token_embd.weight", &[128, 16], 142, emb_off)
            .tensor("blk.0.ffn_down.weight", &[256, 256], 0, f32_off)
            .build_with_payload(&payload);
        let root = std::env::temp_dir().join(format!("mummu-pack-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("root");
        let gguf = root.join("t.gguf");
        std::fs::write(&gguf, &bytes).expect("gguf");
        payload.truncate(512 * 34);
        (root, gguf, payload)
    }

    fn fixture_action(info: &GgufTensorInfo) -> ImportAction {
        if info.name == "token_embd.weight" {
            ImportAction::Embedding
        } else {
            ImportAction::Linear
        }
    }

    /// The fixture's ternary linear at `level`, dequantized on the host.
    fn level_values(pack: &Pack, level: Precision) -> Vec<f32> {
        let entry = pack.entry("blk.0.ffn_up.weight").expect("entry");
        pack.tensor::<2>(entry, level, &crate::backend::cpu_device())
            .expect("tensor")
            .dequantize()
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32")
    }

    /// A ternary source stores only what carries information: the integer
    /// levels — the native one included — for a projection, the narrowest
    /// float level for the embedding; an ordinary float source keeps every
    /// level requested except the native ternary one.
    #[test]
    fn ternary_sources_skip_the_float_levels_they_cannot_use() {
        let _serial = crate::progress::test_serial();
        let (root, gguf, payload) = ternary_fixture("ternary");
        let manifest = import_gguf(
            &gguf,
            &root.join("pack"),
            &Precision::ALL,
            &|i| Some(fixture_action(i)),
            |_, _, _| {},
        )
        .expect("imports");
        let levels = |name: &str| -> Vec<Precision> {
            manifest
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("{name} in manifest"))
                .precisions
                .keys()
                .copied()
                .collect()
        };
        assert_eq!(
            levels("blk.0.ffn_up.weight"),
            vec![Precision::Q2, Precision::Q4, Precision::Q8]
        );
        assert_eq!(levels("token_embd.weight"), vec![Precision::F16]);
        assert_eq!(
            levels("blk.0.ffn_down.weight"),
            Precision::ALL[1..].to_vec()
        );
        // With one scale for every block, the integer copy is exact: every
        // stored value is ±d or 0 (real checkpoints mix scales across a
        // block's 32 output rows and lose ~5% at Q4 — see the doc).
        let pack = Pack::open(&root.join("pack")).expect("pack opens");
        let q4 = level_values(&pack, Precision::Q4);
        let want = crate::gguf::dequantize(crate::gguf::GgmlType::Pq20, &payload).expect("dequant");
        // Stored [in, out] = transposed; compare as a multiset per value class.
        assert_eq!(q4.len(), want.len());
        let mut got_codes: Vec<i32> = q4.iter().map(|v| trunc_i32((v / 0.5).round())).collect();
        let mut want_codes: Vec<i32> = want.iter().map(|v| trunc_i32((v / 0.5).round())).collect();
        got_codes.sort_unstable();
        want_codes.sort_unstable();
        assert_eq!(
            got_codes, want_codes,
            "the Q4 level reproduces the ternary values exactly"
        );
        for q in &q4 {
            assert!((q.abs() - 0.5).abs() < 1e-6 || q.abs() < 1e-6, "{q}");
        }
        // The native level IS the source, element for element, in the
        // stored [in, out] layout: transpose the codec's [out, in] values.
        let q2 = level_values(&pack, Precision::Q2);
        assert_eq!(
            q2,
            transpose(&want, 256, 256),
            "Q2 is the source, bit for bit"
        );
        let entry = pack.entry("blk.0.ffn_up.weight").expect("entry");
        assert_eq!(pack.read_f32(entry).expect("read_f32 decodes Q2 too"), q2);
        // A binary that predates the level still parses the manifest: the
        // level lives in the sidecar index only.
        let raw = std::fs::read_to_string(root.join("pack/manifest.json")).expect("manifest");
        assert!(
            !raw.to_ascii_lowercase().contains("\"q2\""),
            "manifest.json must not name q2"
        );
        assert!(root.join("pack").join(Q2_INDEX).is_file());
        let _ = std::fs::remove_dir_all(root);
    }

    /// A pack imported before the native level existed gains it in place —
    /// identical to an import's, only for the ternary-sourced linear, and
    /// only once.
    #[test]
    fn an_older_pack_gains_the_native_level_in_place() {
        let _serial = crate::progress::test_serial();
        let (root, gguf, payload) = ternary_fixture("upgrade");
        let old = root.join("old");
        let m = import_gguf(
            &gguf,
            &old,
            &[Precision::Q4, Precision::Q8],
            &|i| Some(fixture_action(i)),
            |_, _, _| {},
        )
        .expect("imports without q2");
        assert!(!m.precisions.contains(&Precision::Q2));
        assert_eq!(
            add_ternary_level(&old, &gguf, |_, _, _| {}).expect("adds"),
            1
        );
        assert_eq!(
            add_ternary_level(&old, &gguf, |_, _, _| {}).expect("idempotent"),
            0
        );
        let upgraded = Pack::open(&old).expect("opens");
        assert!(upgraded.manifest.precisions.contains(&Precision::Q2));
        let want = crate::gguf::dequantize(crate::gguf::GgmlType::Pq20, &payload).expect("dequant");
        assert_eq!(
            level_values(&upgraded, Precision::Q2),
            transpose(&want, 256, 256)
        );
        assert!(
            !upgraded
                .entry("blk.0.ffn_down.weight")
                .expect("float source")
                .precisions
                .contains_key(&Precision::Q2)
        );
        let _ = std::fs::remove_dir_all(root);
    }

    /// A pack from before its source was kept: taken over when it is the
    /// file's, left alone when the file is another one, also of the same
    /// size and header; and a pack set aside is found when its file is back.
    #[test]
    fn a_pack_is_found_by_the_file_it_was_made_from() {
        let _serial = crate::progress::test_serial();
        for levels in [&Precision::ALL[..], &[Precision::Q4, Precision::Q8]] {
            let (root, gguf, _) = ternary_fixture("source");
            let make = |to: &str| {
                import_gguf(&gguf, &root.join(to), levels, &|i| Some(fixture_action(i)), |_, _, _| {}).expect("imports");
                root.join(to)
            };
            let forget = |dir: &Path| {
                let mut p = Pack::open(dir).expect("opens");
                assert_eq!(p.manifest.source.take(), Some(source_of(&gguf)));
                p.save_manifest().expect("saved");
            };
            let noted = |dir: &Path| Pack::open(dir).expect("opens").manifest.source;
            let first = std::fs::read(&gguf).expect("read");

            assert_eq!(find(&root, &gguf), Ok(None));
            let dir = make("pack");
            assert_eq!(find(&root, &gguf), Ok(Some(dir.clone())));
            forget(&dir);
            assert_eq!(noted(&dir), None);
            assert_eq!(find(&root, &gguf), Ok(Some(dir.clone())));
            assert_eq!(noted(&dir), Some(source_of(&gguf)));

            // One value of the last matrix, as a fine-tune would.
            forget(&dir);
            let mut other = first.clone();
            let at = other.len() - 4;
            other[at..].copy_from_slice(&90f32.to_le_bytes());
            std::fs::write(&gguf, &other).expect("written");
            assert_eq!(find(&root, &gguf), Ok(None));
            assert!(Pack::is_pack(&dir) && noted(&dir).is_none(), "left as it was");

            assert_eq!(make_current(&make("pack.importing"), &root), Ok(dir.clone()));
            assert_eq!(find(&root, &gguf), Ok(Some(dir.clone())));
            assert!(Pack::is_pack(&root.join("pack.of-unknown")), "kept");
            // The one set aside with its source known comes back with it.
            let second = source_of(&gguf);
            std::fs::write(&gguf, &first).expect("written");
            assert_eq!(find(&root, &gguf), Ok(None));
            make_current(&make("pack.importing"), &root).expect("current");
            std::fs::write(&gguf, &other).expect("written");
            assert_eq!(find(&root, &gguf), Ok(Some(dir.clone())));
            assert_eq!(noted(&dir), Some(second));
            let _ = std::fs::remove_dir_all(root);
        }
    }

    /// The exact ternary encoder refuses anything it cannot reproduce bit
    /// for bit — a lossy Q2 must be impossible to store — and its codes
    /// survive the 2-bit packing, sign included.
    #[test]
    fn ternary_codes_are_exact_or_refused() {
        let (rows, cols) = (2 * KBLOCK, 16);
        // Per-column, per-group scales — the axis the pack's Q4 gets wrong.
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
        assert_eq!(unpack_crumbs(&pack_crumbs(&codes), codes.len()), codes);

        let mut off = vals.clone();
        off[5] *= 1.001;
        assert!(
            ternary_codes(&off, rows, cols).is_none(),
            "not a multiple of the scale"
        );
        let mut plus_two = vals;
        plus_two[0] = 2.0 * scale(0, 0); // the reserved +2 slot
        plus_two[cols] = scale(0, 0);
        assert!(
            ternary_codes(&plus_two, rows, cols).is_none(),
            "+2 does not fit Q2S"
        );
        assert!(
            ternary_codes(&[0.0; 64], 4, 16).is_none(),
            "rows must be whole groups"
        );
    }

    /// A pack read must return the SAME bytes whether they came off the
    /// blob or out of the `NVMe` cache, and the second read of a range must
    /// actually be served by the cache. This is the property that makes the
    /// tier safe to enable: placement affects speed, never contents.
    #[test]
    fn the_disk_cache_serves_the_second_read_and_returns_identical_bytes() {
        use std::io::Write;
        use std::sync::atomic::AtomicU64;
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("mummu-packdc-{}-{n}", std::process::id()));
        let pack_dir = root.join("pack");
        let cache_dir = root.join("cache");
        std::fs::create_dir_all(&pack_dir).expect("pack dir");

        // A blob of known bytes; the manifest is irrelevant to read_range.
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 253) as u8).collect();
        let mut f =
            std::fs::File::create(pack_dir.join(Precision::Q4.blob_name())).expect("blob file");
        f.write_all(&payload).expect("write blob");
        drop(f);

        let manifest = Manifest {
            version: PACK_VERSION,
            source: None,
            source_file: "t.gguf".into(),
            source_bytes: 0,
            architecture: "test".into(),
            precisions: vec![Precision::Q4],
            tensors: Vec::new(),
            ffn_partition: None,
        };
        let mut pack = Pack::new(pack_dir, manifest);
        pack.disk_cache =
            Some(crate::diskcache::DiskCache::open(&cache_dir, 1 << 20).expect("cache opens"));

        let first = pack.read_range(Precision::Q4, 64, 512).expect("first read");
        let (h0, m0, _, _) = pack.disk_cache().expect("cache").stats();
        assert_eq!(h0, 0, "first read cannot hit");
        assert_eq!(m0, 1, "first read is a miss");

        let second = pack
            .read_range(Precision::Q4, 64, 512)
            .expect("second read");
        let (h1, _, _, _) = pack.disk_cache().expect("cache").stats();
        assert_eq!(h1, 1, "second read is served by the cache");

        assert_eq!(first, second, "cached bytes are identical to blob bytes");
        assert_eq!(first, payload[64..576], "and identical to the file's bytes");

        let _ = std::fs::remove_dir_all(root);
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
    fn nibble_packing_roundtrips() {
        let vals: Vec<i8> = (-7..=7).chain([0, 7, -7, 3]).collect();
        let packed = pack_nibbles(&vals);
        assert_eq!(packed.len(), vals.len().div_ceil(2));
        assert_eq!(unpack_nibbles(&packed, vals.len()), vals);
    }

    #[test]
    fn precision_list_parses_and_dedups() {
        assert_eq!(
            Precision::parse_list("f32,q4,q8,q4").unwrap(),
            vec![Precision::Q4, Precision::Q8, Precision::F32]
        );
        assert!(Precision::parse_list("q3").is_err());
    }

    /// A quantized level written by the pack quantizer reconstructs to a
    /// burn tensor whose dequantized values match our own dequant exactly.
    #[test]
    fn canonical_quantized_tensor_data_roundtrip() {
        let device = crate::backend::cpu_device();
        for (p, rows, cols) in [
            (Precision::Q8, 32, 64),
            (Precision::Q4, 32, 64),
            // The real shape the 2B gate trips on — exercises burn's Q4 packing at scale.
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

    /// Append `vals` to both blobs as one entry stored at f32 and Q8.
    fn write_test_entry(
        f32w: &mut BlobWriter,
        q8w: &mut BlobWriter,
        name: &str,
        vals: &[f32],
        shape: Vec<usize>,
    ) -> TensorEntry {
        let last = *shape.last().unwrap();
        let fbytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (fo, fl) = f32w.append(&fbytes).unwrap();
        let (q, sc) = quantize_blocks(vals, last, Precision::Q8);
        let qb = i8_bytes(&q);
        let sb: Vec<u8> = sc.iter().flat_map(|s| s.to_le_bytes()).collect();
        let (qo, ql) = q8w.append(&qb).unwrap();
        let (so, sl) = q8w.append(&sb).unwrap();
        TensorEntry {
            name: name.into(),
            role: Role::Linear,
            shape,
            precisions: [
                (
                    Precision::F32,
                    Blob {
                        values_offset: fo,
                        values_len: fl,
                        scales_offset: 0,
                        scales_len: 0,
                    },
                ),
                (
                    Precision::Q8,
                    Blob {
                        values_offset: qo,
                        values_len: ql,
                        scales_offset: so,
                        scales_len: sl,
                    },
                ),
            ]
            .into_iter()
            .collect(),
        }
    }

    /// Every `(start, len)` column range of `got` (a `[rows, Σ len]` slab)
    /// matches the `[rows, cols]` `source` within `tol`.
    fn assert_cols_match(
        got: &[f32],
        source: &[f32],
        rows: usize,
        cols: usize,
        ranges: &[(usize, usize)],
        tol: f32,
        what: &str,
    ) {
        let width: usize = ranges.iter().map(|r| r.1).sum();
        for r in 0..rows {
            for (k, &(start, len)) in ranges.iter().enumerate() {
                let base: usize = ranges[..k].iter().map(|x| x.1).sum();
                for j in 0..len {
                    let want = source[r * cols + start + j];
                    assert!(
                        (got[r * width + base + j] - want).abs() < tol,
                        "{what} r{r} j{j}"
                    );
                }
            }
        }
    }

    #[test]
    fn column_and_row_slices_round_trip_through_a_written_pack() {
        // Build a tiny two-tensor pack by hand, then slice cluster ranges
        // back out at f32 and Q8 and compare to the source rows/columns.
        let dir = std::env::temp_dir().join(format!("mummu-pack-slice-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (rows, cols) = (64usize, 128usize); // both dims multiples of BLOCK
        let gate: Vec<f32> = (0..rows * cols)
            .map(|i| (f32_from_usize(i) * 0.017).sin())
            .collect();
        let down: Vec<f32> = (0..cols * rows)
            .map(|i| (f32_from_usize(i) * 0.023).cos())
            .collect();
        // Write f32 and Q8 blobs with two entries.
        let mut f32w = BlobWriter {
            file: std::io::BufWriter::new(std::fs::File::create(dir.join("f32.bin")).unwrap()),
            len: 0,
            unsynced: 0,
        };
        let mut q8w = BlobWriter {
            file: std::io::BufWriter::new(std::fs::File::create(dir.join("q8.bin")).unwrap()),
            len: 0,
            unsynced: 0,
        };
        let ge = write_test_entry(&mut f32w, &mut q8w, "gate", &gate, vec![rows, cols]);
        let de = write_test_entry(&mut f32w, &mut q8w, "down", &down, vec![cols, rows]);
        f32w.file.flush().unwrap();
        q8w.file.flush().unwrap();
        let manifest = Manifest {
            version: PACK_VERSION,
            source: None,
            source_file: String::new(),
            source_bytes: 0,
            architecture: "test".into(),
            precisions: vec![Precision::F32, Precision::Q8],
            tensors: vec![ge.clone(), de.clone()],
            ffn_partition: None,
        };
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
        // No header.gguf here — construct Pack directly.
        let pack = Pack::new(dir.clone(), manifest);
        let device = crate::backend::cpu_device();
        // Columns [32,32) and [96,32) of gate → [rows, 64].
        let ranges = [(32usize, 32usize), (96, 32)];
        let cslab = pack
            .tensor_cols(&ge, Precision::F32, &ranges, &device)
            .unwrap();
        assert_eq!(cslab.dims(), [rows, 64]);
        let got = cslab.into_data().try_to_vec::<f32>().unwrap();
        assert_cols_match(&got, &gate, rows, cols, &ranges, 1e-6, "col f32");
        // Same ranges as rows of down → [64, rows].
        let rslab = pack
            .tensor_rows(&de, Precision::F32, &ranges, &device)
            .unwrap();
        assert_eq!(rslab.dims(), [64, rows]);
        let gotr = rslab.into_data().try_to_vec::<f32>().unwrap();
        for (k, &(start, len)) in ranges.iter().enumerate() {
            let base: usize = ranges[..k].iter().map(|x| x.1).sum();
            for i in 0..len {
                for c in 0..rows {
                    let want = down[(start + i) * rows + c];
                    assert!(
                        (gotr[(base + i) * rows + c] - want).abs() < 1e-6,
                        "row f32 i{i} c{c}"
                    );
                }
            }
        }
        // Q8 column slice dequantizes close to the source.
        let cq = pack
            .tensor_cols(&ge, Precision::Q8, &ranges, &device)
            .unwrap();
        let dq = cq.dequantize().into_data().try_to_vec::<f32>().unwrap();
        assert_cols_match(&dq, &gate, rows, cols, &ranges, 0.05, "col q8");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
