//! Grouped ragged $2^a / 2^a + 2^b$ GPU expert kernels and indirect dispatch.
//!
//! Every active expert's ragged [`ExpertWidth`] decomposes via [`ExpertWidth::tiles`] into
//! at most two exact power-of-2 tiles `(tile_a, tile_b)` with **zero padding bytes** and
//! clean `expert_selection_only = true` accumulation (weight `1.0` per active expert).
//!
//! - **Indirect dispatch** ([`RaggedDispatchEntry`], [`RaggedDispatchTable`]): packs
//!   `(expert_id, byte_offset, tile_a, tile_b, weight)` for every active non-zero expert so
//!   a single grouped launch executes mixed ragged widths across CUDA, Vulkan SPIR-V/WGSL,
//!   Metal, and ROCm via CubeCL (`#[backend_extension]`).
//! - **All `.mummu` v2 precision tiers** ([`RaggedPrecision`]): `Q4_0`, `Q5_0`, `Q8_0`,
//!   `Q4_K`, `Q5_K`, `Q6_K`, unified 2-bit ternary `Q2`, `Mxfp4`, `F16`, `Bf16`, and `F32`,
//!   plus gated FFN, gateless FFN, Conv1d, and LSTM expert kinds ([`RaggedExpertKind`]).
//! - **Large-prefill batching** ([`PrefillUploadBatch`]): for `ubatch >= 32`, stages only
//!   the active experts into page-aligned pinned host RAM and runs tiled grouped GEMM so
//!   each input tile is read once and reused across all active experts' `(tile_a, tile_b)`
//!   tiles, supporting both `F32` and `F16` accumulation.

use std::alloc::{Layout, alloc, dealloc};
use std::collections::HashSet;

use burn::backend::Backend;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "rocm")]
use burn::backend::Rocm;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::Wgpu;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, Device, FloatDType, Int, Tensor, TensorData, activation};
use mummu_format::{ExpertWidth, Precision};

use super::Activation;
use super::kquant::Kind;
use super::kquant_gpu::{Q2_CODE, blocks_supported};

/// Minimum micro-batch size (`ubatch`) for engaging [`PrefillUploadBatch`].
pub const PREFILL_UBATCH_THRESHOLD: usize = 32;

/// Default token tile size along `M` for tiled grouped prefill GEMM.
pub const DEFAULT_TOKEN_TILE: usize = 32;

/// Bit flags passed into the grouped ragged CubeCL kernel.
const FLAG_GATED: u32 = 1 << 0;
const FLAG_HAS_BIAS: u32 = 1 << 1;

/// All `.mummu` v2 weight precision tiers supported by the grouped ragged GPU path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RaggedPrecision {
    Q4_0,
    Q5_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    /// Unified 2-bit ternary (`Q2`): `(code - 1) * d` with 2-bit LSB-first packed codes.
    Q2,
    Mxfp4,
    F16,
    Bf16,
    F32,
}

impl RaggedPrecision {
    /// Map to the `.mummu` v2 manifest [`Precision`] tier.
    #[must_use]
    pub const fn to_format_precision(self) -> Precision {
        match self {
            Self::Q2 => Precision::Q2,
            Self::Q4_0 | Self::Q4_K | Self::Mxfp4 => Precision::Q4,
            Self::Q5_0 | Self::Q5_K => Precision::Q5,
            Self::Q6_K => Precision::Q6,
            Self::Q8_0 => Precision::Q8,
            Self::F16 => Precision::F16,
            Self::Bf16 => Precision::Bf16,
            Self::F32 => Precision::F32,
        }
    }

    /// Default [`RaggedPrecision`] for a `.mummu` v2 [`Precision`] tier.
    #[must_use]
    pub const fn from_format_precision(p: Precision) -> Self {
        match p {
            Precision::Q2 => Self::Q2,
            Precision::Q4 => Self::Q4_K,
            Precision::Q5 => Self::Q5_K,
            Precision::Q6 => Self::Q6_K,
            Precision::Q8 => Self::Q8_0,
            Precision::F16 => Self::F16,
            Precision::Bf16 => Self::Bf16,
            Precision::F32 => Self::F32,
        }
    }

    /// Construct from a native k-quant [`Kind`].
    #[must_use]
    pub const fn from_kquant_kind(kind: Kind) -> Self {
        match kind {
            Kind::Q4K => Self::Q4_K,
            Kind::Q5K => Self::Q5_K,
            Kind::Q6K => Self::Q6_K,
            Kind::Q80 => Self::Q8_0,
            Kind::Q40 => Self::Q4_0,
            Kind::Q50 => Self::Q5_0,
            Kind::Mxfp4 => Self::Mxfp4,
        }
    }

    /// Kernel comptime code aligned with [`super::kquant_gpu`].
    #[must_use]
    pub const fn kernel_code(self) -> u32 {
        match self {
            Self::Q4_K => 0,
            Self::Q5_K => 1,
            Self::Q6_K => 2,
            Self::Q8_0 => 3,
            Self::Q4_0 => 4,
            Self::Q5_0 => 5,
            Self::Mxfp4 => 6,
            Self::F16 => 7,
            Self::Bf16 => 8,
            Self::F32 => 9,
            Self::Q2 => Q2_CODE,
        }
    }

    /// Elements per quantization block (1 for unquantized floats).
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Mxfp4 | Self::Q2 => 32,
            Self::F16 | Self::Bf16 | Self::F32 => 1,
        }
    }

    /// Exact storage bytes per block (zero padding).
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Mxfp4 => 17,
            // 2-byte f16 scale + 8 bytes (32 x 2-bit codes).
            Self::Q2 => 10,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// Exact byte length of one row of `cols` elements with **zero padding**.
    ///
    /// For `Q2`, sub-32 ragged widths (`2, 3, 4, 6, 8, 12, 16, 24`) pack into
    /// `2 + ceil(rem / 4)` bytes without rounding up to 32 elements.
    #[must_use]
    pub const fn exact_row_bytes(self, cols: usize) -> u64 {
        if cols == 0 {
            return 0;
        }
        match self {
            Self::F32 => (cols * 4) as u64,
            Self::F16 | Self::Bf16 => (cols * 2) as u64,
            Self::Q2 => {
                let full = cols / 32;
                let rem = cols % 32;
                let tail = if rem > 0 { 2 + rem.div_ceil(4) } else { 0 };
                (full * 10 + tail) as u64
            }
            Self::Q4_0 | Self::Q5_0 | Self::Q8_0 | Self::Mxfp4 | Self::Q4_K | Self::Q5_K | Self::Q6_K => {
                let blocks = cols.div_ceil(self.block_elements());
                (blocks * self.block_bytes()) as u64
            }
        }
    }

    /// Exact byte length of a `[rows, cols]` matrix with zero inter-row padding.
    #[must_use]
    pub const fn exact_matrix_bytes(self, rows: usize, cols: usize) -> u64 {
        (rows as u64).saturating_mul(self.exact_row_bytes(cols))
    }

    /// Corresponding [`crate::gguf::GgmlType`] for block-quantized k-quant tiers.
    #[must_use]
    pub const fn ggml_type(self) -> Option<crate::gguf::GgmlType> {
        use crate::gguf::GgmlType as G;
        match self {
            Self::Q4_0 => Some(G::Q40),
            Self::Q5_0 => Some(G::Q50),
            Self::Q8_0 => Some(G::Q80),
            Self::Q4_K => Some(G::Q4K),
            Self::Q5_K => Some(G::Q5K),
            Self::Q6_K => Some(G::Q6K),
            Self::Mxfp4 => Some(G::Mxfp4),
            Self::Q2 | Self::F16 | Self::Bf16 | Self::F32 => None,
        }
    }
}

/// Encode a slice of `f32` values into unified 2-bit ternary `Q2` bytes with zero padding.
///
/// Each block of up to 32 elements stores an `f16` scale `d` (2 bytes) followed by
/// `ceil(n / 4)` bytes of 2-bit LSB-first codes in `{0, 1, 2}` decoding `(code - 1) * d`
/// (`0 -> -d`, `1 -> 0`, `2 -> +d`).
#[must_use]
pub fn encode_q2_row(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(RaggedPrecision::Q2.exact_row_bytes(vals.len()) as usize);
    for chunk in vals.chunks(32) {
        let abs_max = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = half::f16::from_f32(abs_max);
        let d_f32 = f32::from(d);
        out.extend_from_slice(&d.to_bits().to_le_bytes());
        let n_bytes = chunk.len().div_ceil(4);
        for b in 0..n_bytes {
            let mut byte = 0u8;
            for lane in 0..4 {
                let idx = b * 4 + lane;
                let code = if idx < chunk.len() && d_f32 > 0.0 {
                    let norm = chunk[idx] / d_f32;
                    if norm < -0.5 {
                        0u8
                    } else if norm > 0.5 {
                        2u8
                    } else {
                        1u8
                    }
                } else {
                    1u8
                };
                byte |= code << (2 * lane);
            }
            out.push(byte);
        }
    }
    debug_assert_eq!(out.len() as u64, RaggedPrecision::Q2.exact_row_bytes(vals.len()));
    out
}

/// Decode a `Q2` row of `cols` elements back to `f32`.
#[must_use]
pub fn decode_q2_row(bytes: &[u8], cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(cols);
    let mut cursor = 0usize;
    let mut remaining = cols;
    while remaining > 0 {
        let n = remaining.min(32);
        let d = f32::from(half::f16::from_bits(u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]])));
        cursor += 2;
        let n_bytes = n.div_ceil(4);
        for b in 0..n_bytes {
            let packed = bytes[cursor + b];
            for lane in 0..4 {
                if b * 4 + lane < n {
                    let code = i32::from((packed >> (2 * lane)) & 3) - 1;
                    out.push(d * code as f32);
                }
            }
        }
        cursor += n_bytes;
        remaining -= n;
    }
    out
}

/// Encode a row of `f32` values into `precision` bytes (`F32`, `F16`, `Bf16`, or `Q2`).
///
/// # Panics
/// Panics if called for a k-quant block format (`Q4_0..Q6_K`, `Mxfp4`), which must be
/// supplied as pre-quantized file blocks via [`RaggedExpertBank::from_raw_ffn`].
#[must_use]
pub fn encode_row(precision: RaggedPrecision, vals: &[f32]) -> Vec<u8> {
    match precision {
        RaggedPrecision::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        RaggedPrecision::F16 => vals.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect(),
        RaggedPrecision::Bf16 => vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes()).collect(),
        RaggedPrecision::Q2 => encode_q2_row(vals),
        other => panic!("encode_row supports F32/F16/Bf16/Q2 directly; supply pre-quantized blocks for {other:?}"),
    }
}

/// Decode a packed matrix `[rows, cols]` stored in `precision` into row-major `f32`.
///
/// # Errors
/// Returns an error if `bytes` does not have the exact expected byte length or if k-quant
/// dequantization fails.
pub fn decode_matrix_to_f32(precision: RaggedPrecision, bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let want = precision.exact_matrix_bytes(rows, cols) as usize;
    if bytes.len() != want {
        return Err(format!("{precision:?} [{rows}, {cols}] expects {want} bytes, got {}", bytes.len()));
    }
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let row_bytes = precision.exact_row_bytes(cols) as usize;
    match precision {
        RaggedPrecision::F32 => {
            let mut out = Vec::with_capacity(rows * cols);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        RaggedPrecision::F16 => {
            let mut out = Vec::with_capacity(rows * cols);
            for chunk in bytes.chunks_exact(2) {
                out.push(f32::from(half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]]))));
            }
            Ok(out)
        }
        RaggedPrecision::Bf16 => {
            let mut out = Vec::with_capacity(rows * cols);
            for chunk in bytes.chunks_exact(2) {
                out.push(f32::from(half::bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]]))));
            }
            Ok(out)
        }
        RaggedPrecision::Q2 => {
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                out.extend_from_slice(&decode_q2_row(slice, cols));
            }
            Ok(out)
        }
        other => {
            let ty = other.ggml_type().ok_or_else(|| format!("missing ggml type for {other:?}"))?;
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let decoded = crate::gguf::dequantize(ty, slice).map_err(|e| format!("{other:?} decode failed: {e}"))?;
                out.extend_from_slice(&decoded[..cols]);
            }
            Ok(out)
        }
    }
}

/// Indirect dispatch entry for a single active expert in a grouped ragged GPU launch.
///
/// Decomposes the expert's ragged [`ExpertWidth`] into at most two exact power-of-2 tiles
/// `(tile_a, tile_b)` starting at `byte_offset` with zero padding bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaggedDispatchEntry {
    pub expert_id: u32,
    pub byte_offset: u64,
    pub tile_a: u32,
    pub tile_b: u32,
    pub weight: f32,
}

impl RaggedDispatchEntry {
    /// Total active neuron/channel width (`tile_a + tile_b`).
    #[must_use]
    pub const fn width(&self) -> usize {
        (self.tile_a + self.tile_b) as usize
    }

    /// Whether this entry executes any units (`tile_a > 0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.tile_a > 0
    }

    /// Number of power-of-2 tiles (`0`, `1`, or `2`).
    #[must_use]
    pub const fn tile_count(&self) -> usize {
        if self.tile_a == 0 {
            0
        } else if self.tile_b == 0 {
            1
        } else {
            2
        }
    }
}

/// Device-resident indirect dispatch buffers for single-launch grouped GPU execution.
#[derive(Debug, Clone)]
pub struct DeviceDispatchTable {
    /// `[n_active * 4]` u32: `[expert_id, unit_offset, tile_a, tile_b]` per active entry.
    pub meta: Tensor<1, Int>,
    /// `[n_active]` f32: accumulation weight (`1.0` under `expert_selection_only`).
    pub weights: Tensor<1>,
    /// Number of active entries.
    pub n_active: usize,
    /// Total active units across all entries.
    pub total_active_units: usize,
    /// Maximum single-expert unit count (`max(tile_a + tile_b)`).
    pub max_expert_units: usize,
}

/// Indirect dispatch table mapping active experts to exact `(byte_offset, tile_a, tile_b)`
/// power-of-2 tile pairs with zero padding bytes.
#[derive(Debug, Clone)]
pub struct RaggedDispatchTable {
    entries: Vec<RaggedDispatchEntry>,
    unit_offsets: Vec<u32>,
    total_bytes: u64,
    total_active_units: usize,
    expert_selection_only: bool,
}

impl RaggedDispatchTable {
    /// Build an indirect dispatch table from expert widths, active `(expert_id, router_weight)`
    /// selections, and precomputed per-expert byte offsets.
    ///
    /// Experts with [`ExpertWidth::SKIP`] (`width == 0`) are omitted cleanly (zero units,
    /// zero bytes read). When `expert_selection_only` is `true`, every active expert receives
    /// exact weight `1.0`.
    ///
    /// # Errors
    /// Returns an error if `widths.len() != expert_byte_offsets.len()` or an active
    /// `expert_id` is out of bounds.
    pub fn build(
        widths: &[ExpertWidth],
        active: &[(u32, f32)],
        expert_byte_offsets: &[u64],
        expert_byte_lens: &[u64],
        expert_selection_only: bool,
    ) -> Result<Self, String> {
        if widths.len() != expert_byte_offsets.len() || widths.len() != expert_byte_lens.len() {
            return Err(format!(
                "widths ({}), offsets ({}), and lens ({}) must match",
                widths.len(),
                expert_byte_offsets.len(),
                expert_byte_lens.len()
            ));
        }

        // Precompute exact zero-padding unit offsets across all experts in bank order.
        let mut all_unit_offsets = Vec::with_capacity(widths.len());
        let mut u_cursor = 0usize;
        for w in widths {
            all_unit_offsets.push(u32::try_from(u_cursor).map_err(|_| "unit offset overflow".to_string())?);
            u_cursor += w.get();
        }

        let mut entries = Vec::with_capacity(active.len());
        let mut unit_offsets = Vec::with_capacity(active.len());
        let mut total_bytes = 0u64;
        let mut total_active_units = 0usize;

        for &(expert_id, router_weight) in active {
            let idx = expert_id as usize;
            let width = *widths.get(idx).ok_or_else(|| format!("expert_id {expert_id} out of range (len {})", widths.len()))?;
            if width == ExpertWidth::SKIP {
                continue;
            }
            let (tile_a, tile_b) = width.tiles();
            debug_assert!(tile_a.is_power_of_two(), "tile_a must be a power of 2");
            debug_assert!(tile_b == 0 || tile_b.is_power_of_two(), "tile_b must be 0 or a power of 2");
            debug_assert_eq!(tile_a + tile_b, width.get(), "exact zero-padding decomposition");

            let weight = if expert_selection_only { 1.0 } else { router_weight };
            entries.push(RaggedDispatchEntry {
                expert_id,
                byte_offset: expert_byte_offsets[idx],
                tile_a: u32::try_from(tile_a).map_err(|_| "tile_a overflow".to_string())?,
                tile_b: u32::try_from(tile_b).map_err(|_| "tile_b overflow".to_string())?,
                weight,
            });
            unit_offsets.push(all_unit_offsets[idx]);
            total_bytes = total_bytes.saturating_add(expert_byte_lens[idx]);
            total_active_units += width.get();
        }

        Ok(Self {
            entries,
            unit_offsets,
            total_bytes,
            total_active_units,
            expert_selection_only,
        })
    }

    /// Build a table assuming experts are packed contiguously with zero padding bytes.
    ///
    /// # Errors
    /// Returns an error if `widths.len() != expert_byte_lens.len()` or an active
    /// `expert_id` is out of bounds.
    pub fn build_contiguous(
        widths: &[ExpertWidth],
        active: &[(u32, f32)],
        expert_byte_lens: &[u64],
        expert_selection_only: bool,
    ) -> Result<Self, String> {
        let mut offsets = Vec::with_capacity(expert_byte_lens.len());
        let mut cursor = 0u64;
        for &len in expert_byte_lens {
            offsets.push(cursor);
            cursor = cursor.saturating_add(len);
        }
        Self::build(widths, active, &offsets, expert_byte_lens, expert_selection_only)
    }

    /// Dispatch entries in active execution order.
    #[must_use]
    pub fn entries(&self) -> &[RaggedDispatchEntry] {
        &self.entries
    }

    /// Exact packed unit offset of each active entry inside the bank.
    #[must_use]
    pub fn unit_offsets(&self) -> &[u32] {
        &self.unit_offsets
    }

    /// Total active bytes referenced by this dispatch table (zero padding).
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Total active neurons/channels across all dispatched entries.
    #[must_use]
    pub const fn total_active_units(&self) -> usize {
        self.total_active_units
    }

    /// Padding bytes introduced by ragged power-of-2 tile decomposition (always `0`).
    #[must_use]
    pub const fn padding_bytes(&self) -> u64 {
        0
    }

    /// Whether `expert_selection_only = true` was applied (weight `1.0` per active expert).
    #[must_use]
    pub const fn expert_selection_only(&self) -> bool {
        self.expert_selection_only
    }

    /// Upload the indirect dispatch table to `device` for single-launch GPU execution.
    #[must_use]
    pub fn to_device_buffers(&self, device: &Device) -> DeviceDispatchTable {
        let n_active = self.entries.len();
        let mut meta = Vec::with_capacity(n_active.max(1) * 4);
        let mut weights = Vec::with_capacity(n_active.max(1));
        let mut max_expert_units = 0usize;

        for (entry, &unit_off) in self.entries.iter().zip(&self.unit_offsets) {
            meta.push(entry.expert_id);
            meta.push(unit_off);
            meta.push(entry.tile_a);
            meta.push(entry.tile_b);
            weights.push(entry.weight);
            max_expert_units = max_expert_units.max(entry.width());
        }
        if n_active == 0 {
            meta.extend_from_slice(&[0u32; 4]);
            weights.push(0.0f32);
        }

        let meta_len = meta.len();
        let w_len = weights.len();
        DeviceDispatchTable {
            meta: Tensor::<1, Int>::from_data(TensorData::new(meta, [meta_len]), (device, DType::U32)),
            weights: Tensor::<1>::from_data(TensorData::new(weights, [w_len]), (device, DType::F32)),
            n_active,
            total_active_units: self.total_active_units,
            max_expert_units,
        }
    }
}

/// Architecture kind of a ragged expert bank on GPU.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RaggedExpertKind {
    /// Gated FFN (`act(x · W_gate) ⊙ (x · W_up + b_up) · W_down`).
    GatedFfn { activation: Activation },
    /// Gateless FFN (`act(x · W_up + b_up) · W_down`).
    GatelessFfn { activation: Activation },
    /// 1D convolution channel expert (`conv1d -> act -> pointwise down`).
    Conv1d {
        kernel_size: usize,
        stride: usize,
        padding: usize,
        activation: Activation,
    },
    /// Recurrent LSTM cell expert (`4 * width` gate projection + cell update + output projection).
    Lstm,
}

/// Contiguous zero-padding bank of ragged experts supporting all `.mummu` v2 precisions
/// and expert kinds (`GatedFfn`, `GatelessFfn`, `Conv1d`, `Lstm`).
#[derive(Debug, Clone)]
pub struct RaggedExpertBank {
    widths: Vec<ExpertWidth>,
    precision: RaggedPrecision,
    kind: RaggedExpertKind,
    in_dim: usize,
    out_dim: usize,
    /// Per-expert packed byte offset (for `up` / primary projection, contiguous with zero padding).
    expert_byte_offsets: Vec<u64>,
    /// Per-expert total packed byte length across all projections of that expert.
    expert_byte_lens: Vec<u64>,
    /// Per-expert unit offset in `[0..total_units)`.
    expert_unit_offsets: Vec<usize>,
    total_units: usize,
    /// Raw packed bytes for gate projection (`[total_units, in_dim]`, empty if gateless/conv/lstm).
    gate_bytes: Vec<u8>,
    /// Raw packed bytes for up/primary projection:
    /// - FFN: `[total_units, in_dim]`
    /// - Conv1d: `[total_units, in_dim * kernel_size]`
    /// - LSTM: `W_ih` packed per expert `[4 * width, in_dim]`
    up_bytes: Vec<u8>,
    /// Raw packed bytes for down/output projection:
    /// - FFN / Conv1d / LSTM: per expert `[out_dim, width]` packed contiguously.
    down_bytes: Vec<u8>,
    /// Optional f32 bias (`[total_units]` for FFN/Conv1d, `[4 * total_units]` for LSTM).
    bias: Option<Vec<f32>>,
    /// Optional recurrent `W_hh` raw packed bytes for LSTM (`per expert [4 * width, width]`).
    hh_bytes: Vec<u8>,
}

impl RaggedExpertBank {
    /// Construct a gated or gateless FFN bank from per-expert `f32` weights, encoding into
    /// `precision` (`F32`, `F16`, `Bf16`, or `Q2`) with zero padding bytes.
    ///
    /// - `gates`: `Some(per_expert_gate)` where each slice has `width * in_dim` elements, or `None` for gateless.
    /// - `ups`: per-expert `up` weights, each `width * in_dim` elements.
    /// - `downs`: per-expert `down` weights, each `out_dim * width` elements (row-major `[out_dim, width]`).
    /// - `up_biases`: optional per-expert `up` biases, each `width` elements.
    ///
    /// # Errors
    /// Returns an error on mismatched expert counts or slice lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_ffn(
        widths: Vec<ExpertWidth>,
        precision: RaggedPrecision,
        activation: Activation,
        in_dim: usize,
        out_dim: usize,
        gates: Option<&[&[f32]]>,
        ups: &[&[f32]],
        downs: &[&[f32]],
        up_biases: Option<&[&[f32]]>,
    ) -> Result<Self, String> {
        let n = widths.len();
        if ups.len() != n || downs.len() != n {
            return Err("expert count mismatch between widths, ups, and downs".into());
        }
        if let Some(g) = gates
            && g.len() != n
        {
            return Err("expert count mismatch for gates".into());
        }
        if let Some(b) = up_biases
            && b.len() != n
        {
            return Err("expert count mismatch for up_biases".into());
        }

        let mut gate_bytes = Vec::new();
        let mut up_bytes = Vec::new();
        let mut down_bytes = Vec::new();
        let mut bias_vec = up_biases.map(|_| Vec::new());

        let mut expert_byte_offsets = Vec::with_capacity(n);
        let mut expert_byte_lens = Vec::with_capacity(n);
        let mut expert_unit_offsets = Vec::with_capacity(n);
        let mut total_units = 0usize;
        let mut byte_cursor = 0u64;

        for e in 0..n {
            let w = widths[e].get();
            expert_unit_offsets.push(total_units);
            expert_byte_offsets.push(byte_cursor);
            total_units += w;

            if ups[e].len() != w * in_dim {
                return Err(format!("expert {e} up len {} != {} * {in_dim}", ups[e].len(), w));
            }
            if downs[e].len() != out_dim * w {
                return Err(format!("expert {e} down len {} != {out_dim} * {}", downs[e].len(), w));
            }

            let mut e_bytes = 0u64;
            if let Some(g) = gates {
                if g[e].len() != w * in_dim {
                    return Err(format!("expert {e} gate len {} != {} * {in_dim}", g[e].len(), w));
                }
                for r in 0..w {
                    let enc = encode_row(precision, &g[e][r * in_dim..(r + 1) * in_dim]);
                    e_bytes += enc.len() as u64;
                    gate_bytes.extend_from_slice(&enc);
                }
            }
            for r in 0..w {
                let enc = encode_row(precision, &ups[e][r * in_dim..(r + 1) * in_dim]);
                e_bytes += enc.len() as u64;
                up_bytes.extend_from_slice(&enc);
            }
            for r in 0..out_dim {
                let enc = encode_row(precision, &downs[e][r * w..(r + 1) * w]);
                e_bytes += enc.len() as u64;
                down_bytes.extend_from_slice(&enc);
            }
            if let (Some(src), Some(dst)) = (up_biases, bias_vec.as_mut()) {
                if src[e].len() != w {
                    return Err(format!("expert {e} bias len {} != {w}", src[e].len()));
                }
                dst.extend_from_slice(src[e]);
            }

            expert_byte_lens.push(e_bytes);
            byte_cursor = byte_cursor.saturating_add(e_bytes);
        }

        let kind = if gates.is_some() {
            RaggedExpertKind::GatedFfn { activation }
        } else {
            RaggedExpertKind::GatelessFfn { activation }
        };

        Ok(Self {
            widths,
            precision,
            kind,
            in_dim,
            out_dim,
            expert_byte_offsets,
            expert_byte_lens,
            expert_unit_offsets,
            total_units,
            gate_bytes,
            up_bytes,
            down_bytes,
            bias: bias_vec,
            hh_bytes: Vec::new(),
        })
    }

    /// Construct a bank from pre-packed raw bytes in **any** [`RaggedPrecision`] tier
    /// (including `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Mxfp4`, `Q2`, `F16`, `Bf16`, `F32`).
    ///
    /// # Errors
    /// Returns an error if any raw byte slice does not match the exact zero-padding byte length.
    #[allow(clippy::too_many_arguments)]
    pub fn from_raw_ffn(
        widths: Vec<ExpertWidth>,
        precision: RaggedPrecision,
        activation: Activation,
        in_dim: usize,
        out_dim: usize,
        gate_bytes: Option<Vec<u8>>,
        up_bytes: Vec<u8>,
        down_bytes: Vec<u8>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, String> {
        let n = widths.len();
        let mut expert_byte_offsets = Vec::with_capacity(n);
        let mut expert_byte_lens = Vec::with_capacity(n);
        let mut expert_unit_offsets = Vec::with_capacity(n);
        let mut total_units = 0usize;
        let mut expected_up = 0u64;
        let mut expected_down = 0u64;
        let mut byte_cursor = 0u64;

        for w in &widths {
            let wu = w.get();
            expert_unit_offsets.push(total_units);
            expert_byte_offsets.push(byte_cursor);
            total_units += wu;

            let up_len = precision.exact_matrix_bytes(wu, in_dim);
            let down_len = precision.exact_matrix_bytes(out_dim, wu);
            let gate_len = if gate_bytes.is_some() { up_len } else { 0 };
            let e_len = gate_len + up_len + down_len;

            expected_up += up_len;
            expected_down += down_len;
            expert_byte_lens.push(e_len);
            byte_cursor = byte_cursor.saturating_add(e_len);
        }

        if up_bytes.len() as u64 != expected_up {
            return Err(format!("up_bytes len {} != expected {expected_up}", up_bytes.len()));
        }
        if down_bytes.len() as u64 != expected_down {
            return Err(format!("down_bytes len {} != expected {expected_down}", down_bytes.len()));
        }
        if let Some(ref g) = gate_bytes
            && g.len() as u64 != expected_up
        {
            return Err(format!("gate_bytes len {} != expected {expected_up}", g.len()));
        }
        if let Some(ref b) = bias
            && b.len() != total_units
        {
            return Err(format!("bias len {} != total_units {total_units}", b.len()));
        }

        let kind = if gate_bytes.is_some() {
            RaggedExpertKind::GatedFfn { activation }
        } else {
            RaggedExpertKind::GatelessFfn { activation }
        };

        Ok(Self {
            widths,
            precision,
            kind,
            in_dim,
            out_dim,
            expert_byte_offsets,
            expert_byte_lens,
            expert_unit_offsets,
            total_units,
            gate_bytes: gate_bytes.unwrap_or_default(),
            up_bytes,
            down_bytes,
            bias,
            hh_bytes: Vec::new(),
        })
    }

    /// Construct a 1D convolution channel-expert bank from per-expert `f32` weights.
    ///
    /// - `conv_weights`: per-expert `[width, in_channels * kernel_size]`
    /// - `down_weights`: per-expert `[out_channels, width]`
    /// - `conv_biases`: optional per-expert `[width]`
    ///
    /// # Errors
    /// Returns an error on mismatched counts or lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_conv1d(
        widths: Vec<ExpertWidth>,
        precision: RaggedPrecision,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        activation: Activation,
        conv_weights: &[&[f32]],
        down_weights: &[&[f32]],
        conv_biases: Option<&[&[f32]]>,
    ) -> Result<Self, String> {
        let mut bank = Self::from_f32_ffn(
            widths,
            precision,
            activation,
            in_channels * kernel_size,
            out_channels,
            None,
            conv_weights,
            down_weights,
            conv_biases,
        )?;
        bank.in_dim = in_channels;
        bank.kind = RaggedExpertKind::Conv1d {
            kernel_size,
            stride,
            padding,
            activation,
        };
        Ok(bank)
    }

    /// Construct an LSTM expert bank from per-expert `f32` weights.
    ///
    /// - `w_ih`: per-expert `[4 * width, in_dim]` (gate order `[i, f, g, o]`)
    /// - `w_hh`: per-expert `[4 * width, width]`
    /// - `proj_out`: per-expert `[out_dim, width]`
    /// - `biases`: optional per-expert `[4 * width]`
    ///
    /// # Errors
    /// Returns an error on mismatched counts or lengths.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_lstm(
        widths: Vec<ExpertWidth>,
        precision: RaggedPrecision,
        in_dim: usize,
        out_dim: usize,
        w_ih: &[&[f32]],
        w_hh: &[&[f32]],
        proj_out: &[&[f32]],
        biases: Option<&[&[f32]]>,
    ) -> Result<Self, String> {
        let n = widths.len();
        if w_ih.len() != n || w_hh.len() != n || proj_out.len() != n {
            return Err("LSTM expert count mismatch".into());
        }
        if let Some(b) = biases
            && b.len() != n
        {
            return Err("LSTM bias count mismatch".into());
        }

        let mut up_bytes = Vec::new();
        let mut hh_bytes = Vec::new();
        let mut down_bytes = Vec::new();
        let mut bias_vec = biases.map(|_| Vec::new());

        let mut expert_byte_offsets = Vec::with_capacity(n);
        let mut expert_byte_lens = Vec::with_capacity(n);
        let mut expert_unit_offsets = Vec::with_capacity(n);
        let mut total_units = 0usize;
        let mut byte_cursor = 0u64;

        for e in 0..n {
            let w = widths[e].get();
            expert_unit_offsets.push(total_units);
            expert_byte_offsets.push(byte_cursor);
            total_units += w;

            if w_ih[e].len() != 4 * w * in_dim {
                return Err(format!("LSTM expert {e} w_ih len mismatch"));
            }
            if w_hh[e].len() != 4 * w * w {
                return Err(format!("LSTM expert {e} w_hh len mismatch"));
            }
            if proj_out[e].len() != out_dim * w {
                return Err(format!("LSTM expert {e} proj_out len mismatch"));
            }

            let mut e_bytes = 0u64;
            for r in 0..4 * w {
                let enc = encode_row(precision, &w_ih[e][r * in_dim..(r + 1) * in_dim]);
                e_bytes += enc.len() as u64;
                up_bytes.extend_from_slice(&enc);
            }
            for r in 0..4 * w {
                let enc = encode_row(precision, &w_hh[e][r * w..(r + 1) * w]);
                e_bytes += enc.len() as u64;
                hh_bytes.extend_from_slice(&enc);
            }
            for r in 0..out_dim {
                let enc = encode_row(precision, &proj_out[e][r * w..(r + 1) * w]);
                e_bytes += enc.len() as u64;
                down_bytes.extend_from_slice(&enc);
            }
            if let (Some(src), Some(dst)) = (biases, bias_vec.as_mut()) {
                if src[e].len() != 4 * w {
                    return Err(format!("LSTM expert {e} bias len mismatch"));
                }
                dst.extend_from_slice(src[e]);
            }

            expert_byte_lens.push(e_bytes);
            byte_cursor = byte_cursor.saturating_add(e_bytes);
        }

        Ok(Self {
            widths,
            precision,
            kind: RaggedExpertKind::Lstm,
            in_dim,
            out_dim,
            expert_byte_offsets,
            expert_byte_lens,
            expert_unit_offsets,
            total_units,
            gate_bytes: Vec::new(),
            up_bytes,
            down_bytes,
            bias: bias_vec,
            hh_bytes,
        })
    }

    /// Build a [`RaggedDispatchTable`] against this bank's exact zero-padding byte offsets.
    ///
    /// # Errors
    /// Returns an error if any `expert_id` is out of bounds.
    pub fn dispatch_table(&self, active: &[(u32, f32)], expert_selection_only: bool) -> Result<RaggedDispatchTable, String> {
        RaggedDispatchTable::build(
            &self.widths,
            active,
            &self.expert_byte_offsets,
            &self.expert_byte_lens,
            expert_selection_only,
        )
    }

    #[must_use]
    pub fn widths(&self) -> &[ExpertWidth] {
        &self.widths
    }

    #[must_use]
    pub const fn precision(&self) -> RaggedPrecision {
        self.precision
    }

    #[must_use]
    pub const fn kind(&self) -> RaggedExpertKind {
        self.kind
    }

    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    #[must_use]
    pub const fn total_units(&self) -> usize {
        self.total_units
    }

    #[must_use]
    pub fn expert_byte_offsets(&self) -> &[u64] {
        &self.expert_byte_offsets
    }

    #[must_use]
    pub fn expert_byte_lens(&self) -> &[u64] {
        &self.expert_byte_lens
    }

    /// Total packed bytes across all experts in the bank (zero padding).
    #[must_use]
    pub fn total_packed_bytes(&self) -> u64 {
        (self.gate_bytes.len() + self.up_bytes.len() + self.down_bytes.len() + self.hh_bytes.len()) as u64
    }

    /// Decode expert `e`'s `(gate_opt, up, down, bias_opt)` weights to f32 for execution or reference.
    fn decode_ffn_expert(&self, e: usize) -> Result<(Option<Vec<f32>>, Vec<f32>, Vec<f32>, Option<Vec<f32>>), String> {
        let w = self.widths[e].get();
        let u_off = self.expert_unit_offsets[e];
        let in_cols = match self.kind {
            RaggedExpertKind::Conv1d { kernel_size, .. } => self.in_dim * kernel_size,
            _ => self.in_dim,
        };
        let row_bytes = self.precision.exact_row_bytes(in_cols) as usize;
        let up_start = u_off * row_bytes;
        let up_len = w * row_bytes;
        let up = decode_matrix_to_f32(self.precision, &self.up_bytes[up_start..up_start + up_len], w, in_cols)?;

        let gate = if !self.gate_bytes.is_empty() {
            Some(decode_matrix_to_f32(self.precision, &self.gate_bytes[up_start..up_start + up_len], w, in_cols)?)
        } else {
            None
        };

        // Down is stored per-expert contiguously: sum over prior experts' exact down byte lengths.
        let down_start: usize = (0..e)
            .map(|i| self.precision.exact_matrix_bytes(self.out_dim, self.widths[i].get()) as usize)
            .sum();
        let down_len = self.precision.exact_matrix_bytes(self.out_dim, w) as usize;
        let down = decode_matrix_to_f32(self.precision, &self.down_bytes[down_start..down_start + down_len], self.out_dim, w)?;

        let bias = self.bias.as_ref().map(|b| b[u_off..u_off + w].to_vec());
        Ok((gate, up, down, bias))
    }

    /// Decode all experts' FFN slabs into flat `[total_units, in_dim]` and `[out_dim, total_units]`
    /// f32 tensors on `device` for single-launch indirect GPU dispatch.
    fn upload_ffn_slabs(&self, device: &Device) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>, Tensor<1>), String> {
        let total = self.total_units.max(1);
        let mut gate_f32 = vec![0.0f32; total * self.in_dim];
        let mut up_f32 = vec![0.0f32; total * self.in_dim];
        let mut down_f32 = vec![0.0f32; self.out_dim * total];
        let mut bias_f32 = vec![0.0f32; total];

        for e in 0..self.widths.len() {
            let w = self.widths[e].get();
            if w == 0 {
                continue;
            }
            let u_off = self.expert_unit_offsets[e];
            let (g, u, d, b) = self.decode_ffn_expert(e)?;
            if let Some(g) = g {
                gate_f32[u_off * self.in_dim..(u_off + w) * self.in_dim].copy_from_slice(&g);
            }
            up_f32[u_off * self.in_dim..(u_off + w) * self.in_dim].copy_from_slice(&u);
            for r in 0..self.out_dim {
                down_f32[r * total + u_off..r * total + u_off + w].copy_from_slice(&d[r * w..(r + 1) * w]);
            }
            if let Some(b) = b {
                bias_f32[u_off..u_off + w].copy_from_slice(&b);
            }
        }

        let gate_t = Tensor::<2>::from_data(TensorData::new(gate_f32, [total, self.in_dim]), (device, DType::F32));
        let up_t = Tensor::<2>::from_data(TensorData::new(up_f32, [total, self.in_dim]), (device, DType::F32));
        let down_t = Tensor::<2>::from_data(TensorData::new(down_f32, [self.out_dim, total]), (device, DType::F32));
        let bias_t = Tensor::<1>::from_data(TensorData::new(bias_f32, [total]), (device, DType::F32));
        Ok((gate_t, up_t, down_t, bias_t))
    }

    /// Execute a gated or gateless FFN bank over `x [tokens, in_dim]` using `table`.
    ///
    /// - On GPU devices (`blocks_supported(&device)`), launches the CubeCL grouped ragged
    ///   kernel via [`RaggedGpuOps::ragged_grouped_ffn`] across CUDA, Vulkan SPIR-V/WGSL,
    ///   Metal, and ROCm.
    /// - On CPU (`Flex`) or unsupported devices, runs the exact same `(tile_a, tile_b)`
    ///   power-of-2 tile decomposition using device-agnostic Burn tensor ops.
    ///
    /// # Errors
    /// Returns an error if `x` has the wrong input width or the bank is not an FFN bank.
    pub fn forward_ffn(&self, x: Tensor<2>, table: &RaggedDispatchTable) -> Result<Tensor<2>, String> {
        let (gated, act) = match self.kind {
            RaggedExpertKind::GatedFfn { activation } => (true, activation),
            RaggedExpertKind::GatelessFfn { activation } => (false, activation),
            other => return Err(format!("forward_ffn called on {other:?} bank")),
        };
        let [tokens, in_dim] = x.dims();
        if in_dim != self.in_dim {
            return Err(format!("input width {in_dim} != bank in_dim {}", self.in_dim));
        }
        let device = x.device();
        if tokens == 0 || table.entries().is_empty() {
            return Ok(Tensor::<2>::zeros([tokens, self.out_dim], (&device, DType::F32)));
        }

        let x = x.cast(FloatDType::F32);

        // GPU CubeCL single-launch grouped indirect dispatch path.
        if blocks_supported(&device) && !crate::backend::is_flex(&device) {
            if let Some(act_code) = activation_code(act) {
                let (gate_t, up_t, down_t, bias_t) = self.upload_ffn_slabs(&device)?;
                let dev_table = table.to_device_buffers(&device);
                let flags = (if gated { FLAG_GATED } else { 0 }) | (if self.bias.is_some() { FLAG_HAS_BIAS } else { 0 });
                let out = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as RaggedGpuOps>::ragged_grouped_ffn(
                    x.into_dispatch(),
                    gate_t.into_dispatch(),
                    up_t.into_dispatch(),
                    down_t.into_dispatch(),
                    bias_t.into_dispatch(),
                    dev_table.meta.into_dispatch(),
                    dev_table.weights.into_dispatch(),
                    self.out_dim,
                    dev_table.n_active,
                    dev_table.max_expert_units,
                    act_code,
                    flags,
                ));
                return Ok(out);
            }
        }

        // Device-agnostic Burn tensor execution over exact `(tile_a, tile_b)` power-of-2 tiles.
        let mut acc = Tensor::<2>::zeros([tokens, self.out_dim], (&device, DType::F32));
        for entry in table.entries() {
            let e = entry.expert_id as usize;
            let (g_opt, u_vec, d_vec, b_opt) = self.decode_ffn_expert(e)?;
            let tiles = [entry.tile_a as usize, entry.tile_b as usize];
            let mut tile_off = 0usize;

            for tile_w in tiles {
                if tile_w == 0 {
                    continue;
                }
                let u_slice = &u_vec[tile_off * in_dim..(tile_off + tile_w) * in_dim];
                let u_t = Tensor::<2>::from_data(TensorData::new(u_slice.to_vec(), [tile_w, in_dim]), (&device, DType::F32));
                let mut u_out = x.clone().matmul(u_t.transpose());
                if let Some(ref b) = b_opt {
                    let b_t = Tensor::<1>::from_data(
                        TensorData::new(b[tile_off..tile_off + tile_w].to_vec(), [tile_w]),
                        (&device, DType::F32),
                    );
                    u_out = u_out + b_t.unsqueeze::<2>();
                }

                let hidden = if let Some(ref g_vec) = g_opt {
                    let g_slice = &g_vec[tile_off * in_dim..(tile_off + tile_w) * in_dim];
                    let g_t = Tensor::<2>::from_data(TensorData::new(g_slice.to_vec(), [tile_w, in_dim]), (&device, DType::F32));
                    let g_out = x.clone().matmul(g_t.transpose());
                    act.apply(g_out) * u_out
                } else {
                    act.apply(u_out)
                };

                let mut d_tile = Vec::with_capacity(self.out_dim * tile_w);
                let full_w = entry.width();
                for r in 0..self.out_dim {
                    d_tile.extend_from_slice(&d_vec[r * full_w + tile_off..r * full_w + tile_off + tile_w]);
                }
                let d_t = Tensor::<2>::from_data(TensorData::new(d_tile, [self.out_dim, tile_w]), (&device, DType::F32));
                let mut y = hidden.matmul(d_t.transpose());
                if (entry.weight - 1.0).abs() > f32::EPSILON {
                    y = y.mul_scalar(entry.weight);
                }
                acc = acc + y;
                tile_off += tile_w;
            }
        }
        Ok(acc)
    }

    /// Execute a 1D convolution channel-expert bank over `x [batch, in_channels, seq_len]`.
    ///
    /// # Errors
    /// Returns an error if the bank is not [`RaggedExpertKind::Conv1d`] or input channels mismatch.
    pub fn forward_conv1d(&self, x: Tensor<3>, table: &RaggedDispatchTable) -> Result<Tensor<3>, String> {
        let RaggedExpertKind::Conv1d {
            kernel_size,
            stride,
            padding,
            activation: act,
        } = self.kind
        else {
            return Err(format!("forward_conv1d called on {:?} bank", self.kind));
        };
        let [batch, in_ch, seq_len] = x.dims();
        if in_ch != self.in_dim {
            return Err(format!("conv1d in_channels {in_ch} != bank in_dim {}", self.in_dim));
        }
        let out_len = (seq_len + 2 * padding).saturating_sub(kernel_size) / stride + 1;
        let device = x.device();
        if batch == 0 || out_len == 0 || table.entries().is_empty() {
            return Ok(Tensor::<3>::zeros([batch, self.out_dim, out_len], (&device, DType::F32)));
        }

        // Im2col `[batch * out_len, in_ch * kernel_size]` once so all active experts'
        // `(tile_a, tile_b)` tiles share the exact same input patches.
        let x_vec: Vec<f32> = x.cast(FloatDType::F32).into_data().convert::<f32>().try_into_vec().map_err(|e| format!("{e:?}"))?;
        let patch_cols = in_ch * kernel_size;
        let mut patches = vec![0.0f32; batch * out_len * patch_cols];
        for b in 0..batch {
            for t in 0..out_len {
                let row = (b * out_len + t) * patch_cols;
                for c in 0..in_ch {
                    for k in 0..kernel_size {
                        let pos = (t * stride + k) as isize - padding as isize;
                        if pos >= 0 && (pos as usize) < seq_len {
                            patches[row + c * kernel_size + k] = x_vec[(b * in_ch + c) * seq_len + pos as usize];
                        }
                    }
                }
            }
        }
        let x_mat = Tensor::<2>::from_data(TensorData::new(patches, [batch * out_len, patch_cols]), (&device, DType::F32));

        let mut acc = Tensor::<2>::zeros([batch * out_len, self.out_dim], (&device, DType::F32));
        for entry in table.entries() {
            let e = entry.expert_id as usize;
            let (_, u_vec, d_vec, b_opt) = self.decode_ffn_expert(e)?;
            let full_w = entry.width();
            let mut tile_off = 0usize;
            for tile_w in [entry.tile_a as usize, entry.tile_b as usize] {
                if tile_w == 0 {
                    continue;
                }
                let u_t = Tensor::<2>::from_data(
                    TensorData::new(u_vec[tile_off * patch_cols..(tile_off + tile_w) * patch_cols].to_vec(), [tile_w, patch_cols]),
                    (&device, DType::F32),
                );
                let mut h = x_mat.clone().matmul(u_t.transpose());
                if let Some(ref b) = b_opt {
                    let b_t = Tensor::<1>::from_data(TensorData::new(b[tile_off..tile_off + tile_w].to_vec(), [tile_w]), (&device, DType::F32));
                    h = h + b_t.unsqueeze::<2>();
                }
                let h = act.apply(h);
                let mut d_tile = Vec::with_capacity(self.out_dim * tile_w);
                for r in 0..self.out_dim {
                    d_tile.extend_from_slice(&d_vec[r * full_w + tile_off..r * full_w + tile_off + tile_w]);
                }
                let d_t = Tensor::<2>::from_data(TensorData::new(d_tile, [self.out_dim, tile_w]), (&device, DType::F32));
                let mut y = h.matmul(d_t.transpose());
                if (entry.weight - 1.0).abs() > f32::EPSILON {
                    y = y.mul_scalar(entry.weight);
                }
                acc = acc + y;
                tile_off += tile_w;
            }
        }
        // `[batch * out_len, out_dim]` -> `[batch, out_dim, out_len]`
        Ok(acc.reshape([batch, out_len, self.out_dim]).swap_dims(1, 2))
    }

    /// Execute an LSTM expert bank over `x [seq_len, in_dim]`, returning
    /// `(y [seq_len, out_dim], final_h_per_active, final_c_per_active)`.
    ///
    /// # Errors
    /// Returns an error if the bank is not [`RaggedExpertKind::Lstm`] or dimensions mismatch.
    pub fn forward_lstm(
        &self,
        x: Tensor<2>,
        h0: Option<&[Vec<f32>]>,
        c0: Option<&[Vec<f32>]>,
        table: &RaggedDispatchTable,
    ) -> Result<(Tensor<2>, Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
        if self.kind != RaggedExpertKind::Lstm {
            return Err(format!("forward_lstm called on {:?} bank", self.kind));
        }
        let [seq_len, in_dim] = x.dims();
        if in_dim != self.in_dim {
            return Err(format!("LSTM in_dim {in_dim} != bank in_dim {}", self.in_dim));
        }
        let device = x.device();
        if seq_len == 0 || table.entries().is_empty() {
            return Ok((Tensor::<2>::zeros([seq_len, self.out_dim], (&device, DType::F32)), Vec::new(), Vec::new()));
        }

        let x_f32 = x.cast(FloatDType::F32);
        let mut acc = Tensor::<2>::zeros([seq_len, self.out_dim], (&device, DType::F32));
        let mut final_h = Vec::with_capacity(table.entries().len());
        let mut final_c = Vec::with_capacity(table.entries().len());

        for (slot, entry) in table.entries().iter().enumerate() {
            let e = entry.expert_id as usize;
            let w = self.widths[e].get();
            debug_assert_eq!(w, entry.width());

            let ih_start: usize = (0..e).map(|i| self.precision.exact_matrix_bytes(4 * self.widths[i].get(), in_dim) as usize).sum();
            let ih_len = self.precision.exact_matrix_bytes(4 * w, in_dim) as usize;
            let w_ih = decode_matrix_to_f32(self.precision, &self.up_bytes[ih_start..ih_start + ih_len], 4 * w, in_dim)?;

            let hh_start: usize = (0..e).map(|i| self.precision.exact_matrix_bytes(4 * self.widths[i].get(), self.widths[i].get()) as usize).sum();
            let hh_len = self.precision.exact_matrix_bytes(4 * w, w) as usize;
            let w_hh = decode_matrix_to_f32(self.precision, &self.hh_bytes[hh_start..hh_start + hh_len], 4 * w, w)?;

            let down_start: usize = (0..e).map(|i| self.precision.exact_matrix_bytes(self.out_dim, self.widths[i].get()) as usize).sum();
            let down_len = self.precision.exact_matrix_bytes(self.out_dim, w) as usize;
            let proj = decode_matrix_to_f32(self.precision, &self.down_bytes[down_start..down_start + down_len], self.out_dim, w)?;

            let bias_off = self.expert_unit_offsets[e] * 4;
            let bias_t = self.bias.as_ref().map(|b| {
                Tensor::<2>::from_data(TensorData::new(b[bias_off..bias_off + 4 * w].to_vec(), [1, 4 * w]), (&device, DType::F32))
            });

            let w_ih_t = Tensor::<2>::from_data(TensorData::new(w_ih, [4 * w, in_dim]), (&device, DType::F32));
            let w_hh_t = Tensor::<2>::from_data(TensorData::new(w_hh, [4 * w, w]), (&device, DType::F32));
            let proj_t = Tensor::<2>::from_data(TensorData::new(proj, [self.out_dim, w]), (&device, DType::F32));

            let mut h = match h0.and_then(|s| s.get(slot)) {
                Some(v) => Tensor::<2>::from_data(TensorData::new(v.clone(), [1, w]), (&device, DType::F32)),
                None => Tensor::<2>::zeros([1, w], (&device, DType::F32)),
            };
            let mut c = match c0.and_then(|s| s.get(slot)) {
                Some(v) => Tensor::<2>::from_data(TensorData::new(v.clone(), [1, w]), (&device, DType::F32)),
                None => Tensor::<2>::zeros([1, w], (&device, DType::F32)),
            };

            let x_proj = x_f32.clone().matmul(w_ih_t.transpose()); // [seq_len, 4*w]
            let mut hs = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let mut gates = x_proj.clone().slice([t..t + 1, 0..4 * w]) + h.clone().matmul(w_hh_t.clone().transpose());
                if let Some(ref b) = bias_t {
                    gates = gates + b.clone();
                }
                let gi = activation::sigmoid(gates.clone().slice([0..1, 0..w]));
                let gf = activation::sigmoid(gates.clone().slice([0..1, w..2 * w]));
                let gg = gates.clone().slice([0..1, 2 * w..3 * w]).tanh();
                let go = activation::sigmoid(gates.slice([0..1, 3 * w..4 * w]));
                c = gf * c + gi * gg;
                h = go * c.clone().tanh();
                hs.push(h.clone());
            }

            let h_seq = Tensor::cat(hs, 0); // [seq_len, w]
            let mut y = h_seq.matmul(proj_t.transpose());
            if (entry.weight - 1.0).abs() > f32::EPSILON {
                y = y.mul_scalar(entry.weight);
            }
            acc = acc + y;

            final_h.push(h.into_data().convert::<f32>().try_into_vec().map_err(|e| format!("{e:?}"))?);
            final_c.push(c.into_data().convert::<f32>().try_into_vec().map_err(|e| format!("{e:?}"))?);
        }

        Ok((acc, final_h, final_c))
    }
}

/// Accumulation precision for [`PrefillUploadBatch`] tiled grouped GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumDType {
    /// Full `f32` accumulation.
    F32,
    /// `f16` intermediate activation/weight cast with `f32` reduction (tensor-core prefill arm).
    F16,
}

/// Page-aligned pinned host buffer holding only the active experts' packed bytes
/// for fast DMA upload during large prefills (`ubatch >= 32`).
#[derive(Debug)]
pub struct PinnedExpertBuffer {
    ptr: *mut u8,
    len: usize,
    capacity: usize,
    layout: Layout,
    mlocked: bool,
}

// SAFETY: `PinnedExpertBuffer` owns its heap allocation exclusively and only exposes
// immutable/mutable slices through `&self`/`&mut self`.
unsafe impl Send for PinnedExpertBuffer {}
unsafe impl Sync for PinnedExpertBuffer {}

impl PinnedExpertBuffer {
    const PAGE_ALIGN: usize = 4096;

    /// Allocate a page-aligned buffer of `capacity` bytes and pin its pages with `mlock`
    /// where the OS allows (gracefully falling back to unpinned page-aligned RAM if
    /// `RLIMIT_MEMLOCK` rejects the lock).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1).next_multiple_of(Self::PAGE_ALIGN);
        let layout = Layout::from_size_align(cap, Self::PAGE_ALIGN).expect("valid page-aligned layout");
        // SAFETY: `cap >= 4096` and `PAGE_ALIGN` is a power of two.
        let ptr = unsafe { alloc(layout) };
        assert!(!ptr.is_null(), "failed to allocate {cap} bytes for PinnedExpertBuffer");

        #[cfg(target_os = "linux")]
        let mlocked = unsafe { libc::mlock(ptr.cast::<libc::c_void>(), cap) == 0 };
        #[cfg(not(target_os = "linux"))]
        let mlocked = false;

        Self {
            ptr,
            len: 0,
            capacity: cap,
            layout,
            mlocked,
        }
    }

    /// Append `bytes` contiguously with zero padding.
    ///
    /// # Panics
    /// Panics if `self.len + bytes.len() > self.capacity`.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> u64 {
        let offset = self.len as u64;
        assert!(self.len + bytes.len() <= self.capacity, "PinnedExpertBuffer overflow");
        if !bytes.is_empty() {
            // SAFETY: destination is within `[ptr, ptr + capacity)` and non-overlapping.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(self.len), bytes.len());
            }
            self.len += bytes.len();
        }
        offset
    }

    /// Active bytes currently staged in the buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.len` bytes have been initialized by `push_bytes`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn is_mlocked(&self) -> bool {
        self.mlocked
    }
}

impl Drop for PinnedExpertBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mlocked {
            // SAFETY: `ptr` was locked with `mlock(ptr, capacity)`.
            unsafe {
                libc::munlock(self.ptr.cast::<libc::c_void>(), self.capacity);
            }
        }
        // SAFETY: `ptr` was allocated with `alloc(self.layout)`.
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

/// Telemetry from a [`PrefillUploadBatch`] execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillBatchStats {
    pub ubatch: usize,
    pub token_tile: usize,
    pub unique_active_experts: usize,
    pub staged_bytes: u64,
    pub padding_bytes: u64,
    pub input_tile_reads: usize,
    pub mlocked: bool,
}

/// Per-expert metadata staged inside [`PrefillUploadBatch`].
#[derive(Debug, Clone)]
struct StagedExpert {
    entry: RaggedDispatchEntry,
    gate_range: std::ops::Range<usize>,
    up_range: std::ops::Range<usize>,
    down_range: std::ops::Range<usize>,
    bias: Option<Vec<f32>>,
}

/// Pinned-RAM active-expert upload + tiled grouped GEMM helper for large prefills (`ubatch >= 32`).
///
/// Stages only the active experts into a single contiguous page-aligned [`PinnedExpertBuffer`]
/// (zero padding bytes) and tiles the input `X [ubatch, in_dim]` into `[token_tile, in_dim]`
/// strips so every input tile is read **once** and shared across all active experts'
/// `(tile_a, tile_b)` tiles.
#[derive(Debug)]
pub struct PrefillUploadBatch {
    pinned: PinnedExpertBuffer,
    staged: Vec<StagedExpert>,
    unique_active_experts: usize,
    precision: RaggedPrecision,
    kind: RaggedExpertKind,
    in_dim: usize,
    out_dim: usize,
    token_tile: usize,
    accum: AccumDType,
}

impl PrefillUploadBatch {
    /// Whether `ubatch` meets the large-prefill threshold (`ubatch >= 32`).
    #[must_use]
    pub const fn should_engage(ubatch: usize) -> bool {
        ubatch >= PREFILL_UBATCH_THRESHOLD
    }

    /// Stage only the active experts referenced by `table` into a contiguous pinned host buffer.
    ///
    /// # Errors
    /// Returns an error if `bank` is not an FFN bank or `token_tile == 0`.
    pub fn stage(
        bank: &RaggedExpertBank,
        table: &RaggedDispatchTable,
        token_tile: usize,
        accum: AccumDType,
    ) -> Result<Self, String> {
        if token_tile == 0 {
            return Err("token_tile must be >= 1".into());
        }
        if !matches!(bank.kind, RaggedExpertKind::GatedFfn { .. } | RaggedExpertKind::GatelessFfn { .. }) {
            return Err(format!("PrefillUploadBatch supports FFN banks, got {:?}", bank.kind));
        }

        let total_staged_bytes: usize = table
            .entries()
            .iter()
            .map(|e| bank.expert_byte_lens[e.expert_id as usize] as usize)
            .sum();
        let mut pinned = PinnedExpertBuffer::with_capacity(total_staged_bytes);
        let mut staged = Vec::with_capacity(table.entries().len());
        let mut seen = HashSet::new();

        let row_bytes = bank.precision.exact_row_bytes(bank.in_dim) as usize;

        for entry in table.entries() {
            let e = entry.expert_id as usize;
            seen.insert(entry.expert_id);
            let w = bank.widths[e].get();
            let u_off = bank.expert_unit_offsets[e];
            let up_src_start = u_off * row_bytes;
            let up_len = w * row_bytes;

            let gate_range = if !bank.gate_bytes.is_empty() {
                let off = pinned.push_bytes(&bank.gate_bytes[up_src_start..up_src_start + up_len]) as usize;
                off..off + up_len
            } else {
                0..0
            };

            let up_off = pinned.push_bytes(&bank.up_bytes[up_src_start..up_src_start + up_len]) as usize;
            let up_range = up_off..up_off + up_len;

            let down_src_start: usize = (0..e)
                .map(|i| bank.precision.exact_matrix_bytes(bank.out_dim, bank.widths[i].get()) as usize)
                .sum();
            let down_len = bank.precision.exact_matrix_bytes(bank.out_dim, w) as usize;
            let down_off = pinned.push_bytes(&bank.down_bytes[down_src_start..down_src_start + down_len]) as usize;
            let down_range = down_off..down_off + down_len;

            let bias = bank.bias.as_ref().map(|b| b[u_off..u_off + w].to_vec());

            staged.push(StagedExpert {
                entry: *entry,
                gate_range,
                up_range,
                down_range,
                bias,
            });
        }

        Ok(Self {
            pinned,
            staged,
            unique_active_experts: seen.len(),
            precision: bank.precision,
            kind: bank.kind,
            in_dim: bank.in_dim,
            out_dim: bank.out_dim,
            token_tile,
            accum,
        })
    }

    /// Execute the tiled grouped GEMM over `x [ubatch, in_dim]`, returning `(output, stats)`.
    ///
    /// Each `[token_tile, in_dim]` input tile is read once and reused across every active
    /// expert's `(tile_a, tile_b)` tiles before advancing to the next token strip.
    ///
    /// # Errors
    /// Returns an error if `x` has the wrong input width or decoding fails.
    pub fn execute(&self, x: Tensor<2>, device: &Device) -> Result<(Tensor<2>, PrefillBatchStats), String> {
        let [ubatch, in_dim] = x.dims();
        if in_dim != self.in_dim {
            return Err(format!("input width {in_dim} != staged in_dim {}", self.in_dim));
        }
        let act = match self.kind {
            RaggedExpertKind::GatedFfn { activation } | RaggedExpertKind::GatelessFfn { activation } => activation,
            other => return Err(format!("unsupported kind {other:?}")),
        };
        if ubatch == 0 || self.staged.is_empty() {
            let stats = PrefillBatchStats {
                ubatch,
                token_tile: self.token_tile,
                unique_active_experts: self.unique_active_experts,
                staged_bytes: self.pinned.len() as u64,
                padding_bytes: 0,
                input_tile_reads: 0,
                mlocked: self.pinned.is_mlocked(),
            };
            return Ok((Tensor::<2>::zeros([ubatch, self.out_dim], (device, DType::F32)), stats));
        }

        // Decode active experts once from the pinned staging buffer and upload as compact
        // per-tile tensors (shared across all token tiles of the prefill).
        let raw = self.pinned.as_slice();
        struct PreparedTile {
            gate: Option<Tensor<2>>,
            up: Tensor<2>,
            down: Tensor<2>,
            bias: Option<Tensor<2>>,
            weight: f32,
        }
        let mut tiles = Vec::with_capacity(self.staged.len() * 2);
        for st in &self.staged {
            let full_w = st.entry.width();
            let g_vec = if !st.gate_range.is_empty() {
                Some(decode_matrix_to_f32(self.precision, &raw[st.gate_range.clone()], full_w, in_dim)?)
            } else {
                None
            };
            let u_vec = decode_matrix_to_f32(self.precision, &raw[st.up_range.clone()], full_w, in_dim)?;
            let d_vec = decode_matrix_to_f32(self.precision, &raw[st.down_range.clone()], self.out_dim, full_w)?;

            let mut tile_off = 0usize;
            for tile_w in [st.entry.tile_a as usize, st.entry.tile_b as usize] {
                if tile_w == 0 {
                    continue;
                }
                let quant_cast = |vals: Vec<f32>, shape: [usize; 2]| -> Tensor<2> {
                    let vals = if self.accum == AccumDType::F16 {
                        vals.into_iter().map(|v| f32::from(half::f16::from_f32(v))).collect()
                    } else {
                        vals
                    };
                    Tensor::<2>::from_data(TensorData::new(vals, shape), (device, DType::F32))
                };

                let gate = g_vec.as_ref().map(|g| {
                    quant_cast(g[tile_off * in_dim..(tile_off + tile_w) * in_dim].to_vec(), [tile_w, in_dim]).transpose()
                });
                let up = quant_cast(u_vec[tile_off * in_dim..(tile_off + tile_w) * in_dim].to_vec(), [tile_w, in_dim]).transpose();
                let mut d_tile = Vec::with_capacity(self.out_dim * tile_w);
                for r in 0..self.out_dim {
                    d_tile.extend_from_slice(&d_vec[r * full_w + tile_off..r * full_w + tile_off + tile_w]);
                }
                let down = quant_cast(d_tile, [self.out_dim, tile_w]).transpose();
                let bias = st.bias.as_ref().map(|b| {
                    Tensor::<2>::from_data(TensorData::new(b[tile_off..tile_off + tile_w].to_vec(), [1, tile_w]), (device, DType::F32))
                });
                tiles.push(PreparedTile {
                    gate,
                    up,
                    down,
                    bias,
                    weight: st.entry.weight,
                });
                tile_off += tile_w;
            }
        }

        let x = x.to_device(device).cast(FloatDType::F32);
        let mut out_strips = Vec::with_capacity(ubatch.div_ceil(self.token_tile));
        let mut input_tile_reads = 0usize;

        for m0 in (0..ubatch).step_by(self.token_tile) {
            let m1 = (m0 + self.token_tile).min(ubatch);
            let strip_len = m1 - m0;
            // Read each input tile ONCE and reuse across every active expert tile.
            let x_tile = x.clone().slice([m0..m1, 0..in_dim]);
            input_tile_reads += 1;

            let mut acc = Tensor::<2>::zeros([strip_len, self.out_dim], (device, DType::F32));
            for tile in &tiles {
                let mut u_out = x_tile.clone().matmul(tile.up.clone());
                if let Some(ref b) = tile.bias {
                    u_out = u_out + b.clone();
                }
                let hidden = if let Some(ref g_w) = tile.gate {
                    let g_out = x_tile.clone().matmul(g_w.clone());
                    act.apply(g_out) * u_out
                } else {
                    act.apply(u_out)
                };
                let mut y = hidden.matmul(tile.down.clone());
                if (tile.weight - 1.0).abs() > f32::EPSILON {
                    y = y.mul_scalar(tile.weight);
                }
                acc = acc + y;
            }
            out_strips.push(acc);
        }

        let stats = PrefillBatchStats {
            ubatch,
            token_tile: self.token_tile,
            unique_active_experts: self.unique_active_experts,
            staged_bytes: self.pinned.len() as u64,
            padding_bytes: 0,
            input_tile_reads,
            mlocked: self.pinned.is_mlocked(),
        };
        Ok((Tensor::cat(out_strips, 0), stats))
    }

    /// Bytes staged in pinned RAM (zero padding).
    #[must_use]
    pub const fn staged_bytes(&self) -> u64 {
        self.pinned.len() as u64
    }

    /// Number of unique active experts staged.
    #[must_use]
    pub const fn unique_active_experts(&self) -> usize {
        self.unique_active_experts
    }
}

const fn activation_code(act: Activation) -> Option<u32> {
    match act {
        Activation::Silu => Some(0),
        Activation::GeluTanh => Some(1),
        Activation::Gelu => Some(2),
        Activation::Sigmoid => Some(3),
        Activation::Leaky(_) => None,
    }
}

#[backend_extension(
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
    Rocm: cfg(feature = "rocm"),
)]
/// Device-agnostic CubeCL grouped ragged expert ops across CUDA, Vulkan SPIR-V/WGSL, Metal, and ROCm.
pub trait RaggedGpuOps: Backend {
    /// Single-dispatch grouped ragged FFN (gated or gateless) over exact `(tile_a, tile_b)`
    /// power-of-2 tiles indexed via `dispatch_meta [n_active * 4]` (`[expert_id, unit_offset, tile_a, tile_b]`)
    /// and `dispatch_weights [n_active]`.
    #[allow(clippy::too_many_arguments)]
    fn ragged_grouped_ffn(
        x: FloatTensor<Self>,
        gate: FloatTensor<Self>,
        up: FloatTensor<Self>,
        down: FloatTensor<Self>,
        up_bias: FloatTensor<Self>,
        dispatch_meta: IntTensor<Self>,
        dispatch_weights: FloatTensor<Self>,
        out_dim: usize,
        n_active: usize,
        max_tile_units: usize,
        act_code: u32,
        flags: u32,
    ) -> FloatTensor<Self>;
}

mod cube_impl {
    use super::{FLAG_GATED, FLAG_HAS_BIAS, RaggedGpuOps};
    use crate::nn::GELU_TANH;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device};
    use cubecl::prelude::*;

    #[cube]
    fn eval_act(v: f32, #[comptime] act_code: u32) -> f32 {
        if comptime!(act_code == 0) {
            // SiLU
            v / (1.0f32 + f32::exp(-v))
        } else if comptime!(act_code == 1) {
            // GELU tanh approximation
            let inner = (v + v * v * v * 0.044_715f32) * GELU_TANH;
            0.5f32 * v * (1.0f32 + f32::tanh(inner))
        } else if comptime!(act_code == 2) {
            // Exact GELU via Abramowitz & Stegun 7.1.26 (good to 1.5e-7, matching framed_gpu)
            let z = v * core::f32::consts::FRAC_1_SQRT_2;
            let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * f32::abs(z));
            let p = t * (0.254_829_6f32 + t * (-0.284_496_7f32 + t * (1.421_413_7f32 + t * (-1.453_152_0f32 + t * 1.061_405_4f32))));
            let e = 1.0f32 - p * f32::exp(-z * z);
            0.5f32 * v * (1.0f32 + select(z < 0.0f32, -e, e))
        } else {
            // Sigmoid
            1.0f32 / (1.0f32 + f32::exp(-v))
        }
    }

    /// Pass 1: grouped indirect gate+up projection across `(tile_a, tile_b)` for all active experts.
    ///
    /// Grid: `CUBE_POS_X` = local unit chunk, `CUBE_POS_Y` = `token * n_active + active_idx`.
    /// Writes `hidden[token * n_active + active_idx, local_unit] = weight * act(...)`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn ragged_up_kernel(
        x: &Tensor<f32>,
        gate: &Tensor<f32>,
        up: &Tensor<f32>,
        up_bias: &Tensor<f32>,
        dispatch_meta: &Tensor<u32>,
        dispatch_weights: &Tensor<f32>,
        hidden: &mut Tensor<f32>,
        in_dim: u32,
        n_active: u32,
        #[comptime] act_code: u32,
        #[comptime] flags: u32,
    ) {
        let local_u = usize::cast_from(CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X);
        let pair = usize::cast_from(CUBE_POS_Y);
        let na = usize::cast_from(n_active);
        let token = pair / na;
        let active_idx = pair % na;

        let meta_base = active_idx * 4;
        let unit_offset = usize::cast_from(dispatch_meta[meta_base + 1]);
        let tile_a = usize::cast_from(dispatch_meta[meta_base + 2]);
        let tile_b = usize::cast_from(dispatch_meta[meta_base + 3]);
        let width = tile_a + tile_b;

        if local_u < width {
            let unit = unit_offset + local_u;
            let k_len = usize::cast_from(in_dim);
            let x_row = token * x.stride(0);
            let w_row = unit * up.stride(0);

            let mut u_acc = 0.0f32;
            let mut g_acc = 0.0f32;
            for k in 0..k_len {
                let xv = x[x_row + k];
                u_acc += xv * up[w_row + k];
                if comptime!(flags & FLAG_GATED != 0) {
                    g_acc += xv * gate[unit * gate.stride(0) + k];
                }
            }
            if comptime!(flags & FLAG_HAS_BIAS != 0) {
                u_acc += up_bias[unit];
            }
            let h = if comptime!(flags & FLAG_GATED != 0) {
                eval_act(g_acc, act_code) * u_acc
            } else {
                eval_act(u_acc, act_code)
            };
            let h_stride = hidden.stride(0);
            hidden[pair * h_stride + local_u] = h * dispatch_weights[active_idx];
        }
    }

    /// Pass 2: grouped indirect down projection & accumulation across `(tile_a, tile_b)` tiles.
    ///
    /// Grid: `CUBE_POS_X` = output row chunk, `CUBE_POS_Y` = `token`.
    #[cube(launch)]
    fn ragged_down_kernel(
        hidden: &Tensor<f32>,
        down: &Tensor<f32>,
        dispatch_meta: &Tensor<u32>,
        out: &mut Tensor<f32>,
        out_dim: u32,
        n_active: u32,
    ) {
        let out_row = usize::cast_from(CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X);
        let token = usize::cast_from(CUBE_POS_Y);
        if out_row < usize::cast_from(out_dim) {
            let na = usize::cast_from(n_active);
            let d_row = out_row * down.stride(0);
            let mut acc = 0.0f32;
            for a in 0..na {
                let meta_base = a * 4;
                let unit_offset = usize::cast_from(dispatch_meta[meta_base + 1]);
                let tile_a = usize::cast_from(dispatch_meta[meta_base + 2]);
                let tile_b = usize::cast_from(dispatch_meta[meta_base + 3]);
                let h_row = (token * na + a) * hidden.stride(0);

                // Tile A (exact power-of-2)
                for u in 0..tile_a {
                    acc += hidden[h_row + u] * down[d_row + unit_offset + u];
                }
                // Tile B (0 or exact power-of-2)
                for u in 0..tile_b {
                    acc += hidden[h_row + tile_a + u] * down[d_row + unit_offset + tile_a + u];
                }
            }
            let o_stride = out.stride(0);
            out[token * o_stride + out_row] = acc;
        }
    }

    impl<R: CubeRuntime> RaggedGpuOps for CubeBackend<R> {
        fn ragged_grouped_ffn(
            x: FloatTensor<Self>,
            gate: FloatTensor<Self>,
            up: FloatTensor<Self>,
            down: FloatTensor<Self>,
            up_bias: FloatTensor<Self>,
            dispatch_meta: IntTensor<Self>,
            dispatch_weights: FloatTensor<Self>,
            out_dim: usize,
            n_active: usize,
            max_tile_units: usize,
            act_code: u32,
            flags: u32,
        ) -> FloatTensor<Self> {
            let x = into_contiguous(x);
            let gate = into_contiguous(gate);
            let up = into_contiguous(up);
            let down = into_contiguous(down);
            let up_bias = into_contiguous(up_bias);
            let dispatch_meta = into_contiguous(dispatch_meta);
            let dispatch_weights = into_contiguous(dispatch_weights);

            let [tokens, in_dim] = x.meta.shape().dims::<2>();
            let client = x.client.clone();
            let device = x.device.clone();

            let max_u = max_tile_units.max(1);
            let hidden = empty_device::<R, f32>(client.clone(), device.clone(), Shape::new([tokens * n_active, max_u]));
            let out = empty_device::<R, f32>(client.clone(), device, Shape::new([tokens, out_dim]));

            let block_x = 64u32;
            let cubes_u = u32::try_from(max_u.div_ceil(block_x as usize)).expect("units fit u32");
            let pairs = u32::try_from(tokens * n_active).expect("pairs fit u32");

            ragged_up_kernel::launch::<R>(
                &client,
                CubeCount::Static(cubes_u, pairs, 1),
                CubeDim::new_1d(block_x),
                x.into_tensor_arg(),
                gate.into_tensor_arg(),
                up.into_tensor_arg(),
                up_bias.into_tensor_arg(),
                dispatch_meta.clone().into_tensor_arg(),
                dispatch_weights.into_tensor_arg(),
                hidden.clone().into_tensor_arg(),
                u32::try_from(in_dim).expect("in_dim fits u32"),
                u32::try_from(n_active).expect("n_active fits u32"),
                act_code,
                flags,
            );

            let cubes_out = u32::try_from(out_dim.div_ceil(block_x as usize)).expect("out_dim fits u32");
            let t_u32 = u32::try_from(tokens).expect("tokens fit u32");
            ragged_down_kernel::launch::<R>(
                &client,
                CubeCount::Static(cubes_out, t_u32, 1),
                CubeDim::new_1d(block_x),
                hidden.into_tensor_arg(),
                down.into_tensor_arg(),
                dispatch_meta.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32::try_from(out_dim).expect("out_dim fits u32"),
                u32::try_from(n_active).expect("n_active fits u32"),
            );

            out
        }
    }
}

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::RaggedGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct RaggedGroupedFfn<B> {
        desc: CustomOpIr,
        out_dim: usize,
        n_active: usize,
        max_tile_units: usize,
        act_code: u32,
        flags: u32,
        _b: core::marker::PhantomData<B>,
    }

    impl<B1: FusionBackend + RaggedGpuOps> Operation<B1::FusionRuntime> for RaggedGroupedFfn<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x_ir, g_ir, u_ir, d_ir, b_ir, m_ir, w_ir], [out_ir]) = self.desc.as_fixed();
            let x = handles.get_float_tensor::<B1>(x_ir);
            let gate = handles.get_float_tensor::<B1>(g_ir);
            let up = handles.get_float_tensor::<B1>(u_ir);
            let down = handles.get_float_tensor::<B1>(d_ir);
            let up_bias = handles.get_float_tensor::<B1>(b_ir);
            let meta = handles.get_int_tensor::<B1>(m_ir);
            let weights = handles.get_float_tensor::<B1>(w_ir);
            let y = B1::ragged_grouped_ffn(
                x,
                gate,
                up,
                down,
                up_bias,
                meta,
                weights,
                self.out_dim,
                self.n_active,
                self.max_tile_units,
                self.act_code,
                self.flags,
            );
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    impl<B: FusionBackend + RaggedGpuOps> RaggedGpuOps for Fusion<B> {
        fn ragged_grouped_ffn(
            x: FloatTensor<Self>,
            gate: FloatTensor<Self>,
            up: FloatTensor<Self>,
            down: FloatTensor<Self>,
            up_bias: FloatTensor<Self>,
            dispatch_meta: IntTensor<Self>,
            dispatch_weights: FloatTensor<Self>,
            out_dim: usize,
            n_active: usize,
            max_tile_units: usize,
            act_code: u32,
            flags: u32,
        ) -> FloatTensor<Self> {
            let client = x.client.clone();
            let tokens = x.shape[0];
            let stream = StreamId::current();
            let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([tokens, out_dim]), DType::F32);
            let desc = CustomOpIr::new(
                "mummu_ragged_grouped_ffn",
                &[
                    x.into_ir(),
                    gate.into_ir(),
                    up.into_ir(),
                    down.into_ir(),
                    up_bias.into_ir(),
                    dispatch_meta.into_ir(),
                    dispatch_weights.into_ir(),
                ],
                &[out_ir],
            );
            client
                .register(
                    stream,
                    OperationIr::Custom(desc.clone()),
                    RaggedGroupedFfn::<B> {
                        desc,
                        out_dim,
                        n_active,
                        max_tile_units,
                        act_code,
                        flags,
                        _b: core::marker::PhantomData,
                    },
                )
                .output()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn eval_act_f64(v: f64, act: Activation) -> f64 {
        match act {
            Activation::Silu => v / (1.0 + (-v).exp()),
            Activation::GeluTanh => {
                let inner = (2.0 / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v * v * v);
                0.5 * v * (1.0 + inner.tanh())
            }
            Activation::Gelu => {
                // Abramowitz-Stegun / libm-free reference using erf approximation via f32::from?
                // Use Burn's own erf on a scalar or high-accuracy series for test reference.
                let x = v / std::f64::consts::SQRT_2;
                let sign = if x < 0.0 { -1.0 } else { 1.0 };
                let ax = x.abs();
                let t = 1.0 / (1.0 + 0.327_591_1 * ax);
                let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
                let erf = sign * (1.0 - poly * (-ax * ax).exp());
                0.5 * v * (1.0 + erf)
            }
            Activation::Sigmoid => 1.0 / (1.0 + (-v).exp()),
            Activation::Leaky(slope) => if v >= 0.0 { v } else { v * slope },
        }
    }

    /// Dense f64 reference over decoded weights for exact parity testing.
    fn dense_ffn_ref(
        bank: &RaggedExpertBank,
        x: &[f32],
        tokens: usize,
        table: &RaggedDispatchTable,
        act: Activation,
    ) -> Vec<f32> {
        let mut out = vec![0.0f64; tokens * bank.out_dim];
        for entry in table.entries() {
            let e = entry.expert_id as usize;
            let w = bank.widths[e].get();
            let (g_opt, u_vec, d_vec, b_opt) = bank.decode_ffn_expert(e).unwrap();
            for t in 0..tokens {
                let x_row = &x[t * bank.in_dim..(t + 1) * bank.in_dim];
                let mut hidden = vec![0.0f64; w];
                for u in 0..w {
                    let mut uv = 0.0f64;
                    for k in 0..bank.in_dim {
                        uv += f64::from(x_row[k]) * f64::from(u_vec[u * bank.in_dim + k]);
                    }
                    if let Some(ref b) = b_opt {
                        uv += f64::from(b[u]);
                    }
                    hidden[u] = if let Some(ref g) = g_opt {
                        let mut gv = 0.0f64;
                        for k in 0..bank.in_dim {
                            gv += f64::from(x_row[k]) * f64::from(g[u * bank.in_dim + k]);
                        }
                        eval_act_f64(gv, act) * uv
                    } else {
                        eval_act_f64(uv, act)
                    };
                }
                for o in 0..bank.out_dim {
                    let mut acc = 0.0f64;
                    for u in 0..w {
                        acc += hidden[u] * f64::from(d_vec[o * w + u]);
                    }
                    out[t * bank.out_dim + o] += f64::from(entry.weight) * acc;
                }
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    #[test]
    fn indirect_dispatch_table_mixed_ragged_widths_zero_padding() {
        let raw_widths = [0usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384];
        let widths: Vec<ExpertWidth> = raw_widths.iter().map(|&w| ExpertWidth::new(w).unwrap()).collect();

        // Exact zero-padding byte lengths for Q2 (in_dim = 64, out_dim = 64, gated).
        let (in_dim, out_dim) = (64usize, 64usize);
        let byte_lens: Vec<u64> = widths
            .iter()
            .map(|w| {
                2 * RaggedPrecision::Q2.exact_matrix_bytes(w.get(), in_dim)
                    + RaggedPrecision::Q2.exact_matrix_bytes(out_dim, w.get())
            })
            .collect();

        let active: Vec<(u32, f32)> = (0..widths.len()).map(|i| (i as u32, 0.125 + i as f32 * 0.05)).collect();
        let table = RaggedDispatchTable::build_contiguous(&widths, &active, &byte_lens, true).unwrap();

        // Width-0 expert is skipped cleanly; all 15 non-zero experts are present.
        assert_eq!(table.entries().len(), raw_widths.len() - 1);
        assert_eq!(table.padding_bytes(), 0);
        assert!(table.expert_selection_only());

        let mut expected_offset = 0u64; // expert 0 has width 0 -> 0 bytes
        let mut expected_units = 0usize;
        for (idx, entry) in table.entries().iter().enumerate() {
            let e = entry.expert_id as usize;
            let w = raw_widths[e];
            assert_eq!(entry.expert_id, (idx + 1) as u32);
            assert_eq!(entry.byte_offset, expected_offset, "zero padding gap before expert {e}");
            assert_eq!(entry.width(), w);
            assert!(entry.tile_a.is_power_of_two(), "tile_a {} not power of 2", entry.tile_a);
            assert!(entry.tile_b == 0 || entry.tile_b.is_power_of_two(), "tile_b {} not power of 2", entry.tile_b);
            assert_eq!(entry.tile_a + entry.tile_b, w as u32);
            assert_eq!(entry.weight.to_bits(), 1.0f32.to_bits(), "expert_selection_only forces weight 1.0");
            expected_offset += byte_lens[e];
            expected_units += w;
        }
        assert_eq!(table.total_active_units(), expected_units);
        assert_eq!(table.total_bytes(), expected_offset);

        // Verify weighted mode preserves router weights when expert_selection_only = false.
        let weighted = RaggedDispatchTable::build_contiguous(&widths, &active, &byte_lens, false).unwrap();
        assert!(!weighted.expert_selection_only());
        for entry in weighted.entries() {
            let want = 0.125 + entry.expert_id as f32 * 0.05;
            assert!((entry.weight - want).abs() < 1e-6);
        }
    }

    #[test]
    fn ragged_ffn_matches_dense_reference_gated_gateless_q2_f16_f32() {
        let device = crate::backend::cpu_device();
        let raw_widths = [0usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48];
        let widths: Vec<ExpertWidth> = raw_widths.iter().map(|&w| ExpertWidth::new(w).unwrap()).collect();
        let (tokens, in_dim, out_dim) = (5usize, 32usize, 24usize);
        let x_vec = det_vec(tokens * in_dim, 101, 0.5);
        let x = Tensor::<2>::from_data(TensorData::new(x_vec.clone(), [tokens, in_dim]), (&device, DType::F32));

        let active: Vec<(u32, f32)> = vec![(0, 0.9), (1, 0.2), (2, 0.3), (4, 0.4), (7, 0.5), (8, 0.6), (10, 0.7)];

        for precision in [RaggedPrecision::F32, RaggedPrecision::F16, RaggedPrecision::Bf16, RaggedPrecision::Q2] {
            for (gated, act) in [
                (true, Activation::Silu),
                (true, Activation::GeluTanh),
                (false, Activation::Silu),
                (false, Activation::Gelu),
            ] {
                let gate_data: Vec<Vec<f32>> = raw_widths
                    .iter()
                    .enumerate()
                    .map(|(e, &w)| det_vec(w * in_dim, 1000 + e as u64, 0.4))
                    .collect();
                let up_data: Vec<Vec<f32>> = raw_widths
                    .iter()
                    .enumerate()
                    .map(|(e, &w)| det_vec(w * in_dim, 2000 + e as u64, 0.4))
                    .collect();
                let down_data: Vec<Vec<f32>> = raw_widths
                    .iter()
                    .enumerate()
                    .map(|(e, &w)| det_vec(out_dim * w, 3000 + e as u64, 0.4))
                    .collect();
                let bias_data: Vec<Vec<f32>> = raw_widths
                    .iter()
                    .enumerate()
                    .map(|(e, &w)| det_vec(w, 4000 + e as u64, 0.1))
                    .collect();

                let gate_refs: Vec<&[f32]> = gate_data.iter().map(Vec::as_slice).collect();
                let up_refs: Vec<&[f32]> = up_data.iter().map(Vec::as_slice).collect();
                let down_refs: Vec<&[f32]> = down_data.iter().map(Vec::as_slice).collect();
                let bias_refs: Vec<&[f32]> = bias_data.iter().map(Vec::as_slice).collect();

                let bank = RaggedExpertBank::from_f32_ffn(
                    widths.clone(),
                    precision,
                    act,
                    in_dim,
                    out_dim,
                    if gated { Some(&gate_refs) } else { None },
                    &up_refs,
                    &down_refs,
                    if gated { None } else { Some(&bias_refs) },
                )
                .unwrap();

                let table = bank.dispatch_table(&active, true).unwrap();
                assert_eq!(table.padding_bytes(), 0);
                assert!(table.entries().iter().all(|e| e.weight == 1.0));

                let got: Vec<f32> = bank
                    .forward_ffn(x.clone(), &table)
                    .unwrap()
                    .into_data()
                    .convert::<f32>()
                    .try_into_vec()
                    .unwrap();
                let want = dense_ffn_ref(&bank, &x_vec, tokens, &table, act);
                assert_eq!(got.len(), want.len());
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    let tol = 1e-4 * b.abs().max(1.0);
                    assert!(
                        (a - b).abs() <= tol,
                        "{precision:?} gated={gated} act={act:?} idx {i}: got {a} vs want {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn all_v2_precision_tiers_exact_bytes_and_codes() {
        let all = [
            RaggedPrecision::Q4_0,
            RaggedPrecision::Q5_0,
            RaggedPrecision::Q8_0,
            RaggedPrecision::Q4_K,
            RaggedPrecision::Q5_K,
            RaggedPrecision::Q6_K,
            RaggedPrecision::Q2,
            RaggedPrecision::Mxfp4,
            RaggedPrecision::F16,
            RaggedPrecision::Bf16,
            RaggedPrecision::F32,
        ];
        let mut codes = HashSet::new();
        for p in all {
            assert!(codes.insert(p.kernel_code()), "duplicate kernel code for {p:?}");
            assert_eq!(p.exact_row_bytes(0), 0);
            assert!(p.exact_row_bytes(256) > 0);
            let _ = p.to_format_precision();
        }
        assert_eq!(RaggedPrecision::Q2.kernel_code(), Q2_CODE);
        assert_eq!(RaggedPrecision::Q2.exact_row_bytes(32), 10);
        assert_eq!(RaggedPrecision::Q2.exact_row_bytes(4), 3);
        assert_eq!(RaggedPrecision::Q2.exact_row_bytes(6), 4);
    }

    #[test]
    fn conv1d_and_lstm_ragged_experts_execute_cleanly() {
        let device = crate::backend::cpu_device();
        let widths = vec![
            ExpertWidth::new(0).unwrap(),
            ExpertWidth::new(4).unwrap(),
            ExpertWidth::new(6).unwrap(),
        ];
        let active = vec![(0, 0.5), (1, 0.3), (2, 0.7)];

        // Conv1d expert bank
        let (batch, in_ch, out_ch, seq_len, ksz) = (2usize, 8usize, 6usize, 10usize, 3usize);
        let cw: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(w.get() * in_ch * ksz, 50 + e as u64, 0.3)).collect();
        let dw: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(out_ch * w.get(), 60 + e as u64, 0.3)).collect();
        let cb: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(w.get(), 70 + e as u64, 0.1)).collect();
        let conv_bank = RaggedExpertBank::from_f32_conv1d(
            widths.clone(),
            RaggedPrecision::F32,
            in_ch,
            out_ch,
            ksz,
            1,
            1,
            Activation::Silu,
            &cw.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &dw.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Some(&cb.iter().map(Vec::as_slice).collect::<Vec<_>>()),
        )
        .unwrap();
        let conv_table = conv_bank.dispatch_table(&active, true).unwrap();
        let x_conv = Tensor::<3>::from_data(TensorData::new(det_vec(batch * in_ch * seq_len, 80, 0.5), [batch, in_ch, seq_len]), (&device, DType::F32));
        let y_conv = conv_bank.forward_conv1d(x_conv, &conv_table).unwrap();
        assert_eq!(y_conv.dims(), [batch, out_ch, seq_len]);

        // LSTM expert bank
        let (t_len, in_dim, out_dim) = (4usize, 8usize, 6usize);
        let w_ih: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(4 * w.get() * in_dim, 90 + e as u64, 0.3)).collect();
        let w_hh: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(4 * w.get() * w.get(), 100 + e as u64, 0.3)).collect();
        let proj: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(out_dim * w.get(), 110 + e as u64, 0.3)).collect();
        let lb: Vec<Vec<f32>> = widths.iter().enumerate().map(|(e, w)| det_vec(4 * w.get(), 120 + e as u64, 0.1)).collect();
        let lstm_bank = RaggedExpertBank::from_f32_lstm(
            widths,
            RaggedPrecision::Q2,
            in_dim,
            out_dim,
            &w_ih.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &w_hh.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &proj.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Some(&lb.iter().map(Vec::as_slice).collect::<Vec<_>>()),
        )
        .unwrap();
        let lstm_table = lstm_bank.dispatch_table(&active, true).unwrap();
        let x_lstm = Tensor::<2>::from_data(TensorData::new(det_vec(t_len * in_dim, 130, 0.5), [t_len, in_dim]), (&device, DType::F32));
        let (y_lstm, h_out, c_out) = lstm_bank.forward_lstm(x_lstm, None, None, &lstm_table).unwrap();
        assert_eq!(y_lstm.dims(), [t_len, out_dim]);
        assert_eq!(h_out.len(), 2);
        assert_eq!(h_out[0].len(), 4);
        assert_eq!(h_out[1].len(), 6);
        assert_eq!(c_out[1].len(), 6);
    }

    #[test]
    fn prefill_upload_batch_ubatch_32_plus_tiled_parity() {
        assert!(!PrefillUploadBatch::should_engage(31));
        assert!(PrefillUploadBatch::should_engage(32));
        assert!(PrefillUploadBatch::should_engage(64));

        let device = crate::backend::cpu_device();
        let raw_widths = [0usize, 4, 6, 12, 24, 48];
        let widths: Vec<ExpertWidth> = raw_widths.iter().map(|&w| ExpertWidth::new(w).unwrap()).collect();
        let (ubatch, in_dim, out_dim) = (48usize, 32usize, 20usize);
        let x_vec = det_vec(ubatch * in_dim, 777, 0.5);
        let x = Tensor::<2>::from_data(TensorData::new(x_vec.clone(), [ubatch, in_dim]), (&device, DType::F32));

        let gate_data: Vec<Vec<f32>> = raw_widths.iter().enumerate().map(|(e, &w)| det_vec(w * in_dim, 500 + e as u64, 0.35)).collect();
        let up_data: Vec<Vec<f32>> = raw_widths.iter().enumerate().map(|(e, &w)| det_vec(w * in_dim, 600 + e as u64, 0.35)).collect();
        let down_data: Vec<Vec<f32>> = raw_widths.iter().enumerate().map(|(e, &w)| det_vec(out_dim * w, 700 + e as u64, 0.35)).collect();

        let bank = RaggedExpertBank::from_f32_ffn(
            widths,
            RaggedPrecision::Q2,
            Activation::Silu,
            in_dim,
            out_dim,
            Some(&gate_data.iter().map(Vec::as_slice).collect::<Vec<_>>()),
            &up_data.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &down_data.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            None,
        )
        .unwrap();

        let active = vec![(0, 0.5), (1, 0.2), (2, 0.4), (4, 0.6), (5, 0.8)];
        let table = bank.dispatch_table(&active, true).unwrap();
        let want = dense_ffn_ref(&bank, &x_vec, ubatch, &table, Activation::Silu);

        for (tile, accum, tol_scale) in [
            (DEFAULT_TOKEN_TILE, AccumDType::F32, 1e-4f32),
            (16, AccumDType::F32, 1e-4f32),
            (DEFAULT_TOKEN_TILE, AccumDType::F16, 2e-2f32),
        ] {
            let batch = PrefillUploadBatch::stage(&bank, &table, tile, accum).unwrap();
            assert_eq!(batch.unique_active_experts(), 4);
            assert_eq!(batch.staged_bytes(), table.total_bytes());

            let (y_t, stats) = batch.execute(x.clone(), &device).unwrap();
            assert_eq!(stats.ubatch, ubatch);
            assert_eq!(stats.padding_bytes, 0);
            assert_eq!(stats.input_tile_reads, ubatch.div_ceil(tile));
            assert_eq!(stats.unique_active_experts, 4);

            let got: Vec<f32> = y_t.into_data().convert::<f32>().try_into_vec().unwrap();
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= tol_scale * b.abs().max(1.0),
                    "tile={tile} accum={accum:?} idx {i}: got {a} vs want {b}"
                );
            }
        }
    }
}
