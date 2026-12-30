//! Grouped ragged $2^a / 2^a + 2^b$ CPU SIMD kernels and reusable scratch arenas.
//!
//! Each active expert in a `.mummu` v2 `SubMoE` layer carries a validated
//! [`ExpertWidth`] decomposed into at most two exact power-of-2 tiles
//! `(tile_a, tile_b)` with zero padding bytes. [`RaggedCpuDispatch`] flattens
//! all active experts' tiles into an indirect `(byte_offset, tile_a, tile_b)`
//! table and executes the entire layer in **one Rayon parallel region** with
//! clean `expert_selection_only = true` accumulation.
//!
//! CPU SIMD dispatch selects the fastest supported [`SimdTier`] at runtime:
//! - `x86_64`: AVX-512 VNNI (512-bit `vpdpbusd`), AVX-VNNI (256-bit `vpdpbusd`),
//!   AVX2 + FMA, and scalar fallback.
//! - `aarch64`: NEON `i8mm` (`vusdotq_s32`), NEON `dotprod` (`vdotq_s32`),
//!   baseline NEON, and scalar fallback.
//!
//! Per-token working buffers (`hidden`, `gate`, `up`, `accum`, and quantized
//! activations) live in a thread-local [`ScratchArena`] to eliminate per-token
//! heap allocations on the decode hot path.

use half::f16;
use mummu_format::ExpertWidth;
use rayon::prelude::*;
use smallvec::SmallVec;
use std::cell::RefCell;

/// Quantization block size (elements per block) for `Q8_0`, `Q4_0`, and `Q2`.
pub const BLOCK_SIZE: usize = 32;

/// Bytes per 32-element `Q8_0` block: `f16` scale (2 B) + 32 × `i8` (32 B).
pub const Q8_0_BLOCK_BYTES: usize = 2 + BLOCK_SIZE;

/// Bytes per 32-element `Q4_0` block: `f16` scale (2 B) + 16 packed nibble bytes.
pub const Q4_0_BLOCK_BYTES: usize = 2 + BLOCK_SIZE / 2;

/// Bytes per 32-element `Q2` ternary block: `f16` scale (2 B) + 8 packed 2-bit bytes.
pub const Q2_BLOCK_BYTES: usize = 2 + BLOCK_SIZE / 4;

/// Maximum rows per sub-tile when splitting large power-of-2 tiles for load
/// balancing across CPU cores (always a power of two).
const MAX_SUBTILE_ROWS: usize = 16;

// ---------------------------------------------------------------------------
// CPU SIMD tier detection
// ---------------------------------------------------------------------------

/// Host CPU SIMD execution tier selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdTier {
    /// Portable scalar fallback (available on all targets; also the parity reference).
    Scalar,
    /// `x86_64` AVX2 + FMA (256-bit).
    Avx2,
    /// `x86_64` AVX-VNNI (256-bit `vpdpbusd`).
    AvxVnni,
    /// `x86_64` AVX-512F + BW + DQ + VL + VNNI (512-bit `vpdpbusd`).
    Avx512Vnni,
    /// `aarch64` baseline 128-bit NEON.
    Neon,
    /// `aarch64` NEON + `dotprod` (`vdotq_s32`).
    NeonDotProd,
    /// `aarch64` NEON + `i8mm` (`vusdotq_s32`).
    NeonI8mm,
}

impl SimdTier {
    /// Detect the highest supported SIMD tier on the current CPU.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if Self::Avx512Vnni.is_supported() {
                return Self::Avx512Vnni;
            }
            if Self::AvxVnni.is_supported() {
                return Self::AvxVnni;
            }
            if Self::Avx2.is_supported() {
                return Self::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if Self::NeonI8mm.is_supported() {
                return Self::NeonI8mm;
            }
            if Self::NeonDotProd.is_supported() {
                return Self::NeonDotProd;
            }
            if Self::Neon.is_supported() {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    /// Returns `true` if the current CPU supports executing kernels at `self`.
    #[must_use]
    pub fn is_supported(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::AvxVnni => {
                std::arch::is_x86_feature_detected!("avxvnni")
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Vnni => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
            }
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            #[cfg(target_arch = "aarch64")]
            Self::NeonDotProd => {
                std::arch::is_aarch64_feature_detected!("neon")
                    && std::arch::is_aarch64_feature_detected!("dotprod")
            }
            #[cfg(target_arch = "aarch64")]
            Self::NeonI8mm => {
                std::arch::is_aarch64_feature_detected!("neon")
                    && std::arch::is_aarch64_feature_detected!("i8mm")
            }
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Weight formats & block encoding / decoding
// ---------------------------------------------------------------------------

/// Supported packed weight formats for ragged CPU expert kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RaggedWeightFormat {
    /// Unquantized little-endian `f32` rows.
    F32,
    /// 32-element `Q8_0` blocks (`f16` scale + 32 × `i8`).
    Q8_0,
    /// 32-element `Q4_0` blocks (`f16` scale + 16 packed nibbles, offset `-8`).
    Q4_0,
    /// Unified 2-bit ternary `Q2` blocks (`f16` scale + 8 packed 2-bit codes,
    /// stored as `code + 2 ∈ 0..=3` representing `{-2, -1, 0, +1}`).
    Q2,
}

impl RaggedWeightFormat {
    /// Exact byte size of one row of length `k` (zero padding).
    ///
    /// # Panics
    /// Panics if a quantized format is given a `k` that is not a multiple of
    /// [`BLOCK_SIZE`].
    #[must_use]
    pub const fn row_bytes(self, k: usize) -> usize {
        match self {
            Self::F32 => k * std::mem::size_of::<f32>(),
            Self::Q8_0 => {
                assert!(k.is_multiple_of(BLOCK_SIZE), "Q8_0 k must be a multiple of 32");
                (k / BLOCK_SIZE) * Q8_0_BLOCK_BYTES
            }
            Self::Q4_0 => {
                assert!(k.is_multiple_of(BLOCK_SIZE), "Q4_0 k must be a multiple of 32");
                (k / BLOCK_SIZE) * Q4_0_BLOCK_BYTES
            }
            Self::Q2 => {
                assert!(k.is_multiple_of(BLOCK_SIZE), "Q2 k must be a multiple of 32");
                (k / BLOCK_SIZE) * Q2_BLOCK_BYTES
            }
        }
    }

    /// Encode a single `f32` row of length `k` into `dst` in `self`'s packed
    /// format with zero trailing padding.
    ///
    /// # Panics
    /// Panics if `row.len()` is not a multiple of [`BLOCK_SIZE`] for quantized
    /// formats.
    pub fn encode_row(self, row: &[f32], dst: &mut Vec<u8>) {
        match self {
            Self::F32 => {
                dst.reserve(row.len() * 4);
                for &v in row {
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Q8_0 => {
                assert!(row.len().is_multiple_of(BLOCK_SIZE));
                let blocks = row.len() / BLOCK_SIZE;
                dst.reserve(blocks * Q8_0_BLOCK_BYTES);
                for blk in row.as_chunks::<BLOCK_SIZE>().0 {
                    let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let d = f16::from_f32(scale);
                    let df = d.to_f32();
                    let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                    dst.extend_from_slice(&d.to_le_bytes());
                    for &v in blk {
                        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        dst.push(q as u8);
                    }
                }
            }
            Self::Q4_0 => {
                assert!(row.len().is_multiple_of(BLOCK_SIZE));
                let blocks = row.len() / BLOCK_SIZE;
                dst.reserve(blocks * Q4_0_BLOCK_BYTES);
                for blk in row.as_chunks::<BLOCK_SIZE>().0 {
                    let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                    let d = f16::from_f32(scale);
                    let df = d.to_f32();
                    let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                    dst.extend_from_slice(&d.to_le_bytes());
                    for j in 0..(BLOCK_SIZE / 2) {
                        let q0 = ((blk[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        let q1 = ((blk[j + 16] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                        dst.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                    }
                }
            }
            Self::Q2 => {
                assert!(row.len().is_multiple_of(BLOCK_SIZE));
                let blocks = row.len() / BLOCK_SIZE;
                dst.reserve(blocks * Q2_BLOCK_BYTES);
                for blk in row.as_chunks::<BLOCK_SIZE>().0 {
                    // Ternary {-1, 0, +1} (and -2) scaled by mean absolute value.
                    let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if amax > 0.0 { amax } else { 0.0 };
                    let d = f16::from_f32(scale);
                    let df = d.to_f32();
                    let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                    dst.extend_from_slice(&d.to_le_bytes());
                    for byte_idx in 0..(BLOCK_SIZE / 4) {
                        let mut packed = 0u8;
                        for lane in 0..4 {
                            let v = blk[byte_idx * 4 + lane];
                            let code = (v * inv).round().clamp(-2.0, 1.0) as i32;
                            let stored = (code + 2) as u8; // 0..=3
                            packed |= (stored & 0x03) << (2 * lane);
                        }
                        dst.push(packed);
                    }
                }
            }
        }
    }

    /// Encode a row-major `[n_rows, k]` matrix into a contiguous zero-padded
    /// weight slab.
    #[must_use]
    pub fn encode_matrix(self, values: &[f32], n_rows: usize, k: usize) -> Vec<u8> {
        assert_eq!(values.len(), n_rows * k, "matrix element count mismatch");
        let mut out = Vec::with_capacity(n_rows * self.row_bytes(k));
        for row in values.chunks_exact(k) {
            self.encode_row(row, &mut out);
        }
        out
    }

    /// Dequantize one packed row of length `k` into `out` (`out.len() == k`).
    pub fn dequantize_row(self, src: &[u8], k: usize, out: &mut [f32]) {
        assert_eq!(out.len(), k);
        assert_eq!(src.len(), self.row_bytes(k));
        match self {
            Self::F32 => {
                for (dst, &chunk) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(chunk);
                }
            }
            Self::Q8_0 => {
                for (blk_idx, blk) in src.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dst = &mut out[blk_idx * BLOCK_SIZE..(blk_idx + 1) * BLOCK_SIZE];
                    for (slot, &b) in dst.iter_mut().zip(&blk[2..]) {
                        *slot = d * f32::from(b as i8);
                    }
                }
            }
            Self::Q4_0 => {
                for (blk_idx, blk) in src.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dst = &mut out[blk_idx * BLOCK_SIZE..(blk_idx + 1) * BLOCK_SIZE];
                    let qs = &blk[2..];
                    for j in 0..(BLOCK_SIZE / 2) {
                        let byte = qs[j];
                        let q0 = i32::from(byte & 0x0F) - 8;
                        let q1 = i32::from(byte >> 4) - 8;
                        dst[j] = d * (q0 as f32);
                        dst[j + 16] = d * (q1 as f32);
                    }
                }
            }
            Self::Q2 => {
                for (blk_idx, blk) in src.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dst = &mut out[blk_idx * BLOCK_SIZE..(blk_idx + 1) * BLOCK_SIZE];
                    let qs = &blk[2..];
                    for byte_idx in 0..(BLOCK_SIZE / 4) {
                        let byte = qs[byte_idx];
                        for lane in 0..4 {
                            let code = i32::from((byte >> (2 * lane)) & 0x03) - 2;
                            dst[byte_idx * 4 + lane] = d * (code as f32);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Thread-local reusable ScratchArena (zero per-token heap allocations)
// ---------------------------------------------------------------------------

/// Per-thread reusable scratch arena backing per-token `hidden`, `gate`, `up`,
/// `accum`, and quantized activation buffers without per-token heap
/// allocations once warmed up.
#[derive(Debug, Default)]
pub struct ScratchArena {
    /// Post-activation hidden buffer (e.g. `silu(gate) * up`).
    pub hidden: Vec<f32>,
    /// Gate projection scratch buffer.
    pub gate: Vec<f32>,
    /// Up projection scratch buffer.
    pub up: Vec<f32>,
    /// Output accumulation / per-tile reduction buffer.
    pub accum: Vec<f32>,
    /// Quantized `i8` activations (one `i8` per input element).
    pub act_q8: Vec<i8>,
    /// Per-32-element activation block scales (`f32`).
    pub act_scales: Vec<f32>,
    /// Per-32-element activation integer sums (`Σ x_q[i]`) for exact offset
    /// cancellation in `Q8_0`, `Q4_0`, and `Q2` VNNI kernels.
    pub act_block_sums: Vec<i32>,
    /// Number of backing buffer growths/allocations performed over the arena's lifetime.
    alloc_count: usize,
}

impl ScratchArena {
    /// Create an empty scratch arena.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hidden: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            accum: Vec::new(),
            act_q8: Vec::new(),
            act_scales: Vec::new(),
            act_block_sums: Vec::new(),
            alloc_count: 0,
        }
    }

    #[inline]
    fn ensure_vec<T: Copy>(buf: &mut Vec<T>, len: usize, fill: T, alloc_count: &mut usize) {
        if buf.capacity() < len {
            let extra = len - buf.len();
            buf.reserve(extra);
            *alloc_count += 1;
        }
        buf.clear();
        buf.resize(len, fill);
    }

    /// Ensure `hidden`, `gate`, `up`, and `accum` have at least the requested
    /// lengths without reallocating if capacity is already sufficient.
    pub fn prepare_token(&mut self, hidden_len: usize, accum_len: usize) {
        Self::ensure_vec(&mut self.hidden, hidden_len, 0.0, &mut self.alloc_count);
        Self::ensure_vec(&mut self.gate, hidden_len, 0.0, &mut self.alloc_count);
        Self::ensure_vec(&mut self.up, hidden_len, 0.0, &mut self.alloc_count);
        Self::ensure_vec(&mut self.accum, accum_len, 0.0, &mut self.alloc_count);
    }

    /// Ensure `accum` has length `accum_len` zeroed without reallocating if
    /// capacity is already sufficient.
    pub fn prepare_accum(&mut self, accum_len: usize) {
        Self::ensure_vec(&mut self.accum, accum_len, 0.0, &mut self.alloc_count);
    }

    /// Quantize `x` into `self.act_q8`, `self.act_scales`, and
    /// `self.act_block_sums` in-place (reusing existing capacity).
    ///
    /// # Panics
    /// Panics if `x.len()` is not a multiple of [`BLOCK_SIZE`].
    pub fn quantize_activations(&mut self, x: &[f32]) {
        assert!(
            x.len().is_multiple_of(BLOCK_SIZE),
            "quantized activation length {} must be a multiple of {BLOCK_SIZE}",
            x.len()
        );
        let blocks = x.len() / BLOCK_SIZE;
        Self::ensure_vec(&mut self.act_q8, x.len(), 0i8, &mut self.alloc_count);
        Self::ensure_vec(&mut self.act_scales, blocks, 0.0f32, &mut self.alloc_count);
        Self::ensure_vec(&mut self.act_block_sums, blocks, 0i32, &mut self.alloc_count);

        for (b, blk) in x.as_chunks::<BLOCK_SIZE>().0.iter().enumerate() {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            self.act_scales[b] = scale;
            let dst = &mut self.act_q8[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
            let mut sum = 0i32;
            for (slot, &v) in dst.iter_mut().zip(blk) {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                *slot = q;
                sum += i32::from(q);
            }
            self.act_block_sums[b] = sum;
        }
    }

    /// Borrow the quantized activation view currently stored in this arena.
    #[must_use]
    pub fn act_view(&self) -> QuantizedActRef<'_> {
        QuantizedActRef {
            q8: &self.act_q8,
            scales: &self.act_scales,
            block_sums: &self.act_block_sums,
        }
    }

    /// Total number of backing buffer allocations/reallocations since creation.
    #[must_use]
    pub const fn alloc_count(&self) -> usize {
        self.alloc_count
    }

    /// Raw data pointers of `(hidden, gate, up, accum)` for zero-reallocation tests.
    #[must_use]
    pub fn buffer_ptrs(&self) -> (*const f32, *const f32, *const f32, *const f32) {
        (
            self.hidden.as_ptr(),
            self.gate.as_ptr(),
            self.up.as_ptr(),
            self.accum.as_ptr(),
        )
    }
}

thread_local! {
    static THREAD_SCRATCH: RefCell<ScratchArena> = const { RefCell::new(ScratchArena::new()) };
    /// Separate per-worker scratch for dequantizing down-projection rows inside
    /// a parallel region (kept distinct from `THREAD_SCRATCH` because Rayon
    /// also runs tasks on the calling thread).
    static WORKER_DOWN_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Borrow the current thread's reusable [`ScratchArena`].
pub fn with_thread_scratch<R>(f: impl FnOnce(&mut ScratchArena) -> R) -> R {
    THREAD_SCRATCH.with(|cell| f(&mut cell.borrow_mut()))
}

/// Read-only view of quantized activations shared across Rayon workers in a
/// layer dispatch.
#[derive(Clone, Copy)]
pub struct QuantizedActRef<'a> {
    pub q8: &'a [i8],
    pub scales: &'a [f32],
    pub block_sums: &'a [i32],
}

// ---------------------------------------------------------------------------
// Indirect ragged (offset, tile_a, tile_b) table
// ---------------------------------------------------------------------------

/// One active expert's entry in the indirect ragged dispatch table.
///
/// The expert's width `w` is decomposed via [`ExpertWidth::tiles`] into at most
/// two exact power-of-2 tiles `(tile_a, tile_b)` with zero padding bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaggedExpertEntry {
    /// Logical expert index inside the layer.
    pub expert_id: u32,
    /// Byte offset of this expert's first row inside the layer weight slab.
    pub byte_offset: usize,
    /// Primary exact power-of-2 tile width (`2^a`, or `0` if skipped).
    pub tile_a: usize,
    /// Secondary exact power-of-2 tile width (`2^b`, or `0` if single power of 2).
    pub tile_b: usize,
    /// Routing weight (ignored and treated as `1.0` when `expert_selection_only == true`).
    pub route_weight: f32,
}

impl RaggedExpertEntry {
    /// Construct an entry from a validated [`ExpertWidth`] and slab byte offset.
    #[must_use]
    pub const fn new(expert_id: u32, byte_offset: usize, width: ExpertWidth, route_weight: f32) -> Self {
        let (tile_a, tile_b) = width.tiles();
        Self {
            expert_id,
            byte_offset,
            tile_a,
            tile_b,
            route_weight,
        }
    }

    /// Total neuron width `tile_a + tile_b` of this expert.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.tile_a + self.tile_b
    }
}

/// One exact power-of-2 tile work item executed inside the single Rayon
/// parallel region of a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileWorkItem {
    /// Index of the parent expert within the active `entries` slice.
    pub active_idx: usize,
    /// Byte offset of the first row of this tile inside the weight slab.
    pub byte_offset: usize,
    /// Output neuron offset of this tile inside the concatenated active-expert output.
    pub out_row_offset: usize,
    /// Exact power-of-2 row count of this tile (`1, 2, 4, 8, 16, ...`).
    pub rows: usize,
    /// Effective accumulation weight (`1.0` when `expert_selection_only == true`).
    pub scale: f32,
}

/// Flattened indirect tile table built from active [`RaggedExpertEntry`] items.
#[derive(Debug, Default)]
pub struct RaggedDispatchTable {
    pub items: SmallVec<[TileWorkItem; 64]>,
    pub total_rows: usize,
}

impl RaggedDispatchTable {
    /// Build an indirect tile table decomposing every active expert's
    /// `(tile_a, tile_b)` into exact power-of-2 work items with zero padding.
    #[must_use]
    pub fn build(entries: &[RaggedExpertEntry], row_bytes: usize, expert_selection_only: bool) -> Self {
        let mut items = SmallVec::new();
        let mut out_row_cursor = 0usize;

        for (active_idx, entry) in entries.iter().enumerate() {
            let scale = if expert_selection_only { 1.0 } else { entry.route_weight };
            let mut local_row = 0usize;
            for tile_rows in [entry.tile_a, entry.tile_b] {
                if tile_rows == 0 {
                    continue;
                }
                debug_assert!(tile_rows.is_power_of_two(), "tile_rows {tile_rows} must be a power of 2");
                // Split large power-of-2 tiles into power-of-2 sub-tiles for
                // balanced Rayon scheduling across cores.
                let step = tile_rows.min(MAX_SUBTILE_ROWS);
                let mut sub = 0usize;
                while sub < tile_rows {
                    let row_in_expert = local_row + sub;
                    items.push(TileWorkItem {
                        active_idx,
                        byte_offset: entry.byte_offset + row_in_expert * row_bytes,
                        out_row_offset: out_row_cursor + row_in_expert,
                        rows: step,
                        scale,
                    });
                    sub += step;
                }
                local_row += tile_rows;
            }
            out_row_cursor += entry.width();
        }

        Self {
            items,
            total_rows: out_row_cursor,
        }
    }
}

// ---------------------------------------------------------------------------
// Grouped ragged CPU dispatcher
// ---------------------------------------------------------------------------

/// Grouped ragged $2^a / 2^a + 2^b$ CPU dispatcher.
///
/// Executes all active ragged experts of a layer in a **single Rayon parallel
/// region** over an indirect `(byte_offset, tile_a, tile_b)` table using the
/// selected [`SimdTier`].
#[derive(Debug, Clone, Copy)]
pub struct RaggedCpuDispatch {
    /// Active SIMD kernel tier.
    pub tier: SimdTier,
    /// When `true` (Mummu v2 default), active experts accumulate unscaled with
    /// weight `1.0`; when `false`, each expert scales by `entry.route_weight`.
    pub expert_selection_only: bool,
}

impl Default for RaggedCpuDispatch {
    fn default() -> Self {
        Self::new()
    }
}

impl RaggedCpuDispatch {
    /// Construct a dispatcher using the highest SIMD tier supported by this CPU
    /// and `expert_selection_only = true`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tier: SimdTier::detect(),
            expert_selection_only: true,
        }
    }

    /// Construct a dispatcher pinned to a specific [`SimdTier`] (e.g. for
    /// cross-tier parity tests).
    ///
    /// # Panics
    /// Panics if `tier` is not supported on the current CPU.
    #[must_use]
    pub fn with_tier(tier: SimdTier, expert_selection_only: bool) -> Self {
        assert!(tier.is_supported(), "SimdTier::{tier:?} is not supported on this CPU");
        Self {
            tier,
            expert_selection_only,
        }
    }

    /// Execute a grouped ragged projection across all active experts in a
    /// **single Rayon parallel region**.
    ///
    /// For each active expert `e` with width `w_e = tile_a + tile_b`, writes
    /// `w_e` outputs (`scale * dot(W_e[r], x)`) contiguously into `out`
    /// (`out.len() == sum_e w_e`).
    ///
    /// # Panics
    /// Panics if `out.len()` does not match the sum of active expert widths or
    /// if any tile extends past `slab.len()`.
    pub fn dispatch_project(
        &self,
        x: &[f32],
        slab: &[u8],
        format: RaggedWeightFormat,
        entries: &[RaggedExpertEntry],
        out: &mut [f32],
    ) {
        let k = x.len();
        let row_bytes = format.row_bytes(k);
        let table = RaggedDispatchTable::build(entries, row_bytes, self.expert_selection_only);
        assert_eq!(
            out.len(),
            table.total_rows,
            "output len {} != total active ragged rows {}",
            out.len(),
            table.total_rows
        );
        if table.items.is_empty() {
            return;
        }

        let tier = self.tier;
        // Raw pointer wrapper for disjoint per-tile output writes inside the
        // single Rayon parallel region.
        let out_ptr = SendMutPtr(out.as_mut_ptr());

        with_thread_scratch(|arena| {
            let act_view = if format != RaggedWeightFormat::F32 {
                arena.quantize_activations(x);
                Some(arena.act_view())
            } else {
                None
            };

            // Single Rayon parallel region over every active expert's power-of-2 tiles.
            table.items.par_iter().for_each(|tile| {
                let tile_bytes = tile.rows * row_bytes;
                let tile_slab = &slab[tile.byte_offset..tile.byte_offset + tile_bytes];
                for r in 0..tile.rows {
                    let row = &tile_slab[r * row_bytes..(r + 1) * row_bytes];
                    let dot = match format {
                        RaggedWeightFormat::F32 => dot_f32_bytes(tier, row, x),
                        RaggedWeightFormat::Q8_0 => {
                            dot_q8_0(tier, row, act_view.expect("quantized acts"))
                        }
                        RaggedWeightFormat::Q4_0 => {
                            dot_q4_0(tier, row, act_view.expect("quantized acts"))
                        }
                        RaggedWeightFormat::Q2 => {
                            dot_q2(tier, row, act_view.expect("quantized acts"))
                        }
                    };
                    // SAFETY: each `TileWorkItem` owns a strictly disjoint
                    // `[out_row_offset .. out_row_offset + rows)` range within `out`,
                    // and `out` outlives this parallel region.
                    unsafe {
                        *out_ptr.ptr().add(tile.out_row_offset + r) = tile.scale * dot;
                    }
                }
            });
        });
    }

    /// Execute a full grouped ragged SwiGLU MoE FFN layer across all active
    /// experts in a **single Rayon parallel region**, accumulating into
    /// `out[0..d_model]`.
    ///
    /// Layout: for each active expert `e` of width `w_e = tile_a + tile_b`,
    /// `gate_slab`, `up_slab`, and `down_slab` each store `w_e` contiguous rows
    /// of length `d_model` (neuron-major, zero padding) starting at
    /// `entry.byte_offset`.
    ///
    /// Accumulation is deterministic across thread counts: each tile writes its
    /// partial `d_model` contribution into a disjoint slice of the caller's
    /// reusable [`ScratchArena::accum`] buffer inside the single parallel
    /// region, followed by a deterministic sum into `out`.
    ///
    /// # Panics
    /// Panics if `x.len() != out.len()` or if any slab is too small for the
    /// active experts.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_swiglu_layer(
        &self,
        x: &[f32],
        gate_slab: &[u8],
        up_slab: &[u8],
        down_slab: &[u8],
        format: RaggedWeightFormat,
        entries: &[RaggedExpertEntry],
        out: &mut [f32],
    ) {
        let d_model = x.len();
        assert_eq!(out.len(), d_model, "output dim must match input dim");
        out.fill(0.0);

        let row_bytes = format.row_bytes(d_model);
        let table = RaggedDispatchTable::build(entries, row_bytes, self.expert_selection_only);
        if table.items.is_empty() {
            return;
        }

        let tier = self.tier;
        let num_tiles = table.items.len();

        with_thread_scratch(|arena| {
            arena.prepare_token(table.total_rows, num_tiles * d_model);
            if format != RaggedWeightFormat::F32 {
                arena.quantize_activations(x);
            }
            let act_view = if format != RaggedWeightFormat::F32 {
                Some(QuantizedActRef {
                    q8: &arena.act_q8,
                    scales: &arena.act_scales,
                    block_sums: &arena.act_block_sums,
                })
            } else {
                None
            };

            let gate_ptr = SendMutPtr(arena.gate.as_mut_ptr());
            let up_ptr = SendMutPtr(arena.up.as_mut_ptr());
            let hidden_ptr = SendMutPtr(arena.hidden.as_mut_ptr());

            // Single Rayon parallel region covering all active experts' (tile_a, tile_b)
            // gate, up, SiLU activation, and down accumulation.
            arena
                .accum
                .par_chunks_mut(d_model)
                .zip(table.items.par_iter())
                .for_each(|(tile_acc, tile)| {
                    tile_acc.fill(0.0);
                    let tile_bytes = tile.rows * row_bytes;
                    let g_slab = &gate_slab[tile.byte_offset..tile.byte_offset + tile_bytes];
                    let u_slab = &up_slab[tile.byte_offset..tile.byte_offset + tile_bytes];
                    let d_slab = &down_slab[tile.byte_offset..tile.byte_offset + tile_bytes];

                    WORKER_DOWN_SCRATCH.with(|cell| {
                        let mut down_buf = cell.borrow_mut();
                        if down_buf.capacity() < d_model {
                            let extra = d_model - down_buf.len();
                            down_buf.reserve(extra);
                        }
                        down_buf.clear();
                        down_buf.resize(d_model, 0.0);
                        let down_row = &mut down_buf[..d_model];

                        for r in 0..tile.rows {
                            let off = r * row_bytes;
                            let g_row = &g_slab[off..off + row_bytes];
                            let u_row = &u_slab[off..off + row_bytes];
                            let d_row = &d_slab[off..off + row_bytes];

                            let g = match format {
                                RaggedWeightFormat::F32 => dot_f32_bytes(tier, g_row, x),
                                RaggedWeightFormat::Q8_0 => {
                                    dot_q8_0(tier, g_row, act_view.expect("quantized acts"))
                                }
                                RaggedWeightFormat::Q4_0 => {
                                    dot_q4_0(tier, g_row, act_view.expect("quantized acts"))
                                }
                                RaggedWeightFormat::Q2 => {
                                    dot_q2(tier, g_row, act_view.expect("quantized acts"))
                                }
                            };
                            let u = match format {
                                RaggedWeightFormat::F32 => dot_f32_bytes(tier, u_row, x),
                                RaggedWeightFormat::Q8_0 => {
                                    dot_q8_0(tier, u_row, act_view.expect("quantized acts"))
                                }
                                RaggedWeightFormat::Q4_0 => {
                                    dot_q4_0(tier, u_row, act_view.expect("quantized acts"))
                                }
                                RaggedWeightFormat::Q2 => {
                                    dot_q2(tier, u_row, act_view.expect("quantized acts"))
                                }
                            };
                            let h = silu(g) * u;
                            let scaled_h = tile.scale * h;

                            // SAFETY: each tile writes disjoint indices in `gate`, `up`, `hidden`.
                            unsafe {
                                let idx = tile.out_row_offset + r;
                                *gate_ptr.ptr().add(idx) = g;
                                *up_ptr.ptr().add(idx) = u;
                                *hidden_ptr.ptr().add(idx) = h;
                            }

                            format.dequantize_row(d_row, d_model, down_row);
                            axpy_f32(tier, scaled_h, down_row, tile_acc);
                        }
                    });
                });

            // Deterministic reduction across tile partial sums in fixed tile order.
            for tile_acc in arena.accum.chunks_exact(d_model) {
                for (o, &v) in out.iter_mut().zip(tile_acc) {
                    *o += v;
                }
            }
        });
    }
}

/// Wrapper for sharing a disjointly-indexed `*mut f32` across Rayon workers.
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);

impl SendMutPtr {
    #[inline]
    const fn ptr(self) -> *mut f32 {
        self.0
    }
}

// SAFETY: callers strictly partition writes into disjoint index ranges per
// parallel task and join before the backing slice is dropped or read.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// Inner-product dispatch (F32, Q8_0, Q4_0, Q2) & AXPY
// ---------------------------------------------------------------------------

#[inline]
fn dot_f32_bytes(tier: SimdTier, w_bytes: &[u8], x: &[f32]) -> f32 {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe { x86::dot_f32_avx512(w_bytes, x) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni | SimdTier::Avx2 => unsafe { x86::dot_f32_avx2(w_bytes, x) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon | SimdTier::NeonDotProd | SimdTier::NeonI8mm => unsafe {
            arm::dot_f32_neon(w_bytes, x)
        },
        _ => scalar_dot_f32_bytes(w_bytes, x),
    }
}

#[inline]
fn dot_q8_0(tier: SimdTier, w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe { x86::dot_q8_0_avx512_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni => unsafe { x86::dot_q8_0_avx_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => unsafe { x86::dot_q8_0_avx2(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonI8mm => unsafe { arm::dot_q8_0_i8mm(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonDotProd => unsafe { arm::dot_q8_0_dotprod(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe { arm::dot_q8_0_neon(w_bytes, act) },
        _ => scalar_dot_q8_0(w_bytes, act),
    }
}

#[inline]
fn dot_q4_0(tier: SimdTier, w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe { x86::dot_q4_0_avx512_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni => unsafe { x86::dot_q4_0_avx_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => unsafe { x86::dot_q4_0_avx2(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonI8mm => unsafe { arm::dot_q4_0_i8mm(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonDotProd => unsafe { arm::dot_q4_0_dotprod(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe { arm::dot_q4_0_neon(w_bytes, act) },
        _ => scalar_dot_q4_0(w_bytes, act),
    }
}

#[inline]
fn dot_q2(tier: SimdTier, w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe { x86::dot_q2_avx512_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni => unsafe { x86::dot_q2_avx_vnni(w_bytes, act) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx2 => unsafe { x86::dot_q2_avx2(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonI8mm => unsafe { arm::dot_q2_i8mm(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::NeonDotProd => unsafe { arm::dot_q2_dotprod(w_bytes, act) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon => unsafe { arm::dot_q2_neon(w_bytes, act) },
        _ => scalar_dot_q2(w_bytes, act),
    }
}

#[inline]
fn axpy_f32(tier: SimdTier, alpha: f32, x: &[f32], y: &mut [f32]) {
    match tier {
        #[cfg(target_arch = "x86_64")]
        SimdTier::Avx512Vnni => unsafe { x86::axpy_f32_avx512(alpha, x, y) },
        #[cfg(target_arch = "x86_64")]
        SimdTier::AvxVnni | SimdTier::Avx2 => unsafe { x86::axpy_f32_avx2(alpha, x, y) },
        #[cfg(target_arch = "aarch64")]
        SimdTier::Neon | SimdTier::NeonDotProd | SimdTier::NeonI8mm => unsafe {
            arm::axpy_f32_neon(alpha, x, y)
        },
        _ => {
            for (dst, &src) in y.iter_mut().zip(x) {
                *dst += alpha * src;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable scalar reference kernels
// ---------------------------------------------------------------------------

#[inline]
fn scalar_dot_f32_bytes(w_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&chunk, &xv) in w_bytes.as_chunks::<4>().0.iter().zip(x) {
        let wv = f32::from_le_bytes(chunk);
        sum += wv * xv;
    }
    sum
}

#[inline]
fn scalar_dot_q8_0(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    let mut total = 0.0f32;
    for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let xq = &act.q8[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let mut isum = 0i32;
        for (&wb, &xb) in blk[2..].iter().zip(xq) {
            isum += i32::from(wb as i8) * i32::from(xb);
        }
        total += (d * act.scales[b]) * (isum as f32);
    }
    total
}

#[inline]
fn scalar_dot_q4_0(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    let mut total = 0.0f32;
    for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..];
        let xq = &act.q8[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let mut isum = 0i32;
        for j in 0..(BLOCK_SIZE / 2) {
            let byte = qs[j];
            let q0 = i32::from(byte & 0x0F) - 8;
            let q1 = i32::from(byte >> 4) - 8;
            isum += q0 * i32::from(xq[j]) + q1 * i32::from(xq[j + 16]);
        }
        total += (d * act.scales[b]) * (isum as f32);
    }
    total
}

#[inline]
fn scalar_dot_q2(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
    let mut total = 0.0f32;
    for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..];
        let xq = &act.q8[b * BLOCK_SIZE..(b + 1) * BLOCK_SIZE];
        let mut isum = 0i32;
        for (byte_idx, &byte) in qs.iter().enumerate().take(BLOCK_SIZE / 4) {
            let base = byte_idx * 4;
            for lane in 0..4 {
                let code = i32::from((byte >> (2 * lane)) & 0x03) - 2;
                isum += code * i32::from(xq[base + lane]);
            }
        }
        total += (d * act.scales[b]) * (isum as f32);
    }
    total
}

// ---------------------------------------------------------------------------
// x86_64 SIMD kernels: AVX2+FMA, AVX-VNNI (256-bit vpdpbusd), AVX-512 VNNI
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BLOCK_SIZE, Q2_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QuantizedActRef};
    use half::f16;
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_epi32_256(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_srli_si128::<8>(s1));
        let s3 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
        _mm_cvtsi128_si32(s3)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_ps_256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s1 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s1);
        let s2 = _mm_add_ps(s1, shuf);
        let s3 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
        _mm_cvtss_f32(s3)
    }

    /// Unpack 16 packed nibble bytes into 32 `u8` values in `0..=15`:
    /// low nibbles in bytes `0..16`, high nibbles in bytes `16..32`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn unpack_q4_block_256(qs: *const u8) -> __m256i {
        let raw = unsafe { _mm_loadu_si128(qs.cast()) };
        let mask = _mm_set1_epi8(0x0F);
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        _mm256_set_m128i(hi, lo)
    }

    /// Unpack 8 packed 2-bit bytes into 32 `u8` values in `0..=3` in element order.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn unpack_q2_block_256(qs: &[u8]) -> __m256i {
        let mut unpacked = [0u8; BLOCK_SIZE];
        for (byte_idx, &b) in qs.iter().enumerate().take(BLOCK_SIZE / 4) {
            let base = byte_idx * 4;
            unpacked[base] = b & 0x03;
            unpacked[base + 1] = (b >> 2) & 0x03;
            unpacked[base + 2] = (b >> 4) & 0x03;
            unpacked[base + 3] = (b >> 6) & 0x03;
        }
        unsafe { _mm256_loadu_si256(unpacked.as_ptr().cast()) }
    }

    // ---- F32 ----

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let w_ptr = w_bytes.as_ptr().cast::<f32>();
        let x_ptr = x.as_ptr();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            unsafe {
                let wv = _mm256_loadu_ps(w_ptr.add(i));
                let xv = _mm256_loadu_ps(x_ptr.add(i));
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            i += 8;
        }
        let mut sum = unsafe { hsum_ps_256(acc) };
        while i < n {
            let b = &w_bytes[i * 4..(i + 1) * 4];
            let wv = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            sum += wv * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) unsafe fn dot_f32_avx512(w_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let w_ptr = w_bytes.as_ptr().cast::<f32>();
        let x_ptr = x.as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            unsafe {
                let wv = _mm512_loadu_ps(w_ptr.add(i));
                let xv = _mm512_loadu_ps(x_ptr.add(i));
                acc = _mm512_fmadd_ps(wv, xv, acc);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            let b = &w_bytes[i * 4..(i + 1) * 4];
            let wv = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            sum += wv * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len();
        let va = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 8 <= n {
            unsafe {
                let xv = _mm256_loadu_ps(x.as_ptr().add(i));
                let yv = _mm256_loadu_ps(y.as_ptr().add(i));
                let res = _mm256_fmadd_ps(va, xv, yv);
                _mm256_storeu_ps(y.as_mut_ptr().add(i), res);
            }
            i += 8;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) unsafe fn axpy_f32_avx512(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len();
        let va = _mm512_set1_ps(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            unsafe {
                let xv = _mm512_loadu_ps(x.as_ptr().add(i));
                let yv = _mm512_loadu_ps(y.as_ptr().add(i));
                let res = _mm512_fmadd_ps(va, xv, yv);
                _mm512_storeu_ps(y.as_mut_ptr().add(i), res);
            }
            i += 16;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }

    // ---- AVX2 (integer without VNNI) ----

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q8_0_avx2(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let w_ptr = blk[2..].as_ptr();
            let x_ptr = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            // Widen 16 i8 -> 16 i16 per half; `madd_epi16` is 100% overflow-free
            // for all i8 values including -128.
            let (p0, p1) = unsafe {
                let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w_ptr.cast()));
                let x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_ptr.cast()));
                let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w_ptr.add(16).cast()));
                let x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_ptr.add(16).cast()));
                (_mm256_madd_epi16(w0, x0), _mm256_madd_epi16(w1, x1))
            };
            let isum = unsafe { hsum_epi32_256(_mm256_add_epi32(p0, p1)) };
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q4_0_avx2(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let w_u8 = unsafe { unpack_q4_block_256(blk[2..].as_ptr()) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            // Max pair sum = 2 * 15 * 128 = 3840 << i16::MAX, so zero saturation.
            let prod16 = _mm256_maddubs_epi16(w_u8, x_i8);
            let prod32 = _mm256_madd_epi16(prod16, ones);
            let isum = unsafe { hsum_epi32_256(prod32) } - 8 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_q2_avx2(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let w_u8 = unsafe { unpack_q2_block_256(&blk[2..]) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            let prod16 = _mm256_maddubs_epi16(w_u8, x_i8);
            let prod32 = _mm256_madd_epi16(prod16, ones);
            let isum = unsafe { hsum_epi32_256(prod32) } - 2 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    // ---- AVX-VNNI (256-bit VEX-encoded vpdpbusd) ----

    #[target_feature(enable = "avxvnni,avx2,fma")]
    pub(super) unsafe fn dot_q8_0_avx_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let sign_flip = _mm256_set1_epi8(i8::MIN);
        let zero = _mm256_setzero_si256();
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let (w_i8, x_i8) = unsafe {
                (
                    _mm256_loadu_si256(blk[2..].as_ptr().cast()),
                    _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()),
                )
            };
            // `w_u8 = w_i8 ^ 0x80 = w_i8 + 128` -> `sum(w_i8 * x) = sum(w_u8 * x) - 128 * sum(x)`.
            let w_u8 = _mm256_xor_si256(w_i8, sign_flip);
            let prod32 = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod32) } - 128 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avxvnni,avx2,fma")]
    pub(super) unsafe fn dot_q4_0_avx_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = _mm256_setzero_si256();
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let w_u8 = unsafe { unpack_q4_block_256(blk[2..].as_ptr()) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            let prod32 = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod32) } - 8 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avxvnni,avx2,fma")]
    pub(super) unsafe fn dot_q2_avx_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = _mm256_setzero_si256();
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let w_u8 = unsafe { unpack_q2_block_256(&blk[2..]) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            let prod32 = _mm256_dpbusd_avx_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod32) } - 2 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    // ---- AVX-512 VNNI (512-bit vpdpbusd, two 32-element blocks per instruction) ----

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) unsafe fn dot_q8_0_avx512_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let blocks = act.scales.len();
        let sign_flip512 = _mm512_set1_epi8(i8::MIN);
        let zero512 = _mm512_setzero_si512();
        let mut total = 0.0f32;
        let mut b = 0usize;
        while b + 2 <= blocks {
            let blk0 = &w_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let blk1 = &w_bytes[(b + 1) * Q8_0_BLOCK_BYTES..(b + 2) * Q8_0_BLOCK_BYTES];
            let d0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
            let d1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
            let (w0, w1, x512) = unsafe {
                (
                    _mm256_loadu_si256(blk0[2..].as_ptr().cast()),
                    _mm256_loadu_si256(blk1[2..].as_ptr().cast()),
                    _mm512_loadu_si512(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()),
                )
            };
            let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1);
            let w_u8 = _mm512_xor_si512(w512, sign_flip512);
            let prod = _mm512_dpbusd_epi32(zero512, w_u8, x512);
            let lo = _mm512_castsi512_si256(prod);
            let hi = _mm512_extracti64x4_epi64::<1>(prod);
            let isum0 = unsafe { hsum_epi32_256(lo) } - 128 * act.block_sums[b];
            let isum1 = unsafe { hsum_epi32_256(hi) } - 128 * act.block_sums[b + 1];
            total += (d0 * act.scales[b]) * (isum0 as f32);
            total += (d1 * act.scales[b + 1]) * (isum1 as f32);
            b += 2;
        }
        if b < blocks {
            let blk = &w_bytes[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let sign_flip = _mm256_set1_epi8(i8::MIN);
            let zero = _mm256_setzero_si256();
            let (w_i8, x_i8) = unsafe {
                (
                    _mm256_loadu_si256(blk[2..].as_ptr().cast()),
                    _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()),
                )
            };
            let w_u8 = _mm256_xor_si256(w_i8, sign_flip);
            let prod = _mm256_dpbusd_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod) } - 128 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) unsafe fn dot_q4_0_avx512_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let blocks = act.scales.len();
        let zero512 = _mm512_setzero_si512();
        let mut total = 0.0f32;
        let mut b = 0usize;
        while b + 2 <= blocks {
            let blk0 = &w_bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
            let blk1 = &w_bytes[(b + 1) * Q4_0_BLOCK_BYTES..(b + 2) * Q4_0_BLOCK_BYTES];
            let d0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
            let d1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
            let (w0, w1, x512) = unsafe {
                (
                    unpack_q4_block_256(blk0[2..].as_ptr()),
                    unpack_q4_block_256(blk1[2..].as_ptr()),
                    _mm512_loadu_si512(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()),
                )
            };
            let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1);
            let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
            let lo = _mm512_castsi512_si256(prod);
            let hi = _mm512_extracti64x4_epi64::<1>(prod);
            let isum0 = unsafe { hsum_epi32_256(lo) } - 8 * act.block_sums[b];
            let isum1 = unsafe { hsum_epi32_256(hi) } - 8 * act.block_sums[b + 1];
            total += (d0 * act.scales[b]) * (isum0 as f32);
            total += (d1 * act.scales[b + 1]) * (isum1 as f32);
            b += 2;
        }
        if b < blocks {
            let blk = &w_bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let zero = _mm256_setzero_si256();
            let w_u8 = unsafe { unpack_q4_block_256(blk[2..].as_ptr()) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            let prod = _mm256_dpbusd_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod) } - 8 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")]
    pub(super) unsafe fn dot_q2_avx512_vnni(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let blocks = act.scales.len();
        let zero512 = _mm512_setzero_si512();
        let mut total = 0.0f32;
        let mut b = 0usize;
        while b + 2 <= blocks {
            let blk0 = &w_bytes[b * Q2_BLOCK_BYTES..(b + 1) * Q2_BLOCK_BYTES];
            let blk1 = &w_bytes[(b + 1) * Q2_BLOCK_BYTES..(b + 2) * Q2_BLOCK_BYTES];
            let d0 = f16::from_le_bytes([blk0[0], blk0[1]]).to_f32();
            let d1 = f16::from_le_bytes([blk1[0], blk1[1]]).to_f32();
            let (w0, w1, x512) = unsafe {
                (
                    unpack_q2_block_256(&blk0[2..]),
                    unpack_q2_block_256(&blk1[2..]),
                    _mm512_loadu_si512(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()),
                )
            };
            let w512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1);
            let prod = _mm512_dpbusd_epi32(zero512, w512, x512);
            let lo = _mm512_castsi512_si256(prod);
            let hi = _mm512_extracti64x4_epi64::<1>(prod);
            let isum0 = unsafe { hsum_epi32_256(lo) } - 2 * act.block_sums[b];
            let isum1 = unsafe { hsum_epi32_256(hi) } - 2 * act.block_sums[b + 1];
            total += (d0 * act.scales[b]) * (isum0 as f32);
            total += (d1 * act.scales[b + 1]) * (isum1 as f32);
            b += 2;
        }
        if b < blocks {
            let blk = &w_bytes[b * Q2_BLOCK_BYTES..(b + 1) * Q2_BLOCK_BYTES];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let zero = _mm256_setzero_si256();
            let w_u8 = unsafe { unpack_q2_block_256(&blk[2..]) };
            let x_i8 = unsafe { _mm256_loadu_si256(act.q8.as_ptr().add(b * BLOCK_SIZE).cast()) };
            let prod = _mm256_dpbusd_epi32(zero, w_u8, x_i8);
            let isum = unsafe { hsum_epi32_256(prod) } - 2 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }
}

// ---------------------------------------------------------------------------
// aarch64 SIMD kernels: NEON, NEON dotprod (`vdotq_s32`), NEON i8mm (`vusdotq_s32`)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{BLOCK_SIZE, Q2_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QuantizedActRef};
    use half::f16;
    #[allow(clippy::wildcard_imports)]
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_f32_neon(w_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let w_ptr = w_bytes.as_ptr().cast::<f32>();
        let x_ptr = x.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            unsafe {
                let wv = vld1q_f32(w_ptr.add(i));
                let xv = vld1q_f32(x_ptr.add(i));
                acc = vfmaq_f32(acc, wv, xv);
            }
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            let b = &w_bytes[i * 4..(i + 1) * 4];
            let wv = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            sum += wv * x[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn axpy_f32_neon(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len();
        let va = vdupq_n_f32(alpha);
        let mut i = 0usize;
        while i + 4 <= n {
            unsafe {
                let xv = vld1q_f32(x.as_ptr().add(i));
                let yv = vld1q_f32(y.as_ptr().add(i));
                vst1q_f32(y.as_mut_ptr().add(i), vfmaq_f32(yv, va, xv));
            }
            i += 4;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }

    #[inline]
    fn unpack_q2_u8(qs: &[u8]) -> [u8; BLOCK_SIZE] {
        let mut out = [0u8; BLOCK_SIZE];
        for (byte_idx, &b) in qs.iter().enumerate().take(BLOCK_SIZE / 4) {
            let base = byte_idx * 4;
            out[base] = b & 0x03;
            out[base + 1] = (b >> 2) & 0x03;
            out[base + 2] = (b >> 4) & 0x03;
            out[base + 3] = (b >> 6) & 0x03;
        }
        out
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn dot_s8x16_neon(w: int8x16_t, x: int8x16_t) -> i32 {
        let lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
        let hi = vmull_s8(vget_high_s8(w), vget_high_s8(x));
        let s = vpadalq_s16(vpaddlq_s16(lo), hi);
        vaddvq_s32(s)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_q8_0_neon(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let wp = blk[2..].as_ptr().cast::<i8>();
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let isum = unsafe {
                dot_s8x16_neon(vld1q_s8(wp), vld1q_s8(xp))
                    + dot_s8x16_neon(vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_q4_0_neon(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let mask = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let raw = unsafe { vld1q_u8(blk[2..].as_ptr()) };
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let isum = unsafe {
                dot_s8x16_neon(w0, vld1q_s8(xp)) + dot_s8x16_neon(w1, vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_q2_neon(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let bias = vdupq_n_s8(2);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let u = unpack_q2_u8(&blk[2..]);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let isum = unsafe {
                let w0 = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(u.as_ptr())), bias);
                let w1 = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(u.as_ptr().add(16))), bias);
                dot_s8x16_neon(w0, vld1q_s8(xp)) + dot_s8x16_neon(w1, vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_q8_0_dotprod(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let wp = blk[2..].as_ptr().cast::<i8>();
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let a0 = vdotq_s32(zero, vld1q_s8(wp), vld1q_s8(xp));
                vdotq_s32(a0, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (vaddvq_s32(acc) as f32);
        }
        total
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_q4_0_dotprod(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let mask = vdupq_n_u8(0x0F);
        let bias = vdupq_n_s8(8);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let raw = unsafe { vld1q_u8(blk[2..].as_ptr()) };
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let a0 = vdotq_s32(zero, w0, vld1q_s8(xp));
                vdotq_s32(a0, w1, vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (vaddvq_s32(acc) as f32);
        }
        total
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_q2_dotprod(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let bias = vdupq_n_s8(2);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let u = unpack_q2_u8(&blk[2..]);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let w0 = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(u.as_ptr())), bias);
                let w1 = vsubq_s8(vreinterpretq_s8_u8(vld1q_u8(u.as_ptr().add(16))), bias);
                let a0 = vdotq_s32(zero, w0, vld1q_s8(xp));
                vdotq_s32(a0, w1, vld1q_s8(xp.add(16)))
            };
            total += (d * act.scales[b]) * (vaddvq_s32(acc) as f32);
        }
        total
    }

    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn dot_q8_0_i8mm(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let flip = vdupq_n_u8(0x80);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let wp = blk[2..].as_ptr();
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let w0 = veorq_u8(vld1q_u8(wp), flip);
                let w1 = veorq_u8(vld1q_u8(wp.add(16)), flip);
                let a0 = vusdotq_s32(zero, w0, vld1q_s8(xp));
                vusdotq_s32(a0, w1, vld1q_s8(xp.add(16)))
            };
            let isum = vaddvq_s32(acc) - 128 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn dot_q4_0_i8mm(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let mask = vdupq_n_u8(0x0F);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q4_0_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let raw = unsafe { vld1q_u8(blk[2..].as_ptr()) };
            let w0 = vandq_u8(raw, mask);
            let w1 = vshrq_n_u8::<4>(raw);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let a0 = vusdotq_s32(zero, w0, vld1q_s8(xp));
                vusdotq_s32(a0, w1, vld1q_s8(xp.add(16)))
            };
            let isum = vaddvq_s32(acc) - 8 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }

    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn dot_q2_i8mm(w_bytes: &[u8], act: QuantizedActRef<'_>) -> f32 {
        let zero = vdupq_n_s32(0);
        let mut total = 0.0f32;
        for (b, blk) in w_bytes.as_chunks::<Q2_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let u = unpack_q2_u8(&blk[2..]);
            let xp = unsafe { act.q8.as_ptr().add(b * BLOCK_SIZE) };
            let acc = unsafe {
                let w0 = vld1q_u8(u.as_ptr());
                let w1 = vld1q_u8(u.as_ptr().add(16));
                let a0 = vusdotq_s32(zero, w0, vld1q_s8(xp));
                vusdotq_s32(a0, w1, vld1q_s8(xp.add(16)))
            };
            let isum = vaddvq_s32(acc) - 2 * act.block_sums[b];
            total += (d * act.scales[b]) * (isum as f32);
        }
        total
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// All required ragged expert widths covering pure `2^a` and `2^a + 2^b`.
    const RAGGED_WIDTHS: [usize; 10] = [2, 3, 6, 12, 16, 24, 32, 48, 64, 96];

    fn pseudo_vec(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) / ((1u64 << 24) as f32);
                u * 2.0 - 1.0
            })
            .collect()
    }

    fn supported_tiers() -> Vec<SimdTier> {
        [
            SimdTier::Scalar,
            SimdTier::Avx2,
            SimdTier::AvxVnni,
            SimdTier::Avx512Vnni,
            SimdTier::Neon,
            SimdTier::NeonDotProd,
            SimdTier::NeonI8mm,
        ]
        .into_iter()
        .filter(|t| t.is_supported())
        .collect()
    }

    #[test]
    fn ragged_widths_decompose_to_exact_power_of_two_tiles_with_zero_padding() {
        let d_model = 128usize;
        let row_bytes = RaggedWeightFormat::Q4_0.row_bytes(d_model);
        let mut entries = Vec::new();
        let mut byte_offset = 0usize;

        // Include a SKIP (width = 0) expert alongside all 10 ragged widths.
        let mut all_widths = vec![0usize];
        all_widths.extend_from_slice(&RAGGED_WIDTHS);

        for (idx, &w) in all_widths.iter().enumerate() {
            let ew = ExpertWidth::new(w).expect("valid ragged width");
            let entry = RaggedExpertEntry::new(idx as u32, byte_offset, ew, 0.25);
            assert_eq!(entry.width(), w);
            if w > 0 {
                assert!(entry.tile_a.is_power_of_two());
                assert!(entry.tile_b == 0 || entry.tile_b.is_power_of_two());
                assert_eq!(entry.tile_a + entry.tile_b, w);
            } else {
                assert_eq!((entry.tile_a, entry.tile_b), (0, 0));
            }
            byte_offset += w * row_bytes;
            entries.push(entry);
        }

        let table = RaggedDispatchTable::build(&entries, row_bytes, true);
        let expected_total: usize = RAGGED_WIDTHS.iter().sum();
        assert_eq!(table.total_rows, expected_total);

        // Verify zero padding: tiles pack contiguously with no gaps or overlaps.
        let mut covered_rows = 0usize;
        for tile in &table.items {
            assert!(tile.rows.is_power_of_two());
            assert_eq!(tile.out_row_offset, covered_rows);
            assert_eq!(tile.byte_offset, covered_rows * row_bytes);
            assert_eq!(tile.scale, 1.0);
            covered_rows += tile.rows;
        }
        assert_eq!(covered_rows, expected_total);
    }

    #[test]
    fn grouped_ragged_project_parity_across_all_widths_and_formats() {
        let d_model = 160usize; // 5 blocks of 32 (exercises both 2-block AVX-512 pairs and odd tail block)
        let x = pseudo_vec(d_model, 0x1001);
        let total_rows: usize = RAGGED_WIDTHS.iter().sum();
        let weights_f32 = pseudo_vec(total_rows * d_model, 0x2002);

        for format in [
            RaggedWeightFormat::F32,
            RaggedWeightFormat::Q8_0,
            RaggedWeightFormat::Q4_0,
            RaggedWeightFormat::Q2,
        ] {
            let slab = format.encode_matrix(&weights_f32, total_rows, d_model);
            let row_bytes = format.row_bytes(d_model);

            // Build indirect ragged table with all 10 widths + one skipped expert.
            let mut entries = Vec::new();
            let mut byte_offset = 0usize;
            for (i, &w) in RAGGED_WIDTHS.iter().enumerate() {
                if i == 5 {
                    entries.push(RaggedExpertEntry::new(99, byte_offset, ExpertWidth::SKIP, 0.7));
                }
                let ew = ExpertWidth::new(w).unwrap();
                entries.push(RaggedExpertEntry::new(i as u32, byte_offset, ew, 0.1 + 0.07 * i as f32));
                byte_offset += w * row_bytes;
            }
            assert_eq!(byte_offset, slab.len());

            for selection_only in [true, false] {
                let scalar_dispatch = RaggedCpuDispatch::with_tier(SimdTier::Scalar, selection_only);
                let mut ref_out = vec![0.0f32; total_rows];
                scalar_dispatch.dispatch_project(&x, &slab, format, &entries, &mut ref_out);

                for tier in supported_tiers() {
                    let dispatch = RaggedCpuDispatch::with_tier(tier, selection_only);
                    let mut got = vec![0.0f32; total_rows];
                    dispatch.dispatch_project(&x, &slab, format, &entries, &mut got);

                    let tol = if format == RaggedWeightFormat::F32 { 1e-5 } else { 1e-6 };
                    let max_diff = got
                        .iter()
                        .zip(&ref_out)
                        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                    assert!(
                        max_diff <= tol,
                        "project mismatch for {format:?} on {tier:?} (selection_only={selection_only}): max_diff={max_diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn grouped_ragged_swiglu_layer_parity_across_all_widths_and_formats() {
        let d_model = 96usize; // 3 blocks of 32 (pair + odd tail)
        let x = pseudo_vec(d_model, 0x3003);
        let total_rows: usize = RAGGED_WIDTHS.iter().sum();
        let gate_f32 = pseudo_vec(total_rows * d_model, 0x4004);
        let up_f32 = pseudo_vec(total_rows * d_model, 0x5005);
        let down_f32 = pseudo_vec(total_rows * d_model, 0x6006);

        for format in [
            RaggedWeightFormat::F32,
            RaggedWeightFormat::Q8_0,
            RaggedWeightFormat::Q4_0,
            RaggedWeightFormat::Q2,
        ] {
            let gate_slab = format.encode_matrix(&gate_f32, total_rows, d_model);
            let up_slab = format.encode_matrix(&up_f32, total_rows, d_model);
            let down_slab = format.encode_matrix(&down_f32, total_rows, d_model);
            let row_bytes = format.row_bytes(d_model);

            let mut entries = Vec::new();
            let mut byte_offset = 0usize;
            for (i, &w) in RAGGED_WIDTHS.iter().enumerate() {
                let ew = ExpertWidth::new(w).unwrap();
                entries.push(RaggedExpertEntry::new(i as u32, byte_offset, ew, 0.2 + 0.05 * i as f32));
                byte_offset += w * row_bytes;
            }

            let scalar_dispatch = RaggedCpuDispatch::with_tier(SimdTier::Scalar, true);
            let mut ref_out = vec![0.0f32; d_model];
            scalar_dispatch.dispatch_swiglu_layer(
                &x,
                &gate_slab,
                &up_slab,
                &down_slab,
                format,
                &entries,
                &mut ref_out,
            );

            for tier in supported_tiers() {
                let dispatch = RaggedCpuDispatch::with_tier(tier, true);
                let mut got = vec![0.0f32; d_model];
                dispatch.dispatch_swiglu_layer(
                    &x,
                    &gate_slab,
                    &up_slab,
                    &down_slab,
                    format,
                    &entries,
                    &mut got,
                );

                let tol = if format == RaggedWeightFormat::F32 { 2e-4 } else { 1e-4 };
                let max_diff = got
                    .iter()
                    .zip(&ref_out)
                    .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
                assert!(
                    max_diff <= tol,
                    "swiglu mismatch for {format:?} on {tier:?}: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn scratch_arena_reuses_buffers_with_zero_reallocation() {
        let d_model = 128usize;
        let x = pseudo_vec(d_model, 0x7007);
        let widths = [6usize, 12, 24, 48];
        let total_rows: usize = widths.iter().sum();
        let format = RaggedWeightFormat::Q4_0;
        let row_bytes = format.row_bytes(d_model);

        let gate_slab = format.encode_matrix(&pseudo_vec(total_rows * d_model, 1), total_rows, d_model);
        let up_slab = format.encode_matrix(&pseudo_vec(total_rows * d_model, 2), total_rows, d_model);
        let down_slab = format.encode_matrix(&pseudo_vec(total_rows * d_model, 3), total_rows, d_model);

        let mut entries = Vec::new();
        let mut off = 0usize;
        for (i, &w) in widths.iter().enumerate() {
            entries.push(RaggedExpertEntry::new(i as u32, off, ExpertWidth::new(w).unwrap(), 1.0));
            off += w * row_bytes;
        }

        let dispatch = RaggedCpuDispatch::new();
        let mut out = vec![0.0f32; d_model];

        // Warmup call allocates the thread-local ScratchArena once.
        dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &entries, &mut out);
        let (allocs_after_warmup, ptrs_after_warmup) = with_thread_scratch(|arena| {
            (arena.alloc_count(), arena.buffer_ptrs())
        });
        assert!(allocs_after_warmup > 0, "warmup should have allocated buffers");

        // Repeated calls with same or smaller shapes must perform zero reallocations.
        for step in 0..16 {
            dispatch.dispatch_swiglu_layer(&x, &gate_slab, &up_slab, &down_slab, format, &entries, &mut out);
            let (allocs_now, ptrs_now) = with_thread_scratch(|arena| {
                (arena.alloc_count(), arena.buffer_ptrs())
            });
            assert_eq!(allocs_now, allocs_after_warmup, "reallocation occurred on step {step}");
            assert_eq!(ptrs_now, ptrs_after_warmup, "buffer pointers moved on step {step}");
        }
    }
}
