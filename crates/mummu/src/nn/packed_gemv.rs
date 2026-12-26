//! Packed m=1 GEMV for block-quantized weights — the kernel the whole
//! scheduler hunt pointed at.
//!
//! Burn's own quantized matmul at m=1 lands on a documented "extremely
//! hacky fix" (burn-cubecl `kernel/matmul/base.rs`): dequantize the ENTIRE
//! weight to f32, then float-matmul — 4x the traffic of the packed bytes,
//! a transient f32 weight allocation per call (the VRAM pool churn), and
//! the measured 0.91 ms/cluster against the host slab's 0.40. This module
//! reads the packed representation directly on every backend that holds
//! clusters:
//!
//! - **wgpu/CUDA** (`CubeBackend<R>`): a `#[cube]` kernel where each unit
//!   owns one u32 word (8 Q4S nibbles) per k-step — one packed word, one
//!   shared f32 scale, one x[k] broadcast, eight fused mul-adds, no
//!   cross-unit reduction. Weight traffic is the packed bytes, nothing
//!   else.
//! - **flex** (host): a threaded i8 GEMV over the backend's i8-unpacked
//!   storage (flex stores Q4 as one i8 per element) — 1.125 B/elem of
//!   traffic instead of the 4 B/elem of the f32 slab it can replace.
//!
//! The op is exact with respect to the stored quantization: it computes
//! `y[n] = Σ_k x[k] · scale(k, n/32) · q(k, n)` in f32, the same math the
//! dequantize-then-matmul reference performs, so parity against that
//! reference is a summation-order question only (tested below).
//!
//! Layout contract (asserted): `QuantValue::Q4S`, `QuantLevel::block([32])`,
//! `QuantParam::F32`, `QuantStore::PackedU32(0)` — the only format mummu
//! puts on a device (pack.rs `quantized_tensor_data`). Weights are
//! `[K, N]` row-major with blocks along N; blocks never straddle rows.

#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::backend_extension;
use burn::backend::tensor::{FloatTensor, QuantizedTensor};
use burn::backend::{Backend, Flex, Wgpu};
use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{DType, Tensor};

/// Is a weight tensor in one of the packed formats this module reads?
fn scheme_supported(scheme: &QuantScheme) -> bool {
    let n_blocks = matches!(scheme.value, QuantValue::Q4S | QuantValue::Q8S)
        && scheme.block_size().is_some_and(|b| b.to_dim_vec(1) == [32]);
    (n_blocks || is_kblock(scheme))
        && scheme.scale_dtype() == ScaleDtype::F32
        // PackedU32(0) is what accelerators hold; flex re-tags Native after
        // unpacking to i8 — both are exactly what the per-backend impls read.
        && matches!(scheme.store, QuantStore::PackedU32(0) | QuantStore::Native)
}

/// Input rows per scale in the K-axis layout ([`is_kblock`]) — the source
/// group of a ternary checkpoint (`PQ2_0`/`PTQ1_0` scale every 128 inputs of
/// one output row).
pub const KBLOCK: usize = 128;

/// The native ternary layout: `Q2S` values with `[KBLOCK, 1]` blocks, i.e.
/// one f32 scale per [`KBLOCK`] input rows of ONE output column.
///
/// Why a second layout: the pack's `[32]` blocks run along the output axis,
/// so one scale spans 32 output rows whose source scales differ — exact
/// for nothing ternary (5% error at Q4, measured on Bonsai's `attn_qkv`).
/// Blocks along the input axis are the source's own groups, so `−1/0/+1`
/// codes times the source scale reproduce the checkpoint bit for bit at
/// 2 bits per weight plus one scale per 128.
#[must_use]
pub fn is_kblock(scheme: &QuantScheme) -> bool {
    matches!(scheme.value, QuantValue::Q2S)
        && scheme
            .block_size()
            .is_some_and(|b| b.as_slice() == [128, 1])
}

/// The burn scheme of the native ternary layout ([`is_kblock`]).
#[must_use]
pub fn kblock_scheme() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::Q2S)
        .per_block([128, 1], ScaleDtype::F32)
}

/// Whether the packed path is enabled (`MUMMU_PACKED_GEMV`, default on —
/// `0`/`off`/`false` falls back to burn's dequantize-first matmul
/// everywhere, matching the repo's other default-on switches).
pub fn packed_gemv_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MUMMU_PACKED_GEMV").map_or(true, |v| {
            !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
        })
    })
}

/// Route one decode-shape matmul through the packed GEMV when everything
/// lines up (m=1, Q4S block-32, path enabled); `None` means the caller
/// should use its existing matmul.
#[must_use]
pub fn try_q4s_gemv(x: &Tensor<2>, w: &Tensor<2>) -> Option<Tensor<2>> {
    let DType::QFloat(scheme) = w.dtype() else {
        return None;
    };
    if !scheme_supported(&scheme) {
        return None;
    }
    let m = x.dims()[0];
    // Ahead of the `MUMMU_PACKED_GEMV` switch on purpose: for this layout
    // the "fallback" it selects computes garbage (see `kblock_matmul`).
    if is_kblock(&scheme) {
        return Some(kblock_matmul(x, w, m));
    }
    if !packed_gemv_enabled() {
        return None;
    }
    if m == 1 {
        let y = <burn::backend::Dispatch as Q4GemvOps>::q4s_gemv(
            x.clone().into_dispatch(),
            w.clone().into_dispatch(),
        );
        return Some(Tensor::from_dispatch(y));
    }
    // Prefill on the HOST: a real packed GEMM (SPEC P5.1) — the weight
    // bytes stream once for the whole batch instead of once per row. The
    // extension impl exists only for Flex, hence the device gate; the cap
    // matches the prefill chunk so a pathological batch shape still finds
    // the generic matmul.
    if (2..=FLEX_GEMM_MAX).contains(&m) && crate::backend::is_flex(&x.device()) {
        let y = <burn::backend::Dispatch as Q4GemmOps>::q4s_gemm(
            x.clone().into_dispatch(),
            w.clone().into_dispatch(),
        );
        return Some(Tensor::from_dispatch(y));
    }
    // Prefill elsewhere: row-by-row through the same exact op. Slower per
    // element than a real GEMM, but it never materializes the f32 weight —
    // the dequantize-first fallback's ~260 MB transient per matmul was the
    // VRAM-pool churn during prefill. Capped so pathological batch shapes
    // keep the old path.
    if m <= 64 {
        let rows: Vec<Tensor<2>> = (0..m)
            .map(|r| {
                let xr = x.clone().slice([r..r + 1, 0..x.dims()[1]]);
                let y = <burn::backend::Dispatch as Q4GemvOps>::q4s_gemv(
                    xr.into_dispatch(),
                    w.clone().into_dispatch(),
                );
                Tensor::from_dispatch(y)
            })
            .collect();
        return Some(Tensor::cat(rows, 0));
    }
    None
}

/// `x · w` for a weight in the K-axis ternary layout, at any batch.
///
/// Never `None`, unlike the block-32 routes: burn's own dequantize reads
/// `[128, 1]` blocks WRONG on the GPU (83% error on CUDA, measured
/// 2026-10-10 with `examples/ternary-gemv-probe`), so the generic
/// `x.matmul(w)` fallback must never see one of these weights. Decode and
/// short spans take the packed GEMV; the host batches through its GEMM;
/// wide spans on a device dequantize with [`KblockDequantOps`] — our own
/// kernel — and multiply in f32, the same transient the block-32 path's
/// dequantize-first matmul pays.
fn kblock_matmul(x: &Tensor<2>, w: &Tensor<2>, m: usize) -> Tensor<2> {
    let gemv = |xr: Tensor<2>| {
        Tensor::from_dispatch(<burn::backend::Dispatch as Q4GemvOps>::q4s_gemv(
            xr.into_dispatch(),
            w.clone().into_dispatch(),
        ))
    };
    if m == 1 {
        return gemv(x.clone());
    }
    if (2..=FLEX_GEMM_MAX).contains(&m) && crate::backend::is_flex(&x.device()) {
        return Tensor::from_dispatch(<burn::backend::Dispatch as Q4GemmOps>::q4s_gemm(
            x.clone().into_dispatch(),
            w.clone().into_dispatch(),
        ));
    }
    if m <= KBLOCK_ROWS_MAX {
        return gemv(x.clone());
    }
    // Column slabs of at most `KBLOCK_SLAB_BYTES` of f32 each. One whole
    // projection at a time ran the 27B out of device memory with every layer
    // on the card (2026-10-10, a 1505-token prompt): the FFN's three f32
    // copies (356 MB each) were live together and the pool reserved 9.0 GiB
    // for 5.7 in use. Slabs bound the transient to a few pool slices.
    let [k_len, width] = w.dims();
    let slab = kblock_slab(k_len, width);
    let parts: Vec<Tensor<2>> = (0..width)
        .step_by(slab)
        .map(|start| {
            let count = slab.min(width - start);
            let wf = Tensor::<2>::from_dispatch(
                <burn::backend::Dispatch as KblockDequantOps>::kblock_dequant(
                    w.clone().into_dispatch(),
                    start,
                    count,
                ),
            );
            super::linear::product(x.clone(), wf)
        })
        .collect();
    if parts.len() == 1 {
        parts.into_iter().next().expect("one slab")
    } else {
        Tensor::cat(parts, 1)
    }
}

/// The widest batch the multi-row packed kernel takes; wider spans
/// dequantize and use the tensor cores.
pub const KBLOCK_ROWS_MAX: usize = 1024;

/// The f32 bytes one dequantized prefill slab may hold.
pub const KBLOCK_SLAB_BYTES: usize = 64 << 20;

/// Columns per prefill slab for a `[k_len, width]` ternary weight: as many
/// as fit [`KBLOCK_SLAB_BYTES`] of f32, in whole 256-column steps (never
/// fewer than 256, never more than the weight).
#[must_use]
pub fn kblock_slab(k_len: usize, width: usize) -> usize {
    let fit = KBLOCK_SLAB_BYTES / (k_len.max(1) * 4);
    (fit / 256 * 256).max(256).min(width)
}

#[backend_extension(
    Flex,
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
/// Dequantize columns of a weight in the K-axis ternary layout
/// ([`is_kblock`]) to f32 — what burn's own `dequantize` gets wrong for
/// these blocks on the GPU backends.
pub trait KblockDequantOps: Backend {
    /// `out[k, j] = q(k, start + j) · scale(k / KBLOCK, start + j)` in f32,
    /// `[K, count]`. `start` and `count` are multiples of the codes per word
    /// (16).
    fn kblock_dequant(w: QuantizedTensor<Self>, start: usize, count: usize) -> FloatTensor<Self>;
}

/// The widest host batch the packed GEMM accepts — the prefill chunk's
/// default. Wider means the caller is doing something the cost model has
/// not seen; the generic matmul takes it.
pub const FLEX_GEMM_MAX: usize = 1024;

#[backend_extension(
    Flex,
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
/// The packed-GEMV extension op. `x` is `[1, K]` f32, `w` is `[K, N]`
/// `QFloat` (Q4S/Q8S block-32 along N, or the [`is_kblock`] ternary layout;
/// f32 scales, PackedU32(0)); returns `[1, N]` f32.
pub trait Q4GemvOps: Backend {
    /// y = x · w, reading w's packed values and scales directly.
    fn q4s_gemv(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self>;
}

#[backend_extension(Flex)]
/// The packed-GEMM extension op (SPEC P5.1), host only.
///
/// `x` is `[m, K]` f32, `w` as in [`Q4GemvOps`]; returns `[m, N]` f32 with
/// the weight bytes streamed once for the whole batch. Only the Flex impl
/// exists — callers gate on `backend::is_flex` (accelerators keep their own
/// dispatch economics and the split-K GEMV).
pub trait Q4GemmOps: Backend {
    /// Y = X · w over the packed representation.
    fn q4s_gemm(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self>;
}

#[backend_extension(Flex)]
/// The grouped expert op, host only: one call over the index ranges of a
/// block-32 packed weight `w [K, N]` that a set of experts (views into the
/// layer) selects. `ranges` are `[start, end)` pairs, ascending and disjoint;
/// with `rows` false they pick columns (`x [m, K]` → `[m, Σ len]`), with
/// `rows` true they pick input rows and `x [m, Σ len]` holds those inputs
/// (→ `[m, N]`). Every output is one f32 sum over its selected terms — one
/// final rounding, never a sum of per-expert partials.
pub trait Q4RangeOps: Backend {
    fn q4s_ranges(x: FloatTensor<Self>, w: QuantizedTensor<Self>, ranges: Vec<usize>, rows: bool) -> FloatTensor<Self>;
}

/// `x · w` restricted to index `ranges` of `w` (see [`Q4RangeOps`]): columns
/// (`rows` false) or input rows (`rows` true; `x` then has one column per
/// selected row). Any weight, any device: block-32 packed weights on the host
/// read their packed bytes directly; others gather the ranges (a contiguous
/// narrow each) and run one matmul.
#[must_use]
pub fn project_ranges(x: Tensor<2>, w: &Tensor<2>, ranges: &[std::ops::Range<usize>], rows: bool) -> Tensor<2> {
    let [k_len, n] = w.dims();
    // The reference-arithmetic input treatment the whole projection applies
    // (columns see the whole input; a row subset is not one).
    let x = if rows { x } else { crate::nn::refarith::linear_input2(x, k_len, n) };
    let axis = usize::from(!rows);
    let full = if rows { k_len } else { n };
    // A float weight over all of it: the plain projection. A packed one
    // always takes the range kernel, so a unit's columns are the same terms
    // however many units share the call (the VNNI twin re-rounds).
    if ranges.len() == 1 && ranges[0] == (0..full) && !matches!(w.dtype(), DType::QFloat(_)) {
        return crate::nn::linear::project(x, w.clone());
    }
    if let DType::QFloat(scheme) = w.dtype()
        && scheme_supported(&scheme)
        && !is_kblock(&scheme)
        && crate::backend::is_flex(&x.device())
        && (rows || ranges.iter().all(|r| r.start % 32 == 0 && r.end % 32 == 0))
    {
        let flat: Vec<usize> = ranges.iter().flat_map(|r| [r.start, r.end]).collect();
        return Tensor::from_dispatch(<burn::backend::Dispatch as Q4RangeOps>::q4s_ranges(
            x.into_dispatch(),
            w.clone().into_dispatch(),
            flat,
            rows,
        ));
    }
    let wf = match w.dtype() {
        DType::QFloat(_) => w.clone().dequantize(),
        _ => w.clone(),
    };
    let parts: Vec<Tensor<2>> = ranges.iter().map(|r| wf.clone().narrow(axis, r.start, r.len())).collect();
    let wsel = if parts.len() == 1 { parts.into_iter().next().expect("one range") } else { Tensor::cat(parts, axis) };
    super::linear::product(x, wsel)
}

/// [`project_ranges`] against a `Param`: a native k-quant site
/// ([`super::kquant`]) runs its own kernels over the ranges
/// ([`super::kquant::Site::forward_ranges`]; its param value is only a
/// shape placeholder), any other weight [`project_ranges`].
#[must_use]
pub fn project_ranges_param(x: Tensor<2>, p: &burn::module::Param<Tensor<2>>, ranges: &[std::ops::Range<usize>], rows: bool) -> Tensor<2> {
    match super::kquant::site(&p.id) {
        Some(site) => site.forward_ranges(x, ranges, rows),
        None => project_ranges(x, &super::precision::converted(&p.id).unwrap_or_else(|| p.val()), ranges, rows),
    }
}

#[backend_extension(Flex)]
/// Register the host VNNI twin of packed weight `w` built from the float
/// values `f` it was quantized from; returns an empty `[0]` tensor.
pub trait Q4RegisterOps: Backend {
    fn q4s_register(w: QuantizedTensor<Self>, f: FloatTensor<Self>) -> FloatTensor<Self>;
}

/// At quantization time: build `w`'s VNNI twin from its float source `f`
/// (one rounding), so the kernel never re-packs from the quantized grid (a
/// second rounding; measured on qwen2.5-1.5B Q4: perplexity 16.4 → 17.4).
/// A no-op where the twin path does not apply.
pub fn register_twin(w: &Tensor<2>, f: &Tensor<2>) {
    let DType::QFloat(scheme) = w.dtype() else { return };
    if !scheme_supported(&scheme)
        || is_kblock(&scheme)
        || !matches!(scheme.value, QuantValue::Q4S)
        || !crate::flex::registry::enabled()
        || !crate::backend::is_flex(&w.device())
        || !w.dims()[0].is_multiple_of(32)
    {
        return;
    }
    let _ = <burn::backend::Dispatch as Q4RegisterOps>::q4s_register(w.clone().into_dispatch(), f.clone().into_dispatch());
}

#[backend_extension(Flex)]
/// Resolve the host VNNI twin of a packed weight (the representation
/// [`Q4GemvOps`] multiplies by) and publish it under `token`
/// ([`crate::flex::registry::take`]); returns an empty `[0]` tensor.
pub trait Q4TwinOps: Backend {
    fn q4s_twin(w: QuantizedTensor<Self>, token: usize) -> FloatTensor<Self>;
}

/// The host VNNI twin `project` would use for `w` (a block-32 packed weight
/// on the host, twin path on), so a caller can run several projections in
/// one call ([`crate::flex::kernels::gemv_q4n_auto_multi`]) with the same
/// numerics. `None` when `project` would not use a twin.
#[must_use]
pub fn host_twin(w: &Tensor<2>) -> Option<std::sync::Arc<crate::flex::kernels::PackedQ4>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    let DType::QFloat(scheme) = w.dtype() else { return None };
    if !scheme_supported(&scheme)
        || is_kblock(&scheme)
        || !matches!(scheme.value, QuantValue::Q4S)
        || !packed_gemv_enabled()
        || !crate::flex::registry::enabled()
        || !crate::backend::is_flex(&w.device())
        || !w.dims()[0].is_multiple_of(32)
    {
        return None;
    }
    let token = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = <burn::backend::Dispatch as Q4TwinOps>::q4s_twin(w.clone().into_dispatch(), token);
    crate::flex::registry::take(token as u64)
}

#[backend_extension(Flex)]
/// The bounded-exact host `lm_head` (SPEC P4.3/P4.4).
///
/// `[1, vocab]` logits whose top-`flex::head::head_k()` coordinates are the
/// exact dense values and every other coordinate is `flex::head::SENTINEL`.
/// Tile bounds (Cauchy–Schwarz + the activation-error aggregate) prove the
/// skipped rows out of the top-k, so argmax and top-k sampling see exactly
/// what the dense head would give them, at a fraction of the streamed bytes.
pub trait Q4HeadOps: Backend {
    /// Sentinel-dense bounded head evaluation.
    fn q4s_head_topk(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self>;
}

/// Route the `lm_head` through the bounded-exact top-k path when everything
/// lines up.
///
/// That is: the path is enabled (serve opts in; the parity harness's
/// full-softmax logprob legs must keep the dense head), the tensor lives
/// on flex, it is a decode-shape call, and the weight is packed Q4.
/// `None` means: use the dense head.
#[must_use]
pub fn try_q4s_head(x: &Tensor<2>, w: &Tensor<2>) -> Option<Tensor<2>> {
    if !crate::flex::head::enabled() || !packed_gemv_enabled() {
        return None;
    }
    if x.dims()[0] != 1 || !crate::backend::is_flex(&x.device()) {
        return None;
    }
    let DType::QFloat(scheme) = w.dtype() else {
        return None;
    };
    if !scheme_supported(&scheme)
        || !matches!(scheme.value, burn::tensor::quantization::QuantValue::Q4S)
    {
        return None;
    }
    let y = <burn::backend::Dispatch as Q4HeadOps>::q4s_head_topk(
        x.clone().into_dispatch(),
        w.clone().into_dispatch(),
    );
    Some(Tensor::from_dispatch(y))
}

// ---------------------------------------------------------------------------
// CubeCL backends (wgpu / vulkan / cuda), non-fusion primitive level.
// ---------------------------------------------------------------------------

mod cube_impl {
    use super::Q4GemvOps;
    use crate::nn::launch::{self as nn_launch, Like};
    use burn::backend::tensor::{FloatTensor, QuantizedTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{
        CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device,
        tensor::CubeTensor,
    };
    use cubecl::prelude::*;

    /// Bits per packed value: `per_word` is 8 (Q4S) or 4 (Q8S), so this is
    /// 4 or 8 — the shift/mask width the kernel decodes with.
    fn value_bits(per_word: usize) -> u32 {
        u32::try_from(32 / per_word).expect("per_word divides 32")
    }

    /// Every field's sign bit set: `0xAAAA_AAAA` at 2 bits, `0x8888_8888`
    /// at 4, `0x8080_8080` at 8.
    fn sign_pattern(per_word: usize) -> u32 {
        let bits = value_bits(per_word);
        let n = u32::try_from(per_word).expect("at most 32 values per word");
        (0..n).fold(0, |p, j| p | (1u32 << (j * bits + bits - 1)))
    }

    /// The offset [`sign_pattern`] adds to every value, as f32.
    fn f32_offset(per_word: usize) -> f32 {
        f32::from(1u16 << (value_bits(per_word) - 1))
    }

    /// Split-K packed GEMV.
    ///
    /// A workgroup is 32 word-columns wide (`UNIT_POS_X`; coalesced — at any
    /// k the 32 lanes read 32 consecutive u32 words) by `split` k-slices
    /// deep (`UNIT_POS_Y`). Each thread accumulates its word's `per_word`
    /// outputs over `k_len/split` steps in registers; partials meet in shared
    /// memory (32 * split * `per_word` f32 — 16 KiB at split 16, Q4) and the
    /// slice-0 threads reduce and store.
    ///
    /// Why: the split-1 shape gave gate/up 2176 threads on a card with 8448
    /// cores, each walking 5120 dependent FMAs — measured 0.6-0.7x against
    /// burn's dequantize path. `split` multiplies resident threads and
    /// divides the dependent chain by the same factor; what it buys costs
    /// one barrier plus a strided sum, orders of magnitude below the chain
    /// it removes.
    ///
    /// The barrier sits OUTSIDE the validity guard: in a partial workgroup
    /// (`n_words` not a multiple of 32 — test shapes, never the 27B's) every
    /// thread must still reach `sync_cube`, so invalid lanes contribute zero
    /// partials and skip only the final store.
    #[cube(launch)]
    fn packed_gemv_kernel(
        w_packed: &Tensor<u32>,
        scales: &Tensor<f32>,
        x: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] per_word: usize,
        #[comptime] split: usize,
    ) {
        let lane = usize::cast_from(UNIT_POS_X);
        let slice = usize::cast_from(UNIT_POS_Y);
        let wc = usize::cast_from(CUBE_POS_X) * 32 + lane;
        let n_words = w_packed.shape(1);
        let valid = wc < n_words;

        let k_len = x.shape(1);
        let bits = comptime!(value_bits(per_word));
        let mask = comptime!((1u32 << value_bits(per_word)) - 1);
        let sign = comptime!(1u32 << (value_bits(per_word) - 1));
        let span = comptime!(1i32 << value_bits(per_word));

        let mut acc = Array::<f32>::new(per_word);
        #[unroll]
        for j in 0..per_word {
            acc[j] = 0.0f32;
        }
        if valid {
            let stride_w = w_packed.stride(0);
            let stride_s = scales.stride(0);
            // 32 values per scale block, `per_word` per u32 word, and words
            // never straddle a block — every value this thread decodes at a
            // given k shares one scale.
            let sc_col = wc / comptime!(32 / per_word);
            // K is split twice: across the grid (`CUBE_POS_Y`, one `out`
            // row per grid slice, summed by `sum_rows_kernel`) and inside
            // the workgroup (`split`, summed through shared memory).
            let grid = usize::cast_from(CUBE_COUNT_Y);
            let k_grid = k_len / grid;
            let k_per = k_grid / split;
            let k0 = usize::cast_from(CUBE_POS_Y) * k_grid + slice * k_per;
            for kk in 0..k_per {
                let k = k0 + kk;
                let word = w_packed[k * stride_w + wc];
                let xs = x[k] * scales[k * stride_s + sc_col];
                #[unroll]
                for j in 0..per_word {
                    let raw = (word >> (u32::cast_from(j) * bits)) & mask;
                    let mut q = i32::cast_from(raw);
                    if raw >= sign {
                        q -= span;
                    }
                    // Two roundings on purpose: the same multiply-then-add
                    // the dequantize-then-matmul reference performs.
                    let prod = f32::cast_from(q) * xs;
                    acc[j] += prod;
                }
            }
        }
        let row = usize::cast_from(CUBE_POS_Y) * n_words * per_word;
        if comptime!(split == 1) {
            if valid {
                let base = row + wc * per_word;
                #[unroll]
                for j in 0..per_word {
                    out[base + j] = acc[j];
                }
            }
        } else {
            let mut partials = Shared::<[f32]>::new_slice(comptime!(32 * split * per_word));
            let slot = (lane * split + slice) * per_word;
            #[unroll]
            for j in 0..per_word {
                partials[slot + j] = acc[j];
            }
            sync_cube();
            if valid && slice == 0 {
                let base = row + wc * per_word;
                #[unroll]
                for j in 0..per_word {
                    let mut total = 0.0f32;
                    for ss in 0..split {
                        total += partials[(lane * split + ss) * per_word + j];
                    }
                    out[base + j] = total;
                }
            }
        }
    }

    /// Writes a tile's accumulators to `out` rows at `out_row0` (`live` rows
    /// of `rows`, this thread's columns from `col`), folding the in-workgroup
    /// k-slices through shared partials one row at a time.
    #[cube]
    fn kblock_store(
        acc: Array<f32>,
        out: &mut Tensor<f32>,
        out_row0: usize,
        col: usize,
        live: usize,
        #[comptime] per_word: usize,
        #[comptime] split: usize,
        #[comptime] rows: usize,
    ) -> usize {
        let width = out.shape(1);
        let lane = usize::cast_from(UNIT_POS_X);
        let slice = usize::cast_from(UNIT_POS_Y);
        if comptime!(split == 1) {
            #[unroll]
            for r in 0..rows {
                if r < live {
                    #[unroll]
                    for j in 0..per_word {
                        out[out_row0 + r * width + col + j] = acc[r * per_word + j];
                    }
                }
            }
        } else {
            let mut partials = Shared::<[f32]>::new_slice(comptime!(32 * split * per_word));
            let slot = (lane * split + slice) * per_word;
            #[unroll]
            for r in 0..rows {
                #[unroll]
                for j in 0..per_word {
                    partials[slot + j] = acc[r * per_word + j];
                }
                sync_cube();
                if slice == 0 && r < live {
                    #[unroll]
                    for j in 0..per_word {
                        let mut total = 0.0f32;
                        for ss in 0..split {
                            total += partials[(lane * split + ss) * per_word + j];
                        }
                        out[out_row0 + r * width + col + j] = total;
                    }
                }
                sync_cube();
            }
        }
        live
    }

    /// Split-K packed GEMV over the K-axis ternary layout
    /// ([`super::is_kblock`]): the same workgroup shape as
    /// [`packed_gemv_kernel`] (32 coalesced word-columns by `split`
    /// k-slices), but each word holds `per_word` codes of consecutive
    /// OUTPUT columns at one k, and the scale changes with k, not with the
    /// column. So the thread sums `code · x[k]` per column inside a
    /// `kblock` group and folds the group's scale in once when the group
    /// (or its slice) ends — one multiply per column per 128 inputs
    /// instead of per input.
    ///
    /// Any `split` dividing `k_len` is valid: a slice that ends mid-group
    /// flushes its partial group with that group's scale, and the slice
    /// that starts there flushes the rest — the group's sum is split, never
    /// its scale.
    ///
    /// K is ALSO split across the grid (`CUBE_POS_Y`, one `out` row per
    /// grid slice, summed by [`sum_rows_kernel`]). The reason is occupancy:
    /// at 16 codes per word a workgroup covers 512 output columns, so the
    /// 27B's widest projection is 34 workgroups on a 66-SM card — the first
    /// version left half the card idle and ran at ~125 GB/s, slower than Q4
    /// over twice the bytes.
    #[cube(launch)]
    fn kblock_gemv_kernel(
        w_packed: &Tensor<u32>,
        scales: &Tensor<f32>,
        x: &Tensor<f32>,
        out: &mut Tensor<f32>,
        #[comptime] per_word: usize,
        #[comptime] kblock: usize,
        #[comptime] split: usize,
        #[comptime] rows: usize,
    ) {
        let lane = usize::cast_from(UNIT_POS_X);
        let slice = usize::cast_from(UNIT_POS_Y);
        let wc = usize::cast_from(CUBE_POS_X) * 32 + lane;
        let n_words = w_packed.shape(1);
        let valid = wc < n_words;

        let m = x.shape(0);
        let width = scales.shape(1);
        let k_chunk = x.shape(1) / usize::cast_from(CUBE_COUNT_Y);
        let k_base = usize::cast_from(CUBE_POS_Y) * k_chunk;
        let tile = usize::cast_from(CUBE_POS_Z) * rows;
        let part_base = usize::cast_from(CUBE_POS_Y) * m * width;
        let bits = comptime!(value_bits(per_word));
        let mask = comptime!((1u32 << value_bits(per_word)) - 1);
        // Two's complement as offset binary: flipping each field's sign bit
        // maps q to q + 2^(bits-1), so ONE xor per word replaces a
        // compare-and-subtract per value, and the offset — the same for
        // every column at a given k — is taken out once per group as
        // `offset · Σx` at the flush. The decode is what bounded this
        // kernel (~190 GB/s on a ~670 GB/s card), not the bytes.
        let flip = comptime!(sign_pattern(per_word));
        let offset = comptime!(f32_offset(per_word));

        // `rows` rows of x share every decoded word: the weight is read
        // once per row tile, not once per row. Rows past `m` repeat the
        // last row and are not stored.
        let mut xbase = Array::<usize>::new(rows);
        let mut xsum = Array::<f32>::new(rows);
        let mut xs = Array::<f32>::new(rows);
        #[unroll]
        for r in 0..rows {
            let mut row = tile + r;
            if row >= m {
                row = m - 1;
            }
            xbase[r] = row * x.stride(0);
            xsum[r] = 0.0f32;
        }
        let mut acc = Array::<f32>::new(rows * per_word);
        let mut group = Array::<f32>::new(rows * per_word);
        #[unroll]
        for j in 0..rows * per_word {
            acc[j] = 0.0f32;
            group[j] = 0.0f32;
        }
        if valid {
            let stride_w = w_packed.stride(0);
            let stride_s = scales.stride(0);
            let col0 = wc * per_word;
            let k_per = k_chunk / split;
            let k0 = k_base + slice * k_per;
            for kk in 0..k_per {
                let k = k0 + kk;
                let word = w_packed[k * stride_w + wc] ^ flip;
                #[unroll]
                for r in 0..rows {
                    let xk = x[xbase[r] + k];
                    xs[r] = xk;
                    xsum[r] += xk;
                }
                #[unroll]
                for j in 0..per_word {
                    let field = (word >> (u32::cast_from(j) * bits)) & mask;
                    let code = f32::cast_from(field);
                    #[unroll]
                    for r in 0..rows {
                        let prod = code * xs[r];
                        group[r * per_word + j] += prod;
                    }
                }
                if k % kblock == kblock - 1 || kk + 1 == k_per {
                    let srow = (k / kblock) * stride_s + col0;
                    #[unroll]
                    for j in 0..per_word {
                        let scale = scales[srow + j];
                        #[unroll]
                        for r in 0..rows {
                            let shift = offset * xsum[r];
                            let term = (group[r * per_word + j] - shift) * scale;
                            acc[r * per_word + j] += term;
                            group[r * per_word + j] = 0.0f32;
                        }
                    }
                    #[unroll]
                    for r in 0..rows {
                        xsum[r] = 0.0f32;
                    }
                }
            }
        }
        let mut live = m - tile;
        if live > rows {
            live = rows;
        }
        if !valid {
            live = 0;
        }
        let _stored = kblock_store(
            acc,
            out,
            part_base + tile * width,
            wc * per_word,
            live,
            per_word,
            split,
            rows,
        );
    }

    /// `out[0, c] = Σ_y parts[y, c]` — folds [`kblock_gemv_kernel`]'s grid
    /// slices, one thread per column.
    #[cube(launch)]
    fn sum_rows_kernel(parts: &Tensor<f32>, out: &mut Tensor<f32>) {
        let c = ABSOLUTE_POS;
        let n = out.shape(0) * out.shape(1);
        if c < n {
            let mut total = 0.0f32;
            for y in 0..parts.shape(0) {
                total += parts[y * n + c];
            }
            out[c] = total;
        }
    }

    /// A [`kblock_gemv_kernel`] launch shape, packed into the autotune's
    /// one `usize`: the in-workgroup split in the low byte, the grid split
    /// above it.
    const fn kblock_config(split: usize, grid: usize) -> usize {
        split | (grid << 8)
    }

    /// The (split, grid) pairs worth timing for a K-axis weight: every
    /// combination that divides `k_len` and keeps the shared partials
    /// within 32 KiB.
    fn kblock_candidates(k_len: usize, per_word: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for split in [4usize, 8, 16] {
            for grid in [1usize, 2, 4, 8] {
                if k_len.is_multiple_of(split * grid) && 32 * split * per_word * 4 <= 32 << 10 {
                    out.push(kblock_config(split, grid));
                }
            }
        }
        out
    }

    /// Candidate split factors, ordered by a CAPACITY prior.
    ///
    /// The prior is residency, not occupancy: a weight that fits the card's
    /// L2 is not starved for memory parallelism, so splitting it only adds
    /// partial-sum traffic and shared-memory pressure. A weight that misses
    /// L2 streams from DRAM, where extra outstanding transactions do buy
    /// bandwidth. `l2_bytes` is the usable fraction (~0.75) of the device's
    /// L2; when it is unknown the prior degrades to "try everything", which
    /// is exactly what the measurement then resolves.
    ///
    /// This ORDERS the search. It never decides. The previous revision
    /// decided — it shipped `split = 16` derived from a Little's-law
    /// occupancy argument, and the card answered that `gate/up` is flat
    /// across every split while `down` gains 2.3x. Two independent peer
    /// reviews made the same derivation. A rule three parties derive and
    /// the hardware refuses is not a rule.
    fn split_candidates(weight_bytes: u64, l2_bytes: Option<u64>) -> Vec<usize> {
        let resident = l2_bytes.is_some_and(|l2| weight_bytes <= l2);
        if resident {
            // L2-resident: 1 first, and only modest splits are worth a try.
            vec![1, 2, 4, 8]
        } else {
            vec![1, 4, 8, 16, 32]
        }
    }

    /// Which packed layout a split was tuned for — the two kernels share
    /// shapes (a Q8S and a ternary weight can both be `[5120, 17408]`) but
    /// not timings.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    enum Layout {
        /// Block-32 scales along N ([`packed_gemv_kernel`]).
        NBlocks,
        /// `[KBLOCK, 1]` scales along K ([`kblock_gemv_kernel`]).
        KBlocks,
    }

    /// The packed-GEMV problem the split is chosen for: output width `n`,
    /// `n_words` packed weight words, contraction length `k_len`, and the
    /// `per_word` element count implied by the quantization scheme.
    #[derive(Clone, Copy)]
    struct GemvShape {
        n: usize,
        n_words: usize,
        k_len: usize,
        per_word: usize,
    }

    /// The measured best split for one (device, shape, packing), raced once
    /// per machine ([`crate::nn::launch`]).
    ///
    /// Autotune rather than arithmetic, because the arithmetic was wrong and
    /// because the published numbers for these exact shapes disagree across
    /// GPU generations. Each entry costs a handful of warm launches, once,
    /// and is keyed so a different card or a different projection shape gets
    /// its own answer.
    fn gemv_split_for<R: CubeRuntime>(
        client: &ComputeClient<R>,
        device: &R::Device,
        w_scales: &CubeTensor<R>,
        shape: GemvShape,
        layout: Layout,
        candidates: Option<Vec<usize>>,
        launch: &dyn Fn(usize) -> CubeTensor<R>,
        later: impl FnOnce() -> (u64, MakeRun),
    ) -> usize {
        let GemvShape {
            n,
            n_words,
            k_len,
            per_word,
        } = shape;
        let props = client.properties();
        // Usable L2 for a streaming weight; 3/4 is the common working
        // fraction once the activation and output tiles are accounted for.
        let l2 = (props.hardware.max_shared_memory_size as u64)
            .checked_mul(0)
            .and(None::<u64>)
            .or_else(|| {
                std::env::var("MUMMU_L2_MIB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .map(|m| m << 20)
            })
            .map(|b| b / 4 * 3);
        let weight_bytes =
            (n_words as u64 * k_len as u64 * 4) + (w_scales.meta.num_elements() as u64 * 4);
        let candidates = candidates.unwrap_or_else(|| {
            // Every in-workgroup split the capacity prior offers, times a
            // grid split: a narrow output (the 1.5B's `[8960 x 1536]` down
            // projection is 12 workgroups at Q8) leaves most of the card
            // idle unless K is also spread across workgroups.
            let mut out = Vec::new();
            for c in split_candidates(weight_bytes, l2) {
                for grid in [1usize, 2, 4, 8] {
                    // The shared partials are 32 * split * per_word f32:
                    // cap them at 32 KiB.
                    if k_len.is_multiple_of(c * grid) && 32 * c * per_word * 4 <= 32 << 10 {
                        out.push(kblock_config(c, grid));
                    }
                }
            }
            out
        });
        let shape = nn_launch::Shape {
            kernel: "packed-gemv-v1",
            device: format!("{device:?}"),
            dims: [n, k_len, per_word, layout as usize, 0, 0, 0, 0],
        };
        let config = |c: usize| [u32::try_from(c).expect("split and grid fit u32"), 0, 0];
        // A split of 16 over 8 workgroups where the shape allows it, the
        // widest it allows otherwise.
        let wide = kblock_config(16, 8);
        let default = if candidates.contains(&wide) { wide } else { candidates.last().copied().unwrap_or(1) };
        let race = move |client: &ComputeClient<R>, t: &nn_launch::Timer<'_>, run: &dyn Fn(usize)| {
            // `sync` blocks until the device drains, which is what makes
            // these numbers comparable: a launch alone returns immediately.
            let best = t.fastest(candidates.iter().map(|&c| config(c)), 3, &|c| run(c[0] as usize), &|| {
                let _ = cubecl::future::block_on(client.sync());
            })?;
            eprintln!("[mummu] gemv split for [{k_len} x {n}] (per_word {per_word}, {layout:?}): {:#x} at {:.3} ms", best.0[0], best.1);
            Some(best)
        };
        let (c, _) = nn_launch::pick(&shape, || config(default), &|t| race(client, t, &|c| drop(launch(c))), || {
            let (bytes, make) = later();
            let (client, race) = (client.clone(), race.clone());
            nn_launch::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
        });
        c[0] as usize
    }

    /// Allocates a launch's buffers and returns the launch over them.
    type MakeRun = Box<dyn Fn() -> Box<dyn Fn(usize)> + Send>;

    /// A packed weight as the GEMV launches read it.
    struct PackedView<'a, R: CubeRuntime> {
        values: &'a CubeTensor<R>,
        scales: &'a CubeTensor<R>,
        /// Logical output width.
        width: usize,
        per_word: usize,
        /// Workgroups along the packed words (32 words each).
        cubes: u32,
    }

    /// One block-32 launch at split `split` ([`packed_gemv_kernel`]).
    fn launch_nblocks<R: CubeRuntime>(
        client: &ComputeClient<R>,
        x: &CubeTensor<R>,
        view: &PackedView<'_, R>,
        config: usize,
    ) -> CubeTensor<R> {
        let (split, grid) = (config & 0xff, (config >> 8).max(1));
        let out = empty_device::<R, f32>(
            client.clone(),
            x.device.clone(),
            Shape::new([1, view.width]),
        );
        let parts = if grid == 1 {
            out.clone()
        } else {
            empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([grid, 1, view.width]))
        };
        packed_gemv_kernel::launch::<R>(
            client,
            CubeCount::Static(view.cubes, u32::try_from(grid).expect("grid is small"), 1),
            CubeDim::new_2d(32, u32::try_from(split).expect("split is at most 32")),
            view.values.clone().into_tensor_arg(),
            view.scales.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            parts.clone().into_tensor_arg(),
            view.per_word,
            split,
        );
        if grid > 1 {
            sum_rows_kernel::launch::<R>(
                client,
                CubeCount::Static(u32::try_from(view.width.div_ceil(256)).expect("width fits u32"), 1, 1),
                CubeDim::new_1d(256),
                parts.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }

    /// One K-axis ternary launch at `config` ([`kblock_config`]): the
    /// split-K kernel over the grid's slices, then their sum when the grid
    /// split them.
    fn launch_kblocks<R: CubeRuntime>(
        client: &ComputeClient<R>,
        x: &CubeTensor<R>,
        view: &PackedView<'_, R>,
        config: usize,
    ) -> CubeTensor<R> {
        let (split, grid) = (config & 0xff, (config >> 8).max(1));
        let m = x.meta.shape()[0];
        let rows = kblock_rows(m);
        let out = empty_device::<R, f32>(
            client.clone(),
            x.device.clone(),
            Shape::new([m, view.width]),
        );
        let parts = if grid == 1 {
            out.clone()
        } else {
            empty_device::<R, f32>(
                client.clone(),
                x.device.clone(),
                Shape::new([grid, m, view.width]),
            )
        };
        kblock_gemv_kernel::launch::<R>(
            client,
            CubeCount::Static(
                view.cubes,
                u32::try_from(grid).expect("grid is small"),
                u32::try_from(m.div_ceil(rows)).expect("row tiles fit u32"),
            ),
            CubeDim::new_2d(32, u32::try_from(split).expect("split is at most 16")),
            view.values.clone().into_tensor_arg(),
            view.scales.clone().into_tensor_arg(),
            x.clone().into_tensor_arg(),
            parts.clone().into_tensor_arg(),
            view.per_word,
            super::KBLOCK,
            split,
            rows,
        );
        if grid > 1 {
            sum_rows_kernel::launch::<R>(
                client,
                CubeCount::Static(
                    u32::try_from((m * view.width).div_ceil(256)).expect("width fits u32"),
                    1,
                    1,
                ),
                CubeDim::new_1d(256),
                parts.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }

    /// Rows of x one workgroup carries through the K-axis kernel: 1 for the
    /// decode GEMV, `MUMMU_KROWS` (default 4) for a batch.
    fn kblock_rows(m: usize) -> usize {
        static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        if m == 1 {
            return 1;
        }
        *ROWS.get_or_init(|| {
            std::env::var("MUMMU_KROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| matches!(v, 1 | 2 | 4 | 8))
                .unwrap_or(4)
        })
    }

    pub(super) fn q4s_gemv_cube<R: CubeRuntime>(
        x: CubeTensor<R>,
        w: &CubeTensor<R>,
    ) -> CubeTensor<R> {
        // Values per u32 word, straight off the scheme: 16 codes for Q2S,
        // 8 nibbles for Q4S, 4 bytes for Q8S. Derived, not assumed — the
        // values view's own shape below must agree with it.
        let (per_word, layout) = match w.dtype {
            burn::tensor::DType::QFloat(scheme) => (
                32 / scheme.value.size_bits(),
                if super::is_kblock(&scheme) {
                    Layout::KBlocks
                } else {
                    Layout::NBlocks
                },
            ),
            other => unreachable!("packed gemv on a non-quantized weight: {other:?}"),
        };
        let x = into_contiguous(x);
        let (w_vals, w_scales) = w
            .quantized_handles()
            .expect("q4s_gemv: weight must be a quantized CubeTensor");
        let width = w.meta.shape()[1];
        let n_words = w_vals.meta.shape()[1];
        let client = x.client.clone();
        let k_len = x.meta.shape()[1];
        debug_assert_eq!(
            n_words * per_word,
            width,
            "packed values view must cover exactly the logical width"
        );
        let cubes = u32::try_from(n_words)
            .expect("packed width fits u32")
            .div_ceil(32);
        let launch = |config: usize| {
            let view = PackedView {
                values: &w_vals,
                scales: &w_scales,
                width,
                per_word,
                cubes,
            };
            match layout {
                Layout::NBlocks => launch_nblocks(&client, &x, &view, config),
                Layout::KBlocks => launch_kblocks(&client, &x, &view, config),
            }
        };
        // A batch of rows has the parallelism the single-row GEMV had to
        // split K for: one fixed shape, no tuning pass.
        if layout == Layout::KBlocks && x.meta.shape()[0] > 1 {
            let split = std::env::var("MUMMU_KSPLIT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| matches!(v, 1 | 2 | 4 | 8))
                .unwrap_or(4);
            return launch(kblock_config(
                if k_len.is_multiple_of(split) {
                    split
                } else {
                    1
                },
                1,
            ));
        }
        // Launch shape (split-K in the workgroup, grid split): autotuned per shape.
        // Forced to 1 when it does not divide k, so odd shapes keep the
        // exact split-1 path.
        let mut split = gemv_split_for(
            &client,
            &x.device,
            &w_scales,
            GemvShape {
                n: width,
                n_words,
                k_len,
                per_word,
            },
            layout,
            (layout == Layout::KBlocks).then(|| kblock_candidates(k_len, per_word)),
            &launch,
            || {
                let like = [&x, &w_vals, &w_scales].map(Like::new);
                let bytes = like.iter().map(Like::bytes).sum();
                let make: MakeRun = Box::new(move || {
                    let [x, values, scales] = like.each_ref().map(Like::make);
                    Box::new(move |config| {
                        let view = PackedView { values: &values, scales: &scales, width, per_word, cubes };
                        drop(match layout {
                            Layout::NBlocks => launch_nblocks(&x.client, &x, &view, config),
                            Layout::KBlocks => launch_kblocks(&x.client, &x, &view, config),
                        });
                    })
                });
                (bytes, make)
            },
        );
        let shared_ok = |s: usize| 32 * s * per_word * 4 <= 32 << 10;
        match layout {
            Layout::NBlocks => {
                let (s, g) = (split & 0xff, (split >> 8).max(1));
                if s == 0 || !k_len.is_multiple_of(s * g) || !shared_ok(s) {
                    split = kblock_config(1, 1);
                }
            }
            Layout::KBlocks => {
                let (s, g) = (split & 0xff, (split >> 8).max(1));
                if s == 0 || !k_len.is_multiple_of(s * g) || !shared_ok(s) {
                    split = kblock_config(1, 1);
                }
            }
        }
        launch(split)
    }

    /// One thread per packed word: its `per_word` consecutive columns at
    /// one k, scaled by that k's group.
    #[cube(launch)]
    fn kblock_dequant_kernel(
        w_packed: &Tensor<u32>,
        scales: &Tensor<f32>,
        out: &mut Tensor<f32>,
        word0: u32,
        #[comptime] per_word: usize,
        #[comptime] kblock: usize,
    ) {
        let out_words = out.shape(1) / per_word;
        let pos = ABSOLUTE_POS;
        if pos < w_packed.shape(0) * out_words {
            let k = pos / out_words;
            let local = pos % out_words;
            let wc = usize::cast_from(word0) + local;
            let bits = comptime!(value_bits(per_word));
            let mask = comptime!((1u32 << value_bits(per_word)) - 1);
            let flip = comptime!(sign_pattern(per_word));
            let offset = comptime!(f32_offset(per_word));
            let word = w_packed[k * w_packed.stride(0) + wc] ^ flip;
            let srow = (k / kblock) * scales.stride(0) + wc * per_word;
            let orow = k * out.shape(1) + local * per_word;
            #[unroll]
            for j in 0..per_word {
                let field = (word >> (u32::cast_from(j) * bits)) & mask;
                out[orow + j] = (f32::cast_from(field) - offset) * scales[srow + j];
            }
        }
    }

    impl<R: CubeRuntime> super::KblockDequantOps for CubeBackend<R> {
        fn kblock_dequant(
            w: QuantizedTensor<Self>,
            start: usize,
            count: usize,
        ) -> FloatTensor<Self> {
            let per_word = match w.dtype {
                burn::tensor::DType::QFloat(scheme) => 32 / scheme.value.size_bits(),
                other => unreachable!("kblock dequant on a non-quantized weight: {other:?}"),
            };
            let (w_vals, w_scales) = w
                .quantized_handles()
                .expect("kblock_dequant: weight must be a quantized CubeTensor");
            let k = w.meta.shape()[0];
            debug_assert!(
                start.is_multiple_of(per_word) && count.is_multiple_of(per_word),
                "slab must cover whole words"
            );
            debug_assert!(start + count <= w.meta.shape()[1], "slab inside the weight");
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device, Shape::new([k, count]));
            let words = k * (count / per_word);
            kblock_dequant_kernel::launch::<R>(
                &client,
                CubeCount::Static(
                    u32::try_from(words.div_ceil(256)).expect("word count fits u32"),
                    1,
                    1,
                ),
                CubeDim::new_1d(256),
                w_vals.into_tensor_arg(),
                w_scales.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32::try_from(start / per_word).expect("word index fits u32"),
                per_word,
                super::KBLOCK,
            );
            out
        }
    }

    impl<R: CubeRuntime> Q4GemvOps for CubeBackend<R> {
        fn q4s_gemv(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self> {
            q4s_gemv_cube::<R>(x, &w)
        }
    }
}

// ---------------------------------------------------------------------------
// Flex (host): threaded i8 GEMV over the backend's unpacked storage.
// ---------------------------------------------------------------------------

mod flex_impl {
    use super::{Q4GemmOps, Q4GemvOps, Q4RangeOps, Q4RegisterOps, Q4TwinOps};
    use burn::backend::tensor::{FloatTensor, QuantizedTensor};
    use burn::backend::{Flex, TensorMetadata};
    use burn::tensor::TensorData;
    use burn::tensor::quantization::QuantValue;
    use burn_flex::FlexTensor;

    /// The i8-slab GEMV over one activation row — the pre-VNNI baseline,
    /// kept as the fallback for non-Q4S weights and as the GEMM's per-row
    /// fallback. Rayon par-chunks: persistent pool threads (a scope-spawn
    /// per call measured its cost — mlp stayed at f32-slab speed), each
    /// owning a disjoint 32-aligned output range and walking every k. The
    /// k-inner loop is written so LLVM vectorizes the i8-widen + FMA.
    fn i8_gemv(xs: &[f32], wq: &[i8], scales: &[f32], k_len: usize, n: usize, out: &mut [f32]) {
        use rayon::prelude::*;
        // Columns per register tile: two blocks, one 64-byte line of i8.
        const TILE: usize = 64;
        let blocks = n / 32;
        let chunk_blocks = blocks.div_ceil(rayon::current_num_threads().max(1)).max(4).next_multiple_of(2);
        out.par_chunks_mut(chunk_blocks * 32)
            .enumerate()
            .for_each(|(t, chunk)| {
                let c0 = t * chunk_blocks * 32;
                // Each tile accumulates in registers over every k (the
                // weight column tile streams once, the output is written
                // once). Per element the arithmetic is unchanged — the
                // product `x[k]·scale` times the value, added in k order —
                // so the result is bit-identical to the plain loop and to
                // the dequantize-then-matmul reference's per-k rounding.
                for (ti, tile) in chunk.chunks_mut(TILE).enumerate() {
                    let w = tile.len();
                    let col = c0 + ti * TILE;
                    let mut acc = [0f32; TILE];
                    for k in 0..k_len {
                        let xk = xs[k];
                        let row = &wq[k * n + col..k * n + col + w];
                        let srow = &scales[k * blocks + col / 32..];
                        for (b, (src, dst)) in row.chunks_exact(32).zip(acc.chunks_exact_mut(32)).enumerate() {
                            let xs_s = xk * srow[b];
                            for j in 0..32 {
                                dst[j] += xs_s * f32::from(src[j]);
                            }
                        }
                    }
                    tile.copy_from_slice(&acc[..w]);
                }
            });
    }

    /// [`i8_gemv`] for `m` rows at once: each thread owns a column range,
    /// and per (row tile × column tile) the accumulators stay in registers
    /// while k runs, so the weight streams once per row tile instead of once
    /// per row (block-32 Q8 prefill: 250-430 ms per row-by-row projection at
    /// m = 97 on [1536, 8960], `examples/q8-cpu-probe.rs`). Per element the
    /// arithmetic and its k order are [`i8_gemv`]'s: bit-identical rows.
    fn i8_gemm(xs: &[f32], m: usize, wq: &[i8], scales: &[f32], k_len: usize, n: usize, out: &mut [f32]) {
        use rayon::prelude::*;
        const TILE: usize = 64;
        const ROWS: usize = 4;
        let blocks = n / 32;
        let tiles = n.div_ceil(TILE);
        // One task per column tile; each writes its own columns of `out`.
        let out_ptr = out.as_mut_ptr() as usize;
        (0..tiles).into_par_iter().for_each(|t| {
            let col = t * TILE;
            let w = TILE.min(n - col);
            for r0 in (0..m).step_by(ROWS) {
                let rows = ROWS.min(m - r0);
                let mut acc = [[0f32; TILE]; ROWS];
                let mut xr = [0f32; ROWS];
                for k in 0..k_len {
                    let base = k * n + col;
                    let sb = k * blocks + col / 32;
                    for (r, v) in xr.iter_mut().enumerate().take(rows) {
                        *v = xs[(r0 + r) * k_len + k];
                    }
                    if w == TILE {
                        // Full tile: fixed sizes, so the loops vectorize.
                        let src: &[i8; TILE] = wq[base..base + TILE].try_into().expect("tile");
                        let mut wf = [0f32; TILE];
                        for j in 0..TILE {
                            wf[j] = f32::from(src[j]);
                        }
                        let (s0, s1) = (scales[sb], scales[sb + 1]);
                        for r in 0..ROWS {
                            let (a0, a1) = (xr[r] * s0, xr[r] * s1);
                            let (lo, hi) = acc[r].split_at_mut(32);
                            for j in 0..32 {
                                lo[j] += a0 * wf[j];
                                hi[j] += a1 * wf[32 + j];
                            }
                        }
                    } else {
                        for b in 0..w / 32 {
                            let s0 = scales[sb + b];
                            for r in 0..rows {
                                let a0 = xr[r] * s0;
                                for j in 0..32 {
                                    acc[r][b * 32 + j] += a0 * f32::from(wq[base + b * 32 + j]);
                                }
                            }
                        }
                    }
                }
                for r in 0..rows {
                    // SAFETY: tasks write disjoint column ranges of `out`,
                    // which outlives the parallel loop.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((out_ptr as *mut f32).add((r0 + r) * n + col), w)
                    };
                    dst.copy_from_slice(&acc[r][..w]);
                }
            }
        });
    }

    /// The i8-slab GEMV for the K-axis ternary layout (`super::is_kblock`):
    /// scales are `[K / KBLOCK, N]`, one per input group of one output
    /// column. Same partitioning as [`i8_gemv`]; the scale row changes with
    /// k instead of with the column block.
    fn i8_gemv_kblock(
        xs: &[f32],
        wq: &[i8],
        scales: &[f32],
        k_len: usize,
        n: usize,
        out: &mut [f32],
    ) {
        use rayon::prelude::*;
        let cols = n.div_ceil(rayon::current_num_threads().max(1)).max(128);
        out.par_chunks_mut(cols).enumerate().for_each(|(t, chunk)| {
            let c0 = t * cols;
            let w = chunk.len();
            for k in 0..k_len {
                let xk = xs[k];
                let row = &wq[k * n + c0..k * n + c0 + w];
                let srow = &scales[(k / super::KBLOCK) * n + c0..(k / super::KBLOCK) * n + c0 + w];
                for j in 0..w {
                    // Two roundings, as the dequantize-then-matmul reference.
                    let prod = xk * (srow[j] * f32::from(row[j]));
                    chunk[j] += prod;
                }
            }
        });
    }

    #[cfg(test)]
    mod tests {
        /// Row-batched i8 loops equal the per-row GEMVs bit for bit, at
        /// every m (including past one [`super::I8_ROWS`] block).
        #[test]
        fn batched_i8_rows_equal_per_row_gemv() {
            let (k, n) = (256usize, 384usize);
            let wq: Vec<i8> = (0..k * n).map(|i| ((i * 7919 % 255) as i32 - 127) as i8).collect();
            let s_col: Vec<f32> = (0..k * n / 32).map(|i| 0.01 + (i % 13) as f32 * 1e-3).collect();
            let s_kb: Vec<f32> = (0..k / super::super::KBLOCK * n).map(|i| 0.02 + (i % 11) as f32 * 1e-3).collect();
            for m in [1usize, 2, 3, 5, 8, 11] {
                let xs: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.013).collect();
                let (mut a, mut b) = (vec![0f32; m * n], vec![0f32; m * n]);
                super::i8_gemm_rows(&xs, m, &wq, &s_col, k, n, &mut a);
                for r in 0..m {
                    super::i8_gemv(&xs[r * k..(r + 1) * k], &wq, &s_col, k, n, &mut b[r * n..(r + 1) * n]);
                }
                assert_eq!(a, b, "per-column scales, m = {m}");
                let (mut a, mut b) = (vec![0f32; m * n], vec![0f32; m * n]);
                super::i8_gemm_rows_kblock(&xs, m, &wq, &s_kb, k, n, &mut a);
                for r in 0..m {
                    super::i8_gemv_kblock(&xs[r * k..(r + 1) * k], &wq, &s_kb, k, n, &mut b[r * n..(r + 1) * n]);
                }
                assert_eq!(a, b, "k-block scales, m = {m}");
            }
        }
    }

    /// Rows the batched i8 loops below carry per pass over the weights.
    const I8_ROWS: usize = 8;

    /// [`i8_gemv`] over `m` rows at once: each weight byte is read once per
    /// [`I8_ROWS`] rows instead of once per row (a speculative verify pass,
    /// a short prefill chunk). Per element the arithmetic is the same
    /// expression in the same k order, so every row is bit-identical to
    /// its own [`i8_gemv`].
    fn i8_gemm_rows(xs: &[f32], m: usize, wq: &[i8], scales: &[f32], k_len: usize, n: usize, out: &mut [f32]) {
        use rayon::prelude::*;
        let blocks = n / 32;
        let chunk_blocks = blocks.div_ceil(rayon::current_num_threads().max(1)).max(4);
        let nchunks = blocks.div_ceil(chunk_blocks);
        for r0 in (0..m).step_by(I8_ROWS) {
            let mr = I8_ROWS.min(m - r0);
            let parts: Vec<Vec<f32>> = (0..nchunks)
                .into_par_iter()
                .map(|t| {
                    let b0 = t * chunk_blocks;
                    let nb = chunk_blocks.min(blocks - b0);
                    let w = nb * 32;
                    let mut acc = vec![0f32; mr * w];
                    for k in 0..k_len {
                        let row = &wq[k * n + b0 * 32..k * n + b0 * 32 + w];
                        let srow = &scales[k * blocks + b0..k * blocks + b0 + nb];
                        for b in 0..nb {
                            let src = &row[b * 32..b * 32 + 32];
                            for r in 0..mr {
                                let xs_s = xs[(r0 + r) * k_len + k] * srow[b];
                                let dst = &mut acc[r * w + b * 32..r * w + b * 32 + 32];
                                for j in 0..32 {
                                    let prod = xs_s * f32::from(src[j]);
                                    dst[j] += prod;
                                }
                            }
                        }
                    }
                    acc
                })
                .collect();
            for (t, acc) in parts.iter().enumerate() {
                let c0 = t * chunk_blocks * 32;
                let w = acc.len() / mr;
                for r in 0..mr {
                    out[(r0 + r) * n + c0..(r0 + r) * n + c0 + w].copy_from_slice(&acc[r * w..(r + 1) * w]);
                }
            }
        }
    }

    /// [`i8_gemv_kblock`] over `m` rows at once (see [`i8_gemm_rows`]).
    fn i8_gemm_rows_kblock(xs: &[f32], m: usize, wq: &[i8], scales: &[f32], k_len: usize, n: usize, out: &mut [f32]) {
        use rayon::prelude::*;
        let cols = n.div_ceil(rayon::current_num_threads().max(1)).max(128);
        let nchunks = n.div_ceil(cols);
        for r0 in (0..m).step_by(I8_ROWS) {
            let mr = I8_ROWS.min(m - r0);
            let parts: Vec<Vec<f32>> = (0..nchunks)
                .into_par_iter()
                .map(|t| {
                    let c0 = t * cols;
                    let w = cols.min(n - c0);
                    let mut acc = vec![0f32; mr * w];
                    for k in 0..k_len {
                        let row = &wq[k * n + c0..k * n + c0 + w];
                        let srow = &scales[(k / super::KBLOCK) * n + c0..(k / super::KBLOCK) * n + c0 + w];
                        for r in 0..mr {
                            let xk = xs[(r0 + r) * k_len + k];
                            let dst = &mut acc[r * w..(r + 1) * w];
                            for j in 0..w {
                                let prod = xk * (srow[j] * f32::from(row[j]));
                                dst[j] += prod;
                            }
                        }
                    }
                    acc
                })
                .collect();
            for (t, acc) in parts.iter().enumerate() {
                let c0 = t * cols;
                let w = acc.len() / mr;
                for r in 0..mr {
                    out[(r0 + r) * n + c0..(r0 + r) * n + c0 + w].copy_from_slice(&acc[r * w..(r + 1) * w]);
                }
            }
        }
    }

    /// The activation row(s) as a host slice, borrowing when contiguous.
    fn host_rows(x: &FloatTensor<Flex>) -> Vec<f32> {
        x.as_slice::<f32>().map_or_else(
            || {
                x.clone()
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("f32 activations")
            },
            <[f32]>::to_vec,
        )
    }

    /// The activation row as a host slice: borrowed when contiguous, else
    /// read back once (the rare non-contiguous case).
    fn host_row(x: &FloatTensor<Flex>) -> std::borrow::Cow<'_, [f32]> {
        x.as_slice::<f32>().map_or_else(
            || {
                std::borrow::Cow::Owned(
                    x.clone()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("f32 activations"),
                )
            },
            std::borrow::Cow::Borrowed,
        )
    }

    /// Does this weight qualify for the packed twin (SPEC 1's grid)?
    fn twin_eligible(w: &QuantizedTensor<Flex>, k_len: usize) -> bool {
        matches!(
            w.dtype(),
            burn::tensor::DType::QFloat(s) if matches!(s.value, QuantValue::Q4S)
        ) && k_len.is_multiple_of(32)
            && crate::flex::registry::enabled()
    }

    impl Q4GemvOps for Flex {
        fn q4s_gemv(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self> {
            let shape = w.shape();
            let [k_len, n] = shape.dims::<2>();
            let started = std::time::Instant::now();
            let xs = host_row(&x);
            let xs: &[f32] = &xs;
            let wq: &[i8] = w
                .tensor()
                .as_slice::<i8>()
                .expect("flex quantized weight is contiguous i8");
            let scales: &[f32] = w.scales();
            if let burn::tensor::DType::QFloat(s) = w.dtype()
                && super::is_kblock(&s)
            {
                let mut out = vec![0f32; n];
                i8_gemv_kblock(xs, wq, scales, k_len, n, &mut out);
                crate::flex::insitu::record(
                    k_len,
                    n,
                    1,
                    k_len * n + scales.len() * 4,
                    started.elapsed(),
                );
                return FlexTensor::from_data(TensorData::new(out, [1, n]));
            }
            // The packed-nibble VNNI path (SPEC 1): its own host
            // quantization grid (groups along K), so it engages only for
            // Q4S — repacking a Q8S slab through a 4-bit grid would throw
            // away real precision — and only while K divides the group
            // width. MUMMU_VNNI_GEMV=0 restores the i8 loop below.
            if twin_eligible(&w, k_len)
                && let Some(packed) = crate::flex::registry::resolve(wq, scales, k_len, n)
            {
                let mut out = vec![0f32; n];
                crate::flex::kernels::gemv_q4n_auto(&packed, xs, &mut out);
                crate::flex::insitu::record(
                    k_len,
                    n,
                    1,
                    packed.streamed_bytes(),
                    started.elapsed(),
                );
                return FlexTensor::from_data(TensorData::new(out, [1, n]));
            }
            let mut out = vec![0f32; n];
            i8_gemv(xs, wq, scales, k_len, n, &mut out);
            crate::flex::insitu::record(
                k_len,
                n,
                1,
                k_len * n + scales.len() * 4,
                started.elapsed(),
            );
            FlexTensor::from_data(TensorData::new(out, [1, n]))
        }
    }

    impl super::KblockDequantOps for Flex {
        fn kblock_dequant(
            w: QuantizedTensor<Self>,
            start: usize,
            count: usize,
        ) -> FloatTensor<Self> {
            let shape = w.shape();
            let [k_len, width] = shape.dims::<2>();
            let wq: &[i8] = w
                .tensor()
                .as_slice::<i8>()
                .expect("flex quantized weight is contiguous i8");
            let scales: &[f32] = w.scales();
            let mut out = Vec::with_capacity(k_len * count);
            for k in 0..k_len {
                let srow = (k / super::KBLOCK) * width;
                for c in start..start + count {
                    out.push(f32::from(wq[k * width + c]) * scales[srow + c]);
                }
            }
            FlexTensor::from_data(TensorData::new(out, [k_len, count]))
        }
    }

    impl super::Q4HeadOps for Flex {
        fn q4s_head_topk(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self> {
            use std::sync::Mutex;
            // A process-global hot set purely improves the visiting order;
            // interleaved requests only degrade the seeds, never the answer.
            static HOT: Mutex<Option<crate::flex::head::HotSet>> = Mutex::new(None);
            let shape = w.shape();
            let [k_len, n] = shape.dims::<2>();
            let started = std::time::Instant::now();
            let xs = host_row(&x);
            let xs: &[f32] = &xs;
            let wq: &[i8] = w
                .tensor()
                .as_slice::<i8>()
                .expect("flex quantized weight is contiguous i8");
            let scales: &[f32] = w.scales();
            let Some(packed) = (twin_eligible(&w, k_len))
                .then(|| crate::flex::registry::resolve(wq, scales, k_len, n))
                .flatten()
            else {
                // No twin: the dense path answers.
                let mut out = vec![0f32; n];
                i8_gemv(xs, wq, scales, k_len, n, &mut out);
                return FlexTensor::from_data(TensorData::new(out, [1, n]));
            };
            let meta = crate::flex::head::meta_for(&packed);
            let k = crate::flex::head::effective_k();
            let seeds = {
                let mut hot = HOT
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                hot.get_or_insert_with(crate::flex::head::HotSet::new)
                    .seeds(n.div_ceil(crate::flex::head::TILE), 4)
            };
            let top = crate::flex::head::head_topk(&packed, &meta, xs, k, &seeds);
            {
                let mut hot = HOT
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(h) = hot.as_mut() {
                    h.observe(xs, &top);
                }
            }
            // The pruning ratio is the whole point — the ledger records the
            // bytes actually streamed, which is what the report divides by.
            let evaluated_bytes = (packed.streamed_bytes() as u128 * top.evaluated_rows as u128
                / n.max(1) as u128) as usize;
            crate::flex::insitu::record(k_len, n, 1, evaluated_bytes, started.elapsed());
            let mut out = vec![crate::flex::head::SENTINEL; n];
            for (&id, &v) in top.ids.iter().zip(&top.vals) {
                out[id as usize] = v;
            }
            FlexTensor::from_data(TensorData::new(out, [1, n]))
        }
    }

    impl Q4RegisterOps for Flex {
        fn q4s_register(w: QuantizedTensor<Self>, f: FloatTensor<Self>) -> FloatTensor<Self> {
            let [k_len, n] = w.shape().dims::<2>();
            if twin_eligible(&w, k_len) {
                let wq: &[i8] = w.tensor().as_slice::<i8>().expect("flex quantized weight is contiguous i8");
                let fv = host_rows(&f);
                crate::flex::registry::register_from_f32(wq, &fv, k_len, n);
            }
            FlexTensor::from_data(TensorData::new(Vec::<f32>::new(), [0]))
        }
    }

    impl Q4TwinOps for Flex {
        fn q4s_twin(w: QuantizedTensor<Self>, token: usize) -> FloatTensor<Self> {
            let [k_len, n] = w.shape().dims::<2>();
            let wq: &[i8] = w.tensor().as_slice::<i8>().expect("flex quantized weight is contiguous i8");
            if twin_eligible(&w, k_len)
                && let Some(p) = crate::flex::registry::resolve(wq, w.scales(), k_len, n)
            {
                crate::flex::registry::publish(token as u64, p);
            }
            FlexTensor::from_data(TensorData::new(Vec::<f32>::new(), [0]))
        }
    }

    impl Q4RangeOps for Flex {
        fn q4s_ranges(x: FloatTensor<Self>, w: QuantizedTensor<Self>, ranges: Vec<usize>, rows: bool) -> FloatTensor<Self> {
            use rayon::prelude::*;
            let [k_len, n] = w.shape().dims::<2>();
            let xs = host_rows(&x);
            let wq: &[i8] = w.tensor().as_slice::<i8>().expect("flex quantized weight is contiguous i8");
            let scales: &[f32] = w.scales();
            let nb = n / 32;
            let ranges: Vec<std::ops::Range<usize>> = ranges.chunks(2).map(|p| p[0]..p[1]).collect();
            let sel: usize = ranges.iter().map(std::ops::Range::len).sum();
            // The VNNI twin, when the whole layer would use it: the selected
            // outputs (columns) or inputs (rows) through the same kernel and
            // activation quantization as the whole-layer call, row by row.
            if twin_eligible(&w, k_len)
                && let Some(packed) = crate::flex::registry::resolve(wq, scales, k_len, n)
            {
                let idx: Vec<usize> = ranges.iter().flat_map(Clone::clone).collect();
                if rows {
                    let m = xs.len() / sel.max(1);
                    let mut chunks: Vec<usize> = idx.iter().map(|&k| k / 64).collect();
                    chunks.dedup();
                    let mut out = vec![0f32; m * n];
                    let mut full = vec![0f32; k_len];
                    for r in 0..m {
                        full.fill(0.0);
                        for (i, &k) in idx.iter().enumerate() {
                            full[k] = xs[r * sel + i];
                        }
                        crate::flex::kernels::gemv_q4n_auto_sparse(&packed, &full, None, Some(&chunks), &mut out[r * n..(r + 1) * n]);
                    }
                    return FlexTensor::from_data(TensorData::new(out, [m, n]));
                }
                let m = xs.len() / k_len;
                let mut out = vec![0f32; m * sel];
                for r in 0..m {
                    crate::flex::kernels::gemv_q4n_auto_sparse(&packed, &xs[r * k_len..(r + 1) * k_len], Some(&idx), None, &mut out[r * sel..(r + 1) * sel]);
                }
                return FlexTensor::from_data(TensorData::new(out, [m, sel]));
            }
            if rows {
                // Input rows `ranges`: every output column sums over the
                // selected rows only, in index order.
                let m = xs.len() / sel.max(1);
                let ks: Vec<usize> = ranges.iter().flat_map(Clone::clone).collect();
                let mut out = vec![0f32; m * n];
                let chunk_blocks = nb.div_ceil(rayon::current_num_threads().max(1)).max(4);
                for r in 0..m {
                    let xr = &xs[r * sel..(r + 1) * sel];
                    out[r * n..(r + 1) * n].par_chunks_mut(chunk_blocks * 32).enumerate().for_each(|(t, chunk)| {
                        let b0 = t * chunk_blocks;
                        let cb = chunk.len() / 32;
                        for (kk, &k) in ks.iter().enumerate() {
                            let xk = xr[kk];
                            if xk == 0.0 {
                                continue; // a masked-out neuron adds exactly nothing
                            }
                            let row = &wq[k * n + b0 * 32..k * n + (b0 + cb) * 32];
                            let srow = &scales[k * nb + b0..k * nb + b0 + cb];
                            for b in 0..cb {
                                let xs_s = xk * srow[b];
                                let (src, dst) = (&row[b * 32..b * 32 + 32], &mut chunk[b * 32..b * 32 + 32]);
                                for j in 0..32 {
                                    let prod = xs_s * f32::from(src[j]);
                                    dst[j] += prod;
                                }
                            }
                        }
                    });
                }
                return FlexTensor::from_data(TensorData::new(out, [m, n]));
            }
            // Columns `ranges` (whole 32-blocks): one output per selected
            // column, gathered into a dense `[m, sel]`.
            let m = xs.len() / k_len;
            let blocks: Vec<usize> = ranges.iter().flat_map(|r| r.start / 32..r.end / 32).collect();
            let mut out = vec![0f32; m * sel];
            let mut tmp = vec![0f32; blocks.len() * 32 * m]; // block-major
            tmp.par_chunks_mut(32 * m).zip(blocks.par_iter()).for_each(|(dst, &b)| {
                for r in 0..m {
                    let xr = &xs[r * k_len..(r + 1) * k_len];
                    let d = &mut dst[r * 32..(r + 1) * 32];
                    for (k, &xk) in xr.iter().enumerate() {
                        let xs_s = xk * scales[k * nb + b];
                        let src = &wq[k * n + b * 32..k * n + b * 32 + 32];
                        for j in 0..32 {
                            let prod = xs_s * f32::from(src[j]);
                            d[j] += prod;
                        }
                    }
                }
            });
            for (i, blk) in tmp.chunks(32 * m).enumerate() {
                for r in 0..m {
                    out[r * sel + i * 32..r * sel + i * 32 + 32].copy_from_slice(&blk[r * 32..(r + 1) * 32]);
                }
            }
            FlexTensor::from_data(TensorData::new(out, [m, sel]))
        }
    }

    impl Q4GemmOps for Flex {
        fn q4s_gemm(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self> {
            let shape = w.shape();
            let [k_len, n] = shape.dims::<2>();
            let m = x.shape().dims::<2>()[0];
            let started = std::time::Instant::now();
            let xs = host_rows(&x);
            assert_eq!(xs.len(), m * k_len, "activation batch shape");
            let wq: &[i8] = w
                .tensor()
                .as_slice::<i8>()
                .expect("flex quantized weight is contiguous i8");
            let scales: &[f32] = w.scales();
            if twin_eligible(&w, k_len)
                && let Some(packed) = crate::flex::registry::resolve(wq, scales, k_len, n)
            {
                let mut out = vec![0f32; m * n];
                crate::flex::kernels::gemm_q4n_auto(&packed, &xs, m, &mut out);
                // The whole point of the GEMM: the weight streams ONCE for
                // the batch — record it that way.
                crate::flex::insitu::record(
                    k_len,
                    n,
                    m,
                    packed.streamed_bytes(),
                    started.elapsed(),
                );
                return FlexTensor::from_data(TensorData::new(out, [m, n]));
            }
            // Non-Q4S (or twin disabled): the i8 loops, one op for all rows.
            let kblock = matches!(
                w.dtype(),
                burn::tensor::DType::QFloat(scheme) if super::is_kblock(&scheme)
            );
            // The weight streams once per I8_ROWS rows, not once per row.
            let mut out = vec![0f32; m * n];
            if kblock {
                i8_gemm_rows_kblock(&xs, m, wq, scales, k_len, n, &mut out);
            } else if m > I8_ROWS {
                // Prefill-sized: the register-tiled host GEMM streams the
                // weight once for the whole batch.
                i8_gemm(&xs, m, wq, scales, k_len, n, &mut out);
                crate::flex::insitu::record(k_len, n, m, k_len * n + scales.len() * 4, started.elapsed());
                return FlexTensor::from_data(TensorData::new(out, [m, n]));
            } else {
                // Verify-sized: one weight pass per I8_ROWS block.
                i8_gemm_rows(&xs, m, wq, scales, k_len, n, &mut out);
            }
            crate::flex::insitu::record(
                k_len,
                n,
                m,
                (k_len * n + scales.len() * 4) * m.div_ceil(I8_ROWS),
                started.elapsed(),
            );
            FlexTensor::from_data(TensorData::new(out, [m, n]))
        }
    }
}

// ---------------------------------------------------------------------------
// Fusion wrapper: re-enter the stream with a custom op so `Fusion<B>`
// backends (the default `Wgpu`) hand the inner CubeBackend real tensors.
// ---------------------------------------------------------------------------

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::{KblockDequantOps, Q4GemvOps};
    use burn::backend::tensor::{FloatTensor, QuantizedTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    /// The custom stream op that re-enters the inner backend's packed GEMV.
    #[derive(Clone, Debug)]
    struct Gemv<B> {
        desc: CustomOpIr,
        _b: core::marker::PhantomData<B>,
    }
    impl<B> Gemv<B> {
        const fn new(desc: CustomOpIr) -> Self {
            Self {
                desc,
                _b: core::marker::PhantomData,
            }
        }
    }
    impl<B1: FusionBackend + Q4GemvOps> Operation<B1::FusionRuntime> for Gemv<B1> {
        fn execute(
            &self,
            handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>,
        ) {
            let ([x_ir, w_ir], [out_ir]) = self.desc.as_fixed();
            let xt = handles.get_float_tensor::<B1>(x_ir);
            let wt = handles.get_quantized_tensor::<B1>(w_ir);
            let y = B1::q4s_gemv(xt, wt);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    /// The custom stream op that re-enters the inner backend's ternary
    /// dequantize.
    #[derive(Clone, Debug)]
    struct Dequant<B> {
        desc: CustomOpIr,
        start: usize,
        count: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KblockDequantOps> Operation<B1::FusionRuntime> for Dequant<B1> {
        fn execute(
            &self,
            handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>,
        ) {
            let ([w_ir], [out_ir]) = self.desc.as_fixed();
            let wt = handles.get_quantized_tensor::<B1>(w_ir);
            let y = B1::kblock_dequant(wt, self.start, self.count);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    impl<B: FusionBackend + KblockDequantOps> KblockDequantOps for Fusion<B> {
        fn kblock_dequant(
            w: QuantizedTensor<Self>,
            start: usize,
            count: usize,
        ) -> FloatTensor<Self> {
            let client = w.client.clone();
            let shape_out = Shape::new([w.shape[0], count]);
            let stream = StreamId::current();
            let out = TensorIr::uninit(client.create_empty_handle(), shape_out, DType::F32);
            let desc = CustomOpIr::new("mummu_kblock_dequant", &[w.into_ir()], &[out]);
            client
                .register(
                    stream,
                    OperationIr::Custom(desc.clone()),
                    Dequant::<B> {
                        desc,
                        start,
                        count,
                        _b: core::marker::PhantomData,
                    },
                )
                .output()
        }
    }

    impl<B: FusionBackend + Q4GemvOps> Q4GemvOps for Fusion<B> {
        fn q4s_gemv(x: FloatTensor<Self>, w: QuantizedTensor<Self>) -> FloatTensor<Self> {
            let client = x.client.clone();
            let shape_out = Shape::new([x.shape[0], w.shape[1]]);

            let stream = StreamId::current();
            let out = TensorIr::uninit(client.create_empty_handle(), shape_out, DType::F32);
            let desc = CustomOpIr::new("mummu_q4s_gemv", &[x.into_ir(), w.into_ir()], &[out]);
            client
                .register(
                    stream,
                    OperationIr::Custom(desc.clone()),
                    Gemv::<B>::new(desc),
                )
                .output()
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use burn::tensor::{Distribution, Tensor, TensorData};
    use mummu_num::f32_from_u64;

    /// `SplitMix64`: a tiny deterministic generator for test inputs whose
    /// assertion depends on the draw.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in `[-1, 1)`.
        fn uniform_vec(&mut self, len: usize) -> Vec<f32> {
            (0..len)
                .map(|_| f32_from_u64(self.next_u64() >> 40) / f32_from_u64(1u64 << 23) - 1.0)
                .collect()
        }
    }

    /// Serializes the flex-path tests: `force_disable` is process-global and
    /// they set it in opposite directions.
    use crate::flex::registry::TEST_LOCK as FLEX_PATH_LOCK;

    /// Restores the packed host path on drop, so a failing assert cannot
    /// leave the process with the fast path disabled for other tests.
    struct RestoreFastPath;
    impl Drop for RestoreFastPath {
        fn drop(&mut self) {
            crate::flex::registry::force_disable(false);
        }
    }

    /// The baseline i8 GEMV against the dequantize-then-matmul reference on
    /// the host backend — same math, different summation order, so the bound
    /// is tight. The VNNI twin is forced off: it computes on its own host
    /// quantization grid with quantized activations, which is gated by its
    /// own error-bound tests in `flex::kernels`, not by this one.
    #[test]
    fn q4s_gemv_matches_dequant_matmul_on_flex() {
        let _serial = FLEX_PATH_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::registry::force_disable(true);
        let _restore = RestoreFastPath;
        let device = crate::backend::cpu_device();
        let (k, n) = (192, 160);
        let x = Tensor::<2>::random([1, k], Distribution::Uniform(-1.0, 1.0), &device);
        let w = Tensor::<2>::random([k, n], Distribution::Uniform(-1.0, 1.0), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, w);
        assert!(matches!(wq.dtype(), burn::tensor::DType::QFloat(_)));

        let got = try_q4s_gemv(&x, &wq).expect("packed path must engage");
        let want = x.matmul(wq.dequantize());

        let diff = got
            .sub(want.clone())
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let scale = want.abs().max().into_data().try_to_vec::<f32>().unwrap()[0].max(1e-6);
        assert!(
            diff / scale < 1e-4,
            "packed vs reference rel err {} (abs {diff})",
            diff / scale
        );
    }

    /// The VNNI twin path end to end through `try_q4s_gemv`: deterministic,
    /// and a faithful 4-bit evaluation (its result sits within the combined
    /// requantization + activation budget of the device-grid reference —
    /// a few percent — while the tight per-row bounds are asserted in
    /// `flex::kernels`). K % 64 == 0 here, the production shape class.
    ///
    /// Seeded, because the ratio is a property of the draw, not of the
    /// kernel: the lazy twin re-rounds the device grid along K, and that
    /// second rounding alone spreads the max-abs ratio over uniform draws
    /// at p50 0.035 / p99 0.057 / max 0.086 (20k draws; the activation term
    /// never exceeded 0.01). About 4.5% of unseeded draws cleared 0.05, and
    /// that was this test's flake. This seed measures 0.028; a broken twin
    /// (wrong scales, a ghost weight, a dropped offset) lands at O(1).
    #[test]
    fn q4s_gemv_vnni_twin_is_deterministic_and_faithful() {
        let _serial = FLEX_PATH_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::registry::force_disable(false);
        let device = crate::backend::cpu_device();
        let (k, n) = (256, 96);
        let mut rng = Rng(0);
        let x = Tensor::<2>::from_data(TensorData::new(rng.uniform_vec(k), [1, k]), &device);
        let wf = Tensor::<2>::from_data(TensorData::new(rng.uniform_vec(k * n), [k, n]), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, wf);

        let first = try_q4s_gemv(&x, &wq).expect("packed path must engage");
        let second = try_q4s_gemv(&x, &wq).expect("second call");
        let rep = first
            .clone()
            .sub(second)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert_eq!(rep, 0.0, "twin path must be deterministic call to call");

        let want = x.matmul(wq.dequantize());
        let diff = first
            .sub(want.clone())
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let scale = want.abs().max().into_data().try_to_vec::<f32>().unwrap()[0].max(1e-6);
        assert!(
            diff / scale < 0.05,
            "twin vs device-grid reference rel err {} (abs {diff}) — outside the \
             requant+activation budget",
            diff / scale
        );
    }

    /// A random ternary weight in the K-axis layout: `−1/0/+1` codes
    /// `[k, n]` row-major, scales `[k / KBLOCK, n]` varying per column AND
    /// per group (a test with one shared scale cannot tell the axes apart),
    /// the device tensor, and its exact f32 values.
    fn ternary_weight(
        rng: &mut Rng,
        k: usize,
        n: usize,
        device: &burn::tensor::Device,
    ) -> (Tensor<2>, Vec<f32>) {
        let codes: Vec<i8> = (0..k * n)
            .map(|_| match rng.next_u64() % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let scales: Vec<f32> = rng
            .uniform_vec(k / KBLOCK * n)
            .into_iter()
            .map(|u| 0.01 + u.abs())
            .collect();
        let exact: Vec<f32> = (0..k * n)
            .map(|i| f32::from(codes[i]) * scales[(i / n) / KBLOCK * n + i % n])
            .collect();
        let data = crate::pack::quantized_tensor_data(&codes, &scales, [k, n], kblock_scheme());
        (Tensor::<2>::from_data(data, device), exact)
    }

    /// `y = x · W` in f64 from the exact values — the reference both the
    /// packed path and burn's own dequantize must meet.
    fn reference_gemv(x: &[f32], w: &[f32], k: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|c| {
                let sum: f64 = (0..k)
                    .map(|r| f64::from(x[r]) * f64::from(w[r * n + c]))
                    .sum();
                mummu_num::narrow(sum)
            })
            .collect()
    }

    /// The K-axis ternary layout on the host: burn's own dequantize of a
    /// `[128, 1]`-block `Q2S` tensor reproduces the exact values (so the
    /// scale grid is `[k/128, n]` row-major, as the kernels read it), and
    /// the packed GEMV — single row and the batched host GEMM — meets the
    /// f64 reference to summation order.
    #[test]
    fn kblock_ternary_gemv_is_exact_on_flex() {
        let device = crate::backend::cpu_device();
        let (k_len, width) = (384, 96);
        let mut rng = Rng(7);
        let (weight, exact) = ternary_weight(&mut rng, k_len, width, &device);
        let deq = weight
            .clone()
            .dequantize()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            deq, exact,
            "burn's dequantize must read the K-axis scale grid"
        );
        let wf = Tensor::<2>::from_dispatch(
            <burn::backend::Dispatch as KblockDequantOps>::kblock_dequant(
                weight.clone().into_dispatch(),
                0,
                width,
            ),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        assert_eq!(wf, exact, "the ternary dequant op is exact on the host");
        let slab = Tensor::<2>::from_dispatch(
            <burn::backend::Dispatch as KblockDequantOps>::kblock_dequant(
                weight.clone().into_dispatch(),
                32,
                48,
            ),
        )
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
        let want_slab: Vec<f32> = (0..k_len)
            .flat_map(|k| exact[k * width + 32..k * width + 80].to_vec())
            .collect();
        assert_eq!(slab, want_slab, "a column slab is the same columns");

        let max_err = |got: &[f32], want: &[f32]| {
            got.iter()
                .zip(want)
                .fold(0f32, |acc, (g, r)| acc.max((g - r).abs()))
        };
        let row = rng.uniform_vec(k_len);
        let input = Tensor::<2>::from_data(TensorData::new(row.clone(), [1, k_len]), &device);
        let want = reference_gemv(&row, &exact, k_len, width);
        let got = try_q4s_gemv(&input, &weight)
            .expect("packed path must engage for the ternary layout")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let peak = want.iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
        let err = max_err(&got, &want);
        assert!(err / peak < 1e-5, "ternary gemv rel err {}", err / peak);

        let rows = 3;
        let batch = rng.uniform_vec(rows * k_len);
        let input = Tensor::<2>::from_data(TensorData::new(batch.clone(), [rows, k_len]), &device);
        let got = try_q4s_gemv(&input, &weight)
            .expect("host gemm must engage for the ternary layout")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for r in 0..rows {
            let want = reference_gemv(&batch[r * k_len..(r + 1) * k_len], &exact, k_len, width);
            let err = max_err(&got[r * width..(r + 1) * width], &want);
            assert!(err / peak < 1e-4, "row {r} rel err {}", err / peak);
        }
    }

    /// m != 1 and non-Q4S weights must decline, not compute.
    #[test]
    fn q4s_gemv_declines_out_of_contract() {
        let device = crate::backend::cpu_device();
        let x2 = Tensor::<2>::random([2, 64], Distribution::Uniform(-1.0, 1.0), &device);
        let wf = Tensor::<2>::random([64, 64], Distribution::Uniform(-1.0, 1.0), &device);
        assert!(try_q4s_gemv(&x2, &wf).is_none(), "m=2 float must decline");
        let x1 = Tensor::<2>::random([1, 64], Distribution::Uniform(-1.0, 1.0), &device);
        assert!(
            try_q4s_gemv(&x1, &wf).is_none(),
            "float weight must decline"
        );
    }

    /// The host GEMM path (m > 1 on flex) equals m stacked single-row calls
    /// through the same routing — the weight-stream-once evaluation must be
    /// an execution change, not a numerics change.
    #[test]
    fn q4s_gemm_matches_stacked_gemvs_on_flex() {
        let _serial = FLEX_PATH_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::registry::force_disable(false);
        let device = crate::backend::cpu_device();
        let (k, n, m) = (192, 96, 5);
        let x = Tensor::<2>::random([m, k], Distribution::Uniform(-1.0, 1.0), &device);
        let wf = Tensor::<2>::random([k, n], Distribution::Uniform(-1.0, 1.0), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, wf);

        let gemm = try_q4s_gemv(&x, &wq).expect("gemm path must engage");
        assert_eq!(gemm.dims(), [m, n]);
        let rows: Vec<Tensor<2>> = (0..m)
            .map(|r| {
                let xr = x.clone().slice([r..r + 1, 0..k]);
                try_q4s_gemv(&xr, &wq).expect("row path must engage")
            })
            .collect();
        let stacked = Tensor::cat(rows, 0);
        let diff = gemm
            .sub(stacked.clone())
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let scale = stacked.abs().max().into_data().try_to_vec::<f32>().unwrap()[0].max(1e-6);
        assert!(
            diff / scale < 1e-5,
            "gemm vs stacked gemvs rel err {} (abs {diff})",
            diff / scale
        );
    }

    /// The grouped range op gives each selected output the same bits the
    /// whole-layer projection gives it (same kernel, same activation
    /// quantization), per row: columns are the whole call's columns, and
    /// selected input rows equal the whole call on an input that is zero
    /// elsewhere.
    #[test]
    fn q4s_ranges_have_whole_layer_numerics() {
        let _serial = FLEX_PATH_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        let (k, n) = (128, 192);
        let wf = Tensor::<2>::random([k, n], Distribution::Uniform(-1.0, 1.0), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, wf);
        let bits = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        for m in [1, 3] {
            let x = Tensor::<2>::random([m, k], Distribution::Uniform(-1.0, 1.0), &device);
            let ranges = [0..32, 64..128, 160..192];
            let got = bits(project_ranges(x.clone(), &wq, &ranges, false));
            for r in 0..m {
                let whole = bits(crate::nn::linear::project(x.clone().slice([r..r + 1, 0..k]), wq.clone()));
                let want: Vec<f32> = ranges.iter().flat_map(|rg| whole[rg.clone()].to_vec()).collect();
                let sel = want.len();
                assert_eq!(&got[r * sel..(r + 1) * sel], &want[..], "columns m={m} row {r}");
            }
            let rows = [0..32, 64..96];
            let sel: usize = rows.iter().map(std::ops::Range::len).sum();
            let xs = Tensor::<2>::random([m, sel], Distribution::Uniform(-1.0, 1.0), &device);
            let got = bits(project_ranges(xs.clone(), &wq, &rows, true));
            let xh = bits(xs);
            for r in 0..m {
                let mut full = vec![0f32; k];
                for (i, kk) in rows.iter().flat_map(Clone::clone).enumerate() {
                    full[kk] = xh[r * sel + i];
                }
                let xf = Tensor::<2>::from_data(burn::tensor::TensorData::new(full, [1, k]), &device);
                let want = bits(crate::nn::linear::project(xf, wq.clone()));
                assert_eq!(&got[r * n..(r + 1) * n], &want[..], "rows m={m} row {r}");
            }
        }
    }

    /// The bounded head end to end through `try_q4s_head`: with k covering
    /// the whole vocab every row is evaluated, so the sentinel-dense output
    /// must equal the dense GEMV bitwise — the plumbing proof (pruning
    /// exactness is pinned at the kernel level in `flex::head`). Disabled
    /// by default: the gate must decline until serve opts in.
    #[test]
    fn bounded_head_scatter_matches_dense() {
        let _serial = FLEX_PATH_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::registry::force_disable(false);
        let device = crate::backend::cpu_device();
        let (k, vocab) = (128, 512);
        let x = Tensor::<2>::random([1, k], Distribution::Uniform(-1.0, 1.0), &device);
        let w = Tensor::<2>::random([k, vocab], Distribution::Uniform(-1.0, 1.0), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, w);

        assert!(
            try_q4s_head(&x, &wq).is_none(),
            "the bounded head must be opt-in"
        );
        crate::flex::head::set_enabled(true);
        let got = try_q4s_head(&x, &wq).expect("enabled head must engage");
        crate::flex::head::set_enabled(false);

        let dense = try_q4s_gemv(&x, &wq).expect("dense twin path");
        // head_k (default 1024) >= vocab: everything is evaluated, so the
        // scatter must reproduce the dense vector exactly.
        let diff = got
            .sub(dense)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert_eq!(diff, 0.0, "full-coverage bounded head must equal dense");
    }

    /// The GEMM also serves the i8 fallback (twin off): same equality, so
    /// disabling the VNNI path never disables prefill batching.
    #[test]
    fn q4s_gemm_i8_fallback_matches_stacked_gemvs() {
        let _serial = FLEX_PATH_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::registry::force_disable(true);
        let _restore = RestoreFastPath;
        let device = crate::backend::cpu_device();
        let (k, n, m) = (128, 64, 3);
        let x = Tensor::<2>::random([m, k], Distribution::Uniform(-1.0, 1.0), &device);
        let wf = Tensor::<2>::random([k, n], Distribution::Uniform(-1.0, 1.0), &device);
        let wq = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, wf);

        let gemm = try_q4s_gemv(&x, &wq).expect("gemm path must engage");
        let rows: Vec<Tensor<2>> = (0..m)
            .map(|r| {
                let xr = x.clone().slice([r..r + 1, 0..k]);
                try_q4s_gemv(&xr, &wq).expect("row path must engage")
            })
            .collect();
        let stacked = Tensor::cat(rows, 0);
        let diff = gemm
            .sub(stacked)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(diff < 1e-5, "i8 gemm vs stacked gemvs abs err {diff}");
    }
}
