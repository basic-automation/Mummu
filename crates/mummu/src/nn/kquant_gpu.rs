//! GGUF k-quant weights on the accelerator, read in their own blocks.
//!
//! The accelerator path used to re-pack every k-quant linear to block-32
//! Q8 with f32 scales (9 bits per weight, a second rounding of the file's
//! values) before its GEMV could read it. This module keeps the file's
//! blocks instead — Q4_K, Q5_K, Q6_K and Q8_0 — so decode streams roughly
//! the file's bytes and computes on exactly the file's values:
//!
//! - **Layout.** Each block is laid out as whole u32 words with its header
//!   widened: the f16 `d`/`dmin` become f32 bit patterns (exact), Q4_K/Q5_K's
//!   6-bit packed scales and mins become one byte each (exact), and Q6_K's
//!   and Q8_0's odd sizes are padded to a word. The quantized values
//!   themselves are the file's bytes, unchanged. Cost over the file: Q4_K
//!   152/144 B, Q5_K 184/176, Q6_K 212/210, Q8_0 36/34.
//! - **GEMV** ([`kq_gemv_kernel`]): one plane (warp) per output row, its
//!   lanes spread over a block (32 lanes × 8 values for the 256-blocks, 8
//!   lanes × 4 for Q8_0, so each coalesced plane read is whole blocks),
//!   walking the row's blocks; a `plane_sum` reduces. Rows per workgroup is
//!   an autotuned launch knob, timed per shape.
//! - **Dequantize** ([`kq_dequant_kernel`]): the same per-lane decode,
//!   writing f32 `[out, in]` for the prefill matmul (the site's race picks
//!   it or the GEMV per batch size).
//!
//! Every value decodes as `d·sc·q − dmin·m` (Q4_K/Q5_K) or `d·sc·q` (Q6_K,
//! Q8_0) in f32 — the host's own dequantization order — so the decode is
//! exact to the file and the GEMV differs from the reference only in
//! summation order.

use burn::backend::Backend;
use burn::backend::backend_extension;
use burn::backend::tensor::{FloatTensor, IntTensor};
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use cubecl_environment::bytes::{AccessError, AccessPolicy, AllocationController, AllocationProperty, Bytes};
use std::mem::MaybeUninit;
use std::sync::Arc;

use super::kquant::{KQuantWeight, Kind};

/// Does `device` hold native k-quant sites on the accelerator?
///
/// CUDA only, for faults in the pinned CubeCL rather than in the kernel:
/// on a Radeon its `plane_sum` sums two workgroup rows, and on cubecl-cpu
/// it does not compile. `docs/upstream-cubecl.md` holds the reports to
/// file upstream; revisit this gate when they are fixed./// Is `device` the CUDA card? The tile, framed and attention kernels are
/// its alone (register-level `mma`, plane shapes a phone GPU need not
/// have), so their gates ask this, not [`blocks_supported`].#[must_use]
pub fn supported(device: &Device) -> bool {
    cfg!(feature = "cuda") && format!("{device:?}").contains("Cuda")
}

/// Does `device` run the block kernels of this module — every kind a
/// converted file holds (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_0), read as
/// stored? The kernels are plain CubeCL over u32 words, so a wgpu or
/// Vulkan card (a phone's GPU, a Mac, an AMD card) runs them as the CUDA
/// card does; what it does not get is the CUDA-only tile/framed launches
/// above. Before this, such a device dequantized every expert to f32.
#[must_use]
pub fn blocks_supported(device: &Device) -> bool {
    let dbg = format!("{device:?}");
    supported(device)
        || dbg.contains("Wgpu")
        || dbg.contains("Vulkan")
        || dbg.contains("Metal")
        || (cfg!(feature = "rocm") && (dbg.contains("Rocm") || dbg.contains("Hip")))
}

/// Kernel code for the unified 2-bit ternary precision tier ([`mummu_format::Precision::Q2`]):
/// 32 values per block, laid out as 1 f32 scale word followed by 2 packed `u32` words
/// (2 bits per weight, LSB-first, decoding `(code - 1) * d`).
pub const Q2_CODE: u32 = 10;

/// Kernel code for a `.mummu` v2 [`mummu_format::Precision`] tier.
///
/// `Q2` maps to [`Q2_CODE`] (unified 2-bit ternary, no bespoke legacy path);
/// `Q4`/`Q5`/`Q6`/`Q8` map to their default block codes (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`);
/// `F16`/`Bf16`/`F32` map to `7`/`8`/`9`.
#[must_use]
pub const fn precision_code(precision: mummu_format::Precision) -> u32 {
    use mummu_format::Precision;
    match precision {
        Precision::Q2 => Q2_CODE,
        Precision::Q4 => 0,
        Precision::Q5 => 1,
        Precision::Q6 => 2,
        Precision::Q8 => 3,
        Precision::F16 => 7,
        Precision::Bf16 => 8,
        Precision::F32 => 9,
    }
}

/// Whether `width` is a valid ragged expert width (`0`, `2^a`, or `2^a + 2^b` with `width >= 2`),
/// including non-32-padded power-of-2 tile widths (e.g. `2, 3, 4, 6, 8, 12, 16, 24`).
#[must_use]
pub const fn is_valid_ragged_width(width: usize) -> bool {
    mummu_format::ExpertWidth::is_valid(width)
}

/// The kernel's comptime code for a kind.
const fn code(kind: Kind) -> u32 {
    match kind {
        Kind::Q4K => 0,
        Kind::Q5K => 1,
        Kind::Q6K => 2,
        Kind::Q80 => 3,
        Kind::Q40 => 4,
        Kind::Q50 => 5,
        Kind::Mxfp4 => 6,
    }
}

/// The kernel code of a stored float type, read as blocks of 32 values in
/// their own bits ([`super::framed_gpu`]): f16 and bf16 two to a word, f32
/// one. `None`: no kernel reads it so.
pub(super) const fn float_code(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F16 => Some(7),
        DType::BF16 => Some(8),
        DType::F32 => Some(9),
        _ => None,
    }
}

/// u32 words per device block.
pub(super) const fn block_words(code: u32) -> usize {
    match code {
        0 => 38,
        1 => 46,
        2 => 53,
        4 => 5,
        5 => 6,
        7 | 8 => 16,
        9 => 32,
        Q2_CODE => 3,
        _ => 9,
    }
}

/// Values per block.
pub(super) const fn block_values(code: u32) -> usize {
    if code >= 3 { 32 } else { 256 }
}

fn f16_bits_to_f32_bits(b: &[u8]) -> u32 {
    f32::from(half::f16::from_bits(u16::from_le_bytes([b[0], b[1]]))).to_bits()
}

fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Little-endian words of `b` into `to`, one for every four bytes.
fn words_into(b: &[u8], to: &mut [u32]) {
    debug_assert_eq!(b.len(), to.len() * 4);
    for (w, b) in to.iter_mut().zip(b.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*b);
    }
}

/// The device words of one file block, all of `to`. A model's upload and
/// every expert that moves goes through here, so it is copies and a few
/// operations on whole words.
fn lay_block(code: u32, b: &[u8], to: &mut [u32]) {
    match code {
        0 | 1 => {
            to[0] = f16_bits_to_f32_bits(&b[0..2]);
            to[1] = f16_bits_to_f32_bits(&b[2..4]);
            // Eight 6-bit scales and mins: four bytes' low bits each, the
            // other halves' low 4 bits in the third word and their high 2 in
            // the first two words' top bits.
            let (a, m, low) = (word(&b[4..8]), word(&b[8..12]), word(&b[12..16]));
            to[2] = a & 0x3F3F_3F3F;
            to[3] = (low & 0x0F0F_0F0F) | ((a >> 2) & 0x3030_3030);
            to[4] = m & 0x3F3F_3F3F;
            to[5] = ((low >> 4) & 0x0F0F_0F0F) | ((m >> 2) & 0x3030_3030);
            // Q5_K: qh[32] then qs[128]; Q4_K: qs[128].
            words_into(&b[16..], &mut to[6..]);
        }
        2 => {
            to[0] = f16_bits_to_f32_bits(&b[208..210]);
            words_into(&b[192..208], &mut to[1..5]); // scales (i8 x16)
            words_into(&b[128..192], &mut to[5..21]); // qh
            words_into(&b[0..128], &mut to[21..]); // ql
        }
        6 => {
            // MXFP4 laid out as Q8_0's device block: the exponent's scale
            // as f32 bits, then the 32 E2M1 values as i8 — the kernels
            // read it exactly as code 3, at 36 device bytes for 17 on disk.
            to[0] = crate::gguf::mxfp4_scale(b[0]).to_bits();
            let mut v = [0u8; 32];
            for (j, &c) in b[1..17].iter().enumerate() {
                v[j] = crate::gguf::MXFP4_VALUES[usize::from(c & 0x0F)].cast_unsigned();
                v[j + 16] = crate::gguf::MXFP4_VALUES[usize::from(c >> 4)].cast_unsigned();
            }
            words_into(&v, &mut to[1..]);
        }
        Q2_CODE => {
            // Unified 2-bit ternary block (32 values): f16 scale widened to f32 bits,
            // followed by 8 bytes (2 u32 words) of packed 2-bit codes `(code - 1) * d`.
            to[0] = f16_bits_to_f32_bits(&b[0..2]);
            words_into(&b[2..10], &mut to[1..3]);
        }
        _ => {
            to[0] = f16_bits_to_f32_bits(&b[0..2]);
            // Q8_0: i8[32]; Q4_0: qs[16]; Q5_0: qh[4] then qs[16].
            words_into(&b[2..], &mut to[1..]);
        }
    }
}

/// A k-quant linear held on the accelerator in its own blocks.
#[derive(Debug, Clone)]
pub struct GpuWeight {
    /// Its own upload, or a zero-copy row view of a [`GpuBank`].
    words: Tensor<2, Int>,
    code: u32,
    out: usize,
    inp: usize,
}

/// Device bytes of `w`'s blocks ([`GpuWeight::upload`]).
#[must_use]
pub fn device_bytes(w: &KQuantWeight) -> u64 {
    blocks_bytes(w.kind, (w.out * w.inp) as u64)
}

/// Device bytes of `n` values in blocks of `kind`.
#[must_use]
pub const fn blocks_bytes(kind: Kind, n: u64) -> u64 {
    let c = code(kind);
    n / block_values(c) as u64 * block_words(c) as u64 * 4
}

/// `w`'s blocks as device words on their way into a bank ([`write_rows`]).
pub(super) fn words_on(w: &KQuantWeight, device: &Device) -> Tensor<2, Int> {
    let (words, row) = layout_words(&[w]);
    rows_of(words, w.out, row, device)
}

/// The device words of `w`'s blocks, `[out, in / block · words]`, laid out
/// in parallel and uploaded. An exact-size allocation of its own
/// ([`crate::backend::persistent`]): weights live as long as the model, and
/// in the sliced pages they left a quarter of the card's reserved memory
/// empty (Qwen4-35B-A3B: 8.0 GB of blocks in 11.3 GB).
fn upload_words(w: &KQuantWeight, device: &Device) -> Tensor<2, Int> {
    let (words, row) = layout_words(&[w]);
    crate::backend::persistent(device, || rows_of(words, w.out, row, device))
}

/// `words` as `[rows, row]` on `device`, back to back. Made as one row and
/// reshaped: a matrix is allocated with every row rounded up to 512 bytes,
/// which a weight's rows are not multiples of (512 inputs of Q6_K are 424
/// bytes, 1024 of Q4_K 608: 1.3 GB of `OLMoE`'s 5.5, none of it counted).
fn rows_of(words: Vec<u32>, rows: usize, row: usize, device: &Device) -> Tensor<2, Int> {
    let n = words.len();
    Tensor::<1, Int>::from_data(TensorData::new(words, [n]), (device, DType::U32)).reshape([rows, row])
}

/// Device words of a row of `w`.
fn row_words(w: &KQuantWeight) -> usize {
    let code = code(w.kind);
    w.inp / block_values(code) * block_words(code)
}

/// The device words of equal weights `ws` back to back, and words per row.
fn layout_words(ws: &[&KQuantWeight]) -> (Vec<u32>, usize) {
    let row = row_words(ws[0]);
    let mut words = vec![0u32; ws.len() * ws[0].out * row];
    layout_into(ws, &mut words);
    (words, row)
}

/// [`layout_words`] into `words`, which has room for exactly that.
fn layout_into(ws: &[&KQuantWeight], words: &mut [u32]) {
    use rayon::prelude::*;
    let (w, row) = (ws[0], row_words(ws[0]));
    let code = code(w.kind);
    let row_bytes = w.inp / block_values(code) * w.kind.block_bytes();
    assert_eq!(words.len(), ws.len() * w.out * row, "room for the weights");
    words.par_chunks_mut(w.out * row).zip(ws.par_iter()).for_each(|(dst, w)| {
        dst.par_chunks_mut(row * 64).zip(w.raw().par_chunks(row_bytes * 64)).for_each(|(dst, src)| {
            let blocks = src.chunks_exact(w.kind.block_bytes());
            dst.chunks_exact_mut(block_words(code)).zip(blocks).for_each(|(to, b)| lay_block(code, b, to));
        });
    });
}

/// Equal weights as the bytes of their device words, laid out when somebody
/// reads them: the card's upload does, straight into the page-locked memory it
/// copies from. Laid out before, they are copied once more on the way there,
/// or, past 100 MB, sent from ordinary memory, which is slower still.
struct Laid<W> {
    ws: Vec<Arc<W>>,
    /// Made only for a reader that wants to see them where they are.
    words: std::sync::OnceLock<Vec<u32>>,
}

impl<W: AsRef<KQuantWeight> + Send + Sync + 'static> Laid<W> {
    /// The words of `ws` as bytes to upload.
    fn bytes(ws: Vec<Arc<W>>) -> Bytes {
        let laid = Self { ws, words: std::sync::OnceLock::new() };
        let len = laid.capacity();
        // SAFETY: `memory` and `copy_into` give `capacity` initialized bytes.
        unsafe { Bytes::from_controller(Box::new(laid), len) }
    }

    fn weights(&self) -> Vec<&KQuantWeight> {
        self.ws.iter().map(|w| W::as_ref(w)).collect()
    }

    fn words(&self) -> &Vec<u32> {
        // Laid out on the pool (`layout_into` is parallel): made outside the
        // cell's lock, as `init::once` says and why — a worker waiting in
        // the layout may take up work that reads these same words.
        crate::init::once(&self.words, || layout_words(&self.weights()).0)
    }
}

impl<W: AsRef<KQuantWeight> + Send + Sync + 'static> AllocationController for Laid<W> {
    fn alloc_align(&self) -> usize {
        align_of::<u32>()
    }

    /// Like a file's bytes, these are not in memory yet: an upload reads them
    /// into its own, whatever their size.
    fn property(&self) -> AllocationProperty {
        AllocationProperty::File
    }

    fn capacity(&self) -> usize {
        let w = W::as_ref(&self.ws[0]);
        self.ws.len() * w.out * row_words(w) * size_of::<u32>()
    }

    unsafe fn memory_mut(&mut self, _: AccessPolicy) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        self.words();
        let words = self.words.get_mut().expect("just made");
        // SAFETY: any bytes are a u32, and the caller writes initialized ones.
        Ok(unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), size_of_val(words.as_slice())) })
    }

    fn memory(&self, _: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        let words = self.words();
        // SAFETY: initialized u32s, read as bytes for as long as `self` lives.
        Ok(unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words.as_slice())) })
    }

    unsafe fn copy_into(&self, buf: &mut [u8]) {
        if let Some(words) = self.words.get() {
            // SAFETY: u32s are bytes.
            buf.copy_from_slice(unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words.as_slice())) });
            return;
        }
        // SAFETY: any bytes are a u32.
        let (before, words, after) = unsafe { buf.align_to_mut::<u32>() };
        assert!(before.is_empty() && after.is_empty(), "an upload's memory is aligned to words");
        // Threads of its own: this runs on the device's thread, and the
        // shared ones may all be waiting for that.
        static THREADS: std::sync::LazyLock<Option<rayon::ThreadPool>> = std::sync::LazyLock::new(|| {
            let n = std::thread::available_parallelism().map_or(1, usize::from).div_ceil(4).clamp(1, 8);
            rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("upload-{i}")).build().ok()
        });
        let ws = self.weights();
        match &*THREADS {
            Some(pool) => pool.install(|| layout_into(&ws, words)),
            None => layout_into(&ws, words),
        }
    }
}

impl GpuWeight {
    /// Upload `w`'s blocks to `device`.
    #[must_use]
    pub fn upload(w: &KQuantWeight, device: &Device) -> Self {
        let words = upload_words(w, device);
        Self { words, code: code(w.kind), out: w.out, inp: w.inp }
    }

    /// Stored floats seen as their words (`code`: [`float_code`]): `words`
    /// is the same buffer the floats lie in, `[out, in · size / 4]`, `in` a
    /// multiple of 32. Only the framed kernels read a weight so; the GEMV
    /// and dequantize kernels here do not.
    pub(super) fn of_words(words: Tensor<2, Int>, code: u32, out: usize, inp: usize) -> Self {
        debug_assert!(
            matches!(code, 6..=10) && (inp % 32 == 0 || is_valid_ragged_width(inp)),
            "floats/Q2 in blocks of 32 or valid ragged power-of-2 tile width"
        );
        Self { words, code, out, inp }
    }

    /// The blocks (a cheap handle clone).
    fn w(&self) -> Tensor<2, Int> {
        self.words.clone()
    }

    /// The blocks, their kind's code, outputs and inputs, for the kernels of
    /// [`super::tile_gpu`].
    pub(super) fn parts(&self) -> (Tensor<2, Int>, u32, usize, usize) {
        (self.words.clone(), self.code, self.out, self.inp)
    }

    /// Device bytes held.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.out * self.inp / block_values(self.code) * block_words(self.code) * 4) as u64
    }

    /// `x [m, in]` → `[m, out]`, streaming the blocks once per row of `x`.
    #[must_use]
    pub fn gemv(&self, x: Tensor<2>) -> Tensor<2> {
        let x = x.cast(burn::tensor::FloatDType::F32);
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_gemv(
            x.into_dispatch(),
            self.w().into_dispatch(),
            self.code,
            self.out,
        ))
    }

    /// [`Self::gemv`] `+ bias` in the same kernel.
    #[must_use]
    pub fn gemv_bias(&self, x: Tensor<2>, bias: Tensor<1>) -> Tensor<2> {
        let x = x.cast(burn::tensor::FloatDType::F32);
        let bias = bias.cast(burn::tensor::FloatDType::F32);
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_gemv_bias(
            x.into_dispatch(),
            self.w().into_dispatch(),
            bias.into_dispatch(),
            self.code,
            self.out,
        ))
    }

    /// `x · w + bias` for three weights over one row `x [1, in]`, in one
    /// kernel: an attention's q/k/v projections, whose narrow outputs leave
    /// the card idle one at a time. `None` when the inputs' widths differ.
    #[must_use]
    pub fn gemv3(ws: [&Self; 3], biases: [Option<Tensor<1>>; 3], x: Tensor<2>) -> Option<[Tensor<2>; 3]> {
        if ws.iter().any(|w| w.inp != ws[0].inp) || x.dims()[0] != 1 {
            return None;
        }
        let x = x.cast(burn::tensor::FloatDType::F32);
        let [a, b, c] = ws;
        let codes = a.code | (b.code << 4) | (c.code << 8);
        let has = biases.iter().enumerate().map(|(i, b)| u32::from(b.is_some()) << i).sum();
        // A missing bias is never read: `x` stands in for it.
        let [ba, bb, bc] = biases.map(|b| match b {
            Some(b) => b.cast(burn::tensor::FloatDType::F32),
            None => x.clone().reshape([a.inp]),
        });
        let (q, k, v) = <burn::backend::Dispatch as KQuantGpuOps>::kq_gemv3(
            x.into_dispatch(),
            a.words.clone().into_dispatch(),
            b.words.clone().into_dispatch(),
            c.words.clone().into_dispatch(),
            ba.into_dispatch(),
            bb.into_dispatch(),
            bc.into_dispatch(),
            codes,
            has,
            [a.out, b.out, c.out],
        );
        Some([Tensor::from_dispatch(q), Tensor::from_dispatch(k), Tensor::from_dispatch(v)])
    }

    /// `act(x · self) ⊙ (x · up)` in one kernel (one pass over `x`, both
    /// weights streamed once). `None` when the shapes differ or no kernel has
    /// the activation.
    #[must_use]
    pub fn swiglu(&self, up: &Self, x: Tensor<2>, act: crate::nn::Activation) -> Option<Tensor<2>> {
        let act = match act {
            crate::nn::Activation::Silu => 0u32,
            crate::nn::Activation::GeluTanh => 1,
            _ => return None,
        };
        if (self.out, self.inp) != (up.out, up.inp) {
            return None;
        }
        let x = x.cast(burn::tensor::FloatDType::F32);
        Some(Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_swiglu(
            x.into_dispatch(),
            self.w().into_dispatch(),
            up.w().into_dispatch(),
            self.code | (up.code << 4) | (act << 8),
            self.out,
        )))
    }

    /// The weight dequantized to f32 `[out, in]` (exact to the file).
    #[must_use]
    pub fn dequantize_out_in(&self) -> Tensor<2> {
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_dequant(
            self.w().into_dispatch(),
            self.code,
            self.out,
            self.inp,
        ))
    }

    /// Rows `ids [n]` of the weight, dequantized exactly (an embedding
    /// gather): `[n, in]` f32.
    #[must_use]
    pub fn rows(&self, ids: Tensor<1, Int>) -> Tensor<2> {
        let ids = ids.cast(burn::tensor::IntDType::I32);
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_rows(self.words.clone().into_dispatch(), ids.into_dispatch(), self.code, self.inp))
    }

    /// `x · w` on the tensor cores in f16 with f32 accumulation (the
    /// half-precision prefill arm; only where auto's judge accepted it).
    #[must_use]
    pub fn half(&self, x: Tensor<2>) -> Tensor<2> {
        let x = x.cast(burn::tensor::FloatDType::F32).mul_scalar(1.0 / HALF_RANGE);
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_matmul_half(
            x.into_dispatch(),
            self.w().into_dispatch(),
            self.code,
            self.out,
            self.inp,
        ))
    }

    /// `x · w` through the dequantized weight, at most
    /// [`DEQUANT_SLAB_BYTES`] of it as f32 at a time: a vocabulary head
    /// (2 GB at f32 on a 248k x 2048 one) never needs room for itself.
    #[must_use]
    pub fn dequantized(&self, x: Tensor<2>) -> Tensor<2> {
        self.dequantized_by(x, (DEQUANT_SLAB_BYTES / (4 * self.inp)).max(1))
    }

    /// [`Self::dequantized`], `rows` output rows of the weight at a time.
    fn dequantized_by(&self, x: Tensor<2>, rows: usize) -> Tensor<2> {
        let x = x.cast(burn::tensor::FloatDType::F32);
        if self.out <= rows {
            return super::linear::product(x, self.dequantize_out_in().transpose());
        }
        let words = self.w();
        let ys = (0..self.out)
            .step_by(rows)
            .map(|r0| {
                let r1 = (r0 + rows).min(self.out);
                let part = words.clone().slice([r0..r1]);
                let slab = Self { words: part, code: self.code, out: r1 - r0, inp: self.inp };
                super::linear::product(x.clone(), slab.dequantize_out_in().transpose())
            })
            .collect();
        Tensor::cat(ys, 1)
    }
}

/// Most f32 bytes [`GpuWeight::dequantized`] holds at once. Small enough for
/// the allocator's middle pages: a sliced pool serves tensors of up to a
/// quarter of its page, and above 1/256 of the card (65 MB on 16 GB) that is
/// a page of 1/16 of it, 1 GB reserved for one 67 MB `[8192, 2048]` weight.
const DEQUANT_SLAB_BYTES: usize = 32 << 20;

/// A layer's experts' blocks for one projection, stacked `[e·out, words]`
/// so one launch reads any expert by its device id.
#[derive(Clone, Debug)]
pub struct GpuBank {
    words: Tensor<2, Int>,
    code: u32,
    out: usize,
    inp: usize,
}

impl GpuBank {
    /// `ws` (equal in kind and shape, one per slot) in one upload that is
    /// read back: a failed device allocation reports nothing by itself (the
    /// handle is just never bound), so the last word is compared with what
    /// was sent. `Err`: nothing usable is on the device.
    ///
    /// # Errors
    /// Unequal weights, or an upload that did not land.
    pub fn upload(ws: &[&KQuantWeight], device: &Device) -> Result<std::sync::Arc<Self>, String> {
        let f = *ws.first().ok_or("an empty bank")?;
        if ws.iter().any(|w| (w.kind, w.out, w.inp) != (f.kind, f.out, f.inp)) {
            return Err("experts of one row differ in kind or shape".into());
        }
        let (words, row) = layout_words(ws);
        let rows = ws.len() * f.out;
        let last = words.last().copied();
        let landed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let t = crate::backend::persistent(device, move || rows_of(words, rows, row, device));
            let back = t.clone().slice([rows - 1..rows, row - 1..row]).into_data().try_into_vec::<u32>().ok().and_then(|v| v.first().copied());
            (t, back)
        }));
        match landed {
            Ok((words, back)) if back == last => Ok(std::sync::Arc::new(Self { words, code: code(f.kind), out: f.out, inp: f.inp })),
            Ok(_) => Err("the upload did not land on the device".into()),
            Err(_) => Err("the upload failed on the device".into()),
        }
    }

    /// [`Self::upload`] for one batch of rows: in the memory a prompt works
    /// in, given back after it, and not read back: a failed one fails the
    /// batch, as any of its activations would.
    ///
    /// # Errors
    /// Unequal weights.
    pub(crate) fn lend<W: AsRef<KQuantWeight> + Send + Sync + 'static>(ws: Vec<Arc<W>>, device: &Device) -> Result<Arc<Self>, String> {
        let f = W::as_ref(ws.first().ok_or("an empty bank")?);
        let (kind, out, inp, row) = (f.kind, f.out, f.inp, row_words(f));
        if ws.iter().map(|w| W::as_ref(w)).any(|w| (w.kind, w.out, w.inp) != (kind, out, inp)) {
            return Err("experts of one row differ in kind or shape".into());
        }
        let rows = ws.len() * out;
        let data = TensorData::from_bytes(Laid::bytes(ws), [rows * row], DType::U32);
        let words = Tensor::<1, Int>::from_data(data, (device, DType::U32)).reshape([rows, row]);
        Ok(std::sync::Arc::new(Self { words, code: code(kind), out, inp }))
    }

    /// The bank's weights, each a zero-copy row view of it.
    #[must_use]
    pub fn members(&self) -> Vec<GpuWeight> {
        let [rows, _] = self.words.dims();
        (0..rows / self.out).map(|e| self.member(e)).collect()
    }

    /// The weight in slot `e`.
    #[must_use]
    pub fn member(&self, e: usize) -> GpuWeight {
        let view = self.words.clone().slice([e * self.out..(e + 1) * self.out]);
        GpuWeight { words: view, code: self.code, out: self.out, inp: self.inp }
    }

    /// Put `w` in slot `slot`, over the expert there: written where the
    /// blocks are, so everything that reads the bank (its members, a recorded
    /// step) reads the new one. The write is done once what this returns has
    /// been waited for; hold it until then.
    ///
    /// # Errors
    /// `w` is not of the bank's kind and shape.
    pub(crate) fn replace<W: AsRef<KQuantWeight> + Send + Sync + 'static>(&self, slot: usize, w: Arc<W>, device: &Device) -> Result<Tensor<1>, String> {
        let f = W::as_ref(&w);
        let (kind, out, inp, row) = (f.kind, f.out, f.inp, row_words(f));
        if (code(kind), out, inp) != (self.code, self.out, self.inp) || (slot + 1) * self.out > self.words.dims()[0] {
            return Err("not of this bank's kind and shape".into());
        }
        let data = TensorData::from_bytes(Laid::bytes(vec![w]), [out * row], DType::U32);
        let new = Tensor::<1, Int>::from_data(data, (device, DType::U32)).reshape([out, row]);
        Ok(write_rows(&self.words, new, slot * self.out))
    }

    /// Device bytes held.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let [r, c] = self.words.dims();
        (r * c * 4) as u64
    }

    /// [`GpuWeight::parts`] of the stack: the widths are one weight's.
    pub(super) fn parts(&self) -> (Tensor<2, Int>, u32, usize, usize) {
        (self.words.clone(), self.code, self.out, self.inp)
    }

    /// Rows per expert.
    #[must_use]
    pub const fn out(&self) -> usize {
        self.out
    }
}

/// Write the rows `new` (u32) over `into`'s from row `at` on, in its own
/// buffer whoever else holds it: for data nothing may be reading then. Done
/// once the returned scalar has been waited for.
pub(crate) fn write_rows(into: &Tensor<2, Int>, new: Tensor<2, Int>, at: usize) -> Tensor<1> {
    debug_assert!(new.dims()[1] == into.dims()[1] && at + new.dims()[0] <= into.dims()[0]);
    Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_write_rows(into.clone().into_dispatch(), new.into_dispatch(), at))
}

/// Router logits `[t, e]` → device routing `[t, 2k]` (weights, then ids as
/// f32): `score`, top-k by the scores with `bias` added for the choice
/// alone, and the weights `shares` says, in one kernel.
#[must_use]
pub fn moe_route(logits: Tensor<2>, k: usize, shares: super::Shares, score: super::Score, bias: Option<Tensor<1>>) -> Tensor<2> {
    let l = logits.cast(burn::tensor::FloatDType::F32);
    // Without a bias the logits stand in for it, unread: making a tensor to
    // say nothing would cost a launch's worth of bookkeeping a layer.
    let (b, biased) = match bias {
        Some(b) => (b.to_device(&l.device()).cast(burn::tensor::FloatDType::F32), 1),
        None => (l.clone().reshape([l.dims()[0] * l.dims()[1]]), 0),
    };
    Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_moe_route(l.into_dispatch(), b.into_dispatch(), k, shares.code(), score.code(), biased))
}

/// Do the grouped kernels ([`moe_swiglu`], [`super::moe_tiles_gpu`],
/// [`super::framed_gpu::experts`]) have this activation on the gate?
#[must_use]
pub const fn gates(act: crate::nn::Activation) -> bool {
    matches!(act, crate::nn::Activation::Silu | crate::nn::Activation::GeluTanh)
}

/// The routed `SwiGLU` experts of `x [t, in]` → `[t, out]` over device
/// `route` (from [`moe_route`]): grouped gate+up, grouped down with the
/// weighted combine fused. Three launches, no host sync. `None` on a shape
/// mismatch, or an activation without a kernel ([`gates`]).
#[must_use]
pub fn moe_swiglu(gate: &GpuBank, up: &GpuBank, down: &GpuBank, act: crate::nn::Activation, x: Tensor<2>, route: &Tensor<2>, k: usize) -> Option<Tensor<2>> {
    if (gate.out, gate.inp) != (up.out, up.inp) || down.inp != gate.out || x.dims()[1] != gate.inp {
        return None;
    }
    let gated = match act {
        crate::nn::Activation::Silu => 3,
        crate::nn::Activation::GeluTanh => 6,
        _ => return None,
    };
    let x = x.cast(burn::tensor::FloatDType::F32);
    let act = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_moe_gemv(
        x.into_dispatch(),
        gate.words.clone().into_dispatch(),
        up.words.clone().into_dispatch(),
        route.clone().into_dispatch(),
        gate.code | (up.code << 4),
        gate.out,
        k,
        gated,
    ));
    Some(Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_moe_gemv(
        act.into_dispatch(),
        down.words.clone().into_dispatch(),
        down.words.clone().into_dispatch(),
        route.clone().into_dispatch(),
        down.code | (down.code << 4),
        down.out,
        k,
        4,
    )))
}

/// `m.forward(x)` for an RMS norm, over blocks of rows in parallel on the host
/// ([`crate::flex::elementwise::rms_norm`]) and one kernel on a CUDA f32 device
/// (same math: `x / sqrt(mean(x²) + eps) · gamma` in f32); burn's module
/// elsewhere.
#[must_use]
pub fn rms_norm<const D: usize>(m: &burn::nn::RmsNorm, x: Tensor<D>) -> Tensor<D> {
    let device = x.device();
    if !crate::nn::refarith::enabled()
        && let Some(y) = crate::flex::elementwise::rms_norm(m, &x)
    {
        return y;
    }
    if !supported(&device) || x.dtype() != DType::F32 || crate::nn::refarith::enabled() {
        return m.forward(x);
    }
    let dims = x.dims();
    let d = dims[D - 1];
    let rows: usize = dims[..D - 1].iter().product();
    let gamma = m.gamma.val();
    if gamma.dtype() != DType::F32 {
        return m.forward(x);
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::fused_rms_norm(
        x.reshape([rows, d]).into_dispatch(),
        gamma.into_dispatch(),
        m.epsilon as f32,
    ));
    y.reshape(dims)
}

/// The half-precision arm divides activations by this and multiplies the
/// weights by it: the products are the same, and rows of a few million
/// (a GELU gate's output reaches past f16's 65504) stay finite. A power
/// of two rounds nothing.
pub(super) const HALF_RANGE: f32 = 64.0;

#[backend_extension(
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
/// The native k-quant ops. `w` is the [`GpuWeight`] word tensor (u32),
/// `code` its kind ([`code`]).
pub trait KQuantGpuOps: Backend {
    /// `x [m, in]` f32 → `[m, out]` f32.
    fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self>;
    /// [`Self::kq_gemv`] `+ bias` (`[out]` f32) in the same kernel.
    fn kq_gemv_bias(x: FloatTensor<Self>, w: IntTensor<Self>, bias: FloatTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self>;
    /// `act(x · gate) ⊙ (x · up)` in one kernel; `codes` = gate | up << 4 |
    /// act << 8, act 0 silu and 1 GELU's tanh form.
    fn kq_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, codes: u32, n_out: usize) -> FloatTensor<Self>;
    /// [`GpuWeight::gemv3`]: `codes` = a | b << 4 | c << 8, bit `i` of `has`
    /// whether weight `i` has a bias, `outs` the three output widths.
    #[allow(clippy::too_many_arguments)]
    fn kq_gemv3(
        x: FloatTensor<Self>,
        a: IntTensor<Self>,
        b: IntTensor<Self>,
        c: IntTensor<Self>,
        ba: FloatTensor<Self>,
        bb: FloatTensor<Self>,
        bc: FloatTensor<Self>,
        codes: u32,
        has: u32,
        outs: [usize; 3],
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    /// Row-wise RMS norm `x / sqrt(mean(x²) + eps) · gamma` of `x [r, d]`
    /// in one kernel (burn's `RmsNorm` is five). Lives here for the shared
    /// stream plumbing; it reads no k-quant weight.
    fn fused_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> FloatTensor<Self>;
    /// Rows `ids [n]` i32 of the weight: `[n, in]` f32.
    fn kq_rows(w: IntTensor<Self>, ids: IntTensor<Self>, code: u32, inp: usize) -> FloatTensor<Self>;
    /// `[out, in]` f32.
    fn kq_dequant(w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self>;
    /// `into`'s rows from `at` on become `new` (both u32), in place. `[1]`,
    /// so that there is something to wait for.
    fn kq_write_rows(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self>;
    /// Router logits `[t, e]` → `[t, 2k]`: per row the top-k weights
    /// ([`super::Shares::code`]) of the [`super::Score::code`] scores, the
    /// choice by those with `bias [e]` added when `biased`, then the k
    /// expert ids as f32 (exact below 2^24). One plane per row, nothing
    /// leaves the device (llama.cpp's fused `topk_moe`).
    #[allow(clippy::too_many_arguments)]
    fn kq_moe_route(logits: FloatTensor<Self>, bias: FloatTensor<Self>, k: usize, norm: u32, score: u32, biased: u32) -> FloatTensor<Self>;
    /// Grouped GEMV over an expert bank (`w`/`w2` = every expert's blocks
    /// stacked, `[e·out, words]`) indexed by `route`'s device ids.
    /// `epi` 3: `x [t, in]` → `[t·k, out]`, slot `(i, s)` =
    /// `silu(x_i · gate_id) ⊙ (x_i · up_id)`, 6 the same with GELU's tanh
    /// form; `epi` 4: `x [t·k, in]` →
    /// `[t, out]`, `Σ_s weight_s · (x_(i,s) · down_id)` (the weighted
    /// combine fused, fixed slot order).
    #[allow(clippy::too_many_arguments)]
    fn kq_moe_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, w2: IntTensor<Self>, route: FloatTensor<Self>, codes: u32, n_out: usize, k: usize, epi: u32) -> FloatTensor<Self>;
    /// `x [m, inp] · wᵀ` → `[m, n_out]` f32 on the tensor cores: the
    /// weight times [`HALF_RANGE`] decoded to an f16 transient, `x` (over the
    /// same) rounded to f16, products accumulated and written in f32.
    fn kq_matmul_half(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self>;
}

pub(super) mod cube_impl {
    use crate::nn::GELU_TANH;
    use super::{HALF_RANGE, KQuantGpuOps, block_values, block_words};
    use crate::nn::launch::{self, Like};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, ops::numeric::empty_device, tensor::CubeTensor};
    use cubecl::prelude::*;

    /// Byte `i` of `w` as u32.
    #[cube]
    fn byte(w: u32, i: u32) -> u32 {
        (w >> (i * 8)) & 0xFF
    }

    /// Four whole numbers of a block of 32 under one scale, values `4t..4t +
    /// 4`, as i8 in a word: how `Q8_0` has them, and `Q4_0` and `Q5_0` packed.
    #[cube]
    pub(in crate::nn) fn flat(w: &Tensor<u32>, blk: usize, t: usize, #[comptime] code: u32) -> u32 {
        if comptime!(code == 3 || code == 6) {
            w[blk + 1 + t]
        } else if comptime!(code == 10) {
            // Unified 2-bit ternary: 4 two-bit codes in byte `t % 4` of word `1 + t / 4`,
            // each decoding `(code - 1)` as a signed i8 byte (`(c + 255) & 0xFF`).
            let b = byte(w[blk + 1 + t / 4], u32::cast_from(t % 4));
            let c0 = ((b & 3u32) + 255u32) & 0xFFu32;
            let c1 = (((b >> 2u32) & 3u32) + 255u32) & 0xFFu32;
            let c2 = (((b >> 4u32) & 3u32) + 255u32) & 0xFFu32;
            let c3 = (((b >> 6u32) & 3u32) + 255u32) & 0xFFu32;
            c0 | (c1 << 8u32) | (c2 << 16u32) | (c3 << 24u32)
        } else {
            // Low nibbles are values 0..16, high ones 16..32.
            let half = u32::cast_from(t / 4 * 4);
            if comptime!(code == 4) {
                // Less 8, and its sign to the byte's top.
                let v = ((w[blk + 1 + t % 4] >> half) & 0x0F0F_0F0F) ^ 0x0808_0808;
                v | ((v & 0x0808_0808) * 0x1E)
            } else {
                let bits = (w[blk + 1] >> u32::cast_from(4 * t)) & 0xF;
                let high = (bits * 0x0020_4081) & 0x0101_0101;
                let v = (((w[blk + 2 + t % 4] >> half) & 0x0F0F_0F0F) | (high << 4)) ^ 0x1010_1010;
                v | ((v & 0x1010_1010) * 0x0E)
            }
        }
    }

    /// Lane `t`'s values of the block at word `blk`: `vals[i]` belongs at
    /// `pos[i]` within the block. 8 values for the 256-blocks (lane in
    /// 0..32), 4 for Q8_0 (lane in 0..8).
    #[cube]
    pub(in crate::nn) fn decode(w: &Tensor<u32>, blk: usize, t: usize, vals: &mut Array<f32>, pos: &mut Array<usize>, #[comptime] code: u32) {
        if comptime!(code == 0 || code == 1) {
            let d = f32::reinterpret(w[blk]);
            let dmin = f32::reinterpret(w[blk + 1]);
            let j = t / 8;
            let l0 = (t % 8) * 4;
            let s_lo = 2 * j;
            let s_hi = s_lo + 1;
            let sc_lo = f32::cast_from(byte(w[blk + 2 + s_lo / 4], u32::cast_from(s_lo % 4)));
            let sc_hi = f32::cast_from(byte(w[blk + 2 + s_hi / 4], u32::cast_from(s_hi % 4)));
            let mn_lo = f32::cast_from(byte(w[blk + 4 + s_lo / 4], u32::cast_from(s_lo % 4)));
            let mn_hi = f32::cast_from(byte(w[blk + 4 + s_hi / 4], u32::cast_from(s_hi % 4)));
            let d_lo = d * sc_lo;
            let d_hi = d * sc_hi;
            let m_lo = dmin * mn_lo;
            let m_hi = dmin * mn_hi;
            let qs = if comptime!(code == 0) { w[blk + 6 + t] } else { w[blk + 14 + t] };
            let mut qh = 0u32;
            if comptime!(code == 1) {
                qh = w[blk + 6 + t % 8];
            }
            #[unroll]
            for i in 0..4u32 {
                let b = byte(qs, i);
                let mut lo = b & 0xF;
                let mut hi = b >> 4;
                if comptime!(code == 1) {
                    let h = byte(qh, i);
                    let sj = u32::cast_from(2 * j);
                    lo += ((h >> sj) & 1) << 4;
                    hi += ((h >> (sj + 1)) & 1) << 4;
                }
                let ii = usize::cast_from(i);
                vals[ii] = d_lo * f32::cast_from(lo) - m_lo;
                pos[ii] = 64 * j + l0 + ii;
                vals[ii + 4] = d_hi * f32::cast_from(hi) - m_hi;
                pos[ii + 4] = 64 * j + 32 + l0 + ii;
            }
        } else if comptime!(code == 2) {
            let d = f32::reinterpret(w[blk]);
            let n = t / 16;
            let u = t % 16;
            let half = u / 8;
            let l0 = (u % 8) * 4;
            let ql = w[blk + 21 + n * 16 + half * 8 + u % 8];
            let qh = w[blk + 5 + n * 8 + u % 8];
            let is = (u % 8) / 4;
            let sa = 8 * n + is + 2 * half;
            let sb = sa + 4;
            let mut ra = i32::cast_from(byte(w[blk + 1 + sa / 4], u32::cast_from(sa % 4)));
            let mut rb = i32::cast_from(byte(w[blk + 1 + sb / 4], u32::cast_from(sb % 4)));
            if ra >= 128 {
                ra -= 256;
            }
            if rb >= 128 {
                rb -= 256;
            }
            let da = d * f32::cast_from(ra);
            let db = d * f32::cast_from(rb);
            let sh_a = u32::cast_from(2 * half);
            #[unroll]
            for i in 0..4u32 {
                let b = byte(ql, i);
                let h = byte(qh, i);
                let qa = i32::cast_from((b & 0xF) | (((h >> sh_a) & 3) << 4)) - 32;
                let qb = i32::cast_from((b >> 4) | (((h >> (sh_a + 4)) & 3) << 4)) - 32;
                let ii = usize::cast_from(i);
                let p = 128 * n + 32 * half + l0 + ii;
                vals[ii] = da * f32::cast_from(qa);
                pos[ii] = p;
                vals[ii + 4] = db * f32::cast_from(qb);
                pos[ii + 4] = p + 64;
            }
        } else {
            let d = f32::reinterpret(w[blk]);
            let q = flat(w, blk, t, code);
            #[unroll]
            for i in 0..4u32 {
                let mut v = i32::cast_from(byte(q, i));
                if v >= 128 {
                    v -= 256;
                }
                let ii = usize::cast_from(i);
                vals[ii] = d * f32::cast_from(v);
                pos[ii] = 4 * t + ii;
            }
        }
    }

    /// Plane `row`'s dot product of `x` row `m` with weight `w` row `row`
    /// (this lane's share; the caller plane-sums). `x` is read `N` floats
    /// per load: every decoded run of 4 values is contiguous and 4-aligned,
    /// so `N = 4` turns 4 scalar loads into one vector load (raced by
    /// [`rows_for`]).
    #[cube]
    fn row_dot<N: Size>(w: &Tensor<u32>, x: &Tensor<Vector<f32, N>>, row: usize, xrow: usize, #[comptime] code: u32, #[comptime] unroll: u32) -> f32 {
        let lane = usize::cast_from(UNIT_POS_X);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code >= 3 { 4usize } else { 8usize });
        let vs = N::value();
        // Lanes per block, blocks per plane step.
        let lpb = comptime!(if code >= 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if code >= 3 { 8usize } else { 32usize });
        let step = comptime!(bps * unroll as usize);
        let nb = x.shape(1) / bv;
        let mut acc = 0.0f32;
        let t = lane % lpb;
        // Rows may be pitched (the allocator pads them).
        let row_w = row * w.stride(0);
        let un = comptime!(unroll as usize);
        let mut b = lane / lpb;
        // `unroll` blocks per step, every load of the step (weights and `x`)
        // before the first multiply and no branch between them, so all of
        // them are in flight at once: a GEMV with few rows has few planes,
        // and waits on memory one step at a time.
        while b + (un - 1) * bps < nb {
            let mut vals = Array::<f32>::new(comptime!(nv * unroll as usize));
            let mut xs = Array::<f32>::new(comptime!(nv * unroll as usize));
            #[unroll]
            for u in 0..un {
                let bb = b + u * bps;
                let mut v = Array::<f32>::new(nv);
                let mut pos = Array::<usize>::new(nv);
                decode(w, row_w + bb * bw, t, &mut v, &mut pos, code);
                let xb = xrow + bb * bv;
                #[unroll]
                for g in 0..comptime!(nv / 4) {
                    let base = xb + pos[4 * g];
                    if comptime!(vs == 4) {
                        let xv = x[base / 4];
                        #[unroll]
                        for i in 0..4usize {
                            xs[u * nv + 4 * g + i] = xv.extract(i);
                        }
                    } else {
                        #[unroll]
                        for i in 0..4usize {
                            xs[u * nv + 4 * g + i] = x[base + i].extract(0usize);
                        }
                    }
                }
                #[unroll]
                for i in 0..nv {
                    vals[u * nv + i] = v[i];
                }
            }
            #[unroll]
            for i in 0..comptime!(nv * unroll as usize) {
                acc += vals[i] * xs[i];
            }
            b += step;
        }
        // The blocks a whole step no longer covers, one at a time.
        while b < nb {
            let mut vals = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            decode(w, row_w + b * bw, t, &mut vals, &mut pos, code);
            let xb = xrow + b * bv;
            #[unroll]
            for g in 0..comptime!(nv / 4) {
                let base = xb + pos[4 * g];
                if comptime!(vs == 4) {
                    let xv = x[base / 4];
                    #[unroll]
                    for i in 0..4usize {
                        acc += vals[4 * g + i] * xv.extract(i);
                    }
                } else {
                    #[unroll]
                    for i in 0..4usize {
                        acc += vals[4 * g + i] * x[base + i].extract(0usize);
                    }
                }
            }
            b += bps;
        }
        acc
    }

    /// `out[m, row] = epi(Σ_k x[m, k] · w[row, k])`: one plane per row
    /// (`UNIT_POS_Y` within the workgroup), `CUBE_POS_Y` the row of `x`.
    /// `epi` 0: plain; 1: `+ aux[row]` (a bias); 2: SwiGLU,
    /// `silu(x·w) · (x·w2)` (gate and up in one pass over `x`); 5: the same
    /// with GELU's tanh form.
    #[cube(launch_unchecked)]
    fn kq_gemv_kernel<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        aux: &Tensor<f32>,
        x: &Tensor<Vector<f32, N>>,
        out: &mut Tensor<f32>,
        #[comptime] code: u32,
        #[comptime] code2: u32,
        #[comptime] epi: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let n_out = out.shape(1);
        let lane = usize::cast_from(UNIT_POS_X);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        let m = usize::cast_from(CUBE_POS_Y);
        let xrow = m * x.stride(0);
        let mut acc = 0.0f32;
        let mut acc2 = 0.0f32;
        if row < n_out {
            acc = row_dot::<N>(w, x, row, xrow, code, unroll);
            if comptime!(epi == 2 || epi == 5) {
                acc2 = row_dot::<N>(w2, x, row, xrow, code2, unroll);
            }
        }
        let total = plane_sum(acc);
        let mut total2 = 0.0f32;
        if comptime!(epi == 2 || epi == 5) {
            total2 = plane_sum(acc2);
        }
        let out_row = m * out.stride(0);
        if row < n_out && lane == 0 {
            let mut y = total;
            if comptime!(epi == 1) {
                y += aux[row];
            }
            if comptime!(epi == 2) {
                y = total / (1.0f32 + f32::exp(-total)) * total2;
            }
            if comptime!(epi == 5) {
                let inner = (total + total * total * total * 0.044_715f32) * GELU_TANH;
                y = 0.5f32 * total * (1.0f32 + f32::tanh(inner)) * total2;
            }
            out[out_row + row] = y;
        }
    }

    /// [`KQuantGpuOps::kq_moe_route`]: one plane per router row.
    #[cube(launch_unchecked)]
    fn moe_route_kernel(logits: &Tensor<f32>, bias: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] ne: u32, #[comptime] k: u32, #[comptime] norm: u32, #[comptime] score: u32, #[comptime] biased: u32) {
        let r = usize::cast_from(CUBE_POS_X);
        let lane = usize::cast_from(UNIT_POS_X);
        let ne_u = comptime!(ne as usize);
        let kk = comptime!(k as usize);
        let lr = r * logits.stride(0);
        // Each lane owns experts lane, lane + 32, …: it alone reads and
        // writes them, so the plane needs no barrier.
        let mut p = Shared::<[f32]>::new_slice(comptime!(ne as usize));
        let mut m = f32::new(-3.0e38);
        let mut i = lane;
        while i < ne_u {
            let v = logits[lr + i];
            p[i] = v;
            m = f32::max(m, v);
            i += 32;
        }
        if comptime!(score == 0) {
            let mx = plane_max(m);
            let mut sum = 0.0f32;
            let mut i = lane;
            while i < ne_u {
                let e = f32::exp(p[i] - mx);
                p[i] = e;
                sum += e;
                i += 32;
            }
            let tot = plane_sum(sum);
            let mut i = lane;
            while i < ne_u {
                p[i] = p[i] / tot;
                i += 32;
            }
        } else {
            // Each on its own; a very negative logit overflows the
            // exponential to a score of nothing, as on the host.
            let mut i = lane;
            while i < ne_u {
                p[i] = 1.0f32 / (1.0f32 + f32::exp(-p[i]));
                i += 32;
            }
        }
        let orow = r * out.stride(0);
        let mut wsum = 0.0f32;
        let mut picked = Array::<f32>::new(comptime!(k as usize));
        #[unroll]
        for j in 0..kk {
            // Lane-local best (lowest index on ties), then the plane's. The
            // bias is for the choice alone: the weight is the bare score.
            let mut bv = f32::new(-2.0);
            if comptime!(biased == 1) {
                // A biased score can sit below any bound the bare ones have.
                bv = f32::new(-3.0e38);
            }
            let mut bi = 0usize;
            let mut i = lane;
            while i < ne_u {
                let mut key = p[i];
                if comptime!(biased == 1) {
                    key += bias[i];
                }
                if key > bv {
                    bv = key;
                    bi = i;
                }
                i += 32;
            }
            let best = plane_max(bv);
            let cand = select(bv == best, u32::cast_from(bi), 0xFFFF_FFFFu32);
            let win = plane_min(cand);
            let wi = usize::cast_from(win);
            if comptime!(biased == 1) {
                picked[j] = plane_max(select(lane == wi % 32, p[wi], f32::new(-3.0e38)));
            } else {
                picked[j] = best;
            }
            if lane == wi % 32 {
                // Out of the choice for good, bias or none.
                p[wi] = if comptime!(biased == 1) { f32::new(-3.0e38) } else { f32::new(-1.0) };
            }
            wsum += picked[j];
            if lane == 0 {
                out[orow + kk + j] = f32::cast_from(win);
            }
        }
        if lane == 0 {
            #[unroll]
            for j in 0..kk {
                let mut v = picked[j];
                if comptime!(norm == 1) {
                    v /= wsum;
                }
                if comptime!(norm == 2) {
                    v = 1.0f32;
                }
                out[orow + j] = v;
            }
        }
    }

    /// [`KQuantGpuOps::kq_moe_gemv`]: one plane per output row,
    /// `CUBE_POS_Y` the (token, slot) for `epi` 3 and 6 or the token for `epi` 4. A
    /// choice made over NaNs is no expert: `last` is the bank's last.
    #[cube(launch_unchecked)]
    fn kq_moe_kernel<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        route: &Tensor<f32>,
        x: &Tensor<Vector<f32, N>>,
        out: &mut Tensor<f32>,
        last: u32,
        #[comptime] code: u32,
        #[comptime] code2: u32,
        #[comptime] epi: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
        #[comptime] k: u32,
    ) {
        let n_out = out.shape(1);
        let lane = usize::cast_from(UNIT_POS_X);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        let cy = usize::cast_from(CUBE_POS_Y);
        let kk = comptime!(k as usize);
        if comptime!(epi != 4) {
            let token = cy / kk;
            let slot = cy % kk;
            let id = usize::cast_from(u32::min(u32::cast_from(route[token * route.stride(0) + kk + slot]), last));
            let xrow = token * x.stride(0);
            let mut acc = 0.0f32;
            let mut acc2 = 0.0f32;
            if row < n_out {
                acc = row_dot::<N>(w, x, id * n_out + row, xrow, code, unroll);
                acc2 = row_dot::<N>(w2, x, id * n_out + row, xrow, code2, unroll);
            }
            let g = plane_sum(acc);
            let u = plane_sum(acc2);
            let os = out.stride(0);
            if row < n_out && lane == 0 {
                let mut a = 0.0f32;
                if comptime!(epi == 6) {
                    a = 0.5f32 * g * (1.0f32 + f32::tanh((g + g * g * g * 0.044_715f32) * GELU_TANH));
                } else {
                    a = g / (1.0f32 + f32::exp(-g));
                }
                out[cy * os + row] = a * u;
            }
        } else {
            let rr = cy * route.stride(0);
            let mut total = 0.0f32;
            #[unroll]
            for s in 0..kk {
                let id = usize::cast_from(u32::min(u32::cast_from(route[rr + kk + s]), last));
                let wt = route[rr + s];
                let mut acc = 0.0f32;
                if row < n_out {
                    acc = row_dot::<N>(w, x, id * n_out + row, (cy * kk + s) * x.stride(0), code, unroll);
                }
                total += wt * plane_sum(acc);
            }
            let os = out.stride(0);
            if row < n_out && lane == 0 {
                out[cy * os + row] = total;
            }
        }
    }

    /// Three GEMVs over one `x` at once: rows `0..na` are `a`'s, the next
    /// `b`'s, the rest `c`'s, one plane each as in [`kq_gemv_kernel`].
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn kq_gemv3_kernel<N: Size>(
        a: &Tensor<u32>,
        b: &Tensor<u32>,
        c: &Tensor<u32>,
        ba: &Tensor<f32>,
        bb: &Tensor<f32>,
        bc: &Tensor<f32>,
        x: &Tensor<Vector<f32, N>>,
        oa: &mut Tensor<f32>,
        ob: &mut Tensor<f32>,
        oc: &mut Tensor<f32>,
        #[comptime] codes: [u32; 3],
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let (na, nb, nc) = (oa.shape(1), ob.shape(1), oc.shape(1));
        let lane = usize::cast_from(UNIT_POS_X);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        if row < na {
            let mut y = plane_sum(row_dot::<N>(a, x, row, 0usize, comptime!(codes[0]), unroll));
            if comptime!(has & 1 != 0) {
                y += ba[row];
            }
            if lane == 0 {
                oa[row] = y;
            }
        } else if row < na + nb {
            let row = row - na;
            let mut y = plane_sum(row_dot::<N>(b, x, row, 0usize, comptime!(codes[1]), unroll));
            if comptime!(has & 2 != 0) {
                y += bb[row];
            }
            if lane == 0 {
                ob[row] = y;
            }
        } else if row < na + nb + nc {
            let row = row - na - nb;
            let mut y = plane_sum(row_dot::<N>(c, x, row, 0usize, comptime!(codes[2]), unroll));
            if comptime!(has & 4 != 0) {
                y += bc[row];
            }
            if lane == 0 {
                oc[row] = y;
            }
        }
    }

    /// One workgroup (256 units, 8 planes) per row of `x`.
    #[cube(launch_unchecked)]
    fn rms_norm_kernel(x: &Tensor<f32>, gamma: &Tensor<f32>, out: &mut Tensor<f32>, eps: f32, d: u32, pitch: u32) {
        // Sizes as arguments: a shape is read from the card's memory, one
        // more wait before the first load.
        let d = usize::cast_from(d);
        let r = usize::cast_from(CUBE_POS_X);
        let u = usize::cast_from(UNIT_POS_X);
        let xr = r * d;
        let or = r * usize::cast_from(pitch);
        let mut acc = 0.0f32;
        let mut i = u;
        while i < d {
            let v = x[xr + i];
            acc += v * v;
            i += 256;
        }
        let part = plane_sum(acc);
        let mut sums = Shared::<[f32]>::new_slice(8usize);
        if u % 32 == 0 {
            sums[u / 32] = part;
        }
        sync_cube();
        let mut total = 0.0f32;
        #[unroll]
        for p in 0..8usize {
            total += sums[p];
        }
        let rms = f32::sqrt(total / f32::cast_from(d) + eps);
        let mut j = u;
        while j < d {
            out[or + j] = x[xr + j] / rms * gamma[j];
            j += 256;
        }
    }

    /// `out [out, in]` f32: one unit per (row, block, lane).
    #[cube(launch)]
    fn kq_dequant_kernel(w: &Tensor<u32>, out: &mut Tensor<f32>, #[comptime] code: u32) {
        let k_len = out.shape(1);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code >= 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code >= 3 { 8usize } else { 32usize });
        let nb = k_len / bv;
        let pitch = out.stride(0);
        let id = ABSOLUTE_POS;
        let t = id % lpb;
        let blk = id / lpb;
        if blk < out.shape(0) * nb {
            let row = blk / nb;
            let b = blk % nb;
            let mut vals = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            decode(w, row * w.stride(0) + b * bw, t, &mut vals, &mut pos, code);
            let base = row * pitch + b * bv;
            #[unroll]
            for i in 0..nv {
                out[base + pos[i]] = vals[i];
            }
        }
    }

    /// [`KQuantGpuOps::kq_write_rows`]: one unit per word.
    #[cube(launch)]
    fn write_rows_kernel(into: &mut Tensor<u32>, new: &Tensor<u32>, done: &mut Tensor<f32>, at: u32) {
        let cols = new.shape(1);
        let i = ABSOLUTE_POS;
        if i < new.shape(0) * cols {
            let (r, c) = (i / cols, i % cols);
            let to = (usize::cast_from(at) + r) * into.stride(0) + c;
            into[to] = new[r * new.stride(0) + c];
        }
        if i == 0 {
            done[0] = 1.0f32;
        }
    }

    /// `out[i] = weight row ids[i]`, f32: one unit per (i, block, lane).
    #[cube(launch)]
    fn kq_rows_kernel(w: &Tensor<u32>, ids: &Tensor<i32>, out: &mut Tensor<f32>, #[comptime] code: u32) {
        let k_len = out.shape(1);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code >= 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code >= 3 { 8usize } else { 32usize });
        let nb = k_len / bv;
        let unit = ABSOLUTE_POS;
        let t = unit % lpb;
        let blk = unit / lpb;
        if blk < out.shape(0) * nb {
            let i = blk / nb;
            let b = blk % nb;
            // A NaN row's argmax is an id past the table, and a captured step
            // feeds it straight back: read the last row, not foreign memory
            // (the driver reports the id itself).
            let id = usize::cast_from(ids[i]);
            let last = w.shape(0) - 1;
            let row = select(id < last, id, last);
            let mut vals = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            decode(w, row * w.stride(0) + b * bw, t, &mut vals, &mut pos, code);
            let base = i * out.stride(0) + b * bv;
            #[unroll]
            for v in 0..nv {
                out[base + pos[v]] = vals[v];
            }
        }
    }

    /// [`kq_dequant_kernel`] writing f16 times [`HALF_RANGE`] (the
    /// half-precision prefill arm's weight transient).
    #[cube(launch)]
    fn kq_dequant_half_kernel(w: &Tensor<u32>, out: &mut Tensor<half::f16>, #[comptime] code: u32) {
        let k_len = out.shape(1);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code >= 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code >= 3 { 8usize } else { 32usize });
        let nb = k_len / bv;
        let pitch = out.stride(0);
        let id = ABSOLUTE_POS;
        let t = id % lpb;
        let blk = id / lpb;
        if blk < out.shape(0) * nb {
            let row = blk / nb;
            let b = blk % nb;
            let mut vals = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            decode(w, row * w.stride(0) + b * bw, t, &mut vals, &mut pos, code);
            let base = row * pitch + b * bv;
            #[unroll]
            for i in 0..nv {
                out[base + pos[i]] = half::f16::cast_from(vals[i] * HALF_RANGE);
            }
        }
    }

    /// Launch config packing: rows per workgroup in bits 0..8, blocks per
    /// lane step in bits 8..16, and [`CFG_VEC4`] for 4-wide `x` loads.
    const CFG_ROWS_MASK: u32 = 0xff;
    const CFG_UNROLL_SHIFT: u32 = 8;
    const CFG_VEC4: u32 = 1 << 16;

    fn cfg_rows(c: u32) -> u32 {
        c & CFG_ROWS_MASK
    }
    fn cfg_unroll(c: u32) -> u32 {
        ((c >> CFG_UNROLL_SHIFT) & 0xff).max(1)
    }
    fn cfg_vec4(c: u32) -> bool {
        c & CFG_VEC4 != 0
    }

    /// Tests force one launch config (bypassing the race and its cache) so
    /// the scalar and vector paths are both exercised deterministically.
    #[cfg(test)]
    pub(super) static FORCE_CONFIG: std::sync::Mutex<Option<u32>> = std::sync::Mutex::new(None);

    /// Launch shape: rows (planes) per workgroup in the low byte, blocks per
    /// lane step above it. Raced once per (device, shape, kinds, epilogue)
    /// and machine ([`launch`]). `run` launches on the caller's buffers;
    /// `later` makes a run on buffers of its own.
    fn rows_for<R: CubeRuntime>(client: &ComputeClient<R>, key: (String, usize, usize, u32, u32), run: &dyn Fn(u32), later: impl FnOnce() -> (u64, MakeRun)) -> u32 {
        #[cfg(test)]
        if let Some(c) = *FORCE_CONFIG.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return c;
        }
        let (device, n_out, k_len, kinds, many) = key;
        let shape = launch::Shape { kernel: "kq-gemv-v4", device, dims: [n_out, k_len, kinds as usize, many as usize, 0, 0, 0, 0] };
        let race = move |client: &ComputeClient<R>, t: &launch::Timer<'_>, run: &dyn Fn(u32)| {
            let configs = [1u32, 2, 4, 8].into_iter().flat_map(|r| [1u32, 2, 4].map(|u| r | (u << CFG_UNROLL_SHIFT))).flat_map(|c| [c, c | CFG_VEC4]);
            let best = t.fastest_queued(client, configs.map(|c| [c, 0, 0]), &|c| run(c[0]))?;
            let c = best.0[0];
            eprintln!(
                "[mummu] k-quant gemv [{k_len} x {n_out}] kinds {kinds:#x}: {} rows/workgroup x {} blocks/step, x{} loads at {:.3} ms",
                cfg_rows(c),
                cfg_unroll(c),
                if cfg_vec4(c) { 4 } else { 1 },
                best.1
            );
            Some(best)
        };
        // Within a tenth of the best on most shapes raced so far.
        let default = [4 | (2 << CFG_UNROLL_SHIFT) | CFG_VEC4, 0, 0];
        let (c, _) = launch::pick(&shape, || default, &|t| race(client, t, run), || {
            let (bytes, make) = later();
            let client = client.clone();
            launch::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
        });
        c[0]
    }

    /// Allocates a launch's buffers and returns the launch over them.
    type MakeRun = Box<dyn Fn() -> Box<dyn Fn(u32)> + Send>;

    /// The kernels here run without bounds checks, a `min` on 64 bits before
    /// every load. Holds a launch's tensors against what it reads of them:
    /// `rows` of `w` in blocks of `code` over rows of `x`.
    fn check<R: CubeRuntime>(w: &CubeTensor<R>, code: u32, rows: usize, x: &CubeTensor<R>) {
        let [m, inp] = x.meta.shape().dims::<2>();
        let [have, row] = w.meta.shape().dims::<2>();
        let (blocks, len) = (block_values(code), block_words(code));
        assert!(m == 1 || x.meta.strides()[0] == inp, "x is contiguous");
        assert!(have >= rows && inp % blocks == 0 && row >= inp / blocks * len, "{have} rows of {row} words for {rows} of {inp} values");
    }

    /// `n` values one behind the other.
    fn check_row<R: CubeRuntime>(t: &CubeTensor<R>, n: usize) {
        assert!(t.meta.shape().num_elements() >= n && t.meta.strides().last() == Some(&1), "{:?} for {n} values", t.meta);
    }

    /// One [`kq_gemv_kernel`] launch: `x` contiguous.
    #[allow(clippy::too_many_arguments)]
    fn launch_gemv<R: CubeRuntime>(x: &CubeTensor<R>, w: &CubeTensor<R>, w2: &CubeTensor<R>, aux: &CubeTensor<R>, out: &CubeTensor<R>, codes: (u32, u32), epi: u32, config: u32) {
        let [m, k_len] = x.meta.shape().dims::<2>();
        let n_out = out.meta.shape()[1];
        let (rows, unroll) = (cfg_rows(config), cfg_unroll(config));
        // Vector loads read x[base / 4] where base = row * stride + the
        // start of a decoded 4-run. Every k-quant layout decodes runs
        // of 4 consecutive values starting at a multiple of 4 inside a
        // 32/256-value block, so base is 4-aligned whenever the row
        // stride is; `x` is contiguous, so its row stride is k_len. Fall
        // back to scalar loads otherwise.
        debug_assert_eq!(x.meta.strides()[0], k_len, "x is contiguous");
        let vs = if cfg_vec4(config) && k_len % 4 == 0 && x.meta.strides()[0] % 4 == 0 { 4 } else { 1 };
        let cubes = u32::try_from(n_out.div_ceil(rows as usize)).expect("rows fit u32");
        check(w, codes.0, n_out, x);
        match epi {
            1 => check_row(aux, n_out),
            2 => check(w2, codes.1, n_out, x),
            _ => {}
        }
        // SAFETY: just checked.
        unsafe {
            kq_gemv_kernel::launch_unchecked::<R>(
                &x.client,
                CubeCount::Static(cubes, u32::try_from(m).expect("m fits u32"), 1),
                CubeDim::new_2d(32, rows),
                vs,
                w.clone().into_tensor_arg(),
                w2.clone().into_tensor_arg(),
                aux.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                codes.0,
                codes.1,
                epi,
                rows,
                unroll,
            );
        }
    }

    /// `t` with its values one behind the other. The card starts every row at
    /// a multiple of its alignment, so one row alone counts as spread out
    /// though nothing lies in between: that is said, not copied.
    pub(in crate::nn) fn into_contiguous<R: CubeRuntime>(t: CubeTensor<R>) -> CubeTensor<R> {
        if t.is_contiguous() || t.qparams.is_some() {
            return burn_cubecl::kernel::into_contiguous(t);
        }
        let shape = t.meta.shape().clone();
        let mut behind = 1;
        let dense = (0..shape.num_dims()).rev().all(|d| {
            let fits = shape[d] == 1 || t.meta.strides()[d] == behind;
            behind *= shape[d];
            fits
        });
        if dense { CubeTensor::new_contiguous(t.client, t.device, shape, t.handle, t.dtype) } else { burn_cubecl::kernel::into_contiguous(t) }
    }

    /// One GEMV with epilogue `epi` (see [`kq_gemv_kernel`]); `w2`/`aux`
    /// stand in with `w`/`x` when the epilogue does not read them.
    fn gemv<R: CubeRuntime>(
        x: CubeTensor<R>,
        w: &CubeTensor<R>,
        w2: Option<&CubeTensor<R>>,
        aux: Option<&CubeTensor<R>>,
        codes: (u32, u32),
        epi: u32,
        n_out: usize,
    ) -> CubeTensor<R> {
        let x = into_contiguous(x);
        let [m, k_len] = x.meta.shape().dims::<2>();
        let client = x.client.clone();
        let out = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([m, n_out]));
        let run = |config: u32| launch_gemv(&x, w, w2.unwrap_or(w), aux.unwrap_or(&x), &out, codes, epi, config);
        let key = (format!("{:?}", x.device), n_out, k_len, codes.0 | (codes.1 << 4) | (epi << 8), u32::from(m > 1));
        let later = || {
            let (lx, lw, lo, lw2, laux) = (Like::new(&x), Like::new(w), Like::new(&out), w2.map(Like::new), aux.map(Like::new));
            let bytes = lx.bytes() + lw.bytes() + lo.bytes() + lw2.as_ref().map_or(0, Like::bytes) + laux.as_ref().map_or(0, Like::bytes);
            let make: MakeRun = Box::new(move || {
                let (x, w, out, w2, aux) = (lx.make(), lw.make(), lo.make(), lw2.as_ref().map(Like::make), laux.as_ref().map(Like::make));
                Box::new(move |config| launch_gemv(&x, &w, w2.as_ref().unwrap_or(&w), aux.as_ref().unwrap_or(&x), &out, codes, epi, config))
            });
            (bytes, make)
        };
        run(rows_for(&client, key, &run, later));
        out
    }

    /// One [`kq_gemv3_kernel`] launch: `[a, b, c, ba, bb, bc]`, and their
    /// outputs.
    fn launch_gemv3<R: CubeRuntime>(x: &CubeTensor<R>, w: &[CubeTensor<R>; 6], outs: &[CubeTensor<R>; 3], codes: u32, has: u32, config: u32) {
        let k_len = x.meta.shape()[1];
        let total: usize = outs.iter().map(|o| o.meta.shape()[1]).sum();
        let (rows, unroll) = (cfg_rows(config), cfg_unroll(config));
        // Loads are 4-aligned as in [`launch_gemv`]; row 0 starts at 0.
        let vs = if cfg_vec4(config) && k_len % 4 == 0 { 4 } else { 1 };
        let [a, b, c, ba, bb, bc] = w;
        let [oa, ob, oc] = outs;
        for (i, (w, code)) in [a, b, c].into_iter().zip([codes & 0xF, (codes >> 4) & 0xF, codes >> 8]).enumerate() {
            let n = outs[i].meta.shape()[1];
            check(w, code, n, x);
            if has & (1 << i) != 0 {
                check_row([ba, bb, bc][i], n);
            }
        }
        // SAFETY: just checked.
        unsafe {
            kq_gemv3_kernel::launch_unchecked::<R>(
                &x.client,
                CubeCount::Static(u32::try_from(total.div_ceil(rows as usize)).expect("rows fit u32"), 1, 1),
                CubeDim::new_2d(32, rows),
                vs,
                a.clone().into_tensor_arg(),
                b.clone().into_tensor_arg(),
                c.clone().into_tensor_arg(),
                ba.clone().into_tensor_arg(),
                bb.clone().into_tensor_arg(),
                bc.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                oa.clone().into_tensor_arg(),
                ob.clone().into_tensor_arg(),
                oc.clone().into_tensor_arg(),
                [codes & 0xF, (codes >> 4) & 0xF, codes >> 8],
                has,
                rows,
                unroll,
            );
        }
    }

    /// [`launch_gemv3`] for [`crate::nn::framed_gpu`]: `rows` per workgroup,
    /// `unroll` blocks per step.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::nn) fn launch_heads<R: CubeRuntime>(x: &CubeTensor<R>, w: &[CubeTensor<R>; 6], outs: &[CubeTensor<R>; 3], codes: [u32; 3], has: u32, rows: u32, unroll: u32, vec4: bool) {
        let config = rows | (unroll << CFG_UNROLL_SHIFT) | if vec4 { CFG_VEC4 } else { 0 };
        launch_gemv3(x, w, outs, codes[0] | (codes[1] << 4) | (codes[2] << 8), has, config);
    }

    /// One [`kq_moe_kernel`] launch.
    #[allow(clippy::too_many_arguments)]
    fn launch_moe<R: CubeRuntime>(x: &CubeTensor<R>, w: &CubeTensor<R>, w2: &CubeTensor<R>, route: &CubeTensor<R>, out: &CubeTensor<R>, codes: u32, k: usize, epi: u32, config: u32) {
        let k_len = x.meta.shape()[1];
        let [rows_out, n_out] = out.meta.shape().dims::<2>();
        let (rows, unroll) = (cfg_rows(config), cfg_unroll(config));
        let vs = if cfg_vec4(config) && k_len % 4 == 0 { 4 } else { 1 };
        let cubes = u32::try_from(n_out.div_ceil(rows as usize)).expect("rows fit u32");
        // Every expert's rows; a choice past the last is read as the last.
        let banks = if epi != 4 { &[(w, codes & 0xF), (w2, codes >> 4)][..] } else { &[(w, codes & 0xF)] };
        banks.iter().for_each(|(w, code)| check(w, *code, n_out, x));
        let last = banks.iter().map(|(w, _)| w.meta.shape()[0] / n_out).min().expect("a bank") - 1;
        let [tokens, wide] = route.meta.shape().dims::<2>();
        // `epi` 3 and 6 answer a row per choice from one of `x` per token, 4 the reverse.
        let (routed, xs) = if epi != 4 { (rows_out.div_ceil(k), rows_out.div_ceil(k)) } else { (rows_out, rows_out * k) };
        assert!(wide >= 2 * k && tokens >= routed && x.meta.shape()[0] >= xs, "{:?} for {rows_out} rows of {k} experts", route.meta);
        // SAFETY: just checked.
        unsafe {
            kq_moe_kernel::launch_unchecked::<R>(
                &x.client,
                CubeCount::Static(cubes, u32::try_from(rows_out).expect("rows fit u32"), 1),
                CubeDim::new_2d(32, rows),
                vs,
                w.clone().into_tensor_arg(),
                w2.clone().into_tensor_arg(),
                route.clone().into_tensor_arg(),
                x.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                u32::try_from(last).expect("experts fit u32"),
                codes & 0xF,
                codes >> 4,
                epi,
                rows,
                unroll,
                u32::try_from(k).expect("k fits u32"),
            );
        }
    }

    impl<R: CubeRuntime> KQuantGpuOps for CubeBackend<R> {
        fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self> {
            gemv(x, &w, None, None, (code, code), 0, n_out)
        }

        fn kq_gemv_bias(x: FloatTensor<Self>, w: IntTensor<Self>, bias: FloatTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self> {
            let bias = into_contiguous(bias);
            gemv(x, &w, None, Some(&bias), (code, code), 1, n_out)
        }

        fn kq_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, codes: u32, n_out: usize) -> FloatTensor<Self> {
            gemv(x, &gate, Some(&up), None, (codes & 0xF, codes >> 4 & 0xF), if codes >> 8 == 1 { 5 } else { 2 }, n_out)
        }

        fn kq_gemv3(
            x: FloatTensor<Self>,
            a: IntTensor<Self>,
            b: IntTensor<Self>,
            c: IntTensor<Self>,
            ba: FloatTensor<Self>,
            bb: FloatTensor<Self>,
            bc: FloatTensor<Self>,
            codes: u32,
            has: u32,
            outs: [usize; 3],
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let x = into_contiguous(x);
            let [ba, bb, bc] = [ba, bb, bc].map(into_contiguous);
            let k_len = x.meta.shape()[1];
            let client = x.client.clone();
            let [oa, ob, oc] = outs.map(|n| empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([1, n])));
            let total: usize = outs.iter().sum();
            let (w, outs) = ([a, b, c, ba, bb, bc], [oa, ob, oc]);
            let run = |config: u32| launch_gemv3(&x, &w, &outs, codes, has, config);
            let key = (format!("{:?}", x.device), total, k_len, codes | (has << 12) | (3 << 16), 0);
            let later = || {
                let (lx, lw, lo) = (Like::new(&x), w.each_ref().map(Like::new), outs.each_ref().map(Like::new));
                let bytes = lx.bytes() + lw.iter().chain(&lo).map(Like::bytes).sum::<u64>();
                let make: MakeRun = Box::new(move || {
                    let (x, w, outs) = (lx.make(), lw.each_ref().map(Like::make), lo.each_ref().map(Like::make));
                    Box::new(move |config| launch_gemv3(&x, &w, &outs, codes, has, config))
                });
                (bytes, make)
            };
            run(rows_for(&client, key, &run, later));
            let [oa, ob, oc] = outs;
            (oa, ob, oc)
        }

        fn fused_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> FloatTensor<Self> {
            let x = into_contiguous(x);
            let gamma = into_contiguous(gamma);
            let [r, d] = x.meta.shape().dims::<2>();
            let client = x.client.clone();
            let out = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([r, d]));
            assert_eq!(gamma.meta.shape().num_elements(), d, "a norm as wide as its rows");
            // SAFETY: `x`, `out` `[r, d]` and `gamma [d]`, all the kernel reads.
            unsafe {
                rms_norm_kernel::launch_unchecked::<R>(
                    &client,
                    CubeCount::Static(u32::try_from(r).expect("rows fit u32"), 1, 1),
                    CubeDim::new_1d(256),
                    x.into_tensor_arg(),
                    gamma.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    eps,
                    u32::try_from(d).expect("width fits u32"),
                    u32::try_from(out.meta.strides()[0]).expect("width fits u32"),
                );
            }
            out
        }

        fn kq_moe_route(logits: FloatTensor<Self>, bias: FloatTensor<Self>, k: usize, norm: u32, score: u32, biased: u32) -> FloatTensor<Self> {
            let logits = into_contiguous(logits);
            let bias = into_contiguous(bias);
            let [t, e] = logits.meta.shape().dims::<2>();
            let client = logits.client.clone();
            let out = empty_device::<R, f32>(client.clone(), logits.device.clone(), Shape::new([t, 2 * k]));
            assert!(k <= e, "{k} of {e} experts");
            assert!(biased == 0 || bias.meta.shape().num_elements() == e, "a bias an expert");
            // SAFETY: rows of `e` logits, a bias the kernel reads only when
            // `biased` (then `e` long, else the logits themselves stand in),
            // and `2k` answers: all the kernel reads.
            unsafe {
                moe_route_kernel::launch_unchecked::<R>(
                    &client,
                    CubeCount::Static(u32::try_from(t).expect("rows fit u32"), 1, 1),
                    CubeDim::new_1d(32),
                    logits.into_tensor_arg(),
                    bias.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    u32::try_from(e).expect("experts fit u32"),
                    u32::try_from(k).expect("k fits u32"),
                    norm,
                    score,
                    biased,
                );
            }
            out
        }

        fn kq_rows(w: IntTensor<Self>, ids: IntTensor<Self>, code: u32, inp: usize) -> FloatTensor<Self> {
            let ids = into_contiguous(ids);
            let [n] = ids.meta.shape().dims::<1>();
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device.clone(), Shape::new([n, inp]));
            let lpb = if code >= 3 { 8 } else { 32 };
            let units = n * inp / block_values(code) * lpb;
            kq_rows_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from(units.div_ceil(256)).expect("units fit u32"), 1, 1),
                CubeDim::new_1d(256),
                w.into_tensor_arg(),
                ids.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                code,
            );
            out
        }

        fn kq_write_rows(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self> {
            let client = into.client.clone();
            let done = empty_device::<R, f32>(client.clone(), into.device.clone(), Shape::new([1]));
            let [r, c] = new.meta.shape().dims::<2>();
            write_rows_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from((r * c).div_ceil(256)).expect("words fit u32"), 1, 1),
                CubeDim::new_1d(256),
                into.into_tensor_arg(),
                new.into_tensor_arg(),
                done.clone().into_tensor_arg(),
                u32::try_from(at).expect("rows fit u32"),
            );
            done
        }

        fn kq_moe_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, w2: IntTensor<Self>, route: FloatTensor<Self>, codes: u32, n_out: usize, k: usize, epi: u32) -> FloatTensor<Self> {
            let x = into_contiguous(x);
            let route = into_contiguous(route);
            let [m, k_len] = x.meta.shape().dims::<2>();
            let t = route.meta.shape().dims::<2>()[0];
            let rows_out = if epi != 4 { t * k } else { t };
            let client = x.client.clone();
            let out = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([rows_out, n_out]));
            let run = |config: u32| launch_moe(&x, &w, &w2, &route, &out, codes, k, epi, config);
            let key = (format!("{:?}", x.device), n_out, k_len, codes | (epi << 8) | ((k as u32) << 12), u32::from(m > k));
            let later = || {
                // The routes say which experts are read: real ones.
                let (lx, lw, lw2, lo, route) = (Like::new(&x), Like::new(&w), Like::new(&w2), Like::new(&out), route.clone());
                let bytes = [&lx, &lw, &lw2, &lo].map(Like::bytes).iter().sum();
                let make: MakeRun = Box::new(move || {
                    let (x, w, w2, out, route) = (lx.make(), lw.make(), lw2.make(), lo.make(), route.clone());
                    Box::new(move |config| launch_moe(&x, &w, &w2, &route, &out, codes, k, epi, config))
                });
                (bytes, make)
            };
            run(rows_for(&client, key, &run, later));
            out
        }

        fn kq_dequant(w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device.clone(), Shape::new([n_out, inp]));
            let lpb = if code >= 3 { 8 } else { 32 };
            let units = n_out * inp / block_values(code) * lpb;
            kq_dequant_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from(units.div_ceil(256)).expect("units fit u32"), 1, 1),
                CubeDim::new_1d(256),
                w.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                code,
            );
            out
        }

        fn kq_matmul_half(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let w16 = empty_device::<R, half::f16>(client.clone(), w.device.clone(), Shape::new([n_out, inp]));
            let lpb = if code >= 3 { 8 } else { 32 };
            let units = n_out * inp / block_values(code) * lpb;
            kq_dequant_half_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from(units.div_ceil(256)).expect("units fit u32"), 1, 1),
                CubeDim::new_1d(256),
                w.into_tensor_arg(),
                w16.clone().into_tensor_arg(),
                code,
            );
            let x16 = burn_cubecl::kernel::cast(into_contiguous(x), burn::tensor::DType::F16);
            let wt = burn_cubecl::ops::permute(w16, &[1, 0]);
            burn_cubecl::kernel::matmul::matmul(x16, wt, None, burn_cubecl::kernel::matmul::MatmulStrategy::default(), burn::tensor::DType::F32)
                .expect("f16 matmul with f32 output launches")
        }
    }
}

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::KQuantGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    /// Which [`KQuantGpuOps`] GEMV a stream op re-enters.
    #[derive(Clone, Copy, Debug)]
    enum Epi {
        Plain,
        Bias,
        Swiglu,
    }

    #[derive(Clone, Debug)]
    struct Gemv<B> {
        desc: CustomOpIr,
        epi: Epi,
        code: u32,
        out: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Gemv<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let out_ir = &self.desc.outputs[0];
            let x = handles.get_float_tensor::<B1>(&self.desc.inputs[0]);
            let w = handles.get_int_tensor::<B1>(&self.desc.inputs[1]);
            let y = match self.epi {
                Epi::Plain => B1::kq_gemv(x, w, self.code, self.out),
                Epi::Bias => {
                    let b = handles.get_float_tensor::<B1>(&self.desc.inputs[2]);
                    B1::kq_gemv_bias(x, w, b, self.code, self.out)
                }
                Epi::Swiglu => {
                    let u = handles.get_int_tensor::<B1>(&self.desc.inputs[2]);
                    B1::kq_swiglu(x, w, u, self.code, self.out)
                }
            };
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    fn register<B: FusionBackend + KQuantGpuOps>(client: &burn_fusion::Client<B::FusionRuntime>, inputs: &[TensorIr], rows: usize, epi: Epi, code: u32, out: usize) -> FloatTensor<Fusion<B>> {
        let stream = StreamId::current();
        let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([rows, out]), DType::F32);
        let desc = CustomOpIr::new("mummu_kq_gemv", inputs, &[o]);
        client
            .register(stream, OperationIr::Custom(desc.clone()), Gemv::<B> { desc, epi, code, out, _b: core::marker::PhantomData })
            .output()
    }

    #[derive(Clone, Debug)]
    struct Gemv3<B> {
        desc: CustomOpIr,
        codes: u32,
        has: u32,
        outs: [usize; 3],
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Gemv3<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x, a, b, c, ba, bb, bc], [oa, ob, oc]) = self.desc.as_fixed();
            let x = handles.get_float_tensor::<B1>(x);
            let [a, b, c] = [a, b, c].map(|t| handles.get_int_tensor::<B1>(t));
            let [ba, bb, bc] = [ba, bb, bc].map(|t| handles.get_float_tensor::<B1>(t));
            let (ya, yb, yc) = B1::kq_gemv3(x, a, b, c, ba, bb, bc, self.codes, self.has, self.outs);
            handles.register_float_tensor::<B1>(&oa.id, ya);
            handles.register_float_tensor::<B1>(&ob.id, yb);
            handles.register_float_tensor::<B1>(&oc.id, yc);
        }
    }

    #[derive(Clone, Debug)]
    struct Norm<B> {
        desc: CustomOpIr,
        eps: f32,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Norm<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x_ir, g_ir], [out_ir]) = self.desc.as_fixed();
            let x = handles.get_float_tensor::<B1>(x_ir);
            let g = handles.get_float_tensor::<B1>(g_ir);
            let y = B1::fused_rms_norm(x, g, self.eps);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct Rows<B> {
        desc: CustomOpIr,
        code: u32,
        inp: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Rows<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([w_ir, i_ir], [out_ir]) = self.desc.as_fixed();
            let w = handles.get_int_tensor::<B1>(w_ir);
            let ids = handles.get_int_tensor::<B1>(i_ir);
            let y = B1::kq_rows(w, ids, self.code, self.inp);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct WriteRows<B> {
        desc: CustomOpIr,
        at: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for WriteRows<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([w_ir, n_ir], [out_ir]) = self.desc.as_fixed();
            let into = handles.get_int_tensor::<B1>(w_ir);
            let new = handles.get_int_tensor::<B1>(n_ir);
            let y = B1::kq_write_rows(into, new, self.at);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct Dequant<B> {
        desc: CustomOpIr,
        code: u32,
        out: usize,
        inp: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Dequant<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([w_ir], [out_ir]) = self.desc.as_fixed();
            let wt = handles.get_int_tensor::<B1>(w_ir);
            let y = B1::kq_dequant(wt, self.code, self.out, self.inp);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct MoeRoute<B> {
        desc: CustomOpIr,
        k: usize,
        norm: u32,
        score: u32,
        biased: u32,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for MoeRoute<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([l_ir, b_ir], [out_ir]) = self.desc.as_fixed();
            let l = handles.get_float_tensor::<B1>(l_ir);
            let b = handles.get_float_tensor::<B1>(b_ir);
            let y = B1::kq_moe_route(l, b, self.k, self.norm, self.score, self.biased);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct MoeGemv<B> {
        desc: CustomOpIr,
        codes: u32,
        out: usize,
        k: usize,
        epi: u32,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for MoeGemv<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x_ir, w_ir, w2_ir, r_ir], [out_ir]) = self.desc.as_fixed();
            let x = handles.get_float_tensor::<B1>(x_ir);
            let w = handles.get_int_tensor::<B1>(w_ir);
            let w2 = handles.get_int_tensor::<B1>(w2_ir);
            let r = handles.get_float_tensor::<B1>(r_ir);
            let y = B1::kq_moe_gemv(x, w, w2, r, self.codes, self.out, self.k, self.epi);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    #[derive(Clone, Debug)]
    struct HalfMatmul<B> {
        desc: CustomOpIr,
        code: u32,
        out: usize,
        inp: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for HalfMatmul<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x_ir, w_ir], [out_ir]) = self.desc.as_fixed();
            let x = handles.get_float_tensor::<B1>(x_ir);
            let wt = handles.get_int_tensor::<B1>(w_ir);
            let y = B1::kq_matmul_half(x, wt, self.code, self.out, self.inp);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    impl<B: FusionBackend + KQuantGpuOps> KQuantGpuOps for Fusion<B> {
        fn kq_moe_route(logits: FloatTensor<Self>, bias: FloatTensor<Self>, k: usize, norm: u32, score: u32, biased: u32) -> FloatTensor<Self> {
            let client = logits.client.clone();
            let t = logits.shape[0];
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([t, 2 * k]), DType::F32);
            let desc = CustomOpIr::new("mummu_moe_route", &[logits.into_ir(), bias.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), MoeRoute::<B> { desc, k, norm, score, biased, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_moe_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, w2: IntTensor<Self>, route: FloatTensor<Self>, codes: u32, n_out: usize, k: usize, epi: u32) -> FloatTensor<Self> {
            let client = x.client.clone();
            let t = route.shape[0];
            let rows = if epi != 4 { t * k } else { t };
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([rows, n_out]), DType::F32);
            let desc = CustomOpIr::new("mummu_moe_gemv", &[x.into_ir(), w.into_ir(), w2.into_ir(), route.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), MoeGemv::<B> { desc, codes, out: n_out, k, epi, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let rows = x.shape[0];
            register::<B>(&client, &[x.into_ir(), w.into_ir()], rows, Epi::Plain, code, n_out)
        }

        fn kq_gemv_bias(x: FloatTensor<Self>, w: IntTensor<Self>, bias: FloatTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let rows = x.shape[0];
            register::<B>(&client, &[x.into_ir(), w.into_ir(), bias.into_ir()], rows, Epi::Bias, code, n_out)
        }

        fn kq_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, codes: u32, n_out: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let rows = x.shape[0];
            register::<B>(&client, &[x.into_ir(), gate.into_ir(), up.into_ir()], rows, Epi::Swiglu, codes, n_out)
        }

        fn kq_gemv3(
            x: FloatTensor<Self>,
            a: IntTensor<Self>,
            b: IntTensor<Self>,
            c: IntTensor<Self>,
            ba: FloatTensor<Self>,
            bb: FloatTensor<Self>,
            bc: FloatTensor<Self>,
            codes: u32,
            has: u32,
            outs: [usize; 3],
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let client = x.client.clone();
            let ins = [x.into_ir(), a.into_ir(), b.into_ir(), c.into_ir(), ba.into_ir(), bb.into_ir(), bc.into_ir()];
            let os = outs.map(|n| TensorIr::uninit(client.create_empty_handle(), Shape::new([1, n]), DType::F32));
            let desc = CustomOpIr::new("mummu_kq_gemv3", &ins, &os);
            let [q, k, v] = client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), Gemv3::<B> { desc, codes, has, outs, _b: core::marker::PhantomData })
                .outputs();
            (q, k, v)
        }

        fn fused_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> FloatTensor<Self> {
            let client = x.client.clone();
            let shape = x.shape.clone();
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
            let desc = CustomOpIr::new("mummu_rms_norm", &[x.into_ir(), gamma.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Norm::<B> { desc, eps, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_rows(w: IntTensor<Self>, ids: IntTensor<Self>, code: u32, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let n = ids.shape[0];
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([n, inp]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_rows", &[w.into_ir(), ids.into_ir()], &[o]);
            client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), Rows::<B> { desc, code, inp, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_write_rows(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self> {
            let client = into.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([1]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_write_rows", &[into.into_ir(), new.into_ir()], &[o]);
            client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), WriteRows::<B> { desc, at, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_dequant(w: IntTensor<Self>, code: u32, out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([out, inp]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_dequant", &[w.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Dequant::<B> { desc, code, out, inp, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_matmul_half(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, out: usize, inp: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let m = x.shape[0];
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([m, out]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_matmul_half", &[x.into_ir(), w.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), HalfMatmul::<B> { desc, code, out, inp, _b: core::marker::PhantomData })
                .output()
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) mod tests {
    use super::*;

    /// Random file blocks of `kind` with sane f16 headers.
    pub(crate) fn random_weight(kind: Kind, out: usize, inp: usize, seed: u64) -> KQuantWeight {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as u8
        };
        let nb = out * inp / kind.block();
        let mut bytes = Vec::with_capacity(nb * kind.block_bytes());
        let h = |v: f32| half::f16::from_f32(v).to_bits().to_le_bytes();
        for _ in 0..nb {
            let mut b: Vec<u8> = (0..kind.block_bytes()).map(|_| next()).collect();
            match kind {
                Kind::Q4K | Kind::Q5K => {
                    b[0..2].copy_from_slice(&h(0.01));
                    b[2..4].copy_from_slice(&h(0.003));
                }
                Kind::Q6K => b[208..210].copy_from_slice(&h(0.002)),
                Kind::Q80 | Kind::Q40 | Kind::Q50 => b[0..2].copy_from_slice(&h(0.004)),
                Kind::Mxfp4 => b[0] = 119,
            }
            bytes.extend(b);
        }
        KQuantWeight::new(kind, out, inp, bytes).expect("whole blocks")
    }

    /// In a process with idle time to race in, a prompt over shapes it has
    /// not met is answered without a race, by the same sums; the races then
    /// run on buffers of their own, and are not run again.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_races_wait_for_idle_time() {
        use crate::nn::{attn_gpu, kquant, launch};
        let device = crate::backend::cuda_device();
        let (out, inp, m) = (224usize, 768usize, 5usize);
        let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let w = random_weight(Kind::Q4K, out, inp, 3);
        let p = kquant::param(w.clone(), &device, "gpu-races-wait");
        let site = kquant::site(&p.id).expect("a site");
        let xs: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [m, inp]), &device);
        let q = Tensor::<4>::random([1, 6, m, 32], burn::tensor::Distribution::Default, &device);
        let attend = || attn_gpu::attention(q.clone(), q.clone(), q.clone(), 0.2, crate::nn::Sight::CAUSAL).reshape([6 * m, 32]);
        launch::race_later(true);
        let first = (host(site.forward(x.clone())), host(site.forward(x.clone().slice([0..1]))), host(attend()));
        assert!(launch::waiting(), "noted, not raced");
        assert!(!launch::settle(u64::MAX, true, || true).done, "gives way");
        // The route, the kernel at one row and at several, the attention.
        let s = launch::settle(u64::MAX, true, || false);
        assert!(s.done && s.raced >= 3, "{s:?}");
        let after = (host(site.forward(x.clone())), host(site.forward(x.slice([0..1]))), host(attend()));
        let again = launch::waiting();
        launch::race_later(false);
        assert!(!again, "raced once");
        let near = |a: &[f32], b: &[f32], by: f32| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= by);
        let rows = w.dequantize_out_in();
        let want: Vec<f32> = (0..m * out).map(|i| (0..inp).map(|k| xs[i / out * inp + k] * rows[i % out * inp + k]).sum()).collect();
        // The terms summed reach a few hundred; see the bound below.
        let by = 2e-4 * (0..inp).map(|k| (xs[k] * rows[k]).abs()).sum::<f32>().max(1.0) * 4.0;
        for (y, what) in [(&first, "on the default"), (&after, "raced")] {
            assert!(near(&y.0, &want, by) && near(&y.1, &want[..out], by), "{what}");
            assert!(near(&y.2, &first.2, 1e-5), "{what}: attention");
        }
    }


    /// The f16 tensor-core arm: the host's dequantize-then-matmul to f16
    /// rounding of weights and activations (relative error a few 1e-3 of
    /// the row's magnitude), every kind, ragged row counts.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kquant_half_matches_host_to_f16() {
        let device = crate::backend::cuda_device();
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp) = (72, 512);
            let w = random_weight(kind, out, inp, 11 + code(kind) as u64);
            let host = w.dequantize_out_in();
            let g = GpuWeight::upload(&w, &device);
            for m in [2usize, 37, 130] {
                let xs: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [m, inp]), &device);
                let y: Vec<f32> = g.half(x).into_data().convert::<f32>().try_into_vec().unwrap();
                assert_eq!(y.len(), m * out);
                for r in 0..m {
                    for o in 0..out {
                        let want: f32 = (0..inp).map(|k| xs[r * inp + k] * host[o * inp + k]).sum();
                        let mag: f32 = (0..inp).map(|k| (xs[r * inp + k] * host[o * inp + k]).abs()).sum();
                        let got = y[r * out + o];
                        assert!((want - got).abs() <= 4e-3 * mag.max(1e-3), "{kind:?} m{m} [{r},{o}] {want} vs {got} (mag {mag})");
                    }
                }
            }
        }
    }

    /// Activations past f16's largest number keep their products.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kquant_half_holds_activations_past_f16() {
        let device = crate::backend::cuda_device();
        let (m, out, inp) = (32, 72, 512);
        let g = GpuWeight::upload(&random_weight(Kind::Q4K, out, inp, 5), &device);
        let x = |by: f32| {
            let xs: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0 * by).collect();
            Tensor::<2>::from_data(TensorData::new(xs, [m, inp]), &device)
        };
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let (small, large) = (read(g.half(x(1.0))), read(g.half(x(1_048_576.0))));
        assert!(small.iter().zip(&large).all(|(a, b)| (a * 1_048_576.0 - b).abs() <= 1e-3 * b.abs().max(1e3)), "a scaled input is a scaled output");
    }

    /// Dequantize is exact to the host's decode; the GEMV matches the
    /// host's dequantize-then-matmul to summation order.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kquant_matches_host_decode() {
        let device = crate::backend::cuda_device();
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp) = (40, 512);
            let w = random_weight(kind, out, inp, 7 + code(kind) as u64);
            let host = w.dequantize_out_in();
            let g = GpuWeight::upload(&w, &device);
            let back: Vec<u32> = g.w().into_data().convert::<u32>().try_into_vec().unwrap();
            let (want_words, _) = layout_words(&[&w]);
            // The device rows may be pitched: compare row by row.
            let rw = want_words.len() / out;
            let pitch = back.len() / out;
            for r in 0..out {
                assert_eq!(want_words[r * rw..(r + 1) * rw], back[r * pitch..r * pitch + rw], "{kind:?} words row {r}");
            }
            let dev: Vec<f32> = g.dequantize_out_in().into_data().convert::<f32>().try_into_vec().unwrap();
            assert_eq!(host, dev, "{kind:?} dequantize is exact to the host decode");
            // Gathered rows are those rows, repeats and order included.
            let ids = [7i32, 0, 39, 7];
            let got: Vec<f32> = g.rows(Tensor::<1, Int>::from_data(TensorData::new(ids.to_vec(), [4]), (&device, DType::I32))).into_data().convert::<f32>().try_into_vec().unwrap();
            let want: Vec<f32> = ids.iter().flat_map(|&i| host[i as usize * inp..(i as usize + 1) * inp].to_vec()).collect();
            assert_eq!(want, got, "{kind:?} gathered rows are exact");
            for m in [1usize, 3] {
                let xs: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [m, inp]), &device);
                // Scalar and 4-wide loads do the same multiply-adds in the
                // same order: force each and require identical output.
                let forced = |c: u32| -> Vec<f32> {
                    *super::cube_impl::FORCE_CONFIG.lock().unwrap() = Some(c);
                    let y = g.gemv(x.clone()).into_data().convert::<f32>().try_into_vec().unwrap();
                    *super::cube_impl::FORCE_CONFIG.lock().unwrap() = None;
                    y
                };
                for c in [0x0101u32, 0x0402] {
                    assert_eq!(forced(c), forced(c | (1 << 16)), "{kind:?} m{m} config {c:#x}: vector loads match scalar");
                }
                // The weight a slab of rows at a time is the weight.
                let f = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                let (whole, slabs) = (f(g.dequantized(x.clone())), f(g.dequantized_by(x.clone(), 7)));
                assert_eq!(slabs.len(), m * out, "{kind:?} m{m}");
                // Against the exact product: these matmuls may run in TF32 (10
                // mantissa bits), whose error follows the terms summed, not
                // what is left of them after they cancel.
                for (i, (a, b)) in whole.iter().zip(&slabs).enumerate() {
                    let (r, o) = (i / out, i % out);
                    let term = |k: usize| f64::from(xs[r * inp + k]) * f64::from(host[o * inp + k]);
                    let (want, size) = ((0..inp).map(term).sum::<f64>(), (0..inp).map(|k| term(k).abs()).sum::<f64>());
                    for (what, got) in [("in one piece", *a), ("in slabs", *b)] {
                        assert!((f64::from(got) - want).abs() <= 2e-4 * size, "{kind:?} m{m} [{r},{o}] {what}: {got} vs {want} (terms {size})");
                    }
                }
                let y: Vec<f32> = g.gemv(x).into_data().convert::<f32>().try_into_vec().unwrap();
                for r in 0..m {
                    for o in 0..out {
                        let want: f32 = (0..inp).map(|k| xs[r * inp + k] * host[o * inp + k]).sum();
                        let got = y[r * out + o];
                        assert!((want - got).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} m{m} [{r},{o}] {want} vs {got}");
                    }
                }
            }
            // The fused epilogues: bias, and SwiGLU against a second weight.
            let xs: Vec<f32> = (0..inp).map(|i| ((i * 13 % 37) as f32 - 18.0) / 18.0).collect();
            let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [1, inp]), &device);
            let dot = |h: &[f32], o: usize| -> f32 { (0..inp).map(|k| xs[k] * h[o * inp + k]).sum() };
            let bias: Vec<f32> = (0..out).map(|o| o as f32 * 0.25 - 3.0).collect();
            let yb: Vec<f32> = g.gemv_bias(x.clone(), Tensor::<1>::from_data(TensorData::new(bias.clone(), [out]), &device)).into_data().convert::<f32>().try_into_vec().unwrap();
            let up = random_weight(Kind::Q4K, out, inp, 99);
            let uh = up.dequantize_out_in();
            let up = GpuWeight::upload(&up, &device);
            let [ys, yg] = [crate::nn::Activation::Silu, crate::nn::Activation::GeluTanh].map(|act| -> Vec<f32> { g.swiglu(&up, x.clone(), act).unwrap().into_data().convert::<f32>().try_into_vec().unwrap() });
            assert!(g.swiglu(&up, x, crate::nn::Activation::Gelu).is_none(), "the exact form has no kernel");
            for o in 0..out {
                let want = dot(&host, o) + bias[o];
                assert!((want - yb[o]).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} bias [{o}] {want} vs {}", yb[o]);
                let gv = dot(&host, o);
                let want = gv / (1.0 + (-gv).exp()) * dot(&uh, o);
                assert!((want - ys[o]).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} swiglu [{o}] {want} vs {}", ys[o]);
                let gelu = 0.5 * gv * (1.0 + (crate::nn::GELU_TANH * (gv + 0.044_715 * gv * gv * gv)).tanh());
                let want = gelu * dot(&uh, o);
                assert!((want - yg[o]).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} geglu [{o}] {want} vs {}", yg[o]);
            }
        }
    }

    /// Device routing + grouped experts match the host reference: softmax
    /// top-k (renormalized) picks the same experts and weights, and the
    /// grouped gate/up/down with the fused combine equals the per-expert
    /// `SwiGLU` sum to summation order.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_moe_routed_matches_per_expert() {
        let device = crate::backend::cuda_device();
        let (e, k, hidden, inter) = (40usize, 4usize, 512usize, 256usize);
        let gates: Vec<KQuantWeight> = (0..e).map(|i| random_weight(Kind::Q4K, inter, hidden, 100 + i as u64)).collect();
        let ups: Vec<KQuantWeight> = (0..e).map(|i| random_weight(Kind::Q4K, inter, hidden, 300 + i as u64)).collect();
        let downs: Vec<KQuantWeight> = (0..e).map(|i| random_weight(Kind::Q6K, hidden, inter, 500 + i as u64)).collect();
        let bank = |ws: &[KQuantWeight]| GpuBank::upload(&ws.iter().collect::<Vec<_>>(), &device).unwrap();
        let (gb, ub, db) = (bank(&gates), bank(&ups), bank(&downs));
        let (g, u, d) = (gb.members(), ub.members(), db.members());
        let logits: Vec<f32> = (0..e).map(|i| ((i * 29 % 41) as f32 - 20.0) / 7.0).collect();
        for norm in [false, true] {
            let route = moe_route(Tensor::<2>::from_data(TensorData::new(logits.clone(), [1, e]), &device), k, if norm { crate::nn::Shares::Renormalized } else { crate::nn::Shares::Scores }, crate::nn::Score::Softmax, None);
            let ones = moe_route(Tensor::<2>::from_data(TensorData::new(logits.clone(), [1, e]), &device), k, crate::nn::Shares::Ones, crate::nn::Score::Softmax, None).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let rv: Vec<f32> = route.clone().into_data().convert::<f32>().try_into_vec().unwrap();
            assert!(ones[..k].iter().all(|w| w.to_bits() == 1f32.to_bits()) && ones[k..] == rv[k..], "the same choice, each whole");
            let m = logits.iter().copied().fold(f32::MIN, f32::max);
            let ex: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
            let z: f32 = ex.iter().sum();
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|&a, &b| ex[b].total_cmp(&ex[a]).then(a.cmp(&b)));
            let top = &order[..k];
            let s: f32 = top.iter().map(|&i| ex[i] / z).sum();
            for (j, &i) in top.iter().enumerate() {
                assert_eq!(rv[k + j] as usize, i, "slot {j} expert");
                let want = if norm { ex[i] / z / s } else { ex[i] / z };
                assert!((rv[j] - want).abs() <= 1e-5, "slot {j} weight {} vs {want}", rv[j]);
            }
            let xs: Vec<f32> = (0..hidden).map(|i| ((i * 13 % 37) as f32 - 18.0) / 18.0).collect();
            let x = Tensor::<2>::from_data(TensorData::new(xs, [1, hidden]), &device);
            // The same in f64 over the file's numbers.
            let xh: Vec<f64> = (0..hidden).map(|i| (f64::from((i * 13 % 37) as f32) - 18.0) / 18.0).collect();
            let times = |w: &KQuantWeight, x: &[f64]| -> Vec<f64> { w.dequantize_out_in().chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| f64::from(*a) * b).sum()).collect() };
            for act in [crate::nn::Activation::Silu, crate::nn::Activation::GeluTanh] {
                let got: Vec<f32> = moe_swiglu(&gb, &ub, &db, act, x.clone(), &route, k).unwrap().into_data().convert::<f32>().try_into_vec().unwrap();
                let mut want = vec![0f64; hidden];
                for (j, &i) in top.iter().enumerate() {
                    let bent = |g: f64| if act == crate::nn::Activation::Silu { g / (1.0 + (-g).exp()) } else { 0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044_715 * g.powi(3))).tanh()) };
                    let mid: Vec<f64> = times(&gates[i], &xh).into_iter().zip(times(&ups[i], &xh)).map(|(g, u)| bent(g) * u).collect();
                    want.iter_mut().zip(times(&downs[i], &mid)).for_each(|(w, v)| *w += f64::from(rv[j]) * v);
                }
                let scale = want.iter().fold(1f64, |m, v| m.max(v.abs()));
                assert!(want.iter().zip(&got).all(|(a, b)| (a - f64::from(*b)).abs() <= 2e-4 * scale), "{act:?} by the numbers");
            }
            assert!(moe_swiglu(&gb, &ub, &db, crate::nn::Activation::Gelu, x.clone(), &route, k).is_none(), "the exact form has no kernel");
            let y: Vec<f32> = moe_swiglu(&gb, &ub, &db, crate::nn::Activation::Silu, x.clone(), &route, k).unwrap().into_data().convert::<f32>().try_into_vec().unwrap();
            let mut want = vec![0f32; hidden];
            for (j, &i) in top.iter().enumerate() {
                let act = g[i].swiglu(&u[i], x.clone(), crate::nn::Activation::Silu).unwrap();
                let yi: Vec<f32> = d[i].gemv(act).into_data().convert::<f32>().try_into_vec().unwrap();
                for (w, v) in want.iter_mut().zip(&yi) {
                    *w += rv[j] * v;
                }
            }
            let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1.0);
            for (a, b) in want.iter().zip(&y) {
                assert!((a - b).abs() <= 1e-4 * scale, "combined {a} vs {b}");
            }
        }
    }

    /// Sigmoid routing with a bias on the choice, on the card: the bias
    /// chooses, the bare sigmoid weighs, and a bias past the bare scores'
    /// range neither hides its expert nor lets a chosen one be chosen again.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_moe_route_sigmoid_with_a_bias() {
        let device = crate::backend::cuda_device();
        let (e, k) = (40usize, 4usize);
        let logits: Vec<f32> = (0..e).map(|i| ((i * 29 % 41) as f32 - 20.0) / 7.0).collect();
        // One expert lifted into the choice by its bias alone, one sunk out
        // of it, the rest spread past the scores' own range.
        let mut bias: Vec<f32> = (0..e).map(|i| ((i * 17 % 23) as f32 - 11.0) / 4.0).collect();
        bias[3] = 5.0;
        bias[7] = -5.0;
        let score = |i: usize| 1.0f64 / (1.0 + (-f64::from(logits[i])).exp());
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| (score(b) + f64::from(bias[b])).total_cmp(&(score(a) + f64::from(bias[a]))).then(a.cmp(&b)));
        let top = &order[..k];
        assert!(top.contains(&3) && !top.contains(&7), "the bias is what chooses: {top:?}");
        for shares in [crate::nn::Shares::Scores, crate::nn::Shares::Renormalized, crate::nn::Shares::Ones] {
            let route = moe_route(
                Tensor::<2>::from_data(TensorData::new(logits.clone(), [1, e]), &device),
                k,
                shares,
                crate::nn::Score::Sigmoid,
                Some(Tensor::<1>::from_data(TensorData::new(bias.clone(), [e]), &device)),
            );
            let rv: Vec<f32> = route.into_data().convert::<f32>().try_into_vec().unwrap();
            let s: f64 = top.iter().map(|&i| score(i)).sum();
            for (j, &i) in top.iter().enumerate() {
                assert_eq!(rv[k + j] as usize, i, "{shares:?} slot {j} expert");
                let want = match shares {
                    crate::nn::Shares::Scores => score(i),
                    crate::nn::Shares::Renormalized => score(i) / s,
                    crate::nn::Shares::Ones => 1.0,
                };
                assert!((f64::from(rv[j]) - want).abs() <= 1e-6, "{shares:?} slot {j} weight {} vs {want}", rv[j]);
            }
        }
        // Without the bias the same kernel chooses by the bare scores.
        let route = moe_route(Tensor::<2>::from_data(TensorData::new(logits.clone(), [1, e]), &device), k, crate::nn::Shares::Scores, crate::nn::Score::Sigmoid, None);
        let rv: Vec<f32> = route.into_data().convert::<f32>().try_into_vec().unwrap();
        let mut bare: Vec<usize> = (0..e).collect();
        bare.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        for (j, &i) in bare[..k].iter().enumerate() {
            assert_eq!(rv[k + j] as usize, i, "bare slot {j} expert");
            assert!((f64::from(rv[j]) - score(i)).abs() <= 1e-6, "bare slot {j} weight {} vs {}", rv[j], score(i));
        }
    }

    /// The three-weight GEMV is the three GEMVs, biases where given.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_gemv3_matches_single_gemvs() {
        let device = crate::backend::cuda_device();
        let inp = 512;
        let ws = [(Kind::Q4K, 40usize), (Kind::Q4K, 9), (Kind::Q6K, 17)].map(|(k, out)| GpuWeight::upload(&random_weight(k, out, inp, 3 + out as u64), &device));
        let xs: Vec<f32> = (0..inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs, [1, inp]), &device);
        let bias = |n: usize| Tensor::<1>::from_data(TensorData::new((0..n).map(|i| i as f32 * 0.5 - 2.0).collect::<Vec<f32>>(), [n]), &device);
        for biases in [[Some(bias(40)), Some(bias(9)), Some(bias(17))], [None, Some(bias(9)), None], [None, None, None]] {
            let ys = GpuWeight::gemv3([&ws[0], &ws[1], &ws[2]], biases.clone(), x.clone()).expect("one width");
            for ((y, w), b) in ys.into_iter().zip(&ws).zip(biases) {
                let want = match b {
                    Some(b) => w.gemv_bias(x.clone(), b),
                    None => w.gemv(x.clone()),
                };
                let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
                for (a, b) in v(want).iter().zip(&v(y)) {
                    assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "{a} vs {b}");
                }
            }
        }
    }

    /// The one-kernel RMS norm matches burn's module.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_rms_norm_matches_module() {
        let device = crate::backend::cuda_device();
        let d = 1536;
        let mut m = crate::nn::rms_norm(d, 1e-6, &device);
        let g: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        m.gamma = burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(g, [d]), &device));
        let xs: Vec<f32> = (0..3 * d).map(|i| ((i * 31 % 97) as f32 - 48.0) / 7.0).collect();
        let x = Tensor::<3>::from_data(TensorData::new(xs, [1, 3, d]), &device);
        let want: Vec<f32> = m.forward(x.clone()).into_data().convert::<f32>().try_into_vec().unwrap();
        let got: Vec<f32> = rms_norm(&m, x).into_data().convert::<f32>().try_into_vec().unwrap();
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
        }
    }
}

#[cfg(test)]
mod upload_tests {
    use super::*;

    /// The host runs no block kernel; a wgpu card runs them all, and is
    /// still not the CUDA card the tile/framed gates ask for.
    #[test]
    fn block_kernels_run_where_the_card_is_not_cuda() {
        let host = crate::backend::cpu_device();
        assert!(!blocks_supported(&host) && !supported(&host));
        let wgpu = crate::backend::wgpu_device();
        assert!(blocks_supported(&wgpu) && !supported(&wgpu), "{wgpu:?}");
        assert!(super::super::packed_gpu::runs_on(&wgpu));
    }

    /// Weights laid out where an upload wants them are the words laid out
    /// before it, for every kind of block, and so are they for a reader.
    #[test]
    fn weights_laid_out_on_the_way_are_the_same_words() {
        for (kind, inp) in [(Kind::Q4K, 512), (Kind::Q5K, 512), (Kind::Q6K, 256), (Kind::Q80, 64), (Kind::Q40, 64), (Kind::Q50, 64)] {
            let out = 130;
            let ws: Vec<Arc<KQuantWeight>> = (0..3)
                .map(|i| {
                    let mut b = crate::nn::kquant::tests::blocks(kind, out, inp);
                    b.rotate_left(i * kind.block_bytes());
                    Arc::new(KQuantWeight::new(kind, out, inp, b).unwrap())
                })
                .collect();
            let (want, _) = layout_words(&ws.iter().map(|w| &**w).collect::<Vec<_>>());
            let want: Vec<u8> = want.iter().flat_map(|w| w.to_ne_bytes()).collect();
            let laid = Laid::bytes(ws);
            assert_eq!(laid.len(), want.len(), "{kind:?}");
            let mut there = Bytes::from_elems(vec![0u32; want.len() / 4]);
            laid.copy_into(&mut there);
            assert!(there[..] == want[..], "{kind:?}: laid out on the way");
            assert!(laid[..] == want[..], "{kind:?}: read where they are");
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// A sub-block's scale and min, byte by byte as the file format has them.
    fn scale_min(s: &[u8], j: usize) -> (u8, u8) {
        if j < 4 { (s[j] & 63, s[j + 4] & 63) } else { ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)) }
    }

    #[test]
    fn a_block_is_laid_out_as_the_kernels_read_it() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let code = code(kind);
            let mut seed = 7u32;
            let b: Vec<u8> = (0..kind.block_bytes())
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            let words = |b: &[u8]| b.chunks(4).map(word).collect::<Vec<_>>();
            let f = f16_bits_to_f32_bits;
            let want: Vec<u32> = match code {
                0 | 1 => {
                    let (sc, mn): (Vec<u8>, Vec<u8>) = (0..8).map(|j| scale_min(&b[4..16], j)).unzip();
                    [vec![f(&b[0..2]), f(&b[2..4])], words(&sc), words(&mn), words(&b[16..])].concat()
                }
                2 => [vec![f(&b[208..210])], words(&b[192..208]), words(&b[128..192]), words(&b[0..128])].concat(),
                6 => {
                    let mut v = [0u8; 32];
                    for (j, &c) in b[1..17].iter().enumerate() {
                        v[j] = crate::gguf::MXFP4_VALUES[usize::from(c & 0x0F)].cast_unsigned();
                        v[j + 16] = crate::gguf::MXFP4_VALUES[usize::from(c >> 4)].cast_unsigned();
                    }
                    [vec![crate::gguf::mxfp4_scale(b[0]).to_bits()], words(&v)].concat()
                }
                _ => [vec![f(&b[0..2])], words(&b[2..])].concat(),
            };
            let mut got = vec![0; block_words(code)];
            lay_block(code, &b, &mut got);
            assert_eq!(got, want, "{kind:?}");
        }
    }

    #[test]
    fn q2_precision_and_ragged_widths_are_recognized() {
        use mummu_format::Precision;
        assert_eq!(precision_code(Precision::Q2), Q2_CODE);
        assert_eq!(block_words(Q2_CODE), 3);
        assert_eq!(block_values(Q2_CODE), 32);

        // Lay out a 10-byte Q2 block (f16 scale + 8 bytes of 2-bit codes) into 3 device u32 words.
        let scale_bits = half::f16::from_f32(0.5).to_bits().to_le_bytes();
        let mut raw = [0u8; 10];
        raw[0..2].copy_from_slice(&scale_bits);
        raw[2..10].copy_from_slice(&[0xE4, 0x55, 0xAA, 0x00, 0x1B, 0x6C, 0x93, 0xFF]);
        let mut got = [0u32; 3];
        lay_block(Q2_CODE, &raw, &mut got);
        assert_eq!(got[0], 0.5f32.to_bits());
        assert_eq!(got[1], u32::from_le_bytes([0xE4, 0x55, 0xAA, 0x00]));
        assert_eq!(got[2], u32::from_le_bytes([0x1B, 0x6C, 0x93, 0xFF]));

        for w in [0usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 384] {
            assert!(is_valid_ragged_width(w), "width {w} must be valid");
        }
        for bad in [1usize, 7, 11, 14, 15, 28] {
            assert!(!is_valid_ragged_width(bad), "width {bad} must be rejected");
        }
    }

    /// `cargo test --release -- --ignored --nocapture how_fast_a_block`
    #[test]
    #[ignore = "a measurement"]
    fn how_fast_a_block_is_laid_out() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (code, n) = (code(kind), 4096);
            let b = vec![0x35u8; n * kind.block_bytes()];
            let mut to = vec![0u32; n * block_words(code)];
            let mut best = f64::MAX;
            for _ in 0..200 {
                let t = std::time::Instant::now();
                to.chunks_exact_mut(block_words(code)).zip(b.chunks_exact(kind.block_bytes())).for_each(|(to, b)| lay_block(code, b, to));
                best = best.min(t.elapsed().as_secs_f64());
                std::hint::black_box(&mut to);
            }
            println!("{kind:?}: {:.1} GB/s on one thread", b.len() as f64 / best / 1e9);
        }
    }
}

#[cfg(test)]
mod gate_tests {
    use super::supported;
    use burn::tensor::Device;

    /// The CUDA-only gate (`docs/upstream-cubecl.md`): no other device is
    /// offered the native k-quant sites until the upstream faults are
    /// fixed, whatever features the build carries.
    #[test]
    fn only_cuda_is_supported() {
        assert!(!supported(&Device::flex()));
        #[cfg(feature = "rocm")]
        assert!(!supported(&Device::rocm(0)));
        assert!(!supported(&Device::wgpu(burn::tensor::DeviceKind::default())));
        assert_eq!(supported(&Device::cuda(0)), cfg!(feature = "cuda"));
    }
}
