//! Native GGUF k-quant linears: GEMV and few-row GEMM computed directly on
//! the file's own blocks (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) — no
//! re-quantization, the smallest form a quantized checkpoint has.
//!
//! Numerics follow llama.cpp's ggml-cpu (`ggml_vec_dot_q{4,5,6}_K_q8_K`,
//! `ggml_vec_dot_q8_0_q8_0`): activations are quantized per row into Q8
//! blocks (`Q8_K`: 256 values, f32 scale, 16-value sums; `Q8_0`: 32 values,
//! f16 scale), twice, the second time what the first left of them
//! ([`Acts::left`]), each weight block is dotted in integers per sub-block and
//! scaled once per block. The integer parts are exact; only the per-block
//! float accumulation order differs from ggml's SIMD lanes.
//!
//! The kernels are written as plain integer loops over fixed-size arrays
//! and compiled several times under `target_feature` (AVX2+FMA,
//! AVX-512 BW/VNNI on x86-64; NEON dotprod and i8mm on aarch64), picked once
//! at run time — LLVM lowers the i8·i8→i32 reductions to `vpmaddwd` /
//! `vpdpwssd` / `sdot` in each.
//!
//! A linear whose weight lives here keeps a zero-stride placeholder in its
//! `Param` (the shape, no bytes) and registers the blocks under the
//! param's id ([`register`]); [`crate::nn::linear`] dispatches on that.
//! Every site also carries an auto precision knob ([`precision_knob`]):
//! native (default), f32 (dequantized from the same blocks: lossless to
//! the file) or block-32 Q8 (judged) — the fastest that fits wins.

use smallvec::{SmallVec, smallvec};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use burn::module::{Param, ParamId};
use burn::tensor::{Device, Tensor, TensorData};

const QK: usize = 256;

#[path = "kquant_gemm.rs"]
mod panel;
#[path = "kquant_group.rs"]
mod group;
#[path = "kquant_coarse.rs"]
pub(crate) mod coarse;
pub(crate) use group::products_row;
#[path = "kquant_shared.rs"]
mod shared;
#[path = "kquant_wide.rs"]
mod wide;

/// A block format this module computes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Q4K,
    Q5K,
    Q6K,
    Q80,
    /// The older types: whole numbers of 4 and 5 bits under one scale.
    Q40,
    Q50,
    /// `MXFP4`: E2M1 codes under an E8M0 exponent — whole numbers too
    /// ([`crate::gguf::MXFP4_VALUES`]), so it dots like the flat kinds.
    Mxfp4,
}

impl Kind {
    /// The kind of a GGUF dtype, when native kernels exist for it.
    #[must_use]
    pub const fn of(t: crate::gguf::GgmlType) -> Option<Self> {
        use crate::gguf::GgmlType as G;
        match t {
            G::Q4K => Some(Self::Q4K),
            G::Q5K => Some(Self::Q5K),
            G::Q6K => Some(Self::Q6K),
            G::Q80 => Some(Self::Q80),
            G::Q40 => Some(Self::Q40),
            G::Q50 => Some(Self::Q50),
            G::Mxfp4 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    /// Is a block 32 whole numbers under one scale? The kernels of these take
    /// the same rows of input and differ in how a block is read ([`flat`]).
    #[must_use]
    pub const fn is_flat(self) -> bool {
        matches!(self, Self::Q80 | Self::Q40 | Self::Q50 | Self::Mxfp4)
    }

    /// Elements per block.
    #[must_use]
    pub const fn block(self) -> usize {
        if self.is_flat() { 32 } else { QK }
    }

    /// Bytes per block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q80 => 34,
            Self::Q40 => 18,
            Self::Q50 => 22,
            Self::Mxfp4 => 17,
        }
    }

    const fn ggml(self) -> crate::gguf::GgmlType {
        use crate::gguf::GgmlType as G;
        match self {
            Self::Q4K => G::Q4K,
            Self::Q5K => G::Q5K,
            Self::Q6K => G::Q6K,
            Self::Q80 => G::Q80,
            Self::Q40 => G::Q40,
            Self::Q50 => G::Q50,
            Self::Mxfp4 => G::Mxfp4,
        }
    }
}

/// A weight's block bytes: owned, or a window of the mapped GGUF itself
/// (zero-copy: the page cache is the only copy, as in llama.cpp).
#[derive(Clone)]
pub enum Blocks {
    Owned(std::sync::Arc<Vec<u8>>, std::ops::Range<usize>),
    Mapped(std::sync::Arc<memmap2::Mmap>, std::ops::Range<usize>),
}

impl std::ops::Deref for Blocks {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(v, r) => &v[r.clone()],
            Self::Mapped(m, r) => &m[r.clone()],
        }
    }
}

impl Blocks {
    /// Bytes `r` of these blocks: a narrower window of the same bytes.
    #[must_use]
    pub fn slice(&self, r: std::ops::Range<usize>) -> Self {
        assert!(r.start <= r.end && r.end <= self.len(), "blocks slice {r:?} of {}", self.len());
        match self {
            Self::Owned(v, w) => Self::Owned(std::sync::Arc::clone(v), w.start + r.start..w.start + r.end),
            Self::Mapped(m, w) => Self::Mapped(std::sync::Arc::clone(m), w.start + r.start..w.start + r.end),
        }
    }

    /// Ask the kernel to read a mapped window's pages in ahead of use:
    /// the disk tier's read-ahead (roadmap: third tier). `MADV_WILLNEED`
    /// starts readahead without faulting the pages in on this thread, so
    /// a routed expert's blocks can be on their way from NVMe while the
    /// layer before it computes. Owned bytes are already in RAM and
    /// advise nothing. Returns the bytes advised, 0 where unsupported.
    pub fn prefetch(&self) -> u64 {
        self.prefetch_range(0..self.len())
    }

    /// [`Self::prefetch`] over bytes `r` of this window.
    pub fn prefetch_range(&self, r: std::ops::Range<usize>) -> u64 {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Self::Mapped(m, w) = self {
            let (start, end) = (w.start + r.start.min(w.len()), w.start + r.end.min(w.len()));
            if end > start {
                let page = 4096usize;
                let base = m.as_ptr() as usize;
                let from = (base + start) / page * page;
                let to = (base + end).div_ceil(page) * page;
                // SAFETY: a read-only, file-backed private map; WILLNEED
                // only schedules readahead of clean file pages.
                unsafe {
                    libc::madvise(from as *mut libc::c_void, to - from, libc::MADV_WILLNEED);
                }
                return (end - start) as u64;
            }
        }
        let _ = r;
        0
    }

    /// Drop a mapped window's pages from this process's resident set (the
    /// page cache keeps them; a later read faults them back in). Called
    /// once the blocks live on an accelerator, so the host copy the upload
    /// read is not charged to the process for the life of the model.
    pub fn release_resident(&self) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Self::Mapped(m, r) = self {
            let page = 4096usize;
            let base = m.as_ptr() as usize;
            let start = (base + r.start).div_ceil(page) * page;
            let end = (base + r.end) / page * page;
            if end > start {
                // SAFETY: a read-only, file-backed private map: DONTNEED
                // only discards clean pages, which re-read from the file.
                unsafe {
                    libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
                }
            }
        }
    }
}

impl std::fmt::Debug for Blocks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(_, r) => write!(f, "Owned({} B)", r.len()),
            Self::Mapped(_, r) => write!(f, "Mapped({r:?})"),
        }
    }
}

impl From<Vec<u8>> for Blocks {
    fn from(v: Vec<u8>) -> Self {
        let all = 0..v.len();
        Self::Owned(std::sync::Arc::new(v), all)
    }
}

/// One linear's weight in its file blocks: `out` rows of `inp` inputs
/// (GGUF `[out, in]`, blocks along `in`).
#[derive(Debug, Clone)]
pub struct KQuantWeight {
    pub kind: Kind,
    pub out: usize,
    pub inp: usize,
    /// From the first byte of the first row to the last byte of the last.
    bytes: Blocks,
    /// Bytes from one row to the next: more than a row's own where this is a
    /// window of some inputs of a wider weight ([`Self::split_cols`]).
    pitch: usize,
}

impl KQuantWeight {
    /// `None` when `inp` is not whole blocks or the byte count is off.
    #[must_use]
    pub fn new(kind: Kind, out: usize, inp: usize, bytes: impl Into<Blocks>) -> Option<Self> {
        let bytes = bytes.into();
        (inp.is_multiple_of(kind.block())
            && bytes.len() == out * inp / kind.block() * kind.block_bytes())
        .then_some(Self {
            kind,
            out,
            inp,
            bytes,
            pitch: inp / kind.block() * kind.block_bytes(),
        })
    }

    /// Is it a view of a mapped file?
    #[cfg(test)]
    pub(crate) const fn is_mapped(&self) -> bool {
        matches!(self.bytes, Blocks::Mapped(..))
    }

    /// Bytes of rows `r` with what lies between them.
    fn span(&self, r: &std::ops::Range<usize>) -> std::ops::Range<usize> {
        if r.is_empty() { 0..0 } else { r.start * self.pitch..(r.end - 1) * self.pitch + self.row_bytes() }
    }

    /// Row `o`'s blocks.
    #[inline(always)]
    fn row(&self, o: usize) -> &[u8] {
        &self.bytes[o * self.pitch..o * self.pitch + self.row_bytes()]
    }

    /// Do the rows lie one behind the other?
    fn contiguous(&self) -> bool {
        self.pitch == self.row_bytes()
    }

    /// Inputs `r` (whole blocks) of every row as a weight of their own: a
    /// window of the same bytes, whose rows stay as far apart as these.
    ///
    /// # Panics
    /// `r` is not whole blocks of the inputs.
    #[must_use]
    pub fn split_cols(&self, r: &std::ops::Range<usize>) -> Self {
        let (b, bb) = (self.kind.block(), self.kind.block_bytes());
        assert!(r.start.is_multiple_of(b) && r.end.is_multiple_of(b) && r.start <= r.end && r.end <= self.inp, "inputs {r:?} of {} in blocks of {b}", self.inp);
        let (from, row) = (r.start / b * bb, r.len() / b * bb);
        let end = if self.out == 0 { from } else { (self.out - 1) * self.pitch + from + row };
        Self { kind: self.kind, out: self.out, inp: r.len(), bytes: self.bytes.slice(from..end), pitch: self.pitch }
    }

    /// These rows' blocks one row behind the other, copied.
    #[must_use]
    pub fn gathered(&self) -> Vec<u8> {
        (0..self.out).flat_map(|o| self.row(o)).copied().collect()
    }

    /// Output rows `r` as a weight of their own: rows are whole blocks, so
    /// the part of a fused projection, or one expert of a bank, is a window
    /// of the same bytes (no copy when mapped).
    #[must_use]
    pub fn split_rows(&self, r: std::ops::Range<usize>) -> Self {
        Self { kind: self.kind, out: r.len(), inp: self.inp, bytes: self.bytes.slice(self.span(&r)), pitch: self.pitch }
    }

    /// [`Blocks::release_resident`] on this weight's blocks.
    pub fn release_resident(&self) {
        self.bytes.release_resident();
    }

    /// Read this weight's blocks in ahead of use ([`Blocks::prefetch`]):
    /// one advice where the rows lie end to end, else one a row, so a
    /// column window of a wider weight does not pull its neighbours'
    /// inputs in with it. Returns the bytes advised.
    pub fn prefetch(&self) -> u64 {
        if self.contiguous() {
            return self.bytes.prefetch();
        }
        (0..self.out).map(|o| self.bytes.prefetch_range(o * self.pitch..o * self.pitch + self.row_bytes())).sum()
    }

    fn row_bytes(&self) -> usize {
        self.inp / self.kind.block() * self.kind.block_bytes()
    }

    /// The file's blocks, as stored.
    ///
    /// # Panics
    /// The rows have others' inputs between them ([`Self::split_cols`]).
    #[must_use]
    pub fn raw(&self) -> &[u8] {
        assert!(self.contiguous(), "a window of a weight's inputs is not one run of blocks");
        &self.bytes
    }

    /// Where its bytes are, between those of other inputs too.
    #[cfg(test)]
    pub(super) fn place(&self) -> std::ops::Range<*const u8> {
        self.bytes.as_ptr_range()
    }

    /// Stored bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.out * self.row_bytes()
    }

    /// The weight dequantized exactly as the file defines it, burn layout
    /// `[in, out]` (row-major).
    #[must_use]
    pub fn dequantize_in_out(&self) -> Vec<f32> {
        use rayon::prelude::*;
        // Transposed in parallel, a few input columns at a time (a straight
        // double loop misses the cache on every store).
        const COLS: usize = 16;
        // Chunks between two looks at whether the tune this is for is wanted.
        const LOOK: usize = 32;
        let rows = self.dequantize_out_in();
        let mut t = vec![0f32; rows.len()];
        for (l, t) in t.chunks_mut(self.out * COLS * LOOK).enumerate() {
            crate::init::checkpoint();
            t.par_chunks_mut(self.out * COLS).enumerate().for_each(|(b, dst)| {
                let from = (l * LOOK + b) * COLS;
                for (o, row) in rows.chunks_exact(self.inp).enumerate() {
                    for (i, v) in row[from..].iter().take(COLS).enumerate() {
                        dst[i * self.out + o] = *v;
                    }
                }
            });
        }
        t
    }

    /// The weight dequantized as the file defines it, GGUF layout
    /// `[out, in]`, rows in parallel.
    #[must_use]
    pub fn dequantize_out_in(&self) -> Vec<f32> {
        use rayon::prelude::*;
        // Rows between two looks at whether the tune this is for is wanted.
        const LOOK: usize = 8192;
        let mut v = vec![0f32; self.out * self.inp];
        for (at, v) in v.chunks_mut(self.inp * LOOK).enumerate() {
            crate::init::checkpoint();
            v.par_chunks_mut(self.inp).enumerate().for_each(|(o, dst)| {
                let row = crate::gguf::dequantize(self.kind.ggml(), self.row(at * LOOK + o)).expect("whole blocks");
                dst.copy_from_slice(&row);
            });
        }
        v
    }

    /// `y[m, out] = x[m, in] · Wᵀ` with f32 activations: tiles of output
    /// rows dequantized (exactly as the file defines them) into a per-task
    /// buffer and multiplied by an f32 micro-GEMM — no whole-weight copy.
    #[must_use]
    pub fn matmul_dequant(&self, x: &[f32], m: usize) -> Vec<f32> {
        use rayon::prelude::*;
        const TILE: usize = 64;
        assert_eq!(x.len(), m * self.inp, "activation shape");
        let (inp, out) = (self.inp, self.out);
        let mut y = vec![0f32; m * out];
        let yp = y.as_mut_ptr() as usize;
        (0..out.div_ceil(TILE)).into_par_iter().for_each(|t| {
            let o0 = t * TILE;
            let nt = TILE.min(out - o0);
            let decoded = |b: &[u8]| crate::gguf::dequantize(self.kind.ggml(), b).expect("whole blocks");
            let tile = if self.contiguous() { decoded(&self.bytes[self.span(&(o0..o0 + nt))]) } else { (o0..o0 + nt).flat_map(|o| decoded(self.row(o))).collect() };
            // SAFETY: each task writes only columns [o0, o0+nt) of `y`.
            unsafe { tile_product(x, &tile, [m, inp, nt], (yp as *mut f32).add(o0), out) };
        });
        y
    }

    /// Add to `y [_, out]` what the blocks `of` an input give, as floats.
    fn add_blocks(&self, of: &Peaks, y: &mut [f32]) {
        use rayon::prelude::*;
        const TILE: usize = 64;
        if of.0.is_empty() {
            return;
        }
        assert!(y.len().is_multiple_of(self.out) && of.rows() <= y.len() / self.out, "a row of the answer");
        let yp = y.as_mut_ptr() as usize;
        (0..self.out.div_ceil(TILE)).into_par_iter().for_each(|t| {
            let o0 = t * TILE;
            // SAFETY: only this task writes these columns of `y`.
            unsafe { self.add_blocks_to(of, o0, TILE.min(self.out - o0), yp as *mut f32) };
        });
    }

    /// [`Self::add_blocks`] to the columns `[o0, o0 + n)` of the answer at `y`.
    ///
    /// # Safety
    /// `y` holds [`Peaks::rows`] rows of `out` floats, of which nobody else
    /// touches those columns.
    unsafe fn add_blocks_to(&self, of: &Peaks, o0: usize, n: usize, y: *mut f32) {
        let (bl, bytes) = (self.kind.block(), self.kind.block_bytes());
        let (mut raw, mut part) = (Vec::with_capacity(n * bytes), Vec::new());
        for (b, rows, x) in &of.0 {
            raw.clear();
            (o0..o0 + n).for_each(|o| raw.extend_from_slice(&self.row(o)[b * bytes..(b + 1) * bytes]));
            let tile = crate::gguf::dequantize(self.kind.ggml(), &raw).expect("whole blocks");
            part.clear();
            part.resize(rows.len() * n, 0f32);
            // SAFETY: `part` is this call's, [rows, n].
            unsafe { tile_product(x, &tile, [rows.len(), bl, n], part.as_mut_ptr(), n) };
            for (&r, part) in rows.iter().zip(part.chunks_exact(n)) {
                // SAFETY: the caller's.
                let y = unsafe { std::slice::from_raw_parts_mut(y.add(r * self.out + o0), n) };
                y.iter_mut().zip(part).for_each(|(y, v)| *y += v);
            }
        }
    }

    /// [`Self::matmul`] through the panel GEMM ([`panel`]), when this CPU
    /// and block kind have one.
    #[must_use]
    pub fn matmul_gemm(&self, x: &[f32], m: usize) -> Option<Vec<f32>> {
        assert_eq!(x.len(), m * self.inp, "activation shape");
        panel::gemm(self, x, m, None)
    }

    /// Does [`Self::matmul_gemm`] run here?
    #[must_use]
    pub fn has_gemm(&self) -> bool {
        panel::available()
    }

    /// `y[m, out] = x[m, in] · Wᵀ` on the host.
    #[must_use]
    pub fn matmul(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.inp, "activation shape");
        let mut y = vec![0f32; m * self.out];
        Acts::with_cached(self.kind, x, m, self.inp, |a| simd::rows(&mut [group::Job { w: self, a, y: &mut y }]));
        y
    }
}

/// `x [m, inp] · tileᵀ`, `tile` `nt` rows of `inp`, into `nt` columns of the
/// `[m, out]` floats at `y`.
///
/// # Safety
/// `y` holds `m` rows `out` apart with `nt` columns nobody else touches.
pub(super) unsafe fn tile_product(x: &[f32], tile: &[f32], [m, inp, nt]: [usize; 3], y: *mut f32, out: usize) {
    assert!(x.len() == m * inp && tile.len() == nt * inp, "a tile's shape");
    #[cfg(target_vendor = "apple")]
    // SAFETY: the caller's.
    unsafe {
        crate::apple::product_into(x, tile, [m, inp, nt], y, out);
    }
    #[cfg(not(target_vendor = "apple"))]
    // SAFETY: the caller's; strides describe `x` [m, inp], `tile`ᵀ [inp, nt]
    // and `y`.
    unsafe {
        gemm::gemm(m, nt, inp, y, 1, out as isize, false, x.as_ptr(), 1, inp as isize, tile.as_ptr(), inp as isize, 1, 0.0, 1.0, false, false, false, gemm::Parallelism::None);
    }
}

/// The last activation rows this thread quantized, with the f32 input they
/// came from. Projections that read the same input back to back (q/k/v,
/// gate/up, every expert of a token) quantize it once: the next call
/// compares the input bit for bit (cheaper than re-quantizing) and reuses
/// the blocks, which are a pure function of that input. The buffers are
/// kept between calls, so the decode hot path does not allocate them.
struct ActCache {
    /// `true`: `Q8_0` blocks; `false`: `Q8_K`.
    q80: bool,
    m: usize,
    inp: usize,
    x: Vec<f32>,
    acts: Acts,
    valid: bool,
}

/// Largest input (floats) [`ActCache`] holds: a few decode rows of the
/// widest projection inputs (bounds per-thread memory to ~1 MB with blocks).
const ACT_CACHE_MAX_FLOATS: usize = 1 << 16;

thread_local! {
    static ACT_CACHE: std::cell::RefCell<Option<ActCache>> = const { std::cell::RefCell::new(None) };
}

/// A block of an input: `(row, block)` and its values.
type Peak = (usize, usize, Vec<f32>);

/// Blocks taken out of an input ([`Acts::take_peaks`]): of each block of a
/// weight's inputs the rows that have it, ascending, and their values one
/// behind the other.
struct Peaks(Vec<(usize, Vec<usize>, Vec<f32>)>);

impl Peaks {
    /// `of`, ascending by row, of rows `blocks` long.
    fn of(of: Vec<Peak>, blocks: usize) -> Self {
        let mut at = vec![(Vec::new(), Vec::new()); blocks];
        for (r, b, x) in of {
            at[b].0.push(r);
            at[b].1.extend(x);
        }
        Self(at.into_iter().enumerate().filter(|(_, (r, _))| !r.is_empty()).map(|(b, (r, x))| (b, r, x)).collect())
    }

    /// One more than the last row any is of.
    fn rows(&self) -> usize {
        self.0.iter().filter_map(|(_, r, _)| r.last()).max().map_or(0, |r| r + 1)
    }
}

/// An input `[m, inp]` as the panels read it, for every weight of a kind that
/// rounds alike.
pub(super) struct Rounded {
    acts: panel::BlockActs,
    peaks: Peaks,
    pub(super) m: usize,
    inp: usize,
}

impl Rounded {
    /// Do inputs for the two read the same?
    pub(super) fn alike(a: Kind, b: Kind) -> bool {
        a == b || a.is_flat() && b.is_flat() || matches!((a, b), (Kind::Q4K | Kind::Q5K, Kind::Q4K | Kind::Q5K))
    }

    /// `x [m, inp]`, made for blocks of `kind`.
    pub(super) fn new(kind: Kind, mut x: Vec<f32>, inp: usize) -> Self {
        let peaks = Acts::take_peaks(kind, &mut x, inp);
        Self::after(kind, &x, inp, peaks)
    }

    /// The input whose row `r` `row` writes over zeros.
    pub(super) fn made(kind: Kind, m: usize, inp: usize, row: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Self {
        use rayon::prelude::*;
        let mut x = room(m * inp);
        // SAFETY: room for them, any bits are floats, and every row is zeroed
        // before it is read.
        #[allow(clippy::uninit_vec)]
        unsafe {
            x.set_len(m * inp);
        }
        let rows = x.par_chunks_exact_mut(inp).with_min_len(4).enumerate();
        let peaks = rows
            .flat_map_iter(|(r, x)| {
                x.fill(0.0);
                row(r, x);
                Acts::take_row_peaks(kind, r, x)
            })
            .collect();
        let y = Self::after(kind, &x, inp, Peaks::of(peaks, inp / kind.block()));
        give_back(x);
        y
    }

    /// `x [m, inp]` without its `peaks`.
    fn after(kind: Kind, x: &[f32], inp: usize, peaks: Peaks) -> Self {
        let mut acts = panel::BlockActs::default();
        let m = x.len() / inp;
        acts.fill(kind, x, m, inp);
        Self { acts, peaks, m, inp }
    }
}

#[cfg(test)]
thread_local! {
    static PANELS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` as if every shape's race had gone to the panels.
#[cfg(test)]
pub(super) fn with_panels<T>(f: impl FnOnce() -> T) -> T {
    PANELS.set(true);
    let y = f();
    PANELS.set(false);
    y
}

/// Buffers of the prompt products between two layers. Several of 8 MB are in
/// use at once, and fresh ones are given back and zeroed anew by the system
/// for every layer.
static ROOM: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` floats, the smallest that has it.
fn room(n: usize) -> Vec<f32> {
    let mut held = ROOM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let best = (0..held.len()).filter(|&i| held[i].capacity() >= n).min_by_key(|&i| held[i].capacity());
    let mut v = best.map_or_else(Vec::new, |i| held.swap_remove(i));
    drop(held);
    v.clear();
    v.reserve_exact(n);
    v
}

/// Keep `v` for the next [`room`].
pub(super) fn give_back(v: Vec<f32>) {
    /// Largest of them (floats), and how many: a layer's `gate`, `up` and
    /// the columns between, of its experts and those beside them.
    const MOST: (usize, usize) = (1 << 22, 8);
    let mut held = ROOM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if v.capacity() <= MOST.0 && held.len() < MOST.1 {
        held.push(v);
    }
}

/// Is a prompt of `m` rows multiplied with `w` through the panels, as raced
/// for its shape ([`Site::forward`])? `false` too while it was not raced.
pub(super) fn by_panels(w: &KQuantWeight, m: usize) -> bool {
    if m < 2 || !crate::flex::switches::int_prefill_on() || !w.has_gemm() {
        return false;
    }
    #[cfg(test)]
    if PANELS.get() {
        return true;
    }
    super::launch::known(&host_route_shape(w.kind, w.inp, w.out, route_bucket(m), &crate::backend::cpu_device())) == Some([3, 0, 0])
}

/// Every weight times its input, `[m, out]` each, in one parallel job. The
/// caller asked [`by_panels`].
pub(super) fn products(of: &[(&KQuantWeight, &Rounded)]) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let mut ys: Vec<Vec<f32>> = of.iter().map(|(w, x)| room(x.m * w.out)).collect();
    let at: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
    let tasks: Vec<(usize, usize)> = of.iter().enumerate().flat_map(|(i, (w, _))| (0..w.out).step_by(panel::NR).map(move |o| (i, o))).collect();
    tasks.par_iter().for_each_init(panel::Panel::default, |p, &(i, o0)| {
        let (w, x) = of[i];
        assert!(x.inp == w.inp && x.peaks.rows() <= x.m, "activation shape");
        // SAFETY: tasks own disjoint columns of the answers, each with room
        // for `m` rows of `out`, which outlive the loop; the panel writes all
        // of them before the peaks are added.
        unsafe {
            panel::tile(w, &x.acts, p, o0, at[i] as *mut f32);
            w.add_blocks_to(&x.peaks, o0, panel::NR.min(w.out - o0), at[i] as *mut f32);
        }
    });
    // SAFETY: room reserved above, and every column written.
    ys.iter_mut().zip(of).for_each(|(y, (w, x))| unsafe { y.set_len(x.m * w.out) });
    ys
}

/// Q8 activation rows (`Q8_K` for the k-quants, `Q8_0` for `Q8_0`).
pub(crate) struct Acts {
    /// Rows the kernels multiply: the rows, then what 8 bits left of each
    /// ([`Self::left`]), and once more where that is not enough
    /// ([`Self::coarse`]). The products are added.
    m: usize,
    /// What each row was taken apart into: 2 or 3.
    parts: usize,
    /// Blocks per row.
    nb: usize,
    qs: Vec<i8>,
    d: Vec<f32>,
    /// `Q8_K` only: 16-value sums, 16 per block.
    bsums: Vec<i32>,
    /// The rows in 16 bits, instead of all of the above but the counts.
    wide: Option<wide::Wide>,
}

/// Adding 1.5 * 2^23 rounds to the nearest integer, ties to even, and leaves
/// it in the low mantissa bits (ggml's `nearest_int`). `v.round() as i8` says
/// the same, but its saturation and NaN checks cost 2 to 3 times the loop.
const ROUND: f32 = 12_582_912.0;

/// `v` to the nearest integer, ties to even; `|v|` at most 127 and a
/// rounding error.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn nearest_even(v: f32) -> i8 {
    (v + ROUND).to_bits() as i8
}

/// [`nearest_even`] with ties away from zero, as C's `roundf`.
#[inline(always)]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::float_cmp)]
fn nearest_away(v: f32) -> i8 {
    let shifted = v + ROUND;
    let rest = v - (shifted - ROUND); // exact
    let up = i32::from(rest == 0.5 && v > 0.0) - i32::from(rest == -0.5 && v < 0.0);
    (shifted.to_bits() as i32 + up) as i8
}

/// The largest magnitude in `x`, whose length is a multiple of 16.
#[inline(always)]
fn amax(x: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    for c in x.as_chunks::<16>().0 {
        for (l, v) in lanes.iter_mut().zip(c) {
            *l = if v.abs() > *l { v.abs() } else { *l };
        }
    }
    lanes.iter().fold(0f32, |a, &v| if v > a { v } else { a })
}

impl Acts {
    /// Runs `f` on `x` quantized for `kind`, reusing this thread's last
    /// quantization when the input is bit-identical ([`ActCache`]).
    fn with_cached<R>(kind: Kind, x: &[f32], m: usize, inp: usize, f: impl FnOnce(&Acts) -> R) -> R {
        let q80 = kind.is_flat();
        // Only decode-sized inputs are cached: a prefill-sized miss would
        // pay a full compare and copy, and every pool thread would keep
        // m·inp floats alive. Above the cap, quantize without the cache.
        if x.len() > ACT_CACHE_MAX_FLOATS {
            return f(&Self::of(kind, x, m, inp));
        }
        ACT_CACHE.with(|c| {
            let Ok(mut c) = c.try_borrow_mut() else {
                // Re-entered (cannot happen from the kernels): no cache.
                return f(&Self::of(kind, x, m, inp));
            };
            let hit = c.as_ref().is_some_and(|c| {
                c.valid && c.q80 == q80 && c.m == m && c.inp == inp && c.x.len() == x.len()
                    && c.x.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if !hit {
                match c.as_mut() {
                    Some(e) => {
                        e.valid = false;
                        e.x.clear();
                        e.x.extend_from_slice(x);
                        e.acts.refill(kind, x, m, inp);
                        e.q80 = q80;
                        e.m = m;
                        e.inp = inp;
                        e.valid = true;
                    }
                    None => {
                        *c = Some(ActCache { q80, m, inp, x: x.to_vec(), acts: Self::of(kind, x, m, inp), valid: true });
                    }
                }
            }
            f(&c.as_ref().expect("filled above").acts)
        })
    }

    fn quantize(kind: Kind, x: &[f32], m: usize, inp: usize) -> Self {
        let mut a = Self { m: 0, parts: 2, nb: 0, qs: Vec::new(), d: Vec::new(), bsums: Vec::new(), wide: None };
        a.requantize(kind, x, m, inp);
        a
    }

    /// The rows these stand for.
    const fn rows(&self) -> usize {
        self.m / self.parts
    }

    /// What 8 bits, blocks `qs` of steps `d`, leave of `x`.
    ///
    /// 8 bits have one step for a whole block, a 127th of its largest value. A
    /// few large values leave the others less than half a step: they are gone,
    /// though together they may be what the row says (the gated output of a
    /// short convolution lost 71 values in 100, and that one product moved the
    /// model's answers by up to 8 nats, while its perplexity got better).
    /// Rounding only the rows that lose much is not enough: a first layer that
    /// lost no value at all still moved them by 0.4. So every row goes through
    /// the kernels twice, the second time as this, whose step is a 254th of
    /// the first's. They unpack a weight once for both, which costs little
    /// beside reading it. (A prompt's panels cost twice as much for it, so they
    /// take one part and floats where that is too little: [`Self::take_peaks`].)
    fn left(kind: Kind, x: &[f32], qs: &[i8], d: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        let bl = kind.block();
        let mut left = vec![0f32; x.len()];
        let one = |((l, x), (q, &d)): ((&mut [f32], &[f32]), (&[i8], &f32))| {
            for ((l, x), &q) in l.iter_mut().zip(x).zip(q) {
                *l = f32::from(q).mul_add(-d, *x);
            }
        };
        if x.len() >= 1 << 16 {
            left.par_chunks_mut(bl).zip(x.par_chunks(bl)).zip(qs.par_chunks(bl).zip(d)).with_min_len(64).for_each(one);
        } else {
            left.chunks_mut(bl).zip(x.chunks(bl)).zip(qs.chunks(bl).zip(d)).for_each(one);
        }
        left
    }

    /// Did the first of two parts say nothing of half the values of a block of
    /// `x`? `d` are the second's steps, 127 of which are all it can say.
    ///
    /// One value is hundreds or thousands of times the others then, and these
    /// have the second part alone, or less. One row of LFM2.5's in 16 is so
    /// (an output of its short convolutions had a value 13,854 times its
    /// block's median), and few of other models' (Qwen2.5, Gemma 3: 1 in 200).
    /// With two parts for all, LFM2.5 was up to 0.054 nats from what unrounded
    /// rows say; with a third for these 0.009; with three for all, 0.0001.
    fn coarse(kind: Kind, x: &[f32], d: &[f32]) -> bool {
        let bl = kind.block();
        let below = |(x, d): (&[f32], &f32)| {
            let least = 128.0 * d.abs();
            x.iter().map(|v| u32::from(*v != 0.0 && v.abs() < least)).sum::<u32>()
        };
        x.chunks_exact(bl).zip(d).any(|b| below(b) as usize > bl / 2)
    }

    /// How far above a block's mean value its largest may be for one part of 8
    /// bits. A step is a 127th of the largest, and rounding to it is off by
    /// 0.29 of a step: at 20 times the mean that is 4.5% of it.
    ///
    /// From its floats, over 128 positions, LFM2.5 350M was up to 7.9 nats
    /// (mean 0.38 over the eight likeliest next tokens) with no limit, 1.3
    /// (0.12) with this one and 1.0 (0.07) with 8, which takes 1.6 times as
    /// long (this one 1.05 times).
    const PEAK: f32 = 20.0;

    /// Take the blocks of `x [_, inp]` out (zeros stay) that one part of 8 bits
    /// says too little of, those whose largest value is more than
    /// [`Self::PEAK`] times their mean one: `(row, block)` and values of each.
    ///
    /// They are few (1 in 100 of what the experts read, 1 in 4 of a short
    /// convolution's gated values), but a third of the rows have one.
    fn take_peaks(kind: Kind, x: &mut [f32], inp: usize) -> Peaks {
        use rayon::prelude::*;
        let at = x.par_chunks_exact_mut(inp.max(1)).with_min_len(16).enumerate().flat_map_iter(|(r, x)| Self::take_row_peaks(kind, r, x)).collect();
        Peaks::of(at, inp / kind.block())
    }

    /// [`Self::take_peaks`] of row `r` alone.
    fn take_row_peaks(kind: Kind, r: usize, x: &mut [f32]) -> impl Iterator<Item = Peak> {
        let bl = kind.block();
        x.chunks_exact_mut(bl).enumerate().filter_map(move |(b, x)| {
            let mean = x.iter().map(|v| v.abs()).sum::<f32>() / bl as f32;
            (amax(x) > Self::PEAK * mean).then(|| {
                let v = x.to_vec();
                x.fill(0.0);
                (r, b, v)
            })
        })
    }

    /// [`Self::quantize`] (for tests and the kernels of 8 bits) into this value's buffers (grown, never shrunk).
    fn requantize(&mut self, kind: Kind, x: &[f32], m: usize, inp: usize) {
        let bl = kind.block();
        let nb = inp / bl;
        fn reset<T: Copy>(v: &mut Vec<T>, n: usize, z: T) {
            v.clear();
            v.resize(n, z);
        }
        let sums = if kind.is_flat() { 0 } else { m * nb * 16 };
        reset(&mut self.qs, 2 * m * inp, 0i8);
        reset(&mut self.d, 2 * m * nb, 0f32);
        reset(&mut self.bsums, 2 * sums, 0i32);
        (self.m, self.parts) = (2 * m, 2);
        self.nb = nb;
        let ((q, q2), (d, d2), (s, s2)) = (self.qs.split_at_mut(m * inp), self.d.split_at_mut(m * nb), self.bsums.split_at_mut(sums));
        Self::fill_rows(kind, x, inp, q, d, s);
        let left = Self::left(kind, x, q, d);
        Self::fill_rows(kind, &left, inp, q2, d2, s2);
        if Self::coarse(kind, x, d2) {
            let left = Self::left(kind, &left, q2, d2);
            self.qs.resize(3 * m * inp, 0);
            self.d.resize(3 * m * nb, 0.0);
            self.bsums.resize(3 * sums, 0);
            (self.m, self.parts) = (3 * m, 3);
            Self::fill_rows(kind, &left, inp, &mut self.qs[2 * m * inp..], &mut self.d[2 * m * nb..], &mut self.bsums[2 * sums..]);
        }
    }

    /// The rows of `x`, a prompt's in parallel (each row's blocks are
    /// independent; the values are the same as the serial fill).
    fn fill_rows(kind: Kind, x: &[f32], inp: usize, qs: &mut [i8], d: &mut [f32], bsums: &mut [i32]) {
        use rayon::prelude::*;
        if x.len() == inp || x.len() < 1 << 16 {
            quantize_acts(kind, x, qs, d, bsums);
            return;
        }
        let nb = inp / kind.block();
        let rows = x.par_chunks(inp).zip(qs.par_chunks_mut(inp)).zip(d.par_chunks_mut(nb));
        if bsums.is_empty() {
            rows.for_each(|((x, q), d)| quantize_acts(kind, x, q, d, &mut []));
        } else {
            rows.zip(bsums.par_chunks_mut(nb * 16)).for_each(|(((x, q), d), s)| quantize_acts(kind, x, q, d, s));
        }
    }
}

/// ggml's `quantize_row_q8_0_ref` as file bytes: `x` (whole blocks of 32)
/// to Q8_0 blocks, each an f16 scale `amax/127` and 32 signed bytes.
pub(crate) fn q8_0_bytes(x: &[f32]) -> Vec<u8> {
    assert!(x.len().is_multiple_of(32), "Q8_0 rows are whole blocks of 32");
    let n = x.len() / 32;
    let (mut qs, mut d) = (vec![0i8; x.len()], vec![0f32; n]);
    quantize_acts(Kind::Q80, x, &mut qs, &mut d, &mut []);
    let mut out = Vec::with_capacity(n * 34);
    for (b, q) in qs.chunks_exact(32).enumerate() {
        out.extend_from_slice(&half::f16::from_f32(d[b]).to_le_bytes());
        out.extend(q.iter().map(|&v| v.to_le_bytes()[0]));
    }
    out
}

crate::flex::elementwise::simd! {
    /// ggml's activation quantization (`quantize_row_q8_0_ref` /
    /// `quantize_row_q8_K_ref`), block by block.
    fn quantize_acts(kind: Kind, x: &[f32], qs: &mut [i8], d: &mut [f32], bsums: &mut [i32]) {
        let bl = kind.block();
        for (b, (xb, qb)) in x.chunks_exact(bl).zip(qs.chunks_exact_mut(bl)).enumerate() {
            if kind.is_flat() {
                // quantize_row_q8_0_ref: d = amax/127 stored as f16.
                let dd = amax(xb) / 127.0;
                let id = if dd == 0.0 { 0.0 } else { 1.0 / dd };
                for (q, v) in qb.iter_mut().zip(xb) {
                    *q = nearest_away(v * id);
                }
                d[b] = f32::from(half::f16::from_f32(dd));
            } else {
                // quantize_row_q8_K_ref.
                let amax = amax(xb);
                if amax == 0.0 {
                    continue;
                }
                // The first value of that magnitude, with its sign.
                let max = xb.iter().copied().find(|v| v.abs() == amax).unwrap_or(amax);
                let iscale = -127.0 / max;
                for (q, v) in qb.iter_mut().zip(xb) {
                    *q = nearest_even(iscale * v);
                }
                for (j, s) in bsums[b * 16..b * 16 + 16].iter_mut().enumerate() {
                    *s = qb[j * 16..j * 16 + 16].iter().map(|&q| i32::from(q)).sum();
                }
                d[b] = 1.0 / iscale;
            }
        }
    }
}

/// The weight block `blk` unpacked to integer values in activation order,
/// with its sub-block scales.
struct Unpacked {
    q: [i8; QK],
    /// Q4K/Q5K: 8 scales, Q6K: 16 scales.
    sc: [i32; 16],
    /// Q4K/Q5K: 8 mins.
    mn: [i32; 8],
    d: f32,
    dmin: f32,
}

#[inline(always)]
fn f16(b: &[u8]) -> f32 {
    f32::from(half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
}

#[inline(always)]
fn scale_min_k4(s: &[u8], j: usize) -> (i32, i32) {
    if j < 4 {
        (i32::from(s[j] & 63), i32::from(s[j + 4] & 63))
    } else {
        (
            i32::from((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4)),
            i32::from((s[j + 4] >> 4) | ((s[j] >> 6) << 4)),
        )
    }
}

#[inline(always)]
fn unpack(kind: Kind, b: &[u8], u: &mut Unpacked) {
    match kind {
        Kind::Q4K | Kind::Q5K => {
            u.d = f16(&b[0..2]);
            u.dmin = f16(&b[2..4]);
            let scales = &b[4..16];
            for j in 0..8 {
                let (s, m) = scale_min_k4(scales, j);
                u.sc[j] = s;
                u.mn[j] = m;
            }
            let (qh, qs): (&[u8], &[u8]) = if kind == Kind::Q5K {
                (&b[16..48], &b[48..176])
            } else {
                (&[], &b[16..144])
            };
            for c in 0..4 {
                let q = &qs[c * 32..c * 32 + 32];
                let (lo, hi) = u.q[c * 64..c * 64 + 64].split_at_mut(32);
                for l in 0..32 {
                    lo[l] = (q[l] & 0x0F) as i8;
                    hi[l] = (q[l] >> 4) as i8;
                }
                if kind == Kind::Q5K {
                    let (u1, u2) = (1u8 << (2 * c), 2u8 << (2 * c));
                    for l in 0..32 {
                        lo[l] += if qh[l] & u1 != 0 { 16 } else { 0 };
                        hi[l] += if qh[l] & u2 != 0 { 16 } else { 0 };
                    }
                }
            }
        }
        Kind::Q6K => {
            let (ql, rest) = b.split_at(128);
            let (qh, rest) = rest.split_at(64);
            let (sc, dd) = rest.split_at(16);
            u.d = f16(dd);
            for (j, s) in sc.iter().enumerate() {
                u.sc[j] = i32::from(*s as i8);
            }
            for h in 0..2 {
                let (ql, qh) = (&ql[h * 64..h * 64 + 64], &qh[h * 32..h * 32 + 32]);
                let y = &mut u.q[h * 128..h * 128 + 128];
                for l in 0..32 {
                    y[l] = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8 - 32;
                    y[l + 32] = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    y[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    y[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                }
            }
        }
        Kind::Q80 | Kind::Q40 | Kind::Q50 | Kind::Mxfp4 => unreachable!("dotted per 32-block"),
    }
}

/// The 32 whole numbers of a block of a flat kind ([`Kind::is_flat`]).
#[inline(always)]
fn flat(kind: Kind, b: &[u8]) -> [i8; 32] {
    let mut v = [0i8; 32];
    match kind {
        Kind::Q40 => {
            for (j, &c) in b[2..18].iter().enumerate() {
                v[j] = (c & 0x0F) as i8 - 8;
                v[j + 16] = (c >> 4) as i8 - 8;
            }
        }
        Kind::Q50 => {
            let high = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            for (j, &c) in b[6..22].iter().enumerate() {
                v[j] = ((c & 0x0F) | ((high >> j & 1) << 4) as u8) as i8 - 16;
                v[j + 16] = ((c >> 4) | ((high >> (j + 16) & 1) << 4) as u8) as i8 - 16;
            }
        }
        Kind::Mxfp4 => {
            for (j, &c) in b[1..17].iter().enumerate() {
                v[j] = crate::gguf::MXFP4_VALUES[usize::from(c & 0x0F)];
                v[j + 16] = crate::gguf::MXFP4_VALUES[usize::from(c >> 4)];
            }
        }
        _ => v.copy_from_slice(bytemuck_i8(&b[2..34])),
    }
    v
}

/// A flat block's scale: the f16 every flat kind opens with, or `MXFP4`'s
/// E8M0 exponent byte.
#[inline(always)]
pub(super) fn flat_scale(kind: Kind, b: &[u8]) -> f32 {
    if kind == Kind::Mxfp4 { crate::gguf::mxfp4_scale(b[0]) } else { f16(&b[0..2]) }
}

/// [`flat`] in one register.
///
/// # Safety
/// `b` addresses a block of `kind`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::cast_ptr_alignment)]
unsafe fn flat_avx2(kind: Kind, b: *const u8) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // SAFETY: each load is inside the block, whose size the kind says.
    unsafe {
        let halves = |p: *const u8| {
            let v = _mm_loadu_si128(p.cast());
            _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(v), v), _mm256_set1_epi8(0x0F))
        };
        match kind {
            Kind::Mxfp4 => {
                // The E2M1 table in each 128-bit lane; pshufb indexes it
                // by the nibble itself.
                let table = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
                _mm256_shuffle_epi8(table, halves(b.add(1)))
            }
            Kind::Q40 => _mm256_sub_epi8(halves(b.add(2)), _mm256_set1_epi8(8)),
            Kind::Q50 => {
                // Every value's bit in a byte of its own; where it is clear
                // the number is 16 less.
                let high = _mm256_set1_epi32(b.add(2).cast::<i32>().read_unaligned());
                let from = _mm256_setr_epi64x(0, 0x0101_0101_0101_0101, 0x0202_0202_0202_0202, 0x0303_0303_0303_0303);
                let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201_u64.cast_signed());
                let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(high, from), bit), bit);
                _mm256_or_si256(halves(b.add(6)), _mm256_andnot_si256(set, _mm256_set1_epi8(0xF0_u8.cast_signed())))
            }
            _ => _mm256_loadu_si256(b.add(2).cast()),
        }
    }
}

/// [`flat`] in two registers.
///
/// # Safety
/// `b` addresses a block of `kind`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn flat_neon(kind: Kind, b: *const u8) -> (std::arch::aarch64::int8x16_t, std::arch::aarch64::int8x16_t) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline; each load is inside the block.
    unsafe {
        match kind {
            Kind::Mxfp4 => {
                let table = vld1q_s8(crate::gguf::MXFP4_VALUES.as_ptr());
                let v = vld1q_u8(b.add(1));
                (vtbl1q_s8(table, vandq_u8(v, vdupq_n_u8(0x0F))), vtbl1q_s8(table, vshrq_n_u8::<4>(v)))
            }
            Kind::Q40 => {
                let (v, eight) = (vld1q_u8(b.add(2)), vdupq_n_s8(8));
                (vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F))), eight), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), eight))
            }
            Kind::Q50 => {
                let v = vld1q_u8(b.add(6));
                let bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                // Where its high bit is clear a number is 16 less.
                let with = |low: uint8x16_t, h: *const u8| {
                    let high = vcombine_u8(vdup_n_u8(*h), vdup_n_u8(*h.add(1)));
                    vreinterpretq_s8_u8(vorrq_u8(low, vbicq_u8(vdupq_n_u8(0xF0), vtstq_u8(high, bit))))
                };
                (with(vandq_u8(v, vdupq_n_u8(0x0F)), b.add(2)), with(vshrq_n_u8::<4>(v), b.add(4)))
            }
            _ => (vld1q_s8(b.add(2).cast()), vld1q_s8(b.add(18).cast())),
        }
    }
}

#[inline(always)]
fn idot<const N: usize>(a: &[i8], b: &[i8]) -> i32 {
    let (a, b) = (&a[..N], &b[..N]);
    let mut s = 0i32;
    for j in 0..N {
        s += i32::from(a[j]) * i32::from(b[j]);
    }
    s
}

/// Four f16 as f32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn half4(v: std::arch::aarch64::uint16x4_t) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `fcvtl` from half to single is in every aarch64, and reads
    // registers alone.
    unsafe {
        let y: std::arch::aarch64::float32x4_t;
        std::arch::asm!("fcvtl {y:v}.4s, {x:v}.4h", x = in(vreg) v, y = lateout(vreg) y, options(pure, nomem, nostack));
        y
    }
}

/// One unpacked k-quant block against one activation block.
#[inline(always)]
fn kblock_dot(kind: Kind, u: &Unpacked, aq: &[i8], ad: f32, bs: &[i32]) -> f32 {
    match kind {
        Kind::Q6K => {
            let mut isum = 0i32;
            for g in 0..16 {
                isum += u.sc[g] * idot::<16>(&u.q[g * 16..], &aq[g * 16..]);
            }
            u.d * ad * isum as f32
        }
        _ => {
            let (mut isum, mut msum) = (0i32, 0i32);
            for j in 0..8 {
                isum += u.sc[j] * idot::<32>(&u.q[j * 32..], &aq[j * 32..]);
                msum += u.mn[j] * (bs[2 * j] + bs[2 * j + 1]);
            }
            u.d * ad * isum as f32 - u.dmin * ad * msum as f32
        }
    }
}

/// Output rows `[o0, o0 + n)` for every activation row; `y` is
/// `[m, out]`, written through `put(row, col, value)`.
#[inline(always)]
fn rows_generic(
    w: &KQuantWeight,
    a: &Acts,
    o0: usize,
    n: usize,
    put: &mut dyn FnMut(usize, usize, f32),
) {
    let bb = w.kind.block_bytes();
    let inp = w.inp;
    let mut acc: SmallVec<[f32; 8]> = smallvec![0f32; a.m];
    let mut u = Unpacked {
        q: [0; QK],
        sc: [0; 16],
        mn: [0; 8],
        d: 0.0,
        dmin: 0.0,
    };
    for o in o0..o0 + n {
        let row = w.row(o);
        acc.iter_mut().for_each(|v| *v = 0.0);
        for b in 0..a.nb {
            let blk = &row[b * bb..(b + 1) * bb];
            if w.kind.is_flat() {
                let wd = flat_scale(w.kind, blk);
                let wq = &flat(w.kind, blk);
                for (r, s) in acc.iter_mut().enumerate() {
                    let aq = &a.qs[r * inp + b * 32..];
                    *s += idot::<32>(wq, aq) as f32 * (wd * a.d[r * a.nb + b]);
                }
            } else {
                unpack(w.kind, blk, &mut u);
                for (r, s) in acc.iter_mut().enumerate() {
                    let aq = &a.qs[r * inp + b * QK..];
                    let bs = if a.bsums.is_empty() {
                        &[][..]
                    } else {
                        &a.bsums[(r * a.nb + b) * 16..]
                    };
                    *s += kblock_dot(w.kind, &u, aq, a.d[r * a.nb + b], bs);
                }
            }
        }
        for (r, s) in acc.iter().enumerate() {
            put(r, o, *s);
        }
    }
}

/// [`rows_generic`] in AVX2, ggml's scheme: each weight block is unpacked
/// once (nibbles and high bits in SIMD) to unsigned values with its scale
/// vectors, then dotted against every activation row (`vpmaddubsw` on the
/// unsigned weights against the i8 activations, `vpmaddwd` by the
/// sub-block scales), so an extra row costs only its dots. The integer
/// sums are exact (no lane can saturate: weights ≤ 63 or |128|,
/// activations |·| ≤ 127) and the float accumulation is [`kblock_dot`]'s,
/// in the same order: bit-identical to the scalar kernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines, clippy::cast_ptr_alignment)]
unsafe fn rows_avx2(
    w: &KQuantWeight,
    a: &Acts,
    o0: usize,
    n: usize,
    put: &mut dyn FnMut(usize, usize, f32),
) {
    use std::arch::x86_64::*;
    #[inline(always)]
    fn hsum(v: __m256i) -> i32 {
        // SAFETY: inlined into the AVX2 caller only.
        unsafe {
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b0100_1110>(s));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b1011_0001>(s));
            _mm_cvtsi128_si32(s)
        }
    }
    /// The lane sums of four vectors, in order (one reduction tree).
    #[inline(always)]
    fn hsum4(a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> [i32; 4] {
        // SAFETY: inlined into the AVX2 caller only.
        unsafe {
            let t = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
            let s = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
            std::mem::transmute::<__m128i, [i32; 4]>(s)
        }
    }
    // SAFETY (whole body): AVX2 is enabled; every pointer below is derived
    // from a slice and offset by less than its length minus 32 bytes
    // (block and row geometry is checked by `KQuantWeight::new` and
    // `Acts::quantize`).
    unsafe {
        let rb = w.pitch;
        let bb = w.kind.block_bytes();
        let (inp, nb, m) = (w.inp, a.nb, a.m);
        let qs = a.qs.as_ptr();
        let mut acc: SmallVec<[f32; 8]> = smallvec![0f32; m];
        #[repr(align(32))]
        struct Q([u8; QK]);
        let mut q = Q([0; QK]);
        let qp = q.0.as_mut_ptr();
        let mut scv = [_mm256_setzero_si256(); 8];
        // Q4K/Q5K: mins in `hadd` pair order; Q6K: the 16 scales as i32.
        let (mut mnv, mut sc_lo, mut sc_hi) = (
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
        );
        let (mut sc, mut mn) = ([0i32; 16], [0i32; 8]);
        let ones = _mm256_set1_epi16(1);
        let m4 = _mm256_set1_epi8(0x0F);
        let m3 = _mm256_set1_epi8(3);
        let sixteen = _mm256_set1_epi8(16);
        for o in o0..o0 + n {
            let row = w.bytes.as_ptr().add(o * rb);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for b in 0..nb {
                let blk = row.add(b * bb);
                if w.kind.is_flat() {
                    // Four blocks per reduction; the float adds stay one
                    // block at a time, in order.
                    if b % 4 != 0 {
                        continue;
                    }
                    let nq = (nb - b).min(4);
                    let mut wd = [0f32; 4];
                    let mut wq = [_mm256_setzero_si256(); 4];
                    let mut ax = [_mm256_setzero_si256(); 4];
                    for k in 0..nq {
                        let bk = blk.add(k * bb);
                        wd[k] = flat_scale(w.kind, std::slice::from_raw_parts(bk, bb));
                        wq[k] = flat_avx2(w.kind, bk);
                        ax[k] = _mm256_abs_epi8(wq[k]);
                    }
                    for (r, s) in acc.iter_mut().enumerate() {
                        let mut p = [_mm256_setzero_si256(); 4];
                        for k in 0..nq {
                            let aq = _mm256_loadu_si256(qs.add(r * inp + (b + k) * 32).cast());
                            p[k] = _mm256_madd_epi16(
                                _mm256_maddubs_epi16(ax[k], _mm256_sign_epi8(aq, wq[k])),
                                ones,
                            );
                        }
                        let dots = hsum4(p[0], p[1], p[2], p[3]);
                        for k in 0..nq {
                            *s += dots[k] as f32 * (wd[k] * *a.d.get_unchecked(r * nb + b + k));
                        }
                    }
                    continue;
                }
                let bsl = std::slice::from_raw_parts(blk, bb);
                let (d, dmin);
                match w.kind {
                    Kind::Q4K | Kind::Q5K => {
                        d = f16(&bsl[0..2]);
                        dmin = f16(&bsl[2..4]);
                        for j in 0..8 {
                            (sc[j], mn[j]) = scale_min_k4(&bsl[4..16], j);
                            scv[j] = _mm256_set1_epi16(sc[j] as i16);
                        }
                        // `hadd(bs[0..8], bs[8..16])` lane order.
                        mnv = _mm256_setr_epi32(
                            mn[0], mn[1], mn[4], mn[5], mn[2], mn[3], mn[6], mn[7],
                        );
                        let q5 = w.kind == Kind::Q5K;
                        let (qh, qsw) = if q5 {
                            (_mm256_loadu_si256(blk.add(16).cast()), blk.add(48))
                        } else {
                            (_mm256_setzero_si256(), blk.add(16))
                        };
                        for c in 0..4 {
                            let v = _mm256_loadu_si256(qsw.add(c * 32).cast());
                            let mut lo = _mm256_and_si256(v, m4);
                            let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), m4);
                            if q5 {
                                let (u1, u2) = (
                                    _mm256_set1_epi8((1u8 << (2 * c)) as i8),
                                    _mm256_set1_epi8((2u8 << (2 * c)) as i8),
                                );
                                lo = _mm256_add_epi8(
                                    lo,
                                    _mm256_and_si256(
                                        _mm256_cmpeq_epi8(_mm256_and_si256(qh, u1), u1),
                                        sixteen,
                                    ),
                                );
                                hi = _mm256_add_epi8(
                                    hi,
                                    _mm256_and_si256(
                                        _mm256_cmpeq_epi8(_mm256_and_si256(qh, u2), u2),
                                        sixteen,
                                    ),
                                );
                            }
                            _mm256_store_si256(qp.add(c * 64).cast(), lo);
                            _mm256_store_si256(qp.add(c * 64 + 32).cast(), hi);
                        }
                    }
                    Kind::Q6K => {
                        d = f16(&bsl[208..210]);
                        dmin = 0.0;
                        for (j, s) in sc.iter_mut().enumerate() {
                            *s = i32::from(bsl[192 + j] as i8);
                        }
                        for (j, s) in scv.iter_mut().enumerate() {
                            let (lo, hi) = (sc[2 * j] as i16, sc[2 * j + 1] as i16);
                            *s = _mm256_setr_epi16(
                                lo, lo, lo, lo, lo, lo, lo, lo, hi, hi, hi, hi, hi, hi, hi, hi,
                            );
                        }
                        sc_lo = _mm256_loadu_si256(sc.as_ptr().cast());
                        sc_hi = _mm256_loadu_si256(sc.as_ptr().add(8).cast());
                        for h in 0..2 {
                            let ql0 = _mm256_loadu_si256(blk.add(h * 64).cast());
                            let ql1 = _mm256_loadu_si256(blk.add(h * 64 + 32).cast());
                            let qh = _mm256_loadu_si256(blk.add(128 + h * 32).cast());
                            let hb = |s: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(s, m3));
                            let y = qp.add(h * 128);
                            _mm256_store_si256(
                                y.cast(),
                                _mm256_or_si256(_mm256_and_si256(ql0, m4), hb(qh)),
                            );
                            _mm256_store_si256(
                                y.add(32).cast(),
                                _mm256_or_si256(
                                    _mm256_and_si256(ql1, m4),
                                    hb(_mm256_srli_epi16::<2>(qh)),
                                ),
                            );
                            _mm256_store_si256(
                                y.add(64).cast(),
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4),
                                    hb(_mm256_srli_epi16::<4>(qh)),
                                ),
                            );
                            _mm256_store_si256(
                                y.add(96).cast(),
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4),
                                    hb(_mm256_srli_epi16::<6>(qh)),
                                ),
                            );
                        }
                    }
                    Kind::Q80 | Kind::Q40 | Kind::Q50 | Kind::Mxfp4 => unreachable!(),
                }
                let qw: [__m256i; 8] =
                    std::array::from_fn(|j| _mm256_load_si256(qp.add(j * 32).cast()));
                for (r, s) in acc.iter_mut().enumerate() {
                    let rbk = r * nb + b;
                    let ap = qs.add(r * inp + b * QK);
                    let bs = a.bsums.as_ptr().add(rbk * 16);
                    let (b0, b1) = (
                        _mm256_loadu_si256(bs.cast()),
                        _mm256_loadu_si256(bs.add(8).cast()),
                    );
                    let mut v = _mm256_setzero_si256();
                    for j in 0..8 {
                        let qa = _mm256_loadu_si256(ap.add(j * 32).cast());
                        v = _mm256_add_epi32(
                            v,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(qw[j], qa), scv[j]),
                        );
                    }
                    let ad = *a.d.get_unchecked(rbk);
                    if w.kind == Kind::Q6K {
                        // Σ sc·(q+32)·a − 32·Σ sc·Σa: the signed dot, exactly.
                        let off = _mm256_add_epi32(
                            _mm256_mullo_epi32(sc_lo, b0),
                            _mm256_mullo_epi32(sc_hi, b1),
                        );
                        let isum = hsum(_mm256_sub_epi32(v, _mm256_slli_epi32::<5>(off)));
                        *s += d * ad * isum as f32;
                    } else {
                        let z = _mm256_setzero_si256();
                        let [isum, msum, _, _] =
                            hsum4(v, _mm256_mullo_epi32(mnv, _mm256_hadd_epi32(b0, b1)), z, z);
                        *s += d * ad * isum as f32 - dmin * ad * msum as f32;
                    }
                }
            }
            for (r, s) in acc.iter().enumerate() {
                put(r, o, *s);
            }
        }
    }
}

/// The k-quants in AVX-512 (F + BW), llama.cpp's float scheme: each
/// weight block is unpacked once into four 64-byte registers laid out in
/// activation order (a Q4_K/Q5_K 32-byte nibble chunk broadcast to both
/// halves, low nibbles below and high above, so activations load
/// contiguously with no shuffles), its sub-block scales decoded with
/// integer tricks and spread by `vpermw`; then per activation row
/// 4 × (`vpmaddubsw`, `vpmaddwd` by scale) gives exact i32 lanes that are
/// converted and fused-multiply-added into a float vector by `d·ad`, with
/// one horizontal sum per output. No per-block horizontal reduction or
/// scalar scale decode: about twice the AVX2 kernel's rate when cache
/// resident. Float summation order differs from [`rows_generic`] (lanes,
/// FMA), so it equals the scalar reference to rounding, not bit for bit.
/// The kinds of 32 values under one scale are simpler: two blocks a register,
/// `vpmaddubsw` of the weights' sizes and the activations with the weights'
/// signs, `vpmaddwd` by ones, then as above by each block's `d·ad`
/// (2026-12-28, one thread over 512 MB: 1.5 times the rate of one block at a
/// time for `Q8_0`, 1.7 times for `Q4_0`).
///
/// NEON shape (for the aarch64 port): identical structure with 16-byte
/// registers — unpack a block once into activation-order registers, decode
/// the 12 scale bytes with the same u32 masks, then per row `sdot` (or
/// `smull`/`sadalp`) per sub-block, `mul` the i32 lanes by the sub-block
/// scale, `scvtf` and `fmla` by `d·ad` into a float accumulator (and the
/// mins term by `dmin·ad`), one `faddv` per output.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
#[allow(clippy::too_many_lines, clippy::cast_ptr_alignment)]
unsafe fn rows_avx512(
    w: &KQuantWeight,
    a: &Acts,
    o0: usize,
    n: usize,
    put: &mut dyn FnMut(usize, usize, f32),
) {
    use std::arch::x86_64::*;
    if w.kind.is_flat() {
        // Q8_0: f16 scale + 32 × i8 weights per block.
        // Signed i8·i8 dot via 512-bit float-lane accumulation (mirroring
        // the Q4_K/Q5_K/Q6_K path), one horizontal reduction per output row
        // at the end.
        // SAFETY: AVX-512 BW/VL are enabled; BW implies AVX2+FMA.
        unsafe {
            let rb = w.pitch;
            let bb = w.kind.block_bytes();
            let (inp, nb, m) = (w.inp, a.nb, a.m);
            let qs = a.qs.as_ptr();
            let ad = a.d.as_ptr();
            let mut acc: SmallVec<[__m512; 8]> = smallvec![_mm512_setzero_ps(); m];
            // Two blocks a register: `|w| · (a with w's sign)` in pairs of
            // bytes (2 · 128 · 127 fits i16), then in fours.
            let ones = _mm512_set1_epi16(1);
            let zero = _mm512_setzero_si512();
            let two = |lo: __m256i, hi: __m256i| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
            let half = |p: *const u8| _mm_set1_epi16(p.cast::<i16>().read_unaligned());
            for o in o0..o0 + n {
                let row = w.bytes.as_ptr().add(o * rb);
                acc.iter_mut().for_each(|v| *v = _mm512_setzero_ps());
                for b in (0..nb).step_by(2) {
                    let blk = row.add(b * bb);
                    // An odd last block stands alone, beside zeros.
                    let pair = b + 1 < nb;
                    let next = blk.add(if pair { bb } else { 0 });
                    let wq = two(flat_avx2(w.kind, blk), if pair { flat_avx2(w.kind, next) } else { _mm256_setzero_si256() });
                    let wd = if w.kind == Kind::Mxfp4 {
                        // Eight lanes a block, as the f16 pair below lays them.
                        let s = |p: *const u8| flat_scale(w.kind, std::slice::from_raw_parts(p, bb));
                        _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(_mm512_set1_ps(s(blk))), _mm256_castps_pd(_mm256_set1_ps(s(next)))))
                    } else {
                        _mm512_cvtph_ps(_mm256_set_m128i(half(next), half(blk)))
                    };
                    let (size, less) = (_mm512_abs_epi8(wq), _mm512_movepi8_mask(wq));
                    for (r, s) in acc.iter_mut().enumerate() {
                        let ap = qs.add(r * inp + b * 32);
                        let aq = if pair { _mm512_loadu_si512(ap.cast()) } else { _mm512_castsi256_si512(_mm256_loadu_si256(ap.cast())) };
                        let at = ad.add(r * nb + b);
                        let d = _mm512_castpd_ps(_mm512_insertf64x4::<1>(_mm512_castps_pd(_mm512_set1_ps(*at)), _mm256_castps_pd(_mm256_set1_ps(if pair { *at.add(1) } else { 0.0 }))));
                        let dot = _mm512_madd_epi16(_mm512_maddubs_epi16(size, _mm512_mask_sub_epi8(aq, less, zero, aq)), ones);
                        *s = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_mul_ps(wd, d), *s);
                    }
                }
                for (r, s) in acc.iter().enumerate() {
                    put(r, o, _mm512_reduce_add_ps(*s));
                }
            }
        }
        return;
    }
    #[repr(align(64))]
    struct Idx([i16; 32]);
    // Q4_K/Q5_K: register c holds sub-blocks 2c (low half), 2c+1 (high).
    static IDX4: [Idx; 4] = {
        let mut t = [Idx([0; 32]), Idx([0; 32]), Idx([0; 32]), Idx([0; 32])];
        let mut c = 0;
        while c < 4 {
            let mut j = 0;
            while j < 32 {
                t[c].0[j] = (2 * c + j / 16) as i16;
                j += 1;
            }
            c += 1;
        }
        t
    };
    // Q6_K: register k holds 16-groups 4k..4k+4, 8 i16 lanes each.
    static IDX6: [Idx; 4] = {
        let mut t = [Idx([0; 32]), Idx([0; 32]), Idx([0; 32]), Idx([0; 32])];
        let mut k = 0;
        while k < 4 {
            let mut j = 0;
            while j < 32 {
                t[k].0[j] = (4 * k + j / 8) as i16;
                j += 1;
            }
            k += 1;
        }
        t
    };
    // SAFETY (whole body): AVX-512 F/BW are enabled; every pointer is
    // derived from a slice and stays inside it (block and row geometry is
    // checked by `KQuantWeight::new` and `Acts::quantize`).
    unsafe {
        let rb = w.pitch;
        let bb = w.kind.block_bytes();
        let (inp, nb, m) = (w.inp, a.nb, a.m);
        let qs = a.qs.as_ptr();
        let ad = a.d.as_ptr();
        let bsp = a.bsums.as_ptr();
        let mut acc: SmallVec<[__m512; 8]> = smallvec![_mm512_setzero_ps(); m];
        let m4 = _mm512_set1_epi8(0x0F);
        let m4y = _mm256_set1_epi8(0x0F);
        let m3y = _mm256_set1_epi8(3);
        let sixteen = _mm512_set1_epi8(16);
        let q5 = w.kind == Kind::Q5K;
        let q6 = w.kind == Kind::Q6K;
        let idx: [__m512i; 4] = std::array::from_fn(|c| {
            _mm512_load_si512((if q6 { &IDX6[c] } else { &IDX4[c] }).0.as_ptr().cast())
        });
        let bits: [__m512i; 4] = std::array::from_fn(|c| {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi8((1u8 << (2 * c)) as i8)),
                _mm256_set1_epi8((2u8 << (2 * c)) as i8),
            )
        });
        let mut wz = [_mm512_setzero_si512(); 4];
        let mut sz = [_mm512_setzero_si512(); 4];
        for o in o0..o0 + n {
            let row = w.bytes.as_ptr().add(o * rb);
            acc.iter_mut().for_each(|v| *v = _mm512_setzero_ps());
            for b in 0..nb {
                let blk = row.add(b * bb);
                let (d, dmin, wv);
                if q6 {
                    d = f16(std::slice::from_raw_parts(blk.add(208), 2));
                    dmin = 0.0;
                    let sc8 = _mm_loadu_si128(blk.add(192).cast());
                    let sc16 = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(sc8));
                    for (s, i) in sz.iter_mut().zip(&idx) {
                        *s = _mm512_permutexvar_epi16(*i, sc16);
                    }
                    // 32·sc as i32, against the 16 group sums.
                    wv = _mm512_slli_epi32::<5>(_mm512_cvtepi8_epi32(sc8));
                    for h in 0..2 {
                        let ql0 = _mm256_loadu_si256(blk.add(h * 64).cast());
                        let ql1 = _mm256_loadu_si256(blk.add(h * 64 + 32).cast());
                        let qh = _mm256_loadu_si256(blk.add(128 + h * 32).cast());
                        let hb = |s: __m256i| _mm256_slli_epi16::<4>(_mm256_and_si256(s, m3y));
                        let y0 = _mm256_or_si256(_mm256_and_si256(ql0, m4y), hb(qh));
                        let y1 = _mm256_or_si256(
                            _mm256_and_si256(ql1, m4y),
                            hb(_mm256_srli_epi16::<2>(qh)),
                        );
                        let y2 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m4y),
                            hb(_mm256_srli_epi16::<4>(qh)),
                        );
                        let y3 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m4y),
                            hb(_mm256_srli_epi16::<6>(qh)),
                        );
                        wz[2 * h] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y0), y1);
                        wz[2 * h + 1] = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y2), y3);
                    }
                } else {
                    d = f16(std::slice::from_raw_parts(blk, 2));
                    dmin = f16(std::slice::from_raw_parts(blk.add(2), 2));
                    // The 12 packed 6-bit scale/min bytes → 8 scales, 8 mins.
                    let mut u = [0u32; 4];
                    std::ptr::copy_nonoverlapping(blk.add(4), u.as_mut_ptr().cast::<u8>(), 12);
                    const K1: u32 = 0x3f3f_3f3f;
                    const K2: u32 = 0x0f0f_0f0f;
                    const K3: u32 = 0x0303_0303;
                    u[3] = ((u[2] >> 4) & K2) | (((u[1] >> 6) & K3) << 4);
                    let aux = u[1] & K1;
                    u[1] = (u[2] & K2) | (((u[0] >> 6) & K3) << 4);
                    u[2] = aux;
                    u[0] &= K1;
                    // Bytes 0..8 scales, 8..16 mins.
                    let sm = _mm_loadu_si128(u.as_ptr().cast());
                    let sc16 = _mm512_castsi128_si512(_mm_cvtepu8_epi16(sm));
                    for (s, i) in sz.iter_mut().zip(&idx) {
                        *s = _mm512_permutexvar_epi16(*i, sc16);
                    }
                    // Lane pair (2j, 2j+1) holds mn[j], against bsums 2j, 2j+1.
                    let mn = _mm_cvtepu8_epi16(_mm_srli_si128::<8>(sm));
                    wv = _mm512_cvtepu16_epi32(_mm256_permutexvar_epi16(
                        _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7),
                        _mm256_castsi128_si256(mn),
                    ));
                    let qsw = if q5 { blk.add(48) } else { blk.add(16) };
                    let qh = if q5 {
                        _mm512_broadcast_i64x4(_mm256_loadu_si256(blk.add(16).cast()))
                    } else {
                        _mm512_setzero_si512()
                    };
                    for (c, z) in wz.iter_mut().enumerate() {
                        let v = _mm512_broadcast_i64x4(_mm256_loadu_si256(qsw.add(c * 32).cast()));
                        let mut q = _mm512_and_si512(
                            _mm512_mask_blend_epi64(0xF0, v, _mm512_srli_epi16::<4>(v)),
                            m4,
                        );
                        if q5 {
                            q = _mm512_mask_add_epi8(
                                q,
                                _mm512_test_epi8_mask(qh, bits[c]),
                                q,
                                sixteen,
                            );
                        }
                        *z = q;
                    }
                }
                for (r, s) in acc.iter_mut().enumerate() {
                    let rbk = r * nb + b;
                    let ap = qs.add(r * inp + b * QK);
                    let p0 = _mm512_madd_epi16(
                        _mm512_maddubs_epi16(wz[0], _mm512_loadu_si512(ap.cast())),
                        sz[0],
                    );
                    let p1 = _mm512_madd_epi16(
                        _mm512_maddubs_epi16(wz[1], _mm512_loadu_si512(ap.add(64).cast())),
                        sz[1],
                    );
                    let p2 = _mm512_madd_epi16(
                        _mm512_maddubs_epi16(wz[2], _mm512_loadu_si512(ap.add(128).cast())),
                        sz[2],
                    );
                    let p3 = _mm512_madd_epi16(
                        _mm512_maddubs_epi16(wz[3], _mm512_loadu_si512(ap.add(192).cast())),
                        sz[3],
                    );
                    let v = _mm512_add_epi32(_mm512_add_epi32(p0, p1), _mm512_add_epi32(p2, p3));
                    let mm = _mm512_mullo_epi32(wv, _mm512_loadu_si512(bsp.add(rbk * 16).cast()));
                    let da = d * *ad.add(rbk);
                    if q6 {
                        // Σ sc·(q+32)·a − 32·Σ sc·Σa: the signed dot, exactly.
                        *s = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_sub_epi32(v, mm)),
                            _mm512_set1_ps(da),
                            *s,
                        );
                    } else {
                        let ma = dmin * *ad.add(rbk);
                        *s = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), _mm512_set1_ps(da), *s);
                        *s = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(mm), _mm512_set1_ps(ma), *s);
                    }
                }
            }
            for (r, s) in acc.iter().enumerate() {
                put(r, o, _mm512_reduce_add_ps(*s));
            }
        }
    }
}

/// `sdot` (`FEAT_DotProd`): four i32 lanes += four 4-way i8 dots.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut acc = acc;
    // SAFETY: inlined only into callers compiled with `dotprod`, which are
    // dispatched to after runtime detection.
    unsafe {
        core::arch::asm!(
            "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) acc,
            in(vreg) a,
            in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

/// [`rows_generic`] in NEON: each weight block is unpacked once (signed
/// values, in registers) and dotted against every activation row with
/// `sdot` (`DOT`) or `smull` + `sadalp`. Sub-block dots are scaled in i32
/// lanes and reduced once per block; every integer sum is exact (|w| ≤ 128,
/// |a| ≤ 127, ≤ 256 terms), and the float accumulation is
/// [`kblock_dot`]'s, in the same order: bit-identical to the scalar kernel.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_lines)]
unsafe fn rows_neon<const DOT: bool>(
    w: &KQuantWeight,
    a: &Acts,
    o0: usize,
    n: usize,
    put: &mut dyn FnMut(usize, usize, f32),
) {
    use std::arch::aarch64::*;
    #[inline(always)]
    unsafe fn dot16(acc: int32x4_t, w: int8x16_t, x: int8x16_t, dot: bool) -> int32x4_t {
        // SAFETY: NEON (and `dotprod` when `dot`) is enabled in the caller.
        unsafe {
            if dot {
                sdot(acc, w, x)
            } else {
                let p = vpadalq_s16(acc, vmull_s8(vget_low_s8(w), vget_low_s8(x)));
                vpadalq_s16(p, vmull_high_s8(w, x))
            }
        }
    }
    // SAFETY (whole body): NEON is baseline on aarch64; every pointer is
    // derived from a slice and offset within it (geometry checked by
    // `KQuantWeight::new` and `Acts::quantize`).
    unsafe {
        let rb = w.pitch;
        let bb = w.kind.block_bytes();
        let (inp, nb, m) = (w.inp, a.nb, a.m);
        let qs = a.qs.as_ptr();
        let mut acc: SmallVec<[f32; 8]> = smallvec![0f32; m];
        let mut q = [vdupq_n_s8(0); 16];
        let (mut sc, mut mn) = ([0i32; 16], [0i32; 8]);
        if w.kind.is_flat() {
            // Four blocks at a time: their sums in one register, times their
            // four scales.
            let mut sums: SmallVec<[float32x4_t; 8]> = smallvec![vdupq_n_f32(0.0); m];
            let fours = nb / 4 * 4;
            for o in o0..o0 + n {
                let row = w.bytes.as_ptr().add(o * rb);
                sums.iter_mut().for_each(|v| *v = vdupq_n_f32(0.0));
                acc.iter_mut().for_each(|v| *v = 0.0);
                let mut b = 0;
                while b < fours {
                    // Spelled out: closures and array maps here stayed calls,
                    // which took twice the time of all the arithmetic.
                    let blk = row.add(b * bb);
                    let (b1, b2, b3) = (blk.add(bb), blk.add(2 * bb), blk.add(3 * bb));
                    let q = (flat_neon(w.kind, blk), flat_neon(w.kind, b1), flat_neon(w.kind, b2), flat_neon(w.kind, b3));
                    let wd = if w.kind == Kind::Mxfp4 {
                        let s = |p: *const u8| flat_scale(w.kind, std::slice::from_raw_parts(p, bb));
                        vsetq_lane_f32::<3>(s(b3), vsetq_lane_f32::<2>(s(b2), vsetq_lane_f32::<1>(s(b1), vsetq_lane_f32::<0>(s(blk), vdupq_n_f32(0.0)))))
                    } else {
                        let h = vld1_lane_u16::<0>(blk.cast(), vdup_n_u16(0));
                        let h = vld1_lane_u16::<1>(b1.cast(), h);
                        let h = vld1_lane_u16::<2>(b2.cast(), h);
                        half4(vld1_lane_u16::<3>(b3.cast(), h))
                    };
                    for r in 0..m {
                        let ap = qs.add(r * inp + b * 32);
                        let z = vdupq_n_s32(0);
                        let v0 = dot16(dot16(z, q.0.0, vld1q_s8(ap), DOT), q.0.1, vld1q_s8(ap.add(16)), DOT);
                        let v1 = dot16(dot16(z, q.1.0, vld1q_s8(ap.add(32)), DOT), q.1.1, vld1q_s8(ap.add(48)), DOT);
                        let v2 = dot16(dot16(z, q.2.0, vld1q_s8(ap.add(64)), DOT), q.2.1, vld1q_s8(ap.add(80)), DOT);
                        let v3 = dot16(dot16(z, q.3.0, vld1q_s8(ap.add(96)), DOT), q.3.1, vld1q_s8(ap.add(112)), DOT);
                        let v = vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3));
                        let s = sums.get_unchecked_mut(r);
                        *s = vfmaq_f32(*s, vcvtq_f32_s32(v), vmulq_f32(wd, vld1q_f32(a.d.as_ptr().add(r * nb + b))));
                    }
                    b += 4;
                }
                for b in fours..nb {
                    let blk = row.add(b * bb);
                    let (w0, w1) = flat_neon(w.kind, blk);
                    let wd = flat_scale(w.kind, std::slice::from_raw_parts(blk, bb));
                    for (r, s) in acc.iter_mut().enumerate() {
                        let ap = qs.add(r * inp + b * 32);
                        let v = dot16(dot16(vdupq_n_s32(0), w0, vld1q_s8(ap), DOT), w1, vld1q_s8(ap.add(16)), DOT);
                        *s += vaddvq_s32(v) as f32 * (wd * *a.d.get_unchecked(r * nb + b));
                    }
                }
                for (r, (four, s)) in sums.iter().zip(&acc).enumerate() {
                    put(r, o, vaddvq_f32(*four) + *s);
                }
            }
            return;
        }
        let m4 = vdupq_n_u8(0x0F);
        let m3 = vdupq_n_u8(3);
        let sixteen = vdupq_n_u8(16);
        let k32 = vdupq_n_s8(32);
        let z = vdupq_n_s32(0);
        for o in o0..o0 + n {
            let row = w.bytes.as_ptr().add(o * rb);
            acc.iter_mut().for_each(|v| *v = 0.0);
            for b in 0..nb {
                let blk = row.add(b * bb);
                let bsl = std::slice::from_raw_parts(blk, bb);
                let (d, dmin);
                match w.kind {
                    Kind::Q4K | Kind::Q5K => {
                        d = f16(&bsl[0..2]);
                        dmin = f16(&bsl[2..4]);
                        for j in 0..8 {
                            (sc[j], mn[j]) = scale_min_k4(&bsl[4..16], j);
                        }
                        let q5 = w.kind == Kind::Q5K;
                        let (qh, qsw) = if q5 {
                            ([vld1q_u8(blk.add(16)), vld1q_u8(blk.add(32))], blk.add(48))
                        } else {
                            ([vdupq_n_u8(0); 2], blk.add(16))
                        };
                        for c in 0..4 {
                            for h in 0..2 {
                                let v = vld1q_u8(qsw.add(c * 32 + h * 16));
                                let mut lo = vandq_u8(v, m4);
                                let mut hi = vshrq_n_u8::<4>(v);
                                if q5 {
                                    let (u1, u2) =
                                        (vdupq_n_u8(1u8 << (2 * c)), vdupq_n_u8(2u8 << (2 * c)));
                                    lo = vaddq_u8(lo, vandq_u8(vtstq_u8(qh[h], u1), sixteen));
                                    hi = vaddq_u8(hi, vandq_u8(vtstq_u8(qh[h], u2), sixteen));
                                }
                                q[c * 4 + h] = vreinterpretq_s8_u8(lo);
                                q[c * 4 + 2 + h] = vreinterpretq_s8_u8(hi);
                            }
                        }
                    }
                    Kind::Q6K => {
                        d = f16(&bsl[208..210]);
                        dmin = 0.0;
                        for (j, s) in sc.iter_mut().enumerate() {
                            *s = i32::from(bsl[192 + j] as i8);
                        }
                        for hh in 0..2 {
                            for l in 0..2 {
                                let ql0 = vld1q_u8(blk.add(hh * 64 + l * 16));
                                let ql1 = vld1q_u8(blk.add(hh * 64 + 32 + l * 16));
                                let qh = vld1q_u8(blk.add(128 + hh * 32 + l * 16));
                                let f = |lo: uint8x16_t, h: uint8x16_t| {
                                    vsubq_s8(
                                        vreinterpretq_s8_u8(vorrq_u8(
                                            lo,
                                            vshlq_n_u8::<4>(vandq_u8(h, m3)),
                                        )),
                                        k32,
                                    )
                                };
                                let y = hh * 8 + l;
                                q[y] = f(vandq_u8(ql0, m4), qh);
                                q[y + 2] = f(vandq_u8(ql1, m4), vshrq_n_u8::<2>(qh));
                                q[y + 4] = f(vshrq_n_u8::<4>(ql0), vshrq_n_u8::<4>(qh));
                                q[y + 6] = f(vshrq_n_u8::<4>(ql1), vshrq_n_u8::<6>(qh));
                            }
                        }
                    }
                    Kind::Q80 | Kind::Q40 | Kind::Q50 | Kind::Mxfp4 => unreachable!(),
                }
                for (r, s) in acc.iter_mut().enumerate() {
                    let rbk = r * nb + b;
                    let ap = qs.add(r * inp + b * QK);
                    let ad = *a.d.get_unchecked(rbk);
                    let mut v = z;
                    if w.kind == Kind::Q6K {
                        for g in 0..16 {
                            v = vmlaq_n_s32(
                                v,
                                dot16(z, q[g], vld1q_s8(ap.add(g * 16)), DOT),
                                sc[g],
                            );
                        }
                        *s += d * ad * vaddvq_s32(v) as f32;
                    } else {
                        for j in 0..8 {
                            let p = dot16(
                                dot16(z, q[2 * j], vld1q_s8(ap.add(j * 32)), DOT),
                                q[2 * j + 1],
                                vld1q_s8(ap.add(j * 32 + 16)),
                                DOT,
                            );
                            v = vmlaq_n_s32(v, p, sc[j]);
                        }
                        let bs = a.bsums.as_ptr().add(rbk * 16);
                        let mut msum = 0i32;
                        for j in 0..8 {
                            msum += mn[j] * (*bs.add(2 * j) + *bs.add(2 * j + 1));
                        }
                        *s += d * ad * vaddvq_s32(v) as f32 - dmin * ad * msum as f32;
                    }
                }
            }
            for (r, s) in acc.iter().enumerate() {
                put(r, o, *s);
            }
        }
    }
}

/// Benchmarks only: run the native kernel as the scalar reference
/// (`true`) or the widest SIMD variant this CPU has (`false`, the default).
pub fn force_scalar(on: bool) {
    simd::SCALAR.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn bytemuck_i8(b: &[u8]) -> &[i8] {
    // SAFETY: u8 and i8 have the same size and alignment.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<i8>(), b.len()) }
}

mod simd {
    use super::group::Job;
    use super::{Acts, KQuantWeight, SmallVec, rows_generic};

    /// Fewest output rows per task.
    const CHUNK: usize = 16;

    type Rows = fn(&KQuantWeight, &Acts, usize, usize, &mut dyn FnMut(usize, usize, f32));

    /// The output rows of every job as one list of tasks, cut as the race of
    /// this shape says.
    fn run(jobs: &mut [Job<'_>], f: Rows) {
        let threads = rayon::current_num_threads();
        let shape = crate::flex::grain::Shape {
            out: jobs.iter().map(|j| j.w.out).sum(),
            bytes: jobs.iter().map(|j| j.w.bytes()).sum(),
            rows: jobs.first().map_or(0, |j| j.a.rows()),
        };
        crate::flex::grain::raced(shape, threads, |each| cut(jobs, f, each * threads));
    }

    /// The output rows of every job as about `pieces` tasks.
    fn cut(jobs: &mut [Job<'_>], f: Rows, pieces: usize) {
        // The job, its first output row and how many.
        type Task = (usize, usize, usize);
        let total: usize = jobs.iter().map(|j| j.w.out).sum();
        let chunk = total.div_ceil(pieces).next_multiple_of(CHUNK).max(CHUNK);
        let tasks: SmallVec<[Task; 8 * 16]> =
            jobs.iter().enumerate().flat_map(|(i, j)| (0..j.w.out).step_by(chunk).map(move |o| (i, o, chunk.min(j.w.out - o)))).collect();
        let ys: SmallVec<[usize; 16]> = jobs
            .iter_mut()
            .map(|j| {
                assert_eq!(j.y.len(), j.a.rows() * j.w.out, "output shape");
                j.y.as_mut_ptr() as usize
            })
            .collect();
        let jobs = &*jobs;
        // In pieces a free thread can take over: a thread that loses its
        // core mid-task holds up the job by a quarter of its rows at most.
        crate::flex::team::each_units(tasks.len(), |t| tasks[t].2, |t, rows| {
            let (i, o0, _) = tasks[t];
            let (w, a, y) = (jobs[i].w, jobs[i].a, ys[i]);
            whole(f, w, a, o0 + rows.start, rows.len(), &mut |r, o, v| {
                debug_assert!(r < a.rows());
                // SAFETY: pieces own disjoint output columns of their job's
                // `y`, which outlives the parallel loop.
                unsafe { *(y as *mut f32).add(r * w.out + o) = v };
            });
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn avx2(
        w: &KQuantWeight,
        a: &Acts,
        o0: usize,
        n: usize,
        p: &mut dyn FnMut(usize, usize, f32),
    ) {
        // SAFETY: this variant runs only where AVX2 + FMA were detected.
        unsafe { super::rows_avx2(w, a, o0, n, p) };
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
    unsafe fn avx512_kquant(
        w: &KQuantWeight,
        a: &Acts,
        o0: usize,
        n: usize,
        p: &mut dyn FnMut(usize, usize, f32),
    ) {
        // SAFETY: AVX-512 F/BW/VL were detected (BW implies AVX2); FMA too.
        unsafe { super::rows_avx512(w, a, o0, n, p) };
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dotprod(
        w: &KQuantWeight,
        a: &Acts,
        o0: usize,
        n: usize,
        p: &mut dyn FnMut(usize, usize, f32),
    ) {
        // SAFETY: `dotprod` was detected before dispatching here.
        unsafe { super::rows_neon::<true>(w, a, o0, n, p) };
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon,dotprod,i8mm")]
    unsafe fn i8mm(
        w: &KQuantWeight,
        a: &Acts,
        o0: usize,
        n: usize,
        p: &mut dyn FnMut(usize, usize, f32),
    ) {
        // SAFETY: as `dotprod` (i8mm CPUs have it); `smmla` is not used yet.
        unsafe { super::rows_neon::<true>(w, a, o0, n, p) };
    }

    fn plain(
        w: &KQuantWeight,
        a: &Acts,
        o0: usize,
        n: usize,
        p: &mut dyn FnMut(usize, usize, f32),
    ) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            super::rows_neon::<false>(w, a, o0, n, p);
        }
        #[cfg(not(target_arch = "aarch64"))]
        rows_generic(w, a, o0, n, p);
    }

    /// The widest variant this CPU runs, chosen once.
    fn pick() -> Rows {
        static PICK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let p = *PICK.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return 2;
                }
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return 1;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    return 4;
                }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    return 3;
                }
            }
            0
        });
        match p {
            // SAFETY (each arm): the features were detected above.
            #[cfg(target_arch = "x86_64")]
            1 => |w, a, o, n, f| unsafe { avx2(w, a, o, n, f) },
            #[cfg(target_arch = "x86_64")]
            2 => |w, a, o, n, f| unsafe { avx512_kquant(w, a, o, n, f) },
            #[cfg(target_arch = "aarch64")]
            3 => |w, a, o, n, f| unsafe { dotprod(w, a, o, n, f) },
            #[cfg(target_arch = "aarch64")]
            4 => |w, a, o, n, f| unsafe { i8mm(w, a, o, n, f) },
            _ => plain,
        }
    }

    /// Benchmarks only ([`super::force_scalar`]): the scalar reference.
    pub(super) static SCALAR: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Output rows `[o0, o0 + n)` with the kernel `f`: of every row the
    /// products of its parts added.
    fn whole(f: Rows, w: &KQuantWeight, a: &Acts, o0: usize, n: usize, p: &mut dyn FnMut(usize, usize, f32)) {
        // A kernel hands over an output row's values one after another.
        let m = a.rows();
        let mut first: SmallVec<[f32; 8]> = smallvec::smallvec![0f32; m];
        let last = a.m - m;
        let mut add = |r: usize, o: usize, v: f32| {
            let sum = &mut first[r % m];
            *sum = if r < m { v } else { *sum + v };
            if r >= last {
                p(r % m, o, *sum);
            }
        };
        match &a.wide {
            Some(x) => super::wide::rows(w, a, x, o0, n, &mut add),
            None => f(w, a, o0, n, &mut add),
        }
    }

    /// Output rows `o..o + n` of one product on this thread.
    pub(super) fn some(w: &KQuantWeight, a: &Acts, o: usize, n: usize, put: &mut dyn FnMut(usize, usize, f32)) {
        whole(pick(), w, a, o, n, put);
    }

    pub(super) fn rows(jobs: &mut [Job<'_>]) {
        if SCALAR.load(std::sync::atomic::Ordering::Relaxed) {
            run(jobs, |w, a, o, n, f| rows_generic(w, a, o, n, f));
            return;
        }
        run(jobs, pick());
    }

    /// Output rows `[o0, o0 + n)` of every row of `a`, each handed to `p`
    /// as (row of `a`, output row, value): one task's work.
    pub(super) fn span(w: &KQuantWeight, a: &Acts, o0: usize, n: usize, p: &mut dyn FnMut(usize, usize, f32)) {
        if SCALAR.load(std::sync::atomic::Ordering::Relaxed) {
            whole(|w, a, o, n, f| rows_generic(w, a, o, n, f), w, a, o0, n, p);
        } else {
            whole(pick(), w, a, o0, n, p);
        }
    }

    /// Output rows per task when `rows` of them, `times` over, are one job
    /// of `pieces` tasks.
    pub(super) fn share(rows: usize, times: usize, pieces: usize) -> usize {
        (rows * times).div_ceil(pieces).next_multiple_of(CHUNK)
    }
}

/// One token through a layer's routed experts on the host:
/// `Σ weights[i] · swiglu(x; sites[i])`, `sites` as (gate, up, down).
///
/// Two parallel jobs however many experts there are: every expert's gate and
/// up rows with the activation, then every down row summed over the experts.
/// Run one to a thread, a layer with a single expert at home waits as long
/// as one with eight (Qwen4-35B: 0.99 ms with none of eight to compute
/// against 1.28 with all of them). The kernels, the activation and the order
/// of the sum are the per-expert path's, so the bits are too. A dense
/// `SwiGLU` layer is one expert of weight 1.
///
/// `None`: a site does not run its file blocks on the host, or the shapes
/// differ.
#[must_use]
pub(crate) fn experts_step(sites: &[[Arc<Site>; 3]], weights: &[f32], x: &[f32], act: super::Activation) -> Option<Vec<f32>> {
    let gate_row = crate::flex::elementwise::gate_row(act)?;
    let (hidden, mid, out) = (x.len(), sites.first()?[0].w.out, sites[0][2].w.out);
    let native = |s: &Site| s.gpu.is_none() && s.is_native();
    if !sites.iter().all(|[g, u, d]| native(g) && native(u) && native(d) && g.shape() == (mid, hidden) && u.shape() == (mid, hidden) && d.shape() == (out, mid)) {
        return None;
    }
    let _s = crate::prof::scope("kq.experts");
    // `x` once per activation format, whoever reads it.
    let q80 = Kind::is_flat;
    let quantized = |q: bool| sites.iter().flat_map(|s| &s[..2]).find(|s| q80(s.w.kind) == q).map(|s| Acts::of(s.w.kind, x, 1, hidden));
    let (q8, q8k) = (quantized(true), quantized(false));
    let acts = |k: Kind| if q80(k) { q8.as_ref() } else { q8k.as_ref() }.expect("quantized above");
    let threads = rayon::current_num_threads();
    let shape = |out: usize, part: std::ops::Range<usize>| crate::flex::grain::Shape {
        out: sites.len() * out,
        bytes: sites.iter().flat_map(|s| &s[part.clone()]).map(|s| s.w.bytes()).sum(),
        rows: 1,
    };
    let mut act = vec![0f32; sites.len() * mid];
    let ap = act.as_mut_ptr() as usize;
    let first = |each: usize| {
        let per = simd::share(mid, sites.len(), each * threads);
        let spans = mid.div_ceil(per);
        crate::flex::team::each_units(sites.len() * spans, |t| per.min(mid - t % spans * per), |t, taken| {
            let (e, o0) = (t / spans, t % spans * per + taken.start);
            let n = taken.len();
            let [gate, up, _] = &sites[e];
            // SAFETY: each piece owns rows `[o0, o0 + n)` of expert `e`'s
            // activation, and `act` outlives the job.
            let g = unsafe { std::slice::from_raw_parts_mut((ap as *mut f32).add(e * mid + o0), n) };
            let mut u = vec![0f32; n];
            simd::span(&gate.w, acts(gate.w.kind), o0, n, &mut |_, o, v| g[o - o0] = v);
            simd::span(&up.w, acts(up.w.kind), o0, n, &mut |_, o, v| u[o - o0] = v);
            gate_row(g, &u);
        });
    };
    crate::flex::grain::raced(shape(mid, 0..2), threads, first);
    let mids: Vec<Acts> = sites.iter().zip(act.chunks_exact(mid)).map(|(s, a)| Acts::of(s[2].w.kind, a, 1, mid)).collect();
    let mut y = vec![0f32; out];
    let yp = y.as_mut_ptr() as usize;
    let second = |each: usize| {
        let per = simd::share(out, 1, each * threads);
        crate::flex::team::each_units(out.div_ceil(per), |t| per.min(out - t * per), |t, taken| {
            let o0 = t * per + taken.start;
            let n = taken.len();
            // SAFETY: each piece owns outputs `[o0, o0 + n)`; `y` outlives the job.
            let y = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(o0), n) };
            for ((s, a), &w) in sites.iter().zip(&mids).zip(weights) {
                simd::span(&s[2].w, a, o0, n, &mut |_, o, v| {
                    // Two roundings, as the scatter of the per-expert path.
                    let scaled = w * v;
                    y[o - o0] += scaled;
                });
            }
        });
    };
    crate::flex::grain::raced(shape(out, 2..3), threads, second);
    Some(y)
}

// ---------------------------------------------------------------------------
// Sites: a Param's weight held natively, with its precision setting.
// ---------------------------------------------------------------------------

/// Precision a native site runs at ([`precision_knob`]).
pub const NATIVE: u8 = 0;
/// Dequantized f32 (exact to the file).
pub const F32: u8 = 1;
/// Block-32 Q8 re-pack (lossy: judged).
pub const Q8: u8 = 2;

/// One linear held natively.
pub struct Site {
    w: KQuantWeight,
    mode: AtomicU8,
    /// The materialized tensor of the current non-native mode.
    alt: Mutex<Option<(u8, Tensor<2>)>>,
    /// Per row-count bucket (`m` rounded up to a power of two): 0 not yet
    /// known, 1 the integer kernel, 2 dequantize-then-matmul (transient
    /// f32; both exact to the file's blocks, the second without the Q8
    /// activation rounding). Raced once per bucket on first use, and
    /// shared by every site of the same shape, block kind and device (an
    /// expert bank's members, a model's repeated layers): the kernels'
    /// cost depends on nothing else, so one race answers for all of them.
    /// 0..12: the exact arms; then twelve for each level the tiles may round to
    /// ([`super::tile_gpu::Cores::of`]).
    route: Arc<[AtomicU8; 48]>,
    device: Device,
    group: String,
    /// The blocks on the accelerator ([`super::kquant_gpu`]), when the
    /// site's device is one.
    gpu: Option<super::kquant_gpu::GpuWeight>,
    /// The 3-bit copy of an output layer ([`coarse`]), from the first call
    /// that wants it until [`coarse::release`].
    coarse: Mutex<Option<Arc<coarse::Coarse>>>,
    /// The rows of a host site a GPU in the host's memory computes ([`shared`]).
    share: shared::Share,
}

impl Site {
    /// The file's blocks, where the site computes with them on the host.
    pub(super) fn native_on_host(&self) -> Option<&KQuantWeight> {
        (self.mode.load(Ordering::Relaxed) == NATIVE && crate::backend::is_flex(&self.device)).then_some(&self.w)
    }

    /// `w` on the host as a site no param names: what runs through it takes
    /// the routes raced for its shape, and no precision knob reaches it.
    pub(super) fn unlisted(w: KQuantWeight) -> Self {
        Self::made(w, None, &crate::backend::cpu_device(), "", NATIVE)
    }

    /// `w` uploaded to `device`, listed (a race that waits finds it by that)
    /// until `guard` drops, in a group no precision knob covers. The host
    /// keeps no copy.
    ///
    /// # Errors
    /// The upload did not land.
    pub(super) fn uploaded(mut w: KQuantWeight, device: &Device, guard: &mut SiteGuard) -> Result<Arc<Self>, String> {
        let gpu = super::kquant_gpu::GpuBank::upload(&[&w], device)?.member(0);
        w.bytes = Vec::new().into();
        let id = ParamId::new();
        let s = Arc::new(Self::made(w, Some(gpu), device, "packed-experts", NATIVE));
        if let Ok(mut r) = registry().write() {
            r.insert(id, Arc::clone(&s));
        }
        guard.0.push(id);
        Ok(s)
    }

    fn made(w: KQuantWeight, gpu: Option<super::kquant_gpu::GpuWeight>, device: &Device, group: &str, mode: u8) -> Self {
        let route = shared_route(&w, device);
        Self {
            w,
            gpu,
            mode: AtomicU8::new(mode),
            alt: Mutex::new(None),
            route,
            device: device.clone(),
            group: group.to_string(),
            coarse: Mutex::new(None),
            share: shared::Share::default(),
        }
    }
}

/// Output rows `[o0, o0 + n)` of the one-row product of `w` with `a`, each
/// handed to `p` as (output row, value).
pub(super) fn row_span(w: &KQuantWeight, a: &Acts, o0: usize, n: usize, p: &mut dyn FnMut(usize, f32)) {
    simd::span(w, a, o0, n, &mut |_, o, v| p(o, v));
}

/// One activation row for weights of `kind`.
pub(super) fn acts_row(kind: Kind, x: &[f32]) -> Acts {
    Acts::of(kind, x, 1, x.len())
}

/// Output rows a task when `rows` are one job of `pieces` tasks.
pub(super) fn row_share(rows: usize, pieces: usize) -> usize {
    simd::share(rows, 1, pieces)
}

fn registry() -> &'static RwLock<HashMap<ParamId, Arc<Site>>> {
    static R: OnceLock<RwLock<HashMap<ParamId, Arc<Site>>>> = OnceLock::new();
    R.get_or_init(RwLock::default)
}

/// The native site of `id`, if any.
#[must_use]
pub fn site(id: &ParamId) -> Option<Arc<Site>> {
    registry().read().ok()?.get(id).cloned()
}

/// Does this device run native sites (the host, or an accelerator
/// [`super::kquant_gpu`] reads the blocks on)?
#[must_use]
pub fn supported(device: &Device) -> bool {
    crate::backend::is_flex(device) || super::kquant_gpu::blocks_supported(device)
}

/// The prefill route table shared by sites of `w`'s shape and kind on
/// `device` ([`Site::route`]).
fn shared_route(w: &KQuantWeight, device: &Device) -> Arc<[AtomicU8; 48]> {
    // Keyed by value (shape, kind) and by device equality — no Debug strings.
    type Key = (usize, usize, Kind);
    type Row = Vec<(Device, Arc<[AtomicU8; 48]>)>;
    static R: OnceLock<Mutex<HashMap<Key, Row>>> = OnceLock::new();
    let mut m = R.get_or_init(Mutex::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let row = m.entry((w.inp, w.out, w.kind)).or_default();
    if let Some((_, r)) = row.iter().find(|(d, _)| d == device) {
        return Arc::clone(r);
    }
    let r: Arc<[AtomicU8; 48]> = Arc::new([const { AtomicU8::new(0) }; 48]);
    row.push((device.clone(), Arc::clone(&r)));
    r
}

/// Register `w` under `id` in `group` (the weights id its precision knob
/// is tuned under) and return the param's placeholder value: a zero-stride
/// `[in, out]` tensor (the shape, no bytes).
#[must_use]
pub fn register(id: ParamId, w: KQuantWeight, device: &Device, group: &str) -> Tensor<2> {
    let ph = placeholder(&w, device);
    let gpu = (!crate::backend::is_flex(device)).then(|| super::kquant_gpu::GpuWeight::upload(&w, device));
    if gpu.is_some() {
        w.bytes.release_resident();
    }
    insert(id, w, gpu, device, group, NATIVE);
    ph
}

/// Whether a token table of `need` device bytes goes on the card, given
/// the driver's free bytes (`None`: nothing reports the card, so no).
/// Freed-but-held pool pages are not in `driver_free` and must not be
/// added back: see [`token_table`].
const fn table_on_card(need: u64, driver_free: Option<u64>) -> bool {
    match driver_free {
        Some(free) => need <= free,
        None => false,
    }
}

/// The token table `w` as the value (`shape`, `[vocab, width]`) of param
/// `id`, for a graph loaded on `device`: every loader's one rule for where a
/// table goes. The file's blocks on `device`, or on the host when an
/// accelerator has no measured room for them; a gather dequantizes only the
/// rows it reads and a tied head runs over the same blocks. A graph loaded on
/// the host has it there; [`crate::onboard::place`] then moves it like any
/// other weight.
#[must_use]
pub fn token_table<const D: usize>(id: ParamId, w: KQuantWeight, device: &Device, group: &str, shape: impl Into<burn::tensor::Shape>) -> Tensor<D> {
    // Driver free, not `vram::available_on`: the table is a new persistent
    // allocation, exact-size from the driver, and the pool's freed-but-held
    // pages cannot serve it — counting them as room is the pool-slack OOM
    // (ROADMAP M-043). `available_on`'s idle credit is for transient work
    // reusing the pages it freed.
    let room = || table_on_card(super::kquant_gpu::device_bytes(&w), crate::vram::memory().map(|m| m.free));
    let home = if crate::backend::is_flex(device) || room() { device.clone() } else { crate::backend::cpu_device() };
    // Its own group: the precision knob over the projections never makes a
    // float copy of the vocabulary.
    let _ = register(id, w, &home, &format!("{group}#embed"));
    blank::<D>(&home).expand(shape.into())
}

/// The value of a param whose weight is a site: its shape, no bytes.
fn placeholder(w: &KQuantWeight, device: &Device) -> Tensor<2> {
    blank::<2>(device).expand([w.inp, w.out])
}

/// One zero on `device`, to be expanded to a site's shape.
pub(crate) fn blank<const D: usize>(device: &Device) -> Tensor<D> {
    Tensor::<D>::zeros([1; D], (device, crate::backend::float_dtype(device)))
}

/// A bank of `n` equal weights stored back to back in `whole` (`[n·out,
/// in]`, a GGUF expert tensor) as `n` host params, one site each, every one
/// a window of the same bytes: nothing is copied. A device gets them from
/// [`resident`], once placement has decided which.
///
/// # Panics
/// `whole` is not `n` equal weights.
#[must_use]
pub fn bank_params(whole: &KQuantWeight, n: usize, group: &str) -> Vec<Param<Tensor<2>>> {
    assert!(n > 0 && whole.out.is_multiple_of(n), "a bank of {n} over {} rows", whole.out);
    let device = crate::backend::cpu_device();
    let out = whole.out / n;
    let mut ph = None;
    (0..n)
        .map(|e| {
            let w = whole.split_rows(e * out..(e + 1) * out);
            let ph = ph.get_or_insert_with(|| placeholder(&w, &device)).clone();
            let id = ParamId::new();
            insert(id, w, None, &device, group, NATIVE);
            Param::initialized(id, ph)
        })
        .collect()
}

/// The weights of `homes` (equal in kind and shape) in one checked upload
/// on `device`: the bank, and a param per slot that reads its rows of it.
/// The new sites run at their home's precision, join its group (so the
/// precision knob covers them) and live until `guard` drops.
///
/// # Errors
/// Unequal weights, or an upload that did not land.
pub(crate) fn resident(homes: &[Arc<Site>], device: &Device, guard: &mut SiteGuard) -> Result<(Arc<super::kquant_gpu::GpuBank>, Vec<Param<Tensor<2>>>), String> {
    let ws: Vec<&KQuantWeight> = homes.iter().map(|s| &s.w).collect();
    let bank = super::kquant_gpu::GpuBank::upload(&ws, device)?;
    let ph = placeholder(ws[0], device);
    let ps = homes.iter().zip(bank.members()).map(|(h, g)| reader(h, g, &ph, device, guard)).collect();
    Ok((bank, ps))
}

impl AsRef<Self> for KQuantWeight {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl AsRef<KQuantWeight> for Site {
    fn as_ref(&self) -> &KQuantWeight {
        &self.w
    }
}

/// [`resident`] for one batch of rows ([`super::kquant_gpu::GpuBank::lend`]):
/// the homes serve on, so they keep their pages.
///
/// # Errors
/// Unequal weights.
pub(crate) fn lent(homes: &[Arc<Site>], device: &Device, guard: &mut SiteGuard) -> Result<(Arc<super::kquant_gpu::GpuBank>, Vec<Param<Tensor<2>>>), String> {
    let bank = super::kquant_gpu::GpuBank::lend(homes.to_vec(), device)?;
    let ph = placeholder(&homes[0].w, device);
    let ps = homes.iter().zip(bank.members()).map(|(h, g)| copy_reader(h, g, &ph, device, guard)).collect();
    Ok((bank, ps))
}

/// A param that reads `home`'s blocks from its copy `there`.
fn reader(home: &Site, there: super::kquant_gpu::GpuWeight, ph: &Tensor<2>, device: &Device, guard: &mut SiteGuard) -> Param<Tensor<2>> {
    // The upload read the blocks; the device serves them now.
    home.w.release_resident();
    copy_reader(home, there, ph, device, guard)
}

fn copy_reader(home: &Site, there: super::kquant_gpu::GpuWeight, ph: &Tensor<2>, device: &Device, guard: &mut SiteGuard) -> Param<Tensor<2>> {
    let id = ParamId::new();
    insert(id, home.w.clone(), Some(there), device, &home.group, home.mode.load(Ordering::Relaxed));
    guard.0.push(id);
    Param::initialized(id, ph.clone())
}

/// Put `home` in slot `slot` of `bank` ([`resident`]), over what is there:
/// the param that reads it, and what to wait for ([`super::kquant_gpu::GpuBank::replace`]).
///
/// # Errors
/// `home` is not of the bank's kind and shape.
pub(crate) fn resident_at(home: &Arc<Site>, bank: &super::kquant_gpu::GpuBank, slot: usize, device: &Device, guard: &mut SiteGuard) -> Result<(Param<Tensor<2>>, Tensor<1>), String> {
    let done = bank.replace(slot, Arc::clone(home), device)?;
    let there = bank.member(slot);
    Ok((reader(home, there, &placeholder(&home.w, device), device, guard), done))
}

/// Sites that live as long as this guard: a resident expert's, or a whole
/// model's (held by its graph, so unloading frees its blocks).
#[derive(Debug, Default)]
pub struct SiteGuard(Vec<ParamId>);

impl SiteGuard {
    /// Free `id`'s site with this guard, if it is one.
    pub fn add(&mut self, id: ParamId) {
        if site(&id).is_some() {
            self.0.push(id);
        }
    }
}

impl Drop for SiteGuard {
    fn drop(&mut self) {
        if let Ok(mut r) = registry().write() {
            self.0.iter().for_each(|id| drop(r.remove(id)));
        }
    }
}

fn insert(id: ParamId, w: KQuantWeight, gpu: Option<super::kquant_gpu::GpuWeight>, device: &Device, group: &str, mode: u8) {
    let s = Site::made(w, gpu, device, group, mode);
    if let Ok(mut r) = registry().write() {
        r.insert(id, Arc::new(s));
    }
}

/// Forget the sites of `ids`: their model is gone, and their blocks go with
/// the last reader (an accelerator's copy is freed).
pub fn unregister(ids: impl IntoIterator<Item = ParamId>) {
    if let Ok(mut r) = registry().write() {
        for id in ids {
            r.remove(&id);
        }
    }
}

/// A `Param` for `w` on `device`, registered in `group` ([`register`]).
#[must_use]
pub fn param(w: KQuantWeight, device: &Device, group: &str) -> Param<Tensor<2>> {
    let id = ParamId::new();
    let ph = register(id, w, device, group);
    Param::initialized(id, ph)
}

/// `(act(x · gate) ⊙ (x · up)) · down` over prompt rows with no
/// intermediate in f32 ([`super::tile_gpu::swiglu`]), where all three are
/// native accelerator sites, the model's judge accepted half-precision
/// prefill, and it beats the three projections' own routes (raced once per
/// machine and shape). `None`: run them apart.
#[must_use]
pub fn swiglu_tiled(x: &Tensor<2>, weights: [&Param<Tensor<2>>; 3], act: super::Activation) -> Option<Tensor<2>> {
    use super::launch::{Later, Shape, Timer};
    use super::tile_gpu::Cores;
    let [m, _] = x.dims();
    if m == 1 || !matches!(act, super::Activation::Silu | super::Activation::GeluTanh) || !crate::flex::switches::half_prefill_on() || super::refarith::enabled() {
        return None;
    }
    let sites = [site(&weights[0].id)?, site(&weights[1].id)?, site(&weights[2].id)?];
    let [g, u, d] = &sites;
    let native = sites.iter().all(|s| s.is_native() && s.tiled());
    if !native || g.shape() != u.shape() || d.w.inp != g.w.out || x.dims()[1] != g.w.inp {
        return None;
    }
    fn fused([g, u, d]: &[Arc<Site>; 3], x: Tensor<2>, act: super::Activation, cores: Cores) -> Option<Tensor<2>> {
        let _s = crate::prof::scope("kq.tiles.ffn");
        super::tile_gpu::swiglu(x, g.gpu_native()?, u.gpu_native()?, d.gpu_native()?, act, cores)
    }
    let level = u32::from(crate::flex::switches::lossy_prefill());
    if crate::flex::switches::half_prefill_forced() {
        return fused(&sites, x.clone(), act, Cores::of(level)?);
    }
    fn race(s: &[Arc<Site>; 3], x: &Tensor<2>, act: super::Activation, level: u32, t: &Timer<'_>) -> Option<(super::launch::Config, f64)> {
        let held = std::cell::RefCell::new(None);
        let run = |c: super::launch::Config| {
            *held.borrow_mut() = if let Some(cores) = Cores::of(c[0]) {
                fused(s, x.clone(), act, cores)
            } else {
                Some(s[2].forward(act.gate(s[0].forward(x.clone()), s[1].forward(x.clone()))))
            };
        };
        let best = t.fastest((0..=level).rev().map(|a| [a, 0, 0]), 1, &run, &|| {
            let _ = burn::tensor::Device::sync(&s[0].device);
        })?;
        if crate::auto::trace_on() {
            eprintln!("[mummu] k-quant SwiGLU [{} x {}] m={}: {} {:.3} ms", s[0].w.inp, s[0].w.out, x.dims()[0], Cores::of(best.0[0]).map_or_else(|| "three products".into(), |c| format!("one tiled op ({c:?})")), best.1);
        }
        Some(best)
    }
    let kinds = sites.iter().fold(0, |k, s| k * 8 + s.w.kind as usize);
    let shape = Shape {
        kernel: "kq-swiglu-prefill-v3",
        device: format!("{:?}", sites[0].device),
        dims: [sites[0].w.inp, sites[0].w.out, kinds, m.next_power_of_two(), level as usize, usize::from(act != super::Activation::Silu), 0, 0],
    };
    let (c, _) = super::launch::pick(&shape, || [level, 0, 0], &|t| race(&sites, x, act, level, t), || {
        // A waiting race keeps no weight alive.
        let weak = sites.each_ref().map(Arc::downgrade);
        let rows = x.dims();
        Later {
            bytes: (4 * 3 * m * sites[0].w.out + 4 * sites[0].w.inp * sites[0].w.out) as u64,
            long: true,
            race: Box::new(move |t| {
                let s = [weak[0].upgrade()?, weak[1].upgrade()?, weak[2].upgrade()?];
                let x = Tensor::ones(rows, (&s[0].device, crate::backend::float_dtype(&s[0].device)));
                race(&s, &x, act, level, t)
            }),
        }
    });
    fused(&sites, x.clone(), act, Cores::of(c[0])?)
}

/// The shape of a host site's prefill route race (an accelerator's:
/// [`Site::accelerator_route`]): what the arms' timing depends on (block
/// kind, shape, row bucket, device), not which layer the site is. Every
/// site of one shape shares one race, through [`super::launch::pick`] like
/// the accelerator's: a process with idle time answers on the fixed
/// default (the integer arm, as one row does) and races later while idle,
/// so a first answer's rounding does not depend on a race on its own
/// prompt; the pick then persists for every later start.
fn host_route_shape(kind: Kind, inp: usize, out: usize, bucket: usize, device: &Device) -> super::launch::Shape {
    super::launch::Shape { kernel: "kq-prefill-host-v1", device: format!("{device:?}"), dims: [inp, out, kind as usize, bucket, 0, 0, 0, 0] }
}

/// Which race of a shape `m` rows belong to.
fn route_bucket(m: usize) -> usize {
    (m.next_power_of_two().trailing_zeros() as usize).min(11)
}

impl Site {
    /// The group it was registered in ([`register`]).
    #[must_use]
    pub fn group(&self) -> &str {
        &self.group
    }

    /// The file's block format.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.w.kind
    }

    /// `(outputs, inputs)`.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.w.out, self.w.inp)
    }

    /// Does the site run its file blocks (not a materialized f32 / Q8)?
    #[must_use]
    pub fn is_native(&self) -> bool {
        self.mode.load(Ordering::Relaxed) == NATIVE
    }

    /// The file blocks' byte count.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.w.bytes()
    }

    /// Bytes the file blocks take on an accelerator.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        super::kquant_gpu::device_bytes(&self.w)
    }

    /// The device the site computes on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// `x [rows, in]` → `[rows, out]` at the site's precision.
    #[must_use]
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mode = self.mode.load(Ordering::Relaxed);
        if mode != NATIVE {
            return super::linear::project(x, self.materialized(mode));
        }
        let [m, _] = x.dims();
        if m == 1 && self.gpu.is_some() {
            // One row on the card is the decode step's own kernel (the
            // framed launches read the same blocks); the dequantized arm
            // would compile a matmul to race it and hold the weight as
            // floats beside it. On the host there is no such cost, so one
            // row races below like any other bucket instead of always
            // taking the integer path by hand.
            return self.integer(x);
        }
        // Host prefill: the activation-quantizing arms (integer, panels)
        // only where the model's judge accepted them
        // ([`crate::flex::switches::int_prefill_on`]); otherwise the exact
        // f32-activation arm, whatever the clock says. One row is decode,
        // where the integer arm is the accepted baseline and the exact arm
        // is the challenger, so the race decides there either way.
        if m > 1 && self.gpu.is_none() && !crate::flex::switches::int_prefill_on() {
            return self.dequantized(x);
        }
        let b = route_bucket(m);
        // Accelerator prefill: the f16 tensor-core arm only where the
        // model's judge accepted it ([`crate::flex::switches::half_prefill_on`]);
        // its verdicts live in their own route slots (the exact arms'
        // race never sees it).
        let half = self.gpu.is_some() && crate::flex::switches::half_prefill_on() && (self.tiled() || self.half_fits());
        let half = if half { crate::flex::switches::lossy_prefill() } else { 0 };
        if half > 0 && crate::flex::switches::half_prefill_forced() {
            return self.on_route(if self.tiled() { 4 + u32::from(half) } else { 4 }, x);
        }
        let slot = b + 12 * usize::from(half);
        match self.route[slot].load(Ordering::Relaxed) {
            1 => self.integer(x),
            2 => self.dequantized(x),
            3 => self.panels(x),
            r @ (4..=7) => self.on_route(u32::from(r), x),
            _ if self.gpu.is_some() => self.accelerator_route(x, b, half),
            _ => self.host_route(x, b),
        }
    }

    /// The host's prefill at a row bucket (`2^b` rows) without a route yet:
    /// raced once per machine ([`super::launch`]), as the accelerator's is.
    /// While the race waits it runs the integer arm, the one a single row
    /// takes, so a first answer rounds as every later start's does until
    /// the pick lands. The panel GEMM joins the race where it runs.
    fn host_route(&self, x: Tensor<2>, b: usize) -> Tensor<2> {
        use super::launch::{Later, Timer};
        fn race(s: &Site, x: &Tensor<2>, t: &Timer<'_>) -> Option<(super::launch::Config, f64)> {
            // Outputs live until after the sync: a fusion backend may drop
            // work whose result is never held.
            let held = std::cell::RefCell::new(None);
            let arms = [1, 2, 3].into_iter().filter(|a| *a < 3 || s.w.has_gemm()).map(|a| [a, 0, 0]);
            let best = t.fastest(arms, 1, &|c| *held.borrow_mut() = Some(s.on_host_route(c[0], x.clone())), &|| {
                let _ = burn::tensor::Device::sync(&s.device);
            })?;
            if crate::auto::trace_on() {
                let arm = ["", "integer", "dequantized", "panels"][best.0[0] as usize];
                eprintln!("[mummu] k-quant prefill [{} x {}] m={}: {arm} {:.3} ms", s.w.inp, s.w.out, x.dims()[0], best.1);
            }
            Some(best)
        }
        let shape = host_route_shape(self.w.kind, self.w.inp, self.w.out, b, &self.device);
        let (c, raced) = super::launch::pick(&shape, || [1, 0, 0], &|t| race(self, &x, t), || {
            // A waiting race keeps no weight alive.
            let find = registry().read().ok().and_then(|r| r.iter().find(|(_, s)| std::ptr::eq(&***s, self)).map(|(_, s)| Arc::downgrade(s)));
            let (rows, inp) = (x.dims()[0], self.w.inp);
            Later {
                bytes: 0,
                long: false,
                race: Box::new(move |t| {
                    let s = find.as_ref()?.upgrade()?;
                    race(&s, &Tensor::ones([rows, inp], (&s.device, crate::backend::float_dtype(&s.device))), t)
                }),
            }
        });
        if raced {
            self.route[b].store(u8::try_from(c[0]).unwrap_or(1), Ordering::Relaxed);
        }
        self.on_host_route(c[0], x)
    }

    fn on_host_route(&self, route: u32, x: Tensor<2>) -> Tensor<2> {
        match route {
            2 => self.dequantized(x),
            3 => self.panels(x),
            _ => self.integer(x),
        }
    }

    /// The accelerator's prefill at a row bucket (`2^b` rows) without a route
    /// yet: raced once per machine ([`super::launch`]). While the race waits it
    /// runs the tiled arm where that is allowed (one kernel to compile), else
    /// the integer arm, compiled for the decode step already; the others'
    /// matmul is several kernels to compile and tune.
    fn accelerator_route(&self, x: Tensor<2>, b: usize, half: u8) -> Tensor<2> {
        use super::launch::{Config, Later, Shape, Timer};
        fn race(s: &Site, x: &Tensor<2>, half: u8, t: &Timer<'_>) -> Option<(Config, f64)> {
            // Outputs live until after the sync: a fusion backend may drop
            // work whose result is never held.
            let held = std::cell::RefCell::new(None);
            let arms = (1..=2).chain(4..=4 + u32::from(half)).filter(|a| match a {
                4 => half > 0 && s.half_fits(),
                5.. => s.tiled(),
                _ => true,
            });
            let arms = arms.map(|a| [a, 0, 0]);
            let best = t.fastest(arms, 1, &|c| *held.borrow_mut() = Some(s.on_route(c[0], x.clone())), &|| {
                let _ = burn::tensor::Device::sync(&s.device);
            })?;
            if crate::auto::trace_on() {
                let arm = ["", "integer", "dequantized", "", "half", "tiled half", "tiled half, half sums"][best.0[0] as usize];
                eprintln!("[mummu] k-quant prefill [{} x {}] m={}: {arm} {:.3} ms", s.w.inp, s.w.out, x.dims()[0], best.1);
            }
            Some(best)
        }
        let shape = Shape {
            kernel: "kq-prefill-v3",
            device: format!("{:?}", self.device),
            dims: [self.w.inp, self.w.out, self.w.kind as usize, b, usize::from(half), 0, 0, 0],
        };
        let (c, raced) = super::launch::pick(&shape, || [if half > 0 && self.tiled() { 4 + u32::from(half) } else { 1 }, 0, 0], &|t| race(self, &x, half, t), || {
            // A waiting race keeps no weight alive.
            let find = registry().read().ok().and_then(|r| r.iter().find(|(_, s)| std::ptr::eq(&***s, self)).map(|(_, s)| Arc::downgrade(s)));
            let (rows, inp) = (x.dims()[0], self.w.inp);
            Later {
                // The arms' own weight, as floats.
                bytes: (self.w.inp * self.w.out * 4) as u64,
                long: true,
                race: Box::new(move |t| {
                    let s = find.as_ref()?.upgrade()?;
                    race(&s, &Tensor::ones([rows, inp], (&s.device, crate::backend::float_dtype(&s.device))), half, t)
                }),
            }
        });
        if raced {
            self.route[b + 12 * usize::from(half)].store(u8::try_from(c[0]).unwrap_or(1), Ordering::Relaxed);
        }
        self.on_route(c[0], x)
    }

    fn on_route(&self, route: u32, x: Tensor<2>) -> Tensor<2> {
        match route {
            2 => self.dequantized(x),
            4 => self.half(x),
            r => match super::tile_gpu::Cores::of(r.saturating_sub(4)) {
                Some(cores) => self.tiles(x, cores),
                None => self.integer(x),
            },
        }
    }

    /// The storage tier this site runs at, for labels and byte budgets:
    /// native Q4_K/Q5_K as Q4, Q6_K/Q8_0 as Q8; the f32 and Q8 settings as
    /// themselves.
    #[must_use]
    pub fn precision(&self) -> crate::pack::Precision {
        use crate::pack::Precision as P;
        match self.mode.load(Ordering::Relaxed) {
            F32 => P::F32,
            Q8 => P::Q8,
            _ => match self.w.kind {
                Kind::Q4K | Kind::Q5K | Kind::Q40 | Kind::Q50 | Kind::Mxfp4 => P::Q4,
                Kind::Q6K | Kind::Q80 => P::Q8,
            },
        }
    }

    /// The accelerator blocks, while the site runs at its native precision
    /// (the fused GEMV epilogues of [`super::linear`] read them).
    #[must_use]
    pub fn gpu_native(&self) -> Option<&super::kquant_gpu::GpuWeight> {
        self.gpu.as_ref().filter(|_| self.mode.load(Ordering::Relaxed) == NATIVE)
    }

    fn integer(&self, x: Tensor<2>) -> Tensor<2> {
        let _s = crate::prof::scope("kq.int");
        if let Some(g) = &self.gpu {
            return g.gemv(x);
        }
        let [m, _] = x.dims();
        let device = x.device();
        let xs = x
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 activations");
        let y = self.w.matmul(&xs, m);
        Tensor::from_data(
            TensorData::new(y, [m, self.w.out]),
            (&device, crate::backend::float_dtype(&device)),
        )
    }

    /// The panel GEMM ([`KQuantWeight::matmul_gemm`]); the integer arm
    /// where it does not run.
    fn panels(&self, x: Tensor<2>) -> Tensor<2> {
        let _s = crate::prof::scope("kq.panels");
        if self.gpu.is_some() || !self.w.has_gemm() {
            return self.integer(x);
        }
        let [m, _] = x.dims();
        let device = x.device();
        let xs = x
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 activations");
        // In one part of 8 bits, but for the blocks that says too little of.
        let mut xs = xs;
        let peaks = Acts::take_peaks(self.w.kind, &mut xs, self.w.inp);
        let mut y = self.share.matmul(&self.w, &xs, m).unwrap_or_else(|| self.w.matmul_gemm(&xs, m).expect("gemm available"));
        self.w.add_blocks(&peaks, &mut y);
        Tensor::from_data(
            TensorData::new(y, [m, self.w.out]),
            (&device, crate::backend::float_dtype(&device)),
        )
    }

    /// The accelerator's f16 tensor-core arm (only offered with a GPU
    /// weight; see [`Self::forward`]).
    fn half(&self, x: Tensor<2>) -> Tensor<2> {
        let _s = crate::prof::scope("kq.half");
        match &self.gpu {
            Some(g) => g.half(x),
            None => self.dequantized(x),
        }
    }

    /// Can the half arm unpack this site's blocks inside its own tiles
    /// ([`super::tile_gpu`])?
    fn tiled(&self) -> bool {
        self.gpu.is_some() && super::tile_gpu::supported(&self.device)
    }

    /// The half arm unpacked inside the multiply: the same rounding, and no
    /// weight-sized transient. Rounded further where `cores` do.
    fn tiles(&self, x: Tensor<2>, cores: super::tile_gpu::Cores) -> Tensor<2> {
        let _s = crate::prof::scope("kq.tiles");
        match &self.gpu {
            Some(g) => super::tile_gpu::matmul(x, g, cores),
            None => self.dequantized(x),
        }
    }

    fn dequantized(&self, x: Tensor<2>) -> Tensor<2> {
        let _s = crate::prof::scope("kq.deq");
        if let Some(g) = &self.gpu {
            return g.dequantized(x);
        }
        let [m, _] = x.dims();
        let device = x.device();
        let xs = x
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("f32 activations");
        let y = self.w.matmul_dequant(&xs, m);
        Tensor::from_data(
            TensorData::new(y, [m, self.w.out]),
            (&device, crate::backend::float_dtype(&device)),
        )
    }

    /// The weight as a float `[in, out]` tensor (for readers that need the
    /// values: clustering, partial views).
    #[must_use]
    pub fn float(&self) -> Tensor<2> {
        let v = self.w.dequantize_in_out();
        Tensor::from_data(
            TensorData::new(v, [self.w.inp, self.w.out]),
            (&self.device, crate::backend::float_dtype(&self.device)),
        )
    }

    /// Has the accelerator room for the f16 arm, which holds the whole
    /// weight as halves while it runs? Without it the arm is none: an
    /// allocation that fails there poisons the device, it does not lose a
    /// race. (An output layer of 248320 tokens takes 1 GB beside a model
    /// that fills the card.) The f32 arm expands a slab at a time and always
    /// fits.
    fn half_fits(&self) -> bool {
        const SMALL: u64 = 64 << 20;
        let need = 2 * (self.w.inp * self.w.out) as u64;
        need <= SMALL || crate::vram::memory().is_none_or(|m| 2 * need <= m.free)
    }

    fn extra_bytes(&self, mode: u8) -> u64 {
        let n = (self.w.inp * self.w.out) as u64;
        match mode {
            F32 => 4 * n,
            Q8 => n + n / 8,
            _ => 0,
        }
    }

    /// The weight as `mode`'s tensor, made on first use: a site that never
    /// runs (the home of an expert resident elsewhere) holds nothing extra.
    fn materialized(&self, mode: u8) -> Tensor<2> {
        let made = |alt: &Option<(u8, Tensor<2>)>| alt.as_ref().filter(|(m, _)| *m == mode).map(|(_, t)| t.clone());
        let alt = || self.alt.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut alt = alt();
            if let Some(t) = made(&alt) {
                return t;
            }
            *alt = None; // drop the other materialization first
        }
        // Made outside the lock: it is split among the pool's threads, and
        // one that waits for the others may take up work that needs this very
        // weight. Two that make it at once waste work, no more.
        let f = self.float();
        let t = if mode == Q8 && crate::quant::QuantPolicy::Q8.eligible(&f.dims()) {
            crate::quant::quantize_weight(crate::quant::QuantPolicy::Q8, f)
        } else {
            f
        };
        let mut alt = alt();
        if let Some(t) = made(&alt) {
            return t;
        }
        // Not kept for a mode that was left meanwhile.
        if self.mode.load(Ordering::Relaxed) == mode {
            *alt = Some((mode, t.clone()));
        }
        t
    }

    #[doc(hidden)]
    pub fn set_mode(&self, mode: u8) {
        // First, so that what is being made for the old one is not kept.
        self.mode.store(mode, Ordering::Relaxed);
        if let Ok(mut alt) = self.alt.lock()
            && alt.as_ref().is_some_and(|(m, _)| *m != mode)
        {
            *alt = None;
        }
        if mode != NATIVE {
            self.release_coarse(); // read on native blocks only
        }
    }
}

/// The storage tier of weight `p`: its native site's
/// ([`Site::precision`]), else from its dtype (Q8S → Q8, any other packed
/// → Q4, half → F16, float → F32). A native param's own tensor is only a
/// placeholder in the device's float type, so reading its dtype would
/// label every native weight F32 (roadmap M-590).
#[must_use]
pub fn precision_of(p: &Param<Tensor<2>>) -> crate::pack::Precision {
    use burn::tensor::{DType, quantization::QuantValue};
    if let Some(s) = site(&p.id) {
        return s.precision();
    }
    match p.val().dtype() {
        DType::QFloat(s) if s.value == QuantValue::Q8S => crate::pack::Precision::Q8,
        DType::QFloat(_) => crate::pack::Precision::Q4,
        DType::F16 | DType::BF16 => crate::pack::Precision::F16,
        _ => crate::pack::Precision::F32,
    }
}

/// The value tensor of `p` — its site's dequantized weight when native,
/// else the param's own tensor.
#[must_use]
pub fn value(p: &Param<Tensor<2>>) -> Tensor<2> {
    site(&p.id).map_or_else(|| p.val(), |s| s.float())
}

/// The auto knob over every native site of `group`: setting 0 native
/// (default), 1 f32 (lossless to the file), 2 block-32 Q8 (lossy, judged).
/// A setting whose extra bytes do not fit in half of `MemAvailable` is
/// unavailable ([`precision_fits`]).
#[must_use]
pub fn precision_knob(group: &str) -> Option<(crate::auto::Knob, Box<dyn Fn(usize)>)> {
    let sites: Vec<Arc<Site>> = registry()
        .read()
        .ok()?
        .values()
        .filter(|s| s.group == group)
        .cloned()
        .collect();
    if sites.is_empty() {
        return None;
    }
    let group = group.to_string();
    // Only the settings that fit are offered, so a race never times a
    // setting that silently stayed native.
    let modes: Vec<u8> = [NATIVE, F32, Q8]
        .into_iter()
        .filter(|&m| m == NATIVE || precision_fits(&sites, m))
        .collect();
    Some((
        crate::auto::Knob {
            name: "weights-precision".into(),
            settings: modes.len(),
            raced_inside: false,
        },
        Box::new(move |s| {
            let mode = modes.get(s).copied().unwrap_or(NATIVE);
            // The group as it is now: placement may have moved sites since.
            let now: Vec<Arc<Site>> = registry().read().map_or_else(|_| Vec::new(), |r| r.values().filter(|s| s.group == group).cloned().collect());
            now.iter().for_each(|site| site.set_mode(mode));
        }),
    ))
}

/// The [`precision_knob`] setting that runs `group` at `mode` ([`F32`],
/// [`Q8`]); `None`: it does not fit in memory here.
#[must_use]
pub fn precision_setting(group: &str, mode: u8) -> Option<usize> {
    let sites: Vec<Arc<Site>> = registry()
        .read()
        .ok()?
        .values()
        .filter(|s| s.group == group)
        .cloned()
        .collect();
    let modes: Vec<u8> = [NATIVE, F32, Q8]
        .into_iter()
        .filter(|&m| m == NATIVE || precision_fits(&sites, m))
        .collect();
    modes.iter().position(|&m| m == mode)
}

/// Most a precision alternative may hold, as a multiple of the group's
/// native bytes. A setting is a copy of every weight: past this the race
/// itself would multiply the model's peak memory (f32 of a 4-bit MoE is
/// 7x the file, 28 GB for OLMoE-1B-7B) for a setting the bandwidth-bound
/// decode cannot win. Q8 of a 4-bit file (~1.9x) and f32 of an 8-bit
/// one (~3.8x) stay in the race.
const MAX_ALT_OVER_NATIVE: u64 = 4;

fn precision_fits(sites: &[Arc<Site>], mode: u8) -> bool {
    let need: u64 = sites.iter().map(|s| s.extra_bytes(mode)).sum();
    let native: u64 = sites.iter().map(|s| s.w.bytes() as u64).sum();
    // Each site's extra bytes land on its own device: host RAM against
    // `MemAvailable`, an accelerator's against its free memory. Judging
    // GPU sites by host RAM let OLMoE's f32 setting (~4x its Q4_K experts)
    // be tried in 16 GB of VRAM, which aborted out of device memory.
    let on_host = |s: &&Arc<Site>| crate::backend::is_flex(&s.device);
    let host: u64 = sites.iter().filter(on_host).map(|s| s.extra_bytes(mode)).sum();
    let dev: u64 = need - host;
    // Making a weight's Q8 goes through its whole f32 there.
    let through = sites.iter().filter(|s| !on_host(s)).map(|s| s.extra_bytes(F32)).max().unwrap_or(0);
    need <= MAX_ALT_OVER_NATIVE * native
        && crate::auto::mem_available_bytes().is_none_or(|a| host <= a / 2)
        && (dev == 0 || crate::vram::memory().is_none_or(|m| dev + through <= m.free / 2))
}

/// The precision `group`'s native sites run at now (`None`: no sites) —
/// what a [`precision_knob`] setting actually got: one whose extra bytes
/// do not fit leaves the sites native.
#[must_use]
pub fn group_precision(group: &str) -> Option<crate::pack::Precision> {
    registry()
        .read()
        .ok()?
        .values()
        .find(|s| s.group == group)
        .map(|s| s.precision())
}

/// Bytes held natively under `group`.
#[must_use]
pub fn group_bytes(group: &str) -> u64 {
    registry().read().map_or(0, |r| {
        r.values()
            .filter(|s| s.group == group)
            .map(|s| s.w.bytes() as u64)
            .sum()
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn prefetch_advises_mapped_pages_and_nothing_owned() {
        // Owned bytes are already in RAM: nothing to stage.
        assert_eq!(Blocks::from(vec![7u8; 8192]).prefetch(), 0);
        // A mapped window advises its bytes (where the OS has WILLNEED).
        let path = std::env::temp_dir().join(format!("mummu-prefetch-{}", std::process::id()));
        std::fs::write(&path, vec![3u8; 16384]).expect("write");
        let file = std::fs::File::open(&path).expect("open");
        // SAFETY: read-only map of a file this test owns and does not rewrite.
        let map = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.expect("map"));
        let blocks = Blocks::Mapped(map, 4096..12288);
        let advised = blocks.prefetch();
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert_eq!(advised, 8192);
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        assert_eq!(advised, 0);
        assert_eq!(blocks.prefetch_range(0..0), 0, "an empty range advises nothing");
        drop(blocks);
        let _ = std::fs::remove_file(path);
    }

    /// The pool-slack case (M-043): a table that fits only once the pool's
    /// freed-but-held pages are counted as free stays on the host — those
    /// pages cannot serve its exact-size persistent allocation. Only the
    /// driver's free bytes are room, and no reading is no room.
    #[test]
    fn a_token_table_does_not_spend_freed_but_held_pages() {
        let gib = 1 << 30;
        // 7.7 GiB held of which 4.4 live, 4.3 GiB driver-free beside it:
        // a 5 GiB table fits the in-use arithmetic, not the card.
        assert!(!table_on_card(5 * gib, Some(43 * gib / 10)));
        assert!(table_on_card(4 * gib, Some(43 * gib / 10)));
        assert!(table_on_card(43 * gib / 10, Some(43 * gib / 10)), "exactly the free bytes fit");
        assert!(!table_on_card(1, None), "no reading, no room");
    }

    pub(crate) fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }

    /// In a process with idle time to race in, a host prompt over a shape it
    /// has not met is answered on the fixed default (the integer arm) with
    /// the same bits every time, and the route race runs later, in no room
    /// and no quiet moment: it holds no device buffers. A shape this
    /// machine already has a pick for has nothing to defer.
    #[test]
    fn host_races_wait_for_idle_time() {
        use crate::nn::launch;
        struct Later;
        impl Drop for Later {
            fn drop(&mut self) {
                launch::race_later(false);
            }
        }
        let device = crate::backend::cpu_device();
        let (out, inp, m) = (232usize, 768usize, 5usize);
        if launch::known(&host_route_shape(Kind::Q4K, inp, out, route_bucket(m), &device)).is_some() {
            return;
        }
        let w = KQuantWeight::new(Kind::Q4K, out, inp, blocks(Kind::Q4K, out, inp)).expect("blocks");
        let p = param(w, &device, "host-races-wait");
        let site = site(&p.id).expect("a site");
        let xs: Vec<f32> = (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        let x = Tensor::<2>::from_data(TensorData::new(xs, [m, inp]), &device);
        let prof = Arc::new(crate::flex::switches::Profile::default());
        (crate::flex::switches::int_prefill_knob(&prof).1)(1);
        let _later = Later;
        launch::race_later(true);
        let (first, second) = crate::flex::switches::scoped(Some(Arc::clone(&prof)), || {
            let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            (v(site.forward(x.clone())), v(site.forward(x.clone())))
        });
        assert_eq!(first, second, "the default, bit for bit");
        assert_eq!(site.route[route_bucket(m)].load(Ordering::Relaxed), 0, "noted, not raced on the prompt");
        let s = launch::settle(0, false, || false);
        assert!(s.raced >= 1, "{s:?}");
        let _ = crate::flex::switches::scoped(Some(prof), || site.forward(x));
        assert_ne!(site.route[route_bucket(m)].load(Ordering::Relaxed), 0, "raced while idle");
    }

    /// A prompt goes through the panels in one part of 8 bits, but a block with
    /// a value far above its others as floats.
    #[test]
    fn a_prompts_peaks_are_multiplied_as_floats() {
        for kind in [Kind::Q4K, Kind::Q6K, Kind::Q80, Kind::Q40] {
            let (out, inp, m) = (40, 512, 24);
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).expect("blocks");
            if !w.has_gemm() {
                return;
            }
            let mut s = 11u64;
            let mut x: Vec<f32> = (0..m * inp).map(|_| (f32::from(lcg(&mut s)) - 128.0) / 64.0).collect();
            for r in [3, 17] {
                x[r * inp + 100] = 9000.0;
            }
            let peaks = Acts::take_peaks(kind, &mut x.clone(), inp);
            assert_eq!(peaks.0.iter().map(|(b, r, _)| (*b, r.clone())).collect::<Vec<_>>(), [(100 / kind.block(), vec![3, 17])], "{kind:?}");
            let want = w.matmul_dequant(&x, m);
            let site = Site::unlisted(w);
            let got = site.panels(Tensor::from_data(TensorData::new(x.clone(), [m, inp]), &crate::backend::cpu_device()));
            let got = got.into_data().try_into_vec::<f32>().expect("floats");
            for (r, (g, e)) in got.chunks_exact(out).zip(want.chunks_exact(out)).enumerate() {
                let size = e.iter().fold(0f32, |a, v| a.max(v.abs()));
                let most = g.iter().zip(e).fold(0f32, |a, (g, e)| a.max((g - e).abs()));
                assert!(most < if [3, 17].contains(&r) { 1e-3 } else { 2e-2 } * size, "{kind:?} row {r}: {most} of {size}");
            }
        }
    }

    /// One row has its own race bucket: the decode route is measured, not
    /// borrowed from a prompt bucket or fixed by hand.
    #[test]
    fn one_row_races_in_its_own_bucket() {
        assert_eq!(route_bucket(1), 0);
        assert_eq!(route_bucket(2), 1);
        assert_eq!(route_bucket(3), 2);
    }

    /// The quantizer's rounding tricks give the bytes of the library's
    /// roundings: at every tie, beside it, and across the whole range.
    #[test]
    fn rounding_tricks_have_the_library_roundings_bytes() {
        let ties = (-254i16..=254).flat_map(|i| {
            let tie = (f32::from(i) / 2.0).to_bits();
            [tie.wrapping_sub(1), tie, tie.wrapping_add(1)]
        });
        for v in ties.chain((0..0x42fe_0000).step_by(997)).map(f32::from_bits) {
            for v in [v, -v] {
                if v.abs() <= 127.0 {
                    assert_eq!(nearest_away(v), v.round() as i8, "{v}");
                    assert_eq!(nearest_even(v), v.round_ties_even() as i8, "{v}");
                }
            }
        }
    }

    /// A bank's members are windows of the stacked tensor, a staged copy
    /// answers with the same bits, and its sites go with it.
    #[test]
    fn bank_members_are_rows_and_a_copy_frees_its_sites() {
        let device = crate::backend::cpu_device();
        let (n, out, inp) = (3, 32, 256);
        let whole = KQuantWeight::new(Kind::Q5K, n * out, inp, blocks(Kind::Q5K, n * out, inp)).unwrap();
        let ps = bank_params(&whole, n, "bank-test");
        let x = Tensor::<2>::from_data(TensorData::new((0..inp).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>(), [1, inp]), &device);
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let all = v(Tensor::from_data(TensorData::new(whole.matmul(&v(x.clone()), 1), [1, n * out]), &device));
        for (e, p) in ps.iter().enumerate() {
            let y = v(site(&p.id).unwrap().forward(x.clone()));
            // One host row races the integer arm against the exact one, so
            // either arm's bits are the member's answer.
            let exact = whole.matmul_dequant(&v(x.clone()), 1);
            assert!(y == all[e * out..(e + 1) * out] || y == exact[e * out..(e + 1) * out], "member {e}");
        }
        let mut guard = SiteGuard::default();
        guard.add(ps[1].id);
        drop(guard);
        assert!(site(&ps[1].id).is_none(), "freed with its guard");
        assert!(site(&ps[0].id).is_some(), "the others stay");
    }

    /// `n` experts of `mid x hidden` gate and up and `hidden x mid` down, in
    /// the kinds given, as sites.
    fn experts(kinds: [Kind; 3], n: usize, hidden: usize, mid: usize) -> Vec<[Arc<Site>; 3]> {
        let bank = |k: Kind, out: usize, inp: usize| -> Vec<Arc<Site>> {
            let w = KQuantWeight::new(k, n * out, inp, blocks(k, n * out, inp)).unwrap();
            bank_params(&w, n, "experts-test").iter().map(|p| site(&p.id).unwrap()).collect()
        };
        let (g, u, d) = (bank(kinds[0], mid, hidden), bank(kinds[1], mid, hidden), bank(kinds[2], hidden, mid));
        g.into_iter().zip(u).zip(d).map(|((g, u), d)| [g, u, d]).collect()
    }

    /// The layer's experts one after another, as the pool ran them.
    fn one_by_one(sites: &[[Arc<Site>; 3]], weights: &[f32], x: &[f32], gate: crate::nn::Activation) -> Vec<f32> {
        let host = crate::backend::cpu_device();
        let mut y = vec![0f32; x.len()];
        for (s, &w) in sites.iter().zip(weights) {
            let t = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v.clone(), [1, v.len()]), &host);
            let act = gate.gate(t(s[0].w.matmul(x, 1)), t(s[1].w.matmul(x, 1)));
            let act = act.into_data().try_into_vec::<f32>().unwrap();
            for (y, v) in y.iter_mut().zip(s[2].w.matmul(&act, 1)) {
                let scaled = w * v;
                *y += scaled;
            }
        }
        y
    }

    /// All of a layer's experts in two jobs give the bits they give one by
    /// one, whatever their number and block kinds; a site at another
    /// precision is left to the other path.
    #[test]
    fn experts_in_one_step_are_the_experts_one_by_one() {
        let (hidden, mid) = (512, 256);
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        for kinds in [[Kind::Q5K, Kind::Q5K, Kind::Q6K], [Kind::Q4K, Kind::Q80, Kind::Q80], [Kind::Q4K, Kind::Q50, Kind::Q40], [Kind::Q6K; 3]] {
            for n in [1usize, 3, 8] {
                let s = experts(kinds, n, hidden, mid);
                let w: Vec<f32> = (0..n).map(|i| 1.0 / (i + 2) as f32).collect();
                for act in [crate::nn::Activation::Silu, crate::nn::Activation::GeluTanh] {
                    let want = one_by_one(&s, &w, &x, act);
                    assert_eq!(experts_step(&s, &w, &x, act).expect("native on the host"), want, "{kinds:?}, {n} experts, {act:?}");
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                    let teamed = pool.install(|| crate::flex::team::scoped(|| experts_step(&s, &w, &x, act)));
                    assert_eq!(teamed.unwrap(), want, "on a team");
                }
                assert!(experts_step(&s, &w, &x, crate::nn::Activation::Gelu).is_none(), "the exact form has no kernel");
                s[0][1].set_mode(F32);
                assert!(experts_step(&s, &w, &x, crate::nn::Activation::Silu).is_none());
            }
        }
    }

    /// Experts of one prompt run a part to a thread, and unpacking a weight
    /// is itself split among the threads: whoever waits for the rest of it
    /// takes up another part, maybe one that needs the same weight. No lock
    /// may be held across that (all threads waited for each other, 2026-12-25).
    #[test]
    fn a_weight_unpacked_by_threads_that_need_it_does_not_hang() {
        use rayon::prelude::*;
        let (done, finished) = std::sync::mpsc::channel();
        // Not joined: it would never return.
        std::thread::spawn(move || {
            let (hidden, mid) = (512, 256);
            let sites = experts([Kind::Q5K, Kind::Q5K, Kind::Q6K], 4, hidden, mid);
            let host = crate::backend::cpu_device();
            let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
            let gate = |i: usize| {
                let x = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, hidden]), &host);
                sites[i % sites.len()][0].forward(x).into_data().try_into_vec::<f32>().unwrap()
            };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
            for mode in [F32, Q8].into_iter().cycle().take(200) {
                sites.iter().for_each(|s| s[0].set_mode(mode));
                let y: Vec<Vec<f32>> = pool.install(|| (0..32usize).into_par_iter().map(gate).collect());
                let want: Vec<Vec<f32>> = (0..sites.len()).map(gate).collect();
                assert!(y.iter().enumerate().all(|(i, y)| *y == want[i % sites.len()]));
                sites.iter().for_each(|s| s[0].set_mode(NATIVE));
                assert!(sites.iter().all(|s| s[0].alt.lock().unwrap().is_none()), "kept after it was let go");
            }
            let _ = done.send(());
        });
        finished.recv_timeout(std::time::Duration::from_secs(120)).expect("the threads wait for each other, or one failed");
    }

    /// Rough, in process: one step of `n` cold-ish experts (a different set
    /// each time) one to a thread against all in one step.
    #[test]
    #[ignore = "benchmark"]
    fn experts_step_hot() {
        use rayon::prelude::*;
        let (hidden, mid, all) = (2048, 512, 512);
        let sites = experts([Kind::Q5K, Kind::Q5K, Kind::Q6K], all, hidden, mid);
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        for n in [1usize, 2, 4, 8] {
            let mut best = [Vec::new(), Vec::new()];
            for r in 0..200usize {
                let set: Vec<_> = (0..n).map(|i| sites[(r * 131 + i * 61) % all].clone()).collect();
                let w = vec![0.125f32; n];
                let t = std::time::Instant::now();
                if r % 2 == 0 {
                    std::hint::black_box(experts_step(&set, &w, &x, crate::nn::Activation::Silu));
                } else {
                    std::hint::black_box(set.par_iter().map(|s| one_by_one(std::slice::from_ref(s), &w[..1], &x, crate::nn::Activation::Silu)).collect::<Vec<_>>());
                }
                best[r % 2].push(t.elapsed().as_secs_f64() * 1e3);
            }
            best.iter_mut().for_each(|b| b.sort_by(f64::total_cmp));
            println!("{n} experts: one step {:.3} ms, one to a thread {:.3} ms (medians)", best[0][50], best[1][50]);
        }
    }

    /// Random but valid blocks of `kind` (finite f16 scales).
    pub(crate) fn blocks(kind: Kind, out: usize, inp: usize) -> Vec<u8> {
        let mut s = 7u64;
        let n = out * inp / kind.block();
        let mut b = Vec::with_capacity(n * kind.block_bytes());
        let half = |v: f32| half::f16::from_f32(v).to_bits().to_le_bytes();
        for _ in 0..n {
            let mut blk: Vec<u8> = (0..kind.block_bytes()).map(|_| lcg(&mut s)).collect();
            match kind {
                Kind::Q4K | Kind::Q5K => {
                    blk[0..2].copy_from_slice(&half(0.01));
                    blk[2..4].copy_from_slice(&half(0.003));
                }
                Kind::Q6K => blk[208..210].copy_from_slice(&half(0.004)),
                Kind::Q80 | Kind::Q40 | Kind::Q50 => blk[0..2].copy_from_slice(&half(0.02)),
                Kind::Mxfp4 => blk[0] = 120,
            }
            b.extend(blk);
        }
        b
    }

    /// Against the file's own dequantization times f32 activations: the
    /// only difference is the activations' rounding, of a 254th of what
    /// llama.cpp's leaves.
    #[test]
    fn every_kind_matches_its_dequantized_weight() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp, m) = (40, 512, 3);
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).expect("blocks");
            let mut s = 3u64;
            let x: Vec<f32> = (0..m * inp)
                .map(|_| (f32::from(lcg(&mut s)) - 128.0) / 64.0)
                .collect();
            let y = w.matmul(&x, m);
            let wf = w.dequantize_in_out();
            for r in 0..m {
                for o in 0..out {
                    let want: f32 = (0..inp).map(|i| x[r * inp + i] * wf[i * out + o]).sum();
                    let norm: f32 = (0..inp)
                        .map(|i| (x[r * inp + i] * wf[i * out + o]).abs())
                        .sum();
                    let got = y[r * out + o];
                    assert!(
                        (got - want).abs() <= 1e-4 * norm + 1e-4,
                        "{kind:?} r{r} o{o}: {got} vs {want}"
                    );
                }
            }
            // One row alone equals the same row inside a batch (GEMV ≡ GEMM).
            let y1 = w.matmul(&x[inp..2 * inp], 1);
            assert_eq!(&y1[..], &y[out..2 * out], "{kind:?}");
        }
    }

    /// A row in 8 bits, `x` as every kernel of this machine multiplies it:
    /// the largest error of an output, as a share of the outputs' size.
    fn apart(w: &KQuantWeight, x: &[f32], refined: bool) -> Vec<(&'static str, f32)> {
        type Put<'a> = &'a mut dyn FnMut(usize, usize, f32);
        type Kernel = fn(&KQuantWeight, &Acts, Put<'_>);
        let mut kernels: Vec<(&'static str, Kernel)> = vec![("scalar", |w, a, p| rows_generic(w, a, 0, w.out, p))];
        #[cfg(target_arch = "x86_64")]
        {
            let has = |f: bool| f && std::arch::is_x86_feature_detected!("fma");
            if has(std::arch::is_x86_feature_detected!("avx2")) {
                // SAFETY: AVX2 + FMA detected.
                kernels.push(("avx2", |w, a, p| unsafe { super::rows_avx2(w, a, 0, w.out, p) }));
            }
            if has(std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512vl")) {
                // SAFETY: AVX-512 F/BW/VL + FMA detected.
                kernels.push(("avx512", |w, a, p| unsafe { super::rows_avx512(w, a, 0, w.out, p) }));
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64.
            kernels.push(("neon", |w, a, p| unsafe { super::rows_neon::<false>(w, a, 0, w.out, p) }));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: `dotprod` detected.
                kernels.push(("dotprod", |w, a, p| unsafe { super::rows_neon::<true>(w, a, 0, w.out, p) }));
            }
        }
        let want = w.matmul_dequant(x, 1);
        let size = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        let mut a = Acts::quantize(w.kind, x, 1, w.inp);
        assert_eq!(a.rows(), 1);
        if !refined {
            (a.m, a.parts) = (1, 1);
        }
        let worst = |y: &[f32]| y.iter().zip(&want).map(|(y, w)| (y - w).abs()).fold(0f32, f32::max) / size;
        let mut all: Vec<_> = kernels
            .iter()
            .map(|(name, k)| {
                let mut y = vec![0f32; w.out];
                k(w, &a, &mut |_, o, v| y[o] += v);
                (*name, worst(&y))
            })
            .collect();
        if refined {
            all.push(("dispatched", worst(&w.matmul(x, 1))));
            // The prompt's arms, two rows of it.
            let (device, two) = (crate::backend::cpu_device(), [x, x].concat());
            let p = param(w.clone(), &device, "test-outlier");
            let s = site(&p.id).expect("site");
            let rows = || Tensor::<2>::from_data(TensorData::new(two.clone(), [2, w.inp]), &device);
            for (name, y) in [("integer prompt", s.integer(rows())), ("panels", s.panels(rows()))] {
                all.push((name, worst(&y.into_data().try_to_vec::<f32>().expect("f32")[w.out..])));
            }
            unregister([p.id]);
        }
        all
    }

    /// One value in each block is hundreds of times the others, and every
    /// weight on it is next to nothing: what the row says is in the values
    /// one step of 8 bits rounds away. Every kernel this machine has must
    /// still say it.
    #[test]
    fn a_row_keeps_what_stands_beside_an_outlier() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp, bl) = (40, 768, kind.block());
            let mut raw = blocks(kind, out, inp);
            // The first weight of a block, where the outlier is, is zero.
            for b in raw.chunks_exact_mut(kind.block_bytes()) {
                match kind {
                    // Scale times code less the least value, which is none.
                    Kind::Q4K => {
                        b[2..4].fill(0);
                        b[16] &= 0xF0;
                    }
                    Kind::Q5K => {
                        b[2..4].fill(0);
                        b[16] &= 0xFE;
                        b[48] &= 0xF0;
                    }
                    // Code 32 stands for zero.
                    Kind::Q6K => {
                        b[0] &= 0xF0;
                        b[128] = b[128] & 0xFC | 2;
                    }
                    Kind::Q80 => b[2] = 0,
                    Kind::Q40 => b[2] = b[2] & 0xF0 | 8,
                    Kind::Q50 => {
                        b[2] |= 1;
                        b[6] &= 0xF0;
                    }
                    Kind::Mxfp4 => b[1] &= 0xF0,
                }
            }
            let w = KQuantWeight::new(kind, out, inp, raw).expect("blocks");
            let mut s = 5u64;
            let x: Vec<f32> = (0..inp).map(|i| if i % bl == 0 { 400.0 } else { (f32::from(lcg(&mut s)) - 128.0) / 100.0 }).collect();
            assert_eq!(Acts::quantize(kind, &x, 1, inp).parts, 3, "{kind:?}");
            for (kernel, by) in apart(&w, &x, false) {
                assert!(by > 0.3, "{kind:?}, {kernel}: 8 bits alone are off by {by} only, so this shows nothing");
            }
            for (kernel, by) in apart(&w, &x, true) {
                assert!(by < 1e-3, "{kind:?}, {kernel}: apart by {by}");
            }
        }
    }

    /// Every SIMD kernel equals the scalar reference at every row count:
    /// AVX2 bit for bit, as NEON the 256-value kinds; AVX-512, and NEON's
    /// four blocks of 32 at once, to float rounding.
    #[test]
    fn simd_kernel_is_bit_identical_to_scalar() {
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp) = (37, 768);
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).expect("blocks");
            for m in 1..=8 {
                let mut s = 11u64 + m as u64;
                let mut x: Vec<f32> = (0..m * inp)
                    .map(|_| (f32::from(lcg(&mut s)) - 128.0) / 64.0)
                    .collect();
                x[..inp.min(256)].iter_mut().for_each(|v| *v = 0.0); // an all-zero block
                let acts = Acts::quantize(kind, &x, m, inp);
                // The kernels' own rows: every row's two parts.
                let m = acts.m;
                let mut want = vec![0f32; m * out];
                rows_generic(&w, &acts, 0, out, &mut |r, o, v| want[r * out + o] = v);
                // Equal to rounding: the AVX-512 kernel sums in float lanes.
                let close = |got: &[f32], what: &str| {
                    let scale = want.iter().fold(1f32, |a, v| a.max(v.abs()));
                    for (g, e) in got.iter().zip(&want) {
                        assert!(
                            (g - e).abs() <= 1e-5 * scale,
                            "{kind:?} m={m} ({what}): {g} vs {e}"
                        );
                    }
                };
                let y = w.matmul(&x, acts.rows());
                let whole: Vec<f32> = want[..y.len()].iter().zip(&want[y.len()..]).map(|(a, b)| a + b).collect();
                let scale = whole.iter().fold(1f32, |a, v| a.max(v.abs()));
                assert_eq!(acts.parts, 2, "{kind:?}: no value stands out");
                // 16 bits have a step of their own, as long as that of twice 8.
                let by = if acts_row(kind, &x[..inp]).wide.is_some() { 1e-4 } else { 1e-5 };
                assert!(y.iter().zip(&whole).all(|(y, w)| (y - w).abs() <= by * scale), "{kind:?} m={m} (dispatched)");
                #[cfg(target_arch = "x86_64")]
                {
                    // Every x86 variant this CPU runs, whatever was picked.
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got = vec![0f32; m * out];
                        // SAFETY: AVX2 + FMA detected.
                        unsafe {
                            super::rows_avx2(&w, &acts, 0, out, &mut |r, o, v| got[r * out + o] = v)
                        };
                        assert_eq!(got, want, "{kind:?} m={m} (avx2)");
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        let mut got = vec![0f32; m * out];
                        // SAFETY: AVX-512 F/BW/VL + FMA detected.
                        unsafe {
                            super::rows_avx512(&w, &acts, 0, out, &mut |r, o, v| {
                                got[r * out + o] = v
                            })
                        };
                        close(&got, "avx512");
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    // The non-dotprod NEON fallback too, whatever was picked.
                    let mut got = vec![0f32; m * out];
                    // SAFETY: NEON is baseline on aarch64.
                    unsafe {
                        super::rows_neon::<false>(&w, &acts, 0, out, &mut |r, o, v| {
                            got[r * out + o] = v
                        })
                    };
                    if kind.is_flat() {
                        close(&got, "smull");
                    } else {
                        assert_eq!(got, want, "{kind:?} m={m} (smull)");
                    }
                }
            }
        }
    }

    /// Cache-resident single-thread kernel cost, AVX2 vs AVX-512 (A/B
    /// alternated): `cargo test --release -p mummu --lib kquant_hot -- --ignored --nocapture`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "benchmark"]
    fn kquant_hot() {
        if !std::arch::is_x86_feature_detected!("avx512bw") {
            return;
        }
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let (out, inp) = (1024, 1536);
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).expect("blocks");
            for m in [1usize, 4] {
                let mut s = 9u64;
                let x: Vec<f32> = (0..m * inp)
                    .map(|_| (f32::from(lcg(&mut s)) - 128.0) / 64.0)
                    .collect();
                let acts = Acts::quantize(kind, &x, m, inp);
                let sixteen = Acts::of(kind, &x, m, inp);
                let mut best = [f64::INFINITY; 3];
                let mut sink = 0f32;
                for _ in 0..30 {
                    for (i, best) in best.iter_mut().enumerate() {
                        let t = std::time::Instant::now();
                        for _ in 0..20 {
                            // SAFETY: AVX-512 BW (and so AVX2) detected.
                            unsafe {
                                if i == 2 {
                                    super::simd::span(&w, &sixteen, 0, out, &mut |_, _, v| sink += v);
                                } else if i == 0 {
                                    super::rows_avx2(&w, &acts, 0, out, &mut |_, _, v| sink += v);
                                } else {
                                    super::rows_avx512(&w, &acts, 0, out, &mut |_, _, v| sink += v);
                                }
                            }
                        }
                        *best = best.min(t.elapsed().as_secs_f64() / 20.0);
                    }
                }
                let gb = |t: f64| w.bytes() as f64 / t / 1e9;
                println!(
                    "{kind:?} m={m}: avx2 {:.1} us ({:.1} GB/s)  avx512 {:.1} us ({:.1} GB/s)  16 bits {:.1} us ({:.1} GB/s)  {sink}",
                    best[0] * 1e6,
                    gb(best[0]),
                    best[1] * 1e6,
                    gb(best[1]),
                    best[2] * 1e6,
                    gb(best[2])
                );
            }
        }
    }

    #[test]
    fn both_routes_agree() {
        let device = crate::backend::cpu_device();
        for kind in [Kind::Q4K, Kind::Q6K] {
            let (out, inp, m) = (48, 512, 5);
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).expect("blocks");
            let p = param(w, &device, "test-routes");
            let s = site(&p.id).expect("site");
            let mut r = 5u64;
            let xs: Vec<f32> = (0..m * inp)
                .map(|_| (f32::from(lcg(&mut r)) - 128.0) / 64.0)
                .collect();
            let x = Tensor::<2>::from_data(TensorData::new(xs, [m, inp]), &device);
            let xv = x.clone().into_data().try_to_vec::<f32>().expect("f32");
            let wf = s.w.dequantize_in_out();
            let want: Vec<f32> = (0..m * out)
                .map(|k| {
                    (0..inp)
                        .map(|i| xv[(k / out) * inp + i] * wf[i * out + k % out])
                        .sum()
                })
                .collect();
            let norm: Vec<f32> = (0..m * out)
                .map(|k| {
                    (0..inp)
                        .map(|i| (xv[(k / out) * inp + i] * wf[i * out + k % out]).abs())
                        .sum()
                })
                .collect();
            let int = s
                .integer(x.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("f32");
            let pan = s
                .panels(x.clone())
                .into_data()
                .try_to_vec::<f32>()
                .expect("f32");
            let deq = s
                .dequantized(x)
                .into_data()
                .try_to_vec::<f32>()
                .expect("f32");
            for k in 0..m * out {
                // The panel GEMM says an ordinary row in one part of 8 bits.
                assert!(
                    (pan[k] - int[k]).abs() <= 8e-3 * norm[k] + 1e-6,
                    "{kind:?} {k}: panels {} vs integer {}",
                    pan[k],
                    int[k]
                );
                // f32 activations: the file's weights exactly, f32 rounding only.
                assert!(
                    (deq[k] - want[k]).abs() <= 1e-5 * norm[k],
                    "{kind:?} {k}: {} vs {}",
                    deq[k],
                    want[k]
                );
                // Q8 activations (llama.cpp): bounded by their rounding.
                assert!(
                    (int[k] - want[k]).abs() <= 0.02 * norm[k],
                    "{kind:?} {k}: {} vs {}",
                    int[k],
                    want[k]
                );
            }
        }
    }

    #[test]
    fn a_site_switches_precision_and_back() {
        let device = crate::backend::cpu_device();
        let (out, inp) = (64, 256);
        let w =
            KQuantWeight::new(Kind::Q4K, out, inp, blocks(Kind::Q4K, out, inp)).expect("blocks");
        let p = param(w, &device, "test-group-switch");
        assert_eq!(p.val().dims(), [inp, out]);
        let x = Tensor::<2>::ones([2, inp], &device);
        let lin = crate::nn::linear_from(p.val(), None);
        let lin = burn::nn::Linear {
            weight: p.clone(),
            bias: lin.bias,
        };
        let native = crate::nn::linear2(&lin, x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32");
        let (_, set) = precision_knob("test-group-switch").expect("knob");
        set(1);
        let f = crate::nn::linear2(&lin, x.clone())
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32");
        set(0);
        let back = crate::nn::linear2(&lin, x)
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32");
        for (a, b) in native.iter().zip(&back) {
            assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "{a} vs {b}");
        }
        for (a, b) in native.iter().zip(&f) {
            assert!((a - b).abs() <= 0.05 * b.abs().max(1.0), "{a} vs {b}");
        }
    }

    /// The grouped range op on a native site: columns are the whole
    /// projection's columns; a row subset equals the projection of an input
    /// zeroed off those rows; the param's placeholder is never read.
    /// The activation-quantizing prefill arms (Q8_K integer dot, panel
    /// GEMM) say what the exact f32-activation arm says: perplexity, which
    /// auto prices them by, got better on a model whose answers one 8-bit
    /// rounding broke, so it cannot be left to that.
    #[test]
    fn integer_prefill_arms_stay_close_to_exact() {
        let device = crate::backend::cpu_device();
        let (out, inp, m) = (64, 1024, 37);
        let w = KQuantWeight::new(Kind::Q4K, out, inp, blocks(Kind::Q4K, out, inp)).expect("blocks");
        let p = param(w, &device, "test-int-arms");
        let s = site(&p.id).expect("site");
        let mut r = 5u64;
        let xs: Vec<f32> = (0..m * inp).map(|_| (f32::from(lcg(&mut r)) - 128.0) / 64.0).collect();
        let x = || Tensor::<2>::from_data(TensorData::new(xs.clone(), [m, inp]), &device);
        let v = |t: Tensor<2>| t.into_data().try_to_vec::<f32>().expect("f32");
        let exact = v(s.dequantized(x()));
        let norm = (exact.iter().map(|e| e * e).sum::<f32>() / exact.len() as f32).sqrt();
        assert!(norm > 0.0);
        // The integer arm has 16 bits or 8 twice: ~1/127/254 of each
        // 256-block's range. The panels 8 once, for rows as even as these.
        for (name, most, got) in [("integer", 1e-4, v(s.integer(x()))), ("panels", 5e-3, v(s.panels(x())))] {
            let rms = (got.iter().zip(&exact).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / exact.len() as f32).sqrt();
            assert!(rms / norm < most, "{name}: relative RMS error {}", rms / norm);
            assert!(got.iter().all(|g| g.is_finite()), "{name}: non-finite");
        }
    }

}

impl Site {
    /// Rows `ids` of the weight, dequantized exactly as the file defines
    /// them: `[ids.len(), in]` f32 (an embedding gather over the blocks).
    #[must_use]
    pub fn rows(&self, ids: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(ids.len() * self.w.inp);
        for &i in ids {
            let i = i as usize;
            assert!(i < self.w.out, "row {i} outside {} rows", self.w.out);
            let row = crate::gguf::dequantize(self.w.kind.ggml(), self.w.row(i)).expect("whole blocks");
            out.extend_from_slice(&row);
        }
        out
    }
}

/// An embedding lookup `ids [b, t]` → `[b, t, hidden]` that reads a native
/// table's blocks (only the gathered rows are ever dequantized), else the
/// embedding's own tensor.
#[must_use]
pub fn embed(e: &burn::nn::Embedding, ids: Tensor<2, burn::tensor::Int>) -> Tensor<3> {
    let Some(s) = site(&e.weight.id) else { return e.forward(ids) };
    let [b, t] = ids.dims();
    if let Some(g) = &s.gpu {
        // Device ids gather device blocks: no read-back, so a captured
        // step can hold it.
        return g.rows(ids.reshape([b * t])).cast(crate::backend::float_dtype(&s.device)).reshape([b, t, s.w.inp]);
    }
    let v: Vec<u32> = ids
        .into_data()
        .convert::<i64>()
        .iter::<i64>()
        .map(|i| u32::try_from(i).expect("token id is non-negative"))
        .collect();
    let rows = s.rows(&v);
    Tensor::from_data(TensorData::new(rows, [b, t, s.w.inp]), (&s.device, crate::backend::float_dtype(&s.device)))
}

/// An embedding table `[vocab, hidden]` as a float tensor: a native table
/// dequantized (transient), else the param's own tensor.
#[must_use]
pub fn embed_table(p: &Param<Tensor<2>>) -> Tensor<2> {
    site(&p.id).map_or_else(
        || p.val(),
        |s| match &s.gpu {
            Some(g) => g.dequantize_out_in().cast(crate::backend::float_dtype(&s.device)),
            None => s.float().swap_dims(0, 1),
        },
    )
}

/// The tied head `rows [n, hidden]` → `[n, vocab]` over a native table
/// (the site's kernels, as an untied k-quant head runs); `None` when the
/// table is a plain tensor.
#[must_use]
pub fn tied_head(p: &Param<Tensor<2>>, rows: &Tensor<2>) -> Option<Tensor<2>> {
    site(&p.id).map(|s| {
        let out = rows.device();
        let y = s.forward(if out == s.device { rows.clone() } else { rows.clone().to_device(&s.device) });
        if y.device() == out { y } else { y.to_device(&out) }
    })
}
