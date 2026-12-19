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
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use super::kquant::{KQuantWeight, Kind};

/// Does `device` hold native k-quant sites on the accelerator?
#[must_use]
pub fn supported(device: &Device) -> bool {
    cfg!(feature = "cuda") && format!("{device:?}").contains("Cuda")
}

/// The kernel's comptime code for a kind.
const fn code(kind: Kind) -> u32 {
    match kind {
        Kind::Q4K => 0,
        Kind::Q5K => 1,
        Kind::Q6K => 2,
        Kind::Q80 => 3,
    }
}

/// u32 words per device block.
const fn block_words(code: u32) -> usize {
    match code {
        0 => 38,
        1 => 46,
        2 => 53,
        _ => 9,
    }
}

/// Values per block.
const fn block_values(code: u32) -> usize {
    if code == 3 { 32 } else { 256 }
}

fn f16_bits_to_f32_bits(b: &[u8]) -> u32 {
    f32::from(half::f16::from_bits(u16::from_le_bytes([b[0], b[1]]))).to_bits()
}

fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Q4_K/Q5_K's 6-bit scale and min of sub-block `j`.
fn scale_min_k4(s: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// The device words of one file block.
fn push_block(code: u32, b: &[u8], out: &mut Vec<u32>) {
    match code {
        0 | 1 => {
            out.push(f16_bits_to_f32_bits(&b[0..2]));
            out.push(f16_bits_to_f32_bits(&b[2..4]));
            let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
            for j in 0..8 {
                (sc[j], mn[j]) = scale_min_k4(&b[4..16], j);
            }
            out.extend(sc.chunks(4).map(word));
            out.extend(mn.chunks(4).map(word));
            // Q5_K: qh[32] then qs[128]; Q4_K: qs[128].
            out.extend(b[16..].chunks(4).map(word));
        }
        2 => {
            out.push(f16_bits_to_f32_bits(&b[208..210]));
            out.extend(b[192..208].chunks(4).map(word)); // scales (i8 x16)
            out.extend(b[128..192].chunks(4).map(word)); // qh
            out.extend(b[0..128].chunks(4).map(word)); // ql
        }
        _ => {
            out.push(f16_bits_to_f32_bits(&b[0..2]));
            out.extend(b[2..34].chunks(4).map(word));
        }
    }
}

/// A k-quant linear held on the accelerator in its own blocks.
#[derive(Debug, Clone)]
pub struct GpuWeight {
    words: Tensor<2, Int>,
    code: u32,
    out: usize,
    inp: usize,
}

impl GpuWeight {
    /// Upload `w`'s blocks to `device`.
    #[must_use]
    pub fn upload(w: &KQuantWeight, device: &Device) -> Self {
        let code = code(w.kind);
        let nb = w.inp / block_values(code);
        let bw = block_words(code);
        let mut words = Vec::with_capacity(w.out * nb * bw);
        for b in w.raw().chunks(w.kind.block_bytes()) {
            push_block(code, b, &mut words);
        }
        debug_assert_eq!(words.len(), w.out * nb * bw);
        let words = Tensor::<2, Int>::from_data(TensorData::new(words, [w.out, nb * bw]), (device, DType::U32));
        Self { words, code, out: w.out, inp: w.inp }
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
            self.words.clone().into_dispatch(),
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
            self.words.clone().into_dispatch(),
            bias.into_dispatch(),
            self.code,
            self.out,
        ))
    }

    /// `silu(x · self) ⊙ (x · up)` in one kernel (one pass over `x`, both
    /// weights streamed once). `None` when the shapes differ.
    #[must_use]
    pub fn swiglu(&self, up: &Self, x: Tensor<2>) -> Option<Tensor<2>> {
        if (self.out, self.inp) != (up.out, up.inp) {
            return None;
        }
        let x = x.cast(burn::tensor::FloatDType::F32);
        Some(Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_swiglu(
            x.into_dispatch(),
            self.words.clone().into_dispatch(),
            up.words.clone().into_dispatch(),
            self.code | (up.code << 4),
            self.out,
        )))
    }

    /// The weight dequantized to f32 `[out, in]` (exact to the file).
    #[must_use]
    pub fn dequantize_out_in(&self) -> Tensor<2> {
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_dequant(
            self.words.clone().into_dispatch(),
            self.code,
            self.out,
            self.inp,
        ))
    }

    /// `x · w` through the dequantized weight (one f32 transient).
    #[must_use]
    pub fn dequantized(&self, x: Tensor<2>) -> Tensor<2> {
        let w = self.dequantize_out_in();
        let x = x.cast(burn::tensor::FloatDType::F32);
        x.matmul(w.transpose())
    }
}

/// `m.forward(x)` for an RMS norm, in one kernel on a CUDA f32 device
/// (same math: `x / sqrt(mean(x²) + eps) · gamma` in f32); burn's module
/// elsewhere.
#[must_use]
pub fn rms_norm<const D: usize>(m: &burn::nn::RmsNorm, x: Tensor<D>) -> Tensor<D> {
    let device = x.device();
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

/// One short-conv decode step on a CUDA f32 device, one kernel (see
/// [`KQuantGpuOps::fused_short_conv`]); `None` elsewhere so the caller
/// keeps the tensor path. `bcx [k, 3d]`, `win [k, d, K-1]`, `taps [d, K]`.
/// Returns `(C ⊙ conv [k, d], rolled window [k, d, K-1])`.
#[must_use]
pub fn short_conv_step(bcx: &Tensor<2>, win: &Tensor<3>, taps: &Tensor<2>) -> Option<(Tensor<2>, Tensor<3>)> {
    let device = bcx.device();
    if !supported(&device) || crate::nn::refarith::enabled() || [bcx.dtype(), win.dtype(), taps.dtype()].iter().any(|t| *t != DType::F32) {
        return None;
    }
    let [k, _] = bcx.dims();
    let [d, kk] = taps.dims();
    let out = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::fused_short_conv(
        bcx.clone().into_dispatch(),
        win.clone().into_dispatch(),
        taps.clone().into_dispatch(),
    ));
    let y = out.clone().narrow(1, 0, d);
    let w = out.narrow(1, d, d * (kk - 1)).reshape([k, d, kk - 1]);
    Some((y, w))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The native k-quant ops. `w` is the [`GpuWeight`] word tensor (u32),
/// `code` its kind ([`code`]).
pub trait KQuantGpuOps: Backend {
    /// `x [m, in]` f32 → `[m, out]` f32.
    fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self>;
    /// [`Self::kq_gemv`] `+ bias` (`[out]` f32) in the same kernel.
    fn kq_gemv_bias(x: FloatTensor<Self>, w: IntTensor<Self>, bias: FloatTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self>;
    /// `silu(x · gate) ⊙ (x · up)` in one kernel; `codes` = gate | up << 4.
    fn kq_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, codes: u32, n_out: usize) -> FloatTensor<Self>;
    /// Row-wise RMS norm `x / sqrt(mean(x²) + eps) · gamma` of `x [r, d]`
    /// in one kernel (burn's `RmsNorm` is five). Lives here for the shared
    /// stream plumbing; it reads no k-quant weight.
    fn fused_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> FloatTensor<Self>;
    /// One short-conv decode step for `k` rows: `bcx [k, 3d]` (the in
    /// projection: B | C | x), `win [k, d, K-1]` (the rolling window),
    /// `taps [d, K]`. Returns `[k, d·K]`: columns `0..d` are
    /// `C ⊙ conv([win, B ⊙ x])`, the rest the rolled window `[d, K-1]`.
    fn fused_short_conv(bcx: FloatTensor<Self>, win: FloatTensor<Self>, taps: FloatTensor<Self>) -> FloatTensor<Self>;
    /// `[out, in]` f32.
    fn kq_dequant(w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::{KQuantGpuOps, block_values, block_words};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device, tensor::CubeTensor};
    use cubecl::prelude::*;

    /// Byte `i` of `w` as u32.
    #[cube]
    fn byte(w: u32, i: u32) -> u32 {
        (w >> (i * 8)) & 0xFF
    }

    /// Lane `t`'s values of the block at word `blk`: `vals[i]` belongs at
    /// `pos[i]` within the block. 8 values for the 256-blocks (lane in
    /// 0..32), 4 for Q8_0 (lane in 0..8).
    #[cube]
    fn decode(w: &Tensor<u32>, blk: usize, t: usize, vals: &mut Array<f32>, pos: &mut Array<usize>, #[comptime] code: u32) {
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
            let q = w[blk + 1 + t];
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
        let nv = comptime!(if code == 3 { 4usize } else { 8usize });
        let vs = N::value();
        // Lanes per block, blocks per plane step.
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if code == 3 { 8usize } else { 32usize });
        let step = comptime!(bps * unroll as usize);
        let nb = x.shape(1) / bv;
        let mut acc = 0.0f32;
        let t = lane % lpb;
        // Rows may be pitched (the allocator pads them).
        let row_w = row * w.stride(0);
        let mut b = lane / lpb;
        while b < nb {
            // `unroll` blocks per step, decoded before any is accumulated:
            // more loads in flight per lane (memory-level parallelism).
            #[unroll]
            for u in 0..comptime!(unroll as usize) {
                let bb = b + u * bps;
                if bb < nb {
                    let mut vals = Array::<f32>::new(nv);
                    let mut pos = Array::<usize>::new(nv);
                    decode(w, row_w + bb * bw, t, &mut vals, &mut pos, code);
                    let xb = xrow + bb * bv;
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
                }
            }
            b += step;
        }
        acc
    }

    /// `out[m, row] = epi(Σ_k x[m, k] · w[row, k])`: one plane per row
    /// (`UNIT_POS_Y` within the workgroup), `CUBE_POS_Y` the row of `x`.
    /// `epi` 0: plain; 1: `+ aux[row]` (a bias); 2: SwiGLU,
    /// `silu(x·w) · (x·w2)` (gate and up in one pass over `x`).
    #[cube(launch)]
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
            if comptime!(epi == 2) {
                acc2 = row_dot::<N>(w2, x, row, xrow, code2, unroll);
            }
        }
        let total = plane_sum(acc);
        let mut total2 = 0.0f32;
        if comptime!(epi == 2) {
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
            out[out_row + row] = y;
        }
    }

    /// One workgroup (256 units, 8 planes) per row of `x`.
    #[cube(launch)]
    fn rms_norm_kernel(x: &Tensor<f32>, gamma: &Tensor<f32>, out: &mut Tensor<f32>, eps: f32) {
        let d = x.shape(1);
        let r = usize::cast_from(CUBE_POS_X);
        let u = usize::cast_from(UNIT_POS_X);
        let xr = r * x.stride(0);
        let or = r * out.stride(0);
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

    /// One unit per (row, channel): the gated FIR and the window roll.
    #[cube(launch)]
    fn short_conv_kernel(bcx: &Tensor<f32>, win: &Tensor<f32>, taps: &Tensor<f32>, out: &mut Tensor<f32>) {
        // Rows may be pitched: index every tensor through its strides.
        let d = taps.shape(0);
        let kk = taps.shape(1);
        let rows = out.shape(0);
        let id = usize::cast_from(ABSOLUTE_POS);
        if id < rows * d {
            let r = id / d;
            let c = id % d;
            let br = r * bcx.stride(0);
            let bx = bcx[br + c] * bcx[br + 2 * d + c];
            let wr = r * win.stride(0) + c * win.stride(1);
            let ws = win.stride(2);
            let tr = c * taps.stride(0);
            let orow = r * out.stride(0);
            let mut acc = 0.0f32;
            for j in 0..kk - 1 {
                let v = win[wr + j * ws];
                acc += v * taps[tr + j];
                if j > 0 {
                    out[orow + d + c * (kk - 1) + j - 1] = v;
                }
            }
            acc += bx * taps[tr + kk - 1];
            out[orow + d + c * (kk - 1) + kk - 2] = bx;
            out[orow + c] = bcx[br + d + c] * acc;
        }
    }

    /// `out [out, in]` f32: one unit per (row, block, lane).
    #[cube(launch)]
    fn kq_dequant_kernel(w: &Tensor<u32>, out: &mut Tensor<f32>, #[comptime] code: u32) {
        let k_len = out.shape(1);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code == 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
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

    type Cache = std::collections::HashMap<(String, usize, usize, u32, u32), u32>;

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

    /// Launch shape — rows (planes) per workgroup in the low byte, blocks
    /// per lane step above it: timed once per (device, shape, kinds,
    /// epilogue).
    fn rows_for<R: CubeRuntime>(client: &ComputeClient<R>, key: (String, usize, usize, u32, u32), launch: &dyn Fn(u32)) -> u32 {
        static CACHE: std::sync::OnceLock<std::sync::Mutex<Cache>> = std::sync::OnceLock::new();
        #[cfg(test)]
        if let Some(c) = *FORCE_CONFIG.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return c;
        }
        let cache = CACHE.get_or_init(Default::default);
        if let Some(&r) = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return r;
        }
        let mut best = (1u32, f64::INFINITY);
        for config in [1u32, 2, 4, 8].into_iter().flat_map(|r| [1u32, 2, 4].map(|u| r | (u << CFG_UNROLL_SHIFT))).flat_map(|c| [c, c | CFG_VEC4]) {
            let rows = config;
            launch(rows);
            let _ = cubecl::future::block_on(client.sync());
            let t0 = std::time::Instant::now();
            for _ in 0..16 {
                launch(rows);
            }
            let _ = cubecl::future::block_on(client.sync());
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 16.0;
            if ms < best.1 {
                best = (rows, ms);
            }
        }
        eprintln!(
            "[mummu] k-quant gemv [{} x {}] kinds {:#x}: {} rows/workgroup x {} blocks/step, x{} loads at {:.3} ms",
            key.2,
            key.1,
            key.3,
            cfg_rows(best.0),
            cfg_unroll(best.0),
            if cfg_vec4(best.0) { 4 } else { 1 },
            best.1
        );
        cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, best.0);
        best.0
    }

    /// One GEMV with epilogue `epi` (see [`kq_gemv_kernel`]); `w2`/`aux`
    /// stand in with `w`/`x` when the epilogue does not read them.
    #[allow(clippy::too_many_arguments)]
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
        let w2 = w2.unwrap_or(w);
        let aux = aux.unwrap_or(&x);
        let launch = |config: u32| {
            let (rows, unroll) = (cfg_rows(config), cfg_unroll(config));
            // Vector loads read x[base / 4] where base = row * stride + the
            // start of a decoded 4-run. Every k-quant layout decodes runs
            // of 4 consecutive values starting at a multiple of 4 inside a
            // 32/256-value block, so base is 4-aligned whenever the row
            // stride is; `x` is made contiguous above, so its row stride is
            // k_len. Fall back to scalar loads otherwise.
            debug_assert_eq!(x.meta.strides()[0], k_len, "x is contiguous");
            let vs = if cfg_vec4(config) && k_len % 4 == 0 && x.meta.strides()[0] % 4 == 0 { 4 } else { 1 };
            let cubes = u32::try_from(n_out.div_ceil(rows as usize)).expect("rows fit u32");
            kq_gemv_kernel::launch::<R>(
                &client,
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
        };
        let key = (format!("{:?}", x.device), n_out, k_len, codes.0 | (codes.1 << 4) | (epi << 8), u32::from(m > 1));
        let rows = rows_for(&client, key, &launch);
        launch(rows);
        out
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
            gemv(x, &gate, Some(&up), None, (codes & 0xF, codes >> 4), 2, n_out)
        }

        fn fused_rms_norm(x: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> FloatTensor<Self> {
            let x = into_contiguous(x);
            let gamma = into_contiguous(gamma);
            let [r, d] = x.meta.shape().dims::<2>();
            let client = x.client.clone();
            let out = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([r, d]));
            rms_norm_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from(r).expect("rows fit u32"), 1, 1),
                CubeDim::new_1d(256),
                x.into_tensor_arg(),
                gamma.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                eps,
            );
            out
        }

        fn fused_short_conv(bcx: FloatTensor<Self>, win: FloatTensor<Self>, taps: FloatTensor<Self>) -> FloatTensor<Self> {
            let bcx = into_contiguous(bcx);
            let win = into_contiguous(win);
            let taps = into_contiguous(taps);
            let [k, _] = bcx.meta.shape().dims::<2>();
            let [d, kk] = taps.meta.shape().dims::<2>();
            let client = bcx.client.clone();
            let out = empty_device::<R, f32>(client.clone(), bcx.device.clone(), Shape::new([k, d * kk]));
            short_conv_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from((k * d).div_ceil(256)).expect("units fit u32"), 1, 1),
                CubeDim::new_1d(256),
                bcx.into_tensor_arg(),
                win.into_tensor_arg(),
                taps.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
            out
        }

        fn kq_dequant(w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device.clone(), Shape::new([n_out, inp]));
            let lpb = if code == 3 { 8 } else { 32 };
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
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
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
    struct ShortConv<B> {
        desc: CustomOpIr,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for ShortConv<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([b_ir, w_ir, t_ir], [out_ir]) = self.desc.as_fixed();
            let b = handles.get_float_tensor::<B1>(b_ir);
            let w = handles.get_float_tensor::<B1>(w_ir);
            let t = handles.get_float_tensor::<B1>(t_ir);
            let y = B1::fused_short_conv(b, w, t);
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    impl<B: FusionBackend + KQuantGpuOps> KQuantGpuOps for Fusion<B> {
        fn fused_short_conv(bcx: FloatTensor<Self>, win: FloatTensor<Self>, taps: FloatTensor<Self>) -> FloatTensor<Self> {
            let client = bcx.client.clone();
            let k = bcx.shape[0];
            let (d, kk) = (taps.shape[0], taps.shape[1]);
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([k, d * kk]), DType::F32);
            let desc = CustomOpIr::new("mummu_short_conv", &[bcx.into_ir(), win.into_ir(), taps.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), ShortConv::<B> { desc, _b: core::marker::PhantomData })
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

        fn kq_dequant(w: IntTensor<Self>, code: u32, out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([out, inp]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_dequant", &[w.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Dequant::<B> { desc, code, out, inp, _b: core::marker::PhantomData })
                .output()
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    /// Random file blocks of `kind` with sane f16 headers.
    fn random_weight(kind: Kind, out: usize, inp: usize, seed: u64) -> KQuantWeight {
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
                Kind::Q80 => b[0..2].copy_from_slice(&h(0.004)),
            }
            bytes.extend(b);
        }
        KQuantWeight::new(kind, out, inp, bytes).expect("whole blocks")
    }

    /// Dequantize is exact to the host's decode; the GEMV matches the
    /// host's dequantize-then-matmul to summation order.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kquant_matches_host_decode() {
        let device = crate::backend::cuda_device();
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80] {
            let (out, inp) = (40, 512);
            let w = random_weight(kind, out, inp, 7 + code(kind) as u64);
            let host = w.dequantize_out_in();
            let g = GpuWeight::upload(&w, &device);
            let back: Vec<u32> = g.words.clone().into_data().convert::<u32>().try_into_vec().unwrap();
            let mut want_words = Vec::new();
            for b in w.raw().chunks(kind.block_bytes()) {
                push_block(code(kind), b, &mut want_words);
            }
            // The device rows may be pitched: compare row by row.
            let rw = want_words.len() / out;
            let pitch = back.len() / out;
            for r in 0..out {
                assert_eq!(want_words[r * rw..(r + 1) * rw], back[r * pitch..r * pitch + rw], "{kind:?} words row {r}");
            }
            let dev: Vec<f32> = g.dequantize_out_in().into_data().convert::<f32>().try_into_vec().unwrap();
            assert_eq!(host, dev, "{kind:?} dequantize is exact to the host decode");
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
            let ys: Vec<f32> = g.swiglu(&GpuWeight::upload(&up, &device), x).unwrap().into_data().convert::<f32>().try_into_vec().unwrap();
            for o in 0..out {
                let want = dot(&host, o) + bias[o];
                assert!((want - yb[o]).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} bias [{o}] {want} vs {}", yb[o]);
                let gv = dot(&host, o);
                let want = gv / (1.0 + (-gv).exp()) * dot(&uh, o);
                assert!((want - ys[o]).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} swiglu [{o}] {want} vs {}", ys[o]);
            }
        }
    }

    /// The one-kernel short-conv step matches the tensor path: output and
    /// rolled window, over two rows and a 3-tap filter
    /// (row 1 catches stride/pitch indexing mistakes).
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_short_conv_matches_tensor_path() {
        let device = crate::backend::cuda_device();
        let (k, d, kk) = (2usize, 300usize, 3usize);
        let f = |n: usize, m: usize| -> Vec<f32> { (0..n).map(|i| ((i * m % 97) as f32 - 48.0) / 31.0).collect() };
        let bcx = Tensor::<2>::from_data(TensorData::new(f(k * 3 * d, 31), [k, 3 * d]), &device);
        let win = Tensor::<3>::from_data(TensorData::new(f(k * d * (kk - 1), 17), [k, d, kk - 1]), &device);
        let taps = Tensor::<2>::from_data(TensorData::new(f(d * kk, 13), [d, kk]), &device);
        let (y, rolled) = short_conv_step(&bcx, &win, &taps).expect("cuda f32");
        let bb = bcx.clone().narrow(1, 0, d);
        let cc = bcx.clone().narrow(1, d, d);
        let xx = bcx.narrow(1, 2 * d, d);
        let bx = bb.mul(xx).reshape([k, d, 1]);
        let full = Tensor::cat(vec![win, bx], 2);
        let want_y = cc.mul(full.clone().mul(taps.reshape([1, d, kk])).sum_dim(2).reshape([k, d]));
        let want_w = full.narrow(2, 1, kk - 1);
        let v = |t: Vec<f32>, u: Vec<f32>| for (a, b) in t.iter().zip(&u) { assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}") };
        v(want_y.into_data().convert::<f32>().try_into_vec().unwrap(), y.into_data().convert::<f32>().try_into_vec().unwrap());
        v(want_w.into_data().convert::<f32>().try_into_vec().unwrap(), rolled.into_data().convert::<f32>().try_into_vec().unwrap());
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
