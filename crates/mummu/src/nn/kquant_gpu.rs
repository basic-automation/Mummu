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
        let x = x.cast(burn::tensor::FloatDType::F32);
        Tensor::from_dispatch(<burn::backend::Dispatch as KQuantGpuOps>::kq_matmul_half(
            x.into_dispatch(),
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
    /// `x [m, inp] · wᵀ` → `[m, n_out]` f32 on the tensor cores: the
    /// weight decoded to an f16 transient, `x` rounded to f16, products
    /// accumulated and written in f32.
    fn kq_matmul_half(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self>;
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

    /// Three GEMVs over one `x` at once: rows `0..na` are `a`'s, the next
    /// `b`'s, the rest `c`'s, one plane each as in [`kq_gemv_kernel`].
    #[cube(launch)]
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

    /// `out[i] = weight row ids[i]`, f32: one unit per (i, block, lane).
    #[cube(launch)]
    fn kq_rows_kernel(w: &Tensor<u32>, ids: &Tensor<i32>, out: &mut Tensor<f32>, #[comptime] code: u32) {
        let k_len = out.shape(1);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code == 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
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

    /// [`kq_dequant_kernel`] writing f16 (the half-precision prefill arm's
    /// weight transient).
    #[cube(launch)]
    fn kq_dequant_half_kernel(w: &Tensor<u32>, out: &mut Tensor<half::f16>, #[comptime] code: u32) {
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
                out[base + pos[i]] = half::f16::cast_from(vals[i]);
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
            let launch = |config: u32| {
                let (rows, unroll) = (cfg_rows(config), cfg_unroll(config));
                // Loads are 4-aligned as in [`gemv`]; row 0 starts at 0.
                let vs = if cfg_vec4(config) && k_len % 4 == 0 { 4 } else { 1 };
                kq_gemv3_kernel::launch::<R>(
                    &client,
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
            };
            let key = (format!("{:?}", x.device), total, k_len, codes | (has << 12) | (3 << 16), 0);
            let config = rows_for(&client, key, &launch);
            launch(config);
            (oa, ob, oc)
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

        fn kq_rows(w: IntTensor<Self>, ids: IntTensor<Self>, code: u32, inp: usize) -> FloatTensor<Self> {
            let ids = into_contiguous(ids);
            let [n] = ids.meta.shape().dims::<1>();
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device.clone(), Shape::new([n, inp]));
            let lpb = if code == 3 { 8 } else { 32 };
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

        fn kq_matmul_half(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let w16 = empty_device::<R, half::f16>(client.clone(), w.device.clone(), Shape::new([n_out, inp]));
            let lpb = if code == 3 { 8 } else { 32 };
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

    /// The f16 tensor-core arm: the host's dequantize-then-matmul to f16
    /// rounding of weights and activations (relative error a few 1e-3 of
    /// the row's magnitude), every kind, ragged row counts.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kquant_half_matches_host_to_f16() {
        let device = crate::backend::cuda_device();
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80] {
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
