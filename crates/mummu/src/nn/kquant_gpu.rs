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

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The native k-quant ops. `w` is the [`GpuWeight`] word tensor (u32),
/// `code` its kind ([`code`]).
pub trait KQuantGpuOps: Backend {
    /// `x [m, in]` f32 → `[m, out]` f32.
    fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self>;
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

    /// `out[m, row] = Σ_k x[m, k] · w[row, k]`: one plane per row
    /// (`UNIT_POS_Y` within the workgroup), `CUBE_POS_Y` the row of `x`.
    #[cube(launch)]
    fn kq_gemv_kernel(w: &Tensor<u32>, x: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] code: u32, #[comptime] rows: u32) {
        let n_out = out.shape(1);
        let k_len = x.shape(1);
        let lane = usize::cast_from(UNIT_POS_X);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        let m = usize::cast_from(CUBE_POS_Y);
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code == 3 { 4usize } else { 8usize });
        // Lanes per block, blocks per plane step.
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if code == 3 { 8usize } else { 32usize });
        let nb = k_len / bv;
        let mut acc = 0.0f32;
        if row < n_out {
            let mut vals = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            let t = lane % lpb;
            // Rows may be pitched (the allocator pads them).
            let row_w = row * w.stride(0);
            let xrow = m * x.stride(0);
            let mut b = lane / lpb;
            while b < nb {
                decode(w, row_w + b * bw, t, &mut vals, &mut pos, code);
                let xb = xrow + b * bv;
                #[unroll]
                for i in 0..nv {
                    acc += vals[i] * x[xb + pos[i]];
                }
                b += bps;
            }
        }
        let total = plane_sum(acc);
        let out_row = m * out.stride(0);
        if row < n_out && lane == 0 {
            out[out_row + row] = total;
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

    type Cache = std::collections::HashMap<(String, usize, usize, u32), u32>;

    /// Rows (planes) per workgroup: timed once per (device, shape, kind).
    fn rows_for<R: CubeRuntime>(client: &ComputeClient<R>, key: (String, usize, usize, u32), launch: &dyn Fn(u32)) -> u32 {
        static CACHE: std::sync::OnceLock<std::sync::Mutex<Cache>> = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        if let Some(&r) = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return r;
        }
        let mut best = (1u32, f64::INFINITY);
        for rows in [1u32, 2, 4, 8] {
            launch(rows);
            let _ = cubecl::future::block_on(client.sync());
            let t0 = std::time::Instant::now();
            for _ in 0..8 {
                launch(rows);
            }
            let _ = cubecl::future::block_on(client.sync());
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 8.0;
            if ms < best.1 {
                best = (rows, ms);
            }
        }
        eprintln!("[mummu] k-quant gemv [{} x {}] kind {}: {} rows/workgroup at {:.3} ms", key.2, key.1, key.3, best.0, best.1);
        cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, best.0);
        best.0
    }

    fn launch_gemv<R: CubeRuntime>(x: &CubeTensor<R>, w: &CubeTensor<R>, out: &CubeTensor<R>, code: u32, n_out: usize, m: usize, rows: u32) {
        let client = &x.client;
        let cubes = u32::try_from(n_out.div_ceil(rows as usize)).expect("rows fit u32");
        let grid = CubeCount::Static(cubes, u32::try_from(m).expect("m fits u32"), 1);
        let dim = CubeDim::new_2d(32, rows);
        let (w, x, o) = (w.clone().into_tensor_arg(), x.clone().into_tensor_arg(), out.clone().into_tensor_arg());
        match code {
            0 => kq_gemv_kernel::launch::<R>(client, grid, dim, w, x, o, 0, rows),
            1 => kq_gemv_kernel::launch::<R>(client, grid, dim, w, x, o, 1, rows),
            2 => kq_gemv_kernel::launch::<R>(client, grid, dim, w, x, o, 2, rows),
            _ => kq_gemv_kernel::launch::<R>(client, grid, dim, w, x, o, 3, rows),
        }
    }

    impl<R: CubeRuntime> KQuantGpuOps for CubeBackend<R> {
        fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize) -> FloatTensor<Self> {
            let x = into_contiguous(x);
            let [m, k_len] = x.meta.shape().dims::<2>();
            let client = x.client.clone();
            let out = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([m, n_out]));
            let key = (format!("{:?}", x.device), n_out, k_len, code);
            let rows = rows_for(&client, key, &|rows| launch_gemv(&x, &w, &out, code, n_out, m, rows));
            launch_gemv(&x, &w, &out, code, n_out, m, rows);
            out
        }

        fn kq_dequant(w: IntTensor<Self>, code: u32, n_out: usize, inp: usize) -> FloatTensor<Self> {
            let client = w.client.clone();
            let out = empty_device::<R, f32>(client.clone(), w.device.clone(), Shape::new([n_out, inp]));
            let lpb = if code == 3 { 8 } else { 32 };
            let units = n_out * inp / block_values(code) * lpb;
            let grid = CubeCount::Static(u32::try_from(units.div_ceil(256)).expect("units fit u32"), 1, 1);
            let dim = CubeDim::new_1d(256);
            let (wa, oa) = (w.into_tensor_arg(), out.clone().into_tensor_arg());
            match code {
                0 => kq_dequant_kernel::launch::<R>(&client, grid, dim, wa, oa, 0),
                1 => kq_dequant_kernel::launch::<R>(&client, grid, dim, wa, oa, 1),
                2 => kq_dequant_kernel::launch::<R>(&client, grid, dim, wa, oa, 2),
                _ => kq_dequant_kernel::launch::<R>(&client, grid, dim, wa, oa, 3),
            }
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

    #[derive(Clone, Debug)]
    struct Gemv<B> {
        desc: CustomOpIr,
        code: u32,
        out: usize,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + KQuantGpuOps> Operation<B1::FusionRuntime> for Gemv<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x_ir, w_ir], [out_ir]) = self.desc.as_fixed();
            let xt = handles.get_float_tensor::<B1>(x_ir);
            let wt = handles.get_int_tensor::<B1>(w_ir);
            let y = B1::kq_gemv(xt, wt, self.code, self.out);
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

    impl<B: FusionBackend + KQuantGpuOps> KQuantGpuOps for Fusion<B> {
        fn kq_gemv(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, out: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let shape_out = Shape::new([x.shape[0], out]);
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), shape_out, DType::F32);
            let desc = CustomOpIr::new("mummu_kq_gemv", &[x.into_ir(), w.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Gemv::<B> { desc, code, out, _b: core::marker::PhantomData })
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
                let y: Vec<f32> = g.gemv(x).into_data().convert::<f32>().try_into_vec().unwrap();
                for r in 0..m {
                    for o in 0..out {
                        let want: f32 = (0..inp).map(|k| xs[r * inp + k] * host[o * inp + k]).sum();
                        let got = y[r * out + o];
                        assert!((want - got).abs() <= 1e-3 * want.abs().max(1.0), "{kind:?} m{m} [{r},{o}] {want} vs {got}");
                    }
                }
            }
        }
    }
}
