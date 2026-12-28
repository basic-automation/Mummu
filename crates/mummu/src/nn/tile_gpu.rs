//! Prefill products over native k-quant blocks, unpacked inside the
//! multiply's own tiles.
//!
//! The half-precision arm of [`super::kquant_gpu`] decodes a weight to an f16
//! transient, then multiplies: the weight crosses the memory bus three times
//! at four times its size. Here every plane (warp) owns 16-row tiles of the
//! weight and unpacks the file's blocks straight into the tensor core's
//! operand registers, so a weight is read once, in its small form:
//!
//! - **Weights in registers.** A 16x8x16 `mma` operand gives lane `t` of a
//!   quad four values of two rows. A product does not depend on the order of
//!   its terms, so the 16 terms of a tile are ordered to make those four
//!   values one 32-bit word of the file's block ([`fetch`]); the word's two
//!   nibble planes feed two tiles ([`unpack`]).
//! - **Activations staged.** The workgroup's rows of `x` (f16), 128 terms at a
//!   time, in shared memory; one 64-bit load per lane is one operand.
//! - **`SwiGLU` in one launch.** Gate and up are tiles of the same plane, and
//!   only `silu(x·gate) ⊙ (x·up)` is written, as the f16 the down projection
//!   reads: no f32 intermediate of `[tokens, ffn]` exists.
//!
//! Sums accumulate in f32: the arithmetic of
//! [`super::kquant_gpu::GpuWeight::half`] (weights and activations rounded to
//! f16), under the same judged switch. [`Cores::F16Sums`] keeps those of 128
//! terms in f16 (a tensor core of this card forms them twice as fast) and adds
//! them up in f32. The workgroup's shape is raced per
//! shape ([`super::launch`]).

use burn::backend::Backend;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{Device, FloatDType, Tensor};

use super::kquant_gpu::GpuWeight;

/// What the tiled products round, and so which cores form them: the levels
/// above 0 of [`crate::flex::switches::lossy_prefill`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cores {
    /// Weights and activations to f16, sums in f32.
    F16,
    /// The sums of 128 terms to f16 as well.
    F16Sums,
    /// Activations to i8 under a scale per 256 terms, weights as their codes
    /// ([`super::tile_int_gpu`]).
    Int,
}

impl Cores {
    pub const ALL: [Self; 3] = [Self::F16, Self::F16Sums, Self::Int];

    /// The cores of `level`; `None` at 0, where nothing may round.
    #[must_use]
    pub fn of(level: u32) -> Option<Self> {
        Self::ALL.get((level as usize).checked_sub(1)?).copied()
    }
}

/// Can `device` run the tiled products? The register-level `mma` cubecl
/// emits is that of compute capability 8.0 (Ampere) and later.
#[must_use]
pub fn supported(device: &Device) -> bool {
    super::kquant_gpu::supported(device) && tiles_on_card()
}

#[cfg(feature = "cuda")]
fn tiles_on_card() -> bool {
    static MAJOR: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *MAJOR.get_or_init(|| {
        use cudarc::driver::{result, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR};
        // SAFETY: the handle is the driver's own, of the card
        // [`crate::backend::cuda_device`] names.
        result::init().and_then(|()| result::device::get(0)).and_then(|d| unsafe { result::device::get_attribute(d, MAJOR) }).unwrap_or(0)
    }) >= 8
}

#[cfg(not(feature = "cuda"))]
const fn tiles_on_card() -> bool {
    false
}

/// `x [m, in] · w` → `[m, out]` f32, rounded as `cores` do.
#[must_use]
pub fn matmul(x: Tensor<2>, w: &GpuWeight, cores: Cores) -> Tensor<2> {
    let (words, code, out, _) = w.parts();
    let x = x.cast(FloatDType::F32);
    Tensor::from_dispatch(<burn::backend::Dispatch as TileGpuOps>::kq_tiles(x.into_dispatch(), words.into_dispatch(), code, out, cores))
}

/// `(act(x · gate) ⊙ (x · up)) · down` → `[m, down.out]` f32: two launches.
/// `None` when the shapes do not chain, or no kernel has the activation.
#[must_use]
pub fn swiglu(x: Tensor<2>, gate: &GpuWeight, up: &GpuWeight, down: &GpuWeight, act: crate::nn::Activation, cores: Cores) -> Option<Tensor<2>> {
    let act = match act {
        crate::nn::Activation::Silu => 0,
        crate::nn::Activation::GeluTanh => GELU,
        _ => return None,
    };
    let ((g, cg, wide, inp), (u, cu, uo, ui), (d, cd, out, di)) = (gate.parts(), up.parts(), down.parts());
    if (wide, inp) != (uo, ui) || di != wide || x.dims()[1] != inp {
        return None;
    }
    let x = x.cast(FloatDType::F32);
    Some(Tensor::from_dispatch(<burn::backend::Dispatch as TileGpuOps>::kq_tiles_swiglu(
        x.into_dispatch(),
        g.into_dispatch(),
        u.into_dispatch(),
        d.into_dispatch(),
        [cg, cu | act, cd],
        [wide, out],
        cores,
    )))
}

/// Set in the code of a gated part's second weight: its gate is GELU's tanh
/// form instead of silu.
pub(super) const GELU: u32 = 1 << 8;

#[backend_extension(Cuda: cfg(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
/// The tiled k-quant products.
pub trait TileGpuOps: Backend {
    /// See [`matmul`].
    fn kq_tiles(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, cores: Cores) -> FloatTensor<Self>;
    /// See [`swiglu`]; `outs` = the FFN's width, the output's, `codes[1]`
    /// with [`GELU`] in it.
    fn kq_tiles_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
pub(super) mod cube_impl {
    use super::{Cores, GELU, TileGpuOps};
    use crate::nn::GELU_TANH;
    use crate::nn::kquant_gpu::{block_values, block_words, cube_impl::flat};
    use crate::nn::launch::{self as pick, Like};
    use crate::nn::tile_int_gpu as int_tiles;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device_dtype, tensor::CubeTensor};
    use cubecl::cmma::MmaDefinition;
    use cubecl::prelude::*;
    use half::f16;

    /// Terms per step: what is staged of `x` at once, and what one [`fetch`]
    /// reads of a weight row.
    const STEP: usize = 128;
    /// Tile pairs (32 terms) per step.
    const PAIRS: usize = STEP / 32;
    /// 4-value words of a staged row, and of its stride: the padding puts the
    /// eight rows a load touches in different banks.
    const ROW: usize = STEP / 4;
    const ROW_PITCH: usize = ROW + 4;

    /// Words [`fetch`] keeps of one weight row's step.
    const fn raw_words(code: u32) -> usize {
        match code {
            0 => 8,
            1 => 10,
            2 => 9,
            _ => 12,
        }
    }

    #[cube]
    fn byte(w: u32, i: u32) -> u32 {
        (w >> (i * 8)) & 0xFF
    }

    /// The words lane `t` (of a quad) needs of weight row `row`, terms
    /// `[step · 128, (step + 1) · 128)`: every load of the step before its
    /// first use, so all of them are in flight at once.
    #[cube]
    fn fetch(w: &Tensor<u32>, raw: &mut Array<u32>, row: usize, step: usize, t: usize, terms: usize, #[comptime] at: usize, #[comptime] code: u32) {
        let base = row * w.stride(0);
        if comptime!(code >= 3) {
            // Four 32-value blocks; past the row's end the last one again
            // (`x` is staged as zeros there).
            let last = terms / 32 - 1;
            #[unroll]
            for q in 0..4usize {
                let b = step * 4 + q;
                let blk = base + select(b < last, b, last) * comptime!(block_words(code));
                raw[at + 3 * q] = w[blk];
                raw[at + 3 * q + 1] = flat(w, blk, t, code);
                raw[at + 3 * q + 2] = flat(w, blk, t + 4, code);
            }
        } else {
            let bw = comptime!(block_words(code));
            let blk = base + (step / 2) * bw;
            let s = step % 2;
            raw[at] = w[blk];
            if comptime!(code == 2) {
                raw[at + 1] = w[blk + 1 + 2 * s];
                raw[at + 2] = w[blk + 2 + 2 * s];
                #[unroll]
                for q in 0..4usize {
                    raw[at + 3 + q] = w[blk + 21 + 16 * s + 4 * q + t];
                }
                raw[at + 7] = w[blk + 5 + 8 * s + t];
                raw[at + 8] = w[blk + 9 + 8 * s + t];
            } else {
                raw[at + 1] = w[blk + 1];
                raw[at + 2] = w[blk + 2 + s];
                raw[at + 3] = w[blk + 4 + s];
                let qs = blk + comptime!(if code == 0 { 6usize } else { 14usize });
                #[unroll]
                for q in 0..4usize {
                    raw[at + 4 + q] = w[qs + 16 * s + 4 * q + t];
                }
                if comptime!(code == 1) {
                    raw[at + 8] = w[blk + 6 + t];
                    raw[at + 9] = w[blk + 10 + t];
                }
            }
        }
    }

    /// Tile of the step (16 terms each) that pair `p`'s low half is; the high
    /// half's is `+ gap(code)`.
    const fn low_tile(code: u32, p: usize) -> usize {
        match code {
            0 | 1 => 4 * (p / 2) + p % 2,
            2 => p,
            _ => 2 * p,
        }
    }
    const fn gap(code: u32) -> usize {
        match code {
            0 | 1 => 2,
            2 => 4,
            _ => 1,
        }
    }

    /// Pair `p`'s eight values of this lane from [`fetch`]ed words: `v[0..4]`
    /// terms `4t..4t + 4` of the low tile, `v[4..8]` of the high one.
    #[cube]
    fn unpack(raw: &Array<u32>, v: &mut Array<f32>, step: usize, #[comptime] at: usize, #[comptime] p: usize, #[comptime] code: u32) {
        if comptime!(code == 0 || code == 1) {
            let (d, dmin) = (f32::reinterpret(raw[at]), f32::reinterpret(raw[at + 1]));
            let j = comptime!((p / 2 * 2) as u32);
            let (d_lo, d_hi) = (d * f32::cast_from(byte(raw[at + 2], j)), d * f32::cast_from(byte(raw[at + 2], j + 1)));
            let (m_lo, m_hi) = (dmin * f32::cast_from(byte(raw[at + 3], j)), dmin * f32::cast_from(byte(raw[at + 3], j + 1)));
            let qs = raw[at + 4 + p];
            let mut lo = qs & 0x0F0F_0F0F;
            let mut hi = (qs >> 4) & 0x0F0F_0F0F;
            if comptime!(code == 1) {
                let qh = raw[comptime!(at + 8 + p % 2)] >> (u32::cast_from(step % 2) * 4 + j);
                lo |= (qh & 0x0101_0101) << 4;
                hi |= ((qh >> 1) & 0x0101_0101) << 4;
            }
            #[unroll]
            for i in 0..4usize {
                v[i] = d_lo * f32::cast_from(byte(lo, i as u32)) - m_lo;
                v[i + 4] = d_hi * f32::cast_from(byte(hi, i as u32)) - m_hi;
            }
        } else if comptime!(code == 2) {
            let d = f32::reinterpret(raw[at]);
            let pb = comptime!(p as u32);
            let sa = i32::cast_from(byte(raw[at + 1], pb) << 24) >> 24;
            let sb = i32::cast_from(byte(raw[at + 2], pb) << 24) >> 24;
            let (da, db) = (d * f32::cast_from(sa), d * f32::cast_from(sb));
            let ql = raw[at + 3 + p];
            let qh = raw[comptime!(at + 7 + p % 2)] >> comptime!((p / 2 * 2) as u32);
            let lo = (ql & 0x0F0F_0F0F) | ((qh & 0x0303_0303) << 4);
            let hi = ((ql >> 4) & 0x0F0F_0F0F) | (((qh >> 4) & 0x0303_0303) << 4);
            #[unroll]
            for i in 0..4usize {
                v[i] = da * (f32::cast_from(byte(lo, i as u32)) - 32.0);
                v[i + 4] = db * (f32::cast_from(byte(hi, i as u32)) - 32.0);
            }
        } else {
            let d = f32::reinterpret(raw[at + 3 * p]);
            #[unroll]
            for i in 0..4usize {
                let sh = comptime!(24 - 8 * i as u32);
                v[i] = d * f32::cast_from(i32::cast_from(raw[at + 3 * p + 1] << sh) >> 24);
                v[i + 4] = d * f32::cast_from(i32::cast_from(raw[at + 3 * p + 2] << sh) >> 24);
            }
        }
    }

    #[cube]
    fn two(a: f32, b: f32) -> Vector<f16, Const<2>> {
        let mut v = Vector::<f16, Const<2>>::empty();
        v.insert(0usize, f16::cast_from(a));
        v.insert(1usize, f16::cast_from(b));
        v
    }

    /// `out[j, i] = Σ_k x[j, k] · w[i, k]`, or with `glu`
    /// `silu(x·w) · (x·w2)`; `gelu`: GELU's tanh form for silu.
    ///
    /// The workgroup is `pw x px` planes: `pw` own rows of the weight, `16 ·
    /// tw` each, `px` own rows of `x`, `8 · tx` each. With `glu` the same rows
    /// of `w2` are `tw` more tiles of the plane. `grouped`: the weights are
    /// stacks, and a workgroup's output rows and its weight's place in them
    /// come from `jobs` ([`Group::jobs`]). `through`: the row of `x` an output
    /// row is of stands in `table`. `sums`: the terms of a step are summed in
    /// f16.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn tiles_kernel<O: Float>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        x: &Tensor<Vector<f16, Const<4>>>,
        jobs: &Tensor<u32>,
        table: &Tensor<u32>,
        out: &mut Tensor<O>,
        rows: u32,
        terms: u32,
        #[comptime] code: u32,
        #[comptime] code2: u32,
        #[comptime] glu: bool,
        #[comptime] gelu: bool,
        #[comptime] grouped: bool,
        #[comptime] through: bool,
        #[comptime] sums: bool,
        #[comptime] pw: usize,
        #[comptime] px: usize,
        #[comptime] tw: usize,
        #[comptime] tx: usize,
    ) {
        let def = MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, 16usize);
        let def_sums = MmaDefinition::<f16, f16, f16>::new(16usize, 8usize, 16usize);
        let mut rows = usize::cast_from(rows);
        let terms = usize::cast_from(terms);
        let n_out = out.shape(1);
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let unit = plane * 32 + lane;
        // The lane's place in its quad, and the quad: a weight row (of eight)
        // for the A operand, a row of `x` for the B operand.
        let t = lane % 4;
        let quad = lane / 4;
        let w0 = (usize::cast_from(CUBE_POS_X) * pw + plane % pw) * comptime!(16 * tw);
        let mut x0 = usize::cast_from(CUBE_POS_Y) * comptime!(px * 8 * tx);
        // Where the weight starts in a stack of them.
        let mut stack = 0usize;
        if comptime!(grouped) {
            let job = usize::cast_from(CUBE_POS_Y) * 3;
            x0 = usize::cast_from(jobs[job]);
            rows = usize::cast_from(jobs[job + 1]);
            stack = usize::cast_from(jobs[job + 2]);
        }
        let xp = (plane / pw) * comptime!(8 * tx);
        let x_pitch = x.stride(0) / 4;
        let n_units = comptime!(pw * px * 32);
        let tiles = comptime!(if glu { 2 * tw } else { tw });
        let stage_len = comptime!(px * 8 * tx * ROW);
        let mut xs = Shared::<[Vector<f16, Const<4>>]>::new_slice(comptime!(px * 8 * tx * ROW_PITCH));

        let mut acc = Sequence::<Array<Vector<f32, Const<1>>>>::new();
        #[unroll]
        for _ in 0..comptime!(tiles * tx) {
            let mut c = Array::<Vector<f32, Const<1>>>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                c[i] = Vector::new(0.0f32);
            }
            acc.push(c);
        }

        let mut steps = terms.div_ceil(STEP);
        if x0 >= rows {
            // A job there was no run for.
            steps = 0;
        }
        // The rows of `x` this workgroup stages.
        let mut from = Shared::<[u32]>::new_slice(comptime!(if through { px * 8 * tx } else { 1 }));
        if comptime!(through) {
            let mut e = unit;
            while e < comptime!(px * 8 * tx) {
                if x0 + e < rows {
                    from[e] = table[x0 + e];
                }
                e += n_units;
            }
        }
        let mut step = 0usize;
        while step < steps {
            let mut raw = Array::<u32>::new(comptime!(2 * tw * (raw_words(code) + if glu { raw_words(code2) } else { 0 })));
            #[unroll]
            for a in 0..tw {
                #[unroll]
                for h in 0..2usize {
                    let r = w0 + 16 * a + 8 * h + quad;
                    let row = stack + select(r < n_out, r, n_out - 1);
                    fetch(w, &mut raw, row, step, t, terms, comptime!((2 * a + h) * raw_words(code)), code);
                    if comptime!(glu) {
                        fetch(w2, &mut raw, row, step, t, terms, comptime!(2 * tw * raw_words(code) + (2 * a + h) * raw_words(code2)), code2);
                    }
                }
            }
            // The last step's operands are read before this one is staged.
            sync_cube();
            let mut e = unit;
            while e < stage_len {
                let r = e / ROW;
                let c = e % ROW;
                let mut v = Vector::<f16, Const<4>>::new(f16::new(0.0f32));
                if x0 + r < rows && step * STEP + c * 4 < terms {
                    let mut row = x0 + r;
                    if comptime!(through) {
                        row = usize::cast_from(from[r]);
                    }
                    v = x[row * x_pitch + step * ROW + c];
                }
                xs[r * ROW_PITCH + c] = v;
                e += n_units;
            }
            sync_cube();

            // The step's own sums: two rows of two values a lane, as the f32
            // ones lie.
            let mut part = Sequence::<Array<Vector<f16, Const<2>>>>::new();
            if comptime!(sums) {
                #[unroll]
                for _ in 0..comptime!(tiles * tx) {
                    let mut c = Array::<Vector<f16, Const<2>>>::new(2usize);
                    #[unroll]
                    for i in 0..2usize {
                        c[i] = Vector::new(f16::new(0.0f32));
                    }
                    part.push(c);
                }
            }
            #[unroll]
            for p in 0..PAIRS {
                // Both halves of the pair, for every tile of the plane.
                let mut wa = Sequence::<Array<Vector<f16, Const<2>>>>::new();
                #[unroll]
                for a in 0..tiles {
                    let mut lo = Array::<Vector<f16, Const<2>>>::new(4usize);
                    let mut hi = Array::<Vector<f16, Const<2>>>::new(4usize);
                    #[unroll]
                    for h in 0..2usize {
                        let mut v = Array::<f32>::new(8usize);
                        if comptime!(a < tw) {
                            unpack(&raw, &mut v, step, comptime!((2 * a + h) * raw_words(code)), p, code);
                        } else {
                            unpack(&raw, &mut v, step, comptime!(2 * tw * raw_words(code) + (2 * (a - tw) + h) * raw_words(code2)), p, code2);
                        }
                        lo[h] = two(v[0], v[1]);
                        lo[h + 2] = two(v[2], v[3]);
                        hi[h] = two(v[4], v[5]);
                        hi[h + 2] = two(v[6], v[7]);
                    }
                    wa.push(lo);
                    wa.push(hi);
                }
                #[unroll]
                for half in 0..2usize {
                    #[unroll]
                    for b in 0..tx {
                        // Gate and up may be of different kinds, whose pairs
                        // are different terms.
                        #[unroll]
                        for g in 0..comptime!(if glu && gap(code) != gap(code2) { 2usize } else { 1usize }) {
                            let c = comptime!(if g == 0 { code } else { code2 });
                            let k = comptime!(low_tile(c, p) + half * gap(c));
                            let v = xs[(xp + 8 * b + quad) * ROW_PITCH + 4 * k + t];
                            let mut rb = Array::<Vector<f16, Const<2>>>::new(2usize);
                            #[unroll]
                            for i in 0..2usize {
                                let mut q = Vector::<f16, Const<2>>::empty();
                                q.insert(0usize, v.extract(comptime!(2 * i)));
                                q.insert(1usize, v.extract(comptime!(2 * i + 1)));
                                rb[i] = q;
                            }
                            #[unroll]
                            for a in 0..tiles {
                                if comptime!(!glu || gap(code) == gap(code2) || (a >= tw) == (g == 1)) {
                                    if comptime!(sums) {
                                        def_sums.execute_inplace(wa.index(comptime!(2 * a + half)), &rb, part.index_mut(comptime!(a * tx + b)));
                                    } else {
                                        def.execute_inplace(wa.index(comptime!(2 * a + half)), &rb, acc.index_mut(comptime!(a * tx + b)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if comptime!(sums) {
                #[unroll]
                for c in 0..comptime!(tiles * tx) {
                    #[unroll]
                    for i in 0..4usize {
                        let add = f32::cast_from(part.index(c)[comptime!(i / 2)].extract(comptime!(i % 2)));
                        let sum = acc.index_mut(c);
                        sum[i] = Vector::new(sum[i].extract(0usize) + add);
                    }
                }
            }
            step += 1;
        }

        let pitch = out.stride(0);
        #[unroll]
        for a in 0..tw {
            #[unroll]
            for b in 0..tx {
                #[unroll]
                for i in 0..4usize {
                    let r = w0 + 16 * a + quad + comptime!(i / 2 * 8);
                    let j = x0 + xp + 8 * b + 2 * t + comptime!(i % 2);
                    if r < n_out && j < rows {
                        let mut y = acc.index(comptime!(a * tx + b))[i].extract(0usize);
                        if comptime!(glu) {
                            if comptime!(gelu) {
                                y = 0.5f32 * y * (1.0f32 + f32::tanh((y + y * y * y * 0.044_715f32) * GELU_TANH));
                            } else {
                                y = y / (1.0f32 + f32::exp(-y));
                            }
                            y *= acc.index(comptime!((a + tw) * tx + b))[i].extract(0usize);
                        }
                        out[j * pitch + r] = O::cast_from(y);
                    }
                }
            }
        }
    }

    /// `[pw | px << 8, tw, tx]`.
    type Config = pick::Config;

    /// The workgroup shapes worth timing for `m` rows of `x`, the likeliest
    /// first. Every one is a kernel to compile, so only the axes that decide:
    /// how many weight rows a plane unpacks at once, how many rows of `x` one
    /// unpacking serves (as many as there are, to what the accumulators
    /// leave of the registers), and how many planes share a staged `x`.
    fn candidates(m: usize, glu: bool) -> Vec<Config> {
        let most = (m.div_ceil(8).next_power_of_two() as u32).min(16);
        let mut c = Vec::new();
        for tx in [most.min(8), most] {
            for (pw, tw) in [(4u32, 2u32), (8, 1)] {
                let regs = 4 * tw * tx * if glu { 2 } else { 1 };
                let shape = [pw | 1 << 8, tw, tx];
                if regs <= 128 && !c.contains(&shape) {
                    c.push(shape);
                }
            }
        }
        c
    }

    /// The rows of a product over stacks of weights: a run of them for each
    /// weight, as [`crate::nn::moe_tiles_gpu::Plan::table`] says.
    #[derive(Clone)]
    pub struct Group<R: CubeRuntime> {
        pub table: CubeTensor<R>,
        pub runs: usize,
        /// Rows of all runs, or a bound of them.
        pub rows: usize,
        /// Where the runs stand in the table.
        pub runs_at: usize,
        /// The product's rows of `x` stand at the table's start, not in
        /// order.
        pub through: bool,
    }

    /// Job `j`: `by` rows of one run, `[first row, end of the run, the slot's
    /// first weight row]`; past the last one zeros.
    #[cube(launch)]
    fn jobs_kernel(table: &Tensor<u32>, jobs: &mut Tensor<u32>, runs_at: u32, runs: u32, by: u32, n_out: u32, count: u32) {
        let j = ABSOLUTE_POS;
        if j < usize::cast_from(count) {
            let mut left = u32::cast_from(j);
            let mut job = Array::<u32>::new(3usize);
            #[unroll]
            for i in 0..3usize {
                job[i] = 0u32;
            }
            let mut found = false;
            for i in 0..runs {
                let at = usize::cast_from(runs_at + 3 * i);
                let (first, rows) = (table[at + 1], table[at + 2]);
                let n = rows.div_ceil(by);
                if !found {
                    if left < n {
                        job[0] = first + left * by;
                        job[1] = first + rows;
                        job[2] = table[at] * n_out;
                        found = true;
                    } else {
                        left -= n;
                    }
                }
            }
            #[unroll]
            for i in 0..3usize {
                jobs[3 * j + i] = job[i];
            }
        }
    }

    impl<R: CubeRuntime> Group<R> {
        /// One job per workgroup of `by` rows: a bound of their number that
        /// needs no look at the runs, and their table.
        pub fn jobs(&self, by: usize, n_out: usize) -> (u32, CubeTensor<R>) {
            let small = |n: usize| u32::try_from(n).expect("jobs fit u32");
            let n = self.rows / by + self.runs;
            let jobs = empty_device_dtype(self.table.client.clone(), self.table.device.clone(), Shape::new([3 * n]), DType::U32);
            let count = CubeCount::Static(small(n.div_ceil(64)), 1, 1);
            jobs_kernel::launch::<R>(&self.table.client, count, CubeDim::new_1d(64), self.table.clone().into_tensor_arg(), jobs.clone().into_tensor_arg(), small(self.runs_at), small(self.runs), small(by), small(n_out), small(n));
            (small(n), jobs)
        }

        /// Rows per run, the size of a grouped product's launches.
        pub fn run_rows(&self) -> usize {
            (self.rows / self.runs.max(1)).max(1)
        }

        /// What tells its race from others': the size of the whole, and how
        /// `x` is read.
        pub fn dims(&self) -> [usize; 2] {
            [self.rows.next_power_of_two(), 1 + usize::from(self.through)]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch<R: CubeRuntime>(x: &CubeTensor<R>, w: &CubeTensor<R>, w2: Option<&CubeTensor<R>>, group: Option<&Group<R>>, out: &CubeTensor<R>, codes: (u32, u32), sums: bool, c: Config) {
        let k = x.meta.shape()[1];
        let [m, n_out] = out.meta.shape().dims::<2>();
        let (pw, px, tw, tx) = ((c[0] & 0xff) as usize, (c[0] >> 8) as usize, c[1] as usize, c[2] as usize);
        let count = |n: usize, by: usize| u32::try_from(n.div_ceil(by)).expect("tiles fit u32");
        let (groups, jobs) = group.map_or_else(|| (count(m, px * 8 * tx), w.clone()), |g| g.jobs(px * 8 * tx, n_out));
        let (grouped, through) = (group.is_some(), group.is_some_and(|g| g.through));
        let table = group.map_or(w, |g| &g.table).clone().into_tensor_arg();
        let (count, dim) = (CubeCount::Static(count(n_out, pw * 16 * tw), groups, 1), CubeDim::new_2d(32, (pw * px) as u32));
        let args = (w.clone().into_tensor_arg(), w2.unwrap_or(w).clone().into_tensor_arg(), x.clone().into_tensor_arg(), out.clone().into_tensor_arg());
        let (rows, terms, glu) = (m as u32, k as u32, w2.is_some());
        if out.dtype == DType::F16 {
            tiles_kernel::launch::<f16, R>(&x.client, count, dim, args.0, args.1, args.2, jobs.into_tensor_arg(), table, args.3, rows, terms, codes.0, codes.1 & !GELU, glu, codes.1 & GELU != 0, grouped, through, sums, pw, px, tw, tx);
        } else {
            tiles_kernel::launch::<f32, R>(&x.client, count, dim, args.0, args.1, args.2, jobs.into_tensor_arg(), table, args.3, rows, terms, codes.0, codes.1 & !GELU, glu, codes.1 & GELU != 0, grouped, through, sums, pw, px, tw, tx);
        }
    }

    type MakeRun = Box<dyn Fn() -> Box<dyn Fn(Config)> + Send>;

    /// One product, on the workgroup shape raced for it once per machine.
    /// `x` f16, contiguous. `group`: `w` and `w2` are stacks, and each run
    /// of rows has its own weight of them.
    #[allow(clippy::too_many_arguments)]
    pub fn product<R: CubeRuntime>(x: &CubeTensor<R>, w: &CubeTensor<R>, w2: Option<&CubeTensor<R>>, group: Option<&Group<R>>, codes: (u32, u32), sums: bool, n_out: usize, to: DType) -> CubeTensor<R> {
        let [m, k] = x.meta.shape().dims::<2>();
        let m = group.map_or(m, |g| g.rows);
        debug_assert_eq!(k % block_values(codes.0), 0);
        let out = empty_device_dtype(x.client.clone(), x.device.clone(), Shape::new([m, n_out]), to);
        let glu = w2.is_some();
        // Grouped: the launches are as large as the runs.
        let bucket = group.map_or(m, Group::run_rows).next_power_of_two();
        let [whole, through] = group.map_or([0; 2], Group::dims);
        let shape = pick::Shape {
            kernel: if sums { "kq-tiles-sums-v1" } else { "kq-tiles-v1" },
            device: format!("{:?}", x.device),
            dims: [k, n_out, codes.0 as usize, codes.1 as usize, usize::from(glu), bucket, whole, through],
        };
        let client = x.client.clone();
        let race = move |client: &ComputeClient<R>, t: &pick::Timer<'_>, run: &dyn Fn(Config)| {
            let best = t.fastest(candidates(bucket, glu), 1, run, &|| {
                let _ = cubecl::future::block_on(client.sync());
            })?;
            if crate::auto::trace_on() {
                let [p, tw, tx] = best.0;
                eprintln!("[mummu] k-quant tiles [{k} x {n_out}] m~{bucket} glu {glu} f16 sums {sums}: {}x{} planes, {tw}x{tx} tiles at {:.3} ms", p & 0xff, p >> 8, best.1);
            }
            Some(best)
        };
        let run = |c: Config| launch(x, w, w2, group, &out, codes, sums, c);
        #[cfg(test)]
        if let Some(i) = *super::FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            let all = candidates(bucket, glu);
            run(all[i % all.len()]);
            return out;
        }
        let (c, _) = pick::pick(&shape, || candidates(bucket, glu)[0], &|t| race(&client, t, &run), || {
            let (lx, lw, lw2, lo) = (Like::new(x), Like::new(w), w2.map(Like::new), Like::new(&out));
            let bytes = lx.bytes() + lw.bytes() + lo.bytes() + lw2.as_ref().map_or(0, Like::bytes);
            // Which rows go where is read by the kernel: the real table.
            let group = group.cloned();
            let make: MakeRun = Box::new(move || {
                let (x, w, w2, out, group) = (lx.make(), lw.make(), lw2.as_ref().map(Like::make), lo.make(), group.clone());
                Box::new(move |c| launch(&x, &w, w2.as_ref(), group.as_ref(), &out, codes, sums, c))
            });
            let client = client.clone();
            pick::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
        });
        run(c);
        out
    }

    impl<R: CubeRuntime> TileGpuOps for CubeBackend<R> {
        fn kq_tiles(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, cores: Cores) -> FloatTensor<Self> {
            if cores == Cores::Int {
                let x = into_contiguous(x);
                let terms = x.meta.shape()[1];
                return int_tiles::product(&int_tiles::quantize(&x), terms, &w, None, None, (code, code), n_out, DType::F32);
            }
            let sums = cores == Cores::F16Sums;
            let x = burn_cubecl::kernel::cast(into_contiguous(x), DType::F16);
            product(&x, &w, None, None, (code, code), sums, n_out, DType::F32)
        }

        fn kq_tiles_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self> {
            if cores == Cores::Int {
                let x = into_contiguous(x);
                let act = int_tiles::product(&int_tiles::quantize(&x), x.meta.shape()[1], &gate, Some(&up), None, (codes[0], codes[1]), outs[0], DType::F16);
                return int_tiles::product(&int_tiles::quantize(&act), outs[0], &down, None, None, (codes[2], codes[2]), outs[1], DType::F32);
            }
            let sums = cores == Cores::F16Sums;
            let x = burn_cubecl::kernel::cast(into_contiguous(x), DType::F16);
            let act = product(&x, &gate, Some(&up), None, (codes[0], codes[1]), sums, outs[0], DType::F16);
            product(&act, &down, None, None, (codes[2], codes[2]), sums, outs[1], DType::F32)
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::{Cores, TileGpuOps};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Tiles<B> {
        desc: CustomOpIr,
        codes: [u32; 3],
        outs: [usize; 2],
        cores: Cores,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + TileGpuOps> Operation<B1::FusionRuntime> for Tiles<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ins = &self.desc.inputs;
            let x = handles.get_float_tensor::<B1>(&ins[0]);
            let w = handles.get_int_tensor::<B1>(&ins[1]);
            let y = if ins.len() == 4 {
                let (up, down) = (handles.get_int_tensor::<B1>(&ins[2]), handles.get_int_tensor::<B1>(&ins[3]));
                B1::kq_tiles_swiglu(x, w, up, down, self.codes, self.outs, self.cores)
            } else {
                B1::kq_tiles(x, w, self.codes[0], self.outs[1], self.cores)
            };
            handles.register_float_tensor::<B1>(&self.desc.outputs[0].id, y);
        }
    }

    impl<B: FusionBackend + TileGpuOps> TileGpuOps for Fusion<B> {
        fn kq_tiles(x: FloatTensor<Self>, w: IntTensor<Self>, code: u32, n_out: usize, cores: Cores) -> FloatTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([x.shape[0], n_out]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_tiles", &[x.into_ir(), w.into_ir()], &[o]);
            client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), Tiles::<B> { desc, codes: [code; 3], outs: [n_out; 2], cores, _b: core::marker::PhantomData })
                .output()
        }

        fn kq_tiles_swiglu(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([x.shape[0], outs[1]]), DType::F32);
            let desc = CustomOpIr::new("mummu_kq_tiles_swiglu", &[x.into_ir(), gate.into_ir(), up.into_ir(), down.into_ir()], &[o]);
            client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), Tiles::<B> { desc, codes, outs, cores, _b: core::marker::PhantomData })
                .output()
        }
    }
}

/// Tests pin the launch shape: its place in the raced list.
#[cfg(all(test, feature = "cuda"))]
pub(super) static FORCE: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::super::kquant::Kind;
    use super::super::kquant_gpu::tests::random_weight;
    use crate::nn::Activation;
    use super::*;
    use burn::tensor::TensorData;

    fn host(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    fn activations(m: usize, inp: usize) -> Vec<f32> {
        (0..m * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect()
    }

    /// The tiled product is the host's decode-then-multiply to f16 rounding
    /// (the bound of the half arm's own test): every kind, outputs and rows
    /// that do not fill a tile, a row that does not fill a step.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_tiles_match_host_to_f16() {
        let device = crate::backend::cuda_device();
        for (kind, inp) in [(Kind::Q4K, 768), (Kind::Q5K, 512), (Kind::Q6K, 768), (Kind::Q80, 512), (Kind::Q80, 352), (Kind::Q40, 352), (Kind::Q50, 512)] {
            let out = 72;
            let w = random_weight(kind, out, inp, 11);
            let exact = w.dequantize_out_in();
            let g = GpuWeight::upload(&w, &device);
            for m in [2usize, 37, 130] {
                let xs = activations(m, inp);
                for (launch, cores) in (0..4).flat_map(|l| [(l, Cores::F16), (l, Cores::F16Sums)]) {
                    *FORCE.lock().unwrap() = Some(launch);
                    let y = host(matmul(Tensor::from_data(TensorData::new(xs.clone(), [m, inp]), &device), &g, cores));
                    *FORCE.lock().unwrap() = None;
                    assert_eq!(y.len(), m * out);
                    for r in 0..m {
                        for o in 0..out {
                            let terms = (0..inp).map(|k| xs[r * inp + k] * exact[o * inp + k]);
                            let (want, mag): (f32, f32) = (terms.clone().sum(), terms.map(f32::abs).sum());
                            let got = y[r * out + o];
                            assert!((want - got).abs() <= 4e-3 * mag.max(1e-3), "{kind:?} {inp} m{m} {cores:?} launch {launch} [{r},{o}] {want} vs {got} (mag {mag})");
                        }
                    }
                }
            }
        }
    }

    /// The fused `SwiGLU` layer against the same layer through the half arm's
    /// products, for equal and for mixed kinds of its weights.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_tiled_swiglu_matches_the_half_arm() {
        let device = crate::backend::cuda_device();
        let (inp, wide, m) = (512usize, 768usize, 67usize);
        let kinds = [[Kind::Q4K, Kind::Q4K, Kind::Q6K], [Kind::Q5K, Kind::Q6K, Kind::Q4K], [Kind::Q80, Kind::Q80, Kind::Q80], [Kind::Q4K, Kind::Q50, Kind::Q40]];
        for ([g, u, d], kind) in kinds.into_iter().flat_map(|k| [(k, Activation::Silu), (k, Activation::GeluTanh)]) {
            let up = |kind, out, inp, seed| GpuWeight::upload(&random_weight(kind, out, inp, seed), &device);
            let (g, u, d) = (up(g, wide, inp, 1), up(u, wide, inp, 2), up(d, inp, wide, 3));
            let x = Tensor::<2>::from_data(TensorData::new(activations(m, inp), [m, inp]), &device) * 0.1;
            let act = kind.gate(g.half(x.clone()), u.half(x.clone()));
            let want = host(d.half(act));
            let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (launch, cores) in (0..4).flat_map(|l| [(l, Cores::F16), (l, Cores::F16Sums)]) {
                *FORCE.lock().unwrap() = Some(launch);
                let got = host(swiglu(x.clone(), &g, &u, &d, kind, cores).expect("the shapes chain"));
                *FORCE.lock().unwrap() = None;
                let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(worst <= 4e-3 * peak, "{cores:?} launch {launch}: {worst} of {peak}");
            }
        }
    }

    /// The integer tiles against the exact product: every kind, launch shape
    /// and ragged size within what i8 activations cost (the bound of the
    /// host's integer arms, relative RMS 0.02).
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_int_tiles_stay_close_to_exact() {
        let device = crate::backend::cuda_device();
        for (kind, inp) in [(Kind::Q4K, 768), (Kind::Q5K, 512), (Kind::Q6K, 768), (Kind::Q80, 512), (Kind::Q80, 352), (Kind::Q40, 352), (Kind::Q50, 512)] {
            let out = 72;
            let w = random_weight(kind, out, inp, 11);
            let exact = w.dequantize_out_in();
            let g = GpuWeight::upload(&w, &device);
            for m in [2usize, 37, 130] {
                let xs = activations(m, inp);
                let want: Vec<f32> = (0..m * out).map(|i| (0..inp).map(|k| xs[i / out * inp + k] * exact[i % out * inp + k]).sum()).collect();
                let size = want.iter().map(|v| v * v).sum::<f32>().sqrt();
                for launch in 0..12 {
                    *FORCE.lock().unwrap() = Some(launch);
                    let y = host(matmul(Tensor::from_data(TensorData::new(xs.clone(), [m, inp]), &device), &g, Cores::Int));
                    *FORCE.lock().unwrap() = None;
                    let off = want.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
                    assert!(off <= 0.02 * size, "{kind:?} {inp} m{m} launch {launch}: relative RMS {}", off / size);
                }
            }
        }
    }

    /// The integer `SwiGLU` layer against the half arm's products.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_int_tiled_swiglu_stays_close_to_the_half_arm() {
        let device = crate::backend::cuda_device();
        let (inp, m) = (512usize, 67usize);
        // 1408: rows of f16 the allocator pads.
        for ([g, u, d], wide, kind) in [
            ([Kind::Q4K, Kind::Q4K, Kind::Q6K], 768usize),
            ([Kind::Q5K, Kind::Q6K, Kind::Q4K], 768),
            ([Kind::Q80, Kind::Q80, Kind::Q80], 768),
            ([Kind::Q4K, Kind::Q4K, Kind::Q80], 1408),
            ([Kind::Q50, Kind::Q4K, Kind::Q40], 1408),
        ]
        .into_iter()
        .flat_map(|(k, wide)| [(k, wide, Activation::Silu), (k, wide, Activation::GeluTanh)])
        {
            let up = |kind, out, inp, seed| GpuWeight::upload(&random_weight(kind, out, inp, seed), &device);
            let (g, u, d) = (up(g, wide, inp, 1), up(u, wide, inp, 2), up(d, inp, wide, 3));
            let x = Tensor::<2>::from_data(TensorData::new(activations(m, inp), [m, inp]), &device) * 0.1;
            let want = host(d.half(kind.gate(g.half(x.clone()), u.half(x.clone()))));
            let size = want.iter().map(|v| v * v).sum::<f32>().sqrt();
            for launch in 0..12 {
                *FORCE.lock().unwrap() = Some(launch);
                let got = host(swiglu(x.clone(), &g, &u, &d, kind, Cores::Int).expect("the shapes chain"));
                *FORCE.lock().unwrap() = None;
                let off = want.iter().zip(&got).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
                assert!(off <= 0.03 * size, "launch {launch}: relative RMS {}", off / size);
            }
        }
    }
}
