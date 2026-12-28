//! k-quant products on integer tensor cores: [`super::tile_gpu`]'s tiles with
//! `i8 x i8 -> i32` `mma`s, one per sub-block of a weight row.
//!
//! The f16 tiles run at the rate their tensor cores have for f32 sums; the
//! integer ones do four times the products a clock. A block's codes are
//! integers already (its unpacking is a mask), so what is rounded here is `x`:
//! i8 with one scale per 256 terms, ggml's `Q8_K`, as the host's integer
//! products take it. The rest stays in registers:
//!
//! - an `mma` covers one sub-block (32 terms; `Q6_K`'s 16 leave half of it
//!   empty), so its four accumulators are scaled by the sub-block's own scale;
//! - they start at the integer whose bits are the f32 `1.5 · 2^23`, so that
//!   one subtraction makes them floats and no conversion runs;
//! - the minimums of a 256-block, eight per row, against `x`'s eight sums are
//!   one f16 `mma`.

use burn::tensor::Shape;
use burn_cubecl::{CubeRuntime, ops::numeric::empty_device_dtype, tensor::CubeTensor};
use burn::tensor::DType;
use cubecl::cmma::MmaDefinition;
use cubecl::prelude::*;
use half::f16;

use super::kquant_gpu::{block_words, cube_impl::flat};
use super::launch::{self as pick, Like};
use super::GELU_TANH;
use super::tile_gpu::{GELU, cube_impl::Group};

/// Terms per step: one block of `x` codes, one k-quant block of a row.
const STEP: usize = 256;
/// Two-word units of `x`'s record of a step: 32 of codes (the two registers a
/// lane multiplies lie together), 2 of f16 sums, 1 with the scale, 1 empty.
const REC: usize = 36;
const SUMS: usize = 32;
const SCALE: usize = 34;
/// `1.5 · 2^23` and its bits: `f32(BIAS_BITS + i) - BIAS = i` for `|i| < 2^22`.
const BIAS: f32 = 12_582_912.0;
const BIAS_BITS: i32 = 0x4B40_0000;

/// `x [m, k]` as records of [`REC`] per row and step.
#[cube(launch)]
fn quantize_kernel<F: Float>(x: &Tensor<Vector<F, Const<4>>>, q: &mut Tensor<Vector<u32, Const<2>>>, terms: u32, steps: u32, rows: u32) {
    let id = ABSOLUTE_POS;
    let steps = usize::cast_from(steps);
    if id < steps * usize::cast_from(rows) {
        let words = usize::cast_from(terms) / 4;
        let from = id / steps * (x.stride(0) / 4) + id % steps * comptime!(STEP / 4);
        // Words of the block that exist.
        let have = min(words - id % steps * comptime!(STEP / 4), comptime!(STEP / 4));
        let mut peak = 0.0f32;
        for i in 0..have {
            let v = Vector::<f32, Const<4>>::cast_from(x[from + i]);
            #[unroll]
            for j in 0..4usize {
                peak = f32::max(peak, f32::abs(v.extract(j)));
            }
        }
        let scale = peak / 127.0;
        let inv = select(peak > 0.0, 127.0 / peak, 0.0f32);
        let mut sums = Array::<u32>::new(4usize);
        #[unroll]
        for b in 0..8usize {
            let mut sum = 0i32;
            #[unroll]
            for t in 0..4usize {
                let mut out = Vector::<u32, Const<2>>::empty();
                #[unroll]
                for r in 0..2usize {
                    let i = comptime!(8 * b + 4 * r + t);
                    let mut w = 0u32;
                    if i < have {
                        let v = Vector::<f32, Const<4>>::cast_from(x[from + i]);
                        #[unroll]
                        for j in 0..4usize {
                            let c = i32::cast_from(f32::round(v.extract(j) * inv));
                            sum += c;
                            w = w | ((u32::reinterpret(c) & 0xFF) << comptime!(8 * j as u32));
                        }
                    }
                    out.insert(r, w);
                }
                q[id * REC + 4 * b + t] = out;
            }
            let h = u32::cast_from(u16::reinterpret(f16::cast_from(f32::cast_from(sum))));
            if comptime!(b % 2 == 0) {
                sums[b / 2] = h;
            } else {
                sums[b / 2] = sums[b / 2] | (h << 16);
            }
        }
        #[unroll]
        for i in 0..2usize {
            let mut out = Vector::<u32, Const<2>>::empty();
            out.insert(0usize, sums[2 * i]);
            out.insert(1usize, sums[2 * i + 1]);
            q[id * REC + SUMS + i] = out;
        }
        let mut out = Vector::<u32, Const<2>>::new(0u32);
        out.insert(0usize, u32::reinterpret(scale));
        q[id * REC + SCALE] = out;
    }
}

/// Words [`fetch`] keeps of one weight row's step.
const fn raw_words(code: u32) -> usize {
    match code {
        0 => 14,
        1 => 16,
        2 => 17,
        _ => 24,
    }
}

/// Runs of terms under one scale in a step.
const fn subs(code: u32) -> usize {
    if code == 2 { 16 } else { 8 }
}

/// What lane `t` (of a quad) needs of weight row `row`, step `step`.
#[cube]
fn fetch(w: &Tensor<u32>, raw: &mut Array<u32>, row: usize, step: usize, t: usize, terms: usize, #[comptime] at: usize, #[comptime] code: u32) {
    let base = row * w.stride(0);
    if comptime!(code >= 3) {
        // Eight 32-value blocks; past the row's end the last one again (`x`'s
        // codes are zeros there).
        let last = terms / 32 - 1;
        #[unroll]
        for q in 0..8usize {
            let b = step * 8 + q;
            let blk = base + select(b < last, b, last) * comptime!(block_words(code));
            raw[at + 3 * q] = w[blk];
            raw[at + 3 * q + 1] = flat(w, blk, t, code);
            raw[at + 3 * q + 2] = flat(w, blk, t + 4, code);
        }
    } else {
        let blk = base + step * comptime!(block_words(code));
        if comptime!(code == 2) {
            #[unroll]
            for i in 0..5usize {
                raw[at + i] = w[blk + i];
            }
            #[unroll]
            for s in 0..2usize {
                #[unroll]
                for q in 0..4usize {
                    raw[at + 5 + 4 * s + q] = w[blk + 21 + 16 * s + 4 * q + t];
                }
                raw[at + 13 + 2 * s] = w[blk + 5 + 8 * s + t];
                raw[at + 14 + 2 * s] = w[blk + 9 + 8 * s + t];
            }
        } else {
            #[unroll]
            for i in 0..6usize {
                raw[at + i] = w[blk + i];
            }
            let qs = blk + comptime!(if code == 0 { 6usize } else { 14usize });
            #[unroll]
            for i in 0..8usize {
                raw[at + 6 + i] = w[qs + 4 * i + t];
            }
            if comptime!(code == 1) {
                raw[at + 14] = w[blk + 6 + t];
                raw[at + 15] = w[blk + 10 + t];
            }
        }
    }
}

/// Sub-block `b`'s two registers of the lane, codes as i8 in u32.
#[cube]
fn codes(raw: &Array<u32>, #[comptime] at: usize, #[comptime] b: usize, #[comptime] r: usize, #[comptime] code: u32) -> u32 {
    if comptime!(code >= 3) {
        raw[at + 3 * b + 1 + r]
    } else if comptime!(code == 2) {
        if comptime!(r == 1) {
            u32::new(0)
        } else {
            // Tile `b`: `b % 8` is `p` (low nibbles) or `p + 4` (high ones).
            let p = comptime!(b % 4);
            let hi = comptime!((b % 8 / 4 * 4) as u32);
            let ql = (raw[comptime!(at + 5 + b / 8 * 4 + p)] >> hi) & 0x0F0F_0F0F;
            let qh = (raw[comptime!(at + 13 + b / 8 * 2 + p % 2)] >> comptime!((p / 2 * 2) as u32 + hi)) & 0x0303_0303;
            // `- 32` byte by byte; the top bit keeps borrows inside.
            (((ql | (qh << 4)) | 0x8080_8080) - 0x2020_2020) ^ 0x8080_8080
        }
    } else {
        let lo = (raw[at + 6 + b / 2 * 2 + r] >> comptime!((b % 2 * 4) as u32)) & 0x0F0F_0F0F;
        if comptime!(code == 1) {
            lo | (((raw[at + 14 + r] >> comptime!(b as u32)) & 0x0101_0101) << 4)
        } else {
            lo
        }
    }
}

/// Sub-block `b`'s scale (without the block's own for the k-quants).
#[cube]
fn scale_of(raw: &Array<u32>, #[comptime] at: usize, #[comptime] b: usize, #[comptime] code: u32) -> f32 {
    if comptime!(code >= 3) {
        f32::reinterpret(raw[at + 3 * b])
    } else {
        let w = raw[comptime!(at + if code == 2 { 1 } else { 2 } + b / 4)];
        if comptime!(code == 2) {
            f32::cast_from(i32::reinterpret(w << comptime!(24 - 8 * (b as u32 % 4))) >> 24)
        } else {
            f32::cast_from((w >> comptime!(8 * (b as u32 % 4))) & 0xFF)
        }
    }
}

/// `out[j, i] = Σ_k x[j, k] · w[i, k]`, or with `glu` `silu(x·w) · (x·w2)`
/// (`gelu`: GELU's tanh form for silu),
/// `q` being `x` through [`quantize_kernel`]. A workgroup is `pw` planes of
/// `16 · tw` weight rows each over `8 · tx` rows of `x`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn int_kernel<O: Float>(
    w: &Tensor<u32>,
    w2: &Tensor<u32>,
    q: &Tensor<Vector<u32, Const<2>>>,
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
    #[comptime] pw: usize,
    #[comptime] tw: usize,
    #[comptime] tx: usize,
) {
    let def = MmaDefinition::<i8, i8, i32>::new(16usize, 8usize, 32usize);
    let def_min = MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, 16usize);
    let mut rows = usize::cast_from(rows);
    let terms = usize::cast_from(terms);
    let n_out = out.shape(1);
    let lane = usize::cast_from(UNIT_POS_X);
    let plane = usize::cast_from(UNIT_POS_Y);
    let unit = plane * 32 + lane;
    let t = lane % 4;
    let quad = lane / 4;
    let w0 = (usize::cast_from(CUBE_POS_X) * pw + plane) * comptime!(16 * tw) + quad;
    let mut x0 = usize::cast_from(CUBE_POS_Y) * comptime!(8 * tx);
    let mut stack = 0usize;
    if comptime!(grouped) {
        let job = usize::cast_from(CUBE_POS_Y) * 3;
        x0 = usize::cast_from(jobs[job]);
        rows = usize::cast_from(jobs[job + 1]);
        stack = usize::cast_from(jobs[job + 2]);
    }
    let n_units = comptime!(pw * 32);
    let tiles = comptime!(if glu { 2 * tw } else { tw });
    // Records of a row, and the steps of a job (none for one without a run).
    let recs = terms.div_ceil(STEP);
    let mut steps = recs;
    if x0 >= rows {
        steps = 0;
    }
    let stage_len = comptime!(8 * tx * REC);
    let mut xs = Shared::<[Vector<u32, Const<2>>]>::new_slice(comptime!(8 * tx * REC));

    let mut acc = Sequence::<Array<f32>>::new();
    // The step's sums under the sub-blocks' scales.
    let mut part = Sequence::<Array<f32>>::new();
    #[unroll]
    for _ in 0..comptime!(tiles * tx) {
        let mut c = Array::<f32>::new(4usize);
        #[unroll]
        for i in 0..4usize {
            c[i] = 0.0f32;
        }
        acc.push(c);
        part.push(Array::<f32>::new(4usize));
    }

    // The rows of `x` this workgroup stages.
    let mut from = Shared::<[u32]>::new_slice(comptime!(if through { 8 * tx } else { 1 }));
    if comptime!(through) {
        let mut e = unit;
        while e < comptime!(8 * tx) {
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
                let r = w0 + 16 * a + 8 * h;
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
            let r = x0 + e / REC;
            let mut v = Vector::<u32, Const<2>>::new(0u32);
            if r < rows {
                let mut row = r;
                if comptime!(through) {
                    row = usize::cast_from(from[e / REC]);
                }
                v = q[(row * recs + step) * REC + e % REC];
            }
            xs[e] = v;
            e += n_units;
        }
        sync_cube();

        // Gate and up may be of different kinds, whose sub-blocks differ.
        #[unroll]
        for g in 0..comptime!(if glu { 2usize } else { 1usize }) {
            let c = comptime!(if g == 0 { code } else { code2 });
            let words = comptime!(raw_words(c));
            let at = comptime!(if g == 0 { 0 } else { 2 * tw * raw_words(code) });
            let first = comptime!(g * tw);
            #[unroll]
            for i in 0..comptime!(tw * tx) {
                #[unroll]
                for j in 0..4usize {
                    part.index_mut(comptime!(first * tx + i))[j] = 0.0f32;
                }
            }
            #[unroll]
            for s in 0..comptime!(subs(c)) {
                let mut wa = Sequence::<Array<Vector<i8, Const<4>>>>::new();
                let mut ws = Array::<f32>::new(comptime!(2 * tw));
                #[unroll]
                for a in 0..tw {
                    let mut f = Array::<Vector<i8, Const<4>>>::new(4usize);
                    #[unroll]
                    for h in 0..2usize {
                        #[unroll]
                        for r in 0..2usize {
                            f[comptime!(2 * r + h)] = Vector::reinterpret(codes(&raw, comptime!(at + (2 * a + h) * words), s, r, c));
                        }
                        ws[comptime!(2 * a + h)] = scale_of(&raw, comptime!(at + (2 * a + h) * words), s, c);
                    }
                    wa.push(f);
                }
                #[unroll]
                for b in 0..tx {
                    let rec = (8 * b + quad) * REC;
                    let mut xb = Array::<Vector<i8, Const<4>>>::new(2usize);
                    if comptime!(c == 2) {
                        // Sixteen terms: the half of the pair they are.
                        let v = xs[rec + comptime!(s / 2 * 4) + t];
                        xb[0] = Vector::reinterpret(v.extract(comptime!(s % 2)));
                        xb[1] = Vector::reinterpret(0u32);
                    } else {
                        let v = xs[rec + 4 * s + t];
                        xb[0] = Vector::reinterpret(v.extract(0usize));
                        xb[1] = Vector::reinterpret(v.extract(1usize));
                    }
                    #[unroll]
                    for a in 0..tw {
                        let mut sum = Array::<Vector<i32, Const<1>>>::new(4usize);
                        #[unroll]
                        for i in 0..4usize {
                            sum[i] = Vector::new(i32::new(BIAS_BITS as i64));
                        }
                        def.execute_inplace(wa.index(a), &xb, &mut sum);
                        let p = part.index_mut(comptime!((first + a) * tx + b));
                        #[unroll]
                        for i in 0..4usize {
                            p[i] = fma(f32::reinterpret(sum[i].extract(0usize)) - BIAS, ws[comptime!(2 * a + i / 2)], p[i]);
                        }
                    }
                }
            }
            // The step's end: the block's scale and `x`'s, less the minimums.
            #[unroll]
            for a in 0..tw {
                let zero = Vector::<f16, Const<2>>::new(f16::new(0.0f32));
                let mut mins = Array::<Vector<f16, Const<2>>>::new(4usize);
                let mut d = Array::<f32>::new(2usize);
                let mut dmin = Array::<f32>::new(2usize);
                #[unroll]
                for h in 0..2usize {
                    let row = comptime!(at + (2 * a + h) * words);
                    d[h] = 1.0f32;
                    if comptime!(c != 3) {
                        d[h] = f32::reinterpret(raw[row]);
                    }
                    if comptime!(c < 2) {
                        dmin[h] = f32::reinterpret(raw[row + 1]);
                        let m = raw[row + 4 + t / 2] >> (u32::cast_from(t % 2) * 16);
                        let mut v = Vector::<f16, Const<2>>::empty();
                        v.insert(0usize, f16::cast_from(m & 0xFF));
                        v.insert(1usize, f16::cast_from((m >> 8) & 0xFF));
                        mins[h] = v;
                        mins[h + 2] = zero;
                    }
                }
                #[unroll]
                for b in 0..tx {
                    let rec = 8 * b + quad;
                    let mut less = Array::<Vector<f32, Const<1>>>::new(4usize);
                    if comptime!(c < 2) {
                        #[unroll]
                        for i in 0..4usize {
                            less[i] = Vector::new(0.0f32);
                        }
                        let v = xs[rec * REC + SUMS + t / 2];
                        let mut xb = Array::<Vector<f16, Const<2>>>::new(2usize);
                        xb[0] = Vector::reinterpret(select(t % 2 == 0, v.extract(0usize), v.extract(1usize)));
                        xb[1] = zero;
                        def_min.execute_inplace(&mins, &xb, &mut less);
                    }
                    let tile = comptime!((first + a) * tx + b);
                    #[unroll]
                    for i in 0..4usize {
                        // An accumulator's column is a row of `x`.
                        let sx = f32::reinterpret(xs[(8 * b + 2 * t + comptime!(i % 2)) * REC + SCALE].extract(0usize));
                        let mut y = part.index(tile)[i] * d[comptime!(i / 2)];
                        if comptime!(c < 2) {
                            y = y - less[i].extract(0usize) * dmin[comptime!(i / 2)];
                        }
                        acc.index_mut(tile)[i] = fma(y, sx, acc.index(tile)[i]);
                    }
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
                let r = w0 + 16 * a + comptime!(i / 2 * 8);
                let j = x0 + 8 * b + 2 * t + comptime!(i % 2);
                if r < n_out && j < rows {
                    let mut y = acc.index(comptime!(a * tx + b))[i];
                    if comptime!(glu) {
                        if comptime!(gelu) {
                            y = 0.5f32 * y * (1.0f32 + f32::tanh((y + y * y * y * 0.044_715f32) * GELU_TANH));
                        } else {
                            y = y / (1.0f32 + f32::exp(-y));
                        }
                        y *= acc.index(comptime!((a + tw) * tx + b))[i];
                    }
                    out[j * pitch + r] = O::cast_from(y);
                }
            }
        }
    }
}

/// The workgroup shapes `[pw, tw, tx]` worth timing for `m` rows of `x`, the
/// likeliest first.
fn candidates(m: usize, glu: bool) -> Vec<pick::Config> {
    let most = (m.div_ceil(8).next_power_of_two() as u32).min(16);
    let mut c = Vec::new();
    for tx in [most.min(8), most.min(4), most] {
        for (pw, tw) in [(8u32, 1u32), (4, 1), (4, 2), (8, 2)] {
            let shape = [pw, tw, tx];
            if tw * tx * if glu { 2 } else { 1 } <= 16 && !c.contains(&shape) {
                c.push(shape);
            }
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn launch<R: CubeRuntime>(q: &CubeTensor<R>, w: &CubeTensor<R>, w2: Option<&CubeTensor<R>>, group: Option<&Group<R>>, out: &CubeTensor<R>, terms: usize, codes: (u32, u32), c: pick::Config) {
    let [m, n_out] = out.meta.shape().dims::<2>();
    let [pw, tw, tx] = c.map(|v| v as usize);
    let count = |n: usize, by: usize| u32::try_from(n.div_ceil(by)).expect("tiles fit u32");
    let (groups, jobs) = group.map_or_else(|| (count(m, 8 * tx), w.clone()), |g| g.jobs(8 * tx, n_out));
    let (grouped, through) = (group.is_some(), group.is_some_and(|g| g.through));
    let table = group.map_or(w, |g| &g.table).clone().into_tensor_arg();
    let (count, dim) = (CubeCount::Static(count(n_out, pw * 16 * tw), groups, 1), CubeDim::new_2d(32, c[0]));
    let args = (w.clone().into_tensor_arg(), w2.unwrap_or(w).clone().into_tensor_arg(), q.clone().into_tensor_arg(), out.clone().into_tensor_arg());
    let (rows, terms, glu) = (m as u32, terms as u32, w2.is_some());
    if out.dtype == DType::F16 {
        int_kernel::launch::<f16, R>(&q.client, count, dim, args.0, args.1, args.2, jobs.into_tensor_arg(), table, args.3, rows, terms, codes.0, codes.1 & !GELU, glu, codes.1 & GELU != 0, grouped, through, pw, tw, tx);
    } else {
        int_kernel::launch::<f32, R>(&q.client, count, dim, args.0, args.1, args.2, jobs.into_tensor_arg(), table, args.3, rows, terms, codes.0, codes.1 & !GELU, glu, codes.1 & GELU != 0, grouped, through, pw, tw, tx);
    }
}

type MakeRun = Box<dyn Fn() -> Box<dyn Fn(pick::Config)> + Send>;

/// `x [m, in]` (f16 or f32; its rows may be pitched) as the products' i8
/// records.
pub(super) fn quantize<R: CubeRuntime>(x: &CubeTensor<R>) -> CubeTensor<R> {
    let [m, k] = x.meta.shape().dims::<2>();
    let steps = k.div_ceil(STEP);
    let q = empty_device_dtype(x.client.clone(), x.device.clone(), Shape::new([m, steps * REC * 2]), DType::U32);
    let count = CubeCount::Static(u32::try_from((m * steps).div_ceil(128)).expect("blocks fit u32"), 1, 1);
    let (dim, a, b) = (CubeDim::new_1d(128), x.clone().into_tensor_arg(), q.clone().into_tensor_arg());
    if x.dtype == DType::F16 {
        quantize_kernel::launch::<f16, R>(&x.client, count, dim, a, b, k as u32, steps as u32, m as u32);
    } else {
        quantize_kernel::launch::<f32, R>(&x.client, count, dim, a, b, k as u32, steps as u32, m as u32);
    }
    q
}

/// One product of `q` ([`quantize`]d rows of `terms` values), on the
/// workgroup shape raced for it once per machine.
#[allow(clippy::too_many_arguments)]
pub(super) fn product<R: CubeRuntime>(q: &CubeTensor<R>, terms: usize, w: &CubeTensor<R>, w2: Option<&CubeTensor<R>>, group: Option<&Group<R>>, codes: (u32, u32), n_out: usize, to: DType) -> CubeTensor<R> {
    let m = group.map_or(q.meta.shape()[0], |g| g.rows);
    let out = empty_device_dtype(q.client.clone(), q.device.clone(), Shape::new([m, n_out]), to);
    let glu = w2.is_some();
    let bucket = group.map_or(m, Group::run_rows).next_power_of_two();
    let [whole, through] = group.map_or([0; 2], Group::dims);
    let shape = pick::Shape {
        kernel: "kq-int-tiles-v1",
        device: format!("{:?}", q.device),
        dims: [terms, n_out, codes.0 as usize, codes.1 as usize, usize::from(glu), bucket, whole, through],
    };
    let client = q.client.clone();
    let race = move |client: &ComputeClient<R>, t: &pick::Timer<'_>, run: &dyn Fn(pick::Config)| {
        let mut best: Option<(pick::Config, f64)> = None;
        for c in candidates(bucket, glu) {
            let b = t.fastest([c], 1, run, &|| {
                let _ = cubecl::future::block_on(client.sync());
            })?;
            if crate::auto::trace_on() {
                eprintln!("[mummu] k-quant i8 tiles [{terms} x {n_out}] {codes:?} m~{bucket} glu {glu}: {c:?} {:.3} ms", b.1);
            }
            if best.is_none_or(|a| b.1 < a.1) {
                best = Some(b);
            }
        }
        best
    };
    let run = |c: pick::Config| launch(q, w, w2, group, &out, terms, codes, c);
    #[cfg(test)]
    if let Some(i) = *super::tile_gpu::FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        let all = candidates(bucket, glu);
        run(all[i % all.len()]);
        return out;
    }
    let (c, _) = pick::pick(&shape, || candidates(bucket, glu)[0], &|t| race(&client, t, &run), || {
        let (lq, lw, lw2, lo) = (Like::new(q), Like::new(w), w2.map(Like::new), Like::new(&out));
        let bytes = lq.bytes() + lw.bytes() + lo.bytes() + lw2.as_ref().map_or(0, Like::bytes);
        let group = group.cloned();
        let make: MakeRun = Box::new(move || {
            let (q, w, w2, out, group) = (lq.make(), lw.make(), lw2.as_ref().map(Like::make), lo.make(), group.clone());
            Box::new(move |c| launch(&q, &w, w2.as_ref(), group.as_ref(), &out, terms, codes, c))
        });
        let client = client.clone();
        pick::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
    });
    run(c);
    out
}
