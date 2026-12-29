//! The output layer in two passes: every row at 3 bits, then the rows that
//! can matter again from the file's own blocks.
//!
//! A decode step reads the whole output layer, usually the widest blocks of
//! the file, to find one token. A 3-bit copy of it finds the candidates with
//! half the bytes; the best [`crate::flex::head::head_k`] rows and all that tie
//! with them are then computed as the file defines them, so their logits are
//! the bits of the one-pass layer. The rest keep their 3-bit values, which can
//! be far off, and a likely token can be among them. So only a request that
//! reads nothing but the best token runs this ([`crate::models::BestOnly`]):
//! not sampling, a grammar, the acceptance of drafts by their probability, or
//! what auto judges by. Whether that is worth the copy is auto's to race
//! ([`crate::flex::switches::two_pass_head_knob`]).
//!
//! Why 3 bits: on the logits of real text 2 bits cost 5% perplexity on
//! qwen2.5 and 3 bits 0.5%. Scaling each column by its own size first made
//! both worse: the largest weight of a block is then cut off.

use super::{Acts, Arc, KQuantWeight, Kind, OnceLock, Param, QK, Site, Tensor, TensorData, simd, site};

/// Rows of the second pass per task.
const ROWS: usize = 16;
/// Steps the logits between the smallest and the largest are counted in.
const BINS: usize = 1024;
/// Logits per task of the search for the best ones.
const SPAN: usize = 1 << 13;
/// What a code stands for is `code - MID` steps.
const MID: f32 = 3.5;
/// The step that rounds normally distributed values of variance 1 to eight
/// evenly spaced levels with the least error.
const STEP: f32 = 0.586;

/// [`QK`] codes of 3 bits: the low two of value `64 k + j` are bits `2 k` of
/// `low[j]`, the high one of value `32 k + j` is bit `k` of `high[j]`, so
/// that 32 codes are two shifts and two masks.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Block {
    low: [u8; QK / 4],
    high: [u8; QK / 8],
}

/// A weight `[out, inp]` at 3 bits: eight evenly spaced levels around zero
/// times one scale per block.
pub(super) struct Coarse {
    /// Blocks per output row.
    nb: usize,
    blocks: Vec<Block>,
    scales: Vec<f32>,
}

crate::flex::elementwise::simd! {
    /// The codes and scales of `x`, whole blocks. The first scale is the best
    /// one for normally distributed values; the kept one is the least-squares
    /// fit to the codes it gave.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    fn encode(x: &[f32], blocks: &mut [Block], scales: &mut [f32]) {
        for ((x, block), scale) in x.as_chunks::<QK>().0.iter().zip(blocks).zip(scales) {
            let mut squares = [0f32; 16];
            for c in x.as_chunks::<16>().0 {
                for (s, v) in squares.iter_mut().zip(c) {
                    *s += v * v;
                }
            }
            let step = STEP * (squares.iter().sum::<f32>() / QK as f32).sqrt();
            let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
            let mut codes = [0u8; QK];
            let (mut on, mut size) = ([0f32; 16], [0f32; 16]);
            for (c, codes) in x.as_chunks::<16>().0.iter().zip(codes.as_chunks_mut::<16>().0) {
                for i in 0..16 {
                    let code = (c[i] * inv + 4.0).clamp(0.0, 7.0) as i32;
                    let level = code as f32 - MID;
                    on[i] += c[i] * level;
                    size[i] += level * level;
                    codes[i] = code as u8;
                }
            }
            *scale = on.iter().sum::<f32>() / size.iter().sum::<f32>();
            for (j, b) in block.low.iter_mut().enumerate() {
                *b = (0..4).fold(0, |b, k| b | (codes[64 * k + j] & 3) << (2 * k));
            }
            for (j, b) in block.high.iter_mut().enumerate() {
                *b = (0..8).fold(0, |b, k| b | (codes[32 * k + j] >> 2) << k);
            }
        }
    }
}

/// `Σ code · q` over one block.
#[inline(always)]
fn dot(block: &Block, q: &[i8; QK]) -> i32 {
    let mut sum = 0;
    for (k, q) in q.as_chunks::<32>().0.iter().enumerate() {
        let low = &block.low.as_chunks::<32>().0[k % 2];
        for j in 0..32 {
            let code = (low[j] >> (k / 2 * 2)) & 3 | ((block.high[j] >> k) & 1) << 2;
            sum += i32::from(code) * i32::from(q[j]);
        }
    }
    sum
}

/// [`dot`] with `vpmaddubsw`, which the plain loop does not become. No
/// partial sum passes `8 · 2 · 7 · 128`, so 16 bits hold them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_avx2(block: &Block, q: &[i8; QK]) -> i32 {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;
    // SAFETY: 32 bytes each: the halves of `low`, and `high`.
    let (low, high) = unsafe {
        let low = block.low.as_ptr();
        ([_mm256_loadu_si256(low.cast()), _mm256_loadu_si256(low.add(32).cast())], _mm256_loadu_si256(block.high.as_ptr().cast()))
    };
    let part = |k: usize, low: __m256i, bit: __m256i| {
        // SAFETY: 32 of the 256 values, `k` below 8.
        let q = unsafe { _mm256_loadu_si256(q.as_ptr().add(32 * k).cast()) };
        let code = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi8(3)), _mm256_and_si256(bit, _mm256_set1_epi8(4)));
        _mm256_maddubs_epi16(code, q)
    };
    let sum = [
        part(0, low[0], _mm256_slli_epi16::<2>(high)),
        part(1, low[1], _mm256_slli_epi16::<1>(high)),
        part(2, _mm256_srli_epi16::<2>(low[0]), high),
        part(3, _mm256_srli_epi16::<2>(low[1]), _mm256_srli_epi16::<1>(high)),
        part(4, _mm256_srli_epi16::<4>(low[0]), _mm256_srli_epi16::<2>(high)),
        part(5, _mm256_srli_epi16::<4>(low[1]), _mm256_srli_epi16::<3>(high)),
        part(6, _mm256_srli_epi16::<6>(low[0]), _mm256_srli_epi16::<4>(high)),
        part(7, _mm256_srli_epi16::<6>(low[1]), _mm256_srli_epi16::<5>(high)),
    ]
    .into_iter()
    .fold(_mm256_setzero_si256(), |a, b| _mm256_add_epi16(a, b));
    let sum = _mm256_madd_epi16(sum, _mm256_set1_epi16(1));
    let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
    _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum)))
}

/// One activation row: its blocks, their scales `d`, and `mid`, what the
/// codes' offset of [`MID`] adds to each block.
#[derive(Clone, Copy)]
struct Row<'a> {
    q: &'a [i8],
    d: &'a [f32],
    mid: &'a [f32],
}

/// The products of consecutive output rows with `x`.
#[inline(always)]
#[allow(clippy::cast_precision_loss)]
fn rows(blocks: &[Block], scales: &[f32], x: Row<'_>, y: &mut [f32], dot: impl Fn(&Block, &[i8; QK]) -> i32) {
    let nb = x.d.len();
    let q = x.q.as_chunks::<QK>().0;
    for ((blocks, scales), y) in blocks.chunks_exact(nb).zip(scales.chunks_exact(nb)).zip(y) {
        *y = (0..nb).map(|b| scales[b] * x.d[b].mul_add(dot(&blocks[b], &q[b]) as f32, -x.mid[b])).sum();
    }
}

crate::flex::elementwise::simd! {
    fn plain(blocks: &[Block], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
        rows(blocks, scales, x, y, dot);
    }
}

/// [`rows`] with the widest [`dot`] this CPU has.
fn products(blocks: &[Block], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(blocks: &[Block], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
            rows(blocks, scales, x, y, |l, q| dot_avx2(l, q));
        }
        // SAFETY: the features were detected above.
        return unsafe { wide(blocks, scales, x, y) };
    }
    plain(blocks, scales, x, y);
}

impl Coarse {
    fn of(w: &KQuantWeight) -> Self {
        use rayon::prelude::*;
        // Rows between two looks at whether the tune this is for is wanted.
        const LOOK: usize = 8192;
        let nb = w.inp / QK;
        let mut blocks = vec![Block { low: [0; QK / 4], high: [0; QK / 8] }; w.out * nb];
        let mut scales = vec![0f32; w.out * nb];
        for ((b, s), src) in blocks.chunks_mut(nb * LOOK).zip(scales.chunks_mut(nb * LOOK)).zip(w.raw().chunks(w.row_bytes() * LOOK)) {
            crate::init::checkpoint();
            b.par_chunks_mut(nb).zip(s.par_chunks_mut(nb)).zip(src.par_chunks(w.row_bytes())).for_each(|((b, s), src)| {
                encode(&crate::gguf::dequantize(w.kind.ggml(), src).expect("whole blocks"), b, s);
            });
        }
        Self { nb, blocks, scales }
    }

    /// `x [m, inp]` times this → `[m, out]`.
    #[allow(clippy::cast_precision_loss)]
    fn matmul(&self, x: &[f32], m: usize) -> Vec<f32> {
        let (nb, inp, out) = (self.nb, self.nb * QK, self.scales.len() / self.nb);
        // The k-quants' activation blocks, whichever of them it is.
        let a = Acts::quantize(Kind::Q4K, x, m, inp);
        let mid: Vec<f32> = a.bsums.chunks_exact(16).zip(&a.d).map(|(s, d)| MID * d * s.iter().sum::<i32>() as f32).collect();
        let mut y = vec![0f32; m * out];
        let to = y.as_mut_ptr() as usize;
        let threads = rayon::current_num_threads();
        let shape = crate::flex::grain::Shape { out, bytes: self.blocks.len() * size_of::<Block>(), rows: m };
        crate::flex::grain::raced(shape, threads, |each| {
            let chunk = out.div_ceil(each * threads).next_multiple_of(ROWS);
            crate::flex::team::each(out.div_ceil(chunk), |t| {
                let (o, n) = (t * chunk, chunk.min(out - t * chunk));
                let weights = o * nb..(o + n) * nb;
                for r in 0..m {
                    // SAFETY: tasks own disjoint output rows of `y`, which
                    // outlives the loop.
                    let y = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add(r * out + o), n) };
                    let b = r * nb..(r + 1) * nb;
                    let x = Row { q: &a.qs[r * inp..(r + 1) * inp], d: &a.d[b.clone()], mid: &mid[b] };
                    products(&self.blocks[weights.clone()], &self.scales[weights.clone()], x, y);
                }
            });
        });
        y
    }
}

/// `f` of each [`SPAN`] of `y`, in order.
fn spans<R: Send + Sync>(y: &[f32], f: impl Fn(&[f32]) -> R + Sync) -> impl Iterator<Item = R> {
    let out: Vec<OnceLock<R>> = (0..y.len().div_ceil(SPAN)).map(|_| OnceLock::new()).collect();
    crate::flex::team::each(out.len(), |t| {
        let _ = out[t].set(f(&y[t * SPAN..y.len().min((t + 1) * SPAN)]));
    });
    out.into_iter().filter_map(OnceLock::into_inner)
}

crate::flex::elementwise::simd! {
    /// Widens `lo..=hi` to the values of `y`.
    fn range(y: &[f32], lo: &mut f32, hi: &mut f32) {
        let (mut l, mut h) = ([*lo; 16], [*hi; 16]);
        let (whole, rest) = y.as_chunks::<16>();
        for c in whole {
            for i in 0..16 {
                l[i] = if c[i] < l[i] { c[i] } else { l[i] };
                h[i] = if c[i] > h[i] { c[i] } else { h[i] };
            }
        }
        *lo = l.iter().chain(rest).copied().fold(*lo, f32::min);
        *hi = h.iter().chain(rest).copied().fold(*hi, f32::max);
    }
}

/// The value at least `k` of `y` reach, and as few more as [`BINS`] steps
/// can tell apart.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
fn threshold(y: &[f32], k: usize) -> f32 {
    let none = (f32::INFINITY, f32::NEG_INFINITY);
    let ranges = spans(y, |y| {
        let (mut lo, mut hi) = none;
        range(y, &mut lo, &mut hi);
        (lo, hi)
    });
    let (lo, hi) = ranges.fold(none, |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if y.len() <= k || hi <= lo {
        return f32::NEG_INFINITY;
    }
    let step = (hi - lo) / BINS as f32;
    let mut counts = [0u32; BINS + 1];
    let parts = spans(y, |y| {
        let mut counts = [0u32; BINS + 1];
        for &v in y {
            counts[(((hi - v) / step) as usize).min(BINS)] += 1;
        }
        counts
    });
    parts.for_each(|part| counts.iter_mut().zip(part).for_each(|(a, b)| *a += b));
    let mut seen = 0;
    for (i, &c) in counts.iter().enumerate() {
        seen += c as usize;
        if seen >= k {
            // Half a step of slack for the rounding of the division.
            return step.mul_add(-(i as f32 + 1.5), hi);
        }
    }
    f32::NEG_INFINITY
}

/// The places of the values of `y` that reach [`threshold`], in order.
fn best(y: &[f32], k: usize) -> Vec<usize> {
    let from = threshold(y, k);
    let found = spans(y, |y| y.iter().enumerate().filter(|&(_, &v)| v >= from).map(|(i, _)| i).collect::<Vec<_>>());
    found.enumerate().flat_map(|(t, at)| at.into_iter().map(move |i| t * SPAN + i)).collect()
}

impl Site {
    /// The blocks and their 3-bit copy, made on the first call; `None` where
    /// this site does not run natively on the host or has nothing to save.
    fn coarse(&self) -> Option<(&KQuantWeight, Arc<Coarse>)> {
        let w = self.host_native().filter(|w| saves(w))?;
        let slot = || self.coarse.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let kept = slot().clone();
        // Made outside the lock, as [`Site::materialized`] is and why.
        let c = kept.unwrap_or_else(|| {
            let c = Arc::new(Coarse::of(w));
            let mut slot = slot();
            if self.is_native() { Arc::clone(slot.get_or_insert(c)) } else { c }
        });
        Some((w, c))
    }

    /// Free the copy; the next [`Self::coarse`] makes it again.
    pub(super) fn release_coarse(&self) {
        *self.coarse.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// Is there a first pass for `w`, and are there rows it can leave out?
fn saves(w: &KQuantWeight) -> bool {
    w.inp.is_multiple_of(QK) && w.out > crate::flex::head::head_k()
}

/// Would [`head`] run the output layer of `p` in two passes?
pub(crate) fn fits(p: &Param<Tensor<2>>) -> bool {
    site(&p.id).is_some_and(|s| s.host_native().is_some_and(saves))
}

/// Free the copy [`head`] made of `p`: for a graph that has settled on one
/// pass. Not between two arms of a race, which would time its making.
pub(crate) fn release(p: &Param<Tensor<2>>) {
    if let Some(s) = site(&p.id) {
        s.release_coarse();
    }
}

/// Is a copy of `p` held?
#[cfg(test)]
pub(crate) fn held(p: &Param<Tensor<2>>) -> bool {
    site(&p.id).is_some_and(|s| s.coarse.lock().is_ok_and(|c| c.is_some()))
}

/// The output layer `p` of `rows [n, hidden]` in two passes; `None` where it
/// cannot be.
pub(crate) fn head(p: &Param<Tensor<2>>, rows: &Tensor<2>) -> Option<Tensor<2>> {
    let s = site(&p.id)?;
    let (w, coarse) = s.coarse()?;
    let _s = crate::prof::scope("kq.two_pass_head");
    let ([n, _], device) = (rows.dims(), rows.device());
    let x = rows.clone().into_data().convert::<f32>().try_into_vec::<f32>().ok()?;
    let mut y = coarse.matmul(&x, n);
    for (x, y) in x.chunks_exact(w.inp).zip(y.chunks_exact_mut(w.out)) {
        refine(w, x, y);
    }
    Some(Tensor::from_data(TensorData::new(y, [n, w.out]), (&device, crate::backend::float_dtype(&device))))
}

/// The best rows of `y` again, from `w`.
fn refine(w: &KQuantWeight, x: &[f32], y: &mut [f32]) {
    let best = best(y, crate::flex::head::head_k());
    let a = &Acts::of(w.kind, x, 1, w.inp);
    let to = y.as_mut_ptr() as usize;
    crate::flex::team::each(best.len().div_ceil(ROWS), |t| {
        for &o in best.iter().skip(t * ROWS).take(ROWS) {
            // SAFETY: `best` names each row of `y` once; `y` outlives the loop.
            simd::some(w, a, o, 1, &mut |_, o, v| unsafe { *(to as *mut f32).add(o) = v });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::tests::blocks;
    use super::*;

    fn wave(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32).mul_add(0.7, seed) * 1.3).sin() * (1.0 + (i % 7) as f32)).collect()
    }

    /// The kernel is the sum its codes and scales stand for, and the codes
    /// are as close as 3 bits come (14 dB for normally distributed values).
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn three_bits_are_what_they_say() {
        let (out, inp, m) = (40, 512, 3);
        let w = KQuantWeight::new(Kind::Q6K, out, inp, blocks(Kind::Q6K, out, inp)).unwrap();
        let c = Coarse::of(&w);
        let exact = w.dequantize_out_in();
        let at = |o: usize, i: usize| {
            let (b, i) = (o * 2 + i / QK, i % QK);
            let code = c.blocks[b].low[i % 64] >> (i / 64 * 2) & 3 | (c.blocks[b].high[i % 32] >> (i / 32) & 1) << 2;
            c.scales[b] * (f32::from(code) - MID)
        };
        let coarse: Vec<f32> = (0..out * inp).map(|k| at(k / inp, k % inp)).collect();
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v * v).sum::<f32>().sqrt();
        let off = norm(&mut coarse.iter().zip(&exact).map(|(a, b)| a - b)) / norm(&mut exact.iter().copied());
        assert!(off < 0.25, "{off}");
        let x = wave(m * inp, 0.4);
        let got = c.matmul(&x, m);
        for (r, x) in x.chunks_exact(inp).enumerate() {
            for (o, w) in coarse.chunks_exact(inp).enumerate() {
                let want: f32 = w.iter().zip(x).map(|(w, x)| w * x).sum();
                let size = norm(&mut w.iter().copied()) * norm(&mut x.iter().copied());
                assert!((got[r * out + o] - want).abs() < 2e-3 * size, "{r},{o}: {} is not {want}", got[r * out + o]);
            }
        }
        assert_eq!(Coarse::of(&KQuantWeight::new(Kind::Q80, 1, QK, vec![0; 272]).unwrap()).scales, [0.0], "zeros");
    }

    /// Every kernel is the same sum, at the largest activations too.
    #[test]
    fn the_kernels_agree() {
        let w = KQuantWeight::new(Kind::Q6K, 9, 2 * QK, blocks(Kind::Q6K, 9, 2 * QK)).unwrap();
        let mut c = Coarse::of(&w);
        c.blocks[0] = Block { low: [255; 64], high: [255; 32] };
        for x in [wave(2 * QK, 0.2), vec![1.0; 2 * QK], vec![-1.0; 2 * QK]] {
            let a = Acts::quantize(Kind::Q4K, &x, 1, 2 * QK);
            let x = Row { q: &a.qs[..2 * QK], d: &a.d[..2], mid: &[0.25, -3.0] };
            let (mut got, mut want, mut wide) = ([0f32; 9], [0f32; 9], [0f32; 9]);
            products(&c.blocks, &c.scales, x, &mut got);
            plain(&c.blocks, &c.scales, x, &mut wide);
            rows(&c.blocks, &c.scales, x, &mut want, dot);
            assert_eq!(got, want);
            assert_eq!(wide, want);
        }
    }

    /// Speed of the two passes against the file's blocks:
    /// `cargo test --release --lib coarse_hot -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement"]
    #[allow(clippy::cast_precision_loss)]
    fn coarse_hot() {
        let (out, inp) = (151_936, 1536);
        let w = KQuantWeight::new(Kind::Q6K, out, inp, blocks(Kind::Q6K, out, inp)).unwrap();
        let x = wave(inp, 0.4);
        let best = |f: &mut dyn FnMut()| (0..40).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).fold(f64::INFINITY, f64::min);
        for threads in [1, 8] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let t = std::time::Instant::now();
                let c = Coarse::of(&w);
                let made = t.elapsed().as_secs_f64() * 1e3;
                crate::flex::team::scoped(|| {
                    let mut y = Vec::new();
                    let (one, first) = (best(&mut || drop(w.matmul(&x, 1))), best(&mut || y = c.matmul(&x, 1)));
                    let second = best(&mut || refine(&w, &x, &mut y.clone()));
                    println!("{threads} threads: copy made in {made:.0} ms, one pass {one:.2} ms, first {first:.2}, second {second:.2}");
                });
            });
        }
    }

    #[test]
    fn the_threshold_leaves_k_and_few_more() {
        let y = wave(50_000, 1.0);
        let n = y.iter().filter(|&&v| v >= threshold(&y, 1000)).count();
        assert!((1000..1200).contains(&n), "{n}");
        let from = threshold(&y, 1000);
        assert_eq!(best(&y, 1000), (0..y.len()).filter(|&i| y[i] >= from).collect::<Vec<_>>());
        assert_eq!(threshold(&[1.0; 9], 3), f32::NEG_INFINITY);
        assert_eq!(threshold(&[1.0, 2.0], 3), f32::NEG_INFINITY);
    }

    /// The best logits are the bits of the one-pass layer; the rest are near.
    #[test]
    fn the_best_rows_are_the_files() {
        let device = crate::backend::cpu_device();
        let (out, inp) = (6000, 512);
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4] {
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).unwrap();
            let x = [wave(inp, 0.1), wave(inp, 5.0)].concat();
            let want = [w.matmul(&x[..inp], 1), w.matmul(&x[inp..], 1)].concat();
            let p = super::super::param(w, &device, "test-coarse");
            assert!(fits(&p) && !held(&p));
            let rows = Tensor::<2>::from_data(TensorData::new(x, [2, inp]), &device);
            let got = head(&p, &rows).unwrap().into_data().try_into_vec::<f32>().unwrap();
            for (got, want) in got.chunks(out).zip(want.chunks(out)) {
                let mut order: Vec<usize> = (0..out).collect();
                order.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
                assert!(order[..100].iter().all(|&i| got[i].to_bits() == want[i].to_bits()), "{kind:?}: the best rows");
                let rms = |v: &mut dyn Iterator<Item = f32>| (v.map(|v| v * v).sum::<f32>() / out as f32).sqrt();
                let off = rms(&mut got.iter().zip(want).map(|(a, b)| a - b)) / rms(&mut want.iter().copied());
                assert!(off < 0.25, "{kind:?}: off by {off}");
            }
            assert!(held(&p));
            release(&p);
            assert!(!held(&p), "{kind:?}: freed");
            let again = head(&p, &rows).unwrap().into_data().try_into_vec::<f32>().unwrap();
            assert_eq!(again, got, "{kind:?}: made again when asked for");
            site(&p.id).unwrap().set_mode(super::super::Q8);
            assert!(!held(&p), "{kind:?}: nothing reads it beside other blocks");
        }
        let w = KQuantWeight::new(Kind::Q6K, 32, inp, blocks(Kind::Q6K, 32, inp)).unwrap();
        assert!(!fits(&super::super::param(w, &device, "test-coarse")), "nothing to save");
    }
}
