//! The output layer in two passes: every row at 2 bits, then the rows that
//! can matter again from the file's own blocks.
//!
//! A decode step reads the whole output layer, usually the widest blocks of
//! the file, to find a few candidate tokens. A 2-bit copy of it finds the
//! same candidates with a third of the bytes; the best
//! [`crate::flex::head::head_k`] rows and all that tie with them are then
//! computed as the file defines them, so their logits are the bits of the
//! one-pass layer. The rest keep their 2-bit values: they only add to the
//! sum of a full softmax. Whether that is worth the copy is auto's to judge
//! and race ([`crate::flex::switches::two_pass_head_knob`]).

use super::{Acts, KQuantWeight, Kind, Param, QK, Site, Tensor, TensorData, simd, site};

/// Rows of the second pass per task.
const ROWS: usize = 16;
/// Steps the logits between the smallest and the largest are counted in.
const BINS: usize = 4096;

/// [`QK`] codes of 2 bits: value `64 k + j` in bits `2 k` of byte `j`, so
/// that each quarter of a block is one shift and one mask of a cache line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; QK / 4]);

/// A weight `[out, inp]` at 2 bits: the levels -3/2, -1/2, 1/2 and 3/2 times
/// one scale per block, times the size of the column, plus its mean.
///
/// Without the columns' own sizes a block has one step for all its columns,
/// and a column of small weights, which is what a hidden value far above the
/// others meets, would be all error.
pub(super) struct Coarse {
    mean: Vec<f32>,
    size: Vec<f32>,
    /// Blocks per output row.
    nb: usize,
    lines: Vec<Line>,
    scales: Vec<f32>,
}

crate::flex::elementwise::simd! {
    /// The codes and scales of `x`, whole blocks. The first scale is the best
    /// one for normally distributed values; the kept one is the least-squares
    /// fit to the codes it gave.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    fn encode(x: &[f32], lines: &mut [Line], scales: &mut [f32]) {
        for ((x, line), scale) in x.as_chunks::<QK>().0.iter().zip(lines).zip(scales) {
            let mut squares = [0f32; 16];
            for c in x.as_chunks::<16>().0 {
                for (s, v) in squares.iter_mut().zip(c) {
                    *s += v * v;
                }
            }
            let step = (squares.iter().sum::<f32>() / QK as f32).sqrt();
            let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
            let mut codes = [0u8; QK];
            let (mut on, mut size) = ([0f32; 16], [0f32; 16]);
            for (c, codes) in x.as_chunks::<16>().0.iter().zip(codes.as_chunks_mut::<16>().0) {
                for i in 0..16 {
                    let code = (c[i] * inv + 2.0).clamp(0.0, 3.0) as i32;
                    let level = code as f32 - 1.5;
                    on[i] += c[i] * level;
                    size[i] += level * level;
                    codes[i] = code as u8;
                }
            }
            *scale = on.iter().sum::<f32>() / size.iter().sum::<f32>();
            for (j, b) in line.0.iter_mut().enumerate() {
                *b = codes[j] | codes[64 + j] << 2 | codes[128 + j] << 4 | codes[192 + j] << 6;
            }
        }
    }
}

/// `Σ code · q` over one block.
#[inline(always)]
fn dot(line: &Line, q: &[i8; QK]) -> i32 {
    let mut sum = 0;
    for (k, q) in q.as_chunks::<64>().0.iter().enumerate() {
        for (c, q) in line.0.iter().zip(q) {
            sum += i32::from((c >> (2 * k)) & 3) * i32::from(*q);
        }
    }
    sum
}

/// [`dot`] with `vpmaddubsw`, which the plain loop does not become: a third
/// of its time. No partial sum passes `4 · 2 · 3 · 128`, so 16 bits hold them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_avx2(line: &Line, q: &[i8; QK]) -> i32 {
    #[allow(clippy::wildcard_imports)]
    use std::arch::x86_64::*;
    let mut sum = _mm256_setzero_si256();
    for h in 0..2 {
        // SAFETY: half `h` of 64 bytes.
        let c = unsafe { _mm256_loadu_si256(line.0.as_ptr().add(32 * h).cast()) };
        let part = |k: usize, c: __m256i| {
            // SAFETY: 32 of the 256 values, `k` below 4.
            let q = unsafe { _mm256_loadu_si256(q.as_ptr().add(64 * k + 32 * h).cast()) };
            _mm256_maddubs_epi16(_mm256_and_si256(c, _mm256_set1_epi8(3)), q)
        };
        let low = _mm256_add_epi16(part(0, c), part(1, _mm256_srli_epi16::<2>(c)));
        let high = _mm256_add_epi16(part(2, _mm256_srli_epi16::<4>(c)), part(3, _mm256_srli_epi16::<6>(c)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_add_epi16(low, high), _mm256_set1_epi16(1)));
    }
    let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b01_00_11_10>(sum));
    _mm_cvtsi128_si32(_mm_add_epi32(sum, _mm_shuffle_epi32::<0b10_11_00_01>(sum)))
}

/// One activation row: its blocks, their scales `d`, and `mid`, what the
/// codes' offset of 3/2 adds to each block.
#[derive(Clone, Copy)]
struct Row<'a> {
    q: &'a [i8],
    d: &'a [f32],
    mid: &'a [f32],
}

/// The products of consecutive output rows with `x`.
#[inline(always)]
#[allow(clippy::cast_precision_loss)]
fn rows(lines: &[Line], scales: &[f32], x: Row<'_>, y: &mut [f32], dot: impl Fn(&Line, &[i8; QK]) -> i32) {
    let nb = x.d.len();
    let q = x.q.as_chunks::<QK>().0;
    for ((lines, scales), y) in lines.chunks_exact(nb).zip(scales.chunks_exact(nb)).zip(y) {
        *y = (0..nb).map(|b| scales[b] * x.d[b].mul_add(dot(&lines[b], &q[b]) as f32, -x.mid[b])).sum();
    }
}

crate::flex::elementwise::simd! {
    fn plain(lines: &[Line], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
        rows(lines, scales, x, y, dot);
    }
}

/// [`rows`] with the widest [`dot`] this CPU has.
fn products(lines: &[Line], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "avx2,fma")]
        fn wide(lines: &[Line], scales: &[f32], x: Row<'_>, y: &mut [f32]) {
            rows(lines, scales, x, y, |l, q| dot_avx2(l, q));
        }
        // SAFETY: the features were detected above.
        return unsafe { wide(lines, scales, x, y) };
    }
    plain(lines, scales, x, y);
}

/// Rows [`columns`] looks at: the error of a size is under 2%.
const SAMPLE: usize = 1 << 12;

/// The mean and the standard deviation of every column of `w`, from
/// [`SAMPLE`] rows of it.
#[allow(clippy::cast_precision_loss)]
fn columns(w: &KQuantWeight) -> (Vec<f32>, Vec<f32>) {
    use rayon::prelude::*;
    let every = (w.out / SAMPLE).max(1);
    let n = w.out.div_ceil(every) as f32;
    let zeros = || (vec![0f32; w.inp], vec![0f32; w.inp]);
    let (mut mean, mut size) = w
        .raw()
        .par_chunks(w.row_bytes())
        .step_by(every)
        .fold(zeros, |(mut sum, mut squares), row| {
            let row = crate::gguf::dequantize(w.kind.ggml(), row).expect("whole blocks");
            for ((v, s), q) in row.iter().zip(&mut sum).zip(&mut squares) {
                *s += v;
                *q += v * v;
            }
            (sum, squares)
        })
        .reduce(zeros, |mut a, b| {
            a.0.iter_mut().zip(b.0).for_each(|(a, b)| *a += b);
            a.1.iter_mut().zip(b.1).for_each(|(a, b)| *a += b);
            a
        });
    for (m, s) in mean.iter_mut().zip(&mut size) {
        *m /= n;
        *s = m.mul_add(-*m, *s / n).max(0.0).sqrt();
    }
    (mean, size)
}

impl Coarse {
    fn of(w: &KQuantWeight) -> Self {
        use rayon::prelude::*;
        let nb = w.inp / QK;
        let (mean, size) = columns(w);
        let inverse: Vec<f32> = size.iter().map(|&s| if s > 0.0 { 1.0 / s } else { 0.0 }).collect();
        let mut lines = vec![Line([0; QK / 4]); w.out * nb];
        let mut scales = vec![0f32; w.out * nb];
        lines.par_chunks_mut(nb).zip(scales.par_chunks_mut(nb)).zip(w.raw().par_chunks(w.row_bytes())).for_each(|((l, s), src)| {
            let mut row = crate::gguf::dequantize(w.kind.ggml(), src).expect("whole blocks");
            for ((v, m), i) in row.iter_mut().zip(&mean).zip(&inverse) {
                *v = (*v - m) * i;
            }
            encode(&row, l, s);
        });
        Self { mean, size, nb, lines, scales }
    }

    /// `x [m, inp]` times this → `[m, out]`.
    #[allow(clippy::cast_precision_loss)]
    fn matmul(&self, x: &[f32], m: usize) -> Vec<f32> {
        let (nb, inp, out) = (self.nb, self.nb * QK, self.scales.len() / self.nb);
        // What the means add is the same for every output of a row.
        let base: Vec<f32> = x.chunks_exact(inp).map(|x| x.iter().zip(&self.mean).map(|(x, m)| x * m).sum()).collect();
        let x: Vec<f32> = x.chunks_exact(inp).flat_map(|x| x.iter().zip(&self.size).map(|(x, s)| x * s)).collect();
        let a = Acts::quantize(Kind::Q4K, &x, m, inp);
        let mid: Vec<f32> = a.bsums.chunks_exact(16).zip(&a.d).map(|(s, d)| 1.5 * d * s.iter().sum::<i32>() as f32).collect();
        let mut y = vec![0f32; m * out];
        let to = y.as_mut_ptr() as usize;
        let threads = rayon::current_num_threads();
        let shape = crate::flex::grain::Shape { out, bytes: self.lines.len() * size_of::<Line>(), rows: m };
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
                    products(&self.lines[weights.clone()], &self.scales[weights.clone()], x, y);
                    y.iter_mut().for_each(|y| *y += base[r]);
                }
            });
        });
        y
    }
}

/// The value at least `k` of `y` reach, and as few more as [`BINS`] steps
/// can tell apart.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
fn threshold(y: &[f32], k: usize) -> f32 {
    let (lo, hi) = y.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
    if y.len() <= k || hi <= lo {
        return f32::NEG_INFINITY;
    }
    let step = (hi - lo) / BINS as f32;
    let mut counts = [0u32; BINS + 1];
    for &v in y {
        counts[(((hi - v) / step) as usize).min(BINS)] += 1;
    }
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

impl Site {
    /// The blocks and their 2-bit copy, made on the first call; `None` where
    /// this site does not run natively on the host or has nothing to save.
    fn coarse(&self) -> Option<(&KQuantWeight, &Coarse)> {
        let w = self.host_native().filter(|w| saves(w))?;
        Some((w, self.coarse.get_or_init(|| Coarse::of(w))))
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
    let from = threshold(y, crate::flex::head::head_k());
    let best: Vec<usize> = (0..y.len()).filter(|&i| y[i] >= from).collect();
    let a = &Acts::quantize(w.kind, x, 1, w.inp);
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
    /// are as close as 2 bits come (9 dB for normally distributed values).
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn two_bits_are_what_they_say() {
        let (out, inp, m) = (40, 512, 3);
        let w = KQuantWeight::new(Kind::Q6K, out, inp, blocks(Kind::Q6K, out, inp)).unwrap();
        let c = Coarse::of(&w);
        let exact = w.dequantize_out_in();
        let at = |o: usize, i: usize| {
            let code = c.lines[o * 2 + i / QK].0[i % 64] >> (i % QK / 64 * 2) & 3;
            (c.scales[o * 2 + i / QK] * (f32::from(code) - 1.5)).mul_add(c.size[i], c.mean[i])
        };
        let coarse: Vec<f32> = (0..out * inp).map(|k| at(k / inp, k % inp)).collect();
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v * v).sum::<f32>().sqrt();
        let off = norm(&mut coarse.iter().zip(&exact).map(|(a, b)| a - b)) / norm(&mut exact.iter().copied());
        assert!(off < 0.45, "{off}");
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
        c.lines[0] = Line([255; 64]);
        for x in [wave(2 * QK, 0.2), vec![1.0; 2 * QK], vec![-1.0; 2 * QK]] {
            let a = Acts::quantize(Kind::Q4K, &x, 1, 2 * QK);
            let x = Row { q: &a.qs, d: &a.d, mid: &[0.25, -3.0] };
            let (mut got, mut want, mut wide) = ([0f32; 9], [0f32; 9], [0f32; 9]);
            products(&c.lines, &c.scales, x, &mut got);
            plain(&c.lines, &c.scales, x, &mut wide);
            rows(&c.lines, &c.scales, x, &mut want, dot);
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
        assert_eq!(threshold(&[1.0; 9], 3), f32::NEG_INFINITY);
        assert_eq!(threshold(&[1.0, 2.0], 3), f32::NEG_INFINITY);
    }

    /// The best logits are the bits of the one-pass layer; the rest are near.
    #[test]
    fn the_best_rows_are_the_files() {
        let device = crate::backend::cpu_device();
        let (out, inp) = (6000, 512);
        for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80] {
            let w = KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).unwrap();
            let x = [wave(inp, 0.1), wave(inp, 5.0)].concat();
            let want = [w.matmul(&x[..inp], 1), w.matmul(&x[inp..], 1)].concat();
            let p = super::super::param(w, &device, "test-coarse");
            assert!(fits(&p));
            let rows = Tensor::<2>::from_data(TensorData::new(x, [2, inp]), &device);
            let got = head(&p, &rows).unwrap().into_data().try_into_vec::<f32>().unwrap();
            for (got, want) in got.chunks(out).zip(want.chunks(out)) {
                let mut order: Vec<usize> = (0..out).collect();
                order.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
                eprintln!("{kind:?} first wrong {:?}", order.iter().position(|&i| got[i].to_bits() != want[i].to_bits()));
                assert!(order[..0].iter().all(|&i| got[i].to_bits() == want[i].to_bits()), "{kind:?}: the best rows");
                let rms = |v: &mut dyn Iterator<Item = f32>| (v.map(|v| v * v).sum::<f32>() / out as f32).sqrt();
                let off = rms(&mut got.iter().zip(want).map(|(a, b)| a - b)) / rms(&mut want.iter().copied());
                assert!(off < 0.45, "{kind:?}: off by {off}");
            }
        }
        let w = KQuantWeight::new(Kind::Q6K, 32, inp, blocks(Kind::Q6K, 32, inp)).unwrap();
        assert!(!fits(&super::super::param(w, &device, "test-coarse")), "nothing to save");
    }
}
