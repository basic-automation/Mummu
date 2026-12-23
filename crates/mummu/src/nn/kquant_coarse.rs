//! The output layer in two passes: every row at 4 bits, then the rows that
//! can matter again from the file's own blocks.
//!
//! A decode step reads the whole output layer, usually the widest blocks of
//! the file, to find a few candidate tokens. A 4-bit copy of it finds the
//! same candidates with two thirds of the bytes; the best
//! [`crate::flex::head::head_k`] rows and all that tie with them are then
//! computed as the file defines them, so their logits are the bits of the
//! one-pass layer. The rest keep their 4-bit values: they only add to the
//! sum of a full softmax. Whether that is worth the copy is auto's to judge
//! and race ([`crate::flex::switches::coarse_head_knob`]).

use super::group::Shared;
use super::{KQuantWeight, Kind, Param, QK, Site, Tensor, TensorData, simd, site};

/// Rows of the second pass per task.
const ROWS: usize = 16;
/// Steps the logits between the smallest and the largest are counted in.
const BINS: usize = 4096;

impl KQuantWeight {
    /// This weight in 4-bit blocks; `None` where that saves nothing.
    fn coarse(&self) -> Option<Self> {
        use rayon::prelude::*;
        let bits = |k: Kind| k.block_bytes() * QK / k.block();
        if !self.inp.is_multiple_of(QK) || bits(self.kind) <= bits(Kind::Q4K) {
            return None;
        }
        let to = Kind::Q4K.block_bytes();
        let mut bytes = vec![0u8; self.out * self.inp / QK * to];
        bytes.par_chunks_mut(self.inp / QK * to).zip(self.raw().par_chunks(self.row_bytes())).for_each(|(dst, src)| {
            let row = crate::gguf::dequantize(self.kind.ggml(), src).expect("whole blocks");
            for (d, x) in dst.chunks_exact_mut(to).zip(row.chunks_exact(QK)) {
                encode_q4k(x, d);
            }
        });
        Self::new(Kind::Q4K, self.out, self.inp, bytes)
    }
}

/// One `Q4_K` block of `x`: per 32 values a 6-bit scale and minimum over the
/// block's f16 steps, and 4 bits a value.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn encode_q4k(x: &[f32], b: &mut [u8]) {
    const TOP: f32 = 63.0;
    let half = |v: f32| half::f16::from_f32(v);
    let level = |v: f32, step: f32, top: f32| if step > 0.0 { (v / step).round().clamp(0.0, top) as u8 } else { 0 };
    // The range of each 32 values, zero included, as (step, depth below 0).
    let mut range = [(0f32, 0f32); 8];
    for (r, v) in range.iter_mut().zip(x.chunks_exact(32)) {
        let lo = v.iter().copied().fold(0f32, f32::min);
        let hi = v.iter().copied().fold(0f32, f32::max);
        *r = ((hi - lo) / 15.0, -lo);
    }
    let step = half(range.iter().fold(0f32, |m, r| m.max(r.0)) / TOP);
    let depth = half(range.iter().fold(0f32, |m, r| m.max(r.1)) / TOP);
    b[0..2].copy_from_slice(&step.to_bits().to_le_bytes());
    b[2..4].copy_from_slice(&depth.to_bits().to_le_bytes());
    b[4..].fill(0);
    let (step, depth) = (step.to_f32(), depth.to_f32());
    for (i, (r, v)) in range.iter().zip(x.chunks_exact(32)).enumerate() {
        let (s, m) = (level(r.0, step, TOP), level(r.1, depth, TOP));
        // Six bits each: the first four in the low bits of their bytes, the
        // last four split between those bytes' top bits and four more bytes.
        let j = 4 + i % 4;
        if i < 4 {
            b[j] = s;
            b[j + 4] = m;
        } else {
            b[j] |= (s >> 4) << 6;
            b[j + 4] |= (m >> 4) << 6;
            b[j + 8] = (s & 15) | (m & 15) << 4;
        }
        let (s, m) = (step * f32::from(s), depth * f32::from(m));
        for (k, &v) in v.iter().enumerate() {
            b[16 + i / 2 * 32 + k] |= level(v + m, s, 15.0) << (i % 2 * 4);
        }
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
    /// The blocks and their 4-bit copy, made on the first call; `None` where
    /// this site does not run natively on the host or has nothing to save.
    fn coarse(&self) -> Option<(&KQuantWeight, &KQuantWeight)> {
        let w = self.host_native()?;
        Some((w, self.coarse.get_or_init(|| w.coarse()).as_ref()?))
    }
}

/// Would [`head`] run the output layer of `p` in two passes?
pub(crate) fn fits(p: &Param<Tensor<2>>) -> bool {
    site(&p.id).is_some_and(|s| s.host_native().is_some_and(|w| w.kind != Kind::Q4K && w.inp.is_multiple_of(QK)))
}

/// The output layer `p` of `rows [n, hidden]` in two passes; `None` where it
/// cannot be.
pub(crate) fn head(p: &Param<Tensor<2>>, rows: &Tensor<2>) -> Option<Tensor<2>> {
    let s = site(&p.id)?;
    let (w, coarse) = s.coarse()?;
    let _s = crate::prof::scope("kq.coarse_head");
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
    let shared = Shared::new(x);
    let a = shared.of(w);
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

    /// Our 4-bit blocks decode to within half a step of what they encode.
    #[test]
    fn a_block_survives_four_bits() {
        for x in [wave(QK, 0.3), wave(QK, 9.0).iter().map(|v| v.abs() + 1.0).collect(), vec![0f32; QK], wave(QK, 2.0).iter().map(|v| -v.abs()).collect()] {
            let mut b = vec![0u8; 144];
            encode_q4k(&x, &mut b);
            let y = crate::gguf::dequantize(crate::gguf::GgmlType::Q4K, &b).unwrap();
            let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() <= top * 2.0 / 15.0 * 0.6, "{a} became {b}, largest {top}");
            }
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
        for kind in [Kind::Q5K, Kind::Q6K, Kind::Q80] {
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
                assert!(order[..500].iter().all(|&i| got[i].to_bits() == want[i].to_bits()), "{kind:?}: the best rows");
                let rms = |v: &mut dyn Iterator<Item = f32>| (v.map(|v| v * v).sum::<f32>() / out as f32).sqrt();
                let off = rms(&mut got.iter().zip(want).map(|(a, b)| a - b)) / rms(&mut want.iter().copied());
                assert!(off < 0.1, "{kind:?}: off by {off}");
            }
        }
        let w = KQuantWeight::new(Kind::Q4K, 32, inp, blocks(Kind::Q4K, 32, inp)).unwrap();
        assert!(!fits(&super::super::param(w, &device, "test-coarse")), "nothing to save");
    }
}
