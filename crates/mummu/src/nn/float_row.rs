//! One row times a float matrix on the host, shared by the step's team.
//!
//! What stays a float on the host is small beside the quantized products (a
//! router, a head's mix), but a decode step reads it from memory like they
//! are read, and the general matmul does so on one thread while the team
//! spins: `OLMoE`'s sixteen routers of 512 KB took 0.6 ms of a 20 ms token.

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Flex, backend_extension};
use burn::tensor::{DType, Tensor};

use crate::flex::elementwise::simd;

/// Fewest weights worth it: below, the general product is as good.
const MIN: usize = 1 << 16;
/// Parts of the sum over the inputs, where a part streams whole rows. The
/// count is fixed, so the threads there are change no bit.
const PARTS: usize = 16;

/// `x [1, in] · w [in, out]`, `None` where the general product must run: not
/// one f32 row on the host, a small matrix, or one that is not stored dense.
pub(super) fn product(x: &Tensor<2>, w: &Tensor<2>) -> Option<Tensor<2>> {
    let [inp, out] = w.dims();
    if x.dims() != [1, inp] || inp * out < MIN || x.dtype() != DType::F32 || w.dtype() != DType::F32 || !crate::backend::is_flex(&x.device()) || !crate::backend::is_flex(&w.device()) {
        return None;
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FloatRowOps>::float_row(x.clone().into_dispatch(), w.clone().into_dispatch()));
    // An empty answer: the matrix is a view the kernels do not read.
    (y.dims() == [1, out]).then_some(y)
}

#[backend_extension(Flex)]
/// [`product`] over the host tensors' own buffers (the weights are shared
/// with their param, so taking their data would copy them).
pub trait FloatRowOps: Backend {
    /// The product, or `[1, 0]` for weights that are not stored dense.
    fn float_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl FloatRowOps for Flex {
    fn float_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        let x = x.to_contiguous();
        let xs = x.as_slice::<f32>().expect("contiguous f32");
        let [inp, out]: [usize; 2] = w.layout().shape().dims();
        let strides = w.layout().strides().iter().map(|&s| usize::try_from(s).ok()).collect::<Option<Vec<_>>>();
        let ws = w.storage::<f32>().get(w.layout().start_offset()..).and_then(|s| s.get(..inp * out));
        let y = match (strides.as_deref(), ws) {
            (Some(&[1, s]), Some(ws)) if s == inp => by_output(xs, ws),
            (Some(&[s, 1]), Some(ws)) if s == out => by_input(xs, ws, out),
            _ => Vec::new(),
        };
        let n = y.len();
        burn_flex::FlexTensor::from_data(burn::tensor::TensorData::new(y, [1, n]))
    }
}

/// Runs `f(0..tasks)` on the open team, else here: the bits are the same.
fn each(tasks: usize, f: impl Fn(usize) + Sync) {
    if crate::flex::team::open() { crate::flex::team::each(tasks, f) } else { (0..tasks).for_each(f) }
}

/// `w` holds one output's weights after another's.
fn by_output(x: &[f32], w: &[f32]) -> Vec<f32> {
    let out = w.len() / x.len();
    let mut y = vec![0f32; out];
    let per = out.div_ceil(PARTS);
    let yp = y.as_mut_ptr() as usize;
    each(out.div_ceil(per), |t| {
        let at = t * per;
        let n = per.min(out - at);
        // SAFETY: tasks own disjoint outputs of `y`, which outlives the loop.
        let y = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(at), n) };
        dots(x, &w[at * x.len()..][..n * x.len()], y);
    });
    y
}

/// `w` holds one input's weights after another's.
fn by_input(x: &[f32], w: &[f32], out: usize) -> Vec<f32> {
    let per = x.len().div_ceil(PARTS);
    let parts = x.len().div_ceil(per);
    let mut sums = vec![0f32; parts * out];
    let sp = sums.as_mut_ptr() as usize;
    each(parts, |t| {
        let at = t * per;
        let n = per.min(x.len() - at);
        // SAFETY: tasks own disjoint parts of `sums`, which outlives the loop.
        let sum = unsafe { std::slice::from_raw_parts_mut((sp as *mut f32).add(t * out), out) };
        axpys(&x[at..][..n], &w[at * out..][..n * out], sum);
    });
    let (y, rest) = sums.split_at_mut(out);
    for part in rest.chunks_exact(out) {
        y.iter_mut().zip(part).for_each(|(y, p)| *y += p);
    }
    sums.truncate(out);
    sums
}

simd! {
    /// `y[o] = x · w[o]`.
    pub(super) fn dots(x: &[f32], w: &[f32], y: &mut [f32]) {
        const L: usize = 64;
        for (y, w) in y.iter_mut().zip(w.chunks_exact(x.len())) {
            let mut acc = [0f32; L];
            let (xs, ws) = (x.chunks_exact(L), w.chunks_exact(L));
            let tail: f32 = xs.remainder().iter().zip(ws.remainder()).map(|(a, b)| a * b).sum();
            for (a, b) in xs.zip(ws) {
                for i in 0..L {
                    acc[i] = a[i].mul_add(b[i], acc[i]);
                }
            }
            *y = acc.iter().sum::<f32>() + tail;
        }
    }
}

/// `x · w`, `w` one row of f16 or, `brain`, bf16 as stored: read, made f32
/// and multiplied in registers. `None` without a kernel for this processor.
pub(super) fn half_dot(x: &[f32], w: &[u8], brain: bool) -> Option<f32> {
    assert_eq!(w.len(), 2 * x.len(), "a row's length");
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
            // SAFETY: just detected; the lengths agree.
            return Some(unsafe { if brain { half_dot_avx512::<true>(x, w) } else { half_dot_avx512::<false>(x, w) } });
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("f16c") {
            // SAFETY: as above.
            return Some(unsafe { if brain { half_dot_avx2::<true>(x, w) } else { half_dot_avx2::<false>(x, w) } });
        }
        None
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is in every aarch64; the lengths agree.
    return Some(unsafe { if brain { half_dot_neon::<true>(x, w) } else { half_dot_neon::<false>(x, w) } });
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = brain;
        None
    }
}

/// The values from `at` on, which fill no register.
fn half_tail(x: &[f32], w: &[u8], at: usize, brain: bool) -> f32 {
    let one = |b: &[u8; 2]| if brain { half::bf16::from_le_bytes(*b).to_f32() } else { half::f16::from_le_bytes(*b).to_f32() };
    x[at..].iter().zip(w[2 * at..].as_chunks::<2>().0).map(|(x, w)| x * one(w)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn half_dot_avx512<const BRAIN: bool>(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let whole = x.len() / 64 * 64;
    let mut s = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i < whole {
        #[allow(clippy::needless_range_loop)]
        for j in 0..4 {
            // SAFETY: values `i + 16j..` and sixteen on are inside both.
            unsafe {
                let h = _mm256_loadu_si256(w.as_ptr().add(2 * (i + 16 * j)).cast());
                let v = if BRAIN { _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h))) } else { _mm512_cvtph_ps(h) };
                s[j] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x.as_ptr().add(i + 16 * j)), s[j]);
            }
        }
        i += 64;
    }
    _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3]))) + half_tail(x, w, whole, BRAIN)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn half_dot_avx2<const BRAIN: bool>(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let whole = x.len() / 64 * 64;
    let mut s = [_mm256_setzero_ps(); 8];
    let mut i = 0;
    while i < whole {
        #[allow(clippy::needless_range_loop)]
        for j in 0..8 {
            // SAFETY: values `i + 8j..` and eight on are inside both.
            unsafe {
                let h = _mm_loadu_si128(w.as_ptr().add(2 * (i + 8 * j)).cast());
                let v = if BRAIN { _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h))) } else { _mm256_cvtph_ps(h) };
                s[j] = _mm256_fmadd_ps(v, _mm256_loadu_ps(x.as_ptr().add(i + 8 * j)), s[j]);
            }
        }
        i += 64;
    }
    let mut all = [0f32; 8];
    let sum = s.into_iter().reduce(|a, b| _mm256_add_ps(a, b)).expect("eight");
    // SAFETY: eight floats.
    unsafe { _mm256_storeu_ps(all.as_mut_ptr(), sum) };
    all.iter().sum::<f32>() + half_tail(x, w, whole, BRAIN)
}

#[cfg(target_arch = "aarch64")]
unsafe fn half_dot_neon<const BRAIN: bool>(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    let whole = x.len() / 32 * 32;
    // SAFETY: every load is of values `i..i + 32`, inside both; `fcvtl` from
    // half to single is in every aarch64 and reads registers alone.
    unsafe {
        let mut s = [vdupq_n_f32(0.0); 8];
        let mut i = 0;
        while i < whole {
            #[allow(clippy::needless_range_loop)]
            for j in 0..4 {
                let h = vld1q_u16(w.as_ptr().add(2 * (i + 8 * j)).cast());
                let (a, b): (float32x4_t, float32x4_t);
                if BRAIN {
                    a = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
                    b = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h));
                } else {
                    std::arch::asm!("fcvtl {a:v}.4s, {h:v}.4h", "fcvtl2 {b:v}.4s, {h:v}.8h", h = in(vreg) h, a = out(vreg) a, b = lateout(vreg) b, options(pure, nomem, nostack));
                }
                s[2 * j] = vfmaq_f32(s[2 * j], a, vld1q_f32(x.as_ptr().add(i + 8 * j)));
                s[2 * j + 1] = vfmaq_f32(s[2 * j + 1], b, vld1q_f32(x.as_ptr().add(i + 8 * j + 4)));
            }
            i += 32;
        }
        let sum = s.into_iter().reduce(|a, b| vaddq_f32(a, b)).expect("eight");
        vaddvq_f32(sum) + half_tail(x, w, whole, BRAIN)
    }
}

simd! {
    /// `sum += Σ x[i] · w[i]`, four inputs to a pass over the sum.
    fn axpys(x: &[f32], w: &[f32], sum: &mut [f32]) {
        let out = sum.len();
        for (x, w) in x.chunks(4).zip(w.chunks(4 * out)) {
            if let &[a, b, c, d] = x {
                let (w0, w) = w.split_at(out);
                let (w1, w) = w.split_at(out);
                let (w2, w3) = w.split_at(out);
                for i in 0..out {
                    sum[i] = d.mul_add(w3[i], c.mul_add(w2[i], b.mul_add(w1[i], a.mul_add(w0[i], sum[i]))));
                }
            } else {
                for (&x, w) in x.iter().zip(w.chunks_exact(out)) {
                    sum.iter_mut().zip(w).for_each(|(s, &w)| *s = x.mul_add(w, *s));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// A row in f16 or bf16 as the same numbers in f64, whatever its length.
    #[test]
    fn half_rows_are_their_numbers() {
        for n in [0, 1, 31, 32, 33, 64, 200, 1024, 2561] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
            let v: Vec<f32> = (0..n).map(|i| ((i * 71 % 997) as f32 - 498.0) / 7e4).collect();
            for brain in [false, true] {
                let (raw, kept): (Vec<[u8; 2]>, Vec<f32>) = v.iter().map(|&v| if brain { let h = half::bf16::from_f32(v); (h.to_le_bytes(), h.to_f32()) } else { let h = half::f16::from_f32(v); (h.to_le_bytes(), h.to_f32()) }).unzip();
                let want: f64 = x.iter().zip(&kept).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                let Some(got) = half_dot(&x, &raw.concat(), brain) else { return };
                assert!((f64::from(got) - want).abs() < 1e-5, "{n} values, brain {brain}: {got} for {want}");
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("f16c") {
                    // The narrower kernel too, whichever was picked.
                    let raw = raw.concat();
                    // SAFETY: just detected; the lengths agree.
                    let got = unsafe { if brain { half_dot_avx2::<true>(&x, &raw) } else { half_dot_avx2::<false>(&x, &raw) } };
                    assert!((f64::from(got) - want).abs() < 1e-5, "{n} values, brain {brain}, avx2: {got} for {want}");
                }
            }
        }
    }

    /// The general product's values, in either layout and at uneven sizes,
    /// and the same bits on a team as alone.
    #[test]
    fn one_row_is_the_general_product() {
        let d = crate::backend::cpu_device();
        let data = |n: usize, k: usize| (0..n).map(|i| ((i * k % 1009) as f32 - 504.0) / 300.0).collect::<Vec<_>>();
        let flat = |t: Tensor<2>| t.into_data().try_into_vec::<f32>().unwrap();
        for (inp, out) in [(2048, 64), (2050, 37), (1000, 333), (70_000, 1)] {
            let x = Tensor::<2>::from_data(TensorData::new(data(inp, 37), [1, inp]), &d);
            let rows = Tensor::<2>::from_data(TensorData::new(data(inp * out, 101), [inp, out]), &d);
            let turned = Tensor::<2>::from_data(TensorData::new(data(inp * out, 101), [out, inp]), &d).swap_dims(0, 1);
            for w in [rows, turned] {
                let want = flat(x.clone().matmul(w.clone()));
                let got = flat(product(&x, &w).expect("a dense matrix"));
                let top = want.iter().fold(1f32, |a, b| a.max(b.abs()));
                assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-4 * top), "{inp} x {out}");
                let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                let teamed = pool.install(|| crate::flex::team::scoped(|| flat(product(&x, &w).unwrap())));
                assert_eq!(teamed, got, "{inp} x {out} on a team");
            }
        }
        // Not one row, or too small.
        let two = Tensor::<2>::zeros([2, 2048], &d);
        let w = Tensor::<2>::zeros([2048, 64], &d);
        assert!(product(&two, &w).is_none());
        assert!(product(&two.narrow(0, 0, 1), &w.narrow(1, 0, 8)).is_none());
    }
}
