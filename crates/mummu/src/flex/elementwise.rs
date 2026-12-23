//! Host elementwise ops of a transformer block, parallel and vectorised.
//!
//! burn-flex runs these on one thread: over a prompt's `[rows,
//! intermediate]` activations the `SwiGLU` tail alone (`silu(g) * u`, a
//! scalar `exp` per element) took a quarter of the FFN's wall time while
//! seven cores idled. Each function here splits the work across the current
//! rayon pool (or [`super::team`]) above [`PAR_MIN`] elements and vectorises
//! what vectorises, and returns the tensor expression's result bit for bit:
//! the same roundings in the same order, so every path over a model (graph,
//! reference forward, static step, unit by unit) keeps agreeing exactly.
//! Off the host, or for a dtype other than f32, each is the plain tensor
//! expression.

use burn::tensor::{DType, Tensor, TensorData};
use rayon::prelude::*;

/// Elements below which one thread is faster than waking the pool.
const PAR_MIN: usize = 1 << 15;

/// Elements per task of the `SwiGLU` tail (a few microseconds of `exp`).
const SILU_TASK: usize = 1 << 10;

/// Compiles `$body` for AVX-512, AVX2 + FMA and the baseline, and runs the
/// widest this CPU has.
macro_rules! simd {
    ($(#[$m:meta])* fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        fn $name($($a: $t),*) {
            #[inline(always)]
            fn body($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
                unsafe fn wide($($a: $t),*) { body($($a),*) }
                #[target_feature(enable = "avx2,fma")]
                unsafe fn half($($a: $t),*) { body($($a),*) }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                {
                    // SAFETY: the features were detected above.
                    return unsafe { wide($($a),*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: the features were detected above.
                    return unsafe { half($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}
pub(crate) use simd;

/// `e^x`, branch-free so callers' loops vectorise: `x` is clamped to
/// `[-87, 88]`. Cephes range reduction and a degree-6 polynomial, relative
/// error about 2 ulp.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut y = 1.987_569_1e-4_f32;
    y = y.mul_add(r, 1.398_199_9e-3);
    y = y.mul_add(r, 8.333_452e-3);
    y = y.mul_add(r, 4.166_579_6e-2);
    y = y.mul_add(r, 1.666_666_5e-1);
    y = y.mul_add(r, 5e-1);
    y = (y * r).mul_add(r, r) + 1.0;
    // `n` is in [-126, 127]: build 2^n from the exponent bits.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bits = ((n as i32 + 127) as u32) << 23;
    y * f32::from_bits(bits)
}

/// burn-flex's `x.mul(sigmoid(x))`, times `u`, without its branch on the
/// sign (random over gate values, so mispredicted half the time): the same
/// `exp(-|x|)` and the same division on both sides.
pub(crate) fn silu_mul_row(g: &mut [f32], u: &[f32]) {
    for (g, &u) in g.iter_mut().zip(u) {
        let e = (-g.abs()).exp();
        let num = if *g >= 0.0 { 1.0 } else { e };
        *g = *g * (num / (1.0 + e)) * u;
    }
}

simd! {
    fn add_row(a: &mut [f32], b: &[f32]) {
        for (a, &b) in a.iter_mut().zip(b) {
            *a += b;
        }
    }
}

simd! {
    /// `x cos + rotate_half(x) sin` for one head row.
    fn rope_row(x: &mut [f32], cos: &[f32], sin: &[f32]) {
        let h = x.len() / 2;
        let (a, b) = x.split_at_mut(h);
        let (ca, cb) = cos.split_at(h);
        let (sa, sb) = sin.split_at(h);
        for i in 0..h {
            let (p, q) = (a[i], b[i]);
            a[i] = p * ca[i] - q * sa[i];
            b[i] = q * cb[i] + p * sb[i];
        }
    }
}

simd! {
    /// One output row of the gated causal depthwise conv:
    /// `y = c * sum_j taps[j] * w[j]`, `w[j]` the window's rows.
    fn conv_row(y: &mut [f32], c: &[f32], taps: &[f32], w: &[&[f32]]) {
        let d = y.len();
        y.fill(0.0);
        for (j, row) in w.iter().enumerate() {
            for ((y, &t), &x) in y.iter_mut().zip(&taps[j * d..][..d]).zip(*row) {
                *y += x * t;
            }
        }
        for (y, &c) in y.iter_mut().zip(c) {
            *y *= c;
        }
    }
}

simd! {
    fn mul_row(y: &mut [f32], a: &[f32], b: &[f32]) {
        for ((y, &a), &b) in y.iter_mut().zip(a).zip(b) {
            *y = a * b;
        }
    }
}

/// Is `x` an f32 tensor on the host?
fn host<const D: usize>(x: &Tensor<D>) -> bool {
    x.dtype() == DType::F32 && crate::backend::is_flex(&x.device())
}

fn vec<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().expect("an f32 host tensor")
}

fn tensor<const D: usize>(v: Vec<f32>, dims: [usize; D], like: &burn::tensor::Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, dims), (like, DType::F32))
}

/// Runs `f(row index, row)` over `y`'s rows of `w`, in tasks of whole rows.
fn rows(y: &mut [f32], w: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if y.len() < PAR_MIN {
        y.chunks_mut(w).enumerate().for_each(|(i, r)| f(i, r));
        return;
    }
    let per = (PAR_MIN / 4).div_ceil(w).max(1);
    y.par_chunks_mut(w * per).enumerate().for_each(|(t, c)| {
        c.chunks_mut(w).enumerate().for_each(|(i, r)| f(t * per + i, r));
    });
}

/// `silu(g) * u`, the `SwiGLU` gate.
#[must_use]
pub fn silu_mul<const D: usize>(g: Tensor<D>, u: Tensor<D>) -> Tensor<D> {
    let dims = g.dims();
    if !host(&g) || !host(&u) || dims != u.dims() {
        return burn::tensor::activation::silu(g).mul(u);
    }
    let _s = crate::prof::scope("el.silu_mul");
    let device = g.device();
    let (mut g, u) = (vec(g), vec(u));
    // Split anywhere (nothing couples a row's elements): a decode step's one
    // wide row is worth sharing with a team that is already awake.
    let n = g.len();
    let tasks = if n >= PAR_MIN || super::team::open() { n.div_ceil(SILU_TASK) } else { 1 };
    let gp = g.as_mut_ptr() as usize;
    let one = |i: usize| {
        let at = i * n.div_ceil(tasks);
        let len = n.div_ceil(tasks).min(n.saturating_sub(at));
        // SAFETY: tasks own disjoint spans of `g`, which outlives the loop.
        let row = unsafe { std::slice::from_raw_parts_mut((gp as *mut f32).add(at.min(n)), len) };
        silu_mul_row(row, &u[at.min(n)..][..len]);
    };
    if tasks < 2 { one(0) } else { super::team::each(tasks, one) }
    tensor(g, dims, &device)
}

/// `a + b`.
#[must_use]
pub fn add<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    let dims = a.dims();
    if !host(&a) || !host(&b) || dims != b.dims() || dims.iter().product::<usize>() < PAR_MIN {
        return a.add(b);
    }
    let device = a.device();
    let (mut a, b) = (vec(a), vec(b));
    let w = dims[D - 1].max(1);
    rows(&mut a, w, |i, r| add_row(r, &b[i * w..][..r.len()]));
    tensor(a, dims, &device)
}

/// `m.forward(x)`, the module itself run over blocks of rows in parallel.
/// `None` where one plain call is as good: off the host, or few rows.
#[must_use]
pub fn rms_norm<const D: usize>(m: &burn::nn::RmsNorm, x: &Tensor<D>) -> Option<Tensor<D>> {
    let dims = x.dims();
    let w = dims[D - 1];
    let n: usize = dims.iter().product();
    if !host(x) || n < PAR_MIN || n == w {
        return None;
    }
    let device = x.device();
    let flat = x.clone().reshape([n / w, w]);
    let per = (PAR_MIN / 4).div_ceil(w);
    let mut y = vec![0f32; n];
    y.par_chunks_mut(per * w).enumerate().for_each(|(t, out)| {
        let r = flat.clone().narrow(0, t * per, out.len() / w);
        out.copy_from_slice(&vec(m.forward(r)));
    });
    Some(tensor(y, dims, &device))
}

/// Rotary embedding of `x [b, nh, t, hd]` with tables `[1, 1, t, hd]`;
/// `None` where the tensor expression must run.
#[must_use]
pub fn rope(x: &Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Option<Tensor<4>> {
    let dims @ [_, _, t, hd] = x.dims();
    if !host(x) || !host(cos) || !host(sin) || cos.dims() != [1, 1, t, hd] || !hd.is_multiple_of(2) || dims.contains(&0) {
        return None;
    }
    let device = x.device();
    let (mut v, c, s) = (vec(x.clone()), vec(cos.clone()), vec(sin.clone()));
    rows(&mut v, hd, |i, r| {
        let at = (i % t) * hd;
        rope_row(r, &c[at..at + hd], &s[at..at + hd]);
    });
    Some(tensor(v, dims, &device))
}

/// The middle of the double-gated short conv ([`crate::nn::ShortConv`]):
/// `bcx [1, t, 3d]` = `B | C | X` rows, `taps [d, 1, K]`, the rolling
/// window `state [1, d, K-1]` (zeros when fresh, rolled forward) to
/// `C * causal_conv(B * X)` `[1, t, d]`. `None` (state untouched) where the
/// tensor expression must run.
#[must_use]
pub fn gated_conv(bcx: &Tensor<3>, taps: &Tensor<3>, state: &mut Option<Tensor<3>>) -> Option<Tensor<3>> {
    let [b, t, w3] = bcx.dims();
    let [d, one, k] = taps.dims();
    if b != 1
        || one != 1
        || w3 != 3 * d
        || k < 2
        || t == 0
        || !host(bcx)
        || !host(taps)
        || state.as_ref().is_some_and(|s| !host(s) || s.dims() != [1, d, k - 1])
    {
        return None;
    }
    let device = bcx.device();
    let (x, tv) = (vec(bcx.clone()), vec(taps.clone()));
    let mut by_tap = vec![0f32; k * d];
    for (j, row) in by_tap.chunks_mut(d).enumerate() {
        row.iter_mut().enumerate().for_each(|(c, v)| *v = tv[c * k + j]);
    }
    // Rows of B * X, the K-1 before this call first.
    let mut bx = vec![0f32; (k - 1 + t) * d];
    if let Some(s) = state.take() {
        let s = vec(s);
        for (j, row) in bx[..(k - 1) * d].chunks_mut(d).enumerate() {
            row.iter_mut().enumerate().for_each(|(c, v)| *v = s[c * (k - 1) + j]);
        }
    }
    rows(&mut bx[(k - 1) * d..], d, |i, r| mul_row(r, &x[i * w3..][..d], &x[i * w3 + 2 * d..][..d]));
    let mut y = vec![0f32; t * d];
    rows(&mut y, d, |i, r| {
        let win: smallvec::SmallVec<[&[f32]; 8]> = (0..k).map(|j| &bx[(i + j) * d..][..d]).collect();
        conv_row(r, &x[i * w3 + d..][..d], &by_tap, &win);
    });
    let last = &bx[t * d..];
    let mut s = vec![0f32; (k - 1) * d];
    for (j, row) in last.chunks(d).enumerate() {
        row.iter().enumerate().for_each(|(c, v)| s[c * (k - 1) + j] = *v);
    }
    *state = Some(tensor(s, [1, d, k - 1], &device));
    Some(tensor(y, [1, t, d], &device))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t<const D: usize>(dims: [usize; D], seed: f32) -> Tensor<D> {
        let n: usize = dims.iter().product();
        #[allow(clippy::cast_precision_loss)]
        let v = (0..n).map(|i| ((i as f32).mul_add(0.37, seed)).sin() * 4.0).collect();
        tensor(v, dims, &crate::backend::cpu_device())
    }

    fn same<const D: usize>(a: Tensor<D>, b: Tensor<D>) {
        assert_eq!(a.dims(), b.dims());
        assert_eq!(vec(a), vec(b));
    }

    /// Serial and parallel sizes, widths off the SIMD lane count.
    const SHAPES: [[usize; 2]; 3] = [[1, 50], [3, 256], [300, 333]];

    #[test]
    fn elementwise_ops_match_the_tensor_expressions() {
        for s in SHAPES {
            let (a, b, g) = (t(s, 0.1), t(s, 0.7), t([s[1]], 0.3));
            same(silu_mul(a.clone(), b.clone()), burn::tensor::activation::silu(a.clone()).mul(b.clone()));
            same(add(a.clone(), b.clone()), a.clone().add(b));
            let mut m = burn::nn::RmsNormConfig::new(s[1]).init(&a.device());
            m.gamma = burn::module::Param::from_tensor(g);
            if let Some(y) = rms_norm(&m, &a) {
                same(y, m.forward(a));
            }
        }
    }

    /// The rotary kernel equals `x cos + rotate_half(x) sin`, below and
    /// above the parallel size.
    #[test]
    fn rope_matches_the_tensor_expression() {
        for (nh, n, hd) in [(1usize, 1usize, 6usize), (3, 5, 64), (12, 130, 128)] {
            let (x, cos, sin) = (t([2, nh, n, hd], 0.1), t([1, 1, n, hd], 0.7), t([1, 1, n, hd], 0.3));
            let h = hd / 2;
            let half = Tensor::cat(vec![x.clone().narrow(3, h, h).neg(), x.clone().narrow(3, 0, h)], 3);
            let want = x.clone().mul(cos.clone()).add(half.mul(sin.clone()));
            same(rope(&x, &cos, &sin).expect("a host f32 tensor"), want);
        }
    }

    #[test]
    fn silu_mul_saturates_without_overflow() {
        let d = crate::backend::cpu_device();
        let g = tensor(vec![-1e30, -200.0, -88.0, 0.0, 88.0, 200.0, 1e30], [1, 7], &d);
        let y = vec(silu_mul(g, tensor(vec![1.0; 7], [1, 7], &d)));
        assert!(y.iter().all(|v| v.is_finite()), "{y:?}");
        assert!(y[1].abs() < 1e-30 && y[3] == 0.0 && y[5] == 200.0 && y[6] == 1e30, "{y:?}");
        same(silu_mul(t([1, 200], 0.2) * 40.0, t([1, 200], 0.9)), burn::tensor::activation::silu(t([1, 200], 0.2) * 40.0).mul(t([1, 200], 0.9)));
    }

    #[test]
    fn exp_is_accurate_on_both_sides() {
        for i in -860..=880 {
            #[allow(clippy::cast_precision_loss)]
            let x = i as f32 * 0.1;
            let want = f64::from(x).exp();
            assert!(((f64::from(exp(x)) - want) / want).abs() < 1e-6, "exp({x})");
        }
    }

    /// The fused conv equals the tensor path over a prompt, a continuation
    /// and single decode steps, state included.
    #[test]
    fn gated_conv_matches_the_tensor_path() {
        let d = crate::backend::cpu_device();
        for k in [2usize, 3, 5] {
            let m = crate::nn::conv::ShortConvConfig { hidden_size: 40, kernel_len: k }.init(&d);
            let (mut sa, mut sb) = (None, None);
            for (n, len) in [2usize, 900, 1, 1, 7].into_iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let bcx = t([1, len, 120], n as f32);
                let got = gated_conv(&bcx, &m.conv.weight.val(), &mut sa).unwrap();
                same(got, m.gated_middle(bcx, k, &mut sb));
                same(sa.clone().unwrap(), sb.clone().unwrap());
            }
        }
    }
}
