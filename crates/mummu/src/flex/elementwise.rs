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

/// Compiles `$body` for AVX-512, AVX2 + FMA and the baseline (on aarch64:
/// for NEON with and without the integer dot product), and runs the widest
/// this CPU has.
macro_rules! simd {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        $v fn $name($($a: $t),*) {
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
            #[cfg(target_arch = "aarch64")]
            {
                #[target_feature(enable = "neon,dotprod")]
                unsafe fn dotprod($($a: $t),*) { body($($a),*) }
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: the feature was detected above.
                    return unsafe { dotprod($($a),*) };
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
    // Adding 1.5 * 2^23 rounds to the nearest integer (ties to even) and
    // leaves it in the low mantissa bits. `n as i32` would do the same, but
    // its saturation and NaN checks triple the vectorised loop's time.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut y = 1.987_569_1e-4_f32;
    y = y.mul_add(r, 1.398_199_9e-3);
    y = y.mul_add(r, 8.333_452e-3);
    y = y.mul_add(r, 4.166_579_6e-2);
    y = y.mul_add(r, 1.666_666_5e-1);
    y = y.mul_add(r, 5e-1);
    y = (y * r).mul_add(r, r) + 1.0;
    // `n` is in [-126, 127]: build 2^n from the exponent bits (the shift
    // drops `ROUND`'s own bits).
    let bits = shifted.to_bits().wrapping_add(127) << 23;
    y * f32::from_bits(bits)
}

/// The logistic function by [`exp`], for loops that vectorise.
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `tanh`, branch-free like [`exp`]: Cephes' odd polynomial below 0.625,
/// `1 - 2 / (e^2|x| + 1)` above, about 2 ulp.
#[inline(always)]
pub(crate) fn tanh(x: f32) -> f32 {
    let (a, z) = (x.abs(), x * x);
    let mut p = -5.704_988_7e-3_f32;
    p = p.mul_add(z, 2.063_908_9e-2);
    p = p.mul_add(z, -5.373_971_6e-2);
    p = p.mul_add(z, 1.333_144_2e-1);
    p = p.mul_add(z, -3.333_328e-1);
    let small = (p * z).mul_add(x, x);
    let big = (1.0 - 2.0 / (exp(a + a) + 1.0)).copysign(x);
    if a < 0.625 { small } else { big }
}

/// `2^(i/32)` as f64 bits, less `i << 47`: the table of [`exp_neg_abs`].
static EXP2_32: [u64; 32] = [
    0x3ff0_0000_0000_0000, 0x3fef_d9b0_d315_8574, 0x3fef_b558_6cf9_890f, 0x3fef_9301_d012_5b51,
    0x3fef_72b8_3c7d_517b, 0x3fef_5487_3168_b9aa, 0x3fef_387a_6e75_6238, 0x3fef_1e9d_f51f_dee1,
    0x3fef_06fe_0a31_b715, 0x3fee_f1a7_373a_a9cb, 0x3fee_dea6_4c12_3422, 0x3fee_ce08_6061_892d,
    0x3fee_bfda_d536_2a27, 0x3fee_b42b_569d_4f82, 0x3fee_ab07_dd48_5429, 0x3fee_a47e_b03a_5585,
    0x3fee_a09e_667f_3bcd, 0x3fee_9f75_e8ec_5f74, 0x3fee_a114_73eb_0187, 0x3fee_a589_994c_ce13,
    0x3fee_ace5_422a_a0db, 0x3fee_b737_b0cd_c5e5, 0x3fee_c491_82a3_f090, 0x3fee_d503_b23e_255d,
    0x3fee_e89f_995a_d3ad, 0x3fee_ff76_f2fb_5e47, 0x3fef_199b_dd85_529c, 0x3fef_3720_dcef_9069,
    0x3fef_5818_dcfb_a487, 0x3fef_7c97_337b_9b5f, 0x3fef_a4af_a2a4_90da, 0x3fef_d076_5b6e_4540,
];

/// `(-|x|).exp()` with the C library's own bits, in a loop that vectorises:
/// the algorithm glibc and Android's libm use for `expf` (Arm Optimized
/// Routines, MIT), one f64 polynomial and a 32-entry table. Compared with
/// glibc over every f32 from 0 to infinity on 2026-12-23: one value differs
/// (`x = 63.09946`, by one ulp of 4e-28).
#[inline(always)]
fn exp_neg_abs(x: f32) -> f32 {
    const ROUND: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    const C0: f64 = 0.055_503_615_593_415_35 / 32_768.0;
    const C1: f64 = 0.240_228_452_244_572_2 / 1024.0;
    const C2: f64 = 0.693_147_180_691_620_3 / 32.0;
    let a = x.abs();
    // Past 104 the result is zero in f32; a NaN stays one.
    let a = if a > 104.0 { 104.0 } else { a };
    let z = -f64::from(a) * (32.0 * std::f64::consts::LOG2_E);
    let shifted = z + ROUND;
    let r = z - (shifted - ROUND);
    let k = shifted.to_bits();
    #[allow(clippy::cast_possible_truncation)]
    let scale = f64::from_bits(EXP2_32[(k & 31) as usize].wrapping_add(k << 47));
    let y = (C0 * r + C1) * (r * r) + (C2 * r + 1.0);
    #[allow(clippy::cast_possible_truncation)]
    let y = (y * scale) as f32;
    y
}

simd! {
    /// burn-flex's `x.mul(sigmoid(x))`, times `u`, without its branch on the
    /// sign (random over gate values, so mispredicted half the time): the
    /// same `exp(-|x|)` and the same division on both sides.
    pub(crate) fn silu_mul_row(g: &mut [f32], u: &[f32]) {
        for (g, &u) in g.iter_mut().zip(u) {
            let e = exp_neg_abs(*g);
            let num = if *g >= 0.0 { 1.0 } else { e };
            *g = *g * (num / (1.0 + e)) * u;
        }
    }
}

simd! {
    /// `gelu(g) * u` in its tanh form.
    pub(crate) fn gelu_mul_row(g: &mut [f32], u: &[f32]) {
        for (g, &u) in g.iter_mut().zip(u) {
            let x = *g;
            let inner = crate::nn::GELU_TANH * (x + 0.044_715 * (x * x * x));
            *g = 0.5 * x * (1.0 + tanh(inner)) * u;
        }
    }
}

/// The row kernel of `act(g) * u`, where there is one.
pub(crate) fn gate_row(act: crate::nn::Activation) -> Option<fn(&mut [f32], &[f32])> {
    match act {
        crate::nn::Activation::Silu => Some(silu_mul_row),
        crate::nn::Activation::GeluTanh => Some(gelu_mul_row),
        _ => None,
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
    gate_mul(crate::nn::Activation::Silu, g, u)
}

/// `act(g) * u`, the gate of a feed-forward part.
#[must_use]
pub fn gate_mul<const D: usize>(act: crate::nn::Activation, g: Tensor<D>, u: Tensor<D>) -> Tensor<D> {
    let dims = g.dims();
    let Some(row_of) = gate_row(act).filter(|_| host(&g) && host(&u) && dims == u.dims()) else {
        return act.apply(g).mul(u);
    };
    let _s = crate::prof::scope("el.gate_mul");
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
        row_of(row, &u[at.min(n)..][..len]);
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
        crate::flex::assert_same(&vec(a), &vec(b), "elementwise");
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

    /// Every 997th f32 of the range (all of them were checked by hand).
    #[test]
    fn exp_neg_abs_has_the_c_librarys_bits() {
        for b in (0..=f32::INFINITY.to_bits()).step_by(997) {
            let x = f32::from_bits(b);
            let (got, want) = (exp_neg_abs(x), (-x).exp());
            // Other C libraries may round a last bit differently.
            let ulps = got.to_bits().abs_diff(want.to_bits());
            assert!(ulps <= u32::from(!cfg!(all(target_os = "linux", target_env = "gnu"))), "exp(-{x}): {got} vs {want}");
        }
        assert!(exp_neg_abs(f32::NAN).is_nan() && exp(f32::NAN).is_nan());
    }

    #[test]
    fn tanh_and_sigmoid_are_accurate() {
        for i in -40_000..=40_000 {
            #[allow(clippy::cast_precision_loss)]
            let x = i as f32 * 5e-4;
            let want = f64::from(x).tanh();
            assert!((f64::from(tanh(x)) - want).abs() <= 4e-7 * want.abs(), "tanh({x})");
            let want = 1.0 / (1.0 + (-f64::from(x)).exp());
            assert!((f64::from(sigmoid(x)) - want).abs() <= 1e-6 * want, "sigmoid({x})");
        }
        assert_eq!((tanh(1e30), tanh(-1e30), sigmoid(1e30)), (1.0, -1.0, 1.0));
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
