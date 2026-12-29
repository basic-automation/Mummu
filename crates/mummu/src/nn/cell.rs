//! What a cache on the host holds its values in — f32, f16, or an e4m3
//! code in a byte — and reading any of them as f32.
//!
//! An f16 cache is half the bytes to keep and, once it no longer fits the
//! processor's caches, half the bytes to stream on every decode step
//! ([`super::attn_host`]). An e4m3 cache is half of that again, with a
//! scale a head beside it ([`super::attention::KvEntry`]). The kernels
//! compute in f32: they widen a row at a time into a buffer the size of a
//! few registers' worth of cache lines.

use burn::tensor::f16;

use crate::flex::elementwise::simd;

/// What the caller's code was compiled for (a const generic, so that the
/// widening is inlined into kernels built for more than the baseline).
pub(super) const BASE: u8 = 0;
#[cfg(target_arch = "x86_64")]
pub(super) const F16C: u8 = 1;
#[cfg(target_arch = "x86_64")]
pub(super) const AVX512: u8 = 2;

/// Values read at a time.
pub(super) const LANES: usize = 16;

/// A stored number.
pub(super) trait Cell: Copy + Send + Sync + 'static {
    /// Read as it lies there: no buffer is needed.
    const PLAIN: bool;

    /// The value in f32.
    fn one(self) -> f32;

    /// [`LANES`] values in f32.
    ///
    /// # Safety
    /// The CPU has the features `ISA` names.
    unsafe fn lanes<const ISA: u8>(x: &[Self; LANES]) -> [f32; LANES];

    /// `x` in f32: itself, or written to the front of `buf`.
    ///
    /// # Safety
    /// As [`Self::lanes`].
    #[inline(always)]
    unsafe fn widen<'a, const ISA: u8>(x: &'a [Self], buf: &'a mut [f32]) -> &'a [f32] {
        let to = &mut buf[..x.len()];
        let whole = x.len() / LANES;
        // Counted: iterator adapters are not inlined into code built for
        // other instructions.
        for c in 0..whole {
            // SAFETY: `c` whole chunks lie before the end of both; the
            // caller vouches for the features.
            unsafe { *to.as_mut_ptr().add(c * LANES).cast() = Self::lanes::<ISA>(&*x.as_ptr().add(c * LANES).cast()) };
        }
        for i in whole * LANES..x.len() {
            to[i] = x[i].one();
        }
        to
    }
}

impl Cell for f32 {
    const PLAIN: bool = true;
    #[inline(always)]
    fn one(self) -> f32 {
        self
    }
    #[inline(always)]
    unsafe fn lanes<const ISA: u8>(x: &[Self; LANES]) -> [f32; LANES] {
        *x
    }
    #[inline(always)]
    unsafe fn widen<'a, const ISA: u8>(x: &'a [Self], _: &'a mut [f32]) -> &'a [f32] {
        x
    }
}

impl Cell for f16 {
    const PLAIN: bool = false;
    #[inline(always)]
    fn one(self) -> f32 {
        wide(self)
    }
    #[inline(always)]
    unsafe fn lanes<const ISA: u8>(x: &[Self; LANES]) -> [f32; LANES] {
        #[cfg(target_arch = "x86_64")]
        match ISA {
            // SAFETY: the caller vouches for the features.
            AVX512 => return unsafe { x86::avx512(x) },
            // SAFETY: as above.
            F16C => return unsafe { x86::f16c(x) },
            _ => {}
        }
        #[cfg(target_arch = "aarch64")]
        return neon(x);
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut y = [0f32; LANES];
            for i in 0..LANES {
                y[i] = wide(x[i]);
            }
            y
        }
    }
}

/// `a · b + c`, lane by lane. In the instructions themselves: written as a
/// loop inside the kernels' loops, the compiler vectorised whichever of them
/// it liked, some with gathers at a fifth of the speed.
///
/// # Safety
/// The CPU has the features `ISA` names.
#[inline(always)]
pub(super) unsafe fn mul_add<const ISA: u8>(a: &[f32; LANES], b: &[f32; LANES], c: &[f32; LANES]) -> [f32; LANES] {
    #[cfg(target_arch = "x86_64")]
    match ISA {
        // SAFETY: the caller vouches for the features.
        AVX512 => return unsafe { x86::mul_add512(a, b, c) },
        // SAFETY: as above.
        F16C => return unsafe { x86::mul_add256(a, b, c) },
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{float32x4_t, vfmaq_f32};
        // SAFETY: plain values of the same size, and the baseline's
        // instructions.
        unsafe {
            let [a, b, mut c]: [[float32x4_t; 4]; 3] = std::mem::transmute([*a, *b, *c]);
            for i in 0..4 {
                c[i] = vfmaq_f32(c[i], a[i], b[i]);
            }
            std::mem::transmute(c)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut y = *c;
        for i in 0..LANES {
            y[i] = a[i].mul_add(b[i], y[i]);
        }
        y
    }
}

/// An e4m3 code (OCP FP8: sign, 4 exponent bits biased by 7, 3 mantissa
/// bits; the only NaN is `S.1111.111`, so the largest finite is 448) read
/// as f32. The cache's per-head scale is the caller's to fold in.
#[inline(always)]
pub(super) const fn e4m3_decode(code: u8) -> f32 {
    let (exp, mant) = ((code >> 3) & 0xf, code & 7);
    let mag = if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        f32::from_bits(((exp as u32) + 120) << 23 | (mant as u32) << 20)
    };
    if code & 0x80 == 0 { mag } else { -mag }
}

/// Every e4m3 code's value, for the widening lanes.
const E4M3: [f32; 256] = {
    let mut table = [0f32; 256];
    let mut code = 0;
    while code < 256 {
        table[code] = e4m3_decode(code as u8);
        code += 1;
    }
    table
};

/// `x` as the nearest e4m3 code (ties to even), saturating at ±448: a
/// cache value past the range is an outlier to clamp, not an infinity to
/// propagate. NaN keeps its sign in the one NaN code.
#[inline]
pub(super) fn e4m3_encode(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    if x.is_nan() {
        return sign | 0x7f;
    }
    let mag = f32::from_bits(bits & 0x7fff_ffff);
    if mag >= 448.0 {
        return sign | 0x7e;
    }
    let field = (bits >> 23) & 0xff;
    if field == 0 {
        return sign;
    }
    // The value is `m · 2^(e-23)` with `m` 24 bits; round it to the
    // e4m3 quantum at its size (a normal's own, else the subnormals').
    let (m, e) = ((bits & 0x7f_ffff) | 0x80_0000, field as i32 - 127);
    let round = |shift: u32| -> u32 {
        if shift >= 25 {
            return 0;
        }
        let (q, rem, half) = (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1));
        q + u32::from(rem > half || rem == half && q % 2 == 1)
    };
    if e < -6 {
        // Subnormal quantum 2^-9; 8 of them is the smallest normal.
        return sign | round((14 - e) as u32) as u8;
    }
    let (mut q, mut e) = (round(20), e);
    if q == 16 {
        (q, e) = (8, e + 1);
    }
    sign | (((e + 7) as u8) << 3) | (q - 8) as u8
}

impl Cell for u8 {
    const PLAIN: bool = false;
    #[inline(always)]
    fn one(self) -> f32 {
        E4M3[usize::from(self)]
    }
    #[inline(always)]
    unsafe fn lanes<const ISA: u8>(x: &[Self; LANES]) -> [f32; LANES] {
        let mut y = [0f32; LANES];
        for i in 0..LANES {
            y[i] = E4M3[usize::from(x[i])];
        }
        y
    }
}

/// f16 to f32 without branches or a lookup, so that it vectorises anywhere.
#[inline(always)]
fn wide(x: f16) -> f32 {
    let h = u32::from(x.to_bits());
    let mag = (h & 0x7fff) << 13;
    // The exponent's bias goes from 15 to 127 by a product, which also
    // normalises the subnormals.
    let v = f32::from_bits(mag) * f32::from_bits((127 + 112) << 23);
    let special = if mag >= 0x7c00 << 13 { 0x7f80_0000 } else { 0 };
    f32::from_bits(v.to_bits() | special | (h & 0x8000) << 16)
}

/// `fcvtl` is in every aarch64 CPU; its intrinsic is not stable.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn neon(x: &[f16; LANES]) -> [f32; LANES] {
    use std::arch::aarch64::{float32x4_t, uint16x8_t};
    // SAFETY: plain values of the same size, and instructions of the
    // baseline that touch their operands alone.
    unsafe {
        let x: [uint16x8_t; 2] = std::mem::transmute(*x);
        let y = x.map(|h| {
            let (lo, hi): (float32x4_t, float32x4_t);
            core::arch::asm!(
                "fcvtl {lo:v}.4s, {h:v}.4h",
                "fcvtl2 {hi:v}.4s, {h:v}.8h",
                h = in(vreg) h,
                lo = out(vreg) lo,
                hi = lateout(vreg) hi,
                options(pure, nomem, nostack, preserves_flags),
            );
            [lo, hi]
        });
        std::mem::transmute(y)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{LANES, f16};
    use std::arch::x86_64::{_mm_loadu_si128, _mm256_cvtph_ps, _mm256_loadu_si256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_ps};

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn avx512(x: &[f16; LANES]) -> [f32; LANES] {
        // SAFETY: `x` is 32 bytes; the result is 16 plain values.
        unsafe { std::mem::transmute(_mm512_cvtph_ps(_mm256_loadu_si256(x.as_ptr().cast()))) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn mul_add512(a: &[f32; LANES], b: &[f32; LANES], c: &[f32; LANES]) -> [f32; LANES] {
        // SAFETY: 16 plain values each.
        unsafe { std::mem::transmute(_mm512_fmadd_ps(_mm512_loadu_ps(a.as_ptr()), _mm512_loadu_ps(b.as_ptr()), _mm512_loadu_ps(c.as_ptr()))) }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_add256(a: &[f32; LANES], b: &[f32; LANES], c: &[f32; LANES]) -> [f32; LANES] {
        // SAFETY: 8 of the 16 plain values each time.
        unsafe {
            let half = |at: usize| _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(at)), _mm256_loadu_ps(b.as_ptr().add(at)), _mm256_loadu_ps(c.as_ptr().add(at)));
            std::mem::transmute([half(0), half(8)])
        }
    }

    #[inline]
    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn f16c(x: &[f16; LANES]) -> [f32; LANES] {
        // SAFETY: `x` is 32 bytes; the results are 8 plain values each.
        unsafe {
            let half = |at: usize| _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(at).cast()));
            std::mem::transmute([half(0), half(8)])
        }
    }
}

simd! {
    /// `to = x`, each to the nearest f16 (ties to even; past the range:
    /// infinite), without branches so that it vectorises.
    pub(super) fn narrow(x: &[f32], to: &mut [f16]) {
        for (t, &x) in to.iter_mut().zip(x) {
            let bits = x.to_bits();
            let mag = f32::from_bits(bits & 0x7fff_ffff);
            // Adding a power of two whose last place is the f16's rounds
            // there: 2^13 times the value's own, at least the subnormals'.
            let exp = (mag.to_bits() & 0x7f80_0000).max(113 << 23);
            let magic = f32::from_bits(exp + (13 << 23));
            let round = (mag + magic).to_bits().wrapping_sub(magic.to_bits());
            let half = (((exp >> 23) - 113) << 10) + round;
            let half = if mag >= 65520.0 { 0x7c00 } else { half };
            let half = if mag.is_nan() { 0x7e00 } else { half };
            *t = f16::from_bits((half | (bits >> 16 & 0x8000)) as u16);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every f16 widens to itself with every kernel this CPU has, and
    /// narrows back; between two of them the nearest is taken.
    #[test]
    fn every_half_there_and_back() {
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        let check = |name: &str, got: &[f32]| {
            assert!(got.iter().zip(&all).all(|(&g, h)| same(g, h.to_f32())), "{name}");
        };
        let mut buf = vec![0f32; all.len()];
        // SAFETY: the baseline needs nothing.
        check("base", unsafe { f16::widen::<BASE>(&all, &mut buf) });
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                // SAFETY: detected.
                check("f16c", unsafe { f16::widen::<F16C>(&all, &mut buf) });
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: detected.
                check("avx512", unsafe { f16::widen::<AVX512>(&all, &mut buf) });
            }
        }
        // Not a whole number of registers.
        // SAFETY: the baseline needs nothing.
        assert_eq!(unsafe { f16::widen::<BASE>(&all[0x3c00..0x3c0d], &mut buf) }.len(), 13);
        let near: Vec<f32> = all
            .iter()
            .flat_map(|h| {
                let x = h.to_f32();
                let up = f16::from_bits(h.to_bits().wrapping_add(1)).to_f32();
                [x, x.midpoint(up), f32::from_bits(x.to_bits().wrapping_add(1)), f32::from_bits(x.midpoint(up).to_bits().wrapping_sub(1))]
            })
            .chain([65519.0, 65520.0, -65520.0, 1e30, 1e-30, -1e-30, 2.98e-8, 2.99e-8])
            .collect();
        let mut got = vec![f16::ZERO; near.len()];
        narrow(&near, &mut got);
        for (x, g) in near.iter().zip(&got) {
            let want = f16::from_f32(*x);
            assert!(g.to_bits() == want.to_bits() || g.is_nan() && want.is_nan(), "{x:e}: {g:?}, not {want:?}");
        }
    }

    /// Every e4m3 code decodes to the value its fields name and encodes
    /// back to itself; between two codes the nearest is taken, ties to
    /// even, and past 448 the code saturates instead of going infinite.
    #[test]
    fn every_e4m3_there_and_back() {
        assert_eq!(e4m3_decode(0x00), 0.0);
        assert_eq!(e4m3_decode(0x01), 1.0 / 512.0);
        assert_eq!(e4m3_decode(0x08), 1.0 / 64.0);
        assert_eq!(e4m3_decode(0x38), 1.0);
        assert_eq!(e4m3_decode(0x7e), 448.0);
        assert_eq!(e4m3_decode(0xfe), -448.0);
        assert!(e4m3_decode(0x7f).is_nan() && e4m3_decode(0xff).is_nan());
        for code in 0..=u8::MAX {
            assert_eq!(e4m3_encode(e4m3_decode(code)), code, "code {code:#04x}");
            assert_eq!(code.one().to_bits(), e4m3_decode(code).to_bits());
        }
        // Nearest, ties to even: 1.0625 is between 1.0 and 1.125.
        assert_eq!(e4m3_encode(1.0625), 0x38);
        assert_eq!(e4m3_encode(1.1875), 0x3a);
        assert_eq!(e4m3_encode(1.07), 0x39);
        assert_eq!(e4m3_encode(-1.07), 0xb9);
        // Subnormals: half the smallest ties to zero, above it rounds up.
        assert_eq!(e4m3_encode(1.0 / 1024.0), 0x00);
        assert_eq!(e4m3_encode(1.5 / 1024.0), 0x01);
        assert_eq!(e4m3_encode(15.0 / 1024.0), 0x08);
        // Saturation, infinities included; NaN keeps its sign.
        assert_eq!(e4m3_encode(464.0), 0x7e);
        assert_eq!(e4m3_encode(1e30), 0x7e);
        assert_eq!(e4m3_encode(f32::INFINITY), 0x7e);
        assert_eq!(e4m3_encode(f32::NEG_INFINITY), 0xfe);
        assert_eq!(e4m3_encode(f32::NAN), 0x7f);
        assert_eq!(e4m3_encode(-0.0), 0x80);
    }
}
