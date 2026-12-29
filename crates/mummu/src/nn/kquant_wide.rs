//! A row in 16 bits, times the file's blocks, where the processor adds
//! products of pairs to a register in one instruction (AVX-512 VNNI,
//! `vpdpwssd`).
//!
//! 8 bits of a row do not say enough of it, so the other kernels multiply it
//! twice, the second time what the first rounding left ([`Acts::left`]). One
//! number of 16 bits holds both: its step is a 32767th of a block's largest
//! value, theirs together a 32258th. The weights are made 16 bits wide too,
//! times their scale, which fits; so a block is one sum of integers, exact,
//! whatever the row. A row whose largest value leaves half a block little of
//! that gets a second one ([`Acts::coarse`]), as it gets a third of 8 bits.

use super::{Acts, KQuantWeight, Kind, QK};

/// Largest value of a row in 16 bits.
const TOP: f32 = 32767.0;

/// Rows in 16 bits.
#[derive(Default)]
pub(super) struct Wide {
    qs: Vec<i16>,
    /// A block's step.
    d: Vec<f32>,
    /// Of the k-quants that have least values: sums of 32 values, 8 a block.
    sums: Vec<i32>,
}

/// Has this processor the kernels?
pub(super) fn runs() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        has!("avx512f") && has!("avx512bw") && has!("avx512vl") && has!("avx512dq") && has!("avx512vnni") && has!("avx2") && has!("fma") && has!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

crate::flex::elementwise::simd! {
    /// `x` in 16 bits, block by block of `bl` values.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn round(x: &[f32], bl: usize, qs: &mut [i16], d: &mut [f32], sums: &mut [i32]) {
        for (b, ((x, q), d)) in x.chunks_exact(bl).zip(qs.chunks_exact_mut(bl)).zip(d).enumerate() {
            let top = super::amax(x);
            let up = if top == 0.0 { 0.0 } else { TOP / top };
            for (q, v) in q.iter_mut().zip(x) {
                // The low bits of the sum are the nearest integer.
                *q = v.mul_add(up, super::ROUND).to_bits() as i16;
            }
            *d = top / TOP;
            if bl == QK {
                for (s, q) in sums[b * 8..b * 8 + 8].iter_mut().zip(q.as_chunks::<32>().0) {
                    *s = q.iter().map(|&q| i32::from(q)).sum();
                }
            }
        }
    }
}

impl Wide {
    /// The rows of `x`, a prompt's in parallel.
    fn fill(&mut self, kind: Kind, x: &[f32], inp: usize) {
        use rayon::prelude::*;
        let (bl, nb) = (kind.block(), inp / kind.block());
        let (q0, d0, s0) = (self.qs.len(), self.d.len(), self.sums.len());
        self.qs.resize(q0 + x.len(), 0);
        self.d.resize(d0 + x.len() / bl, 0.0);
        // Eight of 32 for a block of 256; the flat kinds need none, a row of
        // them has one that nobody reads.
        let each = if kind.is_flat() { 1 } else { nb * 8 };
        self.sums.resize(s0 + x.len() / inp.max(1) * each, 0);
        let (q, d, s) = (&mut self.qs[q0..], &mut self.d[d0..], &mut self.sums[s0..]);
        if x.len() == inp || x.len() < 1 << 16 {
            for (((x, q), d), s) in x.chunks_exact(inp.max(1)).zip(q.chunks_exact_mut(inp.max(1))).zip(d.chunks_exact_mut(nb.max(1))).zip(s.chunks_exact_mut(each.max(1))) {
                round(x, bl, q, d, s);
            }
        } else {
            x.par_chunks_exact(inp).zip(q.par_chunks_exact_mut(inp)).zip(d.par_chunks_exact_mut(nb)).zip(s.par_chunks_exact_mut(each)).for_each(|(((x, q), d), s)| round(x, bl, q, d, s));
        }
    }
}

impl Acts {
    /// `x`'s rows for the kernel this processor runs: [`Wide`] where it has
    /// them, else in parts of 8 bits.
    pub(super) fn of(kind: Kind, x: &[f32], m: usize, inp: usize) -> Self {
        let mut a = Self { m: 0, parts: 2, nb: 0, qs: Vec::new(), d: Vec::new(), bsums: Vec::new(), wide: runs().then(Wide::default) };
        a.refill(kind, x, m, inp);
        a
    }

    /// [`Self::of`] into this value's buffers.
    pub(super) fn refill(&mut self, kind: Kind, x: &[f32], m: usize, inp: usize) {
        let Some(mut w) = self.wide.take() else { return self.requantize(kind, x, m, inp) };
        w.qs.clear();
        w.d.clear();
        w.sums.clear();
        w.fill(kind, x, inp);
        (self.m, self.parts, self.nb) = (m, 1, inp / kind.block());
        if Self::coarse(kind, x, &w.d) {
            let bl = kind.block();
            let left: Vec<f32> = x.chunks_exact(bl).zip(w.qs.chunks_exact(bl)).zip(&w.d).flat_map(|((x, q), &d)| x.iter().zip(q).map(move |(x, &q)| f32::from(q).mul_add(-d, *x))).collect();
            w.fill(kind, &left, inp);
            (self.m, self.parts) = (2 * m, 2);
        }
        self.wide = Some(w);
    }
}

/// Output rows `[o0, o0 + n)` of every row of `a`, whose [`Acts::wide`] is
/// `x`: `put(row, output, value)`, an output's rows one after another.
pub(super) fn rows(w: &KQuantWeight, a: &Acts, x: &Wide, o0: usize, n: usize, put: &mut dyn FnMut(usize, usize, f32)) {
    assert!(o0 + n <= w.out && x.qs.len() == a.m * w.inp && x.d.len() == a.m * a.nb && a.nb == w.inp / w.kind.block(), "rows of this weight");
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a `Wide` exists only where `runs`; the shapes agree.
    unsafe {
        if w.kind.is_flat() { x86::flat(w, a, x, o0, n, put) } else { x86::blocks(w, a, x, o0, n, put) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = put;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::super::{Acts, KQuantWeight, Kind, QK, flat_avx2, flat_scale};
    use super::Wide;

    // Macros, not closures: those stayed calls, which spill every register,
    // and cost more than all of the arithmetic.
    macro_rules! half {
        ($p:expr) => {
            _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from($p.cast::<u16>().read_unaligned())))
        };
    }
    macro_rules! words {
        ($p:expr) => {
            _mm512_cvtepu8_epi16(_mm256_loadu_si256($p.cast()))
        };
    }
    /// Every row in fours, twos and ones: their sums stay in registers.
    macro_rules! by_rows {
        ($f:ident, $w:expr, $a:expr, $x:expr, $o0:expr, $n:expr, $put:expr) => {
            for o in $o0..$o0 + $n {
                let mut r = 0;
                while r < $a.m {
                    match $a.m - r {
                        1 => r += $f::<1>($w, $a, $x, o, r, $put),
                        2 | 3 => r += $f::<2>($w, $a, $x, o, r, $put),
                        _ => r += $f::<4>($w, $a, $x, o, r, $put),
                    }
                }
            }
        };
    }

    /// The kinds of one scale for 32 values.
    ///
    /// # Safety
    /// [`super::runs`], and the shapes [`super::rows`] checks.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    pub(super) unsafe fn flat(w: &KQuantWeight, a: &Acts, x: &Wide, o0: usize, n: usize, put: &mut dyn FnMut(usize, usize, f32)) {
        // SAFETY: the caller's.
        unsafe { by_rows!(flat_row, w, a, x, o0, n, put) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn flat_row<const M: usize>(w: &KQuantWeight, a: &Acts, x: &Wide, o: usize, r0: usize, put: &mut dyn FnMut(usize, usize, f32)) -> usize {
        let (bb, inp, nb) = (w.kind.block_bytes(), w.inp, a.nb);
        // SAFETY: blocks and rows inside the slices, by the shapes.
        unsafe {
            let row = w.bytes.as_ptr().add(o * w.pitch);
            let (qs, ds) = (x.qs.as_ptr().add(r0 * inp), x.d.as_ptr().add(r0 * nb));
            // Blocks by turns, so that none waits for the sum before it.
            let mut acc = [[_mm512_setzero_ps(); 4]; M];
            macro_rules! one {
                ($b:expr, $j:expr) => {
                    let blk = row.add($b * bb);
                    let q = _mm512_cvtepi8_epi16(flat_avx2(w.kind, blk));
                    let d = if w.kind == Kind::Mxfp4 { _mm512_set1_ps(flat_scale(w.kind, std::slice::from_raw_parts(blk, bb))) } else { _mm512_broadcastss_ps(half!(blk)) };
                    for r in 0..M {
                        let sum = _mm512_dpwssd_epi32(_mm512_setzero_si512(), q, _mm512_loadu_si512(qs.add(r * inp + $b * 32).cast()));
                        acc[r][$j] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(*ds.add(r * nb + $b))), d, acc[r][$j]);
                    }
                };
            }
            let mut b = 0;
            while b + 4 <= nb {
                one!(b, 0);
                one!(b + 1, 1);
                one!(b + 2, 2);
                one!(b + 3, 3);
                b += 4;
            }
            while b < nb {
                one!(b, 0);
                b += 1;
            }
            for (r, [s0, s1, s2, s3]) in acc.into_iter().enumerate() {
                put(r0 + r, o, _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))));
            }
        }
        M
    }

    /// Lanes of the scales of 16 values each: `2k` for the lower half of a
    /// register, `2k + 1` for the upper.
    #[repr(align(64))]
    struct Pick([i16; 32]);
    static PICK: [Pick; 8] = {
        let mut t = [const { Pick([0; 32]) }; 8];
        let mut i = 0;
        while i < 8 * 32 {
            #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
            {
                t[i / 32].0[i % 32] = (i / 16) as i16;
            }
            i += 1;
        }
        t
    };

    /// The k-quants. A weight times its scale is at most 4096 (`Q6_K`), a sum
    /// of 16 such products of 16 bits below 2^31.
    ///
    /// # Safety
    /// As [`flat`].
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    pub(super) unsafe fn blocks(w: &KQuantWeight, a: &Acts, x: &Wide, o0: usize, n: usize, put: &mut dyn FnMut(usize, usize, f32)) {
        // SAFETY: the caller's.
        unsafe {
            match w.kind {
                Kind::Q6K => by_rows!(six, w, a, x, o0, n, put),
                Kind::Q5K => by_rows!(five, w, a, x, o0, n, put),
                _ => by_rows!(four, w, a, x, o0, n, put),
            }
        }
    }

    /// `$sum += Σ q · x` of a block for each of `M` rows at `$ap(row)`.
    macro_rules! dot {
        ($q:expr, $ap:expr) => {{
            let (q, ap) = (&$q, $ap);
            macro_rules! at {
                ($s:expr, $k:expr) => {
                    _mm512_dpwssd_epi32($s, q[$k], _mm512_loadu_si512(ap.add(32 * $k).cast()))
                };
            }
            let z = _mm512_setzero_si512();
            let (s0, s1, s2, s3) = (at!(z, 0), at!(z, 1), at!(z, 2), at!(z, 3));
            let (s0, s1, s2, s3) = (at!(s0, 4), at!(s1, 5), at!(s2, 6), at!(s3, 7));
            _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3))
        }};
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
    #[inline]
    #[allow(clippy::needless_range_loop)]
    unsafe fn six<const M: usize>(w: &KQuantWeight, a: &Acts, x: &Wide, o: usize, r0: usize, put: &mut dyn FnMut(usize, usize, f32)) -> usize {
        let (bb, inp, nb) = (w.kind.block_bytes(), w.inp, a.nb);
        let (low, two, mid) = (_mm512_set1_epi16(15), _mm512_set1_epi16(0x30), _mm512_set1_epi16(32));
        // SAFETY: blocks and rows inside the slices, by the shapes.
        unsafe {
            let row = w.bytes.as_ptr().add(o * w.pitch);
            let (qs, ds) = (x.qs.as_ptr().add(r0 * inp), x.d.as_ptr().add(r0 * nb));
            let mut acc = [_mm512_setzero_ps(); M];
            for b in 0..nb {
                let blk = row.add(b * bb);
                let scales = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(_mm_loadu_si128(blk.add(192).cast())));
                macro_rules! times {
                    ($v:expr, $k:expr) => {
                        _mm512_mullo_epi16(_mm512_sub_epi16($v, mid), _mm512_permutexvar_epi16(_mm512_load_si512(PICK[$k].0.as_ptr().cast()), scales))
                    };
                }
                macro_rules! side {
                    ($h:expr) => {{
                        let (l0, l1, top) = (words!(blk.add(64 * $h)), words!(blk.add(64 * $h + 32)), words!(blk.add(128 + 32 * $h)));
                        [
                            times!(_mm512_or_si512(_mm512_and_si512(l0, low), _mm512_and_si512(_mm512_slli_epi16::<4>(top), two)), 4 * $h),
                            times!(_mm512_or_si512(_mm512_and_si512(l1, low), _mm512_and_si512(_mm512_slli_epi16::<2>(top), two)), 4 * $h + 1),
                            times!(_mm512_or_si512(_mm512_srli_epi16::<4>(l0), _mm512_and_si512(top, two)), 4 * $h + 2),
                            times!(_mm512_or_si512(_mm512_srli_epi16::<4>(l1), _mm512_and_si512(_mm512_srli_epi16::<2>(top), two)), 4 * $h + 3),
                        ]
                    }};
                }
                let ([q0, q1, q2, q3], [q4, q5, q6, q7]) = (side!(0), side!(1));
                let q = [q0, q1, q2, q3, q4, q5, q6, q7];
                let d = _mm512_broadcastss_ps(half!(blk.add(208)));
                for r in 0..M {
                    let sum = dot!(q, qs.add(r * inp + b * QK));
                    acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(*ds.add(r * nb + b))), d, acc[r]);
                }
            }
            for (r, s) in acc.into_iter().enumerate() {
                put(r0 + r, o, _mm512_reduce_add_ps(s));
            }
        }
        M
    }

    macro_rules! no_top {
        ($p:expr) => {
            ()
        };
    }
    macro_rules! no_bit {
        ($v:expr, $t:expr, $j:expr) => {
            $v
        };
    }
    macro_rules! fifth {
        ($p:expr) => {
            words!($p.add(16))
        };
    }
    macro_rules! put_fifth {
        ($v:expr, $t:expr, $j:expr) => {
            _mm512_or_si512($v, _mm512_and_si512(_mm512_slli_epi16::<4>(_mm512_srli_epi16::<{ $j }>($t)), _mm512_set1_epi16(16)))
        };
    }

    /// `Q4_K` and `Q5_K`: `$top` the fifth bits of a block, `$bit` puts them
    /// on 32 values.
    macro_rules! with_least {
        ($name:ident, $at:expr, $top:ident, $bit:ident) => {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
            #[inline]
            #[allow(clippy::needless_range_loop)]
            unsafe fn $name<const M: usize>(w: &KQuantWeight, a: &Acts, x: &Wide, o: usize, r0: usize, put: &mut dyn FnMut(usize, usize, f32)) -> usize {
                const K1: u32 = 0x3f3f_3f3f;
                const K2: u32 = 0x0f0f_0f0f;
                const K3: u32 = 0x0303_0303;
                let (bb, inp, nb) = (w.kind.block_bytes(), w.inp, a.nb);
                let low = _mm512_set1_epi16(15);
                // SAFETY: blocks and rows inside the slices, by the shapes.
                unsafe {
                    let row = w.bytes.as_ptr().add(o * w.pitch);
                    let (qs, ds, sums) = (x.qs.as_ptr().add(r0 * inp), x.d.as_ptr().add(r0 * nb), x.sums.as_ptr().add(r0 * nb * 8));
                    let mut acc = [_mm512_setzero_ps(); M];
                    let mut less = [_mm256_setzero_ps(); M];
                    for b in 0..nb {
                        let blk = row.add(b * bb);
                        // Eight scales and eight least values in 12 bytes.
                        let u = blk.add(4).cast::<[u32; 3]>().read_unaligned();
                        let sc = u64::from(u[0] & K1) | u64::from((u[2] & K2) | (((u[0] >> 6) & K3) << 4)) << 32;
                        let mn = u64::from(u[1] & K1) | u64::from(((u[2] >> 4) & K2) | (((u[1] >> 6) & K3) << 4)) << 32;
                        let mins = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mn.cast_signed()));
                        let scales = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(sc.cast_signed()));
                        #[allow(unused_variables)]
                        let top = $top!(blk);
                        macro_rules! two {
                            ($c:expr) => {{
                                let v = words!(blk.add($at + 32 * $c));
                                let (l, h) = (_mm512_and_si512(v, low), _mm512_srli_epi16::<4>(v));
                                let s = _mm_srli_si128::<{ 4 * $c }>(scales);
                                (_mm512_mullo_epi16($bit!(l, top, 2 * $c), _mm512_broadcastw_epi16(s)), _mm512_mullo_epi16($bit!(h, top, 2 * $c + 1), _mm512_broadcastw_epi16(_mm_srli_si128::<2>(s))))
                            }};
                        }
                        let ((q0, q1), (q2, q3), (q4, q5), (q6, q7)) = (two!(0), two!(1), two!(2), two!(3));
                        let q = [q0, q1, q2, q3, q4, q5, q6, q7];
                        let (d, dmin) = (_mm512_broadcastss_ps(half!(blk)), _mm256_broadcastss_ps(half!(blk.add(2))));
                        for r in 0..M {
                            let sum = dot!(q, qs.add(r * inp + b * QK));
                            let ad = ds.add(r * nb + b);
                            acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(*ad)), d, acc[r]);
                            let low = _mm256_mullo_epi32(mins, _mm256_loadu_si256(sums.add((r * nb + b) * 8).cast()));
                            less[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(low), _mm256_set1_ps(*ad)), dmin, less[r]);
                        }
                    }
                    for (r, (s, l)) in acc.into_iter().zip(less).enumerate() {
                        put(r0 + r, o, _mm512_reduce_add_ps(_mm512_sub_ps(s, _mm512_zextps256_ps512(l))));
                    }
                }
                M
            }
        };
    }
    with_least!(four, 16, no_top, no_bit);
    with_least!(five, 48, fifth, put_fifth);
}
