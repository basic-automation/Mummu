//! Host (CPU) tiled attention with an online softmax: the flash-attention
//! schedule, in the shape of ggml's CPU `flash_attn_ext_tiled`.
//!
//! The materialised path builds `[b, nh, t, kv]` f32 scores, masks and
//! softmaxes them as whole tensors, then multiplies by `V` (after
//! `repeat_kv` copies every KV head `group` times). At a 4096-token prefill
//! that is ~2x the useful work (the masked upper triangle is computed and
//! thrown away) plus several full passes over a 64 MiB score buffer per
//! slice. Here a tile of query rows walks the key blocks it can see — the
//! causal triangle stops it at its last visible key — keeping scores,
//! running max and running sum in L1, and reads each KV head in place for
//! all the query heads that share it.
//!
//! Exactness: the same f32 dot products and exponentials as the reference,
//! reordered (online softmax rescales partial sums). Whether this is taken is
//! auto's call ([`super::attention`] races it against the materialised path
//! with the same quality check the GPU fused kernel goes through).

use burn::tensor::{DType, Tensor, TensorData};
use rayon::prelude::*;

/// Query rows per tile (ggml uses 32-64 on x86).
const QT: usize = 32;
/// Keys per block.
const KB: usize = 64;

/// Attention on the host: `q [b, nh, t, hd]`, `k`/`v [b, nkv, kv, hd]` →
/// `[b, nh, t, hd]` in `q`'s dtype. `causal`: query `i` sees keys
/// `0..=kv - t + i`; otherwise every key.
///
/// # Panics
///
/// If `nh` is not a multiple of `nkv` or `kv < t` under `causal`.
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32, causal: bool) -> Tensor<4> {
    let device = q.device();
    let dt = q.dtype();
    let [b, nh, t, hd] = q.dims();
    let [_, nkv, kv, _] = k.dims();
    assert!(nkv >= 1 && nh.is_multiple_of(nkv), "host attention: {nh} heads over {nkv} kv heads");
    assert!(!causal || kv >= t, "host attention: causal with fewer keys ({kv}) than queries ({t})");
    let host = |x: Tensor<4>| -> Vec<f32> {
        x.cast(DType::F32).into_data().convert::<f32>().try_into_vec::<f32>().expect("host attention readback")
    };
    let (qv, kvv, vv) = (host(q), host(k), host(v));
    let out = attend_host(&qv, &kvv, &vv, [b, nh, t, hd], [nkv, kv], scale, causal);
    Tensor::<4>::from_data(TensorData::new(out, [b, nh, t, hd]), (&device, DType::F32)).cast(dt)
}

/// Host body of [`attention`] over row-major slices.
#[must_use]
pub fn attend_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    [b, nh, t, hd]: [usize; 4],
    [nkv, kv]: [usize; 2],
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    let group = nh / nkv;
    let past = kv - t.min(kv);
    // K transposed per KV head, `[b, nkv, hd, kv]`: the score loop then
    // runs along contiguous keys (vectorises over a key block).
    // Rows are padded to whole key blocks so the score loop has a fixed
    // trip count (its accumulators stay in registers).
    let kvp = kv.next_multiple_of(KB);
    let mut kt = vec![0f32; b * nkv * hd * kvp];
    kt.par_chunks_mut(hd * kvp).enumerate().for_each(|(bh, dst)| {
        let src = &k[bh * kv * hd..][..kv * hd];
        for j in 0..kv {
            for d in 0..hd {
                dst[d * kvp + j] = src[j * hd + d];
            }
        }
    });
    let mut out = vec![0f32; b * nh * t * hd];
    let tiles = t.div_ceil(QT);
    // One task per (batch, head, query tile); the causal triangle makes
    // them uneven, which rayon's stealing absorbs.
    out.par_chunks_mut(t * hd).enumerate().for_each(|(bh, oh)| {
        let (bi, h) = (bh / nh, bh % nh);
        let kh = bi * nkv + h / group;
        let qh = &q[bh * t * hd..][..t * hd];
        let kth = &kt[kh * hd * kvp..][..hd * kvp];
        let vh = &v[kh * kv * hd..][..kv * hd];
        oh.par_chunks_mut(QT * hd).enumerate().for_each(|(ti, ot)| {
            let r0 = ti * QT;
            let rows = ot.len() / hd;
            debug_assert!(ti < tiles);
            tile(&qh[r0 * hd..][..rows * hd], kth, vh, ot, Tile { r0, rows, hd, kv, kvp, past, scale, causal });
        });
    });
    out
}

#[derive(Clone, Copy)]
struct Tile {
    r0: usize,
    rows: usize,
    hd: usize,
    kv: usize,
    kvp: usize,
    past: usize,
    scale: f32,
    causal: bool,
}

fn tile(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the features were detected at runtime.
            return unsafe { tile_avx512(q, kt, v, o, p) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: the features were detected at runtime.
            return unsafe { tile_avx2(q, kt, v, o, p) };
        }
    }
    tile_body(q, kt, v, o, p);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
unsafe fn tile_avx512(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    tile_body(q, kt, v, o, p);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile_avx2(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    tile_body(q, kt, v, o, p);
}

/// Widest head the tile keeps in registers / on the stack.
pub const MAX_HEAD_DIM: usize = 256;

/// One query tile against every key block it can see, with the head width
/// a compile-time constant for the common widths.
#[inline(always)]
fn tile_body(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    match p.hd {
        64 => body::<64>(q, kt, v, o, p),
        128 => body::<128>(q, kt, v, o, p),
        _ => body::<MAX_HEAD_DIM>(q, kt, v, o, p),
    }
}

/// Rows scored together: one key-block load feeds `RG` rows of FMAs.
const RG: usize = 4;

/// [`tile_body`] for head width `HD` (`MAX_HEAD_DIM`: any width up to it,
/// read at run time).
#[inline(always)]
#[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
fn body<const HD: usize>(q: &[f32], kt: &[f32], v: &[f32], o: &mut [f32], p: Tile) {
    let Tile { r0, rows, kv, kvp, past, scale, causal, .. } = p;
    let hd = if HD == MAX_HEAD_DIM { p.hd } else { HD };
    debug_assert!(hd <= HD);
    let mut m = [f32::NEG_INFINITY; QT];
    let mut l = [0f32; QT];
    let mut s = [[0f32; KB]; QT];
    o.fill(0.0);
    // The tile's last row sees keys up to `past + r0 + rows - 1`.
    let end = if causal { (past + r0 + rows).min(kv) } else { kv };
    let mut j0 = 0;
    while j0 < end {
        let nb = KB.min(end - j0);
        // Scores: S[r][j] = q_r . k_j over a padded key block, RG rows per
        // pass (rows past the tile repeat the last row and are dropped).
        let mut r = 0;
        while r < rows {
            let mut acc = [[0f32; KB]; RG];
            for d in 0..hd {
                let kr: &[f32; KB] = kt[d * kvp + j0..][..KB].try_into().expect("padded key block");
                for g in 0..RG {
                    let qd = q[(r + g).min(rows - 1) * hd + d];
                    for jj in 0..KB {
                        acc[g][jj] = qd.mul_add(kr[jj], acc[g][jj]);
                    }
                }
            }
            for g in 0..RG.min(rows - r) {
                s[r + g] = acc[g];
            }
            r += RG;
        }
        for r in 0..rows {
            let visible = if causal { (past + r0 + r + 1).saturating_sub(j0).min(nb) } else { nb };
            if visible == 0 {
                continue;
            }
            let sr = &mut s[r];
            for x in sr.iter_mut() {
                *x *= scale;
            }
            for x in &mut sr[visible..] {
                *x = f32::NEG_INFINITY;
            }
            let mut lanes = [f32::NEG_INFINITY; 16];
            for c in sr.chunks_exact(16) {
                for (a, &b) in lanes.iter_mut().zip(c) {
                    *a = a.max(b);
                }
            }
            let mx = lanes.iter().copied().fold(m[r], f32::max);
            let corr = exp(m[r] - mx);
            let mut sums = [0f32; 16];
            for c in sr.chunks_exact_mut(16) {
                for (a, x) in sums.iter_mut().zip(c) {
                    // Masked keys: exp of a huge negative is 0 below.
                    let e = if *x == f32::NEG_INFINITY { 0.0 } else { exp(*x - mx) };
                    *x = e;
                    *a += e;
                }
            }
            l[r] = l[r] * corr + sums.iter().sum::<f32>();
            m[r] = mx;
            // O_r = corr * O_r + sum_j P[r][j] * V_j, the row held locally.
            let mut oa = [0f32; HD];
            let or = &mut o[r * hd..][..hd];
            for (a, &x) in oa[..hd].iter_mut().zip(or.iter()) {
                *a = x * corr;
            }
            for (jj, &pj) in sr[..visible].iter().enumerate() {
                let vr = &v[(j0 + jj) * hd..][..hd];
                for (a, &vv) in oa[..hd].iter_mut().zip(vr) {
                    *a = pj.mul_add(vv, *a);
                }
            }
            or.copy_from_slice(&oa[..hd]);
        }
        j0 += nb;
    }
    for r in 0..rows {
        let inv = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
        for x in &mut o[r * hd..][..hd] {
            *x *= inv;
        }
    }
}

/// `e^x` for `x <= 0` (scores minus the running max), branch-free so the
/// loops above vectorise; `-inf` → 0. Cephes-style range reduction and a
/// degree-6 polynomial: relative error ~2 ulp over the range softmax uses.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut y = 1.987_569_1e-4_f32;
    y = y.mul_add(r, 1.398_199_9e-3);
    y = y.mul_add(r, 8.333_452e-3);
    y = y.mul_add(r, 4.166_579_6e-2);
    y = y.mul_add(r, 1.666_666_5e-1);
    y = y.mul_add(r, 5e-1);
    y = (y * r).mul_add(r, r) + 1.0;
    // n in [-126, 0]: build 2^n from the exponent bits.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bits = ((n as i32 + 127) as u32) << 23;
    y * f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(q: &[f32], k: &[f32], v: &[f32], [b, nh, t, hd]: [usize; 4], [nkv, kv]: [usize; 2], scale: f32, causal: bool) -> Vec<f64> {
        let group = nh / nkv;
        let past = kv - t;
        let mut out = vec![0f64; b * nh * t * hd];
        for bi in 0..b {
            for h in 0..nh {
                let kh = bi * nkv + h / group;
                for i in 0..t {
                    let vis = if causal { past + i + 1 } else { kv };
                    let qr = &q[((bi * nh + h) * t + i) * hd..][..hd];
                    let sc: Vec<f64> = (0..vis)
                        .map(|j| qr.iter().zip(&k[(kh * kv + j) * hd..][..hd]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * f64::from(scale))
                        .collect();
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                    let den: f64 = w.iter().sum();
                    for d in 0..hd {
                        out[((bi * nh + h) * t + i) * hd + d] = w.iter().enumerate().map(|(j, wj)| wj * f64::from(v[(kh * kv + j) * hd + d])).sum::<f64>() / den;
                    }
                }
            }
        }
        out
    }

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                #[allow(clippy::cast_precision_loss)]
                let u = s as f32 / u32::MAX as f32;
                u.mul_add(4.0, -2.0)
            })
            .collect()
    }

    #[test]
    fn matches_exact_softmax_causal_and_full() {
        for &(b, nh, nkv, t, kv, hd, causal) in &[
            (1, 4, 2, 70, 70, 64, true),
            (1, 6, 1, 37, 101, 128, true),
            (1, 2, 2, 9, 9, 96, true),
            (1, 4, 2, 33, 200, 32, true),
            (2, 2, 1, 1, 130, 16, false),
            (1, 6, 3, 5, 5, 8, false),
        ] {
            let q = data(b * nh * t * hd, 1);
            let k = data(b * nkv * kv * hd, 2);
            let v = data(b * nkv * kv * hd, 3);
            let scale = 1.0 / (hd as f32).sqrt();
            let got = attend_host(&q, &k, &v, [b, nh, t, hd], [nkv, kv], scale, causal);
            let want = reference(&q, &k, &v, [b, nh, t, hd], [nkv, kv], scale, causal);
            let err = got.iter().zip(&want).map(|(&g, &w)| (f64::from(g) - w).abs()).fold(0f64, f64::max);
            assert!(err < 2e-5, "shape {:?}: max err {err}", (b, nh, nkv, t, kv, hd, causal));
        }
    }

    #[test]
    fn exp_is_accurate() {
        for i in 0..2000 {
            let x = -(i as f32) * 0.05;
            let rel = ((f64::from(exp(x)) - f64::from(x).exp()) / f64::from(x).exp()).abs();
            assert!(rel < 1e-6 || x < -80.0, "exp({x}) rel err {rel}");
        }
    }
}
