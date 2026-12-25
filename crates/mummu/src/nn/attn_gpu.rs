//! Fused attention on the accelerator: `softmax(q·kᵀ·scale + causal) · v`
//! in one tiled kernel, never materialising the `[t, kv]` score matrix.
//!
//! The materialised path ([`super::GqaAttention::forward_folded`]'s
//! reference) repeats each KV head `group` times, writes `nh·t·kv` f32
//! scores, runs softmax over them and reads them back for the value matmul:
//! at a 4096-token prefill that is ~800 MB of scores per layer. This kernel
//! streams K/V once per block of query rows instead (flash-attention's
//! online softmax), in f32 throughout:
//!
//! - **Rows.** A workgroup owns `planes × rows_per_plane` query rows of one
//!   KV head. Rows are numbered `i · group + h` (query position major, the
//!   group's heads minor), so every row of a block reads the same K/V tile —
//!   GQA/MQA sharing is the layout, not a `repeat_kv` copy — and a causal
//!   block's rows sit at neighbouring positions, so whole tiles past the
//!   block's last position are skipped.
//! - **Tiles.** 32 keys per tile, one per lane: a lane computes its key's
//!   score for each of its plane's rows (q broadcast from shared memory,
//!   K rows padded against bank conflicts), the plane max/sum give the
//!   online-softmax update, and the value product hands each lane `hd/32`
//!   output dims with the probabilities shuffled across the plane.
//! - **Split-K.** Decode has one row per head: too few workgroups to fill
//!   the card. The key range then splits over `splits` workgroups that
//!   write partial `(acc, max, sum)`, merged by a second kernel.
//!
//! Launch shape (planes, rows per plane, splits) is timed once per shape
//! bucket on the device. Whether the fused kernel or the materialised path
//! runs at all is a timing race too ([`super::attention`]'s
//! `fused_wins`), and the kernel's arithmetic is checked against the exact
//! reference in this module's tests (same math, f32, only summation order
//! differs — `|Δ| ≲ 1e-5` relative).

use burn::backend::Backend;
use burn::backend::backend_extension;
use burn::backend::tensor::FloatTensor;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::tensor::{DType, Device, Tensor};

use super::attention::Sight;

/// Largest head width the kernels take (shared memory: a tile of 32 keys, and
/// its values up to [`STAGED_VALUES`], plus the block's queries must fit
/// 48 KiB).
pub const MAX_HEAD_DIM: usize = 256;
/// Widest head whose values are staged beside its keys; wider ones are read
/// by each plane.
#[cfg(feature = "cuda")]
const STAGED_VALUES: usize = 128;

/// Can `device` run the fused kernel for heads of width `hd`?
#[must_use]
pub fn supported(device: &Device, hd: usize) -> bool {
    super::kquant_gpu::supported(device) && hd <= MAX_HEAD_DIM && hd.is_multiple_of(32)
}

/// Fused attention: `q [b, nh, t, hd]`, `k`/`v [b, nkv, kv, hd]` (any float
/// dtype; computed in f32) → `[b, nh, t, hd]` f32. Query `i` is at
/// position `kv - t + i` of what `sight` lets it see.
///
/// # Panics
///
/// If `nh` is not a multiple of `nkv` or the head is wider than
/// [`MAX_HEAD_DIM`].
#[must_use]
pub fn attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32, sight: Sight) -> Tensor<4> {
    let [_, nh, _, hd] = q.dims();
    let [_, nkv, _, _] = k.dims();
    assert!(nkv >= 1 && nh.is_multiple_of(nkv), "fused attention: {nh} heads over {nkv} KV heads");
    assert!(hd <= MAX_HEAD_DIM && hd.is_multiple_of(32), "fused attention: head dim {hd}");
    let f32 = burn::tensor::FloatDType::F32;
    let (q, k, v) = (q.cast(f32), k.cast(f32), v.cast(f32));
    debug_assert_eq!(q.dtype(), DType::F32);
    Tensor::from_dispatch(<burn::backend::Dispatch as AttnGpuOps>::fused_attention(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        scale,
        sight,
    ))
}

/// Can the tensor-core kernel ([`attention_mma`]) take heads of width `hd`?
#[must_use]
pub fn mma_supported(device: &Device, hd: usize) -> bool {
    supported(device, hd)
}

/// [`attention`] on the tensor cores: q (pre-scaled), K and V rounded to
/// f16 in shared memory, `q·kᵀ` and `p·v` as 16×16×16 `mma` tiles with f32
/// accumulation, the online softmax and the output in f32. The output is
/// `[b, t, nh, hd]`, as the output projection reads it. Same row numbering
/// and causal convention as [`attention`] (any cached past).
///
/// Lossy (f16 operands): only offered where auto's judge accepted the
/// `gpu-prefill-half` switch ([`crate::flex::switches::half_prefill_on`]).
#[must_use]
pub fn attention_mma(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, scale: f32, sight: Sight) -> Tensor<4> {
    let [_, nh, _, hd] = q.dims();
    let [_, nkv, _, _] = k.dims();
    assert!(nkv >= 1 && nh.is_multiple_of(nkv), "mma attention: {nh} heads over {nkv} KV heads");
    assert!(hd <= MAX_HEAD_DIM && hd.is_multiple_of(32), "mma attention: head dim {hd}");
    let f32 = burn::tensor::FloatDType::F32;
    let (q, k, v) = (q.cast(f32), k.cast(f32), v.cast(f32));
    Tensor::from_dispatch(<burn::backend::Dispatch as AttnGpuOps>::fused_attention_mma(
        q.into_dispatch(),
        k.into_dispatch(),
        v.into_dispatch(),
        scale,
        sight,
    ))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The fused attention op.
pub trait AttnGpuOps: Backend {
    /// See [`attention`].
    fn fused_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self>;
    /// See [`attention_mma`].
    fn fused_attention_mma(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::{AttnGpuOps, STAGED_VALUES, Sight};
    use crate::nn::launch::{self as pick, Like};
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::{empty_device, empty_device_contiguous_dtype}, tensor::CubeTensor};
    use cubecl::cmma::{self, MmaDefinition};
    use cubecl::prelude::*;

    /// Masked-out score (finite: `exp(masked - max)` must not be `0·∞`).
    const NEG: f32 = -1.0e30;

    /// The tile the first row at `at` sees anything of: `from`, or whole tiles
    /// of `tile` keys after it.
    #[cube]
    fn first_tile(from: usize, at: usize, window: usize, tile: usize) -> usize {
        let mut j = from;
        if at + 1 > window + from {
            j = from + (at + 1 - window - from) / tile * tile;
        }
        j
    }

    #[cube]
    fn capped(x: f32, cap: f32) -> f32 {
        cap * f32::tanh(x / cap)
    }

    /// One block of rows over keys `[split·span, (split+1)·span)`.
    ///
    /// `q [b·nh, t, hd]`, `k`/`v [b·nkv, kv, hd]` (contiguous), `out` either
    /// the final `[b·nh, t, hd]` (`splits == 1`) or partial accumulators
    /// `[splits, b·nkv, rows, hd]` with `ml [splits, b·nkv, rows, 2]`.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn flash_kernel(
        q: &Tensor<f32>,
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        out: &mut Tensor<f32>,
        ml: &mut Tensor<f32>,
        scale: f32,
        group: u32,
        span: u32,
        t: u32,
        kv: u32,
        nb: u32,
        window: u32,
        cap: f32,
        #[comptime] hd: u32,
        #[comptime] planes: u32,
        #[comptime] qr: u32,
        #[comptime] causal: bool,
        #[comptime] banded: bool,
        #[comptime] caps: bool,
        #[comptime] split: bool,
    ) {
        let hd_u = comptime!(hd as usize);
        let qr_u = comptime!(qr as usize);
        let br = comptime!((planes * qr) as usize);
        let per_lane = comptime!((hd / 32) as usize);
        let kpitch = comptime!((hd + 1) as usize);
        let group = usize::cast_from(group);
        let t = usize::cast_from(t);
        let kv = usize::cast_from(kv);
        let nb = usize::cast_from(nb);
        let window = usize::cast_from(window);
        let past = kv - t;
        let rows = t * group;
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let unit = plane * 32 + lane;
        let n_units = comptime!((planes * 32) as usize);
        let bkv = usize::cast_from(CUBE_POS_Y);
        let r0 = usize::cast_from(CUBE_POS_X) * br;
        let mut qs = Shared::<[f32]>::new_slice(comptime!((planes * qr * hd) as usize));
        let mut ks = Shared::<[f32]>::new_slice(comptime!((32 * (hd + 1)) as usize));
        let staged = comptime!(hd as usize <= STAGED_VALUES);
        let mut vs = Shared::<[f32]>::new_slice(comptime!(if hd as usize <= STAGED_VALUES { (32 * hd) as usize } else { 1 }));

        // Block's queries, pre-scaled.
        let mut idx = unit;
        while idx < br * hd_u {
            let rl = idx / hd_u;
            let d = idx % hd_u;
            let r = r0 + rl;
            let mut val = 0.0f32;
            if r < rows {
                let i = r / group;
                let h = bkv * group + r % group;
                val = q[(h * t + i) * hd_u + d] * scale;
            }
            qs[idx] = val;
            idx += n_units;
        }

        // Key range: this split's span, cut at the block's last visible key.
        let split_id = usize::cast_from(CUBE_POS_Z);
        let span = usize::cast_from(span);
        let k_begin = split_id * span;
        let mut k_end = k_begin + span;
        if k_end > kv {
            k_end = kv;
        }
        if comptime!(causal) {
            let mut last_r = r0 + br - 1;
            if last_r >= rows {
                last_r = rows - 1;
            }
            let lim = past + last_r / group + 1;
            if k_end > lim {
                k_end = lim;
            }
        }

        let mut m = Array::<f32>::new(qr_u);
        let mut l = Array::<f32>::new(qr_u);
        let mut acc = Array::<f32>::new(comptime!(qr_u * per_lane));
        let mut qpos = Array::<usize>::new(qr_u);
        #[unroll]
        for a in 0..qr_u {
            m[a] = NEG;
            l[a] = 0.0f32;
            let r = r0 + plane * qr_u + a;
            qpos[a] = past + r / group;
            #[unroll]
            for j in 0..per_lane {
                acc[a * per_lane + j] = 0.0f32;
            }
        }
        let kbase = bkv * kv * hd_u;
        sync_cube();

        let mut j0 = k_begin;
        if comptime!(banded) {
            j0 = first_tile(k_begin, past + r0 / group, window, 32usize);
        }
        while j0 < k_end {
            // K/V tile (zero past the end).
            let mut e = unit;
            while e < 32 * hd_u {
                let key = e / hd_u;
                let d = e % hd_u;
                let j = j0 + key;
                let mut kx = 0.0f32;
                let mut vx = 0.0f32;
                if j < k_end {
                    kx = k[kbase + j * hd_u + d];
                    if comptime!(staged) {
                        vx = v[kbase + j * hd_u + d];
                    }
                }
                ks[key * kpitch + d] = kx;
                if comptime!(staged) {
                    vs[e] = vx;
                }
                e += n_units;
            }
            sync_cube();

            // Scores: lane = key.
            let mut s = Array::<f32>::new(qr_u);
            #[unroll]
            for a in 0..qr_u {
                s[a] = 0.0f32;
            }
            let qrow = plane * qr_u * hd_u;
            for d in 0..hd_u {
                let kx = ks[lane * kpitch + d];
                #[unroll]
                for a in 0..qr_u {
                    s[a] += qs[qrow + a * hd_u + d] * kx;
                }
            }
            let j = j0 + lane;
            let mut p = Array::<f32>::new(qr_u);
            #[unroll]
            for a in 0..qr_u {
                let mut lim = k_end;
                if comptime!(causal) {
                    let qp = qpos[a] + 1;
                    if qp < lim {
                        lim = qp;
                    }
                }
                let mut ok = j < lim;
                if comptime!(banded) {
                    ok = ok && j + window > qpos[a];
                }
                let mut score = s[a];
                if comptime!(caps) {
                    score = capped(score, cap);
                }
                let sv = select(ok, score, NEG);
                let mt = plane_max(sv);
                let m_new = f32::max(m[a], mt);
                let corr = f32::exp(m[a] - m_new);
                let pv = select(ok, f32::exp(sv - m_new), 0.0f32);
                l[a] = l[a] * corr + plane_sum(pv);
                m[a] = m_new;
                p[a] = pv;
                #[unroll]
                for jj in 0..per_lane {
                    acc[a * per_lane + jj] *= corr;
                }
            }

            // Values: lane = output dims lane + 32·jj.
            for key in 0..32u32 {
                let mut pk = Array::<f32>::new(qr_u);
                #[unroll]
                for a in 0..qr_u {
                    pk[a] = plane_shuffle(p[a], key);
                }
                let key = usize::cast_from(key);
                #[unroll]
                for jj in 0..per_lane {
                    let mut vx = 0.0f32;
                    if comptime!(staged) {
                        vx = vs[key * hd_u + lane + jj * 32];
                    } else if j0 + key < k_end {
                        vx = v[kbase + (j0 + key) * hd_u + lane + jj * 32];
                    }
                    #[unroll]
                    for a in 0..qr_u {
                        acc[a * per_lane + jj] += pk[a] * vx;
                    }
                }
            }
            sync_cube();
            j0 += 32;
        }

        #[unroll]
        for a in 0..qr_u {
            let r = r0 + plane * qr_u + a;
            if r < rows {
                if comptime!(split) {
                    let prow = (split_id * nb + bkv) * rows + r;
                    #[unroll]
                    for jj in 0..per_lane {
                        out[prow * hd_u + lane + jj * 32] = acc[a * per_lane + jj];
                    }
                    if lane == 0 {
                        ml[prow * 2] = m[a];
                        ml[prow * 2 + 1] = l[a];
                    }
                } else {
                    let i = r / group;
                    let h = bkv * group + r % group;
                    let inv = 1.0f32 / l[a];
                    #[unroll]
                    for jj in 0..per_lane {
                        out[(h * t + i) * hd_u + lane + jj * 32] = acc[a * per_lane + jj] * inv;
                    }
                }
            }
        }
    }

    /// The tensor-core variant of [`flash_kernel`]: a workgroup of `planes`
    /// planes owns `16·planes` rows of one KV head (same row numbering);
    /// each plane owns 16 rows. Per 32-key tile: K/V staged as f16, the
    /// plane's 16×32 scores as two `mma` accumulators (f32) bounced through
    /// shared memory for the online softmax (lane = key, as in
    /// [`flash_kernel`]), `p` written back as f16, and `p·v` per 16-wide
    /// slice of the head bounced into each lane's f32 output registers,
    /// rescaled there. No split-K (prefill only).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn mma_flash_kernel(
        q: &Tensor<f32>,
        k: &Tensor<f32>,
        v: &Tensor<f32>,
        out: &mut Tensor<f32>,
        scale: f32,
        heads: u32,
        group: u32,
        t: u32,
        kv: u32,
        window: u32,
        cap: f32,
        #[comptime] hd: u32,
        #[comptime] planes: u32,
        #[comptime] causal: bool,
        #[comptime] banded: bool,
        #[comptime] caps: bool,
    ) {
        let window = usize::cast_from(window);
        let hd_u = comptime!(hd as usize);
        let br = comptime!((planes * 16) as usize);
        let nchunk = comptime!((hd / 16) as usize);
        let per = comptime!((hd / 2) as usize);
        let nh = usize::cast_from(heads);
        let group = usize::cast_from(group);
        let t = usize::cast_from(t);
        let kv = usize::cast_from(kv);
        let past = kv - t;
        let rows = t * group;
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let unit = plane * 32 + lane;
        let n_units = comptime!((planes * 32) as usize);
        let bkv = usize::cast_from(CUBE_POS_Y);
        let r0 = usize::cast_from(CUBE_POS_X) * br;
        let qs_len = comptime!((planes * 16 * hd) as usize);
        let kv_len = comptime!((32 * hd) as usize);
        let ss_len = comptime!((planes * 16 * 32) as usize);
        let mut qs = Shared::<[half::f16]>::new_slice(qs_len);
        let mut ks = Shared::<[half::f16]>::new_slice(kv_len);
        let mut vs = Shared::<[half::f16]>::new_slice(kv_len);
        let mut ss = Shared::<[f32]>::new_slice(ss_len);
        let mut ps = Shared::<[half::f16]>::new_slice(ss_len);

        // Block's queries, pre-scaled, as f16.
        let mut idx = unit;
        while idx < br * hd_u {
            let rl = idx / hd_u;
            let d = idx % hd_u;
            let r = r0 + rl;
            let mut val = 0.0f32;
            if r < rows {
                let i = r / group;
                let h = bkv * group + r % group;
                val = q[(h * t + i) * hd_u + d] * scale;
            }
            qs[idx] = half::f16::cast_from(val);
            idx += n_units;
        }

        let mut k_end = kv;
        if comptime!(causal) {
            let mut last_r = r0 + br - 1;
            if last_r >= rows {
                last_r = rows - 1;
            }
            let lim = past + last_r / group + 1;
            if k_end > lim {
                k_end = lim;
            }
        }

        let p0 = plane * 16;
        let mut m = Array::<f32>::new(16usize);
        let mut l = Array::<f32>::new(16usize);
        let mut corr = Array::<f32>::new(16usize);
        let mut qlim = Array::<usize>::new(16usize);
        #[unroll]
        for a in 0..16usize {
            m[a] = NEG;
            l[a] = 0.0f32;
            corr[a] = 1.0f32;
            qlim[a] = past + (r0 + p0 + a) / group + 1;
        }
        let mut o = Array::<f32>::new(per);
        #[unroll]
        for e in 0..per {
            o[e] = 0.0f32;
        }
        let kbase = bkv * kv * hd_u;
        sync_cube();

        let mut j0 = 0usize;
        if comptime!(banded) {
            j0 = first_tile(0usize, past + r0 / group, window, 32usize);
        }
        while j0 < k_end {
            let mut e = unit;
            while e < kv_len {
                let j = j0 + e / hd_u;
                let mut kx = 0.0f32;
                let mut vx = 0.0f32;
                if j < k_end {
                    kx = k[kbase + j0 * hd_u + e];
                    vx = v[kbase + j0 * hd_u + e];
                }
                ks[e] = half::f16::cast_from(kx);
                vs[e] = half::f16::cast_from(vx);
                e += n_units;
            }
            sync_cube();

            // Scores: 16 rows x 32 keys, two 16x16 tiles.
            #[unroll]
            for n in 0..2usize {
                let acc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0f32);
                #[unroll]
                for c in 0..nchunk {
                    let a = cmma::Matrix::<half::f16>::from_slice(
                        cmma::MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                        &qs.slice(p0 * hd_u + c * 16, qs_len),
                        hd,
                    );
                    let b = cmma::Matrix::<half::f16>::from_slice(
                        cmma::MatrixIdent::B,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::ColMajor,
                        &ks.slice(n * 16 * hd_u + c * 16, kv_len),
                        hd,
                    );
                    cmma::execute(&a, &b, &acc, &acc);
                }
                cmma::store(&mut ss.slice_mut(p0 * 32 + n * 16, ss_len), &acc, 32, cmma::MatrixLayout::RowMajor);
            }
            sync_cube();

            // Online softmax, lane = key.
            let j = j0 + lane;
            #[unroll]
            for a in 0..16usize {
                let mut lim = k_end;
                if comptime!(causal) {
                    if qlim[a] < lim {
                        lim = qlim[a];
                    }
                }
                let mut ok = j < lim;
                if comptime!(banded) {
                    ok = ok && j + window >= qlim[a];
                }
                let mut score = ss[(p0 + a) * 32 + lane];
                if comptime!(caps) {
                    score = capped(score, cap);
                }
                let sv = select(ok, score, NEG);
                let mt = plane_max(sv);
                let m_new = f32::max(m[a], mt);
                let cf = f32::exp(m[a] - m_new);
                let pv = select(ok, f32::exp(sv - m_new), 0.0f32);
                l[a] = l[a] * cf + plane_sum(pv);
                m[a] = m_new;
                corr[a] = cf;
                ps[(p0 + a) * 32 + lane] = half::f16::cast_from(pv);
            }
            sync_cube();

            // Values: per 16-wide head slice, p (16x32) . v (32x16).
            #[unroll]
            for c in 0..nchunk {
                let acc = cmma::Matrix::<f32>::from_value(cmma::MatrixIdent::Accumulator, 16usize, 16usize, 16usize, cmma::MatrixLayout::Undefined, 0.0f32);
                #[unroll]
                for kk in 0..2usize {
                    let a = cmma::Matrix::<half::f16>::from_slice(
                        cmma::MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                        &ps.slice(p0 * 32 + kk * 16, ss_len),
                        32,
                    );
                    let b = cmma::Matrix::<half::f16>::from_slice(
                        cmma::MatrixIdent::B,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                        &vs.slice(kk * 16 * hd_u + c * 16, kv_len),
                        hd,
                    );
                    cmma::execute(&a, &b, &acc, &acc);
                }
                cmma::store(&mut ss.slice_mut(p0 * 32, ss_len), &acc, 16, cmma::MatrixLayout::RowMajor);
                sync_cube();
                #[unroll]
                for jj in 0..8usize {
                    let e = lane * 8 + jj;
                    let row = e / 16;
                    o[c * 8 + jj] = o[c * 8 + jj] * corr[row] + ss[p0 * 32 + e];
                }
                sync_cube();
            }
            j0 += 32;
        }

        #[unroll]
        for c in 0..nchunk {
            #[unroll]
            for jj in 0..8usize {
                let e = lane * 8 + jj;
                let row = e / 16;
                let col = e % 16;
                let r = r0 + p0 + row;
                if r < rows {
                    let i = r / group;
                    let h = bkv * group + r % group;
                    out[((h / nh * t + i) * nh + h % nh) * hd_u + c * 16 + col] = o[c * 8 + jj] / l[row];
                }
            }
        }
    }

    /// Merge `splits` partials: one unit per (row, dim).
    #[cube(launch)]
    fn combine_kernel(part: &Tensor<f32>, ml: &Tensor<f32>, out: &mut Tensor<f32>, splits: u32, group: u32, t: u32, #[comptime] hd: u32) {
        let hd_u = comptime!(hd as usize);
        let splits = usize::cast_from(splits);
        let group = usize::cast_from(group);
        let t = usize::cast_from(t);
        let rows = t * group;
        let total = ml.shape(0) / splits / 2;
        let id = ABSOLUTE_POS;
        if id < total * hd_u {
            let prow = id / hd_u;
            let d = id % hd_u;
            let mut mx = ml[prow * 2];
            for s in 1..splits {
                mx = f32::max(mx, ml[(s * total + prow) * 2]);
            }
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for s in 0..splits {
                let row = s * total + prow;
                let w = f32::exp(ml[row * 2] - mx);
                num += w * part[row * hd_u + d];
                den += w * ml[row * 2 + 1];
            }
            let bkv = prow / rows;
            let r = prow % rows;
            let i = r / group;
            let h = bkv * group + r % group;
            out[(h * t + i) * hd_u + d] = num / den;
        }
    }

    /// `k` `[h, kv, hd]` as f16, and `v` as f16 with keys and head dimensions
    /// swapped, `[h, hd, kvp]`: the order [`mma_tiles_kernel`]'s operands are
    /// read in. `kvp` is `kv` rounded up to whole 16-key tiles. Within a tile
    /// the four keys lane `t` of a quad multiplies (`2t, 2t+1, 2t+8, 2t+9`)
    /// lie together.
    #[cube(launch)]
    fn kv_prep_kernel(
        k: &Tensor<Vector<f32, Const<4>>>,
        v: &Tensor<f32>,
        k16: &mut Tensor<Vector<half::f16, Const<4>>>,
        v16: &mut Tensor<Vector<half::f16, Const<4>>>,
        kv: u32,
        kvp: u32,
        #[comptime] hd: usize,
    ) {
        let kv = usize::cast_from(kv);
        let kvp = usize::cast_from(kvp);
        let id = ABSOLUTE_POS;
        if id < k16.len() {
            k16[id] = Vector::cast_from(k[id]);
        }
        if id < v16.len() {
            let c = id % (kvp / 4);
            let row = id / (kvp / 4);
            let d = row % hd;
            let h = row / hd;
            let key = c / 4 * 16 + c % 4 * 2;
            let mut out = Vector::<half::f16, Const<4>>::new(half::f16::new(0.0f32));
            #[unroll]
            for e in 0..4usize {
                let j = key + comptime!(e / 2 * 8 + e % 2);
                if j < kv {
                    out.insert(e, half::f16::cast_from(v[(h * kv + j) * hd + d]));
                }
            }
            v16[id] = out;
        }
    }

    /// Reduce over the four lanes of each quad.
    #[cube]
    fn quad_max(v: f32) -> f32 {
        let a = f32::max(v, plane_shuffle_xor(v, 1u32));
        f32::max(a, plane_shuffle_xor(a, 2u32))
    }
    #[cube]
    fn quad_sum(v: f32) -> f32 {
        let a = v + plane_shuffle_xor(v, 1u32);
        a + plane_shuffle_xor(a, 2u32)
    }

    /// The tensor-core kernel with everything that belongs to a row in
    /// registers. A plane owns 16 query rows (numbered as in
    /// [`flash_kernel`]): their queries are `mma` operands from the start of
    /// the block to its end, the scores come back as accumulators, and since
    /// an accumulator gives a lane the same rows and keys as a left operand
    /// takes, the probabilities are the operand of the value product as they
    /// are. Only the K and V of a key tile (`kt` keys) are staged, once for
    /// the workgroup, already in the operands' order ([`kv_prep_kernel`]).
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn mma_tiles_kernel(
        q: &Tensor<Vector<f32, Const<4>>>,
        k: &Tensor<Vector<half::f16, Const<4>>>,
        v: &Tensor<Vector<half::f16, Const<4>>>,
        out: &mut Tensor<f32>,
        scale: f32,
        heads: u32,
        group: u32,
        t: u32,
        kv: u32,
        kvp: u32,
        window: u32,
        cap: f32,
        #[comptime] hd: usize,
        #[comptime] planes: usize,
        #[comptime] kt: usize,
        #[comptime] causal: bool,
        #[comptime] banded: bool,
        #[comptime] caps: bool,
    ) {
        let window = usize::cast_from(window);
        let def = MmaDefinition::<half::f16, half::f16, f32>::new(16usize, 8usize, 16usize);
        let nh = usize::cast_from(heads);
        let group = usize::cast_from(group);
        let t = usize::cast_from(t);
        let kv = usize::cast_from(kv);
        let kvp = usize::cast_from(kvp);
        let past = kv - t;
        let rows = t * group;
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let unit = plane * 32 + lane;
        let n_units = comptime!(planes * 32);
        // The lane's place in its quad, and the quad.
        let tl = lane % 4;
        let quad = lane / 4;
        let bkv = usize::cast_from(CUBE_POS_Y);
        let r0 = usize::cast_from(CUBE_POS_X) * comptime!(planes * 16);
        // Rows of 4-value words, padded so that the eight rows one load
        // touches lie in different banks.
        let kw = comptime!(hd / 4);
        let kp = comptime!(hd / 4 + 4);
        let vw = comptime!(kt / 4);
        let vp = comptime!(kt / 4 + 4);
        let mut ks = Shared::<[Vector<half::f16, Const<4>>]>::new_slice(comptime!(kt * (hd / 4 + 4)));
        let mut vs = Shared::<[Vector<half::f16, Const<4>>]>::new_slice(comptime!(hd * (kt / 4 + 4)));

        // This lane's two rows: where their query is and their output goes, the
        // keys they see.
        let mut place = Array::<usize>::new(2usize);
        let mut from = Array::<usize>::new(2usize);
        let mut lim = Array::<usize>::new(2usize);
        let mut live = Array::<bool>::new(2usize);
        let mut m = Array::<f32>::new(2usize);
        let mut l = Array::<f32>::new(2usize);
        #[unroll]
        for h in 0..2usize {
            let r = r0 + plane * 16 + 8 * h + quad;
            let ok = r < rows;
            let r = select(ok, r, 0usize);
            let i = r / group;
            let head = bkv * group + r % group;
            from[h] = (head * t + i) * hd;
            place[h] = ((head / nh * t + i) * nh + head % nh) * hd;
            live[h] = ok;
            let mut see = kv;
            if comptime!(causal) {
                see = past + i + 1;
            }
            lim[h] = see;
            m[h] = NEG;
            l[h] = 0.0f32;
        }
        let mut qa = Sequence::<Array<Vector<half::f16, Const<2>>>>::new();
        #[unroll]
        for c in 0..comptime!(hd / 16) {
            let mut a = Array::<Vector<half::f16, Const<2>>>::new(4usize);
            #[unroll]
            for h in 0..2usize {
                let x = q[from[h] / 4 + 4 * c + tl];
                #[unroll]
                for i in 0..2usize {
                    let mut e = Vector::<half::f16, Const<2>>::empty();
                    e.insert(0usize, half::f16::cast_from(x.extract(comptime!(2 * i)) * scale));
                    e.insert(1usize, half::f16::cast_from(x.extract(comptime!(2 * i + 1)) * scale));
                    a[comptime!(2 * i + h)] = e;
                }
            }
            qa.push(a);
        }
        let mut o = Sequence::<Array<Vector<f32, Const<1>>>>::new();
        #[unroll]
        for _ in 0..comptime!(hd / 8) {
            let mut a = Array::<Vector<f32, Const<1>>>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                a[i] = Vector::new(0.0f32);
            }
            o.push(a);
        }

        // The keys the workgroup's last row sees.
        let mut k_end = kv;
        if comptime!(causal) {
            let end = r0 + comptime!(planes * 16);
            let last = select(end < rows, end, rows) - 1;
            k_end = past + last / group + 1;
        }
        let kbase = bkv * kv * kw;
        let vbase = bkv * hd * (kvp / 4);

        let mut j0 = 0usize;
        if comptime!(banded) {
            j0 = first_tile(0usize, past + r0 / group, window, kt);
        }
        while j0 < k_end {
            // The last tile's operands are read before this one is staged.
            sync_cube();
            let mut e = unit;
            while e < comptime!(kt * hd / 4) {
                let j = e / kw;
                let c = e % kw;
                let mut x = Vector::<half::f16, Const<4>>::new(half::f16::new(0.0f32));
                if j0 + j < kv {
                    x = k[kbase + (j0 + j) * kw + c];
                }
                ks[j * kp + c] = x;
                let d = e / vw;
                let c = e % vw;
                let mut x = Vector::<half::f16, Const<4>>::new(half::f16::new(0.0f32));
                if j0 / 4 + c < kvp / 4 {
                    x = v[vbase + d * (kvp / 4) + j0 / 4 + c];
                }
                vs[d * vp + c] = x;
                e += n_units;
            }
            sync_cube();

            // Scores: 16 rows by `kt` keys.
            let mut s = Sequence::<Array<Vector<f32, Const<1>>>>::new();
            #[unroll]
            for b in 0..comptime!(kt / 8) {
                let mut a = Array::<Vector<f32, Const<1>>>::new(4usize);
                #[unroll]
                for i in 0..4usize {
                    a[i] = Vector::new(0.0f32);
                }
                #[unroll]
                for c in 0..comptime!(hd / 16) {
                    let rb = operand(ks[(8 * b + quad) * kp + 4 * c + tl]);
                    def.execute_inplace(qa.index(c), &rb, &mut a);
                }
                s.push(a);
            }

            // Online softmax over the tile.
            let mut corr = Array::<f32>::new(2usize);
            #[unroll]
            for h in 0..2usize {
                let mut mx = f32::new(NEG);
                #[unroll]
                for b in 0..comptime!(kt / 8) {
                    #[unroll]
                    for i in 0..2usize {
                        let j = j0 + 8 * b + 2 * tl + i;
                        let mut ok = j < lim[h];
                        if comptime!(banded) {
                            ok = ok && j + window >= lim[h];
                        }
                        let mut x = s.index(b)[comptime!(2 * h + i)].extract(0usize);
                        if comptime!(caps) {
                            x = capped(x, cap);
                        }
                        let x = select(ok, x, f32::new(NEG));
                        s.index_mut(b)[comptime!(2 * h + i)] = Vector::new(x);
                        mx = f32::max(mx, x);
                    }
                }
                let new = f32::max(m[h], quad_max(mx));
                corr[h] = f32::exp(m[h] - new);
                m[h] = new;
                let mut sum = 0.0f32;
                #[unroll]
                for b in 0..comptime!(kt / 8) {
                    #[unroll]
                    for i in 0..2usize {
                        let j = j0 + 8 * b + 2 * tl + i;
                        let mut ok = j < lim[h];
                        if comptime!(banded) {
                            ok = ok && j + window >= lim[h];
                        }
                        let x = select(ok, f32::exp(s.index(b)[comptime!(2 * h + i)].extract(0usize) - new), 0.0f32);
                        s.index_mut(b)[comptime!(2 * h + i)] = Vector::new(x);
                        sum += x;
                    }
                }
                l[h] = l[h] * corr[h] + quad_sum(sum);
            }

            // Values: the tile's probabilities as they lie.
            let mut pa = Sequence::<Array<Vector<half::f16, Const<2>>>>::new();
            #[unroll]
            for b in 0..comptime!(kt / 16) {
                let mut a = Array::<Vector<half::f16, Const<2>>>::new(4usize);
                #[unroll]
                for x in 0..2usize {
                    #[unroll]
                    for h in 0..2usize {
                        let mut e = Vector::<half::f16, Const<2>>::empty();
                        e.insert(0usize, half::f16::cast_from(s.index(comptime!(2 * b + x))[comptime!(2 * h)].extract(0usize)));
                        e.insert(1usize, half::f16::cast_from(s.index(comptime!(2 * b + x))[comptime!(2 * h + 1)].extract(0usize)));
                        a[comptime!(2 * x + h)] = e;
                    }
                }
                pa.push(a);
            }
            #[unroll]
            for d in 0..comptime!(hd / 8) {
                #[unroll]
                for i in 0..4usize {
                    let x = o.index(d)[i].extract(0usize) * corr[comptime!(i / 2)];
                    o.index_mut(d)[i] = Vector::new(x);
                }
                #[unroll]
                for b in 0..comptime!(kt / 16) {
                    let rb = operand(vs[(8 * d + quad) * vp + 4 * b + tl]);
                    def.execute_inplace(pa.index(b), &rb, o.index_mut(d));
                }
            }
            j0 += kt;
        }

        #[unroll]
        for d in 0..comptime!(hd / 8) {
            #[unroll]
            for i in 0..4usize {
                if live[comptime!(i / 2)] {
                    out[place[comptime!(i / 2)] + 8 * d + 2 * tl + comptime!(i % 2)] = o.index(d)[i].extract(0usize) / l[comptime!(i / 2)];
                }
            }
        }
    }

    /// A staged word as the lane's right operand.
    #[cube]
    fn operand(x: Vector<half::f16, Const<4>>) -> Array<Vector<half::f16, Const<2>>> {
        let mut b = Array::<Vector<half::f16, Const<2>>>::new(2usize);
        #[unroll]
        for i in 0..2usize {
            let mut e = Vector::<half::f16, Const<2>>::empty();
            e.insert(0usize, x.extract(comptime!(2 * i)));
            e.insert(1usize, x.extract(comptime!(2 * i + 1)));
            b[i] = e;
        }
        b
    }

    /// The window and the cap as the kernels take them (unread without one).
    fn limits(sight: Sight) -> (u32, f32) {
        (sight.window.map_or(0, |w| u32::try_from(w).expect("a window fits u32")), sight.cap.unwrap_or(1.0))
    }

    /// One tensor-core launch. `cfg`: `[planes, keys per tile, 0]` for
    /// [`mma_tiles_kernel`], `[4, 0, 0]` for [`mma_flash_kernel`].
    fn launch_mma<R: CubeRuntime>(q: &CubeTensor<R>, k: &CubeTensor<R>, v: &CubeTensor<R>, out: &CubeTensor<R>, scale: f32, heads: usize, dims: (usize, usize, usize, usize, usize), sight: Sight, cfg: [u32; 3]) {
        let (window, cap) = limits(sight);
        let (bnh, t, bnkv, kv, hd) = dims;
        let (planes, kt) = (cfg[0], cfg[1] as usize);
        let group = bnh / bnkv;
        let client = q.client.clone();
        let count = CubeCount::Static(u32::try_from((t * group).div_ceil(planes as usize * 16)).expect("blocks fit u32"), u32::try_from(bnkv).expect("heads fit u32"), 1);
        let dim = CubeDim::new_2d(32, planes);
        let (q, k, v, out) = (q.clone(), k.clone(), v.clone(), out.clone().into_tensor_arg());
        if kt == 0 {
            mma_flash_kernel::launch::<R>(&client, count, dim, q.into_tensor_arg(), k.into_tensor_arg(), v.into_tensor_arg(), out, scale, heads as u32, group as u32, t as u32, kv as u32, window, cap, hd as u32, planes, sight.causal, sight.window.is_some(), sight.cap.is_some());
            return;
        }
        let kvp = kv.next_multiple_of(16);
        let half = |shape: Shape| empty_device::<R, half::f16>(client.clone(), q.device.clone(), shape);
        let (k16, v16) = (half(Shape::new([bnkv, kv, hd])), half(Shape::new([bnkv, hd, kvp])));
        kv_prep_kernel::launch::<R>(
            &client,
            CubeCount::Static(u32::try_from((bnkv * kvp * hd / 4).div_ceil(256)).expect("units fit u32"), 1, 1),
            CubeDim::new_1d(256),
            k.into_tensor_arg(),
            v.into_tensor_arg(),
            k16.clone().into_tensor_arg(),
            v16.clone().into_tensor_arg(),
            kv as u32,
            kvp as u32,
            hd,
        );
        mma_tiles_kernel::launch::<R>(
            &client,
            count,
            dim,
            q.into_tensor_arg(),
            k16.into_tensor_arg(),
            v16.into_tensor_arg(),
            out,
            scale,
            heads as u32,
            group as u32,
            t as u32,
            kv as u32,
            kvp as u32,
            window,
            cap,
            hd,
            planes as usize,
            kt,
            sight.causal,
            sight.window.is_some(),
            sight.cap.is_some(),
        );
    }

    /// (planes, rows per plane, splits).
    type Config = (u32, u32, u32);
    type Key = (String, usize, usize, usize, usize, usize, usize);

    fn smem_ok(hd: u32, planes: u32, qr: u32) -> bool {
        let values = if hd as usize <= STAGED_VALUES { 32 * hd } else { 1 };
        (planes * qr * hd + 32 * (hd + 1) + values) * 4 <= 48 * 1024
    }

    /// Bucket a length to its power of two (the tuned config holds across
    /// the bucket).
    fn bucket(n: usize) -> usize {
        n.next_power_of_two()
    }

    fn launch<R: CubeRuntime>(
        q: &CubeTensor<R>,
        k: &CubeTensor<R>,
        v: &CubeTensor<R>,
        out: &CubeTensor<R>,
        scale: f32,
        dims: (usize, usize, usize, usize, usize),
        sight: Sight,
        cfg: Config,
    ) {
        let (window, cap) = limits(sight);
        let (bnh, t, bnkv, kv, hd) = dims;
        let group = bnh / bnkv;
        let (planes, qr, splits) = cfg;
        let rows = t * group;
        let br = (planes * qr) as usize;
        let client = q.client.clone();
        let span = kv.div_ceil(splits as usize).next_multiple_of(32);
        let splits = kv.div_ceil(span).max(1) as u32;
        let count = CubeCount::Static(u32::try_from(rows.div_ceil(br)).expect("blocks fit u32"), u32::try_from(bnkv).expect("heads fit u32"), splits);
        let dim = CubeDim::new_2d(32, planes);
        let hd32 = hd as u32;
        if splits == 1 {
            flash_kernel::launch::<R>(
                &client,
                count,
                dim,
                q.clone().into_tensor_arg(),
                k.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                scale,
                group as u32,
                span as u32,
                t as u32,
                kv as u32,
                bnkv as u32,
                window,
                cap,
                hd32,
                planes,
                qr,
                sight.causal,
                sight.window.is_some(),
                sight.cap.is_some(),
                false,
            );
        } else {
            let s = splits as usize;
            let part = empty_device::<R, f32>(client.clone(), q.device.clone(), Shape::new([s * bnkv * rows, hd]));
            let ml = empty_device::<R, f32>(client.clone(), q.device.clone(), Shape::new([s * bnkv * rows * 2]));
            flash_kernel::launch::<R>(
                &client,
                count,
                dim,
                q.clone().into_tensor_arg(),
                k.clone().into_tensor_arg(),
                v.clone().into_tensor_arg(),
                part.clone().into_tensor_arg(),
                ml.clone().into_tensor_arg(),
                scale,
                group as u32,
                span as u32,
                t as u32,
                kv as u32,
                bnkv as u32,
                window,
                cap,
                hd32,
                planes,
                qr,
                sight.causal,
                sight.window.is_some(),
                sight.cap.is_some(),
                true,
            );
            let units = bnkv * rows * hd;
            combine_kernel::launch::<R>(
                &client,
                CubeCount::Static(u32::try_from(units.div_ceil(256)).expect("units fit u32"), 1, 1),
                CubeDim::new_1d(256),
                part.into_tensor_arg(),
                ml.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                splits,
                group as u32,
                t as u32,
                hd32,
            );
        }
    }

    /// The launch shapes worth timing for `key`.
    fn candidates(key: &Key) -> Vec<Config> {
        let (_, hd, group, t, kv, heads, _) = *key;
        let rows = t * group;
        let mut cands = Vec::new();
        for planes in [2u32, 4, 8] {
            for qr in [1u32, 2, 4, 8] {
                let br = (planes * qr) as usize;
                if !smem_ok(hd as u32, planes, qr) || (br > 2 * rows && !(planes == 2 && qr == 1)) {
                    continue;
                }
                let blocks = rows.div_ceil(br) * heads;
                // Split the keys when the blocks alone leave the card idle.
                let mut splits = vec![1u32];
                if blocks < 256 {
                    for s in [4u32, 8, 16, 32, 64] {
                        if (s as usize) * 32 < kv {
                            splits.push(s);
                        }
                    }
                }
                for s in splits {
                    cands.push((planes, qr, s));
                }
            }
        }
        cands
    }

    /// The launch shape for `key`, raced once per machine ([`pick`]). `run`
    /// launches on the caller's tensors, `later` on buffers of its own.
    fn config_for<R: CubeRuntime>(client: &ComputeClient<R>, key: Key, run: &dyn Fn(Config), later: impl FnOnce() -> (u64, MakeRun)) -> Config {
        #[cfg(test)]
        if let Some(c) = *super::FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return c;
        }
        let (device, hd, group, t, kv, heads, sight) = key.clone();
        let shape = pick::Shape { kernel: "attention-v1", device, dims: [hd, group, t, kv, heads, sight, 0, 0] };
        let race = {
            let key = key.clone();
            move |client: &ComputeClient<R>, timer: &pick::Timer<'_>, run: &dyn Fn(Config)| {
                let reps = if t * kv > 1 << 22 { 1 } else { 3 };
                let cands = candidates(&key).into_iter().map(|(p, q, s)| [p, q, s]);
                let best = timer.fastest(cands, reps, &|c| run((c[0], c[1], c[2])), &|| {
                    let _ = cubecl::future::block_on(client.sync());
                })?;
                eprintln!(
                    "[mummu] fused attention hd {hd} group {group} t~{t} kv~{kv}: {} planes x {} rows, {} splits at {:.3} ms",
                    best.0[0], best.0[1], best.0[2], best.1
                );
                Some(best)
            }
        };
        // Four planes of a row each won most shapes raced so far.
        let default = || {
            let c = candidates(&key);
            let (p, q, s) = if c.contains(&(4, 1, 1)) { (4, 1, 1) } else { c[0] };
            [p, q, s]
        };
        let (c, _) = pick::pick(&shape, default, &|t| race(client, t, run), || {
            let (bytes, make) = later();
            let (client, race) = (client.clone(), race.clone());
            pick::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
        });
        (c[0], c[1], c[2])
    }

    /// Allocates a launch's buffers and returns the launch over them.
    type MakeRun = Box<dyn Fn() -> Box<dyn Fn(Config)> + Send>;

    /// The tensor-core launches worth timing ([`launch_mma`]).
    const MMA_LAUNCHES: [pick::Config; 5] = [[8, 32, 0], [4, 32, 0], [8, 64, 0], [4, 64, 0], [4, 0, 0]];

    /// Those whose tiles fit shared memory for heads of `hd`.
    fn mma_launches(hd: usize) -> impl Iterator<Item = pick::Config> + Clone {
        MMA_LAUNCHES.into_iter().filter(move |c| if c[1] == 0 { hd <= STAGED_VALUES } else { (c[1] as usize * (hd / 4 + 4) + hd * (c[1] as usize / 4 + 4)) * 8 <= 48 * 1024 })
    }

    /// Room for an answer of `shape`, its rows without padding: the kernels
    /// write them end to end.
    fn empty_out<R: CubeRuntime>(q: &CubeTensor<R>, shape: [usize; 4]) -> CubeTensor<R> {
        empty_device_contiguous_dtype(q.client.clone(), q.device.clone(), Shape::new(shape), burn::tensor::DType::F32)
    }

    impl<R: CubeRuntime> AttnGpuOps for CubeBackend<R> {
        fn fused_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            let q = into_contiguous(q);
            let k = into_contiguous(k);
            let v = into_contiguous(v);
            let [b, nh, t, hd] = q.meta.shape().dims::<4>();
            let [_, nkv, kv, _] = k.meta.shape().dims::<4>();
            let client = q.client.clone();
            let out = empty_out(&q, [b, nh, t, hd]);
            let dims = (b * nh, t, b * nkv, kv, hd);
            let run = |c: Config| launch(&q, &k, &v, &out, scale, dims, sight, c);
            let key = (format!("{:?}", q.device), hd, nh / nkv, bucket(t), bucket(kv), b * nkv, sight.code());
            let cfg = config_for(&client, key, &run, || {
                let like = [&q, &k, &v, &out].map(Like::new);
                let bytes = like.iter().map(Like::bytes).sum();
                let make: MakeRun = Box::new(move || {
                    let [q, k, v, out] = like.each_ref().map(Like::make);
                    Box::new(move |c| launch(&q, &k, &v, &out, scale, dims, sight, c))
                });
                (bytes, make)
            });
            run(cfg);
            out
        }

        fn fused_attention_mma(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            let q = into_contiguous(q);
            let k = into_contiguous(k);
            let v = into_contiguous(v);
            let [b, nh, t, hd] = q.meta.shape().dims::<4>();
            let [_, nkv, kv, _] = k.meta.shape().dims::<4>();
            let client = q.client.clone();
            let out = empty_out(&q, [b, t, nh, hd]);
            let dims = (b * nh, t, b * nkv, kv, hd);
            let shape = pick::Shape {
                kernel: "attention-mma-tiles-v1",
                device: format!("{:?}", q.device),
                dims: [hd, nh / nkv, bucket(t), bucket(kv), b * nkv, sight.code(), 0, 0],
            };
            let race = move |client: &ComputeClient<R>, timer: &pick::Timer<'_>, run: &dyn Fn(pick::Config)| {
                let best = timer.fastest(mma_launches(hd), 1, run, &|| {
                    let _ = cubecl::future::block_on(client.sync());
                })?;
                if crate::auto::trace_on() {
                    eprintln!("[mummu] mma attention hd {hd} group {} t={t} kv={kv}: {} planes, {} keys a tile at {:.3} ms", nh / nkv, best.0[0], best.0[1], best.1);
                }
                Some(best)
            };
            let run = |c: pick::Config| launch_mma(&q, &k, &v, &out, scale, nh, dims, sight, c);
            #[cfg(test)]
            if let Some(i) = *super::FORCE_MMA.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                run(mma_launches(hd).cycle().nth(i).expect("a launch"));
                return out;
            }
            let (c, _) = pick::pick(&shape, || MMA_LAUNCHES[0], &|timer| race(&client, timer, &run), || {
                let like = [&q, &k, &v, &out].map(Like::new);
                let bytes = like.iter().map(Like::bytes).sum();
                let client = client.clone();
                pick::Later {
                    bytes,
                    long: false,
                    race: Box::new(move |timer| {
                        let [q, k, v, out] = like.each_ref().map(Like::make);
                        race(&client, timer, &|c| launch_mma(&q, &k, &v, &out, scale, nh, dims, sight, c))
                    }),
                }
            });
            run(c);
            out
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::{AttnGpuOps, Sight};
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::DType;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Attn<B> {
        desc: CustomOpIr,
        scale: f32,
        sight: Sight,
        mma: bool,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + AttnGpuOps> Operation<B1::FusionRuntime> for Attn<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([q_ir, k_ir, v_ir], [out_ir]) = self.desc.as_fixed();
            let q = handles.get_float_tensor::<B1>(q_ir);
            let k = handles.get_float_tensor::<B1>(k_ir);
            let v = handles.get_float_tensor::<B1>(v_ir);
            let y = if self.mma { B1::fused_attention_mma(q, k, v, self.scale, self.sight) } else { B1::fused_attention(q, k, v, self.scale, self.sight) };
            handles.register_float_tensor::<B1>(&out_ir.id, y);
        }
    }

    impl<B: FusionBackend + AttnGpuOps> AttnGpuOps for Fusion<B> {
        fn fused_attention(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            let client = q.client.clone();
            let shape = q.shape.clone();
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
            let desc = CustomOpIr::new("mummu_fused_attention", &[q.into_ir(), k.into_ir(), v.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Attn::<B> { desc, scale, sight, mma: false, _b: core::marker::PhantomData })
                .output()
        }

        fn fused_attention_mma(q: FloatTensor<Self>, k: FloatTensor<Self>, v: FloatTensor<Self>, scale: f32, sight: Sight) -> FloatTensor<Self> {
            let client = q.client.clone();
            let mut shape = q.shape.clone();
            shape.swap(1, 2);
            let stream = StreamId::current();
            let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
            let desc = CustomOpIr::new("mummu_fused_attention_mma", &[q.into_ir(), k.into_ir(), v.into_ir()], &[o]);
            client
                .register(stream, OperationIr::Custom(desc.clone()), Attn::<B> { desc, scale, sight, mma: true, _b: core::marker::PhantomData })
                .output()
        }
    }
}

/// Tests pin the launch shape (planes, rows per plane, splits).
#[cfg(test)]
static FORCE: std::sync::Mutex<Option<(u32, u32, u32)>> = std::sync::Mutex::new(None);
/// Tests pin the tensor-core launch: its place in the raced list.
#[cfg(all(test, feature = "cuda"))]
static FORCE_MMA: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn host_ref(q: &[f32], k: &[f32], v: &[f32], dims: [usize; 5], scale: f32, sight: Sight) -> Vec<f32> {
        let [b, nh, nkv, t, kv] = dims;
        let hd = q.len() / (b * nh * t);
        let g = nh / nkv;
        let past = kv - t;
        let mut out = vec![0f32; q.len()];
        for bi in 0..b {
            for h in 0..nh {
                let kh = bi * nkv + h / g;
                for i in 0..t {
                    let qo = ((bi * nh + h) * t + i) * hd;
                    let lim = if sight.causal { past + i + 1 } else { kv };
                    let from = sight.window.map_or(0, |w| lim.saturating_sub(w));
                    let s: Vec<f64> = (from..lim)
                        .map(|j| (0..hd).map(|d| f64::from(q[qo + d]) * f64::from(k[(kh * kv + j) * hd + d])).sum::<f64>() * f64::from(scale))
                        .map(|x| sight.cap.map_or(x, |c| f64::from(c) * (x / f64::from(c)).tanh()))
                        .collect();
                    let mx = s.iter().copied().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..hd {
                        let o: f64 = (from..lim).map(|j| e[j - from] * f64::from(v[(kh * kv + j) * hd + d])).sum::<f64>() / z;
                        out[qo + d] = o as f32;
                    }
                }
            }
        }
        out
    }

    /// Prefill (causal, square and with a cached past), decode (one row,
    /// split keys) and bidirectional, GQA and MHA, head widths with rows the
    /// allocator pads (96) and does not: the
    /// kernel matches the exact f64 reference to f32 rounding.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_fused_attention_matches_exact() {
        let device = crate::backend::cuda_device();
        let mut seed = 1u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
                })
                .collect()
        };
        for &(b, nh, nkv, t, kv, hd, sight) in &[
            (1usize, 12usize, 2usize, 70usize, 70usize, 128usize, Sight::CAUSAL),
            (1, 8, 8, 33, 100, 64, Sight::CAUSAL),
            (2, 4, 1, 1, 777, 64, Sight::CAUSAL),
            (1, 12, 2, 1, 3000, 128, Sight::CAUSAL),
            (1, 6, 3, 17, 17, 32, Sight::ALL),
            (2, 6, 3, 40, 70, 96, Sight::CAUSAL),
            (1, 4, 1, 70, 90, 256, Sight { window: Some(40), ..Sight::CAUSAL }),
            (1, 8, 4, 300, 811, 256, Sight { window: Some(512), cap: Some(2.0), causal: true }),
            (1, 4, 2, 200, 327, 64, Sight { window: Some(128), ..Sight::CAUSAL }),
            (1, 8, 4, 1, 900, 256, Sight { cap: Some(1.5), ..Sight::ALL }),
            (1, 4, 1, 1, 2000, 256, Sight::ALL),
        ] {
            let qv = rnd(b * nh * t * hd);
            let kvv = rnd(b * nkv * kv * hd);
            let vv = rnd(b * nkv * kv * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let want = host_ref(&qv, &kvv, &vv, [b, nh, nkv, t, kv], scale, sight);
            let qt = Tensor::<4>::from_data(TensorData::new(qv, [b, nh, t, hd]), &device);
            let kt = Tensor::<4>::from_data(TensorData::new(kvv, [b, nkv, kv, hd]), &device);
            let vt = Tensor::<4>::from_data(TensorData::new(vv, [b, nkv, kv, hd]), &device);
            let got: Vec<f32> = attention(qt, kt, vt, scale, sight).into_data().convert::<f32>().try_into_vec().unwrap();
            for (i, (a, g)) in want.iter().zip(&got).enumerate() {
                assert!((a - g).abs() <= 2e-5 + 2e-5 * a.abs(), "case b{b} nh{nh} nkv{nkv} t{t} kv{kv} hd{hd}: [{i}] {a} vs {g}");
            }
        }
    }

    /// The tensor-core kernel: the exact reference to f16 operand rounding,
    /// prefill from zero and over a cached past, GQA and MHA, partial blocks
    /// and partial key tiles, on every launch the race can pick.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_mma_attention_matches_exact_to_f16() {
        let device = crate::backend::cuda_device();
        let mut seed = 3u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
                })
                .collect()
        };
        for &(nh, nkv, t, kv, hd, sight) in &[
            (12usize, 2usize, 70usize, 70usize, 128usize, Sight::CAUSAL),
            (12, 2, 300, 300, 128, Sight::CAUSAL),
            (8, 8, 33, 100, 64, Sight::CAUSAL),
            (32, 8, 129, 129, 64, Sight::CAUSAL),
            (6, 3, 17, 17, 32, Sight::ALL),
            (16, 4, 45, 90, 64, Sight::ALL),
            (6, 3, 40, 70, 96, Sight::CAUSAL),
            (4, 1, 70, 90, 256, Sight { window: Some(40), ..Sight::CAUSAL }),
            (8, 4, 300, 811, 256, Sight { window: Some(512), cap: Some(2.0), causal: true }),
            (4, 2, 200, 327, 64, Sight { window: Some(128), ..Sight::CAUSAL }),
        ] {
            let qv = rnd(nh * t * hd);
            let kvv = rnd(nkv * kv * hd);
            let vv = rnd(nkv * kv * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let want = host_ref(&qv, &kvv, &vv, [1, nh, nkv, t, kv], scale, sight);
            let qt = Tensor::<4>::from_data(TensorData::new(qv, [1, nh, t, hd]), &device);
            let kt = Tensor::<4>::from_data(TensorData::new(kvv, [1, nkv, kv, hd]), &device);
            let vt = Tensor::<4>::from_data(TensorData::new(vv, [1, nkv, kv, hd]), &device);
            for launch in 0..5 {
                *FORCE_MMA.lock().unwrap() = Some(launch);
                let got: Vec<f32> = attention_mma(qt.clone(), kt.clone(), vt.clone(), scale, sight).swap_dims(1, 2).into_data().convert::<f32>().try_into_vec().unwrap();
                *FORCE_MMA.lock().unwrap() = None;
                let worst = want.iter().zip(&got).map(|(a, g)| (a - g).abs()).fold(0f32, f32::max);
                assert!(worst <= 1e-2, "launch {launch} nh{nh} nkv{nkv} t{t} kv{kv} hd{hd} {sight:?}: worst |d| {worst:e}");
            }
        }
    }

    /// Every launch shape the tuner can pick, at prefill lengths that leave
    /// partial blocks and partial key tiles: all must be exact.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_fused_attention_every_config() {
        let device = crate::backend::cuda_device();
        let mut seed = 7u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
                })
                .collect()
        };
        let mut bad = Vec::new();
        for &(nh, nkv, hd) in &[(12usize, 2usize, 128usize), (32, 8, 64)] {
            for &(t, kv) in &[(5usize, 5usize), (13, 13), (16, 16), (22, 22), (37, 37), (16, 80), (1, 45)] {
                let qv = rnd(nh * t * hd);
                let kvv = rnd(nkv * kv * hd);
                let vv = rnd(nkv * kv * hd);
                let scale = 1.0 / (hd as f32).sqrt();
                let want = host_ref(&qv, &kvv, &vv, [1, nh, nkv, t, kv], scale, Sight::CAUSAL);
                for planes in [2u32, 4, 8] {
                    for qr in [1u32, 2, 4, 8] {
                        if (planes * qr * hd as u32 + 32 * (hd as u32 + 1) + 32 * hd as u32) * 4 > 48 * 1024 {
                            continue;
                        }
                        for splits in [1u32, 4, 8] {
                            *FORCE.lock().unwrap() = Some((planes, qr, splits));
                            let qt = Tensor::<4>::from_data(TensorData::new(qv.clone(), [1, nh, t, hd]), &device);
                            let kt = Tensor::<4>::from_data(TensorData::new(kvv.clone(), [1, nkv, kv, hd]), &device);
                            let vt = Tensor::<4>::from_data(TensorData::new(vv.clone(), [1, nkv, kv, hd]), &device);
                            let got: Vec<f32> = attention(qt, kt, vt, scale, Sight::CAUSAL).into_data().convert::<f32>().try_into_vec().unwrap();
                            let worst = want.iter().zip(&got).map(|(a, g)| (a - g).abs() / (1.0 + a.abs())).fold(0f32, f32::max);
                            if !(worst <= 2e-5) {
                                bad.push(format!("hd{hd} g{} t{t} kv{kv} cfg ({planes},{qr},{splits}): {worst:e}", nh / nkv));
                            }
                        }
                    }
                }
            }
        }
        *FORCE.lock().unwrap() = None;
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
