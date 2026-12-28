//! One-kernel pieces of a fixed-shape decode step on the accelerator.
//!
//! A captured decode step ([`crate::capture`]) replays as a chain of
//! launches, and at one row of activations most of them do microseconds of
//! work behind a launch: per-kernel logging of one step
//! (`examples/static-step-profile`) counted 938 launches on a 28-layer
//! model, 25 of them per layer in the attention's middle alone (RoPE by
//! slices, two scatters, matmul, softmax by parts, matmul). These ops do
//! each such span in one launch, over the same state buffers and with the
//! same f32 arithmetic (only summation order differs):
//!
//! - [`attention_step`]: `RoPE` on the new q/k, the KV write, and
//!   `softmax(q·kᵀ·scale)·v` over the keys at or before each slot's
//!   position. The position is read on the device, so the masked tail of a
//!   bucket is never visited. RMS norms of the new q/k go in as well.
//! - [`conv_step`]: a gated short conv's step: gate, window roll, the taps'
//!   weighted sum, output gate.
//! - [`add_norm`]: a residual add and the RMS norm that reads it.
//!
//! State buffers are written in place when uniquely held (as
//! `scatter_nd`/`slice_assign` do), which is what a captured graph needs.

use burn::backend::Backend;
use burn::backend::backend_extension;
use burn::backend::tensor::{FloatTensor, IntTensor};
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::tensor::{DType, Device, Int, Tensor};

/// Widest head the attention step takes, and the most query heads per KV
/// head times floats per lane it keeps in registers.
const MAX_HEAD_DIM: usize = 256;
const MAX_LANE_FLOATS: usize = 32;

fn on(device: &Device) -> bool {
    super::kquant_gpu::supported(device) && !super::refarith::enabled()
}

/// Can `device` run [`attention_step`] for heads of width `hd`, `group`
/// query heads per KV head, storing `dtype` keys?
#[must_use]
pub fn attention_supported(device: &Device, hd: usize, group: usize, dtype: DType) -> bool {
    let per_lane = hd / 32;
    on(device) && dtype == DType::F32 && hd <= MAX_HEAD_DIM && hd.is_multiple_of(32) && per_lane.is_power_of_two() && group * per_lane <= MAX_LANE_FLOATS
}

/// One decode step of causal attention over a preallocated cache: `q
/// [k, nh, 1, hd]`, `k_new`/`v_new [k, nkv, 1, hd]` before `RoPE`,
/// `cos`/`sin [k, 1, 1, rope]`, `positions [k]`, cache `[slots, nkv, cap,
/// hd]` → the attended heads `[k, nh·hd]` and the cache with row
/// `positions[s]` of slot `s` written. `len`: the bucket (no position is at
/// or past it). `window`: the last so many keys only, the new one among them;
/// `cap`: on the scores ([`super::soft_cap`]). All floats f32 (see [`attention_supported`]).
/// `norms`: the q and the k RMS norm still to be done, each over a head or,
/// with a weight that wide, over all heads of a slot.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn attention_step(
    q: Tensor<4>,
    k_new: Tensor<4>,
    v_new: Tensor<4>,
    cos: &Tensor<4>,
    sin: &Tensor<4>,
    positions: &Tensor<1, Int>,
    cache: (Tensor<4>, Tensor<4>),
    len: usize,
    norms: Option<[&burn::nn::RmsNorm; 2]>,
    (window, cap): (Option<usize>, Option<f32>),
) -> (Tensor<2>, (Tensor<4>, Tensor<4>)) {
    // What the kernel takes on trust (it binds raw buffers).
    debug_assert_eq!(positions.dtype(), DType::I32, "attention_step: positions are read as i32");
    debug_assert!(len <= cache.0.dims()[2], "attention_step: bucket {len} past the cache {:?}", cache.0.dims());
    debug_assert!(cos.dims() == sin.dims() && cos.dims()[3] <= q.dims()[3], "attention_step: rope {:?} for head {:?}", cos.dims(), q.dims());
    if let Some(n) = norms {
        let hd = q.dims()[3];
        for (n, heads) in n.iter().zip([q.dims()[1], k_new.dims()[1]]) {
            let width = n.gamma.dims()[0];
            assert!(width == hd || width == heads * hd, "q/k norm width {width} for {heads} heads of {hd}");
        }
    }
    // Without a norm the kernels never read its weight.
    let gamma = |i: usize| norms.map_or_else(|| cos.clone().reshape([-1]), |n| n[i].gamma.val().cast(burn::tensor::FloatDType::F32));
    let (out, kc, vc) = <burn::backend::Dispatch as StepGpuOps>::attention_step(
        q.into_dispatch(),
        k_new.into_dispatch(),
        v_new.into_dispatch(),
        cos.clone().into_dispatch(),
        sin.clone().into_dispatch(),
        positions.clone().into_dispatch(),
        cache.0.into_dispatch(),
        cache.1.into_dispatch(),
        gamma(0).into_dispatch(),
        gamma(1).into_dispatch(),
        norms.map(|n| n.map(|n| n.epsilon as f32)),
        len,
        // One as long as the bucket hides nothing.
        window.filter(|w| *w < len),
        cap,
    );
    (Tensor::from_dispatch(out), (Tensor::from_dispatch(kc), Tensor::from_dispatch(vc)))
}

/// Does [`conv_step`] take a window of this dtype on `device`?
#[must_use]
pub fn conv_supported(device: &Device, dtype: DType) -> bool {
    on(device) && dtype == DType::F32
}

/// One step of a gated short conv: `bcx [k, 3d]` is `(b, c, x)`, `window
/// [slots, d, K-1]`, `taps [d, 1, K]` → `c ⊙ Σ_j taps[j]·[window, b⊙x][j]`
/// as `[k, d]`, and the window rolled by one.
#[must_use]
pub fn conv_step(bcx: Tensor<2>, window: Tensor<3>, taps: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
    let (y, w) = <burn::backend::Dispatch as StepGpuOps>::conv_step(bcx.into_dispatch(), window.into_dispatch(), taps.into_dispatch());
    (Tensor::from_dispatch(y), Tensor::from_dispatch(w))
}

/// `(a + b, rms_norm(a + b))` in one kernel; `None` where the kernel does
/// not run (the caller adds, then norms): off CUDA, or where the sum is on
/// one side of a split model and the norm on the other.
#[must_use]
pub fn add_norm(m: &burn::nn::RmsNorm, a: &Tensor<3>, b: &Tensor<3>) -> Option<(Tensor<3>, Tensor<3>)> {
    let dims = a.dims();
    let [k, t, d] = dims;
    let gamma = m.gamma.val();
    if !on(&a.device()) || a.device() != b.device() || a.device() != gamma.device() || dims != b.dims() || gamma.dims() != [d] || [a.dtype(), b.dtype(), gamma.dtype()] != [DType::F32; 3] {
        return None;
    }
    let flat = |x: &Tensor<3>| x.clone().reshape([k * t, d]).into_dispatch();
    let (s, n) = <burn::backend::Dispatch as StepGpuOps>::add_norm(flat(a), flat(b), gamma.into_dispatch(), m.epsilon as f32);
    Some((Tensor::<2>::from_dispatch(s).reshape(dims), Tensor::<2>::from_dispatch(n).reshape(dims)))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The fused decode-step ops (see the module docs).
pub trait StepGpuOps: Backend {
    /// See [`attention_step`].
    #[allow(clippy::too_many_arguments)]
    fn attention_step(
        q: FloatTensor<Self>,
        k_new: FloatTensor<Self>,
        v_new: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        positions: IntTensor<Self>,
        kc: FloatTensor<Self>,
        vc: FloatTensor<Self>,
        gq: FloatTensor<Self>,
        gk: FloatTensor<Self>,
        eps: Option<[f32; 2]>,
        len: usize,
        window: Option<usize>,
        cap: Option<f32>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    /// See [`conv_step`].
    fn conv_step(bcx: FloatTensor<Self>, window: FloatTensor<Self>, taps: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
    /// See [`add_norm`]; `a`, `b [rows, d]`, `gamma [d]`.
    fn add_norm(a: FloatTensor<Self>, b: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[cfg(feature = "cuda")]
pub(super) mod cube_impl {
    use super::StepGpuOps;
    use crate::nn::kquant_gpu::KQuantGpuOps;
    use crate::nn::launch::{self, Like};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, ops::numeric::empty_device, tensor::CubeTensor};
    use crate::nn::kquant_gpu::cube_impl::into_contiguous;
    use cubecl::prelude::*;

    /// Below any score, yet finite: `exp(NEG - m)` is 0, never `0·∞`.
    const NEG: f32 = -1.0e30;

    /// Dim `d` of `x`'s head at `base`, rotated by the slot's `RoPE` row;
    /// `normed`: times its weight in `gamma` first, where the head starts at
    /// `gbase`.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn rotated(
        x: &Tensor<f32>,
        cos: &Tensor<f32>,
        sin: &Tensor<f32>,
        gamma: &Tensor<f32>,
        base: usize,
        rbase: usize,
        gbase: usize,
        d: usize,
        rope: usize,
        #[comptime] normed: bool,
    ) -> f32 {
        let mut v = x[base + d];
        if comptime!(normed) {
            v *= gamma[gbase + d];
        }
        let half = rope / 2;
        let mut y = v;
        if d < rope {
            let mut other = d + half;
            let mut sign = f32::new(-1.0f32);
            if d >= half {
                other = d - half;
                sign = f32::new(1.0f32);
            }
            let mut o = x[base + other];
            if comptime!(normed) {
                o *= gamma[gbase + other];
            }
            y = v * cos[rbase + d] + sign * o * sin[rbase + d];
        }
        y
    }

    /// 1 over the RMS of the `n` values of `x` from `from` on.
    #[cube]
    fn per_rms(x: &Tensor<f32>, from: usize, n: usize, eps: f32) -> f32 {
        let mut sq = 0.0f32;
        let mut i = usize::cast_from(UNIT_POS_X);
        while i < n {
            let v = x[from + i];
            sq += v * v;
            i += 32;
        }
        1.0f32 / f32::sqrt(plane_sum(sq) / f32::cast_from(n) + eps)
    }

    /// The first key a new one at `pos` sees.
    #[cube]
    fn oldest(pos: usize, window: usize) -> usize {
        let mut lo = 0usize;
        if pos + 1 > window {
            lo = pos + 1 - window;
        }
        lo
    }

    #[cube]
    fn capped(x: f32, cap: f32) -> f32 {
        cap * f32::tanh(x / cap)
    }

    /// One KV head of one slot (`CUBE_POS_Y`), one of `splits` interleaved
    /// shares of its cached keys (`CUBE_POS_X`).
    ///
    /// Each plane walks its own keys (`split·planes + plane`, stepping by
    /// `splits·planes`, `unroll` at a time), a lane holding `w = hd/32`
    /// consecutive dims of every row it reads, so a K or V row is one
    /// coalesced access. A plane keeps an online softmax per query head
    /// (max, sum, weighted values); the workgroup merges its planes through
    /// shared memory, and with `splits > 1` a second kernel merges the
    /// workgroups' partials. The new key's row is taken from registers and
    /// written to the cache by split 0's first plane.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn attention_step_kernel<N: Size>(
        q: &Tensor<f32>,
        k_new: &Tensor<f32>,
        v_new: &Tensor<f32>,
        cos: &Tensor<f32>,
        sin: &Tensor<f32>,
        positions: &Tensor<i32>,
        kc: &mut Tensor<Vector<f32, N>>,
        vc: &mut Tensor<Vector<f32, N>>,
        out: &mut Tensor<f32>,
        ml: &mut Tensor<f32>,
        gq: &Tensor<f32>,
        gk: &Tensor<f32>,
        eps_q: f32,
        eps_k: f32,
        scale: f32,
        rope: u32,
        heads: u32,
        splits: u32,
        window: u32,
        cap: f32,
        nkv: u32,
        q0: u32,
        q1: u32,
        k0: u32,
        k1: u32,
        v0: u32,
        v1: u32,
        c0: u32,
        s0: u32,
        kc0: u32,
        kc1: u32,
        kc2: u32,
        out0: u32,
        nq: u32,
        nk: u32,
        room: u32,
        #[comptime] banded: bool,
        #[comptime] caps: bool,
        #[comptime] hd: u32,
        #[comptime] group: u32,
        #[comptime] normed: bool,
        #[comptime] planes: u32,
        #[comptime] whole: bool,
        #[comptime] unroll: u32,
    ) {
        let hd_u = comptime!(hd as usize);
        let w = comptime!((hd / 32) as usize);
        let g_n = comptime!(group as usize);
        let un = comptime!(unroll as usize);
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let split = usize::cast_from(CUBE_POS_X);
        let nkv = usize::cast_from(nkv);
        let bkv = usize::cast_from(CUBE_POS_Y);
        let slot = bkv / nkv;
        let head = bkv % nkv;
        // A position past the cache would write beside it.
        let pos = usize::min(usize::cast_from(positions[slot]), usize::cast_from(room) - 1);
        let rope = usize::cast_from(rope);
        let rbase = slot * usize::cast_from(c0);
        let sbase = slot * usize::cast_from(s0);
        let d0 = lane * w;

        // This lane's dims of the rotated queries and the new key/value.
        let mut qr = Array::<f32>::new(comptime!((group * hd / 32) as usize));
        #[unroll]
        for g in 0..g_n {
            let base = slot * usize::cast_from(q0) + (head * g_n + g) * usize::cast_from(q1);
            let mut gbase = 0usize;
            let mut by = scale;
            if comptime!(normed) {
                // The heads of a slot lie one behind the other.
                let n = usize::cast_from(nq);
                let at = (head * g_n + g) * hd_u;
                gbase = at % n;
                by *= per_rms(q, base - gbase, n, eps_q);
            }
            #[unroll]
            for i in 0..w {
                qr[g * w + i] = rotated(q, cos, sin, gq, base, rbase, gbase, d0 + i, rope, normed) * by;
            }
        }
        let kbase = slot * usize::cast_from(k0) + head * usize::cast_from(k1);
        let vbase = slot * usize::cast_from(v0) + head * usize::cast_from(v1);
        let mut kn = Vector::<f32, N>::empty();
        let mut vn = Vector::<f32, N>::empty();
        let mut gbase = 0usize;
        let mut by = 1.0f32;
        if comptime!(normed) {
            let n = usize::cast_from(nk);
            gbase = head * hd_u % n;
            by = per_rms(k_new, kbase - gbase, n, eps_k);
        }
        #[unroll]
        for i in 0..w {
            kn.insert(i, rotated(k_new, cos, sin, gk, kbase, sbase, gbase, d0 + i, rope, normed) * by);
            vn.insert(i, v_new[vbase + d0 + i]);
        }

        let mut m = Array::<f32>::new(g_n);
        let mut l = Array::<f32>::new(g_n);
        let mut acc = Array::<Vector<f32, N>>::new(g_n);
        #[unroll]
        for g in 0..g_n {
            m[g] = NEG;
            l[g] = 0.0f32;
            acc[g] = Vector::<f32, N>::new(0.0f32);
        }

        let kbase = slot * usize::cast_from(kc0) + head * usize::cast_from(kc1);
        let vbase = slot * usize::cast_from(kc0) + head * usize::cast_from(kc1);
        let krow = usize::cast_from(kc2);
        let vrow = usize::cast_from(kc2);
        let share = usize::cast_from(splits) * comptime!(planes as usize);
        let first = split * comptime!(planes as usize) + plane;

        if first == 0 {
            // The new key: its own row, read by nobody else this step.
            kc[(kbase + pos * krow + d0) / w] = kn;
            vc[(vbase + pos * vrow + d0) / w] = vn;
            #[unroll]
            for g in 0..g_n {
                let mut part = 0.0f32;
                #[unroll]
                for i in 0..w {
                    part += qr[g * w + i] * kn.extract(i);
                }
                m[g] = plane_sum(part);
                if comptime!(caps) {
                    m[g] = capped(m[g], cap);
                }
                l[g] = 1.0f32;
                acc[g] = vn;
            }
        }

        let mut j = first;
        if comptime!(banded) {
            let lo = oldest(pos, usize::cast_from(window));
            if lo > first {
                j = first + (lo - first + share - 1) / share * share;
            }
        }
        while j < pos {
            // Loads first: `unroll` rows of K and V in flight per lane.
            let mut ks = Array::<Vector<f32, N>>::new(un);
            let mut vs = Array::<Vector<f32, N>>::new(un);
            #[unroll]
            for u in 0..un {
                let ju = j + u * share;
                ks[u] = Vector::<f32, N>::new(0.0f32);
                vs[u] = Vector::<f32, N>::new(0.0f32);
                if ju < pos {
                    ks[u] = kc[(kbase + ju * krow + d0) / w];
                    vs[u] = vc[(vbase + ju * vrow + d0) / w];
                }
            }
            #[unroll]
            for g in 0..g_n {
                let mut s = Array::<f32>::new(un);
                let mut top = m[g];
                #[unroll]
                for u in 0..un {
                    let mut part = 0.0f32;
                    #[unroll]
                    for i in 0..w {
                        part += qr[g * w + i] * ks[u].extract(i);
                    }
                    let mut score = plane_sum(part);
                    if comptime!(caps) {
                        score = capped(score, cap);
                    }
                    s[u] = select(j + u * share < pos, score, NEG);
                    top = f32::max(top, s[u]);
                }
                let corr = f32::exp(m[g] - top);
                let mut sum = l[g] * corr;
                let mut a = acc[g] * Vector::<f32, N>::new(corr);
                #[unroll]
                for u in 0..un {
                    let p = f32::exp(s[u] - top);
                    sum += p;
                    a += vs[u] * Vector::<f32, N>::new(p);
                }
                m[g] = top;
                l[g] = sum;
                acc[g] = a;
            }
            j += share * un;
        }

        // Merge the planes: their maxima first, then the rescaled sums.
        let p_n = comptime!(planes as usize);
        let mut shared_m = Shared::<[f32]>::new_slice(comptime!((planes * group) as usize));
        let mut shared_l = Shared::<[f32]>::new_slice(comptime!((planes * group) as usize));
        let mut shared_a = Shared::<[f32]>::new_slice(comptime!((planes * hd) as usize));
        if lane == 0 {
            #[unroll]
            for g in 0..g_n {
                shared_m[plane * g_n + g] = m[g];
            }
        }
        sync_cube();
        let mut top = Array::<f32>::new(g_n);
        #[unroll]
        for g in 0..g_n {
            // Lane `i < planes` brings plane `i`'s maximum.
            let mut mine = f32::new(NEG);
            if lane < p_n {
                mine = shared_m[lane * g_n + g];
            }
            top[g] = plane_max(mine);
            let corr = f32::exp(m[g] - top[g]);
            acc[g] = acc[g] * Vector::<f32, N>::new(corr);
            if lane == 0 {
                shared_l[plane * g_n + g] = l[g] * corr;
            }
        }
        let unit = plane * 32 + lane;
        for g in 0..g_n {
            sync_cube();
            #[unroll]
            for i in 0..w {
                shared_a[plane * hd_u + d0 + i] = acc[g].extract(i);
            }
            sync_cube();
            let mut share_l = 0.0f32;
            if lane < p_n {
                share_l = shared_l[lane * g_n + g];
            }
            let total = plane_sum(share_l);
            // Units split the head's dims.
            let mut d = unit;
            while d < hd_u {
                let mut sum = 0.0f32;
                #[unroll]
                for p in 0..p_n {
                    sum += shared_a[p * hd_u + d];
                }
                if comptime!(whole) {
                    let at = slot * usize::cast_from(out0) + (head * g_n + g) * hd_u + d;
                    out[at] = sum / total;
                } else {
                    out[((split * usize::cast_from(heads) + bkv) * g_n + g) * hd_u + d] = sum;
                }
                d += comptime!((planes * 32) as usize);
            }
            if comptime!(!whole) {
                if unit == 0 {
                    let at = ((split * usize::cast_from(heads) + bkv) * g_n + g) * 2;
                    ml[at] = top[g];
                    ml[at + 1] = total;
                }
            }
        }
    }

    /// The same step for one KV head per workgroup of 32 planes, by phases
    /// over shared memory instead of one online softmax per plane, so there
    /// is nothing to merge: every plane scores its keys (lane: dims of a K
    /// row), one plane per query head turns the scores into weights, then
    /// each plane sums its own dims of the values (lane: keys). `len` keys
    /// times `group` scores must fit shared memory ([`phases_fit`]).
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn attention_phases_kernel<N: Size>(
        q: &Tensor<f32>,
        k_new: &Tensor<f32>,
        v_new: &Tensor<f32>,
        cos: &Tensor<f32>,
        sin: &Tensor<f32>,
        positions: &Tensor<i32>,
        kc: &mut Tensor<Vector<f32, N>>,
        vc: &mut Tensor<Vector<f32, N>>,
        out: &mut Tensor<f32>,
        gq: &Tensor<f32>,
        gk: &Tensor<f32>,
        eps_q: f32,
        eps_k: f32,
        scale: f32,
        rope: u32,
        window: u32,
        cap: f32,
        nkv: u32,
        q0: u32,
        q1: u32,
        k0: u32,
        k1: u32,
        v0: u32,
        v1: u32,
        c0: u32,
        s0: u32,
        kc0: u32,
        kc1: u32,
        kc2: u32,
        out0: u32,
        nq: u32,
        nk: u32,
        room: u32,
        #[comptime] banded: bool,
        #[comptime] caps: bool,
        #[comptime] hd: u32,
        #[comptime] group: u32,
        #[comptime] normed: bool,
        #[comptime] len: u32,
    ) {
        let hd_u = comptime!(hd as usize);
        let w = comptime!((hd / 32) as usize);
        let g_n = comptime!(group as usize);
        let len_u = comptime!(len as usize);
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let nkv = usize::cast_from(nkv);
        let bkv = usize::cast_from(CUBE_POS_X);
        let slot = bkv / nkv;
        let head = bkv % nkv;
        // `room` holds the bucket, whose scores are all there is place for.
        let pos = usize::min(usize::cast_from(positions[slot]), usize::min(usize::cast_from(room), len_u) - 1);
        let rope = usize::cast_from(rope);
        let rbase = slot * usize::cast_from(c0);
        let sbase = slot * usize::cast_from(s0);
        let d0 = lane * w;
        let mut weights = Shared::<[f32]>::new_slice(comptime!((group * len) as usize));
        let mut totals = Shared::<[f32]>::new_slice(g_n);

        let mut qr = Array::<f32>::new(comptime!((group * hd / 32) as usize));
        #[unroll]
        for g in 0..g_n {
            let base = slot * usize::cast_from(q0) + (head * g_n + g) * usize::cast_from(q1);
            let mut gbase = 0usize;
            let mut by = scale;
            if comptime!(normed) {
                // The heads of a slot lie one behind the other.
                let n = usize::cast_from(nq);
                let at = (head * g_n + g) * hd_u;
                gbase = at % n;
                by *= per_rms(q, base - gbase, n, eps_q);
            }
            #[unroll]
            for i in 0..w {
                qr[g * w + i] = rotated(q, cos, sin, gq, base, rbase, gbase, d0 + i, rope, normed) * by;
            }
        }
        let kbase = slot * usize::cast_from(kc0) + head * usize::cast_from(kc1);
        let vbase = slot * usize::cast_from(kc0) + head * usize::cast_from(kc1);
        let krow = usize::cast_from(kc2);
        let vrow = usize::cast_from(kc2);
        let knew = slot * usize::cast_from(k0) + head * usize::cast_from(k1);
        let vnew = slot * usize::cast_from(v0) + head * usize::cast_from(v1);

        // The new key: scored from registers, stored for the next steps.
        if plane == 0 {
            let mut kn = Vector::<f32, N>::empty();
            let mut vn = Vector::<f32, N>::empty();
            let mut gbase = 0usize;
            let mut by = 1.0f32;
            if comptime!(normed) {
                let n = usize::cast_from(nk);
                gbase = head * hd_u % n;
                by = per_rms(k_new, knew - gbase, n, eps_k);
            }
            #[unroll]
            for i in 0..w {
                kn.insert(i, rotated(k_new, cos, sin, gk, knew, sbase, gbase, d0 + i, rope, normed) * by);
                vn.insert(i, v_new[vnew + d0 + i]);
            }
            kc[(kbase + pos * krow + d0) / w] = kn;
            vc[(vbase + pos * vrow + d0) / w] = vn;
            #[unroll]
            for g in 0..g_n {
                let mut part = 0.0f32;
                #[unroll]
                for i in 0..w {
                    part += qr[g * w + i] * kn.extract(i);
                }
                let mut score = plane_sum(part);
                if comptime!(caps) {
                    score = capped(score, cap);
                }
                if lane == g {
                    weights[g * len_u + pos] = score;
                }
            }
        }
        // Four rows in flight per plane; rows from `pos` on are read (they
        // are inside the bucket) but never scored.
        let mut lo = 0usize;
        if comptime!(banded) {
            lo = oldest(pos, usize::cast_from(window));
        }
        let mut j = plane;
        if comptime!(banded) {
            if lo > plane {
                j = plane + (lo - plane) / 128 * 128;
            }
        }
        while j < pos {
            let mut ks = Array::<Vector<f32, N>>::new(4usize);
            #[unroll]
            for u in 0..4usize {
                ks[u] = kc[(kbase + (j + u * 32) * krow + d0) / w];
            }
            #[unroll]
            for g in 0..g_n {
                #[unroll]
                for u in 0..4usize {
                    let mut part = 0.0f32;
                    #[unroll]
                    for i in 0..w {
                        part += qr[g * w + i] * ks[u].extract(i);
                    }
                    let mut score = plane_sum(part);
                    if comptime!(caps) {
                        score = capped(score, cap);
                    }
                    let ju = j + u * 32;
                    if lane == g && ju < pos {
                        weights[g * len_u + ju] = score;
                    }
                }
            }
            j += 128;
        }
        sync_cube();

        // Plane `g`: its head's softmax, one key per lane at a time.
        if plane < g_n {
            let base = plane * len_u;
            let mut top = f32::new(NEG);
            // Each lane's first key within the window.
            let mut from = lane;
            if comptime!(banded) {
                if lo > lane {
                    from = lane + (lo - lane + 31) / 32 * 32;
                }
            }
            let mut j = from;
            while j <= pos {
                top = f32::max(top, weights[base + j]);
                j += 32;
            }
            let top = plane_max(top);
            let mut sum = 0.0f32;
            let mut j = from;
            while j <= pos {
                let p = f32::exp(weights[base + j] - top);
                weights[base + j] = p;
                sum += p;
                j += 32;
            }
            let total = plane_sum(sum);
            if lane == 0 {
                totals[plane] = total;
            }
        }
        sync_cube();

        // Plane `p`: dims `p·w ..` of the output, one key per lane.
        let dp = plane * w;
        let mut acc = Array::<f32>::new(comptime!((group * hd / 32) as usize));
        #[unroll]
        for g in 0..g_n {
            let mut new = 0.0f32;
            if lane == 0 {
                new = weights[g * len_u + pos];
            }
            #[unroll]
            for i in 0..w {
                acc[g * w + i] = new * v_new[vnew + dp + i];
            }
        }
        let mut j = lane;
        if comptime!(banded) {
            if lo > lane {
                j = lane + (lo - lane) / 128 * 128;
            }
        }
        while j < pos {
            let mut vs = Array::<Vector<f32, N>>::new(4usize);
            #[unroll]
            for u in 0..4usize {
                vs[u] = vc[(vbase + (j + u * 32) * vrow + dp) / w];
            }
            #[unroll]
            for u in 0..4usize {
                let ju = j + u * 32;
                if ju < pos && ju >= lo {
                    #[unroll]
                    for g in 0..g_n {
                        let p = weights[g * len_u + ju];
                        #[unroll]
                        for i in 0..w {
                            acc[g * w + i] += p * vs[u].extract(i);
                        }
                    }
                }
            }
            j += 128;
        }
        #[unroll]
        for g in 0..g_n {
            #[unroll]
            for i in 0..w {
                let sum = plane_sum(acc[g * w + i]);
                if lane == 0 {
                    let at = slot * usize::cast_from(out0) + (head * g_n + g) * hd_u + dp + i;
                    out[at] = sum / totals[g];
                }
            }
        }
    }

    /// Does [`attention_phases_kernel`] take this bucket: whole strides of
    /// its unrolled loads, the scores within shared memory?
    fn phases_fit(len: usize, group: usize) -> bool {
        len.is_multiple_of(128) && len * group * 4 <= 40 * 1024
    }

    /// Merge the splits' partials `(Σ p·v, max, Σ p)`: one unit per output
    /// float.
    #[cube(launch_unchecked)]
    fn attention_merge_kernel(part: &Tensor<f32>, ml: &Tensor<f32>, out: &mut Tensor<f32>, rows: u32, splits: u32, per_slot: u32, pitch: u32, #[comptime] hd: u32) {
        let hd_u = comptime!(hd as usize);
        let rows = usize::cast_from(rows);
        let splits = usize::cast_from(splits);
        let id = ABSOLUTE_POS;
        if id < rows * hd_u {
            let row = id / hd_u;
            let d = id % hd_u;
            let mut top = f32::new(NEG);
            for s in 0..splits {
                top = f32::max(top, ml[(s * rows + row) * 2]);
            }
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for s in 0..splits {
                let at = s * rows + row;
                let c = f32::exp(ml[at * 2] - top);
                num += c * part[at * hd_u + d];
                den += c * ml[at * 2 + 1];
            }
            let per_slot = usize::cast_from(per_slot);
            let at = id / per_slot * usize::cast_from(pitch) + id % per_slot;
            out[at] = num / den;
        }
    }

    /// One unit per (slot, channel).
    #[cube(launch_unchecked)]
    fn conv_step_kernel(bcx: &Tensor<f32>, window: &mut Tensor<f32>, taps: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] past: u32) {
        let d_n = out.shape(1);
        let id = ABSOLUTE_POS;
        if id < out.shape(0) * d_n {
            let s = id / d_n;
            let d = id % d_n;
            let b = s * bcx.stride(0) + d;
            let new = bcx[b] * bcx[b + 2 * d_n];
            let wb = s * window.stride(0) + d * window.stride(1);
            let tb = d * taps.stride(0);
            let p_n = comptime!(past as usize);
            let mut sum = 0.0f32;
            // `win[j]` is read before it is overwritten by `win[j + 1]`.
            #[unroll]
            for j in 0..p_n {
                let v = window[wb + j];
                sum += v * taps[tb + j];
                if comptime!(j > 0) {
                    window[wb + j - 1] = v;
                }
            }
            sum += new * taps[tb + p_n];
            window[wb + p_n - 1] = new;
            let ob = s * out.stride(0) + d;
            out[ob] = sum * bcx[b + d_n];
        }
    }

    /// One workgroup (8 planes) per row: the sum, then its RMS norm.
    #[cube(launch_unchecked)]
    fn add_norm_kernel(a: &Tensor<f32>, b: &Tensor<f32>, gamma: &Tensor<f32>, sum: &mut Tensor<f32>, out: &mut Tensor<f32>, eps: f32, #[comptime] keep: u32) {
        let d = a.shape(1);
        let r = usize::cast_from(CUBE_POS_X);
        let u = usize::cast_from(UNIT_POS);
        let ar = r * a.stride(0);
        let br = r * b.stride(0);
        let sr = r * sum.stride(0);
        let or = r * out.stride(0);
        // The unit's own values stay in registers for the second pass.
        let k_n = comptime!(keep as usize);
        let mut v = Array::<f32>::new(k_n);
        let mut acc = 0.0f32;
        #[unroll]
        for i in 0..k_n {
            let at = u + i * 256;
            v[i] = 0.0f32;
            if at < d {
                let x = a[ar + at] + b[br + at];
                v[i] = x;
                sum[sr + at] = x;
                acc += x * x;
            }
        }
        let part = plane_sum(acc);
        let mut sums = Shared::<[f32]>::new_slice(8usize);
        if u % 32 == 0 {
            sums[u / 32] = part;
        }
        sync_cube();
        let mut total = 0.0f32;
        #[unroll]
        for p in 0..8usize {
            total += sums[p];
        }
        let rms = f32::sqrt(total / f32::cast_from(d) + eps);
        #[unroll]
        for i in 0..k_n {
            let at = u + i * 256;
            if at < d {
                out[or + at] = v[i] / rms * gamma[at];
            }
        }
    }

    /// Added to the unroll: the q/k norms in launches of their own.
    const APART: u32 = 256;
    /// (planes, splits, unroll); [`PHASES`] for [`attention_phases_kernel`].
    type Config = (u32, u32, u32);
    const PHASES: Config = (32, 0, 4);
    /// Device, head dim, group, KV heads stepped, bucket, widths of the q/k
    /// norms (0: none). The last: a window, and twice a cap.
    type Key = (String, usize, usize, usize, usize, [usize; 2], usize);

    /// Positions a race steps through, evenly over those a bucket of `len`
    /// keys serves: a shorter one has served the lower half, but for the
    /// first. What a variant costs grows with the position, each at its own
    /// rate; at the last one alone the phases kernel tied with kernels that
    /// decode 5 to 10% faster (qwen2.5, RTX 4070 Ti SUPER).
    fn raced_positions(len: usize) -> [usize; RACED] {
        let from = if len > crate::nn::static_kv::BUCKET { len / 2 } else { 0 };
        std::array::from_fn(|i| from + (len - from) * (2 * i + 1) / (2 * RACED))
    }
    const RACED: usize = 8;

    /// The launch shape for `key`, raced once per machine ([`launch`]). The
    /// candidates run on caches of their own with the slots at one after the
    /// other of [`raced_positions`], so timing never touches the real state:
    /// `run` on copies of the caller's, `later` on new ones.
    fn config_for<R: CubeRuntime>(client: &ComputeClient<R>, key: Key, run: &dyn Fn(Config), later: impl FnOnce() -> (u64, MakeRun)) -> Config {
        #[cfg(test)]
        if let Some(c) = *super::FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return c;
        }
        let (device, hd, group, heads, len, norms, sight) = key;
        let shape = launch::Shape { kernel: "attention-step-v6", device, dims: [hd, group, heads, len, sight, norms[0], norms[1], 0] };
        let race = move |client: &ComputeClient<R>, t: &launch::Timer<'_>, run: &dyn Fn(Config)| {
            // Splitting a head's keys over more workgroups is a launch
            // argument, no new kernel past the first. All in one race, in
            // turns: raced one stage after the other, best of three runs
            // each, chance decided among the close ones, and the pick changed from
            // one tune to the next (qwen2.5's decode by 5 to 10%).
            let phases = phases_fit(len, group).then_some(PHASES);
            let single = [8u32, 16, 32].into_iter().flat_map(|planes| [1u32, 2, 4, 8, 16, 32].map(|splits| (planes, splits)));
            let spread = single.filter(|&(planes, splits)| splits == 1 || (planes * splits) as usize <= len);
            let all = phases.into_iter().chain(spread.flat_map(|(planes, splits)| [1u32, 4].map(|unroll| (planes, splits, unroll))));
            let apart = [0, APART].into_iter().take(if norms == [0; 2] { 1 } else { 2 });
            let all = all.flat_map(|(planes, splits, unroll)| apart.clone().map(move |a| (planes, splits, unroll + a)));
            let (best, ms) = t.fastest_queued(client, all.map(Into::into), &|c| (0..RACED).for_each(|_| run(c.into())))?;
            let best = (Config::from(best), ms / RACED as f64);
            eprintln!(
                "[mummu] decode attention hd {hd} group {group} x{heads} heads, {len} keys: {} planes, {} splits, {} rows in flight{} at {:.3} ms",
                best.0.0,
                best.0.1,
                best.0.2 % APART,
                if best.0.2 >= APART { ", q/k norms apart" } else { "" },
                best.1
            );
            Some((best.0.into(), best.1))
        };
        let default = || if phases_fit(len, group) { PHASES } else { (8, 1, 4) }.into();
        let (c, _) = launch::pick(&shape, default, &|t| race(client, t, run), || {
            let (bytes, make) = later();
            let client = client.clone();
            launch::Later { bytes, long: false, race: Box::new(move |t| race(&client, t, &*make())) }
        });
        c.into()
    }

    /// Allocates a launch's buffers and returns the launch over them.
    type MakeRun = Box<dyn Fn() -> Box<dyn Fn(Config)> + Send>;

    /// What one attention step reads and writes, but for its positions and
    /// caches.
    struct Step<R: CubeRuntime> {
        q: CubeTensor<R>,
        k_new: CubeTensor<R>,
        v_new: CubeTensor<R>,
        cos: CubeTensor<R>,
        sin: CubeTensor<R>,
        out: CubeTensor<R>,
        gq: CubeTensor<R>,
        gk: CubeTensor<R>,
        /// The q/k norms' epsilons, where there are norms.
        eps: Option<[f32; 2]>,
        len: usize,
        window: Option<usize>,
        cap: Option<f32>,
    }

    impl<R: CubeRuntime> Step<R> {
        fn launch(&self, (planes, splits, unroll): Config, positions: &CubeTensor<R>, kc: &CubeTensor<R>, vc: &CubeTensor<R>) {
            let Self { q, k_new, v_new, cos, sin, out, gq, gk, eps, len, window, cap } = self;
            let (banded, caps) = (window.is_some(), cap.is_some());
            let window = window.map_or(0, |w| u32::try_from(w).expect("a window fits u32"));
            let cap = cap.unwrap_or(1.0);
            let len = *len;
            let (mut q, mut k_new, mut eps) = (q.clone(), k_new.clone(), *eps);
            if unroll >= APART {
                let [a, b] = eps.take().expect("only norms go apart");
                q = normed(&q, gq, a);
                k_new = normed(&k_new, gk, b);
            }
            let unroll = unroll % APART;
            let (norms, [eps_q, eps_k]) = (eps.is_some(), eps.unwrap_or([0.0; 2]));
            let [k, nh, _, hd] = q.meta.shape().dims::<4>();
            let nkv = kc.meta.shape()[1];
            let rope = cos.meta.shape()[3];
            let group = nh / nkv;
            let heads = k * nkv;
            let (client, device) = (&q.client, &q.device);
            let u = |v: usize| u32::try_from(v).expect("a size fits u32");
            let stride = |t: &CubeTensor<R>, i: usize| u(t.meta.strides()[i]);
            let [slots, _, room, _] = kc.meta.shape().dims::<4>();
            let sizes = [
                u(nkv),
                stride(&q, 0),
                stride(&q, 1),
                stride(&k_new, 0),
                stride(&k_new, 1),
                stride(v_new, 0),
                stride(v_new, 1),
                stride(cos, 0),
                stride(sin, 0),
                stride(kc, 0),
                stride(kc, 1),
                stride(kc, 2),
                stride(out, 0),
                u(gq.meta.shape()[0]),
                u(gk.meta.shape()[0]),
                u(room),
            ];
            assert!(kc.meta.shape() == vc.meta.shape() && kc.meta.strides() == vc.meta.strides() && slots >= k && kc.meta.shape()[3] == hd, "cache {:?}, {:?}", kc.meta, vc.meta);
            assert!(len <= room && k_new.meta.shape()[1] == nkv && v_new.meta.shape() == k_new.meta.shape(), "{len} keys of {:?}, new {:?}", kc.meta, k_new.meta);
            assert!(cos.meta.shape() == sin.meta.shape() && rope <= hd && (cos.meta.shape()[0] >= k || cos.meta.strides()[0] == 0) && positions.meta.shape().num_elements() >= k, "rope {:?}", cos.meta);
            assert!([&q, &k_new, v_new, cos, sin, kc].iter().all(|t| t.meta.strides()[3] == 1), "heads lie in one piece");
            let scale = 1.0 / (hd as f32).sqrt();
            if (planes, splits, unroll) == PHASES {
                // SAFETY: `sizes` are the tensors' own, held against each other above.
                unsafe {
                    attention_phases_kernel::launch_unchecked::<R>(
                        client,
                        CubeCount::Static(u32::try_from(heads).expect("heads fit u32"), 1, 1),
                        CubeDim::new_2d(32, planes),
                        hd / 32,
                        q.clone().into_tensor_arg(),
                        k_new.clone().into_tensor_arg(),
                        v_new.clone().into_tensor_arg(),
                        cos.clone().into_tensor_arg(),
                        sin.clone().into_tensor_arg(),
                        positions.clone().into_tensor_arg(),
                        kc.clone().into_tensor_arg(),
                        vc.clone().into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        gq.clone().into_tensor_arg(),
                        gk.clone().into_tensor_arg(),
                        eps_q,
                        eps_k,
                        scale,
                        rope as u32,
                        window,
                        cap,
                        sizes[0],
                        sizes[1],
                        sizes[2],
                        sizes[3],
                        sizes[4],
                        sizes[5],
                        sizes[6],
                        sizes[7],
                        sizes[8],
                        sizes[9],
                        sizes[10],
                        sizes[11],
                        sizes[12],
                        sizes[13],
                        sizes[14],
                        sizes[15],
                        banded,
                        caps,
                        hd as u32,
                        group as u32,
                        norms,
                        len as u32,
                    );
                }
                return;
            }
            let (part, ml) = if splits == 1 {
                // Neither is written: any buffer of rank 2 stands in.
                (out.clone(), out.clone())
            } else {
                let s = splits as usize;
                (
                    empty_device::<R, f32>(client.clone(), device.clone(), Shape::new([s * heads * group * hd])),
                    empty_device::<R, f32>(client.clone(), device.clone(), Shape::new([s * heads * group * 2])),
                )
            };
            // SAFETY: `sizes` are the tensors' own, held against each other above.
            unsafe {
                attention_step_kernel::launch_unchecked::<R>(
                    client,
                    CubeCount::Static(splits, u32::try_from(heads).expect("heads fit u32"), 1),
                    CubeDim::new_2d(32, planes),
                    hd / 32,
                    q.clone().into_tensor_arg(),
                    k_new.clone().into_tensor_arg(),
                    v_new.clone().into_tensor_arg(),
                    cos.clone().into_tensor_arg(),
                    sin.clone().into_tensor_arg(),
                    positions.clone().into_tensor_arg(),
                    kc.clone().into_tensor_arg(),
                    vc.clone().into_tensor_arg(),
                    part.clone().into_tensor_arg(),
                    ml.clone().into_tensor_arg(),
                    gq.clone().into_tensor_arg(),
                    gk.clone().into_tensor_arg(),
                    eps_q,
                    eps_k,
                    scale,
                    rope as u32,
                    heads as u32,
                    splits,
                    window,
                    cap,
                    sizes[0],
                    sizes[1],
                    sizes[2],
                    sizes[3],
                    sizes[4],
                    sizes[5],
                    sizes[6],
                    sizes[7],
                    sizes[8],
                    sizes[9],
                    sizes[10],
                    sizes[11],
                    sizes[12],
                    sizes[13],
                    sizes[14],
                    sizes[15],
                    banded,
                    caps,
                    hd as u32,
                    group as u32,
                    norms,
                    planes,
                    splits == 1,
                    unroll,
                );
            }
            if splits > 1 {
                // SAFETY: `part` and `ml` are made above for `splits` shares of every head.
                unsafe {
                    attention_merge_kernel::launch_unchecked::<R>(
                        client,
                        cubes(heads * group * hd, 256),
                        CubeDim::new_1d(256),
                        part.into_tensor_arg(),
                        ml.into_tensor_arg(),
                        out.clone().into_tensor_arg(),
                        (heads * group) as u32,
                        splits,
                        (nh * hd) as u32,
                        stride(out, 0),
                        hd as u32,
                    );
                }
            }
        }
    }

    /// `heads [k, n, 1, hd]`, one behind the other, normed `gamma`'s width at
    /// a time.
    fn normed<R: CubeRuntime>(heads: &CubeTensor<R>, gamma: &CubeTensor<R>, eps: f32) -> CubeTensor<R> {
        let shape = heads.meta.shape().clone();
        let n = gamma.meta.shape()[0];
        let as_rows = |t: &CubeTensor<R>, shape: Shape| CubeTensor::new_contiguous(t.client.clone(), t.device.clone(), shape, t.handle.clone(), t.dtype);
        let rows = as_rows(heads, Shape::new([shape.num_elements() / n, n]));
        let y = into_contiguous(<CubeBackend<R> as KQuantGpuOps>::fused_rms_norm(rows, gamma.clone(), eps));
        as_rows(&y, shape)
    }

    /// `t` with every head right behind the one before it.
    fn packed<R: CubeRuntime>(t: CubeTensor<R>) -> CubeTensor<R> {
        let [k, n, _, hd] = t.meta.shape().dims::<4>();
        let s = t.meta.strides();
        if s[3] == 1 && (n == 1 || s[1] == hd) && (k == 1 || s[0] == n * hd) { t } else { into_contiguous(t) }
    }

    /// `t`, or a copy when somebody else holds its buffer.
    pub(in crate::nn) fn owned<R: CubeRuntime>(t: CubeTensor<R>) -> CubeTensor<R> {
        if t.can_mut() && t.is_nonoverlapping() { t } else { t.copy() }
    }

    fn cubes(units: usize, per: usize) -> CubeCount {
        CubeCount::Static(u32::try_from(units.div_ceil(per)).expect("units fit u32"), 1, 1)
    }

    /// One [`conv_step_kernel`] launch, `window` rolled in place.
    pub(in crate::nn) fn launch_conv_step<R: CubeRuntime>(bcx: &CubeTensor<R>, window: &CubeTensor<R>, taps: &CubeTensor<R>, out: &CubeTensor<R>) {
        let [k, d] = out.meta.shape().dims::<2>();
        let ([ks, three], [slots, dw, past], [td, _, tk]) = (bcx.meta.shape().dims::<2>(), window.meta.shape().dims::<3>(), taps.meta.shape().dims::<3>());
        assert!(ks >= k && three == 3 * d && slots >= k && dw == d && td == d && tk == past + 1 && past > 0, "{:?}, {:?}, {:?}", bcx.meta, window.meta, taps.meta);
        // SAFETY: just checked.
        unsafe {
            conv_step_kernel::launch_unchecked::<R>(
                &bcx.client,
                cubes(k * d, 256),
                CubeDim::new_1d(256),
                bcx.clone().into_tensor_arg(),
                window.clone().into_tensor_arg(),
                taps.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                window.meta.shape()[2] as u32,
            );
        }
    }

    impl<R: CubeRuntime> StepGpuOps for CubeBackend<R> {
        fn attention_step(
            q: FloatTensor<Self>,
            k_new: FloatTensor<Self>,
            v_new: FloatTensor<Self>,
            cos: FloatTensor<Self>,
            sin: FloatTensor<Self>,
            positions: IntTensor<Self>,
            kc: FloatTensor<Self>,
            vc: FloatTensor<Self>,
            gq: FloatTensor<Self>,
            gk: FloatTensor<Self>,
            eps: Option<[f32; 2]>,
            len: usize,
            window: Option<usize>,
            cap: Option<f32>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let (kc, vc) = (owned(kc), owned(vc));
            let [k, nh, _, hd] = q.meta.shape().dims::<4>();
            let [_, nkv, _, _] = kc.meta.shape().dims::<4>();
            let group = nh / nkv;
            let heads = k * nkv;
            let client = q.client.clone();
            let device = q.device.clone();
            let out = empty_device::<R, f32>(client.clone(), device.clone(), Shape::new([k, nh * hd]));
            let (gq, gk) = (into_contiguous(gq), into_contiguous(gk));
            let (q, k_new) = if eps.is_some() { (packed(q), packed(k_new)) } else { (q, k_new) };
            let widths = eps.map_or([0; 2], |_| [&gq, &gk].map(|g| g.meta.shape()[0]));
            let step = Step { q, k_new, v_new, cos, sin, out, gq, gk, eps, len, window, cap };
            let key = (format!("{device:?}"), hd, group, heads, len, widths, usize::from(window.is_some()) + 2 * usize::from(cap.is_some()));
            // Every slot at the same position; one tensor a position.
            let raced = {
                let (client, device, dtype) = (client.clone(), device.clone(), positions.dtype);
                move || {
                    raced_positions(len).map(|at| {
                        let at = vec![i32::try_from(at).expect("bucket fits i32"); k];
                        let handle = client.create_from_slice(i32::as_bytes(&at));
                        CubeTensor::new_contiguous(client.clone(), device.clone(), Shape::new([k]), handle, dtype)
                    })
                }
            };
            // The copies exist only while a race runs.
            let trial = std::cell::OnceCell::new();
            let turn = std::cell::Cell::new(0);
            let run = |c| {
                let (p, kt, vt) = trial.get_or_init(|| (raced(), kc.copy(), vc.copy()));
                step.launch(c, &p[turn.replace(turn.get() + 1) % RACED], kt, vt);
            };
            let config = config_for(&client, key, &run, || {
                let like = [&step.q, &step.k_new, &step.v_new, &step.cos, &step.sin, &step.out, &step.gq, &step.gk, &kc, &vc].map(Like::new);
                let bytes = like.iter().map(Like::bytes).sum();
                let raced = raced.clone();
                let make: MakeRun = Box::new(move || {
                    let [q, k_new, v_new, cos, sin, out, gq, gk, kc, vc] = like.each_ref().map(Like::make);
                    let (step, p) = (Step { q, k_new, v_new, cos, sin, out, gq, gk, eps, len, window, cap }, raced());
                    let turn = std::cell::Cell::new(0);
                    Box::new(move |c| step.launch(c, &p[turn.replace(turn.get() + 1) % RACED], &kc, &vc))
                });
                (bytes, make)
            });
            step.launch(config, &positions, &kc, &vc);
            (step.out, kc, vc)
        }

        fn conv_step(bcx: FloatTensor<Self>, window: FloatTensor<Self>, taps: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let window = owned(window);
            let [k, d3] = bcx.meta.shape().dims::<2>();
            let out = empty_device::<R, f32>(bcx.client.clone(), bcx.device.clone(), Shape::new([k, d3 / 3]));
            launch_conv_step(&bcx, &window, &into_contiguous(taps), &out);
            (out, window)
        }

        fn add_norm(a: FloatTensor<Self>, b: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let (a, b, gamma) = (into_contiguous(a), into_contiguous(b), into_contiguous(gamma));
            let [r, d] = a.meta.shape().dims::<2>();
            let client = a.client.clone();
            let make = || empty_device::<R, f32>(client.clone(), a.device.clone(), Shape::new([r, d]));
            let (sum, out) = (make(), make());
            assert!(b.meta.shape().dims::<2>() == [r, d] && gamma.meta.shape().num_elements() == d, "{:?} + {:?}", a.meta, b.meta);
            // SAFETY: just checked; the rest is made here.
            unsafe {
                add_norm_kernel::launch_unchecked::<R>(
                    &client,
                    CubeCount::Static(u32::try_from(r).expect("rows fit u32"), 1, 1),
                    CubeDim::new_1d(256),
                    a.clone().into_tensor_arg(),
                    b.into_tensor_arg(),
                    gamma.into_tensor_arg(),
                    sum.clone().into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    eps,
                    u32::try_from(d.div_ceil(256)).expect("width fits u32"),
                );
            }
            (sum, out)
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::StepGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    /// Which [`StepGpuOps`] op a stream op re-enters.
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Attention { len: usize, eps: Option<[f32; 2]>, window: Option<usize>, cap: Option<f32> },
        Conv,
        AddNorm { eps: f32 },
    }

    #[derive(Clone, Debug)]
    struct Step<B> {
        desc: CustomOpIr,
        kind: Kind,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + StepGpuOps> Operation<B1::FusionRuntime> for Step<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ins = &self.desc.inputs;
            let outs: Vec<FloatTensor<B1>> = match self.kind {
                Kind::Attention { len, eps, window, cap } => {
                    let mut f = |i: usize| handles.get_float_tensor::<B1>(&ins[i]);
                    let (q, k, v, cos, sin, kc, vc) = (f(0), f(1), f(2), f(3), f(4), f(5), f(6));
                    let (gq, gk) = (f(7), f(8));
                    let positions = handles.get_int_tensor::<B1>(&ins[9]);
                    let (y, kc, vc) = B1::attention_step(q, k, v, cos, sin, positions, kc, vc, gq, gk, eps, len, window, cap);
                    vec![y, kc, vc]
                }
                Kind::Conv => {
                    let mut f = |i: usize| handles.get_float_tensor::<B1>(&ins[i]);
                    let (x, w, t) = (f(0), f(1), f(2));
                    let (y, w) = B1::conv_step(x, w, t);
                    vec![y, w]
                }
                Kind::AddNorm { eps } => {
                    let mut f = |i: usize| handles.get_float_tensor::<B1>(&ins[i]);
                    let (a, b, g) = (f(0), f(1), f(2));
                    let (s, n) = B1::add_norm(a, b, g, eps);
                    vec![s, n]
                }
            };
            for (ir, t) in self.desc.outputs.iter().zip(outs) {
                handles.register_float_tensor::<B1>(&ir.id, t);
            }
        }
    }

    fn register<B: FusionBackend + StepGpuOps, const N: usize>(
        client: &burn_fusion::Client<B::FusionRuntime>,
        name: &'static str,
        kind: Kind,
        inputs: &[TensorIr],
        shapes: [Shape; N],
    ) -> [FloatTensor<Fusion<B>>; N] {
        let outs = shapes.map(|s| TensorIr::uninit(client.create_empty_handle(), s, DType::F32));
        let desc = CustomOpIr::new(name, inputs, &outs);
        client
            .register(StreamId::current(), OperationIr::Custom(desc.clone()), Step::<B> { desc, kind, _b: core::marker::PhantomData })
            .outputs()
    }

    impl<B: FusionBackend + StepGpuOps> StepGpuOps for Fusion<B> {
        fn attention_step(
            q: FloatTensor<Self>,
            k_new: FloatTensor<Self>,
            v_new: FloatTensor<Self>,
            cos: FloatTensor<Self>,
            sin: FloatTensor<Self>,
            positions: IntTensor<Self>,
            kc: FloatTensor<Self>,
            vc: FloatTensor<Self>,
            gq: FloatTensor<Self>,
            gk: FloatTensor<Self>,
            eps: Option<[f32; 2]>,
            len: usize,
            window: Option<usize>,
            cap: Option<f32>,
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let client = q.client.clone();
            let shapes = [Shape::new([q.shape[0], q.shape[1] * q.shape[3]]), kc.shape.clone(), vc.shape.clone()];
            let ins = [q.into_ir(), k_new.into_ir(), v_new.into_ir(), cos.into_ir(), sin.into_ir(), kc.into_ir(), vc.into_ir(), gq.into_ir(), gk.into_ir(), positions.into_ir()];
            let [y, kc, vc] = register::<B, 3>(&client, "mummu_attention_step", Kind::Attention { len, eps, window, cap }, &ins, shapes);
            (y, kc, vc)
        }

        fn conv_step(bcx: FloatTensor<Self>, window: FloatTensor<Self>, taps: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let client = bcx.client.clone();
            let shapes = [Shape::new([bcx.shape[0], bcx.shape[1] / 3]), window.shape.clone()];
            let [y, w] = register::<B, 2>(&client, "mummu_conv_step", Kind::Conv, &[bcx.into_ir(), window.into_ir(), taps.into_ir()], shapes);
            (y, w)
        }

        fn add_norm(a: FloatTensor<Self>, b: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let client = a.client.clone();
            let shapes = [a.shape.clone(), a.shape.clone()];
            let [s, n] = register::<B, 2>(&client, "mummu_add_norm", Kind::AddNorm { eps }, &[a.into_ir(), b.into_ir(), gamma.into_ir()], shapes);
            (s, n)
        }
    }
}

/// Tests pin the attention's launch shape (planes, splits, unroll).
#[cfg(test)]
static FORCE: std::sync::Mutex<Option<(u32, u32, u32)>> = std::sync::Mutex::new(None);

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn rnd(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    /// The fused step against an f64 reference of RoPE + softmax attention,
    /// two slots at different positions (first, middle, last of the
    /// bucket), partial and full RoPE, every launch shape; and the cache
    /// row it writes.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_attention_step_matches_exact() {
        let device = crate::backend::cuda_device();
        let int = crate::backend::int_dtype(&device);
        let mut seed = 3u64;
        for &(nh, nkv, hd, rope, cap, len, pos, window, top, whole) in &[
            (12usize, 2usize, 128usize, 128usize, 512usize, 256usize, [37usize, 255usize], None, None, None),
            (12, 2, 64, 64, 256, 256, [37, 255], None, None, Some(false)),
            (4, 4, 128, 128, 256, 256, [0, 200], None, None, Some(true)),
            (4, 1, 256, 256, 1100, 1024, [40, 1023], Some(512usize), None, Some(false)),
            (8, 4, 256, 256, 300, 256, [0, 200], Some(64), Some(1.5f32), None),
            (12, 4, 64, 64, 512, 512, [130, 511], Some(129), Some(3.0), Some(true)),
            (16, 4, 64, 64, 256, 256, [0, 130], None, None, None),
            (4, 4, 32, 16, 300, 256, [1, 99], None, None, Some(false)),
        ] {
            let slots = 2usize;
            let g = nh / nkv;
            let qv = rnd(&mut seed, slots * nh * hd);
            let kn = rnd(&mut seed, slots * nkv * hd);
            let vn = rnd(&mut seed, slots * nkv * hd);
            // A norm per head, or one over all of a slot's.
            let norms = whole.map(|whole| {
                [nh, nkv].map(|n| {
                    let width = if whole { n * hd } else { hd };
                    let mut m = crate::nn::rms_norm(width, 1e-3, &device);
                    let g = rnd(&mut seed, width);
                    m.gamma = burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(g.clone(), [width]), &device));
                    (m, g)
                })
            });
            let normed = |i: usize, x: &[f32]| -> Vec<f32> {
                let Some(n) = &norms else { return x.to_vec() };
                let g = &n[i].1;
                let rows = x.chunks(g.len()).flat_map(|row| {
                    let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / g.len() as f64 + 1e-3).sqrt();
                    row.iter().zip(g).map(move |(v, g)| (f64::from(*v) / rms * f64::from(*g)) as f32)
                });
                rows.collect()
            };
            let (qn, knn) = (normed(0, &qv), normed(1, &kn));
            let kcv = rnd(&mut seed, slots * nkv * cap * hd);
            let vcv = rnd(&mut seed, slots * nkv * cap * hd);
            let (cos, sin) = crate::nn::rope_tables(cap, 0, rope, 1e4, &device);
            let (ch, sh) = (host(cos.clone()), host(sin.clone()));
            let rot = |x: &[f32], p: usize| -> Vec<f64> {
                let half = rope / 2;
                (0..hd)
                    .map(|d| {
                        let v = f64::from(x[d]);
                        if d >= rope {
                            return v;
                        }
                        let (c, s) = (f64::from(ch[p * rope + d]), f64::from(sh[p * rope + d]));
                        if d < half { v * c - f64::from(x[d + half]) * s } else { v * c + f64::from(x[d - half]) * s }
                    })
                    .collect()
            };
            let mut want = vec![0f64; slots * nh * hd];
            for s in 0..slots {
                for h in 0..nh {
                    let b = h / g;
                    let q = rot(&qn[(s * nh + h) * hd..][..hd], pos[s]);
                    let new_k = rot(&knn[(s * nkv + b) * hd..][..hd], pos[s]);
                    let row = |c: &[f32], j: usize| -> Vec<f64> { c[((s * nkv + b) * cap + j) * hd..][..hd].iter().map(|&x| f64::from(x)).collect() };
                    let new_v: Vec<f64> = vn[(s * nkv + b) * hd..][..hd].iter().map(|&x| f64::from(x)).collect();
                    let rows: Vec<(Vec<f64>, Vec<f64>)> = (window.map_or(0, |w| (pos[s] + 1).saturating_sub(w))..=pos[s]).map(|j| if j == pos[s] { (new_k.clone(), new_v.clone()) } else { (row(&kcv, j), row(&vcv, j)) }).collect();
                    let sc: Vec<f64> = rows.iter().map(|(k, _)| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).map(|x| top.map_or(x, |c| f64::from(c) * (x / f64::from(c)).tanh())).collect();
                    let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                    let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                    for d in 0..hd {
                        want[(s * nh + h) * hd + d] = rows.iter().zip(&sc).map(|((_, v), x)| (x - mx).exp() * v[d]).sum::<f64>() / z;
                    }
                }
            }
            let t4 = |v: &[f32], n: usize, c: usize| Tensor::<4>::from_data(TensorData::new(v.to_vec(), [slots, n, c, hd]), &device);
            let positions = Tensor::<1, Int>::from_data(TensorData::new(pos.map(|p| p as i32).to_vec(), [slots]), (&device, int));
            let pick = |t: &Tensor<4>| t.clone().reshape([cap, rope]).select(0, positions.clone()).reshape([slots, 1, 1, rope]);
            let (c, s) = (pick(&cos), pick(&sin));
            let shapes = [(4u32, 1u32, 1u32), (8, 1, 4), (32, 1, 2), (4, 8, 4), (16, 4, 1), (32, 0, 4)];
            let apart = shapes.map(|(p, s, u)| (p, s, u + 256)).into_iter().filter(|_| norms.is_some());
            for shape in shapes.into_iter().chain(apart).map(Some).chain([None]) {
                *FORCE.lock().unwrap() = shape;
                let cache = (t4(&kcv, nkv, cap), t4(&vcv, nkv, cap));
                let (y, (kc, vc)) = attention_step(t4(&qv, nh, 1), t4(&kn, nkv, 1), t4(&vn, nkv, 1), &c, &s, &positions, cache, len, norms.as_ref().map(|n| n.each_ref().map(|n| &n.0)), (window, top));
                let got = host(y);
                *FORCE.lock().unwrap() = None;
                for (i, (a, g)) in want.iter().zip(&got).enumerate() {
                    assert!((a - f64::from(*g)).abs() <= 3e-5 * (1.0 + a.abs()), "hd{hd} g{g} {shape:?} [{i}]: {a} vs {g}");
                }
                // The cache: the new row where it belongs, all else as it was.
                let (kc, vc) = (host(kc), host(vc));
                for s in 0..slots {
                    for b in 0..nkv {
                        let new_k = rot(&knn[(s * nkv + b) * hd..][..hd], pos[s]);
                        for j in 0..cap {
                            let at = ((s * nkv + b) * cap + j) * hd;
                            for d in 0..hd {
                                let (wk, wv) = if j == pos[s] { (new_k[d] as f32, vn[(s * nkv + b) * hd + d]) } else { (kcv[at + d], vcv[at + d]) };
                                assert!((kc[at + d] - wk).abs() <= 1e-6 * (1.0 + wk.abs()), "k cache slot {s} head {b} row {j}");
                                assert_eq!(vc[at + d], wv, "v cache slot {s} head {b} row {j}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Three rolled steps of the fused conv over the first of two slots
    /// match the sum it stands for, and leave the idle slot alone.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_conv_step_matches_sum() {
        let device = crate::backend::cuda_device();
        let (d, kk) = (300usize, 3usize);
        let mut seed = 11u64;
        let taps = rnd(&mut seed, d * kk);
        let mut win = rnd(&mut seed, 2 * d * (kk - 1));
        let mut w = Tensor::<3>::from_data(TensorData::new(win.clone(), [2, d, kk - 1]), &device);
        let tt = Tensor::<3>::from_data(TensorData::new(taps.clone(), [d, 1, kk]), &device);
        for _ in 0..3 {
            let x = rnd(&mut seed, 3 * d);
            let (y, w2) = conv_step(Tensor::<2>::from_data(TensorData::new(x.clone(), [1, 3 * d]), &device), w, tt.clone());
            w = w2;
            let y = host(y);
            for c in 0..d {
                let new = x[c] * x[c + 2 * d];
                let full = [win[c * 2], win[c * 2 + 1], new];
                let want = x[c + d] * full.iter().zip(&taps[c * kk..]).map(|(a, b)| a * b).sum::<f32>();
                assert!((want - y[c]).abs() <= 1e-5 * (1.0 + want.abs()), "[{c}] {want} vs {}", y[c]);
                win[c * 2] = win[c * 2 + 1];
                win[c * 2 + 1] = new;
            }
            assert_eq!(host(w.clone()), win, "rolled window");
        }
    }

    /// The sum is exact, the norm matches burn's module.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_add_norm_matches_module() {
        let device = crate::backend::cuda_device();
        for d in [1000usize, 1536, 2048] {
            let mut seed = 5u64;
            let mut m = crate::nn::rms_norm(d, 1e-6, &device);
            m.gamma = burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(rnd(&mut seed, d), [d]), &device));
            let t = |v: Vec<f32>| Tensor::<3>::from_data(TensorData::new(v, [2, 1, d]), &device);
            let (a, b) = (t(rnd(&mut seed, 2 * d)), t(rnd(&mut seed, 2 * d)));
            let (s, n) = add_norm(&m, &a, &b).expect("supported");
            let sum = a + b;
            assert_eq!(host(s), host(sum.clone()));
            for (x, y) in host(m.forward(sum)).iter().zip(&host(n)) {
                assert!((x - y).abs() <= 1e-5 * (1.0 + x.abs()), "{x} vs {y}");
            }
        }
    }
}
