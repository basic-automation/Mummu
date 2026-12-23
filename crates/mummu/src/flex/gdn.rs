//! **The fused host GDN step (SPEC P3): one function where nine dispatches
//! were, for one token or a whole prompt.**
//!
//! A host-resident Gated `DeltaNet` layer at decode (`t == 1`) spends more on
//! *op plumbing* than on arithmetic: the tensor path issues ~9 small Burn
//! ops (conv window cat/mul/sum, `SiLU`, three narrows, two L2 norms, a
//! repeat, the recurrence's five ops, the gated `RMSNorm`) per layer per
//! token, each with dispatch overhead and fresh allocations, over tensors
//! of a few kilobytes. The information-theoretic floor is two passes over
//! the recurrent state `S` (~64 KiB/head — L2-resident) plus one sweep
//! over ~50 KB of activations: tens of microseconds, not milliseconds.
//!
//! [`gdn_step`] evaluates the whole middle of the layer — everything
//! between the input projections and the output projection — as one
//! host function on plain `f32` slices:
//!
//! 1. **Conv + `SiLU` + split, one sweep** (P3.3): the depthwise causal conv
//!    at decode is a `kk`-tap FIR against a rolling ring of the last
//!    `kk-1` mix columns; evaluated per channel with the ring update in
//!    the same pass, and "split" is an offset, not an op.
//! 2. **Gates in scalar registers** (P3.4): `beta = sigma(b)`,
//!    `g = softplus(a_logit + dt_bias) * a`, `gamma = exp(g)` — per head,
//!    exact transcendentals (they are nothing next to the state passes).
//! 3. **Two-pass recurrence via output correction** (P3.1): the identity
//!    `S_t^T q = gamma * (S_{t-1}^T q) + (q . k) * dv` lets ONE read pass
//!    over `S` produce both `S^T q` and `S^T k`, and one write pass apply
//!    the decay and the rank-1 update — two passes over state where the
//!    naive order takes three. Heads are independent and run across the
//!    rayon pool.
//! 4. **Gated `RMSNorm` fused into the head epilogue**: `RMS(o) * gamma *
//!    act(z)` per head, written straight into the output slice. `act` is
//!    the layer's [`GdnGate`]: `silu` for qwen35, `sigmoid` for qwen4exp —
//!    the one numerical difference between the two families' `DeltaNets`.
//!
//! The projections stay OUTSIDE this function on purpose: they already run
//! as single packed-GEMV dispatches (the VNNI twin path), and keeping them
//! at the tensor level means the fused middle composes with every weight
//! format the projections support. Exactness: same f32 arithmetic as the
//! tensor path up to summation order — the oracle test in
//! `models/qwen35.rs` holds the two to 1e-5 with the recurrence state
//! carried across steps.
//!
//! `MUMMU_FUSED_GDN=0/off/false` restores the tensor path (the repo's
//! standard downgrade contract); [`force_disable`] is the programmatic
//! kill switch tests use.

use super::elementwise::{self, simd};
use mummu_num::f32_from_usize;

/// The activation applied to the gate `z` in the `DeltaNet`'s gated output
/// `RMSNorm` (`RMS(o) * gamma * act(z)`).
///
/// Two families share every other line of the GDN block and differ only
/// here: llama.cpp's `qwen35` graph builds `ggml_silu(z)`, its `qwen4exp`
/// graph `ggml_sigmoid(z)` (`build_norm_gated` in each). The GGUF header
/// carries no key for it — the architecture name decides — so the loader
/// that knows the architecture sets it. Deliberately no `Default`: a config
/// literal that forgets to choose must fail to compile, not silently run
/// the other family's gate (that error is invisible until a parity run).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnGate {
    /// `z * sigmoid(z)` — qwen35 / Qwen3.5-family checkpoints.
    Silu,
    /// `sigmoid(z)` — qwen4exp (Qwen3.8-Flash-Next).
    Sigmoid,
}

/// How the `DeltaNet` L2-normalizes each q and k head before the recurrence.
///
/// The two forms agree to ~ε/(2‖x‖²) relative, which is invisible at unit
/// norm but not on real checkpoints: Flash-Next's keys reach ‖k‖ ≈ 1e-3
/// after conv + `SiLU` (layers 16, 28, 34, 38 of the parity prompt), where
/// `max(‖x‖, 1e-6)` and `sqrt(‖x‖² + 1e-6)` differ by up to 40% per head
/// and the block output by 1.5e-2 relative. Measured against a
/// full-precision llama.cpp b10991 dump (teacher-forced, same inputs):
/// [`GdnL2::AddEps`] reproduces its `k_conv_predelta` to 5e-8,
/// [`GdnL2::ClampNorm`] misses by 2.8e-2. Deliberately no `Default`, as
/// for [`GdnGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnL2 {
    /// `x / max(‖x‖, ε)` — `ggml_l2_norm`, which llama.cpp's `DeltaNet` graphs
    /// used before PR #28068 (b10760 and older, e.g. ollama 0.34.0's bundled
    /// llama-server) and qwen35 here used until 2026-09-16. Kept to reproduce
    /// those references.
    ClampNorm,
    /// `x / sqrt(‖x‖² + ε)` — transformers' (FLA) `l2norm` and llama.cpp's
    /// `build_gdn_l2_norm` (`rms_norm(x, ε/n) / sqrt(n)`) since PR #28068,
    /// used by its qwen35 and qwen4exp graphs (b10991 onward). Both mummu
    /// families use it.
    AddEps,
}

impl GdnL2 {
    /// The L2 denominator for a head whose squared entries sum to `sum_sq`.
    ///
    /// Returned as the norm rather than its inverse so callers divide by it:
    /// `scale / n` and `scale * (1 / n)` differ by one ulp on about a quarter
    /// of f32 inputs, and the [`GdnL2::ClampNorm`] arm stays bit-identical to
    /// the fused step qwen35 measurements before 2026-09-16 were taken with.
    #[inline]
    #[must_use]
    pub fn norm(self, sum_sq: f32, eps: f32) -> f32 {
        match self {
            Self::ClampNorm => sum_sq.sqrt().max(eps),
            Self::AddEps => (sum_sq + eps).sqrt(),
        }
    }
}

impl GdnGate {
    /// The gate activation at one scalar.
    #[inline]
    #[must_use]
    pub fn apply(self, z: f32) -> f32 {
        match self {
            Self::Silu => silu(z),
            Self::Sigmoid => sigmoid(z),
        }
    }
}

/// Everything the fused middle needs besides the per-token activations:
/// dimensions and the small per-layer weights, extracted once per layer at
/// first use and cached on the module.
#[derive(Debug)]
pub struct GdnMiddle {
    /// Key/query heads.
    pub hk: usize,
    /// Value heads (a multiple of `hk`; head `h` reads k-head `h % hk`).
    pub hv: usize,
    /// Per-head key/value width.
    pub ds: usize,
    /// Conv kernel taps.
    pub kk: usize,
    /// `2 * hk * ds + hv * ds` — the mix width.
    pub conv_dim: usize,
    /// `hk * ds`.
    pub key_dim: usize,
    /// `hv * ds`.
    pub d_inner: usize,
    /// Epsilon of the q/k L2 norms (the model's `rms_norm_eps`).
    pub l2_eps: f32,
    /// Where that epsilon enters the q/k L2 norms.
    pub l2: GdnL2,
    /// Epsilon inside the gated `RMSNorm`.
    pub norm_eps: f32,
    /// `1 / sqrt(ds)`, folded into the normalized q.
    pub scale: f32,
    /// Depthwise conv taps, `[conv_dim][kk]` row-major, tap 0 = oldest.
    pub conv_w: Vec<f32>,
    /// Decay bias per value head.
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head (negative).
    pub a: Vec<f32>,
    /// Gated `RMSNorm` gain over `ds`.
    pub gamma: Vec<f32>,
    /// Activation on `z` in the gated `RMSNorm` epilogue.
    pub gate: GdnGate,
}

impl GdnMiddle {
    /// Ring length in floats: `conv_dim * (kk - 1)`, channel-major,
    /// position 0 = oldest.
    #[must_use]
    pub const fn ring_len(&self) -> usize {
        self.conv_dim * (self.kk - 1)
    }

    /// State length in floats: `hv * ds * ds`, head-major, each head's
    /// `S[i_key][j_value]` row-major.
    #[must_use]
    pub const fn state_len(&self) -> usize {
        self.hv * self.ds * self.ds
    }
}

/// Is the fused host path enabled? Always, unless [`force_disable`] —
/// A/B tests of the tensor path use it.
#[must_use]
pub fn enabled() -> bool {
    !FORCE_OFF.load(std::sync::atomic::Ordering::Relaxed) && super::switches::gdn_on()
}

/// Tests: the switch below is process-global, so a test that flips it
/// holds this for writing, and a test whose assertion needs one path for
/// its whole run (two forwards compared bit for bit) holds it for reading.
#[cfg(test)]
pub(crate) static TOGGLE_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

static FORCE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Programmatic kill switch (stronger than the env). Not per-thread —
/// callers serialize, exactly like `flex::registry::force_disable`.
pub fn force_disable(v: bool) {
    FORCE_OFF.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Numerically-stable `softplus(x) = ln(1 + e^x)`.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically-stable logistic sigmoid.
#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// The tokens' activations (`t` rows each), bundled so [`gdn_step`] stays inside the
/// argument budget.
///
/// Every field is a borrowed slice, so the struct is `Copy` and passing it
/// by value moves four fat pointers — the callee destructures it back into
/// the same four bindings it always had.
#[derive(Clone, Copy, Debug)]
pub struct GdnInputs<'a> {
    /// The qkv projection's output, `[t * conv_dim]`, PRE-conv.
    pub mixed: &'a [f32],
    /// The gate projection's output, `[t * d_inner]`.
    pub z: &'a [f32],
    /// Per-v-head β logits, `[t * hv]`.
    pub beta_logits: &'a [f32],
    /// Per-v-head α logits, `[t * hv]`.
    pub alpha_logits: &'a [f32],
}

/// Checks every length [`gdn_step`] depends on; returns the token count.
#[inline]
fn assert_shapes(
    mid: &GdnMiddle,
    input: GdnInputs<'_>,
    ring: &[f32],
    state: &[f32],
    gated: &[f32],
) -> usize {
    let (hv, ds, kk) = (mid.hv, mid.ds, mid.kk);
    let t = input.mixed.len() / mid.conv_dim;
    assert_eq!(input.mixed.len(), t * mid.conv_dim, "mixed width");
    assert_eq!(input.z.len(), t * mid.d_inner, "z width");
    assert_eq!(input.beta_logits.len(), t * hv, "beta width");
    assert_eq!(input.alpha_logits.len(), t * hv, "alpha width");
    assert_eq!(ring.len(), mid.ring_len(), "ring length");
    assert_eq!(state.len(), mid.state_len(), "state length");
    assert_eq!(gated.len(), t * mid.d_inner, "output length");
    assert_eq!(mid.conv_w.len(), mid.conv_dim * kk, "conv taps");
    assert_eq!(mid.gamma.len(), ds, "norm gain");
    t
}

/// The FIR of one channel per element and the ring's roll, for a kernel
/// of `K = T + 1` taps: a fixed `K` is what lets the loop vectorise across
/// channels.
#[inline(always)]
fn fir_fixed<const K: usize, const T: usize>(mixed: &[f32], taps: &[f32], ring: &mut [f32], out: &mut [f32]) {
    let taps = taps.as_chunks::<K>().0;
    let ring = ring.as_chunks_mut::<T>().0;
    for (((&new, w), old), out) in mixed.iter().zip(taps).zip(ring).zip(out) {
        let mut acc = new * w[T];
        for i in 0..T {
            acc += old[i] * w[i];
        }
        *out = acc;
        let mut next = [new; T];
        next[..T - 1].copy_from_slice(&old[1..]);
        *old = next;
    }
}

simd! {
    /// Pass 1: FIR, ring roll and `SiLU`, one sweep over the mix.
    fn conv_silu(mixed: &[f32], taps: &[f32], ring: &mut [f32], out: &mut [f32]) {
        let kk = taps.len() / mixed.len();
        match kk {
            2 => fir_fixed::<2, 1>(mixed, taps, ring, out),
            3 => fir_fixed::<3, 2>(mixed, taps, ring, out),
            4 => fir_fixed::<4, 3>(mixed, taps, ring, out),
            _ => {
                let old = ring.chunks_exact_mut(kk - 1);
                for (((&new, w), old), out) in mixed.iter().zip(taps.chunks_exact(kk)).zip(old).zip(out.iter_mut()) {
                    let mut acc = new * w[kk - 1];
                    for (r, w) in old.iter().zip(w) {
                        acc += r * w;
                    }
                    *out = acc;
                    old.copy_within(1.., 0);
                    old[kk - 2] = new;
                }
            }
        }
        for x in out {
            *x *= elementwise::sigmoid(*x);
        }
    }
}

simd! {
    /// [`conv_silu`] of one row whose earlier rows still lie in memory:
    /// `rows` and `taps` oldest first, the row itself last. The same sums in
    /// the same order, across channels instead of along a ring.
    fn conv_silu_row(rows: &[&[f32]], taps: &[&[f32]], out: &mut [f32]) {
        let last = rows.len() - 1;
        for ((out, x), w) in out.iter_mut().zip(rows[last]).zip(taps[last]) {
            *out = x * w;
        }
        for (row, taps) in rows[..last].iter().zip(taps) {
            for ((out, x), w) in out.iter_mut().zip(*row).zip(*taps) {
                *out += x * w;
            }
        }
        for x in out {
            *x *= elementwise::sigmoid(*x);
        }
    }
}

/// `sum a[i] * b[i]` in 16 running sums, so it vectorises.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, ra), (b, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut acc = [0f32; 16];
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(a, b)| a * b).sum::<f32>()
}

/// What one value head reads: its key head's normalized `q` and `k`, its
/// slices of `v` and `z`, and its scalar gates.
#[derive(Clone, Copy)]
struct Head<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    z: &'a [f32],
    gain: &'a [f32],
    beta: f32,
    decay: f32,
    norm_eps: f32,
    gate: GdnGate,
}

simd! {
    /// Passes 2 and 3 and the epilogue of one value head over its state
    /// `s_mat` `[ds][ds]`; `tmp` holds `3 * ds` floats.
    fn head_step(h: Head<'_>, s_mat: &mut [f32], out: &mut [f32], tmp: &mut [f32]) {
        let ds = h.q.len();
        let (stq, tmp) = tmp.split_at_mut(ds);
        let (stk, dv) = tmp.split_at_mut(ds);
        stq.fill(0.0);
        stk.fill(0.0);
        // Read pass: stq = S^T q, stk = S^T k, one stream over S. Four rows
        // per sweep, added in row order, load and store the sums a quarter
        // as often.
        let mut rows = s_mat.chunks_exact(4 * ds);
        let at = ds / 4 * 4;
        for ((rows, q), k) in rows.by_ref().zip(h.q.as_chunks::<4>().0).zip(h.k.as_chunks::<4>().0) {
            let (r0, rows) = rows.split_at(ds);
            let (r1, rows) = rows.split_at(ds);
            let (r2, r3) = rows.split_at(ds);
            let (stq, stk, r3) = (&mut stq[..ds], &mut stk[..ds], &r3[..ds]);
            for j in 0..ds {
                stq[j] = stq[j] + r0[j] * q[0] + r1[j] * q[1] + r2[j] * q[2] + r3[j] * q[3];
                stk[j] = stk[j] + r0[j] * k[0] + r1[j] * k[1] + r2[j] * k[2] + r3[j] * k[3];
            }
        }
        for ((row, &q), &k) in rows.remainder().chunks_exact(ds).zip(&h.q[at..]).zip(&h.k[at..]) {
            for ((&s, stq), stk) in row.iter().zip(&mut *stq).zip(&mut *stk) {
                *stq += s * q;
                *stk += s * k;
            }
        }
        let qk = dot(h.q, h.k);

        // dv = beta * (v - gamma * S^T k); o = gamma * S^T q + (q.k) dv.
        // (q is pre-scaled, so (q.k) carries the attention scale too,
        // exactly the sequential order, which scales q before both the
        // output read and the correction term.) `stq` becomes `o`.
        for (((dv, o), &sk), &v) in dv.iter_mut().zip(&mut *stq).zip(&*stk).zip(h.v) {
            *dv = h.beta * (v - h.decay * sk);
            *o = h.decay * *o + qk * *dv;
        }

        // Write pass: S = gamma * S + k (x) dv.
        for (row, &k) in s_mat.chunks_exact_mut(ds).zip(h.k) {
            for (s, &dv) in row.iter_mut().zip(&*dv) {
                *s = h.decay * *s + k * dv;
            }
        }

        // Gated RMSNorm epilogue: RMS(o) * gamma_norm * act(z).
        let inv = 1.0 / (dot(stq, stq) / f32_from_usize(ds) + h.norm_eps).sqrt();
        let silu = h.gate == GdnGate::Silu;
        for (((out, &o), &gain), &z) in out.iter_mut().zip(&*stq).zip(h.gain).zip(h.z) {
            let act = elementwise::sigmoid(z);
            *out = o * inv * gain * if silu { z * act } else { act };
        }
    }
}

/// The fused middle of a GDN layer over one or more consecutive tokens of
/// one sequence (decode, a verify window, a whole prompt). See the module
/// doc for the pass structure. Arguments, with `t` tokens:
///
/// - `input`: the tokens' activations, row by row — see [`GdnInputs`].
/// - `ring`: the rolling conv window, `[conv_dim * (kk-1)]` (mutated).
/// - `state`: the recurrent memory, `[hv * ds * ds]` (mutated).
/// - `gated`: the output, `[t * d_inner]` — the rows the out projection
///   consumes (already RMS-normed and z-gated).
///
/// The kernels are plain loops the compiler vectorises for the widest
/// vectors this CPU has ([`simd`]). `std::simd` versions of the same loops
/// ran at the same speed (2026-12-23, within 5% at AVX2 and AVX-512), so
/// they stay plain and build on stable Rust. The state passes round like
/// the tensor path (a product, then a sum); only the sums over a head and
/// the activations differ from it, in the last bits.
///
/// Heads are independent, so each runs all its tokens in one task, with its
/// `ds * ds` of state staying in that core's cache; the result is bit for
/// bit that of `t` calls with one token each. Tasks go to the decode step's
/// team where one is open ([`super::team`]), else to the rayon pool.
///
/// # Panics
/// On any slice length mismatch — a wiring bug, never a workload.
pub fn gdn_step(
    mid: &GdnMiddle,
    input: GdnInputs<'_>,
    ring: &mut [f32],
    state: &mut [f32],
    gated: &mut [f32],
) {
    let t = assert_shapes(mid, input, ring, state, gated);
    let (hk, hv, ds, cd) = (mid.hk, mid.hv, mid.ds, mid.conv_dim);

    // Conv, SiLU and the q/k norms; the attention scale folds into q.
    let norms = |out: &mut [f32]| {
        let (q, k) = out[..2 * mid.key_dim].split_at_mut(mid.key_dim);
        for (xs, scale) in [(q, mid.scale), (k, 1.0)] {
            for x in xs.chunks_exact_mut(ds) {
                let by = scale / mid.l2.norm(dot(x, x), mid.l2_eps);
                x.iter_mut().for_each(|x| *x *= by);
            }
        }
    };
    let mut conv_out = vec![0f32; t * cd];
    if t == 1 {
        conv_silu(input.mixed, &mid.conv_w, ring, &mut conv_out);
        norms(&mut conv_out);
    } else if t > 1 {
        // The taps and the ring turned into rows, oldest first.
        let (kk, back) = (mid.kk, mid.kk - 1);
        let turned = |from: &[f32], n: usize| -> Vec<f32> { (0..n).flat_map(|i| from[i..].iter().step_by(n).copied()).collect() };
        let (taps, old) = (turned(&mid.conv_w, kk), turned(ring, back));
        let taps: Vec<&[f32]> = taps.chunks_exact(cd).collect();
        let rows: Vec<&[f32]> = old.chunks_exact(cd).chain(input.mixed.chunks_exact(cd)).collect();
        let runs = rayon::current_num_threads().min(t);
        let out_at = conv_out.as_mut_ptr() as usize;
        super::team::each(runs, |i| {
            for r in i * t / runs..(i + 1) * t / runs {
                // SAFETY: each row of `conv_out` belongs to one run, and
                // `conv_out` outlives the call.
                let out = unsafe { std::slice::from_raw_parts_mut((out_at as *mut f32).add(r * cd), cd) };
                conv_silu_row(&rows[r..r + kk], &taps, out);
                norms(out);
            }
        });
        for (i, row) in rows[t..].iter().enumerate() {
            ring.iter_mut().skip(i).step_by(back).zip(*row).for_each(|(o, &x)| *o = x);
        }
    }

    let (state_at, gated_at) = (state.as_mut_ptr() as usize, gated.as_mut_ptr() as usize);
    let conv_out = &*conv_out;
    super::team::each(hv, |head| {
        // SAFETY: each head owns its own `ds * ds` of `state` (length
        // asserted above), which outlives the call.
        let s_mat = unsafe { std::slice::from_raw_parts_mut((state_at as *mut f32).add(head * ds * ds), ds * ds) };
        let mut tmp = vec![0f32; 3 * ds];
        // Split is an offset.
        let (q, v) = ((head % hk) * ds, 2 * mid.key_dim + head * ds);
        let k = mid.key_dim + q;
        for (r, conv) in conv_out.chunks_exact(cd).enumerate() {
            // SAFETY: and its own `ds` of every row of `gated`.
            let out = unsafe { std::slice::from_raw_parts_mut((gated_at as *mut f32).add(r * mid.d_inner + head * ds), ds) };
            let decay_log = softplus(input.alpha_logits[r * hv + head] + mid.dt_bias[head]) * mid.a[head];
            let h = Head {
                q: &conv[q..q + ds],
                k: &conv[k..k + ds],
                v: &conv[v..v + ds],
                z: &input.z[r * mid.d_inner + head * ds..][..ds],
                gain: &mid.gamma,
                beta: sigmoid(input.beta_logits[r * hv + head]),
                decay: decay_log.exp(),
                norm_eps: mid.norm_eps,
                gate: mid.gate,
            };
            head_step(h, s_mat, out, &mut tmp);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ring rolls oldest-out, newest-in, and the FIR reads taps in age
    /// order — pinned on a hand-computed 2-channel, 3-tap example.
    #[test]
    fn fir_and_ring_are_age_ordered() {
        let p = GdnMiddle {
            hk: 1,
            hv: 1,
            ds: 1,
            kk: 3,
            conv_dim: 3, // 2*key_dim + d_inner = 2 + 1
            key_dim: 1,
            d_inner: 1,
            l2_eps: 1e-6,
            l2: GdnL2::ClampNorm,
            norm_eps: 1e-6,
            scale: 1.0,
            // Per channel: taps [oldest, middle, newest].
            conv_w: vec![
                1.0, 10.0, 100.0, // channel 0 (q)
                0.0, 0.0, 1.0, // channel 1 (k): identity on the newest
                0.0, 0.0, 1.0, // channel 2 (v): identity on the newest
            ],
            dt_bias: vec![0.0],
            a: vec![0.0], // gamma = exp(softplus(0)*0) = 1: no decay
            gamma: vec![1.0],
            gate: GdnGate::Silu,
        };
        let mut ring = vec![
            1.0, 2.0, // channel 0: oldest 1, newer 2
            0.0, 0.0, 0.0, 0.0,
        ];
        let mut state = vec![0.0f32];
        let mut out = vec![0.0f32];
        gdn_step(
            &p,
            GdnInputs {
                mixed: &[3.0, 1.0, 1.0],
                z: &[1.0],
                beta_logits: &[0.0],
                alpha_logits: &[0.0],
            },
            &mut ring,
            &mut state,
            &mut out,
        );
        // Channel 0 FIR: 1*1 + 2*10 + 3*100 = 321 (then SiLU ~= 321).
        // Ring rolled: [2, 3].
        assert_eq!(&ring[0..2], &[2.0, 3.0]);
        // The state update ran: S was 0, so v_hat = 0, dv = sigmoid(0)*(v),
        // v = silu(1); S[0][0] = k*dv with k normalized to 1.
        let v_act = silu(1.0);
        let expect_s = 0.5 * v_act; // beta = sigmoid(0) = 0.5, k = 1
        assert!((state[0] - expect_s).abs() < 1e-6, "state {state:?}");
    }

    /// Whole steps against the textbook recurrence in f64, with the state
    /// and ring carried along: kernels of 2 to 6 taps, head widths that do
    /// and do not fill a vector or a group of four rows, shared key heads.
    #[test]
    fn steps_match_the_textbook_recurrence() {
        let wave = |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| ((f32_from_usize(i) + 1.0) * f).sin()).collect() };
        for (kk, ds) in [(2usize, 3usize), (3, 6), (4, 16), (4, 37), (5, 8), (6, 5), (4, 128)] {
            let (hk, hv) = (2usize, 4usize);
            let (key_dim, d_inner) = (hk * ds, hv * ds);
            let conv_dim = 2 * key_dim + d_inner;
            let mid = GdnMiddle {
                hk,
                hv,
                ds,
                kk,
                conv_dim,
                key_dim,
                d_inner,
                l2_eps: 1e-6,
                l2: GdnL2::AddEps,
                norm_eps: 1e-6,
                scale: 1.0 / f32_from_usize(ds).sqrt(),
                conv_w: wave(conv_dim * kk, 0.77),
                dt_bias: wave(hv, 0.7),
                a: wave(hv, 0.3).iter().map(|v| -v.abs() - 0.1).collect(),
                gamma: wave(ds, 0.11),
                gate: GdnGate::Silu,
            };
            let (mut ring, mut state) = (vec![0f32; mid.ring_len()], wave(mid.state_len(), 0.37));
            let w64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|v| f64::from(*v)).collect() };
            let mut want_s = w64(&state);
            let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
            let mixes: Vec<Vec<f32>> = (0..5u8).map(|t| wave(conv_dim, 0.19 + 0.1 * f32::from(t))).collect();
            for t in 0..mixes.len() {
                let (z, beta, alpha) = (wave(d_inner, 0.23), wave(hv, 0.5), wave(hv, 0.9));
                let mut out = vec![0f32; d_inner];
                let input = GdnInputs { mixed: &mixes[t], z: &z, beta_logits: &beta, alpha_logits: &alpha };
                gdn_step(&mid, input, &mut ring, &mut state, &mut out);

                let conv: Vec<f64> = (0..conv_dim)
                    .map(|ch| {
                        let x: f64 = (0..kk.min(t + 1))
                            .map(|back| f64::from(mixes[t - back][ch]) * f64::from(mid.conv_w[ch * kk + kk - 1 - back]))
                            .sum();
                        x * sig(x)
                    })
                    .collect();
                let unit = |x: &[f64]| -> Vec<f64> {
                    let n = (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                    x.iter().map(|x| x / n).collect()
                };
                for h in 0..hv {
                    let at = (h % hk) * ds;
                    let (q, k) = (unit(&conv[at..at + ds]), unit(&conv[key_dim + at..key_dim + at + ds]));
                    let v = &conv[2 * key_dim + h * ds..][..ds];
                    let beta = sig(f64::from(beta[h]));
                    let decay = (f64::from(alpha[h] + mid.dt_bias[h]).exp().ln_1p() * f64::from(mid.a[h])).exp();
                    let s = &mut want_s[h * ds * ds..(h + 1) * ds * ds];
                    s.iter_mut().for_each(|s| *s *= decay);
                    let mut o = vec![0f64; ds];
                    for j in 0..ds {
                        let dv = beta * (v[j] - (0..ds).map(|i| s[i * ds + j] * k[i]).sum::<f64>());
                        (0..ds).for_each(|i| s[i * ds + j] += k[i] * dv);
                        o[j] = (0..ds).map(|i| s[i * ds + j] * q[i]).sum::<f64>() * f64::from(mid.scale);
                    }
                    let rms = (o.iter().map(|o| o * o).sum::<f64>() / f64::from(u32::try_from(ds).unwrap()) + 1e-6).sqrt();
                    for j in 0..ds {
                        let z = f64::from(z[h * ds + j]);
                        let want = o[j] / rms * f64::from(mid.gamma[j]) * z * sig(z);
                        let got = f64::from(out[h * ds + j]);
                        assert!((got - want).abs() < 2e-4, "taps {kk}, width {ds}, step {t}, head {h}, {j}: {got} vs {want}");
                    }
                }
                let worst = state.iter().zip(&want_s).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max);
                assert!(worst < 1e-4, "taps {kk}, width {ds}, step {t}: state off by {worst}");
            }
        }
    }

    /// A span in one call is bit for bit its tokens one by one: outputs,
    /// ring and state, for spans shorter and longer than the kernel and for
    /// more and fewer rows than threads, each from a carried state.
    #[test]
    fn a_span_is_its_tokens_one_by_one() {
        let wave = |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| ((f32_from_usize(i) + 1.0) * f).sin()).collect() };
        for (kk, threads) in [(2usize, 3usize), (4, 1), (4, 8), (6, 8)] {
            let (hk, hv, ds) = (2usize, 6usize, 21usize);
            let (key_dim, d_inner) = (hk * ds, hv * ds);
            let conv_dim = 2 * key_dim + d_inner;
            let mid = GdnMiddle {
                hk,
                hv,
                ds,
                kk,
                conv_dim,
                key_dim,
                d_inner,
                l2_eps: 1e-6,
                l2: GdnL2::AddEps,
                norm_eps: 1e-6,
                scale: 1.0 / f32_from_usize(ds).sqrt(),
                conv_w: wave(conv_dim * kk, 0.77),
                dt_bias: wave(hv, 0.7),
                a: wave(hv, 0.3).iter().map(|v| -v.abs() - 0.1).collect(),
                gamma: wave(ds, 0.11),
                gate: GdnGate::Silu,
            };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for t in [1usize, 2, 3, 5, 7, 40] {
                let (mixed, z) = (wave(t * conv_dim, 0.19), wave(t * d_inner, 0.23));
                let (beta, alpha) = (wave(t * hv, 0.5), wave(t * hv, 0.9));
                let run = |rows: usize| {
                    let (mut ring, mut state) = (wave(mid.ring_len(), 0.41), wave(mid.state_len(), 0.37));
                    let mut out = vec![0f32; t * d_inner];
                    for r in (0..t).step_by(rows) {
                        let input = GdnInputs {
                            mixed: &mixed[r * conv_dim..][..rows * conv_dim],
                            z: &z[r * d_inner..][..rows * d_inner],
                            beta_logits: &beta[r * hv..][..rows * hv],
                            alpha_logits: &alpha[r * hv..][..rows * hv],
                        };
                        gdn_step(&mid, input, &mut ring, &mut state, &mut out[r * d_inner..][..rows * d_inner]);
                    }
                    [out, ring, state].map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                };
                assert!(pool.install(|| run(t)) == pool.install(|| run(1)), "taps {kk}, {threads} threads, {t} tokens");
            }
        }
    }

    /// The two-pass output correction equals the naive three-pass order on
    /// random data: decay-then-read-then-update vs the fused identity.
    #[test]
    fn output_correction_matches_naive_order() {
        use mummu_num::f32_from_u64;
        let ds = 16;
        let mut lcg = 12345u64;
        let mut rand = move || {
            lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (f32_from_u64(lcg >> 33) / f32_from_u64(1u64 << 31)) - 0.5
        };
        for _ in 0..20 {
            let s0: Vec<f32> = (0..ds * ds).map(|_| rand()).collect();
            let q: Vec<f32> = (0..ds).map(|_| rand()).collect();
            let k: Vec<f32> = (0..ds).map(|_| rand()).collect();
            let v: Vec<f32> = (0..ds).map(|_| rand()).collect();
            let (gamma, beta) = (0.9f32, 0.7f32);

            // Naive: S' = gamma S; vhat = S'^T k; dv = beta (v - vhat);
            // S1 = S' + k dv^T; o = S1^T q. Products and sums stay separate
            // statements so this reference rounds the way the kernel does.
            let sp: Vec<f32> = s0.iter().map(|x| gamma * x).collect();
            let mut vhat = vec![0f32; ds];
            for ri in 0..ds {
                for cj in 0..ds {
                    let term = sp[ri * ds + cj] * k[ri];
                    vhat[cj] += term;
                }
            }
            let dv: Vec<f32> = (0..ds).map(|cj| beta * (v[cj] - vhat[cj])).collect();
            let mut s1 = sp;
            for ri in 0..ds {
                for cj in 0..ds {
                    let update = k[ri] * dv[cj];
                    s1[ri * ds + cj] += update;
                }
            }
            let mut o_naive = vec![0f32; ds];
            for ri in 0..ds {
                for cj in 0..ds {
                    let term = s1[ri * ds + cj] * q[ri];
                    o_naive[cj] += term;
                }
            }

            // Fused: stq = S0^T q; stk = S0^T k; dv = beta (v - gamma stk);
            // o = gamma stq + (q.k) dv.
            let mut stq = vec![0f32; ds];
            let mut stk = vec![0f32; ds];
            for ri in 0..ds {
                for cj in 0..ds {
                    let q_term = s0[ri * ds + cj] * q[ri];
                    stq[cj] += q_term;
                    let k_term = s0[ri * ds + cj] * k[ri];
                    stk[cj] += k_term;
                }
            }
            let qk: f32 = q.iter().zip(&k).map(|(qa, kb)| qa * kb).sum();
            for cj in 0..ds {
                let decayed_k = gamma * stk[cj];
                let dvj = beta * (v[cj] - decayed_k);
                let decayed_q = gamma * stq[cj];
                let correction = qk * dvj;
                let of = decayed_q + correction;
                assert!(
                    (of - o_naive[cj]).abs() < 1e-4,
                    "fused {of} vs naive {} at {cj}",
                    o_naive[cj]
                );
                assert!((dvj - dv[cj]).abs() < 1e-5);
            }
        }
    }

    /// The gated `RMSNorm` epilogue applies the configured gate and nothing
    /// else: with a zero state, no decay, β = ½ and q = k (so q·k = 1), the
    /// head output is `o = ½·silu(v_mix)` exactly, and the step must write
    /// `RMS(o)·gamma·sigmoid(z)` for [`GdnGate::Sigmoid`] and
    /// `RMS(o)·gamma·silu(z)` for [`GdnGate::Silu`] — the expectations are
    /// computed here from the textbook formulas, not the module's helpers.
    /// The recurrent state must not depend on the gate (it only shapes the
    /// output), and the two gates must actually disagree on these inputs,
    /// so a gate field that is ignored cannot pass.
    #[test]
    fn epilogue_applies_the_configured_gate() {
        let middle = |gate: GdnGate| GdnMiddle {
            hk: 1,
            hv: 1,
            ds: 2,
            kk: 2,
            conv_dim: 6, // 2*key_dim + d_inner = 2*2 + 2
            key_dim: 2,
            d_inner: 2,
            l2_eps: 1e-6,
            l2: GdnL2::ClampNorm,
            norm_eps: 1e-6,
            scale: 1.0,
            // Every channel passes its newest mix value straight through.
            conv_w: [0.0, 1.0].repeat(6),
            dt_bias: vec![0.0],
            a: vec![0.0], // decay exp(softplus(0)*0) = 1
            gamma: vec![0.7, -1.3],
            gate,
        };
        // [q (2) | k (2) | v (2)]: q == k, so the normalized q.k is 1.
        let v_mix = [1.2f32, -0.7];
        let mixed = [0.8, -0.3, 0.8, -0.3, v_mix[0], v_mix[1]];
        let z = [-3.0f32, 2.5];
        let run = |gate: GdnGate| {
            let p = middle(gate);
            let mut ring = vec![0.0f32; p.ring_len()];
            let mut state = vec![0.0f32; p.state_len()];
            let mut out = vec![0.0f32; p.d_inner];
            gdn_step(
                &p,
                GdnInputs {
                    mixed: &mixed,
                    z: &z,
                    beta_logits: &[0.0],
                    alpha_logits: &[0.0],
                },
                &mut ring,
                &mut state,
                &mut out,
            );
            (out, state)
        };

        let ref_sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let ref_silu = |x: f32| x * ref_sigmoid(x);
        // S = 0 and gamma = 1: o = (q.k) * beta * v = 0.5 * silu(v_mix).
        let o: Vec<f32> = v_mix.iter().map(|&m| 0.5 * ref_silu(m)).collect();
        let inv = 1.0 / (o.iter().map(|x| x * x).sum::<f32>() / 2.0 + 1e-6).sqrt();
        let gamma = [0.7f32, -1.3];

        let (out_sig, state_sig) = run(GdnGate::Sigmoid);
        let (out_silu, state_silu) = run(GdnGate::Silu);
        for j in 0..2 {
            let want_sig = o[j] * inv * gamma[j] * ref_sigmoid(z[j]);
            let want_silu = o[j] * inv * gamma[j] * ref_silu(z[j]);
            assert!(
                (out_sig[j] - want_sig).abs() < 1e-5,
                "sigmoid epilogue at {j}: got {} want {want_sig}",
                out_sig[j]
            );
            assert!(
                (out_silu[j] - want_silu).abs() < 1e-5,
                "silu epilogue at {j}: got {} want {want_silu}",
                out_silu[j]
            );
            assert!(
                (out_sig[j] - out_silu[j]).abs() > 1e-2,
                "the gates must disagree at {j}: {} vs {}",
                out_sig[j],
                out_silu[j]
            );
        }
        assert_eq!(state_sig, state_silu, "the gate must not touch the state");
    }

    /// The q/k L2 norms use the configured epsilon form. With the state
    /// empty, no decay and `beta = 1/2`, the step writes
    /// `S[i][j] = k̂_i · ½·silu(v_j)`, so the state exposes the normalized
    /// key directly. Keys of norm ~1e-3 — the regime real Flash-Next keys
    /// reach — make `x/sqrt(‖x‖²+ε)` and `x/max(‖x‖,ε)` disagree by ~25%;
    /// both are checked against textbook formulas written out here, and
    /// against each other so an ignored field cannot pass.
    #[test]
    fn the_state_carries_keys_normalized_in_the_configured_l2_form() {
        let middle = |l2: GdnL2| GdnMiddle {
            hk: 1,
            hv: 1,
            ds: 2,
            kk: 2,
            conv_dim: 6,
            key_dim: 2,
            d_inner: 2,
            l2_eps: 1e-6,
            l2,
            norm_eps: 1e-6,
            scale: 1.0,
            conv_w: [0.0, 1.0].repeat(6), // newest mix value passes through
            dt_bias: vec![0.0],
            a: vec![0.0],
            gamma: vec![1.0, 1.0],
            gate: GdnGate::Sigmoid,
        };
        let key = [2e-3f32, -1e-3];
        let v_mix = [1.2f32, -0.7];
        let mixed = [key[0], key[1], key[0], key[1], v_mix[0], v_mix[1]];
        let run = |l2: GdnL2| {
            let p = middle(l2);
            let mut ring = vec![0.0f32; p.ring_len()];
            let mut state = vec![0.0f32; p.state_len()];
            let mut out = vec![0.0f32; p.d_inner];
            gdn_step(
                &p,
                GdnInputs {
                    mixed: &mixed,
                    z: &[0.0, 0.0],
                    beta_logits: &[0.0],
                    alpha_logits: &[0.0],
                },
                &mut ring,
                &mut state,
                &mut out,
            );
            state
        };
        let silu64 = |x: f32| {
            let x = f64::from(x);
            x / (1.0 + (-x).exp())
        };
        let k: Vec<f64> = key.iter().map(|&x| silu64(x)).collect();
        let sum_sq: f64 = k.iter().map(|x| x * x).sum();
        let want = |inv: f64| -> Vec<f64> {
            (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| k[i] * inv * 0.5 * silu64(v_mix[j]))
                .collect()
        };
        let add = want(1.0 / (sum_sq + 1e-6).sqrt());
        let clamp = want(1.0 / sum_sq.sqrt().max(1e-6));
        let (got_add, got_clamp) = (run(GdnL2::AddEps), run(GdnL2::ClampNorm));
        for n in 0..4 {
            assert!(
                (f64::from(got_add[n]) - add[n]).abs() < 1e-4,
                "AddEps state[{n}]: got {} want {}",
                got_add[n],
                add[n]
            );
            assert!(
                (f64::from(got_clamp[n]) - clamp[n]).abs() < 1e-4,
                "ClampNorm state[{n}]: got {} want {}",
                got_clamp[n],
                clamp[n]
            );
            assert!(
                (got_add[n] - got_clamp[n]).abs() > 0.1 * got_clamp[n].abs(),
                "the two L2 forms must disagree on a 1e-3-norm key at {n}: {} vs {}",
                got_add[n],
                got_clamp[n]
            );
        }
    }

    /// Stable transcendentals at the extremes.
    #[test]
    fn gates_are_stable_at_extremes() {
        assert!(softplus(100.0).is_finite());
        assert!((softplus(100.0) - 100.0).abs() < 1e-3);
        assert!(softplus(-100.0) >= 0.0);
        assert!(sigmoid(100.0) <= 1.0 && sigmoid(-100.0) >= 0.0);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!(silu(-100.0).abs() < 1e-6);
        assert!((GdnGate::Sigmoid.apply(-100.0)).abs() < 1e-6);
        assert!((GdnGate::Sigmoid.apply(100.0) - 1.0).abs() < 1e-6);
        assert!((GdnGate::Silu.apply(100.0) - 100.0).abs() < 1e-3);
    }
}
