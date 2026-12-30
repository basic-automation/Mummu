//! Int8 1-D convolution on the host, for stride-1 dilated convs such as the
//! Kokoro/iSTFTNet vocoder's residual stacks.
//!
//! - Weights: symmetric int8, one scale per output channel, stored
//!   `[tap][out][in_padded]` so every dot product reads contiguous bytes.
//! - Activations: quantised per time step (one scale per row of `in`
//!   channels), time-major, with zero rows for the padding.
//! - Each output is `bias + w_scale[o] * Σ_tap x_scale[row] * dot_i32(w, x)`:
//!   the integer dot covers the input channels, and the per-row scales are
//!   applied in f32 for each tap.
//!
//! The dot products are exact integers, so every CPU gives the same result up
//! to the f32 tap accumulation. A parity check on x86 therefore stands for
//! aarch64. On aarch64 the 4×4 tile uses `smmla` with `FEAT_I8MM` (32 MACs per
//! instruction), else `sdot` with `FEAT_DotProd` (16); everywhere else a portable loop runs.

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]

use rayon::prelude::*;

/// Inputs are padded to a multiple of this many channels (one AVX2-width
/// vector; two `sdot` vectors, four `smmla` steps).
pub const LANE: usize = 32;
/// Output tile: `TILE` time steps × `TILE` output channels.
const TILE: usize = 4;
/// Output channels are padded to a multiple of this (the `smmla` tile width).
const OPAD: usize = 8;
/// Time steps per parallel work item.
pub const CHUNK: usize = 64;

/// A stride-1 `conv1d` with int8 weights. See the module docs.
pub struct QConv1d {
    co: usize,
    ci: usize,
    cip: usize,
    k: usize,
    dil: usize,
    pad: usize,
    /// `[k][co_padded][cip]`
    w: Vec<i8>,
    /// `smmla` layout: `[k][co_padded / 2][cip / 8][2 rows × 8 bytes]`.
    #[cfg(target_arch = "aarch64")]
    wp: Vec<i8>,
    w_scale: Vec<f32>,
    bias: Vec<f32>,
    /// Per-input-channel multiplier applied before quantising (SmoothQuant);
    /// empty = none.
    in_mul: Vec<f32>,
    /// `[co_padded][ci]`: dequantised weights summed over taps (in the
    /// quantised input's space), for the constant a dropped input group
    /// contributes ([`Plan::in_fill`]). Made for the first such plan: at
    /// three taps it is larger than the weights.
    wsum: std::sync::OnceLock<Vec<f32>>,
    /// `[cip]`: L2 norm of each input channel's dequantised weights (in the
    /// quantised input's space; 0 for padding).
    col_norm: Vec<f32>,
}

/// Per-call sparsity for [`QConv1d::conv_plan`], indexed by output chunk
/// ([`CHUNK`] steps, the kernel's unit of parallel work). This is the one
/// place every conv-side expert / gating decision lands: frame gating skips
/// whole chunks, channel experts skip output groups, magnitude thresholding
/// and routed input experts skip input lane groups.
#[derive(Default, Clone, Copy)]
pub struct Plan<'a> {
    /// Per chunk: compute it? A skipped chunk is left untouched (so with
    /// `accumulate` it keeps the residual unchanged: identity).
    pub run: Option<&'a [bool]>,
    /// Per chunk: bit `g` set = input channels `g·LANE..(g+1)·LANE` take part.
    pub in_groups: Option<&'a [u64]>,
    /// Value (input space, before smoothing) a dropped input channel is taken
    /// to hold over the chunk; None = 0 (pure magnitude pruning).
    pub in_fill: Option<&'a [f32]>,
    /// Per chunk: bit `g` set = output channels `g·out_group..` are computed.
    pub out_groups: Option<&'a [u64]>,
    /// Channels per output group (multiple of 8).
    pub out_group: usize,
    /// Value written to an output channel that is not computed (without
    /// `accumulate`); None = 0.
    pub out_fill: Option<&'a [f32]>,
}

fn quant_row(src: impl Iterator<Item = f32> + Clone, dst: &mut [i8]) -> f32 {
    let m = src.clone().fold(0.0f32, |m, v| m.max(v.abs()));
    if m == 0.0 || !m.is_finite() {
        dst.fill(0);
        return 0.0;
    }
    let inv = 127.0 / m;
    for (d, v) in dst.iter_mut().zip(src) {
        *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    m / 127.0
}

const fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

impl QConv1d {
    /// `w`: `[co, ci, k]` row-major (PyTorch layout); `bias`: `[co]`.
    /// The padding is `pad` on each side, so output length = input length
    /// when `pad == dil * (k - 1) / 2`.
    pub fn new(
        w: &[f32],
        bias: Option<&[f32]>,
        co: usize,
        ci: usize,
        k: usize,
        dil: usize,
        pad: usize,
    ) -> Self {
        assert_eq!(w.len(), co * ci * k, "weight shape");
        let cip = round_up(ci, LANE);
        let cop = round_up(co, OPAD);
        let mut wq = vec![0i8; k * cop * cip];
        let mut w_scale = vec![0.0f32; cop];
        for o in 0..co {
            let row = &w[o * ci * k..(o + 1) * ci * k];
            let m = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let s = if m > 0.0 { m / 127.0 } else { 0.0 };
            w_scale[o] = s;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for c in 0..ci {
                for j in 0..k {
                    wq[(j * cop + o) * cip + c] =
                        (row[c * k + j] * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let mut bias = bias.map_or_else(|| vec![0.0; co], <[f32]>::to_vec);
        bias.resize(cop, 0.0);
        let mut col_norm = vec![0.0f32; cip];
        for o in 0..co {
            for c in 0..ci {
                for j in 0..k {
                    let v = w_scale[o] * f32::from(wq[(j * cop + o) * cip + c]);
                    col_norm[c] += v * v;
                }
            }
        }
        col_norm.iter_mut().for_each(|v| *v = v.sqrt());
        #[cfg(target_arch = "aarch64")]
        let wp = {
            let blocks = cip / 8;
            let mut wp = vec![0i8; wq.len()];
            for j in 0..k {
                for o in 0..cop {
                    for b in 0..blocks {
                        let src = (j * cop + o) * cip + b * 8;
                        let dst = ((j * (cop / 2) + o / 2) * blocks + b) * 16 + (o % 2) * 8;
                        wp[dst..dst + 8].copy_from_slice(&wq[src..src + 8]);
                    }
                }
            }
            wp
        };
        Self {
            co,
            ci,
            cip,
            k,
            dil,
            pad,
            #[cfg(target_arch = "aarch64")]
            wp,
            w: wq,
            w_scale,
            bias,
            in_mul: Vec::new(),
            wsum: std::sync::OnceLock::new(),
            col_norm,
        }
    }

    /// [`Self::new`] with SmoothQuant-style migration (Xiao et al. 2023): each
    /// input channel `c` is divided by `s_c = amax_c^α / wmax_c^(1-α)` and its
    /// weights multiplied by it, so outlier activation channels stop setting
    /// every time step's int8 scale. `act_max[c]` is the calibrated `max |x_c|`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_smoothed(
        w: &[f32],
        bias: Option<&[f32]>,
        co: usize,
        ci: usize,
        k: usize,
        dil: usize,
        pad: usize,
        act_max: &[f32],
        alpha: f32,
    ) -> Self {
        assert_eq!(act_max.len(), ci, "act_max per input channel");
        let mut wmax = vec![0.0f32; ci];
        for o in 0..co {
            for c in 0..ci {
                for j in 0..k {
                    wmax[c] = wmax[c].max(w[(o * ci + c) * k + j].abs());
                }
            }
        }
        let s: Vec<f32> = (0..ci)
            .map(|c| {
                let (a, b) = (act_max[c].max(1e-5), wmax[c].max(1e-5));
                let v = a.powf(alpha) / b.powf(1.0 - alpha);
                if v.is_finite() && v > 0.0 { v } else { 1.0 }
            })
            .collect();
        let mut ws = w.to_vec();
        for o in 0..co {
            for c in 0..ci {
                for j in 0..k {
                    ws[(o * ci + c) * k + j] *= s[c];
                }
            }
        }
        let mut q = Self::new(&ws, bias, co, ci, k, dil, pad);
        q.in_mul = s.iter().map(|v| 1.0 / v).collect();
        q
    }

    /// The packed form on disk (roadmap: weights already packed): every
    /// field the kernel reads, in its laid-out order, so a later load maps
    /// it back instead of re-quantising the float weights. `wsum` is left
    /// out (made on first use, larger than the weights); the aarch64
    /// `smmla` copy is rebuilt from `w` on decode. A checksum ends it: a
    /// torn or foreign file is refused, never run.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.w.len() + 4 * (2 * self.co_padded() + self.in_mul.len() + self.cip));
        b.extend_from_slice(b"MMQ1");
        for v in [self.co, self.ci, self.k, self.dil, self.pad, self.in_mul.len()] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for v in self.w_scale.iter().chain(&self.bias).chain(&self.in_mul).chain(&self.col_norm) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend(self.w.iter().map(|v| *v as u8));
        let sum = crate::known::stable_hash(&[&b]);
        b.extend_from_slice(&sum.to_le_bytes());
        b
    }

    /// [`Self::encode`]'s other half: `None` for anything that is not
    /// exactly a packed form this version wrote (magic, lengths, finite
    /// scales, checksum).
    #[must_use]
    pub fn decode(b: &[u8]) -> Option<Self> {
        let (body, sum) = b.split_at_checked(b.len().checked_sub(8)?)?;
        if crate::known::stable_hash(&[body]) != u64::from_le_bytes(sum.try_into().ok()?) || !body.starts_with(b"MMQ1") {
            return None;
        }
        let mut at = 4usize;
        let mut word = || {
            let v = u32::from_le_bytes(body.get(at..at + 4)?.try_into().ok()?) as usize;
            at += 4;
            Some(v)
        };
        let (co, ci, k, dil, pad, in_mul_len) = (word()?, word()?, word()?, word()?, word()?, word()?);
        if co == 0 || ci == 0 || k == 0 || dil == 0 || in_mul_len != 0 && in_mul_len != ci {
            return None;
        }
        let (cip, cop) = (round_up(ci, LANE), round_up(co, OPAD));
        let floats = 2 * cop + in_mul_len + cip;
        if body.len() != at + 4 * floats + k * cop * cip {
            return None;
        }
        let mut take = |n: usize| {
            let v: Vec<f32> = body[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            at += 4 * n;
            v
        };
        let (w_scale, bias, in_mul, col_norm) = (take(cop), take(cop), take(in_mul_len), take(cip));
        if w_scale.iter().chain(&bias).chain(&in_mul).chain(&col_norm).any(|v| !v.is_finite()) {
            return None;
        }
        let w: Vec<i8> = body[at..].iter().map(|v| *v as i8).collect();
        #[cfg(target_arch = "aarch64")]
        let wp = {
            let blocks = cip / 8;
            let mut wp = vec![0i8; w.len()];
            for j in 0..k {
                for o in 0..cop {
                    for bl in 0..blocks {
                        let src = (j * cop + o) * cip + bl * 8;
                        let dst = ((j * (cop / 2) + o / 2) * blocks + bl) * 16 + (o % 2) * 8;
                        wp[dst..dst + 8].copy_from_slice(&w[src..src + 8]);
                    }
                }
            }
            wp
        };
        Some(Self { co, ci, cip, k, dil, pad, w, #[cfg(target_arch = "aarch64")] wp, w_scale, bias, in_mul, wsum: std::sync::OnceLock::new(), col_norm })
    }

    /// `(co, ci, k, dilation, pad)`: what a packed form must match to be
    /// this conv's.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize, usize, usize, usize) {
        (self.co, self.ci, self.k, self.dil, self.pad)
    }

    /// See the field.
    fn wsum(&self) -> &[f32] {
        crate::init::once(&self.wsum, || {
            let (ci, cip, cop) = (self.ci, self.cip, self.co_padded());
            let mut sums = vec![0.0f32; cop * ci];
            for o in 0..self.co {
                for c in 0..ci {
                    let s: i32 = (0..self.k).map(|j| i32::from(self.w[(j * cop + o) * cip + c])).sum();
                    sums[o * ci + c] = self.w_scale[o] * s as f32;
                }
            }
            sums
        })
    }

    /// Output length for an input of `t` steps.
    pub const fn out_len(&self, t: usize) -> usize {
        (t + 2 * self.pad) - self.dil * (self.k - 1)
    }

    /// `x`: `[ci, t]` row-major → `[co, out_len(t)]`.
    pub fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.ci * t, "input shape");
        let ci = self.ci;
        let (xq, xs) = self.quantise_tm(t, |step, row| {
            for (c, v) in row.iter_mut().enumerate().take(ci) {
                *v = x[c * t + step];
            }
        });
        let n = self.out_len(t);
        let cop = self.co_padded();
        let yt = self.conv_tm(&xq, &xs, t);
        let mut y = vec![0.0f32; self.co * n];
        y.par_chunks_mut(n).enumerate().for_each(|(o, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v = yt[i * cop + o];
            }
        });
        y
    }

    /// Input channels.
    #[must_use]
    pub const fn ci(&self) -> usize {
        self.ci
    }

    /// Output channels.
    #[must_use]
    pub const fn co(&self) -> usize {
        self.co
    }

    /// Output row stride of [`Self::conv_tm`]: `co` rounded up to 8.
    #[must_use]
    pub const fn co_padded(&self) -> usize {
        round_up(self.co, OPAD)
    }

    /// Quantise a time-major input for [`Self::conv_tm`]. `fill(step, row)`
    /// writes the `ci` f32 inputs of time step `step` into `row`; steps run in
    /// parallel. Returns the padded int8 rows and their scales.
    pub fn quantise_tm<F>(&self, t: usize, fill: F) -> (Vec<i8>, Vec<f32>)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        self.quantise_tm_active(t, None, fill)
    }

    /// [`Self::quantise_tm`] that only fills input steps whose [`CHUNK`]-step
    /// chunk is marked in `active` (others stay zero: nothing reads them).
    pub fn quantise_tm_active<F>(&self, t: usize, active: Option<&[bool]>, fill: F) -> (Vec<i8>, Vec<f32>)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        let (ci, cip, pad) = (self.ci, self.cip, self.pad);
        let rows = t + 2 * pad;
        // Row r holds input step r - pad (zeros outside).
        let mut xq = vec![0i8; rows * cip];
        let mut xs = vec![0.0f32; rows];
        xq.par_chunks_mut(cip * CHUNK)
            .zip(xs.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(b, (q, s))| {
                let mut buf = vec![0.0f32; ci];
                for (i, (qr, sr)) in q.chunks_mut(cip).zip(s.iter_mut()).enumerate() {
                    let r = b * CHUNK + i;
                    if r < pad || r >= pad + t {
                        continue;
                    }
                    if active.is_some_and(|a| !a[(r - pad) / CHUNK]) {
                        continue;
                    }
                    fill(r - pad, &mut buf);
                    if !self.in_mul.is_empty() {
                        for (v, m) in buf.iter_mut().zip(&self.in_mul) {
                            *v *= m;
                        }
                    }
                    *sr = quant_row(buf.iter().copied(), &mut qr[..ci]);
                }
            });
        (xq, xs)
    }

    /// The convolution over [`Self::quantise_tm`]'s output: time-major
    /// `[out_len(t)][co_padded]`, bias and weight scales applied (padding
    /// columns are zero).
    #[must_use]
    pub fn conv_tm(&self, xq: &[i8], xs: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out_len(t) * self.co_padded()];
        self.conv_into(xq, xs, t, &mut y, false);
        y
    }

    /// [`Self::conv_tm`] into `out` (`[out_len(t)][co_padded]`), adding to it
    /// when `accumulate` (a fused residual). Returns the per-channel moments
    /// of what `out` then holds, gathered in the same pass (chunk-local
    /// two-pass, chunks merged in f64), so a following norm needs no extra
    /// read.
    pub fn conv_into(
        &self,
        xq: &[i8],
        xs: &[f32],
        t: usize,
        out: &mut [f32],
        accumulate: bool,
    ) -> Moments {
        self.conv_plan(xq, xs, t, out, accumulate, &Plan::default())
    }

    /// Output chunks of an input of `t` steps.
    #[must_use]
    pub const fn chunks(&self, t: usize) -> usize {
        self.out_len(t).div_ceil(CHUNK)
    }

    /// Input lane groups ([`LANE`] channels each).
    #[must_use]
    pub const fn in_groups(&self) -> usize {
        self.cip / LANE
    }

    /// Input steps a chunk's outputs read beyond its own steps, each side.
    #[must_use]
    pub const fn halo(&self) -> usize {
        self.pad
    }

    /// Per output chunk and input lane group, the mean over the chunk's own
    /// input steps of `|x_c| · ‖W[:, c, :]‖` (Wanda-style: what the channel
    /// can contribute; smoothing cancels out), `[chunk][group]`: the
    /// magnitude signal for input-group skipping.
    #[must_use]
    pub fn group_magnitude(&self, xq: &[i8], xs: &[f32], t: usize) -> Vec<f32> {
        let (cip, pad, g) = (self.cip, self.pad, self.in_groups());
        let n = self.chunks(t);
        let wn = &self.col_norm;
        (0..n)
            .into_par_iter()
            .flat_map_iter(|b| {
                let (s0, s1) = (b * CHUNK, ((b + 1) * CHUNK).min(t));
                let mut acc = vec![0.0f32; g];
                for st in s0..s1 {
                    let r = st + pad;
                    let row = &xq[r * cip..(r + 1) * cip];
                    for (gi, a) in acc.iter_mut().enumerate() {
                        let mut sum = 0.0f32;
                        for c in gi * LANE..(gi + 1) * LANE {
                            sum += f32::from(row[c]).abs() * wn[c];
                        }
                        *a += sum * xs[r];
                    }
                }
                let d = ((s1.max(s0 + 1) - s0) * LANE) as f32;
                acc.into_iter().map(move |a| a / d)
            })
            .collect()
    }

    /// [`Self::conv_into`] under a sparsity [`Plan`]. The returned moments
    /// cover the chunks that hold real values (computed chunks, and with
    /// `accumulate` the skipped ones too).
    pub fn conv_plan(
        &self,
        xq: &[i8],
        xs: &[f32],
        t: usize,
        out: &mut [f32],
        accumulate: bool,
        plan: &Plan<'_>,
    ) -> Moments {
        let cip = self.cip;
        assert_eq!(xq.len(), (t + 2 * self.pad) * cip, "quantised shape");
        let n = self.out_len(t);
        let cop = self.co_padded();
        assert_eq!(out.len(), n * cop, "output shape");
        assert!(plan.out_groups.is_none() || plan.out_group % OPAD == 0, "out_group");
        let kernel = pick_kernel();
        let all_in = if self.in_groups() >= 64 { u64::MAX } else { (1u64 << self.in_groups()) - 1 };
        let parts: Vec<Moments> = out
            .par_chunks_mut(cop * CHUNK)
            .enumerate()
            .filter_map(|(b, dst)| {
                let t0 = b * CHUNK;
                let steps = dst.len() / cop;
                if plan.run.is_some_and(|r| !r[b]) {
                    return accumulate.then(|| Moments::of(dst, cop, self.co, steps));
                }
                let omask = plan.out_groups.map(|m| m[b]);
                let o_on = |o: usize| omask.is_none_or(|m| m >> (o / plan.out_group) & 1 == 1);
                let imask = plan.in_groups.map_or(all_in, |m| m[b] & all_in);
                // Runs of active input lanes, as byte ranges.
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for gi in 0..self.in_groups() {
                    if imask >> gi & 1 == 1 {
                        match runs.last_mut() {
                            Some(r) if r.1 == gi * LANE => r.1 += LANE,
                            _ => runs.push((gi * LANE, (gi + 1) * LANE)),
                        }
                    }
                }
                let dense = runs.len() == 1 && runs[0] == (0, cip);
                let mut acc = vec![0.0f32; dst.len()];
                match kernel {
                    #[cfg(target_arch = "aarch64")]
                    Kernel::Mmla if dense => {
                        let mut ts = 0;
                        while ts < steps {
                            let tn = 8.min(steps - ts);
                            for o in (0..cop).step_by(8) {
                                if !o_on(o) {
                                    continue;
                                }
                                // SAFETY: dispatched only with FEAT_I8MM; the
                                // indices stay inside `xq`, `xs`, `wp`, `acc`.
                                unsafe {
                                    neon::block_mmla(self, xq, xs, t0 + ts, tn, o, &mut acc[ts * cop..]);
                                }
                            }
                            ts += tn;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    Kernel::Mmla => {
                        // SAFETY: FEAT_I8MM implies FEAT_DotProd.
                        let dot: Dot4 = |w, x| unsafe { neon::dot4(w, x) };
                        self.chunk_dot4(dot, xq, xs, t0, steps, &mut acc, &runs, &o_on);
                    }
                    Kernel::Dot4(dot) => self.chunk_dot4(dot, xq, xs, t0, steps, &mut acc, &runs, &o_on),
                }
                // Dropped input lanes: the constant they are taken to hold.
                let mut corr = vec![0.0f32; cop];
                if let (Some(fill), false) = (plan.in_fill, dense) {
                    let wsum = self.wsum();
                    for c in 0..self.ci {
                        if imask >> (c / LANE) & 1 == 1 {
                            continue;
                        }
                        let v = fill[c] * self.in_mul.get(c).copied().unwrap_or(1.0);
                        if v != 0.0 {
                            for (o, cr) in corr.iter_mut().enumerate().take(self.co) {
                                *cr += v * wsum[o * self.ci + c];
                            }
                        }
                    }
                }
                if omask.is_none() {
                    for (row, a) in dst.chunks_mut(cop).zip(acc.chunks(cop)) {
                        let it = row.iter_mut().zip(a).zip(&self.w_scale).zip(&self.bias).zip(&corr);
                        if accumulate {
                            it.for_each(|((((v, a), s), b), c)| *v += b + s * a + c);
                        } else {
                            it.for_each(|((((v, a), s), b), c)| *v = b + s * a + c);
                        }
                    }
                    return Some(Moments::of(dst, cop, self.co, steps));
                }
                for (row, a) in dst.chunks_mut(cop).zip(acc.chunks(cop)) {
                    for o in 0..cop {
                        let y = self.bias[o] + self.w_scale[o] * a[o] + corr[o];
                        if !o_on(o) {
                            if !accumulate {
                                row[o] = plan.out_fill.map_or(0.0, |f| f.get(o).copied().unwrap_or(0.0));
                            }
                        } else if accumulate {
                            row[o] += y;
                        } else {
                            row[o] = y;
                        }
                    }
                }
                Some(Moments::of(dst, cop, self.co, steps))
            })
            .collect();
        Moments::merge(parts, self.co)
    }

    fn chunk_dot4(
        &self,
        dot: Dot4,
        xq: &[i8],
        xs: &[f32],
        t0: usize,
        steps: usize,
        out: &mut [f32],
        runs: &[(usize, usize)],
        o_on: &dyn Fn(usize) -> bool,
    ) {
        let (cip, cop) = (self.cip, self.co_padded());
        let mut ts = 0;
        while ts < steps {
            let tn = TILE.min(steps - ts);
            for j in 0..self.k {
                let base = t0 + ts + j * self.dil;
                let mut xr: [&[i8]; TILE] = [&[]; TILE];
                let mut sc = [0.0f32; TILE];
                for u in 0..TILE {
                    // Rows past the end repeat the last valid one; their
                    // results are discarded.
                    let r = base + u.min(tn - 1);
                    xr[u] = &xq[r * cip..(r + 1) * cip];
                    sc[u] = xs[r];
                }
                let wk = &self.w[j * cop * cip..(j + 1) * cop * cip];
                for o in (0..cop).step_by(TILE) {
                    if !o_on(o) {
                        continue;
                    }
                    let mut d = [[0i32; TILE]; TILE];
                    for &(a, b) in runs {
                        let wr: [&[i8]; TILE] =
                            std::array::from_fn(|v| &wk[(o + v) * cip + a..(o + v) * cip + b]);
                        let xr: [&[i8]; TILE] = std::array::from_fn(|u| &xr[u][a..b]);
                        let p = dot(&wr, &xr);
                        for u in 0..TILE {
                            for v in 0..TILE {
                                d[u][v] += p[u][v];
                            }
                        }
                    }
                    for u in 0..tn {
                        let row = &mut out[(ts + u) * cop + o..(ts + u) * cop + o + TILE];
                        for v in 0..TILE {
                            row[v] += sc[u] * d[u][v] as f32;
                        }
                    }
                }
            }
            ts += tn;
        }
    }
}

/// Per-channel count, mean and sum of squared deviations (`m2`).
#[derive(Clone, Debug, Default)]
pub struct Moments {
    /// Rows seen.
    pub n: f64,
    /// Per-channel mean.
    pub mean: Vec<f64>,
    /// Per-channel `Σ (x - mean)²`.
    pub m2: Vec<f64>,
}

impl Moments {
    /// Moments of the first `c` columns of `rows` time-major rows (stride
    /// `stride`): two-pass in f32 (the rows are in cache), stored as f64.
    #[must_use]
    pub fn of(x: &[f32], stride: usize, c: usize, rows: usize) -> Self {
        let mut sum = vec![0.0f32; c];
        for r in 0..rows {
            sum.iter_mut()
                .zip(&x[r * stride..r * stride + c])
                .for_each(|(s, v)| *s += v);
        }
        let mean: Vec<f32> = sum.iter().map(|s| s / rows as f32).collect();
        let mut m2 = vec![0.0f32; c];
        for r in 0..rows {
            m2.iter_mut()
                .zip(&x[r * stride..r * stride + c])
                .zip(&mean)
                .for_each(|((m, v), mu)| *m += (v - mu) * (v - mu));
        }
        Self {
            n: rows as f64,
            mean: mean.into_iter().map(f64::from).collect(),
            m2: m2.into_iter().map(f64::from).collect(),
        }
    }

    /// Moments of a whole time-major buffer, in parallel 256-row chunks.
    #[must_use]
    pub fn of_tm(x: &[f32], stride: usize, c: usize, t: usize) -> Self {
        const R: usize = 256;
        let parts = (0..t.div_ceil(R))
            .into_par_iter()
            .map(|b| {
                let r0 = b * R;
                let rows = R.min(t - r0);
                Self::of(&x[r0 * stride..], stride, c, rows)
            })
            .collect();
        Self::merge(parts, c)
    }

    /// Chan et al.'s pairwise merge, in order.
    #[must_use]
    pub fn merge(parts: Vec<Self>, c: usize) -> Self {
        let mut m = Self {
            n: 0.0,
            mean: vec![0.0; c],
            m2: vec![0.0; c],
        };
        for p in parts {
            let tot = m.n + p.n;
            if p.n == 0.0 {
                continue;
            }
            for ch in 0..c {
                let d = p.mean[ch] - m.mean[ch];
                m.mean[ch] += d * p.n / tot;
                m.m2[ch] += p.m2[ch] + d * d * m.n * p.n / tot;
            }
            m.n = tot;
        }
        m
    }

    /// Biased variance per channel.
    #[must_use]
    pub fn var(&self) -> Vec<f64> {
        self.m2.iter().map(|m| m / self.n).collect()
    }
}

/// `d[u][v] = dot(x[u], w[v])` over equal-length rows (multiples of 16).
type Dot4 = fn(&[&[i8]; TILE], &[&[i8]; TILE]) -> [[i32; TILE]; TILE];

#[derive(Clone, Copy)]
enum Kernel {
    /// 8×8 `smmla` block over all taps (aarch64 `FEAT_I8MM`).
    #[cfg(target_arch = "aarch64")]
    Mmla,
    /// 4×4 dot tiles, one call per tap.
    Dot4(Dot4),
}

fn pick_kernel() -> Kernel {
    #[cfg(target_arch = "aarch64")]
    {
        // `smmla` vs `sdot` where the chip has both: auto's race
        // (`flex::switches::conv_kernel_knob`).
        if std::arch::is_aarch64_feature_detected!("i8mm") && !super::switches::conv_prefers_sdot() {
            return Kernel::Mmla;
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Kernel::Dot4(|w, x| unsafe { neon::dot4(w, x) });
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        return Kernel::Dot4(|w, x| unsafe { vnni::dot4(w, x) });
    }
    Kernel::Dot4(dot4_portable)
}

fn dot4_portable(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
    let mut d = [[0i32; TILE]; TILE];
    for u in 0..TILE {
        for v in 0..TILE {
            d[u][v] = x[u]
                .iter()
                .zip(w[v])
                .map(|(a, b)| i32::from(*a) * i32::from(*b))
                .sum();
        }
    }
    d
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::TILE;
    use std::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_hadd_epi32, _mm256_castsi256_si128,
        _mm256_dpbusd_epi32, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi8,
        _mm256_setzero_si256, _mm256_xor_si256,
    };

    #[inline(always)]
    unsafe fn hsum(v: __m256i) -> i32 {
        // SAFETY: only called from `dot4`, compiled with AVX2.
        unsafe {
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let s = _mm_hadd_epi32(s, s);
            _mm_cvtsi128_si32(_mm_hadd_epi32(s, s))
        }
    }

    /// AVX-512 VNNI (256-bit `vpdpbusd`): `u8 × i8`. `x` is made unsigned by
    /// flipping its sign bit (`x + 128`) and the excess `128 · Σw` is
    /// subtracted, counted with a second `vpdpbusd` against a 0x80 vector.
    ///
    /// # Safety
    /// Needs AVX-512 VNNI + VL; rows are equal length, multiples of 32.
    #[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
    pub unsafe fn dot4(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
        let len = x[0].len();
        let bias = _mm256_set1_epi8(-128);
        let mut acc = [[_mm256_setzero_si256(); TILE]; TILE];
        let mut corr = [_mm256_setzero_si256(); TILE];
        let mut i = 0;
        while i < len {
            // SAFETY: `i + 32 <= len` for every row.
            unsafe {
                let wv: [__m256i; TILE] =
                    std::array::from_fn(|v| _mm256_loadu_si256(w[v].as_ptr().add(i).cast()));
                for v in 0..TILE {
                    corr[v] = _mm256_dpbusd_epi32(corr[v], bias, wv[v]);
                }
                for u in 0..TILE {
                    let xv =
                        _mm256_xor_si256(_mm256_loadu_si256(x[u].as_ptr().add(i).cast()), bias);
                    for v in 0..TILE {
                        acc[u][v] = _mm256_dpbusd_epi32(acc[u][v], xv, wv[v]);
                    }
                }
            }
            i += 32;
        }
        let c: [i32; TILE] = std::array::from_fn(|v| unsafe { hsum(corr[v]) });
        std::array::from_fn(|u| std::array::from_fn(|v| unsafe { hsum(acc[u][v]) } - c[v]))
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{QConv1d, TILE};
    use std::arch::aarch64::{
        int8x16_t, int32x4_t, vaddvq_s32, vcombine_s8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s32,
        vfmaq_f32, vgetq_lane_s32, vld1_s8, vld1q_f32, vld1q_s8, vst1q_f32,
    };

    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: the caller is compiled with `i8mm` enabled and only
        // dispatched to after runtime detection.
        unsafe {
            core::arch::asm!(
                "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc,
                in(vreg) a,
                in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// 8 time steps × 8 output channels over every tap with `smmla`: per tap,
    /// 16 int32 2×2 accumulators, then scaled by the rows' activation scales
    /// into f32. Writes (not adds) `out[u * cop + o0 + v]` for `u < tn`.
    ///
    /// # Safety
    /// Needs `FEAT_I8MM`; `s0 + 7 + (k - 1) * dil` may exceed the rows only
    /// for `u >= tn`, which are clamped to the last valid row.
    #[target_feature(enable = "neon,i8mm")]
    pub unsafe fn block_mmla(
        q: &QConv1d,
        xq: &[i8],
        xs: &[f32],
        s0: usize,
        tn: usize,
        o0: usize,
        out: &mut [f32],
    ) {
        let (cip, cop) = (q.cip, q.co_padded());
        let blocks = cip / 8;
        let zero = vdupq_n_f32(0.0);
        let mut f = [[zero; 4]; 4];
        for j in 0..q.k {
            let base = s0 + j * q.dil;
            let rows: [*const i8; 8] =
                std::array::from_fn(|u| xq[(base + u.min(tn - 1)) * cip..].as_ptr());
            let sc: [f32; 8] = std::array::from_fn(|u| xs[base + u.min(tn - 1)]);
            let wt = q.wp[((j * (cop / 2) + o0 / 2) * blocks) * 16..].as_ptr();
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            for b in 0..blocks {
                // SAFETY: `b * 8 + 8 <= cip` within each row; the packed
                // weights hold `blocks * 16` bytes per output pair.
                unsafe {
                    let xp: [int8x16_t; 4] = std::array::from_fn(|p| {
                        vcombine_s8(
                            vld1_s8(rows[2 * p].add(b * 8)),
                            vld1_s8(rows[2 * p + 1].add(b * 8)),
                        )
                    });
                    let wv: [int8x16_t; 4] =
                        std::array::from_fn(|qq| vld1q_s8(wt.add((qq * blocks + b) * 16)));
                    for p in 0..4 {
                        for qq in 0..4 {
                            acc[p][qq] = smmla(acc[p][qq], xp[p], wv[qq]);
                        }
                    }
                }
            }
            for p in 0..4 {
                let sv = [sc[2 * p], sc[2 * p], sc[2 * p + 1], sc[2 * p + 1]];
                // SAFETY: 4 floats.
                let sv = unsafe { vld1q_f32(sv.as_ptr()) };
                for qq in 0..4 {
                    f[p][qq] = vfmaq_f32(f[p][qq], vcvtq_f32_s32(acc[p][qq]), sv);
                }
            }
        }
        for p in 0..4 {
            for qq in 0..4 {
                let mut l = [0.0f32; 4];
                // SAFETY: 4 floats.
                unsafe { vst1q_f32(l.as_mut_ptr(), f[p][qq]) };
                for (h, u) in [2 * p, 2 * p + 1].into_iter().enumerate() {
                    if u < tn {
                        out[u * cop + o0 + 2 * qq] = l[2 * h];
                        out[u * cop + o0 + 2 * qq + 1] = l[2 * h + 1];
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut acc = acc;
        // SAFETY: the caller is compiled with `dotprod` enabled and only
        // dispatched to after runtime detection.
        unsafe {
            core::arch::asm!(
                "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc,
                in(vreg) a,
                in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// # Safety
    /// Needs FEAT_DotProd; rows are equal length, multiples of 16.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot4(w: &[&[i8]; TILE], x: &[&[i8]; TILE]) -> [[i32; TILE]; TILE] {
        let len = x[0].len();
        let mut acc = [[vdupq_n_s32(0); TILE]; TILE];
        let mut i = 0;
        while i < len {
            // SAFETY: `i + 16 <= len` for every row (equal lengths, multiple of 16).
            unsafe {
                let wv: [int8x16_t; TILE] = std::array::from_fn(|v| vld1q_s8(w[v].as_ptr().add(i)));
                for u in 0..TILE {
                    let xv = vld1q_s8(x[u].as_ptr().add(i));
                    for v in 0..TILE {
                        acc[u][v] = sdot(acc[u][v], xv, wv[v]);
                    }
                }
            }
            i += 16;
        }
        std::array::from_fn(|u| std::array::from_fn(|v| vaddvq_s32(acc[u][v])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv_ref(
        x: &[f32],
        w: &[f32],
        b: &[f32],
        co: usize,
        ci: usize,
        k: usize,
        t: usize,
        dil: usize,
        pad: usize,
    ) -> Vec<f32> {
        let n = t + 2 * pad - dil * (k - 1);
        let mut y = vec![0.0f32; co * n];
        for o in 0..co {
            for i in 0..n {
                let mut s = f64::from(b[o]);
                for c in 0..ci {
                    for j in 0..k {
                        let p = (i + j * dil) as isize - pad as isize;
                        if p >= 0 && (p as usize) < t {
                            s += f64::from(w[(o * ci + c) * k + j])
                                * f64::from(x[c * t + p as usize]);
                        }
                    }
                }
                y[o * n + i] = s as f32;
            }
        }
        y
    }

    #[test]
    fn matches_f32_conv_within_int8_error() {
        let mut seed = 0x1234_5678_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        for &(co, ci, k, dil, t) in &[(8, 20, 3, 1, 37), (22, 64, 7, 3, 130), (5, 16, 11, 5, 9)] {
            let pad = dil * (k - 1) / 2;
            let x: Vec<f32> = (0..ci * t).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..co * ci * k).map(|_| rnd() * 0.1).collect();
            let b: Vec<f32> = (0..co).map(|_| rnd()).collect();
            let q = QConv1d::new(&w, Some(&b), co, ci, k, dil, pad);
            let got = q.forward(&x, t);
            let want = conv_ref(&x, &w, &b, co, ci, k, t, dil, pad);
            assert_eq!(got.len(), want.len());
            let (mut e, mut s) = (0.0f64, 0.0f64);
            for (g, r) in got.iter().zip(&want) {
                e += f64::from(g - r).powi(2);
                s += f64::from(*r).powi(2);
            }
            let snr = 10.0 * (s / e).log10();
            assert!(snr > 30.0, "co{co} ci{ci} k{k}: SNR {snr:.1} dB");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_matches_portable() {
        if !(std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vl"))
        {
            return;
        }
        let rows: Vec<Vec<i8>> = (0..8)
            .map(|r| (0..64).map(|i| ((i * 41 + r * 17) % 255) as i8).collect())
            .collect();
        let w: [&[i8]; TILE] = std::array::from_fn(|v| rows[v].as_slice());
        let x: [&[i8]; TILE] = std::array::from_fn(|u| rows[4 + u].as_slice());
        assert_eq!(unsafe { vnni::dot4(&w, &x) }, dot4_portable(&w, &x));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_portable() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let rows: Vec<Vec<i8>> = (0..8)
            .map(|r| (0..48).map(|i| ((i * 37 + r * 11) % 255) as i8).collect())
            .collect();
        let w: [&[i8]; TILE] = std::array::from_fn(|v| rows[v].as_slice());
        let x: [&[i8]; TILE] = std::array::from_fn(|u| rows[4 + u].as_slice());
        assert_eq!(unsafe { neon::dot4(&w, &x) }, dot4_portable(&w, &x));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mmla_block_matches_dot4() {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            eprintln!("no i8mm: skipped");
            return;
        }
        let mut seed = 0x9e37_79b9_u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        for &(co, ci, k, dil, t) in &[(8, 20, 3, 1, 37), (22, 64, 7, 3, 130), (16, 40, 11, 5, 9)] {
            let pad = dil * (k - 1) / 2;
            let x: Vec<f32> = (0..ci * t).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..co * ci * k).map(|_| rnd() * 0.1).collect();
            let q = QConv1d::new(&w, None, co, ci, k, dil, pad);
            let (xq, xs) = q.quantise_tm(t, |s, r| {
                for c in 0..ci {
                    r[c] = x[c * t + s];
                }
            });
            let got = q.conv_tm(&xq, &xs, t);
            let cop = q.co_padded();
            let n = q.out_len(t);
            let mut want = vec![0.0f32; n * cop];
            q.chunk_dot4(dot4_portable, &xq, &xs, 0, n, &mut want, &[(0, q.cip)], &|_| true);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let w = q.w_scale[i % cop] * w;
                assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()), "co{co} k{k} at {i}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn packed_form_round_trips_and_refuses_damage() {
        let (co, ci, k, dil, t) = (22, 40, 7, 3, 50);
        let pad = dil * (k - 1) / 2;
        let w: Vec<f32> = (0..co * ci * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 500.0).collect();
        let b: Vec<f32> = (0..co).map(|i| i as f32 / 10.0 - 1.0).collect();
        let amax: Vec<f32> = (0..ci).map(|i| 0.5 + i as f32 / 20.0).collect();
        let x: Vec<f32> = (0..ci * t).map(|i| ((i * 13 % 89) as f32 - 44.0) / 44.0).collect();
        for q in [QConv1d::new(&w, Some(&b), co, ci, k, dil, pad), QConv1d::new_smoothed(&w, Some(&b), co, ci, k, dil, pad, &amax, 0.5)] {
            let packed = q.encode();
            let back = QConv1d::decode(&packed).expect("packed form reads back");
            assert_eq!(back.shape(), q.shape());
            assert_eq!(back.forward(&x, t), q.forward(&x, t), "decoded answers bit for bit");
            assert_eq!(back.encode(), packed, "and packs to the same bytes");
            let mut torn = packed.clone();
            torn[40] ^= 1;
            assert!(QConv1d::decode(&torn).is_none(), "a flipped byte is refused");
            assert!(QConv1d::decode(&packed[..packed.len() - 1]).is_none(), "a short file is refused");
            assert!(QConv1d::decode(b"not a packed conv at all......").is_none());
        }
    }
}
