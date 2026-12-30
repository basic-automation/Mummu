//! **Harmonic excitation** for a source-filter vocoder: a sum of sines at
//! multiples of the pitch, plus noise. It runs on the host: the pitch is there
//! already, its phase is a running sum in the reference's own precision, and
//! the noise is drawn in the reference's order.

use rayon::prelude::*;
use std::f32::consts::PI;

/// SplitMix64 Weyl increment.
const SPLITMIX_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Sample count below which sequential synthesis avoids Rayon dispatch overhead.
const PAR_MIN_SAMPLES: usize = 4096;

/// Output samples processed per Rayon task during excitation synthesis.
const SAMPLE_CHUNK: usize = 1024;

/// Tiny deterministic RNG for the vocoder's excitation noise.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ SPLITMIX_STEP)
    }
    #[inline]
    const fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn uniform_from_state(state: u64) -> f32 {
        (Self::mix(state) >> 40) as f32 / (1u64 << 24) as f32
    }
    #[inline]
    fn normal_from_states(s0: u64, s1: u64) -> f32 {
        let u = Self::uniform_from_state(s0).max(1e-7);
        let v = Self::uniform_from_state(s1);
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(SPLITMIX_STEP);
        Self::mix(self.0)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    #[allow(dead_code)]
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
    /// Draw `count` standard-normal variates in exact sequential order,
    /// parallelizing across CPU threads for large buffers while leaving the
    /// RNG in the identical final state.
    fn fill_normals(&mut self, count: usize) -> Vec<f32> {
        let base = self.0;
        let advance = (count as u64).wrapping_mul(2).wrapping_mul(SPLITMIX_STEP);
        self.0 = base.wrapping_add(advance);
        if count < PAR_MIN_SAMPLES {
            (0..count)
                .map(|idx| {
                    let s0 = base.wrapping_add(((2 * idx + 1) as u64).wrapping_mul(SPLITMIX_STEP));
                    let s1 = s0.wrapping_add(SPLITMIX_STEP);
                    Self::normal_from_states(s0, s1)
                })
                .collect()
        } else {
            let mut buf = vec![0.0f32; count];
            buf.par_chunks_mut(SAMPLE_CHUNK * 4)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let start = chunk_idx * SAMPLE_CHUNK * 4;
                    for (off, slot) in chunk.iter_mut().enumerate() {
                        let idx = start + off;
                        let s0 = base.wrapping_add(((2 * idx + 1) as u64).wrapping_mul(SPLITMIX_STEP));
                        let s1 = s0.wrapping_add(SPLITMIX_STEP);
                        *slot = Self::normal_from_states(s0, s1);
                    }
                });
            buf
        }
    }
}

/// `f0` (Hz, one value a frame) → `up_by` samples a frame at `rate` of
/// `tanh(bias + Σ weight · harmonic)`, with the noise `rng` draws, following
/// `StyleTTS2`'s `SineGen`.
///
/// Voiced sine-and-noise excitation generation is parallelized across CPU
/// threads with `rayon` while preserving exact numerical determinism against
/// the single-threaded reference.
#[must_use]
pub fn harmonics(f0: &[f32], (weights, bias): (&[f32], f32), rate: u32, up_by: usize, rng: Option<&mut Rng>) -> Vec<f32> {
    let (m, n_harmonics) = (f0.len(), weights.len());
    let len = m * up_by;
    // Noise drawn in torch's order: `rand(1, 9)` initial phases (the
    // fundamental's zeroed), then `randn_like` over `[len, 9]`.
    let noise: Option<Vec<f32>> = rng.map(|r| {
        for _ in 0..n_harmonics {
            r.uniform();
        }
        r.fill_normals(len * n_harmonics)
    });
    if len == 0 {
        return Vec::new();
    }
    let scale = (1.0f64 / up_by as f64) as f32;
    let up = up_by as f32;
    let rate_f = rate as f32;

    // Precompute cumulative phases for each harmonic in `[n_harmonics, m]`.
    // Each harmonic's cumsum is independent (accumulating f32 in f64 to match
    // torch's CPU cumsum).
    let mut phases = vec![0.0f32; n_harmonics * m];
    let compute_phase_row = |(k, row): (usize, &mut [f32])| {
        let mul = (k + 1) as f32;
        let mut acc = 0.0f64;
        for (t, slot) in row.iter_mut().enumerate() {
            // Upstream adds `ini[k]` to upsampled sample 0 only, which the
            // ×1/300 linear downsample (taps 149/150 for frame 0) drops:
            // the draws are consumed, the phases stay unshifted.
            acc += f64::from((f0[t] * mul / rate_f).rem_euclid(1.0));
            *slot = acc as f32 * 2.0 * PI * up;
        }
    };
    if len >= PAR_MIN_SAMPLES && n_harmonics > 1 {
        phases.par_chunks_mut(m).enumerate().for_each(compute_phase_row);
    } else {
        phases.chunks_mut(m).enumerate().for_each(compute_phase_row);
    }

    let mut out = vec![0.0f32; len];
    let synth_chunk = |(chunk_idx, chunk): (usize, &mut [f32])| {
        let base_j = chunk_idx * SAMPLE_CHUNK;
        let noise_slice = noise.as_deref();
        for (off, o) in chunk.iter_mut().enumerate() {
            let j = base_j + off;
            let src = ((j as f32 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (src as usize).min(m - 1);
            let i1 = (i0 + 1).min(m - 1);
            let l1 = src - i0 as f32;
            let voiced = f0[j / up_by] > 10.0;
            let amp = if voiced { 0.003 } else { 0.1 / 3.0 };
            let mut sum = bias;
            let n_base = j * n_harmonics;
            for k in 0..n_harmonics {
                let phase_base = k * m;
                let p = upsampled(phases[phase_base + i0], phases[phase_base + i1], l1);
                let mut v = if voiced { p.sin() * 0.1 } else { 0.0 };
                if let Some(n) = noise_slice {
                    v += amp * n[n_base + k];
                }
                sum += weights[k] * v;
            }
            *o = sum.tanh();
        }
    };

    if len >= PAR_MIN_SAMPLES {
        out.par_chunks_mut(SAMPLE_CHUNK).enumerate().for_each(synth_chunk);
    } else {
        out.chunks_mut(SAMPLE_CHUNK).enumerate().for_each(synth_chunk);
    }
    out
}

/// One linearly upsampled phase value, rounded as PyTorch's upsample kernel
/// rounds it: `(1 - lambda) * a + lambda * b` with the second product fused
/// into the sum. The phase is a running total scaled by the upsample factor,
/// so it reaches the thousands, where the unfused form's extra rounding is
/// a visible fraction of a radian step — measured at 68 dB signal to noise
/// against PyTorch, 147 dB with the fused form.
fn upsampled(a: f32, b: f32, lambda: f32) -> f32 {
    if lambda == 1.0 { b } else { lambda.mul_add(b - a, a) }
}

#[cfg(test)]
mod tests {
    use super::{PI, Rng, harmonics, upsampled};

    /// Single-threaded reference matching the original sequential `SineGen` loop.
    fn harmonics_ref(f0: &[f32], (weights, bias): (&[f32], f32), rate: u32, up_by: usize, rng: Option<&mut Rng>) -> Vec<f32> {
        let (m, n_harmonics) = (f0.len(), weights.len());
        let len = m * up_by;
        let noise: Option<Vec<f32>> = rng.map(|r| {
            for _ in 0..n_harmonics {
                r.uniform();
            }
            (0..len * n_harmonics).map(|_| r.normal()).collect()
        });
        let mut out = vec![bias; len];
        let scale = (1.0f64 / up_by as f64) as f32;
        let up = up_by as f32;
        let mut phase = vec![0.0f32; m];
        for k in 0..n_harmonics {
            let mul = (k + 1) as f32;
            let mut acc = 0.0f64;
            for t in 0..m {
                acc += f64::from((f0[t] * mul / rate as f32).rem_euclid(1.0));
                phase[t] = acc as f32 * 2.0 * PI * up;
            }
            for (j, o) in out.iter_mut().enumerate() {
                let src = ((j as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (src as usize).min(m - 1);
                let i1 = (i0 + 1).min(m - 1);
                let l1 = src - i0 as f32;
                let p = upsampled(phase[i0], phase[i1], l1);
                let voiced = f0[j / up_by] > 10.0;
                let mut v = if voiced { p.sin() * 0.1 } else { 0.0 };
                if let Some(n) = &noise {
                    let amp = if voiced { 0.003 } else { 0.1 / 3.0 };
                    v += amp * n[j * n_harmonics + k];
                }
                *o += weights[k] * v;
            }
        }
        out.iter_mut().for_each(|x| *x = x.tanh());
        out
    }

    #[test]
    fn upsampling_rounds_like_pytorch() {
        // Phase-sized values where the fused and unfused forms part: the
        // fused result is the exact sum rounded once.
        let (a, b, lambda) = (1940.5497_f32, 1957.6509_f32, 0.763_774_63_f32);
        assert_eq!(upsampled(a, b, lambda).to_bits(), 0x44f4_338e);
        assert_ne!(upsampled(a, b, lambda), (1.0 - lambda) * a + lambda * b);
        // The ends stay exact.
        assert_eq!(upsampled(a, b, 0.0), a);
        assert_eq!(upsampled(a, b, 1.0), b);
    }

    #[test]
    fn parallel_harmonics_matches_single_threaded_reference() {
        // Mix of unvoiced (<= 10 Hz) and voiced frames, sized well above
        // PAR_MIN_SAMPLES so Rayon parallelizes both noise and synthesis.
        let frames = 96;
        let up_by = 300;
        let rate = 24_000;
        let f0: Vec<f32> = (0..frames)
            .map(|t| if t % 7 == 0 || t % 7 == 1 { 0.0 } else { 110.0 + (t as f32 * 3.7).sin() * 45.0 })
            .collect();
        let weights = [0.42f32, -0.31, 0.25, -0.18, 0.14, -0.09, 0.06, -0.04, 0.02];
        let bias = -0.03f32;

        // 1. With deterministic noise (exercises parallel splitmix64 + synthesis).
        let mut rng_par = Rng::new(0xDEAD_BEEF_CAFE_1234);
        let mut rng_seq = Rng::new(0xDEAD_BEEF_CAFE_1234);
        let par = harmonics(&f0, (&weights, bias), rate, up_by, Some(&mut rng_par));
        let seq = harmonics_ref(&f0, (&weights, bias), rate, up_by, Some(&mut rng_seq));
        assert_eq!(par.len(), seq.len());
        let max_diff = par
            .iter()
            .zip(&seq)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff < 1e-6, "max diff with noise = {max_diff}");
        assert_eq!(par, seq, "parallel excitation should be bit-deterministic");
        // Verify RNG state advanced identically.
        assert_eq!(rng_par.next(), rng_seq.next());

        // 2. Without noise (pure voiced/unvoiced sine excitation).
        let par_clean = harmonics(&f0, (&weights, bias), rate, up_by, None);
        let seq_clean = harmonics_ref(&f0, (&weights, bias), rate, up_by, None);
        let max_diff_clean = par_clean
            .iter()
            .zip(&seq_clean)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_diff_clean < 1e-6, "max diff without noise = {max_diff_clean}");
        assert_eq!(par_clean, seq_clean);

        // 3. Small input (below parallel threshold).
        let f0_small = [0.0f32, 180.0, 220.0, 0.0];
        let mut rng_s1 = Rng::new(42);
        let mut rng_s2 = Rng::new(42);
        let par_small = harmonics(&f0_small, (&weights, bias), rate, 64, Some(&mut rng_s1));
        let seq_small = harmonics_ref(&f0_small, (&weights, bias), rate, 64, Some(&mut rng_s2));
        assert_eq!(par_small, seq_small);
        assert_eq!(rng_s1.next(), rng_s2.next());
    }
}
