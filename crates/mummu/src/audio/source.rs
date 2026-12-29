//! **Harmonic excitation** for a source-filter vocoder: a sum of sines at
//! multiples of the pitch, plus noise. It runs on the host: the pitch is there
//! already, its phase is a running sum in the reference's own precision, and
//! the noise is drawn in the reference's order.

use std::f32::consts::PI;

/// Tiny deterministic RNG for the vocoder's excitation noise.
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
    }
}

/// `f0` (Hz, one value a frame) → `up_by` samples a frame at `rate` of
/// `tanh(bias + Σ weight · harmonic)`, with the noise `rng` draws, following
/// `StyleTTS2`'s `SineGen`.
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
        (0..len * n_harmonics).map(|_| r.normal()).collect()
    });
    let mut out = vec![bias; len];
    let scale = (1.0f64 / up_by as f64) as f32;
    let up = up_by as f32;
    let mut phase = vec![0.0f32; m];
    for k in 0..n_harmonics {
        let mul = (k + 1) as f32;
        // torch's CPU cumsum accumulates f32 in f64.
        let mut acc = 0.0f64;
        for t in 0..m {
            // Upstream adds `ini[k]` to upsampled sample 0 only, which the
            // ×1/300 linear downsample (taps 149/150 for frame 0) drops:
            // the draws are consumed, the phases stay unshifted.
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
    use super::upsampled;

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
}
