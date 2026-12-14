//! **Short-time Fourier transform on the shared conv path**, for any model
//! with a spectral front or back end (vocoders, ASR front ends, codecs).
//! The analysis is one strided [`super::conv::conv1d`] against a windowed
//! cos | −sin basis; the synthesis one [`super::conv::ConvT`] against the
//! windowed inverse-rfft basis, then the window-square envelope (PyTorch's
//! `stft` / `istft` with `center=True`, reflect padding).
//!
//! Exactness details every user needs, done once here: DC and Nyquist get an
//! exact `+0` imaginary basis (f32 `sin(π)` would flip their phase bin by
//! bin), and the `atan2` branch cut at ±π is pinned to `+π` where the
//! imaginary part is rounding noise on a negative real (torch's `+0`
//! convention), because a downstream net that reads raw phase sees a 2π
//! jump otherwise.

use std::f32::consts::PI;

use burn::tensor::{Device, Tensor, TensorData};

/// An STFT of one window size, hop and window.
pub struct Stft {
    n_fft: usize,
    hop: usize,
    window: Vec<f32>,
    /// `[2·bins, 1, n_fft]`: windowed cos | −sin.
    fwd: Tensor<3>,
    /// `[2·bins, 1, n_fft]`: windowed inverse rfft.
    inv: Tensor<3>,
}

impl Stft {
    /// `window`: `n_fft` samples (e.g. a periodic Hann).
    ///
    /// # Panics
    /// `window.len() != n_fft`.
    #[must_use]
    pub fn new(n_fft: usize, hop: usize, window: &[f32], device: &Device) -> Self {
        assert_eq!(window.len(), n_fft, "stft window");
        let bins = n_fft / 2 + 1;
        let mut fwd = vec![0.0f32; 2 * bins * n_fft];
        let mut inv = vec![0.0f32; 2 * bins * n_fft];
        for k in 0..bins {
            let edge = k == 0 || 2 * k == n_fft;
            let c = if edge { 1.0 } else { 2.0 };
            for n in 0..n_fft {
                let a = 2.0 * PI * ((k * n) % n_fft) as f32 / n_fft as f32;
                fwd[k * n_fft + n] = window[n] * a.cos();
                fwd[(bins + k) * n_fft + n] = if edge { 0.0 } else { -window[n] * a.sin() };
                inv[k * n_fft + n] = window[n] * c * a.cos() / n_fft as f32;
                inv[(bins + k) * n_fft + n] = -window[n] * c * a.sin() / n_fft as f32;
            }
        }
        let up = |v: Vec<f32>| {
            Tensor::<1>::from_data(TensorData::new(v, [2 * bins * n_fft]), (device, crate::backend::float_dtype(device)))
                .reshape([2 * bins, 1, n_fft])
        };
        Self { n_fft, hop, window: window.to_vec(), fwd: up(fwd), inv: up(inv) }
    }

    /// Frequency bins, `n_fft / 2 + 1`.
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Analysis of host samples `x` (reflect-padded by `n_fft / 2`):
    /// `(magnitude, phase)`, each `[1, bins, frames]`.
    ///
    /// # Panics
    /// `x` is not longer than `n_fft / 2`.
    #[must_use]
    pub fn forward(&self, x: &[f32], device: &Device) -> (Tensor<3>, Tensor<3>) {
        let (pad, l, bins) = (self.n_fft / 2, x.len(), self.bins());
        assert!(l > pad, "stft: {l} samples, reflect pad {pad}");
        let mut padded = Vec::with_capacity(l + 2 * pad);
        padded.extend((1..=pad).rev().map(|i| x[i]));
        padded.extend_from_slice(x);
        padded.extend((0..pad).map(|i| x[l - 2 - i]));
        let src = Tensor::<1>::from_data(
            TensorData::new(padded, [l + 2 * pad]),
            (device, crate::backend::float_dtype(device)),
        )
        .reshape([1, 1, l + 2 * pad]);
        let spec = super::conv::conv1d(
            src,
            self.fwd.clone(),
            None,
            &super::conv::ConvSpec::new(self.n_fft).with_stride(self.hop),
        );
        let fr = spec.dims()[2];
        let re = spec.clone().slice([0..1, 0..bins, 0..fr]);
        let im = spec.slice([0..1, bins..2 * bins, 0..fr]);
        let mag = (re.clone() * re.clone() + im.clone() * im.clone()).sqrt();
        let edge = im.clone().abs().lower_equal(mag.clone().mul_scalar(1e-4)).bool_and(re.clone().lower_elem(0.0));
        let phase = im.atan2(re).mask_fill(edge, PI);
        (mag, phase)
    }

    /// Synthesis from `(magnitude, phase)` (`[1, bins, frames]`):
    /// `hop · (frames − 1)` samples, the `n_fft / 2` padding trimmed.
    #[must_use]
    pub fn inverse(&self, mag: Tensor<3>, phase: Tensor<3>) -> Tensor<1> {
        let device = mag.device();
        let fr = mag.dims()[2];
        let (n_fft, hop, pad) = (self.n_fft, self.hop, self.n_fft / 2);
        let ri = Tensor::cat(vec![mag.clone() * phase.clone().cos(), mag * phase.sin()], 1);
        let ola = super::conv::ConvT::new(self.inv.clone(), None, hop, 0, 0, 1).forward(ri);
        let full = (fr - 1) * hop + n_fft;
        let mut env = vec![0.0f32; full];
        for f in 0..fr {
            for n in 0..n_fft {
                env[f * hop + n] += self.window[n] * self.window[n];
            }
        }
        let out_len = hop * (fr - 1);
        let inv: Vec<f32> = env[pad..pad + out_len].iter().map(|e| if *e > 1e-11 { 1.0 / e } else { 0.0 }).collect();
        let inv = Tensor::<1>::from_data(TensorData::new(inv, [out_len]), (&device, crate::backend::float_dtype(&device)));
        ola.reshape([full]).slice([pad..pad + out_len]) * inv
    }
}
