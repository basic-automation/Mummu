//! Speech in: a resampler and the log-mel spectrogram speech recognisers are
//! trained on (25 ms Hann windows every 10 ms at 16 kHz, 30 s at a time).
//! The transform is the shared [`crate::nn::stft::Stft`]'s power analysis
//! ([`LogMel`]); [`log_mel`] is the same spectrogram on the host, kept as
//! the reference the device form is checked against.

use burn::tensor::{Device, Tensor, TensorData};

use crate::nn::stft::Stft;

/// The sample rate the spectrogram is taken at.
pub const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 400;
const HOP: usize = 160;
/// One 30 s window of samples.
pub const N_SAMPLES: usize = 30 * SAMPLE_RATE as usize;
/// Its frames.
pub const N_FRAMES: usize = N_SAMPLES / HOP;

/// Slaney-scale mel filterbank (librosa `htk=False, norm="slaney"`, 0–8 kHz),
/// `[n_mels, N_FFT/2 + 1]` row-major — the bank Whisper was trained with.
#[must_use]
pub fn mel_filters(n_mels: usize) -> Vec<f32> {
    let hz_to_mel = |f: f64| {
        let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
        let logstep = 6.4f64.ln() / 27.0;
        if f >= min_log_hz { min_log_hz / f_sp + (f / min_log_hz).ln() / logstep } else { f / f_sp }
    };
    let mel_to_hz = |m: f64| {
        let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
        let min_log_mel = min_log_hz / f_sp;
        let logstep = 6.4f64.ln() / 27.0;
        if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
    };
    let n_freq = N_FFT / 2 + 1;
    let fft: Vec<f64> = (0..n_freq).map(|k| k as f64 * f64::from(SAMPLE_RATE) / N_FFT as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * n_freq];
    for m in 0..n_mels {
        let enorm = 2.0 / (pts[m + 2] - pts[m]);
        for (k, f) in fft.iter().enumerate() {
            let lower = (f - pts[m]) / (pts[m + 1] - pts[m]);
            let upper = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            w[m * n_freq + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// Whisper's log-mel spectrogram `[n_mels, 3000]` of `pcm` padded / cut to
/// 30 s: centred STFT (reflect pad), periodic Hann, power, mel, `log10`,
/// clamp to 8 below the max, `(x + 4) / 4`.
#[must_use]
pub fn log_mel(pcm: &[f32], filters: &[f32], n_mels: usize) -> Vec<f32> {
    let mut x = vec![0f32; N_SAMPLES];
    let n = pcm.len().min(N_SAMPLES);
    x[..n].copy_from_slice(&pcm[..n]);
    let pad = N_FFT / 2;
    let len = x.len();
    let padded: Vec<f32> = (0..len + 2 * pad)
        .map(|i| {
            let j = i as isize - pad as isize;
            let j = if j < 0 { -j } else if j >= len as isize { 2 * (len as isize - 1) - j } else { j };
            x[j as usize]
        })
        .collect();
    let n_freq = N_FFT / 2 + 1;
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32)
        .collect();
    let cs: Vec<(f32, f32)> = (0..N_FFT)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / N_FFT as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .collect();
    use rayon::prelude::*;
    let mut mel = vec![0f32; n_mels * N_FRAMES];
    let frames: Vec<Vec<f32>> = (0..N_FRAMES)
        .into_par_iter()
        .map(|f| {
            let fr: Vec<f32> = (0..N_FFT).map(|i| padded[f * HOP + i] * win[i]).collect();
            let power: Vec<f32> = (0..n_freq)
                .map(|k| {
                    let (mut re, mut im) = (0f32, 0f32);
                    for (i, v) in fr.iter().enumerate() {
                        let (c, s) = cs[(k * i) % N_FFT];
                        re += v * c;
                        im -= v * s;
                    }
                    re * re + im * im
                })
                .collect();
            (0..n_mels)
                .map(|m| {
                    let s: f32 = filters[m * n_freq..(m + 1) * n_freq].iter().zip(&power).map(|(a, b)| a * b).sum();
                    s.max(1e-10).log10()
                })
                .collect()
        })
        .collect();
    let mut max = f32::NEG_INFINITY;
    for (f, col) in frames.iter().enumerate() {
        for (m, v) in col.iter().enumerate() {
            mel[m * N_FRAMES + f] = *v;
            max = max.max(*v);
        }
    }
    for v in &mut mel {
        *v = (v.max(max - 8.0) + 4.0) / 4.0;
    }
    mel
}

/// Whisper's log-mel front end on a device: the shared transform's power
/// spectrum through the mel filterbank, `log10`, clamp to 8 below the max,
/// `(x + 4) / 4` — [`log_mel`]'s spectrogram, computed where the model is.
pub struct LogMel {
    stft: Stft,
    /// `[n_mels, N_FFT / 2 + 1]`.
    filters: Tensor<2>,
    n_mels: usize,
    device: Device,
}

impl LogMel {
    #[must_use]
    pub fn new(n_mels: usize, device: &Device) -> Self {
        let win: Vec<f32> = (0..N_FFT).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N_FFT as f64).cos()) as f32).collect();
        let bins = N_FFT / 2 + 1;
        Self {
            stft: Stft::new(N_FFT, HOP, &win, device),
            filters: Tensor::from_data(
                TensorData::new(mel_filters(n_mels), [n_mels, bins]),
                (device, crate::backend::float_dtype(device)),
            ),
            n_mels,
            device: device.clone(),
        }
    }

    /// Log-mel `[1, n_mels, N_FRAMES]` of 16 kHz mono `pcm`, padded or cut
    /// to 30 s.
    #[must_use]
    pub fn forward(&self, pcm: &[f32]) -> Tensor<3> {
        let mut x = vec![0f32; N_SAMPLES];
        let n = pcm.len().min(N_SAMPLES);
        x[..n].copy_from_slice(&pcm[..n]);
        self.finish(self.stft.power(&x, &self.device))
    }

    /// The same of samples already a tensor, differentiable in `x` (a
    /// training graph's front end).
    #[must_use]
    pub fn forward_tensor(&self, x: Tensor<1>) -> Tensor<3> {
        let l = x.dims()[0].min(N_SAMPLES);
        let x = x.slice([0..l]);
        let x = if l < N_SAMPLES { Tensor::cat(vec![x, Tensor::<1>::zeros([N_SAMPLES - l], &self.device)], 0) } else { x };
        self.finish(self.stft.power_tensor(x))
    }

    /// Power `[1, bins, frames]` (the centred transform's last frame is
    /// dropped, as Whisper drops it) to log-mel.
    fn finish(&self, power: Tensor<3>) -> Tensor<3> {
        let bins = N_FFT / 2 + 1;
        let power = power.slice([0..1, 0..bins, 0..N_FRAMES]).reshape([bins, N_FRAMES]);
        let mel = self.filters.clone().matmul(power).clamp_min(1e-10).log() / std::f64::consts::LN_10;
        let top = mel.clone().max().detach();
        let floor = top.sub_scalar(8.0).reshape([1, 1]).repeat_dim(0, self.n_mels).repeat_dim(1, N_FRAMES);
        ((mel.max_pair(floor) + 4.0) / 4.0).reshape([1, self.n_mels, N_FRAMES])
    }
}

/// Band-limited resample (windowed sinc, Hann window, 32 zero crossings).
#[must_use]
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0) * 0.95; // of the input Nyquist
    let half = 32.0 / cutoff; // taps each side, in input samples
    let n_out = (x.len() as f64 * ratio).floor() as usize;
    use rayon::prelude::*;
    (0..n_out)
        .into_par_iter()
        .map(|i| {
            let c = i as f64 / ratio;
            let lo = (c - half).ceil().max(0.0) as usize;
            let hi = ((c + half).floor() as usize).min(x.len().saturating_sub(1));
            let mut s = 0.0f64;
            for (j, v) in x.iter().enumerate().take(hi + 1).skip(lo) {
                let t = j as f64 - c;
                let arg = std::f64::consts::PI * t * cutoff;
                let sinc = if arg.abs() < 1e-9 { 1.0 } else { arg.sin() / arg };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * t / half).cos();
                s += f64::from(*v) * sinc * cutoff * w;
            }
            s as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_filters_cover_the_band() {
        let w = mel_filters(80);
        let n_freq = N_FFT / 2 + 1;
        // Every filter has some weight; none extends above 8 kHz (bin 200).
        for m in 0..80 {
            assert!(w[m * n_freq..(m + 1) * n_freq].iter().any(|v| *v > 0.0), "filter {m} empty");
        }
    }

    /// The device front end (shared transform) is the host spectrogram:
    /// same values within float rounding, host and tensor inputs alike.
    #[test]
    fn device_log_mel_matches_the_host() {
        let pcm: Vec<f32> = (0..3 * SAMPLE_RATE as usize)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                0.4 * (std::f32::consts::TAU * 440.0 * t).sin() + 0.2 * (std::f32::consts::TAU * 1234.0 * t).sin()
            })
            .collect();
        let want = log_mel(&pcm, &mel_filters(80), 80);
        let device = crate::backend::cpu_device();
        let front = LogMel::new(80, &device);
        let read = |t: Tensor<3>| t.into_data().convert::<f32>().try_to_vec::<f32>().expect("readback");
        for got in [
            read(front.forward(&pcm)),
            read(front.forward_tensor(Tensor::from_data(TensorData::new(pcm.clone(), [pcm.len()]), &device))),
        ] {
            assert_eq!(got.len(), want.len());
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "worst log-mel difference {worst}");
        }
    }

    #[test]
    fn resample_keeps_a_tone() {
        let x: Vec<f32> = (0..24_000).map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / 24_000.0).sin()).collect();
        let y = resample(&x, 24_000, 16_000);
        assert_eq!(y.len(), 16_000);
        for (i, v) in y.iter().enumerate().skip(200).take(1000) {
            let want = (std::f32::consts::TAU * 440.0 * i as f32 / 16_000.0).sin();
            assert!((v - want).abs() < 0.02, "sample {i}: {v} vs {want}");
        }
    }
}
