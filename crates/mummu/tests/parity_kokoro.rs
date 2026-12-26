//! Kokoro-82M parity gate vs the **fp32 PyTorch reference** (`hexgrad/kokoro`
//! `KModel.forward_with_tokens`, same `kokoro-v1_0.pth`), vocoder noise off
//! on both sides (`torch.rand`/`randn_like` → 0 in the reference; `noise_seed:
//! None` here).
//!
//! Golden files come from `tools/kokoro_reference.py` (one `s{i}.dur.i32` and
//! `s{i}.pcm.f32` per line of `ids.txt`, Tang's own phoneme ids). Ignored by
//! default; run with
//!
//! ```text
//! MUMMU_KOKORO_PTH=path/to/kokoro-v1_0.pth \
//! MUMMU_KOKORO_GOLDEN=path/to/golden \
//! MUMMU_KOKORO_VOICE=path/to/af_heart.f32 \
//!   cargo test -p mummu --release --test parity_kokoro -- --ignored --nocapture
//! ```
//!
//! The model runs as Mummu configures it ([`mummu::auto`]); `MUMMU_AUTO=off`
//! for full precision. `MUMMU_KOKORO_GPU=1` runs on wgpu, `MUMMU_KOKORO_STREAM=N`
//! runs [`Kokoro::synth_stream`] with an `N`-step first window.
//!
//! Gate: durations **identical** on every sentence, and the audio
//! **intelligible**: with a Whisper checkpoint ([`mummu::eval::asr`]) the
//! mean WER, CER and forced NLL over the sentences
//! ([`mummu::eval::speech_score`], against the reference audio's own
//! transcript) may each rise at most their margin
//! ([`mummu::eval::speech_rise`] ≤ 1); without one, [`mummu::auto::Output::acceptable`] (log-spectral
//! distance ≤ 2 dB). SNR, max|Δ| and spectral convergence
//! against the reference are printed as diagnostics only.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::models::kokoro::{Kokoro, read_voice};

/// Vocoder noise seed; the reference replays the same splitmix64 stream.
const SEED: u64 = 42;

/// Magnitude spectrogram, 512-point periodic Hann, hop 256 (naive DFT; test-only).
fn spectrogram(x: &[f32]) -> Vec<f64> {
    const N: usize = 512;
    const H: usize = 256;
    let win: Vec<f64> = (0..N)
        .map(|n| (std::f64::consts::PI * n as f64 / N as f64).sin().powi(2))
        .collect();
    let cs: Vec<(f64, f64)> = (0..N)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * i as f64 / N as f64;
            (a.cos(), a.sin())
        })
        .collect();
    let mut out = vec![];
    let mut f = 0;
    while f + N <= x.len() {
        let fr: Vec<f64> = (0..N).map(|n| f64::from(x[f + n]) * win[n]).collect();
        for k in 0..=N / 2 {
            let (mut re, mut im) = (0.0, 0.0);
            for (n, v) in fr.iter().enumerate() {
                let (c, s) = cs[(k * n) % N];
                re += v * c;
                im -= v * s;
            }
            out.push(re.hypot(im));
        }
        f += H;
    }
    out
}

fn env(k: &str) -> PathBuf {
    std::env::var_os(k).map_or_else(|| panic!("set {k}"), PathBuf::from)
}

fn read<T: Copy>(p: &std::path::Path, f: fn([u8; 4]) -> T) -> Vec<T> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .chunks_exact(4)
        .map(|c| f([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs kokoro-v1_0.pth + golden files"]
fn kokoro_matches_pytorch_fp32() {
    let device = if std::env::var_os("MUMMU_KOKORO_GPU").is_some() {
        mummu::backend::gpu_device()
    } else {
        mummu::backend::cpu_device()
    };
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&env("MUMMU_KOKORO_PTH"), &device)).expect("load");
    // Mummu's own choice (`mummu::auto`); `MUMMU_AUTO=off` for the plain
    // fp32 diagnostic. Compared before the output stage (it changes the
    // level) and on the default vocoder: the fine-tuned variant is a
    // different (fine-tuned) waveform, not a reproduction.
    model.set_post_processing(false);
    model.set_vocoder_variant(false).expect("default vocoder");
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let golden = env("MUMMU_KOKORO_GOLDEN");
    let ids = std::fs::read_to_string(golden.join("ids.txt")).expect("ids.txt");
    let mut scores: Vec<(mummu::eval::SpeechScore, mummu::eval::SpeechScore)> = Vec::new();
    for (i, line) in ids.lines().enumerate() {
        let ids: Vec<u32> = line
            .split_whitespace()
            .map(|t| t.parse().expect("id"))
            .collect();
        let style = Kokoro::style_row(&voice, ids.len());
        let out = match std::env::var("MUMMU_KOKORO_STREAM") {
            Ok(n) => {
                let n: usize = n.parse().expect("MUMMU_KOKORO_STREAM steps");
                model
                    .synth_stream(&ids, style, 1.0, Some(SEED), n, |_| {})
                    .expect("synth")
                    .0
            }
            Err(_) => model.synth(&ids, style, 1.0, Some(SEED)).expect("synth"),
        };
        let want_dur = read(&golden.join(format!("s{i}.dur.i32")), i32::from_le_bytes);
        let got_dur: Vec<i32> = out.durations.iter().map(|&d| d as i32).collect();
        assert_eq!(got_dur, want_dur, "sentence {i}: durations differ");
        let want = read(&golden.join(format!("s{i}.pcm.f32")), f32::from_le_bytes);
        assert_eq!(out.pcm.len(), want.len(), "sentence {i}: length");
        let (mut sig, mut err, mut max) = (0f64, 0f64, 0f32);
        for (a, b) in out.pcm.iter().zip(&want) {
            sig += f64::from(*b) * f64::from(*b);
            err += f64::from(a - b) * f64::from(a - b);
            max = max.max((a - b).abs());
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        let (a, b) = (spectrogram(&out.pcm), spectrogram(&want));
        let num: f64 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
        let den: f64 = b.iter().map(|y| y * y).sum();
        let sc = (num / den).sqrt();
        println!(
            "sentence {i}: {} tokens, {} frames, max|Δ| {max:.2e}, SNR {snr:.1} dB, spectral convergence {sc:.4}",
            ids.len(),
            got_dur.iter().sum::<i32>()
        );
        let rate = mummu::models::kokoro::SAMPLE_RATE;
        let lsd = mummu::auto::log_spectral_distance(&out.pcm, &want, rate);
        println!("sentence {i}: log-spectral distance {lsd:.2} dB");
        // Intelligibility when Whisper is available: the expected text is
        // the reference audio's own transcript; Mummu's output is scored
        // against the reference clip ([`mummu::eval::speech_score`]: WER,
        // CER, and the ASR's surprise at the reference transcript).
        if let Some(w) = mummu::eval::asr() {
            let heard = mummu::eval::transcribe(&w, &want, rate).expect("transcribe reference");
            let got = mummu::eval::speech_score(&w, &out.pcm, &want, rate, &heard).expect("score output");
            let base = mummu::eval::speech_score(&w, &want, &want, rate, &heard).expect("score reference");
            println!("sentence {i}: reference heard {heard:?}");
            println!(
                "sentence {i}: mummu heard     {:?}  WER {:.1} % CER {:.1} % NLL {:.3} (reference NLL {:.3})",
                got.heard,
                got.wer * 100.0,
                got.cer * 100.0,
                got.nll,
                base.nll
            );
            scores.push((got, base));
            continue;
        }
        let got = mummu::auto::Output::Audio { pcm: out.pcm.clone(), rate, text: None };
        let base = mummu::auto::Output::Audio { pcm: want.clone(), rate, text: None };
        assert!(got.acceptable(&base), "sentence {i}: audio not acceptable (LSD {lsd:.2} dB)");
    }
    if !scores.is_empty() {
        // Gate on the means: one sentence's score is too noisy to judge.
        let mean = |f: fn(&(mummu::eval::SpeechScore, mummu::eval::SpeechScore)) -> &mummu::eval::SpeechScore| {
            let n = scores.len() as f64;
            let v = scores.iter().map(f);
            let (mut wer, mut cer, mut nll) = (0.0, 0.0, 0.0);
            for s in v {
                (wer, cer, nll) = (wer + s.wer / n, cer + s.cer / n, nll + s.nll / n);
            }
            mummu::eval::SpeechScore { heard: String::new(), wer, cer, nll }
        };
        let (got, base) = (mean(|p| &p.0), mean(|p| &p.1));
        let d = mummu::eval::speech_rise(&got, &base);
        println!(
            "mean over {} sentences: WER {:.1} % CER {:.1} % NLL {:.3} vs reference {:.1} % / {:.1} % / {:.3}: distance {d:.2}",
            scores.len(),
            got.wer * 100.0,
            got.cer * 100.0,
            got.nll,
            base.wer * 100.0,
            base.cer * 100.0,
            base.nll
        );
        assert!(d <= 1.0, "speech less intelligible than the reference (distance {d:.2} > 1)");
    }
}

/// Every layer runs on the shared expert path; with every expert active the
/// pool runs each layer's grouped executor. Here the same model runs again
/// with each expert on its own ([`mummu::nn::set_experts_only`]). Experts
/// are views run by the layer's own grouped executor, so the two are the
/// same samples, bit for bit.
#[test]
#[ignore = "needs kokoro-v1_0.pth + golden files"]
fn kokoro_experts_alone_match_grouped() {
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&env("MUMMU_KOKORO_PTH"), &mummu::backend::cpu_device())).expect("load");
    // As in `kokoro_matches_pytorch_fp32`: before the output stage (it
    // changes the level, which would swamp the SNR) and on the default
    // vocoder (the fine-tuned variant is a different waveform).
    model.set_post_processing(false);
    model.set_vocoder_variant(false).expect("default vocoder");
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let golden = env("MUMMU_KOKORO_GOLDEN");
    let ids = std::fs::read_to_string(golden.join("ids.txt")).expect("ids.txt");
    let snr = |a: &[f32], want: &[f32]| {
        let sig: f64 = want.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
        let err: f64 = a.iter().zip(want).map(|(x, y)| f64::from(x - y) * f64::from(x - y)).sum();
        10.0 * (sig / err.max(1e-30)).log10()
    };
    for (i, line) in ids.lines().enumerate() {
        let ids: Vec<u32> = line.split_whitespace().map(|t| t.parse().expect("id")).collect();
        let style = Kokoro::style_row(&voice, ids.len());
        let want = read(&golden.join(format!("s{i}.pcm.f32")), f32::from_le_bytes);
        mummu::nn::set_experts_only(false);
        let a = model.synth(&ids, style, 1.0, Some(SEED)).expect("synth");
        mummu::nn::set_experts_only(true);
        let b = model.synth(&ids, style, 1.0, Some(SEED)).expect("synth");
        mummu::nn::set_experts_only(false);
        assert_eq!(a.durations, b.durations, "sentence {i}: durations");
        let (sa, sb, sab) = (snr(&a.pcm, &want), snr(&b.pcm, &want), snr(&b.pcm, &a.pcm));
        println!("sentence {i}: vs reference: grouped {sa:.1} dB, experts alone {sb:.1} dB; experts vs grouped {sab:.1} dB");
        assert!(a.pcm == b.pcm, "sentence {i}: experts alone ({sb:.1} dB) vs grouped ({sa:.1} dB) are not the same samples");
    }
}
