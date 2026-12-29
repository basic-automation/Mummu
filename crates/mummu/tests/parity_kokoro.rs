//! Kokoro-82M parity gate vs the **fp32 PyTorch reference** (`hexgrad/kokoro`
//! `KModel.forward_with_tokens` on `kokoro-v1_0.pth`), vocoder noise off
//! on both sides (`torch.rand`/`randn_like` → 0 in the reference; `noise_seed:
//! None` here). Mummu runs Kokoro only from its converted file of experts
//! (`MUMMU_KOKORO_MOE`: the converter's `model.gguf`, or its directory;
//! `convert-kokoro-write`), every expert on.
//!
//! Golden files come from `tools/kokoro_reference.py` (one `s{i}.dur.i32` and
//! `s{i}.pcm.f32` per line of `ids.txt`, Tang's own phoneme ids). Ignored by
//! default; run with
//!
//! ```text
//! MUMMU_KOKORO_MOE=path/to/converted/model.gguf \
//! MUMMU_KOKORO_GOLDEN=path/to/golden \
//! MUMMU_KOKORO_VOICE=path/to/af_heart.f32 \
//!   cargo test -p mummu --release --test parity_kokoro -- --ignored --nocapture
//! ```
//!
//! The model runs as Mummu configures it ([`mummu::auto`]); `MUMMU_AUTO=off`
//! for full precision. `MUMMU_KOKORO_GPU=1` runs on wgpu, `MUMMU_KOKORO_STREAM=N`
//! runs [`Kokoro::synth_stream`] with an `N`-step first window.
//!
//! Gate: durations **identical** on every sentence; with `MUMMU_AUTO=off`
//! (plain floats, the teacher's arithmetic) the samples' mean SNR against
//! the reference over the sentences no worse than the original teacher's
//! (one dB value a sentence, a line each, in `MUMMU_KOKORO_TEACHER_SNR` or
//! else `teacher-snr.txt` beside the model file), to within
//! `MUMMU_KOKORO_SNR_WITHIN` dB (0.3). Why the mean, and why 0.3 dB: a
//! split adds the same products in another order, and the vocoder
//! amplifies that rounding into the pitch and phase: one sentence's SNR
//! swings by up to ±0.9 dB either way with the weights rebuilt exactly.
//! Measured: five random unit orders of the same weights, every expert on
//! (converter commit 3ff414e7, files in scratch/kokoro-random), give mean
//! SNRs of 33.32, 33.63, 33.44, 33.48 and 33.66 dB against the teacher's
//! 33.52, so summation order alone moves the mean by −0.20 to +0.14 dB.
//! The bar sits just outside that spread. (The 498-sentence grouping:
//! 33.36 dB, −0.16, inside it.) The user's rule for Kokoro
//! is what Whisper hears: its mean WER against the expected text is a hard
//! gate, never above the reference audio's (0 % on the golden sentences);
//! and the audio
//! **intelligible**: by a converted Whisper ([`mummu::eval::asr`],
//! `MUMMU_WHISPER_DIR`; required) the mean WER, CER and forced NLL over
//! the sentences ([`mummu::eval::speech_score`], against the input text in
//! the golden directory's `text.txt`, a line a sentence — required, since
//! scoring against the reference audio's own transcript cannot see a
//! mistake Whisper makes on both recordings; the old fallback is still
//! there behind `MUMMU_KOKORO_TEXT_FALLBACK=transcript`, printed as such)
//! may each rise at most their margin
//! ([`mummu::eval::speech_rise`] ≤ 1). Under auto (lossy settings it judged by ear), SNR,
//! max|Δ| and spectral convergence against the reference are printed as
//! diagnostics only.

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

fn env(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from)
}

/// The fixture paths `vars` name, in order — or `None`, after printing one
/// summary line naming every unset var, so a missing fixture reads as a
/// skip and never as a wrong answer. A var that IS set but names nothing
/// real still fails at load, as it should.
fn fixtures(vars: &[&str]) -> Option<Vec<PathBuf>> {
    let missing: Vec<&str> = vars.iter().copied().filter(|k| std::env::var_os(k).is_none()).collect();
    if missing.is_empty() {
        Some(vars.iter().map(|k| env(k).expect("checked present")).collect())
    } else {
        eprintln!("skipped: {} fixture var(s) unset: {}", missing.len(), missing.join(", "));
        None
    }
}

/// The original teacher's SNR against the reference, per sentence: one dB
/// value a line of `MUMMU_KOKORO_TEACHER_SNR`, or of `teacher-snr.txt`
/// beside the model file.
fn teacher_snr(model: &std::path::Path) -> Vec<f64> {
    let beside = if model.is_dir() { model.join("teacher-snr.txt") } else { model.with_file_name("teacher-snr.txt") };
    let path = std::env::var_os("MUMMU_KOKORO_TEACHER_SNR").map_or(beside, PathBuf::from);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (the teacher's SNR a sentence: MUMMU_KOKORO_TEACHER_SNR)", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap_or_else(|_| panic!("{}: '{l}' is not a dB value", path.display())))
        .collect()
}

/// The text sentence `i` is meant to say: line `i` of the golden
/// directory's `text.txt`. `Ok(None)` only when the caller opted into the
/// transcript fallback (`MUMMU_KOKORO_TEXT_FALLBACK=transcript`) and no
/// line is there — the caller then scores against what Whisper heard in
/// the reference, which cannot see a mistake made on both recordings, so
/// it is never the silent default. A blank line is a missing sentence,
/// not an empty one.
fn expected_text(texts: &[String], i: usize, allow_transcript: bool) -> Result<Option<String>, String> {
    match texts.get(i).map(|t| t.trim()).filter(|t| !t.is_empty()) {
        Some(t) => Ok(Some(t.to_string())),
        None if allow_transcript => Ok(None),
        None => Err(format!(
            "sentence {i}: no line in the golden directory's text.txt ({} line(s) for it); \
             write the sentences' true text there, one a line, or set \
             MUMMU_KOKORO_TEXT_FALLBACK=transcript to score against the reference transcript knowingly",
            texts.len()
        )),
    }
}

#[test]
fn the_expected_text_is_the_sentence_not_the_transcript() {
    let texts = vec!["First sentence.".to_string(), "  ".to_string()];
    assert_eq!(expected_text(&texts, 0, false).unwrap().as_deref(), Some("First sentence."));
    // A blank line and a line past the end are both missing, by name.
    assert!(expected_text(&texts, 1, false).unwrap_err().contains("sentence 1"));
    assert!(expected_text(&texts, 5, false).unwrap_err().contains("text.txt"));
    // The transcript fallback exists only when asked for, and a written
    // line still wins over it.
    assert_eq!(expected_text(&texts, 1, true).unwrap(), None);
    assert_eq!(expected_text(&texts, 0, true).unwrap().as_deref(), Some("First sentence."));
}

fn read<T: Copy>(p: &std::path::Path, f: fn([u8; 4]) -> T) -> Vec<T> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .chunks_exact(4)
        .map(|c| f([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "needs the converted Kokoro file + golden files"]
fn kokoro_matches_pytorch_fp32() {
    let device = if std::env::var_os("MUMMU_KOKORO_GPU").is_some() {
        mummu::backend::gpu_device()
    } else {
        mummu::backend::cpu_device()
    };
    let Some(fx) = fixtures(&["MUMMU_KOKORO_MOE", "MUMMU_KOKORO_VOICE", "MUMMU_KOKORO_GOLDEN"]) else { return };
    let (model_path, voice_path, golden) = (fx[0].clone(), fx[1].clone(), fx[2].clone());
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&model_path, &device)).expect("load");
    // Mummu's own choice (`mummu::auto`); `MUMMU_AUTO=off` for the plain
    // fp32 diagnostic. Compared before the output stage (it changes the
    // level) and on the default vocoder: the fine-tuned variant is a
    // different (fine-tuned) waveform, not a reproduction.
    model.set_post_processing(false);
    let voice = read_voice(&voice_path).expect("voice");
    let ids = std::fs::read_to_string(golden.join("ids.txt")).expect("ids.txt");
    let plain = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    let (teacher, within) = if plain {
        (teacher_snr(&model_path), std::env::var("MUMMU_KOKORO_SNR_WITHIN").map_or(0.3, |v| v.parse().expect("MUMMU_KOKORO_SNR_WITHIN dB")))
    } else {
        (Vec::new(), 0.0)
    };
    let mut snrs: Vec<(f64, f64)> = Vec::new();
    let texts: Vec<String> = std::fs::read_to_string(golden.join("text.txt")).map(|t| t.lines().map(str::to_string).collect()).unwrap_or_default();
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
        if plain {
            let want = *teacher.get(i).unwrap_or_else(|| panic!("no teacher SNR for sentence {i}"));
            println!("sentence {i}: SNR {snr:.2} dB, the teacher's {want:.2} dB");
            snrs.push((snr, want));
        }
        let rate = mummu::models::kokoro::SAMPLE_RATE;
        let lsd = mummu::auto::log_spectral_distance(&out.pcm, &want, rate);
        println!("sentence {i}: log-spectral distance {lsd:.2} dB");
        // Intelligibility, by Whisper (required: its WER is the hard gate).
        // The expected text is the sentence's input text (a line of
        // `text.txt` in the golden directory); without one the gate stops
        // rather than score against the reference audio's own transcript,
        // which cannot see a mistake Whisper makes on both recordings
        // (`MUMMU_KOKORO_TEXT_FALLBACK=transcript` asks for that knowingly).
        // Mummu's output is scored against the reference clip
        // ([`mummu::eval::speech_score`]: WER and CER against the expected
        // text, forced NLL of the reference's transcript).
        {
            let w = mummu::eval::asr().expect("a converted Whisper (MUMMU_WHISPER_DIR): its WER is the gate");
            let allow_transcript = std::env::var("MUMMU_KOKORO_TEXT_FALLBACK").is_ok_and(|v| v == "transcript");
            let heard = match expected_text(&texts, i, allow_transcript).unwrap_or_else(|e| panic!("{e}")) {
                Some(t) => t,
                None => {
                    println!("sentence {i}: no text.txt line; scoring against the reference transcript (shared mistakes invisible)");
                    mummu::eval::transcribe(&w, &want, rate).expect("transcribe reference")
                }
            };
            let got = mummu::eval::speech_score(&w, &out.pcm, &want, rate, &heard).expect("score output");
            let base = mummu::eval::speech_score(&w, &want, &want, rate, &heard).expect("score reference");
            println!("sentence {i}: expected {heard:?}");
            println!(
                "sentence {i}: mummu heard     {:?}  WER {:.1} % CER {:.1} % NLL {:.3} (reference NLL {:.3})",
                got.heard,
                got.wer * 100.0,
                got.cer * 100.0,
                got.nll,
                base.nll
            );
            scores.push((got, base));
        }
    }
    if plain {
        let n = snrs.len() as f64;
        let (got, want) = snrs.iter().fold((0.0, 0.0), |(a, b), (g, w)| (a + g / n, b + w / n));
        println!("mean SNR over {} sentences: {got:.2} dB, the teacher's {want:.2} dB", snrs.len());
        assert!(got >= want - within, "mean SNR {got:.2} dB, worse than the teacher's {want:.2} dB by more than {within} dB");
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
        // The hard gate: words Whisper gets wrong, no more than in the
        // reference audio.
        assert!(got.wer <= base.wer + 1e-9, "Whisper's mean WER {:.1} % is above the reference audio's {:.1} %", got.wer * 100.0, base.wer * 100.0);
        assert!(d <= 1.0, "speech less intelligible than the reference (distance {d:.2} > 1)");
    }
}

/// Every layer runs on the shared expert path; with every expert active the
/// pool runs each layer's grouped executor. Here the same model runs again
/// with each expert on its own ([`mummu::nn::set_experts_only`]). A conv's
/// experts are views run by the layer's own grouped executor; the text
/// encoder's feed-forward experts are summed, one by one instead of in one
/// product, which adds the floats in another order: a layer's outputs move by
/// 3 to 7 parts in ten million (`one_range_rounds_as_its_experts_do` holds
/// that bar, where the rounding is made). The vocoder makes far more of it.
/// Measured 2026-12-28 on the three sentences: one product against one by one
/// 42.0, 32.3 and 42.4 dB; one by one against the same added in reverse, so
/// rounding and nothing else, 42.4, 37.2 and 35.3 dB. The bar is 4 dB under
/// the least of the six: what moves the sound more is no rounding.
#[test]
#[ignore = "needs the converted Kokoro file + golden files"]
fn kokoro_experts_alone_match_grouped() {
    let Some(fx) = fixtures(&["MUMMU_KOKORO_MOE", "MUMMU_KOKORO_VOICE", "MUMMU_KOKORO_GOLDEN"]) else { return };
    let (model_path, voice_path, golden) = (fx[0].clone(), fx[1].clone(), fx[2].clone());
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&model_path, &mummu::backend::cpu_device())).expect("load");
    // As in `kokoro_matches_pytorch_fp32`: before the output stage (it
    // changes the level, which would swamp the SNR) and on the default
    // vocoder (the fine-tuned variant is a different waveform).
    model.set_post_processing(false);
    let voice = read_voice(&voice_path).expect("voice");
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
        assert!(sab >= 28.0, "sentence {i}: experts alone ({sb:.1} dB) vs grouped ({sa:.1} dB): {sab:.1} dB apart, more than rounding");
    }
}
