//! Is the speech-intelligibility gate ([`mummu::eval::speech_distance`])
//! sensitive? Synthesises the speech evaluation set ([`mummu::eval::speech_set`])
//! with Kokoro at full precision, then scores deliberately degraded versions
//! against it — additive noise, low-pass, time-stretch, sample quantisation
//! (a crude vocoder artefact), and int8 with good and deliberately bad
//! (per-channel randomised) calibration — and prints one row per degradation (mean WER, CER, forced
//! NLL and the normalised distance; ≤ 1 passes).
//!
//! Asserts the gate's shape: good modes (another vocoder noise seed, int8
//! with its own calibration) pass, every family's score worsens as its
//! degradation grows, and the strongest step of each family fails.
//!
//! ```text
//! MUMMU_AUTO=off MUMMU_KOKORO_PTH=path/to/kokoro-v1_0.pth \
//! MUMMU_KOKORO_VOICE=path/to/af_heart.f32 [MUMMU_WHISPER_DIR=...] \
//!   cargo test -p mummu --release --test intelligibility_kokoro -- --ignored --nocapture
//! ```

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::onboard::knobs::Tuner;
use mummu::auto::AutoModel;
use mummu::eval::{SpeechScore, asr, speech_rise, speech_score, speech_set};
use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, read_voice};

fn env(k: &str) -> PathBuf {
    std::env::var_os(k).map_or_else(|| panic!("set {k}"), PathBuf::from)
}

/// Deterministic standard normals (splitmix64 + Box–Muller).
fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut u = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (a, b) = (u().max(1e-12), u());
            ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
        })
        .collect()
}

fn add_noise(x: &[f32], snr_db: f64, seed: u64) -> Vec<f32> {
    let p = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64;
    let sd = (p / 10f64.powf(snr_db / 10.0)).sqrt() as f32;
    x.iter().zip(normals(x.len(), seed)).map(|(v, n)| v + sd * n).collect()
}

/// Windowed-sinc (Hann, 255 taps) low-pass at `fc` Hz.
fn low_pass(x: &[f32], fc: f64) -> Vec<f32> {
    const T: usize = 255;
    let w = fc / f64::from(SAMPLE_RATE);
    let h: Vec<f64> = (0..T)
        .map(|i| {
            let m = i as f64 - (T / 2) as f64;
            let sinc = if m == 0.0 { 2.0 * w } else { (std::f64::consts::TAU * w * m).sin() / (std::f64::consts::PI * m) };
            sinc * (std::f64::consts::PI * i as f64 / (T - 1) as f64).sin().powi(2)
        })
        .collect();
    (0..x.len())
        .map(|n| {
            let mut acc = 0.0;
            for (k, hk) in h.iter().enumerate() {
                if let Some(v) = (n + T / 2).checked_sub(k).and_then(|j| x.get(j)) {
                    acc += hk * f64::from(*v);
                }
            }
            acc as f32
        })
        .collect()
}

/// Played `f`× slower (tape-style: pitch drops too).
fn stretch(x: &[f32], f: f64) -> Vec<f32> {
    mummu::audio::mel::resample(x, SAMPLE_RATE, (f64::from(SAMPLE_RATE) * f) as u32)
}

/// Uniform quantisation to `bits` over ±peak.
fn crush(x: &[f32], bits: u32) -> Vec<f32> {
    let peak = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-9);
    let q = peak / (1u32 << (bits - 1)) as f32;
    x.iter().map(|v| (v / q).round() * q).collect()
}

fn mean(v: &[SpeechScore]) -> SpeechScore {
    let n = v.len().max(1) as f64;
    SpeechScore {
        heard: String::new(),
        wer: v.iter().map(|s| s.wer).sum::<f64>() / n,
        cer: v.iter().map(|s| s.cer).sum::<f64>() / n,
        nll: v.iter().map(|s| s.nll).sum::<f64>() / n,
    }
}

#[test]
#[ignore = "needs kokoro-v1_0.pth, a voice and a Whisper checkpoint"]
fn speech_gate_is_sensitive() {
    let w = asr().expect("a Whisper checkpoint (MUMMU_WHISPER_DIR)");
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&env("MUMMU_KOKORO_PTH"), &mummu::backend::cpu_device())).expect("load");
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let set = speech_set();
    let synth = |m: &Kokoro, seed: Option<u64>| -> Vec<Vec<f32>> {
        set.iter()
            .map(|(_, ids)| m.synth(ids, Kokoro::style_row(&voice, ids.len()), 1.0, seed).expect("synth").pcm)
            .collect()
    };
    let base = synth(&model, None);
    let score = |clips: &[Vec<f32>]| -> SpeechScore {
        let v: Vec<SpeechScore> = clips
            .iter()
            .zip(&base)
            .zip(&set)
            .map(|((c, b), (t, _))| speech_score(&w, c, b, SAMPLE_RATE, t).expect("score"))
            .collect();
        mean(&v)
    };
    let reference = score(&base);
    for (c, (t, _)) in base.iter().zip(&set) {
        let s = speech_score(&w, c, c, SAMPLE_RATE, t).expect("score");
        println!("{:>5.1} % | {t} -> {}", s.wer * 100.0, s.heard);
    }
    let map = |f: &dyn Fn(&[f32]) -> Vec<f32>| -> Vec<Vec<f32>> { base.iter().map(|c| f(c)).collect() };

    // (family, label, clips); each family listed mildest first.
    let mut rows: Vec<(&str, String, Vec<Vec<f32>>)> = vec![("good", "vocoder noise seed 7".into(), synth(&model, Some(7)))];
    // int8: calibrate on Kokoro's own sample, then the same maxima scaled.
    Tuner::<_, 3>(&mut model).quant_sites().into_iter().for_each(|(_, s)| s.begin_calibration());
    Tuner::<_, 3>(&mut model).run_sample().expect("calibration sample");
    let amax: Vec<Option<Vec<f32>>> = Tuner::<_, 3>(&mut model)
        .quant_sites()
        .into_iter()
        .map(|(_, s)| {
            s.quantise(None).expect("quantise");
            s.calibration()
        })
        .collect();
    rows.push(("good", "int8, own calibration".into(), synth(&model, None)));
    // Bad calibration: each channel's maximum off by a random factor
    // e^(σ·z). (A uniform scale would cancel in SmoothQuant's migration.)
    for sigma in [0.5f32, 1.0, 2.0, 4.0] {
        for (i, ((_, s), a)) in Tuner::<_, 3>(&mut model).quant_sites().into_iter().zip(&amax).enumerate() {
            let bad = a.as_ref().map(|a| {
                let z = normals(a.len(), 1000 + i as u64);
                a.iter().zip(z).map(|(v, z)| v * (sigma * z).exp()).collect()
            });
            s.quantise(bad).expect("quantise");
        }
        rows.push(("int8 bad calibration", format!("int8, calibration off by e^({sigma}·z)"), synth(&model, None)));
    }
    for snr in [30.0, 20.0, 10.0, 5.0, 0.0] {
        rows.push(("noise", format!("white noise, SNR {snr} dB"), map(&|x| add_noise(x, snr, 1))));
    }
    for fc in [6000.0, 3000.0, 1500.0, 800.0] {
        rows.push(("low-pass", format!("low-pass {fc} Hz"), map(&|x| low_pass(x, fc))));
    }
    for f in [1.05, 1.15, 1.3, 1.5] {
        rows.push(("stretch", format!("slowed ×{f} (pitch too)"), map(&|x| stretch(x, f))));
    }
    for bits in [8, 6, 4, 3] {
        rows.push(("quantise", format!("samples to {bits} bits"), map(&|x| crush(x, bits))));
    }

    println!("\n| degradation | WER % | CER % | NLL | distance |");
    println!("|---|---|---|---|---|");
    println!("| full precision | {:.1} | {:.1} | {:.3} | 0.00 |", reference.wer * 100.0, reference.cer * 100.0, reference.nll);
    let mut results: Vec<(&str, String, f64, SpeechScore)> = Vec::new();
    for (fam, label, clips) in rows {
        let s = score(&clips);
        let d = speech_rise(&s, &reference);
        println!("| {label} | {:.1} | {:.1} | {:.3} | {d:.2} |", s.wer * 100.0, s.cer * 100.0, s.nll);
        results.push((fam, label, d, s));
    }
    let mut bad = Vec::new();
    for (fam, label, d, _) in &results {
        if *fam == "good" && *d > 1.0 {
            bad.push(format!("{label}: good mode fails the gate ({d:.2})"));
        }
    }
    for fam in ["int8 bad calibration", "noise", "low-pass", "stretch", "quantise"] {
        let r: Vec<_> = results.iter().filter(|r| r.0 == fam).collect();
        // Monotone in the continuous score (small slack for ASR noise).
        for p in r.windows(2) {
            if p[1].3.nll + 0.01 < p[0].3.nll {
                bad.push(format!("{fam}: NLL not monotone ({} {:.3} -> {} {:.3})", p[0].1, p[0].3.nll, p[1].1, p[1].3.nll));
            }
        }
        if r.last().is_some_and(|x| x.2 <= 1.0) {
            bad.push(format!("{fam}: strongest degradation passes the gate"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The fine-tuned vocoder variant ([`Kokoro::set_vocoder_variant`]) on top
/// of int8: the variant swaps convs that are already quantised, so it must
/// re-quantise them (and rebuild their experts). Gates: the variant changes
/// the audio, int8 + variant is no less intelligible than fp32 + variant
/// (Whisper WER on the speech evaluation set, 5-point margin), and switching
/// it off restores the int8 default vocoder's audio exactly.
///
/// Absolute WER is printed, not gated. On this hard set the default vocoder
/// is ~37 % and the variant >100 % even in fp32 (on
/// `claude/integrate-vocmoe`'s own tip too); on plain sentences it is ~6 %,
/// as when it was first scored. A real limitation of the variant: auto's
/// speech judge keeps it off.
#[test]
#[ignore = "needs kokoro-v1_0.pth, a voice, a Whisper checkpoint and the kokoro-v1 asset"]
fn vocoder_variant_after_int8() {
    let w = asr().expect("a Whisper checkpoint (MUMMU_WHISPER_DIR)");
    let mut model = mummu::init::tuning_first(|| Kokoro::load(&env("MUMMU_KOKORO_PTH"), &mummu::backend::cpu_device())).expect("load");
    let voice = read_voice(&env("MUMMU_KOKORO_VOICE")).expect("voice");
    let set = speech_set();
    let synth = |m: &Kokoro| -> Vec<Vec<f32>> {
        set.iter()
            .map(|(_, ids)| m.synth(ids, Kokoro::style_row(&voice, ids.len()), 1.0, None).expect("synth").pcm)
            .collect()
    };
    let wer = |clips: &[Vec<f32>]| -> SpeechScore {
        let v: Vec<SpeechScore> = clips
            .iter()
            .zip(&set)
            .map(|(c, (t, _))| speech_score(&w, c, c, SAMPLE_RATE, t).expect("score"))
            .collect();
        mean(&v)
    };
    model.set_vocoder_variant(false).expect("default vocoder");
    let s_fp_off = wer(&synth(&model));
    model.set_vocoder_variant(true).expect("variant on");
    let s_fp_on = wer(&synth(&model));
    println!(
        "fp32 default vocoder: WER {:.1} % CER {:.1} %; fp32 + variant: WER {:.1} % CER {:.1} %",
        s_fp_off.wer * 100.0,
        s_fp_off.cer * 100.0,
        s_fp_on.wer * 100.0,
        s_fp_on.cer * 100.0
    );
    // int8 everywhere it applies, calibrated on Kokoro's own sample — the
    // setting auto picks on a CPU — whatever this machine's cache says.
    model.set_vocoder_variant(false).expect("default vocoder");
    Tuner::<_, 3>(&mut model).quant_sites().into_iter().for_each(|(_, s)| s.begin_calibration());
    Tuner::<_, 3>(&mut model).run_sample().expect("calibration sample");
    let quantised = Tuner::<_, 3>(&mut model)
        .quant_sites()
        .into_iter()
        .map(|(_, s)| s.quantise(None).map(|()| s.calibration().is_some()))
        .collect::<Result<Vec<_>, _>>()
        .expect("quantise");
    assert!(quantised.iter().any(|&q| q), "no site quantised");
    let off = synth(&model);
    let s_off = wer(&off);
    model.set_vocoder_variant(true).expect("variant on");
    let on = synth(&model);
    let s_on = wer(&on);
    model.set_vocoder_variant(false).expect("variant off");
    let again = synth(&model);
    println!(
        "int8 default vocoder: WER {:.1} % CER {:.1} %; int8 + variant: WER {:.1} % CER {:.1} %",
        s_off.wer * 100.0,
        s_off.cer * 100.0,
        s_on.wer * 100.0,
        s_on.cer * 100.0
    );
    assert_ne!(on, off, "the variant changed nothing");
    assert!(
        s_on.wer <= s_fp_on.wer + 0.05,
        "int8 + variant WER {:.1} % vs fp32 + variant {:.1} %",
        s_on.wer * 100.0,
        s_fp_on.wer * 100.0
    );
    assert_eq!(again, off, "variant off did not restore the int8 default vocoder");
}
