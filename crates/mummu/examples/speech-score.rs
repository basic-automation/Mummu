//! How close is synthesised speech to a reference recording of the same text?
//! `speech-score REF_DIR RATE TEXTS.txt NAME=DIR...` (or `-` for no texts)
//!
//! Every directory holds `s{i}.pcm.f32` (mono `f32`, `RATE` Hz), one a
//! sentence. For each `DIR`, against `REF_DIR`: the log-spectral distance
//! ([`mummu::auto::log_spectral_distance`], dB) and the tests' speech
//! recognition check ([`mummu::eval::speech_score`]: WER and CER against
//! line `i` of `TEXTS`, else against what is heard in the reference; NLL of
//! the reference's transcript), as means over the sentences, and the
//! [`mummu::eval::speech_rise`] over the reference's own (≤ 1 passes).
//! Whoever synthesised it: two engines are judged by one ruler.

use mummu::eval::{SpeechScore, asr, speech_rise, speech_score, transcribe};

fn pcm(dir: &str, i: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(format!("{dir}/s{i}.pcm.f32")).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Mean score, mean log-spectral distance, how many sentences' lengths differ.
fn score(w: &mummu::models::whisper::Whisper, of: &str, refs: &[(Vec<f32>, String)], rate: u32) -> (SpeechScore, f64, usize) {
    let n = refs.len().max(1) as f64;
    let mut m = SpeechScore { heard: String::new(), wer: 0.0, cer: 0.0, nll: 0.0 };
    let (mut lsd, mut lengths) = (0.0, 0);
    for (i, (base, text)) in refs.iter().enumerate() {
        let got = pcm(of, i).unwrap_or_else(|| panic!("{of}/s{i}.pcm.f32"));
        let s = speech_score(w, &got, base, rate, text).expect("score");
        // One runaway transcript can carry a mean of 40: say which.
        let own = speech_score(w, base, base, rate, text).expect("score");
        if (s.wer - own.wer).abs() > 0.1 {
            eprintln!("{of} s{i}: WER {:.0} % (reference {:.0} %) NLL {:.3} ({:.3})\n    text: {text}\n    here: {}\n    ref:  {}", s.wer * 100.0, own.wer * 100.0, s.nll, own.nll, s.heard, own.heard);
        }
        (m.wer, m.cer, m.nll) = (m.wer + s.wer / n, m.cer + s.cer / n, m.nll + s.nll / n);
        lsd += mummu::auto::log_spectral_distance(&got, base, rate) / n;
        lengths += usize::from(got.len() != base.len());
    }
    (m, lsd, lengths)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 5, "usage: speech-score REF_DIR RATE TEXTS.txt|- NAME=DIR...");
    let rate: u32 = a[2].parse().expect("rate");
    let w = asr().expect("a Whisper checkpoint (MUMMU_WHISPER_DIR)");
    let texts: Vec<String> = std::fs::read_to_string(&a[3]).unwrap_or_default().lines().map(str::to_string).collect();
    let refs: Vec<(Vec<f32>, String)> = (0..)
        .map_while(|i| pcm(&a[1], i).map(|p| (i, p)))
        .map(|(i, p)| {
            let t = texts.get(i).cloned().unwrap_or_else(|| transcribe(&w, &p, rate).expect("transcribe"));
            (p, t)
        })
        .collect();
    assert!(!refs.is_empty(), "no s0.pcm.f32 in {}", a[1]);
    let (base, ..) = score(&w, &a[1], &refs, rate);
    println!("| speech | log-spectral distance dB | WER % | CER % | NLL | rise (<= 1 passes) | lengths that differ |\n|---|---|---|---|---|---|---|");
    println!("| reference | 0.00 | {:.1} | {:.1} | {:.3} | 0.00 | 0 |", base.wer * 100.0, base.cer * 100.0, base.nll);
    for arg in &a[4..] {
        let (name, dir) = arg.split_once('=').expect("NAME=DIR");
        let (s, lsd, lengths) = score(&w, dir, &refs, rate);
        println!("| {name} | {lsd:.2} | {:.1} | {:.1} | {:.3} | {:.2} | {lengths} |", s.wer * 100.0, s.cer * 100.0, s.nll, speech_rise(&s, &base));
    }
}
