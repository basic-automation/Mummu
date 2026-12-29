//! How close is synthesised speech to a reference recording of the same text?
//! `speech-score REF_DIR RATE TEXTS.txt NAME=DIR...` (or `-` for no texts)
//!
//! Every directory holds `s{i}.pcm.f32` (mono `f32`, `RATE` Hz), one a
//! sentence. For each `DIR`, against `REF_DIR`: the log-spectral distance
//! ([`mummu::auto::log_spectral_distance`], dB) and the tests' speech
//! recognition check ([`mummu::eval::speech_score`]: WER and CER against
//! line `i` of `TEXTS`, else against what is heard in the reference; NLL of
//! the reference's transcript), as means over the sentences, and the
//! [`mummu::eval::speech_rise`] over the reference's own (≤ 1 passes): of
//! the means, the median sentence's, and the share of sentences over 1.
//! `SPEECH_SCORE_TSV=FILE` gets every sentence's scores as they are made.
//! Whoever synthesised it: two engines are judged by one ruler.

use std::io::Write as _;

use mummu::eval::{SpeechScore, asr, speech_rise, speech_score, transcribe};

fn pcm(dir: &str, i: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(format!("{dir}/s{i}.pcm.f32")).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// What one directory came to.
struct Total {
    mean: SpeechScore,
    /// Log-spectral distance, dB: mean and worst sentence.
    lsd: (f64, f64),
    /// Per-sentence rises, sorted.
    rises: Vec<f64>,
    /// How many sentences' lengths differ.
    lengths: usize,
}

fn score(w: &mummu::models::whisper::Whisper, of: &str, refs: &[(Vec<f32>, String)], rate: u32, tsv: &mut Option<std::fs::File>) -> Total {
    let n = refs.len().max(1) as f64;
    let mut m = SpeechScore { heard: String::new(), wer: 0.0, cer: 0.0, nll: 0.0 };
    let (mut lsd, mut rises, mut lengths) = ((0.0, 0.0f64), Vec::new(), 0);
    for (i, (base, text)) in refs.iter().enumerate() {
        let got = pcm(of, i).unwrap_or_else(|| panic!("{of}/s{i}.pcm.f32"));
        let s = speech_score(w, &got, base, rate, text).expect("score");
        // One runaway transcript can carry a mean: every sentence is kept.
        let own = speech_score(w, base, base, rate, text).expect("score");
        let (rise, db) = (speech_rise(&s, &own), mummu::auto::log_spectral_distance(&got, base, rate));
        if let Some(f) = tsv {
            writeln!(f, "{of}\t{i}\t{db:.3}\t{rise:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.4}\t{:.4}\t{text}\t{}\t{}", s.wer, own.wer, s.cer, own.cer, s.nll, own.nll, s.heard, own.heard).expect("SPEECH_SCORE_TSV");
        }
        rises.push(rise);
        (m.wer, m.cer, m.nll) = (m.wer + s.wer / n, m.cer + s.cer / n, m.nll + s.nll / n);
        lsd = (lsd.0 + db / n, lsd.1.max(db));
        lengths += usize::from(got.len() != base.len());
    }
    rises.sort_by(f64::total_cmp);
    Total { mean: m, lsd, rises, lengths }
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
            // No written text: WER/CER are then against what Whisper heard
            // in the reference, so a mistake made on both recordings is
            // invisible. Say so rather than let the numbers pose as
            // against the sentences.
            let t = texts.get(i).filter(|t| !t.trim().is_empty()).cloned().unwrap_or_else(|| {
                eprintln!("sentence {i}: no text line; scoring against the reference transcript (shared mistakes invisible)");
                transcribe(&w, &p, rate).expect("transcribe")
            });
            (p, t)
        })
        .collect();
    assert!(!refs.is_empty(), "no s0.pcm.f32 in {}", a[1]);
    let mut tsv = std::env::var("SPEECH_SCORE_TSV").ok().map(|p| std::fs::File::create(p).expect("SPEECH_SCORE_TSV"));
    if let Some(f) = &mut tsv {
        writeln!(f, "speech\tsentence\tdb\trise\twer\tref_wer\tcer\tref_cer\tnll\tref_nll\ttext\theard\tref_heard").expect("SPEECH_SCORE_TSV");
    }
    let base = score(&w, &a[1], &refs, rate, &mut None).mean;
    println!("| speech | spectral distance dB, mean | worst sentence | WER % | CER % | NLL | rise of the means (<= 1 passes) | median rise | sentences over 1 | lengths that differ |\n|---|---|---|---|---|---|---|---|---|---|");
    println!("| reference | 0.00 | 0.00 | {:.1} | {:.1} | {:.3} | 0.00 | 0.00 | 0 | 0 |", base.wer * 100.0, base.cer * 100.0, base.nll);
    for arg in &a[4..] {
        let (name, dir) = arg.split_once('=').expect("NAME=DIR");
        let Total { mean: s, lsd, rises, lengths } = score(&w, dir, &refs, rate, &mut tsv);
        let n = rises.len();
        let median = f64::midpoint(rises[(n - 1) / 2], rises[n / 2]);
        let over = rises.iter().filter(|r| **r > 1.0).count();
        println!("| {name} | {:.2} | {:.2} | {:.1} | {:.1} | {:.3} | {:.2} | {median:.2} | {over} of {n} | {lengths} |", lsd.0, lsd.1, s.wer * 100.0, s.cer * 100.0, s.nll, speech_rise(&s, &base));
    }
}
