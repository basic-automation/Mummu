//! Judge distilled LSTM students on speech: `lstm-judge PTH VOICE.f32
//! STUDENTS.safetensors [cpu|gpu] [only-name-substring]`.
//!
//! Synthesises the hard eval set ([`mummu::eval::speech_set`]) and auto's
//! calibration sample with the LSTMs and with the `DeltaNet` students
//! installed ([`mummu::nn::bidelta::install`]), and reports WER / CER /
//! forced NLL of each against the LSTM model's clip, the normalised
//! [`mummu::eval::speech_rise`] (≤ 1 passes), and synthesis time.

use std::path::Path;
use std::time::Instant;

use mummu::eval;
use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, read_voice};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 4, "usage: lstm-judge PTH VOICE.f32 STUDENTS.safetensors [cpu|gpu] [only]");
    // SAFETY: single-threaded, before other threads read the env.
    unsafe { std::env::set_var("MUMMU_AUTO", "off") };
    let dev = if a.get(4).map(String::as_str) == Some("gpu") { mummu::backend::gpu_device() } else { mummu::backend::cpu_device() };
    let model = Kokoro::load(Path::new(&a[1]), &dev).expect("load");
    let voice = read_voice(Path::new(&a[2])).expect("voice");
    let t = mummu::nn::bidelta::read_tensors(Path::new(&a[3])).expect("students");
    let only = a.get(5).cloned().unwrap_or_default();
    let lstms: Vec<_> = model.lstms().into_iter().filter(|(n, _)| n.contains(&only)).collect();
    eprintln!("students for: {:?}", lstms.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>());
    let w = eval::asr().expect("whisper (MUMMU_WHISPER / default dir)");
    let mut items: Vec<(String, Vec<u32>)> = eval::speech_set().into_iter().map(|(t, i)| (t.to_string(), i)).collect();
    let n_hard = items.len();
    for l in include_str!("../src/models/kokoro-sample-ids.txt").lines().take(4) {
        items.push((String::new(), l.split_whitespace().filter_map(|v| v.parse().ok()).collect()));
    }
    // Warm both paths (kernel compilation and autotune) before timing.
    {
        let style = Kokoro::style_row(&voice, items[0].1.len()).to_vec();
        for on in [false, true, false, true] {
            mummu::nn::bidelta::install(&lstms, on.then_some(&t), &dev).expect("install");
            model.synth(&items[0].1, &style, 1.0, None).expect("warm");
        }
    }
    // `MUMMU_JUDGE_EXTRA=file.tsv:N`: also judge the last N lines (held
    // out of training) of a phonemised text file.
    if let Ok(spec) = std::env::var("MUMMU_JUDGE_EXTRA") {
        let (path, n) = spec.rsplit_once(':').expect("file:N");
        let lines: Vec<String> = std::fs::read_to_string(path).expect("extra").lines().map(String::from).collect();
        for l in lines.iter().rev().take(n.parse().expect("N")) {
            let (t, i) = l.split_once('\t').expect("tsv");
            items.push((t.to_string(), i.split_whitespace().filter_map(|v| v.parse().ok()).collect()));
        }
    }
    let (mut tl, mut td) = (0.0f64, 0.0f64);
    let (mut sum_b, mut sum_s, mut worst, mut fails) = ([0.0f64; 3], [0.0f64; 3], 0.0f64, 0usize);
    let mut n = 0usize;
    for (i, (text, ids)) in items.iter().enumerate() {
        let style = Kokoro::style_row(&voice, ids.len()).to_vec();
        mummu::nn::bidelta::install(&lstms, None, &dev).expect("remove");
        let t0 = Instant::now();
        let base = model.synth(ids, &style, 1.0, None).expect("synth").pcm;
        tl += t0.elapsed().as_secs_f64();
        mummu::nn::bidelta::install(&lstms, Some(&t), &dev).expect("install");
        let t0 = Instant::now();
        let got = model.synth(ids, &style, 1.0, None).expect("synth").pcm;
        td += t0.elapsed().as_secs_f64();
        // Sample items: the LSTM clip's transcript is the reference text.
        let text = if text.is_empty() { eval::transcribe_windows(&w, &base, SAMPLE_RATE).expect("asr").replace('\n', " ") } else { text.clone() };
        let b = eval::speech_score(&w, &base, &base, SAMPLE_RATE, &text).expect("score");
        let s = eval::speech_score(&w, &got, &base, SAMPLE_RATE, &text).expect("score");
        let d = eval::speech_rise(&s, &b);
        worst = worst.max(d);
        fails += usize::from(d > 1.0);
        for (k, (x, y)) in [(b.wer, s.wer), (b.cer, s.cer), (b.nll, s.nll)].into_iter().enumerate() {
            sum_b[k] += x;
            sum_s[k] += y;
        }
        n += 1;
        println!(
            "{}{i}\tWER {:.3}->{:.3}\tCER {:.3}->{:.3}\tNLL {:.3}->{:.3}\tdist {d:.2}\t{:?} | {:?}",
            if i < n_hard { "hard" } else if i < n_hard + 4 { "sample" } else { "heldout" },
            b.wer, s.wer, b.cer, s.cer, b.nll, s.nll, b.heard, s.heard
        );
    }
    let m = |v: [f64; 3]| v.map(|x| x / n as f64);
    let (mb, ms) = (m(sum_b), m(sum_s));
    println!(
        "MEAN WER {:.3}->{:.3} CER {:.3}->{:.3} NLL {:.3}->{:.3}; worst dist {worst:.2}; {fails}/{n} items over the limit",
        mb[0], ms[0], mb[1], ms[1], mb[2], ms[2]
    );
    println!("synth time: LSTM {tl:.2}s, DeltaNet {td:.2}s ({:.2}x)", tl / td);
}
