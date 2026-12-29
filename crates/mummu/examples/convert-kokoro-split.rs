//! Group Kokoro's neurons (ALBERT feed-forward, convs, LSTMs) into experts
//! along spline paths: `convert-kokoro-split <out.bin> [cpu|cuda]`.
//!
//! Writes the groups as i32 (each traced site's row, concatenated; -1 =
//! always on) and `<out.bin>.json` with the sites' names and widths.
//! Sentences: the golden set (`ids.txt`, text from Whisper's transcript of
//! the reference audio), Kokoro's tuning sample, the speech eval set and
//! `KOKORO_TEXT` (`text\tids` lines from `tools/kokoro-g2p`: LibriSpeech
//! transcripts and MMLU/ARC question stems, phonemized by Tang's front end).
//! Env: `KOKORO_PTH`, `KOKORO_VOICE`, `KOKORO_GOLDEN`, `KOKORO_TEXT`,
//! `WHISPER` (checkpoint dir), `LIMIT` (sentences), `AT` (columns a sentence,
//! 128), `ANGLES`, `LEARN`, `NOGRAD`.
use std::path::{Path, PathBuf};

use burn::tensor::{Tensor, TensorData};
use mummu::convert::kokoro::{Kokoro, MelFront, Sentence, trace};
use mummu::convert::{Plan, split_traced, whisper::Whisper};

const K: &str = "/home/physics515/Projects/mummu-scratch-keep";

fn env(k: &str, d: &str) -> PathBuf {
    std::env::var_os(k).map_or_else(|| PathBuf::from(d), PathBuf::from)
}

fn read(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn ids(line: &str) -> Vec<i32> {
    line.split_whitespace().map(|t| t.parse().unwrap()).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(2).is_some_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let out = PathBuf::from(&a[1]);
    let m = Kokoro::open(&env("KOKORO_PTH", &format!("{K}/ref/hf/kokoro-v1_0.pth")), &dev).unwrap();
    let voice = read(&env("KOKORO_VOICE", &format!("{K}/ref/hf/voices/af_heart.f32")));
    let golden = env("KOKORO_GOLDEN", &format!("{K}/golden"));
    let w = Whisper::open(&env("WHISPER", "/home/physics515/Projects/whisper-tiny.en"), &dev).unwrap();

    // The differentiable front end against the host's log-mel.
    let pcm = read(&golden.join("s0.pcm.f32"));
    let front = MelFront::new(w.config.num_mel_bins, &dev);
    let x16 = front.resample(Tensor::<1>::from_data(TensorData::new(pcm.clone(), [pcm.len()]), &dev));
    let host16 = mummu::convert::util::host(x16.clone());
    let want = mummu::audio::mel::log_mel(&host16, &mummu::audio::mel::mel_filters(w.config.num_mel_bins), w.config.num_mel_bins);
    let got = mummu::convert::util::host(front.log_mel(x16));
    let d = got.iter().zip(&want).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
    eprintln!("log-mel (tensor) vs crate::audio::mel::log_mel: max |d| {d:.2e} over {} values", want.len());

    // Sentences.
    let mut sentences = Vec::new();
    for (i, line) in std::fs::read_to_string(golden.join("ids.txt")).unwrap().lines().enumerate() {
        let pcm = read(&golden.join(format!("s{i}.pcm.f32")));
        let text = w.transcribe(&mummu::audio::mel::resample(&pcm, 24_000, 16_000), &mut ());
        eprintln!("golden s{i}: {text}");
        sentences.push(Sentence { ids: ids(line), text });
    }
    for (line, text) in include_str!("../src/models/kokoro-sample-ids.txt").lines().zip(mummu::models::kokoro::SAMPLE_TEXT) {
        sentences.push(Sentence { ids: ids(line), text: text.to_string() });
    }
    for l in include_str!("../src/eval-speech.tsv").lines() {
        if let Some((text, line)) = l.split_once('\t') {
            sentences.push(Sentence { ids: ids(line), text: text.to_string() });
        }
    }
    let more = env("KOKORO_TEXT", &format!("{K}/scratch/kokoro-g2p/sentences.tsv"));
    if more.as_os_str() != "none" {
        for l in std::fs::read_to_string(&more).unwrap_or_else(|e| panic!("{}: {e}", more.display())).lines() {
            if let Some((text, line)) = l.split_once('\t') {
                sentences.push(Sentence { ids: ids(line), text: text.to_string() });
            }
        }
    }
    if let Ok(n) = std::env::var("LIMIT") {
        sentences.truncate(n.parse().unwrap());
    }
    eprintln!("{} sentences, every fourth held out", sentences.len());

    let sites = m.sites();
    let traced = m.traced_sites();
    let widest = traced.iter().map(|&s| sites[s].units).max().unwrap();
    let plan = Plan { angles: std::env::var("ANGLES").map_or(1.0, |v| v.parse().unwrap()), learn: std::env::var("LEARN").map_or(300, |v| v.parse().unwrap()), at: std::env::var("AT").map_or(128, |v| v.parse().unwrap()), ..Plan::for_width(widest) };
    let t0 = std::time::Instant::now();
    let grads = std::env::var_os("NOGRAD").is_none();
    let (ad, wad) = if grads { (Some(m.on_autodiff()), Some(w.on_autodiff())) } else { (None, None) };
    let t = trace(&m, ad.as_ref(), wad.as_ref(), &sentences, &voice, plan.at, plan.seed + 1);
    drop((ad, wad));
    eprintln!("traced {} layers x up to {} neurons ({} in all), {} tokens fitted, {} held out, {:.0}s", t.layers, t.inter, t.total(), t.fit_tokens, t.held_tokens, t0.elapsed().as_secs_f32());
    let g = split_traced(t, m.layer_acts(), &plan, &dev);
    let bytes: Vec<u8> = g.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, bytes).unwrap();
    let side = serde_json::json!({
        "experts": plan.experts,
        "units": traced.iter().map(|&s| sites[s].units).collect::<Vec<_>>(),
        "sites": traced.iter().map(|&s| sites[s].name.clone()).collect::<Vec<_>>(),
    });
    std::fs::write(out.with_extension("bin.json"), serde_json::to_string_pretty(&side).unwrap()).unwrap();
    for (l, row) in g.iter().enumerate() {
        let mut e = vec![0usize; plan.experts];
        row.iter().filter(|&&x| x >= 0).for_each(|&x| e[x as usize] += 1);
        eprintln!("layer {l} {}: always on {}, experts {:?}", sites[traced[l]].name, row.iter().filter(|&&x| x < 0).count(), e);
    }
}
