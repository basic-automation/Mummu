//! Kokoro-82M speed: `kokoro-bench PTH VOICE.f32 IDS.txt cpu|gpu|cuda|igpu [SPEED]`.
//!
//! `IDS.txt`: one sentence of phoneme ids per line (Tang's G2P output); the
//! first line is the warm-up, the rest are timed — the same protocol as Tang's
//! `kokoro_bench` (load, first-sentence latency, RTF = synth s / audio s).
//! Precision, int8 calibration and threads are Mummu's own choice
//! (tuned once per machine, before the first run, and cached).
//!
//! Every sentence is timed `KOKORO_REPS` times (default 1), round by round.
//! The last line, `TTS_JSON {...}`, has the fields `bench/llama-tts-bench.cpp`
//! prints for llama.cpp on the same `IDS.txt`; `secs[0]` is the first time the
//! process meets that length. `KOKORO_RAW=1` leaves the output stage out and
//! `KOKORO_PCM_DIR=dir` saves `s{i}.pcm.f32`, for comparing samples;
//! `KOKORO_APP=n`: as an app starts it, see [`app`].
//! `KOKORO_SEED=n` fixes the noise (default: the sentence's number).

use std::path::Path;
use std::time::Instant;

use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, read_voice};

fn main() {
    // `KOKORO_KNOWN=tunes.json`: as an app that ships one (`known-tunes card`).
    if let Some(p) = std::env::var_os("KOKORO_KNOWN") {
        let t = std::time::Instant::now();
        let taken = mummu::known::import_with_kernels(&std::fs::read_to_string(p).expect("known tunes")).expect("known tunes");
        println!("known tunes taken: {taken:?} in {:.2} s", t.elapsed().as_secs_f64());
    }
    let a: Vec<String> = std::env::args().collect();
    assert!(
        a.len() >= 5,
        "usage: kokoro-bench PTH VOICE.f32 IDS.txt cpu|gpu|igpu [SPEED]"
    );
    let speed: f32 = a.get(5).map_or(1.0, |s| s.parse().expect("speed"));
    let lines: Vec<Vec<u32>> = std::fs::read_to_string(&a[3])
        .expect("ids")
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|t| t.parse().expect("id"))
                .collect()
        })
        .collect();
    let t0 = Instant::now();
    let device = if a[4] == "gpu" {
        mummu::backend::gpu_device()
    } else if a[4] == "igpu" {
        mummu::backend::integrated_gpu_device()
    } else if a[4] == "cuda" {
        #[cfg(feature = "cuda")]
        let d = mummu::backend::cuda_device();
        #[cfg(not(feature = "cuda"))]
        let d = panic!("built without the cuda feature");
        d
    } else {
        mummu::backend::cpu_device()
    };
    if let Some(limit) = std::env::var("KOKORO_APP").ok().map(|v| v.parse().expect("KOKORO_APP")) {
        app(&a, &lines, speed, &device, t0, limit);
        return;
    }
    let mut model = mummu::init::tuning_first(|| Kokoro::load(Path::new(&a[1]), &device)).expect("load");
    // `KOKORO_VOCODER=default|variant`: force the vocoder either way
    // (otherwise Mummu's own choice); the variant brings its cleanup chain.
    match std::env::var("KOKORO_VOCODER").as_deref() {
        Ok("variant") => model.set_vocoder_variant(true).expect("variant"),
        Ok("default") => model.set_vocoder_variant(false).expect("default"),
        _ => {}
    }
    if std::env::var_os("KOKORO_RAW").is_some() {
        model.set_post_processing(false);
    }
    let model = model;
    let voice = read_voice(Path::new(&a[2])).expect("voice");
    let load = t0.elapsed().as_secs_f64();
    let t = Instant::now();
    let _ = model
        .synth(
            &lines[0],
            Kokoro::style_row(&voice, lines[0].len()),
            speed,
            Some(0),
        )
        .expect("warm-up");
    let warm = t.elapsed().as_secs_f64();
    if let Some(n) = std::env::var("KOKORO_PIPELINE").ok().and_then(|v| v.parse().ok()) {
        pipeline(&model, &voice, &lines[1..], speed, n, load, warm);
        return;
    }
    let (mut synth, mut audio, mut first, mut first_audio) = (0.0, 0.0, 0.0, 0.0);
    // `KOKORO_STREAM=N`: stream the vocoder, first window N steps.
    let stream: Option<usize> = std::env::var("KOKORO_STREAM").ok().map(|v| v.parse().expect("KOKORO_STREAM"));
    let reps: usize = std::env::var("KOKORO_REPS").ok().map_or(1, |v| v.parse().expect("KOKORO_REPS"));
    let seed: Option<u64> = std::env::var("KOKORO_SEED").ok().map(|v| v.parse().expect("KOKORO_SEED"));
    let mut rows = vec![Row::default(); lines.len() - 1];
    for (rep, (i, ids)) in (0..reps).flat_map(|r| lines[1..].iter().enumerate().map(move |l| (r, l))) {
        let noise = Some(seed.unwrap_or(i as u64));
        let t = Instant::now();
        let mut first_chunk = None;
        let (s, tm) = match stream {
            Some(n) => model.synth_stream(
                ids,
                Kokoro::style_row(&voice, ids.len()),
                speed,
                noise,
                n,
                |_| {
                    first_chunk.get_or_insert_with(|| t.elapsed().as_secs_f64());
                },
            ),
            None => model.synth_timed(
                ids,
                Kokoro::style_row(&voice, ids.len()),
                speed,
                noise,
            ),
        }
        .expect("synth");
        let dt = t.elapsed().as_secs_f64();
        let secs = s.pcm.len() as f64 / f64::from(SAMPLE_RATE);
        if rep == 0 && let Some(d) = std::env::var_os("KOKORO_PCM_DIR") {
            let bytes: Vec<u8> = s.pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(Path::new(&d).join(format!("s{i}.pcm.f32")), bytes).expect("write pcm");
        }
        let row = &mut rows[i];
        (row.tokens, row.audio_s) = (ids.len(), secs);
        row.secs.push(dt);
        row.first_audio_s.push(first_chunk.unwrap_or(dt));
        row.stages.push([tm.durations, tm.prosody, tm.vocoder]);
        // `KOKORO_WAV_DIR=dir`: save each sentence as `dir/s{i}.wav`.
        if let Some(d) = std::env::var_os("KOKORO_WAV_DIR") {
            write_wav(&Path::new(&d).join(format!("s{i}.wav")), &s.pcm);
        }
        println!(
            "  sentence {i}: {} tokens, {secs:.2}s audio in {dt:.2}s (durations {:.2}s, prosody+decoder {:.2}s, vocoder {:.2}s)",
            ids.len(),
            tm.durations,
            tm.prosody,
            tm.vocoder
        );
        if i == 0 && rep == 0 {
            first = dt;
            first_audio = first_chunk.unwrap_or(dt);
        }
        synth += dt;
        audio += secs;
    }
    println!(
        "mummu {} {} speed {speed}: load {load:.2}s warm-up {warm:.2}s first {first:.2}s first-audio {first_audio:.2}s RTF {:.2} ({audio:.1}s audio) peak-rss {} loadavg {}",
        a[4],
        if model.vocoder_variant() { "variant" } else { "default" },
        synth / audio,
        peak_rss(),
        std::fs::read_to_string("/proc/loadavg").ok().and_then(|l| l.split_whitespace().next().map(str::to_string)).unwrap_or_default()
    );
    // `rest`: what is still held once the last answer is out.
    let mib = |key| status(key).split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).map(|k| k / 1024);
    let (rss, rest) = (mib("VmHWM:"), mib("VmRSS:"));
    println!(
        "TTS_JSON {}",
        serde_json::json!({
            "engine": "mummu", "device": a[4], "vocoder": if model.vocoder_variant() { "variant" } else { "default" },
            "load_s": load, "warm_s": warm, "peak_rss_mib": rss, "rest_rss_mib": rest, "sentences": rows,
        })
    );
}

/// One sentence of the `TTS_JSON` line; a value per round.
#[derive(Default, Clone, serde::Serialize)]
struct Row {
    tokens: usize,
    audio_s: f64,
    secs: Vec<f64>,
    first_audio_s: Vec<f64>,
    /// Durations, prosody + decoder, vocoder.
    stages: Vec<[f64; 3]>,
}

/// `KOKORO_APP=n`: an app's launch. The load does not wait for a tune: a
/// model with nothing known speaks on safe settings while the tune runs
/// behind it. The second and third line are spoken at once, then the tune
/// has `n` seconds to end, then both are spoken again. Memory at each point;
/// `most` is the most resident and swapped memory seen together, every 50 ms
/// (a phone swaps, which the peak of the resident part hides).
fn app(a: &[String], lines: &[Vec<u32>], speed: f32, device: &burn::tensor::Device, t0: Instant, limit: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static MOST: AtomicU64 = AtomicU64::new(0);
    let kib = |key| status(key).split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let look = move || {
        MOST.fetch_max(kib("VmRSS:") + kib("VmSwap:"), Relaxed);
    };
    std::thread::spawn(move || {
        loop {
            look();
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });
    let at = |what: &str, tuned: bool, more: serde_json::Value| {
        look();
        println!(
            "APP_JSON {}",
            serde_json::json!({
                "at": what, "s": t0.elapsed().as_secs_f64(), "tuned": tuned, "peak_mib": kib("VmHWM:") / 1024,
                "now_mib": kib("VmRSS:") / 1024, "swap_mib": kib("VmSwap:") / 1024, "most_mib": MOST.load(Relaxed) / 1024, "more": more,
            })
        );
    };
    let mut model = Kokoro::load(Path::new(&a[1]), device).expect("load");
    let voice = read_voice(Path::new(&a[2])).expect("voice");
    at("loaded", model.is_tuned(), serde_json::Value::Null);
    let speak = |m: &Kokoro, what: &str| {
        for (i, ids) in lines[1..].iter().take(2).enumerate() {
            let t = Instant::now();
            let s = m.synth(ids, Kokoro::style_row(&voice, ids.len()), speed, Some(i as u64)).expect("synth");
            let more = serde_json::json!({ "took_s": t.elapsed().as_secs_f64(), "audio_s": s.pcm.len() as f64 / f64::from(SAMPLE_RATE) });
            at(&format!("{what} {}", i + 1), m.is_tuned(), more);
        }
    };
    speak(&model, "sentence");
    let t = Instant::now();
    while !model.is_tuned() && t.elapsed().as_secs() < limit {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let _ = model.poll_tune().expect("tune");
    }
    at("tune over or time up", model.is_tuned(), serde_json::Value::Null);
    speak(&model, "again");
    std::thread::sleep(std::time::Duration::from_secs(5));
    at("at rest", model.is_tuned(), serde_json::Value::Null);
    // Not through the tune's thread, which may still run.
    std::process::exit(0);
}

/// `KOKORO_PIPELINE=N`: sentence i+1's front end runs on an N-thread pool
/// pinned to the slow cores while sentence i is vocoded on the main pool.
/// RTF here is wall time over audio for the whole list.
fn pipeline(model: &Kokoro, voice: &[f32], lines: &[Vec<u32>], speed: f32, n: usize, load: f64, warm: f64) {
    let pool = mummu::backend::slow_pool(n).expect("slow pool");
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let t = Instant::now();
    let (mut audio, mut first) = (0.0, 0.0);
    std::thread::scope(|sc| {
        let pool = &pool;
        sc.spawn(move || {
            for ids in lines {
                let p = pool
                    .install(|| model.prepare(ids, Kokoro::style_row(voice, ids.len()), speed))
                    .expect("prepare");
                tx.send(p).expect("send");
            }
        });
        for (i, p) in rx.iter().enumerate() {
            let s = model.vocode(p, Some(i as u64)).expect("vocode");
            let secs = s.pcm.len() as f64 / f64::from(SAMPLE_RATE);
            println!("  sentence {i}: {secs:.2}s audio done at {:.2}s", t.elapsed().as_secs_f64());
            if i == 0 {
                first = t.elapsed().as_secs_f64();
            }
            audio += secs;
        }
    });
    let wall = t.elapsed().as_secs_f64();
    println!(
        "mummu pipelined({n} slow threads) speed {speed}: load {load:.2}s warm-up {warm:.2}s first {first:.2}s RTF {:.2} ({audio:.1}s audio) peak-rss {}",
        wall / audio,
        peak_rss()
    );
}

/// 16-bit PCM mono WAV.
fn write_wav(p: &Path, pcm: &[f32]) {
    let n = pcm.len() as u32 * 2;
    let mut b = Vec::with_capacity(44 + n as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + n).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    b.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&n.to_le_bytes());
    for v in pcm {
        b.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(p, b).expect("write wav");
}

/// Peak resident memory (`VmHWM`), where `/proc` has it.
fn peak_rss() -> String {
    status("VmHWM:")
}

/// A line of `/proc/self/status`.
fn status(key: &str) -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(key))
                .map(|l| l[key.len()..].trim().to_string())
        })
        .unwrap_or_else(|| "n/a".into())
}
