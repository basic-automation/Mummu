//! Kokoro-82M speed: `kokoro-bench PTH VOICE.f32 IDS.txt cpu|gpu|igpu [SPEED]`.
//!
//! `IDS.txt`: one sentence of phoneme ids per line (Tang's G2P output); the
//! first line is the warm-up, the rest are timed — the same protocol as Tang's
//! `kokoro_bench` (load, first-sentence latency, RTF = synth s / audio s).
//! Precision, int8 calibration and threads are Mummu's own choice
//! ([`Kokoro::load`] tunes once per machine and caches it).

use std::path::Path;
use std::time::Instant;

use mummu::models::kokoro::{Kokoro, SAMPLE_RATE, read_voice};

fn main() {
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
    } else {
        mummu::backend::cpu_device()
    };
    let mut model = Kokoro::load(Path::new(&a[1]), &device).expect("load");
    // `KOKORO_VOCODER=default|variant`: force the vocoder either way
    // (otherwise Mummu's own choice); the variant brings its cleanup chain.
    match std::env::var("KOKORO_VOCODER").as_deref() {
        Ok("variant") => model.set_vocoder_variant(true).expect("variant"),
        Ok("default") => model.set_vocoder_variant(false).expect("default"),
        _ => {}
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
    for (i, ids) in lines[1..].iter().enumerate() {
        let t = Instant::now();
        let mut first_chunk = None;
        let (s, tm) = match stream {
            Some(n) => model.synth_stream(
                ids,
                Kokoro::style_row(&voice, ids.len()),
                speed,
                Some(i as u64),
                n,
                |_| {
                    first_chunk.get_or_insert_with(|| t.elapsed().as_secs_f64());
                },
            ),
            None => model.synth_timed(
                ids,
                Kokoro::style_row(&voice, ids.len()),
                speed,
                Some(i as u64),
            ),
        }
        .expect("synth");
        let dt = t.elapsed().as_secs_f64();
        let secs = s.pcm.len() as f64 / f64::from(SAMPLE_RATE);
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
        if i == 0 {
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
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .map(|l| l["VmHWM:".len()..].trim().to_string())
        })
        .unwrap_or_else(|| "n/a".into())
}
