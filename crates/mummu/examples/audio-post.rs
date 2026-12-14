//! The audio output stage on a WAV: `audio-post IN.wav OUT.wav [clean|level]
//! [CHUNK]` (16-bit mono). Without `CHUNK` the whole clip
//! ([`post::process`]); with it, a stream of `CHUNK`-sample pushes
//! ([`post::Post`]). Prints the cost in ms per second of audio.

use std::time::Instant;

use mummu::audio::post;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: audio-post IN.wav OUT.wav [clean|level] [CHUNK]");
    let b = std::fs::read(&a[1]).expect("read");
    let rate = u32::from_le_bytes(b[24..28].try_into().expect("rate"));
    let at = b.windows(4).position(|w| w == b"data").expect("data chunk") + 8;
    let x: Vec<f32> = b[at..].chunks_exact(2).map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0).collect();
    let cfg = if a.get(3).map(String::as_str) == Some("level") { post::Config::level() } else { post::Config::clean() };
    let chunk: Option<usize> = a.get(4).map(|c| c.parse().expect("chunk"));
    let run = || match chunk {
        None => post::process(&cfg, &x, rate),
        Some(n) => {
            let mut p = post::Post::new(&cfg, rate);
            let mut y = Vec::with_capacity(x.len());
            for c in x.chunks(n) {
                p.push(c, &mut y);
            }
            p.finish(&mut y);
            y
        }
    };
    let mut y = run(); // warm
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        y = run();
        best = best.min(t.elapsed().as_secs_f64());
    }
    let secs = x.len() as f64 / f64::from(rate);
    println!("{:.2} ms per second of audio ({secs:.2} s clip, best of 5)", best * 1e3 / secs);
    let n = u32::try_from(y.len() * 2).expect("size");
    let mut o = Vec::with_capacity(44 + y.len() * 2);
    o.extend_from_slice(b"RIFF");
    o.extend_from_slice(&(36 + n).to_le_bytes());
    o.extend_from_slice(b"WAVEfmt ");
    for v in [16u32] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    for v in [1u16, 1] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    o.extend_from_slice(&rate.to_le_bytes());
    o.extend_from_slice(&(rate * 2).to_le_bytes());
    for v in [2u16, 16] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    o.extend_from_slice(b"data");
    o.extend_from_slice(&n.to_le_bytes());
    for v in &y {
        o.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(&a[2], o).expect("write");
}
