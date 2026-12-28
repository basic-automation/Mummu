//! Group Whisper's neurons (encoder and decoder) into experts along spline paths:
//! `convert-whisper-split <checkpoint dir> <transcripts.json> <pcm dir> <out.bin> [cpu|cuda] [clips]`.
//! Traces the first `clips` clips (default: half); the rest stay for judging.
use mummu::convert::{Plan, split_traced, teacher::Act, whisper};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if a.get(5).is_some_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let m = whisper::Whisper::open(std::path::Path::new(&a[1]), &dev).unwrap();
    let clips = whisper::clips(std::path::Path::new(&a[2]), std::path::Path::new(&a[3])).unwrap();
    let n = a.get(6).map_or(clips.len() / 2, |v| v.parse().unwrap());
    let plan = Plan { angles: std::env::var("ANGLES").map_or(1.0, |v| v.parse().unwrap()), learn: std::env::var("LEARN").map_or(300, |v| v.parse().unwrap()), ..Plan::for_width(m.inter) };
    let t0 = std::time::Instant::now();
    let ad = m.on_autodiff();
    let t = whisper::trace(&m, Some(&ad), &clips[..n], plan.at);
    drop(ad);
    eprintln!("traced {} layers ({} encoder) x {} neurons, {} tokens fitted, {} held out, {:.0}s", t.layers, m.encoder_layers(), t.inter, t.fit_tokens, t.held_tokens, t0.elapsed().as_secs_f32());
    let g = split_traced(t, Act::Gelu, &plan, &dev);
    let bytes: Vec<u8> = g.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[4], bytes).unwrap();
    for (l, row) in g.iter().enumerate() {
        let mut w = vec![0usize; plan.experts];
        row.iter().filter(|&&e| e >= 0).for_each(|&e| w[e as usize] += 1);
        eprintln!("layer {l}: always on {}, experts {:?}", row.iter().filter(|&&e| e < 0).count(), w);
    }
}
