//! Native k-quant GEMV bandwidth by thread count: one decode FFN's three
//! projections (`gate`/`up` Q4_K `[ff, d]`, `down` Q6_K `[d, ff]`) on
//! random blocks, timed warm on rayon pools of 1..=all threads.
//!
//! `cargo run --release -p mummu --example kq-threads -- [d] [ff] [reps] [layers]`
//! (`layers` distinct FFNs run in turn: enough of them to leave the cache
//! measures DRAM-bound decode)
use std::time::Instant;

use mummu::nn::kquant::{KQuantWeight, Kind};

fn blocks(kind: Kind, out: usize, inp: usize, seed: &mut u64) -> Vec<u8> {
    let n = out * inp / kind.block() * kind.block_bytes();
    let mut b = vec![0u8; n];
    for v in &mut b {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = (*seed >> 33) as u8;
    }
    let bb = kind.block_bytes();
    let h = half::f16::from_f32(0.01).to_bits().to_le_bytes();
    for blk in b.chunks_exact_mut(bb) {
        match kind {
            Kind::Q4K | Kind::Q5K => {
                blk[0..2].copy_from_slice(&h);
                blk[2..4].copy_from_slice(&h);
            }
            Kind::Q6K => blk[208..210].copy_from_slice(&h),
            Kind::Q80 | Kind::Q40 | Kind::Q50 => blk[0..2].copy_from_slice(&h),
            Kind::Mxfp4 => blk[0] = 120,
        }
    }
    b
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(1536);
    let ff: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(8960);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let layers: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut seed = 7u64;
    let ffns: Vec<_> = (0..layers)
        .map(|_| {
            (
                KQuantWeight::new(Kind::Q4K, ff, d, blocks(Kind::Q4K, ff, d, &mut seed)).unwrap(),
                KQuantWeight::new(Kind::Q4K, ff, d, blocks(Kind::Q4K, ff, d, &mut seed)).unwrap(),
                KQuantWeight::new(Kind::Q6K, d, ff, blocks(Kind::Q6K, d, ff, &mut seed)).unwrap(),
            )
        })
        .collect();
    let bytes = ffns.iter().map(|(g, u, dn)| g.bytes() + u.bytes() + dn.bytes()).sum::<usize>() as f64;
    let x: Vec<f32> = (0..d).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
    let h: Vec<f32> = (0..ff).map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.01).collect();
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut ts: Vec<usize> = [1, 2, 4, 6, 8, 12, 16, 24, 32].into_iter().filter(|&t| t <= all).collect();
    if !ts.contains(&all) {
        ts.push(all);
    }
    for t in ts {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        let mut best = f64::MAX;
        pool.install(|| {
            for r in 0..reps + 10 {
                let s = Instant::now();
                for (g, u, dn) in &ffns {
                    let _ = std::hint::black_box(g.matmul(&x, 1));
                    let _ = std::hint::black_box(u.matmul(&x, 1));
                    let _ = std::hint::black_box(dn.matmul(&h, 1));
                }
                let e = s.elapsed().as_secs_f64();
                if r >= 10 {
                    best = best.min(e);
                }
            }
        });
        println!("threads {t:2}: {layers} ffn {:.0} us  {:.1} GB/s", best * 1e6, bytes / best / 1e9);
    }
}
