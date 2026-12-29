//! Native k-quant multi-row cost: time of `y = x · Wᵀ` for 1..=8 rows on
//! random blocks of each kind, as a multiple of the 1-row time, threaded
//! (the production path) and on one thread (pure kernel cost).
//!
//! `cargo run --release -p mummu --example kquant-rows -- [out] [in] [scalar]`
//! (`scalar`: the scalar reference kernel instead of the SIMD one)

use std::time::Instant;

use mummu::nn::kquant::{KQuantWeight, Kind};

fn blocks(kind: Kind, out: usize, inp: usize, seed: &mut u64) -> Vec<u8> {
    let n = out * inp / kind.block() * kind.block_bytes();
    let mut b = vec![0u8; n];
    for v in &mut b {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = (*seed >> 33) as u8;
    }
    // Sane f16 scales: every block's d (and dmin) small and positive.
    let bb = kind.block_bytes();
    for blk in b.chunks_exact_mut(bb) {
        let h = half::f16::from_f32(0.01).to_bits().to_le_bytes();
        match kind {
            Kind::Q4K | Kind::Q5K => {
                blk[0..2].copy_from_slice(&h);
                blk[2..4].copy_from_slice(&h);
            }
            Kind::Q6K => blk[208..210].copy_from_slice(&h),
            Kind::Q80 | Kind::Q40 | Kind::Q50 => blk[0..2].copy_from_slice(&h),
        }
    }
    b
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let inp: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    mummu::nn::kquant::force_scalar(args.get(3).is_some_and(|s| s == "scalar"));
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    let mut seed = 7u64;
    println!("load {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50] {
        // Enough distinct weights (> 512 MB) that every pass streams from
        // DRAM, as a real decode does, instead of the L3.
        let one_w = out * inp / kind.block() * kind.block_bytes();
        let copies = (512 << 20) / one_w + 1;
        let ws: Vec<KQuantWeight> = (0..copies).map(|_| KQuantWeight::new(kind, out, inp, blocks(kind, out, inp, &mut seed)).expect("weight")).collect();
        let x: Vec<f32> = (0..8 * inp).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        for (label, threaded) in [("threads", true), ("1 thread", false)] {
            let reps = if threaded { 6 } else { 2 };
            let mut best = [f64::INFINITY; 9];
            // Interleaved: every row count each rep, min over reps.
            for _ in 0..reps {
                for m in 1..=8 {
                    let n = if threaded { ws.len() } else { ws.len().min(24) };
                    let t = Instant::now();
                    for w in &ws[..n] {
                        let y = if threaded { w.matmul(&x[..m * inp], m) } else { one.install(|| w.matmul(&x[..m * inp], m)) };
                        std::hint::black_box(y);
                    }
                    best[m] = best[m].min(t.elapsed().as_secs_f64() / n as f64);
                }
            }
            let gb = ws[0].bytes() as f64 / best[1] / 1e9;
            print!("{kind:?} {out}x{inp} {label:8}: 1 row {:7.3} ms ({gb:5.1} GB/s) |", best[1] * 1e3);
            for m in 2..=8 {
                print!(" {m}:{:.2}", best[m] / best[1]);
            }
            println!();
        }
    }
}
