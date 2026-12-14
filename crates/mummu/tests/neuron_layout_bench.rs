//! Go/no-go microbench for the neuron-contiguous `down` layout
//! (`nn::neuron_layout`): Qwen2.5-1.5B `down` shape (`[1536, 8960]`,
//! Q4_K), 28 layers so the set exceeds L3. Row-major native GEMV (dense)
//! vs the column-unit gather at 100/75/50/25% random neuron keep.
//! `cargo test --release -p mummu --test neuron_layout_bench -- --ignored --nocapture`

use mummu::nn::kquant::{KQuantWeight, Kind};
use mummu::nn::neuron_layout::ColMat;
use std::time::Instant;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

fn q4k(out: usize, inp: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let n = out * inp / 256;
    let mut b = Vec::with_capacity(n * 144);
    for _ in 0..n {
        let mut blk: Vec<u8> = (0..144).map(|_| lcg(&mut s) as u8).collect();
        blk[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        blk[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
        b.extend(blk);
    }
    b
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "timing"]
fn down_layout_go_no_go() {
    let (hidden, inter, layers, reps) = (1536, 8960, 28, 31);
    let ws: Vec<KQuantWeight> = (0..layers).map(|l| KQuantWeight::new(Kind::Q4K, hidden, inter, q4k(hidden, inter, l as u64 + 1)).unwrap()).collect();
    let cs: Vec<ColMat> = ws.iter().map(|w| ColMat::from_in_out(&w.dequantize_in_out(), inter, hidden).unwrap()).collect();
    println!("bytes/layer native {} col {}", ws[0].bytes(), cs[0].bytes());
    let mut s = 9u64;
    let x: Vec<f32> = (0..inter).map(|_| (lcg(&mut s) % 1000) as f32 / 500.0 - 1.0).collect();
    for threads in [1usize, 0] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let mut dense = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                for w in &ws {
                    std::hint::black_box(w.matmul(&x, 1));
                }
                dense.push(t.elapsed().as_secs_f64());
            }
            let d = median(dense);
            let mut line = format!("threads {:>2}: dense {:.3} ms/tok", rayon::current_num_threads(), d * 1e3);
            for keep in [1.0f32, 0.75, 0.5, 0.25] {
                let mut s = 17u64;
                let kept: Vec<u32> = (0..inter as u32).filter(|_| (lcg(&mut s) % 10000) as f32 / 10000.0 < keep).collect();
                let mut ts = Vec::new();
                for _ in 0..reps {
                    let t = Instant::now();
                    for c in &cs {
                        std::hint::black_box(c.gemv(&x, Some(&kept)));
                    }
                    ts.push(t.elapsed().as_secs_f64());
                }
                let m = median(ts);
                line += &format!("  keep {keep:.2}: {:.3} ms ({:.2}x)", m * 1e3, m / d);
            }
            println!("{line}");
        });
    }
}
