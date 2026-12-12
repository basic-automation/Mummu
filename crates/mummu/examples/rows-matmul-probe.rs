//! f32 `x [m, k] · w [k, n]` on the host at m = 1..=5 (interleaved, min of
//! reps): does a verify pass's few rows cost about one row (weight-read
//! bound) or m rows?
use burn::tensor::{Distribution, Tensor};
use std::time::Instant;

fn main() {
    let device = mummu::backend::cpu_device();
    for (k, n) in [(2048usize, 8192usize), (2048, 4096), (4096, 2048), (8192, 256), (2048, 248_320)] {
        let w = Tensor::<2>::random([k, n], Distribution::Default, &device);
        let xs: Vec<Tensor<2>> = (1..=5).map(|m| Tensor::<2>::random([m, k], Distribution::Default, &device)).collect();
        let mut best = [f64::INFINITY; 5];
        let mut ours = [f64::INFINITY; 5];
        let lin = mummu::nn::linear_from(w.clone(), None);
        for _ in 0..15 {
            for (i, x) in xs.iter().enumerate() {
                let t0 = Instant::now();
                let _ = x.clone().matmul(w.clone()).into_data();
                best[i] = best[i].min(t0.elapsed().as_secs_f64() * 1e3);
                let t0 = Instant::now();
                let _ = mummu::nn::linear2(&lin, x.clone()).into_data();
                ours[i] = ours[i].min(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        println!("[{k} x {n}] " ,);
        for (i, b) in best.iter().enumerate() {
            println!("   m={}: matmul {b:.2} ms ({:.2}x)   project {:.2} ms ({:.2}x)", i + 1, b / best[0], ours[i], ours[i] / ours[0]);
        }
    }
}
