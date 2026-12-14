//! Host speed of one projection at f32, packed Q8 and packed Q4 through
//! `nn::linear::project` (the path every graph linear takes), decode (m=1)
//! and prefill (m=97) — the measurement behind the kept-quantized default.

use burn::tensor::{Distribution, Tensor};
use mummu::quant::{QuantPolicy, quantize_weight};
use std::time::Instant;

fn bench(label: &str, f: &dyn Fn() -> Tensor<2>) {
    for _ in 0..3 {
        let _ = f().into_data();
    }
    let n = 20;
    let t = Instant::now();
    for _ in 0..n {
        let _ = f().into_data();
    }
    println!("  {label}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / f64::from(n));
}

fn main() {
    let dev = mummu::backend::cpu_device();
    for (k, n) in [(1536usize, 8960usize), (8960, 1536)] {
        let w = Tensor::<2>::random([k, n], Distribution::Uniform(-0.5, 0.5), &dev);
        let q8 = quantize_weight(QuantPolicy::Q8, w.clone());
        let q4 = quantize_weight(QuantPolicy::Q4, w.clone());
        for m in [1usize, 97] {
            println!("[{k}x{n}] m={m}");
            let x = Tensor::<2>::random([m, k], Distribution::Uniform(-1.0, 1.0), &dev);
            bench("f32", &|| mummu::nn::linear2(&mummu::nn::linear_from(w.clone(), None), x.clone()));
            bench("q8 ", &|| mummu::nn::linear2(&mummu::nn::linear_from(q8.clone(), None), x.clone()));
            bench("q4 ", &|| mummu::nn::linear2(&mummu::nn::linear_from(q4.clone(), None), x.clone()));
        }
    }
}
