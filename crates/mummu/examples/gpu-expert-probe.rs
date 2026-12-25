//! Round-trip cost of one routed expert (2048→512→2048 SwiGLU) on the GPU
//! (f32, Q8) vs the host, one row and eight concurrent.
use std::sync::Arc;
use std::time::Instant;
use burn::module::Param;
use burn::tensor::{Tensor, TensorData};
use mummu::nn::{DeviceExpert, ExpertExec, ExpertWeights};
use mummu::tier::{Precision, Tier};

fn w(device: &burn::tensor::Device, q8: bool) -> ExpertWeights {
    let t = |r: usize, c: usize, k: f32| {
        let v: Vec<f32> = (0..r * c).map(|i| ((i as f32 + k) * 0.37).sin() * 0.02).collect();
        let x = Tensor::<2>::from_data(TensorData::new(v, [r, c]), (device, mummu::backend::float_dtype(device)));
        Param::from_tensor(if q8 { mummu::quant::quantize_weight(mummu::quant::QuantPolicy::Q8, x) } else { x })
    };
    ExpertWeights { gate: t(2048, 512, 0.0), up: t(2048, 512, 1.0), down: t(512, 2048, 2.0), act: mummu::nn::Activation::Silu }
}
fn main() {
    let x: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).cos()).collect();
    let tier = Tier { device: 0, precision: Precision::F32 };
    for (name, dev, q8) in [("cpu f32", mummu::backend::cpu_device(), false), ("gpu f32", mummu::backend::gpu_device(), false), ("gpu q8", mummu::backend::gpu_device(), true)] {
        let es: Vec<Arc<DeviceExpert>> = (0..8).map(|_| Arc::new(DeviceExpert::new(w(&dev, q8), dev.clone(), tier, 1))).collect();
        for _ in 0..5 { let _ = es[0].run(&x, 1, 2048); }
        let t = Instant::now();
        for _ in 0..50 { let _ = es[0].run(&x, 1, 2048); }
        let one = t.elapsed().as_secs_f64() / 50.0;
        let t = Instant::now();
        for _ in 0..20 {
            std::thread::scope(|s| { for e in &es { let x = &x; s.spawn(move || e.run(x, 1, 2048)); } });
        }
        let eight = t.elapsed().as_secs_f64() / 20.0;
        println!("{name}: one {:.3} ms, eight concurrent {:.3} ms", one * 1e3, eight * 1e3);
    }
}
