//! Device GEMV throughput over a GGUF's own k-quant tensors:
//! `kq-gemv-bench <gguf> [name-substring]` — per tensor, µs per GEMV
//! (200 back-to-back launches, one sync) and effective GB/s of block bytes.
use std::time::Instant;

use burn::tensor::{Tensor, TensorData};
use mummu::nn::kquant::{KQuantWeight, Kind};
use mummu::nn::kquant_gpu::GpuWeight;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = mummu::gguf::GgufFile::open(std::path::Path::new(&a[1])).expect("gguf");
    let filt = a.get(2).cloned().unwrap_or_else(|| "blk.0.".into());
    #[cfg(feature = "cuda")]
    let device = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let device = mummu::backend::gpu_device();
    for t in &f.tensors {
        if t.dims.len() != 2 || !t.name.contains(&filt) {
            continue;
        }
        let Some(kind) = Kind::of(t.dtype) else { continue };
        let (inp, out) = (t.dims[0] as usize, t.dims[1] as usize);
        let raw = f.read_tensor_raw(&t.name).expect("raw");
        let file_bytes = raw.len();
        let w = KQuantWeight::new(kind, out, inp, raw).expect("blocks");
        let g = GpuWeight::upload(&w, &device);
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.01f32; inp], [1, inp]), &device);
        let _ = g.gemv(x.clone()).into_data();
        let n = 200;
        let t0 = Instant::now();
        let mut y = g.gemv(x.clone());
        for _ in 1..n {
            y = g.gemv(x.clone());
        }
        let _ = y.into_data();
        let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("{:40} {kind:?} [{out} x {inp}] {us:8.1} us  {:6.0} GB/s (file bytes)", t.name, file_bytes as f64 / us / 1e3);
    }
}
