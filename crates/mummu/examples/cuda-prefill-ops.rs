//! Per-op device time of a long CUDA prefill at a model's shapes: the
//! k-quant-site GEMM arms (f32 dequantized matmul, f16 tensor-core matmul)
//! fused f32 attention and the backend's f16 (cmma) flash attention, each
//! synced and timed (best of 3).
//!
//! `cuda-prefill-ops <t> <hidden> <ffn> <heads> <kv_heads> <head_dim>`

use std::time::Instant;

use burn::tensor::{Distribution, FloatDType, Tensor};

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().expect("number")).collect();
    let (t, h, f, nh, nkv, hd) = (a[0], a[1], a[2], a[3], a[4], a[5]);
    let dev = mummu::backend::cuda_device();
    // Every output is kept until after the sync: the fusion backend drops
    // work whose result is never read.
    let keep = std::cell::RefCell::new(Vec::<Tensor<2>>::new());
    let time = |name: &str, run: &dyn Fn() -> Tensor<2>| {
        keep.borrow_mut().push(run());
        let _ = burn::tensor::Device::sync(&dev);
        keep.borrow_mut().clear();
        let best = (0..3)
            .map(|_| {
                let s = Instant::now();
                let y = run();
                let _ = burn::tensor::Device::sync(&dev);
                let e = s.elapsed();
                keep.borrow_mut().push(y);
                e.as_secs_f64() * 1e3
            })
            .fold(f64::INFINITY, f64::min);
        println!("{name:<40} {best:9.3} ms");
        best
    };
    let r = |s: [usize; 2]| Tensor::<2>::random(s, Distribution::Default, &dev);
    let x = r([t, h]);
    let xf = r([t, f]);
    let mut gemm = 0.0;
    for (name, inp, out) in [("qkv", h, h + 2 * nkv * hd), ("o", h, h), ("gate+up", h, 2 * f), ("down", f, h)] {
        let xi = if inp == h { x.clone() } else { xf.clone() };
        let w = r([out, inp]);
        let g32 = time(&format!("{name} [{inp}x{out}] f32"), &|| {
            xi.clone().matmul(w.clone().transpose())
        });
        let w16 = w.clone().cast(FloatDType::F16);
        let _ = time(&format!("{name} [{inp}x{out}] f16 (x cast)"), &|| {
            xi.clone().cast(FloatDType::F16).matmul(w16.clone().transpose()).cast(FloatDType::F32)
        });
        gemm += g32;
    }
    println!("sum f32 GEMM per layer {gemm:.3} ms");
    let q = Tensor::<4>::random([1, nh, t, hd], Distribution::Default, &dev);
    let k = Tensor::<4>::random([1, nkv, t, hd], Distribution::Default, &dev);
    let v = Tensor::<4>::random([1, nkv, t, hd], Distribution::Default, &dev);
    let s = 1.0 / (hd as f32).sqrt();
    time("fused attention f32", &|| {
        mummu::nn::attn_gpu::attention(q.clone(), k.clone(), v.clone(), s, true).flatten::<2>(0, 2)
    });
    time("mma attention f16 operands", &|| {
        mummu::nn::attn_gpu::attention_mma(q.clone(), k.clone(), v.clone(), s, true).flatten::<2>(0, 2)
    });
    let g = nh / nkv;
    let rep = |x: &Tensor<4>| x.clone().unsqueeze_dim::<5>(2).repeat_dim(2, g).reshape([1, nh, t, hd]);
    let (k16, v16) = (rep(&k).cast(FloatDType::F16), rep(&v).cast(FloatDType::F16));
    let opts = burn::tensor::ops::AttentionModuleOptions { scale: Some(f64::from(s)), softcap: None, is_causal: true };
    time("burn flash f16 (cmma) incl q cast", &|| {
        burn::tensor::module::attention(q.clone().cast(FloatDType::F16), k16.clone(), v16.clone(), None, None, opts)
            .cast(FloatDType::F32)
            .flatten::<2>(0, 2)
    });
}
