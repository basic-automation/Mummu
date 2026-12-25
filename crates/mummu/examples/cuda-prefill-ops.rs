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
    // The same products over native blocks: the half arm (decode, then
    // multiply) and the tiled one (decode inside the multiply).
    #[cfg(feature = "cuda")]
    {
        use mummu::nn::kquant::{KQuantWeight, Kind};
        use mummu::nn::{kquant_gpu::GpuWeight, tile_gpu};
        let weight = |kind: Kind, out: usize, inp: usize| {
            let mut s = 7u64;
            let mut bytes = vec![0u8; out * inp / kind.block() * kind.block_bytes()];
            for b in bytes.chunks_mut(kind.block_bytes()) {
                for v in b.iter_mut() {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    *v = (s >> 33) as u8;
                }
                // f16 0.002 in the block's scale fields.
                let at = if matches!(kind, Kind::Q6K) { 208 } else { 0 };
                b[at..at + 2].copy_from_slice(&0x1419u16.to_le_bytes());
                if matches!(kind, Kind::Q4K | Kind::Q5K) {
                    b[2..4].copy_from_slice(&0x1419u16.to_le_bytes());
                }
            }
            GpuWeight::upload(&KQuantWeight::new(kind, out, inp, bytes).expect("whole blocks"), &dev)
        };
        for kind in [Kind::Q4K, Kind::Q6K, Kind::Q80] {
            let (g, u, d, o) = (weight(kind, f, h), weight(kind, f, h), weight(kind, h, f), weight(kind, h, h));
            for (name, w, x) in [("o", &o, &x), ("gate", &g, &x), ("down", &d, &xf)] {
                time(&format!("{kind:?} {name} half"), &|| w.half(x.clone()));
                time(&format!("{kind:?} {name} tiled"), &|| tile_gpu::matmul(x.clone(), w, tile_gpu::Cores::F16));
                time(&format!("{kind:?} {name} tiled, f16 sums"), &|| tile_gpu::matmul(x.clone(), w, tile_gpu::Cores::F16Sums));
                time(&format!("{kind:?} {name} tiled i8"), &|| tile_gpu::matmul(x.clone(), w, tile_gpu::Cores::Int));
            }
            time(&format!("{kind:?} swiglu half"), &|| d.half(burn::tensor::activation::silu(g.half(x.clone())) * u.half(x.clone())));
            time(&format!("{kind:?} swiglu tiled"), &|| tile_gpu::swiglu(x.clone(), &g, &u, &d, mummu::nn::Activation::Silu, tile_gpu::Cores::F16).expect("chains"));
            time(&format!("{kind:?} swiglu tiled, f16 sums"), &|| tile_gpu::swiglu(x.clone(), &g, &u, &d, mummu::nn::Activation::Silu, tile_gpu::Cores::F16Sums).expect("chains"));
            time(&format!("{kind:?} swiglu tiled i8"), &|| tile_gpu::swiglu(x.clone(), &g, &u, &d, mummu::nn::Activation::Silu, tile_gpu::Cores::Int).expect("chains"));
        }
    }
    let q = Tensor::<4>::random([1, nh, t, hd], Distribution::Default, &dev);
    let k = Tensor::<4>::random([1, nkv, t, hd], Distribution::Default, &dev);
    let v = Tensor::<4>::random([1, nkv, t, hd], Distribution::Default, &dev);
    let s = 1.0 / (hd as f32).sqrt();
    time("fused attention f32", &|| {
        mummu::nn::attn_gpu::attention(q.clone(), k.clone(), v.clone(), s, mummu::nn::Sight::CAUSAL).flatten::<2>(0, 2)
    });
    time("mma attention f16 operands", &|| {
        mummu::nn::attn_gpu::attention_mma(q.clone(), k.clone(), v.clone(), s, mummu::nn::Sight::CAUSAL).flatten::<2>(0, 2)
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
