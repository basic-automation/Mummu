//! Per-layer time of partial-expert execution: the old one-call-per-expert
//! loop (`set_experts_only`, the check hook) against the grouped path, at
//! keep 1 / 0.75 / 0.5 / 0.25, on real weights.
//!
//! ```text
//! MUMMU_QWEN2_GGUF=.../qwen2.5-1.5b-instruct-q4_k_m.gguf \
//! MUMMU_OLMOE_GGUF=.../OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf \
//!   cargo test -p mummu --release --test bench_grouped_experts -- --ignored --nocapture
//! ```

#![allow(clippy::cast_precision_loss)]

use std::time::Instant;

use burn::tensor::{Distribution, Tensor};

const KEEPS: [f32; 4] = [1.0, 0.75, 0.5, 0.25];

fn ms<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    t.elapsed().as_secs_f64() * 1e3 / reps as f64
}

fn both(label: &str, keep: f32, reps: usize, mut f: impl FnMut()) {
    mummu::nn::set_experts_only(true);
    let old = ms(reps, &mut f);
    mummu::nn::set_experts_only(false);
    let new = ms(reps, &mut f);
    println!("{label:<28} keep {keep:<4}  loop {old:8.3} ms   grouped {new:8.3} ms   x{:.2}", old / new);
}

#[test]
#[ignore = "needs MUMMU_QWEN2_GGUF"]
fn qwen2_ffn_layers() {
    let Some(path) = std::env::var_os("MUMMU_QWEN2_GGUF") else { return };
    let device = mummu::backend::cpu_device();
    let mut ob = mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options::default()).expect("onboard");
    mummu::onboard::moe::partition(&mut ob.graph, "bench-qwen2", 16);
    let pool = mummu::onboard::moe::pool(&ob.graph).expect("pool");
    let h = pool.whole_weights(0).expect("whole").down.val().dims()[1];
    let layers = pool.num_layers();
    println!("qwen2.5-1.5B Q4: {layers} FFN layers, {} units each; sum over all layers", pool.experts_per_layer());
    for rows in [1, 16] {
        let x = Tensor::<2>::random([rows, h], Distribution::Uniform(-1.0, 1.0), &device);
        for keep in KEEPS {
            pool.set_keep_fraction(keep);
            // The router's gate sample (an auto knob): whole gate and 1/4.
            for stride in if keep < 1.0 { &[1usize, 4][..] } else { &[1][..] } {
                pool.set_probe_stride(*stride);
                both(&format!("qwen2 ffn rows {rows} gate 1/{stride}"), keep, 3, || {
                    for l in 0..layers {
                        let _ = pool.run_dense(l, x.clone(), None).expect("ffn").into_data();
                    }
                });
            }
        }
        pool.set_probe_stride(1);
    }
    pool.set_keep_fraction(1.0);
}

#[test]
#[ignore = "needs MUMMU_OLMOE_GGUF"]
fn olmoe_moe_layers() {
    let Some(path) = std::env::var_os("MUMMU_OLMOE_GGUF") else { return };
    let device = mummu::backend::cpu_device();
    let m = mummu::models::olmoe::load_from_gguf_quantized(path.as_ref(), &device, mummu::quant::QuantPolicy::Q4).expect("load");
    let k = m.config.num_experts_per_tok;
    let h = m.config.hidden_size;
    let layers = m.model.layers.len();
    println!("OLMoE Q4: {layers} MoE layers, top-{k}; keep = top-k cap / {k}; per-layer mean");
    for rows in [1, 16] {
        let x = Tensor::<3>::random([1, rows, h], Distribution::Uniform(-1.0, 1.0), &device);
        for keep in KEEPS {
            let kk = ((k as f32 * keep).round() as usize).max(1);
            let t = ms(2, || {
                for (li, l) in m.model.layers.iter().enumerate() {
                    let pool = m.pool.as_ref().map(|p| (p.as_ref(), li));
                    let _ = l.mlp.forward(x.clone(), kk, m.config.norm_topk_prob, pool).into_data();
                }
            });
            println!("olmoe moe rows {rows:<3}          keep {keep:<4}  top-{kk}: {:8.3} ms/layer", t / layers as f64);
        }
    }
}

/// Kokoro-vocoder-shaped layers (iSTFTNet generator: resblock convs, the
/// upsampling transposed conv, an int8 conv), each split into 8 experts.
#[test]
#[ignore = "benchmark"]
fn vocoder_layers() {
    use mummu::auto::QuantSite;
    use mummu::nn::conv::{Conv, ConvSpec, ConvT, Pad};
    let dev = mummu::backend::cpu_device();
    let r = |s: [usize; 3]| Tensor::<3>::random(s, Distribution::Uniform(-0.1, 0.1), &dev);
    let b = |n: usize| Tensor::<1>::random([n], Distribution::Uniform(-0.1, 0.1), &dev);
    let cases: Vec<(&str, mummu::nn::onboard::MoeLayer<Conv>, Tensor<3>)> = vec![
        ("conv 512x512 k7 t600", mummu::nn::onboard::conv(Conv::new(r([512, 512, 7]), Some(b(512)), ConvSpec::new(7).with_pad(Pad::Same)), 8), r([1, 512, 600])),
        ("conv 256x256 k11 d3 t3000", mummu::nn::onboard::conv(Conv::new(r([256, 256, 11]), Some(b(256)), ConvSpec::new(11).with_dilation(3).with_pad(Pad::Same)), 8), r([1, 256, 3000])),
        ("int8 conv 256x256 k7 t3000", {
            let mut m = mummu::nn::onboard::conv(Conv::new(r([256, 256, 7]), Some(b(256)), ConvSpec::new(7).with_pad(Pad::Same)), 8);
            m.quantise(None).expect("int8");
            m
        }, r([1, 256, 3000])),
    ];
    for (name, m, x) in &cases {
        for keep in KEEPS {
            m.pool().set_keep_fraction(keep);
            both(name, keep, 3, || {
                let _ = m.forward(x.clone()).into_data();
            });
        }
    }
    let ct = mummu::nn::onboard::conv_t(ConvT::new(r([512, 256, 20]), Some(b(256)), 10, 5, 0, 1), 8);
    let x = r([1, 512, 300]);
    for keep in KEEPS {
        ct.pool().set_keep_fraction(keep);
        both("convT 512->256 k20 s10 t300", keep, 3, || {
            let _ = ct.forward(x.clone()).into_data();
        });
    }
}
