//! Greedy decode tok/s of a GGUF on the onboarded CPU graph, with the native
//! k-quant kernel as SIMD (default) or the scalar reference.
//!
//! `kquant-decode <model.gguf> [simd|scalar] [reps] [tokens]`

use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scalar = a.get(2).is_some_and(|s| s == "scalar");
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
    let n: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    mummu::nn::kquant::force_scalar(scalar);
    let device = mummu::backend::cpu_device();
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&a[1]), &device, mummu::onboard::Options::default()).expect("load");
    println!("load {:.1} s ({})", t.elapsed().as_secs_f64(), if scalar { "scalar" } else { "simd" });
    let tok = ob.tokenizer.expect("tokenizer");
    let g = ob.graph;
    let text = "<|im_start|>user\nWrite a short paragraph about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n";
    let prompt = tok.encode(text, false).expect("encode").get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().expect("rt");
    for r in 0..=reps {
        let t = Instant::now();
        let out = rt
            .block_on(mummu::decode::speculative_loop_with(
                &g,
                &prompt,
                n,
                &mummu::decode::SamplerOptions::greedy(),
                &device,
                |_| std::ops::ControlFlow::Continue(()),
                mummu::spec::Mode::Off,
                None,
            ))
            .expect("decode");
        let s = t.elapsed().as_secs_f64();
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        let tag = if r == 0 { "warm-up" } else { "run" };
        println!("{tag} {} tok in {:.0} ms = {:.2} tok/s (incl. prefill) load {}", out.ids.len(), s * 1e3, out.ids.len() as f64 / s, load.split_whitespace().next().unwrap_or(""));
    }
}
