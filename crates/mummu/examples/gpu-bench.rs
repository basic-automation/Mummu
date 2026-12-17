//! Prompt + decode throughput of any onboarded GGUF on one device.
//!
//! `cargo run --release -p mummu --example gpu-bench -- <gguf> <cpu|wgpu|cuda> [prompt_len] [decode_n]`

use std::time::Instant;

use mummu::models::CausalLm;

fn device_named(name: &str) -> burn::tensor::Device {
    match name {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        "wgpu" => mummu::backend::wgpu_device(),
        _ => mummu::backend::gpu_device(),
    }
}

fn run<M: CausalLm>(m: &M, device: &burn::tensor::Device, plen: usize, n: usize) {
    let prompt: Vec<u32> = (0..plen as u32).map(|i| 100 + (i * 37) % 5000).collect();
    // Warm (compile + autotune).
    for _ in 0..2 {
        let mut c = m.new_cache();
        let _ = m.forward(&prompt, 0, &mut c, device).into_data();
        for i in 0..4 {
            let _ = m.forward(&[prompt[i]], plen + i, &mut c, device).into_data();
        }
    }
    let mut best_p = f64::INFINITY;
    let mut best_d = f64::INFINITY;
    for _ in 0..5 {
        let mut c = m.new_cache();
        let t = Instant::now();
        let _ = m.forward(&prompt, 0, &mut c, device).into_data();
        best_p = best_p.min(t.elapsed().as_secs_f64());
        let t = Instant::now();
        for i in 0..n {
            let _ = m.forward(&[prompt[i % plen]], plen + i, &mut c, device).into_data();
        }
        best_d = best_d.min(t.elapsed().as_secs_f64());
    }
    println!(
        "prompt {plen}: {:.1} ms ({:.1} tok/s) | decode {n}: {:.2} ms/tok ({:.1} tok/s)",
        best_p * 1e3,
        plen as f64 / best_p,
        best_d * 1e3 / n as f64,
        n as f64 / best_d
    );
    if std::env::args().any(|a| a == "prof") {
        let _ = DEV.set(device.clone());
        mummu::prof::set_sync(|| {
            let _ = DEV.get().expect("dev").sync();
        });
        mummu::prof::set_enabled(true);
        let mut c = m.new_cache();
        let _ = m.forward(&prompt, 0, &mut c, device).into_data();
        mummu::prof::reset();
        for i in 0..16 {
            let _ = m.forward(&[prompt[i % plen]], plen + i, &mut c, device).into_data();
        }
        let mut by: std::collections::BTreeMap<String, f64> = Default::default();
        for l in mummu::prof::folded().lines() {
            if let Some((p, us)) = l.rsplit_once(' ') {
                let leaf = p.rsplit(';').next().unwrap_or(p).to_string();
                *by.entry(leaf).or_default() += us.parse::<f64>().unwrap_or(0.0) / 16.0 / 1e3;
            }
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, ms) in v.iter().take(20) {
            println!("  self {ms:8.3} ms/tok  {k}");
        }
    }
}

static DEV: std::sync::OnceLock<burn::tensor::Device> = std::sync::OnceLock::new();

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&args[1]);
    let device = device_named(args.get(2).map_or("wgpu", String::as_str));
    let plen: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(128);
    let n: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(64);
    let t = Instant::now();
    if args.get(2).map(String::as_str) == Some("auto") {
        let r = mummu::backend::gpu_race();
        println!("race: {} {:?} ({:.1} s)", r.name, r.times, t.elapsed().as_secs_f64());
    }
    if args.get(2).map(String::as_str) == Some("both") {
        // Interleaved: both runtimes in one process, alternating reps, so
        // machine load lands on both alike.
        let devs = [mummu::backend::wgpu_device(), burn::tensor::Device::cuda(0)];
        let obs: Vec<_> = devs.iter().map(|d| mummu::onboard::onboard_gguf(&path, d, mummu::onboard::Options::default()).expect("load")).collect();
        for rep in 0..4 {
            for (d, ob) in devs.iter().zip(&obs) {
                print!("rep {rep} {d:?}: ");
                run(&ob.graph, d, plen, n);
            }
        }
        return;
    }
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("load");
    println!("load {:.1} s on {:?}", t.elapsed().as_secs_f64(), device);
    run(&ob.graph, &device, plen, n);
}
