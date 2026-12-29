//! Where a prompt's time goes on an accelerator, or with `cpu` on the host: a tuned GGUF model's prefill
//! timed as it runs, then with the host's time per profiler scope, then with
//! every scope waiting for the device ([`mummu::prof::set_sync`]), so that each
//! scope's own time is its kernels'. The waits undo the backend's fusion across scopes: the synced
//! total is larger than the real one, its shares are what to read.
//!
//! `prefill-profile <gguf> [cpu] [int] [alone] [tuned] [step] <tokens>...`; `step`: a decode step
//! instead of prompts; `int`: the host may
//! round activations, `alone`: without the integrated GPU's help, whatever auto picked.

use std::time::Instant;

use mummu::models::CausalLm;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let host = a.iter().any(|s| s == "cpu");
    let device = if host { mummu::backend::cpu_device() } else { mummu::backend::cuda_device() };
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("load");
    let mut m = ob.graph;
    let sample = ob.tokenizer.expect("tokenizer").encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    // As a server starts: the picks this machine has saved; `tuned` races the
    // open ones first (minutes on a model split between host and card).
    let races = mummu::auto::tune_served(&mut m, &mummu::auto::file_id(&path), sample, &device, || ()).expect("tune");
    if let Some(knobs) = races.knobs.filter(|_| a.iter().any(|s| s == "tuned")) {
        knobs.run(&mut m, || false).expect("tune");
    }
    if a.iter().any(|s| s == "int") {
        (mummu::flex::switches::int_prefill_knob(m.host_picks()).1)(1);
    }
    if a.iter().any(|s| s == "alone") {
        (mummu::flex::switches::gpu_share_knob(m.host_picks()).1)(0);
    }
    let prefill = |n: usize| {
        let ids: Vec<u32> = (0..n as u32).map(|i| 100 + (i * 37) % 5000).collect();
        let mut c = m.new_cache();
        let t = Instant::now();
        let y = m.forward(&ids, 0, &mut c, &device);
        let queued = t.elapsed().as_secs_f64() * 1e3;
        let _ = y.into_data();
        (t.elapsed().as_secs_f64() * 1e3, queued)
    };
    if a.iter().any(|s| s == "step") {
        // After a prompt of 64: tokens one at a time, each fed the likeliest.
        let steps = |n: usize| {
            let mut c = m.new_cache();
            let ids: Vec<u32> = (0..64u32).map(|i| 100 + (i * 37) % 5000).collect();
            let _ = m.forward(&ids, 0, &mut c, &device).into_data();
            let mut ms = Vec::with_capacity(n);
            mummu::prof::reset();
            for p in 0..n {
                let t = Instant::now();
                let _ = m.forward(&[200 + p as u32], 64 + p, &mut c, &device).into_data();
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            ms
        };
        // The races of the kernels' cuts end first.
        steps(256);
        for _ in 0..3 {
            let ms = steps(128);
            println!("a token: {:.3} ms (min {:.3}, 9 in 10 below {:.3}), {:.0} tok/s", ms[64], ms[0], ms[115], 1e3 / ms[64]);
        }
        mummu::prof::set_enabled(true);
        let ms = steps(128);
        mummu::prof::set_enabled(false);
        println!("a token with its parts timed: {:.3} ms (self time of 128, us)\n{}", ms[64], mummu::prof::folded());
        return;
    }
    let sizes: Vec<usize> = a[2..].iter().filter_map(|s| s.parse().ok()).collect();
    for &n in &sizes {
        prefill(n);
        let mut ms: Vec<(f64, f64)> = (0..5).map(|_| prefill(n)).collect();
        ms.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("{n} tokens: {:.1} ms (min {:.1}, max {:.1}), {:.0} tok/s, {:.1} ms to queue it", ms[2].0, ms[0].0, ms[4].0, n as f64 / ms[2].0 * 1e3, ms[2].1);
    }
    // The same scopes without waiting: what the host spends in each to queue it.
    let profiled = |n: usize| {
        mummu::prof::reset();
        mummu::prof::set_enabled(true);
        let ms = prefill(n);
        mummu::prof::set_enabled(false);
        ms
    };
    for &n in &sizes {
        let (ms, queued) = profiled(n);
        println!("{n} tokens, nothing waited for: {ms:.1} ms, {queued:.1} ms to queue it (the host's self time, us)\n{}", mummu::prof::folded());
    }
    if host {
        return;
    }
    mummu::prof::set_sync(|| {
        let _ = burn::tensor::Device::sync(&mummu::backend::cuda_device());
    });
    for &n in &sizes {
        let (ms, _) = profiled(n);
        println!("{n} tokens, every scope waited for: {ms:.1} ms (self time, us)\n{}", mummu::prof::folded());
    }
}
