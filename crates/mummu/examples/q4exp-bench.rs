//! 35B same-file comparison probe (bench/COMPETE-35B.md): load the qwen4exp
//! split GGUF through Mummu's loader and time load, prefill (TTFT = prefill
//! + one decode step) at 128/512 tokens and greedy-free decode steps.
//!
//! `q4exp-bench <first shard> [cpu|gpu] [decode steps]` -> `Q4EXP_JSON {...}`
//! on stdout. Synthetic token ids (vocab-safe, repeating 1..20000 pattern).

use std::time::Instant;

use mummu::models::CausalLm;

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |k| k / 1024.0)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let gpu = a.get(2).map(String::as_str) == Some("gpu");
    let steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let device = if gpu { mummu::backend::gpu_device() } else { mummu::backend::cpu_device() };
    let t0 = Instant::now();
    let m = mummu::models::qwen4exp::load_from_gguf(&path, &device).expect("load");
    let load_s = t0.elapsed().as_secs_f64();
    let ids = |n: usize| (0..n).map(|i| 1000 + ((i * 7919) % 20000) as u32).collect::<Vec<u32>>();
    let mut ttft = std::collections::BTreeMap::new();
    for n in [128usize, 512] {
        let p = ids(n);
        let mut c = m.new_cache();
        let t = Instant::now();
        let _ = m.forward(&p, 0, &mut c, &device).into_data();
        let _ = m.forward(&[p[0]], n, &mut c, &device).into_data();
        ttft.insert(n, t.elapsed().as_secs_f64() * 1e3);
    }
    let p = ids(16);
    let mut c = m.new_cache();
    let _ = m.forward(&p, 0, &mut c, &device).into_data();
    let _ = m.forward(&[p[1]], 16, &mut c, &device).into_data();
    let t = Instant::now();
    for i in 0..steps {
        let _ = m.forward(&[p[i % 16]], 17 + i, &mut c, &device).into_data();
    }
    let tg = steps as f64 / t.elapsed().as_secs_f64();
    println!(
        "Q4EXP_JSON {{\"load_s\":{load_s:.2},\"ttft128_ms\":{:.1},\"ttft512_ms\":{:.1},\"tg\":{tg:.2},\"rss_peak_mib\":{:.0}}}",
        ttft[&128], ttft[&512], rss_mib()
    );
}
