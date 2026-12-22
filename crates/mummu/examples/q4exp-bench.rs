//! Large-GGUF probe through the one onboarding path (bench/COMPETE-35B.md):
//! load any GGUF (a split set by its first shard), answer a chat prompt
//! greedily (does it generate correctly?), then time load, prefill (TTFT =
//! prefill plus one decode step) at 128/512 tokens and decode steps.
//!
//! `q4exp-bench <gguf> [cpu|gpu|cuda] [decode steps] [tuned]` -> the answer on
//! stderr, `Q4EXP_JSON {...}` on stdout. Timed runs use synthetic token ids
//! (vocab-safe, repeating 1000..21000 pattern).

use std::time::Instant;

use mummu::models::CausalLm;

fn status_mib(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        .map_or(0.0, |k| k / 1024.0)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let steps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let device = match a.get(2).map_or("cpu", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        "gpu" => mummu::backend::gpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        d => panic!("device {d}: cpu, gpu or cuda"),
    };
    let t0 = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("load");
    let load_s = t0.elapsed().as_secs_f64();
    let mut m = ob.graph;
    let tok = ob.tokenizer.expect("tokenizer");
    if a.get(4).is_some_and(|s| s == "tuned") {
        let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
        mummu::auto::tune_graph(&mut m, &mummu::auto::file_id(&path), sample, &device).expect("tune");
    }
    eprintln!("[q4exp-bench] loaded in {load_s:.1} s, free VRAM {:?} MiB", mummu::vram::memory().map(|v| v.free >> 20));
    let text = "<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
    let answer = pollster::block_on(m.greedy_generate(&prompt, 24, &device)).expect("generate");
    eprintln!("[q4exp-bench] answer: {:?}", tok.decode(&answer, false).unwrap_or_default());

    let ids = |n: usize| (0..n).map(|i| 1000 + ((i * 7919) % 20000) as u32).collect::<Vec<u32>>();
    let mut ttft = std::collections::BTreeMap::new();
    for n in [128usize, 512, 4096] {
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
    // Where a decode step goes, by scope (`prof` as the last argument): the
    // same steps again, so every page and kernel they touch is warm.
    if a.last().is_some_and(|s| s == "prof") {
        mummu::prof::set_enabled(true);
        mummu::prof::reset();
        let mut c = m.new_cache();
        let _ = m.forward(&p, 0, &mut c, &device).into_data();
        mummu::prof::reset();
        let t = Instant::now();
        for i in 0..steps {
            let _ = m.forward(&[p[i % 16]], 16 + i, &mut c, &device).into_data();
        }
        eprintln!("[q4exp-bench] warm steps: {:.2} tok/s", steps as f64 / t.elapsed().as_secs_f64());
        eprintln!("{}", mummu::prof::folded());
        mummu::prof::set_enabled(false);
    }
    if let Some(p) = mummu::onboard::place::describe_placement(&m) {
        eprintln!("[q4exp-bench] placement {p}");
    }
    println!(
        "Q4EXP_JSON {{\"load_s\":{load_s:.2},\"ttft128_ms\":{:.1},\"ttft512_ms\":{:.1},\"ttft4096_ms\":{:.1},\"tg\":{tg:.2},\"rss_peak_mib\":{:.0},\"rss_anon_mib\":{:.0},\"vram_used_mib\":{}}}",
        ttft[&128],
        ttft[&512],
        ttft[&4096],
        status_mib("VmHWM:"),
        status_mib("RssAnon:"),
        mummu::vram::memory().map_or(0, |v| v.used >> 20)
    );
}
