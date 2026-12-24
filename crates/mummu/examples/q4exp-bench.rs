//! Large-GGUF probe through the one onboarding path (bench/COMPETE-35B.md):
//! load any GGUF (a split set by its first shard), answer a chat prompt
//! greedily (does it generate correctly?), then time load, prefill (TTFT =
//! prefill plus one decode step) at 128/512 tokens, first call and settled,
//! and decode steps (median of 5 passes, and the first pass alone).
//!
//! `q4exp-bench <gguf> [cpu|gpu|cuda] [decode steps] [tuned] [prof] [talk]` -> the answer on
//! stderr, `Q4EXP_JSON {...}` on stdout. Timed runs use synthetic token ids
//! (`talk` stops after the chat answers)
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
    if a.iter().any(|s| s == "tuned") {
        let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
        mummu::auto::tune_graph(&mut m, &mummu::auto::file_id(&path), sample, &device).expect("tune");
    }
    eprintln!("[q4exp-bench] loaded in {load_s:.1} s, free VRAM {:?} MiB", mummu::vram::memory().map(|v| v.free >> 20));
    for q in ["What is the capital of France?", "What is the largest planet in our solar system?", "Which color do you get when you mix blue and yellow paint?"] {
        let text = format!("<|im_start|>user\n{q} Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        let answer = pollster::block_on(m.greedy_generate(&prompt, 24, &device)).expect("generate");
        eprintln!("[q4exp-bench] answer: {:?}", tok.decode(&answer, false).unwrap_or_default());
    }

    // Real text, a different request each time, the placement free to follow
    // the use between them (as the server lets it).
    let mut talk = Vec::new();
    for q in [
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Explain how a bicycle stays upright, for a curious teenager.",
        "Describe the main causes of the French Revolution.",
        "Write a Python function that merges two sorted lists, and explain it.",
        "What should I consider when planning a small vegetable garden?",
        "Summarize how photosynthesis works.",
    ] {
        let text = format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
        // As the server decodes: ordinary, then with the static step (whole
        // or in parts), marginal over the first token.
        let mut texts = Vec::new();
        for on in [false, true] {
            m.static_on.store(on, std::sync::atomic::Ordering::Relaxed);
            let greedy = mummu::decode::SamplerOptions::greedy();
            let run = |n: usize| {
                let t = Instant::now();
                let more = |_| std::ops::ControlFlow::Continue(());
                let ids = pollster::block_on(mummu::capture::generate_auto(&m, &prompt, n, &greedy, &device, more, None)).expect("generate").ids;
                (ids, t.elapsed().as_secs_f64())
            };
            run(if on { 4 } else { 1 });
            let (_, first) = run(1);
            let (ids, all) = run(128);
            talk.push((ids.len() - 1) as f64 / (all - first));
            texts.push(ids);
            // Where the host's time goes, without waiting for the device at
            // every scope: beside the card's own busy time (nvidia-smi over
            // these seconds) it says how far the two overlap.
            if on && a.iter().any(|s| s == "prof") {
                let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
                mummu::prof::set_enabled(true);
                let from = clock();
                run(128);
                let to = clock();
                mummu::prof::set_enabled(false);
                eprintln!("[q4exp-bench] host scopes from {from:.2} to {to:.2} (self time, us):\n{}", mummu::prof::folded());
            }
        }
        m.static_on.store(false, std::sync::atomic::Ordering::Relaxed);
        let same = texts[0].iter().zip(&texts[1]).take_while(|(a, b)| a == b).count();
        eprintln!("[q4exp-bench] talk ordinary {:.1} static {:.1} tok/s, same first {same} of {}: {:?}", talk[talk.len() - 2], talk[talk.len() - 1], texts[0].len(), tok.decode(&texts[1], false).unwrap_or_default().chars().take(160).collect::<String>());
        let _ = mummu::onboard::place::after_request(&mut m);
        eprintln!("[q4exp-bench] then {}", mummu::onboard::place::describe_placement(&m).unwrap_or_default());
    }

    if a.iter().any(|s| s == "talk") {
        return;
    }
    let ids = |n: usize| (0..n).map(|i| 1000 + ((i * 7919) % 20000) as u32).collect::<Vec<u32>>();
    let mut ttft = std::collections::BTreeMap::new();
    for n in [128usize, 512, 4096] {
        let p = ids(n);
        for settled in [false, true] {
            let mut c = m.new_cache();
            let t = Instant::now();
            let _ = m.forward(&p, 0, &mut c, &device).into_data();
            let _ = m.forward(&[p[0]], n, &mut c, &device).into_data();
            ttft.insert((n, settled), t.elapsed().as_secs_f64() * 1e3);
        }
    }
    // One pass: a fresh 16-token prompt, one step, then `steps` timed ones.
    // The first pass meets each sequence length for the first time, which on
    // an accelerator includes tuning kernels for it; the later ones do not.
    let p = ids(16);
    let pass = |m: &mummu::onboard::Graph| {
        let mut c = m.new_cache();
        let _ = m.forward(&p, 0, &mut c, &device).into_data();
        let _ = m.forward(&[p[1]], 16, &mut c, &device).into_data();
        let t = Instant::now();
        for i in 0..steps {
            let _ = m.forward(&[p[i % 16]], 17 + i, &mut c, &device).into_data();
        }
        steps as f64 / t.elapsed().as_secs_f64()
    };
    let first = pass(&m);
    let mut settled: Vec<f64> = (0..5).map(|_| pass(&m)).collect();
    settled.sort_by(f64::total_cmp);
    let (lo, tg, hi) = (settled[0], settled[2], settled[4]);
    if a.iter().any(|s| s == "prof") {
        #[cfg(feature = "cuda")]
        if a.get(2).is_some_and(|d| d == "cuda") {
            mummu::prof::set_sync(|| {
                let _ = burn::tensor::Device::sync(&mummu::backend::cuda_device());
            });
        }
        mummu::prof::set_enabled(true);
        let slow = pass(&m);
        mummu::prof::set_enabled(false);
        eprintln!("[q4exp-bench] {steps} steps profiled at {slow:.2} tok/s (self time, us):\n{}", mummu::prof::folded());
    }
    if let Some(p) = mummu::onboard::place::describe_placement(&m) {
        eprintln!("[q4exp-bench] placement {p}");
    }
    println!(
        "Q4EXP_JSON {{\"load_s\":{load_s:.2},\"ttft128_first_ms\":{:.1},\"ttft128_ms\":{:.1},\"ttft512_first_ms\":{:.1},\"ttft512_ms\":{:.1},\"ttft4096_first_ms\":{:.1},\"ttft4096_ms\":{:.1},\"tg\":{tg:.2},\"tg_min\":{lo:.2},\"tg_max\":{hi:.2},\"tg_first_pass\":{first:.2},\"rss_peak_mib\":{:.0},\"rss_anon_mib\":{:.0},\"vram_used_mib\":{}}}",
        ttft[&(128, false)],
        ttft[&(128, true)],
        ttft[&(512, false)],
        ttft[&(512, true)],
        ttft[&(4096, false)],
        ttft[&(4096, true)],
        status_mib("VmHWM:"),
        status_mib("RssAnon:"),
        mummu::vram::memory().map_or(0, |v| v.used >> 20)
    );
}
