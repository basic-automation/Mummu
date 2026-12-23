//! A model answers the same whichever thread asks, whichever thread loaded
//! it, and nothing fails on the device meanwhile (see `mummu::home`).
//!
//! `mummu-serve` answers each request on whichever blocking thread is free.
//! Without a home the first recorded step on another thread is invalidated
//! (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`) and every later launch panics
//! on the device thread; the tokens can still come out right, so this counts
//! the panics too.

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};

use mummu::capture::{DecodeRequest, StepMode, generate};
use mummu::decode::SamplerOptions;
use mummu::home::HOME;
use mummu::onboard::Graph;

static CAPTURE_PANICS: AtomicUsize = AtomicUsize::new(0);

fn answer(g: &Graph, seed: u32, mode: StepMode) -> Vec<u32> {
    let dev = mummu::backend::cuda_device();
    let prompt: Vec<u32> = (0..12 + seed * 9).map(|i| 1000 + seed * 31 + i * 7).collect();
    let opts = SamplerOptions::greedy();
    let req = DecodeRequest { prompt_ids: &prompt, max_tokens: 24, opts: &opts, device: &dev, mode };
    let mut out = Vec::new();
    pollster::block_on(HOME.poll_on(generate(g, req, |t| {
        out.push(t);
        ControlFlow::Continue(())
    }, None)))
    .expect("generate");
    out
}

fn on_a_thread<T: Send>(f: impl FnOnce() -> T + Send) -> std::thread::Result<T> {
    std::thread::scope(|s| s.spawn(f).join())
}

#[test]
#[ignore = "needs local GGUFs (MUMMU_QWEN2_GGUF, MUMMU_LFM2_GGUF, MUMMU_QWEN35_GGUF) + a CUDA card"]
fn a_model_answers_on_any_thread() {
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        let s = p.to_string();
        if s.contains("CAPTURE") || s.contains("SendError") {
            CAPTURE_PANICS.fetch_add(1, Ordering::Relaxed);
        }
        before(p);
    }));
    let mut bad = Vec::new();
    for var in ["MUMMU_QWEN2_GGUF", "MUMMU_LFM2_GGUF", "MUMMU_QWEN35_GGUF"] {
        let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
        let g = on_a_thread(|| {
            HOME.run(|| {
                let dev = mummu::backend::cuda_device();
                let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load");
                ob.graph.static_on.store(true, Ordering::Relaxed);
                // As auto leaves it: forwards run on the graph's own pools.
                for pool in [&ob.graph.pool, &ob.graph.prefill_pool] {
                    let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().expect("pool");
                    *pool.write().expect("unshared") = Some(std::sync::Arc::new(workers));
                }
                Box::new(ob.graph)
            })
        })
        .expect("load thread");
        // Settle the prefill's timing races, on the ordinary path.
        for _ in 0..2 {
            for seed in 0..5 {
                let _ = on_a_thread(|| answer(&g, seed, StepMode::Dynamic));
            }
        }
        for seed in 0..5 {
            let want = on_a_thread(|| answer(&g, seed, StepMode::Dynamic)).expect("the ordinary path answers");
            let got = on_a_thread(|| answer(&g, seed, StepMode::Captured));
            let verdict = match got {
                Ok(got) if got == want => "ok",
                Ok(_) => "OTHER TOKENS",
                Err(_) => "PANICKED",
            };
            eprintln!("{var} request {seed}: {verdict} ({} device failures so far)", CAPTURE_PANICS.load(Ordering::Relaxed));
            if verdict != "ok" {
                bad.push((var, seed, verdict));
            }
        }
    }
    assert_eq!(CAPTURE_PANICS.load(Ordering::Relaxed), 0, "recordings failed on the device");
    assert!(bad.is_empty(), "{bad:?}");
}
