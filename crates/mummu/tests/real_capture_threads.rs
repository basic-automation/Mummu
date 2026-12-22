//! A model answers the same whichever thread asks, whichever thread loaded it.
//!
//! cubecl gives every OS thread its own CUDA stream. A step whose weights
//! belong to another thread's stream gets a fence after each launch, and a
//! fence on a stream that is recording a graph invalidates the recording.
//! `mummu-serve` hits exactly that: each request runs on whichever blocking
//! thread is free.

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;

use mummu::capture::{DecodeRequest, StepMode, generate, on_this_thread};
use mummu::decode::SamplerOptions;
use mummu::onboard::Graph;

fn answer(g: &Graph, mode: StepMode) -> Vec<u32> {
    let dev = mummu::backend::cuda_device();
    let prompt: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    let opts = SamplerOptions::greedy();
    let req = DecodeRequest { prompt_ids: &prompt, max_tokens: 24, opts: &opts, device: &dev, mode };
    let mut out = Vec::new();
    pollster::block_on(on_this_thread(generate(g, req, |t| {
        out.push(t);
        ControlFlow::Continue(())
    }, None)))
    .expect("generate");
    out
}

/// Load on one thread, then answer five times, each on a thread of its own.
/// `on` decides which stream each thread's work goes to.
fn load_here_answer_there(on: fn(&mut (dyn FnMut() + Send))) {
    let path = std::env::var("MUMMU_QWEN2_GGUF").expect("set MUMMU_QWEN2_GGUF");
    let g = std::thread::spawn(move || {
        let mut g = None;
        on(&mut || {
            let dev = mummu::backend::cuda_device();
            let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load");
            ob.graph.static_on.store(true, Ordering::Relaxed);
            g = Some(Box::new(ob.graph));
        });
        g.expect("loaded")
    })
    .join()
    .expect("load thread");
    let ask = |mode| {
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut out = Vec::new();
                on(&mut || out = answer(&g, mode));
                out
            })
            .join()
        })
    };
    // Settle the prefill's timing races, on the ordinary path.
    for _ in 0..2 {
        let _ = ask(StepMode::Dynamic);
    }
    let want = ask(StepMode::Dynamic).expect("the ordinary path answers");
    let mut bad = Vec::new();
    for request in 0..5 {
        let got = ask(StepMode::Captured);
        let ok = got.as_ref().is_ok_and(|g| *g == want);
        eprintln!("request {request}: {}", if ok { "ok" } else if got.is_err() { "PANICKED" } else { "WRONG TOKENS" });
        if !ok {
            bad.push(request);
        }
    }
    assert!(bad.is_empty(), "requests {bad:?} failed");
}

#[test]
#[ignore = "needs a local GGUF (MUMMU_QWEN2_GGUF) + a CUDA card"]
fn each_thread_on_its_own_stream() {
    load_here_answer_there(|f| f());
}

#[test]
#[ignore = "needs a local GGUF (MUMMU_QWEN2_GGUF) + a CUDA card"]
fn every_thread_on_one_stream() {
    load_here_answer_there(|f| burn_fusion::stream::StreamId { value: 1 << 40 }.executes(f));
}
