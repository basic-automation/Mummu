//! The captured decode session a model keeps between requests
//! (`mummu::capture::SessionSlot`): a request that reuses the parked static
//! state and graphs decodes exactly what a fresh session decodes — even
//! after another, longer request left its keys in the state.
//!
//! Needs a CUDA card, a qwen2.5 GGUF (`MUMMU_QWEN2_GGUF`: attention state)
//! and an LFM2 GGUF (`MUMMU_LFM2_GGUF`: short-conv windows too).

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;

use mummu::capture::{DecodeRequest, StepMode, generate};
use mummu::decode::SamplerOptions;
use mummu::onboard::Graph;

fn greedy(g: &Graph, prompt: &[u32], n: usize, dev: &burn::tensor::Device) -> Vec<u32> {
    let opts = SamplerOptions::greedy();
    let req = DecodeRequest { prompt_ids: prompt, max_tokens: n, opts: &opts, device: dev, mode: StepMode::Captured };
    let mut out = Vec::new();
    pollster::block_on(generate(g, req, |t| {
        out.push(t);
        ControlFlow::Continue(())
    }, None))
    .expect("generate");
    out
}

#[test]
#[ignore = "needs a local qwen2.5 GGUF (MUMMU_QWEN2_GGUF) + a CUDA card"]
fn reused_session_decodes_what_a_fresh_one_does() {
    reuse_equals_fresh(&std::env::var("MUMMU_QWEN2_GGUF").expect("MUMMU_QWEN2_GGUF"));
}

/// Recurrent state is seeded into the buffers the parked graphs read, not
/// into new ones.
#[test]
#[ignore = "needs a local LFM2 GGUF (MUMMU_LFM2_GGUF) + a CUDA card"]
fn reused_session_reseeds_recurrent_state() {
    reuse_equals_fresh(&std::env::var("MUMMU_LFM2_GGUF").expect("MUMMU_LFM2_GGUF"));
}

fn reuse_equals_fresh(path: &str) {
    let dev = mummu::backend::cuda_device();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(path), &dev, mummu::onboard::Options::default()).expect("load");
    let g = Box::new(ob.graph);
    g.static_on.store(true, Ordering::Relaxed);
    let short: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    let long: Vec<u32> = (0..300).map(|i| 2000 + (i * 13) % 5000).collect();

    // Settle the prefill's timing races first: the call that races a shape
    // answers with the reference arm, later calls with the winner, and the
    // two sum in another order. Then move the model for a fresh session.
    for _ in 0..2 {
        let _ = greedy(&g, &short, 4, &dev);
        let _ = greedy(&g, &long, 4, &dev);
    }
    let g = Box::new(*g);

    let short_fresh = greedy(&g, &short, 48, &dev);
    // The long request leaves keys past the short prompt in the parked state.
    let long_reused = greedy(&g, &long, 32, &dev);
    let short_reused = greedy(&g, &short, 48, &dev);
    assert_eq!(short_reused, short_fresh, "a reused session decodes what a fresh one does");

    // Moving the model invalidates its parked session: a fresh one.
    let g2 = Box::new(*g);
    let long_fresh = greedy(&g2, &long, 32, &dev);
    assert_eq!(long_reused, long_fresh, "reuse after another prompt decodes what a fresh session does");
}
