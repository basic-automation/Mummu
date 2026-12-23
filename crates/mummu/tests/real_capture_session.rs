//! The captured decode session a model keeps between requests
//! (`mummu::capture::SessionSlot`): a request that reuses the parked static
//! state and graphs decodes exactly what a fresh session decodes — even
//! after another, longer request left its keys in the state.
//!
//! Needs a CUDA card and one GGUF per kind of per-request state: qwen2.5
//! (`MUMMU_QWEN2_GGUF`, attention), LFM2 (`MUMMU_LFM2_GGUF`, short-conv
//! windows) and qwen3.5 (`MUMMU_QWEN35_GGUF`, `DeltaNet`). `OLMoE`
//! (`MUMMU_OLMOE_GGUF`) adds a step that routes to experts.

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

/// Every kind of per-request state a graph can hold, each on a model that
/// has it. A new kind belongs in this list.
#[test]
#[ignore = "needs local GGUFs (MUMMU_QWEN2_GGUF, MUMMU_LFM2_GGUF, MUMMU_QWEN35_GGUF) + a CUDA card"]
fn a_reused_session_decodes_what_a_fresh_one_does_for_every_state_kind() {
    let mut bad = Vec::new();
    for (kind, var) in [("attention", "MUMMU_QWEN2_GGUF"), ("short conv", "MUMMU_LFM2_GGUF"), ("DeltaNet", "MUMMU_QWEN35_GGUF")] {
        let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
        let ok = std::panic::catch_unwind(|| reuse_equals_fresh(&path)).is_ok();
        eprintln!("state kind {kind}: {}", if ok { "ok" } else { "WRONG" });
        if !ok {
            bad.push(kind);
        }
    }
    assert!(bad.is_empty(), "a reused session answered from the previous request's state: {bad:?}");
}

/// A step that routes to experts records too, once all of them are on the
/// card: it decodes what the ordinary step decodes, reused or fresh.
#[test]
#[ignore = "needs a local GGUF (MUMMU_OLMOE_GGUF) + a CUDA card with room for it"]
fn a_routed_step_is_recorded_and_decodes_what_the_ordinary_one_does() {
    use mummu::models::CausalLm as _;
    let path = std::env::var("MUMMU_OLMOE_GGUF").expect("set MUMMU_OLMOE_GGUF");
    let dev = mummu::backend::cuda_device();
    let g = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load").graph;
    for n in &g.nodes {
        if let mummu::onboard::ir::Block::Routed(r) = &n.block {
            r.pool.set_device_routed(true);
        }
    }
    assert!(g.static_capturable(&dev), "every expert on the card, routed there");
    let prompt: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    // The ordinary step's tokens, and how sure it was of each.
    let mut cache = g.new_cache();
    let (mut want, mut margin) = (Vec::new(), Vec::new());
    let mut row = g.forward(&prompt, 0, &mut cache, &dev);
    for i in 0..48 {
        let v = row.into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
        let mut best = [(f32::MIN, 0u32); 2];
        for (id, &x) in (0u32..).zip(&v) {
            if x > best[0].0 {
                best = [(x, id), best[0]];
            } else if x > best[1].0 {
                best[1] = (x, id);
            }
        }
        want.push(best[0].1);
        margin.push(best[0].0 - best[1].0);
        row = g.forward(&[best[0].1], prompt.len() + i, &mut cache, &dev);
    }
    g.static_on.store(true, Ordering::Relaxed);
    let got = greedy(&g, &prompt, 48, &dev);
    // Another summation order may tip a tie, nothing else.
    if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
        assert!(margin[i] < 0.05, "token {i}: {} instead of {}, by a margin of {}", got[i], want[i], margin[i]);
    }
    assert!(!got.is_empty());
    assert_eq!(greedy(&g, &prompt, 48, &dev), got, "a reused recording");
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

    // Requests that fit the recorded graph replay it as it is: nothing is
    // recorded or grown in between, so it sees the new request only if the
    // state was written into the buffers it recorded.
    let others: Vec<Vec<u32>> = (1..4).map(|k| (0..12 + k).map(|i| 3000 * k + i * 11).collect()).collect();
    let reused: Vec<Vec<u32>> = others.iter().map(|p| greedy(&g, p, 24, &dev)).collect();

    // Moving the model invalidates its parked session: a fresh one.
    let g2 = Box::new(*g);
    let long_fresh = greedy(&g2, &long, 32, &dev);
    assert_eq!(long_reused, long_fresh, "reuse after another prompt decodes what a fresh session does");
    let mut g = g2;
    for (p, reused) in others.iter().zip(&reused) {
        g = Box::new(*g);
        assert_eq!(*reused, greedy(&g, p, 24, &dev), "a replayed graph reads the new request's state");
    }
}
