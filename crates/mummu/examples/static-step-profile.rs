//! Where one captured decode step's time goes, without nsys/ncu.
//!
//! `static-step-profile <gguf> [bucket=256] [replays=300]`
//!
//! Loads the graph on the accelerator, prefills a short prompt, seeds the
//! static state and captures the step as the decode driver does, then reports
//! the step run op by op and replayed (each with a device sync). The rate a
//! request gets, with the pick and its readback, is `examples/decode-race`.
//!
//! With `CUBECL_DEBUG_LOG=<file> CUBECL_DEBUG_OPTION=profile-full` (cubecl's
//! own kernel logger) it also runs one uncaptured static step and prints the
//! kernels of exactly that step: count per kernel and, where the logger
//! times them, the summed device time.
use std::collections::BTreeMap;
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use mummu::capture::StaticDecode as _;
use mummu::models::CausalLm as _;

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let len: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let replays: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(300);
    #[cfg(feature = "cuda")]
    let dev = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let dev = mummu::backend::gpu_device();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let g = ob.graph;
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(g.static_capturable(&dev), "this graph has no capturable static step");
    let ids = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let mut cache = g.new_cache();
    let _ = g.forward(&ids, 0, &mut cache, &dev).into_data();
    let mut st = g.static_state(1, len.max(256) * 2, &dev);
    g.seed_static(&mut st, 0, &cache);
    let int = mummu::backend::int_dtype(&dev);
    let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![100i32], [1, 1]), (&dev, int));
    let positions = Tensor::<1, Int>::from_data(TensorData::new(vec![ids.len() as i32], [1]), (&dev, int));

    // Settle, then log one uncaptured step.
    for _ in 0..4 {
        let out = g.forward_static(&tokens, &positions, &mut st, len);
        let _ = Device::sync(&dev);
        drop(out);
    }
    if let Ok(log) = std::env::var("CUBECL_DEBUG_LOG") {
        let pause = || std::thread::sleep(std::time::Duration::from_millis(500));
        pause();
        let before = std::fs::read(&log).map_or(0, |b| b.len());
        let out = g.forward_static(&tokens, &positions, &mut st, len);
        let _ = Device::sync(&dev);
        drop(out);
        pause();
        let text = String::from_utf8_lossy(&std::fs::read(&log).unwrap_or_default()[before..]).to_string();
        std::fs::write(format!("{log}.step"), &text).ok();
        let mut by: BTreeMap<String, usize> = BTreeMap::new();
        for l in text.lines() {
            *by.entry(l.chars().filter(|c| !c.is_ascii_digit()).take(160).collect()).or_default() += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        println!("kernel log of one static step ({} lines, saved to {log}.step):", text.lines().count());
        for (k, n) in v.iter().take(60) {
            println!("{n:>5}  {k}");
        }
    }

    // Host cost of submitting the uncaptured step.
    let mut un = Vec::new();
    for _ in 0..20 {
        let t = Instant::now();
        let out = g.forward_static(&tokens, &positions, &mut st, len);
        let _ = Device::sync(&dev);
        un.push(t.elapsed().as_secs_f64() * 1e3);
        drop(out);
    }

    let mut graph = burn::tensor::capture(&dev, || g.forward_static(&tokens, &positions, &mut st, len));
    assert!(graph.is_hardware(), "the step replays as a hardware graph");
    let r: Vec<f64> = (0..replays)
        .map(|_| {
            let _ = Device::sync(&dev);
            let t = Instant::now();
            // SAFETY: every buffer the graph touched is alive here; one thread.
            let _ = unsafe { graph.replay() };
            let _ = Device::sync(&dev);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    println!("STEP_PROFILE bucket {len}: uncaptured step {:.3} ms, captured replay {:.3} ms", med(un), med(r));
}
