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
    g.static_on().store(true, std::sync::atomic::Ordering::Relaxed);
    let ids = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let int = mummu::backend::int_dtype(&dev);
    let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![100i32], [1, 1]), (&dev, int));
    let positions = Tensor::<1, Int>::from_data(TensorData::new(vec![ids.len() as i32], [1]), (&dev, int));
    // Where the layers route is raced on ordinary tokens first; a step that
    // still races cannot be recorded.
    let mut cache = g.new_cache();
    let _ = g.forward(&ids, 0, &mut cache, &dev).into_data();
    for i in 0..32 {
        let _ = g.forward(&[100], ids.len() + i, &mut cache, &dev).into_data();
    }
    drop(cache);
    assert!(g.static_capturable(&dev), "this graph has no capturable static step");
    let state = || {
        let mut cache = g.new_cache();
        let _ = g.forward(&ids, 0, &mut cache, &dev).into_data();
        let mut st = g.static_state(1, len.max(256) * 2, &dev);
        g.seed_static(&mut st, 0, &cache);
        st
    };
    // The products in launches of their own, and with their neighbours in them.
    let mut arms = [("apart", state()), ("framed", state())];
    let step = |name: &str, st: &mut mummu::onboard::static_step::GraphStatic| {
        let mut run = || g.forward_static(&tokens, &positions, &[(100, ids.len())], st, len);
        if name == "apart" { mummu::nn::framed_gpu::without(run) } else { run() }
    };
    let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
    let first = arms.each_mut().map(|(name, st)| host(step(name, st)));
    let scale = first[0].iter().fold(0f32, |m, v| m.max(v.abs()));
    let off = first[0].iter().zip(&first[1]).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    println!("logits: largest {scale:.2}, the arms differ by at most {off:.2e}");

    // Settle, then log one uncaptured step.
    for (name, st) in &mut arms {
        for _ in 0..4 {
            let out = step(name, st);
            let _ = Device::sync(&dev);
            drop(out);
        }
        let Ok(log) = std::env::var("CUBECL_DEBUG_LOG") else { continue };
        let pause = || std::thread::sleep(std::time::Duration::from_millis(500));
        pause();
        let before = std::fs::read(&log).map_or(0, |b| b.len());
        let out = step(name, st);
        let _ = Device::sync(&dev);
        drop(out);
        pause();
        let text = String::from_utf8_lossy(&std::fs::read(&log).unwrap_or_default()[before..]).to_string();
        std::fs::write(format!("{log}.{name}"), &text).ok();
        // One table row per launch: `| time | kernel...`.
        let mut by: BTreeMap<String, usize> = BTreeMap::new();
        for l in text.lines().filter(|l| l.starts_with("| ") && l.contains("s ")) {
            let kernel = l.split('|').nth(2).unwrap_or(l).trim();
            *by.entry(kernel.chars().take(110).collect()).or_default() += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        println!("{name}: {} launches in one step (log: {log}.{name})", v.iter().map(|k| k.1).sum::<usize>());
        for (k, n) in v.iter().take(40) {
            println!("{n:>5}  {k}");
        }
    }

    // Host cost of submitting the uncaptured step.
    let un = arms.each_mut().map(|(name, st)| {
        let times = (0..20).map(|_| {
            let t = Instant::now();
            let out = step(name, st);
            let _ = Device::sync(&dev);
            drop(out);
            t.elapsed().as_secs_f64() * 1e3
        });
        med(times.collect())
    });

    let mut graphs = arms.each_mut().map(|(name, st)| {
        let graph = burn::tensor::capture(&dev, || step(name, st));
        assert!(graph.is_hardware(), "the step replays as a hardware graph");
        graph
    });
    let mut took = [Vec::new(), Vec::new()];
    // In turns, so both meet the same clocks.
    for i in 0..2 * replays {
        let a = (i / 10) % 2;
        let _ = Device::sync(&dev);
        let t = Instant::now();
        // SAFETY: every buffer the graph touched is alive here; one thread.
        let _ = unsafe { graphs[a].replay() };
        let _ = Device::sync(&dev);
        took[a].push(t.elapsed().as_secs_f64() * 1e3);
    }
    let took = took.map(med);
    for (i, name) in ["apart", "framed"].iter().enumerate() {
        println!("STEP_PROFILE bucket {len} {name}: uncaptured step {:.3} ms, captured replay {:.3} ms", un[i], took[i]);
    }

    // Replays queued behind one another: what a further one adds is the time
    // the device works on a step, the rest of a single one's is spent around it.
    for (i, name) in ["apart", "framed"].iter().enumerate() {
        let mut batch = |n: usize| {
            med((0..30)
                .map(|_| {
                    let _ = Device::sync(&dev);
                    let t = Instant::now();
                    // SAFETY: as above.
                    (0..n).for_each(|_| drop(unsafe { graphs[i].replay() }.clone()));
                    let handed = t.elapsed().as_secs_f64() * 1e3;
                    let _ = Device::sync(&dev);
                    if n == 1 { handed } else { t.elapsed().as_secs_f64() * 1e3 }
                })
                .collect())
        };
        let (handed, two, ten) = (batch(1), batch(2), batch(10));
        println!("STEP_PROFILE bucket {len} {name}: device time {:.3} ms a step, around one {:.3} ms, submitting one {handed:.3} ms", (ten - two) / 8.0, two - (ten - two) / 4.0);
    }
}
