//! What a window on some layers saves at long contexts.
//!
//! `window-gain <gguf> <cpu|cuda> [window=2048] [every=2]`
//!
//! Every `every`th attention layer sees the last `window` keys only. Times
//! one decode step (the recorded one on a card) and the whole prompt, with
//! and without, in turns.
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use mummu::capture::StaticDecode as _;
use mummu::models::CausalLm as _;
use mummu::onboard::Graph;
use mummu::onboard::ir::Block;

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let card = a[2] != "cpu";
    let arg = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (window, every) = (arg(3, 2048), arg(4, 2));
    #[cfg(feature = "cuda")]
    let gpu = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let gpu = mummu::backend::gpu_device();
    let dev = if card { gpu } else { mummu::backend::cpu_device() };
    let load = || mummu::onboard::onboard_gguf(&std::path::PathBuf::from(&a[1]), &dev, mummu::onboard::Options::default()).expect("load");
    let (plain, mut windowed) = (load(), load().graph);
    let text = plain.tokenizer.expect("tokenizer").encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let mut layer = 0;
    for n in &mut windowed.nodes {
        if let Block::Attn { window: w, .. } = &mut n.block {
            if layer % every == 0 {
                *w = Some(w.map_or(window, |x| x.min(window)));
            }
            layer += 1;
        }
    }
    let graphs: [Graph; 2] = [plain.graph, windowed];
    let int = mummu::backend::int_dtype(&dev);
    for g in &graphs {
        g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut warm = g.new_cache();
        for i in 0..64 {
            let _ = g.forward(&[100], i, &mut warm, &dev).into_data();
        }
    }
    for have in [4000usize, 8000] {
        let ids: Vec<u32> = text.iter().copied().cycle().take(have).collect();
        let mut prompt = [Vec::new(), Vec::new()];
        let mut caches = Vec::new();
        for round in 0..3 {
            for (k, g) in graphs.iter().enumerate() {
                let mut c = g.new_cache();
                let t = Instant::now();
                let _ = g.forward(&ids, 0, &mut c, &dev).into_data();
                prompt[k].push(t.elapsed().as_secs_f64() * 1e3);
                if round == 2 {
                    caches.push(c);
                }
            }
        }
        let mut took = [Vec::new(), Vec::new()];
        if card {
            let len = (have + 1).next_power_of_two();
            let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![100i32], [1, 1]), (&dev, int));
            let positions = Tensor::<1, Int>::from_data(TensorData::new(vec![have as i32], [1]), (&dev, int));
            let mut states: Vec<_> = graphs
                .iter()
                .zip(&caches)
                .map(|(g, c)| {
                    let mut st = g.static_state(1, len, &dev);
                    g.seed_static(&mut st, 0, c);
                    st
                })
                .collect();
            let mut arms = Vec::new();
            for (g, st) in graphs.iter().zip(&mut states) {
                for _ in 0..4 {
                    let _ = g.forward_static(&tokens, &positions, st, len).into_data();
                }
                let graph = burn::tensor::capture(&dev, || g.forward_static(&tokens, &positions, st, len));
                assert!(graph.is_hardware());
                arms.push(graph);
            }
            for i in 0..600 {
                let k = i / 10 % 2;
                let _ = Device::sync(&dev);
                let t = Instant::now();
                // SAFETY: every buffer the graph touched is alive here; one thread.
                let _ = unsafe { arms[k].replay() };
                let _ = Device::sync(&dev);
                took[k].push(t.elapsed().as_secs_f64() * 1e3);
            }
        } else {
            for i in 0..40 {
                for (k, g) in graphs.iter().enumerate() {
                    let t = Instant::now();
                    let _ = g.forward(&[100], have + i, &mut caches[k], &dev).into_data();
                    took[k].push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let ([p0, p1], [s0, s1]) = (prompt.map(med), took.map(med));
        println!("WINDOW_GAIN {} have {have} window {window} on 1/{every}: step {s0:.3} -> {s1:.3} ms ({:+.1} %), prompt {p0:.0} -> {p1:.0} ms ({:+.1} %)", a[2], (s0 / s1 - 1.0) * 100.0, (p0 / p1 - 1.0) * 100.0);
    }
}
