//! Decode tok/s of an onboarded GGUF graph on CUDA, Dynamic vs Static vs
//! Captured, with greedy-token agreement against the dynamic arm.
//!
//! `decode-race <gguf> [gen] [reps] [modes: dsc] [prompt]`
use std::time::Instant;

use mummu::capture::StepMode;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let ngen: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let modes = a.get(4).cloned().unwrap_or_else(|| "dc".into());
    #[cfg(feature = "cuda")]
    let device = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let device = mummu::backend::gpu_device();
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(path, &device, mummu::onboard::Options::default()).expect("load");
    eprintln!("load {:.1}s", t.elapsed().as_secs_f64());
    let tok = ob.tokenizer.expect("tok");
    let g = ob.graph;
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    let ask = a.get(5).cloned().unwrap_or_else(|| "Write a short paragraph about the history of the printing press.".into());
    let text = format!("<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n");
    let text = text.as_str();
    let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
    let mut reference: Option<Vec<u32>> = None;
    let mut rates: Vec<(char, Vec<f64>)> = modes.chars().map(|c| (c, Vec::new())).collect();
    // Warm each mode once, then alternate reps.
    for r in 0..=reps {
        for (c, v) in &mut rates {
            let mode = match c {
                'd' => StepMode::Dynamic,
                's' => StepMode::Static,
                _ => StepMode::Captured,
            };
            let run = |n: usize| {
                let t = Instant::now();
                let ids = if mode == StepMode::Dynamic {
                    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
                    rt.block_on(mummu::models::generate_constrained(&g, &prompt, n, &mummu::decode::SamplerOptions::greedy(), &device, |_| std::ops::ControlFlow::Continue(()), None)).expect("gen").ids
                } else {
                    let greedy = mummu::decode::SamplerOptions::greedy();
                    let req = mummu::capture::DecodeRequest { prompt_ids: &prompt, max_tokens: n, opts: &greedy, device: &device, mode };
                    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
                    rt.block_on(mummu::capture::generate(&g, req, |_| std::ops::ControlFlow::Continue(()), None)).expect("gen").ids
                };
                let dt = t.elapsed().as_secs_f64();
                (ids, t.elapsed().as_secs_f64())
            };
            let (short_ids, ts) = run(ngen / 4);
            let (ids, tl) = run(ngen);
            let dt = (tl - ts) / (ids.len() - short_ids.len()) as f64 * ids.len() as f64;
            if r == 0 {
                match &reference {
                    None => reference = Some(ids.clone()),
                    Some(rf) => {
                        let same = rf.iter().zip(&ids).take_while(|(x, y)| x == y).count();
                        eprintln!("mode {c}: agrees with first mode for {same}/{} tokens", rf.len());
                    }
                }
                continue;
            }
            v.push(ids.len() as f64 / dt);
        }
    }
    for (c, mut v) in rates {
        v.sort_by(f64::total_cmp);
        println!("mode {c}: median {:.1} tok/s (steady decode) {:?}", v[v.len() / 2], v.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
    }
    if let Some(rf) = reference {
        println!("text: {:?}", tok.decode(&rf[..rf.len().min(40)], false).unwrap_or_default());
    }
}
