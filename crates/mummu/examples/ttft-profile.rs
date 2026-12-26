//! First-request TTFT for one GGUF on one device, through the real driver
//! (`capture::generate_auto`), after the same load + `tune_graph` a server
//! does. Times `tune_graph` (load-side cost), then each listed prompt length
//! once, in order, as a first request of that length, then the same list
//! again (steady state).
//!
//! `ttft-profile <gguf> <cpu|cuda> [len,len,...]`

use std::time::Instant;

fn synth(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 100 + (i * 37) % 5000).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let dev = match a.get(2).map_or("cuda", String::as_str) {
        "cpu" => mummu::backend::cpu_device(),
        _ => mummu::backend::cuda_device(),
    };
    let lens: Vec<usize> = a
        .get(3)
        .map_or("128,300,512,77,1000", String::as_str)
        .split(',')
        .map(|s| s.parse().expect("length"))
        .collect();
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    println!("onboard {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let t = Instant::now();
    mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev).expect("tune_graph");
    println!("tune_graph {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let ttft = |n: usize| {
        let p = synth(n);
        let t = Instant::now();
        let mut first = None;
        rt.block_on(mummu::capture::generate_auto(
            &g,
            &p,
            1,
            &mummu::decode::SamplerOptions::greedy(),
            &dev,
            |_| {
                first.get_or_insert_with(|| t.elapsed().as_secs_f64() * 1e3);
                std::ops::ControlFlow::Break(())
            },
            None,
        ))
        .expect("generate_auto");
        first.unwrap_or_else(|| t.elapsed().as_secs_f64() * 1e3)
    };
    for pass in ["first", "steady"] {
        for &n in &lens {
            println!("{pass} n {n}: ttft {:.1} ms", ttft(n));
        }
        // A step of the same driver: 65 tokens less the first.
        let (p, t) = (synth(lens[0]), Instant::now());
        let (mut n, mut first) = (0, 0.0);
        rt.block_on(mummu::capture::generate_auto(&g, &p, 65, &mummu::decode::SamplerOptions::greedy(), &dev, |_| {
            n += 1;
            if n == 1 {
                first = t.elapsed().as_secs_f64();
            }
            std::ops::ControlFlow::Continue(())
        }, None))
        .expect("generate_auto");
        println!("{pass} decode: {:.2} ms a token over {n}", (t.elapsed().as_secs_f64() - first) * 1e3 / f64::from((n - 1).max(1)));
    }
}
