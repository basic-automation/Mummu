//! Does a parked captured decode session slow the ordinary forward?
//!
//! `forward-after-capture <gguf> [reps=3]`: on CUDA, times the ordinary
//! greedy tg128 loop (as `compete`'s `tg128_forward_tps`) fresh, after a
//! captured generation has parked its session, and after the session is
//! cleared; alternating, `reps` times.
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |x| x.0 as u32)
}

fn main() {
    use mummu::models::CausalLm as _;
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let reps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    #[cfg(feature = "cuda")]
    let dev = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let dev = mummu::backend::gpu_device();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let g = ob.graph;
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    let row = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
    let tg = || {
        let mut c = g.new_cache();
        let mut id = argmax(&row(g.forward(&[100], 0, &mut c, &dev)));
        let t = Instant::now();
        for i in 0..128 {
            id = argmax(&row(g.forward(&[id], 1 + i, &mut c, &dev)));
        }
        128.0 / t.elapsed().as_secs_f64()
    };
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let p = tok.encode("Once upon a time", false).unwrap().get_ids().to_vec();
    let drive = || {
        rt.block_on(mummu::capture::generate_auto(&g, &p, 129, &mummu::decode::SamplerOptions::greedy(), &dev, |_| std::ops::ControlFlow::Continue(()), None)).ok();
    };
    let synth = |n: usize| (0..n).map(|i| 1000 + (i as u32 * 7919) % 20000).collect::<Vec<u32>>();
    let ttft = |n: usize| {
        let p = synth(n);
        rt.block_on(mummu::capture::generate_auto(&g, &p, 1, &mummu::decode::SamplerOptions::greedy(), &dev, |_| std::ops::ControlFlow::Break(()), None)).ok();
    };
    let prefill = |n: usize| {
        let mut c = g.new_cache();
        let _ = row(g.forward(&synth(n), 0, &mut c, &dev));
    };
    for n in [128, 512, 4096] {
        prefill(n);
    }
    tg();
    // Part 1: the parked session alone.
    for r in 0..reps {
        g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
        g.decode_session.clear();
        let fresh = tg();
        drive();
        let parked = tg();
        g.decode_session.clear();
        let cleared = tg();
        println!("rep {r}: fresh {fresh:.1} parked {parked:.1} cleared {cleared:.1} tok/s");
    }
    // Part 2: compete's whole sequence (TTFT 128/512, prefill, two driver
    // runs, then the bare loop) with the static step on vs off.
    for r in 0..reps {
        for on in [true, false] {
            g.static_on.store(on, std::sync::atomic::Ordering::Relaxed);
            g.decode_session.clear();
            ttft(128);
            ttft(512);
            for n in [128, 512, 4096] {
                prefill(n);
            }
            drive();
            drive();
            let after = tg();
            g.decode_session.clear();
            let cleared = tg();
            println!("seq rep {r} static {on}: bare tg128 {after:.1} tok/s, after clearing the session {cleared:.1}");
        }
    }
}
