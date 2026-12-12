//! Learned router vs the energy-coverage router on an onboarded LM:
//! `router-eval MODEL.gguf [CALIB.txt] [EVAL.txt]`.
//!
//! Calibrates the learned routers ([`mummu::nn::router`]) on CALIB text
//! (keep-all), then at keep fractions 1, 0.75, 0.5, 0.25 reports held-out
//! perplexity on EVAL text and the LM probes ([`mummu::eval::run_probes`])
//! with each router, and the forward time.

use std::path::Path;
use std::time::Instant;

use mummu::models::CausalLm;
use mummu::nn::router;

fn nll<M: CausalLm>(m: &M, ids: &[u32], dev: &burn::tensor::Device) -> f64 {
    let mut c = m.new_cache();
    let mut sum = 0f64;
    let mut logits = m.forward(&ids[..1], 0, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    for (i, &t) in ids.iter().enumerate().skip(1) {
        let mx = logits.iter().copied().fold(f32::MIN, f32::max);
        let lse = mx + logits.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        sum += f64::from(lse - logits[t as usize]);
        logits = m.forward(&[t], i, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    }
    sum / (ids.len() - 1) as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    // SAFETY: single-threaded, before other threads read the env.
    unsafe { std::env::set_var("MUMMU_AUTO", "off") };
    let dev = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(Path::new(&a[1]), &dev, mummu::onboard::Options::default()).expect("onboard");
    let tok = ob.tokenizer.as_ref().expect("tokenizer");
    let g = &ob.graph;
    let pool = mummu::onboard::moe::pool(g).expect("pool");
    let text = |i: usize, d: &str| a.get(i).map_or_else(|| d.to_string(), |p| std::fs::read_to_string(p).expect("text"));
    let calib = text(2, include_str!("../../../README.md"));
    let eval = text(3, include_str!("../../../docs/onboarding.md"));
    let enc = |s: &str, n: usize| tok.encode(s, false).expect("tok").get_ids().iter().copied().take(n).collect::<Vec<u32>>();
    let (cids, eids) = (enc(&calib, 512), enc(&eval, 256));
    pool.set_keep_fraction(1.0);
    let t0 = Instant::now();
    router::begin_calibration();
    let mut c = g.new_cache();
    for ch in cids.chunks(128).enumerate() {
        let _ = g.forward(ch.1, ch.0 * 128, &mut c, &dev);
    }
    let routers = router::fit(&pool, pool.num_layers(), 1e-3);
    eprintln!("calibrated {} layers on {} tokens ({:.0}s)", routers.iter().flatten().count(), cids.len(), t0.elapsed().as_secs_f64());
    let score = |o: mummu::auto::Output| match o {
        mummu::auto::Output::Task { correct } => format!("{}/{}", correct.iter().filter(|c| **c).count(), correct.len()),
        _ => "?".into(),
    };
    for keep in [1.0f32, 0.75, 0.5, 0.25] {
        for learned in [false, true] {
            if keep >= 1.0 && learned {
                continue;
            }
            router::set(&pool, learned.then(|| routers.clone()));
            pool.set_keep_fraction(keep);
            let t = Instant::now();
            let n = nll(g, &eids, &dev);
            let dt = t.elapsed().as_secs_f64();
            let p = score(mummu::eval::run_probes(g, tok, &dev).expect("probes"));
            println!("keep {keep:.2} {:8}: ppl {:.3} probes {p} eval time {dt:.1}s", if learned { "learned" } else { "energy" }, n.exp());
        }
    }
}
