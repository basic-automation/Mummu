//! Learned router vs the energy-coverage router on an onboarded LM:
//! `router-eval MODEL.gguf [CALIB.txt] [EVAL.txt] [CLUSTERS]` (32 clusters per layer by default).
//!
//! Calibrates the learned routers ([`mummu::nn::router`]) on CALIB text
//! (keep-all), then at keep fractions 1, 0.75, 0.5, 0.25 reports held-out
//! perplexity on EVAL text and the LM probes ([`mummu::eval::run_probes`])
//! with each router, and the forward time.

use std::path::Path;
use std::time::Instant;

use mummu::models::CausalLm;
use mummu::nn::router;

/// Plain English prose for perplexity (written for this example): the
/// default eval text for every model.
const EVAL_PROSE: &str = "On the morning of the harvest fair, the village woke early. Bakers carried trays of bread across the square while children ran between the stalls, asking what everything cost and buying almost nothing. An old farmer set out baskets of apples and pears, and told anyone who stopped that the summer had been too dry, but that the fruit was sweeter for it. By noon the square was full. A band played near the fountain, and people who had not spoken all year stood together and talked about the weather, the price of feed, and whose daughter was getting married in the spring. In the afternoon the judges walked slowly along the tables, tasting jam and cheese and pie, and writing small notes in a book that nobody else was allowed to read. When the prizes were announced, the farmer with the apples won nothing, and he laughed and said he had expected as much. As the light faded, families packed up their tables and walked home along the river, tired and happy, already planning what they would bring next year.";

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
    let mut ob = mummu::onboard::onboard_gguf(Path::new(&a[1]), &dev, mummu::onboard::Options::default()).expect("onboard");
    // Cluster every FFN (what a lossy keep fraction routes over).
    let want: usize = a.get(4).map_or(32, |v| v.parse().expect("clusters"));
    let id = format!("router-eval-{}", Path::new(&a[1]).file_name().and_then(|f| f.to_str()).unwrap_or("model"));
    mummu::onboard::moe::partition(&mut ob.graph, &id, want);
    let tok = ob.tokenizer.as_ref().expect("tokenizer");
    let g = &ob.graph;
    let pool = mummu::onboard::moe::pool(g).expect("pool");
    let text = |i: usize, d: &str| a.get(i).map_or_else(|| d.to_string(), |p| std::fs::read_to_string(p).expect("text"));
    let calib = text(2, include_str!("../../../README.md"));
    let eval = text(3, EVAL_PROSE);
    let enc = |s: &str, n: usize| tok.encode(s, true).expect("tok").get_ids().iter().copied().take(n).collect::<Vec<u32>>();
    let (cids, eids) = (enc(&calib, 512), enc(&eval, 128));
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
    // Bounded workload: EVAL tokens of perplexity + the probes, 7 settings.
    // Estimate up front from one 8-token decode per setting.
    let settings: Vec<(f32, bool)> = [1.0f32, 0.75, 0.5, 0.25].iter().flat_map(|&k| [(k, false), (k, true), (k, false)]).filter(|&(k, l)| !(k >= 1.0 && l)).collect();
    let mut est = 0f64;
    for &(keep, learned) in &settings {
        router::set(&pool, learned.then(|| routers.clone()));
        pool.set_keep_fraction(keep);
        let t = Instant::now();
        let _ = nll(g, &eids[..9], &dev);
        let per_tok = t.elapsed().as_secs_f64() / 8.0;
        // perplexity tokens + probes (~20 prompts × ~24 tokens).
        est += per_tok * (eids.len() as f64 + 20.0 * 24.0);
    }
    eprintln!("estimated eval time: {:.0} min ({} settings, {} ppl tokens + probes)", est / 60.0, settings.len(), eids.len());
    // (router, mean-fill recovery): energy, learned, energy + fill.
    for keep in [1.0f32, 0.75, 0.5, 0.25] {
        for (learned, filled) in [(false, false), (true, false), (false, true)] {
            if keep >= 1.0 && (learned || filled) {
                continue;
            }
            router::set(&pool, learned.then(|| routers.clone()));
            router::set_fill(&pool, filled.then_some(&routers[..]));
            pool.set_keep_fraction(keep);
            let t = Instant::now();
            let n = nll(g, &eids, &dev);
            let dt = t.elapsed().as_secs_f64();
            let p = score(mummu::eval::run_probes(g, tok, &dev).expect("probes"));
            println!("keep {keep:.2} {:11}: ppl {:.3} probes {p} eval time {dt:.1}s", match (learned, filled) { (true, _) => "learned", (_, true) => "energy+fill", _ => "energy" }, n.exp());
        }
    }
}
