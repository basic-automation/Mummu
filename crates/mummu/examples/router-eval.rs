//! Learned router vs the energy-coverage router on an onboarded LM:
//! `router-eval MODEL.gguf [CALIB.txt] [EVAL.txt] [CLUSTERS]` (32 clusters per layer by default; `-` keeps a default text).
//!
//! Calibrates the learned routers ([`mummu::nn::router`]) on CALIB text
//! (keep-all), then at keep fractions 1, 0.75, 0.5, 0.25 reports held-out
//! perplexity on EVAL text and the LM probes ([`mummu::eval::run_probes`])
//! with each router, and the forward time.
//!
//! `--neuron[=GROUPS]` runs the training-free neuron-sparsity suite
//! ([`mummu::nn::neuron_sparse`]) instead: GROUPS is a comma list of
//! `oc` (oracle clusters), `on` (oracle neurons), `gate` (gate threshold),
//! `gate-edges` (first/last 2 layers dense), `up`, `prod` (|SiLU(g)⊙u|),
//! `up-hot`/`prod-hot` (+10% always-on neurons), `input`, `wina`,
//! `prompt` (per-prompt sets); all by default. A group
//! `pred:SPEC` adds Prox-style two-stage predictor runs
//! ([`mummu::nn::neuron_sparse::Mode::Predict`]) at 40/50/60% skipped; SPEC
//! is `+`-joined `bN` (shadow bits, 0 = exact), `rN` (low-rank), `xF` (input
//! fraction), `onF` (always-on fraction), `edges`, `w` (whitened SVD,
//! SVDP), `g` (gate-only score), `cF` (F×k candidates, exact rerank), `kF/F/..` (keep fractions,
//! default 0.6/0.5/0.4), e.g. `pred:b2+x0.5+on0.1`. Predict rows also report
//! recall of the oracle top-k, kept |a| mass vs oracle, the estimator's
//! cost as a share of dense FFN MACs and bytes, and the net skipped share.
//! `--calib-tokens=N` calibrates on N tokens of CALIB (default 512). Reports ppl over every token
//! (token-by-token), ppl over tokens 32.. after a 32-token batched prefill
//! (the per-prompt modes' setting), probes and the FFN FLOP share skipped.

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
    let all: Vec<String> = std::env::args().collect();
    let neuron = all.iter().find_map(|s| s.strip_prefix("--neuron").map(|r| r.trim_start_matches('=').to_string()));
    let a: Vec<String> = all.into_iter().filter(|s| !s.starts_with("--")).collect();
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
    let text = |i: usize, d: &str| a.get(i).filter(|p| *p != "-").map_or_else(|| d.to_string(), |p| std::fs::read_to_string(p).expect("text"));
    let calib = text(2, include_str!("../../../README.md"));
    let eval = text(3, EVAL_PROSE);
    let enc = |s: &str, n: usize| tok.encode(s, true).expect("tok").get_ids().iter().copied().take(n).collect::<Vec<u32>>();
    let ncal: usize = std::env::args().find_map(|s| s.strip_prefix("--calib-tokens=").map(|v| v.parse().expect("calib tokens"))).unwrap_or(512);
    let (cids, eids) = (enc(&calib, ncal), enc(&eval, 128));
    pool.set_keep_fraction(1.0);
    if let Some(groups) = neuron {
        neuron_suite(g, &pool, tok, &cids, &eids, &groups, &dev);
        return;
    }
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

/// Per-token NLLs: token-by-token from 0 (`prefill` 0), or after one batched
/// forward over the first `prefill` tokens (their losses are not returned).
fn nlls<M: CausalLm>(m: &M, ids: &[u32], prefill: usize, dev: &burn::tensor::Device) -> Vec<f64> {
    let mut c = m.new_cache();
    let p = prefill.max(1);
    let mut out = Vec::new();
    let mut logits = m.forward(&ids[..p], 0, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    for (i, &t) in ids.iter().enumerate().skip(p) {
        let mx = logits.iter().copied().fold(f32::MIN, f32::max);
        let lse = mx + logits.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        out.push(f64::from(lse - logits[t as usize]));
        logits = m.forward(&[t], i, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    }
    out
}

fn neuron_suite(g: &mummu::onboard::ir::Graph, pool: &mummu::nn::ExpertPool, tok: &tokenizers::Tokenizer, cids: &[u32], eids: &[u32], groups: &str, dev: &burn::tensor::Device) {
    use mummu::nn::neuron_sparse::{self as ns, Mode};
    let on = |k: &str| groups.is_empty() || groups.split(',').any(|g| g == k);
    let t0 = Instant::now();
    ns::begin_calibration(pool);
    let mut c = g.new_cache();
    for ch in cids.chunks(128).enumerate() {
        let _ = g.forward(ch.1, ch.0 * 128, &mut c, dev);
    }
    ns::end_calibration(pool);
    eprintln!("calibrated thresholds on {} tokens ({:.0}s)", cids.len(), t0.elapsed().as_secs_f64());
    let mut modes: Vec<Option<Mode>> = vec![None];
    for k in [0.75f32, 0.5, 0.25] {
        if on("oc") { modes.push(Some(Mode::OracleClusters(k))); }
    }
    for k in [0.75f32, 0.5, 0.25] {
        if on("on") { modes.push(Some(Mode::OracleNeurons(k))); }
    }
    use ns::Signal;
    let thr = [
        ("gate", Signal::Gate, false, 0.0),
        ("gate-edges", Signal::Gate, true, 0.0),
        ("up", Signal::Up, false, 0.0),
        ("prod", Signal::Product, false, 0.0),
        ("up-hot", Signal::Up, false, 0.1),
        ("prod-hot", Signal::Product, false, 0.1),
        ("input", Signal::Input, false, 0.0),
        ("wina", Signal::Wina, false, 0.0),
    ];
    for (grp, signal, dense_edges, always_on) in thr {
        for sparsity in [0.25f32, 0.4, 0.5, 0.6] {
            if on(grp) { modes.push(Some(Mode::Threshold { signal, sparsity, dense_edges, always_on })); }
        }
    }
    for k in [0.75f32, 0.5, 0.25] {
        if on("prompt") { modes.push(Some(Mode::PerPrompt(k))); }
    }
    for spec in groups.split(',').filter_map(|g| g.strip_prefix("pred:")) {
        let mut est = ns::Estimator { bits: 0, rank: 0, input_keep: 1.0, whiten: false, gate_only: false, candidates: 0.0 };
        let (mut always_on, mut dense_edges, mut keeps) = (0.0f32, false, vec![0.6f32, 0.5, 0.4]);
        for p in spec.split('+') {
            if let Some(v) = p.strip_prefix("on") { always_on = v.parse().expect("on"); }
            else if p == "edges" { dense_edges = true; }
            else if p == "w" { est.whiten = true; }
            else if p == "g" { est.gate_only = true; }
            else if let Some(v) = p.strip_prefix('c') { est.candidates = v.parse().expect("candidates"); }
            else if let Some(v) = p.strip_prefix('b') { est.bits = v.parse().expect("bits"); }
            else if let Some(v) = p.strip_prefix('r') { est.rank = v.parse().expect("rank"); }
            else if let Some(v) = p.strip_prefix('x') { est.input_keep = v.parse().expect("input fraction"); }
            else if let Some(v) = p.strip_prefix('k') { keeps = v.split('/').map(|k| k.parse().expect("keep")).collect(); }
            else { panic!("pred spec part {p}"); }
        }
        for &keep in &keeps {
            modes.push(Some(Mode::Predict { est, keep, always_on, dense_edges }));
        }
    }
    // Estimate: one 8-token decode per mode, scaled to the workload
    // (2 ppl passes + ~20 probes × ~24 tokens).
    let mut est = 0f64;
    for m in &modes {
        ns::set(pool, *m);
        let t = Instant::now();
        let _ = nlls(g, &eids[..9], 1, dev);
        est += t.elapsed().as_secs_f64() / 8.0 * (2.0 * eids.len() as f64 + 20.0 * 24.0);
    }
    eprintln!("estimated eval time: {:.0} min ({} modes)", est / 60.0, modes.len());
    let score = |o: mummu::auto::Output| match o {
        mummu::auto::Output::Task { correct } => format!("{}/{}", correct.iter().filter(|c| **c).count(), correct.len()),
        _ => "?".into(),
    };
    let ppl = |v: &[f64]| (v.iter().sum::<f64>() / v.len() as f64).exp();
    for m in modes {
        ns::set(pool, m);
        let t = Instant::now();
        let _ = ns::take_flops();
        // Per-prompt sets need a prompt: only the prefilled pass applies.
        let full = (!matches!(m, Some(Mode::PerPrompt(_)))).then(|| nlls(g, eids, 0, dev));
        let (sk, of) = ns::take_flops();
        let ps = ns::take_predict_stats();
        let tail = nlls(g, eids, 32, dev);
        let (sk2, of2) = ns::take_flops();
        let p = score(mummu::eval::run_probes(g, tok, dev).expect("probes"));
        let _ = ns::take_flops();
        let _ = ns::take_predict_stats();
        let (sk, of) = if full.is_some() { (sk, of) } else { (sk2, of2) };
        let skip = if of == 0 { 0.0 } else { sk as f64 / of as f64 };
        println!(
            "{:44} ppl {:>9} tail-ppl {:9.3} probes {p:5} ffn-flops-skipped {:5.1}% ({:.0}s)",
            format!("{m:?}").replace("Some(", "").replace("Threshold { signal: ", "").replace("dense_edges: ", "edges ").replace("always_on: ", "on "),
            full.map_or_else(|| "-".into(), |f| format!("{:.3}", ppl(&f))),
            ppl(&tail),
            skip * 100.0,
            t.elapsed().as_secs_f64()
        );
        if matches!(m, Some(Mode::Predict { .. })) && of > 0 {
            // Dense FFN bytes at Q4_K (4.5 bits/weight) per offered MAC.
            let (est_mac, est_b) = (ps.est_macs as f64 / of as f64, ps.est_bytes as f64 / (of as f64 * 4.5 / 8.0));
            println!(
                "    recall {:.3} mass {:.3} est-cost {:.1}% macs {:.1}% bytes  net-skipped {:.1}% macs {:.1}% bytes",
                ps.recall,
                ps.mass,
                est_mac * 100.0,
                est_b * 100.0,
                (skip - est_mac) * 100.0,
                (skip - est_b) * 100.0
            );
        }
    }
    ns::set(pool, None);
}
