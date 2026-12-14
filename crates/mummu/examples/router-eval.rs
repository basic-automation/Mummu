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
//! `prompt` (per-prompt sets); all by default. Reports ppl over every token
//! (token-by-token), ppl over tokens 32.. after a 32-token batched prefill
//! (the per-prompt modes' setting), probes and the FFN FLOP share skipped.
//!
//! `--fast` runs the real neuron-sparse kernels ([`mummu::nn::neuron_layout`])
//! instead: dense vs each auto option, ppl / probes, then decode tok/s in
//! interleaved rounds with the load average recorded (`--fast-time`: speed only).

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
    let fast = all.iter().any(|s| s.starts_with("--fast"));
    let time_only = all.iter().any(|s| s == "--fast-time");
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
    let (cids, eids) = (enc(&calib, 512), enc(&eval, 128));
    pool.set_keep_fraction(1.0);
    if fast {
        fast_suite(g, &pool, tok, &cids, &eids, &dev, time_only);
        return;
    }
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
        let tail = nlls(g, eids, 32, dev);
        let (sk2, of2) = ns::take_flops();
        let p = score(mummu::eval::run_probes(g, tok, dev).expect("probes"));
        let _ = ns::take_flops();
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
    }
    ns::set(pool, None);
}

fn loadavg() -> f32 {
    std::fs::read_to_string("/proc/loadavg").ok().and_then(|s| s.split_whitespace().next()?.parse().ok()).unwrap_or(f32::NAN)
}

fn fast_suite(g: &mummu::onboard::ir::Graph, pool: &mummu::nn::ExpertPool, tok: &tokenizers::Tokenizer, cids: &[u32], eids: &[u32], dev: &burn::tensor::Device, time_only: bool) {
    use mummu::nn::neuron_layout::{self as nl, OPTIONS};
    let opts: Vec<Option<nl::Fast>> = std::iter::once(None).chain(OPTIONS.iter().copied().map(Some)).collect();
    let score = |o: mummu::auto::Output| match o {
        mummu::auto::Output::Task { correct } => format!("{}/{}", correct.iter().filter(|c| **c).count(), correct.len()),
        _ => "?".into(),
    };
    let ppl = |v: &[f64]| (v.iter().sum::<f64>() / v.len() as f64).exp();
    let calibrate = |o: Option<nl::Fast>| {
        nl::set(pool, o, None);
        let mut c = g.new_cache();
        let _ = g.forward(&cids[..128.min(cids.len())], 0, &mut c, dev);
    };
    for &o in opts.iter().filter(|_| !time_only) {
        calibrate(o);
        let t = Instant::now();
        let _ = nl::take_quad_stats();
        let full = nlls(g, eids, 0, dev);
        let p = score(mummu::eval::run_probes(g, tok, dev).expect("probes"));
        let q = nl::take_quad_stats();
        let share = |k: usize| if q[1] == 0 { 0.0 } else { q[k] as f64 / q[1] as f64 * 100.0 };
        println!("{:42} ppl {:8.3} probes {p:5} quads kept {:.1}% (freq order {:.1}%) ({:.0}s, load {:.1})", format!("{o:?}"), ppl(&full), share(2), share(3), t.elapsed().as_secs_f64(), loadavg());
    }
    // Decode speed: 64 greedy steps after a 16-token prefill, options
    // interleaved per round, median of the rounds.
    let steps = 64;
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); opts.len()];
    let mut loads = Vec::new();
    for _round in 0..7 {
        for (k, &o) in opts.iter().enumerate() {
            calibrate(o);
            let mut c = g.new_cache();
            let logits = g.forward(&eids[..16], 0, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
            let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
            let mut t = argmax(&logits);
            let start = Instant::now();
            for i in 0..steps {
                let l = g.forward(&[t], 16 + i, &mut c, dev).into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
                t = argmax(&l);
            }
            times[k].push(start.elapsed().as_secs_f64());
            loads.push(loadavg());
        }
    }
    for (k, o) in opts.iter().enumerate() {
        let mut v = times[k].clone();
        v.sort_by(f64::total_cmp);
        let tps = steps as f64 / v[v.len() / 2];
        let base = { let mut b = times[0].clone(); b.sort_by(f64::total_cmp); steps as f64 / b[b.len() / 2] };
        println!("{:42} decode {tps:7.2} tok/s ({:+.1}% vs dense)", format!("{o:?}"), (tps / base - 1.0) * 100.0);
    }
    let (lo, hi) = loads.iter().fold((f32::MAX, f32::MIN), |(a, b), &l| (a.min(l), b.max(l)));
    println!("load during timing: {lo:.1}..{hi:.1}");
    nl::set(pool, None, None);
}
