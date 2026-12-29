//! Speculative-decoding cost profile: one plain decode step, a verify
//! forward of 2..=5 rows, the rewind (truncate or snapshot + restore) and
//! the drafter, all at the same position after a real prefill.
//!
//! `cargo run --release -p mummu --example spec-profile -- <gguf> [qwen2|qwen4|graph]`
//! (`graph`: any GGUF on the onboarded graph path, MTP drafting through
//! its MTP graph when it has one, plus end-to-end speculative vs plain.)
//! (a 5th arg `gpu` runs on the raced GPU runtime; `MUMMU_PROFILE=1` adds the per-node scope breakdown of each phase.)

use std::time::Instant;

use mummu::models::CausalLm;
use mummu::spec::SpecCache;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn profile<M: CausalLm>(m: &M, prompt: &[u32], device: &burn::tensor::Device, reps: usize) {
    let mut cache = m.new_cache();
    let logits = m.forward(prompt, 0, &mut cache, device);
    let _ = logits.into_data();
    let past = prompt.len();
    let mut drafter = m.mtp_drafter();
    if let Some(d) = drafter.as_mut()
        && let Some(h) = m.last_hidden(&cache)
    {
        d.observe(0, h);
    }
    let trunc = cache.can_truncate();
    println!(
        "prompt {past} tokens; rewind by {}",
        if trunc { "truncate" } else { "snapshot" }
    );
    // Warm.
    for _ in 0..2 {
        let s = cache.snapshot();
        let _ = m
            .forward(&[prompt[past - 1]], past, &mut cache, device)
            .into_data();
        cache = s;
    }
    let ids: Vec<u32> = (0..5).map(|i| prompt[(past - 1 + i * 7) % past]).collect();
    // Interleaved (every k each rep) and summarised by the minimum: other
    // processes on the machine only ever add time.
    let mut ts = vec![Vec::new(); 6];
    let mut snap_t = Vec::new();
    let mut restore_t = Vec::new();
    let mut scopes: Vec<std::collections::BTreeMap<String, f64>> = vec![Default::default(); 6];
    for _ in 0..reps {
        for k in 1..=5usize {
            let t0 = Instant::now();
            let s = cache.snapshot();
            snap_t.push(t0.elapsed().as_secs_f64());
            mummu::prof::reset();
            let t0 = Instant::now();
            let r = if k == 1 {
                m.forward(&ids[..1], past, &mut cache, device)
            } else {
                m.forward_rows(&ids[..k], past, &mut cache, device)
            };
            let _ = r.into_data();
            ts[k].push(t0.elapsed().as_secs_f64());
            for l in mummu::prof::folded().lines() {
                if let Some((p, n)) = l.rsplit_once(' ')
                    && let Ok(us) = n.parse::<f64>()
                {
                    let p = p.rsplit_once(" (").map_or(p, |x| x.0);
                    *scopes[k].entry(p.to_string()).or_default() += us / 1e3 / reps as f64;
                }
            }
            let t0 = Instant::now();
            if trunc {
                cache.truncate_to(past);
            } else {
                cache = s;
            }
            restore_t.push(t0.elapsed().as_secs_f64());
        }
    }
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let base = min(&ts[1]);
    for k in 1..=5 {
        let t = min(&ts[k]);
        println!(
            "forward {k} rows: min {:7.1} ms ({:.2} steps)  median {:7.1} ms",
            t * 1e3,
            t / base,
            median(ts[k].clone()) * 1e3
        );
    }
    if mummu::prof::enabled() {
        let mut keys: Vec<&String> = scopes[2].keys().chain(scopes[1].keys()).collect();
        keys.sort();
        keys.dedup();
        let mut rows: Vec<(f64, &String)> = keys
            .into_iter()
            .map(|p| {
                (
                    scopes[2].get(p).copied().unwrap_or(0.0)
                        - scopes[1].get(p).copied().unwrap_or(0.0),
                    p,
                )
            })
            .collect();
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("mean self ms per scope: 1 row | 2 rows | 5 rows  (sorted by 2-row growth)");
        for (_, p) in rows.iter().take(14) {
            let g = |k: usize| scopes[k].get(*p).copied().unwrap_or(0.0);
            println!("  {:8.1} {:8.1} {:8.1}  {p}", g(1), g(2), g(5));
        }
    }
    println!(
        "snapshot: {:.3} ms  restore: {:.3} ms",
        min(&snap_t) * 1e3,
        min(&restore_t) * 1e3
    );
    if let Some(d) = drafter.as_mut() {
        // Each proposal feeds one new trunk row (as in decoding), then drafts.
        let mut history = prompt.to_vec();
        let _ = d.propose(&history, 1);
        let h = m.last_hidden(&cache).expect("MTP model has hidden rows");
        let n = h.dims()[0];
        let row = h.narrow(0, n - 1, 1);
        d.observe(history.len() - 1, row.clone());
        mummu::prof::reset();
        for w in 1..=3usize {
            let mut ts = Vec::new();
            for _ in 0..reps {
                history.push(prompt[history.len() % past]);
                let t0 = Instant::now();
                let out = d.propose(&history, w);
                ts.push(t0.elapsed().as_secs_f64());
                assert_eq!(out.len(), w);
                d.observe(history.len() - 1, row.clone());
            }
            if w == 3 && mummu::prof::enabled() {
                let mut lines: Vec<(f64, String)> = mummu::prof::folded()
                    .lines()
                    .filter_map(|l| {
                        let (p, n) = l.rsplit_once(' ')?;
                        Some((n.parse::<f64>().ok()? / 1e3, p.to_string()))
                    })
                    .collect();
                lines.sort_by(|a, b| b.0.total_cmp(&a.0));
                println!("propose scopes (all windows, total ms):");
                for (ms, p) in lines.iter().take(10) {
                    println!("  {ms:9.1}  {p}");
                }
            }
            println!(
                "MTP propose {w}: min {:.1} ms median {:.1} ms",
                ts.iter().copied().fold(f64::INFINITY, f64::min) * 1e3,
                median(ts) * 1e3
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&args[1]);
    let kind = args.get(2).map_or("qwen2", String::as_str);
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    if std::env::var_os("MUMMU_PROFILE").is_some() {
        mummu::prof::set_enabled(true);
    }
    // 5th arg: `gpu` runs on the raced GPU runtime, else the host.
    let device = if args.get(4).map(String::as_str) == Some("gpu") { mummu::backend::gpu_device() } else { mummu::backend::cpu_device() };
    match kind {
        "qwen4" => {
            let m = mummu::onboard::open(&path, &device).expect("load");
            let prompt: Vec<u32> = vec![
                248045, 846, 198, 3710, 369, 279, 6722, 315, 9625, 30, 248046, 198, 248045, 74455,
                198,
            ];
            profile(&m, &prompt, &device, reps);
        }
        "graph" => {
            let ob =
                mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default())
                    .expect("load");
            let tok = ob.tokenizer.expect("tokenizer");
            let g = ob.graph;
            let think = if g.has_mtp() {
                "<think>\n\n</think>\n\n"
            } else {
                ""
            };
            let ask = match args.get(3).map(String::as_str) {
                // Repetitive: the answer copies most of the prompt.
                Some("code") => {
                    "Rename the variable `total` to `sum_of_items` everywhere in this Python function and return the whole function:\n```python\ndef add_items(items):\n    total = 0\n    for item in items:\n        if item is None:\n            continue\n        total = total + item.price * item.quantity\n        if total > 1000:\n            total = total - item.discount\n    print(\"total:\", total)\n    return total\n```"
                }
                _ => "Write a short paragraph about the history of the printing press.",
            };
            let text = format!("<|im_start|>user\n{ask}<|im_end|>\n<|im_start|>assistant\n{think}");
            let prompt = tok
                .encode(text.as_str(), false)
                .expect("encode")
                .get_ids()
                .to_vec();
            if std::env::var_os("SKIP_PROFILE").is_none() {
                profile(&g, &prompt, &device, reps);
            }
            end_to_end(&g, &prompt, &device, &tok);
        }
        _ => {
            let m = mummu::onboard::open(&path, &device).expect("load");
            let f = mummu::gguf::GgufFile::open(&path).expect("gguf");
            let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
            let text = "<|im_start|>user\nWrite a short paragraph about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n";
            let prompt = tok.encode(text, false).expect("encode").get_ids().to_vec();
            profile(&m, &prompt, &device, reps);
        }
    }
}

fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .unwrap_or_default()
        .split_whitespace()
        .take(3)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Plain vs speculative (MTP / n-gram auto, fixed windows 2..=4, and k=2
/// under each lossy acceptance — greedy only; seeded runs stay exact),
/// greedy and seeded, every run interleaved
/// with every other (best of two): tok/s, acceptance, the lossy
/// judge's regret per token, and whether the tokens match plain.
fn end_to_end<M: CausalLm>(
    m: &M,
    prompt: &[u32],
    device: &burn::tensor::Device,
    tok: &tokenizers::Tokenizer,
) {
    use mummu::decode::SamplerOptions;
    use mummu::spec::Mode;
    // MUMMU_SPEC_N overrides the generation length (long-generation
    // acceptance runs; default keeps the historical 64-token bench).
    let n = std::env::var("MUMMU_SPEC_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let reps = 2;
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("rt");
    let run = |mode: Mode,
               accept: usize,
               opts: &SamplerOptions,
               arm: Option<usize>,
               lazy: Option<bool>| {
        mummu::spec::set_bench(arm, lazy);
        let _ = mummu::decode::take_spec_stats();
        let _ = mummu::decode::take_mtp_windows();
        let _ = mummu::decode::take_spec_regret();
        let t = Instant::now();
        let g = rt
            .block_on(mummu::decode::speculative_loop_with(
                m,
                prompt,
                n,
                opts,
                device,
                |_| std::ops::ControlFlow::Continue(()),
                mode,
                Some(accept),
            ))
            .expect("generate");
        (
            g.ids,
            t.elapsed().as_secs_f64(),
            mummu::decode::take_spec_stats(),
            mummu::decode::take_mtp_windows(),
            mummu::decode::take_spec_regret(),
        )
    };
    // The sampler's own cost on a real row (one per plain seeded token).
    {
        let mut c = m.new_cache();
        let row = m
            .forward(prompt, 0, &mut c, device)
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("row");
        let opts = SamplerOptions {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            seed: 11,
            ..SamplerOptions::default()
        };
        let t = Instant::now();
        for i in 0..200u64 {
            let _ = mummu::decode::sample_id(&row, &opts, &mut mummu::decode::Pcg32::new(i));
        }
        println!(
            "sample_id over {} logits: {:.3} ms",
            row.len(),
            t.elapsed().as_secs_f64() / 200.0 * 1e3
        );
    }
    let seeded = SamplerOptions {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        seed: 11,
        ..SamplerOptions::default()
    };
    // (name, mode, acceptance, bench arm, lazy head)
    let mut modes: Vec<(String, Mode, usize, Option<usize>, Option<bool>)> = vec![
        ("plain".into(), Mode::Off, 0, None, None),
        ("auto".into(), Mode::Auto, 0, None, None),
    ];
    for k in 2..=4 {
        modes.push((format!("k={k}"), Mode::Fixed(k), 0, None, Some(false)));
    }
    modes.push(("k=3 lazy".into(), Mode::Fixed(3), 0, None, Some(true)));
    for k in [2, 4, 8] {
        modes.push((
            format!("lookup k={k}"),
            Mode::Fixed(k),
            0,
            Some(usize::MAX),
            Some(false),
        ));
    }
    if m.mtp_drafter().is_some_and(|d| d.variants() > 1) {
        for (v, n) in mummu::spec::TRIM_SIZES.iter().enumerate() {
            modes.push((
                format!("k=3 trim {}k", n / 1024),
                Mode::Fixed(3),
                0,
                Some(v + 1),
                Some(false),
            ));
        }
    }
    if std::env::var_os("LOSSY").is_some() {
        for (s, r) in mummu::spec::ACCEPT_STEPS.iter().enumerate().skip(1) {
            modes.push((
                format!("k=2 lossy {r}"),
                Mode::Fixed(2),
                s,
                None,
                Some(false),
            ));
        }
    }
    let labels = [("greedy", SamplerOptions::greedy()), ("seeded", seeded)];
    let cells = labels.len() * modes.len();
    let mut best = vec![f64::INFINITY; cells];
    let mut info = vec![(Vec::new(), (0, 0), 0, 0.0); cells];
    let mut loads = Vec::new();
    for _ in 0..reps {
        loads.push(load_avg());
        // Greedy and seeded back to back for each mode: the pairs see the
        // same machine load.
        for (mi, (_, mode, acc, arm, lazy)) in modes.iter().enumerate() {
            for (li, (_, opts)) in labels.iter().enumerate() {
                let (ids, s, st, w, r) = run(*mode, *acc, opts, *arm, *lazy);
                let c = li * modes.len() + mi;
                best[c] = best[c].min(s);
                info[c] = (ids, st, w, r);
            }
        }
    }
    loads.push(load_avg());
    println!("load avg per rep: {}", loads.join(" | "));
    if mummu::prof::enabled() {
        // One more interleaved pass, profiled: where each mode's time goes.
        for (name, mode, acc, arm, lazy) in modes.iter().take(4) {
            mummu::prof::reset();
            let (ids, s, ..) = run(*mode, *acc, &labels[0].1, *arm, *lazy);
            // Inclusive ms per top-level scope (folded lines are self µs).
            let mut by: std::collections::BTreeMap<String, f64> = Default::default();
            for l in mummu::prof::folded().lines() {
                if let Some((p, n)) = l.rsplit_once(' ')
                    && let Ok(us) = n.parse::<f64>()
                {
                    let p = p.rsplit_once(" (").map_or(p, |x| x.0);
                    let head = p.split(';').next().unwrap_or(p);
                    *by.entry(head.to_string()).or_default() += us / 1e3;
                }
            }
            let mut top: Vec<(f64, String)> = by.into_iter().map(|(p, ms)| (ms, p)).collect();
            top.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!(
                "greedy {name}: {} tokens in {:.0} ms; inclusive ms per top-level scope:",
                ids.len(),
                s * 1e3
            );
            for (ms, p) in top.iter().take(8) {
                println!("    {ms:8.1}  {p}");
            }
        }
    }
    for (li, (label, _)) in labels.iter().enumerate() {
        let c0 = li * modes.len();
        let plain = info[c0].0.clone();
        println!(
            "{label}: {:?}",
            tok.decode(&plain, false).unwrap_or_default()
        );
        for (mi, (name, ..)) in modes.iter().enumerate() {
            let c = c0 + mi;
            let (ids, (d, k), w, r) = &info[c];
            let acc = if *d > 0 { *k as f64 / *d as f64 } else { 0.0 };
            let same = ids.iter().zip(&plain).take_while(|(a, b)| a == b).count();
            println!(
                "  {label} {name:13}: {:.2} tok/s ({:.2}x plain)  drafted {d} kept {k} ({:.0}%) mtp windows {w}  regret {:.4} nats/token (judge {:.2})  same as plain: {} (first {same} tokens)",
                ids.len() as f64 / best[c],
                (ids.len() as f64 / best[c]) / (plain.len() as f64 / best[c0]),
                acc * 100.0,
                r / ids.len().max(1) as f64,
                (r / ids.len().max(1) as f64).exp_m1() / mummu::auto::QUALITY_BUDGET,
                *ids == plain
            );
        }
    }
}
