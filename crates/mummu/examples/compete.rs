//! Competitor-matrix workload for one GGUF on one device, emitting JSON.
//!
//! `compete <gguf> <cpu|cuda> [ppl <text-file>] [questions <file>] | prompt <text>`
//! (`prompt`: what `tg128` continues, in place of its usual text; long prompts
//! are not timed)
//!
//! Runs the same workloads `llama-bench` does (`tg128`, `pp128`, `pp512`,
//! `pp4096`) on a graph tuned by [`mummu::auto::tune_graph`] exactly as real
//! use tunes it, plus TTFT (prefill + first sampled token), load time, peak
//! RSS and this process's VRAM. One rep per process: `bench/compete.sh`
//! alternates Mummu and llama.cpp runs and takes medians across processes, so
//! machine load lands on both alike.
//!
//! Quality is scored by what a person gets (the rule of 11 Dec 2026): with
//! `questions <file>` the model answers the multiple-choice sets in the file
//! (the `convert::judge` sets, asked in its own chat turn, most likely
//! letter), and the table's quality row is right answers. With `ppl <file>`
//! it also reports perplexity over the file the way `llama-perplexity -c 512`
//! does: 512-token chunks, the text tokenized with BOS, first token of each
//! chunk replaced by BOS, positions `ctx/2..ctx-2` scored (token-aligned
//! with llama.cpp; `xkl` checks it) — closeness to a reference, kept as a
//! diagnostic only, never the quality score.

use std::hash::{Hash, Hasher};
use std::time::Instant;

use mummu::models::CausalLm;

fn now() -> Instant {
    Instant::now()
}

fn vm_hwm_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

/// This process's VRAM per `nvidia-smi` (MiB); `None` off CUDA or without the tool.
fn vram_mib() -> Option<f64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let me = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let mut it = l.split(',').map(str::trim);
        (it.next()? == me).then(|| it.next()?.parse().ok()).flatten()
    })
}

fn synth(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 100 + (i * 37) % 5000).collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

fn logits(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().into_vec::<f32>().expect("logits")
}

/// Prefill `n` synthetic tokens on a fresh cache; seconds (synced by the read-back).
fn prefill(g: &mummu::onboard::Graph, n: usize, dev: &burn::tensor::Device) -> f64 {
    let p = synth(n);
    let mut c = g.new_cache();
    let t = now();
    let _ = logits(g.forward(&p, 0, &mut c, dev));
    t.elapsed().as_secs_f64()
}

/// `tg<n>` as llama-bench defines it: generation from an (almost) empty
/// context, each step fed the previous argmax — the real greedy loop.
fn tg(g: &mummu::onboard::Graph, n: usize, dev: &burn::tensor::Device) -> f64 {
    let mut c = g.new_cache();
    let mut id = argmax(&logits(g.forward(&[100], 0, &mut c, dev)));
    let t = now();
    for i in 0..n {
        id = argmax(&logits(g.forward(&[id], 1 + i, &mut c, dev)));
    }
    t.elapsed().as_secs_f64()
}

fn log_softmax_at(v: &[f32], i: u32) -> f64 {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = v.iter().map(|&x| ((x as f64) - m).exp()).sum();
    v[i as usize] as f64 - m - s.ln()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::PathBuf::from(&a[1]);
    let which = a.get(2).map_or("cpu", String::as_str);
    let dev = match which {
        "cpu" => mummu::backend::cpu_device(),
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => panic!("device must be cpu or cuda"),
    };
    let only_tg = a.get(3).map(String::as_str) == Some("prompt");
    let start = if only_tg { a[4].clone() } else { "Once upon a time".to_string() };
    // Quality inputs, either or both, in any order after the device.
    let (mut ppl_file, mut questions_file) = (None, None);
    if !only_tg {
        let mut i = 3;
        while i + 1 < a.len() {
            match a[i].as_str() {
                "ppl" => ppl_file = Some(a[i + 1].clone()),
                "questions" => questions_file = Some(a[i + 1].clone()),
                other => panic!("unknown argument {other}: want ppl <file>, questions <file> or prompt <text>"),
            }
            i += 2;
        }
    }

    let t = now();
    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let load_s = t.elapsed().as_secs_f64();
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let t = now();
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let tune = mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev);
    let tune_s = t.elapsed().as_secs_f64();

    // Warm: compile / autotune every shape once (llama-bench warms too).
    let sizes: &[usize] = if only_tg { &[128] } else { &[128, 512, 4096] };
    for &n in sizes {
        prefill(&g, n, &dev);
    }
    tg(&g, 8, &dev);

    // TTFT: a prompt through the real decode driver (`capture::generate_auto`,
    // what mummu-serve runs) to its first token.
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let ttft = |n: usize| {
        let p = synth(n);
        let t = now();
        let mut first = None;
        rt.block_on(mummu::capture::generate_auto(&g, &p, 1, &mummu::decode::SamplerOptions::greedy(), &dev, |_| {
            first.get_or_insert_with(|| t.elapsed().as_secs_f64());
            std::ops::ControlFlow::Break(())
        }, None))
        .ok();
        first.unwrap_or_else(|| t.elapsed().as_secs_f64())
    };
    let ttft128 = ttft(128);
    let ttft512 = ttft(512);

    let pp: Vec<(usize, f64)> = sizes.iter().map(|&n| (n, n as f64 / prefill(&g, n, &dev))).collect();
    // tg128 through the real decode driver (what a user's generation runs),
    // timed from the first token to the last. An end token does not end it, as
    // in llama-bench: one model ends its answer to this bare text at once.
    let ends = g.set_eos(Vec::new());
    // Run twice: the first request pays the decode graph's recording (as a
    // server's first request does); the second is the steady state a server
    // serves (llama-bench likewise discards a warm-up run).
    let tg_driver_run = || {
        let p = tok.encode(start.as_str(), false).unwrap().get_ids().to_vec();
        let mut t0 = None;
        let mut n = 0usize;
        let mut text = std::hash::DefaultHasher::new();
        mummu::decode::take_spec_stats();
        rt.block_on(mummu::capture::generate_auto(&g, &p, 129, &mummu::decode::SamplerOptions::greedy(), &dev, |id: u32| {
            t0.get_or_insert_with(now);
            n += 1;
            id.hash(&mut text);
            std::ops::ControlFlow::Continue(())
        }, None))
        .ok();
        let tps = (n.saturating_sub(1)) as f64 / t0.map_or(f64::NAN, |t| t.elapsed().as_secs_f64());
        let (drafted, kept) = mummu::decode::take_spec_stats();
        (tps, serde_json::json!({ "tokens": n, "drafted": drafted, "kept": kept, "text": format!("{:016x}", text.finish()) }))
    };
    let (tg_driver_first, drafts_first) = tg_driver_run();
    let (tg_driver, drafts) = tg_driver_run();
    g.set_eos(ends);
    let tg128 = 128.0 / tg(&g, 128, &dev);
    let ppl = ppl_file.map(|f| {
        let text = std::fs::read_to_string(&f).expect("ppl text");
        // llama-perplexity's convention exactly (token-aligned; see `xkl`):
        // the whole text is tokenized with the vocab's BOS prepended, cut into
        // `ctx`-token chunks, each chunk's first token replaced by BOS, and
        // positions `ctx/2..ctx-2` scored against the next token. Tokenizing
        // without the leading BOS shifts every chunk boundary by one token,
        // which moved LFM2.5 PPL from 18.8 to 21.75 with identical logits.
        let ids = tok.encode(text.as_str(), true).unwrap().get_ids().to_vec();
        let bos = tok.encode("", true).ok().and_then(|e| e.get_ids().first().copied());
        let (ctx, mut nll, mut cnt, mut agree) = (512usize, 0f64, 0usize, 0usize);
        let mut chunks = 0;
        let t = now();
        for chunk in ids.chunks_exact(ctx).take(4) {
            let mut toks: Vec<u32> = chunk.to_vec();
            if let Some(b) = bos {
                toks[0] = b;
            }
            let first = ctx / 2;
            let mut c = g.new_cache();
            let mut l = logits(g.forward(&toks[..=first], 0, &mut c, &dev));
            for i in first..toks.len() - 1 {
                if i > first {
                    l = logits(g.forward(&toks[i..=i], i, &mut c, &dev));
                }
                nll -= log_softmax_at(&l, toks[i + 1]);
                agree += usize::from(argmax(&l) == toks[i + 1]);
                cnt += 1;
            }
            chunks += 1;
        }
        serde_json::json!({
            "file": f, "ctx": ctx, "chunks": chunks, "scored": cnt,
            "ppl": (nll / cnt.max(1) as f64).exp(),
            "nll": nll / cnt.max(1) as f64,
            "top1_next_token": agree as f64 / cnt.max(1) as f64,
            "seconds": t.elapsed().as_secs_f64(),
        })
    });

    // Answers, not closeness: the question sets asked through the tuned
    // graph exactly as a user would be answered. The pick compares the
    // letters' log-probabilities; raw logits order them the same.
    let questions = questions_file.map(|f| {
        use mummu::convert::judge;
        let sets = judge::read_sets(std::path::Path::new(&f)).expect("questions file");
        let file = mummu::gguf::GgufFile::open(&path).expect("model file");
        let asker = judge::Asker::new(&file).expect("asker");
        let t = now();
        let got = judge::answers(&asker, &sets, None, |ids| {
            let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
            let mut c = g.new_cache();
            logits(g.forward(&ids, 0, &mut c, &dev))
        })
        .expect("answers");
        let (mut right, mut n) = (0usize, 0usize);
        let per_set: serde_json::Map<String, serde_json::Value> = sets
            .keys()
            .map(|name| {
                let (r, total) = (judge::right(&sets, &got, name), sets[name].len());
                right += r;
                n += total;
                (name.clone(), serde_json::json!({ "right": r, "n": total }))
            })
            .collect();
        serde_json::json!({
            "file": f, "right": right, "n": n,
            "pct": 100.0 * right as f64 / n.max(1) as f64,
            "sets": per_set, "seconds": t.elapsed().as_secs_f64(),
        })
    });

    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let j = serde_json::json!({
        "engine": "mummu",
        "device": which,
        "model": path.file_name().map(|s| s.to_string_lossy().to_string()),
        "load_s": load_s,
        "tune_s": tune_s,
        "tune_ok": tune.is_ok(),
        "tg128_tps": tg_driver,
        "tg128_first_request_tps": tg_driver_first,
        "tg128_forward_tps": tg128,
        "tg128_drafts": [drafts_first, drafts],
        "pp128_tps": pp[0].1,
        "pp512_tps": pp.get(1).map(|p| p.1),
        "pp4096_tps": pp.get(2).map(|p| p.1),
        "ttft128_ms": ttft128 * 1e3,
        "ttft512_ms": ttft512 * 1e3,
        "peak_rss_mib": vm_hwm_mib(),
        "vram_mib": if which == "cuda" { vram_mib() } else { None },
        "questions": questions,
        "ppl": ppl,
        "loadavg": load.split_whitespace().next().unwrap_or(""),
    });
    println!("COMPETE_JSON {j}");
}
