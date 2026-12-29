//! Judge a search model by ranking on held-out questions, whole against
//! converted: `convert-rank-judge <checkpoint dir> [moe]`. The query is a
//! question; its documents its options written as statements among one
//! option statement from each of 20 other questions. Prints top-1 accuracy
//! and MRR of the right option (cosine ranking for embedders, score ranking
//! for rerankers), and how often the converted model's first pick is the
//! whole model's.
//!
//! `moe`: a directory (or its `model.gguf`) that `convert-search-write`
//! wrote, every expert on; or, for a BERT-class encoder, a directory (or its `model.gguf`) that
//! `convert-encoder-write` wrote, run with `K` experts a token (default all);
//! for a Qwen3 embedder or reranker, a `group.bin` from `convert-rank-split`,
//! with `K` (default 4), `BLOCK` (layers a router choice covers, default 1)
//! and `MOE_DIR` (trained weights from `convert-train`; without it the
//! routers are fitted on the traced questions' texts, as training starts).
//! Env: `QUESTIONS`, `LIMIT` (held-out queries, default 200), `DISTRACTORS`,
//! `DEVICE=cuda`; `CONVERT_WEIGHTS=bf16` keeps large matrices bf16 on the
//! device (a written file is then judged rebuilt dense, not as banks).
//!
//! Also prints one `RANK_JSON {...}` line (whole, and converted when judged)
//! so the regular session (`bench/compete.sh --rank <dir>`) can put ranking
//! in the nightly table: search scored by ranking, the rule of 11 Dec 2026.
use std::path::Path;

use mummu::convert::{encoder, rank, train};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if std::env::var("DEVICE").is_ok_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let env = |k: &str| std::env::var(k).ok().map(|v| v.parse::<usize>().unwrap());
    let questions = std::env::var("QUESTIONS").unwrap_or_else(|_| "/home/physics515/Projects/mummu-scratch-keep/scratch/rank/questions.json".into());
    let t0 = std::time::Instant::now();
    let mut r = rank::Ranker::open(Path::new(&a[1]), &dev).unwrap();
    let items = rank::items(Path::new(&questions), env("DISTRACTORS").unwrap_or(20), 11).unwrap();
    let held: Vec<rank::Item> = items.iter().filter(|i| i.held).take(env("LIMIT").unwrap_or(200)).cloned().collect();
    eprintln!("{:?}; {} held-out queries of {} candidates each", r.kind, held.len(), held.first().map_or(0, |i| i.docs.len()));
    let whole = r.scores(&held, None);
    let whole_m = rank::metrics(&held, &whole);
    println!("whole:     {}  ({:.0}s)", whole_m, t0.elapsed().as_secs_f32());
    let rank_json = |converted: Option<rank::Metrics>| {
        let m = |x: rank::Metrics| serde_json::json!({ "top1_pct": 100.0 * x.top1, "mrr": x.mrr, "n": x.n });
        println!("RANK_JSON {}", serde_json::json!({
            "model": a[1], "kind": format!("{:?}", r.kind), "questions": questions,
            "candidates": held.first().map_or(0, |i| i.docs.len()),
            "whole": m(whole_m), "converted": converted.map(m),
        }));
    };
    let Some(moe) = a.get(2) else {
        rank_json(None);
        return;
    };
    let t1 = std::time::Instant::now();
    let conv = match r.kind {
        rank::Kind::Encoder => {
            let p = Path::new(moe);
            let file = if p.is_dir() { p.join("model.gguf") } else { p.to_path_buf() };
            let (_, routed) = encoder::open_converted(&file, &dev).unwrap();
            let k = env("K").unwrap_or(routed.experts);
            eprintln!("{} experts, {k} a token", routed.experts);
            r.scores(&held, Some(&rank::Converted::Encoder(&routed, k)))
        }
        _ if Path::new(moe).is_dir() || moe.ends_with(".gguf") => {
            // A file convert-search-write wrote: the network as the file has it,
            // every expert on, summed plainly (`K` below the count changes nothing here).
            let p = Path::new(moe);
            let file = mummu::gguf::GgufFile::open(&if p.is_dir() { p.join("model.gguf") } else { p.to_path_buf() }).unwrap();
            let (d, g) = mummu::convert::rank::write::dense_from_file(&file).unwrap();
            let experts = g.iter().flatten().copied().max().unwrap() as usize + 1;
            r.decoder = None;
            let m = mummu::convert::teacher::Teacher::open_over(&file, Some(&d), &dev).unwrap();
            drop(d);
            if std::env::var("CONVERT_WEIGHTS").is_ok_and(|v| v == "bf16") {
                // Banks of experts in f32 would not fit beside the model: the
                // file's network rebuilt as one matrix a part (every expert on).
                r.decoder = Some(m);
                eprintln!("{experts} experts, all on, rebuilt dense from the file (CONVERT_WEIGHTS=bf16)");
                r.scores(&held, None)
            } else {
                let split = train::Moe::new(&m, &g, experts, experts, 1);
                r.decoder = Some(m);
                eprintln!("{experts} experts, all on");
                r.scores(&held, Some(&rank::Converted::Decoder(&split)))
            }
        }
        _ => {
            let m = r.decoder.as_ref().unwrap();
            let raw = std::fs::read(moe).unwrap();
            let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
            let experts = (*flat.iter().max().unwrap() + 1) as usize;
            let k = env("K").unwrap_or(4);
            let mut split = train::Moe::new(m, &group, experts, k, env("BLOCK").unwrap_or(1));
            if let Ok(d) = std::env::var("MOE_DIR") {
                split.load(Path::new(&d)).unwrap();
            } else {
                let fit: Vec<rank::Item> = items.iter().filter(|i| !i.held).take(env("FIT").unwrap_or(64)).cloned().collect();
                train::fit_router(m, &mut split, &r.texts_of(&fit));
            }
            eprintln!("{experts} experts, {k} a token");
            r.scores(&held, Some(&rank::Converted::Decoder(&split)))
        }
    };
    let same = whole.iter().zip(&conv).filter(|(w, c)| rank::rank_of(c, argmax(w)) == 1).count();
    let conv_m = rank::metrics(&held, &conv);
    println!("converted: {}  ({:.0}s); first pick same as whole {:.1}%", conv_m, t1.elapsed().as_secs_f32(), 100.0 * same as f64 / held.len().max(1) as f64);
    rank_json(Some(conv_m));
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, j| if v[j] > v[b] { j } else { b })
}
