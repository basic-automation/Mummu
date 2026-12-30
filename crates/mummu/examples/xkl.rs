//! Token-aligned cross-engine quality check against llama.cpp.
//!
//! `xkl <gguf> <cpu|cuda> <base.kld> [chunks | from..to] [text-file] [tuned]`
//!
//! Each finished chunk prints an `XKL_CHUNK {...}` line of its sums, so a run
//! split into ranges (or cut short) pools: `bench/xkl-pool.py` reads those
//! lines and prints the same summary over all of them.
//!
//! With `tuned` the graph is tuned by [`mummu::auto::tune_graph`] as real use
//! tunes it (its judged picks); without, every knob is exact.
//!
//! With `text-file` it also tokenizes the text with Mummu and reports where its
//! ids first diverge from llama.cpp's.
//!
//! `base.kld` is written by `llama-perplexity -m <gguf> -f <text> -c <ctx>
//! --kl-divergence-base base.kld` (see `bench/xkl.sh`). It carries llama.cpp's
//! own token ids and chunk boundaries plus its quantised log-probs for every
//! scored position, so this run scores Mummu on exactly the same tokens:
//! chunk i is `tokens[i*ctx..(i+1)*ctx]`, its first token replaced by BOS when
//! the vocab adds one, positions `ctx/2..ctx-2` scored against the next token
//! — llama-perplexity's convention, byte for byte. The file cuts each row at
//! 16 below its best log-prob; Mummu's rows are cut there too, so both PPLs
//! read a little lower than the ones llama-perplexity prints.
//!
//! Mummu runs a prefill of the first `ctx/2 + 1` tokens then single-token
//! decode steps (the real decode path). Reports Mummu PPL, llama.cpp PPL on
//! the same rows, mean KL(llama || mummu), and top-1 agreement — the numbers
//! llama-perplexity `--kl-divergence` prints, plus the paired PPL ratio
//! against llama.cpp on identical rows with its paired standard error
//! (per token and per chunk cluster; `resolved` when <= 1%, a third of the
//! 3% quality budget). On an
//! accelerator with a static step it also scores that step (what the
//! captured decode replays) on the same rows, paired against llama.cpp and
//! the ordinary step. Output: one `XKL_JSON {...}` line.

use std::io::Read;

use mummu::models::CausalLm;

fn logits(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().into_vec::<f32>().expect("logits")
}

fn i32_at(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes(b[o..o + 4].try_into().unwrap())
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
    let mut raw = Vec::new();
    std::fs::File::open(&a[3]).expect("base file").read_to_end(&mut raw).expect("read base");
    assert_eq!(&raw[..8], b"_logits_", "not a llama-perplexity --kl-divergence-base file");
    let ctx = i32_at(&raw, 8) as usize;
    let n_vocab = i32_at(&raw, 12) as usize;
    let n_chunk = i32_at(&raw, 16) as usize;
    let (from, to) = match a.get(4).and_then(|s| s.split_once("..")) {
        Some((x, y)) => (x.parse().expect("from"), y.parse().expect("to")),
        None => (0, a.get(4).and_then(|s| s.parse().ok()).unwrap_or(n_chunk)),
    };
    let (from, to): (usize, usize) = (from, to.min(n_chunk));
    let tokens: Vec<u32> = (0..n_chunk * ctx).map(|i| i32_at(&raw, 20 + 4 * i) as u32).collect();
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let first = ctx / 2;
    let per_chunk = ctx - 1 - first;
    let lp0 = 20 + 4 * n_chunk * ctx;

    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let tuned = a.get(6).is_some_and(|s| s == "tuned");
    if tuned {
        let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
        mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev).expect("tune");
    }
    let bos = tok.encode("", true).ok().and_then(|e| e.get_ids().first().copied());
    // Optional: the source text, to check Mummu's tokenizer against llama.cpp's ids.
    let tokenizer = a.get(5).map(|f| {
        let text = std::fs::read_to_string(f).expect("text");
        let ids = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        let mine = &ids[..ids.len().min(tokens.len())];
        // llama.cpp's stream starts with BOS when the vocab adds one.
        let theirs = if bos.is_some() && tokens.first() == bos.as_ref() && ids.first() != bos.as_ref() { &tokens[1..] } else { &tokens[..] };
        let diverge = mine.iter().zip(theirs).position(|(x, y)| x != y);
        serde_json::json!({"mummu_ids": ids.len(), "llama_ids_used": tokens.len(), "llama_leading_bos": theirs.len() != tokens.len(), "first_divergence": diverge})
    });

    // One arm's per-row scores, and llama.cpp's NLL on the same rows.
    #[derive(Default)]
    struct Arm {
        nll: Vec<f64>,
        kld: Vec<f64>,
        top1: usize,
    }
    let mut base_nll: Vec<f64> = Vec::new();
    // Returns llama.cpp's NLL of the row.
    let score = |arm: &mut Arm, l: &[f32], c: usize, k: usize, target: usize| -> f64 {
        assert!(l.len() >= n_vocab, "mummu vocab {} < llama vocab {n_vocab}", l.len());
        let l = &l[..n_vocab];
        let (imax, &mx) = l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap();
        let lse = (mx as f64) + l.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
        // llama.cpp quantised base log-probs for this row.
        let o = lp0 + 2 * nv * ((c * per_chunk) + k);
        let scale = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let minlp = f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
        // The file holds nothing under `minlp` (16 below the row's best), so a
        // token less likely than that counts as that much in both engines.
        arm.nll.push((lse - l[target] as f64).min(-f64::from(minlp)));
        let q = |i: usize| u16::from_le_bytes(raw[o + 8 + 2 * i..o + 10 + 2 * i].try_into().unwrap());
        let base = |i: usize| (scale * f32::from(q(i)) + minlp) as f64;
        let (mut s, mut ib, mut bmax) = (0f64, 0usize, f64::NEG_INFINITY);
        for i in 0..n_vocab {
            let pb = base(i);
            if pb > bmax {
                bmax = pb;
                ib = i;
            }
            if pb > -16.0 {
                s += pb.exp() * (pb - (l[i] as f64 - lse));
            }
        }
        arm.kld.push(s);
        arm.top1 += usize::from(ib == imax);
        -base(target)
    };
    // On an accelerator whose graph has a static step, the static step (the
    // math the captured decode replays) runs on the same rows too, so the
    // production decode path is scored, paired, against both llama.cpp and
    // the ordinary step.
    let int = mummu::backend::int_dtype(&dev);
    let with_static = !mummu::backend::is_flex(&dev) && {
        g.static_on().store(true, std::sync::atomic::Ordering::Relaxed);
        g.static_ok(&dev)
    };
    let (mut dynamic, mut stat) = (Arm::default(), Arm::default());
    let t = std::time::Instant::now();
    for c in from..to {
        let (at, same) = (dynamic.nll.len(), dynamic.top1);
        let mut toks = tokens[c * ctx..(c + 1) * ctx].to_vec();
        if let Some(b) = bos {
            toks[0] = b;
        }
        let mut cache = g.new_cache();
        let first_row = logits(g.forward(&toks[..=first], 0, &mut cache, &dev));
        let max_ctx = ctx.div_ceil(mummu::nn::static_kv::BUCKET) * mummu::nn::static_kv::BUCKET;
        let mut st = with_static.then(|| {
            use mummu::capture::StaticDecode as _;
            let mut st = g.static_state(1, max_ctx, &dev);
            g.seed_static(&mut st, 0, &cache);
            st
        });
        let mut l = first_row.clone();
        let mut ls = first_row;
        for k in 0..per_chunk {
            let pos = first + k;
            if k > 0 {
                l = logits(g.forward(&toks[pos..=pos], pos, &mut cache, &dev));
                if let Some(st) = st.as_mut() {
                    use mummu::capture::StaticDecode as _;
                    let tk = burn::tensor::Tensor::<2, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(vec![toks[pos] as i32], [1, 1]), (&dev, int));
                    let ps = burn::tensor::Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(vec![pos as i32], [1]), (&dev, int));
                    ls = logits(g.forward_static(&tk, &ps, &[(toks[pos], pos)], st, mummu::nn::static_kv::bucket(pos, max_ctx)));
                }
            }
            let target = toks[pos + 1] as usize;
            base_nll.push(score(&mut dynamic, &l, c, k, target));
            if with_static {
                let _ = score(&mut stat, &ls, c, k, target);
            }
        }
        let (nll, base, kld) = (&dynamic.nll[at..], &base_nll[at..], &dynamic.kld[at..]);
        println!(
            "XKL_CHUNK {}",
            serde_json::json!({
                "chunk": c, "n": nll.len(), "nll": nll.iter().sum::<f64>(), "nll_llama": base.iter().sum::<f64>(),
                "kld": kld.iter().sum::<f64>(), "same": dynamic.top1 - same, "d2": nll.iter().zip(base).map(|(a, b)| (a - b).powi(2)).sum::<f64>(),
            })
        );
    }
    // Paired comparison of two per-row NLL series on identical rows: the
    // PPL ratio exp(mean(a - b)) and its standard error (delta method).
    let paired = |a: &[f64], b: &[f64]| {
        let n = a.len().max(1) as f64;
        let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
        let m = d.iter().sum::<f64>() / n;
        let var = d.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0).max(1.0);
        let ratio = m.exp();
        serde_json::json!({"ppl_ratio": ratio, "ratio_se": ratio * (var / n).sqrt(), "pct": (ratio - 1.0) * 100.0, "pct_se": ratio * (var / n).sqrt() * 100.0})
    };
    let ppl = |v: &[f64]| (v.iter().sum::<f64>() / v.len().max(1) as f64).exp();
    let report = |arm: &Arm| {
        let n = arm.nll.len().max(1) as f64;
        serde_json::json!({
            "ppl": ppl(&arm.nll),
            "kld_mean": arm.kld.iter().sum::<f64>() / n,
            "kld_max": arm.kld.iter().copied().fold(0f64, f64::max),
            "top1_same": arm.top1 as f64 / n,
            "vs_llama": paired(&arm.nll, &base_nll),
        })
    };
    let cnt = dynamic.nll.len();
    let n = cnt.max(1) as f64;
    // Paired SE of mean log PPL ratio. Tokens inside one chunk share context
    // and are correlated, so the SE is the larger of the per-token SE and
    // the chunk-cluster SE (chunk means, needs >= 2 chunks).
    let diffs: Vec<Vec<f64>> = dynamic.nll.chunks(per_chunk.max(1)).zip(base_nll.chunks(per_chunk.max(1))).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x - y).collect()).collect();
    let all: Vec<f64> = diffs.iter().flatten().copied().collect();
    let md = all.iter().sum::<f64>() / n;
    let se_tok = (all.iter().map(|d| (d - md).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n).sqrt();
    let cm: Vec<f64> = diffs.iter().map(|c| c.iter().sum::<f64>() / c.len().max(1) as f64).collect();
    let k = cm.len() as f64;
    let se_chunk = if cm.len() >= 2 {
        let mc = cm.iter().sum::<f64>() / k;
        (cm.iter().map(|d| (d - mc).powi(2)).sum::<f64>() / (k - 1.0) / k).sqrt()
    } else {
        f64::NAN
    };
    let se = if se_chunk.is_nan() { se_tok } else { se_tok.max(se_chunk) };
    let ratio = md.exp();
    let j = serde_json::json!({
        "model": path.file_name().map(|s| s.to_string_lossy().to_string()),
        "device": which, "tuned": tuned, "ctx": ctx, "chunks": to - from, "scored": cnt,
        "ppl_mummu": ppl(&dynamic.nll), "ppl_llama": ppl(&base_nll),
        "ppl_ratio": ratio, "ppl_ratio_se": ratio * se,
        "ppl_ratio_se_token": ratio * se_tok, "ppl_ratio_se_chunk": ratio * se_chunk,
        "budget_left": 0.03 - (ratio - 1.0), "resolved": ratio * se <= 0.01,
        "kld_mean": dynamic.kld.iter().sum::<f64>() / n, "kld_max": dynamic.kld.iter().copied().fold(0f64, f64::max),
        "top1_same": dynamic.top1 as f64 / n,
        "ordinary": report(&dynamic),
        "static": with_static.then(|| {
            let mut r = report(&stat);
            r["vs_ordinary"] = paired(&stat.nll, &dynamic.nll);
            r
        }),
        "seconds": t.elapsed().as_secs_f64(), "tokenizer": tokenizer,
    });
    println!("XKL_JSON {j}");
}
