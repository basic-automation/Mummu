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
//! — llama-perplexity's convention, byte for byte.
//!
//! Mummu runs a prefill of the first `ctx/2 + 1` tokens then single-token
//! decode steps (the real decode path). Reports Mummu PPL, llama.cpp PPL on
//! the same rows, the paired PPL ratio mummu/llama with its paired standard
//! error (per token and per chunk cluster; `resolved` when <= 1%, a third
//! of the 3% quality budget), mean KL(llama || mummu), and top-1 agreement — the numbers
//! llama-perplexity `--kl-divergence` prints. Output: one `XKL_JSON {...}` line.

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

    let (mut nll, mut nll_base, mut kld, mut same, mut cnt) = (0f64, 0f64, 0f64, 0usize, 0usize);
    let mut kld_max = 0f64;
    // Paired per-token NLL differences (mummu - llama), by chunk.
    let mut diffs: Vec<Vec<f64>> = Vec::new();
    let t = std::time::Instant::now();
    for c in from..to {
        let before = (nll, nll_base, kld, same, cnt);
        let mut toks = tokens[c * ctx..(c + 1) * ctx].to_vec();
        if let Some(b) = bos {
            toks[0] = b;
        }
        diffs.push(Vec::with_capacity(per_chunk));
        let mut cache = g.new_cache();
        let mut l = logits(g.forward(&toks[..=first], 0, &mut cache, &dev));
        for k in 0..per_chunk {
            let pos = first + k;
            if k > 0 {
                l = logits(g.forward(&toks[pos..=pos], pos, &mut cache, &dev));
            }
            assert!(l.len() >= n_vocab, "mummu vocab {} < llama vocab {n_vocab}", l.len());
            let l = &l[..n_vocab];
            let target = toks[pos + 1] as usize;
            // Mummu log-softmax.
            let (imax, &mx) = l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap();
            let lse = (mx as f64) + l.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
            let nm = lse - l[target] as f64;
            nll += nm;
            // llama.cpp quantised base log-probs for this row.
            let o = lp0 + 2 * nv * ((c * per_chunk) + k);
            let scale = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
            let minlp = f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
            let q = |i: usize| u16::from_le_bytes(raw[o + 8 + 2 * i..o + 10 + 2 * i].try_into().unwrap());
            let base = |i: usize| (scale * f32::from(q(i)) + minlp) as f64;
            nll_base -= base(target);
            diffs.last_mut().unwrap().push(nm + base(target));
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
            kld += s;
            kld_max = kld_max.max(s);
            same += usize::from(ib == imax);
            cnt += 1;
        }
        let d = diffs.last().expect("pushed above");
        println!(
            "XKL_CHUNK {}",
            serde_json::json!({
                "chunk": c, "n": cnt - before.4, "nll": nll - before.0, "nll_llama": nll_base - before.1,
                "kld": kld - before.2, "same": same - before.3, "d2": d.iter().map(|x| x * x).sum::<f64>(),
            })
        );
    }
    let n = cnt.max(1) as f64;
    // Paired SE of mean log PPL ratio. Tokens inside one chunk share context
    // and are correlated, so the SE is the larger of the per-token SE and
    // the chunk-cluster SE (chunk means, needs >= 2 chunks).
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
        "ppl_mummu": (nll / n).exp(), "ppl_llama": (nll_base / n).exp(),
        "ppl_ratio": ratio, "ppl_ratio_se": ratio * se,
        "ppl_ratio_se_token": ratio * se_tok, "ppl_ratio_se_chunk": ratio * se_chunk,
        "budget_left": 0.03 - (ratio - 1.0), "resolved": ratio * se <= 0.01,
        "kld_mean": kld / n, "kld_max": kld_max, "top1_same": same as f64 / n,
        "seconds": t.elapsed().as_secs_f64(), "tokenizer": tokenizer,
    });
    println!("XKL_JSON {j}");
}
