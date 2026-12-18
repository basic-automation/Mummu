//! Multi-turn chat TTFT with and without cross-request prompt reuse
//! ([`mummu::reuse`]), through the same drivers mummu-serve dispatches to.
//!
//! `reuse-chat <gguf> <cpu|cuda> [prefix_tokens=4096] [turns=5] [gen=32] [reps=3]`
//!
//! A shared system prefix of about `prefix_tokens`, then `turns` user turns,
//! each answered greedily with up to `gen` tokens; turn `n + 1`'s prompt is
//! turn `n`'s prompt + reply + the next user message. Each turn runs twice,
//! alternating: `full` (fresh state, whole prefill) and `reuse` (the store
//! the earlier turns filled). Prints per-turn TTFT for both and whether the
//! greedy tokens are identical (they must be).

use std::time::Instant;

use mummu::decode::{Generated, SamplerOptions};
use mummu::models::CausalLm;

fn row(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
}

/// KL(p || q) over softmaxed logits, and whether the argmaxes agree.
fn judge(p: &[f32], q: &[f32]) -> (f64, bool) {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    let kl = p.iter().zip(q).map(|(&a, &b)| {
        let la = a as f64 - lp;
        la.exp() * (la - (b as f64 - lq))
    }).sum();
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0);
    (kl, am(p) == am(q))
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
    let arg = |i: usize, d: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (prefix_n, turns, ngen, reps) = (arg(3, 4096), arg(4, 5), arg(5, 32), arg(6, 3));

    let ob = mummu::onboard::onboard_gguf(&path, &dev, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tokenizer");
    let mut g = ob.graph;
    let sample = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let _ = mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(&path), sample, &dev);
    if !mummu::backend::is_flex(&dev) {
        let s = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
        let _ = mummu::onboard::static_step::tune(&g, &mummu::auto::file_id(&path), &s, 16, &dev);
    }

    let enc = |s: &str| tok.encode(s, false).unwrap().get_ids().to_vec();
    let para = "The printing press, developed in the fifteenth century, changed how knowledge moved between people. Workshops spread across Europe, books became cheaper, and literacy rose as pamphlets, newspapers and scientific journals carried ideas further than any scribe could. ";
    let mut sys = String::from("<|im_start|>system\nYou are a careful assistant. Reference notes follow.\n");
    while enc(&sys).len() < prefix_n {
        sys.push_str(para);
    }
    sys.push_str("<|im_end|>\n");
    let questions = [
        "Summarise the notes in one sentence.",
        "What changed for literacy?",
        "Name one effect on science.",
        "Why were books cheaper?",
        "Give a title for these notes.",
        "What came before the press?",
        "Who benefited most?",
        "Answer in five words: what was the impact?",
    ];
    let greedy = SamplerOptions::greedy();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let run = |prompt: &[u32], store: Option<&mummu::reuse::Store>| -> (f64, Vec<u32>) {
        let t = Instant::now();
        let mut first = None;
        let on = |_| {
            first.get_or_insert_with(|| t.elapsed().as_secs_f64());
            std::ops::ControlFlow::Continue(())
        };
        let req = mummu::capture::DecodeRequest { prompt_ids: prompt, max_tokens: ngen, opts: &greedy, device: &dev, mode: mummu::capture::step_mode() };
        let out: Generated = if !mummu::backend::is_flex(&dev) && mummu::capture::applies(&g, &req) {
            rt.block_on(mummu::capture::on_this_thread(Box::pin(mummu::capture::generate_reusing(&g, req, store, on, None)))).expect("gen")
        } else {
            rt.block_on(mummu::models::generate_reusing(&g, store, prompt, ngen, &greedy, &dev, on, None)).expect("gen")
        };
        (first.unwrap_or_else(|| t.elapsed().as_secs_f64()), out.ids)
    };
    // Warm every shape once.
    let _ = run(&enc(&sys), None);

    let load = || std::fs::read_to_string("/proc/loadavg").unwrap_or_default().split_whitespace().next().unwrap_or("").to_string();
    let mut full_t = vec![Vec::new(); turns];
    let mut reuse_t = vec![Vec::new(); turns];
    let mut same = true;
    // One store, as a server holds one per model: rep 0 is auto's judging
    // rep (its first hits are judged, served by full prefills) and is not
    // timed; every later rep starts from an emptied store that keeps the
    // verdict.
    let store = mummu::reuse::Store::new(&dev);
    for rep in 0..=reps {
        store.forget();
        let timed = rep > 0;
        let mut convo = enc(&sys);
        for turn in 0..turns {
            convo.extend(enc(&format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", questions[turn % questions.len()])));
            // Alternate which arm goes first, rep by rep.
            let (f, r) = if (rep + turn) % 2 == 0 {
                let f = run(&convo, None);
                (f, run(&convo, Some(&store)))
            } else {
                let r = run(&convo, Some(&store));
                (run(&convo, None), r)
            };
            if f.1 != r.1 {
                same = false;
                eprintln!("MISMATCH rep {rep} turn {turn}: full {:?} reuse {:?}", f.1, r.1);
            }
            println!(
                "rep {rep} turn {} prompt {} tok: full {:.0} ms, reuse {:.0} ms | load {}",
                turn + 1,
                convo.len(),
                f.0 * 1e3,
                r.0 * 1e3,
                load()
            );
            if rep == 1 {
                // The prompt's last-position logits three ways: two whole
                // prefills (the run-to-run floor) and one resumed from the
                // store, as the reuse arm just did.
                let prefill_c = |from: usize, mut c: <mummu::onboard::Graph as CausalLm>::Cache, chunk: usize| {
                    let mut done = from;
                    loop {
                        let end = (done + chunk).min(convo.len());
                        if end == convo.len() {
                            return row(g.forward(&convo[done..end], done, &mut c, &dev));
                        }
                        g.forward_advance(&convo[done..end], done, &mut c, &dev);
                        done = end;
                    }
                };
                let prefill = |from: usize, c| prefill_c(from, c, mummu::decode::prefill_chunk_len());
                let a = prefill(0, g.new_cache());
                // The engine's own chunk freedom: the same prompt prefilled
                // in 64-token chunks (a request with less room runs narrower).
                let n64 = prefill_c(0, g.new_cache(), 64);
                let b = prefill(0, g.new_cache());
                let (at, rc) = store.peek::<<mummu::onboard::Graph as CausalLm>::Cache>(&convo).map_or((0, g.new_cache()), |r| (r.at, r.cache));
                let r = prefill(at, rc);
                let (kf, af) = judge(&a, &b);
                let (kr, ar) = judge(&a, &r);
                let (kc, ac) = judge(&a, &n64);
                println!("  judge turn {}: full-vs-full KL {kf:.2e} argmax {af} | full-vs-chunk64 KL {kc:.2e} argmax {ac} | full-vs-reuse(at {at}) KL {kr:.2e} argmax {ar}", turn + 1);
            }
            if timed {
                full_t[turn].push(f.0);
                reuse_t[turn].push(r.0);
            }
            convo.extend_from_slice(&f.1);
            convo.extend(enc("<|im_end|>\n"));
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2] * 1e3
    };
    for t in 0..turns {
        println!("turn {} median TTFT: full {:.0} ms, reuse {:.0} ms", t + 1, med(&mut full_t[t]), med(&mut reuse_t[t]));
    }
    println!("auto verdict: {:?}", store.verdict());
    println!("greedy tokens identical: {same}");
}
