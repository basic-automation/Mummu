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
    for rep in 0..reps {
        let store = mummu::reuse::Store::new(&dev);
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
            full_t[turn].push(f.0);
            reuse_t[turn].push(r.0);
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
    println!("greedy tokens identical: {same}");
}
