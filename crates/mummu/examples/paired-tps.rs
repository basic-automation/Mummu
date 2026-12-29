//! Prompt time and decode rate of files against each other, a turn each:
//!
//! `paired-tps <cpu|cuda> <rounds> <prompt tokens> <gen> [tuned] <gguf>...`
//!
//! Every file is loaded and warmed first; then the rounds go through them in
//! order, forward and back, so that what else the machine does falls on all
//! of them alike. Medians, and the median of each round's ratio to the first
//! file. One file alone also says what memory the process holds.

use std::time::Instant;

use mummu::capture::{DecodeRequest, StepMode, applies, replays};
use mummu::onboard::Graph;
use mummu::decode::{SamplerOptions, speculative_loop_with};

fn held(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
}

/// Seconds of processor time all threads have taken.
fn worked() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let f: Vec<f64> = s.rsplit(')').next().unwrap_or("").split_whitespace().map(|v| v.parse().unwrap_or(0.0)).collect();
    f.get(11..13).map_or(0.0, |f| (f[0] + f[1]) / 100.0)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What ran: recorded or not, and how many of a routed layer's experts.
fn on(g: &Graph, recorded: bool) -> String {
    let experts = g.experts_on().map_or_else(String::new, |(k, n)| format!(", {k} of {n} experts on"));
    format!("{}{experts}", if recorded { "recorded steps replayed" } else { "steps not recorded" })
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let device = match a[0].as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => mummu::backend::cuda_device(),
        _ => mummu::backend::cpu_device(),
    };
    let [rounds, len, ngen] = [1, 2, 3].map(|i| a[i].parse::<usize>().expect("a number"));
    let tuned = a[4] == "tuned";
    let files = &a[if tuned { 5 } else { 4 }..];
    let rt = tokio::runtime::Builder::new_current_thread().build().expect("a runtime");
    let graphs: Vec<_> = files
        .iter()
        .map(|f| {
            let path = std::path::Path::new(f);
            let ob = mummu::onboard::onboard_gguf(path, &device, mummu::onboard::Options::default()).expect("loads");
            let tok = ob.tokenizer.expect("a tokenizer");
            let ids = |t: &str| tok.encode(t, false).expect("encodes").get_ids().to_vec();
            let mut g = ob.graph;
            if tuned {
                mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(path), ids(mummu::auto::LM_SAMPLE_TEXT), &device).expect("tunes");
            }
            // A question at the end, so that the answer goes on for a while.
            let text = "The history of the printing press begins long before Gutenberg, with seals, stamps and carved blocks of wood. ".repeat(len / 16 + 1);
            let all = ids(&format!("{text}<|im_end|>\n<|im_start|>user\nTell me the history of the printing press in ten long paragraphs.<|im_end|>\n<|im_start|>assistant\n"));
            (g, all[all.len() - len..].to_vec())
        })
        .collect();
    // What a request would get, by the server's own rule.
    let recorded = |g: &Graph, prompt: &[u32]| {
        let req = DecodeRequest { prompt_ids: prompt, max_tokens: ngen, opts: &SamplerOptions::greedy(), device: &device, mode: mummu::capture::step_mode() };
        !mummu::backend::is_flex(&device) && applies(g, &req)
    };
    for (f, (g, prompt)) in files.iter().zip(&graphs) {
        assert!(recorded(g, prompt) || !g.static_capturable(&device) || mummu::backend::is_flex(&device), "{f}: a server would record this file's step and replay it; say `tuned`, or its speed here means nothing");
    }
    let run = |i: usize| {
        let (g, prompt) = &graphs[i];
        let (t, mut first) = (Instant::now(), None::<(f64, f64)>);
        let greedy = SamplerOptions::greedy();
        let on_token = |_| {
            first.get_or_insert_with(|| (t.elapsed().as_secs_f64(), worked()));
            std::ops::ControlFlow::Continue(())
        };
        // A step that can be recorded runs recorded, as a request's does.
        let (whole, from) = (recorded(g, prompt), replays());
        let out = if whole {
            let req = DecodeRequest { prompt_ids: prompt, max_tokens: ngen, opts: &greedy, device: &device, mode: StepMode::Captured };
            rt.block_on(mummu::capture::generate(g, req, on_token, None))
        } else {
            rt.block_on(speculative_loop_with(g, prompt, ngen, &greedy, &device, on_token, mummu::spec::Mode::Off, None))
        }
        .expect("runs");
        let (all, (first, before)) = (t.elapsed().as_secs_f64(), first.expect("a token"));
        // The step that ends an answer is no token: a short one would seem slow.
        assert_eq!(out.ids.len(), ngen, "the answer ended early");
        let replayed = replays() - from;
        assert!(!whole || replayed as usize + 1 >= ngen, "{replayed} replays for {ngen} tokens");
        let more = (ngen - 1) as f64;
        (first * 1e3, more / (all - first), (worked() - before) * 1e3 / more)
    };
    for i in 0..graphs.len() {
        (0..3).for_each(|_| drop(run(i)));
    }
    let load = || std::fs::read_to_string("/proc/loadavg").unwrap_or_default().split_whitespace().next().unwrap_or("").to_string();
    let from = load();
    let mut seen = vec![Vec::new(); graphs.len()];
    for r in 0..rounds {
        for i in 0..graphs.len() {
            let i = if r % 2 == 0 { i } else { graphs.len() - 1 - i };
            seen[i].push(run(i));
        }
    }
    println!("{}, {len} prompt tokens, {ngen} made, {rounds} rounds, load {from} to {}", a[0], load());
    for ((f, s), (g, prompt)) in files.iter().zip(&seen).zip(&graphs) {
        let of = |k: &dyn Fn(&(f64, f64, f64), &(f64, f64, f64)) -> f64| median(s.iter().zip(&seen[0]).map(|(s, z)| k(s, z)).collect());
        println!(
            "  prompt {:.1} ms ({:.2}x), {:.1} tokens a second ({:.2}x), {:.1} ms of processor each; {}  {}",
            of(&|s, _| s.0),
            of(&|s, z| s.0 / z.0),
            of(&|s, _| s.1),
            of(&|s, z| s.1 / z.1),
            of(&|s, _| s.2),
            on(g, recorded(g, prompt)),
            std::path::Path::new(f).file_name().unwrap_or_default().to_string_lossy()
        );
    }
    if files.len() == 1 {
        println!("  resident {:.0} MiB, of it {:.0} not the file's; most {:.0}", held("VmRSS:"), held("RssAnon:"), held("VmHWM:"));
        if let Some(b) = mummu::backend::persistent_memory(&device) {
            println!("  card: {:.0} MiB taken for good", b as f64 / 1048576.0);
        }
    }
}
