//! Plain greedy tok/s: `plain-tps <gguf> [reps] [prompt-repeat|auto|p<N>|u<N>] [gen] [prof] [tuned]`.
//!
//! Reports prefill (time to first token) and decode rate separately.
//!
//! Arg 3 is a branching argument:
//!   - A plain number → prompt-repeat count (PR #114); then arg 4 = gen, arg 5 = "prof".
//!   - "auto"        → auto-tune mode   (PR #115).
//!   - "p<N>"        → pinned  pool     (PR #115).
//!   - "u<N>"        → unpinned pool    (PR #115).
//!   - omitted       → defaults.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let device = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&a[1]), &device, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tok");

    let reps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let arg3: String = a.get(3).cloned().unwrap_or_default();

    let pin_mode = arg3 == "auto" || arg3.starts_with('p') || arg3.starts_with('u');
    let prompt_repeat_mode = !pin_mode && !arg3.is_empty() && arg3.parse::<usize>().is_ok();

    let mut g = ob.graph;
    if !pin_mode {
        // Non-pin mode: plain prompt-repeat example (PR #114 path)
        // `tuned`: auto's picks, as real use runs (else the untuned defaults).
        if a.iter().any(|s| s == "tuned") {
            mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(std::path::Path::new(&a[1])), tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec(), &device).expect("tune");
        }
        let rep: usize = if prompt_repeat_mode { arg3.parse().unwrap() } else { 1 };
        let ngen: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
        let prof = a.get(5).is_some_and(|s| s == "prof");
        let think = if g.mtp.is_some() { " thinking\n\n response\n\n" } else { "" };
        let body = "Write a short paragraph about the history of the printing press. ".repeat(rep);
        let text = format!("<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n{think}");
        let prompt = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        for r in 0..=reps {
            if prof && r == 1 {
                mummu::prof::reset();
                mummu::prof::set_enabled(true);
            }
            let t = Instant::now();
            let mut first = None;
            let out = rt
                .block_on(mummu::decode::speculative_loop_with(&g, &prompt, ngen, &mummu::decode::SamplerOptions::greedy(), &device, |_| {
                    first.get_or_insert_with(|| t.elapsed().as_secs_f64());
                    std::ops::ControlFlow::Continue(())
                }, mummu::spec::Mode::Off, None))
                .unwrap();
            let s = t.elapsed().as_secs_f64();
            let f = first.unwrap_or(s);
            let n = out.ids.len();
            let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
            if r > 0 {
                println!(
                    "prompt {} tok {:.0} ms = {:.1} tok/s | decode {} tok = {:.2} tok/s | load {}",
                    prompt.len(), f * 1e3, prompt.len() as f64 / f, n.saturating_sub(1), (n.saturating_sub(1)) as f64 / (s - f), load.split_whitespace().next().unwrap_or("")
                );
            }
        }
        if prof {
            print!("{}", mummu::prof::folded());
        }
        return;
    }

    // Pin mode (PR #115 path): auto, p<N>, u<N>
    if arg3 == "auto" {
        mummu::auto::tune_graph(&mut g, &mummu::auto::file_id(std::path::Path::new(&a[1])), tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec(), &device).expect("tune");
    }
    let think = if g.mtp.is_some() { " thinking\n\n response\n\n" } else { "" };
    let text = format!("<|im_start|>user\nWrite a short paragraph about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n{think}");
    let prompt = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();

    let unpinned = arg3.starts_with('u');
    let th: usize = if arg3 != "auto" { arg3.trim_start_matches('p').trim_start_matches('u').parse().unwrap_or(0) } else { 0 };
    let pool = (th > 0).then(|| if unpinned { rayon::ThreadPoolBuilder::new().num_threads(th).build().unwrap() } else { mummu::backend::pinned_pool(mummu::backend::cpus_ranked().into_iter().take(th).collect(), th).unwrap() });
    let run = || {
        for r in 0..=reps {
            let t = Instant::now();
            let mut first = None;
            let out = rt.block_on(mummu::decode::speculative_loop_with(&g, &prompt, 64, &mummu::decode::SamplerOptions::greedy(), &device, |_| { if first.is_none() { first = Some(t.elapsed().as_secs_f64()); } std::ops::ControlFlow::Continue(()) }, mummu::spec::Mode::Off, None)).unwrap();
            let s = t.elapsed().as_secs_f64();
            let f = first.unwrap_or(0.0);
            let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
            if r > 0 { println!("{arg3} prompt {} tok {:.0} ms ({:.1} tok/s) decode {:.2} tok/s load {}", prompt.len(), f*1e3, prompt.len() as f64/f, (out.ids.len()-1) as f64 / (s-f), load.split_whitespace().next().unwrap_or("")); }
        }
    };
    match &pool { Some(p) => p.install(run), None => run() }
}