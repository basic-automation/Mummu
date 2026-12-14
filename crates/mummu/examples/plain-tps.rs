//! Plain greedy tok/s: `plain-tps <gguf> [reps] [prompt-repeat] [gen]`.
//! Reports prefill (time to first token) and decode rate separately.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let device = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&a[1]), &device, mummu::onboard::Options::default()).expect("load");
    let tok = ob.tokenizer.expect("tok");
    let g = ob.graph;
    let think = if g.mtp.is_some() { "<think>\n\n</think>\n\n" } else { "" };
    let rep: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let ngen: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);
    let body = "Write a short paragraph about the history of the printing press. ".repeat(rep);
    let text = format!("<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n{think}");
    let prompt = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let reps: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let prof = a.get(5).is_some_and(|s| s == "prof");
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
}
