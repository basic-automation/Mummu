//! Speculative decode (prompt-lookup drafter) on a real qwen2 GGUF:
//! greedy output identical to plain decode, plus acceptance and speed-up.
//! `MUMMU_GGUF_PATH=/path/qwen2.5-*.gguf cargo test --release -p mummu
//! --test real_specdec_qwen2 -- --ignored --nocapture`

use std::ops::ControlFlow;
use std::path::PathBuf;

use mummu::decode::{SamplerOptions, speculative_loop, take_spec_stats};
use mummu::spec::Mode;

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_speculative_decode_is_exact_and_reports_speedup() {
    let Some(path) = std::env::var_os("MUMMU_GGUF_PATH").map(PathBuf::from).filter(|p| p.exists()) else {
        eprintln!("MUMMU_GGUF_PATH not set; skipping");
        return;
    };
    let device = mummu::backend::cpu_device();
    let m = mummu::models::qwen2::load_from_gguf(&path, &device).expect("load");
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    // A prompt whose answer repeats its input (what prompt lookup drafts
    // from) and plain prose (where it mostly cannot).
    let prompts = [
        ("repetitive", "<|im_start|>user\nRepeat this list exactly, then say done:\n\
            apples, bananas, cherries, dates, elderberries, figs, grapes, honeydew, \
            kiwis, lemons, mangoes, nectarines, oranges, papayas<|im_end|>\n<|im_start|>assistant\n"),
        ("prose", "<|im_start|>user\nWrite a short paragraph about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n"),
    ];
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let max = 48;
    let modes = [Mode::Off, Mode::Fixed(2), Mode::Fixed(4), Mode::Fixed(6), Mode::Auto];
    let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for (name, text) in prompts {
        let prompt = tok.encode(text, false).expect("encode").get_ids().to_vec();
        let run = |mode: Mode| {
            let t = std::time::Instant::now();
            let g = rt
                .block_on(speculative_loop(&m, &prompt, max, &SamplerOptions::greedy(), &device, |_| ControlFlow::Continue(()), mode))
                .expect("generate");
            (g.ids, t.elapsed().as_secs_f64())
        };
        let _ = run(Mode::Off); // warm
        let _ = take_spec_stats();
        let mut best = vec![f64::INFINITY; modes.len()];
        let mut stats = vec![(0usize, 0usize); modes.len()];
        let mut plain: Option<Vec<u32>> = None;
        // Interleaved reps, minimum per mode: other processes only add time.
        for _ in 0..reps {
            for (i, &mode) in modes.iter().enumerate() {
                let (ids, t) = run(mode);
                let (d, k) = take_spec_stats();
                match &plain {
                    None => plain = Some(ids),
                    Some(p) => assert_eq!(&ids, p, "{name} {mode:?}: speculative greedy must equal plain greedy"),
                }
                best[i] = best[i].min(t);
                stats[i] = (stats[i].0 + d, stats[i].1 + k);
            }
        }
        let n = plain.as_ref().map_or(0, Vec::len) as f64;
        for (i, mode) in modes.iter().enumerate() {
            let (d, k) = stats[i];
            eprintln!(
                "{name} {mode:?}: {:.2} tok/s, speed-up {:.2}x, acceptance {k}/{d} = {:.0}%",
                n / best[i],
                best[0] / best[i],
                100.0 * k as f64 / d.max(1) as f64
            );
        }
    }
}
