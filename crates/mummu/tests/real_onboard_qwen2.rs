//! A real GGUF loaded and asked the language-model probes, every
//! feed-forward part converted to experts.
//! `MUMMU_GGUF_PATH=/path/qwen2.5-*.gguf cargo test --release -p mummu
//! --test real_onboard_qwen2 -- --ignored --nocapture --test-threads 1`

use std::path::PathBuf;
use std::time::Instant;

fn probes(o: &mummu::auto::Output) -> Vec<bool> {
    match o {
        mummu::auto::Output::Task { correct } => correct.clone(),
        _ => panic!("run_probes returns Output::Task"),
    }
}

fn gguf() -> Option<PathBuf> {
    std::env::var_os("MUMMU_GGUF_PATH").map(PathBuf::from).filter(|p| p.exists())
}

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_onboarded_moe_probes() {
    let Some(path) = gguf() else { return };
    let device = mummu::backend::cpu_device();
    let t = Instant::now();
    let ob = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options::default()).expect("onboard");
    eprintln!("onboard (Q4, every FFN converted to experts) in {:.1}s", t.elapsed().as_secs_f64());
    let tok = ob.tokenizer.as_ref().expect("tokenizer");
    let p = probes(&mummu::eval::run_probes(&ob.graph, tok, &device).unwrap());
    eprintln!("probes (keep-all): {}/{}", p.iter().filter(|c| **c).count(), p.len());
}
