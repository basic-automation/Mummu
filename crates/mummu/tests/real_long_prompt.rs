//! A long prompt on a real 35B file, in the shared tests: 4,096 tokens of
//! real text beside the weights on the card, twice. It fails on "did not
//! fit beside the weights" (the recovery #206 and #219 shipped behind) and
//! on a large slowdown against the recorded repeated-prompt times
//! (11–20 s on the 4070 Ti SUPER; the failures ran 30–116 s).
//!
//! ```text
//! MUMMU_35B_GGUF=~/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
//!   cargo test -p mummu --release --features cuda \
//!   --test real_long_prompt -- --ignored --nocapture
//! ```
//!
//! A split set is named by its first shard. `MUMMU_35B_PROMPT_BUDGET_S`
//! overrides the slowdown budget on a slower card; the allocation check has
//! no override. Like the other real-file gates, a missing env var skips
//! with a message instead of failing.

#![cfg(feature = "cuda")]

use mummu::models::CausalLm;
use mummu::onboard::{Options, onboard_gguf, place};

/// The prompt length the record's failures happened at.
const TOKENS: usize = 4096;

/// Seconds a repeated 4,096-token prompt may take. Twice the slowest good
/// repeated time in the record (20 s), still under every failure (30 s+).
const BUDGET_S: f64 = 40.0;

#[test]
#[ignore = "needs MUMMU_35B_GGUF (a 35B file, first shard) and a CUDA card"]
fn a_long_35b_prompt_fits_beside_the_weights_and_stays_fast() {
    let Some(path) = std::env::var_os("MUMMU_35B_GGUF").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set MUMMU_35B_GGUF to a local 35B GGUF (first shard of a split set)");
        return;
    };
    assert!(path.is_file(), "MUMMU_35B_GGUF is not a file: {}", path.display());
    let budget = std::env::var("MUMMU_35B_PROMPT_BUDGET_S").ok().and_then(|v| v.parse().ok()).unwrap_or(BUDGET_S);
    let card = mummu::backend::cuda_device();
    let ob = onboard_gguf(&path, &card, Options::default()).expect("the 35B file loads");
    let g = ob.graph;
    let tok = ob.tokenizer.expect("a 35B file carries its tokenizer");
    println!("placed: {}", place::describe_placement(&g).unwrap_or_default());

    // Real text, repeated to length: scattered ids touch more experts than
    // chat text does, and the record's times are chat-text times.
    let mut ids = Vec::new();
    while ids.len() < TOKENS {
        ids.extend(tok.encode(mummu_testkit::qwen4exp_fixture::LONG_PROMPT, false).expect("the long prompt encodes").get_ids());
    }
    ids.truncate(TOKENS);

    let read = |ids: &[u32]| {
        let t = std::time::Instant::now();
        let mut cache = g.new_cache();
        let logits = g.forward(ids, 0, &mut cache, &card);
        // The first word too: a prompt is not read until it answers.
        let next = g.forward(&[ids[0]], ids.len(), &mut cache, &card);
        let _ = logits;
        let secs = t.elapsed().as_secs_f64();
        let v: Vec<f32> = next.into_data().convert::<f32>().try_into_vec().expect("logits read back");
        assert!(v.iter().all(|x| x.is_finite()), "the answer is finite");
        secs
    };

    // Warm the card and the placement on a short prompt, as a server's
    // first requests do; the failures were on the long one after that.
    println!("512 tokens: {:.1} s", read(&ids[..512]));

    let before = place::did_not_fit();
    let first = read(&ids);
    let repeated = read(&ids);
    let retries = place::did_not_fit() - before;
    println!("{TOKENS} tokens: first {first:.1} s, repeated {repeated:.1} s, budget {budget:.0} s, did-not-fit retries {retries}");
    assert_eq!(retries, 0, "a {TOKENS}-token prompt did not fit beside the weights {retries} time(s)");
    assert!(repeated < budget, "a repeated {TOKENS}-token prompt took {repeated:.1} s, over the {budget:.0} s budget: a large slowdown");
}
