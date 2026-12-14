//! Onboarded graph vs the hand-written qwen2 forward on a real GGUF: logit
//! parity, greedy identity, prefill/decode speed, LM probes; then the
//! dense→MoE pass and what `auto` kept. Since the migration the qwen2
//! forward IS the graph, so "old vs new" here compares the graph with
//! itself; the pre-migration numbers are in the onboarding commit.
//! `MUMMU_GGUF_PATH=/path/qwen2.5-*.gguf cargo test --release -p mummu
//! --test real_onboard_qwen2 -- --ignored --nocapture --test-threads 1`

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::{Device, Tensor};
use mummu::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let n = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

/// (prefill tok/s, decode tok/s): best of `reps` runs.
fn speed<M: CausalLm>(m: &M, prompt: &[u32], steps: usize, reps: usize, device: &Device) -> (f64, f64) {
    let (mut pre, mut dec) = (0f64, 0f64);
    for _ in 0..reps {
        let mut c = m.new_cache();
        let t = Instant::now();
        let mut last = host(m.forward(prompt, 0, &mut c, device));
        pre = pre.max(prompt.len() as f64 / t.elapsed().as_secs_f64());
        let t = Instant::now();
        for i in 0..steps {
            let id = last.iter().enumerate().fold((0, f32::MIN), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
            last = host(m.forward(&[id as u32], prompt.len() + i, &mut c, device));
        }
        dec = dec.max(steps as f64 / t.elapsed().as_secs_f64());
    }
    (pre, dec)
}

fn probes(o: &mummu::auto::Output) -> Vec<bool> {
    match o {
        mummu::auto::Output::Task { correct } => correct.clone(),
        _ => panic!("run_probes returns Output::Task"),
    }
}

fn gguf() -> Option<PathBuf> {
    std::env::var_os("MUMMU_GGUF_PATH").map(PathBuf::from).filter(|p| p.exists())
}

/// Logit cosine over prefill + 8 teacher-forced steps, and greedy identity.
fn parity<A: CausalLm, B: CausalLm>(old: &A, new: &B, prompt: &[u32], device: &Device) -> f64 {
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32;
    let (mut ca, mut cb) = (old.new_cache(), new.new_cache());
    let a = host(old.forward(prompt, 0, &mut ca, device));
    let b = host(new.forward(prompt, 0, &mut cb, device));
    let mut worst = cosine(&a, &b);
    let mut next = argmax(&a);
    for i in 0..8 {
        let a = host(old.forward(&[next], prompt.len() + i, &mut ca, device));
        let b = host(new.forward(&[next], prompt.len() + i, &mut cb, device));
        worst = worst.min(cosine(&a, &b));
        next = argmax(&a);
    }
    let ga = pollster::block_on(old.greedy_generate(prompt, 32, device)).unwrap();
    let gb = pollster::block_on(new.greedy_generate(prompt, 32, device)).unwrap();
    assert_eq!(ga, gb, "greedy differs");
    worst
}

#[test]
#[ignore = "needs a local qwen2 GGUF (MUMMU_GGUF_PATH)"]
fn real_qwen2_graph_parity_speed_and_probes() {
    let Some(path) = gguf() else { return };
    let device = mummu::backend::cpu_device();
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    let prompt = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();

    // Correctness on the loader's f32 weights.
    {
        let old = mummu::models::qwen2::load_from_gguf(&path, &device).expect("load");
        let new = mummu::onboard::ingest::qwen2(&old);
        let c = parity(&old, &new, &prompt, &device);
        eprintln!("f32: worst logit cosine {c:.7}, greedy identical");
        assert!(c >= 0.999);
    }

    // The packed path: Q4S weights through nn::linear's GEMV/GEMM, shared
    // by both (ingest clones the quantized handles).
    let mut old = mummu::models::qwen2::load_from_gguf(&path, &device).expect("load");
    old.quantize_linears(mummu::quant::QuantPolicy::Q4);
    let new = mummu::onboard::ingest::qwen2(&old);
    let c = parity(&old, &new, &prompt, &device);
    eprintln!("q4: worst logit cosine {c:.7}, greedy identical");
    assert!(c >= 0.999);

    // Speed, interleaved so machine load hits both alike.
    let _ = speed(&old, &prompt, 4, 1, &device);
    let _ = speed(&new, &prompt, 4, 1, &device);
    let (mut so, mut sn) = ((0f64, 0f64), (0f64, 0f64));
    for _ in 0..5 {
        let o = speed(&old, &prompt, 32, 1, &device);
        let n = speed(&new, &prompt, 32, 1, &device);
        eprintln!("  run: old {:.1}/{:.2}  new {:.1}/{:.2}", o.0, o.1, n.0, n.1);
        so = (so.0.max(o.0), so.1.max(o.1));
        sn = (sn.0.max(n.0), sn.1.max(n.1));
    }
    eprintln!("q4 old: prefill {:.1} tok/s, decode {:.2} tok/s (best of 5)", so.0, so.1);
    eprintln!("q4 new: prefill {:.1} tok/s, decode {:.2} tok/s (best of 5)", sn.0, sn.1);

    let po = probes(&mummu::eval::run_probes(&old, &tok, &device).unwrap());
    let pn = probes(&mummu::eval::run_probes(&new, &tok, &device).unwrap());
    let score = |v: &[bool]| v.iter().filter(|c| **c).count();
    eprintln!("q4 probes: old {}/{}, new {}/{}", score(&po), po.len(), score(&pn), pn.len());
    assert_eq!(po, pn, "probe results differ");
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
