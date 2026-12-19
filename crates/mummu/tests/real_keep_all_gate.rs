//! Keep-all gate on real weights: prefill + 8 greedy steps, every step's
//! logits. Written to `$MUMMU_GATE_OUT/<model>.f32`; when
//! `$MUMMU_GATE_REF/<model>.f32` exists (the same test run on the base
//! commit), the logits must be the same bits. Also, for packed OLMoE, the
//! grouped routed decode must be the per-expert loop's bits.
//!
//! The gated logits load at f32 precision ([`mummu::import::with_float_load`],
//! the file's weights dequantized: the base commit's numerics). The native
//! k-quant load changes numerics on purpose; for it the test reports greedy
//! argmax agreement with the f32 logits (not gated).
//!
//! ```text
//! MUMMU_OLMOE_GGUF=… MUMMU_QWEN35_GGUF=… MUMMU_LFM2_GGUF=… \
//! MUMMU_GATE_OUT=dir [MUMMU_GATE_REF=dir] \
//!   cargo test --release -p mummu --test real_keep_all_gate -- --ignored --nocapture --test-threads 1
//! ```

use std::path::PathBuf;

use mummu::models::CausalLm;

const PROMPT: [u32; 12] = [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 576, 3974];

fn run<M: CausalLm>(m: &M) -> Vec<f32> {
    let device = mummu::backend::cpu_device();
    let host = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32;
    let mut c = m.new_cache();
    let mut all = host(m.forward(&PROMPT, 0, &mut c, &device));
    let vocab = all.len();
    for i in 0..8 {
        let next = argmax(&all[all.len() - vocab..]);
        all.extend(host(m.forward(&[next], PROMPT.len() + i, &mut c, &device)));
    }
    all
}

/// [`run`] teacher-forced along the greedy tokens of `reference` (its
/// logits rows), so each row compares the same inputs.
fn run_forced<M: CausalLm>(m: &M, reference: &[f32], vocab: usize) -> Vec<f32> {
    let device = mummu::backend::cpu_device();
    let host = |t: burn::tensor::Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0 as u32;
    let mut c = m.new_cache();
    let mut all = host(m.forward(&PROMPT, 0, &mut c, &device));
    for i in 0..8 {
        let next = argmax(&reference[i * vocab..(i + 1) * vocab]);
        all.extend(host(m.forward(&[next], PROMPT.len() + i, &mut c, &device)));
    }
    all
}

fn gate(name: &str, logits: &[f32]) {
    let Some(out) = std::env::var_os("MUMMU_GATE_OUT").map(PathBuf::from) else { return };
    std::fs::create_dir_all(&out).unwrap();
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.join(format!("{name}.f32")), &bytes).unwrap();
    if let Some(r) = std::env::var_os("MUMMU_GATE_REF").map(PathBuf::from)
        && let Ok(want) = std::fs::read(r.join(format!("{name}.f32")))
    {
        let want: Vec<f32> = want.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let d = logits.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let same = logits.len() == want.len() && logits.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("{name}: keep-all vs base commit: max|Δ| {d:e}, bit-identical {same}");
        assert!(same, "{name}: keep-all moved (max|Δ| {d:e})");
    } else {
        println!("{name}: logits written ({} values)", logits.len());
    }
}

/// Argmax agreement of every logits row (prefill + 8 teacher-forced steps:
/// 9 rows) of `native` with `f32`; returns the count.
fn agreement(name: &str, f32: &[f32], native: &[f32], vocab: usize) -> usize {
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0;
    let rows = f32.len().min(native.len()) / vocab;
    let same = (0..rows).filter(|r| argmax(&f32[r * vocab..(r + 1) * vocab]) == argmax(&native[r * vocab..(r + 1) * vocab])).count();
    println!("{name}: native load vs f32 (teacher-forced): argmax identical {same}/{rows} rows");
    same
}

fn path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from).filter(|p| p.exists())
}

#[test]
#[ignore = "needs real weights"]
fn keep_all_on_real_weights() {
    let device = mummu::backend::cpu_device();
    if let Some(p) = path("MUMMU_LFM2_GGUF") {
        let load = || mummu::models::lfm2::load_from_gguf(&p, &device).expect("lfm2");
        let f = run(&mummu::import::with_float_load(load));
        gate("lfm2", &f);
        let m = load();
        agreement("lfm2", &f, &run_forced(&m, &f, f.len() / 9), f.len() / 9);
    }
    if let Some(p) = path("MUMMU_QWEN35_GGUF") {
        let load = || mummu::models::qwen35::load_from_gguf(&p, &device).expect("qwen35");
        let f = run(&mummu::import::with_float_load(load));
        gate("qwen35", &f);
        let m = load();
        agreement("qwen35", &f, &run_forced(&m, &f, f.len() / 9), f.len() / 9);
    }
    if let Some(p) = path("MUMMU_OLMOE_GGUF") {
        let load = || mummu::models::olmoe::load_from_gguf(&p, &device).expect("olmoe");
        let f = run(&mummu::import::with_float_load(load));
        gate("olmoe", &f);
        let m = load();
        // Regression: the native load once left OLMoE's attention and head
        // as the store's zero blocks (0/9). k-quant rounding may flip a
        // close call, not most rows.
        let same = agreement("olmoe", &f, &run_forced(&m, &f, f.len() / 9), f.len() / 9);
        assert!(same >= 7, "olmoe: native load disagrees with f32 on {} of 9 rows", 9 - same);
        // Packed experts: the grouped routed decode vs the per-expert loop.
        let q = mummu::models::olmoe::load_from_gguf_quantized(&p, &device, mummu::quant::QuantPolicy::Q4).expect("olmoe q4");
        // One settling run first: the k-quant prefill route race answers
        // its first call with the integer arm and later calls with the
        // winner, so both compared runs must come after it.
        let _ = run(&q);
        let grouped = run(&q);
        mummu::nn::set_experts_only(true);
        let alone = run(&q);
        mummu::nn::set_experts_only(false);
        let same = grouped.iter().zip(&alone).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("olmoe q4: grouped routed decode vs per-expert loop: bit-identical {same}");
        assert!(same, "olmoe q4: grouped routed decode moved");
    }
}
