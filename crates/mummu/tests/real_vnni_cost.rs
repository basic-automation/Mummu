//! What the host VNNI twin costs on real weights: qwen2.5 Q4 with the VNNI
//! kernel vs the exact i8 kernel over the same stored Q4 grid, both against
//! the dequantized-f32 loader weights. Teacher-forced over the sample text:
//! perplexity and per-step argmax agreement with the f32 reference, plus the
//! probe score.
//!
//! `MUMMU_GGUF_PATH=.../qwen2.5-1.5b-instruct-q4_k_m.gguf cargo test --release
//! -p mummu --test real_vnni_cost -- --ignored --nocapture`

use burn::tensor::Tensor;
use mummu::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0
}

/// Per position (after the first): logits' argmax and log-prob of the true next token.
fn teacher<M: CausalLm>(m: &M, ids: &[u32], device: &burn::tensor::Device) -> (Vec<usize>, f64) {
    let mut c = m.new_cache();
    let mut am = Vec::new();
    let mut nll = 0f64;
    let mut logits = host(m.forward(&ids[..1], 0, &mut c, device));
    for (i, &next) in ids.iter().enumerate().skip(1) {
        am.push(argmax(&logits));
        let mx = logits.iter().copied().fold(f32::MIN, f32::max);
        let lse = f64::from(mx) + logits.iter().map(|v| f64::from(v - mx).exp()).sum::<f64>().ln();
        nll += lse - f64::from(logits[next as usize]);
        logits = host(m.forward(&[next], i, &mut c, device));
    }
    (am, (nll / (ids.len() - 1) as f64).exp())
}

#[test]
#[ignore = "needs MUMMU_GGUF_PATH (qwen2.5 Q4 GGUF)"]
fn vnni_twin_cost_on_qwen2() {
    let Some(path) = std::env::var_os("MUMMU_GGUF_PATH") else { return };
    let device = mummu::backend::cpu_device();
    let f = mummu::gguf::GgufFile::open(path.as_ref()).unwrap();
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).unwrap();
    let text = format!("{0} {0} {0} {0}", mummu::auto::LM_SAMPLE_TEXT);
    let mut ids = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    ids.truncate(65); // 64 teacher-forced steps
    let reference = mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options { quant: mummu::quant::QuantPolicy::Off }).unwrap().graph;
    let q4 = mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options::default()).unwrap().graph;
    let (ra, rppl) = teacher(&reference, &ids, &device);
    let score = |m: &mummu::onboard::Graph| {
        let o = mummu::eval::run_probes(m, &tok, &device).unwrap();
        match o {
            mummu::auto::Output::Task { correct } => correct.iter().filter(|c| **c).count(),
            _ => 0,
        }
    };
    println!("f32 dequant reference: ppl {rppl:.3}, probes {}", score(&reference));
    for (name, off) in [("q4 vnni", false), ("q4 exact i8", true)] {
        mummu::flex::registry::force_disable(off);
        let (a, ppl) = teacher(&q4, &ids, &device);
        let agree = a.iter().zip(&ra).filter(|(x, y)| x == y).count();
        println!("{name}: ppl {ppl:.3}, argmax agrees with f32 on {agree}/{} steps, probes {}", a.len(), score(&q4));
    }
    mummu::flex::registry::force_disable(false);
}
