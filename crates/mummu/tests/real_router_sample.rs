//! Routing quality of the FFN router's gate sample ([`mummu::auto::FFN_PROBE_STEPS`])
//! on qwen2.5 Q4: per stride and keep fraction, the unit picks it agrees on
//! with the whole gate (same inputs), teacher-forced perplexity over 64
//! steps, and the probe score.
//!
//! `MUMMU_GGUF_PATH=.../qwen2.5-1.5b-instruct-q4_k_m.gguf cargo test --release
//! -p mummu --test real_router_sample -- --ignored --nocapture`

use burn::tensor::Tensor;
use mummu::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn ppl<M: CausalLm>(m: &M, ids: &[u32], device: &burn::tensor::Device) -> f64 {
    let mut c = m.new_cache();
    let mut nll = 0f64;
    let mut logits = host(m.forward(&ids[..1], 0, &mut c, device));
    for (i, &next) in ids.iter().enumerate().skip(1) {
        let mx = logits.iter().copied().fold(f32::MIN, f32::max);
        let lse = f64::from(mx) + logits.iter().map(|v| f64::from(v - mx).exp()).sum::<f64>().ln();
        nll += lse - f64::from(logits[next as usize]);
        logits = host(m.forward(&[next], i, &mut c, device));
    }
    (nll / (ids.len() - 1) as f64).exp()
}

#[test]
#[ignore = "needs MUMMU_GGUF_PATH (qwen2.5 Q4 GGUF)"]
fn router_sample_quality_on_qwen2() {
    let Some(path) = std::env::var_os("MUMMU_GGUF_PATH") else { return };
    let device = mummu::backend::cpu_device();
    let f = mummu::gguf::GgufFile::open(path.as_ref()).unwrap();
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).unwrap();
    let text = format!("{0} {0} {0} {0}", mummu::auto::LM_SAMPLE_TEXT);
    let mut ids = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
    ids.truncate(65);
    let mut ob = mummu::onboard::onboard_gguf(path.as_ref(), &device, mummu::onboard::Options::default()).unwrap();
    mummu::onboard::moe::partition(&mut ob.graph, "router-sample-qwen2", mummu::auto::GRAPH_CLUSTERS);
    let pool = mummu::onboard::moe::pool(&ob.graph).unwrap();
    let probes = |g: &mummu::onboard::Graph| match mummu::eval::run_probes(g, &tok, &device).unwrap() {
        mummu::auto::Output::Task { correct } => format!("{}/{}", correct.iter().filter(|c| **c).count(), correct.len()),
        _ => "-".into(),
    };
    println!("keep 1: ppl {:.3}, probes {}", ppl(&ob.graph, &ids, &device), probes(&ob.graph));
    for keep in [0.5f32, 0.25] {
        pool.set_keep_fraction(keep);
        for stride in mummu::auto::FFN_PROBE_STEPS {
            pool.set_probe_stride(stride);
            mummu::nn::set_route_check(true);
            let p = ppl(&ob.graph, &ids, &device);
            let (both, full, sample) = mummu::nn::route_check_tally();
            mummu::nn::set_route_check(false);
            let agree = if stride == 1 {
                "exact".to_string()
            } else {
                format!("recall {:.3} precision {:.3}", both as f64 / full.max(1) as f64, both as f64 / sample.max(1) as f64)
            };
            println!("keep {keep} sample 1/{stride}: ppl {p:.3}, probes {}, unit picks vs whole gate: {agree}", probes(&ob.graph));
        }
    }
    pool.set_keep_fraction(1.0);
    pool.set_probe_stride(1);
}
