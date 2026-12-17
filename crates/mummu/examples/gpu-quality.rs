//! GPU decode quality against the host on the same GGUF: teacher-forced
//! logits over a greedy continuation, KL(host ‖ device), NLL of the host's
//! argmax under each, and argmax agreement.
//!
//! `gpu-quality <gguf> [tokens]`
use mummu::models::CausalLm;

fn logits_seq(g: &mummu::onboard::Graph, ids: &[u32], plen: usize, device: &burn::tensor::Device) -> Vec<Vec<f32>> {
    let mut cache = g.new_cache();
    let mut out = Vec::new();
    let l = g.forward(&ids[..plen], 0, &mut cache, device);
    out.push(l.into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
    for i in plen..ids.len() - 1 {
        let l = g.forward(&ids[i..=i], i, &mut cache, device);
        out.push(l.into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
    }
    out
}

fn log_softmax(v: &[f32]) -> Vec<f64> {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = v.iter().map(|&x| (x as f64 - m).exp()).sum();
    v.iter().map(|&x| x as f64 - m - s.ln()).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = std::path::Path::new(&a[1]);
    let n: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let cpu = mummu::backend::cpu_device();
    #[cfg(feature = "cuda")]
    let gpu = mummu::backend::cuda_device();
    #[cfg(not(feature = "cuda"))]
    let gpu = mummu::backend::gpu_device();
    let hc = mummu::onboard::onboard_gguf(path, &cpu, mummu::onboard::Options::default()).expect("host load");
    let tok = hc.tokenizer.expect("tok");
    let text = "<|im_start|>user\nExplain how a refrigerator works.<|im_end|>\n<|im_start|>assistant\n";
    let prompt = tok.encode(text, false).unwrap().get_ids().to_vec();
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    let cont = rt
        .block_on(mummu::models::generate_constrained(&hc.graph, &prompt, n, &mummu::decode::SamplerOptions::greedy(), &cpu, |_| std::ops::ControlFlow::Continue(()), None))
        .unwrap()
        .ids;
    let mut ids = prompt.clone();
    ids.extend(&cont);
    let host = logits_seq(&hc.graph, &ids, prompt.len(), &cpu);
    drop(hc.graph);
    let dg = mummu::onboard::onboard_gguf(path, &gpu, mummu::onboard::Options::default()).expect("device load").graph;
    let dev = logits_seq(&dg, &ids, prompt.len(), &gpu);
    let (mut kl_sum, mut kl_max, mut agree, mut nll_h, mut nll_d) = (0.0f64, 0.0f64, 0usize, 0.0f64, 0.0f64);
    for (h, d) in host.iter().zip(&dev) {
        let (lh, ld) = (log_softmax(h), log_softmax(d));
        let kl: f64 = lh.iter().zip(&ld).map(|(p, q)| p.exp() * (p - q)).sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
        let (ah, ad) = (am(h), am(d));
        agree += usize::from(ah == ad);
        nll_h -= lh[ah];
        nll_d -= ld[ah];
    }
    let k = host.len() as f64;
    println!(
        "positions {} | KL(host||device) mean {:.3e} max {:.3e} | argmax agree {}/{} | NLL(host argmax) host {:.4} device {:.4}",
        host.len(),
        kl_sum / k,
        kl_max,
        agree,
        host.len(),
        nll_h / k,
        nll_d / k
    );
}
