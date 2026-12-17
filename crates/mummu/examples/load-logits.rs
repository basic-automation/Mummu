//! Dump the logits of a fixed prompt + 16 greedy steps (no tune) as raw f32:
//! `load-logits <gguf> <out.bin>`. Compares two builds' loads.
use mummu::models::CausalLm;
fn logits(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cpu_device();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(&a[1]), &dev, mummu::onboard::Options::default()).expect("load");
    let g = ob.graph;
    let p: Vec<u32> = (0..48u32).map(|i| 100 + (i * 37) % 5000).collect();
    let mut c = g.new_cache();
    let v = logits(g.forward(&p, 0, &mut c, &dev));
    let vocab = v.len() / p.len();
    let mut out: Vec<f32> = v[v.len() - vocab..].to_vec();
    let mut pos = p.len();
    for _ in 0..16 {
        let last = &out[out.len() - vocab..];
        let id = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
        let v = logits(g.forward(&[id], pos, &mut c, &dev));
        out.extend_from_slice(&v[v.len() - vocab..]);
        pos += 1;
    }
    let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
}
