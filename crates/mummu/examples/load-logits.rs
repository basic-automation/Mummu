//! Teacher-forced logits of `auto::LM_SAMPLE_TEXT`, one decode step per
//! token, dumped as raw f32 `[tokens, vocab]`: `load-logits <gguf> <out.bin>
//! [float]`. Compares two builds' loads (KL / NLL / argmax against the
//! same dump of a reference); `float` dequantizes every weight to f32.
use mummu::models::CausalLm;
fn logits(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cpu_device();
    let load = || mummu::onboard::onboard_gguf(std::path::Path::new(&a[1]), &dev, mummu::onboard::Options::default()).expect("load");
    let ob = if a.get(3).is_some_and(|s| s == "float") { mummu::import::with_float_load(load) } else { load() };
    let tok = ob.tokenizer.expect("tokenizer");
    let g = ob.graph;
    let ids = tok.encode(mummu::auto::LM_SAMPLE_TEXT, false).unwrap().get_ids().to_vec();
    let mut c = g.new_cache();
    let mut out: Vec<f32> = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        out.extend(logits(g.forward(&[id], pos, &mut c, &dev)));
    }
    let ids_b: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(format!("{}.ids", a[2]), ids_b).unwrap();
    let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
}
