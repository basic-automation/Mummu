//! Teacher-forced logits of `auto::LM_SAMPLE_TEXT`, one decode step per
//! token, dumped as raw f32 `[tokens, vocab]`: `load-logits <gguf> <out.bin>
//! [float|blocks] [cuda]`. Compares two builds' loads (KL / NLL / argmax against the
//! same dump of a reference); `float` dequantizes every weight to f32. Also
//! prints the text's perplexity and a greedy continuation, to hold against
//! llama.cpp's on the same file. `<gguf>` may be a checkpoint directory.
use mummu::models::CausalLm;
fn logits(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = match a.get(4).map(String::as_str) {
        #[cfg(feature = "cuda")]
        Some("cuda") => mummu::backend::cuda_device(),
        _ => mummu::backend::cpu_device(),
    };
    let path = std::path::Path::new(&a[1]);
    let load = || {
        if path.is_dir() {
            let tok = tokenizers::Tokenizer::from_file(path.join("tokenizer.json")).expect("tokenizer.json");
            return (mummu::onboard::onboard_dir(path, &dev).expect("load"), tok);
        }
        let ob = mummu::onboard::onboard_gguf(path, &dev, mummu::onboard::Options::default()).expect("load");
        let tok = ob.tokenizer.unwrap_or_else(|| {
            let f = mummu::gguf::GgufFile::open_sharded(path).expect("header");
            panic!("tokenizer: {:?}", mummu::tokenizer::tokenizer_from_gguf(&f).err())
        });
        (ob.graph, tok)
    };
    let (g, tok) = if a.get(3).is_some_and(|s| s == "float") { mummu::import::with_float_load(load) } else { load() };
    let ids = tok.encode(mummu::auto::LM_SAMPLE_TEXT, true).unwrap().get_ids().to_vec();
    let mut c = g.new_cache();
    let mut out: Vec<f32> = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        out.extend(logits(g.forward(&[id], pos, &mut c, &dev)));
    }
    // `<name>.mix`, when it is there: its tokens, to hold against another's.
    if let Ok(text) = std::fs::read_to_string(format!("{}.mix", a[2])) {
        println!("mix {:?}", tok.encode(text, false).unwrap().get_ids());
    }
    let vocab = out.len() / ids.len();
    let best = |row: &[f32]| (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j])).expect("a vocabulary");
    let nll: Vec<f64> = ids[1..]
        .iter()
        .zip(out.chunks(vocab))
        .map(|(&id, row)| {
            let peak = row.iter().copied().fold(f32::MIN, f32::max);
            let sum: f64 = row.iter().map(|v| f64::from(v - peak).exp()).sum();
            sum.ln() - f64::from(row[id as usize] - peak)
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let mean = nll.iter().sum::<f64>() / nll.len() as f64;
    // Log-probabilities of the likeliest next tokens.
    let last = &out[out.len() - vocab..];
    let peak = last.iter().copied().fold(f32::MIN, f32::max);
    let total = last.iter().map(|v| f64::from(v - peak).exp()).sum::<f64>().ln();
    let mut order: Vec<usize> = (0..vocab).collect();
    order.sort_by(|&i, &j| last[j].total_cmp(&last[i]));
    let top: Vec<String> = order[..5].iter().map(|&i| format!("{i}:{:.3}", f64::from(last[i] - peak) - total)).collect();
    println!("next {}", top.join(" "));
    let mut said = Vec::new();
    let mut next = best(&out[out.len() - vocab..]);
    for pos in ids.len()..ids.len() + 32 {
        #[allow(clippy::cast_possible_truncation)]
        let id = next as u32;
        said.push(id);
        next = best(&logits(g.forward(&[id], pos, &mut c, &dev)));
    }
    println!("{} tokens, perplexity {:.4}, then {said:?} {:?}", ids.len(), mean.exp(), tok.decode(&said, false).unwrap_or_default());
    let ids_b: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(format!("{}.ids", a[2]), ids_b).unwrap();
    let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&a[2], bytes).unwrap();
}
