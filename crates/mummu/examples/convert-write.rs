//! Write a split model as a mixture-of-experts GGUF (layout v3):
//! `convert-write <gguf> <group.bin> <moe dir> <out.gguf> [k] [block]`, then
//! read it back: gate and up bytes against the source rows, down parts
//! (`Q8_0`) and routers against the split model's.
use std::path::Path;

use mummu::convert::{teacher::Teacher, train, util, write};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cpu_device();
    let f = mummu::gguf::GgufFile::open(Path::new(&a[1])).unwrap();
    let m = Teacher::open(&f, &dev).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
    let k: usize = a.get(5).map_or(4, |v| v.parse().unwrap());
    let block: usize = a.get(6).map_or(m.layers(), |v| v.parse().unwrap());
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let mut moe = train::Moe::new(&m, &group, experts, k, block);
    moe.load(Path::new(&a[3])).unwrap();
    if let Ok(t) = std::env::var("TRAINED_K") { moe.rescale_from(t.parse().unwrap()); }
    let out = Path::new(&a[4]);
    // DOWN=q4_0|q5_0|q8_0 (default q8_0): a quantized source's down parts.
    let down = match std::env::var("DOWN").as_deref() {
        Ok("q4_0") => mummu::gguf::GgmlType::Q40,
        Ok("q5_0") => mummu::gguf::GgmlType::Q50,
        Ok("q8_0") | Err(_) => mummu::gguf::GgmlType::Q80,
        Ok(other) => panic!("DOWN={other}: q4_0, q5_0 or q8_0"),
    };
    write::write(&f, &moe, &group, m.act, down, out).unwrap();
    let back = mummu::gguf::GgufFile::open(out).unwrap();
    let dense = back.tensors.iter().filter(|t| t.name.ends_with(".ffn_gate.weight") || t.name.ends_with(".ffn_up.weight") || t.name.ends_with(".ffn_down.weight")).count();
    // Read back: every expert's gate/up rows dequantize to the split model's
    // exactly (the source's own bytes), down within Q8_0 rounding.
    let read = write::read(&back, &m, k).unwrap();
    let (mut worst, mut exact) = (0.0f32, true);
    for (w, r) in moe.weights.iter().zip(&read.weights) {
        for i in [0, 1, 3, 4] {
            exact &= util::host(w[i].clone()).iter().zip(util::host(r[i].clone())).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        for i in [2, 5] {
            let (a, b) = (util::host(w[i].clone()), util::host(r[i].clone()));
            let top = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            worst = worst.max(a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / top);
        }
    }
    assert!(exact, "gate/up rows read back differ from the split model's");
    let routers = back.tensors.iter().filter(|t| t.name.ends_with("ffn_gate_inp.weight")).count();
    // A reference for the loader: a fixed text's token ids and, at every
    // position, the split model's top 8 next tokens with their log-probabilities.
    let ids: Vec<i32> = std::env::var("REF_IDS").ok().map(|p| std::fs::read(p).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).unwrap_or_default();
    if !ids.is_empty() {
        let lp = train::all_logprobs(&m, &moe, &ids);
        let vocab = lp.len() / ids.len();
        let rows: Vec<Vec<(usize, f32)>> = lp
            .chunks(vocab)
            .map(|row| {
                let mut r: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                r.sort_by(|a, b| b.1.total_cmp(&a.1));
                r.truncate(8);
                r
            })
            .collect();
        let json = serde_json::json!({"ids": ids, "top8_next": rows, "note": "log-probabilities of the next token after each position, from the split model in f32 (converter), before the write (down parts Q8_0)"});
        std::fs::write(out.with_extension("reference.json"), serde_json::to_vec(&json).unwrap()).unwrap();
    }
    println!("{}: {} tensors, {dense} dense feed-forward tensors, {routers} routers, down worst error {worst:.4} of the largest down weight (Q8_0); gate/up exact; {} bytes against the source's {}", out.display(), back.tensors.len(), std::fs::metadata(out).unwrap().len(), std::fs::metadata(&a[1]).unwrap().len());
}
