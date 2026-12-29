//! `convert-gap <gguf> <group.bin> [moe dir|none] [k]`: per layer, the split
//! feed-forward part against the whole one on the whole model's states.
use std::path::Path;

use mummu::convert::{teacher::Teacher, train};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cuda_device();
    let f = mummu::gguf::GgufFile::open(Path::new(&a[1])).unwrap();
    let m = Teacher::open(&f, &dev).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let k: usize = a.get(4).map_or(experts, |v| v.parse().unwrap());
    let mut moe = train::Moe::new(&m, &group, experts, k, m.layers());
    if let Some(d) = a.get(3).filter(|d| *d != "none") {
        moe.load(Path::new(d)).unwrap();
    }
    let ids: Vec<i32> = std::iter::once(m.bos.unwrap_or(1)).chain((0..63).map(|i| 1000 + i * 37)).collect();
    for (l, g) in train::ffn_gap(&m, &moe, &ids).iter().enumerate() {
        println!("layer {l}: {:.2e}", g);
    }
}
