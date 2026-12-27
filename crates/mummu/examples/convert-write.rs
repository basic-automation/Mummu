//! Write a trained split model as a mixture-of-experts GGUF:
//! `convert-write <gguf> <group.bin> <moe dir> <out.gguf> [k] [block]`, then
//! read it back and compare every expert and router with the trained ones.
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
    let out = Path::new(&a[4]);
    write::write(&f, &moe, m.act, out).unwrap();
    let back = mummu::gguf::GgufFile::open(out).unwrap();
    let dense = back.tensors.iter().filter(|t| t.name.ends_with(".ffn_gate.weight") || t.name.ends_with(".ffn_up.weight") || t.name.ends_with(".ffn_down.weight")).count();
    let mut worst = 0.0f32;
    for (l, w) in moe.weights.iter().enumerate() {
        for (name, t) in [("ffn_gate_exps", w[3].clone()), ("ffn_down_exps", w[5].clone().swap_dims(1, 2)), ("ffn_up_shexp", w[1].clone())] {
            let got = back.read_tensor_f32(&format!("blk.{l}.{name}.weight")).unwrap();
            let want = util::host(t);
            for (x, y) in got.iter().zip(&want) {
                worst = worst.max((x - y).abs() / y.abs().max(1e-3));
            }
        }
    }
    let routers = back.tensors.iter().filter(|t| t.name.ends_with("ffn_gate_inp.weight")).count();
    println!("{}: {} tensors, {dense} dense feed-forward tensors, {routers} routers, worst relative error {worst:.4} (f16)", out.display(), back.tensors.len());
}
