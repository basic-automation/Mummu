//! Write a BERT-class encoder as a mixture of experts, every expert on:
//! `convert-encoder-write <checkpoint dir> <group.bin> <out dir>`. Then reads
//! the file back and checks that the dense model rebuilt from it equals the
//! checkpoint bit for bit, and that every expert on gives the whole model's
//! sentence vectors on a few questions.
use std::path::Path;

use mummu::convert::{encoder, rank};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = mummu::backend::cpu_device();
    let src = Path::new(&a[1]);
    let m = encoder::Encoder::open(src, &dev).unwrap();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let out = Path::new(&a[3]);
    encoder::write(src, &group, experts, out).unwrap();
    let f = mummu::onboard::hf::open(src, false).unwrap();
    let want = encoder::read_all(&f).unwrap();
    let back = mummu::gguf::GgufFile::open(&out.join("model.gguf")).unwrap();
    let got = encoder::dense_from_file(&back).unwrap();
    let mut differ = 0usize;
    for (name, (dims, v)) in &want {
        match got.get(name) {
            Some((d, g)) if d == dims && g.iter().zip(v).all(|(x, y)| x.to_bits() == y.to_bits()) => {}
            _ => {
                differ += 1;
                eprintln!("{name} differs");
            }
        }
    }
    println!("{}: {} tensors of the checkpoint, {differ} differ after rebuilding; {} in the file", out.display(), want.len(), back.tensors.len());
    let questions = std::env::var("QUESTIONS").unwrap_or_else(|_| "/home/physics515/Projects/mummu-scratch-keep/scratch/rank/questions.json".into());
    let r = rank::Ranker::open(src, &dev).unwrap();
    let items = rank::items(Path::new(&questions), 20, 11).unwrap();
    let held: Vec<rank::Item> = items.into_iter().filter(|i| i.held).take(16).collect();
    let (_, routed) = encoder::open_converted(&out.join("model.gguf"), &dev).unwrap();
    let whole = r.scores(&held, None);
    let all_on = r.scores(&held, Some(&rank::Converted::Encoder(&routed, experts)));
    let worst = whole.iter().flatten().zip(all_on.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("every expert on against whole, {} cosines: worst difference {worst:.2e}; whole {}, all on {}", whole.iter().map(Vec::len).sum::<usize>(), rank::metrics(&held, &whole), rank::metrics(&held, &all_on));
}
