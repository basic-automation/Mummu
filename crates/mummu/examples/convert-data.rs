//! The text a conversion learns from, in a model's own tokens:
//! `convert-data <gguf> <text.txt> <turns.json> <out dir>` writes `text.npy`
//! (the text) and `qa.npy` (each `[user, answer]` pair as a chat turn of the
//! model's family, its start token first when it has one).
use std::path::Path;

use mummu::convert::{judge::Asker, util::write_npy_i32};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = mummu::gguf::GgufFile::open(Path::new(&a[1])).unwrap();
    let asker = Asker::new(&f).unwrap();
    let out = Path::new(&a[4]);
    std::fs::create_dir_all(out).unwrap();
    let text = std::fs::read_to_string(&a[2]).unwrap();
    // A paragraph at a time: the tokenizer is slow on one long string.
    let ids: Vec<i32> = text.split_inclusive("\n\n").flat_map(|p| asker.encode(p).unwrap()).map(|i| i as i32).collect();
    write_npy_i32(&out.join("text.npy"), &ids).unwrap();
    let turns: Vec<(String, String)> = serde_json::from_slice(&std::fs::read(&a[3]).unwrap()).unwrap();
    let mut qa: Vec<i32> = Vec::new();
    for (user, answer) in &turns {
        qa.extend(asker.bos().map(|b| b as i32));
        qa.extend(asker.encode(&format!("{}{answer}{}", asker.turn(user), asker.end())).unwrap().into_iter().map(|i| i as i32));
    }
    write_npy_i32(&out.join("qa.npy"), &qa).unwrap();
    println!("{}: text {} tokens, qa {} turns {} tokens", out.display(), ids.len(), turns.len(), qa.len());
}
