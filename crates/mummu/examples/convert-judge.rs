//! Ask a model the question sets: `convert-judge <gguf> <questions.json>
//! [<group.bin> <moe dir> [k] [block]]`, on CUDA. Without a split model it asks
//! the whole one and writes its answers to `WHOLE` (default
//! `<questions>.whole.json`); with one, it compares with those answers.
//! `FILE=<gguf>` asks the split model read back from a converted file
//! (layout v3) instead. `IDS=<json>` checks the prompt tokens against another tokenizer's.
use std::path::Path;

use mummu::convert::{judge, teacher::Teacher, train};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if std::env::var("DEVICE").is_ok_and(|d| d == "cpu") { mummu::backend::cpu_device() } else { mummu::backend::cuda_device() };
    let f = mummu::gguf::GgufFile::open(Path::new(&a[1])).unwrap();
    let m = Teacher::open(&f, &dev).unwrap();
    let sets = judge::read_sets(Path::new(&a[2])).unwrap();
    let asker = judge::Asker::new(&f).unwrap();
    if let Ok(p) = std::env::var("IDS") {
        let want: std::collections::BTreeMap<String, Vec<Vec<i32>>> = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        for (name, qs) in &sets {
            let differ = qs.iter().zip(&want[name]).filter(|(q, w)| &asker.ids(q).unwrap() != *w).count();
            eprintln!("{name}: {differ} of {} prompts tokenized differently", qs.len());
        }
    }
    let whole_at = std::env::var("WHOLE").unwrap_or_else(|_| format!("{}.whole.json", a[2]));
    let t0 = std::time::Instant::now();
    if a.len() < 5 {
        let got = judge::answers(&asker, &sets, None, |ids| train::whole_logprobs(&m, ids)).unwrap();
        std::fs::write(&whole_at, serde_json::to_vec(&got).unwrap()).unwrap();
        println!("whole: {}", judge::score(&sets, &got, None));
    } else {
        let whole: Option<std::collections::BTreeMap<String, Vec<usize>>> = std::fs::read(&whole_at).ok().map(|b| serde_json::from_slice(&b).unwrap());
        let raw = std::fs::read(&a[3]).unwrap();
        let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let group: Vec<Vec<i32>> = flat.chunks(m.inter).map(<[i32]>::to_vec).collect();
        let k: usize = a.get(5).map_or(4, |v| v.parse().unwrap());
        let block: usize = a.get(6).map_or(m.layers(), |v| v.parse().unwrap());
        let experts = (*flat.iter().max().unwrap() + 1) as usize;
        // FILE=<converted.gguf> (layout v3): ask the split model as written
        // (only that copy is built: two would not fit on the card).
        let mut moe = if let Ok(p) = std::env::var("FILE") {
            let back = mummu::gguf::GgufFile::open(Path::new(&p)).unwrap();
            eprintln!("from {p}");
            mummu::convert::write::read(&back, &m, k).unwrap()
        } else {
            let mut moe = train::Moe::new(&m, &group, experts, k, block);
            if a[4] != "none" {
                moe.load(Path::new(&a[4])).unwrap();
            }
            moe
        };
        if let Ok(t) = std::env::var("TRAINED_K") { moe.rescale_from(t.parse().unwrap()); }
        let only = std::env::var("ONLY").ok();
        let got = judge::answers(&asker, &sets, only.as_deref(), |ids| train::next_logprobs(&m, &moe, ids)).unwrap();
        println!("split: {}", judge::score(&sets, &got, whole.as_ref()));
        // ANSWERS=<json>: the split model's answers, question by question.
        if let Ok(p) = std::env::var("ANSWERS") {
            std::fs::write(&p, serde_json::to_vec(&got).unwrap()).unwrap();
        }
    }
    eprintln!("{:.0}s", t0.elapsed().as_secs_f32());
}
