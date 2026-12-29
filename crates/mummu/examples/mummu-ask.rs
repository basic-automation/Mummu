//! A converted GGUF through Mummu's own forward (the converter's judge, rebuilt here):
//!   mummu-ask <gguf> <questions.json> <sets,...> <answers-out.json> [cpu|cuda]
//! asks each multiple-choice question in the family's chat turn (as convert/judge.rs does) and
//! writes the picked letters, `{"set": [index, ...]}`. With POSITIONS=<prefix> it instead runs the
//! passages in <prefix>.ids (per passage a u32 length, then u32 ids) one token at a time and compares
//! every position's log-probabilities with <prefix>.split (f32 [positions, vocab], the converter's split).
use std::collections::BTreeMap;

use mummu::gguf::{GgufFile, GgufValue};
use mummu::models::CausalLm;

#[derive(serde::Deserialize)]
struct Question {
    q: String,
    choices: Vec<String>,
}

const LETTERS: [&str; 5] = ["A", "B", "C", "D", "E"];

fn logsoftmax(row: &[f32]) -> Vec<f32> {
    let peak = row.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = row.iter().map(|v| f64::from(v - peak).exp()).sum();
    let l = sum.ln() as f32;
    row.iter().map(|v| v - peak - l).collect()
}
fn host(t: burn::tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits")
}
fn arg(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = match a.get(5).map(String::as_str) {
        #[cfg(feature = "cuda")]
        Some("cuda") => mummu::backend::cuda_device(),
        _ => mummu::backend::cpu_device(),
    };
    let path = std::path::Path::new(&a[1]);
    let f = GgufFile::open_sharded(path).expect("header");
    let t0 = std::time::Instant::now();
    let g = mummu::onboard::onboard_gguf(path, &dev, mummu::onboard::Options::default()).expect("load").graph;
    eprintln!("loaded in {:.1}s on {dev:?}", t0.elapsed().as_secs_f64());
    eprintln!("placement after load: {:?}", mummu::onboard::place::describe_placement(&g));
    if let Ok(prefix) = std::env::var("POSITIONS") {
        let ids = std::fs::read(format!("{prefix}.ids")).unwrap();
        let split: Vec<f32> = std::fs::read(format!("{prefix}.split")).unwrap().chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let u = |i: usize| u32::from_le_bytes(ids[4 * i..4 * i + 4].try_into().unwrap());
        let (mut at, mut row, mut n, mut same, mut sum, mut worst, mut passages) = (0usize, 0usize, 0usize, 0usize, 0f64, 0f32, 0usize);
        let mut vocab = 0;
        let (mut rowmax, mut kl) = (0f32, 0f64);
        while 4 * at < ids.len() {
            let len = u(at) as usize;
            let p: Vec<u32> = (0..len).map(|i| u(at + 1 + i)).collect();
            at += 1 + len;
            passages += 1;
            let mut c = g.new_cache();
            for (pos, &id) in p.iter().enumerate() {
                let mine = logsoftmax(&host(g.forward(&[id], pos, &mut c, &dev)));
                vocab = mine.len();
                let theirs = logsoftmax(&split[row * vocab..(row + 1) * vocab]);
                row += 1;
                let w = arg(&theirs);
                same += usize::from(arg(&mine) == w);
                let gap = (mine[w] - theirs[w]).abs();
                rowmax = rowmax.max(mine.iter().zip(&theirs).filter(|(_, t)| **t > -20.0).map(|(m, t)| (m - t).abs()).fold(0.0, f32::max));
                kl += theirs.iter().zip(&mine).map(|(t, m)| f64::from(t.exp()) * f64::from(t - m)).sum::<f64>();
                sum += f64::from(gap);
                worst = worst.max(gap);
                n += 1;
            }
        }
        assert_eq!(row * vocab, split.len(), "positions in .ids and .split differ");
        eprintln!("placement after run: {:?}", mummu::onboard::place::describe_placement(&g));
        println!("mummu vs converter split: {n} positions over {passages} passages: first choice the same {same}/{n} ({:.1}%), log-prob of the split's choice off by {:.4} on average, {worst:.4} at worst; whole rows (log-prob > -20): worst gap {rowmax:.5}, mean KL {:.2e}", 100.0 * same as f64 / n as f64, sum / n as f64, kl / n as f64);
        return;
    }
    // The asker, as convert/judge.rs builds it.
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let bos = f.get("tokenizer.ggml.bos_token_id").and_then(|v| match v {
        GgufValue::U32(x) => Some(*x),
        GgufValue::I32(x) => u32::try_from(*x).ok(),
        _ => None,
    });
    let add_bos = f.get("tokenizer.ggml.add_bos_token").is_none_or(|v| matches!(v, GgufValue::Bool(true)));
    let bos = bos.filter(|_| add_bos);
    let enc = |s: &str| tok.encode(s, false).unwrap().get_ids().to_vec();
    let letters: Vec<u32> = LETTERS.iter().map(|l| {
        let v = enc(l);
        assert_eq!(v.len(), 1, "letter {l}");
        v[0]
    }).collect();
    let turn = |user: &str| match arch.as_str() {
        x if x.starts_with("gemma") => format!("<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"),
        "lfm2" => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
        "qwen35" | "qwen3" => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        _ => format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"),
    };
    let sets: BTreeMap<String, Vec<Question>> = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    let mut out: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for name in a[3].split(',') {
        let mut picks = Vec::new();
        for q in &sets[name] {
            let mut s = format!("Question: {}\n", q.q);
            for (l, c) in LETTERS.iter().zip(&q.choices) {
                s.push_str(&format!("{l}. {c}\n"));
            }
            s.push_str("Answer with the letter only.");
            let mut ids: Vec<u32> = bos.into_iter().collect();
            ids.extend(enc(&turn(&s)));
            let mut c = g.new_cache();
            let lp = host(g.forward(&ids, 0, &mut c, &dev));
            picks.push((0..q.choices.len()).max_by(|&x, &y| lp[letters[x] as usize].total_cmp(&lp[letters[y] as usize])).unwrap_or(0));
        }
        eprintln!("{name}: {} questions", picks.len());
        out.insert(name.to_string(), picks);
    }
    eprintln!("placement after run: {:?}", mummu::onboard::place::describe_placement(&g));
    std::fs::write(&a[4], serde_json::to_string(&out).unwrap()).unwrap();
    eprintln!("done in {:.1}s", t0.elapsed().as_secs_f64());
}
