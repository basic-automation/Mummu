//! Write a search model as a mixture of experts, every expert on:
//! `convert-search-write <checkpoint dir> <group.bin> <out dir>` (a BERT-class
//! encoder in the Whisper style, a Qwen3 embedder or reranker with gated
//! experts in banks; [`mummu::convert::rank::kind`] says which). Then reads
//! the file back and checks: the dense model rebuilt from it equals the
//! checkpoint bit for bit (layout v3, every tensor in its own type); its own tokenizer cuts texts as the checkpoint's
//! does; every expert on ranks held-out questions as the whole model does.
//! Env: `QUESTIONS`, `LIMIT` (held-out queries compared, default 16),
//! `DEVICE=cuda` for the model runs.
use std::path::Path;

use mummu::convert::{encoder, rank, train};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dev = if std::env::var("DEVICE").is_ok_and(|d| d == "cuda") { mummu::backend::cuda_device() } else { mummu::backend::cpu_device() };
    let (src, out) = (Path::new(&a[1]), Path::new(&a[3]));
    let kind = rank::kind(src).unwrap();
    let mut r = rank::Ranker::open(src, &dev).unwrap();
    let inter = r.inter();
    let raw = std::fs::read(&a[2]).unwrap();
    let flat: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let group: Vec<Vec<i32>> = flat.chunks(inter).map(<[i32]>::to_vec).collect();
    let experts = (*flat.iter().max().unwrap() + 1) as usize;
    let t0 = std::time::Instant::now();
    match kind {
        rank::Kind::Encoder => encoder::write(src, &group, experts, out).unwrap(),
        _ => rank::write::write(src, &group, experts, out).unwrap(),
    }
    let file = out.join("model.gguf");
    let back = mummu::gguf::GgufFile::open(&file).unwrap();
    eprintln!("wrote {} ({} tensors) in {:.0}s", file.display(), back.tensors.len(), t0.elapsed().as_secs_f32());
    // Bit for bit: every tensor of the checkpoint, rebuilt from the file.
    let f = mummu::onboard::hf::open_dense_source(src).unwrap();
    let (rebuilt, groups) = match kind {
        rank::Kind::Encoder => (encoder::dense_from_file(&back).unwrap(), Vec::new()),
        _ => rank::write::dense_from_file(&back).unwrap(),
    };
    let (mut differ, mut checked) = (0usize, 0usize);
    for t in &f.tensors {
        let want = f.read_tensor_f32(&t.name).unwrap();
        let got = rebuilt.get(&t.name).map(|(_, v)| v.clone()).or_else(|| back.tensor(&t.name).map(|_| back.read_tensor_f32(&t.name).unwrap()));
        checked += 1;
        if !got.is_some_and(|g| g.len() == want.len() && g.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits())) {
            differ += 1;
            eprintln!("{} differs", t.name);
        }
    }
    println!("rebuilt from the file: {checked} checkpoint tensors, {differ} differ");
    if !groups.is_empty() {
        assert_eq!(groups, group, "the file's grouping is the one written");
    }
    // The file's own tokenizer against the checkpoint's.
    // As the runtime uses it: no padding (MiniLM's file pads to 128), no cut for these short texts.
    let mut theirs = tokenizers::Tokenizer::from_file(src.join("tokenizer.json")).unwrap();
    theirs.with_padding(None);
    theirs.with_truncation(None).unwrap();
    let ours = mummu::tokenizer::tokenizer_from_gguf(&back).unwrap();
    let questions = std::env::var("QUESTIONS").unwrap_or_else(|_| "/home/physics515/Projects/mummu-scratch-keep/scratch/rank/questions.json".into());
    let items = rank::items(Path::new(&questions), 20, 11).unwrap();
    let special = kind != rank::Kind::Reranker;
    let mut cut = 0;
    let mut texts: Vec<String> = items.iter().take(200).flat_map(|i| std::iter::once(i.query.clone()).chain(i.docs.iter().take(i.own).cloned())).collect();
    texts.push("Grüße, 東京! It's 3.14 — ok?\n\tTabs  and   spaces".into());
    for t in &texts {
        let ids = |k: &tokenizers::Tokenizer| k.encode(t.as_str(), special).unwrap().get_ids().to_vec();
        if ids(&ours) != ids(&theirs) {
            cut += 1;
            if cut <= 3 {
                eprintln!("cut differently: {t:?}");
            }
        }
    }
    println!("tokenizer in the file: {cut} of {} texts cut differently", texts.len());
    // Every expert on against whole, on held-out questions.
    let held: Vec<rank::Item> = items.into_iter().filter(|i| i.held).take(std::env::var("LIMIT").map_or(16, |v| v.parse().unwrap())).collect();
    let whole = r.scores(&held, None);
    let all_on = match kind {
        rank::Kind::Encoder => {
            let (_, routed) = encoder::open_converted(&file, &dev).unwrap();
            r.scores(&held, Some(&rank::Converted::Encoder(&routed, experts)))
        }
        _ => {
            drop(rebuilt);
            r.decoder = None;
            let (d, g) = rank::write::dense_from_file(&back).unwrap();
            let m = mummu::convert::teacher::Teacher::open_over(&back, Some(&d), &dev).unwrap();
            drop(d);
            if std::env::var("CONVERT_WEIGHTS").is_ok_and(|v| v == "bf16") {
                eprintln!("CONVERT_WEIGHTS=bf16: every expert on, rebuilt dense from the file (banks would not fit)");
                r.decoder = Some(m);
                r.scores(&held, None)
            } else {
                let moe = train::Moe::new(&m, &g, experts, experts, 1);
                r.decoder = Some(m);
                r.scores(&held, Some(&rank::Converted::Decoder(&moe)))
            }
        }
    };
    let worst = whole.iter().flatten().zip(all_on.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("every expert on against whole, {} scores: worst difference {worst:.2e}; whole {}; all on {}", whole.iter().map(Vec::len).sum::<usize>(), rank::metrics(&held, &whole), rank::metrics(&held, &all_on));
}
