//! Plain English -> Kokoro phoneme ids with Tang's front end (lexicon + g2p).
//! `kokoro-g2p <voice dir> <out.tsv> <librispeech transcripts.json> <questions.json> [per-set]`
//! Writes `text\tids` lines (ids without the two pad tokens).
use tang_feed::{g2p::G2p, speak::clean, voice::{Lexicon, Vocab}};

fn sentence_case(s: &str) -> String {
    let low = s.to_lowercase();
    let mut c = low.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str() + ".", None => String::new() }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let per: usize = a.get(5).map_or(90, |v| v.parse().unwrap());
    let lex = Lexicon::from_tsv(&std::fs::read_to_string(dir.join("lexicon.tsv")).unwrap())
        .with_g2p(G2p::from_bytes(&std::fs::read(dir.join("g2p.bin")).unwrap()).unwrap());
    let vocab = Vocab::from_tsv(&std::fs::read_to_string(dir.join("tokens.tsv")).unwrap());
    let mut texts: Vec<String> = vec![];
    let ls: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[3]).unwrap()).unwrap();
    for e in ls.as_array().unwrap() {
        let t = sentence_case(e["text"].as_str().unwrap());
        if !texts.contains(&t) { texts.push(t) }
    }
    let nls = texts.len();
    let q: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[4]).unwrap()).unwrap();
    let mut sets: Vec<_> = q.as_object().unwrap().iter().collect();
    sets.sort_by(|x, y| x.0.cmp(y.0));
    for (_, v) in sets {
        let mut n = 0;
        for e in v.as_array().unwrap() {
            let t = e["q"].as_str().unwrap().split_whitespace().collect::<Vec<_>>().join(" ");
            // Speakable stems: no blanks to fill, not too long.
            if t.contains("__") || t.len() < 30 || t.len() > 260 || texts.contains(&t) { continue }
            texts.push(t);
            n += 1;
            if n == per { break }
        }
    }
    let mut out = String::new();
    let mut kept = 0;
    for t in &texts {
        let ids = vocab.tokens(&lex.phrase(&clean(t)));
        if ids.is_empty() || ids.len() > 500 { continue }
        out += &format!("{t}\t{}\n", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        kept += 1;
    }
    std::fs::write(&a[2], out).unwrap();
    eprintln!("{kept} sentences ({nls} LibriSpeech, {} question stems)", texts.len() - nls);
}
