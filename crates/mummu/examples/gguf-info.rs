//! Dump a GGUF file's metadata and tensor inventory — the first look at any
//! candidate import: `cargo run -p mummu --example gguf-info -- <path.gguf>`.
//! `gguf-info --check <path>...` says in one line a file (or checkpoint
//! directory) whether the language-model loader takes its header, as what,
//! or what it refuses it for.

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use mummu::gguf::GgufFile;

/// The loader's verdict on a header, and what it found.
fn check(path: &str) -> String {
    use mummu::onboard::features::{Features, FeedForward, Mixer};
    let p = std::path::Path::new(path);
    let f = if p.is_dir() { mummu::onboard::hf::open(p, true).map_err(|e| e.to_string()) } else { GgufFile::open_sharded(p).map_err(|e| e.to_string()) };
    let f = match f {
        Ok(f) => f,
        Err(e) => return format!("UNREADABLE {e}"),
    };
    let head = format!("{:?} {:?}", f.architecture().unwrap_or("?"), f.get("general.name").and_then(|v| v.as_str()).unwrap_or(""));
    let x = match Features::of(&f) {
        Ok(x) => x,
        Err(e) => return format!("REFUSED {head}: {}", e.chars().take(300).collect::<String>()),
    };
    let mut kinds: Vec<(String, usize)> = Vec::new();
    for l in &x.layers {
        let mixer = match l.mixer {
            Mixer::Attention(a) => format!("attention(bias {}, qk norm {:?}, gate {}, indexer {})", a.bias, a.qk_norm, a.output_gate, a.indexer.is_some()),
            Mixer::ShortConv { .. } => "short conv".into(),
            Mixer::DeltaNet => "deltanet".into(),
        };
        let ffn = match l.ffn {
            FeedForward::Leading { .. } => "leading, no router".into(),
            FeedForward::Tower { .. } => "image tower".into(),
            FeedForward::Routed { experts, top_k, shared, .. } => format!("top {top_k} of {experts}, shared {}", shared.is_some()),
        };
        let kind = format!("{mixer} + {ffn}{}", if l.ngram.is_some() { " + ngram" } else { "" });
        match kinds.iter_mut().find(|(k, _)| *k == kind) {
            Some((_, n)) => *n += 1,
            None => kinds.push((kind, 1)),
        }
    }
    let kinds: Vec<String> = kinds.iter().map(|(k, n)| format!("{n} x {k}")).collect();
    format!("LOADS {head}: {}; {}, streams {:?}, draft {}, {:?}, folded {}", kinds.join("; "), x.positions.map_or_else(|| format!("{:?} pairs", x.rope.pairs), |p| format!("{p:?}")), x.streams, x.draft.is_some(), x.output, x.folded.is_some())
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| a == "--check") {
        for path in std::env::args().skip(2) {
            println!("{path}\n    {}", check(&path));
        }
        return;
    }
    let path = std::env::args()
        .nth(1)
        .expect("usage: gguf-info <path.gguf>");
    let f = GgufFile::open(std::path::Path::new(&path)).expect("gguf opens");
    println!("architecture: {:?}", f.architecture());

    for (k, v) in &f.metadata {
        // Token lists are megabytes of noise; show everything else.
        if k.contains("tokens") || k.contains("merges") || k.contains("scores") {
            continue;
        }
        let shown = format!("{v:?}");
        let shown = if shown.len() > 120 {
            &shown[..120]
        } else {
            &shown
        };
        println!("{k} = {shown}");
    }

    println!("tensors: {}", f.tensors.len());
    for t in f.tensors.iter().take(30) {
        println!("  {} {:?} {:?}", t.name, t.dims, t.dtype);
    }
    // The layer-count picture: show every distinct non-blk name too.
    for t in &f.tensors {
        if !t.name.starts_with("blk.") {
            println!("  top-level: {} {:?} {:?}", t.name, t.dims, t.dtype);
        }
    }
}
