//! Incremental detokenizer for streaming.
//!
//! The old `emit_delta` re-decoded every generated id on every token —
//! O(n) per token, O(n²) per answer. This decodes a sliding window instead:
//! `ids[prefix..read]` is text already streamed, `ids[prefix..]` is that plus
//! the new tokens; the delta is the difference. The window restarts at the
//! last point where the text was complete (no trailing U+FFFD), so a
//! multi-byte character split across byte-fallback tokens is held until it
//! completes, exactly like the full decode would show it.
//!
//! Byte-exact with a full decode of `ids` (the `streaming_parity_*` tests
//! check every prefix on byte-fallback / multi-byte text). The one place a
//! window decode can differ from a full decode is a decoder that strips the
//! window's *first* token (SentencePiece `Metaspace` prepend, `Strip`): if
//! the already-streamed part of the window decodes to nothing, the strip
//! could eat a character that belongs to the delta. That case falls back to
//! the full decode for the step.

use tokenizers::Tokenizer;

/// Per-answer streaming state.
#[derive(Debug, Default)]
pub struct Detok {
    /// Start of the decode window (ids before it are streamed and settled).
    prefix: usize,
    /// End of what has been streamed.
    read: usize,
    /// Full text streamed so far — only kept for the fallback step.
    emitted_len: usize,
}

impl Detok {
    /// The text `ids` adds beyond what was streamed, or `None` when there is
    /// nothing complete to emit yet. `decode` must be the same function a
    /// full decode would use (special-token filtering is per token, so it
    /// commutes with windowing).
    pub fn step(
        &mut self,
        ids: &[u32],
        decode: impl Fn(&[u32]) -> Option<String>,
    ) -> Option<String> {
        // Window-start strip hazard: walk the head back until the settled
        // part of the window decodes to something, so a first-token strip
        // only ever eats text both decodes share.
        let prefix_text = loop {
            let t = decode(&ids[self.prefix..self.read])?;
            if t.is_empty() && self.prefix > 0 {
                self.prefix -= 1;
                continue;
            }
            break t;
        };
        let new_text = decode(&ids[self.prefix..])?;
        if new_text.ends_with('\u{FFFD}') || new_text.len() <= prefix_text.len() {
            return None;
        }
        // Both decodes share the window head, so the streamed part is a
        // prefix of the new text; a decoder that rewrote it (cleanup rules
        // across the boundary) is caught here and settled by a full decode.
        let Some(delta) = new_text
            .strip_prefix(prefix_text.as_str())
            .map(str::to_string)
        else {
            let full = decode(ids)?;
            let delta = full.get(self.emitted_len..)?.to_string();
            self.emitted_len = full.len();
            // Re-anchor at the settled end so later steps go back to a
            // short window instead of full decodes for the rest of the
            // answer; the head walk-back covers the strip hazard there.
            self.prefix = ids.len();
            self.read = ids.len();
            return (!delta.is_empty()).then_some(delta);
        };
        self.emitted_len += delta.len();
        self.prefix = self.read;
        self.read = ids.len();
        Some(delta)
    }
}

/// Decode closure over a tokenizer with the serve path's rules.
pub fn decoder<'a>(
    tok: &'a Tokenizer,
    keep: &'a [u32],
) -> impl Fn(&[u32]) -> Option<String> + 'a {
    move |ids| crate::engine::decode_answer(tok, ids, keep).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stream `ids` one token at a time and check the concatenated deltas
    /// equal the old algorithm's output at every step (full re-decode, held
    /// on a trailing U+FFFD) and the final full decode.
    fn check(tok: &Tokenizer, ids: &[u32]) {
        let dec = decoder(tok, &[]);
        let mut d = Detok::default();
        let mut streamed = String::new();
        let mut old = String::new();
        for n in 1..=ids.len() {
            if let Some(delta) = d.step(&ids[..n], &dec) {
                streamed.push_str(&delta);
            }
            let full = dec(&ids[..n]).unwrap();
            if !full.ends_with('\u{FFFD}') && full.len() > old.len() {
                old = full;
            }
            assert_eq!(streamed, old, "diverged at token {n}");
        }
        let full = dec(ids).unwrap();
        assert!(full.starts_with(&streamed));
        if !full.ends_with('\u{FFFD}') {
            assert_eq!(streamed, full);
        }
    }

    const TEXTS: &[&str] = &[
        "Hello, world! How are you today?",
        "日本語のテキスト、絵文字 🎉👨‍👩‍👧‍👦 and mixed ASCII. Ελληνικά, русский, العربية",
        "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝕞𝕒𝕥𝕙 ∑∫∂ — ‽ 🜁🜂 \u{1F9EC}\u{200D}\u{1F52C} ﷽",
        "  leading spaces\n\n\ttabs\r\nand  double  spaces   ",
        "<think>x</think> code: fn main() { println!(\"{}\", 1 + 2); }",
    ];

    fn gguf_tokenizer(rel: &str) -> Option<Tokenizer> {
        let home = std::env::var("HOME").ok()?;
        let p = std::path::Path::new(&home).join(".cache/mummu/models").join(rel);
        let Ok(f) = mummu::gguf::GgufFile::open(&p) else {
            eprintln!("SKIP: fixture missing: {}", p.display());
            return None;
        };
        mummu::tokenizer::tokenizer_from_gguf(&f).ok()
    }

    /// Old vs new per-answer detok cost (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn detok_bench() {
        for rel in [
            "qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "lfm2.5-1.2b-q4km/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
        ] {
            let tok = gguf_tokenizer(rel).expect("fixture");
            let text = TEXTS.concat().repeat(40);
            let ids = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
            for n in [256usize, 1024, 4096] {
                let ids = &ids[..n.min(ids.len())];
                let dec = decoder(&tok, &[]);
                let mut best_old = f64::MAX;
                let mut best_new = f64::MAX;
                for _ in 0..3 {
                    let t = std::time::Instant::now();
                    for k in 1..=ids.len() {
                        std::hint::black_box(dec(&ids[..k]));
                    }
                    best_old = best_old.min(t.elapsed().as_secs_f64());
                    let t = std::time::Instant::now();
                    let mut d = Detok::default();
                    for k in 1..=ids.len() {
                        std::hint::black_box(d.step(&ids[..k], &dec));
                    }
                    best_new = best_new.min(t.elapsed().as_secs_f64());
                }
                eprintln!(
                    "{rel} n={}: old {:.2} us/tok, new {:.2} us/tok",
                    ids.len(),
                    best_old * 1e6 / ids.len() as f64,
                    best_new * 1e6 / ids.len() as f64
                );
            }
        }
    }

    fn run(tok: &Tokenizer) {
        for t in TEXTS {
            let ids = tok.encode(*t, false).unwrap().get_ids().to_vec();
            check(tok, &ids);
        }
        // Raw byte-level ids in a hostile order: every vocab byte token
        // that decodes to a lone continuation / lead byte, interleaved.
        let bytes: Vec<u32> = (0u32..tok.get_vocab_size(false) as u32)
            .filter(|&i| {
                tok.decode(&[i], false)
                    .is_ok_and(|s| s.contains('\u{FFFD}'))
            })
            .take(300)
            .collect();
        check(tok, &bytes);
    }

    #[test]
    fn streaming_parity_qwen25() {
        if let Some(tok) =
            gguf_tokenizer("qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf")
        {
            run(&tok);
        }
    }

    #[test]
    fn streaming_parity_lfm2() {
        if let Some(tok) = gguf_tokenizer("lfm2.5-1.2b-q4km/LFM2.5-1.2B-Instruct-Q4_K_M.gguf") {
            run(&tok);
        }
    }

    #[test]
    fn streaming_parity_olmoe_json() {
        let Ok(home) = std::env::var("HOME") else { return };
        let p = std::path::Path::new(&home)
            .join(".cache/mummu/models/olmoe-1b-7b-0125-instruct/tokenizer.json");
        match Tokenizer::from_file(&p) {
            Ok(tok) => run(&tok),
            Err(_) => eprintln!("SKIP: fixture missing: {}", p.display()),
        }
    }

    /// A Metaspace (SentencePiece-style) decoder strips the first token's
    /// leading space — the window-start hazard. Built in-test so it runs
    /// without model files.
    #[test]
    fn streaming_parity_metaspace_strip() {
        use tokenizers::models::wordlevel::WordLevel;
        let words = ["▁", "a", "▁b", "c", "▁", "▁d", "e", "▁"];
        let vocab = words
            .iter()
            .enumerate()
            .map(|(i, w)| ((*w).to_string(), i as u32))
            .collect::<std::collections::HashMap<_, _>>();
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("a".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_decoder(Some(tokenizers::decoders::metaspace::Metaspace::new(
            '▁',
            tokenizers::pre_tokenizers::metaspace::PrependScheme::Always,
            true,
        )));
        let ids: Vec<u32> = vec![1, 0, 1, 2, 4, 4, 3, 0, 0, 5, 6, 7, 1, 0, 0, 1];
        check(&tok, &ids);
    }
}
