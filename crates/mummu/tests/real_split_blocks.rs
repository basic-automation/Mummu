//! A model split between the host and the card answers as it does whole, and
//! one that came home answers as it did before, whatever the architecture and
//! whatever its file is: a GGUF's own blocks or a pack
//! (`mummu::onboard::place`, what mummu-serve loads and moves every model
//! with).
//!
//! ```text
//! MUMMU_OLMOE_GGUF=.. \
//!   cargo test -p mummu --release --test real_split_blocks -- --ignored --nocapture # cuda
//! ```

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::path::Path;

use mummu::decode::SamplerOptions;
use mummu::disk::Stored;
use mummu::home::HOME;
use mummu::models::CausalLm;
use mummu::onboard::place;
use mummu::tokenizer::tokenizer_from_gguf;

const ASK: [(&str, &str); 5] = [
    ("What is the capital of France? One sentence.", "Paris"),
    ("What color do you get when you mix blue and yellow paint?", "reen"),
    ("Name the largest planet in our solar system.", "Jupiter"),
    ("What is the capital of Japan? One sentence.", "Tokyo"),
    ("Which animal says meow? One word.", "at"),
];

/// The greedy tokens after `ids` on the host and the bits of the logits each
/// was picked from, a token at a time. Not [`Stored::generate`]: it checks
/// several drafted tokens in one pass, how many follows the clock, and a pass
/// of several rows rounds otherwise than one of a single row on the host
/// (`Site::forward`), so two of its answers may part where two tokens nearly
/// tie, on a model that never moved too.
fn numbers(m: &Stored, ids: &[u32], host: &burn::tensor::Device) -> Vec<(u32, Vec<u32>)> {
    HOME.run(|| {
        let mut cache = m.graph.new_cache();
        let (mut next, mut past, mut out) = (ids.to_vec(), 0, Vec::new());
        for _ in 0..24 {
            let row = m.graph.forward(&next, past, &mut cache, host).into_data().convert::<f32>().try_into_vec::<f32>().expect("logits");
            past += next.len();
            let best = (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).and_then(|i| u32::try_from(i).ok()).expect("a token");
            out.push((best, row.into_iter().map(f32::to_bits).collect()));
            next = vec![best];
        }
        out
    })
}

#[test]
#[ignore = "needs a local GGUF (MUMMU_OLMOE_GGUF) + a CUDA card"]
fn a_split_model_answers_and_moves_back_unchanged() {
    let (host, card) = (mummu::backend::cpu_device(), mummu::backend::cuda_device());
    let mut skipped = Vec::new();
    for var in ["MUMMU_OLMOE_GGUF"] {
        let Ok(path) = std::env::var(var) else {
            skipped.push(var);
            continue;
        };
        let path = Path::new(&path);
        let f = mummu::gguf::GgufFile::open(path).expect("gguf");
        let tok = tokenizer_from_gguf(&f).expect("tokenizer");
        let open = |on: &burn::tensor::Device| {
            HOME.run(|| Stored::open_gguf(path, on)).expect("load")
        };
        let prompt = |q: &str| tok.encode(format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"), true).expect("encodes").get_ids().to_vec();
        let answers = |m: &Stored, device: &burn::tensor::Device| {
            for (q, want) in ASK {
                let greedy = SamplerOptions::greedy();
                let out = pollster::block_on(m.generate(&prompt(q), &[], 24, &greedy, device, None, |_| ControlFlow::Continue(()), None)).expect("answers");
                let text = tok.decode(&out.ids, true).expect("decodes");
                eprintln!("{var}: {q} -> {text:?}");
                assert!(text.contains(want), "{var}: {q} -> {text:?}");
            }
        };
        let exact = |m: &Stored| ASK.map(|(q, _)| numbers(m, &prompt(q), &host));
        let home = {
            let m = open(&host);
            answers(&m, &host);
            exact(&m)
        };
        let mut m = open(&card);
        let whole = place::held(&m.graph).expect("placed");
        assert!(whole > 0, "{var}: on the card");
        answers(&m, &card);
        HOME.run(|| {
            place::limit(&mut m.graph, whole / 2);
            place::idle(&mut m.graph);
        });
        let half = place::held(&m.graph).expect("placed");
        assert!(half > 0 && half <= whole / 2, "{var}: {half} of {whole} bytes");
        eprintln!("{var}: {}", place::describe_placement(&m.graph).expect("placed"));
        answers(&m, &card);
        HOME.run(|| {
            place::limit(&mut m.graph, 0);
            place::idle(&mut m.graph);
        });
        assert_eq!(place::held(&m.graph), Some(0), "{var}: the card given away");
        answers(&m, &host);
        for ((q, _), (now, was)) in ASK.iter().zip(exact(&m).iter().zip(&home)) {
            let apart = now.iter().zip(was).position(|(now, was)| now != was);
            assert_eq!(apart, None, "{var}: {q}: home again, the first token whose logits are not what they were");
        }
        HOME.run(|| {
            place::limit(&mut m.graph, u64::MAX);
            place::idle(&mut m.graph);
        });
        eprintln!("{var}: {}", place::describe_placement(&m.graph).expect("placed"));
        assert!(place::held(&m.graph) > Some(whole / 2), "{var}: and taken back");
        answers(&m, &card);
    }
    if !skipped.is_empty() {
        eprintln!("{} leg(s) skipped for missing fixtures: {}", skipped.len(), skipped.join(", "));
    }
}

/// A chat's next question starts from what its last one computed, on a model
/// in two places too, whether its state rewinds (a KV cache) or not (a
/// recurrent one), and its answers stay right.
#[test]
#[ignore = "needs a local GGUF (MUMMU_OLMOE_GGUF) + a CUDA card"]
fn a_follow_up_on_a_split_model_resumes_the_chat() {
    let card = mummu::backend::cuda_device();
    let mut skipped = Vec::new();
    for var in ["MUMMU_OLMOE_GGUF"] {
        let Ok(path) = std::env::var(var) else {
            skipped.push(var);
            continue;
        };
        let path = Path::new(&path);
        let f = mummu::gguf::GgufFile::open(path).expect("gguf");
        let tok = tokenizer_from_gguf(&f).expect("tokenizer");
        let mut m = HOME.run(|| Stored::open_gguf(path, &card)).expect("load");
        let whole = place::held(&m.graph).expect("placed");
        HOME.run(|| {
            place::limit(&mut m.graph, whole / 2);
            place::idle(&mut m.graph);
        });
        let notes = "The workshop opens at nine, closes at six and sells maps, globes and old atlases. ".repeat(60);
        let mut chat = format!("<|im_start|>system\nAnswer briefly.\n{notes}<|im_end|>\n");
        let store = mummu::reuse::Store::new(&card);
        let mut before = 0;
        for (turn, (q, want)) in ASK.iter().enumerate() {
            chat.push_str(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"));
            let ids = tok.encode(chat.clone(), true).expect("encodes").get_ids().to_vec();
            let at = store.peek::<<mummu::onboard::Graph as mummu::models::CausalLm>::Cache>(&ids).map_or(0, |r| r.at);
            // The first follow-up teaches a recurrent state where to stop.
            if turn > 1 {
                assert!(at >= before / 2 && at > 0, "{var} turn {turn}: resumes at {at}, the last prompt had {before}");
            }
            before = ids.len();
            let out = HOME.run(|| pollster::block_on(m.generate(&ids, &[], 24, &SamplerOptions::greedy(), &card, Some(&store), |_| ControlFlow::Continue(()), None))).expect("answers");
            let text = tok.decode(&out.ids, true).expect("decodes");
            eprintln!("{var} turn {turn}: {} tokens, resumed at {at}: {text:?}", ids.len());
            assert!(text.contains(want), "{var}: {q} -> {text:?}");
            chat.push_str(&format!("{}<|im_end|>\n", text.trim()));
        }
        assert_ne!(store.verdict(), mummu::reuse::Verdict::Rejected, "{var}");
    }
    if !skipped.is_empty() {
        eprintln!("{} leg(s) skipped for missing fixtures: {}", skipped.len(), skipped.join(", "));
    }
}
