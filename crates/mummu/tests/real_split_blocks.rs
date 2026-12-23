//! A model split between the host and the card answers as it does whole, and
//! one that came home answers as it did before, whatever the architecture and
//! whatever its file is: a GGUF's own blocks or a pack
//! (`mummu::onboard::place`, what mummu-serve loads and moves every model
//! with).
//!
//! ```text
//! MUMMU_QWEN2_GGUF=.. MUMMU_LFM2_GGUF=.. MUMMU_PACK_GGUF=<beside its pack/> \
//!   cargo test -p mummu --release --test real_split_blocks -- --ignored --nocapture # cuda
//! ```

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::path::Path;

use mummu::decode::SamplerOptions;
use mummu::disk::Stored;
use mummu::home::HOME;
use mummu::onboard::place;
use mummu::tokenizer::tokenizer_from_gguf;

const ASK: [(&str, &str); 5] = [
    ("What is the capital of France? One sentence.", "Paris"),
    ("What color do you get when you mix blue and yellow paint?", "reen"),
    ("Name the largest planet in our solar system.", "Jupiter"),
    ("What is the capital of Japan? One sentence.", "Tokyo"),
    ("Which animal says meow? One word.", "at"),
];

#[test]
#[ignore = "needs local GGUFs (MUMMU_QWEN2_GGUF, MUMMU_LFM2_GGUF, MUMMU_PACK_GGUF) + a CUDA card"]
fn a_split_model_answers_and_moves_back_unchanged() {
    let (host, card) = (mummu::backend::cpu_device(), mummu::backend::cuda_device());
    for var in ["MUMMU_QWEN2_GGUF", "MUMMU_LFM2_GGUF", "MUMMU_PACK_GGUF"] {
        let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
        let path = Path::new(&path);
        let f = mummu::gguf::GgufFile::open(path).expect("gguf");
        let tok = tokenizer_from_gguf(&f).expect("tokenizer");
        let id = mummu::auto::file_id(path);
        let open = |on: &burn::tensor::Device| {
            HOME.run(|| if mummu::disk::wants_pack(&f) { Stored::open_pack(&path.with_file_name("pack"), &id, on) } else { Stored::open_gguf(path, on) }).expect("load")
        };
        let answers = |m: &Stored, device: &burn::tensor::Device| -> Vec<String> {
            ASK.iter()
                .map(|(q, want)| {
                    // Without the thinking a model that thinks would open with.
                    let think = if var == "MUMMU_PACK_GGUF" { "<think>\n\n</think>\n\n" } else { "" };
                    let text = format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{think}");
                    let ids = tok.encode(text, true).expect("encodes").get_ids().to_vec();
                    let greedy = SamplerOptions::greedy();
                    let out = pollster::block_on(m.generate(&ids, &[], 24, &greedy, device, None, |_| ControlFlow::Continue(()), None)).expect("answers");
                    let text = tok.decode(&out.ids, true).expect("decodes");
                    eprintln!("{var}: {q} -> {text:?}");
                    assert!(text.contains(want), "{var}: {q} -> {text:?}");
                    text
                })
                .collect()
        };
        let home = {
            let m = open(&host);
            answers(&m, &host)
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
        assert_eq!(answers(&m, &host), home, "{var}: home again");
        HOME.run(|| {
            place::limit(&mut m.graph, u64::MAX);
            place::idle(&mut m.graph);
        });
        eprintln!("{var}: {}", place::describe_placement(&m.graph).expect("placed"));
        assert!(place::held(&m.graph) > Some(whole / 2), "{var}: and taken back");
        answers(&m, &card);
    }
}
