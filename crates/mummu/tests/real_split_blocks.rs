//! A GGUF's own blocks, split between the host and the card: moving layers
//! of a resident model changes where they run and nothing else, whatever
//! the architecture (`disk::Stored::relocate`, what mummu-serve splits and
//! re-places a model with when the card is short).
//!
//! ```text
//! MUMMU_QWEN2_GGUF=.. MUMMU_LFM2_GGUF=.. \
//!   cargo test -p mummu --release --test real_split_blocks -- --ignored --nocapture # cuda
//! ```

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::path::Path;

use mummu::decode::SamplerOptions;
use mummu::disk::Stored;
use mummu::home::HOME;
use mummu::pack::Precision;
use mummu::tokenizer::tokenizer_from_gguf;

const ASK: [(&str, &str); 5] = [
    ("What is the capital of France? One sentence.", "Paris"),
    ("What color do you get when you mix blue and yellow paint?", "reen"),
    ("Name the largest planet in our solar system.", "Jupiter"),
    ("What is the capital of Japan? One sentence.", "Tokyo"),
    ("Which animal says meow? One word.", "at"),
];

#[test]
#[ignore = "needs local GGUFs (MUMMU_QWEN2_GGUF, MUMMU_LFM2_GGUF) + a CUDA card"]
fn a_split_model_answers_and_moves_back_unchanged() {
    let (host, card) = (mummu::backend::cpu_device(), mummu::backend::cuda_device());
    let keep = |_: &mummu::pack::TensorEntry| Precision::F32; // native blocks have one level
    for var in ["MUMMU_QWEN2_GGUF", "MUMMU_LFM2_GGUF"] {
        let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
        let f = mummu::gguf::GgufFile::open(Path::new(&path)).expect("gguf");
        let tok = tokenizer_from_gguf(&f).expect("tokenizer");
        let mut m = HOME.run(|| Stored::open_gguf(Path::new(&path), &host)).expect("load");
        let answers = |m: &Stored, device: &burn::tensor::Device| -> Vec<String> {
            ASK.iter()
                .map(|(q, want)| {
                    let text = format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n");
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
        let home = answers(&m, &host);
        let half = m.layers() / 2;
        for l in half..m.layers() {
            HOME.run(|| m.relocate(l, &card, &keep)).expect("to the card");
        }
        assert_eq!((m.layer_device(0), m.layer_device(half)), (Some(host.clone()), Some(card.clone())));
        eprintln!("{var}: layers {half}.. on the card");
        answers(&m, &card);
        for l in half..m.layers() {
            HOME.run(|| m.relocate(l, &host, &keep)).expect("home again");
        }
        assert_eq!(answers(&m, &host), home, "{var}: moved back");
    }
}
