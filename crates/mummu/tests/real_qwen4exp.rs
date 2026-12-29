//! Parse the REAL Qwen3.8-Flash-Next header — the split-GGUF and config
//! paths against the shipped file rather than a synthetic one.
//!
//! ```text
//! MUMMU_QWEN4EXP_DIR=/mnt/deepmem/AI\ Models/qwen3.8-flash-next \
//!   cargo test -p mummu --test real_qwen4exp -- --ignored --nocapture
//! ```
//!
//! The directory must hold the four `...-0000N-of-00004.gguf` shards. Unlike
//! the older real-model gates, a missing env var here SKIPS with a message
//! instead of panicking — an absent 111 GB fixture is a "not run", not a
//! failure (ROADMAP has this as a standing complaint about the other gates).

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use mummu::gguf::GgufFile;
use mummu::nn::ple::PleHash;
use mummu::onboard::features::{Chosen, Features, FeedForward, Mixer, QkNorm, Route, SharedExpert, Streams};
use mummu::nn::Score;

/// First shard of the split set, when the fixture is present.
fn first_shard() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(std::env::var_os("MUMMU_QWEN4EXP_DIR")?);
    let p = dir.join("Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf");
    assert!(p.is_file(), "MUMMU_QWEN4EXP_DIR holds no first shard: {}", p.display());
    Some(p)
}

#[test]
#[ignore = "needs the 111 GB Flash-Next split set (MUMMU_QWEN4EXP_DIR)"]
fn the_shipped_split_set_opens_as_one_namespace() {
    let Some(first) = first_shard() else {
        eprintln!("skipped: set MUMMU_QWEN4EXP_DIR to the shard directory");
        return;
    };
    let f = GgufFile::open_sharded(&first).expect("split set opens");
    assert_eq!(f.shard_count(), 4, "four shards joined");
    assert_eq!(f.architecture(), Some("qwen4exp"));
    // The header declares 1224 tensors across the set; shard 1 holds none of
    // them, which is precisely why the merge has to exist.
    assert_eq!(f.tensors.len(), 1224, "every shard's tensors are visible");
    assert!(
        f.tensor("token_embd.weight").is_some(),
        "an embedding from a later shard resolves"
    );
}

#[test]
#[ignore = "needs the 111 GB Flash-Next split set (MUMMU_QWEN4EXP_DIR)"]
fn the_shipped_header_parses_to_the_expected_config() {
    let Some(first) = first_shard() else {
        eprintln!("skipped: set MUMMU_QWEN4EXP_DIR to the shard directory");
        return;
    };
    let f = GgufFile::open_sharded(&first).expect("split set opens");
    let x = Features::of(&f).expect("features from the header");

    // Values observed in the shipped UD-Q4_K_XL header. These are the shape
    // the rest of the port must satisfy, so drift should fail loudly here.
    assert_eq!((x.layers.len(), x.hidden, x.vocab), (48, 2560, 248_320));
    assert_eq!(x.rope.dim, 64);
    let mut attention = 0;
    for (l, layer) in x.layers.iter().enumerate() {
        match layer.mixer {
            Mixer::Attention(a) => {
                attention += 1;
                assert_eq!((l + 1) % 4, 0, "every fourth layer");
                assert_eq!((a.shape.num_heads, a.shape.num_kv_heads, a.shape.head_dim), (24, 2, 256));
                assert!(a.output_gate && a.qk_norm == Some(QkNorm::Head));
                // Block size 4, so attention is dense up to 2048 + 4 - 1 tokens.
                assert_eq!(a.indexer.map(|i| (i.ratio, i.top_k)), Some((4, 2048)));
            }
            other => assert_eq!(other, Mixer::DeltaNet, "layer {l}"),
        }
        let shared = Some(SharedExpert { width: 640, count: 1, gated: true });
        assert_eq!(layer.ffn, FeedForward::Routed { width: 640, experts: 512, top_k: 10, by: Chosen::Router(Route { score: Score::Softmax, renormalize: true, biased: false, weighted: true, scaled: false }), act: mummu::nn::Activation::Silu, shared, ungated: None, beside: None }, "layer {l}");
        assert_eq!(layer.ngram.is_some(), l == 1);
    }
    assert_eq!(attention, 12, "12 attention, 36 DeltaNet");
    let d = x.delta.expect("DeltaNet layers");
    assert_eq!((d.conv_kernel, d.d_state, d.n_k_heads, d.d_inner), (4, 128, 16, 6144));
    assert_eq!(x.streams, Some(Streams { count: 4, rank: 320 }));
    // The tokenizer's end and the n-gram window's own reset token, which is
    // not it: hashing with the first would select wrong rows after every
    // document boundary.
    assert_eq!(x.eos, [248_046, 248_044]);

    let h = PleHash::from_gguf(&f).expect("the n-gram hash");
    assert_eq!((h.ngram_size, h.heads_per_ngram, h.multipliers.len(), h.eos), (3, 8, 3, 248_044));
    // SIXTEEN head vocabularies, not eight: `heads_per_ngram` is 8 but the
    // table carries 16 slices.
    assert_eq!((h.head_offsets.len(), h.head_vocab_sizes.len()), (16, 16));
    // Each head's vocabulary is a distinct prime near 20 M and the offsets are
    // a CONTIGUOUS partition of the table — the property a row lookup depends
    // on, so prove it rather than assume it.
    for i in 0..15 {
        assert_eq!(h.head_offsets[i + 1], h.head_offsets[i] + h.head_vocab_sizes[i], "head {i} does not abut the next");
    }
    assert_eq!(h.total_rows(), 320_001_446, "summed head vocabularies");
    // The table is stored padded: a lookup must bound on the SUMMED vocab,
    // not the tensor's dim.
    let ple = f.tensor("per_layer_token_embd.weight").expect("PLE table present");
    println!("PLE tensor dims {:?} dtype {:?}; header rows {}", ple.dims, ple.dtype, h.total_rows());
    assert_eq!(ple.dims[0], 160, "row width");
    assert!(ple.dims[1] >= h.total_rows(), "tensor must hold at least every head's vocabulary");
}
