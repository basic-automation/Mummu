//! P9 stage-3 gate: the `.mummu` pack round-trips a real Qwen3.5 GGUF.
//! Import once at every level, then prove (on CPU, the backend every pack
//! precision can execute on):
//!
//! - pack **F32** reproduces the GGUF f32 model's logits (a copy, not a
//!   re-derivation);
//! - pack **Q8** / **Q4** agree with the streaming re-quantizing loader on
//!   the first token (same quantizer, stored once vs. derived each load).
//!
//! Ignored by default (multi-GB weights); run with
//!
//! ```text
//! MUMMU_QWEN35_GGUF=path/to/Qwen3.5-2B-BF16.gguf \
//!   cargo test -p mummu --release --test real_qwen35_pack -- --ignored --nocapture
//! ```

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::{Path, PathBuf};

use burn::tensor::Tensor;
use mummu::disk::{self, Remote, Stored};
use mummu::models::CausalLm;
use mummu::onboard::Graph;
use mummu::pack::{Pack, Precision};
use mummu::quant::QuantPolicy;

fn gguf_path() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("MUMMU_QWEN35_GGUF")?);
    p.is_file().then_some(p)
}

fn max_abs_diff(a: &Tensor<2>, b: &Tensor<2>) -> f32 {
    a.clone().sub(b.clone()).abs().max().into_scalar()
}

fn argmax(t: &Tensor<2>) -> u32 {
    let v = t
        .clone()
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    let best = v
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |m, (i, &x)| {
            if x > m.1 { (i, x) } else { m }
        })
        .0;
    u32::try_from(best).expect("vocab index fits u32")
}

/// Import the GGUF into a pack beside it at every level, once (reused
/// across runs when already complete).
fn import_pack_once(path: &Path, trunk: usize) -> PathBuf {
    let pack_dir = path.parent().unwrap().join("pack-gate");
    if !Pack::is_pack(&pack_dir) {
        let _ = std::fs::remove_dir_all(&pack_dir);
        let t = std::time::Instant::now();
        let manifest = mummu::pack::import_gguf(
            path,
            &pack_dir,
            &Precision::ALL,
            &|info| disk::import_action(info, trunk),
            |i, n, name| {
                if i % 50 == 0 {
                    eprintln!("[pack-gate] import {i}/{n} {name}");
                }
            },
        )
        .expect("pack import");
        eprintln!(
            "[pack-gate] imported {} tensors in {:.1}s",
            manifest.tensors.len(),
            t.elapsed().as_secs_f32()
        );
    }
    pack_dir
}

/// Print every blob's size and check the manifest lists every level.
fn report_blobs(pack_dir: &Path) {
    let pack = Pack::open(pack_dir).expect("pack opens");
    let sizes: Vec<(Precision, u64)> = Precision::ALL
        .iter()
        .map(|&p| {
            (
                p,
                std::fs::metadata(pack_dir.join(p.blob_name())).map_or(0, |m| m.len()),
            )
        })
        .collect();
    eprintln!("[pack-gate] blobs: {sizes:?}");
    // Every level but Q2 is stored. Q2 is the exact ternary encoding and
    // exists only for a ternary source (`pack` never stores a lossy Q2);
    // this float checkpoint has none, so the level is absent by design.
    let want: Vec<Precision> = Precision::ALL.iter().copied().filter(|p| *p != Precision::Q2).collect();
    let got: Vec<Precision> = pack.manifest.precisions.iter().copied().filter(|p| *p != Precision::Q2).collect();
    assert_eq!(got, want, "every non-ternary level is stored");
    let q2 = sizes.iter().find(|(p, _)| *p == Precision::Q2).map_or(0, |(_, b)| *b);
    assert_eq!(pack.manifest.precisions.contains(&Precision::Q2), q2 > 0, "Q2 is listed only when its blob holds data");
}

#[test]
#[ignore = "needs multi-GB local weights (MUMMU_QWEN35_GGUF)"]
fn qwen35_pack_round_trips_every_level() {
    let Some(path) = gguf_path() else {
        panic!("set MUMMU_QWEN35_GGUF to a qwen35 GGUF file");
    };
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer from gguf");
    let trunk = mummu::onboard::features::Features::of(&f).expect("features").layers.len();
    drop(f);
    let rendered = mummu::chat::ChatMl::qwen3().render(&[mummu::chat::Turn::user(
        "What is 2+2? Answer in one short sentence.",
    )]);
    let prompt = tok
        .encode(rendered.as_str(), false)
        .expect("prompt encodes")
        .get_ids()
        .to_vec();
    let device = mummu::backend::cpu_device();

    // Import beside the fixture (reused across runs when already complete).
    let pack_dir = import_pack_once(&path, trunk);
    report_blobs(&pack_dir);

    let logits_of = |m: &Graph| {
        let mut cache = m.new_cache();
        m.forward(&prompt, 0, &mut cache, &device)
    };
    let pack_logits = |p: Precision| {
        let m = Stored::read_pack(&pack_dir, &device, &|_| p, Remote::None).expect("pack load");
        let mut cache = m.graph.new_cache();
        m.graph.forward(&prompt, 0, &mut cache, &device)
    };

    // 1. F32: the pack is a copy of the source.
    let ref_logits = {
        let m = mummu::onboard::open(&path, &device).expect("gguf f32 load");
        logits_of(&m)
    };
    let ref_top = argmax(&ref_logits);
    let f32_logits = pack_logits(Precision::F32);
    let d = max_abs_diff(&ref_logits, &f32_logits);
    eprintln!("[pack-gate] F32 pack vs GGUF f32: max |Δlogit| = {d:.3e}, top {ref_top}");
    assert!(
        d <= 1e-3,
        "pack F32 must reproduce the GGUF f32 logits (Δ={d})"
    );

    // F16: every linear stored at half precision; must still pick the same token.
    let f16_logits = pack_logits(Precision::F16);
    let d = max_abs_diff(&ref_logits, &f16_logits);
    eprintln!(
        "[pack-gate] F16 pack vs f32: max |Δlogit| = {d:.3e}, top {}",
        argmax(&f16_logits)
    );
    assert_eq!(
        argmax(&f16_logits),
        ref_top,
        "F16 pack changes the first token"
    );

    // 2. Q8 / Q4: stored quantization ≡ streaming re-quantization.
    for (precision, policy) in [
        (Precision::Q8, QuantPolicy::Q8),
        (Precision::Q4, QuantPolicy::Q4),
    ] {
        let stream = {
            let m = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options { quant: policy })
                .expect("streaming quantized load")
                .graph;
            logits_of(&m)
        };
        let packed = pack_logits(precision);
        let d = max_abs_diff(&stream, &packed);
        eprintln!(
            "[pack-gate] {precision:?}: pack vs streaming max |Δlogit| = {d:.3e}; tops {} / {} (f32 {ref_top})",
            argmax(&packed),
            argmax(&stream)
        );
        assert_eq!(
            argmax(&packed),
            argmax(&stream),
            "{precision:?} pack diverges from the streaming loader on the first token"
        );
        assert!(
            d <= 5e-2,
            "{precision:?} pack vs streaming Δ={d} — same quantizer expected"
        );
    }
}

/// What a server loads from a pack answers as the GGUF it was made from,
/// token by token, at its exact level; and at every level the placement may
/// use it still answers right.
///
/// `MUMMU_PACK_GGUF`: a GGUF with its `pack/` beside it.
#[test]
#[ignore = "needs multi-GB local weights (MUMMU_PACK_GGUF)"]
fn a_served_pack_answers_as_its_gguf() {
    use mummu::onboard::place;
    let path = PathBuf::from(std::env::var_os("MUMMU_PACK_GGUF").expect("set MUMMU_PACK_GGUF"));
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer");
    drop(f);
    let host = mummu::backend::cpu_device();
    let answers = |m: &Stored| -> Vec<Vec<u32>> {
        [
            "What is the capital of France? Answer in one short sentence.",
            "Here is a list of animals: a sparrow, a salmon, an oak, a wolf. Exactly one entry of that list is not an animal but a tree. Which one is it?",
        ]
        .into_iter()
        .map(|q| {
            let text = format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
            let ids = tok.encode(text, false).expect("encodes").get_ids().to_vec();
            let greedy = mummu::decode::SamplerOptions::greedy();
            let out = pollster::block_on(m.generate(&ids, &[], 120, &greedy, &host, None, |_| std::ops::ControlFlow::Continue(()), None)).expect("answers");
            eprintln!("  {:?}", tok.decode(&out.ids, true).expect("decodes"));
            out.ids
        })
        .collect()
    };
    let want = answers(&Stored::open_gguf(&path, &host).expect("gguf loads"));
    let mut m = Stored::open_pack(&path.with_file_name("pack"), &mummu::auto::file_id(&path), &host).expect("pack loads");
    place::set_level(&mut m.graph, 0);
    assert_eq!(answers(&m), want, "at the exact level");
    for level in [1, 2] {
        place::set_level(&mut m.graph, level);
        eprintln!("{}", place::describe_placement(&m.graph).expect("placed"));
        let got = answers(&m);
        for (ids, word) in got.iter().zip(["Paris", "oak"]) {
            let text = tok.decode(ids, true).expect("decodes").to_lowercase();
            assert!(text.contains(&word.to_lowercase()), "level {level}: {text}");
        }
    }
}
