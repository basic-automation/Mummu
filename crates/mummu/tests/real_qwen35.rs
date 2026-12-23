//! Real-model smoke for the qwen35 hybrid: load an actual Qwen3.5 GGUF and
//! greedy-decode on the machine's default device. Ignored by default
//! (multi-GB weights); run with
//!
//! ```text
//! MUMMU_QWEN35_GGUF=path/to/Qwen3.5-2B-BF16.gguf \
//!   cargo test -p mummu --release --test real_qwen35 -- --ignored --nocapture
//! ```

#![warn(clippy::pedantic, clippy::nursery, clippy::all)]

use std::path::PathBuf;

use mummu::backend::use_gpu;
use mummu::models::CausalLm;

fn gguf_path() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("MUMMU_QWEN35_GGUF")?);
    p.is_file().then_some(p)
}

/// P9 quality gate: the keep-quantized (Q8, block-32) model must agree with
/// the f32 model on the first token's argmax and still answer correctly
/// under greedy decoding. Runs on CPU — the backend where the quantized
/// path's dequantize fallback executes — so this also proves the fallback.
#[tokio::test]
#[ignore = "needs multi-GB local weights (MUMMU_QWEN35_GGUF)"]
async fn qwen35_q8_agrees_with_f32_and_stays_correct() {
    let Some(path) = gguf_path() else {
        panic!("set MUMMU_QWEN35_GGUF to a qwen35 GGUF file");
    };
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer from gguf");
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

    let f32_top = {
        let loaded = mummu::onboard::open(&path, &device).expect("f32 load");
        loaded
            .first_token(&prompt, 1, &device)
            .await
            .expect("probe")[0]
    };

    let q8 = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options { quant: mummu::quant::QuantPolicy::Q8 })
        .expect("q8 load")
        .graph;
    let q8_top = q8.first_token(&prompt, 1, &device).await.expect("probe")[0];
    assert_eq!(q8_top, f32_top, "Q8's first-token argmax diverges from f32");

    // Q8's slightly shifted logits legitimately pick a longer think stream
    // than f32's before answering — give the answer room to land.
    let ids = q8
        .generate(
            &prompt,
            192,
            &mummu::decode::SamplerOptions::greedy(),
            &device,
            |_| std::ops::ControlFlow::Continue(()),
        )
        .await
        .expect("q8 decode");
    let text = tok.decode(&ids, true).expect("ids decode");
    eprintln!("[real_qwen35/q8] {} tokens: {text:?}", ids.len());
    assert!(
        text.contains('4'),
        "expected the Q8 answer to mention 4, got: {text:?}"
    );
}

/// A prompt on the CPU through the fused host delta-net and through the
/// tensor form it replaced there: the same next-token distribution, then a
/// few decode steps from each state, on real weights. Prints both times.
#[test]
#[ignore = "needs multi-GB local weights (MUMMU_QWEN35_GGUF)"]
fn a_host_prompt_agrees_with_the_tensor_delta_net() {
    let path = gguf_path().expect("set MUMMU_QWEN35_GGUF to a qwen35 GGUF file");
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer from gguf");
    drop(f);
    let text = mummu::auto::LM_SAMPLE_TEXT.repeat(4);
    let ids = tok.encode(text.as_str(), false).expect("encodes").get_ids().to_vec();
    let ids = &ids[..ids.len().min(515)];
    let (prompt, next) = ids.split_at(ids.len() - 3);
    let device = mummu::backend::cpu_device();
    let quant = mummu::quant::QuantPolicy::Q8;
    let m = mummu::onboard::onboard_gguf(&path, &device, mummu::onboard::Options { quant }).expect("load").graph;
    // Log-probabilities after the prompt and after each token of `next`.
    let run = |tensor: bool| {
        mummu::flex::gdn::force_disable(tensor);
        let mut cache = m.new_cache();
        let mut at = 0;
        let rows: Vec<Vec<f64>> = std::iter::once(prompt)
            .chain(next.chunks(1))
            .map(|ids| {
                let start = std::time::Instant::now();
                let row = m.forward(ids, at, &mut cache, &device).into_data().try_to_vec::<f32>().expect("f32 logits");
                eprintln!("[real_qwen35/host] tensor {tensor}: {} tokens in {:.0} ms", ids.len(), start.elapsed().as_secs_f64() * 1e3);
                at += ids.len();
                let peak = row.iter().copied().fold(f32::MIN, f32::max);
                let sum = row.iter().map(|v| f64::from(v - peak).exp()).sum::<f64>().ln();
                row.iter().map(|v| f64::from(v - peak) - sum).collect()
            })
            .collect();
        mummu::flex::gdn::force_disable(false);
        rows
    };
    run(false); // warm
    let (fused, tensor) = (run(false), run(true));
    for (i, (a, b)) in fused.iter().zip(&tensor).enumerate() {
        let kl: f64 = b.iter().zip(a).map(|(b, a)| b.exp() * (b - a)).sum();
        eprintln!("[real_qwen35/host] row {i}: KL {kl:.2e}");
        assert!(kl.abs() < 1e-3, "row {i}: the host paths disagree, KL {kl}");
    }
}

#[tokio::test]
#[ignore = "needs multi-GB local weights (MUMMU_QWEN35_GGUF)"]
async fn qwen35_greedy_decodes_coherent_text_on_default_device() {
    let Some(path) = gguf_path() else {
        panic!("set MUMMU_QWEN35_GGUF to a qwen35 GGUF file");
    };
    let f = mummu::gguf::GgufFile::open(&path).expect("gguf opens");
    let tok = mummu::tokenizer::tokenizer_from_gguf(&f).expect("tokenizer from gguf");
    drop(f);
    let rendered = mummu::chat::ChatMl::qwen3().render(&[mummu::chat::Turn::user(
        "What is 2+2? Answer in one short sentence.",
    )]);
    let prompt = tok
        .encode(rendered.as_str(), false)
        .expect("prompt encodes")
        .get_ids()
        .to_vec();

    let (ids, label) = if use_gpu() {
        let device = mummu::backend::gpu_device();
        let loaded = mummu::onboard::open(&path, &device).expect("weights load checked");
        (
            loaded
                .generate(
                    &prompt,
                    96,
                    &mummu::decode::SamplerOptions::greedy(),
                    &device,
                    |_| std::ops::ControlFlow::Continue(()),
                )
                .await
                .expect("decode"),
            "GPU",
        )
    } else {
        let device = mummu::backend::cpu_device();
        let loaded = mummu::onboard::open(&path, &device).expect("weights load checked");
        (
            loaded
                .generate(
                    &prompt,
                    96,
                    &mummu::decode::SamplerOptions::greedy(),
                    &device,
                    |_| std::ops::ControlFlow::Continue(()),
                )
                .await
                .expect("decode"),
            "CPU",
        )
    };

    assert!(
        !ids.is_empty(),
        "greedy decode produced no tokens before EOS"
    );
    let text = tok.decode(&ids, true).expect("ids decode");
    eprintln!("[real_qwen35/{label}] {} tokens: {text:?}", ids.len());
    // The family thinks by default; the `4` must appear in the think stream
    // or the answer either way under greedy decoding.
    assert!(
        text.contains('4'),
        "expected the answer to mention 4, got: {text:?}"
    );
}
