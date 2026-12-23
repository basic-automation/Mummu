//! Graph-runner parity with the hand-written forwards, state rollback, and
//! the dense→MoE split's exactness.

use burn::tensor::Tensor;

use super::ir::{Block, Graph, Origin, StateKind};
use crate::models::CausalLm;

fn host(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na: f64 = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Prefill, then three decode steps, through both models: per-step logits
/// cosine >= 0.999 (and close in absolute terms), then 24 greedy tokens equal.
fn parity<A: CausalLm, B: CausalLm>(old: &A, new: &B) {
    let device = crate::backend::cpu_device();
    let prompt = [3u32, 14, 15, 9, 26, 5];
    let (mut ca, mut cb) = (old.new_cache(), new.new_cache());
    let mut steps = vec![(prompt.to_vec(), 0usize)];
    steps.extend([(vec![42], 6), (vec![7], 7), (vec![1], 8)]);
    for (ids, past) in steps {
        let a = host(old.forward(&ids, past, &mut ca, &device));
        let b = host(new.forward(&ids, past, &mut cb, &device));
        let c = cosine(&a, &b);
        let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(c >= 0.999, "logit cosine {c} at past {past}");
        assert!(max < 1e-4, "max |Δlogit| {max} at past {past}");
    }
    let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
    // The driver both use, at exact acceptance: a lossy pick some tune cached
    // for a toy of this shape keeps near-tie drafts on one side only.
    let greedy = crate::decode::SamplerOptions::greedy();
    let go = |_| std::ops::ControlFlow::Continue(());
    let auto = crate::spec::Mode::Auto;
    let ga = rt.block_on(crate::decode::speculative_loop_with(old, &prompt, 24, &greedy, &device, go, auto, Some(0))).unwrap().ids;
    let gb = rt.block_on(crate::decode::speculative_loop_with(new, &prompt, 24, &greedy, &device, go, auto, Some(0))).unwrap().ids;
    assert_eq!(ga, gb, "greedy sequences differ");
}

/// The deleted hand-written qwen2/qwen3 forward, kept as the parity
/// reference: embed, N x {norm, attn, +, norm, `SwiGLU`, +}, norm, head.
///
/// It checks the graph's wiring, not the kernels: attention goes through
/// `forward_causal`, so on the host both sides run the kernel auto's race
/// picked (bit-equality needs the same one). The tiled kernel itself is
/// checked against an f64 reference in `nn/attn_host.rs`.
struct Reference<'a> {
    embed: &'a burn::nn::Embedding,
    layers: Vec<(&'a burn::nn::RmsNorm, &'a crate::nn::GqaAttention, &'a burn::nn::RmsNorm, &'a crate::nn::SwiGluMlp)>,
    norm: &'a burn::nn::RmsNorm,
    head: Option<&'a burn::nn::Linear>,
    shape: crate::nn::HeadShape,
    theta: f32,
    hidden: usize,
}

macro_rules! reference {
    ($m:expr) => {{
        let m = $m;
        Reference {
            embed: &m.model.embed_tokens,
            layers: m
                .model
                .layers
                .iter()
                .map(|l| (&l.input_layernorm, &l.self_attn, &l.post_attention_layernorm, &l.mlp))
                .collect(),
            norm: &m.model.norm,
            head: m.model.lm_head.as_ref(),
            shape: crate::nn::HeadShape {
                num_heads: m.config.num_attention_heads,
                num_kv_heads: m.config.num_key_value_heads,
                head_dim: m.config.head_dim,
            },
            theta: m.config.rope_theta,
            hidden: m.config.hidden_size,
        }
    }};
}

impl CausalLm for Reference<'_> {
    type Cache = Vec<crate::nn::LayerKv>;
    fn new_cache(&self) -> Self::Cache {
        vec![None; self.layers.len()]
    }
    fn is_eos(&self, _id: u32) -> bool {
        false
    }
    fn forward(&self, ids: &[u32], past: usize, cache: &mut Self::Cache, device: &burn::tensor::Device) -> Tensor<2> {
        use burn::tensor::{Int, TensorData};
        let t = ids.len();
        let ids32: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).unwrap()).collect();
        let input = Tensor::<1, Int>::from_data(TensorData::new(ids32, [t]), (device, crate::backend::int_dtype(device)))
            .reshape([1, t]);
        let mut x = crate::nn::kquant::embed(&self.embed, input);
        let (cos, sin) = crate::nn::rope_tables(t, past, self.shape.head_dim, self.theta, device);
        let mask = (t > 1).then(|| crate::nn::causal_mask(t, past, device));
        for ((n1, attn, n2, mlp), kv) in self.layers.iter().zip(cache.iter_mut()) {
            let h = attn.forward_causal(n1.forward(x.clone()), self.shape, &cos, &sin, mask.as_ref(), kv);
            x = x.add(h);
            let h2 = n2.forward(x.clone());
            x = x.add(mlp.forward(h2));
        }
        let last = crate::models::logit_rows(self.norm.forward(x), self.hidden);
        match self.head {
            Some(h) => crate::nn::linear2(h, last),
            None => last.matmul(crate::nn::kquant::embed_table(&self.embed.weight).swap_dims(0, 1)),
        }
    }
}

#[test]
fn qwen2_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(32, &device);
    let g = super::ingest::qwen2(&m);
    assert_eq!(g.state, vec![StateKind::Kv; 2]);
    parity(&reference!(&m), &g);
    // The migrated model runs the same graph.
    parity(&reference!(&m), &m);
}

#[test]
fn qwen3_graph_matches_the_hand_written_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen3::toy_for_tests(&device);
    let g = super::ingest::qwen3(&m);
    parity(&reference!(&m), &g);
    parity(&reference!(&m), &m);
}

#[test]
fn graph_speculative_decode_rolls_back_exactly() {
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    crate::decode::spec_check::rollback_exact(&g);
    let (drafted, _) = crate::decode::spec_check::greedy_identical(&g, 40);
    assert!(drafted > 0, "prompt lookup must have drafted");
}

/// A tuned host graph runs its forward on a pool worker: `forward_rows`
/// must still give every row there (the judge's batched rows and host
/// speculation read them), on the decode pool and the prefill pool.
#[test]
fn a_pooled_graph_still_gives_every_row() {
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    let n = crate::spec::MAX_WINDOW + 4;
    let ids: Vec<u32> = (0..n as u32).map(|i| 1 + i % 20).collect();
    let pool = || rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    // As many threads as the graph's pools will have: auto races the host
    // attention kernels per thread count, and equal bits need the same one.
    let plain = pool().install(|| host(g.forward_rows(&ids, 0, &mut g.new_cache(), &device)));
    g.set_pool(&g.pool, pool());
    g.set_pool(&g.prefill_pool, pool());
    for w in [3, n] {
        let rows = g.forward_rows(&ids[..w], 0, &mut g.new_cache(), &device);
        assert_eq!(rows.dims()[0], w);
    }
    assert_eq!(host(g.forward_rows(&ids, 0, &mut g.new_cache(), &device)), plain);
    assert_eq!(g.forward(&ids, 0, &mut g.new_cache(), &device).dims()[0], 1);
    crate::decode::spec_check::rollback_exact(&g);
    let (drafted, _) = crate::decode::spec_check::greedy_identical(&g, 40);
    assert!(drafted > 0, "prompt lookup must have drafted");
}

#[test]
fn finalize_moves_last_reads_and_clones_the_rest() {
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    // Node 1 is the first norm: it reads the residual, which the Add reads
    // again, so it must clone; node 2 (attention) reads its own branch last.
    assert!(matches!(g.nodes[1].block, Block::RmsNorm(_)));
    assert_eq!(g.nodes[1].take, vec![false]);
    assert_eq!(g.nodes[2].take, vec![true]);
    assert_eq!(g.nodes[3].take, vec![true, true]);
}

#[test]
fn finalize_rejects_a_read_before_write() {
    let mut g = Graph::new(super::Modality::CausalLm, 4, 4, Vec::new());
    g.push(Block::Add, &[0, 1], 0, Origin::Exact);
    assert!(g.finalize().unwrap_err().contains("before any write"));
}

/// Keep-all through the expert pool is BIT-exact with the dense FFN (the
/// whole layer runs fused): logits identical to the hand-written forward,
/// before and after clustering into views.
#[test]
fn keep_all_is_bit_exact_with_the_dense_ffn() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(128, &device);
    let mut g = super::ingest::qwen2(&m);
    let r = reference!(&m);
    let prompt = [3u32, 14, 15, 9, 26];
    let exact = |g: &Graph| {
        let (mut ca, mut cb) = (r.new_cache(), g.new_cache());
        let a = host(r.forward(&prompt, 0, &mut ca, &device));
        let b = host(g.forward(&prompt, 0, &mut cb, &device));
        assert_eq!(a, b, "prefill logits differ");
        let a = host(r.forward(&[42], 5, &mut ca, &device));
        let b = host(g.forward(&[42], 5, &mut cb, &device));
        assert_eq!(a, b, "decode logits differ");
    };
    exact(&g);
    super::moe::partition(&mut g, "", 2);
    let pool = super::moe::pool(&g).unwrap();
    assert_eq!(pool.experts_per_layer(), 2);
    exact(&g);
}

/// A lossy keep-fraction routes over the cluster views and still runs.
#[test]
fn lossy_keep_routes_over_views() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(128, &device);
    let mut g = super::ingest::qwen2(&m);
    super::moe::partition(&mut g, "", 4);
    let pool = super::moe::pool(&g).unwrap();
    // Every view at keep 1.0 without the fused path = the dense sum
    // (numerically, not bitwise).
    pool.set_keep_fraction(0.7);
    let mut c = g.new_cache();
    let v = host(g.forward(&[3, 4, 5], 0, &mut c, &device));
    assert!(v.iter().all(|x| x.is_finite()));
    let (computed, offered) = pool.take_dense_rows();
    assert!(computed <= offered && offered > 0, "the router saw rows ({computed}/{offered})");
}

fn embedding_distance(a: &[f32], b: &[f32]) -> f64 {
    let o = |r: &[f32]| crate::auto::Output::Embeddings { rows: r.to_vec(), dim: r.len() };
    o(a).distance(&o(b))
}

/// `MiniLM` through the graph + shared pooling equals its own mean-pool
/// forward (cosine ≥ 0.99 is auto's Embeddings bar; distance ≤ 1).
#[test]
fn minilm_graph_embedding_matches_the_model_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::minilm::toy_for_tests(&device);
    let g = super::ingest::minilm(&m);
    let ids = [3u32, 7, 12, 4, 9];
    let old = m.embed_ids(&ids, &[1.0; 5], &device).unwrap();
    let new = host(super::pool::embed(&g, &ids, crate::embed::Pooling::Mean, true, &device));
    let d = embedding_distance(&new, &old);
    assert!(d <= 1.0, "distance {d}");
    assert!(cosine(&new, &old) > 0.9999, "cosine {}", cosine(&new, &old));
}

/// A Qwen3 encoder graph pools what the hand-written trunk (the reference
/// loop without its head) gives, for every pooling mode.
#[test]
fn qwen3_graph_embedding_matches_the_reference_trunk() {
    use crate::embed::Pooling;
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen3::toy_for_tests(&device);
    let g = super::ingest::qwen3_stack(&m.model, &m.config, false);
    let r = reference!(&m);
    let ids = [3u32, 14, 15, 9, 26, 5, 1];
    // The reference's final normed hidden states, via its logit rows with
    // the head swapped for identity: rebuild from the loop.
    let hidden = {
        use burn::tensor::{Int, TensorData};
        let t = ids.len();
        let ids32: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).unwrap()).collect();
        let input = Tensor::<1, Int>::from_data(TensorData::new(ids32, [t]), (&device, crate::backend::int_dtype(&device)))
            .reshape([1, t]);
        let mut x = crate::nn::kquant::embed(&r.embed, input);
        let (cos, sin) = crate::nn::rope_tables(t, 0, r.shape.head_dim, r.theta, &device);
        let mask = crate::nn::causal_mask(t, 0, &device);
        for (n1, attn, n2, mlp) in &r.layers {
            let mut kv = None;
            let h = attn.forward(n1.forward(x.clone()), r.shape, &cos, &sin, Some(&mask), &mut kv);
            x = x.add(h);
            let h2 = n2.forward(x.clone());
            x = x.add(mlp.forward(h2));
        }
        r.norm.forward(x)
    };
    let h = r.hidden;
    let t = ids.len();
    for (pooling, want) in [
        (Pooling::LastToken, hidden.clone().narrow(1, t - 1, 1).reshape([1, h])),
        (Pooling::Cls, hidden.clone().narrow(1, 0, 1).reshape([1, h])),
        (Pooling::Mean, hidden.clone().sum_dim(1).reshape([1, h]).div_scalar(7.0)),
    ] {
        let got = host(super::pool::embed(&g, &ids, pooling, true, &device));
        let want = host(super::pool::l2_normalize(want));
        assert!(embedding_distance(&got, &want) <= 1.0, "{pooling:?}");
        assert!(cosine(&got, &want) > 0.9999, "{pooling:?}: cosine {}", cosine(&got, &want));
    }
}

/// Static-vs-dynamic parity for any graph: prefill `prompt` into `cache`
/// (already holding whatever the graph needs, e.g. a cross-attention
/// memory), seed slot 0 of a 2-slot static state (slot 1 too, stepping both
/// with the same tokens), then step `steps` both ways. Asserts identical
/// argmax per step and every slot; returns the worst |Δlogit|.
pub(crate) fn static_parity(g: &super::Graph, mut cache: super::GraphCache, prompt: &[u32], steps: &[u32]) -> f32 {
    use burn::tensor::{Int, TensorData};
    use crate::models::CausalLm as _;
    let device = crate::backend::cpu_device();
    assert!(g.static_form_ok(&device), "the graph has a static form");
    let _ = g.forward(prompt, 0, &mut cache, &device);
    let mut st = g.new_static(2, 64, &device);
    g.seed_static_states(&mut st, 0, &cache.states);
    g.seed_static_states(&mut st, 1, &cache.states);
    let mut worst = 0f32;
    let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::MIN), |b, (i, x)| if *x > b.1 { (i, *x) } else { b }).0;
    for (i, &tok) in steps.iter().enumerate() {
        let pos = prompt.len() + i;
        let want = host(g.forward(&[tok], pos, &mut cache, &device));
        let int = |v: Vec<i32>, n: usize| Tensor::<1, Int>::from_data(TensorData::new(v, [n]), (&device, crate::backend::int_dtype(&device)));
        let t = i32::try_from(tok).unwrap();
        let p = i32::try_from(pos).unwrap();
        let tokens = int(vec![t, t], 2).reshape([2, 1]);
        let positions = int(vec![p, p], 2);
        let len = st.kv_bucket(pos + 1);
        let got = host(g.step_static(&tokens, &positions, &mut st, len));
        let v = want.len();
        for slot in 0..2 {
            let row = &got[slot * v..(slot + 1) * v];
            let max = want.iter().zip(row).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            worst = worst.max(max);
            assert_eq!(am(&want), am(row), "step {i} slot {slot}: argmax differs");
        }
    }
    worst
}

/// The static step's logits equal the dynamic forward's: prefill, seed,
/// then several steps both ways.
#[test]
fn static_step_logits_equal_the_dynamic_forward() {
    let device = crate::backend::cpu_device();
    let m = crate::models::qwen2::toy_for_tests(32, &device);
    let g = super::ingest::qwen2(&m);
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(g.static_ok(&device));
    assert!(g.static_capturable(&device), "plain attention + FFN capture");
    let worst = static_parity(&g, g.fresh_cache(), &[3, 14, 15, 9, 26], &[42, 7, 1, 33]);
    eprintln!("static vs dynamic: worst |Δlogit| {worst:e}");
    assert!(worst < 1e-4, "static logits drift {worst}");
}

/// Real-weight parity: `old` and `new` are forwards `(ids, past) -> logits`
/// over their own caches. Prefill `prompt`, then `steps` greedy decode steps
/// fed from `old`'s argmax. Asserts cosine ≥ 0.999 per step and identical
/// greedy tokens; prints max |Δ| and whether every step was bit-identical.
pub(crate) fn real_parity(
    name: &str,
    prompt: &[u32],
    steps: usize,
    mut old: impl FnMut(&[u32], usize) -> Tensor<2>,
    mut new: impl FnMut(&[u32], usize) -> Tensor<2>,
) {
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    let (mut ids, mut past) = (prompt.to_vec(), 0usize);
    let (mut worst_cos, mut worst_abs, mut exact) = (1.0f64, 0.0f32, true);
    let mut toks = (Vec::new(), Vec::new());
    for step in 0..=steps {
        let t = std::time::Instant::now();
        let a = host(old(&ids, past));
        let ta = t.elapsed();
        let t = std::time::Instant::now();
        let b = host(new(&ids, past));
        let tb = t.elapsed();
        let c = cosine(&a, &b);
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        exact &= a == b;
        worst_cos = worst_cos.min(c);
        worst_abs = worst_abs.max(d);
        let (ga, gb) = (argmax(&a), argmax(&b));
        toks.0.push(ga);
        toks.1.push(gb);
        eprintln!("{name} step {step}: cos {c:.7} max|Δ| {d:.2e} old {ta:.2?} new {tb:.2?} tok {ga}/{gb}");
        past += ids.len();
        ids = vec![ga];
    }
    eprintln!("{name}: worst cos {worst_cos:.7}, max|Δ| {worst_abs:.2e}, bit-identical {exact}, greedy {:?}", toks.0);
    assert!(worst_cos >= 0.999, "{name}: cosine {worst_cos}");
    assert_eq!(toks.0, toks.1, "{name}: greedy differs");
}

/// qwen2.5 Q4 (`MUMMU_GGUF_PATH`): the hand-written forward vs the graph.
#[test]
#[ignore = "needs MUMMU_GGUF_PATH (qwen2 GGUF)"]
fn real_qwen2_graph_parity() {
    let path = std::path::PathBuf::from(std::env::var_os("MUMMU_GGUF_PATH").expect("MUMMU_GGUF_PATH"));
    let device = crate::backend::cpu_device();
    let mut m = crate::models::qwen2::load_from_gguf(&path, &device).unwrap();
    m.quantize_linears(crate::quant::QuantPolicy::Q4);
    let r = reference!(&m);
    let (mut ca, mut cb) = (r.new_cache(), m.new_cache());
    let prompt: Vec<u32> = vec![151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198];
    real_parity("qwen2.5-1.5b q4", &prompt, 8, |i, p| r.forward(i, p, &mut ca, &device), |i, p| m.forward(i, p, &mut cb, &device));
}

/// The expand node repeats rows by the counts read from its second input.
#[test]
fn expand_node_repeats_rows_by_counts() {
    use super::ir::Modality;
    use burn::tensor::TensorData;
    let dev = crate::backend::cpu_device();
    let mut g = Graph::new(Modality::FeatureEncoder, 2, 0, Vec::new());
    g.push(Block::Features, &[], 0, Origin::Exact);
    g.push(Block::Narrow { start: 0, len: 2 }, &[0], 1, Origin::Exact);
    g.push(Block::Narrow { start: 2, len: 1 }, &[0], 2, Origin::Exact);
    g.push(Block::Expand { min: 1 }, &[1, 2], 0, Origin::Exact);
    g.finalize().expect("well-formed");
    let x = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, 2.0, 2.4, 3.0, 4.0, 0.0, 5.0, 6.0, 1.5], [1, 3, 3]), &dev);
    let y = g.encode(x, &dev);
    assert_eq!(y.dims(), [1, 5, 2]);
    let v: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(v, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0]);
}

/// The captured-step race of a served model: it holds nothing back (the
/// ordinary step serves until it has decided), gives way when asked, keeps
/// what it had timed, and its verdict is there for the next load.
#[test]
fn the_static_race_runs_in_pieces_and_gives_way() {
    use super::static_step::{Tuning, forget};
    use std::cell::Cell;
    use std::sync::atomic::Ordering::Relaxed;
    let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = crate::backend::cpu_device();
    let g = super::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &device));
    let id = format!("race-in-pieces-{}", std::process::id());
    forget(&id);
    let prompt: Vec<u32> = (1..13).collect();
    let mut race = Tuning::start(&g, &id, &prompt, 4, &device).expect_err("no verdict yet");
    assert!(!g.static_on.load(Relaxed), "the ordinary step serves meanwhile");
    // Somebody wants the model a few tokens into every other piece.
    let (mut pieces, mut gave_way) = (0, 0);
    let verdict = loop {
        pieces += 1;
        assert!(pieces < 400, "it ends");
        let left = Cell::new(if pieces % 2 == 1 { 3 } else { usize::MAX });
        let stop = || {
            left.set(left.get().saturating_sub(1));
            left.get() == 0
        };
        match race.advance(&g, &stop).expect("advance") {
            Some(v) => break v,
            None => assert!(!g.static_on.load(Relaxed), "ordinary between pieces"),
        }
        gave_way += usize::from(left.get() == 0);
    };
    assert!(gave_way >= 1, "a request interrupted it");
    assert_eq!(g.static_on.load(Relaxed), verdict.on);
    if verdict.tok_s.is_some() {
        let again = Tuning::start(&g, &id, &prompt, 4, &device).expect("cached");
        assert!(again.cached && again.on == verdict.on);
    }
    forget(&id);
}
