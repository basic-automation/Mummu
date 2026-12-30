//! What every graph promises, checked on small ones: the state it carries
//! between steps, the drivers over it (speculation, static and captured
//! steps, batches, parts on another device), each against the plain way of
//! doing the same.

use burn::module::Param;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::features::Output;
use super::ir::Block;
use super::toys::Toy;
use super::weights::{Made, Rows, Weights};
use super::{Graph, ir::StateKind};
use crate::models::CausalLm;
use crate::nn::{GdnGate, GdnL2};

fn vec2(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()
}

/// Hold the switch that would let two forwards take different kernels.
fn steady() -> std::sync::RwLockReadGuard<'static, ()> {
    crate::flex::gdn::TOGGLE_LOCK.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn near(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}");
    let peak = a.iter().fold(1f32, |m, v| m.max(v.abs()));
    let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst <= 1e-4 * peak, "{what}: apart by {worst} (peak {peak})");
}

const IDS: [u32; 12] = [5, 9, 1, 33, 7, 2, 19, 1, 14, 30, 8, 21];

/// Whatever the layers, single steps after a prompt give what the prompt
/// with them on its end gives, and so do pieces of it, the first ones without
/// logits.
#[test]
fn a_prompt_in_any_pieces_is_one_prompt() {
    let _path = steady();
    let d = crate::backend::cpu_device();
    for t in Toy::all() {
        let g = t.graph(&d);
        let whole = vec2(g.forward(&IDS, 0, &mut g.new_cache(), &d));
        let mut c = g.new_cache();
        let mut last = vec2(g.forward(&IDS[..3], 0, &mut c, &d));
        for (i, id) in IDS.iter().enumerate().skip(3) {
            last = vec2(g.forward(&[*id], i, &mut c, &d));
        }
        near(t.name, &whole, &last);
        for cuts in [&[2, 7][..], &[5], &[3, 6, 9]] {
            let (mut c, mut at) = (g.new_cache(), 0);
            for &end in cuts {
                g.forward_advance(&IDS[at..end], at, &mut c, &d);
                at = end;
            }
            near(&format!("{} cut at {cuts:?}", t.name), &whole, &vec2(g.forward(&IDS[at..], at, &mut c, &d)));
        }
    }
}

/// Rows nobody reads end behind the last node that keeps state: the last
/// row's logits, and what comes after, are those of a walk of every row.
#[test]
fn rows_nobody_reads_change_nothing() {
    let _path = steady();
    let d = crate::backend::cpu_device();
    for t in Toy::all() {
        let g = t.graph(&d);
        let (mut a, mut b, mut c) = (g.new_cache(), g.new_cache(), g.new_cache());
        let last = vec2(g.forward(&IDS, 0, &mut a, &d));
        let every = vec2(g.forward_rows(&IDS, 0, &mut b, &d));
        near(t.name, &every[every.len() - last.len()..], &last);
        g.forward_advance(&IDS, 0, &mut c, &d);
        let next = [&mut a, &mut b, &mut c].map(|c| vec2(g.forward(&[5], IDS.len(), c, &d)));
        near(t.name, &next[1], &next[0]);
        near(t.name, &next[1], &next[2]);
    }
    // A model whose every layer keeps something is walked as it always was.
    assert_eq!(Toy::plain().graph(&d).tail(), None);
    // Three of its six layers keep nothing.
    let g = Toy::borrowing().graph(&d);
    let from = g.tail().expect("each row on its own behind the last keys");
    assert_eq!(g.nodes[from..].iter().filter(|n| matches!(n.block, Block::Experts(_))).count(), 4);
}

/// A prompt long enough for the chunked recurrence and past every sparse
/// indexer's dense window, then single steps.
#[test]
fn state_carries_over_from_a_long_prompt() {
    let _path = steady();
    let d = crate::backend::cpu_device();
    let ids: Vec<u32> = (0..104u32).map(|i| (i * 37 + 11) % 64).collect();
    for t in Toy::all() {
        let g = t.graph(&d);
        let whole = vec2(g.forward(&ids, 0, &mut g.new_cache(), &d));
        let mut c = g.new_cache();
        let mut last = vec2(g.forward(&ids[..100], 0, &mut c, &d));
        for (i, id) in ids.iter().enumerate().skip(100) {
            last = vec2(g.forward(&[*id], i, &mut c, &d));
        }
        near(t.name, &whole, &last);
    }
}

/// The state is not inert: one token after two prompts is two answers.
#[test]
fn what_came_before_changes_the_next_token() {
    let d = crate::backend::cpu_device();
    for t in Toy::all() {
        let g = t.graph(&d);
        let after = |p: &[u32]| {
            let mut c = g.new_cache();
            let _ = g.forward(p, 0, &mut c, &d);
            vec2(g.forward(&[4], p.len(), &mut c, &d))
        };
        let (a, b) = (after(&[5, 6, 7]), after(&[9, 10, 11]));
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-4), "{}", t.name);
    }
}

/// Speculation rolls every kind of state back exactly, drafting from the
/// prompt or from a draft layer: the tokens are the plain ones, greedy and
/// sampled.
#[test]
fn speculation_answers_as_plain_decoding() {
    let _path = steady();
    let d = crate::backend::cpu_device();
    let mut drafted = 0;
    for t in Toy::all() {
        let g = t.clone().endless().graph(&d);
        assert_eq!(g.mtp.is_some(), t.x.draft.is_some(), "{}", t.name);
        if g.mtp.is_some() {
            let prompt = [3u32, 17, 42, 9];
            let mut c = g.new_cache();
            let _ = g.forward(&prompt, 0, &mut c, &d);
            let h = g.last_hidden(&c).expect("rows for the draft layer");
            assert_eq!(h.dims()[0], 4, "{}", t.name);
            let mut m = g.mtp_drafter().expect("a drafter");
            m.observe(0, h);
            assert_eq!(m.propose(&prompt, 3).len(), 3, "{}", t.name);
        }
        crate::decode::spec_check::rollback_exact(&g);
        let (n, _) = crate::decode::spec_check::greedy_identical(&g, 40);
        // A text that never repeats gives a prompt lookup nothing.
        assert!(n > 0 || g.mtp.is_none(), "{}: a draft layer drafts", t.name);
        drafted += n;
        let seeded = crate::decode::SamplerOptions { temperature: 0.8, top_p: 0.95, top_k: 20, seed: 7, ..crate::decode::SamplerOptions::default() };
        crate::decode::spec_check::identical(&g, &seeded, 24);
    }
    assert!(drafted > 0, "speculation ran");
}

/// The fixed-shape step computes the ordinary one's logits on every graph
/// that has it, sparse indexers past their dense window included.
#[test]
fn the_static_step_is_the_dynamic_one() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    let d = crate::backend::cpu_device();
    let prompt: Vec<u32> = (0..17).map(|i| (i * 7 + 2) % 40).collect();
    for t in Toy::all() {
        let g = t.graph(&d);
        let worst = super::tests::static_parity(&g, g.fresh_cache(), &prompt, &[5, 1, 33, 8, 22, 1, 39, 12]);
        assert!(worst < 1e-3, "{}: {worst}", t.name);
    }
}

/// A `past` that disagrees with the state would hash other n-grams.
#[test]
#[should_panic(expected = "but the cache holds")]
fn a_past_that_disagrees_with_the_state_is_refused() {
    let d = crate::backend::cpu_device();
    let g = Toy::streams().graph(&d);
    let mut c = g.new_cache();
    let _ = g.forward(&[3, 4], 0, &mut c, &d);
    let _ = g.forward(&[5], 3, &mut c, &d);
}

#[test]
fn every_stop_token_of_a_header_stops() {
    let g = Toy::streams().graph(&crate::backend::cpu_device());
    assert!(g.is_eos(0) && g.is_eos(1) && !g.is_eos(2), "the tokenizer's and the n-gram history's");
}

/// Two tokens' logits from a restricted head are those columns of the whole.
#[test]
fn head_rows_are_the_matching_columns_of_the_logits() {
    let d = crate::backend::cpu_device();
    for t in [Toy::plain(), Toy::tied()] {
        let g = t.graph(&d);
        let ids = [5u32, 9, 3, 33];
        let full = vec2(g.forward(&ids, 0, &mut g.new_cache(), &d));
        let hidden = super::pool::pooled(&g, &ids, crate::embed::Pooling::LastToken, &d);
        let some = vec2(g.head_rows(hidden, &[7, 2, 63], &d));
        near(t.name, &[full[7], full[2], full[63]], &some);
    }
}

/// Pooling runs a long input in pieces; the vector is the one of a single
/// run, in every mode, and a graph without a head has none to run.
#[test]
fn pooling_in_pieces_is_pooling_at_once() {
    use super::pool::pooled;
    use crate::embed::Pooling;
    let d = crate::backend::cpu_device();
    let mut t = Toy::tied();
    t.x = t.x.headless();
    let g = t.graph(&d);
    assert!(g.nodes.iter().all(|n| !matches!(n.block, Block::Head(_))));
    let ids: Vec<u32> = (0..549).map(|i| (i * 7 + 3) % 64).collect();
    g.host.set_micro_batch(128);
    let all = g.hidden(&ids, 0, &mut g.fresh_cache(), &d);
    let [_, n, h] = all.dims();
    for (pooling, want) in [
        (Pooling::LastToken, all.clone().narrow(1, n - 1, 1).reshape([1, h])),
        (Pooling::Cls, all.clone().narrow(1, 0, 1).reshape([1, h])),
        (Pooling::Mean, all.clone().sum_dim(1).reshape([1, h]).div_scalar(mummu_num::f32_from_usize(n))),
    ] {
        near(&format!("{pooling:?}"), &vec2(want), &vec2(pooled(&g, &ids, pooling, &d)));
    }
}

/// Every setting a graph is offered follows from the blocks it has.
#[test]
fn settings_are_offered_by_what_a_graph_has() {
    let cpu = crate::backend::cpu_device();
    for t in Toy::all() {
        let mut g = t.graph(&cpu);
        let kinds = g.state.clone();
        let names: Vec<String> = crate::auto::graph_knobs(&mut g, "toy-knobs", &cpu).into_iter().map(|(k, _)| k.name).collect();
        let has = |n: &str| names.iter().any(|k| k.starts_with(n));
        assert_eq!(has("host-fused-gdn"), kinds.contains(&StateKind::Delta), "{}: {names:?}", t.name);
        assert!(!has("moe-top-k"), "{}: {names:?}", t.name);
        assert!(!has("moe-device-route"), "{}: {names:?}", t.name);
        assert!(!has("ffn-"), "{}: {names:?}", t.name);
        assert!(!has("host-head-"), "{}: {names:?}", t.name);
        assert!(has("host-prefill-8bit"), "{}: {names:?}", t.name);
        assert_eq!(names.len(), names.iter().collect::<std::collections::HashSet<_>>().len(), "{}: one of each", t.name);
    }
}

/// `DeltaNet`, attention, `DeltaNet`: both kinds of state, a mixer of each
/// ahead of the other.
fn hybrid() -> Toy {
    let mut t = Toy::delta();
    t.x.output = Output::Tied;
    t.x.layers.push(t.x.layers[0]);
    t.x.max_positions = None;
    t
}

fn toy_model() -> Graph {
    hybrid().graph(&crate::backend::cpu_device())
}

/// `t` as a server decodes it, its static step kept on.
fn served(t: Toy) -> Graph {
    let g = t.graph(&crate::backend::cpu_device());
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    g
}

/// Made-up weights with every matrix worth it packed at 8 bits.
struct Packed(Made);

impl Weights for Packed {
    fn whose(&self) -> String {
        self.0.whose()
    }
    fn router(&mut self, name: &str) -> Result<Vec<f32>, String> {
        self.0.router(name)
    }
    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        use crate::quant::QuantPolicy::Q8;
        let p = self.0.matrix(name)?;
        Ok(if Q8.eligible(&p.val().dims()) { p.map(|t| crate::quant::quantize_weight(Q8, t)) } else { p })
    }
    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        self.0.table(name)
    }
    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        self.0.vector(name)
    }
    fn experts(&mut self, layers: &[usize], n: usize, act: crate::nn::Activation) -> Result<Rows, String> {
        self.0.experts(layers, n, act)
    }
    fn ngram(&mut self, width: usize) -> Result<crate::nn::ple::PleInput, String> {
        self.0.ngram(width)
    }
}

/// Four layers, two of each mixer: the table and the first two on the card,
/// the other two, the final norm and so the tied head's input on the host —
/// every crossing a split has. `None` without a GPU.
fn split_toy() -> Option<(Graph, Device)> {
    if !crate::backend::inventory().has_gpu() {
        return None;
    }
    let (host, card) = (crate::backend::cpu_device(), crate::backend::gpu_device());
    let mut t = hybrid().endless();
    t.x.layers.push(t.x.layers[1]);
    let mut g = t.graph(&host);
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    let parts = super::rehome::parts(&g);
    let mut copies = super::rehome::Copies::default();
    let ends: Vec<usize> = (0..g.nodes.len()).filter(|&i| g.nodes[i].tag.as_ref().is_some_and(|t| t.name.starts_with("l_out-"))).collect();
    for p in &parts {
        if p.nodes.end <= ends[1] + 1 {
            super::rehome::send(&mut g, p, &card, &mut copies).expect("it fits");
        } else {
            super::rehome::run_on(&mut g, p, &host);
        }
    }
    if let Block::Embed(e) = &mut g.nodes[0].block {
        *e = burn::module::Module::to_device(e.clone(), &card);
    }
    Some((g, card))
}

/// Re-enables the fused path on drop so a failing assert cannot leave the
/// process degraded for other tests.
struct RestoreFused;
impl Drop for RestoreFused {
    fn drop(&mut self) {
        crate::flex::gdn::force_disable(false);
    }
}

/// The oracle's token script: a 3-token tensor-path prefill, then four
/// single-token decode steps carrying the conv ring and the recurrent
/// state from one step to the next.
const ORACLE_PREFIX: [u32; 3] = [3, 17, 42];
const ORACLE_DECODE: [u32; 4] = [9, 60, 11, 5];

/// The fused host decode step (SPEC P3) against the tensor path it
/// replaces: same prefix, same decode tokens, logits equal to fold
/// order. This is the oracle for the whole fused middle — conv ring,
/// L2 norms, gates, two-pass recurrence, gated `RMSNorm`.
#[test]
fn fused_gdn_decode_matches_tensor_decode() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = toy_model();
    let tensor = oracle_decode_steps(&m, false);
    let fused = oracle_decode_steps(&m, true);
    assert_steps_close(&tensor, &fused);
}

/// A verify-sized forward (several rows at once) through the fused host
/// step equals that many single-token steps: every row's logits, and
/// the state the next step reads.
#[test]
fn fused_gdn_rows_equal_single_steps() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = toy_model();
    let device = crate::backend::cpu_device();
    let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    let p = ORACLE_PREFIX.len();
    let mut one = m.new_cache();
    let _ = m.forward(&ORACLE_PREFIX, 0, &mut one, &device);
    let mut singles: Vec<Vec<f32>> = ORACLE_DECODE.iter().enumerate().map(|(i, &id)| v(m.forward(&[id], p + i, &mut one, &device))).collect();
    let mut rows = m.new_cache();
    let _ = m.forward(&ORACLE_PREFIX, 0, &mut rows, &device);
    let all = v(m.forward_rows(&ORACLE_DECODE, p, &mut rows, &device));
    let vocab = all.len() / ORACLE_DECODE.len();
    let mut batched: Vec<Vec<f32>> = all.chunks(vocab).map(<[f32]>::to_vec).collect();
    let next = p + ORACLE_DECODE.len();
    singles.push(v(m.forward(&[7], next, &mut one, &device)));
    batched.push(v(m.forward(&[7], next, &mut rows, &device)));
    assert_steps_close(&singles, &batched);
}

/// Every decode step's logits for the oracle script, with the fused
/// host step on (`fused`) or forced off. Callers hold
/// `crate::flex::gdn::TOGGLE_LOCK` (write).
fn oracle_decode_steps(m: &Graph, fused: bool) -> Vec<Vec<f32>> {
    let device = crate::backend::cpu_device();
    crate::flex::gdn::force_disable(!fused);
    let _restore = RestoreFused;
    let mut cache = m.new_cache();
    let _ = m.forward(&ORACLE_PREFIX, 0, &mut cache, &device);
    ORACLE_DECODE
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            m.forward(&[id], ORACLE_PREFIX.len() + i, &mut cache, &device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        })
        .collect()
}

fn assert_steps_close(tensor: &[Vec<f32>], fused: &[Vec<f32>]) {
    assert_eq!(tensor.len(), fused.len());
    for (step, (a, b)) in tensor.iter().zip(fused).enumerate() {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() < 1e-4,
                "decode step {step} logit {i}: tensor {x} vs fused {y}"
            );
        }
    }
}

/// The same oracle under the other gate, `sigmoid(z)` in the gated
/// `RMSNorm`: the fused host step and the tensor path must agree at every
/// carried-state decode step. Agreement alone would also hold if both
/// paths ignored `gdn_gate`, so the gate must visibly reach them — the
/// sigmoid model's logits differ from the silu logits of the SAME
/// weights — and a one-shot prefill of the whole script (tensor path;
/// the chunked recurrence under the default env, t = 7 being above the
/// sequential ceiling of 4) must land on the fused path's last decode
/// step.
#[test]
fn fused_gdn_decode_matches_tensor_decode_with_sigmoid_gate() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let silu = toy_model();
    let mut toy = hybrid();
    toy.x.delta.as_mut().unwrap().gate = GdnGate::Sigmoid;
    let sigmoid = toy.graph(&crate::backend::cpu_device());

    let tensor = oracle_decode_steps(&sigmoid, false);
    let fused = oracle_decode_steps(&sigmoid, true);
    assert_steps_close(&tensor, &fused);

    let silu_tensor = oracle_decode_steps(&silu, false);
    let gate_effect = tensor
        .iter()
        .flatten()
        .zip(silu_tensor.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gate_effect > 1e-3,
        "sigmoid and silu gates gave the same logits (max diff {gate_effect}): \
         gdn_gate is not reaching the DeltaNet"
    );

    let device = crate::backend::cpu_device();
    let script: Vec<u32> = ORACLE_PREFIX
        .iter()
        .chain(&ORACLE_DECODE)
        .copied()
        .collect();
    let mut cache = sigmoid.new_cache();
    let one_shot = sigmoid
        .forward(&script, 0, &mut cache, &device)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let last = fused.last().expect("decode steps ran");
    assert_eq!(one_shot.len(), last.len());
    for (i, (x, y)) in one_shot.iter().zip(last).enumerate() {
        assert!(
            (x - y).abs() < 1e-4,
            "logit {i}: one-shot prefill {x} vs fused decode {y}"
        );
    }
}

/// The oracle under the q/k L2 form the checkpoints are trained with, `x / sqrt(‖x‖² + ε)`: the
/// fused host step and the tensor path must agree at every carried-state
/// decode step, and a one-shot prefill (chunked recurrence) must land on
/// the last fused step. The toy's ε is raised to 0.25 so the form is
/// visible at the toy's O(1) key norms — on real weights it shows at
/// ‖k‖ ≈ 1e-3 with ε = 1e-6 — and the two forms must give different
/// logits on the same weights, so a `gdn_l2` that is ignored cannot pass.
#[test]
fn fused_gdn_decode_matches_tensor_decode_with_add_eps_l2() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = crate::backend::cpu_device();
    let form = |l2| {
        let mut toy = hybrid();
        let d = toy.x.delta.as_mut().unwrap();
        (d.eps, d.gate, d.l2) = (0.25, GdnGate::Sigmoid, l2);
        toy.x.eps = 0.25;
        toy.graph(&device)
    };
    let (add, clamp) = (form(GdnL2::AddEps), form(GdnL2::ClampNorm));

    let tensor = oracle_decode_steps(&add, false);
    let fused = oracle_decode_steps(&add, true);
    assert_steps_close(&tensor, &fused);

    let clamp_tensor = oracle_decode_steps(&clamp, false);
    let form_effect = tensor
        .iter()
        .flatten()
        .zip(clamp_tensor.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        form_effect > 1e-3,
        "AddEps and ClampNorm gave the same logits (max diff {form_effect}): \
         gdn_l2 is not reaching the DeltaNet"
    );

    let script: Vec<u32> = ORACLE_PREFIX
        .iter()
        .chain(&ORACLE_DECODE)
        .copied()
        .collect();
    let mut cache = add.new_cache();
    let one_shot = add
        .forward(&script, 0, &mut cache, &device)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let last = fused.last().expect("decode steps ran");
    for (i, (x, y)) in one_shot.iter().zip(last).enumerate() {
        assert!(
            (x - y).abs() < 1e-4,
            "logit {i}: one-shot prefill {x} vs fused decode {y}"
        );
    }
}

/// The host state converts back for a tensor-path prefill (the
/// multi-turn shape: prefill, fused decode, prefill again) without
/// losing the carried recurrence.
#[test]
fn fused_decode_then_prefill_round_trips_state() {
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m = toy_model();
    let device = crate::backend::cpu_device();

    let run = |fused: bool| -> Vec<f32> {
        crate::flex::gdn::force_disable(!fused);
        let _restore = RestoreFused;
        let mut cache = m.new_cache();
        let _ = m.forward(&[1, 2, 3], 0, &mut cache, &device);
        let _ = m.forward(&[7], 3, &mut cache, &device); // decode (fused when on)
        let _ = m.forward(&[4, 9], 4, &mut cache, &device); // t = 2: tensor path
        m.forward(&[8], 6, &mut cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    };
    let tensor = run(false);
    let fused = run(true);
    for (i, (x, y)) in tensor.iter().zip(&fused).enumerate() {
        assert!(
            (x - y).abs() < 1e-4,
            "logit {i}: tensor {x} vs fused-then-tensor {y}"
        );
    }
}

/// The static step (both block kinds, several slots at once) computes
/// the dynamic decode's logits: each slot prefilled on the dynamic path
/// and seeded, then teacher-forced through the same tokens as a
/// dynamic cache per slot. The tensor `DeltaNet` path on both sides
/// (the fused host step is a different evaluation order).
#[test]
fn static_step_matches_the_dynamic_decode_per_slot() {
    use crate::capture::StaticDecode;
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let m = served(hybrid());
    let device = crate::backend::cpu_device();
    let int = crate::backend::int_dtype(&device);
    let prompts: [&[u32]; 2] = [&[3, 17, 42], &[9, 60, 11, 5, 23]];
    let forced: [[u32; 4]; 2] = [[8, 13, 2, 40], [31, 7, 7, 19]];
    assert!(m.static_supported(&device), "one device, plain forward");
    let mut state = m.static_state(2, 64, &device);
    let mut dynamic: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(slot, p)| {
            let mut cache = m.new_cache();
            let _ = m.forward(p, 0, &mut cache, &device);
            m.seed_static(&mut state, slot, &cache);
            cache
        })
        .collect();
    for step in 0..4 {
        let ids: Vec<i32> = (0..2)
            .map(|s| i32::try_from(forced[s][step]).unwrap())
            .collect();
        let pos: Vec<i32> = (0..2)
            .map(|s| i32::try_from(prompts[s].len() + step).unwrap())
            .collect();
        let max_pos = usize::try_from(*pos.iter().max().unwrap()).unwrap();
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(ids, [2, 1]), (&device, int));
        let positions = Tensor::<1, Int>::from_data(TensorData::new(pos, [2]), (&device, int));
        let len = crate::nn::static_kv::bucket(max_pos, 64);
        let host: Vec<(u32, usize)> = (0..2).map(|s| (forced[s][step], prompts[s].len() + step)).collect();
        let got = m
            .forward_static(&tokens, &positions, &host, &mut state, len)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let vocab = m.vocab;
        for (slot, cache) in dynamic.iter_mut().enumerate() {
            let want = m
                .forward(
                    &[forced[slot][step]],
                    prompts[slot].len() + step,
                    cache,
                    &device,
                )
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (i, (g, w)) in got[slot * vocab..(slot + 1) * vocab]
                .iter()
                .zip(&want)
                .enumerate()
            {
                assert!(
                    (g - w).abs() < 1e-4,
                    "step {step} slot {slot} logit {i}: static {g} vs dynamic {w}"
                );
            }
        }
    }
}

/// Through the capture driver: the dynamic, static and captured decodes
/// pick the same tokens, the captured one included — a replay that
/// re-advanced the recurrent state during capture (the warm-up runs the
/// step several times) would drift from the first token on.
#[test]
fn every_static_mode_decodes_the_same_tokens() {
    use crate::capture::{StepMode, generate_batch_greedy, greedy_decode};
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    let prompt = [3u32, 14, 15, 9, 26];
    let runs: Vec<Vec<u32>> = [StepMode::Dynamic, StepMode::Static, StepMode::Captured]
        .into_iter()
        .map(|mode| greedy_decode(&m, &prompt, 12, &device, mode))
        .collect();
    assert_eq!(runs[0].len(), 12);
    assert_eq!(runs[0], runs[1], "static step");
    assert_eq!(runs[0], runs[2], "captured step");
    let batch =
        generate_batch_greedy(&m, &[&prompt, &[7, 7, 1]], 12, &device, StepMode::Captured)
            .expect("batch");
    assert_eq!(batch[0], runs[0], "slot 0 of a batch");
    let alone = greedy_decode(&m, &[7, 7, 1], 12, &device, StepMode::Dynamic);
    assert_eq!(batch[1], alone, "slot 1 of a batch");
}

/// A generation past the static state's first size (prompt + 512, in
/// 256-key buckets) grows it — new buffers, graphs dropped and
/// recaptured — and decodes on exactly as the dynamic path does: the
/// KV rows and the `DeltaNet` state both carried across.
#[test]
fn outgrowing_the_static_state_changes_nothing() {
    use crate::capture::{StepMode, greedy_decode};
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    let prompt = [3u32, 14, 15, 9, 26];
    let dynamic = greedy_decode(&m, &prompt, 1100, &device, StepMode::Dynamic);
    assert_eq!(dynamic.len(), 1100);
    let static_step = greedy_decode(&m, &prompt, 1100, &device, StepMode::Static);
    assert_eq!(static_step, dynamic, "static");
    let captured = greedy_decode(&m, &prompt, 1100, &device, StepMode::Captured);
    assert_eq!(captured, dynamic, "captured");
}

/// Continuous batching on both block kinds: sequences admitted while
/// others decode, one cancelled and others stopping at different
/// lengths, so slots move under live sequences — their `DeltaNet` conv
/// windows and recurrent states with them. Each still decodes exactly
/// what it decodes alone.
#[test]
fn a_continuous_batch_decodes_each_sequence_as_alone() {
    use crate::batch::{Planned, run};
    use crate::capture::{StepMode, greedy_decode};
    use crate::decode::SamplerOptions;
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    let p = |at, prompt, max_tokens, cancel_at| Planned {
        at,
        prompt,
        max_tokens,
        opts: SamplerOptions::greedy(),
        cancel_at,
    };
    let plan = [
        p(0, &[3u32, 14, 15][..], 12, None),
        p(1, &[9, 26, 5, 35], 3, None),
        p(2, &[1, 2], 10, Some(5)),
        p(4, &[7, 7, 1, 30, 31], 9, None),
    ];
    for mode in [StepMode::Static, StepMode::Captured] {
        let got = run(&m, &device, 4, mode, &plan);
        for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
            let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &device, StepMode::Dynamic);
            let want = if pl.cancel_at.is_some() {
                &alone[..g.len()]
            } else {
                &alone[..]
            };
            assert_eq!(g, want, "{mode:?}: sequence {i}");
        }
        assert_eq!(
            got[2].len(),
            4,
            "admitted at step 2, cancelled before step 5"
        );
    }
}

/// The graph's parts cover every weight but the gathered table, in order,
/// once; wherever each of them runs, the logits are the host's, and
/// bringing them home gives the host's bits back.
#[test]
fn a_trunk_in_parts_computes_the_same_wherever_they_are() {
    // Equal bits at home need one host DeltaNet path throughout.
    let _path = crate::flex::gdn::TOGGLE_LOCK.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    use super::rehome;
    let host = crate::backend::cpu_device();
    // The host's packed weights too: the card packs its own.
    let packed = |t: Toy| super::build::build(&t.x, &mut Packed(t.weights(&host))).unwrap();
    let folded = super::loader_tests::folded().1;
    let folded = super::onboard_gguf(&folded, &host, super::Options::default()).unwrap().graph;
    for (name, mut g) in [("dense", toy_model()), ("routed", Toy::delta_routed_draft().graph(&host)), ("packed", packed(hybrid().wide())), ("folded", folded), ("windowed", Toy::windowed().graph(&host)), ("capped", Toy::capped().graph(&host)), ("borrowing", Toy::borrowing().graph(&host)), ("pairs", Toy::pairs().graph(&host)), ("converted", Toy::converted().graph(&host)), ("gelu_borrowing", Toy::gelu_borrowing().graph(&host))] {
        rehome::movable(&g).expect("every block of it moves");
        let parts = rehome::parts(&g);
        assert!(parts.windows(2).all(|w| w[0].nodes.end == w[1].nodes.start), "{name}: a gap");
        assert_eq!(parts.last().unwrap().nodes.end, g.nodes.len());
        let ahead = &g.nodes[..parts[0].nodes.start];
        assert!(ahead.iter().all(|n| matches!(n.block, Block::Embed(_))), "{name}: only the gather stays out");
        assert_eq!(parts.iter().filter(|p| p.row.is_some()).count(), g.nodes.iter().filter(|n| n.block.routed().is_some()).count());
        let run = |g: &Graph, on: &Device| -> Vec<Vec<f32>> {
            let mut c = g.new_cache();
            [(vec![3u32, 14, 15, 9], 0usize), (vec![7], 4), (vec![1], 5)]
                .into_iter()
                .map(|(ids, past)| g.forward(&ids, past, &mut c, on).into_data().convert::<f32>().try_into_vec::<f32>().unwrap())
                .collect()
        };
        let want = run(&g, &host);
        if !crate::backend::inventory().has_gpu() {
            return;
        }
        let card = crate::backend::gpu_device();
        for (what, on) in [("all", 0usize), ("every other", 1), ("the last half", 2)] {
            let mut copies = rehome::Copies::default();
            let mut away = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                if on == 0 || on == 1 && i % 2 == 0 || on == 2 && i >= parts.len() / 2 {
                    assert!(rehome::bytes(&g, p, &card) > 0);
                    away.push((i, rehome::send(&mut g, p, &card, &mut copies).expect("it fits")));
                } else {
                    rehome::run_on(&mut g, p, &host);
                }
            }
            for (got, want) in run(&g, &card).iter().zip(&want) {
                let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (a, b) in got.iter().zip(want) {
                    // Integer kernels round their inputs, each device its
                    // own way. A CUDA matmul runs in f32 or in TF32,
                    // whichever its autotune timed faster in this process:
                    // over 14 fresh runs the worst error was 1e-6 of the
                    // row's peak or 0.4-2.6e-3 of it, nothing between. TF32
                    // cuts both operands to 10 mantissa bits, so a product
                    // is off by at most 2^-10 of its terms, and each part
                    // on the card adds its own.
                    let near = if name == "packed" { 5e-2 * b.abs().max(1.0) } else { away.len() as f32 * 2f32.powi(-10) * peak };
                    assert!((a - b).abs() < near, "{name}, {what} on the card: {a} vs {b} (peak {peak})");
                }
            }
            for (i, a) in away {
                rehome::recall(&mut g, &parts[i], a);
            }
            assert_eq!(run(&g, &host), want, "{name}: home again");
        }
    }
}

/// A model wholly on the host with the fused `DeltaNet` step on keeps
/// that step's state for every slot ([`DeltaHost`]): it batches, but its
/// step is host memory a graph cannot record, so it is never captured.
/// Sequences admitted, cancelled and finishing under each other — the
/// rings and memories moving between slots — each decode what the
/// ordinary fused path decodes alone.
#[test]
fn the_fused_host_step_batches_each_sequence_as_alone() {
    use crate::batch::{Planned, run};
    use crate::capture::{StaticDecode, StepMode, greedy_decode};
    use crate::decode::SamplerOptions;
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(false);
    let _restore = RestoreFused;
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    assert!(m.static_supported(&device));
    assert!(
        !m.static_capturable(&device),
        "the fused step's state is host memory"
    );
    let p = |at, prompt, max_tokens, cancel_at| Planned {
        at,
        prompt,
        max_tokens,
        opts: SamplerOptions::greedy(),
        cancel_at,
    };
    let plan = [
        p(0, &[3u32, 14, 15][..], 12, None),
        p(1, &[9, 26, 5, 35], 3, None),
        p(2, &[1, 2], 10, Some(5)),
        p(4, &[7, 7, 1, 30, 31], 9, None),
    ];
    let got = run(&m, &device, 4, StepMode::Captured, &plan);
    for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
        let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &device, StepMode::Dynamic);
        assert_eq!(g[..], alone[..g.len()], "sequence {i}");
        if pl.cancel_at.is_none() {
            assert_eq!(g.len(), alone.len(), "sequence {i}");
        }
    }
}

/// A model split across the card and the host batches: the step moves
/// the activations where the layers change device, keeps each layer's
/// state where the layer is, and runs op by op — every sequence of a
/// continuous batch decodes what the split model's ordinary path
/// decodes alone. Its state is charged to each device separately.
#[test]
fn a_split_model_batches_each_sequence_as_alone() {
    use crate::batch::{Batcher, Planned, run};
    use crate::capture::{StaticDecode, StepMode, greedy_decode};
    use crate::decode::SamplerOptions;
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(false);
    let _restore = RestoreFused;
    let Some((m, card)) = split_toy() else {
        return;
    };
    let host = crate::backend::cpu_device();
    assert!(m.static_supported(&card), "card and host");
    assert!(!m.static_capturable(&card), "layers on the host");
    let p = |at, prompt, max_tokens, cancel_at| Planned {
        at,
        prompt,
        max_tokens,
        opts: SamplerOptions::greedy(),
        cancel_at,
    };
    let plan = [
        p(0, &[3u32, 14, 15][..], 12, None),
        p(1, &[9, 26, 5, 35], 3, None),
        p(2, &[1, 2], 10, Some(5)),
        p(4, &[7, 7, 1, 30, 31], 9, None),
    ];
    let got = run(&m, &card, 4, StepMode::Captured, &plan);
    for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
        let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &card, StepMode::Dynamic);
        assert_eq!(g[..], alone[..g.len()], "sequence {i}");
        if pl.cancel_at.is_none() {
            assert_eq!(g.len(), alone.len(), "sequence {i}");
        }
    }
    // Each device is charged its own layers' state, and only those.
    assert!(m.static_bytes(2, 512, &card) > 0);
    assert!(m.static_bytes(2, 512, &host) > 0);
    let batch = Batcher::new(&m, &card, 4, StepMode::Captured).expect("static path");
    assert!(batch.charge_host(&m, 5, 100) > 0, "the host layers' state");
}

/// Sequences that share a step each run the experts chosen for them: layers
/// that follow another's choice, all on the host, and with the block cut
/// between the card and the host.
#[test]
fn a_batch_keeps_every_sequences_own_choice() {
    use crate::batch::{Planned, run};
    use crate::capture::{StepMode, greedy_decode};
    use crate::decode::SamplerOptions;
    let host = crate::backend::cpu_device();
    let p = |at, prompt, max_tokens| Planned { at, prompt, max_tokens, opts: SamplerOptions::greedy(), cancel_at: None };
    let plan = [p(0, &[3u32, 14, 15][..], 12), p(1, &[9, 26, 5, 35], 5), p(2, &[1, 2], 9), p(4, &[7, 7, 1, 30, 31], 9)];
    for t in Toy::shared_choices() {
        let mut g = served(t.clone().endless());
        let mut devices = vec![host.clone()];
        if crate::backend::inventory().has_gpu() {
            devices.push(crate::backend::gpu_device());
        }
        for on in devices {
            let parts = super::rehome::parts(&g);
            let mut copies = super::rehome::Copies::default();
            let away: Vec<_> = if on == host {
                Vec::new()
            } else {
                // Placement moves a draft layer; only the trunk is moved here.
                g.mtp = None;
                (0..parts.len())
                    .filter_map(|i| {
                        // Every other part, so that choices cross both ways.
                        if i % 2 == 0 {
                            Some((i, super::rehome::send(&mut g, &parts[i], &on, &mut copies).expect("it fits")))
                        } else {
                            super::rehome::run_on(&mut g, &parts[i], &host);
                            None
                        }
                    })
                    .collect()
            };
            let got = run(&g, &on, 4, StepMode::Static, &plan);
            for (pl, g_) in plan.iter().zip(&got) {
                assert_eq!(*g_, greedy_decode(&g, pl.prompt, pl.max_tokens, &on, StepMode::Dynamic), "{} on {on:?}", t.name);
            }
            for (i, a) in away {
                super::rehome::recall(&mut g, &parts[i], a);
            }
        }
    }
}

/// What a batch is charged before it admits a sequence is exactly what
/// it allocates by the time every sequence has run to its last position
/// — the context doubling on the way included — so a planner that
/// admits against the charge never meets an allocation it did not see.
#[test]
fn a_batch_is_charged_what_it_allocates() {
    use crate::batch::{Admission, Batcher};
    use crate::capture::StepMode;
    use crate::decode::SamplerOptions;
    let _serial = crate::flex::gdn::TOGGLE_LOCK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    let greedy = SamplerOptions::greedy();
    let mut batch = Batcher::new(&m, &device, 4, StepMode::Static).expect("static path");
    let charged_a = batch.bytes_with(&m, Some((5, 1000)));
    let adm = |prompt: &'static [u32], max_tokens| Admission {
        prompt_ids: prompt,
        max_tokens,
        opts: &greedy,
        constraint: None,
        cancel: None,
        reuse: None,
    };
    batch
        .admit(&m, adm(&[3, 14, 15, 9, 26], 1000))
        .expect("admits");
    assert!(batch.bytes(&m) < charged_a, "the context grows later");
    let charged_ab = batch.bytes_with(&m, Some((3, 200)));
    assert!(charged_ab > charged_a, "a second slot costs");
    batch.admit(&m, adm(&[7, 7, 1], 200)).expect("admits");
    let mut most = batch.bytes(&m);
    while batch.active() > 0 {
        batch.step(&m).expect("steps");
        most = most.max(batch.bytes(&m));
    }
    assert_eq!(most, charged_ab, "charged {charged_ab}, allocated {most}");
    assert_eq!(
        m.static_bytes(2, 1536, &device),
        most,
        "two slots, the context doubled once"
    );
}

/// A request that left before its prefill finished never enters the
/// batch: its admission ends `Cancelled` with no token, and the live
/// sequences step on without it.
#[test]
fn an_abandoned_admission_never_enters_the_batch() {
    use crate::batch::{Admission, Batcher, Event};
    use crate::capture::StepMode;
    use crate::decode::{Cancel, Finish, SamplerOptions};
    let m = served(hybrid().endless());
    let device = crate::backend::cpu_device();
    let greedy = SamplerOptions::greedy();
    let mut batch = Batcher::new(&m, &device, 4, StepMode::Static).expect("static path");
    let adm = |prompt: &'static [u32], cancel| Admission {
        prompt_ids: prompt,
        max_tokens: 8,
        opts: &greedy,
        constraint: None,
        cancel,
        reuse: None,
    };
    let (live, events) = batch.admit(&m, adm(&[3, 14, 15], None)).expect("admits");
    assert!(matches!(events.as_slice(), [Event::Token(_)]), "{events:?}");
    let cancel = Cancel::default();
    cancel.cancel();
    let (gone, events) = batch
        .admit(&m, adm(&[9, 26, 5, 3], Some(&cancel)))
        .expect("an abandoned admission is not an error");
    assert_eq!(events, vec![Event::Done(Finish::Cancelled)]);
    assert_ne!(gone, live);
    assert_eq!(batch.active(), 1, "only the live sequence is in the batch");
    let stepped = batch.step(&m).expect("steps");
    assert!(
        !stepped.is_empty() && stepped.iter().all(|(id, _)| *id == live),
        "{stepped:?}"
    );
}
