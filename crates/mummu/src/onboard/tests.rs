//! Graph-runner parity with the hand-written forwards, and state rollback.

use burn::tensor::Tensor;

use super::ir::{Block, Graph, Origin};
use super::reference::Reference;
use super::toys::Toy;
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
pub(super) fn parity<A: CausalLm, B: CausalLm>(old: &A, new: &B) {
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

#[test]
fn graph_speculative_decode_rolls_back_exactly() {
    let device = crate::backend::cpu_device();
    let g = Toy::plain().endless().graph(&device);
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
    let g = Toy::plain().endless().graph(&device);
    let n = crate::spec::MAX_WINDOW + 4;
    let ids: Vec<u32> = (0..n as u32).map(|i| 1 + i % 20).collect();
    let pool = || rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    // As many threads as the graph's pools will have: auto races the host
    // attention kernels per thread count, and equal bits need the same one.
    let plain = pool().install(|| host(g.forward_rows(&ids, 0, &mut g.new_cache(), &device)));
    g.set_pool(&g.pool, pool());
    g.set_pool(&g.prefill_pool, pool());
    g.set_pool(&g.draft_pool, pool());
    g.host.set_draft_team(true);
    g.set_pool(&g.wide_draft_pool, pool());
    g.host.set_wide_draft_team(true);
    for w in [3, 7, n] {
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
    let g = Toy::plain().endless().graph(&device);
    // Node 1 is the first norm: it reads the residual, which the Add reads
    // again, so it must clone; node 2 (attention) reads its own branch last.
    assert!(matches!(g.nodes[1].block, Block::RmsNorm(_)));
    assert_eq!(g.nodes[1].take, vec![false]);
    assert_eq!(g.nodes[2].take, vec![true]);
    assert_eq!(g.nodes[3].take, vec![true, true]);
}

#[test]
fn finalize_rejects_a_read_before_write() {
    let mut g = Graph::new(super::ir::Modality::CausalLm, 4, 4, Vec::new());
    g.push(Block::Add, &[0, 1], 0, Origin::Exact);
    assert!(g.finalize().unwrap_err().contains("before any write"));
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
        let got = host(g.step_static(&tokens, &positions, &[(tok, pos), (tok, pos)], &mut st, len));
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
    let g = Toy::plain().graph(&device);
    g.static_on.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(g.static_ok(&device));
    let worst = static_parity(&g, g.fresh_cache(), &[3, 14, 15, 9, 26], &[42, 7, 1, 33]);
    eprintln!("static vs dynamic: worst |Δlogit| {worst:e}");
    assert!(worst < 1e-4, "static logits drift {worst}");
}

/// A decoder that attends to a memory has the same static step.
#[test]
fn a_decoder_over_a_memory_steps_statically_as_it_does_dynamically() {
    let device = crate::backend::cpu_device();
    let g = Toy::halves()[1].graph(&device);
    let memory: Vec<f32> = (0u8..=255).cycle().take(16 * 64).enumerate().map(|(i, v)| (f32::from(v) - 128.0) / 128.0 * if i % 3 == 0 { 1.0 } else { -0.5 }).collect();
    let memory = Tensor::<3>::from_data(burn::tensor::TensorData::new(memory, [1, 16, 64]), &device);
    let mut cache = g.fresh_cache();
    g.set_memory(&mut cache, &memory);
    let worst = static_parity(&g, cache, &[3, 14, 15], &[42, 7, 1, 33]);
    assert!(worst < 1e-4, "static logits drift {worst}");
}

/// Reseeding a slot that already ran another request replaces every kind
/// of state the graph holds, in place: the second request decodes from its
/// own prefill, never the first one's. This is the fault of 22 Dec 2026 —
/// the recurrent kinds seeded into a new buffer, so a parked session's
/// recorded graphs kept reading the previous request's state. One loop over
/// every toy (and the cross-attention decoder, whose memory is reseeded
/// with a different one), asserting at the end that all six kinds were
/// actually exercised, so a new kind cannot slip in untested.
#[test]
fn reseeding_a_slot_replaces_every_kind_of_state() {
    use burn::tensor::{Int, TensorData};
    use super::ir::StateKind;
    // The tensor DeltaNet path on both sides, as in graph_tests: the fused
    // host step is a different evaluation order, not a different state.
    struct RestoreFused;
    impl Drop for RestoreFused {
        fn drop(&mut self) {
            crate::flex::gdn::force_disable(false);
        }
    }
    let _serial = crate::flex::gdn::TOGGLE_LOCK.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::flex::gdn::force_disable(true);
    let _restore = RestoreFused;
    let device = crate::backend::cpu_device();
    let memory = |flip: bool| {
        let v: Vec<f32> = (0u8..=255).cycle().take(16 * 64).enumerate().map(|(i, x)| (f32::from(x) - 128.0) / 128.0 * if (i % 3 == 0) == flip { 1.0 } else { -0.5 }).collect();
        Tensor::<3>::from_data(TensorData::new(v, [1, 16, 64]), &device)
    };
    let mut graphs: Vec<(String, super::Graph, bool)> = Toy::all().into_iter().map(|t| (t.name.to_string(), t.graph(&device), false)).collect();
    graphs.push(("halves-decoder".to_string(), Toy::halves()[1].graph(&device), true));
    let (prompt_a, prompt_b, steps) = (&[3u32, 14, 15, 9, 26, 5, 11, 19, 23][..], &[31u32, 4, 18, 27, 8][..], [42u32, 7]);
    let mut seen: Vec<StateKind> = Vec::new();
    for (name, g, cross) in &graphs {
        if !g.static_form_ok(&device) {
            continue;
        }
        for kind in &g.state {
            if !seen.contains(kind) {
                seen.push(*kind);
            }
        }
        let prefill = |prompt: &[u32], flip: bool| {
            let mut cache = g.fresh_cache();
            if *cross {
                g.set_memory(&mut cache, &memory(flip));
            }
            let _ = g.forward(prompt, 0, &mut cache, &device);
            cache
        };
        let step = |st: &mut super::static_step::GraphStatic, tok: u32, pos: usize| {
            let int = |v: i32| Tensor::<1, Int>::from_data(TensorData::new(vec![v], [1]), (&device, crate::backend::int_dtype(&device)));
            let tokens = int(i32::try_from(tok).unwrap()).reshape([1, 1]);
            let positions = int(i32::try_from(pos).unwrap());
            let len = st.kv_bucket(pos + 1);
            host(g.step_static(&tokens, &positions, &[(tok, pos)], st, len))
        };
        // The first request fills the slot and advances it.
        let mut st = g.new_static(1, 64, &device);
        g.seed_static_states(&mut st, 0, &prefill(prompt_a, false).states);
        let _ = step(&mut st, steps[0], prompt_a.len());
        // The second request reseeds the same slot; its steps must match
        // its own dynamic continuation, state kind by state kind.
        let mut cache_b = prefill(prompt_b, true);
        g.seed_static_states(&mut st, 0, &cache_b.states);
        for (i, &tok) in steps.iter().enumerate() {
            let pos = prompt_b.len() + i;
            let want = host(g.forward(&[tok], pos, &mut cache_b, &device));
            let got = step(&mut st, tok, pos);
            let far = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(far < 1e-4, "{name} step {i}: reseeded slot drifts {far} from its own prefill");
        }
    }
    for kind in [StateKind::Kv, StateKind::Delta, StateKind::Conv, StateKind::Ple, StateKind::Memory, StateKind::Index] {
        assert!(seen.contains(&kind), "no toy exercised {kind:?} state in the reseed loop");
    }
}

/// A real language model (`MUMMU_OLMOE_GGUF`) against the plain forward:
/// a prompt and greedy steps fed from its argmax.
#[test]
#[ignore = "needs MUMMU_OLMOE_GGUF (a mixture)"]
fn real_graph_matches_the_plain_forward() {
    let Some(path) = std::env::var_os("MUMMU_OLMOE_GGUF").map(std::path::PathBuf::from) else {
        eprintln!("skipped: set MUMMU_OLMOE_GGUF to a local OLMoE GGUF");
        return;
    };
    assert!(path.is_file(), "MUMMU_OLMOE_GGUF is not a file: {}", path.display());
    let device = crate::backend::cpu_device();
    let g = super::open(&path, &device).unwrap();
    let r = Reference(&g);
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    let (mut ca, mut cb) = (r.new_cache(), g.new_cache());
    let (mut ids, mut past) = (vec![785u32, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374], 0);
    for step in 0..9 {
        let (a, b) = (host(r.forward(&ids, past, &mut ca, &device)), host(g.forward(&ids, past, &mut cb, &device)));
        let c = cosine(&a, &b);
        eprintln!("step {step}: cosine {c:.7}, tokens {} {}", argmax(&a), argmax(&b));
        assert!(c >= 0.999, "step {step}: cosine {c}");
        past += ids.len();
        ids = vec![argmax(&a)];
    }
}

/// The counts node rounds lengths (half-to-even, at least its minimum) in
/// the open, and the expand node repeats rows by those counts: Kokoro's
/// duration step as two ordinary blocks.
#[test]
fn expand_node_repeats_rows_by_counts() {
    use super::ir::Modality;
    use burn::tensor::TensorData;
    let dev = crate::backend::cpu_device();
    let mut g = Graph::new(Modality::FeatureEncoder, 2, 0, Vec::new());
    g.push(Block::Features, &[], 0, Origin::Exact);
    g.push(Block::Narrow { start: 0, len: 2 }, &[0], 1, Origin::Exact);
    g.push(Block::Narrow { start: 2, len: 1 }, &[0], 2, Origin::Exact);
    g.push(Block::Counts { min: 1 }, &[2], 3, Origin::Exact);
    g.push(Block::Expand, &[1, 3], 0, Origin::Exact);
    g.finalize().expect("well-formed");
    let x = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, 2.0, 2.4, 3.0, 4.0, 0.0, 5.0, 6.0, 1.5], [1, 3, 3]), &dev);
    // The counts alone, as their own graph's output.
    let mut c = Graph::new(Modality::FeatureEncoder, 2, 0, Vec::new());
    c.push(Block::Features, &[], 0, Origin::Exact);
    c.push(Block::Narrow { start: 2, len: 1 }, &[0], 1, Origin::Exact);
    c.push(Block::Counts { min: 1 }, &[1], 0, Origin::Exact);
    c.finalize().expect("well-formed");
    let counts: Vec<f32> = c.encode(x.clone(), &dev).into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(counts, vec![2.0, 1.0, 2.0], "2.4 rounds down, 0 clamps to the minimum, 1.5 rounds to even");
    let y = g.encode(x, &dev);
    assert_eq!(y.dims(), [1, 5, 2]);
    let v: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
    assert_eq!(v, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 6.0]);
}

/// The nodes that only rearrange or reduce values.
#[test]
fn rearranging_nodes_do_what_they_say() {
    use super::ir::Modality;
    use burn::tensor::TensorData;
    let dev = crate::backend::cpu_device();
    let of = |v: &[f32], shape: [usize; 3]| Tensor::<3>::from_data(TensorData::new(v.to_vec(), shape), &dev);
    let run = |block: Block, side: &[Tensor<3>]| {
        let mut g = Graph::new(Modality::FeatureEncoder, 0, 0, Vec::new());
        let from: Vec<usize> = (0..side.len()).collect();
        for k in &from {
            g.push(Block::Side(*k), &[], *k, Origin::Exact);
        }
        g.push(block, &from, side.len(), Origin::Exact);
        g.outputs = vec![side.len(), 0];
        g.finalize().unwrap();
        let mut out = g.run_all(&[], side, &dev);
        assert_eq!(out.pop().unwrap().into_data(), side[0].clone().into_data(), "an input may be an output too");
        let y = out.remove(0);
        (y.dims(), y.into_data().try_into_vec::<f32>().unwrap())
    };
    let x = of(&[1.0, 2.0, 3.0, 4.0], [1, 2, 2]);
    assert_eq!(run(Block::Repeat(2), &[x.clone()]), ([1, 2, 4], vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]));
    assert_eq!(run(Block::Cat { axis: 2 }, &[x.clone(), of(&[9.0], [1, 1, 1])]), ([1, 2, 3], vec![1.0, 2.0, 9.0, 3.0, 4.0, 9.0]));
    assert_eq!(run(Block::Sum, &[x.clone()]), ([1, 2, 1], vec![3.0, 7.0]));
    assert_eq!(run(Block::Div, &[x.clone(), of(&[2.0], [1, 1, 1])]), ([1, 2, 2], vec![0.5, 1.0, 1.5, 2.0]));
    assert_eq!(run(Block::ReflectLeft(2), &[of(&[1.0, 2.0, 3.0], [1, 1, 3])]), ([1, 1, 5], vec![3.0, 2.0, 1.0, 2.0, 3.0]));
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
    let g = Toy::plain().graph(&device);
    let id = format!("race-in-pieces-{}", std::process::id());
    forget(&id, &device);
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
    forget(&id, &device);
}

/// The race of how many prompt rows are walked at a time, on a served model:
/// it gives way between forwards and leaves the setting as it was until it is
/// over; its pick is there for the next load, and one timed on a busy machine
/// is raced again on a quiet one.
#[test]
fn the_prompt_batch_race_gives_way_and_a_busy_pick_is_not_final() {
    use crate::auto::BatchRace;
    use std::cell::Cell;
    let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = crate::backend::cpu_device();
    let id = format!("batch-in-pieces-{}", std::process::id());
    let load = || Toy::plain().graph(&device);
    let g = load();
    let before = 77; // no size it races
    g.host.set_micro_batch(before);
    let mut race = BatchRace::start_on(&g, &id, &[3, 1, 4, 1, 5], &device).expect("no pick yet");
    assert_eq!(race.steps, [128, 256, 512], "no larger than the model's 512 positions");
    assert!(race.key.contains(&format!("-{}-", crate::backend::runtime_name(&device))), "{}: a pick is one device's", race.key);
    let (mut looks, mut gave_way) = (0, 0);
    loop {
        looks += 1;
        assert!(looks < 1000, "it ends");
        // Somebody wants the model after a few forwards of every other look.
        let left = Cell::new(if looks % 2 == 1 { 3 } else { usize::MAX });
        let stop = || {
            left.set(left.get().saturating_sub(1));
            left.get() == 0
        };
        if let Some(n) = race.advance(&g, &stop).expect("advance") {
            assert_eq!(g.host.micro_batch(), n);
            break;
        }
        gave_way += usize::from(left.get() == 0);
        assert_eq!(g.host.micro_batch(), before, "as it was between looks");
    }
    assert!(gave_way >= 1, "a request interrupted it");
    let pick = g.host.micro_batch();
    assert!(race.steps.contains(&pick));
    for (saved, again) in [("256", false), ("256 busy", true)] {
        crate::persist::write(&race.key, saved);
        let g = load();
        assert_eq!(BatchRace::start_on(&g, &id, &[3], &device).is_some(), again, "{saved:?}");
        assert_eq!(g.host.micro_batch(), 256, "{saved:?} serves meanwhile");
    }
    // That one waits for a quiet machine, and stays if it ends on a busy one.
    let settle = |race: &mut BatchRace| while race.advance(&g, &|| false).expect("advance").is_none() {};
    let busy = |load: f64| crate::auto::LOAD.set(Some(load));
    let start = || BatchRace::start_on(&g, &id, &[3], &device).expect("a busy pick");
    busy(1.0);
    assert!(!start().ready());
    let mut race = start();
    settle(&mut race);
    assert!(race.again() && crate::persist::read(&race.key).unwrap().ends_with(" busy"));
    busy(0.0);
    assert!(race.ready());
    settle(&mut race);
    assert!(!race.again() && !crate::persist::read(&race.key).unwrap().contains("busy"), "final");
    crate::auto::LOAD.set(None);
    crate::persist::remove(&race.key);
}

/// A model wholly on the card is fed pieces its narrowest prompt batch holds
/// whole: nothing is raced, and a size an earlier version saved is not used.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA device"]
fn gpu_a_model_wholly_on_the_card_races_no_prompt_batch() {
    let id = format!("batch-on-card-{}", std::process::id());
    let device = crate::backend::cuda_device();
    let mut g = Toy::plain().graph(&device);
    g.max_positions = None;
    assert!(crate::auto::BatchRace::start_on(&g, &id, &[3, 1, 4], &device).is_none());
    assert_eq!(g.host.device_batch(), usize::MAX);
}
