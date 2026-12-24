//! The captured decode session a model keeps between requests
//! (`mummu::capture::SessionSlot`): a request that reuses the parked static
//! state and graphs decodes exactly what a fresh session decodes — even
//! after another, longer request left its keys in the state.
//!
//! Needs a CUDA card and one GGUF per kind of per-request state: qwen2.5
//! (`MUMMU_QWEN2_GGUF`, attention), LFM2 (`MUMMU_LFM2_GGUF`, short-conv
//! windows) and qwen3.5 (`MUMMU_QWEN35_GGUF`, `DeltaNet`). `OLMoE`
//! (`MUMMU_OLMOE_GGUF`) adds a step that routes to experts.

#![cfg(feature = "cuda")]

use std::ops::ControlFlow;
use std::sync::atomic::Ordering;

use mummu::capture::{DecodeRequest, StepMode, generate};
use mummu::decode::SamplerOptions;
use mummu::onboard::Graph;

fn greedy(g: &Graph, prompt: &[u32], n: usize, dev: &burn::tensor::Device) -> Vec<u32> {
    let opts = SamplerOptions::greedy();
    let req = DecodeRequest { prompt_ids: prompt, max_tokens: n, opts: &opts, device: dev, mode: StepMode::Captured };
    let mut out = Vec::new();
    pollster::block_on(generate(g, req, |t| {
        out.push(t);
        ControlFlow::Continue(())
    }, None))
    .expect("generate");
    out
}

/// Every kind of per-request state a graph can hold, each on a model that
/// has it. A new kind belongs in this list.
#[test]
#[ignore = "needs local GGUFs (MUMMU_QWEN2_GGUF, MUMMU_LFM2_GGUF, MUMMU_QWEN35_GGUF) + a CUDA card"]
fn a_reused_session_decodes_what_a_fresh_one_does_for_every_state_kind() {
    let mut bad = Vec::new();
    for (kind, var) in [("attention", "MUMMU_QWEN2_GGUF"), ("short conv", "MUMMU_LFM2_GGUF"), ("DeltaNet", "MUMMU_QWEN35_GGUF")] {
        let path = std::env::var(var).unwrap_or_else(|_| panic!("set {var}"));
        let ok = std::panic::catch_unwind(|| reuse_equals_fresh(&path)).is_ok();
        eprintln!("state kind {kind}: {}", if ok { "ok" } else { "WRONG" });
        if !ok {
            bad.push(kind);
        }
    }
    assert!(bad.is_empty(), "a reused session answered from the previous request's state: {bad:?}");
}

/// A step that routes to experts records too, once all of them are on the
/// card: it decodes what the ordinary step decodes, reused or fresh.
#[test]
#[ignore = "needs a local GGUF (MUMMU_OLMOE_GGUF) + a CUDA card with room for it"]
fn a_routed_step_is_recorded_and_decodes_what_the_ordinary_one_does() {
    let path = std::env::var("MUMMU_OLMOE_GGUF").expect("set MUMMU_OLMOE_GGUF");
    let dev = mummu::backend::cuda_device();
    let mut g = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load").graph;
    for n in &g.nodes {
        if let mummu::onboard::ir::Block::Routed(r) = &n.block {
            r.pool.set_device_routed(true);
        }
    }
    assert!(g.static_capturable(&dev), "every expert on the card, routed there");
    let prompt: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    let (want, margin) = ordinary(&g, &prompt, 48, &dev);
    g.static_on.store(true, Ordering::Relaxed);
    let got = greedy(&g, &prompt, 48, &dev);
    same_but_for_ties(&got, &want, &margin, "recorded");
    assert_eq!(greedy(&g, &prompt, 48, &dev), got, "a reused recording");

    // How far the static step is from the ordinary one with nothing cut: other
    // attention kernels, and a router that may tip to another expert.
    let ids = ordinary(&g, &prompt, 40, &dev).0;
    let whole = parts_from_ordinary(&g, &prompt, &ids, &dev).0;
    eprintln!("the static step uncut: within {whole:.1e}");
    assert!(whole < 1e-3, "{whole}");

    // Too little room for all of them: the step is recorded in parts, with
    // some experts of a layer on the card and the others at home.
    mummu::onboard::place::limit(&mut g, 3 << 30);
    let _ = mummu::onboard::place::after_request(&mut g);
    let pool = g.nodes.iter().find_map(|n| if let mummu::onboard::ir::Block::Routed(r) = &n.block { Some(std::sync::Arc::clone(&r.pool)) } else { None }).expect("OLMoE routes");
    for l in 0..pool.num_layers() {
        let on: Vec<u16> = (0..64u16).filter(|e| (usize::from(*e) + l) % 3 > l % 2).collect();
        pool.set_resident(l, if l % 5 == 4 { &[] } else { &on }, &dev).expect("room for part of a layer");
    }
    assert!(!g.static_capturable(&dev), "the host has work in the step");
    // Step by step over the same tokens from the same prefill. A native block
    // at home rounds its activations to 8 bits: two inputs apart by a part in
    // a million round differently here and there, and the layers after that
    // grow it. So the recording is held to the ordinary step with the experts
    // at home on exact activations, where nothing grows.
    let homes = |mode: u8| {
        for l in 0..pool.num_layers() {
            for e in 0..64 {
                pool.home(l, e).kquant_sites().expect("native").iter().for_each(|s| s.set_mode(mode));
            }
        }
    };
    homes(mummu::nn::kquant::F32);
    same_step_by_step(&g, &|| pool.take_uses().0, &prompt, &ids, &dev, "recorded in parts, exact activations at home");
    let plain = parts_from_ordinary(&g, &prompt, &ids, &dev).1;
    // Experts change places between steps and the recordings go on.
    let moves = pool.moves();
    let on = pool.bank(0).expect("partly resident").experts();
    let mut other: Vec<u16> = (0..64u16).filter(|e| !on.contains(e)).chain(on.iter().copied()).take(on.len()).collect();
    other.sort_unstable();
    assert!(pool.exchange(0, &other).is_some());
    same_step_by_step(&g, &|| pool.take_uses().0, &prompt, &ids, &dev, "after an exchange");
    assert_eq!(pool.moves(), moves);
    // As it is served: both ways round, each to its own side, so they may be
    // further apart than either is from exact (independent errors: 1.4 times).
    homes(mummu::nn::kquant::NATIVE);
    let (far, native) = parts_from_ordinary(&g, &prompt, &ids, &dev);
    let rounding = apart(&plain, &native);
    eprintln!("recorded in parts, native: within {far:.1e}; the rounding at home alone: {rounding:.1e}");
    assert!(far < 2.0 * rounding, "{far} against {rounding}");
    let first = greedy(&g, &prompt, 24, &dev);
    assert_eq!(greedy(&g, &prompt, 24, &dev), first, "the parts reused");

    // Experts sent home while a state keeps its recorded parts leave the card
    // at once: that is what a prompt that did not fit waits for.
    {
        use burn::tensor::{Int, Tensor, TensorData};
        use mummu::capture::StaticDecode as _;
        let int = mummu::backend::int_dtype(&dev);
        let mut st = g.static_state(1, 256, &dev);
        let t = Tensor::<2, Int>::from_data(TensorData::new(vec![1000], [1, 1]), (&dev, int));
        let p = Tensor::<1, Int>::from_data(TensorData::new(vec![0], [1]), (&dev, int));
        let _ = g.forward_static(&t, &p, &mut st, 256).into_data();
        mummu::backend::return_memory(&dev);
        let before = mummu::backend::persistent_memory(&dev).expect("a CUDA card");
        let (held, banks) = (pool.resident_bytes(), (0..pool.num_layers()).filter_map(|l| pool.bank(l)).map(|b| std::sync::Arc::downgrade(&b)).collect::<Vec<_>>());
        assert!(held > 0 && !banks.is_empty());
        (0..pool.num_layers()).for_each(|l| pool.set_resident(l, &[], &dev).expect("sent home"));
        assert!(banks.iter().all(|b| b.upgrade().is_none()), "a recording owns a bank");
        mummu::backend::return_memory(&dev);
        let freed = before.saturating_sub(mummu::backend::persistent_memory(&dev).expect("a CUDA card"));
        eprintln!("sent home beside kept recordings: {} of {} MiB freed", freed >> 20, held >> 20);
        assert!(freed >= held / 10 * 9, "{freed} of {held}");
        // And the state goes on, recorded anew.
        let p = Tensor::<1, Int>::from_data(TensorData::new(vec![1], [1]), (&dev, int));
        assert!(g.forward_static(&t, &p, &mut st, 256).into_data().iter::<f32>().all(f32::is_finite));
    }
}

/// Between requests experts leave the card, come back and change places, as
/// the use and the room change; the step recorded in parts is made anew each
/// time and still decodes what the ordinary step does.
#[test]
#[ignore = "needs a local GGUF (MUMMU_OLMOE_GGUF) + a CUDA card with room for it"]
fn a_routed_step_in_parts_outlives_moves_between_requests() {
    use mummu::onboard::{ir::Block, place};
    let path = std::env::var("MUMMU_OLMOE_GGUF").expect("set MUMMU_OLMOE_GGUF");
    let dev = mummu::backend::cuda_device();
    let mut g = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load").graph;
    let homes = |g: &Graph, mode: u8| {
        for n in &g.nodes {
            if let Block::Routed(r) = &n.block {
                (0..r.n_experts).for_each(|e| r.pool.home(r.layer, e).kquant_sites().expect("native").iter().for_each(|s| s.set_mode(mode)));
            }
        }
        // And the trunk's parts there: a plan may leave some home too.
        trunk_at_home(g, mode)
    };
    for (i, room) in [3u64 << 30, 5 << 29, 3 << 30, 2 << 30, 7 << 29, 5 << 29].into_iter().enumerate() {
        // A bank takes its experts as they are at home.
        let _ = homes(&g, mummu::nn::kquant::NATIVE);
        place::limit(&mut g, room);
        // Weights leave first; the next look plans anew for the room left.
        let _ = place::after_request(&mut g);
        let _ = place::after_request(&mut g);
        eprintln!("round {i}: {}", place::describe_placement(&g).unwrap_or_default());
        g.static_on.store(true, Ordering::Relaxed);
        assert!(!g.static_capturable(&dev) && mummu::capture::StaticDecode::static_in_parts(&g, &dev), "the host has work in the step");
        g.static_on.store(false, Ordering::Relaxed);
        // Exact at home: see the test above.
        let trunk = homes(&g, mummu::nn::kquant::F32);
        eprintln!("round {i}: {trunk} weights of the trunk at home");
        let prompt: Vec<u32> = (0..12).map(|k| 1000 + u32::try_from(i).unwrap() * 100 + k * 7).collect();
        let ids = ordinary(&g, &prompt, 40, &dev).0;
        let mut each = parts_step_by_step(&g, &prompt, &ids, &dev);
        each.sort_by(f32::total_cmp);
        eprintln!("round {i}: middle step {:.1e}, 9 of 10 {:.1e}, worst {:.1e}", each[each.len() / 2], each[each.len() * 9 / 10], each[each.len() - 1]);
        // At a tie of the router's the two may pick different experts, which
        // moves that one step's logits.
        assert!(each[each.len() * 9 / 10] < 1e-3 && each[each.len() - 1] < 1e-1, "round {i}: {each:?}");
        g.static_on.store(true, Ordering::Relaxed);
        assert_eq!(greedy(&g, &prompt, 40, &dev).len(), 40);
        g.static_on.store(false, Ordering::Relaxed);
    }
}

/// Set the kernel of every trunk weight stored natively on the host to
/// `mode`; how many there are.
fn trunk_at_home(g: &Graph, mode: u8) -> usize {
    use burn::module::{Module as _, ModuleVisitor, Param};
    use mummu::onboard::ir::{Block, Head};
    struct Set(u8, usize);
    impl ModuleVisitor for Set {
        fn visit_float<const D: usize>(&mut self, p: &Param<burn::tensor::Tensor<D>>) {
            if let Some(site) = mummu::nn::kquant::site(&p.id).filter(|_| mummu::backend::is_flex(&p.val().device())) {
                site.set_mode(self.0);
                self.1 += 1;
            }
        }
    }
    let mut v = Set(mode, 0);
    for n in &g.nodes {
        match &n.block {
            Block::Attn { attn, .. } => attn.visit(&mut v),
            Block::Routed(r) => r.router.visit(&mut v),
            Block::Head(Head::Linear(m)) => m.visit(&mut v),
            _ => {}
        }
    }
    v.1
}

/// Every step recorded in parts is the ordinary one from the same state, to
/// 1e-3, while both pick the same experts. Where the router's last two are a
/// tie, the 5e-5 between the two steps' kernels may tip it: one expert for
/// another in one layer, 2.8e-2 on that step's logits. That is told from a
/// wrong step by what ran: at the first layer whose picks differ it is one
/// expert, and few steps have such a layer.
fn same_step_by_step(g: &Graph, uses: &dyn Fn() -> Vec<Vec<u64>>, prompt: &[u32], ids: &[u32], dev: &burn::tensor::Device, what: &str) {
    let mut ran = Vec::new();
    let each = steps_apart(g, prompt, ids, dev, &mut || {
        ran.push(uses().iter().map(|l| (0..l.len()).filter(|&e| l[e] > 0).collect::<Vec<_>>()).collect::<Vec<_>>());
    });
    // The seeding, then a recorded and an ordinary step for each token.
    let (mut same, mut tipped) = (0f32, Vec::new());
    for (i, d) in each.iter().enumerate() {
        let (parts, ordinary) = (&ran[1 + 2 * i], &ran[2 + 2 * i]);
        match parts.iter().zip(ordinary).position(|(a, b)| a != b) {
            None => same = same.max(*d),
            Some(l) => {
                let only = |a: &[usize], b: &[usize]| a.iter().copied().filter(|e| !b.contains(e)).collect::<Vec<_>>();
                let (a, b) = (only(&parts[l], &ordinary[l]), only(&ordinary[l], &parts[l]));
                assert!(a.len() == 1 && b.len() == 1, "{what}: step {i}, layer {l}: {a:?} for {b:?} is no tie");
                tipped.push(format!("step {i} layer {l} {} for {}: {d:.1e}", a[0], b[0]));
                assert!(*d < 1e-1, "{what}: {tipped:?}");
            }
        }
    }
    eprintln!("{what}: within {same:.1e}, ties {tipped:?}");
    assert!(ran[1..].iter().all(|r| r.iter().any(|l| !l.is_empty())), "what ran is counted");
    assert!(same < 1e-3, "{what}: {each:?}");
    assert!(tipped.len() * 10 <= ids.len(), "{what}: {tipped:?}");
}

/// The relative difference of every step's logits, recorded in parts against
/// ordinary, over `ids` after `prompt`, each step from the ordinary step's
/// state: one step's tie does not reach the next.
fn parts_step_by_step(g: &Graph, prompt: &[u32], ids: &[u32], dev: &burn::tensor::Device) -> Vec<f32> {
    steps_apart(g, prompt, ids, dev, &mut || ())
}

/// [`parts_step_by_step`], `after` called once the prompt has run and after
/// every step, the recorded one before the ordinary.
fn steps_apart(g: &Graph, prompt: &[u32], ids: &[u32], dev: &burn::tensor::Device, after: &mut dyn FnMut()) -> Vec<f32> {
    use burn::tensor::{Int, Tensor, TensorData};
    use mummu::capture::StaticDecode as _;
    use mummu::models::CausalLm as _;
    let int = mummu::backend::int_dtype(dev);
    let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    let mut cache = g.new_cache();
    let _ = g.forward(prompt, 0, &mut cache, dev).into_data();
    let mut st = g.static_state(1, 256, dev);
    after();
    (0..ids.len())
        .map(|i| {
            g.seed_static(&mut st, 0, &cache);
            let t = Tensor::<2, Int>::from_data(TensorData::new(vec![i32::try_from(ids[i]).unwrap()], [1, 1]), (dev, int));
            let p = Tensor::<1, Int>::from_data(TensorData::new(vec![i32::try_from(prompt.len() + i).unwrap()], [1]), (dev, int));
            let parts = host(g.forward_static(&t, &p, &mut st, 256));
            after();
            let want = host(g.forward(&[ids[i]], prompt.len() + i, &mut cache, dev));
            after();
            apart(&[want], &[parts])
        })
        .collect()
}

/// The largest relative difference of a step's logits, recorded in parts
/// against ordinary, over `ids` after `prompt`. Both start from one prefill
/// (which arm a prompt's products run is raced, so two prefills need not
/// agree to the bit), and the ordinary logits; once with all ordinary steps first, once in turns.
fn parts_from_ordinary(g: &Graph, prompt: &[u32], ids: &[u32], dev: &burn::tensor::Device) -> (f32, Vec<Vec<f32>>) {
    use burn::tensor::{Int, Tensor, TensorData};
    use mummu::capture::StaticDecode as _;
    use mummu::models::CausalLm as _;
    let int = mummu::backend::int_dtype(dev);
    let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
    let mut worst = 0f32;
    let mut before: Option<Vec<Vec<f32>>> = None;
    for in_turns in [false, true] {
        let mut cache = g.new_cache();
        let _ = g.forward(prompt, 0, &mut cache, dev).into_data();
        let mut st = g.static_state(1, 256, dev);
        g.seed_static(&mut st, 0, &cache);
        let mut ordinary = |i: usize| host(g.forward(&[ids[i]], prompt.len() + i, &mut cache, dev));
        let mut parts = |i: usize| {
            let t = Tensor::<2, Int>::from_data(TensorData::new(vec![i32::try_from(ids[i]).unwrap()], [1, 1]), (dev, int));
            let p = Tensor::<1, Int>::from_data(TensorData::new(vec![i32::try_from(prompt.len() + i).unwrap()], [1]), (dev, int));
            host(g.forward_static(&t, &p, &mut st, 256))
        };
        let n = 0..ids.len();
        let (want, got): (Vec<_>, Vec<_>) = if in_turns {
            n.map(|i| (ordinary(i), parts(i))).unzip()
        } else {
            (n.clone().map(&mut ordinary).collect(), n.map(&mut parts).collect())
        };
        let far = apart(&want, &got);
        eprintln!("each step's distance, in turns {in_turns}: at most {far:.1e}; ordinary against the ordinary before: {:.1e}", before.as_ref().map_or(0.0, |b| apart(b, &want)));
        worst = worst.max(far);
        before = Some(want);
    }
    (worst, before.expect("two rounds"))
}

/// The largest relative difference of two runs' logits at a step.
fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |worst, (a, b)| {
        assert_eq!(a.len(), b.len());
        let (n, d) = a.iter().zip(b).fold((0f32, 0f32), |(n, d), (x, y)| (n + (x - y) * (x - y), d + x * x));
        if n.is_finite() { worst.max((n / d).sqrt()) } else { f32::INFINITY }
    })
}

/// `n` greedy tokens by the ordinary step, and how sure it was of each.
fn ordinary(g: &Graph, prompt: &[u32], n: usize, dev: &burn::tensor::Device) -> (Vec<u32>, Vec<f32>) {
    use mummu::models::CausalLm as _;
    let mut cache = g.new_cache();
    let (mut ids, mut margin) = (Vec::new(), Vec::new());
    let mut row = g.forward(prompt, 0, &mut cache, dev);
    for i in 0..n {
        let v = row.into_data().convert::<f32>().try_to_vec::<f32>().expect("logits");
        let mut best = [(f32::MIN, 0u32); 2];
        for (id, &x) in (0u32..).zip(&v) {
            if x > best[0].0 {
                best = [(x, id), best[0]];
            } else if x > best[1].0 {
                best[1] = (x, id);
            }
        }
        ids.push(best[0].1);
        margin.push(best[0].0 - best[1].0);
        row = g.forward(&[best[0].1], prompt.len() + i, &mut cache, dev);
    }
    (ids, margin)
}

/// Another summation order may tip a tie, nothing else.
fn same_but_for_ties(got: &[u32], want: &[u32], margin: &[f32], what: &str) {
    assert!(!got.is_empty(), "{what}: nothing");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        assert!(margin[i] < 0.05, "{what}: token {i} is {} instead of {}, by a margin of {}", got[i], want[i], margin[i]);
    }
}

fn reuse_equals_fresh(path: &str) {
    let dev = mummu::backend::cuda_device();
    let ob = mummu::onboard::onboard_gguf(std::path::Path::new(path), &dev, mummu::onboard::Options::default()).expect("load");
    let g = Box::new(ob.graph);
    g.static_on.store(true, Ordering::Relaxed);
    let short: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    let long: Vec<u32> = (0..300).map(|i| 2000 + (i * 13) % 5000).collect();

    // Settle the prefill's timing races first: the call that races a shape
    // answers with the reference arm, later calls with the winner, and the
    // two sum in another order. Then move the model for a fresh session.
    for _ in 0..2 {
        let _ = greedy(&g, &short, 4, &dev);
        let _ = greedy(&g, &long, 4, &dev);
    }
    let g = Box::new(*g);

    let short_fresh = greedy(&g, &short, 48, &dev);
    // The long request leaves keys past the short prompt in the parked state.
    let long_reused = greedy(&g, &long, 32, &dev);
    let short_reused = greedy(&g, &short, 48, &dev);
    assert_eq!(short_reused, short_fresh, "a reused session decodes what a fresh one does");

    // Requests that fit the recorded graph replay it as it is: nothing is
    // recorded or grown in between, so it sees the new request only if the
    // state was written into the buffers it recorded.
    let others: Vec<Vec<u32>> = (1..4).map(|k| (0..12 + k).map(|i| 3000 * k + i * 11).collect()).collect();
    let reused: Vec<Vec<u32>> = others.iter().map(|p| greedy(&g, p, 24, &dev)).collect();

    // Moving the model invalidates its parked session: a fresh one.
    let g2 = Box::new(*g);
    let long_fresh = greedy(&g2, &long, 32, &dev);
    assert_eq!(long_reused, long_fresh, "reuse after another prompt decodes what a fresh session does");
    let mut g = g2;
    for (p, reused) in others.iter().zip(&reused) {
        g = Box::new(*g);
        assert_eq!(*reused, greedy(&g, p, 24, &dev), "a replayed graph reads the new request's state");
    }
}

/// TEMPORARY: exchanges in one process, with the test's check after each, then many alone.
#[test]
#[ignore = "diagnosis"]
fn zz_exchange_loop() {
    let path = std::env::var("MUMMU_OLMOE_GGUF").expect("set MUMMU_OLMOE_GGUF");
    let dev = mummu::backend::cuda_device();
    let mut g = mummu::onboard::onboard_gguf(std::path::Path::new(&path), &dev, mummu::onboard::Options::default()).expect("load").graph;
    let prompt: Vec<u32> = (0..12).map(|i| 1000 + i * 7).collect();
    let ids = ordinary(&g, &prompt, 40, &dev).0;
    mummu::onboard::place::limit(&mut g, 3 << 30);
    let _ = mummu::onboard::place::after_request(&mut g);
    let pool = g.nodes.iter().find_map(|n| if let mummu::onboard::ir::Block::Routed(r) = &n.block { Some(std::sync::Arc::clone(&r.pool)) } else { None }).expect("OLMoE routes");
    let lay = |l: usize| {
        let on: Vec<u16> = (0..64u16).filter(|e| (usize::from(*e) + l) % 3 > l % 2).collect();
        pool.set_resident(l, if l % 5 == 4 { &[] } else { &on }, &dev).expect("room for part of a layer");
    };
    (0..pool.num_layers()).for_each(lay);
    for l in 0..pool.num_layers() {
        for e in 0..64 {
            pool.home(l, e).kquant_sites().expect("native").iter().for_each(|s| s.set_mode(mummu::nn::kquant::F32));
        }
    }
    let mut seed = 7u32;
    let (mut failed, mut wrong) = (0, 0);
    for n in 0..440 {
        let l = if n < 40 { 0 } else { [0, 1, 2, 3, 5][n % 5] };
        let on = pool.bank(l).expect("partly resident").experts();
        let mut all: Vec<u16> = (0..64).collect();
        for i in (1..64usize).rev() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            all.swap(i, (seed >> 8) as usize % (i + 1));
        }
        let mut other = all[..on.len()].to_vec();
        other.sort_unstable();
        if pool.exchange(l, &other).is_none() {
            failed += 1;
            eprintln!("LOOP {n} row {l}: exchange refused, bank there: {}", pool.bank(l).is_some());
            lay(l);
        }
        if n < 40 || n % 80 == 79 {
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| same_step_by_step(&g, &|| pool.take_uses().0, &prompt, &ids, &dev, &format!("LOOP {n}")))).is_ok();
            wrong += usize::from(!ok);
        }
    }
    eprintln!("LOOP end: {failed} exchanges refused, {wrong} checks failed");
    assert!(failed + wrong == 0);
}
