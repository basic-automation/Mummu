//! The plain forward: a graph's nodes one after the other through the
//! blocks' own functions, with none of what the runner and the pools do for
//! speed (moved values, fused sums, grouped or placed experts, pieces of a
//! prompt). What the hand-written forwards of the first model files were kept
//! for, now one for every combination of blocks.

use burn::nn::Linear;
use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use super::ir::{Block, Gate, Graph, Head};
use super::run::{GraphCache, NodeState, PleState};
use crate::models::CausalLm;
use crate::nn::{ExpertWeights, PositionTables, causal_mask, rope_tables};

/// A language-model graph, run the plain way.
pub struct Reference<'a>(pub &'a Graph);

/// `down(silu(gate x) · up x)`, each projection on its own.
fn swiglu(w: &ExpertWeights, x: Tensor<2>, had: Option<&crate::nn::hadamard::LayerHadamard>) -> Tensor<2> {
    use crate::nn::hadamard::Fold;
    let folded = |f: Fold, x: Tensor<2>| match had.filter(|h| h.folds.has(f)) {
        Some(h) => h.consts.forward(x),
        None => x,
    };
    let mul = |p: &burn::module::Param<Tensor<2>>, x: Tensor<2>| crate::nn::linear2(&Linear { weight: p.clone(), bias: None }, x);
    let gate = activation::silu(mul(&w.gate, folded(Fold::Gate, x.clone())));
    let up = mul(&w.up, folded(Fold::Up, x));
    mul(&w.down, folded(Fold::Down, gate.mul(up)))
}

impl CausalLm for Reference<'_> {
    type Cache = GraphCache;

    fn new_cache(&self) -> GraphCache {
        self.0.fresh_cache()
    }

    fn is_eos(&self, id: u32) -> bool {
        self.0.eos.contains(&id)
    }

    #[allow(clippy::too_many_lines)]
    fn forward(&self, ids: &[u32], past: usize, cache: &mut GraphCache, device: &Device) -> Tensor<2> {
        let g = self.0;
        let t = ids.len();
        let flat = |x: Tensor<3>| {
            let [b, t, d] = x.dims();
            x.reshape([b * t, d])
        };
        let row = |x: Tensor<2>| {
            let [n, d] = x.dims();
            x.reshape([1, n, d])
        };
        let mut slots: Vec<Option<Tensor<3>>> = vec![None; g.num_slots];
        let mut kept: Option<Tensor<4>> = None;
        for n in &g.nodes {
            let x = |k: usize| slots[n.inputs[k]].clone().expect("written before it is read");
            let y = match &n.block {
                Block::Embed(e) => {
                    let ids: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).unwrap()).collect();
                    let ids = Tensor::<1, Int>::from_data(TensorData::new(ids, [t]), (device, crate::backend::int_dtype(device)));
                    crate::nn::kquant::embed(e, ids.reshape([1, t]))
                }
                Block::RmsNorm(m) => m.forward(x(0)),
                Block::Rotate { rot, inverse } => {
                    let c = rot.on(device);
                    if *inverse { c.inverse(x(0)) } else { c.forward(x(0)) }
                }
                Block::Attn { attn, shape, rope, state, had, .. } => {
                    let rope = rope.expect("rotary attention");
                    let (cos, sin) = rope_tables(t, past, rope.dim, rope.theta, device);
                    let sparse = kept.take();
                    let causal = sparse.is_none();
                    let mask = sparse.or_else(|| (t > 1).then(|| causal_mask(t, past, device)));
                    let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!() };
                    let had = had.as_ref().map(|h| h.on(device));
                    attn.forward_folded(x(0), *shape, &PositionTables { cos: &cos, sin: &sin, mask: mask.as_ref(), causal_mask: causal }, kv, had.as_ref())
                }
                Block::Delta { net, cfg, state, had } => {
                    let NodeState::Delta(d) = &mut cache.states[*state] else { unreachable!() };
                    net.forward(x(0), cfg, d, had.as_ref().map(|h| h.on(device)).as_ref())
                }
                Block::ShortConv { conv, kernel, state } => {
                    let NodeState::Conv(c) = &mut cache.states[*state] else { unreachable!() };
                    conv.forward(x(0), *kernel, c)
                }
                Block::Ffn(p) => {
                    let whole = p.pool.whole_weights(p.layer).expect("a dense layer keeps its whole weights");
                    row(swiglu(&whole, flat(x(0)), p.pool.whole_folds(p.layer).as_ref()))
                }
                Block::Routed(r) => {
                    let h = flat(x(0));
                    let Gate::Softmax { norm_topk_prob } = r.route;
                    let routing = crate::nn::softmax_route(&r.router, h.clone(), r.n_experts, r.top_k, norm_topk_prob);
                    let width = h.dims()[1];
                    let all: Vec<f32> = h.clone().into_data().convert::<f32>().try_into_vec().unwrap();
                    let mut sum = vec![0f32; all.len()];
                    for (e, (rows, weights)) in routing.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()) {
                        let at = |r: &i32| usize::try_from(*r).unwrap() * width;
                        let mine: Vec<f32> = rows.iter().flat_map(|r| all[at(r)..at(r) + width].iter().copied()).collect();
                        let out = r.pool.home(r.layer, e).run(&mine, rows.len(), width);
                        for ((r, w), out) in rows.iter().zip(weights).zip(out.chunks_exact(width)) {
                            sum[at(r)..at(r) + width].iter_mut().zip(out).for_each(|(s, o)| *s += w * o);
                        }
                    }
                    let mut y = Tensor::<2>::from_data(TensorData::new(sum, [h.dims()[0], width]), (device, crate::backend::float_dtype(device)));
                    if let Some(whole) = r.pool.whole_weights(r.layer) {
                        let mut shared = swiglu(&whole, h.clone(), None);
                        if let Some(gate) = &r.shared_gate {
                            shared = shared.mul(activation::sigmoid(h.matmul(gate.val().reshape([width, 1]))));
                        }
                        y = y.add(shared);
                    }
                    row(y)
                }
                Block::Add => x(0).add(x(1)),
                Block::HcExpand { streams } => Tensor::cat(vec![x(0); *streams], 2),
                Block::HcMix(hc) => match hc.mix(x(0)) {
                    (mixed, Some(inject)) => Tensor::cat(vec![mixed, inject], 2),
                    (mixed, None) => mixed,
                },
                Block::Narrow { start, len } => x(0).narrow(2, *start, *len),
                Block::HcCombine { streams } => {
                    let mix = x(2);
                    let w = mix.dims()[2];
                    crate::nn::hyper::hc_combine(x(0), x(1), mix.narrow(2, w - streams, *streams), *streams)
                }
                Block::Indexer { indexer, state } => {
                    let NodeState::Index(s) = &mut cache.states[*state] else { unreachable!() };
                    let x = x(0);
                    kept = indexer.select(&x, past, s);
                    x
                }
                Block::Ple(p) => {
                    let NodeState::Ple(PleState { conv, history, seen }) = &mut cache.states[p.state] else { unreachable!() };
                    let rows = p.input.table.embed_tensor(&p.input.hash, history, ids, device).unwrap();
                    let y = p.block.forward(x(0), rows, conv.get_or_insert_with(|| p.block.new_state(1)));
                    p.input.hash.advance_history(history, ids);
                    *seen += t;
                    y
                }
                Block::Tap | Block::LogitSpan => x(0),
                Block::Head(head) => {
                    let last = crate::models::logit_rows(x(0), g.hidden);
                    return match head {
                        Head::Linear(l) => crate::nn::linear2(l, last),
                        Head::Tied => {
                            let table = g.nodes.iter().find_map(|n| if let Block::Embed(e) = &n.block { Some(e) } else { None }).unwrap();
                            last.matmul(crate::nn::kquant::embed_table(&table.weight).swap_dims(0, 1))
                        }
                    };
                }
                other => panic!("the plain forward has no {}", other.name()),
            };
            slots[n.output] = Some(y);
        }
        unreachable!("a language model ends in a head")
    }
}

/// Every toy's graph against the plain forward: a prompt, more of it, single
/// steps, and the greedy answer the speculative driver gives.
#[test]
fn every_toy_runs_as_the_plain_forward() {
    let _path = crate::flex::gdn::TOGGLE_LOCK.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    for t in super::toys::Toy::all() {
        eprintln!("{}", t.name);
        let g = t.endless().graph(&crate::backend::cpu_device());
        super::tests::parity(&Reference(&g), &g);
    }
}
