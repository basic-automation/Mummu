//! The plain forward: a graph's nodes one after the other through the
//! blocks' own functions, with none of what the runner and the pools do for
//! speed (moved values, fused sums, grouped or placed experts, pieces of a
//! prompt). What the hand-written forwards of the first model files were kept
//! for, now one for every combination of blocks.

use burn::nn::Linear;
use burn::tensor::{Device, Int, Tensor, TensorData, activation};

use super::ir::{AttnKind, Block, Graph, Head};
use super::run::{GraphCache, NodeState, PleState};
use crate::models::CausalLm;
use crate::nn::{ExpertWeights, PositionTables, band_mask, both_ways_mask, causal_mask};

/// A graph, run the plain way.
pub struct Reference<'a>(pub &'a Graph);

/// `down(act(gate x) · up x)`, each projection on its own.
fn swiglu(w: &ExpertWeights, x: Tensor<2>) -> Tensor<2> {
    let mul = |p: &burn::module::Param<Tensor<2>>, x: Tensor<2>| crate::nn::linear2(&Linear { weight: p.clone(), bias: None }, x);
    let gate = w.act.apply(mul(&w.gate, x.clone()));
    let up = mul(&w.up, x);
    mul(&w.down, gate.mul(up))
}

impl CausalLm for Reference<'_> {
    type Cache = GraphCache;

    fn new_cache(&self) -> GraphCache {
        self.0.fresh_cache()
    }

    fn is_eos(&self, id: u32) -> bool {
        self.0.eos.contains(&id)
    }

    fn forward(&self, ids: &[u32], past: usize, cache: &mut GraphCache, device: &Device) -> Tensor<2> {
        self.walk(ids, None, past, cache, device, &[]).expect("a language model ends in a head")
    }
}

impl Reference<'_> {
    /// An encoder's hidden states for `ids`, or for `frames`.
    pub fn encode(&self, ids: &[u32], frames: Option<Tensor<3>>, device: &Device) -> Tensor<3> {
        self.walk(ids, frames, 0, &mut self.0.fresh_cache(), device, &[]).expect_err("an encoder has no head")
    }

    /// Every position's logits with LoRA deltas beside the named `Linear`
    /// nodes: `(node, lora_A [r, in], lora_B [out, r], scaling)` adds
    /// `scaling · (x·Aᵀ)·Bᵀ` to that node's output. The fine-tune loop's
    /// forward ([`super::finetune`]): on an autodiff device the gradient
    /// reaches A and B; the base weights are only read. A delta naming a
    /// node that is not `Linear` never applies — targets are checked
    /// against [`super::finetune::linear_targets`] before training.
    pub fn forward_deltas(&self, ids: &[u32], cache: &mut GraphCache, device: &Device, deltas: &[(usize, Tensor<2>, Tensor<2>, f32)]) -> Tensor<2> {
        let _rows = crate::models::AllRows::enter();
        self.walk(ids, None, 0, cache, device, deltas).expect("a language model ends in a head")
    }

    #[allow(clippy::too_many_lines)]
    fn walk(
        &self,
        ids: &[u32],
        frames: Option<Tensor<3>>,
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        deltas: &[(usize, Tensor<2>, Tensor<2>, f32)],
    ) -> Result<Tensor<2>, Tensor<3>> {
        let g = self.0;
        let t = ids.len();
        let positions = |t: usize| {
            let at: Vec<i32> = (past..past + t).map(|i| i32::try_from(i).unwrap()).collect();
            Tensor::<1, Int>::from_data(TensorData::new(at, [t]), (device, crate::backend::int_dtype(device)))
        };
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
        for (node, n) in g.nodes.iter().enumerate() {
            let x = |k: usize| slots[n.inputs[k]].clone().expect("written before it is read");
            let y = match &n.block {
                Block::Embed(e) => {
                    let ids: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).unwrap()).collect();
                    let ids = Tensor::<1, Int>::from_data(TensorData::new(ids, [t]), (device, crate::backend::int_dtype(device)));
                    crate::nn::kquant::embed(e, ids.reshape([1, t]))
                }
                Block::Features => frames.clone().expect("a stem reads frames"),
                Block::Conv { layer: c, .. } => {
                    let spec = c.spec();
                    let o = burn::tensor::ops::ConvOptions::new([spec.stride], [spec.pads().0], [spec.dilation], spec.groups);
                    burn::tensor::module::conv1d(x(0), c.weight(), c.bias(), o)
                }
                Block::Act(a) => a.apply(x(0)),
                Block::Linear(l) => {
                    let input = x(0);
                    let y = crate::nn::linear(l.inner(), input.clone());
                    match deltas.iter().find(|(at, ..)| *at == node) {
                        Some((_, a, b, scaling)) => {
                            let delta = crate::nn::linear::project(crate::nn::linear::project(flat(input), a.clone().transpose()), b.clone().transpose());
                            y.add(row(delta).mul_scalar(*scaling))
                        }
                        None => y,
                    }
                }
                Block::Transpose => x(0).swap_dims(1, 2),
                Block::PosEmbed { pos, types } => {
                    let x = x(0);
                    let d = x.dims()[2];
                    let x = match pos {
                        Some(pos) => x.add(pos.weight.val().select(0, positions(t)).reshape([1, t, d])),
                        None => x,
                    };
                    match types {
                        Some(types) => x.add(types.weight.val().narrow(0, 0, 1).reshape([1, 1, d])),
                        None => x,
                    }
                }
                Block::PosSlice(pos) => {
                    let x = x(0);
                    let [_, t, d] = x.dims();
                    x.add(pos.weight.val().select(0, positions(t)).reshape([1, t, d]))
                }
                Block::RmsNorm(m) => m.forward(x(0)),
                Block::LayerNorm(m) => m.forward(x(0)),
                Block::Rotate { rot, inverse } => {
                    let c = rot.on(device);
                    if *inverse { c.inverse(x(0)) } else { c.forward(x(0)) }
                }
                Block::Attn { kind: AttnKind::Turned { .. }, .. } => panic!("the plain forward has no rotation given beside the rows"),
                Block::Attn { attn, shape, rope: None, kind, state, .. } => {
                    // Scores over the whole of what is seen, head by head.
                    let x = x(0);
                    let [_, t, _] = x.dims();
                    let mask = (*kind == AttnKind::Causal && t > 1).then(|| causal_mask(t, past, device));
                    let (k, v) = match kind {
                        AttnKind::Cross { memory } => {
                            let NodeState::Memory(Some(m)) = &cache.states[*memory] else { panic!("no memory") };
                            m.clone()
                        }
                        kind => {
                            let (mut k, v) = attn.project_kv(x.clone(), shape.num_kv_heads, shape.head_dim);
                            if let Some(norm) = &attn.k_norm {
                                let d = shape.head_dim;
                                let nkv = shape.num_kv_heads;
                                let kt = k.swap_dims(1, 2);
                                k = if norm.gamma.dims()[0] == d {
                                    norm.forward(kt.reshape([1, t * nkv, d])).reshape([1, t, nkv, d])
                                } else {
                                    norm.forward(kt.reshape([1, t, nkv * d])).reshape([1, t, nkv, d])
                                }
                                .swap_dims(1, 2);
                            }
                            if *kind == AttnKind::Causal {
                                let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!() };
                                let all = match kv.take() {
                                    Some(e) => {
                                        let (a, b) = e.dequantized();
                                        (Tensor::cat(vec![a, k], 2), Tensor::cat(vec![b, v], 2))
                                    }
                                    None => (k, v),
                                };
                                *kv = Some(crate::nn::KvEntry::plain(all.0.clone(), all.1.clone()));
                                all
                            } else {
                                (k, v)
                            }
                        }
                    };
                    let d = shape.head_dim;
                    let mut q = crate::nn::linear(&attn.q_proj, x).reshape([1, t, shape.num_heads, d]);
                    if let Some(norm) = &attn.q_norm {
                        let nh = shape.num_heads;
                        q = if norm.gamma.dims()[0] == d {
                            norm.forward(q.reshape([1, t * nh, d])).reshape([1, t, nh, d])
                        } else {
                            norm.forward(q.reshape([1, t, nh * d])).reshape([1, t, nh, d])
                        };
                    }
                    let each = shape.num_heads / shape.num_kv_heads;
                    #[allow(clippy::cast_precision_loss)]
                    let heads = (0..shape.num_heads).map(|h| {
                        let s = k.dims()[2];
                        let of = |all: &Tensor<4>| all.clone().narrow(1, h / each, 1).reshape([s, d]);
                        let mut scores = q.clone().narrow(2, h, 1).reshape([t, d]).matmul(of(&k).swap_dims(0, 1)).div_scalar((d as f32).sqrt());
                        if let Some(m) = &mask {
                            scores = scores.add(m.clone().reshape([t, s]));
                        }
                        activation::softmax(scores, 1).matmul(of(&v))
                    });
                    crate::nn::linear(&attn.o_proj, Tensor::cat(heads.collect(), 1).reshape([1, t, shape.num_heads * d]))
                }
                Block::LayerRows(r) => {
                    let x = x(0);
                    let [_, t, _] = x.dims();
                    let ids = Tensor::<1, Int>::from_data(TensorData::new(ids.iter().map(|&i| i32::try_from(i).unwrap()).collect::<Vec<_>>(), [t]), (device, crate::backend::int_dtype(device)));
                    let rows = r.table.weight.val().select(0, ids).mul_scalar(r.scale);
                    let y = crate::nn::linear(&r.proj, x);
                    let (w, d) = (y.dims()[2], r.norm.gamma.dims()[0]);
                    r.norm.forward(y.reshape([t, w / d, d])).reshape([1, t, w]).add(rows.reshape([1, t, w]))
                }
                Block::LayerInput(l) => {
                    let gate = l.act.apply(crate::nn::linear(&l.down, x(0)));
                    let d = gate.dims()[2];
                    l.norm.forward(crate::nn::linear(&l.up, gate.mul(x(1).narrow(2, l.start, d))))
                }
                Block::Attn { attn, kind: AttnKind::Bidirectional, shape, rope: Some(rope), had, window, .. } => {
                    // Turned both ways, no cache: its window half its width
                    // either side where it has one (Gemma's embedding
                    // model), full and unmasked where it has none
                    // (nomic-bert).
                    let (cos, sin) = rope.tables(t, past, device);
                    let mask = window.map(|w| both_ways_mask(t, w, device));
                    let had = had.as_ref().map(|h| h.on(device));
                    attn.forward_folded(x(0), *shape, &PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: mask.as_ref(), causal_mask: false, window: None }, &mut None, had.as_ref())
                }
                Block::Attn { attn, kind: AttnKind::Borrowed, shape, rope: Some(rope), state, window, .. } => {
                    let (cos, sin) = rope.tables(t, past, device);
                    let q = rope.query_temp.map(|_| rope.query_tables(t, past, device));
                    let mask = band_mask(t, past, *window, device);
                    let NodeState::Kv(kv) = &cache.states[*state] else { unreachable!() };
                    attn.forward_borrowed(x(0), *shape, &PositionTables { cos: &cos, sin: &sin, qcos: q.as_ref().map(|q| &q.0), qsin: q.as_ref().map(|q| &q.1), mask: Some(&mask), causal_mask: false, window: None }, kv)
                }
                Block::Attn { attn, shape, rope: Some(rope), state, had, window, .. } => {
                    let (cos, sin) = rope.tables(t, past, device);
                    let q = rope.query_temp.map(|_| rope.query_tables(t, past, device));
                    let sparse = kept.take();
                    // A window is a mask over the whole cache here.
                    let causal = sparse.is_none() && window.is_none();
                    let mask = sparse.or_else(|| (t > 1 || window.is_some()).then(|| band_mask(t, past, *window, device)));
                    let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!() };
                    let had = had.as_ref().map(|h| h.on(device));
                    attn.forward_folded(x(0), *shape, &PositionTables { cos: &cos, sin: &sin, qcos: q.as_ref().map(|q| &q.0), qsin: q.as_ref().map(|q| &q.1), mask: mask.as_ref(), causal_mask: causal, window: None }, kv, had.as_ref())
                }
                Block::Delta { net, cfg, state, had } => {
                    let NodeState::Delta(d) = &mut cache.states[*state] else { unreachable!() };
                    net.forward(x(0), cfg, d, had.as_ref().map(|h| h.on(device)).as_ref())
                }
                Block::ShortConv { conv, kernel, state } => {
                    let NodeState::Conv(c) = &mut cache.states[*state] else { unreachable!() };
                    conv.forward(x(0), *kernel, c)
                }
                Block::Experts(p) => {
                    let h = flat(x(0));
                    let [n, width] = h.dims();
                    let all: Vec<f32> = h.clone().into_data().convert::<f32>().try_into_vec().unwrap();
                    let always = p.pool.always(p.layer);
                    let back = |v: Vec<f32>| Tensor::<2>::from_data(TensorData::new(v, [n, width]), (device, crate::backend::float_dtype(device)));
                    let mut y = {
                        let r = &p.routed;
                        let routing = match r.router() {
                            Some(own) => crate::nn::route_by(&own.gate, crate::nn::linear2(&own.linear, h.clone()), r.n_experts, r.top_k),
                            None => crate::nn::Routing::of(flat(x(1)), r.n_experts),
                        };
                        let mut sum = vec![0f32; all.len()];
                        for (e, (rows, weights)) in routing.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()) {
                            let at = |r: &i32| usize::try_from(*r).unwrap() * width;
                            let mine: Vec<f32> = rows.iter().flat_map(|r| all[at(r)..at(r) + width].iter().copied()).collect();
                            let out = p.pool.home(p.layer, e).run(&mine, rows.len(), width);
                            for ((r, w), out) in rows.iter().zip(weights).zip(out.chunks_exact(width)) {
                                sum[at(r)..at(r) + width].iter_mut().zip(out).for_each(|(s, o)| *s += w * o);
                            }
                        }
                        back(sum)
                    };
                    y = p.pool.with_plain(p.layer, &h, y);
                    for a in &always {
                        let mut out = swiglu(&a.weights, h.clone());
                        if let Some(gate) = &a.gate {
                            out = out.mul(activation::sigmoid(h.clone().matmul(gate.val().reshape([width, 1]))));
                        }
                        y = y.add(out);
                    }
                    row(y)
                }
                // Of every row, chosen on the host.
                Block::Route(r) => {
                    let h = flat(x(0));
                    let (n, k) = (h.dims()[0], r.top_k);
                    let e = h.dims()[1];
                    let h = flat(r.router.prepare(h.reshape([1, n, e])));
                    let routing = crate::nn::route_by(&r.router.gate, crate::nn::linear2(&r.router.linear, h), r.n_experts, k);
                    let mut rows = vec![(Vec::new(), Vec::new()); n];
                    for (e, (of, weights)) in routing.per_expert.iter().enumerate() {
                        for (row, w) in of.iter().zip(weights) {
                            let (ws, ids) = &mut rows[usize::try_from(*row).unwrap()];
                            ws.push(w * r.router.per_expert.as_ref().map_or(1.0, |per| per[e]));
                            ids.push(mummu_num::f32_from_usize(e));
                        }
                    }
                    let v: Vec<f32> = rows.into_iter().flat_map(|(w, ids)| [w, ids].concat()).collect();
                    row(Tensor::from_data(TensorData::new(v, [n, 2 * k]), (device, burn::tensor::DType::F32)))
                }
                Block::Mlp(m) => {
                    let h = x(0);
                    crate::nn::linear(&m.down_proj, m.act.apply(crate::nn::linear(&m.gate_proj, h.clone())).mul(crate::nn::linear(&m.up_proj, h)))
                }
                Block::Add => x(0).add(x(1)),
                Block::Scale(by) => x(0).mul_scalar(*by),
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
                Block::AltUpExpand(m) => m.expand(x(0)),
                Block::AltUpCollapse(m) => m.collapse(x(0)),
                Block::AltUpPredict(m) => m.predict(x(0)),
                Block::AltUpCorrect(m) => m.correct(x(0), x(1)),
                Block::Laurel(m) => m.forward(x(0)),
                Block::AltUpRows(m) => m.forward(x(0), x(1)),
                Block::Tap | Block::LogitSpan => x(0),
                Block::Head(head) => {
                    let last = crate::models::logit_rows(x(0), g.hidden);
                    let logits = match head {
                        Head::Linear(l) => crate::nn::linear2(l, last),
                        Head::Tied => {
                            let table = g.nodes.iter().find_map(|n| if let Block::Embed(e) = &n.block { Some(e) } else { None }).unwrap();
                            last.matmul(crate::nn::kquant::embed_table(&table.weight).swap_dims(0, 1))
                        }
                    };
                    return Ok(crate::nn::soft_cap(logits, g.logit_cap));
                }
                other => panic!("the plain forward has no {}", other.name()),
            };
            slots[n.output] = Some(y);
        }
        Err(slots[g.nodes.last().expect("a node").output].take().expect("written"))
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
