//! Static-shape decode for any graph: the runner's per-node state in fixed,
//! preallocated buffers, so a decode step can be captured once per bucket
//! and replayed ([`crate::capture`], [`crate::batch`]). The step is the same
//! node walk as the dynamic forward, and EVERY node has a static form:
//!
//! - attention KV: one [`StaticKv`] per device that holds attention nodes;
//! - device `DeltaNet`: a [`DeltaStatic`]; the fused host step: a
//!   [`DeltaHost`] (host memory: steppable, not capturable);
//! - short conv, PLE, cross-attention memory, QSA indexer: the dynamic
//!   state kept per slot, each slot's row run on its own (op by op: not
//!   capturable);
//! - stateless nodes (routed / native `MoE`, remote FFN shares, rotations,
//!   folds, sliced positions, …) run batched over the slots, reading
//!   positions from the step's own inputs.
//!
//! [`Graph::static_capturable`] says when a step touches nothing but device
//! tensors. Whether a model uses the static step is measured, not assumed:
//! [`tune`] times the captured step against the dynamic one on the model's
//! own greedy decode, requires identical tokens, and persists the verdict
//! per weights × machine; [`Graph::static_on`] carries it.

use std::sync::atomic::Ordering;

use burn::tensor::{Device, Int, Tensor};

use super::ir::{AttnKind, Block, Graph, Modality, StateKind};
use super::run::{Exec, NodeState, Until};
use crate::capture::{StaticDecode, StaticState};
use crate::nn::gdn::{DeltaHost, DeltaStatic};
use crate::nn::static_kv::{StaticKv, StaticKvConfig, StepInputs};

/// Where one graph state lives in a [`GraphStatic`].
#[derive(Debug, Clone, Copy)]
enum Idx {
    /// Layer `at` of KV store `store`.
    Kv { store: usize, at: usize },
    Delta(usize),
    Host(usize),
    /// A short conv's rolling window, entry `j` of [`GraphStatic::conv`].
    Conv(usize),
    /// Per-slot dynamic state, entry `j` of [`GraphStatic::per_slot`].
    PerSlot(usize),
}

/// The fixed-shape state of a graph's decode.
pub struct GraphStatic {
    kv: Vec<(Device, StaticKv)>,
    delta: Vec<DeltaStatic>,
    host: Vec<DeltaHost>,
    /// Short-conv windows, `[slots, d, K-1]` each, on the node's device:
    /// written in place, so the step stays capturable.
    conv: Vec<Tensor<3>>,
    /// `per_slot[j][slot]`.
    per_slot: Vec<Vec<NodeState>>,
    /// Kinds of `per_slot` entries (for fresh slots).
    per_slot_kind: Vec<StateKind>,
    /// Per graph state index.
    index: Vec<Idx>,
    shape: (usize, usize),
    /// The step recorded in parts, where the host has work in it.
    pub(super) kept: super::parts::Kept,
}

/// The per-step inputs of every KV store (built once per step).
pub(super) struct StaticSteps {
    pub(super) steps: Vec<StepInputs>,
}

impl GraphStatic {
    pub(super) fn kv_layer(&mut self, state: usize) -> (usize, &mut crate::nn::LayerKv) {
        let Idx::Kv { store, at } = self.index[state] else { unreachable!("a KV node's state is KV") };
        (store, self.kv[store].1.layer_mut(at))
    }

    pub(super) fn delta(&mut self, state: usize) -> Result<&mut DeltaStatic, &mut DeltaHost> {
        match self.index[state] {
            Idx::Delta(d) => Ok(&mut self.delta[d]),
            Idx::Host(h) => Err(&mut self.host[h]),
            _ => unreachable!("a DeltaNet node's state is DeltaNet"),
        }
    }

    /// `f` over every KV store and its device, in store order.
    pub(super) fn kv_stores_with<T>(&self, f: impl Fn(&Device, &StaticKv) -> T) -> Vec<T> {
        self.kv.iter().map(|(d, kv)| f(d, kv)).collect()
    }

    /// The rolling window of short-conv state `state`.
    pub(super) fn conv(&mut self, state: usize) -> &mut Tensor<3> {
        let Idx::Conv(c) = self.index[state] else { unreachable!("a short conv's state is a conv window") };
        &mut self.conv[c]
    }

    /// Slot `slot`'s dynamic state of graph state `state`.
    pub(super) fn slot_state(&mut self, state: usize, slot: usize) -> &mut NodeState {
        let Idx::PerSlot(j) = self.index[state] else { unreachable!("a per-slot node's state is per-slot") };
        &mut self.per_slot[j][slot]
    }

    /// The key bucket a step whose furthest slot is at `max_pos` attends.
    #[must_use]
    pub fn kv_bucket(&self, max_pos: usize) -> usize {
        self.kv.first().map_or(max_pos, |(_, kv)| kv.bucket_for(max_pos))
    }
}

fn snapshot_node(s: &NodeState) -> NodeState {
    match s {
        NodeState::Kv(kv) => NodeState::Kv(kv.clone()),
        NodeState::Conv(c) => NodeState::Conv(c.clone()),
        NodeState::Ple(p) => NodeState::Ple(p.clone()),
        NodeState::Memory(m) => NodeState::Memory(m.clone()),
        NodeState::Index(i) => NodeState::Index(i.clone()),
        NodeState::Delta(_) => unreachable!("DeltaNet state is never per-slot"),
    }
}

/// What [`GraphStatic::mark`] copies: everything that advances in place.
pub struct GraphMark {
    delta: Vec<(Tensor<3>, Tensor<4>)>,
    host: Vec<(Vec<f32>, Vec<f32>)>,
    conv: Vec<Tensor<3>>,
    per_slot: Vec<Vec<NodeState>>,
}

impl StaticState for GraphStatic {
    /// Copies of every recurrent state: a recurrence advances whenever the
    /// step runs, unlike the KV writes (assignments).
    type Mark = GraphMark;

    fn mark(&self) -> GraphMark {
        GraphMark {
            delta: self
                .delta
                .iter()
                .map(|d| (crate::nn::static_kv::copy_of(&d.conv), crate::nn::static_kv::copy_of(&d.state)))
                .collect(),
            host: self.host.iter().map(|h| (h.conv.clone(), h.state.clone())).collect(),
            conv: self.conv.iter().map(crate::nn::static_kv::copy_of).collect(),
            per_slot: self.per_slot.iter().map(|v| v.iter().map(snapshot_node).collect()).collect(),
        }
    }

    fn rewind(&mut self, mark: GraphMark) {
        for (d, (conv, state)) in self.delta.iter_mut().zip(mark.delta) {
            crate::nn::static_kv::overwrite(&mut d.conv, conv);
            crate::nn::static_kv::overwrite(&mut d.state, state);
        }
        for (h, (conv, state)) in self.host.iter_mut().zip(mark.host) {
            h.conv.copy_from_slice(&conv);
            h.state.copy_from_slice(&state);
        }
        for (c, m) in self.conv.iter_mut().zip(mark.conv) {
            crate::nn::static_kv::overwrite(c, m);
        }
        self.per_slot = mark.per_slot;
    }

    fn shape(&self) -> (usize, usize) {
        self.shape
    }

    fn resize(&mut self, slots: usize, max_ctx: usize) {
        self.kept.clear();
        let old = self.shape.0;
        for (_, kv) in &mut self.kv {
            kv.resize(slots, max_ctx);
        }
        self.shape = (slots, max_ctx.max(self.shape.1));
        if slots == old {
            return;
        }
        let kept = slots.min(old);
        for d in &mut self.delta {
            let [_, c, taps] = d.conv.dims();
            d.conv = Tensor::<3>::zeros([slots, c, taps], (&d.conv.device(), d.conv.dtype()))
                .slice_assign([0..kept, 0..c, 0..taps], d.conv.clone().narrow(0, 0, kept));
            let [_, h, k, v] = d.state.dims();
            d.state = Tensor::<4>::zeros([slots, h, k, v], (&d.state.device(), d.state.dtype()))
                .slice_assign([0..kept, 0..h, 0..k, 0..v], d.state.clone().narrow(0, 0, kept));
        }
        for h in &mut self.host {
            h.resize(slots);
        }
        for c in &mut self.conv {
            let [_, d, taps] = c.dims();
            *c = Tensor::<3>::zeros([slots, d, taps], (&c.device(), c.dtype()))
                .slice_assign([0..kept, 0..d, 0..taps], c.clone().narrow(0, 0, kept));
        }
        for (v, kind) in self.per_slot.iter_mut().zip(&self.per_slot_kind) {
            v.truncate(slots);
            v.resize_with(slots, || NodeState::fresh(*kind));
        }
    }

    fn move_slot(&mut self, from: usize, to: usize) {
        for (_, kv) in &mut self.kv {
            kv.move_slot(from, to);
        }
        for d in &mut self.delta {
            crate::nn::static_kv::move_row(&mut d.conv, from, to);
            crate::nn::static_kv::move_row(&mut d.state, from, to);
        }
        for h in &mut self.host {
            h.move_slot(from, to);
        }
        for c in &mut self.conv {
            crate::nn::static_kv::move_row(c, from, to);
        }
        for v in &mut self.per_slot {
            let s = snapshot_node(&v[from]);
            v[to] = s;
        }
    }
}

/// The device a node runs on.
fn node_device<'a>(n: &'a super::ir::Node, device: &'a Device) -> &'a Device {
    n.device.as_ref().unwrap_or(device)
}

/// Whether the fused host `DeltaNet` step serves `device`.
fn host_delta(device: &Device) -> bool {
    crate::flex::gdn::enabled() && crate::backend::is_flex(device)
}

impl Graph {
    /// The shared KV shape: every causal attention node must agree on heads
    /// and `RoPE` (one [`StaticKvConfig`] per store). `None` when they
    /// disagree; `Some(None)` when there is no attention.
    fn static_kv_shape(&self) -> Option<Option<(usize, usize, usize, f32)>> {
        let mut shape = None;
        for n in &self.nodes {
            if let Block::Attn { kind: AttnKind::Causal, shape: s, rope: Some(r), .. } = &n.block {
                let this = (s.num_kv_heads, s.head_dim, r.dim, r.theta);
                match shape {
                    None => shape = Some(this),
                    Some(prev) if prev != this => return None,
                    Some(_) => {}
                }
            }
        }
        Some(shape)
    }

    /// Per KV store: its device and the graph states (layers) it holds.
    fn kv_stores(&self, device: &Device) -> Vec<(Device, Vec<usize>)> {
        let mut stores: Vec<(Device, Vec<usize>)> = Vec::new();
        for n in &self.nodes {
            if let Block::Attn { kind: AttnKind::Causal, state, rope: Some(_), .. } = &n.block {
                let d = node_device(n, device).clone();
                match stores.iter_mut().find(|(sd, _)| *sd == d) {
                    Some((_, v)) => v.push(*state),
                    None => stores.push((d, vec![*state])),
                }
            }
        }
        stores
    }

    /// The device of the node owning state `state`.
    fn state_device(&self, state: usize, device: &Device) -> Device {
        self.nodes
            .iter()
            .find(|n| n.block.state().is_some_and(|(s, _)| s == state))
            .map_or_else(|| device.clone(), |n| node_device(n, device).clone())
    }

    /// Does this graph have a static form on `device`? Every node does; a
    /// graph does when it decodes token ids (a causal LM fed features has
    /// no token step) and its attention shares one KV shape.
    #[must_use]
    pub fn static_form_ok(&self, _device: &Device) -> bool {
        self.modality == Modality::CausalLm
            && !crate::nn::refarith::enabled()
            && self.static_kv_shape().is_some()
            && !self.nodes.iter().any(|n| matches!(n.block, Block::Features))
    }

    /// [`Self::static_form_ok`] and the auto verdict ([`Self::static_on`]).
    #[must_use]
    pub fn static_ok(&self, device: &Device) -> bool {
        self.static_on.load(Ordering::Relaxed) && self.static_form_ok(device)
    }

    /// Whether the static step touches nothing but tensors on `device`
    /// (capturable): one device, no host state, no per-slot or host-routed
    /// node.
    #[must_use]
    pub fn static_capturable(&self, device: &Device) -> bool {
        self.static_form_ok(device)
            && self.nodes.iter().all(|n| self.recordable(n, device))
            && self.state.iter().all(|k| super::parts::state_records(*k))
    }

    /// Whether node `n`'s static form touches nothing but tensors on
    /// `device`.
    pub(super) fn recordable(&self, n: &super::ir::Node, device: &Device) -> bool {
        node_device(n, device) == device
            && !matches!(n.block, Block::Attn { kind: AttnKind::Causal, rope: None, .. } | Block::Attn { kind: AttnKind::Cross { .. }, .. })
            && n.block.state().is_none_or(|(_, k)| super::parts::state_records(k) && !(k == StateKind::Delta && host_delta(device)))
            && match &n.block {
                Block::Embed(e) => e.weight.val().device() == *device,
                Block::Routed(r) => r.pool.routes_on_device(r.layer, device) && (r.shared_gate.is_none() || r.pool.has_whole(r.layer)),
                Block::PosSlice(_) | Block::Expand { .. } => false,
                Block::Ffn(p) => p.pool.keep_fraction() >= 1.0 && p.pool.has_whole(p.layer) && !p.pool.has_far(p.layer),
                _ => true,
            }
    }

    /// Whether a one-sequence step reads its logits through the bounded
    /// host head.
    #[must_use]
    pub fn static_bounded_head(&self) -> bool {
        crate::flex::head::enabled()
            && self.nodes.iter().any(|n| matches!(&n.block, Block::Head(super::ir::Head::Linear(l)) if crate::backend::is_flex(&l.weight.val().device())))
    }

    fn kv_config(&self, slots: usize, max_ctx: usize, layers: usize) -> Option<StaticKvConfig> {
        let (kv_heads, head_dim, rope_dim, rope_theta) = self.static_kv_shape()??;
        Some(StaticKvConfig { slots, max_ctx, layers, kv_heads, head_dim, rope_dim, rope_theta })
    }

    /// Per graph state: a short conv's `(d, K-1)` window, `(0, 0)` else.
    fn conv_dims(&self) -> Vec<(usize, usize)> {
        let mut out = vec![(0, 0); self.state.len()];
        for n in &self.nodes {
            if let Block::ShortConv { conv, kernel, state } = &n.block {
                out[*state] = (conv.conv.weight.val().dims()[0], kernel - 1);
            }
        }
        out
    }

    fn delta_dims(&self) -> Vec<([usize; 2], [usize; 3])> {
        let mut out = vec![([0; 2], [0; 3]); self.state.len()];
        for n in &self.nodes {
            if let Block::Delta { cfg, state, .. } = &n.block {
                out[*state] = ([cfg.conv_dim(), cfg.conv_kernel - 1], [cfg.n_v_heads, cfg.d_state, cfg.d_state]);
            }
        }
        out
    }

    /// Bytes [`Self::new_static`] allocates on `device` (a split graph's
    /// state is on several devices; asked for each, they add up).
    #[must_use]
    pub fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64 {
        let kv: u64 = self
            .kv_stores(device)
            .iter()
            .filter(|(d, _)| d == device)
            .filter_map(|(d, layers)| Some(StaticKv::bytes(self.kv_config(slots, max_ctx, layers.len())?, d)))
            .sum();
        let dims = self.delta_dims();
        let delta: u64 = self
            .state
            .iter()
            .enumerate()
            .filter(|(i, k)| **k == StateKind::Delta && self.state_device(*i, device) == *device)
            .map(|(i, _)| {
                let ([c, t], [h, k, v]) = dims[i];
                let width = if host_delta(device) { 4 } else { crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64 };
                (slots * (c * t + h * k * v)) as u64 * width
            })
            .sum();
        let cdims = self.conv_dims();
        let conv: u64 = self
            .state
            .iter()
            .enumerate()
            .filter(|(i, k)| **k == StateKind::Conv && self.state_device(*i, device) == *device)
            .map(|(i, _)| {
                let (d, t) = cdims[i];
                (slots * d * t) as u64 * crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64
            })
            .sum();
        kv + delta + conv
    }

    /// A zeroed static state for `slots` sequences of `max_ctx` positions.
    #[must_use]
    pub fn new_static(&self, slots: usize, max_ctx: usize, device: &Device) -> GraphStatic {
        let stores = self.kv_stores(device);
        let mut index = vec![Idx::PerSlot(usize::MAX); self.state.len()];
        let mut kv = Vec::new();
        for (si, (d, layers)) in stores.into_iter().enumerate() {
            for (at, &s) in layers.iter().enumerate() {
                index[s] = Idx::Kv { store: si, at };
            }
            let cfg = self.kv_config(slots, max_ctx, layers.len()).expect("static_form_ok: one KV shape");
            kv.push((d.clone(), StaticKv::new(cfg, &d)));
        }
        let dims = self.delta_dims();
        let cdims = self.conv_dims();
        let (mut delta, mut host, mut conv, mut per_slot, mut per_slot_kind) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, k) in self.state.iter().enumerate() {
            match k {
                StateKind::Kv if matches!(index[i], Idx::Kv { .. }) => {}
                StateKind::Delta => {
                    let dev = self.state_device(i, device);
                    if host_delta(&dev) {
                        let net = self
                            .nodes
                            .iter()
                            .find_map(|n| match &n.block {
                                Block::Delta { net, cfg, state, .. } if *state == i => Some(std::sync::Arc::new(net.fused_middle(cfg))),
                                _ => None,
                            })
                            .expect("a DeltaNet state has its node");
                        index[i] = Idx::Host(host.len());
                        host.push(DeltaHost::new(net, slots));
                    } else {
                        let ([c, t], [h, kk, v]) = dims[i];
                        let dtype = crate::backend::float_dtype(&dev);
                        index[i] = Idx::Delta(delta.len());
                        delta.push(DeltaStatic {
                            conv: Tensor::<3>::zeros([slots, c, t], (&dev, dtype)),
                            state: Tensor::<4>::zeros([slots, h, kk, v], (&dev, dtype)),
                        });
                    }
                }
                StateKind::Conv => {
                    let dev = self.state_device(i, device);
                    let (d, t) = cdims[i];
                    index[i] = Idx::Conv(conv.len());
                    conv.push(Tensor::<3>::zeros([slots, d, t], (&dev, crate::backend::float_dtype(&dev))));
                }
                kind => {
                    index[i] = Idx::PerSlot(per_slot.len());
                    per_slot.push((0..slots).map(|_| NodeState::fresh(*kind)).collect());
                    per_slot_kind.push(*kind);
                }
            }
        }
        GraphStatic { kv, delta, host, conv, per_slot, per_slot_kind, index, shape: (slots, max_ctx), kept: super::parts::Kept::default() }
    }

    /// One static decode step for the state's first `k` slots (see
    /// [`StaticDecode::forward_static`]): the same node walk as the
    /// dynamic forward.
    pub fn step_static(
        &self,
        tokens: &Tensor<2, Int>,
        positions: &Tensor<1, Int>,
        st: &mut GraphStatic,
        len: usize,
    ) -> Tensor<2> {
        assert_eq!(tokens.dims()[1], 1, "forward_static: one token per slot");
        if let Some(y) = super::parts::step(self, tokens, positions, st, len) {
            return y;
        }
        let steps = StaticSteps {
            steps: st
                .kv
                .iter()
                .map(|(d, kv)| {
                    let p = if positions.device() == *d { positions.clone() } else { positions.clone().to_device(d) };
                    kv.step_inputs(&p, len)
                })
                .collect(),
        };
        let device = tokens.device();
        let mut cx = Exec::Static { tokens, positions, steps: &steps, st, sparse: None };
        self.walk(&mut cx, &device, &Until::Logits).expect("a causal-LM graph ends in a Head")
    }

    /// Copy a prefilled dynamic state into `slot` of the static one.
    ///
    /// # Panics
    /// A KV entry that was never prefilled, or a `DeltaNet` state without
    /// any prefilled form.
    pub fn seed_static_states(&self, st: &mut GraphStatic, slot: usize, states: &[NodeState]) {
        let host_vec = |t: &Tensor<3>| -> Vec<f32> { t.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("state reads back") };
        let host_vec4 = |t: &Tensor<4>| -> Vec<f32> { t.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("state reads back") };
        for (i, s) in states.iter().enumerate() {
            match (st.index[i], s) {
                (Idx::Kv { store, at }, NodeState::Kv(kv)) => {
                    let (k, v) = kv.as_ref().expect("seed_static: a prefilled cache");
                    st.kv[store].1.seed(at, slot, k.clone(), v.clone());
                }
                (Idx::Host(h), NodeState::Delta(ds)) => {
                    let conv = ds.host_conv.clone().or_else(|| ds.conv.as_ref().map(host_vec));
                    let memory = ds.host_state.clone().or_else(|| ds.state.as_ref().map(host_vec4));
                    let (Some(conv), Some(memory)) = (conv, memory) else { panic!("seed_static: DeltaNet state {i} was never prefilled") };
                    st.host[h].seed(slot, &conv, &memory);
                }
                (Idx::Delta(d), NodeState::Delta(ds)) => {
                    let dst = &mut st.delta[d];
                    let dev = dst.conv.device();
                    let [_, c, t] = dst.conv.dims();
                    let [_, h, k, v] = dst.state.dims();
                    let conv = ds.conv.clone().or_else(|| {
                        ds.host_conv.as_ref().map(|hc| Tensor::<1>::from_data(burn::tensor::TensorData::new(hc.clone(), [c * t]), &dev).reshape([1, c, t]))
                    });
                    let state = ds.state.clone().or_else(|| {
                        ds.host_state.as_ref().map(|hs| Tensor::<1>::from_data(burn::tensor::TensorData::new(hs.clone(), [h * k * v]), &dev).reshape([1, h, k, v]))
                    });
                    let (Some(conv), Some(state)) = (conv, state) else { panic!("seed_static: DeltaNet state {i} was never prefilled") };
                    assert_eq!((conv.dims(), state.dims()), ([1, c, t], [1, h, k, v]), "one slot's DeltaNet state");
                    crate::nn::static_kv::overwrite_slot(&mut dst.conv, slot, conv);
                    crate::nn::static_kv::overwrite_slot(&mut dst.state, slot, state);
                }
                (Idx::Conv(c), NodeState::Conv(window)) => {
                    let dst = &mut st.conv[c];
                    let [_, d, t] = dst.dims();
                    let w = window.as_ref().expect("seed_static: a prefilled conv window").clone();
                    assert_eq!(w.dims(), [1, d, t], "one slot's window");
                    crate::nn::static_kv::overwrite_slot(dst, slot, w);
                }
                (Idx::PerSlot(j), s) => st.per_slot[j][slot] = snapshot_node(s),
                _ => unreachable!("static index matches the graph's state kinds"),
            }
        }
    }
}

impl StaticDecode for Graph {
    type State = GraphStatic;

    fn static_supported(&self, device: &Device) -> bool {
        self.static_ok(device)
    }
    /// The form allows capture AND auto kept the static step
    /// ([`Graph::static_on`]): the one-sequence driver honours the race.
    fn static_capturable(&self, device: &Device) -> bool {
        self.static_on.load(Ordering::Relaxed) && Graph::static_capturable(self, device)
    }
    fn static_in_parts(&self, device: &Device) -> bool {
        self.static_on.load(Ordering::Relaxed) && super::parts::applies(self, device)
    }
    fn static_bounded_head(&self) -> bool {
        Graph::static_bounded_head(self)
    }
    fn decode_session(&self) -> Option<&crate::capture::SessionSlot> {
        Some(&self.decode_session)
    }
    fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64 {
        Self::static_bytes(self, slots, max_ctx, device)
    }
    fn static_state(&self, slots: usize, max_ctx: usize, device: &Device) -> GraphStatic {
        self.new_static(slots, max_ctx, device)
    }
    fn trained_context(&self) -> Option<usize> {
        self.max_positions
    }
    fn forward_static(&self, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, st: &mut GraphStatic, len: usize) -> Tensor<2> {
        self.step_static(tokens, positions, st, len)
    }
    fn seed_static(&self, st: &mut GraphStatic, slot: usize, cache: &Self::Cache) {
        self.seed_static_states(st, slot, &cache.states);
    }
}

/// What [`tune`] measured.
#[derive(Debug, Clone)]
pub struct StaticVerdict {
    pub on: bool,
    /// Tokens/s dynamic, static (captured); `None` when cached.
    pub tok_s: Option<(f64, f64)>,
    pub cached: bool,
}

/// `routed`: the graph routes to experts, all of them on the device. What was
/// raced with some at home (or before their step could be recorded) is
/// another step.
fn verdict_key(id: &str, routed: bool) -> String {
    format!("onboard-static-v8-{id}-{}{}", if routed { "routed-" } else { "" }, crate::persist::machine_fingerprint())
}

/// Drop the cached static-step verdict for `id`, so the next [`tune`]
/// races again.
pub fn forget(id: &str) {
    crate::persist::remove(&verdict_key(id, false));
    crate::persist::remove(&verdict_key(id, true));
}

/// Does `g` route to experts? Then have the race of where it routes
/// ([`crate::nn::ExpertPool::run_routed_device`]) over: a step that still
/// times both arms reads back and cannot be recorded.
fn settle_routes(g: &Graph, prompt: &[u32], device: &Device) -> bool {
    use crate::models::CausalLm as _;
    let rows: Vec<_> = g.nodes.iter().filter_map(|n| if let Block::Routed(r) = &n.block { Some(r) } else { None }).collect();
    let open = || rows.iter().any(|r| r.pool.route_undecided() && r.pool.bank(r.layer).is_some_and(|b| b.whole()));
    if let Some(&id) = prompt.first().filter(|_| open()) {
        let mut cache = g.new_cache();
        let _ = g.forward(prompt, 0, &mut cache, device);
        for i in 0..64 {
            if !open() {
                break;
            }
            let _ = g.forward(&[id], prompt.len() + i, &mut cache, device).into_data();
        }
    }
    !rows.is_empty()
}

/// Decide the static step for `g`: time steady greedy decode both ways on
/// several continuations of `prompt` (marginal per-token cost between
/// `steps` and `8 * steps` tokens, warmed, 5..15 alternating pairs, each
/// over its own text, until one arm wins consistently; see [`Race`]), keep
/// static only when auto's quality judge passes it and it wins the race.
/// Cached per `id` × machine.
///
/// # Errors
/// A decode fails.
pub fn tune(g: &Graph, id: &str, prompt: &[u32], steps: usize, device: &Device) -> Result<StaticVerdict, String> {
    let routed = settle_routes(g, prompt, device);
    let key = verdict_key(id, routed && Graph::static_capturable(g, device));
    if let Some(v) = crate::persist::read(&key) {
        let on = v.trim() == "1";
        g.static_on.store(on, Ordering::Relaxed);
        return Ok(StaticVerdict { on, tok_s: None, cached: true });
    }
    g.static_on.store(true, Ordering::Relaxed);
    if !g.static_ok(device) {
        g.static_on.store(false, Ordering::Relaxed);
        crate::persist::write(&key, "0");
        return Ok(StaticVerdict { on: false, tok_s: None, cached: false });
    }
    // One greedy decode of `n` tokens in `mode`: the dynamic arm on the
    // ordinary graph runner, the captured one through the captured driver:
    // each is what a real request runs.
    let once = |prompt: &[u32], mode: crate::capture::StepMode, n: usize| -> Result<(Vec<u32>, f64), String> {
        let t = std::time::Instant::now();
        let ids = if mode == crate::capture::StepMode::Dynamic {
            let greedy = crate::decode::SamplerOptions::greedy();
            cubecl::future::block_on(crate::models::generate_constrained(
                g,
                prompt,
                n,
                &greedy,
                device,
                |_| std::ops::ControlFlow::Continue(()),
                None,
            ))?
            .ids
        } else if !Graph::static_capturable(g, device) {
            // Only the batcher steps such a graph statically.
            crate::capture::generate_batch_greedy(g, &[prompt], n, device, mode)?.pop().unwrap_or_default()
        } else {
            let greedy = crate::decode::SamplerOptions::greedy();
            let req = crate::capture::DecodeRequest { prompt_ids: prompt, max_tokens: n, opts: &greedy, device, mode };
            cubecl::future::block_on(crate::capture::generate(g, req, |_| std::ops::ControlFlow::Continue(()), None))?.ids
        };
        Ok((ids, t.elapsed().as_secs_f64()))
    };
    const MIN_PAIRS: usize = 5;
    const MAX_PAIRS: usize = 15;
    // What the race decodes: several different texts, one per pair. The
    // ordinary arm speculates, and how much that pays is a property of the
    // text: on one looping continuation LFM2.5 reads 540 tok/s ordinary
    // against 333 captured, while on five chat prompts it is 187-249
    // against 299-333 (examples/decode-race). One text decides for its own
    // luck, so each pair starts from a cut of the prompt (mid-sentence, any
    // LM goes on writing) continued by a draw of the model's own
    // (temperature 1, its own seed).
    let text = |seed: u64| -> Result<Vec<u32>, String> {
        let cut = [prompt.len(), prompt.len() * 2 / 3, prompt.len() / 2, prompt.len() / 3][seed as usize % 4].max(prompt.len().min(4));
        let draw = crate::decode::SamplerOptions { temperature: 1.0, seed, ..crate::decode::SamplerOptions::greedy() };
        let more = |_| std::ops::ControlFlow::Continue(());
        let cont = cubecl::future::block_on(crate::models::generate_constrained(g, &prompt[..cut], 2 * steps, &draw, device, more, None))?.ids;
        Ok(prompt[..cut].iter().copied().chain(cont).collect())
    };
    // Steady-state decode rate, measured the way `examples/decode-race`
    // does: the marginal cost per token between a `steps` run and an
    // `8 * steps` run, so prefill and the per-call recording of the
    // captured step (paid once per request, not per token) do not decide
    // the race. Each arm is warmed once first (JIT, autotune, allocator),
    // then the race below alternates them for 5..15 pairs and judges the
    // median of the pairs' ratios, so a transient stall on one rep cannot
    // flip the verdict.
    // The ordinary arm is the real request path (`generate_constrained`,
    // speculation included), the captured arm the bare static step: the
    // verdict is which of the two a real request should get.
    let marginal = |text: &[u32], mode: crate::capture::StepMode| -> Result<(Vec<u32>, f64), String> {
        let (_, short) = once(text, mode, steps)?;
        let (ids, long) = once(text, mode, 8 * steps)?;
        let extra = ids.len().saturating_sub(steps);
        // Noise larger than the extra tokens' cost leaves no marginal rate:
        // use the whole run's.
        let per = if extra > 0 && long > short { (long - short) / extra as f64 } else { long / ids.len().max(1) as f64 };
        Ok((ids, per))
    };
    // The arms alternate in pairs. After `MIN_PAIRS` (and every pair up
    // to `MAX_PAIRS`) the race stops once one arm wins it consistently:
    // the median ratio of the pairs' per-token times is beyond the noise
    // floor (the larger of `NOISE_FLOOR` and two standard errors of that
    // median) AND the arm won at least two thirds of the pairs. A race
    // that never resolves is a tie and goes to the faster median (the
    // user's rule: ties go to the faster arm); see `Race::captured_wins`.
    const NOISE_FLOOR: f64 = 0.01;
    let race = || -> Result<Race, String> {
        use crate::capture::StepMode::{Captured, Dynamic};
        let first = text(0)?;
        marginal(&first, Dynamic)?;
        marginal(&first, Captured)?;
        let (mut d, mut c) = (Vec::new(), Vec::new());
        let mut last = (first, Vec::new(), Vec::new());
        // A continuation the model ends early has too few tokens to time
        // and is passed over; a model that ends all of them has no decode
        // for the captured step to speed up, and keeps the ordinary one.
        for seed in 0..3 * MAX_PAIRS as u64 {
            let text = text(seed)?;
            let mut runs = [(Vec::new(), 0.0), (Vec::new(), 0.0)];
            // Alternate which arm goes first, so neither always runs on
            // the clocks/caches the other left behind.
            let order = if d.len() % 2 == 0 { [Dynamic, Captured] } else { [Captured, Dynamic] };
            for arm in order {
                let (ids, t) = marginal(&text, arm)?;
                if ids.len() < 4 * steps {
                    break;
                }
                eprintln!("[mummu] static tune rep: {} {:.1} tok/s over {} tokens", if arm == Dynamic { "ordinary" } else { "captured" }, 1.0 / t, ids.len());
                runs[usize::from(arm == Captured)] = (ids, t);
            }
            let [(d_ids, dt), (c_ids, ct)] = runs;
            if d_ids.is_empty() || c_ids.is_empty() {
                continue;
            }
            d.push(dt);
            c.push(ct);
            last = (text, d_ids, c_ids);
            if (d.len() >= MIN_PAIRS && Race::judge(&d, &c, NOISE_FLOOR).resolved) || d.len() >= MAX_PAIRS {
                break;
            }
        }
        let (text, d_ids, c_ids) = last;
        Ok(Race { text, d_ids, c_ids, ..Race::judge(&d, &c, NOISE_FLOOR) })
    };
    // A failed arm leaves the step off: the verdict was never measured.
    eprintln!("[mummu] static decode step: racing ordinary vs captured");
    let r = race().inspect_err(|_| g.static_on.store(false, Ordering::Relaxed))?;
    if r.pairs == 0 {
        eprintln!("[mummu] static decode step off: every sampled text ended early, nothing to time");
        // Not a verdict: nothing is cached, and the next load races again.
        g.static_on.store(false, Ordering::Relaxed);
        return Ok(StaticVerdict { on: false, tok_s: None, cached: false });
    }
    let (dyn_ids, dyn_t, st_ids, st_t) = (r.d_ids.clone(), r.d_med, r.c_ids.clone(), r.c_med);
    // Quality: the static step's teacher-forced logits over the ordinary
    // arm's own text, judged against the ordinary step's by auto's text
    // judge (KL + top-1 agreement) — as good or better, not bit-identical:
    // the static kernels sum in another order and may tip a near-tie.
    let distance = static_distance(g, &r.text, &dyn_ids, device).inspect_err(|_| g.static_on.store(false, Ordering::Relaxed))?;
    let on = distance <= 1.0 && r.captured_wins();
    g.static_on.store(on, Ordering::Relaxed);
    crate::persist::write(&key, if on { "1" } else { "0" });
    let rate = |t: f64| 1.0 / t;
    eprintln!(
        "[mummu] static decode step {}: ordinary {:.1} tok/s, captured {:.1} tok/s over {} texts (captured x{:.2}, won {}, noise {:.1}%, {}), judge distance {distance:.3} (<= 1 passes), same greedy tokens {}",
        if on { "on" } else { "off" },
        rate(dyn_t),
        rate(st_t),
        r.pairs,
        r.ratio,
        r.c_won,
        r.noise * 100.0,
        if r.resolved { "resolved" } else { "tie" },
        st_ids == dyn_ids
    );
    Ok(StaticVerdict { on, tok_s: Some((rate(dyn_t), rate(st_t))), cached: false })
}

/// The static-step speed race over alternating pairs of per-token times.
#[derive(Debug, Clone, Default)]
struct Race {
    /// The last pair's text and both arms' tokens after it.
    text: Vec<u32>,
    d_ids: Vec<u32>,
    c_ids: Vec<u32>,
    /// Median per-token seconds, ordinary and captured.
    d_med: f64,
    c_med: f64,
    pairs: usize,
    /// Pairs the captured arm was faster in.
    c_won: usize,
    /// Median of the pairs' `ordinary / captured` times: above 1 the
    /// captured step is faster. Paired, because the pairs' texts differ.
    ratio: f64,
    /// Relative noise: max(floor, two standard errors of the median
    /// ratio, from the pairs' interquartile spread).
    noise: f64,
    /// One arm wins by more than `noise` on the median ratio and in >= 2/3
    /// of the pairs.
    resolved: bool,
}

impl Race {
    fn judge(d: &[f64], c: &[f64], floor: f64) -> Self {
        let sorted = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v
        };
        let at = |v: &[f64], f: f64| v.get((v.len().saturating_sub(1) as f64 * f).round() as usize).copied().unwrap_or(1.0);
        let (ds, cs) = (sorted(d.to_vec()), sorted(c.to_vec()));
        let ratios = sorted(d.iter().zip(c).map(|(x, y)| x / y.max(f64::MIN_POSITIVE)).collect());
        let pairs = ratios.len();
        let c_won = ratios.iter().filter(|&&r| r > 1.0).count();
        let ratio = at(&ratios, 0.5);
        // sigma ~ IQR / 1.349; the median's standard error 1.253 sigma / sqrt(n).
        let se = (at(&ratios, 0.75) - at(&ratios, 0.25)) / 1.349 * 1.253 / (pairs.max(1) as f64).sqrt();
        let noise = floor.max(2.0 * se / ratio);
        let resolved = (ratio - 1.0 > noise && 3 * c_won >= 2 * pairs) || (1.0 / ratio - 1.0 > noise && 3 * (pairs - c_won) >= 2 * pairs);
        Self { d_med: at(&ds, 0.5), c_med: at(&cs, 0.5), pairs, c_won, ratio, noise, resolved, ..Self::default() }
    }

    /// The captured step wins on the faster median. A resolved race is a
    /// clear win; an unresolved one (15 pairs inside each other's noise) is
    /// a tie, and ties go to the faster arm (the user's rule). Pairs keep
    /// running until resolved, so a tie is only reached after `MAX_PAIRS`.
    fn captured_wins(&self) -> bool {
        self.ratio > 1.0
    }
}

/// Normalised distance ([`crate::auto::Output::distance`], <= 1 passes) of
/// the static step's teacher-forced next-token logits from the ordinary
/// step's, over `prompt` followed by `text` (the ordinary arm's greedy
/// tokens). Both prefill the prompt on the ordinary path; then each feeds
/// the same tokens one step at a time.
fn static_distance(g: &Graph, prompt: &[u32], text: &[u32], device: &Device) -> Result<f64, String> {
    use crate::capture::StaticDecode as _;
    use crate::models::CausalLm as _;
    let rows = |t: Tensor<2>| -> Result<Vec<f32>, String> {
        t.into_data().convert::<f32>().into_vec::<f32>().map_err(|e| format!("{e:?}"))
    };
    let int = crate::backend::int_dtype(device);
    let total = prompt.len() + text.len();
    let max_ctx = total.div_ceil(crate::nn::static_kv::BUCKET).max(1) * crate::nn::static_kv::BUCKET;
    let mut cache = g.new_cache();
    let first = rows(g.forward(prompt, 0, &mut cache, device))?;
    let mut st = g.static_state(1, max_ctx, device);
    g.seed_static(&mut st, 0, &cache);
    let (mut dynamic, mut stat) = (first.clone(), first);
    let vocab = dynamic.len();
    for (i, &id) in text.iter().enumerate().take(text.len().saturating_sub(1)) {
        let past = prompt.len() + i;
        dynamic.extend(rows(g.forward(&[id], past, &mut cache, device))?);
        let tokens = Tensor::<2, Int>::from_data(burn::tensor::TensorData::new(vec![crate::capture::index(id)], [1, 1]), (device, int));
        let positions = Tensor::<1, Int>::from_data(burn::tensor::TensorData::new(vec![crate::capture::index(past)], [1]), (device, int));
        let len = crate::nn::static_kv::bucket(past, max_ctx);
        stat.extend(rows(g.forward_static(&tokens, &positions, &mut st, len))?);
    }
    let out = |rows: Vec<f32>| crate::auto::Output::Logits { rows, vocab };
    Ok(out(stat).distance(&out(dynamic)))
}

#[cfg(test)]
mod race_tests {
    use super::Race;

    #[test]
    fn resolved_win_and_tie_go_to_faster_median() {
        // Captured clearly faster on every pair: resolved, on.
        let r = Race::judge(&[2.0; 5], &[1.0; 5], 0.01);
        assert!(r.resolved && r.captured_wins());
        // Ordinary clearly faster: resolved, off.
        let r = Race::judge(&[1.0; 5], &[2.0; 5], 0.01);
        assert!(r.resolved && !r.captured_wins());
        // Inside the noise floor: a tie, which goes to the faster median.
        let r = Race::judge(&[1.000, 1.002, 0.998, 1.001, 1.003], &[0.999, 0.998, 0.997, 0.999, 1.0], 0.01);
        assert!(!r.resolved && r.captured_wins());
        let r = Race::judge(&[0.999, 0.998, 0.997, 0.999, 1.0], &[1.000, 1.002, 0.998, 1.001, 1.003], 0.01);
        assert!(!r.resolved && !r.captured_wins());
        // Pairs over different texts: the one where speculation runs away
        // must not decide, whatever its margin.
        let r = Race::judge(&[1.9, 5.1, 5.0, 5.3, 4.0], &[3.0; 5], 0.01);
        assert!(r.resolved && r.captured_wins() && r.c_won == 4);
        // Five pairs this scattered do not settle it: more are run.
        let r = Race::judge(&[1.0, 1.1, 1.3, 1.9, 2.0], &[1.0; 5], 0.01);
        assert!(!r.resolved && r.captured_wins());
    }
}
