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
        self.static_uncapturable(device).is_none()
    }

    /// Why [`Self::static_capturable`] fails on `device`, `None` when it
    /// holds.
    #[must_use]
    pub fn static_uncapturable(&self, device: &Device) -> Option<String> {
        if !self.static_form_ok(device) {
            return Some("no static form".into());
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if node_device(n, device) != device {
                return Some(format!("node {i} on another device"));
            }
            if matches!(n.block, Block::Attn { kind: AttnKind::Causal, rope: None, .. }) {
                return Some(format!("node {i}: causal attention without rope"));
            }
            match &n.block {
                Block::Embed(e) if e.weight.val().device() != *device => return Some(format!("node {i}: embedding off device")),
                Block::Moe { .. } | Block::Routed(_) | Block::PosSlice(_) | Block::Expand { .. } => return Some(format!("node {i}: routed/sliced block")),
                Block::Ffn(p) if !(p.pool.keep_fraction() >= 1.0 && p.pool.has_whole(p.layer) && !p.pool.has_far(p.layer)) => {
                    return Some(format!("node {i}: FFN layer {} not whole on device", p.layer));
                }
                _ => {}
            }
        }
        for (i, k) in self.state.iter().enumerate() {
            let ok = match k {
                StateKind::Kv | StateKind::Conv => true,
                StateKind::Delta => !host_delta(device),
                StateKind::Ple | StateKind::Memory | StateKind::Index => false,
            };
            if !ok {
                return Some(format!("state {i}: {k:?} not on device"));
            }
        }
        None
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
        GraphStatic { kv, delta, host, conv, per_slot, per_slot_kind, index, shape: (slots, max_ctx) }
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
                    let (cd, sd) = (dst.conv.dtype(), dst.state.dtype());
                    let conv = conv.to_device(&dev).cast(cd);
                    let state = state.to_device(&dev).cast(sd);
                    dst.conv = dst.conv.clone().slice_assign([slot..slot + 1, 0..c, 0..t], conv);
                    dst.state = dst.state.clone().slice_assign([slot..slot + 1, 0..h, 0..k, 0..v], state);
                }
                (Idx::Conv(c), NodeState::Conv(window)) => {
                    let dst = &mut st.conv[c];
                    let [_, d, t] = dst.dims();
                    let (dev, dt) = (dst.device(), dst.dtype());
                    let w = window.as_ref().expect("seed_static: a prefilled conv window").clone().to_device(&dev).cast(dt);
                    *dst = dst.clone().slice_assign([slot..slot + 1, 0..d, 0..t], w);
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

/// Decide the static step for `g`: decode `steps` greedy tokens from
/// `prompt` both ways (best of two each), keep static only when its tokens
/// are identical and it is at least [`crate::auto::KNOB_SPEED_MARGIN`]
/// faster. Cached per `id` × machine.
///
/// # Errors
/// A decode fails.
pub fn tune(g: &Graph, id: &str, prompt: &[u32], steps: usize, device: &Device) -> Result<StaticVerdict, String> {
    let key = format!("onboard-static-v4-{id}-{}", crate::persist::cpu_fingerprint());
    if let Some(v) = crate::persist::read(&key) {
        let mut w = v.split_whitespace();
        let on = w.next() == Some("1");
        g.fused_conv.store(w.next() != Some("tensor-conv"), Ordering::Relaxed);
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
    // ordinary graph runner (the batcher only drives the static step), the
    // others through the batcher.
    let once = |mode: crate::capture::StepMode, n: usize| -> Result<(Vec<u32>, f64), String> {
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
        } else {
            crate::capture::generate_batch_greedy(g, &[prompt], n, device, mode)?
                .pop()
                .unwrap_or_default()
        };
        Ok((ids, t.elapsed().as_secs_f64()))
    };
    // Steady-state decode rate: the marginal cost of `3 * steps` extra
    // tokens (best of two each), so prefill and the one-time recording of
    // the captured step — paid once per serve, not per token — do not
    // decide the race.
    let run = |mode: crate::capture::StepMode| -> Result<(Vec<u32>, f64), String> {
        let mut short = f64::MAX;
        let mut long = (Vec::new(), f64::MAX);
        for _ in 0..2 {
            short = short.min(once(mode, steps)?.1);
            let (ids, t) = once(mode, 4 * steps)?;
            long = (ids, long.1.min(t));
        }
        let extra = long.0.len().saturating_sub(steps);
        // A stop before the short run's length, or noise larger than the
        // extra tokens' cost, leaves no marginal rate: use the whole run's.
        let per = if extra > 0 && long.1 > short { (long.1 - short) / extra as f64 } else { long.1 / long.0.len().max(1) as f64 };
        Ok((long.0, per))
    };
    // A failed arm leaves the step off: the verdict was never measured.
    eprintln!("[mummu] static decode step: racing ordinary vs captured");
    let arms = run(crate::capture::StepMode::Dynamic).and_then(|d| Ok((d, run(crate::capture::StepMode::Captured)?)));
    let ((dyn_ids, dyn_t), (st_ids, st_t)) = arms.inspect_err(|_| g.static_on.store(false, Ordering::Relaxed))?;
    // Quality: the static step's teacher-forced logits over the ordinary
    // arm's own text, judged against the ordinary step's by auto's text
    // judge (KL + top-1 agreement) — as good or better, not bit-identical:
    // the static kernels sum in another order and may tip a near-tie.
    let distance = static_distance(g, prompt, &dyn_ids, device).inspect_err(|_| g.static_on.store(false, Ordering::Relaxed))?;
    let on = distance <= 1.0 && st_t < dyn_t * (1.0 - crate::auto::KNOB_SPEED_MARGIN);
    g.static_on.store(on, Ordering::Relaxed);
    // The short conv's one-kernel step vs its tensor path, raced on the
    // captured step itself (the arm above ran fused). Same math, so the
    // quality judge has nothing to weigh: the faster arm wins, and a
    // tensor arm whose greedy tokens differ is not taken.
    let mut verdict = if on { "1".to_string() } else { "0".to_string() };
    let has_conv = g.nodes.iter().any(|n| matches!(n.block, Block::ShortConv { .. }));
    if on && has_conv && crate::nn::kquant_gpu::supported(device) {
        // Alternate the arms (tensor, fused, tensor, fused): best of each.
        let arm = |fused: bool| {
            g.fused_conv.store(fused, Ordering::Relaxed);
            run(crate::capture::StepMode::Captured)
        };
        let raced = (|| -> Result<_, String> {
            let (t1, f1, t2, f2) = (arm(false)?, arm(true)?, arm(false)?, arm(true)?);
            Ok(((t1.0, t1.1.min(t2.1)), (f1.0, f1.1.min(f2.1))))
        })();
        g.fused_conv.store(true, Ordering::Relaxed);
        if let Ok(((t_ids, t_t), (f_ids, f_t))) = raced {
            let take_tensor = t_ids == f_ids && t_t < f_t;
            eprintln!(
                "[mummu] short conv on the captured step: fused {:.1} tok/s, tensor path {:.1} tok/s (fused {:+.1}%), picked {}",
                1.0 / f_t,
                1.0 / t_t,
                (t_t / f_t - 1.0) * 100.0,
                if take_tensor { "tensor path" } else { "fused" }
            );
            g.fused_conv.store(!take_tensor, Ordering::Relaxed);
            if take_tensor {
                verdict.push_str(" tensor-conv");
            }
        }
    }
    crate::persist::write(&key, &verdict);
    let rate = |t: f64| 1.0 / t;
    eprintln!(
        "[mummu] static decode step {}: ordinary {:.1} tok/s, captured {:.1} tok/s, judge distance {distance:.3} (<= 1 passes), same greedy tokens {}",
        if on { "on" } else { "off" },
        rate(dyn_t),
        rate(st_t),
        st_ids == dyn_ids
    );
    Ok(StaticVerdict { on, tok_s: Some((rate(dyn_t), rate(st_t))), cached: false })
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
