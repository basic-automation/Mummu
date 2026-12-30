//! Static-shape decode for any graph: the runner's per-node state in fixed,
//! preallocated buffers, so a decode step can be captured once per bucket
//! and replayed ([`crate::capture`], [`crate::batch`]). The step is the same
//! node walk as the dynamic forward, and EVERY node has a static form:
//!
//! - attention KV: a [`StaticKv`] per device and kind of attention;
//! - device `DeltaNet`: a [`DeltaStatic`]; the fused host step: a
//!   [`DeltaHost`] (host memory: steppable, not capturable);
//! - short conv, PLE, cross-attention memory, QSA indexer: the dynamic
//!   state kept per slot, each slot's row run on its own (op by op: not
//!   capturable);
//! - stateless nodes (experts and their routers, rotations,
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
use crate::ledger::{CAPTURED_STEP, Ledger};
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
    pub(super) kept: super::pieces::Kept,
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
    /// The KV stores: per device and kind of attention (heads, `RoPE`,
    /// window), with the graph states (layers) each holds.
    fn kv_stores(&self, slots: usize, max_ctx: usize, device: &Device) -> Vec<(Device, StaticKvConfig, Vec<usize>)> {
        let mut stores: Vec<(Device, StaticKvConfig, Vec<usize>)> = Vec::new();
        for n in &self.nodes {
            if let Block::Attn { kind: AttnKind::Causal, state, rope: Some(rope), shape, window, .. } = &n.block {
                let d = node_device(n, device).clone();
                let cfg = StaticKvConfig { slots, max_ctx, layers: 0, kv_heads: shape.num_kv_heads, head_dim: shape.head_dim, rope: rope.clone(), window: *window };
                let at = stores.iter().position(|(sd, c, _)| *sd == d && *c == cfg).unwrap_or_else(|| {
                    stores.push((d, cfg, Vec::new()));
                    stores.len() - 1
                });
                stores[at].2.push(*state);
            }
        }
        for (_, cfg, layers) in &mut stores {
            cfg.layers = layers.len();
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
    /// no token step).
    #[must_use]
    pub fn static_form_ok(&self, _device: &Device) -> bool {
        self.modality == Modality::CausalLm
            && !crate::nn::refarith::enabled()
            && !self.nodes.iter().any(|n| matches!(n.block, Block::Features | Block::Side(_)))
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
            && self.state.iter().all(|k| super::pieces::state_records(*k))
    }

    /// Whether node `n`'s static form touches nothing but tensors on
    /// `device`.
    pub(super) fn recordable(&self, n: &super::ir::Node, device: &Device) -> bool {
        node_device(n, device) == device
            && !matches!(n.block, Block::Attn { kind: AttnKind::Causal, rope: None, .. } | Block::Attn { kind: AttnKind::Cross { .. }, .. })
            && !matches!(n.block, Block::Attn { kind: AttnKind::Borrowed, state, .. } if self.state_device(state, device) != *device)
            && n.block.state().is_none_or(|(_, k)| super::pieces::state_records(k) && !(k == StateKind::Delta && host_delta(device)))
            && match &n.block {
                Block::Embed(e) => e.weight.val().device() == *device,
                Block::LayerRows(r) => r.table.weight.val().device() == *device,
                // What the host has a part in stays out of a recording: an
                // expert at home, a choice made there.
                Block::Experts(r) => {
                    super::pieces::always_on(r, device)
                        && r.way().chosen_on(device)
                        && r.pool.routes_on_device(r.layer, device)
                }
                Block::Route(r) => {
                    r.router.gate.on_card() && r.router.linear.weight.val().device() == *device && r.router.gate.bias.as_ref().is_none_or(|b| b.val().device() == *device) && crate::nn::kquant::supported(device)
                }
                Block::PosSlice(_) | Block::Counts { .. } | Block::Expand => false,
                _ => true,
            }
    }

    /// The host picks this model runs with, for a profile of one of them.
    #[doc(hidden)]
    #[must_use]
    pub const fn host_picks(&self) -> &std::sync::Arc<crate::flex::switches::Profile> {
        &self.host
    }

    /// Of how many routed experts a layer runs how many for a token, as the
    /// pool's knob has it now. `None`: no layer routes.
    #[must_use]
    pub fn experts_on(&self) -> Option<(usize, usize)> {
        let r = self.nodes.iter().find_map(|n| n.block.routed())?;
        Some((r.pool.top_k(r.way().top_k), r.way().n_experts))
    }

    /// Whether a one-sequence step reads its logits through the bounded
    /// host head.
    #[must_use]
    pub fn static_bounded_head(&self) -> bool {
        self.host.bounded_head()
            && self.nodes.iter().any(|n| matches!(&n.block, Block::Head(super::ir::Head::Linear(l)) if crate::backend::is_flex(&l.weight.val().device())))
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
            .kv_stores(slots, max_ctx, device)
            .into_iter()
            .filter(|(d, ..)| d == device)
            .map(|(d, cfg, _)| StaticKv::bytes(cfg, &d))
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
        let stores = self.kv_stores(slots, max_ctx, device);
        let mut index = vec![Idx::PerSlot(usize::MAX); self.state.len()];
        let mut kv = Vec::new();
        for (si, (d, cfg, layers)) in stores.into_iter().enumerate() {
            for (at, &s) in layers.iter().enumerate() {
                index[s] = Idx::Kv { store: si, at };
            }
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
        GraphStatic { kv, delta, host, conv, per_slot, per_slot_kind, index, shape: (slots, max_ctx), kept: super::pieces::Kept::default() }
    }

    /// One static decode step for the state's first `k` slots (see
    /// [`StaticDecode::forward_static`]): the same node walk as the
    /// dynamic forward.
    pub fn step_static(
        &self,
        tokens: &Tensor<2, Int>,
        positions: &Tensor<1, Int>,
        host: &[(u32, usize)],
        st: &mut GraphStatic,
        len: usize,
    ) -> Tensor<2> {
        assert_eq!(tokens.dims()[1], 1, "forward_static: one token per slot");
        // While the route race is open the step runs op by op, which is what
        // ends it: 48 calls, a few tokens. Recorded, it would be cut at every
        // row the race is about and never call it.
        let racing = tokens.dims()[0] == 1 && route_open(self, &tokens.device());
        if !racing && let Some(y) = super::pieces::step(self, tokens, positions, host, st, len) {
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
        // No fixed mask buffers: this walk is not recorded, so an indexer's
        // mask is made fresh for the attention behind it.
        let mut cx = Exec::Static { tokens, positions, host, steps: &steps, st, sparse: None, masks: &[], keys: None, rows: &[] };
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
                    let entry = kv.as_ref().expect("seed_static: a prefilled cache");
                    let (k, v) = entry.dequantized();
                    st.kv[store].1.seed(at, slot, k, v);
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
    fn recording_stamp(&self) -> u64 {
        super::pieces::moves(self)
    }
    fn static_in_parts(&self, device: &Device) -> bool {
        self.static_on.load(Ordering::Relaxed) && super::pieces::applies(self, device)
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
    fn forward_static(&self, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, host: &[(u32, usize)], st: &mut GraphStatic, len: usize) -> Tensor<2> {
        self.step_static(tokens, positions, host, st, len)
    }
    fn seed_static(&self, st: &mut GraphStatic, slot: usize, cache: &Self::Cache) {
        self.seed_static_states(st, slot, &cache.states);
    }
    fn make_room_after_failure(&self) -> bool {
        super::place::make_room_after_failure(self)
    }
    fn stop_recording(&self, st: &mut GraphStatic) {
        st.kept.stop();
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

/// `cut`: how the step would be recorded ([`cut_of`]). What was raced as
/// another kind of step, or on another device, says nothing about this one.
fn verdict_key(id: &str, cut: &str, device: &Device) -> String {
    format!("onboard-static-v9-{id}-{cut}{}-{}", crate::backend::runtime_name(device), crate::persist::machine_fingerprint())
}

/// Where [`Launches`]' pick for a step with [`verdict_key`] `key` is saved.
fn launches_key(key: &str) -> String {
    format!("expert-launches-v1-{key}")
}

/// Drop the cached static-step verdict for `id` on `device`, so the next
/// [`tune`] races again.
pub fn forget(id: &str, device: &Device) {
    for cut in ["", "routed-", "parts-"] {
        let key = verdict_key(id, cut, device);
        crate::persist::remove(&launches_key(&key));
        crate::persist::remove(&key);
    }
}

/// The part of a [`verdict_key`] that says how the step would be recorded.
fn cut_of(g: &Graph, device: &Device) -> &'static str {
    let mut rows = g.nodes.iter().filter_map(|n| n.block.routed()).peekable();
    // All of them on the device: recorded whole once the route is settled.
    if rows.peek().is_some() && rows.all(|r| r.pool.bank(r.layer).is_some_and(|b| b.whole())) {
        "routed-"
    } else if super::pieces::applies(g, device) {
        "parts-"
    } else {
        ""
    }
}

/// Is it still being raced where a routed layer of `g` routes that has all its
/// experts on `device`?
fn route_open(g: &Graph, device: &Device) -> bool {
    g.nodes.iter().any(|n| n.block.routed().is_some_and(|r| r.way().router().is_none_or(|r| r.gate.on_card() && r.gate.bias.as_ref().is_none_or(|b| b.val().device() == *device)) && r.pool.route_undecided() && r.pool.bank(r.layer).is_some_and(|b| b.whole() && b.device() == device && b.launches())))
}

/// Every expert pool's decode launches ([`crate::nn::ExpertPool::set_framed`]).
fn set_framed(g: &Graph, on: bool) {
    for n in &g.nodes {
        if let Block::Experts(p) = &n.block {
            p.pool.set_framed(on);
        }
    }
}

/// Has a layer of `g` that runs whole on `device` framed launches for its
/// experts?
fn can_frame(g: &Graph, device: &Device) -> bool {
    g.nodes.iter().any(|n| {
        matches!(&n.block, Block::Experts(p) if p.pool.routes_on_device(p.layer, device) && p.pool.frames(p.layer) && super::run::framed_here(p, device))
    })
}

/// The race of a recorded step's expert launches, framed against separate.
/// It is timed on the recorded step because only there do they cost what
/// they cost: an ordinary one pays for submitting each, and the kernels'
/// first runs, with races of their own, belong to neither.
#[derive(Debug, Default)]
struct Launches {
    decided: bool,
    warmed: bool,
    tried: u64,
    /// Per-token seconds of the finished pairs.
    apart: Vec<f64>,
    framed: Vec<f64>,
}

/// Have the race of where `g`'s routed layers route
/// ([`crate::nn::ExpertPool::run_routed_device`]) over: a step that still
/// times both arms reads back and cannot be recorded.
fn settle_routes(g: &Graph, prompt: &[u32], device: &Device) {
    use crate::models::CausalLm as _;
    let open = || route_open(g, device);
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
}

/// Decide the static step for `g` now (see [`Tuning`]): the verdict cached
/// per `id` × machine, else the whole race.
///
/// # Errors
/// A decode fails.
pub fn tune(g: &Graph, id: &str, prompt: &[u32], steps: usize, device: &Device) -> Result<StaticVerdict, String> {
    let mut t = match Tuning::start(g, id, prompt, steps, device) {
        Ok(verdict) => return Ok(verdict),
        Err(t) => t,
    };
    loop {
        if let Some(v) = t.advance(g, &|| false)? {
            return Ok(v);
        }
    }
}

const MIN_PAIRS: usize = 5;
const MAX_PAIRS: usize = 15;

/// The static step's race, in pieces.
///
/// It times steady greedy decode both ways on several continuations of a
/// prompt (marginal per-token cost between `steps` and `8 * steps` tokens,
/// warmed, 5..15 alternating pairs, each over its own text, until one arm
/// wins consistently; see [`Race`]), and keeps static only when it wins the
/// race and what it loses fits in what the model's other choices leave of
/// the quality budget by then ([`crate::ledger`]).
///
/// On a busy machine that takes minutes, so a server does not run it before
/// a model's first answer: the ordinary step serves until [`Self::advance`],
/// called while nothing else wants the model, has decided.
#[derive(Debug)]
pub struct Tuning {
    key: String,
    ledger: Ledger,
    prompt: Vec<u32>,
    steps: usize,
    device: Device,
    warmed: bool,
    seed: u64,
    /// Per-token seconds of the finished pairs, ordinary and captured.
    d: Vec<f64>,
    c: Vec<f64>,
    /// The last pair's text and both arms' tokens after it.
    last: (Vec<u32>, Vec<u32>, Vec<u32>),
    launches: Launches,
    /// The captured step was on already: only its launches are raced.
    on: bool,
    /// A model split across devices batches on the static step whatever a
    /// one-sequence race says (several sequences share each host layer's
    /// weight read), so the race's speed leg does not decide here. Its
    /// quality leg still does: the loss is measured, entered in the ledger
    /// like any other, and a step that does not fit beside the model's
    /// other choices goes off. Forcing it on without that check was one of
    /// the losses the shared budget did not count (roadmap, 23 Dec 2026).
    forced: bool,
}

/// Why a piece ended early.
enum Halt {
    Stopped,
    Failed(String),
}

impl From<String> for Halt {
    fn from(e: String) -> Self {
        Self::Failed(e)
    }
}

impl Tuning {
    /// The verdict when it is known without a race (cached, or `g` cannot
    /// take the static step), applied to `g`; else the race to run, with `g`
    /// on the ordinary step meanwhile.
    ///
    /// # Errors
    /// The race still to run.
    #[allow(clippy::result_large_err)]
    pub fn start(g: &Graph, id: &str, prompt: &[u32], steps: usize, device: &Device) -> Result<StaticVerdict, Self> {
        let key = verdict_key(id, cut_of(g, device), device);
        let ledger = Ledger::of(id, device);
        // Split across devices: the step batches whatever the race says
        // ([`Self::forced`]). A saved "off" may only mean one sequence was
        // slower, with no loss measured, so it does not settle a split
        // model: race again and let the quality leg decide.
        let forced = g.leaves(device);
        if let Some(on) = saved(&key, &ledger).filter(|on| *on || !forced) {
            // With every expert on the card this takes milliseconds, and the
            // step can then be recorded whole from the first request on. A
            // split model's is settled by its first steps.
            if on && cut_of(g, device) == "routed-" {
                settle_routes(g, prompt, device);
            }
            g.static_on.store(on, Ordering::Relaxed);
            let framed = crate::persist::read(&launches_key(&key)).map(|v| v.trim() == "1");
            set_framed(g, framed.unwrap_or(true));
            let open = on && framed.is_none() && crate::nn::kquant_gpu::supported(device) && g.nodes.iter().any(|n| matches!(n.block, Block::Experts(_)));
            return if open { Err(Self::new(key, ledger, prompt, steps, device, true, forced)) } else { Ok(StaticVerdict { on, tok_s: None, cached: true }) };
        }
        g.static_on.store(true, Ordering::Relaxed);
        let ok = g.static_ok(device);
        // A split model batches meanwhile; the race still measures what
        // that costs and can turn it off ([`Self::decide`]).
        g.static_on.store(forced && ok, Ordering::Relaxed);
        if !ok {
            crate::persist::write(&key, "0");
            return Ok(StaticVerdict { on: false, tok_s: None, cached: false });
        }
        eprintln!("[mummu] static decode step: racing ordinary vs captured");
        Err(Self::new(key, ledger, prompt, steps, device, false, forced))
    }

    fn new(key: String, ledger: Ledger, prompt: &[u32], steps: usize, device: &Device, on: bool, forced: bool) -> Self {
        Self {
            key,
            ledger,
            prompt: prompt.to_vec(),
            steps,
            device: device.clone(),
            warmed: false,
            seed: 0,
            d: Vec::new(),
            c: Vec::new(),
            last: Default::default(),
            launches: Launches::default(),
            on,
            forced,
        }
    }

    /// One piece of the race of the experts' launches ([`Launches`]). The
    /// layers are framed whenever it returns undecided.
    fn race_launches(&mut self, g: &Graph, stop: &dyn Fn() -> bool) -> Result<(), Halt> {
        use crate::capture::StepMode::Captured;
        const PAIRS: std::ops::RangeInclusive<usize> = 3..=7;
        if !can_frame(g, &self.device) {
            self.launches.decided = true;
            return Ok(());
        }
        let text = self.text(g, self.launches.tried, stop)?;
        let first = self.launches.tried % 2 == 0;
        let mut s = [None; 2];
        for framed in [first, !first] {
            set_framed(g, framed);
            let r = self.marginal(g, &text, Captured, stop);
            set_framed(g, true);
            let (ids, t) = r?;
            // As in `piece`: too few tokens to time.
            s[usize::from(framed)] = (ids.len() >= 4 * self.steps).then_some(t);
        }
        let l = &mut self.launches;
        // Each once untimed: its kernels are compiled and raced there.
        if !l.warmed {
            l.warmed = true;
            return Ok(());
        }
        l.tried += 1;
        if let [Some(apart), Some(framed)] = s {
            l.apart.push(apart);
            l.framed.push(framed);
        }
        let r = Race::judge(&l.apart, &l.framed, 0.01);
        if l.framed.len() >= *PAIRS.end() || (l.framed.len() >= *PAIRS.start() && r.resolved) {
            let framed = r.captured_wins();
            crate::persist::write(&launches_key(&self.key), if framed { "1" } else { "0" });
            set_framed(g, framed);
            l.decided = true;
            eprintln!("[mummu] expert launches of the recorded step: separate {:.1} tok/s, framed {:.1} tok/s over {} texts -> {}", 1.0 / r.d_med, 1.0 / r.c_med, r.pairs, if framed { "framed" } else { "separate" });
        } else if l.tried >= 3 * *PAIRS.end() as u64 {
            // Nothing to time them on: framed, and raced by the next load.
            l.decided = true;
        }
        Ok(())
    }

    /// Start over: `g`'s weights moved, so what was timed no longer holds.
    pub fn restart(&mut self) {
        self.warmed = false;
        self.launches = Launches::default();
        self.seed = 0;
        self.d.clear();
        self.c.clear();
    }

    /// Run the next piece: the warm-up, one pair, or the judgement. `None`:
    /// there is more to do. `stop` is asked at every token; once it says so
    /// the piece is dropped, to be run again, and the finished pairs stay.
    /// `g` is on the ordinary step whenever this returns without a verdict,
    /// unless a saved one had the captured step on, or the model is split
    /// and batches on it meanwhile ([`Self::forced`]).
    ///
    /// # Errors
    /// A decode fails: the step stays off and nothing is cached.
    pub fn advance(&mut self, g: &Graph, stop: &dyn Fn() -> bool) -> Result<Option<StaticVerdict>, String> {
        g.static_on.store(true, Ordering::Relaxed);
        let r = self.piece(g, stop);
        if !matches!(r, Ok(Some(_))) && !self.on && !self.forced {
            g.static_on.store(false, Ordering::Relaxed);
        }
        match r {
            Ok(v) => Ok(v),
            Err(Halt::Stopped) => Ok(None),
            Err(Halt::Failed(e)) => Err(e),
        }
    }

    /// One greedy decode of `n` tokens in `mode`: the dynamic arm on the
    /// ordinary graph runner (`generate_constrained`, speculation included),
    /// the captured one through the captured driver: each is what a real
    /// request runs, and the verdict is which of the two it should get.
    fn once(&self, g: &Graph, prompt: &[u32], mode: crate::capture::StepMode, n: usize, stop: &dyn Fn() -> bool) -> Result<(Vec<u32>, f64), Halt> {
        use std::ops::ControlFlow::{Break, Continue};
        if stop() {
            return Err(Halt::Stopped);
        }
        let device = &self.device;
        let on_token = |_| if stop() { Break(()) } else { Continue(()) };
        let greedy = crate::decode::SamplerOptions::greedy();
        let t = std::time::Instant::now();
        let ids = if mode == crate::capture::StepMode::Dynamic {
            cubecl::future::block_on(crate::models::generate_constrained(g, prompt, n, &greedy, device, on_token, None))?.ids
        } else if !Graph::static_capturable(g, device) && !super::pieces::applies(g, device) {
            // Only the batcher steps such a graph statically.
            crate::capture::generate_batch_greedy(g, &[prompt], n, device, mode)?.pop().unwrap_or_default()
        } else {
            let req = crate::capture::DecodeRequest { prompt_ids: prompt, max_tokens: n, opts: &greedy, device, mode };
            cubecl::future::block_on(crate::capture::generate(g, req, on_token, None))?.ids
        };
        let took = t.elapsed().as_secs_f64();
        if stop() { Err(Halt::Stopped) } else { Ok((ids, took)) }
    }

    /// What a pair decodes: several different texts, one per pair. The
    /// ordinary arm speculates, and how much that pays is a property of the
    /// text: on one looping continuation LFM2.5 reads 540 tok/s ordinary
    /// against 333 captured, while on five chat prompts it is 187-249
    /// against 299-333 (examples/decode-race). One text decides for its own
    /// luck, so each pair starts from a cut of the prompt (mid-sentence, any
    /// LM goes on writing) continued by a draw of the model's own
    /// (temperature 1, its own seed).
    fn text(&self, g: &Graph, seed: u64, stop: &dyn Fn() -> bool) -> Result<Vec<u32>, Halt> {
        use std::ops::ControlFlow::{Break, Continue};
        let prompt = &self.prompt;
        let cut = [prompt.len(), prompt.len() * 2 / 3, prompt.len() / 2, prompt.len() / 3][seed as usize % 4].max(prompt.len().min(4));
        let draw = crate::decode::SamplerOptions { temperature: 1.0, seed, ..crate::decode::SamplerOptions::greedy() };
        let on_token = |_| if stop() { Break(()) } else { Continue(()) };
        let cont = cubecl::future::block_on(crate::models::generate_constrained(g, &prompt[..cut], 2 * self.steps, &draw, &self.device, on_token, None))?.ids;
        if stop() {
            return Err(Halt::Stopped);
        }
        Ok(prompt[..cut].iter().copied().chain(cont).collect())
    }

    /// Steady-state decode rate, measured the way `examples/decode-race`
    /// does: the marginal cost per token between a `steps` run and an
    /// `8 * steps` run, so prefill and the per-call recording of the
    /// captured step (paid once per request, not per token) do not decide
    /// the race.
    fn marginal(&self, g: &Graph, text: &[u32], mode: crate::capture::StepMode, stop: &dyn Fn() -> bool) -> Result<(Vec<u32>, f64), Halt> {
        let steps = self.steps;
        let (_, short) = self.once(g, text, mode, steps, stop)?;
        let (ids, long) = self.once(g, text, mode, 8 * steps, stop)?;
        let extra = ids.len().saturating_sub(steps);
        // Noise larger than the extra tokens' cost leaves no marginal rate:
        // use the whole run's.
        let per = if extra > 0 && long > short { (long - short) / extra as f64 } else { long / ids.len().max(1) as f64 };
        Ok((ids, per))
    }

    fn piece(&mut self, g: &Graph, stop: &dyn Fn() -> bool) -> Result<Option<StaticVerdict>, Halt> {
        use crate::capture::StepMode::{Captured, Dynamic};
        // The arms alternate in pairs. After `MIN_PAIRS` (and every pair up
        // to `MAX_PAIRS`) the race stops once one arm wins it consistently:
        // the median ratio of the pairs' per-token times is beyond the noise
        // floor (the larger of `NOISE_FLOOR` and two standard errors of that
        // median) AND the arm won at least two thirds of the pairs. A race
        // that never resolves is a tie and goes to the faster median (the
        // user's rule: ties go to the faster arm); see `Race::captured_wins`.
        const NOISE_FLOOR: f64 = 0.01;
        if !self.warmed {
            settle_routes(g, &self.prompt, &self.device);
            // Each arm once first (JIT, autotune, allocator).
            let first = self.text(g, 0, stop)?;
            self.marginal(g, &first, Dynamic, stop)?;
            self.marginal(g, &first, Captured, stop)?;
            self.warmed = true;
            return Ok(None);
        }
        if !self.launches.decided {
            self.race_launches(g, stop)?;
            return Ok((self.on && self.launches.decided).then_some(StaticVerdict { on: true, tok_s: None, cached: true }));
        }
        let done = self.d.len() >= MAX_PAIRS || (self.d.len() >= MIN_PAIRS && Race::judge(&self.d, &self.c, NOISE_FLOOR).resolved);
        if !done && self.seed < 3 * MAX_PAIRS as u64 {
            let text = self.text(g, self.seed, stop)?;
            let mut runs = [(Vec::new(), 0.0), (Vec::new(), 0.0)];
            // Alternate which arm goes first, so neither always runs on
            // the clocks/caches the other left behind.
            let order = if self.d.len() % 2 == 0 { [Dynamic, Captured] } else { [Captured, Dynamic] };
            for arm in order {
                let (ids, t) = self.marginal(g, &text, arm, stop)?;
                // A continuation the model ends early has too few tokens to
                // time and is passed over; a model that ends all of them has
                // no decode for the captured step to speed up, and keeps the
                // ordinary one.
                if ids.len() < 4 * self.steps {
                    break;
                }
                eprintln!("[mummu] static tune rep: {} {:.1} tok/s over {} tokens", if arm == Dynamic { "ordinary" } else { "captured" }, 1.0 / t, ids.len());
                runs[usize::from(arm == Captured)] = (ids, t);
            }
            self.seed += 1;
            let [(d_ids, dt), (c_ids, ct)] = runs;
            if !d_ids.is_empty() && !c_ids.is_empty() {
                self.d.push(dt);
                self.c.push(ct);
                self.last = (text, d_ids, c_ids);
            }
            return Ok(None);
        }
        if self.d.is_empty() {
            eprintln!("[mummu] static decode step off: every sampled text ended early, nothing to time");
            // Not a verdict: nothing is cached, and the next load races again.
            // A split model keeps batching meanwhile, its loss still
            // unmeasured; the next load's race is the one that enters it.
            g.static_on.store(self.forced, Ordering::Relaxed);
            return Ok(Some(StaticVerdict { on: self.forced, tok_s: None, cached: false }));
        }
        let r = Race::judge(&self.d, &self.c, NOISE_FLOOR);
        let (text, dyn_ids, st_ids) = &self.last;
        // Quality: the static step's teacher-forced logits over the ordinary
        // arm's own text against the ordinary step's, as perplexity lost. Not
        // bit-identical: the static kernels sum in another order and may tip
        // a near-tie.
        let lost = static_loss(g, text, dyn_ids, &self.device, stop)?;
        let left = self.ledger.left(CAPTURED_STEP);
        let on = self.decide(&r, lost);
        g.static_on.store(on, Ordering::Relaxed);
        let rate = |t: f64| 1.0 / t;
        eprintln!(
            "[mummu] static decode step {}: ordinary {:.1} tok/s, captured {:.1} tok/s over {} texts (captured x{:.2}, won {}, noise {:.1}%, {}), loses {:.3}% +/- {:.3}% of {:.3}% left, same greedy tokens {}",
            if on { "on" } else { "off" },
            rate(r.d_med),
            rate(r.c_med),
            r.pairs,
            r.ratio,
            r.c_won,
            r.noise * 100.0,
            if r.resolved { "resolved" } else { "tie" },
            lost.0 * 100.0,
            lost.1 * 100.0,
            left * 100.0,
            st_ids == dyn_ids
        );
        Ok(Some(StaticVerdict { on, tok_s: Some((rate(r.d_med), rate(r.c_med))), cached: false }))
    }

    /// Is the captured step kept after race `r`, `lost` its measured
    /// `(loss, sigma)`? What it may lose is what the model's other choices
    /// leave now, not what they left when the race began. Saves the verdict
    /// with its loss and enters it.
    fn decide(&self, r: &Race, lost: (f64, f64)) -> bool {
        let loss = crate::auto::charged(lost);
        // Inside one sigma of a resolved sample: as good.
        let tie = lost.1 <= crate::auto::RESOLVED_SIGMA && lost.0 <= lost.1;
        // A split model batches on the step whatever one sequence timed
        // ([`Self::forced`]); only the budget can turn it off, and its
        // loss is entered either way.
        let on = self.ledger.fits(CAPTURED_STEP, loss) && (self.forced || (r.captured_wins() && (tie || loss <= 0.0 || crate::auto::take_faster(r.ratio - 1.0, Some(loss), 0.0))));
        crate::persist::write(&self.key, &if on { format!("1 {loss}") } else { "0".to_string() });
        self.ledger.debit(CAPTURED_STEP, if on { loss } else { 0.0 });
        on
    }
}

/// The verdict saved under `key`, entered in `ledger`. `None`: none yet, or
/// a captured step whose loss was not recorded or does not fit beside the
/// model's other choices any more: it is raced again, off meanwhile.
fn saved(key: &str, ledger: &Ledger) -> Option<bool> {
    let v = crate::persist::read(key);
    let v = v.as_deref().map(str::trim);
    let loss = v.and_then(|v| v.strip_prefix("1 ")).and_then(|l| l.parse::<f64>().ok()).filter(|&l| ledger.still_fits(CAPTURED_STEP, l));
    ledger.debit(CAPTURED_STEP, loss.unwrap_or(0.0));
    if v == Some("0") { Some(false) } else { loss.map(|_| true) }
}

/// Has `a` beaten `b` beyond the noise, by their seconds in rounds both ran?
pub(crate) fn clearly_faster(a: &[f64], b: &[f64]) -> bool {
    let r = Race::judge(b, a, 0.01);
    r.resolved && r.captured_wins()
}

/// The static-step speed race over alternating pairs of per-token times.
#[derive(Debug, Clone)]
struct Race {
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
        Self { d_med: at(&ds, 0.5), c_med: at(&cs, 0.5), pairs, c_won, ratio, noise, resolved }
    }

    /// The captured step wins on the faster median. A resolved race is a
    /// clear win; an unresolved one (15 pairs inside each other's noise) is
    /// a tie, and ties go to the faster arm (the user's rule). Pairs keep
    /// running until resolved, so a tie is only reached after `MAX_PAIRS`.
    fn captured_wins(&self) -> bool {
        self.ratio > 1.0
    }
}

/// Perplexity lost and its sigma ([`crate::auto::logits_ppl_loss`]) by the
/// static step's teacher-forced next-token logits from the ordinary
/// step's, over `prompt` followed by `text` (the ordinary arm's greedy
/// tokens). Both prefill the prompt on the ordinary path; then each feeds
/// the same tokens one step at a time.
fn static_loss(g: &Graph, prompt: &[u32], text: &[u32], device: &Device, stop: &dyn Fn() -> bool) -> Result<(f64, f64), Halt> {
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
        if stop() {
            return Err(Halt::Stopped);
        }
        let past = prompt.len() + i;
        dynamic.extend(rows(g.forward(&[id], past, &mut cache, device))?);
        let tokens = Tensor::<2, Int>::from_data(burn::tensor::TensorData::new(vec![crate::capture::index(id)], [1, 1]), (device, int));
        let positions = Tensor::<1, Int>::from_data(burn::tensor::TensorData::new(vec![crate::capture::index(past)], [1]), (device, int));
        let len = crate::nn::static_kv::bucket(past, max_ctx);
        stat.extend(rows(g.forward_static(&tokens, &positions, &[(id, past)], &mut st, len))?);
    }
    Ok(crate::auto::logits_ppl_loss(&stat, &dynamic, vocab))
}

#[cfg(test)]
mod race_tests {
    use super::*;
    use crate::ledger::KNOBS;

    fn race(name: &str) -> Tuning {
        let device = crate::backend::cpu_device();
        Tuning {
            key: verdict_key(name, "", &device),
            ledger: Ledger::of(name, &device),
            prompt: Vec::new(),
            steps: 1,
            device,
            warmed: true,
            seed: 0,
            d: Vec::new(),
            c: Vec::new(),
            last: Default::default(),
            launches: Launches::default(),
            on: false,
            forced: false,
        }
    }

    /// The same weights on two devices are raced on each. Host against wgpu
    /// needs no card — naming the device is all the key does — so this runs
    /// in the ordinary suite, where the CUDA pair below never does. With the
    /// runtime name out of [`verdict_key`] (the original fault) the two keys
    /// are one and both assertions fail.
    #[test]
    fn static_verdicts_are_per_device_without_a_card() {
        let id = format!("static-device-{}", std::process::id());
        let [host, wgpu] = [crate::backend::cpu_device(), crate::backend::wgpu_device()].map(|d| verdict_key(&id, "", &d));
        assert_ne!(host, wgpu, "one verdict per device, not per weights");
        crate::persist::write(&host, "0");
        let ledger = Ledger::of(&id, &crate::backend::cpu_device());
        assert_eq!((saved(&host, &ledger), saved(&wgpu, &ledger)), (Some(false), None), "raced on the host says nothing about the card");
        crate::persist::remove(&host);
        crate::persist::remove(&wgpu);
    }

    /// The same weights on two devices are raced on each.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_static_verdicts_are_per_device() {
        let [cuda, wgpu] = [crate::backend::cuda_device(), crate::backend::wgpu_device()].map(|d| verdict_key("static-device", "", &d));
        crate::persist::write(&cuda, "0");
        let ledger = Ledger::of("static-device", &crate::backend::cpu_device());
        assert_eq!((saved(&cuda, &ledger), saved(&wgpu, &ledger)), (Some(false), None));
        crate::persist::remove(&cuda);
    }

    /// The race runs long after the others, in idle time: it is judged
    /// against what they have left when it ends.
    #[test]
    fn a_late_race_sees_what_is_left_of_the_budget() {
        let (t, faster) = (race("static-late"), Race::judge(&[2.0; 5], &[1.0; 5], 0.01));
        assert!(t.decide(&faster, (0.02, 0.0)), "alone it fits");
        // The others take their share while a second race is under way.
        t.ledger.debit(KNOBS, 0.02);
        assert!(!t.decide(&faster, (0.02, 0.0)));
        assert!(t.decide(&faster, (0.005, 0.0)));
        assert_eq!(t.ledger.entries()[CAPTURED_STEP], 0.005);
        // A tie wins on speed, and its loss is entered all the same.
        assert!(t.decide(&faster, (0.004, 0.006)));
        assert_eq!(t.ledger.entries()[CAPTURED_STEP], 0.004);
        // Refused: it is not in use and loses nothing.
        assert!(!t.decide(&Race::judge(&[1.0; 5], &[2.0; 5], 0.01), (0.0, 0.0)));
        assert!(!t.ledger.entries().contains_key(CAPTURED_STEP));
    }

    /// A split model batches on the static step whatever one sequence
    /// timed, but the step is not free: its loss is measured and entered,
    /// and one that does not fit beside the other choices goes off. Before
    /// this, the server switched it on and cancelled the race, so the loss
    /// was never counted (roadmap, 23 Dec 2026).
    #[test]
    fn a_split_models_step_is_counted_even_though_it_batches_anyway() {
        let slower = Race::judge(&[1.0; 5], &[2.0; 5], 0.01);
        let mut t = race("static-split");
        t.forced = true;
        // One sequence slower, a real loss: on anyway, and entered.
        assert!(t.decide(&slower, (0.02, 0.0)));
        assert_eq!(t.ledger.entries()[CAPTURED_STEP], 0.02);
        assert_eq!(saved(&t.key, &t.ledger), Some(true));
        // The others spend the budget: the same step no longer fits, and
        // batching does not overrule that.
        t.ledger.debit(KNOBS, 0.02);
        assert!(!t.decide(&slower, (0.02, 0.0)));
        assert!(!t.ledger.entries().contains_key(CAPTURED_STEP));
        // Unforced, the slower step was never on in the first place.
        let t = race("static-split-unforced");
        assert!(!t.decide(&slower, (0.0, 0.0)));
    }

    #[test]
    fn a_captured_step_trades_its_loss_against_its_gain() {
        let t = race("static-trade");
        let by = |pct: f64| Race::judge(&[1.0 + pct / 100.0; 5], &[1.0; 5], 0.01);
        assert!(!t.decide(&by(1.5), (0.02, 0.0)), "1.5% faster, 2% worse");
        assert!(t.decide(&by(2.5), (0.02, 0.0)));
        assert!(t.decide(&by(0.5), (0.0, 0.0)), "a tie goes to the faster arm");
    }

    #[test]
    fn a_saved_verdict_is_used_only_while_it_fits() {
        let t = race("static-saved");
        assert_eq!(saved(&t.key, &t.ledger), None);
        t.decide(&Race::judge(&[2.0; 5], &[1.0; 5], 0.01), (0.02, 0.0));
        // Another process: only what is on disk.
        let t = race("static-saved");
        assert_eq!(saved(&t.key, &t.ledger), Some(true));
        t.ledger.debit(KNOBS, 0.02);
        assert_eq!(saved(&t.key, &t.ledger), None);
        assert!(!t.ledger.entries().contains_key(CAPTURED_STEP));
        // From before losses were saved: on is measured again, off stands.
        t.ledger.debit(KNOBS, 0.0);
        crate::persist::write(&t.key, "1");
        assert_eq!(saved(&t.key, &t.ledger), None);
        crate::persist::write(&t.key, "0");
        assert_eq!(saved(&t.key, &t.ledger), Some(false));
    }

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
