//! Moving a graph's non-expert weights between devices, a part at a time.
//!
//! A [`Part`] is a run of nodes with one value entering and one leaving it
//! (half a layer, the tail with the head): the smallest piece whose change
//! of device costs one crossing. [`parts`] finds them from the graph's own
//! data flow, so no block, layer or model is named.
//!
//! [`send`] copies a part's weights to a device and puts the copies in the
//! nodes; the weights it had stay behind as its home, and [`recall`] puts
//! them back, which needs neither an upload nor an allocation. A native
//! k-quant weight's home is the mapped file.
//!
//! A weight whose file keeps several precisions has its home in that file
//! ([`super::source`]): [`read_in`] is its one way in and out, onto either
//! device at any level, and no copy stays behind.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::tensor::{DType, Device, Tensor};

use super::ir::{Block, By, ExpertLayer, Graph, Head, MtpInput, PleNode, RouteLayer, Routed};
use super::source::Sources;
use crate::nn::{AlwaysOn, ExpertExec, ExpertPool};
use crate::nn::kquant::{self, SiteGuard};
use crate::quant::SchemeExt;

/// A run of nodes that is on one device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub nodes: Range<usize>,
    /// A node outside `nodes` whose weight this part computes with: the
    /// token table of a tied head.
    pub table: Option<usize>,
    /// The pool row routed by a node of this part.
    pub row: Option<usize>,
}

/// What a part's nodes held before [`send`].
enum Home {
    Block(usize, Block),
    /// What every token of a pool row runs.
    Row(usize, Always),
}

/// What every token of a pool row runs: its experts with a gate
/// ([`ExpertPool::always`]), those without ([`ExpertPool::plain_always`]) and
/// its bias.
struct Always {
    gated: Vec<AlwaysOn>,
    plain: Vec<Arc<dyn ExpertExec>>,
    bias: Option<Tensor<1>>,
}

impl Always {
    fn of(pool: &ExpertPool, l: usize) -> Self {
        Self { gated: pool.always(l), plain: pool.plain_always(l), bias: pool.bias(l) }
    }

    fn set(self, pool: &ExpertPool, l: usize) {
        pool.set_always(l, self.gated);
        pool.set_plain_always(l, self.plain);
        pool.set_bias(l, self.bias);
    }
}

/// A part that is away: its home, and the device sites that go with it.
pub struct Away {
    home: Vec<Home>,
    _sites: SiteGuard,
}

impl std::fmt::Debug for Away {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Away({} weights)", self.home.len())
    }
}

/// Weights shared by two parts are sent once: home id → the copy's.
pub type Copies = HashMap<ParamId, ParamId>;

fn tied(g: &Graph) -> bool {
    g.nodes.iter().any(|n| matches!(n.block, Block::Head(Head::Tied)))
}

/// Can every weight of `g` be moved? `Err` names the first block that cannot.
pub fn movable(g: &Graph) -> Result<(), String> {
    for n in &g.nodes {
        let ok = match &n.block {
            Block::PosEmbed { .. } | Block::PosSlice(_) => false,
            // Their experts are views of weights a move would leave behind.
            Block::Linear(_) | Block::Conv { .. } | Block::ConvT(_) | Block::Lstm { .. } | Block::AdaIn(_) | Block::AdaNorm(_) | Block::Stacks(_) | Block::Gated { .. } => false,
            _ => true,
        };
        if !ok {
            return Err(format!("a {} node cannot be moved", n.block.name()));
        }
    }
    Ok(())
}

/// `g`'s parts in order. An untied token table is one like any other: what
/// it is worth on the device is timed against the bytes it takes there. A
/// tied one goes with the head that computes with it.
#[must_use]
pub fn parts(g: &Graph) -> Vec<Part> {
    // A cut is where exactly one slot is read later. Rows every layer reads
    // are no part of that, nor is a choice of experts the layers of a block
    // read: each takes them where they are.
    let side: Vec<usize> = g.nodes.iter().filter(|n| matches!(n.block, Block::LayerRows(_) | Block::Route(_))).map(|n| n.output).collect();
    let mut live = vec![false; g.num_slots];
    let mut cut = vec![false; g.nodes.len() + 1];
    cut[0] = true;
    cut[g.nodes.len()] = true;
    for (i, n) in g.nodes.iter().enumerate().rev() {
        live[n.output] = false;
        n.inputs.iter().for_each(|&s| live[s] = true);
        // Before node `i`: an attention mask made by the node ahead of it
        // travels beside the slots.
        let beside = i > 0 && matches!(g.nodes[i - 1].block, Block::Indexer { .. });
        cut[i] = i == 0 || (!beside && live.iter().enumerate().filter(|(s, l)| **l && !side.contains(s)).count() == 1);
    }
    let table = g.nodes.iter().position(|n| matches!(n.block, Block::Embed(_)));
    let tied = tied(g);
    let mut out: Vec<Part> = Vec::new();
    let mut from = 0;
    for to in 1..=g.nodes.len() {
        if !cut[to] {
            continue;
        }
        let nodes = from..to;
        let head = nodes.clone().any(|i| matches!(g.nodes[i].block, Block::Head(Head::Tied)));
        let part = Part {
            table: table.filter(|_| head),
            row: nodes.clone().find_map(|i| g.nodes[i].block.routed().map(|r| r.layer)),
            nodes,
        };
        let weightless = part.table.is_none() && part.nodes.clone().all(|i| !weighs(&g.nodes[i].block) || Some(i) == table && tied);
        if part.nodes.clone().any(|i| Some(i) == table) && weightless {
            from = to;
            continue; // the gather, on the table's device
        }
        // Without weights of its own it goes where the next part goes.
        if weightless && to < g.nodes.len() {
            continue;
        }
        match out.last_mut() {
            Some(last) if weightless => last.nodes.end = to,
            _ => out.push(part),
        }
        from = to;
    }
    out
}

fn weighs(b: &Block) -> bool {
    !matches!(
        b,
        Block::Add
            | Block::Div
            | Block::Act(_)
            | Block::Sum
            | Block::Cat { .. }
            | Block::Repeat(_)
            | Block::ReflectLeft(_)
            | Block::Side(_)
            | Block::Tap
            | Block::LogitSpan
            | Block::Narrow { .. }
            | Block::HcExpand { .. }
            | Block::Scale(_)
            | Block::HcCombine { .. }
            | Block::Rotate { .. }
            | Block::Transpose
            | Block::Features
            | Block::Counts { .. }
            | Block::Expand
            | Block::Head(Head::Tied)
    )
}

/// Bytes a part's weights take on `device`.
#[must_use]
pub fn bytes(g: &Graph, part: &Part, device: &Device) -> u64 {
    bytes_at(g, part, device, super::source::EXACT)
}

/// [`bytes`] with the weights that are read from a file with several levels
/// at `rank`.
#[must_use]
pub fn bytes_at(g: &Graph, part: &Part, device: &Device, rank: u16) -> u64 {
    let float = crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64;
    let mut s = Size { bytes: 0, sources: g.sources.as_deref(), rank, device };
    for i in part.nodes.clone().chain(part.table) {
        visit(&g.nodes[i].block, &mut s);
        if let Block::Experts(p) = &g.nodes[i].block {
            s.bytes += p.pool.plain_always(p.layer).iter().map(|x| x.device_bytes()).sum::<u64>();
            s.bytes += p.pool.bias(p.layer).map_or(0, |b| b.dims()[0] as u64 * float);
        }
    }
    s.bytes
}

/// Every weight node `b` runs on, its pool row's whole weights included.
pub(crate) fn visit(b: &Block, v: &mut impl ModuleVisitor) {
    match b {
        Block::Embed(m) => m.visit(v),
        Block::RmsNorm(m) => m.visit(v),
        Block::LayerNorm(m) => m.visit(v),
        Block::Linear(m) => m.inner().visit(v),
        Block::Head(Head::Linear(m)) => m.visit(v),
        Block::Attn { attn, .. } => attn.visit(v),
        Block::Delta { net, .. } => net.visit(v),
        Block::ShortConv { conv, .. } => conv.visit(v),
        Block::HcMix(m) => m.visit(v),
        Block::Ple(p) => p.block.visit(v),
        Block::LayerRows(m) => m.visit(v),
        Block::LayerInput(m) => m.visit(v),
        Block::AltUpExpand(m) | Block::AltUpCollapse(m) => m.visit(v),
        Block::AltUpPredict(m) | Block::AltUpCorrect(m) => m.visit(v),
        Block::Laurel(m) => m.visit(v),
        Block::AltUpRows(m) => m.visit(v),
        Block::Indexer { indexer, .. } => {
            indexer.q_proj.visit(v);
            indexer.k_proj.visit(v);
        }
        Block::MtpInput(m) => {
            m.eh_proj.visit(v);
            m.enorm.visit(v);
            m.hnorm.visit(v);
        }
        Block::Experts(p) => {
            if let Some(r) = p.routed.router() {
                r.linear.visit(v);
            }
            p.pool.always(p.layer).iter().for_each(|a| a.visit(v));
        }
        Block::Route(r) => r.router.linear.visit(v),
        Block::Mlp(m) => m.visit(v),
        _ => {}
    }
}

/// The parameters `part` computes with.
pub(crate) fn ids(g: &Graph, part: &Part) -> Vec<ParamId> {
    struct Ids(Vec<ParamId>);
    impl ModuleVisitor for Ids {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            self.0.push(p.id);
        }
    }
    let mut v = Ids(Vec::new());
    for i in part.nodes.clone().chain(part.table) {
        visit(&g.nodes[i].block, &mut v);
        if let Block::Experts(p) = &g.nodes[i].block {
            for x in p.pool.plain_always(p.layer) {
                v.0.extend(x.param_ids());
            }
        }
    }
    v.0
}

struct Size<'a> {
    bytes: u64,
    sources: Option<&'a Sources>,
    rank: u16,
    device: &'a Device,
}

impl ModuleVisitor for Size<'_> {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        if let Some(b) = self.sources.and_then(|s| s.bytes(&p.id, self.rank, self.device)) {
            self.bytes += b;
            return;
        }
        let n: u64 = p.val().dims().iter().map(|&d| d as u64).product();
        self.bytes += match (kquant::site(&p.id), p.val().dtype()) {
            (Some(s), _) => s.device_bytes(),
            (None, DType::QFloat(q)) => (n * q.value.size_bits() as u64).div_ceil(8) + n / 8,
            // At the width it is stored at: a half-precision weight (an
            // image tower's) is half the float width, not the whole of it.
            (None, dtype) => n * dtype.size() as u64,
        };
    }
}

/// Copies weights to `to`.
struct Send<'a> {
    to: &'a Device,
    sites: SiteGuard,
    copies: &'a mut Copies,
    failed: Option<String>,
}

impl ModuleMapper for Send<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.failed.is_some() {
            return p;
        }
        let Some(site) = kquant::site(&p.id) else {
            let (t, to) = (p.val(), self.to);
            return Param::initialized(ParamId::new(), crate::backend::persistent(to, move || float_on(t, to)));
        };
        let shape = p.val().shape();
        // A weight two parts share is there once.
        if let Some(id) = self.copies.get(&p.id).filter(|id| kquant::site(id).is_some()) {
            return Param::initialized(*id, kquant::blank::<D>(self.to).expand(shape));
        }
        match kquant::resident(&[site], self.to, &mut self.sites) {
            Ok((_, mut ps)) => {
                let q = ps.pop().expect("one weight, one copy");
                self.copies.insert(p.id, q.id);
                Param::initialized(q.id, kquant::blank::<D>(self.to).expand(shape))
            }
            Err(e) => {
                self.failed = Some(e);
                p
            }
        }
    }
}

/// `t` on `to`, in the float type that device computes in; a quantized
/// tensor is packed again there from the same values
/// ([`crate::nn::moe::move_weight`] says why it does not move as it is).
fn float_on<const D: usize>(t: Tensor<D>, to: &Device) -> Tensor<D> {
    match t.dtype() {
        // Not with the scheme it has: how the values are stored differs by
        // backend, and a device's kernels read the host's as garbage
        // addresses.
        DType::QFloat(scheme) => {
            use crate::quant::QuantPolicy as P;
            let level = [P::Q8, P::Q4, P::Q2].into_iter().find(|p| p.scheme().is_some_and(|s| s.value == scheme.value));
            let f = crate::backend::move_to(t.dequantize(), to);
            match level {
                Some(p) => crate::quant::quantize_weight(p, f),
                None => f.cast(crate::backend::float_dtype(to)),
            }
        }
        // Kept in half precision on purpose (an image tower's matrices):
        // moving it does not widen it; the product does, when used.
        DType::F16 | DType::BF16 => crate::backend::move_to(t, to),
        _ => crate::backend::move_to(t, to).cast(crate::backend::float_dtype(to)),
    }
}

/// Copy `part`'s weights to `to` and let its nodes run on them. The upload
/// is confirmed first; on an error the part is as it was, at home.
///
/// # Errors
/// Something did not land on the device.
pub fn send(g: &mut Graph, part: &Part, to: &Device, copies: &mut Copies) -> Result<Away, String> {
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut m = Send { to, sites: SiteGuard::default(), copies, failed: None };
        let mut new: Vec<(usize, Block)> = Vec::new();
        let mut rows: Vec<(usize, Always)> = Vec::new();
        for i in part.nodes.clone().chain(part.table) {
            // A tied table inside the part's own run stays with the head's part.
            if part.table != Some(i) && matches!(g.nodes[i].block, Block::Embed(_)) && tied(g) {
                continue;
            }
            if let Some(b) = moved(&g.nodes[i].block, &mut m) {
                new.push((i, b));
            }
            // One layer run at several passes is there after the first.
            if let Block::Experts(p) = &g.nodes[i].block
                && rows.iter().all(|(l, _)| *l != p.layer)
            {
                let home = Always::of(&p.pool, p.layer);
                let there = Always {
                    gated: home.gated.iter().map(|a| a.map(&mut m)).collect(),
                    plain: home.plain.iter().map(|x| if x.resident_on(to) { Ok(Arc::clone(x)) } else { x.copy_to(to).ok_or("an expert every token runs did not land on the device") }).collect::<Result<_, _>>()?,
                    bias: home.bias.map(|b| crate::backend::persistent(to, move || float_on(b, to))),
                };
                rows.push((p.layer, there));
            }
        }
        if let Some(e) = m.failed.take() {
            return Err(e);
        }
        Device::sync(to).map_err(|e| format!("the upload did not land: {e:?}"))?;
        // Float weights: a failed allocation shows only when read.
        for (_, b) in &new {
            check(b)?;
        }
        Ok((new, rows, m.sites))
    }))
    .map_err(|_| "the upload failed on the device".to_string())??;
    let (new, rows, sites) = made;
    let mut home = Vec::new();
    for (l, w) in rows {
        let pool = pool_at(g, part).expect("the row came from it");
        home.push(Home::Row(l, Always::of(&pool, l)));
        w.set(&pool, l);
    }
    for (i, b) in new {
        home.push(Home::Block(i, std::mem::replace(&mut g.nodes[i].block, b)));
    }
    run_on(g, part, to);
    Ok(Away { home, _sites: sites })
}

/// Put `part`'s nodes back on the weights it left at home; the copies are
/// freed.
pub fn recall(g: &mut Graph, part: &Part, away: Away) {
    for h in away.home {
        match h {
            Home::Block(i, b) => g.nodes[i].block = b,
            Home::Row(l, w) => {
                if let Some(pool) = pool_at(g, part) {
                    w.set(&pool, l);
                }
            }
        }
    }
    run_on(g, part, &crate::backend::cpu_device());
}

/// Reads weights from a file with several levels, onto `to` at `rank`; any
/// other is copied there.
struct Read<'a> {
    from: &'a Sources,
    to: &'a Device,
    rank: u16,
    failed: Option<String>,
}

impl ModuleMapper for Read<'_> {
    fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.failed.is_some() {
            return p;
        }
        match self.from.read::<D>(&p.id, self.rank, p.val().dims(), self.to) {
            Some(Ok(t)) => Param::initialized(p.id, t),
            Some(Err(e)) => {
                self.failed = Some(e);
                p
            }
            None => {
                let (t, to) = (p.val(), self.to);
                Param::initialized(p.id, crate::backend::persistent(to, move || float_on(t, to)))
            }
        }
    }
}

/// Have `part` run on `to` with its weights read from `from` at `rank`.
/// Every weight is there and confirmed before the nodes take it and the
/// ones they had are dropped; on an error the part is as it was.
///
/// # Errors
/// A read that fails, or an upload that did not land.
pub fn read_in(g: &mut Graph, from: &Sources, part: &Part, to: &Device, rank: u16) -> Result<(), String> {
    let (new, row) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut m = Read { from, to, rank, failed: None };
        // A tied table inside the part's own run stays with the head's part.
        let theirs = |i: usize| part.table != Some(i) && matches!(g.nodes[i].block, Block::Embed(_)) && tied(g);
        let new: Vec<(usize, Block)> =
            part.nodes.clone().chain(part.table).filter(|i| !theirs(*i)).filter_map(|i| Some((i, moved(&g.nodes[i].block, &mut m)?))).collect();
        let row = part.nodes.clone().find_map(|i| {
            let Block::Experts(p) = &g.nodes[i].block else { return None };
            let gated = p.pool.always(p.layer);
            let plain = p.pool.plain_always(p.layer);
            if gated.is_empty() && plain.is_empty() {
                return None;
            }
            let new_gated: Vec<_> = gated.iter().map(|a| a.map(&mut m)).collect();
            let new_plain: Vec<_> = plain
                .iter()
                .map(|x| x.map_params(&mut |p| m.map_float(p), to).unwrap_or_else(|| Arc::clone(x)))
                .collect();
            Some((Arc::clone(&p.pool), p.layer, new_gated, new_plain))
        });
        if let Some(e) = m.failed.take() {
            return Err(e);
        }
        Device::sync(to).map_err(|e| format!("the upload did not land: {e:?}"))?;
        for (_, b) in &new {
            check(b)?;
        }
        Ok((new, row))
    }))
    .map_err(|_| "the upload failed on the device".to_string())??;
    if let Some((pool, l, gated, plain)) = row {
        if !gated.is_empty() {
            pool.set_always(l, gated);
        }
        if !plain.is_empty() {
            pool.set_plain_always(l, plain);
        }
    }
    for (i, b) in new {
        g.nodes[i].block = b;
    }
    run_on(g, part, to);
    Ok(())
}

/// Build what the host kernels keep beside each packed projection there (its
/// VNNI twin, a bounded head's row norms) now rather than on the first
/// token; returns how many had one to build.
pub fn warm_host(g: &Graph) -> usize {
    struct Warm(usize);
    impl Warm {
        /// Is `w` a packed host projection with a twin to build?
        fn packed(w: &Tensor<2>) -> bool {
            matches!(w.dtype(), DType::QFloat(_)) && crate::backend::is_flex(&w.device()) && w.dims()[0].is_multiple_of(32)
        }
    }
    impl ModuleVisitor for Warm {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if let Some(p) = (param as &dyn std::any::Any).downcast_ref::<Param<Tensor<2>>>() {
                let w = p.val();
                // One zero GEMV: the flex path builds and registers the twin.
                if Self::packed(&w) && crate::nn::try_q4s_gemv(&Tensor::<2>::zeros([1, w.dims()[0]], &w.device()), &w).is_some() {
                    self.0 += 1;
                }
            }
        }
    }
    if !crate::flex::registry::enabled() {
        return 0;
    }
    let mut warm = Warm(0);
    for n in &g.nodes {
        if let Block::Head(Head::Linear(h)) = &n.block
            && g.host.bounded_head()
        {
            let w = h.weight.val();
            if Warm::packed(&w) {
                let _ = crate::nn::try_q4s_head(&Tensor::<2>::zeros([1, w.dims()[0]], &w.device()), &w);
            }
        }
        visit(&n.block, &mut warm);
    }
    warm.0
}

/// Name `device` as where `part`'s nodes run (and the gather from its table).
pub fn run_on(g: &mut Graph, part: &Part, device: &Device) {
    for i in part.nodes.clone().chain(part.table) {
        g.nodes[i].device = Some(device.clone());
    }
}

fn pool_at(g: &Graph, part: &Part) -> Option<Arc<ExpertPool>> {
    part.nodes.clone().find_map(|i| if let Block::Experts(p) = &g.nodes[i].block { Some(Arc::clone(&p.pool)) } else { None })
}

/// The node's own weights on the mapper's device; `None`: it has none.
fn moved<M: ModuleMapper>(b: &Block, m: &mut M) -> Option<Block> {
    Some(match b {
        Block::Embed(e) => Block::Embed(e.clone().map(m)),
        Block::RmsNorm(n) => Block::RmsNorm(n.clone().map(m)),
        Block::LayerNorm(n) => Block::LayerNorm(n.clone().map(m)),
        Block::Head(Head::Linear(l)) => Block::Head(Head::Linear(l.clone().map(m))),
        Block::Attn { attn, kind, shape, rope, output_gate, state, had, window } => Block::Attn {
            attn: attn.clone().map(m),
            kind: *kind,
            shape: *shape,
            rope: rope.clone(),
            output_gate: *output_gate,
            state: *state,
            had: had.clone(),
            window: *window,
        },
        Block::Delta { net, cfg, state, had } => Block::Delta { net: net.clone().map(m), cfg: cfg.clone(), state: *state, had: had.clone() },
        Block::ShortConv { conv, kernel, state } => Block::ShortConv { conv: conv.clone().map(m), kernel: *kernel, state: *state },
        Block::HcMix(h) => Block::HcMix(h.clone().map(m)),
        Block::LayerRows(r) => Block::LayerRows(r.clone().map(m)),
        Block::LayerInput(l) => Block::LayerInput(l.clone().map(m)),
        Block::AltUpExpand(x) => Block::AltUpExpand(x.clone().map(m)),
        Block::AltUpCollapse(x) => Block::AltUpCollapse(x.clone().map(m)),
        Block::AltUpPredict(x) => Block::AltUpPredict(x.clone().map(m)),
        Block::AltUpCorrect(x) => Block::AltUpCorrect(x.clone().map(m)),
        Block::Laurel(x) => Block::Laurel(x.clone().map(m)),
        Block::AltUpRows(x) => Block::AltUpRows(x.clone().map(m)),
        Block::Ple(p) => Block::Ple(PleNode { block: p.block.clone().map(m), input: Arc::clone(&p.input), state: p.state, advance: p.advance }),
        Block::Indexer { indexer, state } => {
            let mut x = (**indexer).clone();
            x.q_proj = x.q_proj.map(m);
            x.k_proj = x.k_proj.map(m);
            Block::Indexer { indexer: Arc::new(x), state: *state }
        }
        Block::MtpInput(i) => Block::MtpInput(MtpInput {
            eh_proj: i.eh_proj.clone().map(m),
            enorm: i.enorm.clone().map(m),
            hnorm: i.hnorm.clone().map(m),
            streams: i.streams,
            hidden: i.hidden,
        }),
        Block::Experts(ExpertLayer { pool, layer, routed: r }) => Block::Experts(ExpertLayer {
            pool: Arc::clone(pool),
            layer: *layer,
            routed: Routed {
                n_experts: r.n_experts,
                top_k: r.top_k,
                by: match &r.by {
                    By::Router(own) => By::Router(own.map(m)),
                    By::Block { leader, ones } => By::Block { leader: *leader, ones: *ones },
                },
            },
        }),
        Block::Route(r) => Block::Route(RouteLayer { router: r.router.map(m), ..r.clone() }),
        Block::Mlp(mlp) => Block::Mlp(mlp.clone().map(m)),
        _ => return None,
    })
}

/// Read a word of every float weight of `b` back.
fn check(b: &Block) -> Result<(), String> {
    struct Back(bool);
    impl ModuleVisitor for Back {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            if kquant::site(&p.id).is_none() && !matches!(p.val().dtype(), DType::QFloat(_)) {
                let t = p.val();
                let last = t.dims().map(|d| d - 1..d);
                self.0 &= t.slice(last).into_data().convert::<f32>().try_into_vec::<f32>().is_ok_and(|v| v.len() == 1 && v[0].is_finite());
            }
        }
    }
    let mut c = Back(true);
    match b {
        Block::Embed(m) => m.visit(&mut c),
        Block::Head(Head::Linear(m)) => m.visit(&mut c),
        Block::Attn { attn, .. } => attn.visit(&mut c),
        Block::Delta { net, .. } => net.visit(&mut c),
        Block::ShortConv { conv, .. } => conv.visit(&mut c),
        Block::HcMix(m) => m.visit(&mut c),
        Block::LayerRows(m) => m.visit(&mut c),
        Block::LayerInput(m) => m.visit(&mut c),
        Block::AltUpExpand(m) | Block::AltUpCollapse(m) => m.visit(&mut c),
        Block::AltUpPredict(m) | Block::AltUpCorrect(m) => m.visit(&mut c),
        Block::Laurel(m) => m.visit(&mut c),
        Block::AltUpRows(m) => m.visit(&mut c),
        Block::Experts(p) => p.routed.router().into_iter().for_each(|r| r.linear.visit(&mut c)),
        Block::Route(r) => r.router.linear.visit(&mut c),
        Block::Mlp(m) => m.visit(&mut c),
        _ => {}
    }
    if c.0 { Ok(()) } else { Err("a float weight did not land on the device".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboard::toys::Toy;

    /// One rule for every graph's token table: untied, it is a part of its
    /// own for the plan to weigh, routed graph or not; tied, it goes with the
    /// head.
    #[test]
    fn the_token_table_is_placed_like_any_other_weight() {
        let host = crate::backend::cpu_device();
        let table = |g: &Graph| g.nodes.iter().position(|n| matches!(n.block, Block::Embed(_))).expect("a table");
        let routed = Toy::routed().graph(&host);
        let at = table(&routed);
        let p = parts(&routed);
        assert!(p[0].nodes.contains(&at) && p.iter().all(|x| x.table.is_none()), "{p:?}");
        assert!(bytes(&routed, &p[0], &host) > 0);

        let tied = Toy::tied().graph(&host);
        let at = table(&tied);
        let p = parts(&tied);
        assert!(p.iter().all(|x| !x.nodes.contains(&at)), "{p:?}");
        assert_eq!(p.last().and_then(|x| x.table), Some(at), "{p:?}");
    }
}
