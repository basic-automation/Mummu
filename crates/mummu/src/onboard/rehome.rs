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

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::tensor::{DType, Device, Tensor};

use super::ir::{Block, Graph, Head, MtpInput, PleNode, RoutedFfn};
use crate::nn::ExpertWeights;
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
    /// The whole weights of a pool row ([`crate::nn::ExpertPool::set_whole`]).
    Row(usize, ExpertWeights),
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
            Block::Ffn(p) => p.pool.has_whole(p.layer) && !p.pool.has_far(p.layer) && p.pool.whole_folds(p.layer).is_none(),
            Block::PosEmbed { .. } | Block::PosSlice(_) | Block::Conv(_) | Block::Conv1d(_) | Block::ConvT1d(_) | Block::Lstm { .. } => false,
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
    // A cut is where exactly one slot is read later.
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
        cut[i] = i == 0 || (!beside && live.iter().filter(|l| **l).count() == 1);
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
            row: nodes.clone().find_map(|i| if let Block::Routed(r) = &g.nodes[i].block { Some(r.layer) } else { None }),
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
            | Block::Mul
            | Block::Gelu
            | Block::Tap
            | Block::LogitSpan
            | Block::Narrow { .. }
            | Block::HcExpand { .. }
            | Block::HcCombine { .. }
            | Block::Rotate { .. }
            | Block::Transpose
            | Block::Features
            | Block::Expand { .. }
            | Block::Head(Head::Tied)
    )
}

/// Bytes a part's weights take on `device`.
#[must_use]
pub fn bytes(g: &Graph, part: &Part, device: &Device) -> u64 {
    let mut s = Size { bytes: 0, float: crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64, table: false };
    for i in part.nodes.clone().chain(part.table) {
        match &g.nodes[i].block {
            Block::Embed(e) => {
                s.table = true;
                e.visit(&mut s);
                s.table = false;
            }
            Block::RmsNorm(m) => m.visit(&mut s),
            Block::LayerNorm(m) => m.visit(&mut s),
            Block::Linear(m) | Block::Head(Head::Linear(m)) => m.visit(&mut s),
            Block::Attn { attn, .. } => attn.visit(&mut s),
            Block::Delta { net, .. } => net.visit(&mut s),
            Block::ShortConv { conv, .. } => conv.visit(&mut s),
            Block::HcMix(m) => m.visit(&mut s),
            Block::Ple(p) => p.block.visit(&mut s),
            Block::Indexer { indexer, .. } => {
                indexer.q_proj.visit(&mut s);
                indexer.k_proj.visit(&mut s);
            }
            Block::MtpInput(m) => {
                m.eh_proj.visit(&mut s);
                m.enorm.visit(&mut s);
                m.hnorm.visit(&mut s);
            }
            Block::Ffn(p) => {
                if let Some(w) = p.pool.whole_weights(p.layer) {
                    w.visit(&mut s);
                }
            }
            Block::Routed(r) => {
                r.router.visit(&mut s);
                if let Some(w) = r.pool.whole_weights(r.layer) {
                    w.visit(&mut s);
                }
            }
            _ => {}
        }
    }
    s.bytes
}

struct Size {
    bytes: u64,
    float: u64,
    /// Under a token table: a device holds it as floats, whatever the file has.
    table: bool,
}

impl ModuleVisitor for Size {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        let n: u64 = p.val().dims().iter().map(|&d| d as u64).product();
        self.bytes += match (kquant::site(&p.id), p.val().dtype()) {
            (Some(s), _) if !self.table => s.device_bytes(),
            (None, DType::QFloat(q)) => (n * q.value.size_bits() as u64).div_ceil(8) + n / 8,
            _ => n * self.float,
        };
    }
}

/// Copies weights to `to`.
struct Send<'a> {
    to: &'a Device,
    sites: SiteGuard,
    copies: &'a mut Copies,
    table: bool,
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
        if self.table {
            let t = crate::backend::persistent(self.to, || site.table_on(self.to));
            return Param::initialized(ParamId::new(), t.reshape(p.val().shape()));
        }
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
        let mut m = Send { to, sites: SiteGuard::default(), copies, table: false, failed: None };
        let mut new: Vec<(usize, Block)> = Vec::new();
        let mut rows: Vec<(usize, ExpertWeights)> = Vec::new();
        for i in part.nodes.clone().chain(part.table) {
            // A tied table inside the part's own run stays with the head's part.
            if part.table != Some(i) && matches!(g.nodes[i].block, Block::Embed(_)) && tied(g) {
                continue;
            }
            if let Some(b) = moved(&g.nodes[i].block, &mut m) {
                new.push((i, b));
            }
            let row = match &g.nodes[i].block {
                Block::Ffn(p) => Some((&p.pool, p.layer)),
                Block::Routed(r) => Some((&r.pool, r.layer)),
                _ => None,
            };
            if let Some((l, w)) = row.and_then(|(p, l)| Some((l, p.whole_weights(l)?))) {
                debug_assert!(rows.is_empty(), "one pool row a part");
                rows.push((l, w.map(&mut m)));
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
        home.push(Home::Row(l, pool.whole_weights(l).expect("it has whole weights")));
        pool.move_whole(l, w);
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
                    pool.move_whole(l, w);
                }
            }
        }
    }
    run_on(g, part, &crate::backend::cpu_device());
}

/// Name `device` as where `part`'s nodes run (and the gather from its table).
pub fn run_on(g: &mut Graph, part: &Part, device: &Device) {
    for i in part.nodes.clone().chain(part.table) {
        g.nodes[i].device = Some(device.clone());
    }
}

fn pool_at(g: &Graph, part: &Part) -> Option<Arc<crate::nn::ExpertPool>> {
    part.nodes.clone().find_map(|i| match &g.nodes[i].block {
        Block::Ffn(p) => Some(Arc::clone(&p.pool)),
        Block::Routed(r) => Some(Arc::clone(&r.pool)),
        _ => None,
    })
}

/// The node's own weights on the mapper's device; `None`: it has none.
fn moved(b: &Block, m: &mut Send<'_>) -> Option<Block> {
    Some(match b {
        Block::Embed(e) => {
            m.table = true;
            let e = e.clone().map(m);
            m.table = false;
            Block::Embed(e)
        }
        Block::RmsNorm(n) => Block::RmsNorm(n.clone().map(m)),
        Block::LayerNorm(n) => Block::LayerNorm(n.clone().map(m)),
        Block::Linear(l) => Block::Linear(l.clone().map(m)),
        Block::Head(Head::Linear(l)) => Block::Head(Head::Linear(l.clone().map(m))),
        Block::Attn { attn, kind, shape, rope, output_gate, state, had } => Block::Attn {
            attn: attn.clone().map(m),
            kind: *kind,
            shape: *shape,
            rope: *rope,
            output_gate: *output_gate,
            state: *state,
            had: had.clone(),
        },
        Block::Delta { net, cfg, state, had } => Block::Delta { net: net.clone().map(m), cfg: cfg.clone(), state: *state, had: had.clone() },
        Block::ShortConv { conv, kernel, state } => Block::ShortConv { conv: conv.clone().map(m), kernel: *kernel, state: *state },
        Block::HcMix(h) => Block::HcMix(h.clone().map(m)),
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
        Block::Routed(r) => Block::Routed(RoutedFfn {
            router: r.router.clone().map(m),
            n_experts: r.n_experts,
            top_k: r.top_k,
            route: r.route,
            pool: Arc::clone(&r.pool),
            layer: r.layer,
            shared_gate: r.shared_gate.clone().map(|p| m.map_float(p)),
        }),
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
        Block::Linear(m) | Block::Head(Head::Linear(m)) => m.visit(&mut c),
        Block::Attn { attn, .. } => attn.visit(&mut c),
        Block::Delta { net, .. } => net.visit(&mut c),
        Block::ShortConv { conv, .. } => conv.visit(&mut c),
        Block::HcMix(m) => m.visit(&mut c),
        Block::Routed(r) => r.router.visit(&mut c),
        _ => {}
    }
    if c.0 { Ok(()) } else { Err("a float weight did not land on the device".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One rule for every graph's token table: untied, it is a part of its
    /// own for the plan to weigh, routed graph or not; tied, it goes with the
    /// head.
    #[test]
    fn the_token_table_is_placed_like_any_other_weight() {
        let host = crate::backend::cpu_device();
        let table = |g: &Graph| g.nodes.iter().position(|n| matches!(n.block, Block::Embed(_))).expect("a table");
        let olmoe = crate::onboard::ingest::olmoe(&crate::models::olmoe::toy_for_tests(&host));
        let at = table(&olmoe);
        let p = parts(&olmoe);
        assert!(p[0].nodes.contains(&at) && p.iter().all(|x| x.table.is_none()), "{p:?}");
        assert!(bytes(&olmoe, &p[0], &host) > 0);

        let qwen2 = crate::onboard::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &host));
        let at = table(&qwen2);
        let p = parts(&qwen2);
        assert!(p.iter().all(|x| !x.nodes.contains(&at)), "{p:?}");
        assert_eq!(p.last().and_then(|x| x.table), Some(at), "{p:?}");
    }
}
