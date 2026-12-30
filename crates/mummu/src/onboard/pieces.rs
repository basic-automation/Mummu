//! A decode step recorded in parts, for a graph the host has work in.
//!
//! A whole step can only be recorded where nothing leaves the device
//! ([`Graph::static_capturable`]). A model larger than the card is not that:
//! some experts of a layer run at home, the token table may be there, a
//! per-slot node keeps host state. Op by op, the nodes between those cost
//! about as much in launches as the experts themselves (Qwen4-35B: 0.7 to
//! 1.1 ms a layer for work the card does in 0.2).
//!
//! So the step is cut where the host comes in ([`plan`]), the pieces between
//! are recorded once each and replayed, and the host's part runs in between:
//!
//! - a routed layer with experts at home: the piece before it ends in the
//!   router and its top-k; the host queues the read of route and input,
//!   starts the residents' and always-on experts' recorded launch behind that copy, waits only
//!   for the copy, computes the others meanwhile and writes their sum where
//!   the next piece adds it ([`crate::nn::early_read::EarlyFloats`]). One
//!   transfer each way, the second only when an expert was at home. The
//!   read and the residents are queued before anything else the host owes
//!   that piece, and the sum stands behind a flag ([`SumFlag`]) that every
//!   way out of the host's part releases: the next piece is queued only
//!   over a sum that was written, and no expert changes places while the
//!   step's pieces are being queued
//!   ([`crate::nn::residency::QueuedPieces`]). Queueing the next pieces
//!   themselves ahead, the card waiting on that flag, needs a flag the
//!   card can wait on, which pinned CubeCL does not expose (ROADMAP
//!   stage b); until then stream order behind the sum's upload is the
//!   gate, and the host queues the next piece as soon as the sum is;
//! - a sparse-attention indexer while attention is dense: its key write
//!   is recorded with its neighbours and the host keeps the key after the
//!   replay. Once its rows select, the recordings are remade with the
//!   indexer left out, writing its mask row into a fixed buffer the
//!   recorded attention behind it reads;
//! - a per-layer embedding whose table is at home: the row depends on the
//!   token alone, so it is looked up at the start of the token into a
//!   fixed buffer and the rest of the node is recorded;
//! - any other node nothing can record: run op by op, its outputs copied
//!   into fixed buffers the next piece reads.
//!
//! The parts belong to a [`GraphStatic`] and hold for one key bucket, one
//! placement, one top-k and one route verdict.

use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicPtr, Ordering};

use burn::tensor::{Device, Int, Tensor, TensorData, Transaction};

use super::ir::{Block, ExpertLayer, Graph, Node, StateKind};
use super::run::{Exec, NodeState, Slots};
use super::static_step::{GraphStatic, StaticSteps};
use crate::capture::{StaticState as _, lock};
use crate::nn::static_kv::{StepInputs, overwrite};

/// How a node takes part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Nothing but tensors on the run device.
    Recorded,
    /// Routed there, some of its experts at home.
    Split,
    /// Run op by op.
    Plain,
}

/// A piece of the step.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    /// Nodes in one recording: `from`'s two sums first when it starts behind
    /// a split node, then `nodes`, then `to`'s routing when it ends before
    /// one.
    Recorded { from: Option<usize>, nodes: Range<usize>, to: Option<usize> },
    Plain(Range<usize>),
}

fn plan(kinds: &[Kind]) -> Vec<Piece> {
    let mut out = Vec::new();
    let (mut from, mut at) = (None, 0);
    while at < kinds.len() || from.is_some() {
        let run = |k: Kind| at + kinds[at..].iter().take_while(|x| **x == k).count();
        if from.is_none() && kinds[at] == Kind::Plain {
            let end = run(Kind::Plain);
            out.push(Piece::Plain(at..end));
            at = end;
            continue;
        }
        let end = run(Kind::Recorded);
        let to = (kinds.get(end) == Some(&Kind::Split)).then_some(end);
        out.push(Piece::Recorded { from, nodes: at..end, to });
        at = end + usize::from(to.is_some());
        from = to;
    }
    out
}

/// What a recorded piece leaves for the ones after it.
struct Left {
    slots: Vec<(usize, Tensor<3>)>,
    logits: Option<Tensor<2>>,
    routed: Option<Sent>,
    /// Indexer keys written in the piece, by node, for the host to keep.
    keys: Vec<(usize, Tensor<3>)>,
}

/// A split layer's routing.
struct Sent {
    /// `[1, hidden]`.
    x: Tensor<2>,
    /// `[1, 2k]`: weights, then expert ids.
    route: Tensor<2>,
    /// The same for the residents alone: weights (0 elsewhere), then slots.
    here: Option<Tensor<2>>,
}

/// A slot's value as a later piece finds it.
#[derive(Clone)]
enum Read {
    /// An output of a recording: every replay writes it where it is.
    Made(Tensor<3>),
    /// A buffer a [`Part::Plain`] fills, taken anew each time: a tensor kept
    /// here would share it, and it could not be written in place any more.
    Filled(Arc<Mutex<Tensor<3>>>),
}

type Reads = Vec<Option<Read>>;

fn slots_of(reads: &Reads) -> Slots {
    reads
        .iter()
        .map(|r| {
            r.as_ref().map(|r| match r {
                Read::Made(t) => t.clone(),
                Read::Filled(b) => lock(b).clone(),
            })
        })
        .collect()
}

type Recording<T> = burn::tensor::Graph<T, Box<dyn FnMut() -> T + Send>>;

enum Part {
    Recorded { step: Recording<Left>, split: Option<Split> },
    Plain { nodes: Range<usize>, reads: Reads, writes: Vec<(usize, Arc<Mutex<Tensor<3>>>)> },
}

/// The middle of a split layer.
struct Split {
    node: usize,
    /// The residents' share with the always-on experts' added, `[1, hidden]`:
    /// started before the host's part, so both run meanwhile.
    here: Option<Recording<Tensor<2>>>,
    /// `here` already added the always-on experts (and the layer's bias),
    /// so the piece behind must not add them again.
    always_here: bool,
    /// Route and input, queued for reading before the residents replay
    /// where the device allows it ([`crate::nn::early_read::EarlyFloats`]).
    read: Option<crate::nn::early_read::EarlyFloats>,
    /// The share from home, `[1, hidden]`, read by the next piece.
    home: Arc<Mutex<Tensor<2>>>,
    home_is_zero: bool,
    /// Whether this token's share from home was written ([`SumFlag`]):
    /// put back to pending before the routing piece replays, written by
    /// the host's part, checked before the piece behind it replays.
    flag: SumFlag,
}

/// The host's sum for one split layer, as a flag: pending while the host
/// owes it, written once the sum is queued where the next piece adds it,
/// failed where the host left without writing it. This is the flag stage
/// b would have the card wait on; pinned CubeCL exposes neither its
/// stream nor a buffer over outside memory, so today the waiter is the
/// host queueing the next piece, and stream order behind the upload
/// does the card's part. What the flag already buys is the contract: a
/// waiter is released however the host leaves — written, an error, a
/// panic — and never waits on a sum that is not coming, and the next
/// piece refuses a sum that was never written instead of adding the
/// last token's.
#[derive(Clone, Default)]
struct SumFlag(Arc<(Mutex<SumState>, Condvar)>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SumState {
    #[default]
    Pending,
    Written,
    Failed,
}

/// The host's part of a split layer, owing its flag a release: written
/// says the sum landed; dropped any other way — an error return, a
/// panic unwinding through the host's experts — the flag fails and every
/// waiter is released with that, so a host failure ends in an error,
/// not a hang.
#[must_use]
struct SumGuard(SumFlag);

impl SumFlag {
    /// A new token owes this sum again.
    fn reset(&self) {
        *lock(&self.0.0) = SumState::Pending;
    }

    fn release(&self, state: SumState) {
        *lock(&self.0.0) = state;
        self.0.1.notify_all();
    }

    fn state(&self) -> SumState {
        *lock(&self.0.0)
    }

    /// Wait for the host to leave, however it leaves. The waiter side of
    /// the flag: today's next piece is queued by the host itself and
    /// checks [`Self::state`] instead of waiting, so only the tests wait
    /// until a piece can be queued ahead of the sum.
    #[allow(dead_code)]
    fn wait(&self) -> SumState {
        let mut state = lock(&self.0.0);
        while *state == SumState::Pending {
            state = self.0.1.wait(state).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *state
    }

    fn guard(&self) -> SumGuard {
        SumGuard(self.clone())
    }
}

impl SumGuard {
    /// The sum is queued where the next piece adds it.
    fn written(self) {
        self.0.release(SumState::Written);
    }
}

impl Drop for SumGuard {
    fn drop(&mut self) {
        if self.0.state() == SumState::Pending {
            self.0.release(SumState::Failed);
        }
    }
}

/// The graph and state a recording's closure runs over: set while a step
/// runs, empty otherwise.
#[derive(Default)]
struct Under {
    graph: AtomicPtr<Graph>,
    st: AtomicPtr<GraphStatic>,
}

struct Set<'a>(&'a Under);

impl Drop for Set<'_> {
    fn drop(&mut self) {
        self.0.graph.store(std::ptr::null_mut(), Ordering::Release);
        self.0.st.store(std::ptr::null_mut(), Ordering::Release);
    }
}

impl Under {
    fn set<'a>(&'a self, g: &Graph, st: &mut GraphStatic) -> Set<'a> {
        self.graph.store(std::ptr::from_ref(g).cast_mut(), Ordering::Release);
        self.st.store(std::ptr::from_mut(st), Ordering::Release);
        Set(self)
    }

    fn with<R>(&self, f: impl FnOnce(&Graph, &mut GraphStatic) -> R) -> R {
        let (g, st) = (self.graph.load(Ordering::Acquire), self.st.load(Ordering::Acquire));
        assert!(!g.is_null() && !st.is_null(), "a recorded piece ran outside its step");
        // SAFETY: both are set only by `Under::set` for as long as `step`
        // holds the graph and, exclusively, the state; `step` itself touches
        // the state through here alone meanwhile, one call at a time, on one
        // thread.
        unsafe { f(&*g, &mut *st) }
    }
}

/// A step recorded in parts.
pub(super) struct Parts {
    /// The graph, its placement, top-k and route verdicts this holds for.
    of: Identity,
    under: Arc<Under>,
    tokens: Arc<Mutex<Tensor<2, Int>>>,
    positions: Arc<Mutex<Tensor<1, Int>>>,
    /// Per-layer row buffers, by node: looked up where the table lives at
    /// the start of the token, read by the recording that holds the node.
    rows: Vec<(usize, Arc<Mutex<Tensor<3>>>)>,
    pieces: Vec<Piece>,
    /// Past an indexer's dense limit: its attention records over the
    /// fixed mask buffer below instead of the causal mask.
    sparse: bool,
    /// One fixed mask buffer `[1, 1, 1, len]` per indexer node, made on
    /// the first sparse step of this bucket. The plain indexer piece
    /// writes its row in place; the recorded attention behind it reads
    /// the same buffer on every replay.
    masks: Vec<(usize, Arc<Mutex<Tensor<4>>>)>,
    /// The positions' tensors, recorded.
    inputs: Option<(Recording<Vec<StepInputs>>, Arc<StaticSteps>)>,
    parts: Vec<Part>,
    /// What they take on the device, once all are made.
    bytes: Option<super::place::Recordings>,
}

/// Parts kept, one per key bucket ([`crate::capture`] keeps as many whole
/// steps).
const KEPT: usize = 4;

/// The parts of a static state's step, per key bucket.
#[derive(Default)]
pub(super) struct Kept {
    parts: Vec<(usize, Parts)>,
    /// An indexer dropped keys once: the attention behind one is recorded
    /// over its indexer's fixed mask buffer, not the causal mask.
    sparse: bool,
    /// This device records nothing.
    off: bool,
    /// The [`identity`] recording in parts was found not to apply to.
    not_for: Option<Identity>,
}

impl Kept {
    /// The state's buffers are about to be replaced, or its weights moved.
    pub(super) fn clear(&mut self) {
        self.parts.clear();
    }

    /// Parts the newest step was recorded in.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn cuts(&self) -> usize {
        self.parts.last().map_or(0, |(_, p)| p.parts.len())
    }

    /// Steps run op by op from here on: the card has no room for recordings.
    pub(super) fn stop(&mut self) {
        self.clear();
        self.off = true;
    }
}

fn routed_rows(g: &Graph) -> impl Iterator<Item = &ExpertLayer> {
    g.nodes.iter().filter_map(|n| n.block.routed())
}

/// How often anything a recording of `g` holds has changed: each pool's count
/// only grows, so the sum tells any change.
pub(super) fn moves(g: &Graph) -> u64 {
    g.nodes.iter().map(|n| if let Block::Experts(p) = &n.block { p.pool.moves() } else { 0 }).sum()
}

/// What a recording depends on besides the state's buffers: the graph, how
/// often its experts have moved, how many of them run, and where each routed
/// layer's pool routes now. The verdict stands in it outright, not only
/// through the moves a change to card routing counts: settling on the host,
/// or reopening the race, moves no expert, and a race that settles after the
/// first steps still clears a recording made under the older verdict.
#[derive(PartialEq, Eq)]
struct Identity {
    graph: usize,
    moves: u64,
    top_k: usize,
    /// Per routed node, its pool's route verdict.
    verdicts: Vec<u8>,
}

fn identity(g: &Graph) -> Identity {
    let first = routed_rows(g).next();
    Identity {
        graph: std::ptr::from_ref(g) as usize,
        moves: moves(g),
        top_k: first.map_or(0, |r| r.pool.top_k(r.way().top_k)),
        verdicts: routed_rows(g).map(|r| r.pool.route_verdict()).collect(),
    }
}

/// Is all that every token of `r` runs on `device`: its experts with a gate
/// and without one, and its bias?
pub(super) fn always_on(r: &ExpertLayer, device: &Device) -> bool {
    r.pool.always(r.layer).iter().all(|a| a.on(device))
        && r.pool.plain_always(r.layer).iter().all(|x| x.resident_on(device))
        && r.pool.bias(r.layer).is_none_or(|b| b.device() == *device)
}

/// A per-layer embedding node split for a recording: its table is at home
/// and the rest of it runs on `device`, so the row is looked up at the
/// start of the token and only the rest is recorded.
fn split_rows<'a>(n: &'a Node, device: &Device) -> Option<&'a crate::nn::LayerRows> {
    match &n.block {
        Block::LayerRows(r)
            if n.device.as_ref().unwrap_or(device) == device
                && r.table.weight.val().device() != *device
                && r.proj.weight.val().device() == *device
                && r.norm.gamma.val().device() == *device =>
        {
            Some(r)
        }
        _ => None,
    }
}

/// Has an indexer of `g` reached the rows it selects among? Its cached
/// keys are the position of the next token, so this needs no read-back.
fn indexer_sparse(g: &Graph, st: &mut GraphStatic) -> bool {
    g.nodes.iter().any(|n| match &n.block {
        Block::Indexer { indexer, state } => {
            let NodeState::Index(ix) = st.slot_state(*state, 0) else { unreachable!("per-slot indexer") };
            ix.len(indexer.dim) >= indexer.keep()
        }
        _ => false,
    })
}

fn kinds(g: &Graph, device: &Device, sparse: bool) -> Vec<Kind> {
    g.nodes
        .iter()
        .map(|n| {
            if let Block::Indexer { indexer, .. } = &n.block {
                // While attention is dense the node is its key write
                // alone, and that records; selection is the host's, and
                // the recordings are remade for it (`indexer_sparse`):
                // past the dense limit the indexer stays with the host
                // and writes its mask row into a fixed buffer (see
                // `Parts::masks`), so the attention behind it records
                // either way, over the causal mask while dense and over
                // that buffer once sparse.
                let writes = !sparse && n.device.as_ref().unwrap_or(device) == device && indexer.k_proj.weight.val().device() == *device;
                return if writes { Kind::Recorded } else { Kind::Plain };
            }
            if split_rows(n, device).is_some() || g.recordable(n, device) {
                return Kind::Recorded;
            }
            match &n.block {
                Block::Experts(r)
                    if r.way().chosen_on(device)
                        && n.device.as_ref().unwrap_or(device) == device
                        && r.pool.bank(r.layer).is_none_or(|b| b.launches() && b.device() == device)
                        && always_on(r, device) =>
                {
                    Kind::Split
                }
                _ => Kind::Plain,
            }
        })
        .collect()
}

/// Can `g`'s step on `device` be recorded in parts, and is there something
/// to gain: enough nodes in a row that are not whole recordable already?
pub(super) fn applies(g: &Graph, device: &Device) -> bool {
    crate::nn::kquant::supported(device)
        && !crate::backend::is_flex(device)
        && g.static_form_ok(device)
        && !Graph::static_capturable(g, device)
        && kinds(g, device, false).iter().filter(|k| **k == Kind::Recorded).count() * 2 > g.nodes.len()
}

/// Slots read at or after node `from` before anything writes them again.
fn live(g: &Graph, from: usize) -> Vec<bool> {
    let (mut live, mut dead) = (vec![false; g.num_slots], vec![false; g.num_slots]);
    for n in &g.nodes[from..] {
        for &i in &n.inputs {
            live[i] |= !dead[i];
        }
        dead[n.output] = true;
    }
    live
}

/// Settle `f`'s kernels, record it and replay it once: recording runs
/// nothing, so until then its outputs hold whatever their memory held before.
/// What is made next reads them, and an expert's id read from there is an
/// address outside the bank (the device then fails for good).
fn settled<T: 'static>(device: &Device, mut f: Box<dyn FnMut() -> T + Send>) -> Recording<T> {
    for _ in 0..2 {
        let out = f();
        super::place::landed(device);
        drop(out);
    }
    let mut r = crate::capture::record(device, f);
    // Nothing is replayed over memory the device could not give.
    super::place::landed(device);
    // SAFETY: everything the closure read a moment ago is still there.
    unsafe { r.replay() };
    super::place::landed(device);
    r
}

fn record<T: 'static>(under: &Under, device: &Device, f: Box<dyn FnMut() -> T + Send>) -> Recording<T> {
    // As `capture::capture_rewound`: put back the state the runs advanced.
    let mark = under.with(|_, st| st.mark());
    let r = settled(device, f);
    under.with(|_, st| st.rewind(mark));
    let _ = Device::sync(device);
    r
}

/// Write a step's input into the buffer the recordings read.
///
/// # Panics
/// Something else holds the buffer: the write would go to a new one and every
/// replay would read the old step's input.
fn refresh<const D: usize>(buffer: &mut Tensor<D, Int>, at: [Range<usize>; D], new: &Tensor<D, Int>) {
    assert!(buffer.can_mut(), "a recording's input buffer is shared, so it cannot be written in place");
    buffer.inplace(|t| t.slice_assign(at, new.clone()));
}

fn fixed<const D: usize>(like: &Tensor<D>, device: &Device) -> Arc<Mutex<Tensor<D>>> {
    Arc::new(Mutex::new(Tensor::zeros(like.dims(), (device, like.dtype()))))
}

/// Run one decode step of `g` for one sequence, its recordable pieces
/// replayed. `None`: this step has to run op by op (nothing was run).
pub(super) fn step(g: &Graph, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, host: &[(u32, usize)], st: &mut GraphStatic, len: usize) -> Option<Tensor<2>> {
    let device = tokens.device();
    if st.kept.off || tokens.dims() != [1, 1] {
        return None;
    }
    super::place::follow(g);
    let of = identity(g);
    if st.kept.not_for.as_ref() == Some(&of) {
        return None;
    }
    let mut kept = std::mem::take(&mut st.kept);
    if kept.parts.iter().any(|(_, p)| p.of != of) {
        kept.clear();
        crate::backend::return_memory(&device);
    }
    // The dense recordings hold an indexer's key write alone. Once its
    // rows select, this step runs op by op and the next records the form
    // with the indexer left out, writing its mask row into the fixed
    // buffer the recorded attention behind it reads.
    if !kept.sparse && indexer_sparse(g, st) {
        kept.clear();
        kept.sparse = true;
        st.kept = kept;
        return None;
    }
    if kept.parts.is_empty() && !applies(g, &device) {
        kept.not_for = Some(of);
        st.kept = kept;
        return None;
    }
    // Every bucket is a set of recordings, each with its own working memory.
    // Where the card has no room for one more, a longer bucket serves (a step
    // looks at no key past its position), else one that holds the whole state
    // replaces them all.
    let len = if kept.parts.is_empty() || kept.parts.iter().any(|(l, _)| *l == len) || super::place::room_to_record(g) {
        len
    } else if let Some(l) = kept.parts.iter().map(|(l, _)| *l).filter(|l| *l > len).min() {
        l
    } else {
        kept.clear();
        crate::backend::return_memory(&device);
        st.shape().1.max(len)
    };
    let at = kept.parts.iter().position(|(l, _)| *l == len).unwrap_or_else(|| {
        if kept.parts.len() == KEPT {
            kept.parts.remove(0);
            crate::backend::return_memory(&device);
        }
        kept.parts.push((
            len,
            Parts {
                of,
                under: Arc::default(),
                tokens: Arc::new(Mutex::new(Tensor::zeros([1, 1], (&device, tokens.dtype())))),
                positions: Arc::new(Mutex::new(Tensor::zeros([1], (&device, positions.dtype())))),
                rows: g
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(|(ni, n)| {
                        let r = split_rows(n, &device)?;
                        let w = r.table.weight.val().dims()[1];
                        Some((ni, Arc::new(Mutex::new(Tensor::zeros([1, 1, w], (&device, r.table.weight.val().dtype()))))))
                    })
                    .collect(),
                pieces: plan(&kinds(g, &device, kept.sparse)),
                sparse: kept.sparse,
                masks: Vec::new(),
                inputs: None,
                parts: Vec::new(),
                bytes: None,
            },
        ));
        kept.parts.len() - 1
    });
    let run = {
        let p = &mut kept.parts[at].1;
        let under = Arc::clone(&p.under);
        let _set = under.set(g, st);
        let before = p.parts.is_empty().then(|| crate::backend::persistent_memory(&device)).flatten();
        let ran = p.run(g, tokens, positions, host, len, &device);
        if let (Some(before), Ran::Logits(_)) = (before, &ran) {
            let _ = Device::sync(&device);
            let took = crate::backend::persistent_memory(&device).map_or(0, |now| now.saturating_sub(before));
            if crate::trace::on("place") {
                eprintln!("[place] a decode step recorded in {} parts takes {} MiB", p.parts.len(), took >> 20);
            }
            p.bytes = super::place::note_recorded(g, took);
        }
        ran
    };
    let out = match run {
        Ran::Logits(y) => Some(y),
        Ran::NoRecordings => {
            kept.clear();
            kept.off = true;
            None
        }
        Ran::Sparse(y) => {
            kept.clear();
            kept.sparse = true;
            Some(y)
        }
    };
    st.kept = kept;
    out
}

enum Ran {
    Logits(Tensor<2>),
    /// The device has no recordings; nothing has run.
    NoRecordings,
    /// An indexer asked for its own mask: the step was finished op by op.
    Sparse(Tensor<2>),
}

impl Parts {
    fn run(&mut self, g: &Graph, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, host: &[(u32, usize)], len: usize, device: &Device) -> Ran {
        // No expert changes places while this step's pieces are being
        // queued against the pools' banks: a route already made on the
        // card and the host's share of it must name the same residents.
        // `follow` exchanges between steps, before this is held.
        let _queued: Vec<crate::nn::residency::QueuedGuard> = {
            let mut pools: Vec<Arc<crate::nn::ExpertPool>> = Vec::new();
            for r in routed_rows(g) {
                if pools.iter().all(|pool| !Arc::ptr_eq(pool, &r.pool)) {
                    pools.push(Arc::clone(&r.pool));
                }
            }
            pools.iter().map(|pool| pool.queueing_pieces()).collect()
        };
        refresh(&mut lock(&self.tokens), [0..1, 0..1], tokens);
        refresh(&mut lock(&self.positions), [0..1], positions);
        // The per-layer rows depend on the token alone: look them up where
        // the table lives now, into the buffers the recordings read.
        for (ni, buf) in &self.rows {
            let Block::LayerRows(r) = &g.nodes[*ni].block else { unreachable!("a row buffer's node") };
            overwrite(&mut lock(buf), r.row(lock(&self.tokens).clone()).to_device(device));
        }
        let rows: Vec<(usize, Tensor<3>)> = self.rows.iter().map(|(n, b)| (*n, lock(b).clone())).collect();
        let under = Arc::clone(&self.under);
        // Stores on other devices are read by plain nodes only.
        let elsewhere = |st: &GraphStatic| -> Vec<Option<StepInputs>> {
            st.kv_stores_with(|d, kv| (d != device).then(|| kv.step_inputs(&positions.clone().to_device(d), len)))
        };
        if self.inputs.is_none() {
            let (u, ps, d) = (Arc::clone(&under), Arc::clone(&self.positions), device.clone());
            let rec = record(
                &under,
                device,
                Box::new(move || {
                    u.with(|_, st| {
                        // A copy: the inputs keep the positions they were made
                        // from, and the buffer the recording reads could then
                        // no longer be written in place.
                        let p = lock(&ps).clone().add_scalar(0);
                        st.kv_stores_with(|at, kv| (*at == d).then(|| kv.step_inputs(&p, len))).into_iter().flatten().collect::<Vec<_>>()
                    })
                }),
            );
            if !rec.is_hardware() {
                return Ran::NoRecordings;
            }
            let steps = self.steps(rec.output(), under.with(|_, st| elsewhere(st)));
            self.inputs = Some((rec, Arc::new(steps)));
        }
        let (rec, steps) = self.inputs.as_mut().expect("recorded above");
        // SAFETY: the positions buffer and the state's tables outlive the
        // recording (this and the state own them), everything is on this
        // thread's stream, and the state's buffers are replaced only after
        // `Kept::clear`.
        unsafe { rec.replay() };
        let steps = Arc::clone(steps);
        let plain = {
            let there = under.with(|_, st| elsewhere(st));
            if there.iter().all(Option::is_none) { Arc::clone(&steps) } else { Arc::new(self.steps(self.inputs.as_ref().expect("recorded above").0.output(), there)) }
        };
        if self.sparse && self.masks.is_empty() {
            for (i, n) in g.nodes.iter().enumerate() {
                if matches!(n.block, Block::Indexer { .. }) {
                    let nd = n.device.as_ref().unwrap_or(device);
                    let buf = Tensor::<4>::zeros([1, 1, 1, len], (nd, crate::backend::float_dtype(nd)));
                    self.masks.push((i, Arc::new(Mutex::new(buf))));
                }
            }
        }
        let masks = self.masks.clone();
        let mut logits = None;
        for i in 0..self.pieces.len() {
            // The piece behind a split layer adds the host's sum: queue it
            // only over a sum this token's host part wrote. Pending means
            // that part never ran, failed that it left without writing;
            // either is an error here, not a wait and not last token's sum.
            if matches!(self.pieces[i], Piece::Recorded { from: Some(_), .. }) {
                let Some(Part::Recorded { split: Some(behind), .. }) = self.parts.get(i - 1) else { unreachable!("a split layer ends the piece before") };
                let sum = behind.flag.state();
                assert!(sum == SumState::Written, "the piece behind a split layer would add a sum the host never wrote ({sum:?})");
            }
            if i == self.parts.len() {
                let part = self.make(g, i, &steps, host, device);
                self.parts.push(part);
            }
            match &mut self.parts[i] {
                Part::Recorded { step, split } => {
                    if let Some(s) = split.as_mut() {
                        s.flag.reset();
                    }
                    // SAFETY: as above; the pieces' inputs are outputs of
                    // earlier recordings and buffers `self` owns, the
                    // weights live in `g` and its pool's banks, which
                    // `identity` watches.
                    let left = {
                        let _s = crate::prof::scope("step.replay");
                        unsafe { step.replay() }
                    };
                    logits = left.logits.clone();
                    // Queue the split layer's read and residents first,
                    // before anything else the host owes this piece: the
                    // card then goes routing, copy, residents while the
                    // host does the bookkeeping below, instead of idling
                    // behind it, and the copy is in flight while it runs.
                    let started = match (split.as_mut(), &left.routed) {
                        (Some(s), Some(sent)) => Some((g.nodes[s.node].block.routed().expect("a split node routes"), s.start(sent))),
                        _ => None,
                    };
                    // The indexer keys this piece wrote, kept for the rows
                    // that will select among them. A copy each: the
                    // recording's buffer is overwritten by the next replay.
                    let keys = left.keys.clone();
                    if !keys.is_empty() {
                        under.with(|g, st| {
                            for (ni, k) in keys {
                                let Block::Indexer { indexer, state } = &g.nodes[ni].block else { unreachable!("a key's node") };
                                let NodeState::Index(ix) = st.slot_state(*state, 0) else { unreachable!("per-slot indexer") };
                                indexer.push_pending(ix, k.add_scalar(0.0));
                            }
                        });
                    }
                    if let (Some(s), Some((r, started))) = (split.as_mut(), started) {
                        s.finish(r, started, device);
                    }
                }
                Part::Plain { nodes, reads, writes } => {
                    let _s = crate::prof::scope("step.plain");
                    let mut slots = slots_of(reads);
                    let (tk, ps) = (lock(&self.tokens).clone(), lock(&self.positions).clone());
                    let (out, sparse) = under.with(|g, st| {
                        let mut cx = Exec::Static { tokens: &tk, positions: &ps, host, steps: &plain, st, sparse: None, masks: &masks, keys: None, rows: &rows };
                        let out = g.walk_part(&mut cx, device, &mut slots, nodes.clone());
                        let Exec::Static { sparse, .. } = cx else { unreachable!() };
                        (out, sparse)
                    });
                    if let Some(y) = out {
                        logits = Some(y);
                    }
                    if sparse.is_some() && !self.sparse {
                        // First sparse mask: the recordings hold the causal
                        // mask, so the rest of this step reads the indexer's
                        // mask op by op and the next step records over the
                        // fixed buffers. Once sparse, the plain indexer has
                        // written its buffer and the recorded attention
                        // behind it replays over it.
                        let from = nodes.end;
                        let y = under.with(|g, st| {
                            let mut cx = Exec::Static { tokens: &tk, positions: &ps, host, steps: &plain, st, sparse, masks: &masks, keys: None, rows: &rows };
                            g.walk_part(&mut cx, device, &mut slots, from..g.nodes.len())
                        });
                        return Ran::Sparse(y.expect("a causal-LM graph ends in a head"));
                    }
                    for (s, buf) in writes {
                        let y = slots[*s].take().expect("a live slot was written");
                        overwrite(&mut lock(buf), if y.device() == *device { y } else { y.to_device(device) });
                    }
                }
            }
        }
        Ran::Logits(logits.expect("a causal-LM graph ends in a head"))
    }

    /// The recorded inputs, with those of the stores `there`.
    fn steps(&self, here: &[StepInputs], there: Vec<Option<StepInputs>>) -> StaticSteps {
        let mut here = here.iter();
        StaticSteps { steps: there.into_iter().map(|s| s.unwrap_or_else(|| here.next().expect("one per store here").clone())).collect() }
    }

    /// The values every slot has when piece `i` starts, in fixed buffers.
    fn entering(&self, g: &Graph, i: usize) -> Reads {
        let mut slots: Reads = vec![None; g.num_slots];
        for p in &self.parts[..i] {
            match p {
                Part::Recorded { step, .. } => step.output().slots.iter().for_each(|(s, t)| slots[*s] = Some(Read::Made(t.clone()))),
                Part::Plain { writes, .. } => writes.iter().for_each(|(s, t)| slots[*s] = Some(Read::Filled(Arc::clone(t)))),
            }
        }
        slots
    }

    /// Slots piece `i` writes that something after it reads.
    fn leaving(&self, g: &Graph, i: usize) -> Vec<usize> {
        let (mut written, end) = match &self.pieces[i] {
            Piece::Plain(r) => (r.clone().map(|n| g.nodes[n].output).collect::<Vec<_>>(), r.end),
            Piece::Recorded { from, nodes, .. } => (from.iter().copied().chain(nodes.clone()).map(|n| g.nodes[n].output).collect(), nodes.end),
        };
        written.sort_unstable();
        written.dedup();
        let live = live(g, end);
        written.retain(|&s| live[s]);
        written
    }

    fn make(&self, g: &Graph, i: usize, steps: &Arc<StaticSteps>, host: &[(u32, usize)], device: &Device) -> Part {
        let under = &self.under;
        let leaving = self.leaving(g, i);
        if crate::trace::on("parts") {
            let _ = Device::sync(device);
            eprintln!("[parts] making {i} of {}: {:?}, {:?} MiB free", self.pieces.len(), self.pieces[i], crate::vram::memory().map(|m| m.free >> 20));
        }
        match self.pieces[i].clone() {
            Piece::Plain(nodes) => {
                let live = live(g, nodes.start);
                let mut reads = self.entering(g, i);
                reads.iter_mut().zip(live).for_each(|(s, l)| {
                    if !l {
                        *s = None;
                    }
                });
                // The shapes of a step's values are those of its inputs: one
                // row of the residual's width, which only a run can tell.
                let shapes = self.shapes(g, &nodes, &reads, &leaving, steps, host, device);
                Part::Plain { nodes, reads, writes: leaving.into_iter().zip(shapes).collect() }
            }
            Piece::Recorded { from, nodes, to } => {
                // What the split layer behind left: its input, and both sums.
                let behind = from.map(|n| {
                    let Some(Part::Recorded { step, split: Some(s) }) = self.parts.last() else { unreachable!("a split layer ends a recorded piece") };
                    let sent = step.output().routed.as_ref().expect("it routed");
                    (n, sent.x.clone(), s.here.as_ref().map(|h| h.output().clone()), Arc::clone(&s.home), s.always_here)
                });
                let start = from.unwrap_or(nodes.start);
                let live = live(g, start);
                // The split node's own input is not read again by it.
                let mut reads = self.entering(g, i);
                reads.iter_mut().zip(live).for_each(|(s, l)| {
                    if !l {
                        *s = None;
                    }
                });
                let table = to.and_then(|n| {
                    let r = g.nodes[n].block.routed().expect("a split node routes");
                    r.pool.bank(r.layer).and_then(|b| b.table().cloned())
                });
                // Sparse: an attention in this piece behind an indexer reads
                // that indexer's fixed mask buffer, which the plain piece
                // before this one has just written. The buffer handle is
                // cloned inside the closure, never held by it, so the plain
                // piece can still write it in place.
                let preset = self.sparse.then(|| {
                    let attn = nodes.clone().find(|&n| matches!(g.nodes[n].block, Block::Attn { .. }))?;
                    let ix = (0..attn).rev().find_map(|j| match &g.nodes[j].block {
                        Block::Indexer { .. } => Some(Some(j)),
                        Block::Attn { .. } => Some(None),
                        _ => None,
                    })??;
                    self.masks.iter().find(|(node, _)| *node == ix).map(|(_, buf)| Arc::clone(buf))
                }).flatten();
                let masks = self.masks.clone();
                let (u, tk, ps, st_in, d, last) = (Arc::clone(under), Arc::clone(&self.tokens), Arc::clone(&self.positions), Arc::clone(steps), device.clone(), leaving);
                let row_bufs = self.rows.clone();
                let host = host.to_vec();
                let step = record(
                    under,
                    device,
                    Box::new(move || {
                        u.with(|g, st| {
                            let mut slots = slots_of(&reads);
                            if let Some((n, x, here, home, always_here)) = &behind {
                                let node = &g.nodes[*n];
                                let r = node.block.routed().expect("a split node routes");
                                let y = joined(r, x, here.as_ref(), home, *always_here);
                                let w = y.dims()[1];
                                slots[node.output] = Some(y.reshape([1, 1, w]));
                            }
                            let (tk, ps) = (lock(&tk).clone(), lock(&ps).clone());
                            // Taken anew each call, as a plain piece's
                            // buffers are: the row buffer is written in
                            // place at the start of every token.
                            let rows: Vec<(usize, Tensor<3>)> = row_bufs.iter().map(|(n, b)| (*n, lock(b).clone())).collect();
                            let mut keys = Vec::new();
                            let sparse = preset.as_ref().map(|buf| lock(buf).clone());
                            let mut cx = Exec::Static { tokens: &tk, positions: &ps, host: &host, steps: &st_in, st, sparse, masks: &masks, keys: Some(&mut keys), rows: &rows };
                            let logits = g.walk_part(&mut cx, &d, &mut slots, nodes.clone());
                            let routed = to.map(|n| route(g, n, &slots, table.as_ref()));
                            // A value that is a view of a buffer or of another
                            // slot gets a buffer of its own: what a recording
                            // leaves is held for good.
                            let own = |t: Tensor<3>| if t.can_mut() { t } else { t.add_scalar(0.0) };
                            let left = last.iter().map(|&s| (s, own(slots[s].take().expect("a live slot was written")))).collect();
                            let keys = keys.into_iter().map(|(n, k)| (n, own(k))).collect();
                            Left { slots: left, logits, routed, keys }
                        })
                    }),
                );
                let split = to.map(|node| {
                    let r = g.nodes[node].block.routed().expect("a split node routes");
                    let sent = step.output().routed.as_ref().expect("it routed");
                    Split::new(r, node, sent, device)
                });
                Part::Recorded { step, split }
            }
        }
    }

    /// Fixed buffers for the slots `leaving` a plain piece, by running it
    /// once and putting the state back.
    fn shapes(&self, g: &Graph, nodes: &Range<usize>, reads: &Reads, leaving: &[usize], steps: &Arc<StaticSteps>, host: &[(u32, usize)], device: &Device) -> Vec<Arc<Mutex<Tensor<3>>>> {
        let _ = g;
        self.under.with(|g, st| {
            let mark = st.mark();
            let mut slots = slots_of(reads);
            let (tk, ps) = (lock(&self.tokens).clone(), lock(&self.positions).clone());
            let rows: Vec<(usize, Tensor<3>)> = self.rows.iter().map(|(n, b)| (*n, lock(b).clone())).collect();
            let mut cx = Exec::Static { tokens: &tk, positions: &ps, host, steps, st, sparse: None, masks: &self.masks, keys: None, rows: &rows };
            let _ = g.walk_part(&mut cx, device, &mut slots, nodes.clone());
            let Exec::Static { st, .. } = cx else { unreachable!() };
            st.rewind(mark);
            leaving.iter().map(|&s| fixed(slots[s].as_ref().expect("a live slot was written"), device)).collect()
        })
    }
}

/// Route the split layer `node` over `slots`.
fn route(g: &Graph, node: usize, slots: &Slots, table: Option<&Tensor<2, Int>>) -> Sent {
    let n = &g.nodes[node];
    let r = n.block.routed().expect("a split node routes");
    let x = slots[n.inputs[0]].clone().expect("slot written");
    let [b, t, e] = x.dims();
    // Buffers of their own: a slot's may be written again by a later piece.
    let route = n.inputs.get(1).map(|&s| slots[s].clone().expect("slot written").flatten(0, 1).add_scalar(0.0));
    sent(r, x.reshape([b * t, e]).add_scalar(0.0), route, table)
}

/// `x`, `r`'s input, routed: as `route` says, the choice made for it, when
/// `r` follows another layer. `table`: its residents' ([`crate::nn::residency::RowBank::table`]).
fn sent(r: &ExpertLayer, x: Tensor<2>, route: Option<Tensor<2>>, table: Option<&Tensor<2, Int>>) -> Sent {
    // Priced alone, the choice is given: the router is the trunk part's.
    let choice = match (&route, super::run::experts_only()) {
        (Some(route), true) => crate::nn::Choice::Made(route),
        _ => r.way().choice(&r.pool, route.as_ref()).expect("checked by `kinds`"),
    };
    let (k, route) = (choice.k(), choice.on_card(&x));
    let here = table.map(|table| {
        // One launch where the card takes it; the chain below elsewhere.
        if let Some(here) = crate::nn::hyper_gpu::slot_weights(&route, table, k) {
            return here;
        }
        // The bank's own table, which an exchange of experts rewrites.
        let e = table.dims()[1];
        let ids = route.clone().slice([0..1, k..2 * k]).reshape([k]).int();
        let at = table.clone().cast(burn::tensor::IntDType::I32).reshape([e]).float().select(0, ids);
        let w = route.clone().slice([0..1, 0..k]).reshape([k]).mul(at.clone().clamp_max(1.0));
        Tensor::cat(vec![w, at.sub_scalar(1.0).clamp_min(0.0)], 0).reshape([1, 2 * k])
    });
    Sent { x, route, here }
}

/// A split layer's output from both sums. Its always-on experts are added
/// here unless `always_here`: the residents' recording already ran them,
/// beside the host's experts instead of after them.
fn joined(r: &ExpertLayer, x: &Tensor<2>, here: Option<&Tensor<2>>, home: &Mutex<Tensor<2>>, always_here: bool) -> Tensor<2> {
    let home = lock(home).clone();
    let sum = match here {
        Some(y) => y.clone().add(home),
        None => home.add_scalar(0.0),
    };
    if always_here { sum } else { super::run::with_always(r, x.clone(), sum, true) }
}

/// Seconds `r` takes a token as a recorded step runs it: over `xs` in a row,
/// each waiting for the one before it, in one recording when every expert is
/// on the card and cut where the host comes in when some are not. The median
/// of a few passes, `cold` run before each; `None`: no recorded step of this
/// device holds this row.
pub(super) fn time_row(r: &ExpertLayer, xs: &[Tensor<3>], cold: &dyn Fn()) -> Option<f64> {
    let device = xs.first()?.device();
    let bank = r.pool.bank(r.layer);
    let there = r.way().chosen_on(&device)
        && !crate::backend::is_flex(&device)
        && crate::nn::kquant::supported(&device)
        && bank.as_ref().is_none_or(|b| b.launches() && *b.device() == device)
        && always_on(r, &device);
    if !there {
        return None;
    }
    // The pieces below are queued against the pool's bank as a step's
    // are: no exchange under them while the row is timed.
    let _queued = r.pool.queueing_pieces();
    let r = Arc::new(r.clone());
    let xs: Vec<Tensor<2>> = xs.iter().map(|x| x.clone().flatten(0, 1)).collect();
    // A choice for each, made ahead: a row is priced for its experts alone,
    // its router with the trunk part ([`super::run::ExpertsOnly`]).
    let made: Vec<Option<Tensor<2>>> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| match r.way().router() {
            Some(router) => Some(crate::nn::route_rows(&router.linear, &router.gate, x.clone(), r.way().n_experts, r.pool.top_k(r.way().top_k))),
            None => made_for(&r, 1, i, &device),
        })
        .collect();
    let after = |x: &Tensor<2>, y: Tensor<2>| x.clone().add(y.cast(x.dtype()).mul_scalar(1e-12f32));
    let n = xs.len() as f64;
    let median = |mut pass: Box<dyn FnMut() + '_>| {
        (0..2).for_each(|_| pass());
        let mut s: Vec<f64> = (0..5)
            .map(|_| {
                cold();
                let t = std::time::Instant::now();
                pass();
                t.elapsed().as_secs_f64() / n
            })
            .collect();
        s.sort_by(f64::total_cmp);
        s[s.len() / 2]
    };
    if let Some(bank) = bank.as_ref().filter(|b| b.whole()).cloned() {
        let mut all = settled(
            &device,
            Box::new(move || {
                let mut y = xs[0].clone().zeros_like();
                for (x, made) in xs.iter().zip(&made) {
                    let s = sent(&r, after(x, y), made.clone(), None);
                    let sum = residents(&bank, &s.x, &s.route, r.pool.top_k(r.way().top_k));
                    y = super::run::with_always(&r, s.x, sum, true);
                }
                y
            }),
        );
        // SAFETY: the closure owns what it reads; one stream, one thread.
        return all.is_hardware().then(|| median(Box::new(|| landed(unsafe { all.replay() }))));
    }
    let table = bank.and_then(|b| b.table().cloned());
    let mut steps: Vec<(Recording<Sent>, Split)> = Vec::new();
    let behind = |steps: &[(Recording<Sent>, Split)]| {
        steps.last().map(|(step, s)| (step.output().x.clone(), s.here.as_ref().map(|h| h.output().clone()), Arc::clone(&s.home), s.always_here))
    };
    for (x, made) in xs.into_iter().zip(made) {
        let (last, r2, table) = (behind(&steps), Arc::clone(&r), table.clone());
        let step = settled(
            &device,
            Box::new(move || {
                let x = match &last {
                    Some((at, here, home, always_here)) => after(&x, joined(&r2, at, here.as_ref(), home, *always_here)),
                    None => x.clone().add_scalar(0.0),
                };
                sent(&r2, x, made.clone(), table.as_ref())
            }),
        );
        if !step.is_hardware() {
            return None;
        }
        let split = Split::new(&r, 0, step.output(), &device);
        steps.push((step, split));
    }
    let (at, here, home, always_here) = behind(&steps)?;
    let r2 = Arc::clone(&r);
    let mut end = settled(&device, Box::new(move || joined(&r2, &at, here.as_ref(), &home, always_here)));
    Some(median(Box::new(|| {
        for (step, split) in &mut steps {
            // SAFETY: every recording reads its closure's tensors, outputs of
            // the ones before it and `split`'s buffers: all alive here.
            split.middle(&r, unsafe { step.replay() }, &device);
        }
        landed(unsafe { end.replay() });
    })))
}

/// A choice for `rows` rows of a layer timed on its own, when it has no
/// router to make one.
pub(super) fn made_for(r: &ExpertLayer, rows: usize, seed: usize, device: &Device) -> Option<Tensor<2>> {
    let way = r.way();
    way.router().is_none().then(|| crate::nn::residency::made_up(rows, way.n_experts, r.pool.top_k(way.top_k), seed, device))
}

/// Wait for `y`: its values are looked at, a read alone may be put off.
fn landed(y: &Tensor<2>) {
    let v = y.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("a row's output reads back");
    std::hint::black_box(v);
}

/// The experts of `bank` that `route` names, summed.
fn residents(bank: &crate::nn::residency::RowBank, x: &Tensor<2>, route: &Tensor<2>, k: usize) -> Tensor<2> {
    bank.launch(x.clone(), route, k).expect("checked by `kinds`")
}

impl Split {
    /// The middle of the split layer `node`, behind the recording that made
    /// `sent`.
    fn new(r: &ExpertLayer, node: usize, sent: &Sent, device: &Device) -> Self {
        let k = r.pool.top_k(r.way().top_k);
        // The always-on experts run in this recording too, beside the host's
        // experts, not in the piece behind after them. Where there are
        // neither residents nor always-on experts there is nothing to start.
        let shared = r.pool.has_always(r.layer) || !r.pool.plain_always(r.layer).is_empty();
        let bank = sent.here.clone().zip(r.pool.bank(r.layer));
        let here = (bank.is_some() || shared).then(|| {
            let (x, r) = (sent.x.clone(), r.clone());
            // Borrowed: these parts outlive a request, and experts sent home
            // to make room for the next prompt have to leave the card then,
            // not at the decode step that finds them gone.
            let bank = bank.map(|(route, bank)| (route, Arc::downgrade(&bank)));
            settled(
                device,
                Box::new(move || {
                    let sum = match &bank {
                        Some((route, bank)) => residents(&bank.upgrade().expect("the pool holds the bank while it is recorded"), &x, route, k),
                        None => x.clone().cast(burn::tensor::DType::F32).zeros_like(),
                    };
                    super::run::with_always(&r, x.clone(), sum, true)
                }),
            )
        });
        let always_here = here.is_some();
        // Only where residents replay is there a wait to move the read
        // ahead of; without them the plain read is the same transfer.
        let read = here.is_some().then(|| crate::nn::early_read::EarlyFloats::of(&[&sent.route, &sent.x], device)).flatten();
        Self { node, here, always_here, read, home: fixed(&sent.x.clone().cast(burn::tensor::DType::F32), device), home_is_zero: true, flag: SumFlag::default() }
    }

    /// The host's part of a split layer, between the piece that routed and
    /// the one that adds both sums, in one go ([`time_row`]).
    fn middle(&mut self, r: &ExpertLayer, sent: &Sent, device: &Device) {
        let started = self.start(sent);
        self.finish(r, started, device);
    }

    /// Queue what the card can do before the host's sum exists: the read
    /// of route and input, and the residents behind it. Split from
    /// [`Self::finish`] so the caller queues these ahead of any other
    /// bookkeeping it owes the piece, which then runs beside them.
    fn start(&mut self, sent: &Sent) -> Started {
        // Owed from here: leaving without a sum, however it happens,
        // fails the flag and releases its waiters.
        self.flag.reset();
        let guard = self.flag.guard();
        // Queue the read first where it can be queued: the copy then sits
        // between the routing piece and the residents in stream order, the
        // card never idles waiting for the host to wake and launch them,
        // and waiting for the copy does not wait for the residents behind
        // it. Elsewhere the read is waited for before they start, as it
        // always was.
        let queued = self.read.as_ref().map(|read| {
            let _s = crate::prof::scope("moe.route");
            read.queue()
        });
        let read_now = queued.is_none().then(|| {
            let read = {
                let _s = crate::prof::scope("moe.route");
                Transaction::default().register(sent.route.clone()).register(sent.x.clone()).execute()
            };
            let mut read = read.into_iter().map(|d| d.convert::<f32>().try_into_vec::<f32>().expect("the route and its input read back"));
            (read.next().expect("the route"), read.next().expect("its input"))
        });
        // The residents and the always-on experts start now and overlap with the host.
        if let Some(h) = &mut self.here {
            // SAFETY: it reads the routing piece's outputs, owned by these
            // parts, and the bank, owned by the pool: whoever replays saw to
            // it that no bank was replaced since ([`identity`], [`time_row`]).
            unsafe { h.replay() };
        }
        Started { queued, read_now, guard }
    }

    /// The rest of the host's part: wait for the route, compute the
    /// experts at home and write their sum where the next piece adds it,
    /// releasing the flag. Leaving any other way — the read failing, the
    /// experts panicking — drops the guard, which fails the flag and
    /// releases its waiters instead of hanging them.
    fn finish(&mut self, r: &ExpertLayer, started: Started, device: &Device) {
        let Started { queued, read_now, guard } = started;
        let (route, x) = match (queued, read_now) {
            (Some(queued), _) => {
                let mut rows = queued.wait().expect("the route and its input read back").into_iter();
                (rows.next().expect("the route"), rows.next().expect("its input"))
            }
            (None, Some(read)) => read,
            (None, None) => unreachable!("one of the two reads ran"),
        };
        let home = r.pool.run_away(r.layer, &x, &route);
        if home.is_none() && self.home_is_zero {
            // Nothing to write: the buffer already holds this sum.
            guard.written();
            return;
        }
        let _s = crate::prof::scope("moe.send");
        self.home_is_zero = home.is_none();
        let w = x.len();
        let y = home.unwrap_or_else(|| vec![0.0; w]);
        overwrite(&mut lock(&self.home), Tensor::<2>::from_data(TensorData::new(y, [1, w]), (device, burn::tensor::DType::F32)));
        // The upload is queued; stream order puts the next piece behind
        // it, and the flag says the sum it adds is this token's.
        guard.written();
    }
}

/// A split layer's host part, started: its read queued or read, its
/// residents replayed, its sum still owed behind the guard.
struct Started {
    queued: Option<crate::nn::early_read::QueuedFloats>,
    read_now: Option<(Vec<f32>, Vec<f32>)>,
    guard: SumGuard,
}

/// Does nothing but keep the match in [`Graph::recordable`] honest about
/// states: a new kind has to say whether a recording can hold it.
pub(super) const fn state_records(k: StateKind) -> bool {
    match k {
        StateKind::Kv | StateKind::Conv | StateKind::Delta => true,
        StateKind::Ple | StateKind::Memory | StateKind::Index => false,
    }
}

#[cfg(test)]
mod tests {
    use super::Kind::{Plain, Recorded, Split};
    use super::*;

    #[test]
    fn a_step_is_cut_where_the_host_comes_in() {
        let rec = |from, nodes, to| Piece::Recorded { from, nodes, to };
        assert_eq!(plan(&[Recorded; 3]), [rec(None, 0..3, None)]);
        assert_eq!(
            plan(&[Plain, Recorded, Recorded, Split, Recorded, Plain, Plain, Recorded]),
            [Piece::Plain(0..1), rec(None, 1..3, Some(3)), rec(Some(3), 4..5, None), Piece::Plain(5..7), rec(None, 7..8, None)]
        );
        // Split layers side by side, first, last, and next to a plain node.
        assert_eq!(plan(&[Split, Split]), [rec(None, 0..0, Some(0)), rec(Some(0), 1..1, Some(1)), rec(Some(1), 2..2, None)]);
        assert_eq!(plan(&[Split, Plain]), [rec(None, 0..0, Some(0)), rec(Some(0), 1..1, None), Piece::Plain(1..2)]);
        // Every node is in exactly one piece.
        for seed in 0..200u32 {
            let ks: Vec<Kind> = (0..9).map(|i| [Recorded, Split, Plain][((seed.wrapping_mul(2_654_435_761) >> (2 * i)) % 3) as usize]).collect();
            let mut seen = Vec::new();
            for p in plan(&ks) {
                match p {
                    Piece::Plain(r) => seen.extend(r),
                    Piece::Recorded { from, nodes, to } => {
                        assert_eq!(from, seen.last().copied().filter(|&n| ks[n] == Split && from.is_some()));
                        seen.extend(nodes);
                        seen.extend(to);
                    }
                }
            }
            assert_eq!(seen, (0..9).collect::<Vec<_>>(), "{ks:?}");
        }
    }

    /// A sum's flag releases its waiters however the host leaves: the sum
    /// written, the guard dropped, an error return, a panic. A host that
    /// fails before writing ends in that error, never in a waiter hanging
    /// on a sum that is not coming.
    #[test]
    fn a_sum_flag_is_released_however_the_host_leaves() {
        // Written.
        let flag = SumFlag::default();
        flag.reset();
        let waiter = std::thread::spawn({
            let flag = flag.clone();
            move || flag.wait()
        });
        flag.guard().written();
        assert_eq!(waiter.join().expect("the waiter"), SumState::Written);
        assert_eq!(flag.wait(), SumState::Written, "a late waiter is released too");
        // Dropped without writing.
        flag.reset();
        assert_eq!(flag.state(), SumState::Pending, "a new token owes the sum again");
        let waiter = std::thread::spawn({
            let flag = flag.clone();
            move || flag.wait()
        });
        drop(flag.guard());
        assert_eq!(waiter.join().expect("the waiter"), SumState::Failed);
        // An error path out of the host's part.
        flag.reset();
        let host = |flag: &SumFlag| -> Result<(), String> {
            let _guard = flag.guard();
            Err("the experts at home failed".into())
        };
        assert!(host(&flag).is_err());
        assert_eq!(flag.wait(), SumState::Failed);
        // A panic through it.
        flag.reset();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = flag.guard();
            panic!("a host expert panicked");
        }));
        assert!(failed.is_err());
        assert_eq!(flag.wait(), SumState::Failed);
        // And the next token can still write its sum.
        flag.reset();
        flag.guard().written();
        assert_eq!(flag.state(), SumState::Written);
    }

    /// Past the dense limit the indexer stays with the host but the
    /// attention behind it records over the fixed mask buffer: no plain
    /// piece holds that attention, so a sparse mask clears nothing.
    #[test]
    fn sparse_attention_records_behind_a_plain_indexer() {
        let device = crate::backend::cpu_device();
        let g = super::super::toys::Toy::streams().graph(&device);
        let ks = kinds(&g, &device, true);
        let pieces = plan(&ks);
        let mut indexers = 0;
        for (i, n) in g.nodes.iter().enumerate() {
            if !matches!(n.block, Block::Indexer { .. }) {
                continue;
            }
            indexers += 1;
            assert_eq!(ks[i], Plain, "indexer node {i}");
            let attn = (i + 1..g.nodes.len()).find(|&j| matches!(g.nodes[j].block, Block::Attn { .. })).expect("attention behind the indexer");
            assert_eq!(ks[attn], Recorded, "attention node {attn} behind indexer {i}");
            assert!(
                pieces.iter().all(|p| !matches!(p, Piece::Plain(r) if r.contains(&attn))),
                "attention {attn} is in no plain piece: {pieces:?}"
            );
        }
        assert!(indexers > 0, "the toy has indexers");
    }

    /// An indexer's key write records with its neighbours while attention
    /// is dense, and cuts the step once its rows select (the attention
    /// behind it records over the mask buffer); a per-layer
    /// embedding node records either way (its table here, split where the
    /// table is at home).
    #[test]
    fn indexer_and_layer_rows_record_in_the_dense_range() {
        let device = crate::backend::cpu_device();
        let g = super::super::toys::Toy::streams().graph(&device);
        let at: Vec<usize> = g.nodes.iter().enumerate().filter(|(_, n)| matches!(n.block, Block::Indexer { .. })).map(|(i, _)| i).collect();
        assert!(!at.is_empty(), "the streams toy has indexers");
        let dense = kinds(&g, &device, false);
        let sparse = kinds(&g, &device, true);
        for i in at {
            assert_eq!(dense[i], Recorded, "node {i} dense");
            assert_eq!(sparse[i], Plain, "node {i} sparse");
            // The attention behind it records in the sparse form too,
            // over the indexer's fixed mask buffer.
            let attn = g.nodes[i..].iter().position(|n| matches!(n.block, Block::Attn { .. })).map(|p| i + p).expect("attention behind the indexer");
            assert_eq!(sparse[attn], Recorded, "attention at {attn} sparse");
        }
        let g = super::super::toys::Toy::borrowing().graph(&device);
        let at: Vec<usize> = g.nodes.iter().enumerate().filter(|(_, n)| matches!(n.block, Block::LayerRows(_))).map(|(i, _)| i).collect();
        assert_eq!(at.len(), 1, "the borrowing toy has one per-layer embedding node");
        assert_eq!(kinds(&g, &device, false)[at[0]], Recorded);
    }

    fn pool(g: &Graph) -> Arc<crate::nn::ExpertPool> {
        routed_rows(g).next().map(|r| Arc::clone(&r.pool)).expect("a routed toy")
    }

    /// What a model without saved picks gets: every knob at 0.
    fn untuned(g: &mut Graph, device: &Device) {
        crate::auto::graph_knobs(g, "untuned-toy", device).iter().for_each(|(_, set)| set(0));
    }

    /// Without a saved pick a pool's own race decides where it routes, before
    /// it is over and after; a pick goes before it, and what was recorded
    /// under another route is made again.
    #[test]
    fn a_pool_without_a_pick_routes_where_its_race_says() {
        let g = super::super::toys::Toy::routed().graph(&crate::backend::cpu_device());
        let pool = pool(&g);
        let (_, set) = crate::auto::moe_route_knob(Arc::clone(&pool));
        set(0);
        assert!(pool.route_undecided(), "nobody has timed it");
        let before = pool.moves();
        set(1);
        assert!(!pool.route_undecided() && pool.moves() == before + 1);
        set(1);
        assert_eq!(pool.moves(), before + 1, "nothing changed");
        set(0);
        assert!(pool.route_undecided() && pool.moves() == before + 2);
    }

    /// A split layer's always-on experts run in the middle recording, beside
    /// the host's experts, and the piece behind does not add them again:
    /// with no residents the recording is theirs alone, and joining it with
    /// the home sum gives each of them once.
    #[test]
    fn the_shared_expert_runs_beside_the_hosts_not_after_them() {
        let device = crate::backend::cpu_device();
        let g = super::super::toys::Toy::mixture().graph(&device);
        let r = routed_rows(&g).next().expect("a routed toy");
        assert!(r.pool.has_always(r.layer), "the toy has a shared expert");
        let x = Tensor::<2>::ones([1, super::super::toys::HIDDEN], (&device, burn::tensor::DType::F32));
        let sent = Sent { x: x.clone(), route: x.clone(), here: None };
        let split = super::Split::new(r, 0, &sent, &device);
        assert!(split.always_here, "the middle recording holds the shared expert");
        let here = split.here.as_ref().expect("a recording to start").output().clone();
        let want = super::super::run::with_always(r, x.clone(), x.clone().zeros_like(), true);
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("reads back");
        assert_eq!(read(here.clone()), read(want), "the shared expert alone, once");
        let home = Mutex::new(x.clone().mul_scalar(2.0));
        let y = joined(r, &x, Some(&here), &home, split.always_here);
        assert_eq!(read(y), read(here.add(x.mul_scalar(2.0))), "joined without a second shared expert");
    }

    /// A recording is made under a route verdict: when a race settles late,
    /// the identity it is checked against changes with the verdict, even
    /// where settling on the host moves no expert.
    #[test]
    fn a_late_route_verdict_changes_the_recording_identity() {
        let g = super::super::toys::Toy::routed().graph(&crate::backend::cpu_device());
        let pool = pool(&g);
        pool.race_device_routed();
        let racing = identity(&g);
        let moves = pool.moves();
        pool.set_device_routed(false);
        assert_eq!(pool.moves(), moves, "settling on the host moves nothing");
        assert!(identity(&g) != racing, "the verdict is in the check");
        let host = identity(&g);
        pool.set_device_routed(true);
        assert!(identity(&g) != host, "and settling on the card changes it again");
        pool.race_device_routed();
        assert_eq!(identity(&g).verdicts, racing.verdicts, "reopening the race is the racing verdict again");
    }

    /// One row of two is wholly on the card. Routed on the host it cuts the
    /// recorded step; a model that nothing has tuned races the route over its
    /// first steps, and routed on the card the step has one part less.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_whole_row_of_an_untuned_split_model_is_recorded() {
        use crate::capture::StaticDecode as _;
        use burn::tensor::TensorData;
        let device = crate::backend::cuda_device();
        let path = super::super::toys::Toy::routed().endless().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &device).expect("the toy loads");
        let g = &mut stored.graph;
        g.static_on.store(true, Ordering::Relaxed);
        let pool = pool(g);
        pool.set_resident(0, &[0, 1, 2, 3], &device).expect("room for a toy");
        pool.set_resident(1, &[1, 2], &device).expect("room for a toy");
        let int = crate::backend::int_dtype(&device);
        // `n` steps from the start; the parts the last one was recorded in.
        let parts = |g: &Graph, n: i32| {
            let mut st = g.static_state(1, 128, &device);
            let mut cache = crate::models::CausalLm::new_cache(g);
            let _ = crate::models::CausalLm::forward(g, &[3, 14, 15], 0, &mut cache, &device).into_data();
            g.seed_static(&mut st, 0, &cache);
            for i in 0..n {
                let t = Tensor::<2, Int>::from_data(TensorData::new(vec![i % 30], [1, 1]), (&device, int));
                let p = Tensor::<1, Int>::from_data(TensorData::new(vec![3 + i], [1]), (&device, int));
                let y = g.step_static(&t, &p, &[], &mut st, 128).into_data().convert::<f32>().try_into_vec::<f32>().expect("logits read back");
                assert!(y.iter().all(|v| v.is_finite()));
            }
            st.kept.parts.last().map_or(0, |(_, p)| p.parts.len())
        };
        pool.set_device_routed(false);
        let cut = parts(g, 2);
        assert!(cut > 1, "the host has work in the step: {cut} parts");
        untuned(g, &device);
        assert!(pool.route_undecided(), "the knobs leave the race to the pool");
        assert_eq!(parts(g, 2), 0, "nothing is recorded while it is open");
        let raced = parts(g, 60);
        assert!(!pool.route_undecided(), "the steps ended it");
        assert_eq!(raced, cut - usize::from(pool.routes_on_device(0, &device)));
        pool.set_device_routed(true);
        assert_eq!(parts(g, 2), cut - 1, "the whole row is recorded with its neighbours");
    }

    /// The proof a cheaper stop has to keep (ROADMAP, "Make each stop at a
    /// split layer cheap"): the step recorded in pieces, cut at both routed
    /// layers, answers with the same logits whoever is resident — none of
    /// the experts missing, some, all — and after the residents change
    /// places under the same recordings, as it does unrecorded with every
    /// expert at home. Routed on the host throughout, so even a whole row
    /// is cut and the host's middle runs at every layer; only who computes
    /// each expert changes. The host rounds its activations to 8 bits where
    /// the card does not, so alike is within a tenth of the peak, not bit
    /// for bit: a dropped or doubled expert is of the peak's own size.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_split_toys_logits_do_not_depend_on_who_is_resident() {
        use crate::capture::StaticDecode as _;
        use crate::models::CausalLm as _;
        use burn::tensor::TensorData;
        // Test-only process switches, held so a parallel test's flip never
        // lands mid-compare (the order other tests take them in).
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let device = crate::backend::cuda_device();
        let path = super::super::toys::Toy::routed().endless().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &device).expect("the toy loads");
        let g = &mut stored.graph;
        g.static_on.store(true, Ordering::Relaxed);
        let pool = pool(g);
        assert_eq!(pool.num_layers(), 2, "the routed toy's rows");
        pool.set_device_routed(false);
        let (prompt, decode) = ([3u32, 14, 15], [9u32, 2, 6, 11, 5, 17, 23, 4]);
        let read = |y: Tensor<2>| y.into_data().convert::<f32>().try_into_vec::<f32>().expect("logits read back");
        // Unrecorded, every expert at home: what the cut has to answer.
        for l in 0..pool.num_layers() {
            pool.set_resident(l, &[], &device).expect("room for a toy");
        }
        let plain: Vec<Vec<f32>> = {
            let mut cache = g.new_cache();
            let _ = g.forward(&prompt, 0, &mut cache, &device);
            decode.iter().enumerate().map(|(i, &id)| read(g.forward(&[id], prompt.len() + i, &mut cache, &device))).collect()
        };
        let alike = |what: &str, got: &[Vec<f32>]| {
            assert_eq!(got.len(), plain.len(), "{what}");
            for (step, (a, b)) in got.iter().zip(&plain).enumerate() {
                let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(peak > 0.0 && worst <= 0.1 * peak, "{what}, step {step}: apart by {worst} (peak {peak})");
            }
        };
        // One recorded run of the script, seeded from the prompt as it runs
        // under whoever is resident now. The state is the caller's, so a
        // run after an exchange replays the recordings made before it.
        let int = crate::backend::int_dtype(&device);
        let script = |g: &Graph, st: &mut GraphStatic| -> Vec<Vec<f32>> {
            let mut cache = g.new_cache();
            let _ = g.forward(&prompt, 0, &mut cache, &device);
            g.seed_static(st, 0, &cache);
            decode
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    let t = Tensor::<2, Int>::from_data(TensorData::new(vec![i32::try_from(id).expect("small")], [1, 1]), (&device, int));
                    let p = Tensor::<1, Int>::from_data(TensorData::new(vec![i32::try_from(prompt.len() + i).expect("small")], [1]), (&device, int));
                    read(g.step_static(&t, &p, &[], st, 128))
                })
                .collect()
        };
        let middles = |st: &GraphStatic| {
            st.kept.parts.last().map_or(0, |(_, p)| p.parts.iter().filter(|part| matches!(part, Part::Recorded { split: Some(_), .. })).count())
        };
        // Some missing last, so the exchange below follows it with nothing
        // moved in between.
        let mut some = None;
        for (what, on) in [("none missing", &[0u16, 1, 2, 3][..]), ("all missing", &[]), ("some missing", &[0, 2])] {
            for l in 0..pool.num_layers() {
                pool.set_resident(l, on, &device).expect("room for a toy");
                assert_eq!(pool.bank(l).map_or_else(Vec::new, |b| b.experts()), on, "{what}, row {l}");
            }
            assert_eq!(kinds(g, &device, false).iter().filter(|k| **k == Split).count(), pool.num_layers(), "{what}: every routed layer is cut");
            let mut st = g.static_state(1, 128, &device);
            alike(what, &script(g, &mut st));
            assert_eq!(middles(&st), pool.num_layers(), "{what}: recorded in pieces, a middle a layer");
            if what == "some missing" {
                some = Some(st);
            }
        }
        // The residents change places between steps: no recording is lost
        // (the bank's table is rewritten in place), and the same pieces
        // answer with the new residents and the ones that left at home.
        let mut st = some.expect("the some-missing run");
        let (moves, was) = (pool.moves(), identity(g));
        for l in 0..pool.num_layers() {
            assert!(pool.exchange(l, &[1, 3]).is_some(), "row {l} exchanges in place");
            assert_eq!(pool.bank(l).expect("a bank").experts(), [1u16, 3], "row {l}");
        }
        assert_eq!(pool.moves(), moves, "an exchange loses no recording");
        assert!(identity(g) == was, "the recordings still apply");
        alike("after an exchange", &script(g, &mut st));
        assert_eq!(middles(&st), pool.num_layers(), "after an exchange: the same pieces");
    }

    /// What is made next reads a recording's outputs before its first replay
    /// (a split layer's residents their experts' ids). The closure gives
    /// another value at every call, so what a warm-up left in the buffer does
    /// not pass for the recorded one.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_recordings_outputs_are_written_when_it_is_made() {
        use std::sync::atomic::AtomicU32;
        let device = crate::backend::cuda_device();
        let calls = Arc::new(AtomicU32::new(0));
        let (n, x) = (Arc::clone(&calls), Tensor::<1>::ones([1024], (&device, burn::tensor::DType::F32)));
        let r = settled(&device, Box::new(move || x.clone().mul_scalar(n.fetch_add(1, Ordering::Relaxed) + 1)));
        assert!(r.is_hardware(), "recorded on the card");
        let last = calls.load(Ordering::Relaxed) as f32;
        let got = r.output().clone().into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        assert!(got.iter().all(|v| *v == last), "{last} expected, {:?}", &got[..4]);
    }

    /// A step that fails while it is recorded, or while it is run before
    /// that, takes only itself down: the device runs, reads back and records
    /// what comes next.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_failed_recording_leaves_the_device_usable() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        let device = crate::backend::cuda_device();
        let read = |t: Tensor<1>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("reads back");
        let x = Tensor::<1>::ones([1024], (&device, burn::tensor::DType::F32));
        // Two runs settle it, three warm it up, the sixth is recorded.
        for fails_at in [4u32, 6] {
            for reads in [false, true] {
                let (mut n, y) = (0u32, x.clone());
                let made = catch_unwind(AssertUnwindSafe(|| {
                    settled(&device, Box::new(move || {
                        n += 1;
                        let z = y.clone().mul_scalar(3.0);
                        if n == fails_at {
                            if reads {
                                // What a host's part in the step does.
                                let _ = z.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("read in a recording");
                            }
                            panic!("a step that fails");
                        }
                        z
                    }))
                }));
                assert!(made.is_err(), "run {fails_at} failed");
                let up = Tensor::<1>::from_data(burn::tensor::TensorData::new(vec![2f32; 1024], [1024]), (&device, burn::tensor::DType::F32));
                assert!(read(up + x.clone()).iter().all(|v| *v == 3.0), "an ordinary step");
                let y = x.clone();
                let r = settled(&device, Box::new(move || y.clone().mul_scalar(5.0)));
                assert!(r.is_hardware(), "recorded on the card");
                assert!(read(r.output().clone()).iter().all(|v| *v == 5.0));
            }
        }
    }
}
