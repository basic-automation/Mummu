//! The one runner: walks a [`Graph`] in order over a slot arena, with
//! per-node decode state ([`GraphCache`]), and is the [`CausalLm`] every
//! onboarded model decodes through.

use mummu_schedule::choices::{MemModel, activation_peak_per_token_bytes};
use std::sync::Arc;
use burn::nn::RmsNorm;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::ir::{AttnKind, Block, Graph, Head, Modality, StateKind};
use crate::models::CausalLm;
use crate::nn::{ConvState, DeltaState, LayerKv, PositionTables};
use crate::spec::SpecCache;

/// One stateful node's decode state.
pub enum NodeState {
    Kv(LayerKv),
    Delta(DeltaState),
    Conv(ConvState),
    Ple(PleState),
    /// Cross-attention memory k/v `[b, nkv, s, hd]`.
    Memory(Option<(Tensor<4>, Tensor<4>)>),
    /// A QSA indexer's keys.
    Index(crate::nn::qsa::QsaState),
}

/// A PLE node's state: the conv history (made on first use), the last
/// `ngram - 1` token ids the hash reads, and how many tokens it has seen.
#[derive(Clone, Default)]
pub struct PleState {
    pub conv: Option<crate::nn::ple::PleConvState>,
    pub history: Vec<u32>,
    pub seen: usize,
}

impl NodeState {
    pub(super) fn fresh(kind: StateKind) -> Self {
        match kind {
            StateKind::Kv => Self::Kv(None),
            StateKind::Delta => Self::Delta(DeltaState::empty()),
            StateKind::Conv => Self::Conv(None),
            StateKind::Ple => Self::Ple(PleState::default()),
            StateKind::Memory => Self::Memory(None),
            StateKind::Index => Self::Index(crate::nn::qsa::QsaState::default()),
        }
    }
}

/// Per-generation state of a [`Graph`], one entry per state index.
pub struct GraphCache {
    pub states: Vec<NodeState>,
    /// The last forward's [`Block::Tap`] value, `[1, t, d]` (all of its
    /// rows), when the graph has a tap.
    pub tap: Option<Tensor<3>>,
    /// The picks of the graph it belongs to.
    host: Arc<crate::flex::switches::Profile>,
}

impl GraphCache {
    /// This cache grown to `rows` positions by repeating the ones it has,
    /// for timing a step at a length without running a prompt of it; `None`
    /// where some state is not simply longer after more tokens.
    pub(crate) fn stretched(&self, rows: usize) -> Option<Self> {
        let mut to = self.snapshot();
        for s in &mut to.states {
            match s {
                NodeState::Kv(Some(entry)) => {
                    let grow = |x: &Tensor<4>| {
                        let have = x.dims()[2];
                        Tensor::cat(vec![x.clone(); rows.div_ceil(have)], 2).narrow(2, 0, rows)
                    };
                    (entry.k, entry.v) = (grow(&entry.k), grow(&entry.v));
                }
                NodeState::Kv(None) | NodeState::Index(_) => return None,
                _ => {}
            }
        }
        Some(to)
    }
}

impl SpecCache for GraphCache {
    fn can_truncate(&self) -> bool {
        self.states.iter().all(|s| matches!(s, NodeState::Kv(_) | NodeState::Memory(_) | NodeState::Index(_)))
    }

    fn truncate_to(&mut self, len: usize) {
        for s in &mut self.states {
            match s {
                NodeState::Kv(kv) => {
                    if let Some(mut entry) = kv.take() {
                        let have = entry.k.dims()[2];
                        if have > len {
                            (entry.k, entry.v) = (entry.k.narrow(2, 0, len), entry.v.narrow(2, 0, len));
                        }
                        *kv = Some(entry);
                    }
                }
                NodeState::Index(ix) => ix.truncate_tokens(len),
                _ => {}
            }
        }
    }

    fn reserve(&mut self, rows: usize) {
        for s in &mut self.states {
            if let NodeState::Kv(kv) = s
                && let Some(mut entry) = kv.take()
            {
                let host = |x: &Tensor<4>| {
                    crate::backend::is_flex(&x.device()) && matches!(x.dtype(), burn::tensor::DType::F32 | burn::tensor::DType::F16 | burn::tensor::DType::U8)
                };
                // e4m3 past its length wins over f16, in one rounding at
                // the append that crosses it; room alone is reserved here.
                let half = rows >= self.host.kv_half_from() && rows < self.host.kv_e4m3_from();
                let room = |x: Tensor<4>| match x.dtype() {
                    _ if !host(&x) => x,
                    burn::tensor::DType::F32 if half => crate::nn::attn_host::halved(x, rows),
                    _ => crate::nn::attn_host::reserve(x, rows),
                };
                (entry.k, entry.v) = (room(entry.k), room(entry.v));
                *kv = Some(entry);
            }
        }
    }

    fn bytes(&self) -> u64 {
        use crate::spec::{kv_bytes, tensor_bytes};
        self.states
            .iter()
            .map(|s| match s {
                NodeState::Kv(kv) => kv_bytes(kv),
                NodeState::Memory(m) => m.as_ref().map_or(0, |(k, v)| tensor_bytes(k) + tensor_bytes(v)),
                NodeState::Conv(c) => c.as_ref().map_or(0, |t| tensor_bytes(t)),
                NodeState::Delta(d) => {
                    d.conv.as_ref().map_or(0, |t| tensor_bytes(t))
                        + d.state.as_ref().map_or(0, |t| tensor_bytes(t))
                        + d.host_conv.as_ref().map_or(0, |v| 4 * v.len() as u64)
                        + d.host_state.as_ref().map_or(0, |v| 4 * v.len() as u64)
                }
                NodeState::Index(ix) => ix.bytes(),
                NodeState::Ple(p) => p.conv.as_ref().map_or(0, |c| 4 * c.history().len() as u64),
            })
            .sum::<u64>()
            + self.tap.as_ref().map_or(0, tensor_bytes)
    }

    fn snapshot(&self) -> Self {
        Self {
            states: self
                .states
                .iter()
                .map(|s| match s {
                    NodeState::Kv(kv) => NodeState::Kv(kv.clone()),
                    NodeState::Conv(c) => NodeState::Conv(c.clone()),
                    NodeState::Ple(p) => NodeState::Ple(p.clone()),
                    NodeState::Memory(m) => NodeState::Memory(m.clone()),
                    NodeState::Index(ix) => NodeState::Index(ix.clone()),
                    NodeState::Delta(d) => NodeState::Delta(DeltaState {
                        conv: d.conv.clone(),
                        state: d.state.clone(),
                        host_conv: d.host_conv.clone(),
                        host_state: d.host_state.clone(),
                        middle: d.middle.clone(),
                    }),
                })
                .collect(),
            // The rows of the forward just run, for a drafter that has read
            // them: what goes on from here runs a forward of its own first.
            tap: None,
            host: Arc::clone(&self.host),
        }
    }

    /// Every node's state as raw tensor bytes, in state order. Derived
    /// constants (a DeltaNet's fused-kernel middle) are not written: they
    /// are extracted again at first use. A tensor whose dtype has no raw
    /// form here (bool, quantized) makes the whole state unpersistable.
    fn persist(&self) -> Option<Vec<u8>> {
        let mut w = PersistWriter::new();
        w.raw(b"MGC1");
        w.u32(u32::try_from(self.states.len()).ok()?);
        for s in &self.states {
            match s {
                NodeState::Kv(kv) => {
                    w.u8(0);
                    w.kv(kv)?;
                }
                NodeState::Delta(d) => {
                    w.u8(1);
                    w.opt_tensor(d.conv.as_ref())?;
                    w.opt_tensor(d.state.as_ref())?;
                    w.opt_f32s(d.host_conv.as_deref());
                    w.opt_f32s(d.host_state.as_deref());
                }
                NodeState::Conv(c) => {
                    w.u8(2);
                    w.opt_tensor(c.as_ref())?;
                }
                NodeState::Ple(p) => {
                    w.u8(3);
                    match &p.conv {
                        None => w.u8(0),
                        Some(c) => {
                            w.u8(1);
                            let (b, ch, cols) = c.dims();
                            w.u64(b as u64);
                            w.u64(ch as u64);
                            w.u64(cols as u64);
                            w.f32s(c.history());
                        }
                    }
                    w.u32(u32::try_from(p.history.len()).ok()?);
                    for t in &p.history {
                        w.u32(*t);
                    }
                    w.u64(p.seen as u64);
                }
                NodeState::Memory(m) => {
                    w.u8(4);
                    w.kv_pair(m)?;
                }
                NodeState::Index(ix) => {
                    w.u8(5);
                    w.f32s(&ix.raw);
                    w.f32s(&ix.pooled);
                    w.u32(u32::try_from(ix.pending().len()).ok()?);
                    for t in ix.pending() {
                        w.tensor(t)?;
                    }
                    match ix.shape {
                        None => w.u8(0),
                        Some((dim, ratio)) => {
                            w.u8(1);
                            w.u64(dim as u64);
                            w.u64(ratio as u64);
                        }
                    }
                }
            }
        }
        Some(w.0)
    }

    fn restore(&mut self, bytes: &[u8], device: &Device) -> bool {
        let Some(states) = restore_states(bytes, &self.states, device) else { return false };
        self.states = states;
        self.tap = None;
        true
    }
}

/// Little-endian writer for [`GraphCache::persist`].
struct PersistWriter(Vec<u8>);

impl PersistWriter {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn raw(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn opt_f32s(&mut self, v: Option<&[f32]>) {
        match v {
            None => self.u8(0),
            Some(v) => {
                self.u8(1);
                self.f32s(v);
            }
        }
    }
    fn tensor<const D: usize>(&mut self, t: &Tensor<D>) -> Option<()> {
        let data = t.clone().into_data();
        self.u8(dtype_tag(data.dtype)?);
        self.u8(u8::try_from(D).ok()?);
        for d in t.dims() {
            self.u64(d as u64);
        }
        self.u64(data.as_bytes().len() as u64);
        self.raw(data.as_bytes());
        Some(())
    }
    fn opt_tensor<const D: usize>(&mut self, t: Option<&Tensor<D>>) -> Option<()> {
        match t {
            None => {
                self.u8(0);
                Some(())
            }
            Some(t) => {
                self.u8(1);
                self.tensor(t)
            }
        }
    }
    fn kv_pair(&mut self, kv: &Option<(Tensor<4>, Tensor<4>)>) -> Option<()> {
        match kv {
            None => {
                self.u8(0);
                Some(())
            }
            Some((k, v)) => {
                self.u8(1);
                self.tensor(k)?;
                self.tensor(v)
            }
        }
    }
    fn kv(&mut self, kv: &LayerKv) -> Option<()> {
        match kv {
            None => {
                self.u8(0);
                Some(())
            }
            Some(e) => {
                let (k, v) = e.clone().dequantized();
                self.u8(1);
                self.tensor(&k)?;
                self.tensor(&v)
            }
        }
    }
}

/// The tag [`PersistWriter::tensor`] writes for a dtype, or `None` for a
/// dtype with no raw form here.
fn dtype_tag(d: burn::tensor::DType) -> Option<u8> {
    use burn::tensor::DType as D;
    Some(match d {
        D::F64 => 0,
        D::F32 => 1,
        D::Flex32 => 2,
        D::F16 => 3,
        D::BF16 => 4,
        D::I64 => 5,
        D::I32 => 6,
        D::I16 => 7,
        D::I8 => 8,
        D::U64 => 9,
        D::U32 => 10,
        D::U16 => 11,
        D::U8 => 12,
        D::Bool(_) | D::QFloat(_) => return None,
    })
}

fn dtype_of(tag: u8) -> Option<burn::tensor::DType> {
    use burn::tensor::DType as D;
    Some(match tag {
        0 => D::F64,
        1 => D::F32,
        2 => D::Flex32,
        3 => D::F16,
        4 => D::BF16,
        5 => D::I64,
        6 => D::I32,
        7 => D::I16,
        8 => D::I8,
        9 => D::U64,
        10 => D::U32,
        11 => D::U16,
        12 => D::U8,
        _ => return None,
    })
}

/// Bounds-checked reader for [`GraphCache::restore`]: every length is
/// checked against what is left, so a truncated or foreign file is a
/// refusal, never a panic or a huge allocation.
struct PersistReader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> PersistReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn count(&mut self, each: usize) -> Option<usize> {
        let n = usize::try_from(self.u64()?).ok()?;
        (n.checked_mul(each)? <= self.b.len() - self.at).then_some(n)
    }
    fn f32s(&mut self) -> Option<Vec<f32>> {
        let n = self.count(4)?;
        let raw = self.take(n * 4)?;
        Some(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }
    fn opt_f32s(&mut self) -> Option<Option<Vec<f32>>> {
        match self.u8()? {
            0 => Some(None),
            1 => self.f32s().map(Some),
            _ => None,
        }
    }
    fn tensor<const D: usize>(&mut self, device: &Device) -> Option<Tensor<D>> {
        let dtype = dtype_of(self.u8()?)?;
        if usize::from(self.u8()?) != D {
            return None;
        }
        let mut dims = [0usize; D];
        let mut elems = 1usize;
        for d in &mut dims {
            *d = usize::try_from(self.u64()?).ok()?;
            elems = elems.checked_mul(*d)?;
        }
        let want = elems.checked_mul(dtype.size())?;
        if usize::try_from(self.u64()?).ok()? != want {
            return None;
        }
        let bytes = self.take(want)?.to_vec();
        Some(Tensor::from_data(TensorData::from_bytes_vec(bytes, dims, dtype), device))
    }
    fn opt_tensor<const D: usize>(&mut self, device: &Device) -> Option<Option<Tensor<D>>> {
        match self.u8()? {
            0 => Some(None),
            1 => self.tensor(device).map(Some),
            _ => None,
        }
    }
    fn kv_pair(&mut self, device: &Device) -> Option<Option<(Tensor<4>, Tensor<4>)>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some((self.tensor(device)?, self.tensor(device)?))),
            _ => None,
        }
    }
    fn kv(&mut self, device: &Device) -> Option<LayerKv> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(crate::nn::KvEntry::plain(self.tensor(device)?, self.tensor(device)?))),
            _ => None,
        }
    }
}

/// The states [`GraphCache::persist`] wrote, checked against the fresh
/// cache's own: same count, same kind at every index.
fn restore_states(bytes: &[u8], fresh: &[NodeState], device: &Device) -> Option<Vec<NodeState>> {
    let mut r = PersistReader { b: bytes, at: 0 };
    if r.take(4)? != b"MGC1" || usize::try_from(r.u32()?).ok()? != fresh.len() {
        return None;
    }
    let mut out = Vec::with_capacity(fresh.len());
    for want in fresh {
        let tag = r.u8()?;
        out.push(match (tag, want) {
            (0, NodeState::Kv(_)) => NodeState::Kv(r.kv(device)?),
            (1, NodeState::Delta(_)) => NodeState::Delta(DeltaState {
                conv: r.opt_tensor(device)?,
                state: r.opt_tensor(device)?,
                host_conv: r.opt_f32s()?,
                host_state: r.opt_f32s()?,
                middle: None,
            }),
            (2, NodeState::Conv(_)) => NodeState::Conv(r.opt_tensor(device)?),
            (3, NodeState::Ple(_)) => {
                let conv = match r.u8()? {
                    0 => None,
                    1 => {
                        let (b, ch, cols) = (usize::try_from(r.u64()?).ok()?, usize::try_from(r.u64()?).ok()?, usize::try_from(r.u64()?).ok()?);
                        Some(crate::nn::ple::PleConvState::from_history(b, ch, cols, r.f32s()?)?)
                    }
                    _ => return None,
                };
                let n = usize::try_from(r.u32()?).ok()?;
                if n > (r.b.len() - r.at) / 4 {
                    return None;
                }
                let history = (0..n).map(|_| r.u32()).collect::<Option<Vec<_>>>()?;
                NodeState::Ple(PleState { conv, history, seen: usize::try_from(r.u64()?).ok()? })
            }
            (4, NodeState::Memory(_)) => NodeState::Memory(r.kv_pair(device)?),
            (5, NodeState::Index(_)) => {
                let mut ix = crate::nn::qsa::QsaState::default();
                ix.raw = r.f32s()?;
                ix.pooled = r.f32s()?;
                let n = usize::try_from(r.u32()?).ok()?;
                if n > r.b.len() - r.at {
                    return None;
                }
                ix.set_pending((0..n).map(|_| r.tensor(device)).collect::<Option<Vec<_>>>()?);
                ix.shape = match r.u8()? {
                    0 => None,
                    1 => Some((usize::try_from(r.u64()?).ok()?, usize::try_from(r.u64()?).ok()?)),
                    _ => return None,
                };
                NodeState::Index(ix)
            }
            _ => return None,
        });
    }
    (r.at == bytes.len()).then_some(out)
}

/// Position tables shared by every attention node with the same `RoPE`.
#[derive(Clone)]
pub(super) struct Positions {
    tables: Vec<(super::ir::Rope, (Tensor<4>, Tensor<4>, Option<(Tensor<4>, Tensor<4>)>))>,
    /// The masks made so far, by the keys before the new ones and the window
    /// they are for ([`crate::nn::in_reach`]).
    masks: Vec<((usize, Option<usize>), Tensor<4>)>,
    /// A QSA indexer's kept-cell mask for the NEXT attention node (taken
    /// by it, replacing `mask`).
    sparse: Option<Tensor<4>>,
    /// A padded batch ([`Graph::hidden_batch`]): the right-padded rows'
    /// ids flat, their count and width, and the key-padding mask every
    /// attention node adds to its own. `None`: one sequence, as ever.
    pad: Option<Pad>,
}

/// [`Positions::pad`]: `b` rows of `t` ids, right-padded by repeating
/// each row's last token (a row that exists in the table; masked out as
/// a key, and nobody pools it).
#[derive(Clone)]
pub(super) struct Pad {
    ids: Vec<i32>,
    b: usize,
    t: usize,
    mask: Tensor<4>,
}

impl Positions {
    const fn none() -> Self {
        Self { tables: Vec::new(), masks: Vec::new(), sparse: None, pad: None }
    }

    /// The mask of `t` tokens after `past` through `window`. A single-token
    /// step attends to every key it is given: no mask. A padded batch's
    /// mask is the band and the key-padding mask together.
    fn mask(&mut self, t: usize, past: usize, window: Option<usize>, device: &Device) -> Option<Tensor<4>> {
        if t < 2 {
            return None;
        }
        let of = crate::nn::in_reach(t, past, window);
        let band = if let Some((_, m)) = self.masks.iter().find(|(k, _)| *k == of) {
            m.clone()
        } else {
            let m = crate::nn::band_mask(t, of.0, of.1, device);
            self.masks.push((of, m.clone()));
            m
        };
        Some(match &self.pad {
            None => band,
            Some(p) => band.add(p.mask.clone().to_device(device)),
        })
    }

    fn get(&mut self, rope: &super::ir::Rope, t: usize, past: usize, device: &Device) -> &(Tensor<4>, Tensor<4>, Option<(Tensor<4>, Tensor<4>)>) {
        if let Some(i) = self.tables.iter().position(|(k, _)| k == rope) {
            return &self.tables[i].1;
        }
        let (cos, sin) = rope.tables(t, past, device);
        let q = rope.query_temp.map(|_| rope.query_tables(t, past, device));
        self.tables.push((rope.clone(), (cos, sin, q)));
        &self.tables.last().expect("just pushed").1
    }
}

/// How a walk executes: the ordinary path over a growing per-node cache,
/// or the fixed-shape static step ([`super::static_step`]).
pub(super) enum Exec<'a> {
    Dynamic {
        ids: &'a [u32],
        past: usize,
        cache: &'a mut GraphCache,
        pos: Positions,
        /// Rows already in hidden (primal) space, standing in for the
        /// embedding of `ids` (image patches spliced into a prompt).
        embeds: Option<Tensor<3>>,
        /// The other inputs ([`Block::Side`]).
        side: &'a [Tensor<3>],
    },
    Static {
        tokens: &'a Tensor<2, Int>,
        positions: &'a Tensor<1, Int>,
        /// The host's copy of the two, per slot `(token, position)`: what a
        /// per-slot node reads instead of reading the tensors back. Empty
        /// when the caller has no copy at hand (a recording's closure,
        /// whose buffers move as it runs); those nodes read back then.
        host: &'a [(u32, usize)],
        steps: &'a super::static_step::StaticSteps,
        st: &'a mut super::static_step::GraphStatic,
        /// A QSA indexer's kept-cell mask for the next attention node,
        /// `[k, 1, 1, len]` (replaces the step's causal mask).
        sparse: Option<Tensor<4>>,
        /// Fixed mask buffers by indexer node, where the step is recorded
        /// in parts past the dense limit: the indexer writes its row into
        /// its buffer in place and the recorded attention behind it reads
        /// that buffer, so a sparse mask no longer clears the recordings.
        /// Empty where no recording reads a mask (the batch step).
        masks: &'a [(usize, std::sync::Arc<std::sync::Mutex<Tensor<4>>>)],
        /// Indexer keys a recorded piece leaves for the host to keep, by
        /// node: the key write is recorded and selection is not this
        /// step's (attention is dense). `None`: indexers select as usual.
        keys: Option<&'a mut Vec<(usize, Tensor<3>)>>,
        /// Per-layer rows looked up before the step, by node: a recorded
        /// [`Block::LayerRows`] whose table is at home reads its row here
        /// instead of gathering it inside the recording.
        rows: &'a [(usize, Tensor<3>)],
    },
}

/// A 1-D or 2-D int tensor's values on the host (a per-slot node's token
/// ids / positions).
fn host_ints<const D: usize>(t: &Tensor<D, Int>) -> Vec<usize> {
    t.clone()
        .into_data()
        .convert::<i64>()
        .try_into_vec::<i64>()
        .expect("ints read back")
        .into_iter()
        .map(|v| usize::try_from(v).expect("non-negative"))
        .collect()
}

/// A static step's positions per slot: the caller's host copy when it gave
/// one ([`Exec::Static`]'s `host`), else read back from the tensor — a
/// read-back waits for everything queued before it, and the host wrote
/// these values just before the step.
fn step_positions(host: &[(u32, usize)], positions: &Tensor<1, Int>) -> Vec<usize> {
    debug_assert!(host.is_empty() || host.len() == positions.dims()[0], "a host copy per slot, or none");
    if host.is_empty() { host_ints(positions) } else { host.iter().map(|&(_, p)| p).collect() }
}

/// A static step's token ids per slot, as [`step_positions`].
fn step_tokens(host: &[(u32, usize)], tokens: &Tensor<2, Int>) -> Vec<u32> {
    debug_assert!(host.is_empty() || host.len() == tokens.dims()[0], "a host copy per slot, or none");
    if host.is_empty() {
        host_ints(tokens).into_iter().map(|id| u32::try_from(id).expect("token id fits u32")).collect()
    } else {
        host.iter().map(|&(id, _)| id).collect()
    }
}

/// Run `f` on each slot's row of `x` (`[k, 1, d]`) with its index, and
/// stack the rows back.
fn per_slot(x: Tensor<3>, mut f: impl FnMut(usize, Tensor<3>) -> Tensor<3>) -> Tensor<3> {
    let k = x.dims()[0];
    Tensor::cat((0..k).map(|s| f(s, x.clone().narrow(0, s, 1))).collect(), 0)
}

/// A walk's end over each piece of a prompt, as one: rows the head or hidden
/// output kept per piece are put together; a last-row-only output keeps the
/// final piece's.
fn joined(mut outs: Vec<(usize, Result<Tensor<2>, Tensor<3>>)>) -> Result<Tensor<2>, Tensor<3>> {
    let every = outs.iter().all(|(n, r)| match r {
        Ok(t) => t.dims()[0] == *n,
        Err(t) => t.dims()[1] == *n,
    });
    if !every {
        return outs.pop().expect("at least one piece").1;
    }
    let (oks, errs): (Vec<_>, Vec<_>) = outs.into_iter().map(|(_, r)| r).partition(Result::is_ok);
    // Every piece stops at the same node (same `until`): a mix would
    // drop rows.
    assert!(oks.is_empty() || errs.is_empty(), "prefill pieces stopped at different nodes");
    if errs.is_empty() {
        Ok(Tensor::cat(oks.into_iter().map(|r| r.ok().expect("ok")).collect(), 0))
    } else {
        Err(Tensor::cat(errs.into_iter().map(|r| r.err().expect("err")).collect(), 1))
    }
}

/// A walk's values, by slot.
pub(super) type Slots = Vec<Option<Tensor<3>>>;

/// What a run stops at.
pub(super) enum Until {
    /// Through the head: logits.
    Logits,
    /// Up to (not including) the head: the final hidden state.
    Hidden,
    /// Up to the last node that keeps state: nothing is read, the caches
    /// advance.
    State,
}

impl Graph {
    /// The first node behind every one that keeps a row for later, when
    /// layers stand there and all of it treats each row on its own: only the
    /// rows somebody reads have to go there. `None`: the graph is not of that
    /// kind.
    pub(super) fn tail(&self) -> Option<usize> {
        let keeps = |b: &Block| !matches!(b, Block::Attn { kind: AttnKind::Borrowed | AttnKind::Cross { .. }, .. }) && b.state().is_some();
        let from = self.nodes.iter().rposition(|n| keeps(&n.block))? + 1;
        let alone = |b: &Block| {
            matches!(
                b,
                Block::RmsNorm(_) | Block::LayerNorm(_) | Block::Rotate { .. } | Block::Experts(_) | Block::Route(_) | Block::Add | Block::Scale(_) | Block::LayerInput(_) | Block::Head(_)
                    | Block::Attn { kind: AttnKind::Borrowed | AttnKind::Cross { .. }, .. }
            )
        };
        // Worth it where whole layers keep nothing. Behind the last keys of
        // any other model stands one feed-forward part, and one row through
        // it alone is summed in another order than among the prompt's.
        let layers = self.nodes[from..].iter().any(|n| matches!(n.block, Block::Attn { kind: AttnKind::Borrowed, .. }));
        (layers && self.nodes[from..].iter().all(|n| alone(&n.block))).then_some(from)
    }

    /// A fresh cache for one generation.
    #[must_use]
    pub fn fresh_cache(&self) -> GraphCache {
        GraphCache { states: self.state.iter().map(|k| NodeState::fresh(*k)).collect(), tap: None, host: Arc::clone(&self.host) }
    }

    fn embed_param(&self) -> Option<burn::module::Param<Tensor<2>>> {
        self.nodes.iter().find_map(|n| match &n.block {
            Block::Embed(e) => Some(e.weight.clone()),
            _ => None,
        })
    }

    fn embed_weight(&self) -> Tensor<2> {
        self.nodes
            .iter()
            .find_map(|n| match &n.block {
                Block::Embed(e) => Some(crate::nn::kquant::embed_table(&e.weight)),
                _ => None,
            })
            .expect("a tied head needs an Embed node")
    }

    fn run(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        let mut chunk = self.prefill_chunk(ids.len(), past, device);
        if ids.len() == 1 || crate::backend::is_flex(device) || !super::place::placed(self) {
            return self.run_pieces(ids, past, cache, device, until, chunk);
        }
        // A prompt on a card shared with this model's own weights: when an
        // allocation fails, weights go home and it runs again from the state
        // it started with, in smaller pieces.
        super::place::prompt(self, ids.len(), || {
            let before = cache.snapshot();
            loop {
                let e = match super::place::attempt(device, || self.run_pieces(ids, past, cache, device, until, chunk)) {
                    Ok(out) => {
                        super::place::note_request(self, past + ids.len());
                        return out;
                    }
                    Err(e) => e,
                };
                *cache = before.snapshot();
                // Only a missing allocation is answered with room and
                // smaller pieces. Anything else is a bug or a device that
                // failed for good: it goes on as it is, before any weight
                // moves, instead of being hidden by a retry.
                assert!(super::place::short_of_memory(&e), "{e}");
                let sent = super::place::make_room_after_failure(self);
                let smaller = self.advances_in_pieces() && chunk > 64;
                assert!(sent || smaller, "{e}");
                if smaller {
                    chunk = (chunk.min(ids.len()).next_power_of_two() / 2).max(64);
                }
                super::place::note_did_not_fit();
                eprintln!("[mummu] a prompt of {} tokens did not fit beside the weights ({e}): {}pieces of {chunk}, again", ids.len(), if sent { "experts went home, " } else { "" });
            }
        })
    }

    /// Can the state advance a piece of a prompt at a time?
    pub(crate) fn advances_in_pieces(&self) -> bool {
        !self.state.is_empty() && self.state.iter().all(|k| matches!(k, StateKind::Kv | StateKind::Conv | StateKind::Delta | StateKind::Ple | StateKind::Index))
    }

    /// [`Self::run`] in pieces of at most `chunk` tokens.
    fn run_pieces(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
        chunk: usize,
    ) -> Result<Tensor<2>, Tensor<3>> {
        if chunk >= ids.len() {
            return self.run_from(ids, None, past, cache, device, until);
        }
        // Experts at home gain nothing from more rows at once: only prompts
        // that lend them go this way (or a measurement that asks for it).
        let layers = |p: &crate::nn::ExpertPool| p.lends() || self.layers_on.load(std::sync::atomic::Ordering::Relaxed);
        // A layer that reads another's keys must not see those of later pieces.
        let borrows = self.nodes.iter().any(|n| matches!(n.block, Block::Attn { kind: AttnKind::Borrowed, .. }));
        if !borrows && self.nodes.iter().any(|n| n.block.routed().is_some_and(|r| layers(&r.pool) && r.pool.away(r.layer, device))) {
            return self.run_layers(ids, past, cache, device, until, chunk);
        }
        // A long prefill whose one-shot transients would not fit the
        // accelerator's free memory runs through the cache a piece at a
        // time (attention `chunk x (past + chunk)`; the same math as one
        // shot). Rows the head or hidden output kept per piece are joined;
        // a last-row-only output keeps the final piece's.
        let mut outs = Vec::new();
        // The tap holds the whole prompt's rows, as in one shot.
        let mut taps = Vec::new();
        let mut at = past;
        for piece in ids.chunks(chunk) {
            outs.push((piece.len(), self.run_from(piece, None, at, cache, device, until)));
            taps.extend(cache.tap.take());
            at += piece.len();
        }
        cache.tap = (!taps.is_empty()).then(|| Tensor::cat(taps, 1));
        if matches!(until, Until::State) {
            return outs.pop().expect("at least one piece").1; // nobody reads them
        }
        joined(outs)
    }

    /// [`Self::run_pieces`] a layer at a time: every piece goes up to the next
    /// routed experts, then the rows of all of them go through those together,
    /// and on. The same math in another order (a node's state still meets the
    /// tokens in theirs). For experts that are copied to the card for a batch:
    /// piece after piece, a long prompt would send for the same ones once a
    /// piece. Between the layers only the pieces' residuals wait.
    /// Those rows are more than [`super::place::piece`]; they fit the reserve
    /// because `ExpertPool::prompt_batch` takes no more than is left of it.
    fn run_layers(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
        chunk: usize,
    ) -> Result<Tensor<2>, Tensor<3>> {
        struct Lane<'a> {
            ids: &'a [u32],
            past: usize,
            pos: Positions,
            slots: Slots,
            last: usize,
            out: Option<Result<Tensor<2>, Tensor<3>>>,
        }
        let scoped = || {
            let _s = crate::prof::scope("forward");
            let mut at = past;
            let mut lanes: Vec<Lane<'_>> = ids
                .chunks(chunk)
                .map(|ids| {
                    let (t, past) = (ids.len(), at);
                    at += t;
                    Lane { ids, past, pos: Positions::none(), slots: vec![None; self.num_slots], last: 0, out: None }
                })
                .collect();
            let mut taps = Vec::new();
            let mut from = 0;
            while from < self.nodes.len() {
                let routed = self.nodes[from..].iter().position(|n| n.block.routed().is_some()).map(|n| from + n);
                let to = routed.unwrap_or(self.nodes.len());
                for l in &mut lanes {
                    let pos = std::mem::replace(&mut l.pos, Positions::none());
                    let mut cx = Exec::Dynamic { ids: l.ids, past: l.past, cache: &mut *cache, pos, embeds: None, side: &[] };
                    let mut diag = Diag { last: l.last, whole: true, ..Diag::default() };
                    let out = self.walk_span(&mut cx, device, until, &mut l.slots, from..to, &mut diag);
                    if let Exec::Dynamic { pos, .. } = cx {
                        l.pos = pos;
                    }
                    l.last = diag.last;
                    l.out = l.out.take().or(out);
                    taps.extend(cache.tap.take());
                }
                let Some(ni) = routed else { break };
                let n = &self.nodes[ni];
                let r = n.block.routed().expect("found above");
                let batch = r.pool.prompt_batch(r.layer, r.pool.top_k(r.way().top_k), device).max(chunk);
                for lanes in lanes.chunks_mut((batch / chunk).max(1)) {
                    let mut slots: Slots = vec![None; self.num_slots];
                    // The rows, and the choice made for them if they come
                    // with one.
                    for (&s, take) in n.inputs.iter().zip(&n.take) {
                        let rows = lanes.iter_mut().map(|l| if *take { l.slots[s].take() } else { l.slots[s].clone() }.expect("slot written")).collect();
                        slots[s] = Some(Tensor::cat(rows, 1));
                    }
                    let mut cx = Exec::Dynamic { ids: lanes[0].ids, past: lanes[0].past, cache: &mut *cache, pos: Positions::none(), embeds: None, side: &[] };
                    let _ = self.walk_span(&mut cx, device, until, &mut slots, ni..ni + 1, &mut Diag { whole: true, ..Diag::default() });
                    let y = slots[n.output].take().expect("the experts answered");
                    let mut at = 0;
                    for l in lanes {
                        l.slots[n.output] = Some(y.clone().narrow(1, at, l.ids.len()));
                        l.last = n.output;
                        at += l.ids.len();
                    }
                }
                from = ni + 1;
            }
            cache.tap = (!taps.is_empty()).then(|| Tensor::cat(taps, 1));
            let outs = lanes.into_iter().map(|mut l| (l.ids.len(), l.out.unwrap_or_else(|| Err(l.slots[l.last].take().expect("graph wrote its last slot")))));
            joined(outs.collect())
        };
        self.on_pool(ids.len(), device, || crate::flex::switches::scoped(Some(Arc::clone(&self.host)), scoped))
    }

    /// The device memory a prompt piece of `c` tokens after `past` needs
    /// while it runs: every attention node's scores, softmax and mask over
    /// `c x (past + c)`, the head's logits (when `every_row` is asked for, else
    /// one row, which is nothing), the widest FFN's live
    /// activations ([`activation_peak_per_token_bytes`]), a routed mixture's
    /// router logits and gathered rows, and the K/V rows the piece adds.
    /// What [`Self::prefill_chunk`] sizes pieces by and placement reserves.
    pub(super) fn piece_memory(&self, past: usize, every_row: bool) -> MemModel {
        let (mut heads, mut kv, mut ffn, mut routed) = (0usize, 0usize, 0u64, 0u64);
        for n in &self.nodes {
            match &n.block {
                Block::Attn { shape, kind, .. } => {
                    heads = heads.max(shape.num_heads);
                    if *kind != AttnKind::Borrowed {
                        kv += 2 * shape.num_kv_heads * shape.head_dim;
                    }
                }
                Block::Experts(p) => {
                    for a in p.pool.always(p.layer) {
                        ffn = ffn.max(activation_peak_per_token_bytes(a.weights.gate.val().dims()[1]));
                    }
                    let r = &p.routed;
                    let home = p.pool.home(p.layer, 0);
                    // Of experts end to end every unit runs for each token,
                    // and no token's row is gathered.
                    let (units, gathered) = match home.packed() {
                        Some((row, _)) => (row.shape()[0], 0),
                        None => (home.kquant_sites().map_or(self.hidden, |s| s[0].shape().0) * r.top_k, r.top_k),
                    };
                    let rows = 4 * (r.n_experts + 2 * self.hidden * (1 + gathered)) as u64;
                    routed = routed.max(rows + activation_peak_per_token_bytes(units));
                }
                _ => {}
            }
        }
        let scores = (4 * (3 * heads + 1)) as f64;
        let per_token = (4 * (usize::from(every_row) * self.vocab + kv)) as f64 + ffn.max(routed) as f64;
        MemModel { a0: 0.0, a1: scores * past as f64 + per_token, a2: scores }
    }

    /// Tokens per prefill piece on `device`: all of `t` unless the one-shot
    /// transients (every attention node's scores, softmax and mask over
    /// `t x (past + t)`, and the logits when every row is asked for) would
    /// exceed half the memory available there ([`crate::vram::available_on`]),
    /// then the largest power of two that fits
    /// (at least 64, and 64 when the driver does not say). Host runs and graphs whose state cannot advance a
    /// piece at a time run in one shot.
    pub(super) fn prefill_chunk(&self, t: usize, past: usize, device: &Device) -> usize {
        if t <= 64 || crate::backend::is_flex(device) || !self.advances_in_pieces() {
            return t;
        }
        super::place::make_room(self, past + t);
        self.piece_within(t, past, crate::vram::available_on(device).map_or(0, |m| m / 2))
    }

    /// [`Self::prefill_chunk`] where `free` bytes may be taken.
    pub(super) fn piece_within(&self, t: usize, past: usize, free: u64) -> usize {
        let model = self.piece_memory(past, crate::models::AllRows::active());
        let bytes = |c: usize| model.peak_bytes(c) as u64;
        // A piece is no larger than the reserve is made for: a larger one
        // takes more, the reserve grows to what it took, and the next one
        // finds that room free and grows too (Qwen4-35B: from 2.5 to 5.2 GB,
        // three layers' experts).
        let most = super::place::piece(self).unwrap_or(t);
        if t <= most && bytes(t) <= free {
            return t;
        }
        let mut c = (t.next_power_of_two() / 2).min(most.max(1));
        while c > 64 && bytes(c) > free {
            c /= 2;
        }
        c.max(64)
    }

    /// [`Self::run`] for a caller that reads only the last row (logits) or
    /// nothing: a long prompt walks the graph in micro-batches
    /// ([`crate::flex::switches::Profile::micro_batch`] on the host,
    /// [`crate::flex::switches::Profile::device_batch`] on an accelerator,
    /// both raced by auto), so a layer's activations stay in cache between
    /// its ops. Exact, like the
    /// decode driver's own chunking: each batch attends to every cached row.
    fn run_micro(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        let host = crate::backend::is_flex(device);
        // A split graph is not re-cut here: its span walks a layer at a time
        // in the placement's pieces ([`Graph::run_pieces`]), and cutting it
        // at a raced batch size would lend the same experts once a cut.
        let n = if host {
            self.host.micro_batch()
        } else if super::place::split(self) {
            usize::MAX
        } else {
            self.host.device_batch()
        };
        if ids.len() <= n || crate::models::AllRows::active() || !(host || self.advances_in_pieces()) {
            return self.run(ids, past, cache, device, until);
        }
        let last = (ids.len() - 1) / n * n;
        let mut taps = Vec::new();
        for at in (0..last).step_by(n) {
            let _ = self.run(&ids[at..at + n], past + at, cache, device, &Until::State);
            taps.extend(cache.tap.take());
            if at == 0 {
                cache.reserve(past + ids.len());
            }
        }
        let out = self.run(&ids[last..], past + last, cache, device, until);
        if !taps.is_empty() {
            // The tap covers every row of the call, as one walk's does.
            taps.extend(cache.tap.take());
            cache.tap = Some(Tensor::cat(taps, 1));
        }
        out
    }

    /// Put `pool` in `slot` ([`Graph::pool`], [`Graph::prefill_pool`] or
    /// [`Graph::draft_pool`]).
    pub(crate) fn use_pool(&self, slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>, pool: &Arc<rayon::ThreadPool>) {
        if let Ok(mut g) = slot.write() {
            *g = Some(Arc::clone(pool));
        }
    }

    /// [`Self::use_pool`] of a pool nobody else has.
    pub(crate) fn set_pool(&self, slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>, pool: rayon::ThreadPool) {
        self.use_pool(slot, &Arc::new(pool));
    }

    fn run_from(
        &self,
        ids: &[u32],
        embeds: Option<Tensor<3>>,
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        if crate::backend::is_flex(device) {
            crate::flex::keep_large_blocks();
        }
        let rows = embeds.as_ref().map_or(ids.len(), |e| e.dims()[1]);
        self.on_pool(rows, device, || self.run_scoped(ids, embeds, past, cache, device, until))
    }

    /// `f` on the tuned pool for `rows` rows (the prefill one for a prompt),
    /// unless already on a pool.
    fn on_pool<R: Send>(&self, rows: usize, device: &Device, f: impl FnOnce() -> R + Send) -> R {
        let held = |slot: &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>| slot.read().ok().and_then(|p| p.clone());
        // One row decodes a token, a few verify a draft; both have a choice of
        // their own, and a wide draft step (six rows and more) another.
        // More are a prompt.
        let own = match rows {
            0 | 1 => None,
            r if r <= 5 => held(&self.draft_pool),
            r if r <= crate::spec::MAX_WINDOW + 1 => held(&self.wide_draft_pool).or_else(|| held(&self.draft_pool)),
            _ => held(&self.prefill_pool),
        };
        let pool = own.or_else(|| held(&self.pool));
        if let Some(p) = pool
            && p.current_thread_index().is_none()
        {
            // The worker is another thread: the every-row scope of
            // `forward_rows` (a thread-local) goes with the forward.
            // So does the caller's device stream (a split graph has host
            // threads and runs on an accelerator).
            let all = crate::models::AllRows::active();
            let best = crate::models::BestOnly::active();
            let stream = crate::home::current_stream();
            // And what may stop it, asked at every node.
            let ask = crate::init::asked();
            let stop = crate::init::stop();
            let on = |p: &rayon::ThreadPool, team: bool| {
                p.install(|| {
                    let _rows = crate::models::AllRows::carry(all);
                    let _best = crate::models::BestOnly::carry(best);
                    let run = || crate::init::stoppable(stop, || crate::init::asking(ask, || crate::home::on_stream(stream, f)));
                    if team { crate::flex::team::scoped(run) } else { run() }
                })
            };
            // Such a step as one parallel region, where that is faster.
            let (ways, team) = match rows {
                _ if !crate::backend::is_flex(device) => (None, false),
                1 => (self.host.ways(), self.host.team()),
                r if (2..=5).contains(&r) => (self.host.draft_ways(), self.host.draft_team()),
                r if (6..=crate::spec::MAX_WINDOW + 1).contains(&r) => match self.host.wide_draft_ways() {
                    // Until the wide steps are raced themselves they run as
                    // the short ones do, on the pool chosen above.
                    None if held(&self.wide_draft_pool).is_none() => (self.host.draft_ways(), self.host.draft_team()),
                    ways => (ways, self.host.wide_draft_team()),
                },
                _ => (None, false),
            };
            return match ways {
                Some(ways) => ways.run(rows, on),
                None => on(&p, team),
            };
        }
        f()
    }

    fn run_scoped(
        &self,
        ids: &[u32],
        embeds: Option<Tensor<3>>,
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        crate::flex::switches::scoped(Some(Arc::clone(&self.host)), || self.run_from_here(ids, embeds, past, cache, device, until))
    }

    fn run_from_here(
        &self,
        ids: &[u32],
        embeds: Option<Tensor<3>>,
        past: usize,
        cache: &mut GraphCache,
        device: &Device,
        until: &Until,
    ) -> Result<Tensor<2>, Tensor<3>> {
        let t = ids.len();
        assert!(t >= 1, "onboard graph: need at least one token");
        assert_eq!(cache.states.len(), self.state.len(), "onboard graph: cache from another graph");
        let mut cx = Exec::Dynamic {
            ids,
            past,
            cache,
            pos: Positions::none(),
            embeds,
            side: &[],
        };
        self.walk(&mut cx, device, until)
    }

    /// One walk over the nodes, dynamic or static (see [`Exec`]).
    pub(super) fn walk(&self, cx: &mut Exec<'_>, device: &Device, until: &Until) -> Result<Tensor<2>, Tensor<3>> {
        let _s = crate::prof::scope("forward");
        let mut slots: Vec<Option<Tensor<3>>> = vec![None; self.num_slots];
        let mut diag = Diag {
            pools: match cx {
                Exec::Dynamic { ids, .. } if ids.len() > 1 && super::diag::pool_trace() => Some(super::diag::PoolTrace::default()),
                _ => None,
            },
            ..Diag::default()
        };
        let out = self.walk_span(cx, device, until, &mut slots, 0..self.nodes.len(), &mut diag);
        if let (Some(p), Exec::Dynamic { ids, past, .. }) = (diag.pools.as_mut(), &*cx) {
            p.report(ids.len(), *past);
        }
        out.unwrap_or_else(|| Err(slots[diag.last].take().expect("graph wrote its last slot")))
    }

    /// One token through `spans` in order, `reps` times on fresh state: the
    /// seconds each span took per run (each waited for), and the slots as
    /// they were before each span in the last run. Nodes run where they are,
    /// routed ones without their experts ([`WithoutExperts`]).
    pub(super) fn time_spans(&self, spans: &[std::ops::Range<usize>], device: &Device, reps: usize) -> (Vec<Vec<f64>>, Vec<Slots>) {
        let _alone = WithoutExperts::here();
        let mut took = vec![Vec::with_capacity(reps); spans.len()];
        let mut before = Vec::new();
        for _ in 0..reps {
            before.clear();
            let mut cache = self.fresh_cache();
            let mut slots: Slots = vec![None; self.num_slots];
            for (s, span) in spans.iter().enumerate() {
                before.push(slots.clone());
                let t = std::time::Instant::now();
                self.one_token(span.clone(), &mut slots, &mut cache, device);
                took[s].push(t.elapsed().as_secs_f64());
            }
        }
        (took, before)
    }

    /// Seconds `span` takes for one token entering with `slots`, over
    /// `steps` runs in a row, waited for once at the end; routed nodes
    /// without their experts ([`WithoutExperts`]).
    pub(super) fn time_span(&self, span: &std::ops::Range<usize>, slots: &Slots, device: &Device, steps: usize) -> f64 {
        let _alone = WithoutExperts::here();
        let t = std::time::Instant::now();
        for i in 0..steps {
            let (mut slots, mut cache) = (slots.clone(), self.fresh_cache());
            let last = self.one_token_from(span.clone(), &mut slots, &mut cache, device);
            if i + 1 == steps {
                drop(last);
            }
        }
        let _ = Device::sync(device);
        t.elapsed().as_secs_f64() / steps.max(1) as f64
    }

    /// [`Self::one_token_from`], its result waited for.
    fn one_token(&self, span: std::ops::Range<usize>, slots: &mut Slots, cache: &mut GraphCache, device: &Device) {
        if let Some(y) = self.one_token_from(span, slots, cache, device) {
            let _ = Device::sync(&y);
        }
    }

    /// Nodes `span` for a one-token prompt; the device its output is on.
    fn one_token_from(&self, span: std::ops::Range<usize>, slots: &mut Slots, cache: &mut GraphCache, device: &Device) -> Option<Device> {
        let last = self.nodes.get(span.end.checked_sub(1)?)?.output;
        let mut cx = Exec::Dynamic { ids: &[1], past: 0, cache, pos: Positions::none(), embeds: None, side: &[] };
        match self.walk_span(&mut cx, device, &Until::Logits, slots, span, &mut Diag::default()) {
            Some(Ok(y)) => Some(y.device()),
            Some(Err(y)) => Some(y.device()),
            None => slots[last].as_ref().map(Tensor::device),
        }
    }

    /// [`Self::walk_span`] of a decode step's part: the logits, when `span`
    /// has the head.
    pub(super) fn walk_part(&self, cx: &mut Exec<'_>, device: &Device, slots: &mut Slots, span: std::ops::Range<usize>) -> Option<Tensor<2>> {
        self.walk_span(cx, device, &Until::Logits, slots, span, &mut Diag::default()).and_then(Result::ok)
    }

    /// Nodes `span` over `slots`: `Some` when a head returned (or the
    /// hidden state stopped at one), `None` at the end of the span.
    #[allow(clippy::too_many_lines)]
    fn walk_span(
        &self,
        cx: &mut Exec<'_>,
        device: &Device,
        until: &Until,
        slots: &mut [Option<Tensor<3>>],
        span: std::ops::Range<usize>,
        diag: &mut Diag<'_>,
    ) -> Option<Result<Tensor<2>, Tensor<3>>> {
        let mut spliced = false;
        // The output of the node named here, already computed: a norm over
        // the residual sum before it runs in the sum's own kernel.
        let mut ahead: Option<(usize, Tensor<3>)> = None;
        // The norm the node named here does itself, on the row it is given.
        let mut inside: Option<(usize, &RmsNorm)> = None;
        // The residual sum named here is already in the output before it.
        let mut summed: Option<usize> = None;
        let end = span.end;
        // Where the rows nobody reads end, and what of them goes on.
        let tail = match cx {
            Exec::Dynamic { ids, pos, side: [], .. } if ids.len() > 1 && pos.pad.is_none() && !super::teacher::active() && diag.seen.is_none() && !diag.whole => match until {
                Until::State => self.tail(),
                Until::Logits if !crate::models::AllRows::active() => self.tail(),
                _ => None,
            },
            _ => None,
        };
        for ni in span {
            crate::init::checkpoint();
            if tail == Some(ni)
                && let Exec::Dynamic { ids, past, pos, .. } = &mut *cx
            {
                if matches!(until, Until::State) {
                    return slots[diag.last].take().map(Err);
                }
                // The walk goes on as one of the last token.
                let before = ids.len() - 1;
                for x in slots.iter_mut().filter_map(Option::as_mut).filter(|x| x.dims()[1] == ids.len()) {
                    *x = x.clone().narrow(1, before, 1);
                }
                (*ids, *past, *pos) = (&ids[before..], *past + before, Positions::none());
            }
            let n = &self.nodes[ni];
            let _s = crate::prof::scope(n.block.name());
            let nd = n.device.as_ref().unwrap_or(device);
            let framed = matches!(cx, Exec::Static { .. }) && diag.seen.is_none() && !super::teacher::active() && !super::diag::trace_enabled();
            let takes_all = framed && n.inputs.first().and_then(|&i| slots[i].as_ref()).is_some_and(one_row) && self.takes(ni, nd).0;
            // What this node does of its neighbours' work.
            let mut around = crate::nn::Around { norm: inside.take_if(|(at, _)| *at == ni).map(|i| i.1), plus: None };
            if framed
                && self.takes(ni, nd).1
                && let Some(other) = self.sum_behind(ni, end, device)
                && let Some(r) = &slots[other]
                && r.device() == *nd
                && one_row(r)
                && slots[n.inputs[0]].as_ref().is_some_and(one_row)
            {
                let d = r.dims()[2];
                around.plus = Some(r.clone().reshape([1, d]));
                summed = Some(ni + 1);
            }
            let mut arg = |k: usize| -> Tensor<3> {
                let s = n.inputs[k];
                let t = if n.take[k] {
                    slots[s].take().expect("slot written")
                } else {
                    slots[s].clone().expect("slot written")
                };
                if t.device() == *nd { t } else { t.to_device(nd) }
            };
            let y = match &n.block {
                Block::Embed(_) if matches!(cx, Exec::Dynamic { embeds: Some(_), .. }) => {
                    let Exec::Dynamic { embeds, .. } = cx else { unreachable!() };
                    spliced = true;
                    embeds.take().expect("matched Some")
                }
                // Spliced rows are already primal: the table's restore is skipped.
                Block::Rotate { inverse: true, .. } if spliced && ni > 0 && matches!(self.nodes[ni - 1].block, Block::Embed(_)) => arg(0),
                Block::Embed(e) => {
                    if let (Exec::Dynamic { ids, .. }, Modality::CausalLm) = (&*cx, self.modality) {
                        let far = ids.iter().find(|&&i| usize::try_from(i).map_or(true, |i| i >= self.vocab));
                        assert!(far.is_none(), "token {} has no row in a table of {}", far.unwrap_or(&0), self.vocab);
                    }
                    crate::nn::kquant::embed(e, token_ids(cx, &e.weight.val().device()))
                }
                Block::LayerRows(r) => {
                    let row = match &*cx {
                        Exec::Static { rows, .. } => rows.iter().find(|(n, _)| *n == ni).map(|(_, t)| t.clone()),
                        Exec::Dynamic { .. } => None,
                    };
                    match row {
                        Some(row) => r.forward_rows(arg(0), row),
                        None => {
                            let ids = token_ids(cx, &r.table.weight.val().device());
                            r.forward(arg(0), ids)
                        }
                    }
                }
                Block::LayerInput(l) => {
                    let x = arg(0);
                    l.forward(x, arg(1))
                }
                Block::AltUpExpand(m) => m.expand(arg(0)),
                Block::AltUpCollapse(m) => m.collapse(arg(0)),
                Block::AltUpPredict(m) => m.predict(arg(0)),
                Block::AltUpCorrect(m) => {
                    let pred = arg(0);
                    m.correct(pred, arg(1))
                }
                Block::Laurel(m) => m.forward(arg(0)),
                Block::AltUpRows(m) => {
                    let res = arg(0);
                    m.forward(res, arg(1))
                }
                Block::PosEmbed { pos, types } => {
                    let x = arg(0);
                    let at = match cx {
                        Exec::Dynamic { ids, past, .. } => Tensor::<1, Int>::arange(
                            i64::try_from(*past).expect("position fits i64")
                                ..i64::try_from(*past + ids.len()).expect("position fits i64"),
                            device,
                        )
                        .reshape([1, ids.len()]),
                        Exec::Static { positions, .. } => {
                            let k = positions.dims()[0];
                            (*positions).clone().reshape([k, 1])
                        }
                    };
                    let [b, tt] = at.dims();
                    let x = match pos {
                        Some(pos) => x.add(pos.forward(at)),
                        None => x,
                    };
                    match types {
                        Some(ty) => x.add(ty.forward(Tensor::<2, Int>::zeros([b, tt], device))),
                        None => x,
                    }
                }
                Block::Act(a) => a.apply(arg(0)),
                Block::RmsNorm(m) => {
                    let x = arg(0);
                    match ahead.take_if(|(at, _)| *at == ni) {
                        Some((_, y)) => y,
                        None if framed && one_row(&x) && self.norm_waits(ni, end, device) => {
                            inside = Some((ni + 1, m));
                            x
                        }
                        None => crate::nn::kquant_gpu::rms_norm(m, x),
                    }
                }
                Block::LayerNorm(m) => m.forward(arg(0)),
                Block::Linear(l) => l.forward(arg(0)),
                Block::Rotate { rot, inverse } => {
                    let x = arg(0);
                    let c = rot.on(&x.device());
                    if *inverse { c.inverse(x) } else { c.forward(x) }
                }
                Block::Attn { attn, kind, shape, rope, state, had, window, .. } => match (kind, &mut *cx) {
                    (AttnKind::Causal, Exec::Dynamic { ids, past, cache, pos, .. }) if rope.is_none() => {
                        let mask = pos.sparse.take().or_else(|| pos.mask(ids.len(), *past, None, device)).map(|m| if nd == device { m } else { m.to_device(nd) });
                        let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        attn.forward_unrotated(arg(0), *shape, mask.as_ref(), kv, None)
                    }
                    (AttnKind::Causal, Exec::Dynamic { ids, past, cache, pos, .. }) => {
                        let r = rope.as_ref().expect("causal attention carries its RoPE");
                        let (cos, sin, q) = pos.get(r, ids.len(), *past, device).clone();
                        let sparse = pos.sparse.take();
                        // A padded batch's mask is no plain causal mask: the
                        // fused kernel must not apply causality in its place.
                        let causal_mask = sparse.is_none() && pos.pad.is_none();
                        let mask = sparse.or_else(|| pos.mask(ids.len(), *past, *window, device));
                        let (cos, sin, q, mask) = if nd == device {
                            (cos, sin, q, mask)
                        } else {
                            (cos.to_device(nd), sin.to_device(nd), q.map(|(c, s)| (c.to_device(nd), s.to_device(nd))), mask.map(|m| m.to_device(nd)))
                        };
                        let NodeState::Kv(kv) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        let lh = had.as_ref().map(|h| h.on(nd));
                        attn.forward_folded(
                            arg(0),
                            *shape,
                            &PositionTables { cos: &cos, sin: &sin, qcos: q.as_ref().map(|q| &q.0), qsin: q.as_ref().map(|q| &q.1), mask: mask.as_ref(), causal_mask, window: *window },
                            kv,
                            lh.as_ref(),
                        )
                    }
                    (AttnKind::Causal, Exec::Static { st, positions: _positions, host: _host, .. }) if rope.is_none() => {
                        // Unrotated causal attention keeps a per-slot cache.
                        // The position only checks the cache's length, so it
                        // is read (from the host copy where there is one)
                        // under debug assertions alone.
                        #[cfg(debug_assertions)]
                        let pos = step_positions(_host, _positions);
                        per_slot(arg(0), |s, xs| {
                            let NodeState::Kv(kv) = st.slot_state(*state, s) else { unreachable!("per-slot KV") };
                            if pos[s] == 0 {
                                *kv = None;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert_eq!(kv.as_ref().map_or(0, |e| e.k.dims()[2]), pos[s]);
                            attn.forward_unrotated(xs, *shape, None, kv, None)
                        })
                    }
                    (AttnKind::Causal, Exec::Static { steps, st, sparse, .. }) => {
                        let (store, kv) = st.kv_layer(*state);
                        let step = &steps.steps[store];
                        let lh = had.as_ref().map(|h| h.on(nd));
                        match sparse.take() {
                            Some(mask) => {
                                let step = crate::nn::static_kv::StepInputs {
                                    cos: step.cos.clone(),
                                    sin: step.sin.clone(),
                                    qcos: step.qcos.clone(),
                                    qsin: step.qsin.clone(),
                                    write_rows: step.write_rows.clone(),
                                    mask: crate::nn::static_kv::Late::Made(mask.to_device(&step.cos.device())),
                                    len: step.len,
                                    positions: step.positions.clone(),
                                    causal: false,
                                    window: None,
                                };
                                attn.forward_static_folded(arg(0), *shape, &step, kv, lh.as_ref(), around)
                            }
                            None => attn.forward_static_folded(arg(0), *shape, step, kv, lh.as_ref(), around),
                        }
                    }
                    (AttnKind::Borrowed, Exec::Dynamic { ids, past, cache, pos, .. }) => {
                        let r = rope.as_ref().expect("causal attention carries its RoPE");
                        let (cos, sin, q) = pos.get(r, ids.len(), *past, device).clone();
                        let mask = pos.mask(ids.len(), *past, *window, device);
                        let (cos, sin, q, mask) = if nd == device { (cos, sin, q, mask) } else { (cos.to_device(nd), sin.to_device(nd), q.map(|(c, s)| (c.to_device(nd), s.to_device(nd))), mask.map(|m| m.to_device(nd))) };
                        let tables = PositionTables { cos: &cos, sin: &sin, qcos: q.as_ref().map(|q| &q.0), qsin: q.as_ref().map(|q| &q.1), mask: mask.as_ref(), causal_mask: true, window: *window };
                        let NodeState::Kv(kv) = &cache.states[*state] else { unreachable!("checked by finalize") };
                        // A span timed on its own has no layer before it.
                        let alone = (kv.is_none() && WITHOUT_EXPERTS.get()).then(|| {
                            let none = || Tensor::<4>::zeros([1, shape.num_kv_heads, *past + ids.len(), shape.head_dim], (nd, crate::backend::float_dtype(nd)));
                            Some(crate::nn::KvEntry::plain(none(), none()))
                        });
                        attn.forward_borrowed(arg(0), *shape, &tables, alone.as_ref().unwrap_or(kv))
                    }
                    (AttnKind::Borrowed, Exec::Static { steps, st, .. }) => {
                        let (store, kv) = st.kv_layer(*state);
                        attn.forward_static_borrowed(arg(0), *shape, &steps.steps[store], kv)
                    }
                    (AttnKind::Bidirectional, Exec::Dynamic { ids, past, pos, .. }) => {
                        // Turned both ways where the model turns its rows:
                        // its window reaches half its width either side
                        // (Gemma's embedding model), full where it has none
                        // (nomic-bert), padding masked as keys either way,
                        // no cache. Learned positions keep the plain path,
                        // padding only.
                        let pad = pos.pad.as_ref().map(|p| p.mask.clone().to_device(nd));
                        match rope {
                            Some(r) => {
                                let (cos, sin, _) = pos.get(r, ids.len(), *past, device).clone();
                                let band = window.map(|w| crate::nn::both_ways_mask(ids.len(), w, nd));
                                let mask = match (band, pad) {
                                    (Some(b), Some(p)) => Some(b.add(p)),
                                    (band, pad) => band.or(pad),
                                };
                                let (cos, sin) = if nd == device { (cos, sin) } else { (cos.to_device(nd), sin.to_device(nd)) };
                                let lh = had.as_ref().map(|h| h.on(nd));
                                attn.forward_folded(arg(0), *shape, &PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: mask.as_ref(), causal_mask: false, window: None }, &mut None, lh.as_ref())
                            }
                            None => attn.forward_bidirectional(arg(0), *shape, pad.as_ref()),
                        }
                    }
                    (AttnKind::Bidirectional, _) => match rope {
                        Some(r) => {
                            let x = arg(0);
                            let (cos, sin) = r.tables(x.dims()[1], 0, nd);
                            let mask = window.map(|w| crate::nn::both_ways_mask(x.dims()[1], w, nd));
                            let lh = had.as_ref().map(|h| h.on(nd));
                            attn.forward_folded(x, *shape, &PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: mask.as_ref(), causal_mask: false, window: None }, &mut None, lh.as_ref())
                        }
                        None => attn.forward_bidirectional(arg(0), *shape, None),
                    },
                    (AttnKind::Turned { cos, sin }, Exec::Dynamic { side, .. }) => {
                        let table = |k: &usize| side.get(*k).unwrap_or_else(|| panic!("the graph reads input {k} beside the main one")).clone().to_device(nd).unsqueeze::<4>();
                        let (cos, sin) = (table(cos), table(sin));
                        attn.forward_folded(arg(0), *shape, &PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: None, causal_mask: false, window: None }, &mut None, None)
                    }
                    (AttnKind::Turned { .. }, Exec::Static { .. }) => unreachable!("static_form_ok refuses graphs of several inputs"),
                    (AttnKind::Cross { memory }, Exec::Dynamic { cache, .. }) => {
                        let NodeState::Memory(Some(m)) = &cache.states[*memory] else {
                            panic!("cross-attention before set_memory")
                        };
                        attn.forward_unrotated(arg(0), *shape, None, &mut None, Some(m))
                    }
                    (AttnKind::Cross { memory }, Exec::Static { st, .. }) => per_slot(arg(0), |s, xs| {
                        let NodeState::Memory(Some(m)) = st.slot_state(*memory, s) else { panic!("cross-attention before set_memory") };
                        let m = m.clone();
                        attn.forward_unrotated(xs, *shape, None, &mut None, Some(&m))
                    }),
                },
                Block::Delta { net, cfg, state, had } => match cx {
                    Exec::Dynamic { cache, .. } => {
                        let NodeState::Delta(d) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        let lh = had.as_ref().map(|h| h.on(nd));
                        net.forward(arg(0), cfg, d, lh.as_ref())
                    }
                    Exec::Static { st, .. } => {
                        let lh = had.as_ref().map(|h| h.on(nd));
                        match st.delta(*state) {
                            Ok(d) => net.forward_static(arg(0), cfg, d, lh.as_ref()),
                            Err(h) => net.forward_static_host(arg(0), cfg, h, lh.as_ref()),
                        }
                    }
                },
                Block::ShortConv { conv, kernel, state } => match cx {
                    Exec::Dynamic { cache, .. } => {
                        let NodeState::Conv(c) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                        conv.forward(arg(0), *kernel, c)
                    }
                    Exec::Static { st, .. } => conv.forward_static(arg(0), *kernel, st.conv(*state), around),
                },
                Block::Experts(p) if takes_all => {
                    let x = arg(0);
                    let d = x.dims()[2];
                    let route = (n.inputs.len() > 1).then(|| arg(1).flatten(0, 1));
                    framed_layer(p, x.reshape([1, d]), route.as_ref(), around).reshape([1, 1, d])
                }
                Block::Experts(p) => {
                    let x = arg(0);
                    let route = (n.inputs.len() > 1).then(|| arg(1));
                    routed(p, x, route, matches!(cx, Exec::Static { .. }))
                }
                Block::Route(r) => r.forward(arg(0)),
                Block::Mlp(m) => {
                    let x = arg(0);
                    crate::nn::linear(&m.down_proj, m.act.apply(crate::nn::linear(&m.gate_proj, x.clone())).mul(crate::nn::linear(&m.up_proj, x)))
                }
                Block::Features => match cx {
                    Exec::Dynamic { embeds, .. } => embeds.take().expect("a features graph runs on features"),
                    Exec::Static { .. } => unreachable!("static_form_ok refuses feature-fed graphs: no token step"),
                },
                Block::Side(k) => match cx {
                    Exec::Dynamic { side, .. } => side.get(*k).unwrap_or_else(|| panic!("the graph reads input {k} beside the main one")).clone(),
                    Exec::Static { .. } => unreachable!("static_form_ok refuses graphs of several inputs"),
                },
                Block::Conv { layer, .. } => layer.forward(arg(0)),
                Block::ConvT(l) => l.forward(arg(0)),
                Block::Lstm { layer, gates, .. } => {
                    if gates.iter().any(Option::is_some) {
                        super::voice::gated_lstm(layer.inner(), arg(0), gates)
                    } else {
                        layer.forward(arg(0))
                    }
                }
                Block::Gated { fc, gate, act } => {
                    let mask = gate.mask(&arg(2));
                    let style = arg(1);
                    let s = style.dims()[2];
                    gate.off(act.apply(super::voice::masked_adain(fc, arg(0), style.reshape([1, s]), &mask)), &mask)
                }
                Block::Masked { gate, time_major, zero } => {
                    let mask = gate.mask(&arg(1));
                    let off = |y: Tensor<3>| if *zero { y * mask.clone() } else { gate.off(y, &mask) };
                    if *time_major { off(arg(0).swap_dims(1, 2)).swap_dims(1, 2) } else { off(arg(0)) }
                }
                Block::AdaIn(fc) => super::styled::adain(fc, arg(0), arg(1)),
                Block::AdaNorm(fc) => super::styled::ada_layer_norm(fc, arg(0), arg(1)),
                Block::Stacks(s) => s.forward(arg(0), arg(1), arg(2)),
                Block::Cat { axis } => {
                    let first = arg(0);
                    let rows = first.dims()[1];
                    let more = (1..n.inputs.len()).map(|k| {
                        let x = arg(k);
                        let [b, t, d] = x.dims();
                        if *axis == 2 && t == 1 && rows != 1 { x.expand([b, rows, d]) } else { x }
                    });
                    let all: Vec<_> = more.collect();
                    Tensor::cat(std::iter::once(first).chain(all).collect(), *axis)
                }
                Block::Repeat(times) => {
                    let x = arg(0);
                    let [b, c, t] = x.dims();
                    x.unsqueeze_dim::<4>(3).expand([b, c, t, *times]).reshape([b, c, times * t])
                }
                Block::ReflectLeft(by) => {
                    let x = arg(0);
                    let mirrored = x.clone().narrow(2, 1, *by);
                    Tensor::cat(vec![if *by > 1 { mirrored.flip([2]) } else { mirrored }, x], 2)
                }
                Block::Sum => arg(0).sum_dim(2),
                Block::Div => arg(0).div(arg(1)),
                Block::Stft(s) => {
                    let x = arg(0);
                    let v: Vec<f32> = x.into_data().convert::<f32>().try_into_vec::<f32>().expect("samples read back");
                    let (mag, phase) = s.forward(&v, nd);
                    Tensor::cat(vec![mag, phase], 1)
                }
                Block::Istft(s) => {
                    let x = arg(0);
                    let bins = s.bins();
                    let y = s.inverse(x.clone().narrow(1, 0, bins).exp(), x.narrow(1, bins, bins).sin());
                    let l = y.dims()[0];
                    y.reshape([1, 1, l])
                }
                Block::Transpose => crate::nn::conv::time_major(arg(0)),
                Block::PosSlice(table) => {
                    let x = arg(0);
                    let t = x.dims()[1];
                    match cx {
                        Exec::Dynamic { past, .. } => x + table.weight.val().slice([*past..*past + t]).unsqueeze_dim::<3>(0),
                        // Each slot's own position: a gather of the table.
                        Exec::Static { positions, .. } => {
                            let w = table.weight.val();
                            let p = if positions.device() == w.device() { (*positions).clone() } else { (*positions).clone().to_device(&w.device()) };
                            let rows = w.select(0, p);
                            let [k, d] = rows.dims();
                            x.clone() + rows.reshape([k, 1, d]).to_device(&x.device())
                        }
                    }
                }
                Block::Scale(by) => arg(0).mul_scalar(*by),
                Block::HcExpand { streams } => {
                    let x = crate::nn::refarith::perturb_embedding(arg(0));
                    let [b, t, e] = x.dims();
                    x.reshape([b, t, 1, e]).repeat_dim(2, *streams).reshape([b, t, streams * e])
                }
                Block::HcMix(hc) => match hc.mix(arg(0)) {
                    (mixed, Some(inject)) => Tensor::cat(vec![mixed, inject], 2),
                    (mixed, None) => mixed,
                },
                Block::HcCombine { streams } => {
                    let (res, out, mix) = (arg(0), arg(1), arg(2));
                    let w = mix.dims()[2];
                    let inject = mix.narrow(2, w - streams, *streams);
                    crate::nn::hyper::hc_combine(res, out, inject, *streams)
                }
                Block::Counts { min } => {
                    let lengths = arg(0);
                    let dims = lengths.dims();
                    let values: Vec<f32> = lengths.clone().into_data().convert::<f32>().try_to_vec::<f32>().expect("counts lengths readback");
                    let counts: Vec<f32> = crate::nn::expand::counts_from(&values, *min).into_iter().map(|c| c as f32).collect();
                    Tensor::from_data(TensorData::new(counts, dims), (&lengths.device(), lengths.dtype()))
                }
                Block::Expand => {
                    let (x, counts) = (arg(0), arg(1));
                    assert_eq!(x.dims()[0], 1, "expand: batch 1");
                    let counts: Vec<f32> = counts.into_data().convert::<f32>().try_to_vec::<f32>().expect("expand counts readback");
                    x.clone().select(1, crate::nn::expand::index_tensor(&x, &crate::nn::expand::counts(&counts)))
                }
                Block::Narrow { start, len } => arg(0).narrow(2, *start, *len),
                Block::LogitSpan => {
                    let x = arg(0);
                    let (start, n) = crate::models::logit_span(x.dims()[1]);
                    x.narrow(1, start, n)
                }
                Block::Ple(p) => match cx {
                    Exec::Dynamic { ids, cache, past, .. } => {
                        let NodeState::Ple(st) = &mut cache.states[p.state] else { unreachable!("checked by finalize") };
                        // Positional state: a `past` it has not seen would
                        // hash the wrong n-grams.
                        assert_eq!(*past, st.seen, "PLE forward at {past} but the cache holds {} tokens", st.seen);
                        let emb = p
                            .input
                            .table
                            .embed_tensor(&p.input.hash, &st.history, ids, nd)
                            .unwrap_or_else(|err| panic!("PLE rows: {err}"));
                        let conv = st.conv.get_or_insert_with(|| p.block.new_state(1));
                        let y = p.block.forward(arg(0), emb, conv);
                        if p.advance {
                            p.input.hash.advance_history(&mut st.history, ids);
                            st.seen += ids.len();
                        }
                        y
                    }
                    Exec::Static { st, tokens, host, .. } => {
                        let ids = step_tokens(host, tokens);
                        per_slot(arg(0), |s, xs| {
                            let NodeState::Ple(ps) = st.slot_state(p.state, s) else { unreachable!("per-slot PLE") };
                            let id = [ids[s]];
                            let emb = p.input.table.embed_tensor(&p.input.hash, &ps.history, &id, nd).unwrap_or_else(|err| panic!("PLE rows: {err}"));
                            let conv = ps.conv.get_or_insert_with(|| p.block.new_state(1));
                            let y = p.block.forward(xs, emb, conv);
                            if p.advance {
                                p.input.hash.advance_history(&mut ps.history, &id);
                                ps.seen += 1;
                            }
                            y
                        })
                    }
                },
                Block::Indexer { indexer, state } => {
                    let x = arg(0);
                    match cx {
                        Exec::Dynamic { past, cache, pos, .. } => {
                            let NodeState::Index(st) = &mut cache.states[*state] else { unreachable!("checked by finalize") };
                            pos.sparse = indexer.select(&x, *past, st);
                        }
                        Exec::Static { keys: Some(keys), .. } => {
                            // A recorded piece in the dense range: the key
                            // write alone, left for the host to keep after
                            // the replay. Selection starts where the
                            // recordings are remade without this form.
                            keys.push((ni, crate::nn::linear(&indexer.k_proj, x.clone())));
                        }
                        Exec::Static { st, positions, steps, sparse, masks, host, .. } => {
                            let pos = step_positions(host, positions);
                            let len = steps.steps.first().map_or(0, |s| s.len);
                            let k = pos.len();
                            let mut rows = vec![crate::nn::qsa::DROPPED; k * len];
                            let mut any = false;
                            for (s, &p) in pos.iter().enumerate() {
                                let NodeState::Index(ix) = st.slot_state(*state, s) else { unreachable!("per-slot indexer") };
                                let row = &mut rows[s * len..(s + 1) * len];
                                match indexer.select(&x.clone().narrow(0, s, 1), p, ix) {
                                    None => row[..=p].fill(0.0),
                                    Some(m) => {
                                        any = true;
                                        let m: Vec<f32> = m.into_data().convert::<f32>().try_into_vec::<f32>().expect("mask reads back");
                                        row[..=p].copy_from_slice(&m);
                                    }
                                }
                            }
                            let dtype = crate::backend::float_dtype(nd);
                            let made = || Tensor::<1>::from_data(TensorData::new(rows, [k * len]), (nd, dtype)).reshape([k, 1, 1, len]);
                            *sparse = match masks.iter().find(|(node, _)| *node == ni) {
                                // The recorded attention behind this indexer
                                // reads this buffer: write the row where it
                                // stands, dense rows too, so a rewind below
                                // the dense limit still answers exactly.
                                Some((_, buf)) => {
                                    let mut buf = crate::capture::lock(buf);
                                    crate::nn::static_kv::overwrite(&mut buf, made());
                                    Some(buf.clone())
                                }
                                None => any.then(made),
                            };
                        }
                    }
                    x
                }
                Block::MtpInput(m) => {
                    let x = arg(0);
                    let [b, t, _] = x.dims();
                    let (e, s) = (m.hidden, m.streams);
                    let emb = m.enorm.forward(x.clone().narrow(2, 0, e));
                    let h = m.hnorm.forward(x.narrow(2, e, s * e)).reshape([b, t, s, e]);
                    let emb = emb.reshape([b, t, 1, e]).repeat_dim(2, s);
                    let cat = Tensor::cat(vec![emb, h], 3).reshape([b, t * s, 2 * e]);
                    crate::nn::linear(&m.eh_proj, cat).reshape([b, t, s * e])
                }
                Block::Tap => {
                    let x = arg(0);
                    if let Exec::Dynamic { cache, .. } = cx {
                        cache.tap = Some(x.clone());
                    }
                    x
                }
                // The node before added the other input to its output.
                Block::Add if summed.take_if(|at| *at == ni).is_some() => {
                    let of = self.nodes[ni - 1].output;
                    let (a, b) = (arg(0), arg(1));
                    if n.inputs[0] == of { a } else { b }
                }
                Block::Add => {
                    let (a, b) = (arg(0), arg(1));
                    let norm = self.nodes[..end].get(ni + 1).filter(|m| {
                        !super::teacher::active()
                            && m.inputs[..] == [n.output]
                            && m.device.as_ref().unwrap_or(device) == nd
                            && !(framed && one_row(&a) && self.norm_waits(ni + 1, end, device))
                    });
                    match norm.map(|m| &m.block) {
                        Some(Block::RmsNorm(m)) if let Some((sum, normed)) = crate::nn::step_gpu::add_norm(m, &a, &b) => {
                            ahead = Some((ni + 1, normed));
                            sum
                        }
                        _ => crate::flex::elementwise::add(a, b),
                    }
                }
                Block::Head(head) => {
                    let x = arg(0);
                    if !matches!(until, Until::Logits) {
                        return Some(Err(x));
                    }
                    let rows = match cx {
                        Exec::Dynamic { .. } => crate::models::logit_rows(x, self.hidden),
                        Exec::Static { .. } => {
                            let k = x.dims()[0];
                            x.reshape([k, self.hidden])
                        }
                    };
                    let logits = self.apply_head(head, rows, around.norm);
                    // Teacher compare of the logits (never replaced).
                    if super::teacher::active() && logits.dims()[0] == 1 {
                        let v = logits.dims()[1];
                        let _ = super::teacher::teach("result_output", 0, logits.clone().reshape([1, 1, v]));
                    }
                    return Some(Ok(logits));
                }
            };
            if let (Some(seen), Some(tag)) = (diag.seen, &n.tag) {
                seen(&tag.name, &y);
            }
            let y = match &n.tag {
                Some(tag) => tagged(tag, y),
                None => y,
            };
            if let Some(p) = diag.pools.as_mut() {
                p.sample(nd);
            }
            slots[n.output] = Some(y);
            diag.last = n.output;
        }
        None
    }

    /// Which work of its neighbours node `ni` can do on `device`: the norm
    /// before it, the residual sum behind it ([`crate::nn::framed_gpu`]).
    fn takes(&self, ni: usize, device: &Device) -> (bool, bool) {
        use crate::nn::framed_gpu::{all_fit, conv_fits_weight, fits};
        match &self.nodes[ni].block {
            Block::Attn { attn, kind: AttnKind::Causal, rope: Some(_), had: None, .. } => {
                let qkv = attn.k_proj.as_ref().zip(attn.v_proj.as_ref()).is_some_and(|(k, v)| all_fit(&[&attn.q_proj.weight, &k.weight, &v.weight], device));
                (qkv, fits(&attn.o_proj.weight, device))
            }
            Block::ShortConv { conv, .. } => (conv_fits_weight(&conv.in_proj, device), fits(&conv.out_proj.weight, device)),
            Block::Experts(p) => {
                // All of its launches or none: one description, one form.
                let routed = p.routed.router().is_none_or(|r| r.gate.on_card() && r.gate.bias.as_ref().is_none_or(|b| b.val().device() == *device)) && p.pool.routes_on_device(p.layer, device) && !WITHOUT_EXPERTS.get();
                let here = routed && p.pool.frames(p.layer) && framed_here(p, device);
                (here, here)
            }
            Block::Head(h) => (!self.host.two_pass_head() && self.head_param(h).is_some_and(|p| fits(&p, device)), false),
            _ => (false, false),
        }
    }

    /// Whether the norm `ni` is left to the node behind it: that alone reads
    /// it, on the same device, before `end`, and [`Self::takes`] it.
    fn norm_waits(&self, ni: usize, end: usize, device: &Device) -> bool {
        let n = &self.nodes[ni];
        let nd = n.device.as_ref().unwrap_or(device);
        ni + 1 < end
            && matches!(&n.block, Block::RmsNorm(m) if m.gamma.val().dtype() == burn::tensor::DType::F32)
            && self.nodes.get(ni + 1).is_some_and(|m| m.inputs[0] == n.output && m.take[0] && !m.inputs[1..].contains(&n.output) && m.device.as_ref().unwrap_or(device) == nd)
            && self.takes(ni + 1, nd).0
    }

    /// The other input of the residual sum behind node `ni`, when that sum is
    /// the only reader of the node's output, on the same device, before
    /// `end`.
    fn sum_behind(&self, ni: usize, end: usize, device: &Device) -> Option<usize> {
        let n = &self.nodes[ni];
        let add = self.nodes[..end].get(ni + 1)?;
        if !matches!(add.block, Block::Add) || add.device.as_ref().unwrap_or(device) != n.device.as_ref().unwrap_or(device) {
            return None;
        }
        let at = add.inputs.iter().position(|&s| s == n.output)?;
        let other = add.inputs[1 - at];
        (add.take[at] && other != n.output).then_some(other)
    }

    /// The final hidden state of every new position, `[1, t, hidden]` (what
    /// the head reads; what an embedder pools).
    ///
    /// # Panics
    /// Empty `ids`, or a cache from another graph.
    /// The forward over rows already in hidden space (`x`: `[1, t, hidden]`)
    /// instead of token ids — how image patches enter a prompt. Logits for
    /// the last row when `need_logits`; otherwise only the caches advance.
    pub fn forward_embeds(&self, x: Tensor<3>, past: usize, cache: &mut GraphCache, device: &Device, need_logits: bool) -> Option<Tensor<2>> {
        let ids = vec![0u32; x.dims()[1]];
        let until = if need_logits { Until::Logits } else { Until::State };
        self.run_from(&ids, Some(x), past, cache, device, &until).ok()
    }

    /// A [`Modality::FeatureEncoder`] graph over `features`: its output.
    pub fn encode(&self, features: Tensor<3>, device: &Device) -> Tensor<3> {
        let ids = vec![0u32; features.dims()[1]];
        let mut cache = self.fresh_cache();
        match self.run_from(&ids, Some(features), 0, &mut cache, device, &Until::Hidden) {
            Err(h) => h,
            Ok(_) => unreachable!("an encoder has no head"),
        }
    }

    /// One run of a graph without decode state over token `ids` (none: empty)
    /// and `side` inputs ([`Block::Side`]): the values of
    /// [`Graph::outputs`], in that order.
    pub fn run_all(&self, ids: &[u32], side: &[Tensor<3>], device: &Device) -> Vec<Tensor<3>> {
        self.run_with(ids, None, side, device, None)
    }

    /// [`Self::encode`] with `side` inputs; `seen` is given every named
    /// node's output ([`super::ir::Tag`]).
    pub fn encode_with(&self, features: Tensor<3>, side: &[Tensor<3>], device: &Device, seen: Option<Seen<'_>>) -> Tensor<3> {
        self.run_with(&[], Some(features), side, device, seen).remove(0)
    }

    fn run_with(&self, ids: &[u32], features: Option<Tensor<3>>, side: &[Tensor<3>], device: &Device, seen: Option<Seen<'_>>) -> Vec<Tensor<3>> {
        debug_assert!(self.state.is_empty());
        self.on_pool(usize::MAX, device, || {
            crate::flex::switches::scoped(Some(Arc::clone(&self.host)), || {
                let mut cache = self.fresh_cache();
                let mut slots: Slots = vec![None; self.num_slots];
                let mut cx = Exec::Dynamic { ids, past: 0, cache: &mut cache, pos: Positions::none(), embeds: features, side };
                let mut diag = Diag { seen, ..Diag::default() };
                let end = self.walk_span(&mut cx, device, &Until::Hidden, &mut slots, 0..self.nodes.len(), &mut diag);
                debug_assert!(end.is_none(), "a head ends a language model");
                let last = [diag.last];
                let outputs = if self.outputs.is_empty() { &last[..] } else { &self.outputs };
                outputs.iter().map(|&s| slots[s].clone().expect("finalize checked it")).collect()
            })
        })
    }

    /// Project `memory` (`[b, s, hidden]`, an encoder's output) into every
    /// cross-attention node's state in `cache`.
    pub fn set_memory(&self, cache: &mut GraphCache, memory: &Tensor<3>) {
        for n in &self.nodes {
            if let Block::Attn { attn, kind: AttnKind::Cross { memory: m }, shape, .. } = &n.block {
                cache.states[*m] = NodeState::Memory(Some(attn.project_kv(memory.clone(), shape.num_kv_heads, shape.head_dim)));
            }
        }
    }

    /// [`Self::forward_embeds`] up to the head: the head's input rows
    /// `[t, hidden]` (after any norm or mix that feeds it).
    ///
    /// # Panics
    /// The graph has no head.
    pub fn head_input(&self, x: Tensor<3>, past: usize, cache: &mut GraphCache, device: &Device) -> Tensor<2> {
        let ids = vec![0u32; x.dims()[1]];
        match self.run_from(&ids, Some(x), past, cache, device, &Until::Hidden) {
            Err(h) => {
                let [b, t, d] = h.dims();
                h.reshape([b * t, d])
            }
            Ok(_) => unreachable!("Until::Hidden never returns logits"),
        }
    }

    /// The head's weight `[hidden, vocab]` quantized to Q4 (packed, VNNI GEMV) for drafting:
    /// an eighth of the f32 bytes per drafted token, for a proposal the
    /// trunk verifies exactly anyway. Made once per graph, on the host
    /// only (`None` elsewhere, or for a tied or already-quantized head).
    pub fn draft_head(&self) -> Option<Tensor<2>> {
        crate::init::once(&self.draft_head, || {
            let w = self.nodes.iter().find_map(|n| match &n.block {
                // A native k-quant head is already the small form.
                Block::Head(Head::Linear(l)) if crate::nn::kquant::site(&l.weight.id).is_none() => Some(l.weight.val()),
                _ => None,
            })?;
            (w.dtype() == burn::tensor::DType::F32 && crate::backend::is_flex(&w.device()))
                .then(|| crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, w))
        })
        .clone()
    }

    /// The whole of `head` as one weight.
    fn head_param(&self, head: &Head) -> Option<burn::module::Param<Tensor<2>>> {
        match head {
            Head::Linear(l) => l.bias.is_none().then(|| l.weight.clone()),
            Head::Tied => self.embed_param(),
        }
    }

    /// Can the output layer run in two passes ([`crate::nn::kquant::coarse`])?
    pub(crate) fn two_pass_head_fits(&self) -> bool {
        self.head().and_then(|h| self.head_param(h)).is_some_and(|p| crate::nn::kquant::coarse::fits(&p))
    }

    /// Can the output layer run the bounded top-k walk
    /// ([`crate::flex::head`])? A plain packed-Q4 linear head on flex;
    /// a tied head's table is not that weight, and a biased head's
    /// logits are not its rows' products alone.
    pub(crate) fn bounded_head_fits(&self) -> bool {
        matches!(self.head(), Some(Head::Linear(l)) if l.bias.is_none() && crate::nn::bounded_head_fits(&l.weight.val()))
    }

    /// Free the output layer's 3-bit copy unless auto kept the two passes
    /// that read it ([`crate::nn::kquant::coarse::release`]).
    pub(crate) fn settle_head(&self) {
        if !self.host.two_pass_head()
            && let Some(p) = self.head().and_then(|h| self.head_param(h))
        {
            crate::nn::kquant::coarse::release(&p);
        }
    }

    /// The output layer over head-input `rows` `[n, hidden]` → `[n, vocab]`.
    /// `norm`: still to be done to the rows.
    fn apply_head(&self, head: &Head, rows: Tensor<2>, norm: Option<&RmsNorm>) -> Tensor<2> {
        crate::nn::soft_cap(self.uncapped(head, rows, norm), self.logit_cap)
    }

    fn uncapped(&self, head: &Head, rows: Tensor<2>, norm: Option<&RmsNorm>) -> Tensor<2> {
        let _s = crate::prof::scope("lm_head");
        if let Some(n) = norm {
            let p = self.head_param(head).expect("takes: a head of one weight");
            return crate::nn::framed_gpu::param(&p, rows, Some(n), None);
        }
        if self.host.two_pass_head()
            && crate::models::BestOnly::active()
            && let Some(y) = self.head_param(head).and_then(|p| crate::nn::kquant::coarse::head(&p, &rows))
        {
            return y;
        }
        match head {
            // The bounded-exact host head (SPEC P4.3/P4.4) when this
            // model's race picked it and the weight is packed on flex.
            Head::Linear(l) => crate::nn::try_q4s_head(&rows, &l.weight.val()).unwrap_or_else(|| crate::nn::linear2(l, rows)),
            // Run where the table lives; move only the logits.
            Head::Tied => {
                if let Some(y) = self.embed_param().and_then(|p| crate::nn::kquant::tied_head(&p, &rows)) {
                    return y;
                }
                let table = self.embed_weight();
                let out = rows.device();
                let td = table.device();
                crate::nn::product(rows.to_device(&td), table.swap_dims(0, 1)).to_device(&out)
            }
        }
    }

    fn head(&self) -> Option<&Head> {
        self.nodes.iter().find_map(|n| match &n.block {
            Block::Head(h) => Some(h),
            _ => None,
        })
    }

    /// A drafting head over only the `n` most frequent tokens
    /// ([`crate::spec::vocab_rank`] under `tag`): the covered ids and the
    /// weight `[hidden, n]` (Q4 on the host, like [`Self::draft_head`]).
    /// Never blocks: the first call starts every size of
    /// [`crate::spec::TRIM_SIZES`] building on a background thread (the
    /// head is read once per size) and returns `None` until
    /// that size is ready. `None` for a tied head.
    pub fn trim_head(&self, n: usize, tag: &str) -> Option<(Arc<Vec<u32>>, Tensor<2>)> {
        let mut map = self.trim_heads.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(e) = map.get(&n) {
            return e.clone();
        }
        let sizes: Vec<usize> = crate::spec::TRIM_SIZES.iter().copied().filter(|&s| s * 2 <= self.vocab).collect();
        if !sizes.contains(&n) {
            return None;
        }
        // The chosen columns of the head as `[hidden, n]` floats, read on the
        // builder thread. A native head's come row by row from its blocks:
        // no f32 copy of the vocabulary, on the host or the accelerator.
        type Pick = Box<dyn Fn(&[u32]) -> Tensor<2> + Send>;
        let pick: Pick = match self.head()? {
            Head::Linear(l) => {
                let device = l.weight.val().device();
                match crate::nn::kquant::site(&l.weight.id) {
                    Some(site) => Box::new(move |ids| {
                        let v = site.rows(ids);
                        let hidden = v.len() / ids.len().max(1);
                        Tensor::<2>::from_data(TensorData::new(v, [ids.len(), hidden]), (&device, crate::backend::float_dtype(&device))).swap_dims(0, 1)
                    }),
                    None => {
                        let w = l.weight.val();
                        Box::new(move |ids| {
                            let idx: Vec<i32> = ids.iter().map(|&t| i32::try_from(t).expect("token id fits i32")).collect();
                            let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [ids.len()]), (&device, crate::backend::int_dtype(&device)));
                            let w = w.clone();
                            if matches!(w.dtype(), burn::tensor::DType::QFloat(_)) { w.dequantize() } else { w }.select(1, idx)
                        })
                    }
                }
            }
            Head::Tied => return None,
        };
        for &s in &sizes {
            map.insert(s, None);
        }
        drop(map);
        let (vocab, tag, slots) = (self.vocab, tag.to_string(), Arc::clone(&self.trim_heads));
        let spawned = std::thread::Builder::new().name("mummu-trim-head".into()).spawn(move || {
            for s in sizes {
                let ids = crate::spec::vocab_rank(&tag, vocab, s);
                let w = pick(&ids);
                let w = if w.dtype() == burn::tensor::DType::F32 && crate::backend::is_flex(&w.device()) {
                    crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, w)
                } else {
                    w
                };
                if let Ok(mut m) = slots.lock() {
                    m.insert(s, Some((Arc::new(ids), w)));
                }
            }
        });
        if spawned.is_err()
            && let Ok(mut m) = self.trim_heads.lock()
        {
            m.clear();
        }
        None
    }

    pub fn hidden(&self, ids: &[u32], past: usize, cache: &mut GraphCache, device: &Device) -> Tensor<3> {
        match self.run(ids, past, cache, device, &Until::Hidden) {
            Err(h) => h,
            Ok(_) => unreachable!("Until::Hidden never returns logits"),
        }
    }

    /// Can several sequences go through together, right-padded, in one
    /// forward ([`Self::hidden_batch`])? Only a graph whose every node is
    /// per-row or attention over masked keys: an embedder's or reranker's
    /// trunk. A recurrence (delta, short conv, PLE), a borrowed or cross
    /// attention, a sparse indexer, a voice block — anything whose rows
    /// are not independent — refuses, and its caller runs batch-1.
    #[must_use]
    pub fn batches(&self) -> bool {
        self.modality != Modality::FeatureEncoder
            && self.state.iter().all(|k| *k == StateKind::Kv)
            && self.nodes.iter().all(|n| match &n.block {
                Block::Embed(_)
                | Block::PosEmbed { .. }
                | Block::RmsNorm(_)
                | Block::LayerNorm(_)
                | Block::Linear(_)
                | Block::Rotate { .. }
                | Block::Experts(_)
                | Block::Route(_)
                | Block::Add
                | Block::Div
                | Block::Act(_)
                | Block::Scale(_)
                | Block::Narrow { .. }
                | Block::Head(_) => true,
                Block::Attn { kind, .. } => matches!(kind, AttnKind::Causal | AttnKind::Bidirectional),
                _ => false,
            })
    }

    /// The final hidden states of `rows` in one padded forward:
    /// `[rows.len(), t, hidden]`, `t` the longest row, shorter rows
    /// right-padded (masked as keys; their pad positions' states are
    /// nobody's). A real token sits at the position it would sit at
    /// alone, so a row's real states are its batch-1 states. `None`
    /// when [`Self::batches`] refuses — the caller runs each row alone.
    ///
    /// One shot, no chunking: the caller bounds `rows.len() * t`.
    ///
    /// # Panics
    /// An empty row.
    #[must_use]
    pub fn hidden_batch(&self, rows: &[&[u32]], device: &Device) -> Option<Tensor<3>> {
        if rows.len() < 2 || !self.batches() {
            return None;
        }
        assert!(rows.iter().all(|r| !r.is_empty()), "hidden_batch: empty row");
        let (b, t) = (rows.len(), rows.iter().map(|r| r.len()).max().expect("rows"));
        let lens: Vec<usize> = rows.iter().map(|r| r.len()).collect();
        let mut ids = Vec::with_capacity(b * t);
        for r in rows {
            ids.extend(r.iter().map(|&i| i32::try_from(i).expect("token id fits i32")));
            ids.resize(ids.len() + (t - r.len()), *ids.last().expect("row"));
        }
        // The walk reads `ids.len()` as the width: the first row, padded.
        let first: Vec<u32> = ids[..t].iter().map(|&i| u32::try_from(i).expect("token id")).collect();
        let mut cache = self.fresh_cache();
        let pad = Pad { ids, b, t, mask: crate::nn::key_padding_mask(&lens, t, device) };
        let out = self.on_pool(b * t, device, || {
            crate::flex::switches::scoped(Some(Arc::clone(&self.host)), || {
                let mut cx = Exec::Dynamic { ids: &first, past: 0, cache: &mut cache, pos: Positions { pad: Some(pad), ..Positions::none() }, embeds: None, side: &[] };
                self.walk(&mut cx, device, &Until::Hidden)
            })
        });
        match out {
            Err(h) => Some(h),
            Ok(_) => unreachable!("Until::Hidden never returns logits"),
        }
    }
}

impl Graph {
    /// Logits of the head restricted to vocabulary `rows`: `hidden`
    /// `[n, hidden]` → `[n, rows.len()]` (a reranker reads two tokens, not
    /// the vocabulary).
    ///
    /// # Panics
    /// No head, empty `rows`, or a row outside the vocabulary.
    #[must_use]
    pub fn head_rows(&self, hidden: Tensor<2>, rows: &[u32], device: &Device) -> Tensor<2> {
        assert!(!rows.is_empty(), "head_rows: no rows");
        assert!(
            rows.iter().all(|&r| usize::try_from(r).is_ok_and(|r| r < self.vocab)),
            "head_rows: a row is outside the vocabulary ({})",
            self.vocab
        );
        let idx: Vec<i32> = rows.iter().map(|&r| i32::try_from(r).expect("row fits i32")).collect();
        let idx = Tensor::<1, Int>::from_data(
            TensorData::new(idx, [rows.len()]),
            (device, crate::backend::int_dtype(device)),
        );
        let head = self
            .nodes
            .iter()
            .find_map(|n| match &n.block {
                Block::Head(h) => Some(h),
                _ => None,
            })
            .expect("head_rows: the graph has no head");
        let logits = match head {
            // burn's Linear stores [d_in, d_out] = [hidden, vocab].
            Head::Linear(l) => crate::nn::product(hidden, l.weight.val().select(1, idx)),
            Head::Tied => {
                let table = self.embed_weight();
                let (out, td) = (hidden.device(), table.device());
                let idx = idx.to_device(&td);
                crate::nn::product(hidden.to_device(&td), table.select(0, idx).swap_dims(0, 1)).to_device(&out)
            }
        };
        crate::nn::soft_cap(logits, self.logit_cap)
    }
}

/// [`Graph::trim_heads`]: per vocabulary size, the covered ids and the
/// trimmed weight (`None` while it builds).
pub type TrimHeads = Arc<std::sync::Mutex<std::collections::HashMap<usize, Option<(Arc<Vec<u32>>, Tensor<2>)>>>>;

/// What is shown the named outputs of a run ([`Graph::encode_with`]).
pub type Seen<'a> = &'a (dyn Fn(&str, &Tensor<3>) + Sync);

/// Per-walk diagnostic state.
#[derive(Default)]
struct Diag<'a> {
    last: usize,
    /// Every row goes all the way: the caller counts on them between spans.
    whole: bool,
    /// Given every named node's output.
    seen: Option<Seen<'a>>,
    pools: Option<super::diag::PoolTrace>,
}

/// A tagged node's output through the diagnostics (teacher forcing, graph
/// trace, layer trace); unchanged unless one is on.
fn tagged(tag: &super::ir::Tag, y: Tensor<3>) -> Tensor<3> {
    let y = match tag.ple_out {
        Some(layer) => super::teacher::teach_ple_out(layer, y),
        None => super::teacher::teach(&tag.name, tag.occ, y),
    };
    if super::diag::trace_enabled() {
        super::diag::trace3(&tag.name, &y, tag.groups);
    }
    crate::nn::trace_tensor(&tag.name, &y);
    y
}

/// One sequence's one token, in f32.
fn one_row(x: &Tensor<3>) -> bool {
    x.dims()[..2] == [1, 1] && x.dtype() == burn::tensor::DType::F32
}

impl CausalLm for Graph {
    type Cache = GraphCache;

    fn new_cache(&self) -> Self::Cache {
        self.fresh_cache()
    }

    fn forward(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device) -> Tensor<2> {
        debug_assert_eq!(self.modality, Modality::CausalLm);
        self.run_micro(new_ids, past, cache, device, &Until::Logits)
            .expect("a causal-LM graph ends in a Head")
    }

    /// The caches advance; the head (and nothing after the last block's
    /// output) is skipped.
    fn forward_advance(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device) {
        let _ = self.run_micro(new_ids, past, cache, device, &Until::State);
    }

    fn forward_placed(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device, placed: &[crate::vision::Placed], need_logits: bool) -> Option<Tensor<2>> {
        // An image has no token to look its rows for every layer up by.
        if self.nodes.iter().any(|n| matches!(n.block, Block::LayerRows(_))) {
            return None;
        }
        let x = crate::vision::splice(crate::disk::token_rows(self, new_ids, device), past, placed);
        self.forward_embeds(x, past, cache, device, need_logits)
    }

    fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }

    fn make_room_after_failure(&self) -> bool {
        super::place::make_room_after_failure(self)
    }

    /// Wider than the default where auto picked that and the card has the room.
    fn prompt_piece(&self) -> usize {
        let usual = crate::decode::prefill_chunk_len();
        super::place::piece(self).map_or(usual, |p| p.max(usual))
    }

    /// A split graph walks a span a layer at a time ([`Graph::run_layers`]),
    /// in pieces of the placement's own size: the piece keeps its meaning
    /// and the reserve its size, and experts lent to the card go up once a
    /// layer for the span instead of once a piece. What bounds the span is
    /// the lanes' rows waiting between layers, priced at eight f32 rows a
    /// token against half the card's free memory — the same half
    /// [`Graph::prefill_chunk`] sizes pieces by. A graph whole on the card
    /// keeps its raced piece: nothing is lent, so nothing is saved.
    fn lone_prompt_span(&self, device: &Device) -> Option<usize> {
        if !super::place::split(self) {
            return None;
        }
        let free = crate::vram::available_on(device)? / 2;
        let span = usize::try_from(free / (32 * self.hidden.max(1)) as u64).unwrap_or(usize::MAX);
        Some(span.max(self.prompt_piece()))
    }

    /// The trunk rows the [`Block::Tap`] recorded, when this graph drafts
    /// through an MTP graph.
    fn last_hidden(&self, cache: &GraphCache) -> Option<Tensor<2>> {
        self.mtp.as_ref()?;
        let t = cache.tap.clone()?;
        let [_, n, d] = t.dims();
        Some(t.reshape([n, d]))
    }

    fn forward_rows_hidden(&self, new_ids: &[u32], past: usize, cache: &mut GraphCache, device: &Device) -> Option<Tensor<2>> {
        if self.modality != Modality::CausalLm {
            return None;
        }
        // Every row (a forward may otherwise keep only the last one).
        let _rows = crate::models::AllRows::enter();
        let h = self.hidden(new_ids, past, cache, device);
        let [b, t, d] = h.dims();
        if b * t != new_ids.len() {
            return None;
        }
        Some(h.reshape([b * t, d]))
    }

    fn head_logits(&self, hidden: Tensor<2>) -> Option<Tensor<2>> {
        Some(self.apply_head(self.head()?, hidden, None))
    }

    fn spec_tag(&self) -> String {
        format!("{}x{}x{}", self.hidden, self.nodes.len(), self.vocab)
    }

    fn mtp_drafter(&self) -> Option<Box<dyn crate::spec::Drafter + Send + '_>> {
        let tag = self.spec_tag();
        let mtp = self.mtp.as_deref()?;
        let embed = self.nodes.iter().find_map(|n| match &n.block {
            Block::Embed(e) => Some(e.clone()),
            _ => None,
        })?;
        Some(Box::new(super::mtp::MtpDrafter::new(mtp, embed, tag)))
    }
}

thread_local! {
    static WITHOUT_EXPERTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXPERTS_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While this lives, this thread's routed nodes run their experts alone:
/// no router (the choice is given, as a following layer's is) and no
/// always-on expert. The planner prices a pool row so, for the router and
/// the shared expert are priced with the trunk part they move with
/// ([`WithoutExperts`]); timing them in both charged them twice in the
/// plan's predicted token time.
pub(super) struct ExpertsOnly;

impl ExpertsOnly {
    pub(super) fn here() -> Self {
        EXPERTS_ONLY.set(true);
        Self
    }
}

impl Drop for ExpertsOnly {
    fn drop(&mut self) {
        EXPERTS_ONLY.set(false);
    }
}

/// Is this thread pricing experts alone ([`ExpertsOnly`])?
pub(super) fn experts_only() -> bool {
    EXPERTS_ONLY.get()
}

/// While this lives, this thread's routed nodes do all but their experts:
/// router and shared expert run, the experts' sum is the input. The planner
/// prices a trunk part so, for the experts are priced on their own. Timing
/// both together and taking the experts off again left the noise of two
/// milliseconds where the part itself takes a twentieth of one, and 24 parts
/// of Qwen3.6-35B stayed at home over it (28 to 20 tok/s, 2026-12-24).
struct WithoutExperts;

impl WithoutExperts {
    fn here() -> Self {
        WITHOUT_EXPERTS.set(true);
        Self
    }
}

impl Drop for WithoutExperts {
    fn drop(&mut self) {
        WITHOUT_EXPERTS.set(false);
    }
}

/// The run's token ids `[b, t]` on `device`.
fn token_ids(cx: &Exec<'_>, device: &Device) -> Tensor<2, Int> {
    match cx {
        Exec::Dynamic { pos, .. } if pos.pad.is_some() => {
            let p = pos.pad.as_ref().expect("matched Some");
            Tensor::<2, Int>::from_data(TensorData::new(p.ids.clone(), [p.b, p.t]), (device, crate::backend::int_dtype(device)))
        }
        Exec::Dynamic { ids, .. } => {
            let t = ids.len();
            let ids: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).expect("token id fits i32")).collect();
            Tensor::<1, Int>::from_data(TensorData::new(ids, [t]), (device, crate::backend::int_dtype(device))).reshape([1, t])
        }
        Exec::Static { tokens, .. } if tokens.device() == *device => (*tokens).clone(),
        Exec::Static { tokens, .. } => (*tokens).clone().to_device(device),
    }
}

/// Do the always-on experts of `p` run in framed launches on `device`?
pub(super) fn framed_here(p: &super::ir::ExpertLayer, device: &Device) -> bool {
    crate::nn::framed_gpu::on() && p.pool.framed() && p.pool.always(p.layer).iter().all(|a| crate::nn::framed_gpu::always_fits(a, device))
}

/// One decode row `x [1, E]` through a layer that [`Graph::takes`] its
/// neighbours' work: every group of experts adds to what the one before it
/// left, the first to the residual.
fn framed_layer(p: &super::ir::ExpertLayer, x: Tensor<2>, route: Option<&Tensor<2>>, around: crate::nn::Around<'_>) -> Tensor<2> {
    let norm = around.norm;
    let choice = p.routed.choice(&p.pool, route).expect("checked by `takes`");
    let sum = p.pool.run_framed(p.layer, choice, p.routed.every(&p.pool), x.clone(), around);
    p.pool.always(p.layer).iter().fold(sum, |sum, a| crate::nn::framed_gpu::always(a, x.clone(), norm, Some(sum)))
}

/// A layer with a router over `x [b, t, E]`: its top-k experts plus the ones
/// every token runs ([`with_always`]). `route [b, t, 2k]`: the choice made
/// for these rows ([`Block::Route`]), for a layer that follows. `step`: `b` sequences' next tokens,
/// one each, not a prompt.
pub(super) fn routed(p: &super::ir::ExpertLayer, x: Tensor<3>, route: Option<Tensor<3>>, step: bool) -> Tensor<3> {
    let r = p.way();
    let [b, t, e] = x.dims();
    let xt = x.reshape([b * t, e]);
    // A tool studying the layer may do the whole FFN in the model's place
    // ([`super::watch::replacing`]); where it has no output, the model's runs.
    if let Some(y) = super::watch::instead(p.layer, &xt) {
        return y.reshape([b, t, e]);
    }
    if WITHOUT_EXPERTS.get() {
        if let Some(r) = r.router() {
            drop(crate::nn::linear2(&r.linear, xt.clone()));
        }
        return with_always(p, xt.clone(), xt, step).reshape([b, t, e]);
    }
    let route: Option<Tensor<2>> = route.map(|r| r.flatten(0, 1));
    // Priced alone, the choice is given even where the layer has a router
    // of its own: the router is the trunk part's to price.
    let choice = match (&route, experts_only()) {
        (Some(route), true) => Some(crate::nn::Choice::Made(route)),
        _ => r.choice(&p.pool, route.as_ref()),
    };
    let routing_of = |xt: &Tensor<2>| {
            let _s = crate::prof::scope("moe.route");
            match (&choice, r.router()) {
                (Some(c), _) => c.read(xt, r.n_experts),
                (None, Some(own)) => crate::nn::route_by(&own.gate, crate::nn::linear2(&own.linear, xt.clone()), r.n_experts, p.pool.top_k(r.top_k)),
                (None, None) => unreachable!("a layer that follows has a choice"),
            }
    };
    super::watch::see(p, &xt, || routing_of(&xt));
    match p.pool.run_step_whole(p.layer, &xt, &|| routing_of(&xt)) {
        Some((y, true)) => return p.pool.with_bias(p.layer, y).reshape([b, t, e]),
        Some((y, false)) => return with_always(p, xt, y, step).reshape([b, t, e]),
        None => {}
    }
    // Router on the run device through the shared linear path; the members
    // run in the pool row, each where placement put it. A row wholly on the
    // run device routes there too, when that measures faster.
    let per_expert = |xt: Tensor<2>| {
        if let Some(y) = choice.as_ref().and_then(|c| p.pool.run_routed_split(p.layer, c.clone(), &xt)) {
            return y;
        }
        let routing = routing_of(&xt);
        p.pool.run_layer(p.layer, xt, &routing)
    };
    let routed = match &choice {
        Some(c) => p.pool.run_routed_device(p.layer, c.clone(), xt.clone(), step, &per_expert),
        None => per_expert(xt.clone()),
    };
    with_always(p, xt, routed.reshape([b * t, e]), step).reshape([b, t, e])
}

/// `sum` plus the experts every row of `xt [rows, E]` runs, and the layer's
/// bias ([`crate::nn::ExpertPool::with_plain`]). `step`: as
/// [`routed`]'s; only such a row is worth framed launches.
pub(super) fn with_always(p: &super::ir::ExpertLayer, xt: Tensor<2>, sum: Tensor<2>, step: bool) -> Tensor<2> {
    if experts_only() {
        return sum;
    }
    // What the layer adds whichever experts ran: the down bias of a part
    // split without a gate, and its expert without a gate every row runs.
    let sum = p.pool.with_plain(p.layer, &xt, sum);
    if step && xt.dims()[0] == 1 && xt.dtype() == burn::tensor::DType::F32 && framed_here(p, &xt.device()) {
        return p.pool.always(p.layer).iter().fold(sum, |sum, a| crate::nn::framed_gpu::always(a, xt.clone(), None, Some(sum)));
    }
    match p.pool.run_always(p.layer, &xt) {
        Some(more) => sum.add(more),
        None => sum,
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::{Graph, Until};
    use burn::tensor::Tensor;

    fn host(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_to_vec::<f32>().expect("readback")
    }

    /// Prefill `ids` in one shot and in `chunk`-token pieces, then one decode
    /// step each: max |Δ| over the prefill's last logits and the step's.
    fn chunked_vs_one_shot(g: &Graph, ids: &[u32], chunk: usize, device: &burn::tensor::Device) -> (f32, bool) {
        let (mut a, mut b) = (g.fresh_cache(), g.fresh_cache());
        let one = g.run_pieces(ids, 0, &mut a, device, &Until::Logits, ids.len()).ok().expect("logits");
        let many = g.run_pieces(ids, 0, &mut b, device, &Until::Logits, chunk).ok().expect("logits");
        let next = [7u32];
        let one2 = g.run_pieces(&next, ids.len(), &mut a, device, &Until::Logits, 1).ok().expect("logits");
        let many2 = g.run_pieces(&next, ids.len(), &mut b, device, &Until::Logits, 1).ok().expect("logits");
        let (mut d, mut same) = (0f32, true);
        for (x, y) in [(one, many), (one2, many2)] {
            let (x, y) = (host(x), host(y));
            assert_eq!(x.len(), y.len(), "same logit rows");
            let am = |v: &[f32]| v.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).map(|(i, _)| i);
            same &= am(&x) == am(&y);
            d = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(d, f32::max);
        }
        (d, same)
    }

    fn ids(n: usize) -> Vec<u32> {
        (0..n).map(|i| u32::try_from((i * 7 + 3) % 30).unwrap()).collect()
    }

    /// Warm reopen is byte-identical: a cache persisted after prefill and
    /// restored into a fresh one decodes the next token to the same
    /// logits, bit for bit, on every toy graph. A state of another shape
    /// refuses the bytes.
    #[test]
    fn persisted_cache_resumes_byte_identical() {
        use crate::spec::SpecCache as _;
        let device = crate::backend::cpu_device();
        for t in crate::onboard::toys::Toy::all() {
            let g = t.graph(&device);
            let prompt = ids(23);
            let mut a = g.fresh_cache();
            g.run_pieces(&prompt, 0, &mut a, &device, &Until::Logits, prompt.len()).ok().expect("logits");
            let Some(bytes) = a.persist() else { continue };
            let mut b = g.fresh_cache();
            assert!(b.restore(&bytes, &device), "{}: restore", t.name);
            assert_eq!(b.persist().expect("persist again"), bytes, "{}: round trip", t.name);
            let next = [7u32];
            let la = host(g.run_pieces(&next, prompt.len(), &mut a, &device, &Until::Logits, 1).ok().expect("logits"));
            let lb = host(g.run_pieces(&next, prompt.len(), &mut b, &device, &Until::Logits, 1).ok().expect("logits"));
            assert_eq!(la, lb, "{}: resumed logits", t.name);
            let mut c = g.fresh_cache();
            c.states.pop();
            assert!(!c.restore(&bytes, &device), "{}: wrong shape refuses", t.name);
            assert!(!g.fresh_cache().restore(&bytes[..bytes.len() / 2], &device), "{}: truncated refuses", t.name);
        }
    }

    /// Chunked prefill is the one-shot math, on the host.
    #[test]
    fn chunked_prefill_matches_one_shot() {
        let device = crate::backend::cpu_device();
        for t in crate::onboard::toys::Toy::all() {
            let g = t.graph(&device);
            let (d, same) = chunked_vs_one_shot(&g, &ids(23), 4, &device);
            assert!(d < 1e-3 && same, "{}: max|Δ| {d}, argmax same {same}", t.name);
        }
    }

    /// A prompt a layer at a time, its experts over all pieces' rows together,
    /// is the prompt piece by piece: the same last logits, and state the next
    /// steps go on from alike, from an empty cache and from a filled one.
    #[test]
    fn a_layer_at_a_time_matches_piece_by_piece() {
        let device = crate::backend::cpu_device();
        let mut routed = 0;
        for t in crate::onboard::toys::Toy::all() {
            let g = t.graph(&device);
            let borrows = g.nodes.iter().any(|n| matches!(n.block, super::Block::Attn { kind: super::AttnKind::Borrowed, .. }));
            if borrows || !g.advances_in_pieces() {
                continue;
            }
            routed += usize::from(g.nodes.iter().any(|n| n.block.routed().is_some()));
            assert!(!g.layers_on.load(std::sync::atomic::Ordering::Relaxed), "only a measurement turns it on");
            let ids = ids(41);
            let (mut a, mut b) = (g.fresh_cache(), g.fresh_cache());
            for (from, to) in [(0, 23), (23, 40), (40, 41)] {
                let run = |c: &mut super::GraphCache, layers: bool| {
                    let ids = &ids[from..to];
                    let y = if layers && ids.len() > 1 { g.run_layers(ids, from, c, &device, &Until::Logits, 4) } else { g.run_pieces(ids, from, c, &device, &Until::Logits, 4) };
                    host(y.ok().expect("logits"))
                };
                let (x, y) = (run(&mut a, false), run(&mut b, true));
                let far = x.iter().zip(&y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                assert!(x.len() == y.len() && far < 1e-3, "{} {from}..{to}: max|Δ| {far}", t.name);
            }
        }
        assert!(routed > 1, "{routed} toys have routed experts");
    }

    /// What a prompt leaves on the card is its state, not the rows it was
    /// made from: a state that is a view of a piece's rows holds all of them
    /// for as long as it is kept.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_kept_state_holds_no_more_than_itself() {
        use crate::spec::SpecCache as _;
        let device = crate::backend::cuda_device();
        let used = || {
            device.sync().expect("the card answers");
            crate::backend::transient_in_use(&device).expect("the allocator says")
        };
        let ids = ids(400);
        let mut bad = Vec::new();
        for t in crate::onboard::toys::Toy::all() {
            let g = t.graph(&device);
            if !g.advances_in_pieces() {
                continue;
            }
            // In one piece, and with a second that goes on from the first.
            for piece in [400, 200] {
                let run = |c: &mut super::GraphCache| drop(host(g.run_pieces(&ids, 0, c, &device, &Until::Logits, piece).ok().expect("logits")));
                run(&mut g.fresh_cache());
                let before = used();
                let mut c = g.fresh_cache();
                run(&mut c);
                // As a chat is kept: a snapshot, the cache itself gone.
                c = c.snapshot();
                let (held, says) = (used() - before, c.bytes());
                eprintln!("{} in pieces of {piece}: {held} bytes held, the state is {says}", t.name);
                let mut last = used();
                for i in 0..c.states.len() {
                    let kind = g.state[i];
                    c.states[i] = super::NodeState::fresh(kind);
                    let now = used();
                    eprintln!("  state {i} {kind:?}: {} bytes", last.saturating_sub(now));
                    last = now;
                }
                if held >= says + says / 4 {
                    bad.push((t.name, piece, held, says));
                }
            }
        }
        assert!(bad.is_empty(), "held for a state of: {bad:?}");
    }

    /// The same on CUDA with a real GGUF (`MUMMU_OLMOE_GGUF`): a 600-token
    /// prefill in 128-token pieces vs one shot.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs CUDA and MUMMU_OLMOE_GGUF"]
    fn real_chunked_prefill_matches_one_shot_cuda() {
        let Some(path) = std::env::var_os("MUMMU_OLMOE_GGUF").map(std::path::PathBuf::from) else {
            eprintln!("skipped: set MUMMU_OLMOE_GGUF to a local OLMoE GGUF");
            return;
        };
        assert!(path.is_file(), "MUMMU_OLMOE_GGUF is not a file: {}", path.display());
        let device = crate::backend::cuda_device();
        let g = crate::onboard::onboard_gguf(&path, &device, crate::onboard::Options::default()).expect("onboard").graph;
        let ids: Vec<u32> = (0..600u32).map(|i| (i * 7919 + 11) % 20000 + 100).collect();
        let (d, same) = chunked_vs_one_shot(&g, &ids, 128, &device);
        eprintln!("{}: chunked vs one-shot max|Δ| {d:.3e}, argmax same {same}", path.display());
        assert!(same, "argmax differs (max|Δ| {d})");
        assert!(d < 5e-2, "max|Δ| {d}");
    }
}

/// One layer of every mix of experts against the same sums on the host.
#[cfg(all(test, feature = "cuda"))]
mod layer_tests {
    use super::{framed_here, framed_layer, routed};
    use crate::nn::kquant::{Kind, bank_params, param};
    use crate::nn::kquant_gpu::tests::random_weight;
    use crate::nn::{Activation, AlwaysOn, Around, DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};
    use crate::onboard::ir::{By, ExpertLayer, Routed, Router};
    use burn::module::Param;
    use burn::tensor::{DType, Tensor, TensorData};
    use std::sync::Arc;

    const E: usize = 512;
    const MID: usize = 256;

    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0).collect()
    }

    /// `w [out, in]` times `x`, in f64.
    fn times(w: &[f32], x: &[f64]) -> Vec<f64> {
        w.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum()).collect()
    }

    /// `[gate, up, down]` as the host has them.
    type Plain = [Vec<f32>; 3];

    fn swiglu(w: &Plain, x: &[f64]) -> Vec<f64> {
        let mid: Vec<f64> = times(&w[0], x).iter().zip(times(&w[1], x)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        times(&w[2], &mid)
    }

    fn softmax_top(logits: &[f64], k: usize, renorm: bool) -> Vec<(usize, f64)> {
        let top = logits.iter().copied().fold(f64::MIN, f64::max);
        let sum: f64 = logits.iter().map(|l| (l - top).exp()).sum();
        let mut p: Vec<(usize, f64)> = logits.iter().map(|l| (l - top).exp() / sum).enumerate().collect();
        p.sort_by(|a, b| b.1.total_cmp(&a.1));
        p.truncate(k);
        let kept: f64 = p.iter().map(|p| p.1).sum();
        if renorm { p.into_iter().map(|(e, w)| (e, w / kept)).collect() } else { p }
    }

    /// One and many routed experts (all on the card, some, none), 0, 1 and 2
    /// that every token runs, with and without a gate: framed launches, the
    /// separate ones, and the ordinary step all answer the host's sums, and
    /// the framed kernels ran where the layer says they do.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_every_mix_of_experts_answers_as_the_host() {
        let (gpu, host) = (crate::backend::cuda_device(), crate::backend::cpu_device());
        let kinds = [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80];
        let row = |v: &[f32]| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [1, v.len()]), (&gpu, DType::F32));
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().expect("reads back");
        let (x, plus, gamma) = (values(E, 1), values(E, 9), values(E, 5).iter().map(|v| v + 1.5).collect::<Vec<_>>());
        let mut norm = crate::nn::rms_norm(E, 1e-5, &gpu);
        norm.gamma = Param::from_tensor(Tensor::<1>::from_data(TensorData::new(gamma.clone(), [E]), &gpu));
        let rms = (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / E as f64 + 1e-5).sqrt();
        let normed: Vec<f64> = x.iter().zip(&gamma).map(|(x, g)| f64::from(*x) / rms * f64::from(*g)).collect();
        let normed32: Vec<f32> = normed.iter().map(|v| *v as f32).collect();
        // The launch shapes are raced, and compared, elsewhere.
        struct Pinned;
        impl Drop for Pinned {
            fn drop(&mut self) {
                crate::nn::framed_gpu::pin(None);
            }
        }
        let _pinned = Pinned;
        crate::nn::framed_gpu::pin(Some([4, 2, 1]));
        let mut seed = 0u64;
        for (n, k, renorm) in [(1usize, 1usize, false), (2, 1, true), (12, 4, false), (40, 8, true)] {
            for gates in [&[][..], &[false], &[true], &[true, false], &[true, true]] {
                seed += 1;
                let kind = |i: u64| kinds[((n as u64 + i) % 4) as usize];
                // The routed ones, home on the host.
                let mut plain: Vec<Plain> = vec![Default::default(); n];
                let mut stacks = Vec::new();
                for (part, (out, inp)) in [(MID, E), (MID, E), (E, MID)].into_iter().enumerate() {
                    // One layout for gate and up, as a file has them.
                    let w = random_weight(kind(u64::from(part == 2)), n * out, inp, seed * 100 + part as u64);
                    for (e, w) in w.dequantize_out_in().chunks_exact(out * inp).enumerate() {
                        plain[e][part] = w.to_vec();
                    }
                    stacks.push(bank_params(&w, n, "every-mix").into_iter().collect::<Vec<_>>());
                }
                let tier = crate::tier::Tier { device: 0, precision: crate::tier::Precision::Q4 };
                let units: Vec<Arc<dyn ExpertExec>> = (0..n)
                    .map(|e| {
                        let [gate, up, down] = [0, 1, 2].map(|i| stacks[i][e].clone());
                        Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down, act: Activation::Silu }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>
                    })
                    .collect();
                let pool = Arc::new(ExpertPool::new(vec![units]));
                // The host's own rounding is not what is compared; a copy on
                // the card runs as its home does when it is made.
                let homes = |mode: u8| (0..n).for_each(|e| pool.home(0, e).kquant_sites().expect("native").iter().for_each(|s| s.set_mode(mode)));
                // The ones every token runs, on the card.
                let mut always = Vec::new();
                let mut beside: Vec<(Plain, Option<Vec<f32>>)> = Vec::new();
                for (i, gated) in gates.iter().enumerate() {
                    let ws = [(MID, E), (MID, E), (E, MID)].map(|(out, inp)| random_weight(kind(2 + u64::from(inp == MID)), out, inp, seed * 1000 + (i * 3 + out + inp) as u64));
                    let gate = gated.then(|| values(E, 40 + i).iter().map(|v| v / 16.0).collect::<Vec<_>>());
                    beside.push((ws.each_ref().map(|w| w.dequantize_out_in()), gate.clone()));
                    let [g, u, d] = ws.map(|w| param(w, &gpu, "every-mix"));
                    always.push(AlwaysOn {
                        weights: ExpertWeights { gate: g, up: u, down: d, act: Activation::Silu },
                        gate: gate.map(|g| Param::from_tensor(Tensor::<1>::from_data(TensorData::new(g, [E]), &gpu))),
                    });
                }
                pool.set_always(0, always);
                let rw: Vec<f32> = values(E * n, 21).iter().map(|v| v / 16.0).collect();
                let layer = ExpertLayer {
                    pool: Arc::clone(&pool),
                    layer: 0,
                    routed: Routed {
                        n_experts: n,
                        top_k: k,
                        by: By::Router(Router {
                            linear: crate::nn::linear_from(Tensor::from_data(TensorData::new(rw.clone(), [E, n]), &gpu), None),
                            gate: crate::nn::Gate { score: crate::nn::Score::Softmax, renormalize: renorm, bias: None, weighted: true, off: Vec::new() }, scale: None, per_expert: None, eps: 0.0,
                        }),
                    },
                };
                // On the host, in f64.
                let mut want = vec![0f64; E];
                {
                    let logits: Vec<f64> = (0..n).map(|e| (0..E).map(|i| normed[i] * f64::from(rw[i * n + e])).sum()).collect();
                    for (e, w) in softmax_top(&logits, k, renorm) {
                        want.iter_mut().zip(swiglu(&plain[e], &normed)).for_each(|(s, y)| *s += w * y);
                    }
                }
                for (w, gate) in &beside {
                    let s = gate.as_ref().map_or(1.0, |g| 1.0 / (1.0 + (-g.iter().zip(&normed).map(|(g, x)| f64::from(*g) * x).sum::<f64>()).exp()));
                    want.iter_mut().zip(swiglu(w, &normed)).for_each(|(o, y)| *o += s * y);
                }
                let scale = want.iter().fold(1f64, |m, v| m.max(v.abs()));
                let what = format!("{n} routed (top {k}), {gates:?} always");
                // The ordinary product with a router may round to f16 on a
                // card, and a softmax makes that visible; the framed is exact.
                let loose = 2e-2;
                let near = |how: &str, got: &[f32], plus: Option<&[f32]>, by: f64| {
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        let w = w + plus.map_or(0.0, |p| f64::from(p[i]));
                        assert!((f64::from(*g) - w).abs() <= by * scale, "{what}, {how} [{i}]: {g} for {w}");
                    }
                };
                let count = crate::nn::framed_gpu::launched;
                // Every expert on the card, routed there.
                {
                    let all: Vec<u16> = (0..n as u16).collect();
                    pool.set_resident(0, &all, &gpu).expect("room for a toy");
                    pool.set_device_routed(true);
                    assert!(pool.routes_on_device(0, &gpu), "{what}: a native bank");
                }
                assert!(framed_here(&layer, &gpu), "{what}: has framed launches");
                // Route, gate and up, down; a gate, gate and up, down.
                let launches: u64 = 3 + gates.iter().map(|g| 2 + u64::from(*g)).sum::<u64>();
                let before = count();
                let got = read(framed_layer(&layer, row(&x), None, Around { norm: Some(&norm), plus: Some(row(&plus)) }));
                assert!(count() >= before + launches, "{what}: {} framed launches, {launches} expected", count() - before);
                near("framed", &got, Some(&plus), 3e-4);
                let got = read(framed_layer(&layer, row(&normed32), None, Around::default()));
                near("framed, alone", &got, None, 3e-4);
                // The same in separate launches, which is what auto may pick.
                pool.set_framed(false);
                assert!(!framed_here(&layer, &gpu));
                let step = |step: bool| {
                    let x = row(&normed32);
                    read(routed(&layer, x.reshape([1, 1, E]), None, step).reshape([1, E]))
                };
                let before = count();
                near("separate", &step(true), None, loose);
                assert_eq!(count(), before, "{what}: no framed launch");
                pool.set_framed(true);
                // Some of them at home, then all.
                {
                    for on in [(0..n as u16).step_by(2).collect::<Vec<_>>(), Vec::new()] {
                        homes(crate::nn::kquant::NATIVE);
                        pool.set_resident(0, &on, &gpu).expect("room for a toy");
                        homes(crate::nn::kquant::F32);
                        let before = count();
                        near(&format!("{} on the card", on.len()), &step(true), None, loose);
                        assert!(gates.is_empty() || count() > before, "{what}: the experts beside the split row are framed");
                        near(&format!("{} on the card, not a step", on.len()), &step(false), None, loose);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod step_input_tests {
    use super::{step_positions, step_tokens};
    use burn::tensor::{Int, Tensor, TensorData};

    /// A per-slot node reads the step's token and position from the host
    /// copy the caller gave, not back from the card: the tensors here hold
    /// other values on purpose, and the copy still wins. With no copy the
    /// tensors are read back, as before.
    #[test]
    fn a_step_reads_its_input_from_the_host_copy() {
        let device = crate::backend::cpu_device();
        let int = crate::backend::int_dtype(&device);
        let tokens = Tensor::<2, Int>::from_data(TensorData::new(vec![9i32, 8], [2, 1]), (&device, int));
        let positions = Tensor::<1, Int>::from_data(TensorData::new(vec![90i32, 80], [2]), (&device, int));
        let host = [(3u32, 30usize), (4, 40)];
        assert_eq!(step_tokens(&host, &tokens), [3, 4]);
        assert_eq!(step_positions(&host, &positions), [30, 40]);
        assert_eq!(step_tokens(&[], &tokens), [9, 8]);
        assert_eq!(step_positions(&[], &positions), [90, 80]);
    }
}
