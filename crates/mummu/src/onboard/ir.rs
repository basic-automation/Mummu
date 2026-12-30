//! The block IR: a [`Graph`] of [`Node`]s over the canonical shared blocks
//! in [`crate::nn`]. Every node owns the `nn` module it runs (the very
//! module its loader built, moved in — no second weight copy)
//! and records where it came from ([`Origin`]).
//!
//! Values flow through numbered [`Slot`]s (`[b, t, d]` tensors). A node
//! reads its input slots and writes one output slot; [`Graph::finalize`]
//! works out, per input, whether the read is the slot's last before it is
//! overwritten, so the runner MOVES the tensor instead of cloning it (a
//! uniquely held tensor lets the backend reuse its buffer — the same
//! ownership the hand-written forwards had).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use burn::nn::{Embedding, LayerNorm, Linear, RmsNorm};
use burn::tensor::Tensor;

use super::layers::MoeLayer;
use super::styled::Stacks;
use crate::nn::lstm::BiLstm;
use crate::nn::stft::Stft;
use crate::nn::{
    Activation, Choice, ConvT, ExpertPool, GatedDeltaNet, GatedDeltaNetConfig, GqaAttention, HeadShape, ShortConv, SwiGluMlp,
};

/// A value slot index.
pub type Slot = usize;

/// How a node's weights relate to the checkpoint's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Origin {
    /// The checkpoint's own op (or an algebraic identity of it).
    Exact,
}

pub use crate::nn::{Gate, Rope};

/// Which attention the node runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnKind {
    /// Causal self-attention with a KV cache (decoders).
    Causal,
    /// The same over the keys and values the attention that owns the state
    /// made of this call's rows: it has no projection for either.
    Borrowed,
    /// Bidirectional, no cache (encoders): turned by the node's `rope`
    /// where it has one, its `window` then reaching half its width either
    /// side (Gemma's embedding model) and full where it has none
    /// (nomic-bert); plain where positions were learned into the rows.
    Bidirectional,
    /// The same with every row's q and k rotated by the cosines and sines of
    /// two inputs beside the main one ([`Block::Side`]), `[1, t, head]`.
    Turned { cos: usize, sin: usize },
    /// Cross-attention over a memory (encoder output) projected once into
    /// state `memory` ([`Graph::set_memory`]); no `RoPE`, no mask.
    Cross { memory: usize },
}

/// A feed-forward layer of any model: a row of an [`ExpertPool`] (see
/// [`super::moe`]). What every token runs are the row's always-on experts
/// ([`ExpertPool::always`]): any number shared beside the routed ones, each with
/// or without a gate of its own.
#[derive(Clone)]
pub struct ExpertLayer {
    pub pool: Arc<ExpertPool>,
    /// This layer's row in `pool`.
    pub layer: usize,
    /// How its other experts are chosen per token.
    pub routed: Routed,
}

/// Where a layer's choice of experts comes from: every layer has one.
#[derive(Clone)]
pub enum By {
    /// A router of its own.
    Router(Router),
    /// The choice a [`Block::Route`] made for these rows in this run, its
    /// second input: that of row `leader`, the first layer of its block.
    /// `ones`: its router gives each expert it chose weight one.
    Block { leader: usize, ones: bool },
}

/// How a layer chooses its routed experts, the units of its pool row.
#[derive(Clone)]
pub struct Routed {
    pub n_experts: usize,
    /// The model's own top-k (the pool's knob may cap it).
    pub top_k: usize,
    pub by: By,
}

impl Routed {
    /// Its own router, unless it follows another layer.
    #[must_use]
    pub const fn router(&self) -> Option<&Router> {
        match &self.by {
            By::Router(r) => Some(r),
            By::Block { .. } => None,
        }
    }

    /// What the pool's kernels choose this layer's experts by: `route`, the
    /// choice made for the rows of the call, or its own router, whose score
    /// and bias they compute whatever they are. `None`: an expert is taken
    /// out of its choice, which only the host masks.
    ///
    /// # Panics
    /// It follows another layer and `route` is `None`.
    #[must_use]
    pub fn choice<'a>(&'a self, pool: &ExpertPool, route: Option<&'a Tensor<2>>) -> Option<Choice<'a>> {
        match &self.by {
            By::Router(r) => r.gate.on_card().then(|| Choice::Router {
                router: &r.linear,
                k: pool.top_k(self.top_k),
                shares: r.gate.shares(),
                score: r.gate.score,
                bias: r.gate.bias.as_ref().map(burn::module::Param::val),
            }),
            By::Block { .. } => Some(Choice::Made(route.expect("a layer that follows is given the choice of its rows"))),
        }
    }

    /// Is the choice the same whatever the token, every expert with weight
    /// one? Then nothing has to choose: the layer is one sum. It is asked at
    /// every step, for the pool's top-k is a knob.
    #[must_use]
    pub fn every(&self, pool: &ExpertPool) -> bool {
        let ones = match &self.by {
            By::Router(r) => !r.gate.weighted,
            By::Block { ones, .. } => *ones,
        };
        ones && pool.top_k(self.top_k) == self.n_experts
    }

    /// Can `device` run this layer without the host having to choose: the
    /// choice comes to it, or its router is there, its score and bias being
    /// ones the kernels compute.
    #[must_use]
    pub fn chosen_on(&self, device: &burn::tensor::Device) -> bool {
        self.router().is_none_or(|r| r.gate.on_card() && r.linear.weight.val().device() == *device && r.gate.bias.as_ref().is_none_or(|b| b.val().device() == *device))
    }
}

/// A router: a score an expert, and what becomes of the scores.
#[derive(Clone)]
pub struct Router {
    /// `hidden → n_experts`.
    pub linear: Linear,
    pub gate: Gate,
    /// Gemma 4's router: the residual is normed without a learned weight
    /// (epsilon `eps`), scaled by these per dimension and by
    /// `hidden^-0.5` before the projection, and a chosen expert's weight
    /// is scaled by its `per_expert` value. `None`: the projection reads
    /// its input as it is.
    pub scale: Option<Vec<f32>>,
    pub per_expert: Option<Vec<f32>>,
    pub eps: f64,
}

impl Router {
    /// The rows as this router reads them: itself when unscaled, else
    /// weightless-normed and scaled (Gemma 4's router).
    pub(crate) fn prepare(&self, x: Tensor<3>) -> Tensor<3> {
        match &self.scale {
            None => x,
            Some(scale) => {
                let [_, _, e] = x.dims();
                let device = x.device();
                #[allow(clippy::cast_precision_loss)]
                let by: Vec<f32> = scale.iter().map(|v| v / (e as f32).sqrt()).collect();
                let rms = x.clone().powf_scalar(2.0).mean_dim(2).add_scalar(self.eps as f32).sqrt();
                x.div(rms).mul(Tensor::<1>::from_floats(by.as_slice(), &device).reshape([1, 1, e]))
            }
        }
    }

    pub(super) fn map(&self, m: &mut impl burn::module::ModuleMapper) -> Self {
        use burn::module::Module as _;
        let bias = self.gate.bias.clone().map(|p| m.map_float(p));
        Self { linear: self.linear.clone().map(m), gate: Gate { bias, ..self.gate.clone() }, scale: self.scale.clone(), eps: self.eps, per_expert: self.per_expert.clone() }
    }
}

/// The choice a block of layers shares, made from what goes into the first of
/// them: `[b, t, 2k]`, a token's weights, then the experts' ids. It is a
/// value like any other of a run, so a layer that follows can only read the
/// one made for its own rows.
#[derive(Clone)]
pub struct RouteLayer {
    pub pool: Arc<ExpertPool>,
    /// The first layer's row in `pool`.
    pub layer: usize,
    pub router: Router,
    pub n_experts: usize,
    pub top_k: usize,
}

impl RouteLayer {
    /// The choice for `x [b, t, E]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let _s = crate::prof::scope("moe.route");
        let [b, t, e] = x.dims();
        let k = self.pool.top_k(self.top_k);
        let x = self.router.prepare(x);
        let route = crate::nn::route_rows(&self.router.linear, &self.router.gate, x.reshape([b * t, e]), self.n_experts, k).reshape([b, t, 2 * k]);
        match &self.router.per_expert {
            None => route,
            Some(per) => {
                let ids = route.clone().narrow(2, k, k).into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default();
                let device = route.device();
                let by: Vec<f32> = ids.iter().map(|i| per.get(*i as usize).copied().unwrap_or(1.0)).collect();
                let weights = route.clone().narrow(2, 0, k).mul(Tensor::<1>::from_floats(by.as_slice(), &device).reshape([b, t, k]));
                Tensor::cat(vec![weights, route.narrow(2, k, k)], 2)
            }
        }
    }
}

impl ExpertLayer {
    /// How it routes.
    #[must_use]
    pub const fn way(&self) -> &Routed {
        &self.routed
    }
}

/// A folded Hadamard basis's per-device constants (the source is the
/// model's runtime; each node resolves it on its own device).
#[derive(Clone)]
pub struct Rot(pub Arc<dyn Fn(&burn::tensor::Device) -> Arc<crate::nn::hadamard::DeviceConsts> + Send + Sync>);

impl Rot {
    /// The constants on `device`.
    #[must_use]
    pub fn on(&self, device: &burn::tensor::Device) -> Arc<crate::nn::hadamard::DeviceConsts> {
        (self.0)(device)
    }
}

/// A node's folded projections: which weights are stored in the rotated
/// basis, and the rotation.
#[derive(Clone)]
pub struct Folds {
    pub rot: Rot,
    pub folds: crate::nn::hadamard::LayerFolds,
}

impl Folds {
    /// The block-level fold argument on `device`.
    #[must_use]
    pub fn on(&self, device: &burn::tensor::Device) -> crate::nn::hadamard::LayerHadamard {
        crate::nn::hadamard::LayerHadamard { consts: self.rot.on(device), folds: self.folds }
    }
}

/// An n-gram per-layer embedding (PLE) block: hashed rows of an on-demand
/// table, mixed into the residual streams through a dilated causal conv.
pub struct PleNode {
    pub block: crate::nn::ple::PleBlock,
    pub input: Arc<crate::nn::ple::PleInput>,
    pub state: usize,
    /// The last PLE node of the graph: it advances the hash history.
    pub advance: bool,
}

/// See [`Block::MtpInput`].
pub struct MtpInput {
    /// `2E → E`.
    pub eh_proj: Linear,
    /// Over `E`.
    pub enorm: RmsNorm,
    /// Over the whole `S·E` row.
    pub hnorm: RmsNorm,
    pub streams: usize,
    pub hidden: usize,
}

/// One canonical block.
pub enum Block {
    /// Token ids → `[1, t, hidden]` (the graph's input).
    Embed(Embedding),
    /// Learned absolute positions (where the model has them) and
    /// token-type 0 added to the input: BERT-style encoders, and rotary
    /// ones that keep the type rows.
    PosEmbed { pos: Option<Embedding>, types: Option<Embedding> },
    RmsNorm(RmsNorm),
    LayerNorm(LayerNorm),
    /// A projection of every row, its columns the experts.
    Linear(MoeLayer<Linear>),
    /// GQA attention. `output_gate` is read off the loaded `q_proj` width
    /// by the block itself; it is recorded here for the graph's reader.
    Attn {
        attn: GqaAttention,
        kind: AttnKind,
        shape: HeadShape,
        rope: Option<Rope>,
        output_gate: bool,
        /// Index into the cache's per-node state.
        state: usize,
        /// Folded projections, when the checkpoint stores some rotated.
        had: Option<Folds>,
        /// It sees the last so many tokens only, its own among them.
        window: Option<usize>,
    },
    Delta {
        net: GatedDeltaNet,
        cfg: GatedDeltaNetConfig,
        state: usize,
        had: Option<Folds>,
    },
    /// Apply (or invert) a Hadamard rotation: a rotated token table's
    /// restore after the gather, a folded head's input.
    Rotate { rot: Rot, inverse: bool },
    ShortConv {
        conv: ShortConv,
        kernel: usize,
        state: usize,
    },
    /// A feed-forward layer's experts and its router ([`super::moe`]).
    Experts(ExpertLayer),
    /// A dense gated feed-forward part beside routed experts (Gemma 4's
    /// mixture): `act(gate·x) * (up·x)` back through `down`.
    Mlp(SwiGluMlp),
    /// The choice of experts the [`Self::Experts`] of a block read as their
    /// second input.
    Route(RouteLayer),
    Add,
    /// The first input over the second.
    Div,
    Act(Activation),
    /// The lm head over the last (or every, under `logit_rows`) position:
    /// the graph's output, `[rows, vocab]`.
    Head(Head),
    /// The graph's input features (`[b, c, t]` or `[b, t, d]`), given to
    /// the run instead of token ids: an encoder's mel frames.
    Features,
    /// Input `k` beside the main one ([`Graph::run_all`]).
    Side(usize),
    /// The shared 1-D conv ([`crate::nn::Conv`], `[b, ci, t]` →
    /// `[b, co, t']`), its channels the experts. `site`: it can run in int8,
    /// switched with every other of that number ([`crate::auto`]).
    Conv { layer: MoeLayer<crate::nn::Conv>, site: Option<usize> },
    /// The shared transposed 1-D conv.
    ConvT(MoeLayer<ConvT>),
    /// A bidirectional LSTM over the rows, its directions the experts:
    /// `[1, t, d]` → `[1, t, 2h]`. `exact`: its output decides how many rows
    /// follow, so it is never reduced. `gates`: per direction, a file's
    /// router when its experts may be left out
    /// ([`super::voice::gated_lstm`]).
    Lstm { layer: MoeLayer<BiLstm>, exact: bool, gates: [Option<std::sync::Arc<super::voice::Gate>>; 2] },
    /// Between the convs of a file's pair whose experts may be left out:
    /// `(y [1, c, t], style [1, 1, s], x [1, ci, t])`: the norm `fc` over
    /// the frames where each channel ran, `act`, and the channels left out
    /// 0 (or their fill). The router reads `x`, the first conv's input.
    Gated { fc: MoeLayer<Linear>, gate: std::sync::Arc<super::voice::Gate>, act: crate::nn::Activation },
    /// `(y, x)`: `y` where its units ran, their fill (or 0) where they did
    /// not; `zero`: 0 there whatever the fill (before a norm, which counts a
    /// unit left out as 0). The router reads `x` `[1, ci, t]`. `time_major`:
    /// `y` is `[1, t, c]`.
    Masked { gate: std::sync::Arc<super::voice::Gate>, time_major: bool, zero: bool },
    /// A norm over time whose scale and shift a projection reads off a style
    /// row: `(x [1, c, t], style [1, 1, s])`.
    AdaIn(MoeLayer<Linear>),
    /// The same over the last axis: `(x [1, t, c], style [1, 1, s])`.
    AdaNorm(MoeLayer<Linear>),
    /// Style-conditioned residual conv stacks, averaged: `(x, style,
    /// energy)`.
    Stacks(Stacks),
    /// The inputs joined on axis 1 or 2; a single row joins every row of the
    /// first.
    Cat { axis: usize },
    /// Every value of the last axis `n` times in a row.
    Repeat(usize),
    /// `n` values ahead of the last axis, mirrored about its first.
    ReflectLeft(usize),
    /// The last axis summed to one value.
    Sum,
    /// Samples `[1, 1, l]` → their magnitudes and phases `[1, 2 bins,
    /// frames]`.
    Stft(Stft),
    /// Log-magnitudes and the arcs of phases `[1, 2 bins, frames]` → samples
    /// `[1, 1, l]`.
    Istft(Stft),
    /// Swap the time and channel axes (`[b, c, t]` ↔ `[b, t, c]`).
    Transpose,
    /// Learned absolute positions `past..past + t` added (a sliced table,
    /// `t` from the input).
    PosSlice(Embedding),
    /// Every value times a constant.
    Scale(f32),
    /// Hyper-connection stream expansion: `[b, t, E]` → `H` identical
    /// stream-major copies `[b, t, H·E]` (the residual's start).
    HcExpand { streams: usize },
    /// Hyper-connection mix: residual streams `[b, t, H·E]` → the block
    /// input `[b, t, E]`, with the raw inject logits `[b, t, H]` appended
    /// on the last axis when the mixer has them (`[b, t, E + H]`; read the
    /// halves with [`Block::Narrow`] / [`Block::HcCombine`]).
    HcMix(crate::nn::hyper::HyperConnection),
    /// Hyper-connection combine: inputs `(res, block_out, mix)` →
    /// `res[s] + block_out · 2·sigmoid(inject[s] / H)`, `inject` the last
    /// `H` columns of `mix`.
    HcCombine { streams: usize },
    /// Lengths `[b, t, 1]` → counts `[b, t, 1]`: rounded half-to-even and
    /// clamped to at least `min`, as whole numbers in a float tensor. The
    /// rounding a duration head ends in, an ordinary step of its own, so
    /// what repeats rows by the counts never rounds in secret.
    Counts { min: u32 },
    /// Repeat rows by integer counts ([`crate::nn::expand`]): inputs
    /// `(x [b, t, d], counts [b, t, 1])` as [`Block::Counts`] leaves them;
    /// output `[b, Σ counts, d]` (batch 1). Duration alignment, or any
    /// per-row upsampling.
    Expand,
    /// Columns `start..start + len` of the last axis.
    Narrow { start: usize, len: usize },
    /// The positions the head reads ([`crate::models::logit_span`]): every
    /// op after it is per token, so only those rows are computed.
    LogitSpan,
    /// The per-layer n-gram embedding.
    Ple(PleNode),
    /// Token ids and the first layer's input → every layer's own rows.
    LayerRows(crate::nn::LayerRows),
    /// `(x, rows)` → what a layer adds to its output from its own.
    LayerInput(crate::nn::LayerInput),
    /// The sparse-attention (QSA) indexer ahead of an attention node
    /// ([`crate::nn::qsa`]): caches its raw keys in state `state`, and
    /// when a query would keep fewer than every visible cell, hands the
    /// NEXT attention node a mask of the kept cells in place of the causal
    /// mask. Passes its input through.
    Indexer { indexer: Arc<crate::nn::qsa::QsaIndexer>, state: usize },
    /// A multi-token-prediction head's input: the input row is
    /// `[embed(tok) (E) | h (S·E)]`; the output, per residual stream `s`,
    /// `eh_proj(cat(enorm(embed), hnorm(h)[s]))` → `[b, t, S·E]` (`S` = 1
    /// without hyper-connections: the plain `DeepSeek` MTP input).
    MtpInput(MtpInput),
    /// Alternating updates: token rows `[b, t, E]` to the residual
    /// streams `[b, t, S·E]` ([`crate::nn::altup`]).
    AltUpExpand(crate::nn::altup::AltUpEnds),
    /// The streams folded back to one row `[b, t, E]`.
    AltUpCollapse(crate::nn::altup::AltUpEnds),
    /// Every stream predicted from all of them.
    AltUpPredict(crate::nn::altup::AltUp),
    /// `(predictions, layer output)`: the streams corrected.
    AltUpCorrect(crate::nn::altup::AltUp),
    /// The low-rank path past a layer's attention.
    Laurel(crate::nn::altup::Laurel),
    /// `(streams, rows)`: the layer's per-layer rows added beside the
    /// active stream.
    AltUpRows(crate::nn::altup::AltUpRows),
    /// Pass-through that keeps a copy of its input as the forward's tapped
    /// hidden state ([`super::GraphCache::tap`]): what an MTP drafter reads.
    Tap,
}

/// The lm head.
pub enum Head {
    Linear(Linear),
    /// Tied to the graph's [`Block::Embed`] weight.
    Tied,
}

impl Block {
    /// A conv on the expert path.
    #[must_use]
    pub fn conv(c: crate::nn::Conv) -> Self {
        Self::Conv { layer: super::layers::conv(c, super::layers::EXPERTS), site: None }
    }

    /// Short name (graph dumps, errors).
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Embed(_) => "embed",
            Self::PosEmbed { .. } => "pos_embed",
            Self::Act(_) => "act",
            Self::RmsNorm(_) => "rms_norm",
            Self::LayerNorm(_) => "layer_norm",
            Self::Linear(_) => "linear",
            Self::Attn { .. } => "attn",
            Self::Delta { .. } => "delta",
            Self::Rotate { .. } => "rotate",
            Self::ShortConv { .. } => "short_conv",
            Self::Experts(_) => "routed_moe",
            Self::Mlp(_) => "mlp",
            Self::Route(_) => "route",
            Self::Add => "add",
            Self::Div => "div",
            Self::Head(_) => "head",
            Self::Features => "features",
            Self::Conv { .. } => "conv",
            Self::Side(_) => "side",
            Self::ConvT(_) => "conv_t",
            Self::Lstm { .. } => "lstm",
            Self::Gated { .. } => "gated",
            Self::Masked { .. } => "masked",
            Self::AdaIn(_) => "ada_in",
            Self::AdaNorm(_) => "ada_norm",
            Self::Stacks(_) => "stacks",
            Self::Cat { .. } => "cat",
            Self::Repeat(_) => "repeat",
            Self::ReflectLeft(_) => "reflect_left",
            Self::Sum => "sum",
            Self::Stft(_) => "stft",
            Self::Istft(_) => "istft",
            Self::Transpose => "transpose",
            Self::PosSlice(_) => "pos_slice",
            Self::Scale(_) => "scale",
            Self::HcExpand { .. } => "hc_expand",
            Self::HcMix(_) => "hc_mix",
            Self::HcCombine { .. } => "hc_combine",
            Self::Counts { .. } => "counts",
            Self::Expand => "expand",
            Self::Narrow { .. } => "narrow",
            Self::LogitSpan => "logit_span",
            Self::Ple(_) => "ple",
            Self::LayerRows(_) => "layer_rows",
            Self::LayerInput(_) => "layer_input",
            Self::Indexer { .. } => "indexer",
            Self::MtpInput(_) => "mtp_input",
            Self::AltUpExpand(_) => "altup_expand",
            Self::AltUpCollapse(_) => "altup_collapse",
            Self::AltUpPredict(_) => "altup_predict",
            Self::AltUpCorrect(_) => "altup_correct",
            Self::Laurel(_) => "laurel",
            Self::AltUpRows(_) => "altup_rows",
            Self::Tap => "tap",
        }
    }

    /// Its routed experts.
    #[must_use]
    pub fn routed(&self) -> Option<&ExpertLayer> {
        if let Self::Experts(p) = self { Some(p) } else { None }
    }

    /// The per-generation state this block carries, if any.
    #[must_use]
    pub const fn state(&self) -> Option<(usize, StateKind)> {
        match self {
            Self::Attn { kind: AttnKind::Causal | AttnKind::Borrowed, state, .. } => Some((*state, StateKind::Kv)),
            Self::Attn { kind: AttnKind::Cross { memory }, .. } => Some((*memory, StateKind::Memory)),
            Self::Delta { state, .. } => Some((*state, StateKind::Delta)),
            Self::ShortConv { state, .. } => Some((*state, StateKind::Conv)),
            Self::Ple(p) => Some((p.state, StateKind::Ple)),
            Self::Indexer { state, .. } => Some((*state, StateKind::Index)),
            _ => None,
        }
    }
}

/// What a stateful node keeps between forwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateKind {
    Kv,
    Delta,
    Conv,
    /// PLE conv history + n-gram hash window.
    Ple,
    /// A cross-attention memory's projected k/v (set once per input).
    Memory,
    /// A QSA indexer's raw and pooled keys.
    Index,
}

/// A diagnostic name on a node's output: what the graph trace prints and
/// what teacher forcing replaces/compares (llama.cpp's tensor name and
/// occurrence, so a dump lines up), see [`super::diag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    pub name: String,
    pub occ: usize,
    /// Groups the trace prints per row (residual streams).
    pub groups: usize,
    /// The PLE output of this layer, which llama.cpp does not name (the
    /// teacher rebuilds it from its parts).
    pub ple_out: Option<usize>,
}

impl Tag {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), occ: 0, groups: 1, ple_out: None }
    }
    #[must_use]
    pub const fn occ(mut self, occ: usize) -> Self {
        self.occ = occ;
        self
    }
    #[must_use]
    pub const fn groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }
}

/// One graph node.
pub struct Node {
    pub block: Block,
    pub inputs: Vec<Slot>,
    /// Per input: move it out of its slot (last read) instead of cloning.
    pub take: Vec<bool>,
    pub output: Slot,
    pub origin: Origin,
    /// Where the node runs (its weights' device); `None` = the run's
    /// device. Inputs move here when they live elsewhere — a model split
    /// across devices crosses once per change of placement.
    pub device: Option<burn::tensor::Device>,
    /// Diagnostic name of the output (trace / teacher forcing).
    pub tag: Option<Tag>,
}

/// What a graph consumes and produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    /// Token ids in, next-token logits out.
    CausalLm,
    /// Token ids in, final hidden states out (no head): embedders.
    Encoder,
    /// Features in ([`Block::Features`]), hidden states out: the encoder
    /// half of an encoder–decoder.
    FeatureEncoder,
}

/// A whole model.
pub struct Graph {
    pub(crate) nodes: Vec<Node>,
    pub(crate) num_slots: usize,
    /// The slots read when a run is over ([`Graph::run_all`]); empty: the
    /// last node's.
    pub(crate) outputs: Vec<Slot>,
    /// One entry per state index the nodes name.
    pub(crate) state: Vec<StateKind>,
    pub(crate) modality: Modality,
    pub(crate) hidden: usize,
    pub(crate) vocab: usize,
    pub(crate) eos: Vec<u32>,
    /// Trained context length, when the checkpoint says.
    pub(crate) max_positions: Option<usize>,
    /// Logits become `cap * tanh(logit / cap)`.
    pub(crate) logit_cap: Option<f32>,
    /// The static (captured) decode step is allowed — set by
    /// [`super::static_step::tune`] when it measures faster.
    pub(crate) static_on: Arc<AtomicBool>,
    /// A long prompt of a split model may go through a layer at a time
    /// (`Graph::run_layers`). Off until a race measures it faster: on a full 16 GB card it made 4096-token
    /// prompts of both 35B models two to three times slower.
    pub(crate) layers_on: Arc<AtomicBool>,
    /// A drafting-only copy of the head (Q4 on the host), made on first
    /// use by a drafter ([`Self::draft_head`]); `None` inside when the head
    /// has no such copy. Never used for an output token.
    pub(crate) draft_head: Arc<std::sync::OnceLock<Option<burn::tensor::Tensor<2>>>>,
    /// Trimmed drafting heads by vocabulary size ([`crate::spec::TRIM_SIZES`]):
    /// the token ids each covers and its weight `[hidden, n]`, built in the
    /// background on first use by a drafter (`None` while building).
    pub(crate) trim_heads: super::run::TrimHeads,
    /// The checkpoint's multi-token-prediction graph, when it has one: the
    /// graph then drafts through it ([`super::mtp::MtpDrafter`]) from the
    /// rows its [`Block::Tap`] records.
    pub(crate) mtp: Option<Arc<Graph>>,
    /// The pinned pool every forward runs on, once auto has raced thread
    /// counts for this machine ([`crate::auto::tune_graph`]); rayon's
    /// global pool until then.
    pub(crate) pool: Arc<std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>>,
    /// The one-sequence captured decode kept between requests (static
    /// state, input buffers, recorded graphs): see
    /// [`crate::capture::SessionSlot`]. Dropped with the model.
    pub(crate) decode_session: crate::capture::SessionSlot,
    /// This graph's host-path picks ([`crate::flex::switches`]), installed
    /// around every run so another model's picks never apply here.
    pub(crate) host: Arc<crate::flex::switches::Profile>,
    /// The pool a multi-token forward (a prompt) runs on,
    /// raced separately on a prefill: a prompt is compute-bound where a
    /// decode step is bandwidth-bound, so their best thread counts differ.
    /// [`Self::pool`] until auto has raced it.
    pub(crate) prefill_pool: Arc<std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>>,
    /// The pool a step that verifies a draft runs on (two to
    /// [`crate::spec::MAX_WINDOW`] plus one rows). Its products take several
    /// rows at once, so it gains from more threads than a step of one row.
    /// [`Self::pool`] until auto has raced it.
    pub(crate) draft_pool: Arc<std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>>,
    /// The pool a wide step that verifies a draft runs on (six to
    /// [`crate::spec::MAX_WINDOW`] plus one rows), raced apart from
    /// [`Self::draft_pool`]: it computes more on the same bytes, so more
    /// threads can pay there where they do not for a short draft.
    /// [`Self::draft_pool`] until auto has raced it.
    pub(crate) wide_draft_pool: Arc<std::sync::RwLock<Option<Arc<rayon::ThreadPool>>>>,
    /// Which of its weights a device holds, and why ([`super::place`]).
    pub(crate) placed: std::sync::Mutex<Option<super::place::State>>,
    /// The file its weights are read from when placement says where and at
    /// which precision; `None`: they came with it, at the one they have.
    pub(crate) sources: Option<Arc<super::source::Sources>>,
}

/// What the rest of the world sees of a graph. Only a loader makes one: its
/// nodes and how they are put together stay inside this crate, so no other
/// can assemble a network whose feed-forward layers have no router.
impl Graph {
    /// Tokens in its vocabulary.
    #[must_use]
    pub const fn vocab(&self) -> usize {
        self.vocab
    }

    /// Width of its hidden state.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.hidden
    }

    /// The tokens that end an answer.
    #[must_use]
    pub fn eos(&self) -> &[u32] {
        &self.eos
    }

    /// `ids` end an answer from now on; those that did until now.
    pub fn set_eos(&mut self, ids: Vec<u32>) -> Vec<u32> {
        std::mem::replace(&mut self.eos, ids)
    }

    /// It drafts through a prediction graph of its own.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The switch of the static (captured) decode step.
    #[must_use]
    pub fn static_on(&self) -> &AtomicBool {
        &self.static_on
    }

    /// Whether a long prompt may go through a layer at a time.
    #[must_use]
    pub fn layers_on(&self) -> &AtomicBool {
        &self.layers_on
    }

    /// Forget the recorded decode kept between requests.
    pub fn forget_recorded(&self) {
        self.decode_session.clear();
    }

    /// The threads its forwards run on, once raced.
    #[must_use]
    pub fn threads(&self) -> &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>> {
        &self.pool
    }

    /// The threads a step that verifies a draft runs on, once raced.
    #[must_use]
    pub fn draft_threads(&self) -> &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>> {
        &self.draft_pool
    }

    /// The threads a wide step that verifies a draft runs on, once raced.
    #[must_use]
    pub fn wide_draft_threads(&self) -> &std::sync::RwLock<Option<Arc<rayon::ThreadPool>>> {
        &self.wide_draft_pool
    }

    /// Its host-path picks.
    #[must_use]
    pub fn host(&self) -> &crate::flex::switches::Profile {
        &self.host
    }

    /// Its feed-forward layers in run order: each one's row in its pool and
    /// how many experts that row routes among. For tools that study the
    /// layers ([`super::watch`]); the nodes themselves stay the loaders'.
    #[must_use]
    pub fn expert_layers(&self) -> Vec<(usize, usize)> {
        self.nodes.iter().filter_map(|n| n.block.routed().map(|p| (p.layer, p.way().n_experts))).collect()
    }

    /// Some of its nodes run on another device than `device`.
    #[must_use]
    /// It keeps a token table of its own for every layer: an image row has
    /// no token to look those rows up by, so pictures are refused.
    #[must_use]
    pub fn has_layer_rows(&self) -> bool {
        self.nodes.iter().any(|n| matches!(n.block, Block::LayerRows(_)))
    }

    pub fn leaves(&self, device: &burn::tensor::Device) -> bool {
        self.nodes.iter().any(|n| n.device.as_ref().is_some_and(|d| d != device))
    }

    /// Show `v` the weights of its attention, its routers and its head.
    pub fn visit_trunk(&self, v: &mut impl burn::module::ModuleVisitor) {
        use burn::module::Module as _;
        for n in &self.nodes {
            match &n.block {
                Block::Attn { attn, .. } => attn.visit(v),
                Block::Experts(p) => p.routed.router().into_iter().for_each(|r| r.linear.visit(v)),
                Block::Route(r) => r.router.linear.visit(v),
                Block::Head(Head::Linear(m)) => m.visit(v),
                _ => {}
            }
        }
    }
}

impl Graph {
    /// Register every float linear of the graph (projections, attention,
    /// `DeltaNet`, short-conv projections, the head, the shared
    /// experts) with the load-time precision knob under `group`
    /// ([`crate::nn::precision`]).
    pub fn register_float_linears(&self, group: &str) {
        use crate::nn::precision::register_module as reg;
        let mut pools: Vec<Arc<ExpertPool>> = Vec::new();
        for n in &self.nodes {
            match &n.block {
                Block::Linear(l) => reg(l.inner(), group),
                Block::AltUpExpand(m) | Block::AltUpCollapse(m) => reg(m, group),
                Block::AltUpPredict(m) | Block::AltUpCorrect(m) => reg(m, group),
                Block::Laurel(m) => reg(m, group),
                Block::AltUpRows(m) => reg(m, group),
                Block::Head(Head::Linear(l)) => reg(l, group),
                Block::Attn { attn, .. } => reg(attn, group),
                Block::Delta { net, .. } => reg(net, group),
                Block::ShortConv { conv, .. } => reg(&conv.in_proj, group),
                Block::Experts(p) if !pools.iter().any(|q| Arc::ptr_eq(q, &p.pool)) => pools.push(Arc::clone(&p.pool)),
                _ => {}
            }
        }
        for pool in pools {
            for l in 0..pool.num_layers() {
                for a in pool.always(l) {
                    reg(&a.weights, group);
                }
            }
        }
    }

    /// An empty graph.
    #[must_use]
    pub(crate) fn new(modality: Modality, hidden: usize, vocab: usize, eos: Vec<u32>) -> Self {
        Self {
            nodes: Vec::new(),
            num_slots: 0,
            outputs: Vec::new(),
            state: Vec::new(),
            modality,
            hidden,
            vocab,
            eos,
            max_positions: None,
            logit_cap: None,
            static_on: Arc::new(AtomicBool::new(false)),
            layers_on: Arc::new(AtomicBool::new(false)),
            draft_head: Arc::default(),
            trim_heads: Arc::default(),
            mtp: None,
            pool: Arc::default(),
            decode_session: crate::capture::SessionSlot::default(),
            host: Arc::default(),
            prefill_pool: Arc::default(),
            draft_pool: Arc::default(),
            wide_draft_pool: Arc::default(),
            placed: std::sync::Mutex::new(None),
            sources: None,
        }
    }

    /// A fresh state index of `kind`.
    pub(crate) fn new_state(&mut self, kind: StateKind) -> usize {
        self.state.push(kind);
        self.state.len() - 1
    }

    /// Append a node; returns its index.
    pub(crate) fn push(&mut self, block: Block, inputs: &[Slot], output: Slot, origin: Origin) -> usize {
        self.num_slots = self
            .num_slots
            .max(output + 1)
            .max(inputs.iter().max().map_or(0, |m| m + 1));
        self.nodes.push(Node {
            block,
            take: vec![false; inputs.len()],
            inputs: inputs.to_vec(),
            output,
            origin,
            device: None,
            tag: None,
        });
        self.nodes.len() - 1
    }

    /// Compute the move-vs-clone flags and check the graph is runnable:
    /// every input slot is written before it is read, state indices are in
    /// range and of the kind their node needs, and a layer that follows
    /// another's choice of experts reads that layer's.
    ///
    /// # Errors
    /// The first violation found.
    pub(crate) fn finalize(&mut self) -> Result<(), String> {
        let mut written = vec![false; self.num_slots];
        // The choice a slot holds, by the node that made it.
        let mut choices: Vec<Option<&RouteLayer>> = vec![None; self.num_slots];
        for (i, n) in self.nodes.iter().enumerate() {
            for &s in &n.inputs {
                if !written[s] {
                    return Err(format!("node {i} ({}) reads slot {s} before any write", n.block.name()));
                }
            }
            if let Some((idx, kind)) = n.block.state()
                && self.state.get(idx) != Some(&kind)
            {
                return Err(format!("node {i} ({}) names state {idx} of the wrong kind", n.block.name()));
            }
            if let Block::Experts(p) = &n.block {
                let right = match (&p.routed.by, &n.inputs[..]) {
                    (By::Router(_), [_]) => true,
                    (By::Block { leader, .. }, &[_, s]) => choices[s].is_some_and(|c| {
                        c.layer == *leader && Arc::ptr_eq(&c.pool, &p.pool) && (c.n_experts, c.top_k) == (p.routed.n_experts, p.routed.top_k)
                    }),
                    _ => false,
                };
                if !right {
                    return Err(format!("node {i} ({}) has no choice of experts made for it", n.block.name()));
                }
            }
            choices[n.output] = if let Block::Route(r) = &n.block { Some(r) } else { None };
            written[n.output] = true;
        }
        // Backward pass: a read is the last one when no later node reads
        // the slot before a later node overwrites it (or the graph ends).
        let mut live = vec![false; self.num_slots];
        for &s in &self.outputs {
            if !written.get(s).is_some_and(|w| *w) {
                return Err(format!("output slot {s} is never written"));
            }
            live[s] = true;
        }
        for n in self.nodes.iter_mut().rev() {
            live[n.output] = false;
            for (k, &s) in n.inputs.iter().enumerate() {
                // Reading the same slot twice in one node: only the last
                // occurrence may move.
                let again = n.inputs[k + 1..].contains(&s);
                n.take[k] = !live[s] && !again;
            }
            for &s in &n.inputs {
                live[s] = true;
            }
        }
        Ok(())
    }

    /// The nodes of `other`, which keeps no state, behind this one's; returns the slot its last node writes.
    pub(crate) fn append(&mut self, other: Self) -> Slot {
        let slots = self.num_slots;
        assert!(other.state.is_empty(), "a part with state keeps its own graph");
        let last = slots + other.nodes.last().map_or(0, |n| n.output);
        self.nodes.extend(other.nodes.into_iter().map(|mut n| {
            n.inputs.iter_mut().for_each(|s| *s += slots);
            n.output += slots;
            n
        }));
        self.num_slots += other.num_slots;
        last
    }

    /// Name node `i`'s output for the diagnostics.
    pub(crate) fn tag(&mut self, i: usize, tag: Tag) {
        self.nodes[i].tag = Some(tag);
    }

    /// One line per node — for logs and tests.
    #[must_use]
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for (i, n) in self.nodes.iter().enumerate() {
            use std::fmt::Write;
            let _ = writeln!(out, "{i:4} {:<10} {:?} -> {} {:?}", n.block.name(), n.inputs, n.output, n.origin);
        }
        out
    }

}
