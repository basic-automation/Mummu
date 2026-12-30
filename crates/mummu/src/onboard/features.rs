//! What a model is made of, read off its header: which mixer and feed-forward
//! each layer has, and what sits around them. A language model, a sentence
//! encoder, and either half of an encoder-decoder ([`super::parts`]) are
//! different values of the same features.
//!
//! [`Features::of`] looks at the tensors present, their shapes and the
//! metadata, never at the architecture's name (what the file leaves out is in
//! [`super::arch`]). It then lists every tensor a model of those features has
//! ([`Features::tensors`]) and holds the file to that list: a tensor no block
//! takes, one missing or one of another shape is refused by name, and so is a
//! metadata key nothing here understands. [`super::build`] turns the result
//! into a graph.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use super::arch::{self, RopePairs};
use super::ir::Rot;
use crate::gguf::{GgufFile, GgufValue};
use crate::nn::hadamard::{Fold, HadamardRuntime, HadamardSpec, LayerFolds};
use crate::nn::ple::{PLE_TABLE_TENSOR, PleHash};
use crate::nn::{Activation, GatedDeltaNetConfig, GdnL2, HeadShape, Rope, Score, Stretch};

/// Where an attention's q/k norms sit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QkNorm {
    /// One scale vector a head wide, shared by every head.
    Head,
    /// Over the whole projection, before the heads split.
    Projection,
}

/// A sparse-attention indexer ahead of an attention mixer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Indexer {
    pub heads: usize,
    pub dim: usize,
    pub top_k: usize,
    /// Keys pooled per cell; 0 keeps the indexer off (dense attention).
    pub ratio: usize,
}

/// Attention. Rotary and causal unless the model says otherwise
/// ([`Features::positions`], [`Features::causal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attention {
    pub shape: HeadShape,
    /// Biases on q and v.
    pub bias: bool,
    /// A bias on k.
    pub k_bias: bool,
    /// A bias on the output projection.
    pub out_bias: bool,
    pub qk_norm: Option<QkNorm>,
    /// The q projection carries a second half that gates the output.
    pub output_gate: bool,
    pub indexer: Option<Indexer>,
    /// It sees the last so many tokens only.
    pub window: Option<usize>,
    /// It turns by [`Features::local`], not [`Features::rope`].
    pub local: bool,
    /// Its queries and keys are turned by position at all; a layer
    /// without rotary positions reads them as they are.
    pub rope: bool,
    /// It reads the keys and values this layer made and has none of its own.
    pub lender: Option<usize>,
    /// Values are normed head by head.
    pub normed_values: bool,
}

/// How a layer mixes tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mixer {
    Attention(Attention),
    /// Double-gated short convolution of `kernel` taps.
    ShortConv { kernel: usize },
    /// Gated `DeltaNet` ([`Features::delta`]).
    DeltaNet,
}

/// The experts every token of a routed layer runs: `count` of them side by
/// side in the one `_shexp` part, `width` units between them, each as wide
/// as the next ([`Self::each`]). The count is the header's
/// `expert_shared_count`; a file that does not say it holds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedExpert {
    pub width: usize,
    pub count: usize,
    /// Scaled per token by a sigmoid of its own.
    pub gated: bool,
}

impl SharedExpert {
    /// One of its experts' units.
    #[must_use]
    pub const fn each(&self) -> usize {
        self.width / self.count
    }
}

/// How a routed layer chooses its experts ([`crate::nn::Gate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    pub score: Score,
    pub renormalize: bool,
    /// The chosen experts are multiplied by their scores; else each counts
    /// whole and the router only chooses ([`SELECTION_ONLY`]).
    pub weighted: bool,
    /// The file has a bias on the scores for the choice alone.
    pub biased: bool,
    /// The router reads the residual itself, normed without a learned
    /// weight and scaled per dimension (`ffn_gate_inp.scale`, by
    /// `hidden^-0.5` too), and each chosen expert's weight is scaled by
    /// its own (`ffn_down_exps.scale`): Gemma 4's mixture.
    pub scaled: bool,
}

/// Where a routed layer's choice of experts comes from: every one has a
/// router of its own, or runs what the first layer of its block chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chosen {
    Router(Route),
    /// By layer `leader`, for the same token: the same experts, in the same
    /// shares.
    Block { leader: usize },
}

/// Experts without a gate, as a feed-forward part of two matrices splits
/// (Whisper's, ALBERT's): an expert's units fire `act(up·x + up_bias)`, and
/// `down` takes them back. The units are stored expert after expert at their
/// true widths, nothing padded, in one `ffn_up_exps` and one `ffn_down_exps`;
/// the widths are the header's `expert_feed_forward_lengths`
/// ([`Features::expert_widths`]). The chosen experts' outputs are added
/// plainly, the router's scores only choose: with every expert on, the layer
/// is the part it was split from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ungated {
    /// `ffn_up_exps.bias`, a value a unit.
    pub up_bias: bool,
    /// `ffn_down.bias`: belongs to the output, not to an expert, and is
    /// added whichever experts ran.
    pub down_bias: bool,
    /// `ffn_gate_inp.bias` on the router's scores.
    pub router_bias: bool,
    /// `ffn_up_shexp.bias` on the expert every token runs, when there is one
    /// ([`FeedForward::Routed::shared`]): it has no gate either, and its
    /// output is added plainly.
    pub shared_bias: bool,
}

/// A layer's feed-forward part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FeedForward {
    /// One gated part for every token. Read only to be refused by name
    /// ([`super::mixture`]): no block here runs it.
    Unrouted { width: usize },
    /// An image tower's ([`Features::of_tower`]): two matrices and an
    /// activation between them.
    Tower { width: usize, act: Activation, bias: bool },
    /// `beside`: a dense gated part of that width runs beside the routed
    /// experts on its own norms, the two added and normed together
    /// (Gemma 4's mixture); its experts lie in one fused gate/up bank.
    /// `act`: on the gate of all its experts, those every token runs too.
    /// `ungated`: its experts have no gate ([`Ungated`]); `act` is then
    /// between their two matrices, and `width` is every unit of the layer.
    Routed { width: usize, experts: usize, top_k: usize, by: Chosen, act: Activation, shared: Option<SharedExpert>, ungated: Option<Ungated>, beside: Option<usize> },
}

/// An n-gram embedding mixed into the residual ahead of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ngram {
    pub width: usize,
    pub kernel: usize,
    pub dilation: usize,
}

/// One layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    pub mixer: Mixer,
    /// Attention over an encoder's output, between the mixer and the
    /// feed-forward part.
    pub cross: Option<Attention>,
    pub ffn: FeedForward,
    /// The GGUF fields of the mixer's norm and of the feed-forward part's
    /// (none between residual streams).
    pub attn_norm: &'static str,
    pub ffn_norm: &'static str,
    /// Each part is normed again before it joins the residual.
    pub twice: bool,
    /// Its norms stand on the parts' outputs alone, before they join;
    /// nothing norms the residual on the way in.
    pub after: bool,
    /// Attention beside the feed-forward part: both read the one normed
    /// residual (`attn_norm`, which is also `ffn_norm`) and both join it,
    /// instead of the feed-forward part reading what attention left.
    pub beside: bool,
    /// Its output is multiplied by one number of the file
    /// (`layer_output_scale.weight`).
    pub scaled: bool,
    pub ngram: Option<Ngram>,
}

/// Hyper-connected residual streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Streams {
    pub count: usize,
    /// Rank of the mixers.
    pub rank: usize,
}

/// Alternating updates: several residual streams side by side, one of
/// them active, with a low-rank path past each layer's attention
/// ([`crate::nn::altup`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AltUp {
    /// Streams side by side.
    pub inputs: usize,
    /// The stream a layer runs on.
    pub active: usize,
    /// Width of the low-rank path.
    pub laurel_rank: usize,
}

/// Rows of their own for every layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerRows {
    /// Values a token has for each layer.
    pub width: usize,
    /// Of the gate a layer lets them through.
    pub act: Activation,
}

/// The norm of every layer and of the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// A scale over the root mean square.
    Rms,
    /// Mean removed, scale and bias.
    Layer,
}

/// Positions learned as a table and added to the input, in place of the
/// rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Learned {
    pub rows: usize,
}

/// One convolution of the stem that turns input frames into rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StemConv {
    pub kernel: usize,
    pub inp: usize,
    pub out: usize,
    pub stride: usize,
}

/// Rotary positions.
#[derive(Debug, Clone, PartialEq)]
pub struct Rotary {
    pub theta: f32,
    /// Rotated width of a head.
    pub dim: usize,
    pub pairs: RopePairs,
    /// What each pair's frequency is divided by, when the header says how.
    pub divide: Option<Arc<[f32]>>,
    /// The divisors are a tensor of the file (`rope_freqs.weight`).
    pub stored: bool,
    /// Factor on every cosine and sine: `yarn`'s, and the root of what a
    /// header scales attention scores by.
    pub gain: f32,
    /// Length-dependent scaling (`dynamic`, `longrope`), settled per table.
    pub stretch: Option<Arc<Stretch>>,
    /// Queries scaled by position past the trained context (Mistral 3's
    /// temperature tuning).
    pub query_temp: Option<crate::nn::QueryTemp>,
}

impl Rotary {
    /// The rotation as the header has it.
    #[must_use]
    pub fn rope(&self) -> Rope {
        Rope { dim: self.dim, theta: self.theta, divide: self.divide.clone(), gain: self.gain, stretch: self.stretch.clone(), query_temp: self.query_temp }
    }
}

/// Constants some families train with, on the plain residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    /// On the token rows.
    pub table: f32,
    /// On what each part adds to the residual.
    pub part: f32,
    /// What the logits are divided by.
    pub logits: f32,
}

impl Scales {
    pub const NONE: Self = Self { table: 1.0, part: 1.0, logits: 1.0 };
}

/// `cap * tanh(x / cap)` in place of a value.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Caps {
    /// Of every attention's scores, before the softmax.
    pub scores: Option<f32>,
    /// Of the logits.
    pub logits: Option<f32>,
}

/// The fields of the norms a [`Layer::twice`] layer has behind its parts.
pub const SECOND_NORMS: [&str; 2] = ["post_attention_norm.weight", "post_ffw_norm.weight"];

/// Weights stored in a rotated basis ([`crate::nn::hadamard`]).
#[derive(Clone)]
pub struct Folded {
    pub rot: Rot,
    /// One entry a trunk layer.
    pub layers: Vec<LayerFolds>,
    /// The head reads the rotated hidden state.
    pub head: bool,
    /// The token table holds rotated rows.
    pub table: bool,
}

/// What the graph ends in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// A head of its own (`output.weight`).
    Head,
    /// The token table again.
    Tied,
    /// Nothing: an encoder or a reranker, up to the final norm.
    Hidden,
}

/// A model's features.
#[derive(Clone)]
pub struct Features {
    pub hidden: usize,
    /// 0 when it reads frames or rows instead of tokens.
    pub vocab: usize,
    /// Width of the token and position rows: `hidden`, or a narrower one that
    /// is projected to it.
    pub table: usize,
    /// The convolutions frames enter through, each followed by a `GELU`.
    pub stem: Vec<StemConv>,
    pub norm: NormKind,
    pub eps: f64,
    /// Each part is normed after it joins the residual, not before it runs.
    pub post: bool,
    /// A token sees the ones before it only.
    pub causal: bool,
    /// Learned positions; [`Self::rope`] is then not used. Without them an
    /// encoder still turns its queries and keys (nomic-bert).
    pub positions: Option<Learned>,
    /// Rows of a table of segment kinds; kind 0 is added to every token,
    /// with or without learned positions beside it.
    pub types: Option<usize>,
    /// The token rows (and kinds, and positions where there are any) are
    /// normed before the first layer (`token_embd_norm`).
    pub emb_normed: bool,
    /// The caller gives the first layer's rows, their positions added, and
    /// each row's rotation beside them (a grid's, not a sequence's).
    pub given: bool,
    pub rope: Rotary,
    /// The rotation of the layers that see the last tokens only, where it is
    /// another.
    pub local: Option<Rotary>,
    pub scales: Scales,
    pub caps: Caps,
    pub layers: Vec<Layer>,
    /// How often each layer runs in a row, over the same weights.
    pub passes: usize,
    /// The draft layer behind the trunk, block `layers.len()`.
    pub draft: Option<Layer>,
    /// Draft layers in the file (the first is used).
    pub drafts: usize,
    pub streams: Option<Streams>,
    /// Alternating updates over parallel residual streams, in place of
    /// the plain residual.
    pub altup: Option<AltUp>,
    /// Every token has so many values a layer, mixed in behind it
    /// ([`crate::nn::LayerRows`]).
    pub layer_rows: Option<LayerRows>,
    /// Shape and numerics of every `DeltaNet` layer.
    pub delta: Option<GatedDeltaNetConfig>,
    pub output: Output,
    /// The final norm's tensor; `None` when each part was normed already
    /// (and between residual streams).
    pub out_norm: Option<&'static str>,
    pub folded: Option<Folded>,
    pub eos: Vec<u32>,
    pub max_positions: Option<usize>,
    /// Per block (trunk, then the draft layer), the widths of its experts in
    /// the order they are stored, where they lie end to end: always without a
    /// gate ([`Ungated`]), and with one in a compact file. Empty for every
    /// other block, and no entries at all when no block has such experts.
    pub expert_widths: Vec<Vec<usize>>,
    /// Per block, what the down matrices of its experts end to end and of
    /// their always-on part round a width up to: the block their types store
    /// a row in. No entry: 1.
    pub down_blocks: Vec<[usize; 2]>,
}

/// How a tensor is stored, and what for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A projection's weight.
    Matrix,
    /// The token table.
    Table,
    /// Norm scales, biases and other small float vectors; depthwise kernels
    /// flat.
    Vector,
    /// One projection of a layer's experts, stacked.
    Bank,
    /// The n-gram rows, read from the file as they are needed.
    Rows,
}

/// A tensor a model of some features has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Want {
    pub name: String,
    /// GGUF order: `[in, out]` for a matrix.
    pub dims: Vec<u64>,
    pub kind: Kind,
}

/// Matrices some converters stack into one tensor: its field, and the two
/// that share it, in row order (the order [`Features::tensors`] lists them
/// in). The last two have a name some layers use for one matrix alone
/// ([`Names::stacks`]).
const STACKED: [(&str, &[&str]); 6] = [
    ("hc_attn_down_inject.weight", &["hc_attn_down.weight", "hc_attn_inject.weight"]),
    ("hc_ffn_down_inject.weight", &["hc_ffn_down.weight", "hc_ffn_inject.weight"]),
    ("attn_qkv_gate.weight", &["attn_qkv.weight", "attn_gate.weight"]),
    ("ssm_beta_alpha.weight", &["ssm_beta.weight", "ssm_alpha.weight"]),
    ("attn_qkv.weight", &["attn_q.weight", "attn_k.weight", "attn_v.weight"]),
    ("attn_qkv.bias", &["attn_q.bias", "attn_k.bias", "attn_v.bias"]),
];

/// Names of layer tensors some converters write, and the ones used here.
const RENAMED: [(&str, &str); 1] = [("ssm_dt", "ssm_dt.bias")];

/// A draft layer kept beside the trunk: its tensors, and theirs in a layer
/// behind it.
const DRAFT: [(&str, &str); 4] = [
    ("mtp.fc.weight", "nextn.eh_proj.weight"),
    ("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight"),
    ("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight"),
    ("mtp.norm.weight", "nextn.shared_head_norm.weight"),
];

/// Tensors of an image tower some files carry beside the language model,
/// which text does not run through.
const IMAGE: [&str; 2] = ["v.", "mm."];

/// Metadata that changes nothing here: sizes the tensors state themselves,
/// and what the kinds of layers below already say.
const UNDERSTOOD: [&str; 78] = [
    "attention.shared_kv_layers",
    "attention.key_length_swa",
    "attention.value_length_swa",
    "rope.dimension_count_swa",
    "vocab_size",
    "context_length",
    "embedding_length",
    "embedding_length_per_layer_input",
    "block_count",
    "leading_dense_block_count",
    "moe_every_n_layers",
    "full_attention_interval",
    "feed_forward_length",
    "nextn_predict_layers",
    "expert_count",
    "expert_used_count",
    "expert_shared_count",
    "expert_route_block",
    "expert_feed_forward_length",
    // Experts of different widths: each expert's own, a layer after another.
    // A GGUF bank is padded to its widest with neurons that give nothing; a
    // pack keeps each expert at its own width.
    "expert_feed_forward_lengths",
    "expert_shared_feed_forward_length",
    "expert_weights_norm",
    "pooling_type",
    "classifier.output_labels",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.rope_pattern",
    "attention.no_rope_layer_step",
    "use_parallel_residual",
    "rope.freq_base_swa",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "attention.recurrent_layers",
    "attention.compress_ratios",
    "attention.indexer.head_count",
    "attention.indexer.key_length",
    "attention.indexer.top_k",
    "rope.freq_base",
    "rope.dimension_count",
    "rope.dimension_sections",
    "rope.pairs",
    "shortconv.l_cache",
    "altup.num_inputs",
    "altup.active_idx",
    "activation_sparsity_scale",
    "hyper_connection.count",
    "hyper_connection.low_rank",
    "ssm.conv_kernel",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    // Where images go in the text, and how the tower that reads them is cut.
    "image_token_id",
    "image_token_index",
    "vision_start_token_id",
    "vision_end_token_id",
    "spatial_merge_size",
    "mrope_sections",
    "rope.mrope_section",
    "rope.mrope_interleaved",
    // Read where they are used.
    "attention.causal",
    "attention.layer_norm_epsilon",
    "feed_forward.activation",
    "stem.strides",
    "rows_given",
    "rope.scaling_beta",
    "attention.temperature_scale",
    "expert_gating_func",
    SELECTION_ONLY,
    "attention.scale",
    "embedding_scale",
    "residual_scale",
    "logit_scale",
];

/// Metadata that is fine at the value that leaves the plain model.
const NEUTRAL: [(&str, f64); 4] = [
    ("expert_weights_scale", 1.0),
    ("expert_group_count", 1.0),
    ("expert_group_used_count", 1.0),
    // Value heads in the order the blocks read them.
    ("ssm.v_head_reordered", 1.0),
];

/// A header with its `{architecture}.` keys at hand.
struct Meta<'a> {
    f: &'a GgufFile,
    arch: &'a str,
}

fn uint(v: &GgufValue) -> Option<usize> {
    v.as_u64().or_else(|| v.as_i64().and_then(|v| u64::try_from(v).ok())).and_then(|v| usize::try_from(v).ok())
}

impl Meta<'_> {
    fn get(&self, k: &str) -> Option<&GgufValue> {
        self.f.get(&format!("{}.{k}", self.arch))
    }

    fn size(&self, k: &str) -> Option<usize> {
        self.get(k).and_then(uint)
    }

    fn need(&self, k: &str) -> Result<usize, String> {
        self.size(k).ok_or_else(|| format!("the header has no whole number '{}.{k}'", self.arch))
    }

    /// A number given once for every layer, or as one entry a layer.
    fn per_layer(&self, k: &str, layer: usize) -> Option<usize> {
        let v = self.get(k)?;
        v.as_array().map_or_else(|| uint(v), |a| a.get(layer).and_then(uint))
    }

    fn sizes(&self, k: &str) -> Option<Vec<usize>> {
        self.get(k)?.as_array()?.iter().map(uint).collect()
    }

    /// Every key is one the blocks account for.
    fn check(&self) -> Result<(), String> {
        let number = |v: &GgufValue| {
            v.as_bool().map(|b| f64::from(u8::from(b))).or_else(|| v.as_f32().map(f64::from)).or_else(|| uint(v).and_then(|n| u32::try_from(n).ok()).map(f64::from))
        };
        for (k, v) in &self.f.metadata {
            let Some(key) = k.strip_prefix(self.arch).and_then(|k| k.strip_prefix('.')) else { continue };
            // Their own readers refuse what they do not know.
            if UNDERSTOOD.contains(&key) || ["ple.", "rope.scaling.", "vision.", "mm."].iter().any(|p| key.starts_with(p)) {
                continue;
            }
            match NEUTRAL.iter().find(|(n, _)| *n == key) {
                Some((_, want)) if number(v).is_some_and(|v| (v - want).abs() < 1e-9) => {}
                _ => return Err(format!("the header's '{k}' = {v:?} asks for something no block here does")),
            }
        }
        let sections = self.sizes("rope.dimension_sections").unwrap_or_default();
        if let Some(dim) = self.size("rope.dimension_count").filter(|_| !sections.is_empty())
            && 2 * sections.iter().sum::<usize>() != dim
        {
            return Err(format!("rope.dimension_sections {sections:?} do not make up the {dim} rotated dimensions of plain text"));
        }
        Ok(())
    }

    /// Which layers see the last tokens only.
    fn windows(&self, facts: &arch::Facts) -> Result<Windows, String> {
        let said = crate::attn_config::sliding_window_from_gguf(self.f, self.arch);
        let context = self.size("context_length");
        let Some(w) = facts.windows else {
            // The key is written only for architectures that window, and
            // which of their layers do is not in it.
            crate::attn_config::check_sliding_window(said, true, context, &format!("{} header", self.arch))?;
            return Ok(Windows { tokens: None, layers: Pattern::Every(1), local: false });
        };
        let pattern = "attention.sliding_window_pattern";
        let layers = match self.get(pattern) {
            None if w.every == 0 && said.is_some() => return Err(format!("the header does not say which layers see {said:?} tokens ({pattern})")),
            None => Pattern::Every(w.every),
            Some(v) => match v.as_array() {
                Some(a) => Pattern::Listed(a.iter().map(|v| v.as_bool().or_else(|| uint(v).map(|n| n != 0))).collect::<Option<_>>().ok_or_else(|| format!("{pattern} is no list of flags"))?),
                None => Pattern::Every(uint(v).ok_or_else(|| format!("{pattern} is no whole number"))?),
            },
        };
        let tokens = said.or(w.tokens);
        Ok(Windows { tokens, layers, local: tokens.is_some() && (w.theta.is_some() || self.get("rope.freq_base_swa").is_some()) })
    }
}

/// The layers of a model that see the last tokens only.
struct Windows {
    tokens: Option<usize>,
    layers: Pattern,
    /// They have a rotation of their own.
    local: bool,
}

enum Pattern {
    /// Of so many in a row, all but the last; 0: all.
    Every(usize),
    Listed(Vec<bool>),
}

impl Windows {
    fn at(&self, l: usize) -> Result<Option<usize>, String> {
        let Some(tokens) = self.tokens else { return Ok(None) };
        let on = match &self.layers {
            Pattern::Every(0) => true,
            Pattern::Every(n) => l % n < n - 1,
            Pattern::Listed(all) => *all.get(l).ok_or_else(|| format!("attention.sliding_window_pattern has no entry for layer {l}"))?,
        };
        Ok(on.then_some(tokens))
    }
}

/// The names in a header as the blocks know them, a stacked tensor's parts
/// under their own.
struct Names<'a> {
    f: &'a GgufFile,
    /// One a tensor of the file.
    names: Vec<Cow<'a, str>>,
    index: HashMap<Cow<'a, str>, usize>,
}

/// `blk.7.attn_q.weight` → `(7, "attn_q.weight")`.
fn field(name: &str) -> Option<(usize, &str)> {
    let (l, field) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((l.parse().ok()?, field))
}

impl<'a> Names<'a> {
    /// `blocks`: the header's count, where a draft layer kept beside the
    /// trunk goes.
    fn new(f: &'a GgufFile, blocks: usize) -> Self {
        let name = |n: &'a str| -> Cow<'a, str> {
            if let Some((_, to)) = DRAFT.iter().find(|(from, _)| *from == n) {
                return format!("blk.{blocks}.{to}").into();
            }
            if let Some((l, field)) = n.strip_prefix("mtp.layers.").and_then(|n| n.split_once('.'))
                && let Ok(l) = l.parse::<usize>()
            {
                return format!("blk.{}.{field}", blocks + l).into();
            }
            match field(n).and_then(|(l, field)| Some((l, RENAMED.iter().find(|(from, _)| *from == field)?.1))) {
                Some((l, to)) => format!("blk.{l}.{to}").into(),
                None => n.into(),
            }
        };
        let names: Vec<_> = f.tensors.iter().map(|t| name(&t.name)).collect();
        Self { f, index: names.iter().cloned().enumerate().map(|(i, n)| (n, i)).collect(), names }
    }

    /// The shape of a tensor, ones dropped (a depthwise kernel's middle).
    fn dims(&self, name: &str) -> Option<Vec<u64>> {
        self.index.get(name).map(|&i| squeezed(&self.f.tensors[i].dims))
    }

    /// Dimension `d` of tensor `field` of block `l`.
    fn dim(&self, l: usize, field: &str, d: usize) -> Option<usize> {
        self.dims(&format!("blk.{l}.{field}"))?.get(d).and_then(|&v| usize::try_from(v).ok())
    }

    /// The convolutions of a stem for frames, at `strides`.
    fn stem(&self, strides: Vec<usize>) -> Result<Vec<StemConv>, String> {
        (0..)
            .map_while(|i| self.dims(&format!("conv1d.{i}.weight")).map(|d| (i, d)))
            .map(|(i, d)| {
                let d: Vec<usize> = d.iter().filter_map(|&d| usize::try_from(d).ok()).collect();
                let &stride = strides.get(i).ok_or_else(|| format!("nothing says the stride of 'conv1d.{i}.weight'"))?;
                match d[..] {
                    [kernel, inp, out] if kernel % 2 == 1 && stride > 0 => Ok(StemConv { kernel, inp, out, stride }),
                    _ => Err(format!("'conv1d.{i}.weight' {d:?} at stride {stride} is no stem convolution")),
                }
            })
            .collect()
    }

    fn has(&self, l: usize, field: &str) -> bool {
        self.index.contains_key(format!("blk.{l}.{field}").as_str()) || self.stack(l, field).is_some()
    }

    /// The stacked tensor `field` of block `l` is a part of, and which part.
    fn stack(&self, l: usize, field: &str) -> Option<(usize, usize)> {
        STACKED.iter().find_map(|(whole, parts)| {
            let part = parts.iter().position(|p| *p == field)?;
            let i = *self.index.get(format!("blk.{l}.{whole}").as_str())?;
            self.stacks(l, whole).then_some((i, part))
        })
    }

    /// Whether `whole` of block `l`, which is there, is the stack: a
    /// `DeltaNet` has one projection named like an attention's three.
    fn stacks(&self, l: usize, whole: &str) -> bool {
        let there = |field: &str| self.index.contains_key(format!("blk.{l}.{field}").as_str());
        match whole {
            "attn_qkv.weight" | "attn_qkv.bias" => !there("ssm_a"),
            _ => true,
        }
    }

    /// A layer's experts: their count and width, from a stacked bank or from
    /// one tensor an expert.
    fn experts(&self, l: usize) -> Option<(usize, usize)> {
        // A header leaves out a last size of one.
        if let Some(width) = self.dim(l, "ffn_gate_exps.weight", 1) {
            return Some((self.dim(l, "ffn_gate_exps.weight", 2).unwrap_or(1), width));
        }
        // Gate and up in one bank, gate's units first (Gemma 4's mixture).
        if let Some(units) = self.dim(l, "ffn_gate_up_exps.weight", 1).filter(|u| u.is_multiple_of(2)) {
            return Some((self.dim(l, "ffn_gate_up_exps.weight", 2).unwrap_or(1), units / 2));
        }
        let width = self.dim(l, "ffn_gate_exps.0.weight", 1)?;
        Some(((0..).take_while(|e| self.has(l, &format!("ffn_gate_exps.{e}.weight"))).count(), width))
    }

    /// The units of a layer's experts end to end with a gate: a bank of two
    /// dimensions, where one of more than one expert has three.
    fn end_to_end(&self, l: usize) -> Option<usize> {
        match self.dims(&format!("blk.{l}.ffn_gate_exps.weight"))?.as_slice() {
            &[_, units] => usize::try_from(units).ok(),
            _ => None,
        }
    }

    /// Values a block of `field` of block `l`; 1 when it is not there.
    fn block(&self, f: &GgufFile, l: usize, field: &str) -> usize {
        self.index.get(format!("blk.{l}.{field}").as_str()).map_or(1, |&i| usize::try_from(f.tensors[i].dtype.block_size()).unwrap_or(1).max(1))
    }

    /// The units of a layer's experts without a gate ([`Ungated`]): one
    /// matrix `ffn_up_exps.weight` `[in, units]`, and no gate bank at all.
    fn ungated(&self, l: usize) -> Option<usize> {
        if self.experts(l).is_some() {
            return None;
        }
        match self.dims(&format!("blk.{l}.ffn_up_exps.weight"))?.as_slice() {
            &[_, units] => usize::try_from(units).ok(),
            _ => None,
        }
    }
}

/// `blk.0.attn_norm.weight` → `blk.0.attn_norm.bias`.
#[must_use]
pub fn bias_of(name: &str) -> String {
    format!("{}.bias", name.trim_end_matches(".weight"))
}

/// The field of the norm around a layer's attention over an encoder.
pub const CROSS_NORM: &str = "cross_attn_norm.weight";

fn squeezed(dims: &[u64]) -> Vec<u64> {
    if dims.len() < 3 { dims.to_vec() } else { dims.iter().copied().filter(|&d| d != 1).collect() }
}

/// Where a wanted tensor is in a file: its index there, and its rows when it
/// is part of a stacked one.
pub type Places = HashMap<String, (usize, Option<Range<usize>>)>;

impl Features {
    /// The features of the model a header describes, every tensor and key of
    /// it accounted for.
    ///
    /// # Errors
    /// A model that is not a mixture of experts ([`super::mixture`]), a header
    /// without the sizes a model needs, a layer no mixer or feed-forward block
    /// matches, a tensor or key nothing here takes, or shapes that disagree.
    /// The message names it.
    pub fn of(f: &GgufFile) -> Result<Self, String> {
        Self::read(f, false)
    }

    /// The features of an image tower's layers, patch rows in
    /// ([`crate::vision`] writes the header itself). They have no experts.
    ///
    /// # Errors
    /// As [`Self::of`], and a header that does not say its rows are given.
    pub(crate) fn of_tower(f: &GgufFile) -> Result<Self, String> {
        let x = Self::read(f, true)?;
        if x.given && !x.causal && x.vocab == 0 { Ok(x) } else { Err("only an image tower's layers run without experts".into()) }
    }

    fn read(f: &GgufFile, tower: bool) -> Result<Self, String> {
        let arch = f.architecture().ok_or("the header names no architecture")?;
        let facts = arch::facts(arch);
        if let Some(what) = facts.unsupported {
            return Err(format!("{arch} has {what}, which no block here does"));
        }
        let m = Meta { f, arch };
        m.check()?;
        let blocks = m.need("block_count")?;
        let names = Names::new(f, blocks);
        let given = m.get("rows_given").and_then(GgufValue::as_bool) == Some(true);
        let stem = names.stem(m.sizes("stem.strides").unwrap_or_else(|| facts.stem_strides.to_vec()))?;
        let table = names.dims("token_embd.weight").filter(|d| d.len() == 2);
        let [width, vocab] = match (&table, stem.last()) {
            (Some(t), None) => [t[0], t[1]].map(|d| usize::try_from(d).unwrap_or(usize::MAX)),
            (None, Some(last)) => [last.out, 0],
            (None, None) if given => [m.need("embedding_length")?, 0],
            (None, None) => return Err("no token table 'token_embd.weight'".into()),
            (Some(_), Some(_)) => return Err("a token table and a stem for frames: one input is implemented".into()),
        };
        // Narrower rows come with the matrix that widens them.
        let hidden = names.dims("token_embd_proj.weight").and_then(|d| usize::try_from(*d.get(1)?).ok()).unwrap_or(width);
        if m.size("embedding_length").is_some_and(|h| h != hidden) {
            return Err(format!("the token table's rows are {hidden} wide, the header's embedding_length is not"));
        }
        let used = crate::tokenizer::tokens_with_rows(f)?;
        if used > vocab {
            return Err(format!("the tokenizer's {used} tokens do not fit the table's {vocab} rows"));
        }
        let counted = m.size("nextn_predict_layers").unwrap_or(0);
        let trunk = blocks.checked_sub(counted).filter(|&n| n > 0).ok_or_else(|| format!("{counted} draft layers leave no trunk of {blocks} blocks"))?;
        // Some files keep them beside the trunk and do not count them.
        let drafts = if counted == 0 { (0..).take_while(|d| names.has(blocks + d, "attn_norm.weight")).count() } else { counted };
        // Which of a layer's norms are there says where they stand.
        let post = !names.has(0, "attn_norm.weight") && names.has(0, "attn_output_norm.weight");
        let rms = m.get("attention.layer_norm_rms_epsilon").and_then(GgufValue::as_f32).map(f64::from).or(facts.rms_eps);
        let (norm, eps) = if names.has(0, if post { "attn_output_norm.bias" } else { "attn_norm.bias" }) {
            let eps = m.get("attention.layer_norm_epsilon").and_then(GgufValue::as_f32).map(f64::from).or(facts.layer_eps);
            (NormKind::Layer, eps.ok_or_else(|| format!("the header has no '{arch}.attention.layer_norm_epsilon'"))?)
        } else {
            (NormKind::Rms, rms.ok_or_else(|| format!("the header has no '{arch}.attention.layer_norm_rms_epsilon'"))?)
        };
        let causal = m.get("attention.causal").and_then(GgufValue::as_bool).unwrap_or(facts.causal && stem.is_empty());
        let positions = names.dims("position_embd.weight").filter(|d| d.len() == 2).and_then(|d| usize::try_from(d[1]).ok()).map(|rows| Learned { rows });
        let types = names.dims("token_types.weight").map(|d| d.get(1).and_then(|&n| usize::try_from(n).ok()).unwrap_or(1));
        // `token_embd_norm` norms the rows going in, unless it is the only
        // norm a causal model keeps and stands at its end (below).
        // Attention both ways over rotary positions runs, windowed or full
        // (Gemma's embedding model, nomic-bert): no cache, every row turned
        // at its own position.
        let emb_normed = names.index.contains_key("token_embd_norm.weight") && (positions.is_some() || post || !causal);
        let heads = m.per_layer("attention.head_count", 0).filter(|&h| h > 0).ok_or("the header has no attention.head_count")?;
        let head_dim = m.size("attention.key_length").unwrap_or(hidden / heads);
        if m.size("attention.value_length").is_some_and(|v| v != head_dim) {
            return Err("keys and values of different widths are not implemented".into());
        }
        let pairs = match m.get("rope.pairs").and_then(GgufValue::as_str) {
            Some("halves") => RopePairs::Halves,
            _ => facts.rope_pairs,
        };
        let mut rope = Rotary {
            theta: m.get("rope.freq_base").and_then(GgufValue::as_f32).unwrap_or(facts.theta),
            dim: m.size("rope.dimension_count").unwrap_or(head_dim),
            pairs,
            divide: None,
            stored: names.index.contains_key("rope_freqs.weight"),
            gain: 1.0,
            stretch: None,
            query_temp: None,
        };
        if rope.dim < 2 || rope.dim > head_dim || !rope.dim.is_multiple_of(2) || !(rope.theta.is_finite() && rope.theta > 0.0) {
            return Err(format!("{} rotated dimensions at base {} in heads of {head_dim}", rope.dim, rope.theta));
        }
        let whose = format!("{arch} header");
        let left_out = facts.stretch.filter(|(_, sizes)| m.get("rope.freq_base").is_none() && sizes.contains(&blocks));
        let scaling = crate::attn_config::RopeScaling::from_gguf(f, arch).or_else(|| left_out.map(|(by, _)| crate::attn_config::RopeScaling::linear(by))).unwrap_or_default();
        if let Some((divide, gain, stretch)) = scaling.factors(rope.dim, rope.theta, &whose)? {
            if rope.stored {
                return Err("the header scales the rotary frequencies and 'rope_freqs.weight' does too".into());
            }
            (rope.divide, rope.gain, rope.stretch) = (divide.map(Into::into), gain, stretch.map(Into::into));
        }
        // Temperature tuning: queries scaled by position past the trained
        // context. llama.cpp writes the beta as attention.temperature_scale,
        // a checkpoint's rope_parameters as llama_4_scaling_beta, and some
        // converted files as rope.scaling_beta; the span is the trained
        // context the scaling declares.
        let beta = ["attention.temperature_scale", "rope.scaling.llama_4_scaling_beta", "rope.scaling_beta"].into_iter().find_map(|k| m.get(k).and_then(GgufValue::as_f32).filter(|b| *b != 0.0));
        if let Some(beta) = beta {
            if !(beta.is_finite() && beta > 0.0) {
                return Err(format!("the header scales its queries by a beta of {beta}"));
            }
            if rope.dim != head_dim {
                return Err("queries scaled by position with heads rotated in part is not implemented".into());
            }
            let every = scaling.original_max_position_embeddings.filter(|n| *n > 0).ok_or("the header scales its queries by position and does not say the trained context it steps by")?;
            rope.query_temp = Some(crate::nn::QueryTemp { beta, every });
        }
        let windows = m.windows(&facts)?;
        // Which layers turn, where the header says it outright: a flag a
        // layer, or one flag for all; a step of so many, every so
        // many-th left unturned (0: all turn).
        let turns: Option<Vec<bool>> = match m.get("attention.rope_pattern") {
            Some(v) => Some(match v.as_array() {
                Some(a) => a.iter().map(|v| v.as_bool().or_else(|| uint(v).map(|n| n != 0))).collect::<Option<_>>().ok_or("attention.rope_pattern is no list of flags")?,
                None => vec![v.as_bool().or_else(|| uint(v).map(|n| n != 0)).ok_or("attention.rope_pattern is no flag")?; blocks],
            }),
            None => m.size("attention.no_rope_layer_step").map(|step| (0..blocks).map(|l| step == 0 || (l + 1) % step != 0).collect()),
        };
        if turns.as_ref().is_some_and(|t| t.len() < trunk) {
            return Err(format!("attention.rope_pattern has {} flags for {trunk} layers", turns.as_ref().map_or(0, Vec::len)));
        }
        // A hybrid: some layer sees the last tokens only, so the ones
        // over the whole text are a kind of their own.
        let hybrid = (0..trunk).any(|l| windows.at(l).is_ok_and(|w| w.is_some()));
        // Heads of the layers with a window may have a width of their own.
        let near_dim = m.size("attention.key_length_swa").unwrap_or(head_dim);
        if m.size("attention.value_length_swa").is_some_and(|v| v != near_dim) {
            return Err("keys and values of different widths are not implemented".into());
        }
        if near_dim != head_dim && !windows.local {
            return Err("heads of two widths under one rotation are not implemented".into());
        }
        let mut local = windows.local.then(|| -> Result<Rotary, String> {
            let theta = m.get("rope.freq_base_swa").and_then(GgufValue::as_f32).or(facts.windows.and_then(|w| w.theta)).unwrap_or(rope.theta);
            if !(theta.is_finite() && theta > 0.0) {
                return Err(format!("the header's rope.freq_base_swa is {theta}"));
            }
            let dim = m.size("rope.dimension_count_swa").unwrap_or_else(|| if near_dim == head_dim { rope.dim } else { near_dim });
            Ok(Rotary { theta, dim, divide: None, stored: false, gain: 1.0, stretch: None, ..rope.clone() })
        }).transpose()?;
        if rope.query_temp.is_some() && local.as_ref().is_some_and(|l| l.dim != near_dim) {
            return Err("queries scaled by position with windowed heads rotated in part is not implemented".into());
        }
        let max_positions = m.size("context_length").or(positions.map(|p| p.rows));
        let scale = |k: &str| -> Result<f32, String> {
            // Zero is how a converter writes "none".
            let v = m.get(k).and_then(GgufValue::as_f32).filter(|&v| v != 0.0).unwrap_or(1.0);
            if v.is_finite() && v > 0.0 { Ok(v) } else { Err(format!("the header's {k} is {v}")) }
        };
        #[allow(clippy::cast_precision_loss)]
        let rows = if facts.scaled_rows && m.get("embedding_scale").is_none() { (width as f32).sqrt() } else { scale("embedding_scale")? };
        let cap = |k: &str, or: Option<f32>| -> Result<Option<f32>, String> {
            match m.get(k).and_then(GgufValue::as_f32) {
                Some(v) if v.is_finite() && v > 0.0 => Ok(Some(v)),
                Some(v) if v != 0.0 => Err(format!("the header's {k} is {v}")),
                Some(_) => Ok(None),
                None => Ok(or),
            }
        };
        let caps = Caps { scores: cap("attn_logit_softcapping", facts.caps[0])?, logits: cap("final_logit_softcapping", facts.caps[1])? };
        let scales = Scales { table: rows, part: scale("residual_scale")?, logits: if facts.logits_scaled { 1.0 / scale("logit_scale")? } else { scale("logit_scale")? } };
        #[allow(clippy::cast_precision_loss)]
        let score = if m.get("attention.scale").and_then(GgufValue::as_f32).is_some_and(|s| s != 0.0) {
            Some(scale("attention.scale")?)
        } else if facts.plain_scores {
            Some(1.0)
        } else if facts.scores_by_share == Some(trunk) {
            Some((heads as f32 / hidden as f32).sqrt())
        } else {
            None
        };
        if let Some(s) = score {
            // Scores of `s q.k` instead of `q.k / sqrt(d)`: a factor on both
            // rotated vectors, when all of each is rotated.
            for (r, d) in std::iter::once((&mut rope, head_dim)).chain(local.iter_mut().map(|r| (r, near_dim))) {
                if r.dim != d {
                    return Err("attention.scale with heads rotated in part is not implemented".into());
                }
                #[allow(clippy::cast_precision_loss)]
                let by = s * (d as f32).sqrt();
                r.gain *= by.sqrt();
            }
        }
        let there = if facts.shares_layers { (0..trunk).take_while(|l| names.names.iter().any(|n| field(n).is_some_and(|(i, _)| i == *l))).count().max(1) } else { trunk };
        if !trunk.is_multiple_of(there) || (there < trunk && drafts > 0) {
            return Err(format!("{trunk} layers over the weights of {there}"));
        }
        let (passes, trunk) = (trunk / there, there);
        let own = trunk.checked_sub(m.size("attention.shared_kv_layers").unwrap_or(0)).filter(|&n| n > 0).ok_or("no layer makes the keys and values the others share")?;
        let look = Look { m: &m, names: &names, hidden, heads, head_dim, near_dim, own, trunk, tower, facts, windows, turns, hybrid };
        let layers = (0..trunk).map(|l| look.layer(l)).collect::<Result<Vec<_>, _>>()?;
        let draft = (drafts > 0).then(|| look.layer(trunk)).transpose()?;
        if passes > 1 && layers.iter().any(|l| matches!(l.ffn, FeedForward::Routed { by: Chosen::Block { .. }, .. })) {
            return Err("layers that run more than once and share a choice of experts are not implemented".into());
        }
        let delta = layers.iter().chain(&draft).any(|l| l.mixer == Mixer::DeltaNet).then(|| look.delta(eps, facts.delta_gate)).transpose()?;
        let mut expert_widths = layers.iter().chain(&draft).enumerate().map(|(l, layer)| look.widths(l, layer.ffn)).collect::<Result<Vec<_>, _>>().map_err(|e| format!("{}: {e}", super::mixture::named(f)))?;
        if expert_widths.iter().all(Vec::is_empty) {
            expert_widths.clear();
        }
        let down_blocks = (0..expert_widths.len()).map(|l| ["exps", "shexp"].map(|p| if expert_widths[l].is_empty() { 1 } else { names.block(f, l, &format!("ffn_down_{p}.weight")) })).collect();
        let streams = names.has(0, "hc_attn_norm.weight").then(|| look.streams()).transpose()?;
        let altup = names.has(0, "altup_router.weight").then(|| look.altup()).transpose()?;
        if altup.is_some() && (streams.is_some() || drafts > 0 || passes > 1 || post || positions.is_some() || width != hidden || layers.iter().any(|l| l.cross.is_some() || l.ngram.is_some() || l.after || l.beside)) {
            return Err("alternating updates beside residual streams, draft layers, repeated layers, learned positions, narrow rows, cross-attention, n-gram rows, norms on the parts' outputs or attention beside the feed-forward part are not implemented".into());
        }
        // The sparsity shaped the dense feed-forward part a converted
        // model's experts were trained from; a file that still asks for
        // it at run time has a gate no expert here sparsifies.
        let sparse = match m.get("activation_sparsity_scale") {
            Some(v) => v.as_array().map_or_else(|| v.as_f32().into_iter().collect::<Vec<_>>(), |a| a.iter().filter_map(GgufValue::as_f32).collect()),
            None => Vec::new(),
        };
        if sparse.iter().any(|&v| v > 0.0) {
            return Err("activation_sparsity_scale above zero: the sparse gate of the dense part is not run here; convert the model first".into());
        }
        // Without learned positions to norm, some call the final norm the
        // table's.
        let odd = positions.is_none() && !emb_normed && names.index.contains_key("token_embd_norm.weight");
        let out_norm = (!post).then_some(if odd { "token_embd_norm.weight" } else { "output_norm.weight" });
        // Ranked by rows of their own (llama.cpp's pooling type 4): no head.
        let output = if m.get("pooling_type").and_then(uint) == Some(4) {
            Output::Hidden
        } else if names.index.contains_key("output.weight") {
            Output::Head
        } else if causal {
            Output::Tied
        } else {
            Output::Hidden
        };
        let layer_rows = if names.has(0, "inp_gate.weight") {
            let width = m.need("embedding_length_per_layer_input")?;
            if width == 0 || streams.is_some() || drafts > 0 || passes > 1 || post {
                return Err("rows for every layer beside residual streams, draft layers or layers that repeat are not implemented".into());
            }
            Some(LayerRows { width, act: facts.gate })
        } else {
            None
        };
        let windowed = layers.iter().chain(&draft).any(|l| matches!(l.mixer, Mixer::Attention(a) if a.window.is_some() || a.local));
        let mut out = Self {
            hidden,
            vocab,
            table: width,
            stem,
            norm,
            eps,
            post,
            causal,
            positions,
            types,
            emb_normed,
            given,
            rope,
            local,
            scales,
            caps,
            layers,
            passes,
            draft,
            drafts,
            streams,
            altup,
            layer_rows,
            delta,
            output,
            out_norm,
            folded: None,
            // One without a row is never picked.
            eos: stops(f, &m).into_iter().filter(|&e| table.is_none() || usize::try_from(e).is_ok_and(|e| e < vocab)).collect(),
            max_positions,
            expert_widths,
            down_blocks,
        };
        if !tower {
            super::mixture::check(&out, f)?;
        }
        if out.scales != Scales::NONE && (out.streams.is_some() || out.draft.is_some()) {
            return Err(format!("{:?} beside residual streams or a draft layer is not implemented", out.scales));
        }
        if post && (out.streams.is_some() || out.draft.is_some() || out.scales != Scales::NONE) {
            return Err("norms after each part beside residual streams, a draft layer or scaled parts are not implemented".into());
        }
        if !out.rope().is_plain() && out.blocks().any(|(_, l)| matches!(l.mixer, Mixer::Attention(Attention { indexer: Some(_), .. }))) {
            return Err("scaled rotary frequencies under a sparse indexer are not implemented".into());
        }
        if out.blocks().any(|(_, l)| matches!(l.mixer, Mixer::Attention(a) if a.window.is_some() && a.indexer.is_some())) {
            return Err("attention windows under a sparse indexer are not implemented".into());
        }
        if windowed && (out.positions.is_some() || out.given) {
            return Err("attention windows without rotary attention are not implemented".into());
        }
        if out.blocks().any(|(_, l)| l.twice) && (out.streams.is_some() || out.scales.part.to_bits() != 1f32.to_bits()) {
            return Err("parts normed twice beside residual streams or scaled parts are not implemented".into());
        }
        if out.blocks().any(|(_, l)| l.beside && l.cross.is_some()) || out.blocks().any(|(_, l)| l.beside) && (out.streams.is_some() || out.post || out.draft.is_some() || out.layer_rows.is_some()) {
            return Err("attention beside the feed-forward part beside residual streams, norms after each part or a draft layer is not implemented".into());
        }
        // The header may say the parts run beside each other; the tensors
        // (one norm, no second) are what is run, so the two must agree.
        if let Some(said) = m.get("use_parallel_residual").and_then(|v| v.as_bool().or_else(|| uint(v).map(|n| n != 0)))
            && said != out.blocks().any(|(_, l)| l.beside)
        {
            return Err(format!("the header's use_parallel_residual is {said}, and the layers' norms say otherwise"));
        }
        out.folded = out.folds(f)?;
        out.places(f)?;
        // The draft graph's forward transforms no input: with weights of its
        // layer in a rotated basis there is no draft head.
        if out.folded.is_some() && HadamardSpec::from_gguf(f)?.is_some_and(|s| s.weights.iter().any(|n| field(n).is_some_and(|(l, _)| l >= trunk))) {
            out.draft = None;
        }
        Ok(out)
    }

    /// The rotation of every attention, as the header has it.
    #[must_use]
    pub fn rope(&self) -> Rope {
        self.rope.rope()
    }

    /// The rotation of the layers with a window.
    #[must_use]
    pub fn local(&self) -> Rope {
        self.local.as_ref().unwrap_or(&self.rope).rope()
    }

    /// The same model up to its final norm.
    #[must_use]
    pub fn headless(self) -> Self {
        Self { output: Output::Hidden, draft: None, ..self }
    }

    /// Trunk layers, then the draft layer.
    pub fn blocks(&self) -> impl Iterator<Item = (usize, &Layer)> {
        self.layers.iter().chain(&self.draft).enumerate()
    }

    /// Every tensor of the model but those of draft layers past the first.
    #[must_use]
    pub fn tensors(&self) -> Vec<Want> {
        let mut out = Vec::new();
        let mut want = |name: String, kind: Kind, dims: &[usize]| out.push(Want { name, kind, dims: dims.iter().map(|&d| d as u64).collect() });
        let (e, wide) = (self.hidden, self.hidden * self.streams.map_or(1, |s| s.count));
        let row = self.table;
        if self.vocab > 0 {
            want("token_embd.weight".into(), Kind::Table, &[row, self.vocab]);
        }
        for (i, c) in self.stem.iter().enumerate() {
            want(format!("conv1d.{i}.weight"), Kind::Vector, &[c.kernel, c.inp, c.out]);
            want(format!("conv1d.{i}.bias"), Kind::Vector, &[c.out]);
        }
        if row != e {
            want("token_embd_proj.weight".into(), Kind::Matrix, &[row, e]);
            want("token_embd_proj.bias".into(), Kind::Vector, &[e]);
        }
        let norm_of = |want: &mut dyn FnMut(String, Kind, &[usize]), name: &str, e: usize| {
            want(name.into(), Kind::Vector, &[e]);
            if self.norm == NormKind::Layer {
                want(bias_of(name), Kind::Vector, &[e]);
            }
        };
        let norm = |want: &mut dyn FnMut(String, Kind, &[usize]), name: &str| norm_of(want, name, e);
        if let Some(p) = self.positions {
            want("position_embd.weight".into(), Kind::Vector, &[row, p.rows]);
        }
        if let Some(n) = self.types {
            want("token_types.weight".into(), Kind::Vector, &[row, n]);
        }
        if self.emb_normed {
            norm_of(&mut want, "token_embd_norm.weight", row);
        }
        if let Some(r) = self.layer_rows {
            let all = r.width * self.layers.len();
            want(PLE_TABLE_TENSOR.into(), Kind::Table, &[all, self.vocab]);
            want("per_layer_model_proj.weight".into(), Kind::Matrix, &[e, all]);
            want("per_layer_proj_norm.weight".into(), Kind::Vector, &[r.width]);
        }
        if let Some(a) = self.altup {
            // One projection a stream past the first, stacked.
            want("altup_proj.weight".into(), Kind::Vector, &[e, e, a.inputs - 1]);
            want("altup_unembd_proj.weight".into(), Kind::Vector, &[e, e, a.inputs - 1]);
        }
        if self.output == Output::Head {
            want("output.weight".into(), Kind::Matrix, &[e, self.vocab]);
        }
        let mixer = |want: &mut dyn FnMut(String, Kind, &[usize]), prefix: &str, inject: bool| {
            let s = self.streams.expect("a mixer of streams");
            want(format!("{prefix}_norm.weight"), Kind::Vector, &[wide]);
            want(format!("{prefix}_down.weight"), Kind::Matrix, &[wide, s.rank]);
            want(format!("{prefix}_up.weight"), Kind::Matrix, &[s.rank, wide]);
            if inject {
                want(format!("{prefix}_inject.weight"), Kind::Matrix, &[wide, s.count]);
            }
        };
        if self.rope.stored {
            want("rope_freqs.weight".into(), Kind::Vector, &[self.rope.dim / 2]);
        }
        match self.streams {
            Some(_) => mixer(&mut want, "output_hc", false),
            None => {
                if let Some(n) = self.out_norm {
                    norm(&mut want, n);
                }
            }
        }
        for (l, layer) in self.blocks() {
            if self.streams.is_none() {
                for n in [Some(layer.attn_norm), (!layer.beside).then_some(layer.ffn_norm), layer.cross.map(|_| CROSS_NORM)].into_iter().flatten() {
                    norm(&mut want, &format!("blk.{l}.{n}"));
                }
                for n in SECOND_NORMS.iter().filter(|_| layer.twice) {
                    norm(&mut want, &format!("blk.{l}.{n}"));
                }
            }
            let mut t = |field: &str, kind: Kind, dims: &[usize]| want(format!("blk.{l}.{field}"), kind, dims);
            use Kind::{Matrix, Vector};
            if let Some(HeadShape { num_heads, num_kv_heads, head_dim }) = layer.cross.map(|c| c.shape) {
                let c = layer.cross.expect("just read");
                let (q, kv) = (num_heads * head_dim, num_kv_heads * head_dim);
                for (n, dims, bias) in [("q", [e, q], c.bias), ("k", [e, kv], c.k_bias), ("v", [e, kv], c.bias), ("output", [q, e], c.out_bias)] {
                    t(&format!("cross_attn_{n}.weight"), Matrix, &dims);
                    if bias {
                        t(&format!("cross_attn_{n}.bias"), Vector, &dims[1..]);
                    }
                }
            }
            match layer.mixer {
                Mixer::Attention(a) => {
                    let HeadShape { num_heads, num_kv_heads, head_dim } = a.shape;
                    let (q, kv) = (num_heads * head_dim, num_kv_heads * head_dim);
                    let q_out = if a.output_gate { 2 * q } else { q };
                    for (n, out) in [("q", q_out), ("k", kv), ("v", kv)].into_iter().take(if a.lender.is_some() { 1 } else { 3 }) {
                        t(&format!("attn_{n}.weight"), Matrix, &[e, out]);
                        if if n == "k" { a.k_bias } else { a.bias } {
                            t(&format!("attn_{n}.bias"), Vector, &[out]);
                        }
                    }
                    t("attn_output.weight", Matrix, &[q, e]);
                    if a.out_bias {
                        t("attn_output.bias", Vector, &[e]);
                    }
                    if let Some(n) = a.qk_norm {
                        let [q, k] = if n == QkNorm::Head { [head_dim; 2] } else { [q, kv] };
                        t("attn_q_norm.weight", Vector, &[q]);
                        if a.lender.is_none() {
                            t("attn_k_norm.weight", Vector, &[k]);
                        }
                    }
                    if let Some(i) = a.indexer {
                        t("indexer.q_proj.weight", Matrix, &[e, i.heads * i.dim]);
                        t("indexer.k_proj.weight", Matrix, &[e, i.dim]);
                        t("indexer.q_norm.weight", Vector, &[i.dim]);
                        t("indexer.k_norm.weight", Vector, &[i.dim]);
                    }
                }
                Mixer::ShortConv { kernel } => {
                    t("shortconv.in_proj.weight", Matrix, &[e, 3 * e]);
                    t("shortconv.out_proj.weight", Matrix, &[e, e]);
                    t("shortconv.conv.weight", Vector, &[kernel, e]);
                }
                Mixer::DeltaNet => {
                    let d = self.delta.expect("a DeltaNet layer has a shape");
                    t("attn_qkv.weight", Matrix, &[e, d.conv_dim()]);
                    t("attn_gate.weight", Matrix, &[e, d.d_inner]);
                    t("ssm_beta.weight", Matrix, &[e, d.n_v_heads]);
                    t("ssm_alpha.weight", Matrix, &[e, d.n_v_heads]);
                    t("ssm_out.weight", Matrix, &[d.d_inner, e]);
                    t("ssm_dt.bias", Vector, &[d.n_v_heads]);
                    t("ssm_a", Vector, &[d.n_v_heads]);
                    t("ssm_norm.weight", Vector, &[d.d_state]);
                    t("ssm_conv1d.weight", Vector, &[d.conv_kernel, d.conv_dim()]);
                }
            }
            if layer.scaled {
                t("layer_output_scale.weight", Vector, &[1]);
            }
            if let Some(r) = self.layer_rows {
                t("inp_gate.weight", Matrix, &[e, r.width]);
                t("proj.weight", Matrix, &[r.width, e]);
                t("post_norm.weight", Vector, &[e]);
            }
            if let Some(a) = self.altup {
                t("altup_router.weight", Matrix, &[e, a.inputs]);
                t("altup_router_norm.weight", Vector, &[e]);
                t("altup_predict_coef.weight", Matrix, &[a.inputs, a.inputs * a.inputs]);
                t("altup_correct_coef.weight", Matrix, &[a.inputs, a.inputs]);
                t("altup_correct_scale.weight", Vector, &[e]);
                t("laurel_l.weight", Matrix, &[e, a.laurel_rank]);
                t("laurel_r.weight", Matrix, &[a.laurel_rank, e]);
                t("laurel_post_norm.weight", Vector, &[e]);
            }
            let ffn = |t: &mut dyn FnMut(&str, Kind, &[usize]), suffix: &str, width: usize, wide: usize| {
                t(&format!("ffn_gate{suffix}.weight"), Matrix, &[e, width]);
                t(&format!("ffn_up{suffix}.weight"), Matrix, &[e, width]);
                t(&format!("ffn_down{suffix}.weight"), Matrix, &[wide, e]);
            };
            match layer.ffn {
                FeedForward::Unrouted { width } => ffn(&mut t, "", width, width),
                FeedForward::Tower { width, bias, .. } => {
                    for (n, dims) in [("up", [e, width]), ("down", [width, e])] {
                        t(&format!("ffn_{n}.weight"), Matrix, &dims);
                        if bias {
                            t(&format!("ffn_{n}.bias"), Vector, &dims[1..]);
                        }
                    }
                }
                FeedForward::Routed { width, experts, shared, by, ungated, beside, .. } => {
                    if let Chosen::Router(route) = by {
                        t("ffn_gate_inp.weight", Matrix, &[e, experts]);
                        if ungated.is_some_and(|u| u.router_bias) {
                            t("ffn_gate_inp.bias", Vector, &[experts]);
                        }
                        if route.biased {
                            t("exp_probs_b.bias", Vector, &[experts]);
                        }
                        if route.scaled {
                            t("ffn_gate_inp.scale", Vector, &[e]);
                            t("ffn_down_exps.scale", Vector, &[experts]);
                        }
                    }
                    let packed = self.expert_widths.get(l).filter(|w| !w.is_empty());
                    // The columns of their down matrix, each expert's whole blocks.
                    let wide = packed.map_or(width, |w| w.iter().map(|w| w.next_multiple_of(self.down_block(l)[0])).sum());
                    if let Some(u) = ungated {
                        // Every unit of the layer, expert after expert.
                        t("ffn_up_exps.weight", Matrix, &[e, width]);
                        if u.up_bias {
                            t("ffn_up_exps.bias", Vector, &[width]);
                        }
                        t("ffn_down_exps.weight", Matrix, &[wide, e]);
                        if u.down_bias {
                            t("ffn_down.bias", Vector, &[e]);
                        }
                        if let Some(s) = shared {
                            t("ffn_up_shexp.weight", Matrix, &[e, s.width]);
                            if u.shared_bias {
                                t("ffn_up_shexp.bias", Vector, &[s.width]);
                            }
                            t("ffn_down_shexp.weight", Matrix, &[self.shared_down(l, s), e]);
                        }
                    } else if packed.is_some() {
                        t("ffn_gate_exps.weight", Matrix, &[e, width]);
                        t("ffn_up_exps.weight", Matrix, &[e, width]);
                        t("ffn_down_exps.weight", Matrix, &[wide, e]);
                    } else if beside.is_some() {
                        t("ffn_gate_up_exps.weight", Kind::Bank, &[e, 2 * width, experts]);
                        t("ffn_down_exps.weight", Kind::Bank, &[width, e, experts]);
                    } else {
                        t("ffn_gate_exps.weight", Kind::Bank, &[e, width, experts]);
                        t("ffn_up_exps.weight", Kind::Bank, &[e, width, experts]);
                        t("ffn_down_exps.weight", Kind::Bank, &[width, e, experts]);
                    }
                    if let Some(dense) = beside {
                        ffn(&mut t, "", dense, dense);
                        for n in ["pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight"] {
                            t(n, Vector, &[e]);
                        }
                    }
                    if let Some(s) = shared.filter(|_| ungated.is_none()) {
                        ffn(&mut t, "_shexp", s.width, self.shared_down(l, s));
                        if s.gated {
                            t("ffn_gate_inp_shexp.weight", Vector, &[e]);
                        }
                    }
                }
            }
            if let Some(n) = layer.ngram {
                t("ple_key.weight", Matrix, &[n.width, wide]);
                t("ple_value.weight", Matrix, &[n.width, e]);
                t("ple_conv1d.weight", Vector, &[n.kernel, wide]);
                for n in ["key", "query", "conv"] {
                    t(&format!("ple_norm_{n}.weight"), Vector, &[wide]);
                }
            }
            let draft = l >= self.layers.len();
            if draft {
                t("nextn.eh_proj.weight", Matrix, &[2 * e, e]);
                t("nextn.enorm.weight", Vector, &[e]);
                t("nextn.hnorm.weight", Vector, &[wide]);
                if self.streams.is_none() {
                    t("nextn.shared_head_norm.weight", Vector, &[e]);
                }
            }
            if self.streams.is_some() {
                for side in ["attn", "ffn"] {
                    mixer(&mut want, &format!("blk.{l}.hc_{side}"), true);
                }
                if draft {
                    mixer(&mut want, &format!("blk.{l}.nextn.hc_head"), false);
                }
            }
        }
        if self.layers.iter().any(|l| l.ngram.is_some()) {
            out.push(Want { name: PLE_TABLE_TENSOR.into(), kind: Kind::Rows, dims: Vec::new() });
        }
        out
    }

    /// What block `l`'s down matrices round widths up to
    /// ([`Self::down_blocks`]).
    #[must_use]
    pub fn down_block(&self, l: usize) -> [usize; 2] {
        self.down_blocks.get(l).copied().unwrap_or([1, 1])
    }

    /// Columns the down matrix of block `l`'s always-on part of `width` units
    /// has.
    #[must_use]
    pub fn shared_columns(&self, l: usize, width: usize) -> usize {
        width.next_multiple_of(self.down_block(l)[1])
    }

    /// Columns block `l`'s always-on down matrix has: each of its experts'
    /// units rounded up to whole blocks, expert after expert, as the routed
    /// ones lie.
    #[must_use]
    pub fn shared_down(&self, l: usize, s: SharedExpert) -> usize {
        s.count * self.shared_columns(l, s.each())
    }

    /// Where every tensor of the model is in `f`, nothing left over.
    ///
    /// # Errors
    /// A tensor that is missing, of another shape, or not the model's.
    pub fn places(&self, f: &GgufFile) -> Result<Places, String> {
        let names = Names::new(f, self.layers.len() + if self.counts_drafts(f) { self.drafts } else { 0 });
        let mut out = Places::new();
        let mut taken: HashSet<usize> = HashSet::new();
        // Rows of each stacked tensor its parts so far account for.
        let mut stacked: BTreeMap<usize, u64> = BTreeMap::new();
        for w in self.tensors() {
            let part = field(&w.name).and_then(|(l, field)| names.stack(l, field));
            if let Some(&i) = names.index.get(w.name.as_str()).filter(|_| part.is_none()) {
                let have = squeezed(&f.tensors[i].dims);
                let elements = |d: &[u64]| d.iter().product::<u64>();
                // A vector's only fact is its length (`[hidden, 1]`, a kernel,
                // a table of one row).
                let same = match w.kind {
                    Kind::Rows => true,
                    Kind::Vector if w.dims.iter().skip(1).all(|&d| d == 1) => elements(&have) == w.dims[0],
                    _ => have == w.dims,
                };
                if !same {
                    return Err(format!("{}: '{}' is {have:?}, the model's other tensors want {:?}", super::mixture::named(f), w.name, w.dims));
                }
                taken.insert(i);
                out.insert(w.name, (i, None));
                continue;
            }
            if let Some((i, _)) = part {
                // A bias has a value a row.
                let have = &f.tensors[i].dims;
                let flat = w.dims.len() == 1;
                let rows = w.dims[usize::from(!flat)];
                let end = stacked.entry(i).or_default();
                let start = *end;
                *end += rows;
                if have.len() != w.dims.len() || (!flat && have[0] != w.dims[0]) || have[usize::from(!flat)] < *end {
                    return Err(format!("'{}' is {have:?}, its part '{}' is {:?}", f.tensors[i].name, w.name, w.dims));
                }
                taken.insert(i);
                let at = |v: u64| usize::try_from(v).map_err(|e| e.to_string());
                out.insert(w.name, (i, Some(at(start)?..at(start + rows)?)));
                continue;
            }
            // A bank whose experts are tensors of their own.
            if w.kind == Kind::Bank {
                let prefix = w.name.trim_end_matches("weight");
                let n = w.dims[2];
                let each = |e: u64| names.index.get(format!("{prefix}{e}.weight").as_str()).copied().filter(|&i| f.tensors[i].dims == w.dims[..2]);
                let all: Option<Vec<usize>> = (0..n).map(each).collect();
                if let Some(all) = all.filter(|a| !a.is_empty()) {
                    out.insert(w.name, (all[0], None));
                    taken.extend(all);
                    continue;
                }
            }
            return Err(format!("the file has no '{}' ({:?})", w.name, w.dims));
        }
        for (i, rows) in stacked {
            let have = f.tensors[i].dims.last().copied().unwrap_or(0);
            if have != rows {
                return Err(format!("'{}' has {have} rows, its parts {rows}", f.tensors[i].name));
            }
        }
        // Draft layers past the first repeat its fields and are not run.
        let trunk = self.layers.len();
        let spare: HashSet<&str> = taken.iter().filter_map(|&i| field(&names.names[i])).filter(|(l, _)| *l == trunk).map(|(_, f)| f).collect();
        let unknown = names.names.iter().enumerate().find(|(i, name)| {
            !taken.contains(i)
                && !IMAGE.iter().any(|p| name.starts_with(p))
                // Trained with, and then read from another layer.
                && !field(name).is_some_and(|(l, field)| {
                    ["attn_k.weight", "attn_v.weight", "attn_k_norm.weight"].contains(&field)
                        && self.layers.get(l).is_some_and(|x| matches!(x.mixer, Mixer::Attention(Attention { lender: Some(_), .. })))
                })
                && !field(name).is_some_and(|(l, field)| l > trunk && l < trunk + self.drafts && spare.contains(field))
                    // Who asks for no head reads the ranking rows, if any.
                    && !(self.output == Output::Hidden && ["output.weight", "cls.output.weight", "cls.output.bias"].contains(&name.as_ref()))
                && !(self.draft.is_none() && field(name).is_some_and(|(l, _)| l >= trunk && l < trunk + self.drafts))
        });
        match unknown {
            Some((i, _)) => Err(format!("no block takes the tensor '{}' {:?}", f.tensors[i].name, f.tensors[i].dims)),
            None => Ok(out),
        }
    }

    /// Whether `f`'s block count has the draft layers in it.
    fn counts_drafts(&self, f: &GgufFile) -> bool {
        f.architecture().and_then(|a| f.get(&format!("{a}.nextn_predict_layers"))).and_then(uint).is_some_and(|n| n > 0)
    }

    /// The rotated-basis contract of the header, resolved onto this model.
    fn folds(&self, f: &GgufFile) -> Result<Option<Folded>, String> {
        let Some(spec) = HadamardSpec::from_gguf(f)? else { return Ok(None) };
        let width = |name: &str| -> Result<(), String> {
            let w = f.tensor(name).and_then(|t| t.dims.first().copied()).and_then(|w| usize::try_from(w).ok());
            let w = w.ok_or_else(|| format!("prism.hadamard folds '{name}', which the file does not carry"))?;
            if !w.is_multiple_of(spec.block) {
                return Err(format!("prism.hadamard block {} does not divide the input width {w} of '{name}'", spec.block));
            }
            spec.signs_for(w).map(|_| ())
        };
        let mut layers = vec![LayerFolds::default(); self.layers.len()];
        let mut head = false;
        for name in &spec.weights {
            width(name)?;
            if name == "output.weight" {
                head = true;
                continue;
            }
            let elsewhere = || format!("prism.hadamard folds '{name}', which is not on a path this forward transforms");
            let (l, field) = field(name).ok_or_else(elsewhere)?;
            // A draft layer's: that layer is not built (see `of`).
            let Some(layer) = self.layers.get(l) else { continue };
            let fold = match (field, layer.mixer, layer.ffn) {
                ("attn_q.weight", Mixer::Attention(_), _) => Fold::Q,
                ("attn_k.weight", Mixer::Attention(_), _) => Fold::K,
                ("attn_v.weight", Mixer::Attention(_), _) => Fold::V,
                ("attn_output.weight", Mixer::Attention(_), _) => Fold::O,
                ("attn_qkv.weight", Mixer::DeltaNet, _) => Fold::Qkv,
                ("attn_gate.weight", Mixer::DeltaNet, _) => Fold::Z,
                ("ssm_out.weight", Mixer::DeltaNet, _) => Fold::Out,
                // The whole model is refused for this layer.
                ("ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight", _, FeedForward::Unrouted { .. }) => continue,
                _ => return Err(elsewhere()),
            };
            layers[l].insert(fold);
        }
        let mut table = false;
        for name in &spec.inverses {
            if name != "token_embd.weight" {
                return Err(format!("prism.hadamard names '{name}' as a rotated lookup table; token_embd.weight is the only one this forward restores"));
            }
            width(name)?;
            table = true;
        }
        // A tied head multiplies by the rotated table itself, so its input
        // takes the forward transform: E'·(R h) = (R E)·(R h) = E·h.
        head |= table && self.output == Output::Tied;
        let runtime = HadamardRuntime::new(spec);
        Ok(Some(Folded { rot: Rot(Arc::new(move |d: &burn::tensor::Device| runtime.on(d))), layers, head, table }))
    }
}

/// What ends a turn or a text in the vocabularies that mark it. A header names
/// one id, and chat models end their turns with another one often enough.
const ENDS: [&str; 9] =
    ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|endoftext|>", "<end_of_turn>", "<turn|>", "<|tool_response>", "<eos>"];

/// The token ids that end an answer: the tokenizer's, the tokens named in
/// [`ENDS`] that no text turns into, and the one an n-gram history starts over
/// at.
fn stops(f: &GgufFile, m: &Meta<'_>) -> Vec<u32> {
    let id = |v: &GgufValue| uint(v).and_then(|v| u32::try_from(v).ok());
    let mut out: Vec<u32> = match f.get("tokenizer.ggml.eos_token_id") {
        Some(v) => v.as_array().map_or_else(|| id(v).into_iter().collect(), |a| a.iter().filter_map(id).collect()),
        None => Vec::new(),
    };
    let list = |k: &str| f.get(k).and_then(GgufValue::as_array).unwrap_or(&[]);
    // Control (3) and user-defined (4) tokens are never pieces of a text. Files
    // mark some of these as plain (1): that is text, unless the file lists its
    // merges and none makes it.
    let merges = list("tokenizer.ggml.merges");
    let made = |t: &str| merges.is_empty() || merges.iter().filter_map(GgufValue::as_str).any(|m| m.len() == t.len() + 1 && m.replacen(' ', "", 1) == t);
    for (i, (t, kind)) in list("tokenizer.ggml.tokens").iter().zip(list("tokenizer.ggml.token_type")).enumerate() {
        let ends = |t: &str| ENDS.contains(&t) && (matches!(uint(kind), Some(3 | 4)) || uint(kind) == Some(1) && !made(t));
        if t.as_str().is_some_and(ends) {
            out.extend(u32::try_from(i).ok().filter(|e| !out.contains(e)));
        }
    }
    out.extend(m.get("ple.eos_token_id").and_then(id).filter(|e| !out.contains(e)));
    out
}

/// What a layer's kind is decided from.
/// The key that says how wide the experts are where they lie end to end.
const WIDTHS: &str = "expert_feed_forward_lengths";
/// `true`: a router only chooses, and each expert it chose is added with
/// weight one, as the parts of a split layer are. Without it experts with a
/// gate are weighed by their scores, those that have none never are.
const SELECTION_ONLY: &str = "expert_selection_only";

struct Look<'a> {
    m: &'a Meta<'a>,
    names: &'a Names<'a>,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    /// Of the layers with a window.
    near_dim: usize,
    /// The first so many layers of the trunk make keys and values; the ones
    /// behind read those of the last of them with the same reach.
    own: usize,
    trunk: usize,
    /// Read as an image tower's.
    tower: bool,
    facts: arch::Facts,
    windows: Windows,
    /// Which layers turn, where the header says; `None`: the family's
    /// rule ([`arch::NoRope`]).
    turns: Option<Vec<bool>>,
    /// Some layer sees the last tokens only.
    hybrid: bool,
}

impl Look<'_> {
    /// Who chooses the experts of layer `l`: `expert_route_block` says how
    /// many layers in a row run one choice, that of the first of them.
    fn chosen(&self, l: usize, route: Route) -> Result<Chosen, String> {
        const KEY: &str = "expert_route_block";
        let block = match self.m.get(KEY) {
            None => 1,
            Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0).ok_or_else(|| format!("{KEY} {v:?} is no number of layers"))?,
        };
        let leader = l - l % block;
        // The first layer's router is wanted like any other tensor.
        if leader == l {
            return Ok(Chosen::Router(route));
        }
        if self.names.has(l, "ffn_gate_inp.weight") {
            return Err(format!("blk.{l} has a router of its own, but {KEY} {block} says it runs what blk.{leader} chose"));
        }
        if l >= self.trunk && leader < self.trunk {
            return Err(format!("{KEY} {block}: blk.{l} is a draft layer, which runs without blk.{leader} of the trunk, whose choice it would need"));
        }
        Ok(Chosen::Block { leader })
    }

    fn layer(&self, l: usize) -> Result<Layer, String> {
        let has = |field: &str| self.names.has(l, field);
        let kinds = [has("attn_q.weight"), has("shortconv.conv.weight"), has("ssm_a")];
        let mixer = match kinds {
            [true, false, false] => Mixer::Attention(self.attention(l, "attn")?),
            [false, true, false] => {
                let kernel = self.names.dim(l, "shortconv.conv.weight", 0).unwrap_or(0);
                if kernel < 2 || self.m.size("shortconv.l_cache").is_some_and(|k| k != kernel) {
                    return Err(format!("blk.{l}'s short conv has {kernel} taps"));
                }
                Mixer::ShortConv { kernel }
            }
            [false, false, true] => Mixer::DeltaNet,
            [false, false, false] => return Err(format!("blk.{l} has no token mixer any block here is ({})", self.fields(l))),
            _ => return Err(format!("blk.{l} has more than one token mixer ({})", self.fields(l))),
        };
        let says = self.m.get("feed_forward.activation").map(|v| v.as_str().ok_or_else(|| format!("feed_forward.activation {v:?} names no activation"))).transpose()?;
        let width = self.names.dim(l, "ffn_down.weight", 0).unwrap_or(0);
        let ungated = self.names.ungated(l);
        // Without a gate, or end to end, the router (or the header) says how
        // many experts.
        let count = || self.names.dim(l, "ffn_gate_inp.weight", 1).or_else(|| self.m.size("expert_count"));
        let routed = match self.end_to_end(l).or(ungated) {
            Some(units) => count().map(|experts| (experts, units)),
            None => self.names.experts(l),
        };
        // A dense part beside routed experts is Gemma 4's mixture, known by
        // the norms and scales only it has; without them it is refused.
        let beside = match (has("ffn_gate.weight"), routed) {
            (true, Some(_)) => {
                let missing: Vec<&str> = ["pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight", "ffn_gate_inp.scale", "ffn_down_exps.scale"].into_iter().filter(|n| !has(n)).collect();
                if !missing.is_empty() {
                    return Err(format!("blk.{l} has a dense part beside its routed experts without {}: not a mixture this loader knows", missing.join(", ")));
                }
                Some(width)
            }
            _ => None,
        };
        let ffn = match (has("ffn_gate.weight") && beside.is_none(), routed) {
            (true, Some(_)) => return Err(format!("blk.{l} has a dense part beside its routed experts, which is not implemented")),
            (true, None) => FeedForward::Unrouted { width },
            (false, None) if has("ffn_up.weight") && has("ffn_down.weight") => {
                // Without a tower it is refused whatever its activation is.
                let act = says.map_or_else(|| self.facts.activation.or((!self.tower).then_some(Activation::Gelu)).ok_or_else(|| "the header does not say which activation its layers of two matrices have".to_string()), |s| Activation::named(s).ok_or_else(|| format!("feed_forward.activation {s:?} is not implemented")))?;
                FeedForward::Tower { width, act, bias: has("ffn_up.bias") }
            }
            (false, Some((experts, width))) => {
                let top_k = self.m.need("expert_used_count")?;
                if self.m.size("expert_count").is_some_and(|n| n != experts) || !(1..=experts).contains(&top_k) {
                    return Err(format!("blk.{l} routes to the top {top_k} of {experts} experts, the header says {:?}", self.m.size("expert_count")));
                }
                // Beside experts without a gate, the ones every token runs have
                // none either: up (with its bias) and down. How many share the
                // part is the header's count; their units divide evenly. A
                // dense part beside the experts (Gemma 4's mixture) is itself
                // what every token runs, so there is no shared part beside it.
                let shared = match (beside, ungated) {
                    (Some(_), _) => None,
                    (None, Some(_)) => self.names.dim(l, "ffn_up_shexp.weight", 1).map(|width| (width, false)),
                    (None, None) => self.names.dim(l, "ffn_gate_shexp.weight", 1).map(|width| (width, has("ffn_gate_inp_shexp.weight"))),
                };
                let shared = shared
                    .map(|(width, gated)| {
                        let count = self.m.size("expert_shared_count").unwrap_or(1);
                        if count == 0 || width == 0 || !width.is_multiple_of(count) {
                            return Err(format!("blk.{l} runs {width} units every token, expert_shared_count {count} does not make them up"));
                        }
                        Ok(SharedExpert { width, count, gated })
                    })
                    .transpose()?;
                let ungated = ungated.map(|_| Ungated { up_bias: has("ffn_up_exps.bias"), down_bias: has("ffn_down.bias"), router_bias: has("ffn_gate_inp.bias"), shared_bias: has("ffn_up_shexp.bias") });
                let named = |s: &str| Activation::named(s).ok_or_else(|| format!("feed_forward.activation {s:?} is not implemented"));
                // What the header says goes before what its family usually has.
                let act = match ungated {
                    // Between the two matrices of a part without a gate.
                    Some(_) => says.map_or_else(|| self.facts.activation.ok_or_else(|| format!("the header does not say which activation blk.{l}'s experts without a gate have")), named)?,
                    None => says.map_or(Ok(self.facts.gate), named)?,
                };
                let only = self.m.get(SELECTION_ONLY).map_or(Ok(false), |v| v.as_bool().ok_or_else(|| format!("{SELECTION_ONLY} {v:?} is neither true nor false")))?;
                let norm = self.m.get("expert_weights_norm").and_then(GgufValue::as_bool);
                if only && norm == Some(true) {
                    return Err(format!("{SELECTION_ONLY} gives every chosen expert weight one, and expert_weights_norm has their weights sum to one: the file cannot say both"));
                }
                let route = Route {
                    // llama.cpp's numbers.
                    score: match self.m.size("expert_gating_func") {
                        None | Some(0 | 1) => Score::Softmax,
                        Some(2) => Score::Sigmoid,
                        Some(other) => return Err(format!("expert_gating_func {other} is not implemented (softmax, sigmoid)")),
                    },
                    renormalize: norm.unwrap_or(self.facts.renormalize),
                    weighted: ungated.is_none() && !only,
                    biased: has("exp_probs_b.bias"),
                    scaled: beside.is_some(),
                };
                FeedForward::Routed { width, experts, top_k, by: self.chosen(l, route)?, act, shared, ungated, beside }
            }
            _ => return Err(format!("blk.{l} has no feed-forward part any block here is ({})", self.fields(l))),
        };
        // A layer with both has a norm after its mixer too.
        let post = !has("attn_norm.weight") && has("attn_output_norm.weight");
        // Norms on the parts' outputs alone, named for where they stand.
        let after = !has("attn_norm.weight") && has("attn_post_norm.weight") && has("ffn_post_norm.weight");
        let (attn_norm, ffn_norm) = match (post, after, has("ffn_norm.weight")) {
            (true, _, _) => ("attn_output_norm.weight", "layer_output_norm.weight"),
            (_, true, _) => ("attn_post_norm.weight", "ffn_post_norm.weight"),
            (_, _, true) => ("attn_norm.weight", "ffn_norm.weight"),
            _ => ("attn_norm.weight", "post_attention_norm.weight"),
        };
        // One norm and no second: attention and the feed-forward part
        // both read it and both join the residual.
        let beside = !after && has("attn_norm.weight") && !has("ffn_norm.weight") && !has("post_attention_norm.weight");
        if beside && !matches!(mixer, Mixer::Attention(_)) {
            return Err(format!("blk.{l} runs its mixer beside its feed-forward part, which only attention does here"));
        }
        let (attn_norm, ffn_norm) = if beside { ("attn_norm.weight", "attn_norm.weight") } else { (attn_norm, ffn_norm) };
        let twice = !post && !after && has("ffn_norm.weight") && SECOND_NORMS.iter().all(|n| has(n));
        if twice && !self.facts.normed_twice {
            return Err(format!("{} norms its parts before and after they run, and no file of it has been compared: what else it does is not known here", self.m.arch));
        }
        let cross = has("cross_attn_q.weight").then(|| self.attention(l, "cross_attn")).transpose()?;
        Ok(Layer { mixer, cross, ffn, attn_norm, ffn_norm, twice, after, beside, scaled: has("layer_output_scale.weight"), ngram: has("ple_key.weight").then(|| self.ngram(l)).transpose()? })
    }

    /// The units of block `l`'s experts with a gate when they lie end to end.
    /// A bank of three dimensions whose last is one may be written with two:
    /// a single expert whose width nobody says is read as that.
    fn end_to_end(&self, l: usize) -> Option<usize> {
        self.names.end_to_end(l).filter(|_| self.m.get(WIDTHS).is_some() || self.m.size("expert_count") != Some(1))
    }

    /// The widths of the experts of block `l` when they lie end to end, from
    /// [`WIDTHS`] (one a layer and expert, layer after layer): the widths say
    /// where each starts.
    fn widths(&self, l: usize, ffn: FeedForward) -> Result<Vec<usize>, String> {
        const KEY: &str = WIDTHS;
        let FeedForward::Routed { width, experts, ungated, shared, .. } = ffn else { return Ok(Vec::new()) };
        if ungated.is_none() && self.end_to_end(l).is_none() {
            return Ok(Vec::new());
        }
        let all = self.m.get(KEY).ok_or_else(|| format!("blk.{l}'s experts lie end to end and the header does not say their widths ({}.{KEY})", self.m.arch))?;
        let all = all.as_array().and_then(|v| v.iter().map(uint).collect::<Option<Vec<_>>>()).ok_or_else(|| format!("{KEY} is no list of widths"))?;
        let own = all.get(l * experts..(l + 1) * experts).ok_or_else(|| format!("{KEY} has {} widths, none for blk.{l}'s {experts} experts", all.len()))?;
        if !all.len().is_multiple_of(experts) {
            return Err(format!("{KEY} has {} widths, which {experts} experts a layer do not make up", all.len()));
        }
        if own.iter().try_fold(0usize, |a, &w| a.checked_add(w)) != Some(width) {
            return Err(format!("{KEY} says blk.{l}'s experts are {own:?} wide, its {width} units do not make that up"));
        }
        // The part every token runs, by the header: one width, or one a layer.
        // (Files of experts without a gate say one that is not theirs.)
        const SHARED: &str = "expert_shared_feed_forward_length";
        if let Some(says) = self.m.get(SHARED).filter(|s| ungated.is_none() || s.as_array().is_some()) {
            let says = says.as_array().map_or_else(|| uint(says), |v| v.get(l).and_then(uint));
            let has = shared.map_or(0, |s| s.width);
            // The length may name the whole part or one of its experts.
            if says != Some(has) && shared.is_none_or(|s| says != Some(s.each())) {
                return Err(format!("{SHARED} says {says:?} for blk.{l}, whose units that always run are {has}"));
            }
        }
        Ok(own.to_vec())
    }

    fn fields(&self, l: usize) -> String {
        let all: Vec<&str> = self.names.names.iter().filter_map(|n| field(n)).filter(|(i, _)| *i == l).map(|(_, f)| f).collect();
        if all.is_empty() { "no tensors at all".into() } else { all.join(", ") }
    }

    /// The attention whose tensors start with `of`.
    fn attention(&self, l: usize, of: &str) -> Result<Attention, String> {
        let seen_by = if of == "attn" { self.windows.at(l)? } else { None };
        let (n, d) = (self.heads, if seen_by.is_some() { self.near_dim } else { self.head_dim });
        // A list has no entry for a draft layer beside the trunk.
        let seen = || self.names.dim(l, &format!("{of}_k.weight"), 1).filter(|k| d > 0 && k.is_multiple_of(d)).map(|k| k / d);
        let kv = self.m.per_layer("attention.head_count_kv", l).filter(|&k| k > 0).or_else(seen).unwrap_or(n);
        if d < 2 || !d.is_multiple_of(2) || !n.is_multiple_of(kv) {
            return Err(format!("blk.{l}: {n} heads of {d} over {kv} key/value heads"));
        }
        let has = |field: &str| self.names.has(l, field);
        let its = |field: &str| has(&format!("{of}_{field}"));
        let qk_norm = its("q_norm.weight").then(|| if self.names.dim(l, &format!("{of}_q_norm.weight"), 0) == Some(d) { QkNorm::Head } else { QkNorm::Projection });
        let indexer = has("indexer.q_proj.weight")
            .then(|| -> Result<Indexer, String> {
                Ok(Indexer {
                    heads: self.m.need("attention.indexer.head_count")?,
                    dim: self.m.need("attention.indexer.key_length")?,
                    top_k: self.m.need("attention.indexer.top_k")?,
                    ratio: self.m.per_layer("attention.compress_ratios", l).ok_or_else(|| format!("attention.compress_ratios has no entry for layer {l}"))?,
                })
            })
            .transpose()?;
        let mut lender = None;
        if of == "attn" && (self.own..self.trunk).contains(&l) {
            for i in 0..self.own {
                if self.windows.at(i)?.is_some() == seen_by.is_some() {
                    lender = Some(i);
                }
            }
            if lender.is_none() {
                return Err(format!("blk.{l} shares keys and values, and no layer before it makes them"));
            }
        }
        // One as long as the trained context hides nothing.
        let window = seen_by.filter(|w| self.m.size("context_length").is_none_or(|c| *w < c));
        Ok(Attention {
            shape: HeadShape { num_heads: n, num_kv_heads: kv, head_dim: d },
            bias: its("q.bias"),
            k_bias: its("k.bias"),
            out_bias: its("output.bias"),
            qk_norm,
            output_gate: self.names.dim(l, &format!("{of}_q.weight"), 1) == Some(2 * n * d),
            indexer,
            window,
            local: seen_by.is_some() && self.windows.local,
            rope: of != "attn" || self.turns.as_ref().map_or_else(
                || match self.facts.no_rope {
                    arch::NoRope::Never => true,
                    arch::NoRope::Every(n) => n == 0 || (l + 1) % n != 0,
                    arch::NoRope::Global => !self.hybrid || seen_by.is_some(),
                },
                |t| t.get(l).copied().unwrap_or(true),
            ),
            lender,
            normed_values: self.facts.normed_values,
        })
    }

    fn delta(&self, eps: f64, gate: crate::nn::GdnGate) -> Result<GatedDeltaNetConfig, String> {
        let cfg = GatedDeltaNetConfig {
            hidden_size: self.hidden,
            conv_kernel: self.m.need("ssm.conv_kernel")?,
            d_inner: self.m.need("ssm.inner_size")?,
            d_state: self.m.need("ssm.state_size")?,
            n_k_heads: self.m.need("ssm.group_count")?,
            n_v_heads: self.m.need("ssm.time_step_rank")?,
            eps,
            gate,
            // How such layers are trained, and right for tiny keys too.
            l2: GdnL2::AddEps,
        };
        cfg.validate().map(|()| cfg)
    }

    fn altup(&self) -> Result<AltUp, String> {
        let inputs = self.names.dim(0, "altup_router.weight", 1).unwrap_or(0);
        let active = self.m.size("altup.active_idx").unwrap_or(0);
        let laurel_rank = self.names.dim(0, "laurel_l.weight", 1).unwrap_or(0);
        if inputs < 2 || active != 0 || laurel_rank == 0 || self.m.size("altup.num_inputs").is_some_and(|n| n != inputs) {
            return Err(format!("alternating updates over {inputs} streams, active {active}, low-rank path {laurel_rank} wide"));
        }
        Ok(AltUp { inputs, active, laurel_rank })
    }

    fn streams(&self) -> Result<Streams, String> {
        let wide = self.names.dim(0, "hc_attn_norm.weight", 0).unwrap_or(0);
        let rank = self.names.dim(0, "hc_attn_up.weight", 0).unwrap_or(0);
        let count = wide / self.hidden;
        if count < 2 || !wide.is_multiple_of(self.hidden) || rank == 0 || self.m.size("hyper_connection.count").is_some_and(|c| c != count) {
            return Err(format!("residual streams {wide} wide over a hidden size of {}, mixed at rank {rank}", self.hidden));
        }
        Ok(Streams { count, rank })
    }

    fn ngram(&self, l: usize) -> Result<Ngram, String> {
        // One hash history and one conv window serve the whole graph.
        if (0..l).any(|i| self.names.has(i, "ple_key.weight")) {
            return Err(format!("blk.{l} is a second n-gram embedding layer; one is implemented"));
        }
        let hash = PleHash::from_gguf(self.names.f)?;
        Ok(Ngram {
            width: self.names.dim(l, "ple_key.weight", 0).unwrap_or(0),
            kernel: self.names.dim(l, "ple_conv1d.weight", 0).unwrap_or(0),
            dilation: hash.ngram_size,
        })
    }
}
