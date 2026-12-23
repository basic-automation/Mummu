//! What a language model is made of, read off its header: which mixer and
//! feed-forward each layer has, and what sits around them.
//!
//! [`Features::of`] looks at the tensors present, their shapes and the
//! metadata, never at the architecture's name (what the file leaves out is in
//! [`super::arch`]). It then lists every tensor a model of those features has
//! ([`Features::tensors`]) and holds the file to that list: a tensor no block
//! takes, one missing or one of another shape is refused by name, and so is a
//! metadata key nothing here understands. [`super::build`] turns the result
//! into a graph.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use super::arch::{self, RopePairs};
use super::ir::Rot;
use crate::gguf::{GgufFile, GgufValue};
use crate::nn::hadamard::{Fold, HadamardRuntime, HadamardSpec, LayerFolds};
use crate::nn::ple::{PLE_TABLE_TENSOR, PleHash};
use crate::nn::{GatedDeltaNetConfig, GdnL2, HeadShape};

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

/// Rotary causal attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attention {
    pub shape: HeadShape,
    /// Biases on q, k and v.
    pub bias: bool,
    /// A bias on the output projection.
    pub out_bias: bool,
    pub qk_norm: Option<QkNorm>,
    /// The q projection carries a second half that gates the output.
    pub output_gate: bool,
    pub indexer: Option<Indexer>,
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

/// The expert every token of a routed layer runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedExpert {
    pub width: usize,
    /// Scaled per token by a sigmoid of its own.
    pub gated: bool,
}

/// A layer's feed-forward part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedForward {
    /// `SwiGLU`; becomes expert rows when built.
    Dense { width: usize },
    Routed { width: usize, experts: usize, top_k: usize, renormalize: bool, shared: Option<SharedExpert> },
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
    pub ffn: FeedForward,
    /// The GGUF field of the norm ahead of the feed-forward part (none
    /// between residual streams).
    pub ffn_norm: &'static str,
    pub ngram: Option<Ngram>,
}

/// Hyper-connected residual streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Streams {
    pub count: usize,
    /// Rank of the mixers.
    pub rank: usize,
}

/// Rotary positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotary {
    pub theta: f32,
    /// Rotated width of a head.
    pub dim: usize,
    pub pairs: RopePairs,
}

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
    /// Nothing: an encoder, up to the final norm.
    Hidden,
}

/// A language model's features.
#[derive(Clone)]
pub struct Features {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f64,
    pub rope: Rotary,
    pub layers: Vec<Layer>,
    /// The draft layer behind the trunk, block `layers.len()`.
    pub draft: Option<Layer>,
    /// Draft layers in the file (the first is used).
    pub drafts: usize,
    pub streams: Option<Streams>,
    /// Shape and numerics of every `DeltaNet` layer.
    pub delta: Option<GatedDeltaNetConfig>,
    pub output: Output,
    /// The final norm's tensor (none between residual streams).
    pub out_norm: &'static str,
    pub folded: Option<Folded>,
    pub eos: Vec<u32>,
    pub max_positions: Option<usize>,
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
/// that share it, in row order.
const STACKED: [(&str, [&str; 2]); 4] = [
    ("hc_attn_down_inject.weight", ["hc_attn_down.weight", "hc_attn_inject.weight"]),
    ("hc_ffn_down_inject.weight", ["hc_ffn_down.weight", "hc_ffn_inject.weight"]),
    ("attn_qkv_gate.weight", ["attn_qkv.weight", "attn_gate.weight"]),
    ("ssm_beta_alpha.weight", ["ssm_beta.weight", "ssm_alpha.weight"]),
];

/// Metadata that changes nothing here: sizes the tensors state themselves,
/// and what the kinds of layers below already say.
const UNDERSTOOD: [&str; 41] = [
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
    "expert_feed_forward_length",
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
    "hyper_connection.count",
    "hyper_connection.low_rank",
    "ssm.conv_kernel",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
];

/// Metadata that is fine at the value that leaves the plain model.
const NEUTRAL: [(&str, f64); 10] = [
    ("expert_gating_func", 1.0),
    ("expert_weights_scale", 1.0),
    ("expert_group_count", 1.0),
    ("expert_group_used_count", 1.0),
    ("attention.causal", 1.0),
    ("attention.scale", 1.0),
    ("embedding_scale", 1.0),
    ("residual_scale", 1.0),
    ("logit_scale", 1.0),
    ("use_parallel_residual", 0.0),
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
            if UNDERSTOOD.contains(&key) || key.starts_with("ple.") || key.starts_with("rope.scaling.") {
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
        let whose = format!("{} header", self.arch);
        if let Some(s) = crate::attn_config::RopeScaling::from_gguf(self.f, self.arch) {
            s.check(&whose)?;
        }
        // The key is written only for architectures that window.
        let window = crate::attn_config::sliding_window_from_gguf(self.f, self.arch);
        crate::attn_config::check_sliding_window(window, true, self.size("context_length"), &whose)
    }
}

/// The names in a header, a stacked tensor's parts under their own.
struct Names<'a> {
    f: &'a GgufFile,
    index: HashMap<&'a str, usize>,
}

/// `blk.7.attn_q.weight` → `(7, "attn_q.weight")`.
fn field(name: &str) -> Option<(usize, &str)> {
    let (l, field) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((l.parse().ok()?, field))
}

impl<'a> Names<'a> {
    fn new(f: &'a GgufFile) -> Self {
        Self { f, index: f.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect() }
    }

    /// The shape of a tensor, ones dropped (a depthwise kernel's middle).
    fn dims(&self, name: &str) -> Option<Vec<u64>> {
        self.index.get(name).map(|&i| squeezed(&self.f.tensors[i].dims))
    }

    /// Dimension `d` of tensor `field` of block `l`.
    fn dim(&self, l: usize, field: &str, d: usize) -> Option<usize> {
        self.dims(&format!("blk.{l}.{field}"))?.get(d).and_then(|&v| usize::try_from(v).ok())
    }

    fn has(&self, l: usize, field: &str) -> bool {
        self.index.contains_key(format!("blk.{l}.{field}").as_str()) || self.stack(l, field).is_some()
    }

    /// The stacked tensor `field` of block `l` is a part of, and which part.
    fn stack(&self, l: usize, field: &str) -> Option<(usize, usize)> {
        STACKED.iter().find_map(|(whole, parts)| {
            let part = parts.iter().position(|p| *p == field)?;
            Some((*self.index.get(format!("blk.{l}.{whole}").as_str())?, part))
        })
    }

    /// A layer's experts: their count and width, from a stacked bank or from
    /// one tensor an expert.
    fn experts(&self, l: usize) -> Option<(usize, usize)> {
        if let Some(n) = self.dim(l, "ffn_gate_exps.weight", 2) {
            return Some((n, self.dim(l, "ffn_gate_exps.weight", 1)?));
        }
        let width = self.dim(l, "ffn_gate_exps.0.weight", 1)?;
        Some(((0..).take_while(|e| self.has(l, &format!("ffn_gate_exps.{e}.weight"))).count(), width))
    }
}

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
    /// A header without the sizes a model needs, a layer no mixer or
    /// feed-forward block matches, a tensor or key nothing here takes, or
    /// shapes that disagree. The message names it.
    pub fn of(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().ok_or("the header names no architecture")?;
        let facts = arch::facts(arch);
        if let Some(what) = facts.unsupported {
            return Err(format!("{arch} has {what}, which no block here does"));
        }
        let m = Meta { f, arch };
        m.check()?;
        let names = Names::new(f);
        let table = names.dims("token_embd.weight").filter(|d| d.len() == 2).ok_or("no token table 'token_embd.weight'")?;
        let [hidden, vocab] = [table[0], table[1]].map(|d| usize::try_from(d).unwrap_or(usize::MAX));
        if m.size("embedding_length").is_some_and(|h| h != hidden) {
            return Err(format!("the token table's rows are {hidden} wide, the header's embedding_length is not"));
        }
        if let Some(n) = f.get("tokenizer.ggml.tokens").and_then(GgufValue::as_array).map(<[_]>::len)
            && n > vocab
        {
            return Err(format!("the tokenizer's {n} tokens do not fit the table's {vocab} rows"));
        }
        let (blocks, drafts) = (m.need("block_count")?, m.size("nextn_predict_layers").unwrap_or(0));
        let trunk = blocks.checked_sub(drafts).filter(|&n| n > 0).ok_or_else(|| format!("{drafts} draft layers leave no trunk of {blocks} blocks"))?;
        let eps = m.get("attention.layer_norm_rms_epsilon").and_then(GgufValue::as_f32).ok_or_else(|| format!("the header has no '{arch}.attention.layer_norm_rms_epsilon'"))?;
        let heads = m.per_layer("attention.head_count", 0).filter(|&h| h > 0).ok_or("the header has no attention.head_count")?;
        let head_dim = m.size("attention.key_length").unwrap_or(hidden / heads);
        if m.size("attention.value_length").is_some_and(|v| v != head_dim) {
            return Err("keys and values of different widths are not implemented".into());
        }
        let pairs = match m.get("rope.pairs").and_then(GgufValue::as_str) {
            Some("halves") => RopePairs::Halves,
            _ => facts.rope_pairs,
        };
        let rope = Rotary {
            theta: m.get("rope.freq_base").and_then(GgufValue::as_f32).unwrap_or(10_000.0),
            dim: m.size("rope.dimension_count").unwrap_or(head_dim),
            pairs,
        };
        if rope.dim < 2 || rope.dim > head_dim || !rope.dim.is_multiple_of(2) || !(rope.theta.is_finite() && rope.theta > 0.0) {
            return Err(format!("{} rotated dimensions at base {} in heads of {head_dim}", rope.dim, rope.theta));
        }
        let look = Look { m: &m, names: &names, hidden, heads, head_dim, renormalize: facts.renormalize };
        let layers = (0..trunk).map(|l| look.layer(l)).collect::<Result<Vec<_>, _>>()?;
        let draft = (drafts > 0).then(|| look.layer(trunk)).transpose()?;
        let delta = layers.iter().chain(&draft).any(|l| l.mixer == Mixer::DeltaNet).then(|| look.delta(f64::from(eps), facts.delta_gate)).transpose()?;
        let streams = names.has(0, "hc_attn_norm.weight").then(|| look.streams()).transpose()?;
        let out_norm = if names.index.contains_key("token_embd_norm.weight") { "token_embd_norm.weight" } else { "output_norm.weight" };
        let output = if names.index.contains_key("output.weight") { Output::Head } else { Output::Tied };
        let mut out = Self {
            hidden,
            vocab,
            eps: f64::from(eps),
            rope,
            layers,
            draft,
            drafts,
            streams,
            delta,
            output,
            out_norm,
            folded: None,
            eos: stops(f, &m),
            max_positions: m.size("context_length"),
        };
        out.folded = out.folds(f)?;
        out.places(f)?;
        // The draft graph's forward transforms no input: with weights of its
        // layer in a rotated basis there is no draft head.
        if out.folded.is_some() && HadamardSpec::from_gguf(f)?.is_some_and(|s| s.weights.iter().any(|n| field(n).is_some_and(|(l, _)| l >= trunk))) {
            out.draft = None;
        }
        Ok(out)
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
        want("token_embd.weight".into(), Kind::Table, &[e, self.vocab]);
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
        match self.streams {
            Some(_) => mixer(&mut want, "output_hc", false),
            None => want(self.out_norm.into(), Kind::Vector, &[e]),
        }
        for (l, layer) in self.blocks() {
            let mut t = |field: &str, kind: Kind, dims: &[usize]| want(format!("blk.{l}.{field}"), kind, dims);
            use Kind::{Matrix, Vector};
            match layer.mixer {
                Mixer::Attention(a) => {
                    let HeadShape { num_heads, num_kv_heads, head_dim } = a.shape;
                    let (q, kv) = (num_heads * head_dim, num_kv_heads * head_dim);
                    let q_out = if a.output_gate { 2 * q } else { q };
                    for (n, out) in [("q", q_out), ("k", kv), ("v", kv)] {
                        t(&format!("attn_{n}.weight"), Matrix, &[e, out]);
                        if a.bias {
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
                        t("attn_k_norm.weight", Vector, &[k]);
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
            let ffn = |t: &mut dyn FnMut(&str, Kind, &[usize]), suffix: &str, width: usize| {
                t(&format!("ffn_gate{suffix}.weight"), Matrix, &[e, width]);
                t(&format!("ffn_up{suffix}.weight"), Matrix, &[e, width]);
                t(&format!("ffn_down{suffix}.weight"), Matrix, &[width, e]);
            };
            match layer.ffn {
                FeedForward::Dense { width } => ffn(&mut t, "", width),
                FeedForward::Routed { width, experts, shared, .. } => {
                    t("ffn_gate_inp.weight", Matrix, &[e, experts]);
                    t("ffn_gate_exps.weight", Kind::Bank, &[e, width, experts]);
                    t("ffn_up_exps.weight", Kind::Bank, &[e, width, experts]);
                    t("ffn_down_exps.weight", Kind::Bank, &[width, e, experts]);
                    if let Some(s) = shared {
                        ffn(&mut t, "_shexp", s.width);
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
            if self.streams.is_none() {
                t("attn_norm.weight", Vector, &[e]);
                t(layer.ffn_norm, Vector, &[e]);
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

    /// Where every tensor of the model is in `f`, nothing left over.
    ///
    /// # Errors
    /// A tensor that is missing, of another shape, or not the model's.
    pub fn places(&self, f: &GgufFile) -> Result<Places, String> {
        let names = Names::new(f);
        let mut out = Places::new();
        let mut taken: HashSet<usize> = HashSet::new();
        // Rows of each stacked tensor its parts account for.
        let mut stacked: BTreeMap<usize, u64> = BTreeMap::new();
        for w in self.tensors() {
            if let Some(&i) = names.index.get(w.name.as_str()) {
                let have = squeezed(&f.tensors[i].dims);
                let elements = |d: &[u64]| d.iter().product::<u64>();
                // A vector's only fact is its length (`[hidden, 1]`, a kernel).
                let same = match w.kind {
                    Kind::Rows => true,
                    Kind::Vector if w.dims.len() == 1 => elements(&have) == w.dims[0],
                    _ => have == w.dims,
                };
                if !same {
                    return Err(format!("'{}' is {have:?}, the model's other tensors want {:?}", w.name, w.dims));
                }
                taken.insert(i);
                out.insert(w.name, (i, None));
                continue;
            }
            let part = field(&w.name).and_then(|(l, field)| names.stack(l, field));
            if let Some((i, part)) = part {
                let (have, rows) = (&f.tensors[i].dims, w.dims[1]);
                if have.len() != 2 || have[0] != w.dims[0] || have[1] < rows {
                    return Err(format!("'{}' is {have:?}, its part '{}' is {:?}", f.tensors[i].name, w.name, w.dims));
                }
                *stacked.entry(i).or_default() += rows;
                taken.insert(i);
                let start = if part == 0 { 0 } else { have[1] - rows };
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
            if f.tensors[i].dims[1] != rows {
                return Err(format!("'{}' has {} rows, its parts {rows}", f.tensors[i].name, f.tensors[i].dims[1]));
            }
        }
        // Draft layers past the first repeat its fields and are not run.
        let trunk = self.layers.len();
        let spare: HashSet<&str> = taken.iter().filter_map(|&i| field(&f.tensors[i].name)).filter(|(l, _)| *l == trunk).map(|(_, f)| f).collect();
        let unknown = f.tensors.iter().enumerate().find(|(i, t)| {
            !taken.contains(i)
                && !field(&t.name).is_some_and(|(l, field)| l > trunk && l < trunk + self.drafts && spare.contains(field))
                    && !(self.output == Output::Hidden && t.name == "output.weight")
                && !(self.draft.is_none() && field(&t.name).is_some_and(|(l, _)| l >= trunk && l < trunk + self.drafts))
        });
        match unknown {
            Some((_, t)) => Err(format!("no block takes the tensor '{}' {:?}", t.name, t.dims)),
            None => Ok(out),
        }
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
                ("ffn_gate.weight", _, FeedForward::Dense { .. }) => Fold::Gate,
                ("ffn_up.weight", _, FeedForward::Dense { .. }) => Fold::Up,
                ("ffn_down.weight", _, FeedForward::Dense { .. }) => Fold::Down,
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

/// The token ids that end an answer: the tokenizer's, and the one an n-gram
/// history starts over at.
fn stops(f: &GgufFile, m: &Meta<'_>) -> Vec<u32> {
    let id = |v: &GgufValue| uint(v).and_then(|v| u32::try_from(v).ok());
    let mut out: Vec<u32> = match f.get("tokenizer.ggml.eos_token_id") {
        Some(v) => v.as_array().map_or_else(|| id(v).into_iter().collect(), |a| a.iter().filter_map(id).collect()),
        None => Vec::new(),
    };
    out.extend(m.get("ple.eos_token_id").and_then(id).filter(|e| !out.contains(e)));
    out
}

/// What a layer's kind is decided from.
struct Look<'a> {
    m: &'a Meta<'a>,
    names: &'a Names<'a>,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    renormalize: bool,
}

impl Look<'_> {
    fn layer(&self, l: usize) -> Result<Layer, String> {
        let has = |field: &str| self.names.has(l, field);
        let kinds = [has("attn_q.weight"), has("shortconv.conv.weight"), has("ssm_a")];
        let mixer = match kinds {
            [true, false, false] => Mixer::Attention(self.attention(l)?),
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
        let ffn = match (has("ffn_gate.weight"), self.names.experts(l)) {
            (true, None) => FeedForward::Dense { width: self.names.dim(l, "ffn_gate.weight", 1).unwrap_or(0) },
            (false, Some((experts, width))) => {
                let top_k = self.m.need("expert_used_count")?;
                if self.m.size("expert_count").is_some_and(|n| n != experts) || experts < 2 || !(1..=experts).contains(&top_k) {
                    return Err(format!("blk.{l} routes to the top {top_k} of {experts} experts, the header says {:?}", self.m.size("expert_count")));
                }
                let shared = self.names.dim(l, "ffn_gate_shexp.weight", 1).map(|width| SharedExpert { width, gated: has("ffn_gate_inp_shexp.weight") });
                let renormalize = self.m.get("expert_weights_norm").and_then(GgufValue::as_bool).unwrap_or(self.renormalize);
                FeedForward::Routed { width, experts, top_k, renormalize, shared }
            }
            _ => return Err(format!("blk.{l} has no feed-forward part any block here is ({})", self.fields(l))),
        };
        // A layer with both has a norm after its mixer too.
        let ffn_norm = if has("ffn_norm.weight") { "ffn_norm.weight" } else { "post_attention_norm.weight" };
        Ok(Layer { mixer, ffn, ffn_norm, ngram: has("ple_key.weight").then(|| self.ngram(l)).transpose()? })
    }

    fn fields(&self, l: usize) -> String {
        let all: Vec<&str> = self.names.f.tensors.iter().filter_map(|t| field(&t.name)).filter(|(i, _)| *i == l).map(|(_, f)| f).collect();
        if all.is_empty() { "no tensors at all".into() } else { all.join(", ") }
    }

    fn attention(&self, l: usize) -> Result<Attention, String> {
        let (n, d) = (self.heads, self.head_dim);
        let kv = self.m.per_layer("attention.head_count_kv", l).filter(|&k| k > 0).unwrap_or(n);
        if d < 2 || !d.is_multiple_of(2) || !n.is_multiple_of(kv) {
            return Err(format!("blk.{l}: {n} heads of {d} over {kv} key/value heads"));
        }
        let has = |field: &str| self.names.has(l, field);
        let qk_norm = has("attn_q_norm.weight").then(|| if self.names.dim(l, "attn_q_norm.weight", 0) == Some(d) { QkNorm::Head } else { QkNorm::Projection });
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
        Ok(Attention {
            shape: HeadShape { num_heads: n, num_kv_heads: kv, head_dim: d },
            bias: has("attn_q.bias"),
            out_bias: has("attn_output.bias"),
            qk_norm,
            output_gate: self.names.dim(l, "attn_q.weight", 1) == Some(2 * n * d),
            indexer,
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
