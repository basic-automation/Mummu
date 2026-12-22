//! Ingest: build a [`Graph`] from what the existing per-family loaders
//! produce. Weights are never re-parsed — the loader's `nn` modules are
//! handed to the nodes (a module clone shares its tensors; nothing is
//! copied).

use std::sync::Arc;

use burn::nn::{Embedding, Linear, RmsNorm};

use super::ir::{AttnKind, Block, Folds, Graph, Head, Modality, Origin, Rope, Rot, StateKind, Tag};
use crate::models::qwen2::LoadedQwen2;
use crate::models::minilm::LoadedMiniLm;
use crate::models::qwen3::{LoadedQwen3, Qwen3, Qwen3Config};
use crate::nn::{ExpertPool, GatedDeltaNet, GatedDeltaNetConfig, GqaAttention, HeadShape, ShortConv, SwiGluMlp};

/// The residual stream.
const X: usize = 0;
/// The branch being computed.
const H: usize = 1;

/// The token mixer of a pre-norm layer.
enum Mixer {
    Attn(GqaAttention),
    /// LFM2's double-gated short conv, kernel length.
    Conv(ShortConv, usize),
    /// Gated `DeltaNet` linear attention (Qwen3.5).
    Delta(GatedDeltaNet, GatedDeltaNetConfig),
}

/// One pre-norm decoder layer: `x += mixer(norm(x)); x += ffn(norm(x))`.
struct PreNormLayer {
    attn_norm: RmsNorm,
    attn: Mixer,
    ffn_norm: RmsNorm,
    ffn: Ffn,
    /// This layer's folded projections.
    had: Option<Folds>,
    /// Where the layer's weights live (`None` = the run's device).
    device: Option<burn::tensor::Device>,
    /// A partitioned FFN's remote share: its row of the remote clusters,
    /// joined to the FFN's pool row as the far tier.
    remote: Option<(Arc<ExpertPool>, usize)>,
}

/// The FFN of a pre-norm layer.
enum Ffn {
    /// Dense `SwiGLU` — converted to experts on ingest.
    Dense(SwiGluMlp),
    /// A routed mixture whose routed and shared experts are one row of a
    /// shared pool ([`Block::Routed`]).
    Routed(super::ir::RoutedFfn),
}

/// A pre-norm GQA + `SwiGLU` decoder (the Qwen2/Qwen3/Llama family).
struct PreNormDecoder {
    embed: Embedding,
    layers: Vec<PreNormLayer>,
    norm: RmsNorm,
    /// `None`: an encoder (no head at all); `Some(None)`: tied.
    head: Option<Option<Linear>>,
    shape: HeadShape,
    theta: f32,
    /// Rotated dims per head (`head_dim` unless partial RoPE).
    rope_dim: usize,
    hidden: usize,
    vocab: usize,
    eos: Vec<u32>,
    max_positions: Option<usize>,
    /// The token table holds rotated rows: inverse after the gather.
    embed_rot: Option<Rot>,
    /// The head reads the rotated hidden state.
    head_rot: Option<Rot>,
    /// Where the final norm and head live.
    head_device: Option<burn::tensor::Device>,
    /// Record the last block's output for an MTP drafter ([`Block::Tap`]).
    tap: bool,
    /// Only the head's rows go through the final norm and head
    /// ([`Block::LogitSpan`]).
    logit_span: bool,
}

impl PreNormDecoder {
    fn into_graph(self) -> Graph {
        let modality = if self.head.is_some() { Modality::CausalLm } else { Modality::Encoder };
        let mut g = Graph::new(modality, self.hidden, self.vocab, self.eos);
        g.max_positions = self.max_positions;
        g.push(Block::Embed(self.embed), &[], X, Origin::Exact);
        if let Some(rot) = self.embed_rot {
            g.push(Block::Rotate { rot, inverse: true }, &[X], X, Origin::Exact);
        }
        let rope = Rope { dim: if self.rope_dim == 0 { self.shape.head_dim } else { self.rope_dim }, theta: self.theta };
        let mlps: Vec<SwiGluMlp> = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                Ffn::Dense(m) => Some(m.clone()),
                Ffn::Routed(_) => None,
            })
            .collect();
        let folds: Vec<Option<crate::nn::hadamard::LayerHadamard>> = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Dense(_)))
            .map(|l| {
                let Ffn::Dense(m) = &l.ffn else { unreachable!() };
                l.had.as_ref().map(|h| h.on(&m.gate_proj.weight.val().device()))
            })
            .collect();
        let far: Vec<Vec<Arc<dyn crate::nn::ExpertExec>>> = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Dense(_)))
            .map(|l| l.remote.as_ref().map_or_else(Vec::new, |(p, r)| (0..p.row_len(*r)).map(|e| p.home(*r, e)).collect()))
            .collect();
        let mut parts = super::moe::convert_tiered(&mlps, &folds, &far).into_iter();
        for (li, l) in self.layers.into_iter().enumerate() {
            let first = g.nodes.len();
            g.push(Block::RmsNorm(l.attn_norm), &[X], H, Origin::Exact);
            let mixer = match l.attn {
                Mixer::Attn(attn) => Block::Attn {
                    attn,
                    kind: AttnKind::Causal,
                    shape: self.shape,
                    rope: Some(rope),
                    output_gate: false,
                    state: g.new_state(StateKind::Kv),
                    had: l.had.clone(),
                },
                Mixer::Conv(conv, kernel) => Block::ShortConv { conv, kernel, state: g.new_state(StateKind::Conv) },
                Mixer::Delta(net, cfg) => Block::Delta { net, cfg, state: g.new_state(StateKind::Delta), had: l.had.clone() },
            };
            let m = g.push(mixer, &[H], H, Origin::Exact);
            g.tag(m, Tag::new(format!("block_out-{li}")));
            g.push(Block::Add, &[X, H], X, Origin::Exact);
            g.push(Block::RmsNorm(l.ffn_norm), &[X], H, Origin::Exact);
            match l.ffn {
                Ffn::Dense(_) => {
                    let part = parts.next().expect("one part per dense FFN");
                    // A far tier also reads the residual (probe, lookahead verify).
                    let inputs: &[usize] = if part.pool.has_far(part.layer) { &[H, X] } else { &[H] };
                    let f = g.push(Block::Ffn(part), inputs, H, Origin::Partitioned { score: 1.0 });
                    g.tag(f, Tag::new(format!("ffn_out-{li}")));
                }
                Ffn::Routed(r) => {
                    let f = g.push(Block::Routed(r), &[H], H, Origin::Exact);
                    g.tag(f, Tag::new(format!("ffn_out-{li}")));
                }
            }
            let a = g.push(Block::Add, &[X, H], X, Origin::Exact);
            g.tag(a, Tag::new(format!("l_out-{li}")));
            for n in &mut g.nodes[first..] {
                n.device.clone_from(&l.device);
            }
        }
        let tail = g.nodes.len();
        g.push(Block::RmsNorm(self.norm), &[X], X, Origin::Exact);
        if self.tap {
            // The MTP drafter's `h`: the final-normed hidden state.
            g.push(Block::Tap, &[X], X, Origin::Exact);
        }
        if self.logit_span {
            g.push(Block::LogitSpan, &[X], X, Origin::Exact);
        }
        if let Some(rot) = self.head_rot {
            g.push(Block::Rotate { rot, inverse: false }, &[X], X, Origin::Exact);
        }
        if let Some(head) = self.head {
            g.push(Block::Head(head.map_or(Head::Tied, Head::Linear)), &[X], X, Origin::Exact);
        }
        for n in &mut g.nodes[tail..] {
            n.device.clone_from(&self.head_device);
        }
        g.finalize().expect("the pre-norm decoder graph is well-formed");
        g
    }
}

/// A Qwen2 / Qwen2.5 checkpoint as a graph (shares `m`'s weights).
#[must_use]
pub fn qwen2(m: &LoadedQwen2) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Dense(l.mlp.clone()),
                had: None,
                device: None,
                remote: None,
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
        embed_rot: None,
        head_rot: None,
        head_device: None,
        tap: false,
        logit_span: false,
    }
    .into_graph()
}

/// A Qwen3 checkpoint as a causal-LM graph (shares `m`'s weights). The
/// per-head q/k norms live inside [`GqaAttention`].
#[must_use]
pub fn qwen3(m: &LoadedQwen3) -> Graph {
    qwen3_stack(&m.model, &m.config, true)
}

/// A Qwen3 stack as a graph: with its head (`lm`) or as an encoder that
/// ends at the final norm (embedders).
#[must_use]
pub fn qwen3_stack(model: &Qwen3, c: &Qwen3Config, lm: bool) -> Graph {
    PreNormDecoder {
        embed: model.embed_tokens.clone(),
        layers: model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Dense(l.mlp.clone()),
                had: None,
                device: None,
                remote: None,
            })
            .collect(),
        norm: model.norm.clone(),
        head: lm.then(|| model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
        embed_rot: None,
        head_rot: None,
        head_device: None,
        tap: false,
        logit_span: false,
    }
    .into_graph()
}

/// A BERT / `MiniLM` encoder as a graph: post-LN, bidirectional attention,
/// `GELU` FFN, no head (shares `m`'s weights).
#[must_use]
pub fn minilm(m: &LoadedMiniLm) -> Graph {
    let c = &m.config;
    let e = &m.model.embeddings;
    let mut g = Graph::new(Modality::Encoder, c.hidden_size, c.vocab_size, Vec::new());
    g.max_positions = Some(c.max_position_embeddings);
    g.push(Block::Embed(e.word_embeddings.clone()), &[], X, Origin::Exact);
    g.push(
        Block::PosEmbed { pos: e.position_embeddings.clone(), types: Some(e.token_type_embeddings.clone()) },
        &[X],
        X,
        Origin::Exact,
    );
    g.push(Block::LayerNorm(e.layer_norm.clone()), &[X], X, Origin::Exact);
    let nh = c.num_attention_heads;
    let shape = HeadShape { num_heads: nh, num_kv_heads: nh, head_dim: c.hidden_size / nh };
    for l in &m.model.layers {
        g.push(
            Block::Attn {
                attn: l.attention.clone(),
                kind: AttnKind::Bidirectional,
                shape,
                rope: None,
                output_gate: false,
                state: usize::MAX,
                had: None,
            },
            &[X],
            H,
            Origin::Exact,
        );
        g.push(Block::Add, &[H, X], X, Origin::Exact);
        g.push(Block::LayerNorm(l.attn_layer_norm.clone()), &[X], X, Origin::Exact);
        g.push(Block::Linear(l.intermediate.clone()), &[X], H, Origin::Exact);
        g.push(Block::Gelu, &[H], H, Origin::Exact);
        g.push(Block::Linear(l.output.clone()), &[H], H, Origin::Exact);
        g.push(Block::Add, &[H, X], X, Origin::Exact);
        g.push(Block::LayerNorm(l.output_layer_norm.clone()), &[X], X, Origin::Exact);
    }
    g.finalize().expect("the BERT graph is well-formed");
    g
}

/// An LFM2 hybrid (attention + double-gated short conv layers, tied head)
/// as a graph (shares `m`'s weights).
#[must_use]
pub fn lfm2(m: &crate::models::lfm2::LoadedLfm2) -> Graph {
    let c = &m.config;
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .map(|l| PreNormLayer {
                attn_norm: l.operator_norm.clone(),
                attn: match (&l.conv, &l.self_attn) {
                    (Some(conv), None) => Mixer::Conv(conv.clone(), c.conv_l_cache),
                    (None, Some(attn)) => Mixer::Attn(attn.clone()),
                    _ => unreachable!("an LFM2 layer has exactly one mixer"),
                },
                ffn_norm: l.ffn_norm.clone(),
                ffn: Ffn::Dense(l.feed_forward.clone()),
                had: None,
                device: None,
                remote: None,
            })
            .collect(),
        norm: m.model.embedding_norm.clone(),
        head: Some(None),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim(),
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.max_position_embeddings,
        embed_rot: None,
        head_rot: None,
        head_device: None,
        tap: false,
        logit_span: false,
    }
    .into_graph()
}

/// A Qwen3.5 hybrid (gated attention with partial `RoPE` + Gated `DeltaNet`
/// layers) as a graph. The plain checkpoint only: no Hadamard folds, no
/// remote FFN pool (those stay on the model's private path for now).
#[must_use]
pub fn qwen35(m: &crate::models::qwen35::LoadedQwen35) -> Graph {
    let c = &m.config;
    let rot = c.hadamard.as_ref().map(|h| {
        let h = Arc::clone(h);
        Rot(Arc::new(move |d: &burn::tensor::Device| h.runtime.on(d)))
    });
    let mut g = PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .enumerate()
            .map(|(li, l)| PreNormLayer {
                attn_norm: l.input_norm.clone(),
                attn: match (&l.self_attn, &l.linear_attn) {
                    (Some(a), None) => Mixer::Attn(a.clone()),
                    (None, Some(d)) => Mixer::Delta(d.clone(), c.gdn()),
                    _ => unreachable!("a qwen35 layer has exactly one mixer"),
                },
                ffn_norm: l.post_attn_norm.clone(),
                ffn: m.experts.as_ref().map_or_else(|| Ffn::Dense(l.mlp.clone()), |x| Ffn::Routed(qwen35_routed(m, x, l, li))),
                had: rot.as_ref().map(|r| Folds { rot: r.clone(), folds: c.hadamard.as_ref().expect("rot").layers[li] }),
                device: Some(l.input_norm.gamma.val().device()),
                remote: m.ffn_pool.as_ref().map(|p| (Arc::clone(p), li)),
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: c.head_shape(),
        theta: c.rope_theta,
        rope_dim: c.rope_dim,
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: c.context_length,
        embed_rot: rot.clone().filter(|_| c.hadamard.as_ref().is_some_and(|h| h.embed_inverse)),
        head_rot: rot.clone().filter(|_| c.hadamard.as_ref().is_some_and(|h| h.head)),
        head_device: Some(m.model.norm.gamma.val().device()),
        tap: !m.model.mtp.is_empty(),
        logit_span: m.experts.is_some(),
    }
    .into_graph();
    g.mtp = qwen35_mtp(m).map(Arc::new);
    g
}

/// Layer `li`'s routed FFN (`l` is that layer, trunk or MTP): its router's
/// top-k over the pool row, plus the gated shared expert.
fn qwen35_routed(m: &crate::models::qwen35::LoadedQwen35, x: &crate::models::qwen35::Qwen35Experts, l: &crate::models::qwen35::Qwen35Layer, li: usize) -> super::ir::RoutedFfn {
    super::ir::RoutedFfn {
        router: l.router.clone().expect("a routed layer has a router"),
        n_experts: x.n_experts,
        top_k: x.top_k,
        route: super::ir::Gate::Softmax { norm_topk_prob: true },
        pool: Arc::clone(&x.pool),
        layer: li,
        shared_gate: l.shared_gate.clone(),
        next_router: m.model.layers.get(li + 1).and_then(|n| n.router.clone()),
    }
}

/// A qwen35 checkpoint's first `NextN` block as an MTP graph: features
/// `[embed(tok) | h]` → [`Block::MtpInput`] → the trunk-shaped attention
/// layer (routed FFN on pool row `num_layers`, or its own converted dense
/// FFN) → its head norm →
/// [`Block::Tap`] (the next draft step's `h`) → the shared head. `None`
/// without `NextN` blocks.
#[must_use]
pub fn qwen35_mtp(m: &crate::models::qwen35::LoadedQwen35) -> Option<Graph> {
    use super::ir::MtpInput;
    let c = &m.config;
    let mtp = m.model.mtp.first()?;
    let l = &mtp.layer;
    let li = c.num_layers;
    let e = c.hidden_size;
    let mut g = Graph::new(Modality::CausalLm, e, c.vocab_size, c.eos_token_id.to_vec());
    g.push(Block::Features, &[], X, Origin::Exact);
    g.push(
        Block::MtpInput(MtpInput { eh_proj: mtp.eh_proj.clone(), enorm: mtp.enorm.clone(), hnorm: mtp.hnorm.clone(), streams: 1, hidden: e }),
        &[X],
        X,
        Origin::Exact,
    );
    g.push(Block::RmsNorm(l.input_norm.clone()), &[X], H, Origin::Exact);
    let state = g.new_state(StateKind::Kv);
    g.push(
        Block::Attn {
            attn: l.self_attn.clone().expect("a NextN block is attention"),
            kind: AttnKind::Causal,
            shape: c.head_shape(),
            rope: Some(Rope { dim: c.rope_dim, theta: c.rope_theta }),
            output_gate: true,
            state,
            had: None,
        },
        &[H],
        H,
        Origin::Exact,
    );
    g.push(Block::Add, &[X, H], X, Origin::Exact);
    g.push(Block::RmsNorm(l.post_attn_norm.clone()), &[X], H, Origin::Exact);
    match m.experts.as_ref() {
        Some(x) => {
            let mut r = qwen35_routed(m, x, l, li);
            r.next_router = None;
            g.push(Block::Routed(r), &[H], H, Origin::Exact);
        }
        // A dense NextN block: its FFN converted like every dense FFN
        // (keep-all, exact).
        None => {
            let part = super::moe::convert_tiered(std::slice::from_ref(&l.mlp), &[None], &[Vec::new()]).pop().expect("one part");
            g.push(Block::Ffn(part), &[H], H, Origin::Partitioned { score: 1.0 });
        }
    }
    g.push(Block::Add, &[X, H], X, Origin::Exact);
    g.push(Block::RmsNorm(mtp.head_norm.clone()), &[X], X, Origin::Exact);
    g.push(Block::Tap, &[X], X, Origin::Exact);
    g.push(Block::LogitSpan, &[X], X, Origin::Exact);
    // No embedding node here: a tied head reads the table as a linear.
    let head = m.model.lm_head.clone().unwrap_or_else(|| crate::nn::linear_from(crate::nn::kquant::embed_table(&m.model.embed_tokens.weight).transpose(), None));
    g.push(Block::Head(Head::Linear(head)), &[X], X, Origin::Exact);
    g.finalize().expect("the qwen35 MTP graph is well-formed");
    Some(g)
}

/// An `OLMoE` checkpoint (GQA with q/k norm + a softmax top-k `MoE`) as a
/// graph. Its experts are rows of the shared [`ExpertPool`] (the model's
/// own pool, or one built here from its experts), routed like every other
/// native `MoE` ([`Block::Routed`]).
#[must_use]
pub fn olmoe(m: &crate::models::olmoe::LoadedOlmoe) -> Graph {
    let c = &m.config;
    let pool = m.pool.clone().unwrap_or_else(|| Arc::new(ExpertPool::new(m.expert_rows())));
    let n = m.model.layers.len();
    PreNormDecoder {
        embed: m.model.embed_tokens.clone(),
        layers: m
            .model
            .layers
            .iter()
            .enumerate()
            .map(|(li, l)| PreNormLayer {
                attn_norm: l.input_layernorm.clone(),
                attn: Mixer::Attn(l.self_attn.clone()),
                ffn_norm: l.post_attention_layernorm.clone(),
                ffn: Ffn::Routed(super::ir::RoutedFfn {
                    router: l.mlp.router().clone(),
                    n_experts: c.num_experts,
                    top_k: c.num_experts_per_tok,
                    route: super::ir::Gate::Softmax { norm_topk_prob: c.norm_topk_prob },
                    pool: Arc::clone(&pool),
                    layer: li,
                    shared_gate: None,
                    next_router: (li + 1 < n).then(|| m.model.layers[li + 1].mlp.router().clone()),
                }),
                had: None,
                device: None,
                remote: None,
            })
            .collect(),
        norm: m.model.norm.clone(),
        head: Some(m.model.lm_head.clone()),
        shape: HeadShape {
            num_heads: c.num_attention_heads,
            num_kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim(),
        },
        theta: c.rope_theta,
        rope_dim: 0, // = head_dim
        hidden: c.hidden_size,
        vocab: c.vocab_size,
        eos: c.eos_token_id.to_vec(),
        max_positions: None,
        embed_rot: None,
        head_rot: None,
        head_device: None,
        tap: false,
        logit_span: false,
    }
    .into_graph()
}

/// A qwen4exp checkpoint as a graph: hyper-connection streams (expand,
/// mix, combine), the n-gram PLE block, the QSA indexer ahead of each
/// attention node, gated attention / Gated `DeltaNet` mixers, and a routed
/// `MoE` whose 512 experts and shared expert are one row of the model's
/// pool. Shares `m`'s weights.
///
/// State indices: one per layer in layer order (what the model's own cache
/// holds), then the PLE state.
#[must_use]
pub fn qwen4exp(m: &crate::models::qwen4exp::LoadedQwen4exp) -> Graph {
    use super::ir::{PleNode, RoutedFfn};
    let c = &m.config;
    let (e, streams) = (c.hidden_size, c.hyper_connection_count);
    let mut eos = vec![c.eos_token_id];
    if c.ple_eos_token_id != c.eos_token_id {
        eos.push(c.ple_eos_token_id);
    }
    let mut g = Graph::new(Modality::CausalLm, e, c.vocab_size, eos);
    // Slots: the residual streams, the packed mix, the block input, its output.
    let (res, mix, inp, out) = (0, 1, 2, 3);
    let layer_state: Vec<usize> = (0..c.num_layers)
        .map(|l| g.new_state(if c.is_attention(l) { StateKind::Kv } else { StateKind::Delta }))
        .collect();
    let ple_state = m.ple.as_ref().map(|_| g.new_state(StateKind::Ple));
    let index_state: Vec<Option<usize>> =
        m.model.layers.iter().map(|l| l.indexer.as_ref().map(|_| g.new_state(StateKind::Index))).collect();
    let last_ple = m.model.layers.iter().rposition(|l| l.ple.is_some());

    let n = g.push(Block::Embed(m.model.embed_tokens.clone()), &[], inp, Origin::Exact);
    g.tag(n, Tag::new("model.input_embed"));
    g.push(Block::HcExpand { streams }, &[inp], res, Origin::Exact);
    let shape = c.head_shape();
    for (li, l) in m.model.layers.iter().enumerate() {
        if let Some(block) = &l.ple {
            let input = Arc::clone(m.ple.as_ref().expect("a PLE block implies a PLE store"));
            let state = ple_state.expect("a PLE block implies a PLE store");
            let n = g.push(Block::Ple(PleNode { block: block.clone(), input, state, advance: last_ple == Some(li) }), &[res], res, Origin::Exact);
            g.tag(n, Tag { ple_out: Some(li), ..Tag::new(format!("ple_out-{li}")).groups(streams) });
        }
        g.push(Block::HcMix(l.hc_attn.clone()), &[res], mix, Origin::Exact);
        let n = g.push(Block::Narrow { start: 0, len: e }, &[mix], inp, Origin::Exact);
        g.tag(n, Tag::new(format!("hc_mixed-{li}")));
        match (&l.self_attn, &l.linear_attn) {
            (Some(attn), None) => {
                if let (Some(indexer), Some(state)) = (&l.indexer, index_state[li]) {
                    g.push(Block::Indexer { indexer: Arc::clone(indexer), state }, &[inp], inp, Origin::Exact);
                }
                g.push(
                    Block::Attn {
                        attn: attn.clone(),
                        kind: AttnKind::Causal,
                        shape,
                        rope: Some(Rope { dim: c.rope_dim, theta: c.rope_theta }),
                        output_gate: true,
                        state: layer_state[li],
                        had: None,
                    },
                    &[inp],
                    out,
                    Origin::Exact,
                );
                let n = g.nodes.len() - 1;
                g.tag(n, Tag::new(format!("attn_output-{li}")));
            }
            (None, Some(net)) => {
                let n = g.push(Block::Delta { net: net.clone(), cfg: m.gdn.clone(), state: layer_state[li], had: None }, &[inp], out, Origin::Exact);
                g.tag(n, Tag::new(format!("linear_attn_out-{li}")));
            }
            _ => unreachable!("a qwen4exp layer has exactly one token mixer"),
        }
        let n = g.push(Block::HcCombine { streams }, &[res, out, mix], res, Origin::Exact);
        g.tag(n, Tag::new(format!("hc_combine-{li}")).groups(streams));
        g.push(Block::HcMix(l.hc_ffn.clone()), &[res], mix, Origin::Exact);
        let n = g.push(Block::Narrow { start: 0, len: e }, &[mix], inp, Origin::Exact);
        g.tag(n, Tag::new(format!("hc_mixed-{li}")).occ(1));
        g.push(
            Block::Routed(RoutedFfn {
                router: l.router.clone(),
                n_experts: c.expert_count,
                top_k: c.expert_used_count,
                route: super::ir::Gate::Softmax { norm_topk_prob: true },
                pool: Arc::clone(&m.pool),
                layer: li,
                shared_gate: Some(l.shared_expert_gate.clone()),
                next_router: m.model.layers.get(li + 1).map(|n| n.router.clone()),
            }),
            &[inp],
            out,
            Origin::Exact,
        );
        let n = g.nodes.len() - 1;
        g.tag(n, Tag::new(format!("ffn_out-{li}")));
        let n = g.push(Block::HcCombine { streams }, &[res, out, mix], res, Origin::Exact);
        g.tag(n, Tag::new(format!("l_last-{li}")).groups(streams));
    }
    // The MTP head reads the HC-wide residual before the final mixer.
    if !m.model.mtp.is_empty() {
        g.push(Block::Tap, &[res], res, Origin::Exact);
    }
    // Every op after the last block is per token: only the head's rows.
    g.push(Block::LogitSpan, &[res], res, Origin::Exact);
    let n = g.push(Block::HcMix(m.model.output_hc.clone()), &[res], inp, Origin::Exact);
    g.tag(n, Tag::new("result_norm"));
    g.push(Block::Head(Head::Linear(m.model.lm_head.clone())), &[inp], inp, Origin::Exact);
    g.max_positions = c.context_length;
    g.finalize().expect("the qwen4exp graph is well-formed");
    g.mtp = qwen4exp_mtp(m).map(Arc::new);
    g
}

/// A qwen4exp's first MTP block as a graph (llama.cpp `graph_mtp`):
/// features `[embed(tok) | h]` → [`Block::MtpInput`] → the trunk-shaped
/// attention block (HC mix, QSA indexer, gated attention, HC combine, HC
/// mix, routed `MoE` on pool row `num_layers`, HC combine) → [`Block::Tap`]
/// (the next draft step's `h`) → its HC head mixer → the shared lm head.
/// `None` without MTP blocks.
#[must_use]
pub fn qwen4exp_mtp(m: &crate::models::qwen4exp::LoadedQwen4exp) -> Option<Graph> {
    use super::ir::{MtpInput, RoutedFfn};
    let c = &m.config;
    let mtp = m.model.mtp.first()?;
    let l = &mtp.block;
    let li = c.num_layers;
    let (e, streams) = (c.hidden_size, c.hyper_connection_count);
    let mut g = Graph::new(Modality::CausalLm, e, c.vocab_size, vec![c.eos_token_id]);
    let (res, mix, inp, out) = (0, 1, 2, 3);
    let kv = g.new_state(StateKind::Kv);
    let index = l.indexer.as_ref().map(|_| g.new_state(StateKind::Index));
    #[allow(clippy::cast_possible_truncation)]
    let eps = c.rms_norm_eps;
    let norm = |gamma: &burn::tensor::Tensor<1>| {
        let dim = gamma.dims()[0];
        let mut n = crate::nn::rms_norm(dim, eps, &gamma.device());
        n.gamma = burn::module::Param::from_tensor(gamma.clone());
        n
    };
    g.push(Block::Features, &[], inp, Origin::Exact);
    g.push(
        Block::MtpInput(MtpInput { eh_proj: mtp.eh_proj.clone(), enorm: norm(&mtp.enorm), hnorm: norm(&mtp.hnorm), streams, hidden: e }),
        &[inp],
        res,
        Origin::Exact,
    );
    g.push(Block::HcMix(l.hc_attn.clone()), &[res], mix, Origin::Exact);
    g.push(Block::Narrow { start: 0, len: e }, &[mix], inp, Origin::Exact);
    if let (Some(indexer), Some(state)) = (&l.indexer, index) {
        g.push(Block::Indexer { indexer: Arc::clone(indexer), state }, &[inp], inp, Origin::Exact);
    }
    g.push(
        Block::Attn {
            attn: l.self_attn.clone().expect("an MTP block is attention"),
            kind: AttnKind::Causal,
            shape: c.head_shape(),
            rope: Some(Rope { dim: c.rope_dim, theta: c.rope_theta }),
            output_gate: true,
            state: kv,
            had: None,
        },
        &[inp],
        out,
        Origin::Exact,
    );
    g.push(Block::HcCombine { streams }, &[res, out, mix], res, Origin::Exact);
    g.push(Block::HcMix(l.hc_ffn.clone()), &[res], mix, Origin::Exact);
    g.push(Block::Narrow { start: 0, len: e }, &[mix], inp, Origin::Exact);
    g.push(
        Block::Routed(RoutedFfn {
            router: l.router.clone(),
            n_experts: c.expert_count,
            top_k: c.expert_used_count,
            route: super::ir::Gate::Softmax { norm_topk_prob: true },
            pool: Arc::clone(&m.pool),
            layer: li,
            shared_gate: Some(l.shared_expert_gate.clone()),
            next_router: None,
        }),
        &[inp],
        out,
        Origin::Exact,
    );
    g.push(Block::HcCombine { streams }, &[res, out, mix], res, Origin::Exact);
    g.push(Block::Tap, &[res], res, Origin::Exact);
    g.push(Block::LogitSpan, &[res], res, Origin::Exact);
    g.push(Block::HcMix(mtp.head_hc.clone()), &[res], inp, Origin::Exact);
    g.push(Block::Head(Head::Linear(m.model.lm_head.clone())), &[inp], inp, Origin::Exact);
    g.finalize().expect("the qwen4exp MTP graph is well-formed");
    Some(g)
}

/// Whisper as an encoder–decoder pair of graphs, sharing `m`'s weights:
///
/// - encoder ([`Modality::FeatureEncoder`]): mel features → the conv stem
///   as shared conv nodes (`nn::Conv`, GELU after each) → positions →
///   pre-LN blocks (full unrotated attention, FFN) → final norm;
/// - decoder ([`Modality::CausalLm`]): tokens + positions → pre-LN blocks
///   (causal self-attention, cross-attention over the encoder memory set by
///   [`Graph::set_memory`], FFN) → norm → tied head.
///
/// Every FFN (encoder and decoder) is a row of one shared expert pool.
#[must_use]
pub fn whisper(m: &crate::models::whisper::Whisper) -> (Graph, Graph) {
    use super::moe::{GeluMlp, convert_gelu};
    use crate::nn::{Conv, ConvSpec, Pad};
    let c = &m.config;
    let (enc, dec) = (&m.net.encoder, &m.net.decoder);
    let d = c.d_model;
    let shape = |heads: usize| HeadShape { num_heads: heads, num_kv_heads: heads, head_dim: d / heads };
    let mut ffns = convert_gelu(
        enc.layers
            .iter()
            .chain(&dec.layers)
            .map(|l| GeluMlp { fc1: l.fc1.clone(), fc2: l.fc2.clone() })
            .collect(),
    )
    .into_iter();
    let attn = |a: &GqaAttention, kind, shape, state| Block::Attn { attn: a.clone(), kind, shape, rope: None, output_gate: false, state, had: None };
    let conv = |cv: &burn::nn::conv::Conv1d, stride: usize| {
        Block::Conv(Conv::new(
            cv.weight.val(),
            cv.bias.as_ref().map(burn::module::Param::val),
            ConvSpec::new(3).with_stride(stride).with_pad(Pad::Explicit(1, 1)),
        ))
    };

    let mut e = Graph::new(Modality::FeatureEncoder, d, 0, Vec::new());
    e.push(Block::Features, &[], X, Origin::Exact);
    e.push(conv(&enc.conv1, 1), &[X], X, Origin::Exact);
    e.push(Block::Gelu, &[X], X, Origin::Exact);
    e.push(conv(&enc.conv2, 2), &[X], X, Origin::Exact);
    e.push(Block::Gelu, &[X], X, Origin::Exact);
    e.push(Block::Transpose, &[X], X, Origin::Exact);
    e.push(Block::PosSlice(enc.embed_positions.clone()), &[X], X, Origin::Exact);
    for l in &enc.layers {
        e.push(Block::LayerNorm(l.self_attn_layer_norm.clone()), &[X], H, Origin::Exact);
        e.push(attn(&l.self_attn, AttnKind::Full, shape(c.encoder_attention_heads), 0), &[H], H, Origin::Exact);
        e.push(Block::Add, &[X, H], X, Origin::Exact);
        e.push(Block::LayerNorm(l.final_layer_norm.clone()), &[X], H, Origin::Exact);
        e.push(Block::Ffn(ffns.next().expect("one FFN per layer")), &[H], H, Origin::Exact);
        e.push(Block::Add, &[X, H], X, Origin::Exact);
    }
    e.push(Block::LayerNorm(enc.layer_norm.clone()), &[X], X, Origin::Exact);
    e.finalize().expect("the whisper encoder graph is well-formed");

    let mut g = Graph::new(Modality::CausalLm, d, c.vocab_size, vec![c.eos_token_id]);
    g.max_positions = Some(c.max_target_positions);
    let ds = shape(c.decoder_attention_heads);
    g.push(Block::Embed(dec.embed_tokens.clone()), &[], X, Origin::Exact);
    g.push(Block::PosSlice(dec.embed_positions.clone()), &[X], X, Origin::Exact);
    for l in &dec.layers {
        let kv = g.new_state(StateKind::Kv);
        let mem = g.new_state(StateKind::Memory);
        g.push(Block::LayerNorm(l.self_attn_layer_norm.clone()), &[X], H, Origin::Exact);
        g.push(attn(&l.self_attn, AttnKind::Causal, ds, kv), &[H], H, Origin::Exact);
        g.push(Block::Add, &[X, H], X, Origin::Exact);
        let ln = l.encoder_attn_layer_norm.as_ref().expect("decoder block has cross-attention norm");
        let ca = l.encoder_attn.as_ref().expect("decoder block has cross-attention");
        g.push(Block::LayerNorm(ln.clone()), &[X], H, Origin::Exact);
        g.push(attn(ca, AttnKind::Cross { memory: mem }, ds, 0), &[H], H, Origin::Exact);
        g.push(Block::Add, &[X, H], X, Origin::Exact);
        g.push(Block::LayerNorm(l.final_layer_norm.clone()), &[X], H, Origin::Exact);
        g.push(Block::Ffn(ffns.next().expect("one FFN per layer")), &[H], H, Origin::Exact);
        g.push(Block::Add, &[X, H], X, Origin::Exact);
    }
    g.push(Block::LayerNorm(dec.layer_norm.clone()), &[X], X, Origin::Exact);
    g.push(Block::Head(Head::Tied), &[X], X, Origin::Exact);
    g.finalize().expect("the whisper decoder graph is well-formed");
    (e, g)
}
