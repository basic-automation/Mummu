//! Graphs from the encoders whose loaders are their own: a BERT sentence
//! encoder and Whisper. Weights are never re-parsed — the loader's `nn`
//! modules are handed to the nodes (a module clone shares its tensors). Every
//! language model is built by [`super::build`].

use super::ir::{AttnKind, Block, Graph, Head, Modality, Origin, StateKind};
use crate::models::minilm::LoadedMiniLm;
use crate::nn::{GqaAttention, HeadShape};

/// The residual stream.
const X: usize = 0;
/// The branch being computed.
const H: usize = 1;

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
