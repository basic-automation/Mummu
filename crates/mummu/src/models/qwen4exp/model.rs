//! The qwen4exp causal LM: the trunk assembled from the building blocks
//! (hyper-connections, PLE, routed experts) and the reused qwen35 Gated
//! `DeltaNet` / gated attention, plus the streaming GGUF loader.
//!
//! Forward (llama.cpp `src/models/qwen4exp.cpp`, `graph::graph`):
//!
//! ```text
//! res = H copies of token_embd[ids]                      [b, t, H·E], stream-major
//! for L in 0..48:
//!     if L is the PLE layer:  res = PLE(res, ple_emb(ids))
//!     m, inj = hc_attn.mix(res);  res = combine(res, GDN(m) or ATTN(m), inj)
//!     m, inj = hc_ffn.mix(res);   res = combine(res, MOE(m), inj)
//! logits = output · output_hc.mix(res)[last token]        (the final mixer IS the output norm)
//! MOE(m) = routed_top10(m) + shared(m) · sigmoid(ffn_gate_inp_shexp · m)
//! ```
//!
//! **Placement (milestone 1).** Everything that is not an expert bank or the
//! PLE table is dequantized to f32 on the flex device (~20 GB). The 144
//! expert banks (~77 GB quantized) stay on disk and are served per call by
//! [`RoutedExperts`]; the 28.8 GB PLE table likewise by [`PleTable`]. The
//! loader streams one trunk tensor at a time, so peak memory is the finished
//! trunk plus one f32 tensor.
//!
//! **Sparse attention.** Each attention layer runs behind the shared QSA
//! indexer block ([`crate::nn::qsa`]) on the graph. Within
//! [`Qwen4expConfig::dense_attention_limit`] tokens it keeps every cell, so
//! the hand-written reference forward (dense, test-only) still matches
//! there.

use std::collections::HashMap;
use std::path::Path;

use burn::module::Param;
use burn::nn::{Embedding, Linear};
use burn::tensor::{Device, Tensor};
#[cfg(test)]
use burn::tensor::{Int, TensorData, activation};

use super::Qwen4expConfig;
use super::experts::{self, RoutedExperts};
use crate::nn::hyper::HyperConnection;
use crate::nn::ple::{PLE_TABLE_TENSOR, PleBlock, PleConvState, PleHash, PleInput, PleTable, PleWeights};
#[cfg(test)]
use crate::onboard::teacher;
use crate::gguf::GgufFile;
use crate::import::ImportError;
use crate::models::CausalLm;
use crate::import::{device_tensor, linear_weight};
use crate::nn::{
    DeltaState, GatedDeltaNet, GatedDeltaNetConfig, GqaAttention, HybridCache,
};
use crate::nn::SwiGluMlp;
#[cfg(test)]
use crate::nn::{PositionTables, causal_mask, linear2, rope_tables};
use crate::quant::QuantPolicy;

// ---- Trace (parity debugging) ------------------------------------------------

#[cfg(test)]
use crate::onboard::diag::{trace_enabled, trace3};

// ---- The trunk tensor map ----------------------------------------------------

/// How a trunk tensor's f32 values become a device parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `token_embd`: row-major `[vocab, E]`, kept float for the gather.
    Embedding,
    /// A projection: GGUF row-major `[out, in]` → burn `[in, out]`.
    Linear,
    /// A 1-D vector (norm gammas, `ssm_a`, `ssm_dt`, the shared gate).
    Vector,
    /// `ssm_conv1d`: ggml `[k, channels]` → burn Conv1d `[channels, 1, k]`
    /// (the same bytes, as qwen35's map).
    DeltaConv,
    /// `ple_conv1d`: the flat ggml order kept as is (tap `k` of channel `c`
    /// at `k + kernel·c`), which is what [`PleBlock`] indexes.
    FlatKernel,
}

/// One trunk tensor the architecture requires: its GGUF name, ggml `ne`,
/// and how it is ingested. The single source of truth for the loader's
/// shape check, its completeness count, and the toy model's weights.
#[derive(Debug, Clone)]
struct TrunkSpec {
    name: String,
    ne: Vec<u64>,
    kind: Kind,
}

/// The token mixer's tensors of block `layer`: gated attention on an
/// attention layer, Gated `DeltaNet` otherwise (the same names and shapes
/// as qwen35's).
fn mixer_specs(cfg: &Qwen4expConfig, layer: usize, push: &mut impl FnMut(String, Vec<u64>, Kind)) {
    let as_u64 = |v: usize| v as u64;
    let e = as_u64(cfg.hidden_size);
    let blk = |field: &str| format!("blk.{layer}.{field}");
    if cfg.is_attention(layer) {
        let (nh, nkv, hd) = (
            as_u64(cfg.num_attention_heads),
            as_u64(cfg.num_key_value_heads),
            as_u64(cfg.head_dim),
        );
        push(blk("attn_q.weight"), vec![e, 2 * nh * hd], Kind::Linear);
        push(blk("attn_k.weight"), vec![e, nkv * hd], Kind::Linear);
        push(blk("attn_v.weight"), vec![e, nkv * hd], Kind::Linear);
        push(blk("attn_output.weight"), vec![nh * hd, e], Kind::Linear);
        push(blk("attn_q_norm.weight"), vec![hd], Kind::Vector);
        push(blk("attn_k_norm.weight"), vec![hd], Kind::Vector);
        // The QSA indexer (every attention layer carries one).
        let (ih, id) = (as_u64(cfg.indexer_head_count), as_u64(cfg.indexer_key_length));
        push(blk("indexer.q_proj.weight"), vec![e, ih * id], Kind::Linear);
        push(blk("indexer.k_proj.weight"), vec![e, id], Kind::Linear);
        push(blk("indexer.q_norm.weight"), vec![id], Kind::Vector);
        push(blk("indexer.k_norm.weight"), vec![id], Kind::Vector);
    } else {
        let (nv, ds, di) = (
            as_u64(cfg.n_v_heads),
            as_u64(cfg.d_state),
            as_u64(cfg.d_inner),
        );
        let conv = as_u64(cfg.conv_dim());
        push(blk("attn_qkv.weight"), vec![e, conv], Kind::Linear);
        push(blk("attn_gate.weight"), vec![e, di], Kind::Linear);
        push(
            blk("ssm_conv1d.weight"),
            vec![as_u64(cfg.conv_kernel), conv],
            Kind::DeltaConv,
        );
        push(blk("ssm_dt.bias"), vec![nv], Kind::Vector);
        push(blk("ssm_a"), vec![nv], Kind::Vector);
        push(blk("ssm_beta.weight"), vec![e, nv], Kind::Linear);
        push(blk("ssm_alpha.weight"), vec![e, nv], Kind::Linear);
        push(blk("ssm_norm.weight"), vec![ds], Kind::Vector);
        push(blk("ssm_out.weight"), vec![di, e], Kind::Linear);
    }
}

/// Every trunk tensor `cfg` requires, in a stable order.
fn trunk_specs(cfg: &Qwen4expConfig) -> Vec<TrunkSpec> {
    let as_u64 = |v: usize| v as u64;
    let (e, h, r) = (
        as_u64(cfg.hidden_size),
        as_u64(cfg.hyper_connection_count),
        as_u64(cfg.hyper_connection_low_rank),
    );
    let he = h * e;
    let mut out = Vec::new();
    let mut push = |name: String, ne: Vec<u64>, kind: Kind| out.push(TrunkSpec { name, ne, kind });
    push(
        "token_embd.weight".into(),
        vec![e, as_u64(cfg.vocab_size)],
        Kind::Embedding,
    );
    push(
        "output.weight".into(),
        vec![e, as_u64(cfg.vocab_size)],
        Kind::Linear,
    );
    push("output_hc_norm.weight".into(), vec![he], Kind::Vector);
    push("output_hc_down.weight".into(), vec![he, r], Kind::Linear);
    push("output_hc_up.weight".into(), vec![r, he], Kind::Linear);
    for layer in 0..cfg.num_layers + cfg.mtp_layers {
        let blk = |field: &str| format!("blk.{layer}.{field}");
        if layer >= cfg.num_layers {
            // The MTP head's own tensors (llama.cpp `nextn`).
            push(blk("nextn.eh_proj.weight"), vec![2 * e, e], Kind::Linear);
            push(blk("nextn.enorm.weight"), vec![e], Kind::Vector);
            push(blk("nextn.hnorm.weight"), vec![he], Kind::Vector);
            push(blk("nextn.hc_head_norm.weight"), vec![he], Kind::Vector);
            push(blk("nextn.hc_head_down.weight"), vec![he, r], Kind::Linear);
            push(blk("nextn.hc_head_up.weight"), vec![r, he], Kind::Linear);
        }
        for side in ["attn", "ffn"] {
            push(
                blk(&format!("hc_{side}_norm.weight")),
                vec![he],
                Kind::Vector,
            );
            push(
                blk(&format!("hc_{side}_down.weight")),
                vec![he, r],
                Kind::Linear,
            );
            push(
                blk(&format!("hc_{side}_up.weight")),
                vec![r, he],
                Kind::Linear,
            );
            push(
                blk(&format!("hc_{side}_inject.weight")),
                vec![he, h],
                Kind::Linear,
            );
        }
        let shared = as_u64(cfg.expert_shared_ffn_size);
        push(
            blk("ffn_gate_inp.weight"),
            vec![e, as_u64(cfg.expert_count)],
            Kind::Linear,
        );
        push(blk("ffn_gate_inp_shexp.weight"), vec![e], Kind::Vector);
        push(blk("ffn_gate_shexp.weight"), vec![e, shared], Kind::Linear);
        push(blk("ffn_up_shexp.weight"), vec![e, shared], Kind::Linear);
        push(blk("ffn_down_shexp.weight"), vec![shared, e], Kind::Linear);
        mixer_specs(cfg, layer, &mut push);
        if cfg.ple_layers.contains(&layer) {
            let e_ple = as_u64(cfg.ple_embed_width());
            push(blk("ple_key.weight"), vec![e_ple, he], Kind::Linear);
            push(blk("ple_value.weight"), vec![e_ple, e], Kind::Linear);
            push(
                blk("ple_conv1d.weight"),
                vec![as_u64(cfg.ple_conv_kernel), he],
                Kind::FlatKernel,
            );
            for n in ["key", "query", "conv"] {
                push(blk(&format!("ple_norm_{n}.weight")), vec![he], Kind::Vector);
            }
        }
    }
    out
}

/// What the loader does with a GGUF tensor that is not a trunk tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NonTrunk {
    /// Served on demand from the shards: the routed expert banks
    /// ([`RoutedExperts`]) and the PLE table ([`PleTable`]). Never loaded —
    /// together they are ~106 GB of the 111 GB file.
    Served,
}

/// The trunk tensors a FUSED file tensor splits into, in row order (each
/// part's output-row count), or `None` when `name` is not a fused form.
///
/// Newer files store some projection pairs as one matrix whose output rows
/// are the parts concatenated (llama.cpp `create_merged`): the HC
/// `down_inject` (down rows, then the `H` inject rows — both carry the same
/// `1/H` scale the unfused forward applies, so a row split is exact), the
/// `DeltaNet` `attn_qkv_gate` (qkv, then the z gate), and
/// `ssm_beta_alpha` (beta, then alpha).
fn fused_parts(name: &str, cfg: &Qwen4expConfig) -> Option<Vec<(String, usize)>> {
    let rest = name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= cfg.num_layers + cfg.mtp_layers {
        return None;
    }
    let blk = |f: &str| format!("blk.{layer}.{f}");
    let (r, h) = (cfg.hyper_connection_low_rank, cfg.hyper_connection_count);
    match field {
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
            let side = if field.starts_with("hc_attn") { "attn" } else { "ffn" };
            Some(vec![
                (blk(&format!("hc_{side}_down.weight")), r),
                (blk(&format!("hc_{side}_inject.weight")), h),
            ])
        }
        "attn_qkv_gate.weight" if !cfg.is_attention(layer) => Some(vec![
            (blk("attn_qkv.weight"), cfg.conv_dim()),
            (blk("attn_gate.weight"), cfg.d_inner),
        ]),
        "ssm_beta_alpha.weight" if !cfg.is_attention(layer) => Some(vec![
            (blk("ssm_beta.weight"), cfg.n_v_heads),
            (blk("ssm_alpha.weight"), cfg.n_v_heads),
        ]),
        _ => None,
    }
}

/// Classify a non-trunk GGUF tensor name, or `None` when the architecture
/// has no place for it (a loud load error).
fn non_trunk(name: &str, cfg: &Qwen4expConfig) -> Option<NonTrunk> {
    if name == PLE_TABLE_TENSOR {
        return (!cfg.ple_layers.is_empty()).then_some(NonTrunk::Served);
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= cfg.num_layers + cfg.mtp_layers {
        return None;
    }
    match field {
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            Some(NonTrunk::Served)
        }
        _ => None,
    }
}

/// A trunk tensor on the device in its final form.
enum Loaded {
    T1(Tensor<1>),
    T2(Tensor<2>),
    T3(Tensor<3>),
}

/// A spec's ggml `ne` as `usize` dims, or which spec does not fit.
fn spec_dims(spec: &TrunkSpec) -> Result<Vec<usize>, String> {
    spec.ne
        .iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| format!("{}: ne {:?} does not fit usize", spec.name, spec.ne))
        })
        .collect()
}

/// Turn one trunk tensor's f32 values (ggml order, as
/// [`GgufFile::read_tensor_f32`] returns them) into its device parameter.
fn ingest(spec: &TrunkSpec, values: Vec<f32>, device: &Device) -> Result<Loaded, String> {
    let dims = spec_dims(spec)?;
    let n: usize = dims.iter().product();
    if values.len() != n {
        return Err(format!(
            "{}: {} values for ne {:?}",
            spec.name,
            values.len(),
            spec.ne
        ));
    }
    Ok(match (spec.kind, dims.as_slice()) {
        (Kind::Embedding, &[e, vocab]) => {
            Loaded::T2(device_tensor::<2>(values, [vocab, e], device))
        }
        (Kind::Linear, &[inp, out]) => Loaded::T2(linear_weight(
            values,
            &[out, inp],
            QuantPolicy::Off,
            device,
        )?),
        (Kind::Vector, &[len]) => Loaded::T1(device_tensor::<1>(values, [len], device)),
        (Kind::DeltaConv, &[k, ch]) => Loaded::T3(device_tensor::<3>(values, [ch, 1, k], device)),
        (Kind::FlatKernel, &[k, ch]) => Loaded::T1(device_tensor::<1>(values, [k * ch], device)),
        (kind, _) => {
            return Err(format!(
                "{}: ne {:?} does not fit {kind:?}",
                spec.name, spec.ne
            ));
        }
    })
}

/// Trunk tensors by GGUF name, consumed as the model is assembled.
struct TrunkWeights(HashMap<String, Loaded>);

impl TrunkWeights {
    fn take(&mut self, name: &str) -> Result<Loaded, String> {
        self.0
            .remove(name)
            .ok_or_else(|| format!("trunk tensor {name} was not loaded"))
    }
    fn t1(&mut self, name: &str) -> Result<Tensor<1>, String> {
        match self.take(name)? {
            Loaded::T1(t) => Ok(t),
            _ => Err(format!("{name} is not 1-D")),
        }
    }
    fn t2(&mut self, name: &str) -> Result<Tensor<2>, String> {
        match self.take(name)? {
            Loaded::T2(t) => Ok(t),
            _ => Err(format!("{name} is not 2-D")),
        }
    }
    fn t3(&mut self, name: &str) -> Result<Tensor<3>, String> {
        match self.take(name)? {
            Loaded::T3(t) => Ok(t),
            _ => Err(format!("{name} is not 3-D")),
        }
    }
    fn linear(&mut self, name: &str) -> Result<Linear, String> {
        Ok(Linear {
            weight: Param::from_tensor(self.t2(name)?),
            bias: None,
        })
    }
}

// ---- The model -----------------------------------------------------------------

/// One block of the trunk.
///
/// The two hyper-connection mixers, exactly one token mixer (gated attention
/// or Gated `DeltaNet`), the PLE block on the PLE layer, and the `MoE`'s
/// trunk half (router + shared expert; the routed experts live in
/// [`RoutedExperts`]).
#[derive(Debug)]
pub struct Qwen4expLayer {
    pub hc_attn: HyperConnection,
    pub hc_ffn: HyperConnection,
    pub self_attn: Option<GqaAttention>,
    /// The QSA indexer ahead of `self_attn` (attention layers with a
    /// non-zero compress ratio).
    pub indexer: Option<std::sync::Arc<crate::nn::qsa::QsaIndexer>>,
    pub linear_attn: Option<GatedDeltaNet>,
    pub ple: Option<PleBlock>,
    /// `E → n_experts` router logits (`ffn_gate_inp`, F32 in the file).
    pub router: Linear,
    /// The shared expert: the one `SwiGLU` block every model's FFN runs.
    pub shared: SwiGluMlp,
    /// `ffn_gate_inp_shexp`: a VECTOR, one sigmoid gate per token
    /// (`sigmoid(dot(v, m))`), not a projection.
    pub shared_expert_gate: Param<Tensor<1>>,
}

/// The trunk: embedding, blocks, the output mixer (which is the final norm)
/// and the untied head.
#[derive(Debug)]
pub struct Qwen4exp {
    pub embed_tokens: Embedding,
    pub layers: Vec<Qwen4expLayer>,
    /// The multi-token-prediction blocks (`nextn`), block `num_layers + i`
    /// (their routed experts are pool rows `num_layers + i`).
    pub mtp: Vec<Qwen4expMtp>,
    pub output_hc: HyperConnection,
    pub lm_head: Linear,
}


/// One MTP block: `eh_proj(cat(enorm(embed(tok)), hnorm(h)_s))` per stream,
/// a full trunk-shaped attention block, then its own HC head mixer into the
/// shared lm head (llama.cpp `graph_mtp`).
#[derive(Debug)]
pub struct Qwen4expMtp {
    pub block: Qwen4expLayer,
    /// `2E → E`.
    pub eh_proj: Linear,
    pub enorm: Tensor<1>,
    /// Over the whole `H·E` residual row.
    pub hnorm: Tensor<1>,
    pub head_hc: HyperConnection,
}

/// A loaded qwen4exp: trunk, config, and the on-demand stores.
pub struct LoadedQwen4exp {
    pub model: Qwen4exp,
    pub config: Qwen4expConfig,
    /// [`Qwen4expConfig::gdn`], built once (sigmoid `DeltaNet` gate).
    pub gdn: GatedDeltaNetConfig,
    pub experts: std::sync::Arc<RoutedExperts>,
    /// The shared MoE path over `experts` (router top-k cap, hot/cold
    /// placement, one execution path with every other MoE).
    pub pool: std::sync::Arc<crate::nn::ExpertPool>,
    /// `None` only for a header without PLE.
    pub ple: Option<std::sync::Arc<PleInput>>,
    /// The onboarded graph (built on first use; shares these weights) —
    /// the path every forward runs.
    pub graph: std::sync::OnceLock<crate::onboard::Graph>,
    /// The MTP block's graph (built on first use; `None` without MTP).
    pub mtp_graph: std::sync::OnceLock<Option<crate::onboard::Graph>>,
}

impl std::fmt::Debug for LoadedQwen4exp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedQwen4exp").field("config", &self.config).finish_non_exhaustive()
    }
}

impl LoadedQwen4exp {
    /// The model as an onboarded graph.
    pub fn onboarded(&self) -> &crate::onboard::Graph {
        self.graph.get_or_init(|| crate::onboard::ingest::qwen4exp(self))
    }
}

/// Per-generation state: one KV cache or `DeltaNet` state per layer, the PLE
/// conv history (9 columns of `H·E`), the last `ngram-1` token ids the PLE
/// hash reads, and how many tokens have been consumed.
pub struct Qwen4expCache {
    pub layers: Vec<HybridCache>,
    pub ple_conv: Option<PleConvState>,
    pub ple_history: Vec<u32>,
    /// One QSA indexer state per indexed attention layer, in layer order.
    pub index: Vec<crate::nn::qsa::QsaState>,
    /// The last forward's trunk residual rows `[rows, H·E]` (only with MTP
    /// blocks: the MTP drafter's `h`).
    pub hidden: Option<Tensor<2>>,
    pub position: usize,
}

/// The on-demand stores must describe the same model as `cfg`: the expert
/// banks' geometry, and the PLE hash/table only where the config has a PLE
/// layer.
fn check_stores(
    cfg: &Qwen4expConfig,
    experts: &RoutedExperts,
    ple: Option<&PleInput>,
) -> Result<(), String> {
    let e = cfg.hidden_size;
    if experts.n_layers() != cfg.num_layers + cfg.mtp_layers
        || experts.n_experts() != cfg.expert_count
        || experts.hidden_size() != e
        || experts.ffn_size() != cfg.expert_ffn_size
    {
        return Err(format!(
            "expert store is {} layers x {} experts ({} -> {}), config wants {} x {} ({e} -> {})",
            experts.n_layers(),
            experts.n_experts(),
            experts.hidden_size(),
            experts.ffn_size(),
            cfg.num_layers + cfg.mtp_layers,
            cfg.expert_count,
            cfg.expert_ffn_size
        ));
    }
    match (ple, cfg.ple_layers.is_empty()) {
        (Some(p), false) => {
            if p.hash.n_heads() * p.table.row_width() != cfg.ple_embed_width()
                || p.hash.eos != cfg.ple_eos_token_id
            {
                return Err(format!(
                    "PLE store ({} heads x {} wide, eos {}) disagrees with the config ({} wide, eos {})",
                    p.hash.n_heads(),
                    p.table.row_width(),
                    p.hash.eos,
                    cfg.ple_embed_width(),
                    cfg.ple_eos_token_id
                ));
            }
            Ok(())
        }
        (None, true) => Ok(()),
        _ => Err("PLE store presence disagrees with qwen4exp.ple.layers".into()),
    }
}

/// Layer `layer`'s token mixer from its trunk tensors: gated attention on
/// an attention layer, Gated `DeltaNet` otherwise.
fn token_mixer(
    cfg: &Qwen4expConfig,
    weights: &mut TrunkWeights,
    layer: usize,
    device: &Device,
) -> Result<(Option<GqaAttention>, Option<GatedDeltaNet>), String> {
    let blk = |field: &str| format!("blk.{layer}.{field}");
    if cfg.is_attention(layer) {
        // `init` is lazy (burn params initialize on first read), so the
        // placeholders cost nothing before being replaced.
        let mut attn = cfg.attention().init(device);
        attn.q_proj = weights.linear(&blk("attn_q.weight"))?;
        attn.k_proj = weights.linear(&blk("attn_k.weight"))?;
        attn.v_proj = weights.linear(&blk("attn_v.weight"))?;
        attn.o_proj = weights.linear(&blk("attn_output.weight"))?;
        attn.q_norm.as_mut().expect("qk-normed").gamma =
            Param::from_tensor(weights.t1(&blk("attn_q_norm.weight"))?);
        attn.k_norm.as_mut().expect("qk-normed").gamma =
            Param::from_tensor(weights.t1(&blk("attn_k_norm.weight"))?);
        Ok((Some(attn), None))
    } else {
        // Built through `init` for the conv's causal padding (see its
        // docs); only the weights are replaced.
        let mut delta = GatedDeltaNet::init(&cfg.gdn(), device);
        delta.qkv_proj = weights.linear(&blk("attn_qkv.weight"))?;
        delta.z_proj = weights.linear(&blk("attn_gate.weight"))?;
        delta.beta_proj = weights.linear(&blk("ssm_beta.weight"))?;
        delta.alpha_proj = weights.linear(&blk("ssm_alpha.weight"))?;
        delta.dt_bias = Param::from_tensor(weights.t1(&blk("ssm_dt.bias"))?);
        delta.a = Param::from_tensor(weights.t1(&blk("ssm_a"))?);
        delta.conv1d.weight = Param::from_tensor(weights.t3(&blk("ssm_conv1d.weight"))?);
        delta.norm.gamma = Param::from_tensor(weights.t1(&blk("ssm_norm.weight"))?);
        delta.out_proj = weights.linear(&blk("ssm_out.weight"))?;
        Ok((None, Some(delta)))
    }
}

/// Layer `layer`'s QSA indexer: its four tensors are consumed on every
/// attention layer, the block built where the compress ratio is non-zero.
fn indexer(
    cfg: &Qwen4expConfig,
    weights: &mut TrunkWeights,
    layer: usize,
) -> Result<Option<std::sync::Arc<crate::nn::qsa::QsaIndexer>>, String> {
    if !cfg.is_attention(layer) {
        return Ok(None);
    }
    let blk = |field: &str| format!("blk.{layer}.{field}");
    let host = |t: Tensor<1>| t.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e| format!("{e:?}"));
    let q_proj = weights.linear(&blk("indexer.q_proj.weight"))?;
    let k_proj = weights.linear(&blk("indexer.k_proj.weight"))?;
    let q_norm = host(weights.t1(&blk("indexer.q_norm.weight"))?)?;
    let k_norm = host(weights.t1(&blk("indexer.k_norm.weight"))?)?;
    let ratio = cfg.compress_ratio(layer);
    if ratio == 0 {
        return Ok(None);
    }
    Ok(Some(std::sync::Arc::new(crate::nn::qsa::QsaIndexer {
        q_proj,
        k_proj,
        q_norm,
        k_norm,
        heads: cfg.indexer_head_count,
        dim: cfg.indexer_key_length,
        ratio,
        top_k: cfg.indexer_top_k,
        rope_dim: cfg.rope_dim,
        theta: cfg.rope_theta,
        #[allow(clippy::cast_possible_truncation)]
        eps: cfg.rms_norm_eps as f32,
    })))
}

/// Layer `layer`'s PLE block, when the config puts one there.
fn ple_block(
    cfg: &Qwen4expConfig,
    weights: &mut TrunkWeights,
    layer: usize,
) -> Result<Option<PleBlock>, String> {
    if !cfg.ple_layers.contains(&layer) {
        return Ok(None);
    }
    let blk = |field: &str| format!("blk.{layer}.{field}");
    Ok(Some(PleBlock::from_weights(
        PleWeights {
            key: weights.t2(&blk("ple_key.weight"))?,
            value: weights.t2(&blk("ple_value.weight"))?,
            norm_key: weights.t1(&blk("ple_norm_key.weight"))?,
            norm_query: weights.t1(&blk("ple_norm_query.weight"))?,
            norm_conv: weights.t1(&blk("ple_norm_conv.weight"))?,
            conv: weights.t1(&blk("ple_conv1d.weight"))?,
        },
        cfg.hidden_size,
        cfg.hyper_connection_count,
        cfg.ple_conv_kernel,
        // Dilation is the n-gram size in both references.
        cfg.ple_ngram_size,
        cfg.rms_norm_eps,
    )))
}

/// Assemble the model from ingested trunk tensors. Consumes every entry;
/// a leftover is an error (it would be a silently ignored weight).
fn assemble(
    cfg: &Qwen4expConfig,
    mut weights: TrunkWeights,
    experts: RoutedExperts,
    ple: Option<PleInput>,
    device: &Device,
) -> Result<LoadedQwen4exp, String> {
    cfg.validate()?;
    let (e, h, eps) = (
        cfg.hidden_size,
        cfg.hyper_connection_count,
        cfg.rms_norm_eps,
    );
    let hc =
        |w: &mut TrunkWeights, prefix: &str, inject: bool| -> Result<HyperConnection, String> {
            Ok(HyperConnection::from_weights(
                w.t1(&format!("{prefix}_norm.weight"))?,
                w.t2(&format!("{prefix}_down.weight"))?,
                w.t2(&format!("{prefix}_up.weight"))?,
                if inject {
                    Some(w.t2(&format!("{prefix}_inject.weight"))?)
                } else {
                    None
                },
                e,
                h,
                eps,
            ))
        };
    check_stores(cfg, &experts, ple.as_ref())?;

    let mut layers = Vec::with_capacity(cfg.num_layers + cfg.mtp_layers);
    let mut mtp_parts = Vec::with_capacity(cfg.mtp_layers);
    for layer in 0..cfg.num_layers + cfg.mtp_layers {
        let blk = |field: &str| format!("blk.{layer}.{field}");
        if layer >= cfg.num_layers {
            let vec = |w: &mut TrunkWeights, n: &str| -> Result<Tensor<1>, String> { w.t1(&blk(n)) };
            let enorm = vec(&mut weights, "nextn.enorm.weight")?;
            let hnorm = vec(&mut weights, "nextn.hnorm.weight")?;
            mtp_parts.push((
                weights.linear(&blk("nextn.eh_proj.weight"))?,
                enorm,
                hnorm,
                hc(&mut weights, &blk("nextn.hc_head"), false)?,
            ));
        }
        let hc_attn = hc(&mut weights, &blk("hc_attn"), true)?;
        let hc_ffn = hc(&mut weights, &blk("hc_ffn"), true)?;
        let (self_attn, linear_attn) = token_mixer(cfg, &mut weights, layer, device)?;
        let ple = ple_block(cfg, &mut weights, layer)?;
        let indexer = indexer(cfg, &mut weights, layer)?;
        layers.push(Qwen4expLayer {
            hc_attn,
            hc_ffn,
            self_attn,
            indexer,
            linear_attn,
            ple,
            router: weights.linear(&blk("ffn_gate_inp.weight"))?,
            shared: SwiGluMlp {
                gate_proj: weights.linear(&blk("ffn_gate_shexp.weight"))?,
                up_proj: weights.linear(&blk("ffn_up_shexp.weight"))?,
                down_proj: weights.linear(&blk("ffn_down_shexp.weight"))?,
            },
            shared_expert_gate: Param::from_tensor(weights.t1(&blk("ffn_gate_inp_shexp.weight"))?),
        });
    }
    let shared: Vec<SwiGluMlp> = layers.iter().map(|l| l.shared.clone()).collect();
    let mtp: Vec<Qwen4expMtp> = layers
        .split_off(cfg.num_layers)
        .into_iter()
        .zip(mtp_parts)
        .map(|(block, (eh_proj, enorm, hnorm, head_hc))| Qwen4expMtp { block, eh_proj, enorm, hnorm, head_hc })
        .collect();
    let model = Qwen4exp {
        embed_tokens: Embedding {
            weight: Param::from_tensor(weights.t2("token_embd.weight")?),
        },
        layers,
        mtp,
        output_hc: hc(&mut weights, "output_hc", false)?,
        lm_head: weights.linear("output.weight")?,
    };
    if !weights.0.is_empty() {
        let mut left: Vec<_> = weights.0.keys().cloned().collect();
        left.sort();
        return Err(format!(
            "trunk tensors loaded but never assembled: {left:?}"
        ));
    }
    let experts = std::sync::Arc::new(experts);
    let pool = std::sync::Arc::new(experts::expert_pool(&experts, &shared));
    Ok(LoadedQwen4exp {
        model,
        config: cfg.clone(),
        gdn: cfg.gdn(),
        experts,
        pool,
        ple: ple.map(std::sync::Arc::new),
        graph: std::sync::OnceLock::new(),
        mtp_graph: std::sync::OnceLock::new(),
    })
}

/// Load a qwen4exp split GGUF from its FIRST shard onto `device`.
///
/// Streams the trunk: each of the 1031 trunk tensors is dequantized to f32
/// ([`GgufFile::read_tensor_f32`]), shape-checked against [`trunk_specs`],
/// moved to the device and assembled, so peak memory is the f32 trunk
/// (~20 GB) plus one tensor. The 144 expert banks and the PLE table are
/// opened as on-demand stores; MTP blocks are left to the drafter.
/// Completeness is enforced both ways: an unknown file tensor is an error,
/// and every required trunk tensor must arrive exactly once.
///
/// The routed-expert f32 cache size comes from
/// [`experts::CACHE_ENV`] (default [`experts::DEFAULT_CACHE_GB`] GiB).
///
/// # Errors
///
/// An [`ImportError::Parse`] naming `first_shard` for: a split set that
/// does not open or parse; a header [`Qwen4expConfig::from_gguf`] refuses;
/// a trunk tensor whose `ne` differs from the architecture's, appears
/// twice, or does not read/dequantize; a tensor the architecture has no
/// place for; a trunk or served tensor that is missing; expert banks or a
/// PLE table/hash that do not open; or stores and weights that
/// [`assemble`] cannot reconcile.
pub fn load_from_gguf(first_shard: &Path, device: &Device) -> Result<LoadedQwen4exp, ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: first_shard.to_path_buf(),
        reason,
    };
    let f = GgufFile::open_sharded(first_shard).map_err(|e| parse(e.to_string()))?;
    let config = Qwen4expConfig::from_gguf(&f).map_err(parse)?;
    let specs: HashMap<String, TrunkSpec> = trunk_specs(&config)
        .into_iter()
        .map(|s| (s.name.clone(), s))
        .collect();

    let mut loaded: HashMap<String, Loaded> = HashMap::with_capacity(specs.len());
    let (mut served, mut fused) = (0usize, 0usize);
    for info in &f.tensors {
        if let Some(spec) = specs.get(&info.name) {
            if info.dims != spec.ne {
                return Err(parse(format!(
                    "{}: ne {:?}, the architecture needs {:?}",
                    info.name, info.dims, spec.ne
                )));
            }
            if spec.kind == Kind::Linear && info.dtype != crate::gguf::GgmlType::F32 {
                // `nn::refarith` needs each quantized linear's file dtype to
                // pick llama.cpp's activation grid; inert unless enabled.
                let dims = spec_dims(spec).map_err(parse)?;
                crate::nn::refarith::register_linear(dims[0], dims[1], info.dtype);
            }
            let values = f
                .read_tensor_f32(&info.name)
                .map_err(|e| parse(e.to_string()))?;
            let t = ingest(spec, values, device).map_err(parse)?;
            if loaded.insert(info.name.clone(), t).is_some() {
                return Err(parse(format!("{} appears twice", info.name)));
            }
            continue;
        }
        if let Some(parts) = fused_parts(&info.name, &config) {
            let rows: usize = parts.iter().map(|p| p.1).sum();
            let inp = usize::try_from(info.dims[0]).map_err(|e| parse(e.to_string()))?;
            if info.dims.len() != 2 || info.dims[1] != rows as u64 {
                return Err(parse(format!(
                    "{}: ne {:?}, the fused parts need [{inp}, {rows}]",
                    info.name, info.dims
                )));
            }
            let values = f
                .read_tensor_f32(&info.name)
                .map_err(|e| parse(e.to_string()))?;
            let mut at = 0;
            for (part, n) in parts {
                let spec = specs
                    .get(&part)
                    .ok_or_else(|| parse(format!("{}: part {part} is not a trunk tensor", info.name)))?;
                if spec.ne != [inp as u64, n as u64] {
                    return Err(parse(format!("{part}: fused part [{inp}, {n}] vs spec {:?}", spec.ne)));
                }
                if info.dtype != crate::gguf::GgmlType::F32 {
                    crate::nn::refarith::register_linear(inp, n, info.dtype);
                }
                let t = ingest(spec, values[at..at + inp * n].to_vec(), device).map_err(parse)?;
                at += inp * n;
                if loaded.insert(part.clone(), t).is_some() {
                    return Err(parse(format!("{part} appears twice")));
                }
            }
            fused += 1;
            continue;
        }
        match non_trunk(&info.name, &config) {
            Some(NonTrunk::Served) => served += 1,
            None => {
                return Err(parse(format!(
                    "unmapped tensor '{}' (ne {:?})",
                    info.name, info.dims
                )));
            }
        }
    }
    let want_served = 3 * (config.num_layers + config.mtp_layers) + usize::from(!config.ple_layers.is_empty());
    if loaded.len() != specs.len() || served != want_served {
        let mut missing: Vec<_> = specs
            .keys()
            .filter(|k| !loaded.contains_key(*k))
            .cloned()
            .collect();
        missing.sort();
        return Err(parse(format!(
            "GGUF supplied {} of {} trunk tensors (missing {missing:?}) and {served} of {want_served} served tensors",
            loaded.len(),
            specs.len()
        )));
    }
    debug_assert_eq!(
        loaded.len() - fused + served,
        f.tensors.len(),
        "every file tensor is accounted for"
    );

    let experts = RoutedExperts::open(&f, config.num_layers + config.mtp_layers, experts::cache_bytes_from_env())
        .map_err(parse)?;
    let ple = if config.ple_layers.is_empty() {
        None
    } else {
        let hash = PleHash::from_gguf(&f).map_err(parse)?;
        let table = PleTable::open(&f, hash.total_rows()).map_err(parse)?;
        Some(PleInput { hash, table })
    };
    let prompt = crate::tokenizer::tokenizer_from_gguf(&f)
        .ok()
        .and_then(|t| t.encode(crate::auto::LM_SAMPLE_TEXT, false).ok())
        .map(|e| e.get_ids().to_vec());
    let lm = assemble(&config, TrunkWeights(loaded), experts, ple, device).map_err(parse)?;
    match prompt {
        Some(p) if !p.is_empty() => {
            if let Err(e) = lm.auto_tune(crate::auto::file_id(first_shard), p, device) {
                eprintln!("[mummu] qwen4exp auto-tune skipped: {e}");
            }
        }
        _ => eprintln!("[mummu] qwen4exp: no GGUF tokenizer, auto-tune skipped"),
    }
    Ok(lm)
}

impl LoadedQwen4exp {
    /// Let [`crate::auto::tune_knobs`] pick, by sample quality and measured
    /// speed: the routed top-k (lossy) and hot/cold expert placement
    /// (lossless; on only when faster).
    ///
    /// # Errors
    /// The sample fails.
    pub fn auto_tune(&self, id: String, prompt: Vec<u32>, device: &Device) -> Result<Vec<usize>, String> {
        let store = std::sync::Arc::clone(&self.experts);
        let pool = std::sync::Arc::clone(&self.pool);
        let hot_pool = std::sync::Arc::clone(&self.pool);
        // Hotness: routing hits from the runs before placement is first
        // turned on (the exact sample and the top-k search), read once.
        let hits: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        let hot_id = id.clone();
        let place = move |s: usize| {
            let budget = hot_budget_bytes(store.dense_expert_bytes());
            let n_hot = if s == 0 { 0 } else { budget / store.dense_expert_bytes().max(1) };
            // Hotness persists with the choice, so a cached "on" places the
            // same set on the next load without re-sampling.
            let empty = Vec::new();
            let h = if s == 0 {
                &empty
            } else {
                hits.get_or_init(|| {
                    let key = format!("hot2-{hot_id}-{}", crate::persist::cpu_fingerprint());
                    let fresh = hot_pool.take_hits();
                    if fresh.iter().any(|x| *x > 0) {
                        if let Ok(j) = serde_json::to_string(&fresh) {
                            crate::persist::write(&key, &j);
                        }
                        fresh
                    } else {
                        crate::persist::read(&key)
                            .and_then(|j| serde_json::from_str(&j).ok())
                            .unwrap_or(fresh)
                    }
                })
            };
            // The row's last unit is the shared expert (resident, not a bank).
            let banked = store.n_experts();
            let promote = |l: usize, e: usize| -> Option<std::sync::Arc<dyn crate::nn::ExpertExec>> {
                if e >= banked {
                    return None;
                }
                experts::HotExpert::load(&store, l, e)
                    .ok()
                    .map(|x| std::sync::Arc::new(x) as std::sync::Arc<dyn crate::nn::ExpertExec>)
            };
            let demote = |l: usize, e: usize| -> Option<std::sync::Arc<dyn crate::nn::ExpertExec>> {
                if e >= banked {
                    return None;
                }
                Some(std::sync::Arc::new(experts::BankExpert {
                    store: std::sync::Arc::clone(&store),
                    layer: l,
                    expert: e,
                }))
            };
            hot_pool.place_hot(h, n_hot, &promote, &demote);
            hot_pool.set_cold_pool(if s == 0 { None } else { slow_cores_pool() });
        };
        let mut m = crate::auto::LmKnobs {
            model: self,
            id: format!("qwen4exp-{id}"),
            sample: crate::auto::LmSample::new(prompt, crate::auto::LM_SAMPLE_STEPS),
            device: device.clone(),
            knobs: vec![
                crate::auto::moe_top_k_knob(pool, self.config.expert_used_count),
                (crate::auto::Knob { name: "hot-placement".into(), settings: 2 }, Box::new(place)),
                crate::auto::prefetch_knob(std::sync::Arc::clone(&self.pool)),
            ],
        };
        crate::auto::tune_knobs(&mut m)
    }
}

/// Bytes the hot expert tier may hold: a quarter of `MemAvailable` (at least
/// one expert's worth when known), or [`experts::CACHE_ENV`] GiB when set
/// (debug override).
fn hot_budget_bytes(one: usize) -> usize {
    if std::env::var(experts::CACHE_ENV).is_ok() {
        return experts::cache_bytes_from_env();
    }
    crate::auto::mem_available_bytes()
        .map_or(0, |b| usize::try_from(b / 4).unwrap_or(usize::MAX))
        .max(one)
}

/// A pool over the CPUs slower than the fastest class (`None` when every
/// CPU is equally fast or frequencies are unreadable).
fn slow_cores_pool() -> Option<std::sync::Arc<rayon::ThreadPool>> {
    let freq = |c: usize| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    };
    let ranked = crate::backend::cpus_ranked();
    let top = freq(*ranked.first()?)?;
    let slow = ranked.iter().filter(|&&c| freq(c).is_some_and(|f| f < top)).count();
    (slow > 0)
        .then(|| crate::backend::slow_pool(slow).ok().map(std::sync::Arc::new))
        .flatten()
}

/// The hand-written forward the graph replaced — the parity reference
/// (and the home of the teacher-forced / trace diagnostics).
#[cfg(test)]
impl LoadedQwen4exp {
    /// The `MoE` block over the HC-mixed `m [b, t, E]`: routed top-k experts
    /// (host, from the banks) plus the sigmoid-gated shared expert.
    fn moe(&self, li: usize, layer: &Qwen4expLayer, mixed: Tensor<3>) -> Tensor<3> {
        let [b, t, e] = mixed.dims();
        let device = mixed.device();
        let host = |x: Tensor<3>| -> Vec<f32> {
            x.into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("activation readback")
        };
        // F32 router: a plain matmul (never activation-quantized, and its
        // 2560->512 shape collides with the Q8_0 attn_k/attn_v registry key).
        let logits = mixed
            .clone()
            .reshape([b * t, e])
            .matmul(layer.router.weight.val())
            .reshape([b, t, self.config.expert_count]);
        let logits = teacher::teach(&format!("ffn_moe_logits-{li}"), 0, logits);
        let logits = host(logits);
        if trace_enabled() {
            // The last token's routing, as llama.cpp's ffn_moe_topk /
            // ffn_moe_weights_norm print it (slot order, best first).
            let n_exp = self.config.expert_count;
            let last = &logits[(b * t - 1) * n_exp..];
            if let Ok(routing) = experts::route(last, 1, n_exp, self.config.expert_used_count) {
                let weights: Vec<String> =
                    routing.weights.iter().map(|v| format!("{v:.4}")).collect();
                eprintln!(
                    "[qwen4exp-trace] ffn_moe_topk-{li} last token: {:?} weights [{}]",
                    routing.ids,
                    weights.join(", ")
                );
            }
        }
        // One expert path: route (top-k, capped by the auto-tuned knob),
        // then the shared pool runs the experts wherever placement put them.
        let n_exp = self.config.expert_count;
        let k = self.pool.top_k(self.config.expert_used_count);
        let xs = host(mixed.clone());
        if self.pool.prefetching()
            && let Some(next) = self.model.layers.get(li + 1)
        {
            // Lookahead (auto knob): the next layer's router on this
            // layer's mixed state predicts its experts; read them ahead.
            let nl = mixed
                .clone()
                .reshape([b * t, e])
                .matmul(next.router.weight.val());
            let scores: Vec<f32> = activation::softmax(nl, 1)
                .sum_dim(0)
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .unwrap_or_default();
            self.pool.predict_and_stage(li + 1, &scores, k, self.pool.prefetch_budget(), &device);
        }
        let routed = experts::route(&logits, b * t, n_exp, k)
            .and_then(|r| experts::members(&r, n_exp))
            .map(|m| {
                self.pool.score_ran(li, &|x| m.get(x).is_some_and(|r| !r.is_empty()));
                self.pool.run_routed_host(li, &xs, b * t, e, &m)
            })
            .unwrap_or_else(|err| panic!("qwen4exp layer {li} routed experts: {err}"));
        let routed = Tensor::<3>::from_data(
            TensorData::new(routed, [b, t, e]),
            (&device, crate::backend::float_dtype(&device)),
        );
        let shared = layer.shared.forward(mixed.clone());
        let sgate = activation::sigmoid(
            mixed
                .reshape([b * t, e])
                .matmul(layer.shared_expert_gate.val().reshape([e, 1]))
                .reshape([b, t, 1]),
        );
        let sgate = teacher::teach(&format!("shared_expert_gate_sigmoid-{li}"), 0, sgate);
        let shared = shared.mul(sgate.clone());
        let routed = teacher::teach(&format!("ffn_moe_out-{li}"), 0, routed);
        let shared = teacher::teach(&format!("ffn_shexp_gated-{li}"), 0, shared);
        if trace_enabled() {
            trace3(&format!("ffn_moe_out-{li}"), &routed, 1);
            trace3(&format!("shared_expert_gate_sigmoid-{li}"), &sgate, 1);
            trace3(&format!("ffn_shexp_gated-{li}"), &shared, 1);
        }
        routed.add(shared)
    }

}

impl LoadedQwen4exp {
    /// The argument contract of one forward call, checked before any work.
    fn check_forward_args(&self, t: usize, past: usize, cache: &Qwen4expCache) {
        let cfg = &self.config;
        assert!(t >= 1, "qwen4exp forward: need at least one token");
        assert_eq!(
            cache.layers.len(),
            cfg.num_layers,
            "qwen4exp forward: cache has the wrong layer count"
        );
        // The PLE hash and conv history are positional state: a `past` that
        // disagrees with what the cache consumed would hash wrong n-grams.
        assert_eq!(
            past, cache.position,
            "qwen4exp forward: past {past} but the cache holds {} tokens",
            cache.position
        );
    }

    /// One forward through the graph over `cache` (its per-layer states,
    /// PLE history and position moved in and back out).
    fn forward_graph(&self, ids: &[u32], past: usize, cache: &mut Qwen4expCache, device: &Device, need_logits: bool) -> Option<Tensor<2>> {
        use crate::onboard::{NodeState, PleState};
        self.check_forward_args(ids.len(), past, cache);
        let g = self.onboarded();
        let mut states: Vec<NodeState> = cache
            .layers
            .drain(..)
            .map(|l| match l {
                HybridCache::Attn(kv) => NodeState::Kv(kv),
                HybridCache::Delta(d) => NodeState::Delta(d),
            })
            .collect();
        if self.ple.is_some() {
            states.push(NodeState::Ple(PleState { conv: cache.ple_conv.take(), history: std::mem::take(&mut cache.ple_history) }));
        }
        let n_index = self.model.layers.iter().filter(|l| l.indexer.is_some()).count();
        if cache.index.len() < n_index {
            cache.index.resize_with(n_index, Default::default);
        }
        states.extend(cache.index.drain(..).map(NodeState::Index));
        debug_assert_eq!(states.len(), g.state.len(), "qwen4exp cache matches the graph's state");
        let mut gc = crate::onboard::GraphCache { states, tap: None };
        let out = if need_logits {
            Some(g.forward(ids, past, &mut gc, device))
        } else {
            g.forward_advance(ids, past, &mut gc, device);
            None
        };
        cache.hidden = gc.tap.take().map(|t| {
            let [_, n, d] = t.dims();
            t.reshape([n, d])
        });
        for s in gc.states {
            match s {
                NodeState::Kv(kv) => cache.layers.push(HybridCache::Attn(kv)),
                NodeState::Delta(d) => cache.layers.push(HybridCache::Delta(d)),
                NodeState::Ple(p) => {
                    cache.ple_conv = p.conv;
                    cache.ple_history = p.history;
                }
                NodeState::Index(ix) => cache.index.push(ix),
                NodeState::Conv(_) | NodeState::Memory(_) => unreachable!("qwen4exp has no short-conv or memory state"),
            }
        }
        cache.position += ids.len();
        out
    }
}

#[cfg(test)]
impl LoadedQwen4exp {
    /// The token embeddings of `ids`, replicated into the `H` residual
    /// streams: `[1, t, H·E]`, stream-major.
    fn embed_streams(&self, ids: &[u32], device: &Device) -> Tensor<3> {
        let cfg = &self.config;
        let t = ids.len();
        let (h, e) = (cfg.hyper_connection_count, cfg.hidden_size);
        let embed_device = self.model.embed_tokens.weight.val().device();
        let ids32: Vec<i32> = ids
            .iter()
            .map(|&i| i32::try_from(i).expect("token id fits i32"))
            .collect();
        let input = Tensor::<1, Int>::from_data(
            TensorData::new(ids32, [t]),
            (&embed_device, crate::backend::int_dtype(&embed_device)),
        )
        .reshape([1, t]);
        let x = self.model.embed_tokens.forward(input).to_device(device); // [1, t, E]
        let x = crate::nn::refarith::perturb_embedding(x);
        let x = teacher::teach("model.input_embed", 0, x);
        if trace_enabled() {
            trace3("model.input_embed", &x, 1);
        }
        // hc identical copies of the embedding, stream-major.
        x.reshape([1, t, 1, e])
            .repeat_dim(2, h)
            .reshape([1, t, h * e])
    }

    /// The PLE block on its layer: gather this span's hashed rows and run
    /// the block over `res`, advancing the conv history in `cache`.
    fn ple_step(
        &self,
        li: usize,
        block: &PleBlock,
        res: Tensor<3>,
        ids: &[u32],
        cache: &mut Qwen4expCache,
        device: &Device,
    ) -> Tensor<3> {
        let ple = self
            .ple
            .as_ref()
            .expect("a PLE block implies a PLE store (checked at assembly)");
        let emb = ple
            .table
            .embed_tensor(&ple.hash, &cache.ple_history, ids, device)
            .unwrap_or_else(|err| panic!("qwen4exp PLE rows: {err}"));
        let emb = teacher::teach("ple_embd", 0, emb);
        if trace_enabled() {
            trace3("ple_embd", &emb, 1);
        }
        let state = cache
            .ple_conv
            .as_mut()
            .expect("a PLE model's cache carries the conv history");
        let res = teacher::teach_ple_out(li, block.forward(res, emb, state));
        if trace_enabled() {
            trace3(
                &format!("ple_out-{li}"),
                &res,
                self.config.hyper_connection_count,
            );
        }
        res
    }

    /// The first half of a block: mix, the token mixer (attention or
    /// `DeltaNet`, advancing `kv`), combine.
    fn attn_half(
        &self,
        li: usize,
        layer: &Qwen4expLayer,
        res: Tensor<3>,
        pos: &PositionTables<'_>,
        kv: &mut HybridCache,
    ) -> Tensor<3> {
        let trace = trace_enabled();
        let (mixed, inject) = layer.hc_attn.mix(res.clone());
        let inject = inject.expect("block mixers carry an inject projection");
        let mixed = teacher::teach(&format!("hc_mixed-{li}"), 0, mixed);
        let inject = teacher::teach(&format!("hc_inject-{li}"), 0, inject);
        let out = match (&layer.self_attn, &layer.linear_attn, kv) {
            (Some(attn), None, HybridCache::Attn(kv_state)) => {
                attn.forward_folded(mixed.clone(), self.config.head_shape(), pos, kv_state, None)
            }
            (None, Some(delta), HybridCache::Delta(state)) => {
                delta.forward(mixed.clone(), &self.gdn, state, None)
            }
            _ => unreachable!("qwen4exp forward: layer/cache kind mismatch at {li}"),
        };
        let kind = if layer.self_attn.is_some() {
            "attn_output"
        } else {
            "linear_attn_out"
        };
        let out = teacher::teach(&format!("{kind}-{li}"), 0, out);
        if trace {
            trace3(&format!("hc_mixed-{li} #1"), &mixed, 1);
            trace3(&format!("hc_inject-{li} #1"), &inject, 1);
            trace3(&format!("{kind}-{li}"), &out, 1);
        }
        let res = teacher::teach(
            &format!("hc_combine-{li}"),
            0,
            layer.hc_attn.combine(res, out, inject),
        );
        if trace {
            trace3(
                &format!("hc_combine-{li}"),
                &res,
                self.config.hyper_connection_count,
            );
        }
        res
    }

    /// The second half of a block: mix, the `MoE`, combine.
    fn ffn_half(&self, li: usize, layer: &Qwen4expLayer, res: Tensor<3>) -> Tensor<3> {
        let trace = trace_enabled();
        let (mixed, inject) = layer.hc_ffn.mix(res.clone());
        let inject = inject.expect("block mixers carry an inject projection");
        let mixed = teacher::teach(&format!("hc_mixed-{li}"), 1, mixed);
        let inject = teacher::teach(&format!("hc_inject-{li}"), 1, inject);
        if trace {
            trace3(&format!("hc_mixed-{li} #2"), &mixed, 1);
            trace3(&format!("hc_inject-{li} #2"), &inject, 1);
        }
        let out = teacher::teach(&format!("ffn_out-{li}"), 0, self.moe(li, layer, mixed));
        if trace {
            trace3(&format!("ffn_out-{li}"), &out, 1);
        }
        let res = teacher::teach(
            &format!("l_last-{li}"),
            0,
            layer.hc_ffn.combine(res, out, inject),
        );
        if trace {
            trace3(
                &format!("l_last-{li}"),
                &res,
                self.config.hyper_connection_count,
            );
        }
        res
    }

    /// The output mixer (the final norm) and the head over the last of `t`
    /// positions of `res`: logits `[1, vocab]`.
    fn head(&self, res: Tensor<3>, t: usize) -> Tensor<2> {
        let cfg = &self.config;
        let trace = trace_enabled();
        // Every op after the last block is per token: mix only the last one.
        let (start, n) = crate::models::logit_span(t);
        let last = res.narrow(1, start, n); // [1, n, H·E]
        let (hn, _) = self.model.output_hc.mix(last);
        let hn = teacher::teach("result_norm", 0, hn);
        if trace {
            trace3("result_norm", &hn, 1);
        }
        let logits = linear2(&self.model.lm_head, hn.reshape([n, cfg.hidden_size]));
        if n > 1 {
            return logits; // a verify window: the traces below are per token
        }
        if teacher::active() {
            let v = cfg.vocab_size;
            let _ = teacher::teach("result_output", 0, logits.clone().reshape([1, 1, v]));
        }
        if trace {
            trace3(
                "result_output",
                &logits.clone().reshape([1, 1, cfg.vocab_size]),
                1,
            );
        }
        logits
    }

    /// The reference forward (see the impl's docs).
    pub(crate) fn forward_reference(
        &self,
        ids: &[u32],
        past: usize,
        cache: &mut Qwen4expCache,
        device: &Device,
        need_logits: bool,
    ) -> Option<Tensor<2>> {
        let cfg = &self.config;
        let t = ids.len();
        self.check_forward_args(t, past, cache);
        if let Some(limit) = cfg.dense_attention_limit() {
            // This reference is dense: exact only while QSA keeps every cell.
            assert!(past + t <= limit, "qwen4exp reference: {past}+{t} tokens exceed the dense bound {limit}");
        }

        let mut res = self.embed_streams(ids, device);
        let (cos, sin) = rope_tables(t, past, cfg.rope_dim, cfg.rope_theta, device);
        let mask = (t > 1).then(|| causal_mask(t, past, device));
        let pos = PositionTables {
            cos: &cos,
            sin: &sin,
            mask: mask.as_ref(),
        };

        for (li, layer) in self.model.layers.iter().enumerate() {
            if let Some(block) = &layer.ple {
                res = self.ple_step(li, block, res, ids, cache, device);
            }
            res = self.attn_half(li, layer, res, &pos, &mut cache.layers[li]);
            res = self.ffn_half(li, layer, res);
        }
        if let Some(ple) = &self.ple {
            ple.hash.advance_history(&mut cache.ple_history, ids);
        }
        cache.position += t;
        if !need_logits {
            return None;
        }
        Some(self.head(res, t))
    }
}

impl CausalLm for LoadedQwen4exp {
    type Cache = Qwen4expCache;

    fn new_cache(&self) -> Qwen4expCache {
        Qwen4expCache {
            layers: (0..self.config.num_layers)
                .map(|l| {
                    if self.config.is_attention(l) {
                        HybridCache::Attn(None)
                    } else {
                        HybridCache::Delta(DeltaState::empty())
                    }
                })
                .collect(),
            ple_conv: self
                .model
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref())
                .map(|b| b.new_state(1)),
            ple_history: Vec::new(),
            index: Vec::new(),
            hidden: None,
            position: 0,
        }
    }

    fn forward(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Qwen4expCache,
        device: &Device,
    ) -> Tensor<2> {
        self.forward_graph(new_ids, past, cache, device, true)
            .expect("forward_graph returns logits when asked")
    }

    fn forward_advance(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Qwen4expCache,
        device: &Device,
    ) {
        let _ = self.forward_graph(new_ids, past, cache, device, false);
    }

    /// The tokenizer EOS (248046, `<|im_end|>`) and the PLE reset token
    /// (248044, `<|endoftext|>`): either ends a generation.
    fn is_eos(&self, id: u32) -> bool {
        id == self.config.eos_token_id || id == self.config.ple_eos_token_id
    }

    fn last_hidden(&self, cache: &Qwen4expCache) -> Option<Tensor<2>> {
        cache.hidden.clone()
    }

    fn mtp_drafter(&self) -> Option<Box<dyn crate::spec::Drafter + Send + '_>> {
        let g = self.mtp_graph.get_or_init(|| crate::onboard::ingest::qwen4exp_mtp(self)).as_ref()?;
        Some(Box::new(crate::onboard::mtp::MtpDrafter::new(g, self.model.embed_tokens.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::super::experts::{ExpertBank, LayerExperts};
    use super::*;

    /// Real checkpoint (`MUMMU_QWEN4EXP_DIR`, first `*-00001-of-*.gguf`
    /// shard): hand-written forward vs graph, prefill + 8 greedy steps.
    #[test]
    #[ignore = "needs MUMMU_QWEN4EXP_DIR"]
    fn real_graph_parity() {
        let dir = std::path::PathBuf::from(std::env::var_os("MUMMU_QWEN4EXP_DIR").expect("MUMMU_QWEN4EXP_DIR"));
        let first = std::fs::read_dir(&dir)
            .expect("dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.to_string_lossy().contains("-00001-of-") && p.extension().is_some_and(|x| x == "gguf"))
            .expect("a first shard");
        let device = crate::backend::cpu_device();
        let m = load_from_gguf(&first, &device).expect("load");
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let prompt: Vec<u32> = vec![248045, 846, 198, 3710, 369, 279, 6722, 315, 9625, 30, 248046, 198, 248045, 74455, 198];
        crate::onboard::tests::real_parity(
            "qwen4exp real",
            &prompt,
            8,
            |i, p| m.forward_reference(i, p, &mut a, &device, true).unwrap(),
            |i, p| m.forward(i, p, &mut b, &device),
        );
    }

    /// Real checkpoint with an MTP block: MTP-drafted speculative greedy
    /// equals plain greedy; prints acceptance and speed (fixed window 1..3
    /// and auto, which chooses between MTP and n-gram).
    #[test]
    #[ignore = "needs MUMMU_QWEN4EXP_DIR with an MTP block"]
    fn real_mtp_drafting() {
        use std::ops::ControlFlow;
        let dir = std::path::PathBuf::from(std::env::var_os("MUMMU_QWEN4EXP_DIR").expect("MUMMU_QWEN4EXP_DIR"));
        let first = std::fs::read_dir(&dir)
            .expect("dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.to_string_lossy().contains("-00001-of-") && p.extension().is_some_and(|x| x == "gguf"))
            .expect("a first shard");
        let device = crate::backend::cpu_device();
        let m = load_from_gguf(&first, &device).expect("load");
        assert!(!m.model.mtp.is_empty(), "the checkpoint has an MTP block");
        // No qwen4 pre-tokenizer in this crate yet: the parity prompt's ids
        // (chat-templated "What is the capital of France?").
        let prompt: Vec<u32> = vec![248045, 846, 198, 3710, 369, 279, 6722, 315, 9625, 30, 248046, 198, 248045, 74455, 198];
        let n = 48;
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let run = |mode| {
            let _ = crate::decode::take_spec_stats();
            let _ = crate::decode::take_mtp_windows();
            let t0 = std::time::Instant::now();
            let g = rt
                .block_on(crate::decode::speculative_loop(&m, &prompt, n, &crate::decode::SamplerOptions::greedy(), &device, |_| ControlFlow::Continue(()), mode))
                .unwrap();
            let secs = t0.elapsed().as_secs_f64();
            (g.ids, secs, crate::decode::take_spec_stats(), crate::decode::take_mtp_windows())
        };
        let (plain, base, ..) = run(crate::spec::Mode::Off);
        eprintln!("plain: {} tokens in {base:.1}s ({:.2} tok/s)", plain.len(), plain.len() as f64 / base);
        for mode in [crate::spec::Mode::Fixed(1), crate::spec::Mode::Auto] {
            let (ids, secs, (drafted, kept), mtp_windows) = run(mode);
            eprintln!(
                "{mode:?}: identical {} drafted {drafted} kept {kept} (acceptance {:.2}), {mtp_windows} MTP windows, {secs:.1}s, speedup {:.2}x",
                ids == plain,
                kept as f64 / drafted.max(1) as f64,
                base / secs
            );
            assert_eq!(ids, plain, "{mode:?}: speculative greedy equals plain greedy");
        }
    }

    /// The graph forward (routed + shared experts in one pool, HC / PLE /
    /// indexer nodes) is bit-identical to the hand-written one: prefill,
    /// chunked prefill across the PLE reset token, and decode.
    #[test]
    fn graph_forward_matches_reference() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let ra = v(m.forward_reference(&IDS[..5], 0, &mut a, &device, true).unwrap());
        let rb = v(m.forward(&IDS[..5], 0, &mut b, &device));
        assert_eq!(ra, rb, "prefill");
        let ra = v(m.forward_reference(&IDS[5..8], 5, &mut a, &device, true).unwrap());
        let rb = v(m.forward(&IDS[5..8], 5, &mut b, &device));
        assert_eq!(ra, rb, "chunk");
        for (i, &t) in IDS.iter().enumerate().skip(8) {
            let ra = v(m.forward_reference(&[t], i, &mut a, &device, true).unwrap());
            let rb = v(m.forward(&[t], i, &mut b, &device));
            assert_eq!(ra, rb, "decode {i}");
        }
    }

    /// Speculative decoding through the shared driver equals plain greedy
    /// (PLE conv + hash history: snapshot rollback).
    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        let m = toy_model();
        // The toy's EOS ids (0, 1) can end the decode before a draft is
        // possible; identity is what is asserted here.
        crate::decode::spec_check::rollback_exact(&m);
        let (drafted, kept) = crate::decode::spec_check::greedy_identical(&m, 40);
        eprintln!("qwen4exp toy: drafted {drafted}, kept {kept}");
    }
    use crate::gguf::GgmlType;
    use mummu_num::{f32_from_u64, f32_from_usize};

    /// Deterministic xorshift in `[-1, 1)`.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let unit = f32_from_u64(self.0 >> 40) / f32_from_u64(1u64 << 24);
            let doubled = unit * 2.0;
            doubled - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A tiny qwen4exp with every mechanism present: 4 layers (0, 1, 3
    /// `DeltaNet` with the PLE block on 1; 2 attention), 2 HC streams, 6
    /// experts top-2, a 4-head PLE hash whose reset token (1) differs from
    /// the tokenizer EOS (0), and a dense-attention bound of 16 + 4 - 1.
    fn toy_config() -> Qwen4expConfig {
        Qwen4expConfig {
            vocab_size: 40,
            hidden_size: 16,
            num_layers: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            rope_dim: 4,
            full_attention_interval: 3,
            conv_kernel: 4,
            d_inner: 12,
            d_state: 4,
            n_k_heads: 1,
            n_v_heads: 3,
            expert_count: 6,
            expert_used_count: 2,
            expert_ffn_size: 8,
            expert_shared_ffn_size: 8,
            hyper_connection_count: 2,
            hyper_connection_low_rank: 4,
            indexer_head_count: 1,
            indexer_key_length: 4,
            indexer_top_k: 16,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_conv_kernel: 4,
            ple_row_width: 4,
            ple_layer_multipliers: vec![1_000_003, 999_983, 998_001],
            ple_head_offsets: vec![0, 7, 18, 31],
            ple_head_vocab_sizes: vec![7, 11, 13, 17],
            ple_eos_token_id: 1,
            ple_image_token_id: None,
            attention_compress_ratios: vec![0, 0, 4, 0],
            eos_token_id: 0,
            mtp_layers: 0,
            mtp_compress_ratios: Vec::new(),
        }
    }

    /// Random weights pushed through the SAME spec → ingest → assemble path
    /// the loader uses, with in-memory F32 expert banks and PLE table.
    fn toy_model() -> LoadedQwen4exp {
        let cfg = toy_config();
        cfg.validate().expect("toy config validates");
        let device = crate::backend::cpu_device();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut loaded = HashMap::new();
        for spec in trunk_specs(&cfg) {
            let n: usize = spec_dims(&spec).expect("toy dims fit").iter().product();
            let name = spec.name.as_str();
            let values = if spec.kind == Kind::Vector {
                if name.ends_with("ssm_a") {
                    // -exp(A_log) < 0: a real decay.
                    (0..n)
                        .map(|_| {
                            let spread = 0.5 * rng.next().abs();
                            -0.2 - spread
                        })
                        .collect()
                } else if name.ends_with("ssm_dt.bias") || name.contains("gate_inp_shexp") {
                    rng.vec(n, 0.5)
                } else {
                    // Folded (1 + w) gammas sit near 1.
                    (0..n)
                        .map(|_| {
                            let jitter = 0.2 * rng.next();
                            1.0 + jitter
                        })
                        .collect()
                }
            } else {
                let fan_in = f32_from_u64(spec.ne[0]);
                rng.vec(n, 1.5 / fan_in.sqrt())
            };
            let t = ingest(&spec, values, &device).expect("ingest");
            loaded.insert(spec.name.clone(), t);
        }

        let (e, f, ne) = (cfg.hidden_size, cfg.expert_ffn_size, cfg.expert_count);
        let bank = |rng: &mut Rng, inp: usize, out: usize| {
            let v = rng.vec(inp * out * ne, 1.5 / f32_from_usize(inp).sqrt());
            ExpertBank::from_bytes(GgmlType::F32, [inp, out, ne], f32_bytes(&v)).expect("bank")
        };
        let layers = (0..cfg.num_layers)
            .map(|_| LayerExperts {
                gate: bank(&mut rng, e, f),
                up: bank(&mut rng, e, f),
                down: bank(&mut rng, f, e),
            })
            .collect();
        let experts = RoutedExperts::from_layers(layers, 0).expect("expert store");

        let hash = PleHash::new(
            cfg.ple_ngram_size,
            cfg.ple_heads_per_ngram,
            cfg.ple_layer_multipliers.clone(),
            cfg.ple_head_vocab_sizes.clone(),
            cfg.ple_head_offsets.clone(),
            cfg.ple_eos_token_id,
        )
        .expect("hash");
        let rows = cfg.ple_total_rows();
        let rows_usize = usize::try_from(rows).expect("toy table fits");
        let table_vals = rng.vec(rows_usize * cfg.ple_row_width, 1.0);
        let table =
            PleTable::from_bytes(f32_bytes(&table_vals), GgmlType::F32, rows).expect("table");
        assemble(
            &cfg,
            TrunkWeights(loaded),
            experts,
            Some(PleInput { hash, table }),
            &device,
        )
        .expect("toy model assembles")
    }

    fn logits_vec(t: Tensor<2>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("logits")
    }

    fn assert_close(what: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        let max = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let scale = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
        assert!(scale > 1e-3, "{what}: degenerate logits (max |x| {scale})");
        assert!(
            max < 1e-4 * scale.max(1.0),
            "{what}: max |diff| {max} (scale {scale})"
        );
    }

    /// Ids spanning the PLE reset token (1) mid-sequence, so the hash's EOS
    /// cut, the 9-column conv history and every cache are all exercised.
    const IDS: [u32; 12] = [5, 17, 1, 33, 8, 22, 1, 1, 39, 12, 3, 27];

    /// The shipped file's tensor inventory is exactly trunk + served:
    /// 1031 + 48 indexer tensors + 145 = 1224 — the completeness count the
    /// loader enforces, checked here against the real config without the
    /// file.
    #[test]
    fn the_shipped_config_maps_all_1224_tensors() {
        let cfg = super::super::tests::shipped();
        let specs = trunk_specs(&cfg);
        assert_eq!(specs.len(), 1031 + 48, "trunk tensors (indexer included)");
        let names: std::collections::HashSet<_> = specs.iter().map(|s| s.name.clone()).collect();
        assert_eq!(names.len(), specs.len(), "no duplicate trunk names");
        let mut served = usize::from(non_trunk(PLE_TABLE_TENSOR, &cfg) == Some(NonTrunk::Served));
        for l in 0..cfg.num_layers {
            for k in ["gate", "up", "down"] {
                assert_eq!(
                    non_trunk(&format!("blk.{l}.ffn_{k}_exps.weight"), &cfg),
                    Some(NonTrunk::Served)
                );
                served += 1;
            }
            for f in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                let name = format!("blk.{l}.indexer.{f}.weight");
                assert_eq!(names.contains(&name), cfg.is_attention(l), "{name}");
            }
        }
        assert_eq!(served, 145);
        assert_eq!(specs.len() + served, 1224);
        // Unknown names are refused, not skipped.
        assert_eq!(non_trunk("blk.0.nextn.eh_proj.weight", &cfg), None);
        assert_eq!(non_trunk("blk.48.ffn_up_exps.weight", &cfg), None);
    }

    /// A fused tensor splits into exactly its trunk parts.
    #[test]
    fn fused_tensors_split_into_trunk_parts() {
        let cfg = super::super::tests::shipped();
        let specs: HashMap<String, TrunkSpec> = trunk_specs(&cfg).into_iter().map(|s| (s.name.clone(), s)).collect();
        for name in ["blk.0.hc_attn_down_inject.weight", "blk.3.hc_ffn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"] {
            let parts = fused_parts(name, &cfg).expect(name);
            for (p, rows) in parts {
                assert_eq!(specs[&p].ne[1], rows as u64, "{p}");
            }
        }
        assert!(fused_parts("blk.3.attn_qkv_gate.weight", &cfg).is_none(), "no DeltaNet fusions on attention layers");
    }

    /// Cached single-token decode after a prefill == one-shot prefill: the
    /// KV caches, `DeltaNet` conv/recurrent state (fused host decode step),
    /// the PLE conv history and the PLE token window all carry exactly.
    #[test]
    fn cached_decode_matches_one_shot_prefill() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut c = m.new_cache();
        let full = logits_vec(m.forward(&IDS, 0, &mut c, &device));

        let mut c = m.new_cache();
        let _ = m.forward(&IDS[..3], 0, &mut c, &device);
        let mut last = Vec::new();
        for (i, &id) in IDS.iter().enumerate().skip(3) {
            last = logits_vec(m.forward(&[id], i, &mut c, &device));
        }
        assert_close("decode vs one-shot", &full, &last);
    }

    /// Chunked prefill (t > 1 on both sides of every split) == one-shot,
    /// including an advance-only first chunk — the bug class PR #42 found
    /// in conv caches. Splits land inside the 9-column PLE conv history and
    /// across the PLE reset token.
    #[test]
    fn chunked_prefill_matches_one_shot() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut c = m.new_cache();
        let full = logits_vec(m.forward(&IDS, 0, &mut c, &device));

        for splits in [vec![2, 7], vec![5], vec![3, 6, 9]] {
            let mut c = m.new_cache();
            let mut start = 0;
            for &end in &splits {
                m.forward_advance(&IDS[start..end], start, &mut c, &device);
                start = end;
            }
            let got = logits_vec(m.forward(&IDS[start..], start, &mut c, &device));
            assert_close(&format!("chunks at {splits:?}"), &full, &got);
        }
    }

    /// The prefix actually matters (the caches are not inert): the same
    /// last token after different prefixes gives different logits.
    #[test]
    fn the_prefix_changes_the_next_token_logits() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut a = m.new_cache();
        let mut b = m.new_cache();
        let _ = m.forward(&[5, 6, 7], 0, &mut a, &device);
        let _ = m.forward(&[9, 10, 11], 0, &mut b, &device);
        let la = logits_vec(m.forward(&[4], 3, &mut a, &device));
        let lb = logits_vec(m.forward(&[4], 3, &mut b, &device));
        let diff = la
            .iter()
            .zip(&lb)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(diff > 1e-4, "different prefixes must change the logits");
    }

    /// The static step over PLE (per-slot), the QSA indexer (per-slot,
    /// past the dense bound so it selects), routed experts and HC nodes
    /// equals the dynamic decode.
    #[test]
    fn static_step_matches_dynamic_with_ple_indexer_and_routed() {
        let m = toy_model();
        let g = m.onboarded();
        let prompt: Vec<u32> = (0..17).map(|i| (i * 7 + 2) % 40).collect();
        let steps: Vec<u32> = vec![5, 1, 33, 8, 22, 1, 39, 12];
        let worst = crate::onboard::tests::static_parity(g, g.fresh_cache(), &prompt, &steps);
        assert!(worst < 1e-4, "static vs dynamic {worst}");
    }

    /// Past the dense window the QSA indexer takes over (toy bound: 16 +
    /// 4 - 1 = 19 tokens): finite logits, and chunked prefill + decode
    /// (indexer key cache carried) equals a one-shot prefill.
    #[test]
    fn past_the_dense_bound_the_indexer_selects_and_carries_state() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let ids: Vec<u32> = (0..30).map(|i| (i * 7 + 2) % 40).collect();
        let mut c = m.new_cache();
        let full = logits_vec(m.forward(&ids, 0, &mut c, &device));
        assert!(full.iter().all(|v| v.is_finite()));
        let mut c = m.new_cache();
        let _ = m.forward(&ids[..21], 0, &mut c, &device);
        let mut last = Vec::new();
        for (i, &t) in ids.iter().enumerate().skip(21) {
            last = logits_vec(m.forward(&[t], i, &mut c, &device));
        }
        let max = full.iter().zip(&last).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max < 1e-4, "chunked vs one-shot past the dense bound: {max}");
    }

    /// Exactly at the bound is still allowed (the refusal is not off by one).
    #[test]
    fn the_forward_accepts_exactly_the_dense_attention_bound() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut c = m.new_cache();
        let ids: Vec<u32> = (0..19).map(|i| (i * 7 + 2) % 40).collect();
        let logits = logits_vec(m.forward(&ids, 0, &mut c, &device));
        assert!(logits.iter().all(|v| v.is_finite()));
    }

    /// A `past` that disagrees with the cache would hash wrong n-grams.
    #[test]
    #[should_panic(expected = "but the cache holds")]
    fn a_past_that_disagrees_with_the_cache_is_refused() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut c = m.new_cache();
        let _ = m.forward(&[3, 4], 0, &mut c, &device);
        let _ = m.forward(&[5], 3, &mut c, &device);
    }

    #[test]
    fn both_the_tokenizer_eos_and_the_ple_reset_token_stop_generation() {
        let m = toy_model();
        assert!(m.is_eos(0) && m.is_eos(1) && !m.is_eos(2));
    }
}
