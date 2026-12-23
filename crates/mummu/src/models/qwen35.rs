//! Qwen3.5 / Qwen3.8 ("qwen35") hybrid decoder.
//!
//! Gated `DeltaNet` linear attention on three of every four layers, gated
//! full attention (partial `RoPE`) on the fourth, `SwiGLU` MLPs, `RMSNorm`
//! everywhere, tied or untied head.
//!
//! Ported from llama.cpp's reference (`src/models/qwen35.cpp` +
//! `delta-net-base.cpp`, fetched 2026-08-21), the only implementation with
//! local same-weights parity available (`llama-server` runs these GGUFs).
//! Per layer:
//!
//! - **Full attention** (`(i+1) % full_attention_interval == 0`): the q
//!   projection emits query and a per-head **output gate** interleaved
//!   (`[q_h | gate_h]` per head); per-head q/k `RMSNorm`; `RoPE` over only the
//!   first `rope_dim` of the 256-wide heads (the metadata's `MRoPE` sections
//!   degenerate to standard `RoPE` for text-only inputs); softmax attention;
//!   then `out ⊙ sigmoid(gate)` before the output projection.
//! - **Gated `DeltaNet`** (the rest): one projection mixes q/k/v, a second
//!   emits the gate `z`; the mix runs through a depthwise causal conv
//!   (kernel `conv_kernel`, rolling state) + `SiLU`; q/k are L2-normalized
//!   per head (`x / sqrt(‖x‖² + ε)`, [`Qwen35Config::gdn_l2`]) and tiled
//!   from `n_k_heads` to
//!   `n_v_heads`; the recurrence per head with state `S ∈ R^{d_k×d_v}`:
//!   `S ← S·exp(g);  v̂ = Sᵀk;  S += k(β(v − v̂))ᵀ;  o = Sᵀ(q/√d_k)` with
//!   `β = σ(x·Wβ)` and `g = softplus(x·Wα + dt_bias)·a` (`a` holds
//!   `-exp(A_log)`, negative); the output is gated-RMS-normed
//!   (`RMS(o)·silu(z)` per head) and projected back. The gate activation is
//!   [`Qwen35Config::gdn_gate`]: qwen35 is `silu`; qwen4exp reuses these
//!   blocks through a config adapter with `sigmoid`, its one numerical
//!   difference in the `DeltaNet`.
//!
//! The NextN/MTP block some checkpoints append (`nextn_predict_layers = 1`)
//! is a draft head for speculative decoding, unused by the main forward —
//! its tensors are explicitly skipped on import.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::{
    Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm,
};
use burn::tensor::{Device, Int, Tensor, TensorData};
use mummu_num::f64_from_u64;
#[cfg(test)]
use mummu_num::f32_from_usize;

use crate::gguf::{GgufFile, GgufMap, GgufTensorInfo, GgufValue};
use crate::import::{ImportError, device_tensor, linear_weight};
use crate::models::CausalLm;
use crate::models::qwen2::EosIds;
pub use crate::nn::hadamard::{Fold, LayerFolds, LayerHadamard};
use crate::nn::hadamard::{HadamardRuntime, HadamardSpec};
pub use crate::nn::PositionTables;
use crate::nn::{
    GqaAttention, GqaAttentionConfig, HeadShape, SwiGluMlp, SwiGluMlpConfig,
};
use crate::quant::QuantPolicy;

/// Re-exported so config literals outside `flex` (qwen4exp's adapter,
/// mummu-serve's test configs) can name the gate next to the config.
pub use crate::nn::gdn::{
    DeltaHost, DeltaState, DeltaStatic, GatedDeltaNet, GatedDeltaNetConfig, GdnGate, GdnL2,
    gdn_l2_probe,
};
#[cfg(test)]
use crate::nn::gdn::{RecurrenceInputs, gdn_recurrence_chunked, gdn_recurrence_sequential};
#[cfg(test)]
use crate::nn::{causal_mask, layer_trace, rope_tables, trace_tensor};

/// Architecture hyperparameters, read from a GGUF header's `qwen35.*`
/// metadata (the family currently ships as GGUF; a safetensors `config.json`
/// path can join later).
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    /// Trained context (`context_length`; `None`: the source does not say).
    pub context_length: Option<usize>,
    pub hidden_size: usize,
    /// Trunk layers only — `block_count - nextn_predict_layers`.
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// Attention head width (`key_length` == `value_length`; 256 across the
    /// family — decoupled from `hidden_size / num_heads`).
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    /// How many leading dims of each head `RoPE` rotates (`rope.dimension_count`).
    pub rope_dim: usize,
    /// Layer `i` is full attention iff `(i+1) % interval == 0`.
    pub full_attention_interval: usize,
    /// Depthwise conv kernel length in the `DeltaNet` mix path.
    pub conv_kernel: usize,
    /// `DeltaNet` value width (`ssm.inner_size` = `n_v_heads · d_state`).
    pub d_inner: usize,
    /// Per-head key/value width (`ssm.state_size`).
    pub d_state: usize,
    /// `DeltaNet` key/query heads (`ssm.group_count`).
    pub n_k_heads: usize,
    /// `DeltaNet` value heads (`ssm.time_step_rank` — llama.cpp's reuse).
    pub n_v_heads: usize,
    /// Activation on `z` in the `DeltaNet`'s gated output `RMSNorm`. Not in
    /// the GGUF header — fixed by the architecture: [`GdnGate::Silu`] for
    /// qwen35, [`GdnGate::Sigmoid`] when qwen4exp drives these blocks.
    pub gdn_gate: GdnGate,
    /// Where `rms_norm_eps` enters the `DeltaNet`'s q/k L2 norms. Not in the
    /// header either: [`GdnL2::AddEps`] for both qwen35 and qwen4exp, the
    /// form the checkpoints were trained with.
    pub gdn_l2: GdnL2,
    pub eos_token_id: EosIds,
    /// Prism's folded Hadamard basis (`prism.hadamard.*` in the header —
    /// Ternary-Bonsai 2): which projections take a transformed input,
    /// whether the token table is stored rotated, and the per-device
    /// constants. `None` for an ordinary checkpoint. See
    /// [`crate::nn::hadamard`].
    pub hadamard: Option<std::sync::Arc<Qwen35Hadamard>>,
}

impl Qwen35Config {
    #[must_use]
    pub const fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_interval)
    }

    /// The gated full-attention block's shape: the shared
    /// [`GqaAttention`] with the per-head output gate and per-head q/k
    /// `RMSNorm`, bias-free. `RoPE` is partial through the tables' width
    /// (`rope_dim`).
    #[must_use]
    pub const fn attention(&self) -> GqaAttentionConfig {
        GqaAttentionConfig {
            hidden_size: self.hidden_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            bias: false,
            qk_norm_eps: Some(self.rms_norm_eps),
            qk_norm_projection: false,
            output_gate: true,
            out_bias: false,
        }
    }

    /// The attention head geometry.
    #[must_use]
    pub const fn head_shape(&self) -> HeadShape {
        HeadShape {
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
        }
    }

    /// The Gated `DeltaNet` block's shape and numerics.
    #[must_use]
    pub const fn gdn(&self) -> GatedDeltaNetConfig {
        GatedDeltaNetConfig {
            hidden_size: self.hidden_size,
            conv_kernel: self.conv_kernel,
            d_inner: self.d_inner,
            d_state: self.d_state,
            n_k_heads: self.n_k_heads,
            n_v_heads: self.n_v_heads,
            eps: self.rms_norm_eps,
            gate: self.gdn_gate,
            l2: self.gdn_l2,
        }
    }

    /// q/k projection width in the `DeltaNet` mix (`n_k_heads · d_state`).
    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.gdn().key_dim()
    }

    /// Channels through the `DeltaNet` conv: q + k + v concatenated.
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        self.gdn().conv_dim()
    }

    /// Hyperparameters from a GGUF header's `qwen35.*` metadata.
    ///
    /// # Errors
    ///
    /// The architecture is not `qwen35`; a required `qwen35.*` key or
    /// `tokenizer.ggml.eos_token_id` is missing; `token_embd.weight` is
    /// absent or not 2-D; `nextn_predict_layers` is not below
    /// `block_count`; `key_length` differs from `value_length`; the EOS id
    /// does not fit `u32`; a layout invariant [`Self::validate`] refuses; or
    /// a `prism.hadamard.*` contract that [`Qwen35Hadamard::from_spec`]
    /// cannot resolve against this file.
    ///
    /// # Panics
    ///
    /// Only on a 32-bit target, when a header dimension or count does not
    /// fit `usize`.
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().unwrap_or("<missing>");
        if arch != "qwen35" && arch != "qwen35moe" {
            return Err(format!("GGUF architecture '{arch}' is not qwen35"));
        }
        // The MoE variant carries the same keys under its own prefix.
        let key = |k: &str| k.replacen("qwen35.", &format!("{arch}."), 1);
        let meta_usize = |k: &str| -> Result<usize, String> {
            let key = key(k);
            let key = key.as_str();
            f.get(key)
                .and_then(GgufValue::as_u64)
                .map(|v| usize::try_from(v).expect("metadata fits usize"))
                .ok_or_else(|| format!("GGUF metadata missing {key}"))
        };
        let meta_f32 = |k: &str| -> Result<f32, String> {
            let key = key(k);
            let key = key.as_str();
            f.get(key)
                .and_then(GgufValue::as_f32)
                .ok_or_else(|| format!("GGUF metadata missing {key}"))
        };
        let embd = f
            .tensor("token_embd.weight")
            .ok_or("GGUF has no token_embd.weight")?;
        // ggml dims are fastest-varying first: [hidden, vocab].
        let vocab_size = usize::try_from(*embd.dims.get(1).ok_or("token_embd is not 2-D")?)
            .expect("vocab fits usize");

        let block_count = meta_usize("qwen35.block_count")?;
        let nextn = f
            .get(&key("qwen35.nextn_predict_layers"))
            .and_then(GgufValue::as_u64)
            .map_or(0, |v| usize::try_from(v).expect("small"));
        if nextn >= block_count {
            return Err(format!(
                "nextn_predict_layers ({nextn}) must be below block_count ({block_count})"
            ));
        }
        let key_length = meta_usize("qwen35.attention.key_length")?;
        let value_length = meta_usize("qwen35.attention.value_length")?;
        if key_length != value_length {
            return Err(format!(
                "key_length ({key_length}) != value_length ({value_length}) is not implemented"
            ));
        }

        let eos = f
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .ok_or("GGUF metadata missing tokenizer.ggml.eos_token_id")?;

        let mut cfg = Self {
            vocab_size,
            context_length: meta_usize("qwen35.context_length").ok(),
            hidden_size: meta_usize("qwen35.embedding_length")?,
            num_layers: block_count - nextn,
            num_attention_heads: meta_usize("qwen35.attention.head_count")?,
            num_key_value_heads: meta_usize("qwen35.attention.head_count_kv")?,
            head_dim: key_length,
            // A routed checkpoint's dense width is its shared expert's.
            intermediate_size: meta_usize("qwen35.feed_forward_length")
                .or_else(|_| meta_usize("qwen35.expert_shared_feed_forward_length"))?,
            rms_norm_eps: f64::from(meta_f32("qwen35.attention.layer_norm_rms_epsilon")?),
            rope_theta: meta_f32("qwen35.rope.freq_base")?,
            rope_dim: meta_usize("qwen35.rope.dimension_count")?,
            full_attention_interval: f
                .get(&key("qwen35.full_attention_interval"))
                .and_then(GgufValue::as_u64)
                .map_or(4, |v| usize::try_from(v).expect("small")),
            conv_kernel: meta_usize("qwen35.ssm.conv_kernel")?,
            d_inner: meta_usize("qwen35.ssm.inner_size")?,
            d_state: meta_usize("qwen35.ssm.state_size")?,
            n_k_heads: meta_usize("qwen35.ssm.group_count")?,
            n_v_heads: meta_usize("qwen35.ssm.time_step_rank")?,
            // llama.cpp qwen35.cpp build_norm_gated: ggml_silu(z).
            gdn_gate: GdnGate::Silu,
            // The training-time form (FLA/transformers l2norm) and llama.cpp's
            // since PR #28068 (b10991 has it; ollama 0.34.0's b10760 does
            // not). On this family's real weights the choice is below noise —
            // Qwen3.8-27B's smallest key norm over six prompts is 1.4e-2, and
            // switching moved its logprobs by <= 6.4e-4 with top-5 and greedy
            // ids unchanged; the 2B parity legs pass or fail identically
            // under both forms against both llama.cpp builds — so the tie goes
            // to the form that stays right when keys are tiny (see GdnL2).
            gdn_l2: GdnL2::AddEps,
            eos_token_id: EosIds::One(u32::try_from(eos).map_err(|_| "EOS out of u32")?),
            hadamard: None,
        };
        cfg.validate()?;
        // The folded-basis contract, checked against THIS model's tensors:
        // an unknown fold target is a load error, never an unrotated matmul.
        let untied = f.tensor("output.weight").is_some();
        let width_of = |name: &str| {
            f.tensor(name)
                .and_then(|t| t.dims.first().copied())
                .map(|w| usize::try_from(w).expect("width fits usize"))
        };
        cfg.hadamard = HadamardSpec::from_gguf(f)?
            .map(|spec| Qwen35Hadamard::from_spec(spec, &cfg, untied, &width_of))
            .transpose()?
            .map(std::sync::Arc::new);
        Ok(cfg)
    }

    /// Layout invariants both blocks rely on. `pub(crate)` so qwen4exp's
    /// adapter config is held to the same checks.
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.gdn().validate()?;
        if self.rope_dim > self.head_dim || !self.rope_dim.is_multiple_of(2) {
            return Err(format!(
                "rope_dim ({}) must be even and <= head_dim ({})",
                self.rope_dim, self.head_dim
            ));
        }
        if self.full_attention_interval == 0 || self.conv_kernel < 2 {
            return Err("degenerate full_attention_interval or conv_kernel".into());
        }
        Ok(())
    }
}

/// The folded-basis contract resolved onto this architecture's forward:
/// per-layer fold flags, the head, the token table, and the runtime that
/// owns the per-device constants.
#[derive(Debug)]
pub struct Qwen35Hadamard {
    pub runtime: HadamardRuntime,
    /// One entry per trunk layer.
    pub layers: Vec<LayerFolds>,
    /// The head's input is transformed: a folded `output.weight`, or a
    /// tied head reading the rotated table (`logits = E'·R h = E·h`).
    pub head: bool,
    /// `token_embd.weight` holds rotated rows: inverse after the gather.
    pub embed_inverse: bool,
}

impl Qwen35Hadamard {
    /// Resolve `spec` against `cfg`. Every folded name must be a projection
    /// this forward transforms the input of (a load error otherwise — the
    /// fork refuses the same way), its input width must cut into whole
    /// blocks and, in explicit sign mode, carry a sign vector; the only
    /// rotated lookup table this forward restores is the token embedding.
    /// `width_of` gives a tensor's input width (ggml's first dim).
    ///
    /// # Errors
    ///
    /// A folded weight the file does not carry, whose input width the
    /// block does not divide, or that lacks its sign vector in explicit
    /// sign mode ([`HadamardSpec::signs_for`]); a folded name that is not a
    /// projection this forward transforms the input of (or a malformed
    /// `blk.N.` name); or an inverse-listed tensor other than
    /// `token_embd.weight`.
    pub fn from_spec(
        spec: HadamardSpec,
        cfg: &Qwen35Config,
        untied: bool,
        width_of: &dyn Fn(&str) -> Option<usize>,
    ) -> Result<Self, String> {
        let check_width = |name: &str, width: usize| -> Result<(), String> {
            if !width.is_multiple_of(spec.block) {
                return Err(format!(
                    "prism.hadamard block {} does not divide the input width {width} of '{name}'",
                    spec.block
                ));
            }
            spec.signs_for(width).map(|_| ())
        };
        let not_verified = |name: &str| {
            format!("prism.hadamard folds '{name}', which is not on a path this forward transforms")
        };
        let mut layers = vec![LayerFolds::default(); cfg.num_layers];
        let mut head = false;
        for name in &spec.weights {
            let width = width_of(name).ok_or_else(|| {
                format!("prism.hadamard folds '{name}', which the file does not carry")
            })?;
            check_width(name, width)?;
            if name == "output.weight" {
                head = true;
                continue;
            }
            let Some((layer, field)) = name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
            else {
                return Err(not_verified(name));
            };
            let layer: usize = layer
                .parse()
                .map_err(|_| format!("bad layer index in '{name}'"))?;
            if layer >= cfg.num_layers {
                continue; // the NextN draft block: never run here
            }
            let attn = cfg.is_attention(layer);
            let fold = match (field, attn) {
                ("attn_q.weight", true) => Fold::Q,
                ("attn_k.weight", true) => Fold::K,
                ("attn_v.weight", true) => Fold::V,
                ("attn_output.weight", true) => Fold::O,
                ("attn_qkv.weight", false) => Fold::Qkv,
                ("attn_gate.weight", false) => Fold::Z,
                ("ssm_out.weight", false) => Fold::Out,
                ("ffn_gate.weight", _) => Fold::Gate,
                ("ffn_up.weight", _) => Fold::Up,
                ("ffn_down.weight", _) => Fold::Down,
                _ => return Err(not_verified(name)),
            };
            layers[layer].insert(fold);
        }
        let mut embed_inverse = false;
        for name in &spec.inverses {
            if name != "token_embd.weight" {
                return Err(format!(
                    "prism.hadamard names '{name}' as a rotated lookup table; token_embd.weight is the only one this forward restores"
                ));
            }
            check_width(name, cfg.hidden_size)?;
            embed_inverse = true;
        }
        // A tied head multiplies by the rotated table itself, so its input
        // takes the forward transform: E'·(R h) = (R E)·(R h) = E·h.
        if !untied && embed_inverse {
            head = true;
        }
        Ok(Self {
            runtime: HadamardRuntime::new(spec),
            layers,
            head,
            embed_inverse,
        })
    }
}

/// The shared linear path ([`crate::nn::linear`]); kept as names for the
/// qwen35-family call sites.
#[cfg(test)]
pub(crate) use crate::nn::linear2 as qlinear2;

/// A bias-free `Linear` — every qwen35 projection is one ([`crate::nn::linear`]
/// asserts it).
fn bias_free_linear(inp: usize, out: usize, device: &Device) -> Linear {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// An `RMSNorm` over `dim` at the model's epsilon ([`crate::nn::rms_norm`]).
fn rms_norm(cfg: &Qwen35Config, dim: usize, device: &Device) -> RmsNorm {
    crate::nn::rms_norm(dim, cfg.rms_norm_eps, device)
}

/// One trunk layer: exactly one of `self_attn` / `linear_attn`.
#[derive(Module, Debug)]
pub struct Qwen35Layer {
    pub input_norm: RmsNorm,
    pub post_attn_norm: RmsNorm,
    pub self_attn: Option<GqaAttention>,
    pub linear_attn: Option<GatedDeltaNet>,
    /// The dense FFN; in a routed checkpoint, the shared expert.
    pub mlp: SwiGluMlp,
    /// A routed checkpoint's router (`hidden → n_experts`, f32).
    pub router: Option<Linear>,
    /// A routed checkpoint's shared-expert gate vector (`sigmoid(x · g)`).
    pub shared_gate: Option<Param<Tensor<1>>>,
}

/// A multi-token-prediction (`NextN`) block: `eh_proj([enorm(embed) |
/// hnorm(h)])` through one more trunk-shaped layer, then `head_norm` and
/// the shared head.
#[derive(Module, Debug)]
pub struct Qwen35Mtp {
    pub layer: Qwen35Layer,
    pub eh_proj: Linear,
    pub enorm: RmsNorm,
    pub hnorm: RmsNorm,
    pub head_norm: RmsNorm,
}

/// A routed (`qwen35moe`) checkpoint's experts: every routed expert of
/// every layer (trunk then MTP) as one row of a shared pool, the layer's
/// shared expert the row's whole weights.
pub struct Qwen35Experts {
    pub n_experts: usize,
    pub top_k: usize,
    pub pool: std::sync::Arc<crate::nn::ExpertPool>,
}

/// The qwen35 decoder stack.
#[derive(Module, Debug)]
pub struct Qwen35 {
    pub embed_tokens: Embedding,
    pub layers: Vec<Qwen35Layer>,
    /// `NextN` blocks (loaded for routed checkpoints; empty otherwise).
    pub mtp: Vec<Qwen35Mtp>,
    pub norm: RmsNorm,
    /// Untied head when the checkpoint carries `output.weight`; tied to the
    /// embedding otherwise.
    pub lm_head: Option<Linear>,
}

/// Per-layer decode cache.
pub use crate::nn::HybridCache as Qwen35Kv;

/// A weight-loaded qwen35 plus its config.
pub struct LoadedQwen35 {
    pub model: Qwen35,
    pub config: Qwen35Config,
    /// `None` for GGUF loads (self-contained; no sibling file).
    pub tokenizer_config: Option<crate::tok_config::TokenizerConfig>,
    /// P9 stage 3(c): remote FFN clusters of a partitioned pack — each
    /// layer's `mlp` then holds only the *local* clusters and the pool adds
    /// the rest (exact when every cluster runs). `None` = plain dense.
    pub ffn_pool: Option<std::sync::Arc<crate::nn::ExpertPool>>,
    /// A routed checkpoint's experts (`None`: dense FFNs).
    pub experts: Option<Qwen35Experts>,
    /// The onboarded graph (plain checkpoints; built on first use).
    pub graph: std::sync::OnceLock<crate::onboard::Graph>,
}

fn build(cfg: &Qwen35Config, device: &Device, untied_head: bool) -> Qwen35 {
    build_routed(cfg, device, untied_head, None, 0)
}

/// [`build`] for a checkpoint that may route: `routed` is its expert
/// count (a router and shared-expert gate per layer), `mtp` its `NextN`
/// blocks (attention layers) to load.
fn build_routed(cfg: &Qwen35Config, device: &Device, untied_head: bool, routed: Option<usize>, mtp: usize) -> Qwen35 {
    let norm = |dim: usize, dev: &Device| rms_norm(cfg, dim, dev);
    let linear = bias_free_linear;
    let mlp_cfg = SwiGluMlpConfig {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
    };
    let layer = |attn: bool| Qwen35Layer {
        input_norm: norm(cfg.hidden_size, device),
        post_attn_norm: norm(cfg.hidden_size, device),
        self_attn: attn.then(|| cfg.attention().init(device)),
        linear_attn: (!attn).then(|| GatedDeltaNet::init(&cfg.gdn(), device)),
        mlp: mlp_cfg.init(device),
        router: routed.map(|n| linear(cfg.hidden_size, n, device)),
        shared_gate: routed.map(|_| Param::from_tensor(Tensor::<1>::zeros([cfg.hidden_size], device))),
    };
    let layers = (0..cfg.num_layers).map(|i| layer(cfg.is_attention(i))).collect();
    let mtp = (0..mtp)
        .map(|_| Qwen35Mtp {
            layer: layer(true),
            eh_proj: linear(2 * cfg.hidden_size, cfg.hidden_size, device),
            enorm: norm(cfg.hidden_size, device),
            hnorm: norm(cfg.hidden_size, device),
            head_norm: norm(cfg.hidden_size, device),
        })
        .collect();
    Qwen35 {
        embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device),
        layers,
        mtp,
        norm: norm(cfg.hidden_size, device),
        lm_head: untied_head.then(|| linear(cfg.hidden_size, cfg.vocab_size, device)),
    }
}

/// GGUF (llama.cpp `qwen35` / `qwen35moe` arch) names → this port's
/// parameter paths. Blocks from `trunk_layers` on are the `NextN`/MTP
/// blocks, mapped to `model.mtp.{i}.*` (dense or routed); a routed file
/// (`routed`) leaves its expert banks to the pool
/// ([`crate::onboard::bank`]).
fn gguf_tensor_map_routed(info: &GgufTensorInfo, trunk_layers: usize, routed: bool) -> Option<GgufMap> {
    match info.name.as_str() {
        "token_embd.weight" => {
            return Some(GgufMap::Rename("model.embed_tokens.weight".into()));
        }
        "output_norm.weight" => return Some(GgufMap::Rename("model.norm.weight".into())),
        "output.weight" => return Some(GgufMap::Rename("lm_head.weight".into())),
        _ => {}
    }
    let rest = info.name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if routed && field.ends_with("_exps.weight") {
        return Some(GgufMap::Skip); // read by the expert pool
    }
    if layer >= trunk_layers {
        let i = layer - trunk_layers;
        let mapped = match field {
            "nextn.eh_proj.weight" => "eh_proj.weight".to_string(),
            "nextn.enorm.weight" => "enorm.weight".to_string(),
            "nextn.hnorm.weight" => "hnorm.weight".to_string(),
            "nextn.shared_head_norm.weight" => "head_norm.weight".to_string(),
            f => format!("layer.{}", qwen35_field(f)?),
        };
        return Some(GgufMap::Rename(format!("model.mtp.{i}.{mapped}")));
    }
    if field == "ssm_conv1d.weight" {
        // ggml stores the depthwise kernel squeezed [k, channels]; the
        // Conv1d module wants [channels, 1, k] — same bytes.
        let (&k, &channels) = (info.dims.first()?, info.dims.get(1)?);
        return Some(GgufMap::Reshape(
            format!("model.layers.{layer}.linear_attn.conv1d.weight"),
            vec![channels, 1, k],
        ));
    }
    let mapped = qwen35_field(field)?;
    Some(GgufMap::Rename(format!("model.layers.{layer}.{mapped}")))
}

/// GGUF per-layer field → this port's parameter path (minus the layer
/// prefix). Shared by the GGUF map and the pack loader (and qwen4exp, whose
/// GDN and attention tensors carry the same names and shapes).
pub(crate) fn qwen35_field(field: &str) -> Option<&'static str> {
    Some(match field {
        "attn_norm.weight" => "input_norm.weight",
        "post_attention_norm.weight" => "post_attn_norm.weight",
        // Full-attention layers.
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        // Gated DeltaNet layers.
        "attn_qkv.weight" => "linear_attn.qkv_proj.weight",
        "attn_gate.weight" => "linear_attn.z_proj.weight",
        "ssm_beta.weight" => "linear_attn.beta_proj.weight",
        "ssm_alpha.weight" => "linear_attn.alpha_proj.weight",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_a" => "linear_attn.a",
        "ssm_norm.weight" => "linear_attn.norm.weight",
        "ssm_out.weight" => "linear_attn.out_proj.weight",
        // FFN.
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        // Routed FFN: the shared expert, its gate and the router.
        "ffn_gate_shexp.weight" => "mlp.gate_proj.weight",
        "ffn_up_shexp.weight" => "mlp.up_proj.weight",
        "ffn_down_shexp.weight" => "mlp.down_proj.weight",
        "ffn_gate_inp.weight" => "router.weight",
        "ffn_gate_inp_shexp.weight" => "shared_gate",
        _ => return None,
    })
}

/// Load a qwen35 model straight from a GGUF file — the classic f32 path,
/// which is [`load_from_gguf_quantized`] with quantization off. One import
/// path serves every precision (P9's "single path" rule).
///
/// # Errors
///
/// As [`load_from_gguf_quantized`].
pub fn load_from_gguf(path: &Path, device: &Device) -> Result<LoadedQwen35, ImportError> {
    load_from_gguf_quantized(path, device, QuantPolicy::Off)
}

/// **Streaming** GGUF import with optional keep-quantized weights.
///
/// One tensor at a time is dequantized to f32 (whatever the source stored —
/// BF16, K-quants, IQ quants), moved to the device, **re-quantized** per
/// `policy` when eligible, and assigned. Peak memory is the finished model
/// plus a single f32 tensor — never the whole model at f32, which is what
/// makes the 27B tier loadable at all (its f32 form is ~109 GB).
///
/// # Errors
///
/// An [`ImportError::Parse`] naming `path` for: a file that does not open
/// or parse as GGUF; a header [`Qwen35Config::from_gguf`] refuses; a tensor
/// name the architecture has no place for; a dimension that does not fit
/// `usize`; a tensor that does not read/dequantize or whose shape its field
/// rejects; or a trunk tensor count other than the architecture's.
pub fn load_from_gguf_quantized(
    path: &Path,
    device: &Device,
    policy: QuantPolicy,
) -> Result<LoadedQwen35, ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: path.to_path_buf(),
        reason,
    };
    let f = GgufFile::open(path).map_err(|e| parse(e.to_string()))?;
    let config = Qwen35Config::from_gguf(&f).map_err(parse)?;
    let untied = f.tensor("output.weight").is_some();
    let trunk = config.num_layers;
    let routed = routed_header(&f);
    // NextN blocks load for dense and routed files alike: either drafts
    // through the shared MTP graph.
    let mtp = mtp_layers(&f);
    let model = build_routed(&config, device, untied, routed.map(|r| r.0), mtp);
    // The file's own k-quant blocks run natively (the `weights-precision`
    // knob may still pick f32 or Q8 per machine); those tensors are never
    // read as f32 below.
    let (mut model, native) = if policy == QuantPolicy::Off {
        let routed_map = routed.is_some();
        crate::import::nativize(model, &f, &|t| gguf_tensor_map_routed(t, trunk, routed_map), &|n| n, &crate::auto::file_id(path), device, routed.is_some())
    } else {
        (model, std::collections::HashMap::new())
    };
    let native: std::collections::HashSet<String> = native.into_values().collect();

    // The pack-less path: every tensor is read and quantized straight out of
    // the GGUF, which on a spinning array is the slowest load there is. Bytes
    // come from the tensors' own on-disk sizes, so the rate reported is the
    // disk's, not the f32 expansion's.
    // A dense NextN block: its own tensors, whatever the converter kept
    // (each must still map, or the load fails on the name).
    let dense_mtp = f.tensors.iter().filter(|t| t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(l, _)| l.parse::<usize>().ok()).is_some_and(|l| l >= trunk)).count();
    let expected = expected_tensor_count(&config, untied) + routed.map_or(dense_mtp, |_| 2 * trunk + 17 * mtp);
    crate::progress::begin(
        crate::progress::Phase::Loading,
        expected as u64,
        crate::progress::Unit::Tensors,
    );
    let mut assigned = 0usize;
    let mut bytes_read = 0u64;
    for info in &f.tensors {
        let mapped = gguf_tensor_map_routed(info, trunk, routed.is_some())
            .ok_or_else(|| parse(format!("unmapped tensor name '{}'", info.name)))?;
        let (name, shape) = match mapped {
            GgufMap::Skip => continue,
            GgufMap::Rename(name) => (name, dims_usize(info.dims.iter().rev()).map_err(parse)?),
            GgufMap::Reshape(name, shape) => (name, dims_usize(shape.iter()).map_err(parse)?),
        };
        if native.contains(&info.name) {
            assigned += 1;
            bytes_read += info.byte_len();
            crate::progress::advance(assigned as u64, bytes_read);
            continue;
        }
        let values = f
            .read_tensor_f32(&info.name)
            .map_err(|e| parse(e.to_string()))?;
        assign_param(
            &mut model,
            &name,
            ParamSrc::F32 { values, shape },
            policy,
            device,
        )
        .map_err(parse)?;
        assigned += 1;
        bytes_read += info.byte_len();
        crate::progress::advance(assigned as u64, bytes_read);
    }

    // Both directions of completeness, loudly: every mapped tensor landed
    // (assign_param errors otherwise) and the count matches what the
    // architecture requires.
    if assigned != expected {
        return Err(parse(format!(
            "GGUF supplied {assigned} trunk tensors, the architecture needs {expected}"
        )));
    }
    let experts = match routed {
        None => None,
        Some((n_experts, top_k)) => {
            let shared: Vec<SwiGluMlp> = model.layers.iter().chain(model.mtp.iter().map(|m| &m.layer)).map(|l| l.mlp.clone()).collect();
            let rows = crate::onboard::bank::expert_rows(&f, trunk + mtp, n_experts, config.hidden_size, QuantPolicy::Off).map_err(parse)?;
            let pool = std::sync::Arc::new(crate::onboard::moe::with_shared(rows, &shared));
            Some(Qwen35Experts { n_experts, top_k, pool })
        }
    };
    Ok(LoadedQwen35 {
        model,
        config,
        tokenizer_config: None,
        ffn_pool: None,
        experts,
        graph: std::sync::OnceLock::new(),
    })
}

/// GGUF `u64` dims as `usize`, or which one does not fit (a 32-bit target).
fn dims_usize<'a>(dims: impl Iterator<Item = &'a u64>) -> Result<Vec<usize>, String> {
    dims.map(|&d| usize::try_from(d).map_err(|_| format!("dimension {d} does not fit usize")))
        .collect()
}

/// A routed (`qwen35moe`) header's `(expert_count, expert_used_count)`.
fn routed_header(f: &GgufFile) -> Option<(usize, usize)> {
    let arch = f.architecture()?;
    let n = |k: &str| f.get(&format!("{arch}.{k}")).and_then(GgufValue::as_u64).and_then(|v| usize::try_from(v).ok());
    Some((n("expert_count")?, n("expert_used_count")?)).filter(|&(e, k)| e > 0 && k > 0)
}

/// The header's `NextN` block count.
fn mtp_layers(f: &GgufFile) -> usize {
    f.architecture()
        .and_then(|a| f.get(&format!("{a}.nextn_predict_layers")))
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0)
}

/// How many trunk tensors a checkpoint must supply (the completeness gate's
/// other half). Per attention layer 11 (2 norms + q/k/v/o + q/k norm +
/// 3 FFN), per `DeltaNet` layer 14 (2 norms + qkv/z + β/α/dt/a + conv +
/// ssm-norm + out + 3 FFN), plus embedding, final norm, and the untied head
/// when present.
fn expected_tensor_count(cfg: &Qwen35Config, untied: bool) -> usize {
    let per_layer: usize = (0..cfg.num_layers)
        .map(|i| if cfg.is_attention(i) { 11 } else { 14 })
        .sum();
    per_layer + 2 + usize::from(untied)
}

/// Where a parameter's data comes from: raw f32 (the GGUF streaming path —
/// transposed/quantized here) or a ready 2-D tensor (the pack path — already
/// `[in, out]` at its chosen precision).
pub enum ParamSrc {
    F32 {
        values: Vec<f32>,
        shape: Vec<usize>,
    },
    /// Boxed: a ready tensor is ~256 bytes against `F32`'s ~48. This is a
    /// load-time value, so the extra allocation is free and the enum stops
    /// carrying the larger variant's footprint everywhere.
    Ready2(Box<Tensor<2>>),
}

/// A linear weight from either source.
fn take_linear(
    ready: Option<Tensor<2>>,
    values: Vec<f32>,
    shape: &[usize],
    policy: QuantPolicy,
    device: &Device,
) -> Result<Tensor<2>, String> {
    ready.map_or_else(|| linear_weight(values, shape, policy, device), Ok)
}

/// One parameter's data on its way into a module field: the raw values
/// and shape, the ready tensor when the pack supplied one, and what a
/// linear needs to be transposed/quantized.
struct RawParam<'a> {
    values: Vec<f32>,
    shape: &'a [usize],
    ready: Option<Tensor<2>>,
    policy: QuantPolicy,
    device: &'a Device,
}

impl RawParam<'_> {
    /// A 1-D parameter (norm gammas, `dt_bias`, `a`).
    fn vector(self) -> Result<Tensor<1>, String> {
        let &[n] = self.shape else {
            return Err(format!("expected 1-D, got {:?}", self.shape));
        };
        Ok(device_tensor::<1>(self.values, [n], self.device))
    }

    /// A linear weight from either source.
    fn linear(self) -> Result<Tensor<2>, String> {
        take_linear(
            self.ready,
            self.values,
            self.shape,
            self.policy,
            self.device,
        )
    }
}

/// Route one field of an attention block.
fn assign_attn_field(
    attn: &mut GqaAttention,
    field: &str,
    raw: RawParam<'_>,
) -> Result<(), String> {
    match field {
        "q_proj.weight" => attn.q_proj.weight = Param::from_tensor(raw.linear()?),
        "k_proj.weight" => attn.k_proj.weight = Param::from_tensor(raw.linear()?),
        "v_proj.weight" => attn.v_proj.weight = Param::from_tensor(raw.linear()?),
        "o_proj.weight" => attn.o_proj.weight = Param::from_tensor(raw.linear()?),
        "q_norm.weight" => {
            attn.q_norm.as_mut().expect("qk-normed").gamma = Param::from_tensor(raw.vector()?);
        }
        "k_norm.weight" => {
            attn.k_norm.as_mut().expect("qk-normed").gamma = Param::from_tensor(raw.vector()?);
        }
        other => return Err(format!("unknown attention field '{other}'")),
    }
    Ok(())
}

/// Route one field of a `DeltaNet` block.
fn assign_delta_field(
    delta: &mut GatedDeltaNet,
    field: &str,
    raw: RawParam<'_>,
) -> Result<(), String> {
    match field {
        "qkv_proj.weight" => delta.qkv_proj.weight = Param::from_tensor(raw.linear()?),
        "z_proj.weight" => delta.z_proj.weight = Param::from_tensor(raw.linear()?),
        "beta_proj.weight" => delta.beta_proj.weight = Param::from_tensor(raw.linear()?),
        "alpha_proj.weight" => delta.alpha_proj.weight = Param::from_tensor(raw.linear()?),
        "out_proj.weight" => delta.out_proj.weight = Param::from_tensor(raw.linear()?),
        "dt_bias" => delta.dt_bias = Param::from_tensor(raw.vector()?),
        "a" => delta.a = Param::from_tensor(raw.vector()?),
        "norm.weight" => delta.norm.gamma = Param::from_tensor(raw.vector()?),
        "conv1d.weight" => {
            let &[ch, one, k] = raw.shape else {
                return Err(format!("conv kernel must be 3-D, got {:?}", raw.shape));
            };
            if one != 1 {
                return Err(format!("conv kernel middle dim must be 1, got {one}"));
            }
            delta.conv1d.weight =
                Param::from_tensor(device_tensor::<3>(raw.values, [ch, 1, k], raw.device));
        }
        other => return Err(format!("unknown DeltaNet field '{other}'")),
    }
    Ok(())
}

/// Route one layer field (`name` is the full path, for the error text):
/// the norms and MLP here, the block fields on to their block.
fn assign_layer_field(
    layer: &mut Qwen35Layer,
    name: &str,
    field: &str,
    raw: RawParam<'_>,
) -> Result<(), String> {
    match field {
        "input_norm.weight" => layer.input_norm.gamma = Param::from_tensor(raw.vector()?),
        "post_attn_norm.weight" => layer.post_attn_norm.gamma = Param::from_tensor(raw.vector()?),
        "mlp.gate_proj.weight" => layer.mlp.gate_proj.weight = Param::from_tensor(raw.linear()?),
        "mlp.up_proj.weight" => layer.mlp.up_proj.weight = Param::from_tensor(raw.linear()?),
        "mlp.down_proj.weight" => layer.mlp.down_proj.weight = Param::from_tensor(raw.linear()?),
        "router.weight" => {
            // The router stays f32 (never activation-quantized).
            let &[out, inp] = raw.shape else {
                return Err(format!("router must be 2-D, got {:?}", raw.shape));
            };
            let w = device_tensor::<2>(raw.values, [out, inp], raw.device).transpose();
            layer.router.as_mut().ok_or_else(|| format!("'{name}' on a dense layer"))?.weight = Param::from_tensor(w);
        }
        "shared_gate" => {
            let v = raw.vector()?;
            *layer.shared_gate.as_mut().ok_or_else(|| format!("'{name}' on a dense layer"))? = Param::from_tensor(v);
        }
        _ => {
            if let Some(attn_field) = field.strip_prefix("self_attn.") {
                let attn = layer.self_attn.as_mut().ok_or_else(|| {
                    format!("'{name}' targets an attention block on a DeltaNet layer")
                })?;
                return assign_attn_field(attn, attn_field, raw);
            }
            if let Some(delta_field) = field.strip_prefix("linear_attn.") {
                let delta = layer.linear_attn.as_mut().ok_or_else(|| {
                    format!("'{name}' targets a DeltaNet block on an attention layer")
                })?;
                return assign_delta_field(delta, delta_field, raw);
            }
            return Err(format!("unknown layer field '{field}'"));
        }
    }
    Ok(())
}

/// Route one mapped tensor into its module field. An unknown path is a loud
/// error — silence here would mean silently dropped weights.
fn assign_param(
    model: &mut Qwen35,
    name: &str,
    src: ParamSrc,
    policy: QuantPolicy,
    device: &Device,
) -> Result<(), String> {
    let (values, shape_vec, ready): (Vec<f32>, Vec<usize>, Option<Tensor<2>>) = match src {
        ParamSrc::F32 { values, shape } => (values, shape, None),
        ParamSrc::Ready2(t) => (Vec::new(), t.dims().to_vec(), Some(*t)),
    };
    let raw = RawParam {
        values,
        shape: shape_vec.as_slice(),
        ready,
        policy,
        device,
    };

    match name {
        "model.embed_tokens.weight" => {
            // Embeddings stay float — token gather has no quantized kernel.
            let t = if let Some(t) = raw.ready {
                t
            } else {
                let &[v, h] = raw.shape else {
                    return Err(format!("embedding must be 2-D, got {:?}", raw.shape));
                };
                device_tensor::<2>(raw.values, [v, h], device)
            };
            model.embed_tokens.weight = Param::from_tensor(t);
            return Ok(());
        }
        "model.norm.weight" => {
            model.norm.gamma = Param::from_tensor(raw.vector()?);
            return Ok(());
        }
        "lm_head.weight" => {
            let head = model
                .lm_head
                .as_mut()
                .ok_or("checkpoint has output.weight but the model built a tied head")?;
            head.weight = Param::from_tensor(raw.linear()?);
            return Ok(());
        }
        _ => {}
    }

    if let Some(rest) = name.strip_prefix("model.mtp.") {
        let (i, field) = rest.split_once('.').ok_or_else(|| format!("bad MTP path '{name}'"))?;
        let i: usize = i.parse().map_err(|_| format!("bad MTP index in '{name}'"))?;
        let mtp = model.mtp.get_mut(i).ok_or_else(|| format!("MTP block {i} out of range"))?;
        match field {
            "eh_proj.weight" => mtp.eh_proj.weight = Param::from_tensor(raw.linear()?),
            "enorm.weight" => mtp.enorm.gamma = Param::from_tensor(raw.vector()?),
            "hnorm.weight" => mtp.hnorm.gamma = Param::from_tensor(raw.vector()?),
            "head_norm.weight" => mtp.head_norm.gamma = Param::from_tensor(raw.vector()?),
            f => {
                let f = f.strip_prefix("layer.").ok_or_else(|| format!("unknown MTP field '{f}'"))?;
                return assign_layer_field(&mut mtp.layer, name, f, raw);
            }
        }
        return Ok(());
    }
    let rest = name
        .strip_prefix("model.layers.")
        .ok_or_else(|| format!("unknown parameter path '{name}'"))?;
    let (layer, field) = rest
        .split_once('.')
        .ok_or_else(|| format!("bad layer path '{name}'"))?;
    let layer: usize = layer
        .parse()
        .map_err(|_| format!("bad layer in '{name}'"))?;
    let layer = model
        .layers
        .get_mut(layer)
        .ok_or_else(|| format!("layer {layer} out of range"))?;
    assign_layer_field(layer, name, field, raw)
}

/// How each GGUF tensor enters a `.mummu` pack (see `crate::pack`).
#[must_use]
pub fn pack_actions(
    info: &GgufTensorInfo,
    trunk_layers: usize,
) -> Option<crate::pack::ImportAction> {
    use crate::pack::ImportAction as A;
    match info.name.as_str() {
        "token_embd.weight" => return Some(A::Embedding),
        "output_norm.weight" => return Some(A::Vector),
        "output.weight" => return Some(A::Linear),
        _ => {}
    }
    let rest = info.name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= trunk_layers {
        return Some(A::Skip);
    }
    Some(match field {
        "ssm_conv1d.weight" => A::Conv,
        "attn_norm.weight"
        | "post_attention_norm.weight"
        | "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "ssm_dt.bias"
        | "ssm_a"
        | "ssm_norm.weight" => A::Vector,
        _ => {
            qwen35_field(field)?; // known linear fields only
            A::Linear
        }
    })
}

/// The FFN entry names of every trunk layer.
///
/// Re-exported from [`crate::partition::ffn_names`], which is where it
/// belongs: every dense decoder in the zoo stores the same GGUF triple, so
/// this is not a qwen35 fact. Kept as a path so existing callers do not move.
pub use crate::partition::ffn_names;

#[cfg(test)]
/// Verify-mode radial lookahead on? (`MUMMU_TRACE=lookahead`). One env
/// read per process; anything but `verify` is off — there is no commit mode
/// until verify-mode acceptance earns it.
fn lookahead_verify() -> bool {
    crate::trace::on("lookahead")
}

#[cfg(test)]
/// Allocator trace on? (`MUMMU_TRACE=pool`): every prefill span samples the
/// accelerator's pool after each of its layers there and reports the peaks
/// — what a request's working set really is, against what the pool keeps.
/// Each sample waits for the device, so this slows prefill; diagnosis only.
fn pool_trace() -> bool {
    crate::trace::on("pool")
}

#[cfg(test)]
/// One forward span's pool readings on its accelerator (see [`pool_trace`]).
#[derive(Default)]
struct PoolTrace {
    device: Option<Device>,
    start: (u64, u64),
    peak: (u64, u64),
}

#[cfg(test)]
impl PoolTrace {
    /// Sample `device` if it is an accelerator: `(reserved, in_use)`.
    fn sample(&mut self, device: &Device) {
        if crate::backend::is_flex(device) {
            return;
        }
        let Some(u) = device.memory_pool_usage() else {
            return;
        };
        let now = (u.bytes_reserved, u.bytes_in_use);
        if self.device.is_none() {
            self.device = Some(device.clone());
            self.start = now;
        }
        self.peak = (self.peak.0.max(now.0), self.peak.1.max(now.1));
    }

    fn report(&mut self, t: usize, past: usize) {
        let Some(device) = self.device.clone() else {
            return;
        };
        self.sample(&device);
        let mib = |b: u64| b >> 20;
        eprintln!(
            "[mummu] pool trace: span of {t} at {past}: reserved {} -> peak {} MiB, in use {} -> peak {} MiB",
            mib(self.start.0),
            mib(self.peak.0),
            mib(self.start.1),
            mib(self.peak.1),
        );
    }
}

#[cfg(test)]
/// Residual-geometry probe on? (`MUMMU_TRACE=residual`).
fn residual_probe() -> bool {
    crate::trace::on("residual")
}

#[cfg(test)]
/// A scratch copy of one layer's decode state for speculation: tensor
/// clones are refcounted handles, and burn ops never mutate buffers in
/// place, so the speculative forward can freely reassign the scratch
/// struct's fields while the real cache entry stays untouched. Cheap by
/// construction — this is the "never pollute S" rule made structural.
fn snapshot_kv(kv: &Qwen35Kv) -> Qwen35Kv {
    match kv {
        Qwen35Kv::Attn(k) => Qwen35Kv::Attn(k.clone()),
        Qwen35Kv::Delta(d) => Qwen35Kv::Delta(DeltaState {
            conv: d.conv.clone(),
            state: d.state.clone(),
            host_conv: d.host_conv.clone(),
            host_state: d.host_state.clone(),
            middle: d.middle.clone(),
        }),
    }
}

/// Pack tensor name → parameter path (the pack keeps GGUF names).
fn pack_param_path(name: &str, trunk_layers: usize) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if layer >= trunk_layers {
        return None;
    }
    if field == "ssm_conv1d.weight" {
        return Some(format!("model.layers.{layer}.linear_attn.conv1d.weight"));
    }
    Some(format!("model.layers.{layer}.{}", qwen35_field(field)?))
}

/// Load from a `.mummu` pack, choosing each tensor's precision through
/// `choose` (the planner's tiering hook — per tensor, so a policy can mix
/// levels). Quantized levels arrive pre-packed (no re-quantization).
///
/// # Errors
///
/// An [`ImportError::Parse`] naming `dir` for: a pack that does not open,
/// or whose header [`Qwen35Config::from_gguf`] refuses; an entry with no
/// stored precision, or one that does not read; a tensor its field rejects;
/// or a trunk tensor count other than the architecture's.
pub fn load_from_pack(
    dir: &Path,
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
) -> Result<LoadedQwen35, ImportError> {
    load_from_pack_inner(dir, device, choose, None, None)
}

/// Load a **partitioned** pack with only `local(layer)` FFN clusters in each
/// layer's `mlp`.
///
/// Each entry is at the level `choose` picks for it; the caller attaches the
/// remote clusters as an `ExpertPool` via [`LoadedQwen35::with_ffn_pool`].
/// Every layer must keep at least one local cluster.
///
/// # Errors
///
/// As [`load_from_pack`], plus: a Hadamard-folded checkpoint (its
/// down-projection transform spans the whole FFN axis); a pack with no FFN
/// partition; a layer whose `local` set is empty or names a cluster the
/// partition does not have.
pub fn load_from_pack_partitioned(
    dir: &Path,
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
    local: &dyn Fn(usize) -> Vec<usize>,
) -> Result<LoadedQwen35, ImportError> {
    load_from_pack_inner(dir, device, choose, Some(local), None)
}

/// [`load_from_pack_partitioned`], with the **embedding table pinned to
/// `embed_device`** instead of following the rest of the model.
///
/// An embedding is a gather, not a matmul, so it is the one large tensor a
/// pack never quantizes — on the 27B it is 5.09 GB, a quarter of the model,
/// and it is read once per token while a layer's weights are read 65 times.
/// Holding it on the host frees that VRAM for weights that actually compute,
/// at the cost of one `[1, hidden]` transfer per token.
///
/// # Errors
///
/// As [`load_from_pack_partitioned`].
pub fn load_from_pack_partitioned_split(
    dir: &Path,
    device: &Device,
    embed_device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
    local: &dyn Fn(usize) -> Vec<usize>,
) -> Result<LoadedQwen35, ImportError> {
    load_from_pack_inner(dir, device, choose, Some(local), Some(embed_device))
}

/// Load a pack with **each layer on its own device** — the dense-model
/// placement (llama.cpp calls the knob `n_gpu_layers`).
///
/// `layer_device(l)` says where layer `l` lives; every tensor of that layer,
/// trunk and FFN alike, is loaded there, so a layer never crosses a device
/// boundary mid-computation. Activations cross once, where the assignment
/// changes.
///
/// This exists because the cluster-granular path is the wrong shape for a
/// dense model: it splits each layer's FFN across devices, and since every
/// cluster runs on every token there is no selectivity to pay for the
/// crossing — measured at 24.7 s/tok against 4.8 for keeping layers whole.
/// Cluster granularity stays right for a routed `MoE`, where only top-k
/// experts are touched.
///
/// # Errors
///
/// An [`ImportError::Parse`] naming `dir` for: a pack that does not open,
/// or whose header [`Qwen35Config::from_gguf`] refuses; an entry with no
/// stored precision, or one that does not read; a tensor its field rejects;
/// or a trunk tensor count other than the architecture's.
pub fn load_from_pack_layered(
    dir: &Path,
    layer_device: &dyn Fn(usize) -> Device,
    embed_device: &Device,
    head_device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
) -> Result<LoadedQwen35, ImportError> {
    use crate::pack::{Pack, Role};
    let parse = |reason: String| ImportError::Parse {
        file: dir.to_path_buf(),
        reason,
    };
    let pack = Pack::open(dir).map_err(parse)?;
    let header = pack.header().map_err(parse)?;
    let config = Qwen35Config::from_gguf(&header).map_err(parse)?;
    let untied = pack.entry("output.weight").is_some();
    let trunk = config.num_layers;

    // Build the skeleton on the HOST, never on an accelerator.
    //
    // `build` materializes every parameter as f32. Building it on layer 0's
    // device asked ONE device for the whole model at f32 — measured from the
    // manifest, 100.20 GiB against a card with ~13 GiB usable, a 7.7x
    // overshoot — so allocation failed roughly a thousand times and the card
    // ended up holding nothing while the planner reported 44 of 64 layers
    // placed. None of it was ever needed: the loop below replaces every
    // parameter through `assign_param`, which takes the destination device
    // per tensor, and the `assigned != expected` check proves none is
    // missed. These are dead allocations — every one is overwritten before
    // any reader sees it — so dropping them cannot change results.
    //
    // The per-layer `to_device` pre-move goes for the same reason: it moved
    // f32 skeleton weights onto the card purely to overwrite them.
    let build_host = crate::backend::cpu_device();
    let mut model = build(&config, &build_host, untied);

    // A cold load is a multi-minute disk read (~17 GB for the 27B off an
    // HDD), and nothing else prints between the fit plan and "resident" —
    // without these lines a slow load is indistinguishable from a hang.
    // Bytes come from the pack's own read counter, so the line reports what
    // actually came off the disk.
    let expected = expected_tensor_count(&config, untied);
    let load_started = std::time::Instant::now();
    let mut last_progress = std::time::Instant::now();
    // Announce before the first read: the embedding is a single multi-GiB
    // range near the front of the manifest, so the first between-tensor
    // progress check can be tens of seconds out.
    eprintln!("[mummu] load: assigning {expected} tensors from the pack");
    // The same numbers, structured, for a progress bar: the print above is
    // throttled to one line per 15 s so `docker logs` stays readable, which is
    // far too coarse for a bar. See `crate::progress`.
    crate::progress::begin(
        crate::progress::Phase::Loading,
        expected as u64,
        crate::progress::Unit::Tensors,
    );

    let mut assigned = 0usize;
    for entry in &pack.manifest.tensors {
        let Some(path) = pack_param_path(&entry.name, trunk) else {
            continue;
        };
        // Which device this tensor belongs on: its layer's, or the special
        // homes for the embedding and the head.
        let device = match entry.role {
            Role::Embedding => embed_device.clone(),
            _ => layer_of_path(&path).map_or_else(|| head_device.clone(), &layer_device),
        };
        let precision = stored_precision(entry, choose)
            .ok_or_else(|| parse(format!("'{}' has no stored precision", entry.name)))?;
        // Weights live as long as the placement: exact-size allocations on
        // an accelerator (`backend::persistent`).
        crate::backend::persistent(&device, || {
            let src = match entry.role {
                Role::Linear | Role::Expert { .. } | Role::Embedding => ParamSrc::Ready2(Box::new(
                    pack.tensor::<2>(entry, precision, &device).map_err(parse)?,
                )),
                Role::Vector | Role::Conv => ParamSrc::F32 {
                    values: pack.read_f32(entry).map_err(parse)?,
                    shape: entry.shape.clone(),
                },
            };
            assign_param(&mut model, &path, src, QuantPolicy::Off, &device).map_err(parse)
        })?;
        assigned += 1;
        // Every tensor, not every 15 s: three relaxed stores next to a
        // multi-megabyte disk read and a dequantize.
        crate::progress::advance(assigned as u64, pack.bytes_read());
        if last_progress.elapsed().as_secs() >= 15 {
            let gib = f64_from_u64(pack.bytes_read()) / f64::from(1u32 << 30);
            let secs = load_started.elapsed().as_secs_f64();
            eprintln!(
                "[mummu] load: {assigned}/{expected} tensors — {gib:.2} GiB off the pack in {secs:.0}s ({:.0} MB/s)",
                f64_from_u64(pack.bytes_read()) / f64::from(1u32 << 20) / secs,
            );
            last_progress = std::time::Instant::now();
        }
    }
    // Every parameter above was assigned onto its own device. Pin the three
    // specials, which the pack may not cover on every path; `to_device` is a
    // no-op for a tensor already home.
    model.embed_tokens = model.embed_tokens.clone().to_device(embed_device);
    model.norm = model.norm.clone().to_device(head_device);
    if let Some(h) = model.lm_head.take() {
        model.lm_head = Some(h.to_device(head_device));
    }
    if assigned != expected {
        return Err(parse(format!(
            "pack supplied {assigned} trunk tensors, the architecture needs {expected}"
        )));
    }
    Ok(LoadedQwen35 {
        model,
        config,
        tokenizer_config: None,
        ffn_pool: None,
        experts: None,
        graph: std::sync::OnceLock::new(),
    })
}

/// Move whole layers of a resident [`load_from_pack_layered`] model to
/// `device`, re-reading each of their tensors from the pack at the precision
/// `choose` names. Returns the bytes read off the pack.
///
/// This is how a placement changes without a reload: a layer is ~220 MiB of
/// the 27B, so moving a few costs seconds where reloading the model costs
/// minutes of disk. Tensors are re-read rather than converted from their
/// current home because the two homes keep different precisions (the host
/// runs Q4 for its bandwidth, the card whatever its mix chose), and a
/// requantized copy compounds two roundings where the pack's blob has one —
/// measured 0.0997 vs 0.1090 for Q8-then-requantize on the ladder probe.
///
/// Every tensor of a moved layer lands on `device` before the old copy is
/// released (it is replaced in place), so the peak is the old layer plus the
/// new one, never the whole model twice. The forward pass follows each
/// layer's own device (see `Qwen35::forward`), so a model placed as any mix
/// of layers runs unchanged. Caches are per generation, so the caller must
/// hold the model exclusively (no generation in flight) — `&mut` says so.
///
/// # Errors
/// A pack that cannot be read, or a tensor it does not store.
pub fn relocate_layers(
    loaded: &mut LoadedQwen35,
    dir: &Path,
    layers: &[usize],
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
) -> Result<u64, ImportError> {
    use crate::pack::{Pack, Role};
    let parse = |reason: String| ImportError::Parse {
        file: dir.to_path_buf(),
        reason,
    };
    if layers.is_empty() {
        return Ok(0);
    }
    let pack = Pack::open(dir).map_err(parse)?;
    let trunk = loaded.config.num_layers;
    if let Some(&bad) = layers.iter().find(|&&l| l >= trunk) {
        return Err(parse(format!("layer {bad} is past the trunk ({trunk})")));
    }
    let mut moved = 0usize;
    for entry in &pack.manifest.tensors {
        let Some(path) = pack_param_path(&entry.name, trunk) else {
            continue;
        };
        if !layer_of_path(&path).is_some_and(|l| layers.contains(&l)) {
            continue;
        }
        let precision = stored_precision(entry, choose)
            .ok_or_else(|| parse(format!("'{}' has no stored precision", entry.name)))?;
        let model = &mut loaded.model;
        crate::backend::persistent(device, || {
            let src = match entry.role {
                Role::Linear | Role::Expert { .. } | Role::Embedding => ParamSrc::Ready2(Box::new(
                    pack.tensor::<2>(entry, precision, device).map_err(parse)?,
                )),
                Role::Vector | Role::Conv => ParamSrc::F32 {
                    values: pack.read_f32(entry).map_err(parse)?,
                    shape: entry.shape.clone(),
                },
            };
            assign_param(model, &path, src, QuantPolicy::Off, device).map_err(parse)
        })?;
        moved += 1;
    }
    if moved == 0 {
        return Err(parse(format!(
            "the pack holds no tensors for layers {layers:?}"
        )));
    }
    Ok(pack.bytes_read())
}

/// The device a layer of a resident model lives on (its input norm's, which
/// is where `forward` moves the activations for it).
#[must_use]
pub fn layer_device(loaded: &LoadedQwen35, layer: usize) -> Option<Device> {
    loaded
        .model
        .layers
        .get(layer)
        .map(|l| l.input_norm.gamma.val().device())
}

/// The layer index a parameter path belongs to, if any
/// (`model.layers.7.mlp.gate_proj.weight` -> 7).
fn layer_of_path(path: &str) -> Option<usize> {
    path.strip_prefix("model.layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// One layer's FFN restricted to `clusters` of a partitioned pack, at
/// `precision`, in Linear layout.
///
/// The local slab or a remote executor's weights: columns of gate/up and
/// rows of down are sliced straight from the stored bytes (no
/// re-quantization).
///
/// # Errors
///
/// A pack with no FFN partition; a `layer` past it; a cluster index the
/// layer does not have, or an empty cluster set; a gate/up/down entry the
/// pack does not carry; or a slice that does not read.
///
/// # Panics
///
/// When a partition entry stores no precision level at all — a pack
/// invariant the writer enforces.
pub fn load_ffn_clusters(
    pack: &crate::pack::Pack,
    layer: usize,
    clusters: &[usize],
    precision: crate::pack::Precision,
    device: &Device,
) -> Result<crate::nn::ExpertWeights, String> {
    use burn::module::Param;
    let part = pack
        .manifest
        .ffn_partition
        .as_ref()
        .ok_or("pack has no FFN partition")?;
    let spans = part.layers.get(layer).ok_or("layer out of range")?;
    let names = &part.names[layer];
    let ranges: Vec<(usize, usize)> = clusters
        .iter()
        .map(|&c| {
            spans
                .get(c)
                .map(|s| (s.start, s.len))
                .ok_or_else(|| format!("cluster {c} out of range"))
        })
        .collect::<Result<_, _>>()?;
    if ranges.is_empty() {
        return Err(format!("layer {layer}: empty cluster set"));
    }
    let entry = |name: &str| pack.entry(name).ok_or_else(|| format!("missing {name}"));
    let level_of =
        |e: &crate::pack::TensorEntry| stored_precision(e, &|_| precision).expect("stored level");
    let gate = entry(&names[0])?;
    let up = entry(&names[1])?;
    let down = entry(&names[2])?;
    Ok(crate::nn::ExpertWeights {
        gate: Param::from_tensor(pack.tensor_cols(gate, level_of(gate), &ranges, device)?),
        up: Param::from_tensor(pack.tensor_cols(up, level_of(up), &ranges, device)?),
        down: Param::from_tensor(pack.tensor_rows(down, level_of(down), &ranges, device)?),
    })
}

impl LoadedQwen35 {
    /// Attach the remote FFN clusters (one pool row per layer, ragged).
    ///
    /// # Panics
    ///
    /// When the pool does not have exactly one row per trunk layer, or the
    /// checkpoint is Hadamard-folded (remote clusters would split the
    /// down-projection's transform).
    #[must_use]
    pub fn with_ffn_pool(mut self, pool: std::sync::Arc<crate::nn::ExpertPool>) -> Self {
        assert_eq!(
            pool.num_layers(),
            self.config.num_layers,
            "FFN pool must have one row per layer"
        );
        assert!(
            self.config.hadamard.is_none(),
            "a Hadamard-folded checkpoint cannot run with remote FFN clusters"
        );
        self.ffn_pool = Some(pool);
        self.graph = std::sync::OnceLock::new();
        self
    }
}

/// The level `choose` picks for `entry` when the pack stores it, else the
/// best level it does store (`None` for an entry with no level at all).
fn stored_precision(
    entry: &crate::pack::TensorEntry,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
) -> Option<crate::pack::Precision> {
    let wanted = choose(entry);
    if entry.precisions.contains_key(&wanted) {
        Some(wanted)
    } else {
        entry.precisions.keys().max().copied()
    }
}

/// Partitioned FFN entries → `(layer, proj index)`, for the local-cluster
/// path; empty when no partitioned load was asked for.
fn ffn_partition_index(
    pack: &crate::pack::Pack,
    partitioned: bool,
) -> Result<std::collections::HashMap<&str, (usize, usize)>, String> {
    match (partitioned, &pack.manifest.ffn_partition) {
        (true, Some(part)) => Ok(part
            .names
            .iter()
            .enumerate()
            .flat_map(|(l, n)| {
                n.iter()
                    .enumerate()
                    .map(move |(i, name)| (name.as_str(), (l, i)))
            })
            .collect()),
        (true, None) => Err("partitioned load requested but the pack has no FFN partition".into()),
        (false, _) => Ok(std::collections::HashMap::new()),
    }
}

/// One partitioned FFN entry (`slot` = its `(layer, proj index)`) restricted
/// to that layer's local `clusters`, at the level `choose` picks: columns of
/// gate/up, rows of down.
fn load_local_ffn(
    pack: &crate::pack::Pack,
    entry: &crate::pack::TensorEntry,
    slot: (usize, usize),
    clusters: &[usize],
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
    device: &Device,
) -> Result<Tensor<2>, String> {
    let (layer, proj) = slot;
    let part = pack.manifest.ffn_partition.as_ref().expect("checked above");
    let spans = &part.layers[layer];
    let ranges: Vec<(usize, usize)> = clusters
        .iter()
        .map(|&c| {
            spans
                .get(c)
                .map(|s| (s.start, s.len))
                .ok_or_else(|| format!("layer {layer}: cluster {c} out of range"))
        })
        .collect::<Result<_, _>>()?;
    if ranges.is_empty() {
        return Err(format!(
            "layer {layer}: no local FFN cluster (every layer needs one)"
        ));
    }
    let precision = stored_precision(entry, choose).expect("stored level");
    if proj == 2 {
        pack.tensor_rows(entry, precision, &ranges, device)
    } else {
        pack.tensor_cols(entry, precision, &ranges, device)
    }
}

fn load_from_pack_inner(
    dir: &Path,
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
    local: Option<&dyn Fn(usize) -> Vec<usize>>,
    embed_device: Option<&Device>,
) -> Result<LoadedQwen35, ImportError> {
    use crate::pack::{Pack, Role};
    let parse = |reason: String| ImportError::Parse {
        file: dir.to_path_buf(),
        reason,
    };
    let pack = Pack::open(dir).map_err(parse)?;
    let header = pack.header().map_err(parse)?;
    let config = Qwen35Config::from_gguf(&header).map_err(parse)?;
    let untied = pack.entry("output.weight").is_some();
    let trunk = config.num_layers;
    let mut model = build(&config, device, untied);

    // The FFN down-projection's input transform spans the whole intermediate
    // axis; splitting that axis into clusters (partitioned load, remote
    // pools) would transform each piece alone. Refuse rather than run wrong.
    if local.is_some() && config.hadamard.is_some() {
        return Err(parse(
            "a Hadamard-folded checkpoint cannot be loaded partitioned (the down-projection transform spans the whole FFN axis)".into(),
        ));
    }

    let ffn_index = ffn_partition_index(&pack, local.is_some()).map_err(parse)?;
    // Same structured signal as the layered loader: this is the other pack
    // path a chat request can take, and a bar that only moves for one of them
    // is worse than no bar. No print here — this loader has never had one, and
    // the log page's lines are not what the bar reads (see `crate::progress`).
    crate::progress::begin(
        crate::progress::Phase::Loading,
        expected_tensor_count(&config, untied) as u64,
        crate::progress::Unit::Tensors,
    );
    let mut assigned = 0usize;
    for entry in &pack.manifest.tensors {
        let Some(path) = pack_param_path(&entry.name, trunk) else {
            continue; // NextN block members, if a pack kept any
        };
        let src = if let (Some(local), Some(&slot)) = (local, ffn_index.get(entry.name.as_str())) {
            let clusters = local(slot.0);
            let t = load_local_ffn(&pack, entry, slot, &clusters, choose, device).map_err(parse)?;
            ParamSrc::Ready2(Box::new(t))
        } else {
            let precision = stored_precision(entry, choose)
                .ok_or_else(|| parse(format!("'{}' has no stored precision", entry.name)))?;
            match entry.role {
                // The embedding may live somewhere else entirely — see
                // `load_from_pack_partitioned_split`.
                Role::Embedding => ParamSrc::Ready2(Box::new(
                    pack.tensor::<2>(entry, precision, embed_device.unwrap_or(device))
                        .map_err(parse)?,
                )),
                Role::Linear | Role::Expert { .. } => ParamSrc::Ready2(Box::new(
                    pack.tensor::<2>(entry, precision, device).map_err(parse)?,
                )),
                Role::Vector | Role::Conv => ParamSrc::F32 {
                    values: pack.read_f32(entry).map_err(parse)?,
                    shape: entry.shape.clone(),
                },
            }
        };
        assign_param(&mut model, &path, src, QuantPolicy::Off, device).map_err(parse)?;
        assigned += 1;
        crate::progress::advance(assigned as u64, pack.bytes_read());
    }
    let expected = expected_tensor_count(&config, untied);
    if assigned != expected {
        return Err(parse(format!(
            "pack supplied {assigned} trunk tensors, the architecture needs {expected}"
        )));
    }
    Ok(LoadedQwen35 {
        model,
        config,
        tokenizer_config: None,
        ffn_pool: None,
        experts: None,
        graph: std::sync::OnceLock::new(),
    })
}

impl CausalLm for LoadedQwen35 {
    type Cache = Vec<Qwen35Kv>;

    fn is_eos(&self, id: u32) -> bool {
        self.config.eos_token_id.contains(id)
    }

    fn new_cache(&self) -> Self::Cache {
        (0..self.config.num_layers)
            .map(|i| {
                if self.config.is_attention(i) {
                    Qwen35Kv::Attn(None)
                } else {
                    Qwen35Kv::Delta(DeltaState::empty())
                }
            })
            .collect()
    }

    fn forward(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Self::Cache,
        device: &Device,
    ) -> Tensor<2> {
        crate::onboard::run::forward_mapped(self.onboarded(), new_ids, past, cache, device, hybrid_into, hybrid_back)
    }

    /// Non-final prefill chunks skip the final norm and head.
    fn forward_advance(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device) {
        crate::onboard::run::advance_mapped(self.onboarded(), new_ids, past, cache, device, hybrid_into, hybrid_back);
    }
}

fn hybrid_into(c: Qwen35Kv) -> crate::onboard::NodeState {
    match c {
        Qwen35Kv::Attn(kv) => crate::onboard::NodeState::Kv(kv),
        Qwen35Kv::Delta(d) => crate::onboard::NodeState::Delta(d),
    }
}

fn hybrid_back(n: crate::onboard::NodeState) -> Qwen35Kv {
    match n {
        crate::onboard::NodeState::Kv(kv) => Qwen35Kv::Attn(kv),
        crate::onboard::NodeState::Delta(d) => Qwen35Kv::Delta(d),
        crate::onboard::NodeState::Conv(_) | crate::onboard::NodeState::Ple(_) | crate::onboard::NodeState::Memory(_) | crate::onboard::NodeState::Index(_) => unreachable!("qwen35 has no conv layers"),
    }
}

impl LoadedQwen35 {
    /// The model as an onboarded graph — the path every forward runs
    /// (folded bases, remote FFN pools and split placement included).
    pub fn onboarded(&self) -> &crate::onboard::Graph {
        self.graph.get_or_init(|| crate::onboard::ingest::qwen35(self))
    }

    /// The shared body of `forward` / `forward_advance`: runs the trunk,
    /// and computes the final norm + `lm_head` only when `need_logits` —
    /// a non-final prefill chunk advances every cache without paying the
    /// head projection (~68 ms/call on the 27B's host head).
    /// The forward over rows already in hidden space (image patches
    /// spliced into a prompt), on the onboarded graph.
    ///
    /// # Panics
    ///
    /// On an empty span or a `cache` whose length is not the layer count.
    pub fn forward_embeds(
        &self,
        x: Tensor<3>,
        past: usize,
        cache: &mut [Qwen35Kv],
        device: &Device,
        need_logits: bool,
    ) -> Option<Tensor<2>> {
        crate::onboard::run::forward_embeds_mapped(
            self.onboarded(),
            x,
            past,
            cache,
            device,
            need_logits,
            hybrid_into,
            hybrid_back,
            || Qwen35Kv::Attn(None),
        )
    }

    /// Look `new_ids` up in the embedding table: `[1, t, hidden]` on
    /// `device`.
    ///
    /// Split out of [`Self::forward_impl`] so a caller can splice non-text
    /// rows into the sequence — image tokens from the vision tower — and
    /// hand the result to [`Self::forward_embeds`]. Text-only decoding goes
    /// through exactly the same code as before.
    ///
    /// # Panics
    ///
    /// If a token id does not fit an `i32`: the gather indices are built as
    /// `i32`, so an id at or above 2^31 has no representation. Every real
    /// vocabulary is orders of magnitude below that, so this is a
    /// corrupt-id guard rather than a workload condition.
    #[must_use]
    pub fn embed(&self, new_ids: &[u32], device: &Device) -> Tensor<3> {
        let t = new_ids.len();
        // The embedding may live on a different device from the rest of the
        // model (it is a gather, so it is often left on the host to keep VRAM
        // for weights that compute — see `load_from_pack_partitioned_split`).
        // A gather needs its indices on the SAME device as the table, so the
        // indices are built there and only the small `[1, t, hidden]` result
        // crosses over.
        let embed_device = self.model.embed_tokens.weight.val().device();
        let ids32: Vec<i32> = new_ids
            .iter()
            .map(|&i| i32::try_from(i).expect("token id fits i32"))
            .collect();
        let input = Tensor::<1, Int>::from_data(
            TensorData::new(ids32, [t]),
            (&embed_device, crate::backend::int_dtype(&embed_device)),
        )
        .reshape([1, t]);
        let _s = crate::prof::scope("embed");
        let e = crate::nn::kquant::embed(&self.model.embed_tokens, input);
        // A rotated table stores `R e`: restore the primal basis right after
        // the gather, on the table's own device (the constants live there).
        let e = match &self.config.hadamard {
            Some(h) if h.embed_inverse => h.runtime.on(&embed_device).inverse(e),
            _ => e,
        };
        e.to_device(device)
    }

    /// The hand-written forward the graph replaced — the parity reference.
    #[cfg(test)]
    fn forward_impl(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut [Qwen35Kv],
        device: &Device,
        need_logits: bool,
    ) -> Option<Tensor<2>> {
        let x = self.embed(new_ids, device);
        self.forward_embeds_reference(x, past, cache, device, need_logits)
    }

    /// The trunk, over embeddings that are already in hidden space.
    ///
    /// This is [`Self::forward_impl`] from the embedding onwards; the split
    /// exists so image embeddings can enter the sequence without pretending
    /// to be token ids (there is no id that means "this patch").
    ///
    /// # Panics
    ///
    /// On an empty span (`x` with no positions), a `cache` whose length is
    /// not the layer count, or — an internal invariant — a cache entry whose
    /// kind does not match its layer's block.
    #[cfg(test)]
    fn forward_embeds_reference(
        &self,
        x: Tensor<3>,
        past: usize,
        cache: &mut [Qwen35Kv],
        device: &Device,
        need_logits: bool,
    ) -> Option<Tensor<2>> {
        let t = x.dims()[1];
        assert!(t >= 1, "qwen35 forward: need at least one token");
        assert!(
            cache.len() == self.config.num_layers,
            "qwen35 forward: cache has {} layers, model has {}",
            cache.len(),
            self.config.num_layers
        );
        let cfg = &self.config;
        let _prof_forward = crate::prof::scope("forward");
        let mut x = x;

        let (cos, sin) = rope_tables(t, past, cfg.rope_dim, cfg.rope_theta, device);
        let mask = (t > 1).then(|| causal_mask(t, past, device));

        // Stage attribution lives in `crate::prof`: the scope guards below feed
        // a flame graph (serve: POST /api/chat with {"profile": true}, then
        // GET /api/profile). This forward is synchronous on the flex trunk, so
        // guards never cross an await and wall time attributes cleanly;
        // device-queued work lands wherever the next readback syncs, so read
        // GPU bars as "where the sync happened", not as kernel time.
        let n_layers = self.model.layers.len();
        // Radial-lookahead carry: layer li+1's speculative post-attn h2,
        // produced during layer li's drain window on SCRATCH state, and
        // verified against the exact h2 once li+1 computes it. Verify mode
        // never uses the speculative value — it only measures how good it
        // would have been, which is the data that decides whether a commit
        // mode is ever legal.
        let mut spec_carry: Option<(usize, Tensor<3>)> = None;
        let mut tally = LookaheadTally::default();
        let mut pools = (t > 1 && pool_trace()).then(PoolTrace::default);
        for li in 0..n_layers {
            let layer = &self.model.layers[li];
            // Layers may live on different devices (the dense placement puts
            // as many whole layers on the GPU as VRAM holds, the rest on the
            // host). Moving `x` here is a no-op while the device does not
            // change, so a same-device model pays nothing, and a split model
            // crosses ONCE — where the assignment changes — instead of twice
            // per layer.
            let layer_device = layer.input_norm.gamma.val().device();
            if x.device() != layer_device {
                x = x.to_device(&layer_device);
            }
            let _prof_layer = crate::prof::scope("layer");
            // The rope tables and mask were built once on the entry device;
            // an attention layer elsewhere needs them there too.
            let (cos_l, sin_l, mask_l) = tables_on(&cos, &sin, mask.as_ref(), &layer_device);
            let pos = PositionTables {
                cos: &cos_l,
                sin: &sin_l,
                mask: mask_l.as_ref(),
                causal_mask: true,
            };
            // The folded basis's constants on this layer's device (built
            // once per device, shared by every layer there).
            let lh = self.config.hadamard.as_ref().map(|had| LayerHadamard {
                consts: had.runtime.on(&layer_device),
                folds: had.layers[li],
            });
            let h = self.attn_step(li, &x, &pos, &mut cache[li], lh.as_ref());
            {
                let _s = crate::prof::scope("glue.resid1");
                x = x.add(h);
            }
            let h2 = {
                let _s = crate::prof::scope("norm2");
                layer.post_attn_norm.forward(x.clone())
            };
            // The exact h2 exists: score the speculative one from the
            // previous layer's window. Pure measurement — the exact value
            // is what flows onward, unconditionally.
            if let Some((idx, spec_h2)) = spec_carry.take()
                && idx == li
            {
                tally.score(spec_h2, &h2);
            }
            let pending = self.enqueue_remote_ffn(li, &h2);
            let (gate, mut ffn) = layer.mlp.forward_parts(&h2, lh.as_ref());
            // RADIAL LOOKAHEAD (MUMMU_TRACE=lookahead): the dGPU is still
            // draining this layer's remote FFN on its worker; the main
            // thread's wait is the window (see `lookahead_trunk`).
            if lookahead_verify() && pending.is_some() && li + 1 < n_layers && ffn.dims()[1] == 1 {
                let spec_pos = PositionTables {
                    cos: &cos,
                    sin: &sin,
                    mask: None,
                    causal_mask: true,
                };
                let spec_h2 = self.lookahead_trunk(li, &x, &ffn, &spec_pos, cache);
                spec_carry = Some((li + 1, spec_h2));
            }
            if let Some(resolve) = pending {
                ffn = merge_pending(li, &x, ffn, resolve);
            } else if let Some(pool) = &self.ffn_pool {
                ffn = self.remote_ffn_sequential(pool, li, h2, gate, ffn);
            }
            if layer_trace() {
                trace_tensor(&format!("ffn_out-{li}"), &ffn);
            }
            {
                let _s = crate::prof::scope("glue.resid2");
                x = x.add(ffn);
            }
            if layer_trace() {
                trace_residual(li, &x);
            }
            if let Some(p) = pools.as_mut() {
                p.sample(&x.device());
            }
        }
        tally.report();
        if let Some(mut p) = pools {
            p.report(t, past);
        }
        // Advance-only calls stop here: every cache (KV, conv window,
        // recurrent state) is updated; the final norm and head are the
        // only work skipped, and nothing downstream reads them.
        if !need_logits {
            return None;
        }
        Some(self.head_logits(x, t))
    }

    #[cfg(test)]
    /// Layer `li`'s token mixer over the residual `x`: the input norm, then
    /// gated attention or Gated `DeltaNet` (advancing `kv`), with the block
    /// output traced under `MUMMU_TRACE=layer`.
    fn attn_step(
        &self,
        li: usize,
        x: &Tensor<3>,
        pos: &PositionTables<'_>,
        kv: &mut Qwen35Kv,
        lh: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let layer = &self.model.layers[li];
        let cfg = &self.config;
        let h = {
            let _s = crate::prof::scope("norm1");
            layer.input_norm.forward(x.clone())
        };
        let h = match (&layer.self_attn, &layer.linear_attn, kv) {
            (Some(attn), None, Qwen35Kv::Attn(kv_state)) => {
                let _s = crate::prof::scope("attn.full");
                attn.forward_folded(h, cfg.head_shape(), pos, kv_state, lh)
            }
            (None, Some(delta), Qwen35Kv::Delta(state)) => {
                let _s = crate::prof::scope("attn.delta");
                delta.forward(h, &cfg.gdn(), state, lh)
            }
            _ => unreachable!("qwen35 forward: layer/cache kind mismatch"),
        };
        if layer_trace() {
            trace_tensor(&format!("block_out-{li}"), &h);
        }
        h
    }

    #[cfg(test)]
    /// ENQUEUE-FIRST: hand the remote FFN to the accelerators before the
    /// local slab runs, so they work while the host does. The profile that
    /// motivated this: the local mlp (0.67 s/token) ran serially in FRONT of
    /// a 1.59 s/token device wait, card idle. Exact-mode only — the skip
    /// path needs host energies up front and keeps the sequential call
    /// ([`Self::remote_ffn_sequential`]). Returns the join for the in-flight
    /// partial, `None` when nothing was enqueued.
    fn enqueue_remote_ffn(
        &self,
        li: usize,
        h2: &Tensor<3>,
    ) -> Option<impl FnOnce() -> Option<Tensor<2>> + use<>> {
        let pool = self
            .ffn_pool
            .as_ref()
            .filter(|p| !p.routed())?;
        let [b, tt, hd] = h2.dims();
        let _s = crate::prof::scope("ffn.enqueue");
        if crate::nn::trace_layer() == Some(li) && tt == 1 {
            eprintln!("[tl] enqueue {}", crate::nn::trace_us());
        }
        let xt = h2.clone().reshape([b * tt, hd]);
        let pending = pool.run_dense_pending(li, &xt);
        let pending = pending?;
        Some(move || pending.resolve())
    }

    #[cfg(test)]
    /// RADIAL LOOKAHEAD (`MUMMU_TRACE=lookahead`): while the dGPU drains
    /// layer `li`'s remote FFN, run layer `li+1`'s trunk on the known prefix
    /// `a = x + local_ffn` now, on SCRATCH state (tensor clones are
    /// refcounts; burn ops never mutate in place, and the real cache entry
    /// is untouched). The radial identity makes the parallel component of
    /// the late remote piece exact under a scalar; what this measures is how
    /// much the rest matters. Returns layer `li+1`'s speculative post-attn
    /// normed state.
    fn lookahead_trunk(
        &self,
        li: usize,
        x: &Tensor<3>,
        ffn: &Tensor<3>,
        pos: &PositionTables<'_>,
        cache: &[Qwen35Kv],
    ) -> Tensor<3> {
        let _s = crate::prof::scope("spec.trunk");
        let cfg = &self.config;
        let a3 = x.clone().add(ffn.clone());
        let nxt = &self.model.layers[li + 1];
        let mut scratch = snapshot_kv(&cache[li + 1]);
        let sh = nxt.input_norm.forward(a3.clone());
        let lh_next = self.config.hadamard.as_ref().map(|had| LayerHadamard {
            consts: had.runtime.on(&sh.device()),
            folds: had.layers[li + 1],
        });
        let sh = match (&nxt.self_attn, &nxt.linear_attn, &mut scratch) {
            (Some(attn), None, Qwen35Kv::Attn(kv_state)) => {
                attn.forward_folded(sh, cfg.head_shape(), pos, kv_state, lh_next.as_ref())
            }
            (None, Some(delta), Qwen35Kv::Delta(state)) => {
                delta.forward(sh, &cfg.gdn(), state, lh_next.as_ref())
            }
            _ => unreachable!("qwen35 lookahead: layer/cache kind mismatch"),
        };
        let spec_x = a3.add(sh);
        nxt.post_attn_norm.forward(spec_x)
    }

    #[cfg(test)]
    /// The working-set / skip path for the remote FFN clusters: issue THIS
    /// layer's staging decisions before its FFN runs (so the transfers for
    /// the next layer overlap this layer's compute instead of stalling in
    /// front of it; nothing here blocks — a cluster that has not landed by
    /// the time its layer runs simply computes on the host), then the
    /// remote clusters of the partitioned FFN (exact sum; skip only when a
    /// measured tau was chosen), added into `ffn`.
    fn remote_ffn_sequential(
        &self,
        pool: &crate::nn::ExpertPool,
        li: usize,
        h2: Tensor<3>,
        gate: Tensor<3>,
        ffn: Tensor<3>,
    ) -> Tensor<3> {
        let [b, tt, hd] = ffn.dims();
        // The shared router (`ExpertPool::set_keep_fraction`, tuned by
        // `crate::auto`) or a measured tau: either needs the local energy.
        let routed = pool.routed();
        let local_energy: Vec<f32> = if routed {
            gate.powf_scalar(2.0)
                .sum_dim(2)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("local gate energy")
        } else {
            Vec::new()
        };
        let skip = routed.then_some((0.0, local_energy.as_slice()));
        let remote = {
            let _s = crate::prof::scope("ffn.remote");
            let xt = h2.reshape([b * tt, hd]);
            pool.run_dense(li, xt, skip)
        };
        if let Some(remote) = remote {
            let _s = crate::prof::scope("glue.merge");
            ffn.add(remote.reshape([b, tt, hd]))
        } else {
            ffn
        }
    }

    #[cfg(test)]
    /// The final norm and head over the last of `t` positions of `x` (the
    /// norm and head may live elsewhere than the last layer): logits
    /// `[1, vocab]`.
    fn head_logits(&self, x: Tensor<3>, _t: usize) -> Tensor<2> {
        let cfg = &self.config;
        let head_device = self.model.norm.gamma.val().device();
        let x = if x.device() == head_device {
            x
        } else {
            x.to_device(&head_device)
        };
        let x = {
            let _s = crate::prof::scope("final_norm");
            self.model.norm.forward(x)
        };

        // Last position only → logits [1, vocab].
        let last = super::logit_rows(x, cfg.hidden_size);
        // A folded head (or a tied head over the rotated table) reads the
        // transformed hidden state.
        let last = match &self.config.hadamard {
            Some(had) if had.head => had.runtime.on(&head_device).forward(last),
            _ => last,
        };
        // Suspect number one for unattributed time: the tied head is a
        // [1, 5120] x [5120, 248320] f32 matmul, and it runs on whichever
        // device holds the embedding table — the HOST, for a split model.
        let _s = crate::prof::scope("lm_head");
        if let Some(head) = &self.model.lm_head {
            // The bounded-exact host head (SPEC P4.3/P4.4) engages when
            // serve opted in and the weight is packed on flex; every
            // consulted coordinate equals the dense head's value (see
            // `flex::head`), and the skipped rows never stream.
            crate::nn::try_q4s_head(&last, &head.weight.val())
                .unwrap_or_else(|| qlinear2(head, last))
        } else {
            // Tied head: logits = h · Eᵀ. The embedding may be on another
            // device (host-resident gather table), and unlike the gather
            // this IS a matmul — so run it where the big tensor lives and
            // move only the `[1, vocab]` result, rather than dragging a
            // multi-GB table across the bus every token.
            let table = crate::nn::kquant::embed_table(&self.model.embed_tokens.weight); // [vocab, hidden]
            let out_device = last.device();
            let table_device = table.device();
            last.to_device(&table_device)
                .matmul(table.swap_dims(0, 1))
                .to_device(&out_device)
        }
    }
}

/// The static step is the onboarded graph's ([`crate::onboard::static_step`]):
/// folds, split devices, the fused host `DeltaNet` step and the bounded head
/// are graph nodes' static forms. This adapter maps the per-layer cache onto
/// the graph's state. Like the dynamic path it is the plain forward (no
/// `static_on` tuning gate), so a supported model always may take it.
impl crate::capture::StaticDecode for LoadedQwen35 {
    type State = crate::onboard::static_step::GraphStatic;

    fn static_supported(&self, device: &Device) -> bool {
        self.onboarded().static_form_ok(device)
    }

    fn static_capturable(&self, device: &Device) -> bool {
        self.onboarded().static_capturable(device)
    }

    fn static_bounded_head(&self) -> bool {
        self.onboarded().static_bounded_head()
    }

    fn static_bytes(&self, slots: usize, max_ctx: usize, device: &Device) -> u64 {
        self.onboarded().static_bytes(slots, max_ctx, device)
    }

    fn static_state(&self, slots: usize, max_ctx: usize, device: &Device) -> Self::State {
        self.onboarded().new_static(slots, max_ctx, device)
    }

    fn trained_context(&self) -> Option<usize> {
        self.config.context_length
    }

    fn forward_static(&self, tokens: &Tensor<2, Int>, positions: &Tensor<1, Int>, state: &mut Self::State, len: usize) -> Tensor<2> {
        self.onboarded().step_static(tokens, positions, state, len)
    }

    fn seed_static(&self, state: &mut Self::State, slot: usize, cache: &Self::Cache) {
        let states: Vec<crate::onboard::NodeState> = crate::spec::SpecCache::snapshot(cache).into_iter().map(hybrid_into).collect();
        self.onboarded().seed_static_states(state, slot, &states);
    }
}

#[cfg(test)]
/// The lookahead-verify tally (`MUMMU_TRACE=lookahead`): how many layers'
/// speculative post-attention states were scored, the worst relative
/// error, and how many landed under each acceptance threshold.
#[derive(Default)]
struct LookaheadTally {
    scored: u32,
    worst: f32,
    within_1e3: u32,
    within_1e2: u32,
    within_5e2: u32,
}

#[cfg(test)]
impl LookaheadTally {
    /// Score one speculative `spec_h2` against the exact `h2`.
    fn score(&mut self, spec_h2: Tensor<3>, h2: &Tensor<3>) {
        let _s = crate::prof::scope("spec.verify");
        let read = |t: Tensor<3>| -> f32 {
            t.abs()
                .max()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .map_or(f32::NAN, |v| v[0])
        };
        let diff = read(spec_h2.sub(h2.clone()));
        let scale = read(h2.clone()).max(1e-6);
        let rel = diff / scale;
        self.scored += 1;
        self.worst = self.worst.max(rel);
        if rel < 1e-3 {
            self.within_1e3 += 1;
        }
        if rel < 1e-2 {
            self.within_1e2 += 1;
        }
        if rel < 5e-2 {
            self.within_5e2 += 1;
        }
    }

    /// Print the tally, if anything was scored.
    fn report(&self) {
        if self.scored == 0 {
            return;
        }
        let pct = |k: u32| f64::from(k) * 100.0 / f64::from(self.scored);
        eprintln!(
            "[lookahead] verified {} layers: accept@1e-3 {:.0}% | @1e-2 {:.0}% | @5e-2 {:.0}% | worst rel {:.4}",
            self.scored,
            pct(self.within_1e3),
            pct(self.within_1e2),
            pct(self.within_5e2),
            self.worst,
        );
    }
}

#[cfg(test)]
/// The rope tables and mask, built once on the entry device, as a layer on
/// `device` needs them (a no-op for the entry device itself).
fn tables_on(
    cos: &Tensor<4>,
    sin: &Tensor<4>,
    mask: Option<&Tensor<4>>,
    device: &Device,
) -> (Tensor<4>, Tensor<4>, Option<Tensor<4>>) {
    let _s = crate::prof::scope("glue.rope");
    let (cos_l, sin_l) = if cos.device() == *device {
        (cos.clone(), sin.clone())
    } else {
        (cos.clone().to_device(device), sin.clone().to_device(device))
    };
    let mask_l = mask.map(|m| {
        if m.device() == *device {
            m.clone()
        } else {
            m.clone().to_device(device)
        }
    });
    (cos_l, sin_l, mask_l)
}

#[cfg(test)]
/// Join the in-flight remote FFN partial (`resolve`, from
/// [`LoadedQwen35::enqueue_remote_ffn`]) and add it into the local `ffn`;
/// a partial that never materialized leaves `ffn` as it is.
fn merge_pending(
    li: usize,
    x: &Tensor<3>,
    ffn: Tensor<3>,
    resolve: impl FnOnce() -> Option<Tensor<2>>,
) -> Tensor<3> {
    let _s = crate::prof::scope("glue.merge");
    let tl = crate::nn::trace_layer() == Some(li) && ffn.dims()[1] == 1;
    if tl {
        eprintln!("[tl] join-start {}", crate::nn::trace_us());
    }
    let resolved = {
        let _s = crate::prof::scope("merge.resolve_call");
        resolve()
    };
    if tl {
        eprintln!("[tl] join-done {}", crate::nn::trace_us());
    }
    match resolved {
        Some(remote) => merge_remote(li, x, ffn, remote),
        None => ffn,
    }
}

#[cfg(test)]
/// Add the resolved remote FFN partial `remote` `[b·t, hidden]` into the
/// local `ffn`, with the residual probe and the first-op timing probes
/// around it.
fn merge_remote(li: usize, x: &Tensor<3>, ffn: Tensor<3>, remote: Tensor<2>) -> Tensor<3> {
    let [b, tt, hd] = ffn.dims();
    let remote = {
        let _s = crate::prof::scope("merge.reshape");
        remote.reshape([b, tt, hd])
    };
    if residual_probe() && tt == 1 {
        let a = x.clone().add(ffn.clone());
        residual_probe_report(li, a, &remote);
    }
    // Which operand carries the ~28 ms that lands on the FIRST op after
    // the worker cycle? Three scoped probes: an op touching only the
    // local ffn (ambient/first-op effects), an op touching only the
    // remote partial (its first-use materialization), then the real add.
    // The 28ms lands in exactly one of these and names its class.
    {
        let _s = crate::prof::scope("merge.warm_local");
        let _ = ffn.clone().add_scalar(0.0);
    }
    {
        let _s = crate::prof::scope("merge.warm_remote");
        let _ = remote.clone().add_scalar(0.0);
    }
    let _s = crate::prof::scope("merge.add");
    ffn.add(remote)
}

#[cfg(test)]
/// Residual-geometry probe (`MUMMU_TRACE=residual`): the radial split
/// `N(a+b) = alpha*N(a) + rstd(a+b)*(g.*b_perp)` is exact, so lookahead's
/// commit-mode viability is the size of `b_perp` against `a` — measured,
/// not argued. `a` is the local prefix `x + ffn`, `remote` the late piece.
fn residual_probe_report(li: usize, a: Tensor<3>, remote: &Tensor<3>) {
    let read = |t: Tensor<3>| -> f32 {
        t.sum()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_or(f32::NAN, |v| v[0])
    };
    let dot = read(a.clone().mul(remote.clone()));
    let na2 = read(a.clone().mul(a));
    let nb2 = read(remote.clone().mul(remote.clone()));
    if na2 > 0.0 {
        let sigma = 1.0 + dot / na2;
        let bperp2 = (nb2 - dot * dot / na2).max(0.0);
        // Separate multiply and add (no mul_add): the same arithmetic as
        // the split it measures.
        let twice_dot = 2.0 * dot;
        let alpha = sigma * (na2 / (na2 + nb2 + twice_dot).max(1e-12)).sqrt();
        eprintln!(
            "[residual-probe] layer={li} b_over_a={:.4} bperp_over_a={:.4} alpha_minus_1={:+.5}",
            (nb2 / na2).sqrt(),
            (bperp2 / na2).sqrt(),
            alpha - 1.0,
        );
    }
}

#[cfg(test)]
/// `MUMMU_TRACE=layer`: the residual after layer `li`.
fn trace_residual(li: usize, x: &Tensor<3>) {
    let v = x
        .clone()
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap_or_default();
    let sum: f64 = v.iter().map(|&a| f64::from(a)).sum();
    eprintln!(
        "[layer-trace] l_out-{li}: sum={sum:.6} first={:?}",
        &v[..v.len().min(4)]
    );
}

#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;

    use super::*;

    /// Speculative decoding through the shared driver equals plain greedy
    /// (DeltaNet recurrent state: snapshot rollback).
    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        let m = toy_model();
        crate::decode::spec_check::rollback_exact(&m);
        let (drafted, kept) = crate::decode::spec_check::greedy_identical(&m, 40);
        assert!(drafted > 0, "prompt lookup must have drafted");
        eprintln!("qwen35 toy: drafted {drafted}, kept {kept}");
    }

    /// A toy config exercising both layer kinds: layer 1 is full attention
    /// (`(1+1) % 2 == 0`), layers 0 and 2 are `DeltaNet`.
    fn toy_config() -> Qwen35Config {
        Qwen35Config {
            vocab_size: 64,
            context_length: None,
            hidden_size: 16,
            num_layers: 3,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            intermediate_size: 24,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            rope_dim: 4,
            full_attention_interval: 2,
            conv_kernel: 3,
            d_inner: 12, // 3 v-heads × d_state 4
            d_state: 4,
            n_k_heads: 1,
            n_v_heads: 3,
            gdn_gate: GdnGate::Silu,
            gdn_l2: GdnL2::ClampNorm,
            eos_token_id: EosIds::One(0),
            hadamard: None,
        }
    }

    fn toy_model() -> LoadedQwen35 {
        let cfg = toy_config();
        cfg.validate().expect("toy config validates");
        let device = crate::backend::cpu_device();
        LoadedQwen35 {
            model: build(&cfg, &device, false),
            config: cfg,
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        }
    }

    /// A routed toy (`qwen35moe` shape): 4 experts top-2 plus a gated
    /// shared expert per layer, and one `NextN` block (pool row 3).
    fn toy_routed() -> LoadedQwen35 {
        use crate::nn::{DeviceExpert, ExpertExec, ExpertWeights};
        let cfg = toy_config();
        let device = crate::backend::cpu_device();
        let mut model = build_routed(&cfg, &device, false, Some(4), 1);
        let rnd = |dims: [usize; 2]| Param::from_tensor(Tensor::<2>::random(dims, Distribution::Normal(0.0, 0.3), &device));
        for l in model.layers.iter_mut().chain(model.mtp.iter_mut().map(|m| &mut m.layer)) {
            l.shared_gate = Some(Param::from_tensor(Tensor::<1>::random([cfg.hidden_size], Distribution::Normal(0.0, 0.3), &device)));
        }
        let rows: Vec<Vec<std::sync::Arc<dyn ExpertExec>>> = (0..cfg.num_layers + 1)
            .map(|_| {
                (0..4)
                    .map(|_| {
                        let w = ExpertWeights { gate: rnd([16, 8]), up: rnd([16, 8]), down: rnd([8, 16]) };
                        let tier = crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 };
                        std::sync::Arc::new(DeviceExpert::new(w, device.clone(), tier, 0)) as std::sync::Arc<dyn ExpertExec>
                    })
                    .collect()
            })
            .collect();
        let shared: Vec<SwiGluMlp> = model.layers.iter().chain(model.mtp.iter().map(|m| &m.layer)).map(|l| l.mlp.clone()).collect();
        let pool = std::sync::Arc::new(crate::onboard::moe::with_shared(rows, &shared));
        LoadedQwen35 {
            model,
            config: cfg,
            tokenizer_config: None,
            ffn_pool: None,
            experts: Some(Qwen35Experts { n_experts: 4, top_k: 2, pool }),
            graph: std::sync::OnceLock::new(),
        }
    }

    /// The routed graph drafts through its MTP graph (the shared graph
    /// drafter), and speculative decoding over it — greedy and seeded —
    /// emits exactly the plain tokens, with `DeltaNet` snapshot rollback.
    #[test]
    fn routed_mtp_speculation_equals_plain() {
        let m = toy_routed();
        let g = m.onboarded();
        assert!(g.mtp.is_some(), "a NextN block becomes the graph's MTP graph");
        assert!(g.nodes.iter().any(|n| matches!(n.block, crate::onboard::Block::Routed(_))));
        // The drafter proposes from the trunk's tapped rows.
        let device = crate::backend::cpu_device();
        let mut cache = g.new_cache();
        let prompt = [3u32, 17, 42, 9];
        let _ = g.forward(&prompt, 0, &mut cache, &device);
        let h = g.last_hidden(&cache).expect("tapped rows");
        assert_eq!(h.dims(), [4, 16]);
        let mut d = g.mtp_drafter().expect("an MTP drafter");
        d.observe(0, h);
        assert_eq!(d.propose(&prompt, 3).len(), 3);
        drop(d);
        crate::decode::spec_check::rollback_exact(g);
        let (drafted, _) = crate::decode::spec_check::greedy_identical(g, 24);
        assert!(drafted > 0, "speculation ran");
        let seeded = crate::decode::SamplerOptions { temperature: 0.8, top_p: 0.95, top_k: 20, seed: 7 };
        crate::decode::spec_check::identical(g, &seeded, 24);
    }

    /// A dense checkpoint's `NextN` block drafts through the same shared
    /// MTP graph (its FFN converted like the trunk's), and speculation
    /// over it emits exactly the plain tokens.
    #[test]
    fn dense_mtp_speculation_equals_plain() {
        let cfg = toy_config();
        let device = crate::backend::cpu_device();
        let m = LoadedQwen35 {
            model: build_routed(&cfg, &device, false, None, 1),
            config: cfg,
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };
        let g = m.onboarded();
        assert!(g.mtp.is_some(), "a dense NextN block becomes the graph's MTP graph");
        let mut cache = g.new_cache();
        let prompt = [3u32, 17, 42, 9];
        let _ = g.forward(&prompt, 0, &mut cache, &device);
        let mut d = g.mtp_drafter().expect("an MTP drafter");
        d.observe(0, g.last_hidden(&cache).expect("tapped rows"));
        assert_eq!(d.propose(&prompt, 3).len(), 3);
        drop(d);
        let (drafted, _) = crate::decode::spec_check::greedy_identical(g, 24);
        assert!(drafted > 0, "speculation ran");
    }

    /// The graph forward (every FFN converted to experts, keep-all) is
    /// bit-identical to the private forward: prefill and decode.
    #[test]
    fn graph_forward_matches_private_forward() {
        // The fused-GDN switch must not flip between the two paths.
        let _path = crate::flex::gdn::TOGGLE_LOCK.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let prompt = [3u32, 17, 42, 9, 60];
        let r = v(m.forward_impl(&prompt, 0, &mut a, &device, true).unwrap());
        assert_eq!(r, v(m.forward(&prompt, 0, &mut b, &device)));
        for (i, t) in [11u32, 5, 30].into_iter().enumerate() {
            let r = v(m.forward_impl(&[t], 5 + i, &mut a, &device, true).unwrap());
            assert_eq!(r, v(m.forward(&[t], 5 + i, &mut b, &device)), "decode step {i}");
        }
    }

    /// Real Qwen3.5 (`MUMMU_QWEN35_GGUF`): private forward vs graph.
    #[test]
    #[ignore = "needs MUMMU_QWEN35_GGUF"]
    fn real_graph_parity() {
        let path = std::path::PathBuf::from(std::env::var_os("MUMMU_QWEN35_GGUF").expect("MUMMU_QWEN35_GGUF"));
        let device = crate::backend::cpu_device();
        let m = load_from_gguf(&path, &device).unwrap();
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let prompt: Vec<u32> = vec![248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198];
        crate::onboard::tests::real_parity("qwen3.5-2b bf16", &prompt, 8, |i, p| m.forward_impl(i, p, &mut a, &device, true).unwrap(), |i, p| m.forward(i, p, &mut b, &device));
    }

    /// The load-bearing invariant for BOTH caches (attention KV and the
    /// `DeltaNet` conv window + recurrent state): prefill + one-token decode
    /// steps must produce exactly the logits of a single full prefill.
    #[test]
    fn cached_decode_matches_full_prefill() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let ids: Vec<u32> = vec![3, 17, 42, 9, 60, 11];

        let mut full_cache = m.new_cache();
        let full = m
            .forward(&ids, 0, &mut full_cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut cache = m.new_cache();
        let _ = m.forward(&ids[..3], 0, &mut cache, &device);
        let mut last = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(3) {
            last = m
                .forward(&[id], i, &mut cache, &device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        }
        assert_eq!(full.len(), last.len());
        for (i, (f, s)) in full.iter().zip(&last).enumerate() {
            assert!((f - s).abs() < 1e-4, "logit {i}: full {f} vs stepped {s}");
        }
    }

    /// `DeltaNet` state actually carries information: the same final token
    /// after different prefixes must produce different logits.
    #[test]
    fn recurrent_state_carries_the_prefix() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let mut c1 = m.new_cache();
        let mut c2 = m.new_cache();
        let _ = m.forward(&[1, 2, 3], 0, &mut c1, &device);
        let _ = m.forward(&[9, 8, 7], 0, &mut c2, &device);
        let a = m
            .forward(&[5], 3, &mut c1, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = m
            .forward(&[5], 3, &mut c2, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-6, "different prefixes must change the logits");
    }

    /// Fold a `[in, out]` linear weight the way Prism's converter folds it:
    /// every output column `w_o` becomes `R w_o` (through the grouped-head
    /// permutation first when `grouped`), so that `⟨w'_o, R x⟩ = ⟨w_o, x⟩`.
    fn fold_linear(lin: &mut Linear, spec: &HadamardSpec, grouped: Option<(usize, usize, usize)>) {
        let w = lin.weight.val();
        let device = w.device();
        let [inp, out] = w.dims();
        let mut v = w.into_data().try_to_vec::<f32>().expect("f32 weights");
        for o in 0..out {
            let mut col: Vec<f32> = (0..inp).map(|i| v[i * out + o]).collect();
            if let Some((nk, nv, hd)) = grouped {
                col = crate::nn::hadamard::tiled_to_grouped_host(&col, nk, nv, hd);
            }
            spec.forward_host(&mut col).expect("width cuts into blocks");
            for (i, c) in col.into_iter().enumerate() {
                v[i * out + o] = c;
            }
        }
        lin.weight = Param::from_tensor(Tensor::from_data(TensorData::new(v, [inp, out]), &device));
    }

    /// The toy fold contract: every folded projection of every layer except
    /// `unfolded`, the untied head, and the token table as a rotated
    /// lookup; block 4 divides every folded width (16, 24, 16).
    fn toy_fold_spec(cfg: &Qwen35Config, unfolded: &[&str]) -> HadamardSpec {
        use std::collections::{BTreeMap, BTreeSet};
        let block = 4;
        let mut signs = BTreeMap::new();
        for w in [cfg.hidden_size, cfg.d_inner, cfg.intermediate_size] {
            signs.insert(w, mummu_mix::hadamard::sign_diagonal(w as u64 * 11 + 3, w));
        }
        let mut weights = BTreeSet::new();
        weights.insert("output.weight".to_string());
        for l in 0..cfg.num_layers {
            let fields: Vec<&str> = if cfg.is_attention(l) {
                vec!["attn_q", "attn_k", "attn_v", "attn_output"]
            } else {
                vec!["attn_qkv", "attn_gate", "ssm_out"]
            };
            for f in fields.into_iter().chain(["ffn_gate", "ffn_up", "ffn_down"]) {
                let name = format!("blk.{l}.{f}.weight");
                if !unfolded.contains(&name.as_str()) {
                    weights.insert(name);
                }
            }
        }
        HadamardSpec {
            block,
            signs,
            weights,
            inverses: std::iter::once("token_embd.weight".to_string()).collect(),
            gdn_v_grouped: true,
        }
    }

    /// Fold a model's weights in place the way Prism's converter folds
    /// them: every weight `spec` names through [`fold_linear`] (`ssm_out`
    /// through the grouped-head permutation), and the token table stored
    /// as `R e_v`.
    fn fold_model(model: &mut Qwen35, cfg: &Qwen35Config, spec: &HadamardSpec, device: &Device) {
        let grouped = Some((cfg.n_k_heads, cfg.n_v_heads, cfg.d_state));
        for (l, layer) in model.layers.iter_mut().enumerate() {
            let on = |f: &str| spec.folds(&format!("blk.{l}.{f}.weight"));
            if let Some(a) = layer.self_attn.as_mut() {
                for (f, lin) in [
                    ("attn_q", &mut a.q_proj),
                    ("attn_k", &mut a.k_proj),
                    ("attn_v", &mut a.v_proj),
                    ("attn_output", &mut a.o_proj),
                ] {
                    if on(f) {
                        fold_linear(lin, spec, None);
                    }
                }
            }
            if let Some(d) = layer.linear_attn.as_mut() {
                if on("attn_qkv") {
                    fold_linear(&mut d.qkv_proj, spec, None);
                }
                if on("attn_gate") {
                    fold_linear(&mut d.z_proj, spec, None);
                }
                if on("ssm_out") {
                    fold_linear(&mut d.out_proj, spec, grouped);
                }
            }
            for (f, lin) in [
                ("ffn_gate", &mut layer.mlp.gate_proj),
                ("ffn_up", &mut layer.mlp.up_proj),
                ("ffn_down", &mut layer.mlp.down_proj),
            ] {
                if on(f) {
                    fold_linear(lin, spec, None);
                }
            }
        }
        fold_linear(model.lm_head.as_mut().expect("untied head"), spec, None);
        let e = crate::nn::kquant::embed_table(&model.embed_tokens.weight);
        let [vocab, hidden] = e.dims();
        let mut v = e.into_data().try_to_vec::<f32>().expect("f32 table");
        for row in v.chunks_mut(hidden) {
            spec.forward_host(row).expect("hidden cuts into blocks");
        }
        model.embed_tokens.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(v, [vocab, hidden]),
            device,
        ));
    }

    /// A 4-token prefill and then single tokens (which on flex take the
    /// fused host decode step): the logits of every step.
    fn step_logits(m: &LoadedQwen35, ids: &[u32], device: &Device) -> Vec<Vec<f32>> {
        let mut cache = m.new_cache();
        let mut out = vec![
            m.forward(&ids[..4], 0, &mut cache, device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
        ];
        for (i, &id) in ids.iter().enumerate().skip(4) {
            out.push(
                m.forward(&[id], i, &mut cache, device)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
        }
        out
    }

    /// A checkpoint folded the way Prism's converter folds it must give the
    /// unfolded model's logits: every folded weight's input axis rotated by
    /// `R = H·S` per block (signs, then the transform), `ssm_out` through
    /// the grouped-head permutation, the token table stored as `R e_v`, the
    /// head folded — then the contract declared and the two compared. This
    /// pins the sign order, the inverse-after-gather, the head, and the
    /// tiled→grouped permutation, on the tensor path AND the fused host
    /// decode step (single tokens on flex take it). Two projections are
    /// deliberately left unfolded: the contract is per weight.
    #[test]
    fn hadamard_folded_weights_reproduce_the_unfolded_logits() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = crate::backend::cpu_device();
        // Two key heads tiled over six value heads, so the permutation moves
        // something; block 4 divides every folded width (16, 24, 16).
        let cfg = Qwen35Config {
            d_inner: 24,
            n_k_heads: 3,
            n_v_heads: 6,
            ..toy_config()
        };
        cfg.validate().expect("toy config validates");
        let plain = LoadedQwen35 {
            model: build(&cfg, &device, true),
            config: cfg.clone(),
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };
        let spec = toy_fold_spec(&cfg, &["blk.1.attn_k.weight", "blk.2.attn_gate.weight"]);

        // Fold a copy of the weights.
        let mut model = plain.model.clone();
        fold_model(&mut model, &cfg, &spec, &device);
        let width_of = |name: &str| -> Option<usize> {
            Some(match name.rsplit('.').nth(1)? {
                "ssm_out" => cfg.d_inner,
                "ffn_down" => cfg.intermediate_size,
                "attn_output" => cfg.num_attention_heads * cfg.head_dim,
                _ => cfg.hidden_size,
            })
        };
        let mut cfg_folded = cfg.clone();
        cfg_folded.hadamard = Some(std::sync::Arc::new(
            Qwen35Hadamard::from_spec(spec, &cfg, true, &width_of).expect("contract resolves"),
        ));
        let had = cfg_folded.hadamard.as_ref().unwrap();
        assert!(had.head && had.embed_inverse);
        assert!(
            had.layers[1].has(Fold::Q) && !had.layers[1].has(Fold::K) && had.layers[1].has(Fold::V)
        );
        assert!(
            had.layers[2].has(Fold::Qkv)
                && !had.layers[2].has(Fold::Z)
                && had.layers[2].has(Fold::Out)
        );
        let folded = LoadedQwen35 {
            model,
            config: cfg_folded,
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };

        let ids: Vec<u32> = vec![3, 17, 42, 9, 60, 11];
        let (a, b) = (
            step_logits(&plain, &ids, &device),
            step_logits(&folded, &ids, &device),
        );
        for (step, (pa, pb)) in a.iter().zip(&b).enumerate() {
            let worst = pa
                .iter()
                .zip(pb)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let scale = pa.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            assert!(
                worst / scale < 1e-4,
                "step {step}: folded logits differ from plain by {worst} (scale {scale})"
            );
        }
        // And the fold is not a no-op: the folded weights run WITHOUT the
        // contract would be wrong.
        let bare = LoadedQwen35 {
            model: folded.model,
            config: cfg,
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };
        let c = step_logits(&bare, &ids, &device);
        let worst = a[0]
            .iter()
            .zip(&c[0])
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst > 1e-3, "the rotation must matter: {worst}");
    }

    /// Max |a − b| across two same-shape tensors, read back on the host.
    fn max_abs_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
        a.sub(b)
            .abs()
            .max()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0]
    }

    /// Random recurrence inputs shaped like the post-conv/norm/tile tensors:
    /// q/k/v `[b, hv, t, ds]`, decay logits g ≤ 0 (softplus·a with a < 0
    /// guarantees that in the real model), β ∈ (0, 1) (a sigmoid). q and k
    /// are L2-normalized per position like the model's are — unit ‖k‖ is
    /// what keeps the delta-rule map `γ(I − βkkᵀ)` contractive, so long
    /// test sequences stay O(1) instead of drifting past an abs tolerance.
    fn random_recurrence_inputs(
        t: usize,
        g_range: (f64, f64),
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>, Tensor<3>) {
        let (b, hv, ds) = (1, 3, 4);
        let dims = [b, hv, t, ds];
        let uni = Distribution::Uniform(-1.0, 1.0);
        let l2 = |x: Tensor<4>| {
            let norm = x.clone().powi_scalar(2).sum_dim(3).sqrt().clamp_min(1e-6);
            x.div(norm)
        };
        (
            l2(Tensor::<4>::random(dims, uni, device)),
            l2(Tensor::<4>::random(dims, uni, device)),
            Tensor::<4>::random(dims, uni, device),
            Tensor::<3>::random(
                [b, t, hv],
                Distribution::Uniform(g_range.0, g_range.1),
                device,
            ),
            Tensor::<3>::random([b, t, hv], Distribution::Uniform(0.05, 0.95), device),
        )
    }

    /// The chunked evaluation is exact: identical inputs and initial state
    /// must reproduce the sequential recurrence's outputs AND final state.
    /// Lengths cross the chunk boundaries of C = 64 (5 < C; 64 = exactly
    /// one chunk; 100 = one full + one partial; 129 = two full + a final
    /// chunk of ONE token), each from both a zero and a random carried
    /// state (`None` vs `Some(S)` in the cache).
    /// The five recurrence inputs as the borrowed bundle the kernels take.
    fn inputs_of(
        (q, k, v, g, beta): &(Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>, Tensor<3>),
    ) -> RecurrenceInputs<'_> {
        RecurrenceInputs { q, k, v, g, beta }
    }

    #[test]
    fn chunked_recurrence_matches_sequential() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds) = (1, 3, 4);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        for &len in &[5usize, 64, 100, 129] {
            for random_state in [false, true] {
                let inputs = random_recurrence_inputs(len, (-1.0, 0.0), &device);
                let inputs = inputs_of(&inputs);
                let s0 = if random_state {
                    Tensor::<4>::random(
                        [batch, hv, ds, ds],
                        Distribution::Uniform(-1.0, 1.0),
                        &device,
                    )
                } else {
                    Tensor::<4>::zeros([batch, hv, ds, ds], &device)
                };
                let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
                let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
                let od = max_abs_diff(o_seq, o_chk);
                let sd = max_abs_diff(s_seq, s_chk);
                assert!(
                    od < 1e-4,
                    "outputs diverge at t={len} (random_state={random_state}): {od}"
                );
                assert!(
                    sd < 1e-4,
                    "final state diverges at t={len} (random_state={random_state}): {sd}"
                );
            }
        }
    }

    /// γ-underflow stress: decay near 0.5/step over t = 128 puts the raw
    /// cumulative product at ~0.5¹²⁸ ≈ 3e-39 — below f32's smallest
    /// normal — so any `P_t/P_j` formed as a ratio of products dies. The
    /// exp-of-cumsum-difference form must keep the chunked path on top of
    /// the sequential reference anyway.
    #[test]
    fn chunked_recurrence_survives_gamma_underflow() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds) = (1, 3, 4);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let inputs = random_recurrence_inputs(128, (-0.8, -0.6), &device);
        let inputs = inputs_of(&inputs);
        let s0 = Tensor::<4>::random(
            [batch, hv, ds, ds],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
        let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
        let od = max_abs_diff(o_seq, o_chk);
        let sd = max_abs_diff(s_seq, s_chk);
        assert!(od < 1e-4, "outputs diverge under strong decay: {od}");
        assert!(sd < 1e-4, "final state diverges under strong decay: {sd}");
    }

    /// Repeated-key stress, the failure the real Flash-Next weights hit on a
    /// repetitive 285-token prompt (layer 45 went NaN at token 192, the
    /// first token of a later full chunk): with (nearly) parallel keys,
    /// β near 1 and almost no decay, `A[t, j] ≈ 1` below the diagonal. The
    /// true `(I + A)⁻¹` stays bounded (its entries are delta-rule
    /// sensitivities, at most 1), but its power-series terms `N^k` are
    /// binomials up to C(62, 31) ≈ 5e17 at C = 64, so any evaluation that
    /// forms them cancels catastrophically in f32. The chunked path must
    /// still track the sequential reference.
    #[test]
    fn chunked_recurrence_survives_repeated_keys() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds, len) = (1, 3, 4, 192);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let (query, _, values, _, _) = random_recurrence_inputs(len, (-1.0, 0.0), &device);
        // One unit key per head, repeated at every position, with a tiny
        // per-token wobble so the keys are parallel but not bit-identical.
        let base = Tensor::<4>::random(
            [batch, hv, 1, ds],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        )
        .repeat_dim(2, len)
        .add(Tensor::<4>::random(
            [batch, hv, len, ds],
            Distribution::Uniform(-1e-3, 1e-3),
            &device,
        ));
        let keys = base
            .clone()
            .div(base.powi_scalar(2).sum_dim(3).sqrt().clamp_min(1e-6));
        let decay =
            Tensor::<3>::random([batch, len, hv], Distribution::Uniform(-1e-3, 0.0), &device);
        let beta = Tensor::<3>::random([batch, len, hv], Distribution::Uniform(0.9, 0.99), &device);
        let inputs = RecurrenceInputs {
            q: &query,
            k: &keys,
            v: &values,
            g: &decay,
            beta: &beta,
        };
        let s0 = Tensor::<4>::zeros([batch, hv, ds, ds], &device);
        let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
        let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
        let od = max_abs_diff(o_seq, o_chk);
        let sd = max_abs_diff(s_seq, s_chk);
        assert!(od < 1e-3, "outputs diverge under repeated keys: {od}");
        assert!(sd < 1e-3, "final state diverges under repeated keys: {sd}");
    }

    /// The cache invariant again, with the prefill long enough (100 > the
    /// default chunk of 64, and `MUMMU_GDN_CHUNK` is unset under test) that
    /// it runs the CHUNKED path: stepped decode after it must still equal
    /// one full forward. Together with
    /// `chunked_recurrence_matches_sequential` this pins the chunked
    /// prefill → sequential decode handoff (conv window + carried state).
    #[test]
    fn cached_decode_matches_chunked_prefill() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let ids: Vec<u32> = (0..104u32).map(|i| (i * 37 + 11) % 64).collect();

        let mut full_cache = m.new_cache();
        let full = m
            .forward(&ids, 0, &mut full_cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut cache = m.new_cache();
        let _ = m.forward(&ids[..100], 0, &mut cache, &device);
        let mut last = Vec::new();
        for (i, &id) in ids.iter().enumerate().skip(100) {
            last = m
                .forward(&[id], i, &mut cache, &device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        }
        assert_eq!(full.len(), last.len());
        for (i, (f, s)) in full.iter().zip(&last).enumerate() {
            assert!((f - s).abs() < 1e-4, "logit {i}: full {f} vs stepped {s}");
        }
    }

    #[test]
    fn config_layer_kinds_follow_the_interval() {
        let cfg = toy_config();
        assert!(!cfg.is_attention(0));
        assert!(cfg.is_attention(1));
        assert!(!cfg.is_attention(2));
        // The 27B pattern: every 4th layer.
        let mut real = cfg;
        real.full_attention_interval = 4;
        let attn: Vec<usize> = (0..8).filter(|&i| real.is_attention(i)).collect();
        assert_eq!(attn, vec![3, 7]);
    }

    /// The skip-head advance (non-final prefill chunks) updates every
    /// cache exactly like a full forward: advancing over a prefix and then
    /// stepping must equal the one-shot forward.
    #[test]
    fn forward_advance_then_forward_matches_full() {
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let ids: Vec<u32> = vec![3, 17, 42, 9, 60, 11];

        let mut c1 = m.new_cache();
        let full = m
            .forward(&ids, 0, &mut c1, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut c2 = m.new_cache();
        m.forward_advance(&ids[..4], 0, &mut c2, &device);
        let stepped = m
            .forward(&ids[4..], 4, &mut c2, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (f, s)) in full.iter().zip(&stepped).enumerate() {
            assert!((f - s).abs() < 1e-4, "logit {i}: full {f} vs advanced {s}");
        }
    }


    /// Re-enables the fused path on drop so a failing assert cannot leave
    /// the process degraded for other tests.
    struct RestoreFused;
    impl Drop for RestoreFused {
        fn drop(&mut self) {
            crate::flex::gdn::force_disable(false);
        }
    }

    /// The fused host decode step (SPEC P3) against the tensor path it
    /// replaces: same prefix, same decode tokens, logits equal to fold
    /// order. This is the oracle for the whole fused middle — conv ring,
    /// L2 norms, gates, two-pass recurrence, gated `RMSNorm`.
    #[test]
    fn fused_gdn_decode_matches_tensor_decode() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let m = toy_model();
        let tensor = oracle_decode_steps(&m, false);
        let fused = oracle_decode_steps(&m, true);
        assert_steps_close(&tensor, &fused);
    }

    /// A verify-sized forward (several rows at once) through the fused host
    /// step equals that many single-token steps: every row's logits, and
    /// the state the next step reads.
    #[test]
    fn fused_gdn_rows_equal_single_steps() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let p = ORACLE_PREFIX.len();
        let mut one = m.new_cache();
        let _ = m.forward(&ORACLE_PREFIX, 0, &mut one, &device);
        let mut singles: Vec<Vec<f32>> = ORACLE_DECODE.iter().enumerate().map(|(i, &id)| v(m.forward(&[id], p + i, &mut one, &device))).collect();
        let mut rows = m.new_cache();
        let _ = m.forward(&ORACLE_PREFIX, 0, &mut rows, &device);
        let all = v(m.forward_rows(&ORACLE_DECODE, p, &mut rows, &device));
        let vocab = all.len() / ORACLE_DECODE.len();
        let mut batched: Vec<Vec<f32>> = all.chunks(vocab).map(<[f32]>::to_vec).collect();
        let next = p + ORACLE_DECODE.len();
        singles.push(v(m.forward(&[7], next, &mut one, &device)));
        batched.push(v(m.forward(&[7], next, &mut rows, &device)));
        assert_steps_close(&singles, &batched);
    }

    /// The oracle's token script: a 3-token tensor-path prefill, then four
    /// single-token decode steps carrying the conv ring and the recurrent
    /// state from one step to the next.
    const ORACLE_PREFIX: [u32; 3] = [3, 17, 42];
    const ORACLE_DECODE: [u32; 4] = [9, 60, 11, 5];

    /// Every decode step's logits for the oracle script, with the fused
    /// host step on (`fused`) or forced off. Callers hold
    /// `crate::flex::gdn::TOGGLE_LOCK` (write).
    fn oracle_decode_steps(m: &LoadedQwen35, fused: bool) -> Vec<Vec<f32>> {
        let device = crate::backend::cpu_device();
        crate::flex::gdn::force_disable(!fused);
        let _restore = RestoreFused;
        let mut cache = m.new_cache();
        let _ = m.forward(&ORACLE_PREFIX, 0, &mut cache, &device);
        ORACLE_DECODE
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                m.forward(&[id], ORACLE_PREFIX.len() + i, &mut cache, &device)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
            })
            .collect()
    }

    fn assert_steps_close(tensor: &[Vec<f32>], fused: &[Vec<f32>]) {
        assert_eq!(tensor.len(), fused.len());
        for (step, (a, b)) in tensor.iter().zip(fused).enumerate() {
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!(
                    (x - y).abs() < 1e-4,
                    "decode step {step} logit {i}: tensor {x} vs fused {y}"
                );
            }
        }
    }

    /// The same oracle under qwen4exp's gate, `sigmoid(z)` in the gated
    /// `RMSNorm`: the fused host step and the tensor path must agree at every
    /// carried-state decode step. Agreement alone would also hold if both
    /// paths ignored `gdn_gate`, so the gate must visibly reach them — the
    /// sigmoid model's logits differ from the silu logits of the SAME
    /// weights — and a one-shot prefill of the whole script (tensor path;
    /// the chunked recurrence under the default env, t = 7 being above the
    /// sequential ceiling of 4) must land on the fused path's last decode
    /// step.
    #[test]
    fn fused_gdn_decode_matches_tensor_decode_with_sigmoid_gate() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let silu = toy_model();
        let sigmoid = LoadedQwen35 {
            model: silu.model.clone(),
            config: Qwen35Config {
                gdn_gate: GdnGate::Sigmoid,
                ..silu.config.clone()
            },
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };

        let tensor = oracle_decode_steps(&sigmoid, false);
        let fused = oracle_decode_steps(&sigmoid, true);
        assert_steps_close(&tensor, &fused);

        let silu_tensor = oracle_decode_steps(&silu, false);
        let gate_effect = tensor
            .iter()
            .flatten()
            .zip(silu_tensor.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            gate_effect > 1e-3,
            "sigmoid and silu gates gave the same logits (max diff {gate_effect}): \
             gdn_gate is not reaching the DeltaNet"
        );

        let device = crate::backend::cpu_device();
        let script: Vec<u32> = ORACLE_PREFIX
            .iter()
            .chain(&ORACLE_DECODE)
            .copied()
            .collect();
        let mut cache = sigmoid.new_cache();
        let one_shot = sigmoid
            .forward(&script, 0, &mut cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let last = fused.last().expect("decode steps ran");
        assert_eq!(one_shot.len(), last.len());
        for (i, (x, y)) in one_shot.iter().zip(last).enumerate() {
            assert!(
                (x - y).abs() < 1e-4,
                "logit {i}: one-shot prefill {x} vs fused decode {y}"
            );
        }
    }

    /// The oracle under qwen4exp's q/k L2 form, `x / sqrt(‖x‖² + ε)`: the
    /// fused host step and the tensor path must agree at every carried-state
    /// decode step, and a one-shot prefill (chunked recurrence) must land on
    /// the last fused step. The toy's ε is raised to 0.25 so the form is
    /// visible at the toy's O(1) key norms — on real weights it shows at
    /// ‖k‖ ≈ 1e-3 with ε = 1e-6 — and the two forms must give different
    /// logits on the same weights, so a `gdn_l2` that is ignored cannot pass.
    #[test]
    fn fused_gdn_decode_matches_tensor_decode_with_add_eps_l2() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cfg = Qwen35Config {
            rms_norm_eps: 0.25,
            gdn_gate: GdnGate::Sigmoid,
            gdn_l2: GdnL2::AddEps,
            ..toy_config()
        };
        cfg.validate().expect("toy config validates");
        let device = crate::backend::cpu_device();
        let add = LoadedQwen35 {
            model: build(&cfg, &device, false),
            config: cfg.clone(),
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };
        let clamp = LoadedQwen35 {
            model: add.model.clone(),
            config: Qwen35Config {
                gdn_l2: GdnL2::ClampNorm,
                ..cfg
            },
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };

        let tensor = oracle_decode_steps(&add, false);
        let fused = oracle_decode_steps(&add, true);
        assert_steps_close(&tensor, &fused);

        let clamp_tensor = oracle_decode_steps(&clamp, false);
        let form_effect = tensor
            .iter()
            .flatten()
            .zip(clamp_tensor.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            form_effect > 1e-3,
            "AddEps and ClampNorm gave the same logits (max diff {form_effect}): \
             gdn_l2 is not reaching the DeltaNet"
        );

        let script: Vec<u32> = ORACLE_PREFIX
            .iter()
            .chain(&ORACLE_DECODE)
            .copied()
            .collect();
        let mut cache = add.new_cache();
        let one_shot = add
            .forward(&script, 0, &mut cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let last = fused.last().expect("decode steps ran");
        for (i, (x, y)) in one_shot.iter().zip(last).enumerate() {
            assert!(
                (x - y).abs() < 1e-4,
                "logit {i}: one-shot prefill {x} vs fused decode {y}"
            );
        }
    }

    /// The host state converts back for a tensor-path prefill (the
    /// multi-turn shape: prefill, fused decode, prefill again) without
    /// losing the carried recurrence.
    #[test]
    fn fused_decode_then_prefill_round_trips_state() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let m = toy_model();
        let device = crate::backend::cpu_device();

        let run = |fused: bool| -> Vec<f32> {
            crate::flex::gdn::force_disable(!fused);
            let _restore = RestoreFused;
            let mut cache = m.new_cache();
            let _ = m.forward(&[1, 2, 3], 0, &mut cache, &device);
            let _ = m.forward(&[7], 3, &mut cache, &device); // decode (fused when on)
            let _ = m.forward(&[4, 9], 4, &mut cache, &device); // t = 2: tensor path
            m.forward(&[8], 6, &mut cache, &device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        let tensor = run(false);
        let fused = run(true);
        for (i, (x, y)) in tensor.iter().zip(&fused).enumerate() {
            assert!(
                (x - y).abs() < 1e-4,
                "logit {i}: tensor {x} vs fused-then-tensor {y}"
            );
        }
    }

    /// The static step (both block kinds, several slots at once) computes
    /// the dynamic decode's logits: each slot prefilled on the dynamic path
    /// and seeded, then teacher-forced through the same tokens as a
    /// dynamic cache per slot. The tensor `DeltaNet` path on both sides
    /// (the fused host step is a different evaluation order).
    #[test]
    fn static_step_matches_the_dynamic_decode_per_slot() {
        use crate::capture::StaticDecode;
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(true);
        let _restore = RestoreFused;
        let m = toy_model();
        let device = crate::backend::cpu_device();
        let int = crate::backend::int_dtype(&device);
        let prompts: [&[u32]; 2] = [&[3, 17, 42], &[9, 60, 11, 5, 23]];
        let forced: [[u32; 4]; 2] = [[8, 13, 2, 40], [31, 7, 7, 19]];
        assert!(m.static_supported(&device), "one device, plain forward");
        let mut state = m.static_state(2, 64, &device);
        let mut dynamic: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(slot, p)| {
                let mut cache = m.new_cache();
                let _ = m.forward(p, 0, &mut cache, &device);
                m.seed_static(&mut state, slot, &cache);
                cache
            })
            .collect();
        for step in 0..4 {
            let ids: Vec<i32> = (0..2)
                .map(|s| i32::try_from(forced[s][step]).unwrap())
                .collect();
            let pos: Vec<i32> = (0..2)
                .map(|s| i32::try_from(prompts[s].len() + step).unwrap())
                .collect();
            let max_pos = usize::try_from(*pos.iter().max().unwrap()).unwrap();
            let tokens = Tensor::<2, Int>::from_data(TensorData::new(ids, [2, 1]), (&device, int));
            let positions = Tensor::<1, Int>::from_data(TensorData::new(pos, [2]), (&device, int));
            let len = crate::nn::static_kv::bucket(max_pos, 64);
            let got = m
                .forward_static(&tokens, &positions, &mut state, len)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let vocab = m.config.vocab_size;
            for (slot, cache) in dynamic.iter_mut().enumerate() {
                let want = m
                    .forward(
                        &[forced[slot][step]],
                        prompts[slot].len() + step,
                        cache,
                        &device,
                    )
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                for (i, (g, w)) in got[slot * vocab..(slot + 1) * vocab]
                    .iter()
                    .zip(&want)
                    .enumerate()
                {
                    assert!(
                        (g - w).abs() < 1e-4,
                        "step {step} slot {slot} logit {i}: static {g} vs dynamic {w}"
                    );
                }
            }
        }
    }

    /// Through the capture driver: the dynamic, static and captured decodes
    /// pick the same tokens, the captured one included — a replay that
    /// re-advanced the recurrent state during capture (the warm-up runs the
    /// step several times) would drift from the first token on.
    #[test]
    fn every_static_mode_decodes_the_same_tokens() {
        use crate::capture::{StepMode, generate_batch_greedy, greedy_decode};
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(true);
        let _restore = RestoreFused;
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        let prompt = [3u32, 14, 15, 9, 26];
        let runs: Vec<Vec<u32>> = [StepMode::Dynamic, StepMode::Static, StepMode::Captured]
            .into_iter()
            .map(|mode| greedy_decode(&m, &prompt, 12, &device, mode))
            .collect();
        assert_eq!(runs[0].len(), 12);
        assert_eq!(runs[0], runs[1], "static step");
        assert_eq!(runs[0], runs[2], "captured step");
        let batch =
            generate_batch_greedy(&m, &[&prompt, &[7, 7, 1]], 12, &device, StepMode::Captured)
                .expect("batch");
        assert_eq!(batch[0], runs[0], "slot 0 of a batch");
        let alone = greedy_decode(&m, &[7, 7, 1], 12, &device, StepMode::Dynamic);
        assert_eq!(batch[1], alone, "slot 1 of a batch");
    }

    /// A generation past the static state's first size (prompt + 512, in
    /// 256-key buckets) grows it — new buffers, graphs dropped and
    /// recaptured — and decodes on exactly as the dynamic path does: the
    /// KV rows and the `DeltaNet` state both carried across.
    #[test]
    fn outgrowing_the_static_state_changes_nothing() {
        use crate::capture::{StepMode, greedy_decode};
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(true);
        let _restore = RestoreFused;
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        let prompt = [3u32, 14, 15, 9, 26];
        let dynamic = greedy_decode(&m, &prompt, 1100, &device, StepMode::Dynamic);
        assert_eq!(dynamic.len(), 1100);
        let static_step = greedy_decode(&m, &prompt, 1100, &device, StepMode::Static);
        assert_eq!(static_step, dynamic, "static");
        let captured = greedy_decode(&m, &prompt, 1100, &device, StepMode::Captured);
        assert_eq!(captured, dynamic, "captured");
    }

    /// Continuous batching on both block kinds: sequences admitted while
    /// others decode, one cancelled and others stopping at different
    /// lengths, so slots move under live sequences — their `DeltaNet` conv
    /// windows and recurrent states with them. Each still decodes exactly
    /// what it decodes alone.
    #[test]
    fn a_continuous_batch_decodes_each_sequence_as_alone() {
        use crate::batch::{Planned, run};
        use crate::capture::{StepMode, greedy_decode};
        use crate::decode::SamplerOptions;
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(true);
        let _restore = RestoreFused;
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        let p = |at, prompt, max_tokens, cancel_at| Planned {
            at,
            prompt,
            max_tokens,
            opts: SamplerOptions::greedy(),
            cancel_at,
        };
        let plan = [
            p(0, &[3u32, 14, 15][..], 12, None),
            p(1, &[9, 26, 5, 35], 3, None),
            p(2, &[1, 2], 10, Some(5)),
            p(4, &[7, 7, 1, 30, 31], 9, None),
        ];
        for mode in [StepMode::Static, StepMode::Captured] {
            let got = run(&m, &device, 4, mode, &plan);
            for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
                let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &device, StepMode::Dynamic);
                let want = if pl.cancel_at.is_some() {
                    &alone[..g.len()]
                } else {
                    &alone[..]
                };
                assert_eq!(g, want, "{mode:?}: sequence {i}");
            }
            assert_eq!(
                got[2].len(),
                4,
                "admitted at step 2, cancelled before step 5"
            );
        }
    }

    /// The toy model with four layers (two of each mixer): its table and
    /// first two layers on the card, the other two, the final norm and so
    /// the tied head's input on the host — a `DeltaNet` and an attention
    /// layer on each side, and every crossing a split placement has. `None`
    /// without a GPU.
    fn split_toy() -> Option<(LoadedQwen35, Device)> {
        use burn::module::Module;
        if !crate::backend::inventory().has_gpu() {
            return None;
        }
        let card = crate::backend::gpu_device();
        let mut cfg = toy_config();
        cfg.num_layers = 4;
        cfg.eos_token_id = EosIds::One(u32::MAX);
        cfg.validate().expect("toy config validates");
        let host = crate::backend::cpu_device();
        let mut m = LoadedQwen35 {
            model: build(&cfg, &host, false),
            config: cfg,
            tokenizer_config: None,
            ffn_pool: None,
            experts: None,
            graph: std::sync::OnceLock::new(),
        };
        m.model.embed_tokens = m.model.embed_tokens.clone().to_device(&card);
        for layer in m.model.layers.iter_mut().take(2) {
            *layer = layer.clone().to_device(&card);
        }
        Some((m, card))
    }

    /// The graph's parts cover every weight but the gathered table, in order,
    /// once; wherever each of them runs, the logits are the host's, and
    /// bringing them home gives the host's bits back.
    #[test]
    fn a_trunk_in_parts_computes_the_same_wherever_they_are() {
        use crate::onboard::{Block, Graph, rehome};
        let host = crate::backend::cpu_device();
        // The host's packed weights too: the card packs its own.
        let packed = || {
            struct Pack;
            impl burn::module::ModuleMapper for Pack {
                fn map_float<const D: usize>(&mut self, p: burn::module::Param<Tensor<D>>) -> burn::module::Param<Tensor<D>> {
                    use crate::quant::QuantPolicy::Q8;
                    if D == 2 && Q8.eligible(&p.val().dims()) { p.map(|t| crate::quant::quantize_weight(Q8, t)) } else { p }
                }
            }
            let mut m = toy_model();
            m.model.layers = m.model.layers.into_iter().map(|l| burn::module::Module::map(l, &mut Pack)).collect();
            m
        };
        for (name, m) in [("dense", toy_model()), ("routed", toy_routed()), ("packed", packed())] {
            let mut g = crate::onboard::ingest::qwen35(&m);
            rehome::movable(&g).expect("every block of it moves");
            let parts = rehome::parts(&g);
            assert!(parts.windows(2).all(|w| w[0].nodes.end == w[1].nodes.start), "{name}: a gap");
            assert_eq!(parts.last().unwrap().nodes.end, g.nodes.len());
            let ahead = &g.nodes[..parts[0].nodes.start];
            assert!(ahead.iter().all(|n| matches!(n.block, Block::Embed(_))), "{name}: only the gather stays out");
            assert_eq!(parts.iter().filter(|p| p.row.is_some()).count(), g.nodes.iter().filter(|n| matches!(n.block, Block::Routed(_))).count());
            let run = |g: &Graph, on: &Device| -> Vec<Vec<f32>> {
                let mut c = g.new_cache();
                [(vec![3u32, 14, 15, 9], 0usize), (vec![7], 4), (vec![1], 5)]
                    .into_iter()
                    .map(|(ids, past)| g.forward(&ids, past, &mut c, on).into_data().convert::<f32>().try_into_vec::<f32>().unwrap())
                    .collect()
            };
            let want = run(&g, &host);
            if !crate::backend::inventory().has_gpu() {
                return;
            }
            let card = crate::backend::gpu_device();
            for (what, on) in [("all", 0usize), ("every other", 1), ("the last half", 2)] {
                let mut copies = rehome::Copies::default();
                let mut away = Vec::new();
                for (i, p) in parts.iter().enumerate() {
                    if on == 0 || on == 1 && i % 2 == 0 || on == 2 && i >= parts.len() / 2 {
                        assert!(rehome::bytes(&g, p, &card) > 0);
                        away.push((i, rehome::send(&mut g, p, &card, &mut copies).expect("it fits")));
                    } else {
                        rehome::run_on(&mut g, p, &host);
                    }
                }
                for (a, b) in run(&g, &card).iter().flatten().zip(want.iter().flatten()) {
                    // Integer kernels round their inputs, each device its own way.
                    let near = if name == "packed" { 5e-2 } else { 2e-3 };
                    assert!((a - b).abs() < near * b.abs().max(1.0), "{name}, {what} on the card: {a} vs {b}");
                }
                for (i, a) in away {
                    rehome::recall(&mut g, &parts[i], a);
                }
                assert_eq!(run(&g, &host), want, "{name}: home again");
            }
        }
    }

    /// A model wholly on the host with the fused `DeltaNet` step on keeps
    /// that step's state for every slot ([`DeltaHost`]): it batches, but its
    /// step is host memory a graph cannot record, so it is never captured.
    /// Sequences admitted, cancelled and finishing under each other — the
    /// rings and memories moving between slots — each decode what the
    /// ordinary fused path decodes alone.
    #[test]
    fn the_fused_host_step_batches_each_sequence_as_alone() {
        use crate::batch::{Planned, run};
        use crate::capture::{StaticDecode, StepMode, greedy_decode};
        use crate::decode::SamplerOptions;
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(false);
        let _restore = RestoreFused;
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        assert!(m.static_supported(&device));
        assert!(
            !m.static_capturable(&device),
            "the fused step's state is host memory"
        );
        let p = |at, prompt, max_tokens, cancel_at| Planned {
            at,
            prompt,
            max_tokens,
            opts: SamplerOptions::greedy(),
            cancel_at,
        };
        let plan = [
            p(0, &[3u32, 14, 15][..], 12, None),
            p(1, &[9, 26, 5, 35], 3, None),
            p(2, &[1, 2], 10, Some(5)),
            p(4, &[7, 7, 1, 30, 31], 9, None),
        ];
        let got = run(&m, &device, 4, StepMode::Captured, &plan);
        for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
            let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &device, StepMode::Dynamic);
            assert_eq!(g[..], alone[..g.len()], "sequence {i}");
            if pl.cancel_at.is_none() {
                assert_eq!(g.len(), alone.len(), "sequence {i}");
            }
        }
    }

    /// A model split across the card and the host batches: the step moves
    /// the activations where the layers change device, keeps each layer's
    /// state where the layer is, and runs op by op — every sequence of a
    /// continuous batch decodes what the split model's ordinary path
    /// decodes alone. Its state is charged to each device separately.
    #[test]
    fn a_split_model_batches_each_sequence_as_alone() {
        use crate::batch::{Batcher, Planned, run};
        use crate::capture::{StaticDecode, StepMode, greedy_decode};
        use crate::decode::SamplerOptions;
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(false);
        let _restore = RestoreFused;
        let Some((m, card)) = split_toy() else {
            return;
        };
        let host = crate::backend::cpu_device();
        assert!(m.static_supported(&card), "card and host");
        assert!(!m.static_capturable(&card), "layers on the host");
        let p = |at, prompt, max_tokens, cancel_at| Planned {
            at,
            prompt,
            max_tokens,
            opts: SamplerOptions::greedy(),
            cancel_at,
        };
        let plan = [
            p(0, &[3u32, 14, 15][..], 12, None),
            p(1, &[9, 26, 5, 35], 3, None),
            p(2, &[1, 2], 10, Some(5)),
            p(4, &[7, 7, 1, 30, 31], 9, None),
        ];
        let got = run(&m, &card, 4, StepMode::Captured, &plan);
        for (i, (pl, g)) in plan.iter().zip(&got).enumerate() {
            let alone = greedy_decode(&m, pl.prompt, pl.max_tokens, &card, StepMode::Dynamic);
            assert_eq!(g[..], alone[..g.len()], "sequence {i}");
            if pl.cancel_at.is_none() {
                assert_eq!(g.len(), alone.len(), "sequence {i}");
            }
        }
        // Each device is charged its own layers' state, and only those.
        assert!(m.static_bytes(2, 512, &card) > 0);
        assert!(m.static_bytes(2, 512, &host) > 0);
        let batch = Batcher::new(&m, &card, 4, StepMode::Captured).expect("static path");
        assert!(batch.charge_host(&m, 5, 100) > 0, "the host layers' state");
    }

    /// What a batch is charged before it admits a sequence is exactly what
    /// it allocates by the time every sequence has run to its last position
    /// — the context doubling on the way included — so a planner that
    /// admits against the charge never meets an allocation it did not see.
    #[test]
    fn a_batch_is_charged_what_it_allocates() {
        use crate::batch::{Admission, Batcher};
        use crate::capture::{StaticDecode, StepMode};
        use crate::decode::SamplerOptions;
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(true);
        let _restore = RestoreFused;
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        let greedy = SamplerOptions::greedy();
        let mut batch = Batcher::new(&m, &device, 4, StepMode::Static).expect("static path");
        let charged_a = batch.bytes_with(&m, Some((5, 1000)));
        let adm = |prompt: &'static [u32], max_tokens| Admission {
            prompt_ids: prompt,
            max_tokens,
            opts: &greedy,
            constraint: None,
            cancel: None,
        };
        batch
            .admit(&m, adm(&[3, 14, 15, 9, 26], 1000))
            .expect("admits");
        assert!(batch.bytes(&m) < charged_a, "the context grows later");
        let charged_ab = batch.bytes_with(&m, Some((3, 200)));
        assert!(charged_ab > charged_a, "a second slot costs");
        batch.admit(&m, adm(&[7, 7, 1], 200)).expect("admits");
        let mut most = batch.bytes(&m);
        while batch.active() > 0 {
            batch.step(&m).expect("steps");
            most = most.max(batch.bytes(&m));
        }
        assert_eq!(most, charged_ab, "charged {charged_ab}, allocated {most}");
        assert_eq!(
            m.static_bytes(2, 1536, &device),
            most,
            "two slots, the context doubled once"
        );
    }

    /// A request that left before its prefill finished never enters the
    /// batch: its admission ends `Cancelled` with no token, and the live
    /// sequences step on without it.
    #[test]
    fn an_abandoned_admission_never_enters_the_batch() {
        use crate::batch::{Admission, Batcher, Event};
        use crate::capture::StepMode;
        use crate::decode::{Cancel, Finish, SamplerOptions};
        let mut m = toy_model();
        m.config.eos_token_id = EosIds::One(u32::MAX);
        let device = crate::backend::cpu_device();
        let greedy = SamplerOptions::greedy();
        let mut batch = Batcher::new(&m, &device, 4, StepMode::Static).expect("static path");
        let adm = |prompt: &'static [u32], cancel| Admission {
            prompt_ids: prompt,
            max_tokens: 8,
            opts: &greedy,
            constraint: None,
            cancel,
        };
        let (live, events) = batch.admit(&m, adm(&[3, 14, 15], None)).expect("admits");
        assert!(matches!(events.as_slice(), [Event::Token(_)]), "{events:?}");
        let cancel = Cancel::default();
        cancel.cancel();
        let (gone, events) = batch
            .admit(&m, adm(&[9, 26, 5, 3], Some(&cancel)))
            .expect("an abandoned admission is not an error");
        assert_eq!(events, vec![Event::Done(Finish::Cancelled)]);
        assert_ne!(gone, live);
        assert_eq!(batch.active(), 1, "only the live sequence is in the batch");
        let stepped = batch.step(&m).expect("steps");
        assert!(
            !stepped.is_empty() && stepped.iter().all(|(id, _)| *id == live),
            "{stepped:?}"
        );
    }
}
