//! `OLMoE` sparse mixture-of-experts decoder (allenai OLMoE-1B-7B), from
//! scratch on the shared `nn` blocks — the zoo's first `MoE` architecture.
//! Structure per layer is pre-norm like Qwen, with two deltas:
//!   * the FFN is a [`crate::nn::MoeFfn`] — a softmax top-k router (`k = 8` of 64)
//!     over narrow `SwiGLU` experts, `norm_topk_prob = false`;
//!   * q/k `RMSNorm` applies to the **whole projection** (width
//!     `num_heads * head_dim`) before the head split — `GqaAttention`'s
//!     projection placement (`OLMoE` is MHA: 16 query heads, 16 KV heads).
//!
//! This is the **resident-everything** first cut: all 64 experts' weights
//! live in memory and every expert computes every token (the router mask
//! zeroes the unrouted ones) — ~7B params in f32 is ~28 GB, which targets the
//! CPU backend on the reference 128 GB machine. Expert streaming / offload is
//! the P6 placement item; keep-quantized is P9.
//!
//! Import covers **both** sources. A GGUF ships the experts already fused
//! (`ffn_*_exps`) in exactly the layout `MoeExperts` holds; the HF safetensors
//! checkpoint stores each expert separately
//! (`mlp.experts.{i}.{gate,up,down}_proj.weight`) and is sharded, so
//! [`load_from_dir`] runs it through
//! [`crate::safetensors::fuse_checkpoint_to_file`], which reads every shard and
//! stacks each 64-member expert group into one `[experts, out, in]` tensor
//! before the ordinary checked-load pipeline. It fuses to a temp file rather
//! than to RAM deliberately: the in-memory twin would need the whole payload
//! resident (13.8 GB for the 1B-7B) on top of the ~28 GB f32 model the load
//! then builds. [`load_from_gguf`] makes the same trade for the same reason:
//! its dequant streams to a temp file (~28 GB of f32) that `burn-store` then
//! mmaps back, so the payload is file-backed rather than charged to commit.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::store::{ModuleAdapter, PyTorchToBurnAdapter, SafetensorsStore};
use burn::tensor::{Device, Tensor, TensorData};
#[cfg(test)]
use burn::tensor::Int;
#[cfg(test)]
use crate::nn::{HeadShape, causal_mask, rope_tables};

use crate::attn_config::{RopeScaling, check_sliding_window, sliding_window_from_gguf};
use crate::gguf::{GgufFile, GgufMap, GgufTensorInfo, GgufValue};
use crate::import::{
    FloatCastAdapter, ImportError, ScratchFile, load_checked,
    required_file,
};
use crate::models::CausalLm;
use crate::models::qwen2::{EosIds, gguf_f32, gguf_usize};
use crate::nn::{
    ExpertPool, ExpertWeights, GqaAttention, GqaAttentionConfig, LayerKv, MoeFfn,
    SparseMoeConfig, SparseMoePerExpert,
};
use crate::safetensors::{Fuse, fuse_checkpoint_to_file};

/// `OLMoE` architecture hyperparameters (HF `config.json` field names).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct OlmoeConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Per-expert `SwiGLU` intermediate width (1B-7B: 1024).
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    /// Renormalize the top-k routing weights to sum 1 (`OLMoE` ships `false`:
    /// the raw softmax probabilities weight the mixture).
    #[serde(default)]
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    /// Frequency scaling (`YaRN` / linear / …). `null` on OLMoE-1B-7B; a scaled
    /// checkpoint is refused at load ([`crate::attn_config`]).
    /// `rope_parameters` is the same object under the name newer transformers
    /// writes; reading only `rope_scaling` would let a freshly-serialized
    /// scaled checkpoint through as unscaled.
    #[serde(default, alias = "rope_parameters")]
    pub rope_scaling: Option<RopeScaling>,
    /// The trained context length, used to tell an inert sliding window from
    /// a clipping one.
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    /// `OLMoE` has no `use_sliding_window` flag, so a declared window is live —
    /// which is why `validate` passes `sliding_window.is_some()` as *enabled*.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub eos_token_id: EosIds,
}

impl OlmoeConfig {
    /// Parse `config.json` bytes.
    ///
    /// # Errors
    ///
    /// Returns the JSON error as a string, or an error when validation
    /// refuses the config: a non-plain rope scaling, a live sliding window,
    /// a head count that is not a positive multiple of the KV heads, zero
    /// layers or vocab, an expert count below 2 or a top-k outside
    /// `1..=num_experts`, or a hidden size that does not split into even
    /// heads.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let cfg: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        cfg.validate("olmoe config.json")?;
        Ok(cfg)
    }

    /// Hyperparameters from a GGUF header's `olmoe.*` metadata.
    ///
    /// # Errors
    ///
    /// Returns an error when the architecture is not `olmoe`, a required
    /// `olmoe.*` key is missing or not an integer/float, `token_embd.weight`
    /// is absent or does not match `embedding_length`, the tokenizer vocab
    /// exceeds the embedding rows, or the resulting config fails the same
    /// validation as [`Self::from_json_bytes`].
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().unwrap_or("<missing>");
        if arch != "olmoe" {
            return Err(format!("GGUF architecture '{arch}' is not olmoe"));
        }
        let hidden_size = gguf_usize(f, "olmoe.embedding_length")?;
        let embd = f
            .tensor("token_embd.weight")
            .ok_or("GGUF has no token_embd.weight tensor")?;
        if embd.dims.len() != 2 || embd.dims[0] != hidden_size as u64 {
            return Err(format!(
                "token_embd.weight dims {:?} do not match embedding_length {hidden_size}",
                embd.dims
            ));
        }
        let vocab_size = usize::try_from(embd.dims[1]).map_err(|_| "vocab too large")?;
        if let Some(tokens) = f.get("tokenizer.ggml.tokens").and_then(GgufValue::as_array)
            && tokens.len() > vocab_size
        {
            return Err(format!(
                "tokenizer vocab {} exceeds embedding rows {vocab_size}",
                tokens.len()
            ));
        }
        let eos_token_id = f
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .map_or(EosIds::None, EosIds::One);
        // llama.cpp writes the per-expert width as expert_feed_forward_length
        // when it differs from feed_forward_length; accept either spelling.
        let intermediate_size = gguf_usize(f, "olmoe.expert_feed_forward_length")
            .or_else(|_| gguf_usize(f, "olmoe.feed_forward_length"))?;
        // OLMoE does not renormalize top-k weights; honor the metadata key
        // when a file carries one, default to the architecture's `false`.
        let norm_topk_prob = f
            .get("olmoe.expert_weights_norm")
            .and_then(GgufValue::as_bool)
            .unwrap_or(false);
        let cfg = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers: gguf_usize(f, "olmoe.block_count")?,
            num_attention_heads: gguf_usize(f, "olmoe.attention.head_count")?,
            num_key_value_heads: gguf_usize(f, "olmoe.attention.head_count_kv")?,
            num_experts: gguf_usize(f, "olmoe.expert_count")?,
            num_experts_per_tok: gguf_usize(f, "olmoe.expert_used_count")?,
            norm_topk_prob,
            rms_norm_eps: f64::from(gguf_f32(f, "olmoe.attention.layer_norm_rms_epsilon")?),
            rope_theta: gguf_f32(f, "olmoe.rope.freq_base")?,
            rope_scaling: RopeScaling::from_gguf(f, "olmoe"),
            max_position_embeddings: f
                .get("olmoe.context_length")
                .and_then(GgufValue::as_u64)
                .and_then(|v| usize::try_from(v).ok()),
            sliding_window: sliding_window_from_gguf(f, "olmoe"),
            // No separate output.weight tensor means the lm-head is tied.
            tie_word_embeddings: f.tensor("output.weight").is_none(),
            eos_token_id,
        };
        cfg.validate("olmoe GGUF header")?;
        Ok(cfg)
    }

    /// `hidden_size / num_attention_heads` — `OLMoE`'s `head_dim` is not decoupled.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    fn validate(&self, whose: &str) -> Result<(), String> {
        if let Some(scaling) = &self.rope_scaling {
            scaling.check(whose)?;
        }
        check_sliding_window(
            self.sliding_window,
            // No `use_sliding_window` gate in this family: a declared window
            // is a live one.
            self.sliding_window.is_some(),
            self.max_position_embeddings,
            whose,
        )?;
        if self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.num_hidden_layers == 0 || self.vocab_size == 0 {
            return Err("num_hidden_layers and vocab_size must be positive".into());
        }
        if self.num_experts < 2 || !(1..=self.num_experts).contains(&self.num_experts_per_tok) {
            return Err(format!(
                "num_experts ({}) must be >= 2 with num_experts_per_tok ({}) in 1..=num_experts",
                self.num_experts, self.num_experts_per_tok
            ));
        }
        let hd = self.head_dim();
        if hd < 2 || !hd.is_multiple_of(2) || hd * self.num_attention_heads != self.hidden_size {
            return Err(format!(
                "hidden_size ({}) must split evenly into num_attention_heads ({}) even-sized heads",
                self.hidden_size, self.num_attention_heads
            ));
        }
        Ok(())
    }
}

/// One `OLMoE` decoder layer. Field names mirror the HF checkpoint layout.
///
/// The experts are float or quantized, fused or per-expert, as the import
/// left them ([`MoeFfn`]); every projection runs through `crate::nn::linear`.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    pub self_attn: GqaAttention,
    pub mlp: MoeFfn,
    pub input_layernorm: RmsNorm,
    pub post_attention_layernorm: RmsNorm,
}

/// The `OLMoE` decoder stack (HF's `model.*` subtree). The 1B-7B ships untied.
#[derive(Module, Debug)]
pub struct Olmoe {
    pub embed_tokens: Embedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RmsNorm,
    pub lm_head: Option<Linear>,
}

/// A weight-loaded `OLMoE` plus its config — everything a forward needs.
///
/// One type for every source: safetensors and the f32 GGUF load leave fused
/// float banks, the keep-quantized GGUF and pack loads per-expert
/// (quantized) triples. With a `pool`, the per-expert weights in `model` are
/// placeholders and every layer's expert compute goes through the tiered
/// [`ExpertPool`]; router, attention, norms, embedding and head stay here.
pub struct LoadedOlmoe {
    pub model: Olmoe,
    pub config: OlmoeConfig,
    /// The sibling `tokenizer_config.json`, when the checkpoint dir ships one
    /// — config-driven EOS/BOS/PAD for a consumer to read. `None` for a GGUF
    /// or pack load (self-contained: EOS rides the GGUF metadata).
    pub tokenizer_config: Option<crate::tok_config::TokenizerConfig>,
    pub pool: Option<std::sync::Arc<ExpertPool>>,
    /// The onboarded graph (built on first use; shares these weights).
    pub graph: std::sync::OnceLock<crate::onboard::Graph>,
}

impl LoadedOlmoe {
    /// Every layer's experts as rows of executors for the shared
    /// [`ExpertPool`]: a per-expert layer's triples as loaded (one resident
    /// [`crate::nn::DeviceExpert`] each, at the precision they were loaded
    /// at — no re-rounding); a fused bank's members sliced out of it (f32).
    #[must_use]
    pub fn expert_rows(&self) -> Vec<Vec<std::sync::Arc<dyn crate::nn::ExpertExec>>> {
        use crate::nn::{DeviceExpert, ExpertExec};
        use std::sync::Arc;
        let exec = |w: ExpertWeights| -> Arc<dyn ExpertExec> {
            let g = w.gate.val();
            let device = g.device();
            let precision = crate::nn::kquant::precision_of(&w.gate);
            let [h, i] = g.dims();
            // A native site holds its file blocks; else one byte a
            // parameter packed, four float.
            let native: Option<u64> =
                [&w.gate, &w.up, &w.down].iter().map(|p| crate::nn::kquant::site(&p.id).map(|s| s.bytes() as u64)).sum();
            let bytes = native.unwrap_or_else(|| {
                (3 * h * i) as u64
                    * match precision {
                        crate::pack::Precision::F32 => 4,
                        _ => 1,
                    }
            });
            let tier = crate::tier::Tier { device: 0, precision };
            Arc::new(DeviceExpert::new(w, device, tier, bytes))
        };
        self.model
            .layers
            .iter()
            .map(|l| match &l.mlp {
                MoeFfn::PerExpert(m) => m.experts.iter().cloned().map(exec).collect(),
                MoeFfn::Fused(bank) => {
                    let member = |t: &burn::module::Param<Tensor<3>>, e: usize| {
                        let [_, out, inp] = t.dims();
                        burn::module::Param::from_tensor(t.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1))
                    };
                    (0..bank.experts.gate.dims()[0])
                        .map(|e| {
                            exec(ExpertWeights {
                                gate: member(&bank.experts.gate, e),
                                up: member(&bank.experts.up, e),
                                down: member(&bank.experts.down, e),
                            })
                        })
                        .collect()
                }
            })
            .collect()
    }

    /// The model as an onboarded graph — the path every forward runs.
    pub fn onboarded(&self) -> &crate::onboard::Graph {
        self.graph.get_or_init(|| crate::onboard::ingest::olmoe(self))
    }
}

/// How a skeleton holds its experts until the loader fills them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Experts {
    /// One `[experts, out, in]` float bank per projection (`load_checked`).
    Fused,
    /// Separate `[1, 1]` placeholder triples, replaced tensor by tensor.
    PerExpert,
}

/// The model skeleton: attention, router, norms, embedding and head
/// initialized on `device`; experts as `experts` says. The loaders replace
/// every weight; their completeness checks guarantee none is left.
fn build(cfg: &OlmoeConfig, untied: bool, experts: Experts, device: &Device) -> Olmoe {
    let attn_cfg = GqaAttentionConfig {
        hidden_size: cfg.hidden_size,
        num_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim(),
        bias: false,                         // OLMoE projections are bias-free
        qk_norm_eps: Some(cfg.rms_norm_eps), // q/k RMSNorm over the whole
        qk_norm_projection: true,            // projection, pre head-split
        output_gate: false,
        out_bias: false,
    };
    let moe_cfg = SparseMoeConfig {
        hidden_size: cfg.hidden_size,
        expert_intermediate_size: cfg.intermediate_size,
        num_experts: cfg.num_experts,
        num_experts_per_tok: cfg.num_experts_per_tok,
    };
    let norm = |dev: &Device| {
        RmsNormConfig::new(cfg.hidden_size)
            .with_epsilon(cfg.rms_norm_eps)
            .init(dev)
    };
    let placeholder2 = || burn::module::Param::from_tensor(Tensor::<2>::zeros([1, 1], device));
    let mlp = || match experts {
        Experts::Fused => MoeFfn::Fused(moe_cfg.init(device)),
        Experts::PerExpert => MoeFfn::PerExpert(SparseMoePerExpert {
            gate: LinearConfig::new(cfg.hidden_size, cfg.num_experts)
                .with_bias(false)
                .init(device),
            experts: (0..cfg.num_experts)
                .map(|_| ExpertWeights {
                    gate: placeholder2(),
                    up: placeholder2(),
                    down: placeholder2(),
                })
                .collect(),
        }),
    };
    let layers = (0..cfg.num_hidden_layers)
        .map(|_| DecoderLayer {
            self_attn: attn_cfg.init(device),
            mlp: mlp(),
            input_layernorm: norm(device),
            post_attention_layernorm: norm(device),
        })
        .collect();
    let lm_head = untied.then(|| {
        LinearConfig::new(cfg.hidden_size, cfg.vocab_size)
            .with_bias(false)
            .init(device)
    });
    Olmoe {
        embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device),
        layers,
        norm: norm(device),
        lm_head,
    }
}

/// The key remap: strip `model.`, rename every `RmsNorm` `weight` → Burn's
/// `gamma` (incl. the projection-wide `self_attn.{q,k}_norm`). The fused
/// expert params (`mlp.experts.{gate,up,down}`) carry no `.weight` suffix —
/// they are raw `Param<Tensor>` fields, named by the GGUF map directly.
fn install_remaps(store: SafetensorsStore) -> SafetensorsStore {
    store
        // `mlp` is a `MoeFfn` enum: its variant is not a checkpoint path segment.
        .skip_enum_variants(true)
        .with_key_remapping(r"^model\.", "")
        .with_key_remapping(r"(input_layernorm)\.weight$", "$1.gamma")
        .with_key_remapping(r"(post_attention_layernorm)\.weight$", "$1.gamma")
        .with_key_remapping(r"(self_attn\.q_norm)\.weight$", "$1.gamma")
        .with_key_remapping(r"(self_attn\.k_norm)\.weight$", "$1.gamma")
        .with_key_remapping(r"^norm\.weight$", "norm.gamma")
}

/// GGUF (llama.cpp `olmoe` arch) tensor names → the HF-shaped names the remap
/// chain handles. `None` for anything unrecognized (a loud load error).
fn gguf_tensor_to_hf(info: &GgufTensorInfo) -> Option<GgufMap> {
    olmoe_gguf_name(&info.name).map(GgufMap::Rename)
}

fn olmoe_gguf_name(name: &str) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, field) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let mapped = match field {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        // The router Linear — a plain 2-D weight, transposed by the adapter.
        "ffn_gate_inp.weight" => "mlp.gate.weight",
        // The fused 3-D expert banks — raw params, no `.weight` suffix in the
        // module path. ggml dims reverse to [experts, out, in], exactly the
        // `MoeExperts` layout.
        "ffn_gate_exps.weight" => "mlp.experts.gate",
        "ffn_up_exps.weight" => "mlp.experts.up",
        "ffn_down_exps.weight" => "mlp.experts.down",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{mapped}"))
}

/// Load an `OLMoE` model straight from a **GGUF** file.
///
/// Hyperparameters come from the `olmoe.*` metadata, weights are dequantized
/// to f32 and driven through the same checked-load pipeline every other
/// port uses. Budget note: the 1B-7B's ~7B params dequantize to ~28 GB of
/// f32 — size the target device (the reference machine runs it on the
/// 128 GB CPU backend).
///
/// The dequant goes to a TEMP FILE, not to RAM, for the same reason
/// `load_from_dir`'s fuse does: holding ~28 GB of f32 payload *and* building
/// the ~28 GB model from it is the sum a 128 GB box with other tenants
/// actually fails to satisfy. Streaming keeps the peak at the model plus one
/// tensor. The file is this process's to delete, on success or failure.
///
/// # Errors
///
/// Returns an [`ImportError`] when the file cannot be opened or parsed as
/// a GGUF, when its metadata fails [`OlmoeConfig::from_gguf`], when a
/// tensor name is unmapped or the dequant to the scratch file fails, or
/// when the checked load finds the checkpoint incomplete or mismatched.
pub fn load_from_gguf(path: &Path, device: &Device) -> Result<LoadedOlmoe, ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: path.to_path_buf(),
        reason,
    };
    let f = GgufFile::open(path).map_err(|e| parse(e.to_string()))?;
    let config = OlmoeConfig::from_gguf(&f).map_err(parse)?;
    // The scratch guard (Some only when the payload went to disk, which at
    // OLMoE's size it always does) must outlive `load_checked`: the store
    // reads that file lazily.
    // The k-quant linears (attention, head) run natively from the file's
    // own blocks; the store loads the rest.
    let model = crate::import::load_gguf(build(&config, !config.tie_word_embeddings, Experts::Fused, device), &f, &gguf_tensor_to_hf, &|n| n, &crate::auto::file_id(path), device, install_remaps)?;
    Ok(LoadedOlmoe {
        model,
        config,
        tokenizer_config: None,
        pool: None,
        graph: std::sync::OnceLock::new(),
    })
}

/// How a source tensor of an HF `OLMoE` checkpoint reaches the module.
///
/// Everything but the expert bank passes through under its own name (the
/// `install_remaps` chain does the HF→module renaming downstream, exactly as
/// on the single-file safetensors path). The per-expert projections are the
/// N:1 case: `model.layers.3.mlp.experts.7.gate_proj.weight` is member 7 of
/// the fused `model.layers.3.mlp.experts.gate`.
///
/// Deliberately *not* a strict allow-list: unrecognized tensors are kept, and
/// a checkpoint that renames the expert projections then fails loudly one
/// stage later in `load_checked` — which names the missing `experts.gate`
/// param in its report — rather than here with a less specific message.
fn olmoe_hf_fuse(name: &str, num_experts: usize) -> Fuse {
    let Some(target) = fused_expert_target(name, num_experts) else {
        return Fuse::Keep(name.to_string());
    };
    target
}

/// `model.layers.{L}.mlp.experts.{I}.{gate,up,down}_proj.weight` → its slot in
/// the fused bank, or `None` when the name is not a per-expert projection.
fn fused_expert_target(name: &str, num_experts: usize) -> Option<Fuse> {
    let rest = name.strip_prefix("model.layers.")?;
    let (layer, rest) = rest.split_once('.')?;
    layer.parse::<usize>().ok()?;
    let rest = rest.strip_prefix("mlp.experts.")?;
    let (index, rest) = rest.split_once('.')?;
    let index: usize = index.parse().ok()?;
    let projection = match rest {
        "gate_proj.weight" => "gate",
        "up_proj.weight" => "up",
        "down_proj.weight" => "down",
        _ => return None,
    };
    Some(Fuse::Stack {
        target: format!("model.layers.{layer}.mlp.experts.{projection}"),
        index,
        count: num_experts,
    })
}

/// Load an `OLMoE` model from an **HF safetensors checkpoint dir**.
///
/// The checkpoint is sharded (`model-0000N-of-0000M.safetensors` +
/// `model.safetensors.index.json`) and stores every expert separately, so the
/// shards are read and the expert groups fused into `[experts, out, in]`
/// tensors first; the fused blob then rides the SAME adapter chain and
/// `load_checked` as every other import path. Source dtype is preserved by
/// the fuse (HF ships bf16) and cast to the backend float on load.
///
/// Budget note: the fused blob is the checkpoint's own size (~13.8 GB in bf16
/// for the 1B-7B) and the loaded f32 model is ~28 GB — size the target device.
///
/// # Errors
///
/// Returns an [`ImportError`] when `config.json` is missing, unreadable or
/// invalid, when the sibling tokenizer metadata contradicts it, when the
/// scratch file cannot be created or the shards cannot be read and fused,
/// or when the checked load finds the checkpoint incomplete or mismatched.
///
/// # Panics
///
/// Panics if the fuse wrote an empty payload (fewer than 9 bytes), which
/// the fuse contract rules out for a non-empty checkpoint.
pub fn load_from_dir(dir: &Path, device: &Device) -> Result<LoadedOlmoe, ImportError> {
    let cfg_path = required_file(dir, "config.json")?;
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| ImportError::Parse {
        file: cfg_path.clone(),
        reason: e.to_string(),
    })?;
    let config = OlmoeConfig::from_json_bytes(&cfg_bytes).map_err(|reason| ImportError::Parse {
        file: cfg_path,
        reason,
    })?;

    // Cross-check the sibling metadata before touching weights, same as the
    // dense loaders. `None` for the expected tool-call convention: Mummu ships
    // no hardcoded OLMoE `chat` renderer to contradict, so only the EOS and
    // added-token-id checks apply.
    let tokenizer_config =
        crate::tokenizer::validate_checkpoint_dir(dir, &config.eos_token_id.to_vec(), None)?;

    let num_experts = config.num_experts;
    // Fuse to a TEMP FILE, not to RAM. The in-memory fuse needs the whole
    // payload resident (13.8 GB for the 1B-7B) on top of the ~28 GB f32 model
    // the load then builds; streaming it to disk keeps the peak at the model
    // alone. The file is this process's to delete, and it is deleted whether
    // the load succeeds or fails.
    let fused = ScratchFile::new(dir)?;
    let bytes = fuse_checkpoint_to_file(
        dir,
        &|name| Some(olmoe_hf_fuse(name, num_experts)),
        fused.path(),
    )
    .map_err(|e| ImportError::Parse {
        file: dir.to_path_buf(),
        reason: e.to_string(),
    })?;
    assert!(bytes > 8, "a fused checkpoint yields a non-empty payload");

    let mut model = build(&config, !config.tie_word_embeddings, Experts::Fused, device);
    // The float dtype comes from the DEVICE — burn 0.22 keeps the element
    // type there as a runtime setting, not on a backend type. Creation sites
    // still name it explicitly rather than riding the unspecified default.
    let target_float = crate::backend::float_dtype(device);
    let mut store = install_remaps(
        SafetensorsStore::from_file(fused.path().to_path_buf())
            .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(target_float)))
            .allow_partial(true),
    );
    load_checked(&mut model, &mut store, dir)?;
    Ok(LoadedOlmoe {
        model,
        config,
        tokenizer_config,
        pool: None,
        graph: std::sync::OnceLock::new(),
    })
}

impl CausalLm for LoadedOlmoe {
    type Cache = Vec<LayerKv>;

    fn new_cache(&self) -> Self::Cache {
        (0..self.config.num_hidden_layers).map(|_| None).collect()
    }

    fn is_eos(&self, id: u32) -> bool {
        self.config.eos_token_id.contains(id)
    }

    fn forward(
        &self,
        new_ids: &[u32],
        past: usize,
        cache: &mut Self::Cache,
        device: &Device,
    ) -> Tensor<2> {
        crate::onboard::run::forward_kv(self.onboarded(), new_ids, past, cache, device)
    }

    fn forward_advance(&self, new_ids: &[u32], past: usize, cache: &mut Self::Cache, device: &Device) {
        crate::onboard::run::advance_kv(self.onboarded(), new_ids, past, cache, device);
    }
}

/// The hand-written forward the graph replaced — the parity reference.
#[cfg(test)]
impl LoadedOlmoe {
    fn forward_reference(&self, new_ids: &[u32], past: usize, cache: &mut Vec<LayerKv>, device: &Device) -> Tensor<2> {
        let t = new_ids.len();
        assert!(t >= 1, "OLMoE forward: need at least one token");
        assert!(
            cache.len() == self.config.num_hidden_layers,
            "OLMoE forward: cache has {} layers, model has {}",
            cache.len(),
            self.config.num_hidden_layers
        );
        let cfg = &self.config;
        let hd = cfg.head_dim();

        // Dtype pinned to the backend TYPE, never the per-device policy.
        let ids32: Vec<i32> = new_ids
            .iter()
            .map(|&i| i32::try_from(i).expect("token id fits i32"))
            .collect();
        let input = Tensor::<1, Int>::from_data(
            TensorData::new(ids32, [t]),
            (device, crate::backend::int_dtype(device)),
        )
        .reshape([1, t]);
        let mut x = crate::nn::kquant::embed(&self.model.embed_tokens, input); // [1, t, hidden]

        let (cos, sin) = rope_tables(t, past, hd, cfg.rope_theta, device);
        let mask = (t > 1).then(|| causal_mask(t, past, device));

        let shape = HeadShape {
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: hd,
        };
        for (li, (layer, kv)) in self.model.layers.iter().zip(cache.iter_mut()).enumerate() {
            let h = layer.input_layernorm.forward(x.clone());
            let h = layer
                .self_attn
                .forward(h, shape, &cos, &sin, mask.as_ref(), kv);
            x = x.add(h);
            let h2 = layer.post_attention_layernorm.forward(x.clone());
            x = x.add(layer.mlp.forward_next(
                h2,
                cfg.num_experts_per_tok,
                cfg.norm_topk_prob,
                self.pool.as_deref().map(|pool| (pool, li)),
                self.model.layers.get(li + 1).map(|l| &l.mlp),
            ));
        }
        let x = self.model.norm.forward(x);

        let last = super::logit_rows(x, cfg.hidden_size);
        debug_assert!(
            self.model.lm_head.is_some() != cfg.tie_word_embeddings,
            "lm_head presence must match the config's tie flag"
        );
        if let Some(head) = &self.model.lm_head {
            crate::nn::linear2(head, last) // [1, vocab]
        } else {
            let w = crate::nn::kquant::embed_table(&self.model.embed_tokens.weight); // [vocab, hidden]
            last.matmul(w.swap_dims(0, 1)) // [1, vocab]
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Speculative decoding through the shared driver equals plain greedy
    /// (routed MoE, batched verify rows).
    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config_without_eos();
        let m = LoadedOlmoe { model: build(&cfg, true, Experts::Fused, &device), config: cfg, tokenizer_config: None, pool: None, graph: std::sync::OnceLock::new() };
        let (drafted, kept) = crate::decode::spec_check::greedy_identical(&m, 40);
        assert!(drafted > 0, "prompt lookup must have drafted");
        eprintln!("olmoe toy: drafted {drafted}, kept {kept}");
    }
    use crate::gguf::{GgmlType, GgufTensorInfo};

    /// The graph forward (the checkpoint's own MoE as a graph node) is
    /// bit-identical to the hand-written one: prefill and decode.
    #[test]
    fn graph_forward_matches_reference() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let m = LoadedOlmoe { model: build(&cfg, true, Experts::Fused, &device), config: cfg, tokenizer_config: None, pool: None, graph: std::sync::OnceLock::new() };
        let v = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let prompt = [3u32, 14, 15, 9, 26];
        assert_eq!(v(m.forward_reference(&prompt, 0, &mut a, &device)), v(m.forward(&prompt, 0, &mut b, &device)));
        for (i, t) in [42u32, 5, 17].into_iter().enumerate() {
            assert_eq!(v(m.forward_reference(&[t], 5 + i, &mut a, &device)), v(m.forward(&[t], 5 + i, &mut b, &device)), "decode {i}");
        }
    }

    /// Real OLMoE Q4 (`MUMMU_OLMOE_GGUF`): hand-written forward vs graph.
    #[test]
    #[ignore = "needs MUMMU_OLMOE_GGUF"]
    fn real_graph_parity() {
        let path = std::path::PathBuf::from(std::env::var_os("MUMMU_OLMOE_GGUF").expect("MUMMU_OLMOE_GGUF"));
        let device = crate::backend::cpu_device();
        let m = load_from_gguf_quantized(&path, &device, crate::quant::QuantPolicy::Q4).unwrap();
        let (mut a, mut b) = (m.new_cache(), m.new_cache());
        let prompt: Vec<u32> = vec![50279, 29, 4537, 49651, 187, 1276, 310, 253, 5347, 273, 6181, 32, 187, 29, 93, 515, 5567, 49651, 187];
        crate::onboard::tests::real_parity("olmoe q4", &prompt, 8, |i, p| m.forward_reference(i, p, &mut a, &device), |i, p| m.forward(i, p, &mut b, &device));
    }

    /// A fused toy model ([`toy_config`]).
    pub(crate) fn toy_for_tests(device: &Device) -> LoadedOlmoe {
        let cfg = toy_config();
        LoadedOlmoe { model: build(&cfg, true, Experts::Fused, device), config: cfg, tokenizer_config: None, pool: None, graph: std::sync::OnceLock::new() }
    }

    /// A synthetic toy `MoE` config: 4 experts, top-2, MHA, untied head.
    fn toy_config() -> OlmoeConfig {
        OlmoeConfig {
            vocab_size: 64,
            hidden_size: 16,
            intermediate_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            num_experts: 4,
            num_experts_per_tok: 2,
            norm_topk_prob: false,
            rms_norm_eps: 1e-5,
            rope_theta: 1e4,
            rope_scaling: None,
            max_position_embeddings: Some(512),
            sliding_window: None,
            tie_word_embeddings: false,
            eos_token_id: EosIds::One(2),
        }
    }

    /// [`toy_config`] with no EOS id, for tests that need a decode to run its
    /// full `max_tokens`. The toy's weights are an unseeded random draw, and
    /// about one draw in 17 makes EOS (2) one of the first four greedy
    /// tokens, which stops the decode short of the bound.
    fn toy_config_without_eos() -> OlmoeConfig {
        OlmoeConfig {
            eos_token_id: EosIds::None,
            ..toy_config()
        }
    }

    #[test]
    fn config_parses_the_real_1b_7b_shape() {
        // The real OLMoE-1B-7B-0125-Instruct config.json shape.
        let json = br#"{
            "vocab_size": 50304, "hidden_size": 2048, "intermediate_size": 1024,
            "num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 16,
            "num_experts": 64, "num_experts_per_tok": 8, "norm_topk_prob": false,
            "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
            "tie_word_embeddings": false, "eos_token_id": 50279
        }"#;
        let cfg = OlmoeConfig::from_json_bytes(json).unwrap();
        assert_eq!(cfg.head_dim(), 128);
        assert_eq!(cfg.num_experts, 64);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert!(!cfg.norm_topk_prob);
        assert!(!cfg.tie_word_embeddings);
        assert!(cfg.eos_token_id.contains(50_279));
        assert!(cfg.rope_scaling.is_none() && cfg.sliding_window.is_none());
    }

    /// `OLMoE` has no `use_sliding_window` gate, so a declared window is a live
    /// one — the opposite of Qwen2.5's inert field, and the reason each family
    /// decides *enabled* for itself rather than sharing one guess.
    #[test]
    fn a_declared_window_is_live_in_a_family_without_the_gate() {
        let json = br#"{
            "vocab_size": 50304, "hidden_size": 2048, "intermediate_size": 1024,
            "num_hidden_layers": 16, "num_attention_heads": 16, "num_key_value_heads": 16,
            "num_experts": 64, "num_experts_per_tok": 8, "rms_norm_eps": 1e-05,
            "rope_theta": 10000.0, "max_position_embeddings": 4096, "sliding_window": 1024
        }"#;
        let err = OlmoeConfig::from_json_bytes(json).expect_err("a live window must refuse");
        assert!(err.contains("1024"), "{err}");
    }

    #[test]
    fn config_rejects_bad_expert_counts() {
        let mut cfg = toy_config();
        cfg.num_experts = 1;
        assert!(cfg.validate("test").is_err(), "one expert is not a mixture");
        let mut cfg = toy_config();
        cfg.num_experts_per_tok = 5;
        assert!(cfg.validate("test").is_err(), "top-k above expert count");
        let mut cfg = toy_config();
        cfg.num_experts_per_tok = 0;
        assert!(cfg.validate("test").is_err(), "zero top-k");
    }

    /// The load-bearing invariant: cached prefill+decode == one full forward,
    /// through the `MoE` layers and the projection-wide q/k norm.
    #[test]
    fn toy_model_cached_decode_matches_full_forward() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let loaded = LoadedOlmoe {
            model: build(&cfg, true, Experts::Fused, &device),
            config: cfg,
            tokenizer_config: None,
            pool: None,
            graph: std::sync::OnceLock::new(),
        };

        let prompt: Vec<u32> = vec![3, 14, 15, 9, 26];
        let mut cache = loaded.new_cache();
        let _ = loaded.forward(&prompt, 0, &mut cache, &device);
        let step = loaded
            .forward(&[42], prompt.len(), &mut cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let mut full_cache = loaded.new_cache();
        let all: Vec<u32> = prompt.iter().copied().chain([42]).collect();
        let full = loaded
            .forward(&all, 0, &mut full_cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert_eq!(step.len(), full.len());
        for (i, (c, f)) in step.iter().zip(&full).enumerate() {
            assert!((c - f).abs() < 1e-4, "logit {i}: cached {c} vs full {f}");
        }
    }

    /// One model, two expert storages: splitting a fused bank into
    /// per-expert `[in, out]` triples (what the quantized and pack loaders
    /// produce, minus the quantization) must not change the logits.
    #[test]
    fn per_expert_storage_matches_the_fused_bank() {
        use burn::module::Param;
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let fused = LoadedOlmoe {
            model: build(&cfg, true, Experts::Fused, &device),
            config: cfg.clone(),
            tokenizer_config: None,
            pool: None,
            graph: std::sync::OnceLock::new(),
        };
        let mut split = build(&cfg, true, Experts::PerExpert, &device);
        split.embed_tokens = fused.model.embed_tokens.clone();
        split.norm = fused.model.norm.clone();
        split.lm_head = fused.model.lm_head.clone();
        for (dst, src) in split.layers.iter_mut().zip(&fused.model.layers) {
            dst.self_attn = src.self_attn.clone();
            dst.input_layernorm = src.input_layernorm.clone();
            dst.post_attention_layernorm = src.post_attention_layernorm.clone();
            let MoeFfn::Fused(bank) = &src.mlp else {
                panic!("built fused")
            };
            *dst.mlp.router_mut() = bank.gate.clone();
            let member = |t: &Param<Tensor<3>>, e: usize| {
                let [_, out, inp] = t.dims();
                Param::from_tensor(t.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1))
            };
            for (e, slot) in dst.mlp.experts_mut().unwrap().iter_mut().enumerate() {
                slot.gate = member(&bank.experts.gate, e);
                slot.up = member(&bank.experts.up, e);
                slot.down = member(&bank.experts.down, e);
            }
        }
        let split = LoadedOlmoe {
            model: split,
            config: cfg,
            tokenizer_config: None,
            pool: None,
            graph: std::sync::OnceLock::new(),
        };
        let prompt = [3u32, 14, 15, 9, 26];
        let run = |m: &LoadedOlmoe| {
            let mut cache = m.new_cache();
            m.forward(&prompt, 0, &mut cache, &device)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };
        for (i, (a, b)) in run(&fused).iter().zip(&run(&split)).enumerate() {
            assert!((a - b).abs() < 1e-4, "logit {i}: fused {a} vs per-expert {b}");
        }
    }

    /// The pooled olmoe: lookahead prefetch and the miss split on a staging
    /// pool leave the logits unchanged; `auto_tune` offers every pooled knob
    /// (top-k, prefetch, miss split, hot placement) and keeps the output
    /// acceptable.
    #[test]
    fn pooled_olmoe_knobs_are_lossless_and_tunable() {
        use crate::nn::{DeviceExpert, ExpertExec};
        use crate::tier::{Precision, Tier};
        use std::sync::Arc;
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let fused = LoadedOlmoe {
            model: build(&cfg, true, Experts::Fused, &device),
            config: cfg.clone(),
            tokenizer_config: None,
            pool: None,
            graph: std::sync::OnceLock::new(),
        };
        let mut split = build(&cfg, true, Experts::PerExpert, &device);
        split.embed_tokens = fused.model.embed_tokens.clone();
        split.norm = fused.model.norm.clone();
        split.lm_head = fused.model.lm_head.clone();
        let mut rows: Vec<Vec<Arc<dyn ExpertExec>>> = Vec::new();
        for (dst, src) in split.layers.iter_mut().zip(&fused.model.layers) {
            dst.self_attn = src.self_attn.clone();
            dst.input_layernorm = src.input_layernorm.clone();
            dst.post_attention_layernorm = src.post_attention_layernorm.clone();
            let MoeFfn::Fused(bank) = &src.mlp else { panic!("built fused") };
            *dst.mlp.router_mut() = bank.gate.clone();
            let member = |t: &burn::module::Param<Tensor<3>>, e: usize| {
                let [_, out, inp] = t.dims();
                burn::module::Param::from_tensor(t.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1))
            };
            let tier = Tier { device: 0, precision: Precision::F32 };
            rows.push(
                (0..cfg.num_experts)
                    .map(|e| {
                        let w = ExpertWeights {
                            gate: member(&bank.experts.gate, e),
                            up: member(&bank.experts.up, e),
                            down: member(&bank.experts.down, e),
                        };
                        Arc::new(DeviceExpert::new(w, device.clone(), tier, 64)) as Arc<dyn ExpertExec>
                    })
                    .collect(),
            );
        }
        let pool = Arc::new(ExpertPool::new(rows));
        let pooled = LoadedOlmoe { model: split, config: cfg, tokenizer_config: None, pool: None, graph: std::sync::OnceLock::new() }
            .with_pool(Arc::clone(&pool));
        let prompt = [3u32, 14, 15, 9, 26];
        let run = |m: &LoadedOlmoe| {
            let mut cache = m.new_cache();
            m.forward(&prompt, 0, &mut cache, &device).into_data().try_to_vec::<f32>().unwrap()
        };
        let want = run(&fused);
        pool.set_prefetch(true);
        pool.set_miss_split(Some(device.clone()));
        for (i, (a, b)) in want.iter().zip(&run(&pooled)).enumerate() {
            assert!((a - b).abs() < 1e-4, "logit {i}: fused {a} vs pooled {b}");
        }
        assert!(pool.prediction_score().1 > 0, "lookahead predicted");
        pool.set_prefetch(false);
        pool.set_miss_split(None);

        let tmp = std::env::temp_dir().join(format!("mummu-olmoe-knobs-{}", std::process::id()));
        crate::persist::set_dir(tmp.clone());
        let picks = pooled.auto_tune("toy", prompt.to_vec(), &device).unwrap();
        let gpu = usize::from(crate::auto::accelerator(&device).is_some());
        assert_eq!(picks.len(), 4 + gpu, "top-k, prefetch, miss split, hot placement (+ gpu placement)");
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn projection_qk_norm_spans_the_whole_projection() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let model = build(&cfg, true, Experts::Fused, &device);
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        assert_eq!(
            model.layers[0]
                .self_attn
                .q_norm
                .as_ref()
                .unwrap()
                .gamma
                .dims(),
            [q_dim],
            "OLMoE q_norm must span num_heads * head_dim, not head_dim"
        );
    }

    /// A synthetic in-memory GGUF header shaped like a small `olmoe` file.
    fn toy_gguf() -> GgufFile {
        let meta = |k: &str, v: GgufValue| (k.to_string(), v);
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata: vec![
                meta("general.architecture", GgufValue::Str("olmoe".into())),
                meta("olmoe.embedding_length", GgufValue::U32(16)),
                meta("olmoe.block_count", GgufValue::U32(2)),
                meta("olmoe.feed_forward_length", GgufValue::U32(8)),
                meta("olmoe.attention.head_count", GgufValue::U32(4)),
                meta("olmoe.attention.head_count_kv", GgufValue::U32(4)),
                meta("olmoe.expert_count", GgufValue::U32(4)),
                meta("olmoe.expert_used_count", GgufValue::U32(2)),
                meta(
                    "olmoe.attention.layer_norm_rms_epsilon",
                    GgufValue::F32(1e-5),
                ),
                meta("olmoe.rope.freq_base", GgufValue::F32(1e4)),
                meta("tokenizer.ggml.eos_token_id", GgufValue::U32(2)),
            ],
            tensors: vec![
                GgufTensorInfo {
                    name: "token_embd.weight".into(),
                    dims: vec![16, 64], // ggml order: [hidden, vocab]
                    dtype: GgmlType::F32,
                    offset: 0,
                },
                GgufTensorInfo {
                    name: "output.weight".into(),
                    dims: vec![16, 64],
                    dtype: GgmlType::F32,
                    offset: 4096,
                },
            ],
            alignment: 32,
            data_offset: 0,
            // Single-file fixture: no split set behind it.
            shards: Vec::new(),
        }
    }

    #[test]
    fn config_from_gguf_reads_expert_metadata() {
        let cfg = OlmoeConfig::from_gguf(&toy_gguf()).expect("parses");
        assert_eq!(cfg.num_experts, 4);
        assert_eq!(cfg.num_experts_per_tok, 2);
        assert_eq!(cfg.intermediate_size, 8);
        assert!(!cfg.norm_topk_prob);
        assert!(!cfg.tie_word_embeddings); // output.weight present → untied
        assert!(cfg.eos_token_id.contains(2));
    }

    #[test]
    fn config_from_gguf_prefers_expert_feed_forward_length() {
        let mut f = toy_gguf();
        f.metadata.push((
            "olmoe.expert_feed_forward_length".into(),
            GgufValue::U32(12),
        ));
        assert_eq!(OlmoeConfig::from_gguf(&f).unwrap().intermediate_size, 12);
    }

    #[test]
    fn config_from_gguf_fails_loudly_on_missing_keys_and_wrong_arch() {
        let mut f = toy_gguf();
        f.metadata.retain(|(k, _)| k != "olmoe.expert_count");
        assert!(
            OlmoeConfig::from_gguf(&f)
                .unwrap_err()
                .contains("expert_count")
        );

        let mut f = toy_gguf();
        f.metadata[0].1 = GgufValue::Str("qwen3".into());
        assert!(OlmoeConfig::from_gguf(&f).is_err());
    }

    #[test]
    fn gguf_names_map_router_and_fused_expert_banks() {
        assert_eq!(
            olmoe_gguf_name("blk.0.ffn_gate_inp.weight").as_deref(),
            Some("model.layers.0.mlp.gate.weight")
        );
        // Fused expert banks are raw params — no `.weight` suffix.
        assert_eq!(
            olmoe_gguf_name("blk.3.ffn_gate_exps.weight").as_deref(),
            Some("model.layers.3.mlp.experts.gate")
        );
        assert_eq!(
            olmoe_gguf_name("blk.15.ffn_down_exps.weight").as_deref(),
            Some("model.layers.15.mlp.experts.down")
        );
        assert_eq!(
            olmoe_gguf_name("blk.1.attn_q_norm.weight").as_deref(),
            Some("model.layers.1.self_attn.q_norm.weight")
        );
        assert_eq!(
            olmoe_gguf_name("output.weight").as_deref(),
            Some("lm_head.weight")
        );
        // A dense FFN tensor is not part of this architecture — loud None.
        assert_eq!(olmoe_gguf_name("blk.0.ffn_gate.weight"), None);
        assert_eq!(olmoe_gguf_name("rope_freqs.weight"), None);
    }

    #[tokio::test]
    async fn greedy_generate_respects_max_tokens_bound() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config_without_eos();
        let loaded = LoadedOlmoe {
            model: build(&cfg, true, Experts::Fused, &device),
            config: cfg,
            tokenizer_config: None,
            pool: None,
            graph: std::sync::OnceLock::new(),
        };
        let out = loaded
            .greedy_generate(&[1, 2, 3], 4, &device)
            .await
            .unwrap();
        // With no EOS to end the decode early, only the bound can stop it.
        assert_eq!(out.len(), 4);
    }

    /// The HF per-expert projections fuse onto EXACTLY the module names the
    /// GGUF path renames its pre-fused banks to. Both import paths must land
    /// on the same params, or one of them is loading a different model.
    #[test]
    fn hf_expert_fusion_targets_match_the_gguf_names() {
        for (projection, ggml) in [
            ("gate", "ffn_gate_exps"),
            ("up", "ffn_up_exps"),
            ("down", "ffn_down_exps"),
        ] {
            let hf = format!("model.layers.3.mlp.experts.7.{projection}_proj.weight");
            let expected = olmoe_gguf_name(&format!("blk.3.{ggml}.weight")).unwrap();
            assert_eq!(
                olmoe_hf_fuse(&hf, 64),
                Fuse::Stack {
                    target: expected,
                    index: 7,
                    count: 64,
                },
                "{projection}: safetensors and GGUF must fuse to the same param"
            );
        }
    }

    /// Non-expert tensors pass through untouched — the `install_remaps` chain
    /// does the HF→module renaming downstream, same as the dense loaders.
    #[test]
    fn non_expert_tensors_pass_through_by_name() {
        for name in [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.input_layernorm.weight",
            // The ROUTER is a plain Linear, not part of the expert bank —
            // fusing it would be a silent disaster.
            "model.layers.0.mlp.gate.weight",
        ] {
            assert_eq!(
                olmoe_hf_fuse(name, 64),
                Fuse::Keep(name.to_string()),
                "{name} must pass through"
            );
        }
    }

    /// The expert index is parsed as a NUMBER, so the fuse plan can order the
    /// bank numerically; `experts.10` must not be read as expert 1.
    #[test]
    fn expert_index_is_parsed_numerically() {
        let at = |i: usize| match olmoe_hf_fuse(
            &format!("model.layers.0.mlp.experts.{i}.gate_proj.weight"),
            64,
        ) {
            Fuse::Stack { index, .. } => index,
            other => panic!("expected a Stack, got {other:?}"),
        };
        assert_eq!(at(0), 0);
        assert_eq!(at(1), 1);
        assert_eq!(at(10), 10);
        assert_eq!(at(63), 63);
        // A non-numeric member is not an expert projection at all.
        assert_eq!(
            olmoe_hf_fuse("model.layers.0.mlp.experts.x.gate_proj.weight", 64),
            Fuse::Keep("model.layers.0.mlp.experts.x.gate_proj.weight".to_string())
        );
    }
}

// ===========================================================================
// Per-expert import (keep-quantized GGUF, `.mummu` packs, tiered pools):
// the same `Olmoe`, its experts as independent (quantized) weight triples
// computed through `SparseMoePerExpert`'s routed forward. The loaders below
// assign tensor by tensor into a `build(.., Experts::PerExpert, ..)` skeleton.
// ===========================================================================

/// Resolve a `model.layers.{L}.{field}` path of the quantized variant to
/// its layer and the field name within it.
fn q_layer_field<'m, 'p>(
    model: &'m mut Olmoe,
    path: &'p str,
    parse: &dyn Fn(String) -> ImportError,
) -> Result<(&'m mut DecoderLayer, &'p str), ImportError> {
    let rest = path
        .strip_prefix("model.layers.")
        .ok_or_else(|| parse(format!("unknown path '{path}'")))?;
    let (layer, field) = rest
        .split_once('.')
        .ok_or_else(|| parse(format!("bad layer path '{path}'")))?;
    let layer: usize = layer
        .parse()
        .map_err(|_| parse(format!("bad layer '{path}'")))?;
    let l = model
        .layers
        .get_mut(layer)
        .ok_or_else(|| parse(format!("layer {layer} out of range")))?;
    Ok((l, field))
}

/// Assign one float per-layer tensor of the quantized variant by its HF
/// field name. `norm_vec` and `linear` materialize `source` the way the
/// loader's format provides it (a norm's gamma vector, a Linear's
/// `[in, out]` weight); only the one the field needs runs.
fn assign_q_layer_field<S>(
    l: &mut DecoderLayer,
    field: &str,
    source: S,
    norm_vec: impl FnOnce(S) -> Result<Tensor<1>, ImportError>,
    linear: impl FnOnce(S) -> Result<Tensor<2>, ImportError>,
    parse: &dyn Fn(String) -> ImportError,
) -> Result<(), ImportError> {
    use burn::module::Param;
    match field {
        "input_layernorm.weight" => {
            l.input_layernorm.gamma = Param::from_tensor(norm_vec(source)?);
        }
        "post_attention_layernorm.weight" => {
            l.post_attention_layernorm.gamma = Param::from_tensor(norm_vec(source)?);
        }
        "self_attn.q_proj.weight" => {
            l.self_attn.q_proj.weight = Param::from_tensor(linear(source)?);
        }
        "self_attn.k_proj.weight" => {
            l.self_attn.k_proj.weight = Param::from_tensor(linear(source)?);
        }
        "self_attn.v_proj.weight" => {
            l.self_attn.v_proj.weight = Param::from_tensor(linear(source)?);
        }
        "self_attn.o_proj.weight" => {
            l.self_attn.o_proj.weight = Param::from_tensor(linear(source)?);
        }
        "self_attn.q_norm.weight" => {
            let qn = l.self_attn.q_norm.as_mut().expect("qk norm built");
            qn.gamma = Param::from_tensor(norm_vec(source)?);
        }
        "self_attn.k_norm.weight" => {
            let kn = l.self_attn.k_norm.as_mut().expect("qk norm built");
            kn.gamma = Param::from_tensor(norm_vec(source)?);
        }
        "mlp.gate.weight" => l.mlp.router_mut().weight = Param::from_tensor(linear(source)?),
        unknown => return Err(parse(format!("unknown layer field '{unknown}'"))),
    }
    Ok(())
}

/// Split one fused GGUF expert bank (`blk.{L}.ffn_{gate,up,down}_exps.weight`,
/// `[experts, out, in]`) into its members and quantize each independently
/// per `policy`, on `device`. `Ok(false)` when `name` is not a bank.
fn assign_gguf_bank(
    f: &GgufFile,
    name: &str,
    dims_rev: &[usize],
    model: &mut Olmoe,
    num_experts: usize,
    policy: crate::quant::QuantPolicy,
    device: &Device,
) -> Result<bool, String> {
    use burn::module::Param;
    let Some(bank_field) = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(_, field)| match field {
            "ffn_gate_exps.weight" => Some("gate"),
            "ffn_up_exps.weight" => Some("up"),
            "ffn_down_exps.weight" => Some("down"),
            _ => None,
        })
    else {
        return Ok(false);
    };
    let layer: usize = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(l, _)| l.parse().ok())
        .ok_or_else(|| format!("bad bank layer in '{name}'"))?;
    let &[e, out, inp] = dims_rev else {
        return Err(format!("expert bank must be 3-D, got {dims_rev:?}"));
    };
    if e != num_experts {
        return Err(format!(
            "bank '{name}' has {e} experts, config says {num_experts}"
        ));
    }
    let experts = model
        .layers
        .get_mut(layer)
        .ok_or_else(|| format!("layer {layer} out of range"))?
        .mlp
        .experts_mut()
        .ok_or("expert bank assigned to a fused layer")?;
    // A k-quant bank keeps the file's own blocks: one native site per
    // member (the same path qwen35's routed experts and every dense
    // k-quant linear take), tuned by the `weights-precision` knob under the
    // file's weights id. No f32 expansion of the bank, no Q8 re-pack.
    let native = crate::nn::kquant::supported(device) && !crate::import::float_load();
    if let Some(kind) = f.tensor(name).and_then(|i| crate::nn::kquant::Kind::of(i.dtype)).filter(|_| native) {
        let raw = f.read_tensor_raw(name).map_err(|err| err.to_string())?;
        let per = raw.len() / e;
        let group = crate::auto::file_id(&f.path);
        for (expert, slot) in experts.iter_mut().enumerate() {
            let w = crate::nn::kquant::KQuantWeight::new(kind, out, inp, raw[expert * per..(expert + 1) * per].to_vec())
                .ok_or_else(|| format!("{name}: expert {expert} is not whole {kind:?} blocks"))?;
            let p = crate::nn::kquant::param(w, device, &group);
            match bank_field {
                "gate" => slot.gate = p,
                "up" => slot.up = p,
                _ => slot.down = p,
            }
        }
        return Ok(true);
    }
    let values = f.read_tensor_f32(name).map_err(|err| err.to_string())?;
    let stride = out * inp;
    // Members re-pack independently: one per core, same bytes as serial.
    let packed: Vec<Tensor<2>> = {
        use rayon::prelude::*;
        (0..e)
            .into_par_iter()
            .map(|expert| crate::import::packed_or_float(&values[expert * stride..(expert + 1) * stride], out, inp, policy, device)) // [in, out]
            .collect()
    };
    for (expert, w) in packed.into_iter().enumerate() {
        let slot = &mut experts[expert];
        match bank_field {
            "gate" => slot.gate = Param::from_tensor(w),
            "up" => slot.up = Param::from_tensor(w),
            _ => slot.down = Param::from_tensor(w),
        }
    }
    Ok(true)
}

/// The level to read a pack entry at: `wanted` when the entry stores it,
/// else the highest level it does store.
fn stored_level(
    entry: &crate::pack::TensorEntry,
    wanted: crate::pack::Precision,
) -> crate::pack::Precision {
    if entry.precisions.contains_key(&wanted) {
        wanted
    } else {
        *entry
            .precisions
            .keys()
            .max()
            .expect("pack entries store a level")
    }
}

/// Assign one expert projection of a pack (`Role::Expert`, addressed by
/// `slot_at = (layer, index, proj)`) to the quantized variant's slot, read
/// at `level`.
fn assign_pack_expert(
    pack: &crate::pack::Pack,
    entry: &crate::pack::TensorEntry,
    level: crate::pack::Precision,
    slot_at: (usize, usize, &str),
    model: &mut Olmoe,
    device: &Device,
) -> Result<(), String> {
    use burn::module::Param;
    let (layer, index, proj) = slot_at;
    // Experts are float-or-quantized 2-D [in, out] at the chosen level.
    let t = pack.tensor::<2>(entry, level, device)?;
    let slot = model
        .layers
        .get_mut(layer)
        .ok_or_else(|| format!("layer {layer} out of range"))?
        .mlp
        .experts_mut()
        .ok_or("expert assigned to a fused layer")?
        .get_mut(index)
        .ok_or_else(|| format!("expert {index} out of range"))?;
    match proj {
        "gate" => slot.gate = Param::from_tensor(t),
        "up" => slot.up = Param::from_tensor(t),
        "down" => slot.down = Param::from_tensor(t),
        other => return Err(format!("unknown expert proj '{other}'")),
    }
    Ok(())
}

/// Assign one float GGUF tensor of the quantized variant (everything but
/// the expert banks), routed by the proven name table.
fn assign_gguf_float(
    f: &GgufFile,
    name: &str,
    dims_rev: &[usize],
    model: &mut Olmoe,
    device: &Device,
    policy: crate::quant::QuantPolicy,
    parse: &dyn Fn(String) -> ImportError,
) -> Result<(), ImportError> {
    use burn::module::Param;
    let dtype = crate::backend::float_dtype(device);
    let dev_tensor2 = |values: Vec<f32>, shape: [usize; 2]| {
        Tensor::<2>::from_data(TensorData::new(values, shape), (device, dtype))
    };
    let dev_tensor1 = |values: Vec<f32>, n: usize| {
        Tensor::<1>::from_data(TensorData::new(values, [n]), (device, dtype))
    };
    // A float linear weight from GGUF's [out, in] into Linear's [in, out].
    let linear_f32 = |values: Vec<f32>, dims_rev: &[usize]| -> Result<Tensor<2>, ImportError> {
        let &[out, inp] = dims_rev else {
            return Err(parse(format!(
                "linear weight must be 2-D, got {dims_rev:?}"
            )));
        };
        Ok(dev_tensor2(values, [out, inp]).swap_dims(0, 1))
    };
    let mapped =
        olmoe_gguf_name(name).ok_or_else(|| parse(format!("unmapped tensor name '{name}'")))?;
    // Attention and the head stay packed at the load policy; the router
    // (it picks experts: a rounding there changes the route, not just a
    // value) stays float.
    let keep_packed = mapped.contains("self_attn.") || mapped == "lm_head.weight";
    let linear_f32 = |values: Vec<f32>, dims_rev: &[usize]| -> Result<Tensor<2>, ImportError> {
        if keep_packed {
            crate::import::linear_weight(values, dims_rev, policy, device).map_err(parse)
        } else {
            linear_f32(values, dims_rev)
        }
    };
    let values = f.read_tensor_f32(name).map_err(|e| parse(e.to_string()))?;
    match mapped.as_str() {
        "model.embed_tokens.weight" => {
            let &[v, h] = dims_rev else {
                return Err(parse("embedding must be 2-D".into()));
            };
            model.embed_tokens.weight = Param::from_tensor(dev_tensor2(values, [v, h]));
        }
        "model.norm.weight" => {
            model.norm.gamma = Param::from_tensor(dev_tensor1(values, dims_rev[0]));
        }
        "lm_head.weight" => {
            let head = model
                .lm_head
                .as_mut()
                .ok_or_else(|| parse("output.weight on a tied model".into()))?;
            head.weight = Param::from_tensor(linear_f32(values, dims_rev)?);
        }
        other => {
            let (l, field) = q_layer_field(model, other, parse)?;
            assign_q_layer_field(
                l,
                field,
                values,
                |values| Ok(dev_tensor1(values, dims_rev[0])),
                |values| linear_f32(values, dims_rev),
                parse,
            )?;
        }
    }
    Ok(())
}

/// Assign one float pack tensor of the quantized variant (everything but
/// the experts), routed by the proven name table. Attention, router and
/// head stay float here; a pack's linears are already `[in, out]`.
fn assign_pack_float(
    pack: &crate::pack::Pack,
    entry: &crate::pack::TensorEntry,
    model: &mut Olmoe,
    device: &Device,
    parse: &dyn Fn(String) -> ImportError,
) -> Result<(), ImportError> {
    use burn::module::Param;
    let dtype = crate::backend::float_dtype(device);
    let vec1 = |values: Vec<f32>, n: usize| {
        Tensor::<1>::from_data(TensorData::new(values, [n]), (device, dtype))
    };
    let lin = |entry: &crate::pack::TensorEntry| -> Result<Tensor<2>, ImportError> {
        pack.tensor::<2>(entry, crate::pack::Precision::F32, device)
            .or_else(|_| pack.tensor::<2>(entry, crate::pack::Precision::F16, device))
            .map_err(parse)
    };
    let mapped = olmoe_gguf_name(&entry.name)
        .ok_or_else(|| parse(format!("unmapped pack tensor '{}'", entry.name)))?;
    match mapped.as_str() {
        "model.embed_tokens.weight" => {
            model.embed_tokens.weight = Param::from_tensor(lin(entry)?);
        }
        "model.norm.weight" => {
            model.norm.gamma =
                Param::from_tensor(vec1(pack.read_f32(entry).map_err(parse)?, entry.shape[0]));
        }
        "lm_head.weight" => {
            let head = model
                .lm_head
                .as_mut()
                .ok_or_else(|| parse("output.weight on a tied model".into()))?;
            head.weight = Param::from_tensor(lin(entry)?);
        }
        other => {
            let (l, field) = q_layer_field(model, other, parse)?;
            let n = entry.shape[0];
            assign_q_layer_field(
                l,
                field,
                entry,
                |entry: &crate::pack::TensorEntry| -> Result<Tensor<1>, ImportError> {
                    Ok(vec1(pack.read_f32(entry).map_err(parse)?, n))
                },
                lin,
                parse,
            )?;
        }
    }
    Ok(())
}

/// **Streaming** GGUF import with per-expert keep-quantized experts.
///
/// Each fused bank is read once, split into its `num_experts` contiguous
/// members, and every member is **re-quantized independently** (its own
/// block scales) per `policy`. Peak memory = the finished model plus one
/// f32 bank.
///
/// # Errors
///
/// Returns an [`ImportError`] when the file cannot be opened or parsed as
/// a GGUF, when its metadata fails [`OlmoeConfig::from_gguf`], when a
/// tensor's dims or name do not fit the architecture (an unmapped name, a
/// bank that is not 3-D or has the wrong expert count, a layer index out of
/// range, `output.weight` on a tied model), when a tensor cannot be read,
/// or when the tensor count does not match what the architecture needs.
///
/// # Panics
///
/// Panics if a layer's q/k norm is absent while its weight is assigned —
/// impossible, since the skeleton builds every layer with both norms.
pub fn load_from_gguf_quantized(
    path: &Path,
    device: &Device,
    policy: crate::quant::QuantPolicy,
) -> Result<LoadedOlmoe, ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: path.to_path_buf(),
        reason,
    };
    let f = GgufFile::open(path).map_err(|e| parse(e.to_string()))?;
    let config = OlmoeConfig::from_gguf(&f).map_err(parse)?;
    let untied = f.tensor("output.weight").is_some();
    let mut model = build(&config, untied, Experts::PerExpert, device);

    // The counted bar for the OLMoE streaming import. One line per tensor,
    // three relaxed stores each — see `crate::progress`. Bytes are the GGUF's
    // own on-disk sizes, so the rate reported is the disk's and not the f32
    // expansion's.
    crate::progress::begin(
        crate::progress::Phase::Loading,
        f.tensors.len() as u64,
        crate::progress::Unit::Tensors,
    );
    let mut assigned = 0usize;
    let mut bytes_read = 0u64;
    for info in &f.tensors {
        crate::progress::advance(assigned as u64, bytes_read);
        bytes_read += info.byte_len();
        let dims_rev = info
            .dims
            .iter()
            .rev()
            .map(|&d| usize::try_from(d))
            .collect::<Result<Vec<usize>, _>>()
            .map_err(|_| {
                parse(format!(
                    "tensor '{}' has a dim beyond usize: {:?}",
                    info.name, info.dims
                ))
            })?;
        let name = &info.name;

        // The fused banks: split into per-expert members, quantize each.
        if assign_gguf_bank(
            &f,
            name,
            &dims_rev,
            &mut model,
            config.num_experts,
            policy,
            device,
        )
        .map_err(parse)?
        {
            assigned += 1;
            continue;
        }

        // Everything else is float, routed by the proven name table.
        assign_gguf_float(&f, name, &dims_rev, &mut model, device, policy, &parse)?;
        assigned += 1;
    }
    crate::progress::advance(assigned as u64, bytes_read);

    // 6 attention + 2 norms + 1 router + 3 banks per layer, plus embedding,
    // final norm, and the untied head.
    let expected = config.num_hidden_layers * 12 + 2 + usize::from(untied);
    if assigned != expected {
        return Err(parse(format!(
            "GGUF supplied {assigned} tensors, the architecture needs {expected}"
        )));
    }
    Ok(LoadedOlmoe {
        model,
        config,
        tokenizer_config: None,
        pool: None,
        graph: std::sync::OnceLock::new(),
    })
}

/// How each GGUF tensor enters a `.mummu` pack: expert banks split per
/// member, attention/router/head as linears, norms as vectors.
#[must_use]
pub fn pack_actions(info: &GgufTensorInfo) -> Option<crate::pack::ImportAction> {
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
    Some(match field {
        "ffn_gate_exps.weight" => A::ExpertBank {
            layer,
            proj: "gate".into(),
        },
        "ffn_up_exps.weight" => A::ExpertBank {
            layer,
            proj: "up".into(),
        },
        "ffn_down_exps.weight" => A::ExpertBank {
            layer,
            proj: "down".into(),
        },
        "attn_norm.weight" | "ffn_norm.weight" | "attn_q_norm.weight" | "attn_k_norm.weight" => {
            A::Vector
        }
        "attn_q.weight"
        | "attn_k.weight"
        | "attn_v.weight"
        | "attn_output.weight"
        | "ffn_gate_inp.weight" => A::Linear,
        _ => return None,
    })
}

/// Load `OLMoE` with per-expert (typically quantized) experts from a `.mummu` pack; `choose` picks
/// each tensor's precision (experts are separate entries — the tiering hook).
///
/// # Errors
///
/// Returns an [`ImportError`] when the pack cannot be opened or its header
/// fails [`OlmoeConfig::from_gguf`], when a tensor cannot be materialized
/// at its level, when an entry's name, role or layer does not fit the
/// architecture, or when the tensor count does not match what the
/// architecture needs.
pub fn load_from_pack(
    dir: &Path,
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
) -> Result<LoadedOlmoe, ImportError> {
    load_from_pack_inner(dir, device, choose, true)
}

fn load_from_pack_inner(
    dir: &Path,
    device: &Device,
    choose: &dyn Fn(&crate::pack::TensorEntry) -> crate::pack::Precision,
    with_experts: bool,
) -> Result<LoadedOlmoe, ImportError> {
    use crate::pack::{Pack, Role};

    let parse = |reason: String| ImportError::Parse {
        file: dir.to_path_buf(),
        reason,
    };
    let pack = Pack::open(dir).map_err(parse)?;
    let header = pack.header().map_err(parse)?;
    let config = OlmoeConfig::from_gguf(&header).map_err(parse)?;
    let untied = pack.entry("output.weight").is_some();
    let mut model = build(&config, untied, Experts::PerExpert, device);

    // The counted bar for the OLMoE pack path. The denominator is what THIS
    // pass will assign, not what the pack holds: `load_trunk_from_pack`
    // leaves every expert to the pool, and counting experts it is going to
    // skip would park the bar at 3% for a load that finished.
    let will_assign = pack
        .manifest
        .tensors
        .iter()
        .filter(|e| with_experts || !matches!(e.role, Role::Expert { .. }))
        .count();
    crate::progress::begin(
        crate::progress::Phase::Loading,
        will_assign as u64,
        crate::progress::Unit::Tensors,
    );
    let mut assigned = 0usize;
    for entry in &pack.manifest.tensors {
        // Experts: addressed by role, not by name.
        if let Role::Expert { layer, index, proj } = &entry.role {
            if !with_experts {
                continue; // a pool serves them
            }
            let level = stored_level(entry, choose(entry));
            assign_pack_expert(
                &pack,
                entry,
                level,
                (*layer, *index, proj.as_str()),
                &mut model,
                device,
            )
            .map_err(parse)?;
            assigned += 1;
            crate::progress::advance(assigned as u64, pack.bytes_read());
            continue;
        }
        assign_pack_float(&pack, entry, &mut model, device, &parse)?;
        assigned += 1;
        crate::progress::advance(assigned as u64, pack.bytes_read());
    }
    // 9 non-bank tensors per layer + 3 banks × experts, plus embed, norm, head.
    let per_layer = if with_experts {
        9 + 3 * config.num_experts
    } else {
        9
    };
    let expected = config.num_hidden_layers * per_layer + 2 + usize::from(untied);
    if assigned != expected {
        return Err(parse(format!(
            "pack supplied {assigned} tensors, the architecture needs {expected}"
        )));
    }
    Ok(LoadedOlmoe {
        model,
        config,
        tokenizer_config: None,
        pool: None,
        graph: std::sync::OnceLock::new(),
    })
}

/// The experts of a pack, in the tier planner's flat order
/// (`layer * num_experts + index`).
///
/// Each entry sums its three projections' resident bytes per stored level
/// (values + scales; float levels as the f32 a float backend holds).
///
/// # Errors
///
/// Returns an error when the pack header cannot be read or fails
/// [`OlmoeConfig::from_gguf`], or when an expert entry addresses a
/// `(layer, index)` outside what the config declares.
pub fn pack_expert_costs(pack: &crate::pack::Pack) -> Result<Vec<crate::tier::ExpertCost>, String> {
    use crate::pack::{Precision, Role};
    let header = pack.header()?;
    let config = OlmoeConfig::from_gguf(&header)?;
    let n = config.num_hidden_layers * config.num_experts;
    let mut costs = vec![crate::tier::ExpertCost::default(); n];
    for entry in &pack.manifest.tensors {
        let Role::Expert { layer, index, .. } = &entry.role else {
            continue;
        };
        let flat = layer * config.num_experts + index;
        let numel: u64 = entry.shape.iter().product::<usize>() as u64;
        let cost = costs.get_mut(flat).ok_or_else(|| {
            format!("expert ({layer}, {index}) outside the {n} the config declares")
        })?;
        for (&p, blob) in &entry.precisions {
            let bytes = match p {
                Precision::Q2 | Precision::Q4 | Precision::Q8 => blob.values_len + blob.scales_len,
                Precision::F16 | Precision::F32 => numel * 4,
            };
            *cost.bytes.entry(p).or_insert(0) += bytes;
        }
    }
    Ok(costs)
}

/// One expert's three projections from a pack at `precision`, on `device`,
/// as a tier-tagged [`crate::nn::DeviceExpert`]. The planner's hot-swap
/// path: load the replacement, then swap it into the pool.
///
/// # Errors
///
/// Returns an error when a projection cannot be materialized at its level,
/// when an expert entry names an unknown projection, or when the pack lacks
/// one of the three projections of `(layer, index)`.
///
/// # Panics
///
/// Panics if a pack entry stores no precision level at all, which the pack
/// format rules out.
pub fn load_expert_from_pack(
    pack: &crate::pack::Pack,
    layer: usize,
    index: usize,
    tier: crate::tier::Tier,
    device: &Device,
) -> Result<crate::nn::DeviceExpert, String> {
    use crate::nn::ExpertWeights;
    use crate::pack::{Precision, Role};
    use burn::module::Param;
    let mut gate = None;
    let mut up = None;
    let mut down = None;
    let mut bytes = 0u64;
    for entry in &pack.manifest.tensors {
        let Role::Expert {
            layer: l,
            index: i,
            proj,
        } = &entry.role
        else {
            continue;
        };
        if *l != layer || *i != index {
            continue;
        }
        let precision = stored_level(entry, tier.precision);
        let blob = entry.precisions[&precision];
        bytes += match precision {
            Precision::Q2 | Precision::Q4 | Precision::Q8 => blob.values_len + blob.scales_len,
            Precision::F16 | Precision::F32 => entry.shape.iter().product::<usize>() as u64 * 4,
        };
        let t = Param::from_tensor(pack.tensor::<2>(entry, precision, device)?);
        match proj.as_str() {
            "gate" => gate = Some(t),
            "up" => up = Some(t),
            "down" => down = Some(t),
            other => return Err(format!("unknown expert proj '{other}'")),
        }
    }
    let (Some(gate), Some(up), Some(down)) = (gate, up, down) else {
        return Err(format!(
            "pack is missing projections of expert ({layer}, {index})"
        ));
    };
    Ok(crate::nn::DeviceExpert {
        native_ok: std::sync::atomic::AtomicBool::new(true),
        weights: ExpertWeights { gate, up, down },
        device: device.clone(),
        tier,
        bytes,
    })
}

/// Load everything **but** the experts from a pack (they stay `[1, 1]`
/// placeholders) — the trunk of a pooled model. Attach the pool with
/// [`LoadedOlmoe::with_pool`].
///
/// # Errors
///
/// The same conditions as [`load_from_pack`], minus anything about the
/// expert entries it skips.
pub fn load_trunk_from_pack(dir: &Path, device: &Device) -> Result<LoadedOlmoe, ImportError> {
    // Attention and head read packed Q8 when the pack stores it (a
    // quantized source's are; a float source's pack has only f32, which
    // `stored_level` then reads). The router and float roles stay f32.
    load_from_pack_inner(
        dir,
        device,
        &|e| {
            if e.role == crate::pack::Role::Linear && !e.name.contains("ffn_gate_inp") {
                crate::pack::Precision::Q8
            } else {
                crate::pack::Precision::F32
            }
        },
        false,
    )
}

impl LoadedOlmoe {
    /// A per-expert model's experts moved into one shared
    /// [`crate::nn::ExpertPool`] (one resident [`crate::nn::DeviceExpert`]
    /// per expert, at the precision it was loaded at — no re-rounding), so
    /// the pool's knobs (top-k, prefetch, placement) apply. A fused or
    /// already-pooled model is returned as is.
    #[must_use]
    pub fn pooled(self) -> Self {
        if self.pool.is_some() || !self.model.layers.iter().all(|l| matches!(l.mlp, MoeFfn::PerExpert(_))) {
            return self;
        }
        let rows = self.expert_rows();
        self.with_pool(std::sync::Arc::new(crate::nn::ExpertPool::new(rows)))
    }

    /// Route every layer's expert compute through `pool`.
    ///
    /// # Panics
    ///
    /// Panics if `pool`'s layer count or experts-per-layer differ from
    /// this model's config, or if the model's experts are a fused bank
    /// (only a per-expert load can hand its experts to a pool).
    #[must_use]
    pub fn with_pool(mut self, pool: std::sync::Arc<crate::nn::ExpertPool>) -> Self {
        assert_eq!(
            pool.num_layers(),
            self.config.num_hidden_layers,
            "expert pool layer count must match the model"
        );
        assert_eq!(
            pool.experts_per_layer(),
            self.config.num_experts,
            "expert pool width must match the model"
        );
        assert!(
            self.model
                .layers
                .iter()
                .all(|l| matches!(l.mlp, MoeFfn::PerExpert(_))),
            "an expert pool needs a per-expert model (pack or quantized GGUF load)"
        );
        self.pool = Some(pool);
        self.graph = std::sync::OnceLock::new();
        self
    }

    /// Let [`crate::auto::tune_knobs`] pick, by sample quality and measured
    /// speed, the pooled `MoE` knobs ([`crate::auto::pooled_moe_knobs`]):
    /// routed top-k (lossy), and for a staging pool lookahead prefetch, the
    /// miss split and hot placement onto `device` (lossless). A model
    /// without a pool has nothing to tune (its fused bank computes every
    /// expert whatever k is). The placement budget is decided from free memory.
    ///
    /// # Errors
    /// The sample fails.
    pub fn auto_tune(
        &self,
        id: &str,
        prompt: Vec<u32>,
        device: &Device,
    ) -> Result<Vec<usize>, String> {
        let Some(pool) = &self.pool else {
            return Ok(Vec::new());
        };
        let id = format!("olmoe-{id}");
        let mut m = crate::auto::LmKnobs {
            model: self,
            sample: crate::auto::LmSample::new(prompt, crate::auto::LM_SAMPLE_STEPS),
            device: device.clone(),
            knobs: crate::auto::pooled_moe_knobs(pool, self.config.num_experts_per_tok, device, &id),
            id,
        };
        crate::auto::tune_knobs(&mut m)
    }
}
