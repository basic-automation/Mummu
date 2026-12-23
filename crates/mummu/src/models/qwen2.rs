//! Qwen2 / Qwen2.5 decoder, from scratch on the shared `nn` blocks.
//!
//! Embedding → N×{RmsNorm, GQA attention (`RoPE`, KV cache), `RmsNorm`, `SwiGLU`}
//! → `RmsNorm` → tied lm-head. Config-driven — the 0.5B and 1.5B tiers (and any
//! other single-file Qwen2 checkpoint) load through the same code.
//!
//! Ported from laurelane's parity-validated implementation (single-forward
//! next-token logits byte-identical to Candle's `qwen2` on identical f32
//! weights, CPU and wgpu GPU). Mummu's own parity gate (P7) re-verifies here
//! before the port is marked trusted.

use std::path::Path;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::store::{ModuleAdapter, PyTorchToBurnAdapter, SafetensorsStore};
use burn::tensor::{Device, Tensor};

use crate::attn_config::{RopeScaling, check_sliding_window, sliding_window_from_gguf};
use crate::gguf::{GgufFile, GgufMap, GgufTensorInfo, GgufValue};
use crate::import::{
    FloatCastAdapter, ImportError, load_checked, required_file,
};
use crate::models::CausalLm;
use crate::nn::{GqaAttention, GqaAttentionConfig, LayerKv, SwiGluMlp, SwiGluMlpConfig};

/// Qwen2 architecture hyperparameters, read from the checkpoint's `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Qwen2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    /// Frequency scaling (`YaRN` / linear / …). `null` on every Qwen2.5
    /// checkpoint at its native context; a scaled one is refused at load
    /// rather than answered wrong ([`crate::attn_config`]).
    /// `rope_parameters` is the same object under the name newer transformers
    /// writes; reading only `rope_scaling` would let a freshly-serialized
    /// scaled checkpoint through as unscaled.
    #[serde(default, alias = "rope_parameters")]
    pub rope_scaling: Option<RopeScaling>,
    /// The trained context length, used to tell an inert sliding window (one
    /// that spans the whole context) from a clipping one.
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    /// Declared window span. Qwen2.5 ships `32768` on every tier — **inert**,
    /// because `use_sliding_window` is `false`.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// Whether `sliding_window` is live. Qwen2's own gate; `false` everywhere
    /// in the zoo, which is why the full causal mask is correct for it.
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// EOS token id(s) — `<|im_end|>` first for the instruct checkpoints.
    #[serde(default)]
    pub eos_token_id: EosIds,
}

/// `eos_token_id` is a bare int in some checkpoints, a list in others.
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(untagged)]
pub enum EosIds {
    #[default]
    None,
    One(u32),
    Many(Vec<u32>),
}

impl EosIds {
    /// Is `id` one of the EOS ids?
    #[must_use]
    pub fn contains(&self, id: u32) -> bool {
        match self {
            Self::None => false,
            Self::One(e) => *e == id,
            Self::Many(v) => v.contains(&id),
        }
    }

    /// The EOS ids as an owned list (empty when `None`) — the shape the
    /// `tokenizer_config.json` cross-check ([`crate::tok_config`]) consumes.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::None => Vec::new(),
            Self::One(e) => vec![*e],
            Self::Many(v) => v.clone(),
        }
    }
}

/// A required GGUF metadata integer, as usize. Shared with the Qwen3 loader.
pub(crate) fn gguf_usize(f: &GgufFile, key: &str) -> Result<usize, String> {
    f.get(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("missing or non-integer GGUF metadata '{key}'"))
}

/// A required GGUF metadata f32. Shared with the Qwen3 loader.
pub(crate) fn gguf_f32(f: &GgufFile, key: &str) -> Result<f32, String> {
    f.get(key)
        .and_then(GgufValue::as_f32)
        .ok_or_else(|| format!("missing or non-f32 GGUF metadata '{key}'"))
}

impl Qwen2Config {
    /// Parse `config.json` bytes; derives `head_dim` when absent.
    ///
    /// # Errors
    ///
    /// Returns the JSON error as a string, or an error when validation
    /// refuses the config: a non-plain rope scaling, a live (clipping)
    /// sliding window, a head count that is not a positive multiple of the
    /// KV heads, or zero layers or vocab.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cfg: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if cfg.head_dim == 0 {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        cfg.validate("qwen2 config.json")?;
        Ok(cfg)
    }

    /// Hyperparameters from a GGUF header's `qwen2.*` metadata — a GGUF file
    /// is self-contained, no `config.json` beside it. `vocab_size` comes from
    /// the embedding tensor (llama.cpp may pad it past the tokenizer vocab).
    ///
    /// # Errors
    ///
    /// Returns an error when the architecture is not `qwen2`, a required
    /// `qwen2.*` key is missing or not an integer/float, `token_embd.weight`
    /// is absent or does not match `embedding_length`, the tokenizer vocab
    /// exceeds the embedding rows, or the resulting config fails the same
    /// validation as [`Self::from_json_bytes`].
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().unwrap_or("<missing>");
        if arch != "qwen2" {
            return Err(format!("GGUF architecture '{arch}' is not qwen2"));
        }
        let hidden_size = gguf_usize(f, "qwen2.embedding_length")?;
        let num_attention_heads = gguf_usize(f, "qwen2.attention.head_count")?;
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
        let head_dim = f
            .get("qwen2.attention.key_length")
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(hidden_size / num_attention_heads);
        let cfg = Self {
            vocab_size,
            hidden_size,
            intermediate_size: gguf_usize(f, "qwen2.feed_forward_length")?,
            num_hidden_layers: gguf_usize(f, "qwen2.block_count")?,
            num_attention_heads,
            num_key_value_heads: gguf_usize(f, "qwen2.attention.head_count_kv")?,
            head_dim,
            rms_norm_eps: f64::from(gguf_f32(f, "qwen2.attention.layer_norm_rms_epsilon")?),
            rope_theta: gguf_f32(f, "qwen2.rope.freq_base")?,
            rope_scaling: RopeScaling::from_gguf(f, "qwen2"),
            max_position_embeddings: f
                .get("qwen2.context_length")
                .and_then(GgufValue::as_u64)
                .and_then(|v| usize::try_from(v).ok()),
            sliding_window: sliding_window_from_gguf(f, "qwen2"),
            // llama.cpp writes the key only for architectures that window, so
            // its presence IS the enable — there is no `use_sliding_window`
            // twin in a GGUF header the way `config.json` has one.
            use_sliding_window: true,
            // No separate output.weight tensor means the lm-head is tied.
            tie_word_embeddings: f.tensor("output.weight").is_none(),
            eos_token_id,
        };
        cfg.validate("qwen2 GGUF header")?;
        Ok(cfg)
    }

    fn validate(&self, whose: &str) -> Result<(), String> {
        if let Some(scaling) = &self.rope_scaling {
            scaling.check(whose)?;
        }
        check_sliding_window(
            self.sliding_window,
            self.use_sliding_window,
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
        Ok(())
    }
}

/// One decoder layer. Field names mirror the HF checkpoint so the key remap
/// stays trivial.
#[derive(Module, Debug)]
pub struct DecoderLayer {
    pub self_attn: GqaAttention,
    pub mlp: SwiGluMlp,
    pub input_layernorm: RmsNorm,
    pub post_attention_layernorm: RmsNorm,
}

/// The Qwen2 decoder stack (HF's `model.*` subtree).
///
/// The lm-head is tied on the small tiers (0.5B/1.5B safetensors); untied
/// checkpoints — the 7B, and every llama.cpp GGUF (which materializes the
/// head as `output.weight`, at higher precision than the embedding) — carry
/// it explicitly.
#[derive(Module, Debug)]
pub struct Qwen2 {
    pub embed_tokens: Embedding,
    pub layers: Vec<DecoderLayer>,
    pub norm: RmsNorm,
    pub lm_head: Option<Linear>,
}

/// A weight-loaded Qwen2 plus its config — everything a forward needs.
pub struct LoadedQwen2 {
    pub model: Qwen2,
    pub config: Qwen2Config,
    /// The parsed sibling `tokenizer_config.json`, when one was present and
    /// well-formed beside a safetensors checkpoint (the load-time gate has
    /// already cross-checked its EOS against `config.json`). A consumer reads
    /// config-driven EOS/BOS/PAD ids from it (`eos_id()`, `bos_id()`, …). `None`
    /// for a GGUF load (self-contained; no sibling file) or a dir without one.
    pub tokenizer_config: Option<crate::tok_config::TokenizerConfig>,
    /// This model as an onboarded graph ([`crate::onboard`]): built on
    /// first use from the modules above (shared tensors, no copy) and what
    /// every forward runs. Reset by [`Self::quantize_linears`].
    pub graph: std::sync::OnceLock<crate::onboard::Graph>,
}

fn build(cfg: &Qwen2Config, device: &Device) -> Qwen2 {
    let attn_cfg = GqaAttentionConfig {
        hidden_size: cfg.hidden_size,
        num_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        bias: true,        // Qwen2 has q/k/v projection bias
        qk_norm_eps: None, // and no per-head q/k norm
        qk_norm_projection: false,
        output_gate: false,
        out_bias: false,
    };
    let mlp_cfg = SwiGluMlpConfig {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
    };
    let norm = |dev: &Device| {
        RmsNormConfig::new(cfg.hidden_size)
            .with_epsilon(cfg.rms_norm_eps)
            .init(dev)
    };
    let layers = (0..cfg.num_hidden_layers)
        .map(|_| DecoderLayer {
            self_attn: attn_cfg.init(device),
            mlp: mlp_cfg.init(device),
            input_layernorm: norm(device),
            post_attention_layernorm: norm(device),
        })
        .collect();
    let lm_head = (!cfg.tie_word_embeddings).then(|| {
        LinearConfig::new(cfg.hidden_size, cfg.vocab_size)
            .with_bias(false)
            .init(device)
    });
    Qwen2 {
        embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.hidden_size).init(device),
        layers,
        norm: norm(device),
        lm_head,
    }
}

/// Build the architecture from `dir/config.json` and load
/// `dir/model.safetensors` into it, checked (no silent partial loads).
///
/// The key remap maps HF names onto our HF-mirroring field paths: strip the
/// `model.` prefix and rename `RmsNorm` `weight` → Burn's `gamma`
/// (`PyTorchToBurnAdapter` renames Layer/Batch/Group norm params but NOT
/// `RmsNorm`; it does transpose the Linear weights).
///
/// # Errors
///
/// Returns an [`ImportError`] when `config.json` or `model.safetensors` is
/// missing, when the config is unreadable or invalid, when the sibling
/// tokenizer metadata contradicts it, or when the checked load finds the
/// checkpoint incomplete or mismatched.
pub fn load_from_dir(dir: &Path, device: &Device) -> Result<LoadedQwen2, ImportError> {
    let cfg_path = required_file(dir, "config.json")?;
    let weights = required_file(dir, "model.safetensors")?;
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| ImportError::Parse {
        file: cfg_path.clone(),
        reason: e.to_string(),
    })?;
    let config = Qwen2Config::from_json_bytes(&cfg_bytes).map_err(|reason| ImportError::Parse {
        file: cfg_path,
        reason,
    })?;

    // Cross-check the sibling metadata (when present) before touching weights:
    // tokenizer_config.json EOS agreement with config.json, a chat-template that
    // speaks Qwen2's Hermes/ChatML tool-call convention, and added-token ids that
    // match the real tokenizer.json — a repackaging mismatch fails loudly at load.
    let tokenizer_config = crate::tokenizer::validate_checkpoint_dir(
        dir,
        &config.eos_token_id.to_vec(),
        Some(crate::tok_config::ToolCallConvention::Hermes),
    )?;
    debug_assert!(
        tokenizer_config
            .as_ref()
            .and_then(crate::tok_config::TokenizerConfig::eos_id)
            .is_none_or(|id| config.eos_token_id.contains(id)),
        "validate_checkpoint_dir returned a config whose EOS disagrees with config.json"
    );

    let mut model = build(&config, device);
    // The float dtype comes from the DEVICE — burn 0.22 keeps the element
    // type there as a runtime setting, not on a backend type. Creation sites
    // still name it explicitly rather than riding the unspecified default.
    let target_float = crate::backend::float_dtype(device);
    let mut store = SafetensorsStore::from_file(weights.clone())
        .with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(target_float)))
        .allow_partial(true)
        .with_key_remapping(r"^model\.", "")
        .with_key_remapping(r"(input_layernorm)\.weight$", "$1.gamma")
        .with_key_remapping(r"(post_attention_layernorm)\.weight$", "$1.gamma")
        .with_key_remapping(r"^norm\.weight$", "norm.gamma");
    load_checked(&mut model, &mut store, &weights)?;
    Ok(LoadedQwen2 {
        model,
        config,
        tokenizer_config,
        graph: std::sync::OnceLock::new(),
    })
}

/// GGUF (llama.cpp) tensor names → the HF checkpoint names the safetensors
/// remap chain already handles. `None` for anything unrecognized — the blob
/// writer turns that into a loud error rather than dropping weights.
fn gguf_tensor_to_hf(info: &GgufTensorInfo) -> Option<GgufMap> {
    qwen2_gguf_name(&info.name).map(GgufMap::Rename)
}

fn qwen2_gguf_name(name: &str) -> Option<String> {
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
        "attn_q.bias" => "self_attn.q_proj.bias",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_k.bias" => "self_attn.k_proj.bias",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_v.bias" => "self_attn.v_proj.bias",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{mapped}"))
}

/// The model a GGUF header describes, its parameters not yet made: what a
/// pack's tensors are read into ([`crate::disk`]).
pub(crate) fn skeleton(f: &GgufFile, device: &Device) -> Result<LoadedQwen2, String> {
    let config = Qwen2Config::from_gguf(f)?;
    let model = build(&config, device);
    Ok(LoadedQwen2 { model, config, tokenizer_config: None, graph: std::sync::OnceLock::new() })
}

/// A GGUF tensor's parameter path in [`Qwen2`].
pub(crate) fn gguf_param(info: &GgufTensorInfo) -> Option<String> {
    crate::disk::param_path(gguf_tensor_to_hf(info))
}

/// Load a Qwen2 model straight from a **GGUF** file (any dtype the dequant
/// suite covers — `Q4_K_M`, `Q8_0`, F16, …).
///
/// Hyperparameters come from the GGUF metadata, weights are dequantized to
/// f32 and driven through the exact store pipeline (adapters + remaps +
/// checked load) the safetensors path uses.
///
/// # Errors
///
/// Returns an [`ImportError`] when the file cannot be opened or parsed as
/// a GGUF, when its metadata fails [`Qwen2Config::from_gguf`], when a
/// tensor name is unmapped or the dequant fails, or when the checked load
/// finds the checkpoint incomplete or mismatched.
pub fn load_from_gguf(path: &Path, device: &Device) -> Result<LoadedQwen2, ImportError> {
    let parse = |reason: String| ImportError::Parse {
        file: path.to_path_buf(),
        reason,
    };
    let f = GgufFile::open(path).map_err(|e| parse(e.to_string()))?;
    let config = Qwen2Config::from_gguf(&f).map_err(parse)?;
    let model = crate::import::load_gguf(build(&config, device), &f, &gguf_tensor_to_hf, &|n| n, &crate::auto::file_id(path), device, |base| {
        base.with_key_remapping(r"^model\.", "")
            .with_key_remapping(r"(input_layernorm)\.weight$", "$1.gamma")
            .with_key_remapping(r"(post_attention_layernorm)\.weight$", "$1.gamma")
            .with_key_remapping(r"^norm\.weight$", "norm.gamma")
    })?;
    // A GGUF is self-contained — no sibling tokenizer_config.json in this path.
    Ok(LoadedQwen2 {
        model,
        config,
        tokenizer_config: None,
        graph: std::sync::OnceLock::new(),
    })
}

/// A random-weight toy (`intermediate` wide FFN), for tests elsewhere in
/// the crate.
#[cfg(any(test, feature = "toy-models"))]
#[doc(hidden)]
#[must_use]
pub fn toy_for_tests(intermediate: usize, device: &Device) -> LoadedQwen2 {
    let config = Qwen2Config {
        vocab_size: 64,
        hidden_size: 16,
        intermediate_size: intermediate,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-6,
        rope_theta: 1e4,
        rope_scaling: None,
        max_position_embeddings: Some(512),
        sliding_window: None,
        use_sliding_window: false,
        tie_word_embeddings: true,
        eos_token_id: EosIds::None,
    };
    LoadedQwen2 { model: build(&config, device), config, tokenizer_config: None, graph: std::sync::OnceLock::new() }
}

impl LoadedQwen2 {
    /// The onboarded graph every forward runs (built on first use).
    pub fn onboarded(&self) -> &crate::onboard::Graph {
        self.graph.get_or_init(|| crate::onboard::ingest::qwen2(self))
    }

    /// Re-quantize every eligible linear weight (attention, FFN, untied
    /// head; never the embedding) to `policy`, in place — the packed
    /// GEMV/GEMM path of [`crate::nn::linear`] then reads the stored
    /// nibbles. A float policy leaves the model as loaded.
    pub fn quantize_linears(&mut self, policy: crate::quant::QuantPolicy) {
        self.graph = std::sync::OnceLock::new();
        let q = |l: &mut Linear| {
            let w = l.weight.val();
            if policy.eligible(&w.dims()) && !matches!(w.dtype(), burn::tensor::DType::QFloat(_)) {
                l.weight = burn::module::Param::from_tensor(crate::quant::quantize_weight(policy, w));
            }
        };
        for layer in &mut self.model.layers {
            let a = &mut layer.self_attn;
            for l in [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj] {
                q(l);
            }
            let m = &mut layer.mlp;
            for l in [&mut m.gate_proj, &mut m.up_proj, &mut m.down_proj] {
                q(l);
            }
        }
        if let Some(h) = &mut self.model.lm_head {
            q(h);
        }
    }
}

impl CausalLm for LoadedQwen2 {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Speculative decoding through the shared driver equals plain greedy
    /// (KV truncation rollback).
    #[test]
    fn speculative_greedy_equals_plain_greedy() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config_without_eos();
        let m = LoadedQwen2 { model: build(&cfg, &device), config: cfg, tokenizer_config: None, graph: std::sync::OnceLock::new() };
        crate::decode::spec_check::rollback_exact(&m);
        let (drafted, kept) = crate::decode::spec_check::greedy_identical(&m, 40);
        assert!(drafted > 0, "prompt lookup must have drafted");
        eprintln!("qwen2 toy: drafted {drafted}, kept {kept}");
    }

    /// A synthetic 2-layer toy config: everything runs without real weights.
    fn toy_config() -> Qwen2Config {
        Qwen2Config {
            vocab_size: 64,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            rope_scaling: None,
            max_position_embeddings: Some(512),
            sliding_window: None,
            use_sliding_window: false,
            tie_word_embeddings: true,
            eos_token_id: EosIds::One(2),
        }
    }

    /// [`toy_config`] with no EOS id, for tests that need a decode to run its
    /// full `max_tokens`. The toy's weights are an unseeded random draw, and
    /// about one draw in 1,100 makes EOS (2) the first greedy token, which
    /// stops the decode before it emits anything.
    fn toy_config_without_eos() -> Qwen2Config {
        Qwen2Config {
            eos_token_id: EosIds::None,
            ..toy_config()
        }
    }

    #[test]
    fn config_parses_hf_shape_and_derives_head_dim() {
        let json = br#"{
            "vocab_size": 151936, "hidden_size": 1536, "intermediate_size": 8960,
            "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": true,
            "eos_token_id": 151645
        }"#;
        let cfg = Qwen2Config::from_json_bytes(json).unwrap();
        assert_eq!(cfg.head_dim, 128); // derived 1536/12
        assert!(cfg.eos_token_id.contains(151_645));
        assert!(!cfg.eos_token_id.contains(151_644));
    }

    /// The real Qwen2.5 shape carries `sliding_window: 32768` alongside
    /// `use_sliding_window: false`. That window is INERT, and refusing on the
    /// field's presence would reject two checkpoints Mummu has parity-verified
    /// — so this is the load that must keep working.
    #[test]
    fn the_inert_qwen25_sliding_window_still_loads() {
        let json = br#"{
            "vocab_size": 151936, "hidden_size": 1536, "intermediate_size": 8960,
            "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": true,
            "max_position_embeddings": 32768, "sliding_window": 32768,
            "use_sliding_window": false, "max_window_layers": 21, "rope_scaling": null
        }"#;
        let cfg = Qwen2Config::from_json_bytes(json).expect("the zoo's own shape must load");
        assert_eq!(cfg.sliding_window, Some(32768));
        assert!(!cfg.use_sliding_window);
        assert!(cfg.rope_scaling.is_none());
    }

    /// Negative space for the same field: flip the gate and the load must fail
    /// naming the span, because the full causal mask would silently let the
    /// model attend past its trained window.
    #[test]
    fn an_enabled_sliding_window_is_refused_by_name() {
        let json = br#"{
            "vocab_size": 151936, "hidden_size": 1536, "intermediate_size": 8960,
            "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "max_position_embeddings": 131072, "sliding_window": 4096,
            "use_sliding_window": true
        }"#;
        let err = Qwen2Config::from_json_bytes(json).expect_err("an enabled window must refuse");
        assert!(err.contains("4096"), "{err}");
        assert!(err.contains("qwen2 config.json"), "{err}");
    }

    /// A YaRN-scaled checkpoint would load clean and degrade only far out in
    /// the context — where no short-prompt gate looks. Refuse at load instead.
    #[test]
    fn a_yarn_scaled_checkpoint_is_refused_at_load() {
        let json = br#"{
            "vocab_size": 151936, "hidden_size": 1536, "intermediate_size": 8960,
            "num_hidden_layers": 28, "num_attention_heads": 12, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                             "original_max_position_embeddings": 32768}
        }"#;
        let err = Qwen2Config::from_json_bytes(json).expect_err("yarn must refuse");
        assert!(err.contains("yarn"), "{err}");
    }

    #[test]
    fn config_rejects_indivisible_heads() {
        let json = br#"{
            "vocab_size": 100, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 5, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0
        }"#;
        assert!(Qwen2Config::from_json_bytes(json).is_err());
    }

    #[test]
    fn eos_ids_parse_as_int_or_list() {
        let one: EosIds = serde_json::from_str("7").unwrap();
        let many: EosIds = serde_json::from_str("[7, 9]").unwrap();
        assert!(one.contains(7) && !one.contains(9));
        assert!(many.contains(7) && many.contains(9) && !many.contains(8));
    }

    /// The toy model decodes through the cache identically to full re-forwards
    /// — the whole-stack version of the nn-level equivalence tests.
    #[test]
    fn toy_model_cached_decode_matches_full_forward() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };

        let prompt: Vec<u32> = vec![3, 14, 15, 9, 26];

        // Cached: prefill then one decode step for token at position 5.
        let mut cache = loaded.new_cache();
        let _ = loaded.forward(&prompt, 0, &mut cache, &device);
        let step = loaded
            .forward(&[42], prompt.len(), &mut cache, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        // Full: all six tokens in one forward, no cache reuse.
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

    /// A synthetic in-memory GGUF header shaped like the Qwen2.5-1.5B file.
    fn toy_gguf() -> GgufFile {
        use crate::gguf::{GgmlType, GgufTensorInfo};
        let meta = |k: &str, v: GgufValue| (k.to_string(), v);
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata: vec![
                meta("general.architecture", GgufValue::Str("qwen2".into())),
                meta("qwen2.embedding_length", GgufValue::U32(16)),
                meta("qwen2.block_count", GgufValue::U32(2)),
                meta("qwen2.feed_forward_length", GgufValue::U32(32)),
                meta("qwen2.attention.head_count", GgufValue::U32(4)),
                meta("qwen2.attention.head_count_kv", GgufValue::U32(2)),
                meta(
                    "qwen2.attention.layer_norm_rms_epsilon",
                    GgufValue::F32(1e-6),
                ),
                meta("qwen2.rope.freq_base", GgufValue::F32(1e4)),
                meta("tokenizer.ggml.eos_token_id", GgufValue::U32(2)),
            ],
            tensors: vec![GgufTensorInfo {
                name: "token_embd.weight".into(),
                dims: vec![16, 64], // ggml order: [hidden, vocab]
                dtype: GgmlType::F32,
                offset: 0,
            }],
            alignment: 32,
            data_offset: 0,
            // Single-file fixture: no split set behind it.
            shards: Vec::new(),
        }
    }

    #[test]
    fn config_from_gguf_reads_metadata_and_embedding_dims() {
        let cfg = Qwen2Config::from_gguf(&toy_gguf()).expect("parses");
        assert_eq!(cfg.vocab_size, 64); // from token_embd dims[1]
        assert_eq!(cfg.hidden_size, 16);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.head_dim, 4); // derived: hidden / heads
        assert!(cfg.eos_token_id.contains(2));
        assert!(cfg.tie_word_embeddings); // no output.weight tensor
    }

    #[test]
    fn config_from_gguf_fails_loudly_on_missing_keys_and_wrong_arch() {
        let mut f = toy_gguf();
        f.metadata.retain(|(k, _)| k != "qwen2.block_count");
        let err = Qwen2Config::from_gguf(&f).unwrap_err();
        assert!(err.contains("qwen2.block_count"), "{err}");

        let mut f = toy_gguf();
        f.metadata[0].1 = GgufValue::Str("llama".into());
        assert!(Qwen2Config::from_gguf(&f).is_err());

        // Embedding dims that contradict the metadata are rejected.
        let mut f = toy_gguf();
        f.tensors[0].dims = vec![8, 64];
        assert!(Qwen2Config::from_gguf(&f).is_err());
    }

    #[test]
    fn untied_toy_config_builds_and_uses_an_lm_head() {
        let device = crate::backend::cpu_device();
        let mut cfg = toy_config();
        cfg.tie_word_embeddings = false;
        let vocab = cfg.vocab_size;
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };
        assert!(loaded.model.lm_head.is_some());
        let mut cache = loaded.new_cache();
        let logits = loaded.forward(&[1, 2], 0, &mut cache, &device);
        assert_eq!(logits.dims(), [1, vocab]);
    }

    #[test]
    fn config_from_gguf_detects_an_untied_head() {
        use crate::gguf::{GgmlType, GgufTensorInfo};
        let mut f = toy_gguf();
        f.tensors.push(GgufTensorInfo {
            name: "output.weight".into(),
            dims: vec![16, 64],
            dtype: GgmlType::F32,
            offset: 4096,
        });
        let cfg = Qwen2Config::from_gguf(&f).expect("parses");
        assert!(!cfg.tie_word_embeddings);
    }

    #[test]
    fn gguf_names_map_onto_hf_checkpoint_names() {
        assert_eq!(
            qwen2_gguf_name("token_embd.weight").as_deref(),
            Some("model.embed_tokens.weight")
        );
        assert_eq!(
            qwen2_gguf_name("blk.27.attn_q.bias").as_deref(),
            Some("model.layers.27.self_attn.q_proj.bias")
        );
        assert_eq!(
            qwen2_gguf_name("blk.0.ffn_down.weight").as_deref(),
            Some("model.layers.0.mlp.down_proj.weight")
        );
        assert_eq!(
            qwen2_gguf_name("output_norm.weight").as_deref(),
            Some("model.norm.weight")
        );
        // Unknown names must map to None (the writer errors loudly).
        assert_eq!(qwen2_gguf_name("rope_freqs.weight"), None);
        assert_eq!(qwen2_gguf_name("blk.x.attn_q.weight"), None);
    }

    #[tokio::test]
    async fn sanity_check_passes_on_a_live_toy_model_and_flags_a_vocab_mismatch() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let vocab = cfg.vocab_size;
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };
        // A built (random-weight) model computes a live, finite, non-degenerate
        // distribution — the smoke passes and reports a valid top id.
        let smoke = loaded
            .sanity_check(&[1, 2, 3], vocab, &device)
            .await
            .expect("live toy model passes the smoke");
        assert!((smoke.top_id as usize) < vocab, "top id in vocab range");
        assert!(smoke.spread > 0.0, "a live forward has positive spread");
        // The wrong expected vocab is caught as a mismatch, not a silent pass.
        assert!(
            loaded
                .sanity_check(&[1, 2, 3], vocab + 1, &device)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn warm_up_runs_one_prefill_plus_its_steps_and_leaves_the_model_usable() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config_without_eos();
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };
        let before = loaded
            .greedy_generate(&[1, 2, 3], 2, &device)
            .await
            .expect("decodes before a warm-up");
        let forwards = loaded
            .warm_up(&[1, 2, 3], 4, &device)
            .await
            .expect("warm-up runs on a live toy model");
        assert_eq!(forwards, 5, "one prefill plus four decode steps");
        // The warm-up cache is a throwaway: a generation after it starts from
        // an empty cache and decodes exactly what it did before (nothing
        // leaked into the model).
        let out = loaded
            .greedy_generate(&[1, 2, 3], 2, &device)
            .await
            .expect("decodes after a warm-up");
        assert_eq!(out.len(), 2, "generation after warm-up runs to max_tokens");
        assert_eq!(out, before, "warm-up changed what the model decodes");
    }

    #[test]
    #[should_panic(expected = "exceeds the 256 bound")]
    fn warm_up_rejects_an_unbounded_step_count() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config();
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };
        let _future = loaded.warm_up(&[1, 2, 3], crate::models::MAX_WARM_UP_STEPS + 1, &device);
    }

    #[tokio::test]
    async fn greedy_generate_respects_max_tokens_bound() {
        let device = crate::backend::cpu_device();
        let cfg = toy_config_without_eos();
        let loaded = LoadedQwen2 {
            model: build(&cfg, &device),
            config: cfg,
            tokenizer_config: None,
            graph: std::sync::OnceLock::new(),
        };
        let out = loaded
            .greedy_generate(&[1, 2, 3], 4, &device)
            .await
            .unwrap();
        // With no EOS to end the decode early, only the bound can stop it.
        assert_eq!(out.len(), 4);
    }
}
