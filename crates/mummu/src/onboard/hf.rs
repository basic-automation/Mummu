//! A Hugging Face checkpoint directory read as a GGUF header: `config.json`
//! becomes the metadata, every safetensors tensor an entry under its GGUF
//! name at its own place in its own shard. Both formats store a matrix
//! output row by output row, so nothing is converted or copied, and the one
//! detector and loader do not see a difference.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::attn_config::{RopeScaling, check_sliding_window};
use crate::gguf::{GgmlType, GgufFile, GgufShard, GgufTensorInfo, GgufValue};
use crate::import::{ImportError, required_file};
use crate::safetensors::{SafetensorsError, SafetensorsHeader, checkpoint_shards};

/// Layer tensors, checkpoint name → GGUF name. The same part has had several
/// names; each line is one.
const FIELDS: [(&str, &str); 24] = [
    ("input_layernorm", "attn_norm"),
    ("operator_norm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("ffn_norm", "ffn_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.out_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w3", "ffn_up"),
    ("feed_forward.w2", "ffn_down"),
    ("conv.in_proj", "shortconv.in_proj"),
    ("conv.out_proj", "shortconv.out_proj"),
    ("conv.conv", "shortconv.conv"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
];

/// `config.json` numbers, key → metadata key.
const SIZES: [(&str, &str); 9] = [
    ("hidden_size", "embedding_length"),
    ("num_hidden_layers", "block_count"),
    ("num_attention_heads", "attention.head_count"),
    ("num_key_value_heads", "attention.head_count_kv"),
    ("head_dim", "attention.key_length"),
    ("max_position_embeddings", "context_length"),
    ("num_experts", "expert_count"),
    ("num_experts_per_tok", "expert_used_count"),
    ("conv_L_cache", "shortconv.l_cache"),
];

/// The GGUF name of a checkpoint's tensor; `None` when it has none here.
fn gguf_name(name: &str) -> Option<String> {
    let name = name.strip_prefix("model.").unwrap_or(name);
    match name {
        "embed_tokens.weight" => return Some("token_embd.weight".into()),
        "norm.weight" | "embedding_norm.weight" => return Some("output_norm.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        _ => {}
    }
    let (layer, field) = name.strip_prefix("layers.")?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let (part, kind) = field.rsplit_once('.')?;
    if let Some((expert, proj)) = part.strip_prefix("mlp.experts.").and_then(|p| p.split_once('.')) {
        let expert: usize = expert.parse().ok()?;
        return Some(format!("blk.{layer}.ffn_{}_exps.{expert}.{kind}", proj.strip_suffix("_proj")?));
    }
    if let Some(proj) = part.strip_prefix("mlp.shared_expert.") {
        return Some(format!("blk.{layer}.ffn_{}_shexp.{kind}", proj.strip_suffix("_proj")?));
    }
    FIELDS.iter().find(|(n, _)| *n == part).map(|(_, g)| format!("blk.{layer}.{g}.{kind}"))
}

/// The metadata `config.json` stands for, under `arch`.
fn metadata(arch: &str, c: &Value) -> Result<Vec<(String, GgufValue)>, String> {
    let whose = format!("{arch} config.json");
    let mut out = vec![("general.architecture".to_string(), GgufValue::Str(arch.into()))];
    let mut put = |k: &str, v: GgufValue| out.push((format!("{arch}.{k}"), v));
    let size = |k: &str| c.get(k).and_then(Value::as_u64).filter(|&v| v > 0);
    for (from, to) in SIZES {
        if let Some(v) = size(from) {
            put(to, GgufValue::U64(v));
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let float = |v: &Value| v.as_f64().map(|v| v as f32);
    let eps = ["rms_norm_eps", "norm_eps"].iter().find_map(|k| c.get(*k).and_then(float)).ok_or_else(|| format!("{whose}: no rms_norm_eps"))?;
    put("attention.layer_norm_rms_epsilon", GgufValue::F32(eps));

    // The base stands at the top level, beside the scaling, or in both.
    let nested = |k: &str| c.get(k).filter(|v| v.is_object());
    let mut out_scaling = Vec::new();
    let mut base = c.get("rope_theta").and_then(float);
    for k in ["rope_scaling", "rope_parameters"] {
        let Some(v) = nested(k) else { continue };
        let scaling: RopeScaling = serde_json::from_value(v.clone()).map_err(|e| format!("{whose}: {k}: {e}"))?;
        if let Some(b) = v.get("rope_theta").and_then(float) {
            if base.is_some_and(|a| a.to_bits() != b.to_bits()) {
                return Err(format!("{whose}: rope_theta given twice and disagreeing: {base:?} and {b} (in {k})"));
            }
            base = Some(b);
        }
        // Read back as any header's is.
        if !scaling.is_plain() || scaling.factor.is_some() || scaling.legacy_type.is_some() || scaling.extra.values().any(Value::is_object) {
            // Its own refusals first: two modes, a map by layer type.
            scaling.factors(2, 10_000.0, &whose)?;
            let mut put = |k: &str, v| out_scaling.push((format!("{arch}.rope.scaling.{k}"), v));
            put("type", GgufValue::Str(scaling.kind()));
            #[allow(clippy::cast_possible_truncation)]
            if let Some(f) = scaling.factor {
                put("factor", GgufValue::F32(f as f32));
            }
            let trained = scaling.original_max_position_embeddings.map(|n| n as u64).or_else(|| size("max_position_embeddings"));
            if let Some(n) = trained {
                put("original_context_length", GgufValue::U64(n));
            }
            for (k, v) in &scaling.extra {
                if let Some(v) = float(v) {
                    put(k, GgufValue::F32(v));
                }
            }
        }
    }
    put("rope.freq_base", GgufValue::F32(base.ok_or_else(|| format!("{whose}: no rope_theta"))?));
    // Checkpoints rotate halves; only a conversion reorders the rows.
    put("rope.pairs", GgufValue::Str("halves".into()));

    let window = size("sliding_window").and_then(|v| usize::try_from(v).ok());
    let on = c.get("use_sliding_window").and_then(Value::as_bool).unwrap_or(window.is_some());
    check_sliding_window(window, on, size("max_position_embeddings").and_then(|v| usize::try_from(v).ok()), &whose)?;
    if let Some(act) = c.get("hidden_act").and_then(Value::as_str).filter(|a| *a != "silu") {
        return Err(format!("{whose}: hidden_act {act:?} is not implemented (silu)"));
    }
    if let Some(v) = c.get("norm_topk_prob").and_then(Value::as_bool) {
        put("expert_weights_norm", GgufValue::Bool(v));
    }
    let id = |v: &Value| v.as_u64().map(GgufValue::U64);
    let eos = match c.get("eos_token_id") {
        Some(Value::Array(a)) => Some(GgufValue::Array(a.iter().filter_map(id).collect())),
        Some(v) => id(v),
        None => None,
    };
    out.extend(out_scaling);
    if let Some(v) = eos {
        out.push(("tokenizer.ggml.eos_token_id".into(), v));
    }
    Ok(out)
}

/// The checkpoint in `dir` as a GGUF header. `generates`: its tokenizer
/// metadata must agree on where an answer ends and how a tool is called, not
/// only on the token ids; checked before a weight is looked at.
///
/// # Errors
/// A missing or malformed `config.json` or shard; metadata beside it that
/// contradicts it; a setting no block here does; a tensor without a GGUF
/// name, or of a type a GGUF cannot hold.
pub fn open(dir: &Path, generates: bool) -> Result<GgufFile, ImportError> {
    let path = required_file(dir, "config.json")?;
    let parse = |file: &Path, reason: String| ImportError::Parse { file: file.to_path_buf(), reason };
    let bytes = std::fs::read(&path).map_err(|e| parse(&path, e.to_string()))?;
    let config: Value = serde_json::from_slice(&bytes).map_err(|e| parse(&path, e.to_string()))?;
    let arch = config.get("model_type").and_then(Value::as_str).ok_or_else(|| parse(&path, "no model_type".into()))?;
    let metadata = metadata(arch, &config).map_err(|e| parse(&path, e))?;
    if generates {
        let eos: Vec<u32> = metadata
            .iter()
            .filter(|(k, _)| k == "tokenizer.ggml.eos_token_id")
            .flat_map(|(_, v)| v.as_array().map_or_else(|| vec![v], |a| a.iter().collect()))
            .filter_map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
            .collect();
        crate::tokenizer::validate_checkpoint_dir(dir, &eos, super::arch::facts(arch).tool_calls)?;
    } else {
        crate::tokenizer::validate_tokenizer_ids(dir)?;
    }

    let shards = checkpoint_shards(dir).map_err(|e| match e {
        SafetensorsError::NoCheckpoint(_) => ImportError::MissingFile(dir.join("model.safetensors")),
        other => parse(dir, other.to_string()),
    })?;
    let mut f = GgufFile { path: shards[0].clone(), version: 3, metadata, tensors: Vec::new(), alignment: 1, data_offset: 0, shards: Vec::new() };
    for path in shards {
        shard(&mut f, path)?;
    }
    let tied = config.get("tie_word_embeddings").and_then(Value::as_bool);
    if tied == Some(false) && f.tensor("output.weight").is_none() {
        return Err(parse(dir, "config.json says the head is not tied, and there is no lm_head.weight".into()));
    }
    Ok(f)
}

/// Add the tensors of one safetensors file to `f`.
fn shard(f: &mut GgufFile, path: PathBuf) -> Result<(), ImportError> {
    let bad = |reason: String| ImportError::Parse { file: path.clone(), reason };
    let h = SafetensorsHeader::open(&path).map_err(|e| bad(e.to_string()))?;
    let start = f.tensors.len();
    for (name, t) in &h.tensors {
        let dtype = match t.dtype.as_str() {
            "F32" => GgmlType::F32,
            "F16" => GgmlType::F16,
            "BF16" => GgmlType::BF16,
            other => return Err(bad(format!("'{name}' is {other}, not a float type"))),
        };
        let gguf = gguf_name(name).ok_or_else(|| bad(format!("no block takes the tensor '{name}' {:?}", t.shape)))?;
        if f.tensors.iter().any(|t| t.name == gguf) {
            return Err(bad(format!("'{name}' is there twice")));
        }
        f.tensors.push(GgufTensorInfo { name: gguf, dims: t.shape.iter().rev().copied().collect(), dtype, offset: t.offsets.0 });
    }
    f.shards.push(GgufShard { path, data_offset: h.data_offset, tensors: start..f.tensors.len() });
    Ok(())
}
