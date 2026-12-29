//! A Hugging Face checkpoint directory read as a GGUF header: `config.json`
//! becomes the metadata, every tensor an entry under its GGUF name at its own
//! place in its own shard. All formats store a matrix output row by output
//! row, so nothing is converted, and safetensors not even copied (a `PyTorch`
//! state dict is read in, [`crate::pytorch`]); the one detector and loader do
//! not see a difference.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;

use crate::attn_config::{RopeScaling, check_sliding_window};
use crate::gguf::{GgmlType, GgufFile, GgufShard, GgufTensorInfo, GgufValue};
use crate::import::{ImportError, required_file};
use crate::pytorch::StateDict;
use crate::safetensors::{SafetensorsError, SafetensorsHeader, checkpoint_shards};

/// Tensors outside the layers, checkpoint name → GGUF name.
const WHOLE: [(&str, &str); 14] = [
    ("embed_tokens", "token_embd"),
    ("embeddings.word_embeddings", "token_embd"),
    ("embeddings.LayerNorm", "token_embd_norm"),
    ("embeddings.position_embeddings", "position_embd"),
    ("embed_positions", "position_embd"),
    ("embeddings.token_type_embeddings", "token_types"),
    ("embedding_hidden_mapping_in", "token_embd_proj"),
    ("conv1", "conv1d.0"),
    ("conv2", "conv1d.1"),
    ("norm", "output_norm"),
    ("embedding_norm", "output_norm"),
    ("layer_norm", "output_norm"),
    ("lm_head", "output"),
    // Beside an encoder-decoder, the decoder's.
    ("proj_out", "dec.output"),
];

/// Layer tensors, checkpoint name → GGUF name. The same part has had several
/// names; each line is one.
const FIELDS: [(&str, &str); 50] = [
    ("input_layernorm", "attn_norm"),
    ("operator_norm", "attn_norm"),
    ("self_attn_layer_norm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("post_feedforward_layernorm", "ffn_post_norm"),
    ("ffn_norm", "ffn_norm"),
    ("final_layer_norm", "ffn_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.out_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
    ("attention.self.query", "attn_q"),
    ("attention.self.key", "attn_k"),
    ("attention.self.value", "attn_v"),
    ("attention.output.dense", "attn_output"),
    ("attention.output.LayerNorm", "attn_output_norm"),
    ("attention.query", "attn_q"),
    ("attention.key", "attn_k"),
    ("attention.value", "attn_v"),
    ("attention.dense", "attn_output"),
    ("attention.LayerNorm", "attn_output_norm"),
    ("encoder_attn_layer_norm", "cross_attn_norm"),
    ("encoder_attn.q_proj", "cross_attn_q"),
    ("encoder_attn.k_proj", "cross_attn_k"),
    ("encoder_attn.v_proj", "cross_attn_v"),
    ("encoder_attn.out_proj", "cross_attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w3", "ffn_up"),
    ("feed_forward.w2", "ffn_down"),
    ("intermediate.dense", "ffn_up"),
    ("ffn", "ffn_up"),
    ("fc1", "ffn_up"),
    ("output.dense", "ffn_down"),
    ("ffn_output", "ffn_down"),
    ("fc2", "ffn_down"),
    ("output.LayerNorm", "layer_output_norm"),
    ("full_layer_layer_norm", "layer_output_norm"),
    ("conv.in_proj", "shortconv.in_proj"),
    ("conv.out_proj", "shortconv.out_proj"),
    ("conv.conv", "shortconv.conv"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
];

/// What some checkpoints keep beside the model and no forward here reads: a
/// buffer of counted positions, and the heads of the pre-training tasks.
const BESIDE: [&str; 3] = ["embeddings.position_ids", "pooler.", "cls."];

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

/// The same of an encoder-decoder, whose halves differ.
const HALVES: [(&str, &str); 9] = [
    ("d_model", "embedding_length"),
    ("encoder_layers", "encoder.block_count"),
    ("encoder_attention_heads", "encoder.attention.head_count"),
    ("encoder_ffn_dim", "encoder.feed_forward_length"),
    ("max_source_positions", "encoder.context_length"),
    ("decoder_layers", "decoder.block_count"),
    ("decoder_attention_heads", "decoder.attention.head_count"),
    ("decoder_ffn_dim", "decoder.feed_forward_length"),
    ("max_target_positions", "decoder.context_length"),
];

/// A name without the wrappers a model class puts around it.
fn bare(name: &str) -> &str {
    let name = name.strip_prefix("model.").unwrap_or(name);
    name.strip_prefix("bert.").or_else(|| name.strip_prefix("albert.")).unwrap_or(name)
}

/// The GGUF name of a checkpoint's tensor; `None` when it has none here.
pub(crate) fn gguf_name(name: &str, arch: &str) -> Option<String> {
    let name = bare(name);
    // BERT's only stack is its encoder; an encoder-decoder's names say which.
    let one = |n: &&str| ["layer.", "albert_layer_groups.", "embedding_hidden_mapping_in."].iter().any(|p| n.starts_with(p));
    let (half, name) = if let Some(n) = name.strip_prefix("encoder.").filter(|n| !one(n)) {
        ("enc.", n)
    } else if let Some(n) = name.strip_prefix("decoder.") {
        ("dec.", n)
    } else {
        ("", name.strip_prefix("encoder.").unwrap_or(name))
    };
    let (part, kind) = name.rsplit_once('.')?;
    // What a norm's scale and bias were called before 2018.
    let kind = match kind {
        "gamma" => "weight",
        "beta" => "bias",
        k => k,
    };
    if let Some((_, to)) = WHOLE.iter().find(|(n, _)| *n == part) {
        return Some(format!("{half}{to}.{kind}"));
    }
    let (layer, part) = ["layers.", "layer.", "albert_layer_groups."].iter().find_map(|p| part.strip_prefix(p))?.split_once('.')?;
    let part = part.strip_prefix("albert_layers.0.").unwrap_or(part);
    let layer: usize = layer.parse().ok()?;
    if let Some((expert, proj)) = part.strip_prefix("mlp.experts.").and_then(|p| p.split_once('.')) {
        let expert: usize = expert.parse().ok()?;
        return Some(format!("{half}blk.{layer}.ffn_{}_exps.{expert}.{kind}", proj.strip_suffix("_proj")?));
    }
    if let Some(proj) = part.strip_prefix("mlp.shared_expert.") {
        return Some(format!("{half}blk.{layer}.ffn_{}_shexp.{kind}", proj.strip_suffix("_proj")?));
    }
    // Its norms stand on the parts' outputs: what other families call
    // the norm before the feed-forward part is its attention's.
    if super::arch::facts(arch).output_norms && part == "post_attention_layernorm" {
        return Some(format!("{half}blk.{layer}.attn_post_norm.{kind}"));
    }
    FIELDS.iter().find(|(n, _)| *n == part).map(|(_, g)| format!("{half}blk.{layer}.{g}.{kind}"))
}

/// The metadata `config.json` stands for, under `arch`.
fn metadata(arch: &str, c: &Value) -> Result<Vec<(String, GgufValue)>, String> {
    let whose = format!("{arch} config.json");
    let mut out = vec![("general.architecture".to_string(), GgufValue::Str(arch.into()))];
    let mut put = |k: &str, v: GgufValue| out.push((format!("{arch}.{k}"), v));
    let size = |k: &str| c.get(k).and_then(Value::as_u64).filter(|&v| v > 0);
    let halves = c.get("is_encoder_decoder").and_then(Value::as_bool) == Some(true);
    for (from, to) in if halves { &HALVES[..] } else { &SIZES } {
        if let Some(v) = size(from) {
            put(to, GgufValue::U64(v));
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let float = |v: &Value| v.as_f64().map(|v| v as f32);
    for (keys, to) in [(&["rms_norm_eps", "norm_eps"][..], "attention.layer_norm_rms_epsilon"), (&["layer_norm_eps"], "attention.layer_norm_epsilon")] {
        if let Some(eps) = keys.iter().find_map(|k| c.get(*k).and_then(float)) {
            put(to, GgufValue::F32(eps));
        }
    }

    // The base stands at the top level, beside the scaling, or in both.
    let nested = |k: &str| c.get(k).filter(|v| v.is_object());
    let mut out_scaling = Vec::new();
    let mut base = c.get("rope_theta").and_then(float);
    for k in ["rope_scaling", "rope_parameters"] {
        let Some(v) = nested(k) else { continue };
        let mut scaling: RopeScaling = serde_json::from_value(v.clone()).map_err(|e| format!("{whose}: {k}: {e}"))?;
        if let Some(b) = v.get("rope_theta").and_then(float) {
            if base.is_some_and(|a| a.to_bits() != b.to_bits()) {
                return Err(format!("{whose}: rope_theta given twice and disagreeing: {base:?} and {b} (in {k})"));
            }
            base = Some(b);
        }
        // Read back as any header's is.
        if !scaling.is_plain() || scaling.factor.is_some() || scaling.legacy_type.is_some() || scaling.extra.values().any(Value::is_object) {
            // The trained length may stand at the top level instead.
            if scaling.original_max_position_embeddings.is_none() {
                scaling.original_max_position_embeddings = size("max_position_embeddings").and_then(|n| usize::try_from(n).ok());
            }
            // Its own refusals first: two modes, a map by layer type.
            scaling.check(&whose)?;
            let mut put = |k: &str, v| out_scaling.push((format!("{arch}.rope.scaling.{k}"), v));
            put("type", GgufValue::Str(scaling.kind()));
            #[allow(clippy::cast_possible_truncation)]
            if let Some(f) = scaling.factor {
                put("factor", GgufValue::F32(f as f32));
            }
            if let Some(n) = scaling.original_max_position_embeddings {
                put("original_context_length", GgufValue::U64(n as u64));
            }
            for (k, v) in &scaling.extra {
                if let Some(v) = float(v) {
                    put(k, GgufValue::F32(v));
                } else if let Some(a) = v.as_array() {
                    // Lists of factors (`longrope`'s) ride as they are.
                    let items: Vec<GgufValue> = a.iter().filter_map(float).map(GgufValue::F32).collect();
                    if items.len() == a.len() {
                        put(k, GgufValue::Array(items));
                    }
                }
            }
        }
    }
    if let Some(b) = base {
        put("rope.freq_base", GgufValue::F32(b));
    }
    // Checkpoints rotate halves; only a conversion reorders the rows.
    put("rope.pairs", GgufValue::Str("halves".into()));

    let window = size("sliding_window").and_then(|v| usize::try_from(v).ok());
    let on = c.get("use_sliding_window").and_then(Value::as_bool).unwrap_or(window.is_some());
    check_sliding_window(window, on, size("max_position_embeddings").and_then(|v| usize::try_from(v).ok()), &whose)?;
    if on && let Some(w) = window {
        put("attention.sliding_window", GgufValue::U64(w as u64));
        // Which layers window: a list of kinds, or every so many-th
        // over the whole text.
        if let Some(kinds) = c.get("layer_types").and_then(Value::as_array) {
            let flags: Option<Vec<GgufValue>> = kinds.iter().map(|k| match k.as_str() {
                Some("sliding_attention") => Some(GgufValue::Bool(true)),
                Some("full_attention") => Some(GgufValue::Bool(false)),
                _ => None,
            }).collect();
            put("attention.sliding_window_pattern", GgufValue::Array(flags.ok_or_else(|| format!("{whose}: layer_types holds a kind no block here does"))?));
        } else if let Some(pattern) = size("sliding_window_pattern") {
            put("attention.sliding_window_pattern", GgufValue::U64(pattern));
        }
    }
    // Layers without rotary positions: `no_rope_layers` is a flag a
    // layer where 1 turns (the name says the opposite), or a step of
    // so many.
    if let Some(flags) = c.get("no_rope_layers").and_then(Value::as_array) {
        let flags: Option<Vec<GgufValue>> = flags.iter().map(|v| v.as_bool().map(GgufValue::Bool).or_else(|| v.as_u64().map(|n| GgufValue::Bool(n != 0)))).collect();
        put("attention.rope_pattern", GgufValue::Array(flags.ok_or_else(|| format!("{whose}: no_rope_layers is no list of flags"))?));
    } else if let Some(step) = ["no_rope_layer_interval", "no_rope_layer_step"].iter().find_map(|k| size(k)) {
        put("attention.no_rope_layer_step", GgufValue::U64(step));
    }
    if let Some(v) = c.get("logit_scale").and_then(float) {
        put("logit_scale", GgufValue::F32(v));
    }
    if let Some(act) = ["hidden_act", "activation_function"].iter().find_map(|k| c.get(*k).and_then(Value::as_str)) {
        put("feed_forward.activation", GgufValue::Str(act.into()));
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
/// A dense model; a missing or malformed `config.json` or shard; metadata
/// beside it that contradicts it; a setting no block here does; a tensor
/// without a GGUF name, or of a type a GGUF cannot hold.
pub fn open(dir: &Path, generates: bool) -> Result<GgufFile, ImportError> {
    read_dir(dir, generates, false)
}

/// [`open`] with a PEFT LoRA adapter merged on load (`W ← W + (α/r)·B·A`,
/// [`super::lora`]): the default adapter path, zero per-token cost.
///
/// # Errors
/// As [`open`], plus an adapter that does not fit this checkpoint.
pub fn open_with_adapter(dir: &Path, adapter_dir: &Path, generates: bool) -> Result<GgufFile, ImportError> {
    let mut f = read_dir(dir, generates, false)?;
    let adapter = super::lora::Adapter::open(adapter_dir).map_err(|reason| ImportError::Parse { file: adapter_dir.to_path_buf(), reason })?;
    adapter.merge_into(&mut f).map_err(|reason| ImportError::Parse { file: adapter_dir.to_path_buf(), reason })?;
    Ok(f)
}

/// A dense checkpoint's header and tensors for the dense-to-MoE converter
/// only: [`open`] without its refusal of dense models (the runtime keeps it;
/// the converter reads the dense weights it regroups, and never runs them here).
///
/// # Errors
/// As [`open`], less the refusal of a dense model.
#[cfg(feature = "convert")]
pub fn open_dense_source(dir: &Path) -> Result<GgufFile, ImportError> {
    read_dir(dir, false, true)
}

fn read_dir(dir: &Path, generates: bool, dense_source: bool) -> Result<GgufFile, ImportError> {
    let path = required_file(dir, "config.json")?;
    let parse = |file: &Path, reason: String| ImportError::Parse { file: file.to_path_buf(), reason };
    let bytes = std::fs::read(&path).map_err(|e| parse(&path, e.to_string()))?;
    let config: Value = serde_json::from_slice(&bytes).map_err(|e| parse(&path, e.to_string()))?;
    let arch = config.get("model_type").and_then(Value::as_str).ok_or_else(|| parse(&path, "no model_type".into()))?;
    let metadata = metadata(arch, &config).map_err(|e| parse(&path, e))?;
    let quant = super::gptq::config(dir, &config).map_err(|e| parse(&path, e))?;

    // Safetensors, else the state dict older checkpoints shipped.
    let dict = dir.join("pytorch_model.bin");
    let shards = match checkpoint_shards(dir) {
        Ok(s) => s,
        Err(SafetensorsError::NoCheckpoint(_)) if dict.is_file() => vec![dict],
        Err(SafetensorsError::NoCheckpoint(_)) => return Err(ImportError::MissingFile(dir.join("model.safetensors"))),
        Err(other) => return Err(parse(dir, other.to_string())),
    };
    let mut f = GgufFile { path: shards[0].clone(), version: 3, metadata, tensors: Vec::new(), alignment: 1, data_offset: 0, shards: Vec::new() };
    let mut read = Ok(());
    if let Some(quant) = &quant {
        if shards.iter().any(|p| p.extension().is_none_or(|e| e != "safetensors")) {
            return Err(parse(dir, "a quantized checkpoint in a PyTorch state dict is not read here".into()));
        }
        read = quant_shards(&mut f, shards, quant);
    } else {
        for path in shards {
            read = read.and(if path.extension().is_some_and(|e| e == "safetensors") { shard(&mut f, path) } else { state_dict(&mut f, path) });
        }
    }
    // A dense model is refused as one, whatever else no block takes of it;
    // but experts may be in the tensors that have no name here.
    if !dense_source && (read.is_ok() || f.get(&format!("{arch}.expert_count")).is_none()) {
        super::mixture::check_routers(&f).map_err(|e| parse(dir, e))?;
    }
    read?;
    if generates {
        let eos: Vec<u32> = f
            .metadata
            .iter()
            .filter(|(k, _)| k == "tokenizer.ggml.eos_token_id")
            .flat_map(|(_, v)| v.as_array().map_or_else(|| vec![v], |a| a.iter().collect()))
            .filter_map(|v| v.as_u64().and_then(|v| u32::try_from(v).ok()))
            .collect();
        crate::tokenizer::validate_checkpoint_dir(dir, &eos, super::arch::facts(arch).tool_calls)?;
    } else {
        crate::tokenizer::validate_tokenizer_ids(dir)?;
    }
    if f.get(&format!("{arch}.rope.freq_base")).is_none() && !f.tensors.iter().any(|t| t.name.ends_with("position_embd.weight")) {
        return Err(parse(&path, "no rope_theta, and no table of positions".into()));
    }
    let tied = config.get("tie_word_embeddings").and_then(Value::as_bool);
    // What is only pooled reads no head, tied or not.
    let answers = generates || f.tensors.iter().any(|t| t.name.starts_with("dec."));
    if answers && tied == Some(false) && f.tensor("output.weight").is_none() {
        return Err(parse(dir, "config.json says the head is not tied, and there is no lm_head.weight".into()));
    }
    Ok(f)
}

/// Add the tensors of one safetensors file to `f`: all that have a place, then
/// the error of the first that has none.
fn shard(f: &mut GgufFile, path: PathBuf) -> Result<(), ImportError> {
    let bad = |reason: String| ImportError::Parse { file: path.clone(), reason };
    let h = SafetensorsHeader::open(&path).map_err(|e| bad(e.to_string()))?;
    let start = f.tensors.len();
    let mut read = Ok(());
    for (name, t) in h.tensors.iter().filter(|(n, _)| !beside(n)) {
        let dtype = match t.dtype.as_str() {
            "F32" => Ok(GgmlType::F32),
            "F16" => Ok(GgmlType::F16),
            "BF16" => Ok(GgmlType::BF16),
            other => Err(format!("'{name}' is {other}, not a float type")),
        };
        read = read.and(dtype.and_then(|dtype| entry(f, name, &t.shape, dtype, t.offsets.0)));
    }
    let read = read.map_err(bad);
    f.shards.push(GgufShard { path, data_offset: h.data_offset, tensors: start..f.tensors.len(), held: None });
    read
}

/// The tensors of `d` that `of` names, as a header with `metadata`: a part of
/// a state dict that is a model of its own.
///
/// # Errors
/// A tensor without a GGUF name, or no float.
pub fn part(path: &Path, d: &StateDict, metadata: Vec<(String, GgufValue)>, of: &str) -> Result<GgufFile, String> {
    let mut f = GgufFile { path: path.to_path_buf(), version: 3, metadata, tensors: Vec::new(), alignment: 1, data_offset: 0, shards: Vec::new() };
    let own = StateDict { tensors: d.tensors.iter().filter(|t| t.name.starts_with(of)).cloned().collect() };
    held(&mut f, path.to_path_buf(), &own).map_err(|e| e.to_string())?;
    Ok(f)
}

/// Add the tensors of a `PyTorch` state dict to `f`.
fn state_dict(f: &mut GgufFile, path: PathBuf) -> Result<(), ImportError> {
    let d = StateDict::open(&path).map_err(|reason| ImportError::Parse { file: path.clone(), reason })?;
    held(f, path, &d)
}

/// The tensors of `d`, read into memory in one piece, as a shard of `f`.
fn held(f: &mut GgufFile, path: PathBuf, d: &StateDict) -> Result<(), ImportError> {
    let bad = |reason: String| ImportError::Parse { file: path.clone(), reason };
    let start = f.tensors.len();
    let (mut bytes, mut read) = (Vec::new(), Ok(()));
    for t in d.tensors.iter().filter(|t| !beside(&t.name)) {
        let shape: Vec<u64> = t.shape.iter().map(|&d| d as u64).collect();
        let dtype = t.dtype.ok_or_else(|| format!("'{}' is not a float type", t.name));
        let entered = dtype.and_then(|dtype| entry(f, &t.name, &shape, dtype, bytes.len() as u64));
        if entered.is_ok() {
            t.append(&mut bytes).map_err(bad)?;
        }
        read = read.and(entered);
    }
    let read = read.map_err(bad);
    f.shards.push(GgufShard { path, data_offset: 0, tensors: start..f.tensors.len(), held: Some(Arc::new(bytes)) });
    read
}

fn beside(name: &str) -> bool {
    BESIDE.iter().any(|b| bare(name).starts_with(b))
}

/// One tensor of the table.
fn entry(f: &mut GgufFile, name: &str, shape: &[u64], dtype: GgmlType, offset: u64) -> Result<(), String> {
    let arch = f.metadata.iter().find(|(k, _)| k == "general.architecture").and_then(|(_, v)| v.as_str()).unwrap_or("");
    let gguf = gguf_name(name, arch).ok_or_else(|| format!("no block takes the tensor '{name}' {shape:?}"))?;
    if f.tensors.iter().any(|t| t.name == gguf) {
        return Err(format!("'{name}' is there twice"));
    }
    f.tensors.push(GgufTensorInfo { name: gguf, dims: shape.iter().rev().copied().collect(), dtype, offset });
    Ok(())
}

/// The shards of a calibration-quantized checkpoint: float tensors as they
/// lie, each packed linear dequantized into held bytes under its `.weight`
/// name. Companions may sit in another shard than their `qweight`, so every
/// header is read before any tensor is placed; a companion with no packed
/// linear, or a float `.weight` beside one, is refused by name.
fn quant_shards(f: &mut GgufFile, shards: Vec<PathBuf>, quant: &super::gptq::Quant) -> Result<(), ImportError> {
    use std::collections::{HashMap, HashSet};
    let bad = |path: &Path, reason: String| ImportError::Parse { file: path.to_path_buf(), reason };
    let mut headers = Vec::new();
    for path in &shards {
        headers.push(SafetensorsHeader::open(path).map_err(|e| bad(path, e.to_string()))?);
    }
    // name → (shard, entry)
    let mut at: HashMap<&str, (usize, &crate::safetensors::TensorEntry)> = HashMap::new();
    for (i, h) in headers.iter().enumerate() {
        for (name, t) in &h.tensors {
            if at.insert(name, (i, t)).is_some() {
                return Err(bad(&shards[i], format!("'{name}' is there twice")));
            }
        }
    }
    let packed = quant.kind.packed();
    let companions = [".qzeros", ".scales", ".g_idx", ".weight_scale", ".weight_zero_point", ".weight_shape"];
    let mut consumed: HashSet<&str> = HashSet::new();
    let mut linears: Vec<(&str, usize)> = Vec::new(); // (prefix, shard of the packed tensor)
    for (name, (i, _)) in &at {
        if let Some(prefix) = name.strip_suffix(packed) {
            linears.push((prefix, *i));
            consumed.insert(name);
            for c in companions {
                if let Some((full, _)) = at.get_key_value(format!("{prefix}{c}").as_str()) {
                    consumed.insert(*full);
                }
            }
            if at.contains_key(format!("{prefix}.weight").as_str()) {
                return Err(bad(&shards[*i], format!("'{prefix}' has both a packed tensor and a float .weight")));
            }
        }
    }
    if linears.is_empty() {
        return Err(bad(&shards[0], format!("the quant config names a packed layout, and no tensor ends in {packed}")));
    }
    for name in at.keys() {
        if companions.iter().any(|c| name.ends_with(c)) && !consumed.contains(name) {
            return Err(bad(&shards[at[name].0], format!("'{name}' is a quant companion with no packed linear beside it")));
        }
    }
    linears.sort();
    let read = |name: &str| -> Result<Vec<u8>, ImportError> {
        use std::io::{Read, Seek, SeekFrom};
        let (i, t) = at[name];
        let path = &shards[i];
        let mut file = std::fs::File::open(path).map_err(|e| bad(path, e.to_string()))?;
        file.seek(SeekFrom::Start(headers[i].data_offset + t.offsets.0)).map_err(|e| bad(path, e.to_string()))?;
        let mut bytes = vec![0u8; usize::try_from(t.byte_len()).map_err(|_| bad(path, format!("'{name}' is wider than memory")))?];
        file.read_exact(&mut bytes).map_err(|e| bad(path, e.to_string()))?;
        Ok(bytes)
    };
    let words = |name: &str| -> Result<Vec<i32>, ImportError> {
        let (i, t) = at[name];
        if t.dtype != "I32" {
            return Err(bad(&shards[i], format!("'{name}' is {}, not I32", t.dtype)));
        }
        Ok(read(name)?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    };
    let floats = |name: &str| -> Result<Vec<f32>, ImportError> {
        let (i, t) = at[name];
        let bytes = read(name)?;
        match t.dtype.as_str() {
            "F32" => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect()),
            "F16" => Ok(bytes.chunks_exact(2).map(|c| f32::from(half::f16::from_bits(u16::from_le_bytes(c.try_into().expect("2 bytes"))))).collect()),
            "BF16" => Ok(bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes(c.try_into().expect("2 bytes"))) << 16)).collect()),
            other => Err(bad(&shards[i], format!("'{name}' is {other}, not a float type"))),
        }
    };
    let shape2 = |name: &str| -> Result<[usize; 2], ImportError> {
        let (i, t) = at[name];
        match t.shape.as_slice() {
            [a, b] => Ok([usize::try_from(*a).unwrap_or(usize::MAX), usize::try_from(*b).unwrap_or(usize::MAX)]),
            s => Err(bad(&shards[i], format!("'{name}' shape {s:?} is not a matrix"))),
        }
    };
    for (i, h) in headers.iter().enumerate() {
        let path = &shards[i];
        let start = f.tensors.len();
        let mut placed = Ok(());
        for (name, t) in h.tensors.iter().filter(|(n, _)| !beside(n) && !consumed.contains(n.as_str())) {
            let dtype = match t.dtype.as_str() {
                "F32" => Ok(GgmlType::F32),
                "F16" => Ok(GgmlType::F16),
                "BF16" => Ok(GgmlType::BF16),
                other => Err(format!("'{name}' is {other}, not a float type")),
            };
            placed = placed.and(dtype.and_then(|dtype| entry(f, name, &t.shape, dtype, t.offsets.0)));
        }
        f.shards.push(GgufShard { path: path.clone(), data_offset: h.data_offset, tensors: start..f.tensors.len(), held: None });
        placed.map_err(|e| bad(path, e))?;
        // This shard's packed linears, dequantized into one held payload.
        let start = f.tensors.len();
        let mut bytes: Vec<u8> = Vec::new();
        for (prefix, _) in linears.iter().filter(|(_, s)| *s == i) {
            let (scales_name, zeros_name) = match quant.kind {
                super::gptq::Kind::Compressed => (format!("{prefix}.weight_scale"), format!("{prefix}.weight_zero_point")),
                _ => (format!("{prefix}.scales"), format!("{prefix}.qzeros")),
            };
            if !at.contains_key(scales_name.as_str()) {
                return Err(bad(path, format!("'{prefix}' has no {}", scales_name.rsplit('.').next().unwrap_or("scales"))));
            }
            let qweight = words(&format!("{prefix}{packed}"))?;
            let scales = floats(&scales_name)?;
            let qzeros = at.contains_key(zeros_name.as_str()).then(|| words(&zeros_name)).transpose()?;
            let g_idx = at.contains_key(format!("{prefix}.g_idx").as_str()).then(|| words(&format!("{prefix}.g_idx"))).transpose()?;
            let p = super::gptq::Packed {
                qweight: &qweight,
                qweight_shape: shape2(&format!("{prefix}{packed}"))?,
                qzeros: match &qzeros {
                    Some(z) => Some((z.as_slice(), shape2(&zeros_name)?)),
                    None => None,
                },
                scales: &scales,
                scales_shape: if scales.len() == 1 { [1, 1] } else { shape2(&scales_name)? },
                g_idx: g_idx.as_deref(),
            };
            let (weight, [out, input]) = super::gptq::dequantize(quant, &format!("{prefix}{packed}"), &p).map_err(|e| bad(path, e))?;
            if at.contains_key(format!("{prefix}.weight_shape").as_str()) {
                let want = words(&format!("{prefix}.weight_shape"))?;
                if want.len() != 2 || want[0] as usize != out || want[1] as usize != input {
                    return Err(bad(path, format!("'{prefix}.weight_shape' {want:?} is not [{out}, {input}]")));
                }
            }
            let offset = bytes.len() as u64;
            bytes.extend(weight.iter().flat_map(|v| v.to_le_bytes()));
            entry(f, &format!("{prefix}.weight"), &[out as u64, input as u64], GgmlType::F32, offset).map_err(|e| bad(path, e))?;
        }
        if f.tensors.len() > start {
            f.shards.push(GgufShard { path: path.clone(), data_offset: 0, tensors: start..f.tensors.len(), held: Some(Arc::new(bytes)) });
        }
    }
    Ok(())
}
