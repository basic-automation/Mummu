//! Writing a Qwen3 search model (embedder or reranker) as a mixture of
//! experts, every expert on, in the loader's names ("Names a converted search
//! model's GGUF needs"): the network as a language model's (gated experts in
//! layout v3, a shared expert, a router), the byte-level BPE tokenizer as
//! `tokenizer.ggml.*`, and the search keys of [`super::search_meta`] (with a
//! reranker's `cls.output.weight`).
//!
//! Every expert on: the router only selects and each selected expert is
//! added with weight one, so with all of them on the layer is the dense part
//! it was split from, up to `Q8_0` rounding of gate, up and down. Every other
//! tensor keeps the checkpoint's own type (bf16 stays bf16), bit for bit.

use std::collections::HashMap;
use std::path::Path;

use super::super::kokoro::Dict;
use super::super::write::{Out, emit, f32_out};
use crate::gguf::{GgmlType, GgufFile, GgufValue};

/// A tensor in the checkpoint's own float type (dims outermost first).
fn typed(name: String, dims: &[usize], v: &[f32], ty: GgmlType) -> Out {
    let bytes: Vec<u8> = match ty {
        GgmlType::BF16 => v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        GgmlType::F16 => v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect(),
        _ => return f32_out(name, dims, v),
    };
    let id = match ty {
        GgmlType::BF16 => 30,
        _ => 1,
    };
    Out { name, dims: dims.iter().rev().map(|&d| d as u64).collect(), ty: id, bytes }
}

fn is_ffn(name: &str) -> bool {
    name.starts_with("blk.") && [".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"].iter().any(|s| name.ends_with(s))
}

/// The byte-level BPE `tokenizer.json` of a Qwen3 checkpoint as llama.cpp's
/// `tokenizer.ggml.*` keys (`gpt2`, pre-tokenizer `qwen2`): every token by
/// id, the added ones control (special) or user-defined (no fillers for the
/// table's rows past them, which the loader allows); the merges; no start token; the end token the
/// post-processor appends, if it appends one (`add_eos_token`).
///
/// # Errors
/// The file cannot be read or is not byte-level BPE.
pub fn byte_level(path: &Path) -> Result<Vec<(String, GgufValue)>, String> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|e| e.to_string())?;
    let model = &v["model"];
    if model["type"].as_str() != Some("BPE") {
        return Err(format!("{}: a {:?} tokenizer, not BPE", path.display(), model["type"]));
    }
    let vocab = model["vocab"].as_object().ok_or("no vocab")?;
    let mut tokens: Vec<Option<(String, i32)>> = Vec::new();
    let mut put = |id: usize, t: String, ty: i32| {
        if id >= tokens.len() {
            tokens.resize(id + 1, None);
        }
        tokens[id] = Some((t, ty));
    };
    for (t, id) in vocab {
        put(id.as_u64().ok_or("a vocab id is not a number")? as usize, t.clone(), 1);
    }
    for a in v["added_tokens"].as_array().into_iter().flatten() {
        let id = a["id"].as_u64().ok_or("an added token without id")? as usize;
        let special = a["special"].as_bool() == Some(true);
        put(id, a["content"].as_str().ok_or("an added token without content")?.to_string(), if special { 3 } else { 4 });
    }
    let (mut texts, mut types) = (Vec::with_capacity(tokens.len()), Vec::with_capacity(tokens.len()));
    for (i, t) in tokens.iter().enumerate() {
        let (t, ty) = t.clone().ok_or_else(|| format!("{}: no token at id {i}", path.display()))?;
        texts.push(GgufValue::Str(t));
        types.push(GgufValue::I32(ty));
    }
    let merges: Vec<GgufValue> = model["merges"]
        .as_array()
        .ok_or("no merges")?
        .iter()
        .map(|m| match m {
            serde_json::Value::String(s) => Ok(s.clone()),
            serde_json::Value::Array(p) if p.len() == 2 => Ok(format!("{} {}", p[0].as_str().unwrap_or_default(), p[1].as_str().unwrap_or_default())),
            o => Err(format!("a merge {o}")),
        })
        .map(|r| r.map(GgufValue::Str))
        .collect::<Result<_, String>>()?;
    // The token the post-processor ends every text with.
    fn single(p: &serde_json::Value) -> Option<&serde_json::Value> {
        if p.get("single").is_some() {
            return Some(p);
        }
        p.get("processors")?.as_array()?.iter().find_map(single)
    }
    let end = single(&v["post_processor"]).and_then(|t| {
        let last = t["single"].as_array()?.last()?;
        let name = last.get("SpecialToken")?.get("id")?.as_str()?;
        t["special_tokens"][name]["ids"].as_array()?.first()?.as_u64()
    });
    let mut out = vec![
        ("tokenizer.ggml.model".into(), GgufValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), GgufValue::Str("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), GgufValue::Array(texts)),
        ("tokenizer.ggml.token_type".into(), GgufValue::Array(types)),
        ("tokenizer.ggml.merges".into(), GgufValue::Array(merges)),
        ("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), GgufValue::Bool(end.is_some())),
    ];
    if let Some(e) = end {
        out.push(("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(e as u32)));
    }
    Ok(out)
}

/// Write the Qwen3 search model in `dir`, split by `group` (`-1` always on,
/// else an expert of `experts`, a power of two), to `out/model.gguf`, every
/// expert on, with its tokenizer and search keys. `convert.blk.N.order` lists
/// the checkpoint neuron of every written one (shared first, then expert
/// after expert), so [`dense_from_file`] puts them back.
///
/// # Errors
/// The checkpoint cannot be read, `group` does not fit it, or `out` cannot be written.
pub fn write(dir: &Path, group: &[Vec<i32>], experts: usize, out: &Path) -> Result<(), String> {
    let kind = super::kind(dir)?;
    let f = crate::onboard::hf::open(dir, false).map_err(|e| e.to_string())?;
    let rows = f.tensor("token_embd.weight").map(|t| t.dims[1] as usize).ok_or("no token_embd.weight")?;
    let mut extra = super::search_meta(dir, kind)?;
    extra.extend(byte_level(&dir.join("tokenizer.json"))?);
    let mut tensors = Vec::new();
    if kind == super::Kind::Reranker {
        let r = super::Texts::open(dir, kind)?;
        let super::Texts::Pair { yes, no, .. } = r else { unreachable!() };
        let table = if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let all = f.read_tensor_f32(table).map_err(|e| e.to_string())?;
        let width = all.len() / rows;
        let pick: Vec<f32> = [yes, no].iter().flat_map(|&t| all[t as usize * width..(t as usize + 1) * width].iter().copied()).collect();
        tensors.push(f32_out("cls.output.weight".into(), &[2, width], &pick));
    }
    write_file(&f, group, experts, &extra, tensors, &out.join("model.gguf"))?;
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "modules.json", "config_sentence_transformers.json", "sentence_bert_config.json", "1_Pooling/config.json", "chat_template.jinja", "generation_config.json"] {
        let from = dir.join(name);
        if from.is_file() {
            let to = out.join(name);
            std::fs::create_dir_all(to.parent().unwrap()).map_err(|e| e.to_string())?;
            std::fs::copy(&from, &to).map_err(|e| format!("{}: {e}", from.display()))?;
        }
    }
    Ok(())
}

/// Write the checkpoint `f` split by `group` (per layer, each neuron's
/// expert or -1 for the always-on part) into `out`, in the text-model expert
/// layout v3 with every expert on: gate, up and down `Q8_0` (experts end to
/// end, each down part rounded to 32 units with zero units), the router f32
/// ([`super::v3::router`]: it only selects, each selected expert is added with
/// weight one, so down is stored as it is), every other tensor in its own
/// type; `extra` header keys and `more` tensors added.
///
/// # Errors
/// The grouping does not fit the checkpoint, an expert is empty, or `out`
/// cannot be written.
pub fn write_file(f: &GgufFile, group: &[Vec<i32>], experts: usize, extra: &[(String, GgufValue)], more: Vec<Out>, out: &Path) -> Result<(), String> {
    use super::v3::{q8_down, q8_rows, router, shared_len};
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let read = |name: &str| f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"));
    let layers = (0..).take_while(|l| f.tensor(&format!("blk.{l}.ffn_gate.weight")).is_some()).count();
    if group.len() != layers {
        return Err(format!("the grouping has {} layers, the checkpoint {layers}", group.len()));
    }
    let mut tensors = more;
    for t in f.tensors.iter().filter(|t| !is_ffn(&t.name)) {
        let dims: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        tensors.push(typed(t.name.clone(), &dims, &read(&t.name)?, t.dtype));
    }
    let mut meta: Vec<(String, GgufValue)> = Vec::new();
    let (mut lengths, mut cores, mut widest) = (Vec::new(), Vec::new(), 0usize);
    for (l, g) in group.iter().enumerate() {
        let p = format!("blk.{l}");
        let (gate, up, down) = (read(&format!("{p}.ffn_gate.weight"))?, read(&format!("{p}.ffn_up.weight"))?, read(&format!("{p}.ffn_down.weight"))?);
        let inter = g.len();
        let width = gate.len() / inter;
        if gate.len() != inter * width || down.len() != inter * width {
            return Err(format!("layer {l}: the grouping has {inter} neurons, the checkpoint does not"));
        }
        if let Some(&bad) = g.iter().find(|&&e| e >= experts as i32 || e < -1) {
            return Err(format!("layer {l}: group {bad} is not an expert of {experts} (or -1)"));
        }
        let core: Vec<usize> = (0..inter).filter(|&j| g[j] < 0).collect();
        let each: Vec<Vec<usize>> = (0..experts as i32).map(|e| (0..inter).filter(|&j| g[j] == e).collect()).collect();
        if let Some(e) = each.iter().position(Vec::is_empty) {
            return Err(format!("layer {l}: expert {e} has no neurons"));
        }
        let packed: Vec<usize> = each.iter().flatten().copied().collect();
        if !core.is_empty() {
            tensors.push(q8_rows(format!("{p}.ffn_gate_shexp.weight"), &gate, width, &core)?);
            tensors.push(q8_rows(format!("{p}.ffn_up_shexp.weight"), &up, width, &core)?);
            tensors.push(q8_down(format!("{p}.ffn_down_shexp.weight"), &down, inter, &[&core], 1.0));
        }
        tensors.push(q8_rows(format!("{p}.ffn_gate_exps.weight"), &gate, width, &packed)?);
        tensors.push(q8_rows(format!("{p}.ffn_up_exps.weight"), &up, width, &packed)?);
        let parts: Vec<&[usize]> = each.iter().map(Vec::as_slice).collect();
        tensors.push(q8_down(format!("{p}.ffn_down_exps.weight"), &down, inter, &parts, 1.0));
        // The gate rows decide which neurons fire: the router follows them.
        let r = router(&gate, width, &each).map_err(|e| format!("layer {l}: {e}"))?;
        tensors.push(f32_out(format!("{p}.ffn_gate_inp.weight"), &[experts, width], &r));
        lengths.extend(each.iter().map(|m| GgufValue::U32(m.len() as u32)));
        cores.push(core.len());
        widest = widest.max(each.iter().map(Vec::len).max().unwrap_or(0));
        let order: Vec<GgufValue> = core.iter().chain(&packed).map(|&j| GgufValue::U32(j as u32)).collect();
        meta.push((format!("convert.{p}.order"), GgufValue::Array(order)));
    }
    let k = |s: &str| format!("{arch}.{s}");
    meta.extend([
        (k("expert_count"), GgufValue::U32(experts as u32)),
        (k("expert_used_count"), GgufValue::U32(experts as u32)),
        (k("expert_feed_forward_length"), GgufValue::U32(widest as u32)),
        (k("expert_feed_forward_lengths"), GgufValue::Array(lengths)),
        (k("expert_shared_count"), GgufValue::U32(u32::from(cores.iter().any(|&c| c > 0)))),
        (k("expert_shared_feed_forward_length"), shared_len(&cores)),
        (k("expert_weights_norm"), GgufValue::Bool(false)),
        (k("expert_gating_func"), GgufValue::U32(1)),
        (k("expert_route_block"), GgufValue::U32(1)),
        (k(super::v3::SELECTION_ONLY), GgufValue::Bool(true)),
        ("convert.layout".into(), GgufValue::U32(3)),
    ]);
    meta.extend(extra.iter().cloned());
    let mut all: Vec<(String, GgufValue)> = f.metadata.iter().filter(|(n, _)| !meta.iter().any(|(m, _)| m == n)).cloned().collect();
    all.extend(meta);
    if let Some(p) = out.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    emit(&all, &tensors, 32, out)
}

fn u32s(f: &GgufFile, key: &str) -> Result<Vec<usize>, String> {
    match f.get(key) {
        Some(GgufValue::Array(a)) => a.iter().map(|v| v.as_u64().or_else(|| v.as_i64().and_then(|x| u64::try_from(x).ok())).map(|x| x as usize).ok_or_else(|| format!("{key}: not a whole number"))).collect(),
        _ => Err(format!("{key} is not in {}", f.path.display())),
    }
}

/// The checkpoint's feed-forward tensors back from a file [`write`] wrote
/// (`blk.N.ffn_{gate,up,down}.weight`, f32, as `Q8_0` gave them back), each
/// neuron at its own place; and the grouping it was written with.
///
/// # Errors
/// The file is not one [`write`] wrote.
pub fn dense_from_file(f: &GgufFile) -> Result<(Dict, Vec<Vec<i32>>), String> {
    let arch = f.get("general.architecture").and_then(GgufValue::as_str).unwrap_or_default().to_string();
    let experts = f.get(&format!("{arch}.expert_count")).and_then(GgufValue::as_u64).ok_or("no expert_count")? as usize;
    let lengths = u32s(f, &format!("{arch}.expert_feed_forward_lengths"))?;
    let layers = lengths.len() / experts.max(1);
    let cores = super::v3::shared_of(f.get(&format!("{arch}.expert_shared_feed_forward_length")), layers);
    let read = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = f.tensor(name).ok_or_else(|| format!("{name} is missing"))?;
        Ok((t.dims.iter().rev().map(|&d| d as usize).collect(), f.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?))
    };
    let mut d: Dict = HashMap::new();
    let mut groups = Vec::new();
    for (l, &core) in cores.iter().enumerate() {
        let p = format!("blk.{l}");
        let order = u32s(f, &format!("convert.{p}.order"))?;
        let inter = order.len();
        let widths = &lengths[l * experts..(l + 1) * experts];
        let (eg, eu, ed) = (read(&format!("{p}.ffn_gate_exps.weight"))?, read(&format!("{p}.ffn_up_exps.weight"))?, read(&format!("{p}.ffn_down_exps.weight"))?);
        let width = eg.0[1];
        let n: usize = widths.iter().sum();
        let ed = super::v3::unpad(&ed.1, width, widths).map_err(|e| format!("{p}.ffn_down_exps: {e}"))?;
        let (sg, su, sd) = if core > 0 {
            let sd = read(&format!("{p}.ffn_down_shexp.weight"))?;
            (read(&format!("{p}.ffn_gate_shexp.weight"))?.1, read(&format!("{p}.ffn_up_shexp.weight"))?.1, super::v3::unpad(&sd.1, width, &[core]).map_err(|e| format!("{p}.ffn_down_shexp: {e}"))?)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        if core + n != inter {
            return Err(format!("{p}: {core} always-on and {n} expert neurons, {inter} in the order"));
        }
        let (mut gate, mut up, mut down) = (vec![0.0f32; inter * width], vec![0.0f32; inter * width], vec![0.0f32; width * inter]);
        let mut g = vec![-1i32; inter];
        for (i, &j) in order.iter().enumerate() {
            let (src_g, src_u, src_d, row, cols) = if i < core { (&sg, &su, &sd, i, core) } else { (&eg.1, &eu.1, &ed, i - core, n) };
            gate[j * width..(j + 1) * width].copy_from_slice(&src_g[row * width..(row + 1) * width]);
            up[j * width..(j + 1) * width].copy_from_slice(&src_u[row * width..(row + 1) * width]);
            for o in 0..width {
                down[o * inter + j] = src_d[o * cols + row];
            }
        }
        let mut at = core;
        for (e, &w) in widths.iter().enumerate() {
            for &j in &order[at..at + w] {
                g[j] = e as i32;
            }
            at += w;
        }
        d.insert(format!("{p}.ffn_gate.weight"), (vec![inter, width], gate));
        d.insert(format!("{p}.ffn_up.weight"), (vec![inter, width], up));
        d.insert(format!("{p}.ffn_down.weight"), (vec![width, inter], down));
        groups.push(g);
    }
    Ok((d, groups))
}
