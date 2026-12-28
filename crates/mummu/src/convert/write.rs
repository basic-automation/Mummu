//! Writing the converted model as a GGUF file of a mixture of experts: the
//! source file's header and every tensor outside the feed-forward parts as
//! they were, and per layer the always-on part as a shared expert
//! (`ffn_*_shexp`), the experts as banks (`ffn_*_exps`, f16) and the router
//! (`ffn_gate_inp`, f32) at the first layer of each block.
//!
//! One router choice covers `{arch}.expert_route_block` layers: the layers
//! after a block's first have no router of their own and use its choice.

use std::io::Write as _;
use std::path::Path;

use burn::tensor::Tensor;

use super::train::Moe;
use super::util::host;
use crate::gguf::{GgmlType, GgufFile, GgufValue};

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend_from_slice(&(s.len() as u64).to_le_bytes());
    o.extend_from_slice(s.as_bytes());
}

const fn kind(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::Str(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn put_value(o: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => o.push(*x),
        GgufValue::I8(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U16(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => o.push(u8::from(*x)),
        GgufValue::Str(s) => put_str(o, s),
        GgufValue::Array(a) => {
            o.extend_from_slice(&a.first().map_or(0, kind).to_le_bytes());
            o.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                put_value(o, x);
            }
        }
        GgufValue::U64(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => o.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => o.extend_from_slice(&x.to_le_bytes()),
    }
}

fn type_id(t: GgmlType) -> u32 {
    (0..64).find(|&i| GgmlType::from_id(i) == Some(t)).expect("every type has an id")
}

/// A tensor to write: name, ggml dims (fastest first), type id, bytes.
pub(crate) struct Out {
    pub(crate) name: String,
    pub(crate) dims: Vec<u64>,
    pub(crate) ty: u32,
    pub(crate) bytes: Vec<u8>,
}

fn f16(name: String, t: Tensor<3>) -> Out {
    let [a, b, c] = t.dims();
    let bytes = host(t).iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
    Out { name, dims: vec![c as u64, b as u64, a as u64], ty: 1, bytes }
}

/// Is this one of the dense feed-forward tensors the experts replace?
fn replaced(name: &str) -> bool {
    [".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"].iter().any(|s| name.ends_with(s))
}

/// Write `moe`, split from the model in `src`, to `out`.
///
/// # Errors
/// The source cannot be read (a split source is refused) or `out` written.
pub fn write(src: &GgufFile, moe: &Moe, act: super::teacher::Act, out: &Path) -> Result<(), String> {
    if !src.shards.is_empty() {
        return Err("a split source file is not supported here".into());
    }
    let arch = src.get("general.architecture").and_then(GgufValue::as_str).ok_or("no general.architecture")?.to_string();
    let k = |s: &str| format!("{arch}.{s}");
    let w0 = &moe.weights[0];
    let (core, h) = (w0[0].dims()[1], w0[3].dims()[1]);
    let set: Vec<(String, GgufValue)> = vec![
        (k("expert_count"), GgufValue::U32(moe.experts as u32)),
        (k("expert_used_count"), GgufValue::U32(moe.k as u32)),
        (k("expert_feed_forward_length"), GgufValue::U32(h as u32)),
        (k("expert_shared_count"), GgufValue::U32(1)),
        (k("expert_shared_feed_forward_length"), GgufValue::U32(core as u32)),
        // Every expert on (the tuning turns some off later): the weights are not
        // made to sum to one again over those left, so an expert turned off just drops out.
        (k("expert_weights_norm"), GgufValue::Bool(moe.k < moe.experts)),
        (k("expert_gating_func"), GgufValue::U32(1)),
        (k("expert_route_block"), GgufValue::U32(moe.block as u32)),
        // Experts of different widths: each layer's experts' real neuron counts,
        // layer after layer; the banks are padded with all-zero neurons.
        (k("expert_feed_forward_lengths"), GgufValue::Array(moe.weights.iter().flat_map(|w| host(w[3].clone().abs().sum_dim(2).greater_elem(0.0).float().sum_dim(1).reshape([moe.experts])).into_iter().map(|v| GgufValue::U32(v as u32))).collect())),
        (k("feed_forward.activation"), GgufValue::Str(act.name().into())),
    ];
    let mut meta: Vec<(String, GgufValue)> = src.metadata.iter().filter(|(n, _)| !set.iter().any(|(m, _)| m == n)).cloned().collect();
    meta.extend(set);
    let mut tensors: Vec<Out> = Vec::new();
    let mut file = std::fs::File::open(&src.path).map_err(|e| e.to_string())?;
    for t in &src.tensors {
        if replaced(&t.name) {
            continue;
        }
        let mut bytes = vec![0u8; t.byte_len() as usize];
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(src.data_offset + t.offset)).map_err(|e| e.to_string())?;
        std::io::Read::read_exact(&mut file, &mut bytes).map_err(|e| e.to_string())?;
        tensors.push(Out { name: t.name.clone(), dims: t.dims.clone(), ty: type_id(t.dtype), bytes });
    }
    for (l, w) in moe.weights.iter().enumerate() {
        let b = |s: &str| format!("blk.{l}.{s}.weight");
        tensors.push(f16(b("ffn_gate_shexp"), w[0].clone()));
        tensors.push(f16(b("ffn_up_shexp"), w[1].clone()));
        tensors.push(f16(b("ffn_down_shexp"), w[2].clone()));
        tensors.push(f16(b("ffn_gate_exps"), w[3].clone()));
        tensors.push(f16(b("ffn_up_exps"), w[4].clone()));
        // [e, h, width] -> [e, width, h]: each expert's down matrix, rows the width.
        tensors.push(f16(b("ffn_down_exps"), w[5].clone().swap_dims(1, 2)));
        if l % moe.block == 0 {
            let r = &moe.routers[l / moe.block];
            let [e, d] = r.dims();
            let bytes = host(r.clone()).iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push(Out { name: b("ffn_gate_inp"), dims: vec![d as u64, e as u64], ty: 0, bytes });
        }
    }
    // Shared experts are [1, rows, cols]: drop the leading 1.
    for t in &mut tensors {
        if t.name.contains("_shexp") {
            t.dims.truncate(2);
        }
    }
    emit(&meta, &tensors, src.alignment, out)
}

/// An f32 tensor to write, its dims outermost first (as burn has them).
pub(crate) fn f32_out(name: String, dims: &[usize], v: &[f32]) -> Out {
    Out { name, dims: dims.iter().rev().map(|&d| d as u64).collect(), ty: 0, bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
}

/// Write a GGUF file of `meta` and `tensors` to `out` (through a temporary file).
pub(crate) fn emit(meta: &[(String, GgufValue)], tensors: &[Out], align: u64, out: &Path) -> Result<(), String> {
    let mut head = Vec::new();
    head.extend_from_slice(b"GGUF");
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (n, v) in meta {
        put_str(&mut head, n);
        head.extend_from_slice(&kind(v).to_le_bytes());
        put_value(&mut head, v);
    }
    let mut offset = 0u64;
    for t in tensors {
        put_str(&mut head, &t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + t.bytes.len() as u64).div_ceil(align) * align;
    }
    head.resize((head.len() as u64).div_ceil(align) as usize * align as usize, 0);
    let tmp = out.with_extension("new");
    let mut o = std::io::BufWriter::new(std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    o.write_all(&head).map_err(|e| e.to_string())?;
    for t in tensors {
        o.write_all(&t.bytes).map_err(|e| e.to_string())?;
        let pad = (t.bytes.len() as u64).div_ceil(align) * align - t.bytes.len() as u64;
        o.write_all(&vec![0u8; pad as usize]).map_err(|e| e.to_string())?;
    }
    o.flush().map_err(|e| e.to_string())?;
    drop(o);
    std::fs::rename(&tmp, out).map_err(|e| e.to_string())
}
