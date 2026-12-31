//! Writing the converted model as a GGUF file of a mixture of experts: the
//! source file's header and every tensor outside the feed-forward parts as
//! they were, and per layer the always-on part as a shared expert
//! (`ffn_*_shexp`), the experts end to end (`ffn_*_exps`, layout v3: every
//! tensor in the source's own type; gate and up the source's row bytes;
//! down copied from a float source, `Q8_0` where the regrouping cuts a
//! quantized source's blocks) and the router
//! (`ffn_gate_inp`, f32) at the first layer of each block.
//!
//! One router choice covers `{arch}.expert_route_block` layers: the layers
//! after a block's first have no router of their own and use its choice.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::Path;

use burn::tensor::Tensor;
use faer::Mat;
use mummu_format::{
    AdaptiveBlock, AdjustLevel, AlignmentAnchor, BlobHandle, BuddyPacker, ByteSpan,
    CANONICAL_PROBE_SET_V1, CouplingHint, CurveFamily, CurveMissEntry, CurveSection,
    DeltaTensorRef, ExpertWidth, FORMAT_VERSION, GraphTopology, Header, Manifest, MummuWriter, Op,
    PAGE_ALIGN, Precision, RouteRate, RouterSpec, StateSpec, SubMoE, TensorEntry, TensorRole,
    TokenizerBlock, canonical_v1_id,
};
use sha2::{Digest as _, Sha256};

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


/// Is this one of the dense feed-forward tensors the experts replace?
fn replaced(name: &str) -> bool {
    [".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"].iter().any(|s| name.ends_with(s))
}

/// Units an expert takes in `ffn_down_exps` (layout v3): its real width
/// rounded up to the block of the tensor's type (32 for `Q8_0`).
#[must_use]
pub const fn rounded(width: usize, block: usize) -> usize {
    width.div_ceil(block) * block
}

/// Units in a `Q8_0` block: every expert's down part starts on one.
const Q8: usize = 32;

/// Header key (`{arch}.` before it): the router only chooses which experts
/// run, and each chosen expert is added with weight 1 (as gateless and voice
/// experts are). Down parts are then written unscaled, so every expert on
/// is the dense layer exactly (before the down parts' `Q8_0`).
pub const SELECTION_ONLY: &str = "expert_selection_only";

/// A tensor's raw bytes from the source file.
fn raw(src: &GgufFile, name: &str) -> Result<(crate::gguf::GgufTensorInfo, Vec<u8>), String> {
    let t = src.tensor(name).ok_or_else(|| format!("{name} is not in {}", src.path.display()))?.clone();
    let bytes = src.read_tensor_raw(name).map_err(|e| format!("{name}: {e}"))?;
    Ok((t, bytes))
}

/// The rows `rows` of the source matrix `name` (`[hidden, inter]` in ggml
/// order: a neuron is a row of whole blocks along hidden), their bytes
/// copied unchanged in that order (any type: a float source's rows too), after checking that the split model's
/// rows `want` (`[rows.len()…, hidden]`, real rows first) are those rows.
fn copied(src: &GgufFile, name: &str, rows: &[i64], want: &[f32], what: &str) -> Result<(GgmlType, u64, Vec<u8>), String> {
    let (t, bytes) = raw(src, name)?;
    let (hidden, inter) = (t.dims[0] as usize, t.dims[1] as usize);
    let row = bytes.len() / inter;
    let dense = src.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?;
    let mut out = Vec::with_capacity(rows.len() * row);
    for (j, &r) in rows.iter().enumerate() {
        let r = r as usize;
        let (a, b) = (&dense[r * hidden..(r + 1) * hidden], &want[j * hidden..(j + 1) * hidden]);
        if a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6 * x.abs().max(1.0)) {
            return Err(format!("{what}: neuron {r} is not the source's row of {name}: layout v3 copies the source rows, so its gate and up parts must be untrained"));
        }
        out.extend_from_slice(&bytes[r * row..(r + 1) * row]);
    }
    Ok((t.dtype, hidden as u64, out))
}

/// A float source's down part (`[inter, hidden]` in ggml order) regrouped
/// without rounding anything: per output row, the units `groups` (expert
/// after expert) in that order, each value's bytes copied. The split's
/// values `want[g]` (`[hidden, width]`, row-major) are checked against them.
fn down_copied(src: &GgufFile, name: &str, groups: &[Vec<i64>], want: &[Vec<f32>], what: &str) -> Result<(GgmlType, u64, Vec<u8>), String> {
    let (t, bytes) = raw(src, name)?;
    let (inter, hidden) = (t.dims[0] as usize, t.dims[1] as usize);
    let es = (t.dtype.bytes_per_block() / t.dtype.block_size()) as usize;
    let dense = src.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"))?;
    let n: usize = groups.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(n * hidden * es);
    for r in 0..hidden {
        for (g, w) in groups.iter().zip(want) {
            for (j, &c) in g.iter().enumerate() {
                let (c, x, y) = (c as usize, dense[r * inter + c as usize], w[r * g.len() + j]);
                if (x - y).abs() > 1e-6 * x.abs().max(1.0) {
                    return Err(format!("{what}: unit {c} is not the source's column of {name}: its down part must be untrained"));
                }
                out.extend_from_slice(&bytes[(r * inter + c) * es..(r * inter + c + 1) * es]);
            }
        }
    }
    Ok((t.dtype, n as u64, out))
}

/// The value with the largest magnitude in a block, with its sign (the
/// first such, as ggml takes it).
fn signed_max(x: &[f32]) -> f32 {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    max
}

/// ggml's `quantize_row_q4_0_ref`: blocks of 32, an f16 scale `max/-8` and
/// 16 bytes of nibbles (low nibbles the first 16 values, high the last 16).
fn q4_0_bytes(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    for b in x.chunks_exact(32) {
        let d = signed_max(b) / -8.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            // C's (int8_t) cast truncates toward zero; MIN(15, ·).
            let q = |v: f32| ((v * id + 8.5) as i8).min(15) as u8;
            out.push(q(b[j]) | (q(b[16 + j]) << 4));
        }
    }
    out
}

/// ggml's `quantize_row_q5_0_ref`: blocks of 32, an f16 scale `max/-16`,
/// 4 bytes of fifth bits, 16 bytes of low nibbles.
fn q5_0_bytes(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 22);
    for b in x.chunks_exact(32) {
        let d = signed_max(b) / -16.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let (mut qh, mut qs) = (0u32, [0u8; 16]);
        for j in 0..16 {
            let q = |v: f32| ((v * id + 16.5) as i8).min(31) as u8;
            let (a, c) = (q(b[j]), q(b[16 + j]));
            qs[j] = (a & 0x0F) | ((c & 0x0F) << 4);
            qh |= u32::from((a & 0x10) >> 4) << j;
            qh |= u32::from((c & 0x10) >> 4) << (j + 16);
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

/// A down type by name: `q4_0`, `q5_0` or `q8_0`.
///
/// # Errors
/// Any other name.
pub fn down_type(name: &str) -> Result<GgmlType, String> {
    match name {
        "q4_0" => Ok(GgmlType::Q40),
        "q5_0" => Ok(GgmlType::Q50),
        "q8_0" => Ok(GgmlType::Q80),
        other => Err(format!("down type {other}: q4_0, q5_0 or q8_0")),
    }
}

/// ggml's `nearest_int` (round half to even, as its float trick does).
fn nearest_int(v: f32) -> i32 {
    v.round_ties_even() as i32
}

/// ggml's `make_qx_quants`, exactly: the scale of `x` on levels `-nmax..nmax-1`
/// that minimises the weighted squared error, searched over 19 candidate
/// scales around `-nmax/max`; `L` gets the levels plus `nmax`. Weights: `qw`,
/// or for `rmse_type` 1 `x²` (2: 1, 3: `|x|`, else `sqrt|x|`).
fn make_qx_quants(n: usize, nmax: i32, x: &[f32], l: &mut [i8], rmse_type: i32, qw: Option<&[f32]>) -> f32 {
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in &x[..n] {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l[..n].fill(0);
        return 0.0;
    }
    let mut iscale = -(nmax as f32) / max;
    let clamp = |q: i32| q.clamp(-nmax, nmax - 1);
    if rmse_type == 0 {
        for i in 0..n {
            l[i] = (nmax + clamp(nearest_int(iscale * x[i]))) as i8;
        }
        return 1.0 / iscale;
    }
    let (rmse_type, return_early) = if rmse_type < 0 { (-rmse_type, true) } else { (rmse_type, false) };
    let w = |i: usize| match qw {
        Some(q) => q[i],
        None => match rmse_type {
            1 => x[i] * x[i],
            2 => 1.0,
            3 => x[i].abs(),
            _ => x[i].abs().sqrt(),
        },
    };
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..n {
        let q = clamp(nearest_int(iscale * x[i]));
        l[i] = (q + nmax) as i8;
        let wi = w(i);
        sumlx += wi * x[i] * q as f32;
        suml2 += wi * (q * q) as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    if return_early {
        return if suml2 > 0.0 { 0.5 * (scale + 1.0 / iscale) } else { 1.0 / iscale };
    }
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let q = clamp(nearest_int(iscale * x[i]));
            let wi = w(i);
            sumlx += wi * x[i] * q as f32;
            suml2 += wi * (q * q) as f32;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                l[i] = (nmax + clamp(nearest_int(iscale * x[i]))) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// Per-block weights for the search: ggml's `quantize_row_q{4,5}_0_impl` with an
/// importance matrix (`qw[j]·sqrt(σ² + x²)`, σ² the row's mean square), or,
/// without one, `None` (make_qx_quants then weighs by `x²`).
fn block_weights(row: &[f32], imatrix: Option<&[f32]>) -> Option<Vec<f32>> {
    let im = imatrix?;
    let sigma2 = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    Some(row.iter().zip(im).map(|(x, q)| q * (sigma2 + x * x).sqrt()).collect())
}

/// `Q4_0` by the error-minimising search (ggml's `quantize_row_q4_0_impl`
/// layout and `make_qx_quants(32, 8, ·, ·, 1, w)`).
fn q4_0_search_bytes(x: &[f32], imatrix: Option<&[f32]>) -> Vec<u8> {
    let wts = block_weights(x, imatrix);
    let mut out = Vec::with_capacity(x.len() / 32 * 18);
    let mut l = [0i8; 32];
    for (ib, b) in x.chunks_exact(32).enumerate() {
        let d = make_qx_quants(32, 8, b, &mut l, 1, wts.as_ref().map(|w| &w[32 * ib..32 * ib + 32]));
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            out.push((l[j] as u8) | ((l[j + 16] as u8) << 4));
        }
    }
    out
}

/// `Q5_0` by the error-minimising search (`quantize_row_q5_0_impl`, `make_qx_quants(32, 16, …)`).
fn q5_0_search_bytes(x: &[f32], imatrix: Option<&[f32]>) -> Vec<u8> {
    let wts = block_weights(x, imatrix);
    let mut out = Vec::with_capacity(x.len() / 32 * 22);
    let mut l = [0i8; 32];
    for (ib, b) in x.chunks_exact(32).enumerate() {
        let d = make_qx_quants(32, 16, b, &mut l, 1, wts.as_ref().map(|w| &w[32 * ib..32 * ib + 32]));
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let (mut qh, mut qs) = (0u32, [0u8; 16]);
        for j in 0..16 {
            let (a, c) = (l[j] as u8, l[j + 16] as u8);
            qs[j] = (a & 0x0F) | ((c & 0x0F) << 4);
            qh |= u32::from((a & 0x10) >> 4) << j;
            qh |= u32::from((c & 0x10) >> 4) << (j + 16);
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    out
}

/// Which `Q4_0` / `Q5_0` quantizer the writer uses: ggml's reference
/// (`max/-8`, what llama-quantize does without an importance matrix) unless
/// `QSEARCH` is set, then the error-minimising search.
fn search() -> bool {
    std::env::var_os("QSEARCH").is_some()
}

/// Types a quantized source's down part may be written in (blocks of 32):
/// `Q4_0`, `Q5_0` (reference or searched, see [`search`]) or `Q8_0`.
fn quantize32(ty: GgmlType, x: &[f32]) -> Vec<u8> {
    match ty {
        GgmlType::Q40 if search() => q4_0_search_bytes(x, None),
        GgmlType::Q50 if search() => q5_0_search_bytes(x, None),
        GgmlType::Q40 => q4_0_bytes(x),
        GgmlType::Q50 => q5_0_bytes(x),
        GgmlType::Q80 => crate::nn::kquant::q8_0_bytes(x),
        other => panic!("down parts are written as Q4_0, Q5_0 or Q8_0, not {other:?}"),
    }
}

/// Down part in `ty` (a type of 32-unit blocks), `[Σ rounded widths, hidden]`
/// in ggml order: per output row, each expert's units (`parts[e]`,
/// `[hidden, width]`, row-major) then zero units up to its rounded width.
fn down_q8(hidden: usize, parts: &[(usize, Vec<f32>)], ty: GgmlType) -> (u64, Vec<u8>) {
    let n: usize = parts.iter().map(|(w, _)| rounded(*w, Q8)).sum();
    let mut row = vec![0f32; n];
    let mut out = Vec::with_capacity(hidden * n / Q8 * 34);
    for r in 0..hidden {
        row.fill(0.0);
        let mut at = 0;
        for (w, v) in parts {
            row[at..at + w].copy_from_slice(&v[r * w..(r + 1) * w]);
            at += rounded(*w, Q8);
        }
        out.extend(quantize32(ty, &row));
    }
    (n as u64, out)
}

/// Write `moe`, split from the model in `src` by `group` (per layer, each
/// neuron's expert or [`super::group::ALWAYS`]), to `out` in the text-model
/// expert layout v3: gate and up parts end to end (`[hidden, Σ widths]`,
/// the source's own type, each neuron's row bytes copied from the source),
/// down parts `[Σ rounded widths, hidden]`: a float source's values copied
/// in its type (no rounding), a quantized source's in `down` (`Q4_0`,
/// `Q5_0` or `Q8_0`: the regrouping cuts its blocks; each expert rounded up
/// to 32 units, zero padding), the always-on part as one shared expert of the
/// same types, the router f32.
///
/// # Errors
/// The source cannot be read (a split source is refused), `out` already
/// exists (a new version takes a new name), the split model's gate or up
/// parts are not the source's rows, or `out` cannot be written.
pub fn write(src: &GgufFile, moe: &Moe, group: &[Vec<i32>], act: super::teacher::Act, down: GgmlType, out: &Path) -> Result<(), String> {
    if ![GgmlType::Q40, GgmlType::Q50, GgmlType::Q80].contains(&down) {
        return Err(format!("down parts are written as Q4_0, Q5_0 or Q8_0, not {down:?}"));
    }
    if !src.shards.is_empty() {
        return Err("a split source file is not supported here".into());
    }
    // Never in place: another job may be reading the file under that name.
    if out.exists() {
        return Err(format!("{} exists: write each version under a new name", out.display()));
    }
    if group.len() != moe.weights.len() {
        return Err(format!("{} layers of grouping for {} layers of experts", group.len(), moe.weights.len()));
    }
    let arch = src.get("general.architecture").and_then(GgufValue::as_str).ok_or("no general.architecture")?.to_string();
    let k = |s: &str| format!("{arch}.{s}");
    let of = |g: &[i32], v: i32| -> Vec<i64> { g.iter().enumerate().filter(|&(_, &x)| x == v).map(|(i, _)| i as i64).collect() };
    let widths: Vec<Vec<usize>> = group.iter().map(|g| (0..moe.experts as i32).map(|e| of(g, e).len()).collect()).collect();
    let cores: Vec<usize> = group.iter().map(|g| of(g, super::group::ALWAYS).len()).collect();
    // One always-on width for the file, or one per layer (as the Whisper
    // writer does) when they differ.
    let shared_len = if cores.windows(2).all(|w| w[0] == w[1]) {
        GgufValue::U32(cores.first().copied().unwrap_or(0) as u32)
    } else {
        GgufValue::Array(cores.iter().map(|&c| GgufValue::U32(c as u32)).collect())
    };
    let widest = widths.iter().flatten().copied().max().unwrap_or(0);
    let set: Vec<(String, GgufValue)> = vec![
        (k("expert_count"), GgufValue::U32(moe.experts as u32)),
        (k("expert_used_count"), GgufValue::U32(moe.k as u32)),
        (k("expert_feed_forward_length"), GgufValue::U32(widest as u32)),
        (k("expert_shared_count"), GgufValue::U32(u32::from(cores.iter().any(|&c| c > 0)))),
        (k("expert_shared_feed_forward_length"), shared_len),
        // Weight 1 for each chosen expert: nothing to make sum to one.
        (k("expert_weights_norm"), GgufValue::Bool(false)),
        (k("expert_gating_func"), GgufValue::U32(1)),
        (k("expert_route_block"), GgufValue::U32(moe.block as u32)),
        (k(SELECTION_ONLY), GgufValue::Bool(true)),
        // Each layer's experts' real neuron counts, layer after layer.
        (k("expert_feed_forward_lengths"), GgufValue::Array(widths.iter().flatten().map(|&w| GgufValue::U32(w as u32)).collect())),
        (k("feed_forward.activation"), GgufValue::Str(act.name().into())),
    ];
    let mut meta: Vec<(String, GgufValue)> = src.metadata.iter().filter(|(n, _)| !set.iter().any(|(m, _)| m == n)).cloned().collect();
    meta.extend(set);
    let mut tensors: Vec<Out> = Vec::new();
    for t in &src.tensors {
        if replaced(&t.name) {
            continue;
        }
        let bytes = src.read_tensor_raw(&t.name).map_err(|e| format!("{}: {e}", t.name))?;
        tensors.push(Out { name: t.name.clone(), dims: t.dims.clone(), ty: type_id(t.dtype), bytes });
    }
    // DOWN_LAYERS=q8_0,q5_0,...: one down type per layer (the per-layer search); else `down` everywhere.
    let per_layer: Vec<GgmlType> = match std::env::var("DOWN_LAYERS") {
        Ok(v) => v.split(',').map(down_type).collect::<Result<_, _>>()?,
        Err(_) => Vec::new(),
    };
    if !per_layer.is_empty() && per_layer.len() != moe.weights.len() {
        return Err(format!("DOWN_LAYERS has {} types for {} layers", per_layer.len(), moe.weights.len()));
    }
    for (l, (w, g)) in moe.weights.iter().zip(group).enumerate() {
        let down = per_layer.get(l).copied().unwrap_or(down);
        let b = |s: &str| format!("blk.{l}.{s}.weight");
        let hidden = w[3].dims()[2];
        // The split's down parts carry its count of experts on (each chosen
        // one weighted about 1/k); weight 1 takes them back to the source's.
        let (eg, eu, ed) = (host(w[3].clone()), host(w[4].clone()), host(w[5].clone() / moe.k as f64));
        let h = w[3].dims()[1];
        // Each expert's real rows of a bank `[e, h, hidden]`, end to end.
        let real = |bank: &[f32]| -> Vec<f32> { (0..moe.experts).flat_map(|e| bank[e * h * hidden..(e * h + widths[l][e]) * hidden].to_vec()).collect() };
        let order: Vec<i64> = (0..moe.experts as i32).flat_map(|e| of(g, e)).collect();
        let n = order.len() as u64;
        for (name, bank, src_name) in [("ffn_gate_exps", &eg, "ffn_gate"), ("ffn_up_exps", &eu, "ffn_up")] {
            let (ty, hd, bytes) = copied(src, &b(src_name), &order, &real(bank), &b(name))?;
            tensors.push(Out { name: b(name), dims: vec![hd, n], ty: type_id(ty), bytes });
        }
        let parts: Vec<(usize, Vec<f32>)> = (0..moe.experts)
            .map(|e| {
                let wd = widths[l][e];
                // [h, hidden] rows of expert e -> [hidden, wd].
                let v = (0..hidden).flat_map(|r| (0..wd).map(move |j| (r, j))).map(|(r, j)| ed[(e * h + j) * hidden + r]).collect();
                (wd, v)
            })
            .collect();
        // Down: a quantized source's blocks are cut by the regrouping, so
        // Q8_0 (at least as precise as Q4_K..Q8_0); a float source's values
        // are copied in its own type.
        let float_down = src.tensor(&b("ffn_down")).is_some_and(|t| t.dtype.block_size() == 1);
        if float_down {
            let groups: Vec<Vec<i64>> = (0..moe.experts as i32).map(|e| of(g, e)).collect();
            let want: Vec<Vec<f32>> = parts.into_iter().map(|(_, v)| v).collect();
            let (ty, units, bytes) = down_copied(src, &b("ffn_down"), &groups, &want, &b("ffn_down_exps"))?;
            tensors.push(Out { name: b("ffn_down_exps"), dims: vec![units, hidden as u64], ty: type_id(ty), bytes });
        } else {
            let (units, bytes) = down_q8(hidden, &parts, down);
            tensors.push(Out { name: b("ffn_down_exps"), dims: vec![units, hidden as u64], ty: type_id(down), bytes });
        }
        let core = cores[l];
        if core > 0 {
            let ci = of(g, super::group::ALWAYS);
            let (cg, cu, cd) = (host(w[0].clone()), host(w[1].clone()), host(w[2].clone()));
            for (name, v, src_name) in [("ffn_gate_shexp", &cg, "ffn_gate"), ("ffn_up_shexp", &cu, "ffn_up")] {
                let (ty, hd, bytes) = copied(src, &b(src_name), &ci, &v[..core * hidden], &b(name))?;
                tensors.push(Out { name: b(name), dims: vec![hd, core as u64], ty: type_id(ty), bytes });
            }
            // Core down `[1, hidden, padded core]`: each row's real units.
            let cp = w[2].dims()[2];
            let v: Vec<f32> = (0..hidden).flat_map(|r| cd[r * cp..r * cp + core].to_vec()).collect();
            if float_down {
                let (ty, units, bytes) = down_copied(src, &b("ffn_down"), &[ci.clone()], &[v], &b("ffn_down_shexp"))?;
                tensors.push(Out { name: b("ffn_down_shexp"), dims: vec![units, hidden as u64], ty: type_id(ty), bytes });
            } else {
                let (units, bytes) = down_q8(hidden, &[(core, v)], down);
                tensors.push(Out { name: b("ffn_down_shexp"), dims: vec![units, hidden as u64], ty: type_id(down), bytes });
            }
        }
        if l % moe.block == 0 {
            let r = &moe.routers[l / moe.block];
            let [e, d] = r.dims();
            let bytes = host(r.clone()).iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push(Out { name: b("ffn_gate_inp"), dims: vec![d as u64, e as u64], ty: 0, bytes });
        }
    }
    emit(&meta, &tensors, src.alignment, out)
}

/// Read a file of layout v3 back into a split model over `m` (the whole
/// model it was split from), with `k` experts on: gate and up parts
/// dequantized from the copied source rows, down parts from `Q8_0`. Each
/// expert's rows padded with zeros to the widest (a multiple of 8), as
/// [`Moe::new`] lays them out.
///
/// # Errors
/// A tensor or header key is missing or the wrong size.
pub fn read(file: &GgufFile, m: &super::teacher::Teacher, k: usize) -> Result<Moe, String> {
    let arch = file.get("general.architecture").and_then(GgufValue::as_str).ok_or("no general.architecture")?.to_string();
    let num = |s: &str| file.get(&format!("{arch}.{s}")).and_then(GgufValue::as_u64).map(|v| v as usize).ok_or_else(|| format!("no {arch}.{s}"));
    let (experts, block) = (num("expert_count")?, num("expert_route_block")?);
    let selection = file.get(&format!("{arch}.{SELECTION_ONLY}")).and_then(GgufValue::as_bool).unwrap_or(false);
    let shared: Vec<usize> = match file.get(&format!("{arch}.expert_shared_feed_forward_length")) {
        Some(GgufValue::Array(a)) => a.iter().map(|v| v.as_u64().map_or(0, |x| x as usize)).collect(),
        Some(v) => vec![v.as_u64().map_or(0, |x| x as usize); m.layers()],
        None => vec![0; m.layers()],
    };
    let lengths: Vec<usize> = match file.get(&format!("{arch}.expert_feed_forward_lengths")) {
        Some(GgufValue::Array(a)) => a.iter().map(|v| v.as_u64().map(|x| x as usize).ok_or("expert_feed_forward_lengths: not integers")).collect::<Result<_, _>>()?,
        _ => return Err(format!("no {arch}.expert_feed_forward_lengths")),
    };
    let layers = m.layers();
    if lengths.len() != layers * experts {
        return Err(format!("{} widths for {layers} layers of {experts} experts", lengths.len()));
    }
    let dev = &m.device;
    let align = |n: usize| n.div_ceil(8) * 8;
    let get = |name: &str| file.read_tensor_f32(name).map_err(|e| format!("{name}: {e}"));
    let mut weights = Vec::with_capacity(layers);
    let mut routers = Vec::new();
    for l in 0..layers {
        let b = |s: &str| format!("blk.{l}.{s}.weight");
        let ws = &lengths[l * experts..(l + 1) * experts];
        let hidden = m.width;
        let h = align(ws.iter().copied().max().unwrap_or(0).max(1));
        // Gate/up `[Σ widths, hidden]` -> banks `[e, h, hidden]`.
        let bank = |v: Vec<f32>| -> Tensor<3> {
            let mut out = vec![0f32; experts * h * hidden];
            let mut at = 0;
            for (e, &w) in ws.iter().enumerate() {
                out[e * h * hidden..(e * h + w) * hidden].copy_from_slice(&v[at * hidden..(at + w) * hidden]);
                at += w;
            }
            super::util::tensor(out, [experts, h, hidden], dev)
        };
        let (eg, eu) = (bank(get(&b("ffn_gate_exps"))?), bank(get(&b("ffn_up_exps"))?));
        // Down `[hidden, Σ rounded]` -> `[e, h, hidden]` (each expert's rows its units).
        let dv = get(&b("ffn_down_exps"))?;
        // Each expert's units rounded to the stored type's block (1 for floats).
        let bl = file.tensor(&b("ffn_down_exps")).map_or(1, |t| t.dtype.block_size() as usize);
        let n: usize = ws.iter().map(|&w| rounded(w, bl)).sum();
        if dv.len() != n * hidden {
            return Err(format!("{}: {} values, want {n} × {hidden}", b("ffn_down_exps"), dv.len()));
        }
        let mut ed = vec![0f32; experts * h * hidden];
        let mut at = 0;
        for (e, &w) in ws.iter().enumerate() {
            for j in 0..w {
                for r in 0..hidden {
                    ed[(e * h + j) * hidden + r] = dv[r * n + at + j];
                }
            }
            at += rounded(w, bl);
        }
        // The converter's forward weighs chosen experts by softmax and its down
        // parts carry k: with weight 1 in the file, scale by k (and below, every
        // expert on, a zero router makes each weight exactly 1/k).
        let ed = super::util::tensor(ed, [experts, h, hidden], dev) * if selection { k as f64 } else { 1.0 };
        let core = shared[l];
        let cp = align(core);
        let rows = |v: Vec<f32>| -> Tensor<3> {
            let mut out = vec![0f32; cp * hidden];
            out[..core * hidden].copy_from_slice(&v[..core * hidden]);
            super::util::tensor(out, [1, cp, hidden], dev)
        };
        let (cg, cu, cd) = if core > 0 {
            let dv = get(&b("ffn_down_shexp"))?;
            let rc = rounded(core, file.tensor(&b("ffn_down_shexp")).map_or(1, |t| t.dtype.block_size() as usize));
            let mut d = vec![0f32; hidden * cp];
            for r in 0..hidden {
                d[r * cp..r * cp + core].copy_from_slice(&dv[r * rc..r * rc + core]);
            }
            (rows(get(&b("ffn_gate_shexp"))?), rows(get(&b("ffn_up_shexp"))?), super::util::tensor(d, [1, hidden, cp], dev))
        } else {
            let z = |s: [usize; 3]| Tensor::<3>::zeros(s, dev);
            (z([1, 8, hidden]), z([1, 8, hidden]), z([1, hidden, 8]))
        };
        weights.push([cg, cu, cd, eg, eu, ed]);
        if l % block == 0 {
            routers.push(super::util::tensor(get(&b("ffn_gate_inp"))?, [experts, hidden], dev));
        }
    }
    if selection && k == experts {
        routers = routers.into_iter().map(|r| r.zeros_like()).collect();
    } else if selection {
        eprintln!("weight-1 file with {k} of {experts} on: the converter weighs the chosen by softmax (about 1/k each), not exactly 1");
    }
    Ok(Moe { experts, k, block, weights, routers })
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

// ============================================================================
// AESB Stage 4: Direct single-file `.mummu` v2 emitter
// ============================================================================

/// Result of permuting per-layer units once into contiguous expert order at
/// their true ragged [`ExpertWidth`] (`0` or `2^a` / `2^a + 2^b`, zero padding,
/// no runtime index table).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPermutation {
    /// `[layer][expert]` -> ordered original neuron indices belonging to `expert`.
    pub expert_indices: Vec<Vec<Vec<usize>>>,
    /// `[layer][expert]` -> validated ragged width (`0` or `2^a` / `2^a + 2^b`).
    pub expert_widths: Vec<Vec<ExpertWidth>>,
    /// `[layer]` -> always-on neuron indices (`group::ALWAYS`), if any.
    pub shared_indices: Vec<Vec<usize>>,
}

/// Permute units once into contiguous expert order at their true validated
/// [`ExpertWidth`] (`0` for skipped layers, or `2^a` / `2^a + 2^b` with zero
/// padding and no runtime index table).
///
/// # Errors
/// Returns an error if `group` is empty, `expert_count < 2`, any expert ID is
/// out of range, or any expert's neuron count is not a valid [`ExpertWidth`].
pub fn permute_to_expert_order(
    group: &[Vec<i32>],
    expert_count: usize,
) -> Result<ExpertPermutation, String> {
    if group.is_empty() {
        return Err("permute_to_expert_order: grouping must have at least one layer".into());
    }
    if expert_count < 2 {
        return Err(format!(
            "permute_to_expert_order: .mummu v2 requires >= 2 routed experts, got {expert_count}"
        ));
    }
    let mut expert_indices = Vec::with_capacity(group.len());
    let mut expert_widths = Vec::with_capacity(group.len());
    let mut shared_indices = Vec::with_capacity(group.len());

    for (layer, g) in group.iter().enumerate() {
        let mut by_expert: Vec<Vec<usize>> = vec![Vec::new(); expert_count];
        let mut shared = Vec::new();
        for (unit_idx, &assign) in g.iter().enumerate() {
            if assign == super::group::ALWAYS {
                shared.push(unit_idx);
            } else if assign >= 0 && (assign as usize) < expert_count {
                by_expert[assign as usize].push(unit_idx);
            } else {
                return Err(format!(
                    "permute_to_expert_order: layer {layer} unit {unit_idx} has invalid expert assignment {assign} (expert_count={expert_count})"
                ));
            }
        }
        let mut widths = Vec::with_capacity(expert_count);
        for (e, idxs) in by_expert.iter().enumerate() {
            let w = ExpertWidth::new(idxs.len()).map_err(|err| {
                format!(
                    "permute_to_expert_order: layer {layer} expert {e} width {} invalid: {err}",
                    idxs.len()
                )
            })?;
            widths.push(w);
        }
        if widths.iter().all(|w| w.get() == 0) {
            return Err(format!(
                "permute_to_expert_order: layer {layer} has 0 active routed experts"
            ));
        }
        expert_indices.push(by_expert);
        expert_widths.push(widths);
        shared_indices.push(shared);
    }

    Ok(ExpertPermutation {
        expert_indices,
        expert_widths,
        shared_indices,
    })
}

/// Extract contiguous rows `row_order` from a row-major `[total_rows, cols]`
/// matrix with zero padding.
#[must_use]
pub fn permute_rows_f32(matrix: &[f32], cols: usize, row_order: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row_order.len() * cols);
    for &r in row_order {
        out.extend_from_slice(&matrix[r * cols..(r + 1) * cols]);
    }
    out
}

/// Extract contiguous columns `col_order` from a row-major `[rows, in_cols]`
/// matrix into `[rows, col_order.len()]` with zero padding.
#[must_use]
pub fn permute_cols_f32(
    matrix: &[f32],
    rows: usize,
    in_cols: usize,
    col_order: &[usize],
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * col_order.len());
    for r in 0..rows {
        let base = r * in_cols;
        for &c in col_order {
            out.push(matrix[base + c]);
        }
    }
    out
}

/// Preview buddy-packed byte spans for a sequence of `(byte_len, page_aligned)`
/// blobs using [`mummu_format::BuddyPacker`] (64B cache-line / 4 KiB page
/// boundaries).
#[must_use]
pub fn plan_buddy_pack(items: &[(u64, bool)]) -> (Vec<ByteSpan>, u64) {
    let mut packer = BuddyPacker::new();
    for &(len, page_aligned) in items {
        packer.push(len, page_aligned);
    }
    packer.pack()
}

/// Copy untrained `gate` or `up` rows bit-exact in the source's native
/// precision without up-casting or re-quantizing.
///
/// When `expected_f32` is `Some((src_f32, want_f32, cols))`, verifies that
/// every selected row in `want_f32` matches `src_f32` (refusing trained rows).
///
/// # Errors
/// Returns an error if `src_raw` does not divide evenly into `total_rows`,
/// any row index is out of bounds, or `expected_f32` indicates modified rows.
pub fn copy_gate_up_exact(
    src_raw: &[u8],
    total_rows: usize,
    row_indices: &[usize],
    src_precision: Precision,
    expected_f32: Option<(&[f32], &[f32], usize)>,
) -> Result<(Precision, Vec<u8>), String> {
    if total_rows == 0 {
        return Err("copy_gate_up_exact: total_rows must be > 0".into());
    }
    if !src_raw.len().is_multiple_of(total_rows) {
        return Err(format!(
            "copy_gate_up_exact: raw byte length {} is not divisible by total_rows {total_rows}",
            src_raw.len()
        ));
    }
    let row_bytes = src_raw.len() / total_rows;
    let mut out = Vec::with_capacity(row_indices.len() * row_bytes);

    for (j, &r) in row_indices.iter().enumerate() {
        if r >= total_rows {
            return Err(format!(
                "copy_gate_up_exact: row index {r} out of bounds (total_rows={total_rows})"
            ));
        }
        if let Some((src_f32, want_f32, cols)) = expected_f32 {
            let src_row = src_f32
                .get(r * cols..(r + 1) * cols)
                .ok_or_else(|| format!("copy_gate_up_exact: src_f32 row {r} out of bounds"))?;
            let want_row = want_f32
                .get(j * cols..(j + 1) * cols)
                .ok_or_else(|| format!("copy_gate_up_exact: want_f32 row {j} out of bounds"))?;
            if src_row
                .iter()
                .zip(want_row)
                .any(|(a, b)| (a - b).abs() > 1e-6 * a.abs().max(1.0))
            {
                return Err(format!(
                    "copy_gate_up_exact: row {r} differs from source; gate/up rows must be untrained for bit-exact copy"
                ));
            }
        }
        out.extend_from_slice(&src_raw[r * row_bytes..(r + 1) * row_bytes]);
    }

    Ok((src_precision, out))
}

/// Policy controlling precision selection for regrouped `down` projections in
/// [`select_down_precision`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DownPrecisionPolicy {
    /// Maximum allowed relative RMSE (`||x - x_hat||_2 / ||x||_2`) when
    /// searching for the smallest quantized tier (`<= source_native`).
    pub max_rel_rmse: f32,
    /// Optional explicit per-layer precision override (must be `<= source_native`).
    pub layer_override: Option<Precision>,
    /// Whether `Q5` (`Q5_0` block-32) may be selected during automatic search
    /// (disabled by default for `.mummu` v2 runtime decoding which decodes
    /// `Q2`/`Q4`/`Q8`/`F16`/`Bf16`/`F32` natively).
    pub allow_q5: bool,
}

impl Default for DownPrecisionPolicy {
    fn default() -> Self {
        Self {
            max_rel_rmse: 0.05,
            layer_override: None,
            allow_q5: false,
        }
    }
}

/// Encode an `f32` slice into the exact `.mummu` v2 byte representation for
/// `precision` (matching [`crate::onboard::source::decode_bytes_to_f32`]).
///
/// # Errors
/// Returns an error if `precision` is `Q6` (which has no direct encoder here).
pub fn encode_precision_bytes(values: &[f32], precision: Precision) -> Result<Vec<u8>, String> {
    match precision {
        Precision::F32 => {
            let mut out = Vec::with_capacity(values.len() * 4);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Precision::F16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Precision::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * 2);
            for &v in values {
                out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Precision::Q8 | Precision::Q4 | Precision::Q2 => {
            let (bits, range_max): (usize, f32) = match precision {
                Precision::Q8 => (8, 127.0),
                Precision::Q4 => (4, 7.0),
                Precision::Q2 => (2, 1.0),
                _ => unreachable!(),
            };
            let block = crate::pack::BLOCK;
            let elem_count = values.len();
            let per_word = 32 / bits;
            let data_words = elem_count.div_ceil(per_word);
            let scale_count = elem_count.div_ceil(block);
            let mut scales = Vec::with_capacity(scale_count);
            let mut qvals = Vec::with_capacity(elem_count);
            for chunk in values.chunks(block) {
                let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if amax > 0.0 { amax / range_max } else { 1.0 };
                scales.push(scale);
                let inv = 1.0 / scale;
                for &v in chunk {
                    #[allow(clippy::cast_possible_truncation)]
                    let q = (v * inv).round().clamp(-range_max, range_max) as i8;
                    qvals.push(q);
                }
            }
            let mask = (1u32 << bits) - 1;
            let mut out = Vec::with_capacity((data_words + scale_count) * 4);
            for word_chunk in qvals.chunks(per_word) {
                let mut w = 0u32;
                for (j, &q) in word_chunk.iter().enumerate() {
                    let bits_u8 = u8::from_ne_bytes(q.to_ne_bytes());
                    w |= (u32::from(bits_u8) & mask) << (j * bits);
                }
                out.extend_from_slice(&w.to_le_bytes());
            }
            for s in scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            Ok(out)
        }
        Precision::Q5 => {
            // Block-32 Q5_0 encoding (padded to a multiple of 32 for block alignment).
            let padded_len = values.len().div_ceil(32) * 32;
            let mut buf = Vec::with_capacity(padded_len);
            buf.extend_from_slice(values);
            buf.resize(padded_len, 0.0);
            Ok(q5_0_bytes(&buf))
        }
        Precision::Q6 => Err("encode_precision_bytes: direct Q6 encoding is not supported".into()),
    }
}

fn dequant_q5_0_prefix(bytes: &[u8], elem_count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(elem_count);
    for blk in bytes.chunks_exact(22) {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut vals = [0.0f32; 32];
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let q0 = (u32::from(qs[j] & 0x0F) | xh0) as i32 - 16;
            let q1 = (u32::from(qs[j] >> 4) | xh1) as i32 - 16;
            vals[j] = d * q0 as f32;
            vals[j + 16] = d * q1 as f32;
        }
        let take = (elem_count - out.len()).min(32);
        out.extend_from_slice(&vals[..take]);
        if out.len() >= elem_count {
            break;
        }
    }
    out
}

fn relative_rmse(orig: &[f32], recon: &[f32]) -> f32 {
    let mut err2 = 0.0f64;
    let mut norm2 = 0.0f64;
    for (&a, &b) in orig.iter().zip(recon) {
        let d = f64::from(a) - f64::from(b);
        err2 += d * d;
        norm2 += f64::from(a) * f64::from(a);
    }
    if norm2 <= 1e-24 {
        return 0.0;
    }
    (err2 / norm2).sqrt() as f32
}

/// Select the smallest precision tier (`<= source_native`, never up-cast) for a
/// regrouped `down` projection and encode its bytes.
///
/// - Float sources (`F32`/`F16`/`Bf16`) or uncut quantized blocks
///   (`!cuts_quant_blocks`) keep `source_native` directly unless
///   `policy.layer_override` explicitly requests a strictly lower tier.
/// - When regrouping cuts quantized blocks, evaluates candidate tiers from
///   smallest to largest (`Q2`, `Q4`, optionally `Q5`, `Q8`) capped at
///   `source_native`, returning the smallest tier whose relative RMSE is
///   `<= policy.max_rel_rmse` (or the highest allowed tier `<= source_native`).
///
/// # Errors
/// Returns an error if `layer_override > source_native` (up-cast forbidden) or
/// encoding fails.
pub fn select_down_precision(
    values: &[f32],
    source_native: Precision,
    cuts_quant_blocks: bool,
    policy: DownPrecisionPolicy,
) -> Result<(Precision, Vec<u8>), String> {
    if let Some(explicit) = policy.layer_override {
        explicit
            .check_not_upcast(source_native)
            .map_err(|e| format!("select_down_precision: {e}"))?;
        let bytes = encode_precision_bytes(values, explicit)?;
        return Ok((explicit, bytes));
    }

    let is_float = matches!(
        source_native,
        Precision::F32 | Precision::F16 | Precision::Bf16
    );
    if is_float || !cuts_quant_blocks {
        let bytes = encode_precision_bytes(values, source_native)?;
        return Ok((source_native, bytes));
    }

    let candidates: &[Precision] = if policy.allow_q5 {
        &[Precision::Q2, Precision::Q4, Precision::Q5, Precision::Q8]
    } else {
        &[Precision::Q2, Precision::Q4, Precision::Q8]
    };

    let mut fallback: Option<(Precision, Vec<u8>)> = None;
    for &cand in candidates {
        if cand.check_not_upcast(source_native).is_err() {
            continue;
        }
        let bytes = encode_precision_bytes(values, cand)?;
        let recon = if cand == Precision::Q5 {
            dequant_q5_0_prefix(&bytes, values.len())
        } else {
            crate::onboard::source::decode_bytes_to_f32(&bytes, cand, values.len())?
        };
        let rmse = relative_rmse(values, &recon);
        if rmse <= policy.max_rel_rmse {
            return Ok((cand, bytes));
        }
        fallback = Some((cand, bytes));
    }

    fallback.ok_or_else(|| {
        format!("select_down_precision: no valid tier <= {source_native:?} available")
    })
}

/// Build a native-plus-strictly-lower-only precision tier map.
///
/// Any requested tier strictly higher than `source_native` is rejected to
/// enforce the `.mummu` v2 no-upcast invariant.
fn build_precision_tiers(
    values_for_lower: Option<&[f32]>,
    source_native: Precision,
    native_tier: Precision,
    native_bytes: Vec<u8>,
    extra_lower_tiers: &[Precision],
) -> Result<BTreeMap<Precision, Vec<u8>>, String> {
    native_tier
        .check_not_upcast(source_native)
        .map_err(|e| format!("build_precision_tiers: {e}"))?;
    let mut tiers = BTreeMap::new();
    tiers.insert(native_tier, native_bytes);

    if let Some(vals) = values_for_lower {
        for &tier in extra_lower_tiers {
            tier.check_not_upcast(source_native)
                .map_err(|e| format!("build_precision_tiers: {e}"))?;
            if tier < native_tier && !tiers.contains_key(&tier) {
                let bytes = encode_precision_bytes(vals, tier)?;
                tiers.insert(tier, bytes);
            }
        }
    }
    Ok(tiers)
}

/// Source model scalar quirks folded permanently into adjacent `Linear` / `Norm`
/// / `Lookup` weights during Stage 4 `.mummu` v2 emission so zero runtime
/// model-quirk scalar flags remain.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelScaleQuirks {
    /// Multiplied into token embedding lookup weights (e.g. Gemma `sqrt(hidden)`).
    pub embedding_scale: f32,
    /// Per-layer residual branch scale (empty -> `1.0`, len 1 -> broadcast, or len `num_layers`).
    pub residual_scales: Vec<f32>,
    /// Per-layer output scale (empty -> `1.0`, len 1 -> broadcast, or len `num_layers`).
    pub layer_output_scales: Vec<f32>,
    /// Final logit scale folded into `lm_head` (or `final_norm` when embeddings are tied).
    pub logit_scale: f32,
    /// Per-layer `Route::scaled` factor folded into expert `down` weights so
    /// runtime executes unscaled `selection_only = true` (weight `1.0`).
    pub route_scales: Vec<f32>,
}

impl Default for ModelScaleQuirks {
    fn default() -> Self {
        Self {
            embedding_scale: 1.0,
            residual_scales: Vec::new(),
            layer_output_scales: Vec::new(),
            logit_scale: 1.0,
            route_scales: Vec::new(),
        }
    }
}

impl ModelScaleQuirks {
    fn layer_scale(scales: &[f32], layer: usize, layers: usize, name: &str) -> Result<f32, String> {
        let s = match scales.len() {
            0 => 1.0,
            1 => scales[0],
            n if n == layers => scales[layer],
            n => {
                return Err(format!(
                    "fold_model_scales: {name} has {n} entries for {layers} layers"
                ));
            }
        };
        if !s.is_finite() {
            return Err(format!("fold_model_scales: non-finite {name}[{layer}] = {s}"));
        }
        Ok(s)
    }
}

/// Mutable host-side model weights into which [`fold_model_scales`] absorbs all
/// source scalar quirks.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldableModelWeights {
    pub embeddings: Option<Vec<f32>>,
    pub layer_down: Vec<Vec<f32>>,
    pub layer_norms: Vec<Option<Vec<f32>>>,
    pub final_norm: Option<Vec<f32>>,
    pub lm_head: Option<Vec<f32>>,
}

/// Summary of tensors modified by [`fold_model_scales`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FoldedScaleSummary {
    pub folded_embeddings: bool,
    pub folded_down_layers: usize,
    pub folded_layer_norms: usize,
    pub folded_final_norm: bool,
    pub folded_lm_head: bool,
}

fn scale_slice(vals: &mut [f32], factor: f32) {
    if (factor - 1.0).abs() > 0.0 {
        for v in vals {
            *v *= factor;
        }
    }
}

/// Fold `layer_output_scale`, `embedding_scale`, `residual_scale`, `logit_scale`,
/// and `Route::scaled` directly into adjacent `Linear` / `Norm` / `Lookup`
/// weights at conversion time so zero runtime scalar flags remain.
///
/// # Errors
/// Returns an error if any scale is non-finite or per-layer vector lengths do
/// not match `weights.layer_down.len()`.
pub fn fold_model_scales(
    weights: &mut FoldableModelWeights,
    quirks: &ModelScaleQuirks,
) -> Result<FoldedScaleSummary, String> {
    if !quirks.embedding_scale.is_finite() {
        return Err(format!(
            "fold_model_scales: non-finite embedding_scale {}",
            quirks.embedding_scale
        ));
    }
    if !quirks.logit_scale.is_finite() {
        return Err(format!(
            "fold_model_scales: non-finite logit_scale {}",
            quirks.logit_scale
        ));
    }

    let layers = weights.layer_down.len();
    if !weights.layer_norms.is_empty() && weights.layer_norms.len() != layers {
        return Err(format!(
            "fold_model_scales: layer_norms len {} != layer_down len {layers}",
            weights.layer_norms.len()
        ));
    }

    let mut summary = FoldedScaleSummary::default();

    if (quirks.embedding_scale - 1.0).abs() > 0.0
        && let Some(emb) = weights.embeddings.as_mut()
    {
        scale_slice(emb, quirks.embedding_scale);
        summary.folded_embeddings = true;
    }

    for l in 0..layers {
        let out_s =
            ModelScaleQuirks::layer_scale(&quirks.layer_output_scales, l, layers, "layer_output_scales")?;
        let res_s =
            ModelScaleQuirks::layer_scale(&quirks.residual_scales, l, layers, "residual_scales")?;
        let route_s =
            ModelScaleQuirks::layer_scale(&quirks.route_scales, l, layers, "route_scales")?;

        // When a post-FFN norm is present after `down`, RMSNorm/LayerNorm is
        // scale-invariant on its input, so `out_s * res_s` folds into the norm's
        // 1D gain while `route_s` folds into `down`. Without a post-FFN norm,
        // `out_s * res_s * route_s` folds directly into `down`.
        if let Some(Some(norm)) = weights.layer_norms.get_mut(l) {
            let norm_factor = out_s * res_s;
            if (norm_factor - 1.0).abs() > 0.0 {
                scale_slice(norm, norm_factor);
                summary.folded_layer_norms += 1;
            }
            if (route_s - 1.0).abs() > 0.0 {
                scale_slice(&mut weights.layer_down[l], route_s);
                summary.folded_down_layers += 1;
            }
        } else {
            let down_factor = out_s * res_s * route_s;
            if (down_factor - 1.0).abs() > 0.0 {
                scale_slice(&mut weights.layer_down[l], down_factor);
                summary.folded_down_layers += 1;
            }
        }
    }

    if (quirks.logit_scale - 1.0).abs() > 0.0 {
        if let Some(head) = weights.lm_head.as_mut() {
            scale_slice(head, quirks.logit_scale);
            summary.folded_lm_head = true;
        } else if let Some(norm) = weights.final_norm.as_mut() {
            scale_slice(norm, quirks.logit_scale);
            summary.folded_final_norm = true;
        }
    }

    Ok(summary)
}

/// Compute a compact orthonormal residual alignment anchor basis via `faer`
/// thin SVD over probe activations `[num_probes, hidden_dim]`.
///
/// Returns `(basis_dim, raw_f32_le_bytes)` where `basis_dim = rank * hidden_dim`
/// and `raw_f32_le_bytes.len() == basis_dim * 4`, matching
/// [`crate::onboard::v2::V2SubMoE::anchor_basis`].
///
/// # Errors
/// Returns an error if dimensions are zero, lengths mismatch, or `faer` thin
/// SVD fails.
pub fn compute_alignment_anchor_basis(
    probe_residuals: &[f32],
    num_probes: usize,
    hidden_dim: usize,
    max_rank: usize,
) -> Result<(usize, Vec<u8>), String> {
    if num_probes == 0 || hidden_dim == 0 || max_rank == 0 {
        return Err(format!(
            "compute_alignment_anchor_basis: num_probes ({num_probes}), hidden_dim ({hidden_dim}), and max_rank ({max_rank}) must be > 0"
        ));
    }
    let expected = num_probes
        .checked_mul(hidden_dim)
        .ok_or("compute_alignment_anchor_basis: dimension overflow")?;
    if probe_residuals.len() != expected {
        return Err(format!(
            "compute_alignment_anchor_basis: expected {expected} elements ({num_probes}x{hidden_dim}), got {}",
            probe_residuals.len()
        ));
    }

    let mat = Mat::<f64>::from_fn(num_probes, hidden_dim, |r, c| {
        f64::from(probe_residuals[r * hidden_dim + c])
    });
    let svd = mat
        .thin_svd()
        .map_err(|e| format!("compute_alignment_anchor_basis: faer thin_svd failed: {e:?}"))?;
    let v = svd.V();
    let avail_rank = v.ncols();
    let rank = max_rank.min(avail_rank).max(1);

    let basis_dim = rank * hidden_dim;
    let mut bytes = Vec::with_capacity(basis_dim * 4);
    for col in 0..rank {
        let mut norm2 = 0.0f64;
        for row in 0..hidden_dim {
            let val = v[(row, col)];
            norm2 += val * val;
        }
        if norm2 > 1e-24 {
            let inv = 1.0 / norm2.sqrt();
            for row in 0..hidden_dim {
                let val = (v[(row, col)] * inv) as f32;
                bytes.extend_from_slice(&val.to_le_bytes());
            }
        } else {
            // Degenerate zero column fallback: canonical unit vector.
            for row in 0..hidden_dim {
                let val = if row == col % hidden_dim { 1.0f32 } else { 0.0f32 };
                bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    Ok((basis_dim, bytes))
}

/// Deterministically synthesize probe residual vectors from
/// [`mummu_format::CANONICAL_PROBE_SET_V1`] when explicit traced probe
/// activations are not supplied.
#[must_use]
pub fn synthetic_canonical_probe_residuals(hidden_dim: usize) -> (usize, Vec<f32>) {
    let num_probes = CANONICAL_PROBE_SET_V1.len();
    let mut out = Vec::with_capacity(num_probes * hidden_dim);
    for (p_idx, snippet) in CANONICAL_PROBE_SET_V1.iter().enumerate() {
        for d in 0..hidden_dim {
            let mut hasher = Sha256::new();
            hasher.update(snippet.as_bytes());
            hasher.update((p_idx as u64).to_le_bytes());
            hasher.update((d as u64).to_le_bytes());
            let digest = hasher.finalize();
            let bits = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
            // Map to [-1.0, 1.0].
            #[allow(clippy::cast_precision_loss)]
            let val = (bits as f64 / f64::from(u32::MAX)) * 2.0 - 1.0;
            out.push(val as f32);
        }
    }
    (num_probes, out)
}

/// Source row-major tensor (`[inter, in_dim]`) for an untrained `gate` or `up`
/// projection to be copied bit-exact in source precision.
#[derive(Debug, Clone)]
pub struct SourceRowTensor {
    /// Suffix appended to `{sub_moe_id}.l{layer}.e{expert}.{suffix}` (e.g. `"gate"`, `"up"`).
    pub suffix: String,
    /// Native precision of `raw_bytes` (no tier higher than this may be emitted).
    pub source_native: Precision,
    /// Raw source bytes for all `inter` rows (`raw_bytes.len() % inter == 0`).
    pub raw_bytes: Vec<u8>,
    /// Optional `f32` copy of the full source matrix `[inter, in_dim]` used for
    /// lower-tier quantization and/or untrained-row verification.
    pub source_f32: Option<Vec<f32>>,
    /// Optional `f32` copy of the split model's rows `[inter, in_dim]` to verify
    /// that gate/up rows remain untrained.
    pub verify_untrained_f32: Option<Vec<f32>>,
}

/// Per-layer source weights for one `SubMoE` in [`V2EmitSpec`].
#[derive(Debug, Clone)]
pub struct LayerEmitWeights {
    /// Untrained row-copied input projections (e.g. `[up]` or `[gate, up]`).
    pub row_tensors: Vec<SourceRowTensor>,
    /// Dense `down` projection `[out_dim, inter]` (row-major `f32`), folded by
    /// [`fold_model_scales`] and sliced contiguously per expert with zero padding.
    pub down_f32: Vec<f32>,
    /// Source native precision of `down_f32`.
    pub down_source_native: Precision,
    /// Whether permuting neurons into experts cuts quantized blocks in `down`.
    pub down_cuts_quant_blocks: bool,
    /// Per-layer precision selection policy for `down`.
    pub down_policy: DownPrecisionPolicy,
    /// Optional post-layer 1D norm weight `[out_dim]` if present in the source.
    pub post_norm: Option<Vec<f32>>,
    /// Optional strictly-lower precision tiers to co-store alongside native
    /// (`tier < source_native`, never up-cast).
    pub extra_lower_tiers: Vec<Precision>,
}

/// One `adjust` correction delta tensor to pack into the `.mummu` v2 payload.
#[derive(Debug, Clone)]
pub struct AdjustDeltaInput {
    pub target_tensor: String,
    pub precision: Precision,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// One multi-level `adjust` threshold and its correction deltas.
#[derive(Debug, Clone)]
pub struct AdjustLevelInput {
    pub miss_threshold: f32,
    pub deltas: Vec<AdjustDeltaInput>,
}

/// Specification for emitting one universal kind-less `SubMoE` into `.mummu` v2.
#[derive(Debug, Clone)]
pub struct SubMoEEmitSpec {
    pub id: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub route_rate: RouteRate,
    pub op_graph: Vec<Op>,
    pub state_spec: StateSpec,
    /// Number of layers covered by each adaptive routing block (`>= 1`).
    pub route_block: usize,
    /// Per-layer neuron-to-expert assignment (`group[layer][neuron]`).
    pub group: Vec<Vec<i32>>,
    pub expert_count: usize,
    /// One `[expert_count, in_dim]` f32 router weight matrix per adaptive block.
    pub routers: Vec<Vec<f32>>,
    pub layers: Vec<LayerEmitWeights>,
    pub scale_quirks: ModelScaleQuirks,
    /// Optional traced probe residuals `(num_probes, flat [num_probes * in_dim])`.
    /// When `None`, synthesized deterministically from [`CANONICAL_PROBE_SET_V1`].
    pub probe_residuals: Option<(usize, Vec<f32>)>,
    /// Maximum singular-vector rank for the `faer` thin-SVD alignment anchor.
    pub anchor_max_rank: usize,
    pub curve_family: CurveFamily,
    pub tangent_dim: usize,
    /// Optional pre-computed curve-miss hierarchy $\mathcal{H}$. When `None`,
    /// synthesized sorted by non-decreasing `worst_miss` from expert widths/norms.
    pub curve_hierarchy: Option<Vec<CurveMissEntry>>,
    /// Multi-level `adjust` deltas (when empty, an identity level at threshold
    /// `0.0` is emitted so `CurveSection::validate` always passes).
    pub adjust_levels: Vec<AdjustLevelInput>,
    pub coupling_hints: Vec<CouplingHint>,
}

/// Specification for a 1D skeleton normalization tensor (`TensorRole::Norm`).
#[derive(Debug, Clone)]
pub struct NormEmitSpec {
    pub name: String,
    pub values: Vec<f32>,
    pub source_native: Precision,
}

/// Specification for a generalized $N$-D lookup table (`TensorRole::Lookup { ndim }`).
#[derive(Debug, Clone)]
pub struct LookupEmitSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
    pub source_native: Precision,
    /// Whether `embedding_scale` from `global_scales` should be folded into this table.
    pub is_token_embedding: bool,
}

/// Complete Stage 4 specification for emitting a single-file `.mummu` v2 model.
#[derive(Debug, Clone)]
pub struct V2EmitSpec {
    pub model_name: String,
    pub execution_order: Vec<String>,
    pub sub_moes: Vec<SubMoEEmitSpec>,
    pub norms: Vec<NormEmitSpec>,
    pub lookups: Vec<LookupEmitSpec>,
    /// Name of the final norm (if any) that absorbs `global_scales.logit_scale`
    /// when embeddings are tied.
    pub final_norm_name: Option<String>,
    pub global_scales: ModelScaleQuirks,
    pub tokenizer: TokenizerBlock,
}

struct StagedTensor {
    name: String,
    role: TensorRole,
    shape: Vec<usize>,
    source_native: Precision,
    tier_handles: Vec<(Precision, BlobHandle)>,
}

struct StagedSubMoE {
    id: String,
    in_dim: usize,
    out_dim: usize,
    route_rate: RouteRate,
    op_graph: Vec<Op>,
    router: RouterSpec,
    state_spec: StateSpec,
    blocks: Vec<AdaptiveBlock>,
    expert_widths: Vec<Vec<ExpertWidth>>,
    expert_tensors: Vec<Vec<Vec<String>>>,
    probe_set_id: mummu_format::ProbeSetId,
    anchor_basis_dim: usize,
    anchor_handle: BlobHandle,
    curve_family: CurveFamily,
    tangent_dim: usize,
    hierarchy: Vec<CurveMissEntry>,
    adjust_levels: Vec<(f32, Vec<(String, Precision, Vec<usize>, BlobHandle)>)>,
    coupling_hints: Vec<CouplingHint>,
}

/// Emit a complete, self-contained single-file `.mummu` v2 artifact directly
/// from AESB Stage 4 structures via [`mummu_format::MummuWriter`].
///
/// Guarantees:
/// - Units are permuted once into contiguous expert order at their true ragged
///   [`ExpertWidth`] (`0` or `2^a` / `2^a + 2^b`, zero padding, no runtime index table).
/// - All blobs are buddy-packed onto 64B cache-line / 4 KiB page boundaries.
/// - Untrained `gate`/`up` rows are copied bit-exact in source precision; `down`
///   is re-quantized only where regrouping cuts quantized blocks, storing ONLY
///   `source_native` + strictly lower precision tiers (never up-cast).
/// - Source scale quirks (`layer_output_scale`, `embedding_scale`, `residual_scale`,
///   `logit_scale`, `Route::scaled`) are folded permanently into adjacent weights.
/// - Every `SubMoE` sets `selection_only = true` (weight `1.0` per active expert),
///   attaches a validated [`CurveSection`] ($\mathcal{H}$ + multi-level `adjust`
///   deltas + coupling hints), computes a canonical `probe_set_id` residual
///   [`AlignmentAnchor`] via `faer` thin SVD, and embeds [`TokenizerBlock`].
///
/// # Errors
/// Returns an error if `out` already exists, any invariant fails, or writing fails.
#[allow(clippy::too_many_lines)]
pub fn emit_mummu_v2(spec: &V2EmitSpec, out: &Path) -> Result<Header, String> {
    if out.exists() {
        return Err(format!(
            "{} exists: write each .mummu v2 version under a new name",
            out.display()
        ));
    }
    if spec.sub_moes.is_empty() {
        return Err("emit_mummu_v2: at least one SubMoE is required".into());
    }

    let mut writer = MummuWriter::new();
    let mut staged_tensors: Vec<StagedTensor> = Vec::new();
    let mut staged_sub_moes: Vec<StagedSubMoE> = Vec::with_capacity(spec.sub_moes.len());

    // 1. Fold global embedding_scale into token embedding lookups and logit_scale
    //    into final_norm (if present).
    let mut lookups = spec.lookups.clone();
    let mut norms = spec.norms.clone();
    for lk in &mut lookups {
        if lk.is_token_embedding && (spec.global_scales.embedding_scale - 1.0).abs() > 0.0 {
            let mut fw = FoldableModelWeights {
                embeddings: Some(std::mem::take(&mut lk.values)),
                layer_down: Vec::new(),
                layer_norms: Vec::new(),
                final_norm: None,
                lm_head: None,
            };
            let q = ModelScaleQuirks {
                embedding_scale: spec.global_scales.embedding_scale,
                ..ModelScaleQuirks::default()
            };
            fold_model_scales(&mut fw, &q)?;
            lk.values = fw.embeddings.unwrap_or_default();
        }
    }
    if let Some(final_name) = &spec.final_norm_name
        && (spec.global_scales.logit_scale - 1.0).abs() > 0.0
        && let Some(norm) = norms.iter_mut().find(|n| &n.name == final_name)
    {
        let mut fw = FoldableModelWeights {
            embeddings: None,
            layer_down: Vec::new(),
            layer_norms: Vec::new(),
            final_norm: Some(std::mem::take(&mut norm.values)),
            lm_head: None,
        };
        let q = ModelScaleQuirks {
            logit_scale: spec.global_scales.logit_scale,
            ..ModelScaleQuirks::default()
        };
        fold_model_scales(&mut fw, &q)?;
        norm.values = fw.final_norm.unwrap_or_default();
    }

    // 2. Process each SubMoE.
    for sub in &spec.sub_moes {
        if sub.route_block == 0 {
            return Err(format!("SubMoE '{}': route_block must be >= 1", sub.id));
        }
        if sub.layers.len() != sub.group.len() {
            return Err(format!(
                "SubMoE '{}': {} layers of weights for {} layers of grouping",
                sub.id,
                sub.layers.len(),
                sub.group.len()
            ));
        }
        let perm = permute_to_expert_order(&sub.group, sub.expert_count)?;
        let num_layers = sub.layers.len();
        let num_blocks = num_layers.div_ceil(sub.route_block);
        if sub.routers.len() != num_blocks {
            return Err(format!(
                "SubMoE '{}': expected {num_blocks} router matrices for {num_layers} layers (route_block={}), got {}",
                sub.id,
                sub.route_block,
                sub.routers.len()
            ));
        }

        // Fold per-SubMoE scale quirks into down projections and optional post-layer norms.
        let mut foldable = FoldableModelWeights {
            embeddings: None,
            layer_down: sub.layers.iter().map(|l| l.down_f32.clone()).collect(),
            layer_norms: sub.layers.iter().map(|l| l.post_norm.clone()).collect(),
            final_norm: None,
            lm_head: None,
        };
        fold_model_scales(&mut foldable, &sub.scale_quirks)?;

        // Emit router tensors per adaptive routing block.
        let mut blocks = Vec::with_capacity(num_blocks);
        for (b_idx, router_vals) in sub.routers.iter().enumerate() {
            let expected_len = sub.expert_count * sub.in_dim;
            if router_vals.len() != expected_len {
                return Err(format!(
                    "SubMoE '{}' router block {b_idx} len {} != {}*{}",
                    sub.id,
                    router_vals.len(),
                    sub.expert_count,
                    sub.in_dim
                ));
            }
            let r_name = format!("{}.router.b{b_idx}", sub.id);
            let r_bytes = encode_precision_bytes(router_vals, Precision::F32)?;
            let page_aligned = r_bytes.len() >= PAGE_ALIGN as usize;
            let h = writer.push_blob(r_bytes, page_aligned);
            staged_tensors.push(StagedTensor {
                name: r_name.clone(),
                role: TensorRole::Router,
                shape: vec![sub.expert_count, sub.in_dim],
                source_native: Precision::F32,
                tier_handles: vec![(Precision::F32, h)],
            });
            let start_layer = b_idx * sub.route_block;
            let end_layer = ((b_idx + 1) * sub.route_block).min(num_layers);
            blocks.push(AdaptiveBlock {
                start_layer,
                end_layer,
                router_tensor: r_name,
            });
        }

        // Track per-expert aggregate stats for default CurveMissEntry synthesis.
        let mut expert_unit_totals = vec![0usize; sub.expert_count];
        let mut expert_native_bytes = vec![0u64; sub.expert_count];
        let mut expert_energy = vec![0.0f64; sub.expert_count];
        let mut expert_tensors: Vec<Vec<Vec<String>>> = Vec::with_capacity(num_layers);

        for (l, layer_src) in sub.layers.iter().enumerate() {
            let inter = sub.group[l].len();
            if foldable.layer_down[l].len() != sub.out_dim * inter {
                return Err(format!(
                    "SubMoE '{}' layer {l} down_f32 len {} != out_dim ({}) * inter ({inter})",
                    sub.id,
                    foldable.layer_down[l].len(),
                    sub.out_dim
                ));
            }
            let mut layer_tensor_names: Vec<Vec<String>> = Vec::with_capacity(sub.expert_count);

            for e in 0..sub.expert_count {
                let idxs = &perm.expert_indices[l][e];
                let width = perm.expert_widths[l][e].get();
                if width == 0 {
                    layer_tensor_names.push(Vec::new());
                    continue;
                }
                expert_unit_totals[e] += width;
                let mut e_names = Vec::with_capacity(layer_src.row_tensors.len() + 1);

                // 2a. Untrained gate / up rows copied bit-exact in source precision.
                for rt in &layer_src.row_tensors {
                    let verify_slice: Option<Vec<f32>> =
                        rt.verify_untrained_f32.as_ref().map(|want_all| {
                            permute_rows_f32(want_all, sub.in_dim, idxs)
                        });
                    let verify_ref = match (&rt.source_f32, &verify_slice) {
                        (Some(src_f), Some(want_f)) => {
                            Some((src_f.as_slice(), want_f.as_slice(), sub.in_dim))
                        }
                        _ => None,
                    };
                    let (native_prec, native_bytes) = copy_gate_up_exact(
                        &rt.raw_bytes,
                        inter,
                        idxs,
                        rt.source_native,
                        verify_ref,
                    )?;
                    let permuted_f32 = rt
                        .source_f32
                        .as_ref()
                        .map(|s| permute_rows_f32(s, sub.in_dim, idxs));
                    let tiers = build_precision_tiers(
                        permuted_f32.as_deref(),
                        rt.source_native,
                        native_prec,
                        native_bytes,
                        &layer_src.extra_lower_tiers,
                    )?;
                    if let Some(nb) = tiers.get(&native_prec) {
                        expert_native_bytes[e] += nb.len() as u64;
                    }
                    let t_name = format!("{}.l{l}.e{e}.{}", sub.id, rt.suffix);
                    let mut handles = Vec::with_capacity(tiers.len());
                    for (prec, bytes) in tiers {
                        let page_aligned = bytes.len() >= PAGE_ALIGN as usize;
                        let h = writer.push_blob(bytes, page_aligned);
                        handles.push((prec, h));
                    }
                    staged_tensors.push(StagedTensor {
                        name: t_name.clone(),
                        role: TensorRole::ExpertWeight,
                        shape: vec![width, sub.in_dim],
                        source_native: rt.source_native,
                        tier_handles: handles,
                    });
                    e_names.push(t_name);
                }

                // 2b. Down columns extracted contiguously at true width (zero padding),
                //     re-quantized only where regrouping cuts quantized blocks.
                let down_slice = permute_cols_f32(&foldable.layer_down[l], sub.out_dim, inter, idxs);
                let energy: f64 = down_slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                expert_energy[e] += energy;

                let (down_prec, down_bytes) = select_down_precision(
                    &down_slice,
                    layer_src.down_source_native,
                    layer_src.down_cuts_quant_blocks,
                    layer_src.down_policy,
                )?;
                let tiers = build_precision_tiers(
                    Some(&down_slice),
                    layer_src.down_source_native,
                    down_prec,
                    down_bytes,
                    &layer_src.extra_lower_tiers,
                )?;
                if let Some(nb) = tiers.get(&down_prec) {
                    expert_native_bytes[e] += nb.len() as u64;
                }
                let d_name = format!("{}.l{l}.e{e}.down", sub.id);
                let mut handles = Vec::with_capacity(tiers.len());
                for (prec, bytes) in tiers {
                    let page_aligned = bytes.len() >= PAGE_ALIGN as usize;
                    let h = writer.push_blob(bytes, page_aligned);
                    handles.push((prec, h));
                }
                staged_tensors.push(StagedTensor {
                    name: d_name.clone(),
                    role: TensorRole::ExpertWeight,
                    shape: vec![sub.out_dim, width],
                    source_native: layer_src.down_source_native,
                    tier_handles: handles,
                });
                e_names.push(d_name);

                layer_tensor_names.push(e_names);
            }
            expert_tensors.push(layer_tensor_names);
        }

        // 2c. Canonical probe_set_id alignment anchor via faer thin SVD.
        let (num_probes, probe_data) = match &sub.probe_residuals {
            Some((n, v)) => (*n, v.clone()),
            None => synthetic_canonical_probe_residuals(sub.in_dim),
        };
        let (anchor_basis_dim, anchor_bytes) = compute_alignment_anchor_basis(
            &probe_data,
            num_probes,
            sub.in_dim,
            sub.anchor_max_rank.max(1),
        )?;
        let anchor_handle = writer.push_blob(anchor_bytes, false);

        // 2d. Multi-level adjust deltas packed into payload.
        let mut staged_adjust = Vec::new();
        if sub.adjust_levels.is_empty() {
            staged_adjust.push((0.0f32, Vec::new()));
        } else {
            for lvl in &sub.adjust_levels {
                let mut refs = Vec::with_capacity(lvl.deltas.len());
                for d in &lvl.deltas {
                    let bytes = encode_precision_bytes(&d.values, d.precision)?;
                    let page_aligned = bytes.len() >= PAGE_ALIGN as usize;
                    let h = writer.push_blob(bytes, page_aligned);
                    refs.push((d.target_tensor.clone(), d.precision, d.shape.clone(), h));
                }
                staged_adjust.push((lvl.miss_threshold, refs));
            }
        }

        // 2e. Required CurveSection hierarchy H sorted by non-decreasing worst_miss.
        let tangent_dim = sub.tangent_dim.max(1);
        let mut hierarchy = match &sub.curve_hierarchy {
            Some(h) => h.clone(),
            None => {
                let total_energy: f64 = expert_energy.iter().sum::<f64>().max(1e-12);
                (0..sub.expert_count)
                    .map(|e| {
                        let worst_miss = (expert_energy[e] / total_energy) as f32;
                        CurveMissEntry {
                            expert_id: e as u32,
                            worst_miss,
                            unit_count: expert_unit_totals[e],
                            native_bytes: expert_native_bytes[e],
                            tangent_summary: vec![worst_miss; tangent_dim],
                        }
                    })
                    .collect()
            }
        };
        hierarchy.sort_by(|a, b| {
            a.worst_miss
                .total_cmp(&b.worst_miss)
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });

        staged_sub_moes.push(StagedSubMoE {
            id: sub.id.clone(),
            in_dim: sub.in_dim,
            out_dim: sub.out_dim,
            route_rate: sub.route_rate,
            op_graph: sub.op_graph.clone(),
            router: RouterSpec::Linear {
                in_dim: sub.in_dim,
                expert_count: sub.expert_count,
                selection_only: true,
            },
            state_spec: sub.state_spec.clone(),
            blocks,
            expert_widths: perm.expert_widths,
            expert_tensors,
            probe_set_id: canonical_v1_id(),
            anchor_basis_dim,
            anchor_handle,
            curve_family: sub.curve_family,
            tangent_dim,
            hierarchy,
            adjust_levels: staged_adjust,
            coupling_hints: sub.coupling_hints.clone(),
        });
    }

    // 3. Stage 1D skeleton norm tensors.
    let mut norm_names = Vec::with_capacity(norms.len());
    for norm in &norms {
        let bytes = encode_precision_bytes(&norm.values, norm.source_native)?;
        let page_aligned = bytes.len() >= PAGE_ALIGN as usize;
        let h = writer.push_blob(bytes, page_aligned);
        staged_tensors.push(StagedTensor {
            name: norm.name.clone(),
            role: TensorRole::Norm,
            shape: vec![norm.values.len()],
            source_native: norm.source_native,
            tier_handles: vec![(norm.source_native, h)],
        });
        norm_names.push(norm.name.clone());
    }

    // 4. Stage generalized N-D lookup tables.
    for lk in &lookups {
        let ndim = lk.shape.len();
        if ndim < 2 {
            return Err(format!(
                "emit_mummu_v2: lookup '{}' must have ndim >= 2, got {ndim}",
                lk.name
            ));
        }
        let expected: usize = lk.shape.iter().copied().product();
        if lk.values.len() != expected {
            return Err(format!(
                "emit_mummu_v2: lookup '{}' len {} != shape {:?} product {expected}",
                lk.name,
                lk.values.len(),
                lk.shape
            ));
        }
        let bytes = encode_precision_bytes(&lk.values, lk.source_native)?;
        let page_aligned = bytes.len() >= PAGE_ALIGN as usize;
        let h = writer.push_blob(bytes, page_aligned);
        staged_tensors.push(StagedTensor {
            name: lk.name.clone(),
            role: TensorRole::Lookup { ndim },
            shape: lk.shape.clone(),
            source_native: lk.source_native,
            tier_handles: vec![(lk.source_native, h)],
        });
    }

    // 5. Write atomically through a temporary file via MummuWriter (BuddyPacker + SHA-256).
    let tmp = out.with_extension("mummu.new");
    let header = writer
        .write_to(&tmp, |resolve| {
            let tensors: Vec<TensorEntry> = staged_tensors
                .iter()
                .map(|st| TensorEntry {
                    name: st.name.clone(),
                    role: st.role.clone(),
                    shape: st.shape.clone(),
                    source_native: st.source_native,
                    tiers: st
                        .tier_handles
                        .iter()
                        .map(|&(p, h)| (p, resolve(h)))
                        .collect(),
                })
                .collect();

            let sub_moes: Vec<SubMoE> = staged_sub_moes
                .iter()
                .map(|s| SubMoE {
                    id: s.id.clone(),
                    in_dim: s.in_dim,
                    out_dim: s.out_dim,
                    route_rate: s.route_rate,
                    op_graph: s.op_graph.clone(),
                    router: s.router.clone(),
                    state_spec: s.state_spec.clone(),
                    blocks: s.blocks.clone(),
                    expert_widths: s.expert_widths.clone(),
                    expert_tensors: s.expert_tensors.clone(),
                    alignment_anchor: AlignmentAnchor {
                        probe_set_id: s.probe_set_id,
                        basis_dim: s.anchor_basis_dim,
                        basis_span: resolve(s.anchor_handle),
                    },
                    curve: CurveSection {
                        family: s.curve_family,
                        tangent_dim: s.tangent_dim,
                        hierarchy: s.hierarchy.clone(),
                        adjust_levels: s
                            .adjust_levels
                            .iter()
                            .map(|(thresh, deltas)| AdjustLevel {
                                miss_threshold: *thresh,
                                deltas: deltas
                                    .iter()
                                    .map(|(target, prec, shape, h)| DeltaTensorRef {
                                        target_tensor: target.clone(),
                                        precision: *prec,
                                        shape: shape.clone(),
                                        span: resolve(*h),
                                    })
                                    .collect(),
                            })
                            .collect(),
                        coupling_hints: s.coupling_hints.clone(),
                    },
                })
                .collect();

            Manifest {
                version: FORMAT_VERSION,
                model_name: spec.model_name.clone(),
                topology: GraphTopology {
                    execution_order: spec.execution_order.clone(),
                    sub_moes,
                    norm_tensors: norm_names.clone(),
                    tokenizer: spec.tokenizer.clone(),
                },
                tensors,
                capsules: Vec::new(),
                overlays: Vec::new(),
            }
        })
        .map_err(|e| format!("emit_mummu_v2: write failed: {e}"))?;

    std::fs::rename(&tmp, out).map_err(|e| format!("emit_mummu_v2: rename failed: {e}"))?;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::group::ALWAYS;
    use crate::convert::teacher::Teacher;
    use crate::convert::train;
    use crate::convert::util::Rng;

    /// A tiny Qwen3 file whose gate parts are `Q4_K` and up parts `Q6_K`
    /// (random blocks with small scales), down `Q8_0`, the rest f32: hidden
    /// 256, 64 neurons.
    fn tiny_quantized(root: &Path) -> std::path::PathBuf {
        tiny(root, true)
    }

    /// [`tiny_quantized`], or with every tensor f32 (`quantized` false).
    fn tiny(root: &Path, quantized: bool) -> std::path::PathBuf {
        let (vocab, width, inter, layers, heads, kv, hd) = (40, 256, 64, 2, 2, 1, 128);
        let mut rng = Rng::new(11);
        let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut put = |name: String, dims: Vec<usize>, scale: f32, base: f32| {
            let n: usize = dims.iter().product();
            ts.push((name, dims, (0..n).map(|_| base + ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * scale).collect()));
        };
        put("model.embed_tokens.weight".into(), vec![vocab, width], 1.0, 0.0);
        for l in 0..layers {
            let p = format!("model.layers.{l}");
            put(format!("{p}.input_layernorm.weight"), vec![width], 0.1, 1.0);
            put(format!("{p}.self_attn.q_proj.weight"), vec![heads * hd, width], 0.1, 0.0);
            put(format!("{p}.self_attn.k_proj.weight"), vec![kv * hd, width], 0.1, 0.0);
            put(format!("{p}.self_attn.v_proj.weight"), vec![kv * hd, width], 0.1, 0.0);
            put(format!("{p}.self_attn.o_proj.weight"), vec![width, heads * hd], 0.1, 0.0);
            put(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.1, 1.0);
            put(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.1, 1.0);
            put(format!("{p}.post_attention_layernorm.weight"), vec![width], 0.1, 1.0);
            put(format!("{p}.mlp.gate_proj.weight"), vec![inter, width], 0.1, 0.0);
            put(format!("{p}.mlp.up_proj.weight"), vec![inter, width], 0.1, 0.0);
            put(format!("{p}.mlp.down_proj.weight"), vec![width, inter], 0.01, 0.0);
        }
        put("model.norm.weight".into(), vec![width], 0.1, 1.0);
        let config = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": width,
            "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv,
            "head_dim": hd, "intermediate_size": inter, "max_position_embeddings": 64, "vocab_size": vocab,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": true, "hidden_act": "silu"
        });
        crate::convert::encoder::checkpoint(&root.join("hf"), &config, &ts);
        let f = crate::onboard::hf::open_dense_source(&root.join("hf")).unwrap();
        let mut rng = Rng::new(23);
        let mut tensors = Vec::new();
        for t in &f.tensors {
            let rows = (t.element_count() / t.dims[0]) as usize;
            let blocks = rows * t.dims[0] as usize / 256;
            let (ty, bytes) = if quantized && t.name.ends_with("ffn_gate.weight") {
                // Q4_K: d, dmin (f16), 12 scale bytes, 128 nibble bytes.
                let b = (0..blocks).flat_map(|_| {
                    let mut v: Vec<u8> = (0..144).map(|_| rng.next() as u8).collect();
                    v[..2].copy_from_slice(&half::f16::from_f32(0.0004).to_le_bytes());
                    v[2..4].copy_from_slice(&half::f16::from_f32(0.0002).to_le_bytes());
                    v
                });
                (GgmlType::Q4K, b.collect())
            } else if quantized && t.name.ends_with("ffn_up.weight") {
                // Q6_K: 128 low, 64 high, 16 scale bytes, d (f16) last.
                let b = (0..blocks).flat_map(|_| {
                    let mut v: Vec<u8> = (0..210).map(|_| rng.next() as u8).collect();
                    v[208..].copy_from_slice(&half::f16::from_f32(0.0002).to_le_bytes());
                    v
                });
                (GgmlType::Q6K, b.collect())
            } else if quantized && t.name.ends_with("ffn_down.weight") {
                (GgmlType::Q80, crate::nn::kquant::q8_0_bytes(&f.read_tensor_f32(&t.name).unwrap()))
            } else {
                (GgmlType::F32, f.read_tensor_f32(&t.name).unwrap().iter().flat_map(|x| x.to_le_bytes()).collect())
            };
            tensors.push(Out { name: t.name.clone(), dims: t.dims.clone(), ty: type_id(ty), bytes });
        }
        let path = root.join("src.gguf");
        emit(&f.metadata, &tensors, 32, &path).unwrap();
        path
    }

    /// Widths per layer ([`WIDTHS`], none a multiple of 32) and 4, then 6, always on.
    const WIDTHS: [[usize; 4]; 2] = [[5, 7, 13, 35], [5, 7, 13, 33]];

    fn group() -> Vec<Vec<i32>> {
        (0..2)
            .map(|l| {
                let w = WIDTHS[l as usize];
                let mut g: Vec<i32> = [vec![ALWAYS; 4 + 2 * l as usize], vec![0; w[0]], vec![1; w[1]], vec![2; w[2]], vec![3; w[3]]].concat();
                let mut rng = Rng::new(3 + l);
                let order = rng.order(g.len());
                g = order.iter().map(|&i| g[i]).collect();
                g
            })
            .collect()
    }

    /// The split model read back runs as the one written, to `Q8_0` rounding
    /// of the down parts: the last state within 1% of its largest value, the
    /// log-probabilities within 0.2% of their largest magnitude (this toy's
    /// tied head makes them peaked, up to ~100 nats).
    fn close(m: &Teacher, want: &train::Moe, got: &train::Moe, ids: &[i32], what: &str) {
        let host = crate::convert::util::host::<3>;
        let (a, b) = (host(train::split_body(m, want, ids)), host(train::split_body(m, got, ids)));
        let top = a.iter().fold(0.0f32, |x, v| x.max(v.abs()));
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let (p, q) = (train::all_logprobs(m, want, ids), train::all_logprobs(m, got, ids));
        let lp = p.iter().fold(0.0f32, |x, v| x.max(v.abs()));
        let worst = p.iter().zip(&q).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        eprintln!("{what}, read back: last state {d} of {top}, log-probabilities {worst} of {lp} nats");
        assert!(d <= 0.01 * top && worst <= 2e-3 * lp, "{what}, read back: last state {d} of {top}, log-probabilities {worst} of {lp}");
    }

    /// Layout v3: gate and up rows are the source's bytes in expert order; down
    /// is Q8_0 with each expert on a 32-unit boundary and zero padding; read
    /// back, every expert on gives the whole model (to Q8_0 rounding), and
    /// with experts off it gives what the split model gives.
    #[test]
    fn layout_v3_copies_source_rows_and_runs_as_the_split_model() {
        let root = std::env::temp_dir().join(format!("mummu-write-v3-{}", std::process::id()));
        let dev = crate::backend::cpu_device();
        let src_path = tiny_quantized(&root);
        let src = GgufFile::open(&src_path).unwrap();
        let m = Teacher::open(&src, &dev).unwrap();
        let group = group();
        let mut moe = train::Moe::new(&m, &group, 4, 4, 1);
        let out = root.join("v3.gguf");
        write(&src, &moe, &group, m.act, GgmlType::Q80, &out).unwrap();
        let back = GgufFile::open(&out).unwrap();
        let lengths: Vec<u64> = match back.get("qwen3.expert_feed_forward_lengths") {
            Some(GgufValue::Array(a)) => a.iter().map(|v| v.as_u64().unwrap()).collect(),
            other => panic!("{other:?}"),
        };
        assert_eq!(lengths, WIDTHS.concat().iter().map(|&w| w as u64).collect::<Vec<_>>());
        assert_eq!(back.get("qwen3.expert_shared_feed_forward_length"), Some(&GgufValue::Array(vec![GgufValue::U32(4), GgufValue::U32(6)])));
        assert!(back.tensors.iter().all(|t| !replaced(&t.name)), "no dense feed-forward part is left");
        for (l, g) in group.iter().enumerate() {
            let of = |v: i32| -> Vec<usize> { g.iter().enumerate().filter(|&(_, &x)| x == v).map(|(i, _)| i).collect() };
            let order: Vec<usize> = (0..4).flat_map(of).collect();
            for (part, ty, row) in [("gate", GgmlType::Q4K, 144usize), ("up", GgmlType::Q6K, 210)] {
                let source = src.read_tensor_raw(&format!("blk.{l}.ffn_{part}.weight")).unwrap();
                for (name, rows) in [(format!("blk.{l}.ffn_{part}_exps.weight"), &order), (format!("blk.{l}.ffn_{part}_shexp.weight"), &of(ALWAYS))] {
                    let t = back.tensor(&name).unwrap();
                    assert_eq!((t.dtype, t.dims.clone()), (ty, vec![256, rows.len() as u64]), "{name}");
                    let want: Vec<u8> = rows.iter().flat_map(|&r| source[r * row..(r + 1) * row].to_vec()).collect();
                    assert!(back.read_tensor_raw(&name).unwrap() == want, "{name}: not the source's row bytes");
                }
            }
            let d = back.tensor(&format!("blk.{l}.ffn_down_exps.weight")).unwrap();
            let units: usize = WIDTHS[l].iter().map(|&w| rounded(w, 32)).sum();
            assert_eq!((d.dtype, d.dims.clone()), (GgmlType::Q80, vec![units as u64, 256]));
            let s = back.tensor(&format!("blk.{l}.ffn_down_shexp.weight")).unwrap();
            assert_eq!((s.dtype, s.dims.clone()), (GgmlType::Q80, vec![32, 256]));
            // Padding units are zero; real units match the source's down columns
            // (times k) to Q8_0 rounding.
            let dv = back.read_tensor_f32(&d.name).unwrap();
            let source = src.read_tensor_f32(&format!("blk.{l}.ffn_down.weight")).unwrap();
            let mut at = 0;
            for (e, &w) in WIDTHS[l].iter().enumerate() {
                let cols = of(e as i32);
                for r in 0..256 {
                    let rowv = &dv[r * units..(r + 1) * units];
                    assert!(rowv[at + w..at + rounded(w, 32)].iter().all(|&v| v == 0.0), "expert {e}: padding not zero");
                    for (j, &c) in cols.iter().enumerate() {
                        let want = source[r * 64 + c];
                        assert!((rowv[at + j] - want).abs() <= 0.01 / 127.0 * 1.01 + 1e-7, "expert {e} unit {j} row {r}: {} vs {want}", rowv[at + j]);
                    }
                }
                at += rounded(w, 32);
            }
        }
        // Every expert on: the file's split model is the whole model (the
        // router is zero, so each of the 4 counts a quarter of 4 × its part).
        let ids = [1, 7, 3, 9, 4, 2, 30];
        let whole = train::all_logprobs(&m, &moe, &ids);
        let read = read(&back, &m, 4).unwrap();
        close(&m, &moe, &read, &ids, "every expert on");
        let dense = train::whole_logprobs(&m, &ids);
        let last = &whole[whole.len() - dense.len()..];
        let worst = last.iter().zip(&dense).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "every expert on is not the whole model: {worst}");
        // Two of four on, a router that prefers different experts by token.
        let mut rng = Rng::new(9);
        moe.k = 2;
        moe.rescale_from(4);
        moe.routers = vec![crate::convert::util::tensor((0..4 * 256).map(|_| (rng.next() % 2001) as f32 / 1000.0 - 1.0).collect(), [4, 256], &dev); 2];
        assert!(write(&src, &moe, &group, m.act, GgmlType::Q80, &out).unwrap_err().contains("new name"), "a file is never replaced");
        let out = root.join("v3-two.gguf");
        write(&src, &moe, &group, m.act, GgmlType::Q80, &out).unwrap();
        let back = GgufFile::open(&out).unwrap();
        let read = super::read(&back, &m, 2).unwrap();
        close(&m, &moe, &read, &ids, "two of four on");
        let want = train::all_logprobs(&m, &moe, &ids);
        let spread = want.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(spread > 1e-2, "turning experts off changed nothing ({spread})");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A float source (here f32, as bf16 would be) keeps its type for every
    /// expert tensor, down copied without rounding: read back with every
    /// expert on, it runs as the split model bit for bit.
    #[test]
    fn a_float_source_keeps_its_type_and_every_value() {
        let root = std::env::temp_dir().join(format!("mummu-write-v3-float-{}", std::process::id()));
        let dev = crate::backend::cpu_device();
        let src = GgufFile::open(&tiny(&root, false)).unwrap();
        let m = Teacher::open(&src, &dev).unwrap();
        let group = group();
        let moe = train::Moe::new(&m, &group, 4, 4, 1);
        let out = root.join("v3.gguf");
        write(&src, &moe, &group, m.act, GgmlType::Q80, &out).unwrap();
        let back = GgufFile::open(&out).unwrap();
        for name in ["blk.0.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_exps.weight", "blk.1.ffn_down_shexp.weight"] {
            assert_eq!(back.tensor(name).unwrap().dtype, GgmlType::F32, "{name}");
        }
        assert_eq!(back.tensor("blk.0.ffn_down_exps.weight").unwrap().dims, vec![60, 256], "no padding");
        assert_eq!(back.tensor("blk.1.ffn_down_shexp.weight").unwrap().dims, vec![6, 256]);
        let ids = [1, 7, 3, 9, 4, 2, 30];
        let (a, b) = (train::all_logprobs(&m, &moe, &ids), train::all_logprobs(&m, &read(&back, &m, 4).unwrap(), &ids));
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "every expert on, read back, is not the split model bit for bit");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Each layer's down loss alone: the file V3_BASE (Q8_0 down) with one layer's
    /// expert and core weights taken from a lower file (V3_LOW=q5_0=<file>,q4_0=<file>),
    /// KL from the whole model on V3_PASSAGES (default 8) x 64 tokens of V3_TEXT.
    /// Prints `base kl <x>` then `layer <l> <type> kl <x> same <n>/<positions>`.
    #[test]
    #[ignore = "needs V3_SRC, V3_BASE, V3_LOW, V3_TEXT"]
    fn per_layer_down_loss() {
        let var = |k: &str| std::env::var(k).ok();
        let (Some(srcp), Some(basep), Some(lowp), Some(textp)) = (var("V3_SRC"), var("V3_BASE"), var("V3_LOW"), var("V3_TEXT")) else {
            eprintln!("skipped: V3_SRC, V3_BASE, V3_LOW, V3_TEXT");
            return;
        };
        let dev = crate::backend::cpu_device();
        let src = GgufFile::open(Path::new(&srcp)).unwrap();
        let m = Teacher::open(&src, &dev).unwrap();
        let open = |p: &str| {
            let f = GgufFile::open(Path::new(p)).unwrap();
            let e = f.metadata.iter().find(|(n, _)| n.ends_with(".expert_count")).and_then(|(_, v)| v.as_u64()).unwrap() as usize;
            read(&f, &m, e).unwrap()
        };
        let base = open(&basep);
        let lows: Vec<(String, Moe)> = lowp.split(',').map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.to_string(), open(v)) }).collect();
        let ids = crate::convert::util::read_npy_i32(Path::new(&textp)).unwrap();
        let count = var("V3_PASSAGES").map_or(8, |v| v.parse().unwrap());
        let passages = crate::convert::util::passages(&ids, 64, count, m.bos, &mut Rng::new(17));
        struct Quiet;
        impl crate::convert::teacher::Watch for Quiet {}
        let vocab = m.head_weight().dims()[0];
        let ls = |v: &[f32]| -> Vec<f32> {
            v.chunks(vocab).flat_map(|r| {
                let p = r.iter().copied().fold(f32::MIN, f32::max);
                let z = r.iter().map(|x| f64::from(x - p).exp()).sum::<f64>().ln() as f32;
                r.iter().map(move |x| x - p - z)
            }).collect()
        };
        let wholes: Vec<Vec<f32>> = passages.iter().map(|p| {
            let tokens = crate::convert::util::ints(p.iter().map(|&i| i64::from(i)).collect(), [1, p.len()], &dev);
            ls(&crate::convert::util::host(m.head(m.body(&tokens, &mut Quiet))))
        }).collect();
        let n: usize = passages.iter().map(Vec::len).sum();
        let measure = |moe: &Moe| -> (f64, usize) {
            let (mut kl, mut same) = (0f64, 0usize);
            for (p, w) in passages.iter().zip(&wholes) {
                let s = ls(&train::all_logprobs(&m, moe, p));
                for (a, b) in w.chunks(vocab).zip(s.chunks(vocab)) {
                    kl += a.iter().zip(b).map(|(x, y)| f64::from(x.exp()) * f64::from(x - y)).sum::<f64>();
                    let arg = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                    same += usize::from(arg(a) == arg(b));
                }
            }
            (kl / n as f64, same)
        };
        let (k0, s0) = measure(&base);
        println!("base kl {k0:.6e} same {s0}/{n}");
        for l in 0..base.weights.len() {
            for (name, low) in &lows {
                let mut weights = base.weights.clone();
                weights[l] = low.weights[l].clone();
                let moe = Moe { experts: base.experts, k: base.k, block: base.block, weights, routers: base.routers.clone() };
                let (k, s) = measure(&moe);
                println!("layer {l} {name} kl {k:.6e} same {s}/{n}");
            }
        }
    }

    /// The error-minimising Q4_0 / Q5_0 search (make_qx_quants) is never worse
    /// than the reference by its own measure, at the same size.
    #[test]
    fn the_searched_scale_never_does_worse_than_the_reference() {
        let root = std::env::temp_dir().join(format!("mummu-write-qsearch-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut rng = Rng::new(5);
        // Heavy-tailed, like trained weights: a uniform value cubed.
        let x: Vec<f32> = (0..32 * 64).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0).powi(3) * 0.05).collect();
        let tensors = vec![
            Out { name: "a".into(), dims: vec![32, 64], ty: type_id(GgmlType::Q40), bytes: q4_0_bytes(&x) },
            Out { name: "b".into(), dims: vec![32, 64], ty: type_id(GgmlType::Q40), bytes: q4_0_search_bytes(&x, None) },
            Out { name: "c".into(), dims: vec![32, 64], ty: type_id(GgmlType::Q50), bytes: q5_0_bytes(&x) },
            Out { name: "d".into(), dims: vec![32, 64], ty: type_id(GgmlType::Q50), bytes: q5_0_search_bytes(&x, None) },
        ];
        let path = root.join("q.gguf");
        emit(&[], &tensors, 32, &path).unwrap();
        let f = GgufFile::open(&path).unwrap();
        let err = |n: &str, w: bool| {
            let y = f.read_tensor_f32(n).unwrap();
            x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b) * if w { a * a } else { 1.0 }).sum::<f32>()
        };
        for (ty, r, s) in [("Q4_0", "a", "b"), ("Q5_0", "c", "d")] {
            let (ea, eb) = (err(r, true), err(s, true));
            // Each block's search starts from the reference scale and keeps it unless a candidate is better.
            assert!(eb <= ea * 1.0001, "{ty}: searched {eb} vs reference {ea}");
            println!("{ty}: searched / reference error, x²-weighted {:.3}, plain {:.3}", eb / ea, err(s, false) / err(r, false));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The Q4_0 and Q5_0 quantizers write what the GGUF reader decodes: each
    /// value within one step `|d|` (half a step, except that ggml maps the
    /// block's signed largest value to -8 / -16 and clamps the other side at
    /// +7 / +15), the largest value exact up to the f16 scale, a zero block zero.
    #[test]
    fn q4_0_and_q5_0_blocks_round_trip() {
        let root = std::env::temp_dir().join(format!("mummu-write-q40-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut rng = Rng::new(31);
        let mut x: Vec<f32> = (0..32 * 6).map(|_| (rng.next() % 20001) as f32 / 10000.0 - 1.0).collect();
        x[32..64].fill(0.0);
        x[70] = -3.0;
        let tensors = vec![
            Out { name: "a".into(), dims: vec![32, 6], ty: type_id(GgmlType::Q40), bytes: q4_0_bytes(&x) },
            Out { name: "b".into(), dims: vec![32, 6], ty: type_id(GgmlType::Q50), bytes: q5_0_bytes(&x) },
        ];
        let path = root.join("q.gguf");
        emit(&[], &tensors, 32, &path).unwrap();
        let f = GgufFile::open(&path).unwrap();
        for (name, steps) in [("a", 8.0f32), ("b", 16.0)] {
            let got = f.read_tensor_f32(name).unwrap();
            for (bx, bg) in x.chunks(32).zip(got.chunks(32)) {
                let d = signed_max(bx).abs() / steps;
                for (v, g) in bx.iter().zip(bg) {
                    assert!((v - g).abs() <= d * 1.001 + 1e-7, "{name}: {v} decoded as {g} (step {d})");
                }
            }
            assert!(got[32..64].iter().all(|&v| v == 0.0), "{name}: zero block");
            assert!((got[70] + 3.0).abs() < 3e-3, "{name}: the block's largest {}", got[70]);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Trained gate or up parts are refused: v3 copies the source's rows.
    #[test]
    fn trained_gate_parts_are_refused() {
        let root = std::env::temp_dir().join(format!("mummu-write-v3-trained-{}", std::process::id()));
        let dev = crate::backend::cpu_device();
        let src = GgufFile::open(&tiny_quantized(&root)).unwrap();
        let m = Teacher::open(&src, &dev).unwrap();
        let group = group();
        let mut moe = train::Moe::new(&m, &group, 4, 4, 1);
        moe.weights[1][3] = moe.weights[1][3].clone() * 1.01;
        let e = write(&src, &moe, &group, m.act, GgmlType::Q80, &root.join("v3.gguf")).unwrap_err();
        assert!(e.contains("must be untrained"), "{e}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A converted file against the whole model it came from, every expert
    /// on: `V3_SRC` (the source GGUF), `V3_FILE` (layout v3), `V3_TEXT`
    /// (token ids, `.npy`), `V3_PASSAGES` × 64 tokens (4). Prints first-choice
    /// agreement, the mean and worst gap in the log-probability of the whole
    /// model's choice, and the spread of the first router's softmax weights
    /// over the passages' tokens. `V3_UNIFORM=1` zeroes the router (every
    /// expert weighted 1/k, the file's down parts carrying k; a weight-1 file
    /// read with every expert on has it zeroed already).
    #[test]
    #[ignore = "needs a source model, its converted file and text"]
    fn converted_file_against_the_whole_model() {
        let var = |k: &str| std::env::var(k).ok();
        let (Some(srcp), Some(filep), Some(textp)) = (var("V3_SRC"), var("V3_FILE"), var("V3_TEXT")) else {
            eprintln!("skipped: V3_SRC, V3_FILE, V3_TEXT");
            return;
        };
        let dev = crate::backend::cpu_device();
        let src = GgufFile::open(Path::new(&srcp)).unwrap();
        let m = Teacher::open(&src, &dev).unwrap();
        let back = GgufFile::open(Path::new(&filep)).unwrap();
        let experts = back.metadata.iter().find(|(n, _)| n.ends_with(".expert_count")).and_then(|(_, v)| v.as_u64()).unwrap() as usize;
        let mut moe = read(&back, &m, experts).unwrap();
        if var("V3_UNIFORM").is_some() {
            moe.routers = moe.routers.iter().map(|r| r.zeros_like()).collect();
        }
        let ids = crate::convert::util::read_npy_i32(Path::new(&textp)).unwrap();
        let count = var("V3_PASSAGES").map_or(4, |v| v.parse().unwrap());
        let passages = crate::convert::util::passages(&ids, 64, count, m.bos, &mut Rng::new(17));
        struct Quiet;
        impl crate::convert::teacher::Watch for Quiet {}
        let vocab = m.head_weight().dims()[0];
        let (mut same, mut n, mut sum, mut worst) = (0usize, 0usize, 0f64, 0f32);
        let (mut lo, mut hi) = (f32::INFINITY, 0f32);
        // V3_DUMP=<prefix>: the passages (<prefix>.ids: per passage a u32 length, then its ids) and the
        // split's log-probabilities (<prefix>.split: f32 [positions, vocab]), to hold another runtime against.
        let dump = var("V3_DUMP");
        let (mut ids_out, mut split_out): (Vec<u8>, Vec<u8>) = (Vec::new(), Vec::new());
        for p in &passages {
            let t = p.len();
            let tokens = crate::convert::util::ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], &dev);
            let whole = crate::convert::util::host(m.head(m.body(&tokens, &mut Quiet)));
            let split = train::all_logprobs(&m, &moe, p);
            if dump.is_some() {
                ids_out.extend((p.len() as u32).to_le_bytes());
                ids_out.extend(p.iter().flat_map(|&i| (i as u32).to_le_bytes()));
                split_out.extend(split.iter().flat_map(|x| x.to_le_bytes()));
            }
            for pos in 0..t {
                let (a, b) = (&whole[pos * vocab..(pos + 1) * vocab], &split[pos * vocab..(pos + 1) * vocab]);
                let arg = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                let w = arg(a);
                same += usize::from(w == arg(b));
                let gap = (a[w] - b[w]).abs();
                sum += f64::from(gap);
                worst = worst.max(gap);
                n += 1;
            }
            // The first router reads layer 0's feed-forward input.
            let mut seen = None;
            let _ = m.layer(0, m.embed(&tokens), |h| {
                seen = Some(h.clone());
                h
            });
            let x = seen.unwrap();
            let logits = x.matmul(moe.routers[0].clone().transpose().unsqueeze());
            let pw = crate::convert::util::host(burn::tensor::activation::softmax(logits, 2));
            for v in pw.iter().skip(usize::from(m.bos.is_some()) * moe.experts) {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        if let Some(d) = &dump {
            std::fs::write(format!("{d}.ids"), &ids_out).unwrap();
            std::fs::write(format!("{d}.split"), &split_out).unwrap();
        }
        println!(
            "{n} positions over {} passages: first choice the same {same}/{n} ({:.1}%), log-prob of the whole model's choice off by {:.3} on average, {worst:.3} at worst; first router's weights {lo:.4}..{hi:.4} (uniform {:.4})",
            passages.len(),
            100.0 * same as f64 / n as f64,
            sum / n as f64,
            1.0 / moe.experts as f32
        );
    }

    // ------------------------------------------------------------------------
    // AESB Stage 4 `.mummu` v2 emitter tests
    // ------------------------------------------------------------------------

    #[test]
    fn v2_permute_to_expert_order_enforces_ragged_power_of_two_widths() {
        // Layer 0: e0=6 (4+2), e1=4 (4+0), e2=0 (SKIP), plus 2 ALWAYS neurons.
        // Layer 1: e0=12 (8+4), e1=8 (8+0), e2=4 (4+0).
        let mut l0 = vec![0; 6];
        l0.extend(vec![1; 4]);
        l0.extend(vec![ALWAYS; 2]);
        let mut l1 = vec![0; 12];
        l1.extend(vec![1; 8]);
        l1.extend(vec![2; 4]);

        let perm = permute_to_expert_order(&[l0, l1], 3).expect("valid ragged widths");
        assert_eq!(perm.expert_widths[0][0].tiles(), (4, 2));
        assert_eq!(perm.expert_widths[0][1].tiles(), (4, 0));
        assert_eq!(perm.expert_widths[0][2], ExpertWidth::SKIP);
        assert_eq!(perm.shared_indices[0].len(), 2);
        assert_eq!(perm.expert_widths[1][0].tiles(), (8, 4));
        assert_eq!(perm.expert_widths[1][1].tiles(), (8, 0));
        assert_eq!(perm.expert_widths[1][2].tiles(), (4, 0));

        // Zero-padding row & column permutation check.
        let mat: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [4, 3]
        assert_eq!(permute_rows_f32(&mat, 3, &[2, 0]), vec![6.0, 7.0, 8.0, 0.0, 1.0, 2.0]);
        assert_eq!(
            permute_cols_f32(&mat, 4, 3, &[2, 0]),
            vec![2.0, 0.0, 5.0, 3.0, 8.0, 6.0, 11.0, 9.0]
        );

        // Invalid non-(2^a / 2^a+2^b) width (7) must be rejected.
        let bad = vec![vec![0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]];
        assert!(permute_to_expert_order(&bad, 2).is_err());

        // Dense (expert_count < 2) must be rejected.
        assert!(permute_to_expert_order(&[vec![0; 4]], 1).is_err());
    }

    #[test]
    fn v2_copy_gate_up_exact_and_select_down_precision_never_upcast() {
        // 1. Bit-exact untrained row copy in native precision.
        let raw: Vec<u8> = (0u8..48).collect(); // 6 rows of 8 bytes each
        let (prec, copied_bytes) =
            copy_gate_up_exact(&raw, 6, &[4, 1, 5], Precision::Q4, None).expect("bit-exact copy");
        assert_eq!(prec, Precision::Q4);
        assert_eq!(copied_bytes.len(), 24);
        assert_eq!(&copied_bytes[0..8], &raw[32..40]);
        assert_eq!(&copied_bytes[8..16], &raw[8..16]);
        assert_eq!(&copied_bytes[16..24], &raw[40..48]);

        // Modified/trained gate/up row must be refused when verified.
        let src_f32: Vec<f32> = (0..12).map(|i| i as f32).collect(); // [6, 2]
        let mut want_f32 = permute_rows_f32(&src_f32, 2, &[4, 1]);
        want_f32[0] += 0.5;
        let err = copy_gate_up_exact(&raw, 6, &[4, 1], Precision::Q4, Some((&src_f32, &want_f32, 2)))
            .expect_err("trained row refused");
        assert!(err.contains("untrained"), "{err}");

        // 2. Float down source keeps source_native without re-quantizing.
        let float_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.03).collect();
        let (p_f16, b_f16) = select_down_precision(
            &float_vals,
            Precision::F16,
            true,
            DownPrecisionPolicy::default(),
        )
        .expect("f16 preserved");
        assert_eq!(p_f16, Precision::F16);
        assert_eq!(b_f16.len(), 64 * 2);

        // 3. Ternary down values under regrouped Q8 source pick Q2 (smallest tier).
        let ternary: Vec<f32> = (0..64).map(|i| match i % 3 { 0 => -0.5, 1 => 0.0, _ => 0.5 }).collect();
        let (p_q2, _) = select_down_precision(
            &ternary,
            Precision::Q8,
            true,
            DownPrecisionPolicy { max_rel_rmse: 1e-4, layer_override: None, allow_q5: false },
        )
        .expect("ternary selects Q2");
        assert_eq!(p_q2, Precision::Q2);

        // 4. Smooth continuous values under regrouped Q8: loose tol -> Q4, tight tol -> Q8, allow_q5 -> Q5.
        let smooth: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).sin() * 2.0).collect();
        let (p_q4, _) = select_down_precision(
            &smooth,
            Precision::Q8,
            true,
            DownPrecisionPolicy { max_rel_rmse: 0.10, layer_override: None, allow_q5: false },
        )
        .expect("loose picks Q4");
        assert_eq!(p_q4, Precision::Q4);

        let (p_q8, _) = select_down_precision(
            &smooth,
            Precision::Q8,
            true,
            DownPrecisionPolicy { max_rel_rmse: 0.01, layer_override: None, allow_q5: false },
        )
        .expect("tight picks Q8");
        assert_eq!(p_q8, Precision::Q8);

        let (p_q5, _) = select_down_precision(
            &smooth,
            Precision::Q8,
            true,
            DownPrecisionPolicy { max_rel_rmse: 0.04, layer_override: None, allow_q5: true },
        )
        .expect("mid tol with allow_q5 picks Q5");
        assert_eq!(p_q5, Precision::Q5);

        // 5. Up-cast override (> source_native) is strictly forbidden.
        let upcast_err = select_down_precision(
            &smooth,
            Precision::Q4,
            true,
            DownPrecisionPolicy { max_rel_rmse: 0.01, layer_override: Some(Precision::Q8), allow_q5: false },
        )
        .expect_err("upcast must be rejected");
        assert!(upcast_err.contains("higher than source native"), "{upcast_err}");
    }

    #[test]
    fn v2_fold_model_scales_absorbs_all_source_quirks() {
        let mut weights = FoldableModelWeights {
            embeddings: Some(vec![1.0, -2.0, 3.0, 4.0]),
            layer_down: vec![vec![1.0, 2.0], vec![4.0, -8.0]],
            layer_norms: vec![None, Some(vec![1.0, 1.0])],
            final_norm: Some(vec![2.0, 2.0]),
            lm_head: None,
        };
        let quirks = ModelScaleQuirks {
            embedding_scale: 2.5,
            residual_scales: vec![0.5, 0.25],
            layer_output_scales: vec![2.0, 8.0],
            logit_scale: 0.5,
            route_scales: vec![0.25, 0.5],
        };
        let summary = fold_model_scales(&mut weights, &quirks).expect("fold scales");
        assert!(summary.folded_embeddings);
        assert!(summary.folded_final_norm);
        assert!(!summary.folded_lm_head);
        assert_eq!(summary.folded_down_layers, 2);
        assert_eq!(summary.folded_layer_norms, 1);

        // Embedding scaled by 2.5.
        assert_eq!(weights.embeddings.unwrap(), vec![2.5, -5.0, 7.5, 10.0]);
        // Layer 0 (no post norm): down scaled by out(2.0) * res(0.5) * route(0.25) = 0.25.
        assert_eq!(weights.layer_down[0], vec![0.25, 0.5]);
        // Layer 1 (with post norm): norm scaled by out(8.0)*res(0.25) = 2.0, down scaled by route(0.5).
        assert_eq!(weights.layer_down[1], vec![2.0, -4.0]);
        assert_eq!(weights.layer_norms[1].as_ref().unwrap(), &vec![2.0, 2.0]);
        // Tied final_norm scaled by logit_scale (0.5).
        assert_eq!(weights.final_norm.unwrap(), vec![1.0, 1.0]);
    }

    #[test]
    fn v2_alignment_anchor_faer_thin_svd_is_orthonormal() {
        let (num_probes, residuals) = synthetic_canonical_probe_residuals(8);
        let (basis_dim, bytes) =
            compute_alignment_anchor_basis(&residuals, num_probes, 8, 4).expect("thin SVD");
        assert_eq!(basis_dim, 4 * 8);
        assert_eq!(bytes.len(), basis_dim * 4);

        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Verify all 4 basis columns are unit-norm and mutually orthogonal.
        for i in 0..4 {
            let vi = &vals[i * 8..(i + 1) * 8];
            let norm: f32 = vi.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "col {i} norm {norm}");
            for j in (i + 1)..4 {
                let vj = &vals[j * 8..(j + 1) * 8];
                let dot: f32 = vi.iter().zip(vj).map(|(a, b)| a * b).sum();
                assert!(dot.abs() < 1e-5, "cols ({i}, {j}) dot {dot}");
            }
        }
    }

    #[test]
    fn v2_emit_single_file_and_round_trip_v2_graph_execution() {
        use mummu_format::{ActivationKind, MummuFile};

        let dir = std::env::temp_dir().join(format!("mummu-stage4-v2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out_path = dir.join("stage4_model.mummu");

        // 2-layer ragged SubMoE with hidden = 4, 3 experts:
        // Layer 0: inter = 10 -> e0=6 (4+2), e1=4 (4+0), e2=0 (SKIP)
        // Layer 1: inter = 24 -> e0=12 (8+4), e1=8 (8+0), e2=4 (4+0)
        let in_dim = 4usize;
        let out_dim = 4usize;

        // Layer 0 grouping: neurons 0..6 -> e0, 6..10 -> e1 (e2 skipped).
        let g0 = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
        // Layer 1 grouping: 12 -> e0, 8 -> e1, 4 -> e2.
        let mut g1 = vec![0; 12];
        g1.extend(vec![1; 8]);
        g1.extend(vec![2; 4]);

        // Layer 0 weights: make expert 1 (neurons 6..10) an exact identity in `up`
        // and `2.0 * identity` in `down` BEFORE scale folding.
        let mut l0_up = vec![0.0f32; 10 * in_dim];
        for r in 0..6 {
            l0_up[r * in_dim + (r % in_dim)] = 0.5;
        }
        for r in 0..4 {
            l0_up[(6 + r) * in_dim + r] = 1.0;
        }
        let mut l0_down = vec![0.0f32; out_dim * 10];
        for r in 0..out_dim {
            l0_down[r * 10 + (6 + r)] = 2.0; // expert 1 columns 6..10
            l0_down[r * 10 + (r % 6)] = 0.25; // expert 0 columns 0..6
        }

        // Layer 1 weights (larger, with quantized Q8 down + lower Q4 tier).
        let l1_up: Vec<f32> = (0..24 * in_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let l1_down: Vec<f32> = (0..out_dim * 24)
            .map(|i| ((i as f32) * 0.23).cos() * 0.5)
            .collect();

        // Single adaptive routing block covering layers 0..2:
        // e0 prefers +x[0], e1 prefers +x[1], e2 prefers +x[2].
        let router_w = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        ];

        // Scale quirks to fold into weights:
        // - Layer 0: out_scale=1.5, residual_scale=2.0, route_scale=0.5 -> net down factor = 1.5
        //   So expert 1 (originally 2*I) becomes 3*I after folding!
        // - Global: embedding_scale = 2.0, logit_scale = 0.5 (folded into final_norm).
        let sub_scales = ModelScaleQuirks {
            embedding_scale: 1.0,
            residual_scales: vec![2.0, 1.0],
            layer_output_scales: vec![1.5, 1.0],
            logit_scale: 1.0,
            route_scales: vec![0.5, 1.0],
        };

        let spec = V2EmitSpec {
            model_name: "stage4-ragged-moe2".into(),
            execution_order: vec!["tok_emb".into(), "sub_0".into(), "final_norm".into()],
            sub_moes: vec![SubMoEEmitSpec {
                id: "sub_0".into(),
                in_dim,
                out_dim,
                route_rate: RouteRate::Token,
                op_graph: vec![
                    Op::Linear { in_dim, out_dim, bias: false },
                    Op::Activation { name: ActivationKind::Relu },
                    Op::Linear { in_dim, out_dim, bias: false },
                ],
                state_spec: StateSpec::Stateless,
                route_block: 2,
                group: vec![g0, g1],
                expert_count: 3,
                routers: vec![router_w],
                layers: vec![
                    LayerEmitWeights {
                        row_tensors: vec![SourceRowTensor {
                            suffix: "up".into(),
                            source_native: Precision::F32,
                            raw_bytes: encode_precision_bytes(&l0_up, Precision::F32).unwrap(),
                            source_f32: Some(l0_up.clone()),
                            verify_untrained_f32: Some(l0_up),
                        }],
                        down_f32: l0_down,
                        down_source_native: Precision::F32,
                        down_cuts_quant_blocks: false,
                        down_policy: DownPrecisionPolicy::default(),
                        post_norm: None,
                        extra_lower_tiers: vec![Precision::F16],
                    },
                    LayerEmitWeights {
                        row_tensors: vec![SourceRowTensor {
                            suffix: "up".into(),
                            source_native: Precision::F16,
                            raw_bytes: encode_precision_bytes(&l1_up, Precision::F16).unwrap(),
                            source_f32: Some(l1_up),
                            verify_untrained_f32: None,
                        }],
                        down_f32: l1_down,
                        down_source_native: Precision::Q8,
                        down_cuts_quant_blocks: true,
                        down_policy: DownPrecisionPolicy {
                            max_rel_rmse: 0.02,
                            layer_override: None,
                            allow_q5: false,
                        },
                        post_norm: None,
                        extra_lower_tiers: vec![Precision::Q4, Precision::Q2],
                    },
                ],
                scale_quirks: sub_scales,
                probe_residuals: None,
                anchor_max_rank: 3,
                curve_family: CurveFamily::CubicHermite,
                tangent_dim: 4,
                curve_hierarchy: None,
                adjust_levels: vec![
                    AdjustLevelInput {
                        miss_threshold: 0.0,
                        deltas: Vec::new(),
                    },
                    AdjustLevelInput {
                        miss_threshold: 0.05,
                        deltas: vec![AdjustDeltaInput {
                            target_tensor: "sub_0.l0.e1.down".into(),
                            precision: Precision::F16,
                            shape: vec![4, 4],
                            values: vec![0.01; 16],
                        }],
                    },
                ],
                coupling_hints: vec![CouplingHint {
                    from_sub_moe: "sub_0".into(),
                    to_sub_moe: "sub_0".into(),
                    strength: 0.85,
                }],
            }],
            norms: vec![NormEmitSpec {
                name: "final_norm".into(),
                values: vec![2.0, 4.0, 6.0, 8.0],
                source_native: Precision::F32,
            }],
            lookups: vec![
                LookupEmitSpec {
                    name: "tok_emb".into(),
                    shape: vec![4, 4],
                    values: (0..16).map(|i| i as f32).collect(),
                    source_native: Precision::F32,
                    is_token_embedding: true,
                },
                LookupEmitSpec {
                    name: "ple_emb".into(),
                    shape: vec![2, 2, 4],
                    values: (0..16).map(|i| (i as f32) * 0.5).collect(),
                    source_native: Precision::F32,
                    is_token_embedding: false,
                },
            ],
            final_norm_name: Some("final_norm".into()),
            global_scales: ModelScaleQuirks {
                embedding_scale: 2.0,
                logit_scale: 0.5,
                ..ModelScaleQuirks::default()
            },
            tokenizer: TokenizerBlock {
                tokenizer_json: "{\"version\":\"1.0\"}".into(),
                bos_id: Some(1),
                eos_ids: vec![2, 3],
                chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
            },
        };

        let header = emit_mummu_v2(&spec, &out_path).expect("emit_mummu_v2");
        assert_eq!(header.version, FORMAT_VERSION);
        assert_eq!(header.payload_offset % PAGE_ALIGN, 0);
        assert_ne!(header.content_id, [0u8; 32]);

        // Refuses overwriting an existing file.
        assert!(emit_mummu_v2(&spec, &out_path).unwrap_err().contains("exists"));

        // Verify raw MummuFile invariants (SHA-256, no up-cast tiers, BuddyPacker alignment).
        let raw_file = MummuFile::open(&out_path).expect("MummuFile::open");
        raw_file.verify_checksum().expect("SHA-256 valid");
        for t in &raw_file.manifest().tensors {
            for (&prec, &span) in &t.tiers {
                assert!(
                    prec.check_not_upcast(t.source_native).is_ok(),
                    "tensor '{}' up-cast tier {:?} > {:?}",
                    t.name,
                    prec,
                    t.source_native
                );
                if span.len >= PAGE_ALIGN {
                    assert_eq!(span.offset % PAGE_ALIGN, 0);
                } else {
                    assert_eq!(span.offset % mummu_format::CACHE_ALIGN, 0);
                }
            }
        }

        // Round-trip open & execute via V2Graph::open!
        let dev = crate::backend::cpu_device();
        let graph = crate::onboard::v2::V2Graph::open(&out_path, &dev).expect("V2Graph::open");
        assert_eq!(graph.model_name, "stage4-ragged-moe2");
        assert_eq!(graph.content_id(), header.content_id);
        assert_eq!(graph.tokenizer.bos_id, Some(1));
        assert_eq!(graph.tokenizer.eos_ids, vec![2, 3]);

        let sub = graph.sub_moe("sub_0").expect("sub_0");
        assert!(matches!(
            sub.router,
            RouterSpec::Linear { in_dim: 4, expert_count: 3, selection_only: true }
        ));
        assert_eq!(sub.expert_bank.slot(0, 0).unwrap().tiles, (4, 2));
        assert_eq!(sub.expert_bank.slot(0, 1).unwrap().tiles, (4, 0));
        assert_eq!(sub.expert_bank.slot(0, 2).unwrap().tiles, (0, 0));
        assert_eq!(sub.expert_bank.slot(1, 0).unwrap().tiles, (8, 4));
        assert_eq!(sub.expert_bank.slot(1, 1).unwrap().tiles, (8, 0));
        assert_eq!(sub.expert_bank.slot(1, 2).unwrap().tiles, (4, 0));

        // Verify folded scales in live execution:
        // Input [0, 3, -1, 2] routes to expert 1 -> relu -> [0, 3, 0, 2] -> folded 3*I -> [0, 9, 0, 6].
        let input = [0.0f32, 3.0, -1.0, 2.0];
        assert_eq!(sub.route_top_k(&input, 0, 1).unwrap(), vec![1]);
        let out = sub.execute_layer_f32(0, &input, 1).expect("execute layer 0");
        assert_eq!(out, vec![0.0, 9.0, 0.0, 6.0]);

        // Layer 1 (Q8 down with Q4/Q2 lower tiers) also executes cleanly without error.
        let out_l1 = sub.execute_layer_f32(1, &input, 2).expect("execute layer 1");
        assert_eq!(out_l1.len(), 4);
        assert!(out_l1.iter().all(|v| v.is_finite()));

        // Verify folded embedding_scale (2.0) on tok_emb row 1 ([4, 5, 6, 7] * 2 = [8, 10, 12, 14]).
        let tok = graph.lookup("tok_emb").expect("tok_emb");
        assert_eq!(tok.gather_f32(&[1]).unwrap(), vec![8.0, 10.0, 12.0, 14.0]);

        // Verify folded logit_scale (0.5) on final_norm ([2,4,6,8]*0.5 = [1,2,3,4]).
        let norm = graph.norm("final_norm").expect("final_norm");
        let normed = norm.apply_f32(&[2.0, 2.0, 2.0, 2.0]).unwrap();
        for (i, &v) in normed.iter().enumerate() {
            assert!((v - (i + 1) as f32).abs() < 1e-4, "norm[{i}] = {v}");
        }

        // Verify required CurveSection & canonical probe_set_id alignment anchor.
        assert_eq!(sub.alignment_anchor.probe_set_id, canonical_v1_id());
        assert_eq!(sub.alignment_anchor.basis_dim, 3 * 4);
        assert_eq!(sub.anchor_basis.to_f32_vec().unwrap().len(), 3 * 4);
        assert_eq!(sub.curve_metadata.hierarchy.len(), 3);
        assert_eq!(sub.curve_metadata.adjust_levels.len(), 2);
        assert_eq!(sub.curve_metadata.adjust_levels[1].deltas.len(), 1);
        assert_eq!(sub.curve_metadata.coupling_hints.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
