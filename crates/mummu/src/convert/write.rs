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
}
