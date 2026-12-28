//! Pieces of the text-model expert layout v3 for search models: a direct
//! conversion, nothing rounded. Every expert tensor keeps the checkpoint's
//! own type (bf16 stays bf16, f32 stays f32): gate and up parts end to end
//! (`[hidden, Σ widths]` in GGUF order), down parts end to end
//! (`[Σ widths, hidden]`; the block of these types is one unit, so no
//! padding). The router is f32 and able to choose ([`router`]); it only
//! selects, and each selected expert is added with weight one, so every
//! expert on is the dense layer bit for bit.

use super::super::kokoro::Dict;
use super::super::write::{Out, f32_out, rounded};
use crate::gguf::{GgmlType, GgufValue};

/// Header key (`{arch}.` before it), Bool true: the router only chooses
/// which experts run and each chosen one is added with weight one: the text
/// writer's, so both kinds of file say it alike.
pub use super::super::write::SELECTION_ONLY;

/// A tensor in the checkpoint's own float type (dims outermost first):
/// bf16 and f16 as they are, anything else f32.
pub(crate) fn typed(name: String, dims: &[usize], v: &[f32], ty: GgmlType) -> Out {
    let (id, bytes): (u32, Vec<u8>) = match ty {
        GgmlType::BF16 => (30, v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()),
        GgmlType::F16 => (1, v.iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect()),
        _ => return f32_out(name, dims, v),
    };
    Out { name, dims: dims.iter().rev().map(|&d| d as u64).collect(), ty: id, bytes }
}

/// Rows `idx` of `m` (`[inter, width]`, row-major) end to end, type `ty`,
/// GGUF dims `[width, idx.len()]`.
pub(crate) fn part_rows(name: String, m: &[f32], width: usize, idx: &[usize], ty: GgmlType) -> Out {
    let v: Vec<f32> = idx.iter().flat_map(|&j| m[j * width..(j + 1) * width].iter().copied()).collect();
    typed(name, &[idx.len(), width], &v, ty)
}

/// The down columns of each part (`parts[e]`, unit indices) of `down`
/// (`[out, inter]`, row-major), end to end, type `ty`: GGUF dims `[Σ widths, out]`.
pub(crate) fn part_down(name: String, down: &[f32], inter: usize, parts: &[&[usize]], ty: GgmlType) -> Out {
    let out = down.len() / inter;
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let mut v = Vec::with_capacity(out * n);
    for o in 0..out {
        for p in parts {
            v.extend(p.iter().map(|&j| down[o * inter + j]));
        }
    }
    typed(name, &[out, n], &v, ty)
}

/// A down part read back (`[out, Σ widths]`, or `[out, Σ rounded]` for a
/// `Q8_0` file whose experts start on 32-unit blocks) as `[out, Σ widths]`.
///
/// # Errors
/// It is neither size.
pub(crate) fn unpad(v: &[f32], out: usize, widths: &[usize]) -> Result<Vec<f32>, String> {
    let total: usize = widths.iter().sum();
    if v.len() == out * total {
        return Ok(v.to_vec());
    }
    let n: usize = widths.iter().map(|&w| rounded(w, 32)).sum();
    if v.len() != out * n {
        return Err(format!("a down part of {} values, want {out} × {total}", v.len()));
    }
    let mut d = Vec::with_capacity(out * total);
    for o in 0..out {
        let mut at = o * n;
        for &w in widths {
            d.extend_from_slice(&v[at..at + w]);
            at += rounded(w, 32);
        }
    }
    Ok(d)
}

/// [`unpad`] on a dict read from a file: `blk.N.ffn_down_exps.weight` by the
/// widths `lengths` (layer after layer, `experts` a layer) and
/// `blk.N.ffn_down_shexp.weight` by the rows of `ffn_{key}_shexp.weight`.
///
/// # Errors
/// A down part is not the size its widths say.
pub(crate) fn unpad_dict(d: &mut Dict, lengths: &[usize], experts: usize, key: &str) -> Result<(), String> {
    let mut l = 0;
    while let Some((dims, v)) = d.get(&format!("blk.{l}.ffn_down_exps.weight")) {
        let widths = lengths.get(l * experts..(l + 1) * experts).ok_or_else(|| format!("no widths for blk.{l}"))?;
        let out = dims[0];
        let flat = unpad(v, out, widths).map_err(|e| format!("blk.{l}.ffn_down_exps: {e}"))?;
        d.insert(format!("blk.{l}.ffn_down_exps.weight"), (vec![out, widths.iter().sum()], flat));
        if let Some(core) = d.get(&format!("blk.{l}.ffn_{key}_shexp.weight")).map(|(dims, _)| dims[0]) {
            let name = format!("blk.{l}.ffn_down_shexp.weight");
            let (dims, v) = d.get(&name).ok_or_else(|| format!("{name} is missing"))?;
            let out = dims[0];
            let flat = unpad(v, out, &[core]).map_err(|e| format!("{name}: {e}"))?;
            d.insert(name, (vec![out, core], flat));
        }
        l += 1;
    }
    Ok(())
}

/// A router that can choose (no two rows alike): row `e` is 0.01 × the mean
/// input row (`rows`, `[inter, width]`) of expert `e`'s units `each[e]`, as
/// Whisper's writer does. The router only selects: each selected expert is
/// added with weight one (the gateless and voice rule), so every expert on is
/// the dense layer exactly. A trained router replaces it.
///
/// # Errors
/// Two experts' rows come out alike.
pub(crate) fn router(rows: &[f32], width: usize, each: &[Vec<usize>]) -> Result<Vec<f32>, String> {
    let e = each.len();
    let mut r = vec![0f32; e * width];
    for (x, mine) in each.iter().enumerate() {
        for &j in mine {
            for c in 0..width {
                r[x * width + c] += 0.01 * rows[j * width + c] / mine.len() as f32;
            }
        }
    }
    for a in 0..e {
        for b in a + 1..e {
            if r[a * width..(a + 1) * width] == r[b * width..(b + 1) * width] {
                return Err(format!("the router rows of experts {a} and {b} are alike: it could not choose between them"));
            }
        }
    }
    Ok(r)
}

/// `expert_shared_feed_forward_length`: one number when every layer's
/// always-on part is as wide, else one a layer (as the Whisper writer does).
pub(crate) fn shared_len(cores: &[usize]) -> GgufValue {
    if cores.windows(2).all(|w| w[0] == w[1]) {
        GgufValue::U32(cores.first().copied().unwrap_or(0) as u32)
    } else {
        GgufValue::Array(cores.iter().map(|&c| GgufValue::U32(c as u32)).collect())
    }
}

/// The always-on widths a header says, one a layer.
pub(crate) fn shared_of(v: Option<&GgufValue>, layers: usize) -> Vec<usize> {
    match v {
        Some(GgufValue::Array(a)) => a.iter().map(|v| v.as_u64().map_or(0, |x| x as usize)).collect(),
        Some(v) => vec![v.as_u64().map_or(0, |x| x as usize); layers],
        None => vec![0; layers],
    }
}
