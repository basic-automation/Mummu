//! Pieces of the text-model expert layout v3 for search models (f32 and
//! bf16 sources): gate and up parts `Q8_0`, experts end to end
//! (`[hidden, Σ widths]` in GGUF order); down parts `Q8_0`, each expert's
//! units rounded up to a block of 32 with zero units (`[Σ rounded, hidden]`);
//! the router f32 and able to choose ([`router`]); it only selects, and each
//! selected expert is added with weight one.

use super::super::kokoro::Dict;
use super::super::write::{Out, rounded};
use crate::gguf::GgufValue;

/// Units in a `Q8_0` block.
pub const Q8: usize = 32;
/// Header key (`{arch}.` before it), Bool true: the router only chooses
/// which experts run and each chosen one is added with weight one. Proposed
/// in any-model-to-moe.md (v3, 2026-12-28), the same name as
/// `write::SELECTION_ONLY` of the text writer: if it is renamed, rename here.
pub const SELECTION_ONLY: &str = "expert_selection_only";

/// ggml's type id of `Q8_0`.
const Q8_ID: u32 = 8;

/// Rows `idx` of `m` (`[inter, width]`, row-major) end to end, `Q8_0`, GGUF
/// dims `[width, idx.len()]`.
///
/// # Errors
/// `width` is not whole blocks of 32.
pub(crate) fn q8_rows(name: String, m: &[f32], width: usize, idx: &[usize]) -> Result<Out, String> {
    if !width.is_multiple_of(Q8) {
        return Err(format!("{name}: rows of {width} are not whole Q8_0 blocks"));
    }
    let v: Vec<f32> = idx.iter().flat_map(|&j| m[j * width..(j + 1) * width].iter().copied()).collect();
    Ok(Out { name, dims: vec![width as u64, idx.len() as u64], ty: Q8_ID, bytes: crate::nn::kquant::q8_0_bytes(&v) })
}

/// The down columns of each part (`parts[e]`, unit indices) of `down`
/// (`[out, inter]`, row-major), times `s`, `Q8_0`: per output row, each
/// part's units then zero units up to its width rounded to 32. GGUF dims
/// `[Σ rounded, out]`.
pub(crate) fn q8_down(name: String, down: &[f32], inter: usize, parts: &[&[usize]], s: f32) -> Out {
    let out = down.len() / inter;
    let n: usize = parts.iter().map(|p| rounded(p.len(), Q8)).sum();
    let mut row = vec![0f32; n];
    let mut bytes = Vec::with_capacity(out * n / Q8 * 34);
    for o in 0..out {
        row.fill(0.0);
        let mut at = 0;
        for p in parts {
            for (c, &j) in p.iter().enumerate() {
                row[at + c] = down[o * inter + j] * s;
            }
            at += rounded(p.len(), Q8);
        }
        bytes.extend(crate::nn::kquant::q8_0_bytes(&row));
    }
    Out { name, dims: vec![n as u64, out as u64], ty: Q8_ID, bytes }
}

/// A down part read back (`[out, Σ rounded]`, row-major) without its zero
/// units: `[out, Σ widths]`.
///
/// # Errors
/// It is not that size.
pub(crate) fn unpad(v: &[f32], out: usize, widths: &[usize]) -> Result<Vec<f32>, String> {
    let n: usize = widths.iter().map(|&w| rounded(w, Q8)).sum();
    if v.len() != out * n {
        return Err(format!("a down part of {} values, want {out} × {n}", v.len()));
    }
    let total: usize = widths.iter().sum();
    let mut d = Vec::with_capacity(out * total);
    for o in 0..out {
        let mut at = o * n;
        for &w in widths {
            d.extend_from_slice(&v[at..at + w]);
            at += rounded(w, Q8);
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
/// the dense layer exactly, before `Q8_0`. A trained router replaces it.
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

/// The largest difference of `got` from `want` in `Q8_0` steps of `want`'s
/// largest weight (`amax / 127`); rounding to `Q8_0` keeps this at or under
/// about half a step (plus the f16 scale's own rounding).
#[must_use]
pub fn q8_steps(got: &[f32], want: &[f32]) -> f32 {
    let amax = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        return got.iter().fold(0f32, |m, v| m.max(v.abs()));
    }
    got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max) / (amax / 127.0)
}
