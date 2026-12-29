//! Kokoro's experts written as a file (voice layout v1, in the names the
//! loader reads: `onboard::voice`), and read back as a whole model for the
//! check that every expert on equals the original.
//!
//! Each expert site, named by its tensor prefix `P`, keeps its units in
//! expert order, experts one after another at their true widths (`_exps`,
//! `P.expert_feed_forward_lengths`). The text encoder's feed-forward part
//! is under `bert.` in a text model's names (keys under `kokoro.bert.`).
//! Every site keeps its always-on units as a shared expert (`_shexp`, `P.
//! expert_shared_feed_forward_length`) before the experts ([`write_with`]
//! can make them expert 0 instead, kept chosen by the router's bias). The order is applied once
//! to every tensor that indexes the units (the readers' columns, norms and
//! residual streams they flow into), so no index table is needed and the
//! model stays the same function.
//!
//! Sites with experts: ALBERT's feed-forward part (one set of weights at all
//! 12 depths: one unit order, taken from the grouping of depth 0), each
//! LSTM direction, the text encoder's convs, the first conv of every conv
//! pair (`AdainResBlk1d`'s `conv1`, `AdaINResBlock1`'s `convs1`) and
//! `decoder.asr_res`. A conv whose output channels are added to a residual
//! stream (a pair's second conv, a shortcut, `ups`, `noise_convs`) or that
//! works channel by channel on one (`pool`) cannot have an order of its own:
//! it is written whole (a pair's second conv as the pair's `ffn_down`), and
//! its grouping is not used.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::{Dict, read_dict};
use crate::convert::write::{Out, emit, f32_out};
use crate::gguf::{GgufFile, GgufValue};

/// A run of unit-indexed values: tensor `src` along `axis`, `units` of them
/// at each of `offs` (several: stacked as a leading axis in the file).
struct Part {
    out: &'static str,
    src: String,
    axis: usize,
    offs: Vec<usize>,
}

fn part(out: &'static str, src: impl Into<String>, axis: usize, offs: Vec<usize>) -> Part {
    Part { out, src: src.into(), axis, offs }
}

/// One expert site.
struct Site {
    /// Tensor prefix in the file.
    p: String,
    /// The traced layer whose grouping it takes.
    key: String,
    rate: &'static str,
    act: &'static str,
    /// The unit-indexed tensors written as `P.<out>` (first: the up, read by the router).
    parts: Vec<Part>,
    /// The router reads the up part's input; for an LSTM the cell
    /// candidate's rows (`offs[2]`).
    router_off: usize,
    /// The output's bias, written once as `P.ffn_down.bias`.
    down_bias: Option<String>,
    /// Other places indexing the units, ordered in place: tensor, axis, offset.
    other: Vec<(String, usize, usize)>,
    meta: Vec<(&'static str, GgufValue)>,
}

fn shape(d: &Dict, n: &str) -> Result<Vec<usize>, String> {
    d.get(n).map(|e| e.0.clone()).ok_or_else(|| format!("missing tensor `{n}`"))
}

/// `(outer, len, inner)` around `axis`.
fn around(s: &[usize], axis: usize) -> (usize, usize, usize) {
    (s[..axis].iter().product(), s[axis], s[axis + 1..].iter().product())
}

/// Along `axis`, positions `off..off + perm.len()` take the values at `off + perm[i]`.
fn permute(d: &mut Dict, n: &str, axis: usize, off: usize, perm: &[usize]) -> Result<(), String> {
    let (s, v) = d.get_mut(n).ok_or_else(|| format!("missing tensor `{n}`"))?;
    let (outer, len, inner) = around(s, axis);
    if off + perm.len() > len {
        return Err(format!("`{n}`: {} units at {off} past {len} along axis {axis}", perm.len()));
    }
    let old = v.clone();
    for o in 0..outer {
        for (i, &p) in perm.iter().enumerate() {
            let (to, from) = ((o * len + off + i) * inner, (o * len + off + p) * inner);
            v[to..to + inner].copy_from_slice(&old[from..from + inner]);
        }
    }
    Ok(())
}

/// Positions `off..off + n` along `axis`: the slice's shape and values.
fn take(s: &[usize], v: &[f32], axis: usize, off: usize, n: usize) -> (Vec<usize>, Vec<f32>) {
    let (outer, len, inner) = around(s, axis);
    let mut out = Vec::with_capacity(outer * n * inner);
    for o in 0..outer {
        out.extend_from_slice(&v[(o * len + off) * inner..(o * len + off + n) * inner]);
    }
    let mut sh = s.to_vec();
    sh[axis] = n;
    (sh, out)
}

/// `src` (shape `ss`) written into `dst` (shape `ds`) at `off` along `axis`.
fn put(ds: &[usize], dst: &mut [f32], axis: usize, off: usize, ss: &[usize], src: &[f32]) {
    let (outer, len, inner) = around(ds, axis);
    let n = ss[axis];
    for o in 0..outer {
        dst[(o * len + off) * inner..(o * len + off + n) * inner].copy_from_slice(&src[o * n * inner..(o + 1) * n * inner]);
    }
}

/// Weight norms folded (`g v / |v|` into `.weight`), each LSTM's two biases summed into `bias_ih`.
fn folded(mut d: Dict) -> Dict {
    let gs: Vec<String> = d.keys().filter_map(|k| k.strip_suffix(".weight_g").map(str::to_string)).collect();
    for b in gs {
        let (_, g) = d.remove(&format!("{b}.weight_g")).expect("listed");
        if let Some((s, mut v)) = d.remove(&format!("{b}.weight_v")) {
            crate::nn::conv::fold_weight_norm(&g, &mut v);
            d.insert(format!("{b}.weight"), (s, v));
        }
    }
    let hh: Vec<String> = d.keys().filter(|k| k.contains(".bias_hh_l0")).cloned().collect();
    for k in hh {
        let (_, b) = d.remove(&k).expect("listed");
        if let Some((_, a)) = d.get_mut(&k.replace(".bias_hh_l0", ".bias_ih_l0")) {
            a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
        }
    }
    d
}

/// The places a stream of `C` channels entering `AdainResBlk1d` `b` at
/// channel `off` is read: the input norm, the pool, `conv1`, the shortcut;
/// with no shortcut the stream runs on through the residual sum into the
/// next block.
fn block_input(d: &Dict, b: &str, off: usize, out: &mut Vec<(String, usize, usize)>) -> Result<(), String> {
    let c = shape(d, &format!("{b}.norm1.fc.weight"))?[0] / 2;
    for t in ["weight", "bias"] {
        out.push((format!("{b}.norm1.fc.{t}"), 0, off));
        out.push((format!("{b}.norm1.fc.{t}"), 0, c + off));
    }
    if d.contains_key(&format!("{b}.pool.weight")) {
        out.push((format!("{b}.pool.weight"), 0, off));
        out.push((format!("{b}.pool.bias"), 0, off));
    }
    out.push((format!("{b}.conv1.weight"), 1, off));
    if d.contains_key(&format!("{b}.conv1x1.weight")) {
        out.push((format!("{b}.conv1x1.weight"), 1, off));
        return Ok(());
    }
    out.push((format!("{b}.conv2.weight"), 0, off));
    out.push((format!("{b}.conv2.bias"), 0, off));
    let (stem, i) = b.rsplit_once('.').ok_or("block name")?;
    let next = format!("{stem}.{}", i.parse::<usize>().map_err(|e| e.to_string())? + 1);
    if d.contains_key(&format!("{next}.norm1.fc.weight")) {
        block_input(d, &next, off, out)?;
    }
    Ok(())
}

fn conv_meta(k: usize, dil: usize) -> GgufValue {
    GgufValue::Array([k, 1, dil, (k * dil - dil) / 2].iter().map(|&v| GgufValue::U32(v as u32)).collect())
}

/// Every expert site of the checkpoint `d` (weight norms folded).
#[allow(clippy::too_many_lines)]
fn plan(d: &Dict) -> Result<Vec<Site>, String> {
    let mut sites = Vec::new();
    // ALBERT's feed-forward part.
    let a = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    sites.push(Site {
        p: "bert.blk.0".into(),
        key: "bert.depth0.ffn".into(),
        rate: "token",
        act: "gelu_tanh",
        parts: vec![part("ffn_up_exps.weight", format!("{a}.ffn.weight"), 0, vec![0]), part("ffn_up_exps.bias", format!("{a}.ffn.bias"), 0, vec![0]), part("ffn_down_exps.weight", format!("{a}.ffn_output.weight"), 1, vec![0])],
        router_off: 0,
        down_bias: Some(format!("{a}.ffn_output.bias")),
        other: vec![],
        meta: vec![("depths", GgufValue::U32(12))],
    });
    // LSTMs: each direction a site; where their output is read.
    let lstm = |m: &str, rate: &'static str, readers: &dyn Fn(usize, usize) -> Result<Vec<(String, usize, usize)>, String>, down: Option<&str>| -> Result<Vec<Site>, String> {
        let h = shape(d, &format!("{m}.weight_hh_l0"))?[1];
        let mut out = Vec::new();
        for (dir, sfx) in ["", "_reverse"].into_iter().enumerate() {
            let g = vec![0, h, 2 * h, 3 * h];
            let mut parts = vec![
                part("lstm_ih_exps.weight", format!("{m}.weight_ih_l0{sfx}"), 0, g.clone()),
                part("lstm_hh_exps.weight", format!("{m}.weight_hh_l0{sfx}"), 0, g.clone()),
                part("lstm_exps.bias", format!("{m}.bias_ih_l0{sfx}"), 0, g),
            ];
            if let Some(w) = down {
                parts.push(part("ffn_down_exps.weight", w, 1, vec![dir * h]));
            }
            let mut other = vec![(format!("{m}.weight_hh_l0{sfx}"), 1, 0)];
            other.extend(readers(dir, h)?);
            let p = format!("{m}.{}", ["forward", "reverse"][dir]);
            out.push(Site { key: p.clone(), p, rate, act: "lstm", parts, router_off: 2, down_bias: None, other, meta: vec![] });
        }
        Ok(out)
    };
    let te = "predictor.text_encoder.lstms";
    for k in 0..3 {
        let fc = format!("{te}.{}.fc", 2 * k + 1);
        let readers = |dir: usize, h: usize| -> Result<Vec<(String, usize, usize)>, String> {
            let c = shape(d, &format!("{fc}.weight"))?[0] / 2;
            let mut o = Vec::new();
            for t in ["weight", "bias"] {
                o.push((format!("{fc}.{t}"), 0, dir * h));
                o.push((format!("{fc}.{t}"), 0, c + dir * h));
            }
            let next: Vec<String> = if k < 2 { vec![format!("{te}.{}", 2 * k + 2)] } else { vec!["predictor.lstm".into(), "predictor.shared".into()] };
            for n in next {
                o.push((format!("{n}.weight_ih_l0"), 1, dir * h));
                o.push((format!("{n}.weight_ih_l0_reverse"), 1, dir * h));
            }
            Ok(o)
        };
        sites.extend(lstm(&format!("{te}.{}", 2 * k), "token", &readers, None)?);
    }
    sites.extend(lstm("predictor.lstm", "token", &|dir, h| Ok(vec![("predictor.duration_proj.linear_layer.weight".into(), 1, dir * h)]), None)?);
    let shared_readers = |dir: usize, h: usize| -> Result<Vec<(String, usize, usize)>, String> {
        let mut o = Vec::new();
        block_input(d, "predictor.F0.0", dir * h, &mut o)?;
        block_input(d, "predictor.N.0", dir * h, &mut o)?;
        Ok(o)
    };
    sites.extend(lstm("predictor.shared", "frame", &shared_readers, None)?);
    // The text encoder's convs (each conv, layer norm, leaky relu), then its LSTM.
    for i in 0..3 {
        let c = format!("text_encoder.cnn.{i}");
        let k = shape(d, &format!("{c}.0.weight"))?[2];
        let mut other = vec![(format!("{c}.1.gamma"), 0, 0), (format!("{c}.1.beta"), 0, 0)];
        if i < 2 {
            other.push((format!("text_encoder.cnn.{}.0.weight", i + 1), 1, 0));
        } else {
            other.push(("text_encoder.lstm.weight_ih_l0".into(), 1, 0));
            other.push(("text_encoder.lstm.weight_ih_l0_reverse".into(), 1, 0));
        }
        sites.push(Site {
            p: format!("{c}.0"),
            key: format!("{c}.0"),
            rate: "token",
            act: "layer_norm,leaky_relu:0.2",
            parts: vec![part("ffn_up_exps.weight", format!("{c}.0.weight"), 0, vec![0]), part("ffn_up_exps.bias", format!("{c}.0.bias"), 0, vec![0])],
            router_off: 0,
            down_bias: None,
            other,
            meta: vec![("conv1", conv_meta(k, 1)), ("halo", GgufValue::U32(((k - 1) / 2) as u32))],
        });
    }
    let enc_readers = |dir: usize, h: usize| -> Result<Vec<(String, usize, usize)>, String> {
        let mut o = Vec::new();
        block_input(d, "decoder.encode", dir * h, &mut o)?;
        o.push(("decoder.asr_res.0.weight".into(), 1, dir * h));
        Ok(o)
    };
    sites.extend(lstm("text_encoder.lstm", "token", &enc_readers, None)?);
    // Conv pairs.
    let pair = |b: &str, rate: &'static str| -> Result<Site, String> {
        let s1 = shape(d, &format!("{b}.conv1.weight"))?;
        let k2 = shape(d, &format!("{b}.conv2.weight"))?[2];
        let c = s1[0];
        Ok(Site {
            p: format!("{b}.conv1"),
            key: format!("{b}.conv1"),
            rate,
            act: "adain,leaky_relu:0.2",
            parts: vec![
                part("ffn_up_exps.weight", format!("{b}.conv1.weight"), 0, vec![0]),
                part("ffn_up_exps.bias", format!("{b}.conv1.bias"), 0, vec![0]),
                part("ada_exps.weight", format!("{b}.norm2.fc.weight"), 0, vec![0, c]),
                part("ada_exps.bias", format!("{b}.norm2.fc.bias"), 0, vec![0, c]),
                part("ffn_down_exps.weight", format!("{b}.conv2.weight"), 1, vec![0]),
            ],
            router_off: 0,
            down_bias: Some(format!("{b}.conv2.bias")),
            other: vec![],
            meta: vec![("conv1", conv_meta(s1[2], 1)), ("conv2", conv_meta(k2, 1)), ("halo", GgufValue::U32(((s1[2] - 1) / 2 + (k2 - 1) / 2) as u32))],
        })
    };
    for i in 0..3 {
        sites.push(pair(&format!("predictor.F0.{i}"), "frame")?);
    }
    for i in 0..3 {
        sites.push(pair(&format!("predictor.N.{i}"), "frame")?);
    }
    sites.push(pair("decoder.encode", "frame")?);
    // `asr_res`: its channels join the input of every decode block before the pool.
    let mut other = Vec::new();
    let mut i = 0;
    while d.contains_key(&format!("decoder.decode.{i}.norm1.fc.weight")) {
        let b = format!("decoder.decode.{i}");
        let c = shape(d, &format!("{b}.norm1.fc.weight"))?[0] / 2;
        let x = shape(d, "decoder.encode.conv2.weight")?[0];
        let r = shape(d, "decoder.asr_res.0.weight")?[0];
        if c != x + r + 2 {
            break;
        }
        block_input(d, &b, x, &mut other)?;
        i += 1;
    }
    sites.push(Site {
        p: "decoder.asr_res.0".into(),
        key: "decoder.asr_res.0".into(),
        rate: "frame",
        act: "identity",
        parts: vec![part("ffn_up_exps.weight", "decoder.asr_res.0.weight", 0, vec![0]), part("ffn_up_exps.bias", "decoder.asr_res.0.bias", 0, vec![0])],
        router_off: 0,
        down_bias: None,
        other,
        meta: vec![("conv1", conv_meta(1, 1)), ("halo", GgufValue::U32(0))],
    });
    let mut i = 0;
    while d.contains_key(&format!("decoder.decode.{i}.conv1.weight")) {
        sites.push(pair(&format!("decoder.decode.{i}"), "frame")?);
        i += 1;
    }
    // The vocoder's residual stacks: `convs1` with `adain2`, snake and `convs2`.
    let g = "decoder.generator";
    let stacks: Vec<String> = (0..).map(|i| format!("{g}.noise_res.{i}")).take_while(|s| d.contains_key(&format!("{s}.convs1.0.weight"))).chain((0..).map(|i| format!("{g}.resblocks.{i}")).take_while(|s| d.contains_key(&format!("{s}.convs1.0.weight")))).collect();
    for r in stacks {
        for (j, dil) in [1usize, 3, 5].into_iter().enumerate() {
            let s1 = shape(d, &format!("{r}.convs1.{j}.weight"))?;
            let k2 = shape(d, &format!("{r}.convs2.{j}.weight"))?[2];
            let c = s1[0];
            sites.push(Site {
                p: format!("{r}.convs1.{j}"),
                key: format!("{r}.convs1.{j}"),
                rate: "sample",
                act: "adain,snake",
                parts: vec![
                    part("ffn_up_exps.weight", format!("{r}.convs1.{j}.weight"), 0, vec![0]),
                    part("ffn_up_exps.bias", format!("{r}.convs1.{j}.bias"), 0, vec![0]),
                    part("ada_exps.weight", format!("{r}.adain2.{j}.fc.weight"), 0, vec![0, c]),
                    part("ada_exps.bias", format!("{r}.adain2.{j}.fc.bias"), 0, vec![0, c]),
                    part("snake_exps.alpha", format!("{r}.alpha2.{j}"), 1, vec![0]),
                    part("ffn_down_exps.weight", format!("{r}.convs2.{j}.weight"), 1, vec![0]),
                ],
                router_off: 0,
                down_bias: Some(format!("{r}.convs2.{j}.bias")),
                other: vec![],
                meta: vec![("conv1", conv_meta(s1[2], dil)), ("conv2", conv_meta(k2, 1)), ("halo", GgufValue::U32(((s1[2] - 1) * dil / 2 + (k2 - 1) / 2) as u32))],
            });
        }
    }
    Ok(sites)
}

/// The groups of `convert-kokoro-split` (`group.bin` and its `.json`): the
/// expert count and each traced layer's row by name.
///
/// # Errors
/// The files cannot be read or do not agree.
pub fn read_groups(group_bin: &Path) -> Result<(usize, HashMap<String, Vec<i32>>), String> {
    let side_path = group_bin.with_extension("bin.json");
    let side: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&side_path).map_err(|e| format!("{}: {e}", side_path.display()))?).map_err(|e| e.to_string())?;
    let experts = side["experts"].as_u64().ok_or("no experts")? as usize;
    let units: Vec<usize> = side["units"].as_array().ok_or("no units")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
    let names: Vec<String> = side["sites"].as_array().ok_or("no sites")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
    let raw: Vec<i32> = std::fs::read(group_bin).map_err(|e| format!("{}: {e}", group_bin.display()))?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if raw.len() != units.iter().sum::<usize>() || names.len() != units.len() {
        return Err(format!("{}: {} groups for {} units in {} sites", group_bin.display(), raw.len(), units.iter().sum::<usize>(), names.len()));
    }
    let mut rows = HashMap::new();
    let mut at = 0;
    for (n, u) in names.into_iter().zip(units) {
        rows.insert(n, raw[at..at + u].to_vec());
        at += u;
    }
    Ok((experts, rows))
}

/// A site's unit order (always-on first, then the experts in order), the
/// always-on count and each expert's width.
#[must_use]
pub fn unit_order(row: &[i32], experts: usize) -> (Vec<usize>, usize, Vec<usize>) {
    let mut perm: Vec<usize> = (0..row.len()).filter(|&j| row[j] < 0).collect();
    let core = perm.len();
    let mut widths = Vec::with_capacity(experts);
    for e in 0..experts {
        let mine: Vec<usize> = (0..row.len()).filter(|&j| row[j] == e as i32).collect();
        widths.push(mine.len());
        perm.extend(mine);
    }
    (perm, core, widths)
}

/// The checkpoint with every expert site's units in expert order (the same
/// model), its sites, and each site's order.
struct Converted {
    d: Dict,
    sites: Vec<Site>,
    orders: Vec<(Vec<usize>, usize, Vec<usize>)>,
    experts: usize,
}

fn convert(src_pth: &Path, group_bin: &Path) -> Result<Converted, String> {
    let (experts, rows) = read_groups(group_bin)?;
    let mut d = folded(read_dict(src_pth)?);
    let sites = plan(&d)?;
    let mut orders = Vec::new();
    for s in &sites {
        let row = rows.get(&s.key).ok_or_else(|| format!("no grouping for `{}` in {}", s.key, group_bin.display()))?;
        let up = &s.parts[0];
        let len = shape(&d, &up.src)?[up.axis];
        if row.len() * up.offs.len() != len {
            return Err(format!("`{}`: {} groups for {} units", s.key, row.len(), len / up.offs.len()));
        }
        let o = unit_order(row, experts);
        if o.0.len() != row.len() {
            return Err(format!("`{}`: a group outside 0..{experts}", s.key));
        }
        for p in &s.parts {
            for &off in &p.offs {
                permute(&mut d, &p.src, p.axis, off, &o.0)?;
            }
        }
        for (n, axis, off) in &s.other {
            permute(&mut d, n, *axis, *off, &o.0)?;
        }
        orders.push(o);
    }
    Ok(Converted { d, sites, orders, experts })
}

/// The checkpoint `src_pth` with every expert site's units in the order of
/// `group_bin` (the same model, permuted): what [`dense_from_file`] must give back.
///
/// # Errors
/// As [`write`].
pub fn permuted_dict(src_pth: &Path, group_bin: &Path) -> Result<Dict, String> {
    convert(src_pth, group_bin).map(|c| c.d)
}

/// Where the text encoder's tensors are in the file.
const TEXT: &str = "bert.";

/// The router bias that keeps a site's always-on units (its expert 0) chosen.
const ALWAYS_BIAS: f32 = 100.0;

/// A text-encoder tensor's name in the file: what the loader's importer
/// (`onboard::hf::part`) calls it, under `bert.`; `None` for what it leaves
/// out (the pooler).
fn text_name(pth: &Path, n: &str, sh: &[usize], v: &[f32]) -> Result<Option<String>, String> {
    let (sh2, v2) = (sh.to_vec(), v.to_vec());
    let e = crate::pytorch::Entry {
        name: n.to_string(),
        shape: sh.to_vec(),
        dtype: Some(crate::gguf::GgmlType::F32),
        data: std::sync::Arc::new(move || Ok(burn::tensor::TensorData::new(v2.clone(), sh2.clone()))),
    };
    let f = crate::onboard::hf::part(pth, &crate::pytorch::StateDict { tensors: vec![e] }, Vec::new(), TEXT)?;
    Ok(f.tensors.first().map(|t| format!("{TEXT}{}", t.name)))
}

/// The checkpoint as the writer reads it: weight norms folded, each LSTM's
/// biases summed into `bias_ih` (`bias_hh` gone).
///
/// # Errors
/// The file cannot be read.
pub fn checkpoint_dict(src_pth: &Path) -> Result<Dict, String> {
    read_dict(src_pth).map(folded)
}

/// A file's weights ([`dense_from_file`]) put back in the checkpoint's unit
/// order, with the grouping it was written from: to be compared with
/// [`checkpoint_dict`] bit for bit (`bias_hh`, all zeros, left out).
///
/// # Errors
/// As [`dense_from_file`], or the grouping does not fit.
pub fn checkpoint_order_from_file(dir: &Path, group_bin: &Path) -> Result<Dict, String> {
    let (experts, rows) = read_groups(group_bin)?;
    let mut d = dense_from_file(dir)?;
    d.retain(|k, _| !k.contains(".bias_hh_l0"));
    let sites = plan(&d)?;
    for s in sites.iter().rev() {
        let row = rows.get(&s.key).ok_or_else(|| format!("no grouping for `{}`", s.key))?;
        let perm = unit_order(row, experts).0;
        let mut inv = vec![0usize; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        for (n, axis, off) in s.other.iter().rev() {
            permute(&mut d, n, *axis, *off, &inv)?;
        }
        for p in s.parts.iter().rev() {
            for &off in &p.offs {
                permute(&mut d, &p.src, p.axis, off, &inv)?;
            }
        }
    }
    Ok(d)
}

fn shexp(out: &str) -> String {
    out.replace("_exps", "_shexp")
}

/// Kokoro `src_pth` (`kokoro-v1_0.pth`) with the groups of `group_bin`
/// (from `convert-kokoro-split`), every expert on, to `out_dir/model.gguf`
/// (voice layout v1; `config.json` beside the source copied along).
///
/// # Errors
/// A file cannot be read or written, or the grouping does not fit the model.
pub fn write(src_pth: &Path, group_bin: &Path, out_dir: &Path) -> Result<(), String> {
    write_with(src_pth, group_bin, out_dir, true)
}

/// [`write`], with the always-on units of the conv and LSTM sites as a
/// shared expert (`_shexp`, `shared`) or as their expert 0 (kept chosen by
/// the router's bias; for a loader that reads shared experts only in the
/// text encoder).
///
/// # Errors
/// As [`write`].
pub fn write_with(src_pth: &Path, group_bin: &Path, out_dir: &Path, shared: bool) -> Result<(), String> {
    let Converted { d, sites, orders, experts } = convert(src_pth, group_bin)?;
    let mut tensors: Vec<Out> = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut meta: Vec<(String, GgufValue)> = vec![
        ("general.architecture".into(), GgufValue::Str("kokoro".into())),
        ("general.name".into(), GgufValue::Str("Kokoro-82M, experts every one on".into())),
        ("convert.layout".into(), GgufValue::U32(1)),
        ("convert.sites".into(), GgufValue::Array(sites.iter().map(|s| GgufValue::Str(s.p.clone())).collect())),
    ];
    for (s, (_, core, widths)) in sites.iter().zip(&orders) {
        // Only the text encoder's feed-forward part has a shared expert in
        // the loader's names; elsewhere the always-on units are expert 0,
        // which the router's bias keeps chosen.
        let text = s.p.starts_with(TEXT);
        let always = !text && !shared && *core > 0;
        let (core, widths): (usize, Vec<usize>) = if text || shared || *core == 0 { (*core, widths.clone()) } else { (0, std::iter::once(*core).chain(widths.iter().copied()).collect()) };
        let units = core + widths.iter().sum::<usize>();
        let mut parts_meta = Vec::new();
        for p in &s.parts {
            let (ss, v) = d.get(&p.src).ok_or_else(|| format!("missing tensor `{}`", p.src))?;
            for (name, from, n) in [(shexp(p.out), 0, core), (p.out.to_string(), core, units - core)] {
                if n == 0 {
                    continue;
                }
                let mut vals = Vec::new();
                let mut sh = Vec::new();
                for &off in &p.offs {
                    let (s2, v2) = take(ss, v, p.axis, off + from, n);
                    sh = s2;
                    vals.extend(v2);
                }
                if p.offs.len() > 1 {
                    sh.insert(0, p.offs.len());
                }
                if p.out.starts_with("snake") {
                    sh = vec![n];
                }
                tensors.push(f32_out(format!("{}.{name}", s.p), &sh, &vals));
            }
            used.insert(p.src.clone());
            let dims = ss.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("x");
            let offs = p.offs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
            parts_meta.push(GgufValue::Str(format!("{}|{}|{}|{offs}|{dims}", p.out, p.src, p.axis)));
        }
        let kp = if text { "kokoro.bert".to_string() } else { s.p.clone() };
        let k = |x: &str| format!("{kp}.{x}");
        if let Some(b) = &s.down_bias {
            let (bs, bv) = d.get(b).ok_or_else(|| format!("missing tensor `{b}`"))?;
            tensors.push(f32_out(format!("{}.ffn_down.bias", s.p), bs, bv));
            used.insert(b.clone());
            meta.push((format!("convert.{}.ffn_down.bias_of", s.p), GgufValue::Str(b.clone())));
        }
        // The router: 0.01 × each expert's mean input row (summed over a conv's taps), near-uniform.
        let up = &s.parts[0];
        let (us, uv) = d.get(&up.src).ok_or("up")?;
        let per = uv.len() / us[0];
        let inp = us[1];
        let taps = per / inp;
        let e = widths.len();
        let mut r = vec![0.0f32; e * inp];
        let mut at = up.offs[s.router_off] + core;
        for (j, &w) in widths.iter().enumerate() {
            for u in at..at + w {
                for c in 0..inp {
                    let row: f32 = uv[u * per + c * taps..u * per + (c + 1) * taps].iter().sum();
                    r[j * inp + c] += 0.01 * row / w as f32;
                }
            }
            at += w;
        }
        tensors.push(f32_out(format!("{}.ffn_gate_inp.weight", s.p), &[e, inp], &r));
        if always {
            let mut b = vec![0.0f32; e];
            b[0] = ALWAYS_BIAS;
            tensors.push(f32_out(format!("{}.ffn_gate_inp.bias", s.p), &[e], &b));
        }
        meta.extend([
            (k("expert_feed_forward_lengths"), GgufValue::Array(widths.iter().map(|&w| GgufValue::U32(w as u32)).collect())),
            (k("expert_count"), GgufValue::U32(e as u32)),
            (k("expert_used_count"), GgufValue::U32(e as u32)),
            (format!("convert.{}.parts", s.p), GgufValue::Array(parts_meta)),
        ]);
        if core > 0 {
            meta.push((k("expert_shared_feed_forward_length"), GgufValue::U32(core as u32)));
        }
        if !text {
            meta.extend([
                (k("rate"), GgufValue::Str(s.rate.into())),
                (k("route_reads"), GgufValue::Str(format!("{}.{}", s.p, up.out))),
                (k("activation"), GgufValue::Str(s.act.into())),
                (k("always_on_expert"), GgufValue::Bool(always)),
            ]);
            meta.extend(s.meta.iter().map(|(n, v)| (k(n), v.clone())));
        }
    }
    // The text encoder's other tensors in a text model's names (as the loader's
    // own importer names them), the rest under the checkpoint's names.
    let mut rest: Vec<&String> = d.keys().filter(|k| !used.contains(*k)).collect();
    rest.sort();
    let mut names = Vec::new();
    for n in rest {
        let (sh, v) = &d[n];
        if n.starts_with(TEXT) {
            let Some(g) = text_name(src_pth, n, sh, v)? else { continue };
            names.push(GgufValue::Str(format!("{g}|{n}")));
            tensors.push(f32_out(g, sh, v));
        } else {
            tensors.push(f32_out(n.clone(), sh, v));
        }
    }
    meta.push(("convert.bert.names".into(), GgufValue::Array(names)));
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    emit(&meta, &tensors, 32, &out_dir.join("model.gguf"))?;
    if let Some(cfg) = src_pth.parent().map(|p| p.join("config.json")).filter(|p| p.is_file()) {
        std::fs::copy(&cfg, out_dir.join("config.json")).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The whole model back from a file [`write`] made, every expert on: each
/// site's always-on and expert parts put back together into the tensors
/// they came from (in the file's unit order), the rest as they are.
///
/// # Errors
/// The file cannot be read or is not voice layout v1.
pub fn dense_from_file(dir: &Path) -> Result<Dict, String> {
    let f = GgufFile::open(&dir.join("model.gguf")).map_err(|e| e.to_string())?;
    let read = |n: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
        let t = f.tensor(n).ok_or_else(|| format!("missing tensor `{n}`"))?;
        Ok((t.dims.iter().rev().map(|&x| x as usize).collect(), f.read_tensor_f32(n).map_err(|e| e.to_string())?))
    };
    if f.get("convert.layout").and_then(GgufValue::as_u64) != Some(1) {
        return Err("not a Kokoro file of voice layout v1".into());
    }
    let sites: Vec<String> = f.get("convert.sites").and_then(GgufValue::as_array).ok_or("no convert.sites")?.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
    let mut d = Dict::new();
    let mut made: HashSet<String> = HashSet::new();
    for p in &sites {
        let kp = if p.starts_with(TEXT) { "kokoro.bert" } else { p.as_str() };
        let g = |k: &str| f.get(&format!("{kp}.{k}"));
        let core = g("expert_shared_feed_forward_length").and_then(GgufValue::as_u64).unwrap_or(0) as usize;
        let routed: usize = g("expert_feed_forward_lengths").and_then(GgufValue::as_array).ok_or("no lengths")?.iter().filter_map(GgufValue::as_u64).sum::<u64>() as usize;
        for spec in f.get(&format!("convert.{p}.parts")).and_then(GgufValue::as_array).ok_or("no parts")? {
            let spec = spec.as_str().ok_or("part")?;
            let q: Vec<&str> = spec.split('|').collect();
            let [out, src, axis, offs, dims] = q[..] else { return Err(format!("{p}: part `{spec}`")) };
            let axis: usize = axis.parse().map_err(|_| "axis")?;
            let offs: Vec<usize> = offs.split(',').map(|x| x.parse().map_err(|_| "offset")).collect::<Result<_, _>>()?;
            let ss: Vec<usize> = dims.split('x').map(|x| x.parse().map_err(|_| "dims")).collect::<Result<_, _>>()?;
            let entry = d.entry(src.to_string()).or_insert_with(|| (ss.clone(), vec![0.0; ss.iter().product()]));
            for (name, from, n) in [(shexp(out), 0, core), (out.to_string(), core, routed)] {
                if n == 0 {
                    continue;
                }
                let full = format!("{p}.{name}");
                let (_, v) = read(&full)?;
                made.insert(full);
                let mut sh = ss.clone();
                sh[axis] = n;
                let each = v.len() / offs.len();
                for (i, &off) in offs.iter().enumerate() {
                    put(&ss, &mut entry.1, axis, off + from, &sh, &v[i * each..(i + 1) * each]);
                }
            }
        }
        made.insert(format!("{p}.ffn_gate_inp.weight"));
        made.insert(format!("{p}.ffn_gate_inp.bias"));
        if let Some(b) = f.get(&format!("convert.{p}.ffn_down.bias_of")).and_then(GgufValue::as_str) {
            let n = format!("{p}.ffn_down.bias");
            d.insert(b.to_string(), read(&n)?);
            made.insert(n);
        }
    }
    // The text encoder's tensors back under the checkpoint's names.
    let back: HashMap<String, String> = f.get("convert.bert.names").and_then(GgufValue::as_array).unwrap_or(&[]).iter().filter_map(|v| v.as_str()?.split_once('|').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
    for t in &f.tensors {
        if !made.contains(&t.name) {
            d.insert(back.get(&t.name).cloned().unwrap_or_else(|| t.name.clone()), read(&t.name)?);
        }
    }
    // The LSTMs' biases were summed into `bias_ih`.
    let ih: Vec<(String, usize)> = d.iter().filter(|(k, _)| k.contains(".bias_ih_l0")).map(|(k, v)| (k.replace(".bias_ih_l0", ".bias_hh_l0"), v.1.len())).collect();
    for (k, n) in ih {
        d.entry(k).or_insert_with(|| (vec![n], vec![0.0; n]));
    }
    Ok(d)
}
