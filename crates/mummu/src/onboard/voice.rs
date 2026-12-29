//! A voice model's file of experts (layout v1: "File layout for voice-model
//! experts" in the conversion notes): the one file a converted Kokoro is
//! loaded from. There is no other way in: a voice model without experts is
//! refused like any dense model.
//!
//! The file holds, beside one another:
//!
//! - the text encoder (PL-BERT, an ALBERT) under `bert.`, in the names any
//!   text model's GGUF uses (`bert.blk.0.ffn_up_exps.weight`, ...), its keys
//!   under `{arch}.bert.`: [`text`] hands it to the one detector and builder,
//!   which take experts without a gate and one layer run at every depth;
//! - every other tensor under the checkpoint's own name (weight norms
//!   resolved: `<conv>.weight`), and, for each part split into experts (a
//!   *site*, named by its prefix `P`), its expert tensors in place of the
//!   checkpoint's.
//!
//! A site is found by its router, `P.ffn_gate_inp.weight` `[E, in]` (and
//! `.bias`). What else is there says what it is:
//!
//! - `P.lstm_ih_exps.weight` `[4, N, in]`, `P.lstm_hh_exps.weight`
//!   `[4, N, H]`, `P.lstm_exps.bias` `[4, N]`: one direction of an LSTM, `P`
//!   being `<lstm>.forward` or `<lstm>.reverse`;
//! - `P.ffn_up_exps.weight` `[N, in, k]` and `P.ffn_down_exps.weight`
//!   `[out, N, k2]`: a conv pair, the first conv `P` and the one that reads
//!   its channels ([`Pair`]), with what lies between them per channel
//!   (`P.snake_exps.alpha` `[N]`, `P.ada_exps.weight` `[2, N, style]` and
//!   `.bias` `[2, N]`, `P.fill_exps` `[N]`) and the reader's bias
//!   `P.ffn_down.bias` `[out]`;
//! - `P.ffn_up_exps.weight` alone (with `.bias`): a conv whose reader is
//!   split itself or is not a conv (its columns are stored with that reader).
//!
//! Per site, the keys `P.expert_feed_forward_lengths` (the experts' widths,
//! units stored expert after expert with no padding; they add up to `N`),
//! `P.expert_used_count` (default: every expert), `P.rate` (`token`, `frame`
//! or `sample`) and `P.route_reads` (what the router reads), each also
//! accepted under `{arch}.`.
//!
//! [`state_dict`] turns the expert tensors back into the checkpoint's names,
//! units in the file's order: every tensor indexing a site's units is stored
//! in the same order, so with every expert on the network is the original.

use std::collections::HashMap;
use std::sync::Arc;

use burn::tensor::TensorData;

use crate::gguf::{GgufFile, GgufValue};
use crate::pytorch::{Entry, StateDict};

/// Where the text encoder's tensors are, and (under `{arch}.`) its keys.
pub const TEXT: &str = "bert.";

/// How often a site's router chooses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rate {
    /// Once a token (text positions).
    Token,
    /// Once a frame.
    Frame,
    /// Once a sample position (the vocoder's rates).
    Sample,
}

/// A conv pair's second half and what lies between, by the checkpoint's
/// names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pair {
    /// The conv that reads the first one's channels.
    pub second: String,
    /// The style projection whose rows scale and shift each channel.
    pub norm: String,
    /// The snake's slopes, when there is one.
    pub snake: Option<String>,
}

/// What a site is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    /// One direction of a bidirectional LSTM (`lstm`).
    Lstm { lstm: String, reverse: bool },
    /// A conv whose channels its [`Pair::second`] reads.
    Pair(Pair),
    /// A conv on its own.
    Conv,
}

/// A router: `[experts][inputs]` rows and a bias.
#[derive(Debug, Clone)]
pub struct Router {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub inputs: usize,
}

/// A part split into experts.
#[derive(Debug, Clone)]
pub struct Site {
    pub kind: Kind,
    /// Units of each expert, in storage order.
    pub widths: Vec<usize>,
    /// Experts the router picks at each position.
    pub used: usize,
    pub router: Router,
    pub rate: Rate,
    /// The tensor the router reads, as the file names it.
    pub reads: Option<String>,
    /// The value a left-out unit stands at (0 without).
    pub fill: Option<Vec<f32>>,
    /// Positions a choice holds for, the router reading their mean
    /// (`P.chunk_length`, default 1).
    pub chunk: usize,
    /// Units that always run (`P.*_shexp`), before the experts' in unit
    /// order: added plain, never masked.
    pub core: usize,
}

impl Site {
    /// Can the router of site `p` run where the model reads it, on the
    /// site's input of `inputs` values? Its width and what it says it reads
    /// (`P.route_reads`: the site's input, as the up tensor that reads it)
    /// must agree, and an LSTM unit left out has no fill: it gives 0 and
    /// keeps its cell.
    ///
    /// # Errors
    /// Each of those, naming the site.
    pub fn check_reads(&self, p: &str, inputs: usize) -> Result<(), String> {
        if self.router.inputs != inputs {
            return Err(format!("'{p}': its router reads {} values, but the site's input has {inputs}", self.router.inputs));
        }
        let input = match self.kind {
            Kind::Lstm { .. } => "lstm_ih",
            Kind::Pair(_) | Kind::Conv => "ffn_up",
        };
        if let Some(r) = self.reads.as_deref().filter(|r| ![format!("{p}.{input}_exps.weight"), format!("{p}.{input}_shexp.weight")].iter().any(|x| x == r)) {
            return Err(format!("'{p}.route_reads' is '{r}': a router here reads the site's input, '{p}.{input}_exps.weight''s"));
        }
        if matches!(self.kind, Kind::Lstm { .. }) && self.fill.is_some() {
            return Err(format!("'{p}.fill_exps': an LSTM unit left out gives 0 and keeps its cell, it stands at no fill value"));
        }
        Ok(())
    }

    /// Every expert runs at every position.
    #[must_use]
    pub fn all_on(&self) -> bool {
        self.used == self.widths.len()
    }

    /// The units of each expert.
    #[must_use]
    pub fn ranges(&self) -> Vec<std::ops::Range<usize>> {
        let mut at = self.core;
        let experts = self.widths.iter().map(|w| {
            at += w;
            at - w..at
        });
        (self.core > 0).then_some(0..self.core).into_iter().chain(experts).collect()
    }

    /// Units in all.
    #[must_use]
    pub fn units(&self) -> usize {
        self.core + self.widths.iter().sum::<usize>()
    }
}

/// The sites of a voice model's file, by prefix.
pub type Sites = HashMap<String, Site>;

/// The second conv, norm and snake of the pair a conv `first` begins:
/// `AdainResBlk1d`'s `conv1` (read by `conv2` through `norm2`), and a
/// residual stack's `convs1.j` (read by `convs2.j` through `adain2.j` and
/// `alpha2.j`).
fn pair_of(first: &str) -> Option<Pair> {
    if let Some(block) = first.strip_suffix(".conv1") {
        return Some(Pair { second: format!("{block}.conv2"), norm: format!("{block}.norm2.fc"), snake: None });
    }
    let (stack, j) = first.rsplit_once(".convs1.")?;
    j.parse::<usize>().ok()?;
    Some(Pair { second: format!("{stack}.convs2.{j}"), norm: format!("{stack}.adain2.{j}.fc"), snake: Some(format!("{stack}.alpha2.{j}")) })
}

fn key<'a>(f: &'a GgufFile, arch: &str, p: &str, k: &str) -> Option<&'a GgufValue> {
    f.get(&format!("{arch}.{p}.{k}")).or_else(|| f.get(&format!("{p}.{k}")))
}

fn dims(f: &GgufFile, name: &str) -> Option<Vec<usize>> {
    // GGUF lists dims innermost first; the checkpoint's shape is the reverse.
    f.tensor(name).map(|t| t.dims.iter().rev().map(|&d| usize::try_from(d).unwrap_or(usize::MAX)).collect())
}

fn values(f: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    f.read_tensor_f32(name).map_err(|e| format!("'{name}': {e}"))
}

/// The sites of `f`.
///
/// # Errors
/// A site whose tensors or keys are missing, of the wrong shape, or say
/// different things.
pub fn sites(f: &GgufFile) -> Result<Sites, String> {
    let arch = f.architecture().ok_or("the header names no architecture")?;
    let mut out = Sites::new();
    for t in &f.tensors {
        let Some(p) = t.name.strip_suffix(".ffn_gate_inp.weight") else { continue };
        if t.name.starts_with(TEXT) {
            continue;
        }
        let has = |s: &str| f.tensor(&format!("{p}.{s}")).is_some();
        let (kind, units) = if has("lstm_ih_exps.weight") {
            let (lstm, reverse) = match p.rsplit_once('.') {
                Some((l, "forward")) => (l, false),
                Some((l, "reverse")) => (l, true),
                _ => return Err(format!("'{p}': an LSTM's site is '<lstm>.forward' or '<lstm>.reverse'")),
            };
            let d = dims(f, &format!("{p}.lstm_ih_exps.weight")).unwrap_or_default();
            let [4, n, _] = d[..] else { return Err(format!("'{p}.lstm_ih_exps.weight' is {d:?}, not [4, N, in]")) };
            (Kind::Lstm { lstm: lstm.to_string(), reverse }, n)
        } else if has("ffn_up_exps.weight") {
            let d = dims(f, &format!("{p}.ffn_up_exps.weight")).unwrap_or_default();
            let [n, _, _] = d[..] else { return Err(format!("'{p}.ffn_up_exps.weight' is {d:?}, not [N, in, k]")) };
            let kind = if has("ffn_down_exps.weight") {
                Kind::Pair(pair_of(p).ok_or_else(|| format!("'{p}' begins no conv pair this loader knows (a block's conv1, or a stack's convs1.j)"))?)
            } else {
                Kind::Conv
            };
            (kind, n)
        } else {
            return Err(format!("'{p}' has a router but no experts: neither ffn_up_exps nor lstm_ih_exps"));
        };
        let k = |s| key(f, arch, p, s);
        // The units that always run: the up tensor's `_shexp`, along its
        // unit axis.
        let core = match &kind {
            Kind::Lstm { .. } => dims(f, &format!("{p}.lstm_ih_shexp.weight")).map(|d| d.get(1).copied().unwrap_or(0)),
            Kind::Pair(_) | Kind::Conv => dims(f, &format!("{p}.ffn_up_shexp.weight")).map(|d| d.first().copied().unwrap_or(0)),
        }
        .unwrap_or(0);
        if let Some(said) = k("expert_shared_feed_forward_length").and_then(GgufValue::as_i64) {
            if usize::try_from(said).ok() != Some(core) {
                return Err(format!("'{p}.expert_shared_feed_forward_length' says {said}, its units that always run are {core}"));
            }
        }
        let widths: Vec<usize> = k("expert_feed_forward_lengths")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| format!("'{p}' says nothing of its experts' widths ({p}.expert_feed_forward_lengths)"))?
            .iter()
            .map(|v| v.as_i64().and_then(|v| usize::try_from(v).ok()).filter(|&v| v > 0))
            .collect::<Option<_>>()
            .ok_or_else(|| format!("'{p}.expert_feed_forward_lengths': widths are whole numbers above 0"))?;
        if widths.iter().sum::<usize>() != units {
            return Err(format!("'{p}': widths {widths:?} add up to {}, not its {units} units", widths.iter().sum::<usize>()));
        }
        let e = widths.len();
        let rd = dims(f, &t.name).unwrap_or_default();
        let [rows, inputs] = rd[..] else { return Err(format!("'{p}.ffn_gate_inp.weight' is {rd:?}, not [E, in]")) };
        if rows != e {
            return Err(format!("'{p}': a router of {rows} rows for {e} experts"));
        }
        let bias = if has("ffn_gate_inp.bias") { Some(values(f, &format!("{p}.ffn_gate_inp.bias"))?) } else { None };
        if bias.as_ref().is_some_and(|b| b.len() != e) {
            return Err(format!("'{p}.ffn_gate_inp.bias' is not one a expert"));
        }
        let router = Router { weight: values(f, &t.name)?, bias, inputs };
        let used = match k("expert_used_count") {
            Some(v) => v.as_i64().and_then(|v| usize::try_from(v).ok()).filter(|&u| (1..=e).contains(&u)).ok_or_else(|| format!("'{p}.expert_used_count' is not 1 to {e}"))?,
            None => e,
        };
        let rate = match k("rate").and_then(GgufValue::as_str) {
            Some("token") => Rate::Token,
            Some("frame") => Rate::Frame,
            Some("sample") => Rate::Sample,
            Some(r) => return Err(format!("'{p}.rate' is '{r}': token, frame or sample")),
            None => return Err(format!("'{p}' does not say how often its router chooses ({p}.rate)")),
        };
        let reads = k("route_reads").and_then(GgufValue::as_str).map(str::to_string);
        let fill = if has("fill_exps") { Some(values(f, &format!("{p}.fill_exps"))?) } else { None };
        if fill.as_ref().is_some_and(|v| v.len() != units) {
            return Err(format!("'{p}.fill_exps' is not one an expert's unit ({units})"));
        }
        let chunk = match k("chunk_length") {
            Some(v) => v.as_i64().and_then(|v| usize::try_from(v).ok()).filter(|&c| c > 0).ok_or_else(|| format!("'{p}.chunk_length' is not a whole number above 0"))?,
            None => 1,
        };
        // Every expert on is fine; a router that cannot choose is not.
        super::mixture::check_scores(&super::mixture::named(f), &format!("'{p}'"), &router.weight, router.bias.as_deref(), e, used)?;
        out.insert(p.to_string(), Site { kind, widths, used, router, rate, reads, fill, chunk, core });
    }
    Ok(out)
}

/// The text encoder's own header: its tensors without [`TEXT`], its keys
/// (`{arch}.bert.*`) under its architecture's names, and what `defaults`
/// says where the file does not.
///
/// # Errors
/// `f` holds no text encoder.
pub fn text(f: &GgufFile, arch: &str, defaults: &[(&str, u64)]) -> Result<GgufFile, String> {
    let own = f.architecture().ok_or("the header names no architecture")?;
    let under = format!("{own}.{TEXT}");
    let mut metadata = vec![("general.architecture".to_string(), GgufValue::Str(arch.into()))];
    metadata.extend(f.metadata.iter().filter_map(|(k, v)| k.strip_prefix(&under).map(|k| (format!("{arch}.{k}"), v.clone()))));
    for (k, v) in defaults {
        let k = format!("{arch}.{k}");
        if !metadata.iter().any(|(m, _)| *m == k) {
            metadata.push((k, GgufValue::U64(*v)));
        }
    }
    let out = super::parts::with_tensors(f, metadata, TEXT);
    if out.tensors.is_empty() {
        return Err(format!("no text encoder: no tensor is named '{TEXT}…'"));
    }
    Ok(out)
}

/// An entry of `shape` read from `f`'s tensor `from`.
fn entry(f: &Arc<GgufFile>, name: String, from: &str, shape: Vec<usize>) -> Result<Entry, String> {
    let have: usize = dims(f, from).ok_or_else(|| format!("missing tensor '{from}'"))?.iter().product();
    if have != shape.iter().product::<usize>() {
        return Err(format!("'{from}' has {have} values, not {shape:?}"));
    }
    let (f, from) = (Arc::clone(f), from.to_string());
    let s = shape.clone();
    Ok(Entry {
        name,
        shape,
        dtype: Some(crate::gguf::GgmlType::F32),
        data: Arc::new(move || Ok(TensorData::new(values(&f, &from)?, s.clone()))),
    })
}

/// `f`'s tensors `parts` (their names and shapes) put one after another
/// along `axis`, read as `name` of `shape`.
fn joined(f: &Arc<GgufFile>, name: String, parts: Vec<(String, Vec<usize>)>, axis: usize, shape: Vec<usize>) -> Result<Entry, String> {
    if parts.len() == 1 {
        return entry(f, name, &parts[0].0, shape);
    }
    let first = &parts[0].1;
    if parts.iter().any(|(_, d)| d.len() != first.len() || d.iter().enumerate().any(|(i, &x)| i != axis && x != first[i])) {
        return Err(format!("{:?} do not join along axis {axis}", parts.iter().map(|(n, d)| format!("{n} {d:?}")).collect::<Vec<_>>()));
    }
    let total: usize = parts.iter().map(|(_, d)| d.iter().product::<usize>()).sum();
    if total != shape.iter().product::<usize>() {
        return Err(format!("'{name}': {total} values, not {shape:?}"));
    }
    let outer: usize = first[..axis].iter().product();
    let (f, s) = (Arc::clone(f), shape.clone());
    Ok(Entry {
        name,
        shape,
        dtype: Some(crate::gguf::GgmlType::F32),
        data: Arc::new(move || {
            let read = parts.iter().map(|(n, d)| Ok((values(&f, n)?, d.iter().product::<usize>() / outer))).collect::<Result<Vec<_>, String>>()?;
            let mut v = Vec::with_capacity(s.iter().product());
            for o in 0..outer {
                for (x, run) in &read {
                    v.extend_from_slice(&x[o * run..(o + 1) * run]);
                }
            }
            Ok(TensorData::new(v, s.clone()))
        }),
    })
}

/// Zeros of `shape`, named `name`.
fn zeros(name: String, shape: Vec<usize>) -> Entry {
    let s = shape.clone();
    Entry { name, shape, dtype: Some(crate::gguf::GgmlType::F32), data: Arc::new(move || Ok(TensorData::new(vec![0f32; s.iter().product()], s.clone()))) }
}

/// Parts of Kokoro kept whole, by role, whatever their width: the output
/// heads, whose outputs are read directly as values (`F0_proj`, `N_proj`:
/// the pitch and energy curves; the generator's `conv_post`: spectrum and
/// phase), and `F0_conv` / `N_conv` while they are one channel in and one
/// out (a single unit cannot make two experts).
pub const WHOLE: [&str; 5] = ["predictor.F0_proj", "predictor.N_proj", "decoder.generator.conv_post", "decoder.F0_conv", "decoder.N_conv"];

/// Is every part of Kokoro with units of its own split into experts?
/// `tensors`: the checkpoint's names and shapes ([`state_dict`]'s). Those
/// parts, by role: each LSTM direction, the first conv of every conv pair
/// (a styled block's `conv1`, a residual stack's `convs1.j`), each conv of
/// the text encoder and `decoder.asr_res.0`; `F0_conv` / `N_conv` too if
/// they have more than one channel. Convs whose channels are a residual
/// stream (a pair's second, shortcuts, `ups`, `noise_convs`, `pool`) have no
/// units of their own. The text encoder's feed-forward part is the text
/// builder's to check.
///
/// # Errors
/// A part without a router, named, with how many units it has.
pub fn check_split<'a>(tensors: impl IntoIterator<Item = (&'a str, &'a [usize])>, sites: &Sites) -> Result<(), String> {
    let tensors: Vec<(&str, &[usize])> = tensors.into_iter().collect();
    let has = |n: &str| tensors.iter().any(|(t, _)| *t == n);
    let mut need: Vec<(String, usize)> = Vec::new();
    for &(name, shape) in &tensors {
        let rows = shape.first().copied().unwrap_or(0);
        let mut want = |p: String, units: usize| need.push((p, units));
        if let Some(l) = name.strip_suffix(".weight_ih_l0") {
            want(format!("{l}.forward"), rows / 4);
        } else if let Some(l) = name.strip_suffix(".weight_ih_l0_reverse") {
            want(format!("{l}.reverse"), rows / 4);
        } else if let Some(b) = name.strip_suffix(".conv1.weight").filter(|b| has(&format!("{b}.norm2.fc.weight"))) {
            want(format!("{b}.conv1"), rows);
        } else if let Some(c) = name.strip_suffix(".weight").filter(|c| c.rsplit_once('.').is_some_and(|(s, j)| s.ends_with(".convs1") && j.parse::<usize>().is_ok())) {
            want(c.to_string(), rows);
        } else if let Some(c) = name.strip_suffix(".0.weight").filter(|c| c.strip_prefix("text_encoder.cnn.").is_some_and(|i| i.parse::<usize>().is_ok())) {
            want(format!("{c}.0"), rows);
        } else if name == "decoder.asr_res.0.weight" {
            want("decoder.asr_res.0".into(), rows);
        } else if let Some(c) = name.strip_suffix(".weight").filter(|c| ["decoder.F0_conv", "decoder.N_conv"].contains(c)) {
            if shape.get(..2) != Some(&[1, 1][..]) {
                want(c.to_string(), rows);
            }
        }
    }
    let mut missing: Vec<&(String, usize)> = need.iter().filter(|(p, _)| !sites.contains_key(p)).collect();
    missing.sort();
    let Some((p, units)) = missing.first() else { return Ok(()) };
    let more = match missing.len() - 1 {
        0 => String::new(),
        n => format!(" ({n} more without one: {})", missing[1..].iter().take(4).map(|(p, _)| format!("'{p}'")).collect::<Vec<_>>().join(", ")),
    };
    Err(format!(
        "'{p}' ({units} units) has no router{more}: every part of a voice model with units of its own must be split into experts; \
         only the output heads (F0_proj, N_proj, conv_post) and a one-channel F0_conv / N_conv are kept whole"
    ))
}

/// Every tensor of `f` but the text encoder's and the routers, under the
/// checkpoint's names: a site's expert tensors as the tensors they stand
/// for, the rest as they are.
///
/// # Errors
/// A tensor of a site of another shape than its site says, or one name
/// given twice.
pub fn state_dict(f: &Arc<GgufFile>, sites: &Sites) -> Result<StateDict, String> {
    let mut out: Vec<Entry> = Vec::new();
    let mut taken = std::collections::HashSet::new();
    for (p, s) in sites {
        let n = s.units();
        let mut take = |suffix: &str| {
            let name = format!("{p}.{suffix}");
            let d = dims(f, &name);
            if d.is_some() {
                taken.insert(name.clone());
            }
            d.map(|d| (name, d))
        };
        for r in ["ffn_gate_inp.weight", "ffn_gate_inp.bias", "fill_exps"] {
            take(r);
        }
        // An expert tensor with the units that always run before it, if
        // any (`_shexp`), joined along the unit axis `axis`: names and the
        // joined shape.
        let mut both = |exps: &str, axis: usize| -> Option<(Vec<(String, Vec<usize>)>, Vec<usize>)> {
            let (name, d) = take(exps)?;
            let mut parts = vec![(name, d.clone())];
            let mut shape = d;
            if let Some((core, dc)) = exps.contains("_exps").then(|| take(&exps.replacen("_exps", "_shexp", 1))).flatten() {
                shape[axis] += dc.get(axis).copied().unwrap_or(0);
                parts.insert(0, (core, dc));
            }
            Some((parts, shape))
        };
        match &s.kind {
            Kind::Lstm { lstm, reverse } => {
                let sfx = if *reverse { "_reverse" } else { "" };
                let (ih, dih) = both("lstm_ih_exps.weight", 1).ok_or_else(|| format!("missing '{p}.lstm_ih_exps.weight'"))?;
                let (hh, dhh) = both("lstm_hh_exps.weight", 1).ok_or_else(|| format!("missing '{p}.lstm_hh_exps.weight'"))?;
                let (b, db) = both("lstm_exps.bias", 1).ok_or_else(|| format!("missing '{p}.lstm_exps.bias'"))?;
                if dhh != [4, n, n] || db != [4, n] || dih.len() != 3 || dih[1] != n {
                    return Err(format!("'{p}': {dih:?}, {dhh:?} and {db:?} beside {n} units, not [4, N, in], [4, N, N] and [4, N]"));
                }
                out.push(joined(f, format!("{lstm}.weight_ih_l0{sfx}"), ih, 1, vec![4 * n, dih[2]])?);
                out.push(joined(f, format!("{lstm}.weight_hh_l0{sfx}"), hh, 1, vec![4 * n, n])?);
                out.push(joined(f, format!("{lstm}.bias_ih_l0{sfx}"), b, 1, vec![4 * n])?);
                out.push(zeros(format!("{lstm}.bias_hh_l0{sfx}"), vec![4 * n]));
            }
            Kind::Pair(_) | Kind::Conv => {
                let (up, d) = both("ffn_up_exps.weight", 0).ok_or_else(|| format!("missing '{p}.ffn_up_exps.weight'"))?;
                if d.first() != Some(&n) {
                    return Err(format!("'{p}.ffn_up_exps.weight' with its units that always run is {d:?}, not [{n}, in, k]"));
                }
                out.push(joined(f, format!("{p}.weight"), up, 0, d)?);
                if let Some((b, d)) = both("ffn_up_exps.bias", 0) {
                    out.push(joined(f, format!("{p}.bias"), b, 0, d)?);
                }
                if let Kind::Pair(pair) = &s.kind {
                    let (down, d) = both("ffn_down_exps.weight", 1).ok_or_else(|| format!("missing '{p}.ffn_down_exps.weight'"))?;
                    if d.len() != 3 || d[1] != n {
                        return Err(format!("'{p}.ffn_down_exps.weight' is {d:?}, not [out, {n}, k]"));
                    }
                    out.push(joined(f, format!("{}.weight", pair.second), down, 1, d)?);
                    if let Some((b, d)) = both("ffn_down.bias", 0) {
                        out.push(joined(f, format!("{}.bias", pair.second), b, 0, d)?);
                    }
                    let (ada, d) = both("ada_exps.weight", 1).ok_or_else(|| format!("missing '{p}.ada_exps.weight'"))?;
                    let [2, m, style] = d[..] else { return Err(format!("'{p}.ada_exps.weight' is {d:?}, not [2, N, style]")) };
                    if m != n {
                        return Err(format!("'{p}.ada_exps.weight' is {d:?} beside {n} units"));
                    }
                    out.push(joined(f, format!("{}.weight", pair.norm), ada, 1, vec![2 * n, style])?);
                    let (ab, _) = both("ada_exps.bias", 1).ok_or_else(|| format!("missing '{p}.ada_exps.bias'"))?;
                    out.push(joined(f, format!("{}.bias", pair.norm), ab, 1, vec![2 * n])?);
                    match (&pair.snake, both("snake_exps.alpha", 0)) {
                        (Some(to), Some((a, _))) => out.push(joined(f, to.clone(), a, 0, vec![1, n, 1])?),
                        (None, None) => {}
                        (Some(_), None) => return Err(format!("missing '{p}.snake_exps.alpha'")),
                        (None, Some(_)) => return Err(format!("'{p}' has snake slopes, but no snake between its convs")),
                    }
                }
            }
        }
    }
    for t in &f.tensors {
        if t.name.starts_with(TEXT) || taken.contains(&t.name) {
            continue;
        }
        if t.name.contains("_exps.") || t.name.contains("_shexp.") || t.name.contains(".ffn_gate_inp.") || t.name.ends_with(".ffn_down.bias") {
            return Err(format!("'{}' belongs to no site (a site is found by its router, '<site>.ffn_gate_inp.weight')", t.name));
        }
        let shape = dims(f, &t.name).unwrap_or_default();
        out.push(entry(f, t.name.clone(), &t.name, shape)?);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    if let Some(w) = out.windows(2).find(|w| w[0].name == w[1].name) {
        return Err(format!("'{}' is there twice: as a site's experts and under its own name", w[0].name));
    }
    Ok(StateDict { tensors: out })
}

/// A site's router at run time: which units run at each position.
#[derive(Debug)]
pub struct Gate {
    router: Router,
    used: usize,
    /// The expert each unit belongs to (`None`: it always runs).
    expert_of: Vec<Option<usize>>,
    fill: Option<Vec<f32>>,
    chunk: usize,
}

impl Gate {
    /// The router of `site`, or `None` when every expert always runs.
    #[must_use]
    pub fn of(site: &Site) -> Option<std::sync::Arc<Self>> {
        if site.all_on() {
            return None;
        }
        let experts = site.widths.iter().enumerate().flat_map(|(e, &w)| std::iter::repeat_n(Some(e), w));
        let expert_of = std::iter::repeat_n(None, site.core).chain(experts).collect();
        // A fill for each expert's unit; the units that always run never stand at one.
        let fill = site.fill.as_ref().map(|v| std::iter::repeat_n(0.0, site.core).chain(v.iter().copied()).collect());
        Some(std::sync::Arc::new(Self { router: site.router.clone(), used: site.used, expert_of, fill, chunk: site.chunk }))
    }

    /// Units it chooses among.
    #[must_use]
    pub fn units(&self) -> usize {
        self.expert_of.len()
    }

    /// Inputs its router reads.
    #[must_use]
    pub const fn inputs(&self) -> usize {
        self.router.inputs
    }

    /// For each of `positions` rows of `x` (`[positions][inputs]`), which
    /// units run: `[positions][units]`, 1 or 0. A chunk of positions shares
    /// the choice its mean input makes; the `used` experts of the highest
    /// scores run (ties to the lower expert).
    ///
    /// # Panics
    /// `x` is not `positions` rows of the router's inputs.
    #[must_use]
    pub fn choose(&self, x: &[f32], positions: usize) -> Vec<f32> {
        let (n, e, u) = (self.router.inputs, self.router.weight.len() / self.router.inputs.max(1), self.units());
        assert_eq!(x.len(), positions * n, "router input");
        let mut out = vec![0f32; positions * u];
        let mut mean = vec![0f32; n];
        for start in (0..positions).step_by(self.chunk) {
            let end = (start + self.chunk).min(positions);
            mean.iter_mut().for_each(|m| *m = 0.0);
            for row in x[start * n..end * n].chunks_exact(n) {
                mean.iter_mut().zip(row).for_each(|(m, v)| *m += v);
            }
            #[allow(clippy::cast_precision_loss)]
            let k = 1.0 / (end - start) as f32;
            let mut scores: Vec<(f32, usize)> = (0..e)
                .map(|j| {
                    let w = &self.router.weight[j * n..(j + 1) * n];
                    let dot: f32 = w.iter().zip(&mean).map(|(a, b)| a * b).sum::<f32>() * k;
                    (dot + self.router.bias.as_ref().map_or(0.0, |b| b[j]), j)
                })
                .collect();
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut on = vec![false; e];
            scores.iter().take(self.used).for_each(|&(_, j)| on[j] = true);
            for row in out[start * u..end * u].chunks_exact_mut(u) {
                for (o, ex) in row.iter_mut().zip(&self.expert_of) {
                    *o = f32::from(u8::from(ex.is_none_or(|e| on[e])));
                }
            }
        }
        out
    }

    /// [`Self::choose`] for a channels-first `x` `[1, inputs, T]`, as a
    /// channels-first mask `[1, units, T]` on `x`'s device and float type.
    #[must_use]
    pub fn mask(&self, x: &burn::tensor::Tensor<3>) -> burn::tensor::Tensor<3> {
        let [_, c, t] = x.dims();
        let host = x.clone().swap_dims(1, 2).into_data().convert::<f32>().try_into_vec::<f32>().expect("router input");
        let m = self.choose(&host, t);
        let m = burn::tensor::Tensor::<3>::from_data(TensorData::new(m, [1, t, self.units()]), (&x.device(), x.dtype()));
        debug_assert_eq!(c, self.inputs());
        m.swap_dims(1, 2)
    }

    /// `y` (`[1, units, T]`) where its units ran, their fill value (or 0)
    /// where they did not.
    #[must_use]
    pub fn off(&self, y: burn::tensor::Tensor<3>, mask: &burn::tensor::Tensor<3>) -> burn::tensor::Tensor<3> {
        let y = y * mask.clone();
        match &self.fill {
            None => y,
            Some(f) => {
                let fill = burn::tensor::Tensor::<1>::from_data(TensorData::new(f.clone(), [f.len()]), (&y.device(), y.dtype())).reshape([1, f.len(), 1]);
                y + (mask.clone().neg().add_scalar(1.0)) * fill
            }
        }
    }
}

/// `AdaIN1d` over the frames where each channel ran: instance norm whose
/// mean and variance (biased, eps 1e-5) count only `mask`'s frames, then
/// `(1 + gamma) * x + beta`. `x`, `mask`: `[1, C, T]`; `s`: style `[1, S]`.
#[must_use]
pub fn masked_adain(fc: &super::layers::MoeLayer<burn::nn::Linear>, x: burn::tensor::Tensor<3>, s: burn::tensor::Tensor<2>, mask: &burn::tensor::Tensor<3>) -> burn::tensor::Tensor<3> {
    let h = fc.fwd2(s);
    let c = h.dims()[1] / 2;
    let (g, b) = (h.clone().narrow(1, 0, c).reshape([1, c, 1]), h.narrow(1, c, c).reshape([1, c, 1]));
    let n = mask.clone().sum_dim(2).clamp_min(1.0);
    let mean = (x.clone() * mask.clone()).sum_dim(2) / n.clone();
    let d = x.clone() - mean.clone();
    let var = (d.clone() * d * mask.clone()).sum_dim(2) / n;
    let scale = g.add_scalar(1.0) / var.add_scalar(1e-5).sqrt();
    (x - mean) * scale + b
}

/// A bidirectional LSTM whose directions' units a file's routers may leave
/// out (`gates`, per direction; `None`: every unit runs). The router reads
/// the layer's input at each step, so every step is chosen at once; a unit
/// left out at a step outputs 0 there and holds its cell state (state
/// starts at 0). `x`: `[1, T, in]` → `[1, T, 2H]`.
///
/// # Panics
/// A gate of another width than the layer's directions.
#[must_use]
pub fn gated_lstm(l: &crate::nn::lstm::BiLstm, x: burn::tensor::Tensor<3>, gates: &[Option<std::sync::Arc<Gate>>; 2]) -> burn::tensor::Tensor<3> {
    let [_, t, inp] = x.dims();
    let (device, dtype) = (x.device(), x.dtype());
    let (wih, b, whh, hh) = l.parts();
    let h4 = 4 * hh;
    let x2 = x.reshape([t, inp]);
    let host = |y: burn::tensor::Tensor<2>| y.into_data().convert::<f32>().try_into_vec::<f32>().expect("lstm readback");
    let xs = host(x2.clone());
    let dir = |d: usize| -> Vec<f32> {
        let Some(gate) = &gates[d] else { return l.dir_from(x2.clone(), d, None).0 };
        assert_eq!(gate.units(), hh, "a gate of {} units for directions of {hh}", gate.units());
        let mask = gate.choose(&xs, t);
        let xw = host(crate::nn::product(x2.clone(), wih.clone().narrow(1, d * h4, h4)) + b.clone().narrow(0, d * h4, h4).unsqueeze::<2>());
        let w = &whh[d * hh * h4..(d + 1) * hh * h4];
        let (mut h, mut c, mut g) = (vec![0f32; hh], vec![0f32; hh], vec![0f32; h4]);
        let mut out = vec![0f32; t * hh];
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        for k in 0..t {
            let s = if d == 0 { k } else { t - 1 - k };
            g.copy_from_slice(&xw[s * h4..(s + 1) * h4]);
            for (j, &hj) in h.iter().enumerate() {
                if hj != 0.0 {
                    g.iter_mut().zip(&w[j * h4..(j + 1) * h4]).for_each(|(g, w)| *g += hj * w);
                }
            }
            let m = &mask[s * hh..(s + 1) * hh];
            for j in 0..hh {
                if m[j] > 0.0 {
                    c[j] = sig(g[hh + j]) * c[j] + sig(g[j]) * g[2 * hh + j].tanh();
                    h[j] = sig(g[3 * hh + j]) * c[j].tanh();
                } else {
                    h[j] = 0.0;
                }
            }
            out[s * hh..(s + 1) * hh].copy_from_slice(&h);
        }
        out
    };
    let (f, r) = rayon::join(|| dir(0), || dir(1));
    let mut y = vec![0f32; t * 2 * hh];
    for s in 0..t {
        y[s * 2 * hh..s * 2 * hh + hh].copy_from_slice(&f[s * hh..(s + 1) * hh]);
        y[s * 2 * hh + hh..(s + 1) * 2 * hh].copy_from_slice(&r[s * hh..(s + 1) * hh]);
    }
    burn::tensor::Tensor::<3>::from_data(TensorData::new(y, [1, t, 2 * hh]), (&device, dtype))
}
