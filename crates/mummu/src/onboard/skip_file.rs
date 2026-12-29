//! Smaller files, one per level, written only on request.
//!
//! [`super::skip_cut`] cuts an expert to a fixed level in memory; this
//! writes that cut for a whole model to a file of its own, beside the
//! original and never over it: [`write_level`] refuses a path that
//! already exists, so the original — and any earlier level — cannot
//! be clobbered by asking again. Nothing calls it at load; a smaller
//! file exists only because someone asked for that level.
//!
//! Neurons are stored in layout order ([`super::skip_down::layout`]:
//! never named first, then named in reverse removal order), one
//! record a neuron — its gate column, up column and down row — so
//! the neurons a higher level keeps are the first records of every
//! group in a lower level's file. The small file is the start of the
//! large one group by group, and [`write_addon`] writes only the
//! records between two levels: [`apply_addon`] merges them back into
//! the lower level's file, raising the quality without re-reading
//! the original. Widths differ per group where the order makes them
//! differ, as the v3 layout already allows.
//!
//! Why a form of its own, checked 2026-12-29: a `.mummu` pack cannot
//! do this — its manifest names per-tensor shapes and its
//! `header.gguf` carries the source's shapes, and its blobs hold
//! every precision of every tensor, so a level is neither a prefix
//! nor smaller in the way asked. A GGUF could hold the widths
//! (tensor dimensions are per tensor, and v3 already stores experts
//! end to end at differing widths, with `expert_feed_forward_lengths`
//! naming them), but other GGUF programs read one
//! `expert_feed_forward_length` for every expert and would refuse or
//! misread differing widths; that acceptance is unverified here, so
//! the level file is Mummu's own and says so in its magic. Writing
//! the cut into a full model file — every non-feed-forward tensor
//! carried over — remains open; this is the feed-forward part, the
//! part that shrinks.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use burn::module::Param;
use burn::tensor::{DType, Device, Tensor, TensorData};

use super::skip::Order;
use super::skip_down::{kept_prefix, layout};
use crate::nn::{Activation, ExpertWeights};

/// What a written level file holds, for the asking to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub path: PathBuf,
    pub bytes: u64,
    /// Neurons stored, over every group.
    pub kept: usize,
    /// Neurons the model had, over every group.
    pub was: usize,
}

fn fingerprint(order: &Order) -> u64 {
    // FNV-1a over the order's own stored form: a level file fitted
    // against another selection is refused, not applied to the wrong
    // neurons (the corrections file's rule, super::skip_correct).
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in order.encode() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn act_tag(act: Activation) -> (u8, f64) {
    match act {
        Activation::Silu => (0, 0.0),
        Activation::Gelu => (1, 0.0),
        Activation::GeluTanh => (2, 0.0),
        Activation::Leaky(slope) => (3, slope),
        Activation::Sigmoid => (4, 0.0),
    }
}

fn act_of(tag: u8, leaky: f64) -> Result<Activation, String> {
    Ok(match tag {
        0 => Activation::Silu,
        1 => Activation::Gelu,
        2 => Activation::GeluTanh,
        3 => Activation::Leaky(leaky),
        4 => Activation::Sigmoid,
        _ => return Err(format!("a level file with activation {tag}")),
    })
}

fn values(p: &Param<Tensor<2>>) -> Result<Vec<f32>, String> {
    if p.val().dtype() != DType::F32 {
        return Err(format!("a level file from {:?} weights has no f32 stored form yet", p.val().dtype()));
    }
    p.val().into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("a weight read back: {e:?}"))
}

/// One group's records for layout places `from..to`: each neuron's
/// gate column, up column and down row, little-endian `f32`.
fn records(weights: &ExpertWeights, places: &[u32]) -> Result<Vec<u8>, String> {
    let (hidden, neurons) = (weights.gate.val().dims()[0], weights.gate.val().dims()[1]);
    let (gate, up, down) = (values(&weights.gate)?, values(&weights.up)?, values(&weights.down)?);
    let mut out = Vec::with_capacity(places.len() * 3 * hidden * 4);
    for &n in places {
        let n = n as usize;
        for h in 0..hidden {
            out.extend_from_slice(&gate[h * neurons + n].to_le_bytes());
        }
        for h in 0..hidden {
            out.extend_from_slice(&up[h * neurons + n].to_le_bytes());
        }
        for h in 0..hidden {
            out.extend_from_slice(&down[n * hidden + h].to_le_bytes());
        }
    }
    Ok(out)
}

fn header(magic: &[u8; 4], level: f32, order: &Order) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(magic);
    out.extend_from_slice(&((level.clamp(0.0, 1.0) * 1000.0).round() as u32).to_le_bytes());
    out.extend_from_slice(&fingerprint(order).to_le_bytes());
    out.extend_from_slice(&(order.groups.len() as u32).to_le_bytes());
    out
}

/// The stored form of `groups` cut to `level`: header, then per
/// group its widths and the kept neurons' records in layout order.
///
/// # Errors
/// A group count that is not the order's, a group whose width is not
/// the expert's, a level keeping no neuron of a group, or a weight
/// not stored as `f32`.
pub fn encode_level(groups: &[ExpertWeights], order: &Order, level: f32) -> Result<Vec<u8>, String> {
    if groups.len() != order.groups.len() {
        return Err(format!("{} experts for {} groups of the order", groups.len(), order.groups.len()));
    }
    let mut out = header(b"MMXF", level, order);
    for (g, weights) in groups.iter().enumerate() {
        let (hidden, neurons) = (weights.gate.val().dims()[0], weights.gate.val().dims()[1]);
        if order.groups[g].width as usize != neurons {
            return Err(format!("group {g} has {} neurons, the expert {neurons}", order.groups[g].width));
        }
        let kept = kept_prefix(order, g, level);
        if kept == 0 {
            return Err(format!("level {level} keeps no neuron of group {g}"));
        }
        for n in [hidden, neurons, kept] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        let (tag, leaky) = act_tag(weights.act);
        out.push(tag);
        out.extend_from_slice(&leaky.to_le_bytes());
        out.extend_from_slice(&records(weights, &layout(order, g)[..kept])?);
    }
    Ok(out)
}

/// Write `groups` cut to `level` at `path`, on request only. The
/// path must not exist: never over the original, never over an
/// earlier level.
///
/// # Errors
/// As [`encode_level`], or the path already exists, or the write
/// fails (a part-written file is removed).
pub fn write_level(path: &Path, groups: &[ExpertWeights], order: &Order, level: f32) -> Result<Written, String> {
    let bytes = encode_level(groups, order, level)?;
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| format!("{}: {e} (a level file is never written over an existing file)", path.display()))?;
    if let Err(e) = file.write_all(&bytes) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(Written {
        path: path.to_path_buf(),
        bytes: bytes.len() as u64,
        kept: (0..groups.len()).map(|g| kept_prefix(order, g, level)).sum(),
        was: order.groups.iter().map(|g| g.width as usize).sum(),
    })
}

/// Where a level of `model` sits beside it: `model.gguf.level-200.mmxl`
/// for 20% off, as the corrections file names its levels.
#[must_use]
pub fn path_beside(model: &Path, level: f32) -> PathBuf {
    let permille = (level.clamp(0.0, 1.0) * 1000.0).round() as u32;
    let mut name = model.file_name().map_or_else(|| "model".into(), |n| n.to_os_string());
    name.push(format!(".level-{permille}.mmxl"));
    model.with_file_name(name)
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn word(&mut self) -> Result<u32, String> {
        let end = self.at.checked_add(4).filter(|&e| e <= self.bytes.len()).ok_or("a level file cut short")?;
        let w = u32::from_le_bytes(self.bytes[self.at..end].try_into().expect("four bytes"));
        self.at = end;
        Ok(w)
    }

    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("a level file cut short")?;
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }
}

fn read_header<'a>(bytes: &'a [u8], magic: &[u8; 4], order: &Order) -> Result<(u32, Reader<'a>), String> {
    if bytes.get(..4) != Some(magic.as_slice()) {
        return Err("not a level file".into());
    }
    let mut r = Reader { bytes, at: 4 };
    let permille = r.word()?;
    let seen = u64::from_le_bytes(r.take(8)?.try_into().expect("eight bytes"));
    if seen != fingerprint(order) {
        return Err("a level file for another removal order".into());
    }
    if r.word()? as usize != order.groups.len() {
        return Err("a level file for another model's groups".into());
    }
    Ok((permille, r))
}

/// A level file read back: one expert a group, at its cut width, in
/// layout order, resident on `device`. The level it was written at
/// comes back with it.
///
/// # Errors
/// Not a level file, another order's, cut short, or bytes left over.
pub fn decode_level(bytes: &[u8], order: &Order, device: &Device) -> Result<(f32, Vec<ExpertWeights>), String> {
    let (permille, mut r) = read_header(bytes, b"MMXF", order)?;
    let mut groups = Vec::with_capacity(order.groups.len());
    for g in 0..order.groups.len() {
        let (hidden, was, kept) = (r.word()? as usize, r.word()? as usize, r.word()? as usize);
        if hidden == 0 || kept == 0 || kept > was || was != order.groups[g].width as usize {
            return Err(format!("a level file group {g} of {kept} of {was} at hidden {hidden}"));
        }
        let tag = r.take(1)?[0];
        let leaky = f64::from_le_bytes(r.take(8)?.try_into().expect("eight bytes"));
        let act = act_of(tag, leaky)?;
        let raw = r.take(kept * 3 * hidden * 4)?;
        let flat: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("four bytes"))).collect();
        let (mut gate, mut up, mut down) = (vec![0.0; hidden * kept], vec![0.0; hidden * kept], vec![0.0; kept * hidden]);
        for n in 0..kept {
            let rec = &flat[n * 3 * hidden..(n + 1) * 3 * hidden];
            for h in 0..hidden {
                gate[h * kept + n] = rec[h];
                up[h * kept + n] = rec[hidden + h];
                down[n * hidden + h] = rec[2 * hidden + h];
            }
        }
        let param = |v: Vec<f32>, dims: [usize; 2]| Param::from_tensor(Tensor::<2>::from_data(TensorData::new(v, dims), device));
        groups.push(ExpertWeights { gate: param(gate, [hidden, kept]), up: param(up, [hidden, kept]), down: param(down, [kept, hidden]), act });
    }
    if r.at != bytes.len() {
        return Err("a level file with bytes left over".into());
    }
    Ok((permille as f32 / 1000.0, groups))
}

/// The add-on between two levels: only the records `lower` keeps
/// that `higher` switched off, per group, so holding the higher
/// level's file plus this raises it to the lower level. `lower`
/// must switch off no more than `higher`.
///
/// # Errors
/// As [`encode_level`], or `lower` above `higher`.
pub fn encode_addon(groups: &[ExpertWeights], order: &Order, higher: f32, lower: f32) -> Result<Vec<u8>, String> {
    if lower > higher {
        return Err(format!("an add-on from level {higher} to the higher level {lower} raises nothing"));
    }
    if groups.len() != order.groups.len() {
        return Err(format!("{} experts for {} groups of the order", groups.len(), order.groups.len()));
    }
    let mut out = header(b"MMXA", lower, order);
    out.extend_from_slice(&((higher.clamp(0.0, 1.0) * 1000.0).round() as u32).to_le_bytes());
    for (g, weights) in groups.iter().enumerate() {
        let (hidden, neurons) = (weights.gate.val().dims()[0], weights.gate.val().dims()[1]);
        if order.groups[g].width as usize != neurons {
            return Err(format!("group {g} has {} neurons, the expert {neurons}", order.groups[g].width));
        }
        let (from, to) = (kept_prefix(order, g, higher), kept_prefix(order, g, lower));
        for n in [hidden, from, to] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.extend_from_slice(&records(weights, &layout(order, g)[from..to])?);
    }
    Ok(out)
}

/// A higher level's file raised by its add-on: the lower level's
/// file, byte for byte what [`encode_level`] writes at that level —
/// the small file really is the start of the large one, group by
/// group, and the add-on is the rest.
///
/// # Errors
/// Either file not of its kind, another order's, or the add-on not
/// for the level the file is at.
pub fn apply_addon(level_bytes: &[u8], addon_bytes: &[u8], order: &Order) -> Result<Vec<u8>, String> {
    let (at, mut r) = read_header(level_bytes, b"MMXF", order)?;
    let (lower, mut a) = read_header(addon_bytes, b"MMXA", order)?;
    let for_level = a.word()?;
    if for_level != at {
        return Err(format!("an add-on for level {for_level} against a file at level {at}"));
    }
    let mut out = header(b"MMXF", lower as f32 / 1000.0, order);
    for g in 0..order.groups.len() {
        let (hidden, was, kept) = (r.word()? as usize, r.word()? as usize, r.word()? as usize);
        let act_bytes = r.take(9)?.to_vec();
        let held = r.take(kept * 3 * hidden * 4)?.to_vec();
        let (a_hidden, from, to) = (a.word()? as usize, a.word()? as usize, a.word()? as usize);
        if a_hidden != hidden || from != kept || to > was {
            return Err(format!("an add-on group {g} of {from}..{to} against a file holding {kept} of {was}"));
        }
        let added = a.take((to - from) * 3 * hidden * 4)?.to_vec();
        for n in [hidden, was, to] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        out.extend_from_slice(&act_bytes);
        out.extend_from_slice(&held);
        out.extend_from_slice(&added);
    }
    if r.at != level_bytes.len() || a.at != addon_bytes.len() {
        return Err("bytes left over".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::skip::Group;
    use super::*;

    fn weights(device: &Device, neurons: usize, seed: f32) -> ExpertWeights {
        let t = |s: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((i as f32 + s) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(seed, [3, neurons]), up: t(seed + 2.0, [3, neurons]), down: t(seed + 4.0, [neurons, 3]), act: Activation::Silu }
    }

    fn order() -> Order {
        Order::new(vec![Group { width: 5, order: vec![3, 0, 4] }, Group { width: 4, order: vec![1] }]).expect("a sound order")
    }

    #[test]
    fn a_level_file_holds_only_the_kept_neurons_and_reads_back() {
        let device = crate::backend::cpu_device();
        let (groups, order) = ([weights(&device, 5, 0.0), weights(&device, 4, 1.0)], order());
        let bytes = encode_level(&groups, &order, 0.4).expect("encodes");
        let (level, back) = decode_level(&bytes, &order, &device).expect("reads back");
        assert_eq!(level, 0.4);
        assert_eq!(back.iter().map(|w| w.gate.val().dims()[1]).collect::<Vec<_>>(), [3, 3], "each group at its own cut width");
        // The read-back expert computes the cut: layout places kept.
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.5, -1.0, 2.0], [1, 3]), &device);
        let want = super::super::skip::narrow(&groups[0], &order.kept(0, 0.4)).expect("narrows").swiglu(x.clone());
        let got = back[0].swiglu(x);
        let (a, b) = (got.into_data().convert::<f32>().try_into_vec::<f32>().expect("read"), want.into_data().convert::<f32>().try_into_vec::<f32>().expect("read"));
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6), "file {a:?} against narrowed {b:?}");
        assert!(decode_level(&bytes[..bytes.len() - 4], &order, &device).is_err(), "cut short");
        let other = Order::new(vec![Group { width: 5, order: vec![0] }, Group { width: 4, order: vec![] }]).expect("sound");
        assert!(decode_level(&bytes, &other, &device).is_err(), "another order's file refused");
    }

    #[test]
    fn the_small_file_plus_its_addon_is_the_large_file() {
        let device = crate::backend::cpu_device();
        let (groups, order) = ([weights(&device, 5, 0.0), weights(&device, 4, 1.0)], order());
        let small = encode_level(&groups, &order, 0.6).expect("small");
        let large = encode_level(&groups, &order, 0.2).expect("large");
        assert!(small.len() < large.len(), "the higher level's file is smaller");
        let addon = encode_addon(&groups, &order, 0.6, 0.2).expect("addon");
        assert_eq!(apply_addon(&small, &addon, &order).expect("raises"), large, "small plus add-on is the large file byte for byte");
        assert!(encode_addon(&groups, &order, 0.2, 0.6).is_err(), "an add-on downward raises nothing");
        assert!(apply_addon(&large, &addon, &order).is_err(), "an add-on against the wrong level refused");
    }

    #[test]
    fn writing_never_goes_over_an_existing_file() {
        let device = crate::backend::cpu_device();
        let (groups, order) = ([weights(&device, 5, 0.0), weights(&device, 4, 1.0)], order());
        let dir = std::env::temp_dir().join(format!("mummu-level-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"the original").expect("original");
        let path = path_beside(&model, 0.2);
        assert_eq!(path.file_name().expect("name"), "model.gguf.level-200.mmxl");
        let written = write_level(&path, &groups, &order, 0.2).expect("writes beside");
        assert_eq!((written.kept, written.was), (7, 9));
        assert_eq!(std::fs::read(&model).expect("original stands"), b"the original", "the original is untouched");
        assert!(write_level(&path, &groups, &order, 0.2).is_err(), "never over an existing level");
        assert!(write_level(&model, &groups, &order, 0.2).is_err(), "never over the original");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
