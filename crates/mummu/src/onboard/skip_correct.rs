//! Corrections carried beside the model, one small file per level.
//!
//! A level by itself changes no weights: [`super::skip`] narrows the
//! untouched original to the neurons that stay. But a level may also
//! carry adjusted weights — the neighbours' output weights refitted so
//! the splines still fit, or the kept weights retrained against the
//! whole model's answers. Those adjustments must not be written into
//! the model file: the original stays the original, level 0 stays bit
//! for bit what it was, and every other level is reached from it. So
//! the adjustments live beside it, one file per level, holding only
//! what changed: for each corrected neuron, the delta of its gate
//! column, up column or down row, added to the original's. A neuron
//! with no correction is not in the file, and a level with no
//! corrections needs no file at all.
//!
//! Only kept neurons may be corrected. A delta on a switched-off
//! neuron would never be multiplied — storing it is waste, and
//! accepting it silently would let a file claim a quality it does not
//! deliver — so it is refused when the file is checked against the
//! removal order and again when it is applied. The file also carries
//! a fingerprint of the order it was made for: corrections fitted
//! against one selection of kept neurons are meaningless against
//! another, and a mismatched file is refused rather than applied to
//! the wrong neurons.
//!
//! How large it is, reported plainly: each correction is one neuron's
//! row or column of `f32` deltas — `hidden` values — plus a small
//! header, so a level that corrects every kept neuron's down row of a
//! 1.5B model (28 layers, hidden 1536, a fifth off) is some 28 × 7000
//! × 1536 × 4 bytes ≈ 1.2 GB, which is not small at all; correcting
//! only the neighbours of removed neurons, or only some layers, is
//! what keeps the file small, and [`Corrections::report`] says the
//! actual size so that choice is made with the number in sight.
//! Deltas are stored as `f32` exactly as fitted; rounding them to
//! half precision would halve the file and change the answers, which
//! is a quality decision for whoever fits them, not a storage trick
//! to apply silently here.

use std::path::{Path, PathBuf};

use burn::module::Param;
use burn::tensor::{Tensor, TensorData};

use super::skip::{Order, narrow};
use crate::nn::ExpertWeights;

/// Which of a neuron's three weights a correction adjusts: its gate
/// column, its up column, or its down row. Each is `hidden` long.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Gate,
    Up,
    Down,
}

impl Part {
    fn code(self) -> u32 {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }

    fn from_code(code: u32) -> Result<Self, String> {
        match code {
            0 => Ok(Self::Gate),
            1 => Ok(Self::Up),
            2 => Ok(Self::Down),
            _ => Err(format!("a correction for part {code}")),
        }
    }
}

/// One neuron's adjusted weight, as the delta to add to the original.
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    /// The group (layer's or expert's feed-forward part), in load order.
    pub group: u32,
    pub part: Part,
    /// The neuron, by its place in the group — the original numbering,
    /// not its place among the kept.
    pub neuron: u32,
    /// `hidden` deltas, in the original's order along the row/column.
    pub delta: Vec<f32>,
}

/// Every correction of one level of one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Corrections {
    /// The level these corrections were fitted at, held to `0.0..=1.0`.
    pub level: f32,
    /// Fingerprint of the removal order they were fitted against.
    pub order: u64,
    /// Sorted by group, part, neuron; no neuron corrected twice in a part.
    pub entries: Vec<Correction>,
}

/// A removal order's fingerprint: FNV-1a over its encoded bytes, so a
/// corrections file names the exact selection it belongs to.
#[must_use]
pub fn fingerprint(order: &Order) -> u64 {
    order.encode().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

impl Corrections {
    /// Checked against the order it claims: the fingerprint matches,
    /// every group exists, every corrected neuron is kept at this
    /// level, no part of a neuron is corrected twice, and every delta
    /// is `hidden` long. Entries are sorted, so the file is the same
    /// bytes however they were gathered.
    ///
    /// # Errors
    /// A fingerprint for another order, a group or neuron outside the
    /// order, a switched-off neuron, a duplicate, or a delta of the
    /// wrong length.
    pub fn new(level: f32, order: &Order, hidden: usize, mut entries: Vec<Correction>) -> Result<Self, String> {
        let level = if level.is_nan() { 0.0 } else { level.clamp(0.0, 1.0) };
        entries.sort_by_key(|e| (e.group, e.part, e.neuron));
        for pair in entries.windows(2) {
            if (pair[0].group, pair[0].part, pair[0].neuron) == (pair[1].group, pair[1].part, pair[1].neuron) {
                return Err(format!("group {} neuron {} corrected twice in one part", pair[0].group, pair[0].neuron));
            }
        }
        for entry in &entries {
            let Some(group) = order.groups.get(entry.group as usize) else { return Err(format!("a correction for group {} of {}", entry.group, order.groups.len())) };
            if entry.neuron >= group.width {
                return Err(format!("group {}: a correction for neuron {} of {}", entry.group, entry.neuron, group.width));
            }
            if order.off(entry.group as usize, level).contains(&entry.neuron) {
                return Err(format!("group {} neuron {} is switched off at level {level}: correcting it changes nothing", entry.group, entry.neuron));
            }
            if entry.delta.len() != hidden {
                return Err(format!("group {} neuron {}: a delta of {} values, hidden is {hidden}", entry.group, entry.neuron, entry.delta.len()));
            }
        }
        Ok(Self { level, order: fingerprint(order), entries })
    }

    /// The corrections as bytes, to keep beside the model: a magic, the
    /// level in permille, the order fingerprint, then each entry's
    /// group, part, neuron and `f32` deltas, all little-endian.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bytes());
        out.extend_from_slice(b"MMCR");
        out.extend_from_slice(&((self.level * 1000.0).round() as u32).to_le_bytes());
        out.extend_from_slice(&self.order.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        for entry in &self.entries {
            out.extend_from_slice(&entry.group.to_le_bytes());
            out.extend_from_slice(&entry.part.code().to_le_bytes());
            out.extend_from_slice(&entry.neuron.to_le_bytes());
            out.extend_from_slice(&(entry.delta.len() as u32).to_le_bytes());
            for &d in &entry.delta {
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
        out
    }

    /// How large the file is, before writing it: the encoded length.
    #[must_use]
    pub fn bytes(&self) -> usize {
        20 + self.entries.iter().map(|e| 16 + 4 * e.delta.len()).sum::<usize>()
    }

    /// The size, said plainly: entries, neurons touched, and bytes —
    /// the number the roadmap item asks to report.
    #[must_use]
    pub fn report(&self) -> String {
        let neurons: std::collections::BTreeSet<(u32, u32)> = self.entries.iter().map(|e| (e.group, e.neuron)).collect();
        format!("level {:.3} corrections: {} entries on {} neurons, {} bytes beside the model", self.level, self.entries.len(), neurons.len(), self.bytes())
    }

    /// [`Self::encode`] read back and checked as [`Self::new`] against
    /// the order and hidden width it will be applied to.
    ///
    /// # Errors
    /// Not a corrections file, cut short, for another order, or any
    /// check of [`Self::new`].
    pub fn decode(bytes: &[u8], order: &Order, hidden: usize) -> Result<Self, String> {
        let mut at = 0usize;
        let mut word = |at: &mut usize| -> Result<u32, String> {
            let end = at.checked_add(4).filter(|&e| e <= bytes.len()).ok_or("a corrections file cut short")?;
            let w = u32::from_le_bytes(bytes[*at..end].try_into().expect("four bytes"));
            *at = end;
            Ok(w)
        };
        if bytes.get(..4) != Some(b"MMCR".as_slice()) {
            return Err("not a corrections file".into());
        }
        at = 4;
        let level = mummu_num::f32_from_usize(word(&mut at)? as usize) / 1000.0;
        let (lo, hi) = (u64::from(word(&mut at)?), u64::from(word(&mut at)?));
        if lo | (hi << 32) != fingerprint(order) {
            return Err("corrections fitted against another removal order".into());
        }
        let count = word(&mut at)? as usize;
        let mut entries = Vec::with_capacity(count.min(bytes.len()));
        for _ in 0..count {
            let (group, part, neuron, len) = (word(&mut at)?, Part::from_code(word(&mut at)?)?, word(&mut at)?, word(&mut at)? as usize);
            let mut delta = Vec::with_capacity(len.min(bytes.len()));
            for _ in 0..len {
                delta.push(f32::from_le_bytes(word(&mut at)?.to_le_bytes()));
            }
            entries.push(Correction { group, part, neuron, delta });
        }
        if at != bytes.len() {
            return Err("a corrections file with bytes left over".into());
        }
        Self::new(level, order, hidden, entries)
    }

    /// One group's expert at this level, corrected: the original
    /// narrowed to the kept neurons, with this group's deltas added to
    /// the neurons they name. A group with no corrections is exactly
    /// [`narrow`]'s answer, and level 0 with no corrections is the
    /// original parameters themselves.
    ///
    /// # Errors
    /// As [`narrow`], or the order's group is not this expert's width,
    /// or a delta is not this expert's hidden width.
    pub fn apply(&self, weights: &ExpertWeights, order: &Order, g: usize) -> Result<ExpertWeights, String> {
        let kept = order.kept(g, self.level);
        let narrowed = narrow(weights, &kept)?;
        let mine: Vec<&Correction> = self.entries.iter().filter(|e| e.group as usize == g).collect();
        if mine.is_empty() {
            return Ok(narrowed);
        }
        let hidden = narrowed.gate.val().dims()[0];
        let device = narrowed.gate.val().device();
        let add = |p: &Param<Tensor<2>>, part: Part, rows: bool| -> Result<Param<Tensor<2>>, String> {
            let mut delta = vec![0.0f32; hidden * kept.len()];
            for entry in mine.iter().filter(|e| e.part == part) {
                if entry.delta.len() != hidden {
                    return Err(format!("group {g} neuron {}: a delta of {} values, hidden is {hidden}", entry.neuron, entry.delta.len()));
                }
                // Kept at this level was checked in `new`; a hand-built
                // file that skipped the check is refused here instead.
                let Some(place) = kept.iter().position(|&n| n == entry.neuron) else {
                    return Err(format!("group {g} neuron {} is switched off at level {}: correcting it changes nothing", entry.neuron, self.level));
                };
                for (i, &d) in entry.delta.iter().enumerate() {
                    // Gate/up are [hidden, kept] columns; down is [kept, hidden] rows.
                    delta[if rows { place * hidden + i } else { i * kept.len() + place }] = d;
                }
            }
            let dims = if rows { [kept.len(), hidden] } else { [hidden, kept.len()] };
            Ok(Param::from_tensor(p.val() + Tensor::<2>::from_data(TensorData::new(delta, dims), &device)))
        };
        Ok(ExpertWeights { gate: add(&narrowed.gate, Part::Gate, false)?, up: add(&narrowed.up, Part::Up, false)?, down: add(&narrowed.down, Part::Down, true)?, act: narrowed.act })
    }
}

/// Where a level's corrections sit: beside the model file, named for
/// the level in permille — `model.gguf.level-200.mmcr` at 20% off — so
/// several levels' files can sit next to one unchanged original and
/// none is mistaken for another.
#[must_use]
pub fn path_beside(model: &Path, level: f32) -> PathBuf {
    let permille = (level.clamp(0.0, 1.0) * 1000.0).round() as u32;
    let name = model.file_name().map_or_else(|| "model".to_string(), |n| n.to_string_lossy().into_owned());
    model.with_file_name(format!("{name}.level-{permille}.mmcr"))
}

#[cfg(test)]
mod tests {
    use burn::tensor::Device;

    use super::*;
    use crate::nn::Activation;
    use crate::onboard::skip::Group;

    fn weights(device: &Device) -> ExpertWeights {
        // [hidden 3, neurons 5] gate/up, [5, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((mummu_num::f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, 5]), up: t(2.0, [3, 5]), down: t(4.0, [5, 3]), act: Activation::Silu }
    }

    fn order() -> Order {
        // One group of five; neurons 4 then 1 go first, so level 0.4
        // keeps 0, 2, 3.
        Order::new(vec![Group { width: 5, order: vec![4, 1] }]).expect("order")
    }

    fn entry(part: Part, neuron: u32, delta: Vec<f32>) -> Correction {
        Correction { group: 0, part, neuron, delta }
    }

    #[test]
    fn a_corrected_level_is_the_narrowed_original_plus_its_deltas() {
        let device = Device::flex();
        let (w, o) = (weights(&device), order());
        let c = Corrections::new(0.4, &o, 3, vec![entry(Part::Down, 2, vec![1.0, -0.5, 0.25]), entry(Part::Gate, 0, vec![0.5, 0.5, 0.5])]).expect("corrections");
        let got = c.apply(&w, &o, 0).expect("apply");
        let plain = narrow(&w, &o.kept(0, 0.4)).expect("narrow");
        // Gate column of kept neuron 0 (place 0) raised by 0.5; the
        // other kept columns untouched.
        let (g, p) = (got.gate.val().into_data().to_vec::<f32>().expect("gate"), plain.gate.val().into_data().to_vec::<f32>().expect("plain gate"));
        for (i, (a, b)) in g.iter().zip(&p).enumerate() {
            assert_eq!(a - b, if i % 3 == 0 { 0.5 } else { 0.0 }, "gate value {i}");
        }
        // Down row of kept neuron 2 (place 1) plus its delta; other rows untouched.
        let (d, q) = (got.down.val().into_data().to_vec::<f32>().expect("down"), plain.down.val().into_data().to_vec::<f32>().expect("plain down"));
        for (i, (a, b)) in d.iter().zip(&q).enumerate() {
            assert_eq!(a - b, if (3..6).contains(&i) { [1.0, -0.5, 0.25][i - 3] } else { 0.0 }, "down value {i}");
        }
        // Up had no corrections and is the narrowed original.
        assert_eq!(got.up.val().into_data().to_vec::<f32>().expect("up"), plain.up.val().into_data().to_vec::<f32>().expect("plain up"));
    }

    #[test]
    fn no_corrections_is_the_plain_level_and_level_zero_the_original() {
        let device = Device::flex();
        let (w, o) = (weights(&device), order());
        let c = Corrections::new(0.0, &o, 3, Vec::new()).expect("empty");
        let got = c.apply(&w, &o, 0).expect("apply");
        assert_eq!(got.gate.id, w.gate.id);
        assert_eq!(got.down.id, w.down.id);
        assert_eq!(c.bytes(), c.encode().len());
        assert!(c.report().contains("0 entries on 0 neurons"));
    }

    #[test]
    fn a_switched_off_neuron_cannot_be_corrected() {
        let o = order();
        // Neuron 4 is off at level 0.4.
        assert!(Corrections::new(0.4, &o, 3, vec![entry(Part::Down, 4, vec![0.0; 3])]).is_err());
        // The same correction at level 0, where it is kept, is fine.
        assert!(Corrections::new(0.0, &o, 3, vec![entry(Part::Down, 4, vec![0.0; 3])]).is_ok());
        // Duplicates, wrong lengths and foreign groups are refused too.
        assert!(Corrections::new(0.4, &o, 3, vec![entry(Part::Gate, 0, vec![0.0; 3]), entry(Part::Gate, 0, vec![1.0; 3])]).is_err());
        assert!(Corrections::new(0.4, &o, 3, vec![entry(Part::Gate, 0, vec![0.0; 2])]).is_err());
        assert!(Corrections::new(0.4, &o, 3, vec![Correction { group: 1, ..entry(Part::Gate, 0, vec![0.0; 3]) }]).is_err());
    }

    #[test]
    fn the_file_round_trips_and_names_its_order_and_level() {
        let o = order();
        let c = Corrections::new(0.4, &o, 3, vec![entry(Part::Up, 3, vec![0.125, -2.0, 3.5]), entry(Part::Gate, 0, vec![0.5; 3])]).expect("corrections");
        let bytes = c.encode();
        assert_eq!(bytes.len(), c.bytes());
        assert_eq!(Corrections::decode(&bytes, &o, 3).expect("decode"), c);
        // Another selection refuses the file, as does a cut-short one.
        let other = Order::new(vec![Group { width: 5, order: vec![1, 4] }]).expect("other order");
        assert!(Corrections::decode(&bytes, &other, 3).is_err());
        assert!(Corrections::decode(&bytes[..bytes.len() - 1], &o, 3).is_err());
        assert!(Corrections::decode(b"XXXX", &o, 3).is_err());
        assert_eq!(path_beside(Path::new("/models/qwen/model.gguf"), 0.2), PathBuf::from("/models/qwen/model.gguf.level-200.mmcr"));
        assert_eq!(path_beside(Path::new("model.gguf"), 0.0), PathBuf::from("model.gguf.level-0.mmcr"));
    }
}
