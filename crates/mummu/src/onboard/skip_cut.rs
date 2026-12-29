//! Really smaller layers for a fixed level: the stored weights cut to
//! the neurons that stay, instead of skipping the rest at run time.
//!
//! [`super::skip`] keeps the original whole and narrows it to a level;
//! [`super::skip_down`] reorders the neurons so a level is a prefix.
//! Both still hold every neuron, which is right while the level may
//! change. When it will not — a smaller file, a phone with no room —
//! the switched-off neurons should not be stored at all. A
//! [`CutExpert`] is that form: gate, up and down holding only the kept
//! neurons, in layout order, so a higher level's cut is a prefix of a
//! lower one's, and experts cut from one order at one level have
//! different widths where their groups do — which the v3 layout
//! already allows, experts end to end at their true widths. It needs
//! neither the original nor the order to run, and [`CutExpert::encode`]
//! is its stored form: only the kept neurons' values, nothing else.
//! Writing that form into a smaller model file is a later item; this
//! is the cut itself, proved against the skipped version.
//!
//! Native k-quant weights cut where they are exact ([`cut_native`]):
//! gate and up rows are whole blocks, so their cut is smaller stored
//! bytes outright; down is exact only in whole original blocks, as in
//! [`super::skip_down`], and refuses by name otherwise — a
//! re-quantized down weight is a judged choice, not a silent cut.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Device, Tensor, TensorData};

use super::skip::Order;
use super::skip_down::{down_prefix, kept_prefix, layout, prefix, reorder, reorder_rows};
use crate::nn::kquant::KQuantWeight;
use crate::nn::{Activation, ExpertExec, ExpertWeights};

fn tensor_bytes(weights: &ExpertWeights) -> u64 {
    [&weights.gate, &weights.up, &weights.down].iter().map(|p| (p.val().dims().iter().product::<usize>() * p.val().dtype().size()) as u64).sum()
}

/// An expert cut to a fixed level: only the neurons that stay are
/// stored, in layout order. Runs by itself in the pool, at its cut
/// width; the original and the order are not kept.
pub struct CutExpert {
    weights: ExpertWeights,
    was: usize,
    was_bytes: u64,
    device: Device,
    tier: crate::tier::Tier,
}

impl CutExpert {
    /// `weights` cut to `level` of group `g` of `order`, resident on
    /// `device`. Level 0 keeps the original parameters themselves.
    /// Any other level computes what the skipped version
    /// ([`super::skip::Skipped`]) computes, from stored weights that
    /// hold no switched-off neuron.
    ///
    /// # Errors
    /// The order's group is not this expert's width, the level keeps
    /// no neuron, or a weight is in a form whose blocks are shared
    /// between neurons (native k-quant cuts by [`cut_native`]).
    pub fn cut(weights: &ExpertWeights, order: &Order, g: usize, level: f32, device: Device, tier: crate::tier::Tier) -> Result<Self, String> {
        let neurons = weights.gate.val().dims()[1];
        if order.groups[g].width as usize != neurons {
            return Err(format!("group {g} has {} neurons, the expert {neurons}", order.groups[g].width));
        }
        let was_bytes = tensor_bytes(weights);
        let weights = if order.off_count(g, level) == 0 {
            weights.clone()
        } else {
            prefix(&reorder(weights, &layout(order, g))?, kept_prefix(order, g, level))?
        };
        Ok(Self { weights, was: neurons, was_bytes, device, tier })
    }

    /// The cut weights it runs: gate and up `[hidden, width]`, down
    /// `[width, hidden]`.
    #[must_use]
    pub const fn weights(&self) -> &ExpertWeights {
        &self.weights
    }

    /// Neurons stored: the cut width.
    #[must_use]
    pub fn width(&self) -> usize {
        self.weights.gate.val().dims()[1]
    }

    /// Neurons the expert had before the cut.
    #[must_use]
    pub const fn was(&self) -> usize {
        self.was
    }

    /// Bytes the cut weights hold. The switched-off neurons are not
    /// in them, at any level.
    #[must_use]
    pub fn stored_bytes(&self) -> u64 {
        tensor_bytes(&self.weights)
    }

    /// Bytes the cut saved against the whole expert.
    #[must_use]
    pub fn saved_bytes(&self) -> u64 {
        self.was_bytes.saturating_sub(self.stored_bytes())
    }

    /// The stored form: a magic, the hidden width, the cut width and
    /// the width before the cut, the activation, then gate, up and
    /// down values little-endian `f32`, in layout order. Only the
    /// kept neurons are in it, so its size is the cut's size.
    ///
    /// # Errors
    /// A weight not stored as `f32`: widening it here would grow the
    /// stored form past the cut, so that form is refused by name.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        for p in [&self.weights.gate, &self.weights.up, &self.weights.down] {
            if p.val().dtype() != DType::F32 {
                return Err(format!("a cut expert stored as {:?} has no f32 stored form yet", p.val().dtype()));
            }
        }
        let hidden = self.weights.gate.val().dims()[0];
        let mut out = Vec::with_capacity(25 + self.stored_bytes() as usize);
        out.extend_from_slice(b"MMCT");
        for n in [hidden, self.width(), self.was] {
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
        let (tag, leaky) = match self.weights.act {
            Activation::Silu => (0u8, 0.0f64),
            Activation::Gelu => (1, 0.0),
            Activation::GeluTanh => (2, 0.0),
            Activation::Leaky(slope) => (3, slope),
            Activation::Sigmoid => (4, 0.0),
        };
        out.push(tag);
        out.extend_from_slice(&leaky.to_le_bytes());
        for p in [&self.weights.gate, &self.weights.up, &self.weights.down] {
            let values = p.val().into_data().convert::<f32>().try_into_vec::<f32>().map_err(|e| format!("a cut weight read back: {e:?}"))?;
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    /// [`Self::encode`] read back: a cut expert with no original and
    /// no order behind it, resident on `device`.
    ///
    /// # Errors
    /// Not a stored cut, cut short, bytes left over, or widths that
    /// do not make the values up.
    pub fn decode(bytes: &[u8], device: Device, tier: crate::tier::Tier) -> Result<Self, String> {
        let mut at = 0usize;
        let mut word = |at: &mut usize| -> Result<u32, String> {
            let end = at.checked_add(4).filter(|&e| e <= bytes.len()).ok_or("a stored cut cut short")?;
            let w = u32::from_le_bytes(bytes[*at..end].try_into().expect("four bytes"));
            *at = end;
            Ok(w)
        };
        if bytes.get(..4) != Some(b"MMCT".as_slice()) {
            return Err("not a stored cut".into());
        }
        at = 4;
        let (hidden, width, was) = (word(&mut at)? as usize, word(&mut at)? as usize, word(&mut at)? as usize);
        if hidden == 0 || width == 0 || was < width {
            return Err(format!("a stored cut of width {width} of {was} at hidden {hidden}"));
        }
        let tag = *bytes.get(at).ok_or("a stored cut cut short")?;
        at += 1;
        let leaky_end = at.checked_add(8).filter(|&e| e <= bytes.len()).ok_or("a stored cut cut short")?;
        let leaky = f64::from_le_bytes(bytes[at..leaky_end].try_into().expect("eight bytes"));
        at = leaky_end;
        let act = match tag {
            0 => Activation::Silu,
            1 => Activation::Gelu,
            2 => Activation::GeluTanh,
            3 => Activation::Leaky(leaky),
            4 => Activation::Sigmoid,
            _ => return Err(format!("a stored cut with activation {tag}")),
        };
        let counts = [hidden * width, hidden * width, width * hidden];
        if at + 4 * counts.iter().sum::<usize>() != bytes.len() {
            return Err("a stored cut whose values do not make its widths up".into());
        }
        let mut take = |count: usize, dims: [usize; 2]| {
            let values: Vec<f32> = bytes[at..at + 4 * count].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("four bytes"))).collect();
            at += 4 * count;
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new(values, dims), &device))
        };
        let weights = ExpertWeights { gate: take(counts[0], [hidden, width]), up: take(counts[1], [hidden, width]), down: take(counts[2], [width, hidden]), act };
        Ok(Self { weights, was, was_bytes: (3 * hidden * was * 4) as u64, device, tier })
    }
}

/// Every group of a model cut to one fixed `level`: widths differ
/// where the groups do, as the v3 layout allows.
///
/// # Errors
/// As [`CutExpert::cut`], or a group count that is not the order's.
pub fn cut_model(groups: &[ExpertWeights], order: &Order, level: f32, device: &Device, tier: crate::tier::Tier) -> Result<Vec<CutExpert>, String> {
    if groups.len() != order.groups.len() {
        return Err(format!("{} experts for {} groups of the order", groups.len(), order.groups.len()));
    }
    groups.iter().enumerate().map(|(g, w)| CutExpert::cut(w, order, g, level, device.clone(), tier)).collect()
}

impl ExpertExec for CutExpert {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        vec![self.weights.gate.id, self.weights.up.id, self.weights.down.id]
    }

    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        self.stored_bytes()
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&self.device, crate::backend::float_dtype(&self.device)));
        self.weights.swiglu(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let caller = x.device();
        crate::backend::move_to(self.run_tensor_resident(x), &caller)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.weights.swiglu(crate::backend::move_to(x, &self.device))
    }

    fn copy_to(&self, device: &Device) -> Option<Arc<dyn ExpertExec>> {
        Some(Arc::new(Self { weights: self.weights.copied_to(device), was: self.was, was_bytes: self.was_bytes, device: device.clone(), tier: self.tier }))
    }

    fn on_host(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.device == *device
    }
}

/// A native k-quant expert cut to a fixed level, as stored bytes:
/// gate and up rows and the down blocks of only the neurons that
/// stay, gathered into weights of their own, so the stored form is
/// really smaller and holds no window into the original.
pub struct NativeCut {
    pub gate: KQuantWeight,
    pub up: KQuantWeight,
    pub down: KQuantWeight,
    /// Neurons stored: the cut width.
    pub width: usize,
    /// Neurons the expert had before the cut.
    pub was: usize,
    was_bytes: usize,
}

impl NativeCut {
    /// Bytes the cut weights hold as stored.
    #[must_use]
    pub fn stored_bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }

    /// Bytes the cut saved against the whole expert as stored.
    #[must_use]
    pub fn saved_bytes(&self) -> usize {
        self.was_bytes.saturating_sub(self.stored_bytes())
    }
}

/// `gate`, `up` and `down` cut to `level` of group `g` of `order`.
/// Gate and up rows permute into layout order and the level's prefix
/// is kept; down keeps its prefix only where that is whole original
/// blocks.
///
/// # Errors
/// Shapes that are not one expert of the group's width, a level that
/// keeps no neuron, or a down prefix that is not whole original
/// blocks — the usual case, named so the caller falls back instead
/// of quietly re-quantizing.
pub fn cut_native(gate: &KQuantWeight, up: &KQuantWeight, down: &KQuantWeight, order: &Order, g: usize, level: f32) -> Result<NativeCut, String> {
    let neurons = order.groups[g].width as usize;
    if gate.out != neurons || up.out != neurons || down.inp != neurons || gate.inp != up.inp || down.out != gate.inp {
        return Err(format!(
            "gate {}x{}, up {}x{}, down {}x{} are not one expert of {neurons} neurons",
            gate.out, gate.inp, up.out, up.inp, down.out, down.inp
        ));
    }
    let kept = kept_prefix(order, g, level);
    if kept == 0 {
        return Err("no neurons kept".into());
    }
    let laid = layout(order, g);
    let owned = |w: KQuantWeight| KQuantWeight::new(w.kind, w.out, w.inp, w.gathered()).ok_or_else(|| "a cut weight is not whole blocks".to_string());
    Ok(NativeCut {
        gate: owned(reorder_rows(gate, &laid)?.split_rows(0..kept))?,
        up: owned(reorder_rows(up, &laid)?.split_rows(0..kept))?,
        down: owned(down_prefix(down, &laid, kept)?)?,
        width: kept,
        was: neurons,
        was_bytes: gate.bytes() + up.bytes() + down.bytes(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::skip::{Group, Skipped, narrow};
    use super::*;
    use crate::nn::kquant::Kind;
    use mummu_num::f32_from_usize;

    fn weights(device: &Device, neurons: usize) -> ExpertWeights {
        // [hidden 3, neurons] gate/up, [neurons, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, neurons]), up: t(2.0, [3, neurons]), down: t(4.0, [neurons, 3]), act: Activation::Silu }
    }

    fn order() -> Order {
        Order::new(vec![Group { width: 5, order: vec![3, 0, 4] }, Group { width: 4, order: vec![1] }]).expect("a sound order")
    }

    fn tier() -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 }
    }

    fn values(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
    }

    #[test]
    fn a_cut_computes_what_the_skipped_version_computes() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device, 5), order());
        let x = [0.5, -1.0, 2.0, 1.0, 0.25, -0.5];
        for level in [0.0, 0.2, 0.4, 0.6, 1.0] {
            let cut = CutExpert::cut(&w, &order, 0, level, device.clone(), tier()).expect("cuts");
            let skipped = Skipped::new(&w, &order, 0, level, device.clone(), tier()).expect("skips");
            assert_eq!(cut.width(), order.kept(0, level).len(), "level {level} stores only the kept neurons");
            assert_eq!(cut.was(), 5);
            assert_eq!(cut.weights().down.val().dims(), [cut.width(), 3]);
            let (a, b) = (cut.run(&x, 2, 3), skipped.run(&x, 2, 3));
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6), "level {level}: cut {a:?} against skipped {b:?}");
            assert_eq!(cut.resident_bytes(), cut.stored_bytes(), "the pool holds the cut, not the whole expert");
        }
        let whole = CutExpert::cut(&w, &order, 0, 0.0, device.clone(), tier()).expect("level 0");
        assert_eq!((whole.weights().gate.id, whole.weights().up.id, whole.weights().down.id), (w.gate.id, w.up.id, w.down.id), "level 0 is the original parameters");
        assert_eq!(whole.saved_bytes(), 0);
        let cut = CutExpert::cut(&w, &order, 0, 0.4, device, tier()).expect("cuts");
        assert_eq!(cut.width(), 3);
        assert_eq!(cut.stored_bytes() * 5, whole.stored_bytes() * 3, "three fifths of the neurons, three fifths of the bytes");
        assert!(cut.saved_bytes() > 0);
        assert!(CutExpert::cut(&w, &order, 1, 0.4, crate::backend::cpu_device(), tier()).is_err(), "another group's width");
    }

    #[test]
    fn a_higher_cut_is_a_prefix_of_a_lower_one_and_round_trips() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device, 5), order());
        let lower = CutExpert::cut(&w, &order, 0, 0.2, device.clone(), tier()).expect("cuts");
        let higher = CutExpert::cut(&w, &order, 0, 0.6, device.clone(), tier()).expect("cuts");
        // Layout order: the higher cut's gate columns are the lower
        // cut's first columns, row by row — a smaller file is the
        // start of the larger one.
        let (lo, hi) = (values(lower.weights().gate.val()), values(higher.weights().gate.val()));
        for (lo_row, hi_row) in lo.chunks_exact(lower.width()).zip(hi.chunks_exact(higher.width())) {
            assert_eq!(&lo_row[..higher.width()], hi_row);
        }
        let stored = higher.encode().expect("stored form");
        assert_eq!(stored.len(), 25 + higher.stored_bytes() as usize, "the stored form holds the kept neurons and a header");
        let back = CutExpert::decode(&stored, device.clone(), tier()).expect("reads back");
        assert_eq!((back.width(), back.was()), (higher.width(), 5));
        let x = [0.5, -1.0, 2.0];
        assert_eq!(back.run(&x, 1, 3), higher.run(&x, 1, 3), "the stored cut alone computes the cut");
        let narrowed = narrow(&w, &order.kept(0, 0.6)).expect("narrows");
        let want = values(narrowed.swiglu(Tensor::<2>::from_data(TensorData::new(x.to_vec(), [1, 3]), &device)));
        assert!(back.run(&x, 1, 3).iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6), "and what the skipped version computes");
        assert!(CutExpert::decode(b"nope", device.clone(), tier()).is_err());
        assert!(CutExpert::decode(&stored[..stored.len() - 4], device.clone(), tier()).is_err(), "cut short");
        let mut long = stored.clone();
        long.push(0);
        assert!(CutExpert::decode(&long, device, tier()).is_err(), "bytes left over");
    }

    #[test]
    fn a_model_cuts_to_different_widths_at_one_level() {
        let device = crate::backend::cpu_device();
        let order = order();
        let groups = [weights(&device, 5), weights(&device, 4)];
        let cut = cut_model(&groups, &order, 0.5, &device, tier()).expect("cuts");
        assert_eq!(cut.iter().map(CutExpert::width).collect::<Vec<_>>(), [2, 3], "each group keeps its own width");
        assert!(cut_model(&groups[..1], &order, 0.5, &device, tier()).is_err(), "a group short");
    }

    /// A Q8_0 weight of `out` rows: scale 1, codes the row's own index.
    fn q80(out: usize, inp: usize) -> KQuantWeight {
        let mut bytes = Vec::new();
        for o in 0..out {
            for _ in 0..inp / 32 {
                bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                bytes.extend(std::iter::repeat_n(o as u8, 32));
            }
        }
        KQuantWeight::new(Kind::Q80, out, inp, bytes).expect("whole blocks")
    }

    #[test]
    fn a_native_cut_is_really_smaller_stored_bytes() {
        // 64 neurons, the second half named first-to-go: layout keeps
        // the first 32, which are whole original down blocks.
        let order = Order::new(vec![Group { width: 64, order: (32..64).collect() }]).expect("sound");
        let (gate, up, down) = (q80(64, 32), q80(64, 32), q80(32, 64));
        let cut = cut_native(&gate, &up, &down, &order, 0, 0.5).expect("whole blocks cut");
        assert_eq!((cut.width, cut.was), (32, 64));
        assert_eq!(cut.stored_bytes() * 2, gate.bytes() + up.bytes() + down.bytes(), "half the neurons, half the stored bytes");
        assert!(cut.saved_bytes() > 0);
        let rows = |w: &KQuantWeight| w.dequantize_out_in().chunks_exact(w.inp).map(|r| r[0]).collect::<Vec<_>>();
        assert_eq!(rows(&cut.gate), (0..32).map(|n| n as f32).collect::<Vec<_>>(), "the kept rows, in layout order");
        assert_eq!((cut.down.out, cut.down.inp), (32, 32));
        // A scattered order's down prefix is not whole blocks: refused
        // by name, not quietly re-quantized.
        let scattered = Order::new(vec![Group { width: 64, order: (0..64).step_by(2).collect() }]).expect("sound");
        assert!(cut_native(&gate, &up, &down, &scattered, 0, 0.5).is_err());
        assert!(cut_native(&gate, &up, &q80(32, 32), &order, 0, 0.5).is_err(), "not one expert");
    }
}
