//! Switching neurons off while the model runs, from the untouched file.
//!
//! The model file is never rewritten. Beside it sits the removal order —
//! for each group (a layer's or an expert's feed-forward part) the neurons
//! in the order they may go, cheapest first, as [`super::spline::Picked`]
//! found them — and a level is chosen when the model loads: the part of
//! each group's neurons switched off. Level 0 is the original, bit for
//! bit; every other level is the original with the first neurons of the
//! order zeroed, because the gate and up columns of the neurons that stay
//! are the only ones multiplied (a neuron is its own row in the file, its
//! own column in the loaded `[hidden, neurons]` layout), and the middle
//! they make feeds only their own down rows. At 20% off that is about 13%
//! of the feed-forward work, roughly 10% of the model's; the down weights
//! of a switched-off neuron are not multiplied either, which in this
//! in-memory layout costs nothing extra to skip — what still runs whole
//! is a native k-quant expert, whose blocks are shared between neurons:
//! those are refused here, and reordering them is the next roadmap item.
//!
//! Levels nest: a higher level switches off every neuron a lower one did,
//! so the level can be raised or lowered by narrowing again from the
//! original weights, never from an already narrowed copy.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use mummu_num::f32_from_usize;

use super::spline::Picked;
use crate::nn::{ExpertExec, ExpertWeights};

/// One group's neurons: how many there are, and those that may go, in the
/// order they go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub width: u32,
    pub order: Vec<u32>,
}

/// The removal order of a whole model: one [`Group`] a feed-forward part,
/// in the order the parts are loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Order {
    pub groups: Vec<Group>,
}

impl Order {
    /// Checked: every neuron named is in its group, and named once.
    ///
    /// # Errors
    /// A neuron outside its group, or named twice.
    pub fn new(groups: Vec<Group>) -> Result<Self, String> {
        for (g, group) in groups.iter().enumerate() {
            let mut seen = vec![false; group.width as usize];
            for &n in &group.order {
                let Some(slot) = seen.get_mut(n as usize) else { return Err(format!("group {g}: neuron {n} of {}", group.width)) };
                if *slot {
                    return Err(format!("group {g}: neuron {n} named twice"));
                }
                *slot = true;
            }
        }
        Ok(Self { groups })
    }

    /// Of what the spline search picked: `group_of` says each neuron's
    /// group and its place in it is its order among that group's neurons
    /// in `picked.order`; `widths` is each group's neuron count.
    ///
    /// # Errors
    /// As [`Self::new`], or a neuron with no group.
    pub fn from_picked(picked: &Picked, group_of: &[u32], widths: &[u32]) -> Result<Self, String> {
        // A neuron's place in its group is its rank among the group's
        // neurons in the whole-model numbering the search used.
        let mut place = vec![0u32; group_of.len()];
        let mut next = vec![0u32; widths.len()];
        for (i, &g) in group_of.iter().enumerate() {
            let Some(slot) = next.get_mut(g as usize) else { return Err(format!("neuron {i} in group {g} of {}", widths.len())) };
            place[i] = *slot;
            *slot += 1;
        }
        let mut groups: Vec<Group> = widths.iter().map(|&width| Group { width, order: Vec::new() }).collect();
        for &i in &picked.order {
            let (Some(&g), Some(&p)) = (group_of.get(i as usize), place.get(i as usize)) else { return Err(format!("picked neuron {i} of {}", group_of.len())) };
            groups[g as usize].order.push(p);
        }
        Self::new(groups)
    }

    /// How many of group `g`'s neurons a level switches off: that part of
    /// the group, and never more than the order names. Level 0 switches
    /// none off; a level outside `0.0..=1.0` is held to it.
    #[must_use]
    pub fn off_count(&self, g: usize, level: f32) -> usize {
        let group = &self.groups[g];
        let want = (level.clamp(0.0, 1.0) * f32_from_usize(group.width as usize)).round() as usize;
        want.min(group.order.len())
    }

    /// The neurons of group `g` switched off at `level`, in removal order.
    #[must_use]
    pub fn off(&self, g: usize, level: f32) -> &[u32] {
        &self.groups[g].order[..self.off_count(g, level)]
    }

    /// The neurons of group `g` that stay at `level`, in their own order:
    /// the gate and up columns (and down rows) a narrowed expert keeps.
    #[must_use]
    pub fn kept(&self, g: usize, level: f32) -> Vec<u32> {
        let group = &self.groups[g];
        let mut gone = vec![false; group.width as usize];
        for &n in self.off(g, level) {
            gone[n as usize] = true;
        }
        (0..group.width).filter(|n| !gone[*n as usize]).collect()
    }

    /// The part of the gate and up work a level saves over the whole
    /// model: switched-off neurons over all neurons. (The down work of a
    /// switched-off neuron goes with it in this layout; attention and the
    /// rest still run, so this is not the part of the model's work.)
    #[must_use]
    pub fn saved(&self, level: f32) -> f32 {
        let (off, all) = (0..self.groups.len()).fold((0usize, 0usize), |(off, all), g| (off + self.off_count(g, level), all + self.groups[g].width as usize));
        if all == 0 { 0.0 } else { f32_from_usize(off) / f32_from_usize(all) }
    }

    /// The order as bytes, to keep beside the model: a magic, then each
    /// group's width, count and neurons, all little-endian `u32`. A
    /// 1.5B model's order at a third off is some tens of kilobytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.groups.iter().map(|g| 8 + 4 * g.order.len()).sum::<usize>());
        out.extend_from_slice(b"MMSK");
        out.extend_from_slice(&(self.groups.len() as u32).to_le_bytes());
        for group in &self.groups {
            out.extend_from_slice(&group.width.to_le_bytes());
            out.extend_from_slice(&(group.order.len() as u32).to_le_bytes());
            for &n in &group.order {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        out
    }

    /// [`Self::encode`] read back, checked as [`Self::new`].
    ///
    /// # Errors
    /// Not an encoded order, cut short, or naming a neuron twice or
    /// outside its group.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let mut word = |at: &mut usize| -> Result<u32, String> {
            let end = at.checked_add(4).filter(|&e| e <= bytes.len()).ok_or("a removal order cut short")?;
            let w = u32::from_le_bytes(bytes[*at..end].try_into().expect("four bytes"));
            *at = end;
            Ok(w)
        };
        if bytes.get(..4) != Some(b"MMSK".as_slice()) {
            return Err("not a removal order".into());
        }
        at = 4;
        let count = word(&mut at)? as usize;
        let mut groups = Vec::with_capacity(count.min(bytes.len()));
        for _ in 0..count {
            let (width, named) = (word(&mut at)?, word(&mut at)? as usize);
            let mut order = Vec::with_capacity(named.min(bytes.len()));
            for _ in 0..named {
                order.push(word(&mut at)?);
            }
            groups.push(Group { width, order });
        }
        if at != bytes.len() {
            return Err("a removal order with bytes left over".into());
        }
        Self::new(groups)
    }
}

/// `weights` with only the `kept` neurons: their gate and up columns and
/// down rows, nothing else touched. Keeping every neuron returns the
/// original parameters themselves, so level 0 computes bit for bit what
/// the untouched model computes; keeping fewer computes what the original
/// with the rest zeroed computes, without multiplying them.
///
/// # Errors
/// A kept neuron outside the weights, none kept, or a weight in a form
/// whose blocks are shared between neurons (a native k-quant site, or
/// quantized storage): skipping those needs the reordering of the next
/// roadmap item, and quietly dequantizing them would change the answers
/// and the memory both.
pub fn narrow(weights: &ExpertWeights, kept: &[u32]) -> Result<ExpertWeights, String> {
    let neurons = weights.gate.val().dims()[1];
    if kept.is_empty() {
        return Err("no neurons kept".into());
    }
    if kept.iter().any(|&n| n as usize >= neurons) {
        return Err(format!("a kept neuron outside {neurons}"));
    }
    if kept.len() == neurons && weights.down.val().dims()[0] == neurons && kept.iter().enumerate().all(|(i, &n)| n as usize == i) {
        return Ok(weights.clone());
    }
    for p in [&weights.gate, &weights.up, &weights.down] {
        if crate::nn::kquant::site(&p.id).is_some() || matches!(p.val().dtype(), DType::QFloat(_)) {
            return Err("a quantized expert cannot skip neurons yet: its blocks are shared between them".into());
        }
    }
    let device = weights.gate.val().device();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(kept.iter().map(|&n| i64::from(n)).collect::<Vec<_>>(), [kept.len()]), (&device, crate::backend::int_dtype(&device)));
    let columns = |p: &Param<Tensor<2>>| Param::from_tensor(p.val().select(1, ids.clone()));
    Ok(ExpertWeights {
        gate: columns(&weights.gate),
        up: columns(&weights.up),
        down: Param::from_tensor(weights.down.val().select(0, ids)),
        act: weights.act,
    })
}

/// An expert at a level: the original weights narrowed to the neurons that
/// stay, run by itself in the pool (no grouped kernel takes a narrowed
/// expert yet, as none takes a gateless one).
pub struct Skipped {
    weights: ExpertWeights,
    device: Device,
    tier: crate::tier::Tier,
    bytes: u64,
}

impl Skipped {
    /// `weights` at `level` of group `g` of `order`, resident on `device`.
    /// Level 0 keeps the original parameters.
    ///
    /// # Errors
    /// As [`narrow`], or the order's group is not this expert's width.
    pub fn new(weights: &ExpertWeights, order: &Order, g: usize, level: f32, device: Device, tier: crate::tier::Tier) -> Result<Self, String> {
        let neurons = weights.gate.val().dims()[1];
        if order.groups[g].width as usize != neurons {
            return Err(format!("group {g} has {} neurons, the expert {neurons}", order.groups[g].width));
        }
        let weights = narrow(weights, &order.kept(g, level))?;
        let bytes = [&weights.gate, &weights.up, &weights.down].iter().map(|p| (p.val().dims().iter().product::<usize>() * p.val().dtype().size()) as u64).sum();
        Ok(Self { weights, device, tier, bytes })
    }

    /// The narrowed weights it runs.
    #[must_use]
    pub const fn weights(&self) -> &ExpertWeights {
        &self.weights
    }
}

impl ExpertExec for Skipped {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        vec![self.weights.gate.id, self.weights.up.id, self.weights.down.id]
    }

    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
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
        Some(Arc::new(Self { weights: self.weights.copied_to(device), device: device.clone(), tier: self.tier, bytes: self.bytes }))
    }

    fn on_host(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.device == *device
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Activation;

    fn weights(device: &Device) -> ExpertWeights {
        // [hidden 3, neurons 5] gate/up, [5, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, 5]), up: t(2.0, [3, 5]), down: t(4.0, [5, 3]), act: Activation::Silu }
    }

    fn order() -> Order {
        Order::new(vec![Group { width: 5, order: vec![3, 0, 4] }, Group { width: 4, order: vec![1] }]).expect("a sound order")
    }

    fn values(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
    }

    #[test]
    fn level_zero_is_the_original_and_levels_nest() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device), order());
        assert_eq!(order.kept(0, 0.0), [0, 1, 2, 3, 4]);
        assert_eq!(order.kept(0, 0.2), [0, 1, 2, 4], "the first of the order goes");
        assert_eq!(order.kept(0, 0.4), [1, 2, 4]);
        assert_eq!(order.kept(0, 1.0), [1, 2], "never more than the order names");
        assert_eq!(order.kept(1, 1.0), [0, 2, 3]);
        assert!((order.saved(0.2) - 2.0 / 9.0).abs() < 1e-6, "one of five and one of four");
        let whole = narrow(&w, &order.kept(0, 0.0)).expect("level 0 narrows to itself");
        assert_eq!((whole.gate.id, whole.up.id, whole.down.id), (w.gate.id, w.up.id, w.down.id), "the original parameters, bit for bit");
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.5, -1.0, 2.0, 1.0, 0.25, -0.5], [2, 3]), &device);
        assert_eq!(values(whole.swiglu(x.clone())), values(w.swiglu(x)), "level 0 answers as the original");
    }

    #[test]
    fn a_level_equals_the_original_with_those_neurons_zeroed() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device), order());
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.5, -1.0, 2.0, 1.0, 0.25, -0.5], [2, 3]), &device);
        for level in [0.2, 0.4, 0.6, 1.0] {
            // The original with the switched-off neurons' gate columns zeroed.
            let mut gate = values(w.gate.val());
            for &n in order.off(0, level) {
                for row in gate.chunks_mut(5) {
                    row[n as usize] = 0.0;
                }
            }
            let zeroed = ExpertWeights {
                gate: Param::from_tensor(Tensor::<2>::from_data(TensorData::new(gate, [3, 5]), &device)),
                up: w.up.clone(),
                down: w.down.clone(),
                act: w.act,
            };
            let narrowed = narrow(&w, &order.kept(0, level)).expect("narrows");
            assert_eq!(narrowed.gate.val().dims(), [3, order.kept(0, level).len()], "only the kept columns are multiplied");
            let (a, b) = (values(narrowed.swiglu(x.clone())), values(zeroed.swiglu(x.clone())));
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6), "level {level}: {a:?} against zeroed {b:?}");
        }
        assert!(narrow(&w, &[]).is_err(), "none kept");
        assert!(narrow(&w, &[5]).is_err(), "outside the expert");
    }

    #[test]
    fn the_order_is_a_small_list_beside_the_model() {
        let order = order();
        assert_eq!(Order::decode(&order.encode()).expect("reads back"), order);
        assert!(Order::decode(b"nope").is_err());
        assert!(Order::decode(&order.encode()[..9]).is_err(), "cut short");
        let mut long = order.encode();
        long.push(0);
        assert!(Order::decode(&long).is_err(), "bytes left over");
        assert!(Order::new(vec![Group { width: 2, order: vec![2] }]).is_err(), "outside its group");
        assert!(Order::new(vec![Group { width: 3, order: vec![1, 1] }]).is_err(), "named twice");
    }

    #[test]
    fn a_skipped_expert_runs_the_level_and_no_other() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device), order());
        let tier = crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 };
        let skipped = Skipped::new(&w, &order, 0, 0.4, device.clone(), tier).expect("a level of this expert");
        assert_eq!(skipped.weights().gate.val().dims(), [3, 3]);
        let x = [0.5, -1.0, 2.0];
        let want = values(narrow(&w, &[1, 2, 4]).expect("narrows").swiglu(Tensor::<2>::from_data(TensorData::new(x.to_vec(), [1, 3]), &device)));
        assert_eq!(skipped.run(&x, 1, 3), want);
        assert!(Skipped::new(&w, &order, 1, 0.4, device, tier).is_err(), "another group's width");
    }
}
