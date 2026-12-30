//! Weights a file stores at more than one precision (a `.mummu` pack), read
//! when placement has said where they go and at which level.
//!
//! Most weights are here before they are placed: a mapped GGUF's blocks, a
//! checkpoint's floats. A pack's are not. [`crate::disk`] leaves each matrix
//! as its shape alone and gives the graph this map of where its values are;
//! [`super::rehome::read_in`] then reads a part straight onto its device at
//! the level [`super::place`] chose, and reads it again when it moves or
//! changes level (an earlier copy is never rounded a second time).
//!
//! Levels are ranked by quality ([`EXACT`], [`Q8`], [`Q4`]), the same steps
//! the `float-linears` knob takes over a checkpoint loaded as floats
//! ([`crate::nn::precision`]).

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::module::ParamId;
use burn::tensor::{Device, Tensor, TensorData};

use crate::disk::Experts;
use crate::nn::{DeviceExpert, ExpertPool};
use crate::pack::{Pack, Precision, Role, TensorEntry};
use crate::tier::Tier;

/// The source's own values: floats, or a ternary checkpoint's native level.
pub const EXACT: u16 = 0;
/// Block-32 Q8.
pub const Q8: u16 = 1;
/// Block-32 Q4.
pub const Q4: u16 = 2;
/// How many ranks there are.
pub const RANKS: u16 = 3;

/// Where a graph's weights can be read, and at which levels.
pub struct Sources {
    pack: Pack,
    /// Parameter → its entry in the manifest.
    entries: HashMap<ParamId, usize>,
    /// The pack's experts, when it stores any: the homes of the pool's rows.
    experts: Option<Experts>,
    /// The level a float weight is read at.
    floats: Precision,
    /// What was read at least once (until then a matrix is a shape).
    read: Mutex<HashSet<ParamId>>,
    /// The first load is running: count it for the progress bar.
    loading: AtomicBool,
}

impl std::fmt::Debug for Sources {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sources({} weights)", self.entries.len())
    }
}

/// A linear weight with a lower level worth having. Not a router: it decides
/// which experts run, so it is never rounded. Not a ternary source's: its
/// own values are the smallest level it has, and the others only round them.
fn choosable(e: &TensorEntry) -> bool {
    matches!(e.role, Role::Linear | Role::Expert { .. })
        && !e.name.contains("ffn_gate_inp")
        && !e.precisions.contains_key(&Precision::Q2)
        && [Precision::Q4, Precision::Q8].iter().any(|p| e.precisions.contains_key(p))
}

fn numel(e: &TensorEntry) -> u64 {
    e.shape.iter().map(|&d| d as u64).product()
}

impl Sources {
    /// `entries` of `pack` by the parameters they fill.
    pub(crate) fn new(pack: Pack, entries: HashMap<ParamId, usize>, experts: Option<Experts>) -> Self {
        // A source of 1 to 16 bits a weight is held whole by a half float;
        // bf16 has a wider range than it.
        let weights: u64 = pack.manifest.tensors.iter().map(numel).sum();
        let bits = pack.manifest.source_bytes as f64 * 8.0 / weights.max(1) as f64;
        let floats = if (1.0..16.0).contains(&bits) { Precision::F16 } else { Precision::F32 };
        Self { pack, entries, experts, floats, read: Mutex::default(), loading: AtomicBool::new(true) }
    }

    fn entry(&self, id: &ParamId) -> Option<&TensorEntry> {
        self.entries.get(id).map(|&i| &self.pack.manifest.tensors[i])
    }

    /// Is `id` read from here?
    #[must_use]
    pub fn has(&self, id: &ParamId) -> bool {
        self.entries.contains_key(id)
    }

    /// The level `e` is stored at for `rank`; `None`: it has none.
    fn stored(&self, e: &TensorEntry, rank: u16) -> Option<Precision> {
        let has = |p: Precision| e.precisions.contains_key(&p).then_some(p);
        match rank {
            // A ternary source's native level is its own values.
            EXACT => has(Precision::Q2).or_else(|| has(self.floats)).or_else(|| has(Precision::F32)).or_else(|| has(Precision::F16)),
            Q8 => has(Precision::Q8),
            _ => has(Precision::Q4),
        }
    }

    /// The level `e` is read at when `rank` is asked for: that one, else the
    /// next better, else whatever it has.
    fn level(&self, e: &TensorEntry, rank: u16) -> Option<Precision> {
        if !choosable(e) {
            return self.stored(e, EXACT).or_else(|| e.precisions.keys().max().copied());
        }
        (0..=rank).rev().chain(rank + 1..RANKS).find_map(|r| self.stored(e, r))
    }

    /// Does `rank` name a level of `id` of its own?
    #[must_use]
    pub fn differs(&self, id: &ParamId, rank: u16) -> bool {
        self.entry(id).is_some_and(|e| choosable(e) && self.stored(e, rank).is_some())
    }

    /// Bytes `id` takes on `device` at `rank`; `None`: not from here.
    #[must_use]
    pub fn bytes(&self, id: &ParamId, rank: u16, device: &Device) -> Option<u64> {
        let e = self.entry(id)?;
        let n = numel(e);
        let width = crate::nn::static_kv::dtype_width(crate::backend::float_dtype(device)) as u64;
        Some(match self.level(e, rank)? {
            Precision::F16 | Precision::F32 => n * width,
            // A signed byte a weight and its scales.
            Precision::Q8 | Precision::Q4 if crate::backend::is_flex(device) => n + n / 8,
            Precision::Q2 if crate::backend::is_flex(device) => n + n / 32,
            // What it is stored in, and what the allocator pads that by.
            p => e.precisions.get(&p).map_or(0, |b| (b.values_len + b.scales_len) / 20 * 21),
        })
    }

    /// `id`'s values on `device` at `rank`; `None`: not from here.
    pub(crate) fn read<const D: usize>(&self, id: &ParamId, rank: u16, shape: [usize; D], device: &Device) -> Option<Result<Tensor<D>, String>> {
        let e = self.entry(id)?;
        let t = crate::backend::persistent(device, || self.tensor(e, rank, shape, device));
        if t.is_ok() {
            let done = {
                let mut read = self.read.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                read.insert(*id);
                read.len()
            };
            if self.loading.load(Ordering::Relaxed) {
                #[cfg(test)]
                let _turn = crate::progress::test_turn();
                #[cfg(test)]
                let counts = _turn.is_some();
                #[cfg(not(test))]
                let counts = true;
                if counts {
                    crate::progress::advance(done as u64, self.pack.bytes_read());
                }
            }
        }
        Some(t)
    }

    fn tensor<const D: usize>(&self, e: &TensorEntry, rank: u16, shape: [usize; D], device: &Device) -> Result<Tensor<D>, String> {
        let level = self.level(e, rank).ok_or_else(|| format!("'{}' has no stored level", e.name))?;
        if D == 2 && !matches!(e.role, Role::Vector | Role::Conv) {
            let t = self.pack.tensor::<2>(e, level, device)?;
            // A matrix asked for at another shape than it is stored: the
            // always-on expert's down matrix holds whole blocks of units
            // and only its first rows are its, and its gate and up are
            // filled with columns of zeros up to those blocks. Nothing
            // else is read so.
            let t = match (e.shape.as_slice(), shape[0], shape[1]) {
                (&[inp, out], rows, cols) if inp == rows && cols > out => Tensor::cat(vec![t.clone(), Tensor::<2>::zeros([inp, cols - out], device).cast(t.dtype())], 1),
                (&[inp, out], rows, cols) if out == cols && rows < inp => t.narrow(0, 0, rows),
                _ => t,
            };
            return (Box::new(t) as Box<dyn Any>).downcast::<Tensor<D>>().map(|b| *b).map_err(|_| format!("'{}': not a matrix parameter", e.name));
        }
        let values = self.pack.read_f32(e)?;
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("'{}' holds {} values, the model wants {shape:?}", e.name, values.len()));
        }
        Ok(Tensor::from_data(TensorData::new(values, shape), (device, crate::backend::float_dtype(device))))
    }

    /// Give every routed row of `pool` its experts at `rank`, on the host.
    ///
    /// # Errors
    /// A read that fails.
    pub(crate) fn experts_at(&self, pool: &ExpertPool, rank: u16) -> Result<(), String> {
        let Some(x) = &self.experts else { return Ok(()) };
        for (l, e) in (0..pool.num_layers()).flat_map(|l| (0..pool.routed_len(l)).map(move |e| (l, e))) {
            // The new one computes as the one it takes the place of.
            let act = pool.home(l, e).act().ok_or_else(|| format!("expert ({l}, {e}) has no gate"))?;
            pool.swap(l, e, std::sync::Arc::new(self.expert(x, l, e, act, rank)?));
        }
        Ok(())
    }

    fn expert(&self, x: &Experts, row: usize, e: usize, act: crate::nn::Activation, rank: u16) -> Result<DeviceExpert, String> {
        let layer = x.layer(row).ok_or_else(|| format!("the pack has no row {row} of experts"))?;
        let precision = [self.floats, Precision::Q8, Precision::Q4][usize::from(rank.min(RANKS - 1))];
        x.load(layer, e, act, Tier { device: 0, precision }, &crate::backend::cpu_device())
    }

    /// Does the pack store experts?
    #[must_use]
    pub const fn has_experts(&self) -> bool {
        self.experts.is_some()
    }

    /// The first load is over; fails naming a weight nothing read.
    pub(crate) fn loaded(&self) -> Result<(), String> {
        self.loading.store(false, Ordering::Relaxed);
        let read = self.read.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match self.entries.iter().find(|(id, _)| !read.contains(id)) {
            Some((_, &i)) => Err(format!("'{}' is in no part of the graph, so it was never read", self.pack.manifest.tensors[i].name)),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::Blob;

    /// A ternary weight has one level, its own; a float one has all three; a
    /// router and a vector are never rounded.
    #[test]
    fn only_a_lower_level_worth_having_is_a_choice() {
        let entry = |name: &str, role, levels: &[Precision]| {
            let blob = Blob { values_offset: 0, values_len: 64, scales_offset: 0, scales_len: 0 };
            TensorEntry { name: name.into(), role, shape: vec![64, 64], precisions: levels.iter().map(|&p| (p, blob)).collect() }
        };
        use Precision::{F16, F32, Q2, Q4 as P4, Q8 as P8};
        assert!(choosable(&entry("blk.0.ffn_up.weight", Role::Linear, &[P4, P8, F16, F32])));
        assert!(!choosable(&entry("blk.0.ffn_up.weight", Role::Linear, &[Q2, P4, P8])));
        assert!(!choosable(&entry("blk.0.ffn_gate_inp.weight", Role::Linear, &[P4, P8, F32])));
        assert!(!choosable(&entry("blk.0.attn_norm.weight", Role::Vector, &[F32])));
    }
}
