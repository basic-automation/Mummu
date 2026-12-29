//! Changing the level between tokens, safely.
//!
//! [`super::skip`] chooses a level when the model loads and narrows each
//! expert once. Nothing in that narrowing ties it to load time: a level
//! only decides which gate and up columns (and down rows) of the
//! untouched original are multiplied, and levels nest, so any level can
//! be reached from the original at any moment by narrowing again —
//! never from an already narrowed copy, which is what makes going back
//! to level 0 exact rather than approximate. This module is that
//! switch: one shared [`Level`] handle for the whole model, and a
//! [`Switching`] expert that holds its original weights whole (the
//! price of switchability; [`super::skip_cut`] is the form that stores
//! less because its level never changes) and re-narrows when the level
//! moves.
//!
//! Why the KV cache stays valid across a switch. A level changes only
//! the feed-forward part: the expert's input and output are
//! `rows × hidden` at every level, because narrowing removes neurons,
//! not hidden units. Attention is untouched — the cached keys and
//! values of a layer are `[b, nkv, seq, hd]`, shapes set by the head
//! configuration, and each past token's entry is the key and value that
//! token actually computed, at whatever level was running when it was
//! computed. A switch therefore invalidates nothing already cached: no
//! entry changes shape, position or value, and no recomputation is
//! owed. What it does change is the computation from the next token
//! on, so an answer switched mid-way is honestly a mixed-level answer —
//! its early tokens were computed at one level, its later tokens at
//! another, and the cache faithfully holds both. That is the same
//! standing as any mid-answer change of the weights; the claim here is
//! only that it is safe, not that it is invisible. Going back to level
//! 0 restores the original computation exactly for every token after
//! the switch: level 0 narrows to the original parameters themselves,
//! bit for bit, as [`super::skip::narrow`] already guarantees.
//!
//! When a switch takes effect. Each run call snapshots the weights for
//! the level it starts at, so a switch made while a token is computing
//! lands on the next token, never inside one. A batched call (a
//! prefill) is one call and runs at one level whole; switching between
//! tokens means between decode steps, which is where a caller that
//! wants a different level for the rest of an answer would ask.
//!
//! A level that empties a group is refused by [`Level::set_checked`]:
//! an emptied expert has nothing to narrow to, and taking it out of
//! the router's choices is [`super::skip_experts`]' leg, not wired
//! into this switch. Until it is, a switch must not ask for a level
//! the router cannot honour.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Tensor, TensorData};

use super::skip::{Order, narrow};
use crate::nn::{ExpertExec, ExpertWeights};

fn held(level: f32) -> f32 {
    if level.is_nan() { 0.0 } else { level.clamp(0.0, 1.0) }
}

/// The model's level, shared by every switching expert: clone the
/// handle to hand it to another expert (or another device copy of the
/// same expert), and one [`Self::set`] moves them all. The level is
/// held as atomic bits so a switch from another thread — a memory
/// watcher, say — is one store, and each expert picks it up at its
/// next run call.
#[derive(Clone)]
pub struct Level(Arc<AtomicU32>);

impl Level {
    #[must_use]
    pub fn new(level: f32) -> Self {
        Self(Arc::new(AtomicU32::new(held(level).to_bits())))
    }

    #[must_use]
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }

    /// Switch, for the next token on. Held to `0.0..=1.0`; a level
    /// outside it, or NaN, is held to the nearest end (NaN to 0, the
    /// original, rather than to a guess).
    pub fn set(&self, level: f32) {
        self.0.store(held(level).to_bits(), Ordering::Relaxed);
    }

    /// [`Self::set`], refusing a level that empties any group of
    /// `order`: that expert would have nothing to narrow to, and
    /// removing it from the router is a separate leg (see the module
    /// note). The level is left unchanged on refusal.
    ///
    /// # Errors
    /// The level empties a group; the error names the first one.
    pub fn set_checked(&self, order: &Order, level: f32) -> Result<(), String> {
        let level = held(level);
        for g in 0..order.groups.len() {
            if order.kept(g, level).is_empty() {
                return Err(format!("level {level} empties group {g}: the router leg must take that expert out first"));
            }
        }
        self.set(level);
        Ok(())
    }
}

/// An expert whose level can change between tokens: the original
/// weights held whole, narrowed afresh from them whenever the shared
/// [`Level`] has moved since the last run. At level 0 it runs the
/// original parameters themselves.
pub struct Switching {
    original: ExpertWeights,
    order: Arc<Order>,
    group: usize,
    level: Level,
    device: Device,
    tier: crate::tier::Tier,
    /// The narrowed weights of the level last run, by its bits, so a
    /// steady level narrows once and a switch narrows once.
    current: Mutex<Option<(u32, ExpertWeights)>>,
}

fn tensor_bytes(weights: &ExpertWeights) -> u64 {
    [&weights.gate, &weights.up, &weights.down].iter().map(|p| (p.val().dims().iter().product::<usize>() * p.val().dtype().size()) as u64).sum()
}

impl Switching {
    /// `weights` as group `group` of `order`, following `level`,
    /// resident on `device`. The starting level is narrowed once here
    /// so a form that cannot skip (a native k-quant expert) is refused
    /// at load, not mid-answer.
    ///
    /// # Errors
    /// As [`narrow`], or the order's group is not this expert's width.
    pub fn new(weights: ExpertWeights, order: Arc<Order>, group: usize, level: Level, device: Device, tier: crate::tier::Tier) -> Result<Self, String> {
        let neurons = weights.gate.val().dims()[1];
        if order.groups[group].width as usize != neurons {
            return Err(format!("group {group} has {} neurons, the expert {neurons}", order.groups[group].width));
        }
        let narrowed = narrow(&weights, &order.kept(group, level.get()))?;
        Ok(Self { original: weights, order, group, level: level.clone(), device, tier, current: Mutex::new(Some((level.get().to_bits(), narrowed))) })
    }

    /// The level this expert will run at its next call.
    #[must_use]
    pub fn level(&self) -> f32 {
        self.level.get()
    }

    /// The weights for the level as it stands now, narrowed from the
    /// original if it has moved. A run call holds this snapshot for
    /// its whole computation, so a switch during the call lands on
    /// the next one.
    ///
    /// # Panics
    /// The level empties this group — refused beforehand by
    /// [`Level::set_checked`]; reaching here means the caller switched
    /// unchecked, and running something else quietly would be worse
    /// than stopping.
    #[must_use]
    pub fn snapshot(&self) -> ExpertWeights {
        let bits = self.level.get().to_bits();
        let mut current = self.current.lock().expect("switching expert lock");
        if let Some((at, weights)) = &*current
            && *at == bits
        {
            return weights.clone();
        }
        let weights = narrow(&self.original, &self.order.kept(self.group, self.level.get())).expect("a level this expert can run; switch with Level::set_checked");
        *current = Some((bits, weights.clone()));
        weights
    }
}

impl ExpertExec for Switching {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        // The original is what it owns; a narrowed snapshot is a view
        // of it, replaced at the next switch.
        vec![self.original.gate.id, self.original.up.id, self.original.down.id]
    }

    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        // The original whole, plus the narrowed copy of the level
        // being run where that is a copy and not the original itself.
        let narrowed = self.current.lock().expect("switching expert lock").as_ref().map_or(0, |(_, w)| if w.gate.id == self.original.gate.id { 0 } else { tensor_bytes(w) });
        tensor_bytes(&self.original) + narrowed
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&self.device, crate::backend::float_dtype(&self.device)));
        self.snapshot().swiglu(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let caller = x.device();
        crate::backend::move_to(self.run_tensor_resident(x), &caller)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.snapshot().swiglu(crate::backend::move_to(x, &self.device))
    }

    fn copy_to(&self, device: &Device) -> Option<Arc<dyn ExpertExec>> {
        // The copy shares the level handle: one switch moves the
        // expert wherever it is resident.
        let copied = Self::new(self.original.copied_to(device), Arc::clone(&self.order), self.group, self.level.clone(), device.clone(), self.tier).ok()?;
        Some(Arc::new(copied))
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
    use mummu_num::f32_from_usize;

    fn weights(device: &Device) -> ExpertWeights {
        // [hidden 3, neurons 5] gate/up, [5, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            burn::module::Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, 5]), up: t(2.0, [3, 5]), down: t(4.0, [5, 3]), act: Activation::Silu }
    }

    fn order() -> Arc<Order> {
        Arc::new(Order::new(vec![super::super::skip::Group { width: 5, order: vec![3, 0, 4] }]).expect("a sound order"))
    }

    fn tier() -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 }
    }

    /// One decode step of a toy layer: the expert adds to the residual
    /// stream, and the token's key/value stand-in — derived from the
    /// hidden state alone, as attention's are — is appended to the
    /// cache. Returns the new hidden state.
    fn step(expert: &Switching, hidden: &[f32], kv: &mut Vec<Vec<f32>>) -> Vec<f32> {
        let out = expert.run(hidden, 1, 3);
        let next: Vec<f32> = hidden.iter().zip(&out).map(|(h, o)| h + o).collect();
        kv.push(next.clone());
        next
    }

    #[test]
    fn switching_mid_answer_leaves_the_cache_and_level_zero_restores_the_original() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device), order());
        let level = Level::new(0.0);
        let expert = Switching::new(w.clone(), Arc::clone(&order), 0, level.clone(), device.clone(), tier()).expect("a switching expert");
        assert_eq!(expert.snapshot().gate.id, w.gate.id, "level 0 is the original parameters");

        // Six tokens; the level rises after the second and returns to
        // 0 after the fourth.
        let start = [0.5, -1.0, 2.0];
        let mut kv = Vec::new();
        let mut hidden = start.to_vec();
        let mut levels = Vec::new();
        for token in 0..6 {
            match token {
                2 => level.set_checked(&order, 0.4).expect("a level that empties nothing"),
                4 => level.set(0.0),
                _ => {}
            }
            levels.push(expert.level());
            hidden = step(&expert, &hidden, &mut kv);
        }
        assert_eq!(levels, [0.0, 0.0, 0.4, 0.4, 0.0, 0.0], "a switch lands on the next token");

        // The cache of the switched run: every entry is `hidden`-wide
        // whatever the level, and the entries from before the switch
        // are exactly what a never-switched run cached — nothing
        // already cached was invalidated or rewritten.
        assert!(kv.iter().all(|entry| entry.len() == 3), "cache entries keep their shape at every level");
        let plain_level = Level::new(0.0);
        let plain = Switching::new(w.clone(), Arc::clone(&order), 0, plain_level, device.clone(), tier()).expect("a switching expert");
        let mut plain_kv = Vec::new();
        let mut plain_hidden = start.to_vec();
        for _ in 0..2 {
            plain_hidden = step(&plain, &plain_hidden, &mut plain_kv);
        }
        assert_eq!(kv[..2], plain_kv[..], "pre-switch cache entries stand");

        // The switched tokens computed the narrowed expert on the
        // hidden state they were given, and the tokens after the
        // return to 0 computed the original on theirs — bit for bit,
        // checked by replaying each step from its cached predecessor.
        let narrowed = narrow(&w, &order.kept(0, 0.4)).expect("narrows");
        for token in 0..6 {
            let before = if token == 0 { start.to_vec() } else { kv[token - 1].clone() };
            let weights = if (2..4).contains(&token) { &narrowed } else { &w };
            let xt = Tensor::<2>::from_data(TensorData::new(before.clone(), [1, 3]), &device);
            let out = weights.swiglu(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("read back");
            let want: Vec<f32> = before.iter().zip(&out).map(|(h, o)| h + o).collect();
            assert_eq!(kv[token], want, "token {token} at level {}", levels[token]);
        }
        assert_eq!(expert.snapshot().gate.id, w.gate.id, "back at 0, the original parameters again");
    }

    #[test]
    fn a_switch_is_shared_and_an_emptying_level_is_refused() {
        let device = crate::backend::cpu_device();
        let order = Arc::new(Order::new(vec![super::super::skip::Group { width: 5, order: vec![3, 0, 4, 1, 2] }]).expect("a sound order"));
        let level = Level::new(0.0);
        let expert = Switching::new(weights(&device), Arc::clone(&order), 0, level.clone(), device.clone(), tier()).expect("a switching expert");
        let copy = expert.copy_to(&device).expect("copies");
        level.set(0.4);
        assert_eq!(expert.snapshot().gate.val().dims(), [3, 3], "two of five off");
        assert_eq!(copy.run(&[0.5, -1.0, 2.0], 1, 3), expert.run(&[0.5, -1.0, 2.0], 1, 3), "the copy switched with it");
        assert!(level.set_checked(&order, 1.0).is_err(), "a level that empties the group");
        assert_eq!(level.get(), 0.4, "a refused switch leaves the level standing");
        level.set(f32::NAN);
        assert_eq!(level.get(), 0.0, "NaN is held to the original");
        assert!(Switching::new(weights(&device), order, 0, Level::new(1.0), device, tier()).is_err(), "starting emptied is refused at load");
    }
}
