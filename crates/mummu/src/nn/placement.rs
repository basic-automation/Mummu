//! **One placement planner for every expert pool.**
//!
//! Every unit of an [`ExpertPool`] (a routed expert, a converted dense
//! cluster, a conv / LSTM expert, a file-backed bank) is assigned a tier —
//! a device (GPU VRAM, host RAM, its disk-backed home) at a precision — from
//! measured hotness and the memory each device has free
//! ([`crate::tier::plan_tiers`]). The plan is applied in one of two ways:
//!
//! - **staging** (every pool): a unit placed on a device other than its home
//!   is copied there ([`ExpertPool::stage_unit`], kept until re-planned) and
//!   the copy serves it; a unit placed home is evicted back. This is what
//!   hot/cold placement, host-staged clusters and multi-device expert tiers
//!   all are.
//! - **reloading** (pools loaded from a pack): a `loader` builds the unit at
//!   its new tier and the pool hot-swaps it.
//!
//! After each request the pool's routing hits are folded into a smoothed
//! hotness (persisted, so the next load starts from it), the planner
//! re-plans, and a bounded batch of moves is applied once the predicted gain
//! clears [`ExpertPool::worth_retier`]'s hysteresis — the runtime
//! controller, the same for every pool ([`ExpertPool::placement_step`]).
//!
//! Whether placement is on, and on which devices, is [`crate::auto`]'s
//! decision ([`crate::auto::placement_knob`]); nothing here reads a flag.

use std::sync::Arc;

use burn::tensor::Device;

use super::{ExpertExec, ExpertPool};
use crate::tier::{DeviceClass, ExpertCost, Precision, Tier, TierDevice, TierPlan};

/// EMA weight of one request's hits in the smoothed hotness.
pub const HOTNESS_ALPHA: f64 = 0.3;

/// Moves applied per pass; the rest wait for the following passes.
pub const MAX_MOVES: usize = 16;

/// The planner state a live pool is re-tiered against.
#[derive(Debug, Clone)]
pub struct Retier {
    pub devices: Vec<TierDevice>,
    pub costs: Vec<ExpertCost>,
    /// Smoothed hotness, one per unit (flat, layer-major).
    pub hotness: Vec<f64>,
    /// The plan the pool currently holds.
    pub plan: TierPlan,
    /// Persistence id for the raw hits (`None`: not persisted).
    pub id: Option<String>,
}

/// One pass's moves: `(flat unit, new tier)`, plus how many the bound left
/// pending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moves {
    pub moves: Vec<(usize, Tier)>,
    pub pending: usize,
}

/// Persisted hotness for `id` as planner input (normalized to sum 1), when
/// it has `n` entries.
#[must_use]
pub fn saved_hotness(id: &str, n: usize) -> Option<Vec<f64>> {
    let v: Vec<u64> = crate::persist::read(&format!("hotness-{id}"))
        .and_then(|j| serde_json::from_str(&j).ok())
        .filter(|v: &Vec<u64>| v.len() == n)?;
    let total: u64 = v.iter().sum();
    (total > 0).then(|| v.iter().map(|&h| h as f64 / total as f64).collect())
}

/// Predicted per-token cost of `tier` for a unit of `hotness`: its bytes at
/// that level over the device's speed rank.
fn cost(devices: &[TierDevice], c: &ExpertCost, hotness: f64, tier: Tier) -> f64 {
    let bytes = c.bytes.get(&tier.precision).copied().unwrap_or(0) as f64;
    let speed = devices.get(tier.device).map_or(1, |d| d.speed.max(1));
    hotness * bytes / f64::from(speed)
}

impl Retier {
    /// Fold `hits` in, re-plan, and return the moves worth making (`None`:
    /// nothing moves, or the gain does not clear the hysteresis). The moves
    /// are recorded on `self.plan`.
    ///
    /// # Errors
    /// The planner fails (no devices, a unit fits nowhere).
    pub fn plan_moves(&mut self, hits: &[u64]) -> Result<Option<Moves>, String> {
        if let Some(id) = &self.id {
            let _ = ExpertPool::persist_hits(id, hits);
        }
        crate::tier::smooth_hotness(&mut self.hotness, hits, HOTNESS_ALPHA);
        let next = crate::tier::plan_tiers(&self.devices, &self.costs, &self.hotness)?;
        let mut moves = self.plan.diff(&next);
        if moves.is_empty() {
            return Ok(None);
        }
        let h = |i: usize| self.hotness.get(i).copied().unwrap_or(0.0);
        let (now, after) = moves.iter().fold((0.0, 0.0), |(a, b), &(i, t)| {
            let c = &self.costs[i];
            (a + cost(&self.devices, c, h(i), self.plan.tiers[i]), b + cost(&self.devices, c, h(i), t))
        });
        if !ExpertPool::worth_retier(now, after) {
            return Ok(None);
        }
        let pending = moves.len().saturating_sub(MAX_MOVES);
        moves.truncate(MAX_MOVES);
        for &(i, t) in &moves {
            self.plan.tiers[i] = t;
        }
        Ok(Some(Moves { moves, pending }))
    }
}

/// Builds a unit `(layer, index)` at a tier (pack-backed pools).
pub type Loader = Box<dyn FnMut(usize, usize, Tier) -> Result<Arc<dyn ExpertExec>, String> + Send>;

/// One tier the planner may use.
#[derive(Debug, Clone)]
pub struct PlaceDevice {
    pub tier: TierDevice,
    /// Where a unit placed here is staged; `None`: the unit's home (where
    /// its executor already lives — RAM, or its disk-backed bank).
    pub device: Option<Device>,
}

/// A pool's placement: the planner state, the device of each tier, and
/// how a move is applied.
pub struct Placement {
    pub retier: Retier,
    devices: Vec<Option<Device>>,
    loader: Option<Loader>,
}

impl std::fmt::Debug for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Placement").field("retier", &self.retier).field("reloads", &self.loader.is_some()).finish()
    }
}

/// `(layer, index)` of every unit, flat layer-major (rows may be ragged).
fn units(pool: &ExpertPool) -> Vec<(usize, usize)> {
    (0..pool.num_layers()).flat_map(|l| (0..pool.row_len(l)).map(move |e| (l, e))).collect()
}

/// The label precision staged plans use: a staged copy keeps its unit's
/// own stored precision, so the planner sees one rung per device.
const STAGE_RUNG: Precision = Precision::F32;

impl Placement {
    /// Plan `pool` over `devices` by staging (every pool): costs are each
    /// unit's staged bytes, hotness the persisted hits under `id` (uniform
    /// when none). The plan is applied at once.
    ///
    /// # Errors
    /// The planner fails (no devices, a unit fits nowhere).
    pub fn staged(pool: &ExpertPool, devices: Vec<PlaceDevice>, id: Option<String>) -> Result<Self, String> {
        let us = units(pool);
        let costs: Vec<ExpertCost> = us
            .iter()
            .map(|&(l, e)| ExpertCost { bytes: [(STAGE_RUNG, pool.home(l, e).stage_bytes().max(1))].into() })
            .collect();
        let tiers: Vec<TierDevice> = devices
            .iter()
            .map(|d| TierDevice { ladder: vec![STAGE_RUNG], ..d.tier.clone() })
            .collect();
        let hotness = id.as_deref().and_then(|i| saved_hotness(i, us.len())).unwrap_or_default();
        let plan = crate::tier::plan_tiers(&tiers, &costs, &hotness)?;
        let mut p = Self {
            retier: Retier { devices: tiers, costs, hotness, plan, id },
            devices: devices.into_iter().map(|d| d.device).collect(),
            loader: None,
        };
        let all: Vec<(usize, Tier)> = p.retier.plan.tiers.iter().copied().enumerate().collect();
        p.apply(pool, &all)?;
        Ok(p)
    }

    /// A pack-backed pool's placement: `retier` is the plan it was loaded
    /// with, `loader` rebuilds a unit at a new tier.
    #[must_use]
    pub fn reloading(retier: Retier, loader: Loader) -> Self {
        let n = retier.devices.len();
        Self { retier, devices: vec![None; n], loader: Some(loader) }
    }

    /// Apply `moves` to `pool`. Returns how many moved.
    ///
    /// # Errors
    /// The loader fails (the moves before it stay applied).
    pub fn apply(&mut self, pool: &ExpertPool, moves: &[(usize, Tier)]) -> Result<usize, String> {
        let us = units(pool);
        for (n, &(flat, tier)) in moves.iter().enumerate() {
            let Some(&(l, e)) = us.get(flat) else { continue };
            if let Some(load) = self.loader.as_mut() {
                let next = load(l, e, tier).map_err(|err| format!("after {n} moves: {err}"))?;
                drop(pool.swap(l, e, next));
                continue;
            }
            match self.devices.get(tier.device).cloned().flatten() {
                Some(dev) => {
                    pool.stage_unit(l, e, &dev, true);
                    pool.set_hot(l, e, true);
                }
                None => {
                    pool.set_hot(l, e, false);
                    pool.evict_unit(l, e);
                }
            }
        }
        Ok(moves.len())
    }

    /// One controller pass over `hits`: re-plan and apply what is worth it.
    ///
    /// # Errors
    /// The planner or the loader fails.
    pub fn step(&mut self, pool: &ExpertPool, hits: &[u64]) -> Result<Option<Moves>, String> {
        let Some(m) = self.retier.plan_moves(hits)? else { return Ok(None) };
        self.apply(pool, &m.moves)?;
        Ok(Some(m))
    }
}

/// Tier a dense FFN's clusters across devices one by one (rather than
/// placing whole layers)? Only when the FFN is **selective** — its pool runs
/// a tuned keep-fraction below 1 (or is routed): a dense layer touches every
/// cluster each token, so splitting it adds a device crossing and saves
/// nothing (measured 24.7 s/token clustered against 4.8 whole-layer on the
/// 27B). The serve-side placement asks this instead of a flag.
#[must_use]
pub const fn cluster_tiers(selective: bool) -> bool {
    selective
}

/// The two-tier staged plan every pool can use: `fast` (a device copies go
/// to, within `budget_bytes`) over the units' homes.
#[must_use]
pub fn fast_and_home(fast: Device, budget_bytes: u64) -> Vec<PlaceDevice> {
    let class = if crate::backend::is_flex(&fast) { DeviceClass::Cpu } else { DeviceClass::DiscreteGpu };
    vec![
        PlaceDevice {
            tier: TierDevice {
                name: "fast".into(),
                class,
                ladder: vec![STAGE_RUNG],
                preload_units: 0,
                budget_bytes,
                speed: 2,
            },
            device: Some(fast),
        },
        PlaceDevice {
            tier: TierDevice {
                name: "home".into(),
                class: DeviceClass::Cpu,
                ladder: vec![STAGE_RUNG],
                preload_units: 0,
                budget_bytes: u64::MAX,
                speed: 1,
            },
            device: None,
        },
    ]
}

impl ExpertPool {
    /// Attach `p` as this pool's placement (replacing and undoing any
    /// previous one).
    pub fn attach_placement(&self, p: Placement) {
        self.detach_placement();
        *self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(p);
    }

    /// Drop the placement: every staged unit goes home.
    pub fn detach_placement(&self) {
        let had = self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        if had.is_some_and(|p| p.loader.is_none()) {
            for (l, e) in units(self) {
                self.set_hot(l, e, false);
                self.evict_unit(l, e);
            }
        }
    }

    /// Take off the placement this pool was loaded with (its moves reload
    /// units); `None`, and nothing changed, for a staged one or none.
    pub fn take_loaded_placement(&self) -> Option<Placement> {
        let mut g = self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.as_ref().is_some_and(|p| p.loader.is_some()) { g.take() } else { None }
    }

    /// Is a placement attached?
    #[must_use]
    pub fn placed(&self) -> bool {
        self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
    }

    /// The runtime controller: call after each request. Folds the routing
    /// hits since the last call into the placement's hotness and applies the
    /// moves worth making. No-op without a placement.
    ///
    /// # Errors
    /// The planner or the loader fails.
    pub fn placement_step(&self) -> Result<Option<Moves>, String> {
        let mut g = self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(p) = g.as_mut() else { return Ok(None) };
        let hits = self.take_hits();
        p.step(self, &hits)
    }

    /// The current plan's tiers (`None`: no placement).
    #[must_use]
    pub fn placement_plan(&self) -> Option<TierPlan> {
        self.placement.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|p| p.retier.plan.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn dev(speed: u32, budget: u64) -> TierDevice {
        TierDevice {
            name: format!("d{speed}"),
            class: DeviceClass::Cpu,
            ladder: vec![Precision::Q8],
            preload_units: 0,
            budget_bytes: budget,
            speed,
        }
    }

    fn setup() -> Retier {
        let devices = vec![dev(10, 100), dev(1, 1_000)];
        let costs: Vec<ExpertCost> =
            (0..4).map(|_| ExpertCost { bytes: BTreeMap::from([(Precision::Q8, 100)]) }).collect();
        let hotness = vec![1.0, 0.0, 0.0, 0.0];
        let plan = crate::tier::plan_tiers(&devices, &costs, &hotness).unwrap();
        Retier { devices, costs, hotness, plan, id: None }
    }

    #[test]
    fn a_big_shift_moves_and_a_small_one_does_not() {
        let mut r = setup();
        assert_eq!(r.plan.tiers[0].device, 0, "the hot unit starts fast");
        assert!(r.plan_moves(&[10, 1, 1, 1]).unwrap().is_none());
        let mut moved = None;
        for _ in 0..8 {
            if let Some(m) = r.plan_moves(&[0, 0, 0, 100]).unwrap() {
                moved = Some(m);
                break;
            }
        }
        let m = moved.expect("a decisive shift re-tiers");
        assert!(m.moves.iter().any(|&(i, t)| i == 3 && t.device == 0), "{m:?}");
        assert_eq!(r.plan.tiers[3].device, 0);
    }

    struct Fake(Tier);
    impl ExpertExec for Fake {
        fn tier(&self) -> Tier {
            self.0
        }
        fn resident_bytes(&self) -> u64 {
            0
        }
        fn run(&self, _x: &[f32], _r: usize, _h: usize) -> Vec<f32> {
            Vec::new()
        }
    }

    #[test]
    fn reloading_moves_swap_slots() {
        let t0 = Tier { device: 1, precision: Precision::Q8 };
        let t1 = Tier { device: 0, precision: Precision::Q8 };
        let pool = ExpertPool::new(vec![
            (0..2).map(|_| Arc::new(Fake(t0)) as Arc<dyn ExpertExec>).collect(),
            (0..2).map(|_| Arc::new(Fake(t0)) as Arc<dyn ExpertExec>).collect(),
        ]);
        let mut p = Placement::reloading(setup(), Box::new(|_, _, t| Ok(Arc::new(Fake(t)) as Arc<dyn ExpertExec>)));
        let n = p.apply(&pool, &[(3, t1)]).unwrap();
        assert_eq!(n, 1);
        assert_eq!(pool.get(1, 1).tier(), t1);
        assert_eq!(pool.get(0, 0).tier(), t0);
    }

    fn weights(seed: f32, device: &Device) -> super::super::ExpertWeights {
        use burn::module::Param;
        use burn::tensor::{Tensor, TensorData};
        let t = |r: usize, c: usize, k: f32| {
            let v: Vec<f32> = (0..r * c).map(|i| ((i as f32 + k) * 0.37).sin() * 0.5).collect();
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new(v, [r, c]), (device, crate::backend::float_dtype(device))))
        };
        super::super::ExpertWeights { gate: t(4, 6, seed), up: t(4, 6, seed + 1.0), down: t(6, 4, seed + 2.0) }
    }

    #[test]
    fn staged_placement_never_changes_the_result() {
        let device = crate::backend::cpu_device();
        let tier = Tier { device: 0, precision: Precision::F32 };
        let pool = ExpertPool::new(vec![
            (0..3)
                .map(|e| Arc::new(super::super::DeviceExpert::new(weights(e as f32, &device), device.clone(), tier, 100)) as Arc<dyn ExpertExec>)
                .collect(),
        ]);
        assert!(pool.stageable());
        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.1 - 0.3).collect();
        let want: Vec<Vec<f32>> = (0..3).map(|e| pool.get(0, e).run(&x, 2, 4)).collect();
        // Room for one unit in the fast tier.
        let p = Placement::staged(&pool, fast_and_home(device.clone(), 150), None).unwrap();
        pool.attach_placement(p);
        let placed = (0..3).filter(|&e| pool.is_hot(0, e)).count();
        assert_eq!(placed, 1, "one unit fits the fast tier");
        assert_eq!(pool.staged_bytes(), 100);
        for e in 0..3 {
            assert_eq!(pool.get(0, e).run(&x, 2, 4), want[e], "unit {e} placed or not");
        }
        // Traffic on another unit: the controller follows it.
        for _ in 0..8 {
            pool.hits_add(0, 2, 100);
            let _ = pool.placement_step().unwrap();
        }
        assert!(pool.is_hot(0, 2), "the hot unit moved to the fast tier");
        assert_eq!(pool.get(0, 2).run(&x, 2, 4), want[2]);
        pool.detach_placement();
        assert_eq!(pool.staged_bytes(), 0, "detaching sends every unit home");
    }
}
