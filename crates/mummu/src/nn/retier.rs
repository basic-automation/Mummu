//! mummu-serve's re-tiering of a pack-loaded pool: experts are read from a
//! pack at a precision per device tier, and a unit changes tier by being
//! read again ([`Reloading`]). GGUF models do not use it: their experts have
//! one home and [`super::placement`] decides which are copied to a device.

use std::sync::Arc;

use super::{ExpertExec, ExpertPool};
use crate::tier::{ExpertCost, Tier, TierDevice, TierPlan};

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
            persist_hits(id, hits);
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
        if !worth_retier(now, after) {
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

/// A pack-backed pool's tiers: the plan it holds and how a unit is rebuilt
/// at another one.
pub struct Reloading {
    pub retier: Retier,
    loader: Loader,
}

impl std::fmt::Debug for Reloading {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reloading").field("retier", &self.retier).finish_non_exhaustive()
    }
}

/// `(layer, index)` of every unit, flat layer-major (rows may be ragged).
fn units(pool: &ExpertPool) -> Vec<(usize, usize)> {
    (0..pool.num_layers()).flat_map(|l| (0..pool.row_len(l)).map(move |e| (l, e))).collect()
}

impl Reloading {
    /// `retier` is the plan the pool was loaded with, `loader` rebuilds a
    /// unit at a new tier.
    #[must_use]
    pub fn new(retier: Retier, loader: Loader) -> Self {
        Self { retier, loader }
    }

    /// One controller pass over `hits`: re-plan and apply what is worth it.
    ///
    /// # Errors
    /// The planner or the loader fails (the moves before it stay applied).
    pub fn step(&mut self, pool: &ExpertPool, hits: &[u64]) -> Result<Option<Moves>, String> {
        let Some(m) = self.retier.plan_moves(hits)? else { return Ok(None) };
        let us = units(pool);
        for (n, &(flat, tier)) in m.moves.iter().enumerate() {
            let Some(&(l, e)) = us.get(flat) else { continue };
            let next = (self.loader)(l, e, tier).map_err(|err| format!("after {n} moves: {err}"))?;
            drop(pool.swap(l, e, next));
        }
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

/// Minimum predicted speed-up before a re-tier moves anything.
pub const RETIER_MIN_GAIN: f64 = 1.5;

/// Re-tier hysteresis: move only when the predicted gain is at least
/// [`RETIER_MIN_GAIN`] (cost before / cost after).
#[must_use]
pub fn worth_retier(cost_now: f64, cost_next: f64) -> bool {
    cost_next > 0.0 && cost_now / cost_next >= RETIER_MIN_GAIN
}

/// Add `fresh` hits to what is persisted under `id`.
fn persist_hits(id: &str, fresh: &[u64]) {
    let key = format!("hotness-{id}");
    let mut saved: Vec<u64> = crate::persist::read(&key)
        .and_then(|j| serde_json::from_str(&j).ok())
        .filter(|v: &Vec<u64>| v.len() == fresh.len())
        .unwrap_or_else(|| vec![0; fresh.len()]);
    saved.iter_mut().zip(fresh).for_each(|(s, f)| *s = s.saturating_add(*f));
    if let Ok(j) = serde_json::to_string(&saved) {
        crate::persist::write(&key, &j);
    }
}

impl ExpertPool {
    /// Re-tier this pool from now on with `r`.
    pub fn attach_retier(&self, r: Reloading) {
        *self.retier.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
    }

    /// The re-tier controller: call after each request. Folds the routing
    /// hits since the last call into the hotness and applies the moves
    /// worth making. No-op for a pool without tiers.
    ///
    /// # Errors
    /// The planner or the loader fails.
    pub fn retier_step(&self) -> Result<Option<Moves>, String> {
        let mut g = self.retier.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(p) = g.as_mut() else { return Ok(None) };
        let hits = self.take_hits();
        p.step(self, &hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tier::{DeviceClass, Precision};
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
        let r = setup();
        let rows: Vec<Vec<Arc<dyn ExpertExec>>> = vec![r.plan.tiers.iter().map(|&t| Arc::new(Fake(t)) as Arc<dyn ExpertExec>).collect()];
        let pool = ExpertPool::new(rows);
        let was: Vec<Tier> = r.plan.tiers.clone();
        pool.attach_retier(Reloading::new(r, Box::new(|_, _, t| Ok(Arc::new(Fake(t)) as Arc<dyn ExpertExec>))));
        let mut moved = 0;
        for _ in 0..8 {
            pool.hits_add(0, was.len() - 1, 1000);
            moved += pool.retier_step().unwrap().map_or(0, |m| m.moves.len());
        }
        assert!(moved > 0);
        let now: Vec<Tier> = (0..was.len()).map(|e| pool.get(0, e).tier()).collect();
        assert_ne!(now, was, "units were rebuilt at their new tier");
    }

    #[test]
    fn retier_needs_the_hysteresis_gain() {
        assert!(!worth_retier(1.4, 1.0));
        assert!(worth_retier(1.5, 1.0));
    }
}
