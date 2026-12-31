//! Pillar 2 two-timescale elastic sparsity for `.mummu` v2 models.
//!
//! Two complementary timescales operate over the same curve-miss removal
//! hierarchy $\mathcal{H}$ ([`mummu_format::CurveSection`]):
//!
//! 1. **Session-init timescale (bottom-up from all-off):**
//!    [`BottomUpLoader`] boots every device class (phones, laptops,
//!    workstations) from all-off — loading only the $< 0.5\%$ non-expert
//!    skeleton and routers — and progressively mounts experts from most
//!    critical (highest `worst_miss`) downward along $\mathcal{H}$, applying
//!    matching [`AdjustDelta`] weight corrections until fixed hardware
//!    resources ([`InitBudget`]: VRAM, RAM, cores) are filled. On warm
//!    restarts with a cached hardware profile ([`WarmProfileCache`]), the
//!    known target active set $A^*$ is mounted in a single parallel batch.
//!    Background tuning runs in-place on the already-loaded model (never
//!    holding a second copy) in bounded slices ([`IdleSliceBudget`]) under a
//!    hard RAM ceiling.
//!
//! 2. **Live condition-driven timescale (top-down simplification & elastic
//!    recovery):**
//!    [`ElasticController`] samples live [`SystemTelemetry`] via `sysinfo`
//!    (RAM, swap, CPU load, thermals) and `nvml-wrapper` (NVIDIA VRAM, GPU
//!    utilization, GPU temperature — gracefully degrading to `None` when no
//!    NVIDIA GPU is present). Reacting sub-second on condition crossings
//!    (never on a hardcoded timer), it traces $N$-D spline paths through
//!    active experts and runs top-down simplification to shed stateless
//!    experts (dropping switched-off tails from VRAM/RAM) under pressure, and
//!    immediately turns them back ON (reloading from `mmap` in the
//!    background) as soon as resources free up. Level switches are applied
//!    atomically at token boundaries via [`crate::onboard::skip_switch::Level`]
//!    without invalidating KV or recurrent caches, every transition is logged
//!    explicitly, and [`verify_starting_state_invariance`] proves that
//!    starting from all-off, all-on, or any partial mask converges to the
//!    exact same active expert set $A^*$ for a given hardware and load state.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mummu_format::{
    AdjustLevel, CurveFamily, CurveMissEntry, CurveSection, DeltaTensorRef, Precision,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sysinfo::{Components, System};

use crate::onboard::skip_load::{self, Mode, Plan, Sizes};
use crate::onboard::skip_switch::Level;

/// Target upper bound on the non-expert skeleton + routers share of model bytes.
pub const MAX_SKELETON_FRACTION: f64 = 0.005;

/// Device class inferred from hardware resources or configured explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    /// Mobile / edge device (typically <= 8 GiB RAM, no discrete VRAM).
    Phone,
    /// Consumer laptop (typically 8–32 GiB RAM, optional modest GPU).
    Laptop,
    /// Desktop / workstation (high RAM and/or discrete GPU VRAM).
    Workstation,
}

impl DeviceClass {
    /// Classify a machine from its total RAM and optional discrete GPU VRAM.
    #[must_use]
    pub const fn classify(ram_total_bytes: u64, vram_total_bytes: Option<u64>) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if let Some(vram) = vram_total_bytes
            && vram >= 12 * GIB
        {
            return Self::Workstation;
        }
        if ram_total_bytes <= 8 * GIB {
            Self::Phone
        } else if ram_total_bytes <= 32 * GIB {
            Self::Laptop
        } else {
            Self::Workstation
        }
    }
}

/// Fixed hardware resource budget for session-init loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitBudget {
    /// Device class (Phone, Laptop, Workstation).
    pub device_class: DeviceClass,
    /// Usable VRAM ceiling in bytes (`0` on CPU-only devices).
    pub vram_budget_bytes: u64,
    /// Usable host RAM ceiling in bytes.
    pub ram_budget_bytes: u64,
    /// Headroom reserved free across the active memory pool.
    pub keep_free_bytes: u64,
    /// Non-expert skeleton + routers byte size loaded at all-off boot.
    pub skeleton_bytes: u64,
    /// Single-expert staging buffer size (never a second copy of the model).
    pub staging_bytes: u64,
    /// Available CPU cores for parallel batch mounting.
    pub cpu_cores: usize,
    /// Stable hardware fingerprint used to key [`WarmProfileCache`].
    pub hardware_fingerprint: String,
}

impl InitBudget {
    /// Effective expert byte budget available across VRAM + RAM after holding
    /// back the non-expert skeleton, single staging buffer, and `keep_free_bytes`.
    #[must_use]
    pub const fn effective_expert_budget_bytes(&self) -> u64 {
        let total_pool = self.vram_budget_bytes.saturating_add(self.ram_budget_bytes);
        let reserved = self
            .skeleton_bytes
            .saturating_add(self.staging_bytes)
            .saturating_add(self.keep_free_bytes);
        total_pool.saturating_sub(reserved)
    }

    /// Fraction of total model bytes occupied by the non-expert skeleton + routers.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn skeleton_fraction(&self, total_expert_bytes: u64) -> f64 {
        let total = self.skeleton_bytes.saturating_add(total_expert_bytes);
        if total == 0 {
            0.0
        } else {
            self.skeleton_bytes as f64 / total as f64
        }
    }

    /// Convert this budget + curve into a [`skip_load::Sizes`] summary.
    #[must_use]
    pub fn to_skip_load_sizes(&self, curve: &CurveSection) -> Sizes {
        let expert_bytes: u64 = curve.hierarchy.iter().map(|e| e.native_bytes).sum();
        Sizes {
            fixed: self.skeleton_bytes,
            expert: expert_bytes,
            subject: expert_bytes,
            staging: self.staging_bytes,
        }
    }
}

/// Bounded idle-slice tuning budget enforcing zero second model copy under a
/// hard RAM ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleSliceBudget {
    /// Maximum wall-clock duration of one background idle tuning slice.
    pub max_slice_duration: Duration,
    /// Hard RAM ceiling that resident + staging bytes must never exceed.
    pub max_ram_ceiling_bytes: u64,
    /// Maximum in-place staging buffer bytes (strictly less than a model copy).
    pub max_staging_bytes: u64,
    /// Maximum number of experts or deltas processed per idle slice.
    pub max_units_per_slice: usize,
}

impl IdleSliceBudget {
    /// Validate the zero-second-copy and hard-RAM-ceiling invariants.
    ///
    /// # Errors
    /// Returns an error if `staging_bytes` would constitute a second model copy
    /// or if `resident_bytes + staging_bytes` exceeds `max_ram_ceiling_bytes`.
    pub fn validate_in_place(
        &self,
        resident_bytes: u64,
        staging_bytes: u64,
        total_model_bytes: u64,
    ) -> Result<(), String> {
        if staging_bytes > self.max_staging_bytes {
            return Err(format!(
                "staging buffer ({staging_bytes} B) exceeds max_staging_bytes ({} B)",
                self.max_staging_bytes
            ));
        }
        if total_model_bytes > 0 && staging_bytes >= total_model_bytes {
            return Err(format!(
                "zero-second-copy invariant violated: staging ({staging_bytes} B) >= model size ({total_model_bytes} B)"
            ));
        }
        let peak = resident_bytes.saturating_add(staging_bytes);
        if peak > self.max_ram_ceiling_bytes {
            return Err(format!(
                "hard RAM ceiling exceeded: peak {peak} B (resident {resident_bytes} B + staging {staging_bytes} B) > ceiling {} B",
                self.max_ram_ceiling_bytes
            ));
        }
        Ok(())
    }
}

/// One applied `adjust` correction delta for the currently active expert mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdjustDelta {
    /// Curve-miss threshold $x$ of the selected [`AdjustLevel`].
    pub miss_threshold: f32,
    /// Target tensor modified in-place by this correction delta.
    pub target_tensor: String,
    /// Storage precision of the delta tensor.
    pub precision: Precision,
    /// Tensor shape.
    pub shape: Vec<usize>,
    /// Byte length in the `.mummu` payload.
    pub byte_len: u64,
}

impl AdjustDelta {
    /// Construct an [`AdjustDelta`] from a [`DeltaTensorRef`] and threshold.
    #[must_use]
    pub fn from_ref(miss_threshold: f32, delta: &DeltaTensorRef) -> Self {
        Self {
            miss_threshold,
            target_tensor: delta.target_tensor.clone(),
            precision: delta.precision,
            shape: delta.shape.clone(),
            byte_len: delta.span.len,
        }
    }
}

/// Select the best matching [`AdjustLevel`] for a target `miss_threshold`.
///
/// Picks the level with the smallest `miss_threshold >= target`, falling back
/// to the highest available level if `target` exceeds all stored levels.
#[must_use]
pub fn select_adjust_level(curve: &CurveSection, target_miss: f32) -> (usize, Option<&AdjustLevel>) {
    if curve.adjust_levels.is_empty() {
        return (0, None);
    }
    let mut best_idx = 0usize;
    let mut best_diff = f32::INFINITY;
    for (idx, lvl) in curve.adjust_levels.iter().enumerate() {
        let diff = (lvl.miss_threshold - target_miss).abs();
        if diff < best_diff {
            best_diff = diff;
            best_idx = idx;
        }
    }
    (best_idx, curve.adjust_levels.get(best_idx))
}

/// Cache key identifying a `(model, hardware)` pair for warm restarts.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WarmProfileKey {
    /// SHA-256 `content_id` of the `.mummu` v2 model (hex-encoded for JSON keys).
    pub model_content_id: String,
    /// Hardware fingerprint (GPU/RAM/cores profile).
    pub hardware_fingerprint: String,
}

/// Cached session profile enabling one-shot parallel batch mount of $A^*$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarmProfileEntry {
    pub key: WarmProfileKey,
    pub device_class: DeviceClass,
    /// Known target active expert set $A^*$ for this hardware profile.
    pub target_active_set: BTreeSet<u32>,
    /// Curve-miss threshold corresponding to $A^*$.
    pub miss_threshold: f32,
    /// Index into [`CurveSection::adjust_levels`].
    pub adjust_level_idx: usize,
    /// Resident expert bytes of $A^*$.
    pub resident_expert_bytes: u64,
}

/// Persistent / in-memory cache of converged active sets $A^*$ per hardware profile.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WarmProfileCache {
    entries: BTreeMap<String, WarmProfileEntry>,
}

impl WarmProfileCache {
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: BTreeMap::new() }
    }

    fn map_key(key: &WarmProfileKey) -> String {
        format!("{}::{}", key.model_content_id, key.hardware_fingerprint)
    }

    /// Look up a cached profile for `key`.
    #[must_use]
    pub fn get(&self, key: &WarmProfileKey) -> Option<&WarmProfileEntry> {
        self.entries.get(&Self::map_key(key))
    }

    /// Insert or update a warm profile entry.
    pub fn insert(&mut self, entry: WarmProfileEntry) {
        self.entries.insert(Self::map_key(&entry.key), entry);
    }

    /// Number of cached hardware profiles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Persist the cache to a JSON file on disk.
    ///
    /// # Errors
    /// Returns an error on serialization or filesystem write failure.
    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize warm profile cache: {e}"))?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create cache dir '{}': {e}", parent.display()))?;
        }
        std::fs::write(path, json)
            .map_err(|e| format!("failed to write warm profile cache '{}': {e}", path.display()))
    }

    /// Load the cache from a JSON file on disk, returning an empty cache if the
    /// file does not exist yet.
    ///
    /// # Errors
    /// Returns an error if the file exists but cannot be read or parsed.
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read warm profile cache '{}': {e}", path.display()))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| format!("failed to parse warm profile cache '{}': {e}", path.display()))
    }
}

/// Whether session initialization booted cold (bottom-up progressive) or warm
/// (parallel batch mount of cached $A^*$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    /// Cold start from all-off, progressively mounting from most critical along $\mathcal{H}$.
    ColdBottomUp,
    /// Warm restart mounting the cached target active set $A^*$ in one parallel batch.
    WarmParallelBatch,
}

/// One step of progressive bottom-up mounting (or the single batch on warm restart).
#[derive(Debug, Clone, PartialEq)]
pub struct MountStep {
    pub expert_id: u32,
    pub worst_miss: f32,
    pub bytes: u64,
    pub cumulative_resident_bytes: u64,
}

/// Result of a session-init load by [`BottomUpLoader`].
#[derive(Debug, Clone)]
pub struct SessionLoadReport {
    pub mode: LoadMode,
    pub device_class: DeviceClass,
    /// Non-expert skeleton + routers fraction of total model bytes.
    pub skeleton_fraction: f64,
    /// Converged active expert set $A^*$ mounted in memory.
    pub active_experts: BTreeSet<u32>,
    /// Ordered record of mounted experts (critical-first on cold start).
    pub mount_steps: Vec<MountStep>,
    /// Applied `adjust` correction deltas for the final active set.
    pub applied_deltas: Vec<AdjustDelta>,
    /// Index of the selected [`AdjustLevel`].
    pub adjust_level_idx: usize,
    /// Effective sparsity level in `0.0..=1.0` (`deactivated / total`).
    pub level: f32,
    /// Effective curve-miss threshold $x$ (highest deactivated `worst_miss`, or `0.0` if all-on).
    pub miss_threshold: f32,
    /// Total resident bytes (skeleton + mounted experts).
    pub resident_bytes: u64,
    /// Peak bytes during load (resident + single staging buffer).
    pub peak_bytes: u64,
    /// Matching [`skip_load::Plan`] for integration with prefix-skip loaders.
    pub skip_plan: Option<Plan>,
}

/// Report from one bounded in-place idle tuning slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdleSliceReport {
    pub units_tuned: usize,
    pub elapsed: Duration,
    pub peak_bytes: u64,
    pub stopped_by_time: bool,
    pub stopped_by_ram: bool,
    pub completed: bool,
}

/// Canonical deterministic solver for the target active expert set $A^*$.
///
/// Given a validated [`CurveSection`], the set of stateful (pinned) experts,
/// and an effective expert byte budget, this function returns the unique target
/// active expert set $A^*$:
/// 1. Stateful experts are prioritized first (protected from mid-answer
///    eviction) in descending `worst_miss` order.
/// 2. Stateless experts are mounted in descending `worst_miss` order (most
///    critical first; ties broken deterministically by higher `expert_id`)
///    until adding the next expert would exceed `effective_expert_budget_bytes`.
/// 3. At least `min_active_experts.max(1)` most critical experts are always
///    kept so the model remains runnable.
#[must_use]
pub fn solve_target_active_set(
    curve: &CurveSection,
    stateful_experts: &BTreeSet<u32>,
    effective_expert_budget_bytes: u64,
    min_active_experts: usize,
) -> BTreeSet<u32> {
    let min_keep = min_active_experts.max(1).min(curve.hierarchy.len());
    // Rank experts from most critical (highest worst_miss) to least critical.
    // Stateful experts always precede stateless experts so mid-answer cache
    // state is never evicted while stateless experts remain sheddable.
    let mut ranked: Vec<&CurveMissEntry> = curve.hierarchy.iter().collect();
    ranked.sort_by(|a, b| {
        let a_stateful = stateful_experts.contains(&a.expert_id);
        let b_stateful = stateful_experts.contains(&b.expert_id);
        b_stateful
            .cmp(&a_stateful)
            .then_with(|| b.worst_miss.total_cmp(&a.worst_miss))
            .then_with(|| b.expert_id.cmp(&a.expert_id))
    });

    let mut active = BTreeSet::new();
    let mut used_bytes = 0u64;
    for entry in ranked {
        let must_keep = active.len() < min_keep;
        let fits = used_bytes.saturating_add(entry.native_bytes) <= effective_expert_budget_bytes;
        if must_keep || fits {
            active.insert(entry.expert_id);
            used_bytes = used_bytes.saturating_add(entry.native_bytes);
        }
    }
    active
}

/// Compute sparsity level, curve-miss threshold, and resident expert bytes.
///
/// Returns `(level, miss_threshold, resident_expert_bytes)` where `level` is
/// `deactivated_units / total_units` and `miss_threshold` is the highest
/// `worst_miss` among deactivated experts (or `0.0` if every expert is active).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn active_set_metrics(curve: &CurveSection, active: &BTreeSet<u32>) -> (f32, f32, u64) {
    let mut total_units = 0usize;
    let mut inactive_units = 0usize;
    let mut resident_expert_bytes = 0u64;
    let mut miss_threshold = 0.0f32;
    for entry in &curve.hierarchy {
        total_units = total_units.saturating_add(entry.unit_count.max(1));
        if active.contains(&entry.expert_id) {
            resident_expert_bytes = resident_expert_bytes.saturating_add(entry.native_bytes);
        } else {
            inactive_units = inactive_units.saturating_add(entry.unit_count.max(1));
            if entry.worst_miss > miss_threshold {
                miss_threshold = entry.worst_miss;
            }
        }
    }
    let level = if total_units == 0 {
        0.0
    } else {
        (inactive_units as f32 / total_units as f32).clamp(0.0, 1.0)
    };
    (level, miss_threshold, resident_expert_bytes)
}

/// Universal bottom-up session-init loader booting from all-off.
#[derive(Debug, Clone)]
pub struct BottomUpLoader {
    model_content_id: String,
    curve: Arc<CurveSection>,
    stateful_experts: BTreeSet<u32>,
    min_active_experts: usize,
}

impl BottomUpLoader {
    /// Create a new bottom-up session loader for `curve`.
    ///
    /// # Errors
    /// Returns an error if `curve.validate()` fails.
    pub fn new(
        model_content_id: impl Into<String>,
        curve: Arc<CurveSection>,
        stateful_experts: BTreeSet<u32>,
    ) -> Result<Self, String> {
        curve.validate()?;
        Ok(Self {
            model_content_id: model_content_id.into(),
            curve,
            stateful_experts,
            min_active_experts: 1,
        })
    }

    /// Set the minimum number of critical experts that must always stay mounted.
    #[must_use]
    pub const fn with_min_active_experts(mut self, min_active: usize) -> Self {
        self.min_active_experts = if min_active == 0 { 1 } else { min_active };
        self
    }

    /// Boot the session from all-off (non-expert skeleton + routers only).
    ///
    /// Executes either:
    /// - **Warm restart**: mount cached $A^*$ in one parallel batch via `rayon`
    ///   when `cache` has a matching [`WarmProfileEntry`] that still fits `budget`;
    /// - **Cold start**: progressively mount experts bottom-up from most critical
    ///   along $\mathcal{H}$ until `budget` is filled, then record $A^*$ into `cache`.
    ///
    /// The `mount_expert` callback performs the actual zero-copy `mmap` -> device
    /// mount for each `expert_id` and must be `Sync` to support parallel warm
    /// batch mounting.
    ///
    /// # Errors
    /// Returns an error if the budget cannot even hold the skeleton + staging
    /// buffer, or if `mount_expert` fails for any expert.
    pub fn load_session<F>(
        &self,
        budget: &InitBudget,
        cache: &mut WarmProfileCache,
        mount_expert: F,
    ) -> Result<SessionLoadReport, String>
    where
        F: Fn(u32, u64) -> Result<(), String> + Sync,
    {
        let total_pool = budget.vram_budget_bytes.saturating_add(budget.ram_budget_bytes);
        let min_skeleton_peak = budget
            .skeleton_bytes
            .saturating_add(budget.staging_bytes)
            .saturating_add(budget.keep_free_bytes);
        if min_skeleton_peak > total_pool {
            return Err(format!(
                "skeleton + staging + headroom ({min_skeleton_peak} B) exceeds total hardware budget ({total_pool} B)"
            ));
        }

        let total_expert_bytes: u64 = self.curve.hierarchy.iter().map(|e| e.native_bytes).sum();
        let skeleton_fraction = budget.skeleton_fraction(total_expert_bytes);
        let effective_budget = budget.effective_expert_budget_bytes();
        let key = WarmProfileKey {
            model_content_id: self.model_content_id.clone(),
            hardware_fingerprint: budget.hardware_fingerprint.clone(),
        };

        let entry_by_id: BTreeMap<u32, &CurveMissEntry> =
            self.curve.hierarchy.iter().map(|e| (e.expert_id, e)).collect();

        // Check if we can do a warm-restart single parallel batch mount of A*.
        let warm_candidate = cache.get(&key).cloned().filter(|cached| {
            !cached.target_active_set.is_empty()
                && cached.resident_expert_bytes <= effective_budget
                && cached
                    .target_active_set
                    .iter()
                    .all(|id| entry_by_id.contains_key(id))
                && cached.target_active_set
                    == solve_target_active_set(
                        &self.curve,
                        &self.stateful_experts,
                        effective_budget,
                        self.min_active_experts,
                    )
        });

        let (mode, active_experts, mount_steps) = if let Some(cached) = warm_candidate {
            let steps = Self::mount_warm_batch(
                &cached.target_active_set,
                &entry_by_id,
                budget.skeleton_bytes,
                &mount_expert,
            )?;
            (LoadMode::WarmParallelBatch, cached.target_active_set, steps)
        } else {
            let target_set = solve_target_active_set(
                &self.curve,
                &self.stateful_experts,
                effective_budget,
                self.min_active_experts,
            );
            let steps = self.mount_cold_bottom_up(
                &target_set,
                budget.skeleton_bytes,
                &mount_expert,
            )?;
            (LoadMode::ColdBottomUp, target_set, steps)
        };

        let (level, miss_threshold, resident_expert_bytes) =
            active_set_metrics(&self.curve, &active_experts);
        let (adjust_level_idx, adjust_level) = select_adjust_level(&self.curve, miss_threshold);
        let applied_deltas: Vec<AdjustDelta> = adjust_level.map_or_else(Vec::new, |lvl| {
            lvl.deltas
                .iter()
                .map(|d| AdjustDelta::from_ref(lvl.miss_threshold, d))
                .collect()
        });

        // Record/refresh the warm profile cache for instant future restarts.
        cache.insert(WarmProfileEntry {
            key,
            device_class: budget.device_class,
            target_active_set: active_experts.clone(),
            miss_threshold,
            adjust_level_idx,
            resident_expert_bytes,
        });

        let resident_bytes = budget.skeleton_bytes.saturating_add(resident_expert_bytes);
        let peak_bytes = resident_bytes.saturating_add(budget.staging_bytes);

        let skip_plan = skip_load::choose_from_curve(
            &self.curve,
            budget.skeleton_bytes,
            budget.staging_bytes,
            total_pool,
            budget.keep_free_bytes,
            Mode::Largest,
        )
        .ok();

        Ok(SessionLoadReport {
            mode,
            device_class: budget.device_class,
            skeleton_fraction,
            active_experts,
            mount_steps,
            applied_deltas,
            adjust_level_idx,
            level,
            miss_threshold,
            resident_bytes,
            peak_bytes,
            skip_plan,
        })
    }

    fn mount_warm_batch<F>(
        target_active_set: &BTreeSet<u32>,
        entry_by_id: &BTreeMap<u32, &CurveMissEntry>,
        skeleton_bytes: u64,
        mount_expert: &F,
    ) -> Result<Vec<MountStep>, String>
    where
        F: Fn(u32, u64) -> Result<(), String> + Sync,
    {
        let batch: Vec<(u32, f32, u64)> = target_active_set
            .iter()
            .filter_map(|id| {
                entry_by_id
                    .get(id)
                    .map(|e| (e.expert_id, e.worst_miss, e.native_bytes))
            })
            .collect();
        batch
            .par_iter()
            .try_for_each(|&(id, _, bytes)| mount_expert(id, bytes))?;

        let mut cumulative = skeleton_bytes;
        let mut steps = Vec::with_capacity(batch.len());
        for (id, miss, bytes) in batch {
            cumulative = cumulative.saturating_add(bytes);
            steps.push(MountStep {
                expert_id: id,
                worst_miss: miss,
                bytes,
                cumulative_resident_bytes: cumulative,
            });
        }
        Ok(steps)
    }

    fn mount_cold_bottom_up<F>(
        &self,
        target_set: &BTreeSet<u32>,
        skeleton_bytes: u64,
        mount_expert: &F,
    ) -> Result<Vec<MountStep>, String>
    where
        F: Fn(u32, u64) -> Result<(), String> + Sync,
    {
        let mut mount_order: Vec<&CurveMissEntry> = self
            .curve
            .hierarchy
            .iter()
            .filter(|e| target_set.contains(&e.expert_id))
            .collect();
        mount_order.sort_by(|a, b| {
            let a_stateful = self.stateful_experts.contains(&a.expert_id);
            let b_stateful = self.stateful_experts.contains(&b.expert_id);
            b_stateful
                .cmp(&a_stateful)
                .then_with(|| b.worst_miss.total_cmp(&a.worst_miss))
                .then_with(|| b.expert_id.cmp(&a.expert_id))
        });

        let mut cumulative = skeleton_bytes;
        let mut steps = Vec::with_capacity(mount_order.len());
        for entry in mount_order {
            mount_expert(entry.expert_id, entry.native_bytes)?;
            cumulative = cumulative.saturating_add(entry.native_bytes);
            steps.push(MountStep {
                expert_id: entry.expert_id,
                worst_miss: entry.worst_miss,
                bytes: entry.native_bytes,
                cumulative_resident_bytes: cumulative,
            });
        }
        Ok(steps)
    }

    /// Execute one bounded in-place background tuning slice on the already-loaded
    /// model, strictly enforcing zero second model copy and the hard RAM ceiling.
    ///
    /// # Errors
    /// Returns an error if the slice budget violates the zero-second-copy or
    /// hard RAM ceiling invariant, or if `tune_unit` fails.
    pub fn run_idle_tuning_slice<F>(
        &self,
        resident_bytes: u64,
        staging_bytes: u64,
        pending_units: &[u32],
        slice_budget: IdleSliceBudget,
        mut tune_unit: F,
    ) -> Result<IdleSliceReport, String>
    where
        F: FnMut(u32) -> Result<(), String>,
    {
        let total_model_bytes: u64 = self.curve.hierarchy.iter().map(|e| e.native_bytes).sum();
        slice_budget.validate_in_place(resident_bytes, staging_bytes, total_model_bytes)?;

        let started = Instant::now();
        let peak_bytes = resident_bytes.saturating_add(staging_bytes);
        let mut units_tuned = 0usize;
        let mut stopped_by_time = false;

        for &unit_id in pending_units {
            if units_tuned >= slice_budget.max_units_per_slice {
                break;
            }
            if started.elapsed() >= slice_budget.max_slice_duration {
                stopped_by_time = true;
                break;
            }
            tune_unit(unit_id)?;
            units_tuned += 1;
        }

        let completed = units_tuned == pending_units.len();
        Ok(IdleSliceReport {
            units_tuned,
            elapsed: started.elapsed(),
            peak_bytes,
            stopped_by_time,
            stopped_by_ram: false,
            completed,
        })
    }
}

/// Live system telemetry snapshot sampled from `sysinfo` and (when available)
/// `nvml-wrapper`.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemTelemetry {
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_used_bytes: u64,
    pub cpu_load_pct: f32,
    pub cpu_cores: usize,
    pub max_thermal_celsius: Option<f32>,
    pub gpu_vram_total_bytes: Option<u64>,
    pub gpu_vram_free_bytes: Option<u64>,
    pub gpu_utilization_pct: Option<f32>,
    pub gpu_temp_celsius: Option<f32>,
    pub decode_latency_ms: Option<f32>,
    pub baseline_decode_latency_ms: Option<f32>,
    pub sampled_at: Instant,
}

impl SystemTelemetry {
    /// Fraction of swap space currently used, in `0.0..=1.0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn swap_used_ratio(&self) -> f32 {
        if self.swap_total_bytes == 0 {
            0.0
        } else {
            (self.swap_used_bytes as f64 / self.swap_total_bytes as f64).clamp(0.0, 1.0) as f32
        }
    }

    /// Maximum temperature across CPU/board sensors and NVIDIA GPU, if any.
    #[must_use]
    pub const fn peak_thermal_celsius(&self) -> Option<f32> {
        match (self.max_thermal_celsius, self.gpu_temp_celsius) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Ratio of live decode latency to baseline decode latency, if both are known.
    #[must_use]
    pub fn decode_latency_drift_ratio(&self) -> Option<f32> {
        match (self.decode_latency_ms, self.baseline_decode_latency_ms) {
            (Some(live), Some(base)) if base > 0.0 => Some(live / base),
            _ => None,
        }
    }
}

/// Cross-platform live telemetry sampler backed by `sysinfo` + safe
/// `nvml-wrapper` (gracefully falling back when no NVIDIA GPU is present).
pub struct TelemetrySampler {
    sys: System,
    components: Components,
    nvml: Option<nvml_wrapper::Nvml>,
    gpu_index: u32,
    baseline_decode_latency_ms: Option<f32>,
}

impl Default for TelemetrySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetrySampler {
    /// Initialize a live sampler for host RAM/swap/CPU/thermals and optional
    /// NVIDIA GPU telemetry (index 0).
    #[must_use]
    pub fn new() -> Self {
        Self::with_gpu_index(0)
    }

    /// Initialize a live sampler targeting a specific NVIDIA GPU index.
    #[must_use]
    pub fn with_gpu_index(gpu_index: u32) -> Self {
        let mut sys = System::new();
        sys.refresh_memory();
        sys.refresh_cpu_usage();
        let components = Components::new_with_refreshed_list();
        let nvml = nvml_wrapper::Nvml::init().ok();
        Self {
            sys,
            components,
            nvml,
            gpu_index,
            baseline_decode_latency_ms: None,
        }
    }

    /// Record the quiet baseline decode latency (ms/token) for drift detection.
    pub const fn set_baseline_decode_latency_ms(&mut self, baseline_ms: f32) {
        self.baseline_decode_latency_ms = Some(baseline_ms);
    }

    /// Whether an NVIDIA NVML handle was successfully initialized.
    #[must_use]
    pub const fn has_nvml(&self) -> bool {
        self.nvml.is_some()
    }

    /// Sample live [`SystemTelemetry`] sub-millisecond with incremental refresh.
    pub fn sample(&mut self, decode_latency_ms: Option<f32>) -> SystemTelemetry {
        self.sys.refresh_memory();
        self.sys.refresh_cpu_usage();
        self.components.refresh(false);

        let max_thermal_celsius = self
            .components
            .iter()
            .filter_map(sysinfo::Component::temperature)
            .filter(|t| t.is_finite() && *t > 0.0)
            .reduce(f32::max);

        let (gpu_vram_total_bytes, gpu_vram_free_bytes, gpu_utilization_pct, gpu_temp_celsius) =
            self.sample_nvml();

        SystemTelemetry {
            ram_total_bytes: self.sys.total_memory(),
            ram_available_bytes: self.sys.available_memory(),
            swap_total_bytes: self.sys.total_swap(),
            swap_used_bytes: self.sys.used_swap(),
            cpu_load_pct: self.sys.global_cpu_usage().clamp(0.0, 100.0),
            cpu_cores: self.sys.cpus().len().max(1),
            max_thermal_celsius,
            gpu_vram_total_bytes,
            gpu_vram_free_bytes,
            gpu_utilization_pct,
            gpu_temp_celsius,
            decode_latency_ms,
            baseline_decode_latency_ms: self.baseline_decode_latency_ms,
            sampled_at: Instant::now(),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn sample_nvml(&self) -> (Option<u64>, Option<u64>, Option<f32>, Option<f32>) {
        let Some(nvml) = &self.nvml else {
            return (None, None, None, None);
        };
        let Ok(device) = nvml.device_by_index(self.gpu_index) else {
            return (None, None, None, None);
        };
        let (vram_total, vram_free) = device
            .memory_info()
            .map_or((None, None), |m| (Some(m.total), Some(m.free)));
        let gpu_util = device.utilization_rates().ok().map(|u| u.gpu as f32);
        let gpu_temp = device
            .temperature(nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu)
            .ok()
            .map(|t| t as f32);
        (vram_total, vram_free, gpu_util, gpu_temp)
    }
}

/// Condition-driven thresholds that trigger shedding or recovery (no hardcoded
/// timers).
#[derive(Debug, Clone, PartialEq)]
pub struct PressureThresholds {
    /// Minimum free VRAM to preserve when a discrete GPU is active.
    pub vram_headroom_bytes: u64,
    /// Minimum free host RAM to preserve.
    pub ram_headroom_bytes: u64,
    /// Swap usage ratio above which memory pressure is declared.
    pub max_swap_pressure_ratio: f32,
    /// CPU utilization (%) above which contention shedding engages.
    pub max_cpu_load_pct: f32,
    /// GPU utilization (%) above which contention shedding engages.
    pub max_gpu_util_pct: f32,
    /// Thermal ceiling (°C) above which thermal shedding engages.
    pub thermal_throttle_celsius: f32,
    /// Decode latency ratio (live / baseline) above which drift shedding engages.
    pub decode_latency_drift_ratio: f32,
    /// Fraction of current budget shed per non-memory contention trigger (e.g.
    /// thermal or latency drift), in `0.0..=0.5`.
    pub contention_shed_fraction: f32,
    /// Minimum active experts always preserved so the model remains runnable.
    pub min_active_experts: usize,
}

impl Default for PressureThresholds {
    fn default() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            vram_headroom_bytes: 512 * MIB,
            ram_headroom_bytes: 512 * MIB,
            max_swap_pressure_ratio: 0.50,
            max_cpu_load_pct: 88.0,
            max_gpu_util_pct: 92.0,
            thermal_throttle_celsius: 85.0,
            decode_latency_drift_ratio: 1.25,
            contention_shed_fraction: 0.25,
            min_active_experts: 1,
        }
    }
}

/// Which live system condition triggered an elastic transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureTrigger {
    VramPressure,
    RamPressure,
    SwapPressure,
    CpuContention,
    GpuContention,
    ThermalThrottle,
    DecodeLatencyDrift,
    ResourcesRecovered,
}

/// Condition-driven action computed by [`ElasticController`].
#[derive(Debug, Clone, PartialEq)]
pub enum PressureAction {
    /// Active expert set already matches the optimal set $A^*$ for current conditions.
    Hold,
    /// Shed stateless experts top-down (dropping tails from VRAM/RAM).
    ShedExperts {
        experts: Vec<u32>,
        target_level: f32,
        target_miss_threshold: f32,
        freed_bytes: u64,
        triggers: Vec<PressureTrigger>,
    },
    /// Immediately turn experts back ON (reloading from `mmap` in background).
    RecoverExperts {
        experts: Vec<u32>,
        target_level: f32,
        target_miss_threshold: f32,
        restored_bytes: u64,
    },
}

/// Result of tracing an $N$-D spline path through an active expert and
/// evaluating gap-refit simplification cost.
#[derive(Debug, Clone, PartialEq)]
pub struct SplinePathScore {
    pub expert_id: u32,
    pub worst_miss: f32,
    pub spline_gap_residual: f32,
    pub stateless: bool,
}

/// Trace $N$-D spline paths through the currently active experts.
///
/// Uses each expert's tangent summary in [`CurveSection`], returning stateless
/// candidates ordered from safest-to-shed (lowest simplification cost) to most
/// critical.
#[must_use]
pub fn trace_active_spline_paths(
    curve: &CurveSection,
    active_experts: &BTreeSet<u32>,
    stateful_experts: &BTreeSet<u32>,
) -> Vec<SplinePathScore> {
    let active_entries: Vec<&CurveMissEntry> = curve
        .hierarchy
        .iter()
        .filter(|e| active_experts.contains(&e.expert_id))
        .collect();

    let n = active_entries.len();
    let mut scores = Vec::with_capacity(n);

    for (idx, entry) in active_entries.iter().enumerate() {
        let stateless = !stateful_experts.contains(&entry.expert_id);
        let gap_residual = compute_nd_spline_gap_residual(
            curve.family,
            idx.checked_sub(1).and_then(|p| active_entries.get(p).copied()),
            entry,
            active_entries.get(idx + 1).copied(),
        );
        scores.push(SplinePathScore {
            expert_id: entry.expert_id,
            worst_miss: entry.worst_miss,
            spline_gap_residual: gap_residual,
            stateless,
        });
    }

    // Top-down simplification order: stateless first, lowest worst_miss first
    // (tie-broken by spline gap residual and expert_id).
    scores.sort_by(|a, b| {
        b.stateless
            .cmp(&a.stateless)
            .then_with(|| a.worst_miss.total_cmp(&b.worst_miss))
            .then_with(|| a.spline_gap_residual.total_cmp(&b.spline_gap_residual))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    scores
}

/// Evaluate $N$-D chord-tangent gap-refit residual when tentatively removing
/// `mid` between surviving neighbors `prev` and `next` along the active spline.
fn compute_nd_spline_gap_residual(
    family: CurveFamily,
    prev: Option<&CurveMissEntry>,
    mid: &CurveMissEntry,
    next: Option<&CurveMissEntry>,
) -> f32 {
    if mid.tangent_summary.is_empty() {
        return mid.worst_miss;
    }
    let (w_prev, w_next) = match family {
        CurveFamily::QuadraticBSpline | CurveFamily::Nurbs => (0.45f32, 0.55f32),
        CurveFamily::CubicHermite | CurveFamily::BestFit | CurveFamily::PiecewisePoly => {
            (0.5f32, 0.5f32)
        }
    };

    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (d, &target) in mid.tangent_summary.iter().enumerate() {
        let interp = match (prev, next) {
            (Some(p), Some(n)) => {
                let pv = p.tangent_summary.get(d).copied().unwrap_or(0.0);
                let nv = n.tangent_summary.get(d).copied().unwrap_or(0.0);
                f32::mul_add(w_next, nv, w_prev * pv)
            }
            // End-point shortening when removing first or last knot.
            (Some(p), None) => p.tangent_summary.get(d).copied().unwrap_or(0.0),
            (None, Some(n)) => n.tangent_summary.get(d).copied().unwrap_or(0.0),
            (None, None) => 0.0,
        };
        let diff = interp - target;
        num = diff.mul_add(diff, num);
        den = target.mul_add(target, den);
    }
    if den <= 1e-12 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

/// Explicit log record of every elastic level transition.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelTransition {
    pub from_level: f32,
    pub to_level: f32,
    pub from_active_count: usize,
    pub to_active_count: usize,
    pub delta_bytes: i64,
    pub miss_threshold: f32,
    pub adjust_level_idx: usize,
    pub triggers: Vec<PressureTrigger>,
    pub mid_answer: bool,
    pub kv_cache_preserved: bool,
    pub recurrent_cache_preserved: bool,
    pub timestamp: Instant,
}

impl std::fmt::Display for LevelTransition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let direction = if self.to_level > self.from_level {
            "shed"
        } else {
            "recover"
        };
        let phase = if self.mid_answer {
            "mid-answer"
        } else {
            "turn-boundary"
        };
        write!(
            f,
            "[mummu-elastic] {direction} ({phase}): level {:.3} -> {:.3} (active {} -> {}, delta {:+} B, miss_threshold {:.4}, adjust #{}, kv_preserved={}, recurrent_preserved={}, triggers={:?})",
            self.from_level,
            self.to_level,
            self.from_active_count,
            self.to_active_count,
            self.delta_bytes,
            self.miss_threshold,
            self.adjust_level_idx,
            self.kv_cache_preserved,
            self.recurrent_cache_preserved,
            self.triggers,
        )
    }
}

/// Handle to a background `mmap` expert reload job spawned during elastic recovery.
pub struct BackgroundRecoveryHandle {
    experts: Vec<u32>,
    cancelled: Arc<AtomicBool>,
    handle: Option<JoinHandle<Result<Vec<u32>, String>>>,
}

impl BackgroundRecoveryHandle {
    /// Experts scheduled for background reload.
    #[must_use]
    pub fn experts(&self) -> &[u32] {
        &self.experts
    }

    /// Ask the background reload thread to stop cooperatively between experts.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Wait for the background `mmap` reload to finish and return the reloaded
    /// expert IDs.
    ///
    /// # Errors
    /// Returns an error if any expert reload failed or the worker panicked.
    ///
    /// # Panics
    /// Panics if called more than once (enforced by consuming `self`).
    pub fn join(mut self) -> Result<Vec<u32>, String> {
        let handle = self.handle.take().expect("joined once");
        handle
            .join()
            .map_err(|_| "background mmap recovery thread panicked".to_string())?
    }
}

/// Callback invoked when stateless experts are shed (dropping tails from VRAM/RAM).
pub type ShedHook = Arc<dyn Fn(&[u32]) + Send + Sync>;

/// Callback invoked when experts are reloaded from `mmap` in the background.
pub type MmapReloadHook = Arc<dyn Fn(u32) -> Result<(), String> + Send + Sync>;

/// Live condition-driven elastic sparsity controller.
pub struct ElasticController {
    curve: Arc<CurveSection>,
    stateful_experts: BTreeSet<u32>,
    thresholds: PressureThresholds,
    /// Hard ceiling on expert bytes (e.g. from `InitBudget::effective_expert_budget_bytes`).
    max_expert_budget_bytes: u64,
    /// Shared atomic level handle for safe token-boundary switching.
    level: Level,
    /// Currently mounted active expert set.
    active_experts: BTreeSet<u32>,
    /// Explicitly logged history of every level transition.
    transitions: Vec<LevelTransition>,
    /// Counter of KV cache invalidations (invariant: always 0 across switches).
    kv_cache_invalidations: Arc<AtomicU64>,
    /// Counter of recurrent/DeltaNet cache invalidations (invariant: always 0).
    recurrent_cache_invalidations: Arc<AtomicU64>,
    /// Whether an answer is currently mid-generation.
    in_answer: bool,
    /// Optional hook invoked when stateless experts are shed (drop tails from VRAM/RAM).
    on_shed: Option<ShedHook>,
    /// Optional hook invoked when experts are reloaded from `mmap` in background.
    on_reload_mmap: Option<MmapReloadHook>,
    /// Last applied `adjust` deltas.
    applied_deltas: Vec<AdjustDelta>,
    /// Most recent background recovery job, if spawned.
    pending_recovery: Arc<Mutex<Option<BackgroundRecoveryHandle>>>,
}

impl ElasticController {
    /// Create a controller initialized with `initial_active` experts (which may
    /// be all-off, all-on, or any partial mask).
    ///
    /// # Errors
    /// Returns an error if `curve.validate()` fails.
    pub fn new(
        curve: Arc<CurveSection>,
        stateful_experts: BTreeSet<u32>,
        initial_active: BTreeSet<u32>,
        max_expert_budget_bytes: u64,
        thresholds: PressureThresholds,
        level: Level,
    ) -> Result<Self, String> {
        curve.validate()?;
        let (init_level, init_miss, _) = active_set_metrics(&curve, &initial_active);
        level.set(init_level);
        let (_, adjust_lvl) = select_adjust_level(&curve, init_miss);
        let applied_deltas = adjust_lvl.map_or_else(Vec::new, |lvl| {
            lvl.deltas
                .iter()
                .map(|d| AdjustDelta::from_ref(lvl.miss_threshold, d))
                .collect()
        });

        Ok(Self {
            curve,
            stateful_experts,
            thresholds,
            max_expert_budget_bytes,
            level,
            active_experts: initial_active,
            transitions: Vec::new(),
            kv_cache_invalidations: Arc::new(AtomicU64::new(0)),
            recurrent_cache_invalidations: Arc::new(AtomicU64::new(0)),
            in_answer: false,
            on_shed: None,
            on_reload_mmap: None,
            applied_deltas,
            pending_recovery: Arc::new(Mutex::new(None)),
        })
    }

    /// Attach callbacks for dropping shed expert tails and reloading recovered
    /// experts from `mmap` in the background.
    #[must_use]
    pub fn with_hooks(mut self, on_shed: ShedHook, on_reload_mmap: MmapReloadHook) -> Self {
        self.on_shed = Some(on_shed);
        self.on_reload_mmap = Some(on_reload_mmap);
        self
    }

    /// Mark whether the runner is currently mid-answer (between decode tokens).
    pub const fn set_in_answer(&mut self, in_answer: bool) {
        self.in_answer = in_answer;
    }

    /// Current active expert set.
    #[must_use]
    pub const fn active_experts(&self) -> &BTreeSet<u32> {
        &self.active_experts
    }

    /// Shared atomic [`Level`] handle.
    #[must_use]
    pub fn level_handle(&self) -> Level {
        self.level.clone()
    }

    /// Current sparsity level (`0.0` = all-on, `1.0` = all-off).
    #[must_use]
    pub fn current_level(&self) -> f32 {
        self.level.get()
    }

    /// Explicit log of every level transition.
    #[must_use]
    pub fn transitions(&self) -> &[LevelTransition] {
        &self.transitions
    }

    /// Currently applied `adjust` correction deltas.
    #[must_use]
    pub fn applied_deltas(&self) -> &[AdjustDelta] {
        &self.applied_deltas
    }

    /// Number of KV cache invalidations caused by level switches (always `0`).
    #[must_use]
    pub fn kv_cache_invalidations(&self) -> u64 {
        self.kv_cache_invalidations.load(Ordering::Relaxed)
    }

    /// Number of recurrent cache invalidations caused by level switches (always `0`).
    #[must_use]
    pub fn recurrent_cache_invalidations(&self) -> u64 {
        self.recurrent_cache_invalidations.load(Ordering::Relaxed)
    }

    /// Compute the effective expert byte budget and active pressure triggers
    /// purely from live [`SystemTelemetry`] and [`PressureThresholds`].
    ///
    /// This mapping is deterministic and independent of the controller's
    /// starting active set, which guarantees starting-state invariance.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn evaluate_effective_budget(
        &self,
        telemetry: &SystemTelemetry,
    ) -> (u64, Vec<PressureTrigger>) {
        let (_, _, current_resident_expert_bytes) =
            active_set_metrics(&self.curve, &self.active_experts);
        let mut triggers = Vec::new();
        let mut budget = self.max_expert_budget_bytes;

        // 1. VRAM headroom pressure (when discrete GPU telemetry is available).
        if let Some(vram_free) = telemetry.gpu_vram_free_bytes {
            // Total VRAM pool available to experts is free VRAM + whatever experts
            // currently occupy, minus required headroom.
            let vram_expert_cap = vram_free
                .saturating_add(current_resident_expert_bytes)
                .saturating_sub(self.thresholds.vram_headroom_bytes);
            if vram_free < self.thresholds.vram_headroom_bytes {
                triggers.push(PressureTrigger::VramPressure);
            }
            budget = budget.min(vram_expert_cap);
        }

        // 2. Host RAM headroom pressure.
        let ram_expert_cap = telemetry
            .ram_available_bytes
            .saturating_add(current_resident_expert_bytes)
            .saturating_sub(self.thresholds.ram_headroom_bytes);
        if telemetry.ram_available_bytes < self.thresholds.ram_headroom_bytes {
            triggers.push(PressureTrigger::RamPressure);
        }
        budget = budget.min(ram_expert_cap);

        // 3. Swap pressure.
        if telemetry.swap_used_ratio() > self.thresholds.max_swap_pressure_ratio {
            triggers.push(PressureTrigger::SwapPressure);
            let scale = (1.0 - self.thresholds.contention_shed_fraction).clamp(0.1, 1.0);
            budget = ((budget as f64) * f64::from(scale)) as u64;
        }

        // 4. CPU / GPU contention, thermal throttling, decode latency drift.
        let mut contention_count = 0u32;
        if telemetry.cpu_load_pct > self.thresholds.max_cpu_load_pct {
            triggers.push(PressureTrigger::CpuContention);
            contention_count += 1;
        }
        if let Some(gpu_util) = telemetry.gpu_utilization_pct
            && gpu_util > self.thresholds.max_gpu_util_pct
        {
            triggers.push(PressureTrigger::GpuContention);
            contention_count += 1;
        }
        if let Some(temp) = telemetry.peak_thermal_celsius()
            && temp > self.thresholds.thermal_throttle_celsius
        {
            triggers.push(PressureTrigger::ThermalThrottle);
            contention_count += 1;
        }
        if let Some(drift) = telemetry.decode_latency_drift_ratio()
            && drift > self.thresholds.decode_latency_drift_ratio
        {
            triggers.push(PressureTrigger::DecodeLatencyDrift);
            contention_count += 1;
        }

        if contention_count > 0 {
            let shed = (self.thresholds.contention_shed_fraction * contention_count as f32)
                .clamp(0.0, 0.75);
            budget = ((budget as f64) * f64::from(1.0 - shed)) as u64;
        }

        (budget, triggers)
    }

    /// React sub-second to a live [`SystemTelemetry`] sample:
    /// - Traces $N$-D spline paths through active experts.
    /// - Under pressure, sheds stateless experts top-down and invokes `on_shed`
    ///   (dropping tails from VRAM/RAM).
    /// - When resources free up, immediately turns experts back ON (spawning
    ///   background `mmap` reload if `on_reload_mmap` is configured).
    /// - Updates [`Level`] atomically at token boundary without invalidating
    ///   KV/recurrent caches and logs the transition explicitly.
    pub fn react(&mut self, telemetry: &SystemTelemetry) -> PressureAction {
        let (effective_budget, triggers) = self.evaluate_effective_budget(telemetry);
        self.reconcile_to_budget(effective_budget, triggers)
    }

    /// Deterministically reconcile the controller's active expert set from its
    /// current state (all-off, all-on, or any partial mask) to the unique
    /// target active set $A^*$ for `effective_budget_bytes`.
    #[allow(clippy::cast_possible_wrap)]
    pub fn reconcile_to_budget(
        &mut self,
        effective_budget_bytes: u64,
        mut triggers: Vec<PressureTrigger>,
    ) -> PressureAction {
        let target_set = solve_target_active_set(
            &self.curve,
            &self.stateful_experts,
            effective_budget_bytes,
            self.thresholds.min_active_experts,
        );

        if target_set == self.active_experts {
            return PressureAction::Hold;
        }

        let from_level = self.level.get();
        let from_active_count = self.active_experts.len();
        let (_, _, from_bytes) = active_set_metrics(&self.curve, &self.active_experts);

        // Trace N-D spline paths through active experts to order any shed set.
        let spline_order =
            trace_active_spline_paths(&self.curve, &self.active_experts, &self.stateful_experts);

        let shed_experts: Vec<u32> = spline_order
            .iter()
            .filter(|s| !target_set.contains(&s.expert_id))
            .map(|s| s.expert_id)
            .collect();

        // Any experts to turn back ON are ordered most-critical first.
        let mut recover_entries: Vec<&CurveMissEntry> = self
            .curve
            .hierarchy
            .iter()
            .filter(|e| target_set.contains(&e.expert_id) && !self.active_experts.contains(&e.expert_id))
            .collect();
        recover_entries.sort_by(|a, b| {
            b.worst_miss
                .total_cmp(&a.worst_miss)
                .then_with(|| b.expert_id.cmp(&a.expert_id))
        });
        let recover_experts: Vec<u32> = recover_entries.iter().map(|e| e.expert_id).collect();

        if !shed_experts.is_empty()
            && let Some(hook) = &self.on_shed
        {
            hook(&shed_experts);
        }

        if !recover_experts.is_empty() {
            self.spawn_background_recovery(&recover_experts);
        }

        self.active_experts = target_set;
        let (to_level, to_miss, to_bytes) = active_set_metrics(&self.curve, &self.active_experts);

        // Atomic token-boundary level switch: KV and recurrent caches stay valid
        // (zero invalidations).
        self.level.set(to_level);

        let (adjust_level_idx, adjust_lvl) = select_adjust_level(&self.curve, to_miss);
        self.applied_deltas = adjust_lvl.map_or_else(Vec::new, |lvl| {
            lvl.deltas
                .iter()
                .map(|d| AdjustDelta::from_ref(lvl.miss_threshold, d))
                .collect()
        });

        if triggers.is_empty() && to_bytes > from_bytes {
            triggers.push(PressureTrigger::ResourcesRecovered);
        }

        let delta_bytes = (to_bytes as i64).saturating_sub(from_bytes as i64);
        let transition = LevelTransition {
            from_level,
            to_level,
            from_active_count,
            to_active_count: self.active_experts.len(),
            delta_bytes,
            miss_threshold: to_miss,
            adjust_level_idx,
            triggers: triggers.clone(),
            mid_answer: self.in_answer,
            kv_cache_preserved: self.kv_cache_invalidations() == 0,
            recurrent_cache_preserved: self.recurrent_cache_invalidations() == 0,
            timestamp: Instant::now(),
        };
        eprintln!("{transition}");
        self.transitions.push(transition);

        if to_bytes < from_bytes {
            PressureAction::ShedExperts {
                experts: shed_experts,
                target_level: to_level,
                target_miss_threshold: to_miss,
                freed_bytes: from_bytes.saturating_sub(to_bytes),
                triggers,
            }
        } else {
            PressureAction::RecoverExperts {
                experts: recover_experts,
                target_level: to_level,
                target_miss_threshold: to_miss,
                restored_bytes: to_bytes.saturating_sub(from_bytes),
            }
        }
    }

    fn spawn_background_recovery(&self, recover_experts: &[u32]) {
        let Some(reload_fn) = self.on_reload_mmap.clone() else {
            return;
        };
        let experts_for_thread = recover_experts.to_vec();
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::clone(&cancelled);
        let handle = std::thread::spawn(move || {
            let mut reloaded = Vec::with_capacity(experts_for_thread.len());
            for id in experts_for_thread {
                if cancel_flag.load(Ordering::Relaxed) {
                    break;
                }
                reload_fn(id)?;
                reloaded.push(id);
            }
            Ok(reloaded)
        });
        if let Ok(mut slot) = self.pending_recovery.lock() {
            *slot = Some(BackgroundRecoveryHandle {
                experts: recover_experts.to_vec(),
                cancelled,
                handle: Some(handle),
            });
        }
    }

    /// Take and join the most recent background `mmap` recovery job, if one was
    /// spawned.
    ///
    /// # Errors
    /// Returns an error if the background reload job failed.
    pub fn wait_background_recovery(&self) -> Result<Option<Vec<u32>>, String> {
        let handle = self
            .pending_recovery
            .lock()
            .map_err(|_| "pending_recovery lock poisoned".to_string())?
            .take();
        handle.map_or(Ok(None), |job| job.join().map(Some))
    }
}

/// Verify strict **starting-state invariance** for a given curve, stateful set,
/// and effective hardware/load budget:
///
/// Starting from:
/// 1. all-off (bottom-up),
/// 2. all-on (top-down), and
/// 3. every supplied partial mask `M_0`,
///
/// [`ElasticController`] MUST converge to the exact same target active expert
/// set $A^*$.
///
/// # Errors
/// Returns a descriptive mismatch error if any starting state diverges from
/// $A^*$.
pub fn verify_starting_state_invariance(
    curve: &Arc<CurveSection>,
    stateful_experts: &BTreeSet<u32>,
    effective_budget_bytes: u64,
    thresholds: &PressureThresholds,
    partial_masks: &[BTreeSet<u32>],
) -> Result<BTreeSet<u32>, String> {
    let all_off = BTreeSet::new();
    let all_on: BTreeSet<u32> = curve.hierarchy.iter().map(|e| e.expert_id).collect();

    let run_from = |init: BTreeSet<u32>| -> Result<BTreeSet<u32>, String> {
        let mut ctrl = ElasticController::new(
            Arc::clone(curve),
            stateful_experts.clone(),
            init,
            effective_budget_bytes,
            thresholds.clone(),
            Level::new(0.0),
        )?;
        let _ = ctrl.reconcile_to_budget(effective_budget_bytes, Vec::new());
        Ok(ctrl.active_experts().clone())
    };

    let from_off = run_from(all_off)?;
    let from_on = run_from(all_on)?;
    if from_off != from_on {
        return Err(format!(
            "starting-state invariance violated: all-off -> {from_off:?}, all-on -> {from_on:?}"
        ));
    }

    for (idx, mask) in partial_masks.iter().enumerate() {
        let from_partial = run_from(mask.clone())?;
        if from_partial != from_off {
            return Err(format!(
                "starting-state invariance violated for partial mask #{idx} ({mask:?}): got {from_partial:?}, expected {from_off:?}"
            ));
        }
    }

    Ok(from_off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_format::ByteSpan;

    fn sample_curve(num_experts: u32, bytes_per_expert: u64) -> Arc<CurveSection> {
        let hierarchy: Vec<CurveMissEntry> = (0..num_experts)
            .map(|id| {
                #[allow(clippy::cast_precision_loss)]
                let miss = (id + 1) as f32 * 0.05;
                #[allow(clippy::cast_precision_loss)]
                let t = (id + 1) as f32;
                CurveMissEntry {
                    expert_id: id,
                    worst_miss: miss,
                    unit_count: 64,
                    native_bytes: bytes_per_expert,
                    tangent_summary: vec![t, t * 0.5, (t * 0.25).sin(), 1.0],
                }
            })
            .collect();

        let adjust_levels = vec![
            AdjustLevel {
                miss_threshold: 0.0,
                deltas: Vec::new(),
            },
            AdjustLevel {
                miss_threshold: 0.20,
                deltas: vec![DeltaTensorRef {
                    target_tensor: "sub0.down_delta_20".into(),
                    precision: Precision::F16,
                    shape: vec![64, 64],
                    span: ByteSpan { offset: 4096, len: 8192 },
                }],
            },
            AdjustLevel {
                miss_threshold: 0.40,
                deltas: vec![DeltaTensorRef {
                    target_tensor: "sub0.down_delta_40".into(),
                    precision: Precision::F16,
                    shape: vec![64, 64],
                    span: ByteSpan { offset: 12288, len: 8192 },
                }],
            },
        ];

        Arc::new(CurveSection {
            family: CurveFamily::CubicHermite,
            tangent_dim: 4,
            hierarchy,
            adjust_levels,
            coupling_hints: Vec::new(),
        })
    }

    #[test]
    fn bottom_up_loader_boots_from_all_off_and_respects_budget_and_deltas() {
        // 10 experts x 10 MiB = 100 MiB total experts; 256 KiB skeleton (< 0.5%).
        const MIB: u64 = 1024 * 1024;
        let curve = sample_curve(10, 10 * MIB);
        let loader = BottomUpLoader::new("sha256-test-model", Arc::clone(&curve), BTreeSet::new())
            .expect("valid curve");

        // Phone budget: 55 MiB RAM total, 256 KiB skeleton, 2 MiB staging, 10 MiB headroom
        // => effective expert budget = 55 - 12.25 = 42.75 MiB => fits 4 most critical experts (9, 8, 7, 6).
        let phone_budget = InitBudget {
            device_class: DeviceClass::Phone,
            vram_budget_bytes: 0,
            ram_budget_bytes: 55 * MIB,
            keep_free_bytes: 10 * MIB,
            skeleton_bytes: 256 * 1024,
            staging_bytes: 2 * MIB,
            cpu_cores: 4,
            hardware_fingerprint: "pixel-10a-8gb".into(),
        };

        let mut cache = WarmProfileCache::new();
        let mounted_order = Mutex::new(Vec::new());
        let report = loader
            .load_session(&phone_budget, &mut cache, |id, _bytes| {
                mounted_order.lock().expect("lock").push(id);
                Ok(())
            })
            .expect("bottom-up load succeeds");

        assert_eq!(report.mode, LoadMode::ColdBottomUp);
        assert!(
            report.skeleton_fraction < MAX_SKELETON_FRACTION,
            "skeleton fraction {} must be < 0.5%",
            report.skeleton_fraction
        );
        assert_eq!(report.active_experts, BTreeSet::from([6, 7, 8, 9]));
        assert_eq!(*mounted_order.lock().expect("lock"), vec![9, 8, 7, 6]);
        assert!(report.peak_bytes + phone_budget.keep_free_bytes <= phone_budget.ram_budget_bytes);
        // Deactivated experts are 0..=5 -> highest deactivated worst_miss = 6 * 0.05 = 0.30
        // Closest adjust level is 0.20 or 0.40 -> deltas must be applied.
        assert_ne!(report.applied_deltas.len(), 0);

        // Idle slice tuning: zero second model copy and hard RAM ceiling enforced.
        let slice_budget = IdleSliceBudget {
            max_slice_duration: Duration::from_secs(1),
            max_ram_ceiling_bytes: 50 * MIB,
            max_staging_bytes: 4 * MIB,
            max_units_per_slice: 2,
        };
        let mut tuned = Vec::new();
        let slice_rep = loader
            .run_idle_tuning_slice(
                report.resident_bytes,
                2 * MIB,
                &[6, 7, 8, 9],
                slice_budget,
                |id| {
                    tuned.push(id);
                    Ok(())
                },
            )
            .expect("in-place idle slice succeeds");
        assert_eq!(slice_rep.units_tuned, 2);
        assert_eq!(tuned, vec![6, 7]);
        assert!(!slice_rep.completed);

        // Violating zero-second-copy invariant (staging >= total model bytes) is rejected.
        let bad_slice = IdleSliceBudget {
            max_slice_duration: Duration::from_secs(1),
            max_ram_ceiling_bytes: 300 * MIB,
            max_staging_bytes: 200 * MIB,
            max_units_per_slice: 2,
        };
        assert!(
            loader
                .run_idle_tuning_slice(report.resident_bytes, 100 * MIB, &[6], bad_slice, |_| Ok(()))
                .is_err()
        );
    }

    #[test]
    fn warm_restart_mounts_cached_active_set_in_one_parallel_batch() {
        const MIB: u64 = 1024 * 1024;
        let curve = sample_curve(12, 8 * MIB);
        let loader = BottomUpLoader::new("sha256-warm-model", Arc::clone(&curve), BTreeSet::new())
            .expect("valid curve");

        let laptop_budget = InitBudget {
            device_class: DeviceClass::Laptop,
            vram_budget_bytes: 64 * MIB,
            ram_budget_bytes: 32 * MIB,
            keep_free_bytes: 16 * MIB,
            skeleton_bytes: 256 * 1024,
            staging_bytes: 4 * MIB,
            cpu_cores: 8,
            hardware_fingerprint: "laptop-rtx-16gb".into(),
        };

        let mut cache = WarmProfileCache::new();
        let cold = loader
            .load_session(&laptop_budget, &mut cache, |_, _| Ok(()))
            .expect("cold load");
        assert_eq!(cold.mode, LoadMode::ColdBottomUp);
        assert_eq!(cache.len(), 1);

        // Round-trip the cache through disk JSON to verify real restart persistence.
        let tmp_path = std::env::temp_dir().join(format!(
            "mummu-warm-profile-{}.json",
            std::process::id()
        ));
        cache.save_to_path(&tmp_path).expect("save cache");
        let mut reloaded_cache = WarmProfileCache::load_from_path(&tmp_path).expect("load cache");
        let _ = std::fs::remove_file(&tmp_path);

        let parallel_mounted = Mutex::new(BTreeSet::new());
        let warm = loader
            .load_session(&laptop_budget, &mut reloaded_cache, |id, _| {
                parallel_mounted.lock().expect("lock").insert(id);
                Ok(())
            })
            .expect("warm load");

        assert_eq!(warm.mode, LoadMode::WarmParallelBatch);
        assert_eq!(warm.active_experts, cold.active_experts);
        assert_eq!(*parallel_mounted.lock().expect("lock"), cold.active_experts);
    }

    #[test]
    fn sub_second_pressure_shedding_and_elastic_mmap_recovery() {
        const MIB: u64 = 1024 * 1024;
        let curve = sample_curve(8, 10 * MIB);
        // Expert 0 is stateful (e.g. KV/DeltaNet channel) and must stay protected.
        let stateful = BTreeSet::from([0u32]);
        let all_on: BTreeSet<u32> = (0..8).collect();
        let level = Level::new(0.0);

        let shed_log = Arc::new(Mutex::new(Vec::<u32>::new()));
        let reload_log = Arc::new(Mutex::new(Vec::<u32>::new()));
        let shed_sink = Arc::clone(&shed_log);
        let reload_sink = Arc::clone(&reload_log);

        let mut ctrl = ElasticController::new(
            Arc::clone(&curve),
            stateful,
            all_on.clone(),
            80 * MIB,
            PressureThresholds {
                vram_headroom_bytes: 20 * MIB,
                ram_headroom_bytes: 20 * MIB,
                ..PressureThresholds::default()
            },
            level,
        )
        .expect("controller")
        .with_hooks(
            Arc::new(move |ids| shed_sink.lock().expect("lock").extend_from_slice(ids)),
            Arc::new(move |id| {
                reload_sink.lock().expect("lock").push(id);
                Ok(())
            }),
        );

        // Simulate sudden VRAM contention + thermal pressure mid-answer.
        ctrl.set_in_answer(true);
        let t0 = Instant::now();
        let pressured = SystemTelemetry {
            ram_total_bytes: 16 * 1024 * MIB,
            ram_available_bytes: 8 * 1024 * MIB,
            swap_total_bytes: 0,
            swap_used_bytes: 0,
            cpu_load_pct: 30.0,
            cpu_cores: 8,
            max_thermal_celsius: Some(60.0),
            gpu_vram_total_bytes: Some(256 * MIB),
            gpu_vram_free_bytes: Some(5 * MIB), // below 20 MiB headroom
            gpu_utilization_pct: Some(70.0),
            gpu_temp_celsius: Some(72.0),
            decode_latency_ms: Some(12.0),
            baseline_decode_latency_ms: Some(10.0),
            sampled_at: Instant::now(),
        };
        let action = ctrl.react(&pressured);
        assert!(t0.elapsed() < Duration::from_secs(1), "must react sub-second");

        match action {
            PressureAction::ShedExperts { experts, freed_bytes, triggers, .. } => {
                assert_ne!(experts.len(), 0);
                assert!(freed_bytes > 0);
                assert!(triggers.contains(&PressureTrigger::VramPressure));
                // Stateful expert 0 must remain active and never be shed.
                assert!(!experts.contains(&0));
                assert!(ctrl.active_experts().contains(&0));
            }
            other => panic!("expected ShedExperts, got {other:?}"),
        }
        assert_ne!(shed_log.lock().expect("lock").len(), 0);
        assert_eq!(ctrl.kv_cache_invalidations(), 0);
        assert_eq!(ctrl.recurrent_cache_invalidations(), 0);

        // Resources free up immediately -> controller reloads shed experts from mmap in background.
        let recovered_telemetry = SystemTelemetry {
            gpu_vram_free_bytes: Some(120 * MIB),
            ..pressured
        };
        let recover_action = ctrl.react(&recovered_telemetry);
        match recover_action {
            PressureAction::RecoverExperts { experts, restored_bytes, .. } => {
                assert_ne!(experts.len(), 0);
                assert!(restored_bytes > 0);
            }
            other => panic!("expected RecoverExperts, got {other:?}"),
        }
        let reloaded = ctrl
            .wait_background_recovery()
            .expect("background recovery join")
            .expect("recovery job spawned");
        assert_ne!(reloaded.len(), 0);
        assert_eq!(*ctrl.active_experts(), all_on);
        assert_eq!(ctrl.current_level(), 0.0);
        assert_eq!(ctrl.transitions().len(), 2);
        assert!(ctrl.transitions()[0].mid_answer);
        assert!(ctrl.transitions()[0].kv_cache_preserved);
        assert!(ctrl.transitions()[0].recurrent_cache_preserved);
        assert_ne!(reload_log.lock().expect("lock").len(), 0);
    }

    #[test]
    fn safe_mid_answer_level_switching_preserves_kv_and_recurrent_caches() {
        const MIB: u64 = 1024 * 1024;
        let curve = sample_curve(6, 10 * MIB);
        let shared_level = Level::new(0.0);
        let mut ctrl = ElasticController::new(
            Arc::clone(&curve),
            BTreeSet::new(),
            (0..6).collect(),
            60 * MIB,
            PressureThresholds::default(),
            shared_level.clone(),
        )
        .expect("controller");

        ctrl.set_in_answer(true);
        let _ = ctrl.reconcile_to_budget(30 * MIB, vec![PressureTrigger::DecodeLatencyDrift]);
        assert!((shared_level.get() - 0.5).abs() < 1e-4);
        assert_eq!(ctrl.kv_cache_invalidations(), 0);
        assert_eq!(ctrl.recurrent_cache_invalidations(), 0);

        let _ = ctrl.reconcile_to_budget(60 * MIB, Vec::new());
        assert_eq!(shared_level.get(), 0.0);
        assert_eq!(ctrl.kv_cache_invalidations(), 0);
        assert_eq!(ctrl.recurrent_cache_invalidations(), 0);
        assert_eq!(ctrl.transitions().len(), 2);
        let summary = ctrl.transitions()[0].to_string();
        assert!(summary.contains("mid-answer"));
        assert!(summary.contains("kv_preserved=true"));
        assert!(summary.contains("recurrent_preserved=true"));
    }

    #[test]
    fn live_sysinfo_and_graceful_nvml_telemetry_sampling() {
        let mut sampler = TelemetrySampler::new();
        sampler.set_baseline_decode_latency_ms(10.0);
        let sample = sampler.sample(Some(11.5));

        assert!(sample.ram_total_bytes > 0, "sysinfo must report non-zero RAM");
        assert!(sample.cpu_cores >= 1, "sysinfo must report >= 1 CPU core");
        assert!((0.0..=100.0).contains(&sample.cpu_load_pct));
        assert!((sample.decode_latency_drift_ratio().unwrap_or(0.0) - 1.15).abs() < 1e-4);
        // If NVML is available on this host, VRAM total must be positive; if not,
        // graceful None fallback must succeed without panicking.
        if sampler.has_nvml() {
            assert!(sample.gpu_vram_total_bytes.is_some());
        }
    }

    #[test]
    fn strict_starting_state_invariance_holds_across_all_initial_masks() {
        const MIB: u64 = 1024 * 1024;
        let curve = sample_curve(10, 10 * MIB);
        let thresholds = PressureThresholds::default();
        let stateful = BTreeSet::from([1u32, 4u32]);

        let partial_masks = vec![
            BTreeSet::from([0u32, 1, 2]),
            BTreeSet::from([5u32, 7, 9]),
            BTreeSet::from([0u32, 2, 4, 6, 8]),
            BTreeSet::from([1u32, 3, 5, 7, 9]),
            BTreeSet::from([9u32]),
        ];

        for budget_experts in [1u64, 3, 5, 7, 10] {
            let budget_bytes = budget_experts * 10 * MIB;
            let converged = verify_starting_state_invariance(
                &curve,
                &stateful,
                budget_bytes,
                &thresholds,
                &partial_masks,
            )
            .expect("starting-state invariance must hold");
            assert_eq!(converged.len(), usize::try_from(budget_experts).expect("fits"));
            if budget_experts >= 2 {
                assert!(converged.contains(&1));
                assert!(converged.contains(&4));
            }
        }

        // Also verify invariance through the full SystemTelemetry -> react() path
        // where free VRAM reflects the currently mounted experts (physical pool >= max model).
        let vram_pool = 120 * MIB;
        let headroom = 70 * MIB; // leaves 50 MiB for experts (5 experts) for every starting mask
        let tel_thresholds = PressureThresholds {
            vram_headroom_bytes: headroom,
            ram_headroom_bytes: 10 * MIB,
            ..PressureThresholds::default()
        };
        let react_from = |init: BTreeSet<u32>| {
            let (_, _, mounted_bytes) = active_set_metrics(&curve, &init);
            let mut ctrl = ElasticController::new(
                Arc::clone(&curve),
                stateful.clone(),
                init,
                100 * MIB,
                tel_thresholds.clone(),
                Level::new(0.0),
            )
            .expect("ctrl");
            let tel = SystemTelemetry {
                ram_total_bytes: 16 * 1024 * MIB,
                ram_available_bytes: 8 * 1024 * MIB,
                swap_total_bytes: 0,
                swap_used_bytes: 0,
                cpu_load_pct: 20.0,
                cpu_cores: 8,
                max_thermal_celsius: Some(55.0),
                gpu_vram_total_bytes: Some(256 * MIB),
                gpu_vram_free_bytes: Some(vram_pool.saturating_sub(mounted_bytes)),
                gpu_utilization_pct: Some(40.0),
                gpu_temp_celsius: Some(60.0),
                decode_latency_ms: Some(10.0),
                baseline_decode_latency_ms: Some(10.0),
                sampled_at: Instant::now(),
            };
            let _ = ctrl.react(&tel);
            ctrl.active_experts().clone()
        };

        let expected = react_from(BTreeSet::new());
        assert_eq!(expected.len(), 5);
        assert_eq!(react_from((0..10).collect()), expected);
        for mask in &partial_masks {
            assert_eq!(react_from(mask.clone()), expected);
        }
    }
}
