//! Unified $\text{MoE}^2$ VRAM expert cache, state-derived residency priority,
//! live hot-expert swaps, per-conversation cold eviction, and multi-GPU
//! sharding (`MultiDevicePool`).
//!
//! # Zero semantic `kind` tags
//!
//! Every `SubMoE` in a `.mummu` v2 graph — FFN, Attention/KV-heads,
//! DeltaNet/SSM, Vocab/Head, Lookup/PLE, Vision — competes in one shared VRAM
//! pool under a single value-per-byte score:
//!
//! $$\text{score}(e) = \frac{\text{hit\_rate}(e) \times \text{latency\_saved\_us}(e)}{\text{bytes}(e)}$$
//!
//! Residency protection is derived **solely** from [`mummu_format::StateSpec`]:
//! - [`StateSpec::Stateless`] experts stream and evict freely on any token.
//! - Stateful experts ([`StateSpec::KvCache`] and [`StateSpec::Recurrent`])
//!   carry elevated residency priority and are only added or dropped cleanly
//!   at [`EvictionBoundary::SessionInit`], between turns
//!   ([`EvictionBoundary::QuiescentBoundary`]), or via an explicit
//!   [`StateMigration`].
//!
//! # Pool accounting
//!
//! [`UnifiedExpertCache`] separates `bytes_in_use` (live payload bytes of
//! currently resident experts) from `bytes_held` (total slab bytes allocated
//! from the GPU driver, including reusable freed slabs sitting in the pool's
//! free list). Evicting an expert returns its slab to the free list without
//! over-counting; reusing a free slab increases `bytes_in_use` without
//! increasing `bytes_held`; releasing free slabs via
//! [`UnifiedExpertCache::reclaim_free_slabs`] returns them to the driver and
//! reduces `bytes_held`.
//!
//! # Hardware policy
//!
//! [`MultiDevicePool`] shards across $N$ discrete GPUs plus host RAM and the
//! `NVMe` third tier while enforcing the measured no-iGPU-for-1-token-decode
//! policy: [`DeviceKind::IntegratedGpu`] is strictly excluded from 1-token
//! decode and resident expert placement.

use std::collections::{HashMap, HashSet};

use mummu_format::StateSpec;
use mummu_num::f64_from_u64;

/// Default slab alignment (4 KiB, matching `.mummu` v2 page alignment).
pub const DEFAULT_SLAB_ALIGNMENT: u64 = 4096;

/// Default EMA smoothing factor for per-step hit-rate updates.
pub const DEFAULT_HIT_EMA_ALPHA: f64 = 0.10;

/// Default minimum value-per-byte gain ratio required to trigger a live swap.
pub const DEFAULT_SWAP_GAIN_RATIO: f64 = 1.05;

/// Structural key identifying one expert inside any `SubMoE`.
///
/// Zero semantic `kind` tags: all `SubMoE`s share one namespace keyed by
/// `(sub_moe_id, layer, expert_id)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub sub_moe_id: String,
    pub layer: usize,
    pub expert_id: usize,
}

impl ExpertKey {
    /// Construct a new expert key.
    #[must_use]
    pub fn new(sub_moe_id: impl Into<String>, layer: usize, expert_id: usize) -> Self {
        Self {
            sub_moe_id: sub_moe_id.into(),
            layer,
            expert_id,
        }
    }
}

/// Residency priority derived solely from [`mummu_format::StateSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResidencyClass {
    /// `StateSpec::Stateless`: stream and evict freely on any token.
    Stateless,
    /// `StateSpec::KvCache { .. }`: elevated residency priority; protected
    /// during active tokens.
    StatefulKv,
    /// `StateSpec::Recurrent { .. }`: elevated residency priority; protected
    /// during active tokens.
    StatefulRecurrent,
}

impl ResidencyClass {
    /// Derive residency priority purely from the structural [`StateSpec`].
    #[must_use]
    pub const fn from_state_spec(spec: &StateSpec) -> Self {
        match spec {
            StateSpec::Stateless => Self::Stateless,
            StateSpec::KvCache { .. } => Self::StatefulKv,
            StateSpec::Recurrent { .. } => Self::StatefulRecurrent,
        }
    }

    /// True if this expert holds cross-token state (KV cache or recurrent state).
    #[must_use]
    pub const fn is_stateful(self) -> bool {
        !matches!(self, Self::Stateless)
    }

    /// Coarse priority rank: stateful experts always outrank stateless ones.
    #[must_use]
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::Stateless => 0,
            Self::StatefulKv | Self::StatefulRecurrent => 1,
        }
    }
}

/// Execution lifecycle boundary governing whether stateful experts may be
/// added or evicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvictionBoundary {
    /// Inside an active decode step: only [`ResidencyClass::Stateless`]
    /// experts may be evicted or swapped.
    ActiveToken,
    /// Session initialization: stateful experts may be mounted or dropped
    /// before state is populated.
    SessionInit,
    /// Between turns: no token is in flight and stateful caches can be
    /// cleanly checkpointed or dropped.
    QuiescentBoundary,
}

impl EvictionBoundary {
    /// Whether an expert of `class` may be evicted at this boundary.
    #[must_use]
    pub const fn allows_eviction(self, class: ResidencyClass) -> bool {
        match class {
            ResidencyClass::Stateless => true,
            ResidencyClass::StatefulKv | ResidencyClass::StatefulRecurrent => {
                matches!(self, Self::SessionInit | Self::QuiescentBoundary)
            }
        }
    }
}

/// Physical storage tier where an expert's bytes currently reside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageTier {
    /// Resident on discrete GPU `id`.
    DiscreteGpu(usize),
    /// Resident in host RAM (pinned or pageable).
    HostRam,
    /// Backed by the `NVMe` third-tier disk cache.
    Nvme,
}

/// Explicit migration ticket authorizing a stateful expert to be dropped from
/// VRAM once its KV or recurrent state has been cleanly checkpointed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateMigration {
    pub key: ExpertKey,
    pub target_tier: StorageTier,
    pub state_checkpointed: bool,
}

/// One expert tracked by [`UnifiedExpertCache`].
#[derive(Debug, Clone, PartialEq)]
pub struct CacheEntry {
    pub key: ExpertKey,
    /// Live weight payload bytes of this expert.
    pub bytes: u64,
    /// Backing VRAM pool slab size (`>= bytes` when resident, `0` when evicted).
    pub slab_bytes: u64,
    /// Residency class derived solely from `StateSpec`.
    pub residency: ResidencyClass,
    /// Smoothed hit rate in `[0.0, 1.0]`.
    pub hit_rate: f64,
    /// Measured or estimated latency saved per hit (microseconds) when resident
    /// on GPU rather than streamed from host RAM / `NVMe`.
    pub latency_saved_us: f64,
    /// Cumulative hit count.
    pub total_hits: u64,
    /// Monotonic step index when this expert was last accessed.
    pub last_touch_step: u64,
    /// Per-conversation last-touch step (`conversation_id -> step`).
    pub conversation_last_touch: HashMap<u64, u64>,
    /// Whether this expert is currently resident in VRAM.
    pub resident: bool,
}

impl CacheEntry {
    /// Unified value-per-byte score shared across all `SubMoE`s:
    ///
    /// `score(e) = (hit_rate(e) * latency_saved_us(e)) / bytes(e)`
    #[must_use]
    pub fn value_per_byte(&self) -> f64 {
        if self.bytes == 0 {
            return 0.0;
        }
        let numer = self.hit_rate.max(0.0) * self.latency_saved_us.max(0.0);
        numer / f64_from_u64(self.bytes)
    }
}

/// Outcome of an admission attempt into [`UnifiedExpertCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmitOutcome {
    /// True if the expert is now resident in VRAM.
    pub admitted: bool,
    /// Experts evicted to make room for this admission.
    pub evicted: Vec<ExpertKey>,
}

/// One expert access observed during a decode/prefill step.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertAccess {
    pub key: ExpertKey,
    pub bytes: u64,
    pub state_spec: StateSpec,
    pub latency_saved_us: f64,
}

/// Observation passed to [`UnifiedExpertCache::follow_step`] for live
/// hot-expert swaps.
#[derive(Debug, Clone, PartialEq)]
pub struct StepObservation {
    pub step_index: u64,
    pub conversation_id: u64,
    pub activated: Vec<ExpertAccess>,
    pub boundary: EvictionBoundary,
    /// EMA weight in `(0.0, 1.0]` applied to `hit_rate` on each step.
    pub ema_alpha: f64,
    /// Minimum score ratio (`candidate / victim`) required to trigger a live swap.
    pub min_swap_gain_ratio: f64,
}

/// Plan / report returned by [`UnifiedExpertCache::follow_step`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SwapPlan {
    pub promoted: Vec<ExpertKey>,
    pub evicted: Vec<ExpertKey>,
    pub bytes_promoted: u64,
    pub bytes_freed: u64,
}

/// Report returned by [`UnifiedExpertCache::evict_conversation_idle`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EvictionReport {
    pub evicted: Vec<ExpertKey>,
    pub freed_payload_bytes: u64,
    pub bytes_in_use: u64,
    pub bytes_held: u64,
}

/// Unified $\text{MoE}^2$ VRAM cache for a single discrete GPU.
///
/// All `SubMoE` experts share this pool and compete under
/// [`CacheEntry::value_per_byte`], with stateful residency protected according
/// to [`StateSpec`] and [`EvictionBoundary`].
#[derive(Debug, Clone)]
pub struct UnifiedExpertCache {
    vram_budget_bytes: u64,
    slab_alignment: u64,
    entries: HashMap<ExpertKey, CacheEntry>,
    /// Live payload bytes of currently resident experts.
    bytes_in_use: u64,
    /// Total slab bytes currently held from the GPU driver (active slabs +
    /// reusable freed slabs).
    bytes_held: u64,
    /// Reusable freed slabs awaiting reuse or explicit reclamation.
    free_slabs: Vec<u64>,
}

impl UnifiedExpertCache {
    /// Create a new unified VRAM cache with the default 4 KiB slab alignment.
    #[must_use]
    pub fn new(vram_budget_bytes: u64) -> Self {
        Self::with_slab_alignment(vram_budget_bytes, DEFAULT_SLAB_ALIGNMENT)
    }

    /// Create a new unified VRAM cache with an explicit slab alignment.
    ///
    /// # Panics
    /// Panics if `slab_alignment == 0`.
    #[must_use]
    pub fn with_slab_alignment(vram_budget_bytes: u64, slab_alignment: u64) -> Self {
        assert!(slab_alignment > 0, "slab_alignment must be non-zero");
        Self {
            vram_budget_bytes,
            slab_alignment,
            entries: HashMap::new(),
            bytes_in_use: 0,
            bytes_held: 0,
            free_slabs: Vec::new(),
        }
    }

    /// Configured VRAM ceiling in bytes.
    #[must_use]
    pub const fn vram_budget_bytes(&self) -> u64 {
        self.vram_budget_bytes
    }

    /// Live payload bytes of currently resident experts.
    #[must_use]
    pub const fn bytes_in_use(&self) -> u64 {
        self.bytes_in_use
    }

    /// Total slab bytes currently held from the GPU driver (active slabs +
    /// pooled free slabs). Never over-counts reused or freed slabs.
    #[must_use]
    pub const fn bytes_held(&self) -> u64 {
        self.bytes_held
    }

    /// Total bytes sitting in the pool's free-slab list awaiting reuse or
    /// reclamation.
    #[must_use]
    pub fn free_slab_bytes(&self) -> u64 {
        self.free_slabs.iter().copied().sum()
    }

    /// Remaining VRAM headroom before hitting `vram_budget_bytes` (counting
    /// both unallocated budget and reclaimable free slabs).
    #[must_use]
    pub fn available_vram_bytes(&self) -> u64 {
        let active_slab_bytes = self.bytes_held.saturating_sub(self.free_slab_bytes());
        self.vram_budget_bytes.saturating_sub(active_slab_bytes)
    }

    /// Number of currently resident experts.
    #[must_use]
    pub fn resident_count(&self) -> usize {
        self.entries.values().filter(|e| e.resident).count()
    }

    /// True if `key` is currently resident in VRAM.
    #[must_use]
    pub fn is_resident(&self, key: &ExpertKey) -> bool {
        self.entries.get(key).is_some_and(|e| e.resident)
    }

    /// Inspect metadata for `key`, whether resident or evicted.
    #[must_use]
    pub fn entry(&self, key: &ExpertKey) -> Option<&CacheEntry> {
        self.entries.get(key)
    }

    /// All currently resident expert keys.
    #[must_use]
    pub fn resident_keys(&self) -> Vec<ExpertKey> {
        self.entries
            .values()
            .filter(|e| e.resident)
            .map(|e| e.key.clone())
            .collect()
    }

    /// Round `bytes` up to the configured slab alignment.
    #[must_use]
    pub const fn aligned_slab_bytes(&self, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        let rem = bytes % self.slab_alignment;
        if rem == 0 {
            bytes
        } else {
            bytes.saturating_add(self.slab_alignment - rem)
        }
    }

    /// Release all pooled free slabs back to the GPU driver, reducing
    /// `bytes_held` by the exact sum of released slabs.
    pub fn reclaim_free_slabs(&mut self) -> u64 {
        let freed: u64 = self.free_slabs.drain(..).sum();
        self.bytes_held = self.bytes_held.saturating_sub(freed);
        self.debug_check_invariants();
        freed
    }

    /// Admit an expert into VRAM under `boundary`, competing against all
    /// resident experts by [`CacheEntry::value_per_byte`].
    ///
    /// - If `key` is already resident, updates its telemetry and returns
    ///   `admitted: true` with no evictions.
    /// - If the expert fits into a reusable free slab or remaining budget,
    ///   admits without evicting anyone.
    /// - Otherwise selects lowest-score evictable victims allowed by
    ///   `boundary` (skipping `protect`). Admission succeeds only if enough
    ///   evictable bytes exist AND the incoming expert outranks every victim
    ///   (by residency priority rank, or by `value_per_byte * 1.0 > victim`
    ///   within the same residency rank).
    #[allow(clippy::too_many_arguments)]
    pub fn admit(
        &mut self,
        key: ExpertKey,
        bytes: u64,
        state_spec: &StateSpec,
        hit_rate: f64,
        latency_saved_us: f64,
        step_index: u64,
        boundary: EvictionBoundary,
        protect: &[ExpertKey],
    ) -> AdmitOutcome {
        let residency = ResidencyClass::from_state_spec(state_spec);
        let needed_slab = self.aligned_slab_bytes(bytes);

        if bytes == 0 || needed_slab > self.vram_budget_bytes {
            return AdmitOutcome {
                admitted: false,
                evicted: Vec::new(),
            };
        }

        if let Some(existing) = self.entries.get_mut(&key)
            && existing.resident
        {
            existing.hit_rate = hit_rate;
            existing.latency_saved_us = latency_saved_us;
            existing.last_touch_step = step_index;
            return AdmitOutcome {
                admitted: true,
                evicted: Vec::new(),
            };
        }

        // Compute candidate's competitive score.
        let candidate_score = if bytes == 0 {
            0.0
        } else {
            (hit_rate.max(0.0) * latency_saved_us.max(0.0)) / f64_from_u64(bytes)
        };

        // Fast path: fits directly via slab reuse or free-slab reclamation + budget.
        let mut evicted = Vec::new();
        if !self.can_allocate_slab_without_eviction(needed_slab) {
            let victims = self.select_victims_for(
                needed_slab,
                residency,
                candidate_score,
                1.0,
                boundary,
                protect,
            );
            let Some(victims) = victims else {
                // Record non-resident telemetry so future steps can track it.
                self.upsert_non_resident(
                    key,
                    bytes,
                    residency,
                    hit_rate,
                    latency_saved_us,
                    step_index,
                );
                return AdmitOutcome {
                    admitted: false,
                    evicted: Vec::new(),
                };
            };
            for victim_key in victims {
                if self.evict_resident_key(&victim_key) {
                    evicted.push(victim_key);
                }
            }
        }

        let slab_bytes = self.allocate_slab(needed_slab);
        debug_assert!(
            slab_bytes >= needed_slab,
            "allocated slab must cover needed bytes"
        );

        let entry = self.entries.entry(key.clone()).or_insert_with(|| CacheEntry {
            key,
            bytes,
            slab_bytes: 0,
            residency,
            hit_rate,
            latency_saved_us,
            total_hits: 0,
            last_touch_step: step_index,
            conversation_last_touch: HashMap::new(),
            resident: false,
        });
        entry.bytes = bytes;
        entry.slab_bytes = slab_bytes;
        entry.residency = residency;
        entry.hit_rate = hit_rate;
        entry.latency_saved_us = latency_saved_us;
        entry.last_touch_step = step_index;
        entry.resident = true;
        self.bytes_in_use += bytes;

        self.debug_check_invariants();
        AdmitOutcome {
            admitted: true,
            evicted,
        }
    }

    /// Explicitly drop or migrate a stateful expert once its KV or recurrent
    /// state has been checkpointed cleanly.
    ///
    /// # Errors
    /// Returns an error if `migration.state_checkpointed` is false, if the
    /// key is unknown/non-resident, or if the entry is stateless (stateless
    /// experts do not require a migration ticket).
    pub fn migrate_stateful(&mut self, migration: &StateMigration) -> Result<u64, String> {
        if !migration.state_checkpointed {
            return Err(format!(
                "refusing to migrate stateful expert {:?}: state is not checkpointed",
                migration.key
            ));
        }
        let Some(entry) = self.entries.get(&migration.key) else {
            return Err(format!("expert {:?} not found in cache", migration.key));
        };
        if !entry.resident {
            return Err(format!(
                "expert {:?} is not currently resident in VRAM",
                migration.key
            ));
        }
        if !entry.residency.is_stateful() {
            return Err(format!(
                "expert {:?} is stateless and does not require StateMigration",
                migration.key
            ));
        }
        let freed = entry.bytes;
        let _ = self.evict_resident_key(&migration.key);
        self.debug_check_invariants();
        Ok(freed)
    }

    /// Observe one execution step and perform live hot-expert swaps when
    /// non-resident activated experts outscore the lowest-value eligible
    /// resident experts by at least `step.min_swap_gain_ratio`.
    ///
    /// Experts activated in this step are never evicted during the same step,
    /// and stateful experts are protected whenever
    /// `step.boundary == EvictionBoundary::ActiveToken`.
    pub fn follow_step(&mut self, step: &StepObservation) -> SwapPlan {
        let alpha = step.ema_alpha.clamp(1e-6, 1.0);
        let gain_ratio = step.min_swap_gain_ratio.max(1.0);
        let active_set: HashSet<ExpertKey> =
            step.activated.iter().map(|a| a.key.clone()).collect();

        // 1. Decay hit_rate on untouched entries.
        for (k, entry) in &mut self.entries {
            if !active_set.contains(k) {
                entry.hit_rate *= 1.0 - alpha;
            }
        }

        // 2. Update/insert telemetry for all activated experts.
        for access in &step.activated {
            let residency = ResidencyClass::from_state_spec(&access.state_spec);
            let entry = self
                .entries
                .entry(access.key.clone())
                .or_insert_with(|| CacheEntry {
                    key: access.key.clone(),
                    bytes: access.bytes,
                    slab_bytes: 0,
                    residency,
                    hit_rate: 0.0,
                    latency_saved_us: access.latency_saved_us,
                    total_hits: 0,
                    last_touch_step: step.step_index,
                    conversation_last_touch: HashMap::new(),
                    resident: false,
                });
            entry.bytes = access.bytes;
            entry.residency = residency;
            entry.latency_saved_us = access.latency_saved_us;
            entry.hit_rate = entry.hit_rate.mul_add(1.0 - alpha, alpha);
            entry.total_hits += 1;
            entry.last_touch_step = step.step_index;
            entry
                .conversation_last_touch
                .insert(step.conversation_id, step.step_index);
        }

        // 3. Rank non-resident activated candidates by (priority_rank, value_per_byte) descending.
        let mut candidates: Vec<ExpertKey> = step
            .activated
            .iter()
            .map(|a| a.key.clone())
            .filter(|k| self.entries.get(k).is_some_and(|e| !e.resident && e.bytes > 0))
            .collect();
        // Deduplicate while preserving order.
        let mut seen = HashSet::new();
        candidates.retain(|k| seen.insert(k.clone()));
        candidates.sort_by(|a, b| {
            let ea = &self.entries[a];
            let eb = &self.entries[b];
            eb.residency
                .priority_rank()
                .cmp(&ea.residency.priority_rank())
                .then_with(|| {
                    eb.value_per_byte()
                        .partial_cmp(&ea.value_per_byte())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.cmp(b))
        });

        let protect: Vec<ExpertKey> = active_set.into_iter().collect();
        let mut plan = SwapPlan::default();

        for cand_key in candidates {
            let (bytes, residency, score) = {
                let e = &self.entries[&cand_key];
                (e.bytes, e.residency, e.value_per_byte())
            };
            let needed_slab = self.aligned_slab_bytes(bytes);
            if needed_slab > self.vram_budget_bytes {
                continue;
            }

            if !self.can_allocate_slab_without_eviction(needed_slab) {
                let Some(victims) = self.select_victims_for(
                    needed_slab,
                    residency,
                    score,
                    gain_ratio,
                    step.boundary,
                    &protect,
                ) else {
                    continue;
                };
                for v in victims {
                    let freed = self.entries.get(&v).map_or(0, |e| e.bytes);
                    if self.evict_resident_key(&v) {
                        plan.bytes_freed += freed;
                        plan.evicted.push(v);
                    }
                }
            }

            let slab_bytes = self.allocate_slab(needed_slab);
            if let Some(entry) = self.entries.get_mut(&cand_key) {
                entry.slab_bytes = slab_bytes;
                entry.resident = true;
                self.bytes_in_use += bytes;
                plan.bytes_promoted += bytes;
                plan.promoted.push(cand_key);
            }
        }

        self.debug_check_invariants();
        plan
    }

    /// Evict resident experts that have been idle for `conversation_id` for at
    /// least `idle_steps` (as of `now_step`), provided no other conversation
    /// touched them within `idle_steps`.
    ///
    /// Respects `protect` and `boundary` (stateful experts are never evicted
    /// at [`EvictionBoundary::ActiveToken`]).
    pub fn evict_conversation_idle(
        &mut self,
        conversation_id: u64,
        now_step: u64,
        idle_steps: u64,
        boundary: EvictionBoundary,
        protect: &[ExpertKey],
    ) -> EvictionReport {
        let mut to_evict: Vec<ExpertKey> = self
            .entries
            .values()
            .filter(|e| {
                if !e.resident || protect.contains(&e.key) || !boundary.allows_eviction(e.residency)
                {
                    return false;
                }
                let conv_idle = e
                    .conversation_last_touch
                    .get(&conversation_id)
                    .copied()
                    .map_or(now_step >= idle_steps, |last| {
                        now_step.saturating_sub(last) >= idle_steps
                    });
                if !conv_idle {
                    return false;
                }
                // Keep if another conversation actively touched it recently.
                let other_active = e.conversation_last_touch.iter().any(|(&cid, &last)| {
                    cid != conversation_id && now_step.saturating_sub(last) < idle_steps
                });
                !other_active
            })
            .map(|e| e.key.clone())
            .collect();

        to_evict.sort();
        let mut report = EvictionReport::default();
        for key in to_evict {
            let payload = self.entries.get(&key).map_or(0, |e| e.bytes);
            if self.evict_resident_key(&key) {
                report.freed_payload_bytes += payload;
                report.evicted.push(key);
            }
        }
        report.bytes_in_use = self.bytes_in_use;
        report.bytes_held = self.bytes_held;
        self.debug_check_invariants();
        report
    }

    /// Return the lowest-scoring evictable resident expert at `boundary`,
    /// excluding `protect`.
    #[must_use]
    pub fn coldest_evictable(
        &self,
        boundary: EvictionBoundary,
        protect: &[ExpertKey],
    ) -> Option<&CacheEntry> {
        self.entries
            .values()
            .filter(|e| {
                e.resident && !protect.contains(&e.key) && boundary.allows_eviction(e.residency)
            })
            .min_by(|a, b| {
                a.residency
                    .priority_rank()
                    .cmp(&b.residency.priority_rank())
                    .then_with(|| {
                        a.value_per_byte()
                            .partial_cmp(&b.value_per_byte())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| a.last_touch_step.cmp(&b.last_touch_step))
                    .then_with(|| a.key.cmp(&b.key))
            })
    }

    fn upsert_non_resident(
        &mut self,
        key: ExpertKey,
        bytes: u64,
        residency: ResidencyClass,
        hit_rate: f64,
        latency_saved_us: f64,
        step_index: u64,
    ) {
        let entry = self.entries.entry(key.clone()).or_insert_with(|| CacheEntry {
            key,
            bytes,
            slab_bytes: 0,
            residency,
            hit_rate,
            latency_saved_us,
            total_hits: 0,
            last_touch_step: step_index,
            conversation_last_touch: HashMap::new(),
            resident: false,
        });
        entry.bytes = bytes;
        entry.residency = residency;
        entry.hit_rate = hit_rate;
        entry.latency_saved_us = latency_saved_us;
        entry.last_touch_step = step_index;
    }

    /// True if `needed_slab` can be satisfied via an existing free slab or by
    /// reclaiming free slabs + using unallocated VRAM budget.
    fn can_allocate_slab_without_eviction(&self, needed_slab: u64) -> bool {
        if self.free_slabs.iter().any(|&s| s >= needed_slab) {
            return true;
        }
        self.available_vram_bytes() >= needed_slab
    }

    /// Select the minimal set of lowest-value evictable victims needed to free
    /// enough VRAM for `needed_slab`, provided the incoming expert outranks
    /// every chosen victim.
    fn select_victims_for(
        &self,
        needed_slab: u64,
        candidate_residency: ResidencyClass,
        candidate_score: f64,
        gain_ratio: f64,
        boundary: EvictionBoundary,
        protect: &[ExpertKey],
    ) -> Option<Vec<ExpertKey>> {
        let mut eligible: Vec<&CacheEntry> = self
            .entries
            .values()
            .filter(|e| {
                e.resident
                    && !protect.contains(&e.key)
                    && boundary.allows_eviction(e.residency)
                    && Self::candidate_outranks(
                        candidate_residency,
                        candidate_score,
                        e,
                        gain_ratio,
                    )
            })
            .collect();

        // Sort victims from lowest residency priority, then lowest value_per_byte,
        // then oldest touch step.
        eligible.sort_by(|a, b| {
            a.residency
                .priority_rank()
                .cmp(&b.residency.priority_rank())
                .then_with(|| {
                    a.value_per_byte()
                        .partial_cmp(&b.value_per_byte())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.last_touch_step.cmp(&b.last_touch_step))
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut avail = self.available_vram_bytes();
        let mut chosen = Vec::new();
        for victim in eligible {
            if avail >= needed_slab {
                break;
            }
            avail = avail.saturating_add(victim.slab_bytes);
            chosen.push(victim.key.clone());
        }

        (avail >= needed_slab).then_some(chosen)
    }

    fn candidate_outranks(
        candidate_residency: ResidencyClass,
        candidate_score: f64,
        victim: &CacheEntry,
        gain_ratio: f64,
    ) -> bool {
        let c_rank = candidate_residency.priority_rank();
        let v_rank = victim.residency.priority_rank();
        if c_rank > v_rank {
            return true;
        }
        if c_rank < v_rank {
            return false;
        }
        candidate_score > victim.value_per_byte() * gain_ratio
    }

    /// Evict a resident entry, returning its slab to `free_slabs` (without
    /// double-counting `bytes_held`).
    fn evict_resident_key(&mut self, key: &ExpertKey) -> bool {
        let Some(entry) = self.entries.get_mut(key) else {
            return false;
        };
        if !entry.resident {
            return false;
        }
        entry.resident = false;
        self.bytes_in_use = self.bytes_in_use.saturating_sub(entry.bytes);
        let slab = entry.slab_bytes;
        entry.slab_bytes = 0;
        if slab > 0 {
            self.free_slabs.push(slab);
        }
        true
    }

    /// Allocate a slab of at least `needed_slab` bytes, reusing a best-fit free
    /// slab when available, or reclaiming free slabs before requesting fresh
    /// driver memory so `bytes_held <= vram_budget_bytes` always holds.
    fn allocate_slab(&mut self, needed_slab: u64) -> u64 {
        // Best-fit reuse: smallest free slab >= needed_slab (and within 2x to
        // avoid pinning a huge slab for a tiny expert).
        let best_idx = self
            .free_slabs
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s >= needed_slab && s <= needed_slab.saturating_mul(2))
            .min_by_key(|&(_, &s)| s)
            .map(|(i, _)| i);

        if let Some(idx) = best_idx {
            // Reusing an already-held slab: `bytes_held` does NOT change.
            return self.free_slabs.swap_remove(idx);
        }

        // Reclaim pooled free slabs if fresh allocation would exceed budget.
        while self.bytes_held.saturating_add(needed_slab) > self.vram_budget_bytes {
            let Some(released) = self.free_slabs.pop() else {
                break;
            };
            self.bytes_held = self.bytes_held.saturating_sub(released);
        }

        debug_assert!(
            self.bytes_held.saturating_add(needed_slab) <= self.vram_budget_bytes,
            "slab allocation must stay within vram_budget_bytes"
        );
        self.bytes_held += needed_slab;
        needed_slab
    }

    fn debug_check_invariants(&self) {
        let sum_payload: u64 = self
            .entries
            .values()
            .filter(|e| e.resident)
            .map(|e| e.bytes)
            .sum();
        let sum_active_slabs: u64 = self
            .entries
            .values()
            .filter(|e| e.resident)
            .map(|e| e.slab_bytes)
            .sum();
        let sum_free_slabs: u64 = self.free_slabs.iter().copied().sum();
        debug_assert_eq!(self.bytes_in_use, sum_payload, "bytes_in_use matches resident payload");
        debug_assert_eq!(
            self.bytes_held,
            sum_active_slabs + sum_free_slabs,
            "bytes_held matches active + free slabs exactly"
        );
        debug_assert!(
            self.bytes_in_use <= self.bytes_held,
            "bytes_in_use never exceeds bytes_held"
        );
        debug_assert!(
            self.bytes_held <= self.vram_budget_bytes,
            "bytes_held never exceeds vram_budget_bytes"
        );
    }
}

/// Hardware class of a compute device in [`MultiDevicePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Dedicated GPU with its own VRAM pool.
    DiscreteGpu,
    /// Integrated GPU sharing host memory. Excluded from 1-token decode and
    /// resident expert placement under the measured no-iGPU policy.
    IntegratedGpu,
    /// Host CPU.
    Cpu,
}

/// Execution mode used to enforce device eligibility policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkloadMode {
    /// Single-token autoregressive decode (`ubatch == 1`).
    /// [`DeviceKind::IntegratedGpu`] is strictly excluded.
    DecodeSingleToken,
    /// Batched prefill (`ubatch > 1`).
    Prefill { tokens: usize },
}

/// Descriptor for one hardware device discovered on the machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceDescriptor {
    pub id: usize,
    pub name: String,
    pub kind: DeviceKind,
    pub vram_budget_bytes: u64,
    /// Measured or nominal memory bandwidth (GB/s) for tie-breaking / sharding.
    pub bandwidth_gbps: u32,
}

/// Candidate expert passed to [`MultiDevicePool::shard_experts`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShardCandidate {
    pub key: ExpertKey,
    pub bytes: u64,
    pub state_spec: StateSpec,
    pub hit_rate: f64,
    pub latency_saved_us: f64,
}

/// Unified multi-GPU + host RAM + `NVMe` sharded expert pool.
///
/// Shards experts across $N$ discrete GPUs under a single value-per-byte
/// competition, overflows to host RAM, and overflows beyond RAM to the `NVMe`
/// third tier — while strictly enforcing the no-iGPU-for-1-token-decode and
/// no-iGPU-resident-placement policy.
#[derive(Debug, Clone)]
pub struct MultiDevicePool {
    devices: Vec<DeviceDescriptor>,
    /// One [`UnifiedExpertCache`] per [`DeviceKind::DiscreteGpu`].
    /// Integrated GPUs never receive a resident expert cache.
    gpu_caches: HashMap<usize, UnifiedExpertCache>,
    host_ram_budget_bytes: u64,
    host_ram_entries: HashMap<ExpertKey, u64>,
    host_ram_used_bytes: u64,
    nvme_entries: HashMap<ExpertKey, u64>,
    placements: HashMap<ExpertKey, StorageTier>,
}

impl MultiDevicePool {
    /// Build a pool over `devices` with a host RAM overflow budget.
    ///
    /// Only [`DeviceKind::DiscreteGpu`] devices with `vram_budget_bytes > 0`
    /// receive a resident [`UnifiedExpertCache`]; [`DeviceKind::IntegratedGpu`]
    /// is recorded in the inventory for reporting/policy checks but excluded
    /// from resident expert placement.
    #[must_use]
    pub fn new(devices: Vec<DeviceDescriptor>, host_ram_budget_bytes: u64) -> Self {
        let mut gpu_caches = HashMap::new();
        for d in &devices {
            if d.kind == DeviceKind::DiscreteGpu && d.vram_budget_bytes > 0 {
                gpu_caches.insert(d.id, UnifiedExpertCache::new(d.vram_budget_bytes));
            }
        }
        Self {
            devices,
            gpu_caches,
            host_ram_budget_bytes,
            host_ram_entries: HashMap::new(),
            host_ram_used_bytes: 0,
            nvme_entries: HashMap::new(),
            placements: HashMap::new(),
        }
    }

    /// Return the IDs of all devices allowed to execute under `mode`.
    ///
    /// Enforces the measured no-iGPU-for-1-token-decode policy:
    /// [`DeviceKind::IntegratedGpu`] is excluded whenever
    /// `mode == WorkloadMode::DecodeSingleToken`.
    #[must_use]
    pub fn eligible_devices(&self, mode: WorkloadMode) -> Vec<usize> {
        self.devices
            .iter()
            .filter(|d| Self::device_allowed_for_mode(d.kind, mode))
            .map(|d| d.id)
            .collect()
    }

    /// True if `device_id` is permitted to run under `mode`.
    #[must_use]
    pub fn is_device_allowed(&self, device_id: usize, mode: WorkloadMode) -> bool {
        self.devices
            .iter()
            .find(|d| d.id == device_id)
            .is_some_and(|d| Self::device_allowed_for_mode(d.kind, mode))
    }

    const fn device_allowed_for_mode(kind: DeviceKind, mode: WorkloadMode) -> bool {
        !matches!(
            (kind, mode),
            (DeviceKind::IntegratedGpu, WorkloadMode::DecodeSingleToken)
        )
    }

    /// IDs of all discrete GPUs eligible for resident expert placement.
    #[must_use]
    pub fn discrete_gpu_ids(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.gpu_caches.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Inspect a discrete GPU's [`UnifiedExpertCache`]. Always returns `None`
    /// for integrated GPUs and CPUs.
    #[must_use]
    pub fn gpu_cache(&self, device_id: usize) -> Option<&UnifiedExpertCache> {
        self.gpu_caches.get(&device_id)
    }

    /// Mutably access a discrete GPU's [`UnifiedExpertCache`].
    pub fn gpu_cache_mut(&mut self, device_id: usize) -> Option<&mut UnifiedExpertCache> {
        self.gpu_caches.get_mut(&device_id)
    }

    /// Current tier placement of `key`, if known.
    #[must_use]
    pub fn placement(&self, key: &ExpertKey) -> Option<StorageTier> {
        self.placements.get(key).copied()
    }

    /// Total live payload bytes resident across all discrete GPUs.
    #[must_use]
    pub fn total_vram_in_use(&self) -> u64 {
        self.gpu_caches.values().map(UnifiedExpertCache::bytes_in_use).sum()
    }

    /// Total slab bytes held across all discrete GPUs.
    #[must_use]
    pub fn total_vram_held(&self) -> u64 {
        self.gpu_caches.values().map(UnifiedExpertCache::bytes_held).sum()
    }

    /// Total bytes currently placed in host RAM overflow.
    #[must_use]
    pub const fn host_ram_used_bytes(&self) -> u64 {
        self.host_ram_used_bytes
    }

    /// Number of experts currently overflowed to the `NVMe` third tier.
    #[must_use]
    pub fn nvme_expert_count(&self) -> usize {
        self.nvme_entries.len()
    }

    /// Place a single expert onto the best available tier:
    /// 1. Least-loaded discrete GPU (never an iGPU) if it fits or outranks an
    ///    evictable victim.
    /// 2. Host RAM if within `host_ram_budget_bytes`.
    /// 3. `NVMe` third tier otherwise.
    ///
    /// Any experts evicted from a discrete GPU are cleanly demoted to host RAM
    /// (or `NVMe` if host RAM is full).
    #[allow(clippy::too_many_arguments)]
    pub fn place_expert(
        &mut self,
        key: ExpertKey,
        bytes: u64,
        state_spec: &StateSpec,
        hit_rate: f64,
        latency_saved_us: f64,
        step_index: u64,
        boundary: EvictionBoundary,
    ) -> StorageTier {
        // If already placed on a discrete GPU, refresh telemetry in place.
        if let Some(StorageTier::DiscreteGpu(gpu_id)) = self.placements.get(&key).copied()
            && let Some(cache) = self.gpu_caches.get_mut(&gpu_id)
        {
            let outcome = cache.admit(
                key.clone(),
                bytes,
                state_spec,
                hit_rate,
                latency_saved_us,
                step_index,
                boundary,
                &[],
            );
            if outcome.admitted {
                return StorageTier::DiscreteGpu(gpu_id);
            }
        }

        // Order discrete GPUs by lowest utilization ratio (bytes_in_use / budget),
        // breaking ties by higher bandwidth, then lower device id.
        let mut gpu_order = self.discrete_gpu_ids();
        gpu_order.sort_by(|&a, &b| {
            let ca = &self.gpu_caches[&a];
            let cb = &self.gpu_caches[&b];
            let util_a = f64_from_u64(ca.bytes_in_use()) / f64_from_u64(ca.vram_budget_bytes().max(1));
            let util_b = f64_from_u64(cb.bytes_in_use()) / f64_from_u64(cb.vram_budget_bytes().max(1));
            util_a
                .partial_cmp(&util_b)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    let bw_a = self.devices.iter().find(|d| d.id == a).map_or(0, |d| d.bandwidth_gbps);
                    let bw_b = self.devices.iter().find(|d| d.id == b).map_or(0, |d| d.bandwidth_gbps);
                    bw_b.cmp(&bw_a)
                })
                .then_with(|| a.cmp(&b))
        });

        for gpu_id in gpu_order {
            let outcome = self.gpu_caches.get_mut(&gpu_id).map(|cache| {
                cache.admit(
                    key.clone(),
                    bytes,
                    state_spec,
                    hit_rate,
                    latency_saved_us,
                    step_index,
                    boundary,
                    &[],
                )
            });

            if let Some(outcome) = outcome
                && outcome.admitted
            {
                self.remove_from_non_gpu_tiers(&key);
                self.placements.insert(key, StorageTier::DiscreteGpu(gpu_id));
                // Demote any victims evicted from this GPU to HostRam or Nvme.
                for evicted_key in outcome.evicted {
                    let evicted_bytes = self
                        .gpu_caches
                        .get(&gpu_id)
                        .and_then(|c| c.entry(&evicted_key))
                        .map_or(0, |e| e.bytes);
                    self.place_in_host_or_nvme(evicted_key, evicted_bytes);
                }
                return StorageTier::DiscreteGpu(gpu_id);
            }
        }

        // No discrete GPU could admit: overflow to Host RAM, then NVMe.
        self.place_in_host_or_nvme(key, bytes)
    }

    /// Shard a batch of experts across all $N$ discrete GPUs + host RAM + `NVMe`,
    /// prioritizing stateful experts and highest `value_per_byte` first so the
    /// highest-value experts win VRAM balanced across the discrete GPU fleet.
    pub fn shard_experts(
        &mut self,
        candidates: &[ShardCandidate],
        step_index: u64,
        boundary: EvictionBoundary,
    ) -> HashMap<ExpertKey, StorageTier> {
        let mut ordered: Vec<&ShardCandidate> = candidates.iter().collect();
        ordered.sort_by(|a, b| {
            let ra = ResidencyClass::from_state_spec(&a.state_spec).priority_rank();
            let rb = ResidencyClass::from_state_spec(&b.state_spec).priority_rank();
            let sa = if a.bytes == 0 {
                0.0
            } else {
                (a.hit_rate.max(0.0) * a.latency_saved_us.max(0.0)) / f64_from_u64(a.bytes)
            };
            let sb = if b.bytes == 0 {
                0.0
            } else {
                (b.hit_rate.max(0.0) * b.latency_saved_us.max(0.0)) / f64_from_u64(b.bytes)
            };
            rb.cmp(&ra)
                .then_with(|| sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut result = HashMap::with_capacity(ordered.len());
        for c in ordered {
            let tier = self.place_expert(
                c.key.clone(),
                c.bytes,
                &c.state_spec,
                c.hit_rate,
                c.latency_saved_us,
                step_index,
                boundary,
            );
            result.insert(c.key.clone(), tier);
        }
        result
    }

    fn remove_from_non_gpu_tiers(&mut self, key: &ExpertKey) {
        if let Some(old_bytes) = self.host_ram_entries.remove(key) {
            self.host_ram_used_bytes = self.host_ram_used_bytes.saturating_sub(old_bytes);
        }
        self.nvme_entries.remove(key);
    }

    fn place_in_host_or_nvme(&mut self, key: ExpertKey, bytes: u64) -> StorageTier {
        self.remove_from_non_gpu_tiers(&key);
        if self.host_ram_used_bytes.saturating_add(bytes) <= self.host_ram_budget_bytes {
            self.host_ram_entries.insert(key.clone(), bytes);
            self.host_ram_used_bytes += bytes;
            self.placements.insert(key, StorageTier::HostRam);
            StorageTier::HostRam
        } else {
            self.nvme_entries.insert(key.clone(), bytes);
            self.placements.insert(key, StorageTier::Nvme);
            StorageTier::Nvme
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_per_byte_eviction_ordering_across_kindless_sub_moes() {
        // Budget holds exactly 2 experts of 8 KiB each (16 KiB total).
        let mut cache = UnifiedExpertCache::new(16 * 1024);

        // Three different SubMoEs (FFN, Vocab, Vision) competing in ONE pool
        // with zero semantic kind tags — purely by value_per_byte().
        let low = ExpertKey::new("ffn_0", 0, 1);
        let high = ExpertKey::new("vocab_head", 0, 42);
        let mid = ExpertKey::new("vision_patch", 3, 7);

        // low:  0.1 * 100 / 8192 = 0.00122 us/B
        assert!(cache
            .admit(
                low.clone(),
                8192,
                &StateSpec::Stateless,
                0.10,
                100.0,
                1,
                EvictionBoundary::ActiveToken,
                &[],
            )
            .admitted);
        // high: 0.9 * 200 / 8192 = 0.02197 us/B
        assert!(cache
            .admit(
                high.clone(),
                8192,
                &StateSpec::Stateless,
                0.90,
                200.0,
                2,
                EvictionBoundary::ActiveToken,
                &[],
            )
            .admitted);

        // mid: 0.5 * 100 / 8192 = 0.00610 us/B — beats `low`, loses to `high`.
        let out = cache.admit(
            mid.clone(),
            8192,
            &StateSpec::Stateless,
            0.50,
            100.0,
            3,
            EvictionBoundary::ActiveToken,
            &[],
        );
        assert!(out.admitted, "mid must win against low");
        assert_eq!(out.evicted, vec![low.clone()], "lowest value_per_byte evicted");
        assert!(!cache.is_resident(&low));
        assert!(cache.is_resident(&high));
        assert!(cache.is_resident(&mid));

        // A tiny expert with higher value-per-byte beats a larger expert with
        // the same hit_rate * latency_saved_us.
        let tiny_high_density = ExpertKey::new("ple_lookup", 1, 0);
        // tiny: 0.5 * 100 / 4096 = 0.01221 us/B > mid (0.00610)
        let out2 = cache.admit(
            tiny_high_density.clone(),
            4096,
            &StateSpec::Stateless,
            0.50,
            100.0,
            4,
            EvictionBoundary::ActiveToken,
            &[],
        );
        assert!(out2.admitted);
        assert_eq!(out2.evicted, vec![mid]);
        assert!(cache.is_resident(&high));
        assert!(cache.is_resident(&tiny_high_density));
    }

    #[test]
    fn state_spec_derives_residency_protection_and_migration() {
        let kv_spec = StateSpec::KvCache {
            num_kv_heads: 4,
            head_dim: 128,
            window: None,
        };
        let rec_spec = StateSpec::Recurrent {
            state_shape: vec![16, 64, 64],
        };
        assert_eq!(ResidencyClass::from_state_spec(&StateSpec::Stateless), ResidencyClass::Stateless);
        assert_eq!(ResidencyClass::from_state_spec(&kv_spec), ResidencyClass::StatefulKv);
        assert_eq!(ResidencyClass::from_state_spec(&rec_spec), ResidencyClass::StatefulRecurrent);

        // Cache holds exactly 2 slabs of 4 KiB each.
        let mut cache = UnifiedExpertCache::new(8192);
        let kv_key = ExpertKey::new("attn_submoe", 0, 0);
        let rec_key = ExpertKey::new("deltanet_submoe", 1, 0);
        let hot_stateless = ExpertKey::new("ffn_submoe", 0, 5);

        assert!(cache
            .admit(
                kv_key.clone(),
                4096,
                &kv_spec,
                0.05,
                10.0,
                0,
                EvictionBoundary::SessionInit,
                &[],
            )
            .admitted);
        assert!(cache
            .admit(
                rec_key.clone(),
                4096,
                &rec_spec,
                0.05,
                10.0,
                0,
                EvictionBoundary::SessionInit,
                &[],
            )
            .admitted);

        // During ActiveToken, even a super-hot stateless expert CANNOT evict
        // stateful KV or Recurrent experts.
        let blocked = cache.admit(
            hot_stateless.clone(),
            4096,
            &StateSpec::Stateless,
            1.0,
            10_000.0,
            1,
            EvictionBoundary::ActiveToken,
            &[],
        );
        assert!(!blocked.admitted, "stateful experts protected during ActiveToken");
        assert!(cache.is_resident(&kv_key));
        assert!(cache.is_resident(&rec_key));

        // Explicit StateMigration requires state_checkpointed == true.
        let uncheckpointed = StateMigration {
            key: kv_key.clone(),
            target_tier: StorageTier::HostRam,
            state_checkpointed: false,
        };
        assert!(cache.migrate_stateful(&uncheckpointed).is_err());
        assert!(cache.is_resident(&kv_key));

        let checkpointed = StateMigration {
            key: kv_key.clone(),
            target_tier: StorageTier::HostRam,
            state_checkpointed: true,
        };
        assert_eq!(cache.migrate_stateful(&checkpointed).unwrap(), 4096);
        assert!(!cache.is_resident(&kv_key));

        // Now the hot stateless expert fits cleanly into the vacated slab.
        let now_fits = cache.admit(
            hot_stateless.clone(),
            4096,
            &StateSpec::Stateless,
            1.0,
            10_000.0,
            2,
            EvictionBoundary::ActiveToken,
            &[],
        );
        assert!(now_fits.admitted);

        // At QuiescentBoundary, another stateful expert with higher score CAN
        // replace a lower-scoring stateful expert cleanly between turns.
        let new_kv = ExpertKey::new("attn_submoe", 2, 0);
        let swapped = cache.admit(
            new_kv.clone(),
            4096,
            &kv_spec,
            0.9,
            500.0,
            3,
            EvictionBoundary::QuiescentBoundary,
            std::slice::from_ref(&hot_stateless),
        );
        assert!(swapped.admitted);
        assert_eq!(swapped.evicted, vec![rec_key]);
        assert!(cache.is_resident(&new_kv));
    }

    #[test]
    fn bytes_in_use_vs_bytes_held_never_overcounts_freed_slabs() {
        let mut cache = UnifiedExpertCache::with_slab_alignment(16 * 1024, 4096);
        let k1 = ExpertKey::new("ffn", 0, 0);
        let k2 = ExpertKey::new("ffn", 0, 1);
        let k3 = ExpertKey::new("ffn", 0, 2);

        // 3000 payload bytes -> 4096 aligned slab.
        assert!(cache
            .admit(k1, 3000, &StateSpec::Stateless, 0.2, 50.0, 1, EvictionBoundary::ActiveToken, &[])
            .admitted);
        assert_eq!(cache.bytes_in_use(), 3000);
        assert_eq!(cache.bytes_held(), 4096);
        assert_eq!(cache.free_slab_bytes(), 0);

        // Second 2500-byte expert -> second 4096 slab.
        assert!(cache
            .admit(k2, 2500, &StateSpec::Stateless, 0.2, 50.0, 1, EvictionBoundary::ActiveToken, &[])
            .admitted);
        assert_eq!(cache.bytes_in_use(), 5500);
        assert_eq!(cache.bytes_held(), 8192);

        // Evict both as idle for conversation 0 at step 100.
        let rep = cache.evict_conversation_idle(0, 100, 10, EvictionBoundary::ActiveToken, &[]);
        assert_eq!(rep.evicted.len(), 2);
        assert_eq!(cache.bytes_in_use(), 0, "no live payloads left");
        assert_eq!(cache.bytes_held(), 8192, "both slabs sit in pool free list");
        assert_eq!(cache.free_slab_bytes(), 8192);

        // Admit k3 (3500 bytes -> 4096 slab): MUST reuse one free slab without
        // increasing bytes_held!
        assert!(cache
            .admit(k3, 3500, &StateSpec::Stateless, 0.8, 100.0, 101, EvictionBoundary::ActiveToken, &[])
            .admitted);
        assert_eq!(cache.bytes_in_use(), 3500);
        assert_eq!(cache.bytes_held(), 8192, "reused slab must not increase bytes_held");
        assert_eq!(cache.free_slab_bytes(), 4096);

        // Reclaim unused free slabs back to driver.
        let reclaimed = cache.reclaim_free_slabs();
        assert_eq!(reclaimed, 4096);
        assert_eq!(cache.bytes_in_use(), 3500);
        assert_eq!(cache.bytes_held(), 4096);
        assert_eq!(cache.free_slab_bytes(), 0);
    }

    #[test]
    fn follow_step_performs_live_hot_swaps_and_conversation_idle_eviction() {
        let mut cache = UnifiedExpertCache::new(8192);
        let cold = ExpertKey::new("ffn", 0, 0);
        let warm = ExpertKey::new("ffn", 0, 1);
        let hot_new = ExpertKey::new("ffn", 0, 2);

        assert!(cache
            .admit(cold.clone(), 4096, &StateSpec::Stateless, 0.1, 50.0, 0, EvictionBoundary::ActiveToken, &[])
            .admitted);
        assert!(cache
            .admit(warm.clone(), 4096, &StateSpec::Stateless, 0.5, 50.0, 0, EvictionBoundary::ActiveToken, &[])
            .admitted);

        // Repeatedly activate `hot_new` and `warm` on conversation 7 until
        // `hot_new` outscores `cold` and swaps it out live.
        let mut swapped_in = false;
        for step in 1..=10 {
            let plan = cache.follow_step(&StepObservation {
                step_index: step,
                conversation_id: 7,
                activated: vec![
                    ExpertAccess {
                        key: warm.clone(),
                        bytes: 4096,
                        state_spec: StateSpec::Stateless,
                        latency_saved_us: 50.0,
                    },
                    ExpertAccess {
                        key: hot_new.clone(),
                        bytes: 4096,
                        state_spec: StateSpec::Stateless,
                        latency_saved_us: 80.0,
                    },
                ],
                boundary: EvictionBoundary::ActiveToken,
                ema_alpha: 0.25,
                min_swap_gain_ratio: 1.05,
            });
            if plan.promoted.contains(&hot_new) {
                assert_eq!(plan.evicted, vec![cold.clone()]);
                swapped_in = true;
                break;
            }
        }
        assert!(swapped_in, "hot_new should swap in over cold");
        assert!(cache.is_resident(&hot_new));
        assert!(cache.is_resident(&warm));
        assert!(!cache.is_resident(&cold));

        // After conversation 7 goes idle for 50 steps, both stateless experts
        // evict cleanly.
        let rep = cache.evict_conversation_idle(7, 100, 50, EvictionBoundary::ActiveToken, &[]);
        assert_eq!(rep.evicted.len(), 2);
        assert_eq!(cache.bytes_in_use(), 0);
    }

    #[test]
    fn igpu_is_excluded_from_1_token_decode_and_resident_placement() {
        let pool = MultiDevicePool::new(
            vec![
                DeviceDescriptor {
                    id: 0,
                    name: "RTX 4090".into(),
                    kind: DeviceKind::DiscreteGpu,
                    vram_budget_bytes: 24 << 30,
                    bandwidth_gbps: 1008,
                },
                DeviceDescriptor {
                    id: 1,
                    name: "AMD Radeon iGPU".into(),
                    kind: DeviceKind::IntegratedGpu,
                    vram_budget_bytes: 8 << 30,
                    bandwidth_gbps: 60,
                },
                DeviceDescriptor {
                    id: 2,
                    name: "Host CPU".into(),
                    kind: DeviceKind::Cpu,
                    vram_budget_bytes: 0,
                    bandwidth_gbps: 80,
                },
            ],
            64 << 30,
        );

        // No-iGPU-for-1-token-decode policy.
        let decode_devs = pool.eligible_devices(WorkloadMode::DecodeSingleToken);
        assert!(decode_devs.contains(&0));
        assert!(decode_devs.contains(&2));
        assert!(
            !decode_devs.contains(&1),
            "iGPU must be excluded from 1-token decode"
        );
        assert!(!pool.is_device_allowed(1, WorkloadMode::DecodeSingleToken));

        // Prefill may see the iGPU in inventory, yet resident expert placement
        // still excludes it (`gpu_cache(1)` is None).
        assert!(pool.is_device_allowed(1, WorkloadMode::Prefill { tokens: 128 }));
        assert!(pool.gpu_cache(1).is_none(), "iGPU never holds resident experts");
        assert_eq!(pool.discrete_gpu_ids(), vec![0]);
    }

    #[test]
    fn multi_gpu_sharding_balances_discrete_gpus_and_overflows_to_ram_and_nvme() {
        // Two discrete GPUs (8 KiB each), one iGPU (excluded), 8 KiB host RAM,
        // and unbounded NVMe third tier.
        let mut pool = MultiDevicePool::new(
            vec![
                DeviceDescriptor {
                    id: 0,
                    name: "GPU 0".into(),
                    kind: DeviceKind::DiscreteGpu,
                    vram_budget_bytes: 8192,
                    bandwidth_gbps: 900,
                },
                DeviceDescriptor {
                    id: 1,
                    name: "GPU 1".into(),
                    kind: DeviceKind::DiscreteGpu,
                    vram_budget_bytes: 8192,
                    bandwidth_gbps: 900,
                },
                DeviceDescriptor {
                    id: 2,
                    name: "iGPU".into(),
                    kind: DeviceKind::IntegratedGpu,
                    vram_budget_bytes: 16384,
                    bandwidth_gbps: 50,
                },
            ],
            8192, // Host RAM holds 2 experts of 4096B
        );

        // 8 experts of 4096B each:
        // - Top 4 fit across GPU 0 (2) and GPU 1 (2)
        // - Next 2 overflow to HostRam
        // - Last 2 overflow to Nvme
        let candidates: Vec<ShardCandidate> = (0..8)
            .map(|i| ShardCandidate {
                key: ExpertKey::new("ffn", 0, i),
                bytes: 4096,
                state_spec: StateSpec::Stateless,
                hit_rate: f64_from_u64(i as u64).mul_add(-0.1, 1.0),
                latency_saved_us: 100.0,
            })
            .collect();

        let placements = pool.shard_experts(&candidates, 0, EvictionBoundary::SessionInit);

        // Top 4 must be split evenly: 2 on GPU 0, 2 on GPU 1, 0 on iGPU 2.
        let on_gpu0 = (0..4)
            .filter(|&i| placements[&ExpertKey::new("ffn", 0, i)] == StorageTier::DiscreteGpu(0))
            .count();
        let on_gpu1 = (0..4)
            .filter(|&i| placements[&ExpertKey::new("ffn", 0, i)] == StorageTier::DiscreteGpu(1))
            .count();
        assert_eq!(on_gpu0, 2, "GPU 0 holds 2 of top 4");
        assert_eq!(on_gpu1, 2, "GPU 1 holds 2 of top 4");
        assert!(
            !placements.values().any(|&t| t == StorageTier::DiscreteGpu(2)),
            "iGPU must never receive sharded experts"
        );

        // Experts 4..6 overflow to HostRam.
        assert_eq!(placements[&ExpertKey::new("ffn", 0, 4)], StorageTier::HostRam);
        assert_eq!(placements[&ExpertKey::new("ffn", 0, 5)], StorageTier::HostRam);
        assert_eq!(pool.host_ram_used_bytes(), 8192);

        // Experts 6..8 overflow to NVMe third tier.
        assert_eq!(placements[&ExpertKey::new("ffn", 0, 6)], StorageTier::Nvme);
        assert_eq!(placements[&ExpertKey::new("ffn", 0, 7)], StorageTier::Nvme);
        assert_eq!(pool.nvme_expert_count(), 2);
        assert_eq!(pool.total_vram_in_use(), 16384);
        assert_eq!(pool.total_vram_held(), 16384);
    }
}
