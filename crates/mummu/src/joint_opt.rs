//! **Joint resource & precision optimizer** across all 5 runtime axes under one
//! unified objective maximizing intelligence subject to interactive throughput
//! (`tok/s`) and VRAM/RAM/NVMe headroom.
//!
//! Replaces separate greedy passes by co-optimizing:
//! 1. **KV-cache precision** (`F16` vs `E4m3`),
//! 2. **Per-expert precision tiers** (`Q2`, `Q4_0`, `Q5_0`, `Q8_0`, `F16` — never
//!    up-casting above `source_native`),
//! 3. **Device placement** (discrete GPU VRAM vs host RAM vs `NVMe` disk tier),
//! 4. **Active expert set** along `.mummu`'s curve-miss removal hierarchy
//!    $\mathcal{H}$,
//! 5. **Bounded prompt-reuse VRAM** ([`PromptReuseBudget`]), supporting both
//!    prefix KV truncation and `DeltaNet`/Conv recurrent-state checkpoints with
//!    quality-budgeted resume, spilling cold chat snapshots to host RAM/disk
//!    **before** evicting hot experts.

use mummu_format::{CurveMissEntry, Precision as FormatPrecision};
use serde::{Deserialize, Serialize};

/// Axis 1: KV-cache storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    /// 16-bit floating point (2 bytes/element, zero KV quantization penalty).
    F16,
    /// 8-bit E4M3 floating point (1 byte/element, halves KV VRAM with a small
    /// quality penalty).
    E4m3,
}

impl KvPrecision {
    /// Bytes occupied per scalar KV element.
    #[must_use]
    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::E4m3 => 1,
        }
    }

    /// Compute the effective byte size for a KV buffer whose `F16` size is
    /// `f16_bytes`.
    #[must_use]
    pub const fn effective_bytes(self, f16_bytes: u64) -> u64 {
        match self {
            Self::F16 => f16_bytes,
            Self::E4m3 => f16_bytes.div_ceil(2),
        }
    }
}

/// Axis 2: Per-expert precision tiers, ordered strictly from lowest to highest.
///
/// The optimizer enforces `tier <= source_native` everywhere so redundant
/// up-cast blobs are never selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertPrecision {
    /// 2-bit unified ternary tier.
    Q2,
    /// 4-bit block-32 symmetric (`Q4_0`).
    Q4_0,
    /// 5-bit block-32 (`Q5_0`).
    Q5_0,
    /// 8-bit block-32 symmetric (`Q8_0`).
    Q8_0,
    /// 16-bit floating point (`F16`).
    F16,
}

impl ExpertPrecision {
    /// All tiers in ascending precision order.
    pub const ALL: [Self; 5] = [Self::Q2, Self::Q4_0, Self::Q5_0, Self::Q8_0, Self::F16];

    /// Effective bits per weight (including block-scale overhead).
    #[must_use]
    pub const fn bits_per_weight(self) -> f64 {
        match self {
            Self::Q2 => 2.25,
            Self::Q4_0 => 4.5,
            Self::Q5_0 => 5.5,
            Self::Q8_0 => 8.5,
            Self::F16 => 16.0,
        }
    }

    /// Next higher precision tier up to `source_native`, or `None` if already
    /// at or above `source_native`.
    #[must_use]
    pub const fn next_higher(self, source_native: Self) -> Option<Self> {
        let candidate = match self {
            Self::Q2 => Some(Self::Q4_0),
            Self::Q4_0 => Some(Self::Q5_0),
            Self::Q5_0 => Some(Self::Q8_0),
            Self::Q8_0 => Some(Self::F16),
            Self::F16 => None,
        };
        match candidate {
            Some(next) if (next as u8) <= (source_native as u8) => Some(next),
            _ => None,
        }
    }

    /// Whether `self` is permitted for an expert whose native precision is
    /// `source_native` (forbids up-casting).
    #[must_use]
    pub const fn is_allowed(self, source_native: Self) -> bool {
        (self as u8) <= (source_native as u8)
    }

    /// Base quality retention factor relative to an unquantized `F16` source.
    #[must_use]
    const fn base_retention(self) -> f64 {
        match self {
            Self::Q2 => 0.910,
            Self::Q4_0 => 0.978,
            Self::Q5_0 => 0.990,
            Self::Q8_0 => 0.998,
            Self::F16 => 1.000,
        }
    }

    /// Quality retention in `(0.0, 1.0]` when stored at `self` for an expert
    /// whose native precision is `source_native`.
    ///
    /// Storing at `source_native` always retains `1.0` (exact native fidelity).
    /// Up-casting above `source_native` is forbidden and returns `0.0`.
    #[must_use]
    pub fn relative_quality(self, source_native: Self) -> f64 {
        if !self.is_allowed(source_native) {
            return 0.0;
        }
        if self == source_native {
            return 1.0;
        }
        (self.base_retention() / source_native.base_retention()).clamp(0.0, 1.0)
    }

    /// Map from [`mummu_format::Precision`] to the nearest supported expert tier.
    #[must_use]
    pub const fn from_format(p: FormatPrecision) -> Self {
        match p {
            FormatPrecision::Q2 => Self::Q2,
            FormatPrecision::Q4 => Self::Q4_0,
            FormatPrecision::Q5 | FormatPrecision::Q6 => Self::Q5_0,
            FormatPrecision::Q8 => Self::Q8_0,
            FormatPrecision::F16 | FormatPrecision::Bf16 | FormatPrecision::F32 => Self::F16,
        }
    }

    /// Map to [`mummu_format::Precision`].
    #[must_use]
    pub const fn to_format(self) -> FormatPrecision {
        match self {
            Self::Q2 => FormatPrecision::Q2,
            Self::Q4_0 => FormatPrecision::Q4,
            Self::Q5_0 => FormatPrecision::Q5,
            Self::Q8_0 => FormatPrecision::Q8,
            Self::F16 => FormatPrecision::F16,
        }
    }
}

/// Axis 3: Storage and execution device tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementTier {
    /// Discrete GPU VRAM (fastest decode bandwidth).
    GpuVram,
    /// Host system RAM (CPU SIMD or pinned async `PCIe` staging).
    HostRam,
    /// `NVMe` / disk `mmap` streaming tier (coldest).
    NvmeDisk,
}

impl PlacementTier {
    /// Next faster device tier, if any.
    #[must_use]
    pub const fn faster(self) -> Option<Self> {
        match self {
            Self::GpuVram => None,
            Self::HostRam => Some(Self::GpuVram),
            Self::NvmeDisk => Some(Self::HostRam),
        }
    }
}

/// Hardware resource budgets and measured decode bandwidths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Usable GPU VRAM budget in bytes (after OS/ambient headroom reserve).
    pub vram_budget_bytes: u64,
    /// Usable host RAM budget in bytes (after OS headroom reserve).
    pub ram_budget_bytes: u64,
    /// Usable `NVMe` streaming/cache budget in bytes.
    pub nvme_budget_bytes: u64,
    /// Measured GPU decode memory bandwidth in bytes/sec.
    pub gpu_bandwidth_bytes_per_sec: f64,
    /// Measured host RAM decode memory bandwidth in bytes/sec.
    pub ram_bandwidth_bytes_per_sec: f64,
    /// Measured `NVMe` streaming bandwidth in bytes/sec.
    pub nvme_bandwidth_bytes_per_sec: f64,
    /// Fixed per-token decode overhead (ms) for non-expert skeleton, routers,
    /// and launch overhead.
    pub fixed_step_overhead_ms: f64,
    /// Minimum interactive throughput floor in tokens/sec (`0.0` = unconstrained).
    pub min_interactive_tok_per_sec: f64,
}

impl HardwareProfile {
    /// Bandwidth (bytes/sec) for `tier`.
    #[must_use]
    pub const fn bandwidth(&self, tier: PlacementTier) -> f64 {
        match tier {
            PlacementTier::GpuVram => self.gpu_bandwidth_bytes_per_sec,
            PlacementTier::HostRam => self.ram_bandwidth_bytes_per_sec,
            PlacementTier::NvmeDisk => self.nvme_bandwidth_bytes_per_sec,
        }
    }

    /// Byte budget for `tier`.
    #[must_use]
    pub const fn budget(&self, tier: PlacementTier) -> u64 {
        match tier {
            PlacementTier::GpuVram => self.vram_budget_bytes,
            PlacementTier::HostRam => self.ram_budget_bytes,
            PlacementTier::NvmeDisk => self.nvme_budget_bytes,
        }
    }

    /// Maximum step time in milliseconds implied by
    /// `min_interactive_tok_per_sec`, or `f64::INFINITY` if unconstrained.
    #[must_use]
    pub fn max_step_ms(&self) -> f64 {
        if self.min_interactive_tok_per_sec > 0.0 && self.min_interactive_tok_per_sec.is_finite() {
            1000.0 / self.min_interactive_tok_per_sec
        } else {
            f64::INFINITY
        }
    }
}

/// Axis 4: Candidate expert along `.mummu`'s curve-miss hierarchy $\mathcal{H}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertSpec {
    /// Unique expert identifier (matches [`CurveMissEntry::expert_id`]).
    pub expert_id: u32,
    /// Worst-case held-out relative curve miss from $\mathcal{H}$.
    /// Higher values indicate more critical experts (activated first, removed last).
    pub worst_miss: f32,
    /// Native precision stored in `.mummu` (hard upper bound — never up-cast).
    pub source_native: ExpertPrecision,
    /// Resident byte size at `source_native`.
    pub native_bytes: u64,
    /// Expected per-token activation probability / hit rate in `[0.0, 1.0]`.
    pub hit_rate: f64,
    /// Whether this expert owns recurrent/KV state (higher residency priority).
    pub is_stateful: bool,
    /// Optional exact byte sizes for specific precision tiers; tiers absent
    /// here are estimated proportionally from `native_bytes` and bit widths.
    pub tier_bytes: Vec<(ExpertPrecision, u64)>,
}

impl ExpertSpec {
    /// Construct an [`ExpertSpec`] from a `.mummu` [`CurveMissEntry`].
    #[must_use]
    pub const fn from_curve_entry(
        entry: &CurveMissEntry,
        source_native: ExpertPrecision,
        hit_rate: f64,
        is_stateful: bool,
    ) -> Self {
        Self {
            expert_id: entry.expert_id,
            worst_miss: entry.worst_miss,
            source_native,
            native_bytes: entry.native_bytes,
            hit_rate,
            is_stateful,
            tier_bytes: Vec::new(),
        }
    }

    /// Resident byte size at `tier`, or `None` if `tier > self.source_native`
    /// (up-casting forbidden).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    pub fn bytes_at(&self, tier: ExpertPrecision) -> Option<u64> {
        if !tier.is_allowed(self.source_native) {
            return None;
        }
        if let Some(&(_, exact)) = self.tier_bytes.iter().find(|&&(t, _)| t == tier) {
            return Some(exact);
        }
        if tier == self.source_native {
            return Some(self.native_bytes);
        }
        if self.native_bytes == 0 {
            return Some(0);
        }
        let ratio = tier.bits_per_weight() / self.source_native.bits_per_weight();
        let scaled = (self.native_bytes as f64 * ratio).ceil();
        Some((scaled as u64).max(1))
    }

    /// Lowest allowed precision tier for this expert (`Q2`, clamped to `source_native`).
    #[must_use]
    pub const fn lowest_allowed_precision(&self) -> ExpertPrecision {
        // `Q2` is always `<= source_native` because `Q2` is the minimum variant.
        let _ = self.source_native;
        ExpertPrecision::Q2
    }

    /// Intelligence contribution of activating this expert at `tier`.
    #[must_use]
    pub fn intelligence_at(&self, tier: ExpertPrecision) -> f64 {
        let base = f64::from(self.worst_miss.max(1e-6));
        base * tier.relative_quality(self.source_native)
    }

    /// Expected per-token decode latency (ms) when resident on `placement` at `tier`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn expected_decode_ms(
        &self,
        tier: ExpertPrecision,
        placement: PlacementTier,
        hw: &HardwareProfile,
    ) -> f64 {
        let Some(bytes) = self.bytes_at(tier) else {
            return f64::INFINITY;
        };
        let bw = hw.bandwidth(placement);
        if bw <= 0.0 || !bw.is_finite() {
            return f64::INFINITY;
        }
        let rate = self.hit_rate.clamp(0.0, 1.0);
        (bytes as f64 / bw) * 1000.0 * rate
    }
}

/// Kind of prompt-reuse state held by a [`ChatSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SnapshotKind {
    /// Pure attention KV cache: supports arbitrary prefix truncation.
    PrefixKv,
    /// Recurrent state (`DeltaNet` / `ShortConv` / LSTM): cannot rewind
    /// arbitrarily; keeps discrete chunk-boundary checkpoints.
    RecurrentCheckpoint {
        /// Number of checkpoints captured for this snapshot.
        checkpoints: usize,
    },
}

/// A cross-request prompt-reuse snapshot competing for bounded VRAM/RAM/disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatSnapshot {
    /// Session or prompt-prefix identifier.
    pub session_id: String,
    /// Whether this snapshot is truncatable prefix KV or recurrent checkpoints.
    pub kind: SnapshotKind,
    /// Total byte size at `KvPrecision::F16` (for `RecurrentCheckpoint`, total
    /// across all `checkpoints`).
    pub f16_bytes: u64,
    /// Recency/reuse heat in `[0.0, 1.0]` (`1.0` = hottest active chat,
    /// `0.0` = coldest idle chat).
    pub heat: f64,
    /// Estimated TTFT saved (ms) when resumed from VRAM.
    pub ttft_saved_ms: f64,
    /// Measured or estimated KL divergence of resuming from this snapshot.
    pub resume_kl: f64,
    /// Whether this snapshot may be spilled to host RAM / `NVMe` disk.
    pub spillable: bool,
}

/// Axis 5: Bounded prompt-reuse VRAM and spill budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptReuseBudget {
    /// Hard cap on GPU VRAM spent on prompt-reuse snapshots.
    pub max_vram_bytes: u64,
    /// Hard cap on host RAM spent on spilled prompt-reuse snapshots.
    pub max_ram_spill_bytes: u64,
    /// Hard cap on `NVMe` disk spent on spilled prompt-reuse snapshots.
    pub max_disk_spill_bytes: u64,
    /// Maximum acceptable resume KL divergence (quality-budgeted resume).
    pub max_resume_kl: f64,
    /// Maximum discrete checkpoints retained per recurrent-state snapshot.
    pub max_recurrent_checkpoints: usize,
    /// Candidate snapshots to place, spill, trim, or drop.
    pub snapshots: Vec<ChatSnapshot>,
}

/// Where a [`ChatSnapshot`] was placed by [`JointOptimizer::solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotPlacement {
    /// Kept hot in GPU VRAM.
    GpuVram,
    /// Spilled to host RAM so hot experts keep VRAM.
    HostRam,
    /// Spilled to `NVMe` disk so hot experts keep VRAM and RAM.
    NvmeDisk,
    /// Dropped (exceeded `max_resume_kl` quality budget or no storage fit).
    Dropped,
}

/// Placement and trimming decision for one [`ChatSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotDecision {
    pub session_id: String,
    pub placement: SnapshotPlacement,
    /// Effective bytes occupied on `placement` (`0` when [`SnapshotPlacement::Dropped`]).
    pub resident_bytes: u64,
    /// Retained checkpoints (for [`SnapshotKind::RecurrentCheckpoint`], `0` otherwise).
    pub retained_checkpoints: usize,
    /// Retained prefix fraction in `[0.0, 1.0]` (for [`SnapshotKind::PrefixKv`], `1.0` for full).
    pub retained_prefix_fraction: f64,
}

/// Complete input specification for [`JointOptimizer::solve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointProblem {
    pub hardware: HardwareProfile,
    /// Fixed non-expert skeleton + router bytes resident on GPU VRAM.
    pub skeleton_vram_bytes: u64,
    /// Active generation's working KV cache size at `KvPrecision::F16`.
    pub active_kv_f16_bytes: u64,
    /// Active generation's recurrent state bytes (`DeltaNet`/Conv; does not
    /// shrink under `KvPrecision::E4m3`).
    pub active_recurrent_bytes: u64,
    /// Intelligence penalty deducted when selecting `KvPrecision::E4m3` vs `F16`.
    pub kv_e4m3_quality_penalty: f64,
    /// Candidate experts along `.mummu`'s curve-miss hierarchy $\mathcal{H}$.
    pub experts: Vec<ExpertSpec>,
    /// Prompt-reuse snapshot pool and memory/quality caps.
    pub prompt_reuse: PromptReuseBudget,
}

/// Placement, activation, and precision decision for one expert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertDecision {
    pub expert_id: u32,
    pub active: bool,
    pub precision: Option<ExpertPrecision>,
    pub placement: Option<PlacementTier>,
    pub resident_bytes: u64,
    pub intelligence_contribution: f64,
    pub expected_decode_ms: f64,
}

/// Unified solution produced by [`JointOptimizer::solve`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointPlan {
    pub kv_precision: KvPrecision,
    pub active_kv_bytes: u64,
    pub expert_decisions: Vec<ExpertDecision>,
    pub snapshot_decisions: Vec<SnapshotDecision>,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    pub nvme_used_bytes: u64,
    /// Net intelligence (sum of active expert intelligence minus any KV
    /// precision penalty).
    pub total_intelligence: f64,
    /// Maximum possible intelligence if all experts were active at native
    /// precision with `F16` KV.
    pub max_possible_intelligence: f64,
    /// Estimated steady-state decode throughput in tokens/sec.
    pub estimated_tok_per_sec: f64,
    /// Whether `estimated_tok_per_sec >= min_interactive_tok_per_sec`.
    pub meets_interactive_floor: bool,
}

/// Joint co-optimizer across KV precision, expert precision, device placement,
/// active expert hierarchy $\mathcal{H}$, and bounded prompt-reuse VRAM.
pub struct JointOptimizer;

#[derive(Debug, Clone)]
struct WorkingExpert {
    spec_idx: usize,
    active: bool,
    precision: Option<ExpertPrecision>,
    placement: Option<PlacementTier>,
    bytes: u64,
    decode_ms: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TierUsage {
    vram: u64,
    ram: u64,
    nvme: u64,
}

impl TierUsage {
    const fn get(&self, tier: PlacementTier) -> u64 {
        match tier {
            PlacementTier::GpuVram => self.vram,
            PlacementTier::HostRam => self.ram,
            PlacementTier::NvmeDisk => self.nvme,
        }
    }

    const fn add(&mut self, tier: PlacementTier, bytes: u64) {
        match tier {
            PlacementTier::GpuVram => self.vram = self.vram.saturating_add(bytes),
            PlacementTier::HostRam => self.ram = self.ram.saturating_add(bytes),
            PlacementTier::NvmeDisk => self.nvme = self.nvme.saturating_add(bytes),
        }
    }

    const fn sub(&mut self, tier: PlacementTier, bytes: u64) {
        match tier {
            PlacementTier::GpuVram => self.vram = self.vram.saturating_sub(bytes),
            PlacementTier::HostRam => self.ram = self.ram.saturating_sub(bytes),
            PlacementTier::NvmeDisk => self.nvme = self.nvme.saturating_sub(bytes),
        }
    }
}

impl JointOptimizer {
    /// Solve the 5-axis joint optimization problem with exact byte-budget
    /// enforcement and Pareto-optimal marginal intelligence-per-byte selection.
    #[must_use]
    pub fn solve(problem: &JointProblem) -> JointPlan {
        let plan_f16 = Self::solve_for_kv(problem, KvPrecision::F16);
        let plan_e4m3 = Self::solve_for_kv(problem, KvPrecision::E4m3);

        if Self::is_better(&plan_e4m3, &plan_f16) {
            plan_e4m3
        } else {
            plan_f16
        }
    }

    /// Compare two candidate plans under the unified objective:
    /// 1. Satisfying the interactive throughput floor takes strict priority;
    /// 2. Maximize net intelligence;
    /// 3. Tie-break by higher `tok/s`, then lower VRAM usage.
    fn is_better(candidate: &JointPlan, incumbent: &JointPlan) -> bool {
        if candidate.meets_interactive_floor != incumbent.meets_interactive_floor {
            return candidate.meets_interactive_floor;
        }
        let intel_diff = candidate.total_intelligence - incumbent.total_intelligence;
        if intel_diff.abs() > 1e-9 {
            return intel_diff > 0.0;
        }
        let tps_diff = candidate.estimated_tok_per_sec - incumbent.estimated_tok_per_sec;
        if tps_diff.abs() > 1e-6 {
            return tps_diff > 0.0;
        }
        candidate.vram_used_bytes < incumbent.vram_used_bytes
    }

    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn solve_for_kv(problem: &JointProblem, kv_precision: KvPrecision) -> JointPlan {
        let hw = &problem.hardware;
        let max_step_ms = hw.max_step_ms();
        let active_kv_bytes = kv_precision.effective_bytes(problem.active_kv_f16_bytes);
        let base_bytes = problem
            .skeleton_vram_bytes
            .saturating_add(active_kv_bytes)
            .saturating_add(problem.active_recurrent_bytes);

        let mut usage = TierUsage::default();
        if base_bytes <= hw.vram_budget_bytes {
            usage.add(PlacementTier::GpuVram, base_bytes);
        } else if base_bytes <= hw.ram_budget_bytes {
            usage.add(PlacementTier::HostRam, base_bytes);
        } else {
            usage.add(PlacementTier::GpuVram, base_bytes.min(hw.vram_budget_bytes));
        }

        // Order experts along `.mummu`'s curve-miss hierarchy H (most critical first).
        let mut order: Vec<usize> = (0..problem.experts.len()).collect();
        order.sort_by(|&a, &b| {
            let ea = &problem.experts[a];
            let eb = &problem.experts[b];
            eb.worst_miss
                .total_cmp(&ea.worst_miss)
                .then_with(|| eb.is_stateful.cmp(&ea.is_stateful))
                .then_with(|| eb.hit_rate.total_cmp(&ea.hit_rate))
                .then_with(|| ea.expert_id.cmp(&eb.expert_id))
        });

        let mut states: Vec<WorkingExpert> = order
            .iter()
            .map(|&spec_idx| WorkingExpert {
                spec_idx,
                active: false,
                precision: None,
                placement: None,
                bytes: 0,
                decode_ms: 0.0,
            })
            .collect();

        let mut current_step_ms = hw.fixed_step_overhead_ms.max(0.0);

        // Pass 1: Activate maximal feasible prefix along H at lowest allowed
        // precision on the fastest fitting device tier.
        for state in &mut states {
            let spec = &problem.experts[state.spec_idx];
            let tier = spec.lowest_allowed_precision();
            let Some(bytes) = spec.bytes_at(tier) else {
                continue;
            };
            if let Some((placement, ms)) =
                Self::fastest_fitting_placement(spec, tier, bytes, &usage, hw, current_step_ms, max_step_ms)
            {
                state.active = true;
                state.precision = Some(tier);
                state.placement = Some(placement);
                state.bytes = bytes;
                state.decode_ms = ms;
                usage.add(placement, bytes);
                current_step_ms += ms;
            }
        }

        // Pass 2: Pareto-optimal marginal intelligence-per-byte precision
        // upgrades, device promotions (freeing latency slack), and unlocking
        // additional experts along H.
        loop {
            let mut progressed = false;

            // 2a. Try best marginal intelligence-per-byte precision upgrade.
            let mut best_upgrade: Option<(usize, ExpertPrecision, u64, f64, f64)> = None;
            for (idx, state) in states.iter().enumerate() {
                if !state.active {
                    continue;
                }
                let (Some(cur_prec), Some(placement)) = (state.precision, state.placement) else {
                    continue;
                };
                let spec = &problem.experts[state.spec_idx];
                let Some(next_prec) = cur_prec.next_higher(spec.source_native) else {
                    continue;
                };
                let Some(next_bytes) = spec.bytes_at(next_prec) else {
                    continue;
                };
                let delta_bytes = next_bytes.saturating_sub(state.bytes);
                if usage.get(placement).saturating_add(delta_bytes) > hw.budget(placement) {
                    continue;
                }
                let next_ms = spec.expected_decode_ms(next_prec, placement, hw);
                let new_step_ms = current_step_ms - state.decode_ms + next_ms;
                if new_step_ms > max_step_ms {
                    continue;
                }
                let delta_intel = spec.intelligence_at(next_prec) - spec.intelligence_at(cur_prec);
                if delta_intel <= 0.0 {
                    continue;
                }
                let score = delta_intel / (delta_bytes.max(1) as f64);
                let replace = match best_upgrade {
                    None => true,
                    Some((_, _, _, _, best_score)) => score > best_score,
                };
                if replace {
                    best_upgrade = Some((idx, next_prec, next_bytes, next_ms, score));
                }
            }

            if let Some((idx, next_prec, next_bytes, next_ms, _)) = best_upgrade {
                let state = &mut states[idx];
                let placement = state.placement.expect("active expert has placement");
                let delta_bytes = next_bytes.saturating_sub(state.bytes);
                usage.add(placement, delta_bytes);
                current_step_ms = current_step_ms - state.decode_ms + next_ms;
                state.precision = Some(next_prec);
                state.bytes = next_bytes;
                state.decode_ms = next_ms;
                continue;
            }

            // 2b. Promote active experts to faster tiers when room exists
            // (highest latency saved per byte first, prioritizing stateful/hot).
            let mut best_promo: Option<(usize, PlacementTier, f64, f64)> = None;
            for (idx, state) in states.iter().enumerate() {
                if !state.active {
                    continue;
                }
                let (Some(cur_prec), Some(cur_place)) = (state.precision, state.placement) else {
                    continue;
                };
                let Some(faster) = cur_place.faster() else {
                    continue;
                };
                if usage.get(faster).saturating_add(state.bytes) > hw.budget(faster) {
                    continue;
                }
                let spec = &problem.experts[state.spec_idx];
                let faster_ms = spec.expected_decode_ms(cur_prec, faster, hw);
                let ms_saved = (state.decode_ms - faster_ms).max(0.0);
                let stateful_bonus = if spec.is_stateful { 1.5 } else { 1.0 };
                let score = ms_saved.mul_add(stateful_bonus, 1e-6) / (state.bytes.max(1) as f64);
                let replace = match best_promo {
                    None => true,
                    Some((_, _, _, best_score)) => score > best_score,
                };
                if replace {
                    best_promo = Some((idx, faster, faster_ms, score));
                }
            }

            if let Some((idx, faster, faster_ms, _)) = best_promo {
                let state = &mut states[idx];
                let old_place = state.placement.expect("active expert has placement");
                usage.sub(old_place, state.bytes);
                usage.add(faster, state.bytes);
                current_step_ms = current_step_ms - state.decode_ms + faster_ms;
                state.placement = Some(faster);
                state.decode_ms = faster_ms;
                progressed = true;

                // After freeing latency slack, try activating any newly feasible
                // experts along H.
                for other in &mut states {
                    if other.active {
                        continue;
                    }
                    let spec = &problem.experts[other.spec_idx];
                    let tier = spec.lowest_allowed_precision();
                    let Some(bytes) = spec.bytes_at(tier) else {
                        continue;
                    };
                    if let Some((placement, ms)) = Self::fastest_fitting_placement(
                        spec,
                        tier,
                        bytes,
                        &usage,
                        hw,
                        current_step_ms,
                        max_step_ms,
                    ) {
                        other.active = true;
                        other.precision = Some(tier);
                        other.placement = Some(placement);
                        other.bytes = bytes;
                        other.decode_ms = ms;
                        usage.add(placement, bytes);
                        current_step_ms += ms;
                    }
                }
            }

            if !progressed {
                break;
            }
        }

        // Pass 3: Bounded prompt-reuse VRAM placement.
        // Hot experts already hold their VRAM; remaining VRAM (capped by
        // `prompt_reuse.max_vram_bytes`) goes to hottest valid snapshots, and
        // colder snapshots spill to Host RAM / NVMe BEFORE evicting hot experts.
        let snapshot_decisions =
            Self::place_snapshots(&problem.prompt_reuse, kv_precision, hw, &mut usage);

        // Assemble final expert decisions in the input order.
        let mut expert_decisions = vec![
            ExpertDecision {
                expert_id: 0,
                active: false,
                precision: None,
                placement: None,
                resident_bytes: 0,
                intelligence_contribution: 0.0,
                expected_decode_ms: 0.0,
            };
            problem.experts.len()
        ];

        let mut active_intel = 0.0;
        let mut max_intel = 0.0;
        for state in &states {
            let spec = &problem.experts[state.spec_idx];
            max_intel += spec.intelligence_at(spec.source_native);
            let contrib = state
                .precision
                .filter(|_| state.active)
                .map_or(0.0, |p| spec.intelligence_at(p));
            active_intel += contrib;
            expert_decisions[state.spec_idx] = ExpertDecision {
                expert_id: spec.expert_id,
                active: state.active,
                precision: state.precision,
                placement: state.placement,
                resident_bytes: state.bytes,
                intelligence_contribution: contrib,
                expected_decode_ms: state.decode_ms,
            };
        }

        let kv_penalty = match kv_precision {
            KvPrecision::F16 => 0.0,
            KvPrecision::E4m3 => problem.kv_e4m3_quality_penalty.max(0.0),
        };
        let total_intelligence = (active_intel - kv_penalty).max(0.0);
        let estimated_tok_per_sec = if current_step_ms > 0.0 {
            1000.0 / current_step_ms
        } else {
            f64::INFINITY
        };
        let meets_interactive_floor = hw.min_interactive_tok_per_sec <= 0.0
            || estimated_tok_per_sec + 1e-9 >= hw.min_interactive_tok_per_sec;

        JointPlan {
            kv_precision,
            active_kv_bytes,
            expert_decisions,
            snapshot_decisions,
            vram_used_bytes: usage.vram,
            ram_used_bytes: usage.ram,
            nvme_used_bytes: usage.nvme,
            total_intelligence,
            max_possible_intelligence: max_intel,
            estimated_tok_per_sec,
            meets_interactive_floor,
        }
    }

    fn fastest_fitting_placement(
        spec: &ExpertSpec,
        tier: ExpertPrecision,
        bytes: u64,
        usage: &TierUsage,
        hw: &HardwareProfile,
        current_step_ms: f64,
        max_step_ms: f64,
    ) -> Option<(PlacementTier, f64)> {
        for placement in [PlacementTier::GpuVram, PlacementTier::HostRam, PlacementTier::NvmeDisk] {
            if usage.get(placement).saturating_add(bytes) > hw.budget(placement) {
                continue;
            }
            let ms = spec.expected_decode_ms(tier, placement, hw);
            if current_step_ms + ms <= max_step_ms {
                return Some((placement, ms));
            }
        }
        None
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    fn place_snapshots(
        budget: &PromptReuseBudget,
        kv_precision: KvPrecision,
        hw: &HardwareProfile,
        usage: &mut TierUsage,
    ) -> Vec<SnapshotDecision> {
        let mut vram_reuse_rem = hw
            .vram_budget_bytes
            .saturating_sub(usage.vram)
            .min(budget.max_vram_bytes);
        let mut ram_spill_rem = hw
            .ram_budget_bytes
            .saturating_sub(usage.ram)
            .min(budget.max_ram_spill_bytes);
        let mut disk_spill_rem = hw
            .nvme_budget_bytes
            .saturating_sub(usage.nvme)
            .min(budget.max_disk_spill_bytes);

        let mut order: Vec<usize> = (0..budget.snapshots.len()).collect();
        order.sort_by(|&a, &b| {
            let sa = &budget.snapshots[a];
            let sb = &budget.snapshots[b];
            let score_a = sa.heat.clamp(0.0, 1.0) * sa.ttft_saved_ms.max(1.0)
                / (sa.f16_bytes.max(1) as f64);
            let score_b = sb.heat.clamp(0.0, 1.0) * sb.ttft_saved_ms.max(1.0)
                / (sb.f16_bytes.max(1) as f64);
            score_b
                .total_cmp(&score_a)
                .then_with(|| sa.session_id.cmp(&sb.session_id))
        });

        let mut decisions: Vec<Option<SnapshotDecision>> = vec![None; budget.snapshots.len()];

        for idx in order {
            let snap = &budget.snapshots[idx];
            // Quality-budgeted resume gate: reject snapshots whose KL exceeds budget.
            if !snap.resume_kl.is_finite() || snap.resume_kl > budget.max_resume_kl {
                decisions[idx] = Some(SnapshotDecision {
                    session_id: snap.session_id.clone(),
                    placement: SnapshotPlacement::Dropped,
                    resident_bytes: 0,
                    retained_checkpoints: 0,
                    retained_prefix_fraction: 0.0,
                });
                continue;
            }

            let decision = match snap.kind {
                SnapshotKind::PrefixKv => {
                    let full_bytes = kv_precision.effective_bytes(snap.f16_bytes);
                    if full_bytes <= vram_reuse_rem {
                        vram_reuse_rem -= full_bytes;
                        usage.add(PlacementTier::GpuVram, full_bytes);
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::GpuVram,
                            resident_bytes: full_bytes,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: 1.0,
                        }
                    } else if snap.spillable && full_bytes <= ram_spill_rem {
                        ram_spill_rem -= full_bytes;
                        usage.add(PlacementTier::HostRam, full_bytes);
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::HostRam,
                            resident_bytes: full_bytes,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: 1.0,
                        }
                    } else if snap.spillable && full_bytes <= disk_spill_rem {
                        disk_spill_rem -= full_bytes;
                        usage.add(PlacementTier::NvmeDisk, full_bytes);
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::NvmeDisk,
                            resident_bytes: full_bytes,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: 1.0,
                        }
                    } else if vram_reuse_rem > 0 && full_bytes > 0 {
                        // Prefix KV truncation to fit remaining VRAM budget.
                        let kept = vram_reuse_rem;
                        vram_reuse_rem = 0;
                        usage.add(PlacementTier::GpuVram, kept);
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::GpuVram,
                            resident_bytes: kept,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: (kept as f64 / full_bytes as f64)
                                .clamp(0.0, 1.0),
                        }
                    } else {
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::Dropped,
                            resident_bytes: 0,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: 0.0,
                        }
                    }
                }
                SnapshotKind::RecurrentCheckpoint { checkpoints } => {
                    let capped_cp = checkpoints.min(budget.max_recurrent_checkpoints);
                    if capped_cp == 0 {
                        SnapshotDecision {
                            session_id: snap.session_id.clone(),
                            placement: SnapshotPlacement::Dropped,
                            resident_bytes: 0,
                            retained_checkpoints: 0,
                            retained_prefix_fraction: 0.0,
                        }
                    } else {
                        let per_cp_bytes = snap.f16_bytes.div_ceil(checkpoints.max(1) as u64);
                        let capped_bytes = per_cp_bytes.saturating_mul(capped_cp as u64);
                        if capped_bytes <= vram_reuse_rem {
                            vram_reuse_rem -= capped_bytes;
                            usage.add(PlacementTier::GpuVram, capped_bytes);
                            SnapshotDecision {
                                session_id: snap.session_id.clone(),
                                placement: SnapshotPlacement::GpuVram,
                                resident_bytes: capped_bytes,
                                retained_checkpoints: capped_cp,
                                retained_prefix_fraction: 1.0,
                            }
                        } else if snap.spillable && capped_bytes <= ram_spill_rem {
                            ram_spill_rem -= capped_bytes;
                            usage.add(PlacementTier::HostRam, capped_bytes);
                            SnapshotDecision {
                                session_id: snap.session_id.clone(),
                                placement: SnapshotPlacement::HostRam,
                                resident_bytes: capped_bytes,
                                retained_checkpoints: capped_cp,
                                retained_prefix_fraction: 1.0,
                            }
                        } else if snap.spillable && capped_bytes <= disk_spill_rem {
                            disk_spill_rem -= capped_bytes;
                            usage.add(PlacementTier::NvmeDisk, capped_bytes);
                            SnapshotDecision {
                                session_id: snap.session_id.clone(),
                                placement: SnapshotPlacement::NvmeDisk,
                                resident_bytes: capped_bytes,
                                retained_checkpoints: capped_cp,
                                retained_prefix_fraction: 1.0,
                            }
                        } else if per_cp_bytes > 0 && vram_reuse_rem >= per_cp_bytes {
                            // Trim recurrent checkpoints to fit remaining VRAM.
                            let fit_cp =
                                ((vram_reuse_rem / per_cp_bytes) as usize).min(capped_cp);
                            let kept_bytes = per_cp_bytes.saturating_mul(fit_cp as u64);
                            vram_reuse_rem -= kept_bytes;
                            usage.add(PlacementTier::GpuVram, kept_bytes);
                            SnapshotDecision {
                                session_id: snap.session_id.clone(),
                                placement: SnapshotPlacement::GpuVram,
                                resident_bytes: kept_bytes,
                                retained_checkpoints: fit_cp,
                                retained_prefix_fraction: (fit_cp as f64 / capped_cp as f64)
                                    .clamp(0.0, 1.0),
                            }
                        } else {
                            SnapshotDecision {
                                session_id: snap.session_id.clone(),
                                placement: SnapshotPlacement::Dropped,
                                resident_bytes: 0,
                                retained_checkpoints: 0,
                                retained_prefix_fraction: 0.0,
                            }
                        }
                    }
                }
            };

            decisions[idx] = Some(decision);
        }

        decisions
            .into_iter()
            .map(|d| d.expect("every snapshot receives a decision"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn desktop_hw(vram_bytes: u64, ram_bytes: u64, min_tps: f64) -> HardwareProfile {
        HardwareProfile {
            vram_budget_bytes: vram_bytes,
            ram_budget_bytes: ram_bytes,
            nvme_budget_bytes: 64 * GIB,
            gpu_bandwidth_bytes_per_sec: 500.0e9,
            ram_bandwidth_bytes_per_sec: 60.0e9,
            nvme_bandwidth_bytes_per_sec: 5.0e9,
            fixed_step_overhead_ms: 2.0,
            min_interactive_tok_per_sec: min_tps,
        }
    }

    fn expert(
        id: u32,
        worst_miss: f32,
        native: ExpertPrecision,
        native_bytes: u64,
        hit_rate: f64,
        is_stateful: bool,
    ) -> ExpertSpec {
        ExpertSpec {
            expert_id: id,
            worst_miss,
            source_native: native,
            native_bytes,
            hit_rate,
            is_stateful,
            tier_bytes: Vec::new(),
        }
    }

    fn empty_reuse() -> PromptReuseBudget {
        PromptReuseBudget {
            max_vram_bytes: 0,
            max_ram_spill_bytes: 0,
            max_disk_spill_bytes: 0,
            max_resume_kl: 0.05,
            max_recurrent_checkpoints: 8,
            snapshots: Vec::new(),
        }
    }

    #[test]
    fn enforces_exact_byte_budgets_across_all_tiers() {
        let problem = JointProblem {
            hardware: desktop_hw(400 * MIB, 300 * MIB, 10.0),
            skeleton_vram_bytes: 50 * MIB,
            active_kv_f16_bytes: 100 * MIB,
            active_recurrent_bytes: 10 * MIB,
            kv_e4m3_quality_penalty: 0.01,
            experts: (0..12)
                .map(|i| {
                    expert(
                        i,
                        (i + 1) as f32 * 0.1,
                        ExpertPrecision::Q8_0,
                        120 * MIB,
                        0.25,
                        i == 11,
                    )
                })
                .collect(),
            prompt_reuse: PromptReuseBudget {
                max_vram_bytes: 128 * MIB,
                max_ram_spill_bytes: 256 * MIB,
                max_disk_spill_bytes: 512 * MIB,
                max_resume_kl: 0.05,
                max_recurrent_checkpoints: 8,
                snapshots: vec![
                    ChatSnapshot {
                        session_id: "chat-a".into(),
                        kind: SnapshotKind::PrefixKv,
                        f16_bytes: 80 * MIB,
                        heat: 0.9,
                        ttft_saved_ms: 400.0,
                        resume_kl: 0.01,
                        spillable: true,
                    },
                    ChatSnapshot {
                        session_id: "chat-b".into(),
                        kind: SnapshotKind::PrefixKv,
                        f16_bytes: 150 * MIB,
                        heat: 0.2,
                        ttft_saved_ms: 100.0,
                        resume_kl: 0.02,
                        spillable: true,
                    },
                ],
            },
        };

        let plan = JointOptimizer::solve(&problem);
        assert!(plan.vram_used_bytes <= problem.hardware.vram_budget_bytes);
        assert!(plan.ram_used_bytes <= problem.hardware.ram_budget_bytes);
        assert!(plan.nvme_used_bytes <= problem.hardware.nvme_budget_bytes);
        assert!(plan.meets_interactive_floor);

        let snap_vram: u64 = plan
            .snapshot_decisions
            .iter()
            .filter(|s| s.placement == SnapshotPlacement::GpuVram)
            .map(|s| s.resident_bytes)
            .sum();
        assert!(snap_vram <= problem.prompt_reuse.max_vram_bytes);
    }

    #[test]
    fn never_upcasts_above_source_native_precision() {
        let problem = JointProblem {
            // Ample VRAM so the optimizer wants to upgrade every expert as high as permitted.
            hardware: desktop_hw(32 * GIB, 64 * GIB, 10.0),
            skeleton_vram_bytes: 16 * MIB,
            active_kv_f16_bytes: 32 * MIB,
            active_recurrent_bytes: 0,
            kv_e4m3_quality_penalty: 0.05,
            experts: vec![
                expert(0, 1.0, ExpertPrecision::Q2, 32 * MIB, 0.5, false),
                expert(1, 1.0, ExpertPrecision::Q4_0, 64 * MIB, 0.5, false),
                expert(2, 1.0, ExpertPrecision::Q5_0, 80 * MIB, 0.5, false),
                expert(3, 1.0, ExpertPrecision::Q8_0, 128 * MIB, 0.5, false),
                expert(4, 1.0, ExpertPrecision::F16, 256 * MIB, 0.5, false),
            ],
            prompt_reuse: empty_reuse(),
        };

        let plan = JointOptimizer::solve(&problem);
        for (spec, dec) in problem.experts.iter().zip(&plan.expert_decisions) {
            assert!(dec.active, "expert {} should be active", spec.expert_id);
            let chosen = dec.precision.expect("active expert has precision");
            assert!(
                chosen <= spec.source_native,
                "expert {} up-cast from {:?} to {:?}",
                spec.expert_id,
                spec.source_native,
                chosen
            );
            // With abundant VRAM, each expert reaches exactly its source_native ceiling.
            assert_eq!(chosen, spec.source_native);
        }
        // Check `bytes_at` directly forbids up-casting.
        assert_eq!(problem.experts[0].bytes_at(ExpertPrecision::Q4_0), None);
        assert_eq!(problem.experts[1].bytes_at(ExpertPrecision::Q8_0), None);
        assert_eq!(problem.experts[3].bytes_at(ExpertPrecision::F16), None);
    }

    #[test]
    fn spills_cold_chat_snapshots_before_evicting_hot_experts() {
        // VRAM = 512 MiB; base = 64 MiB; 4 hot experts @ Q4_0 = 4 * 100 MiB = 400 MiB.
        // Total for base + hot experts = 464 MiB, leaving 48 MiB VRAM.
        // A 120 MiB cold chat snapshot MUST spill to Host RAM rather than evicting any hot expert.
        let problem = JointProblem {
            hardware: desktop_hw(512 * MIB, 4 * GIB, 10.0),
            skeleton_vram_bytes: 32 * MIB,
            active_kv_f16_bytes: 32 * MIB,
            active_recurrent_bytes: 0,
            kv_e4m3_quality_penalty: 10.0, // keep F16 KV
            experts: (0..4)
                .map(|i| expert(i, 1.0, ExpertPrecision::Q4_0, 100 * MIB, 0.8, true))
                .collect(),
            prompt_reuse: PromptReuseBudget {
                max_vram_bytes: 256 * MIB,
                max_ram_spill_bytes: 1 * GIB,
                max_disk_spill_bytes: 2 * GIB,
                max_resume_kl: 0.05,
                max_recurrent_checkpoints: 8,
                snapshots: vec![ChatSnapshot {
                    session_id: "cold-chat".into(),
                    kind: SnapshotKind::PrefixKv,
                    f16_bytes: 120 * MIB,
                    heat: 0.1,
                    ttft_saved_ms: 250.0,
                    resume_kl: 0.01,
                    spillable: true,
                }],
            },
        };

        let plan = JointOptimizer::solve(&problem);
        // All 4 hot experts stay resident in GPU VRAM.
        for dec in &plan.expert_decisions {
            assert!(dec.active);
            assert_eq!(dec.placement, Some(PlacementTier::GpuVram));
        }
        // The cold snapshot spilled to Host RAM rather than evicting any expert.
        assert_eq!(plan.snapshot_decisions.len(), 1);
        assert_eq!(plan.snapshot_decisions[0].placement, SnapshotPlacement::HostRam);
        assert_eq!(plan.snapshot_decisions[0].resident_bytes, 120 * MIB);
        assert!(plan.vram_used_bytes <= problem.hardware.vram_budget_bytes);
    }

    #[test]
    fn budgets_recurrent_state_checkpoints_and_rejects_high_kl_resume() {
        // Remaining VRAM for reuse = 90 MiB.
        // Snapshot 1: RecurrentCheckpoint with 8 checkpoints (160 MiB total = 20 MiB/cp), not spillable ->
        //   trimmed to 4 checkpoints (80 MiB) in VRAM!
        // Snapshot 2: RecurrentCheckpoint with KL = 0.20 > max_resume_kl (0.05) -> Dropped!
        let problem = JointProblem {
            hardware: desktop_hw(200 * MIB, 0, 10.0),
            skeleton_vram_bytes: 100 * MIB,
            active_kv_f16_bytes: 10 * MIB,
            active_recurrent_bytes: 0,
            kv_e4m3_quality_penalty: 10.0,
            experts: Vec::new(),
            prompt_reuse: PromptReuseBudget {
                max_vram_bytes: 90 * MIB,
                max_ram_spill_bytes: 0,
                max_disk_spill_bytes: 0,
                max_resume_kl: 0.05,
                max_recurrent_checkpoints: 8,
                snapshots: vec![
                    ChatSnapshot {
                        session_id: "deltanet-valid".into(),
                        kind: SnapshotKind::RecurrentCheckpoint { checkpoints: 8 },
                        f16_bytes: 160 * MIB,
                        heat: 0.9,
                        ttft_saved_ms: 500.0,
                        resume_kl: 0.02,
                        spillable: false,
                    },
                    ChatSnapshot {
                        session_id: "deltanet-drifted".into(),
                        kind: SnapshotKind::RecurrentCheckpoint { checkpoints: 4 },
                        f16_bytes: 40 * MIB,
                        heat: 1.0,
                        ttft_saved_ms: 900.0,
                        resume_kl: 0.20,
                        spillable: false,
                    },
                ],
            },
        };

        let plan = JointOptimizer::solve(&problem);
        let valid = plan
            .snapshot_decisions
            .iter()
            .find(|s| s.session_id == "deltanet-valid")
            .expect("valid snapshot");
        assert_eq!(valid.placement, SnapshotPlacement::GpuVram);
        assert_eq!(valid.retained_checkpoints, 4);
        assert_eq!(valid.resident_bytes, 80 * MIB);

        let drifted = plan
            .snapshot_decisions
            .iter()
            .find(|s| s.session_id == "deltanet-drifted")
            .expect("drifted snapshot");
        assert_eq!(drifted.placement, SnapshotPlacement::Dropped);
        assert_eq!(drifted.retained_checkpoints, 0);
        assert_eq!(drifted.resident_bytes, 0);
    }

    #[test]
    fn switches_kv_to_e4m3_when_freed_vram_buys_more_expert_intelligence() {
        // VRAM = 300 MiB, RAM = 0, NVMe = 0.
        // Active KV at F16 = 200 MiB (leaves 100 MiB -> fits 1 expert of 100 MiB).
        // Active KV at E4m3 = 100 MiB (leaves 200 MiB -> fits 2 experts of 100 MiB!).
        // Switching to E4m3 costs 0.05 quality but gains a full 1.0-miss expert!
        let mut hw = desktop_hw(300 * MIB, 0, 10.0);
        hw.nvme_budget_bytes = 0;
        let problem = JointProblem {
            hardware: hw,
            skeleton_vram_bytes: 0,
            active_kv_f16_bytes: 200 * MIB,
            active_recurrent_bytes: 0,
            kv_e4m3_quality_penalty: 0.05,
            experts: vec![
                expert(0, 1.0, ExpertPrecision::Q2, 100 * MIB, 0.5, false),
                expert(1, 1.0, ExpertPrecision::Q2, 100 * MIB, 0.5, false),
            ],
            prompt_reuse: empty_reuse(),
        };

        let plan = JointOptimizer::solve(&problem);
        assert_eq!(plan.kv_precision, KvPrecision::E4m3);
        assert_eq!(plan.active_kv_bytes, 100 * MIB);
        assert!(plan.expert_decisions.iter().all(|e| e.active));
        assert!(plan.vram_used_bytes <= 300 * MIB);
    }

    #[test]
    fn pareto_upgrades_highest_marginal_intelligence_per_byte_first() {
        // Two experts with identical byte sizes at Q2 (10 MiB) and Q4_0 (20 MiB),
        // but expert 1 has 10x higher curve-miss criticality than expert 0.
        // With VRAM enough for both at Q2 (20 MiB) plus 10 MiB spare, expert 1
        // must be upgraded to Q4_0 first.
        let problem = JointProblem {
            hardware: desktop_hw(30 * MIB, 0, 1.0),
            skeleton_vram_bytes: 0,
            active_kv_f16_bytes: 0,
            active_recurrent_bytes: 0,
            kv_e4m3_quality_penalty: 1.0,
            experts: vec![
                expert(0, 0.1, ExpertPrecision::Q4_0, 20 * MIB, 0.5, false),
                expert(1, 1.0, ExpertPrecision::Q4_0, 20 * MIB, 0.5, false),
            ],
            prompt_reuse: empty_reuse(),
        };

        let plan = JointOptimizer::solve(&problem);
        assert_eq!(plan.expert_decisions[0].precision, Some(ExpertPrecision::Q2));
        assert_eq!(plan.expert_decisions[1].precision, Some(ExpertPrecision::Q4_0));
    }
}
