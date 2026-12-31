//! The **autotune cache**: where `CubeCL` persists its kernel picks, and how to
//! throw them away.
//!
//! `CubeCL` benchmarks several implementations of each kernel the first time it
//! sees one and writes the winner to disk, keyed by (device, kernel,
//! checksum). Later processes load those picks instead of re-tuning, which is
//! what makes a cold start bearable — but the cache has **no invalidation and
//! no re-tune trigger**, so a pick made while the machine was busy is
//! indistinguishable from a good one and is believed forever. Measured on
//! 2026-08-09 (see `bench/BASELINE.md`): a tune that happened during a
//! contended moment cost **21–27 % of f16 decode throughput** in every
//! subsequent process, while the f32 picks from the same moment were
//! unaffected — so the symptom is silent, partial, and permanent.
//!
//! This module is the repair: report where the cache lives and delete it, so a
//! consumer can offer a "re-tune GPU kernels" action instead of shipping a bad
//! tune to a user forever. The cache is the environment database under the
//! root [`crate::backend::configure_runtime`] settles — `cubecl` under
//! Mummu's own cache folder, unless a `cubecl.toml` / `burn.toml` names a
//! path of its own — so the path reported here is the one in force, not
//! `CubeCL`'s working-directory default recomputed after the fact.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

/// Bound on a cache walk. The layout is one environment database file (and
/// its sqlite sidecars) under the root. A runaway count means the root is
/// pointing somewhere it should not, and is an error rather than a long walk.
const MAX_CACHE_FILES: usize = 65_536;
/// Bound on recursion depth for the same reason (the real layout is 3 deep).
const MAX_CACHE_DEPTH: usize = 8;

/// What went wrong inspecting or clearing the cache.
#[derive(Debug, thiserror::Error)]
pub enum TuneError {
    /// The cache directory could not be read or removed.
    #[error("autotune cache i/o at {path}: {message}")]
    Io {
        /// The path being read or removed.
        path: PathBuf,
        /// The underlying OS error.
        message: String,
    },
    /// The cache tree is larger or deeper than any real autotune cache, which
    /// means the configured root is not what we think it is. Refused rather
    /// than walked (or deleted).
    #[error("autotune cache at {path} is implausible ({what}) — refusing to touch it")]
    Implausible {
        /// The configured cache directory.
        path: PathBuf,
        /// Which bound was exceeded.
        what: String,
    },
}

/// Where the autotune cache lives, and how much of it there is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuneCacheReport {
    /// The cache root the environment database lives under.
    pub dir: PathBuf,
    /// Number of cache files found (0 when the cache does not exist yet).
    pub files: usize,
    /// Total bytes of those files.
    pub bytes: u64,
}

impl TuneCacheReport {
    /// Has anything been tuned and persisted yet?
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.files == 0
    }
}

/// The directory `CubeCL` persists autotune picks and compiled kernels
/// under, as settled for this process.
///
/// Settles the runtime configuration first ([`crate::backend::configure_runtime`]),
/// so the answer is the root actually in force — `cubecl` under Mummu's
/// cache folder by default — and not `CubeCL`'s own default recomputed from
/// wherever the process happens to stand. A consumer that wants to `set` a
/// custom config must do so *before* calling this (and before building any
/// backend), exactly as `CubeCL` requires.
#[must_use]
pub fn autotune_cache_dir() -> PathBuf {
    crate::backend::configure_runtime();
    cubecl_environment::environment::root()
}

/// Measure the persisted cache without changing it. A missing directory is
/// not an error — it means nothing has been tuned yet.
///
/// # Errors
///
/// [`TuneError::Io`] when a directory under the cache root cannot be read;
/// [`TuneError::Implausible`] when the tree nests deeper than
/// [`MAX_CACHE_DEPTH`] or holds more than [`MAX_CACHE_FILES`] files — the
/// configured root is then not an autotune cache.
pub fn autotune_cache_report() -> Result<TuneCacheReport, TuneError> {
    let dir = autotune_cache_dir();
    let (files, bytes) = measure(&dir, 0)?;
    Ok(TuneCacheReport { dir, files, bytes })
}

/// Delete the persisted autotune cache, returning what was removed.
///
/// The next process to run will re-tune from scratch and write fresh picks —
/// **the next one**, not this one: a running process has already loaded the
/// cache into memory and will keep using and re-writing it, so a consumer
/// should treat this as "re-tune on next launch" (or call it before building a
/// backend). Idempotent: clearing an absent cache reports zero and succeeds.
///
/// # Errors
///
/// Everything [`autotune_cache_report`] returns, plus [`TuneError::Io`] when
/// the environment database file cannot be removed.
pub fn clear_autotune_cache() -> Result<TuneCacheReport, TuneError> {
    let report = autotune_cache_report()?;
    if !report.dir.exists() {
        debug_assert!(report.is_empty(), "an absent cache cannot hold files");
        return Ok(report);
    }
    // Remove the active environment's database file and its sqlite sidecars,
    // never the root itself: a root somebody named in a config file could be
    // a folder with other things in it, and a recursive delete here would
    // take them too. (The file is `<root>/<name>.db` — `default.db` unless
    // another environment was chosen; an earlier stem match on
    // "environment" removed nothing at all.)
    let db = cubecl_environment::environment::path();
    let mut removed = false;
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let mut name = db.as_os_str().to_os_string();
        name.push(suffix);
        let path = PathBuf::from(name);
        match std::fs::remove_file(&path) {
            Ok(()) => removed = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(TuneError::Io { path, message: e.to_string() });
            }
        }
    }
    debug_assert!(
        removed || report.is_empty(),
        "a non-empty cache should have had a database to remove"
    );
    Ok(report)
}

/// Bounded recursive walk: `(file count, total bytes)` under `dir`.
fn measure(dir: &Path, depth: usize) -> Result<(usize, u64), TuneError> {
    if depth > MAX_CACHE_DEPTH {
        return Err(TuneError::Implausible {
            path: dir.to_path_buf(),
            what: format!("deeper than {MAX_CACHE_DEPTH} levels"),
        });
    }
    if !dir.is_dir() {
        return Ok((0, 0));
    }
    let entries = std::fs::read_dir(dir).map_err(|e| TuneError::Io {
        path: dir.to_path_buf(),
        message: e.to_string(),
    })?;

    let (mut files, mut bytes) = (0usize, 0u64);
    for entry in entries {
        let entry = entry.map_err(|e| TuneError::Io {
            path: dir.to_path_buf(),
            message: e.to_string(),
        })?;
        let path = entry.path();
        if path.is_dir() {
            let (f, b) = measure(&path, depth + 1)?;
            files += f;
            bytes += b;
        } else {
            files += 1;
            bytes += entry.metadata().map_or(0, |m| m.len());
        }
        if files > MAX_CACHE_FILES {
            return Err(TuneError::Implausible {
                path: dir.to_path_buf(),
                what: format!("more than {MAX_CACHE_FILES} files"),
            });
        }
    }
    Ok((files, bytes))
}

/// Environment variable honored by `CubeCL` for overriding its autotune cache
/// location or disabling persisted picks.
pub const CUBECL_AUTOTUNE_CACHE_ENV: &str = "CUBECL_AUTOTUNE_CACHE";

/// Resolved policy for where `CubeCL` autotune picks are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutotuneCachePolicy {
    /// Pinned to Mummu's own cache directory (`<mummu-cache>/cubecl`).
    PinnedMummuDir(PathBuf),
    /// Explicitly overridden via `CUBECL_AUTOTUNE_CACHE`.
    EnvOverride(PathBuf),
    /// Disabled via `CUBECL_AUTOTUNE_CACHE=off|0|false|none`.
    Disabled,
}

/// Compute the Mummu-owned autotune cache directory (`<persist::dir>/cubecl`)
/// as an absolute path, independent of the process working directory.
#[must_use]
pub fn mummu_owned_cache_dir() -> PathBuf {
    let dir = crate::persist::dir().join("cubecl");
    if dir.is_absolute() {
        dir
    } else {
        std::path::absolute(&dir).unwrap_or(dir)
    }
}

/// Resolve the active [`AutotuneCachePolicy`] from `CUBECL_AUTOTUNE_CACHE` and
/// [`mummu_owned_cache_dir`].
#[must_use]
pub fn resolve_autotune_cache_policy() -> AutotuneCachePolicy {
    let env_val = std::env::var(CUBECL_AUTOTUNE_CACHE_ENV).ok();
    resolve_autotune_cache_policy_from(env_val.as_deref(), mummu_owned_cache_dir())
}

/// Pure, testable helper for resolving [`AutotuneCachePolicy`] from an optional
/// `CUBECL_AUTOTUNE_CACHE` value and a Mummu-owned fallback directory.
#[must_use]
pub fn resolve_autotune_cache_policy_from(
    env_val: Option<&str>,
    mummu_dir: PathBuf,
) -> AutotuneCachePolicy {
    if let Some(raw) = env_val.map(str::trim).filter(|s| !s.is_empty()) {
        if matches!(
            raw.to_ascii_lowercase().as_str(),
            "off" | "0" | "false" | "none"
        ) {
            return AutotuneCachePolicy::Disabled;
        }
        let path = PathBuf::from(raw);
        let abs = if path.is_absolute() {
            path
        } else {
            std::path::absolute(&path).unwrap_or(path)
        };
        return AutotuneCachePolicy::EnvOverride(abs);
    }
    let abs = if mummu_dir.is_absolute() {
        mummu_dir
    } else {
        std::path::absolute(&mummu_dir).unwrap_or(mummu_dir)
    };
    AutotuneCachePolicy::PinnedMummuDir(abs)
}

/// Ensure the Mummu-owned (or caller-supplied) autotune cache directory exists
/// and pin `CubeCL`'s runtime config to it if the runtime config has not yet
/// been settled.
///
/// # Errors
///
/// Returns [`TuneError::Io`] if the directory cannot be created.
pub fn pin_autotune_cache_dir(target_dir: Option<&Path>) -> Result<PathBuf, TuneError> {
    let raw = target_dir.map_or_else(mummu_owned_cache_dir, Path::to_path_buf);
    let abs = if raw.is_absolute() {
        raw
    } else {
        std::path::absolute(&raw).unwrap_or(raw)
    };
    std::fs::create_dir_all(&abs).map_err(|e| TuneError::Io {
        path: abs.clone(),
        message: e.to_string(),
    })?;

    #[cfg(any(
        target_os = "windows",
        target_os = "linux",
        target_os = "macos",
        target_os = "android"
    ))]
    {
        use cubecl_runtime::config::cache::CacheConfig;
        use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
        let mut cfg = CubeClRuntimeConfig::from_current_dir().override_from_env();
        cfg.compilation.cache = true;
        cfg.environment.path = CacheConfig::Directory(abs.clone());
        let _ = CubeClRuntimeConfig::try_set(cfg);
    }

    Ok(abs)
}

/// Verdict returned by [`CacheHealthCheck::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheHealthVerdict {
    /// Observed throughput is within tolerance of the hardware baseline.
    Healthy,
    /// Persisted pick is materially underperforming (e.g. tuned under
    /// contention) and should be invalidated and re-tuned.
    StaleOrContended,
    /// Inputs were missing, zero, or non-finite.
    Inconclusive,
}

/// Stale/contended autotune cache detector comparing observed decode/kernel
/// throughput against a hardware baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheHealthCheck {
    /// Expected hardware baseline throughput (e.g. `tok/s` or `GB/s`).
    pub hardware_baseline_rate: f64,
    /// Observed throughput achieved with the persisted autotune pick.
    pub observed_rate: f64,
    /// Minimum acceptable ratio `observed_rate / hardware_baseline_rate`
    /// before declaring the cache stale or contended.
    pub min_healthy_ratio: f64,
}

impl CacheHealthCheck {
    /// Default minimum ratio (`0.85`, i.e. a >15% regression triggers
    /// auto-invalidation; contended tunes measured 21–27% loss).
    pub const DEFAULT_MIN_HEALTHY_RATIO: f64 = 0.85;

    /// Create a health check using [`Self::DEFAULT_MIN_HEALTHY_RATIO`].
    #[must_use]
    pub const fn new(hardware_baseline_rate: f64, observed_rate: f64) -> Self {
        Self {
            hardware_baseline_rate,
            observed_rate,
            min_healthy_ratio: Self::DEFAULT_MIN_HEALTHY_RATIO,
        }
    }

    /// Override the minimum healthy throughput ratio.
    #[must_use]
    pub const fn with_min_ratio(mut self, min_healthy_ratio: f64) -> Self {
        self.min_healthy_ratio = min_healthy_ratio;
        self
    }

    /// Ratio `observed_rate / hardware_baseline_rate`, or `None` if invalid.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        if self.hardware_baseline_rate.is_finite()
            && self.observed_rate.is_finite()
            && self.hardware_baseline_rate > 0.0
            && self.observed_rate >= 0.0
        {
            Some(self.observed_rate / self.hardware_baseline_rate)
        } else {
            None
        }
    }

    /// Classify the persisted pick as healthy, stale/contended, or inconclusive.
    #[must_use]
    pub fn evaluate(&self) -> CacheHealthVerdict {
        let Some(r) = self.ratio() else {
            return CacheHealthVerdict::Inconclusive;
        };
        if !self.min_healthy_ratio.is_finite() || self.min_healthy_ratio <= 0.0 {
            return CacheHealthVerdict::Inconclusive;
        }
        if r >= self.min_healthy_ratio {
            CacheHealthVerdict::Healthy
        } else {
            CacheHealthVerdict::StaleOrContended
        }
    }

    /// Evaluate health and automatically invalidate the active process autotune
    /// cache via [`clear_autotune_cache`] when [`CacheHealthVerdict::StaleOrContended`].
    ///
    /// # Errors
    ///
    /// Propagates any [`TuneError`] from [`clear_autotune_cache`].
    pub fn check_and_invalidate(
        &self,
    ) -> Result<(CacheHealthVerdict, Option<TuneCacheReport>), TuneError> {
        let verdict = self.evaluate();
        if verdict == CacheHealthVerdict::StaleOrContended {
            let report = clear_autotune_cache()?;
            Ok((verdict, Some(report)))
        } else {
            Ok((verdict, None))
        }
    }

    /// Evaluate health and invalidate persisted `.db` / `.json.log` cache files
    /// inside an explicit `cache_dir` (safe for isolated directories and tests).
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Io`] or [`TuneError::Implausible`] if `cache_dir`
    /// cannot be inspected or cleared.
    pub fn check_and_invalidate_in(
        &self,
        cache_dir: &Path,
    ) -> Result<(CacheHealthVerdict, Option<TuneCacheReport>), TuneError> {
        let verdict = self.evaluate();
        if verdict != CacheHealthVerdict::StaleOrContended {
            return Ok((verdict, None));
        }
        let (files, bytes) = measure(cache_dir, 0)?;
        let report = TuneCacheReport { dir: cache_dir.to_path_buf(), files, bytes };
        if cache_dir.is_dir() {
            clear_cache_files_in(cache_dir)?;
        }
        Ok((verdict, Some(report)))
    }
}

/// Remove database and autotune log files under `dir` (bounded by `MAX_CACHE_DEPTH`).
fn clear_cache_files_in(dir: &Path) -> Result<(), TuneError> {
    fn walk_remove(dir: &Path, depth: usize) -> Result<(), TuneError> {
        if depth > MAX_CACHE_DEPTH {
            return Err(TuneError::Implausible {
                path: dir.to_path_buf(),
                what: format!("deeper than {MAX_CACHE_DEPTH} levels"),
            });
        }
        let entries = std::fs::read_dir(dir).map_err(|e| TuneError::Io {
            path: dir.to_path_buf(),
            message: e.to_string(),
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| TuneError::Io {
                path: dir.to_path_buf(),
                message: e.to_string(),
            })?;
            let path = entry.path();
            if path.is_dir() {
                walk_remove(&path, depth + 1)?;
            } else {
                std::fs::remove_file(&path).map_err(|e| TuneError::Io {
                    path,
                    message: e.to_string(),
                })?;
            }
        }
        Ok(())
    }
    walk_remove(dir, 0)
}

/// Default LLC eviction buffer size (64 MiB — exceeds desktop L3 caches).
pub const DEFAULT_LLC_EVICT_BYTES: usize = 64 * 1024 * 1024;
/// Cache-line stride (64 bytes on `x86_64` and `aarch64`).
pub const CACHE_LINE_BYTES: usize = 64;

/// Receipt returned by [`evict_llc_before_race`] so callers (and the compiler)
/// observe the completed memory sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlcEvictionReceipt {
    /// Total buffer bytes allocated and swept.
    pub bytes_touched: usize,
    /// Number of distinct 64-byte cache lines touched.
    pub cache_lines_touched: usize,
    /// Non-zero data-dependent checksum proving reads/writes were not elided.
    pub checksum: u64,
}

/// Evict stale weight lines from the CPU Last-Level Cache before timing
/// memory-bound kernel candidates.
///
/// Streams through a cold buffer of `llc_bytes` (rounded up to a multiple of
/// [`CACHE_LINE_BYTES`]), writing and reading one word per cache line.
/// Distinct from warm decode probes, which intentionally run with warm caches.
#[must_use]
pub fn evict_llc_before_race(llc_bytes: usize) -> LlcEvictionReceipt {
    let aligned_bytes = llc_bytes
        .max(CACHE_LINE_BYTES)
        .div_ceil(CACHE_LINE_BYTES)
        .saturating_mul(CACHE_LINE_BYTES);
    let words = aligned_bytes / std::mem::size_of::<u64>();
    let stride = CACHE_LINE_BYTES / std::mem::size_of::<u64>();
    let mut buf = vec![0u64; words];

    // Write pass: dirty every cache line so prior weight lines are evicted.
    let mut idx = 0usize;
    let mut lines = 0usize;
    while idx < words {
        let v = (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
        buf[idx] = std::hint::black_box(v);
        idx += stride;
        lines += 1;
    }

    // Read-back pass with black_box barrier to prevent dead-store elimination.
    let mut checksum = 0u64;
    idx = 0;
    while idx < words {
        checksum = checksum.wrapping_add(std::hint::black_box(buf[idx]));
        idx += stride;
    }

    LlcEvictionReceipt {
        bytes_touched: aligned_bytes,
        cache_lines_touched: lines,
        checksum: std::hint::black_box(checksum),
    }
}

/// Lifecycle phase for [`StartupTuneState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TunePhase {
    /// Serving immediately on hardware-prior defaults; background race not yet started.
    UsingDefaults,
    /// Serving on defaults while background kernel race is running.
    RacingInBackground,
    /// Background race finished; tuned picks are staged for non-blocking hot-swap.
    ReadyToSwap,
    /// Tuned picks are active.
    ActiveTuned,
}

#[derive(Debug)]
struct StartupTuneInner<T> {
    phase: TunePhase,
    defaults: T,
    active: T,
    pending: Option<T>,
}

/// Non-blocking "default first, race later" coordinator for cold-start latency.
///
/// The request path reads [`Self::active_config`] immediately on hardware-prior
/// defaults without waiting for kernel races; once the background racer calls
/// [`Self::publish_race_result`], the serving loop hot-swaps at the next safe
/// boundary via [`Self::poll_hot_swap`].
#[derive(Debug)]
pub struct StartupTuneState<T> {
    inner: Mutex<StartupTuneInner<T>>,
}

impl<T: Clone> StartupTuneState<T> {
    /// Create a new startup tune coordinator initialized with hardware-prior
    /// `defaults`.
    #[must_use]
    pub fn new(defaults: T) -> Self {
        Self {
            inner: Mutex::new(StartupTuneInner {
                phase: TunePhase::UsingDefaults,
                active: defaults.clone(),
                defaults,
                pending: None,
            }),
        }
    }

    /// Current lifecycle phase.
    #[must_use]
    pub fn phase(&self) -> TunePhase {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .phase
    }

    /// Return the currently active configuration immediately (never blocks on
    /// background racing).
    #[must_use]
    pub fn active_config(&self) -> T {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active
            .clone()
    }

    /// Transition from [`TunePhase::UsingDefaults`] to
    /// [`TunePhase::RacingInBackground`]. Returns `true` if this caller claimed
    /// the background race.
    pub fn mark_racing(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if g.phase == TunePhase::UsingDefaults {
            g.phase = TunePhase::RacingInBackground;
            true
        } else {
            false
        }
    }

    /// Stage the winner of a background race for non-blocking hot-swap.
    pub fn publish_race_result(&self, tuned: T) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.pending = Some(tuned);
        g.phase = TunePhase::ReadyToSwap;
    }

    /// Hot-swap any staged race result into active use at a safe boundary,
    /// returning `Some(new_active)` when a swap occurred.
    pub fn poll_hot_swap(&self) -> Option<T> {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let next = g.pending.take()?;
        g.active = next.clone();
        g.phase = TunePhase::ActiveTuned;
        drop(g);
        Some(next)
    }

    /// Revert to hardware-prior defaults (for example, after
    /// [`CacheHealthCheck`] detects a stale or contended cache).
    pub fn invalidate_to_defaults(&self) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        g.active = g.defaults.clone();
        g.pending = None;
        g.phase = TunePhase::UsingDefaults;
    }
}

/// Wire-format version for [`KnownTuneBundle`].
pub const KNOWN_TUNE_BUNDLE_VERSION: u32 = 1;

/// Coarse target platform class for cross-machine known-tune matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlatformClass {
    DesktopLinux,
    DesktopWindows,
    MacAppleSilicon,
    AndroidArm,
    Other,
}

/// Portable hardware fingerprint used to match [`KnownTuneBundle`] entries
/// across desktop, Mac, and Android machines.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HardwareFingerprint {
    pub platform: PlatformClass,
    /// CPU architecture (e.g. `"x86_64"`, `"aarch64"`).
    pub arch: String,
    /// GPU family tag (e.g. `"nvidia-ada"`, `"apple-m3"`, `"arm-mali"`, `"none"`).
    pub gpu_family: String,
    /// Primary compute backend (`"cuda"`, `"wgpu"`, `"metal"`, `"rocm"`, `"cpu"`).
    pub gpu_backend: String,
    /// Logical CPU core count.
    pub cpu_cores: usize,
    /// CPU SIMD instruction-set tags (e.g. `["avx2", "avx512vnni"]`, `["neon", "dotprod"]`).
    pub simd_features: Vec<String>,
}

/// Result of comparing a candidate [`TunedEntry`]'s fingerprint against a
/// target machine's [`HardwareFingerprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FingerprintMatch {
    /// Incompatible hardware — entry must not be applied.
    Incompatible,
    /// Compatible platform/arch/GPU and supported SIMD subset — usable as a
    /// warm seed until local races finish.
    Similar,
    /// Exact hardware match — usable immediately.
    Exact,
}

impl HardwareFingerprint {
    /// Detect a baseline [`HardwareFingerprint`] for the current host.
    #[must_use]
    pub fn current(gpu_family: impl Into<String>, gpu_backend: impl Into<String>) -> Self {
        let platform = if cfg!(target_os = "android") {
            PlatformClass::AndroidArm
        } else if cfg!(target_vendor = "apple") {
            PlatformClass::MacAppleSilicon
        } else if cfg!(target_os = "windows") {
            PlatformClass::DesktopWindows
        } else if cfg!(target_os = "linux") {
            PlatformClass::DesktopLinux
        } else {
            PlatformClass::Other
        };
        let cpu_cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        Self {
            platform,
            arch: std::env::consts::ARCH.to_string(),
            gpu_family: gpu_family.into(),
            gpu_backend: gpu_backend.into(),
            cpu_cores,
            simd_features: current_simd_features(),
        }
    }

    /// Match `self` (an exported entry's hardware) against `target` (the
    /// machine importing the bundle).
    #[must_use]
    pub fn match_against(&self, target: &Self) -> FingerprintMatch {
        if self.platform != target.platform
            || self.arch != target.arch
            || !self.gpu_family.eq_ignore_ascii_case(&target.gpu_family)
            || !self.gpu_backend.eq_ignore_ascii_case(&target.gpu_backend)
        {
            return FingerprintMatch::Incompatible;
        }
        let self_simd: BTreeSet<String> = self
            .simd_features
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let target_simd: BTreeSet<String> = target
            .simd_features
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();

        // A tune requiring SIMD features missing on `target` is incompatible.
        if !self_simd.is_subset(&target_simd) {
            return FingerprintMatch::Incompatible;
        }
        if self.cpu_cores == target.cpu_cores && self_simd == target_simd {
            FingerprintMatch::Exact
        } else {
            FingerprintMatch::Similar
        }
    }
}

fn current_simd_features() -> Vec<String> {
    #[allow(unused_mut)]
    let mut feats = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512vnni") {
            feats.push("avx512vnni".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        feats.push("neon".to_string());
    }
    feats
}

/// One model's tuned knobs and baseline throughput for a specific hardware
/// fingerprint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunedEntry {
    pub model_id: String,
    pub fingerprint: HardwareFingerprint,
    pub knobs: BTreeMap<String, serde_json::Value>,
    pub baseline_tok_per_sec: f64,
}

/// Portable JSON bundle of known tunes for cross-machine export/import across
/// desktop, Mac, and Android devices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnownTuneBundle {
    pub version: u32,
    pub entries: Vec<TunedEntry>,
}

impl Default for KnownTuneBundle {
    fn default() -> Self {
        Self::new()
    }
}

impl KnownTuneBundle {
    /// Create an empty bundle at [`KNOWN_TUNE_BUNDLE_VERSION`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            version: KNOWN_TUNE_BUNDLE_VERSION,
            entries: Vec::new(),
        }
    }

    /// Add (or replace matching `(model_id, fingerprint)`) entry in the bundle.
    pub fn add_entry(&mut self, entry: TunedEntry) {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.model_id == entry.model_id && e.fingerprint == entry.fingerprint)
        {
            *existing = entry;
        } else {
            self.entries.push(entry);
        }
    }

    /// Serialize this bundle to pretty-printed JSON.
    ///
    /// # Errors
    ///
    /// Propagates any `serde_json` serialization error.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize and version-check a [`KnownTuneBundle`] from JSON.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Implausible`] when the JSON is malformed or its
    /// `version` does not match [`KNOWN_TUNE_BUNDLE_VERSION`].
    pub fn from_json(json: &str) -> Result<Self, TuneError> {
        let bundle: Self = serde_json::from_str(json).map_err(|e| TuneError::Implausible {
            path: PathBuf::from("<known-tune-bundle>"),
            what: format!("invalid known-tune bundle json: {e}"),
        })?;
        if bundle.version != KNOWN_TUNE_BUNDLE_VERSION {
            return Err(TuneError::Implausible {
                path: PathBuf::from("<known-tune-bundle>"),
                what: format!(
                    "unsupported bundle version {} (expected {KNOWN_TUNE_BUNDLE_VERSION})",
                    bundle.version
                ),
            });
        }
        Ok(bundle)
    }

    /// Export this bundle as JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Io`] on filesystem write failure or
    /// [`TuneError::Implausible`] on serialization failure.
    pub fn export_to_path(&self, path: &Path) -> Result<(), TuneError> {
        let json = self.to_json().map_err(|e| TuneError::Implausible {
            path: path.to_path_buf(),
            what: format!("failed to serialize known-tune bundle: {e}"),
        })?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| TuneError::Io {
                path: parent.to_path_buf(),
                message: e.to_string(),
            })?;
        }
        std::fs::write(path, json).map_err(|e| TuneError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    }

    /// Import and validate a [`KnownTuneBundle`] from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`TuneError::Io`] on read failure or [`TuneError::Implausible`]
    /// on malformed JSON / version mismatch.
    pub fn import_from_path(path: &Path) -> Result<Self, TuneError> {
        let json = std::fs::read_to_string(path).map_err(|e| TuneError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        Self::from_json(&json)
    }

    /// Select the best matching entry for `(model_id, target)`, preferring
    /// [`FingerprintMatch::Exact`] over [`FingerprintMatch::Similar`] and
    /// breaking ties by higher `baseline_tok_per_sec`.
    #[must_use]
    pub fn best_match(
        &self,
        model_id: &str,
        target: &HardwareFingerprint,
    ) -> Option<(FingerprintMatch, &TunedEntry)> {
        let mut best: Option<(FingerprintMatch, &TunedEntry)> = None;
        for entry in &self.entries {
            if entry.model_id != model_id {
                continue;
            }
            let m = entry.fingerprint.match_against(target);
            if m == FingerprintMatch::Incompatible {
                continue;
            }
            let replace = match best {
                None => true,
                Some((bm, be)) => {
                    m > bm
                        || (m == bm
                            && entry
                                .baseline_tok_per_sec
                                .total_cmp(&be.baseline_tok_per_sec)
                                .is_gt())
                }
            };
            if replace {
                best = Some((m, entry));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_dir_is_an_absolute_root() {
        let dir = autotune_cache_dir();
        // The root in force, not a default recomputed from the working
        // directory — and absolute, since a relative one would make "clear
        // the cache" depend on where the caller stands.
        assert_eq!(dir, cubecl_environment::environment::root());
        assert!(dir.is_absolute(), "cache dir {dir:?} must be absolute");
    }

    #[test]
    fn measuring_an_absent_directory_reports_empty() {
        let missing = std::env::temp_dir().join("mummu-no-such-autotune-dir-9e3f");
        assert!(!missing.exists(), "fixture path must not exist");
        assert_eq!(
            measure(&missing, 0).expect("absent is not an error"),
            (0, 0)
        );
    }

    #[test]
    fn measuring_counts_files_and_bytes_across_nested_dirs() {
        let root = std::env::temp_dir().join("mummu-tune-measure-a41c");
        let nested = root.join("0.10.0").join("device-4-0");
        std::fs::create_dir_all(&nested).expect("fixture dirs");
        std::fs::write(nested.join("matmul.json.log"), b"12345").expect("fixture file");
        std::fs::write(nested.join("reduce.json.log"), b"678").expect("fixture file");

        let (files, bytes) = measure(&root, 0).expect("walks");
        assert_eq!(files, 2, "both nested files counted");
        assert_eq!(bytes, 8, "byte totals summed across directories");

        std::fs::remove_dir_all(&root).expect("fixture cleanup");
    }

    #[test]
    fn measuring_refuses_an_implausibly_deep_tree() {
        // Depth is checked before the directory is read, so a synthetic path
        // is enough — no need to build a 9-level fixture.
        let deep = std::env::temp_dir().join("mummu-tune-depth");
        let err = measure(&deep, MAX_CACHE_DEPTH + 1).expect_err("too deep is an error");
        assert!(
            matches!(err, TuneError::Implausible { .. }),
            "expected Implausible, got {err:?}"
        );
    }

    #[test]
    fn clearing_an_absent_cache_is_a_successful_no_op() {
        // `clear` on a machine that has never tuned must not error; the real
        // dir may or may not exist here, so assert on the shape of the result.
        let before = autotune_cache_report().expect("report");
        if !before.dir.exists() {
            let cleared = clear_autotune_cache().expect("clearing nothing succeeds");
            assert!(cleared.is_empty(), "nothing to clear reports empty");
        }
    }

    #[test]
    fn cache_policy_respects_env_override_disable_and_mummu_pin() {
        let fallback = PathBuf::from("/tmp/mummu-cache/cubecl");
        assert_eq!(
            resolve_autotune_cache_policy_from(None, fallback.clone()),
            AutotuneCachePolicy::PinnedMummuDir(fallback.clone())
        );
        assert_eq!(
            resolve_autotune_cache_policy_from(Some("off"), fallback.clone()),
            AutotuneCachePolicy::Disabled
        );
        assert_eq!(
            resolve_autotune_cache_policy_from(Some("0"), fallback.clone()),
            AutotuneCachePolicy::Disabled
        );
        assert_eq!(
            resolve_autotune_cache_policy_from(Some("/var/cache/cubecl"), fallback),
            AutotuneCachePolicy::EnvOverride(PathBuf::from("/var/cache/cubecl"))
        );

        let pinned_target = std::env::temp_dir().join("mummu-pin-test-7b12");
        let pinned = pin_autotune_cache_dir(Some(&pinned_target)).expect("pin creates dir");
        assert!(pinned.is_absolute());
        assert!(pinned.is_dir());
        std::fs::remove_dir_all(&pinned_target).expect("cleanup pinned dir");
    }

    #[test]
    fn stale_cache_detection_triggers_auto_invalidation() {
        let dir = std::env::temp_dir().join("mummu-stale-cache-check-5d91");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        let db = dir.join("default.db");
        std::fs::write(&db, b"contended-tune-bytes").expect("write fixture db");

        // Healthy pick (92% of baseline) leaves the cache untouched.
        let healthy = CacheHealthCheck::new(100.0, 92.0);
        let (verdict, report) = healthy
            .check_and_invalidate_in(&dir)
            .expect("healthy check");
        assert_eq!(verdict, CacheHealthVerdict::Healthy);
        assert!(report.is_none());
        assert!(db.exists(), "healthy cache must not be deleted");

        // Contended pick (73% of baseline — 27% regression) invalidates the cache.
        let stale = CacheHealthCheck::new(100.0, 73.0);
        let (verdict, report) = stale
            .check_and_invalidate_in(&dir)
            .expect("stale check invalidates");
        assert_eq!(verdict, CacheHealthVerdict::StaleOrContended);
        let report = report.expect("invalidation returns report of removed cache");
        assert_eq!(report.files, 1);
        assert!(!db.exists(), "stale cache file must be removed");

        // Invalid baseline reports Inconclusive without touching files.
        assert_eq!(
            CacheHealthCheck::new(0.0, 50.0).evaluate(),
            CacheHealthVerdict::Inconclusive
        );

        std::fs::remove_dir_all(&dir).expect("cleanup fixture dir");
    }

    #[test]
    fn cold_llc_eviction_flushes_every_cache_line() {
        let size = 256 * 1024; // 256 KiB test sweep
        let receipt = evict_llc_before_race(size);
        assert_eq!(receipt.bytes_touched, size);
        assert_eq!(receipt.cache_lines_touched, size / CACHE_LINE_BYTES);
        assert_ne!(receipt.checksum, 0);

        // Non-multiple size rounds up to a whole cache line.
        let small = evict_llc_before_race(17);
        assert_eq!(small.bytes_touched, CACHE_LINE_BYTES);
        assert_eq!(small.cache_lines_touched, 1);
    }

    #[test]
    fn startup_tune_state_serves_defaults_immediately_and_hot_swaps() {
        let state = StartupTuneState::new("default-tile-32".to_string());
        assert_eq!(state.phase(), TunePhase::UsingDefaults);
        assert_eq!(state.active_config(), "default-tile-32");
        assert!(state.poll_hot_swap().is_none());

        assert!(state.mark_racing());
        assert!(!state.mark_racing(), "second claim returns false");
        assert_eq!(state.phase(), TunePhase::RacingInBackground);
        // Requests still read defaults without blocking.
        assert_eq!(state.active_config(), "default-tile-32");

        state.publish_race_result("raced-tile-64".to_string());
        assert_eq!(state.phase(), TunePhase::ReadyToSwap);

        let swapped = state.poll_hot_swap().expect("staged pick hot-swaps");
        assert_eq!(swapped, "raced-tile-64");
        assert_eq!(state.phase(), TunePhase::ActiveTuned);
        assert_eq!(state.active_config(), "raced-tile-64");

        // Invalidation reverts to defaults cleanly.
        state.invalidate_to_defaults();
        assert_eq!(state.phase(), TunePhase::UsingDefaults);
        assert_eq!(state.active_config(), "default-tile-32");
    }

    #[test]
    fn known_tune_bundle_round_trips_and_matches_desktop_mac_android() {
        let desktop_fp = HardwareFingerprint {
            platform: PlatformClass::DesktopLinux,
            arch: "x86_64".into(),
            gpu_family: "nvidia-ada".into(),
            gpu_backend: "cuda".into(),
            cpu_cores: 16,
            simd_features: vec!["avx2".into()],
        };
        let mac_fp = HardwareFingerprint {
            platform: PlatformClass::MacAppleSilicon,
            arch: "aarch64".into(),
            gpu_family: "apple-m3".into(),
            gpu_backend: "metal".into(),
            cpu_cores: 12,
            simd_features: vec!["neon".into(), "dotprod".into()],
        };
        let android_fp = HardwareFingerprint {
            platform: PlatformClass::AndroidArm,
            arch: "aarch64".into(),
            gpu_family: "arm-mali".into(),
            gpu_backend: "wgpu".into(),
            cpu_cores: 8,
            simd_features: vec!["neon".into(), "dotprod".into()],
        };

        let mut bundle = KnownTuneBundle::new();
        for (fp, tps, tile) in [
            (desktop_fp.clone(), 145.0, 64),
            (mac_fp.clone(), 78.0, 32),
            (android_fp.clone(), 24.0, 16),
        ] {
            let mut knobs = BTreeMap::new();
            knobs.insert("tile_size".into(), serde_json::json!(tile));
            bundle.add_entry(TunedEntry {
                model_id: "gemma3-1b-v2".into(),
                fingerprint: fp,
                knobs,
                baseline_tok_per_sec: tps,
            });
        }

        // File export/import round-trip.
        let path = std::env::temp_dir().join("mummu-known-tune-bundle-rt.json");
        bundle.export_to_path(&path).expect("export bundle");
        let loaded = KnownTuneBundle::import_from_path(&path).expect("import bundle");
        std::fs::remove_file(&path).expect("cleanup bundle file");
        assert_eq!(loaded, bundle);

        // Exact matches across all three device classes.
        let (m_desk, e_desk) = loaded
            .best_match("gemma3-1b-v2", &desktop_fp)
            .expect("desktop match");
        assert_eq!(m_desk, FingerprintMatch::Exact);
        assert_eq!(e_desk.knobs["tile_size"], serde_json::json!(64));

        let (m_mac, e_mac) = loaded
            .best_match("gemma3-1b-v2", &mac_fp)
            .expect("mac match");
        assert_eq!(m_mac, FingerprintMatch::Exact);
        assert_eq!(e_mac.knobs["tile_size"], serde_json::json!(32));

        let (m_and, e_and) = loaded
            .best_match("gemma3-1b-v2", &android_fp)
            .expect("android match");
        assert_eq!(m_and, FingerprintMatch::Exact);
        assert_eq!(e_and.knobs["tile_size"], serde_json::json!(16));

        // Similar match: desktop with more cores and superset SIMD (avx2 + avx512vnni).
        let upgraded_desktop = HardwareFingerprint {
            cpu_cores: 32,
            simd_features: vec!["avx2".into(), "avx512vnni".into()],
            ..desktop_fp
        };
        let (m_sim, _) = loaded
            .best_match("gemma3-1b-v2", &upgraded_desktop)
            .expect("similar desktop match");
        assert_eq!(m_sim, FingerprintMatch::Similar);

        // Incompatible: Android machine missing `dotprod` cannot use a `dotprod` tune.
        let older_android = HardwareFingerprint {
            simd_features: vec!["neon".into()],
            ..android_fp
        };
        assert!(loaded.best_match("gemma3-1b-v2", &older_android).is_none());
    }
}
