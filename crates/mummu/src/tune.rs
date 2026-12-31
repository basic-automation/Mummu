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
//! Mummu's own cache folder, unless a `cubecl.toml` / `burn.toml` names an
//! explicit directory of its own — so the path reported here is the one in
//! force, not `CubeCL`'s working-directory default recomputed after the fact.
//!
//! It is also the automatic half of the repair: a persisted pick that is
//! measured underperforming on a quiet machine ([`note_underperformance`])
//! clears the cache and leaves a marker the next process consumes at
//! startup, before any GPU client opens the database, so the re-tune
//! actually happens instead of the bad pick being believed again. And it
//! owns cold-cache timing hygiene for the host races in [`crate::auto`]:
//! [`evict_llc`] before a memory-bound candidate is timed, never before a
//! decode probe, which is measured warm because decode runs warm.

use std::path::{Path, PathBuf};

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
    /// Are picks persisted at all? `CUBECL_AUTOTUNE_CACHE=0` (or
    /// `disable_cache` in a config file) turns persistence off: every
    /// process re-tunes, and there is no stale pick to clear.
    pub enabled: bool,
    /// Is the root under Mummu's own cache folder ([`crate::persist::dir`]),
    /// where Mummu can find and clear it? An explicit directory named in a
    /// config file, and a test build's shared project cache, are not.
    pub mummu_owned: bool,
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

/// Are autotune picks persisted, as settled for this process?
/// `CUBECL_AUTOTUNE_CACHE` is `CubeCL`'s own switch (`0`/`false`/`off`
/// disables the persistent cache, the in-memory one still tunes once per
/// process); it is read through the settled configuration, so a config
/// file's `disable_cache` counts too, and the answer is the one in force
/// rather than the variable re-read after the fact.
#[must_use]
pub fn autotune_cache_enabled() -> bool {
    use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig};
    crate::backend::configure_runtime();
    !CubeClRuntimeConfig::get().autotune.disable_cache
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
    let mummu_owned = dir.starts_with(crate::persist::dir());
    Ok(TuneCacheReport { dir, files, bytes, enabled: autotune_cache_enabled(), mummu_owned })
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
    let removed = clear_settled_cache()?;
    debug_assert!(
        removed || report.is_empty(),
        "a non-empty cache should have had a database to remove"
    );
    Ok(report)
}

/// Remove the active environment's database file and its sqlite sidecars,
/// never the root itself: a root somebody named in a config file could be
/// a folder with other things in it, and a recursive delete here would
/// take them too. (The file is `<root>/<name>.db` — `default.db` unless
/// another environment was chosen; an earlier stem match on
/// "environment" removed nothing at all.) Whether anything was removed.
/// The configuration must already be settled: this is the half of
/// [`clear_autotune_cache`] that [`crate::backend::configure_runtime`]
/// can call from inside settling it, where asking again would deadlock.
fn clear_settled_cache() -> Result<bool, TuneError> {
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
    Ok(removed)
}

/// How much slower than expected a persisted pick may read before it is
/// the pick, not the moment: the contended tune that motivated this
/// module cost 21–27 % of decode throughput, and [`crate::auto`]'s races
/// treat a 15 % gap as clear of drift. Inside that, noise; past it, on a
/// quiet machine, stale.
pub const UNDERPERFORM_GAP: f64 = 0.15;

/// What a persisted pick's measured performance says to do about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Retune {
    /// As expected, or better: the pick stands.
    Healthy,
    /// Slower than expected, but the machine was busy: contention
    /// explains it, and clearing the cache would only re-tune into the
    /// same contention. Measure again when quiet.
    Contended,
    /// Slower than expected on a quiet machine: the pick was timed
    /// contended, or the machine changed under it. Clear and re-tune.
    Retune,
    /// No comparable expectation (unmeasured, non-finite, non-positive):
    /// nothing is known, so nothing is cleared on a guess.
    Unknown,
}

/// Judge `observed_s` against the `expected_s` the same work took when
/// the pick was made (or a known tune says it takes), on a machine that
/// is `busy` or not. Pure: [`note_underperformance`] acts on it.
#[must_use]
pub fn assess_pick(expected_s: f64, observed_s: f64, busy: bool) -> Retune {
    if !expected_s.is_finite() || !observed_s.is_finite() || expected_s <= 0.0 || observed_s <= 0.0 {
        return Retune::Unknown;
    }
    if observed_s <= expected_s * (1.0 + UNDERPERFORM_GAP) {
        Retune::Healthy
    } else if busy {
        Retune::Contended
    } else {
        Retune::Retune
    }
}

/// Where a re-tune asked for by one process waits for the next
/// ([`crate::persist`]): the running process has the cache in memory and
/// may write it back on the way out, so clearing the files alone does
/// not guarantee the next process races afresh — consuming this marker
/// at startup, before any GPU client opens the database, does.
const RETUNE_PENDING: &str = "autotune-retune-v1";

/// Is a re-tune waiting for the next process ([`note_underperformance`])?
#[must_use]
pub fn retune_pending() -> bool {
    crate::persist::peek(RETUNE_PENDING).is_some()
}

/// A persisted pick was measured: `observed_s` for work that took
/// `expected_s` when it was picked, on a machine that is `busy` or not
/// ([`crate::auto::machine_busy`]). On [`Retune::Retune`] the cache is
/// cleared and the next process is told to clear it again at startup
/// ([`retune_pending`]), so the re-tune is automatic rather than a
/// button somebody has to find. With persistence off
/// (`CUBECL_AUTOTUNE_CACHE=0`) there is no persisted pick to blame and
/// nothing is cleared.
///
/// # Errors
///
/// [`TuneError::Io`] when the environment database cannot be removed;
/// the pending marker is left in place then, so the next process tries
/// again at startup.
pub fn note_underperformance(expected_s: f64, observed_s: f64, busy: bool) -> Result<Retune, TuneError> {
    let verdict = assess_pick(expected_s, observed_s, busy);
    if verdict != Retune::Retune || !autotune_cache_enabled() {
        return Ok(verdict);
    }
    // Marker first: if clearing fails, or this process writes the cache
    // back on exit, the next startup still clears it.
    crate::persist::note(RETUNE_PENDING, &format!("{expected_s} {observed_s}"));
    clear_autotune_cache()?;
    Ok(verdict)
}

/// Take a waiting re-tune ([`retune_pending`]) at startup: clear the
/// settled cache and drop the marker. Called by
/// [`crate::backend::configure_runtime`] from inside settling the
/// configuration, before any GPU client opens the database, so it must
/// not settle anything itself. Best effort: a database that cannot be
/// removed keeps its marker and is tried again next start.
pub(crate) fn consume_retune_pending() {
    if retune_pending() && clear_settled_cache().is_ok() {
        crate::persist::remove(RETUNE_PENDING);
    }
}

/// Bytes of eviction buffer for a last-level cache of `llc` bytes: twice
/// it, so set associativity cannot keep the candidate's lines resident,
/// clamped so a huge server LLC does not cost a huge allocation (the
/// eviction is then partial, which the caller accepts: it equalises
/// candidates, it does not promise a cold machine) and an unknown LLC
/// still gets a buffer past any consumer part's.
fn eviction_bytes(llc: Option<u64>) -> usize {
    const MIB: u64 = 1 << 20;
    let llc = llc.filter(|b| *b > 0).unwrap_or(32 * MIB);
    usize::try_from(llc.saturating_mul(2).clamp(8 * MIB, 64 * MIB)).unwrap_or(64 << 20)
}

/// This processor's last-level cache, bytes, where the system will say:
/// the deepest cache level in sysfs on Linux/Android, else the L2
/// [`crate::backend::cpu_l2_cache_bytes`] reads (Apple's is its last
/// level for this purpose), else `None`.
fn llc_bytes() -> Option<u64> {
    static LLC: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LLC.get_or_init(llc_bytes_uncached)
}

fn llc_bytes_uncached() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let deepest = (0..8).filter_map(|i| {
            let base = format!("/sys/devices/system/cpu/cpu0/cache/index{i}");
            let level: u32 = std::fs::read_to_string(format!("{base}/level")).ok()?.trim().parse().ok()?;
            let size = std::fs::read_to_string(format!("{base}/size")).ok()?;
            let size = size.trim();
            let (digits, scale) = match size.strip_suffix('K') {
                Some(d) => (d, 1u64 << 10),
                None => match size.strip_suffix('M') {
                    Some(d) => (d, 1u64 << 20),
                    None => (size, 1),
                },
            };
            Some((level, digits.trim().parse::<u64>().ok()? * scale))
        });
        if let Some((_, bytes)) = deepest.max_by_key(|(level, _)| *level).filter(|(_, b)| *b > 0) {
            return Some(bytes);
        }
    }
    crate::backend::cpu_l2_cache_bytes()
}

/// Evict the host last-level cache, returning how many bytes were
/// touched. Call before timing a memory-bound kernel candidate whose
/// working set would otherwise still be resident from the previous
/// candidate (or its own warm-up), which flatters whichever variant
/// re-reads what it just wrote. Do **not** call before a decode probe:
/// decode re-reads the same weights every token and is measured warm
/// because it runs warm ([`crate::auto`]'s races keep that split).
/// The buffer is kept per thread and reused; the first call allocates.
pub fn evict_llc() -> usize {
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        static GENERATION: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    let want = eviction_bytes(llc_bytes());
    BUFFER.with(|buffer| {
        let mut buffer = buffer.borrow_mut();
        if buffer.len() < want {
            buffer.resize(want, 0);
        }
        // A fresh value each call, one write per cache line: reads alone
        // can be served without displacing dirty lines, and writing the
        // same value back may be optimised into nothing.
        let generation = GENERATION.with(|g| {
            let next = g.get().wrapping_add(1);
            g.set(next);
            next
        });
        let mut sum = 0u64;
        for line in buffer[..want].chunks_mut(64) {
            line[0] = generation;
            sum = sum.wrapping_add(u64::from(line[0]));
        }
        std::hint::black_box(sum);
        want
    })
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
    fn a_pick_is_only_stale_when_it_underperforms_on_a_quiet_machine() {
        // The measured contended tune cost 21-27%: past the gap, quiet.
        assert_eq!(assess_pick(1.0, 1.25, false), Retune::Retune);
        assert_eq!(assess_pick(1.0, 1.25, true), Retune::Contended, "contention explains it; do not re-tune into it");
        assert_eq!(assess_pick(1.0, 1.10, false), Retune::Healthy, "inside drift");
        assert_eq!(assess_pick(1.0, 0.9, false), Retune::Healthy);
        assert_eq!(assess_pick(1.0, 1.0 + UNDERPERFORM_GAP, false), Retune::Healthy, "the gap itself is not past it");
        for (expected, observed) in [(0.0, 1.0), (1.0, 0.0), (f64::NAN, 1.0), (1.0, f64::INFINITY), (-1.0, 1.0)] {
            assert_eq!(assess_pick(expected, observed, false), Retune::Unknown, "{expected} -> {observed}");
        }
        // Acting on it needs a real cache; the verdict alone must not
        // clear or mark anything.
        assert_eq!(note_underperformance(1.0, 1.25, true).expect("contended is not an error"), Retune::Contended);
        assert_eq!(note_underperformance(0.0, 1.0, false).expect("unknown is not an error"), Retune::Unknown);
    }

    #[test]
    fn the_eviction_buffer_covers_the_llc_without_growing_without_bound() {
        const MIB: usize = 1 << 20;
        assert_eq!(eviction_bytes(Some(32 * MIB as u64)), 64 * MIB, "twice the LLC");
        assert_eq!(eviction_bytes(Some(1 << 20)), 8 * MIB, "floored past a small cache");
        assert_eq!(eviction_bytes(Some(512 * MIB as u64)), 64 * MIB, "capped: the buffer is kept per thread");
        assert_eq!(eviction_bytes(None), 64 * MIB, "unknown still evicts a consumer LLC");
        assert_eq!(eviction_bytes(Some(0)), 64 * MIB);
        assert!(evict_llc() >= 8 * MIB, "and touching it works");
    }

    #[test]
    fn the_report_says_whether_picks_persist_and_who_owns_the_root() {
        let report = autotune_cache_report().expect("report");
        assert_eq!(report.enabled, autotune_cache_enabled());
        assert_eq!(report.mummu_owned, report.dir.starts_with(crate::persist::dir()));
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
}
