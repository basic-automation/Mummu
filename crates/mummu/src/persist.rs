//! Small on-disk cache for things Mummu works out once per machine or model
//! (thread-count tunes, calibrations) so later processes start already tuned.
//! Mummu manages it: no consumer action needed. The directory is
//! `$MUMMU_CACHE_DIR`, else `$XDG_CACHE_HOME/mummu`, else `$HOME/.cache/mummu`,
//! else the OS temp dir; an app without those (Android) may call [`set_dir`]
//! once with its own cache directory. Every write is best-effort and atomic
//! (temp file + rename); a failed read means "not cached".

use std::path::PathBuf;
use std::sync::OnceLock;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Use `dir` for the cache (call before the first model load to take effect).
pub fn set_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// This user's cache directory, before any [`set_dir`].
fn user_dir() -> PathBuf {
    let env = |k| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    env("MUMMU_CACHE_DIR")
        .or_else(|| env("XDG_CACHE_HOME").map(|d| d.join("mummu")))
        .or_else(|| env("HOME").map(|d| d.join(".cache/mummu")))
        .unwrap_or_else(|| std::env::temp_dir().join("mummu"))
}

/// Unit tests run toy models that share cache keys with each other: one
/// test's tuned pick (a lossy speculative acceptance, say) read by another
/// test's parity check, today or next week, is a failure of neither. Each
/// test process gets a cache of its own.
const ISOLATED: bool = cfg!(any(test, feature = "toy-models"));

/// The cache directory.
pub fn dir() -> PathBuf {
    DIR.get_or_init(|| {
        if ISOLATED && std::env::var_os("MUMMU_CACHE_DIR").is_none() {
            return std::env::temp_dir().join(format!("mummu-tests-{}", std::process::id()));
        }
        user_dir()
    })
    .clone()
}

/// Where downloaded model files live: `models/` under [`dir`]. Managed by
/// Mummu like every other cache entry; nothing to configure.
#[must_use]
pub fn models_dir() -> PathBuf {
    if ISOLATED { user_dir().join("models") } else { dir().join("models") }
}

fn path(key: &str) -> PathBuf {
    let safe: String = key
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' })
        .collect();
    dir().join(safe)
}

/// The cached value for `key`, if any.
#[must_use]
pub fn read(key: &str) -> Option<String> {
    std::fs::read_to_string(path(key)).ok()
}

/// Store `value` under `key` (best effort). Not from a background tune that
/// was cancelled: what it concludes from then on was not measured.
pub fn write(key: &str, value: &str) {
    if !crate::init::stopped() {
        note(key, value);
    }
}

/// [`write`] also from a tune that is being stopped, for what holds whatever
/// it was in the middle of (the time it took).
pub(crate) fn note(key: &str, value: &str) {
    let p = path(key);
    let Some(d) = p.parent() else { return };
    if std::fs::create_dir_all(d).is_err() {
        return;
    }
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, value).is_ok() && std::fs::rename(&tmp, &p).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// A short fingerprint of this machine's CPU (model, count, frequencies):
/// tunes keyed by it are redone on different hardware.
#[must_use]
pub fn cpu_fingerprint() -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with("model name") || l.starts_with("CPU part") || l.starts_with("Hardware"))
        .collect::<Vec<_>>()
        .hash(&mut h);
    crate::backend::cpus_ranked().hash(&mut h);
    std::thread::available_parallelism().map_or(0, std::num::NonZero::get).hash(&mut h);
    format!("{:016x}", h.finish())
}

/// [`cpu_fingerprint`] plus this machine's GPUs, for verdicts whose timing
/// runs on one: a new card races again.
#[must_use]
pub fn machine_fingerprint() -> &'static str {
    static MACHINE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    MACHINE.get_or_init(|| {
        let gpus: Vec<String> = crate::backend::inventory().gpus.iter().map(|g| g.name.clone()).collect();
        format!("{}-{}", cpu_fingerprint(), gpus.join("+"))
    })
}

/// Drop the cached value for `key` (best effort), so the next tune reruns.
pub fn remove(key: &str) {
    let _ = std::fs::remove_file(path(key));
}
