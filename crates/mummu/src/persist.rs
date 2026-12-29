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

/// Is this a test build, whose cache is a per-process temporary folder?
/// Things that must outlive one process on a real machine (the compiled
/// kernels, [`crate::backend::configure_runtime`]) do not follow [`dir`]
/// there: every test process would start cold.
pub(crate) const fn isolated() -> bool {
    ISOLATED
}

/// Is the cache one named for this run, or a test's?
pub(crate) fn apart() -> bool {
    ISOLATED || std::env::var_os("MUMMU_CACHE_DIR").is_some_and(|v| !v.is_empty())
}

/// The file name `key` is saved under.
pub(crate) fn name_of(key: &str) -> String {
    key.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect()
}

fn path(key: &str) -> PathBuf {
    static CARRIED: std::sync::Once = std::sync::Once::new();
    CARRIED.call_once(|| crate::known::carry_over(&dir()));
    dir().join(name_of(key))
}

/// The cached value for `key`, if any.
#[must_use]
pub fn read(key: &str) -> Option<String> {
    let v = peek(key)?;
    crate::known::met(&name_of(key), false);
    Some(v)
}

/// [`read`], unnoticed by [`crate::known`].
pub(crate) fn peek(key: &str) -> Option<String> {
    std::fs::read_to_string(path(key)).ok()
}

/// Store `value` under `key` (best effort). Not from a background tune that
/// was cancelled: what it concludes from then on was not measured.
pub fn write(key: &str, value: &str) {
    if !crate::init::stopped() {
        note(key, value);
        crate::known::met(&name_of(key), true);
    }
}

/// [`write`] also from a tune that is being stopped, for what holds whatever
/// it was in the middle of (the time it took), and unnoticed by [`crate::known`].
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

/// A short key for this machine's CPU (core types, count, order,
/// instruction sets): tunes keyed by it are redone on different hardware. How
/// many of its cores the process may use just now is not in it: whoever
/// applies a thread count fits it to those.
#[must_use]
pub fn cpu_fingerprint() -> String {
    crate::known::cpu_key().to_string()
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
