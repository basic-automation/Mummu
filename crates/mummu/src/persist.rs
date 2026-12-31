//! Small on-disk cache for things Mummu works out once per machine or model
//! (thread-count tunes, calibrations) so later processes start already tuned.
//! Mummu manages it: no consumer action needed. The directory is
//! `$MUMMU_CACHE_DIR`, else `$XDG_CACHE_HOME/mummu`, else `$HOME/.cache/mummu`,
//! else the OS temp dir; an app without those (Android) may call [`set_dir`]
//! once with its own cache directory. Every write is best-effort and atomic
//! (temp file + rename); a failed read means "not cached". Test processes
//! get an isolated cache of their own in the temporary folder, deleted
//! when the process ends; leftovers from killed runs are swept after six
//! hours by the next test process.

use std::path::PathBuf;
use std::sync::OnceLock;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Use `dir` for the cache (call before the first model load to take effect).
pub fn set_dir(dir: PathBuf) {
    let taken = DIR.set(dir.clone()).is_ok();
    // A unit test that points the cache at its own temporary folder gets
    // the same end-of-run deletion as the isolated default below; a real
    // app's directory is never registered (this is `cfg(test)` only, so
    // no consumer build can reach it).
    if taken && cfg!(test) && dir.starts_with(std::env::temp_dir()) {
        delete_at_exit(dir);
    }
}

/// Folders a test process made for itself, deleted when it ends. The
/// isolated cache below is named by pid and read by nobody once its
/// process is gone, so leaving it only fills the temporary folder —
/// about 12,000 of them by 23 December. Registration is best effort:
/// a process killed outright leaves its folder for the sweep in
/// [`sweep_stale`], which the next test process runs.
static DOOMED: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn delete_at_exit(path: PathBuf) {
    extern "C" fn clean() {
        if let Ok(paths) = DOOMED.lock() {
            for p in paths.iter() {
                let _ = std::fs::remove_dir_all(p);
            }
        }
    }
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> i32;
    }
    if let Ok(mut paths) = DOOMED.lock() {
        if paths.is_empty() {
            // SAFETY: `clean` is a plain function pointer with no
            // captured state; it only locks `DOOMED` and deletes the
            // folders registered here, ignoring every error.
            unsafe { atexit(clean) };
        }
        paths.push(path);
    }
}

/// How old a leftover `mummu-tests-<pid>` folder may be before a new
/// test process deletes it: long enough that no live run is that old
/// without writing (every cache write renames a file into the folder,
/// which moves its modification time), short enough that the backlog
/// from killed runs clears the same day.
const STALE_AFTER: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// Is `name` a leftover isolated-test folder, old enough to delete?
/// Only the exact `mummu-tests-<digits>` shape counts, never this
/// process's own folder, and only past [`STALE_AFTER`].
fn stale_test_folder(name: &str, own_pid: u32, age: std::time::Duration) -> bool {
    let Some(pid) = name.strip_prefix("mummu-tests-") else { return false };
    !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && pid.parse::<u32>().is_ok_and(|p| p != own_pid)
        && age > STALE_AFTER
}

/// Delete leftover isolated-test folders in `temp` (best effort).
fn sweep_stale(temp: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(temp) else { return };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_dir() {
            continue;
        }
        let age = meta.modified().ok().and_then(|t| now.duration_since(t).ok()).unwrap_or_default();
        if stale_test_folder(name, std::process::id(), age) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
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
            let temp = std::env::temp_dir();
            sweep_stale(&temp);
            let own = temp.join(format!("mummu-tests-{}", std::process::id()));
            delete_at_exit(own.clone());
            return own;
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

/// The cached bytes for `key`, if any: [`read`] for packed binary forms
/// (int8 layouts), too large and too exact for text.
#[must_use]
pub fn read_bytes(key: &str) -> Option<Vec<u8>> {
    std::fs::read(path(key)).ok()
}

/// Store `value` under `key` (best effort, atomic): [`write`] for bytes.
pub fn write_bytes(key: &str, value: &[u8]) {
    if crate::init::stopped() {
        return;
    }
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

/// How long a partial tune or an atomic write's temporary file may sit
/// before it counts as abandoned: a tune killed part-way resumes from its
/// partial at the next start, so only one no start has touched for a week
/// is debris, not a resume point.
const PARTIAL_STALE_AFTER: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 3600);

/// Is `name` a partial tune (`…-partial`, `…-partial-busy`) or a leftover
/// temporary file (`….tmp<pid>`) old enough to delete? Settled entries
/// are never swept, however old: a pick from last year is still the pick
/// until something re-times it ([`crate::tune::note_underperformance`]).
fn stale_cache_file(name: &str, age: std::time::Duration) -> bool {
    let temporary = name.rsplit_once(".tmp").is_some_and(|(_, pid)| !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_digit()));
    age > PARTIAL_STALE_AFTER && (name.contains("-partial") || temporary)
}

/// Delete abandoned partial tunes and temporary files in the cache
/// directory (best effort), returning how many went. Run once at startup
/// ([`crate::backend::configure_runtime`]): without it every killed tune
/// leaves its partial behind for good, and the folder a user is told to
/// clear grows by debris nobody reads.
pub(crate) fn sweep_stale_cache_files() -> usize {
    let Ok(entries) = std::fs::read_dir(dir()) else { return 0 };
    let now = std::time::SystemTime::now();
    let mut swept = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let age = meta.modified().ok().and_then(|t| now.duration_since(t).ok()).unwrap_or_default();
        if stale_cache_file(name, age) && std::fs::remove_file(entry.path()).is_ok() {
            swept += 1;
        }
    }
    swept
}

#[cfg(test)]
mod tests {
    use super::{PARTIAL_STALE_AFTER, STALE_AFTER, stale_cache_file, stale_test_folder, sweep_stale};
    use std::time::Duration;

    #[test]
    fn only_old_leftovers_of_other_processes_are_swept() {
        let old = STALE_AFTER + Duration::from_secs(1);
        let young = STALE_AFTER - Duration::from_secs(1);
        assert!(stale_test_folder("mummu-tests-12345", 999, old));
        assert!(!stale_test_folder("mummu-tests-12345", 999, young), "a live run may still hold it");
        assert!(!stale_test_folder("mummu-tests-999", 999, old), "never this process's own folder");
        assert!(!stale_test_folder("mummu-tests-", 999, old));
        assert!(!stale_test_folder("mummu-tests-12a", 999, old));
        assert!(!stale_test_folder("mummu-disk-tune-12345", 999, old), "only the isolated cache shape");
        assert!(!stale_test_folder("other-12345", 999, old));
    }

    #[test]
    fn the_sweep_leaves_fresh_folders_and_foreign_names() {
        // A stand-in temporary folder of our own, so the sweep can be
        // pointed at it without touching the real one. Its children are
        // fresh, so nothing here is old enough to delete; what this
        // pins is that fresh folders, files, and foreign names survive
        // a sweep untouched.
        let root = std::env::temp_dir().join(format!("mummu-sweep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for name in ["mummu-tests-12345", "mummu-tests-999", "keep-me"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
            std::fs::write(root.join(name).join("entry"), "x").unwrap();
        }
        std::fs::write(root.join("mummu-tests-777"), "a file, not a folder").unwrap();
        sweep_stale(&root);
        for name in ["mummu-tests-12345", "mummu-tests-999", "keep-me", "mummu-tests-777"] {
            assert!(root.join(name).exists(), "{name} should survive a sweep of fresh folders");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_abandoned_partials_and_temporaries_are_swept() {
        let old = PARTIAL_STALE_AFTER + Duration::from_secs(1);
        let young = PARTIAL_STALE_AFTER - Duration::from_secs(1);
        assert!(stale_cache_file("knobs-v24-graph-x-partial", old));
        assert!(stale_cache_file("threads-v2-x-partial-busy", old));
        assert!(stale_cache_file("knobs-v24-graph-x.tmp12345", old));
        assert!(!stale_cache_file("knobs-v24-graph-x-partial", young), "a killed tune resumes from it");
        assert!(!stale_cache_file("knobs-v24-graph-x", old), "a settled pick is never swept for age");
        assert!(!stale_cache_file("tunes-0123456789abcdef.json", old));
        assert!(!stale_cache_file("something.tmp", old), "no pid, not an atomic write's leftover");
        assert!(!stale_cache_file("something.tmp12a", old));
    }
}
