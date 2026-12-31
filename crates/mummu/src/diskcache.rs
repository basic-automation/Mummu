//! **`NVMe` as a cache tier in front of the model's home disk.**
//!
//! A pack can live on bulk storage — on this host `/mnt/deepmem` is a
//! 4-device btrfs over four SPINNING disks, shared with a household server
//! stack — while the machine also has a fast `NVMe` with far less capacity
//! than the model set. Neither "keep everything on `NVMe`" (a 207 GB pack and
//! a 111 GB model do not both fit, and copying is manual) nor "read
//! everything from the array" (measured: a qwen4exp reference paging its
//! working set off that array ran at 63 s/token) is right.
//!
//! So: leave the pack where it lives, and cache the ranges actually read on
//! `NVMe`.
//!
//! # Why keying on the exact range works here
//!
//! A general cache must guess its block size. This one does not have to: a
//! pack is read through [`crate::pack::Pack::read_range`] at
//! `(precision, offset, len)` triples that are **identical every token** —
//! the same tensor, the same slice. Caching whole requested ranges therefore
//! gives an exact hit or an exact miss, with no partial-block reassembly and
//! no read amplification from a block size that fits nothing.
//!
//! # Why not plain LRU
//!
//! `MoE` routing is skewed, and plain LRU throws away a hot expert after one
//! cold burst (llama.cpp PR #25294 reports the same and evicts on decaying
//! hotness instead). Entries here carry a hit count that **decays** as other
//! entries are touched, and eviction takes the coldest, using
//! least-recently-used only to break ties.
//!
//! # What this is not, yet
//!
//! Read-through only: it populates on miss and never prefetches. The
//! access order IS known in advance (manifest order, and
//! the pool's staging ([`crate::nn::placement`]) exploits exactly that for the RAM->VRAM
//! tier), so preloading is the natural next increment rather than a
//! different design. Reads also go through the OS page cache; the research
//! on this path says `O_DIRECT` starts to matter once the model exceeds RAM,
//! which is a change to make with a measurement in hand, not on principle.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use mummu_num::f64_from_u64;

/// Largest single range this will cache. A pack's biggest tensors are a few
/// hundred MB; anything past this is streamed straight through rather than
/// evicting a large share of the cache for one entry.
const MAX_ENTRY_BYTES: u64 = 512 << 20;

/// Ceiling on the managed cache.
const DEFAULT_CAPACITY_BYTES: u64 = 64 << 30;

/// Hotness added on a hit, and the decay applied to every other entry's
/// hotness when one is touched. Chosen so a single cold burst cannot evict
/// an expert that has been hot for many tokens: at 0.99 an entry needs ~70
/// untouched accesses to halve.
const HIT_BONUS: f64 = 1.0;
const DECAY: f64 = 0.99;

/// Descriptor of one blob range to preload into the `NVMe` third tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreloadRange {
    pub blob: String,
    pub offset: u64,
    pub len: u64,
}

/// Summary of a [`DiskCache::preload_ranges`] batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreloadReport {
    /// Ranges already resident in the `NVMe` cache (skipped without I/O).
    pub already_cached: usize,
    /// Ranges freshly read from the backing source and written to `NVMe`.
    pub preloaded: usize,
    /// Ranges skipped (zero-length, over `MAX_ENTRY_BYTES` or capacity, or source error).
    pub skipped: usize,
    /// Total bytes written to `NVMe` by this preload pass.
    pub bytes_preloaded: u64,
}

/// One cached range, as bookkeeping. The bytes live in a file.
#[derive(Debug, Clone)]
struct Entry {
    bytes: u64,
    hotness: f64,
    /// Monotonic touch counter — the LRU tiebreak, not a wall clock.
    last_touch: u64,
}

/// Bounded NVMe-backed cache of pack blob ranges.
#[derive(Debug)]
pub struct DiskCache {
    dir: PathBuf,
    capacity_bytes: u64,
    state: Mutex<State>,
    hits: AtomicU64,
    misses: AtomicU64,
    bytes_served: AtomicU64,
    bytes_written: AtomicU64,
}

#[derive(Debug, Default)]
struct State {
    entries: HashMap<String, Entry>,
    used_bytes: u64,
    clock: u64,
}

/// Smallest pack worth a cache (a tiny pack is read from the page cache).
const MIN_PACK_BYTES: u64 = 1 << 30;

/// The Mummu-managed cache in front of the pack at `pack_dir`, when it
/// helps, sized from what the machine has free — no flag.
///
/// It lives under Mummu's cache dir ([`crate::persist::dir`]`/disk-cache`)
/// and is used only when that dir is on another filesystem than the pack
/// (a cache on the same disk serves nothing faster). Capacity: a quarter of
/// that filesystem's free space, at most the pack's own size and
/// [`DEFAULT_CAPACITY_BYTES`]; under 1 GiB of room means no cache.
#[must_use]
pub fn managed(pack_dir: &Path) -> Option<DiskCache> {
    let pack_bytes: u64 = std::fs::read_dir(pack_dir)
        .ok()?
        .filter_map(|e| e.ok()?.metadata().ok())
        .filter(std::fs::Metadata::is_file)
        .map(|m| m.len())
        .sum();
    if pack_bytes < MIN_PACK_BYTES {
        return None;
    }
    let root = crate::persist::dir();
    std::fs::create_dir_all(&root).ok()?;
    if same_filesystem(&root, pack_dir) {
        return None;
    }
    let capacity = (free_bytes(&root)? / 4).min(pack_bytes).min(DEFAULT_CAPACITY_BYTES);
    if capacity < (1 << 30) {
        return None;
    }
    DiskCache::open(&root.join("disk-cache"), capacity).ok()
}

#[cfg(unix)]
fn same_filesystem(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.dev() == y.dev(),
        _ => true,
    }
}

#[cfg(not(unix))]
fn same_filesystem(_a: &Path, _b: &Path) -> bool {
    true // no cheap device id: never cache onto what may be the same disk
}

/// Free bytes on the filesystem holding `dir`.
#[cfg(unix)]
fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: a zeroed statvfs is valid output space; `c` lives for the call.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid NUL-terminated path, `st` valid for writes.
    (unsafe { libc::statvfs(c.as_ptr(), &raw mut st) } == 0).then(|| u64::from(st.f_bavail) * u64::from(st.f_frsize))
}

#[cfg(not(unix))]
fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

impl DiskCache {
    /// Open (creating if needed) a cache rooted at `dir` holding at most
    /// `capacity_bytes`.
    ///
    /// # Errors
    /// If `dir` cannot be created.
    ///
    /// # Panics
    /// If `capacity_bytes` is zero: a cache that can hold nothing is a
    /// configuration bug, not something to run with.
    pub fn open(dir: &Path, capacity_bytes: u64) -> Result<Self, String> {
        assert!(
            capacity_bytes > 0,
            "a zero-capacity cache is a bug, not a config"
        );
        std::fs::create_dir_all(dir).map_err(|e| format!("disk cache {}: {e}", dir.display()))?;
        // Start from empty bookkeeping over a possibly non-empty directory:
        // entries left by a previous process have no hotness history, and
        // adopting them without it would let stale ranges outrank live ones.
        // They are reclaimed by `reset_dir` below.
        let cache = Self {
            dir: dir.to_path_buf(),
            capacity_bytes,
            state: Mutex::new(State::default()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            bytes_served: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
        };
        cache.reset_dir();
        Ok(cache)
    }

    /// Drop anything a previous run left behind, so `used_bytes` and the
    /// directory agree. Failures are ignored on purpose: a cache that cannot
    /// clean up is still a correct cache, just a smaller one.
    fn reset_dir(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        for e in rd.flatten() {
            if e.path().extension().is_some_and(|x| x == "blk") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    /// Cache-file name for a range. Includes every component of the identity
    /// so two different ranges can never collide on one file.
    fn key_of(blob: &str, offset: u64, len: u64) -> String {
        format!("{blob}-{offset:016x}-{len:016x}")
    }

    fn path_of(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.blk"))
    }

    /// Bytes for a range if cached. `None` is a miss — never an error: a
    /// cache that cannot read its own file must fall through to the real
    /// source, not fail the load.
    #[must_use]
    pub fn get(&self, blob: &str, offset: u64, len: u64) -> Option<Vec<u8>> {
        let key = Self::key_of(blob, offset, len);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard.entries.contains_key(&key) {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        // Read before committing to the hit: a truncated or missing file
        // means the entry is a lie, so drop it and report a miss.
        let mut buf = Vec::new();
        let ok = std::fs::File::open(self.path_of(&key))
            .and_then(|mut f| f.read_to_end(&mut buf))
            .is_ok_and(|n| n as u64 == len);
        if !ok {
            if let Some(e) = guard.entries.remove(&key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(e.bytes);
            }
            // Still under the lock: a concurrent `put` of the same key must
            // not land a fresh file between the bookkeeping and this unlink.
            let _ = std::fs::remove_file(self.path_of(&key));
            drop(guard);
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Self::touch(&mut guard, &key);
        drop(guard);
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.bytes_served.fetch_add(len, Ordering::Relaxed);
        debug_assert_eq!(buf.len() as u64, len, "hit returns exactly the range");
        Some(buf)
    }

    /// Record a hit: raise this entry's hotness, decay everyone else's, and
    /// advance the tiebreak clock.
    fn touch(state: &mut State, key: &str) {
        state.clock += 1;
        let clock = state.clock;
        for (k, e) in &mut state.entries {
            if k == key {
                e.hotness += HIT_BONUS;
                e.last_touch = clock;
            } else {
                e.hotness *= DECAY;
            }
        }
    }

    /// Offer a freshly-read range to the cache. Best-effort: any failure
    /// leaves the cache smaller and the caller unaffected.
    pub fn put(&self, blob: &str, offset: u64, len: u64, bytes: &[u8]) {
        if len > MAX_ENTRY_BYTES || len == 0 || bytes.len() as u64 != len {
            return;
        }
        if len > self.capacity_bytes {
            return; // cannot ever fit; do not evict everything trying
        }
        let key = Self::key_of(blob, offset, len);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.entries.contains_key(&key) {
            return;
        }
        self.evict_until_fits(&mut guard, len);
        // Write to a temp name then rename, so a crash mid-write cannot
        // leave a short file that a later `get` would trust by size alone.
        let tmp = self.dir.join(format!("{key}.tmp"));
        let written = std::fs::File::create(&tmp)
            .and_then(|mut f| f.write_all(bytes).map(|()| f))
            .and_then(|f| f.sync_all())
            .and_then(|()| std::fs::rename(&tmp, self.path_of(&key)));
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        guard.clock += 1;
        let clock = guard.clock;
        guard.entries.insert(
            key,
            Entry {
                bytes: len,
                hotness: HIT_BONUS,
                last_touch: clock,
            },
        );
        guard.used_bytes += len;
        debug_assert!(
            guard.used_bytes <= self.capacity_bytes,
            "eviction ran before insert"
        );
        drop(guard);
        self.bytes_written.fetch_add(len, Ordering::Relaxed);
    }

    /// Evict coldest-first until `need` more bytes fit.
    ///
    /// Coldest = lowest hotness, least-recently-touched breaking ties. Plain
    /// LRU is deliberately NOT used: `MoE` routing is skewed, and LRU discards
    /// a persistently hot expert after one cold burst.
    fn evict_until_fits(&self, state: &mut State, need: u64) {
        assert!(
            need <= self.capacity_bytes,
            "caller checked the entry can fit"
        );
        while state.used_bytes + need > self.capacity_bytes {
            let victim = state
                .entries
                .iter()
                .min_by(|(_, a), (_, b)| {
                    a.hotness
                        .partial_cmp(&b.hotness)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.last_touch.cmp(&b.last_touch))
                })
                .map(|(k, _)| k.clone());
            let Some(victim) = victim else {
                // Nothing left to evict but still short: the bookkeeping and
                // the capacity disagree, so stop rather than spin.
                debug_assert_eq!(state.used_bytes, 0, "empty cache reports no usage");
                return;
            };
            if let Some(e) = state.entries.remove(&victim) {
                state.used_bytes = state.used_bytes.saturating_sub(e.bytes);
            }
            let _ = std::fs::remove_file(self.path_of(&victim));
        }
    }

    /// `(hits, misses, bytes served from cache, bytes written to cache)`.
    #[must_use]
    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.bytes_served.load(Ordering::Relaxed),
            self.bytes_written.load(Ordering::Relaxed),
        )
    }

    /// Fraction of lookups served from cache, or `None` before any lookup.
    #[must_use]
    pub fn hit_rate(&self) -> Option<f64> {
        let (h, m, _, _) = self.stats();
        let total = h + m;
        (total > 0).then(|| f64_from_u64(h) / f64_from_u64(total))
    }

    /// Bytes currently held.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .used_bytes
    }

    /// Configured `NVMe` cache capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// True if `(blob, offset, len)` is currently tracked in the `NVMe` cache.
    #[must_use]
    pub fn contains(&self, blob: &str, offset: u64, len: u64) -> bool {
        let key = Self::key_of(blob, offset, len);
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .contains_key(&key)
    }

    /// Preload a batch of pack/expert ranges into the `NVMe` third tier using
    /// `fetch` to read any missing range from the backing store.
    ///
    /// `fetch` is invoked **outside** the cache bookkeeping mutex so concurrent
    /// streaming reads and resident GPU expert lookups are never blocked while
    /// warming the `NVMe` tier from bulk storage.
    pub fn preload_ranges<F>(&self, ranges: &[PreloadRange], mut fetch: F) -> PreloadReport
    where
        F: FnMut(&str, u64, u64) -> Result<Vec<u8>, String>,
    {
        let mut report = PreloadReport::default();
        for range in ranges {
            if range.len == 0
                || range.len > MAX_ENTRY_BYTES
                || range.len > self.capacity_bytes
            {
                report.skipped += 1;
                continue;
            }
            if self.contains(&range.blob, range.offset, range.len) {
                report.already_cached += 1;
                continue;
            }
            match fetch(&range.blob, range.offset, range.len) {
                Ok(bytes) if bytes.len() as u64 == range.len => {
                    self.put(&range.blob, range.offset, range.len, &bytes);
                    if self.contains(&range.blob, range.offset, range.len) {
                        report.preloaded += 1;
                        report.bytes_preloaded += range.len;
                    } else {
                        report.skipped += 1;
                    }
                }
                _ => {
                    report.skipped += 1;
                }
            }
        }
        report
    }

    /// Stream an expert's bytes from the `NVMe` third tier in bounded chunks of
    /// at most `chunk_bytes` into `on_chunk`, falling back to `on_miss` when
    /// not cached (and populating the `NVMe` cache on miss if the range fits).
    ///
    /// The cache bookkeeping mutex is **not** held across `NVMe` file I/O,
    /// `on_chunk`, or `on_miss`, so streaming experts that exceed host RAM
    /// never blocks concurrent lookups or resident GPU experts.
    ///
    /// # Errors
    /// Returns an error if `chunk_bytes == 0`, if `on_miss` fails or returns
    /// an unexpected byte count, or if `on_chunk` returns an error.
    #[allow(clippy::significant_drop_tightening)]
    pub fn stream_expert_bytes<C, M>(
        &self,
        blob: &str,
        offset: u64,
        len: u64,
        chunk_bytes: usize,
        mut on_chunk: C,
        mut on_miss: M,
    ) -> Result<u64, String>
    where
        C: FnMut(&[u8]) -> Result<(), String>,
        M: FnMut(&str, u64, u64) -> Result<Vec<u8>, String>,
    {
        if chunk_bytes == 0 {
            return Err("stream_expert_bytes: chunk_bytes must be > 0".into());
        }
        if len == 0 {
            return Ok(0);
        }

        let key = Self::key_of(blob, offset, len);
        let cached_path = {
            let guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.entries.contains_key(&key).then(|| self.path_of(&key))
        };

        if let Some(path) = cached_path {
            if let Ok(mut file) = std::fs::File::open(&path) {
                let buf_len = usize::try_from(len).map_or(chunk_bytes, |l| l.min(chunk_bytes));
                let mut buf = vec![0u8; buf_len];
                let mut streamed: u64 = 0;
                let mut io_ok = true;

                while streamed < len {
                    let remaining = len - streamed;
                    let want = usize::try_from(remaining).map_or(buf.len(), |r| r.min(buf.len()));
                    match file.read(&mut buf[..want]) {
                        Ok(0) | Err(_) => {
                            io_ok = false;
                            break;
                        }
                        Ok(n) => {
                            on_chunk(&buf[..n])?;
                            streamed += n as u64;
                        }
                    }
                }

                if io_ok && streamed == len {
                    let mut guard = self
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if guard.entries.contains_key(&key) {
                        Self::touch(&mut guard, &key);
                    }
                    drop(guard);
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.bytes_served.fetch_add(len, Ordering::Relaxed);
                    return Ok(len);
                }
            }

            // Missing or truncated cache file: drop the stale entry and fall
            // through to the miss path.
            let mut guard = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(e) = guard.entries.remove(&key) {
                guard.used_bytes = guard.used_bytes.saturating_sub(e.bytes);
            }
            let _ = std::fs::remove_file(&path);
        }

        // Miss path: fetch from backing store outside the lock, populate NVMe
        // cache best-effort, and stream in bounded chunks to the caller.
        self.misses.fetch_add(1, Ordering::Relaxed);
        let bytes = on_miss(blob, offset, len)?;
        if bytes.len() as u64 != len {
            return Err(format!(
                "stream_expert_bytes: source returned {} bytes, expected {len}",
                bytes.len()
            ));
        }
        self.put(blob, offset, len, &bytes);
        for chunk in bytes.chunks(chunk_bytes) {
            on_chunk(chunk)?;
        }
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_cache(capacity: u64) -> (DiskCache, PathBuf) {
        use std::sync::atomic::AtomicU64;
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mummu-diskcache-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let c = DiskCache::open(&dir, capacity).expect("cache opens");
        (c, dir)
    }

    #[test]
    fn a_stored_range_comes_back_byte_identical() {
        let (c, dir) = tmp_cache(1 << 20);
        let bytes: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        assert!(c.get("q4", 0, 1024).is_none(), "cold lookup misses");
        c.put("q4", 0, 1024, &bytes);
        assert_eq!(c.get("q4", 0, 1024).as_deref(), Some(&bytes[..]));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ranges_with_the_same_offset_but_different_length_do_not_collide() {
        // The identity is (blob, offset, len) — a shorter read at the same
        // offset is a DIFFERENT range, and serving one for the other would
        // be silent corruption rather than a miss.
        let (c, dir) = tmp_cache(1 << 20);
        c.put("q4", 64, 8, &[1u8; 8]);
        c.put("q4", 64, 16, &[2u8; 16]);
        assert_eq!(c.get("q4", 64, 8).as_deref(), Some(&[1u8; 8][..]));
        assert_eq!(c.get("q4", 64, 16).as_deref(), Some(&[2u8; 16][..]));
        // And a different blob at the same coordinates is different again.
        assert!(c.get("q8", 64, 8).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn eviction_keeps_the_hot_entry_and_drops_the_cold_one() {
        // The MoE case the design exists for: one expert routed repeatedly,
        // others touched once. Plain LRU would evict the hot entry as soon
        // as it was not the most recent; hotness must not.
        // Room for exactly TWO entries, so the third insert must evict one.
        let (c, dir) = tmp_cache(2 * 1024);
        c.put("q4", 0, 1024, &[1u8; 1024]); // the hot one
        c.put("q4", 1024, 1024, &[2u8; 1024]);
        for _ in 0..10 {
            assert!(c.get("q4", 0, 1024).is_some(), "hot entry stays resident");
        }
        // A third insert must evict something; it must not be the hot entry,
        // even though it is now the least RECENTLY inserted.
        c.put("q4", 2048, 1024, &[3u8; 1024]);
        assert!(c.get("q4", 0, 1024).is_some(), "hot survived");
        assert!(c.get("q4", 1024, 1024).is_none(), "cold was evicted");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_cache_never_exceeds_its_capacity() {
        let (c, dir) = tmp_cache(4 * 1024);
        for i in 0..20u64 {
            c.put("q4", i * 1024, 1024, &[(i & 0xFF) as u8; 1024]);
            assert!(
                c.used_bytes() <= 4 * 1024,
                "used {} past the 4096 ceiling",
                c.used_bytes()
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_entry_larger_than_the_whole_cache_is_declined_not_ruinous() {
        // Accepting it would evict everything and still not fit.
        let (c, dir) = tmp_cache(1024);
        c.put("q4", 0, 512, &[7u8; 512]);
        c.put("q4", 4096, 4096, &[9u8; 4096]);
        assert!(c.get("q4", 4096, 4096).is_none(), "oversized declined");
        assert!(c.get("q4", 0, 512).is_some(), "existing entry survived");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_deleted_cache_file_reads_as_a_miss_not_a_corrupt_hit() {
        // Something else cleaning /var/tmp must degrade to a miss, never to
        // short or stale bytes handed back as a tensor.
        let (c, dir) = tmp_cache(1 << 20);
        c.put("q4", 0, 64, &[5u8; 64]);
        for e in std::fs::read_dir(&dir).expect("read dir").flatten() {
            if e.path().extension().is_some_and(|x| x == "blk") {
                std::fs::remove_file(e.path()).expect("remove");
            }
        }
        assert!(c.get("q4", 0, 64).is_none(), "vanished file is a miss");
        assert_eq!(c.used_bytes(), 0, "bookkeeping dropped the dead entry");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn hit_rate_is_none_before_any_lookup_then_tracks_lookups() {
        let (c, dir) = tmp_cache(1 << 20);
        assert!(c.hit_rate().is_none(), "no lookups yet");
        c.put("q4", 0, 8, &[1u8; 8]);
        assert!(c.get("q4", 0, 8).is_some());
        assert!(c.get("q4", 99, 8).is_none());
        let r = c.hit_rate().expect("lookups happened");
        assert!((r - 0.5).abs() < 1e-9, "one hit, one miss => 0.5, got {r}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn preload_ranges_warms_nvme_and_skips_already_cached_and_oversized() {
        let (c, dir) = tmp_cache(8192);
        let backing: Vec<u8> = (0..16_384u32).map(|i| (i % 251) as u8).collect();

        let ranges = vec![
            PreloadRange { blob: "q4".into(), offset: 0, len: 2048 },
            PreloadRange { blob: "q4".into(), offset: 2048, len: 2048 },
            PreloadRange { blob: "q4".into(), offset: 0, len: 0 }, // zero-len -> skipped
            PreloadRange { blob: "q4".into(), offset: 0, len: 16_384 }, // oversized -> skipped
        ];

        let mut fetches = 0usize;
        let rep = c.preload_ranges(&ranges, |_blob, off, len| {
            fetches += 1;
            let start = usize::try_from(off).expect("offset fits");
            let end = start + usize::try_from(len).expect("len fits");
            Ok(backing[start..end].to_vec())
        });
        assert_eq!(rep.preloaded, 2);
        assert_eq!(rep.already_cached, 0);
        assert_eq!(rep.skipped, 2);
        assert_eq!(rep.bytes_preloaded, 4096);
        assert_eq!(fetches, 2);

        // Second preload pass sees both valid ranges already cached and does zero I/O.
        let rep2 = c.preload_ranges(&ranges[..2], |_, _, _| {
            panic!("already-cached ranges must not re-fetch");
        });
        assert_eq!(rep2.already_cached, 2);
        assert_eq!(rep2.preloaded, 0);
        assert_eq!(c.get("q4", 0, 2048).as_deref(), Some(&backing[0..2048]));
        assert_eq!(c.get("q4", 2048, 2048).as_deref(), Some(&backing[2048..4096]));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn stream_expert_bytes_round_trips_on_miss_and_nvme_hit_in_bounded_chunks() {
        let (c, dir) = tmp_cache(16_384);
        let payload: Vec<u8> = (0..5000u32)
            .map(|i| u8::try_from((i * 37) % 256).expect("mod 256 fits in u8"))
            .collect();

        // First call: cold miss -> fetches from backing store, caches on NVMe,
        // and streams in <= 1024-byte chunks.
        let mut out_miss = Vec::new();
        let mut miss_chunks = 0usize;
        let mut source_calls = 0usize;
        let n = c
            .stream_expert_bytes(
                "q4",
                512,
                payload.len() as u64,
                1024,
                |chunk| {
                    assert!(chunk.len() <= 1024, "chunk bounded by chunk_bytes");
                    miss_chunks += 1;
                    out_miss.extend_from_slice(chunk);
                    Ok(())
                },
                |_blob, _off, _len| {
                    source_calls += 1;
                    Ok(payload.clone())
                },
            )
            .expect("miss stream succeeds");
        assert_eq!(n, payload.len() as u64);
        assert_eq!(out_miss, payload);
        assert_eq!(miss_chunks, 5, "5000 bytes / 1024 = 5 chunks");
        assert_eq!(source_calls, 1);

        // Second call: NVMe hit -> streams directly from NVMe without calling on_miss.
        let mut out_hit = Vec::new();
        let mut hit_chunks = 0usize;
        let n2 = c
            .stream_expert_bytes(
                "q4",
                512,
                payload.len() as u64,
                700,
                |chunk| {
                    assert!(chunk.len() <= 700, "chunk bounded by chunk_bytes");
                    hit_chunks += 1;
                    out_hit.extend_from_slice(chunk);
                    Ok(())
                },
                |_, _, _| panic!("NVMe hit must not invoke on_miss"),
            )
            .expect("hit stream succeeds");
        assert_eq!(n2, payload.len() as u64);
        assert_eq!(out_hit, payload);
        assert!(hit_chunks >= 8, "5000 bytes / 700 = 8 chunks");
        let (hits, misses, served, _) = c.stats();
        assert_eq!(hits, 1);
        assert_eq!(misses, 1);
        assert_eq!(served, payload.len() as u64);

        // Zero chunk size is rejected cleanly.
        assert!(c
            .stream_expert_bytes("q4", 512, 64, 0, |_| Ok(()), |_, _, _| Ok(vec![0; 64]))
            .is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
