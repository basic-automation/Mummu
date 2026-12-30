//! Host CPU kernels.
//!
//! The `mummu::flex::kernels` module holds the packed-nibble Q4 GEMV that
//! reads 0.5625 B/param off DRAM instead of the 1.125 B/param the i8 slab
//! pays, evaluated with AVX-512 VNNI integer dot products (scalar fallback
//! everywhere else). See the module docs in [`kernels`].

pub mod conv_i8;
pub mod elementwise;
pub mod gdn;
pub(crate) mod grain;
pub mod insitu;
pub mod kernels;
pub mod ragged;
pub mod registry;
pub mod switches;
pub mod team;
pub mod ways;

/// Keeps the C allocator from handing a forward's large buffers back to the
/// kernel after every op. A prompt's activations are tens of megabytes each,
/// freed and allocated again layer after layer; at glibc's default
/// thresholds each round trip unmaps the pages and faults them back in,
/// which cost a fifth of the prefill speed on a 1.5B model. glibc raises the
/// thresholds itself only when a block that large happens to be freed first.
/// Peak memory is the same: the blocks kept are the ones about to be reused.
/// glibc only (other allocators keep their own caches); once per process.
pub(crate) fn keep_large_blocks() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        /// The largest value every glibc accepts (half a 64 MiB heap).
        const MMAP: libc::c_int = 32 << 20;
        /// Free memory kept at the top of a heap.
        const TRIM: libc::c_int = 256 << 20;
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // SAFETY: `mallopt` takes plain integers and locks internally.
            unsafe {
                libc::mallopt(libc::M_MMAP_THRESHOLD, MMAP);
                libc::mallopt(libc::M_TRIM_THRESHOLD, TRIM);
            }
        });
    }
}

/// The same numbers by two ways of computing them. To the bit on x86, where
/// every kernel under test sums in one order; elsewhere the matrix crate
/// picks another kernel by shape, so the last bits may differ.
#[cfg(test)]
pub(crate) fn assert_same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    if cfg!(target_arch = "x86_64") {
        assert_eq!(a, b, "{what}");
        return;
    }
    let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x == y || (x - y).abs() <= 1e-6 * top, "{what} at {i}: {x} vs {y}");
    }
}

/// Between the samples of a tune, outside what is timed: what `pool`'s
/// threads and this one hold free goes back once 256 MiB have come on top of
/// what was left the last time. Kokoro's tune used 250 MiB and held 1.5 GB
/// (2026-12-26).
pub(crate) fn tidy(pool: Option<&rayon::ThreadPool>) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LEFT: AtomicU64 = AtomicU64::new(0);
    if own_pages().is_some_and(|n| n > LEFT.load(Relaxed) + (256 << 20)) {
        if let Some(p) = pool {
            p.broadcast(|_| empty_heap());
        }
        give_back();
        LEFT.store(own_pages().unwrap_or(0), Relaxed);
    }
}

/// Gives the pages of what this thread's heap holds free back to the system.
/// glibc's threads have heaps of their own, up to 64 MiB each, and
/// `malloc_trim` leaves the free end of every one but the main thread's as it
/// is: 16 threads kept 375 MiB. So the thread takes its free blocks, says
/// their pages are not needed, and frees them again. Changes no setting;
/// nothing elsewhere, where allocators return pages by themselves.
pub(crate) fn empty_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        /// Below every threshold from which a block is a mapping of its own:
        /// freeing one of those would raise that threshold.
        const BLOCK: usize = 120 << 10;
        /// Blocks in a row whose pages were never touched: the end.
        const FRESH: usize = 8;
        // SAFETY: a plain query.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
        let mut held: Vec<*mut libc::c_void> = Vec::with_capacity(4096);
        let mut fresh = 0;
        while held.len() < held.capacity() && fresh < FRESH {
            // SAFETY: a block of this function's own until it frees it; the
            // whole pages inside it hold nothing anybody reads.
            unsafe {
                let p = libc::malloc(BLOCK);
                if p.is_null() {
                    break;
                }
                held.push(p);
                let skip = p.cast::<u8>().align_offset(page);
                let len = BLOCK.saturating_sub(skip) / page * page;
                let inside = p.cast::<u8>().wrapping_add(skip).cast::<libc::c_void>();
                let mut there = 0u8;
                if len == 0 || libc::mincore(inside, page, &raw mut there) != 0 || there & 1 == 0 {
                    fresh += 1;
                } else {
                    fresh = 0;
                    libc::madvise(inside, len, libc::MADV_DONTNEED);
                }
            }
        }
        // SAFETY: each came from `malloc` above and is freed once.
        held.into_iter().for_each(|p| unsafe { libc::free(p) });
    }
}

/// Resident bytes that are no file's, where `/proc` says.
fn own_pages() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("RssAnon:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? * 1024)
}

/// Hands the C allocator's free blocks back to the system: after a model or
/// a copy of one is dropped, which [`keep_large_blocks`] would keep, and
/// after a load. Changes no setting of the allocator, which is the app's.
pub fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: takes a plain integer and locks internally.
    {
        empty_heap();
        unsafe { libc::malloc_trim(0) };
    }
    #[cfg(target_os = "android")]
    {
        unsafe extern "C" {
            fn mallopt(param: libc::c_int, value: libc::c_int) -> libc::c_int;
        }
        /// bionic's `M_PURGE` (`malloc.h`, API 28): an action, not a setting.
        const M_PURGE: libc::c_int = -101;
        // SAFETY: takes plain integers and locks internally; an older
        // system does not know the number and returns 0.
        unsafe {
            mallopt(M_PURGE, 0);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: usize) -> usize;
        }
        // SAFETY: no zone means all of them, no goal as much as there is.
        unsafe {
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

#[cfg(all(test, target_os = "linux", target_env = "gnu"))]
mod tests {
    /// Threads that freed what they used hold next to nothing afterwards,
    /// and their heaps still work.
    #[test]
    fn a_threads_heap_gives_its_pages_back() {
        std::thread::spawn(|| {
            // Written blocks; one of zeros would be fresh pages nobody touched.
            let fill = |n: usize| (0..n * 16).map(|i| vec![i as u8 | 1; 64 << 10]).collect::<Vec<_>>();
            let resident = |v: &[(usize, usize)]| -> usize {
                v.iter()
                    .filter(|(at, _)| {
                        let mut there = 0u8;
                        // SAFETY: only asks whether the page is in memory;
                        // an address that is no longer mapped is an error.
                        unsafe { libc::mincore((at + 8192 & !4095) as *mut libc::c_void, 4096, &raw mut there) == 0 && there & 1 == 1 }
                    })
                    .count()
            };
            let used = fill(24);
            let at: Vec<(usize, usize)> = used.iter().map(|b| (b.as_ptr() as usize, b.len())).collect();
            assert_eq!(resident(&at), at.len());
            drop(used);
            super::empty_heap();
            assert!(resident(&at) * 10 < at.len(), "{} of {} blocks still in memory", resident(&at), at.len());
            let again = fill(24);
            assert!(again.iter().enumerate().all(|(i, b)| b.iter().all(|v| *v == i as u8 | 1)));
        })
        .join()
        .unwrap();
    }
}
