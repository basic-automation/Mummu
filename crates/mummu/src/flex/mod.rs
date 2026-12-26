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
pub mod head;
pub mod insitu;
pub mod kernels;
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

/// Hands the C allocator's free blocks back to the system: after a model or
/// a copy of one is dropped, which [`keep_large_blocks`] would keep, and
/// after a load. Changes no setting of the allocator, which is the app's.
pub fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: takes a plain integer and locks internally.
    unsafe {
        libc::malloc_trim(0);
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
