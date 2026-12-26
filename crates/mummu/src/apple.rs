//! What Linux says in `/proc`, asked from the kernel on Apple systems.

use std::mem::{size_of, zeroed};

/// Clock ticks a second, the unit of [`cpu_ticks`] and [`own_ticks`].
const HZ: u64 = 100;

#[allow(deprecated)] // `libc` points at another crate; the call is the same
fn host() -> libc::mach_port_t {
    static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    // SAFETY: a plain call. Each one hands out a port reference: ask once.
    *HOST.get_or_init(|| unsafe { libc::mach_host_self() })
}

/// One `host_statistics64` answer; `T` must be the struct of `flavor`.
///
/// # Safety
/// `T` is a plain C struct of integers, and the one `flavor` writes.
unsafe fn statistics<T>(flavor: i32) -> Option<T> {
    // SAFETY: zeroed integers are valid; the kernel writes at most `n` words.
    unsafe {
        let mut v: T = zeroed();
        let mut n = (size_of::<T>() / size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        (libc::host_statistics64(host(), flavor, (&raw mut v).cast(), &raw mut n) == libc::KERN_SUCCESS).then_some(v)
    }
}

/// Physical memory in bytes.
#[must_use]
pub fn mem_total() -> Option<u64> {
    let (mut v, mut len) = (0u64, size_of::<u64>());
    // SAFETY: `v` and `len` are valid for the call.
    let r = unsafe { libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut v).cast(), &raw mut len, std::ptr::null_mut(), 0) };
    (r == 0 && v > 0).then_some(v)
}

/// Memory a new allocation could get without swapping: free pages, and those
/// nobody used lately (mostly the file cache).
#[must_use]
pub fn mem_available() -> Option<u64> {
    // SAFETY: the struct belongs to the flavor.
    let v: libc::vm_statistics64 = unsafe { statistics(libc::HOST_VM_INFO64) }?;
    // SAFETY: a constant the system library sets before `main`.
    let page = unsafe { libc::vm_page_size } as u64;
    Some((u64::from(v.free_count) + u64::from(v.inactive_count)) * page)
}

/// This process's resident memory in bytes.
#[must_use]
#[allow(deprecated)]
pub fn mem_resident() -> Option<u64> {
    // SAFETY: zeroed integers are valid; the kernel writes at most `n` words.
    unsafe {
        let mut v: libc::mach_task_basic_info = zeroed();
        let mut n = libc::MACH_TASK_BASIC_INFO_COUNT;
        let r = libc::task_info(libc::mach_task_self(), libc::MACH_TASK_BASIC_INFO, (&raw mut v).cast(), &raw mut n);
        let bytes = v.resident_size;
        (r == libc::KERN_SUCCESS).then_some(bytes)
    }
}

/// `(busy, total)` ticks of all CPUs together since the start. Asked per
/// processor: `host_statistics64` repeats an old answer to a second call soon
/// after the first, so two readings 100 ms apart could show no time passed.
#[must_use]
#[allow(deprecated)]
pub fn cpu_ticks() -> Option<(u64, u64)> {
    const STATES: usize = libc::CPU_STATE_MAX as usize;
    // SAFETY: the kernel hands out `n` integers, `STATES` for each processor,
    // in memory that is ours to give back.
    unsafe {
        let (mut cpus, mut info, mut n) = (0, std::ptr::null_mut(), 0);
        if libc::host_processor_info(host(), libc::PROCESSOR_CPU_LOAD_INFO, &raw mut cpus, &raw mut info, &raw mut n) != libc::KERN_SUCCESS || info.is_null() {
            return None;
        }
        let (mut idle, mut total) = (0u64, 0u64);
        for cpu in std::slice::from_raw_parts(info.cast::<u32>(), n as usize).chunks_exact(STATES) {
            total += cpu.iter().map(|&t| u64::from(t)).sum::<u64>();
            idle += u64::from(cpu[libc::CPU_STATE_IDLE as usize]);
        }
        libc::vm_deallocate(libc::mach_task_self(), info as libc::vm_address_t, n as usize * size_of::<libc::integer_t>());
        Some((total - idle, total))
    }
}

/// Ticks this process ran, on any CPU.
#[must_use]
pub fn own_ticks() -> u64 {
    // SAFETY: a zeroed `rusage` is valid and lives for the call.
    let r = unsafe {
        let mut r: libc::rusage = zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &raw mut r) != 0 {
            return 0;
        }
        r
    };
    let us = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
    (us(r.ru_utime) + us(r.ru_stime)) * HZ / 1_000_000
}

/// `y[m, n] = x[m, k] · wᵀ`, `w` as `[n, k]`, by the system's matrix library:
/// it uses the matrix unit of Apple chips, which no stable instruction set
/// reaches. Rows of `y` are `stride` apart.
///
/// # Safety
/// `y` must be valid for writes of `n` values at each of `m` rows, which
/// nothing else touches meanwhile.
pub(crate) unsafe fn product_into(x: &[f32], w: &[f32], [m, k, n]: [usize; 3], y: *mut f32, stride: usize) {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn cblas_sgemm(order: i32, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
    }
    /// `CblasRowMajor`, `CblasNoTrans`, `CblasTrans`.
    const ROWS: i32 = 101;
    const AS_IS: i32 = 111;
    const TURNED: i32 = 112;
    assert!(x.len() >= m * k && w.len() >= n * k && stride >= n, "a product's shape");
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let i = |v: usize| i32::try_from(v).expect("a matrix side fits 31 bits");
    // SAFETY: the lengths were checked; `y` is the caller's promise.
    unsafe { cblas_sgemm(ROWS, AS_IS, TURNED, i(m), i(n), i(k), 1.0, x.as_ptr(), i(k), w.as_ptr(), i(k), 0.0, y, i(stride)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_writes_its_columns_and_no_others() {
        for [m, k, n] in [[1, 1, 1], [3, 256, 64], [70, 33, 5]] {
            let v = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * s).sin()).collect() };
            let (x, w, stride) = (v(m * k, 0.7), v(n * k, 0.3), n + 2);
            let mut y = vec![9f32; m * stride];
            // SAFETY: `y` holds `m` rows of `stride` values, and is ours.
            unsafe { product_into(&x, &w, [m, k, n], y.as_mut_ptr().add(1), stride) };
            for (r, row) in y.chunks(stride).enumerate() {
                assert!(row[0] == 9.0 && row[n + 1] == 9.0, "a neighbour was overwritten");
                for c in 0..n {
                    let want: f64 = (0..k).map(|i| f64::from(x[r * k + i]) * f64::from(w[c * k + i])).sum();
                    assert!((f64::from(row[c + 1]) - want).abs() < 1e-4, "{m} {k} {n} at {r} {c}");
                }
            }
        }
    }

    #[test]
    fn memory_readings_fit_the_machine() {
        let total = mem_total().unwrap();
        assert!(total >= 1 << 30);
        for part in [mem_available().unwrap(), mem_resident().unwrap()] {
            assert!(part > 1 << 20 && part < total, "{part} of {total}");
        }
    }

    #[test]
    fn readings_close_together_see_time_pass() {
        for _ in 0..10 {
            let a = cpu_ticks().unwrap().1;
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(cpu_ticks().unwrap().1 > a);
        }
    }

    #[test]
    fn own_work_shows_in_both_counters() {
        let ((busy, all), own) = (cpu_ticks().unwrap(), own_ticks());
        let t = std::time::Instant::now();
        while t.elapsed().as_millis() < 300 {
            std::hint::black_box(0);
        }
        let ((busy2, all2), own2) = (cpu_ticks().unwrap(), own_ticks());
        assert!(own2 >= own + 5, "{own} {own2}");
        assert!(busy2 >= busy + 5 && all2 - all >= busy2 - busy, "{busy} {busy2} of {all} {all2}");
    }
}

fn text(name: &std::ffi::CStr) -> Option<String> {
    let mut v = [0u8; 128];
    let mut len = v.len();
    // SAFETY: `len` is the size of `v`; no more than that is written.
    let r = unsafe { libc::sysctlbyname(name.as_ptr(), v.as_mut_ptr().cast(), &raw mut len, std::ptr::null_mut(), 0) };
    let s = std::ffi::CStr::from_bytes_until_nul(&v).ok()?.to_str().ok()?.trim();
    (r == 0 && !s.is_empty()).then(|| s.to_string())
}

/// The core types (the processor's family and the level's name, `Performance`
/// or `Efficiency`) and what the processor calls itself, with the cores of
/// each level.
#[must_use]
pub fn processor() -> Option<(Vec<String>, String)> {
    let mut family = 0u32;
    let mut len = size_of::<u32>();
    // SAFETY: `family` and `len` are valid for the call.
    let r = unsafe { libc::sysctlbyname(c"hw.cpufamily".as_ptr(), (&raw mut family).cast(), &raw mut len, std::ptr::null_mut(), 0) };
    let name = text(c"machdep.cpu.brand_string")?;
    let levels = [c"hw.perflevel0.name", c"hw.perflevel1.name", c"hw.perflevel2.name"].into_iter().map_while(text);
    let mut types: Vec<String> = levels.map(|l| format!("Apple {family:#x} {l}")).collect();
    if types.is_empty() {
        types.push(format!("Apple {family:#x}"));
    }
    let cores: Vec<String> = crate::backend::core_tiers().iter().map(ToString::to_string).collect();
    (r == 0 && family != 0).then(|| (types, format!("{name} {}", cores.join("+"))))
}
