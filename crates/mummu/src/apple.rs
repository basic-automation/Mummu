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

/// `(busy, total)` ticks of all CPUs together since the start.
#[must_use]
pub fn cpu_ticks() -> Option<(u64, u64)> {
    // SAFETY: the struct belongs to the flavor.
    let v: libc::host_cpu_load_info = unsafe { statistics(libc::HOST_CPU_LOAD_INFO) }?;
    let total: u64 = v.cpu_ticks.iter().map(|&t| u64::from(t)).sum();
    Some((total - u64::from(v.cpu_ticks[libc::CPU_STATE_IDLE as usize]), total))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_readings_fit_the_machine() {
        let total = mem_total().unwrap();
        assert!(total >= 1 << 30);
        for part in [mem_available().unwrap(), mem_resident().unwrap()] {
            assert!(part > 1 << 20 && part < total, "{part} of {total}");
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
