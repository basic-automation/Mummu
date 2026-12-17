//! A persistent spin pool for the decode step's small parallel loops.
//!
//! Rayon's fork/join wakes sleeping workers through futexes for every
//! call; a decode step makes ~200 matvecs of 10–100 µs each, so that wake
//! and join latency is a large share of each one (ggml keeps its threads
//! spinning on a barrier for the same reason). Here the workers stay hot
//! between calls — spinning for a short window, then parking on a condvar
//! so an idle pool costs nothing — and pull task indices from one shared
//! ticket. There is no barrier: a worker that is preempted simply claims
//! fewer tasks, so a loaded machine degrades to fewer helpers rather than
//! to a stall.
//!
//! Which executor runs (rayon or this pool, and at how many threads) is an
//! auto knob ([`crate::nn::kquant::exec_knob`]), never a flag.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long an idle worker spins before parking.
const SPIN: Duration = Duration::from_micros(400);

type Job = *const (dyn Fn(usize) + Sync + 'static);

struct Shared {
    /// `generation << 32 | next task index`.
    ticket: AtomicU64,
    /// `generation << 32 | task count` (stale workers see the old generation).
    tasks: AtomicU64,
    done: AtomicUsize,
    /// Written by the (single, locked) caller before the ticket is
    /// published with `Release`; read by a worker only after it claimed a
    /// task of that generation with `Acquire`.
    job: UnsafeCell<Job>,
    panicked: AtomicBool,
    sleeping: AtomicUsize,
    park: Mutex<()>,
    wake: Condvar,
    quit: AtomicBool,
}

// SAFETY: `job` is only written while no task of a live generation is
// claimable (see `Shared::job`); every other field is atomic or locked.
unsafe impl Sync for Shared {}
// SAFETY: as above; the raw job pointer is only dereferenced under the
// generation protocol.
unsafe impl Send for Shared {}

/// A pool of `threads - 1` pinned workers; the calling thread is the last.
pub struct SpinPool {
    shared: Arc<Shared>,
    threads: usize,
    caller: Mutex<()>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

thread_local! {
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn gen_of(t: u64) -> u64 {
    t >> 32
}

/// Claim one task of generation `g`; `None` when the generation moved on or
/// its tasks are all claimed.
fn claim(s: &Shared, g: u64) -> Option<usize> {
    let mut t = s.ticket.load(Ordering::Acquire);
    loop {
        if gen_of(t) != g {
            return None;
        }
        let i = (t & 0xffff_ffff) as usize;
        let n = s.tasks.load(Ordering::Acquire);
        if gen_of(n) != g || i >= (n & 0xffff_ffff) as usize {
            return None;
        }
        match s
            .ticket
            .compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => return Some(i),
            Err(n) => t = n,
        }
    }
}

fn run_claimed(s: &Shared, g: u64) {
    while let Some(i) = claim(s, g) {
        // SAFETY: a task of generation `g` is claimed and not yet counted
        // done, so the caller is still inside `run` and `job` is live.
        let f = unsafe { &**s.job.get() };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))).is_err() {
            s.panicked.store(true, Ordering::Relaxed);
        }
        s.done.fetch_add(1, Ordering::AcqRel);
    }
}

fn worker(s: &Shared, cpu: Option<usize>) {
    pin(cpu);
    IN_POOL.with(|p| p.set(true));
    let mut seen = gen_of(s.ticket.load(Ordering::Acquire));
    loop {
        // Spin for new work, then park.
        let start = Instant::now();
        let mut spins = 0u32;
        let g = loop {
            let g = gen_of(s.ticket.load(Ordering::Acquire));
            if g != seen {
                break g;
            }
            if s.quit.load(Ordering::Relaxed) {
                return;
            }
            std::hint::spin_loop();
            spins += 1;
            if spins % 256 == 0 && start.elapsed() > SPIN {
                let guard = s.park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                s.sleeping.fetch_add(1, Ordering::SeqCst);
                let mut guard = guard;
                while gen_of(s.ticket.load(Ordering::SeqCst)) == seen && !s.quit.load(Ordering::SeqCst) {
                    guard = s.wake.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                s.sleeping.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                spins = 0;
            }
        };
        seen = g;
        run_claimed(s, g);
    }
}

fn pin(cpu: Option<usize>) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(c) = cpu {
        // SAFETY: a zeroed cpu_set_t is valid; it lives for the call.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(c, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set);
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = cpu;
}

/// One CPU per physical core, fastest first (SMT siblings dropped); empty
/// where sysfs is unreadable.
#[must_use]
pub fn physical_cpus() -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    crate::backend::cpus_ranked()
        .into_iter()
        .filter(|&c| {
            let sib = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
            ))
            .unwrap_or_else(|_| c.to_string());
            seen.insert(sib.trim().to_string())
        })
        .collect()
}

impl SpinPool {
    /// `threads` total (the caller included), workers pinned to `cpus`
    /// (unpinned where `cpus` is shorter).
    #[must_use]
    pub fn new(threads: usize, cpus: &[usize]) -> Self {
        let threads = threads.max(1);
        let empty: &'static (dyn Fn(usize) + Sync) = &|_| {};
        let shared = Arc::new(Shared {
            ticket: AtomicU64::new(0),
            tasks: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: UnsafeCell::new(empty as Job),
            panicked: AtomicBool::new(false),
            sleeping: AtomicUsize::new(0),
            park: Mutex::new(()),
            wake: Condvar::new(),
            quit: AtomicBool::new(false),
        });
        // The caller keeps the first (fastest) core free; workers take the rest.
        let handles = (1..threads)
            .map(|i| {
                let s = Arc::clone(&shared);
                let cpu = cpus.get(i).copied();
                std::thread::Builder::new()
                    .name(format!("mummu-exec-{i}"))
                    .spawn(move || worker(&s, cpu))
                    .expect("spawn exec worker")
            })
            .collect();
        Self {
            shared,
            threads,
            caller: Mutex::new(()),
            handles,
        }
    }

    /// Threads that run a call (the caller included).
    #[must_use]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `f(0..tasks)` across the pool and the calling thread. `false`
    /// (and nothing run) when the pool is busy or called from one of its own
    /// workers: the caller then runs its fallback.
    pub fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
        if IN_POOL.with(std::cell::Cell::get) {
            return false;
        }
        let Ok(_guard) = self.caller.try_lock() else {
            return false;
        };
        if tasks == 0 {
            return true;
        }
        let s = &*self.shared;
        let g = gen_of(s.ticket.load(Ordering::Acquire)) + 1;
        // SAFETY: the lifetime is erased only for the span of this call:
        // we return only after every task of generation `g` is done, and
        // no task of another generation can be claimed against this job.
        unsafe {
            *s.job.get() = std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f);
        }
        s.done.store(0, Ordering::Relaxed);
        s.tasks.store(g << 32 | tasks as u64, Ordering::SeqCst);
        s.ticket.store(g << 32, Ordering::SeqCst);
        if s.sleeping.load(Ordering::SeqCst) > 0 {
            let _l = s.park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            s.wake.notify_all();
        }
        run_claimed(s, g);
        while s.done.load(Ordering::Acquire) < tasks {
            std::hint::spin_loop();
        }
        // Retire the generation: nothing more claimable against `f`.
        s.tasks.store(g << 32, Ordering::SeqCst);
        if s.panicked.swap(false, Ordering::Relaxed) {
            panic!("exec pool task panicked");
        }
        true
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        {
            let _l = self.shared.park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            self.shared.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// The executor setting: 0 runs rayon; `n > 0` runs a [`SpinPool`] of `n`
/// threads (built once per size, parked when unused).
static THREADS: AtomicUsize = AtomicUsize::new(0);

fn pools() -> &'static Mutex<Vec<Arc<SpinPool>>> {
    static P: OnceLock<Mutex<Vec<Arc<SpinPool>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(Vec::new()))
}

/// Select the executor ([`THREADS`]).
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

/// The current executor's thread count (0: rayon).
#[must_use]
pub fn threads() -> usize {
    THREADS.load(Ordering::Relaxed)
}

/// The pool of the current setting, if it is a spin pool.
#[must_use]
pub fn current() -> Option<Arc<SpinPool>> {
    let n = threads();
    if n == 0 {
        return None;
    }
    let mut v = pools().lock().ok()?;
    if let Some(p) = v.iter().find(|p| p.threads() == n) {
        return Some(Arc::clone(p));
    }
    let p = Arc::new(SpinPool::new(n, &physical_cpus()));
    v.push(Arc::clone(&p));
    Some(p)
}

/// The executor candidates auto races: rayon, then the spin pool at every
/// physical core and at half of them.
#[must_use]
pub fn candidates() -> Vec<usize> {
    let p = physical_cpus().len().max(
        std::thread::available_parallelism().map_or(1, |n| n.get()) / 2,
    );
    let mut c = vec![0, p.max(1)];
    if p >= 4 {
        c.push(p / 2);
    }
    c
}

/// Run `f(0..tasks)` on the current executor: the spin pool when selected
/// and free, else rayon.
pub fn for_each(tasks: usize, f: &(dyn Fn(usize) + Sync)) {
    if let Some(p) = current()
        && p.run(tasks, f)
    {
        return;
    }
    use rayon::prelude::*;
    (0..tasks).into_par_iter().for_each(f);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        let p = SpinPool::new(4, &[]);
        for n in [0usize, 1, 3, 97, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            assert!(p.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }));
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
        // After the workers park, a call still completes.
        std::thread::sleep(Duration::from_millis(5));
        let c = AtomicUsize::new(0);
        assert!(p.run(64, &|_| {
            c.fetch_add(1, Ordering::Relaxed);
        }));
        assert_eq!(c.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn nested_call_falls_back() {
        let p = Arc::new(SpinPool::new(3, &[]));
        let q = Arc::clone(&p);
        let inner = AtomicUsize::new(0);
        assert!(p.run(8, &|_| {
            // Busy (or a worker): refused, caller runs its fallback.
            assert!(!q.run(1, &|_| {}));
            inner.fetch_add(1, Ordering::Relaxed);
        }));
        assert_eq!(inner.load(Ordering::Relaxed), 8);
    }
}
