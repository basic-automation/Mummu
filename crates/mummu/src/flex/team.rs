//! A host team for one decode step: the pool's workers stay in one parallel
//! region for the whole forward and take each kernel's tasks off an atomic
//! ticket, spinning in between.
//!
//! A decode step is about two hundred short products (tens of microseconds
//! each) back to back. As separate rayon calls each one wakes the workers,
//! splits its range recursively and joins; that cost rivals the products'
//! own streaming time. ggml runs its graph the same way as this: one team,
//! a spin barrier per op.
//!
//! [`scoped`] opens the region on the current pool; [`each`] runs tasks on
//! the open team, or on rayon where there is none (prefill, untuned graphs,
//! code nested inside a task). Same tasks, same results: whether a graph
//! opens a team is auto's race ([`crate::auto::tune_graph`]). That verdict
//! is a quiet machine's: a spinning worker whose core another process took
//! holds up every kernel, so the steps themselves keep checking it
//! ([`super::ways`]).
//!
//! One owner per pool at a time: a team keeps the pool's other workers until
//! it closes, so a second [`scoped`] on the same pool gets only the workers
//! that are free. Two owners that each steal rayon work while waiting could
//! in theory pick up each other's `serve` and wait on one another; callers
//! that share a pool must not run decode steps on it concurrently
//! (mummu-serve runs one generation at a time).

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

type Job = *const (dyn Fn(usize) + Sync);

/// Most tasks one [`each`] posts to a team (the ticket's field width).
const MAX_TASKS: usize = u16::MAX as usize;

/// Spins before an idle worker starts yielding its core: about a
/// millisecond, longer than any gap between the kernels of a step.
const SPINS: u32 = 1 << 15;

struct Team {
    /// `generation << 32 | tasks << 16 | next task`. One word, so a claim
    /// can only succeed on the job it was read from.
    ticket: AtomicU64,
    /// Tasks of the current job finished.
    done: AtomicUsize,
    /// The current job; written by the owner between jobs only.
    job: UnsafeCell<Option<Job>>,
    closed: AtomicBool,
    panicked: AtomicBool,
}

// SAFETY: `job` is written only by the owning thread while no claim is
// outstanding (`run` returns after every task of the previous job finished)
// and read only by a thread holding a claim on the current job.
unsafe impl Sync for Team {}

thread_local! {
    /// The team this thread owns (is the serial part of), if any.
    static OWNED: Cell<*const Team> = const { Cell::new(std::ptr::null()) };
}

/// Counts a claimed task as finished, also when it unwinds.
struct Finish<'a>(&'a Team);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.panicked.store(true, Ordering::Relaxed);
        }
        self.0.done.fetch_add(1, Ordering::Release);
    }
}

impl Team {
    /// Claims and runs one task of the current job; `false` when none is
    /// left to claim.
    fn work(&self) -> bool {
        let t = self.ticket.load(Ordering::Acquire);
        let (tasks, next) = ((t >> 16) & 0xffff, t & 0xffff);
        if next >= tasks {
            return false;
        }
        if self.ticket.compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            let _finish = Finish(self);
            // SAFETY: the claim is on the current job, which the owner
            // neither replaces nor drops until `done` counts this task.
            let job = unsafe { &*(*self.job.get()).expect("a published job") };
            job(usize::try_from(next).expect("16 bits"));
        }
        true
    }

    /// Claims every task left without running it; how many there were.
    fn exhaust(&self) -> usize {
        let tasks = |t: u64| (t >> 16) & 0xffff;
        let t = self
            .ticket
            .try_update(Ordering::AcqRel, Ordering::Acquire, |t| Some((t & !0xffff) | tasks(t)))
            .unwrap_or_else(|t| t);
        usize::try_from(tasks(t) - (t & 0xffff).min(tasks(t))).expect("16 bits")
    }

    fn serve(&self) {
        let mut idle = 0u32;
        while !self.closed.load(Ordering::Acquire) {
            if self.work() {
                idle = 0;
            } else if idle < SPINS {
                idle += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Owner only: runs `f(0..tasks)` on the team, the owner included.
    fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        self.done.store(0, Ordering::Relaxed);
        // SAFETY: no claim is outstanding (see `Sync`); the lifetime is
        // erased, and `f` outlives every task because this returns (or
        // unwinds, see `Wait`) only after all of them finished.
        unsafe { *self.job.get() = Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f)) };
        let g = (self.ticket.load(Ordering::Relaxed) >> 32).wrapping_add(1);
        self.ticket.store((g << 32) | ((tasks as u64) << 16), Ordering::Release);

        /// Waits for the tasks others claimed, also when the owner's own
        /// task unwinds.
        struct Wait<'a>(&'a Team, usize);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                // Unwinding: drop the tasks nobody has claimed yet, so the
                // wait is only for those already running.
                let dropped = if std::thread::panicking() { self.0.exhaust() } else { 0 };
                let mut idle = 0u32;
                while self.0.done.load(Ordering::Acquire) + dropped < self.1 {
                    // Past any task's length the thread awaited has lost its
                    // core, perhaps to this one.
                    if idle < SPINS {
                        idle += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
        {
            let _wait = Wait(self, tasks);
            while self.work() {}
        }
        assert!(!self.panicked.load(Ordering::Relaxed), "a team task panicked");
    }
}

/// Runs `f` on this thread with the current rayon pool's other workers
/// serving it as a team. Plain `f()` off a pool, on a pool of one, or
/// inside another team.
pub fn scoped<R>(f: impl FnOnce() -> R) -> R {
    let Some(me) = rayon::current_thread_index() else { return f() };
    if rayon::current_num_threads() < 2 || !OWNED.get().is_null() {
        return f();
    }
    let team = Team {
        ticket: AtomicU64::new(0),
        done: AtomicUsize::new(0),
        job: UnsafeCell::new(None),
        closed: AtomicBool::new(false),
        panicked: AtomicBool::new(false),
    };
    /// Lets the workers go, also when `f` unwinds.
    struct Close<'a>(&'a Team);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            OWNED.set(std::ptr::null());
            self.0.closed.store(true, Ordering::Release);
        }
    }
    let team = &team;
    rayon::in_place_scope(|s| {
        s.spawn_broadcast(move |_, cx| {
            if cx.index() != me {
                team.serve();
            }
        });
        OWNED.set(team);
        let _close = Close(team);
        f()
    })
}

/// Is a team open for this thread's [`each`] calls?
#[must_use]
pub fn open() -> bool {
    !OWNED.get().is_null()
}

/// Runs `f(0), …, f(tasks - 1)` in parallel: on this thread's team, else on
/// the current rayon pool.
pub fn each(tasks: usize, f: impl Fn(usize) + Sync) {
    let team = OWNED.get();
    if team.is_null() || tasks > MAX_TASKS {
        use rayon::prelude::*;
        (0..tasks).into_par_iter().for_each(&f);
        return;
    }
    if tasks < 2 {
        (0..tasks).for_each(f);
        return;
    }
    // Code nested in the owner's own tasks must not post a second job.
    struct Restore(*const Team);
    impl Drop for Restore {
        fn drop(&mut self) {
            OWNED.set(self.0);
        }
    }
    let _restore = Restore(OWNED.replace(std::ptr::null()));
    // SAFETY: set by `scoped` on this thread, cleared before the team drops.
    unsafe { &*team }.run(tasks, &f);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
    }

    #[test]
    fn every_task_runs_once_on_a_team_and_on_rayon() {
        for n in [1, 2, 7] {
            pool(n).install(|| {
                for teamed in [false, true] {
                    let body = || {
                        assert_eq!(open(), teamed && n > 1);
                        for tasks in [0usize, 1, 2, 31, 1000] {
                            for _ in 0..200 {
                                let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
                                each(tasks, |i| {
                                    hits[i].fetch_add(1, Ordering::Relaxed);
                                });
                                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                            }
                        }
                    };
                    if teamed { scoped(body) } else { body() }
                }
                assert!(!open());
            });
        }
    }

    #[test]
    fn nested_calls_inside_a_task_finish() {
        let sum = AtomicUsize::new(0);
        pool(4).install(|| {
            scoped(|| {
                each(16, |_| {
                    each(8, |j| {
                        sum.fetch_add(j, Ordering::Relaxed);
                    });
                });
            });
        });
        assert_eq!(sum.into_inner(), 16 * 28);
    }

    #[test]
    fn a_panicking_task_reaches_the_caller_and_frees_the_pool() {
        let p = pool(4);
        for bad in [0usize, 13] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.install(|| scoped(|| each(32, |i| assert!(i != bad, "task {i}"))));
            }));
            assert!(r.is_err());
        }
        // The workers left the team: a broadcast needs every one of them.
        assert_eq!(p.broadcast(|c| c.index()).len(), 4);
    }
}
