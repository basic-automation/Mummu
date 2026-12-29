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
//! code nested inside a task). [`each_units`] cuts a task's units in
//! quarters claimed as threads go, so a thread that loses its core to
//! another program holds up a job by a quarter of its task at most: the
//! rest is taken over by whoever is free. Same tasks, same results:
//! whether a graph opens a team is auto's race
//! ([`crate::auto::tune_graph`]). That verdict is a quiet machine's: a
//! spinning worker whose core another process took
//! holds up every kernel, so the steps themselves keep checking it
//! ([`super::ways`]).
//!
//! Nothing may wait on a worker for ever. A worker takes up `serve` as a
//! rayon job, and rayon hands jobs also to a worker that waits in the middle
//! of another one: the task below it then rests until `serve` returns. When
//! that task is a piece of a plain rayon call the owner makes inside the
//! step, the owner waits for the worker and the worker for the owner (seen
//! 2026-12-24: the owner asleep, every other worker serving). So a worker
//! leaves a team that has had nothing new for [`PATIENCE`]. An owner that
//! waits posts nothing, hence every such wait ends, also with two owners on
//! one pool or a broadcast inside a step. The owner needs no worker to get
//! its tasks done, so one that left costs time and nothing else.

use std::cell::{Cell, UnsafeCell};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

type Job = *const (dyn Fn(usize) + Sync);

/// Most tasks one [`each`] posts to a team (the ticket's field width).
const MAX_TASKS: usize = u16::MAX as usize;

/// Spins before an idle worker starts yielding its core: about a
/// millisecond, longer than any gap between the kernels of a step.
const SPINS: u32 = 1 << 15;

/// How long a worker waits for a team's next job before it leaves. Longer
/// than an owner that lost its core is usually away; what a wait that would
/// not end otherwise costs.
const PATIENCE: Duration = Duration::from_millis(20);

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

    /// Works on the owner's jobs until the team closes or has had none for
    /// [`PATIENCE`]: this may be running on top of a task the owner waits
    /// for (see the module docs), so it must end by itself.
    fn serve(&self) {
        let mut idle = 0u32;
        let mut since: Option<Instant> = None;
        let mut seen = self.ticket.load(Ordering::Relaxed);
        while !self.closed.load(Ordering::Acquire) {
            let worked = self.work();
            let ticket = self.ticket.load(Ordering::Relaxed);
            if worked || ticket != seen {
                (idle, since, seen) = (0, None, ticket);
            } else if idle < SPINS {
                idle += 1;
                std::hint::spin_loop();
            } else if since.get_or_insert_with(Instant::now).elapsed() < PATIENCE {
                std::thread::yield_now();
            } else {
                return;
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

/// Claims the next piece of a task: `cursor` only ever moves forward, so a
/// piece is claimed once however many threads reach for it.
fn claim(cursor: &AtomicUsize, units: usize, piece: usize) -> Option<Range<usize>> {
    let mut at = cursor.load(Ordering::Acquire);
    loop {
        if at >= units {
            return None;
        }
        let end = (at + piece).min(units);
        match cursor.compare_exchange_weak(at, end, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(at..end),
            Err(seen) => at = seen,
        }
    }
}

/// Runs `f(task, range)` over every unit of every task, in pieces a thread
/// claims as it goes: a task's units are cut in quarters, claimed off its
/// cursor, and a thread with no task of its own left takes the unclaimed
/// tail of another's. A thread another program took a core from therefore
/// holds up the job by at most the quarter it had claimed, not by its whole
/// task, and no unit runs twice. Without a team each task runs whole on
/// rayon, as [`each`] does.
pub fn each_units(tasks: usize, units: impl Fn(usize) -> usize + Sync, f: impl Fn(usize, Range<usize>) + Sync) {
    let team = OWNED.get();
    if team.is_null() || tasks > MAX_TASKS {
        use rayon::prelude::*;
        (0..tasks).into_par_iter().for_each(|t| f(t, 0..units(t)));
        return;
    }
    if tasks == 0 {
        return;
    }
    // SAFETY: set by `scoped` on this thread, cleared before the team drops.
    let team = unsafe { &*team };
    let sizes: Vec<usize> = (0..tasks).map(&units).collect();
    let total: usize = sizes.iter().sum();
    if total == 0 {
        return;
    }
    let cursors: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
    let finished = AtomicUsize::new(0);
    let homes = AtomicUsize::new(0);
    // More slots than threads, so every worker that comes to the job finds
    // one to serve from; the rest are claimed and let go once the units are
    // done, by whoever is left.
    let slots = tasks.max(64).min(MAX_TASKS);
    let job = |slot: usize| {
        // The task this thread starts on; past the last one it only steals.
        let home = homes.fetch_add(1, Ordering::Relaxed);
        let mut idle = 0u32;
        while finished.load(Ordering::Acquire) < total && !team.panicked.load(Ordering::Relaxed) {
            // Its own task first, then the others in turn from there: a
            // stealer starts where its slot says, so stealers do not all
            // reach for the same tail.
            let start = if home < tasks { home } else { slot % tasks };
            let mut claimed = None;
            for k in 0..tasks {
                let t = (start + k) % tasks;
                if cursors[t].load(Ordering::Relaxed) < sizes[t]
                    && let Some(range) = claim(&cursors[t], sizes[t], sizes[t].div_ceil(4).max(1))
                {
                    claimed = Some((t, range));
                    break;
                }
            }
            match claimed {
                Some((t, range)) => {
                    idle = 0;
                    let n = range.len();
                    f(t, range);
                    finished.fetch_add(n, Ordering::Release);
                }
                // Everything left is claimed by a thread that has not
                // finished it: wait for it, past any piece's length giving
                // the core up, as the owner's wait does.
                None => {
                    if idle < SPINS {
                        idle += 1;
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
    };
    // Code nested in the owner's own tasks must not post a second job.
    struct Restore(*const Team);
    impl Drop for Restore {
        fn drop(&mut self) {
            OWNED.set(self.0);
        }
    }
    let _restore = Restore(OWNED.replace(std::ptr::null()));
    team.run(slots, &job);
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
    fn every_unit_runs_once_however_the_pieces_are_taken() {
        for n in [1, 2, 7] {
            pool(n).install(|| {
                for teamed in [false, true] {
                    let body = || {
                        for sizes in [vec![], vec![1], vec![0, 5, 1, 64, 3], vec![100; 9]] {
                            let hits: Vec<AtomicUsize> = (0..sizes.iter().sum()).map(|_| AtomicUsize::new(0)).collect();
                            let at: Vec<usize> = sizes.iter().scan(0, |a, s| Some(std::mem::replace(a, *a + s))).collect();
                            each_units(sizes.len(), |t| sizes[t], |t, range| {
                                for u in range {
                                    hits[at[t] + u].fetch_add(1, Ordering::Relaxed);
                                }
                            });
                            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "{sizes:?}");
                        }
                    };
                    if teamed { scoped(body) } else { body() }
                }
            });
        }
    }

    /// The first piece of one task is held by a thread that does not come
    /// back: the rest of its task is taken over, not waited for.
    #[test]
    fn an_unfinished_tasks_tail_is_taken_over() {
        let done = AtomicUsize::new(0);
        let start = Instant::now();
        pool(4).install(|| {
            scoped(|| {
                each_units(4, |_| 4, |t, range| {
                    if t == 0 && range.start == 0 {
                        // Held until every other unit is done, or five
                        // seconds: without taking over, only the other
                        // tasks' twelve units ever finish.
                        while done.load(Ordering::Acquire) < 15 && start.elapsed() < Duration::from_secs(5) {
                            std::thread::yield_now();
                        }
                    } else {
                        done.fetch_add(range.len(), Ordering::Release);
                    }
                });
            });
        });
        assert_eq!(done.load(Ordering::Relaxed), 15, "the held task's tail was waited for");
        assert!(start.elapsed() < Duration::from_secs(5));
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

    /// `f` on a thread of its own; fails when it takes over 20 s, which
    /// leaves the thread behind.
    fn within_time(what: &str, f: impl FnOnce() + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        assert!(rx.recv_timeout(Duration::from_secs(20)).is_ok(), "{what} hangs or panicked");
    }

    /// The deadlock of 2026-12-24, step by step: a worker waits inside a task
    /// the owner needs, and takes up the team's service there.
    #[test]
    fn a_worker_serving_on_top_of_a_task_the_owner_needs_goes_back_to_it() {
        let [started, opened, stolen, done] = [const { AtomicBool::new(false) }; 4];
        let is = |b: &AtomicBool| b.load(Ordering::Acquire);
        let spin = |b: &AtomicBool| while !is(b) { std::thread::yield_now(); };
        let finished = pool(2).install(|| {
            rayon::in_place_scope(|s| {
                s.spawn(|_| {
                    started.store(true, Ordering::Release);
                    spin(&opened);
                    // The owner takes the second half. Waiting for it, this
                    // worker finds the team's broadcast.
                    rayon::join(
                        || spin(&stolen),
                        || {
                            stolen.store(true, Ordering::Release);
                            std::thread::sleep(Duration::from_millis(50));
                        },
                    );
                    done.store(true, Ordering::Release);
                });
                spin(&started);
                scoped(|| {
                    opened.store(true, Ordering::Release);
                    while !is(&stolen) {
                        rayon::yield_now();
                    }
                    let start = Instant::now();
                    while !is(&done) && start.elapsed() < Duration::from_secs(10) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    is(&done)
                })
            })
        });
        assert!(finished, "the worker served for 10 s while the owner waited for it");
    }

    #[test]
    fn a_step_that_needs_every_worker_gets_them() {
        within_time("a broadcast inside a step", || {
            pool(4).install(|| scoped(|| assert_eq!(rayon::broadcast(|c| c.index()).len(), 4)));
        });
    }

    #[test]
    fn two_owners_on_one_pool_both_finish() {
        within_time("two owners", || {
            let p = pool(4);
            std::thread::scope(|s| {
                for _ in 0..2 {
                    s.spawn(|| {
                        for _ in 0..200 {
                            p.install(|| {
                                scoped(|| {
                                    use rayon::prelude::*;
                                    let sum: usize = (0..256usize).into_par_iter().with_max_len(1).sum();
                                    assert_eq!(sum, 256 * 255 / 2);
                                    each(16, |_| std::hint::spin_loop());
                                });
                            });
                        }
                    });
                }
            });
        });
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

    #[test]
    fn a_panicking_piece_reaches_the_caller_and_frees_the_pool() {
        within_time("a panicking piece", || {
            let p = pool(4);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.install(|| scoped(|| each_units(8, |_| 16, |t, range| assert!(t != 3 || range.start > 0, "piece {t}"))));
            }));
            assert!(r.is_err());
            assert_eq!(p.broadcast(|c| c.index()).len(), 4);
        });
    }
}
