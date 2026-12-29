//! A scope-based wall-time profiler that renders flame graphs.
//!
//! Exists because this codebase spent a day mis-attributing a 27B's decode
//! time: three successive "the slow part is X" claims (device round trips,
//! small-op overhead, cluster dispatch) were each falsified by measurement,
//! while ~2.2 s of every 3.9 s token stayed unexplained. Sums of stage
//! timers answer "how much"; only a call-chain profile answers "where".
//!
//! Design:
//! * [`scope`] returns an RAII guard. Guards nest via a thread-local stack,
//!   so a scope's identity is its full path from the thread's root —
//!   `forward;layer;mlp.down` — which is exactly the folded-stack format
//!   flame-graph tooling consumes.
//! * Aggregation is by path: 64 layers all fold into one `forward;layer;…`
//!   bar, which is what you want — the question is "which *stage* costs",
//!   not "which layer".
//! * [`folded`] emits **self time** per path (inclusive minus direct
//!   children), so parent bars are never wider than their children's sum
//!   and the graph does not double-count.
//! * Off by default. When disabled, [`scope`] is one atomic load and no
//!   allocation; when enabled it costs one `String` join per scope —
//!   hundreds of nanoseconds against stages measured in milliseconds.
//!
//! Two hard rules for instrumenting with this:
//! * **Never hold a guard across an `.await`.** The stack is thread-local;
//!   a work-stealing runtime may resume the future — and drop the guard —
//!   on another thread, corrupting both threads' stacks. For a timed span
//!   that must cross an await, measure with `Instant` and call [`record`],
//!   which writes the aggregate directly without touching any stack.
//! * Worker threads start their own root. Name the root scope after the
//!   worker (`ffn_worker;<device>`), and read those bars as parallel wall
//!   time beside the main thread's — the roots of a flame graph are
//!   per-thread, so their widths can legitimately sum past 100%.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Waits for queued device work; see [`set_sync`].
static SYNC: OnceLock<fn()> = OnceLock::new();

/// Make every scope boundary wait for the device (once per process).
///
/// GPU ops queue lazily, so without this a scope times the enqueue, not the
/// work; with it the bars are real wall time, at the cost of the overlap
/// the queue gives — a profiling mode, not a serving one.
pub fn set_sync(wait: fn()) {
    let _ = SYNC.set(wait);
}

fn wait_for_device() {
    if let Some(wait) = SYNC.get() {
        wait();
    }
}

/// One profiler's state: its own on/off flag and its own totals.
///
/// The process-wide profiler behind [`scope`]/[`record`]/[`folded`] is one
/// instance; tests make their own, so a test toggling its profiler neither
/// records other tests' scopes nor is recorded by them — the global flag
/// made `a_guard_created_while_off_never_touches_the_stack` flake under
/// load, seeing stacks from whatever else the suite was running.
pub struct Profiler {
    /// Distinguishes this instance's frames on the shared thread-local stack.
    id: usize,
    enabled: AtomicBool,
    /// Path → (inclusive nanoseconds, times entered). `BTreeMap` for a
    /// deterministic report; `const`-constructible, unlike `HashMap`.
    totals: Mutex<BTreeMap<String, (u64, u64)>>,
    /// Scope boundaries wait for the device. Only the process profiler:
    /// a test instance must not inherit serving's sync hook.
    sync: bool,
}

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

impl Profiler {
    /// A fresh, disabled profiler with empty totals, independent of the
    /// process-wide one and of every other instance.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), enabled: AtomicBool::new(false), totals: Mutex::new(BTreeMap::new()), sync: false })
    }

    /// Turn collection on or off for this instance only.
    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Drop everything this instance collected so far.
    pub fn reset(&self) {
        self.totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// Enter a scope on this instance; see [`scope`].
    #[must_use]
    pub fn scope(self: &Arc<Self>, name: impl Into<String>) -> ScopeGuard {
        if !self.enabled() {
            return ScopeGuard { profiler: None, start: None };
        }
        if self.sync {
            wait_for_device();
        }
        STACK.with(|s| s.borrow_mut().push((self.id, name.into())));
        ScopeGuard { profiler: Some(Arc::clone(self)), start: Some(Instant::now()) }
    }

    /// Record a span directly under `path` on this instance; see [`record`].
    pub fn record(&self, path: &str, elapsed: Duration) {
        if !self.enabled() {
            return;
        }
        self.add_sample(path.to_string(), nanos(elapsed));
    }

    /// Fold one span into `path`'s inclusive total and entry count. One
    /// statement, so the totals lock is released before anything else runs.
    fn add_sample(&self, path: String, ns: u64) {
        self.totals
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(path)
            .and_modify(|e| {
                e.0 += ns;
                e.1 += 1;
            })
            .or_insert((ns, 1));
    }

    /// This instance's profile in folded-stack form; see [`folded`].
    #[must_use]
    pub fn folded(&self) -> String {
        let totals = self.totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Sum each path's direct children so self time can be derived. A direct
        // child of `a;b` is `a;b;c` — one more segment, no deeper.
        let mut child_sum: BTreeMap<&str, u64> = BTreeMap::new();
        for (path, &(ns, _)) in totals.iter() {
            if let Some(cut) = path.rfind(';') {
                *child_sum.entry(&path[..cut]).or_insert(0) += ns;
            }
        }
        let mut out = String::new();
        for (path, &(ns, count)) in totals.iter() {
            let children = child_sum.get(path.as_str()).copied().unwrap_or(0);
            // A parent can measure marginally less than its children (clock
            // granularity); clamp rather than emit negative bars.
            let self_us = ns.saturating_sub(children) / 1_000;
            if self_us == 0 {
                continue;
            }
            // The entry count rides along as a suffix on the leaf name so the
            // rendered frame reads `mlp.down (64x)` — dispatch-count questions
            // ("is this called once or 2048 times?") answer themselves.
            out.push_str(path);
            let _ = writeln!(out, " ({count}x) {self_us}");
        }
        drop(totals);
        out
    }
}

/// The process-wide profiler the free functions delegate to.
fn global() -> &'static Arc<Profiler> {
    static GLOBAL: OnceLock<Arc<Profiler>> = OnceLock::new();
    GLOBAL.get_or_init(|| Arc::new(Profiler { id: 0, enabled: AtomicBool::new(false), totals: Mutex::new(BTreeMap::new()), sync: true }))
}

thread_local! {
    /// Frames of every profiler instance on this thread, tagged by instance
    /// id: interleaved instances nest independently, each path built from
    /// its own frames only.
    static STACK: RefCell<Vec<(usize, String)>> = const { RefCell::new(Vec::new()) };
}

/// Turn collection on or off. Serving flips this per profiled request;
/// `MUMMU_PROFILE` in the environment forces it on for every request.
pub fn set_enabled(on: bool) {
    global().set_enabled(on);
}

#[must_use]
pub fn enabled() -> bool {
    global().enabled()
}

/// Drop everything collected so far — the start of a profiled request, so
/// one flame graph describes one generation rather than a process lifetime.
pub fn reset() {
    global().reset();
}

/// Enter a scope. The returned guard records on drop; hold it for exactly
/// the region being measured, and never across an `.await` (see module docs).
#[must_use]
pub fn scope(name: impl Into<String>) -> ScopeGuard {
    global().scope(name)
}

/// Record a span directly under `path` (semicolon-separated), bypassing the
/// thread-local stack. The async-safe escape hatch: measure with `Instant`
/// across the `.await`, then attribute it here.
pub fn record(path: &str, elapsed: Duration) {
    global().record(path, elapsed);
}

/// Whole nanoseconds of a span, saturating: a span past 584 years is not a
/// profile, and this must never panic from a guard's `Drop`.
fn nanos(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

pub struct ScopeGuard {
    /// `None` when profiling was off at creation — then the guard also never
    /// pushed, so it must not pop. Enabled-state changes mid-scope are
    /// handled by trusting the guard's own record, not the global flag.
    profiler: Option<Arc<Profiler>>,
    start: Option<Instant>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        let (Some(profiler), Some(start)) = (self.profiler.take(), self.start) else { return };
        if profiler.sync {
            wait_for_device();
        }
        let elapsed = nanos(start.elapsed());
        let path = STACK.with(|s| {
            let mut stack = s.borrow_mut();
            // This instance's frames only, root first; pop its innermost.
            let path = stack.iter().filter(|(id, _)| *id == profiler.id).map(|(_, name)| name.as_str()).collect::<Vec<_>>().join(";");
            if let Some(at) = stack.iter().rposition(|(id, _)| *id == profiler.id) {
                stack.remove(at);
            }
            path
        });
        profiler.add_sample(path, elapsed);
    }
}

/// The collected profile in folded-stack form.
///
/// One `path count` line per path, where the count is **self time in
/// microseconds** — inclusive time minus the inclusive time of direct
/// children. Standard input for any flame-graph renderer, and readable
/// enough to eyeball sorted.
#[must_use]
pub fn folded() -> String {
    global().folded()
}

/// Render folded lines to a self-contained flame-graph SVG.
///
/// # Errors
///
/// When `inferno` rejects a line of `folded` (it must be `<stack> <count>`
/// with an integer count, which [`folded`] always emits but hand-fed input
/// need not) or fails to render, or when the rendered SVG is not valid
/// UTF-8 — which `inferno`'s own output never is, so that arm is only a
/// guard against a broken renderer.
#[cfg(feature = "flamegraph")]
pub fn flamegraph_svg(folded: &str) -> Result<String, String> {
    let mut opts = inferno::flamegraph::Options::default();
    opts.title = "mummu decode".to_string();
    opts.count_name = "µs".to_string();
    let mut svg = Vec::new();
    inferno::flamegraph::from_lines(&mut opts, folded.lines(), &mut svg)
        .map_err(|e| format!("flamegraph render: {e}"))?;
    String::from_utf8(svg).map_err(|e| format!("flamegraph svg not utf-8: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every test gets its own profiler: no gate, no toggling the process
    /// flag, nothing recorded from — or leaked into — the rest of the suite
    /// running beside it.
    fn own() -> Arc<Profiler> {
        let p = Profiler::new();
        p.set_enabled(true);
        p
    }

    /// Nested guards must produce nested paths, and the folded output must
    /// carry SELF time: the parent's bar shrinks by its child's share, or
    /// the flame graph double-counts every nanosecond.
    ///
    /// Asserted structurally, not by wall-clock bounds: outer does no work
    /// of its own, so a correct fold gives it (near) zero self time while a
    /// double-counting fold would credit it the child's entire sleep. The
    /// first version bounded outer at 45 ms and flaked — Windows' ~16 ms
    /// timer granularity plus parallel-test scheduling pushed a 20 ms sleep
    /// to 59 ms observed.
    #[test]
    fn nested_scopes_fold_into_self_time() {
        let p = own();
        {
            let _outer = p.scope("outer");
            {
                let _inner = p.scope("inner");
                std::thread::sleep(Duration::from_millis(60));
            }
        }
        let folded = p.folded();
        let get = |needle: &str| -> Option<u64> {
            folded.lines().find(|l| l.starts_with(needle)).and_then(|l| l.rsplit(' ').next()).and_then(|v| v.parse().ok())
        };
        let inner = get("outer;inner (").expect("inner line present");
        // Sleeps never return early; only overshoot is possible.
        assert!(inner >= 50_000, "inner slept 60ms, got {inner}µs");
        // A sub-µs outer self is dropped from the report entirely — that
        // is the ideal outcome, not an error.
        let outer = get("outer (").unwrap_or(0);
        assert!(outer < inner, "outer ({outer}µs) credited its child's time ({inner}µs) — double-counted");
    }

    /// Disabled must mean disabled: no entries, and — the part that broke a
    /// naive design — a guard created while off must not pop a stack it
    /// never pushed, even if profiling turns on before it drops.
    ///
    /// On its own profiler, so the totals asserted are exactly this test's:
    /// the global version saw other tests' stacks under load and flaked.
    #[test]
    fn a_guard_created_while_off_never_touches_the_stack() {
        let p = Profiler::new();
        let dead = p.scope("phantom");
        p.set_enabled(true);
        let live = p.scope("real");
        drop(dead); // must NOT pop "real"
        drop(live);
        let totals = p.totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(totals.keys().collect::<Vec<_>>(), ["real"], "{totals:?}");
    }

    /// Two instances interleaved on one thread nest independently: each
    /// path is built from its own frames, and neither totals see the other.
    /// This is what lets a test run beside a suite that profiles globally.
    #[test]
    fn instances_do_not_see_each_other() {
        let (a, b) = (own(), own());
        let outer_a = a.scope("a-outer");
        let outer_b = b.scope("b-outer");
        let inner_a = a.scope("a-inner");
        drop(inner_a);
        drop(outer_b);
        drop(outer_a);
        let keys = |p: &Profiler| p.totals.lock().unwrap_or_else(std::sync::PoisonError::into_inner).keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&a), ["a-outer", "a-outer;a-inner"]);
        assert_eq!(keys(&b), ["b-outer"]);
    }

    /// `record` attributes across threads and awaits without a stack; its
    /// counts accumulate.
    #[test]
    fn record_is_stackless_and_accumulates() {
        let p = own();
        p.record("token;readback", Duration::from_micros(500));
        p.record("token;readback", Duration::from_micros(500));
        let folded = p.folded();
        assert!(folded.contains("token;readback (2x) 1000"), "{folded:?}");
    }

    /// Repeated siblings aggregate into one line — 64 layers, one bar.
    #[test]
    fn repeated_scopes_aggregate() {
        let p = own();
        for _ in 0..64 {
            let _l = p.scope("layer");
            std::thread::sleep(Duration::from_micros(300));
        }
        let folded = p.folded();
        let line = folded.lines().find(|l| l.starts_with("layer (")).expect("layer line");
        assert!(line.contains("(64x)"), "{line}");
    }
}
