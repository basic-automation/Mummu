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
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Waits for queued device work; see [`set_sync`].
static SYNC: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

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

/// Path → (inclusive nanoseconds, times entered). `BTreeMap` for a
/// deterministic report; `const`-constructible, unlike `HashMap`.
static TOTALS: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());

thread_local! {
    static STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Turn collection on or off. Serving flips this per profiled request;
/// `MUMMU_PROFILE` in the environment forces it on for every request.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

#[must_use]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Drop everything collected so far — the start of a profiled request, so
/// one flame graph describes one generation rather than a process lifetime.
pub fn reset() {
    TOTALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// Enter a scope. The returned guard records on drop; hold it for exactly
/// the region being measured, and never across an `.await` (see module docs).
#[must_use]
pub fn scope(name: impl Into<String>) -> ScopeGuard {
    if !enabled() {
        return ScopeGuard { start: None };
    }
    wait_for_device();
    STACK.with(|s| s.borrow_mut().push(name.into()));
    ScopeGuard {
        start: Some(Instant::now()),
    }
}

/// Record a span directly under `path` (semicolon-separated), bypassing the
/// thread-local stack. The async-safe escape hatch: measure with `Instant`
/// across the `.await`, then attribute it here.
pub fn record(path: &str, elapsed: Duration) {
    if !enabled() {
        return;
    }
    add_sample(path.to_string(), nanos(elapsed));
}

/// Whole nanoseconds of a span, saturating: a span past 584 years is not a
/// profile, and this must never panic from a guard's `Drop`.
fn nanos(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// Fold one span into `path`'s inclusive total and entry count. One
/// statement, so the totals lock is released before anything else runs.
fn add_sample(path: String, ns: u64) {
    TOTALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry(path)
        .and_modify(|e| {
            e.0 += ns;
            e.1 += 1;
        })
        .or_insert((ns, 1));
}

pub struct ScopeGuard {
    /// `None` when profiling was off at creation — then the guard also never
    /// pushed, so it must not pop. Enabled-state changes mid-scope are
    /// handled by trusting the guard's own record, not the global flag.
    start: Option<Instant>,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        let Some(start) = self.start else { return };
        wait_for_device();
        let elapsed = nanos(start.elapsed());
        let path = STACK.with(|s| {
            let mut stack = s.borrow_mut();
            let path = stack.join(";");
            stack.pop();
            path
        });
        add_sample(path, elapsed);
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
    let totals = TOTALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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

    /// Serialize: every test toggles the one global profiler.
    static GATE: Mutex<()> = Mutex::new(());

    fn run_isolated(f: impl FnOnce()) {
        let _g = GATE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reset();
        set_enabled(true);
        f();
        set_enabled(false);
        reset();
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
        run_isolated(|| {
            {
                let _outer = scope("outer");
                {
                    let _inner = scope("inner");
                    std::thread::sleep(Duration::from_millis(60));
                }
            }
            let folded = folded();
            let get = |needle: &str| -> Option<u64> {
                folded
                    .lines()
                    .find(|l| l.starts_with(needle))
                    .and_then(|l| l.rsplit(' ').next())
                    .and_then(|v| v.parse().ok())
            };
            let inner = get("outer;inner (").expect("inner line present");
            // Sleeps never return early; only overshoot is possible.
            assert!(inner >= 50_000, "inner slept 60ms, got {inner}µs");
            // A sub-µs outer self is dropped from the report entirely — that
            // is the ideal outcome, not an error.
            let outer = get("outer (").unwrap_or(0);
            assert!(
                outer < inner,
                "outer ({outer}µs) credited its child's time ({inner}µs) — double-counted"
            );
        });
    }

    /// Disabled must mean disabled: no entries, and — the part that broke a
    /// naive design — a guard created while off must not pop a stack it
    /// never pushed, even if profiling turns on before it drops.
    #[test]
    fn a_guard_created_while_off_never_touches_the_stack() {
        run_isolated(|| {
            set_enabled(false);
            let dead = scope("phantom");
            set_enabled(true);
            let live = scope("real");
            drop(dead); // must NOT pop "real"
            drop(live);
            // By name: the profiler is the process's, and other tests' threads
            // run code with scopes of its own meanwhile.
            let totals = TOTALS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(totals.contains_key("real"), "{totals:?}");
            assert!(!totals.keys().any(|k| k.contains("phantom")), "{totals:?}");
        });
    }

    /// `record` attributes across threads and awaits without a stack; its
    /// counts accumulate.
    #[test]
    fn record_is_stackless_and_accumulates() {
        run_isolated(|| {
            record("token;readback", Duration::from_micros(500));
            record("token;readback", Duration::from_micros(500));
            let folded = folded();
            assert!(folded.contains("token;readback (2x) 1000"), "{folded:?}");
        });
    }

    /// Repeated siblings aggregate into one line — 64 layers, one bar.
    #[test]
    fn repeated_scopes_aggregate() {
        run_isolated(|| {
            for _ in 0..64 {
                let _l = scope("layer");
                std::thread::sleep(Duration::from_micros(300));
            }
            let folded = folded();
            let line = folded
                .lines()
                .find(|l| l.starts_with("layer ("))
                .expect("layer line");
            assert!(line.contains("(64x)"), "{line}");
        });
    }
}
