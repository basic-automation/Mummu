//! Which of several equal ways to launch a kernel is fastest for a shape:
//! raced once per machine, never while somebody waits if that can be helped.
//!
//! A race compiles and times one to two dozen variants, and a model's first
//! answer meets some twenty shapes: 15 to 25 s on an RTX 4070 Ti SUPER when
//! each raced where it was first launched (2026-12-22). So:
//!
//! - a pick is persisted per machine, device and shape ([`crate::persist`]);
//! - a process with idle time to race in says so ([`race_later`]). A shape
//!   without a pick then launches on the caller's default and is noted, and
//!   [`settle`] races what was noted, on buffers of its own;
//! - any other process races at first use.
//!
//! Kernels keep their variants, and how each is launched, to themselves; this
//! module only knows a shape's numbers and a variant's ([`Config`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

/// One way to launch a kernel, in the kernel's own terms.
pub type Config = [u32; 3];

/// What a kernel's timing depends on.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    /// The kernel and its version: a new one races again.
    pub kernel: &'static str,
    pub device: String,
    pub dims: [usize; 8],
}

impl Shape {
    fn key(&self) -> String {
        let dims: Vec<String> = self.dims.iter().map(ToString::to_string).collect();
        format!("launch-{}-{}-{}-{}", self.kernel, crate::persist::machine_fingerprint(), self.device, dims.join("x"))
    }
}

/// A race: the winner and its milliseconds, `None` when it gave way (its
/// [`Timer`] says so) or when what it was to time is gone.
pub type Race = Box<dyn Fn(&Timer<'_>) -> Option<(Config, f64)> + Send>;

/// A race noted for later, and the device bytes its own buffers take.
pub struct Later {
    pub race: Race,
    pub bytes: u64,
    /// It may hold the device for seconds between two looks at who wants it:
    /// one of its variants is an operation whose own kernels are compiled and
    /// tuned the first time it runs.
    pub long: bool,
}

struct Noted {
    shape: Shape,
    default: Config,
    later: Later,
}

/// One entry in the unified kernel race table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaceRecord {
    /// Winning (or hardware-prior) launch configuration.
    pub config: Config,
    /// Measured latency in milliseconds (`None` for persisted/prior entries).
    pub latency_ms: Option<f64>,
    /// `true` when empirically raced or loaded from persisted race results;
    /// `false` when synthesized from hardware priors.
    pub measured: bool,
    /// Monotonic table generation when this entry was recorded.
    pub generation: u64,
}

/// Thread-safe unified kernel race table backed by `RwLock<HashMap<Shape, RaceRecord>>`.
///
/// Collapses all per-site race caches behind one read-mostly table with
/// deterministic hardware-prior fallbacks and atomic stale-cache invalidation.
pub struct RaceTable {
    entries: RwLock<HashMap<Shape, RaceRecord>>,
    generation: AtomicU64,
}

impl Default for RaceTable {
    fn default() -> Self {
        Self { entries: RwLock::new(HashMap::new()), generation: AtomicU64::new(1) }
    }
}

impl RaceTable {
    /// Deterministic hardware prior for any legacy or v2 kernel [`Shape`],
    /// used when a site has not yet been raced.
    #[must_use]
    pub fn prior_for_shape(shape: &Shape) -> Config {
        let gpu = {
            let d = shape.device.to_ascii_lowercase();
            d.contains("cuda") || d.contains("vulkan") || d.contains("wgpu") || d.contains("metal") || d.contains("rocm")
        };
        if shape.kernel.starts_with("attention-") || shape.kernel.starts_with("host-attention-") {
            if gpu { [4, 32, 1] } else { [1, 64, 0] }
        } else if shape.kernel.starts_with("gdn-") {
            if gpu { [1, 4, 0] } else { [1, 1, 0] }
        } else if shape.kernel.starts_with("kq-tiles-") || shape.kernel.starts_with("kq-swiglu-") {
            if gpu { [4, 4, 1] } else { [32, 8, 0] }
        } else if shape.kernel.starts_with("kq-gemv-") || shape.kernel.starts_with("packed-gemv-") {
            if gpu { [4, 2, 0] } else { [16, 4, 0] }
        } else if gpu {
            [4, 2, 0]
        } else {
            [1, 0, 0]
        }
    }

    /// Fast read-only lookup for a recorded winner.
    #[must_use]
    pub fn get(&self, shape: &Shape) -> Option<RaceRecord> {
        self.entries
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(shape)
            .copied()
    }

    /// Look up the recorded winner for `shape`, or synthesize its hardware prior.
    #[must_use]
    pub fn get_or_prior(&self, shape: &Shape) -> RaceRecord {
        if let Some(rec) = self.get(shape) {
            return rec;
        }
        RaceRecord {
            config: Self::prior_for_shape(shape),
            latency_ms: None,
            measured: false,
            generation: self.generation(),
        }
    }

    /// Insert or update a measured race winner in the unified table.
    pub fn record(&self, shape: Shape, config: Config, latency_ms: Option<f64>) -> RaceRecord {
        let rec = RaceRecord {
            config,
            latency_ms,
            measured: true,
            generation: self.generation(),
        };
        self.entries
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(shape, rec);
        rec
    }

    /// Clear all cached entries and bump the generation counter (stale-cache recovery).
    pub fn invalidate_all(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.entries
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Snapshot all measured entries as `(persisted_key, formatted_config)`.
    #[must_use]
    pub fn measured_entries(&self) -> Vec<(String, String)> {
        self.entries
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|(_, r)| r.measured)
            .map(|(s, r)| (s.key(), format!("{} {} {}", r.config[0], r.config[1], r.config[2])))
            .collect()
    }

    /// Current generation counter.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

#[derive(Default)]
struct State {
    /// Raced for the first time since it was asked last, over a default that
    /// was launched and lost.
    changed: bool,
    noted: VecDeque<Noted>,
    /// Defaults handed out, until the shape's race is run.
    defaults: HashMap<Shape, Config>,
    /// What a race that gave way had timed: a variant's first runs as one,
    /// then its run of each later round.
    times: HashMap<Shape, Vec<(Config, Vec<f64>)>>,
}

type Stop = fn() -> bool;

/// The picks of a process, routed through the unified [`RaceTable`].
#[derive(Default)]
pub struct Launches {
    later: AtomicBool,
    /// Set while [`Self::settle`] runs: racing is allowed, until this says to
    /// stop.
    settling: Mutex<Option<Stop>>,
    /// Unified read-mostly kernel race table.
    table: RaceTable,
    state: Mutex<State>,
}

/// Times one shape's variants, and says when to give way.
pub struct Timer<'a> {
    of: &'a Launches,
    shape: &'a Shape,
    gave_way: std::cell::Cell<bool>,
}

impl<'a> Timer<'a> {
    fn new(of: &'a Launches, shape: &'a Shape) -> Self {
        Self { of, shape, gave_way: std::cell::Cell::new(false) }
    }

    /// Milliseconds a run of `config` takes: warmed, then the best of three
    /// batches of `reps` runs (one stall must not lose a race). `None`:
    /// somebody wants the device, give way; what was timed is kept.
    pub fn time(&self, config: Config, reps: u32, run: &dyn Fn(), sync: &dyn Fn()) -> Option<f64> {
        let warm = || {
            run();
            sync();
        };
        self.three(config, &warm, &|| Some(Self::once(reps, run, sync)), least).map(|ms| ms[0])
    }

    /// Does somebody want the device? Then the race ends, with what it has.
    fn give_way(&self) -> bool {
        let stop = self.of.stopped();
        self.gave_way.set(self.gave_way.get() || stop);
        stop
    }

    /// What `of` makes of three batches, `once` each, after `warm`; then the
    /// later rounds' times a race that gave way got to.
    fn three(&self, config: Config, warm: &dyn Fn(), once: &dyn Fn() -> Option<f64>, of: fn(&[f64]) -> f64) -> Option<Vec<f64>> {
        if let Some(t) = self.of.state().times.get(self.shape).and_then(|t| t.iter().find(|(c, _)| *c == config)) {
            return Some(t.1.clone());
        }
        if self.give_way() {
            return None;
        }
        warm();
        let mut three = [0.0; 3];
        for ms in &mut three {
            if self.give_way() {
                return None;
            }
            *ms = once()?;
        }
        let ms = vec![of(&three)];
        self.of.state().times.entry(self.shape.clone()).or_default().push((config, ms.clone()));
        Some(ms)
    }

    /// One more run of a variant [`Self::three`] timed.
    fn again(&self, config: Config, ms: f64) {
        if let Some(t) = self.of.state().times.get_mut(self.shape).and_then(|t| t.iter_mut().find(|(c, _)| *c == config)) {
            t.1.push(ms);
        }
    }

    /// Milliseconds a run takes in one batch of `reps`.
    fn once(reps: u32, run: &dyn Fn(), sync: &dyn Fn()) -> f64 {
        let t = std::time::Instant::now();
        (0..reps).for_each(|_| run());
        sync();
        t.elapsed().as_secs_f64() * 1e3 / f64::from(reps)
    }

    /// The fastest of `configs` ([`Self::time`]). Those close to it run again
    /// in turns, [`Self::ROUNDS`] times: a pick is kept for good, and one
    /// variant's three runs fall together into whatever else the device does
    /// just then. (`OLMoE`'s expert weights lost their fastest arms that way
    /// for as long as the cache lived: 40% of a 128-token prompt's speed.)
    pub fn fastest(&self, configs: impl IntoIterator<Item = Config>, reps: u32, run: &dyn Fn(Config), sync: &dyn Fn()) -> Option<(Config, f64)> {
        let warm = |c| {
            run(c);
            sync();
        };
        self.fastest_by(configs, &warm, &|c| Some(Self::once(reps, &|| run(c), sync)), least)
    }

    /// [`Self::fastest`] for launches that mostly run from a recorded step,
    /// by what they take on the device alone. Submitting one costs the host
    /// more than a small kernel runs for, so timed as they are submitted
    /// all variants of it look alike, and one launch more costs what it
    /// does not in a recording. Here they queue behind a kernel that keeps
    /// the device busy until the last of them is submitted. What is left
    /// after that kernel's own time errs both ways: the median counts.
    pub(crate) fn fastest_queued<R: burn_cubecl::CubeRuntime>(
        &self,
        client: &cubecl::prelude::ComputeClient<R>,
        configs: impl IntoIterator<Item = Config>,
        run: &dyn Fn(Config),
    ) -> Option<(Config, f64)> {
        let plug = queue::Plug::new(client);
        let warm = |c| {
            run(c);
            plug.sync();
        };
        self.fastest_by(configs, &warm, &|c| plug.once(&|| run(c), &|| self.give_way()), median)
    }

    fn fastest_by(&self, configs: impl IntoIterator<Item = Config>, warm: &dyn Fn(Config), once: &dyn Fn(Config) -> Option<f64>, of: fn(&[f64]) -> f64) -> Option<(Config, f64)> {
        let mut times = Vec::new();
        for c in configs {
            times.push((c, self.three(c, &|| warm(c), &|| once(c), of)?));
        }
        let best = |t: &[(Config, Vec<f64>)]| t.iter().map(|(c, ms)| (*c, of(ms))).reduce(|a, b| if b.1 < a.1 { b } else { a });
        // Something else on the device can make a difference of two timings
        // ([`queue::Plug::once`]) come out at nothing or below: then nothing is
        // known yet about any of them, and all run again.
        let close = Some(best(&times)?.1).filter(|ms| *ms > 0.0).map_or(f64::INFINITY, |ms| ms * Self::CLOSE);
        times.retain(|t| of(&t.1) <= close);
        if times.len() > 1 {
            for round in 1..=Self::ROUNDS {
                // Those a race that gave way had already run are kept, or one
                // longer than its caller's patience would never end.
                for (c, ms) in times.iter_mut().filter(|t| t.1.len() <= round) {
                    if self.give_way() {
                        return None;
                    }
                    let t = once(*c)?;
                    self.again(*c, t);
                    ms.push(t);
                }
            }
        }
        best(&times)
    }

    /// Variants up to this many times slower than the fastest are timed again.
    const CLOSE: f64 = 2.0;
    const ROUNDS: usize = 8;
}

fn least(ms: &[f64]) -> f64 {
    ms.iter().copied().fold(f64::INFINITY, f64::min)
}

fn median(ms: &[f64]) -> f64 {
    let mut ms = ms.to_vec();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

/// What holds a device while a batch is submitted.
pub(crate) mod queue {
    use cubecl::prelude::*;
    use std::cell::Cell;

    /// One unit busy for `steps` multiplications, each on the last's result.
    #[cube(launch)]
    fn busy_kernel(out: &mut [f32], steps: u32) {
        let mut v = out[0];
        for _ in 0..steps {
            v = v * 0.5f32 + 1.0f32;
        }
        out[0] = v;
    }

    pub(crate) struct Plug<R: Runtime> {
        client: ComputeClient<R>,
        out: cubecl::server::Handle,
        steps: Cell<u32>,
        /// Runs in a batch.
        reps: Cell<u32>,
    }

    impl<R: Runtime> Plug<R> {
        const MOST: u32 = 1 << 24;
        const MOST_REPS: u32 = 1 << 12;

        pub(crate) fn new(client: &ComputeClient<R>) -> Self {
            let out = client.create_from_slice(f32::as_bytes(&[1.0]));
            Self { client: client.clone(), out, steps: Cell::new(1 << 15), reps: Cell::new(1) }
        }

        pub(crate) fn sync(&self) {
            let _ = cubecl::future::block_on(self.client.sync());
        }

        /// Milliseconds the kernel takes with `runs` of `run` behind it, and
        /// those until the last of them was submitted.
        fn behind(&self, runs: u32, run: &dyn Fn()) -> (f64, f64) {
            let t = std::time::Instant::now();
            // SAFETY: one float, as created.
            let out = unsafe { BufferArg::from_raw_parts(self.out.clone(), 1) };
            busy_kernel::launch::<R>(&self.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(1), out, self.steps.get());
            (0..runs).for_each(|_| run());
            // Submitting goes on another thread; this waits for it.
            let _ = self.client.flush();
            let submitted = t.elapsed().as_secs_f64() * 1e3;
            self.sync();
            (t.elapsed().as_secs_f64() * 1e3, submitted)
        }

        /// Milliseconds one run takes on the device. Both timings are made
        /// here, one right after the other: a card changes its clocks.
        /// `None`: `stop` said so before it had one.
        pub(crate) fn once(&self, run: &dyn Fn(), stop: &dyn Fn() -> bool) -> Option<f64> {
            let mut before = Next::Done;
            loop {
                let (steps, reps) = (self.steps.get(), self.reps.get());
                self.sync();
                let alone = self.behind(0, run).0;
                let (all, submitted) = self.behind(reps, run);
                let runs = all - alone;
                let next = next(alone, submitted, runs);
                match next {
                    // A stall looks the same once: only what a second timing
                    // confirms makes this and every later one longer.
                    _ if next != Next::Done && next != before => before = next,
                    Next::Longer if steps < Self::MOST => {
                        self.steps.set(steps * 2);
                        before = Next::Done;
                    }
                    Next::More if reps < Self::MOST_REPS => {
                        self.reps.set(reps * 2);
                        before = Next::Done;
                    }
                    _ => return Some(runs / f64::from(reps)),
                }
                if stop() {
                    return None;
                }
            }
        }
    }

    /// What a timing asks for.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Next {
        Done,
        /// The device ran dry before the last run came.
        Longer,
        /// Too short to be told from the noise.
        More,
    }

    /// Runs that take this many milliseconds are told from the noise
    /// whatever the kernel before them takes. Without it, runs that take
    /// less than half as long to run as to submit never end: more of them
    /// need a longer kernel, and that needs more of them.
    const ENOUGH: f64 = 1.0;
    /// A kernel or a batch of this many milliseconds gets no longer: what is
    /// still lost in the noise then, the later rounds' median has to find.
    const LONGEST: f64 = 20.0;

    pub(super) fn next(alone: f64, submitted: f64, runs: f64) -> Next {
        if alone.max(submitted) >= LONGEST {
            Next::Done
        } else if submitted >= alone {
            Next::Longer
        } else if runs < (alone / 2.0).min(ENOUGH) {
            Next::More
        } else {
            Next::Done
        }
    }
}

/// What [`settle`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settled {
    /// Races finished.
    pub raced: usize,
    /// A pick now differs from the default that was launched: what was
    /// recorded over it is behind.
    pub changed: bool,
    /// Every shape that may be raced now is.
    pub done: bool,
}

impl Launches {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settling(&self) -> MutexGuard<'_, Option<Stop>> {
        self.settling.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stopped(&self) -> bool {
        let stop = *self.settling();
        stop.is_some_and(|s| s())
    }

    /// The pick for `shape`, if this machine has raced it.
    fn known(&self, shape: &Shape) -> Option<Config> {
        if let Some(rec) = self.table.get(shape) {
            return Some(rec.config);
        }
        if self.state().defaults.contains_key(shape) {
            return None;
        }
        let v = crate::persist::read(&shape.key())?;
        let v: Vec<u32> = v.split_whitespace().map_while(|n| n.parse().ok()).collect();
        let c = Config::try_from(v).ok()?;
        self.table.record(shape.clone(), c, None);
        Some(c)
    }

    fn record(&self, shape: &Shape, c: Config, latency_ms: Option<f64>) {
        crate::persist::write(&shape.key(), &format!("{} {} {}", c[0], c[1], c[2]));
        self.table.record(shape.clone(), c, latency_ms);
        let mut s = self.state();
        s.times.remove(shape);
        s.changed |= s.defaults.remove(shape).is_some_and(|d| d != c);
    }

    fn pick(&self, shape: &Shape, default: impl FnOnce() -> Config, now: &dyn Fn(&Timer<'_>) -> Option<(Config, f64)>, later: impl FnOnce() -> Later) -> (Config, bool) {
        if let Some(c) = self.known(shape) {
            return (c, true);
        }
        let wait = self.later.load(Ordering::Relaxed);
        if !wait || self.settling().is_some() {
            if let Some((c, ms)) = now(&Timer::new(self, shape)) {
                self.record(shape, c, Some(ms));
                return (c, true);
            }
        }
        if let Some(&d) = self.state().defaults.get(shape) {
            return (d, false);
        }
        let default = default();
        if wait {
            let later = later();
            let mut s = self.state();
            if s.defaults.insert(shape.clone(), default).is_none() {
                s.noted.push_back(Noted { shape: shape.clone(), default, later });
            }
        }
        (default, false)
    }

    /// Unified race-site helper that eliminates per-site default/now/later
    /// boilerplate by deriving the fallback from [`RaceTable::prior_for_shape`].
    fn pick_unified(&self, shape: &Shape, now: &dyn Fn(&Timer<'_>) -> Option<(Config, f64)>, later: impl FnOnce() -> Later) -> (Config, bool) {
        self.pick(shape, || RaceTable::prior_for_shape(shape), now, later)
    }

    /// Invalidate all in-memory race entries and pending timings (stale-cache recovery).
    fn invalidate_all(&self) {
        self.table.invalidate_all();
        let mut s = self.state();
        s.times.clear();
        s.defaults.clear();
        s.noted.clear();
        s.changed = false;
    }

    fn settle(&self, room: u64, quiet: bool, stop: Stop) -> Settled {
        struct Off<'a>(&'a Launches);
        impl Drop for Off<'_> {
            fn drop(&mut self) {
                *self.0.settling() = None;
            }
        }
        *self.settling() = Some(stop);
        let _off = Off(self);
        let (mut raced, mut kept, mut done) = (0, Vec::new(), true);
        loop {
            if stop() {
                done &= self.state().noted.is_empty();
                break;
            }
            let Some(n) = self.state().noted.pop_front() else { break };
            if self.known(&n.shape).is_some() {
                continue;
            }
            if n.later.bytes > room || n.later.long && !quiet {
                kept.push(n);
                continue;
            }
            // Dropped if it panics: a race that fails is not tried again.
            let timer = Timer::new(self, &n.shape);
            match (n.later.race)(&timer) {
                Some((c, ms)) => {
                    self.record(&n.shape, c, Some(ms));
                    raced += 1;
                }
                None if timer.gave_way.get() => {
                    kept.push(n);
                    done = false;
                    break;
                }
                None => {
                    self.state().defaults.remove(&n.shape);
                }
            }
        }
        let mut s = self.state();
        while let Some(n) = kept.pop() {
            s.noted.push_front(n);
        }
        Settled { raced, changed: std::mem::take(&mut s.changed), done }
    }

    fn forget(&self) {
        let noted = {
            let mut s = self.state();
            let noted = std::mem::take(&mut s.noted);
            for n in &noted {
                debug_assert_eq!(s.defaults.get(&n.shape), Some(&n.default));
                s.defaults.remove(&n.shape);
            }
            noted
        };
        drop(noted);
    }
}

fn process() -> &'static Launches {
    static P: OnceLock<Launches> = OnceLock::new();
    P.get_or_init(Launches::default)
}

/// Shapes without a pick wait for [`settle`] from here on: for a process that
/// calls it whenever nothing wants the device.
pub fn race_later(on: bool) {
    process().later.store(on, Ordering::Relaxed);
}

/// How `shape` launches, and whether that is its pick for good. Without one:
/// raced here (`now`, on the caller's buffers), or `default` while the race
/// waits ([`race_later`]) as `later` says to run it.
pub fn pick(shape: &Shape, default: impl FnOnce() -> Config, now: &dyn Fn(&Timer<'_>) -> Option<(Config, f64)>, later: impl FnOnce() -> Later) -> (Config, bool) {
    process().pick(shape, default, now, later)
}

/// The pick for `shape`, raced here if need be, whether or not races wait
/// ([`race_later`]): for a caller that is itself timing what the pick does.
/// `None`: the race gave way or had nothing to time.
pub fn pick_now(shape: &Shape, race: &dyn Fn(&Timer<'_>) -> Option<(Config, f64)>) -> Option<Config> {
    let p = process();
    p.known(shape).or_else(|| {
        let (c, ms) = race(&Timer::new(p, shape))?;
        p.record(shape, c, Some(ms));
        Some(c)
    })
}

/// Unified race-site entry point using the table's hardware prior as the
/// immediate fallback when `race_later(true)` is active.
pub fn pick_unified(shape: &Shape, now: &dyn Fn(&Timer<'_>) -> Option<(Config, f64)>, later: impl FnOnce() -> Later) -> (Config, bool) {
    process().pick_unified(shape, now, later)
}

/// Look up the recorded winner for `shape` or its hardware prior without racing.
#[must_use]
pub fn pick_or_prior(shape: &Shape) -> RaceRecord {
    let p = process();
    if let Some(c) = p.known(shape) {
        return p.table.get(shape).unwrap_or(RaceRecord {
            config: c,
            latency_ms: None,
            measured: true,
            generation: p.table.generation(),
        });
    }
    p.table.get_or_prior(shape)
}

/// Record a race winner directly into the unified race table and persist it.
pub fn record_winner(shape: &Shape, config: Config, latency_ms: f64) {
    process().record(shape, config, Some(latency_ms));
}

/// Invalidate all in-memory kernel picks (for stale-cache recovery) and bump
/// the table generation counter.
pub fn invalidate_all() {
    process().invalidate_all();
}

/// Current generation counter of the unified race table.
#[must_use]
pub fn generation() -> u64 {
    process().table.generation()
}

/// The picks this process has used or raced, by the key they are saved under.
pub(crate) fn picks() -> Vec<(String, String)> {
    process().table.measured_entries()
}

/// This machine's pick for `shape`, when it has one.
pub fn known(shape: &Shape) -> Option<Config> {
    process().known(shape)
}

/// Race the shapes noted so far, those whose buffers fit in `room` bytes; the
/// ones that cannot give way for seconds ([`Later::long`]) only when it is
/// `quiet`: nobody has wanted the device for a while.
/// `stop` is asked between two variants; the race it ends goes on from there
/// the next time. Call it where the model's own work runs
/// ([`crate::home`]), with nothing else running.
pub fn settle(room: u64, quiet: bool, stop: fn() -> bool) -> Settled {
    process().settle(room, quiet, stop)
}

/// Shapes are waiting for [`settle`].
#[must_use]
pub fn waiting() -> bool {
    !process().state().noted.is_empty()
}

/// A waiting shape's race cannot give way for seconds ([`Later::long`]), so
/// [`settle`] runs it only when quiet.
#[must_use]
pub fn waiting_long() -> bool {
    process().state().noted.iter().any(|n| n.later.long)
}

/// Drop the races that wait, with whatever they hold: their model is gone.
/// The shapes are noted again when they are launched again.
pub fn forget() {
    process().forget();
}

/// A buffer like another one, made when a race needs it: a waiting race holds
/// no weight on the device.
#[derive(Clone)]
pub(crate) struct Like<R: burn_cubecl::CubeRuntime> {
    client: cubecl::prelude::ComputeClient<R>,
    device: R::Device,
    meta: cubecl::zspace::metadata::Metadata,
    dtype: burn::tensor::DType,
}

impl<R: burn_cubecl::CubeRuntime> Like<R> {
    pub(crate) fn new(t: &burn_cubecl::tensor::CubeTensor<R>) -> Self {
        Self { client: t.client.clone(), device: t.device.clone(), meta: (*t.meta).clone(), dtype: t.dtype }
    }

    pub(crate) fn bytes(&self) -> u64 {
        let last: usize = self.meta.shape().iter().zip(self.meta.strides().iter()).map(|(&n, &s)| n.saturating_sub(1) * s).sum();
        ((last + 1) * self.dtype.size()) as u64
    }

    /// The first `rows` rows of a matrix like `t`.
    pub(crate) fn rows(t: &burn_cubecl::tensor::CubeTensor<R>, rows: usize) -> Self {
        let mut it = Self::new(t);
        let shape = [rows, it.meta.shape()[1]];
        let strides = [it.meta.strides()[0], it.meta.strides()[1]];
        it.meta = cubecl::zspace::metadata::Metadata::new(shape, strides);
        it
    }

    /// Unwritten: no kernel raced here takes longer for one number than for
    /// another.
    pub(crate) fn make(&self) -> burn_cubecl::tensor::CubeTensor<R> {
        let handle = self.client.empty(self.bytes() as usize);
        burn_cubecl::tensor::CubeTensor::new(self.client.clone(), handle, self.meta.clone(), self.device.clone(), self.dtype)
    }
}

/// Weights for a race to read as a model's step reads them: from the device's
/// memory. A race launches a kernel hundreds of times over; on the same few
/// megabytes each time it reads the device's cache instead (an RTX 4070 Ti
/// SUPER: 2300 GB/s against 590), and the launch that is best there was up to
/// 11% slower in a step than the best one. So every run reads the next stretch
/// of [`Self::BYTES`].
pub(crate) struct Cold<R: burn_cubecl::CubeRuntime> {
    like: Vec<Like<R>>,
    all: std::cell::OnceCell<cubecl::server::Handle>,
    at: std::cell::Cell<u64>,
}

impl<R: burn_cubecl::CubeRuntime> Cold<R> {
    /// More than twice the largest cache of a card to date.
    pub(crate) const BYTES: u64 = 128 << 20;
    /// Strides between weights a card may ask for.
    const ALIGN: u64 = 256;

    fn stride(like: &[Like<R>]) -> u64 {
        like.iter().map(|l| l.bytes().next_multiple_of(Self::ALIGN)).sum()
    }

    /// `None` for weights that push themselves out of a cache already.
    pub(crate) fn new(like: Vec<Like<R>>) -> Option<Self> {
        (!like.is_empty() && Self::stride(&like) * 2 <= Self::BYTES).then(|| Self { like, all: std::cell::OnceCell::new(), at: std::cell::Cell::new(0) })
    }

    /// The weights of the next run. Unwritten, like [`Like::make`]'s.
    pub(crate) fn next(&self) -> Vec<burn_cubecl::tensor::CubeTensor<R>> {
        let all = self.all.get_or_init(|| self.like[0].client.empty(Self::BYTES as usize));
        let mut at = self.at.get();
        if at + Self::stride(&self.like) > Self::BYTES {
            at = 0;
        }
        let made = self.like.iter().map(|l| {
            let handle = all.clone().offset_start(at);
            at += l.bytes().next_multiple_of(Self::ALIGN);
            burn_cubecl::tensor::CubeTensor::new(l.client.clone(), handle, l.meta.clone(), l.device.clone(), l.dtype)
        });
        let made = made.collect();
        self.at.set(at);
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    fn shape(kernel: &'static str) -> Shape {
        Shape { kernel, device: "toy".into(), dims: [1; 8] }
    }

    /// Runs that submit in four times what they take to run: the kernel
    /// before them and their number settle, at a few milliseconds.
    #[test]
    fn runs_slower_to_submit_than_to_run_are_timed_in_milliseconds() {
        use queue::Next;
        let (mut alone, mut reps) = (0.13, 1.0);
        for _ in 0..40 {
            match queue::next(alone, reps * 0.16, reps * 0.04) {
                Next::Longer => alone *= 2.0,
                Next::More => reps *= 2.0,
                Next::Done => break,
            }
        }
        assert_eq!(queue::next(alone, reps * 0.16, reps * 0.04), Next::Done);
        assert!(alone < 10.0 && reps < 64.0, "{alone} ms, {reps} runs");
        // Whatever the noise says, neither grows past a few times the longest.
        let (mut alone, mut reps) = (0.13, 1.0);
        while queue::next(alone, reps * 0.16, -1.0) != Next::Done {
            if reps * 0.16 >= alone { alone *= 2.0 } else { reps *= 2.0 }
        }
        assert!(alone < 50.0 && reps < 512.0, "{alone} ms, {reps} runs");
    }

    const CONFIGS: [Config; 3] = [[1, 0, 0], [2, 0, 0], [3, 0, 0]];

    /// A race whose second variant wins, counting the variants it timed.
    fn race(timed: Arc<AtomicUsize>) -> impl Fn(&Timer<'_>) -> Option<(Config, f64)> + Send + 'static {
        move |t| {
            t.fastest(
                CONFIGS,
                1,
                &|c| {
                    timed.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(if c[0] == 2 { 1 } else { 12 }));
                },
                &|| (),
            )
        }
    }

    fn ask(l: &Launches, s: &Shape, timed: &Arc<AtomicUsize>) -> (Config, bool) {
        l.pick(s, || [3, 0, 0], &race(Arc::clone(timed)), || Later { race: Box::new(race(Arc::clone(timed))), bytes: 10, long: false })
    }

    #[test]
    fn a_race_runs_at_first_use_and_once_per_machine() {
        let (s, timed) = (shape("toy-now"), Arc::default());
        assert_eq!(ask(&Launches::default(), &s, &timed), ([2, 0, 0], true));
        assert_eq!(timed.load(Ordering::Relaxed), 12);
        // Another process: the pick is read back.
        assert_eq!(ask(&Launches::default(), &s, &timed), ([2, 0, 0], true));
        assert_eq!(timed.load(Ordering::Relaxed), 12);
    }

    /// Something else has the device through all of a variant's first runs.
    #[test]
    fn a_stall_over_one_variants_runs_does_not_decide() {
        let (l, s, runs) = (Launches::default(), shape("toy-stalled"), Cell::new(0));
        let run = |c: Config| {
            let stalled = runs.replace(runs.get() + 1) < 4;
            std::thread::sleep(std::time::Duration::from_millis(match c[0] {
                1 if stalled => 9,
                1 => 2,
                _ => 6,
            }));
        };
        let best = Timer::new(&l, &s).fastest([[1, 0, 0], [2, 0, 0]], 1, &run, &|| ());
        assert_eq!(best.map(|b| b.0), Some([1, 0, 0]));
    }

    #[test]
    fn a_process_with_idle_time_answers_first_and_races_then() {
        let (l, s, timed) = (Launches::default(), shape("toy-later"), Arc::default());
        l.later.store(true, Ordering::Relaxed);
        for _ in 0..3 {
            assert_eq!(ask(&l, &s, &timed), ([3, 0, 0], false), "the default, at once");
        }
        assert_eq!((timed.load(Ordering::Relaxed), l.state().noted.len()), (0, 1), "noted once, not raced");
        // No room for its buffers: it waits, and holds up nothing.
        assert_eq!(l.settle(9, true, || false), Settled { raced: 0, changed: false, done: true });
        assert_eq!(l.settle(10, true, || false), Settled { raced: 1, changed: true, done: true });
        assert_eq!(ask(&l, &s, &timed), ([2, 0, 0], true));
        assert_eq!(l.settle(10, true, || false), Settled { raced: 0, changed: false, done: true });
        assert_eq!(timed.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn a_race_that_cannot_give_way_waits_for_a_quiet_moment() {
        let (l, s, timed) = (Launches::default(), shape("toy-long"), Arc::default());
        l.later.store(true, Ordering::Relaxed);
        l.pick(&s, || [3, 0, 0], &|_| None, || Later { race: Box::new(race(Arc::clone(&timed))), bytes: 0, long: true });
        assert_eq!(l.settle(10, false, || false), Settled { raced: 0, changed: false, done: true });
        assert_eq!(timed.load(Ordering::Relaxed), 0);
        assert_eq!(l.settle(10, true, || false), Settled { raced: 1, changed: true, done: true });
    }

    thread_local! {
        static LEFT: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn a_race_gives_way_between_two_variants_and_goes_on_from_there() {
        fn stop() -> bool {
            LEFT.set(LEFT.get().saturating_sub(1));
            LEFT.get() == 0
        }
        let (l, s, timed) = (Launches::default(), shape("toy-stop"), Arc::default());
        l.later.store(true, Ordering::Relaxed);
        ask(&l, &s, &timed);
        // Asked once before the race, before each variant and each of its runs.
        LEFT.set(10);
        assert_eq!(l.settle(10, true, stop), Settled { raced: 0, changed: false, done: false });
        assert_eq!(timed.load(Ordering::Relaxed), 8, "two of three variants");
        assert_eq!(ask(&l, &s, &timed), ([3, 0, 0], false), "still the default");
        assert_eq!(l.settle(10, true, || false), Settled { raced: 1, changed: true, done: true });
        assert_eq!(timed.load(Ordering::Relaxed), 12, "the third, and no variant twice");
    }

    /// Something else on the device makes a difference of two timings come out
    /// below nothing: the race still ends with a pick, by its later rounds.
    #[test]
    fn timings_below_nothing_do_not_lose_the_race() {
        let (l, s, runs) = (Launches::default(), shape("toy-negative"), Cell::new(0));
        let once = |c: Config| {
            let noisy = runs.replace(runs.get() + 1) < 9;
            let ms = [3.0, 1.0, 2.0][c[0] as usize - 1];
            Some(if noisy { ms - 5.0 } else { ms })
        };
        let best = Timer::new(&l, &s).fastest_by(CONFIGS, &|_| (), &once, median);
        assert_eq!(best, Some(([2, 0, 0], 1.0)));
        // However noisy it stays.
        let s = shape("toy-negative-always");
        let best = Timer::new(&l, &s).fastest_by(CONFIGS, &|_| (), &|c| Some(-f64::from(c[0])), median);
        assert_eq!(best, Some(([3, 0, 0], -3.0)));
    }

    /// However short each look is at a race, it ends, and no run is lost.
    #[test]
    fn a_race_longer_than_every_slice_ends() {
        fn stop() -> bool {
            LEFT.set(LEFT.get().saturating_sub(1));
            LEFT.get() == 0
        }
        let (l, s, timed) = (Launches::default(), shape("toy-slices"), Arc::new(AtomicUsize::new(0)));
        l.later.store(true, Ordering::Relaxed);
        let count = Arc::clone(&timed);
        // All three are close: every one runs in every round.
        let race = move |t: &Timer<'_>| {
            t.fastest(CONFIGS, 1, &|c| {
                count.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(u64::from(10 + c[0].abs_diff(2))));
            }, &|| ())
        };
        l.pick(&s, || [3, 0, 0], &|_| None, || Later { race: Box::new(race), bytes: 0, long: false });
        let mut slices = 0;
        loop {
            slices += 1;
            assert!(slices < 40, "it never ends");
            // Room for a variant's first runs, or for seven of the rounds'.
            LEFT.set(8);
            let was = timed.load(Ordering::Relaxed);
            let s = l.settle(10, true, stop);
            if s.done {
                assert_eq!(s.raced, 1);
                break;
            }
            assert!(timed.load(Ordering::Relaxed) > was);
        }
        assert!(slices > 3, "it was stopped in its rounds");
        // The first runs of a variant are only kept whole.
        assert!(timed.load(Ordering::Relaxed) < 3 * (4 + Timer::ROUNDS) + 4 * slices);
    }

    #[test]
    fn a_model_that_goes_takes_its_waiting_races_with_it() {
        let (l, s, timed) = (Launches::default(), shape("toy-forget"), Arc::default());
        l.later.store(true, Ordering::Relaxed);
        // What it was to time is gone: dropped, and nothing waits for it.
        l.pick(&s, || [3, 0, 0], &|_| None, || Later { race: Box::new(|_| None), bytes: 0, long: false });
        assert_eq!(l.settle(10, true, || false), Settled { raced: 0, changed: false, done: true });
        assert!(l.state().noted.is_empty());
        ask(&l, &s, &timed);
        l.forget();
        assert_eq!(l.settle(10, true, || false), Settled { raced: 0, changed: false, done: true });
        assert_eq!(ask(&l, &s, &timed), ([3, 0, 0], false));
        assert_eq!(l.state().noted.len(), 1, "noted again");
    }

    #[test]
    fn unified_race_table_prior_record_and_invalidate() {
        let l = Launches::default();
        let s = Shape { kernel: "attention-v1", device: "Cuda(0)".into(), dims: [64, 4, 1, 128, 16, 0, 0, 0] };

        let prior = l.table.get_or_prior(&s);
        assert!(!prior.measured);
        assert_eq!(prior.config, [4, 32, 1]);

        let rec = l.table.record(s.clone(), [8, 64, 2], Some(0.35));
        assert!(rec.measured);
        assert_eq!(rec.config, [8, 64, 2]);
        assert_eq!(rec.latency_ms, Some(0.35));
        assert_eq!(l.table.get(&s), Some(rec));

        let generation = l.table.generation();
        l.invalidate_all();
        assert_eq!(l.table.generation(), generation + 1);
        assert_eq!(l.table.get(&s), None);
        assert!(!l.table.get_or_prior(&s).measured);
    }
}
