//! One call at app startup: [`init`].

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Says a background tune is no longer wanted.
pub(crate) type Stop = Arc<AtomicBool>;

thread_local! {
    /// The one of the tune this thread runs.
    static STOP: std::cell::RefCell<Option<Stop>> = const { std::cell::RefCell::new(None) };
    /// What may end the tune this thread runs ([`interruptible`],
    /// [`within`]).
    static ASK: std::cell::Cell<Ask> = const { std::cell::Cell::new(Ask { stop: None, until: None }) };
}

/// What may end a stretch of a tune before it is done.
#[derive(Clone, Copy)]
pub(crate) struct Ask {
    /// Somebody wants the model.
    stop: Option<fn() -> bool>,
    /// Its time is up.
    until: Option<std::time::Instant>,
}

/// Is the tune this thread runs no longer wanted?
fn unwanted() -> bool {
    STOP.with_borrow(|s| s.as_ref().is_some_and(|s| s.load(Ordering::Relaxed))) || ASK.get().stop.is_some_and(|ask| ask())
}

/// Is this thread's stretch out of time ([`within`])?
fn late() -> bool {
    ASK.get().until.is_some_and(|t| std::time::Instant::now() >= t)
}

/// Has the tune this thread runs been cancelled ([`cancel`]), or is its time
/// up? `false` on every thread that runs none.
pub(crate) fn stopped() -> bool {
    unwanted() || late()
}

/// Run the tune `f` until `stop` says so ([`checkpoint`]); `None`: it was
/// stopped, wherever it was, and what it borrowed is as it left it.
pub(crate) fn interruptible<T>(stop: fn() -> bool, f: impl FnOnce() -> T) -> Option<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| asking(Ask { stop: Some(stop), ..ASK.get() }, f))) {
        Ok(t) => Some(t),
        Err(p) if p.is::<Cancelled>() => None,
        Err(p) => std::panic::resume_unwind(p),
    }
}

/// Run `f` for `limit` at most; `None`: its time was up at a [`checkpoint`],
/// and what it borrowed is as it left it. Whoever wants the model still ends
/// the whole tune.
pub(crate) fn within<T>(limit: std::time::Duration, f: impl FnOnce() -> T) -> Option<T> {
    let mine = std::time::Instant::now() + limit;
    let ask = ASK.get();
    let ask = Ask { until: Some(ask.until.map_or(mine, |t| t.min(mine))), ..ask };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| asking(ask, f))) {
        Ok(t) => Some(t),
        // Around it, time may be up as well: then it ends there.
        Err(p) if p.downcast_ref::<Cancelled>().is_some_and(|c| c.late) && !late() => None,
        Err(p) => std::panic::resume_unwind(p),
    }
}

/// What may stop the tune this thread runs, for the thread of a pool that
/// goes on with it ([`asking`]).
pub(crate) fn asked() -> Ask {
    ASK.get()
}

/// Run `f` with `ask` as what this thread's tune asks.
pub(crate) fn asking<T>(ask: Ask, f: impl FnOnce() -> T) -> T {
    struct Restore(Ask);
    impl Drop for Restore {
        fn drop(&mut self) {
            ASK.set(self.0);
        }
    }
    let _restore = Restore(ASK.replace(ask));
    f()
}

/// The value of `cell`, made by `make` when there is none, outside the cell's
/// own lock. For whatever is made on the pool: a thread that waits there for
/// its share takes up other work, and if that needs the same cell, or all the
/// others wait at it, `get_or_init` never ends. Two that make it at once waste
/// work, no more.
pub(crate) fn once<T>(cell: &std::sync::OnceLock<T>, make: impl FnOnce() -> T) -> &T {
    if let Some(v) = cell.get() {
        return v;
    }
    let v = make();
    cell.get_or_init(|| v)
}

/// What a cancelled tune unwinds with.
pub(crate) struct Cancelled {
    /// Nobody wants the model: the time was up ([`within`]).
    late: bool,
    /// Nor that: free memory ran short ([`room_for`]).
    short: bool,
}

/// What a background tune leaves free for the app and the rest of the
/// system: on a phone the kernel ends apps once it is nearly out.
const SPARE: u64 = 512 << 20;

/// Would taking `more` bytes leave less than [`SPARE`]? No, where the free
/// memory is not known.
const fn is_short(free: Option<u64>, more: u64) -> bool {
    matches!(free, Some(f) if f < more.saturating_add(SPARE))
}

/// Before a background tune takes `more` bytes: with too little free it ends
/// here, keeping what it had settled, and the model stays on what it has. A
/// later start goes on with it. A tune somebody waits for goes ahead.
pub(crate) fn room_for(more: u64) {
    let background = STOP.with_borrow(Option::is_some);
    if !background || !is_short(crate::auto::mem_available_bytes(), more) {
        return;
    }
    crate::flex::give_back();
    if is_short(crate::auto::mem_available_bytes(), more) {
        std::panic::resume_unwind(Box::new(Cancelled { late: false, short: true }));
    }
}

/// Where a tune can end early: unwinds to its start, dropping its copy of the
/// weights on the way, once it was cancelled. A graph asks before every node,
/// a knob before it changes a weight.
pub(crate) fn checkpoint() {
    if unwanted() {
        std::panic::resume_unwind(Box::new(Cancelled { late: false, short: false }));
    }
    if late() {
        std::panic::resume_unwind(Box::new(Cancelled { late: true, short: false }));
    }
}

/// Run `f`, a stretch with no [`checkpoint`] of its own. A tune somebody may
/// ask to stop ([`interruptible`]) runs it on a thread of its own and leaves
/// it there once asked: it ends unseen, and what it made is dropped.
pub(crate) fn leaving<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::sync::mpsc::RecvTimeoutError::Timeout;
    // A limit alone waits for it: a background tune keeps to its own pool.
    if asked().stop.is_none() {
        return f();
    }
    checkpoint();
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let made = std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    loop {
        match rx.recv_timeout(std::time::Duration::from_millis(5)) {
            Ok(t) => return t,
            Err(Timeout) => checkpoint(),
            Err(_) => std::panic::resume_unwind(made.join().expect_err("it sends unless it panics")),
        }
    }
}

/// For whoever turns a panic into an error: a cancelled tune is neither, and
/// unwinds on.
pub(crate) fn not_cancelled(p: Box<dyn std::any::Any + Send>) -> Box<dyn std::any::Any + Send> {
    if p.is::<Cancelled>() {
        std::panic::resume_unwind(p);
    }
    p
}

/// What may stop this thread's stretch, for a pool thread that goes on
/// with it ([`stoppable`]).
pub(crate) fn stop() -> Option<Stop> {
    STOP.with_borrow(Clone::clone)
}

/// Run `f` with `stop` as this thread's: a graph's walk asks it before
/// every node ([`checkpoint`]), so a stretch handed over whole — a lone
/// request's prompt — still ends early once it is raised.
pub(crate) fn stoppable<T>(stop: Option<Stop>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Stop>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STOP.set(self.0.take());
        }
    }
    let _restore = Restore(STOP.replace(stop));
    f()
}

/// Run a tune on `pool`, whose threads then hear of its cancelling too.
fn on_pool<T: Send>(pool: &rayon::ThreadPool, f: impl FnOnce() -> T + Send) -> T {
    let stop = STOP.with_borrow(Clone::clone);
    pool.install(|| stoppable(stop, f))
}

/// The weights `id` are no longer served: their background tune, waiting or
/// running, ends at its next node and drops its copy of the model. What it
/// has cached stays; nothing it was in the middle of is written. The next
/// load may queue it again at once.
pub fn cancel(id: &str) {
    if let Some(stop) = crate::auto::background_cancel(id) {
        stop.store(true, Ordering::Relaxed);
    }
}

/// A model [`init`] prepares.
#[derive(Debug, Clone)]
pub enum InitModel {
    /// Kokoro-82M from its file of experts (a `.gguf`, or a directory holding
    /// one; see [`crate::models::kokoro::Kokoro::load`]). Tunes saved for the
    /// dense `kokoro-v1_0.pth` are under another id and are not used.
    Kokoro(PathBuf),
    /// A graph-runner language model from its GGUF (every family
    /// [`crate::onboard::onboard_gguf`] onboards): its expert pool's knobs
    /// (keep-fraction, lookahead, miss split, placement) are tuned.
    Lm(PathBuf),
}

impl InitModel {
    /// The model at `path`, of whichever kind the file says it is: a
    /// converted Kokoro's header names its architecture `kokoro`, and
    /// every other GGUF is a language model. A directory holding one
    /// `.gguf` is read through to that file, as [`Self::Kokoro`] accepts.
    /// A path whose header cannot be read is taken for a language model,
    /// so its tune reports the unreadable file as it would have before.
    /// [`Self::Kokoro`] and [`Self::Lm`] stay for callers that already
    /// know.
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let file = crate::models::kokoro::model_file(&path).unwrap_or_else(|_| path.clone());
        let kokoro = crate::gguf::GgufFile::open(&file).is_ok_and(|f| f.architecture() == Some("kokoro"));
        if kokoro { Self::Kokoro(path) } else { Self::Lm(path) }
    }

    /// The id its tune is cached under.
    fn weights_id(&self) -> String {
        match self {
            Self::Kokoro(p) => crate::models::kokoro::Kokoro::weights_id_of(p),
            Self::Lm(p) => crate::auto::file_id(p),
        }
    }

    /// The persisted entries a finished tune leaves. The voice's are not
    /// finished while its picks were timed on a busy machine: no server
    /// idles it, so this queue is its idle list, as [`crate::auto::KnobTuning`]
    /// is a served graph's. A language model's busy picks stay the server's.
    fn tuned(&self, id: &str) -> bool {
        match self {
            Self::Kokoro(_) => crate::auto::tune_cached(id) && !crate::auto::borrowed(id) && !crate::auto::busy_picks(id),
            Self::Lm(_) => crate::auto::knobs_cached(&format!("graph-{id}")) && !crate::auto::borrowed(&format!("graph-{id}")),
        }
    }

    /// All that is left to do is go over picks a busy machine timed: worth
    /// queueing only once this one is quiet, or the redo is timed busy too
    /// and every start pays for another. [`crate::models::kokoro::Kokoro::poll_tune`]
    /// looks again between utterances.
    fn busy_only(&self, id: &str) -> bool {
        matches!(self, Self::Kokoro(_)) && crate::auto::tune_cached(id) && !crate::auto::borrowed(id) && crate::auto::busy_picks(id)
    }

    /// What a copy of it takes in memory while it is tuned: a state dict's
    /// floats beside their int8 forms and a sample's activations; a GGUF's
    /// weights as they are in the file.
    fn bytes(&self) -> u64 {
        let (Self::Kokoro(p) | Self::Lm(p)) = self;
        let file = std::fs::metadata(p).map_or(0, |m| m.len());
        if matches!(self, Self::Kokoro(_)) { file * 2 } else { file }
    }

    /// Load and tune (on the background thread).
    fn tune(&self, pool: &Arc<rayon::ThreadPool>) -> Result<(), String> {
        match self {
            Self::Kokoro(p) => crate::models::kokoro::Kokoro::load_for_tune(p, Arc::clone(pool)).map_err(|e| e.to_string()),
            Self::Lm(p) => on_pool(pool, || tune_lm(p)),
        }
    }
}

/// Onboard the GGUF at `path` on the host and tune its graph's pool.
fn tune_lm(path: &std::path::Path) -> Result<(), String> {
    let device = crate::backend::cpu_device();
    let ob = crate::onboard::onboard_gguf(path, &device, crate::onboard::Options::default())?;
    let tok = ob.tokenizer.ok_or("the GGUF carries no tokenizer")?;
    checkpoint();
    let prompt = tok.encode(crate::auto::LM_SAMPLE_TEXT, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    // Its weights leave the registries with it.
    let mut lm = crate::disk::Stored::from(ob.graph);
    crate::auto::tune_one(crate::auto::ToTune::graph(&mut lm.graph, &crate::auto::file_id(path), prompt, &device)).map(|_| ())
}

/// Tune the weights `id` in the background with `tune` (load a host copy,
/// run [`crate::auto::tune_one`] on it), for a checkpoint [`InitModel`]
/// cannot name; same thread rules as [`init`].
pub fn tune_in_background(id: &str, tune: impl FnOnce() -> Result<(), String> + Send + 'static) {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return;
    }
    let stop = crate::auto::background_queue(id);
    let tune = Box::new(move |pool: &Arc<rayon::ThreadPool>| on_pool(pool, tune));
    drop(spawn(vec![Job { id: id.to_string(), stop, need: 0, tune }]));
}

/// One queued tune.
struct Job {
    /// The weights' id.
    id: String,
    /// Cancels it.
    stop: Stop,
    /// Bytes its own copy of the model takes, as far as known.
    need: u64,
    tune: Box<dyn FnOnce(&Arc<rayon::ThreadPool>) -> Result<(), String> + Send>,
}

/// What [`init`] returns: the background tune's progress.
#[derive(Debug)]
pub struct InitHandle {
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl InitHandle {
    /// Every queued tune finished (or there was none).
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Block until the background tune ends (tests, CLIs; an app never
    /// needs to).
    pub fn wait(mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Start Mummu for an app: set the cache directory (`cache_dir`; `None`
/// keeps [`crate::persist::dir`]'s default) and tune every model in
/// `models` that this machine has no cached tune for. Call it before
/// anything else Mummu — a GPU device settles the compiled-kernel cache
/// under the same folder, and both choices are one-shot.
///
/// Returns at once. Missing tunes run on one background thread at the
/// lowest CPU priority, pinned to the slowest cores, so a UI keeps its
/// frame rate; cached tunes are reused, so after the first run this does
/// nothing. A model loaded while its tune is still running never waits for
/// it: it runs on safe defaults (cached int8 calibration if any, every knob
/// exact) and switches to the tuned settings at its next `poll_tune` (e.g.
/// [`crate::models::kokoro::Kokoro::poll_tune`]) after the tune lands.
#[must_use]
pub fn init(cache_dir: Option<PathBuf>, models: Vec<InitModel>) -> InitHandle {
    if let Some(d) = cache_dir {
        crate::persist::set_dir(d);
    }
    let off = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0");
    let mut queued: Vec<Job> = Vec::new();
    for m in models {
        let id = m.weights_id();
        if !m.tuned(&id) && !off && !(m.busy_only(&id) && !crate::auto::quiet_now()) {
            let stop = crate::auto::background_queue(&id);
            queued.push(Job { id, stop, need: m.bytes(), tune: Box::new(move |pool: &Arc<rayon::ThreadPool>| m.tune(pool)) });
        }
    }
    spawn(queued)
}

thread_local! {
    /// Do loads on this thread tune before they return ([`tuning_first`])?
    static FIRST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f`, whose model loads tune before they return, for tools and tests
/// that measure the tuned model. An app wants its answer first: there a load
/// with nothing known runs on safe defaults and the tune goes on behind it.
pub fn tuning_first<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FIRST.set(self.0);
        }
    }
    let _restore = Restore(FIRST.replace(true));
    f()
}

/// For a model's own load: leave a tune it still needs to the background, as
/// [`init`] would have, so that [`crate::auto::tune`] does not wait for it.
pub(crate) fn behind(m: InitModel) {
    if !FIRST.get() && !crate::auto::background_pending(&m.weights_id()) {
        drop(init(None, vec![m]));
    }
}

/// Run `queued` one after another on the background thread.
fn spawn(queued: Vec<Job>) -> InitHandle {
    let done = Arc::new(AtomicBool::new(false));
    if queued.is_empty() {
        done.store(true, Ordering::Release);
        return InitHandle { done, thread: None };
    }
    let flag = Arc::clone(&done);
    let thread = std::thread::Builder::new()
        .name("mummu-init".into())
        .spawn(move || {
            lower_priority();
            let pool = Arc::new(slow_pool());
            for Job { id, stop, need, tune } in queued {
                let t = std::time::Instant::now();
                let trace = crate::auto::trace_on();
                let work = std::panic::AssertUnwindSafe(|| {
                    stoppable(Some(Arc::clone(&stop)), || {
                        checkpoint();
                        room_for(need);
                        tune(&pool)
                    })
                });
                match std::panic::catch_unwind(work) {
                    _ if stop.load(Ordering::Relaxed) => {
                        if trace {
                            eprintln!("mummu::init: {id} is no longer served, its tune stopped after {:.1} s", t.elapsed().as_secs_f64());
                        }
                    }
                    Ok(Ok(())) => {
                        if trace {
                            eprintln!("mummu::init: {id} tuned in {:.1} s (background)", t.elapsed().as_secs_f64());
                        }
                        crate::auto::background_finish(&id, &stop);
                    }
                    // Models stay on safe defaults.
                    Ok(Err(e)) => eprintln!("mummu::init: tuning {id} failed: {e}"),
                    Err(p) if p.downcast_ref::<Cancelled>().is_some_and(|c| c.short) => {
                        eprintln!("mummu::init: {id} keeps its safe settings: too little free memory to tune it now");
                    }
                    Err(_) => eprintln!("mummu::init: tuning {id} panicked"),
                }
                // Its copy of the weights is gone; so are their pages.
                crate::flex::give_back();
            }
            flag.store(true, Ordering::Release);
        })
        .ok();
    if thread.is_none() {
        done.store(true, Ordering::Release);
    }
    InitHandle { done, thread }
}

/// The calling thread at the lowest scheduling priority.
fn lower_priority() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: plain syscalls on the calling thread (tid 0 = self).
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let p = libc::sched_param { sched_priority: 0 };
        libc::sched_setscheduler(0, libc::SCHED_IDLE, &raw const p);
    }
    #[cfg(target_vendor = "apple")]
    // SAFETY: a plain call on the calling thread; background QoS keeps
    // the tune on the E-cores.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_BACKGROUND, 0);
    }
}

/// The slowest CPU cluster (a quarter of the CPUs, at least one, when all
/// are alike), at the lowest priority.
fn slow_pool() -> rayon::ThreadPool {
    let ranked = crate::backend::cpus_ranked();
    let freq = |c: usize| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).unwrap_or_default()
    };
    let slowest = ranked.last().map(|&c| freq(c));
    let cluster = ranked.iter().rev().take_while(|&&c| Some(freq(c)) == slowest).count();
    let n = if cluster == ranked.len() || cluster == 0 { (ranked.len() / 4).max(1) } else { cluster };
    let cpus: Vec<usize> = ranked.iter().rev().take(n).copied().collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("mummu-init-{i}"))
        .start_handler(move |_| {
            lower_priority();
            #[cfg(any(target_os = "linux", target_os = "android"))]
            // SAFETY: a zeroed cpu_set_t is valid; it lives for the call.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                for &c in &cpus {
                    libc::CPU_SET(c, &mut set);
                }
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set);
            }
        })
        .build()
        .expect("thread pool")
}

#[cfg(test)]
mod tests {
    /// Only loads inside it wait for their tune, also when it panics.
    #[test]
    fn short_of_memory() {
        let (gib, spare) = (1 << 30, super::SPARE);
        assert!(!super::is_short(None, gib), "unknown: go on");
        assert!(!super::is_short(Some(gib + spare), gib));
        assert!(super::is_short(Some(gib + spare - 1), gib));
        assert!(super::is_short(Some(spare - 1), 0));
        // In front, whoever waits decides; behind, it ends as cancelled.
        super::room_for(u64::MAX);
        if crate::auto::mem_available_bytes().is_some() {
            let p = std::panic::catch_unwind(|| super::stoppable(Some(Default::default()), || super::room_for(u64::MAX))).unwrap_err();
            assert!(p.downcast_ref::<super::Cancelled>().is_some_and(|c| c.short));
        }
    }

    #[test]
    fn tuning_first_ends_with_its_call() {
        let first = || super::FIRST.get();
        assert!(!first() && super::tuning_first(first) && !first());
        assert!(std::panic::catch_unwind(|| super::tuning_first(|| panic!("load"))).is_err());
        assert!(!first());
    }

    /// A stretch handed over whole — a lone request's prompt — still ends
    /// early: its flag, raised on the way, unwinds at the next checkpoint,
    /// and nothing asks afterwards.
    #[test]
    fn a_whole_stretch_ends_at_its_next_checkpoint() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        let mut nodes = 0;
        let raised = std::sync::Arc::clone(&flag);
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::stoppable(Some(flag), || {
                for _ in 0..10 {
                    super::checkpoint();
                    nodes += 1;
                    if nodes == 3 {
                        raised.store(true, Ordering::Relaxed);
                    }
                }
            })
        }));
        assert!(out.is_err_and(|p| p.is::<super::Cancelled>()), "the checkpoint unwinds");
        assert_eq!(nodes, 3, "it ends where it was raised, not at the end");
        assert!(!super::stopped(), "nothing asks afterwards");
    }

    #[test]
    fn a_tune_on_a_served_model_ends_when_asked() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static LEFT: AtomicUsize = AtomicUsize::new(3);
        let stop: fn() -> bool = || LEFT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_err();
        let mut steps = 0;
        let out = super::interruptible(stop, || {
            for _ in 0..10 {
                super::checkpoint();
                steps += 1;
            }
        });
        assert_eq!((out, steps), (None, 3));
        assert!(!super::stopped(), "nothing asks afterwards");
        assert_eq!(super::interruptible(|| false, || 7), Some(7));
    }

    /// A stretch past its time ends alone; one somebody wants the model from
    /// ends the tune around it, whichever thread it went on.
    #[test]
    fn a_stretch_ends_when_its_time_is_up() {
        use std::time::Duration;
        let forever = || loop {
            super::checkpoint();
            std::thread::sleep(Duration::from_millis(1));
        };
        let short = Duration::from_millis(20);
        assert_eq!(super::within(short, forever), None::<()>);
        assert!(!super::stopped(), "nothing is late afterwards");
        assert_eq!(super::within(short, || 7), Some(7));
        assert_eq!(super::within(short, || super::within(Duration::from_secs(60), forever)), None::<Option<()>>, "the nearer end counts");
        assert_eq!(super::interruptible(|| false, || super::within(short, forever)), Some(None::<()>));
        assert_eq!(super::interruptible(|| true, || super::within(Duration::from_secs(60), forever)), None::<Option<()>>);
        let elsewhere = || {
            let ask = super::asked();
            std::thread::scope(|s| s.spawn(move || super::asking(ask, forever)).join()).unwrap_or_else(|p| std::panic::resume_unwind(p))
        };
        assert_eq!(super::within(short, elsewhere), None::<()>);
    }

    /// A long stretch does not keep whoever asks waiting; one that nobody
    /// stops gives its result, or its panic.
    #[test]
    fn a_long_stretch_is_left_when_asked() {
        use std::time::{Duration, Instant};
        static FROM: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        FROM.set(Instant::now()).unwrap();
        let out = super::interruptible(|| FROM.get().unwrap().elapsed().as_millis() > 30, || super::leaving(|| std::thread::sleep(Duration::from_secs(5))));
        assert!(out.is_none() && FROM.get().unwrap().elapsed().as_secs() < 3);
        assert_eq!(super::interruptible(|| false, || super::leaving(|| 7)), Some(7));
        assert_eq!(super::leaving(|| 7), 7);
        let e = std::panic::catch_unwind(|| super::interruptible(|| false, || super::leaving(|| panic!("its own")))).unwrap_err();
        assert_eq!(e.downcast_ref::<&str>(), Some(&"its own"));
    }

    /// A voice tune timed on a busy machine is not finished: it joins the
    /// background queue again, where a quiet tune is final. (Whether the
    /// queue takes it now is the machine's load; that it is owed is this.)
    #[test]
    fn a_busy_voice_tune_is_owed_a_redo() {
        let id = "init-test-busy-voice";
        let fp = crate::persist::cpu_fingerprint();
        crate::persist::write(&format!("calib-{id}-{fp}"), "x");
        crate::persist::write(&format!("threads-v2-{id}-{fp}"), "4 normal");
        let m = super::InitModel::Kokoro("nowhere.gguf".into());
        for (busy, owed) in [(true, true), (false, false)] {
            let c = serde_json::json!({ "state": null, "picks": [], "busy": busy, "loss": 0.0 });
            crate::persist::write(&format!("{}-{id}-{fp}", crate::auto::KNOBS_KEY), &c.to_string());
            assert_eq!((m.tuned(id), m.busy_only(id)), (!owed, owed), "busy {busy}");
        }
    }

    /// One constructor reads the kind from the file: a converted Kokoro
    /// names itself in its header, every other GGUF is a language model,
    /// a directory is read through to its one `.gguf`, and a path that
    /// cannot be read is left to the language-model tune to report.
    #[test]
    fn the_model_at_a_path_is_the_kind_its_file_names() {
        use super::InitModel;
        let dir = std::env::temp_dir().join(format!("mummu-init-at-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("voice")).unwrap();
        let write = |path: &std::path::Path, arch: &str| {
            let bytes = crate::gguf::tests::TestGguf::new().kv_str("general.architecture", arch).build();
            std::fs::write(path, bytes).unwrap();
        };
        write(&dir.join("voice/model.gguf"), "kokoro");
        write(&dir.join("lm.gguf"), "qwen2");
        assert!(matches!(InitModel::at(dir.join("voice")), InitModel::Kokoro(_)), "a directory holding a Kokoro");
        assert!(matches!(InitModel::at(dir.join("voice/model.gguf")), InitModel::Kokoro(_)));
        assert!(matches!(InitModel::at(dir.join("lm.gguf")), InitModel::Lm(_)));
        assert!(matches!(InitModel::at(dir.join("missing.gguf")), InitModel::Lm(_)), "unreadable: reported by its tune");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_to_tune_is_done_at_once() {
        let h = super::init(None, Vec::new());
        assert!(h.is_done());
        h.wait();
    }

    #[test]
    fn deferred_until_the_background_tune_lands() {
        let id = "init-test-weights";
        assert!(!crate::auto::tune_ready(id));
        let stop = crate::auto::background_queue(id);
        assert!(!crate::auto::tune_ready(id));
        crate::auto::background_finish(id, &stop);
        assert!(crate::auto::tune_ready(id));
    }

    /// Unloading a model ends its tune at the next node, with its copy of the
    /// weights; nothing half-measured is kept, and a load that comes while it
    /// is still ending gets a tune of its own.
    #[test]
    fn a_cancelled_tune_drops_its_copy_and_can_be_queued_again() {
        use super::{cancel, checkpoint, tune_in_background};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, mpsc};
        let id = "init-test-cancelled";
        // Runs until it is cancelled; `copy` is what it holds meanwhile.
        let start = |copy: &Arc<()>, ends: usize| {
            let (copy, (began, running), written) = (Arc::clone(copy), mpsc::channel(), format!("{id}-written"));
            let nodes = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&nodes);
            tune_in_background(id, move || {
                let _copy = copy;
                crate::persist::write(&written, "early");
                let _ = began.send(());
                while seen.fetch_add(1, Ordering::Relaxed) < ends {
                    // As the knob search does: a failed sample is one more
                    // setting that is not picked.
                    let _ = std::panic::catch_unwind(checkpoint);
                    if super::stopped() {
                        crate::persist::write(&written, "late");
                    }
                    checkpoint();
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Ok(())
            });
            running.recv_timeout(std::time::Duration::from_secs(20)).expect("it runs");
        };
        let until = |f: &dyn Fn() -> bool| {
            let t = std::time::Instant::now();
            while !f() {
                assert!(t.elapsed().as_secs() < 20, "still not");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        let first = Arc::new(());
        start(&first, usize::MAX);
        assert!(crate::auto::background_pending(id));
        assert_eq!(Arc::strong_count(&first), 2);
        cancel(id);
        // At once, whatever the old one still does.
        assert!(!crate::auto::background_pending(id));
        let second = Arc::new(());
        start(&second, 50);
        assert!(crate::auto::background_pending(id));
        until(&|| Arc::strong_count(&first) == 1);
        until(&|| crate::auto::tune_ready(id));
        until(&|| Arc::strong_count(&second) == 1);
        assert_eq!(crate::persist::read(&format!("{id}-written")).as_deref(), Some("early"));
    }

    /// A graph is where a tune spends its time: one that was cancelled stops
    /// between two nodes, wherever the search stands.
    #[test]
    fn a_cancelled_graph_stops_between_two_nodes() {
        use crate::models::CausalLm as _;
        let device = crate::backend::cpu_device();
        let g = crate::onboard::toys::Toy::plain().graph(&device);
        let forward = || g.forward(&[1, 2, 3], 0, &mut g.new_cache(), &device).dims();
        let stop = super::Stop::default();
        super::stoppable(Some(stop.clone()), || {
            forward();
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(forward));
            assert!(r.is_err_and(|p| p.is::<super::Cancelled>()));
        });
        // Whoever else runs it is not concerned.
        forward();
    }
}
