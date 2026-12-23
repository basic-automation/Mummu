//! One call at app startup: [`init`].

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A model [`init`] prepares.
#[derive(Debug, Clone)]
pub enum InitModel {
    /// Kokoro-82M from its `kokoro-v1_0.pth`.
    Kokoro(PathBuf),
    /// A graph-runner language model from its GGUF (every family
    /// [`crate::onboard::onboard_gguf`] onboards): its expert pool's knobs
    /// (keep-fraction, lookahead, miss split, placement) are tuned.
    Lm(PathBuf),
}

impl InitModel {
    /// The id its tune is cached under.
    fn weights_id(&self) -> String {
        match self {
            Self::Kokoro(p) => crate::models::kokoro::Kokoro::weights_id_of(p),
            Self::Lm(p) => crate::auto::file_id(p),
        }
    }

    /// The persisted entries a finished tune leaves.
    fn tuned(&self, id: &str) -> bool {
        let fp = crate::persist::cpu_fingerprint();
        match self {
            Self::Kokoro(_) => {
                let key = format!("{id}-{fp}");
                ["calib", "threads", crate::auto::KNOBS_KEY].iter().all(|k| crate::persist::read(&format!("{k}-{key}")).is_some())
            }
            Self::Lm(_) => crate::auto::knobs_cached(&format!("graph-{id}")),
        }
    }

    /// Load and tune (on the background thread).
    fn tune(&self, pool: &Arc<rayon::ThreadPool>) -> Result<(), String> {
        match self {
            Self::Kokoro(p) => crate::models::kokoro::Kokoro::load_for_tune(p, Arc::clone(pool)).map_err(|e| e.to_string()),
            Self::Lm(p) => pool.install(|| tune_lm(p)),
        }
    }
}

/// Onboard the GGUF at `path` on the host and tune its graph's pool.
fn tune_lm(path: &std::path::Path) -> Result<(), String> {
    let device = crate::backend::cpu_device();
    let ob = crate::onboard::onboard_gguf(path, &device, crate::onboard::Options::default())?;
    let tok = ob.tokenizer.ok_or("the GGUF carries no tokenizer")?;
    let prompt = tok.encode(crate::auto::LM_SAMPLE_TEXT, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    // Its weights leave the registries with it.
    let mut lm = crate::disk::Stored::from(ob.graph);
    crate::auto::tune_graph(&mut lm.graph, &crate::auto::file_id(path), prompt, &device).map(|_| ())
}

/// Tune the weights `id` in the background with `tune` (load a host copy,
/// run [`crate::auto::tune_graph`] on it), for a checkpoint [`InitModel`]
/// cannot name; same thread rules as [`init`].
pub fn tune_in_background(id: &str, tune: impl FnOnce() -> Result<(), String> + Send + 'static) {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return;
    }
    crate::auto::background_queue(id);
    drop(spawn(vec![(id.to_string(), Box::new(move |pool: &Arc<rayon::ThreadPool>| pool.install(tune)))]));
}

/// One queued tune: the weights id and the work.
type Job = (String, Box<dyn FnOnce(&Arc<rayon::ThreadPool>) -> Result<(), String> + Send>);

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
/// `models` that this machine has no cached tune for.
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
        if !m.tuned(&id) && !off {
            crate::auto::background_queue(&id);
            queued.push((id, Box::new(move |pool: &Arc<rayon::ThreadPool>| m.tune(pool))));
        }
    }
    spawn(queued)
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
            for (id, tune) in queued {
                let t = std::time::Instant::now();
                match tune(&pool) {
                    Ok(()) => {
                        if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace") {
                            eprintln!("mummu::init: {id} tuned in {:.1} s (background)", t.elapsed().as_secs_f64());
                        }
                        crate::auto::background_finish(&id);
                    }
                    // Models stay on safe defaults.
                    Err(e) => eprintln!("mummu::init: tuning {id} failed: {e}"),
                }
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
        crate::auto::background_queue(id);
        assert!(!crate::auto::tune_ready(id));
        crate::auto::background_finish(id);
        assert!(crate::auto::tune_ready(id));
    }
}
