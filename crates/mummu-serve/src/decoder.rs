//! The decode thread: generations on a model on the card, batched, with
//! their captured steps kept between requests. A qwen35 model split across
//! the card and the host batches too — its step runs op by op (nothing to
//! capture with layers on the host), and every sequence in it shares each
//! host layer's weight read, which is where a split model's token time goes.
//!
//! A captured graph replays on the cubecl stream of the thread that recorded
//! it, and requests land on whichever tokio worker is free — so a graph that
//! is to outlive its request needs a thread of its own. This is that thread.
//! A request that holds the model slot (`drive`) hands it over with its
//! generation ([`start`]); from then on the thread holds the slot, and every
//! request for the same model that arrives while it does joins the running
//! batch between steps ([`join`]) instead of queueing for the slot. The
//! thread steps every live sequence in one dispatch
//! ([`mummu::batch::Batcher`]), streams each one's tokens back to its
//! request, and releases the slot when the batch is empty.
//!
//! The batcher — its state and graphs — stays cached after the slot is
//! released, for the next session on the same load of the same model, as
//! long as no layer moved in between ([`super::placement::epoch`]), and at
//! most [`KEEP_IDLE`]. [`release`] drops it at once (the card is wanted
//! elsewhere); [`drain`] stops a session admitting, so whatever waits for
//! the slot gets it once the live sequences finish. A session also stops
//! admitting after [`SESSION_SPAN`] on its own, so placement's idle
//! maintenance is never starved by a steady stream of requests.
//!
//! A failure while the thread holds the slot is decided there, exactly as
//! `serve_held` decides one: recorded, the model evicted through the guard,
//! and every sequence in the batch told. That includes the failure cubecl
//! swallows on its device thread, which only the fault epoch shows: every
//! call into the batcher is judged against it ([`guarded`]).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use mummu::batch::{Admission, Batcher, Event, SeqId};
use mummu::cache::SlotGuard;
use mummu::home::HOME;
use mummu::capture::{StaticDecode, StepMode};
use mummu::constrain::Constraint;
use mummu::decode::{Cancel, Finish, SamplerOptions};
use mummu::models::{qwen3, qwen35};
use tokenizers::Tokenizer;

use super::{AnyLm, BackendChoice, Loaded, device_of, evict_held, recovery};
use crate::recovery::{ChatError, DeviceKey};

/// How long a session keeps admitting new requests before it lets the slot
/// go (once its live sequences finish).
pub(super) const SESSION_SPAN: Duration = Duration::from_secs(30);

/// How long a cached batcher outlives its last session.
pub(super) const KEEP_IDLE: Duration = Duration::from_secs(120);

/// Sequences one batch decodes at once (`MUMMU_DECODE_SLOTS`, default 8).
fn max_slots() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("MUMMU_DECODE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}

/// One generation for the thread.
pub(super) struct Job {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: usize,
    pub opts: SamplerOptions,
    pub constraint: Option<Box<dyn Constraint>>,
    pub updates: tokio::sync::mpsc::UnboundedSender<Update>,
    /// Joined a running session rather than starting it. The starter's
    /// context was planned for when it took the slot (`before_request`); a
    /// joiner's is charged at admission (see `Thread::admit`).
    pub joined: bool,
    /// Raised when the request's client hangs up: a job still waiting for a
    /// slot is dropped unadmitted, and one being admitted stops its prefill
    /// before the next chunk (see `Thread::admit`).
    pub cancel: Cancel,
}

/// What the thread tells a request about its generation.
pub(super) enum Update {
    /// Turned back before its first token: the batch could not take it
    /// without more of the card than placement leaves free. The request
    /// takes the ordinary path — it queues for the slot, and its own context
    /// is planned for when it gets it.
    Bounced,
    Token(u32),
    /// The generation is over: it stopped, and why, or it failed. A device
    /// failure arrives already decided (the model was evicted on the
    /// thread).
    Done(Result<Finish, ChatError>),
}

/// What a request needs of the session its generation runs in.
#[derive(Clone)]
pub(super) struct SessionInfo {
    pub key: PathBuf,
    pub tokenizer: Arc<Tokenizer>,
    pub devices: Vec<DeviceKey>,
    pub backend: BackendChoice,
    /// The longest prompt + generation the model takes.
    pub context: usize,
}

enum Msg {
    Start {
        guard: SlotGuard<'static, Loaded>,
        key: PathBuf,
        model: String,
        job: Job,
    },
    Join(Job),
    /// Drop the cached batcher; acknowledged on the sender once done.
    Release(Option<mpsc::Sender<()>>),
}

/// The running session, for [`join`]: published while it admits.
struct Registry {
    info: Option<SessionInfo>,
    accepting: bool,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    info: None,
    accepting: false,
});

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    REGISTRY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn sender() -> &'static mpsc::Sender<Msg> {
    static TX: OnceLock<mpsc::Sender<Msg>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("mummu-decode".to_owned())
            .spawn(move || Thread::default().run(&rx))
            .expect("spawn the decode thread");
        tx
    })
}

/// Whether `m` decodes through the thread for a request of `prompt_len`
/// tokens and `max_tokens`: a Qwen3 / qwen35 model on the card (a qwen35
/// one may have layers on the host), a static step mode, no images.
pub(super) fn applies(m: &Loaded, prompt_len: usize, max_tokens: usize, images: bool) -> bool {
    if images || m.backend == BackendChoice::Cpu || mummu::capture::step_mode() == StepMode::Dynamic
    {
        return false;
    }
    let device = device_of(m.backend);
    match &m.lm {
        AnyLm::Qwen3(q) => {
            q.static_supported(&device) && mummu::batch::fits(q, prompt_len, max_tokens)
        }
        AnyLm::Qwen35(q) => {
            q.static_supported(&device) && mummu::batch::fits(q, prompt_len, max_tokens)
        }
        _ => false,
    }
}

fn context_of(m: &Loaded) -> usize {
    match &m.lm {
        AnyLm::Qwen3(q) => mummu::batch::context(q),
        AnyLm::Qwen35(q) => mummu::batch::context(q),
        _ => 0,
    }
}

/// Hand the slot `guard` holds (model `key`, named `model`) to the thread,
/// with this request's generation. Returns what the request needs of the
/// session; its tokens come through `job.updates`.
pub(super) fn start(
    guard: SlotGuard<'static, Loaded>,
    key: &Path,
    model: &str,
    job: Job,
) -> SessionInfo {
    let info = SessionInfo {
        key: key.to_path_buf(),
        tokenizer: Arc::clone(&guard.tokenizer),
        devices: guard.devices.clone(),
        backend: guard.backend,
        context: context_of(&guard),
    };
    // Published before the thread sees the job: a request that arrives in
    // between joins rather than queueing behind a slot about to be busy.
    {
        let mut r = registry();
        r.info = Some(info.clone());
        r.accepting = true;
    }
    let _ = sender().send(Msg::Start {
        guard,
        key: key.to_path_buf(),
        model: model.to_owned(),
        job,
    });
    starts().send_modify(|n| *n += 1);
    info
}

/// Sessions started so far, for requests queued on the slot (see
/// [`subscribe`]).
fn starts() -> &'static tokio::sync::watch::Sender<u64> {
    static STARTS: OnceLock<tokio::sync::watch::Sender<u64>> = OnceLock::new();
    STARTS.get_or_init(|| tokio::sync::watch::channel(0).0)
}

/// A request queued on the slot watches this: a session that starts on its
/// model while it waits is one it can join instead of waiting for that
/// session to end.
pub(super) fn subscribe() -> tokio::sync::watch::Receiver<u64> {
    starts().subscribe()
}

/// The running session on model `key`, if it is admitting.
pub(super) fn session(key: &Path) -> Option<SessionInfo> {
    let r = registry();
    r.info
        .as_ref()
        .filter(|i| r.accepting && i.key == key)
        .cloned()
}

/// Join the running session on model `key` with `job`. `Err(job)` when it
/// stopped admitting in the meantime — the request then queues for the slot.
pub(super) fn join(key: &Path, job: Job) -> Result<(), Job> {
    let r = registry();
    if !(r.accepting && r.info.as_ref().is_some_and(|i| i.key == key)) {
        return Err(job);
    }
    // Sent under the registry lock: the thread decides a session is over
    // under the same lock, after draining its channel, so a join it has
    // accepted is never stranded.
    let sent = sender().send(Msg::Join(job));
    drop(r);
    sent.map_err(|mpsc::SendError(m)| match m {
        Msg::Join(job) => job,
        _ => unreachable!("sent a Join"),
    })
}

/// Stop the running session admitting, so the slot comes free when its live
/// sequences finish.
pub(super) fn drain() {
    registry().accepting = false;
}

/// Drop the cached batcher (graphs, state) now — or, while a session runs,
/// as soon as it ends — and stop that session admitting.
pub(super) fn release() {
    drain();
    let _ = sender().send(Msg::Release(None));
}

/// [`release`], waiting (up to `budget`) for the thread to have dropped it:
/// before a load, whose bytes must not land beside the last model's batch.
/// Never call it from the decode thread itself.
pub(super) fn release_wait(budget: Duration) {
    drain();
    let (tx, rx) = mpsc::channel();
    if sender().send(Msg::Release(Some(tx))).is_ok() {
        let _ = rx.recv_timeout(budget);
    }
}

/// The batcher for one model family.
enum AnyBatcher {
    Qwen3(Batcher<qwen3::LoadedQwen3>),
    Qwen35(Batcher<qwen35::LoadedQwen35>),
}

/// The batcher kept between sessions, and what it was made for.
struct Cached {
    key: PathBuf,
    load_id: u64,
    batcher: AnyBatcher,
    idle_since: Option<Instant>,
}

struct Held {
    guard: SlotGuard<'static, Loaded>,
    key: PathBuf,
    model: String,
    started: Instant,
    jobs: HashMap<SeqId, tokio::sync::mpsc::UnboundedSender<Update>>,
    /// Accepted while the batch was full: admitted as slots free up.
    waiting: VecDeque<Job>,
}

impl Held {
    fn busy(&self) -> bool {
        !self.jobs.is_empty() || !self.waiting.is_empty()
    }
}

#[derive(Default)]
struct Thread {
    cached: Option<Cached>,
    held: Option<Held>,
    release_after: bool,
}

impl Thread {
    // Every touch of the device on the model's stream. The registry lock is
    // only ever taken inside HOME, never the other way round.
    fn run(mut self, rx: &mpsc::Receiver<Msg>) {
        loop {
            if self.held.is_none() {
                // Idle: wait for work, dropping a stale cache on the way.
                let wait = self
                    .cached
                    .as_ref()
                    .and_then(|c| c.idle_since)
                    .map_or(KEEP_IDLE, |t| KEEP_IDLE.saturating_sub(t.elapsed()));
                match rx.recv_timeout(wait.max(Duration::from_millis(10))) {
                    Ok(msg) => HOME.run(|| self.handle(msg)),
                    Err(RecvTimeoutError::Timeout) => {
                        if self
                            .cached
                            .as_ref()
                            .and_then(|c| c.idle_since)
                            .is_some_and(|t| t.elapsed() >= KEEP_IDLE)
                        {
                            HOME.run(|| self.drop_cache("idle"));
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                }
                continue;
            }
            while let Ok(msg) = rx.try_recv() {
                HOME.run(|| self.handle(msg));
            }
            if self
                .held
                .as_ref()
                .is_some_and(|h| h.started.elapsed() >= SESSION_SPAN)
            {
                drain();
            }
            HOME.run(|| self.step());
            HOME.run(|| self.maybe_end(rx));
        }
    }

    fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Start {
                guard,
                key,
                model,
                job,
            } => {
                self.begin(guard, key, model);
                self.enqueue(job);
            }
            Msg::Join(job) => {
                if self.held.is_some() {
                    self.enqueue(job);
                } else {
                    // Unreachable by the registry protocol; said rather
                    // than dropped.
                    let _ = job.updates.send(Update::Done(Err(ChatError::request(
                        "the decode session ended before this request joined it",
                    ))));
                }
            }
            Msg::Release(ack) => {
                if self.held.is_some() {
                    self.release_after = true;
                } else {
                    self.drop_cache("released");
                }
                if let Some(ack) = ack {
                    let _ = ack.send(());
                }
            }
        }
    }

    /// Take the slot, and the batcher for its model.
    fn begin(&mut self, guard: SlotGuard<'static, Loaded>, key: PathBuf, model: String) {
        let load_id = guard.load_id;
        let fits = self
            .cached
            .as_ref()
            .is_some_and(|c| c.key == key && c.load_id == load_id);
        if !fits {
            self.drop_cache("another model");
            let device = device_of(guard.backend);
            let mode = mummu::capture::step_mode();
            let batcher = match &guard.lm {
                AnyLm::Qwen3(q) => {
                    Batcher::new(q, &device, max_slots(), mode).map(AnyBatcher::Qwen3)
                }
                AnyLm::Qwen35(q) => {
                    Batcher::new(q, &device, max_slots(), mode).map(AnyBatcher::Qwen35)
                }
                _ => None,
            };
            self.cached = batcher.map(|batcher| Cached {
                key: key.clone(),
                load_id,
                batcher,
                idle_since: None,
            });
        }
        if let Some(c) = &mut self.cached {
            c.idle_since = None;
            let epoch = super::placement::epoch();
            match &mut c.batcher {
                AnyBatcher::Qwen3(b) => b.set_epoch(epoch),
                AnyBatcher::Qwen35(b) => b.set_epoch(epoch),
            }
        }
        self.held = Some(Held {
            guard,
            key,
            model,
            started: Instant::now(),
            jobs: HashMap::new(),
            waiting: VecDeque::new(),
        });
    }

    /// Admit `job`, or hand it back to wait: the batch is full, or the
    /// graph a joiner would need is not priced yet (the next step's capture
    /// prices it).
    ///
    /// A job whose client hung up is dropped here, unadmitted — its prefill
    /// would run on this thread, and every live sequence in the batch would
    /// wait through it for nobody (on 2026-10-05, ten minutes per abandoned
    /// 4,800-token prompt). One that hangs up DURING its prefill stops it
    /// before the next chunk.
    fn admit(&mut self, job: Job) -> Option<Job> {
        if abandoned(&job) {
            return None;
        }
        let (Some(held), Some(cached)) = (&mut self.held, &mut self.cached) else {
            let _ = job.updates.send(Update::Done(Err(ChatError::request(
                "this model cannot take the batched decode path",
            ))));
            return None;
        };
        let room = match &cached.batcher {
            AnyBatcher::Qwen3(b) => b.has_room(),
            AnyBatcher::Qwen35(b) => b.has_room(),
        };
        if !room {
            return Some(job);
        }
        if job.joined {
            let live = !held.jobs.is_empty();
            match charge(&cached.batcher, held, &job) {
                Charge::Unknown if live => return Some(job),
                Charge::Unknown => {
                    // Nothing in the batch to learn the price from.
                    let _ = job.updates.send(Update::Bounced);
                    return None;
                }
                Charge::Over(c) => {
                    c.say_stays_out();
                    let _ = job.updates.send(Update::Bounced);
                    return None;
                }
                Charge::HostOver { need, free } => {
                    eprintln!(
                        "[mummu-serve] decode thread: a request stays out of the batch — its \
                         context needs {:.2} GiB more host memory for the host layers, the host \
                         has {:.2} GiB above its floor; it queues for the slot instead",
                        gib(need),
                        gib(free)
                    );
                    let _ = job.updates.send(Update::Bounced);
                    return None;
                }
                Charge::Fits(c) => c.say_joins(),
            }
        }
        let Job {
            prompt_ids,
            max_tokens,
            opts,
            constraint,
            updates,
            cancel,
            ..
        } = job;
        let adm = Admission {
            prompt_ids: &prompt_ids,
            max_tokens,
            opts: &opts,
            constraint,
            cancel: Some(&cancel),
        };
        let model = &held.guard.lm;
        let outcome = guarded(held.guard.fault_epoch, &held.guard.devices, || {
            match (&mut cached.batcher, model) {
                (AnyBatcher::Qwen3(b), AnyLm::Qwen3(m)) => b.admit(m, adm),
                (AnyBatcher::Qwen35(b), AnyLm::Qwen35(m)) => b.admit(m, adm),
                _ => Err("the cached batcher is for another model".to_owned()),
            }
        });
        match outcome {
            Ok((id, events)) => {
                if events.contains(&Event::Done(Finish::Cancelled)) {
                    note_stopped_prefill(prompt_ids.len());
                }
                let finished = events.iter().any(|e| matches!(e, Event::Done(_)));
                // A request gone after one event needs no more of them.
                let open = events.into_iter().all(|e| deliver(&updates, e));
                if !finished {
                    if open {
                        held.jobs.insert(id, updates);
                    } else {
                        self.cancel(id);
                    }
                }
            }
            Err(failure) => self.fail(&[updates], failure),
        }
        None
    }

    /// Admit `job` now, or queue it behind whatever already waits.
    fn enqueue(&mut self, job: Job) {
        if self.held.as_ref().is_some_and(|h| !h.waiting.is_empty()) {
            if let Some(h) = &mut self.held {
                h.waiting.push_back(job);
            }
            return;
        }
        if let Some(job) = self.admit(job)
            && let Some(h) = &mut self.held
        {
            h.waiting.push_back(job);
        }
    }

    /// Admit what waited for a slot, while there is room.
    fn admit_waiting(&mut self) {
        loop {
            let room = self.cached.as_ref().is_some_and(|c| match &c.batcher {
                AnyBatcher::Qwen3(b) => b.has_room(),
                AnyBatcher::Qwen35(b) => b.has_room(),
            });
            let Some(job) = self
                .held
                .as_mut()
                .filter(|_| room)
                .and_then(|h| h.waiting.pop_front())
            else {
                return;
            };
            if let Some(job) = self.admit(job) {
                if let Some(h) = &mut self.held {
                    h.waiting.push_front(job);
                }
                return;
            }
        }
    }

    fn cancel(&mut self, id: SeqId) {
        if let Some(c) = &mut self.cached {
            match &mut c.batcher {
                AnyBatcher::Qwen3(b) => b.cancel(id),
                AnyBatcher::Qwen35(b) => b.cancel(id),
            }
        }
    }

    /// One step for the whole batch, every token delivered.
    fn step(&mut self) {
        let (Some(held), Some(cached)) = (&mut self.held, &mut self.cached) else {
            return;
        };
        if held.jobs.is_empty() {
            self.admit_waiting();
            return;
        }
        let model = &held.guard.lm;
        let outcome = guarded(held.guard.fault_epoch, &held.guard.devices, || {
            match (&mut cached.batcher, model) {
                (AnyBatcher::Qwen3(b), AnyLm::Qwen3(m)) => b.step(m),
                (AnyBatcher::Qwen35(b), AnyLm::Qwen35(m)) => b.step(m),
                _ => Err("the cached batcher is for another model".to_owned()),
            }
        });
        let events = match outcome {
            Ok(events) => events,
            Err(failure) => {
                let all: Vec<_> = held.jobs.drain().map(|(_, tx)| tx).collect();
                self.fail(&all, failure);
                return;
            }
        };
        let mut gone = Vec::new();
        for (id, e) in events {
            let Some(tx) = held.jobs.get(&id) else {
                continue;
            };
            let open = deliver(tx, e);
            if matches!(e, Event::Done(_)) {
                held.jobs.remove(&id);
            } else if !open {
                // The request went away (a closed tab, a cancel).
                held.jobs.remove(&id);
                gone.push(id);
            }
        }
        for id in gone {
            self.cancel(id);
        }
        self.admit_waiting();
    }

    /// End the session when its batch is empty and nothing is waiting to
    /// join — decided under the registry lock, after draining the channel.
    fn maybe_end(&mut self, rx: &mpsc::Receiver<Msg>) {
        if self.held.as_ref().is_none_or(Held::busy) {
            return;
        }
        let mut r = registry();
        while let Ok(msg) = rx.try_recv() {
            self.handle(msg);
        }
        if self.held.as_ref().is_some_and(Held::busy) {
            return;
        }
        r.info = None;
        r.accepting = false;
        drop(r);
        // The slot goes back with the batcher kept for the next session. The
        // batch is empty, so its pools may move units now.
        if let Some(held) = self.held.take()
            && !held.guard.condemned()
        {
            super::after_generation(&held.guard);
        }
        if let Some(c) = &mut self.cached {
            c.idle_since = Some(Instant::now());
        }
        if std::mem::take(&mut self.release_after) {
            self.drop_cache("released");
        }
    }

    /// A failure on the thread, told to every sequence in `to`. A device
    /// failure is decided like `serve_held` decides one — recorded against
    /// the devices [`guarded`] charged, placement's ε̂ told, the model
    /// evicted through the guard — and told to every sequence the session
    /// holds, live or waiting; an ordinary one drops the batch and admits
    /// what waits into a fresh one.
    fn fail(&mut self, to: &[tokio::sync::mpsc::UnboundedSender<Update>], failure: Failure) {
        let (cause, devices) = match failure {
            Failure::Device { cause, devices } => (cause, devices),
            Failure::Ordinary { message, payload } => {
                self.fail_ordinary(to, message, payload);
                return;
            }
        };
        let Some(held) = self.held.take() else { return };
        {
            let mut r = registry();
            r.info = None;
            r.accepting = false;
        }
        eprintln!(
            "[mummu-serve] decode thread: the device failed under the batch ({}) — its {} \
             generation(s) end, and {} is evicted",
            recovery::summarize(&cause),
            to.len() + held.jobs.len() + held.waiting.len(),
            held.model
        );
        let decided = recovery::record_failure(&held.model, &devices, &recovery::summarize(&cause));
        super::placement::note_device_failure(&cause);
        for tx in to
            .iter()
            .chain(held.jobs.values())
            .chain(held.waiting.iter().map(|j| &j.updates))
        {
            let _ = tx.send(Update::Done(Err(decided.clone())));
        }
        self.cached = None;
        evict_held(held.guard, &held.key, &held.model);
    }

    /// [`fail`](Self::fail) for an ordinary failure: the sequences are told,
    /// the slot stays held with the model still in it, and a panic is
    /// logged rather than taking the thread down.
    fn fail_ordinary(
        &mut self,
        to: &[tokio::sync::mpsc::UnboundedSender<Update>],
        message: String,
        payload: Option<Box<dyn std::any::Any + Send>>,
    ) {
        if let Some(payload) = payload {
            eprintln!(
                "[mummu-serve] decode thread: a generation panicked: {}",
                recovery::payload_text(&*payload)
            );
        }
        let error = ChatError::request(message);
        for tx in to {
            let _ = tx.send(Update::Done(Err(error.clone())));
        }
        // The batch's state is unknown after a panic mid-step.
        if let Some(held) = &mut self.held {
            for (_, tx) in held.jobs.drain() {
                let _ = tx.send(Update::Done(Err(error.clone())));
            }
        }
        self.drop_cache("a failed step");
        // What waited is admitted into a fresh batch, if one can be made.
        if let Some(held) = &self.held {
            let device = device_of(held.guard.backend);
            let mode = mummu::capture::step_mode();
            let batcher = match &held.guard.lm {
                AnyLm::Qwen3(q) => {
                    Batcher::new(q, &device, max_slots(), mode).map(AnyBatcher::Qwen3)
                }
                AnyLm::Qwen35(q) => {
                    Batcher::new(q, &device, max_slots(), mode).map(AnyBatcher::Qwen35)
                }
                _ => None,
            };
            self.cached = batcher.map(|batcher| Cached {
                key: held.key.clone(),
                load_id: held.guard.load_id,
                batcher,
                idle_since: None,
            });
        }
        self.admit_waiting();
    }

    fn drop_cache(&mut self, why: &str) {
        if let Some(mut c) = self.cached.take() {
            match &mut c.batcher {
                AnyBatcher::Qwen3(b) => b.release(),
                AnyBatcher::Qwen35(b) => b.release(),
            }
            eprintln!("[mummu-serve] decode thread: dropped the cached graphs and state ({why})");
        }
    }
}

/// A call into the batcher that failed, as [`guarded`] judged it.
enum Failure {
    /// A device failed: decided, and the model evicted ([`Thread::fail`]).
    Device {
        /// cubecl's text, as the client reads it — and as placement reads
        /// it for an out-of-memory (`placement::note_device_failure`).
        cause: String,
        /// What `recovery::attribute` charged it to.
        devices: Vec<DeviceKey>,
    },
    /// An ordinary error, or a bug's panic: the model stays.
    Ordinary {
        message: String,
        payload: Option<Box<dyn std::any::Any + Send>>,
    },
}

impl Failure {
    /// The device failure only the recovery hook saw: charged where
    /// `recovery::attribute` says since `mark`, with the text the hook
    /// recorded for it (as `recovery::load_fault` takes it).
    fn recorded(mark: &recovery::EpochMark, used: &[DeviceKey]) -> Self {
        let devices = recovery::attribute(mark, used);
        let cause = recovery::last_cause(&devices)
            .unwrap_or_else(|| "a device failure the recovery hook kept no text for".to_owned());
        Self::Device { cause, devices }
    }

    /// An error or a panic out of the call: the device's when its text
    /// carries cubecl's signature (`serve_held`'s rule) or a device failed
    /// under the call — the error is then the symptom, and the hook's text
    /// the cause — and ordinary otherwise.
    fn of(
        message: String,
        payload: Option<Box<dyn std::any::Any + Send>>,
        mark: &recovery::EpochMark,
        used: &[DeviceKey],
    ) -> Self {
        if recovery::is_device_failure(&message) {
            Self::Device {
                cause: message,
                devices: recovery::attribute(mark, used),
            }
        } else if mark.moved() {
            Self::recorded(mark, used)
        } else {
            Self::Ordinary { message, payload }
        }
    }
}

/// Make one call into the batcher — an admission or a step — for the model
/// loaded at fault epoch `stamp` on `used`, and judge what came of it.
///
/// The call returning `Ok` does not mean the device did its work. An
/// allocation that fails on cubecl's device thread (`DSD-0-0`) panics THERE
/// and is caught there; the call returns, with tokens computed on a device
/// that has just refused it memory. On 2026-10-08 a joiner's prefill did
/// exactly that, its admission returned `Ok` (its client had gone), the
/// thread stepped the two live sequences into a second fault four seconds
/// later, and delivered their tokens as an ordinary `eos`. Only the recovery
/// hook saw either fault, and moved the fault epoch. So the epoch is marked
/// before the call and read after it, as a load's is (`recovery::load_fault`),
/// and any movement is a device failure whatever the call returned.
///
/// Any movement, even for a device the batch does not use: the epoch is
/// global, every acquire refuses a model stamped before it, so the model
/// this thread holds is condemned whichever device failed — and this thread,
/// holding the slot, is the one place it could still be served. Nothing
/// tells a call that raced another device's failure from one that caused
/// it, either; as for a load, a false failure costs the batch where a false
/// success is the incident. It is charged to the device whose thread failed,
/// not to this model's.
///
/// For the same reason a model whose stamp is already behind the epoch when
/// the call would begin — a device failed between two calls, under a fresh
/// batcher's allocations, say — is not called at all.
fn guarded<T>(
    stamp: u64,
    used: &[DeviceKey],
    call: impl FnOnce() -> Result<T, String>,
) -> Result<T, Failure> {
    let mark = recovery::mark();
    if mark.global() != stamp {
        return Err(Failure::recorded(&mark, used));
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Ok(value)) if !mark.moved() => Ok(value),
        Ok(Ok(_)) => Err(Failure::recorded(&mark, used)),
        Ok(Err(message)) => Err(Failure::of(message, None, &mark, used)),
        Err(payload) => Err(Failure::of(
            recovery::payload_text(&*payload),
            Some(payload),
            &mark,
            used,
        )),
    }
}

/// What the card must find room for beside the placement before a batch
/// may admit `job` from a request that joined it — and placement's free
/// bytes for the card (`free_for_new`: capacity under the guard, less
/// everything in use, nothing at all while the GPU is yielded). It joins
/// only when the first fits in the second. Two things need the room, plus
/// [`BATCH_MARGIN`] for the steps after:
///
/// * its state: the batch's state grown to every live sequence's last
///   position and the job's, less what it holds already, plus the graph of
///   a wider slot tier when it would need one (`Batcher::charge`);
/// * its prefill, which runs on admission: the pool pages, ε̂ and card-layer
///   cache placement holds back for one request's prompt
///   (`placement::joiner_prefill_bytes`). What placement left free includes
///   the working set it held back for the request the batch started with,
///   so a joiner charged for its state alone spends that room on state and
///   then prefills into pages the card no longer has — the out-of-device-
///   memory of 2026-10-08.
///
/// A model split across the card and the host keeps its host layers' state
/// in host memory, so a joiner is charged there too (`Batcher::charge_host`)
/// against `MemAvailable` above the host-pressure floor — the line below
/// which the watch starts evicting.
///
/// A batch never asks placement to MOVE layers for a joiner: a move under a
/// live batch would break its state — kept beside each layer — for every
/// sequence in it. A joiner that does not fit queues for the slot instead,
/// where its own context is planned for before its prefill.
fn charge(batcher: &AnyBatcher, held: &Held, job: &Job) -> Charge {
    let guard = &held.guard;
    let (prompt, max) = (job.prompt_ids.len(), job.max_tokens);
    let (state, host_need) = match (batcher, &guard.lm) {
        (AnyBatcher::Qwen3(b), AnyLm::Qwen3(m)) => {
            (b.charge(m, prompt, max), b.charge_host(m, prompt, max))
        }
        (AnyBatcher::Qwen35(b), AnyLm::Qwen35(m)) => {
            (b.charge(m, prompt, max), b.charge_host(m, prompt, max))
        }
        _ => (Some(0), 0),
    };
    let Some(state) = state else {
        return Charge::Unknown;
    };
    if host_need > 0
        && let Some(available) = super::mem_available_bytes()
    {
        let room = available.saturating_sub(super::host_floor_bytes());
        if host_need > room {
            return Charge::HostOver {
                need: host_need,
                free: room,
            };
        }
    }
    // A model placement does not lay out has no working set to price; its
    // joiners are charged their state, as before.
    let prefill =
        super::placement::joiner_prefill_bytes(guard.backend, &held.key, prompt).unwrap_or(0);
    judge(CardCharge {
        state,
        prefill,
        free: super::placement::free_for_new(guard.backend),
    })
}

/// Whether a joiner's charge on the card fits what placement leaves free.
const fn judge(c: CardCharge) -> Charge {
    if c.need() > c.free {
        Charge::Over(c)
    } else {
        Charge::Fits(c)
    }
}

/// A joiner's charge against the card (see [`charge`]).
enum Charge {
    Fits(CardCharge),
    Over(CardCharge),
    /// The host layers' state does not fit above the host's floor.
    HostOver {
        need: u64,
        free: u64,
    },
    /// The wider tier's graph is not priced yet: no graph captured so far.
    Unknown,
}

/// What a joiner needs of the card, and what placement leaves free there.
#[derive(Debug, Clone, Copy)]
struct CardCharge {
    /// The batch's state grown for it, at its longest.
    state: u64,
    /// Its prefill's working set (see [`charge`]).
    prefill: u64,
    free: u64,
}

impl CardCharge {
    const fn need(&self) -> u64 {
        self.state
            .saturating_add(self.prefill)
            .saturating_add(BATCH_MARGIN)
    }

    fn say_joins(&self) {
        eprintln!(
            "[mummu-serve] decode thread: a request joins the batch — charged {:.2} GiB of the \
             card ({:.2} for its state at its longest, {:.2} for its prefill), {:.2} GiB free",
            gib(self.need()),
            gib(self.state),
            gib(self.prefill),
            gib(self.free)
        );
    }

    fn say_stays_out(&self) {
        eprintln!(
            "[mummu-serve] decode thread: a request stays out of the batch — its state at its \
             longest ({:.2} GiB) and its prefill ({:.2}) need {:.2} GiB more of the card, \
             placement leaves {:.2} GiB; it queues for the slot instead",
            gib(self.state),
            gib(self.prefill),
            gib(self.need()),
            gib(self.free)
        );
    }
}

/// Headroom a joiner's admission keeps beyond the state and the prefill it
/// charges: the wider tier's activations, its logits row and its graph's
/// working set — what the steps after its prefill take.
const BATCH_MARGIN: u64 = 128 << 20;

fn gib(bytes: u64) -> f64 {
    mummu_num::f64_from_u64(bytes) / f64::from(1u32 << 30)
}

/// Whether `job`'s client hung up before it was admitted; if so, its request
/// is told so, and the job is the caller's to drop.
fn abandoned(job: &Job) -> bool {
    let gone = job.cancel.is_cancelled() || job.updates.is_closed();
    if gone {
        eprintln!(
            "[mummu-serve] decode thread: a request's client went away before it was admitted \
             — dropped without a prefill"
        );
        let _ = job.updates.send(Update::Done(Ok(Finish::Cancelled)));
    }
    gone
}

/// Said when an admission's prefill stopped because its client hung up.
fn note_stopped_prefill(prompt_tokens: usize) {
    eprintln!(
        "[mummu-serve] decode thread: a request's client went away during its prefill \
         ({prompt_tokens} prompt tokens) — stopped it"
    );
}

/// Send one batch event to its request; `false` when the request is gone.
fn deliver(tx: &tokio::sync::mpsc::UnboundedSender<Update>, e: Event) -> bool {
    let update = match e {
        Event::Token(t) => Update::Token(t),
        Event::Done(why) => Update::Done(Ok(why)),
    };
    tx.send(update).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_seams::device_thread_panic;

    const CUDA0: DeviceKey = DeviceKey::Cubecl {
        type_id: 0,
        index: 0,
    };
    const IGPU: DeviceKey = DeviceKey::Cubecl {
        type_id: 1,
        index: 0,
    };

    /// DSD-0-0's panic under the joiner's prefill, 2026-10-08 14:44:51Z.
    const JOINER_OOM: &str = "failed to reserve 71303168 bytes of device memory: out of device \
                              memory allocating 1045278720 bytes";

    /// An eager readback's report of a failed device (`mummu::decode::argmax_id`).
    const READBACK_ERR: &str = "argmax readback: ServerUnhealthy { errors: [\"The server is in \
                                an invalid state\"] }";

    /// The batch of 2026-10-08, replayed on the CPU: cubecl's out-of-memory
    /// on `DSD-0-0`, raised and swallowed there, under a call that returns
    /// `Ok` — the joiner's admission. The batch fails as a device failure,
    /// charged to the card whose thread failed and not the host its model
    /// also runs on, with the hook's text (which placement doubles ε̂ on);
    /// and the step that followed is never made. A failure on a device the
    /// batch does not use fails it too, charged there. An error that says
    /// the device failed is the device's on its own; one that does not is
    /// ordinary, and moves nothing.
    #[test]
    fn a_device_failure_cubecl_swallowed_under_a_call_fails_the_batch() {
        let _serial = crate::progress_serial_blocking();
        recovery::reset_for_tests();
        recovery::install_panic_hook();
        let used = [CUDA0, DeviceKey::Host];

        let stamp = recovery::fault_epoch();
        assert!(
            matches!(guarded(stamp, &used, || Ok::<_, String>(7)), Ok(7)),
            "a clean call is clean"
        );

        let admitted = guarded(stamp, &used, || {
            device_thread_panic("DSD-0-0", JOINER_OOM);
            Ok::<_, String>(Event::Done(Finish::Cancelled))
        });
        let Err(Failure::Device { cause, devices }) = admitted else {
            panic!("a call the device failed under was served as a clean one");
        };
        assert_eq!(devices, [CUDA0], "charged to the card, not the host");
        assert!(recovery::is_device_failure(&cause), "{cause}");
        assert!(cause.contains("out of device memory"), "{cause}");

        let mut stepped = false;
        let step = guarded(stamp, &used, || {
            stepped = true;
            Ok::<_, String>(Event::Done(Finish::Eos))
        });
        assert!(
            !stepped,
            "a model stamped before the fault was stepped again"
        );
        let Err(Failure::Device { cause, devices }) = step else {
            panic!("a model stamped before the fault was served");
        };
        assert_eq!(devices, [CUDA0]);
        assert!(cause.contains("out of device memory"), "{cause}");

        let stamp = recovery::fault_epoch();
        let raced = guarded(stamp, &[CUDA0], || {
            device_thread_panic("DSD-1-0", JOINER_OOM);
            Ok::<_, String>(())
        });
        let Err(Failure::Device { devices, .. }) = raced else {
            panic!("a fault on another device left a condemned model serving");
        };
        assert_eq!(devices, [IGPU], "charged to the device that failed");

        let stamp = recovery::fault_epoch();
        let read = guarded(stamp, &used, || Err::<(), _>(READBACK_ERR.to_owned()));
        let Err(Failure::Device { cause, devices }) = read else {
            panic!("an eager readback's device failure was taken for an ordinary error");
        };
        assert_eq!(devices, [CUDA0]);
        assert!(cause.contains("invalid state"), "{cause}");

        let wrong = guarded(stamp, &used, || {
            Err::<(), _>("the cached batcher is for another model".to_owned())
        });
        assert!(matches!(
            wrong,
            Err(Failure::Ordinary { payload: None, .. })
        ));
        let bug = guarded(stamp, &used, || -> Result<(), String> {
            panic!("index out of bounds: the len is 3 but the index is 7")
        });
        assert!(matches!(
            bug,
            Err(Failure::Ordinary {
                payload: Some(_),
                ..
            })
        ));
        assert_eq!(
            recovery::fault_epoch(),
            stamp,
            "an ordinary failure is no device's"
        );
        recovery::reset_for_tests();
    }

    /// A request whose client hung up while it waited to join a batch is
    /// dropped before anything is admitted — no prefill on the thread every
    /// live sequence waits on — and its generation is told it was
    /// cancelled, not that it failed.
    #[test]
    fn a_job_whose_client_hung_up_is_dropped_before_its_prefill() {
        let (updates, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let cancel = Cancel::default();
        cancel.cancel();
        let job = Job {
            prompt_ids: vec![1, 2, 3],
            max_tokens: 4,
            opts: SamplerOptions::greedy(),
            constraint: None,
            updates,
            joined: true,
            cancel,
        };
        assert!(
            Thread::default().admit(job).is_none(),
            "an abandoned job was handed back to wait for a slot"
        );
        assert!(
            matches!(rx.try_recv(), Ok(Update::Done(Ok(Finish::Cancelled)))),
            "the request was not told its generation was cancelled"
        );
    }

    /// The joiner of 2026-10-08, replayed from production's log: the Bonsai
    /// 27B fresh after a restart, planned for a 184-token probe with 36 of
    /// its 64 layers on a 16 GiB card (the solver's suffix, 28..64), took a
    /// 1040-token tool request into the probes' batch — charged 1.87 GiB of
    /// state against 2.48 GiB free — and the first prefill chunk's card
    /// half ran the card out of memory reserving a fresh 1 GiB page. Its
    /// prefill needs the two pages and ε̂ placement held back for the probe,
    /// which the state had already taken. Charged for both, it queues for
    /// the slot, where its own context is planned for. A probe still joins
    /// that placement, and the same prompt still joins the 28-layer
    /// placement the reload chose, with 4.35 GiB free.
    #[test]
    fn a_joiner_is_charged_for_the_prefill_it_runs_on_admission() {
        if mummu::decode::prefill_chunk_len() != 1024 {
            return; // the replay is of production's 1024-token chunks
        }
        let gib = |x: f64| mummu_num::trunc_u64(x * f64::from(1u32 << 30));
        // The Bonsai's linear-attention widths, from the projections its
        // load logged: [5120 x 10240] in, [6144 x 5120] out.
        let cfg = mummu::models::qwen35::Qwen35Config {
            d_inner: 6144,
            n_v_heads: 48,
            ..super::super::cfg_27b_for_tests()
        };
        let card = 16_376u64 << 20;
        let prefill = |on_card: std::ops::Range<usize>, prompt, residual| {
            super::super::placement::prefill_working_set(&cfg, on_card, prompt, card, residual)
        };

        let incident = CardCharge {
            state: gib(1.87) - BATCH_MARGIN,
            prefill: prefill(28..64, 1040, gib(0.65)),
            free: gib(2.48),
        };
        assert!(
            incident.state + BATCH_MARGIN <= incident.free,
            "the state alone fit, which is how it was admitted"
        );
        assert!(
            incident.prefill >= 2 * (card / 16),
            "a 1024-row chunk takes two whole pool pages"
        );
        assert!(
            matches!(judge(incident), Charge::Over(_)),
            "admitted again: {incident:?}"
        );

        let probe = CardCharge {
            state: gib(0.26) - BATCH_MARGIN,
            prefill: prefill(28..64, 26, gib(0.65)),
            free: gib(2.61),
        };
        assert!(
            matches!(judge(probe), Charge::Fits(_)),
            "a short prompt no longer joins: {probe:?}"
        );

        let after_reload = CardCharge {
            state: gib(0.77) - BATCH_MARGIN,
            prefill: prefill(36..64, 1040, gib(1.03)),
            free: gib(4.35),
        };
        assert!(
            matches!(judge(after_reload), Charge::Fits(_)),
            "the long prompt no longer joins a placement with room for it: {after_reload:?}"
        );
    }
}
