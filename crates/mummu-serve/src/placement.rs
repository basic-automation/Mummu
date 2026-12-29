//! The serve side of placement. Where a model's weights run, and at which
//! precision, is the library's to decide, for every model alike
//! ([`mummu::onboard::place`]: a GGUF, a pack, their trunk and their experts).
//! This module tells it what only a server knows, and does what a move asks
//! of the server:
//!
//! - **Before a request**, holding the model: the context it will hold and
//!   the vision tower it may load, so weights go home first when the card
//!   lacks the room ([`before_request`]).
//! - **Every 2 s**, when nobody holds the model ([`tick`]): how much slower
//!   other programs make each device, averaged over ten minutes; and whether
//!   one of them is using the card's compute. The card is then given away
//!   whole and taken back once it is free. The library follows the card's
//!   room and the traffic between those looks.
//! - **After a failure**: a card that ran out of memory keeps more free from
//!   the next load on ([`note_device_failure`]).
//! - **After any move**: what was recorded over the weights goes
//!   ([`weights_moved`]).
//!
//! It also answers what else may still go on the card beside the model
//! ([`free_for_new`]: a retrieval model, a request joining a batch), from the
//! driver's global reading, our own allocator's, and a guard for what other
//! programs may take next:
//!
//! ```text
//!   ambient   A = used − reserved         everything not ours
//!   guard     G = Watermark(A)            (1−α)-quantile envelope + slack,
//!                                         ×1.5 per allocation failure
//!   free        = total − G − reserved
//!
//! `reserved`, not `in_use`: pages our pool freed but still holds are not
//! room a large new allocation can count on (they come back in the sizes
//! they were taken in), and counting them is how a second tenant's load
//! died reserving a page the arithmetic said was free.
//! ```

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mummu::onboard::place;
use mummu_num::f64_from_usize;

use super::{BackendChoice, Loaded, SLOT, device_of};

/// How often the idle watch looks. Two seconds: a co-tenant that starts
/// wanting the card (a game launching) is answered within a tick of `sysmon`
/// deciding so, and the guard is fed at this cadence (see [`GUARD_PERIOD`]).
const TICK: Duration = Duration::from_secs(2);
/// The guard is fed at most this often, so its window is a TIME window.
const GUARD_PERIOD: Duration = Duration::from_secs(2);
/// How long a resident vision tower may sit unused before its VRAM goes back
/// to weights: the retrieval models' bound, for the same reason
/// ([`super::retrieval::IDLE`]).
const TOWER_IDLE: Duration = Duration::from_secs(600);
/// Bound on the NVML read (the driver can wedge; see `status`).
const READ_BUDGET: Duration = Duration::from_millis(500);

// ---------------------------------------------------------------------------
// Measurements
// ---------------------------------------------------------------------------

/// One reading of the accelerator, our own share separated out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Card {
    pub total: u64,
    pub used: u64,
    /// cubecl pool: bytes it has taken from the driver.
    pub reserved: u64,
    /// cubecl pool: bytes live tensors hold.
    pub in_use: u64,
}

/// Our pool on `backend`'s device. Asked of the device server, so it waits
/// behind queued work — callers hold the model slot, where nothing is queued.
fn pool(backend: BackendChoice) -> (u64, u64) {
    device_of(backend).memory_pool_usage().map_or((0, 0), |u| {
        (u.bytes_reserved, u.bytes_in_use.min(u.bytes_reserved))
    })
}

/// The card, if anything on this machine reports it.
///
/// NVML first (global used/free, every process). Without it — a machine
/// with no NVIDIA driver — the adapter inventory gives the total, and
/// "used" is only what we can see of ourselves; the guard's floor and slack
/// are then the whole margin, which is the most any machine without a
/// reading can honestly do.
pub(super) fn card(backend: BackendChoice) -> Option<Card> {
    if backend == BackendChoice::Cpu {
        return None;
    }
    let (reserved, in_use) = pool(backend);
    if let Some(m) = crate::status::vram_reading(READ_BUDGET) {
        Some(Card {
            total: m.total,
            used: m.used.max(reserved),
            reserved,
            in_use,
        })
    } else {
        let total = mummu::backend::inventory()
            .gpus
            .iter()
            .filter_map(|g| g.vram_bytes)
            .max()?;
        Some(Card {
            total,
            used: reserved,
            reserved,
            in_use,
        })
    }
}

/// The chance-constrained guard on ambient VRAM (SPEC 3), fed once per
/// [`GUARD_PERIOD`] (a call inside the period reads the current guard).
fn guard(ambient: u64) -> u64 {
    use mummu::schedule::watermark::{Watermark, WatermarkConfig};
    static WM: Mutex<Option<(Watermark, Option<Instant>)>> = Mutex::new(None);
    let mut g = WM.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (wm, fed) = g.get_or_insert_with(|| {
        (
            Watermark::new(WatermarkConfig {
                floor_bytes: 1 << 30,
                frag_slack_bytes: 512 << 20,
                // A minute of 2 s samples, and half a minute of quiet before
                // any shrink: covers a co-tenant's bursts within that minute
                // (a game streaming textures, a browser tab), and gives the
                // card back about a minute after one leaves. Was ten
                // minutes, which left a card a game had quit idle for ten
                // minutes — the opposite of using all the excess.
                window: 30,
                hysteresis_window: 15,
                ..WatermarkConfig::default()
            }),
            None,
        )
    });
    let out = if fed.is_some_and(|t| t.elapsed() < GUARD_PERIOD) {
        wm.guard_bytes().max(ambient)
    } else {
        *fed = Some(Instant::now());
        feed_guard(wm, ambient)
    };
    drop(g);
    out
}

/// One observation into the watermark, and the guard it now asks for.
fn feed_guard(wm: &mut mummu::schedule::watermark::Watermark, ambient: u64) -> u64 {
    wm.observe_ambient(ambient);
    // Taken, not read: a breach is one piece of evidence, and reading the
    // flag on every poll would boost the guard 1.5x per poll until the next
    // generation cleared it.
    if super::ALLOC_FAILED.swap(false, std::sync::atomic::Ordering::SeqCst) {
        wm.breach();
    }
    wm.guard_bytes().max(ambient)
}

/// Bytes our own pool handed back that the driver may not have returned to
/// the card yet, and the ambient reading from just before it handed them
/// back. See [`ambient`].
#[derive(Debug, Clone, Copy)]
struct InFlight {
    bytes: u64,
    ambient_before: u64,
    since: Instant,
}

/// The previous reading's `reserved`, and the ambient it produced.
static LAST_READING: Mutex<Option<(u64, u64)>> = Mutex::new(None);

/// Bytes released but possibly not yet reclaimed by the driver.
static IN_FLIGHT: Mutex<Option<InFlight>> = Mutex::new(None);

/// How long the driver may hold pages our pool released. A reading still
/// high after this is a co-tenant, not us, and is believed in full.
const RELEASE_SETTLE: Duration = Duration::from_secs(30);

/// The smallest drop in `reserved` worth correcting for. Below it the
/// correction is inside the noise of an NVML sample and only costs guard.
const RELEASE_FLOOR: u64 = 256 << 20;

/// `A = used − reserved`, corrected for bytes we just gave back.
///
/// The raw subtraction is right only while our pool and the driver agree
/// about what we hold. They disagree for seconds after a drop: the pool
/// reports `reserved` down immediately, the driver keeps the pages
/// attributed to this process until it reclaims them, and every one of those
/// bytes then reads as somebody else's. Measured 2026-09-23 on both 27Bs —
/// ambient read 12.1 GiB directly after a model drop on a box whose desktop
/// ambient is 3.1-3.3 GiB. That reading is not merely wrong once: the guard
/// is an envelope with a 120-sample window, so ONE post-drop sample holds the
/// guard above 12 GiB for ten minutes, the reload that follows fits nothing
/// on the card ("nothing fits everywhere", 0/64 layers), and the next drop
/// re-feeds it. That is the recovery loop, and this is where it starts.
///
/// So a fall in `reserved` is treated as ours-in-flight rather than as
/// somebody else's arrival: for [`RELEASE_SETTLE`] the reading is credited
/// back by at most what we released, and never below the ambient observed
/// before we released it. Growth beyond `ambient_before + released` is still
/// believed immediately — the guard's "up at once" property survives, it is
/// only the bytes we can account for as our own that stop counting twice.
fn ambient(c: &Card) -> u64 {
    let mut last = LAST_READING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut flight = IN_FLIGHT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    correct_ambient(c, &mut last, &mut flight, Instant::now())
}

/// [`ambient`] with its state passed in: the whole rule, no globals, so the
/// sequences that matter (a drop, a slow reclaim, a co-tenant arriving during
/// one) can be written down as tests.
///
/// `last` is `(reserved, ambient)` from the previous reading; `flight` is the
/// open credit window, if any. Both are updated in place.
fn correct_ambient(
    c: &Card,
    last: &mut Option<(u64, u64)>,
    flight: &mut Option<InFlight>,
    now: Instant,
) -> u64 {
    let raw = c.used.saturating_sub(c.reserved);

    // A pool that shrank by a real amount: open (or refresh) the window.
    if let Some((prev_reserved, prev_ambient)) = *last
        && prev_reserved >= c.reserved.saturating_add(RELEASE_FLOOR)
    {
        let released = prev_reserved - c.reserved;
        let carried = flight
            .filter(|f| now.duration_since(f.since) < RELEASE_SETTLE)
            .map_or(0, |f| f.bytes);
        *flight = Some(InFlight {
            bytes: released.saturating_add(carried),
            ambient_before: prev_ambient,
            since: now,
        });
    }

    let corrected = match *flight {
        Some(f) if now.duration_since(f.since) < RELEASE_SETTLE => {
            // What the driver has NOT given back yet: never more than we
            // released, and never so much that the reading falls below the
            // ambient we trusted before releasing.
            let outstanding = raw.saturating_sub(f.ambient_before).min(f.bytes);
            if outstanding == 0 {
                // Settled early: the card is back where it was.
                *flight = None;
            } else {
                // Shrink the credit as pages come back, so a co-tenant that
                // arrives mid-window is not hidden by a stale entitlement.
                *flight = Some(InFlight {
                    bytes: outstanding,
                    ..f
                });
            }
            raw - outstanding
        }
        _ => {
            *flight = None;
            raw
        }
    };

    assert!(corrected <= raw, "the correction only ever credits back");
    debug_assert!(
        flight.is_none_or(|f| corrected >= f.ambient_before.min(raw)),
        "the correction never reads below the last trusted ambient"
    );
    *last = Some((c.reserved, corrected));
    corrected
}

/// Is another process using the card's compute right now (`sysmon`'s
/// hysteresis decided so)? Then the card is theirs: no layer stays on it,
/// nothing new goes onto it, and our work runs on the host — where it only
/// ever gets idle cycles (`sysmon::install_compute_pool`).
pub(super) fn gpu_yielded() -> bool {
    crate::sysmon::pressure().gpu == crate::sysmon::Yield::Yield
}

/// `K = total − G`: what this process may occupy on the card.
pub(super) fn capacity(c: &Card) -> u64 {
    c.total.saturating_sub(guard(ambient(c)))
}

/// Free on `backend` for something beside the chat model's weights (a
/// retrieval model, a request joining a batch): `K − reserved − V_pending`.
/// Against `reserved` — every byte our pool holds from the driver, live
/// tensors and freed pages alike — not `in_use`: the slack between them
/// reads as room only until a large allocation needs a page of a size the
/// pool is not holding, which is the load that died (pool-slack item).
pub(super) fn free_for_new(backend: BackendChoice) -> u64 {
    // A co-tenant is using the card's compute: nothing new goes there.
    if gpu_yielded() {
        return 0;
    }
    let Some(c) = card(backend) else {
        return 0;
    };
    free_bytes(capacity(&c), &c, super::VISION_RESERVE.load(std::sync::atomic::Ordering::SeqCst))
}

/// [`free_for_new`]'s arithmetic, pure: capacity less everything our pool
/// holds, less what is promised elsewhere.
fn free_bytes(capacity: u64, c: &Card, promised: u64) -> u64 {
    capacity.saturating_sub(c.reserved).saturating_sub(promised)
}

/// The last placement view taken, and when: what the status object carries.
///
/// Placement used to be visible only as log lines. The status poll cannot
/// take this reading itself — it would wait on the model slot behind a
/// generation, and on the pool behind queued device work — so the reading
/// is taken where the model is already held (the idle [`tick`], and
/// [`before_request`]) and retained here. A generation therefore shows the
/// placement it started with, with its age beside it, rather than a blank
/// or a stall.
static VIEW: Mutex<Option<(Instant, serde_json::Value)>> = Mutex::new(None);

/// Take the placement view of the held model `m`, for [`VIEW`]. A model
/// placement does not move clears it: there is no placement to show.
fn refresh_view(m: &Loaded) {
    let view = place::view(&m.lm.graph).map(|v| {
        let card = card(m.backend).map(|c| {
            let ambient = ambient(&c);
            let guard = guard(ambient);
            serde_json::json!({
                "total": c.total, "used": c.used, "ambient": ambient,
                "guard": guard, "capacity": c.total.saturating_sub(guard),
                "reserved": c.reserved, "in_use": c.in_use,
                // What our pool holds empty: taken from the driver, held by
                // no tensor. The residual the capacity arithmetic cannot
                // spend and the log never named.
                "residual": c.reserved.saturating_sub(c.in_use),
            })
        });
        serde_json::json!({
            "arm": v.arm, "hosted": v.hosted,
            "parts_held": v.parts_held, "parts": v.parts,
            "rows_whole": v.rows_whole, "rows": v.rows, "slots": v.slots,
            "hit_rate": (v.hit_rate * 1000.0).round() / 1000.0,
            "held_bytes": v.held_bytes, "reserve_bytes": v.reserve_bytes,
            "room_bytes": v.room_bytes, "keep_free_bytes": v.keep_free_bytes,
            "levels": v.levels.iter().map(|(there, level, n)| serde_json::json!({
                "side": if *there { "accelerator" } else { "host" }, "level": level, "parts": n,
            })).collect::<Vec<_>>(),
            "last_hold": v.last_hold,
            "card": card,
        })
    });
    *VIEW.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = view.map(|v| (Instant::now(), v));
}

/// The retained placement view for the status object, with its age in
/// seconds; `null` when no placed model has been looked at.
pub(super) fn view_json() -> serde_json::Value {
    let slot = VIEW.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match &*slot {
        Some((at, v)) => {
            let mut v = v.clone();
            v["age_s"] = serde_json::json!((at.elapsed().as_secs_f64() * 10.0).round() / 10.0);
            v
        }
        None => serde_json::Value::Null,
    }
}

/// When the vision tower was last used, for [`TOWER_IDLE`].
static TOWER_USED: Mutex<Option<Instant>> = Mutex::new(None);

pub(super) fn note_tower_use() {
    *TOWER_USED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Instant::now());
}

// ---------------------------------------------------------------------------
// How loaded the devices are
// ---------------------------------------------------------------------------

/// The least share of a device we plan on having. Below it the device is as
/// good as gone, and a smaller number would only make the solver's
/// arithmetic explode.
const MIN_FREE_SHARE: f64 = 0.02;

/// How a device's speed falls with the share of it that is free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scaling {
    /// A co-tenant's kernels time-slice the card: half the time, half the
    /// speed.
    TimeSliced,
    /// The host GEMV is DRAM-bound, so fewer cores lose less than their
    /// share — measured on the reference box (in-situ ANOVA, SPEC P1.1):
    /// 4 / 8 / 16 threads read 26.3 / 30 / 37.4 GB/s, i.e. a quarter of the
    /// cores keeps 70 % of the speed. The square root is the simple curve
    /// through those points (0.50 / 0.71 / 1.0 against 0.70 / 0.80 / 1.0)
    /// that still errs slow — the safe side for a host that is being
    /// claimed by someone else.
    MemoryBound,
}

impl Scaling {
    fn speed(self, free: f64) -> f64 {
        let free = free.clamp(MIN_FREE_SHARE, 1.0);
        match self {
            Self::TimeSliced => free,
            Self::MemoryBound => free.sqrt(),
        }
    }

    /// How many times longer a byte takes with only `free` of the device.
    fn slowdown(self, free: f64) -> f64 {
        1.0 / self.speed(free)
    }
}

/// How far back the load that prices the two devices is averaged. A move
/// uploads or re-reads weights for seconds to minutes and pays off over the
/// hours the model then serves, while other programs take most of the cores
/// or the card and give them back every 30-60 s: priced on the last few
/// seconds, the live 27B made 72 layer moves in its first 70 minutes
/// (2026-10-02), each chasing load that had moved on. The mean is of the
/// slowdown, the expected cost of a byte, not the slowdown of the mean share,
/// which flatters a device that is busy half the time.
const SETTLE_WINDOW: Duration = Duration::from_secs(600);

/// Timestamped readings over the last [`SETTLE_WINDOW`], oldest first.
#[derive(Debug)]
struct Window<T>(VecDeque<(Instant, T)>);

impl<T: Copy> Window<T> {
    const fn new() -> Self {
        Self(VecDeque::new())
    }

    fn push(&mut self, at: Instant, v: T) {
        while self
            .0
            .front()
            .is_some_and(|&(t, _)| at.saturating_duration_since(t) > SETTLE_WINDOW)
        {
            self.0.pop_front();
        }
        self.0.push_back((at, v));
    }

    fn values(&self) -> impl Iterator<Item = T> + '_ {
        self.0.iter().map(|&(_, v)| v)
    }
}

impl Window<f64> {
    fn mean(&self) -> Option<f64> {
        let n = self.0.len();
        (n > 0).then(|| self.values().sum::<f64>() / f64_from_usize(n))
    }
}

/// How much slower other programs made each device lately (see
/// [`SETTLE_WINDOW`]).
#[derive(Debug)]
struct Settle {
    /// How many times slower the host ran, sample by sample.
    host: Window<f64>,
    /// The same for the card, while it was ours: a yielded card is given
    /// away whole, which is not a matter of speed.
    card: Window<f64>,
}

impl Settle {
    const fn new() -> Self {
        Self { host: Window::new(), card: Window::new() }
    }

    /// One sample of the machine's free shares.
    fn observe(&mut self, at: Instant, p: &crate::sysmon::Pressure) {
        self.host.push(at, Scaling::MemoryBound.slowdown(p.cpu_free));
        if p.gpu != crate::sysmon::Yield::Yield {
            self.card.push(at, Scaling::TimeSliced.slowdown(p.gpu_free));
        }
    }

    /// The settled slowdowns, `[host, card]` (1: nothing seen yet).
    fn slowdowns(&self) -> [f64; 2] {
        [&self.host, &self.card].map(|w| w.mean().unwrap_or(1.0))
    }
}

static SETTLE: Mutex<Settle> = Mutex::new(Settle::new());

// ---------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------

/// Moves of the resident model's weights so far: a captured graph records
/// the buffers it read, so one recorded before a move must not be replayed
/// after it (see `decoder`).
static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The current weight-move count (see [`EPOCH`]).
pub(super) fn epoch() -> u64 {
    EPOCH.load(std::sync::atomic::Ordering::SeqCst)
}

/// Weights of the resident model are on another device now: what was
/// recorded over them, and state kept from earlier requests, goes.
fn weights_moved(m: &mut Loaded) {
    EPOCH.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    super::decoder::release();
    m.reuse.forget();
    m.racing.restart();
}

/// Whether an idle-time race holds the model slot now.
static RACING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn racing() -> bool {
    RACING.load(std::sync::atomic::Ordering::SeqCst)
}

/// Longest stretch of launch races between two looks at the machine.
const SETTLE_SLICE: Duration = Duration::from_secs(5);

/// How long nobody has wanted the model when a race may start that cannot give
/// way for seconds. Long enough that a chat's next message is unlikely to land
/// on it; the other races do not wait for it.
const QUIET: Duration = Duration::from_secs(20);

/// How long a race may wait for [`QUIET`] before it runs in any gap where
/// nobody wants the model now. A chat that never leaves 20 s idle would
/// otherwise keep first prompts on the slower default route for the whole
/// session; the races give way between their pieces, so an aged race costs
/// a following message at most one piece, not the race.
const RACE_AGE: Duration = Duration::from_secs(300);

/// When each quiet-gated race was first seen waiting.
static LONG_WAITING: Mutex<Option<Instant>> = Mutex::new(None);
static KNOBS_WAITING: Mutex<Option<Instant>> = Mutex::new(None);
static BATCH_WAITING: Mutex<Option<Instant>> = Mutex::new(None);

/// May a quiet-gated race start? Quiet for [`QUIET`], or waiting since
/// `since` for [`RACE_AGE`] with nobody wanting the model now. `since`
/// clears when nothing is pending, so the age is of this wait, not an
/// earlier one.
fn quiet_or_aged(since: &Mutex<Option<Instant>>, pending: bool) -> bool {
    aged(&mut since.lock().unwrap_or_else(std::sync::PoisonError::into_inner), pending, super::Wanted::nobody_for(QUIET), super::Wanted::any(), Instant::now())
}

fn aged(since: &mut Option<Instant>, pending: bool, quiet: bool, wanted: bool, now: Instant) -> bool {
    if !pending {
        *since = None;
        return false;
    }
    let first = *since.get_or_insert(now);
    quiet || (!wanted && now.duration_since(first) >= RACE_AGE)
}

/// When the launch races running now give way whatever else happens.
static SLICE_END: Mutex<Option<Instant>> = Mutex::new(None);

fn give_way() -> bool {
    super::Wanted::any() || SLICE_END.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some_and(|t| Instant::now() >= t)
}

/// What the model's requests left to be raced, on the resident model nobody
/// wants now: first how the kernels it met launch ([`mummu::nn::launch`]),
/// then how many rows of a prompt it walks at a time, then a piece of the
/// captured-step race, so that these compare kernels as they stay. All give
/// way once somebody wants the model: between two variants of a kernel or two
/// prompts, at the next token of a decode.
fn race(m: &mut Loaded) {
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            RACING.store(false, std::sync::atomic::Ordering::SeqCst);
        }
    }
    use mummu::nn::launch;
    let guessed = place::retime_due(&m.lm.graph);
    if m.racing.is_empty() && !launch::waiting() && !guessed {
        return;
    }
    RACING.store(true, std::sync::atomic::Ordering::SeqCst);
    let _done = Done;
    if super::Wanted::any() {
        return;
    }
    // Where its weights are comes first: what follows is timed on that.
    if guessed && super::Wanted::nobody_for(QUIET) {
        let _work = crate::sysmon::DeviceWork::enter();
        super::decoder::release();
        if mummu::home::HOME.run(|| place::retime(&mut m.lm.graph, &super::Wanted::any)) {
            weights_moved(m);
            return;
        }
    }
    if launch::waiting() {
        let room = free_for_new(m.backend);
        let _work = crate::sysmon::DeviceWork::enter();
        *SLICE_END.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Instant::now() + SETTLE_SLICE);
        let quiet = quiet_or_aged(&LONG_WAITING, launch::waiting_long());
        let s = mummu::home::HOME.run(|| launch::settle(room, quiet, give_way));
        if s.raced > 0 {
            eprintln!("[mummu-serve] {} kernel launch shapes raced{}", s.raced, if s.done { ", none left" } else { "" });
        }
        if s.changed {
            // What was recorded launches as before; what the model computed
            // still holds.
            super::decoder::release();
            mummu::home::HOME.run(|| m.lm.graph.forget_recorded());
        }
        if !s.done {
            return;
        }
    }
    // The settings of its kernels next: a run of a prompt takes seconds, and
    // all of them minutes. The timing above comes first for a while
    // ([`place::Patience`]); the races below go piece by piece.
    let looks = place::guessed(&m.lm.graph);
    let turn = |k: &mummu::auto::KnobTuning| place::Patience::SERVED.turn(looks, k.again(), Instant::now());
    let knobs_quiet = quiet_or_aged(&KNOBS_WAITING, m.racing.knobs.is_some());
    if let Some(knobs) = m.racing.knobs.take_if(|k| knobs_quiet && turn(k).is_some() && k.ready()) {
        let slice = turn(&knobs).flatten();
        *SLICE_END.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = slice.map(|d| Instant::now() + d);
        let _work = crate::sysmon::DeviceWork::enter();
        // What was recorded ran the settings of then.
        super::decoder::release();
        let done = mummu::home::HOME.run(|| {
            m.lm.graph.forget_recorded();
            knobs.run(&mut m.lm.graph, give_way)
        });
        match done {
            Ok(Some(_)) => {
                // Kept state may be of another layout than new state now.
                m.reuse.forget();
                let again = knobs.again();
                eprintln!("[mummu-serve] kernel settings raced{}", if again { ", some to be again: the machine got busy" } else { "" });
                m.racing.knobs = again.then_some(knobs);
            }
            Ok(None) => m.racing.knobs = Some(knobs),
            Err(e) => eprintln!("[mummu-serve] kernel settings not raced: {e}"),
        }
        return;
    }
    // One walk of a wide piece can take a second, more on the host: only
    // on a model left alone since its last answer (a request loads it and
    // wants it until then), or one whose race has waited [`RACE_AGE`] for
    // such a gap — a busy chat's long prompts do not stay on the default
    // piece size for the whole session.
    let batch_quiet = quiet_or_aged(&BATCH_WAITING, m.racing.batch.is_some());
    if let Some(batch) = m.racing.batch.as_mut().filter(|b| batch_quiet && b.ready()) {
        let _work = (m.backend != BackendChoice::Cpu).then(crate::sysmon::DeviceWork::enter);
        match mummu::home::HOME.run(|| batch.advance(&m.lm.graph, &super::Wanted::any)) {
            // Another look first: the kernels it met may have races waiting.
            Ok(None) => return,
            Ok(Some(n)) => {
                let again = batch.again();
                eprintln!("[mummu-serve] prompts are walked up to {n} rows at a time{}", if again { ", to be raced again: the machine got busy" } else { "" });
                if again {
                    return;
                }
            }
            Err(e) => eprintln!("[mummu-serve] prompt batch race dropped: {e}"),
        }
        m.racing.batch = None;
        return;
    }
    let Some(tuning) = &mut m.racing.step else { return };
    let _work = crate::sysmon::DeviceWork::enter();
    match mummu::home::HOME.run(|| tuning.advance(&m.lm.graph, &super::Wanted::any)) {
        Ok(None) => {}
        Ok(Some(v)) => {
            eprintln!("[mummu-serve] static decode step {} from the next request on", if v.on { "on" } else { "off" });
            m.racing.step = None;
        }
        Err(e) => {
            eprintln!("[mummu-serve] static decode race dropped: {e}");
            m.racing.step = None;
        }
    }
}

/// What goes on in the background for a loaded model, and ends with it: the
/// races its requests left waiting, and the tune on a copy of its weights.
#[derive(Debug)]
pub(super) struct Background {
    /// The weights' ([`mummu::auto::file_id`]).
    pub(super) id: String,
}

impl Drop for Background {
    fn drop(&mut self) {
        mummu::home::HOME.run(mummu::nn::launch::forget);
        mummu::init::cancel(&self.id);
        // The model went before this, and freed host memory with it.
        mummu::flex::give_back();
    }
}

/// The weights' id and device of the last load, for a failure that leaves no
/// model to ask.
static LOADED: Mutex<Option<(String, BackendChoice)>> = Mutex::new(None);

/// The weights `id` are being loaded onto `backend`.
pub(super) fn loading(id: &str, backend: BackendChoice) {
    *LOADED.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((id.to_owned(), backend));
}

/// A device failed under a load or a generation. Out of memory: the guard
/// counts a breach, and the reload that follows keeps more of the card free
/// instead of repeating the failure, a restart's too
/// ([`place::out_of_memory`]).
pub(super) fn note_device_failure(cause: &str) {
    if !cause.contains("out of device memory") {
        return;
    }
    super::ALLOC_FAILED.store(true, std::sync::atomic::Ordering::SeqCst);
    let last = LOADED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    if let Some((id, backend)) = last.filter(|(_, b)| *b != BackendChoice::Cpu) {
        place::out_of_memory(&id, &device_of(backend));
    }
}

/// Before a generation, holding the model: make room for THIS request, its
/// context and its image, when the weights leave too little beside them.
pub(super) fn before_request(m: &mut Loaded, ctx: usize, needs_tower: bool) {
    if m.backend == BackendChoice::Cpu {
        return;
    }
    let tower = if needs_tower && !super::tower_resident() { super::VISION_RESERVE.load(std::sync::atomic::Ordering::SeqCst) } else { 0 };
    // A move streams weights onto and off the card: our GPU use, not a
    // co-tenant's (see `crate::sysmon`).
    let _work = crate::sysmon::DeviceWork::enter();
    if mummu::home::HOME.run(|| place::before_request(&mut m.lm.graph, ctx, tower)) {
        weights_moved(m);
    }
    refresh_view(m);
}

/// One idle look at a model nobody holds: give the card away or take it back,
/// tell the library how loaded the devices are, and let it follow both.
/// Whether weights moved.
fn follow(m: &mut Loaded, yielded: bool) -> bool {
    let [host, card] = SETTLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).slowdowns();
    let g = &mut m.lm.graph;
    mummu::home::HOME.run(|| {
        place::limit(g, if yielded { 0 } else { u64::MAX });
        place::pressed(g, host, card);
        if !place::due(g) {
            return false;
        }
        // Ours, not a co-tenant's; only now, or every look would hide what
        // others do on the card in that second.
        let _work = crate::sysmon::DeviceWork::enter();
        place::after_request(g)
    })
}

/// One idle look: drop what sits unused on the card, and have the model's
/// weights follow the machine if nobody holds it.
fn tick() {
    let pressure = crate::sysmon::pressure();
    SETTLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).observe(Instant::now(), &pressure);
    // Idle retrieval models: theirs goes back too (see `crate::retrieval`).
    crate::retrieval::drop_idle();
    // A co-tenant using the card's compute gets all of it: retrieval models
    // leave it now, and the chat model's weights below.
    let yielded = gpu_yielded();
    // Retrieval models follow the same machine: home while the card is
    // yielded or the chat model's, back onto spare room when it is not.
    let [host, card] = SETTLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).slowdowns();
    crate::retrieval::follow(yielded, host, card);
    if yielded {
        crate::retrieval::evict_from_accelerator();
        // The decode thread's batch stops admitting (its live sequences
        // finish, and the slot comes free for the moves below) and its
        // cached graphs and state leave the card.
        super::decoder::release();
    }
    // A model placement does not move changes hands whole: unloaded, so its
    // next request loads it where the plan then says.
    let mut move_whole: Option<&'static str> = None;
    // Idle tower: its VRAM goes back to weights.
    let idle_tower = TOWER_USED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some_and(|t| t.elapsed() > TOWER_IDLE);
    let mut failure: Option<(String, BackendChoice, String)> = None;
    let _ = SLOT.try_with_mut(|key, m: &mut Loaded| {
        refresh_view(m);
        if idle_tower && super::drop_tower() {
            *TOWER_USED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            mummu::backend::return_memory(&device_of(m.backend));
            eprintln!(
                "[mummu-serve] placement: vision tower idle for {}s — its VRAM goes back to weights",
                TOWER_IDLE.as_secs()
            );
        }
        if !yielded && m.exiled {
            move_whole = Some("the GPU is free again");
            return;
        }
        if m.backend == BackendChoice::Cpu {
            // Nothing moves, but it has races of its own.
            if !m.racing.is_empty()
                && let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| race(m)))
            {
                failure = Some((key.display().to_string(), m.backend, crate::recovery::payload_text(&*p)));
            }
            return;
        }
        if place::held(&m.lm.graph).is_none() {
            move_whole = yielded.then_some("another process is using the GPU's compute");
            if !yielded && let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| race(m))) {
                failure = Some((key.display().to_string(), m.backend, crate::recovery::payload_text(&*p)));
            }
            return;
        }
        let look = |m: &mut Loaded| {
            let moved = follow(m, yielded);
            if !moved && !yielded {
                race(m);
            }
            moved
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| look(m))) {
            Ok(true) => weights_moved(m),
            Ok(false) => {}
            Err(p) => failure = Some((key.display().to_string(), m.backend, crate::recovery::payload_text(&*p))),
        }
    });
    if let Some(why) = move_whole {
        let _ = super::evict_for_placement(why);
    }
    // A panic mid-move leaves the model half on each device: it is not
    // servable. Decide it as a device failure and drop the model, so the next
    // request reloads it whole.
    if let Some((model, backend, message)) = failure {
        eprintln!(
            "[mummu-serve] placement: a move failed — dropping the model: {message}"
        );
        note_device_failure(&message);
        let _ = crate::recovery::record_failure(
            &model,
            &[super::device_key(backend)],
            &crate::recovery::summarize(&message),
        );
        if SLOT.clear() {
            mummu::progress::evicted();
        }
    }
}

/// Start the idle watch. One per process.
pub(super) fn spawn_watch() {
    static STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if STARTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    // The watch races them: see [`race`].
    mummu::nn::launch::race_later(true);
    eprintln!(
        "[mummu-serve] placement watch: every {}s — weights and their precisions follow the card",
        TICK.as_secs()
    );
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(TICK);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let _ = tokio::task::spawn_blocking(tick).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool-slack arithmetic: freed-but-held pages are not room. With
    /// 7.7 GiB held of which 4.4 is live (the measured retrieval case),
    /// what is free beside a 12 GiB capacity is 4.3 GiB, not 7.6.
    #[test]
    fn free_counts_what_the_pool_holds_not_what_is_live() {
        let gib = 1 << 30;
        let c = Card { total: 16 * gib, used: 11 * gib, reserved: 77 * gib / 10, in_use: 44 * gib / 10 };
        assert_eq!(free_bytes(12 * gib, &c, 0), 12 * gib - 77 * gib / 10);
        assert_eq!(free_bytes(12 * gib, &c, gib), 11 * gib - 77 * gib / 10);
        assert_eq!(free_bytes(7 * gib, &c, 0), 0, "held past capacity: nothing is free");
    }

    fn turn(looks: Option<place::Looks>, picked: bool, now: Instant) -> Option<Option<Duration>> {
        place::Patience::SERVED.turn(looks, picked, now)
    }

    /// Minutes an idle server gives to the timing of its weights and to the
    /// settings' race, which takes `needs` of them, on a machine that is
    /// `busy` in some; a slice loses its first half minute. Ends with both
    /// done or after `until`. In the order of [`race`].
    fn idle(busy: impl Fn(u64) -> bool, needs: u64, until: u64) -> (Option<u64>, Option<u64>, Vec<u64>) {
        let t0 = Instant::now();
        let (mut looks, mut s, mut left) = (Some(place::Looks::default()), 0, needs * 60);
        let (mut timed, mut raced, mut slices) = (None, None, Vec::new());
        while s < until * 60 && (timed.is_none() || raced.is_none()) {
            let now = t0 + Duration::from_secs(s);
            if let Some(l) = looks.as_mut().filter(|l| l.due(now)) {
                l.take(now);
                if !busy(s / 60) {
                    (looks, timed) = (None, Some(s / 60));
                }
            }
            if let Some(slice) = turn(looks, raced.is_some(), now).filter(|_| raced.is_none()) {
                let gone = slice.map_or(left + 30, |d| d.as_secs().min(left + 30));
                slices.push(gone / 60);
                left -= gone.saturating_sub(30).min(left);
                s += gone;
                raced = (left == 0).then_some(s / 60);
            }
            s += 2;
        }
        (timed, raced, slices)
    }

    /// A quiet-gated race starts after 20 s idle, or after waiting
    /// [`RACE_AGE`] in a chat that never leaves such a gap — but never
    /// while somebody wants the model, and the age restarts with each wait.
    #[test]
    fn a_race_that_never_gets_quiet_still_runs() {
        let t0 = Instant::now();
        let mut since = None;
        assert!(!aged(&mut since, true, false, false, t0), "just noted, not quiet");
        assert!(!aged(&mut since, true, false, false, t0 + RACE_AGE - Duration::from_secs(1)));
        assert!(aged(&mut since, true, false, false, t0 + RACE_AGE), "aged out in a gap");
        assert!(!aged(&mut since, true, false, true, t0 + RACE_AGE), "but not over a request");
        assert!(aged(&mut since, true, true, false, t0), "quiet needs no age");
        assert!(!aged(&mut since, false, true, false, t0 + RACE_AGE) && since.is_none(), "done clears the wait");
        assert!(!aged(&mut since, true, false, false, t0 + RACE_AGE), "a new wait ages from itself");
    }

    #[test]
    fn the_settings_wait_for_a_timed_placement_but_not_forever() {
        let (timed, raced, slices) = idle(|_| false, 20, 60);
        assert_eq!((timed, raced, slices.len()), (Some(0), Some(20), 1), "quiet: timed, then raced in one go");
        let (timed, raced, slices) = idle(|m| m < 5, 20, 60);
        assert_eq!((timed, slices.len()), (Some(5), 1), "quiet soon enough: nothing was raced on the guess");
        assert!(raced.is_some_and(|m| m >= 25));
        let (timed, raced, slices) = idle(|_| true, 20, 120);
        assert_eq!((timed, slices[0]), (None, 3), "never quiet: raced all the same");
        assert!(raced.is_some_and(|m| m < 60), "{raced:?}");
        assert!(slices.iter().all(|m| *m <= 10) && slices.len() > 3, "{slices:?}");
        // Quiet from minute 14 on: found at the end of the slice then running.
        let (timed, ..) = idle(|m| m < 14, 60, 120);
        assert!(timed.is_some_and(|m| m <= 18), "{timed:?}");
        // Raced on the guess, they wait for the timing.
        let (now, mut looks) = (Instant::now(), place::Looks::default());
        (0..=place::Patience::SERVED.looks).for_each(|_| looks.take(now));
        assert!(turn(Some(looks), false, now).is_some() && turn(Some(looks), true, now).is_none());
        assert!(turn(Some(looks), false, now + Duration::from_secs(60)).is_none(), "the look first");
        assert_eq!(turn(None, true, now), Some(None));
    }

    /// The reference box on 2026-10-02: other routines take the host for
    /// 30 s and give it back for 30 s, over and over. Priced on the last few
    /// seconds, the best placement flips between all-host and all-card with
    /// them; on the settled view, once the window has filled, the same side
    /// stays the cheaper one through every flip.
    #[test]
    fn minute_scale_load_does_not_move_weights() {
        let t0 = Instant::now();
        let mut settle = Settle::new();
        // Seconds a part takes free: 1.6 on the card, 1 on the host.
        let cheaper = |[host, card]: [f64; 2]| 1.6 * card < host;
        let (mut instant, mut settled) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for i in 0..600u64 {
            let at = t0 + Duration::from_secs(2 * i);
            let busy = (i / 15) % 2 == 0;
            let p = crate::sysmon::Pressure {
                cpu_free: if busy { 0.06 } else { 0.8 },
                gpu_free: 0.7,
                ..crate::sysmon::Pressure::default()
            };
            settle.observe(at, &p);
            let mut now = Settle::new();
            now.observe(at, &p);
            instant.insert(cheaper(now.slowdowns()));
            if 2 * i >= SETTLE_WINDOW.as_secs() {
                settled.insert(cheaper(settle.slowdowns()));
            }
        }
        assert_eq!(instant.len(), 2, "the last few seconds do flip");
        assert_eq!(settled.len(), 1, "ten minutes do not");
    }

    /// The window keeps ten minutes and no more, and its mean is over what
    /// it keeps.
    #[test]
    fn the_settle_window_forgets_what_is_older_than_ten_minutes() {
        let t0 = Instant::now();
        let mut w = Window::<f64>::new();
        assert!(w.mean().is_none());
        w.push(t0, 1.0);
        w.push(t0, 4.0);
        assert!((w.mean().unwrap() - 2.5).abs() < 1e-12);
        w.push(t0 + Duration::from_secs(300), 9.0);
        w.push(t0 + SETTLE_WINDOW + Duration::from_secs(1), 7.0);
        assert_eq!(w.values().collect::<Vec<_>>(), vec![9.0, 7.0]);
    }

    /// A yielded card leaves its sample out: averaging the 50x slowdown of
    /// "no share" would keep weights off it for ten minutes after the
    /// co-tenant left.
    #[test]
    fn a_yielded_card_is_not_averaged_in() {
        let t0 = Instant::now();
        let mut settle = Settle::new();
        let free = crate::sysmon::Pressure { gpu_free: 0.5, ..crate::sysmon::Pressure::default() };
        let yielded = crate::sysmon::Pressure { gpu: crate::sysmon::Yield::Yield, gpu_free: 0.0, ..crate::sysmon::Pressure::default() };
        settle.observe(t0, &free);
        settle.observe(t0 + Duration::from_secs(2), &yielded);
        let [_, card] = settle.slowdowns();
        assert!((card - 2.0).abs() < 1e-12);
    }

    /// A busy device is slower by the share that is left, floored; the host
    /// loses less than its share of cores (its memory is what it waits for).
    #[test]
    fn a_contended_device_is_slower_by_what_is_left_of_it() {
        let t = Scaling::TimeSliced;
        assert!((t.slowdown(1.0) - 1.0).abs() < 1e-12);
        assert!((t.slowdown(0.5) - 2.0).abs() < 1e-12);
        assert!((t.slowdown(0.0) - 1.0 / MIN_FREE_SHARE).abs() < 1e-9);
        assert!((Scaling::MemoryBound.slowdown(0.25) - 2.0).abs() < 1e-12);
    }

    /// Capacity is the card less the guard on AMBIENT — our own reserved
    /// bytes are not ambient, so holding more of the card ourselves must not
    /// shrink what we are allowed to hold.
    #[test]
    fn our_own_bytes_are_not_ambient() {
        let gib = 1u64 << 30;
        let quiet = Card {
            total: 16 * gib,
            used: 3 * gib,
            reserved: 0,
            in_use: 0,
        };
        let busy_with_us = Card {
            total: 16 * gib,
            used: 12 * gib,
            reserved: 9 * gib,
            in_use: 8 * gib,
        };
        let a = capacity(&quiet);
        let b = capacity(&busy_with_us);
        assert_eq!(a, b, "same ambient, same capacity");
        assert!(a < 16 * gib - 3 * gib + 1);
    }

    // -----------------------------------------------------------------
    // The post-release ambient window. Numbers are the 2026-09-23 incident:
    // a 16 GiB card, 3.1 GiB of desktop ambient, a 27B holding a 9.5 GiB
    // pool, dropped — and the driver still reporting all of it as used.
    // -----------------------------------------------------------------

    const MIB: u64 = 1 << 20;

    /// A reading of the incident card: `used` and `reserved` in MiB.
    fn reading(used: u64, reserved: u64) -> Card {
        Card {
            total: 16 * 1024 * MIB,
            used: used * MIB,
            reserved: reserved * MIB,
            in_use: reserved * MIB,
        }
    }

    /// A fresh, empty state for the correction.
    fn fresh() -> (Option<(u64, u64)>, Option<InFlight>) {
        (None, None)
    }

    /// The incident itself: the model is dropped, our pool reports zero, the
    /// driver still attributes 9.5 GiB to us — and that must NOT read as a
    /// co-tenant that just took three quarters of the card.
    #[test]
    fn a_model_drop_is_not_a_co_tenant_arriving() {
        let (mut last, mut flight) = fresh();
        let t = Instant::now();

        let resident = correct_ambient(&reading(12_600, 9_500), &mut last, &mut flight, t);
        assert_eq!(resident, 3_100 * MIB, "3.1 GiB of desktop, ours excluded");

        let dropped = correct_ambient(&reading(12_600, 0), &mut last, &mut flight, t);
        assert_eq!(
            dropped,
            3_100 * MIB,
            "the 9.5 GiB the driver has not reclaimed is still ours"
        );
        assert!(flight.is_some(), "the window is open");
    }

    /// The driver gives the pages back a few at a time; the credit shrinks
    /// with them and the window closes by itself once the card is level.
    #[test]
    fn the_credit_shrinks_as_the_driver_returns_pages() {
        let (mut last, mut flight) = fresh();
        let t = Instant::now();
        correct_ambient(&reading(12_600, 9_500), &mut last, &mut flight, t);
        correct_ambient(&reading(12_600, 0), &mut last, &mut flight, t);

        let half_back = correct_ambient(&reading(7_000, 0), &mut last, &mut flight, t);
        assert_eq!(half_back, 3_100 * MIB, "still ours, just less of it");
        assert_eq!(flight.map(|f| f.bytes), Some(3_900 * MIB));

        let level = correct_ambient(&reading(3_100, 0), &mut last, &mut flight, t);
        assert_eq!(level, 3_100 * MIB);
        assert!(flight.is_none(), "settled: nothing left to credit back");
    }

    /// The window credits back what WE released and not one byte more: a
    /// co-tenant that arrives while it is open still moves ambient, so the
    /// guard's "up at once" property survives the correction.
    #[test]
    fn a_co_tenant_arriving_during_the_window_is_still_believed() {
        let (mut last, mut flight) = fresh();
        let t = Instant::now();
        correct_ambient(&reading(12_600, 9_500), &mut last, &mut flight, t);
        correct_ambient(&reading(12_600, 0), &mut last, &mut flight, t);

        // +2 GiB on top of the bytes we have not been given back.
        let intruder = correct_ambient(&reading(14_600, 0), &mut last, &mut flight, t);
        assert_eq!(intruder, 5_100 * MIB, "3.1 desktop + 2.0 of somebody else");
    }

    /// The credit is a settling window, not an entitlement: a reading still
    /// high after it expires is believed in full, because by then it is not
    /// ours.
    #[test]
    fn the_window_expires_and_the_raw_reading_is_believed() {
        let (mut last, mut flight) = fresh();
        let t = Instant::now();
        correct_ambient(&reading(12_600, 9_500), &mut last, &mut flight, t);
        correct_ambient(&reading(12_600, 0), &mut last, &mut flight, t);

        let later = t + RELEASE_SETTLE + Duration::from_secs(1);
        let raw = correct_ambient(&reading(12_600, 0), &mut last, &mut flight, later);
        assert_eq!(raw, 12_600 * MIB, "no longer explainable as ours");
        assert!(flight.is_none());
    }

    /// Pool jitter is not a release. A window opened on every small wobble
    /// would sit open forever and hide a real arrival.
    #[test]
    fn a_small_pool_fluctuation_opens_no_window() {
        let (mut last, mut flight) = fresh();
        let t = Instant::now();
        correct_ambient(&reading(12_600, 9_500), &mut last, &mut flight, t);

        let jitter = correct_ambient(&reading(12_500, 9_400), &mut last, &mut flight, t);
        assert_eq!(jitter, 3_100 * MIB);
        assert!(flight.is_none(), "100 MiB is under the release floor");
    }
}
