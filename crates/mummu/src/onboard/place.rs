//! Where a graph's pool rows run: [`crate::nn::placement`] applied to the
//! real devices. **Every expert's home is the host**; this is the only code
//! that puts one on an accelerator, and what it puts there is a copy, so
//! taking it back needs neither an upload nor an allocation.
//!
//! - [`place`] runs once, when the graph is made. Everything fits: every row
//!   goes to the device, nothing is measured. Else each class of rows is
//!   timed for real ([`Rates`]; saved for this model on this machine) and
//!   the cheapest plan is applied.
//! - [`knob`] lets auto race that plan against the others end to end.
//! - [`after_request`] follows the traffic: it folds the measured use in and
//!   moves rows when the saving repays the uploads, or gives rows back when
//!   the card has less room than they take.
//! - [`make_room`] runs before a prompt longer than the reserve covers.

use std::sync::Arc;

use burn::tensor::{Device, Tensor, TensorData};

use super::ir::{Block, Graph, RoutedFfn};
use crate::nn::ExpertPool;
use crate::nn::placement::{self as plan, Arm, Devices, Held, Plan, Problem, Rates, Row, Usage};

/// Context the idle reserve covers; a longer request makes its own room.
pub const IDLE_CTX: usize = 4096;

/// The prompt piece the reserve covers.
const PIECE: usize = 512;

/// Share of the card nothing plans on: other programs' growth and the
/// allocator's rounding between two readings.
const GUARD_SHARE: u64 = 32;

/// A pool's placement: what is known about its rows and what is where.
#[derive(Debug)]
pub struct State {
    /// The weights' id: what the saved rates and use are keyed by.
    id: String,
    device: Device,
    rows: Vec<Row>,
    rates: Vec<Rates>,
    usage: Usage,
    unsaved: u64,
    arm: Arm,
    held: Held,
    predicted_s: f64,
    /// Bytes requests may need beside the rows, and the context that is for.
    reserve: u64,
    ctx: usize,
    /// The card's free bytes plus the rows', just after a plan was applied:
    /// what went missing since is requests' memory, already in the reserve.
    settled: u64,
    /// Bytes per second uploads ran at (0: none measured).
    upload_bps: f64,
    /// Auto is timing arms: nothing may move under it, and every arm is
    /// solved for this one room. Read anew for each, two arms that are the
    /// same plan differ by what the allocator held at that moment, and the
    /// race compares noise (Qwen3.6-35B: 12 rows lost to 10).
    racing: Option<u64>,
}

impl State {
    fn problem_rows(&self) -> Vec<Row> {
        let mut rows = self.rows.clone();
        let most = self.usage.tokens.iter().copied().fold(0.0, f64::max);
        for (l, r) in rows.iter_mut().enumerate() {
            r.uses = self.usage.per_token(l);
            // A drafting row runs as often as it was seen to.
            if r.calls < 1.0 && most > 0.0 {
                r.calls = (self.usage.tokens.get(l).copied().unwrap_or(0.0) / most).min(1.0);
            }
        }
        rows
    }

    fn held_bytes(&self) -> u64 {
        plan::held_bytes(&self.held, &self.rows, 0)
    }

    /// Bytes that have to stay free beside the rows now: the guard, and what
    /// requests have not taken of their reserve yet.
    fn keep_free(&self) -> Option<u64> {
        let (total, free) = card()?;
        let used_since = if self.settled == 0 { 0 } else { self.settled.saturating_sub(free + self.held_bytes()) };
        Some(total / GUARD_SHARE + self.reserve.saturating_sub(used_since))
    }

    /// Bytes the rows may take in all, from the card as it is now.
    fn room(&self) -> Option<u64> {
        Some((card()?.1 + self.held_bytes()).saturating_sub(self.keep_free()?))
    }

    fn say(&self) {
        let rows = self.problem_rows();
        let p = Plan { arm: self.arm, rows: self.held.clone(), predicted_s: self.predicted_s };
        eprintln!(
            "[mummu] placement {:?}: {} of {} rows whole on the accelerator, {} experts of other rows, {:.0}% of runs, {} MiB, {} MiB reserved{}",
            self.arm,
            p.whole(&rows),
            rows.len(),
            p.slots(&rows),
            100.0 * plan::hit_rate(&self.held, &rows),
            self.held_bytes() >> 20,
            self.reserve >> 20,
            if self.predicted_s > 0.0 { format!(", {:.2} ms a token predicted", self.predicted_s * 1e3) } else { String::new() }
        );
    }
}

/// The card's total and free bytes, by the driver. Pages this process's
/// allocator holds empty are not free: they are the wrong size for a row or
/// a head's logits, and counting them left 331 MiB of a 2.2 GiB reserve
/// (Qwen4-35B). What is to be counted is handed back first ([`hand_back`]).
fn card() -> Option<(u64, u64)> {
    crate::vram::memory().map(|m| (m.total, m.free))
}

/// Return the empty pages of this thread's pool and of the worker's.
fn hand_back(device: &Device) {
    crate::backend::return_memory(device);
    worker().install(|| crate::backend::return_memory(device));
}

/// The one thread device copies are made and dropped on: an allocator pool
/// belongs to the thread that used it, so memory freed elsewhere would stay
/// with a pool nothing uploads from.
fn worker() -> &'static rayon::ThreadPool {
    static W: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    W.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(1).thread_name(|_| "mummu-place".into()).build().expect("the placement thread"))
}

/// The run device as [`Devices`].
struct Card<'a> {
    pool: &'a ExpertPool,
    device: Device,
    rows: &'a [Row],
    /// Bytes the rows may take in all.
    room: u64,
    /// Bytes to leave free, whatever the plan says.
    keep: u64,
    bytes: u64,
    /// Uploaded bytes and the seconds they took.
    sent: (u64, f64),
}

impl Devices for Card<'_> {
    fn room(&mut self, d: usize) -> Option<u64> {
        (d == 0).then(|| {
            // The plan's budget and the card's own word, whichever is less.
            // Read before every row: anything that landed since the plan
            // was made comes out of the rows, not out of the reserve.
            let free = card().map_or(0, |(_, free)| free.saturating_sub(self.keep));
            self.room.saturating_sub(self.bytes).min(free)
        })
    }

    fn put(&mut self, _d: usize, row: usize, experts: &[u16]) -> Result<(), String> {
        let t = std::time::Instant::now();
        let (pool, device) = (self.pool, &self.device);
        worker().install(|| pool.set_resident(row, experts, device))?;
        let b = self.rows[row].unit_bytes * experts.len() as u64;
        self.bytes += b;
        self.sent.0 += b;
        self.sent.1 += t.elapsed().as_secs_f64();
        Ok(())
    }

    fn release(&mut self, row: usize) {
        let held = self.pool.bank(row).map_or(0, |b| b.len()) as u64;
        let (pool, device) = (self.pool, &self.device);
        let _ = worker().install(|| pool.set_resident(row, &[], device));
        self.bytes = self.bytes.saturating_sub(held * self.rows[row].unit_bytes);
    }

    fn settle(&mut self) {
        hand_back(&self.device);
    }
}

/// The rows of `pool` as the planner sees them. `calls` is 1 for the rows
/// the main graph runs every token and 0 (until measured) for the others: a
/// drafting graph's.
fn describe(g: &Graph, pool: &Arc<ExpertPool>) -> Vec<Row> {
    let node = |g: &Graph, l: usize| {
        g.nodes.iter().find_map(|n| match &n.block {
            Block::Routed(r) if r.layer == l && Arc::ptr_eq(&r.pool, pool) => Some(r.top_k),
            _ => None,
        })
    };
    let mut classes: Vec<(u64, usize, usize, String)> = Vec::new();
    (0..pool.num_layers())
        .map(|l| {
            let main = node(g, l);
            let k = main.or_else(|| g.mtp.as_deref().and_then(|m| node(m, l))).unwrap_or(1);
            let (unit_bytes, units) = (pool.unit_device_bytes(l), pool.routed_len(l));
            let kinds = pool.home(l, 0).kquant_sites().map_or_else(String::new, |s| s.iter().map(|x| format!("{:?} ", x.kind())).collect());
            let key = (unit_bytes, units, k, kinds);
            let class = classes.iter().position(|c| *c == key).unwrap_or_else(|| {
                classes.push(key);
                classes.len() - 1
            });
            Row { unit_bytes, units, k, class, calls: f64::from(u8::from(main.is_some())), uses: None }
        })
        .collect()
}

/// Seconds a token of `r` takes and which experts ran, over `STEPS` inputs
/// in a row, each waiting for the one before it as layers do.
fn time_row(r: &RoutedFfn, hidden: usize, device: &Device) -> (f64, Vec<u64>) {
    const STEPS: usize = 12;
    let mut seed = 0x9e37_79b9u32;
    let xs: Vec<Tensor<3>> = (0..STEPS)
        .map(|_| {
            let v: Vec<f32> = (0..hidden)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect();
            Tensor::<3>::from_data(TensorData::new(v, [1, 1, hidden]), (device, crate::backend::float_dtype(device)))
        })
        .collect();
    let pass = || {
        let t = std::time::Instant::now();
        let mut y = xs[0].clone().zeros_like();
        for x in &xs {
            y = super::run::routed(r, x.clone().add(y.mul_scalar(1e-12f32)));
        }
        let _ = y.into_data();
        t.elapsed().as_secs_f64() / STEPS as f64
    };
    // First passes fault the pages in, build kernels and settle the row's
    // own races.
    for _ in 0..3 {
        pass();
    }
    let _ = r.pool.take_uses();
    let mut s: Vec<f64> = (0..5).map(|_| pass()).collect();
    s.sort_by(f64::total_cmp);
    (s[s.len() / 2], r.pool.take_uses().0.swap_remove(r.layer))
}

/// Time one row of each class at home, in part and whole on `card`, as far
/// as it has room. What could not be timed is never planned.
fn measure(g: &Graph, card: &mut Card<'_>) -> Vec<Rates> {
    let device = card.device.clone();
    let n = card.rows.iter().map(|r| r.class + 1).max().unwrap_or(0);
    let never = Rates { full_s: f64::MAX, host_s: 0.0, mixed: [f64::MAX, 0.0, 0.0] };
    let mut out = vec![never; n];
    let nodes = g.nodes.iter().chain(g.mtp.iter().flat_map(|m| &m.nodes));
    let mut done = vec![false; n];
    for r in nodes.filter_map(|n| if let Block::Routed(r) = &n.block { Some(r) } else { None }) {
        let row = &card.rows[r.layer];
        if std::mem::replace(&mut done[row.class], true) {
            continue;
        }
        let (units, class, k) = (row.units, row.class, row.k as f64);
        let probe = |card: &mut Card<'_>, n: usize| -> Option<(f64, f64)> {
            card.release(r.layer);
            card.settle();
            let on: Vec<u16> = (0..n).filter_map(|e| u16::try_from(e).ok()).collect();
            let need = card.rows[r.layer].unit_bytes * n as u64;
            if n > 0 && (card.room(0)? < need || card.put(0, r.layer, &on).is_err()) {
                return None;
            }
            let timed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| time_row(r, g.hidden, &device))).ok();
            let (s, runs) = timed?;
            let total: u64 = runs.iter().sum();
            let hits: u64 = runs[..n].iter().sum();
            Some((if total > 0 { k * hits as f64 / total as f64 } else { k }, s))
        };
        let Some((_, host_s)) = probe(card, 0) else { continue };
        let part: Vec<(f64, f64)> = [units / 4, units / 2, units * 3 / 4].into_iter().filter(|n| *n > 0).filter_map(|n| probe(card, n)).collect();
        let full_s = probe(card, units).map_or(f64::MAX, |x| x.1);
        out[class] = Rates { full_s, host_s, mixed: if part.is_empty() { never.mixed } else { Rates::fit(&part, k) } };
        card.release(r.layer);
        card.settle();
    }
    out
}

fn rates_key(id: &str, total: u64) -> String {
    format!("place-rates-v1-{id}-{}-{}-{}g", crate::persist::cpu_fingerprint(), crate::backend::gpu_race().name, total >> 30)
}

fn read<T: serde::de::DeserializeOwned>(key: &str) -> Option<T> {
    crate::persist::read(key).and_then(|j| serde_json::from_str(&j).ok())
}

fn write<T: serde::Serialize>(key: &str, v: &T) {
    if let Ok(j) = serde_json::to_string(v) {
        crate::persist::write(key, &j);
    }
}

/// The pool `g` routes through and the device its router runs on.
fn routed_of(g: &Graph) -> Option<(&Arc<ExpertPool>, Device)> {
    g.nodes.iter().find_map(|n| match &n.block {
        Block::Routed(r) => Some((&r.pool, r.router.weight.val().device())),
        _ => None,
    })
}

/// Decide where `g`'s pool rows run and put them there (module docs). Does
/// nothing for a graph on the host, without routed rows, or already placed;
/// experts whose home is not the host (a checkpoint loaded as float tensors)
/// stay where they are.
pub fn place(g: &Graph) {
    let Some((pool, device)) = routed_of(g) else { return };
    if crate::backend::is_flex(&device) || (0..pool.num_layers()).any(|l| pool.row_len(l) == 0 || !pool.home(l, 0).on_host()) {
        return;
    }
    let mut slot = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if slot.is_some() {
        return;
    }
    // The trunk has to have landed to be counted.
    let _ = Device::sync(&device);
    hand_back(&device);
    let rows = describe(g, pool);
    let id = pool.home(0, 0).kquant_sites().map_or_else(|| "float".into(), |s| s[0].group().to_string());
    let units: Vec<usize> = rows.iter().map(|r| r.units).collect();
    let mut st = State {
        reserve: reserve(g, IDLE_CTX, &device),
        ctx: IDLE_CTX,
        usage: read(&format!("expert-use-v1-{id}")).filter(|u: &Usage| u.fits(&units)).unwrap_or_default(),
        id,
        device,
        rows,
        rates: Vec::new(),
        unsaved: 0,
        arm: Arm::Host,
        held: Vec::new(),
        predicted_s: 0.0,
        settled: 0,
        upload_bps: 0.0,
        racing: None,
    };
    // No reading, no room: a row always runs at home, an allocation that
    // fails cannot be taken back.
    let room = st.room().unwrap_or(0);
    let rows = st.problem_rows();
    if crate::trace::on("place") {
        eprintln!("[place] free {:?} MiB, pool {:?}, room {} MiB", card().map(|c| c.1 >> 20), st.device.memory_pool_usage(), room >> 20);
    }
    let arm = read(&arm_key(&st.id)).unwrap_or(Arm::Mixed);
    let plan = plan::decide(&rows, &[room], arm, || {
        let key = rates_key(&st.id, card().map_or(0, |c| c.0));
        let classes = rows.iter().map(|r| r.class + 1).max().unwrap_or(0);
        st.rates = read(&key).filter(|r: &Vec<Rates>| r.len() == classes).unwrap_or_else(|| {
            let mut card = Card { pool: pool.as_ref(), device: st.device.clone(), rows: &rows, room, keep: st.keep_free().unwrap_or(u64::MAX), bytes: 0, sent: (0, 0.0) };
            let r = measure(g, &mut card);
            if room > 0 {
                write(&key, &r);
            }
            for (i, r) in r.iter().enumerate() {
                eprintln!(
                    "[mummu] placement: rows of kind {i}: {:.3} ms at home, {:.3} ms whole on the accelerator, {:.3} + {:.3} a hit + {:.3} a miss in part",
                    r.host_s * 1e3,
                    r.full_s * 1e3,
                    r.mixed[0] * 1e3,
                    r.mixed[1] * 1e3,
                    r.mixed[2] * 1e3
                );
            }
            r
        });
        st.rates.clone()
    });
    settle(pool, &mut st, plan, room);
    st.say();
    *slot = Some(st);
}

fn arm_key(id: &str) -> String {
    format!("place-arm-v2-{id}-{}", crate::backend::gpu_race().name)
}

/// Apply `plan` and record what came of it.
fn settle(pool: &ExpertPool, st: &mut State, plan: Plan, room: u64) {
    let rows = st.rows.clone();
    let mut card = Card { pool, device: st.device.clone(), rows: &rows, room, keep: st.keep_free().unwrap_or(u64::MAX), bytes: st.held_bytes(), sent: (0, 0.0) };
    let before = self::card().map_or(0, |c| c.1);
    if let Err(e) = plan::apply(&mut card, &rows, &mut st.held, &plan.rows) {
        eprintln!("[mummu] placement stopped early, the rest runs on the host: {e}");
    }
    if card.sent.1 > 0.0 {
        st.upload_bps = card.sent.0 as f64 / card.sent.1;
    }
    hand_back(&st.device);
    if crate::trace::on("place") {
        eprintln!("[place] free {} -> {} MiB for {} MiB of rows", before >> 20, self::card().map_or(0, |c| c.1) >> 20, st.held_bytes() >> 20);
    }
    let now = st.problem_rows();
    st.predicted_s = if st.rates.is_empty() { 0.0 } else { plan::predict(&now, &st.rates, &st.held) };
    st.arm = plan.arm;
    st.settled = self::card().map_or(0, |c| c.1 + st.held_bytes());
}

/// Bytes a request of `ctx` tokens may need beside the weights: the graph's
/// state, and a prompt piece's transients twice over (the allocator keeps
/// the last piece's pages while it carves the next one's).
fn reserve(g: &Graph, ctx: usize, device: &Device) -> u64 {
    let peak = g.piece_memory(ctx.saturating_sub(PIECE)).peak_bytes(PIECE);
    g.static_bytes(1, ctx, device) + 2 * peak as u64
}

/// Auto's placement knob for `g`: one setting per arm of
/// [`plan::RACED`], the first the cheapest by the measured costs. `None`
/// when there is nothing to choose (everything fits, or the graph runs on
/// the host). The second closure says whether a setting is worth timing.
#[must_use]
#[allow(clippy::type_complexity)]
pub fn knob(g: &Graph) -> Option<(crate::auto::Knob, Box<dyn Fn(usize)>, Box<dyn Fn(usize) -> Result<(), String>>)> {
    let (pool, _) = routed_of(g)?;
    {
        let s = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.as_ref().is_none_or(|s| s.rates.is_empty()) {
            return None;
        }
    }
    let (set, may) = (Arc::clone(pool), Arc::clone(pool));
    let knob = crate::auto::Knob { name: "placement".into(), settings: plan::RACED.len(), raced_inside: false };
    Some((
        knob,
        Box::new(move |s| {
            let mut slot = set.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(st) = slot.as_mut() else { return };
            let (arm, room) = (plan::RACED[s.min(plan::RACED.len() - 1)], st.racing.or_else(|| st.room()).unwrap_or(0));
            let rows = st.problem_rows();
            let p = Problem { rows: &rows, rooms: &[room] }.solve(arm, &st.rates);
            settle(&set, st, p, room);
        }),
        Box::new(move |s| {
            let slot = may.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let st = slot.as_ref().ok_or("not placed")?;
            let arm = plan::RACED[s.min(plan::RACED.len() - 1)];
            let (rows, room) = (st.problem_rows(), st.racing.or_else(|| st.room()).unwrap_or(0));
            let c = Problem { rows: &rows, rooms: &[room] }.candidates(&st.rates);
            if c.iter().any(|p| p.arm == arm) { Ok(()) } else { Err(format!("{arm:?} is the same plan as another, or far slower")) }
        }),
    ))
}

/// Start (or stop) holding still while auto times arms. Starting folds in
/// the use measured so far, which is what every arm is then solved for;
/// stopping saves the arm auto left set, for the next load to start from.
pub fn hold(g: &Graph, on: bool) {
    let Some((pool, _)) = routed_of(g) else { return };
    let mut slot = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = slot.as_mut() else { return };
    if on {
        fold(pool, st);
    } else {
        write(&arm_key(&st.id), &st.arm);
        st.say();
    }
    st.racing = on.then(|| st.room().unwrap_or(0));
}

fn fold(pool: &ExpertPool, st: &mut State) {
    let (runs, tokens) = pool.take_uses();
    st.usage.fold(&runs, &tokens);
    st.unsaved += tokens.iter().copied().max().unwrap_or(0);
    if st.unsaved >= 1024 {
        st.unsaved = 0;
        write(&format!("expert-use-v1-{}", st.id), &st.usage);
    }
}

/// Between requests: follow the measured use and the card's free memory.
/// Never called while a token is being computed, so a move stalls none.
pub fn after_request(pool: &ExpertPool) {
    let mut slot = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = slot.as_mut() else { return };
    if st.racing.is_some() {
        return;
    }
    fold(pool, st);
    let Some(room) = st.room() else { return };
    let rows = st.problem_rows();
    if st.held_bytes() > room {
        give_back(pool, st, room);
        return;
    }
    if st.rates.is_empty() {
        return;
    }
    let p = Problem { rows: &rows, rooms: &[room] }.solve(st.arm, &st.rates);
    if plan::repays(&rows, &st.rates, &st.held, &p.rows, st.upload_bps) {
        settle(pool, st, p, room);
        st.say();
    }
}

/// Drop the rows that cost least to lose until the rest fit `room`.
fn give_back(pool: &ExpertPool, st: &mut State, room: u64) {
    let rows = st.problem_rows();
    let need = st.held_bytes().saturating_sub(room);
    let mut want = st.held.clone();
    let out = plan::shed(&rows, &st.rates, &st.held, 0, need);
    if out.is_empty() {
        return;
    }
    out.into_iter().for_each(|l| want[l] = None);
    let p = Plan { arm: st.arm, rows: want, predicted_s: 0.0 };
    settle(pool, st, p, room);
    eprintln!("[mummu] placement: the card has less room, rows went home");
    st.say();
}

/// Before a prompt that takes the context to `ctx` tokens: if that is more
/// than the reserve covers and the card lacks the difference, rows go home
/// first, so the request cannot run the card out of memory.
pub(super) fn make_room(g: &Graph, ctx: usize) {
    if ctx <= IDLE_CTX {
        return;
    }
    let Some((pool, _)) = routed_of(g) else { return };
    let mut slot = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = slot.as_mut() else { return };
    if ctx > st.ctx {
        st.reserve = reserve(g, ctx, &st.device);
        st.ctx = ctx;
    }
    if let Some(room) = st.room()
        && st.held_bytes() > room
    {
        give_back(pool, st, room);
    }
}

/// Does `g` run on an accelerator with some of its rows on the host?
#[must_use]
pub fn rows_at_home(g: &Graph) -> bool {
    routed_of(g).is_some_and(|(p, _)| {
        let slot = p.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.as_ref().is_some_and(|s| !s.rates.is_empty())
    })
}

/// The residency of `g`'s pool in one line, for benchmarks; `None` when it
/// was not placed.
#[must_use]
pub fn describe_placement(g: &Graph) -> Option<String> {
    let (pool, _) = routed_of(g)?;
    let slot = pool.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = slot.as_ref()?;
    let rows = st.problem_rows();
    let p = Plan { arm: st.arm, rows: st.held.clone(), predicted_s: st.predicted_s };
    Some(format!(
        "arm={:?} whole={}/{} slots={} hit={:.3} mib={} reserve_mib={} predicted_ms={:.3}",
        st.arm,
        p.whole(&rows),
        rows.len(),
        p.slots(&rows),
        plan::hit_rate(&st.held, &rows),
        st.held_bytes() >> 20,
        st.reserve >> 20,
        st.predicted_s * 1e3
    ))
}
