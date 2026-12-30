//! Where a graph's weights run: [`crate::nn::placement`] applied to the real
//! devices. **Every weight's home is the host** (the mapped file, for native
//! blocks); this is the only code that puts one on an accelerator, and what
//! it puts there is a copy, so taking it back needs neither an upload nor an
//! allocation.
//!
//! Two kinds of thing are placed, by one plan: the pool rows' experts
//! ([`crate::nn::residency`]) and the parts of the trunk
//! ([`super::rehome`]): attention, norms, the head.
//!
//! - [`place`] runs once, when the graph is made. Everything fits: it all
//!   goes to the device, nothing is measured. Else each class of parts and
//!   rows is timed for real ([`Rates`]; saved for this model on this
//!   machine) and the cheapest plan of whole rows is applied.
//!   On a machine too busy for that, one made by size alone fills the card
//!   until [`retime`] finds a quiet moment.
//! - [`arms`] and [`set_arm`] let auto race that plan against the others,
//!   those that split rows among them, end to end.
//! - [`after_request`] follows the traffic: it folds the measured use in and
//!   moves weights when the saving repays the uploads, or gives them back
//!   when the card has less room than they take.
//! - [`before_request`] makes room for a request longer than the reserve
//!   covers; [`make_room`] does so for experts alone, inside a forward.
//!   The reserve itself follows the last requests ([`reserve_ctx`]): chat
//!   memory none of them used is lent to the experts, and a longer chat
//!   takes it back through those two.
//! - [`limit`] gives the whole card back (another program needs it) and takes
//!   it again; [`pressed`] says how much slower each side runs because of
//!   other programs; [`out_of_memory`] has the next load keep more room.
//!
//! A weight whose file keeps several precisions ([`super::source`]) is placed
//! by the same plan, which picks the level of each part with its device, among
//! the levels [`set_level`] allows. Auto races and judges that setting like
//! any lossy knob; on the host alone it is all there is to plan.
//!
//! Conditions the plans of 25 December named, for whoever edits this (the
//! roadmap's warning item, audited 2026-12-29):
//!
//! - Moves between requests use the same use counts, or they undo each
//!   other: [`fold`] is the one door counts enter by, [`hold`] folds once
//!   before a race and [`release`] drops what the race counted, and
//!   [`stay_put`] keeps a split row's residents where the arm leaves who
//!   fills them to the last tokens.
//! - New counts need a new key for saved values: [`use_key`]'s version is
//!   bumped whenever what a count means changes, and [`race_id`]'s whenever
//!   the arms or the counts they are raced under do.
//! - An unconfirmed swap is never recorded as done: [`plan::apply`] records
//!   a row only as the device confirms it, [`settle`] says whether the whole
//!   plan landed, and a move's trial is kept only where it did.
//! - A failed allocation can fall between the two stages of a swap: tested
//!   in [`plan`] (`a_failed_allocation_between_the_stages_of_a_swap…`).
//! - The race between whole and split rows runs again with new counts:
//!   [`hold`] folds the counts measured so far before the arms are timed,
//!   and nothing folds while they are.
//! - Split models keep [`PIECE`]-token pieces and their reserve; larger
//!   pieces only between requests and only if the reserve still fits:
//!   [`fit_piece`] widens only where its caller says no request is running
//!   and the wider reserve fits beside the weights ([`beside_kept`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;

use super::ir::{Block, ExpertLayer, Graph};
use super::rehome::{self, Away, Copies, Part};
use super::source::{self, Sources};
use crate::nn::ExpertPool;
use crate::home::{current_stream, on_stream};
use crate::nn::fresh::{self, Heat, Price, Swap};
use crate::nn::residency::Sent;
use crate::nn::placement::{self as plan, Arm, Devices, Held, Level, Link, Plan, Problem, RACED, Rates, Row, Usage};

/// Context the idle reserve covers until the last requests say less
/// ([`reserve_ctx`]); a longer request makes its own room.
pub const IDLE_CTX: usize = 4096;

/// The widest prompt piece beside weights that did not all fit. What a graph
/// is fed is [`State::piece`], and only that: see there.
const PIECE: usize = 512;

/// The widest piece a plan is made for: what the decode drivers feed at
/// once. Wider ones have to earn their memory ([`feed`]).
fn widest_piece() -> usize {
    crate::decode::prefill_chunk_len().clamp(1, IDLE_CTX)
}

/// Every piece wider than a plan is made for, the widest first.
fn wider_pieces() -> impl Iterator<Item = usize> {
    crate::flex::switches::DEVICE_BATCH_STEPS.into_iter().rev().filter(move |p| (widest_piece() + 1..=IDLE_CTX).contains(p))
}

/// Share of the card nothing plans on: other programs' growth and the
/// allocator's rounding between two readings.
const GUARD_SHARE: u64 = 32;

/// Weights come back to a card only when it had the room for this long: a
/// burst that made them leave is not over at its first pause, and following
/// it would move them all day (72 moves in 70 minutes on a desktop's card).
const SETTLED: Duration = Duration::from_secs(600);

/// Requests whose contexts the idle reserve covers, and that have to pass
/// without a failure before the room one asked for is halved.
const RECENT: usize = 8;

/// Clean requests before the room a failure asked for may go below an amount
/// that already failed once: sixty-four times the ordinary halving stretch,
/// so a steady long prompt does not buy the same failure every second step,
/// but a floor learned from a machine that has since changed is not kept
/// for ever either.
const QUIET: usize = RECENT * 64;

/// How often [`retime`] looks whether the machine is quiet.
const ASKED: Duration = Duration::from_secs(60);

/// Which graph a trunk part is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Of {
    Main,
    /// The drafting graph, whole; it reads the main graph's head, so it is
    /// on the device only while that is.
    Mtp,
}

/// A graph's placement: what is known about its weights and what is where.
/// Items are the trunk's parts, then the pool's rows.
#[derive(Debug)]
pub struct State {
    /// The weights' id: what the saved rates, use and picks are keyed by.
    id: String,
    device: Device,
    /// Empty when the loader put the trunk on the device itself.
    parts: Vec<(Of, Part)>,
    /// The device stream every copy is made and dropped on: the served
    /// model's ([`crate::home`]). A copy another stream made would fence a
    /// recorded decode step, and memory freed on another stream stays with a
    /// pool nothing uploads from.
    stream: u64,
    away: Vec<Option<Away>>,
    copies: Copies,
    links: Vec<Link>,
    rows: Vec<Row>,
    /// Per part, the level its weights were read onto the host at; `None`:
    /// they are not there. Empty for a graph that came with its weights.
    home: Vec<Option<u16>>,
    /// Host copies were read or dropped since their packed twins were made.
    stale: bool,
    /// The levels a plan may use: from `best` (the best this machine can
    /// hold) to `level` ([`set_level`]).
    best: u16,
    level: u16,
    /// Per class; empty when everything fitted and nothing was timed.
    rates: Vec<Rates>,
    cross_s: f64,
    /// [`Self::rates`] are [`guesses`]: the machine was too busy to time
    /// anything. [`retime`] replaces them.
    guessed: bool,
    /// [`retime`]'s looks at the load.
    looks: Looks,
    /// The most room a timing was tried in: it is not tried again in less.
    tried: u64,
    usage: Usage,
    unsaved: u64,
    arm: Arm,
    held: Held,
    predicted_s: f64,
    /// Bytes requests may need beside the weights, and the context that is
    /// for.
    reserve: u64,
    ctx: usize,
    /// Prompt tokens walked at once: the one number both the reserve is made
    /// for ([`reserve`]) and prompts are cut by ([`piece`]). The widest while
    /// everything fits beside a reserve for that, else [`PIECE`]; wider where
    /// auto picked that and the card has the room ([`fit_piece`]).
    piece: usize,
    /// The piece auto picked ([`feed`]). `piece` is narrower while the card
    /// lacks the room for it.
    wide: usize,
    /// Bytes the reserve fell short by, learned from running out.
    extra: u64,
    /// The least `extra` may be halved to on the ordinary stretch: an amount
    /// that already failed once ([`out_of_memory`]). Only [`QUIET`] clean
    /// requests let it fall further.
    extra_floor: u64,
    /// Requests since `extra` last fell.
    clean: usize,
    /// Contexts of the last requests.
    contexts: VecDeque<usize>,
    /// What the allocator held beside the weights after the last prompts
    /// ([`note_request`]): the floor of a reserve lent down to short chats
    /// ([`seen_floor`]).
    helds: VecDeque<u64>,
    /// How many times slower the host and the card run ([`pressed`]).
    slow: [f64; 2],
    /// The card's room as [`idle`] saw it, over [`SETTLED`].
    rooms: VecDeque<(Instant, u64)>,
    /// The most the allocator held for a request ([`note_request`]).
    seen: Seen,
    /// The most a set of recordings of the decode step was seen to take, and
    /// what the live ones do ([`note_recorded`]).
    recorded: u64,
    recordings: Arc<AtomicU64>,
    /// Bytes something else is about to take (a vision tower).
    beside: u64,
    /// Most bytes weights may take, whatever is free ([`limit`]).
    most: u64,
    /// The room and the counted tokens [`idle`] last looked at.
    looked: (u64, f64),
    /// The card's free bytes plus the held ones, just after a plan was
    /// applied: what went missing since is requests' memory, already in the
    /// reserve.
    settled: u64,
    /// Bytes per second uploads ran at (0: none measured).
    upload_bps: f64,
    /// Decode steps since the model was placed ([`follow`]).
    steps: u64,
    /// How fast they came under the plan held now.
    pace: Pace,
    /// The plan before the last move, and how fast it was: where the move
    /// made tokens slower, it is undone ([`after_request`]).
    trial: Option<(Held, f64)>,
    /// After an undone move, the step until which only free room is filled.
    still: u64,
    /// Auto is timing arms: nothing may move under it, and every arm is
    /// solved for this one room. Read anew for each, two arms that are the
    /// same plan differ by what the allocator held at that moment, and the
    /// race compares noise (Qwen3.6-35B: 12 rows lost to 10).
    racing: Option<u64>,
    /// What experts follow under [`Arm::Fresh`].
    fresh: Fresh,
    /// Why placement last held still instead of following the card, in the
    /// words the log used. Retained for the status view: the log line
    /// scrolls away, and "why is it not moving" is asked hours later.
    last_hold: Option<&'static str>,
}

/// Experts of split rows after the last tokens ([`plan::Arm::Fresh`]).
#[derive(Debug, Default)]
struct Fresh {
    heat: Heat,
    price: Price,
    /// Steps since the last look.
    steps: u64,
    /// Experts on their way. [`State::held`] still names those they replace,
    /// so everything that reads it lands them first ([`land`]).
    sent: Option<Sent>,
}

/// The graph is gone (its nodes and pool are dropped before this): the pages
/// its copies held go back to the driver, not to a pool nothing uses.
impl Drop for State {
    fn drop(&mut self) {
        on_stream(self.stream, || {
            self.fresh.sent = None;
            self.away.clear();
            crate::backend::return_memory(&self.device);
        });
    }
}

/// Decode steps [`Pace`] looks back on, and the fewest it says anything of.
const PACED: usize = 128;
const PACED_LEAST: usize = 32;

/// A plan was worse when its tokens take this many times those of the plan
/// before: more than two talks under one plan differ by.
const SLOWER: f64 = 1.05;

/// The seconds from one recorded decode step to the next, as they are served.
/// Their median: an upload, a recording being made and the time between two
/// requests are a few among many.
#[derive(Debug, Default)]
struct Pace {
    last: Option<Instant>,
    s: VecDeque<f64>,
}

impl Pace {
    fn step(&mut self, now: Instant) {
        if let Some(last) = self.last.replace(now) {
            if self.s.len() == PACED {
                self.s.pop_front();
            }
            self.s.push_back(now.duration_since(last).as_secs_f64());
        }
    }

    fn token_s(&self) -> Option<f64> {
        (self.s.len() >= PACED_LEAST).then(|| median(self.s.iter().copied().collect()))
    }
}

/// Does `want` only bring whole items to where `held` has nothing? That needs
/// no forecast of which experts are asked for.
fn only_fills(held: &Held, want: &Held, rows: &[Row]) -> bool {
    held.iter().zip(want).zip(rows).all(|((h, w), r)| h == w || h.is_none() && w.as_ref().is_some_and(|(_, on)| r.units == 1 || on.len() == r.units))
}

/// What is saved of the timing, and for what.
#[derive(serde::Serialize, serde::Deserialize)]
struct Saved {
    /// Per class, what it was timed on.
    classes: Vec<(u64, usize, usize)>,
    rates: Vec<Rates>,
    cross_s: f64,
}

impl State {
    /// Items with their measured use.
    fn items(&self) -> Vec<Row> {
        let mut rows = self.rows.clone();
        let most = self.usage.tokens.iter().copied().fold(0.0, f64::max);
        // How often drafting ran, against the busiest row: the drafting
        // graph and its rows are priced at that, and at nothing until it
        // has run, so a path that never drafts gives their room to experts.
        let mut drafting: f64 = 0.0;
        for (l, r) in rows[self.parts.len()..].iter_mut().enumerate() {
            r.uses = self.usage.per_token(l);
            // A drafting row runs as often as it was seen to.
            if r.calls < 1.0 && most > 0.0 {
                r.calls = (self.usage.tokens.get(l).copied().unwrap_or(0.0) / most).min(1.0);
                drafting = drafting.max(r.calls);
            }
        }
        for (i, (of, _)) in self.parts.iter().enumerate() {
            if *of == Of::Mtp {
                // The drafting part runs with its row, as often as that was
                // seen to; with no row of its own, at drafting's rate.
                rows[i].calls = match self.links.get(i).and_then(|l| l.row).and_then(|r| r.checked_sub(self.parts.len())) {
                    Some(l) if most > 0.0 => (self.usage.tokens.get(l).copied().unwrap_or(0.0) / most).min(1.0),
                    _ => drafting,
                };
            }
        }
        rows
    }

    fn problem<'a>(&'a self, rows: &'a [Row], rooms: &'a [u64]) -> Problem<'a> {
        Problem { rows, links: &self.links, cross_s: self.cross_s, rooms }
    }

    fn held_bytes(&self) -> u64 {
        plan::held_bytes(&self.held, &self.rows, 0)
    }

    /// Per class, what it is timed on: `(unit bytes, units, k)`.
    fn classes(&self) -> Vec<(u64, usize, usize)> {
        let mut of = BTreeMap::new();
        for r in &self.rows {
            if r.levels.is_empty() {
                of.entry(r.class).or_insert((r.unit_bytes, r.units, r.k));
            }
            for l in &r.levels {
                of.entry(l.class).or_insert((l.bytes, 1, 1));
            }
        }
        of.into_values().collect()
    }

    /// Is `c` the class of something a plan may choose now?
    fn open(&self, c: usize) -> bool {
        self.rows.iter().any(|r| if r.levels.is_empty() { r.class == c } else { r.open().any(|l| l.class == c) })
    }

    /// The device is the host: only levels are planned.
    fn hosted(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    /// Is there a choice that takes measured costs, with room short?
    fn undecided(&self) -> bool {
        !self.hosted() || self.rows.iter().any(|r| r.open().count() > 1)
    }

    /// Let plans use the levels from [`Self::best`] to [`Self::level`]; a
    /// part that has none of those keeps its nearest better one, else the
    /// nearest it has.
    fn open_levels(&mut self) {
        let (best, level) = (self.best, self.level);
        for r in self.rows.iter_mut().filter(|r| !r.levels.is_empty()) {
            r.levels.iter_mut().for_each(|l| l.open = (best..=level).contains(&l.id));
            if r.open().next().is_none() {
                let i = r.levels.iter().rposition(|l| l.id < best).unwrap_or(0);
                r.levels[i].open = true;
            }
        }
    }

    /// The level part `i` runs at on the host: the one timed fastest there,
    /// else the lowest allowed.
    fn home_level(&self, i: usize) -> u16 {
        let r = &self.rows[i];
        r.home_level(&self.rates).or_else(|| r.open().last().copied()).map_or(source::EXACT, |l| l.id)
    }

    /// [`Self::rates`] as other programs leave the devices.
    fn costs(&self) -> Vec<Rates> {
        let [host, card] = self.slow;
        self.rates
            .iter()
            .map(|r| {
                // A timed point is host and device work together; how much
                // of it each side's slowdown reaches follows the hits.
                let last = r.mixed.last().map_or(0.0, |p| p.0);
                let mixed = r
                    .mixed
                    .iter()
                    .map(|&(h, s)| {
                        let share = if last > 0.0 { (h / last).clamp(0.0, 1.0) } else { 0.0 };
                        (h, (s * ((1.0 - share) * host + share * card)).min(f64::MAX))
                    })
                    .collect();
                Rates { full_s: (r.full_s * card).min(f64::MAX), host_s: r.host_s * host, mixed }
            })
            .collect()
    }

    /// Classes something is not known of that there is room to time now.
    fn unknown(&self, room: u64) -> Vec<usize> {
        self.classes()
            .iter()
            .enumerate()
            .filter(|(c, (b, units, _))| {
                let known = self.rates.get(*c).is_some_and(|r| r.complete(*units));
                // Never timed at all: at least its cost at home.
                self.open(*c) && !known && (b * *units as u64 <= room || self.rates.get(*c).is_none_or(|r| r.host_s <= 0.0))
            })
            .map(|(c, _)| c)
            .collect()
    }

    /// Every weight's bytes on the card, at the least level a plan may
    /// choose for each: what placing the model whole takes.
    fn whole_bytes(&self) -> u64 {
        self.rows.iter().map(|r| r.bytes()).fold(0u64, u64::saturating_add)
    }

    /// What has gone from the card since the plan settled: requests' memory,
    /// already in the reserve.
    fn used_since(&self, free: u64) -> u64 {
        if self.settled == 0 { 0 } else { self.settled.saturating_sub(free + self.held_bytes()) }
    }

    /// The recorded step's bytes still to keep free beside the weights.
    /// None where every weight fits beside the guard, what is about to be
    /// taken, and the requests' reserve: that size is what a step recorded
    /// in parts took, and reserving it there split a model that fits whole
    /// for a recording the whole model does not make in parts. Where the
    /// model does not fit whole, the split step's recording keeps its room.
    /// Judged on the room as it settled (`used_since` put back), so a
    /// recording or a request taking its reserve does not by itself make
    /// the whole model stop fitting.
    fn recorded_owed(&self, total: u64, free: u64, used_since: u64) -> u64 {
        let room_without = (free + self.held_bytes() + used_since).saturating_sub(total / GUARD_SHARE + self.beside + self.reserve + self.extra);
        if self.whole_bytes() <= room_without { 0 } else { self.recorded }
    }

    /// Bytes that have to stay free beside the weights now: the guard, and
    /// what requests have not taken of their reserve yet.
    fn keep_free(&self) -> Option<u64> {
        let (total, free) = card_without_kept()?;
        Some(self.keep_free_for(total, free, self.used_since(free)))
    }

    /// [`Self::keep_free`] for a card of `total` with `free` bytes free.
    fn keep_free_for(&self, total: u64, free: u64, used_since: u64) -> u64 {
        total / GUARD_SHARE + self.beside + (self.reserve + self.extra + self.recorded_owed(total, free, used_since)).saturating_sub(used_since)
    }

    /// Bytes requests may need beside the weights, a recorded decode step
    /// included where one is still owed room ([`Self::recorded_owed`]).
    fn reserved(&self) -> u64 {
        let recorded = if self.hosted() { self.recorded } else { card_without_kept().map_or(self.recorded, |(total, free)| self.recorded_owed(total, free, self.used_since(free))) };
        self.reserve + self.extra + recorded
    }

    /// [`seen_floor`] with what this graph was seen to take.
    fn seen_floor(&self, ctx: usize) -> u64 {
        seen_floor(self.seen, &self.contexts, &self.helds, ctx)
    }

    /// The card holds what the plan says: what it has beside that from here
    /// on is requests' memory. Recordings that outlived the move are already,
    /// and so are the pages the allocator kept: the reserve is for all of
    /// them, and leaving them out kept that room twice.
    fn settled_now(&mut self) {
        let pages = crate::backend::transient_memory(&self.device).map_or(0, |m| m.0);
        self.settled = card().map_or(0, |c| c.1 + self.held_bytes() + self.recordings.load(Ordering::Relaxed) + pages);
    }

    /// Bytes the weights may take in all, from the card as it is now.
    fn room(&self) -> Option<u64> {
        self.room_of_card().map(|r| r.min(self.most))
    }

    /// [`Self::room`], whatever [`limit`] says.
    fn room_of_card(&self) -> Option<u64> {
        if self.hosted() {
            return Some(0);
        }
        Some((card_without_kept()?.1 + self.held_bytes()).saturating_sub(self.keep_free()?))
    }

    /// The room weights may arrive in: the least of the last [`SETTLED`].
    fn settled_room(&self) -> Option<u64> {
        let now = self.room()?;
        Some(self.rooms.iter().map(|s| s.1).fold(now, u64::min))
    }

    /// Whole and partial rows, their slots and hit rate, of the pool alone.
    fn rows_held(&self) -> (usize, usize, usize, f64) {
        let t = self.parts.len();
        let rows = self.items();
        let p = Plan { arm: self.arm, rows: self.held.get(t..).unwrap_or_default().to_vec(), predicted_s: 0.0 };
        (p.whole(&rows[t..]), rows.len() - t, p.slots(&rows[t..]), plan::hit_rate(&p.rows, &rows[t..]))
    }

    fn parts_held(&self) -> usize {
        self.held.iter().take(self.parts.len()).filter(|h| h.is_some()).count()
    }

    fn say(&self) {
        let (whole, rows, slots, hit) = self.rows_held();
        let trunk = if self.parts.is_empty() { String::new() } else { format!("{} of {} trunk parts, ", self.parts_held(), self.parts.len()) };
        let experts = if rows == 0 { String::new() } else { format!("{whole} of {rows} expert rows whole, {slots} experts of other rows, {:.0}% of expert runs, ", 100.0 * hit) };
        let what = if self.links.is_empty() { "experts alone" } else { "one token" };
        let levels = self.levels();
        if self.hosted() {
            eprintln!("[mummu] placement on the host: {levels}");
            return;
        }
        eprintln!(
            "[mummu] placement {:?}: on the accelerator {trunk}{experts}{} MiB, {} MiB reserved{}{levels}{}",
            self.arm,
            self.held_bytes() >> 20,
            self.reserved() >> 20,
            if levels.is_empty() { "" } else { ", " },
            if self.predicted_s > 0.0 { format!(", {what} predicted at {:.2} ms", self.predicted_s * 1e3) } else { String::new() }
        );
    }
}

impl State {
    /// How many parts run at each level, where a file has several:
    /// `(on the accelerator, level, parts)`.
    fn level_counts(&self) -> Vec<(bool, &'static str, usize)> {
        let mut n: BTreeMap<(bool, u16), usize> = BTreeMap::new();
        for i in (0..self.rows.len()).filter(|&i| !self.rows[i].levels.is_empty()) {
            let there = self.held[i].as_ref().map(|(_, on)| on[0]);
            if let Some(l) = there.or_else(|| self.home.get(i).copied().flatten()) {
                *n.entry((there.is_some(), l)).or_default() += 1;
            }
        }
        let name = |l: u16| ["exact", "Q8", "Q4"][usize::from(l.min(source::Q4))];
        n.into_iter().map(|((there, l), n)| (there, name(l), n)).collect()
    }

    fn levels(&self) -> String {
        let side = |there: bool| if there { "there" } else { "at home" };
        self.level_counts().iter().map(|(there, name, n)| format!("{n} parts {name} {}", side(*there))).collect::<Vec<_>>().join(", ")
    }
}

/// The card's total and free bytes, by the driver. Pages this process's
/// allocator holds empty are not free: they are the wrong size for a row or
/// a head's logits, and counting them left 331 MiB of a 2.2 GiB reserve
/// (Qwen4-35B). What is to be counted is handed back first ([`crate::backend::return_memory`]).
fn card() -> Option<(u64, u64)> {
    crate::vram::memory().map(|m| (m.total, m.free))
}

/// [`card`] were every kept state dropped ([`drop_kept`]). Counted as part of
/// a request's memory, they ate the reserve and the next long prompt failed.
fn card_without_kept() -> Option<(u64, u64)> {
    card().map(|(total, free)| (total, free + crate::reuse::kept_bytes(true)))
}

/// The run device as [`Devices`].
struct Card<'a> {
    /// [`State::stream`].
    stream: u64,
    g: &'a mut Graph,
    pool: Option<Arc<ExpertPool>>,
    device: Device,
    parts: &'a [(Of, Part)],
    away: &'a mut Vec<Option<Away>>,
    copies: &'a mut Copies,
    rows: &'a [Row],
    /// Bytes the weights may take in all.
    room: u64,
    /// Bytes to leave free, whatever the plan says.
    keep: u64,
    bytes: u64,
    /// Uploaded bytes and the seconds they took.
    sent: (u64, f64),
    /// Where the trunk's weights are read from, and per part the level it
    /// has at home and the one it gets there.
    from: Option<Arc<Sources>>,
    home: &'a mut Vec<Option<u16>>,
    home_level: Vec<u16>,
    stale: &'a mut bool,
    /// Per part from a file, the level it is on the device at.
    there: Vec<Option<u16>>,
}

/// Per part, the level `held` has it on the device at.
fn there(held: &Held, parts: usize) -> Vec<Option<u16>> {
    (0..parts).map(|i| held.get(i).and_then(|h| h.as_ref()).map(|(_, on)| on[0])).collect()
}

impl<'a> Card<'a> {
    fn new(g: &'a mut Graph, st: &'a mut State, rows: &'a [Row], room: u64) -> Self {
        let (keep, bytes) = (st.keep_free().unwrap_or(u64::MAX), st.held_bytes());
        let pool = pool_of(g);
        Self {
            stream: st.stream,
            pool,
            device: st.device.clone(),
            home_level: (0..st.parts.len()).map(|i| st.home_level(i)).collect(),
            parts: &st.parts,
            away: &mut st.away,
            copies: &mut st.copies,
            from: g.sources.clone(),
            home: &mut st.home,
            stale: &mut st.stale,
            there: there(&st.held, st.parts.len()),
            g,
            rows,
            room,
            keep,
            bytes,
            sent: (0, 0.0),
        }
    }
}

/// The graph a part is of (`None`: the drafting graph is in use elsewhere).
fn graph_of(g: &mut Graph, of: Of) -> Option<&mut Graph> {
    match of {
        Of::Main => Some(g),
        Of::Mtp => g.mtp.as_mut().and_then(Arc::get_mut),
    }
}

impl Devices for Card<'_> {
    fn room(&mut self, d: usize) -> Option<u64> {
        (d == 0).then(|| {
            // The plan's budget and the card's own word, whichever is less.
            // Read before every item: anything that landed since the plan
            // was made comes out of the weights, not out of the reserve.
            let free = card().map_or(0, |(_, free)| free.saturating_sub(self.keep));
            self.room.saturating_sub(self.bytes).min(free)
        })
    }

    fn put(&mut self, _d: usize, item: usize, experts: &[u16]) -> Result<(), String> {
        let t = std::time::Instant::now();
        let device = &self.device;
        if let Some((of, part)) = self.parts.get(item) {
            let g = graph_of(self.g, *of).ok_or("the drafting graph is in use")?;
            if let Some(from) = &self.from {
                let level = if self.rows[item].levels.is_empty() { source::EXACT } else { experts[0] };
                on_stream(self.stream, || rehome::read_in(g, from, part, device, level))?;
                self.home[item] = None;
                self.there[item] = Some(experts[0]);
                *self.stale = true;
            } else {
                let copies = &mut *self.copies;
                self.away[item] = Some(on_stream(self.stream, || rehome::send(g, part, device, copies))?);
            }
        } else {
            let (pool, row) = (self.pool.as_deref().ok_or("no pool")?, item - self.parts.len());
            on_stream(self.stream, || pool.set_resident(row, experts, device))?;
        }
        let b = self.rows[item].held(experts);
        self.bytes += b;
        self.sent.0 += b;
        self.sent.1 += t.elapsed().as_secs_f64();
        Ok(())
    }

    fn release(&mut self, item: usize) -> Result<(), String> {
        if let Some((of, part)) = self.parts.get(item) {
            if let (Some(from), Some(g)) = (&self.from, graph_of(self.g, *of)) {
                if self.home[item].is_none() {
                    let host = crate::backend::cpu_device();
                    on_stream(self.stream, || rehome::read_in(g, from, part, &host, self.home_level[item]))?;
                    self.home[item] = Some(self.home_level[item]);
                    *self.stale = true;
                }
                if let Some(l) = self.there[item].take() {
                    self.bytes = self.bytes.saturating_sub(self.rows[item].held(&[l]));
                }
                return Ok(());
            }
            if let (Some(away), Some(g)) = (self.away[item].take(), graph_of(self.g, *of)) {
                on_stream(self.stream, || rehome::recall(g, part, away));
                self.bytes = self.bytes.saturating_sub(self.rows[item].bytes());
            }
            return Ok(());
        }
        let row = item - self.parts.len();
        let Some(pool) = self.pool.as_deref() else { return Ok(()) };
        let held = pool.bank(row).map_or(0, |b| b.bytes());
        let device = &self.device;
        let _ = on_stream(self.stream, || pool.set_resident(row, &[], device));
        self.bytes = self.bytes.saturating_sub(held);
        Ok(())
    }

    fn exchange(&mut self, _d: usize, item: usize, experts: &[u16]) -> bool {
        let (Some(row), Some(pool)) = (item.checked_sub(self.parts.len()), self.pool.as_deref()) else { return false };
        let t = Instant::now();
        let held = |p: &ExpertPool| p.bank(row).map_or(0, |b| b.bytes());
        let before = held(pool);
        let sent = on_stream(self.stream, || pool.exchange(row, experts));
        self.bytes = self.bytes.saturating_sub(before - held(pool).min(before));
        if let Some(b) = sent {
            self.sent.0 += b;
            self.sent.1 += t.elapsed().as_secs_f64();
        }
        sent.is_some()
    }

    fn settle(&mut self) {
        on_stream(self.stream, || crate::backend::return_memory(&self.device));
    }
}

/// The pool `g` routes through.
fn pool_of(g: &Graph) -> Option<Arc<ExpertPool>> {
    routed(g).next().map(|r| Arc::clone(&r.pool))
}

fn routed(g: &Graph) -> impl Iterator<Item = &ExpertLayer> {
    g.nodes.iter().chain(g.mtp.iter().flat_map(|m| &m.nodes)).filter_map(|n| n.block.routed())
}

/// The class of `key`, a new one when it was not seen.
fn class_of(classes: &mut Vec<String>, key: String) -> usize {
    classes.iter().position(|c| *c == key).unwrap_or_else(|| {
        classes.push(key);
        classes.len() - 1
    })
}

/// The pool's rows as the planner sees them. `calls` is 1 for the rows the
/// main graph runs every token and 0 (until measured) for the others: a
/// drafting graph's.
fn describe_rows(g: &Graph, pool: &Arc<ExpertPool>, classes: &mut Vec<String>) -> Vec<Row> {
    let main = |l: usize| g.nodes.iter().any(|n| n.block.routed().is_some_and(|r| r.layer == l));
    (0..pool.num_layers())
        .map(|l| {
            let k = routed(g).find(|r| r.layer == l).map_or(1, |r| r.way().top_k);
            let (unit_bytes, units) = (pool.unit_device_bytes(l), pool.routed_len(l));
            let home = pool.home(l, 0);
            // Experts end to end cost what their layer does, whatever each
            // one's width.
            let (key, sizes) = match home.packed() {
                Some((row, _)) => (format!("row {} {units} {k}", row.kinds()), pool.expert_device_bytes(l)),
                None => {
                    let kinds = home.kquant_sites().map_or_else(String::new, |s| s.iter().map(|x| format!("{:?} ", x.kind())).collect());
                    (format!("row {unit_bytes} {units} {k} {kinds}"), Vec::new())
                }
            };
            let class = class_of(classes, key);
            Row { unit_bytes, sizes, units, k, class, calls: f64::from(u8::from(main(l))), uses: None, levels: Vec::new() }
        })
        .collect()
}

/// The trunk's parts as the planner sees them. The drafting graph's part
/// runs no token until drafting is measured ([`State::items`]), as its
/// expert rows do: priced every token it held room (622 MB on Qwen4-35B)
/// that the recorded one-chat path, which never calls it, could give to
/// about 260 experts.
fn describe_parts(g: &Graph, parts: &[(Of, Part)], device: &Device, classes: &mut Vec<String>) -> Vec<Row> {
    parts
        .iter()
        .map(|(of, p)| {
            let h = if *of == Of::Main { g } else { g.mtp.as_deref().unwrap_or(g) };
            let kinds: String = p.nodes.clone().map(|i| format!("{} ", h.nodes[i].block.name())).collect();
            // The levels some weight of it is stored at.
            let ids = rehome::ids(h, p);
            let stored = |r: &u16| h.sources.as_deref().is_some_and(|s| ids.iter().any(|id| s.differs(id, *r)));
            let levels: Vec<Level> = (0..source::RANKS)
                .filter(stored)
                .map(|id| {
                    let bytes = rehome::bytes_at(h, p, device, id);
                    Level { id, bytes, class: class_of(classes, format!("{of:?} at {id} {bytes} {kinds}")), open: true }
                })
                .collect();
            let unit_bytes = rehome::bytes(h, p, device);
            let class = levels.first().map_or_else(|| class_of(classes, format!("{of:?} {unit_bytes} {kinds}")), |l| l.class);
            // Charged every token, a drafting part also added milliseconds
            // no token paid to the plan's predicted time.
            Row { unit_bytes, sizes: Vec::new(), units: 1, k: 1, class, calls: if *of == Of::Mtp { 0.0 } else { 1.0 }, uses: None, levels }
        })
        .collect()
}

/// Seconds a token of `r` takes and which experts ran, over `STEPS` inputs
/// in a row, each waiting for the one before it as layers do: as a recorded
/// step runs it ([`super::pieces`]) where `steps` says the model has one, for
/// that is the step a split model is served with; else, or where this row
/// cannot be recorded, as the ordinary one does. Ahead of every timed pass `cold`
/// empties the host's caches: a token runs every other row between two visits
/// to this one, but the passes here ask for the same experts again, and the few
/// a partly resident row leaves at home would all still be there.
fn time_row(r: &ExpertLayer, hidden: usize, device: &Device, steps: bool, cold: &dyn Fn()) -> (f64, Vec<u64>) {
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
    // A choice for each, made ahead: a row is priced for its experts alone,
    // its router and shared expert with the trunk part they move with.
    // Timing them here too charged both twice in the predicted token time.
    let _alone = super::run::ExpertsOnly::here();
    let made: Vec<Option<Tensor<3>>> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| match r.way().router() {
            Some(router) => Some(crate::nn::route_rows(&router.linear, &router.gate, x.clone().flatten(0, 1), r.way().n_experts, r.pool.top_k(r.way().top_k)).unsqueeze_dim(0)),
            None => super::pieces::made_for(r, 1, i, device).map(|m| m.unsqueeze_dim(0)),
        })
        .collect();
    let pass = || {
        let t = std::time::Instant::now();
        let mut y = xs[0].clone().zeros_like();
        for (x, made) in xs.iter().zip(&made) {
            y = super::run::routed(r, x.clone().add(y.mul_scalar(1e-12f32)), made.clone(), false);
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
    let mut s: Vec<f64> = (0..5)
        .map(|_| {
            cold();
            pass()
        })
        .collect();
    s.sort_by(f64::total_cmp);
    let ordinary = s[s.len() / 2];
    let runs = r.pool.take_uses().0.swap_remove(r.layer);
    let recorded = steps.then(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::pieces::time_row(r, &xs, cold))).ok().flatten()).flatten();
    let _ = r.pool.take_uses();
    if crate::trace::on("place") {
        let on = |e: usize| r.pool.bank(r.layer).is_some_and(|b| b.slot(e).is_some());
        let (here, home): (Vec<usize>, Vec<usize>) = (0..runs.len()).filter(|&e| runs[e] > 0).partition(|&e| on(e));
        eprintln!("[place] row {}: {:.3} ms ordinary, {:?} ms recorded, {} experts ran there and {} at home", r.layer, ordinary * 1e3, recorded.map(|s| s * 1e3), here.len(), home.len());
    }
    (recorded.unwrap_or(ordinary), runs)
}

/// Seconds one value takes between `device` and `host` in a step that is cut
/// there: the device launches, the host waits for the result, reads it and
/// writes one back that the next launch takes. Copies between idle sides
/// alone say less: 5 us on a 4070 Ti, for which the planner cut anywhere.
fn crossing(hidden: usize, device: &Device, host: &Device) -> f64 {
    const TRIPS: usize = 16;
    let pass = || {
        let mut x = Tensor::<3>::zeros([1, 1, hidden], (device, crate::backend::float_dtype(device)));
        let s = std::time::Instant::now();
        for _ in 0..TRIPS {
            x = x.add_scalar(1.0).to_device(host).add_scalar(1.0).to_device(device);
        }
        let _ = x.into_data();
        s.elapsed().as_secs_f64() / (2 * TRIPS) as f64
    };
    for _ in 0..2 {
        pass();
    }
    median((0..7).map(|_| pass()).collect())
}

/// Time the classes in `which`: a part at home and on the card, a row at
/// home, in part and whole, as far as there is room. What could not be timed
/// stays [`Rates::UNKNOWN`] in that respect and is never planned.
///
/// `stop` is asked between two weights; whether it never said so. Stopped,
/// the rates are part old and part new.
///
/// # Errors
/// Weights could not be read onto the host.
fn measure(g: &mut Graph, st: &mut State, rows: &[Row], room: u64, which: &[usize], stop: &dyn Fn() -> bool) -> Result<bool, String> {
    let device = st.device.clone();
    let host = crate::backend::cpu_device();
    let (t, hosted) = (st.parts.len(), st.hosted());
    let mut rates = std::mem::take(&mut st.rates);
    rates.resize(st.classes().len(), Rates::UNKNOWN);
    let (parts, links) = (st.parts.clone(), st.links.clone());
    let main: Vec<usize> = (0..t).filter(|&i| parts[i].0 == Of::Main).collect();
    // The class part `i` has at level `l` (its only one: whatever `l`).
    let class_at = |i: usize, l: u16| if rows[i].levels.is_empty() { Some(rows[i].class) } else { rows[i].open().find(|x| x.id == l).map(|x| x.class) };
    // The whole trunk at home, once a level: every part's cost there and the
    // value that enters it. All of it, because one part's weights fit a
    // cache that a token's do not.
    let mut entering = Vec::new();
    let unseen = main.iter().any(|&i| (0..source::RANKS).filter_map(|l| class_at(i, l)).any(|c| which.contains(&c) && rates[c].host_s <= 0.0));
    if unseen && st.held.iter().any(Option::is_some) {
        let (mut card, n) = (Card::new(g, st, rows, room), rows.len());
        (0..n).rev().try_for_each(|i| card.release(i))?;
        card.settle();
        drop(card);
        st.held.fill(None);
    }
    for level in 0..source::RANKS {
        if !main.iter().any(|&i| (level == source::EXACT || !rows[i].levels.is_empty()) && class_at(i, level).is_some_and(|c| which.contains(&c))) {
            continue;
        }
        bring_home(g, st, |i| rows[i].open().find(|l| l.id == level).or_else(|| rows[i].open().next()).map_or(source::EXACT, |l| l.id))?;
        let mut spans: Vec<std::ops::Range<usize>> = Vec::new();
        // The token table's gather ahead of the first part is no part.
        let first = parts[main[0]].1.nodes.start;
        if first > 0 {
            spans.push(0..first);
        }
        spans.extend(main.iter().map(|&i| parts[i].1.nodes.clone()));
        let (took, before) = g.time_spans(&spans, &host, 7);
        let skip = usize::from(first > 0);
        entering = before.into_iter().skip(skip).collect();
        for &c in which {
            // The median over the class's parts of each one's median, the
            // first runs (page faults) dropped.
            let mut of_class: Vec<f64> = main
                .iter()
                .zip(&took[skip..])
                .filter(|(i, _)| class_at(**i, level) == Some(c))
                .map(|(_, s)| median(s[2..].to_vec()))
                .collect();
            // With parts on the device, what they took is not their cost here.
            if !of_class.is_empty() && unseen {
                of_class.sort_by(f64::total_cmp);
                rates[c].host_s = of_class[of_class.len() / 2];
            }
        }
    }
    if hosted {
        st.rates = rates;
        return Ok(true);
    }
    if !entering.is_empty() {
        st.cross_s = crossing(g.hidden, &device, &host);
    }
    let hidden = g.hidden;
    // One timing decides for a whole class and is off by a quarter now and
    // then, on a busy machine by far more (one of OLMoE's attention parts:
    // 0.65 ms on the card for 0.25, and others like it went home): several
    // parts and rows, spread over the class, and their medians.
    let of_class = |c: usize| (0..source::RANKS).flat_map(|l| main.iter().copied().filter(move |&i| (l == source::EXACT || !rows[i].levels.is_empty()) && class_at(i, l) == Some(c))).collect::<Vec<_>>();
    let part_sample: Vec<Vec<usize>> = (0..rates.len()).map(|c| if which.contains(&c) { spread(&of_class(c), TIMED) } else { Vec::new() }).collect();
    let mut timed_parts: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let sample: Vec<usize> = which.iter().flat_map(|&c| spread(&(t..rows.len()).filter(|&r| rows[r].class == c).collect::<Vec<_>>(), TIMED)).collect();
    let mut timed_rows: BTreeMap<usize, Vec<RowTimes>> = BTreeMap::new();
    let mut moved_off = Vec::new();
    let cross_s = st.cross_s;
    let mut card = Card::new(g, st, rows, room);
    // Some parts of each class on the card; a routing part carries the timing
    // of its row, whose router has to be there.
    let steps: Vec<(Option<usize>, Option<usize>)> = if links.is_empty() {
        (t..rows.len()).map(|r| (None, Some(r))).collect()
    } else {
        links.iter().map(|l| (Some(l.part), l.row)).collect()
    };
    let mut whole = true;
    for (part, row) in steps {
        if stop() {
            whole = false;
            break;
        }
        let new_row = row.is_some_and(|r| sample.contains(&r));
        // The part at every level it is timed at; at any for its row's sake.
        let mut at: Vec<(u16, usize)> = part.filter(|&p| parts[p].0 == Of::Main).map_or_else(Vec::new, |p| {
            let all: Vec<(u16, usize)> = if rows[p].levels.is_empty() { vec![(0, rows[p].class)] } else { rows[p].open().map(|l| (l.id, l.class)).collect() };
            all.into_iter().filter(|(_, c)| part_sample[*c].contains(&p)).collect()
        });
        let timed_part = !at.is_empty();
        if !timed_part && !new_row {
            continue;
        }
        if at.is_empty() {
            at.push(part.and_then(|p| rows[p].open().last()).map_or((0, 0), |l| (l.id, l.class)));
        }
        for (n, (level, class)) in at.into_iter().enumerate() {
            let was_there = part.is_none_or(|p| card.away[p].is_some() || card.there[p] == Some(level));
            // At another level: it goes home, and back between requests.
            if let Some(p) = part.filter(|&p| !was_there && card.there[p].is_some()) {
                card.release(p)?;
                card.settle();
                moved_off.push(p);
            }
            let there = was_there || part.is_some_and(|p| card.room(0).is_some_and(|r| r >= rows[p].held(&[level])) && card.put(0, p, &[level]).is_ok());
            if let Some(r) = row.filter(|_| new_row && n == 0) {
                if there {
                    let of_class = timed_rows.entry(rows[r].class).or_default();
                    of_class.push(time_rows(&mut card, r, t, hidden));
                    let timed = rates_of(of_class, rows[r].k as f64);
                    let known = &mut rates[rows[r].class];
                    // An older reading beats none.
                    known.host_s = timed.host_s.max(if timed.host_s > 0.0 { 0.0 } else { known.host_s });
                    if timed.full_s < f64::MAX {
                        known.full_s = timed.full_s;
                    }
                    if !timed.mixed.is_empty() {
                        known.mixed = timed.mixed;
                    }
                }
            }
            if let Some(p) = part.filter(|_| timed_part) {
                if let Some(slots) = main.iter().position(|&i| i == p).and_then(|i| entering.get(i)).filter(|_| there) {
                    let span = &parts[p].1.nodes;
                    let g = &*card.g;
                    let timed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        for _ in 0..3 {
                            g.time_span(span, slots, &device, 8);
                        }
                        median((0..5).map(|_| g.time_span(span, slots, &device, 16)).collect())
                    }));
                    if let Ok(s) = timed {
                        let of_class = timed_parts.entry(class).or_default();
                        of_class.push(s);
                        rates[class].full_s = part_card_s(median(of_class.clone()), cross_s);
                    }
                }
            }
            if let Some(p) = part.filter(|_| there && !was_there) {
                card.release(p)?;
                card.settle();
            }
        }
    }
    drop(card);
    moved_off.into_iter().for_each(|p| st.held[p] = None);
    // The drafting graph is not run on its own here: per byte it costs what
    // the trunk does.
    let known = |on: fn(&Rates) -> f64| {
        let (s, b) = main.iter().map(|&i| (on(&rates[rows[i].class]), rows[i].bytes())).filter(|x| x.0 < f64::MAX).fold((0.0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
        if b == 0 { f64::MAX } else { s / b as f64 }
    };
    let (home, there) = (known(|r| r.host_s), known(|r| r.full_s));
    for i in (0..t).filter(|&i| parts[i].0 == Of::Mtp) {
        let b = rows[i].bytes() as f64;
        rates[rows[i].class] = Rates { host_s: if home < f64::MAX { home * b } else { 0.0 }, full_s: if there < f64::MAX { there * b } else { f64::MAX }, ..Rates::UNKNOWN };
    }
    st.rates = rates;
    Ok(whole)
}

/// Bytes of weights a second the host and a card read, about, and the seconds
/// of a crossing: what a plan goes by when the machine is too busy to time
/// anything. What matters is that the card is by far the faster, so that it is
/// filled, with what a token reads most of first.
const GUESSED_BPS: [f64; 2] = [1e10, 1e11];
const GUESSED_CROSS_S: f64 = 2e-5;

/// Rates by size alone, a class each. `gather[i]`: item `i` only looks rows up
/// in a table, which costs a token next to nothing on either side.
fn guesses(rows: &[Row], gather: &[bool]) -> Vec<Rates> {
    let [home, there] = GUESSED_BPS;
    let mut out = Vec::new();
    let mut set = |c: usize, bytes: f64, k: f64| {
        if out.len() <= c {
            out.resize(c + 1, Rates::UNKNOWN);
        }
        let at = |bps: f64| bytes / bps;
        out[c] = Rates {
            host_s: k * at(home),
            full_s: k * at(there),
            mixed: vec![(0.0, 2.0 * GUESSED_CROSS_S + k * at(home)), (k, 2.0 * GUESSED_CROSS_S + k * at(there))],
        };
    };
    for (i, r) in rows.iter().enumerate() {
        let read = |b: u64| if gather.get(i).copied().unwrap_or(false) { 1.0 } else { b as f64 };
        set(r.class, read(r.unit_bytes), r.k as f64);
        r.levels.iter().for_each(|l| set(l.class, read(l.bytes), 1.0));
    }
    out
}

/// Go by [`guesses`] until [`retime`].
fn guess(g: &mut Graph, st: &mut State) {
    let gather: Vec<bool> = st
        .parts
        .clone()
        .iter()
        .map(|(of, p)| p.table.is_none() && graph_of(g, *of).is_some_and(|h| h.nodes[p.nodes.clone()].iter().all(|n| matches!(n.block, Block::Embed(_)))))
        .collect();
    (st.rates, st.cross_s, st.guessed) = (guesses(&st.rows, &gather), GUESSED_CROSS_S, true);
    st.last_hold = Some("the machine is too busy to time anything");
    eprintln!("[mummu] placement: the machine is too busy to time anything, the card is filled by size until it is quiet");
}

/// Is somebody else at work, on the CPUs or on `device`? This process has
/// nothing running there when it asks.
fn others_at_work(device: &Device) -> bool {
    /// Percent of the last second. A desktop's own drawing stays below it.
    const CARD: u32 = 40;
    #[cfg(test)]
    if crate::auto::LOAD.get().is_some() {
        return crate::auto::machine_busy();
    }
    crate::auto::machine_busy() || (!crate::backend::is_flex(device) && on_nvidia(device) && crate::vram::utilization().is_some_and(|u| u.gpu > CARD))
}

/// Is `device` the card the driver's readings are of?
fn on_nvidia(device: &Device) -> bool {
    crate::backend::runtime_name(device) == "cuda" || crate::backend::inventory().gpus.first().is_some_and(|g| g.name.contains("NVIDIA"))
}

/// Were two crossings timed on one machine? Of all timings they follow the
/// load most: 1.14 ms beside other work, 0.015 without.
fn alike(a: f64, b: f64) -> bool {
    a.max(b) <= 2.0 * a.min(b) + 1e-5
}

fn median(mut s: Vec<f64>) -> f64 {
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

/// Parts and rows of a class that are timed.
const TIMED: usize = 3;

/// At most `n` of `of`, evenly spread, the first and the last included.
fn spread(of: &[usize], n: usize) -> Vec<usize> {
    if of.len() <= n || n < 2 {
        return of[..of.len().min(n)].to_vec();
    }
    (0..n).map(|i| of[i * (of.len() - 1) / (n - 1)]).collect()
}

/// What one row was seen to take: at home, in part `(hits, seconds)`, whole.
#[derive(Debug, Default)]
struct RowTimes {
    host: Option<f64>,
    part: Vec<(f64, f64)>,
    full: Option<f64>,
}

/// The rates of a class of rows running `k` experts from those `timed`: the
/// medians, and every row's points, priced between.
fn rates_of(timed: &[RowTimes], k: f64) -> Rates {
    let mid = |s: Vec<f64>| (!s.is_empty()).then(|| median(s));
    let host_s = mid(timed.iter().filter_map(|r| r.host).collect()).unwrap_or(Rates::UNKNOWN.host_s);
    let full_s = mid(timed.iter().filter_map(|r| r.full).collect()).unwrap_or(Rates::UNKNOWN.full_s);
    let mut part: Vec<(f64, f64)> = timed.iter().flat_map(|r| r.part.iter().copied()).collect();
    // The ends were timed too: no hits is the row at home, every hit the
    // row whole, so a part is priced between known ends.
    let mixed = if part.len() > 1 {
        if host_s > 0.0 {
            part.push((0.0, host_s));
        }
        if full_s < f64::MAX {
            part.push((k, full_s));
        }
        Rates::fit(&part)
    } else {
        Vec::new()
    };
    Rates { host_s, full_s, mixed }
}

/// What is read to empty the host's caches: more than the last level of any
/// host an accelerator sits in holds, on each of its core groups.
const COLD_BYTES: usize = 256 << 20;

/// Empties the host's caches when called.
fn cold_caches() -> impl Fn() {
    let other = vec![1u64; COLD_BYTES / 8];
    move || {
        std::hint::black_box(other.par_chunks(1 << 13).map(|c| c.iter().fold(0u64, |a, b| a ^ b)).reduce(|| 0, |a, b| a ^ b));
    }
}

/// Row item `r` (its router is on the card) at home, in part and whole.
fn time_rows(card: &mut Card<'_>, r: usize, t: usize, hidden: usize) -> RowTimes {
    let device = card.device.clone();
    let (units, k) = (card.rows[r].units, card.rows[r].k as f64);
    let cold = cold_caches();
    let probe = |card: &mut Card<'_>, n: usize| -> Option<(f64, f64)> {
        card.release(r).ok()?;
        card.settle();
        let on: Vec<u16> = (0..n).filter_map(|e| u16::try_from(e).ok()).collect();
        let need = card.rows[r].held(&on);
        if n > 0 && (card.room(0)? < need || card.put(0, r, &on).is_err()) {
            return None;
        }
        let f = routed(card.g).find(|f| f.layer == r - t)?;
        let steps = card.g.static_form_ok(&device);
        let (s, runs) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| time_row(f, hidden, &device, steps, &cold))).ok()?;
        let total: u64 = runs.iter().sum();
        let hits: u64 = runs[..n].iter().sum();
        Some((if total > 0 { k * hits as f64 / total as f64 } else { k }, s))
    };
    let mut out = RowTimes::default();
    if let Some((_, s)) = probe(card, 0) {
        out.host = Some(s);
        // The busiest experts are what a part holds: most runs hit.
        out.part = [units / 4, units / 2, units * 3 / 4, units * 7 / 8].into_iter().filter(|n| *n > 0).filter_map(|n| probe(card, n)).collect();
        out.full = probe(card, units).map(|x| x.1);
    }
    let _ = card.release(r);
    card.settle();
    out
}

/// What the saved use counts are under. The version is bumped whenever what
/// a count means changes (how runs are counted, faded or read back), so
/// counts of the old meaning are never planned from as if they were new.
fn use_key(id: &str) -> String {
    format!("expert-use-v1-{id}")
}

fn rates_key(id: &str, device: &Device) -> String {
    // v13 (v12 is another change's, landing first): a part's card price no
    // longer carries the crossing its timing included (see `part_card_s`),
    // so earlier prices are not read back.
    format!("place-rates-v13-{id}-{}-{}", crate::persist::cpu_fingerprint(), side(device))
}

/// The accelerator as saved things are keyed by it, or the host.
fn side(device: &Device) -> String {
    if crate::backend::is_flex(device) {
        return "host".into();
    }
    format!("{}-{}g", crate::backend::runtime_name(device), card().map_or(0, |c| c.0) >> 30)
}

fn read<T: serde::de::DeserializeOwned>(key: &str) -> Option<T> {
    crate::persist::read(key).and_then(|j| serde_json::from_str(&j).ok())
}

fn write<T: serde::Serialize>(key: &str, v: &T) {
    if let Ok(j) = serde_json::to_string(v) {
        crate::persist::write(key, &j);
    }
}

/// Change what [`place_within`] was given; the next [`idle`] or
/// [`after_request`] follows it.
pub fn limit(g: &mut Graph, most: u64) {
    with(g, |_, st| {
        if st.most != most {
            if most == 0 {
                st.last_hold = Some("the card is given to another program");
            }
            // Whatever it amounts to, the next look is a full one.
            (st.most, st.looked) = (most, (u64::MAX, 0.0));
        }
    });
}

/// Other programs make the host and the card this many times slower: plans
/// from here on price both sides so. Give averages over minutes, or weights
/// move with every burst.
pub fn pressed(g: &mut Graph, host: f64, card: f64) {
    with(g, |_, st| st.slow = [host.max(1.0), card.max(1.0)]);
}

fn extra_key(id: &str, device: &Device) -> String {
    format!("place-extra-v1-{id}-{}", side(device))
}

fn extra_floor_key(id: &str, device: &Device) -> String {
    format!("place-extra-floor-v1-{id}-{}", side(device))
}

/// `extra` and its floor after `clean` requests without a failure, or `None`
/// where nothing may move yet. Above the floor, halving stops at the floor;
/// at the floor, only the much longer [`QUIET`] stretch lets both fall, by
/// half, so the amount that failed is tried again only after the machine has
/// been quiet for a long while — and a failure there raises the floor again.
fn decayed_extra(extra: u64, floor: u64, clean: usize) -> Option<(u64, u64)> {
    let halved = |e: u64| Some(e / 2).filter(|e| *e >> 26 > 0).unwrap_or(0);
    if extra > floor {
        return (clean >= RECENT).then(|| (halved(extra).max(floor.min(extra)), floor)).filter(|(next, _)| *next < extra);
    }
    (clean >= QUIET && floor > 0).then(|| { let next = halved(floor); (extra.min(next), next) })
}

/// The accelerator ran out of memory with the weights `id` on it: the
/// reserve was too small for what was asked. The next load keeps twice as
/// much more free, on this machine, whatever process loads it; as long as
/// nothing fails, that is halved every few requests, but never below an
/// amount that already failed until a much longer quiet stretch has passed
/// ([`QUIET`]; #235 and #239 freed room after a failure, neither kept
/// the halving from buying the same failure again).
pub fn out_of_memory(id: &str, device: &Device) {
    let (key, total) = (extra_key(id, device), card().map_or(0, |c| c.0));
    let before = read::<u64>(&key).unwrap_or(0);
    let after = more_extra(before, total);
    write(&key, &after);
    // `before` is an amount that failed: the ordinary halving may not return
    // below it, however many clean requests pass.
    let floor = read::<u64>(&extra_floor_key(id, device)).unwrap_or(0).max(before);
    write(&extra_floor_key(id, device), &floor);
    eprintln!("[mummu] placement: out of device memory: {} MiB more stay free from the next load on (before: {})", after >> 20, before >> 20);
}

/// A sixteenth of the card, then doubling to half of it: a request that runs
/// out with half the card free does not fit beside this model, and holding
/// more back would only empty the card.
fn more_extra(before: u64, total: u64) -> u64 {
    (before * 2).clamp(total / 16, total / 2)
}

/// What auto's race of the arms is saved under. The version is bumped
/// whenever the arms, or the counts they are raced under, change meaning:
/// the race then runs again instead of answering from the old counts.
#[must_use]
pub fn race_id(id: &str, device: &Device) -> String {
    format!("graph-{id}-place12-{}", crate::backend::runtime_name(device))
}

/// Have every rate a plan for `room` can use: the saved ones, then a timing
/// of what those lack and there is room for.
///
/// # Errors
/// As [`measure`].
fn know_rates(g: &mut Graph, st: &mut State, room: u64) -> Result<(), String> {
    let key = rates_key(&st.id, &st.device);
    if st.rates.is_empty()
        && let Some(s) = read::<Saved>(&key).filter(|s| s.classes == st.classes() && s.rates.len() == s.classes.len())
    {
        (st.rates, st.cross_s) = (s.rates, s.cross_s);
    }
    let which = st.unknown(room);
    let never = which.iter().any(|&c| st.rates.get(c).is_none_or(|r| r.host_s <= 0.0));
    if which.is_empty() || (st.tried > 0 && room <= st.tried && !never) {
        return Ok(());
    }
    // On the host alone only the levels of one part are weighed, and other
    // work slows them alike.
    if !st.hosted() && others_at_work(&st.device) {
        if never {
            guess(g, st);
        }
        return Ok(());
    }
    let before = (st.rates.clone(), st.cross_s);
    if !time_and_save(g, st, room, &which, &|| false)? && !st.hosted() {
        (st.rates, st.cross_s) = before;
        if never {
            guess(g, st);
        }
    }
    Ok(())
}

/// A trunk part's price on the accelerator, from its timed span. The slots
/// it was timed entering with are the host's, so every timed run first
/// crosses to the card: a small part came out at that crossing's floor
/// (0.015 ms on a quiet card) whatever its own work, and the chain solver
/// charges a crossing again where the plan cuts. Net of one crossing, and
/// never below nothing: a part between two on the card pays no crossing.
fn part_card_s(timed_s: f64, cross_s: f64) -> f64 {
    (timed_s - cross_s.max(0.0)).max(0.0)
}

/// One class's timing as it is said. A trunk part (one unit) has no
/// in-part state, so none is claimed for it; a leg that was not timed says
/// only that, never a reason the timing does not know (no room, a failed
/// upload and a stopped timing all leave the same `UNKNOWN`), and an
/// untimed home leg is not 0.000 ms.
fn rates_line(c: usize, units: usize, r: &Rates) -> String {
    // At home nothing timed is 0; on the card it is `MAX`, and 0 there is a
    // part whose whole timed span was the crossing (`part_card_s`).
    let ms = |s: f64, known: bool| if known { format!("{:.3} ms", s * 1e3) } else { "not timed".into() };
    let part = if units <= 1 {
        String::new()
    } else {
        let first = r.mixed.first().map_or(f64::MAX, |&(_, s)| s);
        format!(", from {} in part", ms(first, first < f64::MAX))
    };
    format!("[mummu] placement: weights of kind {c}: {} at home, {} on the accelerator{part}", ms(r.host_s, r.host_s > 0.0), ms(r.full_s, r.full_s < f64::MAX))
}

/// [`measure`] what `which` names; saved, and `true`, when nobody was at work
/// beside it from its start to its end and `stop` did not end it. Timings
/// taken beside other work were once saved because it paused where the load
/// was read: a card said to be 35 times slower than it is stayed empty for
/// every load from then on.
///
/// # Errors
/// As [`measure`].
fn time_and_save(g: &mut Graph, st: &mut State, room: u64, which: &[usize], stop: &dyn Fn() -> bool) -> Result<bool, String> {
    st.tried = room.max(1);
    let rows = st.items();
    let (device, hidden) = (st.device.clone(), g.hidden);
    let cross = || (!crate::backend::is_flex(&device)).then(|| crossing(hidden, &device, &crate::backend::cpu_device()));
    let (watch, first) = (crate::spec::LoadWatch::start(), cross());
    if !measure(g, st, &rows, room, which, stop)? {
        return Ok(false);
    }
    let same = match (first, cross()) {
        // A test says itself how busy the machine is.
        #[cfg(test)]
        _ if crate::auto::LOAD.get().is_some() => true,
        (Some(a), Some(b)) => alike(a, b) && (st.cross_s <= 0.0 || alike(a, st.cross_s)),
        _ => true,
    };
    let quiet = same && !crate::auto::was_busy(&watch) && !crate::auto::machine_busy();
    let classes = st.classes();
    for (c, r) in st.rates.iter().enumerate().filter(|(c, _)| which.contains(c)) {
        eprintln!("{}", rates_line(c, classes.get(c).map_or(1, |&(_, units, _)| units), r));
    }
    // Only what was timed is saved as known: the rest is UNKNOWN there too,
    // and the next load with the room for it times it.
    if quiet {
        write(&rates_key(&st.id, &st.device), &Saved { classes: st.classes(), rates: st.rates.clone(), cross_s: st.cross_s });
    }
    Ok(quiet)
}

/// The looks [`retime`] took for a quiet moment.
#[derive(Debug, Clone, Copy, Default)]
pub struct Looks {
    last: Option<Instant>,
    /// Those no timing came of: the machine was busy, or somebody wanted the
    /// model before it was over.
    pub in_vain: u32,
}

impl Looks {
    /// Is it time for the next?
    #[must_use]
    pub fn due(&self, now: Instant) -> bool {
        self.last.is_none_or(|t| now.saturating_duration_since(t) >= ASKED)
    }

    /// One is taken, in vain until a timing came of it.
    pub fn take(&mut self, now: Instant) {
        self.last = Some(now);
        self.in_vain = self.in_vain.saturating_add(1);
    }
}

/// How long the race of a model's settings ([`crate::auto::KnobTuning`]) waits
/// for its weights to be timed, which run where a guess put them. The timing
/// comes first: what is raced before it is raced for a placement that may
/// change. But some machines are never quiet.
#[derive(Debug, Clone, Copy)]
pub struct Patience {
    /// Looks in vain after which it goes on where the weights are.
    pub looks: u32,
    /// For how long at first, until the next look.
    pub slice: Duration,
    /// Each slice is longer than the one before, up to this: a model that
    /// takes a whole slice to get going would never end it.
    pub longest: Duration,
}

impl Patience {
    /// An idle server's.
    pub const SERVED: Self = Self { looks: 10, slice: Duration::from_secs(180), longest: Duration::from_secs(600) };

    /// May the race go on now, and for how long (`None` inside: to its end)?
    /// `looks`: [`guessed`]. `picked`: it is over where the weights are, and
    /// goes on once they are timed.
    #[must_use]
    pub fn turn(&self, looks: Option<Looks>, picked: bool, now: Instant) -> Option<Option<Duration>> {
        let Some(looks) = looks else { return Some(None) };
        let slices = looks.in_vain.checked_sub(self.looks).filter(|_| !picked && !looks.due(now))?;
        Some(Some((self.slice + self.slice / 3 * slices).min(self.longest)))
    }
}

/// The next look is due.
#[cfg(test)]
pub(crate) fn look_again(g: &Graph) {
    if let Some(s) = lock(g).as_mut() {
        s.looks.last = None;
    }
}

/// The looks taken so far, while `g` runs where a guess put it for want of a
/// quiet moment; `None`: it does not.
#[must_use]
pub fn guessed(g: &Graph) -> Option<Looks> {
    lock(g).as_ref().filter(|s| s.guessed).map(|s| s.looks)
}

/// Does `g` run where a guess put it, and is it time to look for a quiet
/// moment ([`retime`])?
#[must_use]
pub fn retime_due(g: &Graph) -> bool {
    guessed(g).is_some_and(|l| l.due(Instant::now()))
}

/// Where `g`'s weights are, for choices timed there to be told from others.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Where {
    /// What is on the accelerator and how; of a row's experts how many, not
    /// which: those follow the tokens. Empty: not placed.
    pub(crate) plan: String,
    /// A guess put them there.
    pub(crate) guess: bool,
}

pub(crate) fn whereabouts(g: &Graph) -> Where {
    lock(g).as_ref().map_or_else(Where::default, |s| Where {
        plan: s.held.iter().enumerate().filter_map(|(i, h)| h.as_ref().map(|(level, on)| format!("{i}.{level}.{} ", on.len()))).collect(),
        guess: s.guessed,
    })
}

/// For a graph nobody wants now that was placed while the machine was busy:
/// once it is quiet, looking once a minute, time its weights and place it by
/// that. Whether it did, and weights moved. `stop` is asked between two
/// weights; stopped, or no longer quiet, the graph goes on as it was. The
/// timing takes everything off the card first, so what waits for the model
/// then waits for one row's timing and the upload.
pub fn retime(g: &mut Graph, stop: &dyn Fn() -> bool) -> bool {
    with(g, |g, st| {
        if !st.guessed || st.racing.is_some() || !st.looks.due(Instant::now()) {
            return false;
        }
        st.looks.take(Instant::now());
        let Some(room) = st.room().filter(|_| !others_at_work(&st.device)) else { return false };
        g.decode_session.clear();
        let (rates, cross_s, held) = (std::mem::take(&mut st.rates), st.cross_s, st.held.clone());
        (st.cross_s, st.guessed) = (0.0, false);
        let which = st.unknown(room);
        let done = time_and_save(g, st, room, &which, stop);
        if matches!(done, Ok(true)) {
            served(replan(g, st, None, room));
            st.say();
            return true;
        }
        if let Err(e) = done {
            eprintln!("[mummu] placement: {e}");
        }
        (st.rates, st.cross_s, st.guessed) = (rates, cross_s, true);
        served(settle(g, st, Plan { arm: st.arm, rows: held, predicted_s: 0.0 }, room).map(|_| ()));
        false
    })
    .unwrap_or(false)
}

/// Decide where `g`'s weights run and put them there (module docs). `g` was
/// loaded on the host and is to run on `device`; or its loader put the trunk
/// on `device` already, and only its experts are placed. Does nothing for a
/// graph that runs on the host, is placed already, or whose experts have
/// another home than the host.
///
/// # Errors
/// The trunk is on the host and cannot be moved.
pub fn place(g: &mut Graph, id: &str, device: &Device) -> Result<(), String> {
    place_within(g, id, device, u64::MAX)
}

/// [`place`] with at most `most` bytes of weights on the device, however
/// much is free there: a card shared by agreement, or a test's small one.
///
/// # Errors
/// As [`place`].
pub fn place_within(g: &mut Graph, id: &str, device: &Device, most: u64) -> Result<(), String> {
    let pool = pool_of(g);
    let foreign = pool.as_ref().is_some_and(|p| (0..p.num_layers()).any(|l| p.row_len(l) == 0 || !p.home(l, 0).on_host()));
    let hosted = crate::backend::is_flex(device);
    if hosted && g.sources.is_none() || foreign || state(g).is_some() {
        return Ok(());
    }
    let trunk_at_home = g.nodes.iter().all(|n| match &n.block {
        Block::RmsNorm(m) => crate::backend::is_flex(&m.gamma.val().device()),
        _ => true,
    });
    if !trunk_at_home && pool.is_none() {
        return Ok(());
    }
    crate::backend::tight_memory(device);
    // The reserve is what requests take with the whole model there.
    let mut parts: Vec<(Of, Part)> = Vec::new();
    if trunk_at_home {
        rehome::movable(g)?;
        parts.extend(rehome::parts(g).into_iter().map(|p| (Of::Main, p)));
        if let Some(m) = g.mtp.as_deref().filter(|m| rehome::movable(m).is_ok()) {
            let row = m.nodes.iter().find_map(|n| n.block.routed().map(|r| r.layer));
            parts.push((Of::Mtp, Part { nodes: 0..m.nodes.len(), table: None, row }));
        }
        parts.iter().filter(|p| p.0 == Of::Main).for_each(|(_, p)| rehome::run_on(g, p, device));
    }
    let widest = widest_piece();
    let seen = read::<Seen>(&seen_key(id, device, widest)).unwrap_or_default();
    let reserve = if hosted { 0 } else { reserve(g, IDLE_CTX, widest, device, seen.bytes) };
    if trunk_at_home {
        let host = crate::backend::cpu_device();
        g.nodes.iter_mut().for_each(|n| n.device = Some(host.clone()));
        if let Some(m) = g.mtp.as_mut().and_then(Arc::get_mut) {
            m.nodes.iter_mut().for_each(|n| n.device = Some(host.clone()));
        }
    }
    // A trunk its loader put there has to have landed to be counted.
    if !hosted {
        let _ = Device::sync(device);
        crate::backend::return_memory(device);
    }
    let mut classes = Vec::new();
    let mut rows = describe_parts(g, &parts, device, &mut classes);
    let (best, level) = first_levels(g, &parts, id, device);
    if let (Some(from), Some(p)) = (g.sources.clone(), &pool) {
        from.experts_at(p, level)?;
    }
    let pool_rows = pool.as_ref().map_or_else(Vec::new, |p| describe_rows(g, p, &mut classes));
    let units: Vec<usize> = pool_rows.iter().map(|r| r.units).collect();
    rows.extend(pool_rows);
    let t = parts.len();
    let mut st = State {
        links: parts.iter().enumerate().map(|(i, (_, p))| Link { part: i, row: p.row.map(|r| r + t) }).collect(),
        stream: current_stream(),
        home: vec![None; t],
        stale: false,
        best,
        level,
        away: (0..t).map(|_| None).collect(),
        copies: Copies::default(),
        parts,
        reserve,
        ctx: IDLE_CTX,
        piece: widest,
        wide: widest,
        extra_floor: read(&extra_floor_key(id, device)).unwrap_or(0),
        // An amount that failed is kept even where the halving of an older
        // build had already gone below it.
        extra: read(&extra_key(id, device)).unwrap_or(0).max(read(&extra_floor_key(id, device)).unwrap_or(0)),
        clean: 0,
        contexts: VecDeque::new(),
        helds: VecDeque::new(),
        slow: [1.0; 2],
        rooms: VecDeque::new(),
        seen,
        recorded: read(&recorded_key(id, device)).unwrap_or(0),
        recordings: Arc::default(),
        beside: 0,
        most,
        looked: (0, 0.0),
        usage: read(&use_key(id)).filter(|u: &Usage| u.fits(&units)).unwrap_or_default(),
        id: id.to_string(),
        device: device.clone(),
        held: vec![None; rows.len()],
        rows,
        rates: Vec::new(),
        cross_s: 0.0,
        guessed: false,
        looks: Looks::default(),
        tried: 0,
        unsaved: 0,
        arm: Arm::Host,
        predicted_s: 0.0,
        settled: 0,
        upload_bps: 0.0,
        racing: None,
        steps: 0,
        pace: Pace::default(),
        trial: None,
        still: 0,
        fresh: Fresh::default(),
        last_hold: None,
    };
    st.open_levels();
    if crate::trace::on("place") {
        eprintln!("[place] free {:?} MiB, pool {:?}, room {:?} MiB", card().map(|c| c.1 >> 20), device.memory_pool_usage(), st.room().map(|r| r >> 20));
    }
    // No reading, no room: a weight always runs at home, an allocation that
    // fails cannot be taken back.
    let room = st.room().unwrap_or(0);
    replan(g, &mut st, None, room)?;
    if let Some(from) = &g.sources {
        from.loaded()?;
    }
    st.say();
    *lock(g) = Some(st);
    Ok(())
}

/// Make the plan of `arm` (`None`: the one auto picked) for `room` and apply
/// it: everything when it fits, and then nothing is timed.
///
/// # Errors
/// Weights could not be read.
fn replan(g: &mut Graph, st: &mut State, arm: Option<Arm>, room: u64) -> Result<(), String> {
    let rows = st.items();
    let mut room = room;
    let mut all = st.problem(&rows, &[room]).all().filter(|_| !st.hosted());
    if all.is_none() && !st.hosted() && st.piece > PIECE {
        // Not beside room for the widest pieces: narrower ones from here on,
        // and the weights get the difference.
        let before = st.reserve;
        (st.piece, st.wide) = (PIECE, PIECE);
        st.reserve = reserve(g, st.ctx, st.piece, &st.device, st.seen_floor(st.ctx)).min(before);
        room = (room + before - st.reserve).min(st.most);
        all = st.problem(&rows, &[room]).all();
        if all.is_none() {
            // `room` was made beside the wider reserve, recorded step and
            // all. Beside the narrower one the whole model may fit with no
            // room owed that step ([`State::recorded_owed`]): give it that
            // room back, never more than the card has now, and only for
            // placing everything.
            let room_whole = (room + st.recorded).min(st.most).min(st.room().unwrap_or(room));
            if room_whole > room && let Some(p) = st.problem(&rows, &[room_whole]).all() {
                (room, all) = (room_whole, Some(p));
            }
        }
    }
    let plan = match all {
        Some(p) => p,
        None if st.undecided() => {
            know_rates(g, st, room)?;
            let pick = || crate::auto::cached_pick(&race_id(&st.id, &st.device), KNOB).map_or(RACED[0], |s| RACED[s.min(RACED.len() - 1)]);
            stay_put(&st.held, st.problem(&rows, &[room]).solve(arm.unwrap_or_else(pick), &st.costs()))
        }
        None => Plan { arm: Arm::Host, rows: vec![None; rows.len()], predicted_s: 0.0 },
    };
    settle(g, st, plan, room).map(|_| ())
}

/// The best level this machine can hold `g`'s weights at, and the level to
/// start from: the one auto picked for this graph here, else for these
/// weights loaded as floats, else [`source::Q8`] until it has.
fn first_levels(g: &Graph, parts: &[(Of, Part)], id: &str, device: &Device) -> (u16, u16) {
    if g.sources.is_none() {
        return (source::EXACT, source::EXACT);
    }
    let host = crate::backend::cpu_device();
    let on_card = if crate::backend::is_flex(device) { 0 } else { card().map_or(0, |c| c.1) };
    let fits = |r: &u16| {
        let need: u64 = parts.iter().map(|(_, p)| rehome::bytes_at(g, p, &host, *r)).sum();
        crate::auto::mem_available_bytes().is_none_or(|a| need <= a / 100 * 85 + on_card)
    };
    let best = (source::EXACT..source::RANKS).find(fits).unwrap_or(source::Q4);
    let here = crate::auto::cached_pick(&level_race_id(id, best, device), LEVEL_KNOB).and_then(|s| u16::try_from(s).ok()).map(|s| best + s);
    let as_floats = || crate::auto::cached_pick(&format!("graph-{id}"), LEVEL_KNOB).and_then(|s| u16::try_from(s).ok());
    (best, here.or_else(as_floats).unwrap_or(source::Q8).clamp(best, source::Q4))
}

/// Have every part that is not on the device run on the host, its weights
/// read at the level `at` names. Nothing to do for a graph that came with
/// its weights.
///
/// # Errors
/// A read that fails and leaves a part without weights.
fn bring_home(g: &mut Graph, st: &mut State, at: impl Fn(usize) -> u16) -> Result<(), String> {
    let Some(from) = g.sources.clone() else { return Ok(()) };
    let host = crate::backend::cpu_device();
    for i in 0..st.parts.len() {
        let level = at(i);
        if st.held.get(i).is_some_and(Option::is_some) || st.home[i] == Some(level) {
            continue;
        }
        let (of, part) = st.parts[i].clone();
        let Some(h) = graph_of(g, of) else { continue };
        match rehome::read_in(h, &from, &part, &host, level) {
            Ok(()) => (st.home[i], st.stale) = (Some(level), true),
            Err(e) if st.home[i].is_none() => return Err(e),
            Err(e) => eprintln!("[mummu] placement: a part stays at the level it has: {e}"),
        }
    }
    if std::mem::take(&mut st.stale) {
        // Twins are found by the address of the weights they shadow, and
        // some of those are gone.
        crate::flex::registry::clear();
        rehome::warm_host(g);
    }
    Ok(())
}

/// [`place`] for a graph whose weights were loaded onto a device: its
/// experts, by the weights id their file's blocks are registered under.
pub(super) fn place_loaded(g: &mut Graph) {
    // The first routed layer has a router, its own or its block's.
    let router = g.nodes.iter().find_map(|n| match &n.block {
        Block::Route(r) => Some(&r.router),
        b => b.routed().and_then(|r| r.way().router()),
    });
    let Some((device, id)) = routed(g).next().zip(router).map(|(r, router)| {
        let home = r.pool.home(r.layer, 0);
        let id = match (home.packed(), home.kquant_sites()) {
            (Some((row, _)), _) => row.group().to_string(),
            (None, Some(s)) => s[0].group().to_string(),
            (None, None) => "float".to_string(),
        };
        (router.linear.weight.val().device(), id)
    }) else {
        return;
    };
    if let Err(e) = place(g, &id, &device) {
        eprintln!("[mummu] placement: {e}; the experts run on the host");
    }
}

fn lock(g: &Graph) -> std::sync::MutexGuard<'_, Option<State>> {
    g.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Bring every trunk part home and forget the placement: `g` is about to go.
/// Drop what this returns after `g`'s weights: that is when the pages they
/// held go back to the driver.
#[must_use = "dropping it hands the card's pages back: after the weights"]
pub fn withdraw(g: &mut Graph) -> Option<State> {
    let mut st = lock(g).take()?;
    st.fresh.sent = None;
    // Read from a file, nothing was left behind to come back to.
    for (away, (of, part)) in st.away.iter_mut().zip(&st.parts) {
        if let (Some(a), Some(g)) = (away.take(), graph_of(g, *of)) {
            on_stream(st.stream, || rehome::recall(g, part, a));
        }
    }
    Some(st)
}

/// Are some of `g`'s weights on an accelerator by this module's plan?
pub(super) fn placed(g: &Graph) -> bool {
    state(g).is_some()
}

/// Is `g` placed?
fn state(g: &Graph) -> Option<()> {
    lock(g).as_ref().map(|_| ())
}

/// [`State`] out of `g` for as long as `f` moves `g`'s weights.
fn with<R>(g: &mut Graph, f: impl FnOnce(&mut Graph, &mut State) -> R) -> Option<R> {
    let mut st = lock(g).take()?;
    if let Some(pool) = pool_of(g).filter(|_| st.fresh.sent.is_some()) {
        land(&pool, &mut st, &[]);
    }
    let r = f(g, &mut st);
    *lock(g) = Some(st);
    Some(r)
}

/// Apply `plan` and record what came of it; whether it landed whole. A plan
/// that stopped early is not recorded as done: what is held is what the
/// device confirmed, and the caller keeps no trial of a move that did not
/// happen.
///
/// # Errors
/// As [`bring_home`].
fn settle(g: &mut Graph, st: &mut State, mut plan: Plan, room: u64) -> Result<bool, String> {
    let rows = st.rows.clone();
    // The drafting graph shares the head's copy: it leaves before the head.
    let head = st.parts.iter().rposition(|(of, _)| *of == Of::Main);
    let mtp = st.parts.iter().position(|(of, _)| *of == Of::Mtp);
    if let (Some(h), Some(m)) = (head, mtp)
        && plan.rows[h].is_none()
    {
        plan.rows[m] = None;
        if let Some(r) = st.links[m].row {
            plan.rows[r] = None;
        }
    }
    let before = card().map_or(0, |c| c.1);
    let mut held = std::mem::take(&mut st.held);
    let moves = held != plan.rows;
    if moves {
        st.pace = Pace::default();
        // Recorded steps and their state are of the weights as they were,
        // unless experts only change places in their banks.
        let swap = |h: &Option<(usize, Vec<u16>)>, w: &Option<(usize, Vec<u16>)>, r: &Row| h == w || matches!((h, w), (Some(h), Some(w)) if r.units > 1 && h.0 == w.0 && h.1.len() == w.1.len());
        if !held.iter().zip(&plan.rows).zip(&rows).all(|((h, w), r)| swap(h, w, r)) {
            g.decode_session.clear();
        }
        let mut card = Card::new(g, st, &rows, room);
        card.bytes = plan::held_bytes(&held, &rows, 0);
        card.there = there(&held, card.parts.len());
        let stopped = if let Err(e) = plan::apply(&mut card, &rows, &mut held, &plan.rows) {
            eprintln!("[mummu] placement stopped early, the rest runs on the host: {e}");
            true
        } else {
            false
        };
        let sent = card.sent;
        drop(card);
        if stopped {
            st.last_hold = Some("a move stopped early; the rest runs on the host");
        }
        if sent.1 > 0.0 {
            st.upload_bps = sent.0 as f64 / sent.1;
        }
    }
    st.held = held;
    let home: Vec<u16> = (0..st.parts.len()).map(|i| st.home_level(i)).collect();
    if (0..home.len()).any(|i| st.held[i].is_none() && st.home[i] != Some(home[i])) && g.sources.is_some() {
        g.decode_session.clear();
    }
    bring_home(g, st, |i| home[i])?;
    if !st.hosted() {
        on_stream(st.stream, || crate::backend::return_memory(&st.device));
    }
    if crate::trace::on("place") {
        eprintln!("[place] free {} -> {} MiB for {} MiB held", before >> 20, card().map_or(0, |c| c.1) >> 20, st.held_bytes() >> 20);
    }
    let now = st.items();
    st.predicted_s = if st.rates.is_empty() { 0.0 } else { st.problem(&now, &[]).predict(&st.costs(), &st.held) };
    st.arm = plan.arm;
    st.settled_now();
    Ok(st.held == plan.rows)
}

/// Bytes a request of `ctx` tokens may need beside the weights: the graph's
/// state, the [`transients`] of a prompt piece of `piece` tokens, and the pages all of it is carved
/// from ([`pages`]). Never less than requests were seen to take
/// (`seen`, [`note_request`]).
fn reserve(g: &Graph, ctx: usize, piece: usize, device: &Device, seen: u64) -> u64 {
    let transients = transients(&g.piece_memory(ctx.saturating_sub(piece), false), piece);
    (g.static_bytes(1, ctx, device) + transients + pages(device)).max(seen)
}

/// The context the reserve is made for, from the last requests' contexts:
/// their longest once [`RECENT`] of them are known, so chat memory none of
/// them used is lent to the experts (every GB of it holds several hundred;
/// short chats on a 35B used 467 MiB beside the weights of a reserve of
/// about 2,217 MiB). Before that many, [`IDLE_CTX`] at least: one short
/// chat is no evidence the next is short, and lending then reclaiming
/// would move experts for nothing. Never less than a prompt piece of
/// state beside its transients. A longer chat takes the room back before
/// it runs ([`before_request`], [`make_room`]), and its context stands in
/// the last [`RECENT`] until shorter ones push it out, so alternating
/// traffic does not lend.
fn reserve_ctx(contexts: &VecDeque<usize>) -> usize {
    let recent = contexts.iter().copied().max().unwrap_or(0);
    if contexts.len() >= RECENT { recent.max(PIECE) } else { recent.max(IDLE_CTX) }
}

/// What a reserve for `ctx` keeps at least, from what requests were seen
/// to take. A measurement at a longer context is no evidence about the
/// short chats the reserve is lent down to ([`reserve_ctx`]), so there the
/// last prompts' own measurements floor it; anywhere else the saved one
/// does, as before.
fn seen_floor(seen: Seen, contexts: &VecDeque<usize>, helds: &VecDeque<u64>, ctx: usize) -> u64 {
    if reserve_ctx(contexts) < IDLE_CTX && ctx <= reserve_ctx(contexts) { helds.iter().copied().max().unwrap_or(0) } else { seen.bytes }
}

/// One page of every size `device`'s allocator hands out. It takes memory
/// from the driver a page at a time, a small tensor's as well: a request of
/// any size may open one more of each.
fn pages(device: &Device) -> u64 {
    crate::backend::transient_memory(device).map_or(0, |m| m.1)
}

/// What a model's requests were seen to take, read in pieces of `piece`
/// tokens, is saved under. A wider piece takes more, and must not make the
/// reserve of a narrower one larger.
fn seen_key(id: &str, device: &Device, piece: usize) -> String {
    let wide = if piece > widest_piece() { format!("-{piece}") } else { String::new() };
    format!("request-memory-v3-{id}-{}{wide}", crate::backend::runtime_name(device))
}

/// The most a request was seen to take, and its context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Seen {
    bytes: u64,
    ctx: usize,
}

impl Seen {
    /// What is known after a request of `ctx` tokens for which the allocator
    /// held `held` bytes. More counts, up to half of a card of `total`: the
    /// allocator serves the whole process, so another tenant's memory is in
    /// `held` too. Less counts once the context is as long as the one the
    /// number is from. A number that could only grow kept 11 GiB of a 16 GiB
    /// card empty in every later process, after one that had other tensors
    /// on it (2026-12-23).
    fn after(self, held: u64, ctx: usize, total: Option<u64>) -> Self {
        let bytes = total.map_or(held, |t| held.min(t / 2));
        if bytes > self.bytes || ctx >= self.ctx { Self { bytes, ctx } } else { self }
    }
}

/// A prompt of `ctx` tokens just ran: what the allocator holds for it beside
/// the weights (which are persistent, not in its pools) is what the next one
/// takes. The idle reserve keeps at least that.
pub(super) fn note_request(g: &Graph, ctx: usize) {
    if ctx > IDLE_CTX {
        return;
    }
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return };
    let held = crate::backend::transient_memory(&st.device).map_or(0, |m| m.0);
    if crate::trace::on("place") {
        eprintln!("[place] {ctx} tokens: allocator {} MiB beside the weights, reserve {} MiB, {:?}", held >> 20, st.reserve >> 20, st.device.memory_pool_usage());
    }
    st.helds.push_back(held);
    if st.helds.len() > RECENT {
        st.helds.pop_front();
    }
    let seen = st.seen.after(held, ctx, card().map(|c| c.0));
    if seen != st.seen {
        st.seen = seen;
        write(&seen_key(&st.id, &st.device, st.piece), &seen);
        // Less is for the next load: what this one holds is laid out already.
        st.reserve = st.reserve.max(st.seen_floor(st.ctx));
    } else if reserve_ctx(&st.contexts) < IDLE_CTX {
        // Lent down to short chats: what they were just seen to take is
        // the floor, and it may have grown past the lent reserve.
        st.reserve = st.reserve.max(st.seen_floor(st.ctx));
    }
}

/// Run a prompt of `tokens` through a placed graph: its experts go the way
/// that was fastest for such prompts, in the memory kept for them.
pub(super) fn prompt<R>(g: &Graph, tokens: usize, f: impl FnOnce() -> R) -> R {
    let Some(pool) = pool_of(g) else { return f() };
    let (kept, key, device) = {
        let slot = lock(g);
        let Some(st) = slot.as_ref() else { return f() };
        (st.reserve, format!("prompt-lending-v3-{}-{}", st.id, crate::backend::runtime_name(&st.device)), st.device.clone())
    };
    pool.keep_for_prompts(kept);
    if !crate::nn::kquant_gpu::supported(&device) || !(0..pool.num_layers()).any(|l| pool.away(l, &device)) {
        return f();
    }
    pool.lend_by_clock(tokens, &key, f)
}

/// What a model's recorded decode step takes is saved under.
fn recorded_key(id: &str, device: &Device) -> String {
    format!("recorded-memory-v1-{id}-{}", crate::backend::runtime_name(device))
}

/// The bytes of a set of recordings, counted while this lives.
pub(super) struct Recordings(Arc<AtomicU64>, u64);

impl Drop for Recordings {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::Relaxed);
    }
}

/// What the next set of recordings is expected to take after one took `took`,
/// where `before` was expected: more counts at once, up to half of a card of
/// `total`, less by half the difference each time. A number that could only
/// grow would keep its room empty for good after one odd reading
/// ([`Seen::after`]). Nothing measured says nothing.
fn expected_recording(before: u64, took: u64, total: Option<u64>) -> u64 {
    let took = total.map_or(took, |t| took.min(t / 2));
    if took == 0 { before } else { took.max(took + before.saturating_sub(took) / 2) }
}

/// A set of recordings of `g`'s decode step took `bytes`: the next one will
/// too, so weights leave it that much from the next plan on.
pub(super) fn note_recorded(g: &Graph, bytes: u64) -> Option<Recordings> {
    let mut slot = lock(g);
    let st = slot.as_mut()?;
    let expect = expected_recording(st.recorded, bytes, card().map(|c| c.0));
    if expect != st.recorded {
        st.recorded = expect;
        write(&recorded_key(&st.id, &st.device), &expect);
    }
    st.recordings.fetch_add(bytes, Ordering::Relaxed);
    Some(Recordings(Arc::clone(&st.recordings), bytes))
}

/// Is there room on the card for one more set of recordings beside the ones
/// there are, with what requests take left free?
pub(super) fn room_to_record(g: &Graph) -> bool {
    let slot = lock(g);
    let (Some(st), Some((total, free))) = (slot.as_ref(), card()) else { return true };
    let taken = crate::backend::transient_memory(&st.device).map_or(0, |m| m.0);
    free >= st.recorded + total / GUARD_SHARE + (st.reserve + st.extra).saturating_sub(taken)
}

/// Attempts in progress ([`attempt`]).
static RECOVERING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Is a forward running whose failed allocations are handled here (its
/// weights go home and it runs again)? A host watching for device failures
/// ignores those; one that cannot be handled panics on the caller's thread.
#[must_use]
pub fn recovering() -> bool {
    RECOVERING.load(std::sync::atomic::Ordering::SeqCst) > 0
}

/// Forwards that did not fit beside the weights and ran again (a prompt in
/// smaller pieces, a decode step read again). The recovery is right for a
/// server and wrong to pass unnoticed in a test: #206 and #219 reached main
/// failing allocations on long 35B prompts because nothing counted these.
static DID_NOT_FIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many forwards have not fit beside the weights in this process.
#[must_use]
pub fn did_not_fit() -> usize {
    DID_NOT_FIT.load(std::sync::atomic::Ordering::SeqCst)
}

/// One more forward that did not fit beside the weights.
pub(crate) fn note_did_not_fit() {
    DID_NOT_FIT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Run `f` and wait for its work on `device`: `Err` when something of it
/// failed there. The device works again after: reporting a queue of errors
/// empties it, and what never got memory is dropped with `f`'s result. A tune
/// that was asked to stop ([`crate::init::checkpoint`]) is no failure: it
/// unwinds on, once the device is done with what it was given.
pub(crate) fn attempt<R>(device: &Device, f: impl FnOnce() -> R) -> Result<R, String> {
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            RECOVERING.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    RECOVERING.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let _leave = Leave;
    let mut stop = None;
    let mut caught = |f: &mut dyn FnMut() -> Result<(), String>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
            if p.is::<crate::init::Cancelled>() {
                stop = Some(p);
                return Err("stopped".into());
            }
            Err(p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string())).unwrap_or_else(|| "a panic".into()))
        })
    };
    let (mut f, mut out) = (Some(f), None);
    let ran = caught(&mut || {
        out = f.take().map(|f| f());
        Ok(())
    });
    let mut wait = || Device::sync(device).map_err(|e| e.to_string());
    let landed = caught(&mut wait);
    match (ran.and(landed), out) {
        (Ok(()), Some(r)) => Ok(r),
        (Err(e), out) => {
            drop(out);
            // What was queued behind the first error reports too.
            let _ = (0..4).find(|_| caught(&mut wait).is_ok());
            if let Some(p) = stop {
                std::panic::resume_unwind(p);
            }
            Err(e)
        }
        (Ok(()), None) => Err("nothing ran".into()),
    }
}

/// Wait for what `device` was given, and stop here if some of it failed.
///
/// # Panics
/// With the device's error. What was to be written then never was: a recording
/// that goes on from it takes whatever that memory held for expert ids and
/// reads outside its buffers, which no process recovers from.
pub(crate) fn landed(device: &Device) {
    if let Err(e) = Device::sync(device) {
        panic!("{e}");
    }
}

/// How often a decode step, or setting one up, runs in all when the card has
/// no memory for it: more goes free before each, and the last records nothing.
pub(crate) const TRIES: usize = 4;

/// Does the error of a failed [`attempt`] say that memory was missing? What
/// ran behind a failed allocation reports the state it left the device in. A
/// device that failed for good does not come back.
pub(crate) fn short_of_memory(e: &str) -> bool {
    let of = |s: &[&str]| s.iter().any(|s| e.contains(s));
    of(&["out of device memory", "failed to reserve", "OutOfMemory", "OUT_OF_MEMORY", "invalid state"]) && !of(&["ILLEGAL_ADDRESS", "LAUNCH_FAILED"])
}

/// An allocation failed inside a forward: prompt pieces no wider than the
/// plan's from here on, or where they were not, kept states go, then experts,
/// the ones that cost least to lose, until a page of every size fits again. `false`: none is
/// left to send. The room stays free for the requests that follow.
pub(super) fn make_room_after_failure(g: &Graph) -> bool {
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return false };
    // Whatever was on its way may be among what failed, and says so only to
    // a queue whose errors are gone: those rows go home unread.
    if let (Some(sent), Some(pool)) = (st.fresh.sent.take(), pool_of(g)) {
        let t = st.parts.len();
        for l in sent.rows() {
            let _ = on_stream(st.stream, || pool.set_resident(l, &[], &st.device));
            st.held[t + l] = None;
        }
    }
    if st.piece > widest_piece() {
        // At once: whoever tries again has few tries.
        st.wide = widest_piece();
        fit_piece(g, st, false);
        return true;
    }
    let need = pages(&st.device).max(1);
    let free = || card().map_or(0, |c| c.1);
    let before = free();
    if drop_kept(st, true, |_| free() < before + need) && free() >= before + need {
        return true;
    }
    st.reserve += need;
    let sent = pool_of(g).is_some_and(|pool| send_home(st, &pool, need));
    on_stream(st.stream, || crate::backend::return_memory(&st.device));
    sent
}

/// Kept states go before weights do: without one a chat's next prompt is read
/// again, without an expert every token is slower. They go oldest first while
/// `short` says so. Whether any went.
fn drop_kept(st: &State, newest: bool, short: impl Fn(&State) -> bool) -> bool {
    let mut any = false;
    while short(st) && crate::reuse::drop_oldest(newest) {
        any = true;
        crate::backend::return_memory(&st.device);
        on_stream(st.stream, || crate::backend::return_memory(&st.device));
    }
    any
}

/// Do the weights and every kept state fit beside the reserve?
fn beside_kept(st: &State) -> bool {
    st.room().is_some_and(|r| st.held_bytes() + crate::reuse::kept_bytes(true) <= r)
}

/// Do the weights and the kept states that can go ([`crate::reuse::kept_bytes`])
/// hold more than the card has room for?
fn too_full(st: &State, newest: bool) -> bool {
    let kept = crate::reuse::kept_bytes(newest);
    kept > 0 && st.room().is_some_and(|r| st.held_bytes() + kept > r)
}

/// Drop the device copies of the experts that cost least to lose, `need`
/// bytes of them or all there are.
fn send_home(st: &mut State, pool: &ExpertPool, need: u64) -> bool {
    let t = st.parts.len();
    let rows = st.items();
    // The trunk's state for a running request is on its devices: it is out
    // of the question, so it is not in the problem.
    let held: Held = st.held.iter().enumerate().map(|(i, h)| h.clone().filter(|_| i >= t)).collect();
    let out = plan::shed(&rows, &st.costs(), &held, 0, need);
    for &l in &out {
        let _ = on_stream(st.stream, || pool.set_resident(l - t, &[], &st.device));
        st.held[l] = None;
    }
    if !out.is_empty() {
        (st.trial, st.pace) = (None, Pace::default());
    }
    on_stream(st.stream, || crate::backend::return_memory(&st.device));
    st.settled_now();
    !out.is_empty()
}

/// The name of auto's placement knob; a setting is a place in [`RACED`].
pub const KNOB: &str = "placement";

/// Is there anything for auto to race: did something have to stay home?
#[must_use]
pub fn arms(g: &Graph) -> usize {
    // Plans made of guesses are not worth a race that is saved.
    if split(g) && !lock(g).as_ref().is_some_and(|s| s.guessed) { RACED.len() } else { 0 }
}

/// Solve arm `s` for the race's room and apply it.
pub fn set_arm(g: &mut Graph, s: usize) {
    with(g, |g, st| {
        let room = st.racing.or_else(|| st.room()).unwrap_or(0);
        let rows = st.items();
        let p = st.problem(&rows, &[room]).solve(RACED[s.min(RACED.len() - 1)], &st.costs());
        served(settle(g, st, p, room).map(|_| ()));
    });
}

/// The weights of a graph in service have to be readable: without them it
/// would answer from nothing.
fn served(r: Result<(), String>) {
    if let Err(e) = r {
        panic!("placement: a part has no weights any more: {e}");
    }
}

/// The name of auto's knob over the levels a file stores: the one it has for
/// weights loaded as floats ([`crate::nn::precision`]), the same choice.
pub const LEVEL_KNOB: &str = "float-linears";

/// What auto's race of [`set_level`] is saved under.
fn level_race_id(id: &str, best: u16, device: &Device) -> String {
    format!("graph-{id}-levels{best}-{}", side(device))
}

/// [`set_level`]'s settings and what their race is saved under; `None`: the
/// weights have one level.
#[must_use]
pub fn levels(g: &Graph) -> Option<(usize, String)> {
    let slot = lock(g);
    let st = slot.as_ref()?;
    // Experts a pack stores are at one level together, any of them.
    let experts = g.sources.as_deref().is_some_and(Sources::has_experts).then_some(source::Q4);
    let last = st.rows.iter().flat_map(|r| &r.levels).map(|l| l.id).max().max(experts)?;
    let n = usize::from(last.saturating_sub(st.best)) + 1;
    (n > 1).then(|| (n, level_race_id(&st.id, st.best, &st.device)))
}

/// Let plans use the `s` levels below the best one this machine can hold (0:
/// that one alone) and place `g` again. Each part then runs at the level the
/// plan picks for it: with everything on the device the one that takes the
/// least room, else the one that pays by its timing.
pub fn set_level(g: &mut Graph, s: usize) {
    with(g, |g, st| {
        let level = (st.best + u16::try_from(s).unwrap_or(source::Q4)).min(source::Q4);
        if level == st.level {
            return;
        }
        st.level = level;
        st.open_levels();
        if let (Some(from), Some(pool)) = (g.sources.clone().filter(|f| f.has_experts()), pool_of(g)) {
            // Its rows are of other bytes now; none is on the device.
            let t = st.parts.len();
            st.held[t..].fill(None);
            served(from.experts_at(&pool, level));
            let mut classes = Vec::new();
            describe_parts(g, &st.parts, &st.device, &mut classes);
            let rows = describe_rows(g, &pool, &mut classes);
            st.rows.splice(t.., rows);
            st.rates.clear();
        }
        let arm = Some(st.arm).filter(|a| *a != Arm::All && *a != Arm::Host);
        let room = st.racing.or_else(|| st.room()).unwrap_or(0);
        served(replan(g, st, arm, room));
    });
}

/// Is arm `s` worth timing?
///
/// # Errors
/// It is the plan of another arm, or far slower by the measured costs.
pub fn worth(g: &Graph, s: usize) -> Result<(), String> {
    let slot = lock(g);
    let st = slot.as_ref().ok_or("not placed")?;
    let arm = RACED[s.min(RACED.len() - 1)];
    let (rows, room) = (st.items(), st.racing.or_else(|| st.room()).unwrap_or(0));
    let c = st.problem(&rows, &[room]).candidates(&st.costs());
    if c.iter().any(|p| p.arm == arm) { Ok(()) } else { Err(format!("{arm:?} is the same plan as another, or far slower")) }
}

/// Start (or stop) holding still while auto times arms. Starting folds in
/// the use measured so far, which is what every arm is then solved for.
pub fn hold(g: &Graph, on: bool) {
    let pool = pool_of(g);
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return };
    if on {
        st.last_hold = Some("auto is timing arms");
        fold(pool.as_deref(), st);
    } else {
        st.say();
    }
    st.racing = on.then(|| st.room().unwrap_or(0));
    st.trial = None;
}

/// Stop holding still after runs that say nothing of how the model is used:
/// what they counted is dropped.
pub(crate) fn release(g: &Graph) {
    if let Some(pool) = pool_of(g) {
        drop(pool.take_uses());
    }
    if let Some(st) = lock(g).as_mut() {
        st.racing = None;
    }
}

fn fold(pool: Option<&ExpertPool>, st: &mut State) {
    let Some(pool) = pool else { return };
    let (runs, tokens) = pool.take_uses();
    let most = tokens.iter().copied().max().unwrap_or(0);
    if st.arm == Arm::Fresh {
        st.fresh.heat.add(&runs, most);
    }
    // What auto's sample asks for is not what users do.
    if st.racing.is_some() {
        return;
    }
    st.usage.fold(&runs, &tokens);
    st.unsaved += most;
    if st.unsaved >= 1024 {
        st.unsaved = 0;
        write(&use_key(&st.id), &st.usage);
    }
}

/// Between requests: follow the measured use and the card's free memory.
/// Never called while a token is being computed, so a move stalls none.
/// Whether a part of the trunk moved: state kept from earlier requests is
/// then on the wrong device.
pub fn after_request(g: &mut Graph) -> bool {
    let pool = pool_of(g);
    with(g, |g, st| {
        if st.racing.is_some() {
            return false;
        }
        fold(pool.as_deref(), st);
        fit_piece(g, st, false);
        let Some(room) = st.room() else { return false };
        let before = trunk_held(st);
        if st.held_bytes() > room {
            give_back(g, st, room);
            return trunk_held(st) != before;
        }
        if st.rates.is_empty() && st.held.iter().all(Option::is_some) || st.hosted() {
            return false;
        }
        // What came back to a card another program has just left would leave
        // again with its next burst.
        let room = st.settled_room().unwrap_or(0);
        let rows = st.items();
        if st.rates.is_empty() {
            // Everything fitted once and some of it had to leave.
            if room > 0 {
                served(replan(g, st, None, room));
                st.say();
            }
            return trunk_held(st) != before;
        }
        // The last move was made on a forecast; this is what came of it.
        if let Some(now) = st.pace.token_s()
            && let Some((held, was)) = st.trial.take()
        {
            if crate::trace::on("place") {
                eprintln!("[place] the last move took a token from {:.1} to {:.1} ms", was * 1e3, now * 1e3);
            }
            if now > was * SLOWER && plan::held_bytes(&held, &st.rows, 0) <= room {
                eprintln!("[mummu] placement: tokens went from {:.1} to {:.1} ms, the move is undone", was * 1e3, now * 1e3);
                served(settle(g, st, Plan { arm: st.arm, rows: held, predicted_s: 0.0 }, room).map(|_| ()));
                st.still = st.steps + plan::HORIZON as u64;
                st.last_hold = Some("the last move made tokens slower and was undone");
                st.say();
                return trunk_held(st) != before;
            }
        }
        // A card that was too full to time something may have room now.
        served(know_rates(g, st, room));
        let (rooms, costs) = ([room], st.costs());
        let p = st.problem(&rows, &rooms);
        let want = stay_put(&st.held, p.solve(st.arm, &costs));
        let may = st.steps >= st.still || only_fills(&st.held, &want.rows, &rows);
        if may && plan::repays(&p, &costs, &st.held, &want.rows, st.upload_bps) {
            // Of several moves in a row the first one's start is what the
            // last is held to.
            let was = st.trial.take().or_else(|| Some((st.held.clone(), st.pace.token_s()?)));
            let landed = settle(g, st, want, room).unwrap_or_else(|e| {
                served(Err(e));
                false
            });
            // A move that did not land whole has no pace to judge: keeping
            // its trial would undo, or keep, a move that never happened.
            st.trial = landed.then_some(was).flatten();
            st.say();
        }
        trunk_held(st) != before
    })
    .unwrap_or(false)
}

/// Inside a decode, between two steps: let experts in partly resident rows
/// change places with busier ones at home, where that repays the upload. Row
/// sizes stay as planned, so nothing is allocated and no recording is lost.
/// Looks when the counted steps have doubled, later once in a while: early
/// counts are rough, and the busiest experts show first.
pub(super) fn follow(g: &Graph) {
    let Some(pool) = pool_of(g) else { return };
    let mut slot = lock(g);
    let Some(st) = slot.as_mut().filter(|s| !s.rates.is_empty()) else { return };
    // This arm is what it does while it runs, so auto times it moving.
    if st.arm == Arm::Fresh {
        refresh(&pool, st);
    }
    if st.racing.is_some() {
        return;
    }
    st.steps += 1;
    st.pace.step(Instant::now());
    if st.arm == Arm::Fresh {
        return;
    }
    let every = plan::HALF_LIFE as u64 / 16;
    if !(st.steps >= 16 && st.steps.is_power_of_two() || st.steps.is_multiple_of(every)) || st.upload_bps <= 0.0 {
        return;
    }
    fold(Some(&pool), st);
    let (rows, costs) = (st.items(), st.costs());
    let t = st.parts.len();
    for i in t..rows.len() {
        let Some((d, on)) = st.held[i].clone().filter(|(_, on)| on.len() < rows[i].units) else { continue };
        let want = plan::busier(&rows[i], &costs[rows[i].class], &on, st.upload_bps);
        if want == on {
            continue;
        }
        if on_stream(st.stream, || pool.exchange(i - t, &want)).is_some() {
            st.held[i] = Some((d, want));
        } else if pool.bank(i - t).is_none() {
            st.held[i] = None;
        }
    }
}

/// [`follow`] under [`Arm::Fresh`]: every few steps, let experts the last
/// tokens ran take the places of those they did not, where that pays for the
/// swap. Their bytes travel beside the steps that follow.
fn refresh(pool: &ExpertPool, st: &mut State) {
    st.fresh.steps += 1;
    if !st.fresh.steps.is_multiple_of(fresh::EVERY) {
        return;
    }
    fold(Some(pool), st);
    let t = st.parts.len();
    let coming: Vec<(usize, u16)> = st.fresh.sent.iter().flat_map(Sent::coming).collect();
    let costs = st.costs();
    let rows: Vec<Option<(Vec<bool>, f64)>> = (t..st.rows.len())
        .map(|i| {
            let (r, l) = (&st.rows[i], i - t);
            let _ = st.held[i].as_ref().filter(|(_, on)| on.len() < r.units)?;
            let bank = pool.bank(l)?;
            let swap_s = st.fresh.price.swap_s().or_else(|| (st.upload_bps > 0.0).then(|| r.unit_bytes as f64 / st.upload_bps))?;
            let mut on = vec![false; r.units];
            bank.experts().into_iter().chain(coming.iter().filter(|(row, _)| *row == l).map(|(_, e)| *e)).for_each(|e| on[usize::from(e)] = true);
            // A hit is worth less the more of the row is already there,
            // where the timed points turn up again.
            let hits = r.k as f64 * on.iter().filter(|&&x| x).count() as f64 / r.units.max(1) as f64;
            let need = fresh::need(swap_s, costs[r.class].miss_saving(hits) * r.calls)?;
            Some((on, need))
        })
        .collect();
    let swaps = st.fresh.heat.swaps(&rows);
    land(pool, st, &swaps);
}

/// Serve the experts on their way, and send those of `swaps`.
fn land(pool: &ExpertPool, st: &mut State, swaps: &[Swap]) {
    let before = st.fresh.sent.take();
    if before.is_none() && swaps.is_empty() {
        return;
    }
    let t = st.parts.len();
    let there: Vec<usize> = before.iter().flat_map(Sent::rows).collect();
    let timed = (!swaps.is_empty() && st.fresh.price.due()).then(|| {
        let _ = Device::sync(&st.device);
        Instant::now()
    });
    let (lost, sent) = on_stream(st.stream, || pool.exchange_later(before, swaps));
    if let (Some(from), Some(sent)) = (timed, &sent) {
        let _ = Device::sync(&st.device);
        st.fresh.price.saw(sent.len(), from.elapsed().as_secs_f64());
        if crate::trace::on("place") {
            eprintln!("[place] {} experts sent in {:.2} ms, {:.2} ms each lately", sent.len(), from.elapsed().as_secs_f64() * 1e3, st.fresh.price.swap_s().unwrap_or(0.0) * 1e3);
        }
    }
    let coming: Vec<(usize, u16)> = sent.iter().flat_map(Sent::coming).collect();
    for l in there {
        // Those that are leaving again are named until others have landed.
        if let (Some((_, on)), Some(bank)) = (&mut st.held[t + l], pool.bank(l))
            && coming.iter().all(|(row, _)| *row != l)
        {
            *on = bank.experts();
        }
    }
    lost.into_iter().for_each(|l| st.held[t + l] = None);
    st.fresh.sent = sent;
}

/// `plan` with the experts that are in its split rows now, where as many are:
/// under [`Arm::Fresh`] who fills them is for the last tokens to say.
fn stay_put(held: &Held, mut plan: Plan) -> Plan {
    if plan.arm == Arm::Fresh {
        for (want, held) in plan.rows.iter_mut().zip(held) {
            if let (Some(w), Some(h)) = (want.as_mut(), held)
                && w.0 == h.0
                && w.1.len() == h.1.len()
            {
                *w = h.clone();
            }
        }
    }
    plan
}

/// [`after_request`] for a watcher that calls it every few seconds: does
/// nothing until the card's room changed by more than the guard, or enough
/// tokens were counted to change what is hot.
pub fn idle(g: &mut Graph) -> bool {
    due(g) && after_request(g)
}

/// Room readings restated for a reserve that changed from `before` to
/// `now`: the room weights may take moves by the difference, whatever
/// other programs did stays as read.
fn rooms_follow(rooms: &mut VecDeque<(Instant, u64)>, before: u64, now: u64) {
    for (_, room) in rooms.iter_mut() {
        *room = room.saturating_add(before.saturating_sub(now)).saturating_sub(now.saturating_sub(before));
    }
}

/// The look of [`idle`] alone: is there anything to follow? Touches no
/// device.
pub fn due(g: &mut Graph) -> bool {
    let pool = pool_of(g);
    with(g, |g, st| {
        if st.racing.is_some() {
            return false;
        }
        fold(pool.as_deref(), st);
        if st.clean >= RECENT && st.extra > 0 {
            // A failure this session may have raised the floor since load;
            // the quiet stretch starts again from there.
            let floor = st.extra_floor.max(read(&extra_floor_key(&st.id, &st.device)).unwrap_or(0));
            if floor > st.extra_floor {
                st.clean = 0;
            }
            st.extra_floor = floor;
            // Not resetting `clean` where nothing may move yet is what lets
            // it reach the longer stretch that may go below the floor.
            if let Some((extra, floor)) = decayed_extra(st.extra, st.extra_floor, st.clean) {
                (st.extra, st.extra_floor, st.clean) = (extra, floor, 0);
                write(&extra_key(&st.id, &st.device), &st.extra);
                write(&extra_floor_key(&st.id, &st.device), &st.extra_floor);
            }
        }
        fit_piece(g, st, false);
        let (Some(room), Some((total, _))) = (st.room(), card()) else { return false };
        // Not while the card is another program's: that is no measure of
        // the room it leaves.
        if let Some(seen) = st.room_of_card().filter(|_| st.most > 0) {
            let now = Instant::now();
            st.rooms.retain(|(t, _)| now.duration_since(*t) < SETTLED);
            st.rooms.push_back((now, seen));
        }
        let room_back = st.settled_room().unwrap_or(0);
        let tokens = st.usage.tokens.iter().copied().fold(0.0, f64::max);
        // Long requests are over once a few shorter ones came after: what
        // they needed is not reserved on, and chat memory no recent chat
        // used is lent to the experts ([`reserve_ctx`]).
        let ctx = reserve_ctx(&st.contexts);
        let due = st.held_bytes() > room || room_back.abs_diff(st.looked.0) > total / GUARD_SHARE || (tokens - st.looked.1).abs() > plan::HALF_LIFE / 16.0 || st.ctx > ctx;
        if due {
            st.looked = (room_back, tokens);
            if st.ctx > ctx {
                let (was, before) = (st.ctx, st.reserve);
                st.ctx = ctx;
                st.reserve = reserve(g, ctx, st.piece, &st.device, st.seen_floor(ctx));
                // The room readings were made under the old reserve; in
                // terms of the new one they say the same about other
                // programs, so the lent room need not last [`SETTLED`]
                // before experts may fill it.
                rooms_follow(&mut st.rooms, before, st.reserve);
                if was >= IDLE_CTX && ctx < IDLE_CTX && before > st.reserve {
                    eprintln!("[mummu] placement: recent chats are short, chat memory is lent to the weights (reserve {} MiB for {ctx} tokens)", st.reserve >> 20);
                }
            }
        }
        due
    })
    .unwrap_or(false)
}

fn trunk_held(st: &State) -> Vec<bool> {
    st.held.iter().take(st.parts.len()).map(Option::is_some).collect()
}

/// Drop what costs least to lose until the rest fits `room`.
fn give_back(g: &mut Graph, st: &mut State, room: u64) {
    let rows = st.items();
    let need = st.held_bytes().saturating_sub(room);
    let out = st.problem(&rows, &[room]).shed(&st.costs(), &st.held, 0, need);
    if out.is_empty() {
        return;
    }
    let mut want = st.held.clone();
    out.into_iter().for_each(|l| want[l] = None);
    // The plan before no longer fits: nothing to go back to.
    st.trial = None;
    served(settle(g, st, Plan { arm: st.arm, rows: want, predicted_s: 0.0 }, room).map(|_| ()));
    eprintln!("[mummu] placement: the card has less room, weights went home");
    st.say();
}

/// Before a request that takes the context to `ctx` tokens: if that is more
/// than the reserve covers and the card lacks the difference, weights go
/// home first, so the request cannot run the card out of memory. Whether a
/// part of the trunk moved. `beside`: bytes something else is about to take.
pub fn before_request(g: &mut Graph, ctx: usize, beside: u64) -> bool {
    with(g, |g, st| {
        st.beside = beside;
        st.contexts.push_back(ctx);
        if st.contexts.len() > RECENT {
            st.contexts.pop_front();
        }
        st.clean += 1;
        grow(g, st, ctx);
        fit_piece(g, st, true);
        // The state used last stays: this request may go on from it.
        if st.racing.is_none() {
            drop_kept(st, false, |st| too_full(st, false));
        }
        let before = trunk_held(st);
        if let Some(room) = st.room().filter(|r| st.racing.is_none() && st.held_bytes() > *r) {
            give_back(g, st, room);
        }
        trunk_held(st) != before
    })
    .unwrap_or(false)
}

fn grow(g: &Graph, st: &mut State, ctx: usize) {
    if ctx > st.ctx && !st.hosted() {
        st.reserve = reserve(g, ctx, st.piece, &st.device, st.seen_floor(ctx));
        st.ctx = ctx;
    }
}

/// Is every weight on the card?
fn whole(st: &State) -> bool {
    !st.hosted() && st.held.iter().zip(&st.rows).all(|(h, r)| h.as_ref().is_some_and(|(_, on)| !r.levels.is_empty() || on.len() == r.units))
}

/// What the reserve is with prompts read `piece` tokens at once, and what
/// such requests were seen to take.
fn reserve_for(g: &Graph, st: &State, piece: usize) -> (u64, Seen) {
    let seen = read::<Seen>(&seen_key(&st.id, &st.device, piece)).unwrap_or_default();
    (reserve(g, st.ctx, piece, &st.device, seen_floor(seen, &st.contexts, &st.helds, st.ctx)), seen)
}

/// Read prompts in the widest pieces up to auto's pick whose reserve fits
/// beside the weights and the kept states, so that a wider piece goes before
/// any of those does.
/// Never narrower than the plan's own. `widen`: no request is running, and
/// the piece may grow back; the reserve changes in the same step.
fn fit_piece(g: &Graph, st: &mut State, widen: bool) {
    let plans = widest_piece().min(st.piece);
    if st.racing.is_some() || (st.piece == plans && (!widen || st.wide <= plans || !whole(st))) {
        return;
    }
    let (was, reserve, seen) = (st.piece, st.reserve, st.seen);
    for p in wider_pieces().filter(|p| *p <= st.wide && (widen || *p <= was)).chain([plans]) {
        st.piece = p;
        (st.reserve, st.seen) = if p == was { (reserve, seen) } else { reserve_for(g, st, p) };
        if beside_kept(st) {
            break;
        }
    }
    if st.piece < was {
        // The wider pieces' pages are nobody's now.
        on_stream(st.stream, || crate::backend::return_memory(&st.device));
    }
}

/// The widest piece `g`'s prompts could be read in now: every weight is on
/// the card and stays there beside a reserve for it. `None` when `g` was not
/// placed.
pub(crate) fn widest(g: &Graph) -> Option<usize> {
    let mut slot = lock(g);
    let st = slot.as_mut()?;
    if st.racing.is_some() || !whole(st) {
        return Some(st.piece);
    }
    let had = st.reserve;
    let fits = wider_pieces().find(|&p| {
        st.reserve = if p == st.piece { had } else { reserve_for(g, st, p).0 };
        beside_kept(st)
    });
    st.reserve = had;
    Some(fits.unwrap_or_else(|| st.piece.min(widest_piece())))
}

/// Read `g`'s prompts in pieces of `piece` tokens from here on, auto's pick
/// or one it times, while the card has the room. The piece it has now.
/// Between requests only.
pub(crate) fn feed(g: &Graph, piece: usize) -> Option<usize> {
    let mut slot = lock(g);
    let st = slot.as_mut()?;
    st.wide = piece;
    fit_piece(g, st, true);
    Some(st.piece)
}

/// The piece [`feed`] was last given.
pub(crate) fn fed(g: &Graph) -> Option<usize> {
    lock(g).as_ref().map(|s| s.wide)
}

/// Does a context of `ctx` tokens go past what the reserve for `reserved`
/// tokens covers, so experts holding lent chat memory go home for it?
/// Past [`IDLE_CTX`] as before, and past a reserve lent down to short
/// chats ([`reserve_ctx`]) at any length.
fn past_reserve(ctx: usize, reserved: usize) -> bool {
    ctx > reserved.min(IDLE_CTX)
}

/// [`before_request`] from inside a forward, where only experts can move:
/// the trunk's state for this request is on its devices already.
pub(super) fn make_room(g: &Graph, ctx: usize) {
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return };
    let past = past_reserve(ctx, st.ctx);
    grow(g, st, ctx);
    fit_piece(g, st, false);
    if st.racing.is_none() && drop_kept(st, true, |st| too_full(st, true)) {
        eprintln!("[mummu] placement: a {ctx}-token context needs the room, kept prompts were dropped");
    }
    let Some(pool) = pool_of(g).filter(|_| past) else { return };
    let Some(room) = st.room().filter(|r| st.held_bytes() > *r) else { return };
    let need = st.held_bytes() - room;
    land(&pool, st, &[]);
    send_home(st, &pool, need);
    eprintln!("[mummu] placement: a {ctx}-token context needs the room, experts went home");
    st.say();
}

/// The most tokens of a prompt `g` may walk at once, and what its reserve is
/// made for; `None` when it was not placed, and nothing is reserved.
pub(super) fn piece(g: &Graph) -> Option<usize> {
    lock(g).as_ref().map(|s| s.piece)
}

/// Does `g` run on an accelerator with some of its weights on the host?
#[must_use]
pub fn split(g: &Graph) -> bool {
    lock(g).as_ref().is_some_and(|s| !s.rates.is_empty() && !s.hosted())
}

/// Bytes of `g`'s weights the plan has on the accelerator; `None` when it
/// was not placed.
#[must_use]
pub fn held(g: &Graph) -> Option<u64> {
    lock(g).as_ref().map(State::held_bytes)
}

/// Bytes of the card a prompt of `prompt` tokens takes to read while `g`
/// already serves others: a piece's transients and the state it fills, as
/// the reserve prices a request, and what the reserve once lacked. State
/// alone is not it: a joiner admitted for that spends the room its own
/// prompt was going to need.
#[must_use]
pub fn prompt_bytes(g: &Graph, prompt: usize, device: &Device) -> u64 {
    let piece = prompt.min(piece(g).unwrap_or_else(widest_piece)).max(1);
    let extra = lock(g).as_ref().map_or(0, |s| s.extra);
    g.static_bytes(1, prompt.max(1), device) + transients(&g.piece_memory(prompt - piece.min(prompt), false), piece) + extra
}

/// What a prompt piece takes beside the state it fills: its transients twice
/// over (the allocator keeps the last piece's pages while it carves the next
/// one's).
fn transients(m: &mummu_schedule::choices::MemModel, piece: usize) -> u64 {
    2 * m.peak_bytes(piece) as u64
}

/// The placement of `g` in one line, for benchmarks; `None` when it was not
/// placed.
#[must_use]
pub fn describe_placement(g: &Graph) -> Option<String> {
    let slot = lock(g);
    let st = slot.as_ref()?;
    let (whole, rows, slots, hit) = st.rows_held();
    Some(format!(
        "arm={:?} parts={}/{} whole={whole}/{rows} slots={slots} hit={hit:.3} mib={} reserve_mib={} predicted_{}_ms={:.3} levels=[{}]",
        st.arm,
        st.parts_held(),
        st.parts.len(),
        st.held_bytes() >> 20,
        st.reserved() >> 20,
        if st.links.is_empty() { "experts" } else { "token" },
        st.predicted_s * 1e3,
        st.levels()
    ))
}

/// A graph's placement as numbers, for the serve status object: what the
/// log line [`State::say`] prints, without having to read the log. Counts
/// are of trunk parts and expert rows — the two things placed — on the
/// accelerator against their totals; the rest run at home.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    pub arm: String,
    /// The device is the host: only levels are planned.
    pub hosted: bool,
    pub parts_held: usize,
    pub parts: usize,
    pub rows_whole: usize,
    pub rows: usize,
    /// Experts of partial rows on the accelerator.
    pub slots: usize,
    /// Share of expert runs those rows serve.
    pub hit_rate: f64,
    /// Bytes of weights on the accelerator.
    pub held_bytes: u64,
    /// Bytes requests may need beside the weights.
    pub reserve_bytes: u64,
    /// Bytes the weights may take in all, from the card as it is now.
    pub room_bytes: Option<u64>,
    /// Bytes that have to stay free beside the weights now.
    pub keep_free_bytes: Option<u64>,
    /// The parts histogram: `(on the accelerator, level, parts)`.
    pub levels: Vec<(bool, &'static str, usize)>,
    /// Why placement last held still, if it ever has.
    pub last_hold: Option<&'static str>,
}

/// The placement view of `g`; `None` when it was not placed.
#[must_use]
pub fn view(g: &Graph) -> Option<View> {
    let slot = lock(g);
    let st = slot.as_ref()?;
    let (whole, rows, slots, hit) = st.rows_held();
    Some(View {
        arm: format!("{:?}", st.arm),
        hosted: st.hosted(),
        parts_held: st.parts_held(),
        parts: st.parts.len(),
        rows_whole: whole,
        rows,
        slots,
        hit_rate: hit,
        held_bytes: st.held_bytes(),
        reserve_bytes: st.reserved(),
        room_bytes: st.room(),
        keep_free_bytes: st.keep_free(),
        levels: st.level_counts(),
        last_hold: st.last_hold,
    })
}

/// Have every part of a graph on the host run at level `at`.
#[cfg(test)]
pub(crate) fn read_all_at(g: &mut Graph, at: u16) {
    with(g, |g, st| bring_home(g, st, |_| at).expect("reads"));
}

/// The plan for `room` bytes when a part costs what its bytes do (four times
/// that on the host), and the bytes it holds: what two loads of one model
/// have to agree on, whatever a timing said.
#[cfg(test)]
pub(crate) fn plan_by_size(g: &Graph, room: u64) -> (Vec<bool>, u64) {
    let slot = lock(g);
    let st = slot.as_ref().expect("placed");
    let rates: Vec<Rates> = st.classes().iter().map(|(b, n, _)| (*b * *n as u64) as f64 * 1e-9).map(|s| Rates { full_s: s, host_s: 4.0 * s, ..Rates::UNKNOWN }).collect();
    let rows = st.items();
    let p = st.problem(&rows, &[room]).solve(Arm::Whole, &rates);
    (p.rows.iter().map(Option::is_some).collect(), plan::held_bytes(&p.rows, &rows, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboard::toys::Toy;

    fn hybrid() -> Graph {
        Toy::delta().graph(&crate::backend::cpu_device())
    }

    /// A plan's pace is its usual step: not the pause between two requests,
    /// and nothing before there are enough of them.
    #[test]
    fn a_plan_is_judged_by_its_usual_step() {
        let ms = std::time::Duration::from_millis;
        let (mut p, mut now) = (Pace::default(), Instant::now());
        for i in 0..PACED_LEAST {
            assert_eq!(p.token_s(), None, "after {i} steps");
            p.step(now);
            now += if i % 10 == 9 { ms(5000) } else { ms(40) };
        }
        p.step(now);
        assert!((p.token_s().unwrap() - 0.040).abs() < 1e-6);
        // Older steps are forgotten.
        for _ in 0..=PACED {
            now += ms(80);
            p.step(now);
        }
        assert!(p.token_s().unwrap() > 0.040 * SLOWER);
    }

    /// After an undone move free room is still filled, by whole rows alone.
    #[test]
    fn filling_free_room_is_no_forecast() {
        let rows: Vec<Row> = [1, 4, 4].map(|units| Row { unit_bytes: 1, sizes: Vec::new(), units, k: 1, class: 0, calls: 1.0, uses: None, levels: Vec::new() }).into();
        let all = |n: u16| Some((0, (0..n).collect::<Vec<u16>>()));
        let held = vec![None, all(4), None];
        assert!(only_fills(&held, &vec![all(1), all(4), all(4)], &rows));
        assert!(!only_fills(&held, &vec![None, all(4), all(2)], &rows), "part of a row");
        assert!(!only_fills(&held, &vec![None, None, all(4)], &rows), "another row's place");
    }

    /// A part's own time has no expert in it, and the next step has them all
    /// again: a part timed with its row and less it was priced at nothing.
    #[test]
    fn a_part_is_timed_without_its_experts() {
        let host = crate::backend::cpu_device();
        let g = Toy::routed().graph(&host);
        let r = routed(&g).next().expect("a routed row");
        let x = Tensor::<3>::ones([1, 1, g.hidden], (&host, crate::backend::float_dtype(&host)));
        let runs = || r.pool.take_uses().0.iter().flatten().sum::<u64>();
        let before = super::super::run::routed(r, x.clone(), None, false).into_data();
        assert!(runs() > 0);
        let all = 0..g.nodes.len();
        let (took, slots) = g.time_spans(std::slice::from_ref(&all), &host, 2);
        assert!(took[0].iter().all(|s| *s > 0.0) && g.time_span(&all, &slots[0], &host, 2) > 0.0);
        assert_eq!(runs(), 0, "no expert ran");
        assert_eq!(super::super::run::routed(r, x, None, false).into_data(), before);
        assert!(runs() > 0);
    }

    /// One row timed beside a hiccup does not price its class.
    #[test]
    fn a_class_is_priced_by_several_rows() {
        assert_eq!(spread(&[3, 4, 5, 6, 7, 8, 9], 3), [3, 6, 9]);
        assert_eq!(spread(&[3, 4], 3), [3, 4]);
        assert!(spread(&[], 3).is_empty());
        let row = |host: f64| RowTimes { host: Some(host), part: vec![(2.0, 0.8), (6.0, 0.6)], full: Some(0.1) };
        let r = rates_of(&[row(0.8), row(2.2), row(0.79)], 8.0);
        assert_eq!((r.host_s, r.full_s), (0.8, 0.1));
        // Every row's points, between the timed ends: at home, in part, whole.
        assert_eq!(r.mixed, [(0.0, 0.8), (2.0, 0.8), (6.0, 0.6), (8.0, 0.1)], "{r:?}");
        assert_eq!(rates_of(&[], 8.0), Rates::UNKNOWN);
    }

    /// By size alone the card is filled: the trunk first, of which a token
    /// reads every byte, then experts; a table only looked up in stays home.
    #[test]
    fn a_guessed_plan_fills_the_card() {
        let part = |mib: u64, class| Row { unit_bytes: mib << 20, sizes: Vec::new(), units: 1, k: 1, class, calls: 1.0, uses: None, levels: Vec::new() };
        let row = Row { unit_bytes: 2 << 20, sizes: Vec::new(), units: 256, k: 8, class: 2, calls: 1.0, uses: None, levels: Vec::new() };
        // A table, then four layers of a part and a row of experts each.
        let mut rows = vec![part(500, 0)];
        rows.extend((0..4).map(|_| part(40, 1)));
        rows.extend((0..4).map(|_| row.clone()));
        let links: Vec<Link> = (0..5).map(|i| Link { part: i, row: (i > 0).then_some(i + 4) }).collect();
        let rates = guesses(&rows, &[true, false, false, false, false]);
        assert!(rates.iter().all(|r| r.host_s > 0.0 && r.full_s < r.host_s && !r.mixed.is_empty()));
        for room in [700u64, 1200, 1700].map(|m| m << 20) {
            let p = Problem { rows: &rows, links: &links, cross_s: GUESSED_CROSS_S, rooms: &[room] };
            // The arm a model without a saved race gets.
            let plan = p.solve(RACED[0], &rates);
            let held = plan::held_bytes(&plan.rows, &rows, 0);
            assert!(held <= room && held * 10 >= room * 8, "{} of {} MiB", held >> 20, room >> 20);
            assert!(plan.rows[1..5].iter().all(Option::is_some), "the whole trunk but the table");
            assert_eq!(plan.rows[0], None);
        }
    }

    /// A trunk part has no in-part state to be untimed in, an untimed leg
    /// claims no reason, and a part timed at the crossing's floor is priced
    /// for its own work, the crossing being charged where the plan cuts.
    #[test]
    fn a_part_is_not_said_to_be_untimed_in_part_or_priced_at_the_floor() {
        let part = Rates { host_s: 0.25e-3, full_s: part_card_s(0.015e-3, 0.015e-3), ..Rates::UNKNOWN };
        assert_eq!(part.full_s, 0.0, "the whole span was the crossing");
        assert!((part_card_s(0.25e-3, 0.015e-3) - 0.235e-3).abs() < 1e-12);
        assert_eq!(part_card_s(0.25e-3, 0.0), 0.25e-3, "no crossing known, nothing taken off");
        let line = rates_line(3, 1, &part);
        assert_eq!(line, "[mummu] placement: weights of kind 3: 0.250 ms at home, 0.000 ms on the accelerator");
        let row = rates_line(4, 256, &Rates::UNKNOWN);
        assert_eq!(row, "[mummu] placement: weights of kind 4: not timed at home, not timed on the accelerator, from not timed in part");
        assert!(!line.contains("no room") && !row.contains("no room"), "no reason is invented");
    }

    /// What tonight's bad file said of a crossing, against a quiet one.
    #[test]
    fn crossings_tell_a_quiet_timing_from_a_busy_one() {
        assert!(alike(15e-6, 16e-6) && alike(20e-6, 45e-6));
        assert!(!alike(15e-6, 1.143e-3) && !alike(1.143e-3, 15e-6));
    }

    /// Loaded beside other work a model is placed by size, and nothing is
    /// saved of it; on a quiet machine it is timed and placed again. Asked to
    /// stop it stays as it was.
    #[test]
    #[ignore = "needs a CUDA device"]
    #[cfg(feature = "cuda")]
    fn gpu_a_model_placed_on_a_busy_machine_is_placed_again_when_it_is_quiet() {
        struct Quiet;
        impl Drop for Quiet {
            fn drop(&mut self) {
                crate::auto::LOAD.set(None);
            }
        }
        let _quiet = Quiet;
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let id = format!("busy-place-{}", std::process::id());
        let path = Toy::routed().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
        let g = &mut stored.graph;
        let logits = |g: &Graph| {
            use crate::models::CausalLm as _;
            g.forward(&[3, 14, 15], 0, &mut g.new_cache(), &card).into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
        };
        let all: u64 = {
            let mut m = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
            place(&mut m.graph, &format!("{id}-all"), &card).expect("placed");
            held(&m.graph).expect("placed")
        };
        let saved = || read::<Saved>(&rates_key(&id, &card)).is_some();
        crate::auto::LOAD.set(Some(1.0));
        place_within(g, &id, &card, all * 3 / 4).expect("placed");
        assert!(retime_due(g) && !saved(), "nothing was timed");
        // A crossing costs more than the card saves on a toy of 100 KB.
        with(g, |g, st| {
            st.cross_s = 1e-12;
            let room = st.room().expect("a card");
            replan(g, st, Some(Arm::Mixed), room).expect("placed again");
        });
        assert!(retime_due(g) && !saved(), "still by the guesses");
        let before = held(g).expect("placed");
        assert!(before > 0 && before <= all * 3 / 4, "{before} of {all} bytes");
        assert_eq!(arms(g), 0, "no race of guessed plans");
        let want = logits(g);
        let near = |g: &Graph| {
            let got = logits(g);
            let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-2 * peak));
        };
        assert!(!retime(g, &|| false), "still busy");
        assert!(!retime_due(g), "it looks once a minute");
        assert_eq!(guessed(g).map(|l| l.in_vain), Some(1));
        let again = |g: &mut Graph| with(g, |_, st| st.looks.last = None);
        crate::auto::LOAD.set(Some(0.0));
        again(g);
        assert!(!retime(g, &|| true), "stopped");
        assert!(guessed(g).is_some_and(|l| l.in_vain == 2) && !retime_due(g), "it goes on in a minute");
        assert_eq!((held(g), saved()), (Some(before), false), "as it was");
        near(g);
        again(g);
        assert!(retime(g, &|| false) && saved() && !lock(g).as_ref().expect("placed").guessed, "timed and saved");
        assert!(guessed(g).is_none() && !whereabouts(g).guess);
        near(g);
    }

    /// Did the card take more than `slack` bytes between two readings of
    /// `[working reserved, working live, staying reserved, staying live]`?
    /// The working pool, warm, opens no new page, so any growth of what it
    /// reserves counts. The rest may wander by what recordings hold. Live
    /// counts beside reserved in both pools: a tensor leaked inside a page
    /// already reserved (the working pool's pages are megabytes) grows no
    /// reserved number, and reserved alone let it go unseen.
    fn card_took_more(now: [Option<u64>; 4], was: [Option<u64>; 4], slack: u64) -> bool {
        now[0] > was[0] || (1..4).any(|i| now[i] > was[i].map(|b| b + slack))
    }

    /// The moving-experts memory check sees a whole expert wherever it is
    /// left, and not the wanderings it was loosened for: 488 bytes less and
    /// 1,024 to 1,048 more, against half of this toy's 6,912-byte expert.
    #[test]
    fn a_leak_inside_the_working_pool_is_seen() {
        let (unit, slack) = (6_912, 6_912 / 2);
        let was = [Some(16 << 20), Some(1 << 20), Some(8 << 20), Some(8 << 20)];
        assert!(!card_took_more(was, was, slack));
        for i in 1..4 {
            let mut now = was;
            now[i] = now[i].map(|b| b + 1_048);
            assert!(!card_took_more(now, was, slack), "reading {i} wandered as recordings do");
            now[i] = was[i].map(|b| b - 488);
            assert!(!card_took_more(now, was, slack), "reading {i} gave bytes back");
            now[i] = was[i].map(|b| b + slack);
            assert!(!card_took_more(now, was, slack), "reading {i} took the allowance exactly");
            now[i] = was[i].map(|b| b + slack + 1);
            assert!(card_took_more(now, was, slack), "reading {i} took more than the allowance");
        }
        // A whole expert left behind, in either pool, reserved or only live
        // inside a page already held.
        for i in 0..4 {
            let mut now = was;
            now[i] = now[i].map(|b| b + unit);
            assert!(card_took_more(now, was, slack), "an expert in reading {i} goes unseen");
        }
        // The warm working pool opening another page counts at any size.
        let mut now = was;
        now[0] = now[0].map(|b| b + 1);
        assert!(card_took_more(now, was, slack));
    }

    /// Experts that change places every few steps, their bytes on the way
    /// beside the recorded steps, answer as those that stay where they are;
    /// and they take no more of the card the longer it goes on.
    #[test]
    #[ignore = "needs a CUDA device"]
    #[cfg(feature = "cuda")]
    fn gpu_experts_that_follow_the_tokens_change_no_answer() {
        use crate::capture::StaticDecode as _;
        use burn::tensor::TensorData;
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let id = format!("fresh-place-{}", std::process::id());
        let path = Toy::routed().endless().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
        let g = &mut stored.graph;
        let all: u64 = {
            let mut m = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
            place(&mut m.graph, &format!("{id}-all"), &card).expect("placed");
            held(&m.graph).expect("placed")
        };
        place_within(g, &id, &card, all * 9 / 10).expect("placed");
        g.static_on.store(true, Ordering::Relaxed);
        let pool = pool_of(g).expect("it routes");
        let units = pool.routed_len(0);
        // The trunk on the card and `on` of every row's experts, whatever a
        // toy's rates say of it.
        let split = |g: &mut Graph, on: usize| {
            with(g, |g, st| {
                st.cross_s = 1e-12;
                for r in &mut st.rates {
                    r.mixed = vec![(0.0, 8e-3), (8.0, 1e-6)];
                }
                let t = st.parts.len();
                let part = |r: &Row| if r.levels.is_empty() { vec![0] } else { vec![r.levels[0].id] };
                let rows: Held = st.rows.iter().enumerate().map(|(i, r)| Some((0, if i < t { part(r) } else { (0..on as u16).collect() })).filter(|(_, e)| !e.is_empty())).collect();
                settle(g, st, Plan { arm: Arm::Fresh, rows, predicted_s: 0.0 }, u64::MAX).expect("room for a toy");
                st.upload_bps = 1e15;
            });
        };
        let int = crate::backend::int_dtype(&card);
        let run = |g: &Graph, steps: i32| {
            let mut st = g.static_state(1, 512, &card);
            let mut cache = crate::models::CausalLm::new_cache(g);
            let _ = crate::models::CausalLm::forward(g, &[3, 14, 15], 0, &mut cache, &card).into_data();
            g.seed_static(&mut st, 0, &cache);
            let (mut out, mut sets) = (Vec::new(), std::collections::BTreeSet::new());
            for i in 0..steps {
                // A token for a while, then another: other experts are asked.
                let t = Tensor::<2, burn::tensor::Int>::from_data(TensorData::new(vec![i / 24 * 7 % 30], [1, 1]), (&card, int));
                let p = Tensor::<1, burn::tensor::Int>::from_data(TensorData::new(vec![3 + i], [1]), (&card, int));
                out.push(g.step_static(&t, &p, &[], &mut st, 512).into_data().convert::<f32>().try_into_vec::<f32>().expect("logits read back"));
                sets.insert((0..pool.num_layers()).map(|l| pool.bank(l).map_or(Vec::new(), |b| b.experts())).collect::<Vec<_>>());
            }
            (out, sets.len(), st.kept.cuts())
        };
        split(g, units / 2);
        // The same split with nobody moving, as a run at home costs no more.
        // Not the model at home: the host rounds otherwise than the card, and
        // of 400 steps one was 6% apart for that, whoever moved.
        let moving = |g: &mut Graph, on: bool| {
            with(g, |_, st| {
                st.rates.iter_mut().for_each(|r| r.mixed = if on { vec![(0.0, 8e-3), (8.0, 0.0)] } else { vec![(0.0, 1e-6), (8.0, 1e-6)] })
            });
        };
        moving(g, false);
        let (want, sets, _) = run(g, 400);
        assert_eq!(sets, 1, "nobody moves");
        moving(g, true);
        let near = |got: &[Vec<f32>]| {
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2e-2 * peak), "step {i}");
            }
        };
        let (got, sets, parts) = run(g, 400);
        near(&got);
        assert!(parts > 1, "the steps are recorded in parts: {parts}");
        assert!(sets > 4, "experts changed places: {sets} sets");
        // Reserved and live, of the working pool and of what stays: a leak
        // inside a page the working pool already holds grows no reserved
        // number, only the live one beside it.
        let card_bytes = || {
            [
                crate::backend::transient_memory(&card).map(|m| m.0),
                crate::backend::transient_in_use(&card),
                crate::backend::persistent_memory(&card),
                crate::backend::persistent_in_use(&card),
            ]
        };
        let _ = Device::sync(&card);
        let before = card_bytes();
        for _ in 0..3 {
            let (got, more, _) = run(g, 400);
            near(&got);
            assert!(more > 4, "{more} sets");
        }
        let _ = Device::sync(&card);
        let after = card_bytes();
        // The pool for passing tensors is as large as it was. Beside the
        // weights the other numbers count what recordings hold, a few hundred
        // bytes more or less from run to run (1,048 at most, December 2026):
        // half of one expert is allowed, of the dozens that were sent. One
        // expert of this toy is 6,912 bytes on the card (gate, up and down,
        // 32 by 64 each in Q8_0 device blocks of 36 bytes per 32 values), so
        // half of it clears that noise and a whole one left behind is seen;
        // if the toy ever shrinks under the noise, say so here instead of
        // failing now and then as the exact check did.
        let unit = pool.unit_device_bytes(0);
        let slack = unit / 2;
        assert!(slack > 1_048, "half an expert is {slack} bytes, no more than the 1,048 seen from run to run: the allowance is too tight");
        println!("[mummu] card memory {before:?}, then {after:?}, one expert is {unit} bytes, half of it {slack}");
        assert!(!card_took_more(after, before, slack), "no more of the card: {after:?}, before {before:?}, allowed {slack}");
        // One expert left behind is seen, wherever it is left: among what
        // stays, and inside the working pool's pages.
        {
            let words = usize::try_from(unit / 4).expect("a toy's");
            let left = crate::backend::persistent(&card, || {
                let t = Tensor::<1>::from_data(TensorData::new(vec![1f32; words], [words]), &card);
                let _ = Device::sync(&card);
                t
            });
            let now = card_bytes();
            assert!(card_took_more(now, after, slack), "an expert left behind goes unseen: {now:?}, before {after:?}, allowed {slack}");
            drop(left);
            let _ = Device::sync(&card);
            let settled = card_bytes();
            let left = Tensor::<1>::from_data(TensorData::new(vec![1f32; words], [words]), &card);
            let _ = Device::sync(&card);
            let now = card_bytes();
            assert!(card_took_more(now, settled, slack), "an expert left in the working pool goes unseen: {now:?}, before {settled:?}, allowed {slack}");
            drop(left);
        }
        // Whatever comes next finds nobody on the way.
        let there = with(g, |_, st| {
            assert!(st.fresh.sent.is_none());
            st.held[st.parts.len()..].iter().map(|h| h.as_ref().map_or(Vec::new(), |(_, on)| on.clone())).collect::<Vec<_>>()
        });
        assert_eq!(there, Some((0..pool.num_layers()).map(|l| pool.bank(l).map_or(Vec::new(), |b| b.experts())).collect()));
        // The card runs out with one on its way: what it was sent may be
        // among what failed, so its row goes home, and answers from there.
        let of_row = pool.bank(0).expect("half of it is there").experts();
        let into = (0..units as u16).find(|e| !of_row.contains(e)).expect("the other half");
        {
            let mut slot = lock(g);
            let st = slot.as_mut().expect("placed");
            land(&pool, st, &[Swap { row: 0, out: of_row[0], into }]);
            assert!(st.fresh.sent.is_some());
        }
        let _ = make_room_after_failure(g);
        assert!(pool.bank(0).is_none(), "its row is home");
        {
            let slot = lock(g);
            let st = slot.as_ref().expect("placed");
            assert!(st.fresh.sent.is_none() && st.held[st.parts.len()].is_none());
        }
        near(&run(g, 100).0);
    }

    /// Every timed pass over a row starts with the host's caches emptied: the
    /// passes ask for the same experts, a decode between two visits does not
    /// (Qwen3.6-35B was given rows in part that cost more than at home).
    #[test]
    fn a_row_is_timed_from_cold_caches() {
        let host = crate::backend::cpu_device();
        let g = Toy::routed().graph(&host);
        let r = routed(&g).next().expect("a routed row");
        let n = std::cell::Cell::new(0);
        let (s, runs) = time_row(r, g.hidden, &host, true, &|| n.set(n.get() + 1));
        assert_eq!(n.get(), 5, "once a timed pass; the host records none");
        assert!(s > 0.0 && runs.iter().sum::<u64>() > 0);
    }

    /// Keys and values grow with the context, recurrent state does not, and
    /// a request's transients grow with it too: a longer one reserves more.
    #[test]
    fn the_reserve_follows_the_context_where_state_does() {
        let host = crate::backend::cpu_device();
        let g = hybrid();
        let at = |ctx| g.static_bytes(1, ctx, &host);
        let grown = at(8192) - at(4096);
        assert_eq!(at(4096) - at(2048), grown / 2, "keys and values, per token");
        assert!(at(2048) > grown / 2, "and recurrent state beside them, once");
        assert!(reserve(&g, 16_384, PIECE, &host, 0) - at(16_384) > reserve(&g, 4096, PIECE, &host, 0) - at(4096));
        let only_kv = Toy::plain().graph(&host);
        assert_eq!(only_kv.static_bytes(1, 4096, &host), 2 * only_kv.static_bytes(1, 2048, &host));
    }

    /// Chat memory no recent chat used is lent: the reserve follows the
    /// longest of the last requests once enough are known, a measurement
    /// at a longer context does not floor it there, and the room readings
    /// follow the reserve so the lent room can fill at once.
    #[test]
    fn the_reserve_lends_what_recent_chats_do_not_use() {
        let short: VecDeque<usize> = [151; RECENT].into();
        assert_eq!(reserve_ctx(&short), PIECE, "short chats lend down to a piece");
        assert_eq!(reserve_ctx(&short.iter().copied().take(RECENT - 1).collect()), IDLE_CTX, "one short chat short of evidence lends nothing");
        let mut mixed = short.clone();
        mixed[0] = 3000;
        assert_eq!(reserve_ctx(&mixed), 3000, "the longest recent chat is what is kept");
        mixed[0] = 20_000;
        assert_eq!(reserve_ctx(&mixed), 20_000);
        assert_eq!(reserve_ctx(&VecDeque::new()), IDLE_CTX);
        // A long measurement floors a long reserve, not a lent one; there
        // the last prompts' own measurements do.
        let seen = Seen { bytes: 2 << 30, ctx: IDLE_CTX };
        let helds: VecDeque<u64> = [467 << 20; RECENT].into();
        assert_eq!(seen_floor(seen, &short, &helds, PIECE), 467 << 20);
        assert_eq!(seen_floor(seen, &short, &helds, IDLE_CTX), seen.bytes, "a longer chat takes the room back at the old floor");
        assert_eq!(seen_floor(seen, &mixed, &helds, 20_000), seen.bytes);
        // And the lent reserve really is smaller, by the chat memory and
        // transients of the tokens nobody used.
        let host = crate::backend::cpu_device();
        let g = hybrid();
        let lent = reserve(&g, reserve_ctx(&short), PIECE, &host, seen_floor(seen, &short, &helds, PIECE));
        assert!(lent < reserve(&g, IDLE_CTX, PIECE, &host, seen.bytes));
        // Readings restated: a reserve that fell by 3 leaves every room 3
        // larger, and growing it back undoes that.
        let mut rooms: VecDeque<(Instant, u64)> = [(Instant::now(), 10), (Instant::now(), 4)].into();
        rooms_follow(&mut rooms, 8, 5);
        assert_eq!(rooms.iter().map(|r| r.1).collect::<Vec<_>>(), [13, 7]);
        rooms_follow(&mut rooms, 5, 8);
        assert_eq!(rooms.iter().map(|r| r.1).collect::<Vec<_>>(), [10, 4]);
    }

    /// A chat longer than the lent reserve takes its room back inside a
    /// forward too, not only past the idle context.
    #[test]
    fn a_longer_chat_takes_the_lent_room_back() {
        assert!(!past_reserve(PIECE, PIECE), "the chats it was lent for keep it");
        assert!(past_reserve(3000, PIECE), "past a lent reserve, though short of the idle context");
        assert!(!past_reserve(3000, IDLE_CTX), "covered by the idle reserve, as before");
        assert!(past_reserve(IDLE_CTX + 1, IDLE_CTX));
        assert!(past_reserve(8192, 16_384), "past the idle context, as before");
        assert!(!past_reserve(16_384, 16_384));
    }

    /// A longer context leaves fewer experts on the card before the prompt
    /// starts: its reserve is larger, so the room the weights may take —
    /// the card less that reserve, as [`State::room`] prices it — is
    /// smaller, and what [`before_request`] gives back to fit it is experts.
    /// Composed from the reserve and the shed, the two halves of that path;
    /// on a real card the same shed is `give_back`'s.
    #[test]
    fn a_longer_context_leaves_fewer_experts_before_the_prompt_starts() {
        let host = crate::backend::cpu_device();
        let g = hybrid();
        let short = reserve(&g, IDLE_CTX, PIECE, &host, 0);
        let long = reserve(&g, 1 << 16, PIECE, &host, 0);
        assert!(long > short, "a longer context reserves more: {short} -> {long}");
        // Four rows of a GiB held, on a card that holds them beside the
        // short reserve exactly.
        let mut st = state([1.0, 1.0]);
        st.held = (0..4).map(|_| Some((0, vec![0]))).collect();
        assert_eq!(st.held_bytes(), 4 << 30);
        let rows = st.items();
        let left = |kept_free: u64| {
            let room = ((4 << 30) + short).saturating_sub(kept_free);
            let need = st.held_bytes().saturating_sub(room);
            4 - st.problem(&rows, &[room]).shed(&st.costs(), &st.held, 0, need).len()
        };
        assert_eq!(left(short), 4, "the idle reserve leaves every expert");
        assert!(left(long) < 4, "the long context's reserve sends experts home first");
        assert!(left(long + (3 << 30)) <= 1, "and more reserve leaves fewer still");
    }

    /// A narrower piece shrinks a long prompt's transients, and past the
    /// piece a prompt takes no more of them than its attention's scores.
    #[test]
    fn transients_are_bounded_by_the_piece() {
        let g = hybrid();
        let at = |ctx: usize, piece: usize| transients(&g.piece_memory(ctx - piece, false), piece);
        assert!(at(4400, 256) * 3 < at(4400, 1024));
        assert!(at(16, 16) < at(1024, 1024));
    }

    /// What a placed graph is fed at once is what its reserve is made for:
    /// however much is free, no piece is wider, and none takes more than the
    /// reserve holds. A piece of 1024 beside a reserve for 512 ran the card
    /// out of memory (Qwen4-35B in the server, 2026-12-24).
    #[test]
    fn no_prompt_piece_is_wider_than_the_reserve_is_for() {
        let host = crate::backend::cpu_device();
        let mut cut = 0;
        for t in crate::onboard::toys::Toy::all() {
            let g = t.graph(&host);
            if !g.advances_in_pieces() {
                continue;
            }
            for most in wider_pieces().chain([PIECE, widest_piece()]) {
                let reserve = reserve(&g, IDLE_CTX, most, &host, 0);
                let mut st = state([1.0; 2]);
                (st.piece, st.reserve) = (most, reserve);
                *lock(&g) = Some(st);
                for (len, past) in [(65, 0), (most, 0), (most + 1, 0), (1024, 1024), (IDLE_CTX, 0), (347, 3072)] {
                    for free in [0, 1 << 24, u64::MAX] {
                        let fed = g.piece_within(len, past, free);
                        assert!(fed <= most, "{}: {fed} of {len} tokens at once, {most} reserved for", t.name);
                        let takes = g.static_bytes(1, past + fed, &host) + transients(&g.piece_memory(past, false), fed);
                        assert!(takes <= reserve, "{}: {takes} bytes of {reserve}", t.name);
                        cut += usize::from(fed < len);
                    }
                }
                assert_eq!(prompt_bytes(&g, IDLE_CTX, &host), reserve - pages(&host), "{}: a joiner is priced by the same piece", t.name);
            }
            *lock(&g) = None;
        }
        assert!(cut > 0, "no prompt was cut");
    }

    /// A joiner's prompt is priced as the reserve prices a request: the
    /// state it fills, its transients, and what the reserve once lacked.
    #[test]
    fn a_joiners_prompt_is_priced_as_a_request() {
        let host = crate::backend::cpu_device();
        let g = hybrid();
        let state = |n| g.static_bytes(1, n, &host);
        for n in [1usize, 26, 1040, 5000] {
            assert!(prompt_bytes(&g, n, &host) > state(n), "{n}: its state alone is not it");
        }
        assert!(prompt_bytes(&g, 2048, &host) > prompt_bytes(&g, 1024, &host));
    }

    /// Running out doubles what stays free, from a sixteenth of the card to
    /// half of it and no more, however often it fails.
    #[test]
    fn the_extra_reserve_stops_at_half_the_card() {
        for gib in [1u64, 2, 4, 8, 16, 24, 48] {
            let total = gib << 30;
            let steps: Vec<u64> = std::iter::successors(Some(0), |e| Some(more_extra(*e, total))).take(9).collect();
            assert_eq!(steps[1], total / 16);
            assert_eq!(steps[2], total / 8);
            assert!(steps[4..].iter().all(|e| *e == total / 2), "{steps:?}");
        }
        let device = crate::backend::cpu_device();
        let id = format!("place-oom-{}", std::process::id());
        out_of_memory(&id, &device);
        assert!(read::<u64>(&extra_key(&id, &device)).is_some(), "the next process knows it too");
    }

    /// The halving stops at an amount that already failed, however many
    /// ordinary stretches pass; only the much longer quiet stretch lets it
    /// fall below, and then by half at a time.
    #[test]
    fn halving_waits_at_the_failed_amount_for_a_long_quiet() {
        let gib = 1u64 << 30;
        assert_eq!(decayed_extra(gib, 0, RECENT), Some((gib / 2, 0)));
        assert_eq!(decayed_extra(gib, gib / 4, RECENT), Some((gib / 2, gib / 4)));
        assert_eq!(decayed_extra(gib, gib * 3 / 4, RECENT), Some((gib * 3 / 4, gib * 3 / 4)), "clamped at the floor");
        assert_eq!(decayed_extra(gib / 2, gib / 2, RECENT), None, "at the failed amount it stays");
        assert_eq!(decayed_extra(gib / 2, gib / 2, QUIET - 1), None, "an ordinary stretch is not enough");
        assert_eq!(decayed_extra(gib / 2, gib / 2, QUIET), Some((gib / 4, gib / 4)), "a long quiet tries half of it");
        assert_eq!(decayed_extra(1 << 26, 1 << 26, QUIET), Some((0, 0)), "small enough to forget");
        assert_eq!(decayed_extra(gib, 0, RECENT - 1), None);
    }

    /// A state over fake costs: four parts of 1 GiB, a card that runs them
    /// twice as fast as the host.
    fn state(slow: [f64; 2]) -> State {
        let row = |class| Row { unit_bytes: 1 << 30, sizes: Vec::new(), units: 1, k: 1, class, calls: 1.0, uses: None, levels: Vec::new() };
        State {
            id: "fake".into(),
            device: crate::backend::cpu_device(),
            parts: Vec::new(),
            stream: current_stream(),
            away: Vec::new(),
            copies: Copies::default(),
            links: (0..4).map(|part| Link { part, row: None }).collect(),
            rows: (0..4).map(|_| row(0)).collect(),
            home: Vec::new(),
            stale: false,
            best: source::EXACT,
            level: source::EXACT,
            rates: vec![Rates { full_s: 1e-3, host_s: 2e-3, ..Rates::UNKNOWN }],
            cross_s: 1e-5,
            guessed: false,
            looks: Looks::default(),
            tried: 0,
            usage: Usage::default(),
            unsaved: 0,
            arm: Arm::Mixed,
            held: vec![None; 4],
            predicted_s: 0.0,
            reserve: 0,
            ctx: IDLE_CTX,
            piece: PIECE,
            wide: PIECE,
            extra: 0,
            extra_floor: 0,
            clean: 0,
            contexts: VecDeque::new(),
            helds: VecDeque::new(),
            slow,
            rooms: VecDeque::new(),
            seen: Seen::default(),
            recorded: 0,
            recordings: Arc::default(),
            beside: 0,
            most: u64::MAX,
            looked: (0, 0.0),
            settled: 0,
            upload_bps: 0.0,
            racing: None,
            steps: 0,
            pace: Pace::default(),
            trial: None,
            still: 0,
            fresh: Fresh::default(),
            last_hold: None,
        }
    }

    /// Weights go to whichever side nobody else wants: a busy host sends
    /// them to the card, a busy card home, and a card with no room (another
    /// program has it) holds nothing whatever the host is doing.
    #[test]
    fn weights_follow_whichever_side_nobody_else_wants() {
        let on = |slow: [f64; 2], room: u64| {
            let st = state(slow);
            let rows = st.items();
            let p = st.problem(&rows, &[room << 30]).solve(Arm::Mixed, &st.costs());
            p.rows.iter().flatten().count()
        };
        assert_eq!(on([1.0, 1.0], 4), 4);
        assert_eq!(on([1.0, 4.0], 4), 0, "a busy card");
        assert_eq!(on([4.0, 4.0], 4), 4, "both alike");
        assert_eq!(on([7.0, 1.0], 0), 0, "a card given away");
        assert_eq!(on([7.0, 1.0], 2), 2);
    }

    /// A model whose weights and reserve fit, but whose recorded step's
    /// saved size does not fit beside them, is still placed whole: that
    /// size is what a step recorded in parts took, and reserving it split
    /// the model for a recording the whole model does not make in parts.
    /// Where the weights do not fit beside the reserve, the split step's
    /// recording keeps its room.
    #[test]
    fn a_model_that_fits_beside_the_reserve_is_placed_whole() {
        let gib = |n: u64| n << 30;
        let total = gib(6);
        let mut st = state([1.0; 2]);
        (st.reserve, st.recorded) = (gib(1), gib(1));
        assert_eq!(st.whole_bytes(), gib(4), "four parts of 1 GiB");
        // Weights, reserve and guard fit in 6 GiB; the recorded size on top
        // of them does not.
        assert!(st.whole_bytes() + st.reserve + total / GUARD_SHARE <= total);
        assert!(st.whole_bytes() + st.reserve + st.recorded + total / GUARD_SHARE > total);
        let room = total - st.keep_free_for(total, total, 0);
        assert!(room >= st.whole_bytes() && room < st.whole_bytes() + st.recorded, "{room} bytes for the weights");
        let rows = st.items();
        let plan = st.problem(&rows, &[room]).all().expect("placed whole");
        assert_eq!(plan.whole(&rows), rows.len(), "every part on the card");
        // A recording since made, taking its saved size out of the reserve,
        // does not make the whole model stop fitting.
        st.held = vec![Some((0, vec![0])); 4];
        let free = total - st.whole_bytes() - st.recorded;
        assert_eq!(st.keep_free_for(total, free, st.recorded), total / GUARD_SHARE, "only the guard is still owed");
        // Weights that do not fit beside the reserve: the recorded size is
        // kept free for the split step, as before.
        st.held = vec![None; 4];
        st.reserve = gib(2);
        let room = total - st.keep_free_for(total, total, 0);
        assert_eq!(room, total - total / GUARD_SHARE - gib(3), "reserve and recorded step both kept");
        assert!(st.problem(&rows, &[room]).all().is_none(), "it does not fit whole");
    }

    /// Weights arrive in the least room the card had lately, not in the
    /// first pause of whoever is using it.
    #[test]
    fn room_counts_once_it_has_lasted() {
        let mut st = state([1.0, 1.0]);
        st.rooms.push_back((Instant::now(), 0));
        assert_eq!(st.settled_room(), Some(0));
        assert_eq!(state([1.0, 1.0]).settled_room(), st.room(), "nothing seen: now is what counts");
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use crate::onboard::toys::Toy;

    /// A failure is an `Err` with its message, the caller goes on, and only
    /// what runs inside counts as being handled.
    #[test]
    fn a_failed_attempt_is_reported_not_fatal() {
        let host = crate::backend::cpu_device();
        let e = attempt(&host, || -> u32 {
            assert!(recovering());
            panic!("failed to reserve 64 bytes")
        });
        assert!(e.unwrap_err().contains("failed to reserve"));
        assert_eq!(attempt(&host, || 7), Ok(7));
    }

    /// Only a missing allocation is answered with room and smaller pieces
    /// (the prompt runner asserts this of a failed prompt): a bug's panic
    /// comes back as a failure that is no shortage,
    /// so it is reported instead of retried away.
    #[test]
    fn only_a_missing_allocation_is_answered_with_smaller_pieces() {
        let host = crate::backend::cpu_device();
        let bug = attempt(&host, || -> u32 { panic!("index out of bounds: the len is 4 but the index is 9") }).unwrap_err();
        assert!(!short_of_memory(&bug), "{bug}");
        let full = attempt(&host, || -> u32 { panic!("failed to reserve 64 bytes of device memory: out of device memory") }).unwrap_err();
        assert!(short_of_memory(&full), "{full}");
        let dead = attempt(&host, || -> u32 { panic!("out of device memory, then CUDA_ERROR_ILLEGAL_ADDRESS") }).unwrap_err();
        assert!(!short_of_memory(&dead), "{dead}");
    }

    /// Who stops a tune is not told that the card is full: the stop goes on
    /// to where the tune began.
    #[test]
    fn a_stopped_attempt_is_no_failed_one() {
        let host = crate::backend::cpu_device();
        let out = crate::init::interruptible(|| true, || attempt(&host, crate::init::checkpoint));
        assert!(out.is_none(), "the stop came back as {out:?}");
    }

    /// A prompt that is stopped leaves the pool lending nothing, and its way
    /// has its turn again.
    #[test]
    fn a_stopped_prompt_leaves_nothing_lent() {
        let g = Toy::routed().graph(&crate::backend::cpu_device());
        let pool = pool_of(&g).expect("experts");
        let key = format!("lend-stop-{}", std::process::id());
        for _ in 0..2 {
            pool.lend_by_clock(20, &key, || assert!(!pool.lends(), "experts at home go first"));
        }
        for _ in 0..4 {
            let out = crate::init::interruptible(
                || true,
                || {
                    pool.lend_by_clock(20, &key, || {
                        assert!(pool.lends(), "the next way lends");
                        crate::init::checkpoint();
                    });
                },
            );
            assert!(out.is_none() && !pool.lends());
        }
    }

    /// What is compared with a prompt goes the way that one went, whatever the
    /// race would try next; the race is asked again after it.
    #[test]
    fn a_prompt_is_read_again_the_way_it_went() {
        use crate::nn::moe::{lent_as, way_lent};
        let g = Toy::routed().graph(&crate::backend::cpu_device());
        let pool = pool_of(&g).expect("experts");
        let key = format!("lend-again-{}", std::process::id());
        let run = || pool.lend_by_clock(20, &key, || pool.lends());
        let _ = way_lent();
        assert!(!run());
        let home = way_lent();
        assert!(home.is_some() && way_lent().is_none());
        assert!(!run() && run(), "the race went on to the next way");
        let lent = way_lent();
        assert!(!lent_as(home, run) && lent_as(lent, run));
        assert!(run(), "the race tries the last way");
    }

    /// Ways to lend are compared by the time a token takes: the slowest one
    /// does not win because its prompts were the short ones.
    #[test]
    fn a_short_prompt_does_not_make_its_way_the_fastest() {
        let g = Toy::routed().graph(&crate::backend::cpu_device());
        let pool = pool_of(&g).expect("experts");
        let key = format!("lend-clock-{}", std::process::id());
        // Experts at home: 1.5 ms a token for 17 of them, else 1 ms for 31.
        let run = |tokens: u32| {
            pool.lend_by_clock(tokens as usize, &key, || {
                let home = !pool.lends();
                std::thread::sleep(std::time::Duration::from_micros(if home { 1500 } else { 1000 }) * tokens);
                home
            })
        };
        let turns: Vec<bool> = [17, 17, 31, 31, 31, 31].into_iter().map(run).collect();
        assert_eq!(turns, [true, true, false, false, false, false]);
        assert!(!run(31), "the slowest way won");
    }

    /// A process that ends after two prompts leaves its turns behind: the next
    /// one goes on with the third.
    #[test]
    fn a_race_of_lending_goes_on_in_the_next_process() {
        let host = crate::backend::cpu_device();
        let key = format!("lend-restart-{}", std::process::id());
        let process = |prompts: usize| -> Vec<bool> {
            let g = Toy::routed().graph(&host);
            let pool = pool_of(&g).expect("experts");
            (0..prompts)
                .map(|_| {
                    pool.lend_by_clock(4096, &key, || {
                        std::thread::sleep(std::time::Duration::from_millis(if pool.lends() { 60 } else { 10 }));
                        pool.lends()
                    })
                })
                .collect()
        };
        assert_eq!(process(2), [false, false]);
        assert_eq!(process(3), [false, true, true], "a first prompt tries nothing, then the other two ways");
        assert_eq!(process(3), [false; 3], "they were far behind");
    }

    /// A request that stops a tune in the middle of a prompt finds the split
    /// model as it was: the same experts on the card, no more memory kept
    /// free, nothing lent.
    #[test]
    #[ignore = "needs a CUDA device"]
    #[cfg(feature = "cuda")]
    fn gpu_a_stopped_prompt_leaves_a_split_model_as_it_was() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        static ASKED: AtomicUsize = AtomicUsize::new(0);
        static AFTER: AtomicUsize = AtomicUsize::new(0);
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let id = format!("stopped-prompt-{}", std::process::id());
        let path = Toy::routed().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
        let g = &mut stored.graph;
        place(g, &id, &card).expect("placed");
        let pool = pool_of(g).expect("experts");
        // One expert of every layer works at home.
        with(g, |_, st| {
            let t = st.parts.len();
            for l in 0..pool.num_layers() {
                let on: Vec<u16> = (1..pool.row_len(l)).filter_map(|e| u16::try_from(e).ok()).collect();
                on_stream(st.stream, || pool.set_resident(l, &on, &st.device)).expect("room for a toy");
                st.held[t + l] = Some((0, on));
            }
        })
        .expect("placed");
        assert!(placed(g) && (0..pool.num_layers()).all(|l| pool.away(l, &card)));
        let state = |g: &Graph| {
            let slot = lock(g);
            let st = slot.as_ref().expect("placed");
            let on: Vec<Vec<bool>> = (0..pool.num_layers()).map(|l| (0..pool.row_len(l)).map(|e| pool.bank(l).is_some_and(|b| b.slot(e).is_some())).collect()).collect();
            (on, st.held.clone(), st.reserve, pool.lends())
        };
        let logits = |g: &Graph| {
            use crate::models::CausalLm as _;
            g.forward(&[3, 14, 15, 9, 2, 6], 0, &mut g.new_cache(), &card).into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
        };
        // Every way to lend had a turn: the next prompt lends again.
        let [_, _, want] = [logits(g), logits(g), logits(g)];
        let before = state(g);
        assert!(before.0.iter().flatten().any(|on| *on));
        // The chat arrives at the first node, or a few further on.
        for after in [0, 1, 3] {
            ASKED.store(0, SeqCst);
            AFTER.store(after, SeqCst);
            let out = crate::init::interruptible(|| ASKED.fetch_add(1, SeqCst) >= AFTER.load(SeqCst), || logits(g));
            assert!(out.is_none(), "it was stopped");
            assert_eq!(state(g), before);
        }
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(logits(g).iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-2 * peak));
    }

    /// Wider prompt pieces are for a card with room to spare: they read the
    /// same, go before any weight does, and stay gone after a failure.
    #[test]
    #[ignore = "needs a CUDA device"]
    #[cfg(feature = "cuda")]
    fn gpu_wider_prompt_pieces_never_cost_a_weight_its_place() {
        use crate::models::CausalLm as _;
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        let path = Toy::routed().file(true);
        let mut stored = crate::disk::Stored::open_gguf(&path, &host).expect("the toy loads");
        let g = &mut stored.graph;
        g.max_positions = None;
        place(g, &format!("wide-piece-{}", std::process::id()), &card).expect("placed");
        assert_eq!(piece(g), Some(widest_piece()), "nothing is wider before auto picked it");
        assert!(widest(g) >= Some(2048), "a toy leaves the card empty");
        let ids: Vec<u32> = (0..3000u32).map(|i| i * 7 % 31).collect();
        let logits = |g: &Graph| g.forward(&ids, 0, &mut g.new_cache(), &card).into_data().convert::<f32>().try_into_vec::<f32>().expect("read back");
        let narrow = logits(g);
        assert_eq!(feed(g, 2048), Some(2048));
        assert_eq!(g.piece_within(4096, 0, u64::MAX), 2048);
        assert_eq!(g.prompt_piece(), 2048, "what the drivers hand over");
        let peak = narrow.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(logits(g).iter().zip(&narrow).all(|(a, b)| (a - b).abs() < 1e-2 * peak));
        // The weights alone fit: the piece gives way, no weight does.
        let held = lock(g).as_ref().expect("placed").held.clone();
        let all = lock(g).as_ref().expect("placed").held_bytes();
        limit(g, all - 1);
        assert_eq!(widest(g), Some(widest_piece()));
        with(g, |g, st| fit_piece(g, st, true));
        assert_eq!((piece(g), fed(g)), (Some(widest_piece()), Some(2048)));
        limit(g, u64::MAX);
        with(g, |g, st| fit_piece(g, st, false));
        assert_eq!(piece(g), Some(widest_piece()), "not while a request runs");
        before_request(g, 64, 0);
        assert_eq!(piece(g), Some(2048), "the room is back");
        assert!(make_room_after_failure(g));
        before_request(g, 64, 0);
        assert_eq!(piece(g), Some(widest_piece()), "it ran out of memory once");
        assert_eq!(g.prompt_piece(), widest_piece());
        assert_eq!(lock(g).as_ref().expect("placed").held, held);
    }

    /// One request that found the card full of something else does not cost
    /// every later process its room.
    #[test]
    fn what_a_request_was_seen_to_take_comes_down_again() {
        let gib = |n: u64| n << 30;
        let odd = Seen::default().after(gib(11), 1024, Some(gib(16)));
        assert_eq!(odd, Seen { bytes: gib(8), ctx: 1024 }, "at most half the card");
        assert_eq!(odd.after(gib(1), 16, Some(gib(16))), odd, "a shorter request says nothing about a longer one");
        let next = odd.after(gib(1), 1024, Some(gib(16)));
        assert_eq!(next.bytes, gib(1));
        assert_eq!(next.after(gib(2), 16, Some(gib(16))).bytes, gib(2), "more always counts");
    }

    /// One odd reading of what a recorded step takes does not keep its room
    /// empty for good, and one that says nothing changes nothing.
    #[test]
    fn what_a_recording_is_expected_to_take_comes_down_again() {
        let gib = |n: u64| n << 30;
        let odd = expected_recording(0, gib(11), Some(gib(16)));
        assert_eq!(odd, gib(8), "at most half the card");
        assert_eq!(expected_recording(odd, 0, Some(gib(16))), odd);
        let after = (0..8).fold(odd, |e, _| expected_recording(e, gib(1), Some(gib(16))));
        assert!(after >= gib(1) && after < gib(1) + gib(1) / 16, "{after}");
        assert_eq!(expected_recording(gib(1), gib(2), None), gib(2), "more counts at once");
    }

    /// The reserve follows the allocator: it covers its largest page.
    #[test]
    fn the_reserve_covers_the_allocators_pages() {
        let host = crate::backend::cpu_device();
        let Some(gpu) = crate::auto::accelerator(&host) else { return };
        crate::backend::tight_memory(&gpu);
        let Some(pools) = gpu.memory_pool_report() else { return };
        let g = Toy::plain().graph(&host);
        let largest = pools.iter().map(|p| p.page_size).max().unwrap_or(0);
        assert!(reserve(&g, IDLE_CTX, PIECE, &gpu, 0) >= largest);
        assert_eq!(reserve(&g, IDLE_CTX, PIECE, &gpu, 1 << 50), 1 << 50, "never less than was seen");
    }
}
