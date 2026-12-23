//! Where a graph's weights run: [`crate::nn::placement`] applied to the real
//! devices. **Every weight's home is the host** (the mapped file, for native
//! blocks); this is the only code that puts one on an accelerator, and what
//! it puts there is a copy, so taking it back needs neither an upload nor an
//! allocation.
//!
//! Two kinds of thing are placed, by one plan: the pool rows' experts
//! ([`crate::nn::residency`]) and the parts of the trunk
//! ([`super::rehome`]): attention, norms, converted dense layers, the head.
//!
//! - [`place`] runs once, when the graph is made. Everything fits: it all
//!   goes to the device, nothing is measured. Else each class of parts and
//!   rows is timed for real ([`Rates`]; saved for this model on this
//!   machine) and the cheapest plan is applied.
//! - [`arms`] and [`set_arm`] let auto race that plan against the others end
//!   to end.
//! - [`after_request`] follows the traffic: it folds the measured use in and
//!   moves weights when the saving repays the uploads, or gives them back
//!   when the card has less room than they take.
//! - [`before_request`] makes room for a request longer than the reserve
//!   covers; [`make_room`] does so for experts alone, inside a forward.

use std::sync::Arc;

use burn::tensor::{Device, Tensor, TensorData};

use super::ir::{Block, Graph, RoutedFfn};
use super::rehome::{self, Away, Copies, Part};
use crate::nn::ExpertPool;
use crate::home::{current_stream, on_stream};
use crate::nn::placement::{self as plan, Arm, Devices, Held, Link, Plan, Problem, RACED, Rates, Row, Usage};

/// Context the idle reserve covers; a longer request makes its own room.
pub const IDLE_CTX: usize = 4096;

/// The prompt piece the reserve covers.
const PIECE: usize = 512;

/// Share of the card nothing plans on: other programs' growth and the
/// allocator's rounding between two readings.
const GUARD_SHARE: u64 = 32;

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
    /// Per class; empty when everything fitted and nothing was timed.
    rates: Vec<Rates>,
    cross_s: f64,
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
    /// The most the allocator held for a request ([`note_request`]).
    seen: u64,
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
    /// Auto is timing arms: nothing may move under it, and every arm is
    /// solved for this one room. Read anew for each, two arms that are the
    /// same plan differ by what the allocator held at that moment, and the
    /// race compares noise (Qwen3.6-35B: 12 rows lost to 10).
    racing: Option<u64>,
}

/// The graph is gone (its nodes and pool are dropped before this): the pages
/// its copies held go back to the driver, not to a pool nothing uses.
impl Drop for State {
    fn drop(&mut self) {
        on_stream(self.stream, || {
            self.away.clear();
            crate::backend::return_memory(&self.device);
        });
    }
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
        for (l, r) in rows[self.parts.len()..].iter_mut().enumerate() {
            r.uses = self.usage.per_token(l);
            // A drafting row runs as often as it was seen to.
            if r.calls < 1.0 && most > 0.0 {
                r.calls = (self.usage.tokens.get(l).copied().unwrap_or(0.0) / most).min(1.0);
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

    /// Per class, its [`Row`] sizes.
    fn classes(&self) -> Vec<(u64, usize, usize)> {
        let n = self.rows.iter().map(|r| r.class + 1).max().unwrap_or(0);
        (0..n).filter_map(|c| self.rows.iter().find(|r| r.class == c)).map(|r| (r.unit_bytes, r.units, r.k)).collect()
    }

    /// Classes something is not known of that there is room to time now.
    fn unknown(&self, room: u64) -> Vec<usize> {
        self.classes()
            .iter()
            .enumerate()
            .filter(|(c, (b, units, _))| {
                let known = self.rates.get(*c).is_some_and(|r| r.complete(*units));
                // Never timed at all: at least its cost at home.
                !known && (b * *units as u64 <= room || self.rates.get(*c).is_none_or(|r| r.host_s <= 0.0))
            })
            .map(|(c, _)| c)
            .collect()
    }

    /// Bytes that have to stay free beside the weights now: the guard, and
    /// what requests have not taken of their reserve yet.
    fn keep_free(&self) -> Option<u64> {
        let (total, free) = card()?;
        let used_since = if self.settled == 0 { 0 } else { self.settled.saturating_sub(free + self.held_bytes()) };
        Some(total / GUARD_SHARE + self.beside + self.reserve.saturating_sub(used_since))
    }

    /// Bytes the weights may take in all, from the card as it is now.
    fn room(&self) -> Option<u64> {
        Some((card()?.1 + self.held_bytes()).saturating_sub(self.keep_free()?).min(self.most))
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
        eprintln!(
            "[mummu] placement {:?}: on the accelerator {trunk}{experts}{} MiB, {} MiB reserved{}",
            self.arm,
            self.held_bytes() >> 20,
            self.reserve >> 20,
            if self.predicted_s > 0.0 { format!(", {what} predicted at {:.2} ms", self.predicted_s * 1e3) } else { String::new() }
        );
    }
}

/// The card's total and free bytes, by the driver. Pages this process's
/// allocator holds empty are not free: they are the wrong size for a row or
/// a head's logits, and counting them left 331 MiB of a 2.2 GiB reserve
/// (Qwen4-35B). What is to be counted is handed back first ([`crate::backend::return_memory`]).
fn card() -> Option<(u64, u64)> {
    crate::vram::memory().map(|m| (m.total, m.free))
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
}

impl<'a> Card<'a> {
    fn new(g: &'a mut Graph, st: &'a mut State, rows: &'a [Row], room: u64) -> Self {
        let (keep, bytes) = (st.keep_free().unwrap_or(u64::MAX), st.held_bytes());
        let pool = pool_of(g);
        Self { stream: st.stream, g, pool, device: st.device.clone(), parts: &st.parts, away: &mut st.away, copies: &mut st.copies, rows, room, keep, bytes, sent: (0, 0.0) }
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
            let copies = &mut *self.copies;
            self.away[item] = Some(on_stream(self.stream, || rehome::send(g, part, device, copies))?);
        } else {
            let (pool, row) = (self.pool.as_deref().ok_or("no pool")?, item - self.parts.len());
            on_stream(self.stream, || pool.set_resident(row, experts, device))?;
        }
        let b = self.rows[item].unit_bytes * experts.len() as u64;
        self.bytes += b;
        self.sent.0 += b;
        self.sent.1 += t.elapsed().as_secs_f64();
        Ok(())
    }

    fn release(&mut self, item: usize) {
        if let Some((of, part)) = self.parts.get(item) {
            if let (Some(away), Some(g)) = (self.away[item].take(), graph_of(self.g, *of)) {
                on_stream(self.stream, || rehome::recall(g, part, away));
                self.bytes = self.bytes.saturating_sub(self.rows[item].bytes());
            }
            return;
        }
        let row = item - self.parts.len();
        let Some(pool) = self.pool.as_deref() else { return };
        let held = pool.bank(row).map_or(0, |b| b.len()) as u64;
        let device = &self.device;
        let _ = on_stream(self.stream, || pool.set_resident(row, &[], device));
        self.bytes = self.bytes.saturating_sub(held * self.rows[item].unit_bytes);
    }

    fn settle(&mut self) {
        on_stream(self.stream, || crate::backend::return_memory(&self.device));
    }
}

/// The pool `g` routes through.
fn pool_of(g: &Graph) -> Option<Arc<ExpertPool>> {
    routed(g).next().map(|r| Arc::clone(&r.pool))
}

fn routed(g: &Graph) -> impl Iterator<Item = &RoutedFfn> {
    g.nodes.iter().chain(g.mtp.iter().flat_map(|m| &m.nodes)).filter_map(|n| if let Block::Routed(r) = &n.block { Some(r) } else { None })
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
    let main = |l: usize| g.nodes.iter().any(|n| matches!(&n.block, Block::Routed(r) if r.layer == l));
    (0..pool.num_layers())
        .map(|l| {
            let k = routed(g).find(|r| r.layer == l).map_or(1, |r| r.top_k);
            let (unit_bytes, units) = (pool.unit_device_bytes(l), pool.routed_len(l));
            let kinds = pool.home(l, 0).kquant_sites().map_or_else(String::new, |s| s.iter().map(|x| format!("{:?} ", x.kind())).collect());
            let class = class_of(classes, format!("row {unit_bytes} {units} {k} {kinds}"));
            Row { unit_bytes, units, k, class, calls: f64::from(u8::from(main(l))), uses: None }
        })
        .collect()
}

/// The trunk's parts as the planner sees them.
fn describe_parts(g: &Graph, parts: &[(Of, Part)], device: &Device, classes: &mut Vec<String>) -> Vec<Row> {
    parts
        .iter()
        .map(|(of, p)| {
            let h = if *of == Of::Main { g } else { g.mtp.as_deref().unwrap_or(g) };
            let unit_bytes = rehome::bytes(h, p, device);
            let kinds: String = p.nodes.clone().map(|i| format!("{} ", h.nodes[i].block.name())).collect();
            Row { unit_bytes, units: 1, k: 1, class: class_of(classes, format!("{of:?} {unit_bytes} {kinds}")), calls: 1.0, uses: None }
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
            y = super::run::routed(r, x.clone().add(y.mul_scalar(1e-12f32)), false);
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

/// Time the classes in `which`: a part at home and on the card, a row at
/// home, in part and whole, as far as there is room. What could not be timed
/// stays [`Rates::UNKNOWN`] in that respect and is never planned.
fn measure(g: &mut Graph, st: &mut State, rows: &[Row], room: u64, which: &[usize]) {
    let device = st.device.clone();
    let host = crate::backend::cpu_device();
    let t = st.parts.len();
    let mut rates = std::mem::take(&mut st.rates);
    rates.resize(rows.iter().map(|r| r.class + 1).max().unwrap_or(0), Rates::UNKNOWN);
    let (parts, links) = (st.parts.clone(), st.links.clone());
    let main: Vec<usize> = (0..t).filter(|&i| parts[i].0 == Of::Main).collect();
    // The whole trunk at home, once: every part's cost there and the value
    // that enters it.
    let mut entering = Vec::new();
    if main.iter().any(|&i| which.contains(&rows[i].class)) {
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
                .filter(|(i, _)| rows[**i].class == c)
                .map(|(_, s)| median(s[2..].to_vec()))
                .collect();
            if !of_class.is_empty() {
                of_class.sort_by(f64::total_cmp);
                rates[c].host_s = of_class[of_class.len() / 2];
            }
        }
        let x = Tensor::<3>::zeros([1, 1, g.hidden], (&host, crate::backend::float_dtype(&host)));
        let trips: Vec<f64> = (0..24)
            .map(|_| {
                let s = std::time::Instant::now();
                let _ = x.clone().to_device(&device).to_device(&host).into_data();
                s.elapsed().as_secs_f64() / 2.0
            })
            .collect();
        st.cross_s = median(trips[4..].to_vec());
    }
    let hidden = g.hidden;
    let mut done = vec![false; rates.len()];
    let mut card = Card::new(g, st, rows, room);
    // One part of each class on the card; a routing part carries the timing
    // of its row, whose router has to be there.
    let steps: Vec<(Option<usize>, Option<usize>)> = if links.is_empty() {
        (t..rows.len()).map(|r| (None, Some(r))).collect()
    } else {
        links.iter().map(|l| (Some(l.part), l.row)).collect()
    };
    for (part, row) in steps {
        let fresh = |i: Option<usize>, done: &[bool]| i.is_some_and(|i| which.contains(&rows[i].class) && !done[rows[i].class]);
        let (new_part, new_row) = (fresh(part, &done) && part.is_some_and(|p| parts[p].0 == Of::Main), fresh(row, &done));
        if !new_part && !new_row {
            continue;
        }
        let was_there = part.is_none_or(|p| card.away[p].is_some());
        let there = was_there || part.is_some_and(|p| card.room(0).is_some_and(|r| r >= rows[p].bytes()) && card.put(0, p, &[0]).is_ok());
        let mut at_home = None;
        if let Some(r) = row.filter(|_| new_row) {
            done[rows[r].class] = true;
            if there {
                let timed = time_rows(&mut card, r, t, hidden);
                let known = &mut rates[rows[r].class];
                // An older reading beats none.
                known.host_s = timed.host_s.max(if timed.host_s > 0.0 { 0.0 } else { known.host_s });
                if timed.full_s < f64::MAX {
                    known.full_s = timed.full_s;
                }
                if timed.mixed[0] < f64::MAX {
                    known.mixed = timed.mixed;
                }
            }
        }
        if let Some(r) = row {
            at_home = Some(rates[rows[r].class].host_s);
        }
        if let Some(p) = part.filter(|_| new_part) {
            done[rows[p].class] = true;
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
                    // The step's experts ran at home: that is the row's cost.
                    rates[rows[p].class].full_s = (s - at_home.unwrap_or(0.0)).max(s * 0.02);
                }
            }
        }
        if let Some(p) = part.filter(|_| there && !was_there) {
            card.release(p);
            card.settle();
        }
    }
    drop(card);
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
}

fn median(mut s: Vec<f64>) -> f64 {
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(0.0)
}

/// Row item `r` (its router is on the card) at home, in part and whole.
fn time_rows(card: &mut Card<'_>, r: usize, t: usize, hidden: usize) -> Rates {
    let device = card.device.clone();
    let (units, k) = (card.rows[r].units, card.rows[r].k as f64);
    let probe = |card: &mut Card<'_>, n: usize| -> Option<(f64, f64)> {
        card.release(r);
        card.settle();
        let on: Vec<u16> = (0..n).filter_map(|e| u16::try_from(e).ok()).collect();
        let need = card.rows[r].unit_bytes * n as u64;
        if n > 0 && (card.room(0)? < need || card.put(0, r, &on).is_err()) {
            return None;
        }
        let f = routed(card.g).find(|f| f.layer == r - t)?;
        let (s, runs) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| time_row(f, hidden, &device))).ok()?;
        let total: u64 = runs.iter().sum();
        let hits: u64 = runs[..n].iter().sum();
        Some((if total > 0 { k * hits as f64 / total as f64 } else { k }, s))
    };
    let mut out = Rates::UNKNOWN;
    if let Some((_, s)) = probe(card, 0) {
        out.host_s = s;
        let part: Vec<(f64, f64)> = [units / 4, units / 2, units * 3 / 4].into_iter().filter(|n| *n > 0).filter_map(|n| probe(card, n)).collect();
        // A line needs two points.
        if part.len() > 1 {
            out.mixed = Rates::fit(&part, k);
        }
        out.full_s = probe(card, units).map_or(f64::MAX, |x| x.1);
    }
    card.release(r);
    card.settle();
    out
}

fn rates_key(id: &str) -> String {
    format!("place-rates-v3-{id}-{}-{}-{}g", crate::persist::cpu_fingerprint(), crate::backend::gpu_race().name, card().map_or(0, |c| c.0) >> 30)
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
    with(g, |_, st| st.most = most);
}

/// What auto's race of the arms is saved under.
#[must_use]
pub fn race_id(id: &str) -> String {
    format!("graph-{id}-place4-{}", crate::backend::gpu_race().name)
}

/// Have every rate a plan for `room` can use: the saved ones, then a timing
/// of what those lack and there is room for.
fn know_rates(g: &mut Graph, st: &mut State, room: u64) {
    let key = rates_key(&st.id);
    if st.rates.is_empty()
        && let Some(s) = read::<Saved>(&key).filter(|s| s.classes == st.classes() && s.rates.len() == s.classes.len())
    {
        (st.rates, st.cross_s) = (s.rates, s.cross_s);
    }
    let which = st.unknown(room);
    if which.is_empty() || (st.tried > 0 && room <= st.tried) {
        return;
    }
    st.tried = room.max(1);
    let rows = st.items();
    measure(g, st, &rows, room, &which);
    for (c, r) in st.rates.iter().enumerate().filter(|(c, _)| which.contains(c)) {
        let ms = |s: f64| if s < f64::MAX { format!("{:.3} ms", s * 1e3) } else { "not timed (no room)".into() };
        eprintln!("[mummu] placement: weights of kind {c}: {} at home, {} on the accelerator, from {} in part", ms(r.host_s), ms(r.full_s), ms(r.mixed[0]));
    }
    // Only what was timed is saved as known: the rest is UNKNOWN there too,
    // and the next load with the room for it times it.
    write(&key, &Saved { classes: st.classes(), rates: st.rates.clone(), cross_s: st.cross_s });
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
    if crate::backend::is_flex(device) || foreign || state(g).is_some() {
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
            let row = m.nodes.iter().find_map(|n| if let Block::Routed(r) = &n.block { Some(r.layer) } else { None });
            parts.push((Of::Mtp, Part { nodes: 0..m.nodes.len(), table: None, row }));
        }
        parts.iter().filter(|p| p.0 == Of::Main).for_each(|(_, p)| rehome::run_on(g, p, device));
    }
    let seen = read::<u64>(&seen_key(id)).unwrap_or(0);
    let reserve = reserve(g, IDLE_CTX, device, seen);
    if trunk_at_home {
        let host = crate::backend::cpu_device();
        g.nodes.iter_mut().for_each(|n| n.device = Some(host.clone()));
        if let Some(m) = g.mtp.as_mut().and_then(Arc::get_mut) {
            m.nodes.iter_mut().for_each(|n| n.device = Some(host.clone()));
        }
    }
    // A trunk its loader put there has to have landed to be counted.
    let _ = Device::sync(device);
    crate::backend::return_memory(device);
    let mut classes = Vec::new();
    let mut rows = describe_parts(g, &parts, device, &mut classes);
    let pool_rows = pool.as_ref().map_or_else(Vec::new, |p| describe_rows(g, p, &mut classes));
    let units: Vec<usize> = pool_rows.iter().map(|r| r.units).collect();
    rows.extend(pool_rows);
    let t = parts.len();
    let mut st = State {
        links: parts.iter().enumerate().map(|(i, (_, p))| Link { part: i, row: p.row.map(|r| r + t) }).collect(),
        stream: current_stream(),
        away: (0..t).map(|_| None).collect(),
        copies: Copies::default(),
        parts,
        reserve,
        ctx: IDLE_CTX,
        seen,
        beside: 0,
        most,
        looked: (0, 0.0),
        usage: read(&format!("expert-use-v1-{id}")).filter(|u: &Usage| u.fits(&units)).unwrap_or_default(),
        id: id.to_string(),
        device: device.clone(),
        held: vec![None; rows.len()],
        rows,
        rates: Vec::new(),
        cross_s: 0.0,
        tried: 0,
        unsaved: 0,
        arm: Arm::Host,
        predicted_s: 0.0,
        settled: 0,
        upload_bps: 0.0,
        racing: None,
    };
    // No reading, no room: a weight always runs at home, an allocation that
    // fails cannot be taken back.
    let room = st.room().unwrap_or(0);
    if crate::trace::on("place") {
        eprintln!("[place] free {:?} MiB, pool {:?}, room {} MiB", card().map(|c| c.1 >> 20), device.memory_pool_usage(), room >> 20);
    }
    let rows = st.items();
    let all = st.problem(&rows, &[room]).all();
    let plan = match all {
        Some(p) => p,
        None => {
            know_rates(g, &mut st, room);
            let arm = crate::auto::cached_pick(&race_id(id), KNOB).map_or(Arm::Mixed, |s| RACED[s.min(RACED.len() - 1)]);
            st.problem(&rows, &[room]).solve(arm, &st.rates)
        }
    };
    settle(g, &mut st, plan, room);
    st.say();
    *lock(g) = Some(st);
    Ok(())
}

/// [`place`] for a graph whose family loader put the trunk on a device: its
/// experts, by the weights id their file's blocks are registered under.
pub(super) fn place_loaded(g: &mut Graph) {
    let Some((device, id)) = routed(g).next().map(|r| {
        let id = r.pool.home(r.layer, 0).kquant_sites().map_or_else(|| "float".to_string(), |s| s[0].group().to_string());
        (r.router.weight.val().device(), id)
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

/// Bring every trunk part home and forget the placement: `g` is about to go
/// (or to be placed by someone else).
pub fn withdraw(g: &mut Graph) {
    let Some(mut st) = lock(g).take() else { return };
    let st = &mut st;
    for (away, (of, part)) in st.away.iter_mut().zip(&st.parts) {
        if let (Some(a), Some(g)) = (away.take(), graph_of(g, *of)) {
            on_stream(st.stream, || rehome::recall(g, part, a));
        }
    }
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
    let r = f(g, &mut st);
    *lock(g) = Some(st);
    Some(r)
}

/// Apply `plan` and record what came of it.
fn settle(g: &mut Graph, st: &mut State, mut plan: Plan, room: u64) {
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
        // Recorded steps and their state are of the weights as they were.
        g.decode_session.clear();
        let mut card = Card::new(g, st, &rows, room);
        card.bytes = plan::held_bytes(&held, &rows, 0);
        if let Err(e) = plan::apply(&mut card, &rows, &mut held, &plan.rows) {
            eprintln!("[mummu] placement stopped early, the rest runs on the host: {e}");
        }
        let sent = card.sent;
        if sent.1 > 0.0 {
            st.upload_bps = sent.0 as f64 / sent.1;
        }
    }
    st.held = held;
    on_stream(st.stream, || crate::backend::return_memory(&st.device));
    if crate::trace::on("place") {
        eprintln!("[place] free {} -> {} MiB for {} MiB held", before >> 20, card().map_or(0, |c| c.1) >> 20, st.held_bytes() >> 20);
    }
    let now = st.items();
    st.predicted_s = if st.rates.is_empty() { 0.0 } else { st.problem(&now, &[]).predict(&st.rates, &st.held) };
    st.arm = plan.arm;
    st.settled = card().map_or(0, |c| c.1 + st.held_bytes());
}

/// Bytes a request of `ctx` tokens may need beside the weights: the graph's
/// state, a prompt piece's transients twice over (the allocator keeps the
/// last piece's pages while it carves the next one's), and the pages all of
/// it is carved from ([`pages`]). Never less than requests were seen to take
/// (`seen`, [`note_request`]).
fn reserve(g: &Graph, ctx: usize, device: &Device, seen: u64) -> u64 {
    let peak = g.piece_memory(ctx.saturating_sub(PIECE), false).peak_bytes(PIECE);
    (g.static_bytes(1, ctx, device) + 2 * peak as u64 + pages(device)).max(seen)
}

/// One page of every size `device`'s allocator hands out. It takes memory
/// from the driver a page at a time, a small tensor's as well: a request of
/// any size may open one more of each.
fn pages(device: &Device) -> u64 {
    crate::backend::transient_memory(device).map_or(0, |m| m.1)
}

/// What a model's requests were seen to take is saved under.
fn seen_key(id: &str) -> String {
    format!("request-memory-v2-{id}-{}", crate::backend::gpu_race().name)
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
    if held > st.seen {
        st.seen = held;
        st.reserve = st.reserve.max(held);
        write(&seen_key(&st.id), &held);
    }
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

/// Run `f` and wait for its work on `device`: `Err` when something of it
/// failed there. The device works again after: reporting a queue of errors
/// empties it, and what never got memory is dropped with `f`'s result.
pub(super) fn attempt<R>(device: &Device, f: impl FnOnce() -> R) -> Result<R, String> {
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            RECOVERING.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    RECOVERING.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let _leave = Leave;
    let caught = |f: &mut dyn FnMut() -> Result<(), String>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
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
            Err(e)
        }
        (Ok(()), None) => Err("nothing ran".into()),
    }
}

/// An allocation failed inside a forward: send experts home, the ones that
/// cost least to lose, until a page of every size fits again. `false`: none
/// is left to send. The room stays free for the requests that follow.
pub(super) fn make_room_after_failure(g: &Graph) -> bool {
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return false };
    let need = pages(&st.device).max(1);
    st.reserve += need;
    let sent = pool_of(g).is_some_and(|pool| send_home(st, &pool, need));
    on_stream(st.stream, || crate::backend::return_memory(&st.device));
    sent
}

/// Drop the device copies of the experts that cost least to lose, `need`
/// bytes of them or all there are.
fn send_home(st: &mut State, pool: &ExpertPool, need: u64) -> bool {
    let t = st.parts.len();
    let rows = st.items();
    // The trunk's state for a running request is on its devices: it is out
    // of the question, so it is not in the problem.
    let held: Held = st.held.iter().enumerate().map(|(i, h)| h.clone().filter(|_| i >= t)).collect();
    let out = plan::shed(&rows, &st.rates, &held, 0, need);
    for &l in &out {
        let _ = on_stream(st.stream, || pool.set_resident(l - t, &[], &st.device));
        st.held[l] = None;
    }
    on_stream(st.stream, || crate::backend::return_memory(&st.device));
    st.settled = card().map_or(0, |c| c.1 + st.held_bytes());
    !out.is_empty()
}

/// The name of auto's placement knob; a setting is a place in [`RACED`].
pub const KNOB: &str = "placement";

/// Is there anything for auto to race: did something have to stay home?
#[must_use]
pub fn arms(g: &Graph) -> usize {
    if lock(g).as_ref().is_some_and(|s| !s.rates.is_empty()) { RACED.len() } else { 0 }
}

/// Solve arm `s` for the race's room and apply it.
pub fn set_arm(g: &mut Graph, s: usize) {
    with(g, |g, st| {
        let room = st.racing.or_else(|| st.room()).unwrap_or(0);
        let rows = st.items();
        let p = st.problem(&rows, &[room]).solve(RACED[s.min(RACED.len() - 1)], &st.rates);
        settle(g, st, p, room);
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
    let c = st.problem(&rows, &[room]).candidates(&st.rates);
    if c.iter().any(|p| p.arm == arm) { Ok(()) } else { Err(format!("{arm:?} is the same plan as another, or far slower")) }
}

/// Start (or stop) holding still while auto times arms. Starting folds in
/// the use measured so far, which is what every arm is then solved for.
pub fn hold(g: &Graph, on: bool) {
    let pool = pool_of(g);
    let mut slot = lock(g);
    let Some(st) = slot.as_mut() else { return };
    if on {
        fold(pool.as_deref(), st);
    } else {
        st.say();
    }
    st.racing = on.then(|| st.room().unwrap_or(0));
}

fn fold(pool: Option<&ExpertPool>, st: &mut State) {
    let Some(pool) = pool else { return };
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
/// Whether a part of the trunk moved: state kept from earlier requests is
/// then on the wrong device.
pub fn after_request(g: &mut Graph) -> bool {
    let pool = pool_of(g);
    with(g, |g, st| {
        if st.racing.is_some() {
            return false;
        }
        fold(pool.as_deref(), st);
        let Some(room) = st.room() else { return false };
        let before = trunk_held(st);
        if st.held_bytes() > room {
            give_back(g, st, room);
            return trunk_held(st) != before;
        }
        if st.rates.is_empty() {
            return false;
        }
        // A card that was too full to time something may have room now.
        know_rates(g, st, room);
        let rows = st.items();
        let rooms = [room];
        let p = st.problem(&rows, &rooms);
        let want = p.solve(st.arm, &st.rates);
        if plan::repays(&p, &st.rates, &st.held, &want.rows, st.upload_bps) {
            settle(g, st, want, room);
            st.say();
        }
        trunk_held(st) != before
    })
    .unwrap_or(false)
}

/// [`after_request`] for a watcher that calls it every few seconds: does
/// nothing until the card's room changed by more than the guard, or enough
/// tokens were counted to change what is hot.
pub fn idle(g: &mut Graph) -> bool {
    let pool = pool_of(g);
    let due = with(g, |g, st| {
        if st.racing.is_some() {
            return false;
        }
        fold(pool.as_deref(), st);
        let (Some(room), Some((total, _))) = (st.room(), card()) else { return false };
        let tokens = st.usage.tokens.iter().copied().fold(0.0, f64::max);
        let due = st.held_bytes() > room || room.abs_diff(st.looked.0) > total / GUARD_SHARE || (tokens - st.looked.1).abs() > plan::HALF_LIFE / 16.0;
        if due {
            st.looked = (room, tokens);
            // The long request is over: what it needed is not reserved on.
            if st.ctx > IDLE_CTX {
                st.ctx = IDLE_CTX;
                st.reserve = reserve(g, IDLE_CTX, &st.device, st.seen);
            }
        }
        due
    });
    due == Some(true) && after_request(g)
}

fn trunk_held(st: &State) -> Vec<bool> {
    st.held.iter().take(st.parts.len()).map(Option::is_some).collect()
}

/// Drop what costs least to lose until the rest fits `room`.
fn give_back(g: &mut Graph, st: &mut State, room: u64) {
    let rows = st.items();
    let need = st.held_bytes().saturating_sub(room);
    let out = st.problem(&rows, &[room]).shed(&st.rates, &st.held, 0, need);
    if out.is_empty() {
        return;
    }
    let mut want = st.held.clone();
    out.into_iter().for_each(|l| want[l] = None);
    settle(g, st, Plan { arm: st.arm, rows: want, predicted_s: 0.0 }, room);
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
        grow(g, st, ctx);
        let before = trunk_held(st);
        if let Some(room) = st.room().filter(|r| st.racing.is_none() && st.held_bytes() > *r) {
            give_back(g, st, room);
        }
        trunk_held(st) != before
    })
    .unwrap_or(false)
}

fn grow(g: &Graph, st: &mut State, ctx: usize) {
    if ctx > st.ctx {
        st.reserve = reserve(g, ctx, &st.device, st.seen);
        st.ctx = ctx;
    }
}

/// [`before_request`] from inside a forward, where only experts can move:
/// the trunk's state for this request is on its devices already.
pub(super) fn make_room(g: &Graph, ctx: usize) {
    if ctx <= IDLE_CTX {
        return;
    }
    let mut slot = lock(g);
    let (Some(st), Some(pool)) = (slot.as_mut(), pool_of(g)) else { return };
    grow(g, st, ctx);
    let Some(room) = st.room().filter(|r| st.held_bytes() > *r) else { return };
    let need = st.held_bytes() - room;
    send_home(st, &pool, need);
    eprintln!("[mummu] placement: a {ctx}-token context needs the room, experts went home");
    st.say();
}

/// Does `g` run on an accelerator with some of its weights on the host?
#[must_use]
pub fn split(g: &Graph) -> bool {
    lock(g).as_ref().is_some_and(|s| !s.rates.is_empty())
}

/// The placement of `g` in one line, for benchmarks; `None` when it was not
/// placed.
#[must_use]
pub fn describe_placement(g: &Graph) -> Option<String> {
    let slot = lock(g);
    let st = slot.as_ref()?;
    let (whole, rows, slots, hit) = st.rows_held();
    Some(format!(
        "arm={:?} parts={}/{} whole={whole}/{rows} slots={slots} hit={hit:.3} mib={} reserve_mib={} predicted_{}_ms={:.3}",
        st.arm,
        st.parts_held(),
        st.parts.len(),
        st.held_bytes() >> 20,
        st.reserve >> 20,
        if st.links.is_empty() { "experts" } else { "token" },
        st.predicted_s * 1e3
    ))
}

#[cfg(test)]
mod memory_tests {
    use super::*;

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

    /// The reserve follows the allocator: it covers its largest page.
    #[test]
    fn the_reserve_covers_the_allocators_pages() {
        let host = crate::backend::cpu_device();
        let Some(gpu) = crate::auto::accelerator(&host) else { return };
        crate::backend::tight_memory(&gpu);
        let Some(pools) = gpu.memory_pool_report() else { return };
        let g = crate::onboard::ingest::qwen2(&crate::models::qwen2::toy_for_tests(32, &host));
        let largest = pools.iter().map(|p| p.page_size).max().unwrap_or(0);
        assert!(reserve(&g, IDLE_CTX, &gpu, 0) >= largest);
        assert_eq!(reserve(&g, IDLE_CTX, &gpu, 1 << 50), 1 << 50, "never less than was seen");
    }
}
