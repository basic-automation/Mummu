//! **Speculative decoding**, shared by every [`crate::models::CausalLm`].
//!
//! A drafter proposes the next few tokens; the target model checks all of
//! them in ONE forward (`forward_rows`, batched rows — which is what lets a
//! routed `MoE` read each expert's weights once per window instead of once
//! per token), the longest agreeing prefix is kept, and the cache is
//! rewound past the rest. The driver is [`crate::decode::speculative_loop`];
//! this module holds its parts:
//!
//! - [`SpecCache`]: how a model's decode state is rewound (truncate a KV
//!   cache, or restore a snapshot of recurrent state).
//! - [`Drafter`] / [`PromptLookup`]: a drafter that needs no second model —
//!   it copies what followed the most recent earlier occurrence of the
//!   context's last few tokens (code, quotes, lists, tool calls and
//!   summaries repeat their inputs constantly).
//! - [`Window`]: the window size, chosen from measured acceptance and
//!   measured per-pass cost, persisted per model × machine, and switched
//!   off when speculating does not pay.
//!
//! Exactness: greedy output is the greedy output (the kept prefix is what
//! argmax would have picked anyway), and sampling uses the standard
//! speculative acceptance rule, so the output distribution is unchanged.
//! That is up to rounding: a pass over several rows need not round like the
//! one-row steps it replaces, so drafting may flip a near tie. The text is as
//! good, not always the same: on a 1.2B model on the host one pass of 2 to 5
//! rows moved the gap between two close logits by up to 0.26, where the median
//! gap between a text's best two was 2.0.

use crate::ledger::{ACCEPTANCE, Ledger};
use crate::nn::LayerKv;

/// How the driver speculates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Mummu decides: on only while it measures a gain (see [`Window`]).
    Auto,
    /// Always draft this many tokens (tests, benches).
    Fixed(usize),
    /// Never speculate.
    Off,
}

/// A decode state the speculative driver can rewind.
pub trait SpecCache: Sized {
    /// Can [`Self::truncate_to`] rewind this state? (A KV cache can; a
    /// recurrent state cannot, and is rewound from a snapshot instead.)
    fn can_truncate(&self) -> bool;
    /// Forget every position at or past `len`. Only called when
    /// [`Self::can_truncate`].
    fn truncate_to(&mut self, len: usize);
    /// The state is about to reach `rows` positions: make room once, where
    /// that saves growing piece by piece. Changes no value.
    fn reserve(&mut self, _rows: usize) {}
    /// A copy to restore after a rejected draft (tensors are shared
    /// handles, so this is cheap for device state).
    fn snapshot(&self) -> Self;
    /// Bytes this state holds (what a kept copy costs; see
    /// [`crate::reuse`]). 0 when unknown.
    fn bytes(&self) -> u64 {
        0
    }
    /// This state as bytes that outlive the process (warm session reopen;
    /// see [`crate::reuse`]). `None`: this state does not persist, and the
    /// store keeps it in memory only. The bytes must restore the state
    /// exactly — a resumed decode is the uninterrupted one — so a state
    /// holding anything that cannot round-trip byte for byte says `None`
    /// rather than approximate.
    fn persist(&self) -> Option<Vec<u8>> {
        None
    }
    /// Take back what [`Self::persist`] wrote, onto `device`. Called on a
    /// fresh state of the same model; `false` (and the state untouched)
    /// when the bytes are not this state's shape — another model's, a
    /// truncated file, a format this build does not know.
    fn restore(&mut self, _bytes: &[u8], _device: &burn::tensor::Device) -> bool {
        false
    }
}

/// Bytes of one tensor's storage.
#[must_use]
pub fn tensor_bytes<const D: usize>(t: &burn::tensor::Tensor<D>) -> u64 {
    (t.shape().num_elements() * t.dtype().size()) as u64
}

/// Bytes of one layer's KV.
#[must_use]
pub fn kv_bytes(kv: &LayerKv) -> u64 {
    kv.as_ref().map_or(0, |e| tensor_bytes(&e.k) + tensor_bytes(&e.v))
}

/// Proposes tokens to verify. A model with multi-token-prediction heads
/// would implement this over them; [`PromptLookup`] needs nothing.
pub trait Drafter {
    /// Up to `max` tokens likely to follow `history` (may be fewer, or none).
    fn propose(&mut self, history: &[u32], max: usize) -> Vec<u32>;

    /// The trunk's hidden rows for positions `start..start + rows` (each
    /// row computed with the committed token at its position as input).
    /// Re-observing a position replaces what was seen there. Drafters that
    /// read only tokens ignore it.
    fn observe(&mut self, _start: usize, _hidden: burn::tensor::Tensor<2>) {}

    /// [`Self::propose`] with an early stop: before keeping draft `i` the
    /// drafter asks `keep(i, q)`, `q` its own probability that the target
    /// picks that token (1 when it has no estimate), and stops at the first
    /// `false` — a drafter that drafts one token at a time saves the rest
    /// of its work. The driver's gate weighs the expected gain against the
    /// measured cost of one more row (see [`Window::worth`]).
    fn propose_gated(
        &mut self,
        history: &[u32],
        max: usize,
        keep: &mut dyn FnMut(usize, f32) -> bool,
    ) -> Vec<u32> {
        let mut d = self.propose(history, max);
        let n = (0..d.len()).take_while(|&i| keep(i, 1.0)).count();
        d.truncate(n);
        d
    }

    /// Ways this drafter can draft (0 its default), each raced by the
    /// driver as its own arm — e.g. the MTP head over the full vocabulary
    /// and over frequency-ranked subsets of it.
    fn variants(&self) -> usize {
        1
    }

    /// Can variant `v` draft now (a variant built in the background may
    /// not be ready yet)?
    fn variant_ready(&self, v: usize) -> bool {
        v == 0
    }

    /// Draft with variant `v` from now on.
    fn set_variant(&mut self, _v: usize) {}
}

/// Prompt-lookup (suffix) drafting, the model-free drafter every model
/// gets: find the longest suffix of the context (up to `max_ngram` tokens)
/// that occurred before, and propose what followed it. Where it occurred
/// more than once, each draft is the continuation most of those
/// occurrences agree on, and its confidence (for [`Drafter::propose_gated`])
/// is the share that agree, shrunk toward one half for few occurrences —
/// so repetitive text (code, quotes, lists, tool calls, edits) drafts long
/// and one-off matches draft short.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookup {
    /// Longest suffix tried.
    pub max_ngram: usize,
    /// Shortest suffix accepted as a match (1 matches too much noise).
    pub min_ngram: usize,
}

impl Default for PromptLookup {
    fn default() -> Self {
        Self {
            max_ngram: 12,
            min_ngram: 2,
        }
    }
}

impl PromptLookup {
    /// Start positions (just past the match) of every earlier occurrence of
    /// the longest matching suffix, latest first.
    fn matches(&self, history: &[u32]) -> Vec<usize> {
        let len = history.len();
        let top = self.max_ngram.min(len.saturating_sub(1));
        if top < self.min_ngram {
            return Vec::new();
        }
        // One scan: for each earlier end position, how far back it agrees
        // with the context's suffix (capped at `top`).
        let mut best = 0usize;
        let mut at: Vec<usize> = Vec::new();
        for end in (self.min_ngram..len).rev() {
            let mut n = 0;
            while n < top && n < end && history[end - 1 - n] == history[len - 1 - n] {
                n += 1;
            }
            if n < self.min_ngram || n < best {
                continue;
            }
            if n > best {
                best = n;
                at.clear();
            }
            at.push(end);
        }
        at
    }
}

impl Drafter for PromptLookup {
    fn propose(&mut self, history: &[u32], max: usize) -> Vec<u32> {
        self.propose_gated(history, max, &mut |_, _| true)
    }

    fn propose_gated(
        &mut self,
        history: &[u32],
        max: usize,
        keep: &mut dyn FnMut(usize, f32) -> bool,
    ) -> Vec<u32> {
        let mut live = self.matches(history);
        let len = history.len();
        let mut out = Vec::new();
        while out.len() < max && !live.is_empty() {
            let i = out.len();
            // The continuation most live occurrences agree on (ties: latest).
            let mut votes: Vec<(u32, usize)> = Vec::new();
            for &s in &live {
                if s + i < len {
                    let t = history[s + i];
                    match votes.iter_mut().find(|v| v.0 == t) {
                        Some(v) => v.1 += 1,
                        None => votes.push((t, 1)),
                    }
                }
            }
            let Some(&(tok, agree)) = votes.iter().reduce(|a, b| if b.1 > a.1 { b } else { a })
            else {
                break;
            };
            // Laplace-smoothed share of occurrences that agree.
            #[allow(clippy::cast_precision_loss)]
            let q = (agree as f32 + 1.0) / (live.len() as f32 + 2.0);
            if !keep(i, q) {
                break;
            }
            out.push(tok);
            live.retain(|&s| s + i < len && history[s + i] == tok);
        }
        out
    }
}

/// Largest window tried. A bound, not a choice: the window actually
/// drafted is picked from measured acceptance and measured verify cost
/// ([`Window::next`]). The bound is where the marginal drafted token stops
/// being able to pay for its verify row — expected tokens grow as
/// `(1 - a^(t+1)) / (1 - a)` while verify cost grows with rows, so past
/// eight even a strong acceptance (a = 0.9) adds under half a token for a
/// whole extra row of every layer, and the draft pool and cost tables are
/// sized by it.
pub const MAX_WINDOW: usize = 8;
/// Speculation must beat plain decoding by this factor to stay on (below
/// it, measurement noise could switch it on for a loss).
const MIN_GAIN: f64 = 1.05;
/// While off, re-measure with one draft every this many plain steps at
/// first; each probe that measures a loss doubles the interval (up to
/// [`MAX_BACKOFF`]×), a winning one resets it — Cascade's test-and-set with
/// exponential back-off, so a model where speculation never pays spends
/// ever less on finding that out again.
const PROBE_EVERY: usize = 32;
/// Largest probe interval, in multiples of [`PROBE_EVERY`].
const MAX_BACKOFF: usize = 16;
/// Verify passes measured before speculation may turn on.
const MIN_SAMPLES: usize = 4;
/// Weight of each new observation.
const EMA: f64 = 0.1;

/// Tokens a shadow draft proposes ([`Window::shadow`]).
const SHADOW: usize = 4;
/// Share of the decoding time a shadowed window's probes may lose.
const PROBE_SHARE: f64 = 0.01;
/// Weight of a pass that was faster than thought: other work on the machine
/// can only slow one down.
const FASTER: f64 = 0.3;
/// A pass counts for at most this many times what its shape is known to take.
const BLIP: f64 = 2.0;
/// Plain steps of what drafting has won that it may lose again before it stops.
const SURPLUS: f64 = 4.0;
/// Drafts' worth of evidence that saved acceptance counts for. It is another
/// text's: at its full weight four drafts in a row that this one rejected
/// still left drafting on.
const PRIOR: f64 = 2.0;

/// `old` seconds after a pass that took `secs`.
fn blend(old: Option<f64>, secs: f64, slower: f64) -> f64 {
    old.map_or(secs, |c| c + if secs < c { FASTER.max(slower) } else { slower } * (secs.min(BLIP * c) - c))
}

/// Seconds of plain decoding a shadowed window's next probe may draw on, per
/// key: requests shorter than a probe is worth add up.
static CREDIT: std::sync::Mutex<std::collections::BTreeMap<String, f64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Pass shapes this process has run, per window key; [`REMEASURED`] once the
/// key's saved costs were doubted and measured again.
static SEEN: std::sync::Mutex<std::collections::BTreeSet<(String, usize)>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
const REMEASURED: usize = 0;
/// Verifying `rows` tokens at once does no more than `rows` steps would. A
/// saved cost this many times that is of something else: a compile.
const DOUBTED: f64 = 2.0;

/// Window sizes a probe cycles through while speculation is off, so the
/// cost of more than one pass shape is measured.
const PROBE_WINDOWS: [usize; 3] = [1, 2, 4];

/// The adaptive window: measured per-token acceptance `alpha` and the
/// measured per-pass cost `c(rows)` of each pass shape seen (a verify pass
/// is rarely linear in its rows: on a host the first extra row can cost
/// most of a step and the rest little); shapes not yet measured are
/// interpolated, or extrapolated along `c1 + per_row * (rows - 1)`. The window is the
/// `T` maximising expected tokens per second,
/// `(1 - alpha^(T+1)) / (1 - alpha) / c(T + 1)`, against plain decoding's
/// `1 / c1` — and 0 (off) when no `T` gains [`MIN_GAIN`].
#[derive(Debug, Clone)]
pub struct Window {
    key: Option<String>,
    mode: Mode,
    /// Per-draft-token acceptance (geometric: accepted / (accepted + rejects)).
    accepted: f64,
    rejected: f64,
    /// Seconds for a one-row pass.
    c1: Option<f64>,
    /// Extra seconds per additional row (the linear fallback).
    per_row: Option<f64>,
    /// Measured seconds of a pass over `rows` tokens, by `rows`.
    rows_cost: [Option<f64>; MAX_WINDOW + 2],
    /// Which of them this window measured. The others are from another time,
    /// and only their ratio to `c1` is believed ([`Self::known`]).
    measured: [bool; MAX_WINDOW + 2],
    since_probe: usize,
    /// The start-up test phase is over (it runs once per window).
    tested: bool,
    /// Current probe interval (back-off).
    probe_every: usize,
    /// Seconds a drafter spends per drafted token (0 for prompt lookup).
    draft_cost: Option<f64>,
    /// Summed drafter confidence and drafted tokens (decayed), to
    /// calibrate a drafter's confidence against measured acceptance.
    conf: f64,
    conf_n: f64,
    /// Probes taken (cycles [`PROBE_WINDOWS`]).
    probes: usize,
    /// Verify passes measured (probes included).
    samples: usize,
    /// Auto: speculating now (only after a measured gain; off again when it
    /// has lost what it won).
    on: bool,
    /// Seconds won since drafting went on, up to [`SURPLUS`].
    won: f64,
    dirty: bool,
    /// The drafter costs nothing and this machine's pass costs are known, so
    /// acceptance is learnt from drafts that are never run
    /// ([`Self::shadow`]); passes are probed only for their cost.
    shadowed: bool,
    /// The outstanding shadow draft and where in the history it starts.
    draft: Option<(usize, Vec<u32>)>,
    /// Plain decoding seconds since the last verify pass.
    credit: f64,
    /// The saved costs were [`DOUBTED`]: what is measured now replaces them,
    /// also on a busy machine.
    doubted: bool,
    /// Workload domain hint (e.g. `Code` uses tuned acceptance/hysteresis so Auto
    /// matches or beats `Fixed(3)` on code generation).
    domain: DomainHint,
}

impl Window {
    /// A window for `mode`, starting from the persisted measurements under
    /// `key` (model × device × machine) when there are any.
    #[must_use]
    pub fn new(mode: Mode, key: Option<String>) -> Self {
        let mut w = Self {
            key,
            mode,
            // Prior: one accept in two, worth a probe.
            accepted: 1.0,
            rejected: 1.0,
            c1: None,
            per_row: None,
            rows_cost: [None; MAX_WINDOW + 2],
            measured: [false; MAX_WINDOW + 2],
            since_probe: 0,
            tested: false,
            probe_every: PROBE_EVERY,
            draft_cost: None,
            conf: 0.0,
            conf_n: 0.0,
            probes: 0,
            samples: 0,
            on: false,
            won: 0.0,
            dirty: false,
            shadowed: false,
            draft: None,
            credit: 0.0,
            doubted: false,
            domain: DomainHint::General,
        };
        if let Some(v) = w.key.as_deref().and_then(crate::persist::read) {
            let f: Vec<f64> = v
                .split_whitespace()
                .filter_map(|x| x.parse().ok())
                .collect();
            if let [a, r, c1, pr, ref rest @ ..] = f[..] {
                let share = (PRIOR / (a + r).max(1e-9)).min(1.0);
                w.accepted = a * share;
                w.rejected = r * share;
                w.c1 = Some(c1);
                w.per_row = Some(pr);
                for (slot, &c) in w.rows_cost.iter_mut().skip(2).zip(rest) {
                    *slot = (c > 0.0).then_some(c);
                }
                // The cache is a prior for `cost()`/`gain()`, not a verdict.
                // Measurements outlive the conditions that took them (a
                // loaded tuning sweep poisons `rows_cost`; timings from a
                // different context disagree with real decode), so forcing
                // `samples` to MIN_SAMPLES here used to skip the test phase
                // and hold auto off forever on stale numbers. Leaving it
                // below MIN_SAMPLES lets this session's first steps re-measure;
                // the hysteresis in `observe_verify` corrects any bad prior.
                //
                // A pass that compiled its kernels was once saved as that
                // shape's cost (1.4 s for three rows where a step takes
                // 17 ms), and no probe is worth such a price: forget it, and
                // the start-up test measures afresh, once a process.
                let doubted = pr > DOUBTED * c1 || w.rows_cost.iter().enumerate().any(|(r, c)| c.is_some_and(|c| c > DOUBTED * r as f64 * c1));
                if doubted && !w.seen(REMEASURED) {
                    w.per_row = None;
                    w.rows_cost = [None; MAX_WINDOW + 2];
                    w.doubted = true;
                }
                // One row cannot take longer than several: it did on a busier
                // machine than they did.
                w.c1 = w.rows_cost.iter().flatten().copied().chain([c1]).reduce(f64::min);
            }
        }
        w
    }

    /// `MUMMU_AUTO=trace`: why drafting starts or stops.
    pub(crate) fn note(&self, what: &str, rows: usize, kept: usize, secs: f64) {
        if crate::auto::trace_on() {
            let ms = |c: Option<f64>| c.map_or(-1.0, |c| (c * 1e4).round() / 10.0);
            let costs: Vec<f64> = (1..=MAX_WINDOW + 1).map(|r| ms(self.cost(r))).collect();
            eprintln!(
                "mummu::spec: {what} (alpha {:.3}, gain {:.2}, {} samples; pass of {rows} rows kept {kept} in {:.1} ms; ms by rows {costs:?})",
                self.alpha(),
                self.score().unwrap_or(0.0),
                self.samples,
                secs * 1e3
            );
        }
    }

    /// Has this process noted `shape` under the window's key?
    fn seen(&self, shape: usize) -> bool {
        self.key.as_ref().is_some_and(|k| SEEN.lock().is_ok_and(|s| s.contains(&(k.clone(), shape))))
    }

    /// Notes a pass over `rows` tokens. `true` for the first of its shape in
    /// this process: it may have compiled its kernels, or raced how they are
    /// launched, so what it took is not what such a pass costs.
    fn first_of_shape(&self, rows: usize) -> bool {
        self.key.as_ref().is_some_and(|k| SEEN.lock().is_ok_and(|mut s| s.insert((k.clone(), rows))))
    }

    /// For a drafter that costs nothing to ask (prompt lookup): where the
    /// cache knows what a pass over a few rows costs, no pass is run to learn
    /// whether drafts are kept. The start-up test alone cost an OLMoE request
    /// on the host four passes of two to four steps each, 7% of a 128-token
    /// answer.
    #[must_use]
    pub fn shadowed(mut self) -> Self {
        self.shadowed = self.mode == Mode::Auto && self.c1.is_some() && self.per_row.is_some();
        if self.shadowed
            && let (Some(k), Ok(mut m)) = (&self.key, CREDIT.lock())
        {
            self.credit = m.remove(k).unwrap_or(0.0);
        }
        self
    }

    /// While plain decoding runs, holds the last draft of a
    /// [`Self::shadowed`] window against the tokens that came instead, and
    /// takes the next one from `propose`. A verify pass would have kept
    /// exactly the drafts that match, so acceptance is measured for free.
    pub fn shadow(&mut self, history: &[u32], propose: impl FnOnce(usize) -> Vec<u32>) {
        if !self.shadowed || self.on {
            self.draft = None;
            return;
        }
        if let Some((at, draft)) = &self.draft {
            let came = history.get(*at..).unwrap_or(&[]);
            let kept = came.iter().zip(draft).take_while(|(a, b)| a == b).count();
            if kept == came.len() && kept < draft.len() {
                return;
            }
            let drafted = draft.len();
            self.observe_kept(drafted, kept);
        }
        let draft = propose(SHADOW);
        self.draft = (!draft.is_empty()).then(|| (history.len(), draft));
    }

    /// `kept` of `drafted` tokens in a row were what decoding gives.
    fn observe_kept(&mut self, drafted: usize, kept: usize) {
        let decay = 1.0 - EMA;
        self.accepted = self.accepted * decay + kept as f64;
        self.rejected = self.rejected * decay + f64::from(u8::from(kept < drafted));
        self.samples += 1;
        self.dirty = true;
    }

    /// Is what a probe of `t` drafts is expected to lose within its share of
    /// the plain decoding since the last pass?
    fn affordable(&self, t: usize) -> bool {
        let (Some(c1), Some(cost)) = (self.c1, self.cost(t + 1)) else { return true };
        let a = self.alpha().min(0.999);
        let tokens = (1.0 - a.powi(i32::try_from(t + 1).unwrap_or(i32::MAX))) / (1.0 - a);
        cost - c1 * tokens <= PROBE_SHARE * self.credit
    }

    /// Auto: speculating now (rather than only probing).
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Measured per-token acceptance.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.accepted / (self.accepted + self.rejected).max(1e-9)
    }

    /// Seconds a pass over just `rows` tokens was measured to take. One saved
    /// earlier is held between a single row's and as many single rows': what
    /// is outside came from two different loads, and only a pass corrects it.
    fn known(&self, rows: usize) -> Option<f64> {
        let c1 = self.c1?;
        if rows == 1 {
            return Some(c1);
        }
        let c = self.rows_cost.get(rows).copied().flatten()?;
        Some(if self.measured[rows] { c } else { c.clamp(c1, c1 * rows as f64) })
    }

    /// Seconds for a pass over `rows` tokens: measured, else interpolated
    /// between the nearest measured shapes, else the linear fallback.
    fn cost(&self, rows: usize) -> Option<f64> {
        let c1 = self.c1?;
        if rows <= 1 {
            return Some(c1);
        }
        if let Some(c) = self.known(rows) {
            return Some(c);
        }
        let at = |r: usize| self.known(r);
        let lo = (1..rows).rev().find_map(|r| Some((r, at(r)?)))?;
        if let Some(hi) = (rows + 1..self.rows_cost.len()).find_map(|r| Some((r, at(r)?))) {
            let f = (rows - lo.0) as f64 / (hi.0 - lo.0) as f64;
            return Some(lo.1 + f * (hi.1 - lo.1));
        }
        // Past every measured shape: continue the average slope from c1 to
        // the widest measured shape (at least what the narrower rows cost on
        // average), or the linear fallback when only c1 is known.
        let slope = if lo.0 > 1 {
            (lo.1 - c1) / (lo.0 - 1) as f64
        } else {
            self.per_row?.max(0.0)
        };
        Some(lo.1 + slope * (rows - lo.0) as f64)
    }

    fn gain(&self, t: usize) -> Option<f64> {
        let c1 = self.c1?;
        let a = self.alpha().min(0.999);
        let tokens = (1.0 - a.powi(i32::try_from(t).ok()? + 1)) / (1.0 - a);
        Some(tokens / self.cost(t + 1)? * c1)
    }

    /// The best expected speed-up over plain decoding across windows, once
    /// both acceptance and per-pass cost are measured.
    #[must_use]
    pub fn score(&self) -> Option<f64> {
        (1..=MAX_WINDOW)
            .filter_map(|t| self.gain(t))
            .reduce(f64::max)
    }

    /// The window to draft now (0: decode plainly). `left` caps it at the
    /// tokens the generation may still emit.
    pub fn next(&mut self, left: usize) -> usize {
        let t = match self.mode {
            Mode::Off => 0,
            Mode::Fixed(t) => t,
            Mode::Auto => {
                // Off by default: plain decoding is never slowed. On only
                // after enough samples measure a gain of at least MIN_GAIN.
                let best = (1..=MAX_WINDOW)
                    .filter_map(|t| Some((self.gain(t)?, t)))
                    .fold((0.0, 0), |b, x| if x.0 > b.0 { x } else { b });
                if self.samples >= MIN_SAMPLES {
                    self.tested = true;
                }
                let min_gain = self.domain.min_gain();
                if !self.on && self.samples >= MIN_SAMPLES && best.0 >= min_gain {
                    self.on = true;
                    self.won = 0.0;
                    self.note("on", 0, 0, 0.0);
                } else if self.on && best.0 < min_gain {
                    self.on = false;
                    self.note("off, no gain expected", 0, 0, 0.0);
                }
                if self.on {
                    best.1
                } else {
                    // Test phase (Cascade): an unmeasured window probes
                    // on consecutive steps until it has MIN_SAMPLES, so a
                    // win shows within the first tokens of a request.
                    // Gate on `samples`, not `probes`: early probes may
                    // produce empty drafts (PromptLookup needs context
                    // depth), so the test phase must not burn through
                    // without any real verify measurements.
                    if !self.tested && !self.shadowed && self.samples < MIN_SAMPLES {
                        self.probes += 1;
                        let w = PROBE_WINDOWS[(self.probes - 1) % PROBE_WINDOWS.len()].min(left);
                        return w;
                    }
                    // Then a cheap probe every `probe_every` steps.
                    self.since_probe += 1;
                    let t = PROBE_WINDOWS[self.probes % PROBE_WINDOWS.len()];
                    if self.since_probe >= self.probe_every && (!self.shadowed || self.affordable(t)) {
                        self.since_probe = 0;
                        self.probes += 1;
                        t
                    } else {
                        0
                    }
                }
            }
        };
        t.min(left)
    }

    /// A plain one-step pass over `rows` tokens took `secs`.
    pub fn observe_plain(&mut self, rows: usize, secs: f64) {
        if self.first_of_shape(rows) {
            return;
        }
        self.credit += secs;
        if rows == 1 {
            let c1 = blend(self.c1, secs, EMA);
            // A machine that got busier or freed since they were saved did so
            // for every shape.
            if let Some(was) = self.c1.filter(|&c| c > 0.0) {
                for (c, _) in self.rows_cost.iter_mut().zip(&self.measured).filter(|(_, m)| !**m) {
                    *c = c.map(|c| c * c1 / was);
                }
            }
            self.c1 = Some(c1);
            self.dirty = true;
        }
    }

    /// A verify pass over `rows` tokens, `drafted` of them drafts and
    /// `kept` of those accepted, took `secs`.
    pub fn observe_verify(&mut self, rows: usize, drafted: usize, kept: usize, secs: f64) {
        if self.first_of_shape(rows) {
            // What it kept counts, not its time nor as a sample; the next
            // probe is the same one again.
            self.observe_kept(drafted, kept);
            self.samples -= 1;
            if !self.on {
                self.probes = self.probes.saturating_sub(1);
                self.since_probe = self.probe_every;
            }
            return;
        }
        if self.doubted && let (Some(k), Ok(mut s)) = (&self.key, SEEN.lock()) {
            s.insert((k.clone(), REMEASURED));
        }
        self.credit = 0.0;
        // A probe (speculation off) backs off on a loss, resets on a win.
        if !self.on
            && let Some(c1) = self.c1
        {
            if secs > c1 * (kept + 1) as f64 {
                self.probe_every = (self.probe_every * 2).min(PROBE_EVERY * MAX_BACKOFF);
            } else {
                // It paid for itself: the next may follow at once.
                self.probe_every = PROBE_EVERY;
                self.since_probe = PROBE_EVERY;
            }
        }
        self.observe_kept(drafted, kept);
        // This pass emitted kept + 1 tokens in `secs`, plain would have cost
        // c1 per token. Drafting stops when it has lost more than it won: one
        // slow pass among good ones is the machine's doing, and learning
        // again what drafts are worth takes some 20 plain steps.
        if self.on
            && let Some(c1) = self.c1
        {
            let usual = self.rows_cost.get(rows).copied().flatten();
            // Every draft kept: slower than usual is the machine's doing, and
            // the measured cost follows if it lasts.
            let most = if kept == drafted { 1.0 } else { BLIP };
            let took = usual.map_or(secs, |c| secs.min(most * c));
            self.won = (self.won + c1 * (kept + 1) as f64 - took).min(self.domain.surplus_steps() * c1);
            if self.won < 0.0 {
                self.on = false;
                self.note("off, it lost", rows, kept, secs);
                self.since_probe = 0;
                // Re-learn from fresh probes before turning on again.
                self.samples = 0;
            }
        }
        if let Some(c1) = self.c1
            && rows > 1
        {
            let pr = (secs - c1) / (rows - 1) as f64;
            self.per_row = Some(self.per_row.map_or(pr, |p| p + EMA * (pr - p)));
        }
        // A shadowed window's probes are rare: each counts for half, so a cost
        // cached on a busy machine does not hold for long.
        let weight = if self.shadowed && !self.on { 0.5 } else { EMA };
        if let Some(c) = self.rows_cost.get_mut(rows) {
            *c = Some(blend(*c, secs, weight));
            self.measured[rows] = true;
        }
    }

    /// The drafter spent `secs` proposing `tokens` tokens whose summed
    /// confidence was `conf` (equal to `tokens` when it has none).
    pub fn observe_draft(&mut self, tokens: usize, conf: f64, secs: f64) {
        if tokens == 0 {
            return;
        }
        let per = secs / tokens as f64;
        self.draft_cost = Some(self.draft_cost.map_or(per, |c| c + EMA * (per - c)));
        let decay = 1.0 - EMA;
        self.conf = self.conf * decay + conf;
        self.conf_n = self.conf_n * decay + tokens as f64;
    }

    /// Confidence `q` (the drafter's own) mapped onto measured acceptance:
    /// scaled by measured acceptance over mean confidence, so a drafter
    /// that is over- or under-confident on this model is read at its real
    /// hit rate. Until it has drafted there is no scale, and the measured
    /// acceptance stands for it: taken as it is, a low `q` would keep the
    /// first draft, which measures the scale, from ever running.
    #[must_use]
    pub fn calibrated(&self, q: f64) -> f64 {
        if self.conf_n < 1.0 || self.conf <= 0.0 {
            return if self.samples > 0 { self.alpha() } else { q };
        }
        let scale = (self.alpha() / (self.conf / self.conf_n)).clamp(0.25, 4.0);
        (q * scale).min(1.0)
    }

    /// Is one more draft worth its cost? Drafting a token that every
    /// earlier draft must also be accepted for adds `chain` expected tokens
    /// (each worth a plain step, `c1`), and costs one more verify row over
    /// `rows` plus the drafter's own per-token time — the stop rule of "The
    /// Limits of Speculation" (ΔE\[cost\]/ΔE\[accepted\] against a plain
    /// step), on this device's measured costs. Up to `more` drafts can follow
    /// it, kept as often as drafts are, and any number of them may pay for it:
    /// the first extra row of a pass can cost most of a step and the rest
    /// little, and a rule that asks each row to pay for itself then never
    /// drafts at all. `true` while unmeasured.
    #[must_use]
    pub fn worth(&self, rows: usize, chain: f64, more: usize) -> bool {
        let (Some(c1), Some(a)) = (self.c1, self.cost(rows)) else { return true };
        let (mut tokens, mut p) = (0.0, chain);
        (1..=more + 1).any(|n| {
            tokens += p;
            p *= self.alpha();
            self.cost(rows + n).is_none_or(|c| tokens * c1 >= (c - a).max(0.0) + n as f64 * self.draft_cost.unwrap_or(0.0))
        })
    }

    /// Configure the workload [`DomainHint`] (e.g. [`DomainHint::Code`] for LFM2 code-domain tuning).
    #[must_use]
    pub fn with_domain(mut self, domain: DomainHint) -> Self {
        self.domain = domain;
        self
    }

    /// Update the workload [`DomainHint`] in place.
    pub fn set_domain(&mut self, domain: DomainHint) {
        self.domain = domain;
    }

    /// Current workload [`DomainHint`].
    #[must_use]
    pub fn domain(&self) -> DomainHint {
        self.domain
    }

    /// Measured verify pass cost for `rows` tokens expressed in units of single-token decode steps (`cost(rows) / c1`).
    #[must_use]
    pub fn verify_step_ratio(&self, rows: usize) -> Option<f64> {
        let c1 = self.c1.filter(|&c| c > 0.0)?;
        Some(self.cost(rows)? / c1)
    }

    /// Whether batched 3-token verification (`rows = 3`) meets the [`TARGET_VERIFY_3TOK_STEPS`] ($\le 1.3$ steps) target.
    #[must_use]
    pub fn verify_3tok_within_target(&self) -> Option<bool> {
        self.verify_step_ratio(3).map(|ratio| ratio <= TARGET_VERIFY_3TOK_STEPS)
    }

    /// Persist what was measured (best effort; Auto mode only), unless the
    /// machine was `busy` meanwhile. The caller knows that from a
    /// [`LoadWatch`]: a sample taken here ([`machine_busy`]) would hold up
    /// every finished answer for its 100 ms.
    pub fn save(&self, busy: bool) {
        if self.shadowed
            && let (Some(k), Ok(mut m)) = (&self.key, CREDIT.lock())
        {
            m.insert(k.clone(), self.credit);
        }
        if self.mode != Mode::Auto || !self.dirty || busy && !self.doubted {
            return;
        }
        if let (Some(k), Some(c1), Some(pr)) = (&self.key, self.c1, self.per_row) {
            let rows: Vec<String> = self.rows_cost[2..]
                .iter()
                .map(|c| c.unwrap_or(-1.0).to_string())
                .collect();
            crate::persist::write(
                k,
                &format!(
                    "{} {} {c1} {pr} {}",
                    self.accepted,
                    self.rejected,
                    rows.join(" ")
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn busy_between_counts_only_others_on_the_given_cpus() {
        let a = [(0, (0, 0)), (1, (0, 0)), (2, (0, 0))].into_iter().collect();
        let b = [(0, (90, 100)), (1, (30, 100)), (2, (100, 100))].into_iter().collect();
        // Own time (70) out, CPU 2 not ours: (120 - 70) / 200.
        assert_eq!(busy_between(&[0, 1], (&a, 10), (&b, 80)), Some(0.25));
        assert_eq!(busy_between(&[0, 1], (&a, 0), (&a, 0)), None);
    }

    #[test]
    fn prompt_lookup_copies_what_followed_the_latest_match() {
        let mut d = PromptLookup::default();
        // ... 5 6 7 8 ... 5 6 -> propose 7 8 9
        let h = [1, 5, 6, 7, 8, 9, 2, 3, 5, 6];
        assert_eq!(d.propose(&h, 3), vec![7, 8, 9]);
        assert_eq!(d.propose(&h, 1), vec![7]);
        // No repeated bigram: nothing.
        assert!(d.propose(&[1, 2, 3, 4], 4).is_empty());
        // The latest occurrence wins.
        let h = [5, 6, 1, 5, 6, 2, 5, 6];
        assert_eq!(d.propose(&h, 1), vec![2]);
    }

    #[test]
    fn prompt_lookup_prefers_the_longest_suffix_and_reports_agreement() {
        let mut d = PromptLookup::default();
        // "1 2 3" occurs twice followed by 4, once by 9 after a shorter "2 3".
        let h = [1, 2, 3, 4, 7, 2, 3, 9, 1, 2, 3, 4, 8, 1, 2, 3];
        let mut qs = Vec::new();
        let out = d.propose_gated(&h, 2, &mut |_, q| {
            qs.push(q);
            true
        });
        assert_eq!(out[0], 4, "the longest suffix's continuation");
        // Both "1 2 3" occurrences agree on 4: (2 + 1) / (2 + 2).
        assert!((qs[0] - 0.75).abs() < 1e-6, "{qs:?}");
        // The gate stops drafting.
        assert!(d.propose_gated(&h, 4, &mut |i, _| i < 1).len() == 1);
    }

    #[test]
    fn test_phase_waits_for_measurements_not_just_probe_attempts() {
        // Regression: the test phase was gated on probes < MIN_SAMPLES.
        // When PromptLookup produced empty drafts (context too short for
        // suffix matches), probes incremented but samples never did.
        // After 4 empty probe attempts the test phase closed with zero
        // measurements, permanently preventing Mode::Auto from turning on.
        let mut w = Window::new(Mode::Auto, None);

        // Burn 8 probes without any observe_verify calls.
        for _ in 0..8 {
            let _t = w.next(100);
        }
        // Without the fix, probes >= MIN_SAMPLES would close the test
        // phase here. With the fix, the test phase keeps running because
        // samples < MIN_SAMPLES.
        assert!(
            !w.tested,
            "test phase still open after 8 empty probes: samples={}",
            w.samples
        );
        assert_eq!(w.samples, 0, "no measurements yet");

        // Now feed MIN_SAMPLES real measurements.
        for _ in 0..MIN_SAMPLES {
            w.observe_plain(1, 0.010);
            w.observe_verify(3, 2, 2, 0.012);
        }
        assert!(
            w.samples >= MIN_SAMPLES,
            "accumulated samples: {}",
            w.samples
        );
        // The next next() call sees samples >= MIN_SAMPLES and ends the
        // test phase (tested = true). With no c1 measured on the plain
        // path (c1 from observe_plain is set), gain is computed.
        // c1 ~ 0.010, alpha ~ 0.5, gain(t) = (c1*rows / secs) - 1
        // gain(1) = (0.010*3/0.012) - 1 = 1.5
        // With gain >= MIN_GAIN, the window turns on.
        let next_w = w.next(100);
        assert!(
            next_w > 0,
            "auto turns on after real measurements: next={}",
            next_w
        );
        assert!(w.on, "window is on");
    }

    #[test]
    fn test_phase_with_mixed_empty_and_real_probes() {
        // Mixed scenario: some probes produce empty drafts (no verify),
        // some produce real verify calls. The test phase should only end
        // after MIN_SAMPLES verify calls have accumulated.
        let mut w = Window::new(Mode::Auto, None);

        // Interleave empty and real probes.
        for _ in 0..3 {
            let _t = w.next(100); // empty probe, no observe_verify
            w.observe_plain(1, 0.010);
            w.observe_verify(3, 2, 2, 0.012);
        }
        // After 3 real measurements, still in test phase (need MIN_SAMPLES).
        assert!(
            !w.tested && w.samples < MIN_SAMPLES,
            "still in test phase: samples={}",
            w.samples
        );
        // Add 1 more empty probe, then 1 more real one.
        let _t = w.next(100);
        w.observe_plain(1, 0.010);
        w.observe_verify(3, 2, 2, 0.012);

        // Now samples = 4 = MIN_SAMPLES. Next next() ends test phase.
        assert!(w.samples >= MIN_SAMPLES);
        let next_w = w.next(100);
        assert!(
            next_w > 0 || w.tested,
            "auto evaluated after mixed probes: next={} tested={}",
            next_w,
            w.tested
        );
    }

    /// A window whose costs are known: `rows` cost 1 + 0.2 a row over the
    /// first, in units of 10 ms.
    fn shadowed_window() -> Window {
        let mut w = Window::new(Mode::Auto, None);
        w.observe_plain(1, 0.010);
        w.observe_verify(2, 1, 0, 0.012);
        w.observe_verify(3, 2, 0, 0.014);
        w.observe_verify(5, 4, 0, 0.018);
        w.samples = 0;
        let w = w.shadowed();
        assert!(w.shadowed);
        w
    }

    /// Drafts that would be rejected cost no pass; drafts that would be kept
    /// turn speculation on, and the acceptance is what passes would measure.
    #[test]
    fn a_shadowed_window_learns_from_drafts_it_never_runs() {
        let wrong = |n: usize| vec![u32::MAX; n];
        let mut w = shadowed_window();
        let mut history = vec![0u32; 4];
        for i in 0..200u32 { // short of the first cost probe
            w.shadow(&history, wrong);
            assert_eq!(w.next(100), 0, "step {i}");
            w.observe_plain(1, 0.010);
            history.push(i);
        }
        assert!(w.alpha() < 0.01, "{}", w.alpha());
        let mut w = shadowed_window();
        let mut on = None;
        for i in 0..60u32 {
            // The next tokens are i, i + 1, ...
            w.shadow(&history, |n| (i..).take(n).collect());
            if w.next(100) > 0 {
                on = Some(i);
                break;
            }
            w.observe_plain(1, 0.010);
            history.push(i);
        }
        assert!(on.is_some_and(|i| i <= 5 * 4), "on after {on:?} tokens");
        // A draft half right: two kept, one rejection.
        let mut w = shadowed_window();
        let before = (w.accepted, w.rejected);
        w.shadow(&[7], |_| vec![1, 2, 9, 9]);
        w.shadow(&[7, 1, 2], |_| panic!("the first is not settled"));
        w.shadow(&[7, 1, 2, 3], |_| Vec::new());
        assert_eq!((w.accepted, w.rejected), (before.0 * 0.9 + 2.0, before.1 * 0.9 + 1.0));
    }

    /// The cost of a pass is still probed, for a hundredth of the time.
    #[test]
    fn a_shadowed_windows_probes_keep_to_their_share() {
        let mut w = shadowed_window();
        let (mut plain, mut lost, mut probes) = (0.0, 0.0, 0);
        for _ in 0..20_000 {
            let t = w.next(100);
            if t > 0 {
                let secs = 0.010 * (1.0 + 2.0 * t as f64);
                w.observe_verify(t + 1, t, 0, secs);
                lost += secs - 0.010;
                probes += 1;
            } else {
                w.observe_plain(1, 0.010);
                plain += 0.010;
            }
        }
        assert!(probes >= 5, "{probes} probes");
        assert!(lost < 0.02 * plain, "{lost} s lost in {plain}");
    }

    /// Both shapes' first passes compile for a second. The costs learnt, and
    /// saved, are those of the passes after them.
    #[test]
    fn a_first_pass_that_compiles_is_not_its_shapes_cost() {
        let key = "spec-first-pass".to_owned();
        let mut w = Window::new(Mode::Auto, Some(key.clone()));
        w.observe_plain(1, 1.0);
        assert_eq!(w.c1, None);
        w.observe_plain(1, 0.010);
        let mut compiled = std::collections::BTreeSet::new();
        let mut passes = 0;
        while w.samples < MIN_SAMPLES {
            let t = w.next(100);
            assert!(t > 0, "the start-up test probes until it has its samples");
            let secs = if compiled.insert(t) { 1.4 } else { 0.010 + 0.001 * t as f64 };
            w.observe_verify(t + 1, t, 0, secs);
            passes += 1;
        }
        assert_eq!(passes, MIN_SAMPLES + PROBE_WINDOWS.len());
        for t in PROBE_WINDOWS {
            assert!(w.rows_cost[t + 1].is_some_and(|c| c < 0.02), "{t}: {:?}", w.rows_cost);
        }
        w.save(false);
        let w = Window::new(Mode::Auto, Some(key));
        assert!(!w.doubted && w.shadowed().shadowed, "costs worth keeping");
    }

    /// The costs an RTX 4070 Ti SUPER was left with on 2026-12-24: no probe
    /// would have been worth taking for minutes of decoding.
    #[test]
    fn a_saved_cost_no_pass_can_have_is_measured_again_once() {
        let key = "spec-doubted".to_owned();
        let bad = "13.4 7.6 0.0169 0.205 1.436 -1 -1 0.314 -1 -1 -1 -1";
        crate::persist::write(&key, bad);
        let open = || Window::new(Mode::Auto, Some(key.clone())).shadowed();
        let mut w = open();
        assert!(w.doubted && !w.shadowed, "tested from the start");
        for _ in 0..2 {
            let t = w.next(100);
            assert!(t > 0);
            w.observe_verify(t + 1, t, t, 0.018);
        }
        assert!(w.cost(2).is_some_and(|c| c < 0.02), "{:?}", w.rows_cost);
        // On a busy machine too: any real pass is nearer than a compile.
        w.save(true);
        let w = open();
        assert!(!w.doubted && w.shadowed);
        // A shape that does cost this much is not tested in every request.
        crate::persist::write(&key, bad);
        let w = open();
        assert!(!w.doubted && w.shadowed);
    }

    /// Decodes `text` as the driver does, with passes over `cost` ms by rows
    /// that take `slow(step)` times as long: (tokens drafted, seconds, what
    /// plain steps would have taken meanwhile).
    fn decode(w: &mut Window, text: &[u32], cost: &[f64], mut slow: impl FnMut() -> f64) -> (usize, f64, f64) {
        let (mut at, mut drafted, mut took, mut plain) = (8, 0, 0.0, 0.0);
        let mut d = PromptLookup::default();
        while at < text.len() {
            let h = &text[..at];
            w.shadow(h, |n| d.propose(h, n));
            let t = w.next(text.len() - at);
            let gated = w.is_on();
            let (mut chain, mut conf) = (1.0, 0.0);
            let draft = d.propose_gated(h, t, &mut |i, q| {
                let c = chain * w.calibrated(f64::from(q));
                if gated && !w.worth(1 + i, c, t - i - 1) {
                    return false;
                }
                chain = c;
                conf += f64::from(q);
                true
            });
            w.observe_draft(draft.len(), conf, 0.0);
            let by = slow() * 1e-3;
            let secs = cost[draft.len()] * by;
            took += secs;
            if draft.is_empty() {
                w.observe_plain(1, secs);
                plain += secs;
                at += 1;
                continue;
            }
            let kept = draft.iter().zip(&text[at..]).take_while(|(a, b)| a == b).count();
            w.observe_verify(1 + draft.len(), draft.len(), kept, secs);
            drafted += draft.len();
            plain += cost[0] * by * (kept + 1) as f64;
            at += kept + 1;
        }
        (drafted, took, plain)
    }

    /// Measured ms by rows of a 1.2B model on eight host threads, and what a
    /// busy hour left on record for it (its second request drafted nothing).
    const COSTS: [f64; 9] = [16.0, 19.8, 23.0, 28.9, 34.8, 42.0, 49.3, 56.6, 63.8];
    const BUSY: [f64; 9] = [33.4, 64.0, 76.5, -1.0, 94.9, -1.0, 127.0, -1.0, 161.8];
    /// The same, its single steps timed at the worst moment.
    const MIXED: [f64; 9] = [78.1, 62.5, 89.1, 118.2, 147.2, 176.1, 205.0, 229.2, 268.2];

    /// Each a process of its own: a key of its own holding `saved`.
    fn opened(name: &str, seed: u64, saved: &[f64; 9]) -> Window {
        let key = format!("test-steady-{name}-{seed}-{}", std::process::id());
        let ms: Vec<String> = saved.iter().map(|c| if *c < 0.0 { "-1".into() } else { (c * 1e-3).to_string() }).collect();
        crate::persist::write(&key, &format!("60 0.2 {} 0.006 {}", ms[0], ms[1..].join(" ")));
        let w = Window::new(Mode::Auto, Some(key.clone())).shadowed();
        crate::persist::remove(&key);
        w
    }

    /// One pass in eight takes up to eight times as long.
    fn blips(seed: u64) -> impl FnMut() -> f64 {
        let mut r = crate::decode::Pcg32::new(seed);
        move || {
            let x = r.next_u32();
            if x % 8 == 0 { f64::from(2 + (x >> 8) % 7) } else { 1.0 }
        }
    }

    #[test]
    fn a_text_that_repeats_is_drafted_in_every_process() {
        let text: Vec<u32> = (0..137).map(|i| i % 13).collect();
        for (name, saved) in [("quiet", &COSTS), ("busy", &BUSY), ("mixed", &MIXED)] {
            for seed in 0..40 {
                let mut w = opened(name, seed, saved);
                let (drafted, took, plain) = decode(&mut w, &text, &COSTS, blips(seed));
                assert!(drafted >= 60, "{name} {seed}: drafted {drafted}, {took:.2} s against {plain:.2} s");
            }
        }
    }

    #[test]
    fn a_text_that_does_not_repeat_loses_next_to_nothing() {
        for (name, saved) in [("quiet-no", &COSTS), ("busy-no", &BUSY), ("mixed-no", &MIXED)] {
            let (mut took, mut plain) = (0.0, 0.0);
            for seed in 0..40 {
                // Few words: pairs of them recur all the time, what follows does not.
                let mut r = crate::decode::Pcg32::new(1000 + seed);
                let text: Vec<u32> = (0..137).map(|_| r.next_u32() % 12).collect();
                let (_, t, p) = decode(&mut opened(name, seed, saved), &text, &COSTS, blips(seed));
                took += t;
                plain += p;
            }
            assert!(took <= 1.02 * plain, "{name}: {took:.2} s against {plain:.2} s");
        }
    }

    /// Asking a watch takes no sample of its own, however short the work was.
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    #[test]
    fn a_load_watch_does_not_wait() {
        let t = std::time::Instant::now();
        assert!(LoadWatch::start().busy(), "too short to tell");
        assert!(t.elapsed() < std::time::Duration::from_millis(80), "{:?}", t.elapsed());
    }

    #[test]
    fn probes_back_off_while_they_lose() {
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..8 {
            w.observe_plain(1, 0.010);
            w.observe_verify(3, 2, 0, 0.030);
        }
        assert_eq!(
            w.probe_every,
            PROBE_EVERY * MAX_BACKOFF,
            "doubled per losing probe, capped"
        );
        w.observe_verify(3, 2, 2, 0.012);
        assert_eq!(w.probe_every, PROBE_EVERY, "a winning probe resets");
    }

    #[test]
    fn the_early_stop_weighs_the_chain_against_a_row() {
        let mut w = Window::new(Mode::Auto, None);
        w.observe_plain(1, 0.010);
        w.observe_verify(2, 1, 1, 0.015);
        w.observe_verify(3, 2, 2, 0.020);
        // One more row costs 5 ms: worth it at a 60% chain, not at 40%.
        assert!(w.worth(2, 0.6, 0));
        assert!(!w.worth(2, 0.4, 0));
        // A drafter's own per-token cost counts too.
        w.observe_draft(1, 1.0, 0.004);
        assert!(!w.worth(2, 0.6, 0));
    }

    #[test]
    fn vocab_rank_fills_by_id_after_the_counts() {
        let r = vocab_rank("test-none", 100, 5);
        assert_eq!(
            r,
            vec![0, 1, 2, 3, 4],
            "no counts: lowest ids (BPE merge order)"
        );
    }

    #[test]
    fn the_window_turns_off_when_drafts_are_rejected_and_on_when_they_pay() {
        let mut w = Window::new(Mode::Auto, None);
        // Test phase: probe windows until MIN_SAMPLES measurements arrive.
        let test: Vec<usize> = (0..MIN_SAMPLES).map(|_| w.next(100)).collect();
        assert!(
            test.iter().all(|&t| (1..=4).contains(&t)),
            "unmeasured: a test phase of probes {test:?}"
        );
        // Without any observe_verify calls, samples=0, so the test phase
        // keeps running (the 5th call is still a probe). This is correct:
        // probes that produce empty drafts (early PromptLookup) must not
        // burn through the test phase without measurements.
        let extra: Vec<usize> = (0..4).map(|_| w.next(100)).collect();
        assert!(
            extra.iter().all(|&t| (1..=4).contains(&t)),
            "still in test phase until samples accumulate: {extra:?}"
        );
        // After MIN_SAMPLES verify calls, the test phase ends (tested
        // is set lazily on the next next() call when samples >= MIN_SAMPLES).
        for _ in 0..4 {
            w.observe_plain(1, 0.010);
            w.observe_verify(3, 2, 2, 0.012);
        }
        assert!(w.samples >= MIN_SAMPLES);
        // The next next() call transitions from test phase to periodic probes.
        // With cheap rows and full acceptance, gain >= MIN_GAIN -> auto turns on.
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 4, 0.011);
        }
        assert!(
            w.next(100) >= 4,
            "cheap rows + full acceptance: {}",
            w.next(100)
        );
        assert_eq!(w.next(2), 2, "never past the budget");
        // Rows cost as much as tokens (compute bound) and nothing is
        // accepted: off.
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 0, 0.050);
        }
        let ts: Vec<usize> = (0..w.probe_every).map(|_| w.next(100)).collect();
        assert_eq!(
            ts.iter().filter(|&&t| t > 0).count(),
            1,
            "off, one probe per (backed-off) interval: {ts:?}"
        );
        assert!(
            ts.iter().all(|&t| t <= 1),
            "the first probe is one draft: {ts:?}"
        );
        // On, then one losing pass: off at once.
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 4, 0.011);
        }
        assert!(w.next(100) > 0);
        w.observe_verify(5, 4, 0, 0.050);
        assert_eq!(w.next(100), 0, "the first measured loss turns it off");
        // A step-shaped cost (the first extra row costs most of a step, the
        // rest little): measured per shape, wide windows win where a line
        // through the first extra row would say off.
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(2, 1, 1, 0.019);
            w.observe_verify(5, 4, 4, 0.020);
        }
        assert!(w.score().is_some_and(|s| s > 2.0), "score {:?}", w.score());
        assert!(
            w.next(100) >= 4,
            "wide window at a step-shaped cost: {}",
            w.next(100)
        );
    }

    #[test]
    fn a_cached_measurement_seeds_the_prior_but_is_not_a_verdict() {
        // Poisoned-cache regression: numbers persisted by an earlier run under
        // different conditions (a loaded tuning sweep, another timing context)
        // used to decide the window outright — `samples` was forced to
        // MIN_SAMPLES, which skipped the test phase and held auto off forever
        // when the stale costs said "no gain". They now only seed cost()/
        // gain(); this session's first steps re-measure and the verdict is
        // this session's own.
        let key = format!("spectest-prior-{}", std::process::id());
        // A tuning run's numbers: wide rows look expensive, so every cached
        // gain is below MIN_GAIN — the exact shape that pinned auto off.
        crate::persist::write(&key, "6.1 0.9 0.043 0.065 0.125 0.202 -1 -1 -1 -1 -1 -1");
        let mut w = Window::new(Mode::Auto, Some(key.clone()));
        assert_eq!(w.c1, Some(0.043), "the cached costs still seed cost()");
        assert!(
            (w.alpha() - 0.87).abs() < 0.01,
            "and the cached acceptance: {}",
            w.alpha()
        );
        assert!(w.samples < MIN_SAMPLES, "but they are not a verdict");
        // The test phase runs from step one: the first probe drafts one token.
        assert_eq!(w.next(100), 1);
        // Fresh measurements that pay replace the stale prior: with cheap rows
        // and full acceptance the window turns on inside this session.
        for _ in 0..40 {
            w.observe_plain(1, 0.010);
            w.observe_verify(3, 2, 2, 0.012);
        }
        let t = w.next(100);
        assert!(
            w.is_on(),
            "re-measured wins turn auto on despite the stale prior"
        );
        assert!(t > 0, "and it drafts: {t}");
        let _ = std::fs::remove_file(crate::persist::dir().join(&key));
    }
}

/// Is the machine too busy for a timing to mean anything? True when other
/// work keeps the CPUs this process may run on more than 90% busy.
/// Timed choices made then are used but not cached, so a later quiet run
/// decides again.
#[must_use]
pub fn machine_busy() -> bool {
    others_busy().is_some_and(|f| f > 0.9)
}

/// [`machine_busy`] over a stretch of work rather than a sample of its own:
/// two readings of the counters, no sleep.
pub struct LoadWatch {
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    start: (std::time::Instant, std::collections::HashMap<usize, (u64, u64)>, u64),
}

impl LoadWatch {
    #[must_use]
    pub fn start() -> Self {
        Self {
            #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
            start: (std::time::Instant::now(), cpu_jiffies(), self_jiffies()),
        }
    }

    /// Did other work keep these CPUs busy since the start? Also `true` for
    /// a stretch shorter than the counters resolve: nothing timed in it is
    /// worth keeping.
    #[must_use]
    pub fn busy(&self) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            self.start.0.elapsed() < std::time::Duration::from_millis(100) || self.share().is_some_and(|f| f > 0.9)
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
        {
            false
        }
    }

    /// The share of these CPUs other work took since the start; `None` where
    /// it cannot be read.
    #[must_use]
    pub fn share(&self) -> Option<f64> {
        #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
        {
            let (_, cpus, own) = &self.start;
            busy_between(&allowed_cpus(), (cpus, *own), (&cpu_jiffies(), self_jiffies()))
        }
        #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
        {
            None
        }
    }
}

/// Has other work kept over half of this process's CPUs busy lately (the
/// load at which auto calls a timing skewed)? For callers on a hot path:
/// never sleeps, it compares `/proc/stat` with the reading of at least half
/// a second ago and answers from the last comparison in between. `false`
/// until there is one, and where the counters cannot be read.
#[must_use]
pub fn loaded_now() -> bool {
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        type Reading = (Instant, std::collections::HashMap<usize, (u64, u64)>, u64);
        static LAST: std::sync::Mutex<Option<Reading>> = std::sync::Mutex::new(None);
        static LOADED: AtomicBool = AtomicBool::new(false);
        /// Between readings: about 0.2 ms of work each.
        const EVERY: Duration = Duration::from_millis(500);
        /// An older reading spans idle time between requests: start over.
        const STALE: Duration = Duration::from_secs(3);
        // A caller that finds another one reading uses the last answer.
        if let Ok(mut last) = LAST.try_lock() {
            let age = last.as_ref().map(|l| l.0.elapsed());
            if age.is_none_or(|a| a >= EVERY) {
                let new = (Instant::now(), cpu_jiffies(), self_jiffies());
                let busy = last
                    .as_ref()
                    .filter(|_| age.is_some_and(|a| a < STALE))
                    .and_then(|old| busy_between(&allowed_cpus(), (&old.1, old.2), (&new.1, new.2)));
                LOADED.store(busy.is_some_and(|f| f > 0.5), Ordering::Relaxed);
                *last = Some(new);
            }
        }
        LOADED.load(Ordering::Relaxed)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        false
    }
}

/// Fraction of `cpus` other processes kept busy between two readings of
/// ([`cpu_jiffies`], [`self_jiffies`]); `None` when no time passed.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn busy_between(
    cpus: &[usize],
    (a, sa): (&std::collections::HashMap<usize, (u64, u64)>, u64),
    (b, sb): (&std::collections::HashMap<usize, (u64, u64)>, u64),
) -> Option<f64> {
    let (mut busy, mut total) = (0u64, 0u64);
    for c in cpus {
        if let (Some(x), Some(y)) = (a.get(c), b.get(c)) {
            busy += y.0.saturating_sub(x.0);
            total += y.1.saturating_sub(x.1);
        }
    }
    let busy = busy.saturating_sub(sb.saturating_sub(sa));
    (total > 0).then(|| (busy as f64 / total as f64).clamp(0.0, 1.0))
}

/// The CPUs this process may run on (its `sched_getaffinity` mask).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn allowed_cpus() -> Vec<usize> {
    // SAFETY: a zeroed cpu_set_t is valid; the syscall writes at most its size.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

/// (busy, total) jiffies per CPU from `/proc/stat`.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn cpu_jiffies() -> std::collections::HashMap<usize, (u64, u64)> {
    let s = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    s.lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let cpu: usize = it.next()?.strip_prefix("cpu")?.parse().ok()?;
            let v: Vec<u64> = it.filter_map(|x| x.parse().ok()).collect();
            let total: u64 = v.iter().take(8).sum();
            // idle + iowait are not busy.
            let idle = v.get(3).copied().unwrap_or(0) + v.get(4).copied().unwrap_or(0);
            Some((cpu, (total - idle, total)))
        })
        .collect()
}

/// This process's own CPU time in jiffies (utime + stime).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn self_jiffies() -> u64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = s.rsplit_once(')')?.1;
            let f: Vec<&str> = rest.split_whitespace().collect();
            // Fields 14 and 15 of stat(5); `rest` starts at field 3.
            Some(f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?)
        })
        .unwrap_or(0)
}

/// Apple systems count all CPUs together and pin no process: one "CPU".
#[cfg(target_vendor = "apple")]
fn allowed_cpus() -> Vec<usize> {
    vec![0]
}

#[cfg(target_vendor = "apple")]
fn cpu_jiffies() -> std::collections::HashMap<usize, (u64, u64)> {
    crate::apple::cpu_ticks().map(|t| (0, t)).into_iter().collect()
}

#[cfg(target_vendor = "apple")]
fn self_jiffies() -> u64 {
    crate::apple::own_ticks()
}

/// Fraction (0..=1) of the CPUs this process may run on that other work
/// kept busy over a short sample — measured on exactly those cores (its
/// affinity mask, per-CPU `/proc/stat`), not the whole machine's load
/// average, and with this process's own CPU time taken out, so a run
/// pinned to an isolated set of cores is not called busy by work on the
/// others, nor by its own threads. `None` where it cannot be read.
#[must_use]
pub fn others_busy() -> Option<f64> {
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    {
        let cpus = allowed_cpus();
        if cpus.is_empty() {
            return None;
        }
        let (a, sa) = (cpu_jiffies(), self_jiffies());
        std::thread::sleep(std::time::Duration::from_millis(100));
        let (b, sb) = (cpu_jiffies(), self_jiffies());
        busy_between(&cpus, (&a, sa), (&b, sb))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        None
    }
}

/// Draft-vocabulary sizes a drafter's own head is also offered at
/// (FR-Spec, VocabTrim): the head over only the most frequent tokens is a
/// fraction of the full head's bytes per drafted token, and verification
/// still reads the full vocabulary, so it is lossless; each size is its own
/// arm of the online race (a model whose vocabulary is under twice a size
/// does not get it).
pub const TRIM_SIZES: [usize; 2] = [32768, 16384];

/// Tokens kept in a model's persisted frequency list.
const VOCAB_KEEP: usize = 65536;

fn vocab_key(tag: &str, vocab: usize) -> String {
    format!(
        "specvocab-{}-{vocab}",
        tag.replace(|c: char| !c.is_ascii_alphanumeric(), "")
    )
}

fn vocab_counts(tag: &str, vocab: usize) -> Vec<(u32, f64)> {
    crate::persist::read(&vocab_key(tag, vocab))
        .map(|v| {
            v.lines()
                .filter_map(|l| {
                    let (a, b) = l.split_once(' ')?;
                    Some((a.parse().ok()?, b.parse().ok()?))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The `n` token ids a trimmed draft head covers, ascending: the model's
/// most frequent tokens as counted over every text it has read and written
/// on this machine ([`record_vocab`]), the rest filled by id — a BPE
/// tokenizer numbers its merges in the order it learned them, most
/// frequent first, so low ids are the frequency prior before any counts.
#[must_use]
pub fn vocab_rank(tag: &str, vocab: usize, n: usize) -> Vec<u32> {
    let n = n.min(vocab);
    let mut counts = vocab_counts(tag, vocab);
    counts.retain(|&(t, _)| (t as usize) < vocab);
    counts.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut seen = vec![false; vocab];
    let mut out: Vec<u32> = Vec::with_capacity(n);
    for (t, _) in counts.into_iter().take(n) {
        seen[t as usize] = true;
        out.push(t);
    }
    let mut id = 0u32;
    while out.len() < n {
        if !seen[id as usize] {
            out.push(id);
        }
        id += 1;
    }
    out.sort_unstable();
    out
}

/// Count `tokens` (a prompt and its generation) into the model's
/// persisted frequency list — the calibration text [`vocab_rank`] ranks by,
/// the model's own inputs and outputs (`VocabTrim`'s best source).
pub fn record_vocab(tag: &str, vocab: usize, tokens: &[u32]) {
    if tokens.len() < 16 {
        return;
    }
    let mut map: std::collections::HashMap<u32, f64> =
        vocab_counts(tag, vocab).into_iter().collect();
    for &t in tokens {
        if (t as usize) < vocab {
            *map.entry(t).or_default() += 1.0;
        }
    }
    let mut v: Vec<(u32, f64)> = map.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(VOCAB_KEEP);
    // Old text fades: halve once the total passes ten million.
    let total: f64 = v.iter().map(|x| x.1).sum();
    let f = if total > 1e7 { 0.5 } else { 1.0 };
    let body: String = v.iter().map(|(t, c)| format!("{t} {}\n", c * f)).collect();
    crate::persist::write(&vocab_key(tag, vocab), &body);
}

// Thread-local override of the lazy-head choice (for `tune_lazy_head`).
thread_local! {
    static LAZY_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    static FIXED_ARM: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Benches: in [`Mode::Fixed`], draft on this thread with the driver's arm
/// `arm` (the MTP drafter's variants first, prompt lookup last;
/// `usize::MAX` is prompt lookup) and force the lazy head on or off
/// (`None`: the defaults — the MTP drafter's full head, the cached lazy
/// pick).
pub fn set_bench(arm: Option<usize>, lazy: Option<bool>) {
    FIXED_ARM.with(|c| c.set(arm));
    LAZY_OVERRIDE.with(|c| c.set(lazy));
}

/// The arm [`set_bench`] fixed on this thread.
#[must_use]
pub fn bench_arm() -> Option<usize> {
    FIXED_ARM.with(std::cell::Cell::get)
}

/// The lazy-head override [`tune_lazy_head`] sets while it races.
#[must_use]
pub fn lazy_head_override() -> Option<bool> {
    LAZY_OVERRIDE.with(std::cell::Cell::get)
}

fn lazy_key(spec_key: &str) -> String {
    format!("{spec_key}-lazyhead")
}

/// Whether the verify pass runs the output layer lazily for this model
/// on this machine ([`tune_lazy_head`]'s cached pick; off when none).
#[must_use]
pub fn lazy_head_pick(spec_key: &str) -> bool {
    if let Some(v) = LAZY_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    crate::persist::read(&lazy_key(spec_key)).is_some_and(|v| v.split_whitespace().next() == Some("1"))
}

/// Auto's choice of the lazy verify head (Lever): the verify pass stops
/// at the head's input, the output layer runs on the first draft's row
/// alone, and only when that draft is kept on the remaining rows — a
/// rejected first draft (the commonest rejection) pays one head row
/// instead of every row. Exact (greedy picks are the same argmaxes), so
/// the judge is that the tokens equal the eager run's; it is kept only
/// where it measures faster than the eager head (raced interleaved, best
/// of three each, on a fixed two-token window), and cached per model ×
/// machine. Only for models that expose the head's input
/// ([`crate::models::CausalLm::forward_rows_hidden`]).
///
/// # Errors
/// A generation fails.
pub fn tune_lazy_head<M: crate::models::CausalLm + ?Sized>(
    m: &M,
    prompt: &[u32],
    device: &burn::tensor::Device,
) -> Result<bool, String> {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(false);
    }
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    let mut cache = m.new_cache();
    if m.forward_rows_hidden(&prompt[..1], 0, &mut cache, device)
        .is_none()
    {
        return Ok(false);
    }
    let mut cache = m.new_cache();
    let vocab = m.forward(&prompt[..1], 0, &mut cache, device).dims()[1];
    let key = lazy_key(&crate::decode::spec_key(m, vocab, device));
    if let Some(v) = crate::persist::read(&key)
        && crate::auto::settled(v.trim().ends_with("busy"))
    {
        return Ok(v.split_whitespace().next() == Some("1"));
    }
    if crate::auto::defer_at_load() {
        return Ok(false);
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|e| e.to_string())?;
    let opts = crate::decode::SamplerOptions::greedy();
    // Also when a run is stopped: this thread goes on to serve.
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            LAZY_OVERRIDE.with(|c| c.set(None));
        }
    }
    let run = |lazy: bool| -> Result<(f64, Vec<u32>), String> {
        LAZY_OVERRIDE.with(|c| c.set(Some(lazy)));
        let _restore = Restore;
        let t = std::time::Instant::now();
        let g = rt.block_on(crate::decode::speculative_loop_with(
            m,
            prompt,
            ACCEPT_TUNE_TOKENS,
            &opts,
            device,
            |_| std::ops::ControlFlow::Continue(()),
            Mode::Fixed(2),
            Some(0),
        ));
        let g = g?;
        Ok((g.ids.len().max(1) as f64 / t.elapsed().as_secs_f64(), g.ids))
    };
    let _ = run(false)?; // warm
    let (mut te, mut tl) = (0f64, 0f64);
    let mut same = true;
    let mut load = crate::auto::Load::watch();
    for _ in 0..3 {
        let (a, ia) = run(false)?;
        let (b, ib) = run(true)?;
        te = te.max(a);
        tl = tl.max(b);
        same &= ia == ib;
        load.look();
    }
    let on = same && crate::auto::take_faster(tl / te - 1.0, None, 0.0);
    if trace {
        eprintln!(
            "mummu::auto: spec lazy head: {tl:.2} tok/s vs eager {te:.2} (same tokens: {same}) -> {}",
            if on { "on" } else { "off" }
        );
    }
    crate::persist::write(&key, &format!("{}{}", u8::from(on), load.mark()));
    Ok(on)
}

/// Lossy speculative acceptance settings (setting 0 exact): a draft is
/// kept while it is the plain pick or its probability is at least this
/// share of the plain pick's ([`crate::decode::Picker::accept`]).
pub const ACCEPT_STEPS: [f32; 5] = [1.0, 0.9, 0.7, 0.5, 0.3];

/// Tokens each acceptance setting is raced over.
const ACCEPT_TUNE_TOKENS: usize = 48;

fn accept_key(spec_key: &str) -> String {
    format!("{spec_key}-accept")
}

/// Acceptance as tuned for one set of weights: `<setting> <loss>` under a
/// key of its own, the loss also in the weights' [`Ledger`]. The decode
/// driver knows its model only by shape and reads [`accept_pick`], which
/// the last weights of that shape to be tuned or loaded set.
struct Acceptance {
    ledger: Ledger,
    drivers: String,
    key: String,
}

impl Acceptance {
    fn new(id: &str, spec_key: &str, device: &burn::tensor::Device) -> Self {
        let drivers = accept_key(spec_key);
        Self { ledger: Ledger::of(id, device), key: format!("{drivers}-{id}"), drivers }
    }

    /// The saved setting in effect, if it is [`crate::auto::settled`] and
    /// its loss fits beside the model's other choices. One saved without a loss (before there was a ledger,
    /// or for other weights of this shape) is measured by `loss_of` first.
    /// One that does not fit is taken out of use.
    fn saved(&self, loss_of: impl FnOnce(usize) -> Result<f64, String>) -> Result<Option<usize>, String> {
        let own = crate::persist::read(&self.key).and_then(|v| {
            let mut it = v.split_whitespace();
            let (s, l) = (it.next()?, it.next()?);
            Some((s.parse::<usize>().ok()?.min(ACCEPT_STEPS.len() - 1), l.parse::<f64>().ok()?, it.next().is_some()))
        });
        let busy = own.is_some_and(|o| o.2);
        if !crate::auto::settled(busy) {
            return Ok(None);
        }
        let (s, loss) = match own.map(|(s, l, _)| (s, l)) {
            Some(own) => own,
            None => {
                let shared = crate::persist::read(&self.drivers).and_then(|v| v.trim().parse::<usize>().ok());
                let Some(s) = shared.map(|s| s.min(ACCEPT_STEPS.len() - 1)) else {
                    self.ledger.debit(ACCEPTANCE, 0.0);
                    return Ok(None);
                };
                // Measuring it is a run of the model: not at a load somebody
                // waits for.
                (s, if s == 0 { 0.0 } else if crate::auto::defer_at_load() { return Ok(None) } else { loss_of(s)? })
            }
        };
        if self.ledger.still_fits(ACCEPTANCE, loss) {
            self.keep(s, loss, if busy { " busy" } else { "" });
            return Ok(Some(s));
        }
        crate::persist::remove(&self.key);
        crate::persist::remove(&self.drivers);
        self.ledger.debit(ACCEPTANCE, 0.0);
        Ok(None)
    }

    /// Put setting `s`, measured to lose `loss`, in effect; `mark`: see
    /// [`crate::auto::Load::mark`].
    fn keep(&self, s: usize, loss: f64, mark: &str) {
        crate::persist::write(&self.key, &format!("{s} {loss}{mark}"));
        crate::persist::write(&self.drivers, &s.to_string());
        self.ledger.debit(ACCEPTANCE, loss);
    }

    /// The setting to take and its loss. `run` gives tokens/s and loss of a
    /// setting; mildest first, up to the first that loses more than the
    /// model's other choices leave, each raced against the current pick.
    fn race(&self, mut run: impl FnMut(usize) -> Result<(f64, f64), String>) -> Result<(usize, f64), String> {
        let left = self.ledger.left(ACCEPTANCE);
        let mut cur = (0, 0.0);
        for s in 1..ACCEPT_STEPS.len() {
            // Interleaved, best of two each: other load only ever slows a run.
            let (mut ts, mut tc, mut loss) = (0f64, 0f64, 0f64);
            for _ in 0..2 {
                let (r, l) = run(s)?;
                ts = ts.max(r);
                loss = loss.max(l);
                tc = tc.max(run(cur.0)?.0);
            }
            if crate::auto::trace_on() {
                eprintln!(
                    "mummu::auto: spec-accept {}: {ts:.2} tok/s vs {} {tc:.2}, loses {:.3}% of {:.3}% left",
                    ACCEPT_STEPS[s],
                    ACCEPT_STEPS[cur.0],
                    loss * 100.0,
                    left * 100.0
                );
            }
            if !crate::ledger::fits(loss, left) {
                break;
            }
            if crate::auto::take_faster(ts / tc - 1.0, Some(loss - cur.1), 0.0) {
                cur = (s, loss);
            }
        }
        Ok(cur)
    }
}

/// The acceptance setting [`tune_acceptance`] cached under the model's
/// spec key (0, exact, when none).
#[must_use]
pub fn accept_pick(spec_key: &str) -> usize {
    crate::persist::read(&accept_key(spec_key))
        .and_then(|v| v.trim().parse().ok())
        .map_or(0, |s: usize| s.min(ACCEPT_STEPS.len() - 1))
}

/// Auto's choice of lossy acceptance for `m` (the weights `id`) on this
/// machine — speculation must be as good or better than plain decoding, not
/// identical. Each setting (mildest first) generates greedily from `prompt`
/// with a fixed two-token window, raced against the current pick. What it
/// loses is the log-probability given up per generated token
/// (`ln p(pick) − ln p(kept draft)`, 0 for exact) as a rise in perplexity,
/// and has to fit in what the model's other choices leave of the quality
/// budget ([`crate::ledger`]). The pick is cached (read by
/// [`crate::decode::speculative_loop`] in [`Mode::Auto`]);
/// `MUMMU_AUTO=off` keeps exact.
///
/// # Errors
/// A generation fails.
pub fn tune_acceptance<M: crate::models::CausalLm + ?Sized>(
    m: &M,
    id: &str,
    prompt: &[u32],
    device: &burn::tensor::Device,
) -> Result<usize, String> {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(0);
    }
    let mut cache = m.new_cache();
    let vocab = m.forward(&prompt[..1], 0, &mut cache, device).dims()[1];
    let accept = Acceptance::new(id, &crate::decode::spec_key(m, vocab, device), device);
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|e| e.to_string())?;
    let opts = crate::decode::SamplerOptions::greedy();
    let run = |s: usize| -> Result<(f64, f64), String> {
        let _ = crate::decode::take_spec_regret();
        let t = std::time::Instant::now();
        let g = rt.block_on(crate::decode::speculative_loop_with(
            m,
            prompt,
            ACCEPT_TUNE_TOKENS,
            &opts,
            device,
            |_| std::ops::ControlFlow::Continue(()),
            Mode::Fixed(2),
            Some(s),
        ))?;
        let n = g.ids.len().max(1) as f64;
        Ok((n / t.elapsed().as_secs_f64(), (crate::decode::take_spec_regret() / n).exp_m1()))
    };
    if let Some(s) = accept.saved(|s| Ok(run(s)?.1))? {
        return Ok(s);
    }
    if crate::auto::defer_at_load() {
        return Ok(0);
    }
    let _ = run(0)?; // warm
    let load = std::cell::RefCell::new(crate::auto::Load::watch());
    let (s, loss) = accept.race(|s| {
        let r = run(s);
        load.borrow_mut().look();
        r
    })?;
    if crate::auto::trace_on() {
        eprintln!("mummu::auto: spec-accept -> {}", ACCEPT_STEPS[s]);
    }
    accept.keep(s, loss, load.borrow().mark());
    Ok(s)
}

#[cfg(test)]
mod acceptance_tests {
    use super::*;
    use crate::ledger::KNOBS;

    fn accept(name: &str) -> Acceptance {
        Acceptance::new(name, &format!("specdec-{name}"), &crate::backend::cpu_device())
    }

    /// Each setting 20% faster than the last and losing 1% more.
    fn run(s: usize) -> Result<(f64, f64), String> {
        Ok((1.2f64.powi(i32::try_from(s).unwrap()), 0.01 * s as f64))
    }

    #[test]
    fn acceptance_gets_what_the_other_choices_leave() {
        let a = accept("accept-left");
        assert_eq!(a.race(run).unwrap().0, 3, "the whole budget");
        a.ledger.debit(KNOBS, 0.015);
        assert_eq!(a.race(run).unwrap().0, 1);
        a.ledger.debit(KNOBS, 0.03);
        assert_eq!(a.race(run).unwrap().0, 0);
        // 2% faster and nothing lost: taken, like any other arm.
        assert_eq!(a.race(|s| Ok((if s == 1 { 1.02 } else { 1.0 }, 0.0))).unwrap().0, 1);
    }

    #[test]
    fn a_saved_setting_that_no_longer_fits_is_not_kept() {
        let measured = |_| -> Result<f64, String> { panic!("its loss is on record") };
        let a = accept("accept-saved");
        a.keep(2, 0.02, "");
        // Another process: only what is on disk.
        let a = accept("accept-saved");
        assert_eq!(a.saved(measured).unwrap(), Some(2));
        assert_eq!((a.ledger.entries()[ACCEPTANCE], accept_pick("specdec-accept-saved")), (0.02, 2));
        a.ledger.debit(KNOBS, 0.02);
        assert_eq!(a.saved(measured).unwrap(), None);
        assert_eq!(accept_pick("specdec-accept-saved"), 0, "exact until it is raced again");
        assert!(!a.ledger.entries().contains_key(ACCEPTANCE));
    }

    /// A pick another set of weights of the same shape made, or one from
    /// before losses were recorded.
    #[test]
    fn a_setting_without_a_loss_is_measured_on_these_weights() {
        let a = accept("accept-old");
        for (loss, kept) in [(0.01, Some(3)), (0.04, None)] {
            crate::persist::remove(&a.key);
            crate::persist::write(&a.drivers, "3");
            assert_eq!(a.saved(|s| { assert_eq!(s, 3); Ok(loss) }).unwrap(), kept);
            assert_eq!(accept_pick("specdec-accept-old"), kept.unwrap_or(0));
        }
    }
}

#[cfg(all(test, any(target_os = "linux", target_vendor = "apple")))]
mod busy_tests {
    #[test]
    fn others_busy_reads_own_cores() {
        let f = super::others_busy().expect("readable here");
        assert!((0.0..=1.0).contains(&f), "{f}");
    }
}

// ============================================================================
// Phase 6: Universal Self-Drafting via H, Draft-Row Tuning, & Online Bandit
// ============================================================================

/// Verify-row counts tuned for batched speculative verification (up to 9 rows = 1 pending + 8 drafted tokens).
pub const DRAFT_VERIFY_ROWS: [usize; 5] = [2, 3, 5, 7, 9];

/// Target batched 3-token verify cost in units of single-token decode steps ($\le 1.3$ steps).
pub const TARGET_VERIFY_3TOK_STEPS: f64 = 1.3;

/// Code-domain lossy acceptance thresholds (LFM2 code fix: slightly wider acceptance window
/// than general text so `Mode::Auto` matches or beats fixed $k=3$ on structured code).
pub const CODE_ACCEPT_STEPS: [f32; 5] = [1.0, 0.85, 0.65, 0.45, 0.25];

/// Workload domain hint for acceptance thresholds and auto-window hysteresis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DomainHint {
    #[default]
    General,
    /// Structured source code (higher bursty acceptance on syntax/indentation/identifiers).
    Code,
}

impl DomainHint {
    /// Acceptance ratio schedule for this domain.
    #[must_use]
    pub const fn accept_steps(self) -> &'static [f32; 5] {
        match self {
            Self::General => &ACCEPT_STEPS,
            Self::Code => &CODE_ACCEPT_STEPS,
        }
    }

    /// Minimum expected speed-up factor required to keep `Mode::Auto` enabled.
    #[must_use]
    pub const fn min_gain(self) -> f64 {
        match self {
            Self::General => MIN_GAIN,
            // Slightly lower turn-on threshold on code so bursty syntax acceptance matches/beats Fixed(3).
            Self::Code => 1.02,
        }
    }

    /// Surplus cushion (in plain decode steps) before a burst of rejections turns `Mode::Auto` off.
    #[must_use]
    pub const fn surplus_steps(self) -> f64 {
        match self {
            Self::General => SURPLUS,
            Self::Code => 6.0,
        }
    }

    /// Lightweight heuristic classifying a prompt/prefix as [`Self::Code`] or [`Self::General`].
    #[must_use]
    pub fn detect_from_text(text: &str) -> Self {
        if text.is_empty() {
            return Self::General;
        }
        let code_markers = ["fn ", "def ", "class ", "struct ", "impl ", "pub ", "const ", "let ", "import ", "return ", "=>", "->", "::", "```", "{", "}", ";"];
        let hits: usize = code_markers.iter().filter(|&&m| text.contains(m)).count();
        if hits >= 3 { Self::Code } else { Self::General }
    }
}

/// Tracks batched verify pass timings across [`DRAFT_VERIFY_ROWS`] (`[2, 3, 5, 7, 9]`)
/// and accounts for batched 3-token verify cost against [`TARGET_VERIFY_3TOK_STEPS`] ($\le 1.3$ steps).
#[derive(Debug, Clone)]
pub struct VerifyCostTracker {
    /// Smoothed single-token decode latency (`rows == 1`), in seconds.
    pub c1: Option<f64>,
    /// Smoothed verify pass latencies aligned to [`DRAFT_VERIFY_ROWS`].
    pub row_secs: [Option<f64>; 5],
    /// Sample counts per entry in [`DRAFT_VERIFY_ROWS`].
    pub row_samples: [usize; 5],
}

impl Default for VerifyCostTracker {
    fn default() -> Self {
        Self {
            c1: None,
            row_secs: [None; 5],
            row_samples: [0; 5],
        }
    }
}

impl VerifyCostTracker {
    /// Record a single-token decode step latency (`rows == 1`).
    pub fn observe_step(&mut self, secs: f64) {
        if secs > 0.0 && secs.is_finite() {
            self.c1 = Some(blend(self.c1, secs, EMA));
        }
    }

    /// Record a batched verify pass over `rows` tokens.
    pub fn observe_verify_rows(&mut self, rows: usize, secs: f64) {
        if secs <= 0.0 || !secs.is_finite() {
            return;
        }
        if rows == 1 {
            self.observe_step(secs);
            return;
        }
        if let Some(idx) = DRAFT_VERIFY_ROWS.iter().position(|&r| r == rows) {
            self.row_secs[idx] = Some(blend(self.row_secs[idx], secs, EMA));
            self.row_samples[idx] += 1;
        }
    }

    /// Verify latency for `rows` expressed in single-token decode steps (`cost(rows) / c1`).
    #[must_use]
    pub fn step_ratio(&self, rows: usize) -> Option<f64> {
        let c1 = self.c1.filter(|&c| c > 0.0)?;
        if rows <= 1 {
            return Some(1.0);
        }
        let idx = DRAFT_VERIFY_ROWS.iter().position(|&r| r == rows)?;
        Some(self.row_secs[idx]? / c1)
    }

    /// Batched 3-token verify cost in decode steps (`rows = 3`).
    #[must_use]
    pub fn verify_3tok_step_ratio(&self) -> Option<f64> {
        self.step_ratio(3)
    }

    /// Whether batched 3-token verify meets the $\le 1.3$ decode-step target.
    #[must_use]
    pub fn meets_3tok_target(&self) -> Option<bool> {
        self.verify_3tok_step_ratio().map(|r| r <= TARGET_VERIFY_3TOK_STEPS)
    }

    /// Pick the verify row count in [`DRAFT_VERIFY_ROWS`] (up to 9) maximizing expected tokens per decode step
    /// at per-token acceptance `alpha`.
    #[must_use]
    pub fn best_verify_rows(&self, alpha: f64) -> Option<(usize, f64)> {
        let a = alpha.clamp(0.0, 0.999);
        let mut best: Option<(usize, f64)> = None;
        for &rows in &DRAFT_VERIFY_ROWS {
            let Some(ratio) = self.step_ratio(rows) else { continue };
            let drafted = rows - 1;
            let expected_tokens = (1.0 - a.powi(i32::try_from(drafted + 1).unwrap_or(i32::MAX))) / (1.0 - a);
            let speedup = expected_tokens / ratio;
            if best.is_none_or(|(_, b)| speedup > b) {
                best = Some((rows, speedup));
            }
        }
        best
    }
}

/// Cache rollback strategy used when a speculative draft is partially or fully rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollbackMode {
    /// Truncate KV cache back to the committed sequence length in-place.
    KvTruncate,
    /// Restore a pre-verify recurrent/state-space snapshot (DeltaNet, Mamba, ShortConv).
    RecurrentSnapshot,
}

/// Configuration for universal `.mummu` v2 self-drafting via curve-miss hierarchy $\mathcal{H}$.
///
/// Self-drafting reuses the already-resident top `15..=25%` most critical experts along $\mathcal{H}$
/// at **zero extra VRAM**, verified by the full active expert set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfDraftConfig {
    /// Minimum fraction of active experts used for drafting (default `0.15`).
    pub min_expert_fraction: f32,
    /// Maximum fraction of active experts used for drafting (default `0.25`).
    pub max_expert_fraction: f32,
    /// Target fraction of active experts used for drafting (default `0.20`, must lie in `0.15..=0.25`).
    pub target_expert_fraction: f32,
    /// Maximum draft tokens per speculative window (up to [`MAX_WINDOW`], i.e. 9 verify rows).
    pub max_draft_tokens: usize,
    /// Extra VRAM allocated for the drafter (must be `0` — reuses resident experts).
    pub extra_vram_bytes: u64,
    /// Cache rollback mode (KV truncation vs recurrent state snapshot).
    pub rollback_mode: RollbackMode,
}

impl Default for SelfDraftConfig {
    fn default() -> Self {
        Self {
            min_expert_fraction: 0.15,
            max_expert_fraction: 0.25,
            target_expert_fraction: 0.20,
            max_draft_tokens: MAX_WINDOW,
            extra_vram_bytes: 0,
            rollback_mode: RollbackMode::KvTruncate,
        }
    }
}

impl SelfDraftConfig {
    /// Validate self-drafting invariants: fraction in `0.15..=0.25`, zero extra VRAM, valid window bound.
    ///
    /// # Errors
    /// Returns a descriptive error if any invariant is violated.
    pub fn validate(&self) -> Result<(), String> {
        if self.extra_vram_bytes != 0 {
            return Err(format!(
                "SelfDraftConfig requires zero extra VRAM (got {} bytes)",
                self.extra_vram_bytes
            ));
        }
        if !(0.15..=0.25).contains(&self.min_expert_fraction)
            || !(0.15..=0.25).contains(&self.max_expert_fraction)
            || self.min_expert_fraction > self.max_expert_fraction
        {
            return Err(format!(
                "SelfDraftConfig expert fraction bounds [{}, {}] must lie within [0.15, 0.25]",
                self.min_expert_fraction, self.max_expert_fraction
            ));
        }
        if !(self.min_expert_fraction..=self.max_expert_fraction).contains(&self.target_expert_fraction) {
            return Err(format!(
                "SelfDraftConfig target_expert_fraction {} must lie within [{}, {}]",
                self.target_expert_fraction, self.min_expert_fraction, self.max_expert_fraction
            ));
        }
        if self.max_draft_tokens == 0 || self.max_draft_tokens > MAX_WINDOW {
            return Err(format!(
                "SelfDraftConfig max_draft_tokens {} must be in 1..={MAX_WINDOW}",
                self.max_draft_tokens
            ));
        }
        Ok(())
    }
}

/// Fast sparse subset of experts selected along [`mummu_format::CurveSection`] $\mathcal{H}$
/// for zero-extra-VRAM self-drafting, paired with the full active verification set.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseDraftSubset {
    /// Top `15..=25%` most critical experts (highest `worst_miss` suffix of $\mathcal{H}$) used to draft.
    pub draft_expert_ids: Vec<u32>,
    /// Full active expert set used to verify drafts.
    pub verify_expert_ids: Vec<u32>,
    /// Curve-miss threshold separating drafted experts from skipped experts.
    pub miss_threshold: f32,
    /// Actual fraction `draft_expert_ids.len() / verify_expert_ids.len()`.
    pub active_fraction: f32,
    /// Extra VRAM required (always `0`).
    pub extra_vram_bytes: u64,
}

impl SparseDraftSubset {
    /// Select the top `15..=25%` most critical active experts from `curve` ($\mathcal{H}$)
    /// for zero-extra-VRAM self-drafting.
    ///
    /// # Errors
    /// Returns an error if `curve` or `cfg` is invalid, or no active experts exist.
    pub fn from_curve(
        curve: &mummu_format::CurveSection,
        active_experts: Option<&[u32]>,
        cfg: &SelfDraftConfig,
    ) -> Result<Self, String> {
        cfg.validate()?;
        curve.validate()?;
        let active_set: Option<std::collections::HashSet<u32>> =
            active_experts.map(|ids| ids.iter().copied().collect());
        let ordered: Vec<&mummu_format::CurveMissEntry> = curve
            .hierarchy
            .iter()
            .filter(|e| active_set.as_ref().is_none_or(|s| s.contains(&e.expert_id)))
            .collect();
        if ordered.is_empty() {
            return Err("SparseDraftSubset requires at least one active expert in curve hierarchy".into());
        }
        let total = ordered.len();
        let min_k = ((total as f32 * cfg.min_expert_fraction).ceil() as usize).clamp(1, total);
        let max_k = ((total as f32 * cfg.max_expert_fraction).floor() as usize).clamp(min_k, total);
        let target_k = ((total as f32 * cfg.target_expert_fraction).round() as usize).clamp(min_k, max_k);
        // `curve.hierarchy` is ordered from lowest `worst_miss` (safest to deactivate)
        // to highest `worst_miss` (most critical): take the highest-`worst_miss` suffix.
        let split_at = total - target_k;
        let draft_expert_ids: Vec<u32> = ordered[split_at..].iter().map(|e| e.expert_id).collect();
        let verify_expert_ids: Vec<u32> = ordered.iter().map(|e| e.expert_id).collect();
        let miss_threshold = if split_at > 0 {
            ordered[split_at - 1].worst_miss
        } else {
            -1.0
        };
        let active_fraction = draft_expert_ids.len() as f32 / total as f32;
        Ok(Self {
            draft_expert_ids,
            verify_expert_ids,
            miss_threshold,
            active_fraction,
            extra_vram_bytes: 0,
        })
    }
}

/// Callback that drafts up to `max` `(token_id, confidence)` pairs using only `draft_expert_ids`
/// from the already-resident `.mummu` v2 model (zero extra VRAM).
pub type SelfDraftProposer = Box<dyn FnMut(&[u32], &[u32], usize) -> Vec<(u32, f32)> + Send>;

/// Universal self-drafter for any `.mummu` v2 model: drafts using a fast sparse subset
/// (top `15..=25%` of active experts along $\mathcal{H}$) at zero extra VRAM and verifies
/// against the full active expert set, with KV/recurrent rollback support.
pub struct SelfDrafter {
    config: SelfDraftConfig,
    subset: SparseDraftSubset,
    proposer: Option<SelfDraftProposer>,
    rollbacks: usize,
    ready: bool,
}

impl SelfDrafter {
    /// Construct a universal [`SelfDrafter`] from a `.mummu` v2 [`mummu_format::CurveSection`] $\mathcal{H}$.
    ///
    /// # Errors
    /// Returns an error if `curve` or `config` is invalid.
    pub fn new(
        curve: &mummu_format::CurveSection,
        active_experts: Option<&[u32]>,
        config: SelfDraftConfig,
    ) -> Result<Self, String> {
        let subset = SparseDraftSubset::from_curve(curve, active_experts, &config)?;
        Ok(Self {
            config,
            subset,
            proposer: None,
            rollbacks: 0,
            ready: true,
        })
    }

    /// Attach the resident-model sparse proposer callback `(history, draft_expert_ids, max) -> Vec<(token, prob)>`.
    #[must_use]
    pub fn with_proposer(
        mut self,
        proposer: impl FnMut(&[u32], &[u32], usize) -> Vec<(u32, f32)> + Send + 'static,
    ) -> Self {
        self.proposer = Some(Box::new(proposer));
        self
    }

    /// Selected sparse draft subset and full active verify set along $\mathcal{H}$.
    #[must_use]
    pub fn subset(&self) -> &SparseDraftSubset {
        &self.subset
    }

    /// Self-drafting configuration.
    #[must_use]
    pub fn config(&self) -> &SelfDraftConfig {
        &self.config
    }

    /// Extra VRAM consumed by self-drafting (always `0` bytes).
    #[must_use]
    pub const fn extra_vram_bytes(&self) -> u64 {
        0
    }

    /// Number of cache rollbacks performed.
    #[must_use]
    pub const fn rollbacks(&self) -> usize {
        self.rollbacks
    }

    /// Roll back KV cache (via `truncate_to`) or recurrent state (via `snapshot` restore)
    /// to `committed_len` after a rejected or partially accepted draft.
    pub fn rollback_cache<C: SpecCache>(
        &mut self,
        cache: &mut C,
        snapshot: Option<C>,
        committed_len: usize,
    ) {
        if cache.can_truncate() {
            cache.truncate_to(committed_len);
        } else if let Some(snap) = snapshot {
            *cache = snap;
        }
        self.rollbacks += 1;
    }
}

impl Drafter for SelfDrafter {
    fn propose(&mut self, history: &[u32], max: usize) -> Vec<u32> {
        self.propose_gated(history, max, &mut |_, _| true)
    }

    fn propose_gated(
        &mut self,
        history: &[u32],
        max: usize,
        keep: &mut dyn FnMut(usize, f32) -> bool,
    ) -> Vec<u32> {
        let limit = max.min(self.config.max_draft_tokens);
        if limit == 0 || !self.ready {
            return Vec::new();
        }
        let Some(proposer) = self.proposer.as_mut() else {
            return Vec::new();
        };
        let proposals = proposer(history, &self.subset.draft_expert_ids, limit);
        let mut out = Vec::with_capacity(proposals.len().min(limit));
        for (i, (tok, conf)) in proposals.into_iter().take(limit).enumerate() {
            if !keep(i, conf.clamp(0.0, 1.0)) {
                break;
            }
            out.push(tok);
        }
        out
    }

    fn variants(&self) -> usize {
        1
    }

    fn variant_ready(&self, v: usize) -> bool {
        v == 0 && self.ready
    }
}

/// Identifies one arm in the online speculative-decoding multi-arm bandit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BanditArmKind {
    /// Unified MTP draft head (variant `0` full vocab, `1..` frequency-trimmed vocab).
    Mtp { variant: usize },
    /// Universal zero-extra-VRAM self-drafting via $\mathcal{H}$ at `expert_fraction_pct`% active experts.
    SelfDraft { expert_fraction_pct: u8 },
    /// Model-free n-gram prompt-lookup suffix drafter.
    PromptLookup,
}

/// One arm tracked by [`SpecBandit`].
#[derive(Debug, Clone)]
pub struct BanditArm {
    pub kind: BanditArmKind,
    pub window: Window,
    pub ready: bool,
}

/// Online multi-arm bandit racing unified MTP draft heads, universal $\mathcal{H}$-guided
/// self-drafting, and n-gram prompt lookup, with KV/recurrent rollback, [`DRAFT_VERIFY_ROWS`]
/// verification tuning (up to 9 rows), and [`DomainHint`] code-domain acceptance support.
#[derive(Debug, Clone)]
pub struct SpecBandit {
    pub arms: Vec<BanditArm>,
    pub mode: Mode,
    pub domain: DomainHint,
    pub verify_costs: VerifyCostTracker,
    steps: usize,
    explore_every: usize,
}

impl SpecBandit {
    /// Build a [`SpecBandit`] with optional MTP variants, optional universal self-drafter arm,
    /// and always-available n-gram [`PromptLookup`] arm.
    #[must_use]
    pub fn new(
        mode: Mode,
        key: Option<&str>,
        mtp_variants: usize,
        self_draft_fraction: Option<f32>,
        domain: DomainHint,
    ) -> Self {
        let auto = mode == Mode::Auto;
        let mut arms = Vec::with_capacity(mtp_variants + usize::from(self_draft_fraction.is_some()) + 1);
        for v in 0..mtp_variants {
            let k = key.filter(|_| auto).map(|base| {
                if v == 0 {
                    format!("{base}-mtp")
                } else {
                    format!("{base}-mtp{v}")
                }
            });
            arms.push(BanditArm {
                kind: BanditArmKind::Mtp { variant: v },
                window: Window::new(mode, k).with_domain(domain),
                ready: v == 0,
            });
        }
        if let Some(frac) = self_draft_fraction {
            let pct = (frac.clamp(0.15, 0.25) * 100.0).round() as u8;
            let k = key.filter(|_| auto).map(|base| format!("{base}-selfdraft{pct}"));
            arms.push(BanditArm {
                kind: BanditArmKind::SelfDraft { expert_fraction_pct: pct },
                window: Window::new(mode, k).with_domain(domain),
                ready: true,
            });
        }
        let lookup_key = key.filter(|_| auto).map(str::to_owned);
        arms.push(BanditArm {
            kind: BanditArmKind::PromptLookup,
            window: Window::new(mode, lookup_key).with_domain(domain).shadowed(),
            ready: true,
        });
        Self {
            arms,
            mode,
            domain,
            verify_costs: VerifyCostTracker::default(),
            steps: 0,
            explore_every: 32,
        }
    }

    /// Update readiness of an MTP variant arm (e.g. once a background trimmed head finishes building).
    pub fn set_mtp_variant_ready(&mut self, variant: usize, ready: bool) {
        if let Some(arm) = self.arms.iter_mut().find(|a| a.kind == BanditArmKind::Mtp { variant }) {
            arm.ready = ready;
        }
    }

    /// Update the workload [`DomainHint`] across all bandit arms.
    pub fn set_domain(&mut self, domain: DomainHint) {
        self.domain = domain;
        for arm in &mut self.arms {
            arm.window.set_domain(domain);
        }
    }

    /// Select the next arm index to draft with (unmeasured ready arms first, periodic exploration,
    /// otherwise highest expected speed-up score).
    pub fn select_arm(&mut self) -> usize {
        self.steps += 1;
        match self.mode {
            Mode::Auto => {
                let cands: Vec<usize> = self
                    .arms
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.ready)
                    .map(|(i, _)| i)
                    .collect();
                if let Some(&i) = cands.iter().find(|&&i| self.arms[i].window.score().is_none()) {
                    return i;
                }
                if self.steps.is_multiple_of(self.explore_every) && !cands.is_empty() {
                    return cands[(self.steps / self.explore_every) % cands.len()];
                }
                cands
                    .into_iter()
                    .max_by(|&a, &b| {
                        self.arms[a]
                            .window
                            .score()
                            .unwrap_or(0.0)
                            .total_cmp(&self.arms[b].window.score().unwrap_or(0.0))
                    })
                    .unwrap_or(self.arms.len() - 1)
            }
            _ => bench_arm().map_or(0, |a| a.min(self.arms.len() - 1)),
        }
    }

    /// Record a plain decode step across all arms and the verify-row cost tracker.
    pub fn observe_plain(&mut self, rows: usize, secs: f64) {
        if rows == 1 {
            self.verify_costs.observe_step(secs);
        }
        for arm in &mut self.arms {
            arm.window.observe_plain(rows, secs);
        }
    }

    /// Record a verify pass for `arm` and update [`VerifyCostTracker`].
    pub fn observe_verify(&mut self, arm: usize, rows: usize, drafted: usize, kept: usize, secs: f64) {
        self.verify_costs.observe_verify_rows(rows, secs);
        if let Some(a) = self.arms.get_mut(arm) {
            a.window.observe_verify(rows, drafted, kept, secs);
        }
    }

    /// Record drafter latency and confidence for `arm`.
    pub fn observe_draft(&mut self, arm: usize, tokens: usize, conf: f64, secs: f64) {
        if let Some(a) = self.arms.get_mut(arm) {
            a.window.observe_draft(tokens, conf, secs);
        }
    }

    /// Unified KV-truncate / recurrent-snapshot rollback helper for rejected draft suffixes.
    pub fn rollback<C: SpecCache>(cache: &mut C, snapshot: Option<C>, committed_len: usize) {
        if cache.can_truncate() {
            cache.truncate_to(committed_len);
        } else if let Some(snap) = snapshot {
            *cache = snap;
        }
    }
}

#[cfg(test)]
mod self_draft_bandit_tests {
    use super::*;

    fn sample_curve(num_experts: usize) -> mummu_format::CurveSection {
        let hierarchy = (0..num_experts)
            .map(|i| mummu_format::CurveMissEntry {
                expert_id: u32::try_from(i).unwrap(),
                worst_miss: (i + 1) as f32 * 0.02,
                unit_count: 16,
                native_bytes: 4096,
                tangent_summary: vec![0.1, 0.2, 0.3, 0.4],
            })
            .collect();
        mummu_format::CurveSection {
            family: mummu_format::CurveFamily::CubicHermite,
            tangent_dim: 4,
            hierarchy,
            adjust_levels: vec![mummu_format::AdjustLevel {
                miss_threshold: 0.0,
                deltas: Vec::new(),
            }],
            coupling_hints: Vec::new(),
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MockKvCache {
        len: usize,
        truncatable: bool,
        state_tag: usize,
    }

    impl SpecCache for MockKvCache {
        fn can_truncate(&self) -> bool {
            self.truncatable
        }
        fn truncate_to(&mut self, len: usize) {
            self.len = len;
        }
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }

    #[test]
    fn self_draft_selects_top_15_to_25_percent_from_h_at_zero_extra_vram() {
        let curve = sample_curve(20);
        let cfg = SelfDraftConfig::default();
        assert_eq!(cfg.extra_vram_bytes, 0);
        let mut drafter = SelfDrafter::new(&curve, None, cfg)
            .expect("valid self-drafter")
            .with_proposer(|history, draft_ids, max| {
                // Only top experts should be passed to the proposer.
                assert_eq!(draft_ids, &[16, 17, 18, 19]);
                let base = history.last().copied().unwrap_or(0);
                (1..=max).map(|i| (base + u32::try_from(i).unwrap(), 0.9)).collect()
            });
        assert_eq!(drafter.extra_vram_bytes(), 0);
        assert_eq!(drafter.subset().extra_vram_bytes, 0);
        assert!((0.15..=0.25).contains(&drafter.subset().active_fraction));
        assert_eq!(drafter.subset().draft_expert_ids, vec![16, 17, 18, 19]);
        assert_eq!(drafter.subset().verify_expert_ids.len(), 20);

        let proposed = drafter.propose(&[10, 20], 4);
        assert_eq!(proposed, vec![21, 22, 23, 24]);

        // Reject invalid extra_vram_bytes or out-of-range fractions.
        let bad_vram = SelfDraftConfig { extra_vram_bytes: 1024, ..SelfDraftConfig::default() };
        assert!(bad_vram.validate().is_err());
        let bad_frac = SelfDraftConfig { target_expert_fraction: 0.50, ..SelfDraftConfig::default() };
        assert!(bad_frac.validate().is_err());
    }

    #[test]
    fn self_draft_supports_kv_and_recurrent_rollback() {
        let curve = sample_curve(16);
        let mut drafter = SelfDrafter::new(&curve, None, SelfDraftConfig::default()).expect("valid");

        // KV cache rollback via truncate_to.
        let mut kv = MockKvCache { len: 10, truncatable: true, state_tag: 1 };
        drafter.rollback_cache(&mut kv, None, 6);
        assert_eq!(kv.len, 6);
        assert_eq!(drafter.rollbacks(), 1);

        // Recurrent state rollback via snapshot restore.
        let mut rec = MockKvCache { len: 6, truncatable: false, state_tag: 42 };
        let snap = rec.snapshot();
        rec.len = 10;
        rec.state_tag = 99;
        drafter.rollback_cache(&mut rec, Some(snap), 6);
        assert_eq!(rec.len, 6);
        assert_eq!(rec.state_tag, 42);
        assert_eq!(drafter.rollbacks(), 2);
    }

    #[test]
    fn online_bandit_races_mtp_self_draft_and_prompt_lookup() {
        let mut bandit = SpecBandit::new(Mode::Auto, None, 2, Some(0.20), DomainHint::Code);
        assert_eq!(bandit.arms.len(), 4);
        assert_eq!(bandit.arms[0].kind, BanditArmKind::Mtp { variant: 0 });
        assert_eq!(bandit.arms[1].kind, BanditArmKind::Mtp { variant: 1 });
        assert_eq!(bandit.arms[2].kind, BanditArmKind::SelfDraft { expert_fraction_pct: 20 });
        assert_eq!(bandit.arms[3].kind, BanditArmKind::PromptLookup);
        assert!(!bandit.arms[1].ready, "trimmed MTP variant starts not ready");

        // Feed plain + verify observations where SelfDraft (arm 2) outperforms MTP (arm 0) and PromptLookup (arm 3).
        for _ in 0..20 {
            bandit.observe_plain(1, 0.010);
            bandit.observe_verify(0, 3, 2, 0, 0.014); // MTP low acceptance
            bandit.observe_verify(2, 5, 4, 4, 0.013); // SelfDraft high acceptance + fast verify
            bandit.observe_verify(3, 3, 2, 1, 0.014); // PromptLookup moderate acceptance
        }
        let picked = bandit.select_arm();
        assert_eq!(bandit.arms[picked].kind, BanditArmKind::SelfDraft { expert_fraction_pct: 20 });
    }

    #[test]
    fn draft_verify_rows_up_to_9_and_3tok_budget_accounting() {
        assert_eq!(DRAFT_VERIFY_ROWS, [2, 3, 5, 7, 9]);
        let mut tracker = VerifyCostTracker::default();
        tracker.observe_step(0.010);
        // Batched 3-token verify at 12.2ms = 1.22 steps (<= 1.3 target), scaling gently up to 9 rows.
        tracker.observe_verify_rows(2, 0.0112);
        tracker.observe_verify_rows(3, 0.0122);
        tracker.observe_verify_rows(5, 0.0150);
        tracker.observe_verify_rows(7, 0.0185);
        tracker.observe_verify_rows(9, 0.0210);

        let ratio3 = tracker.verify_3tok_step_ratio().expect("3-tok ratio");
        assert!(ratio3 <= TARGET_VERIFY_3TOK_STEPS, "3-tok ratio {ratio3} > {TARGET_VERIFY_3TOK_STEPS}");
        assert_eq!(tracker.meets_3tok_target(), Some(true));

        // At high acceptance (alpha = 0.9), 9 verify rows maximizes tokens/step.
        let (best_rows, speedup) = tracker.best_verify_rows(0.90).expect("best rows");
        assert_eq!(best_rows, 9, "expected 9 verify rows at high acceptance");
        assert!(speedup > 2.5, "expected strong speedup, got {speedup}");

        // DomainHint code detection and code-domain acceptance thresholds.
        assert_eq!(DomainHint::detect_from_text("pub fn foo() -> usize { let x = 1; x }"), DomainHint::Code);
        assert_eq!(DomainHint::detect_from_text("The quick brown fox jumps over the lazy dog."), DomainHint::General);
        assert!(DomainHint::Code.min_gain() < DomainHint::General.min_gain());
        assert!(DomainHint::Code.surplus_steps() > DomainHint::General.surplus_steps());
    }
}
