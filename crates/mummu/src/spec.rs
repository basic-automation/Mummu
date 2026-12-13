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

use crate::models::lfm2::HybridKv;
use crate::models::qwen35::{DeltaState, Qwen35Kv};
use crate::models::qwen4exp::Qwen4expCache;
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
    /// A copy to restore after a rejected draft (tensors are shared
    /// handles, so this is cheap for device state).
    fn snapshot(&self) -> Self;
}

fn truncate_kv(kv: &mut LayerKv, len: usize) {
    if let Some((k, v)) = kv.take() {
        let have = k.dims()[2];
        *kv = Some(if have > len {
            (k.narrow(2, 0, len), v.narrow(2, 0, len))
        } else {
            (k, v)
        });
    }
}

impl SpecCache for Vec<LayerKv> {
    fn can_truncate(&self) -> bool {
        true
    }
    fn truncate_to(&mut self, len: usize) {
        self.iter_mut().for_each(|kv| truncate_kv(kv, len));
    }
    fn snapshot(&self) -> Self {
        self.clone()
    }
}

impl SpecCache for Vec<HybridKv> {
    fn can_truncate(&self) -> bool {
        self.iter().all(|l| matches!(l, HybridKv::Attn(_)))
    }
    fn truncate_to(&mut self, len: usize) {
        for l in self.iter_mut() {
            if let HybridKv::Attn(kv) = l {
                truncate_kv(kv, len);
            }
        }
    }
    fn snapshot(&self) -> Self {
        self.iter()
            .map(|l| match l {
                HybridKv::Conv(c) => HybridKv::Conv(Box::new((**c).clone())),
                HybridKv::Attn(kv) => HybridKv::Attn(Box::new((**kv).clone())),
            })
            .collect()
    }
}

fn snapshot_delta(d: &DeltaState) -> DeltaState {
    DeltaState {
        conv: d.conv.clone(),
        state: d.state.clone(),
        host_conv: d.host_conv.clone(),
        host_state: d.host_state.clone(),
        middle: d.middle.clone(),
    }
}

fn snapshot_qwen35(layers: &[Qwen35Kv]) -> Vec<Qwen35Kv> {
    layers
        .iter()
        .map(|l| match l {
            Qwen35Kv::Attn(kv) => Qwen35Kv::Attn(kv.clone()),
            Qwen35Kv::Delta(d) => Qwen35Kv::Delta(snapshot_delta(d)),
        })
        .collect()
}

impl SpecCache for Vec<Qwen35Kv> {
    fn can_truncate(&self) -> bool {
        self.iter().all(|l| matches!(l, Qwen35Kv::Attn(_)))
    }
    fn truncate_to(&mut self, len: usize) {
        for l in self.iter_mut() {
            if let Qwen35Kv::Attn(kv) = l {
                truncate_kv(kv, len);
            }
        }
    }
    fn snapshot(&self) -> Self {
        snapshot_qwen35(self)
    }
}

impl SpecCache for Qwen4expCache {
    fn can_truncate(&self) -> bool {
        // The PLE conv window and hash history are recurrent.
        false
    }
    fn truncate_to(&mut self, _len: usize) {
        unreachable!("Qwen4expCache rewinds by snapshot");
    }
    fn snapshot(&self) -> Self {
        Self {
            layers: snapshot_qwen35(&self.layers),
            ple_conv: self.ple_conv.clone(),
            ple_history: self.ple_history.clone(),
            index: self.index.clone(),
            hidden: self.hidden.clone(),
            position: self.position,
        }
    }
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
}

/// Prompt-lookup (n-gram) drafting: find the most recent earlier place the
/// context's last `n` tokens occurred (longest `n` first) and propose what
/// followed it there.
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
            max_ngram: 4,
            min_ngram: 2,
        }
    }
}

impl Drafter for PromptLookup {
    fn propose(&mut self, history: &[u32], max: usize) -> Vec<u32> {
        let len = history.len();
        if max == 0 {
            return Vec::new();
        }
        for n in (self.min_ngram..=self.max_ngram.min(len.saturating_sub(1))).rev() {
            let suffix = &history[len - n..];
            // Latest earlier occurrence that has at least one token after it.
            for start in (0..len - n).rev() {
                if &history[start..start + n] == suffix {
                    let from = start + n;
                    let to = (from + max).min(len);
                    return history[from..to].to_vec();
                }
            }
        }
        Vec::new()
    }
}

/// Largest window tried.
pub const MAX_WINDOW: usize = 8;
/// Speculation must beat plain decoding by this factor to stay on (below
/// it, measurement noise could switch it on for a loss).
const MIN_GAIN: f64 = 1.05;
/// While off, re-measure with one draft every this many plain steps.
const PROBE_EVERY: usize = 32;
/// Verify passes measured before speculation may turn on.
const MIN_SAMPLES: usize = 4;
/// Weight of each new observation.
const EMA: f64 = 0.1;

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
    since_probe: usize,
    /// Probes taken (cycles [`PROBE_WINDOWS`]).
    probes: usize,
    /// Verify passes measured (probes included).
    samples: usize,
    /// Auto: speculating now (only after a measured gain; off again on the
    /// first measured loss).
    on: bool,
    dirty: bool,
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
            since_probe: 0,
            probes: 0,
            samples: 0,
            on: false,
            dirty: false,
        };
        if let Some(v) = w.key.as_deref().and_then(crate::persist::read) {
            let f: Vec<f64> = v.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if let [a, r, c1, pr, ref rest @ ..] = f[..] {
                w.accepted = a;
                w.rejected = r;
                w.c1 = Some(c1);
                w.per_row = Some(pr);
                for (slot, &c) in w.rows_cost.iter_mut().skip(2).zip(rest) {
                    *slot = (c > 0.0).then_some(c);
                }
                // A cached verdict: decided at the first step, no re-learning.
                w.samples = MIN_SAMPLES;
            }
        }
        w
    }

    /// Measured per-token acceptance.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.accepted / (self.accepted + self.rejected).max(1e-9)
    }

    /// Seconds for a pass over `rows` tokens: measured, else interpolated
    /// between the nearest measured shapes, else the linear fallback.
    fn cost(&self, rows: usize) -> Option<f64> {
        let c1 = self.c1?;
        if rows <= 1 {
            return Some(c1);
        }
        if let Some(c) = self.rows_cost.get(rows).copied().flatten() {
            return Some(c);
        }
        let at = |r: usize| if r == 1 { Some(c1) } else { self.rows_cost.get(r).copied().flatten() };
        let lo = (1..rows).rev().find_map(|r| Some((r, at(r)?)))?;
        if let Some(hi) = (rows + 1..self.rows_cost.len()).find_map(|r| Some((r, at(r)?))) {
            let f = (rows - lo.0) as f64 / (hi.0 - lo.0) as f64;
            return Some(lo.1 + f * (hi.1 - lo.1));
        }
        // Past every measured shape: continue the average slope from c1 to
        // the widest measured shape (at least what the narrower rows cost on
        // average), or the linear fallback when only c1 is known.
        let slope = if lo.0 > 1 { (lo.1 - c1) / (lo.0 - 1) as f64 } else { self.per_row?.max(0.0) };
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
        (1..=MAX_WINDOW).filter_map(|t| self.gain(t)).reduce(f64::max)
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
                if !self.on && self.samples >= MIN_SAMPLES && best.0 >= MIN_GAIN {
                    self.on = true;
                } else if self.on && best.0 < MIN_GAIN {
                    self.on = false;
                }
                if self.on {
                    best.1
                } else {
                    // A cheap probe: one draft every PROBE_EVERY steps.
                    self.since_probe += 1;
                    if self.since_probe >= PROBE_EVERY {
                        self.since_probe = 0;
                        self.probes += 1;
                        PROBE_WINDOWS[(self.probes - 1) % PROBE_WINDOWS.len()]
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
        if rows == 1 {
            self.c1 = Some(self.c1.map_or(secs, |c| c + EMA * (secs - c)));
            self.dirty = true;
        }
    }

    /// A verify pass over `rows` tokens, `drafted` of them drafts and
    /// `kept` of those accepted, took `secs`.
    pub fn observe_verify(&mut self, rows: usize, drafted: usize, kept: usize, secs: f64) {
        let decay = 1.0 - EMA;
        self.accepted = self.accepted * decay + kept as f64;
        self.rejected = self.rejected * decay + f64::from(u8::from(kept < drafted));
        self.samples += 1;
        // The first measured loss turns speculation off: this pass emitted
        // kept + 1 tokens in `secs`, plain would have cost c1 per token.
        if self.on
            && let Some(c1) = self.c1
            && secs > c1 * (kept + 1) as f64
        {
            self.on = false;
            self.since_probe = 0;
            // Re-learn from fresh probes before turning on again.
            self.samples = 0;
        }
        if let Some(c1) = self.c1
            && rows > 1
        {
            let pr = (secs - c1) / (rows - 1) as f64;
            self.per_row = Some(self.per_row.map_or(pr, |p| p + EMA * (pr - p)));
        }
        if let Some(c) = self.rows_cost.get_mut(rows) {
            *c = Some(c.map_or(secs, |c| c + EMA * (secs - c)));
        }
        self.dirty = true;
    }

    /// Persist what was measured (best effort; Auto mode only).
    pub fn save(&self) {
        if self.mode != Mode::Auto || !self.dirty {
            return;
        }
        if let (Some(k), Some(c1), Some(pr)) = (&self.key, self.c1, self.per_row) {
            let rows: Vec<String> = self.rows_cost[2..].iter().map(|c| c.unwrap_or(-1.0).to_string()).collect();
            crate::persist::write(k, &format!("{} {} {c1} {pr} {}", self.accepted, self.rejected, rows.join(" ")));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_window_turns_off_when_drafts_are_rejected_and_on_when_they_pay() {
        let mut w = Window::new(Mode::Auto, None);
        assert_eq!(w.next(100), 0, "unmeasured: off (probes only)");
        // A pass of 5 rows costs about as much as one (weight-read bound),
        // and drafts are always accepted: speculate wide.
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 4, 0.011);
        }
        assert!(w.next(100) >= 4, "cheap rows + full acceptance: {}", w.next(100));
        assert_eq!(w.next(2), 2, "never past the budget");
        // Rows cost as much as tokens (compute bound) and nothing is
        // accepted: off.
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 0, 0.050);
        }
        let ts: Vec<usize> = (0..PROBE_EVERY).map(|_| w.next(100)).collect();
        assert_eq!(ts.iter().filter(|&&t| t > 0).count(), 1, "off, one probe: {ts:?}");
        assert!(ts.iter().all(|&t| t <= 1), "the first probe is one draft: {ts:?}");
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
        assert!(w.next(100) >= 4, "wide window at a step-shaped cost: {}", w.next(100));
    }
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

/// The acceptance setting [`tune_acceptance`] cached under the model's
/// spec key (0, exact, when none).
#[must_use]
pub fn accept_pick(spec_key: &str) -> usize {
    crate::persist::read(&accept_key(spec_key)).and_then(|v| v.trim().parse().ok()).map_or(0, |s: usize| s.min(ACCEPT_STEPS.len() - 1))
}

/// Auto's choice of lossy acceptance for `m` on this machine — speculation
/// must be as good or better than plain decoding, not identical. Each
/// setting (mildest first) generates greedily from `prompt` with a fixed
/// two-token window, raced against the current pick, and is judged by the
/// text judge's budget: the mean log-probability given up per generated
/// token (`ln p(pick) − ln p(kept draft)`, 0 for exact) must stay within
/// [`crate::auto::LOGITS_KL_LIMIT`]. The fastest acceptable setting is
/// cached (read by [`crate::decode::speculative_loop`] in
/// [`Mode::Auto`]); `MUMMU_AUTO=off` keeps exact.
///
/// # Errors
/// A generation fails.
pub fn tune_acceptance<M: crate::models::CausalLm + ?Sized>(m: &M, prompt: &[u32], device: &burn::tensor::Device) -> Result<usize, String> {
    if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        return Ok(0);
    }
    let trace = std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "trace");
    let mut cache = m.new_cache();
    let vocab = m.forward(&prompt[..1], 0, &mut cache, device).dims()[1];
    let key = accept_key(&crate::decode::spec_key::<M>(vocab, device));
    if let Some(v) = crate::persist::read(&key).and_then(|v| v.trim().parse::<usize>().ok()) {
        return Ok(v.min(ACCEPT_STEPS.len() - 1));
    }
    let rt = tokio::runtime::Builder::new_current_thread().build().map_err(|e| e.to_string())?;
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
        Ok((n / t.elapsed().as_secs_f64(), crate::decode::take_spec_regret() / n))
    };
    let _ = run(0)?; // warm
    let mut cur = 0;
    for s in 1..ACCEPT_STEPS.len() {
        // Interleaved, best of two each: other load only ever slows a run.
        let (mut ts, mut tc, mut regret) = (0f64, 0f64, 0f64);
        for _ in 0..2 {
            let (r, g) = run(s)?;
            ts = ts.max(r);
            regret = regret.max(g);
            tc = tc.max(run(cur)?.0);
        }
        let d = regret / crate::auto::LOGITS_KL_LIMIT;
        if trace {
            eprintln!("mummu::auto: spec-accept {}: {ts:.2} tok/s vs {} {tc:.2}, judge distance {d:.3}", ACCEPT_STEPS[s], ACCEPT_STEPS[cur]);
        }
        if d > 1.0 {
            break;
        }
        if ts > tc * (1.0 + crate::auto::KNOB_SPEED_MARGIN) {
            cur = s;
        }
    }
    if trace {
        eprintln!("mummu::auto: spec-accept -> {}", ACCEPT_STEPS[cur]);
    }
    crate::persist::write(&key, &cur.to_string());
    Ok(cur)
}
