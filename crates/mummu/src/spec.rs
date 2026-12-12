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

/// The adaptive window: measured per-token acceptance `alpha` and a linear
/// per-pass cost `c(rows) = c1 + per_row * (rows - 1)`; the window is the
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
    /// Extra seconds per additional row.
    per_row: Option<f64>,
    since_probe: usize,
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
            since_probe: 0,
            samples: 0,
            on: false,
            dirty: false,
        };
        if let Some(v) = w.key.as_deref().and_then(crate::persist::read) {
            let f: Vec<f64> = v.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if let [a, r, c1, pr] = f[..] {
                w.accepted = a;
                w.rejected = r;
                w.c1 = Some(c1);
                w.per_row = Some(pr);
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

    fn gain(&self, t: usize) -> Option<f64> {
        let (c1, pr) = (self.c1?, self.per_row?);
        let a = self.alpha().min(0.999);
        let tokens = (1.0 - a.powi(i32::try_from(t).ok()? + 1)) / (1.0 - a);
        let cost = c1 + pr.max(0.0) * t as f64;
        Some(tokens / cost * c1)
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
                        1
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
        self.dirty = true;
    }

    /// Persist what was measured (best effort; Auto mode only).
    pub fn save(&self) {
        if self.mode != Mode::Auto || !self.dirty {
            return;
        }
        if let (Some(k), Some(c1), Some(pr)) = (&self.key, self.c1, self.per_row) {
            crate::persist::write(k, &format!("{} {} {c1} {pr}", self.accepted, self.rejected));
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
        assert!(ts.iter().all(|&t| t <= 1), "a probe is one draft: {ts:?}");
        // On, then one losing pass: off at once.
        let mut w = Window::new(Mode::Auto, None);
        for _ in 0..50 {
            w.observe_plain(1, 0.010);
            w.observe_verify(5, 4, 4, 0.011);
        }
        assert!(w.next(100) > 0);
        w.observe_verify(5, 4, 0, 0.050);
        assert_eq!(w.next(100), 0, "the first measured loss turns it off");
    }
}
