//! Decode-loop primitives shared by every causal model.
//!
//! On-device argmax, a top-k probe, temperature/top-p/min-p sampling with
//! repetition/frequency/presence penalties, per-token logit bias, token
//! suppression, and per-token log-probabilities, a deterministic in-house
//! RNG, and the streaming `generate_loop` driver with cooperative
//! cancellation ([`OnToken`], [`Cancel`]).

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::Tensor;
use mummu_num::f32_from_u32;

use crate::constrain::Constraint;
use crate::models::BestOnly;

/// Hard ceiling on the vocab a sampled step will read back to the CPU
/// (~4 MB of f32 at the bound); anything larger is a wiring bug, not a model.
const VOCAB_READBACK_BOUND: usize = 1 << 20;

/// Candidate-set cap when sampling: top-p truncation happens *within* the
/// `top_k` highest-logit tokens, so the post-softmax walk is O(k log k), not
/// O(vocab log vocab). 1024 keeps >99.9% of realistic nucleus mass.
const DEFAULT_TOP_K: usize = 1024;

/// Greedy next-token id from `[1, vocab]` logits. The argmax runs
/// **on-device** and only the single winning index is synced back — vs.
/// copying a whole ~150k-logit vector to the CPU every decode step.
///
/// # Errors
///
/// A message when the device readback fails, returns no element, or returns
/// an index that is negative or does not fit a `u32`.
pub async fn argmax_id(logits: Tensor<2>) -> Result<u32, String> {
    debug_assert!(logits.dims()[0] == 1, "argmax_id expects [1, vocab] logits");
    let data = logits
        .argmax(1)
        .into_data_async()
        .await
        .map_err(|e| format!("argmax readback: {e:?}"))?
        .convert::<i64>()
        .try_to_vec::<i64>()
        .map_err(|e| format!("argmax readback: {e:?}"))?;
    debug_assert!(data.len() == 1, "argmax over [1, vocab] must yield one id");
    let id = data.first().copied().ok_or("argmax returned no data")?;
    u32::try_from(id).map_err(|_| format!("argmax returned an out-of-range id {id}"))
}

/// Indices of the `k` largest values, descending (the parity probe's top-k).
///
/// # Panics
///
/// When `v` is empty or `k` is 0. The indices are also converted to `u32`,
/// which cannot fail for any vocabulary this crate loads.
#[must_use]
pub fn top_k_ids(v: &[f32], k: usize) -> Vec<u32> {
    assert!(!v.is_empty(), "top_k_ids: empty logits");
    assert!(k >= 1, "top_k_ids: k must be >= 1");
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_unstable_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.into_iter()
        .take(k)
        .map(|i| u32::try_from(i).expect("vocab index fits u32"))
        .collect()
}

/// A composable logit processor applied to a `[vocab]` logit row before
/// greedy argmax or top-k/top-p/temperature sampling.
///
/// Implementations may suppress tokens (setting logits to `f32::NEG_INFINITY`),
/// add per-token biases, or enforce stateful alternation rules such as
/// Whisper's timestamp / non-timestamp constraints.
pub trait LogitRule: std::fmt::Debug + Send + Sync {
    /// Adjust `logits` in place for the next token, given the tokens
    /// `emitted` so far in this generation (excluding the prompt).
    fn apply(&self, logits: &mut [f32], emitted: &[u32]);
}

/// Whisper-compatible timestamp decoding rules: enforces initial timestamp,
/// timestamp/text alternation (timestamps appear in pairs except before EOS),
/// non-decreasing monotonicity, and Whisper's timestamp-vs-text probability
/// mass rule (`sum_prob(timestamps) > max_prob(text)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimestampRules {
    /// First timestamp token id (e.g. `<|0.00|>` = 50364 / 50365).
    pub timestamp_begin: u32,
    /// Optional inclusive upper bound of timestamp token ids (defaults to vocab end).
    pub timestamp_end: Option<u32>,
    /// EOS token id (`<|endoftext|>` = 50257).
    pub eos_id: u32,
    /// Optional `<|notimestamps|>` token id, always suppressed when timestamps are active.
    pub no_timestamps_id: Option<u32>,
    /// Optional maximum initial timestamp token id (e.g. `timestamp_begin + max_initial_timestamp_index`).
    pub max_initial_timestamp_id: Option<u32>,
    /// When `true`, enforce timestamp alternation/monotonicity; when `false`,
    /// suppress all timestamp tokens.
    pub enabled: bool,
}

/// Composable logit rule combining per-token logit bias, permanent and
/// first-token suppression, upper-bound suppression, and optional Whisper
/// timestamp rules.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SuppressAndTimestamp {
    /// Token ids permanently suppressed (`-inf`).
    pub suppress: Vec<u32>,
    /// Token ids suppressed on the first emitted token only.
    pub begin_suppress: Vec<u32>,
    /// Every token id strictly above this bound is suppressed.
    pub suppress_above: Option<u32>,
    /// Additive per-token logit bias applied before suppression.
    pub logit_bias: Vec<(u32, f32)>,
    /// Optional Whisper timestamp / no-timestamp alternation rules.
    pub timestamps: Option<TimestampRules>,
}

impl SuppressAndTimestamp {
    /// Standard no-timestamp Whisper suppress rule: permanent suppress list,
    /// begin-suppress list on the first emitted token, and suppression of all
    /// special/timestamp ids above `eos_id`.
    #[must_use]
    pub const fn no_timestamps(suppress: Vec<u32>, begin_suppress: Vec<u32>, eos_id: u32) -> Self {
        Self {
            suppress,
            begin_suppress,
            suppress_above: Some(eos_id),
            logit_bias: Vec::new(),
            timestamps: None,
        }
    }

    /// Timestamp-enabled Whisper suppress rule: permanent suppress list,
    /// begin-suppress list, and Whisper's timestamp alternation + monotonicity
    /// rules.
    #[must_use]
    pub const fn with_timestamps(
        suppress: Vec<u32>,
        begin_suppress: Vec<u32>,
        timestamps: TimestampRules,
    ) -> Self {
        Self {
            suppress,
            begin_suppress,
            suppress_above: None,
            logit_bias: Vec::new(),
            timestamps: Some(timestamps),
        }
    }
}

impl LogitRule for SuppressAndTimestamp {
    fn apply(&self, logits: &mut [f32], emitted: &[u32]) {
        for &(id, bias) in &self.logit_bias {
            if let Some(slot) = logits.get_mut(id as usize)
                && bias.is_finite()
                && bias != 0.0
            {
                *slot += bias;
            }
        }
        for &id in &self.suppress {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        if emitted.is_empty() {
            for &id in &self.begin_suppress {
                if let Some(slot) = logits.get_mut(id as usize) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(above) = self.suppress_above {
            let start = (above as usize).saturating_add(1).min(logits.len());
            for slot in &mut logits[start..] {
                *slot = f32::NEG_INFINITY;
            }
        }
        let Some(ts) = &self.timestamps else {
            return;
        };
        let ts_start = (ts.timestamp_begin as usize).min(logits.len());
        let ts_end_excl = ts
            .timestamp_end
            .map_or(logits.len(), |e| (e as usize).saturating_add(1).min(logits.len()));
        if !ts.enabled {
            for slot in &mut logits[ts_start..ts_end_excl] {
                *slot = f32::NEG_INFINITY;
            }
            return;
        }
        if let Some(no_ts) = ts.no_timestamps_id
            && let Some(slot) = logits.get_mut(no_ts as usize)
        {
            *slot = f32::NEG_INFINITY;
        }
        let is_ts = |id: u32| id >= ts.timestamp_begin && ts.timestamp_end.is_none_or(|e| id <= e);
        if emitted.is_empty() {
            // First emitted token must be a timestamp (within optional max initial bound).
            for slot in &mut logits[..ts_start] {
                *slot = f32::NEG_INFINITY;
            }
            for slot in &mut logits[ts_end_excl..] {
                *slot = f32::NEG_INFINITY;
            }
            if let Some(max_init) = ts.max_initial_timestamp_id {
                let cut = (max_init as usize).saturating_add(1).min(ts_end_excl);
                for slot in &mut logits[cut..ts_end_excl] {
                    *slot = f32::NEG_INFINITY;
                }
            }
            return;
        }
        let last_was_ts = emitted.last().is_some_and(|&id| is_ts(id));
        let penultimate_was_ts = emitted.len() < 2 || is_ts(emitted[emitted.len() - 2]);
        if last_was_ts {
            if penultimate_was_ts {
                // Two timestamps in a row (or the initial opening timestamp):
                // next token must be non-timestamp (text).
                for slot in &mut logits[ts_start..ts_end_excl] {
                    *slot = f32::NEG_INFINITY;
                }
            } else {
                // Text followed by a closing timestamp: next token must be
                // either an opening timestamp or EOS.
                for (i, slot) in logits[..ts_start].iter_mut().enumerate() {
                    if u32::try_from(i).ok() != Some(ts.eos_id) {
                        *slot = f32::NEG_INFINITY;
                    }
                }
            }
        }
        // Monotonicity: timestamps never go backward; a closing timestamp inside
        // an open segment must be strictly greater than the opening timestamp.
        if let Some(max_ts) = emitted.iter().copied().filter(|&id| is_ts(id)).max() {
            let min_allowed_ts = if last_was_ts && !penultimate_was_ts {
                max_ts
            } else {
                max_ts.saturating_add(1)
            };
            let cut = (min_allowed_ts as usize).min(ts_end_excl);
            for slot in &mut logits[ts_start..cut] {
                *slot = f32::NEG_INFINITY;
            }
        }
        // Probability-mass rule: if total probability of timestamps exceeds
        // the maximum probability of any non-timestamp token, suppress text.
        let max_all = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_all.is_finite() {
            let max_text = logits[..ts_start].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ts_sum: f64 = logits[ts_start..ts_end_excl]
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| f64::from(v - max_all).exp())
                .sum();
            if max_text.is_finite() && ts_sum > 0.0 && ts_sum.ln() > f64::from(max_text - max_all) {
                for slot in &mut logits[..ts_start] {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Sampling knobs for one generation. `temperature == 0` means greedy; the
/// argmax stays on-device only while nothing alters or scores the pick —
/// no logit adjustment (penalties, bias), no suppression, no
/// log-probability asked for. An altered greedy pick reads the row back:
/// penalties and bias adjust the logits first, then suppression and any
/// constraint veto ids outright. Every breadth knob defaults off, and at
/// the defaults the pick is byte-identical to the plain
/// temperature/top-k/top-p sampler (greedy and seeded-sampled alike): the
/// adjustment is a borrow, not a rewrite, when nothing is on.
#[derive(Debug, Clone)]
pub struct SamplerOptions {
    /// 0 = greedy; higher flattens the distribution. Must be finite and >= 0.
    pub temperature: f32,
    /// Nucleus mass in (0, 1]: sample only from the smallest prefix of
    /// probability-sorted candidates whose mass reaches this.
    pub top_p: f32,
    /// Candidate-set cap applied before top-p (>= 1).
    pub top_k: usize,
    /// RNG seed: the same (options, logits, seed) always picks the same token.
    pub seed: u64,
    /// Min-p in [0, 1]: drop candidates whose probability is below this
    /// share of the top candidate's (llama.cpp's `min_p`). 0 = off. Applied
    /// inside the nucleus, after top-p; greedy is unaffected (the top
    /// candidate always survives).
    pub min_p: f32,
    /// Repetition penalty (llama.cpp/HF): a token in the recent window has
    /// a positive logit divided by this and a negative one multiplied by
    /// it, once however often it appears. 1 = off; must be finite and > 0.
    pub repetition_penalty: f32,
    /// How many trailing history tokens the penalties look at (the prompt
    /// and the tokens generated so far). 0 = the whole history.
    pub repeat_last_n: usize,
    /// Frequency penalty (OpenAI): subtract this times a token's count in
    /// the window. 0 = off; finite (the serving surfaces hold it to
    /// OpenAI's [-2, 2]).
    pub frequency_penalty: f32,
    /// Presence penalty (OpenAI): subtract this once from any token that
    /// appears in the window at all. 0 = off; finite.
    pub presence_penalty: f32,
    /// Per-token logit bias (OpenAI's `logit_bias`), added after the
    /// penalties. Empty = off. A repeated id sums; an id outside the
    /// vocabulary is ignored, as is a bias of exactly 0.
    pub logit_bias: Vec<(u32, f32)>,
    /// Ids never emitted (Whisper's suppress list). Suppression is an
    /// absolute veto: it wins over a constraint's legal set and over EOS,
    /// so suppressing every id (or EOS, for a loop that must end) is the
    /// caller's error and is reported at the pick.
    pub suppress: Vec<u32>,
    /// Ids suppressed for the first emitted token only (Whisper's
    /// begin-suppress list).
    pub begin_suppress: Vec<u32>,
    /// Every id above this is suppressed — a special-token range past the
    /// text vocabulary (Whisper: everything past EOS).
    pub suppress_above: Option<u32>,
    /// Report each picked token's log-probability (full softmax over the
    /// raw row, before suppression or logit adjustment) in
    /// [`Generated::logprobs`]. Costs a vocabulary readback per token, so
    /// it is off unless asked for.
    pub logprobs: bool,
    /// Optional composable [`LogitRule`] processors applied after penalties
    /// and `logit_bias`, before suppression and sampling / argmax. Empty = off.
    pub logit_rules: Vec<Arc<dyn LogitRule>>,
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: DEFAULT_TOP_K,
            seed: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logit_bias: Vec::new(),
            suppress: Vec::new(),
            begin_suppress: Vec::new(),
            suppress_above: None,
            logprobs: false,
            logit_rules: Vec::new(),
        }
    }
}

impl SamplerOptions {
    /// Greedy decoding (temperature 0) — the parity-gate configuration.
    #[must_use]
    pub fn greedy() -> Self {
        Self::default()
    }

    /// Whether any suppression is set.
    #[must_use]
    pub fn suppresses(&self) -> bool {
        !self.suppress.is_empty() || !self.begin_suppress.is_empty() || self.suppress_above.is_some()
    }

    /// Whether `id` is suppressed; `first` is the generation's first
    /// emitted token, the only one [`Self::begin_suppress`] applies to.
    #[must_use]
    pub fn suppressed(&self, id: u32, first: bool) -> bool {
        self.suppress.contains(&id)
            || (first && self.begin_suppress.contains(&id))
            || self.suppress_above.is_some_and(|above| id > above)
    }

    fn validate(&self) {
        assert!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "sampler: temperature must be finite and >= 0, got {}",
            self.temperature
        );
        assert!(
            self.top_p > 0.0 && self.top_p <= 1.0,
            "sampler: top_p must be in (0, 1], got {}",
            self.top_p
        );
        assert!(self.top_k >= 1, "sampler: top_k must be >= 1");
        assert!(
            (0.0..=1.0).contains(&self.min_p),
            "sampler: min_p must be in [0, 1], got {}",
            self.min_p
        );
        assert!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0,
            "sampler: repetition_penalty must be finite and > 0, got {}",
            self.repetition_penalty
        );
        assert!(
            self.frequency_penalty.is_finite() && self.presence_penalty.is_finite(),
            "sampler: frequency/presence penalties must be finite, got {} / {}",
            self.frequency_penalty,
            self.presence_penalty
        );
        assert!(
            self.logit_bias.iter().all(|&(_, b)| b.is_finite()),
            "sampler: logit bias values must be finite"
        );
    }

    /// Whether any knob rewrites the logits before the pick (penalties,
    /// bias, or composable logit rules; min-p only truncates the sampled
    /// nucleus). An adjusting greedy pick cannot use the on-device argmax or
    /// a best-only head.
    #[must_use]
    pub fn adjusts_logits(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
            || self.logit_bias.iter().any(|&(_, b)| b != 0.0)
            || !self.logit_rules.is_empty()
    }

    /// Whether the penalties need the sequence history kept.
    fn penalizes(&self) -> bool {
        self.repetition_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0
    }
}

/// The logits the pick actually sees: `logits` itself (borrowed, untouched)
/// when no adjustment is on, else a copy with the penalties and bias
/// applied. `history` is the prompt plus the tokens generated so far; the
/// penalties look at its last `repeat_last_n` tokens (all of it when that
/// is 0). Order: repetition first (multiplicative), then the additive
/// frequency/presence penalties, then logit bias — llama.cpp's chain.
fn adjusted_logits<'a>(logits: &'a [f32], opts: &SamplerOptions, history: &[u32]) -> Cow<'a, [f32]> {
    adjusted_logits_with_emitted(logits, opts, history, &[])
}

fn adjusted_logits_with_emitted<'a>(
    logits: &'a [f32],
    opts: &SamplerOptions,
    history: &[u32],
    emitted: &[u32],
) -> Cow<'a, [f32]> {
    if !opts.adjusts_logits() {
        return Cow::Borrowed(logits);
    }
    let mut v = logits.to_vec();
    if opts.penalizes() && !history.is_empty() {
        let window = if opts.repeat_last_n == 0 {
            history
        } else {
            &history[history.len().saturating_sub(opts.repeat_last_n)..]
        };
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &id in window {
            *counts.entry(id).or_insert(0) += 1;
        }
        for (&id, &count) in &counts {
            let Some(slot) = v.get_mut(id as usize) else { continue };
            if opts.repetition_penalty != 1.0 {
                *slot = if *slot > 0.0 {
                    *slot / opts.repetition_penalty
                } else {
                    *slot * opts.repetition_penalty
                };
            }
            // count is a window length, far inside f32's exact integers.
            #[allow(clippy::cast_precision_loss)]
            let n = count as f32;
            *slot -= opts.frequency_penalty * n + opts.presence_penalty;
        }
    }
    for &(id, bias) in &opts.logit_bias {
        if let Some(slot) = v.get_mut(id as usize) {
            *slot += bias;
        }
    }
    for rule in &opts.logit_rules {
        rule.apply(&mut v, emitted);
    }
    Cow::Owned(v)
}

/// PCG-XSH-RR 32 (O'Neill): a tiny deterministic RNG so sampling is
/// reproducible from a seed without pulling in a rand dependency.
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    const MULT: u64 = 6_364_136_223_846_793_005;

    #[must_use]
    pub const fn new(seed: u64) -> Self {
        // Fixed stream; the standard seeding dance (advance, add, advance).
        let mut rng = Self {
            state: 0,
            inc: (54 << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    pub const fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(self.inc);
        // The low 32 bits are the output word; the mask makes that explicit.
        let xorshifted = ((((old >> 18) ^ old) >> 27) & 0xFFFF_FFFF) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform in [0, 1) with 24 bits of mantissa.
    pub fn next_f32(&mut self) -> f32 {
        // 24 random bits scaled by 2^-24: both factors are exact in f32.
        f32_from_u32(self.next_u32() >> 8) * (1.0 / 16_777_216.0)
    }
}

/// Sample a token id from raw logits with temperature + top-k + top-p.
/// Pure and deterministic given (logits, opts, rng state). `temperature == 0`
/// callers should use [`argmax_id`] instead (asserted here).
///
/// # Panics
///
/// As [`sample_id_filtered`]: an invalid `opts` (non-finite or negative
/// temperature, `top_p` outside `(0, 1]`, `top_k` of 0), empty logits or
/// more than the readback bound of them, or a temperature of 0. The
/// unfiltered candidate set is never empty, so the unwrap here cannot fail.
#[must_use]
pub fn sample_id(logits: &[f32], opts: &SamplerOptions, rng: &mut Pcg32) -> u32 {
    sample_id_with_history(logits, opts, &[], rng)
}

/// [`sample_id`] with the sequence history the penalties look at (the
/// prompt plus the tokens generated so far). Min-p and logit bias apply
/// with or without a history; the penalties are inert without one.
#[must_use]
pub fn sample_id_with_history(logits: &[f32], opts: &SamplerOptions, history: &[u32], rng: &mut Pcg32) -> u32 {
    sample_filtered_history(logits, opts, history, rng, |_| true)
        .expect("an unfiltered candidate set is never empty")
}

/// [`sample_id`] restricted to the ids `allowed` accepts — the constrained
/// sampling path.
///
/// The filter is applied **inside** the top-k candidate set, so a constraint
/// costs at most `top_k` grammar tests per token rather than one per
/// vocabulary entry, and the nucleus is renormalized over what survives.
/// That keeps the draw a proper sample from the restricted distribution
/// instead of sample-then-reject, which would quietly bias toward whatever
/// the grammar happens to permit. `None` means the grammar rejected every
/// candidate in the top-k; callers widen the search from there.
///
/// # Panics
///
/// When `opts` is invalid (non-finite or negative temperature, `top_p`
/// outside `(0, 1]`, `top_k` of 0), when `logits` is empty or longer than
/// the readback bound, or when `temperature` is 0 — that is the
/// [`argmax_id`] path.
#[must_use]
pub fn sample_id_filtered(
    logits: &[f32],
    opts: &SamplerOptions,
    rng: &mut Pcg32,
    allowed: impl Fn(u32) -> bool,
) -> Option<u32> {
    sample_filtered_history(logits, opts, &[], rng, allowed)
}

fn sample_filtered_history(
    logits: &[f32],
    opts: &SamplerOptions,
    history: &[u32],
    rng: &mut Pcg32,
    allowed: impl Fn(u32) -> bool,
) -> Option<u32> {
    let adjusted = adjusted_logits(logits, opts, history);
    sample_from_adjusted(&adjusted, opts, rng, allowed)
}

fn sample_from_adjusted(
    adjusted: &[f32],
    opts: &SamplerOptions,
    rng: &mut Pcg32,
    allowed: impl Fn(u32) -> bool,
) -> Option<u32> {
    opts.validate();
    assert!(!adjusted.is_empty(), "sample_id: empty logits");
    assert!(
        adjusted.len() <= VOCAB_READBACK_BOUND,
        "sample_id: vocab {} exceeds the readback bound",
        adjusted.len()
    );
    assert!(
        opts.temperature > 0.0,
        "sample_id: temperature 0 is the argmax path"
    );

    let (idx, probs) = nucleus_from_adjusted(adjusted, opts, allowed)?;
    let chosen = draw(&idx, &probs, rng);
    assert!(
        (chosen as usize) < adjusted.len(),
        "sampled id out of the vocab"
    );
    Some(chosen)
}

/// Draw from a (possibly unnormalised) candidate distribution by
/// cumulative walk; one `next_f32`.
fn draw(idx: &[u32], probs: &[f32], rng: &mut Pcg32) -> u32 {
    let mass: f32 = probs.iter().sum();
    let mut u = rng.next_f32() * mass;
    let mut chosen = idx[idx.len() - 1]; // fallback: rounding can leave u > 0 at the end
    for (i, &p) in probs.iter().enumerate() {
        if u < p {
            chosen = idx[i];
            break;
        }
        u -= p;
    }
    chosen
}

/// The exact distribution [`sample_id_filtered`] draws from: the nucleus
/// candidates and their (unnormalised, nucleus-mass-summing) probabilities.
/// `None` when `allowed` leaves no candidate.
fn nucleus(
    logits: &[f32],
    opts: &SamplerOptions,
    history: &[u32],
    allowed: impl Fn(u32) -> bool,
) -> Option<(Vec<u32>, Vec<f32>)> {
    // Penalties/bias first: the candidate set is the top-k of the adjusted
    // row, so a bias can promote a token into it and a penalty demote one
    // out. At the defaults this is the row itself, borrowed.
    let adjusted = adjusted_logits(logits, opts, history);
    nucleus_from_adjusted(&adjusted, opts, allowed)
}

fn nucleus_from_adjusted(
    logits: &[f32],
    opts: &SamplerOptions,
    allowed: impl Fn(u32) -> bool,
) -> Option<(Vec<u32>, Vec<f32>)> {
    // Top-k prefilter: O(vocab) partial select, then sort just the candidates.
    let k = opts.top_k.min(logits.len());
    let by_logit_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]);
    let mut idx = top_k_desc(logits, k);
    idx.sort_unstable_by(by_logit_desc);
    idx.retain(|&i| logits[i as usize].is_finite() && allowed(i));
    if idx.is_empty() {
        return None;
    }

    // Temperature softmax over the candidates (max-subtracted: never overflows).
    let max_logit = logits[idx[0] as usize];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i as usize] - max_logit) / opts.temperature).exp())
        .collect();
    let total: f32 = probs.iter().sum();
    debug_assert!(total > 0.0, "softmax mass must be positive");
    for p in &mut probs {
        *p /= total;
    }

    // Nucleus: keep the smallest probability-sorted prefix with mass >= top_p
    // (probs are already descending because idx is logit-sorted).
    let mut cut = probs.len();
    let mut mass = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        mass += p;
        if mass >= opts.top_p {
            cut = i + 1;
            break;
        }
    }
    // Min-p: also drop every candidate under this share of the top
    // candidate's probability (probs descend, so it is a second prefix cut).
    if opts.min_p > 0.0 {
        let floor = opts.min_p * probs[0];
        cut = cut.min(probs.iter().take_while(|&&p| p >= floor).count());
    }
    debug_assert!(cut >= 1, "nucleus must keep at least the top token");

    probs.truncate(cut);
    idx.truncate(cut);
    Some((idx, probs))
}

/// The ids of the `k` largest logits (ties to the lower id), unordered.
/// A small `k` (every sampler's top-k) takes one pass with a `k`-slot
/// floor: most of a ~250k vocabulary is rejected by one comparison, where
/// a select over a materialized id vector costs ~2 ms a token.
fn top_k_desc(logits: &[f32], k: usize) -> Vec<u32> {
    let vocab = u32::try_from(logits.len()).expect("vocab size fits u32");
    let by_logit_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b));
    if k == 0 {
        return Vec::new();
    }
    if k > 256 || k >= logits.len() {
        let mut idx: Vec<u32> = (0..vocab).collect();
        if k < idx.len() {
            idx.select_nth_unstable_by(k - 1, by_logit_desc);
            idx.truncate(k);
        }
        return idx;
    }
    // Sorted descending; `floor` is the k-th best so far.
    let mut top: Vec<u32> = (0..u32::try_from(k).expect("k fits u32")).collect();
    top.sort_unstable_by(by_logit_desc);
    let mut floor = logits[top[k - 1] as usize];
    for (i, &v) in logits.iter().enumerate().skip(k) {
        if v.total_cmp(&floor).is_le() {
            continue; // equal: the lower id already holds the slot
        }
        let i = u32::try_from(i).expect("id fits u32");
        let at = top.partition_point(|&j| logits[j as usize].total_cmp(&v).is_ge());
        top.insert(at, i);
        top.pop();
        floor = logits[top[k - 1] as usize];
    }
    top
}

/// The highest-logit id `allowed` accepts, or `None` when it accepts none.
///
/// Two-stage on purpose: the legal token is essentially always among the
/// strongest few hundred, and `select_nth` is linear where a full sort of a
/// ~150k vocabulary is not. The tail is only sorted when the head had
/// nothing, which in practice means a grammar that has painted the model
/// into a corner.
///
/// # Panics
///
/// Only on an internal invariant that cannot fail: the vocabulary size is
/// converted to `u32` for the ids.
#[must_use]
pub fn best_allowed(logits: &[f32], allowed: impl Fn(u32) -> bool) -> Option<u32> {
    /// Head width for the first stage.
    const PROBE: usize = 512;

    // Ties to the lower id, as the sampler's candidate order and a plain
    // argmax scan do — a greedy pick must not depend on sort internals.
    let by_logit_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b));
    let vocab = u32::try_from(logits.len()).expect("vocab size fits u32");
    let mut idx: Vec<u32> = (0..vocab).collect();
    if idx.len() > PROBE {
        idx.select_nth_unstable_by(PROBE - 1, by_logit_desc);
        let (head, tail) = idx.split_at_mut(PROBE);
        head.sort_unstable_by(by_logit_desc);
        if let Some(&hit) = head.iter().find(|&&i| allowed(i)) {
            return Some(hit);
        }
        tail.sort_unstable_by(by_logit_desc);
        return tail.iter().copied().find(|&i| allowed(i));
    }
    idx.sort_unstable_by(by_logit_desc);
    idx.into_iter().find(|&i| allowed(i))
}

/// `log softmax(logits)[i]`, accumulated in f64: the log-probability
/// [`Generated::logprobs`] reports, and what teacher forcing scores by.
#[must_use]
pub fn log_softmax_at(logits: &[f32], i: usize) -> f32 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = logits.iter().map(|v| f64::from(v - m).exp()).sum();
    (f64::from(logits.get(i).copied().unwrap_or(f32::NEG_INFINITY) - m) - z.ln()) as f32
}

/// Prompt tokens fed per prefill call.
///
/// The default 1024 keeps the peak `SwiGLU` activation
/// (`3 · chunk · intermediate · 4 B`) near 200 MiB on the 27B — the number
/// the accelerator reserve in mummu-serve is derived from, so the two must
/// move together (`mummu_schedule::choices::MemModel` is the formula).
///
/// A graph on an accelerator reads a prompt in narrower pieces still when
/// its memory asks for it.
#[must_use]
pub fn prefill_chunk_len() -> usize {
    1024
}

/// A caller's standing request to stop a generation it no longer wants.
///
/// Raised once — its client hung up — from anywhere ([`Self::cancel`]: any
/// thread, a `Drop`), and read wherever a generation can stop: before every
/// forward of [`generate_loop`] (through [`Cancellable`]) and at every node
/// of a batch admission's prefill
/// ([`crate::batch::Admission::cancel`]). A caller waiting on something else
/// in the meantime awaits [`Self::cancelled`] beside it.
///
/// A flag, not a dropped future, because the stretches it has to interrupt
/// do not await: a chunked prefill is minutes of blocking compute on a split
/// 27B, and a batch admits on a thread of its own.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<Raised>);

#[derive(Debug, Default)]
struct Raised {
    flag: Arc<AtomicBool>,
    waiters: tokio::sync::Notify,
}

impl Cancel {
    /// Raise it. Raising it again does nothing.
    pub fn cancel(&self) {
        if !self.0.flag.swap(true, Ordering::SeqCst) {
            self.0.waiters.notify_waiters();
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.0.flag.load(Ordering::SeqCst)
    }

    /// The flag itself, for a stretch that asks it at its own checkpoints
    /// ([`crate::init::stoppable`]): a prompt handed over whole still ends
    /// at the next node once this is raised.
    pub(crate) fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.0.flag)
    }

    /// Resolves once it is raised — at once, if it already was.
    pub async fn cancelled(&self) {
        let mut notified = std::pin::pin!(self.0.waiters.notified());
        // Registered before the flag is read, so a raise in between still
        // wakes this waiter: `notify_waiters` reaches registered ones only.
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// A generation's caller, as [`generate_loop`] sees it.
///
/// Told each token it accepts ([`Self::token`]), and asked before every
/// forward — each prefill chunk and each decode step — whether the answer
/// is still wanted ([`Self::abandoned`]). Any `FnMut(u32) -> ControlFlow<()>`
/// is one that always wants it; [`Cancellable`] adds a [`Cancel`] to one.
pub trait OnToken {
    /// One accepted token; `Break` stops the generation before its next
    /// forward ([`Finish::Cancelled`]).
    fn token(&mut self, id: u32) -> ControlFlow<()>;

    /// The answer is no longer wanted: the generation stops before its next
    /// forward ([`Finish::Cancelled`]). Asked mid-prompt too, which is the
    /// point — a long prompt's prefill is the longest stretch of a
    /// generation with no token to answer `Break` to.
    fn abandoned(&self) -> bool {
        false
    }
}

impl<F: FnMut(u32) -> ControlFlow<()>> OnToken for F {
    fn token(&mut self, id: u32) -> ControlFlow<()> {
        self(id)
    }
}

/// `on_token`, abandoned once `cancel` is raised.
pub struct Cancellable<'a, F> {
    pub on_token: F,
    pub cancel: &'a Cancel,
}

impl<F: FnMut(u32) -> ControlFlow<()>> OnToken for Cancellable<'_, F> {
    fn token(&mut self, id: u32) -> ControlFlow<()> {
        (self.on_token)(id)
    }

    fn abandoned(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

/// Why a generation stopped — what a client is told as ollama's
/// `done_reason` or `OpenAI`'s `finish_reason`.
///
/// One enum for both decode drivers. [`generate_loop`] never reports
/// [`Self::Context`] (it has no ceiling of its own), and a batch
/// ([`crate::batch`]) reports [`Self::Cancelled`] only for an admission
/// abandoned during its prefill (a sequence cancelled later just leaves).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// It picked an end-of-sequence id (not emitted).
    Eos,
    /// It emitted its `max_tokens`.
    Length,
    /// Its constraint's value closed.
    Complete,
    /// It reached the model's context.
    Context,
    /// Its caller stopped it: `on_token` returned `Break` or was abandoned
    /// ([`OnToken::abandoned`]), or its batch admission was
    /// ([`crate::batch::Admission::cancel`]).
    Cancelled,
}

/// What [`generate_loop`] decoded: the emitted ids, and why it stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct Generated {
    pub ids: Vec<u32>,
    /// Each emitted token's log-probability, parallel to `ids`, when
    /// [`SamplerOptions::logprobs`] asked for them (empty otherwise). A
    /// generation that ended on EOS carries one further entry: EOS's own.
    pub logprobs: Vec<f32>,
    pub finish: Finish,
}

/// The shared decode driver: prefill via `step` (in chunks — see
/// [`prefill_chunk_len`]), then one token per iteration.
///
/// Emits each accepted token through `on_token`; a `Break` return cancels
/// cooperatively *before* the next forward, and so does the `max_tokens`-th
/// token (its logits would never be read). An `on_token` that is abandoned
/// ([`OnToken::abandoned`]) cancels before the next forward too, a prefill
/// chunk included — with no ids, when the prompt never finished. EOS is
/// never emitted. The result says which of these stopped it (see
/// [`Finish`]).
///
/// `step(new_ids, past, need_logits)` advances the cache; it must return
/// `Some([1, vocab] logits)` for the last position whenever `need_logits`
/// is true, and MAY return `None` when it is false — the non-final chunks
/// of a chunked prefill, where a computed head projection is a throwaway
/// (~68 ms/token of host head on the 27B, once per chunk). Models plug in
/// via `CausalLm::forward` / `CausalLm::forward_advance`.
///
/// `constraint`, when present, decides which ids may be emitted (see
/// [`crate::constrain`]). It also owns the stop condition: EOS is suppressed
/// until the constrained value is complete, and the loop ends the moment it
/// is. The sampler's own suppression ([`SamplerOptions::suppress`] and
/// friends) vetoes ids whatever the constraint says, and
/// [`SamplerOptions::logprobs`] reports each pick's log-probability.
///
/// # Errors
///
/// A message when a device readback (the on-device argmax or the logit row)
/// fails, when the argmax returns an id outside the vocabulary — the NaN /
/// numeric-collapse signature — or when the constraint rejects every token
/// in the vocabulary.
///
/// # Panics
///
/// When `opts` is invalid (see [`sample_id_filtered`]), `prompt_ids` is
/// empty, `max_tokens` is 0, or `step` returns `None` for a call that asked
/// for logits. The vocabulary width is also converted to `u32`, which
/// cannot fail for any model this crate loads.
pub async fn generate_loop(
    step: impl FnMut(&[u32], usize, bool) -> Option<Tensor<2>>,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    is_eos: impl Fn(u32) -> bool,
    on_token: impl OnToken,
    constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    generate_loop_from(step, prompt_ids, 0, prefill_chunk_len(), max_tokens, opts, is_eos, on_token, constraint).await
}

/// What a decode step hands [`generate_loop_from`]: the last position's
/// `[1, vocab]` logits and, when the step already read it back, their
/// argmax (a greedy pick then costs no launch or readback of its own).
pub struct StepOut {
    pub logits: Tensor<2>,
    pub argmax: Option<u32>,
}

impl From<Tensor<2>> for StepOut {
    fn from(logits: Tensor<2>) -> Self {
        Self { logits, argmax: None }
    }
}

/// [`generate_loop`] over a cache that already holds the prompt's first
/// `start` positions (a resumed prefill, [`crate::reuse`]): the prefill
/// runs `prompt_ids[start..]` only, `chunk` tokens at once.
/// `start < prompt_ids.len()`.
///
/// # Errors
/// As [`generate_loop`].
///
/// # Panics
/// As [`generate_loop`], and when `start` is not before the prompt's end.
#[allow(clippy::too_many_arguments)]
pub async fn generate_loop_from<S: Into<StepOut>>(
    mut step: impl FnMut(&[u32], usize, bool) -> Option<S>,
    prompt_ids: &[u32],
    start: usize,
    chunk: usize,
    max_tokens: usize,
    opts: &SamplerOptions,
    is_eos: impl Fn(u32) -> bool,
    mut on_token: impl OnToken,
    mut constraint: Option<&mut dyn Constraint>,
) -> Result<Generated, String> {
    assert!(start < prompt_ids.len(), "generate_loop_from: nothing left to prefill");
    opts.validate();
    assert!(!prompt_ids.is_empty(), "generate_loop: empty prompt");
    assert!(max_tokens >= 1, "generate_loop: max_tokens must be >= 1");

    let mut picker = Picker::new(opts);
    picker.seed_history(prompt_ids);
    // A constraint may turn the best token down and ask for the next.
    let best = picker.reads_best_only() && constraint.is_none();
    let mut step = |ids: &[u32], past: usize, need: bool| {
        let _best = BestOnly::carry(best);
        step(ids, past, need)
    };
    let StepOut { mut logits, mut argmax } = {
        let _s = crate::prof::scope("prefill");
        // Chunked prefill: feeding the prompt in slices bounds the widest
        // live activation at [chunk, intermediate] instead of
        // [prompt, intermediate] — on the 27B that turns an ~816 MiB
        // accelerator reserve into ~214 MiB, which is two to three more
        // resident layers, every token, forever. Exact by the same invariant
        // the caches are tested on (prefill+decode ≡ full forward): the KV
        // cat, the conv window and the DeltaNet state all carry across
        // calls. Non-final chunks advance with `need_logits = false`, so a
        // model with a skip-head mode never computes their throwaway
        // lm_head projections (the 27B's host head is ~68 ms per chunk).
        let mut done = start;
        let mut last = None;
        while done < prompt_ids.len() {
            // Each chunk of a long prompt is minutes of blocking compute on a
            // split model, with no token for `on_token` to break on.
            if on_token.abandoned() {
                return Ok(Generated {
                    ids: Vec::new(),
                    logprobs: Vec::new(),
                    finish: Finish::Cancelled,
                });
            }
            let end = done.saturating_add(chunk).min(prompt_ids.len());
            let is_final = end == prompt_ids.len();
            let out = step(&prompt_ids[done..end], done, is_final);
            if is_final {
                last = Some(out.expect("step must return logits when need_logits is true"));
            }
            done = end;
        }
        last.expect("non-empty prompt").into()
    };
    let mut out: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut logprobs: Vec<f32> = Vec::new();
    // The position the picked token is fed at.
    let mut past = prompt_ids.len();
    let finish = loop {
        let vocab = u32::try_from(logits.dims()[1]).expect("vocab size fits u32");
        // This span crosses an await, so it must not hold a scope guard
        // (thread-local stack; the future may resume on another worker) —
        // timed by hand and attributed with `record` instead. It is also
        // where every enqueued-but-unfinished GPU op comes due: the readback
        // is the sync point, so GPU-side FFN time surfaces HERE, not in the
        // scopes that enqueued it.
        let readback_started = std::time::Instant::now();
        let (next, lp) = picker
            .pick_scored(logits, argmax, constraint.as_deref(), past, &is_eos)
            .await?;
        crate::prof::record("logits_readback+sample", readback_started.elapsed());
        // A GPU argmax over NaN logits can return an out-of-range sentinel
        // (observed: exactly `vocab` on f16 numeric collapse) — fail loudly
        // instead of emitting garbage ids the tokenizer silently drops.
        if next >= vocab {
            return Err(format!(
                "decode step {past}: id {next} is outside the {vocab}-token vocab — NaN logits / numeric collapse on this backend?"
            ));
        }
        if is_eos(next) {
            if let Some(lp) = lp {
                logprobs.push(lp);
            }
            break Finish::Eos;
        }
        out.push(next);
        if let Some(lp) = lp {
            logprobs.push(lp);
        }
        picker.note(next);
        if let Some(c) = constraint.as_deref_mut() {
            c.accept(next);
        }
        if on_token.token(next).is_break() || on_token.abandoned() {
            break Finish::Cancelled;
        }
        // The constrained value closed. Nothing after it can belong to the
        // value, and letting the model free-associate past the last brace
        // costs a full token of decode per word of it.
        if constraint
            .as_deref()
            .is_some_and(super::constrain::Constraint::is_complete)
        {
            break Finish::Complete;
        }
        // The budget is spent. Stopping HERE, before the step, is what saves
        // a whole forward: its logits would never be read (a token on the
        // 27B; a batch retires the sequence at the same point).
        if out.len() == max_tokens {
            break Finish::Length;
        }
        // Cooperative yield: a CPU-backend decode is a long stretch of
        // blocking compute between awaits, and without this a single
        // generation would monopolize its worker for the whole request.
        yield_if_runtime().await;
        StepOut { logits, argmax } = {
            let _s = crate::prof::scope("step");
            step(&[next], past, true).expect("step must return logits when need_logits is true").into()
        };
        past += 1;
    };
    debug_assert!(out.len() <= max_tokens);
    Ok(Generated { ids: out, logprobs, finish })
}

/// Yield to the runtime when there is one. A synchronous caller driving
/// the loop through `pollster::block_on` (Whisper's transcript) has no
/// runtime to yield to, and `tokio::task::yield_now` panics there.
async fn yield_if_runtime() {
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::yield_now().await;
    }
}

thread_local! {
    /// (drafted, kept) over this thread's speculative passes.
    pub(crate) static SPEC_STATS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Draft windows the MTP drafter proposed (the rest were n-gram).
    pub(crate) static SPEC_MTP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Summed log-probability shortfall of drafts kept by lossy acceptance.
    pub(crate) static SPEC_REGRET: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// Nats of log-probability given up, summed over the drafts lossy
/// acceptance kept on this thread since the last call (0 when exact);
/// resets.
pub fn take_spec_regret() -> f64 {
    SPEC_REGRET.with(|c| c.replace(0.0))
}

/// Draft windows the MTP drafter proposed on this thread since the last
/// call; resets.
pub fn take_mtp_windows() -> usize {
    SPEC_MTP.with(|c| c.replace(0))
}

/// (drafted, kept) tokens over this thread's speculative passes since the
/// last call; resets. The acceptance a bench or probe reports.
pub fn take_spec_stats() -> (usize, usize) {
    SPEC_STATS.with(|c| c.replace((0, 0)))
}

/// What emitting one accepted token decided.
enum Emit {
    Go,
    Stop(Finish),
}

/// Emit `id` (already checked against the vocabulary): EOS stops without
/// emitting, then the callback, then the budget — [`generate_loop`]'s rules.
fn emit(
    id: u32,
    out: &mut Vec<u32>,
    history: &mut Vec<u32>,
    on_token: &mut impl OnToken,
    is_eos: &impl Fn(u32) -> bool,
    max_tokens: usize,
) -> Emit {
    if is_eos(id) {
        return Emit::Stop(Finish::Eos);
    }
    out.push(id);
    history.push(id);
    if on_token.token(id).is_break() || on_token.abandoned() {
        return Emit::Stop(Finish::Cancelled);
    }
    if out.len() == max_tokens {
        return Emit::Stop(Finish::Length);
    }
    Emit::Go
}

/// One ordinary (unrecorded) forward, protected as the recorded step is
/// (#239): the device is asked before anything is picked from what it says
/// — a failed allocation reports nothing by itself — and when the card had
/// no memory for it, the cache goes, room is freed beside the weights
/// ([`CausalLm::make_room_after_failure`](crate::models::CausalLm::make_room_after_failure)),
/// `rebuild` (every token the cache held before this forward) is read
/// again and the forward runs once more, up to `TRIES` times in all. No
/// token is lost or repeated: nothing is emitted from a forward that did
/// not land, and the retry sees the same history. The price is the wait
/// for the device a token, which the recorded step already pays; several
/// chats at once share that wait, as they share the card.
///
/// # Panics
/// With the forward's own failure when it is not a missing allocation, or
/// when no try lands.
pub(crate) fn secured<M: crate::models::CausalLm + ?Sized, R>(
    model: &M,
    device: &burn::tensor::Device,
    cache: &mut M::Cache,
    rebuild: &[u32],
    mut f: impl FnMut(&mut M::Cache) -> R,
) -> R {
    use crate::onboard::place::{TRIES, attempt, short_of_memory};
    let mut left = TRIES;
    loop {
        left -= 1;
        let e = match attempt(device, || f(cache)) {
            Ok(r) => return r,
            Err(e) => e,
        };
        assert!(left > 0 && short_of_memory(&e), "{e}");
        *cache = model.new_cache();
        let sent = model.make_room_after_failure();
        crate::backend::return_memory(device);
        crate::capture::say_again(1, sent, &e);
        // Read the chat again in the pieces a prompt is read in; a failure
        // here is the next try's to answer, so it is asked about the same
        // way and counted against the same tries.
        let mut at = 0;
        while at < rebuild.len() {
            let end = at.saturating_add(prefill_chunk_len()).min(rebuild.len());
            let ids = &rebuild[at..end];
            if let Err(e) = attempt(device, || model.forward_advance(ids, at, cache, device)) {
                assert!(left > 1 && short_of_memory(&e), "{e}");
                left -= 1;
                *cache = model.new_cache();
                let sent = model.make_room_after_failure();
                crate::backend::return_memory(device);
                crate::capture::say_again(1, sent, &e);
                at = 0;
                continue;
            }
            at = end;
        }
    }
}

/// The persisted-tune key for speculating on `M`: model type, vocabulary,
/// device and machine.
pub fn spec_key<M: crate::models::CausalLm + ?Sized>(model: &M, vocab: usize, device: &burn::tensor::Device) -> String {
    let ty = std::any::type_name::<M>().rsplit("::").next().unwrap_or("model");
    let tag = model.spec_tag();
    format!(
        "specdec-{ty}{tag}-{vocab}-{}-{}",
        format!("{device:?}").replace(|c: char| !c.is_ascii_alphanumeric(), ""),
        crate::persist::cpu_fingerprint()
    )
}

/// **The** decode driver for an unconstrained [`crate::models::CausalLm`]
/// generation: chunked prefill, then speculative decoding wherever it pays.
///
/// Each step a [`crate::spec::Drafter`] (prompt lookup) proposes up to `T`
/// tokens and the model verifies them in one
/// [`crate::models::CausalLm::forward_rows`] pass. Greedy keeps the
/// longest prefix that matches the per-row argmax plus the argmax after it,
/// so the output is the plain greedy output up to near ties: a pass over
/// several rows may round differently from one-row steps, and where two
/// tokens are about equally likely the other one can come out. Sampling keeps
/// draft `d` with probability `p(d)` under the sampler's exact (temperature,
/// top-k, top-p) distribution and on rejection samples `p` without `d`
/// renormalised — the standard speculative rule for a deterministic
/// drafter, which leaves the output distribution unchanged but for the same
/// rounding.
///
/// Rejected positions are rewound with [`crate::spec::SpecCache`]: a KV
/// cache is truncated; a recurrent state is restored from a snapshot and the
/// kept tokens are re-fed with the next pass (in the same forward as the
/// next window, so it costs rows, not passes).
///
/// `T` comes from [`crate::spec::Window`] in [`crate::spec::Mode::Auto`]:
/// measured acceptance against measured per-pass cost, persisted per model
/// × machine, 0 (plain decoding) when it does not pay. `MUMMU_AUTO=off`
/// turns it off, like every other automatic optimisation.
///
/// # Errors
///
/// As [`generate_loop`]: a failed readback or an out-of-vocabulary id.
///
/// # Panics
///
/// As [`generate_loop`]: invalid `opts`, an empty prompt, `max_tokens` 0.
pub async fn speculative_loop<M: crate::models::CausalLm + ?Sized>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &burn::tensor::Device,
    on_token: impl OnToken,
    mode: crate::spec::Mode,
) -> Result<Generated, String> {
    // Lossy acceptance only where auto chose it (and cached the choice).
    let accept = (mode == crate::spec::Mode::Auto).then_some(usize::MAX);
    speculative_loop_with(model, prompt_ids, max_tokens, opts, device, on_token, mode, accept).await
}

/// [`speculative_loop`] at acceptance setting `accept`
/// ([`crate::spec::ACCEPT_STEPS`]; 0 or `None` exact, `usize::MAX` the
/// setting [`crate::spec::tune_acceptance`] cached for this model). Lossy settings keep a draft
/// whose probability is within the setting's ratio of the plain pick's —
/// the driver of [`crate::spec::tune_acceptance`] and of benches.
///
/// # Errors
/// As [`speculative_loop`].
///
/// # Panics
/// As [`speculative_loop`].
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub async fn speculative_loop_with<M: crate::models::CausalLm + ?Sized>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &burn::tensor::Device,
    on_token: impl OnToken,
    mode: crate::spec::Mode,
    accept: Option<usize>,
) -> Result<Generated, String> {
    speculative_loop_reusing(model, prompt_ids, max_tokens, opts, device, on_token, mode, accept, None).await
}

/// [`speculative_loop_with`] resuming from, and keeping its state in, a
/// prompt-reuse store ([`crate::reuse`]): the prefill starts where the
/// longest shared prefix the store holds ends, and the prompt's prefill
/// states are kept for the next request.
///
/// # Errors
/// As [`speculative_loop`].
///
/// # Panics
/// As [`speculative_loop`].
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub async fn speculative_loop_reusing<M: crate::models::CausalLm + ?Sized>(
    model: &M,
    prompt_ids: &[u32],
    max_tokens: usize,
    opts: &SamplerOptions,
    device: &burn::tensor::Device,
    mut on_token: impl OnToken,
    mode: crate::spec::Mode,
    accept: Option<usize>,
    reuse: Option<&crate::reuse::Store>,
) -> Result<Generated, String>
where
    M::Cache: Send + 'static,
{
    use crate::spec::{Drafter, Mode, PromptLookup, SpecCache, Window};

    // Log-probabilities are read off each token's row as it is picked;
    // a verify pass would have to score kept drafts from its rows too.
    // Until that is wired, asking for them takes the one-token loop
    // (suppression and logit adjustment alone draft fine:
    // `Picker::verify` applies both).
    // The reuse store is not consulted on this path.
    if opts.logprobs {
        let mut cache = model.new_cache();
        return generate_loop_from(
            |ids, past, need_logits| {
                if need_logits {
                    Some(model.forward(ids, past, &mut cache, device))
                } else {
                    model.forward_advance(ids, past, &mut cache, device);
                    None
                }
            },
            prompt_ids,
            0,
            model.prompt_piece(),
            max_tokens,
            opts,
            |id| model.is_eos(id),
            on_token,
            None,
        )
        .await;
    }

    // Hand the trunk's hidden rows of the forward just run to the MTP
    // drafter (positions `start..start + rows`).
    fn feed<M: crate::models::CausalLm + ?Sized>(model: &M, cache: &M::Cache, mtp: &mut Option<Box<dyn Drafter + Send + '_>>, start: usize, rows: usize) {
        if let Some(m) = mtp.as_mut()
            && let Some(h) = model.last_hidden(cache)
        {
            let n = h.dims()[0].min(rows);
            if n > 0 {
                m.observe(start, h.narrow(0, 0, n));
            }
        }
    }

    opts.validate();
    assert!(!prompt_ids.is_empty(), "speculative_loop: empty prompt");
    assert!(max_tokens >= 1, "speculative_loop: max_tokens must be >= 1");
    let mode = if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
        Mode::Off
    } else {
        mode
    };
    let is_eos = |id: u32| model.is_eos(id);
    let mut picker = Picker::new(opts);
    picker.seed_history(prompt_ids);
    let best = picker.reads_best_only();
    let mut mtp = if mode == Mode::Off { None } else { model.mtp_drafter() };
    // An MTP drafter reads the trunk's rows of every position; a resumed
    // prefill would never run the shared ones here, so it does not resume.
    let resumed = if mtp.is_some() { None } else { reuse.and_then(|r| r.resume_for(model, prompt_ids, device)) };
    let mut done = resumed.as_ref().map_or(0, |r| r.at);
    let mut cache = resumed.map_or_else(|| model.new_cache(), |r| r.cache);
    let mut recorder = reuse.map(|r| r.recorder(prompt_ids.len(), prefill_chunk_len(), &cache));

    // Chunked prefill, exactly as `generate_loop`.
    let logits = {
        let _s = crate::prof::scope("prefill");
        // A drafter reads the rows of each chunk too, and nothing is reserved
        // for it reading wider ones.
        let chunk = if mtp.is_some() { prefill_chunk_len() } else { crate::reuse::prompt_piece(model, recorder.as_ref()) };
        let mut last = None;
        while done < prompt_ids.len() {
            if on_token.abandoned() {
                return Ok(Generated {
                    ids: Vec::new(),
                    logprobs: Vec::new(),
                    finish: Finish::Cancelled,
                });
            }
            let end = done.saturating_add(chunk).min(prompt_ids.len());
            let end = recorder.as_ref().map_or(end, |r| r.stop(done, end));
            let ids = &prompt_ids[done..end];
            if end == prompt_ids.len() {
                let _best = BestOnly::carry(best);
                last = Some(secured(model, device, &mut cache, &prompt_ids[..done], |cache| model.forward(ids, done, cache, device)));
            } else {
                secured(model, device, &mut cache, &prompt_ids[..done], |cache| model.forward_advance(ids, done, cache, device));
            }
            feed(model, &cache, &mut mtp, done, end - done);
            done = end;
            // Once: later pieces find the room there.
            cache.reserve(prompt_ids.len());
            if let Some(r) = recorder.as_mut() {
                r.at(done, prompt_ids.len(), &cache);
            }
        }
        last.expect("non-empty prompt")
    };
    if let (Some(store), Some(r)) = (reuse, recorder.take()) {
        store.keep(prompt_ids, r.points());
    }
    let vocab = logits.dims()[1];
    let accept = match accept {
        Some(usize::MAX) => crate::spec::accept_pick(&spec_key(model, vocab, device)),
        a => a.unwrap_or(0),
    };
    // Greedy only: a sampled sequence kept on "at least as likely as the
    // draw" drifts toward the argmax — a loss of the sampler's spread that
    // the regret judge cannot see — so sampling stays exact.
    picker.accept = crate::spec::ACCEPT_STEPS.get(accept).copied().filter(|&r| r < 1.0 && opts.temperature == 0.0 && !opts.adjusts_logits());
    // Lossy acceptance reads how likely the draft and the pick are.
    let best_of_rows = picker.reads_best_only();
    let vocab32 = u32::try_from(vocab).expect("vocab size fits u32");
    let check = |id: u32, at: usize| {
        if id >= vocab32 {
            Err(format!(
                "decode step {at}: id {id} is outside the {vocab}-token vocab — NaN logits / numeric collapse on this backend?"
            ))
        } else {
            Ok(id)
        }
    };
    // Cache holds positions [0, past); `pending` are emitted tokens not yet in it.
    let mut past = prompt_ids.len();
    let mut next = check(picker.pick(logits, None, None, past, &is_eos).await?, past)?;
    picker.note(next);
    let key = spec_key(model, vocab, device);
    let auto = mode == Mode::Auto;
    let watch = auto.then(crate::spec::LoadWatch::start);
    // The online race: one arm per way of drafting — each variant of the
    // model's MTP drafter (its head over the full vocabulary, then over
    // frequency-ranked subsets), then prompt lookup — each with its own
    // measured acceptance and per-row cost. Auto drafts with the arm whose
    // measurements promise most, probing the others now and then.
    struct Arm {
        /// The MTP drafter's variant, or `None` for prompt lookup.
        mtp: Option<usize>,
        window: Window,
    }
    let mut arms: Vec<Arm> = Vec::new();
    if let Some(m) = &mtp {
        for v in 0..m.variants() {
            let k = if v == 0 { format!("{key}-mtp") } else { format!("{key}-mtp{v}") };
            arms.push(Arm { mtp: Some(v), window: Window::new(mode, auto.then_some(k)) });
        }
    }
    arms.push(Arm { mtp: None, window: Window::new(mode, auto.then(|| key.clone())).shadowed() });
    // The lazy verify head where auto measured it faster (greedy, exact).
    let lazy_head = (auto || crate::spec::lazy_head_override().is_some()) && picker.reads_best_only() && crate::spec::lazy_head_pick(&key);
    let mut steps = 0usize;
    let mut drafter = PromptLookup::default();
    let mut out: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let mut pending: Vec<u32> = Vec::new();
    let mut rows_ok = true;

    let finish = 'decode: loop {
        if let Emit::Stop(f) = emit(next, &mut out, &mut history, &mut on_token, &is_eos, max_tokens) {
            break f;
        }
        pending.push(next);
        yield_if_runtime().await;

        let left = max_tokens - out.len();
        steps += 1;
        for a in arms.iter_mut().filter(|a| a.mtp.is_none()) {
            a.window.shadow(&history, |n| drafter.propose(&history, n));
        }
        let arm = match mode {
            Mode::Auto => {
                // Arms that can draft now (a trimmed head may still be building).
                let cands: Vec<usize> = (0..arms.len()).filter(|&i| arms[i].mtp.is_none_or(|v| mtp.as_ref().is_some_and(|m| m.variant_ready(v)))).collect();
                if let Some(&i) = cands.iter().find(|&&i| arms[i].window.score().is_none()) {
                    // Unmeasured: learn it first.
                    i
                } else if steps.is_multiple_of(32) {
                    // Explore: every arm in turn.
                    cands[(steps / 32) % cands.len()]
                } else {
                    cands
                        .iter()
                        .copied()
                        .max_by(|&a, &b| arms[a].window.score().unwrap_or(0.0).total_cmp(&arms[b].window.score().unwrap_or(0.0)))
                        .unwrap_or(arms.len() - 1)
                }
            }
            // Fixed: the MTP drafter's default when there is one (or the
            // arm a bench fixed).
            _ => crate::spec::bench_arm().map_or(0, |a| a.min(arms.len() - 1)),
        };
        let use_mtp = arms[arm].mtp.is_some();
        if let (Some(v), Some(m)) = (arms[arm].mtp, mtp.as_mut()) {
            m.set_variant(v);
        }
        let started = std::time::Instant::now();
        let t = if rows_ok { arms[arm].window.next(left) } else { 0 };
        let draft_scope = crate::prof::scope("draft");
        let draft = if t == 0 {
            Vec::new()
        } else {
            // Early stop (auto): keep drafting while the next token's
            // expected gain (its chance that every draft so far is kept)
            // pays for one more verify row — except a probe's first draft,
            // which must run to measure anything.
            let w = &arms[arm].window;
            let gated = auto && w.is_on();
            let (mut chain, mut conf) = (1.0f64, 0.0f64);
            let p = pending.len();
            let mut gate = |i: usize, q: f32| {
                let c = chain * w.calibrated(f64::from(q));
                if gated && !w.worth(p + i, c, t - i - 1) {
                    return false;
                }
                chain = c;
                conf += f64::from(q);
                true
            };
            let d = match (&mut mtp, use_mtp) {
                (Some(m), true) => m.propose_gated(&history, t, &mut gate),
                _ => drafter.propose_gated(&history, t, &mut gate),
            };
            let secs = started.elapsed().as_secs_f64();
            arms[arm].window.observe_draft(d.len(), conf, secs);
            d
        };
        drop(draft_scope);
        if use_mtp && !draft.is_empty() {
            SPEC_MTP.with(|c| c.set(c.get() + 1));
        }

        if draft.is_empty() {
            // Plain step over whatever is pending (one token, or the kept
            // prefix a restored snapshot still has to see).
            let logits = {
                let _s = crate::prof::scope("step");
                let _best = BestOnly::carry(best);
                secured(model, device, &mut cache, &history[..past], |cache| model.forward(&pending, past, cache, device))
            };
            feed(model, &cache, &mut mtp, past, pending.len());
            past += pending.len();
            let rows = pending.len();
            pending.clear();
            next = check(picker.pick(logits, None, None, past, &is_eos).await?, past)?;
            picker.note(next);
            let secs = started.elapsed().as_secs_f64();
            for a in &mut arms {
                a.window.observe_plain(rows, secs);
            }
            continue;
        }

        // Verify: pending ++ draft in one pass (the clock started before
        // drafting: a drafter's own cost counts against it).
        let truncatable = cache.can_truncate();
        let snapshot = (!truncatable).then(|| cache.snapshot());
        let p = pending.len();
        let mut ids = pending.clone();
        ids.extend_from_slice(&draft);
        // Lazy head: the trunk's rows, then the output layer on the first
        // draft's row alone and on the rest only when that draft is kept.
        let hidden = if lazy_head {
            let _s = crate::prof::scope("verify");
            secured(model, device, &mut cache, &history[..past], |cache| model.forward_rows_hidden(&ids, past, cache, device))
        } else {
            None
        };
        if let Some(h) = hidden {
            let check_started = std::time::Instant::now();
            let (kept, follow) = {
                let _s = crate::prof::scope("verify.head");
                let head = |h| {
                    let _best = BestOnly::carry(best_of_rows);
                    model.head_logits(h).expect("a model with forward_rows_hidden has head_logits")
                };
                let first = head(h.clone().narrow(0, p - 1, 1));
                let a0 = argmax_id(first).await?;
                if a0 == draft[0] {
                    let rest = head(h.narrow(0, p, draft.len()));
                    let ids = rest
                        .argmax(1)
                        .into_data_async()
                        .await
                        .map_err(|e| format!("argmax readback: {e:?}"))?
                        .convert::<i64>()
                        .try_to_vec::<i64>()
                        .map_err(|e| format!("argmax readback: {e:?}"))?;
                    let ids: Vec<u32> = ids.into_iter().map(|i| u32::try_from(i).unwrap_or(u32::MAX)).collect();
                    let k = 1 + draft[1..].iter().zip(&ids).take_while(|(d, a)| d == a).count();
                    (k, ids[k - 1])
                } else {
                    (0, a0)
                }
            };
            crate::prof::record("verify_pick", check_started.elapsed());
            SPEC_STATS.with(|c| {
                let (d, k) = c.get();
                c.set((d + draft.len(), k + kept));
            });
            {
                let _s = crate::prof::scope("feed");
                feed(model, &cache, &mut mtp, past, p + kept);
            }
            arms[arm].window.observe_verify(ids.len(), draft.len(), kept, started.elapsed().as_secs_f64());
            let follow = check(follow, past + p + kept)?;
            for &d in &draft[..kept] {
                picker.note(d);
            }
            picker.note(follow);
            for &d in &draft[..kept] {
                if let Emit::Stop(f) = emit(d, &mut out, &mut history, &mut on_token, &is_eos, max_tokens) {
                    break 'decode f;
                }
            }
            if kept == draft.len() {
                past += ids.len();
                pending.clear();
            } else if let Some(s) = snapshot {
                cache = s;
                pending.extend_from_slice(&draft[..kept]);
            } else {
                past += p + kept;
                cache.truncate_to(past);
                pending.clear();
            }
            next = follow;
            continue;
        }
        let rows = {
            let _s = crate::prof::scope("verify");
            let _best = BestOnly::carry(best_of_rows);
            secured(model, device, &mut cache, &history[..past], |cache| model.forward_rows(&ids, past, cache, device))
        };
        if rows.dims()[0] != ids.len() {
            // This model's head does not go through `logit_rows`: rewind
            // and decode plainly from here on.
            rows_ok = false;
            match snapshot {
                Some(s) => cache = s,
                None => cache.truncate_to(past),
            }
            let logits = secured(model, device, &mut cache, &history[..past], |cache| model.forward(&pending, past, cache, device));
            feed(model, &cache, &mut mtp, past, pending.len());
            past += pending.len();
            pending.clear();
            next = check(picker.pick(logits, None, None, past, &is_eos).await?, past)?;
            picker.note(next);
            continue;
        }
        let check_started = std::time::Instant::now();
        let (kept, follow) = picker.verify(rows, p, &draft, past + p).await?;
        crate::prof::record("verify_pick", check_started.elapsed());
        SPEC_STATS.with(|c| {
            let (d, k) = c.get();
            c.set((d + draft.len(), k + kept));
        });
        // Only rows whose inputs were committed are valid trunk states.
        {
            let _s = crate::prof::scope("feed");
            feed(model, &cache, &mut mtp, past, p + kept);
        }
        arms[arm].window.observe_verify(ids.len(), draft.len(), kept, started.elapsed().as_secs_f64());
        let follow = check(follow, past + p + kept)?;
        for &d in &draft[..kept] {
            picker.note(d);
        }
        picker.note(follow);
        for &d in &draft[..kept] {
            if let Emit::Stop(f) = emit(d, &mut out, &mut history, &mut on_token, &is_eos, max_tokens) {
                break 'decode f;
            }
        }
        if kept == draft.len() {
            past += ids.len();
            pending.clear();
        } else if let Some(s) = snapshot {
            cache = s;
            pending.extend_from_slice(&draft[..kept]);
        } else {
            past += p + kept;
            cache.truncate_to(past);
            pending.clear();
        }
        next = follow;
    };
    let busy = watch.is_none_or(|w| w.busy());
    for a in &arms {
        a.window.note(if a.window.is_on() { "ends on" } else { "ends off" }, 0, 0, 0.0);
        a.window.save(busy);
    }
    // Only prefill-computed states are kept, never the decode's: a decode
    // step's kernels (one-row GEMV, its own activation rounding) leave
    // states that drift from what a prefill over the same tokens computes
    // (measured on the host: KL up to ~1e-2 at the next turn's first token,
    // against ~3e-5 resuming from the prompt's own prefill), so the next
    // turn re-prefills the reply instead (examples/reuse-chat judges it).
    // The frequency list a trimmed draft head ranks by.
    if mtp.as_ref().is_some_and(|m| m.variants() > 1) {
        crate::spec::record_vocab(&model.spec_tag(), vocab, &history);
    }
    debug_assert!(out.len() <= max_tokens);
    Ok(Generated { ids: out, logprobs: Vec::new(), finish })
}

/// One sequence's token choice: its sampler options and RNG, applied to a
/// row of logits — [`generate_loop`]'s pick, and every batched sequence's.
///
/// The constraint is the caller's (it also decides when to stop), and so is
/// EOS handling: a pick may BE the EOS id, which the caller does not emit.
pub struct Picker {
    opts: SamplerOptions,
    /// The prompt plus the tokens accepted so far, for the penalties.
    /// Kept only while a penalty is on; the drivers seed it with the
    /// prompt ([`Picker::seed_history`]) and note each accepted token
    /// ([`Picker::note`]).
    history: Vec<u32>,
    /// Lossy speculative acceptance: keep a draft whose probability is at
    /// least this share of the plain pick's (`None`: exact).
    pub accept: Option<f32>,
    /// Tokens picked so far, EOS included: the first is the one
    /// [`SamplerOptions::begin_suppress`] applies to.
    emitted: usize,
    /// Accepted tokens emitted in this generation (excluding prompt), kept
    /// only while `logit_rules` is non-empty.
    emitted_ids: Vec<u32>,
}

impl Picker {
    /// # Panics
    ///
    /// When `opts` is invalid (see [`sample_id_filtered`]).
    #[must_use]
    pub fn new(opts: &SamplerOptions) -> Self {
        opts.validate();
        Self {
            opts: opts.clone(),
            history: Vec::new(),
            accept: None,
            emitted: 0,
            emitted_ids: Vec::new(),
        }
    }

    /// The draw for the token at position `at`: a function of the seed and
    /// the position only, never of how many draws came before. A seeded
    /// sequence therefore samples the same tokens whichever way it is
    /// decoded — alone or in a batch, with speculative drafts verified or
    /// one token at a time (a verify draws exactly what the plain step at
    /// that position would), but where a wider pass rounds a near tie the
    /// other way.
    fn rng_at(&self, at: usize) -> Pcg32 {
        Pcg32::new(self.opts.seed ^ (at as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    /// Seed the penalty history with the prompt. A no-op while no penalty
    /// is on.
    pub fn seed_history(&mut self, prompt_ids: &[u32]) {
        if self.opts.penalizes() {
            self.history = prompt_ids.to_vec();
        }
    }

    /// Note one accepted token in the penalty history (and emitted history for
    /// composable logit rules). A no-op while neither is on.
    pub fn note(&mut self, id: u32) {
        if self.opts.penalizes() {
            self.history.push(id);
        }
        if !self.opts.logit_rules.is_empty() {
            self.emitted_ids.push(id);
        }
    }

    /// Whether picks are greedy (an argmax) rather than sampled.
    #[must_use]
    pub fn greedy(&self) -> bool {
        self.opts.temperature == 0.0
    }

    /// Greedy with nothing altering or scoring the pick — no logit
    /// adjustment (penalties, bias), no suppression, no log-probability:
    /// the on-device argmax and a best-only head are exact.
    fn plain_greedy(&self) -> bool {
        self.greedy() && !self.opts.adjusts_logits() && !self.opts.suppresses() && !self.opts.logprobs
    }

    /// Whether a pick and a check of drafts read of a row only which logit is
    /// the largest: plain greedy (nothing adjusting, vetoing, or scoring
    /// the pick), every draft kept only where it is the pick. A constraint
    /// is the caller's to ask about.
    #[must_use]
    pub fn reads_best_only(&self) -> bool {
        self.plain_greedy() && self.accept.is_none()
    }

    /// How many of a row's top logits a pick consults: 1 when plain
    /// greedy, 0 when a greedy pick is vetoed or scored (the whole row),
    /// else the sampler's `top_k` — sampled, or greedy under a logit
    /// adjustment alone.
    #[must_use]
    pub fn consults(&self) -> usize {
        if self.plain_greedy() {
            1
        } else if self.greedy() && (self.opts.suppresses() || self.opts.logprobs || !self.opts.logit_rules.is_empty()) {
            // A veto, or a score to read off the row, can send the pick
            // anywhere in it: the whole row.
            0
        } else {
            self.opts.top_k
        }
    }

    /// The next id from `[1, vocab]` logits for position `past`.
    /// `argmax`, when the caller already read it back (a batch reads every
    /// row's at once), saves the on-device argmax and its sync; a sampled
    /// pick never uses it.
    ///
    /// # Errors
    ///
    /// A failed readback, or a constraint that rejects every token.
    ///
    /// # Panics
    ///
    /// Only when the vocabulary does not fit `u32`, which no model this crate
    /// loads comes near.
    pub async fn pick(
        &mut self,
        logits: Tensor<2>,
        argmax: Option<u32>,
        constraint: Option<&dyn Constraint>,
        past: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> Result<u32, String> {
        Ok(self.pick_scored(logits, argmax, constraint, past, is_eos).await?.0)
    }

    /// [`Self::pick`] with the picked token's log-probability when
    /// [`SamplerOptions::logprobs`] asks for it (`None` otherwise, and no
    /// row is read back for it). The probability is the full softmax over
    /// the raw row, before suppression, constraint, or logit adjustment.
    ///
    /// # Errors
    /// As [`Self::pick`], and when suppression rejects every token.
    pub async fn pick_scored(
        &mut self,
        logits: Tensor<2>,
        argmax: Option<u32>,
        constraint: Option<&dyn Constraint>,
        past: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> Result<(u32, Option<f32>), String> {
        let first = self.emitted == 0;
        self.emitted += 1;
        let greedy = self.greedy();
        let argmax_of = |l: Tensor<2>| async move {
            match argmax {
                Some(id) => Ok(id),
                None => argmax_id(l).await,
            }
        };
        let vocab = u32::try_from(logits.dims()[1]).expect("vocab size fits u32");
        // Suppression is an absolute veto; under it, EOS counts as legal
        // only once a constraint's value is complete — the rule that stops
        // a model abandoning an object halfway and handing the client
        // something that cannot parse.
        let legal = |id: u32| {
            if self.opts.suppressed(id, first) {
                false
            } else {
                match constraint {
                    None => true,
                    Some(c) => {
                        if is_eos(id) {
                            c.is_complete()
                        } else {
                            c.allows(id)
                        }
                    }
                }
            }
        };
        let none_legal = || {
            if constraint.is_some() {
                no_legal_token(past)
            } else {
                format!("decode step {past}: suppression rejected every token in the vocabulary")
            }
        };
        if greedy && !self.opts.logprobs && !self.opts.adjusts_logits() {
            // Fast path: nothing rewrites the logits, so test the model's
            // own pick, which costs one legality check. A model already
            // emitting legal tokens never pays for the readback the slow
            // path needs. Unconstrained and unsuppressed, the argmax is
            // the pick as it stands (an out-of-vocabulary sentinel is the
            // caller's to report).
            let probe = argmax_of(logits.clone()).await?;
            if constraint.is_none() && !self.opts.suppresses() {
                return Ok((probe, None));
            }
            if probe < vocab && legal(probe) {
                return Ok((probe, None));
            }
            let v = read_logits(logits).await?;
            return best_allowed(&v, legal).map(|id| (id, None)).ok_or_else(none_legal);
        }
        // Sampling already reads the vocabulary back, so masking inside
        // the top-k is the whole added cost; an adjusting greedy pick
        // argmaxes the adjusted row, and a log-probability needs the raw
        // row whatever the pick. Penalties and bias adjust first, then
        // suppression and the constraint veto through `legal`.
        let v = read_logits(logits).await?;
        let adjusted = adjusted_logits_with_emitted(&v, &self.opts, &self.history, &self.emitted_ids);
        let legal_adjusted = |id: u32| {
            adjusted.get(id as usize).is_some_and(|x| x.is_finite()) && legal(id)
        };
        let id = if greedy {
            best_allowed(&adjusted, legal_adjusted).ok_or_else(none_legal)?
        } else {
            sample_from_adjusted(&adjusted, &self.opts, &mut self.rng_at(past), legal_adjusted)
                .or_else(|| best_allowed(&adjusted, legal_adjusted))
                .ok_or_else(none_legal)?
        };
        let lp = self.opts.logprobs.then(|| log_softmax_at(&v, id as usize));
        Ok((id, lp))
    }
}

impl Picker {
    /// Check `draft` against `rows` (`[p + draft.len(), vocab]` logits of a
    /// verify pass whose first `p` positions were already-accepted tokens):
    /// how many drafts are kept, and the token that follows them (the
    /// correction at the first rejection, else the bonus after the last).
    ///
    /// Greedy: a draft is kept while it is the plain pick — the row's
    /// argmax after logit adjustment, suppression vetoing (plain greedy
    /// reads every row's argmax on-device, one small readback). Sampled:
    /// kept while it is the token the plain step would sample at its
    /// position (`past` is
    /// draft\[0\]'s), so each is kept with probability `p(draft)` and the
    /// tokens equal one-at-a-time decoding with the same seed.
    ///
    /// # Errors
    ///
    /// A failed readback.
    ///
    /// # Panics
    ///
    /// When `rows` has fewer than `p + draft.len()` rows or `p` is 0.
    pub async fn verify(
        &mut self,
        rows: Tensor<2>,
        p: usize,
        draft: &[u32],
        past: usize,
    ) -> Result<(usize, u32), String> {
        let [n, vocab] = rows.dims();
        assert!(p >= 1 && n == p + draft.len(), "verify: {n} rows for {p} + {} tokens", draft.len());
        // Row p - 1 + i predicts draft[i]; row p - 1 + T follows the window.
        let rows = rows.narrow(0, p - 1, draft.len() + 1);
        if let Some(ratio) = self.accept {
            return self.verify_lossy(rows, vocab, draft, past, ratio).await;
        }
        if self.plain_greedy() {
            let ids = rows
                .argmax(1)
                .into_data_async()
                .await
                .map_err(|e| format!("argmax readback: {e:?}"))?
                .convert::<i64>()
                .try_to_vec::<i64>()
                .map_err(|e| format!("argmax readback: {e:?}"))?;
            let ids: Vec<u32> = ids.into_iter().map(|i| u32::try_from(i).unwrap_or(u32::MAX)).collect();
            let kept = draft.iter().zip(&ids).take_while(|(d, a)| d == a).count();
            self.emitted += kept + 1;
            return Ok((kept, ids[kept]));
        }
        let v = read_logits(rows).await?;
        // Replay the plain step's pick at each drafted position and keep
        // the draft while it is what that step would have picked: penalties
        // and bias adjust the row first (the penalty history at row `i` is
        // the sequence plus the draft prefix that row was predicted past),
        // then suppression vetoes — a suppressed draft is never the pick,
        // so it is never kept, and begin-suppress binds only where
        // `emitted + i == 0`. Sampled, the draw is replayed at each
        // drafted position, so the tokens equal decoding one at a time
        // (so as a batch) and each draft is kept with probability
        // p(draft) — the exact sampler.
        let plain = |picker: &Self, i: usize| -> Option<u32> {
            let row = &v[i * vocab..(i + 1) * vocab];
            let mut history = picker.history.clone();
            history.extend_from_slice(&draft[..i]);
            let mut emitted_prefix = picker.emitted_ids.clone();
            if !picker.opts.logit_rules.is_empty() {
                emitted_prefix.extend_from_slice(&draft[..i]);
            }
            let adjusted = adjusted_logits_with_emitted(row, &picker.opts, &history, &emitted_prefix);
            let legal = |id: u32| {
                adjusted.get(id as usize).is_some_and(|x| x.is_finite())
                    && !picker.opts.suppressed(id, picker.emitted + i == 0)
            };
            if picker.greedy() {
                best_allowed(&adjusted, legal)
            } else {
                sample_from_adjusted(&adjusted, &picker.opts, &mut picker.rng_at(past + i), legal)
                    .or_else(|| best_allowed(&adjusted, legal))
            }
        };
        let none_legal = format!("decode step {past}: suppression rejected every token in the vocabulary");
        for (i, &d) in draft.iter().enumerate() {
            let pick = plain(self, i).ok_or_else(|| none_legal.clone())?;
            if pick != d {
                self.emitted += i + 1;
                return Ok((i, pick));
            }
        }
        let t = draft.len();
        let follow = plain(self, t).ok_or(none_legal)?;
        self.emitted += t + 1;
        Ok((t, follow))
    }
}

impl Picker {
    /// The plain pick at position `at` from one logits row, and the
    /// probability a draft `d` and the pick have under the picker's own
    /// distribution (greedy: the row's softmax; sampled: the nucleus the
    /// plain step draws from, 0 outside it).
    fn pick_and_probs(&self, row: &[f32], at: usize, d: u32, first: bool, history: &[u32]) -> (u32, f32, f32) {
        let legal = |id: u32| !self.opts.suppressed(id, first);
        if self.greedy() {
            let adjusted = adjusted_logits(row, &self.opts, history);
            let row: &[f32] = &adjusted;
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            // The plain pick under suppression (ties to the lower id); a
            // suppressed draft's probability is 0, so lossy acceptance
            // never keeps one.
            let pick = best_allowed(row, legal).unwrap_or(0);
            let z: f32 = row.iter().map(|&v| (v - max).exp()).sum();
            let p = |i: u32| {
                if legal(i) {
                    row.get(i as usize).map_or(0.0, |&v| (v - max).exp() / z)
                } else {
                    0.0
                }
            };
            return (pick, p(d), p(pick));
        }
        let pick = sample_filtered_history(row, &self.opts, history, &mut self.rng_at(at), legal)
            .or_else(|| best_allowed(&adjusted_logits(row, &self.opts, history), legal))
            .unwrap_or(0);
        let Some((idx, probs)) = nucleus(row, &self.opts, history, legal) else {
            return (pick, 0.0, 0.0);
        };
        let p = |i: u32| idx.iter().position(|&x| x == i).map_or(0.0, |j| probs[j]);
        (pick, p(d), p(pick))
    }

    /// [`Self::verify`] under lossy acceptance `ratio`: draft `d` is kept
    /// while it is the plain pick or `p(d) ≥ ratio · p(pick)`. Each kept
    /// non-pick adds its log-probability shortfall `ln p(pick) − ln p(d)`
    /// to this thread's regret ([`take_spec_regret`]) — what auto judges.
    async fn verify_lossy(&mut self, rows: Tensor<2>, vocab: usize, draft: &[u32], past: usize, ratio: f32) -> Result<(usize, u32), String> {
        let v = read_logits(rows).await?;
        for (i, &d) in draft.iter().enumerate() {
            let mut history = self.history.clone();
            history.extend_from_slice(&draft[..i]);
            let (pick, pd, pp) = self.pick_and_probs(&v[i * vocab..(i + 1) * vocab], past + i, d, self.emitted + i == 0, &history);
            if pick == d {
                continue;
            }
            if pd > 0.0 && pd >= ratio * pp {
                let r = f64::from(pp.ln() - pd.ln()).max(0.0);
                SPEC_REGRET.with(|c| c.set(c.get() + r));
                continue;
            }
            self.emitted += i + 1;
            return Ok((i, pick));
        }
        let t = draft.len();
        let mut history = self.history.clone();
        history.extend_from_slice(draft);
        let (follow, _, _) = self.pick_and_probs(&v[t * vocab..(t + 1) * vocab], past + t, 0, self.emitted + t == 0, &history);
        self.emitted += t + 1;
        Ok((t, follow))
    }
}

/// Pull a `[1, vocab]` logit row back to the host as f32.
async fn read_logits(logits: Tensor<2>) -> Result<Vec<f32>, String> {
    logits
        .into_data_async()
        .await
        .map_err(|e| format!("logits readback: {e:?}"))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| format!("logits readback: {e:?}"))
}

/// The constraint left the decoder with nowhere to go. Unreachable for the
/// JSON grammar over a real vocabulary — every state has a legal
/// continuation and a byte-level BPE can spell all of them — so this names
/// the constraint as the suspect rather than the model.
fn no_legal_token(step: usize) -> String {
    format!(
        "decode step {step}: the output constraint rejected every token in the vocabulary — \
         the grammar has no legal continuation here, which is a constraint bug, not a \
         model failure"
    )
}

/// Shared check for every model's test module: speculative greedy output
/// is the plain greedy output.
#[cfg(test)]
pub(crate) mod spec_check {
    use super::*;
    use crate::models::CausalLm;

    /// Plain greedy via the one-token [`generate_loop`], then the
    /// speculative driver at every fixed window 1..=6, on a prompt with
    /// repeats (so prompt lookup drafts). Returns (drafted, kept) so the
    /// caller can see both rollback and acceptance ran.
    pub(crate) fn greedy_identical<M: CausalLm>(m: &M, max_tokens: usize) -> (usize, usize) {
        identical(m, &SamplerOptions::greedy(), max_tokens)
    }

    /// [`greedy_identical`] for any sampler: with a seed, the speculative
    /// driver must sample exactly the tokens the plain loop does.
    pub(crate) fn identical<M: CausalLm>(m: &M, opts: &SamplerOptions, max_tokens: usize) -> (usize, usize) {
        let device = crate::backend::cpu_device();
        let prompt: Vec<u32> = vec![3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 3, 4];
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let plain = rt
            .block_on(async {
                let mut cache = m.new_cache();
                generate_loop(
                    |ids, past, _| Some(m.forward(ids, past, &mut cache, &device)),
                    &prompt,
                    max_tokens,
                    opts,
                    |id| m.is_eos(id),
                    |_| ControlFlow::Continue(()),
                    None,
                )
                .await
            })
            .unwrap();
        SPEC_STATS.with(|c| c.set((0, 0)));
        for t in 1..=6 {
            let spec = rt
                .block_on(speculative_loop(
                    m,
                    &prompt,
                    max_tokens,
                    opts,
                    &device,
                    |_| ControlFlow::Continue(()),
                    crate::spec::Mode::Fixed(t),
                ))
                .unwrap();
            assert_eq!(spec, plain, "window {t}: speculative must equal plain decoding ({opts:?})");
        }
        SPEC_STATS.with(std::cell::Cell::get)
    }

    /// Rollback: forward a prefix, verify a junk window, rewind (truncate or
    /// snapshot, as the driver does), then step on; the logits must equal a
    /// cache that never saw the junk.
    pub(crate) fn rollback_exact<M: CausalLm>(m: &M) {
        use crate::spec::SpecCache;
        let device = crate::backend::cpu_device();
        let prefix = [3u32, 9, 4, 1, 7];
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        let mut clean = m.new_cache();
        let _ = m.forward(&prefix, 0, &mut clean, &device);
        let want = read(m.forward(&[11, 12], prefix.len(), &mut clean, &device));

        let mut cache = m.new_cache();
        let _ = m.forward(&prefix, 0, &mut cache, &device);
        let snap = (!cache.can_truncate()).then(|| cache.snapshot());
        let rows = m.forward_rows(&[11, 5, 6, 8], prefix.len(), &mut cache, &device);
        assert_eq!(rows.dims()[0], 4, "forward_rows gives every row");
        // Keep 11 only.
        let got = match snap {
            Some(s) => {
                cache = s;
                read(m.forward(&[11, 12], prefix.len(), &mut cache, &device))
            }
            None => {
                cache.truncate_to(prefix.len() + 1);
                read(m.forward(&[12], prefix.len() + 1, &mut cache, &device))
            }
        };
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-4, "logit {i}: rewound {a} vs clean {b}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;

    #[test]
    fn top_k_desc_matches_a_full_sort() {
        let mut rng = Pcg32::new(5);
        for (n, k) in [(1000, 20), (50, 50), (300, 1), (10_000, 256), (2000, 300)] {
            // Coarse values, so ties are common.
            let v: Vec<f32> = (0..n).map(|_| (rng.next_f32() * 64.0).floor()).collect();
            let mut want: Vec<u32> = (0..u32::try_from(n).unwrap()).collect();
            want.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
            want.truncate(k);
            let mut got = top_k_desc(&v, k);
            got.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
            if k <= 256 {
                assert_eq!(got, want, "n {n} k {k}");
            } else {
                let vals = |x: &[u32]| x.iter().map(|&i| v[i as usize]).collect::<Vec<_>>();
                assert_eq!(vals(&got), vals(&want), "n {n} k {k}");
            }
        }
    }

    #[tokio::test]
    async fn lossy_acceptance_keeps_a_near_tie_and_counts_its_regret() {
        let device = crate::backend::cpu_device();
        // Row 0: id 1 (2.0) vs id 2 (1.9); row 1 follows.
        let rows = Tensor::<1>::from_floats([0.0, 2.0, 1.9, -5.0, 0.0, 0.0, 0.0, 3.0], &device).reshape([2, 4]);
        let mut exact = Picker::new(&SamplerOptions::greedy());
        assert_eq!(exact.verify(rows.clone(), 1, &[2], 10).await.unwrap(), (0, 1));
        let _ = take_spec_regret();
        let mut lossy = Picker::new(&SamplerOptions::greedy());
        lossy.accept = Some(0.8);
        assert_eq!(lossy.verify(rows.clone(), 1, &[2], 10).await.unwrap(), (1, 3));
        let r = take_spec_regret();
        assert!((r - 0.1).abs() < 1e-4, "regret {r}");
        lossy.accept = Some(0.95);
        assert_eq!(lossy.verify(rows, 1, &[2], 10).await.unwrap(), (0, 1), "0.905 < 0.95: rejected");
    }

    /// Suppression and log-probabilities in the general loop, Whisper's
    /// shape: id 1 always suppressed, id 2 on the first token only, EOS
    /// (0) ending it with its log-probability last.
    #[tokio::test]
    async fn suppression_and_logprobs_in_the_general_loop() {
        let device = crate::backend::cpu_device();
        let rows: [[f32; 4]; 3] = [[0.0, 5.0, 4.0, 3.0], [0.0, 5.0, 4.0, 3.0], [9.0, 0.0, 0.0, 0.0]];
        let opts = SamplerOptions {
            suppress: vec![1],
            begin_suppress: vec![2],
            logprobs: true,
            ..SamplerOptions::greedy()
        };
        let out = generate_loop(
            |_ids, past, _need| {
                let row = rows[past.min(2)];
                Some(Tensor::<1>::from_floats(row, &device).reshape([1, 4]))
            },
            &[7],
            8,
            &opts,
            |id| id == 0,
            |_| ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids, vec![3, 2], "begin-suppress binds once, suppress always");
        assert_eq!(out.finish, Finish::Eos);
        assert_eq!(out.logprobs.len(), 3, "two tokens and EOS");
        for (lp, (row, id)) in out.logprobs.iter().zip(rows.iter().zip([3usize, 2, 0])) {
            let want = log_softmax_at(row, id);
            assert!((lp - want).abs() < 1e-6, "{lp} vs {want}");
        }
        // Without the ask, no log-probabilities are reported.
        let plain = generate_loop(
            |_ids, past, _need| {
                let row = rows[past.min(2)];
                Some(Tensor::<1>::from_floats(row, &device).reshape([1, 4]))
            },
            &[7],
            8,
            &SamplerOptions { logprobs: false, ..opts.clone() },
            |id| id == 0,
            |_| ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(plain.ids, out.ids);
        assert!(plain.logprobs.is_empty());
    }

    /// A suppressed draft is never the plain pick, so verification
    /// rejects it; sampled picks never land on a suppressed id either.
    #[tokio::test]
    async fn a_suppressed_draft_is_not_kept() {
        let device = crate::backend::cpu_device();
        let opts = SamplerOptions { suppress: vec![1], ..SamplerOptions::greedy() };
        let mut picker = Picker::new(&opts);
        let rows = Tensor::<1>::from_floats([0.0, 5.0, 4.0, 0.0, 0.0, 9.0], &device).reshape([2, 3]);
        assert_eq!(picker.verify(rows, 1, &[1], 10).await.unwrap(), (0, 2));
        // Lossy acceptance gives a suppressed draft probability 0.
        let mut lossy = Picker::new(&opts);
        lossy.accept = Some(0.5);
        let rows = Tensor::<1>::from_floats([0.0, 5.0, 4.9, 0.0, 0.0, 9.0], &device).reshape([2, 3]);
        assert_eq!(lossy.verify(rows, 1, &[1], 10).await.unwrap(), (0, 2));

        let sampled = SamplerOptions {
            temperature: 2.0,
            suppress: vec![1],
            suppress_above: Some(2),
            ..SamplerOptions::default()
        };
        let mut picker = Picker::new(&sampled);
        for past in 0..64 {
            let row = Tensor::<1>::from_floats([0.0, 5.0, 4.0, 9.0], &device).reshape([1, 4]);
            let id = picker.pick(row, None, None, past, |_| false).await.unwrap();
            assert!(id == 0 || id == 2, "suppressed id {id} sampled at {past}");
        }
    }

    #[test]
    fn best_allowed_ties_go_to_the_lower_id() {
        assert_eq!(best_allowed(&[1.0, 3.0, 3.0, 2.0], |_| true), Some(1));
        assert_eq!(best_allowed(&[1.0, 3.0, 3.0, 2.0], |id| id != 1), Some(2));
        assert_eq!(best_allowed(&[1.0, 3.0], |_| false), None);
    }

    #[tokio::test]
    async fn argmax_id_finds_the_peak() {
        let device = crate::backend::cpu_device();
        let logits = Tensor::<1>::from_floats([0.1, -2.0, 7.5, 3.0], &device).reshape([1, 4]);
        assert_eq!(argmax_id(logits).await.unwrap(), 2);
    }

    #[test]
    fn pcg32_is_deterministic_per_seed_and_in_unit_range() {
        let (mut first, mut second) = (Pcg32::new(7), Pcg32::new(7));
        let seq_a: Vec<u32> = (0..8).map(|_| first.next_u32()).collect();
        let seq_b: Vec<u32> = (0..8).map(|_| second.next_u32()).collect();
        assert_eq!(seq_a, seq_b, "same seed must replay the same stream");

        let mut other = Pcg32::new(8);
        let seq_c: Vec<u32> = (0..8).map(|_| other.next_u32()).collect();
        assert_ne!(seq_a, seq_c, "different seeds must diverge");

        let mut rng = Pcg32::new(99);
        for _ in 0..1000 {
            let sample = rng.next_f32();
            assert!(
                (0.0..1.0).contains(&sample),
                "next_f32 out of [0,1): {sample}"
            );
        }
    }

    #[test]
    fn sample_id_peaked_logits_always_pick_the_peak() {
        let logits = [0.0f32, 30.0, -5.0, 1.0];
        let opts = SamplerOptions {
            temperature: 0.8,
            top_p: 0.95,
            ..SamplerOptions::default()
        };
        for seed in 0..32 {
            let mut rng = Pcg32::new(seed);
            assert_eq!(sample_id(&logits, &opts, &mut rng), 1);
        }
    }

    #[test]
    fn sample_id_top_k_one_is_argmax_at_any_temperature() {
        let logits = [1.0f32, 3.0, 2.0, 2.9];
        let opts = SamplerOptions {
            temperature: 10.0,
            top_p: 1.0,
            top_k: 1,
            seed: 0,
            ..SamplerOptions::default()
        };
        for seed in 0..16 {
            let mut rng = Pcg32::new(seed);
            assert_eq!(
                sample_id(
                    &logits,
                    &SamplerOptions {
                        seed,
                        ..opts.clone()
                    },
                    &mut rng
                ),
                1
            );
        }
    }

    #[test]
    fn sample_id_tiny_top_p_degenerates_to_argmax() {
        let logits = [1.0f32, 1.1, 0.9, 1.05];
        let opts = SamplerOptions {
            temperature: 5.0,
            top_p: 0.01,
            ..SamplerOptions::default()
        };
        for seed in 0..16 {
            let mut rng = Pcg32::new(seed);
            assert_eq!(sample_id(&logits, &opts, &mut rng), 1);
        }
    }

    #[test]
    fn sample_id_high_temperature_spreads_over_candidates() {
        let logits = [2.0f32, 2.0, 2.0, 2.0];
        let opts = SamplerOptions {
            temperature: 1.0,
            top_p: 1.0,
            ..SamplerOptions::default()
        };
        let picks: std::collections::HashSet<u32> = (0..64)
            .map(|seed| sample_id(&logits, &opts, &mut Pcg32::new(seed)))
            .collect();
        assert!(
            picks.len() >= 3,
            "uniform logits over 64 seeds should hit >= 3 of 4 ids, got {picks:?}"
        );
        for &p in &picks {
            assert!(p < 4);
        }
    }

    #[test]
    fn defaults_leave_the_row_borrowed_and_the_stream_identical() {
        // The item's gate: new fields at their defaults, byte-identical
        // picks — the adjustment borrows the row instead of rewriting it.
        let logits = [0.3f32, 2.0, -1.0, 0.9];
        let opts = SamplerOptions { temperature: 0.8, top_p: 0.95, seed: 7, ..SamplerOptions::default() };
        assert!(matches!(adjusted_logits(&logits, &opts, &[1, 1, 3]), Cow::Borrowed(_)));
        assert!(!opts.adjusts_logits());
        for seed in 0..32 {
            let a = sample_id(&logits, &opts, &mut Pcg32::new(seed));
            let b = sample_id_with_history(&logits, &opts, &[1, 1, 3], &mut Pcg32::new(seed));
            assert_eq!(a, b, "seed {seed}");
        }
    }

    #[test]
    fn penalties_and_bias_adjust_by_hand() {
        // History [0, 0, 1]: token 0 twice, token 1 once, token 2 never.
        // Repetition 2: 2.0/2 = 1.0, -1.0*2 = -2.0. Then frequency 0.5
        // and presence 0.25: token 0 loses 2*0.5+0.25, token 1 0.5+0.25.
        // Bias +3 on token 2, and an out-of-vocab id ignored.
        let opts = SamplerOptions {
            repetition_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            logit_bias: vec![(2, 3.0), (99, 5.0)],
            ..SamplerOptions::default()
        };
        let v = adjusted_logits(&[2.0, -1.0, 0.5], &opts, &[0, 0, 1]);
        assert_eq!(&*v, &[-0.25, -2.75, 3.5]);
        // A window of 1 sees only the last token: token 0 untouched.
        let opts = SamplerOptions { repeat_last_n: 1, ..opts };
        let v = adjusted_logits(&[2.0, -1.0, 0.5], &opts, &[0, 0, 1]);
        assert_eq!(&*v, &[2.0, -2.75, 3.5]);
    }

    #[test]
    fn min_p_cuts_below_its_share_of_the_top() {
        // Logits are log-probabilities: p = [0.6, 0.3, 0.1] at temperature 1.
        let logits = [0.6f32.ln(), 0.3f32.ln(), 0.1f32.ln()];
        let base = SamplerOptions { temperature: 1.0, top_p: 1.0, ..SamplerOptions::default() };
        let (idx, _) = nucleus(&logits, &base, &[], |_| true).unwrap();
        assert_eq!(idx, [0, 1, 2], "min_p 0 keeps the whole nucleus");
        // Floor 0.4*0.6 = 0.24: 0.3 survives, 0.1 does not.
        let opts = SamplerOptions { min_p: 0.4, ..base.clone() };
        let (idx, probs) = nucleus(&logits, &opts, &[], |_| true).unwrap();
        assert_eq!(idx, [0, 1]);
        assert!((probs[0] - 0.6).abs() < 1e-6 && (probs[1] - 0.3).abs() < 1e-6, "{probs:?}");
        // Floor 0.6*0.6 = 0.36: only the top survives, at any seed.
        let opts = SamplerOptions { min_p: 0.6, ..base };
        for seed in 0..16 {
            assert_eq!(sample_id(&logits, &opts, &mut Pcg32::new(seed)), 0);
        }
    }

    #[test]
    fn bias_and_penalty_move_the_top_k_pick() {
        // top_k 1 makes the sampled pick the adjusted argmax.
        let logits = [2.0f32, 1.0, 0.0];
        let base = SamplerOptions { temperature: 1.0, top_k: 1, ..SamplerOptions::default() };
        assert_eq!(sample_id(&logits, &base, &mut Pcg32::new(0)), 0);
        // Bias promotes token 2 into (and to the top of) the candidate set.
        let opts = SamplerOptions { logit_bias: vec![(2, 2.5)], ..base.clone() };
        assert_eq!(sample_id(&logits, &opts, &mut Pcg32::new(0)), 2);
        // Repetition 4 on a history of token 0: 2.0/4 = 0.5 < 1.0.
        let opts = SamplerOptions { repetition_penalty: 4.0, ..base };
        assert_eq!(sample_id_with_history(&logits, &opts, &[0], &mut Pcg32::new(0)), 1);
        assert_eq!(sample_id(&logits, &opts, &mut Pcg32::new(0)), 0, "no history, no penalty");
    }

    #[tokio::test]
    async fn adjusting_greedy_pick_reads_the_adjusted_row() {
        let device = crate::backend::cpu_device();
        let row = || Tensor::<1>::from_floats([2.0f32, 1.0, 0.0], &device).reshape([1, 3]);
        // Bias flips the greedy pick; the device argmax hint (0) is ignored.
        let opts = SamplerOptions { logit_bias: vec![(2, 2.5)], ..SamplerOptions::greedy() };
        let mut picker = Picker::new(&opts);
        assert!(!picker.reads_best_only() && picker.consults() > 1);
        assert_eq!(picker.pick(row(), Some(0), None, 0, |_| false).await.unwrap(), 2);
        // Presence penalty on the seeded prompt flips it the other way:
        // token 0 loses 1.5, token 1 wins.
        let opts = SamplerOptions { presence_penalty: 1.5, ..SamplerOptions::greedy() };
        let mut picker = Picker::new(&opts);
        picker.seed_history(&[0]);
        assert_eq!(picker.pick(row(), Some(0), None, 1, |_| false).await.unwrap(), 1);
        picker.note(1);
        // Both penalized now: token 2 (0.0) beats 0.5-... token 0 is 0.5,
        // token 1 is -0.5; token 0 still wins.
        assert_eq!(picker.pick(row(), Some(0), None, 2, |_| false).await.unwrap(), 0);
    }

    #[test]
    #[should_panic(expected = "argmax path")]
    fn sample_id_rejects_temperature_zero() {
        let mut rng = Pcg32::new(0);
        let _ = sample_id(&[1.0, 2.0], &SamplerOptions::greedy(), &mut rng);
    }

    /// A fixed toy vocab where the "model" always prefers id 2, then id 3
    /// after seeing 2 — enough to drive the loop without weights.
    fn toy_step(
        device: &burn::tensor::Device,
    ) -> impl FnMut(&[u32], usize, bool) -> Option<Tensor<2>> {
        let device = device.clone();
        move |new_ids: &[u32], _past: usize, need_logits: bool| {
            if !need_logits {
                return None;
            }
            let peak = if new_ids.last() == Some(&2) { 3 } else { 2 };
            let mut v = vec![0.0f32; 8];
            v[peak] = 9.0;
            Some(Tensor::<1>::from_floats(v.as_slice(), &device).reshape([1, 8]))
        }
    }

    #[tokio::test]
    async fn generate_loop_greedy_follows_argmax_and_stops_at_eos() {
        let device = crate::backend::cpu_device();
        let out = generate_loop(
            toy_step(&device),
            &[1],
            6,
            &SamplerOptions::greedy(),
            |id| id == 3, // treat the follow-up token as EOS
            |_| std::ops::ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids, vec![2], "one token, then EOS never emitted");
        assert_eq!(out.finish, Finish::Eos);
    }

    /// A toy whose cache is the tokens fed and whose next token is the last
    /// fed plus one; it can be told to find no room on one forward.
    struct Roomless {
        fail_at: std::sync::atomic::AtomicUsize,
        calls: std::sync::atomic::AtomicUsize,
        freed: std::sync::atomic::AtomicUsize,
    }

    impl crate::models::CausalLm for Roomless {
        type Cache = Vec<u32>;

        fn new_cache(&self) -> Vec<u32> {
            Vec::new()
        }

        fn forward(&self, new_ids: &[u32], past: usize, cache: &mut Vec<u32>, device: &burn::tensor::Device) -> Tensor<2> {
            use std::sync::atomic::Ordering::SeqCst;
            assert_eq!(cache.len(), past, "the cache holds exactly the tokens before this forward");
            if self.calls.fetch_add(1, SeqCst) + 1 == self.fail_at.load(SeqCst) {
                // Half-fed, then the allocation that was not there.
                cache.extend_from_slice(&new_ids[..new_ids.len() / 2]);
                panic!("failed to reserve 8 bytes of device memory: out of device memory allocating 8 bytes");
            }
            cache.extend_from_slice(new_ids);
            let peak = usize::try_from(cache.last().copied().unwrap_or(0) + 1).unwrap() % 8;
            let mut v = vec![0.0f32; 8];
            v[peak] = 9.0;
            Tensor::<1>::from_floats(v.as_slice(), device).reshape([1, 8])
        }

        fn is_eos(&self, _id: u32) -> bool {
            false
        }

        fn make_room_after_failure(&self) -> bool {
            self.freed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            true
        }
    }

    impl crate::spec::SpecCache for Vec<u32> {
        fn can_truncate(&self) -> bool {
            true
        }
        fn truncate_to(&mut self, len: usize) {
            self.truncate(len);
        }
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }

    #[tokio::test]
    async fn an_ordinary_step_that_finds_no_room_reads_the_chat_again() {
        use std::sync::atomic::Ordering::SeqCst;
        let device = crate::backend::cpu_device();
        let run = |fail_at: usize| {
            let m = Roomless { fail_at: fail_at.into(), calls: 0.into(), freed: 0.into() };
            let device = device.clone();
            async move {
                let out = speculative_loop(&m, &[1, 2], 5, &SamplerOptions::greedy(), &device, |_| ControlFlow::Continue(()), crate::spec::Mode::Off).await.unwrap();
                (out.ids, m.freed.load(SeqCst))
            }
        };
        let (want, freed) = run(0).await;
        assert_eq!(freed, 0);
        // Fail the prefill, then a decode step: the same words either way,
        // none lost or repeated, and room was freed for the retry.
        for fail_at in [1, 3] {
            let (ids, freed) = run(fail_at).await;
            assert_eq!(ids, want, "fail_at {fail_at}");
            assert_eq!(freed, 1, "fail_at {fail_at}");
        }
    }

    #[tokio::test]
    async fn generate_loop_cancels_cooperatively_between_tokens() {
        let device = crate::backend::cpu_device();
        let mut streamed = Vec::new();
        let out = generate_loop(
            toy_step(&device),
            &[1],
            100,
            &SamplerOptions::greedy(),
            |_| false, // no EOS: only the callback can stop this
            |id| {
                streamed.push(id);
                if streamed.len() == 2 {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids.len(), 2, "break after the 2nd token stops the loop");
        assert_eq!(streamed, out.ids, "every emitted token was streamed");
        assert_eq!(out.finish, Finish::Cancelled);
    }

    /// A prompt is handed over in pieces of the size the model asked for.
    #[tokio::test]
    async fn a_prompt_goes_over_in_the_models_pieces() {
        let device = crate::backend::cpu_device();
        let mut model = toy_step(&device);
        let mut fed = Vec::new();
        let step = |ids: &[u32], past: usize, need_logits: bool| {
            fed.push((past, ids.len(), need_logits));
            model(ids, past, need_logits)
        };
        generate_loop_from(step, &[1; 5000], 100, 2048, 1, &SamplerOptions::greedy(), |_| false, |_: u32| ControlFlow::Continue(()), None)
            .await
            .unwrap();
        assert_eq!(fed, [(100, 2048, false), (2148, 2048, false), (4196, 804, true)]);
    }

    /// A caller that goes away while the prompt is still being read stops the
    /// prefill before its next chunk: a 4,800-token prompt was ten minutes of
    /// prefill on a split 27B in production (2026-10-05), all of it for a
    /// client that had hung up after two.
    #[tokio::test]
    async fn an_abandoned_generation_stops_between_prefill_chunks() {
        let device = crate::backend::cpu_device();
        let chunk = prefill_chunk_len();
        // Three chunks — one, if this environment turned chunking off.
        let len = chunk.saturating_mul(2).saturating_add(1).min(8192);
        let prompt = vec![1u32; len];
        let cancel = Cancel::default();
        let mut forwards = 0usize;
        let mut model = toy_step(&device);
        let step = |ids: &[u32], past: usize, need_logits: bool| {
            forwards += 1;
            cancel.cancel(); // the client hangs up during the first chunk
            model(ids, past, need_logits)
        };
        let out = generate_loop(
            step,
            &prompt,
            100,
            &SamplerOptions::greedy(),
            |_| false,
            Cancellable {
                on_token: |_: u32| ControlFlow::Continue(()),
                cancel: &cancel,
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(forwards, 1, "a forward ran after the caller abandoned it");
        assert_eq!(out.finish, Finish::Cancelled);
        assert_eq!(
            out.ids.is_empty(),
            len > chunk,
            "an unfinished prompt picks no token"
        );
    }

    /// Abandoned before it began — the client left while the request waited
    /// for the model — it runs no forward at all.
    #[tokio::test]
    async fn a_generation_abandoned_before_it_starts_runs_no_forward() {
        let cancel = Cancel::default();
        cancel.cancel();
        let mut forwards = 0usize;
        let out = generate_loop(
            |_, _, _| {
                forwards += 1;
                None
            },
            &[1, 2, 3],
            4,
            &SamplerOptions::greedy(),
            |_| false,
            Cancellable {
                on_token: |_: u32| ControlFlow::Continue(()),
                cancel: &cancel,
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(forwards, 0);
        assert_eq!(
            out,
            Generated {
                ids: Vec::new(),
                logprobs: Vec::new(),
                finish: Finish::Cancelled
            }
        );
    }

    /// Raised on another thread — the decode thread, a dropped response body —
    /// it wakes a task waiting on it; raised already, the wait is over at once.
    #[tokio::test]
    async fn a_raised_cancel_wakes_whoever_waits_on_it() {
        let cancel = Cancel::default();
        let raiser = cancel.clone();
        let thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            raiser.cancel();
        });
        tokio::time::timeout(std::time::Duration::from_secs(10), cancel.cancelled())
            .await
            .expect("the raise woke the waiter");
        thread.join().expect("raiser");
        assert!(cancel.is_cancelled());
        tokio::time::timeout(std::time::Duration::from_millis(100), cancel.cancelled())
            .await
            .expect("an already raised cancel does not wait");
    }

    /// Running out of budget is told apart from the model ending the answer:
    /// it is what a client sees as `done_reason: "length"`.
    #[tokio::test]
    async fn generate_loop_that_spends_its_budget_stops_for_length() {
        let device = crate::backend::cpu_device();
        let out = generate_loop(
            toy_step(&device),
            &[1],
            3,
            &SamplerOptions::greedy(),
            |_| false,
            |_| std::ops::ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids, vec![2, 3, 2]);
        assert_eq!(out.finish, Finish::Length);
    }

    /// A generation that spends its budget stops before the next forward:
    /// the prefill, then one step per token after the first — not one more,
    /// whose logits nothing would read. Each step feeds the token it was
    /// given at the position after the last. A one-token probe is the
    /// prefill alone, where the wasted step had doubled its cost.
    #[tokio::test]
    async fn generate_loop_does_not_step_past_its_budget() {
        /// The `(ids, past)` of every `step` call, in order.
        type Steps = Vec<(Vec<u32>, usize)>;
        let device = crate::backend::cpu_device();
        let expected: [(usize, Vec<u32>, Steps); 2] = [
            (
                3,
                vec![2, 3, 2],
                vec![(vec![1, 1], 0), (vec![2], 2), (vec![3], 3)],
            ),
            (1, vec![2], vec![(vec![1, 1], 0)]),
        ];
        for (budget, ids, want) in expected {
            let mut toy = toy_step(&device);
            let mut steps = Vec::new();
            let out = generate_loop(
                |ids: &[u32], past: usize, need_logits: bool| {
                    steps.push((ids.to_vec(), past));
                    toy(ids, past, need_logits)
                },
                &[1, 1],
                budget,
                &SamplerOptions::greedy(),
                |_| false,
                |_| std::ops::ControlFlow::Continue(()),
                None,
            )
            .await
            .unwrap();
            assert_eq!(out.ids, ids, "budget {budget}");
            assert_eq!(out.finish, Finish::Length, "budget {budget}");
            assert_eq!(steps, want, "budget {budget}");
        }
    }

    /// Accepts anything; its value closes after `.0` tokens.
    struct CloseAfter(usize);

    impl Constraint for CloseAfter {
        fn allows(&self, _: u32) -> bool {
            true
        }

        fn accept(&mut self, _: u32) {
            self.0 = self.0.saturating_sub(1);
        }

        fn is_complete(&self) -> bool {
            self.0 == 0
        }
    }

    /// A value that closes stops the answer, not the budget — even when it
    /// closes on the budget's last token.
    #[tokio::test]
    async fn generate_loop_stops_when_the_constrained_value_closes() {
        let device = crate::backend::cpu_device();
        for (closes_after, budget) in [(2, 5), (3, 3)] {
            let mut constraint = CloseAfter(closes_after);
            let out = generate_loop(
                toy_step(&device),
                &[1],
                budget,
                &SamplerOptions::greedy(),
                |_| false,
                |_| std::ops::ControlFlow::Continue(()),
                Some(&mut constraint),
            )
            .await
            .unwrap();
            assert_eq!(out.ids.len(), closes_after);
            assert_eq!(out.finish, Finish::Complete, "{closes_after} in {budget}");
        }
    }

    #[test]
    fn top_k_ids_orders_descending() {
        let v = [0.1f32, 5.0, -2.0, 3.0];
        assert_eq!(top_k_ids(&v, 3), vec![1, 3, 0]);
    }

    #[test]
    fn speculative_greedy_equals_plain_greedy_on_a_toy_qwen3() {
        let device = crate::backend::cpu_device();
        let m = crate::onboard::toys::served(&device);
        let (drafted, kept) = spec_check::greedy_identical(&m, 40);
        assert!(drafted > 0, "prompt lookup must have drafted");
        eprintln!("qwen3 toy: drafted {drafted}, kept {kept}");
    }

    /// A seeded sampled sequence decodes the same tokens with speculative
    /// drafts verified as one token at a time: each draw is the position's,
    /// not the stream's next (what kept a batch and a lone `generate` apart).
    #[test]
    fn speculative_seeded_sampling_equals_plain_sampling() {
        let device = crate::backend::cpu_device();
        let mut drafted = 0;
        // Warm enough that seeds give different answers, and cool enough
        // that a few of them repeat, for drafts to change which draw lands
        // where.
        let m = crate::onboard::toys::served(&device);
        for (seed, temperature) in (0..64).zip([5.0, 10.0].into_iter().cycle()) {
            let opts = SamplerOptions { temperature, top_p: 0.95, top_k: 20, seed, ..SamplerOptions::default() };
            drafted += spec_check::identical(&m, &opts, 24).0;
        }
        assert!(drafted > 0, "prompt lookup must have drafted");
    }

    /// A sampled answer of a routed model stops at once when its reader does,
    /// and the same seed gives the same tokens again; another seed others.
    #[tokio::test]
    async fn a_seeded_answer_cut_short_is_the_start_of_the_same_one() {
        let device = crate::backend::cpu_device();
        let m = crate::onboard::toys::served(&device);
        let run = async |seed: u64, budget: usize, stop: usize| {
            // The toy is sure of itself: this hot, seeds differ.
            let opts = SamplerOptions { temperature: 20.0, top_p: 0.95, top_k: 20, seed, ..SamplerOptions::default() };
            let mut streamed = Vec::new();
            let until = |id| {
                streamed.push(id);
                if streamed.len() == stop { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
            };
            let out = crate::capture::generate_auto(&m, &[5, 17, 40], budget, &opts, &device, until, None).await.unwrap();
            assert_eq!(out.ids, streamed, "every token was streamed");
            out
        };
        let mut others = 0;
        for seed in 0..8 {
            let whole = run(seed, 24, usize::MAX).await;
            assert_eq!((whole.ids.len(), whole.finish), (24, Finish::Length));
            let cut = run(seed, 24, 8).await;
            assert_eq!(cut.finish, Finish::Cancelled);
            assert_eq!(cut.ids, whole.ids[..8]);
            assert_eq!(run(seed, 8, usize::MAX).await.ids, cut.ids);
            others += usize::from(run(seed + 100, 24, usize::MAX).await.ids != whole.ids);
        }
        assert!(others > 0, "the seed is used");
    }

    /// Allows only the next of `.0`.
    struct Dictated(std::collections::VecDeque<u32>);

    impl Constraint for Dictated {
        fn allows(&self, id: u32) -> bool {
            self.0.front() == Some(&id)
        }

        fn accept(&mut self, _: u32) {
            self.0.pop_front();
        }

        fn is_complete(&self) -> bool {
            self.0.is_empty()
        }
    }

    /// Tool calls in both conventions, decoded by a routed toy whose tokens
    /// are letters (it is told which: its weights know none), read back from
    /// the text its tokens spell as they are streamed.
    #[tokio::test]
    async fn tool_calls_are_read_from_what_a_routed_model_decodes() {
        let device = crate::backend::cpu_device();
        let m = crate::onboard::toys::served(&device);
        let spelt = |id: u32| if id == 95 { '\n' } else { char::from(u8::try_from(id + 32).unwrap()) };
        let hermes = "Let me look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let pythonic = "<|tool_call_start|>[get_weather(city=\"Paris\")]<|tool_call_end|>";
        for (text, prose) in [(hermes, "Let me look."), (pythonic, "")] {
            let ids: Vec<u32> = text.chars().map(|c| if c == '\n' { 95 } else { u32::from(c) - 32 }).collect();
            let mut only = Dictated(ids.iter().copied().collect());
            let mut said = String::new();
            let until = |id| {
                said.push(spelt(id));
                ControlFlow::Continue(())
            };
            let out = crate::capture::generate_auto(&m, &[5, 17, 40], 400, &SamplerOptions::greedy(), &device, until, Some(&mut only)).await.unwrap();
            assert_eq!((out.finish, &out.ids), (Finish::Complete, &ids));
            let read = if text == hermes { crate::chat::parse_tool_calls(&said).unwrap() } else { crate::chat::parse_tool_calls_lfm(&said).unwrap() };
            assert_eq!(read.1, prose);
            assert_eq!(read.0.len(), 1);
            assert_eq!((read.0[0].name.as_str(), read.0[0].arguments["city"].as_str()), ("get_weather", Some("Paris")));
        }
    }

    #[tokio::test]
    async fn speculative_sampling_keeps_the_sampler_distribution() {
        // Row 0 predicts the draft's slot; row 1 the bonus. Draft = id 1.
        let device = crate::backend::cpu_device();
        let row0 = [0.0f32, 1.0, 0.5, -1.0];
        let opts = SamplerOptions {
            temperature: 1.0,
            top_p: 1.0,
            ..SamplerOptions::default()
        };
        let (idx, probs) = nucleus(&row0, &opts, &[], |_| true).unwrap();
        let mass: f32 = probs.iter().sum();
        let want = |id: u32| probs[idx.iter().position(|&c| c == id).unwrap()] / mass;
        let n = 20_000u32;
        let mut hits = [0u32; 4];
        for seed in 0..u64::from(n) {
            let mut picker = Picker::new(&SamplerOptions { seed, ..opts.clone() });
            let rows = Tensor::<1>::from_floats(
                [row0.as_slice(), &[0.0, 0.0, 9.0, 0.0]].concat().as_slice(),
                &device,
            )
            .reshape([2, 4]);
            let (kept, follow) = picker.verify(rows, 1, &[1], 0).await.unwrap();
            let first = if kept == 1 { 1 } else { follow };
            hits[first as usize] += 1;
        }
        for id in 0..4u32 {
            let got = f64::from(hits[id as usize]) / f64::from(n);
            let p = f64::from(want(id));
            assert!((got - p).abs() < 0.015, "id {id}: sampled {got:.4}, distribution {p:.4}");
        }
    }

    #[tokio::test]
    async fn greedy_verify_keeps_the_matching_prefix_and_returns_the_correction() {
        let device = crate::backend::cpu_device();
        // p = 2 pending rows (row 0 ignored); argmax of rows 1..: 5, 6, 2, 7.
        let mut v = vec![0.0f32; 5 * 8];
        for (r, a) in [(0, 1), (1, 5), (2, 6), (3, 2), (4, 7)] {
            v[r * 8 + a] = 9.0;
        }
        let rows = || Tensor::<1>::from_floats(v.as_slice(), &device).reshape([5, 8]);
        let mut picker = Picker::new(&SamplerOptions::greedy());
        assert_eq!(picker.verify(rows(), 2, &[5, 6, 3], 0).await.unwrap(), (2, 2));
        assert_eq!(picker.verify(rows(), 2, &[5, 6, 2], 0).await.unwrap(), (3, 7));
        assert_eq!(picker.verify(rows(), 2, &[4, 6, 2], 0).await.unwrap(), (0, 5));
    }

    #[tokio::test]
    async fn suppress_and_timestamp_rule_enforces_whisper_no_timestamp_semantics() {
        let device = crate::backend::cpu_device();
        // Vocab 6: 0..=2 text, 3 = EOS, 4..=5 timestamps/specials above EOS.
        // Step 0: id 5 (special) and id 1 (suppress) and id 3 (begin_suppress=EOS) are blocked -> picks 2.
        // Step 1: id 3 (EOS) is now allowed -> picks 3 and stops.
        let rows: [[f32; 6]; 2] = [
            [0.0, 9.0, 2.0, 8.0, 10.0, 11.0],
            [0.0, 9.0, 1.0, 8.0, 10.0, 11.0],
        ];
        let rule = SuppressAndTimestamp::no_timestamps(vec![1], vec![3], 3);
        let opts = SamplerOptions {
            logprobs: true,
            logit_rules: vec![Arc::new(rule)],
            ..SamplerOptions::greedy()
        };
        let out = generate_loop(
            |_ids, past, _need| {
                let row = rows[past.min(1)];
                Some(Tensor::<1>::from_floats(row, &device).reshape([1, 6]))
            },
            &[0],
            8,
            &opts,
            |id| id == 3,
            |_| ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids, vec![2]);
        assert_eq!(out.finish, Finish::Eos);
        assert_eq!(out.logprobs.len(), 2, "emitted token + EOS logprob");
        // Logprobs are computed over raw unmasked logits.
        assert!((out.logprobs[0] - log_softmax_at(&rows[0], 2)).abs() < 1e-6);
        assert!((out.logprobs[1] - log_softmax_at(&rows[1], 3)).abs() < 1e-6);
    }

    #[tokio::test]
    async fn suppress_and_timestamp_rule_enforces_whisper_timestamp_alternation_and_monotonicity() {
        let device = crate::backend::cpu_device();
        // Vocab 8:
        //   0, 1 = text tokens
        //   2 = EOS
        //   3 = <|notimestamps|>
        //   4..=7 = timestamps <|0.00|>, <|0.02|>, <|0.04|>, <|0.06|>
        let ts = TimestampRules {
            timestamp_begin: 4,
            timestamp_end: Some(7),
            eos_id: 2,
            no_timestamps_id: Some(3),
            max_initial_timestamp_id: Some(5), // initial timestamp capped at 5
            enabled: true,
        };
        let rule = SuppressAndTimestamp::with_timestamps(vec![], vec![], ts);
        let opts = SamplerOptions {
            logit_rules: vec![Arc::new(rule)],
            ..SamplerOptions::greedy()
        };
        // Step 0 (emitted=[]): must pick timestamp <= 5; id 7 (9.0) and text 0 (8.0) masked -> picks 5.
        // Step 1 (emitted=[5]): after opening timestamp, must pick text; timestamps 6/7 masked -> picks 0.
        // Step 2 (emitted=[5, 0]): text was last; timestamps <= 5 masked (monotonic);
        //   timestamp 6 (5.0) beats text 1 (1.0) -> picks closing timestamp 6.
        // Step 3 (emitted=[5, 0, 6]): after closing timestamp, must pick timestamp >= 6 or EOS (2);
        //   text 0 (9.0) masked, EOS (2) has 6.0 > ts 6/7 (1.0) -> picks EOS (2) and stops.
        let rows: [[f32; 8]; 4] = [
            [8.0, 0.0, 0.0, 10.0, 1.0, 4.0, 7.0, 9.0],
            [3.0, 1.0, 0.0, 10.0, 9.0, 9.0, 9.0, 9.0],
            [0.5, 1.0, 0.0, 10.0, 9.0, 9.0, 5.0, 2.0],
            [9.0, 9.0, 6.0, 10.0, 9.0, 9.0, 1.0, 1.0],
        ];
        let mut step_idx = 0usize;
        let out = generate_loop(
            |_ids, _past, _need| {
                let row = rows[step_idx.min(3)];
                step_idx += 1;
                Some(Tensor::<1>::from_floats(row, &device).reshape([1, 8]))
            },
            &[0],
            8,
            &opts,
            |id| id == 2,
            |_| ControlFlow::Continue(()),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out.ids, vec![5, 0, 6], "initial ts -> text -> monotonic closing ts -> EOS");
        assert_eq!(out.finish, Finish::Eos);
    }

    #[tokio::test]
    async fn suppress_and_timestamp_rule_composes_with_sampling_bias_and_constraint() {
        let device = crate::backend::cpu_device();
        // Rule suppresses id 0 and biases id 2 by +5.0; constraint allows {1, 2}.
        let rule = SuppressAndTimestamp {
            suppress: vec![0],
            logit_bias: vec![(2, 5.0)],
            ..SuppressAndTimestamp::default()
        };
        let opts = SamplerOptions {
            temperature: 0.7,
            top_k: 4,
            top_p: 1.0,
            seed: 42,
            logit_rules: vec![Arc::new(rule)],
            ..SamplerOptions::default()
        };
        struct OnlyOneOrTwo(usize);
        impl Constraint for OnlyOneOrTwo {
            fn allows(&self, id: u32) -> bool {
                id == 1 || id == 2
            }
            fn accept(&mut self, _: u32) {
                self.0 = self.0.saturating_sub(1);
            }
            fn is_complete(&self) -> bool {
                self.0 == 0
            }
        }
        let mut constraint = OnlyOneOrTwo(3);
        let out = generate_loop(
            |_ids, _past, _need| {
                Some(Tensor::<1>::from_floats([20.0, 0.0, 0.0, 20.0], &device).reshape([1, 4]))
            },
            &[0],
            5,
            &opts,
            |_| false,
            |_| ControlFlow::Continue(()),
            Some(&mut constraint),
        )
        .await
        .unwrap();
        assert_eq!(out.finish, Finish::Complete);
        assert_eq!(out.ids.len(), 3);
        assert!(out.ids.iter().all(|&id| id == 1 || id == 2));
        // With +5.0 bias on id 2 over equal base logits, id 2 dominates.
        assert!(out.ids.contains(&2));
    }
}
