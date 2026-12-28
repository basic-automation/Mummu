//! Decode-loop primitives shared by every causal model.
//!
//! On-device argmax, a top-k probe, temperature/top-p sampling with a
//! deterministic in-house RNG, and the streaming `generate_loop` driver with
//! cooperative cancellation ([`OnToken`], [`Cancel`]).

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

/// Sampling knobs for one generation. `temperature == 0` means exact greedy
/// (argmax stays on-device; nothing else is consulted).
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
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: DEFAULT_TOP_K,
            seed: 0,
        }
    }
}

impl SamplerOptions {
    /// Greedy decoding (temperature 0) — the parity-gate configuration.
    #[must_use]
    pub fn greedy() -> Self {
        Self::default()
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
    }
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
    sample_id_filtered(logits, opts, rng, |_| true)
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
    opts.validate();
    assert!(!logits.is_empty(), "sample_id: empty logits");
    assert!(
        logits.len() <= VOCAB_READBACK_BOUND,
        "sample_id: vocab {} exceeds the readback bound",
        logits.len()
    );
    assert!(
        opts.temperature > 0.0,
        "sample_id: temperature 0 is the argmax path"
    );

    let (idx, probs) = nucleus(logits, opts, allowed)?;
    let chosen = draw(&idx, &probs, rng);
    assert!(
        (chosen as usize) < logits.len(),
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
    allowed: impl Fn(u32) -> bool,
) -> Option<(Vec<u32>, Vec<f32>)> {
    // Top-k prefilter: O(vocab) partial select, then sort just the candidates.
    let k = opts.top_k.min(logits.len());
    let by_logit_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]);
    let mut idx = top_k_desc(logits, k);
    idx.sort_unstable_by(by_logit_desc);
    idx.retain(|&i| allowed(i));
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

    let by_logit_desc = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]);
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

/// Prompt tokens fed per prefill call (`MUMMU_PREFILL_CHUNK`; `0`/`off`
/// disables chunking).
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
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("MUMMU_PREFILL_CHUNK") {
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("off") => usize::MAX,
        Ok(v) => v.parse::<usize>().ok().filter(|&c| c >= 1).unwrap_or(1024),
        Err(_) => 1024,
    })
}

/// A caller's standing request to stop a generation it no longer wants.
///
/// Raised once — its client hung up — from anywhere ([`Self::cancel`]: any
/// thread, a `Drop`), and read wherever a generation can stop: before every
/// forward of [`generate_loop`] (through [`Cancellable`]) and between the
/// prefill chunks of a batch admission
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
    flag: AtomicBool,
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generated {
    pub ids: Vec<u32>,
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
/// is.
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
        let next = picker
            .pick(logits, argmax, constraint.as_deref(), past, &is_eos)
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
            break Finish::Eos;
        }
        out.push(next);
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
        tokio::task::yield_now().await;
        StepOut { logits, argmax } = {
            let _s = crate::prof::scope("step");
            step(&[next], past, true).expect("step must return logits when need_logits is true").into()
        };
        past += 1;
    };
    debug_assert!(out.len() <= max_tokens);
    Ok(Generated { ids: out, finish })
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
                    finish: Finish::Cancelled,
                });
            }
            let end = done.saturating_add(chunk).min(prompt_ids.len());
            let end = recorder.as_ref().map_or(end, |r| r.stop(done, end));
            let ids = &prompt_ids[done..end];
            if end == prompt_ids.len() {
                let _best = BestOnly::carry(best);
                last = Some(model.forward(ids, done, &mut cache, device));
            } else {
                model.forward_advance(ids, done, &mut cache, device);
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
    picker.accept = crate::spec::ACCEPT_STEPS.get(accept).copied().filter(|&r| r < 1.0 && opts.temperature == 0.0);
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
    let lazy_head = (auto || crate::spec::lazy_head_override().is_some()) && picker.greedy() && picker.accept.is_none() && crate::spec::lazy_head_pick(&key);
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
        tokio::task::yield_now().await;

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
                model.forward(&pending, past, &mut cache, device)
            };
            feed(model, &cache, &mut mtp, past, pending.len());
            past += pending.len();
            let rows = pending.len();
            pending.clear();
            next = check(picker.pick(logits, None, None, past, &is_eos).await?, past)?;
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
            model.forward_rows_hidden(&ids, past, &mut cache, device)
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
            model.forward_rows(&ids, past, &mut cache, device)
        };
        if rows.dims()[0] != ids.len() {
            // This model's head does not go through `logit_rows`: rewind
            // and decode plainly from here on.
            rows_ok = false;
            match snapshot {
                Some(s) => cache = s,
                None => cache.truncate_to(past),
            }
            let logits = model.forward(&pending, past, &mut cache, device);
            feed(model, &cache, &mut mtp, past, pending.len());
            past += pending.len();
            pending.clear();
            next = check(picker.pick(logits, None, None, past, &is_eos).await?, past)?;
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
    Ok(Generated { ids: out, finish })
}

/// One sequence's token choice: its sampler options and RNG, applied to a
/// row of logits — [`generate_loop`]'s pick, and every batched sequence's.
///
/// The constraint is the caller's (it also decides when to stop), and so is
/// EOS handling: a pick may BE the EOS id, which the caller does not emit.
pub struct Picker {
    opts: SamplerOptions,
    /// Lossy speculative acceptance: keep a draft whose probability is at
    /// least this share of the plain pick's (`None`: exact).
    pub accept: Option<f32>,
}

impl Picker {
    /// # Panics
    ///
    /// When `opts` is invalid (see [`sample_id_filtered`]).
    #[must_use]
    pub fn new(opts: &SamplerOptions) -> Self {
        opts.validate();
        Self { opts: opts.clone(), accept: None }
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

    /// Whether picks are greedy (an argmax) rather than sampled.
    #[must_use]
    pub fn greedy(&self) -> bool {
        self.opts.temperature == 0.0
    }

    /// Whether a pick and a check of drafts read of a row only which logit is
    /// the largest: greedy, every draft kept only where it is the pick. A
    /// constraint is the caller's to ask about.
    #[must_use]
    pub fn reads_best_only(&self) -> bool {
        self.greedy() && self.accept.is_none()
    }

    /// How many of a row's top logits a pick consults: 1 when greedy, else
    /// the sampler's `top_k` (0 when it reads the whole row).
    #[must_use]
    pub fn consults(&self) -> usize {
        if self.greedy() { 1 } else { self.opts.top_k }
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
        let greedy = self.greedy();
        let argmax_of = |l: Tensor<2>| async move {
            match argmax {
                Some(id) => Ok(id),
                None => argmax_id(l).await,
            }
        };
        let vocab = u32::try_from(logits.dims()[1]).expect("vocab size fits u32");
        Ok(match constraint {
            // Unconstrained: greedy keeps its argmax on-device and never
            // reads a vocabulary back.
            None => {
                if greedy {
                    argmax_of(logits).await?
                } else {
                    let v = read_logits(logits).await?;
                    sample_id(&v, &self.opts, &mut self.rng_at(past))
                }
            }
            Some(c) => {
                // EOS counts as legal only once the value is complete — the
                // rule that stops a model abandoning an object halfway and
                // handing the client something that cannot parse.
                let legal = |id: u32| {
                    if is_eos(id) {
                        c.is_complete()
                    } else {
                        c.allows(id)
                    }
                };
                if greedy {
                    // Fast path: test the model's own pick, which costs one
                    // automaton replay. A model already emitting valid JSON
                    // never pays for the readback the slow path needs.
                    let probe = argmax_of(logits.clone()).await?;
                    if probe < vocab && legal(probe) {
                        probe
                    } else {
                        let v = read_logits(logits).await?;
                        best_allowed(&v, legal).ok_or_else(|| no_legal_token(past))?
                    }
                } else {
                    // Sampling already reads the vocabulary back, so masking
                    // inside the top-k is the whole added cost.
                    let v = read_logits(logits).await?;
                    sample_id_filtered(&v, &self.opts, &mut self.rng_at(past), legal)
                        .or_else(|| best_allowed(&v, legal))
                        .ok_or_else(|| no_legal_token(past))?
                }
            }
        })
    }
}

impl Picker {
    /// Check `draft` against `rows` (`[p + draft.len(), vocab]` logits of a
    /// verify pass whose first `p` positions were already-accepted tokens):
    /// how many drafts are kept, and the token that follows them (the
    /// correction at the first rejection, else the bonus after the last).
    ///
    /// Greedy: a draft is kept while it is the row's argmax (one on-device
    /// argmax over every row, one small readback). Sampled: kept while it is
    /// the token the plain step would sample at its position (`past` is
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
        if self.greedy() {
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
            return Ok((kept, ids[kept]));
        }
        let v = read_logits(rows).await?;
        // Sampled: replay the plain step's draw at each drafted position and
        // keep the draft while it is what that step would have sampled. The
        // same tokens as decoding one at a time (so as a batch), and each
        // draft kept with probability p(draft) — the exact sampler.
        let at = |i: usize| self.rng_at(past + i);
        for (i, &d) in draft.iter().enumerate() {
            let pick = sample_id(&v[i * vocab..(i + 1) * vocab], &self.opts, &mut at(i));
            if pick != d {
                return Ok((i, pick));
            }
        }
        let t = draft.len();
        let follow = sample_id(&v[t * vocab..(t + 1) * vocab], &self.opts, &mut at(t));
        Ok((t, follow))
    }
}

impl Picker {
    /// The plain pick at position `at` from one logits row, and the
    /// probability a draft `d` and the pick have under the picker's own
    /// distribution (greedy: the row's softmax; sampled: the nucleus the
    /// plain step draws from, 0 outside it).
    fn pick_and_probs(&self, row: &[f32], at: usize, d: u32) -> (u32, f32, f32) {
        if self.greedy() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let pick = u32::try_from(row.iter().position(|&v| v == max).unwrap_or(0)).unwrap_or(0);
            let z: f32 = row.iter().map(|&v| (v - max).exp()).sum();
            let p = |i: u32| row.get(i as usize).map_or(0.0, |&v| (v - max).exp() / z);
            return (pick, p(d), p(pick));
        }
        let pick = sample_id(row, &self.opts, &mut self.rng_at(at));
        let (idx, probs) = nucleus(row, &self.opts, |_| true).expect("unfiltered nucleus is never empty");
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
            let (pick, pd, pp) = self.pick_and_probs(&v[i * vocab..(i + 1) * vocab], past + i, d);
            if pick == d {
                continue;
            }
            if pd > 0.0 && pd >= ratio * pp {
                let r = f64::from(pp.ln() - pd.ln()).max(0.0);
                SPEC_REGRET.with(|c| c.set(c.get() + r));
                continue;
            }
            return Ok((i, pick));
        }
        let t = draft.len();
        let (follow, _, _) = self.pick_and_probs(&v[t * vocab..(t + 1) * vocab], past + t, 0);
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
            let opts = SamplerOptions { temperature, top_p: 0.95, top_k: 20, seed };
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
            let opts = SamplerOptions { temperature: 20.0, top_p: 0.95, top_k: 20, seed };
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
        let (idx, probs) = nucleus(&row0, &opts, |_| true).unwrap();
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
}
