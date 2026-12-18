//! Cross-request prompt reuse: decode state kept after a generation and
//! resumed by the next request that shares a token prefix with it.
//!
//! A chat's turn `n + 1` re-sends turn `n`'s prompt and reply as its own
//! prefix; prefilling that again is most of its time to first token. A
//! [`Store`] (one per loaded model, owned by the caller) keeps, per finished
//! prefill, the prompt's tokens and the state its prefill reached at one or
//! more positions ("points"). Decode-computed states are not kept: their
//! kernels round differently from a prefill's, and the drift shows at the
//! next turn (see `decode::speculative_loop_reusing`). A new prompt resumes from the entry sharing the
//! longest common prefix with it:
//!
//! * a truncatable state (pure attention KV) resumes from any point at or
//!   past the common prefix, truncated to it ([`SpecCache::truncate_to`]);
//! * a recurrent state (conv windows, `DeltaNet` memory) cannot rewind, so it
//!   resumes from the nearest point at or before the common prefix. Those
//!   points are taken during prefill at an interval chosen from the prompt
//!   length (at most [`MAX_POINTS`] per entry, on prefill chunk boundaries,
//!   where a snapshot costs only handle clones).
//!
//! Generic over the decode state ([`SpecCache`]): no model is named here.
//! Cross-session by construction: every entry of the model's store is a
//! candidate, whichever client produced it. Bounded by a byte budget decided
//! from what the device has free (an eighth of `MemAvailable` on the host, a
//! quarter of free VRAM on a card), evicting least recently used entries.
//!
//! Chosen by auto, not assumed: a store starts out judging. Its first
//! [`JUDGE_HITS`] hits each run the prompt three ways — a whole prefill
//! (the reference), a whole prefill with a chunk boundary moved to the
//! resume point (the floor: the one freedom a resume exercises, which
//! `prefill_chunk_len` already exercises), and the resume itself — and
//! serve the whole prefill. A hit passes when the resumed last-position
//! logits agree with the reference's argmax, their KL to the reference is
//! no worse than the floor's (plus [`KL_EPS`] of float noise), and the
//! resume is faster. All hits passing accepts reuse for the store; one
//! failure rejects it (until the store is cleared). `MUMMU_AUTO=off` turns
//! reuse off with the rest of auto.
//!
//! Exactness: resuming at position `p` replays the same forward over the
//! remaining tokens that a full prefill runs over them (prefill and decode
//! are exact continuations of each other — the invariant chunked prefill
//! and speculative rewind already rely on). Only the chunk boundaries move,
//! which is the same freedom `prefill_chunk_len` already exercises.

use std::any::Any;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use burn::tensor::Device;

use crate::models::CausalLm;
use crate::spec::SpecCache;

/// Hits judged before a store accepts reuse.
pub const JUDGE_HITS: u32 = 3;

/// KL a resumed prefill may exceed the floor by: f32 summation noise on a
/// floor that came out exactly 0.
pub const KL_EPS: f64 = 1e-6;

/// The auto verdict on reuse for one store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// `passed` hits judged so far, all passing.
    Judging { passed: u32 },
    Accepted,
    Rejected,
}

/// Points kept per entry for a state that cannot truncate.
pub const MAX_POINTS: usize = 8;

/// Hard cap on entries, whatever their measured size (a state that reports
/// no bytes still cannot grow the store without bound).
const MAX_ENTRIES: usize = 32;

struct Entry<C> {
    /// The tokens the cache positions stand for (`points` index into it).
    tokens: Vec<u32>,
    /// `(position, state holding exactly [0, position))`, ascending.
    points: Vec<(usize, C)>,
    used: u64,
    bytes: u64,
}

struct Entries<C> {
    list: Vec<Entry<C>>,
    clock: u64,
}

/// One model's reuse store. Holds states of whatever cache type the model
/// decodes with; a lookup with another type finds nothing.
pub struct Store {
    inner: Mutex<Option<Box<dyn Any + Send>>>,
    flex: bool,
    verdict: Mutex<Verdict>,
    warned: AtomicBool,
}

/// Where a prompt's prefill resumes: `cache` holds positions `[0, at)`.
pub struct Resume<C> {
    pub at: usize,
    pub cache: C,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The prefill points a recurrent state is snapshotted at, for a prompt of
/// `len` tokens prefilled in chunks of `chunk`: chunk boundaries spaced so
/// that at most [`MAX_POINTS`] are taken (the end is always taken).
#[must_use]
pub fn point_interval(len: usize, chunk: usize) -> usize {
    let chunk = chunk.max(1);
    let chunks = len.div_ceil(chunk);
    chunks.div_ceil(MAX_POINTS).max(1) * chunk
}

impl Store {
    #[must_use]
    pub fn new(device: &Device) -> Self {
        Self::with_flex(crate::backend::is_flex(device))
    }

    fn with_flex(flex: bool) -> Self {
        Self { inner: Mutex::new(None), flex, verdict: Mutex::new(Verdict::Judging { passed: 0 }), warned: AtomicBool::new(false) }
    }

    /// Where auto stands on reuse for this store.
    pub fn verdict(&self) -> Verdict {
        *self.verdict.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The resume point the request path uses: [`Self::resume`] once auto
    /// has accepted reuse, nothing once it rejected it, and while judging,
    /// nothing either — the hit is judged ([`Self::judge`]) and the request
    /// prefills in full.
    pub fn resume_for<M: CausalLm + ?Sized>(&self, model: &M, prompt: &[u32], device: &Device) -> Option<Resume<M::Cache>> {
        if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        match self.verdict() {
            Verdict::Rejected => None,
            Verdict::Accepted => self.resume::<M::Cache>(prompt),
            Verdict::Judging { .. } => {
                let r = self.lookup::<M::Cache>(prompt, false)?;
                self.judge(model, prompt, r, device);
                None
            }
        }
    }

    /// Judge one hit (see the module docs) and fold it into the verdict.
    fn judge<M: CausalLm + ?Sized>(&self, model: &M, prompt: &[u32], r: Resume<M::Cache>, device: &Device) {
        let chunk = crate::decode::prefill_chunk_len();
        let t = Instant::now();
        let full = prefill(model, prompt, 0, model.new_cache(), &[], chunk, device);
        let t_full = t.elapsed();
        let floor = prefill(model, prompt, 0, model.new_cache(), &[r.at], chunk, device);
        let t = Instant::now();
        let resumed = prefill(model, prompt, r.at, r.cache, &[], chunk, device);
        let t_resumed = t.elapsed();
        let (kl_floor, _) = kl(&full, &floor);
        let (kl_r, same) = kl(&full, &resumed);
        let pass = same && kl_r <= kl_floor + KL_EPS && t_resumed < t_full;
        let mut v = self.verdict.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let next = match (*v, pass) {
            (Verdict::Judging { passed }, true) if passed + 1 >= JUDGE_HITS => Verdict::Accepted,
            (Verdict::Judging { passed }, true) => Verdict::Judging { passed: passed + 1 },
            (Verdict::Judging { .. }, false) => Verdict::Rejected,
            (done, _) => done,
        };
        *v = next;
        eprintln!(
            "[mummu] auto: prompt reuse at {} of {}: KL {kl_r:.2e} (floor {kl_floor:.2e}), argmax {}, {:.0} ms vs {:.0} ms full -> {next:?}",
            r.at,
            prompt.len(),
            if same { "agrees" } else { "differs" },
            t_resumed.as_secs_f64() * 1e3,
            t_full.as_secs_f64() * 1e3,
        );
    }

    fn budget(&self, held: u64) -> u64 {
        if self.flex {
            crate::auto::mem_available_bytes().map_or(0, |b| (b + held) / 8)
        } else {
            crate::vram::memory().map_or(0, |m| (m.free + held) / 4)
        }
    }

    fn with<C: SpecCache + Send + 'static, R>(&self, f: impl FnOnce(&mut Entries<C>) -> R) -> R {
        let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !g.as_ref().is_some_and(|b| b.is::<Entries<C>>()) {
            *g = Some(Box::new(Entries::<C> { list: Vec::new(), clock: 0 }));
        }
        let e = g.as_mut().and_then(|b| b.downcast_mut::<Entries<C>>()).expect("just set");
        f(e)
    }

    /// The best resume point for `prompt`: the most positions of it already
    /// computed, never all of them (the last prompt token is always run, it
    /// produces the first logits). `None` when nothing is shared.
    pub fn resume<C: SpecCache + Send + 'static>(&self, prompt: &[u32]) -> Option<Resume<C>> {
        let r = self.lookup(prompt, true)?;
        eprintln!("[mummu] prompt reuse: resumed at {} of {} tokens", r.at, prompt.len());
        Some(r)
    }

    /// [`Self::resume`]'s search. With `take`, a truncatable state whose
    /// whole entry the prompt extends is moved out rather than copied: the
    /// request's own [`Self::keep`] replaces that entry anyway.
    fn lookup<C: SpecCache + Send + 'static>(&self, prompt: &[u32], take: bool) -> Option<Resume<C>> {
        if prompt.len() < 2 {
            return None;
        }
        self.with::<C, _>(|es| {
            let limit = prompt.len() - 1;
            let mut best: Option<(usize, usize, usize)> = None; // (at, entry, point)
            for (i, e) in es.list.iter().enumerate() {
                let lcp = common(&e.tokens, prompt).min(limit);
                for (j, (pos, c)) in e.points.iter().enumerate() {
                    let at = if *pos <= lcp {
                        *pos
                    } else if c.can_truncate() {
                        lcp
                    } else {
                        continue;
                    };
                    if at > 0 && best.is_none_or(|b| at > b.0) {
                        best = Some((at, i, j));
                    }
                }
            }
            let (at, i, j) = best?;
            es.clock += 1;
            let e = &mut es.list[i];
            e.used = es.clock;
            let extends = common(&e.tokens, prompt) == e.tokens.len();
            let (pos, c) = &e.points[j];
            let pos = *pos;
            let mut cache = if take && extends && c.can_truncate() {
                es.list.swap_remove(i).points.swap_remove(j).1
            } else {
                c.snapshot()
            };
            if pos > at {
                cache.truncate_to(at);
            }
            Some(Resume { at, cache })
        })
    }

    /// Keep `points` (states over `tokens[..pos]`) for later requests.
    /// Entries the new one covers (their tokens a prefix of `tokens`, every
    /// point of theirs reproducible from the new one) are replaced; the
    /// least recently used go until the store fits its budget.
    pub fn keep<C: SpecCache + Send + 'static>(&self, tokens: &[u32], mut points: Vec<(usize, C)>) {
        points.retain(|(p, _)| *p > 0 && *p <= tokens.len());
        if points.is_empty() {
            return;
        }
        points.sort_by_key(|(p, _)| *p);
        self.with::<C, _>(|es| {
            let truncatable = points.iter().all(|(_, c)| c.can_truncate());
            // Merge entries this one extends: their points stay valid for it.
            let mut i = 0;
            while i < es.list.len() {
                let old = &es.list[i];
                if old.tokens.len() <= tokens.len() && common(&old.tokens, tokens) == old.tokens.len() {
                    let old = es.list.swap_remove(i);
                    if !truncatable {
                        for (p, c) in old.points {
                            if !points.iter().any(|(q, _)| *q == p) {
                                points.push((p, c));
                            }
                        }
                    }
                } else {
                    i += 1;
                }
            }
            points.sort_by_key(|(p, _)| *p);
            // Thin to MAX_POINTS, always keeping the furthest.
            while points.len() > MAX_POINTS {
                // Drop the point whose gap to its predecessor is smallest.
                let k = (1..points.len() - 1)
                    .min_by_key(|&k| points[k].0 - points[k - 1].0)
                    .unwrap_or(0);
                points.remove(k);
            }
            let bytes = points.iter().map(|(_, c)| c.bytes()).sum();
            es.clock += 1;
            es.list.push(Entry { tokens: tokens.to_vec(), points, used: es.clock, bytes });
        });
        self.evict::<C>();
    }

    fn evict<C: SpecCache + Send + 'static>(&self) {
        let held = self.held::<C>();
        let budget = self.budget(held);
        if budget == 0 && !self.warned.swap(true, Ordering::Relaxed) {
            eprintln!("[mummu] prompt reuse: free memory unknown, keeping nothing");
        }
        self.with::<C, _>(|es| {
            let mut total: u64 = es.list.iter().map(|e| e.bytes).sum();
            while es.list.len() > MAX_ENTRIES || (total > budget && es.list.len() > 1) || (budget == 0 && !es.list.is_empty() && total > 0) {
                let Some((k, _)) = es.list.iter().enumerate().min_by_key(|(_, e)| e.used) else { break };
                total -= es.list[k].bytes;
                es.list.swap_remove(k);
            }
        });
    }

    fn held<C: SpecCache + Send + 'static>(&self) -> u64 {
        self.with::<C, _>(|es| es.list.iter().map(|e| e.bytes).sum())
    }

    /// [`Self::resume`] without moving anything out of the store and without
    /// a log line: what a hit would resume from (diagnostics, judges).
    pub fn peek<C: SpecCache + Send + 'static>(&self, prompt: &[u32]) -> Option<Resume<C>> {
        self.lookup(prompt, false)
    }

    /// Drop every kept state, keeping auto's verdict.
    pub fn forget(&self) {
        *self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Forget everything (the model's weights or placement changed).
    pub fn clear(&self) {
        *self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.verdict.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Verdict::Judging { passed: 0 };
    }
}

/// Last-position logits of `prompt[start..]` prefilled onto `cache` in
/// chunks of `chunk`, with extra chunk boundaries at `cuts`.
fn prefill<M: CausalLm + ?Sized>(model: &M, prompt: &[u32], start: usize, mut cache: M::Cache, cuts: &[usize], chunk: usize, device: &Device) -> Vec<f32> {
    let mut done = start;
    loop {
        let mut end = done.saturating_add(chunk.max(1)).min(prompt.len());
        if let Some(&c) = cuts.iter().find(|&&c| c > done && c < end) {
            end = c;
        }
        if end == prompt.len() {
            let t = model.forward(&prompt[done..end], done, &mut cache, device);
            return t.into_data().convert::<f32>().into_vec::<f32>().unwrap_or_default();
        }
        model.forward_advance(&prompt[done..end], done, &mut cache, device);
        done = end;
    }
}

/// KL(p || q) over softmaxed logits, and whether the argmaxes agree.
fn kl(p: &[f32], q: &[f32]) -> (f64, bool) {
    if p.is_empty() || p.len() != q.len() {
        return (f64::INFINITY, false);
    }
    let lse = |v: &[f32]| {
        let m = f64::from(v.iter().copied().fold(f32::MIN, f32::max));
        m + v.iter().map(|&x| (f64::from(x) - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    let d = p
        .iter()
        .zip(q)
        .map(|(&a, &b)| {
            let la = f64::from(a) - lp;
            la.exp() * (la - (f64::from(b) - lq))
        })
        .sum::<f64>()
        .max(0.0);
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0);
    (if d.is_finite() { d } else { f64::INFINITY }, am(p) == am(q))
}

/// Snapshots taken during a prefill, for [`Store::keep`].
pub struct Recorder<C> {
    interval: usize,
    truncatable: bool,
    pub points: Vec<(usize, C)>,
}

impl<C: SpecCache> Recorder<C> {
    #[must_use]
    pub fn new(len: usize, chunk: usize, cache: &C) -> Self {
        Self { interval: point_interval(len, chunk), truncatable: cache.can_truncate(), points: Vec::new() }
    }

    /// The prefill reached `done` (a chunk boundary, `end` the prompt end).
    pub fn at(&mut self, done: usize, end: usize, cache: &C) {
        if done == end || (!self.truncatable && done.is_multiple_of(self.interval)) {
            self.points.push((done, cache.snapshot()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Toy {
        len: usize,
        trunc: bool,
    }
    impl SpecCache for Toy {
        fn can_truncate(&self) -> bool {
            self.trunc
        }
        fn truncate_to(&mut self, len: usize) {
            self.len = self.len.min(len);
        }
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }

    fn store() -> Store {
        Store::with_flex(true)
    }

    #[test]
    fn truncatable_resumes_at_the_common_prefix() {
        let s = store();
        s.keep(&[1, 2, 3, 4, 5], vec![(5, Toy { len: 5, trunc: true })]);
        let r = s.resume::<Toy>(&[1, 2, 3, 9, 9]).expect("shared prefix");
        assert_eq!((r.at, r.cache.len), (3, 3));
        // Never the whole prompt: the last token must run.
        let r = s.resume::<Toy>(&[1, 2, 3, 4, 5]).expect("same prompt");
        assert_eq!(r.at, 4);
        assert!(s.resume::<Toy>(&[7, 7, 7]).is_none());
    }

    #[test]
    fn recurrent_resumes_from_the_nearest_point_before() {
        let s = store();
        s.keep(&[1, 2, 3, 4, 5, 6], vec![(2, Toy { len: 2, trunc: false }), (4, Toy { len: 4, trunc: false }), (6, Toy { len: 6, trunc: false })]);
        let r = s.resume::<Toy>(&[1, 2, 3, 4, 5, 0, 0]).expect("shared");
        assert_eq!(r.at, 4);
        let r = s.resume::<Toy>(&[1, 2, 3, 4, 5, 6, 7]).expect("extends");
        assert_eq!(r.at, 6);
    }

    #[test]
    fn an_extending_entry_replaces_the_one_it_covers() {
        let s = store();
        s.keep(&[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
        s.keep(&[1, 2, 3, 4, 5], vec![(5, Toy { len: 5, trunc: true })]);
        assert_eq!(s.with::<Toy, _>(|e| e.list.len()), 1);
    }

    #[test]
    fn kl_is_zero_on_equal_logits_and_flags_argmax() {
        let (d, same) = kl(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
        assert!(d.abs() < 1e-12 && same);
        let (d, same) = kl(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]);
        assert!(d > 0.1 && !same);
    }

    #[test]
    fn a_taken_entry_is_replaced_by_the_extending_keep() {
        let s = store();
        s.keep(&[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
        let r = s.resume::<Toy>(&[1, 2, 3, 4]).expect("extends");
        assert_eq!(r.at, 3);
        assert_eq!(s.with::<Toy, _>(|e| e.list.len()), 0);
        // A diverging prompt copies instead: the entry stays.
        s.keep(&[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
        let _ = s.resume::<Toy>(&[1, 2, 9]).expect("shared");
        assert_eq!(s.with::<Toy, _>(|e| e.list.len()), 1);
    }

    #[test]
    fn clear_restarts_the_judge() {
        let s = store();
        *s.verdict.lock().unwrap() = Verdict::Rejected;
        s.clear();
        assert_eq!(s.verdict(), Verdict::Judging { passed: 0 });
    }

    #[test]
    fn intervals_cap_the_points() {
        assert_eq!(point_interval(4096, 512), 512);
        assert_eq!(point_interval(8192, 512), 1024);
        assert_eq!(point_interval(100, 512), 512);
    }
}
