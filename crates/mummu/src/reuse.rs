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
//! Exactness: resuming at position `p` replays the same forward over the
//! remaining tokens that a full prefill runs over them (prefill and decode
//! are exact continuations of each other — the invariant chunked prefill
//! and speculative rewind already rely on). Only the chunk boundaries move,
//! which is the same freedom `prefill_chunk_len` already exercises.

use std::any::Any;
use std::sync::Mutex;

use burn::tensor::Device;

use crate::spec::SpecCache;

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
        Self { inner: Mutex::new(None), flex: crate::backend::is_flex(device) }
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
            let (pos, c) = &e.points[j];
            let mut cache = c.snapshot();
            if *pos > at {
                cache.truncate_to(at);
            }
            eprintln!("[mummu] prompt reuse: resumed at {at} of {} tokens", prompt.len());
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

    /// Forget everything (the model's weights or placement changed).
    pub fn clear(&self) {
        *self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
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
        Store { inner: Mutex::new(None), flex: true }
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
    fn intervals_cap_the_points() {
        assert_eq!(point_interval(4096, 512), 512);
        assert_eq!(point_interval(8192, 512), 1024);
        assert_eq!(point_interval(100, 512), 512);
    }
}
