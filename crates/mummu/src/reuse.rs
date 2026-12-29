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
//!   where a snapshot costs only handle clones), and one where the next
//!   request is expected to part from this one. A prompt ends in the words
//!   that open the reply, and a chat's next request often writes another
//!   opening there (a reasoning block that history leaves out): how long that
//!   ending is, a store learns from the first request that replaced it
//!   ([`Store::learn_tail`]).
//!
//! Generic over the decode state ([`SpecCache`]): no model is named here.
//! Cross-session by construction: every entry of the model's store is a
//! candidate, whichever client produced it. Bounded by a byte budget decided
//! from what the device has free (an eighth of `MemAvailable` on the host, a
//! quarter of free VRAM on a card), evicting least recently used entries.
//!
//! Chosen by auto, not assumed: a store starts out judging. Its first
//! [`JUDGE_HITS`] hits each run the prompt twice more, from its start as
//! the kept state was read (the reference) and resumed. A hit passes by the rule every choice that rounds follows: the
//! resume's perplexity loss (its KL to the reference) is inside
//! [`crate::auto::QUALITY_BUDGET`], and it gains more time than it loses
//! quality; one over the budget rejects reuse for the store (until it is
//! cleared). The request itself is answered by a whole prefill meanwhile.
//! A program embedding Mummu without its server can instead settle the
//! verdict between requests with [`Store::judge_idle`], one kept entry at
//! a time, so its first follow-ups do not pay for the check. The
//! reference has the kept state's pieces, and its experts at the same places
//! ([`crate::nn::moe::lent_as`]); what follows the kept state is read in the
//! piece the driver hands the model ([`prompt_piece`]), so a model wholly
//! on the card, which runs in wider pieces than the usual chunk, is judged
//! on the pieces it runs. Some models magnify rounding:
//! Qwen4-35B moves by a KL of 0.003 to 0.046 with where a prompt is cut and by
//! 0.05 with where its experts ran, kept state or not. That rejected states
//! that were right. All hits passing accepts reuse,
//! for the weights on this machine where the store knows them
//! ([`Store::of`]). `MUMMU_AUTO=off` turns reuse off with the rest of auto.
//!
//! Exactness: resuming at position `p` replays the same forward over the
//! remaining tokens that a full prefill runs over them (prefill and decode
//! are exact continuations of each other — the invariant chunked prefill
//! and speculative rewind already rely on). Only the chunk boundaries move,
//! which is the same freedom `prefill_chunk_len` already exercises.
//!
//! Warm reopen: a store that knows its weights ([`Store::of`]) also writes
//! each kept entry to disk — the prompt's tokens, its points, and each
//! point's state as [`SpecCache::persist`] bytes — under a directory named
//! for the same key as its verdict, one file per entry named by the hash
//! of its tokens. A later process loads the entry sharing the longest
//! prefix with a new prompt back into the store, where the same judging
//! decides whether it may answer; the bytes restore the state exactly, so
//! a disk resume is the in-memory resume, one restart later. Writing runs
//! on a background thread (reading a card's KV back must not stall the
//! request that just prefilled), entries under [`MIN_PERSIST_TOKENS`]
//! tokens are not worth a file, and the directory is pruned to
//! [`MAX_DISK_ENTRIES`] entries / [`MAX_DISK_BYTES`]. `MUMMU_KV_PERSIST=off`
//! turns the disk half off; `MUMMU_AUTO=off` already turns all of reuse
//! off. A file whose header hash, checksum, or state shape does not verify
//! is ignored, never trusted.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Instant;

use burn::tensor::Device;

use crate::models::CausalLm;
use crate::spec::SpecCache;

/// Hits judged before a store accepts reuse.
pub const JUDGE_HITS: u32 = 3;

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

/// Shortest prompt whose state is written to disk: below this a prefill is
/// cheaper than the file.
const MIN_PERSIST_TOKENS: usize = 512;
/// Entries kept on disk per store, newest first.
const MAX_DISK_ENTRIES: usize = 8;
/// Bytes kept on disk per store, newest first. Raw KV is large; this is a
/// cache, not an archive.
const MAX_DISK_BYTES: u64 = 8 << 30;

/// A state and how the prompt was read into it.
#[derive(Clone)]
pub struct Kept<C> {
    cache: C,
    /// Where each piece ended, and the way its experts went
    /// ([`crate::nn::moe::way_lent`]).
    pieces: Vec<(usize, Option<usize>)>,
}

struct Entry<C> {
    /// The tokens the cache positions stand for (`points` index into it).
    tokens: Vec<u32>,
    /// `(position, state holding exactly [0, position))`, ascending.
    points: Vec<(usize, Kept<C>)>,
    used: u64,
    bytes: u64,
}

struct Entries<C> {
    list: Vec<Entry<C>>,
    clock: u64,
}

/// States that can go when something else needs their memory.
trait Shelf: Any + Send {
    /// Bytes that can go; without `newest`, all but the state most likely to
    /// be asked for next.
    fn bytes(&self, newest: bool) -> u64;
    /// Drop the oldest of them. `false`: there is none.
    fn drop_oldest(&mut self, newest: bool) -> bool;
}

impl<C: Send + 'static> Shelf for Entries<C> {
    fn bytes(&self, newest: bool) -> u64 {
        let last = self.list.iter().map(|e| e.used).max();
        self.list.iter().filter(|e| newest || Some(e.used) != last).map(|e| e.bytes).sum()
    }

    fn drop_oldest(&mut self, newest: bool) -> bool {
        if self.list.len() <= usize::from(!newest) {
            return false;
        }
        let oldest = (0..self.list.len()).min_by_key(|&i| self.list[i].used);
        oldest.map(|i| self.list.swap_remove(i)).is_some()
    }
}

/// The points of a prompt still being read. The last is the state it is read
/// into, which stays whatever is dropped here.
struct Taken<C>(Vec<(usize, Kept<C>)>);

impl<C: SpecCache + Send + 'static> Shelf for Taken<C> {
    fn bytes(&self, _: bool) -> u64 {
        self.0.iter().rev().skip(1).map(|(_, c)| c.cache.bytes()).sum()
    }

    fn drop_oldest(&mut self, _: bool) -> bool {
        let any = self.0.len() > 1;
        if any {
            self.0.remove(0);
        }
        any
    }
}

type Shelved = Mutex<Option<Box<dyn Shelf>>>;

/// Every shelf on an accelerator, stores before the prompts being read.
static SHELVES: Mutex<Vec<(bool, Weak<Shelved>)>> = Mutex::new(Vec::new());

fn shelve(reading: bool, s: &Arc<Shelved>) {
    let mut all = SHELVES.lock().unwrap_or_else(PoisonError::into_inner);
    all.retain(|(_, w)| w.strong_count() > 0);
    all.push((reading, Arc::downgrade(s)));
    all.sort_by_key(|x| x.0);
}

fn shelves() -> Vec<Arc<Shelved>> {
    SHELVES.lock().unwrap_or_else(PoisonError::into_inner).iter().filter_map(|(_, w)| w.upgrade()).collect()
}

/// Bytes of kept states on the accelerator. They are nobody's working
/// memory: a request that needs the room has it before any weight goes home.
/// Without `newest`, the state each store used last is left out: the request
/// about to start may go on from it.
#[must_use]
pub fn kept_bytes(newest: bool) -> u64 {
    shelves().iter().map(|s| s.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map_or(0, |b| b.bytes(newest))).sum()
}

/// Drop the oldest kept state on the accelerator. `false`: none is left.
pub fn drop_oldest(newest: bool) -> bool {
    shelves().iter().any(|s| s.lock().unwrap_or_else(PoisonError::into_inner).as_mut().is_some_and(|b| b.drop_oldest(newest)))
}

/// One model's reuse store. Holds states of whatever cache type the model
/// decodes with; a lookup with another type finds nothing.
pub struct Store {
    inner: Arc<Shelved>,
    flex: bool,
    verdict: Mutex<Verdict>,
    warned: AtomicBool,
    /// Tokens at a prompt's end that the next request replaces.
    tail: AtomicUsize,
    /// What the verdict and the tail are saved under.
    key: Option<String>,
    /// Disk entries (by token hash) already loaded into this store, so an
    /// evicted one is not read back on the next request.
    loaded: Mutex<std::collections::HashSet<u64>>,
}

/// What is saved of a store.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Saved {
    accepted: bool,
    tail: usize,
}

/// Where a prompt's prefill resumes: `cache` holds positions `[0, at)`.
pub struct Resume<C> {
    pub at: usize,
    pub cache: C,
    pieces: Vec<(usize, Option<usize>)>,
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
        let inner: Arc<Shelved> = Arc::default();
        if !flex {
            shelve(false, &inner);
        }
        Self { inner, flex, verdict: Mutex::new(Verdict::Judging { passed: 0 }), warned: AtomicBool::new(false), tail: AtomicUsize::new(0), key: None, loaded: Mutex::default() }
    }

    /// The store of the weights `id` ([`crate::auto::file_id`]) on `device`:
    /// starts with what this machine has learned of them.
    #[must_use]
    pub fn of(id: &str, device: &Device) -> Self {
        let (runtime, machine) = (crate::backend::runtime_name(device), crate::persist::machine_fingerprint());
        // v2: the judge reads in the driver's piece, so a verdict reached
        // reading the usual chunk says nothing about the pieces a model
        // wholly on the card runs, and is not carried over. The tail the
        // old key learned is no verdict, and is.
        let key = format!("reuse-v2-{id}-{runtime}-{machine}");
        let fresh = crate::persist::read(&key).is_none();
        let store = Self::new(device).saved_as(key);
        if fresh
            && let Some(was) = crate::persist::read(&format!("reuse-v1-{id}-{runtime}-{machine}")).and_then(|s| serde_json::from_str::<Saved>(&s).ok())
            && was.tail > 0
        {
            store.tail.store(was.tail, Ordering::Relaxed);
            store.save();
        }
        store
    }

    fn saved_as(mut self, key: String) -> Self {
        let was: Saved = crate::persist::read(&key).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        if was.accepted {
            self.verdict = Mutex::new(Verdict::Accepted);
        }
        self.tail = AtomicUsize::new(was.tail);
        self.key = Some(key);
        self
    }

    fn save(&self) {
        let now = Saved { accepted: self.verdict() == Verdict::Accepted, tail: self.tail.load(Ordering::Relaxed) };
        if let (Some(key), Ok(s)) = (&self.key, serde_json::to_string(&now)) {
            crate::persist::write(key, &s);
        }
    }

    /// A recorder for a prompt of `len` tokens read into `cache` in chunks of
    /// `chunk`.
    pub fn recorder<C: SpecCache + Send + 'static>(&self, len: usize, chunk: usize, cache: &C) -> Recorder<C> {
        let truncatable = cache.can_truncate();
        // Nobody resumes from a store auto rejected: its states would only
        // take memory from the requests.
        let off = self.verdict() == Verdict::Rejected;
        let tail = self.tail.load(Ordering::Relaxed);
        let cut = (!off && !truncatable && tail > 0 && tail < len).then(|| len - tail);
        let points: Arc<Shelved> = Arc::default();
        if !self.flex && !off && !truncatable {
            shelve(true, &points);
        }
        Recorder { off, interval: point_interval(len, chunk), truncatable, cut, points, pieces: Vec::new(), of: PhantomData }
    }

    /// `prompt` parts from a kept one before that one's end: when it ends in
    /// the same words that the kept one goes on with from there, those words
    /// only open a reply, and a state is worth keeping in front of them.
    fn learn_tail<C: SpecCache + Send + 'static>(&self, prompt: &[u32]) {
        let tail = self.with::<C, _>(|es| {
            let kept = es.list.iter().max_by_key(|e| (common(&e.tokens, prompt), e.used))?;
            let rest = &kept.tokens[common(&kept.tokens, prompt)..];
            (!rest.is_empty() && kept.tokens.len() < prompt.len() && prompt.ends_with(rest)).then_some(rest.len())
        });
        if let Some(n) = tail
            && self.tail.swap(n, Ordering::Relaxed) != n
        {
            self.save();
        }
    }

    /// Where auto stands on reuse for this store.
    pub fn verdict(&self) -> Verdict {
        *self.verdict.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The resume point the request path uses: [`Self::resume`] once auto
    /// has accepted reuse, nothing once it rejected it, and while judging,
    /// nothing either: the hit is judged ([`Self::judge`]) and the request
    /// prefills in full.
    pub fn resume_for<M: CausalLm + ?Sized>(&self, model: &M, prompt: &[u32], device: &Device) -> Option<Resume<M::Cache>> {
        if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        self.learn_tail::<M::Cache>(prompt);
        if self.verdict() != Verdict::Rejected {
            self.load_disk(model, prompt, device);
        }
        match self.verdict() {
            Verdict::Rejected => None,
            Verdict::Accepted => self.resume::<M::Cache>(prompt),
            Verdict::Judging { .. } => {
                // Judging runs what is not shared twice: only for a hit that
                // saves as much, never for two prompts that merely open alike.
                let r = self.lookup::<M::Cache>(prompt, false).filter(|r| 2 * r.at >= prompt.len())?;
                self.judge(model, prompt, r, device);
                None
            }
        }
    }

    /// One judging step in quiet time, for a program that embeds Mummu
    /// without its server: judge a kept entry against its own prompt, so
    /// the first follow-ups need not pay for the check inside the request.
    /// Call it between requests until it stops returning
    /// [`Verdict::Judging`]; each call judges at most one hit, and a call
    /// with nothing kept (or a verdict already reached) does nothing.
    /// The same entry may be judged more than once when it is all the
    /// store holds — weaker evidence than separate chats, and the request
    /// path's judging remains for whatever this leaves unsettled.
    pub fn judge_idle<M: CausalLm + ?Sized>(&self, model: &M, device: &Device) -> Verdict {
        if std::env::var("MUMMU_AUTO").is_ok_and(|v| v == "off" || v == "0") || !matches!(self.verdict(), Verdict::Judging { .. }) {
            return self.verdict();
        }
        // The kept prompt whose resume saves the most, held to the request
        // path's rule: judging runs what is not shared twice, so only for
        // a hit that saves as much.
        let prompt = self.with::<M::Cache, _>(|es| {
            es.list
                .iter()
                .filter(|e| e.tokens.len() >= 2)
                .max_by_key(|e| e.points.iter().map(|(p, _)| (*p).min(e.tokens.len() - 1)).max().unwrap_or(0))
                .map(|e| e.tokens.clone())
        });
        if let Some(prompt) = prompt
            && let Some(r) = self.lookup::<M::Cache>(&prompt, false).filter(|r| 2 * r.at >= prompt.len())
        {
            self.judge(model, &prompt, r, device);
        }
        self.verdict()
    }

    /// Judge one hit (see the module docs) and fold it into the verdict.
    fn judge<M: CausalLm + ?Sized>(&self, model: &M, prompt: &[u32], r: Resume<M::Cache>, device: &Device) {
        // What follows the kept state is read in the piece the driver uses
        // for it: wider than the usual chunk where the model is wholly on
        // the card, the usual chunk where keeping states capped it there
        // ([`piece`]; the driver no longer caps, the judge still does).
        // Judging is never run beside other sequences
        // or a drafting layer, the two drivers that keep the usual chunk
        // whatever the model takes.
        let chunk = piece(model, !r.cache.can_truncate());
        // Read as the kept state was, in the same pieces with the experts at
        // the same places: how those round is no fault of that state.
        let t = Instant::now();
        let mut fresh = model.new_cache();
        let mut done = 0;
        let rest = (1..).map(|n| (n * chunk.max(1), None));
        for (end, way) in r.pieces.iter().copied().chain(rest) {
            let end = end.min(r.at);
            if end > done {
                crate::nn::moe::lent_as(way, || model.forward_advance(&prompt[done..end], done, &mut fresh, device));
                done = end;
            }
            if done == r.at {
                break;
            }
        }
        let _ = Device::sync(device);
        // The whole prompt at that speed: a request that reads it has no cut.
        let t_full = t.elapsed().mul_f64(prompt.len() as f64 / r.at as f64);
        let _ = crate::nn::moe::way_lent();
        let full = prefill(model, prompt, r.at, fresh, chunk, device);
        let way = crate::nn::moe::way_lent();
        let t = Instant::now();
        let resumed = crate::nn::moe::lent_as(way, || prefill(model, prompt, r.at, r.cache, chunk, device));
        let t_resumed = t.elapsed();
        let (kl_r, same) = kl(&full, &resumed);
        let pass = passes(kl_r, t_full.as_secs_f64(), t_resumed.as_secs_f64());
        // A resume that was right but no faster met a busy machine: it says
        // nothing about the next.
        let wrong = kl_r.exp_m1() > crate::auto::QUALITY_BUDGET;
        let mut v = self.verdict.lock().unwrap_or_else(PoisonError::into_inner);
        let next = match (*v, pass) {
            (Verdict::Judging { passed }, true) if passed + 1 >= JUDGE_HITS => Verdict::Accepted,
            (Verdict::Judging { passed }, true) => Verdict::Judging { passed: passed + 1 },
            (Verdict::Judging { .. }, false) if wrong => Verdict::Rejected,
            (done, _) => done,
        };
        *v = next;
        drop(v);
        if next == Verdict::Accepted {
            self.save();
        }
        if next == Verdict::Rejected {
            self.forget();
        }
        eprintln!(
            "[mummu] auto: prompt reuse at {} of {}: KL {kl_r:.2e}, argmax {}, {:.0} ms vs {:.0} ms full -> {next:?}",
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
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if !g.as_deref().is_some_and(|b| (b as &dyn Any).is::<Entries<C>>()) {
            *g = Some(Box::new(Entries::<C> { list: Vec::new(), clock: 0 }));
        }
        let e = g.as_deref_mut().and_then(|b| (b as &mut dyn Any).downcast_mut::<Entries<C>>()).expect("just set");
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
                    } else if c.cache.can_truncate() {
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
            let pieces = c.pieces.clone();
            let mut cache = if take && extends && c.cache.can_truncate() {
                es.list.swap_remove(i).points.swap_remove(j).1.cache
            } else {
                c.cache.snapshot()
            };
            if pos > at {
                cache.truncate_to(at);
            }
            Some(Resume { at, cache, pieces })
        })
    }

    /// Keep `points` (states over `tokens[..pos]`) for later requests.
    /// Entries the new one covers (their tokens a prefix of `tokens`, every
    /// point of theirs reproducible from the new one) are replaced; the
    /// least recently used go until the store fits its budget.
    pub fn keep<C: SpecCache + Send + 'static>(&self, tokens: &[u32], points: Vec<(usize, Kept<C>)>) {
        self.keep_inner(tokens, points, true);
    }

    fn keep_inner<C: SpecCache + Send + 'static>(&self, tokens: &[u32], mut points: Vec<(usize, Kept<C>)>, to_disk: bool) {
        points.retain(|(p, _)| *p > 0 && *p <= tokens.len());
        if points.is_empty() {
            return;
        }
        points.sort_by_key(|(p, _)| *p);
        // The disk copy, taken before the points move into the store:
        // snapshots are handle clones, the read-back happens off-thread.
        if to_disk && tokens.len() >= MIN_PERSIST_TOKENS && let Some(dir) = self.disk_dir() {
            let tokens = tokens.to_vec();
            let points: Vec<(usize, Kept<C>)> = points.iter().map(|(p, c)| (*p, Kept { cache: c.cache.snapshot(), pieces: c.pieces.clone() })).collect();
            std::thread::spawn(move || write_disk(&dir, &tokens, &points));
        }
        self.with::<C, _>(|es| {
            let truncatable = points.iter().all(|(_, c)| c.cache.can_truncate());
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
            let bytes = points.iter().map(|(_, c)| c.cache.bytes()).sum();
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
        *self.inner.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.drop_disk();
    }

    /// Forget everything (the model's weights or placement changed).
    pub fn clear(&self) {
        *self.inner.lock().unwrap_or_else(PoisonError::into_inner) = None;
        *self.verdict.lock().unwrap_or_else(PoisonError::into_inner) = Verdict::Judging { passed: 0 };
        self.drop_disk();
    }

    /// Where this store's disk entries live, when it knows its weights and
    /// the disk half is on.
    fn disk_dir(&self) -> Option<std::path::PathBuf> {
        if std::env::var("MUMMU_KV_PERSIST").is_ok_and(|v| v == "off" || v == "0") {
            return None;
        }
        self.key.as_ref().map(|k| crate::persist::dir().join(format!("{}-kv", crate::persist::name_of(k))))
    }

    fn drop_disk(&self) {
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner).clear();
        if let Some(dir) = self.disk_dir() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Load the disk entry sharing the longest prefix with `prompt` into
    /// the store (warm reopen), when it would resume further than anything
    /// already held. The entry then faces the same verdict as an in-memory
    /// one; nothing here answers a request by itself.
    fn load_disk<M: CausalLm + ?Sized>(&self, model: &M, prompt: &[u32], device: &Device) {
        let Some(dir) = self.disk_dir() else { return };
        if prompt.len() < 2 {
            return;
        }
        let held = self.peek::<M::Cache>(prompt).map_or(0, |r| r.at);
        let Ok(files) = std::fs::read_dir(&dir) else { return };
        // Scan headers only: the best entry by the resume it would give.
        let mut best: Option<(usize, u64, std::path::PathBuf, DiskHeader)> = None;
        for f in files.flatten() {
            let path = f.path();
            if path.extension().is_none_or(|e| e != "kv") {
                continue;
            }
            let Some(head) = read_header(&path) else { continue };
            if self.loaded.lock().unwrap_or_else(PoisonError::into_inner).contains(&head.hash) {
                continue;
            }
            let at = head.resume_at(prompt);
            if at > held && best.as_ref().is_none_or(|b| at > b.0) {
                best = Some((at, head.hash, path, head));
            }
        }
        let Some((_, hash, path, head)) = best else { return };
        let Some(points) = read_entry::<M>(&path, &head, model, device) else {
            // A file that does not verify is not read again.
            self.loaded.lock().unwrap_or_else(PoisonError::into_inner).insert(hash);
            return;
        };
        self.loaded.lock().unwrap_or_else(PoisonError::into_inner).insert(hash);
        eprintln!("[mummu] prompt reuse: warm entry of {} tokens loaded from disk", head.tokens.len());
        self.keep_inner(&head.tokens, points, false);
    }
}

/// FNV-1a over the tokens: an entry's name and its header's check.
fn token_hash(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in tokens {
        for b in t.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn checksum(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// One disk entry's header: everything but the states themselves.
struct DiskHeader {
    hash: u64,
    tokens: Vec<u32>,
    truncatable: bool,
    /// `(position, pieces, state offset, state len)` per point.
    points: Vec<(usize, Vec<(usize, Option<usize>)>, usize, usize)>,
    sum: u64,
    header_len: usize,
}

impl DiskHeader {
    /// Where a resume from this entry would land for `prompt`, by the
    /// store's own rule.
    fn resume_at(&self, prompt: &[u32]) -> usize {
        let lcp = common(&self.tokens, prompt).min(prompt.len() - 1);
        self.points
            .iter()
            .filter_map(|(pos, ..)| if *pos <= lcp { Some(*pos) } else if self.truncatable { Some(lcp) } else { None })
            .max()
            .unwrap_or(0)
    }
}

/// Write one entry to `dir` (background thread; best effort, atomic by
/// rename), then prune the directory to its caps, newest kept.
fn write_disk<C: SpecCache>(dir: &std::path::Path, tokens: &[u32], points: &[(usize, Kept<C>)]) {
    let mut states: Vec<Vec<u8>> = Vec::with_capacity(points.len());
    for (_, c) in points {
        let Some(s) = c.cache.persist() else { return };
        states.push(s);
    }
    let truncatable = points.iter().all(|(_, c)| c.cache.can_truncate());
    let mut head = Vec::new();
    head.extend_from_slice(b"MUMMUKV1");
    head.extend_from_slice(&token_hash(tokens).to_le_bytes());
    head.push(u8::from(truncatable));
    head.extend_from_slice(&u32::try_from(tokens.len()).unwrap_or(u32::MAX).to_le_bytes());
    for t in tokens {
        head.extend_from_slice(&t.to_le_bytes());
    }
    head.extend_from_slice(&u32::try_from(points.len()).unwrap_or(u32::MAX).to_le_bytes());
    let mut offset = 0usize;
    for ((pos, c), s) in points.iter().zip(&states) {
        head.extend_from_slice(&(*pos as u64).to_le_bytes());
        head.extend_from_slice(&u32::try_from(c.pieces.len()).unwrap_or(u32::MAX).to_le_bytes());
        for (end, way) in &c.pieces {
            head.extend_from_slice(&(*end as u64).to_le_bytes());
            head.extend_from_slice(&way.map_or(-1i64, |w| w as i64).to_le_bytes());
        }
        head.extend_from_slice(&(offset as u64).to_le_bytes());
        head.extend_from_slice(&(s.len() as u64).to_le_bytes());
        offset += s.len();
    }
    let body: Vec<u8> = states.concat();
    head.extend_from_slice(&checksum(&body).to_le_bytes());
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = dir.join(format!("{:016x}.kv", token_hash(tokens)));
    let tmp = dir.join(format!(".tmp{}", std::process::id()));
    let mut file = head;
    file.extend_from_slice(&body);
    if std::fs::write(&tmp, file).is_ok() && std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    prune_disk(dir);
}

fn prune_disk(dir: &std::path::Path) {
    let Ok(files) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = files
        .flatten()
        .filter(|f| f.path().extension().is_some_and(|e| e == "kv"))
        .filter_map(|f| {
            let m = f.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), f.path()))
        })
        .collect();
    entries.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut bytes = 0u64;
    for (i, (_, len, path)) in entries.into_iter().enumerate() {
        bytes += len;
        if i >= MAX_DISK_ENTRIES || bytes > MAX_DISK_BYTES {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Parse a disk entry's header, verifying the token hash against the file
/// name. Reads only the header: states are fetched by [`read_entry`].
fn read_header(path: &std::path::Path) -> Option<DiskHeader> {
    use std::io::Read as _;
    // Streamed: the header is tokens and pieces, small next to the states
    // behind it, and a scan must not read those. A header past the cap is
    // not one of ours.
    let mut raw = Vec::new();
    let mut f = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    let mut chunk = [0u8; 8192];
    loop {
        let n = f.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
        if raw.len() > 64 << 20 {
            return None;
        }
        if let Some(head) = parse_header(&raw, path) {
            return Some(head);
        }
        // Not parseable yet may just be short; only the state bytes make
        // a header long, and those start where parse_header stops.
        if raw.len() >= 21 && &raw[..8] != b"MUMMUKV1" {
            return None;
        }
    }
    parse_header(&raw, path)
}

fn parse_header(raw: &[u8], path: &std::path::Path) -> Option<DiskHeader> {
    struct R<'a> {
        b: &'a [u8],
        at: usize,
    }
    impl<'a> R<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let s = self.b.get(self.at..self.at.checked_add(n)?)?;
            self.at += n;
            Some(s)
        }
        fn u32(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn u64(&mut self) -> Option<u64> {
            Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
        }
        fn left(&self) -> usize {
            self.b.len() - self.at
        }
    }
    let mut r = R { b: raw, at: 0 };
    if r.take(8)? != b"MUMMUKV1" {
        return None;
    }
    let hash = r.u64()?;
    if path.file_stem().is_none_or(|s| s != format!("{hash:016x}").as_str()) {
        return None;
    }
    let truncatable = match r.take(1)?[0] {
        0 => false,
        1 => true,
        _ => return None,
    };
    let n = usize::try_from(r.u32()?).ok()?;
    if n > r.left() / 4 {
        return None;
    }
    let tokens: Vec<u32> = (0..n).map(|_| r.u32()).collect::<Option<_>>()?;
    if token_hash(&tokens) != hash {
        return None;
    }
    let np = usize::try_from(r.u32()?).ok()?;
    if np == 0 || np > MAX_POINTS {
        return None;
    }
    let mut points = Vec::with_capacity(np);
    for _ in 0..np {
        let pos = usize::try_from(r.u64()?).ok()?;
        if pos == 0 || pos > tokens.len() {
            return None;
        }
        let npc = usize::try_from(r.u32()?).ok()?;
        if npc > r.left() / 16 {
            return None;
        }
        let mut pieces = Vec::with_capacity(npc);
        for _ in 0..npc {
            let end = usize::try_from(r.u64()?).ok()?;
            let way = i64::from_le_bytes(r.take(8)?.try_into().ok()?);
            pieces.push((end, if way < 0 { None } else { Some(usize::try_from(way).ok()?) }));
        }
        let offset = usize::try_from(r.u64()?).ok()?;
        let len = usize::try_from(r.u64()?).ok()?;
        points.push((pos, pieces, offset, len));
    }
    let sum = r.u64()?;
    Some(DiskHeader { hash, tokens, truncatable, points, sum, header_len: r.at })
}

/// Read and restore one disk entry's points, verifying the checksum and
/// every state's shape against a fresh cache.
fn read_entry<M: CausalLm + ?Sized>(path: &std::path::Path, head: &DiskHeader, model: &M, device: &Device) -> Option<Vec<(usize, Kept<M::Cache>)>> {
    let raw = std::fs::read(path).ok()?;
    let body = raw.get(head.header_len..)?;
    if checksum(body) != head.sum {
        return None;
    }
    let mut points = Vec::with_capacity(head.points.len());
    for (pos, pieces, offset, len) in &head.points {
        let bytes = body.get(*offset..offset.checked_add(*len)?)?;
        let mut cache = model.new_cache();
        if !cache.restore(bytes, device) {
            return None;
        }
        points.push((*pos, Kept { cache, pieces: pieces.clone() }));
    }
    Some(points)
}

/// May a resume that moved the last logits by `kl` and took `resumed` seconds
/// answer for a whole prefill that took `full`?
fn passes(kl: f64, full: f64, resumed: f64) -> bool {
    let loss = kl.exp_m1();
    loss <= crate::auto::QUALITY_BUDGET && crate::auto::take_faster(full / resumed - 1.0, Some(loss), 0.0)
}

/// Last-position logits of `prompt[start..]` prefilled onto `cache` in
/// chunks of `chunk`.
fn prefill<M: CausalLm + ?Sized>(model: &M, prompt: &[u32], start: usize, mut cache: M::Cache, chunk: usize, device: &Device) -> Vec<f32> {
    let mut done = start;
    loop {
        let end = done.saturating_add(chunk.max(1)).min(prompt.len());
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
    /// Keep nothing.
    off: bool,
    interval: usize,
    truncatable: bool,
    /// Where the next request is expected to part from this one.
    cut: Option<usize>,
    points: Arc<Shelved>,
    /// How the prompt was read so far ([`Kept`]).
    pieces: Vec<(usize, Option<usize>)>,
    of: PhantomData<fn(C)>,
}

impl<C: SpecCache + Send + 'static> Recorder<C> {
    /// The points taken, less those dropped for room.
    #[must_use]
    pub fn points(self) -> Vec<(usize, Kept<C>)> {
        let taken = self.points.lock().unwrap_or_else(PoisonError::into_inner).take();
        taken.and_then(|b| (b as Box<dyn Any>).downcast::<Taken<C>>().ok()).map_or_else(Vec::new, |t| t.0)
    }

    /// The chunk of the prompt from `done` to `end` in the pieces it has to
    /// run in for the points to be where they should: the end of the first.
    #[must_use]
    pub fn stop(&self, done: usize, end: usize) -> usize {
        // The next point a state is kept at, inside this piece: where the
        // next request is expected to part, and, for a state that cannot
        // truncate, the next interval multiple. Cutting there is what lets
        // the piece be wider than the usual chunk without keeping fewer
        // states: the points stay where the usual chunks put them, and the
        // forwards between them widen with the interval on long prompts.
        let point = (!self.off && !self.truncatable).then(|| (done / self.interval + 1) * self.interval);
        [self.cut, point].into_iter().flatten().filter(|c| (done + 1..end).contains(c)).min().unwrap_or(end)
    }

    /// The prefill reached `done` (a chunk boundary, `end` the prompt end).
    pub fn at(&mut self, done: usize, end: usize, cache: &C) {
        self.pieces.push((done, crate::nn::moe::way_lent()));
        if !self.off && (done == end || (!self.truncatable && (done.is_multiple_of(self.interval) || self.cut == Some(done)))) {
            let mut g = self.points.lock().unwrap_or_else(PoisonError::into_inner);
            let b = g.get_or_insert_with(|| Box::new(Taken::<C>(Vec::new())));
            if let Some(t) = (&mut **b as &mut dyn Any).downcast_mut::<Taken<C>>() {
                t.0.push((done, Kept { cache: cache.snapshot(), pieces: self.pieces.clone() }));
            }
        }
    }
}

/// Tokens of a prompt to hand `model` at once ([`CausalLm::prompt_piece`]).
/// Where `recorder` keeps states on the way, the driver still cuts the
/// piece at each point one is kept ([`Recorder::stop`]), so a wider piece
/// keeps as many states as the usual chunk did and prompts that open alike
/// share as much; between points the forwards are as wide as the interval
/// (and the model) allows.
pub fn prompt_piece<M: CausalLm + ?Sized>(model: &M, _recorder: Option<&Recorder<M::Cache>>) -> usize {
    model.prompt_piece()
}

/// The piece the reuse judge reads in, `capped` at the usual chunk where
/// states are kept on the way: the judge still reads at 1,024 there, even
/// though the driver no longer caps its piece (see [`prompt_piece`]).
fn piece<M: CausalLm + ?Sized>(model: &M, capped: bool) -> usize {
    if capped { crate::decode::prefill_chunk_len() } else { model.prompt_piece() }
}

/// For a driver that is handed the prompt a chunk at a time: when `recorder`
/// wants a state inside the chunk `ids` (which starts at `past` of a prompt of
/// `len`), the part before it runs here. What is left to run, and from where.
pub fn first_piece<'a, M: CausalLm + ?Sized>(
    model: &M,
    recorder: Option<&mut Recorder<M::Cache>>,
    ids: &'a [u32],
    past: usize,
    len: usize,
    cache: &mut M::Cache,
    device: &Device,
) -> (&'a [u32], usize) {
    let Some(r) = recorder.filter(|_| past < len) else { return (ids, past) };
    // Every point inside the chunk, not just the first: a piece wider than
    // the interval crosses several, and each keeps its state.
    let (mut ids, mut past) = (ids, past);
    loop {
        let stop = r.stop(past, past + ids.len());
        if stop == past + ids.len() {
            return (ids, past);
        }
        let (first, rest) = ids.split_at(stop - past);
        model.forward_advance(first, past, cache, device);
        r.at(stop, len, cache);
        (ids, past) = (rest, stop);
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
        fn persist(&self) -> Option<Vec<u8>> {
            let mut b = (self.len as u64).to_le_bytes().to_vec();
            b.push(u8::from(self.trunc));
            Some(b)
        }
        fn restore(&mut self, bytes: &[u8], _: &Device) -> bool {
            let Some((len, [trunc])) = bytes.split_at_checked(8).and_then(|(l, t)| Some((u64::from_le_bytes(l.try_into().ok()?), <[u8; 1]>::try_from(t).ok()?))) else { return false };
            self.len = len as usize;
            self.trunc = trunc != 0;
            true
        }
    }

    struct ToyModel;
    impl CausalLm for ToyModel {
        type Cache = Toy;
        fn new_cache(&self) -> Toy {
            Toy { len: 0, trunc: true }
        }
        fn forward(&self, _: &[u32], _: usize, _: &mut Toy, _: &Device) -> burn::tensor::Tensor<2> {
            unreachable!("nothing runs")
        }
        fn is_eos(&self, _: u32) -> bool {
            false
        }
    }

    /// Warm reopen: an entry kept by one store is loaded from disk by the
    /// next store of the same weights and resumes where it left off; a
    /// corrupted file is ignored, and clearing drops the disk copy.
    #[test]
    fn kept_entries_survive_a_restart() {
        let key = format!("reuse-test-{}", std::process::id());
        let tokens: Vec<u32> = (0..600).map(|i| i % 97).collect();
        let s = Store::with_flex(true).saved_as(key.clone());
        s.drop_disk();
        keep(&s, &tokens, vec![(600, Toy { len: 600, trunc: true })]);
        let dir = s.disk_dir().expect("keyed store");
        let file = dir.join(format!("{:016x}.kv", token_hash(&tokens)));
        for _ in 0..200 {
            if file.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(file.exists(), "entry written to disk");
        let d = crate::backend::cpu_device();
        let mut prompt = tokens.clone();
        prompt.push(3);
        let s2 = Store::with_flex(true).saved_as(key.clone());
        s2.load_disk(&ToyModel, &prompt, &d);
        let r = s2.resume::<Toy>(&prompt).expect("warm resume");
        assert_eq!((r.at, r.cache.len), (600, 600));
        // Corrupt the file: a fresh store must not trust it.
        let mut raw = std::fs::read(&file).unwrap();
        *raw.last_mut().unwrap() ^= 0xff;
        std::fs::write(&file, raw).unwrap();
        let s3 = Store::with_flex(true).saved_as(key);
        s3.load_disk(&ToyModel, &prompt, &d);
        assert!(s3.resume::<Toy>(&prompt).is_none(), "checksum refuses");
        s3.clear();
        assert!(!dir.exists(), "clear drops the disk copy");
    }

    /// Reads a prompt as a model that magnifies rounding does: its logits
    /// depend on the tokens and, as much, on where they were cut.
    struct Cuts;
    #[derive(Clone)]
    struct CutState(Vec<u32>, Vec<usize>);
    impl SpecCache for CutState {
        fn can_truncate(&self) -> bool {
            false
        }
        fn truncate_to(&mut self, _: usize) {}
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }
    impl CausalLm for Cuts {
        type Cache = CutState;
        fn new_cache(&self) -> CutState {
            CutState(Vec::new(), Vec::new())
        }
        fn forward(&self, ids: &[u32], past: usize, c: &mut CutState, d: &Device) -> burn::tensor::Tensor<2> {
            assert_eq!(past, c.0.len());
            std::thread::sleep(std::time::Duration::from_micros(200 * ids.len() as u64));
            c.0.extend(ids);
            c.1.push(ids.len());
            let of = |n: u32| (n % 7) as f32;
            let cuts: usize = c.1.iter().map(|n| n * n).sum();
            burn::tensor::Tensor::from_floats([[of(c.0.iter().sum()), of(c.0[c.0.len() / 2]), of(cuts as u32)]], d)
        }
        fn is_eos(&self, _: u32) -> bool {
            false
        }
    }

    /// A kept state is held to a prompt cut where it was cut: a right one is
    /// taken however much a cut alone moves the model, a wrong one is not.
    #[test]
    fn a_cut_is_not_held_against_the_kept_state() {
        let d = crate::backend::cpu_device();
        let prompt: Vec<u32> = (0..100).map(|i| i * 5 + 3).collect();
        let read = |ids: &[u32], cuts: &[usize]| {
            let (mut c, mut at) = (Cuts.new_cache(), 0);
            for &end in cuts {
                Cuts.forward_advance(&ids[at..end], at, &mut c, &d);
                at = end;
            }
            (Cuts.forward(&ids[at..], at, &mut c, &d).into_data().try_into_vec::<f32>().unwrap(), c)
        };
        let (moved, _) = kl(&read(&prompt, &[]).0, &read(&prompt, &[90]).0);
        assert!(moved.exp_m1() > crate::auto::QUALITY_BUDGET, "a cut moves this model: {moved}");
        let s = store();
        for n in 1..=JUDGE_HITS {
            s.judge(&Cuts, &prompt, Resume { at: 90, cache: read(&prompt[..90], &[40]).1, pieces: vec![(40, None), (90, None)] }, &d);
            let want = if n == JUDGE_HITS { Verdict::Accepted } else { Verdict::Judging { passed: n } };
            assert_eq!(s.verdict(), want);
        }
        let mut other = prompt.clone();
        other[50] += 1;
        let s = store();
        s.judge(&Cuts, &prompt, Resume { at: 90, cache: read(&other[..90], &[]).1, pieces: vec![(90, None)] }, &d);
        assert_eq!(s.verdict(), Verdict::Rejected);
    }

    /// An embedding program settles the verdict between requests: idle
    /// steps judge the kept entry, and the follow-up then resumes without
    /// paying for the check inside the request.
    #[test]
    fn judging_can_run_between_requests() {
        let d = crate::backend::cpu_device();
        let prompt: Vec<u32> = (0..100).map(|i| i * 5 + 3).collect();
        let s = store();
        assert_eq!(s.judge_idle(&Cuts, &d), Verdict::Judging { passed: 0 }, "nothing kept, nothing judged");
        let mut c = Cuts.new_cache();
        Cuts.forward_advance(&prompt[..40], 0, &mut c, &d);
        Cuts.forward_advance(&prompt[40..90], 40, &mut c, &d);
        s.keep(&prompt, vec![(90, Kept { cache: c, pieces: vec![(40, None), (90, None)] })]);
        for n in 1..=JUDGE_HITS {
            let want = if n == JUDGE_HITS { Verdict::Accepted } else { Verdict::Judging { passed: n } };
            assert_eq!(s.judge_idle(&Cuts, &d), want);
        }
        assert_eq!(s.judge_idle(&Cuts, &d), Verdict::Accepted, "a reached verdict is left alone");
        let mut next = prompt.clone();
        next.push(7);
        let r = s.resume_for(&Cuts, &next, &d).expect("the follow-up resumes");
        assert_eq!(r.at, 90);
    }

    /// Prompts go over in the pieces the model takes, unless states are kept on
    /// the way: those stay as close together as they were.
    #[test]
    fn a_wider_piece_costs_no_kept_state() {
        struct Wide;
        impl CausalLm for Wide {
            type Cache = Toy;
            fn new_cache(&self) -> Toy {
                Toy { len: 0, trunc: true }
            }
            fn forward(&self, _: &[u32], _: usize, _: &mut Toy, _: &Device) -> burn::tensor::Tensor<2> {
                unreachable!("nothing runs")
            }
            fn is_eos(&self, _: u32) -> bool {
                false
            }
            fn prompt_piece(&self) -> usize {
                4096
            }
        }
        let (s, usual) = (store(), crate::decode::prefill_chunk_len());
        let of = |trunc| prompt_piece(&Wide, Some(&s.recorder(9000, usual, &Toy { len: 0, trunc })));
        assert_eq!((prompt_piece(&Wide, None), of(true), of(false)), (4096, 4096, 4096), "keeping states no longer narrows the piece");
        // The points stay where the usual chunks put them: a piece crossing
        // an interval multiple is cut there, however wide it was handed over.
        let kept = s.recorder(32768, 1024, &Toy { len: 0, trunc: false });
        assert_eq!((kept.stop(0, 16384), kept.stop(4096, 16384), kept.stop(0, 4096)), (4096, 8192, 4096));
        let truncating = s.recorder(32768, 1024, &Toy { len: 0, trunc: true });
        assert_eq!(truncating.stop(0, 16384), 16384, "a truncatable state needs no point on the way");
        // And a driver handed one wide chunk keeps every point inside it.
        let d = crate::backend::cpu_device();
        let ids: Vec<u32> = (0..64).collect();
        let mut cache = Cuts.new_cache();
        let mut recorder = s.recorder(64, 8, &cache);
        let (rest, past) = first_piece(&Cuts, Some(&mut recorder), &ids, 0, 64, &mut cache, &d);
        assert_eq!((past, rest.len()), (56, 8));
        assert_eq!(cache.1, [8; 7], "cut at every interval, not just the first");
        let points: Vec<usize> = recorder.points().into_iter().map(|(at, _)| at).collect();
        assert_eq!(points, [8, 16, 24, 32, 40, 48, 56]);
    }

    /// What follows a kept state is judged in the piece the driver uses:
    /// the model's wider piece where its state truncates, the usual chunk
    /// where keeping states caps the driver there.
    #[test]
    fn the_judge_reads_in_the_drivers_piece() {
        struct Wide {
            seen: Arc<Mutex<Vec<usize>>>,
            trunc: bool,
        }
        impl CausalLm for Wide {
            type Cache = Toy;
            fn new_cache(&self) -> Toy {
                Toy { len: 0, trunc: self.trunc }
            }
            fn forward(&self, ids: &[u32], past: usize, c: &mut Toy, d: &Device) -> burn::tensor::Tensor<2> {
                self.seen.lock().unwrap().push(ids.len());
                c.len = past + ids.len();
                burn::tensor::Tensor::from_floats([[1.0f32]], d)
            }
            fn is_eos(&self, _: u32) -> bool {
                false
            }
            fn prompt_piece(&self) -> usize {
                4096
            }
        }
        let (d, prompt) = (crate::backend::cpu_device(), vec![1; 3000]);
        let split = |chunk: usize| {
            let (mut left, mut out) = (2000, Vec::new());
            while left > 0 {
                out.push(chunk.min(left));
                left -= chunk.min(left);
            }
            out
        };
        for (trunc, chunk) in [(true, 4096), (false, crate::decode::prefill_chunk_len())] {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let model = Wide { seen: Arc::clone(&seen), trunc };
            store().judge(&model, &prompt, Resume { at: 1000, cache: Toy { len: 1000, trunc }, pieces: vec![(1000, None)] }, &d);
            let tail = split(chunk);
            assert_eq!(*seen.lock().unwrap(), [vec![1000], tail.clone(), tail].concat(), "truncates: {trunc}");
        }
    }

    /// A verdict judged reading the usual chunk is not carried to the new
    /// key; the tail the old key learned is.
    #[test]
    fn a_verdict_judged_in_the_usual_chunk_is_not_carried_over() {
        let d = crate::backend::cpu_device();
        let (id, runtime, machine) = ("m511-judge-piece", crate::backend::runtime_name(&d), crate::persist::machine_fingerprint());
        let (old, new) = (format!("reuse-v1-{id}-{runtime}-{machine}"), format!("reuse-v2-{id}-{runtime}-{machine}"));
        crate::persist::remove(&old);
        crate::persist::remove(&new);
        crate::persist::write(&old, r#"{"accepted":true,"tail":4}"#);
        let s = Store::of(id, &d);
        assert_eq!((s.verdict(), s.tail.load(Ordering::Relaxed), s.key.as_deref()), (Verdict::Judging { passed: 0 }, 4, Some(new.as_str())));
        let again = Store::of(id, &d);
        assert_eq!((again.verdict(), again.tail.load(Ordering::Relaxed)), (Verdict::Judging { passed: 0 }, 4));
        crate::persist::remove(&old);
        crate::persist::remove(&new);
    }

    fn keep<C: SpecCache + Send + 'static>(s: &Store, tokens: &[u32], points: Vec<(usize, C)>) {
        s.keep(tokens, points.into_iter().map(|(p, cache)| (p, Kept { cache, pieces: Vec::new() })).collect());
    }

    fn store() -> Store {
        Store::with_flex(true)
    }

    #[test]
    fn truncatable_resumes_at_the_common_prefix() {
        let s = store();
        keep(&s, &[1, 2, 3, 4, 5], vec![(5, Toy { len: 5, trunc: true })]);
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
        keep(&s, &[1, 2, 3, 4, 5, 6], vec![(2, Toy { len: 2, trunc: false }), (4, Toy { len: 4, trunc: false }), (6, Toy { len: 6, trunc: false })]);
        let r = s.resume::<Toy>(&[1, 2, 3, 4, 5, 0, 0]).expect("shared");
        assert_eq!(r.at, 4);
        let r = s.resume::<Toy>(&[1, 2, 3, 4, 5, 6, 7]).expect("extends");
        assert_eq!(r.at, 6);
    }

    #[test]
    fn an_extending_entry_replaces_the_one_it_covers() {
        let s = store();
        keep(&s, &[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
        keep(&s, &[1, 2, 3, 4, 5], vec![(5, Toy { len: 5, trunc: true })]);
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
        keep(&s, &[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
        let r = s.resume::<Toy>(&[1, 2, 3, 4]).expect("extends");
        assert_eq!(r.at, 3);
        assert_eq!(s.with::<Toy, _>(|e| e.list.len()), 0);
        // A diverging prompt copies instead: the entry stays.
        keep(&s, &[1, 2, 3], vec![(3, Toy { len: 3, trunc: true })]);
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

    /// Once auto rejected reuse, a prompt leaves nothing behind.
    #[test]
    fn a_rejected_store_keeps_no_states() {
        let s = store();
        let toy = |len| Toy { len, trunc: false };
        let points = |s: &Store| {
            let mut r = s.recorder(5, 2, &toy(0));
            [2, 4, 5].into_iter().for_each(|n| r.at(n, 5, &toy(n)));
            r.points().len()
        };
        assert_eq!(points(&s), 3);
        *s.verdict.lock().unwrap() = Verdict::Rejected;
        assert_eq!(points(&s), 0);
    }

    /// Kept states go oldest first, the newest only when asked for, and a
    /// prompt being read keeps the state it is read into.
    #[test]
    fn kept_states_go_oldest_first() {
        let toy = |len| Toy { len, trunc: false };
        let s = store();
        keep(&s, &[1, 2, 3], vec![(3, toy(3))]);
        keep(&s, &[4, 5, 6], vec![(3, toy(3))]);
        let left = |s: &Store| s.with::<Toy, _>(|es| es.list.iter().map(|e| e.tokens[0]).collect::<Vec<_>>());
        let go = |s: &Store, newest| s.inner.lock().unwrap().as_mut().unwrap().drop_oldest(newest);
        assert!(go(&s, false));
        assert_eq!(left(&s), [4]);
        assert!(!go(&s, false));
        assert!(go(&s, true));
        assert!(!go(&s, true));
        let mut r = s.recorder(5, 2, &toy(0));
        [2, 4, 5].into_iter().for_each(|n| r.at(n, 5, &toy(n)));
        while r.points.lock().unwrap().as_mut().unwrap().drop_oldest(true) {}
        assert_eq!(r.points().into_iter().map(|(p, k)| (p, k.cache)).collect::<Vec<_>>(), [(5, toy(5))]);
    }

    /// A chat whose history writes another opening than the one a reply was
    /// asked for with: the first follow-up teaches the store where to keep a
    /// state, the next one resumes there.
    #[test]
    fn a_recurrent_state_is_kept_in_front_of_the_replys_opening() {
        let s = store();
        let toy = |len| Toy { len, trunc: false };
        // 90 opens a turn; 7 8 opens a reply; history leaves 7 8 out.
        let first = [1, 2, 90, 7, 8];
        let second = [1, 2, 90, 40, 41, 3, 90, 7, 8];
        let third = [1, 2, 90, 40, 41, 3, 90, 50, 51, 52, 90, 7, 8];
        let read = |p: &[u32]| {
            let mut r = s.recorder(p.len(), 512, &toy(0));
            let mut done = 0;
            while done < p.len() {
                done = r.stop(done, p.len());
                r.at(done, p.len(), &toy(done));
            }
            let points = r.points();
            let at: Vec<usize> = points.iter().map(|p| p.0).collect();
            s.keep(p, points);
            at
        };
        assert_eq!(read(&first), [5], "nothing known yet");
        s.learn_tail::<Toy>(&second);
        assert!(s.resume::<Toy>(&second).is_none());
        assert_eq!(read(&second), [7, 9]);
        s.learn_tail::<Toy>(&third);
        assert_eq!(s.resume::<Toy>(&third).expect("in front of the opening").at, 7);
        // Another chat that only shares its beginning teaches nothing.
        s.learn_tail::<Toy>(&[1, 2, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71]);
        assert_eq!(s.tail.load(Ordering::Relaxed), 2);
        // A state that truncates needs no such point.
        assert_eq!(s.recorder(9, 512, &Toy { len: 0, trunc: true }).stop(0, 9), 9);
    }

    #[test]
    fn what_a_store_learned_outlives_it() {
        let key = "reuse-test-saved".to_string();
        let s = store().saved_as(key.clone());
        assert_eq!(s.verdict(), Verdict::Judging { passed: 0 });
        *s.verdict.lock().unwrap() = Verdict::Accepted;
        s.tail.store(4, Ordering::Relaxed);
        s.save();
        let again = store().saved_as(key.clone());
        assert_eq!((again.verdict(), again.tail.load(Ordering::Relaxed)), (Verdict::Accepted, 4));
        crate::persist::remove(&key);
    }

    #[test]
    fn a_resume_is_held_to_the_quality_budget() {
        assert!(passes(1e-3, 2.0, 0.1), "rounding, and twenty times faster");
        assert!(!passes(0.05, 2.0, 0.1), "over the budget however fast");
        assert!(!passes(f64::INFINITY, 2.0, 0.1));
        assert!(!passes(0.0, 1.0, 1.0), "no faster");
        assert!(!passes(0.02, 1.015, 1.0), "loses more than it gains");
    }

    #[test]
    fn intervals_cap_the_points() {
        assert_eq!(point_interval(4096, 512), 512);
        assert_eq!(point_interval(8192, 512), 1024);
        assert_eq!(point_interval(100, 512), 512);
    }
}
