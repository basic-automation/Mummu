//! Cross-request prefix / state reuse (store half).
//!
//! A chat's turn N+1 prompt starts with turn N's prompt and answer. The
//! store keeps, per session, decode caches checkpointed at token positions,
//! keyed by a hash of the token prefix they cover. A new prompt is matched
//! to the longest stored common prefix:
//!
//! * a cache that can rewind (`SpecCache::can_truncate` — attention KV,
//!   memory, index) is truncated to the common prefix and reused whole;
//! * a cache that cannot (recurrent / conv state) is restored from the
//!   nearest checkpoint at or below the common prefix.
//!
//! Generic over `C: SpecCache` (the shared `GraphCache` and every
//! `CausalLm::Cache`): no per-model code. The checkpoint interval and the
//! RAM budget are not knobs — the budget is a fraction of free host memory
//! and the interval is derived from it (see [`Policy::auto`]).
//!
//! NOT YET WIRED into the decode driver: that needs a `start from (cache,
//! past)` entry in `mummu::decode::speculative_loop` and the serve dispatch
//! block, both owned by other streams. See the WS-E report.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use mummu::spec::SpecCache;

/// Hash of `ids[..n]` for every `n`, computed incrementally.
#[must_use]
pub fn prefix_hashes(ids: &[u32]) -> Vec<u64> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ids.iter()
        .map(|id| {
            id.hash(&mut h);
            h.finish()
        })
        .collect()
}

/// Checkpoint spacing and the store's byte budget.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Tokens between snapshots of non-rewindable state.
    pub interval: usize,
    /// Most bytes the store may hold across every session.
    pub budget_bytes: usize,
}

impl Policy {
    /// From the host: an eighth of available memory, and an interval that
    /// lets a full context's checkpoints fit in a session's share of it.
    #[must_use]
    pub fn auto(available_bytes: usize, state_bytes: usize, ctx: usize, sessions: usize) -> Self {
        let budget_bytes = available_bytes / 8;
        let per_session = budget_bytes / sessions.max(1);
        let fits = (per_session / state_bytes.max(1)).max(1);
        let interval = ctx.div_ceil(fits).max(16).next_power_of_two();
        Self { interval, budget_bytes }
    }
}

struct Checkpoint<C> {
    len: usize,
    /// The tokens the cache covers (for the exact common prefix).
    ids: Vec<u32>,
    hash: u64,
    cache: C,
    bytes: usize,
}

struct Session<C> {
    /// Ascending by `len`.
    points: Vec<Checkpoint<C>>,
    last_use: u64,
}

/// The per-session store.
pub struct PrefixStore<C> {
    policy: Policy,
    sessions: HashMap<String, Session<C>>,
    clock: u64,
    held: usize,
}

/// What a lookup gives back: a cache valid for `ids[..past]`.
pub struct Hit<C> {
    pub cache: C,
    pub past: usize,
}

impl<C: SpecCache> PrefixStore<C> {
    #[must_use]
    pub fn new(policy: Policy) -> Self {
        Self { policy, sessions: HashMap::new(), clock: 0, held: 0 }
    }

    #[must_use]
    pub const fn policy(&self) -> Policy {
        self.policy
    }

    #[must_use]
    pub const fn held_bytes(&self) -> usize {
        self.held
    }

    /// Best reusable cache for `ids` in `session`. Never returns the whole
    /// prompt (`past < ids.len()`): the last position must be forwarded to
    /// get logits.
    pub fn lookup(&mut self, session: &str, ids: &[u32]) -> Option<Hit<C>> {
        self.clock += 1;
        let hashes = prefix_hashes(ids);
        let s = self.sessions.get_mut(session)?;
        s.last_use = self.clock;
        let limit = ids.len().saturating_sub(1);
        // Longest common prefix against the deepest checkpoint (it covers
        // the most tokens; its hash chain says how far it agrees).
        let deepest = s.points.last()?;
        let lcp = deepest.cache.can_truncate().then(|| {
            // Rewindable: the exact longest common prefix with the deepest
            // checkpoint, truncated to it.
            deepest.ids.iter().zip(ids).take_while(|(a, b)| a == b).count().min(limit)
        }).filter(|&n| n > 0);
        if let Some(n) = lcp {
            let p = s.points.iter().rev().find(|p| p.len >= n)?;
            let mut cache = p.cache.snapshot();
            cache.truncate_to(n);
            return Some(Hit { cache, past: n });
        }
        // Non-rewindable: exact checkpoint only.
        let p = s
            .points
            .iter()
            .rev()
            .find(|p| p.len > 0 && p.len <= limit && hashes[p.len - 1] == p.hash)?;
        Some(Hit { cache: p.cache.snapshot(), past: p.len })
    }

    /// Should the driver checkpoint after reaching `len` tokens?
    #[must_use]
    pub const fn due(&self, len: usize) -> bool {
        len > 0 && len % self.policy.interval == 0
    }

    /// Record `cache` as valid for `ids` (its whole length). Drops this
    /// session's checkpoints that disagree with `ids`, then evicts least
    /// recently used sessions over budget.
    pub fn insert(&mut self, session: &str, ids: &[u32], cache: &C, bytes: usize) {
        if ids.is_empty() || bytes > self.policy.budget_bytes {
            return;
        }
        self.clock += 1;
        let hashes = prefix_hashes(ids);
        let s = self
            .sessions
            .entry(session.to_string())
            .or_insert_with(|| Session { points: Vec::new(), last_use: 0 });
        s.last_use = self.clock;
        let mut freed = 0;
        s.points.retain(|p| {
            let keep = p.len < ids.len() && hashes[p.len - 1] == p.hash;
            if !keep {
                freed += p.bytes;
            }
            keep
        });
        s.points.push(Checkpoint {
            len: ids.len(),
            ids: ids.to_vec(),
            hash: hashes[ids.len() - 1],
            cache: cache.snapshot(),
            bytes,
        });
        self.held = self.held - freed + bytes;
        self.evict();
    }

    fn evict(&mut self) {
        while self.held > self.policy.budget_bytes {
            // Oldest checkpoint of the least recently used session first;
            // the session's deepest point goes last.
            let Some(key) = self
                .sessions
                .iter()
                .min_by_key(|(_, s)| s.last_use)
                .map(|(k, _)| k.clone())
            else {
                return;
            };
            let s = self.sessions.get_mut(&key).expect("present");
            if s.points.is_empty() {
                self.sessions.remove(&key);
                continue;
            }
            let p = s.points.remove(0);
            self.held -= p.bytes;
            if s.points.is_empty() {
                self.sessions.remove(&key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in cache: the token positions it covers.
    #[derive(Clone, Debug, PartialEq)]
    struct Fake {
        len: usize,
        rewind: bool,
    }
    impl SpecCache for Fake {
        fn can_truncate(&self) -> bool {
            self.rewind
        }
        fn truncate_to(&mut self, len: usize) {
            self.len = self.len.min(len);
        }
        fn snapshot(&self) -> Self {
            self.clone()
        }
    }

    fn pol() -> Policy {
        Policy { interval: 4, budget_bytes: 100 }
    }

    #[test]
    fn rewindable_reuses_and_never_whole_prompt() {
        let mut st = PrefixStore::new(pol());
        let t1: Vec<u32> = (0..10).collect();
        st.insert("s", &t1, &Fake { len: 10, rewind: true }, 10);
        let mut t2 = t1.clone();
        t2.extend([50, 51]);
        let h = st.lookup("s", &t2).unwrap();
        assert_eq!(h.past, 10);
        // Same prompt again: must leave one token to forward.
        assert!(st.lookup("s", &t1).is_none_or(|h| h.past < 10));
        // Other session: nothing.
        assert!(st.lookup("x", &t2).is_none());
    }

    #[test]
    fn recurrent_needs_exact_checkpoint() {
        let mut st = PrefixStore::new(pol());
        let t: Vec<u32> = (0..12).collect();
        st.insert("s", &t[..4], &Fake { len: 4, rewind: false }, 5);
        st.insert("s", &t[..8], &Fake { len: 8, rewind: false }, 5);
        let mut div = t[..6].to_vec();
        div.extend([99, 98, 97]);
        assert_eq!(st.lookup("s", &div).unwrap().past, 4);
        assert_eq!(st.lookup("s", &t).unwrap().past, 8);
    }

    #[test]
    fn divergent_insert_drops_stale_and_budget_evicts() {
        let mut st = PrefixStore::new(pol());
        st.insert("a", &[1, 2, 3, 4], &Fake { len: 4, rewind: false }, 60);
        st.insert("b", &[1, 2, 3, 4], &Fake { len: 4, rewind: false }, 60);
        assert!(st.held_bytes() <= 100);
        assert!(st.lookup("a", &[1, 2, 3, 4, 5]).is_none());
        st.insert("b", &[7, 8], &Fake { len: 2, rewind: false }, 10);
        assert_eq!(st.held_bytes(), 10);
    }

    #[test]
    fn auto_policy_is_sane() {
        let p = Policy::auto(32 << 30, 64 << 20, 32768, 4);
        assert!(p.interval.is_power_of_two() && p.interval >= 16);
        assert_eq!(p.budget_bytes, 4 << 30);
    }
}
