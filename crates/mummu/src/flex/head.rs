//! **Norm-bounded exact top-k for the host `lm_head` (SPEC P4.3/P4.4/P4.5).**
//!
//! The head is a `[hidden, vocab]` GEMV whose consumer needs *ordering*,
//! not the full vector: greedy reads the argmax, and the sampler
//! (`decode::sample_id`) prefilters to its `top_k` candidates and
//! renormalizes inside them — every logit outside the top-k is never
//! consulted. Streaming 700 MiB of packed rows per token to compute
//! 248 000 numbers of which ≤ 1024 matter is the waste this module
//! removes.
//!
//! ## The bound
//!
//! For the packed row `w'_n` (the dequantized twin) and activations `x`,
//! the kernel's computed logit satisfies
//!
//! ```text
//! y_n <= ||w'_n||_2 · ||x||_2  +  eps_n,
//! eps_n <= (max_g sx(g)) / 2 · A_n,   A_n = sum_g sw(n,g) · L1(n,g)
//! ```
//!
//! — Cauchy–Schwarz on the exact packed dot plus the activation-
//! quantization error bound (`flex::kernels::act_error_bound`'s algebra,
//! aggregated offline into one float per row). Rows tile in blocks of
//! [`TILE`]; a tile's bound is its members' maxima. Per token the tiles
//! sort by bound descending and evaluation stops at the first tile whose
//! bound falls below the current k-th best logit: no unevaluated row can
//! enter the top-k **of the computed values** — the result is exactly what
//! the dense evaluation would have returned for every consulted
//! coordinate. Worst case degrades to the full GEMV, never to wrongness.
//!
//! ## The output contract
//!
//! [`HeadTopK`] carries the exact top-k (ids, values). The tensor-level
//! wrapper materializes a dense `[1, vocab]` vector with unevaluated
//! coordinates at [`SENTINEL`] (−1e30): argmax is exact, `sample_id`'s
//! top-k prefilter selects only real values (a sentinel can enter the
//! candidate list only when the sampler asks for more candidates than
//! [`head_k`], where its softmax weight underflows to zero — the
//! documented boundary: exact for greedy and for `top_k <= MUMMU_HEAD_TOPK`
//! sampling; larger sampler `top_k` truncates to the computed candidates).
//! Anything that reads the FULL softmax (the parity harness's logprob
//! legs) must keep the dense head: this path defaults OFF in the library
//! and is switched on by serve ([`set_enabled`]), `MUMMU_HEAD_BOUND`
//! overriding in both directions.
//!
//! ## The hot set (P4.5)
//!
//! Consecutive hidden states are close (`||h_t − h_{t−1}||` small), so
//! this token's top-k lives near last token's. [`HotSet`] tracks the
//! Lipschitz radius online and seeds the running threshold from the
//! previous winners **evaluated first** — with a healthy margin the very
//! first tiles establish a high threshold and the walk terminates almost
//! immediately. A rotating remainder visits every tile at least once per
//! `V/r` tokens as a safety net against a drifting bound; correctness
//! never depends on it (the per-token bound walk is exact on its own —
//! the hot set only improves the visiting order).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use mummu_num::{f64_from_i64, narrow};
use rayon::prelude::*;

use super::kernels::{GROUP, PackedQ4, Q8Acts};

/// Rows per bound tile — one cache-friendly block of packed rows.
pub const TILE: usize = 32;

/// [`TILE`] in the `u32` the tile ids are typed in.
const TILE_U32: u32 = 32;
const _: () = assert!(TILE_U32 as usize == TILE);

/// Widest batch of tiles one parallel evaluation round takes.
///
/// Tiles evaluate in PARALLEL batches: the first live run measured the
/// serial walk at 469 ms against the dense head's rayon-wide 68 — a
/// bound that isn't pruning must never cost more than the evaluation it
/// failed to skip. A batch runs across the pool, its results merge into
/// the heap serially, and the threshold advances between batches. The
/// stop rule is unchanged (a tile is skipped only when its bound is
/// below the threshold AT CHECK TIME, and the threshold only rises), so
/// exactness is preserved; a batch may evaluate up to its own size past
/// the serial stopping point — bounded extra work, never a wrong
/// answer. Batch size RAMPS: the first batch is exactly big enough to
/// fill the heap (so a real threshold exists before anything wider
/// launches — a flat 64-tile first batch was measured evaluating an
/// entire small vocab before pruning could begin), then doubles to this
/// cap for parallel width.
const BATCH: usize = 64;

/// Fill value for coordinates the bounded head proved out of the top-k.
/// Far below any real logit; softmax weight underflows to exactly 0.
pub const SENTINEL: f32 = -1.0e30;

/// Is the bounded head enabled?
///
/// Default OFF in the library (the parity harness reads full-vocab
/// logprobs, which sentinels would perturb); serve calls [`set_enabled`] at
/// startup. `MUMMU_HEAD_BOUND=1/0` forces either way.
#[must_use]
pub fn enabled() -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    let env = *ENV.get_or_init(|| match std::env::var("MUMMU_HEAD_BOUND") {
        Err(_) => None,
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => {
            Some(false)
        }
        Ok(_) => Some(true),
    });
    env.unwrap_or_else(|| SWITCH.load(std::sync::atomic::Ordering::Relaxed))
}

static SWITCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Programmatic enablement (serve's startup call). The env wins over this.
pub fn set_enabled(v: bool) {
    SWITCH.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// How many exact top logits the bounded head returns
/// (`MUMMU_HEAD_TOPK`, default 1024 — `decode::sample_id`'s own candidate
/// cap, so default sampling consults nothing the head did not compute).
#[must_use]
pub fn head_k() -> usize {
    static K: OnceLock<usize> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("MUMMU_HEAD_TOPK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| k >= 1)
            .unwrap_or(1024)
    })
}

/// The per-request k override, 0 = none. Why it exists: the first live run
/// measured the bounded head EVALUATING ~91% of the vocab at the default
/// k = 1024 — the 1024th logit sits deep in the bulk, so the threshold
/// prunes almost nothing, and the walk cost 469 ms where the dense head
/// cost 68. The caller that knows the sampler (serve's engine) also knows
/// greedy needs k = 1 — where the threshold is the running MAX and the
/// bound prunes hard. `RequestTopK` raises this for the request's scope.
static REQUEST_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// RAII scope for a per-request head k (serve sets 1 for greedy requests,
/// the request's own `top_k` for sampled ones).
///
/// Concurrency contract:
/// overlapping requests combine via `fetch_max`, and the drop resets to
/// "no override", which falls back to [`head_k`]'s SAFE default — a
/// concurrent request can therefore only ever see a k at least as large
/// as its own need, never smaller.
pub struct RequestTopK;

impl RequestTopK {
    #[must_use]
    pub fn set(k: usize) -> Self {
        REQUEST_TOPK.fetch_max(k.max(1), std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

impl Drop for RequestTopK {
    fn drop(&mut self) {
        REQUEST_TOPK.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether a caller scoped the k it needs ([`RequestTopK`]).
///
/// Without one the bounded head walks to [`head_k`]'s safe default, which
/// costs more than the dense head (see `REQUEST_TOPK`), so a caller that
/// cannot say which k it needs keeps the dense head.
#[must_use]
pub fn request_k_active() -> bool {
    REQUEST_TOPK.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// The k the next head evaluation uses: the request override when one is
/// active, else the env default.
#[must_use]
pub fn effective_k() -> usize {
    match REQUEST_TOPK.load(std::sync::atomic::Ordering::Relaxed) {
        0 => head_k(),
        k => k,
    }
}

/// Per-row and per-tile bound metadata for one packed head, built in one
/// pass over the packed bytes.
pub struct HeadMeta {
    /// `||w'_n||_2` per row.
    norms: Vec<f32>,
    /// `A_n = sum_g sw(n,g) · L1(n,g)` per row (the activation-error
    /// aggregate).
    act_l1: Vec<f32>,
    /// Per tile: max row norm.
    tile_norm: Vec<f32>,
    /// Per tile: max `A_n`.
    tile_act: Vec<f32>,
}

impl HeadMeta {
    /// One pass over the packed rows: exact norms and error aggregates of
    /// the dequantized twin.
    #[must_use]
    pub fn build(w: &PackedQ4) -> Self {
        let groups = w.k / GROUP;
        let rows: Vec<(f32, f32)> = (0..w.n)
            .into_par_iter()
            .map(|n| {
                let (mut sq, mut act) = (0.0f64, 0.0f64);
                w.for_each_group(n, |g, scale, quants| {
                    debug_assert!(g < groups);
                    let mut l1 = 0i32;
                    let mut s2 = 0i64;
                    for &q in quants {
                        let qi = i32::from(q);
                        l1 += qi.abs();
                        s2 += i64::from(qi * qi);
                    }
                    // Two roundings on purpose: these bounds decide which
                    // rows are pruned and must not move by an ulp.
                    let sq_term = f64::from(scale) * f64::from(scale) * f64_from_i64(s2);
                    sq += sq_term;
                    let act_term = f64::from(scale) * f64::from(l1);
                    act += act_term;
                });
                (narrow(sq.sqrt()), narrow(act))
            })
            .collect();
        let norms: Vec<f32> = rows.iter().map(|r| r.0).collect();
        let act_l1: Vec<f32> = rows.iter().map(|r| r.1).collect();
        let tiles = w.n.div_ceil(TILE);
        let mut tile_norm = vec![0.0f32; tiles];
        let mut tile_act = vec![0.0f32; tiles];
        for t in 0..tiles {
            let range = t * TILE..((t + 1) * TILE).min(w.n);
            tile_norm[t] = range.clone().map(|n| norms[n]).fold(0.0, f32::max);
            tile_act[t] = range.map(|n| act_l1[n]).fold(0.0, f32::max);
        }
        Self {
            norms,
            act_l1,
            tile_norm,
            tile_act,
        }
    }

    /// Bytes this metadata holds resident.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        (self.norms.len() + self.act_l1.len() + self.tile_norm.len() + self.tile_act.len()) * 4
    }
}

/// The exact top-k result plus the audit counters.
#[derive(Debug, Clone)]
pub struct HeadTopK {
    /// Token ids, descending by value.
    pub ids: Vec<u32>,
    /// The computed logits for `ids`, descending.
    pub vals: Vec<f32>,
    /// Rows actually evaluated (vs `vocab`): the pruning ratio.
    pub evaluated_rows: usize,
    /// Tiles whose bound survived (== `evaluated_rows` / TILE, up to the
    /// ragged last tile).
    pub evaluated_tiles: usize,
}

/// A fixed-size max-min structure over (value, id): keeps the k largest,
/// exposes the current k-th value. Implemented as a binary min-heap.
struct TopK {
    k: usize,
    heap: Vec<(f32, u32)>, // min-heap by value
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: Vec::with_capacity(k),
        }
    }

    #[inline]
    fn threshold(&self) -> f32 {
        if self.heap.len() < self.k {
            f32::NEG_INFINITY
        } else {
            self.heap[0].0
        }
    }

    fn push(&mut self, val: f32, id: u32) {
        if self.heap.len() < self.k {
            self.heap.push((val, id));
            let mut i = self.heap.len() - 1;
            while i > 0 {
                let parent = (i - 1) / 2;
                if self.heap[parent].0 <= self.heap[i].0 {
                    break;
                }
                self.heap.swap(parent, i);
                i = parent;
            }
        } else if val > self.heap[0].0 {
            self.heap[0] = (val, id);
            // Sift down.
            let mut i = 0;
            loop {
                let (l, r) = (2 * i + 1, 2 * i + 2);
                let mut small = i;
                if l < self.heap.len() && self.heap[l].0 < self.heap[small].0 {
                    small = l;
                }
                if r < self.heap.len() && self.heap[r].0 < self.heap[small].0 {
                    small = r;
                }
                if small == i {
                    break;
                }
                self.heap.swap(i, small);
                i = small;
            }
        }
    }

    fn into_sorted(self) -> (Vec<u32>, Vec<f32>) {
        let mut v = self.heap;
        v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        (
            v.iter().map(|e| e.1).collect(),
            v.iter().map(|e| e.0).collect(),
        )
    }
}

/// What evaluating a tile needs, shared by every batch of one token: the
/// head, the activations (raw and quantized) and the dispatch decision.
struct TileEval<'a> {
    w: &'a PackedQ4,
    acts: &'a Q8Acts,
    x: &'a [f32],
    integer_ok: bool,
}

/// The bound walk's mutable state: the running top-k, which tiles have
/// been evaluated, and the audit counters.
struct WalkState {
    top: TopK,
    evaluated: Vec<bool>,
    evaluated_tiles: usize,
    evaluated_rows: usize,
}

impl TileEval<'_> {
    /// Evaluate one batch of tiles across the pool, then merge the results
    /// into the heap serially (see [`BATCH`] for why batches).
    fn eval_batch(&self, batch: &[u32], state: &mut WalkState) {
        let results: Vec<(usize, usize, Vec<f32>)> = batch
            .par_iter()
            .map(|&t| {
                let t = t as usize;
                let n0 = t * TILE;
                let n1 = ((t + 1) * TILE).min(self.w.n);
                let mut vals = vec![0.0f32; n1 - n0];
                self.w
                    .dot_rows(n0, n1, self.acts, self.x, self.integer_ok, &mut vals);
                (t, n0, vals)
            })
            .collect();
        for (t, n0, vals) in results {
            state.evaluated[t] = true;
            state.evaluated_tiles += 1;
            state.evaluated_rows += vals.len();
            for (i, &y) in vals.iter().enumerate() {
                state
                    .top
                    .push(y, u32::try_from(n0 + i).expect("vocab fits u32"));
            }
        }
    }
}

/// Exact top-k of the packed head's computed logits by tile-bounded
/// branch and bound. `seed_tiles` (from a [`HotSet`]) are evaluated first
/// to establish a high threshold; pass `&[]` without one.
///
/// # Panics
/// If `x.len() != w.k`, if `k == 0`, or if the head has more rows than
/// `u32` can index (token ids are `u32`).
#[must_use]
pub fn head_topk(
    w: &PackedQ4,
    meta: &HeadMeta,
    x: &[f32],
    k: usize,
    seed_tiles: &[u32],
) -> HeadTopK {
    assert_eq!(x.len(), w.k, "activation length");
    assert!(k >= 1);
    let acts = Q8Acts::quantize(x);
    // Same dispatch rule as gemv_q4n_auto, so every evaluated row equals
    // what the dense head would have computed for it.
    let integer_ok = acts.quality <= super::kernels::quality_limit();
    let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let sx_max = acts.max_scale();
    // eps term only applies to the integer path's activation rounding.
    let eps_c = if integer_ok { 0.5 * sx_max } else { 0.0 };

    let tiles = w.n.div_ceil(TILE);
    let bound_of = |t: usize| {
        // Two roundings on purpose: the bound decides pruning and must be
        // the same number the tests reason about.
        let norm_term = meta.tile_norm[t] * x_norm;
        let eps_term = eps_c * meta.tile_act[t];
        norm_term + eps_term
    };

    let eval = TileEval {
        w,
        acts: &acts,
        x,
        integer_ok,
    };
    let mut state = WalkState {
        top: TopK::new(k.min(w.n)),
        evaluated: vec![false; tiles],
        evaluated_tiles: 0,
        evaluated_rows: 0,
    };

    // Seeds first: the hot set's previous winners establish a high
    // threshold before the ordered walk begins.
    let seed_batch: Vec<u32> = {
        let mut s: Vec<u32> = seed_tiles
            .iter()
            .copied()
            .filter(|&t| (t as usize) < tiles)
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    if !seed_batch.is_empty() {
        eval.eval_batch(&seed_batch, &mut state);
    }

    // Bound walk: tiles by bound descending, in batches; stop at the first
    // tile that cannot beat the current k-th value.
    let tile_count = u32::try_from(tiles).expect("tile count fits u32");
    let mut order: Vec<u32> = (0..tile_count).collect();
    let bounds: Vec<f32> = (0..tiles).map(bound_of).collect();
    order.sort_unstable_by(|&a, &b| {
        bounds[b as usize]
            .partial_cmp(&bounds[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cursor = 0usize;
    let mut batch_target = k.div_ceil(TILE).clamp(1, BATCH);
    while cursor < order.len() {
        let mut batch: Vec<u32> = Vec::with_capacity(batch_target);
        let mut stop = false;
        while cursor < order.len() && batch.len() < batch_target {
            let t = order[cursor];
            let ti = t as usize;
            cursor += 1;
            if state.evaluated[ti] {
                continue;
            }
            if bounds[ti] < state.top.threshold() {
                stop = true; // every later tile's bound is smaller still
                break;
            }
            batch.push(t);
        }
        if !batch.is_empty() {
            eval.eval_batch(&batch, &mut state);
        }
        if stop {
            break;
        }
        batch_target = (batch_target * 2).min(BATCH);
    }

    let (ids, vals) = state.top.into_sorted();
    HeadTopK {
        ids,
        vals,
        evaluated_rows: state.evaluated_rows,
        evaluated_tiles: state.evaluated_tiles,
    }
}

// ---------------------------------------------------------------------------
// The temporal hot set (P4.5)
// ---------------------------------------------------------------------------

/// Tracks last token's winning tiles and the hidden-state drift, to seed
/// the next token's threshold. Purely an ordering optimization — see the
/// module doc.
#[derive(Debug, Default)]
pub struct HotSet {
    /// Tiles that held last token's top-k.
    tiles: Vec<u32>,
    /// Previous hidden state (for the Lipschitz radius diagnostics).
    prev_x: Vec<f32>,
    /// Running max of `||x_t − x_{t−1}||` — the measured drift radius.
    pub drift_max: f32,
    /// Rotating cursor for the safety remainder.
    cursor: u32,
}

impl HotSet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Tiles to evaluate first this token: last token's winners plus a
    /// small rotating remainder (so every tile is touched once per
    /// `tiles / remainder` tokens).
    #[must_use]
    pub fn seeds(&mut self, total_tiles: usize, remainder: usize) -> Vec<u32> {
        let mut s = self.tiles.clone();
        let modulus = u32::try_from(total_tiles.max(1)).unwrap_or(u32::MAX);
        for _ in 0..remainder {
            self.cursor = (self.cursor + 1) % modulus;
            s.push(self.cursor);
        }
        s
    }

    /// Record this token's result and drift.
    pub fn observe(&mut self, x: &[f32], result: &HeadTopK) {
        if self.prev_x.len() == x.len() {
            let d = self
                .prev_x
                .iter()
                .zip(x)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            self.drift_max = self.drift_max.max(d);
        }
        self.prev_x = x.to_vec();
        let mut tiles: Vec<u32> = result.ids.iter().map(|&id| id / TILE_U32).collect();
        tiles.sort_unstable();
        tiles.dedup();
        self.tiles = tiles;
    }
}

// ---------------------------------------------------------------------------
// Sidecar: metadata per packed twin
// ---------------------------------------------------------------------------

/// Packed-head metadata keyed by the twin's allocation address. The `Weak`
/// is the liveness proof: a dropped twin cannot resurrect stale bounds.
type MetaByAlloc = HashMap<usize, (Weak<PackedQ4>, Arc<HeadMeta>)>;

/// Metadata for a packed head, keyed by the twin's allocation and verified
/// through a `Weak` so a dropped twin cannot resurrect stale bounds.
pub fn meta_for(packed: &Arc<PackedQ4>) -> Arc<HeadMeta> {
    static MAP: OnceLock<Mutex<MetaByAlloc>> = OnceLock::new();
    let map = MAP.get_or_init(|| Mutex::new(HashMap::new()));
    let key = Arc::as_ptr(packed) as usize;
    {
        let m = map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((w, meta)) = m.get(&key)
            && let Some(alive) = w.upgrade()
            && Arc::ptr_eq(&alive, packed)
        {
            return Arc::clone(meta);
        }
    }
    let meta = Arc::new(HeadMeta::build(packed));
    let mut m = map.lock().unwrap_or_else(PoisonError::into_inner);
    m.retain(|_, (w, _)| w.strong_count() > 0);
    m.insert(key, (Arc::downgrade(packed), Arc::clone(&meta)));
    meta
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flex::kernels::{PackedQ4, gemv_q4n_auto};
    use mummu_num::f32_from_usize;

    fn wave(len: usize, f: f32) -> Vec<f32> {
        (0..len).map(|i| (f32_from_usize(i) * f).sin()).collect()
    }

    /// The head's guarantee, stated tie-honestly: the returned values are
    /// exactly the k largest of the dense evaluation (as a multiset), each
    /// id's value is bitwise the dense value at that id, and the list is
    /// descending. Among EXACTLY-equal logits the id order may differ from
    /// a stable dense sort — the wired sentinel-dense tensor carries every
    /// tied candidate, so downstream argmax/sampling see the same choices.
    fn assert_topk_matches(dense: &[f32], got: &HeadTopK, k: usize) {
        assert_eq!(got.ids.len(), k);
        assert_eq!(got.vals.len(), k);
        for w in got.vals.windows(2) {
            assert!(w[0] >= w[1], "values must be descending: {:?}", got.vals);
        }
        for (i, (&id, &v)) in got.ids.iter().zip(&got.vals).enumerate() {
            assert_eq!(
                dense[id as usize], v,
                "rank {i}: value must be the dense value at id {id}"
            );
        }
        let mut want: Vec<f32> = dense.to_vec();
        want.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for i in 0..k {
            assert_eq!(got.vals[i], want[i], "rank {i}: multiset of top values");
        }
    }

    /// The bounded top-k equals the dense evaluation's top-k exactly —
    /// ids in order and values bitwise — on random instances, with and
    /// without hot-set seeds.
    #[test]
    fn bounded_topk_is_exact() {
        let (k_dim, vocab) = (128, 640);
        let vals = wave(k_dim * vocab, 0.37);
        let w = PackedQ4::from_f32(&vals, k_dim, vocab);
        let meta = HeadMeta::build(&w);
        for (fx, k) in [(0.011f32, 8usize), (0.023, 1), (0.005, 64)] {
            let x = wave(k_dim, fx);
            let mut dense = vec![0.0f32; vocab];
            gemv_q4n_auto(&w, &x, &mut dense);
            let got = head_topk(&w, &meta, &x, k, &[]);
            assert_topk_matches(&dense, &got, k);
            // Seeded run must return the same multiset of winners.
            let seeded = head_topk(&w, &meta, &x, k, &[3, 7, 19]);
            assert_topk_matches(&dense, &seeded, k);
        }
    }

    /// A peaked head (one dominant row) prunes almost everything; a flat
    /// head degrades toward dense but stays exact. This pins the
    /// worst-case-degrades-never-breaks property AND that pruning happens
    /// at all.
    #[test]
    fn pruning_engages_on_peaked_geometry() {
        let (k_dim, vocab) = (64, 2048);
        // Rows mostly tiny, a few huge — each big row distinct so the
        // ordering is strict, not a tie.
        let mut vals = vec![0.001f32; k_dim * vocab];
        for big in [17usize, 900, 1999] {
            let big_shift = f32_from_usize(big) * 1e-4;
            for kk in 0..k_dim {
                vals[kk * vocab + big] =
                    (1.0 + (f32_from_usize(kk) * 0.1).sin()) * (1.0 + big_shift);
            }
        }
        let w = PackedQ4::from_f32(&vals, k_dim, vocab);
        let meta = HeadMeta::build(&w);
        let x = wave(k_dim, 0.013);
        let got = head_topk(&w, &meta, &x, 3, &[]);
        assert!(
            got.evaluated_rows < vocab / 4,
            "peaked head must prune: evaluated {} of {vocab}",
            got.evaluated_rows
        );
        // Exactness even so.
        let mut dense = vec![0.0f32; vocab];
        gemv_q4n_auto(&w, &x, &mut dense);
        assert_topk_matches(&dense, &got, 3);
    }

    /// Adversarial activations (quality gate tripped): the head falls to
    /// the exact-f32 row path, the eps term drops out of the bound, and
    /// the result still equals the dense f32 evaluation's top-k.
    #[test]
    fn adversarial_activations_stay_exact() {
        let (k_dim, vocab) = (64, 320);
        let vals = wave(k_dim * vocab, 0.19);
        let w = PackedQ4::from_f32(&vals, k_dim, vocab);
        let meta = HeadMeta::build(&w);
        let mut x = vec![1e-4f32; k_dim];
        for g in 0..k_dim / GROUP {
            x[g * GROUP] = 1000.0;
        }
        let got = head_topk(&w, &meta, &x, 5, &[]);
        let mut dense = vec![0.0f32; vocab];
        gemv_q4n_auto(&w, &x, &mut dense); // dispatches to exact f32 itself
        assert_topk_matches(&dense, &got, 5);
    }

    /// The hot set improves the visit order (fewer evaluations with seeds
    /// under temporal drift) and its rotating remainder cycles.
    #[test]
    fn hot_set_seeds_and_rotates() {
        let (k_dim, vocab) = (64, 2048);
        let mut vals = vec![0.001f32; k_dim * vocab];
        for big in [100usize, 101, 700] {
            let big_shift = f32_from_usize(big) * 1e-4;
            for kk in 0..k_dim {
                vals[kk * vocab + big] = 1.0 + big_shift; // distinct
            }
        }
        let w = PackedQ4::from_f32(&vals, k_dim, vocab);
        let meta = HeadMeta::build(&w);
        let mut hot = HotSet::new();
        let x1 = wave(k_dim, 0.013);
        let r1 = head_topk(&w, &meta, &x1, 3, &hot.seeds(vocab.div_ceil(TILE), 2));
        hot.observe(&x1, &r1);
        // A slightly-drifted next token: the same winner set.
        let x2: Vec<f32> = x1.iter().map(|v| v * 1.001).collect();
        let seeds = hot.seeds(vocab.div_ceil(TILE), 2);
        assert_ne!(seeds, [] as [u32; 0]);
        let r2 = head_topk(&w, &meta, &x2, 3, &seeds);
        let sorted = |v: &[u32]| {
            let mut s = v.to_vec();
            s.sort_unstable();
            s
        };
        assert_eq!(
            sorted(&r1.ids),
            sorted(&r2.ids),
            "drifted token keeps the same winners"
        );
        hot.observe(&x2, &r2);
        assert!(hot.drift_max > 0.0);
        // The rotating cursor advances.
        let s1 = hot.seeds(64, 1);
        let s2 = hot.seeds(64, 1);
        assert_ne!(s1.last(), s2.last());
    }

    /// The per-request k override: `fetch_max` semantics while scopes
    /// overlap, safe-default fallback on drop. Large values on purpose —
    /// the override is process-global and a small k during a parallel
    /// head test's window would weaken ITS coverage, so this test proves
    /// the arithmetic without ever lowering the effective k below any
    /// other test's need.
    #[test]
    fn request_topk_overrides_and_resets() {
        assert_eq!(effective_k(), head_k());
        {
            let _a = RequestTopK::set(2000);
            assert_eq!(effective_k(), 2000);
            let _b = RequestTopK::set(3000); // the larger concurrent need wins
            assert_eq!(effective_k(), 3000);
            let _c = RequestTopK::set(2500); // a smaller one cannot shrink it
            assert_eq!(effective_k(), 3000);
        }
        assert_eq!(effective_k(), head_k(), "drop must restore the default");
    }

    /// `meta_for` memoizes per twin allocation and rebuilds for a new one.
    #[test]
    fn meta_sidecar_memoizes() {
        let w = Arc::new(PackedQ4::from_f32(&wave(64 * 64, 0.3), 64, 64));
        let a = meta_for(&w);
        let b = meta_for(&w);
        assert!(Arc::ptr_eq(&a, &b));
        let w2 = Arc::new(PackedQ4::from_f32(&wave(64 * 64, 0.31), 64, 64));
        let c = meta_for(&w2);
        assert!(!Arc::ptr_eq(&a, &c));
    }
}
