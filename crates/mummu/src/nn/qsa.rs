//! The QSA sparse-attention indexer (block-pooled "lightning" indexer), a
//! generic block any attention node can sit behind.
//!
//! Per token the indexer caches ONE raw key (`k_proj x`, `dim` wide: no
//! norm, no rotation — pooling comes first). Every complete block of
//! `ratio` cached keys is mean-pooled, RMS-normed with `k_norm` and rotated
//! at the block's FIRST position. A query is `heads` vectors of `dim`
//! (`q_proj x`), each RMS-normed with `q_norm` and rotated at the token's
//! position. A block's score for a query is `Σ_h relu(q_h · k_b) / √dim`.
//!
//! Query at position `p` keeps:
//! - its incomplete tail — cells `(p+1)/r·r ..= p` (always kept);
//! - the `top_k / r` best-scoring COMPLETE blocks before the tail;
//! - nothing in the future (causal).
//!
//! So a row keeps at most `top_k + r - 1` cells; while `p + 1` is within
//! that every visible cell is kept and attention is exactly dense, which is
//! when [`QsaIndexer::select`] returns `None` (the caller's dense mask is
//! then bit-identical). Otherwise it returns an additive `[1, 1, t, n_kv]`
//! mask that replaces the causal mask (llama.cpp `build_qsa_sel`,
//! `qwen4exp.cpp`).
//!
//! The scorer runs on the host: correctness first, the inputs are small
//! (`dim` 128, `heads` 4).

use burn::nn::Linear;
use burn::tensor::{Device, Tensor, TensorData, Transaction};
use mummu_num::f32_from_usize;

/// Additive value of a dropped cell (the causal mask's: `exp` of it is 0,
/// and f16 never overflows).
pub const DROPPED: f32 = -1e4;

/// The indexer's weights and shape.
#[derive(Debug, Clone)]
pub struct QsaIndexer {
    /// `E → heads·dim`.
    pub q_proj: Linear,
    /// `E → dim`.
    pub k_proj: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub heads: usize,
    pub dim: usize,
    /// Block size (`compress_ratio`).
    pub ratio: usize,
    pub top_k: usize,
    /// Rotated leading dims of each `dim` vector (partial `RoPE`, neox
    /// half layout as the attention's).
    pub rope_dim: usize,
    pub theta: f32,
    pub eps: f32,
}

/// Per-generation indexer state: the raw keys, one per cached token, and
/// the pooled (normed, rotated) key of every complete block.
#[derive(Debug, Clone, Default)]
pub struct QsaState {
    pub raw: Vec<f32>,
    pub pooled: Vec<f32>,
    /// Keys not read back yet, `[1, t, dim]` each and after [`Self::raw`]:
    /// while attention is dense nobody looks at them, and reading them has
    /// the host wait for the device in every layer of every step.
    pending: Vec<Tensor<3>>,
    /// The owning indexer's `(dim, ratio)`, recorded on first use so a
    /// rewind needs no indexer.
    pub shape: Option<(usize, usize)>,
}

impl QsaState {
    /// Cached tokens.
    #[must_use]
    pub fn len(&self, dim: usize) -> usize {
        self.raw.len() / dim + self.waiting()
    }

    /// Bytes the keys take, read back or not.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        4 * (self.raw.len() + self.pooled.len()) as u64 + self.pending.iter().map(crate::spec::tensor_bytes).sum::<u64>()
    }

    fn waiting(&self) -> usize {
        self.pending.iter().map(|k| k.dims()[1]).sum()
    }

    /// Drop every token at or past `len` (speculative rewind); a block that
    /// is no longer complete loses its pooled key.
    pub fn truncate(&mut self, len: usize, dim: usize, ratio: usize) {
        while let Some(k) = self.pending.pop() {
            let before = self.len(dim);
            let t = k.dims()[1].min(len.saturating_sub(before));
            if t > 0 {
                self.pending.push(k.narrow(1, 0, t));
                break;
            }
        }
        self.raw.truncate(len * dim);
        self.pooled.truncate(len / ratio * dim);
    }

    /// [`Self::truncate`] with the recorded shape (no-op before first use).
    pub fn truncate_tokens(&mut self, len: usize) {
        if let Some((dim, ratio)) = self.shape {
            self.truncate(len, dim, ratio);
        }
    }

    /// The keys not read back yet, for persisting the state as it stands.
    #[must_use]
    pub fn pending(&self) -> &[Tensor<3>] {
        &self.pending
    }

    /// Take back keys [`Self::pending`] handed out (a restored state).
    pub fn set_pending(&mut self, pending: Vec<Tensor<3>>) {
        self.pending = pending;
    }
}

fn rms_norm(x: &mut [f32], gamma: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / f32_from_usize(x.len());
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(gamma) {
        *v *= inv * g;
    }
}

/// What the neox-layout `RoPE` over `rope_dim` dims turns each pair by per
/// position.
fn turns(rope_dim: usize, theta: f32) -> Vec<f32> {
    (0..rope_dim / 2).map(|k| 1.0f32 / theta.powf(2.0 * f32_from_usize(k) / f32_from_usize(rope_dim))).collect()
}

/// That `RoPE` over the leading dims of `x` at `pos`.
fn rope(x: &mut [f32], pos: usize, turns: &[f32]) {
    let half = turns.len();
    let p = f32_from_usize(pos);
    for (k, inv) in turns.iter().enumerate() {
        let (s, c) = (p * inv).sin_cos();
        let (a, b) = (x[k], x[k + half]);
        x[k] = a * c - b * s;
        x[k + half] = b * c + a * s;
    }
}

impl QsaIndexer {
    /// The most cells a query keeps (top blocks plus the tail).
    #[must_use]
    pub const fn keep(&self) -> usize {
        self.top_k + self.ratio - 1
    }

    /// The most cells a query keeps under an optional `top_k` override
    /// (auto-tune lever from [`super::static_kv::AttentionPolicy`]).
    #[must_use]
    pub fn keep_with(&self, top_k_override: Option<usize>) -> usize {
        top_k_override.unwrap_or(self.top_k) + self.ratio - 1
    }

    /// Append the raw keys of `t` new tokens and pool every block they
    /// complete. `k` is `[t, dim]` row-major.
    pub fn push_keys(&self, k: &[f32], state: &mut QsaState) {
        let d = self.dim;
        state.shape = Some((d, self.ratio));
        state.raw.extend_from_slice(k);
        let n = state.len(d);
        let turns = turns(self.rope_dim, self.theta);
        while state.pooled.len() / d < n / self.ratio {
            let b = state.pooled.len() / d;
            let mut m = vec![0f32; d];
            for c in b * self.ratio..(b + 1) * self.ratio {
                for (acc, v) in m.iter_mut().zip(&state.raw[c * d..(c + 1) * d]) {
                    *acc += v;
                }
            }
            let inv = 1.0 / f32_from_usize(self.ratio);
            m.iter_mut().for_each(|v| *v *= inv);
            rms_norm(&mut m, &self.k_norm, self.eps);
            rope(&mut m, b * self.ratio, &turns);
            state.pooled.extend_from_slice(&m);
        }
    }

    /// Read the keys that wait on the device, all at once.
    fn settle(&self, state: &mut QsaState) {
        let waiting = std::mem::take(&mut state.pending);
        if waiting.is_empty() {
            return;
        }
        let read = waiting.into_iter().fold(Transaction::default(), Transaction::register).execute();
        let keys: Vec<f32> = read.into_iter().flat_map(|d| d.convert::<f32>().try_into_vec::<f32>().expect("qsa read back")).collect();
        self.push_keys(&keys, state);
    }

    /// Host core: given the new tokens' raw queries `q` (`[t, heads·dim]`)
    /// and raw keys `k` (`[t, dim]`) at positions `past..past+t`, update
    /// `state` and return the additive mask `[t, past+t]` — or `None` when
    /// every row keeps every visible cell (dense attention is exact).
    #[must_use]
    pub fn select_host(&self, q: &[f32], k: &[f32], t: usize, past: usize, state: &mut QsaState) -> Option<Vec<f32>> {
        self.select_host_top_k(q, k, t, past, state, None)
    }

    /// [`Self::select_host`] with an optional runtime `top_k` override.
    #[must_use]
    pub fn select_host_top_k(
        &self,
        q: &[f32],
        k: &[f32],
        t: usize,
        past: usize,
        state: &mut QsaState,
        top_k_override: Option<usize>,
    ) -> Option<Vec<f32>> {
        let (d, h, r) = (self.dim, self.heads, self.ratio);
        let top_k = top_k_override.unwrap_or(self.top_k);
        let keep = top_k + r - 1;
        self.settle(state);
        assert_eq!(state.len(d), past, "qsa: indexer cache holds {} tokens, past is {past}", state.len(d));
        self.push_keys(k, state);
        let n_kv = past + t;
        if n_kv <= keep {
            return None;
        }
        let scale = 1.0 / f32_from_usize(d).sqrt();
        let n_top = top_k / r;
        let mut mask = vec![DROPPED; t * n_kv];
        let turns = turns(self.rope_dim, self.theta);
        let pooled = &state.pooled[..];
        let select = |(i, row): (usize, &mut [f32])| {
            let p = past + i;
            if p < keep {
                row[..=p].fill(0.0);
                return;
            }
            let mut qh = q[i * h * d..(i + 1) * h * d].to_vec();
            for hq in qh.chunks_mut(d) {
                rms_norm(hq, &self.q_norm, self.eps);
                rope(hq, p, &turns);
            }
            let tail = (p + 1) / r * r;
            let mut scores: Vec<(f32, usize)> = (0..tail / r)
                .map(|b| {
                    let kb = &pooled[b * d..(b + 1) * d];
                    let s: f32 = qh
                        .chunks(d)
                        .map(|hq| hq.iter().zip(kb).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                        .sum();
                    (s * scale, b)
                })
                .collect();
            // Highest score first; ties to the earlier block.
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, b) in scores.iter().take(n_top) {
                row[b * r..(b + 1) * r].fill(0.0);
            }
            row[tail..=p].fill(0.0);
        };
        // A prompt's rows do not wait for each other.
        if t == 1 {
            select((0, &mut mask));
        } else {
            use rayon::prelude::*;
            mask.par_chunks_mut(n_kv).enumerate().for_each(select);
        }
        Some(mask)
    }

    /// Keep one token's raw key `k [1, 1, dim]`, written on the device
    /// while attention is dense, for a later row to be scored against. The
    /// recorded step writes the key and the host keeps it through here, so
    /// the write is part of the recording and no stop is spent on it.
    ///
    /// # Panics
    /// The state already holds [`Self::keep`] tokens: past there a row
    /// selects, and its key is [`Self::select`]'s to read at once.
    pub fn push_pending(&self, state: &mut QsaState, k: Tensor<3>) {
        assert!(state.len(self.dim) < self.keep(), "qsa: a recorded key past the dense range");
        assert_eq!(k.dims(), [1, 1, self.dim], "qsa: one token's key");
        state.shape = Some((self.dim, self.ratio));
        state.pending.push(k);
        self.settle_when_full(state);
    }

    /// Read the waiting keys whenever as many wait as are here already, so
    /// a long answer reads a handful of times.
    fn settle_when_full(&self, state: &mut QsaState) {
        if state.waiting() * self.dim >= state.raw.len().max(self.ratio * self.dim) {
            self.settle(state);
        }
    }

    /// The device form of [`Self::select_host`]: `x` is the attention
    /// node's input `[1, t, E]`; the mask (when not dense) is
    /// `[1, 1, t, past+t]` on `x`'s device.
    ///
    /// # Panics
    /// A batch other than 1, or a state that does not hold `past` tokens.
    pub fn select(&self, x: &Tensor<3>, past: usize, state: &mut QsaState) -> Option<Tensor<4>> {
        self.select_top_k(x, past, state, None)
    }

    /// [`Self::select`] with an optional runtime `top_k` override, enabling
    /// auto-tune / [`super::static_kv::AttentionPolicy`] to tune sparse KV
    /// block retention dynamically without rebuilding the indexer.
    ///
    /// # Panics
    /// As [`Self::select`].
    pub fn select_top_k(
        &self,
        x: &Tensor<3>,
        past: usize,
        state: &mut QsaState,
        top_k_override: Option<usize>,
    ) -> Option<Tensor<4>> {
        let [b, t, _] = x.dims();
        assert_eq!(b, 1, "qsa: batch 1 only");
        let read = |y: Tensor<3>| y.into_data().convert::<f32>().try_to_vec::<f32>().expect("qsa read back");
        let k = super::linear(&self.k_proj, x.clone());
        let n_kv = past + t;
        let keep = self.keep_with(top_k_override);
        if n_kv <= keep {
            // Dense is exact: only the keys are needed, and for later rows.
            // They are read whenever as many wait as are here already, so a
            // long answer reads a handful of times.
            assert_eq!(state.len(self.dim), past, "qsa: indexer cache");
            state.shape = Some((self.dim, self.ratio));
            state.pending.push(k);
            self.settle_when_full(state);
            return None;
        }
        let k = read(k);
        let q = read(super::linear(&self.q_proj, x.clone()));
        let m = self.select_host_top_k(&q, &k, t, past, state, top_k_override)?;
        let device: Device = x.device();
        let dtype = crate::backend::float_dtype(&device);
        Some(Tensor::<2>::from_data(TensorData::new(m, [t, n_kv]), (&device, dtype)).reshape([1, 1, t, n_kv]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            mummu_num::f32_from_u64(self.0 >> 40) / mummu_num::f32_from_u64(1 << 24) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    fn indexer(rng: &mut Rng, heads: usize, dim: usize, ratio: usize, top_k: usize) -> QsaIndexer {
        let device = crate::backend::cpu_device();
        let lin = |rng: &mut Rng, o: usize| Linear {
            weight: burn::module::Param::from_tensor(Tensor::<2>::from_data(TensorData::new(rng.vec(8 * o), [8, o]), &device)),
            bias: None,
        };
        QsaIndexer {
            q_proj: lin(rng, heads * dim),
            k_proj: lin(rng, dim),
            q_norm: rng.vec(dim).iter().map(|v| 1.0 + 0.3 * v).collect(),
            k_norm: rng.vec(dim).iter().map(|v| 1.0 + 0.3 * v).collect(),
            heads,
            dim,
            ratio,
            top_k,
            rope_dim: dim / 2,
            theta: 1e4,
            eps: 1e-6,
        }
    }

    /// The spec, written as plainly as possible: per query, per cell the
    /// cell's block score (tail +1e9, future -inf), keep the top
    /// `min(visible, top_k + r - 1)` cells — with the tail's unfilled
    /// slots dead, i.e. only whole complete blocks besides the tail.
    fn naive(ix: &QsaIndexer, q: &[f32], k: &[f32], n: usize) -> Vec<Vec<bool>> {
        let (d, h, r) = (ix.dim, ix.heads, ix.ratio);
        let mut out = Vec::new();
        for p in 0..n {
            let tail = (p + 1) / r * r;
            let mut qh = q[p * h * d..(p + 1) * h * d].to_vec();
            for hq in qh.chunks_mut(d) {
                rms_norm(hq, &ix.q_norm, ix.eps);
                rope(hq, p, &turns(ix.rope_dim, ix.theta));
            }
            let score_of = |b: usize| -> f32 {
                let mut m = vec![0f32; d];
                for c in b * r..(b + 1) * r {
                    for j in 0..d {
                        m[j] += k[c * d + j] / f32_from_usize(r);
                    }
                }
                rms_norm(&mut m, &ix.k_norm, ix.eps);
                rope(&mut m, b * r, &turns(ix.rope_dim, ix.theta));
                qh.chunks(d).map(|hq| hq.iter().zip(&m).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum::<f32>() / f32_from_usize(d).sqrt()
            };
            let mut cells: Vec<(f32, usize)> = (0..=p)
                .map(|c| (if c >= tail { 1e9 } else { score_of(c / r) }, c))
                .collect();
            cells.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1 / r).cmp(&(b.1 / r))).then(a.1.cmp(&b.1)));
            let keep = (p + 1).min(ix.top_k + r - 1);
            let blocks_allowed = ix.top_k / r;
            let mut keepset = vec![false; n];
            let mut blocks = std::collections::BTreeSet::new();
            for &(_, c) in cells.iter().take(keep) {
                if c >= tail {
                    keepset[c] = true;
                } else if blocks.len() < blocks_allowed || blocks.contains(&(c / r)) {
                    blocks.insert(c / r);
                }
            }
            for b in blocks {
                for c in b * r..(b + 1) * r {
                    keepset[c] = true;
                }
            }
            out.push(keepset);
        }
        out
    }

    #[test]
    fn selection_matches_the_naive_spec_across_prefill_chunks_and_decode() {
        let mut rng = Rng(0x51A5_EED1);
        let (heads, dim, ratio, top_k) = (2, 8, 4, 8);
        let ix = indexer(&mut rng, heads, dim, ratio, top_k);
        let n = 40;
        let q = rng.vec(n * heads * dim);
        let k = rng.vec(n * dim);
        let want = naive(&ix, &q, &k, n);
        // Prefill 13, chunk of 9, then one by one.
        let mut st = QsaState::default();
        let mut past = 0;
        let mut steps = vec![13, 9];
        steps.extend(std::iter::repeat_n(1, n - 22));
        let mut sparse_rows = 0;
        for t in steps {
            let m = ix.select_host(&q[past * heads * dim..(past + t) * heads * dim], &k[past * dim..(past + t) * dim], t, past, &mut st);
            let n_kv = past + t;
            for i in 0..t {
                let p = past + i;
                let got: Vec<bool> = match &m {
                    None => (0..n_kv).map(|c| c <= p).collect(),
                    Some(m) => m[i * n_kv..(i + 1) * n_kv].iter().map(|&v| v == 0.0).collect(),
                };
                assert_eq!(got, want[p][..n_kv].to_vec(), "row {p}");
                sparse_rows += usize::from(want[p].iter().filter(|&&b| b).count() < p + 1);
            }
            past += t;
        }
        assert!(sparse_rows > 10, "the test exercises the sparse case ({sparse_rows} rows)");
    }

    #[test]
    fn truncate_rewinds_raw_and_pooled_keys() {
        let mut rng = Rng(7);
        let ix = indexer(&mut rng, 1, 4, 4, 4);
        let k = rng.vec(11 * 4);
        let mut a = QsaState::default();
        ix.push_keys(&k, &mut a);
        a.truncate(6, 4, 4);
        let mut b = QsaState::default();
        ix.push_keys(&k[..24], &mut b);
        assert_eq!(a.raw, b.raw);
        assert_eq!(a.pooled, b.pooled);
    }

    /// Keys left on the device while attention is dense are the ones a later
    /// row is scored against, through a rewind and across the dense limit.
    #[test]
    fn keys_read_late_select_what_keys_read_at_once_do() {
        let mut rng = Rng(0xDEAD_10CC);
        let ix = indexer(&mut rng, 2, 8, 4, 12);
        let device = crate::backend::cpu_device();
        let n = 40;
        let x = Tensor::<3>::from_data(TensorData::new(rng.vec(n * 8), [1, n, 8]), &device);
        let host = |l: &Linear, x: &Tensor<3>| crate::nn::linear(l, x.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let (mut late, mut now) = (QsaState::default(), QsaState::default());
        let (mut waited, mut sparse) = (0, 0);
        let mut run = |late: &mut QsaState, now: &mut QsaState, past: usize, t: usize| {
            let x = x.clone().narrow(1, past, t);
            let got = ix.select(&x, past, late).map(|m| m.into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
            waited += usize::from(!late.pending.is_empty());
            let want = ix.select_host(&host(&ix.q_proj, &x), &host(&ix.k_proj, &x), t, past, now);
            sparse += usize::from(want.is_some());
            assert_eq!(got, want, "{t} from {past}");
            assert_eq!(late.len(8), past + t);
        };
        for (past, t) in [(0, 3), (3, 1), (4, 1), (5, 4), (9, 1), (10, 1), (11, 2)] {
            run(&mut late, &mut now, past, t);
        }
        // Into the middle of a waiting pair, then on past the dense limit.
        assert_eq!(late.pending.last().map(|k| k.dims()[1]), Some(2));
        late.truncate_tokens(12);
        now.truncate_tokens(12);
        for past in 12..n {
            run(&mut late, &mut now, past, 1);
        }
        assert!(waited > 5 && sparse > 20, "{waited} steps left keys waiting, {sparse} were sparse");
    }

    /// The mask at every position past the dense limit is the host's, also
    /// for a state that was copied to another slot (the snapshot a slot
    /// move takes) and rewound into the sparse range, then written again
    /// with the same tokens: neither the copy nor the rewind leaves a
    /// stale pooled block scoring a later row.
    #[test]
    fn mask_after_a_slot_move_and_rewind_equals_the_hosts() {
        let mut rng = Rng(0x51A5_701);
        let (heads, dim, ratio, top_k) = (2, 8, 4, 8);
        let ix = indexer(&mut rng, heads, dim, ratio, top_k);
        assert_eq!(ix.keep(), 11, "dense up to 11 positions, sparse past them");
        let n = 40;
        let q = rng.vec(n * heads * dim);
        let k = rng.vec(n * dim);
        let row = |st: &mut QsaState, p: usize| {
            ix.select_host(&q[p * heads * dim..(p + 1) * heads * dim], &k[p * dim..(p + 1) * dim], 1, p, st)
        };
        // The host's rows, one continuous pass.
        let mut host = QsaState::default();
        let want: Vec<Option<Vec<f32>>> = (0..n).map(|p| row(&mut host, p)).collect();
        assert!(want[..ix.keep()].iter().all(Option::is_none), "dense rows select nothing");
        assert!(want[ix.keep()..].iter().all(Option::is_some), "every later row is sparse");
        // The same pass, copied at 30 (a slot move) and rewound to 17,
        // inside a block the sparse rows already scored against.
        let mut moved = QsaState::default();
        for p in 0..30 {
            assert_eq!(row(&mut moved, p), want[p], "row {p} before the move");
        }
        let mut moved = moved.clone();
        moved.truncate_tokens(17);
        assert_eq!(moved.len(dim), 17);
        for p in 17..n {
            assert_eq!(row(&mut moved, p), want[p], "row {p} after the move and rewind");
        }
        // And rewound below the dense limit, where the fixed mask buffer
        // carries the causal row: dense again, then sparse as before.
        moved.truncate_tokens(5);
        for p in 5..n {
            assert_eq!(row(&mut moved, p), want[p], "row {p} after rewinding into the dense range");
        }
    }

    /// Keys kept one at a time through [`QsaIndexer::push_pending`], as a
    /// recorded step leaves them, select what keys read at once do once the
    /// rows turn sparse.
    #[test]
    fn recorded_keys_select_what_keys_read_at_once_do() {
        let mut rng = Rng(0xBEEF_1234);
        let ix = indexer(&mut rng, 2, 8, 4, 12);
        let device = crate::backend::cpu_device();
        let n = 40;
        let x = Tensor::<3>::from_data(TensorData::new(rng.vec(n * 8), [1, n, 8]), &device);
        let (mut recorded, mut now) = (QsaState::default(), QsaState::default());
        for past in 0..n {
            let row = x.clone().narrow(1, past, 1);
            if past < ix.keep() {
                ix.push_pending(&mut recorded, crate::nn::linear(&ix.k_proj, row.clone()));
            } else {
                let got = ix.select(&row, past, &mut recorded).map(|m| m.into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
                let want = ix.select(&row, past, &mut now).map(|m| m.into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
                assert!(want.is_some(), "row {past} is sparse");
                assert_eq!(got, want, "row {past}");
                continue;
            }
            assert_eq!(recorded.len(8), past + 1);
            assert!(ix.select(&row, past, &mut now).is_none(), "row {past} is dense");
        }
    }

    #[test]
    fn select_top_k_override_adjusts_sparse_block_budget() {
        let mut rng = Rng(0xCAFE_4242);
        let ix = indexer(&mut rng, 2, 8, 4, 16);
        let device = crate::backend::cpu_device();
        let n = 32;
        let x = Tensor::<3>::from_data(TensorData::new(rng.vec(n * 8), [1, n, 8]), &device);

        // Tighter top_k override (4 = 1 block) keeps fewer cells than default (16 = 4 blocks).
        let (mut st_tight, mut st_default) = (QsaState::default(), QsaState::default());
        let m_tight = ix.select_top_k(&x, 0, &mut st_tight, Some(4)).expect("sparse under top_k=4");
        let m_default = ix.select_top_k(&x, 0, &mut st_default, None).expect("sparse under top_k=16");
        let vt = m_tight.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let vd = m_default.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let kept_last = |v: &[f32]| v[(n - 1) * n..].iter().filter(|&&x| x == 0.0).count();
        // Last row p = 31 (tail = 32, wait: (31+1)/4*4 = 32 so tail is empty and all 8 blocks are complete):
        // top_k=4 keeps 4 cells; top_k=16 keeps 16 cells.
        assert_eq!(kept_last(&vt), 4);
        assert_eq!(kept_last(&vd), 16);
    }
}
