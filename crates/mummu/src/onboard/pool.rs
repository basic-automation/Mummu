//! Embeddings from any graph: run it without a head, pool the final hidden
//! states (last token / mean / CLS — the checkpoint's own mode), and
//! L2-normalize. Every embedder goes through here.

use burn::tensor::{Device, Tensor};

use super::ir::Graph;
use crate::embed::Pooling;

/// `ids` pooled to one `[1, hidden]` vector (not normalized).
///
/// # Panics
/// Empty `ids`.
#[must_use]
pub fn pooled(g: &Graph, ids: &[u32], pooling: Pooling, device: &Device) -> Tensor<2> {
    assert!(!ids.is_empty(), "pooled: empty input");
    let h = g.hidden;
    let mut cache = g.fresh_cache();
    let (mut past, mut first, mut sum, mut last) = (0, None, None::<Tensor<2>>, None);
    while past < ids.len() {
        let rest = &ids[past..];
        // A graph with state takes a long input in pieces (exact: each
        // attends to every row before it), as a prompt does: the host's raced
        // micro-batch, or what the accelerator has memory for.
        let n = if g.state.is_empty() {
            rest.len()
        } else if crate::backend::is_flex(device) {
            g.host.micro_batch()
        } else {
            g.prefill_chunk(rest.len(), past, device)
        };
        let piece = &rest[..n.min(rest.len())];
        let x = g.hidden(piece, past, &mut cache, device); // [1, t, h]
        let t = piece.len();
        match pooling {
            Pooling::Cls => {
                if first.is_none() {
                    first = Some(x.narrow(1, 0, 1).reshape([1, h]));
                }
            }
            Pooling::Mean => {
                let s = x.sum_dim(1).reshape([1, h]);
                sum = Some(match sum {
                    None => s,
                    Some(a) => a.add(s),
                });
            }
            Pooling::LastToken => last = Some(x.narrow(1, t - 1, 1).reshape([1, h])),
        }
        past += t;
    }
    match pooling {
        Pooling::Cls => first,
        Pooling::Mean => sum.map(|s| s.div_scalar(mummu_num::f32_from_usize(ids.len()))),
        Pooling::LastToken => last,
    }
    .expect("at least one chunk")
}

/// Divide a `[1, d]` row by its L2 norm (floored, so an all-zero row stays
/// zero — `torch.nn.functional.normalize`'s eps).
#[must_use]
pub fn l2_normalize(x: Tensor<2>) -> Tensor<2> {
    let norm = x.clone().powf_scalar(2.0).sum_dim(1).sqrt().clamp_min(1e-12);
    x.div(norm)
}

/// The embedding of `ids`: [`pooled`], normalized when `normalize`.
#[must_use]
pub fn embed(g: &Graph, ids: &[u32], pooling: Pooling, normalize: bool, device: &Device) -> Tensor<2> {
    let p = pooled(g, ids, pooling, device);
    if normalize { l2_normalize(p) } else { p }
}

/// Padded rows one batched forward carries at most, and rows in it: the
/// bound on its activations and KV state (a 0.6B trunk at 16k padded
/// tokens holds ~0.4 GiB of f32 KV). Short inputs are dispatch-bound, so
/// the batch is where the win is; a row longer than the budget runs
/// alone through [`pooled`]'s chunking, as ever.
pub const BATCH_TOKENS: usize = 16_384;
pub const BATCH_ROWS: usize = 64;

/// Group row indices into batches: longest first, each batch's padded
/// size (`rows * longest`) within `budget` and its rows within
/// [`BATCH_ROWS`], so padding waste stays small and no forward is
/// unbounded. A row over budget is a batch of its own. Every index
/// appears once; the caller scatters results back to input order.
#[must_use]
pub fn plan_batches(lens: &[usize], budget: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lens.len()).collect();
    order.sort_by(|&a, &b| lens[b].cmp(&lens[a]).then(a.cmp(&b)));
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in order {
        match out.last_mut() {
            // Sorted descending: the batch's longest row came first.
            Some(batch) if batch.len() < BATCH_ROWS && (batch.len() + 1) * lens[batch[0]] <= budget => batch.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// Every row of `rows` pooled to `[rows.len(), hidden]` (not
/// normalized), in input order: padded batches through the trunk where
/// the graph [`Graph::batches`], each row alone where it does not. A
/// row's vector is its [`pooled`] vector either way.
///
/// # Panics
/// An empty row.
#[must_use]
pub fn pooled_batch(g: &Graph, rows: &[&[u32]], pooling: Pooling, device: &Device) -> Tensor<2> {
    assert!(rows.iter().all(|r| !r.is_empty()), "pooled_batch: empty row");
    if rows.is_empty() {
        return Tensor::<2>::zeros([0, g.hidden], device);
    }
    let lens: Vec<usize> = rows.iter().map(|r| r.len()).collect();
    let mut done: Vec<Option<Tensor<2>>> = (0..rows.len()).map(|_| None).collect();
    for batch in plan_batches(&lens, BATCH_TOKENS) {
        let group: Vec<&[u32]> = batch.iter().map(|&i| rows[i]).collect();
        let pooled_rows = (group.len() > 1 && lens[batch[0]] <= BATCH_TOKENS)
            .then(|| g.hidden_batch(&group, device))
            .flatten()
            .map(|x| pool_rows(x, &batch.iter().map(|&i| lens[i]).collect::<Vec<_>>(), pooling, device));
        match pooled_rows {
            Some(vectors) => {
                for (at, &i) in batch.iter().enumerate() {
                    done[i] = Some(vectors.clone().narrow(0, at, 1));
                }
            }
            None => {
                for &i in &batch {
                    done[i] = Some(pooled(g, rows[i], pooling, device));
                }
            }
        }
    }
    Tensor::cat(done.into_iter().map(|v| v.expect("every row pooled")).collect(), 0)
}

/// [`pooled_batch`], normalized when `normalize`.
#[must_use]
pub fn embed_batch(g: &Graph, rows: &[&[u32]], pooling: Pooling, normalize: bool, device: &Device) -> Tensor<2> {
    let p = pooled_batch(g, rows, pooling, device);
    if normalize { l2_normalize(p) } else { p }
}

/// Pool a padded batch's hidden states `[b, t, hidden]` to `[b, hidden]`:
/// the first position, each row's own last, or the mean over its real
/// positions (padding contributes nothing).
fn pool_rows(x: Tensor<3>, lens: &[usize], pooling: Pooling, device: &Device) -> Tensor<2> {
    let [b, t, h] = x.dims();
    match pooling {
        Pooling::Cls => x.narrow(1, 0, 1).reshape([b, h]),
        Pooling::LastToken => Tensor::cat((0..b).map(|i| x.clone().narrow(0, i, 1).narrow(1, lens[i] - 1, 1).reshape([1, h])).collect(), 0),
        Pooling::Mean => {
            let mut keep = vec![0f32; b * t];
            for (i, &n) in lens.iter().enumerate() {
                keep[i * t..i * t + n].fill(1.0);
            }
            let keep = Tensor::<2>::from_data(burn::tensor::TensorData::new(keep, [b, t]), (device, crate::backend::float_dtype(device))).reshape([b, t, 1]);
            let sum = x.mul(keep).sum_dim(1).reshape([b, h]);
            let counts: Vec<f32> = lens.iter().map(|&n| mummu_num::f32_from_usize(n)).collect();
            let counts = Tensor::<2>::from_data(burn::tensor::TensorData::new(counts, [b, 1]), (device, crate::backend::float_dtype(device)));
            sum.div(counts)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_group_like_lengths_within_budget() {
        // Sorted descending, packed while rows * longest fits.
        assert_eq!(plan_batches(&[10, 10, 10, 10], 40), vec![vec![0, 1, 2, 3]]);
        assert_eq!(plan_batches(&[10, 10, 10, 10], 30), vec![vec![0, 1, 2], vec![3]]);
        // A long row does not drag short ones into its padding.
        assert_eq!(plan_batches(&[100, 5, 5, 5], 100), vec![vec![0], vec![1, 2, 3]]);
        // Over budget: alone, never dropped.
        assert_eq!(plan_batches(&[500, 5], 100), vec![vec![0], vec![1]]);
        assert_eq!(plan_batches(&[], 100), Vec::<Vec<usize>>::new());
        assert_eq!(plan_batches(&[7], 100), vec![vec![0]]);
    }

    #[test]
    fn every_index_is_planned_once() {
        let lens: Vec<usize> = (0..500).map(|i| (i * 37) % 900 + 1).collect();
        let mut seen: Vec<usize> = plan_batches(&lens, BATCH_TOKENS).into_iter().flatten().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..500).collect::<Vec<_>>());
        for batch in plan_batches(&lens, BATCH_TOKENS) {
            assert!(batch.len() <= BATCH_ROWS);
            let longest = batch.iter().map(|&i| lens[i]).max().unwrap();
            assert!(batch.len() == 1 || batch.len() * longest <= BATCH_TOKENS, "batch of {} x {longest} over budget", batch.len());
        }
    }

    #[test]
    fn pool_rows_reads_each_rows_own_positions() {
        let device = crate::backend::cpu_device();
        // Row 0: [1,2] [3,4] pad [99,99]; row 1: [5,6] [7,8] [9,10].
        let x = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 99.0, 99.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], [2, 3, 2]),
            (&device, crate::backend::float_dtype(&device)),
        );
        let lens = [2, 3];
        let read = |p| pool_rows(x.clone(), &lens, p, &device).into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(read(Pooling::Cls), vec![1.0, 2.0, 5.0, 6.0]);
        assert_eq!(read(Pooling::LastToken), vec![3.0, 4.0, 9.0, 10.0]);
        assert_eq!(read(Pooling::Mean), vec![2.0, 3.0, 7.0, 8.0]);
    }
}
