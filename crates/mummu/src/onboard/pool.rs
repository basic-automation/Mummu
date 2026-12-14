//! Embeddings from any graph: run it without a head, pool the final hidden
//! states (last token / mean / CLS — the checkpoint's own mode), and
//! L2-normalize. Every embedder goes through here.

use burn::tensor::{Device, Tensor};

use super::ir::Graph;
use crate::embed::Pooling;

/// Causal graphs prefill long inputs this many tokens at a time through
/// their cache, so attention stays `chunk x (past + chunk)` (exact:
/// chunked prefill equals one-shot). Graphs without state run in one shot.
pub const POOL_CHUNK: usize = 512;

/// `ids` pooled to one `[1, hidden]` vector (not normalized).
///
/// # Panics
/// Empty `ids`.
#[must_use]
pub fn pooled(g: &Graph, ids: &[u32], pooling: Pooling, device: &Device) -> Tensor<2> {
    assert!(!ids.is_empty(), "pooled: empty input");
    let h = g.hidden;
    let chunk = if g.state.is_empty() { ids.len() } else { POOL_CHUNK };
    let mut cache = g.fresh_cache();
    let (mut past, mut first, mut sum, mut last) = (0, None, None::<Tensor<2>>, None);
    for piece in ids.chunks(chunk) {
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
