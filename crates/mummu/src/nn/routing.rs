//! The independent reference of [`super::softmax_route`] (tests only):
//! softmax over the router logits, the `k` most probable experts, weights
//! renormalized over those `k` (llama.cpp `norm_w`), on plain slices.

use mummu_num::narrow;

/// Floor on the selected-probability sum before renormalizing: llama.cpp's
/// `ggml_clamp(weights_sum, 6.103515625e-5, INF)` — the smallest positive
/// F16 value, so the division can never blow up.
pub const WEIGHT_SUM_FLOOR: f32 = 1.0 / 16384.0;

fn check_len(what: &str, got: usize, n: usize, width: usize) -> Result<(), String> {
    match n.checked_mul(width) {
        Some(want) if want == got => Ok(()),
        _ => Err(format!("{what}: {got} values is not {n} rows x {width}")),
    }
}

/// Per-token routing decisions: `k` expert ids and weights per token,
/// `ids[t*k + s]` / `weights[t*k + s]`, slots in descending probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    pub n: usize,
    pub k: usize,
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Softmax of one row, the way ggml's CPU `soft_max` does it: shift by the
/// max (so no exponential overflows), accumulate the normalizer in f64,
/// scale by its f32 reciprocal.
fn softmax_row(logits: &[f32], probs: &mut [f32]) {
    debug_assert_eq!(logits.len(), probs.len());
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for (p, &l) in probs.iter_mut().zip(logits) {
        let v = (l - max).exp();
        sum += f64::from(v);
        *p = v;
    }
    let scale = narrow(1.0 / sum);
    for p in probs.iter_mut() {
        *p *= scale;
    }
}

/// Divide selected probabilities by their sum, clamped below at
/// [`WEIGHT_SUM_FLOOR`] (llama.cpp `norm_w`). The sum is accumulated in f64
/// like ggml's `sum_rows`.
pub(crate) fn renormalize(top: &mut [f32]) {
    let sum: f64 = top.iter().map(|&p| f64::from(p)).sum();
    let sum = narrow(sum).max(WEIGHT_SUM_FLOOR);
    for w in top.iter_mut() {
        *w /= sum;
    }
}

/// Route `n` tokens: softmax over all `n_experts` logits per token, the `k`
/// most probable experts, weights renormalized over those `k` (no extra
/// scale — see the module doc).
///
/// Ties: when two probabilities are bit-equal at the selection boundary,
/// the LOWER expert id wins, and equal-probability slots are ordered by
/// ascending id. ggml's order for exact ties is its sort's business (not
/// verified to match); it only matters when two logits are bit-equal.
///
/// # Errors
/// On a mis-sized `logits`, `k` outside `1..=n_experts`, or a non-finite
/// logit (an inf/NaN router output would otherwise route silently to
/// arbitrary experts).
pub fn route(logits: &[f32], n: usize, n_experts: usize, k: usize) -> Result<Routing, String> {
    if n_experts == 0 || k == 0 || k > n_experts {
        return Err(format!("top-{k} of {n_experts} experts is not a routing"));
    }
    check_len("router logits", logits.len(), n, n_experts)?;
    if let Some(i) = logits.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "router logit for token {} expert {} is {}",
            i / n_experts,
            i % n_experts,
            logits[i]
        ));
    }
    let mut ids = Vec::with_capacity(n * k);
    let mut weights = Vec::with_capacity(n * k);
    let mut probs = vec![0f32; n_experts];
    // (prob, id), descending prob then ascending id; at most k long.
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for row in logits.chunks_exact(n_experts) {
        softmax_row(row, &mut probs);
        best.clear();
        // Ids are counted in u32 directly: an expert count past u32::MAX
        // is refused at construction (`RoutedExperts::from_layers`).
        for (id, &p) in (0u32..).zip(probs.iter()) {
            // Ids arrive ascending, so a strict comparison keeps an earlier
            // (lower) id ahead of a later equal probability.
            if best.len() == k && p <= best[k - 1].0 {
                continue;
            }
            let pos = best.partition_point(|&(q, _)| q >= p);
            best.insert(pos, (p, id));
            best.truncate(k);
        }
        let start = weights.len();
        for &(p, id) in &best {
            ids.push(id);
            weights.push(p);
        }
        renormalize(&mut weights[start..]);
    }
    Ok(Routing { n, k, ids, weights })
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The router every graph runs picks the same experts with the same
    /// weights as this reference.
    #[test]
    fn the_graphs_router_agrees_with_the_reference() {
        use burn::tensor::{Tensor, TensorData};
        let (n, e, k) = (7, 256, 8);
        let mut s = 11u32;
        let logits: Vec<f32> = (0..n * e)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 16) as f32 / 8192.0 - 4.0
            })
            .collect();
        let want = route(&logits, n, e, k).unwrap();
        let t = Tensor::<2>::from_data(TensorData::new(logits, [n, e]), &crate::backend::cpu_device());
        let got = crate::nn::route_logits(t, e, k, true);
        for x in 0..e {
            let mut rows = got.per_expert[x].0.iter().zip(&got.per_expert[x].1);
            for t in 0..n {
                if let Some(slot) = (0..k).find(|&s| want.ids[t * k + s] as usize == x) {
                    let (r, w) = rows.next().expect("routed");
                    assert_eq!(*r as usize, t);
                    assert!((w - want.weights[t * k + slot]).abs() < 1e-6);
                }
            }
            assert!(rows.next().is_none(), "expert {x} has rows the reference does not");
        }
    }

    #[test]
    fn the_router_picks_the_most_probable_and_renormalizes_without_scale() {
        let logits = [0.0f32, 3.0, 1.0, 2.5, -2.0, 2.0, 0.5, 2.9];
        let r = route(&logits, 1, 8, 3).unwrap();
        assert_eq!(r.ids, vec![1, 7, 3], "descending probability");
        let e = |l: f64| l.exp();
        let z = e(3.0) + e(2.9) + e(2.5);
        let want = [e(3.0) / z, e(2.9) / z, e(2.5) / z];
        for (g, w) in r.weights.iter().zip(want) {
            assert!((f64::from(*g) - w).abs() < 1e-6, "{g} vs {w}");
        }
        let sum: f32 = r.weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "weights sum to 1: {sum}");
    }

    #[test]
    fn router_ties_go_to_the_lowest_expert_id() {
        let r = route(&[0.5; 8], 1, 8, 3).unwrap();
        assert_eq!(r.ids, vec![0, 1, 2]);
        assert!(r.weights.iter().all(|w| (w - 1.0 / 3.0).abs() < 1e-6));
        // A tie AT the boundary keeps the lower id.
        let r = route(&[1.0, 0.0, 2.0, 1.0], 1, 4, 2).unwrap();
        assert_eq!(r.ids, vec![2, 0]);
    }

    #[test]
    fn router_is_stable_for_huge_logits_and_many_tokens() {
        let mut logits = vec![-1000.0f32; 3 * 16];
        logits[5] = 1000.0; // token 0
        logits[16 + 9] = 999.0; // token 1
        logits[16 + 3] = 998.0;
        logits[32 + 15] = 30.0; // token 2
        let r = route(&logits, 3, 16, 2).unwrap();
        assert_eq!(r.ids[0], 5);
        assert_eq!(&r.ids[2..4], &[9, 3]);
        assert_eq!(r.ids[4], 15);
        for t in 0..3 {
            let w = &r.weights[t * 2..t * 2 + 2];
            assert!(w.iter().all(|v| v.is_finite()), "finite: {w:?}");
            assert!((w[0] + w[1] - 1.0).abs() < 1e-6, "sum to 1: {w:?}");
        }
        let e = 1f64.exp();
        assert!((f64::from(r.weights[2]) - e / (e + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn router_refuses_non_finite_logits_and_bad_k() {
        let err = route(&[0.0, f32::NAN, 1.0, 2.0], 2, 2, 1).unwrap_err();
        assert!(err.contains("token 0 expert 1"), "{err}");
        assert!(route(&[0.0; 4], 1, 4, 0).is_err());
        assert!(route(&[0.0; 4], 1, 4, 5).is_err());
        assert!(route(&[0.0; 5], 1, 4, 2).is_err());
    }

    #[test]
    fn a_vanishing_weight_sum_is_clamped_like_llama_cpp() {
        let mut w = [1e-6f32, 2e-6];
        renormalize(&mut w);
        assert!((w[0] - 1e-6 / WEIGHT_SUM_FLOOR).abs() < 1e-9);
        let mut w = [0.25f32, 0.25];
        renormalize(&mut w);
        assert_eq!(w, [0.5, 0.5]);
    }
}
