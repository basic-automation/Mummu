//! Top-k expert routing shared by every routed row of the expert pool:
//! softmax over the router logits, the `k` most probable experts, weights
//! renormalized over those `k` (llama.cpp `norm_w`), as per-expert
//! `(row, weight)` member lists. Model-independent.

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
/// [`route`] then [`members`]: the graph's routing function.
///
/// # Errors
/// As [`route`] / [`members`].
pub fn route_members(logits: &[f32], n: usize, n_experts: usize, k: usize) -> Result<Vec<Vec<(usize, f32)>>, String> {
    route(logits, n, n_experts, k).and_then(|r| members(&r, n_experts))
}

/// `routing` as the pool's per-expert `(row, weight)` lists.
///
/// # Errors
/// A routed id out of range.
pub fn members(routing: &Routing, n_experts: usize) -> Result<Vec<Vec<(usize, f32)>>, String> {
    let mut m: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    for t in 0..routing.n {
        for s in 0..routing.k {
            let e = routing.ids[t * routing.k + s] as usize;
            if e >= n_experts {
                return Err(format!("routed expert {e} out of range ({n_experts})"));
            }
            m[e].push((t, routing.weights[t * routing.k + s]));
        }
    }
    Ok(m)
}
