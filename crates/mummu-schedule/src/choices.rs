//! **The multiple-choice residency knapsack: device x precision x KV bits,
//! per item, under one VRAM budget (SPEC P2.4/P2.5) — with the `lm_head` as a
//! first-class item (SPEC P4.1).**
//!
//! Each *item* (a layer, the `lm_head`, a KV pool)
//! offers several **options** — (GPU @ Q4), (GPU @ F16), (host), (GPU with
//! f16 KV), … — each with its own VRAM bytes and per-token cost, and the
//! plan picks exactly one option per item to minimize total cost under the
//! byte budget.
//!
//! Solved exactly by DP over the budget discretized to a granularity `G`
//! (1 MiB in practice): `F[i][b] = min over options o of item i:
//! cost(o) + F[i+1][b - bytes(o)]`, with bytes rounded UP to `G` so the
//! discretized plan never overspends the true budget. Complexity
//! `O(items x options x budget/G)` — a 64-layer model on a 16 GiB card at
//! 1 MiB is ~3M adds, microseconds at plan time.
//!
//! The head-admission calculus is the special case worth naming
//! ([`admit_head`]): the head's density (ms saved per byte) is compared
//! against the *marginal* layers it would displace — the exact arithmetic
//! that today's measured numbers put at "68 ms / 0.7 GiB ≈ 97 ms/GiB vs a
//! host layer's ~22 ms/GiB, so the head outranks ~4 layers the moment the
//! bytes exist" — so the decision is a computation, not a rule of thumb.
//!
//! **What the budget has to leave free.** [`MemModel`] prices the memory a
//! prompt chunk needs while it runs, so a caller subtracts the real peak from
//! the budget before planning instead of a guessed share.
//!
//! **Items in a row.** [`place_chain`] adds what a change of device between
//! neighbours costs, for layers that feed each other.
//!
//! **What this does not model.** Costs add up as if items ran one after
//! another. When devices work at the same time the true cost is nearer the
//! slowest device's, so treat the plan as a candidate to time, not a verdict.

use mummu_num::{f64_from_u64, f64_from_usize};

/// Peak activation memory model `M(c) = a0 + a1*c + a2*c^2`, coefficients
/// in bytes (per token, per token squared).
///
/// All coefficients must be nonnegative and finite — the peak of a real
/// kernel does not shrink as its input grows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemModel {
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
}

impl MemModel {
    /// `M(c)` in bytes.
    #[must_use]
    pub fn peak_bytes(&self, c: usize) -> f64 {
        let c = f64_from_usize(c);
        (self.a2 * c).mul_add(c, self.a1.mul_add(c, self.a0))
    }
}

/// The `SwiGLU` three-live-buffer peak per prefill token: gate, up, and
/// their elementwise product, each `intermediate` f32 lanes wide.
///
/// This is the `a1` coefficient of the [`MemModel`] a caller builds from its
/// model's intermediate size: 3 * 17408 * 4 bytes for a 27B, about 855 MB
/// for a 4096-token prompt read in one piece.
#[must_use]
pub const fn activation_peak_per_token_bytes(intermediate: usize) -> u64 {
    3 * intermediate as u64 * 4
}

/// One way an item can be realized: `bytes` of the shared budget (0 for a
/// host-resident option), `cost_ms` per token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub bytes: u64,
    pub cost_ms: f64,
}

/// One placeable item and its options. Every item must offer at least one
/// zero-byte option (typically "host") so the DP is always feasible.
#[derive(Debug, Clone)]
pub struct Item {
    /// A short label carried through for the audit trail ("layer 17",
    /// "`lm_head`", "kv@4096").
    pub name: String,
    pub options: Vec<Choice>,
}

/// The chosen plan: one option index per item, and the totals to audit it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoicePlan {
    /// `chosen[i]` indexes `items[i].options`.
    pub chosen: Vec<usize>,
    pub cost_ms: f64,
    pub bytes: u64,
}

/// Exact multiple-choice knapsack over budget granules of `granularity`
/// bytes.
///
/// Bytes of every option are rounded UP to the granule, so the
/// returned plan's true byte total is `<= budget` whenever its granule
/// total is — the discretization can only *waste* budget, never overdraw
/// it. Cost ties keep the lower option index.
///
/// # Panics
/// If any item has no feasible zero-or-affordable option (every item needs
/// a fallback — typically host at 0 bytes), if `granularity == 0`, or if a
/// cost is not finite.
#[must_use]
pub fn place_choices(items: &[Item], budget: u64, granularity: u64) -> ChoicePlan {
    assert!(granularity > 0, "place_choices: zero granularity");
    let granules = usize::try_from(budget / granularity).expect("budget fits usize") + 1;
    let n = items.len();
    for it in items {
        assert!(!it.options.is_empty(), "item {} has no options", it.name);
        for o in &it.options {
            assert!(
                o.cost_ms.is_finite(),
                "item {}: non-finite cost {}",
                it.name,
                o.cost_ms
            );
        }
    }
    // Option bytes in granules, rounded up.
    let gran_of = |bytes: u64| -> usize {
        usize::try_from(bytes.div_ceil(granularity)).expect("option bytes fit usize")
    };

    // F[i][b] = best cost for items i.. with b granules available.
    // Iterate backward so chosen[] reconstructs forward.
    let mut next = vec![0.0f64; granules];
    let mut pick: Vec<Vec<u16>> = vec![vec![0; granules]; n];
    for i in (0..n).rev() {
        let mut cur = vec![f64::INFINITY; granules];
        for b in 0..granules {
            for (oi, o) in items[i].options.iter().enumerate() {
                let g = gran_of(o.bytes);
                if g <= b {
                    let c = o.cost_ms + next[b - g];
                    if c < cur[b] {
                        cur[b] = c;
                        pick[i][b] = u16::try_from(oi).expect("option index fits u16");
                    }
                }
            }
        }
        assert!(
            cur[granules - 1].is_finite(),
            "item {} has no option affordable even with the full budget — \
             every item needs a zero-byte fallback",
            items[i].name
        );
        next = cur;
    }

    // Reconstruct.
    let mut chosen = Vec::with_capacity(n);
    let mut b = granules - 1;
    let mut cost = 0.0f64;
    let mut bytes = 0u64;
    for (i, item) in items.iter().enumerate() {
        let oi = usize::from(pick[i][b]);
        let o = item.options[oi];
        chosen.push(oi);
        cost += o.cost_ms;
        bytes += o.bytes;
        b -= gran_of(o.bytes);
    }
    debug_assert!(bytes <= budget, "granule rounding must not overdraw");
    ChoicePlan {
        chosen,
        cost_ms: cost,
        bytes,
    }
}

/// The grain to solve `options` (the byte sizes on offer) under `budget` at:
/// their greatest common divisor when that is coarse enough for `most`
/// granules (nothing is rounded, so what fits exactly is found), else the
/// budget over `most`.
#[must_use]
pub fn granule(options: impl IntoIterator<Item = u64>, budget: u64, most: u64) -> u64 {
    let gcd = options.into_iter().fold(0u64, |mut a, mut b| {
        while b > 0 {
            (a, b) = (b, a % b);
        }
        a
    });
    let coarse = budget.div_ceil(most.max(1)).max(1);
    if gcd >= coarse { gcd } else { coarse }
}

/// One option of a [`ChainItem`]: a [`Choice`] and the side the item then
/// runs on (the value entering it has to be there).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sided {
    pub choice: Choice,
    /// `true`: on the budgeted device; `false`: on the host.
    pub on_card: bool,
}

/// One item of a chain: items run in order, each on its predecessor's output.
#[derive(Debug, Clone)]
pub struct ChainItem {
    pub name: String,
    pub options: Vec<Sided>,
    /// What a change of side from the previous item costs, in ms: the
    /// value crosses the bus. Per item, not per chain, so several chains
    /// (tenants) can share one budget in one solve: a tenant's first item
    /// carries 0 — nothing crosses into it from the tenant before — and
    /// tenants whose tokens are worth more carry more.
    pub switch_ms: f64,
}

/// [`place_choices`] for items that feed each other: a change of side
/// between neighbours costs the later item's [`ChainItem::switch_ms`] (the
/// value crosses the bus). The ends
/// are free: a caller whose chain starts or ends on the host adds an item
/// that can only be there.
///
/// Exact over the granule grid, like [`place_choices`] (ties keep the lower
/// option index of the earliest item):
/// `F[i][b][s] = min over options o of item i: cost(o) + switch(s, side(o))
/// + F[i+1][b - bytes(o)][side(o)]`, twice the work of the plain problem.
///
/// Sizes are rounded down to the grid first: that problem is a relaxation, so
/// when its answer truly fits `budget` no better one exists, and items that
/// fill the budget to the byte are found on any grid. Else they are rounded
/// up, which can waste a granule an item but never overdraws.
///
/// # Panics
/// As [`place_choices`]: no granularity, an item without an affordable
/// option, or a cost that is not finite.
#[must_use]
pub fn place_chain(items: &[ChainItem], budget: u64, granularity: u64) -> ChoicePlan {
    let relaxed = chain_on_grid(items, budget, granularity, |b| b / granularity);
    if relaxed.bytes <= budget {
        return relaxed;
    }
    let plan = chain_on_grid(items, budget, granularity, |b| b.div_ceil(granularity));
    debug_assert!(plan.bytes <= budget, "granule rounding must not overdraw");
    plan
}

fn chain_on_grid(items: &[ChainItem], budget: u64, granularity: u64, granules_of: impl Fn(u64) -> u64) -> ChoicePlan {
    assert!(granularity > 0, "place_chain: zero granularity");
    let granules = usize::try_from(budget / granularity).expect("budget fits usize") + 1;
    let gran_of = |bytes: u64| usize::try_from(granules_of(bytes)).expect("option bytes fit usize");
    // Per side the value arrives on.
    let mut next = [vec![0.0f64; granules], vec![0.0f64; granules]];
    let mut pick: Vec<[Vec<u16>; 2]> = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate().rev() {
        let mut cur = [vec![f64::INFINITY; granules], vec![f64::INFINITY; granules]];
        let mut at = [vec![0u16; granules], vec![0u16; granules]];
        for (oi, o) in it.options.iter().enumerate() {
            assert!(o.choice.cost_ms.is_finite(), "item {}: non-finite cost {}", it.name, o.choice.cost_ms);
            let g = gran_of(o.choice.bytes);
            let oi = u16::try_from(oi).expect("option index fits u16");
            let side = usize::from(o.on_card);
            for from in 0..2 {
                assert!(it.switch_ms.is_finite() && it.switch_ms >= 0.0, "item {}: switch cost", it.name);
                let fixed = o.choice.cost_ms + if i == 0 || from == side { 0.0 } else { it.switch_ms };
                for b in g..granules {
                    let c = fixed + next[side][b - g];
                    // The same costs added in another order are a tie.
                    if c < cur[from][b] - c.abs() * 1e-12 {
                        cur[from][b] = c;
                        at[from][b] = oi;
                    }
                }
            }
        }
        assert!(
            cur[0][granules - 1].is_finite(),
            "item {} has no option affordable even with the full budget — every item needs a zero-byte fallback",
            it.name
        );
        next = cur;
        pick.push(at);
    }
    pick.reverse();
    let (mut b, mut side) = (granules - 1, 0usize);
    let mut plan = ChoicePlan { chosen: Vec::with_capacity(items.len()), cost_ms: next[0][granules - 1], bytes: 0 };
    for (it, at) in items.iter().zip(&pick) {
        let oi = usize::from(at[side][b]);
        let o = it.options[oi];
        plan.chosen.push(oi);
        plan.bytes += o.choice.bytes;
        b -= gran_of(o.choice.bytes);
        side = usize::from(o.on_card);
    }
    plan
}

/// The head-admission calculus (SPEC P4.1): with `budget_free` bytes newly
/// available, is pinning the head worth more than spending the same bytes
/// on more layers?
///
/// `head_saving_ms` = host head cost minus GPU head cost; `head_bytes` its
/// VRAM price. `layer_savings` are the per-layer `(saving_ms, bytes)` of
/// the layers NOT yet resident, best-first order not required. The answer
/// compares the head against the best same-byte bundle of layers —
/// exactly `sum of displaced layer savings < head saving` from the spec,
/// with the bundle chosen greedily by density (optimal here because
/// layers are near-uniform in size; the exact DP above is the arbiter
/// when they are not).
#[must_use]
pub fn admit_head(
    head_saving_ms: f64,
    head_bytes: u64,
    layer_savings: &[(f64, u64)],
    budget_free: u64,
) -> bool {
    if head_bytes > budget_free {
        return false;
    }
    // Best layer bundle in the SAME bytes the head would take, by density.
    let mut layers: Vec<(f64, u64)> = layer_savings
        .iter()
        .copied()
        .filter(|&(s, b)| s > 0.0 && b > 0)
        .collect();
    layers.sort_by(|a, b| {
        let da = a.0 / f64_from_u64(a.1);
        let db = b.0 / f64_from_u64(b.1);
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut bundle = 0.0f64;
    let mut used = 0u64;
    for (s, b) in layers {
        if used + b <= head_bytes {
            bundle += s;
            used += b;
        }
    }
    head_saving_ms > bundle
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(name: &str, options: &[(u64, f64)]) -> Item {
        Item {
            name: name.into(),
            options: options
                .iter()
                .map(|&(bytes, cost_ms)| Choice { bytes, cost_ms })
                .collect(),
        }
    }

    /// Exhaustive check over every option product on small instances.
    #[test]
    fn dp_matches_brute_force() {
        // Deterministic pseudo-random instances (self-contained PCG).
        let mut state = 0x853c_49e6_748f_ea9bu64;
        let mut next = move || {
            let old = state;
            state = old
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u64::from((old >> 33) as u32)
        };
        for trial in 0..40 {
            let n = 1 + (next() % 5) as usize;
            let items: Vec<Item> = (0..n)
                .map(|i| {
                    let opts = 1 + (next() % 3) as usize;
                    let mut options: Vec<(u64, f64)> = (0..opts)
                        .map(|_| ((next() % 8) * 10, f64_from_u64(next() % 100) / 7.0))
                        .collect();
                    options.push((0, f64_from_u64(next() % 200) / 7.0)); // host fallback
                    item(&format!("i{i}"), &options)
                })
                .collect();
            let budget = next() % 200;
            let granularity = 10;
            let got = place_choices(&items, budget, granularity);

            // Brute force over all products.
            let mut best = f64::INFINITY;
            let mut idx = vec![0usize; n];
            loop {
                let bytes: u64 = idx
                    .iter()
                    .enumerate()
                    .map(|(i, &o)| items[i].options[o].bytes.div_ceil(granularity) * granularity)
                    .sum();
                if bytes <= budget / granularity * granularity + (budget % granularity) {
                    // Same discretization as the DP: granule totals within
                    // the granule budget.
                    let gran: u64 = idx
                        .iter()
                        .enumerate()
                        .map(|(i, &o)| items[i].options[o].bytes.div_ceil(granularity))
                        .sum();
                    if gran <= budget / granularity {
                        let cost: f64 = idx
                            .iter()
                            .enumerate()
                            .map(|(i, &o)| items[i].options[o].cost_ms)
                            .sum();
                        best = best.min(cost);
                    }
                }
                // Odometer.
                let mut place = 0;
                loop {
                    if place == n {
                        break;
                    }
                    idx[place] += 1;
                    if idx[place] < items[place].options.len() {
                        break;
                    }
                    idx[place] = 0;
                    place += 1;
                }
                if place == n {
                    break;
                }
            }
            assert!(
                (got.cost_ms - best).abs() < 1e-9,
                "trial {trial}: dp {} vs brute {best}",
                got.cost_ms
            );
            assert!(got.bytes <= budget);
        }
    }

    /// A chain option: bytes, cost, side.
    fn chain(options: &[&[(u64, f64, bool)]], switch_ms: f64) -> Vec<ChainItem> {
        options
            .iter()
            .enumerate()
            .map(|(i, os)| ChainItem {
                name: format!("c{i}"),
                switch_ms,
                options: os.iter().map(|&(bytes, cost_ms, on_card)| Sided { choice: Choice { bytes, cost_ms }, on_card }).collect(),
            })
            .collect()
    }

    fn chain_cost(items: &[ChainItem], chosen: &[usize]) -> (u64, f64) {
        let (mut bytes, mut cost, mut side) = (0, 0.0, None);
        for (it, &o) in items.iter().zip(chosen) {
            let o = it.options[o];
            bytes += o.choice.bytes;
            cost += o.choice.cost_ms + if side.is_none_or(|s| s == o.on_card) { 0.0 } else { it.switch_ms };
            side = Some(o.on_card);
        }
        (bytes, cost)
    }

    /// Exhaustive check of the chain solver, crossings included.
    #[test]
    fn chain_matches_brute_force() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            state >> 40
        };
        for trial in 0..60 {
            let n = 1 + (next() % 6) as usize;
            let opts: Vec<Vec<(u64, f64, bool)>> = (0..n)
                .map(|_| {
                    let mut v = vec![(0, f64_from_u64(next() % 100) / 7.0, false)];
                    v.extend((0..1 + next() % 2).map(|_| ((next() % 6) * 10, f64_from_u64(next() % 60) / 7.0, true)));
                    v
                })
                .collect();
            let (budget, switch) = ((next() % 15) * 10, f64_from_u64(next() % 30) / 7.0);
            let mut items = chain(&opts.iter().map(Vec::as_slice).collect::<Vec<_>>(), switch);
            // A tenant boundary mid-chain: nothing crosses into that item,
            // whatever side its predecessor took.
            if items.len() > 2 {
                items[2].switch_ms = 0.0;
            }
            let got = place_chain(&items, budget, 10);
            let (bytes, cost) = chain_cost(&items, &got.chosen);
            assert!(bytes <= budget && bytes == got.bytes);
            assert!((cost - got.cost_ms).abs() < 1e-9, "trial {trial}: {cost} vs {}", got.cost_ms);
            let mut best = f64::INFINITY;
            let all: usize = items.iter().map(|i| i.options.len()).product();
            for mut c in 0..all {
                let pick: Vec<usize> = items
                    .iter()
                    .map(|i| {
                        let o = c % i.options.len();
                        c /= i.options.len();
                        o
                    })
                    .collect();
                let (b, t) = chain_cost(&items, &pick);
                if b <= budget {
                    best = best.min(t);
                }
            }
            assert!((got.cost_ms - best).abs() < 1e-9, "trial {trial}: dp {} vs brute {best}", got.cost_ms);
        }
    }

    /// What the plain solver cannot see: with dear crossings the items on
    /// the card are one run, not the cheapest scattered ones.
    #[test]
    fn dear_crossings_keep_the_card_items_together() {
        let on = |ms: f64| vec![(0u64, 5.0, false), (10, ms, true)];
        let os = [on(1.0), on(1.2), on(1.0), on(1.2), on(1.0), on(1.2)];
        let free = chain(&os.iter().map(Vec::as_slice).collect::<Vec<_>>(), 0.0);
        assert_eq!(place_chain(&free, 30, 10).chosen, [1, 0, 1, 0, 1, 0]);
        let items = chain(&os.iter().map(Vec::as_slice).collect::<Vec<_>>(), 1.0);
        // Three that fill the budget to the byte, off the grid.
        assert_eq!(place_chain(&items, 30, 4).chosen.iter().sum::<usize>(), 3);
        assert_eq!((granule([30, 0, 20], 100, 50), granule([31, 20], 100, 50)), (10, 2));
        let plan = place_chain(&items, 30, 10);
        let first = plan.chosen.iter().position(|&c| c == 1).unwrap();
        assert_eq!(plan.chosen.iter().sum::<usize>(), 3);
        assert!(plan.chosen[first..first + 3].iter().all(|&c| c == 1), "{:?}", plan.chosen);
    }

    /// The audit fields must describe the chosen plan.
    #[test]
    fn plan_totals_are_consistent() {
        let items = vec![
            item("layer0", &[(100, 1.0), (0, 5.0)]),
            item("layer1", &[(100, 1.0), (0, 5.0)]),
            item("head", &[(50, 0.5), (0, 4.0)]),
        ];
        let plan = place_choices(&items, 150, 10);
        let cost: f64 = plan
            .chosen
            .iter()
            .enumerate()
            .map(|(i, &o)| items[i].options[o].cost_ms)
            .sum();
        let bytes: u64 = plan
            .chosen
            .iter()
            .enumerate()
            .map(|(i, &o)| items[i].options[o].bytes)
            .sum();
        assert!((plan.cost_ms - cost).abs() < 1e-12);
        assert_eq!(plan.bytes, bytes);
        assert!(plan.bytes <= 150);
        // 150 bytes cannot hold both layers (200), so the frontier is one
        // layer + the head (1 + 5 + 0.5 = 6.5) vs one layer + host head
        // (1 + 5 + 4 = 10) vs head only (5 + 5 + 0.5 = 10.5): 6.5 wins.
        assert!((plan.cost_ms - 6.5).abs() < 1e-9);
    }

    /// The spec's own numbers: head 68 ms at 0.7 GiB (~97 ms/GiB) against
    /// host layers at ~26 ms per ~1.2 GiB (~22 ms/GiB). In 0.7 GiB the
    /// best displaced bundle is ZERO whole layers (each needs 1.2 GiB), so
    /// the head is admitted the moment the bytes exist.
    #[test]
    fn head_admission_matches_the_spec_arithmetic() {
        let gib = 1u64 << 30;
        let layers: Vec<(f64, u64)> = (0..4).map(|_| (26.0, gib + gib / 5)).collect();
        assert!(admit_head(68.0, gib * 7 / 10, &layers, gib));
        // No free bytes: not admissible.
        assert!(!admit_head(68.0, gib * 7 / 10, &layers, gib / 2));
        // Against smaller layers that DO fit in the head's bytes, the
        // bundle can win: three 0.2-GiB layers at 26 ms each beat 68 ms.
        let small: Vec<(f64, u64)> = (0..4).map(|_| (26.0, gib / 5)).collect();
        assert!(!admit_head(68.0, gib * 7 / 10, &small, gib));
    }

    /// A model-shaped instance: the DP prefers spending marginal bytes on
    /// the head once layers are dense enough on the card that the next
    /// layer's saving is below the head's.
    #[test]
    fn dp_admits_the_head_before_the_marginal_layer() {
        let mib = 1u64 << 20;
        let mut items: Vec<Item> = (0..4)
            .map(|i| {
                item(
                    &format!("layer{i}"),
                    &[(1200 * mib, 2.0), (0, 28.0)], // GPU saves 26 ms
                )
            })
            .collect();
        items.push(item("head", &[(700 * mib, 1.0), (0, 69.0)])); // saves 68 ms
        // Budget fits three layers OR two layers + the head (+ slack).
        let plan = place_choices(&items, 3700 * mib, mib);
        let head_choice = plan.chosen[4];
        assert_eq!(head_choice, 0, "the head must be admitted: {plan:?}");
        // And exactly two layers fit beside it.
        let gpu_layers = plan.chosen[..4].iter().filter(|&&c| c == 0).count();
        assert_eq!(gpu_layers, 2);
    }

    /// A prompt chunk's peak is what the plan's budget must leave free.
    #[test]
    fn the_chunk_peak_follows_the_model() {
        assert_eq!(activation_peak_per_token_bytes(17408), 3 * 17408 * 4);
        assert_eq!(activation_peak_per_token_bytes(0), 0);
        let mem = MemModel { a0: 100.0, a1: f64_from_u64(activation_peak_per_token_bytes(8)), a2: 2.0 };
        assert!((mem.peak_bytes(0) - 100.0).abs() < 1e-9);
        assert!((mem.peak_bytes(10) - (100.0 + 960.0 + 200.0)).abs() < 1e-9);
    }
}
