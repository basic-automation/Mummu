//! **Joint placement: which device every layer runs on, and at what
//! precision each of its weights is stored there — re-solved whenever the
//! inputs move.**
//!
//! [`crate::plan`] answers half of this (the precision of every tensor on
//! ONE device under ONE byte budget), and the serve used to answer the other
//! half with a fixed rule (a GPU prefix sized by a configured budget, the
//! rest on the host at a fixed precision). Both halves are the same
//! decision: a byte spent on the card is a byte that cannot hold another
//! layer, and a layer on the host runs at the host's speed for its level.
//! So they are solved together, over measured inputs, with no configured
//! budget anywhere.
//!
//! # The model
//!
//! Decode is memory-bandwidth bound: a token streams every weight once. So
//! the time a part (a layer's attention or FFN weights) costs on device `d`
//! at level `p` is its bytes times that device's measured seconds-per-byte
//! at that level,
//!
//! ```text
//!   t(part, d, p) = bytes(params, p) · s[d][p]                         (1)
//!   T(x)          = Σ_l Σ_part t(part_l, d_l, p_part) + κ · crossings(x) (2)
//! ```
//!
//! where `κ` is the measured cost of moving the activations between
//! devices once and `crossings` counts adjacent layers on different devices.
//! `s[d][p]` is not bytes/bandwidth from a spec sheet: the serve times a real
//! projection on each device at each level, and the host's rate carries the
//! machine's CPU contention because it is measured under it.
//!
//! Memory on each device is a hard constraint:
//!
//! ```text
//!   Σ_{l on d} ( Σ_part bytes(part_l, p) + state_l ) + fixed_d ≤ C_d     (3)
//! ```
//!
//! `state_l` is the layer's per-generation state (KV at the context being
//! served, or the recurrent state), which lives wherever the layer does;
//! `fixed_d` is the device's working set (activations, allocator residual —
//! measured, see the serve's `placement` module); `C_d` is the capacity the
//! serve derives from the live card (`C = total − guard(ambient)`).
//!
//! Precision enters twice: through (1), where fewer bits read faster, and
//! through quality, `E(x) = Σ sensitivity · rel_error(p) · params / Σ params`
//! (the measured error model of [`crate::rel_error`]). Throughput is the
//! objective and quality the tie-break: a precision upgrade is taken only
//! with capacity that can no longer buy speed, and only while the total time
//! it costs stays within `tolerance · T` — so the card spends its leftover
//! bytes on the tensors whose error costs the most, and the host is never
//! slowed down for accuracy it did not need.
//!
//! # The solver
//!
//! There is none here: every layer is one item of
//! [`mummu_schedule::choices::place_chain`], the planner every placement in
//! Mummu goes through. Its options are each device at each level its parts
//! can take there; bytes are (3), seconds are (1), and `κ` is the chain's
//! switch cost. Precision is part of the option: the solve is repeated with
//! the error term priced in seconds, dearest first, until the time it costs
//! is within the tolerance.
//!
//! # Every resident model in one problem
//!
//! A server holds more than the chat model: an embedder and a reranker
//! beside it, each with layers of its own. [`Problem::tenants`] takes them
//! all, each with a [`Tenant::weight`] from its recent demand — tokens (or
//! requests) per second, relative shares are enough — and they share the
//! one card capacity (3) instead of each taking what the others left.
//! Time (2) is then demand-weighted, `T = Σ_t w_t · T_t`, crossings count
//! only inside a tenant (nothing crosses between two models), and the
//! quality term weights a tenant's error by its demand too: a model nobody
//! is calling keeps its layers on the host at whatever level, and the card
//! goes to the model being served. A tenant with weight 0 is placed only
//! where it costs the others nothing.
//!
//! # Changing a live placement
//!
//! Moving a layer is not free: it is re-read from the pack (so each level
//! keeps its single rounding) at the disk's measured rate. [`replan`]
//! therefore separates two cases:
//!
//! * **Repair** — the current placement violates (3) because ambient grew or
//!   this request needs more state. It must change now; every option other
//!   than what a layer has costs its re-read, so what need not move stays.
//! * **Improve** — the placement is feasible but a better one exists. It is
//!   adopted only if the time it saves over the expected remaining tokens
//!   pays for the bytes it re-reads:
//!
//! ```text
//!   (T(x_now) − T(x*)) · H  >  Σ_{changed parts} bytes · s_disk            (4)
//! ```
//!
//!   which is the hysteresis: a few layers of gain on a quiet server whose
//!   horizon `H` is short do not justify re-reading gigabytes, and the same
//!   gain on a busy one does.

use crate::{Kind, QuantPolicy, rel_error};
use mummu_num::{f64_from_u64, f64_from_usize, trunc_u64};

/// One block of a layer that picks its precision as a unit: the attention
/// projections, or the FFN.
///
/// Norms and other `Fixed` weights are not parts; their bytes go into
/// [`Layer::fixed_bytes`] at the level they always use.
#[derive(Debug, Clone)]
pub struct Part {
    /// Element count — the quality term's weight.
    pub params: usize,
    pub kind: Kind,
    /// The levels the pack stores for every tensor of this part, with the
    /// part's bytes in the pack at each — what a move re-reads, and what a
    /// device's measured rate is per. What it OCCUPIES once loaded is a
    /// property of the device ([`Device::resident`]).
    pub levels: Vec<(QuantPolicy, u64)>,
    /// The level at which this part reproduces its SOURCE exactly, if any:
    /// a ternary checkpoint (Bonsai's `PQ2_0`, every weight a per-128 scale
    /// times −1/0/+1) stored natively at [`QuantPolicy::Q2`] with its scales
    /// along the input axis. That level costs no error at all — so it is
    /// exempt from [`Problem::floor`], which guards against the generic Q2
    /// quality cliff, and its error term is zero rather than
    /// [`rel_error`]'s measured re-quantization loss.
    pub exact: Option<QuantPolicy>,
}

impl Part {
    fn bytes(&self, p: QuantPolicy) -> Option<u64> {
        self.levels.iter().find(|(q, _)| *q == p).map(|&(_, b)| b)
    }

    /// The relative error this part carries at `p`: zero at its exact
    /// level, the ladder's measured cost everywhere else.
    #[must_use]
    pub fn error(&self, p: QuantPolicy) -> f64 {
        if self.exact == Some(p) {
            0.0
        } else {
            rel_error(p)
        }
    }

    /// May this part take `p` under `floor`? Its exact level always may.
    fn allows(&self, p: QuantPolicy, floor: QuantPolicy) -> bool {
        self.exact == Some(p) || level_ok(p, floor)
    }
}

/// One layer of the stack.
#[derive(Debug, Clone)]
pub struct Layer {
    pub parts: Vec<Part>,
    /// Weights that never change precision (norms, conv kernels, small
    /// projections): their bytes wherever the layer lives.
    pub fixed_bytes: u64,
    /// Per-generation state at the context being served (KV for an
    /// attention layer, the recurrent state for a linear-attention one).
    pub state_bytes: u64,
}

/// A device weights can live on.
#[derive(Debug, Clone)]
pub struct Device {
    /// Bytes this placement may occupy there — layers, their state and
    /// [`Self::fixed`]. Derived from the live device by the caller.
    pub capacity: u64,
    /// The device's working set, charged once it hosts any layer.
    pub fixed: u64,
    /// Measured seconds per pack byte at each level this device can
    /// execute. A level absent here is one the device cannot run.
    pub rate: Vec<(QuantPolicy, f64)>,
    /// Bytes resident per pack byte at each level (absent = 1.0). Not
    /// cosmetic: the host keeps a Q4 weight as an i8 slab (2x the pack's
    /// nibbles), and the host and wgpu widen an f16 blob to
    /// f32 — so the same level costs different memory on different devices.
    pub resident: Vec<(QuantPolicy, f64)>,
}

impl Device {
    fn rate_of(&self, p: QuantPolicy) -> Option<f64> {
        self.rate.iter().find(|(q, _)| *q == p).map(|&(_, s)| s)
    }

    fn resident_of(&self, p: QuantPolicy) -> f64 {
        self.resident
            .iter()
            .find(|(q, _)| *q == p)
            .map_or(1.0, |&(_, m)| m)
    }

    fn occupies(&self, part: &Part, p: QuantPolicy) -> u64 {
        trunc_u64((f64_from_u64(part_bytes(part, p)) * self.resident_of(p)).ceil())
    }
}

/// One resident model: its layers, and what its time is worth.
#[derive(Debug, Clone)]
pub struct Tenant {
    pub layers: Vec<Layer>,
    /// Recent demand, relative: tokens (or requests) per second beside the
    /// other tenants'. The objective is `Σ weight · seconds`, so doubling
    /// every weight changes nothing and a weight of 0 keeps the tenant off
    /// the card unless the room would otherwise sit empty.
    pub weight: f64,
}

/// Everything the solver reads.
#[derive(Debug, Clone)]
pub struct Problem {
    /// Every resident model, sharing [`Self::devices`]' capacities.
    pub tenants: Vec<Tenant>,
    /// Device 0 is the fallback: every layer can live there, and a layer
    /// that fits nowhere else stays there. On this server it is the host.
    pub devices: Vec<Device>,
    /// Seconds one activation crossing between devices costs per token.
    pub crossing_s: f64,
    /// Seconds per byte re-read from the pack when a part changes.
    pub disk_s_per_byte: f64,
    /// Tokens the current placement is expected to serve — what a time
    /// saving per token is multiplied by in (4).
    pub horizon_tokens: f64,
    /// Fraction of total time precision upgrades may cost.
    pub tolerance: f64,
    /// The lowest level any part may take (Q4 on this server: Q2 is a
    /// quality cliff, and spilling to the host is the better relief).
    pub floor: QuantPolicy,
}

/// Where a layer is and what precision each of its parts is at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub device: usize,
    /// Parallel to [`Layer::parts`].
    pub levels: Vec<QuantPolicy>,
}

/// A full placement: per tenant, parallel to [`Tenant::layers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    pub tenants: Vec<Vec<Choice>>,
}

/// What [`solve`] / [`replan`] decided.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub assignment: Assignment,
    /// Predicted demand-weighted seconds per token, (2).
    pub time_s: f64,
    /// Bytes charged against each device, (3).
    pub used: Vec<u64>,
    /// False when even the fallback device is over its capacity: the caller
    /// is out of memory everywhere and must say so rather than place.
    pub feasible: bool,
}

const fn level_ok(p: QuantPolicy, floor: QuantPolicy) -> bool {
    p.bits() >= floor.bits()
}

fn part_time(part: &Part, dev: &Device, p: QuantPolicy) -> Option<f64> {
    Some(f64_from_u64(part.bytes(p)?) * dev.rate_of(p)?)
}

fn part_bytes(part: &Part, p: QuantPolicy) -> u64 {
    part.bytes(p).unwrap_or(u64::MAX / 1024)
}

#[cfg(test)]
/// The level at which `part` runs fastest on `dev`, among the stored levels
/// the device can execute at or above the floor; ties go to the more
/// precise level (same time, less error).
fn fastest(part: &Part, dev: &Device, floor: QuantPolicy) -> Option<QuantPolicy> {
    part.levels
        .iter()
        .map(|&(p, _)| p)
        .filter(|&p| part.allows(p, floor))
        .filter_map(|p| part_time(part, dev, p).map(|t| (p, t)))
        .min_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.0.bits().cmp(&a.0.bits()))
        })
        .map(|(p, _)| p)
}

#[cfg(test)]
/// The layer at its fastest levels on `dev`, if every part can run there.
fn fastest_choice(
    layer: &Layer,
    device: usize,
    dev: &Device,
    floor: QuantPolicy,
) -> Option<Choice> {
    let levels = layer
        .parts
        .iter()
        .map(|p| fastest(p, dev, floor))
        .collect::<Option<Vec<_>>>()?;
    Some(Choice { device, levels })
}

/// Every level combination `layer` can take on `dev`: each part at a level
/// the pack stores, the device runs, and the floor allows. A layer has at
/// most a few parts and a pack a few levels, so this stays small (<= 16 on
/// qwen35).
fn choices(layer: &Layer, device: usize, dev: &Device, floor: QuantPolicy) -> Vec<Choice> {
    let per_part: Vec<Vec<QuantPolicy>> = layer
        .parts
        .iter()
        .map(|p| {
            p.levels
                .iter()
                .map(|&(q, _)| q)
                .filter(|&q| p.allows(q, floor) && dev.rate_of(q).is_some())
                .collect()
        })
        .collect();
    if per_part.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    let mut out = vec![Vec::new()];
    for levels in &per_part {
        out = out
            .into_iter()
            .flat_map(|prefix: Vec<QuantPolicy>| {
                levels.iter().map(move |&q| {
                    let mut v = prefix.clone();
                    v.push(q);
                    v
                })
            })
            .collect();
    }
    out.into_iter()
        .map(|levels| Choice { device, levels })
        .collect()
}

fn layer_bytes(pb: &Problem, layer: &Layer, c: &Choice) -> u64 {
    let dev = &pb.devices[c.device];
    layer
        .parts
        .iter()
        .zip(&c.levels)
        .map(|(p, &q)| dev.occupies(p, q))
        .sum::<u64>()
        + layer.fixed_bytes
        + layer.state_bytes
}

fn layer_time(pb: &Problem, layer: &Layer, c: &Choice) -> f64 {
    let dev = &pb.devices[c.device];
    layer
        .parts
        .iter()
        .zip(&c.levels)
        .map(|(p, &q)| part_time(p, dev, q).unwrap_or(f64::INFINITY))
        .sum()
}

/// Every (tenant, layer, choice) of a placement, in order.
fn placed<'a>(pb: &'a Problem, a: &'a Assignment) -> impl Iterator<Item = (&'a Tenant, &'a Layer, &'a Choice)> {
    pb.tenants.iter().zip(&a.tenants).flat_map(|(t, cs)| t.layers.iter().zip(cs).map(move |(l, c)| (t, l, c)))
}

/// Predicted demand-weighted seconds per token, (2): each tenant's time
/// and its own crossings, times its weight.
#[must_use]
pub fn time_of(pb: &Problem, a: &Assignment) -> f64 {
    pb.tenants
        .iter()
        .zip(&a.tenants)
        .map(|(t, cs)| {
            let compute: f64 = t.layers.iter().zip(cs).map(|(l, c)| layer_time(pb, l, c)).sum();
            t.weight.max(0.0) * pb.crossing_s.mul_add(f64_from_usize(crossings(cs)), compute)
        })
        .sum()
}

fn crossings(cs: &[Choice]) -> usize {
    cs.windows(2).filter(|w| w[0].device != w[1].device).count()
}

/// Bytes charged against each device, (3).
#[must_use]
pub fn used_of(pb: &Problem, a: &Assignment) -> Vec<u64> {
    let mut used = vec![0u64; pb.devices.len()];
    let mut hosts = vec![false; pb.devices.len()];
    for (_, l, c) in placed(pb, a) {
        used[c.device] += layer_bytes(pb, l, c);
        hosts[c.device] = true;
    }
    for (d, dev) in pb.devices.iter().enumerate() {
        if hosts[d] {
            used[d] += dev.fixed;
        }
    }
    used
}

fn over(pb: &Problem, used: &[u64]) -> Option<usize> {
    // Accelerators first: the fallback being over is not something a move
    // can fix, and it must not mask a card that is.
    (1..pb.devices.len())
        .chain(std::iter::once(0))
        .find(|&d| used[d] > pb.devices[d].capacity)
}

fn outcome(pb: &Problem, assignment: Assignment) -> Outcome {
    let used = used_of(pb, &assignment);
    let feasible = over(pb, &used).is_none();
    Outcome {
        time_s: time_of(pb, &assignment),
        used,
        assignment,
        feasible,
    }
}

/// Mean sensitivity-weighted error, the quality term.
#[must_use]
pub fn error_of(pb: &Problem, a: &Assignment) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for (t, l, c) in placed(pb, a) {
        for (p, &q) in l.parts.iter().zip(&c.levels) {
            let w = t.weight.max(0.0) * sensitivity(p.kind) * f64_from_usize(p.params);
            num = w.mul_add(p.error(q), num);
            den += w;
        }
    }
    if den == 0.0 { 0.0 } else { num / den }
}

const fn sensitivity(kind: Kind) -> f64 {
    match kind {
        Kind::Attention => 2.0,
        Kind::Ffn | Kind::Fixed => 1.0,
    }
}


/// Granules a solve is done at: a 64-layer model stays in milliseconds.
const GRANULES: u64 = 4096;

/// Prices of the whole error, as multiples of the fastest plan's time,
/// dearest first: the first whose plan stays within the tolerance is taken.
const ERROR_PRICES: [f64; 9] = [256.0, 64.0, 16.0, 4.0, 1.0, 0.5, 0.25, 0.125, 0.0625];

/// The best placement for `pb`: the fastest that fits, then the most precise
/// one that is at most `tolerance` slower (module docs).
#[must_use]
pub fn solve(pb: &Problem) -> Outcome {
    solve_from(pb, None)
}

/// [`solve`], charging every change from `current` its re-read over the
/// horizon.
fn solve_from(pb: &Problem, current: Option<&Assignment>) -> Outcome {
    let options: Vec<Vec<Vec<Choice>>> = pb
        .tenants
        .iter()
        .map(|t| {
            t.layers
                .iter()
                .map(|l| {
                    // The card's first: among equals it takes the first layers, so
                    // the split is one crossing.
                    (0..pb.devices.len().min(2)).rev().flat_map(|d| choices(l, d, &pb.devices[d], pb.floor)).collect()
                })
                .collect()
        })
        .collect();
    if options.iter().flatten().any(|o: &Vec<Choice>| o.iter().all(|c| c.device != 0)) {
        // A part the fallback cannot run at any stored level: nothing sane
        // can be placed, and the caller must say so.
        let tenants = pb
            .tenants
            .iter()
            .map(|t| t.layers.iter().map(|l| Choice { device: 0, levels: l.parts.iter().map(|p| p.levels[0].0).collect() }).collect())
            .collect();
        return Outcome { feasible: false, ..outcome(pb, Assignment { tenants }) };
    }
    let fastest = chain(pb, &options, current, 0.0);
    let within = fastest.time_s * (1.0 + pb.tolerance.max(0.0));
    if pb.tolerance <= 0.0 {
        return fastest;
    }
    ERROR_PRICES
        .iter()
        .map(|x| chain(pb, &options, current, x * fastest.time_s))
        .find(|o| o.time_s <= within)
        .unwrap_or(fastest)
}

/// One solve: `error_s` is what the whole of [`error_of`] costs in seconds.
fn chain(pb: &Problem, options: &[Vec<Vec<Choice>>], current: Option<&Assignment>, error_s: f64) -> Outcome {
    use mummu_schedule::choices::{ChainItem, Choice as Priced, Sided, granule, place_chain};
    let weight: f64 = pb
        .tenants
        .iter()
        .flat_map(|t| t.layers.iter().flat_map(|l| &l.parts).map(move |p| t.weight.max(0.0) * sensitivity(p.kind) * f64_from_usize(p.params)))
        .sum();
    let bytes_of = |l: &Layer, c: &Choice| if c.device == 0 { 0 } else { layer_bytes(pb, l, c) };
    // Every tenant's layers in one chain under the one budget: a tenant's
    // first layer carries no switch cost (nothing crosses into it from the
    // tenant before), the rest carry their tenant's weighted crossing.
    let items: Vec<ChainItem> = pb
        .tenants
        .iter()
        .zip(options)
        .enumerate()
        .flat_map(|(ti, (t, tos))| {
            t.layers.iter().zip(tos).enumerate().map(move |(i, (l, cs))| ChainItem {
                name: format!("tenant {ti} layer {i}"),
                switch_ms: if i == 0 { 0.0 } else { t.weight.max(0.0) * pb.crossing_s * 1e3 },
                options: cs
                    .iter()
                    .map(|c| {
                        let error: f64 = t.weight.max(0.0)
                            * l.parts.iter().zip(&c.levels).map(|(p, &q)| sensitivity(p.kind) * f64_from_usize(p.params) * p.error(q)).sum::<f64>()
                            / weight.max(1.0);
                        let moved = current.map_or(0.0, |a| {
                            f64_from_u64(change_bytes(l, &a.tenants[ti][i], c)) * pb.disk_s_per_byte / pb.horizon_tokens.max(1.0)
                        });
                        Sided {
                            choice: Priced {
                                bytes: bytes_of(l, c),
                                cost_ms: (t.weight.max(0.0) * layer_time(pb, l, c) + error_s * error + moved) * 1e3,
                            },
                            on_card: c.device != 0,
                        }
                    })
                    .collect(),
            })
        })
        .collect();
    // Never more than everything at its largest: an unbounded capacity is
    // not a reason for a coarse grid.
    let largest: u64 = items.iter().map(|i| i.options.iter().map(|o| o.choice.bytes).max().unwrap_or(0)).sum();
    let budget = pb.devices.get(1).map_or(0, |d| d.capacity.saturating_sub(d.fixed)).min(largest);
    let grain = granule(items.iter().flat_map(|i| i.options.iter().map(|o| o.choice.bytes)), budget, GRANULES);
    let plan = place_chain(&items, budget, grain);
    let mut chosen = plan.chosen.iter();
    let tenants = options.iter().map(|tos| tos.iter().map(|o| o[*chosen.next().expect("one choice per layer")].clone()).collect()).collect();
    outcome(pb, Assignment { tenants })
}

/// Bytes that change between two placements — what (4) charges for.
#[must_use]
pub fn changed_bytes(pb: &Problem, from: &Assignment, to: &Assignment) -> u64 {
    pb.tenants
        .iter()
        .zip(from.tenants.iter().zip(&to.tenants))
        .flat_map(|(t, (fs, ts))| t.layers.iter().zip(fs.iter().zip(ts)).map(|(l, (f, t))| change_bytes(l, f, t)))
        .sum()
}

/// Bytes re-read to take `l` from `f` to `t`.
fn change_bytes(l: &Layer, f: &Choice, t: &Choice) -> u64 {
    if f.device == t.device {
        l.parts.iter().zip(f.levels.iter().zip(&t.levels)).filter(|(_, (a, b))| a != b).map(|(p, (_, &q))| part_bytes(p, q)).sum()
    } else {
        // The whole layer is re-read on its new device.
        l.parts.iter().zip(&t.levels).map(|(p, &q)| part_bytes(p, q)).sum::<u64>() + l.fixed_bytes
    }
}

/// Why [`replan`] returned what it did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The current placement is feasible and nothing better pays for itself.
    Hold,
    /// The current placement no longer fits; this is the least costly fix.
    Repair,
    /// A better placement pays for its re-reads, (4).
    Improve,
}

/// Re-decide a live placement. See the module docs: repair when (3) is
/// violated, improve when (4) holds, hold otherwise.
#[must_use]
pub fn replan(pb: &Problem, current: &Assignment) -> (Verdict, Outcome) {
    let now = outcome(pb, current.clone());
    if !now.feasible {
        return (Verdict::Repair, solve_from(pb, Some(current)));
    }
    // The dead band: an improvement must fit with one layer to spare on
    // every accelerator, while a repair fires only on a real violation. A
    // placed layer holds a little more than its plan (allocator padding), so
    // without the band the layer an improvement adds at the boundary is the
    // layer the next reading repairs away — observed live as 10 -> 9 -> 10
    // layers on an idle server.
    let mut banded = pb.clone();
    for d in 1..banded.devices.len() {
        let margin = band(pb, d);
        banded.devices[d].capacity = banded.devices[d].capacity.saturating_sub(margin);
    }
    let target = solve_from(&banded, Some(current));
    if !target.feasible {
        return (Verdict::Hold, now);
    }
    let target = outcome(pb, target.assignment);
    let saved = now.time_s - target.time_s;
    let cost = f64_from_u64(changed_bytes(pb, current, &target.assignment)) * pb.disk_s_per_byte;
    if saved > 0.0 && saved * pb.horizon_tokens > cost {
        (Verdict::Improve, target)
    } else {
        (Verdict::Hold, now)
    }
}

/// One bounded step from `current` toward `target`.
///
/// Of the layers the two place differently, the at most `max_layers` whose
/// change, adopted alone, fits every device and is fastest — or `None` when
/// no such subset is faster than `current`.
///
/// A step is a placement in its own right, because the move that follows it
/// may never come: the inputs that chose `target` can change before the
/// next tick, and a live server then holds whatever the step left. Taking
/// the target's changes in a fixed order (every layer leaving the card
/// first, arrivals after) made the first step of a swap a pure eviction.
/// Measured live on 2026-10-02: with the target re-chosen every minute, the
/// 27B's improvements took it from 25 layers on the card to 6, each step
/// predicted slower than the placement it replaced. Here a release is only
/// ever taken together with what it makes room for, and a step that would
/// lose time is not taken at all.
///
/// Every subset of up to `max_layers` changed layers is tried — `C(n, k)`
/// evaluations of (2) and (3), a few thousand for the 27B's 64 layers at
/// `k = 2`. Ties go to the step that re-reads fewer bytes.
#[must_use]
pub fn step(
    pb: &Problem,
    current: &Assignment,
    target: &Assignment,
    max_layers: usize,
) -> Option<Outcome> {
    let changed: Vec<(usize, usize)> = current
        .tenants
        .iter()
        .zip(&target.tenants)
        .enumerate()
        .flat_map(|(t, (cs, ts))| cs.iter().zip(ts).enumerate().filter(move |(_, (c, x))| c != x).map(move |(l, _)| (t, l)))
        .collect();
    let base = time_of(pb, current);
    let mut best: Option<(f64, u64, Outcome)> = None;
    let mut pick = Vec::with_capacity(max_layers);
    let mut consider = |pick: &[(usize, usize)]| {
        let mut trial = current.clone();
        for &(t, l) in pick {
            trial.tenants[t][l] = target.tenants[t][l].clone();
        }
        let o = outcome(pb, trial);
        if !o.feasible || o.time_s >= base {
            return;
        }
        let bytes = changed_bytes(pb, current, &o.assignment);
        if best
            .as_ref()
            .is_none_or(|(t, b, _)| o.time_s < *t || (o.time_s <= *t && bytes < *b))
        {
            best = Some((o.time_s, bytes, o));
        }
    };
    subsets(&changed, max_layers, 0, &mut pick, &mut consider);
    best.map(|(_, _, o)| o)
}

/// Every non-empty subset of `from[start..]` of at most `left` more elements
/// than `pick` holds, each handed to `f` once.
fn subsets(
    from: &[(usize, usize)],
    left: usize,
    start: usize,
    pick: &mut Vec<(usize, usize)>,
    f: &mut impl FnMut(&[(usize, usize)]),
) {
    if left == 0 {
        return;
    }
    for i in start..from.len() {
        pick.push(from[i]);
        f(pick);
        subsets(from, left - 1, i + 1, pick, f);
        pick.pop();
    }
}

/// One layer's worth of `d`: the largest layer at its smallest level there.
fn band(pb: &Problem, d: usize) -> u64 {
    pb.tenants
        .iter()
        .flat_map(|t| &t.layers)
        .filter_map(|l| {
            choices(l, d, &pb.devices[d], pb.floor)
                .iter()
                .map(|c| layer_bytes(pb, l, c))
                .min()
        })
        .max()
        .unwrap_or(0)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes_at;
    use QuantPolicy::{F16, Off, Q2, Q4, Q8};

    fn stored(params: usize, levels: &[QuantPolicy]) -> Vec<(QuantPolicy, u64)> {
        levels.iter().map(|&q| (q, bytes_at(params, q))).collect()
    }

    const M: usize = 1 << 20;

    fn layer(ffn: usize, attn: usize, state: u64) -> Layer {
        Layer {
            parts: vec![
                Part {
                    params: attn,
                    kind: Kind::Attention,
                    levels: stored(attn, &[Off, F16, Q8, Q4]),
                    exact: None,
                },
                Part {
                    params: ffn,
                    kind: Kind::Ffn,
                    levels: stored(ffn, &[Off, F16, Q8, Q4]),
                    exact: None,
                },
            ],
            fixed_bytes: 4096,
            state_bytes: state,
        }
    }

    /// A host that streams every level at DRAM speed, and a card 13x faster
    /// (the ratio production measured: 2.74 ms host vs 0.21 ms card).
    fn host(capacity: u64) -> Device {
        Device {
            capacity,
            fixed: 0,
            rate: vec![(Off, 1e-10), (F16, 1e-10), (Q8, 1e-10), (Q4, 1e-10)],
            resident: Vec::new(),
        }
    }
    fn card(capacity: u64, fixed: u64) -> Device {
        Device {
            capacity,
            fixed,
            rate: vec![(F16, 7.7e-12), (Q8, 7.7e-12), (Q4, 7.7e-12)],
            resident: Vec::new(),
        }
    }

    fn problem(layers: usize, card_cap: u64) -> Problem {
        Problem {
            tenants: vec![Tenant { layers: (0..layers).map(|_| layer(8 * M, 2 * M, 1 << 20)).collect(), weight: 1.0 }],
            devices: vec![host(u64::MAX / 4), card(card_cap, 64 << 20)],
            crossing_s: 1e-5,
            disk_s_per_byte: 1.0 / 150e6,
            horizon_tokens: 1000.0,
            tolerance: 0.01,
            floor: Q4,
        }
    }

    fn on_card(a: &Assignment) -> usize {
        a.tenants[0].iter().filter(|c| c.device == 1).count()
    }

    /// With no card room everything runs on the host, at the level the host
    /// is FASTEST at — Q4 here, because it streams the fewest bytes.
    #[test]
    fn everything_on_the_host_when_the_card_is_full() {
        let o = solve(&problem(8, 0));
        assert!(o.feasible);
        assert_eq!(on_card(&o.assignment), 0);
        assert!(o.assignment.tenants[0].iter().all(|c| c.levels == vec![Q4, Q4]));
    }

    /// The host picks per part by its own measured rates: a host whose f16
    /// kernel streams 4x faster per byte than its Q4 kernel keeps f16 for
    /// that part (same time as Q4 at half the bits' error), and a slow f16
    /// host keeps Q4. Nothing about "the host runs integers" is hardcoded.
    #[test]
    fn the_host_level_follows_its_measured_rates() {
        let mut pb = problem(2, 0);
        pb.devices[0].rate = vec![(F16, 1e-10), (Q4, 4e-10)];
        let o = solve(&pb);
        assert!(
            o.assignment.tenants[0]
                .iter()
                .all(|c| c.levels == vec![F16, F16])
        );
        pb.devices[0].rate = vec![(F16, 1e-10), (Q4, 1e-10)];
        let o = solve(&pb);
        assert!(o.assignment.tenants[0].iter().all(|c| c.levels == vec![Q4, Q4]));
    }

    /// The card takes as many whole layers as fit beside its working set,
    /// as a prefix (one crossing), and the rest stays on the host.
    #[test]
    fn the_card_fills_with_a_prefix_of_layers() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 5 * per + per / 2;
        let o = solve(&problem(12, cap));
        assert!(o.feasible);
        assert_eq!(on_card(&o.assignment), 5);
        assert!(o.assignment.tenants[0][..5].iter().all(|c| c.device == 1));
        assert_eq!(crossings(&o.assignment.tenants[0]), 1);
        assert!(o.used[1] <= cap);
    }

    /// A ternary source stored natively at Q2 (its exact level): the Q4
    /// floor does not apply to it, Q2 costs no error, so the card holds it
    /// at Q2 and fits more layers (8 against 5 here: `bytes_at` charges Q2
    /// block-32 scales, so a layer is ~0.65x its Q4 bytes with the state).
    /// A part WITHOUT an exact level keeps the floor: Q2 stored is never
    /// chosen.
    #[test]
    fn an_exact_q2_level_bypasses_the_floor_and_fills_the_card() {
        let mut pb = problem(12, 0);
        for l in &mut pb.tenants[0].layers {
            for p in &mut l.parts {
                p.levels = stored(p.params, &[Q8, Q4, Q2]);
            }
        }
        for d in &mut pb.devices {
            d.rate.push((Q2, d.rate[0].1));
        }
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 5 * per + per / 2;
        pb.devices[1].capacity = cap;

        let generic = solve(&pb);
        assert!(generic.feasible);
        assert!(
            generic
                .assignment.tenants[0]
                .iter()
                .all(|c| !c.levels.contains(&Q2)),
            "the floor keeps a re-quantized Q2 out"
        );
        assert_eq!(on_card(&generic.assignment), 5);

        for l in &mut pb.tenants[0].layers {
            for p in &mut l.parts {
                p.exact = Some(Q2);
            }
        }
        let exact = solve(&pb);
        assert!(exact.feasible);
        let card: Vec<&Choice> = exact
            .assignment
            .tenants[0]
            .iter()
            .filter(|c| c.device == 1)
            .collect();
        assert_eq!(card.len(), 8, "Q2 at ~0.65x the bytes");
        assert!(card.iter().all(|c| c.levels == vec![Q2, Q2]));
        assert!(exact.used[1] <= cap);
        assert!(
            error_of(&pb, &exact.assignment).abs() < 1e-12,
            "exact costs nothing"
        );
    }

    /// When every layer fits, leftover card bytes go to precision — the
    /// attention parts first (they weigh double) — and never past capacity.
    #[test]
    fn leftover_card_capacity_buys_precision_not_speed() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 4 * per + 4 * (bytes_at(2 * M, Q8) - bytes_at(2 * M, Q4));
        let mut pb = problem(4, cap);
        pb.tolerance = 0.25;
        let o = solve(&pb);
        assert_eq!(on_card(&o.assignment), 4);
        assert!(
            o.assignment.tenants[0].iter().all(|c| c.levels[0] == Q8),
            "{:?}",
            o.assignment
        );
        assert!(o.assignment.tenants[0].iter().all(|c| c.levels[1] == Q4));
        assert!(o.used[1] <= cap);
    }

    /// Precision is bought with time only up to the tolerance: at 1% the
    /// same leftover that buys four attention upgrades at 25% buys none,
    /// because each costs more than 1% of this all-card stack's time.
    #[test]
    fn precision_never_costs_more_than_the_tolerance() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 4 * per + 4 * (bytes_at(2 * M, Q8) - bytes_at(2 * M, Q4));
        let pb = problem(4, cap);
        let fastest = solve(&Problem {
            tolerance: 0.0,
            ..pb.clone()
        });
        let o = solve(&pb);
        assert!(o.time_s <= fastest.time_s.mul_add(1.0 + pb.tolerance, 1e-15));
        assert!(o.assignment.tenants[0].iter().all(|c| c.levels == vec![Q4, Q4]));
    }

    /// Memory is charged at what a device actually holds: a card that keeps
    /// Q4 at 3x its pack bytes fits a third as many layers.
    #[test]
    fn capacity_is_charged_at_resident_bytes() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 6 * per;
        assert_eq!(on_card(&solve(&problem(12, cap)).assignment), 6);
        let mut pb = problem(12, cap);
        pb.devices[1].rate = vec![(Q4, 7.7e-12)];
        pb.devices[1].resident = vec![(Q4, 3.0)];
        let o = solve(&pb);
        assert_eq!(on_card(&o.assignment), 2, "{:?}", o.used);
        assert!(o.used[1] <= cap);
        // Offered Q8 too, the card takes it: fewer bits on disk, but fewer
        // bytes where it counts — resident.
        pb.devices[1].rate.push((Q8, 7.7e-12));
        let o = solve(&pb);
        assert_eq!(on_card(&o.assignment), 3, "{:?}", o.assignment);
        assert!(
            o.assignment.tenants[0][..3]
                .iter()
                .all(|c| c.levels == vec![Q8, Q8])
        );
        assert!(o.used[1] <= cap);
    }

    /// A card that streams Q8 faster per byte than Q4 (measured that way on
    /// CUDA) still takes Q4 when capacity is short: twice the layers off the
    /// host beats faster bytes on the card. With room to spare it trades up
    /// to Q8 in place, because that is faster there.
    #[test]
    fn a_smaller_slower_level_wins_when_it_fits_more_layers() {
        let q4 = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let fast_q8 = |cap: u64| {
            let mut pb = problem(8, cap);
            pb.devices[1].rate = vec![(Q4, 6.0 * 7.7e-12), (Q8, 7.7e-12)];
            pb
        };
        let tight = solve(&fast_q8((64 << 20) + 4 * q4));
        assert_eq!(on_card(&tight.assignment), 4, "{:?}", tight.assignment);
        assert!(
            tight.assignment.tenants[0][..4]
                .iter()
                .all(|c| c.levels == vec![Q4, Q4])
        );
        let roomy = solve(&fast_q8(u64::MAX / 4));
        assert_eq!(on_card(&roomy.assignment), 8);
        assert!(
            roomy
                .assignment.tenants[0]
                .iter()
                .all(|c| c.levels == vec![Q8, Q8])
        );
    }

    /// A layer whose part the card cannot execute (no rate at any stored
    /// level) stays on the host rather than being placed where it cannot run.
    #[test]
    fn a_part_the_card_cannot_run_keeps_its_layer_home() {
        let mut pb = problem(3, u64::MAX / 4);
        pb.tenants[0].layers[1].parts[1].levels = stored(8 * M, &[Off]);
        let o = solve(&pb);
        assert_eq!(o.assignment.tenants[0][1].device, 0);
        assert_eq!(o.assignment.tenants[0][0].device, 1);
    }

    /// Ambient grew under a live placement: repair frees exactly enough,
    /// first by what costs least time — and never leaves the card over.
    #[test]
    fn repair_brings_an_over_capacity_card_back_inside() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let roomy = solve(&problem(10, (64 << 20) + 8 * per));
        assert_eq!(on_card(&roomy.assignment), 8);
        let tight = problem(10, (64 << 20) + 5 * per);
        let (v, o) = replan(&tight, &roomy.assignment);
        assert_eq!(v, Verdict::Repair);
        assert!(o.feasible);
        assert!(o.used[1] <= tight.devices[1].capacity);
        assert_eq!(on_card(&o.assignment), 5);
    }

    /// Repair demotes precision spent from leftovers before it evicts a
    /// layer: dropping an attention part Q8 -> Q4 loses no time on a
    /// bandwidth-bound card, evicting a layer loses a host layer's time.
    #[test]
    fn repair_gives_back_precision_before_layers() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let up = bytes_at(2 * M, Q8) - bytes_at(2 * M, Q4);
        let mut roomy = problem(4, (64 << 20) + 4 * per + 4 * up);
        roomy.tolerance = 0.25;
        let o = solve(&roomy);
        assert!(o.assignment.tenants[0].iter().all(|c| c.levels[0] == Q8));
        let mut tight = problem(4, (64 << 20) + 4 * per + 2 * up);
        tight.tolerance = 0.25;
        let (v, r) = replan(&tight, &o.assignment);
        assert_eq!(v, Verdict::Repair);
        assert_eq!(on_card(&r.assignment), 4, "{:?}", r.assignment);
        assert!(r.used[1] <= tight.devices[1].capacity);
    }

    /// Freed capacity is taken back only when the saving over the horizon
    /// pays for re-reading the moved bytes, (4).
    #[test]
    fn improvement_must_pay_for_its_disk_reads() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let small = solve(&problem(10, (64 << 20) + 5 * per));
        let mut roomy = problem(10, (64 << 20) + 9 * per);
        roomy.horizon_tokens = 1.0; // one token left: not worth it
        let (v, _) = replan(&roomy, &small.assignment);
        assert_eq!(v, Verdict::Hold);
        roomy.horizon_tokens = 1e6; // a busy server: take it
        let (v, o) = replan(&roomy, &small.assignment);
        assert_eq!(v, Verdict::Improve);
        // Nine fit exactly; the dead band keeps one layer's room spare.
        assert_eq!(on_card(&o.assignment), 8);
    }

    /// The dead band: a placement one layer short of what fits is held, not
    /// topped up — the top-up is exactly what the next reading repairs away
    /// when a placed layer holds more than its plan. Two layers short, it
    /// improves by the one that clears the band.
    #[test]
    fn no_churn_at_the_capacity_boundary() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let mut pb = problem(10, (64 << 20) + 6 * per + per / 2);
        pb.horizon_tokens = 1e9;
        let full = solve(&pb);
        assert_eq!(on_card(&full.assignment), 6);
        let (v, _) = replan(&pb, &full.assignment);
        assert_eq!(v, Verdict::Hold);
        let mut five = full.assignment;
        five.tenants[0][5] = fastest_choice(&pb.tenants[0].layers[5], 0, &pb.devices[0], pb.floor).unwrap();
        let (v, _) = replan(&pb, &five);
        assert_eq!(v, Verdict::Hold, "one short of the boundary stays put");
        let mut four = five.clone();
        four.tenants[0][4] = fastest_choice(&pb.tenants[0].layers[4], 0, &pb.devices[0], pb.floor).unwrap();
        let (v, o) = replan(&pb, &four);
        assert_eq!(v, Verdict::Improve);
        assert_eq!(on_card(&o.assignment), 5);
    }

    /// Five small layers fill the card but one; a layer twice their size
    /// would save more there. The swap is one step — the small layer leaves
    /// only together with the big one arriving: alone, its leaving loses
    /// time (the eviction the old fixed order took first), and the arrival
    /// alone does not fit.
    #[test]
    fn a_step_takes_a_release_only_with_its_arrival() {
        let small = layer(8 * M, 2 * M, 1 << 20);
        let big = layer(16 * M, 4 * M, 1 << 20);
        let per = |l: &Layer| {
            bytes_at(l.parts[1].params, Q4) + bytes_at(l.parts[0].params, Q4) + 4096 + (1 << 20)
        };
        let mut pb = problem(6, 0);
        pb.tenants[0].layers[5] = big.clone();
        pb.devices[1].capacity = (64 << 20) + 4 * per(&small) + per(&big);
        let at = |pb: &Problem, l: usize, d: usize| {
            fastest_choice(&pb.tenants[0].layers[l], d, &pb.devices[d], pb.floor).unwrap()
        };
        let current = Assignment {
            tenants: vec![(0..6).map(|l| at(&pb, l, usize::from(l < 5))).collect()],
        };
        let mut target = current.clone();
        target.tenants[0][4] = at(&pb, 4, 0);
        target.tenants[0][5] = at(&pb, 5, 1);
        let base = time_of(&pb, &current);
        let mut evicted = current.clone();
        evicted.tenants[0][4] = target.tenants[0][4].clone();
        assert!(
            time_of(&pb, &evicted) > base,
            "the release alone loses time"
        );
        assert!(step(&pb, &current, &target, 1).is_none());
        let o = step(&pb, &current, &target, 2).expect("the swap is a step");
        assert!(o.feasible);
        assert!(o.time_s < base);
        assert_eq!(o.assignment, target);
    }

    /// Stepping toward a target reaches it, every step faster than the one
    /// before, and never more than the bound at a time.
    #[test]
    fn steps_reach_the_target_each_one_faster() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let pb = problem(10, (64 << 20) + 7 * per);
        let target = solve(&pb).assignment;
        let mut a = solve(&problem(10, 64 << 20)).assignment;
        let mut t = time_of(&pb, &a);
        let mut steps = 0;
        while let Some(o) = step(&pb, &a, &target, 2) {
            let moved = (0..a.tenants[0].len())
                .filter(|&l| a.tenants[0][l] != o.assignment.tenants[0][l])
                .count();
            assert!((1..=2).contains(&moved));
            assert!(o.feasible && o.time_s < t);
            (a, t) = (o.assignment, o.time_s);
            steps += 1;
        }
        assert_eq!(a, target);
        assert_eq!(steps, on_card(&target).div_ceil(2));
    }

    /// Nothing moves when nothing changed: the solver is deterministic, so a
    /// re-plan with the same inputs is a Hold, not churn.
    #[test]
    fn same_inputs_hold() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let pb = problem(10, (64 << 20) + 6 * per);
        let o = solve(&pb);
        let (v, again) = replan(&pb, &o.assignment);
        assert_eq!(v, Verdict::Hold);
        assert_eq!(again.assignment, o.assignment);
    }

    /// The floor holds under any pressure: Q2 is never chosen with a Q4
    /// floor, even though it would fit more on the card.
    #[test]
    fn the_floor_is_never_crossed() {
        let mut pb = problem(6, 64 << 20);
        for l in &mut pb.tenants[0].layers {
            for p in &mut l.parts {
                p.levels.push((Q2, bytes_at(p.params, Q2)));
            }
        }
        pb.devices[1].rate.push((Q2, 7.7e-12));
        let o = solve(&pb);
        assert!(
            o.assignment.tenants[0]
                .iter()
                .flat_map(|c| &c.levels)
                .all(|&q| q != Q2)
        );
    }

    /// Two tenants, one card: the card goes to the tenant being served.
    /// The served tenant saturates first; a tenant with no demand keeps every
    /// layer on the host while the other's fill the card; and the shared
    /// capacity is never overdrawn however the weights fall.
    #[test]
    fn tenants_share_one_card_by_demand() {
        let per = bytes_at(8 * M, Q4) + bytes_at(2 * M, Q4) + 4096 + (1 << 20);
        let cap = (64 << 20) + 6 * per + per / 2;
        let mut pb = problem(6, cap);
        pb.tenants.push(Tenant { layers: (0..6).map(|_| layer(8 * M, 2 * M, 1 << 20)).collect(), weight: 1.0 });
        let o = solve(&pb);
        assert!(o.feasible && o.used[1] <= cap);
        let held: Vec<usize> = o.assignment.tenants.iter().map(|cs| cs.iter().filter(|c| c.device == 1).count()).collect();
        assert_eq!(held.iter().sum::<usize>(), 6, "the room holds six layers in all: {held:?}");

        // The served tenant saturates first, the quieter one takes the
        // room that is left: four chat layers at weight 1, then two of
        // the embedder's at a tenth of the demand.
        pb.tenants[0].layers.truncate(4);
        pb.tenants[1].weight = 0.1;
        let o = solve(&pb);
        assert!(o.feasible && o.used[1] <= cap);
        assert_eq!(o.assignment.tenants[0].iter().filter(|c| c.device == 1).count(), 4);
        assert_eq!(o.assignment.tenants[1].iter().filter(|c| c.device == 1).count(), 2);
        pb.tenants[0].layers = (0..6).map(|_| layer(8 * M, 2 * M, 1 << 20)).collect();

        pb.tenants[1].weight = 0.0;
        let o = solve(&pb);
        assert!(o.feasible && o.used[1] <= cap);
        assert_eq!(o.assignment.tenants[0].iter().filter(|c| c.device == 1).count(), 6);
        assert!(o.assignment.tenants[1].iter().all(|c| c.device == 0), "no demand, no card");

        // Demand flips: the room follows it, through replan's repair of a
        // placement the new weights make wasteful is not forced — but a
        // fresh solve puts the served tenant on the card.
        pb.tenants[0].weight = 0.0;
        pb.tenants[1].weight = 1.0;
        let o = solve(&pb);
        assert_eq!(o.assignment.tenants[1].iter().filter(|c| c.device == 1).count(), 6);
        assert!(o.assignment.tenants[0].iter().all(|c| c.device == 0));
    }

    /// Crossings count inside a tenant only: two tenants each split once
    /// cost two crossings in all, and a tenant boundary where the sides
    /// differ costs nothing.
    #[test]
    fn crossings_do_not_span_tenants() {
        let mut pb = problem(4, u64::MAX / 4);
        pb.tenants.push(Tenant { layers: (0..4).map(|_| layer(8 * M, 2 * M, 1 << 20)).collect(), weight: 2.0 });
        let at = |pb: &Problem, t: usize, l: usize, d: usize| fastest_choice(&pb.tenants[t].layers[l], d, &pb.devices[d], pb.floor).unwrap();
        // Tenant 0 ends on the card, tenant 1 starts on the host: no
        // crossing is charged between them.
        let a = Assignment { tenants: vec![(0..4).map(|l| at(&pb, 0, l, usize::from(l >= 2))).collect(), (0..4).map(|l| at(&pb, 1, l, 0)).collect()] };
        let mut no_cross = pb.clone();
        no_cross.crossing_s = 0.0;
        let charged = time_of(&pb, &a) - time_of(&no_cross, &a);
        assert!((charged - pb.crossing_s).abs() < 1e-12, "one crossing, weight 1: {charged}");
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use crate::bytes_at;
    use QuantPolicy::{F16, Q4, Q8};

    /// Solving the 27B's shape (64 layers, three levels per part on each of
    /// two devices) is well inside one idle tick.
    #[test]
    #[ignore = "timing; run in release"]
    fn a_64_layer_solve_is_cheap() {
        let lv = |p: usize| {
            vec![
                (F16, bytes_at(p, F16) * 2),
                (Q8, bytes_at(p, Q8)),
                (Q4, bytes_at(p, Q4)),
            ]
        };
        let layer = Layer {
            parts: vec![
                Part {
                    params: 73 << 20,
                    kind: Kind::Attention,
                    levels: lv(73 << 20),
                    exact: None,
                },
                Part {
                    params: 267 << 20,
                    kind: Kind::Ffn,
                    levels: lv(267 << 20),
                    exact: None,
                },
            ],
            fixed_bytes: 1 << 20,
            state_bytes: 8 << 20,
        };
        let rates = vec![(F16, 1e-10), (Q8, 7e-11), (Q4, 3e-11)];
        let pb = Problem {
            tenants: vec![Tenant { layers: vec![layer; 64], weight: 1.0 }],
            devices: vec![
                Device {
                    capacity: u64::MAX / 4,
                    fixed: 0,
                    rate: rates,
                    resident: vec![(Q4, 3.0)],
                },
                Device {
                    capacity: 9 << 30,
                    fixed: 2 << 30,
                    rate: vec![(F16, 9e-12), (Q8, 2e-12), (Q4, 1.3e-11)],
                    resident: Vec::new(),
                },
            ],
            crossing_s: 1.7e-4,
            disk_s_per_byte: 1.0 / 150e6,
            horizon_tokens: 1000.0,
            tolerance: 0.01,
            floor: Q4,
        };
        let t = std::time::Instant::now();
        let o = solve(&pb);
        let (v, _) = replan(&pb, &o.assignment);
        eprintln!(
            "64-layer solve + replan: {:?}, {} on card, {v:?}",
            t.elapsed(),
            o.assignment.tenants[0].iter().filter(|c| c.device == 1).count()
        );
        assert!(t.elapsed() < std::time::Duration::from_secs(2));
    }
}
