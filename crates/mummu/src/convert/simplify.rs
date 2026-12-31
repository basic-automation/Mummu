//! AESB Stage 3B: whole-expert & neuron curve simplification with gap refitting & end-point shortening.
//!
//! Builds the nested curve-miss removal hierarchy $\mathcal{H} = \{(e, x_{\text{miss}}(e))\}$ that Phase 6
//! (`adjust.rs` multi-level correction, bottom-up session-init loading, live top-down simplification) consumes.
//! There are no per-layer caps and no target removal counts: every candidate is scored, the smallest
//! $x_{\text{miss}}$ is recorded and removed, and scoring repeats against the already-removed set until no
//! candidate remains. Removal sets are therefore strictly nested by construction — the active set at any
//! threshold $x$ is a suffix of [`CurveMissHierarchy::entries`] and the removed set its prefix.
//!
//! Scoring one candidate $e$ against the current removed set: in every pathway $P \ni e$ its control points are
//! temporarily removed, together with any adjacent already-removed points, forming one or more gaps. Each gap is
//! refitted at its nearest surviving knots $(t_{k_-}, t_{k_+})$: the entering/leaving $N$-D tangents
//! $(\mathbf{m}^{\text{out}}_{k_-}, \mathbf{m}^{\text{in}}_{k_+})$ are recomputed on the widened stencil spanning
//! the full gap (so removals never artificially block their neighbours), optionally rescaled by a pair of
//! least-squares blend factors fitted on the pathway's fit split — never on the held-out split being scored.
//! A gap touching the first/last knot shortens the curve to its nearest surviving end point
//! ([`EndpointMode::Shorten`], the default; tangent extrapolation is available for comparison). The held-out
//! relative curve miss over the full affected span (candidate knots plus adjacent already-removed knots) is
//!
//! $$\operatorname{miss}_P(e) = \frac{\sum_{s \in \mathcal{V}} \sum_{k \in \text{span}} \|\tilde{\mathbf{c}}_P(t_k; s) - \mathbf{p}_k(s)\|_2^2}{\sum_{s \in \mathcal{V}} \sum_{k \in \text{span}} \|\mathbf{p}_k(s)\|_2^2}$$
//!
//! and the candidate is scored by its worst case across pathways, $x_{\text{miss}}(e) = \max_{P \ni e} \operatorname{miss}_P(e)$,
//! so an expert that is harmless on most pathways but a hub on one is ordered by the pathway it would break.
//! [`RemovalEntry::hub_degree`] / [`RemovalEntry::hub_ratio`] make that hub behaviour explicit. Because a later
//! greedy step can in principle score below an earlier one (a widened span changes the denominator), the recorded
//! $x_{\text{miss}}$ is the monotone envelope $\max(\text{raw}, \text{previous } x_{\text{miss}})$ with the raw
//! score kept in [`RemovalEntry::raw_x_miss`]; thresholding $\mathcal{H}$ at $x$ then always cuts at a prefix.
//!
//! Curve evaluation goes through the Stage 2A engine ([`super::splines::FittedCurve`]): `CubicHermite` uses the
//! refitted tangents directly, `PiecewisePoly` is the `splimes` family and `QuadraticBSpline` / `Nurbs` are the
//! `curvo` families, refitted on the surviving control points. For non-Hermite families there are no explicit
//! tangents to blend, so gap refitting is the surviving-point refit itself.
//!
//! Cost is $O(C^2 \cdot \bar{P} \cdot |\mathcal{V}| \cdot \text{span})$ for $C$ candidates touching $\bar{P}$
//! pathways on average (candidates are scored in parallel each round; tie-breaking is deterministic). An optional
//! re-trace hook ([`build_hierarchy_with_retrace`]) may replace the pathway set during long removals — e.g. after
//! every $n$ removals or once a gap reaches a given length — when the traced pathways themselves have gone stale.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use rayon::prelude::*;

use super::splines::{default_catmull_rom_tangents, CurveFamily, FittedCurve, NeuralPathway, NeuronId};

/// One removable unit of the hierarchy: a whole fine-grained expert (every neuron assigned to it, in every
/// layer and pathway) or a single neuron (init-level refinement of the expert hierarchy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RemovalUnit {
    Expert(usize),
    Neuron(NeuronId),
}

impl fmt::Display for RemovalUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expert(e) => write!(f, "expert {e}"),
            Self::Neuron(n) => write!(f, "neuron (layer {}, neuron {})", n.layer, n.neuron),
        }
    }
}

/// How the entering/leaving tangents at a gap's surviving knots are refitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TangentRefit {
    /// Widened-stencil tangents only: $\mathbf{m}^{\text{out}}_{k_-}$ / $\mathbf{m}^{\text{in}}_{k_+}$ recomputed
    /// from the surviving control points spanning the full gap, per held-out sample.
    Stencil,
    /// Stencil tangents rescaled by $(\alpha, \beta)$ fitted by ridge-regularised least squares on the pathway's
    /// fit split (prior $\alpha = \beta = 1$), then applied unchanged to the held-out split. Falls back to
    /// [`TangentRefit::Stencil`] for pathways without fit samples and for non-Hermite families.
    FitBlend,
}

/// What happens to a gap touching the first or last knot of a pathway.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointMode {
    /// End-point shortening: the simplified curve ends at its nearest surviving knot, so a removed end point is
    /// predicted by that surviving point (constant extension, matching `FittedCurve::eval` clamping).
    Shorten,
    /// Extrapolate past the surviving end along its refitted end tangent instead of shortening.
    TangentExtrapolate,
}

/// Stage 3B configuration. Deliberately carries no per-layer cap and no target removal count.
#[derive(Debug, Clone, Copy)]
pub struct SimplifyConfig {
    /// Curve family refitted on surviving control points (`splimes` / `curvo` families included).
    pub family: CurveFamily,
    pub tangent_refit: TangentRefit,
    /// Ridge strength of the [`TangentRefit::FitBlend`] prior $\alpha = \beta = 1$ (finite, $\ge 0$).
    pub tangent_ridge: f64,
    pub endpoint: EndpointMode,
    /// Offer the re-trace hook a refresh after every this many removals (`None`: never on count alone).
    pub retrace_every: Option<usize>,
    /// Offer the re-trace hook a refresh when a removal creates a gap at least this many knots long — the
    /// long-removal case where traced pathways go stale (`None`: never on gap length alone).
    pub retrace_gap: Option<usize>,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self { family: CurveFamily::CubicHermite, tangent_refit: TangentRefit::FitBlend, tangent_ridge: 1e-6, endpoint: EndpointMode::Shorten, retrace_every: None, retrace_gap: None }
    }
}

/// One pathway with its control points $\mathbf{p}_k(s) \in \mathbb{R}^D$ on the fit and held-out ($\mathcal{V}$)
/// splits: `fit_points` / `held_points` are `[sample][knot][dim]`, knot $k$ at layer `pathway.knots[k].layer`.
/// The subspace dimension $D$ is per pathway (Stage 2A chooses it adaptively) and need not agree across pathways.
#[derive(Debug, Clone)]
pub struct PathwaySamples {
    pub pathway: NeuralPathway,
    /// Fit-split control points, used only to refit gap tangents ([`TangentRefit::FitBlend`]); may be empty.
    pub fit_points: Vec<Vec<Vec<f64>>>,
    /// Held-out control points $\mathcal{V}$ the curve miss is scored on; at least one sample.
    pub held_points: Vec<Vec<Vec<f64>>>,
    /// Per-knot importance weights for `CurveFamily::Nurbs`; empty means all ones.
    pub weights: Vec<f64>,
}

impl PathwaySamples {
    #[must_use]
    pub fn new(pathway: NeuralPathway, held_points: Vec<Vec<Vec<f64>>>) -> Self {
        Self { pathway, fit_points: Vec::new(), held_points, weights: Vec::new() }
    }

    #[must_use]
    pub fn with_fit(mut self, fit_points: Vec<Vec<Vec<f64>>>) -> Self {
        self.fit_points = fit_points;
        self
    }

    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }

    /// Non-uniform knot positions $t_k = l_k$.
    #[must_use]
    pub fn knots(&self) -> Vec<f64> {
        self.pathway.knot_positions()
    }

    /// Control-point dimension $D$ of this pathway (0 if it has no held-out sample).
    #[must_use]
    pub fn dim(&self) -> usize {
        self.held_points.first().and_then(|s| s.first()).map_or(0, Vec::len)
    }
}

/// Why a hierarchy could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimplifyError {
    /// No pathways, no candidates, or a pathway with no held-out sample / no knots.
    Empty(String),
    /// Control-point, weight, or assignment shapes disagree with the pathway knots.
    Shape(String),
    /// A control point, weight, or config value is NaN or infinite.
    NonFinite(String),
    /// An expert candidate was scored without the neuron-to-expert assignments that locate its control points.
    MissingAssignments,
}

impl fmt::Display for SimplifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty(m) | Self::Shape(m) | Self::NonFinite(m) => write!(f, "{m}"),
            Self::MissingAssignments => write!(f, "expert removal needs neuron-to-expert assignments"),
        }
    }
}

impl std::error::Error for SimplifyError {}

/// Held-out curve miss of one candidate on one pathway it touches.
#[derive(Debug, Clone, Copy)]
pub struct PathwayMiss {
    /// Index into the pathway slice the candidate was scored against.
    pub pathway: usize,
    /// $\operatorname{miss}_P(e)$ over the full affected span (see module docs).
    pub miss: f64,
    /// Knots in the affected span: candidate knots plus adjacent already-removed knots.
    pub span_knots: usize,
    /// Longest contiguous gap (candidate + adjacent already-removed) in this pathway.
    pub max_gap_len: usize,
}

/// Score of removing one candidate given an already-removed set: worst case over pathways is $x_{\text{miss}}$.
#[derive(Debug, Clone)]
pub struct RemovalScore {
    pub unit: RemovalUnit,
    /// $x_{\text{miss}}(e) = \max_{P \ni e} \operatorname{miss}_P(e)$; 0 when no pathway touches the candidate.
    pub x_miss: f64,
    /// Mean $\operatorname{miss}_P(e)$ over touched pathways (0 when none): $x_{\text{miss}} \gg$ mean marks a hub.
    pub mean_miss: f64,
    /// Pathway attaining $x_{\text{miss}}$, if any pathway is touched.
    pub worst_pathway: Option<usize>,
    pub pathways_touched: usize,
    /// Control points the candidate itself owns across all pathways.
    pub control_points: usize,
    /// Distinct layers the candidate owns control points in, ascending.
    pub layers: Vec<usize>,
    /// Longest gap its removal would open (including adjacent already-removed knots).
    pub max_gap_len: usize,
    pub per_pathway: Vec<PathwayMiss>,
}

impl RemovalScore {
    /// Share of all pathways passing through this candidate, in $[0, 1]$: its hub degree.
    #[must_use]
    pub fn hub_degree(&self, total_pathways: usize) -> f64 {
        if total_pathways == 0 { 0.0 } else { self.pathways_touched as f64 / total_pathways as f64 }
    }

    /// $x_{\text{miss}} / \text{mean miss}$ ($\ge 1$; 1 when the mean is 0): how concentrated the damage is in
    /// the single worst pathway, i.e. hub behaviour rather than uniform wear.
    #[must_use]
    pub fn hub_ratio(&self) -> f64 {
        if self.mean_miss > 0.0 { self.x_miss / self.mean_miss } else { 1.0 }
    }
}

/// One recorded step of $\mathcal{H}$: the unit removed at this rank and the miss it was removed at.
#[derive(Debug, Clone)]
pub struct RemovalEntry {
    pub unit: RemovalUnit,
    /// Recorded $x_{\text{miss}}$: monotone envelope of [`RemovalEntry::raw_x_miss`] along the removal order, so
    /// thresholding $\mathcal{H}$ at any $x$ removes exactly a prefix. Non-decreasing along `entries`.
    pub x_miss: f64,
    /// Worst-case miss as scored at removal time, before the monotone envelope.
    pub raw_x_miss: f64,
    pub mean_miss: f64,
    pub worst_pathway: Option<usize>,
    pub pathways_touched: usize,
    pub control_points: usize,
    pub layers: Vec<usize>,
    pub max_gap_len: usize,
    /// [`RemovalScore::hub_degree`] against the pathway count at removal time.
    pub hub_degree: f64,
    /// [`RemovalScore::hub_ratio`] at removal time.
    pub hub_ratio: f64,
}

/// A re-trace refresh that was applied mid-build (see [`build_hierarchy_with_retrace`]).
#[derive(Debug, Clone, Copy)]
pub struct RetraceEvent {
    /// Removals already recorded when the refresh replaced the pathway set.
    pub after_removals: usize,
    pub pathways_before: usize,
    pub pathways_after: usize,
}

/// The nested curve-miss removal hierarchy $\mathcal{H}$, in removal order (smallest $x_{\text{miss}}$ first).
/// This is the clean Phase 6 surface: [`CurveMissHierarchy::removed_at`] / [`CurveMissHierarchy::active_at`]
/// give the nested masks at any threshold $x$, [`CurveMissHierarchy::prefix_removed`] the mask after $n$ removals
/// (bottom-up loading mounts the reverse), and [`CurveMissHierarchy::x_miss_of`] the per-unit threshold.
#[derive(Debug, Clone)]
pub struct CurveMissHierarchy {
    pub entries: Vec<RemovalEntry>,
    /// Pathway count the hierarchy was started against (re-trace refreshes are in `retrace_events`).
    pub total_pathways: usize,
    pub retrace_events: Vec<RetraceEvent>,
}

impl CurveMissHierarchy {
    /// Units in removal order, smallest $x_{\text{miss}}$ first.
    #[must_use]
    pub fn order(&self) -> Vec<RemovalUnit> {
        self.entries.iter().map(|e| e.unit).collect()
    }

    /// Recorded $x_{\text{miss}}$ of `unit`, if it is in the hierarchy.
    #[must_use]
    pub fn x_miss_of(&self, unit: RemovalUnit) -> Option<f64> {
        self.entries.iter().find(|e| e.unit == unit).map(|e| e.x_miss)
    }

    /// Units removed at threshold $x$ ($x_{\text{miss}} \le x$): always a prefix of the removal order.
    #[must_use]
    pub fn removed_at(&self, x: f64) -> Vec<RemovalUnit> {
        self.entries.iter().take_while(|e| e.x_miss <= x).map(|e| e.unit).collect()
    }

    /// Units still active at threshold $x$ ($x_{\text{miss}} > x$): always the complementary suffix, so active
    /// sets nest as $x$ grows and bottom-up loading from all-off mounts them most-critical first.
    #[must_use]
    pub fn active_at(&self, x: f64) -> Vec<RemovalUnit> {
        self.entries.iter().skip_while(|e| e.x_miss <= x).map(|e| e.unit).collect()
    }

    /// The first `n` removed units (clamped to the hierarchy length).
    #[must_use]
    pub fn prefix_removed(&self, n: usize) -> Vec<RemovalUnit> {
        self.entries.iter().take(n).map(|e| e.unit).collect()
    }

    /// Units remaining after the first `n` removals (clamped), in removal order.
    #[must_use]
    pub fn remaining_after(&self, n: usize) -> Vec<RemovalUnit> {
        self.entries.iter().skip(n).map(|e| e.unit).collect()
    }
}

/// State handed to the re-trace hook when a refresh is offered during a long removal sequence.
pub struct RetraceContext<'a> {
    /// Removals recorded so far, in order.
    pub removed: &'a [RemovalEntry],
    /// Candidates not yet removed.
    pub remaining: &'a [RemovalUnit],
    /// Longest gap the most recent removal opened.
    pub max_gap_len: usize,
}

fn expert_of(assignments: Option<&[Vec<usize>]>, knot: NeuronId) -> Option<usize> {
    assignments.and_then(|a| a.get(knot.layer)).and_then(|row| row.get(knot.neuron)).copied()
}

fn unit_owns(unit: RemovalUnit, knot: NeuronId, assignments: Option<&[Vec<usize>]>) -> bool {
    match unit {
        RemovalUnit::Expert(e) => expert_of(assignments, knot) == Some(e),
        RemovalUnit::Neuron(n) => n == knot,
    }
}

fn validate(pathways: &[PathwaySamples], assignments: Option<&[Vec<usize>]>, candidates: &[RemovalUnit], cfg: &SimplifyConfig) -> Result<(), SimplifyError> {
    if pathways.is_empty() {
        return Err(SimplifyError::Empty("no pathways to simplify".into()));
    }
    if candidates.is_empty() {
        return Err(SimplifyError::Empty("no removal candidates".into()));
    }
    if !cfg.tangent_ridge.is_finite() || cfg.tangent_ridge < 0.0 {
        return Err(SimplifyError::NonFinite(format!("tangent_ridge {} is not finite and >= 0", cfg.tangent_ridge)));
    }
    if cfg.retrace_every == Some(0) {
        return Err(SimplifyError::Shape("retrace_every must be at least 1".into()));
    }
    if candidates.iter().any(|c| matches!(c, RemovalUnit::Expert(_))) && assignments.is_none() {
        return Err(SimplifyError::MissingAssignments);
    }
    for (pi, p) in pathways.iter().enumerate() {
        let knots = &p.pathway.knots;
        if knots.is_empty() || p.held_points.is_empty() {
            return Err(SimplifyError::Empty(format!("pathway {pi} has no knots or no held-out samples")));
        }
        if knots.windows(2).any(|w| w[1].layer <= w[0].layer) {
            return Err(SimplifyError::Shape(format!("pathway {pi} knot layers are not strictly increasing")));
        }
        if !p.weights.is_empty() && p.weights.len() != knots.len() {
            return Err(SimplifyError::Shape(format!("pathway {pi} has {} weights for {} knots", p.weights.len(), knots.len())));
        }
        if p.weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(SimplifyError::NonFinite(format!("pathway {pi} has a negative or non-finite weight")));
        }
        let dim = p.dim();
        if dim == 0 {
            return Err(SimplifyError::Empty(format!("pathway {pi} control points have dimension 0")));
        }
        for (split, samples) in [("fit", &p.fit_points), ("held", &p.held_points)] {
            for (si, sample) in samples.iter().enumerate() {
                if sample.len() != knots.len() || sample.iter().any(|pt| pt.len() != dim) {
                    return Err(SimplifyError::Shape(format!("pathway {pi} {split} sample {si} is not [{} knots][{dim} dim]", knots.len())));
                }
                if sample.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(SimplifyError::NonFinite(format!("pathway {pi} {split} sample {si} has a non-finite control point")));
                }
            }
        }
        if let Some(a) = assignments {
            if knots.iter().any(|k| expert_of(Some(a), *k).is_none()) {
                return Err(SimplifyError::Shape(format!("pathway {pi} has a knot outside the assignments")));
            }
        }
    }
    Ok(())
}

/// Contiguous `true` runs of `mask`, as inclusive `(first, last)` knot indices.
fn runs(mask: &[bool]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut k = 0;
    while k < mask.len() {
        if mask[k] {
            let first = k;
            while k + 1 < mask.len() && mask[k + 1] {
                k += 1;
            }
            out.push((first, k));
        }
        k += 1;
    }
    out
}

/// Least-squares $(\alpha, \beta)$ rescaling a gap's stencil tangents, fitted on the fit split: the simplified
/// Hermite segment is affine in $(\alpha, \beta)$, so this is a $2 \times 2$ ridge system with prior $(1, 1)$.
fn fit_gap_blend(p: &PathwaySamples, survivors: &[usize], left: usize, gap: (usize, usize), cfg: &SimplifyConfig) -> (f64, f64) {
    // `left` indexes `survivors`; the gap's surviving knots are survivors[left] and survivors[left + 1].
    let knots = p.knots();
    let (t0, t1) = (knots[survivors[left]], knots[survivors[left + 1]]);
    let dt = (t1 - t0).max(1e-9);
    let (mut aa, mut ab, mut bb, mut ay, mut by) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for sample in &p.fit_points {
        let points: Vec<Vec<f64>> = survivors.iter().map(|&k| sample[k].clone()).collect();
        let surv_knots: Vec<f64> = survivors.iter().map(|&k| knots[k]).collect();
        let (tin, tout) = default_catmull_rom_tangents(&surv_knots, &points);
        let (p0, p1) = (&points[left], &points[left + 1]);
        let (m_out, m_in) = (&tout[left], &tin[left + 1]);
        for k in gap.0..=gap.1 {
            let tau = ((knots[k] - t0) / dt).clamp(0.0, 1.0);
            let (t2, t3) = (tau * tau, tau * tau * tau);
            let (h00, h10, h01, h11) = (2.0 * t3 - 3.0 * t2 + 1.0, t3 - 2.0 * t2 + tau, -2.0 * t3 + 3.0 * t2, t3 - t2);
            for d in 0..p0.len() {
                let a = h10 * dt * m_out[d];
                let b = h11 * dt * m_in[d];
                let y = sample[k][d] - (h00 * p0[d] + h01 * p1[d]);
                aa += a * a;
                ab += a * b;
                bb += b * b;
                ay += a * y;
                by += b * y;
            }
        }
    }
    let r = cfg.tangent_ridge;
    let (aa, bb, ay, by) = (aa + r, bb + r, ay + r, by + r);
    let det = aa * bb - ab * ab;
    if det.abs() <= 1e-18 {
        return (1.0, 1.0);
    }
    // Clamped so a near-degenerate fit split cannot produce a wild tangent on held-out data.
    (((ay * bb - by * ab) / det).clamp(-2.0, 4.0), ((aa * by - ab * ay) / det).clamp(-2.0, 4.0))
}

/// Miss of removing `candidate` (on top of `removed`) from pathway `pi`, or `None` if it owns no knot there.
fn pathway_miss(p: &PathwaySamples, pi: usize, assignments: Option<&[Vec<usize>]>, removed: &HashSet<RemovalUnit>, candidate: RemovalUnit, cfg: &SimplifyConfig) -> Option<PathwayMiss> {
    let knots = &p.pathway.knots;
    let own: Vec<bool> = knots.iter().map(|&k| unit_owns(candidate, k, assignments)).collect();
    if !own.iter().any(|&o| o) {
        return None;
    }
    let mask: Vec<bool> = knots.iter().zip(&own).map(|(&k, &o)| o || removed.iter().any(|&u| unit_owns(u, k, assignments))).collect();
    // Affected span: every gap the candidate touches, including adjacent already-removed knots in that gap.
    let gaps: Vec<(usize, usize)> = runs(&mask).into_iter().filter(|&(a, b)| own[a..=b].iter().any(|&o| o)).collect();
    let span: Vec<usize> = gaps.iter().flat_map(|&(a, b)| a..=b).collect();
    let max_gap_len = gaps.iter().map(|&(a, b)| b - a + 1).max().unwrap_or(0);
    let survivors: Vec<usize> = (0..knots.len()).filter(|&k| !mask[k]).collect();
    let knot_t = p.knots();
    let surv_knots: Vec<f64> = survivors.iter().map(|&k| knot_t[k]).collect();
    // Gap tangent blends, keyed by the survivor index left of the gap; interior Hermite gaps only.
    let mut blends: HashMap<usize, (f64, f64)> = HashMap::new();
    if cfg.family == CurveFamily::CubicHermite && cfg.tangent_refit == TangentRefit::FitBlend && !p.fit_points.is_empty() {
        for &(a, b) in &gaps {
            if a > 0 && b + 1 < knots.len() {
                if let Some(left) = survivors.iter().position(|&k| k == a - 1) {
                    blends.insert(left, fit_gap_blend(p, &survivors, left, (a, b), cfg));
                }
            }
        }
    }
    let dim = p.dim();
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for sample in &p.held_points {
        let points: Vec<Vec<f64>> = survivors.iter().map(|&k| sample[k].clone()).collect();
        let (mut tin, mut tout) = default_catmull_rom_tangents(&surv_knots, &points);
        for (&left, &(alpha, beta)) in &blends {
            tout[left].iter_mut().for_each(|v| *v *= alpha);
            tin[left + 1].iter_mut().for_each(|v| *v *= beta);
        }
        let weights: Vec<f64> = survivors.iter().map(|&k| p.weights.get(k).copied().unwrap_or(1.0)).collect();
        let curve = (!survivors.is_empty()).then(|| FittedCurve::fit(cfg.family, surv_knots.clone(), points.clone(), Some((tin.clone(), tout.clone())), Some(weights)));
        for &k in &span {
            let t = knot_t[k];
            let pred: Vec<f64> = match (&curve, cfg.endpoint) {
                (None, _) => vec![0.0; dim],
                (Some(_), EndpointMode::TangentExtrapolate) if t < surv_knots[0] => (0..dim).map(|d| points[0][d] + (t - surv_knots[0]) * tin[0][d]).collect(),
                (Some(_), EndpointMode::TangentExtrapolate) if t > *surv_knots.last().unwrap() => {
                    let last = points.len() - 1;
                    (0..dim).map(|d| points[last][d] + (t - surv_knots[last]) * tout[last][d]).collect()
                }
                (Some(c), _) => c.eval(t),
            };
            for d in 0..dim {
                let diff = pred[d] - sample[k][d];
                num += diff * diff;
                den += sample[k][d] * sample[k][d];
            }
        }
    }
    // A span of exact zeros is missed by nothing; a nonzero miss against a zero span is unbounded, ordered last.
    let miss = if den > 1e-18 { num / den } else if num <= 1e-18 { 0.0 } else { f64::INFINITY };
    Some(PathwayMiss { pathway: pi, miss, span_knots: span.len(), max_gap_len })
}

fn score(pathways: &[PathwaySamples], assignments: Option<&[Vec<usize>]>, removed: &HashSet<RemovalUnit>, candidate: RemovalUnit, cfg: &SimplifyConfig, touched: Option<&[usize]>) -> RemovalScore {
    let per_pathway: Vec<PathwayMiss> = match touched {
        Some(idx) => idx.iter().filter_map(|&pi| pathway_miss(&pathways[pi], pi, assignments, removed, candidate, cfg)).collect(),
        None => pathways.iter().enumerate().filter_map(|(pi, p)| pathway_miss(p, pi, assignments, removed, candidate, cfg)).collect(),
    };
    let (mut control_points, mut layers) = (0usize, BTreeSet::new());
    for p in pathways {
        for &k in &p.pathway.knots {
            if unit_owns(candidate, k, assignments) {
                control_points += 1;
                layers.insert(k.layer);
            }
        }
    }
    let worst = per_pathway.iter().max_by(|a, b| a.miss.total_cmp(&b.miss));
    RemovalScore {
        unit: candidate,
        x_miss: worst.map_or(0.0, |w| w.miss),
        mean_miss: if per_pathway.is_empty() { 0.0 } else { per_pathway.iter().map(|m| m.miss).sum::<f64>() / per_pathway.len() as f64 },
        worst_pathway: worst.map(|w| w.pathway),
        pathways_touched: per_pathway.len(),
        control_points,
        layers: layers.into_iter().collect(),
        max_gap_len: per_pathway.iter().map(|m| m.max_gap_len).max().unwrap_or(0),
        per_pathway,
    }
}

/// Score removing `candidate` on top of the already-`removed` units, without building the whole hierarchy —
/// the live top-down simplification / elastic-recovery query. `assignments` is `assignments[layer][neuron] =
/// expert` (Stage 2B's partition) and is required iff any unit is an expert.
pub fn score_removal(pathways: &[PathwaySamples], assignments: Option<&[Vec<usize>]>, removed: &[RemovalUnit], candidate: RemovalUnit, cfg: &SimplifyConfig) -> Result<RemovalScore, SimplifyError> {
    let mut units: Vec<RemovalUnit> = removed.to_vec();
    units.push(candidate);
    validate(pathways, assignments, &units, cfg)?;
    Ok(score(pathways, assignments, &removed.iter().copied().collect(), candidate, cfg, None))
}

/// Candidate -> pathways it touches, so each greedy round scores only relevant pathways (hubs stay visible in
/// the score; untouched pathways are never scanned per candidate).
fn touched_index(pathways: &[PathwaySamples], assignments: Option<&[Vec<usize>]>, candidates: &[RemovalUnit]) -> HashMap<RemovalUnit, Vec<usize>> {
    let mut index: HashMap<RemovalUnit, Vec<usize>> = candidates.iter().map(|&c| (c, Vec::new())).collect();
    for (pi, p) in pathways.iter().enumerate() {
        let mut seen: HashSet<RemovalUnit> = HashSet::new();
        for &k in &p.pathway.knots {
            for unit in [RemovalUnit::Neuron(k)].into_iter().chain(expert_of(assignments, k).map(RemovalUnit::Expert)) {
                if index.contains_key(&unit) && seen.insert(unit) {
                    index.get_mut(&unit).unwrap().push(pi);
                }
            }
        }
    }
    index
}

/// Build $\mathcal{H}$ over `candidates`, offering `retrace` a pathway refresh during long removals when
/// [`SimplifyConfig::retrace_every`] / [`SimplifyConfig::retrace_gap`] say so. The hook returns a replacement
/// pathway set (re-traced against the surviving model) or `None` to keep the current one; assignments and the
/// candidate set are unchanged, and units the new pathways no longer touch score 0 thereafter.
pub fn build_hierarchy_with_retrace(
    mut pathways: Vec<PathwaySamples>,
    assignments: Option<&[Vec<usize>]>,
    candidates: &[RemovalUnit],
    cfg: &SimplifyConfig,
    retrace: &mut dyn FnMut(&RetraceContext<'_>) -> Option<Vec<PathwaySamples>>,
) -> Result<CurveMissHierarchy, SimplifyError> {
    let mut remaining: Vec<RemovalUnit> = candidates.to_vec();
    remaining.sort();
    remaining.dedup();
    validate(&pathways, assignments, &remaining, cfg)?;
    let total_pathways = pathways.len();
    let mut index = touched_index(&pathways, assignments, &remaining);
    let (mut entries, mut removed, mut retrace_events) = (Vec::with_capacity(remaining.len()), HashSet::new(), Vec::new());
    let mut envelope = 0.0f64;
    while !remaining.is_empty() {
        // Score every remaining candidate against the current removed set; smallest worst-case miss is removed
        // next. Deterministic tie-break: mean miss, then unit order.
        let scores: Vec<RemovalScore> = remaining.par_iter().map(|&c| score(&pathways, assignments, &removed, c, cfg, index.get(&c).map(Vec::as_slice))).collect();
        let best = scores.into_iter().min_by(|a, b| a.x_miss.total_cmp(&b.x_miss).then(a.mean_miss.total_cmp(&b.mean_miss)).then(a.unit.cmp(&b.unit))).unwrap();
        envelope = envelope.max(best.x_miss);
        let entry = RemovalEntry {
            unit: best.unit,
            x_miss: envelope,
            raw_x_miss: best.x_miss,
            mean_miss: best.mean_miss,
            worst_pathway: best.worst_pathway,
            pathways_touched: best.pathways_touched,
            control_points: best.control_points,
            layers: best.layers.clone(),
            max_gap_len: best.max_gap_len,
            hub_degree: best.hub_degree(pathways.len()),
            hub_ratio: best.hub_ratio(),
        };
        removed.insert(best.unit);
        remaining.retain(|&c| c != best.unit);
        entries.push(entry);
        let due = !remaining.is_empty()
            && (cfg.retrace_every.is_some_and(|n| entries.len() % n == 0) || cfg.retrace_gap.is_some_and(|g| best.max_gap_len >= g));
        if due {
            let ctx = RetraceContext { removed: &entries, remaining: &remaining, max_gap_len: best.max_gap_len };
            if let Some(fresh) = retrace(&ctx) {
                validate(&fresh, assignments, &remaining, cfg)?;
                retrace_events.push(RetraceEvent { after_removals: entries.len(), pathways_before: pathways.len(), pathways_after: fresh.len() });
                pathways = fresh;
                index = touched_index(&pathways, assignments, &remaining);
            }
        }
    }
    Ok(CurveMissHierarchy { entries, total_pathways, retrace_events })
}

/// Build $\mathcal{H}$ over `candidates` with no re-trace refresh.
pub fn build_hierarchy(pathways: Vec<PathwaySamples>, assignments: Option<&[Vec<usize>]>, candidates: &[RemovalUnit], cfg: &SimplifyConfig) -> Result<CurveMissHierarchy, SimplifyError> {
    build_hierarchy_with_retrace(pathways, assignments, candidates, cfg, &mut |_| None)
}

/// Build the whole-expert hierarchy: one candidate per expert in `assignments[layer][neuron] = expert`
/// (Stage 2B's ragged partition), including experts no pathway touches (scored 0, removed first).
pub fn build_expert_hierarchy(pathways: Vec<PathwaySamples>, assignments: &[Vec<usize>], cfg: &SimplifyConfig) -> Result<CurveMissHierarchy, SimplifyError> {
    let experts = assignments.iter().flatten().max().map_or(0, |&e| e + 1);
    let candidates: Vec<RemovalUnit> = (0..experts).map(RemovalUnit::Expert).collect();
    build_hierarchy(pathways, Some(assignments), &candidates, cfg)
}

/// Build the neuron-level hierarchy (init-level refinement) over `neurons`.
pub fn build_neuron_hierarchy(pathways: Vec<PathwaySamples>, neurons: &[NeuronId], cfg: &SimplifyConfig) -> Result<CurveMissHierarchy, SimplifyError> {
    let candidates: Vec<RemovalUnit> = neurons.iter().map(|&n| RemovalUnit::Neuron(n)).collect();
    build_hierarchy(pathways, None, &candidates, cfg)
}

#[cfg(test)]
mod stage3b_tests {
    use super::*;

    fn pathway(neuron: usize, layers: usize) -> NeuralPathway {
        NeuralPathway { knots: (0..layers).map(|layer| NeuronId { layer, neuron }).collect() }
    }

    /// One pathway, one held sample, 1-D points `f(layer)`; expert = layer (assignments built by caller).
    fn curve(neuron: usize, f: impl Fn(f64) -> f64, layers: usize) -> PathwaySamples {
        PathwaySamples::new(pathway(neuron, layers), vec![(0..layers).map(|l| vec![f(l as f64)]).collect()])
    }

    fn expert_per_layer(layers: usize, neurons: usize) -> Vec<Vec<usize>> {
        (0..layers).map(|l| vec![l; neurons]).collect()
    }

    #[test]
    fn linear_pathway_interior_experts_are_free_and_order_is_nested() {
        // p(t) = [t, 2t] on layers 0..5, two held samples (second scaled x3): widened-stencil Hermite refitting
        // reproduces a line exactly, so interior experts miss ~0 and the shortened end points go last.
        let held = vec![(0..5).map(|l| vec![l as f64, 2.0 * l as f64]).collect::<Vec<_>>(), (0..5).map(|l| vec![3.0 * l as f64, 6.0 * l as f64]).collect::<Vec<_>>()];
        let pathways = vec![PathwaySamples::new(pathway(0, 5), held)];
        let h = build_expert_hierarchy(pathways, &expert_per_layer(5, 1), &SimplifyConfig::default()).unwrap();
        assert_eq!(h.entries.len(), 5);
        assert!(h.entries.windows(2).all(|w| w[0].x_miss <= w[1].x_miss), "x_miss must be non-decreasing: {:?}", h.entries);
        assert!(h.entries[..3].iter().all(|e| e.raw_x_miss < 1e-12), "interior removals are exact: {:?}", h.entries);
        assert!(matches!(h.entries[4].unit, RemovalUnit::Expert(0) | RemovalUnit::Expert(4)));
        // Thresholding cuts at a prefix; active sets nest.
        let (removed, active) = (h.removed_at(0.0), h.active_at(0.0));
        assert_eq!(removed.len() + active.len(), 5);
        assert_eq!(h.prefix_removed(removed.len()), removed);
        assert_eq!(h.remaining_after(removed.len()), active);
        assert_eq!(h.x_miss_of(h.entries[0].unit), Some(h.entries[0].x_miss));
    }

    #[test]
    fn worst_pathway_scores_the_hub_not_the_mean() {
        // Two pathways share expert-per-layer; pathway 1 spikes at layer 2, so expert 2 is a hub: harmless on
        // pathway 0, damaging on pathway 1, and scored by that worst case rather than the mean.
        let smooth = curve(0, |t| t * t, 5);
        let mut spiky = curve(1, |t| t * t, 5);
        spiky.held_points[0][2] = vec![40.0];
        let assignments = expert_per_layer(5, 2);
        let score = score_removal(&[smooth.clone(), spiky.clone()], Some(&assignments), &[], RemovalUnit::Expert(2), &SimplifyConfig::default()).unwrap();
        assert_eq!(score.pathways_touched, 2);
        assert_eq!(score.control_points, 2);
        assert_eq!(score.worst_pathway, Some(1));
        assert!(score.x_miss > score.mean_miss && score.hub_ratio() > 1.5, "hub: {score:?}");
        assert!((score.hub_degree(2) - 1.0).abs() < 1e-12);
        assert_eq!(score.x_miss, score.per_pathway[1].miss, "scored by the worst pathway, not the mean");
        let h = build_expert_hierarchy(vec![smooth, spiky], &assignments, &SimplifyConfig::default()).unwrap();
        assert_ne!(h.entries[0].unit, RemovalUnit::Expert(2), "hub expert is not removed first: {:?}", h.order());
    }

    #[test]
    fn adjacent_already_removed_points_widen_the_gap_and_span() {
        // Removing layer 2 alone vs. with layer 1 already removed: the gap (and scored span) must include the
        // adjacent removed knot, and the wider gap misses more on a quadratic.
        let pathways = vec![curve(0, |t| t * t, 6)];
        let assignments = expert_per_layer(6, 1);
        let cfg = SimplifyConfig { tangent_refit: TangentRefit::Stencil, ..SimplifyConfig::default() };
        let alone = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(2), &cfg).unwrap();
        let widened = score_removal(&pathways, Some(&assignments), &[RemovalUnit::Expert(1)], RemovalUnit::Expert(2), &cfg).unwrap();
        assert_eq!(alone.per_pathway[0].span_knots, 1);
        assert_eq!(widened.per_pathway[0].span_knots, 2);
        assert_eq!(widened.max_gap_len, 2);
        assert!(widened.x_miss > alone.x_miss, "wider gap misses more: {alone:?} vs {widened:?}");
    }

    #[test]
    fn neuron_removal_touches_one_pathway_expert_removal_touches_all() {
        let pathways = vec![curve(0, |t| t * t, 5), curve(1, |t| t * t, 5)];
        let assignments = expert_per_layer(5, 2);
        let cfg = SimplifyConfig::default();
        let neuron = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Neuron(NeuronId { layer: 2, neuron: 0 }), &cfg).unwrap();
        assert_eq!((neuron.pathways_touched, neuron.control_points), (1, 1));
        let h = build_neuron_hierarchy(pathways, &[NeuronId { layer: 2, neuron: 0 }, NeuronId { layer: 0, neuron: 1 }], &cfg).unwrap();
        assert_eq!(h.entries.len(), 2);
        assert_eq!(h.entries[0].unit, RemovalUnit::Neuron(NeuronId { layer: 2, neuron: 0 }), "interior neuron before end-point neuron");
    }

    #[test]
    fn endpoint_shortening_vs_tangent_extrapolation() {
        // p(t) = t + 1: shortening predicts the removed first point by its surviving neighbour (miss exactly 1),
        // extrapolating the refitted end tangent recovers the line exactly.
        let pathways = vec![curve(0, |t| t + 1.0, 3)];
        let assignments = expert_per_layer(3, 1);
        let shorten = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(0), &SimplifyConfig::default()).unwrap();
        assert!((shorten.x_miss - 1.0).abs() < 1e-12, "shortened: {shorten:?}");
        let extrapolate = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(0), &SimplifyConfig { endpoint: EndpointMode::TangentExtrapolate, ..SimplifyConfig::default() }).unwrap();
        assert!(extrapolate.x_miss < 1e-12, "extrapolated: {extrapolate:?}");
        // Removing everything predicts zero everywhere: miss exactly 1.
        let all = score_removal(&pathways, Some(&assignments), &[RemovalUnit::Expert(0), RemovalUnit::Expert(1)], RemovalUnit::Expert(2), &SimplifyConfig::default()).unwrap();
        assert!((all.x_miss - 1.0).abs() < 1e-12, "all removed: {all:?}");
    }

    #[test]
    fn fit_blend_refit_never_worse_than_stencil_on_fit_distribution() {
        // Held = fit here, so the least-squares blend (prior alpha = beta = 1) cannot score worse than the
        // plain stencil tangents it generalises.
        let sample: Vec<Vec<f64>> = (0..6).map(|l| vec![(l as f64).powi(3) - 2.0 * l as f64]).collect();
        let pathways = vec![PathwaySamples::new(pathway(0, 6), vec![sample.clone()]).with_fit(vec![sample])];
        let assignments = expert_per_layer(6, 1);
        let stencil = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(2), &SimplifyConfig { tangent_refit: TangentRefit::Stencil, ..SimplifyConfig::default() }).unwrap();
        let blend = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(2), &SimplifyConfig::default()).unwrap();
        assert!(blend.x_miss <= stencil.x_miss + 1e-9, "blend {blend:?} vs stencil {stencil:?}");
    }

    #[test]
    fn splimes_and_curvo_families_score_and_retrace_hook_refreshes() {
        let pathways = vec![curve(0, |t| t * t, 6)];
        let assignments = expert_per_layer(6, 1);
        for family in [CurveFamily::PiecewisePoly { degree: 2 }, CurveFamily::QuadraticBSpline, CurveFamily::Nurbs { degree: 2 }] {
            let cfg = SimplifyConfig { family, ..SimplifyConfig::default() };
            let s = score_removal(&pathways, Some(&assignments), &[], RemovalUnit::Expert(2), &cfg).unwrap();
            assert!(s.x_miss.is_finite() && s.x_miss >= 0.0, "{family:?}: {s:?}");
        }
        // Re-trace offered after every 2 removals; the hook replaces the pathway set once and declines after.
        let cfg = SimplifyConfig { retrace_every: Some(2), ..SimplifyConfig::default() };
        let fresh = pathways.clone();
        let mut calls = 0;
        let h = build_hierarchy_with_retrace(pathways, Some(&assignments), &(0..6).map(RemovalUnit::Expert).collect::<Vec<_>>(), &cfg, &mut |ctx| {
            calls += 1;
            assert_eq!(ctx.removed.len() % 2, 0);
            (calls == 1).then(|| fresh.clone())
        })
        .unwrap();
        assert_eq!(h.entries.len(), 6);
        assert_eq!(h.retrace_events.len(), 1);
        assert_eq!(h.retrace_events[0].after_removals, 2);
        assert!(calls >= 2, "hook offered again after declining: {calls}");
    }

    #[test]
    fn shape_and_assignment_errors_are_reported() {
        let cfg = SimplifyConfig::default();
        let bad = vec![PathwaySamples::new(pathway(0, 3), vec![vec![vec![1.0], vec![2.0]]])];
        assert!(matches!(build_expert_hierarchy(bad, &expert_per_layer(3, 1), &cfg), Err(SimplifyError::Shape(_))));
        let good = vec![curve(0, |t| t, 3)];
        assert!(matches!(build_hierarchy(good.clone(), None, &[RemovalUnit::Expert(0)], &cfg), Err(SimplifyError::MissingAssignments)));
        assert!(matches!(build_hierarchy(good, Some(&expert_per_layer(3, 1)), &[], &cfg), Err(SimplifyError::Empty(_))));
        // An expert no pathway touches is free: scored 0 and removed first.
        let assignments = vec![vec![0], vec![1], vec![2], vec![9]];
        let h = build_expert_hierarchy(vec![curve(0, |t| t * t, 3)], &assignments, &cfg).unwrap();
        assert_eq!(h.entries[0].unit, RemovalUnit::Expert(3));
        assert_eq!(h.entries[0].x_miss, 0.0);
    }
}
