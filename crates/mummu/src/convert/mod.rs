//! Turning a dense model into a mixture of experts: the only way a dense
//! model's weights become something this crate runs.
//!
//! The experts follow paths through the whole model: splines fitted to how
//! each neuron's firing follows the neurons of every layer join neurons into
//! paths that cross all layers, and one router choice picks a path for every
//! layer of a block. The router and the experts are then trained together by
//! back-propagation against the whole model (its answers and its state after
//! every layer). An expert the router does not pick runs nothing.
//!
//! The reference this follows is the PyTorch experiment of 2026-12-26
//! (`any-model-to-moe.md` in the Tang session notes).

pub mod teacher;
pub mod whisper;
pub mod kokoro;
pub mod encoder;
pub mod rank;
pub mod angles;
pub mod corpus;
pub mod group;
pub mod hadamard;
pub mod learn;
pub mod train;
pub mod adjust;
pub mod simplify;
pub mod splines;
pub mod simplify;
pub mod trace;
pub mod util;
pub mod judge;
pub mod write;

use burn::tensor::Device;

/// How a model is split.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Experts a layer.
    pub experts: usize,
    /// Neurons of each layer every token runs.
    pub core: usize,
    /// Passages traced, tokens of each, and tokens sampled from each.
    pub passages: usize,
    pub seq: usize,
    pub at: usize,
    /// Candidates a curve may use, and the most it uses.
    pub near: usize,
    pub helpers: usize,
    pub seed: u64,
    /// Regroup along the splines after the first grouping (by firing).
    pub splines: bool,
    /// Fit the curves where each neuron moves the answers (gradients
    /// back-propagated through the whole model) instead of every token alike.
    pub backprop: bool,
    /// Steps of learning the grouping by back-propagation along the splines (0: none).
    pub learn: usize,
    /// Weight of the two angle-of-attack dimensions of each spline against the firing (0: firing only; on by default, user 2026-12-27: the goal is links between neurons, not the most separate experts).
    pub angles: f32,
}

impl Plan {
    /// The plan for feed-forward parts of `inter` neurons: 16 experts of a
    /// width that is a multiple of 16, and an always-on part of at least an
    /// eighth of the neurons.
    #[must_use]
    pub fn for_width(inter: usize) -> Self {
        let experts = 16;
        let mut core = (inter / 8).next_multiple_of(16);
        while (inter - core) % (experts * 16) != 0 {
            core += 16;
        }
        Self { experts, core, ..Self::default() }
    }
}

impl Default for Plan {
    fn default() -> Self {
        Self { experts: 14, core: 256, passages: 96, seq: 512, at: 128, near: 64, helpers: 16, seed: 3, splines: true, backprop: true, learn: 300, angles: 1.0 }
    }
}

/// The experts of `m`, grouped along spline paths, from text `ids`:
/// `group[layer][neuron]`, an expert or [`group::ALWAYS`].
#[must_use]
pub fn split(m: &teacher::Teacher, ids: &[i32], plan: &Plan, device: &Device) -> Vec<Vec<i32>> {
    let t0 = std::time::Instant::now();
    let runs = util::passages(ids, plan.seq, plan.passages, m.bos, &mut util::Rng::new(plan.seed));
    // Curves fitted where each neuron moves the answers: gradients back-propagated through the whole model.
    let ad = plan.backprop.then(|| m.on_autodiff());
    let t = trace::trace(m, ad.as_ref(), &runs, plan.at, plan.seed + 1);
    drop(ad);
    eprintln!("traced {} layers x {} neurons, {} tokens fitted, {} held out, {:.0}s", t.layers, t.inter, t.fit_tokens, t.held_tokens, t0.elapsed().as_secs_f32());
    split_traced(t, m.act, plan, device)
}

/// The grouping of what [`trace::trace`] (or a model's own tracing) saw:
/// splines through every layer, then learned. Every model goes through this.
#[must_use]
pub fn split_traced(t: trace::Traced, act: teacher::Act, plan: &Plan, device: &Device) -> Vec<Vec<i32>> {
    let t0 = std::time::Instant::now();
    if !plan.splines {
        let never: Vec<bool> = (0..t.total()).map(|i| { let l = t.fit[i * t.fit_tokens..(i + 1) * t.fit_tokens].iter().map(|v| v * v).sum::<f32>().sqrt() / (t.fit_tokens as f32).sqrt(); t.first[i] > 4.0 * l }).collect();
        return group::by_firing(&t, &never, plan.experts, plan.core, plan.seed + 4, device).0;
    }
    // One that fires far harder on a first token (over 4 times its usual) stands in for nobody, and always runs.
    let never: Vec<bool> = (0..t.total()).map(|i| { let l = t.fit[i * t.fit_tokens..(i + 1) * t.fit_tokens].iter().map(|v| v * v).sum::<f32>().sqrt() / (t.fit_tokens as f32).sqrt(); t.first[i] > 4.0 * l }).collect();
    // Splines of more dimensions: the angles of attack through gate and up besides the firing.
    let t = if plan.angles > 0.0 { angles::with_angles(t, act, [1.0, plan.angles, plan.angles]) } else { t };
    let mut p = splines::Patterns::new(&t.fit, t.fit_tokens, &t.held, t.held_tokens, device);
    if plan.backprop {
        p = p.weighted(&t.gfit, &t.gheld);
    }
    eprintln!("{} neurons fire far harder on a first token: always on", never.iter().filter(|&&v| v).count());
    let (g, prof) = group::by_firing(&t, &never, plan.experts, plan.core, plan.seed + 4, device);
    let every: Vec<usize> = (0..p.n).collect();
    let among: Vec<usize> = every.iter().copied().filter(|&i| !never[i]).collect();
    let near = p.near(&every, &among, plan.near);
    let may: Vec<bool> = never.iter().map(|v| !v).collect();
    let (shares, held) = p.fitted(&every, &near, &may, plan.helpers);
    let mut h = held.clone();
    h.sort_by(f32::total_cmp);
    eprintln!("curves for {} neurons; held on other text: median {:.1}%, 90th {:.1}%, {:.0}s", p.n, 100.0 * h[h.len() / 2], 100.0 * h[h.len() * 9 / 10], t0.elapsed().as_secs_f32());
    let g = group::by_splines(g, &prof, &near, &shares, plan.experts);
    drop(prof);
    drop(p);
    // Step 2: the grouping learned by back-propagation along the splines.
    let g = if plan.backprop && plan.learn > 0 { learn::learn(&t, g, &near, &shares, plan.experts, plan.learn, device) } else { g };
    eprintln!("grouped in {:.0}s", t0.elapsed().as_secs_f32());
    g
}
