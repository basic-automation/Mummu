//! What every neuron of every feed-forward layer fires on a sample of text:
//! the patterns the splines are fitted to.

use burn::tensor::{Device, Int, Tensor};

use super::corpus::{CalibrationCorpus, CalibrationStream, Passage, StreamConfig};
use super::teacher::{Act, Ffn, Teacher, Watch};
use super::util::{Rng, host, ints};

/// Patterns of every neuron (`layer * inter + i`), on tokens the splines are
/// fitted on and on tokens they are judged on.
pub struct Traced {
    pub layers: usize,
    /// The widest layer's neurons.
    pub inter: usize,
    /// Neurons of each layer (layers may differ: Kokoro's sites); a neuron's
    /// index is its layer's offset plus its place in the layer.
    pub units: Vec<usize>,
    /// `[neurons, fit tokens]`, row-major.
    pub fit: Vec<f32>,
    pub fit_tokens: usize,
    /// `[neurons, held tokens]`.
    pub held: Vec<f32>,
    pub held_tokens: usize,
    /// Mean |firing| on a passage's first token (BOS), per neuron.
    pub first: Vec<f32>,
    /// Length of each neuron's output weights (its column of `down`).
    pub down: Vec<f32>,
    /// How much the answers move with each neuron's firing on the same tokens
    /// (back-propagated through every later layer and the head): `[neurons,
    /// fit tokens]` and `[neurons, held tokens]`; empty unless asked for.
    pub gfit: Vec<f32>,
    pub gheld: Vec<f32>,
    /// The two ways in, on the same tokens: each neuron's gate and up
    /// pre-activations (`[neurons, tokens]`, fit and held), the length of the
    /// normed state that came in (`[layers, tokens]`), and the length of each
    /// neuron's gate and up weights (`[neurons]`). A spline's angle of attack
    /// at a neuron is the angle between the state and those weights.
    pub gate_fit: Vec<f32>,
    pub gate_held: Vec<f32>,
    pub up_fit: Vec<f32>,
    pub up_held: Vec<f32>,
    pub xlen_fit: Vec<f32>,
    pub xlen_held: Vec<f32>,
    pub gate_len: Vec<f32>,
    pub up_len: Vec<f32>,
}

/// Zero-probe [`Watch`] that attaches a differentiable zero tensor $z_l = \mathbf{0}$
/// to every site's post-activation firing $\tilde{f}_l = f_l + z_l$, so
/// $\left.\frac{\partial \mathcal{L}}{\partial z_l}\right|_{z_l=0} = \frac{\partial \mathcal{L}}{\partial f_l}$
/// is recovered without altering forward values.
#[derive(Default)]
pub struct ZeroProbe {
    probes: Vec<(usize, Tensor<3>)>,
}

impl ZeroProbe {
    #[must_use]
    pub fn new() -> Self {
        Self { probes: Vec::new() }
    }

    /// Recorded `(layer_index, zero_probe_tensor)` pairs in forward order.
    #[must_use]
    pub fn probes(&self) -> &[(usize, Tensor<3>)] {
        &self.probes
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.probes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }
}

impl Watch for ZeroProbe {
    fn nudge(&mut self, l: usize, fire: Tensor<3>) -> Tensor<3> {
        let z = Tensor::<3>::zeros(fire.dims(), &fire.device()).require_grad();
        self.probes.push((l, z.clone()));
        fire + z
    }
}

/// A model the tracing reads: feed-forward layers inside a body that turns
/// token ids into a final state.
pub trait Body {
    fn layers(&self) -> usize;
    /// The widest layer's neurons.
    fn inter(&self) -> usize;
    /// Layer `l`'s feed-forward weights (an ungated part repeats `up` as `gate`).
    fn ffn(&self, l: usize) -> Ffn;
    fn device(&self) -> &Device;
    /// The state after the last layer, `[1, t, width]`, telling `watch` what each layer fired.
    fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3>;
    /// Log-probabilities of the next token from a final state (a causal language model's head).
    fn head(&self, _x: Tensor<3>) -> Tensor<3> {
        panic!("this model has no next-token head: trace it with a readout")
    }
    /// The state before the first layer, when the body can run one layer at a
    /// time ([`Self::one_layer`]): then a readout's backward pass goes one layer
    /// at a time, holding one layer's graph on the card, not all of them.
    fn embed_ids(&self, _ids: &Tensor<2, Int>) -> Option<Tensor<3>> {
        None
    }
    /// Layer `l` of [`Self::body`] alone (only called when [`Self::embed_ids`] gives a state).
    fn one_layer<W: Watch>(&self, _l: usize, _x: Tensor<3>, _watch: &mut W) -> Tensor<3> {
        unreachable!("one_layer without embed_ids")
    }
    /// Sign-alignment mode for layer `l` (gated vs. symmetric ungated activations).
    fn activation_sign(&self, _l: usize) -> ActivationSign {
        ActivationSign::Gated
    }
    /// Number of neurons in layer `l` (defaults to [`Self::inter`]).
    fn units(&self, _l: usize) -> usize {
        self.inter()
    }
}

impl Body for Teacher {
    fn layers(&self) -> usize {
        Teacher::layers(self)
    }
    fn inter(&self) -> usize {
        self.inter
    }
    fn ffn(&self, l: usize) -> Ffn {
        Teacher::ffn(self, l)
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3> {
        Teacher::body(self, ids, watch)
    }
    fn head(&self, x: Tensor<3>) -> Tensor<3> {
        Teacher::head(self, x)
    }
    fn embed_ids(&self, ids: &Tensor<2, Int>) -> Option<Tensor<3>> {
        Some(Teacher::embed(self, ids))
    }
    fn one_layer<W: Watch>(&self, l: usize, x: Tensor<3>, watch: &mut W) -> Tensor<3> {
        Teacher::one_layer(self, l, x, watch)
    }
    fn activation_sign(&self, l: usize) -> ActivationSign {
        ActivationSign::from_act(self.act.at(l))
    }
}

/// What the gradients of a tracing measure.
pub enum Objective<'a> {
    /// The passage's answers: the log-likelihood of each next token.
    NextToken,
    /// One number per passage from its final state `[1, t, width]` (on the
    /// autodiff device): passage `i`'s share of a ranking objective, say.
    Readout(&'a dyn Fn(usize, Tensor<3>) -> Tensor<1>),
}

/// Per layer, the gradient of passage `i`'s objective by every neuron's
/// firing at tokens `at`: `[at, units]`.
fn sensitivity<M: Body>(ad: &M, plain: &Device, p: &[i32], at: &[i64], obj: &Objective, i: usize) -> Vec<Vec<f32>> {
    let task_obj = match obj {
        Objective::NextToken => TaskObjective::NextToken,
        Objective::Readout(f) => TaskObjective::Readout(*f),
    };
    zero_probe_sensitivity(ad, plain, p, at, &task_obj, i)
}

struct Keep {
    at: Vec<i64>,
    /// Per layer, the sampled tokens' normed states `[at, width]` (row-major,
    /// on the host: on the card they filled it), one entry a passage.
    xs: Vec<Vec<Vec<f32>>>,
    /// Per layer, the sampled tokens' firings `[at, inter]`, one entry a passage.
    kept: Vec<Vec<Vec<f32>>>,
    first: Vec<Vec<f32>>,
}

impl Watch for Keep {
    fn fired(&mut self, l: usize, _x: &Tensor<3>, fire: &Tensor<3>) {
        let [_, _, inter] = fire.dims();
        let f: Tensor<2> = fire.clone().squeeze_dim(0);
        let idx = ints(self.at.clone(), [self.at.len()], &f.device());
        self.xs[l].push(host(_x.clone().squeeze_dim::<2>(0).select(0, idx.clone()).no_grad()));
        self.kept[l].push(host(f.clone().select(0, idx)));
        let b = host(f.slice([0..1, 0..inter]).abs());
        for (s, v) in self.first[l].iter_mut().zip(b) {
            *s += v;
        }
    }
}

/// Trace `passages` (each BOS first) through `m`, `at` random tokens of each
/// (never the first); every fourth passage is only judged on.
#[must_use]
pub fn trace(m: &Teacher, ad: Option<&Teacher>, passages: &[Vec<i32>], at: usize, seed: u64) -> Traced {
    trace_with(m, ad, passages, at, seed, &Objective::NextToken, None)
}

/// [`trace`] of any [`Body`], with gradients (when `ad` is given) of
/// `objective`, and the passages judged on (not fitted) marked in `held`
/// (default: every fourth). A passage shorter than `at + 1` tokens gives
/// all its tokens but the first.
#[must_use]
pub fn trace_with<M: Body>(m: &M, ad: Option<&M>, passages: &[Vec<i32>], at: usize, seed: u64, objective: &Objective, held: Option<&[bool]>) -> Traced {
    let (layers, inter) = (m.layers(), m.inter());
    let mut rng = Rng::new(seed);
    let mut keep = Keep { at: Vec::new(), xs: vec![Vec::new(); layers], kept: vec![Vec::new(); layers], first: vec![vec![0.0; inter]; layers] };
    let mut sens: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    let mut counts = Vec::with_capacity(passages.len());
    for (pi, p) in passages.iter().enumerate() {
        let t = p.len();
        assert!(t >= 2, "passage {pi} has {t} tokens: a passage needs its first token and one more");
        keep.at = rng.order(t - 1).into_iter().take(at).map(|i| (i + 1) as i64).collect();
        counts.push(keep.at.len());
        let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], m.device());
        let _ = m.body(&ids, &mut keep);
        if let Some(ad) = ad {
            let s = sensitivity(ad, m.device(), p, &keep.at, objective, pi);
            for (l, v) in s.into_iter().enumerate() {
                sens[l].push(v);
            }
        }
        // Passages differ in length, so each leaves pool pages of new sizes:
        // hand them back (the 4B's trace filled the card in 8 passages).
        crate::backend::return_memory(m.device());
    }
    let held_of = |i: usize| held.map_or(i % 4 == 3, |h| h[i]);
    let fit_tokens: usize = counts.iter().enumerate().filter(|&(i, _)| !held_of(i)).map(|(_, c)| c).sum();
    let held_tokens: usize = counts.iter().enumerate().filter(|&(i, _)| held_of(i)).map(|(_, c)| c).sum();
    let neurons = layers * inter;
    let lay = |src: &Vec<Vec<Vec<f32>>>, width: usize| {
        let mut fit = vec![0.0f32; layers * width * fit_tokens];
        let mut held = vec![0.0f32; layers * width * held_tokens];
        for l in 0..layers {
            let (mut cf, mut ch) = (0, 0);
            for (i, k) in src[l].iter().enumerate() {
                let c = counts[i];
                let (dst, tokens, col) = if held_of(i) { (&mut held, held_tokens, &mut ch) } else { (&mut fit, fit_tokens, &mut cf) };
                for a in 0..c {
                    for n in 0..width {
                        dst[(l * width + n) * tokens + *col + a] = k[a * width + n];
                    }
                }
                *col += c;
            }
        }
        (fit, held)
    };
    let (fit, held) = lay(&keep.kept, inter);
    let (gfit, gheld) = if ad.is_some() { lay(&sens, inter) } else { (Vec::new(), Vec::new()) };
    // The two ways in: gate and up pre-activations, and the state's length.
    let (mut gsrc, mut usrc, mut lsrc): (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>) = (vec![Vec::new(); layers], vec![Vec::new(); layers], vec![Vec::new(); layers]);
    for l in 0..layers {
        let ffn = m.ffn(l);
        let width = ffn.gate.dims()[1];
        for xs in &keep.xs[l] {
            let xs = super::util::tensor(xs.clone(), [xs.len() / width, width], m.device());
            gsrc[l].push(host(xs.clone().matmul(ffn.gate.clone().transpose())));
            usrc[l].push(host(xs.clone().matmul(ffn.up.clone().transpose())));
            lsrc[l].push(host(xs.clone().powi_scalar(2).sum_dim(1).sqrt()));
        }
    }
    let (gate_fit, gate_held) = lay(&gsrc, inter);
    let (up_fit, up_held) = lay(&usrc, inter);
    let (xl_fit, xl_held) = lay(&lsrc, 1);
    let mut gate_len = Vec::with_capacity(neurons);
    let mut up_len = Vec::with_capacity(neurons);
    for l in 0..layers {
        // gate and up are [inter, width]: a neuron's input weights are its row.
        gate_len.extend(host(m.ffn(l).gate.clone().powi_scalar(2).sum_dim(1).sqrt()));
        up_len.extend(host(m.ffn(l).up.clone().powi_scalar(2).sum_dim(1).sqrt()));
    }
    let first = keep.first.into_iter().flatten().map(|v| v / passages.len() as f32).collect();
    let mut down = Vec::with_capacity(neurons);
    for l in 0..layers {
        // down is [width, inter]: a neuron's output weights are its column.
        let d = host(m.ffn(l).down.clone().powi_scalar(2).sum_dim(0).sqrt());
        down.extend(d);
    }
    Traced { layers, inter, units: vec![inter; layers], fit, fit_tokens, held, held_tokens, first, down, gfit, gheld, gate_fit, gate_held, up_fit, up_held, xlen_fit: xl_fit, xlen_held: xl_held, gate_len, up_len }
}

impl Traced {
    /// Save to `path` (raw little-endian), so the grouping can run in a
    /// process of its own: on the card, the trace's memory pool otherwise
    /// keeps the room the grouping needs.
    ///
    /// # Errors
    /// `path` cannot be written.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
        let us = |w: &mut std::io::BufWriter<std::fs::File>, v: usize| w.write_all(&(v as u64).to_le_bytes());
        us(&mut w, self.layers)?;
        us(&mut w, self.inter)?;
        us(&mut w, self.fit_tokens)?;
        us(&mut w, self.held_tokens)?;
        us(&mut w, self.units.len())?;
        for &u in &self.units {
            us(&mut w, u)?;
        }
        for v in self.vectors() {
            us(&mut w, v.len())?;
            for c in v.chunks(1 << 16) {
                let b: Vec<u8> = c.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&b)?;
            }
        }
        w.flush()
    }

    /// What [`Traced::save`] wrote.
    ///
    /// # Errors
    /// `path` cannot be read or is cut short.
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Read;
        let mut r = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut us = || -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let (layers, inter, fit_tokens, held_tokens, n) = (us()?, us()?, us()?, us()?, us()?);
        let units = (0..n).map(|_| us()).collect::<std::io::Result<Vec<_>>>()?;
        drop(us);
        let mut vec = || -> std::io::Result<Vec<f32>> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let len = u64::from_le_bytes(b) as usize;
            let mut bytes = vec![0u8; len * 4];
            r.read_exact(&mut bytes)?;
            Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let mut t = Self { layers, inter, units, fit: vec()?, fit_tokens, held: vec()?, held_tokens, first: vec()?, down: vec()?, gfit: vec()?, gheld: vec()?, gate_fit: vec()?, gate_held: vec()?, up_fit: vec()?, up_held: vec()?, xlen_fit: vec()?, xlen_held: vec()?, gate_len: vec()?, up_len: vec()? };
        t.units.shrink_to_fit();
        Ok(t)
    }

    /// Every vector, in the order [`Traced::save`] writes them.
    fn vectors(&self) -> [&Vec<f32>; 14] {
        [&self.fit, &self.held, &self.first, &self.down, &self.gfit, &self.gheld, &self.gate_fit, &self.gate_held, &self.up_fit, &self.up_held, &self.xlen_fit, &self.xlen_held, &self.gate_len, &self.up_len]
    }

    /// Where layer `l`'s neurons start.
    #[must_use]
    pub fn off(&self, l: usize) -> usize {
        self.units[..l].iter().sum()
    }

    /// Neurons in all.
    #[must_use]
    pub fn total(&self) -> usize {
        self.units.iter().sum()
    }

    /// The layer of each neuron.
    #[must_use]
    pub fn layer_of(&self) -> Vec<usize> {
        self.units.iter().enumerate().flat_map(|(l, &n)| std::iter::repeat_n(l, n)).collect()
    }
}


// ============================================================================
// AESB Stage 1: Convergence-driven streaming trace & zero-probe backprop
// ============================================================================

/// Task-specific objective $\mathcal{L}(p)$ differentiated by zero-probe backprop.
pub enum TaskObjective<'a> {
    /// Causal language model next-token log-likelihood.
    NextToken,
    /// Retrieval / ranking / embedding scalar readout loss on the final state `[1, t, width]`.
    Readout(&'a dyn Fn(usize, Tensor<3>) -> Tensor<1>),
    /// Speech transcript / acoustic loss (Whisper / Kokoro) on the final state `[1, t, width]`.
    SpeechAcoustic(&'a dyn Fn(usize, Tensor<3>) -> Tensor<1>),
}

impl<'a> From<&'a Objective<'a>> for TaskObjective<'a> {
    fn from(obj: &'a Objective<'a>) -> Self {
        match obj {
            Objective::NextToken => Self::NextToken,
            Objective::Readout(f) => Self::Readout(*f),
        }
    }
}

/// Compute per-layer zero-probe firing sensitivities
/// $\gamma_{l,i,s} = \left.\frac{\partial \mathcal{L}(p)}{\partial z_{l,i,s}}\right|_{z_l=0} = \frac{\partial \mathcal{L}(p)}{\partial f_{l,i,s}}$
/// at token positions `at`, returned as row-major `[at.len(), units_l]` per layer.
#[must_use]
pub fn zero_probe_sensitivity<M: Body>(
    ad: &M,
    plain: &Device,
    p: &[i32],
    at: &[i64],
    obj: &TaskObjective<'_>,
    passage_idx: usize,
) -> Vec<Vec<f32>> {
    let layers = ad.layers();
    if at.is_empty() || layers == 0 {
        return vec![Vec::new(); layers];
    }
    let t = p.len();
    let ids = ints(p.iter().map(|&v| i64::from(v)).collect(), [1, t], ad.device());

    let scalar_readout = match obj {
        TaskObjective::Readout(f) | TaskObjective::SpeechAcoustic(f) => Some(*f),
        TaskObjective::NextToken => None,
    };

    if let (Some(f), Some(x0)) = (scalar_readout, ad.embed_ids(&ids)) {
        // Layer-by-layer gradient checkpointing: keep only one layer's autodiff graph alive at a time.
        let idx = ints(at.to_vec(), [at.len()], plain);
        let mut xs = Vec::with_capacity(layers + 1);
        xs.push(x0);
        for l in 0..layers {
            let x = ad.one_layer(l, xs[l].clone(), &mut ());
            xs.push(x);
        }
        let xf = xs.pop().expect("final hidden state").require_grad();
        let g = f(passage_idx, xf.clone()).backward();
        let mut gx = xf.grad(&g).expect("readout gradient");
        let mut out = vec![Vec::new(); layers];
        for l in (0..layers).rev() {
            let xin = xs.pop().expect("layer input state").require_grad();
            let mut probe = ZeroProbe::new();
            let y = ad.one_layer(l, xin.clone(), &mut probe);
            let g = (y * Tensor::from_inner(gx)).sum().backward();
            let (_, z) = &probe.probes()[0];
            out[l] = host(
                z.grad(&g)
                    .expect("probe gradient")
                    .squeeze_dim::<2>(0)
                    .select(0, idx.clone()),
            );
            gx = xin.grad(&g).expect("state gradient");
        }
        return out;
    }

    let mut probe = ZeroProbe::new();
    let x = ad.body(&ids, &mut probe);
    let g = match obj {
        TaskObjective::NextToken => {
            // Compute dL/dx at the final state in 64-token chunks, then backprop through all layers once.
            let xd = Tensor::from_inner(x.clone().no_grad()).require_grad();
            let width = x.dims()[2];
            let mut gx = Tensor::<3>::zeros([1, t, width], plain);
            let mut i = 0;
            while i < t.saturating_sub(1) {
                let j = (i + 64).min(t - 1);
                let got = ad.head(xd.clone().slice([0..1, i..j, 0..width]));
                let next = ints(
                    p[i + 1..j + 1].iter().map(|&v| i64::from(v)).collect(),
                    [1, j - i, 1],
                    ad.device(),
                );
                let ll = got.gather(2, next).sum();
                let g_chunk = ll.backward();
                if let Some(d) = xd.grad(&g_chunk) {
                    gx = gx
                        + Tensor::<3>::zeros([1, t, width], plain).slice_assign(
                            [0..1, i..j, 0..width],
                            d.slice([0..1, i..j, 0..width]),
                        );
                }
                i = j;
            }
            (x * Tensor::from_inner(gx)).sum().backward()
        }
        TaskObjective::Readout(f) | TaskObjective::SpeechAcoustic(f) => {
            f(passage_idx, x).backward()
        }
    };

    let idx = ints(at.to_vec(), [at.len()], plain);
    let mut out = vec![Vec::new(); layers];
    for &(l, ref z) in probe.probes() {
        out[l] = host(
            z.grad(&g)
                .expect("probe gradient")
                .squeeze_dim::<2>(0)
                .select(0, idx.clone()),
        );
    }
    out
}

/// Per-token neuron importance $I_{l,i,s} = |f_{l,i,s} \cdot \gamma_{l,i,s}|$.
#[must_use]
#[inline]
pub fn token_importance(firing: f32, grad: f32) -> f32 {
    (firing * grad).abs()
}

/// Sign-alignment convention $\sigma_{l,i,s}$ preventing antipodal cancellation
/// in directional sufficient statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationSign {
    /// Gated activations (SiLU / GeGLU / GeluTanh): $\sigma_{l,i,s} = +1$.
    Gated,
    /// Symmetric ungated activations (Linear, Tanh, Gelu): $\sigma_{l,i,s} = \operatorname{sign}(u_{l,i,s})$.
    SymmetricUngated,
}

impl ActivationSign {
    /// Map a model [`Act`] to its sign-alignment mode.
    #[must_use]
    pub const fn from_act(act: Act) -> Self {
        if act.ungated() {
            Self::SymmetricUngated
        } else {
            Self::Gated
        }
    }

    /// Return $\sigma_{l,i,s} \in \{-1, +1\}$ for pre-activation `pre_act`.
    #[must_use]
    #[inline]
    pub const fn sign_of(self, pre_act: f32) -> f32 {
        match self {
            Self::Gated => 1.0,
            Self::SymmetricUngated => {
                if pre_act < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            }
        }
    }
}

/// Row-wise L2 normalization $\hat{x}_s = x_s / \|x_s\|_2$ for a row-major
/// `[rows, dim]` matrix. Near-zero rows remain zero.
#[must_use]
pub fn normalize_rows(x: &[f32], dim: usize) -> Vec<f32> {
    if dim == 0 || x.is_empty() {
        return Vec::new();
    }
    debug_assert_eq!(x.len() % dim, 0);
    let mut out = vec![0.0f32; x.len()];
    for (src, dst) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let norm_sq: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = (f64::from(s) * inv) as f32;
            }
        }
    }
    out
}

/// Candidate ancestor block-entry directional accumulator $\mu_{l,i}^{(l_0)}$
/// for Stage 3A adaptive `expert_route_block` boundary discovery.
#[derive(Debug, Clone)]
pub struct AncestorAccumulator {
    /// Ancestor block-entry layer index $l_0 < l$.
    pub entry_layer: usize,
    /// Importance- and sign-weighted sum of unit ancestor states `[units, dim]`, row-major.
    pub mu: Vec<f32>,
}

/// Compact $O(U_l \cdot d)$ streaming sufficient statistics for a single layer `l`.
#[derive(Debug, Clone)]
pub struct LayerStats {
    /// Layer index $l$.
    pub layer: usize,
    /// Number of neurons $U_l$ in this layer.
    pub units: usize,
    /// Hidden state dimension $d$.
    pub dim: usize,
    /// Sign-alignment convention $\sigma_{l,i,s}$.
    pub sign_mode: ActivationSign,
    /// Local entry directional accumulator $\mu_{l,i} = \sum_s I_{l,i,s}\,\sigma_{l,i,s}\,\hat{x}_{l,s}$,
    /// row-major `[units, dim]`.
    pub mu: Vec<f32>,
    /// Cumulative importance weight $S_{l,i} = \sum_s I_{l,i,s}$ per neuron `[units]`.
    pub total_importance: Vec<f64>,
    /// L2 norm $\|w^{\text{down}}_{l,i}\|_2$ of each neuron's output weight column `[units]`.
    pub down_norms: Vec<f32>,
    /// Candidate ancestor block-entry accumulators $\mu_{l,i}^{(l_0)}$ for $l_0 < l$.
    pub ancestors: Vec<AncestorAccumulator>,
    /// Number of tokens accumulated into this layer.
    pub tokens: usize,
}

impl LayerStats {
    /// Allocate zero-initialized streaming accumulators for layer `layer`.
    #[must_use]
    pub fn new(
        layer: usize,
        units: usize,
        dim: usize,
        sign_mode: ActivationSign,
        down_norms: Vec<f32>,
        ancestor_layers: &[usize],
    ) -> Self {
        assert_eq!(
            down_norms.len(),
            units,
            "down_norms length ({}) must equal units ({units})",
            down_norms.len()
        );
        let mut sorted_ancestors: Vec<usize> = ancestor_layers
            .iter()
            .copied()
            .filter(|&l0| l0 < layer)
            .collect();
        sorted_ancestors.sort_unstable();
        sorted_ancestors.dedup();
        let ancestors = sorted_ancestors
            .into_iter()
            .map(|entry_layer| AncestorAccumulator {
                entry_layer,
                mu: vec![0.0f32; units * dim],
            })
            .collect();
        Self {
            layer,
            units,
            dim,
            sign_mode,
            mu: vec![0.0f32; units * dim],
            total_importance: vec![0.0f64; units],
            down_norms,
            ancestors,
            tokens: 0,
        }
    }

    /// Accumulate a batch of `num_tokens` tokens into this layer's sufficient statistics.
    ///
    /// - `norm_x_local`: unit-normalized local entry states `[num_tokens, dim]`.
    /// - `norm_x_ancestors`: `(entry_layer, &[f32])` pairs of unit-normalized ancestor
    ///   entry states `[num_tokens, dim]`.
    /// - `importance`: per-token neuron importance $I_{l,i,s}$ `[num_tokens, units]`.
    /// - `signs`: per-token sign alignment $\sigma_{l,i,s}$ `[num_tokens, units]`.
    pub fn accumulate_tokens(
        &mut self,
        norm_x_local: &[f32],
        norm_x_ancestors: &[(usize, &[f32])],
        importance: &[f32],
        signs: &[f32],
        num_tokens: usize,
    ) {
        if num_tokens == 0 || self.units == 0 || self.dim == 0 {
            return;
        }
        assert_eq!(norm_x_local.len(), num_tokens * self.dim);
        assert_eq!(importance.len(), num_tokens * self.units);
        assert_eq!(signs.len(), num_tokens * self.units);

        let dim = self.dim;
        let units = self.units;

        for s in 0..num_tokens {
            let x_row = &norm_x_local[s * dim..(s + 1) * dim];
            let imp_row = &importance[s * units..(s + 1) * units];
            let sgn_row = &signs[s * units..(s + 1) * units];

            for i in 0..units {
                let imp = imp_row[i];
                if imp <= 0.0 || !imp.is_finite() {
                    continue;
                }
                self.total_importance[i] += f64::from(imp);
                let w = imp * sgn_row[i];
                let mu_row = &mut self.mu[i * dim..(i + 1) * dim];
                for (m, &xv) in mu_row.iter_mut().zip(x_row.iter()) {
                    *m += w * xv;
                }
            }

            for acc in &mut self.ancestors {
                if let Some(&(_, anc_x)) = norm_x_ancestors
                    .iter()
                    .find(|&&(l0, _)| l0 == acc.entry_layer)
                {
                    assert_eq!(anc_x.len(), num_tokens * dim);
                    let ax_row = &anc_x[s * dim..(s + 1) * dim];
                    for i in 0..units {
                        let imp = imp_row[i];
                        if imp <= 0.0 || !imp.is_finite() {
                            continue;
                        }
                        let w = imp * sgn_row[i];
                        let mu_row = &mut acc.mu[i * dim..(i + 1) * dim];
                        for (m, &xv) in mu_row.iter_mut().zip(ax_row.iter()) {
                            *m += w * xv;
                        }
                    }
                }
            }
        }
        self.tokens += num_tokens;
    }

    /// Merge another [`LayerStats`] for the same layer (associative streaming combine).
    pub fn merge(&mut self, other: &Self) {
        assert_eq!(self.layer, other.layer);
        assert_eq!(self.units, other.units);
        assert_eq!(self.dim, other.dim);
        for (a, &b) in self.mu.iter_mut().zip(&other.mu) {
            *a += b;
        }
        for (a, &b) in self.total_importance.iter_mut().zip(&other.total_importance) {
            *a += b;
        }
        for acc in &mut self.ancestors {
            if let Some(o_acc) = other.ancestors.iter().find(|a| a.entry_layer == acc.entry_layer) {
                for (a, &b) in acc.mu.iter_mut().zip(&o_acc.mu) {
                    *a += b;
                }
            }
        }
        self.tokens += other.tokens;
    }

    /// Euclidean norm $\|\mu_{l,i}\|_2$ of neuron `neuron`'s local accumulator.
    #[must_use]
    pub fn mu_norm(&self, neuron: usize) -> f64 {
        let row = &self.mu[neuron * self.dim..(neuron + 1) * self.dim];
        row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
    }

    /// Unit mean active direction $\bar{x}_{l,i} = \mu_{l,i} / \|\mu_{l,i}\|_2 \in S^{d-1}$.
    /// Returns `None` if $\|\mu_{l,i}\|_2 = 0$.
    #[must_use]
    pub fn mean_direction(&self, neuron: usize) -> Option<Vec<f32>> {
        unit_direction(&self.mu[neuron * self.dim..(neuron + 1) * self.dim])
    }

    /// von Mises–Fisher angular concentration $\kappa_{l,i} = \|\mu_{l,i}\|_2 / S_{l,i} \in [0, 1]$.
    #[must_use]
    pub fn concentration(&self, neuron: usize) -> f32 {
        let s = self.total_importance[neuron];
        if s <= 0.0 {
            return 0.0;
        }
        let k = self.mu_norm(neuron) / s;
        (k as f32).clamp(0.0, 1.0)
    }

    /// Unit mean active direction $\bar{x}_{l,i}^{(l_0)}$ against candidate ancestor layer `entry_layer`.
    #[must_use]
    pub fn ancestor_mean_direction(&self, entry_layer: usize, neuron: usize) -> Option<Vec<f32>> {
        if entry_layer == self.layer {
            return self.mean_direction(neuron);
        }
        let acc = self.ancestors.iter().find(|a| a.entry_layer == entry_layer)?;
        unit_direction(&acc.mu[neuron * self.dim..(neuron + 1) * self.dim])
    }

    /// von Mises–Fisher concentration $\kappa_{l,i}^{(l_0)}$ against candidate ancestor layer `entry_layer`.
    #[must_use]
    pub fn ancestor_concentration(&self, entry_layer: usize, neuron: usize) -> f32 {
        if entry_layer == self.layer {
            return self.concentration(neuron);
        }
        let s = self.total_importance[neuron];
        if s <= 0.0 {
            return 0.0;
        }
        let Some(acc) = self.ancestors.iter().find(|a| a.entry_layer == entry_layer) else {
            return 0.0;
        };
        let row = &acc.mu[neuron * self.dim..(neuron + 1) * self.dim];
        let norm = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        ((norm / s) as f32).clamp(0.0, 1.0)
    }

    /// Number of neurons with cumulative importance $S_{l,i} \ge \text{min\_importance}$.
    #[must_use]
    pub fn active_count(&self, min_importance: f64) -> usize {
        self.total_importance
            .iter()
            .filter(|&&s| s >= min_importance)
            .count()
    }
}

fn unit_direction(row: &[f32]) -> Option<Vec<f32>> {
    let norm_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return None;
    }
    let inv = 1.0 / norm;
    Some(row.iter().map(|&v| (f64::from(v) * inv) as f32).collect())
}

/// Whole-model $O(N \cdot d)$ streaming sufficient statistics produced by AESB Stage 1.
#[derive(Debug, Clone)]
pub struct StreamingStats {
    pub layers: Vec<LayerStats>,
    pub batches_processed: usize,
    pub passages_processed: usize,
    pub tokens_processed: usize,
    pub history: Vec<BatchConvergence>,
    pub converged: bool,
    /// Number of held-out validation passages strictly reserved in $\mathcal{V}$.
    pub validation_passages_reserved: usize,
}

impl StreamingStats {
    #[must_use]
    pub fn new(layers: Vec<LayerStats>, validation_passages_reserved: usize) -> Self {
        Self {
            layers,
            batches_processed: 0,
            passages_processed: 0,
            tokens_processed: 0,
            history: Vec::new(),
            converged: false,
            validation_passages_reserved,
        }
    }

    /// Total number of neurons $N = \sum_l U_l$ across all layers.
    #[must_use]
    pub fn total_neurons(&self) -> usize {
        self.layers.iter().map(|l| l.units).sum()
    }

    /// Mean active direction $\bar{x}_{l,i} \in S^{d-1}$ for neuron `(layer, neuron)`.
    #[must_use]
    pub fn mean_direction(&self, layer: usize, neuron: usize) -> Option<Vec<f32>> {
        self.layers.get(layer)?.mean_direction(neuron)
    }

    /// von Mises–Fisher concentration $\kappa_{l,i} \in [0, 1]$ for neuron `(layer, neuron)`.
    #[must_use]
    pub fn concentration(&self, layer: usize, neuron: usize) -> f32 {
        self.layers.get(layer).map_or(0.0, |l| l.concentration(neuron))
    }

    /// Cumulative importance $S_{l,i}$ for neuron `(layer, neuron)`.
    #[must_use]
    pub fn importance(&self, layer: usize, neuron: usize) -> f64 {
        self.layers
            .get(layer)
            .and_then(|l| l.total_importance.get(neuron).copied())
            .unwrap_or(0.0)
    }

    /// Output weight norm $\|w^{\text{down}}_{l,i}\|_2$ for neuron `(layer, neuron)`.
    #[must_use]
    pub fn down_norm(&self, layer: usize, neuron: usize) -> f32 {
        self.layers
            .get(layer)
            .and_then(|l| l.down_norms.get(neuron).copied())
            .unwrap_or(0.0)
    }

    /// Most recent batch convergence snapshot, if any batch was processed.
    #[must_use]
    pub fn latest_convergence(&self) -> Option<&BatchConvergence> {
        self.history.last()
    }
}

/// Stopping thresholds for AESB Stage 1 natural convergence detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvergenceConfig {
    /// Median angular drift threshold $\epsilon_\theta$ in radians (default: `0.01`).
    pub epsilon_theta: f32,
    /// Tentative cluster assignment flip-rate threshold $\epsilon_{\text{flip}}$ (default: `0.002` = 0.2%).
    pub epsilon_flip: f32,
    /// Number of consecutive batches below both thresholds required to stop (default: `2`).
    pub consecutive_batches: usize,
    /// Hard upper bound on streaming batches (default: `64`).
    pub max_batches: usize,
    /// Number of tentative directional prototypes per layer for measuring flip rate (default: `16`).
    pub num_prototypes: usize,
    /// Minimum cumulative importance $S_{l,i}$ for a neuron to count as active (default: `1e-12`).
    pub min_importance: f64,
}

impl Default for ConvergenceConfig {
    fn default() -> Self {
        Self {
            epsilon_theta: 0.01,
            epsilon_flip: 0.002,
            consecutive_batches: 2,
            max_batches: 64,
            num_prototypes: 16,
            min_importance: 1e-12,
        }
    }
}

/// Per-batch convergence telemetry emitted after each streaming batch $b$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchConvergence {
    /// 1-indexed batch number $b$.
    pub batch: usize,
    /// Passages processed in this batch.
    pub passages_in_batch: usize,
    /// Tokens accumulated in this batch.
    pub tokens_in_batch: usize,
    /// Number of active neurons compared against batch $b - 1$ (or active in batch 1).
    pub active_neurons: usize,
    /// Median angular drift $\delta^{(b)} = \operatorname{median}_{l,i} \arccos(\operatorname{clip}(\langle \bar{x}_{l,i}^{(b)}, \bar{x}_{l,i}^{(b-1)} \rangle, -1, 1))$.
    pub median_angular_drift: f32,
    /// Fraction of compared active neurons whose nearest tentative prototype changed between $b - 1$ and $b$.
    pub flip_rate: f32,
    /// Consecutive batches so far satisfying $\delta^{(b)} < \epsilon_\theta$ and $\text{flip\_rate} < \epsilon_{\text{flip}}$.
    pub consecutive_below: usize,
    /// Whether natural convergence stopping criteria are met.
    pub should_stop: bool,
}

/// Stateful convergence monitor tracking per-neuron angular drift $\delta^{(b)}$
/// and tentative prototype assignment flip rate across streaming batches.
#[derive(Debug, Clone)]
pub struct ConvergenceMonitor {
    config: ConvergenceConfig,
    batches_seen: usize,
    consecutive_below: usize,
    prev_dirs: Vec<Vec<Option<Vec<f32>>>>,
    prev_assign: Vec<Vec<Option<usize>>>,
    prototypes: Vec<Vec<Vec<f32>>>,
}

impl ConvergenceMonitor {
    #[must_use]
    pub fn new(config: ConvergenceConfig) -> Self {
        Self {
            config,
            batches_seen: 0,
            consecutive_below: 0,
            prev_dirs: Vec::new(),
            prev_assign: Vec::new(),
            prototypes: Vec::new(),
        }
    }

    /// Observe accumulated [`StreamingStats`] after batch $b$, returning the
    /// batch's convergence diagnostics and stopping decision.
    pub fn observe(
        &mut self,
        stats: &StreamingStats,
        passages_in_batch: usize,
        tokens_in_batch: usize,
    ) -> BatchConvergence {
        self.batches_seen += 1;
        let num_layers = stats.layers.len();

        if self.prototypes.len() != num_layers {
            self.prototypes = vec![Vec::new(); num_layers];
        }

        let mut curr_dirs: Vec<Vec<Option<Vec<f32>>>> = Vec::with_capacity(num_layers);
        let mut curr_assign: Vec<Vec<Option<usize>>> = Vec::with_capacity(num_layers);
        let mut total_active = 0usize;

        for (l, layer) in stats.layers.iter().enumerate() {
            let mut layer_dirs = Vec::with_capacity(layer.units);
            let mut active_indices = Vec::new();
            for i in 0..layer.units {
                if layer.total_importance[i] >= self.config.min_importance
                    && let Some(dir) = layer.mean_direction(i)
                {
                    active_indices.push(i);
                    layer_dirs.push(Some(dir));
                    total_active += 1;
                } else {
                    layer_dirs.push(None);
                }
            }

            if self.prototypes[l].is_empty() && !active_indices.is_empty() && self.config.num_prototypes > 0 {
                self.prototypes[l] = init_spherical_prototypes(
                    &layer_dirs,
                    &layer.total_importance,
                    &active_indices,
                    self.config.num_prototypes,
                );
            }

            let mut layer_assign = vec![None; layer.units];
            if !self.prototypes[l].is_empty() {
                for &i in &active_indices {
                    if let Some(ref dir) = layer_dirs[i] {
                        layer_assign[i] = Some(nearest_prototype(dir, &self.prototypes[l]));
                    }
                }
            }

            curr_dirs.push(layer_dirs);
            curr_assign.push(layer_assign);
        }

        let (median_angular_drift, flip_rate, compared) = if self.prev_dirs.len() == num_layers {
            let mut drifts = Vec::with_capacity(total_active);
            let mut flips = 0usize;
            let mut compared_assign = 0usize;

            for l in 0..num_layers {
                let units = curr_dirs[l].len().min(self.prev_dirs[l].len());
                for i in 0..units {
                    if let (Some(curr), Some(prev)) = (&curr_dirs[l][i], &self.prev_dirs[l][i]) {
                        drifts.push(angular_distance(curr, prev));
                        if let (Some(ca), Some(pa)) = (curr_assign[l][i], self.prev_assign[l][i]) {
                            compared_assign += 1;
                            if ca != pa {
                                flips += 1;
                            }
                        }
                    }
                }
            }

            let compared = drifts.len();
            let med = if drifts.is_empty() {
                std::f32::consts::PI
            } else {
                median_f32(&mut drifts)
            };
            let fr = if compared_assign == 0 {
                0.0
            } else {
                flips as f32 / compared_assign as f32
            };
            (med, fr, compared)
        } else {
            (std::f32::consts::PI, 1.0, 0)
        };

        let below = compared > 0
            && median_angular_drift < self.config.epsilon_theta
            && flip_rate < self.config.epsilon_flip;

        if below {
            self.consecutive_below += 1;
        } else {
            self.consecutive_below = 0;
        }

        let required = self.config.consecutive_batches.max(1);
        let should_stop = self.consecutive_below >= required;

        self.prev_dirs = curr_dirs;
        self.prev_assign = curr_assign;

        BatchConvergence {
            batch: self.batches_seen,
            passages_in_batch,
            tokens_in_batch,
            active_neurons: if compared > 0 { compared } else { total_active },
            median_angular_drift,
            flip_rate,
            consecutive_below: self.consecutive_below,
            should_stop,
        }
    }
}

/// Geodesic angle $\arccos(\operatorname{clip}(\langle a, b \rangle, -1, 1))$ in radians.
#[must_use]
fn angular_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum();
    dot.clamp(-1.0, 1.0).acos() as f32
}

/// Exact median of a non-empty `f32` slice.
fn median_f32(values: &mut [f32]) -> f32 {
    values.sort_by(f32::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Deterministically seed up to `k` unit prototypes via farthest-point selection
/// followed by 2 spherical k-means Lloyd refinement steps.
fn init_spherical_prototypes(
    dirs: &[Option<Vec<f32>>],
    importance: &[f64],
    active: &[usize],
    k: usize,
) -> Vec<Vec<f32>> {
    let target = k.min(active.len());
    if target == 0 {
        return Vec::new();
    }

    // First prototype: highest-importance active neuron (tie-broken by index).
    let first = *active
        .iter()
        .max_by(|&&a, &&b| importance[a].total_cmp(&importance[b]).then_with(|| b.cmp(&a)))
        .expect("non-empty active");

    let mut protos = Vec::with_capacity(target);
    protos.push(dirs[first].as_ref().expect("active direction").clone());

    // Remaining prototypes: greedy farthest-point on the unit sphere.
    while protos.len() < target {
        let mut best_idx = None;
        let mut best_max_sim = f64::INFINITY;
        for &idx in active {
            let Some(ref d) = dirs[idx] else {
                continue;
            };
            let max_sim = protos
                .iter()
                .map(|p| dot_f64(d, p))
                .fold(f64::NEG_INFINITY, f64::max);
            if max_sim < best_max_sim {
                best_max_sim = max_sim;
                best_idx = Some(idx);
            }
        }
        let Some(chosen) = best_idx else {
            break;
        };
        protos.push(dirs[chosen].as_ref().expect("active direction").clone());
    }

    // 2 deterministic Lloyd spherical k-means iterations.
    let dim = protos[0].len();
    for _ in 0..2 {
        let mut sums = vec![vec![0.0f64; dim]; protos.len()];
        let mut counts = vec![0usize; protos.len()];
        for &idx in active {
            if let Some(ref d) = dirs[idx] {
                let c = nearest_prototype(d, &protos);
                counts[c] += 1;
                for (s, &v) in sums[c].iter_mut().zip(d.iter()) {
                    *s += f64::from(v);
                }
            }
        }
        for (p, (sum, count)) in protos.iter_mut().zip(sums.into_iter().zip(counts)) {
            if count > 0 {
                let norm = sum.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    for (pv, sv) in p.iter_mut().zip(sum) {
                        *pv = (sv / norm) as f32;
                    }
                }
            }
        }
    }

    protos
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

#[inline]
fn nearest_prototype(dir: &[f32], protos: &[Vec<f32>]) -> usize {
    let mut best = 0usize;
    let mut best_sim = f64::NEG_INFINITY;
    for (idx, p) in protos.iter().enumerate() {
        let sim = dot_f64(dir, p);
        if sim > best_sim {
            best_sim = sim;
            best = idx;
        }
    }
    best
}

/// Configuration for AESB Stage 1 convergence-driven streaming trace.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingTraceConfig {
    /// Calibration corpus batching and train/validation split configuration.
    pub stream: StreamConfig,
    /// Natural convergence stopping thresholds.
    pub convergence: ConvergenceConfig,
    /// Maximum tokens sampled per passage (default: `128`).
    pub tokens_per_passage: usize,
    /// Maximum sequence length per tokenized passage; `0` means unlimited (default: `512`).
    pub max_seq_len: usize,
    /// Skip token index 0 (BOS) when sampling token positions (default: `true`).
    pub skip_first_token: bool,
    /// Candidate ancestor layer offsets $l - l_0$ tracked for Stage 3A adaptive
    /// block-boundary discovery (default: `[1, 2, 4]`).
    pub ancestor_offsets: Vec<usize>,
    /// Deterministic PRNG seed for token sampling within each passage.
    pub seed: u64,
}

impl Default for StreamingTraceConfig {
    fn default() -> Self {
        Self {
            stream: StreamConfig::default(),
            convergence: ConvergenceConfig::default(),
            tokens_per_passage: 128,
            max_seq_len: 512,
            skip_first_token: true,
            ancestor_offsets: vec![1, 2, 4],
            seed: super::corpus::DEFAULT_SEED,
        }
    }
}

/// Output of [`trace_streaming`]: compact $O(N \cdot d)$ sufficient statistics
/// alongside the strictly untouched validation stream ($\mathcal{V}$).
pub struct StreamingTraceResult {
    pub stats: StreamingStats,
    pub validation_stream: CalibrationStream,
}

struct StreamingWatch {
    at: Vec<i64>,
    xs: Vec<Vec<f32>>,
    fires: Vec<Vec<f32>>,
}

impl StreamingWatch {
    fn new(layers: usize, at: Vec<i64>) -> Self {
        Self {
            at,
            xs: vec![Vec::new(); layers],
            fires: vec![Vec::new(); layers],
        }
    }
}

impl Watch for StreamingWatch {
    fn fired(&mut self, l: usize, x: &Tensor<3>, fire: &Tensor<3>) {
        if self.at.is_empty() {
            return;
        }
        let f: Tensor<2> = fire.clone().squeeze_dim(0);
        let idx = ints(self.at.clone(), [self.at.len()], &f.device());
        self.xs[l] = host(
            x.clone()
                .squeeze_dim::<2>(0)
                .select(0, idx.clone())
                .no_grad(),
        );
        self.fires[l] = host(f.select(0, idx));
    }
}

/// Run AESB Stage 1 convergence-driven streaming trace over a [`CalibrationCorpus`],
/// keeping `corpus.validation_stream(config.stream)` ($\mathcal{V}$) strictly separate
/// and untouched.
#[must_use]
pub fn trace_streaming<M, F>(
    model: &M,
    ad: &M,
    corpus: &CalibrationCorpus,
    tokenize: F,
    objective: &TaskObjective<'_>,
    config: &StreamingTraceConfig,
) -> StreamingTraceResult
where
    M: Body,
    F: Fn(&Passage) -> Vec<i32>,
{
    let train_stream = corpus.train_stream(config.stream);
    let validation_stream = corpus.validation_stream(config.stream);
    let val_reserved = validation_stream.total_passages();
    let mut stats = trace_stream(model, ad, train_stream, tokenize, objective, config);
    stats.validation_passages_reserved = val_reserved;
    StreamingTraceResult {
        stats,
        validation_stream,
    }
}

/// Stream batches from `train_stream` through `model` and `ad` until natural
/// convergence (or `config.convergence.max_batches` / stream exhaustion).
#[must_use]
pub fn trace_stream<M, F>(
    model: &M,
    ad: &M,
    train_stream: CalibrationStream,
    tokenize: F,
    objective: &TaskObjective<'_>,
    config: &StreamingTraceConfig,
) -> StreamingStats
where
    M: Body,
    F: Fn(&Passage) -> Vec<i32>,
{
    let num_layers = model.layers();
    let mut layer_stats = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let ffn = model.ffn(l);
        let [units, dim] = ffn.up.dims();
        let down_norms = host(ffn.down.clone().powi_scalar(2).sum_dim(0).sqrt());
        let ancestor_layers: Vec<usize> = config
            .ancestor_offsets
            .iter()
            .filter_map(|&off| if off > 0 && l >= off { Some(l - off) } else { None })
            .collect();
        layer_stats.push(LayerStats::new(
            l,
            units,
            dim,
            model.activation_sign(l),
            down_norms,
            &ancestor_layers,
        ));
    }

    let mut stats = StreamingStats::new(layer_stats, 0);
    let mut monitor = ConvergenceMonitor::new(config.convergence);
    let mut rng = Rng::new(config.seed);
    let mut global_passage_idx = 0usize;

    for batch in train_stream {
        if stats.batches_processed >= config.convergence.max_batches {
            break;
        }
        let mut batch_passages = 0usize;
        let mut batch_tokens = 0usize;

        for passage in &batch {
            let mut ids_vec = tokenize(passage);
            if config.max_seq_len > 0 && ids_vec.len() > config.max_seq_len {
                ids_vec.truncate(config.max_seq_len);
            }
            let t = ids_vec.len();
            if t < 2 {
                continue;
            }

            let start = usize::from(config.skip_first_token);
            let avail = t.saturating_sub(start);
            if avail == 0 {
                continue;
            }
            let sample_count = config.tokens_per_passage.max(1).min(avail);
            let at: Vec<i64> = rng
                .order(avail)
                .into_iter()
                .take(sample_count)
                .map(|i| (i + start) as i64)
                .collect();
            let num_tokens = at.len();

            let ids = ints(
                ids_vec.iter().map(|&v| i64::from(v)).collect(),
                [1, t],
                model.device(),
            );
            let mut watch = StreamingWatch::new(num_layers, at.clone());
            let _ = model.body(&ids, &mut watch);

            let grads = zero_probe_sensitivity(
                ad,
                model.device(),
                &ids_vec,
                &at,
                objective,
                global_passage_idx,
            );

            // Pre-normalize each layer's local entry states once so ancestor lookups are O(1).
            let norm_xs: Vec<Vec<f32>> = (0..num_layers)
                .map(|l| normalize_rows(&watch.xs[l], stats.layers[l].dim))
                .collect();

            for l in 0..num_layers {
                let units = stats.layers[l].units;
                let dim = stats.layers[l].dim;
                let sign_mode = stats.layers[l].sign_mode;

                let importance: Vec<f32> = watch.fires[l]
                    .iter()
                    .zip(grads[l].iter())
                    .map(|(&f, &g)| token_importance(f, g))
                    .collect();

                let signs: Vec<f32> = match sign_mode {
                    ActivationSign::Gated => vec![1.0f32; num_tokens * units],
                    ActivationSign::SymmetricUngated => {
                        let ffn = model.ffn(l);
                        let x_t = super::util::tensor(
                            watch.xs[l].clone(),
                            [num_tokens, dim],
                            model.device(),
                        );
                        let u_pre = host(x_t.matmul(ffn.up.clone().transpose()));
                        u_pre.into_iter().map(|u| sign_mode.sign_of(u)).collect()
                    }
                };

                let anc_slices: Vec<(usize, &[f32])> = stats.layers[l]
                    .ancestors
                    .iter()
                    .filter(|a| stats.layers[a.entry_layer].dim == dim)
                    .map(|a| (a.entry_layer, norm_xs[a.entry_layer].as_slice()))
                    .collect();

                stats.layers[l].accumulate_tokens(
                    &norm_xs[l],
                    &anc_slices,
                    &importance,
                    &signs,
                    num_tokens,
                );
            }

            crate::backend::return_memory(model.device());
            batch_passages += 1;
            batch_tokens += num_tokens;
            global_passage_idx += 1;
        }

        if batch_passages == 0 {
            continue;
        }

        stats.batches_processed += 1;
        stats.passages_processed += batch_passages;
        stats.tokens_processed += batch_tokens;

        let conv = monitor.observe(&stats, batch_passages, batch_tokens);
        let stop = conv.should_stop;
        stats.history.push(conv);
        if stop {
            stats.converged = true;
            break;
        }
    }

    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::corpus::{CalibrationCorpus, CorpusSource, Domain, Passage, are_disjoint};
    use burn::tensor::{TensorData, activation};

    /// Minimal deterministic 2-layer synthetic `Body` for CPU autodiff testing.
    struct ToyBody {
        embed: Tensor<2>, // [vocab, dim]
        ffns: Vec<Ffn>,
        head: Tensor<2>, // [vocab, dim]
        act: Act,
        use_embed_ids: bool,
        device: Device,
    }

    impl ToyBody {
        fn new(vocab: usize, dim: usize, inter: usize, layers: usize, act: Act, use_embed_ids: bool, device: &Device) -> Self {
            let mut rng = Rng::new(0x1234_5678);
            let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        let u = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
                        ((u * 2.0 - 1.0) as f32) * scale
                    })
                    .collect()
            };
            let embed = Tensor::from_data(TensorData::new(rand_vec(vocab * dim, 0.5), [vocab, dim]), device);
            let head = Tensor::from_data(TensorData::new(rand_vec(vocab * dim, 0.5), [vocab, dim]), device);
            let ffns = (0..layers)
                .map(|_| {
                    let gate = Tensor::from_data(TensorData::new(rand_vec(inter * dim, 0.4), [inter, dim]), device);
                    let up = Tensor::from_data(TensorData::new(rand_vec(inter * dim, 0.4), [inter, dim]), device);
                    let down = Tensor::from_data(TensorData::new(rand_vec(dim * inter, 0.4), [dim, inter]), device);
                    Ffn { gate, up, down }
                })
                .collect();
            Self {
                embed,
                ffns,
                head,
                act,
                use_embed_ids,
                device: device.clone(),
            }
        }

        fn on_autodiff(&self) -> Self {
            let a = |t: &Tensor<2>| Tensor::from_inner(t.clone());
            Self {
                embed: a(&self.embed),
                ffns: self
                    .ffns
                    .iter()
                    .map(|f| Ffn {
                        gate: a(&f.gate),
                        up: a(&f.up),
                        down: a(&f.down),
                    })
                    .collect(),
                head: a(&self.head),
                act: self.act,
                use_embed_ids: self.use_embed_ids,
                device: self.device.clone().autodiff(),
            }
        }

        fn run_layer<W: Watch>(&self, l: usize, x: Tensor<3>, watch: &mut W) -> Tensor<3> {
            let ffn = &self.ffns[l];
            let up = x.clone().matmul(ffn.up.clone().transpose().unsqueeze());
            let fire = if self.act.ungated() {
                self.act.apply(up)
            } else {
                let gate = x.clone().matmul(ffn.gate.clone().transpose().unsqueeze());
                self.act.apply(gate) * up
            };
            let nudged = watch.nudge(l, fire);
            watch.fired(l, &x, &nudged);
            let out = x + nudged.matmul(ffn.down.clone().transpose().unsqueeze());
            watch.after(l, &out);
            out
        }

        fn embed_tokens(&self, ids: &Tensor<2, Int>) -> Tensor<3> {
            let [n, t] = ids.dims();
            let dim = self.embed.dims()[1];
            self.embed
                .clone()
                .select(0, ids.clone().reshape([n * t]))
                .reshape([n, t, dim])
        }
    }

    impl Body for ToyBody {
        fn layers(&self) -> usize {
            self.ffns.len()
        }
        fn inter(&self) -> usize {
            self.ffns[0].up.dims()[0]
        }
        fn ffn(&self, l: usize) -> Ffn {
            self.ffns[l].clone()
        }
        fn device(&self) -> &Device {
            &self.device
        }
        fn body<W: Watch>(&self, ids: &Tensor<2, Int>, watch: &mut W) -> Tensor<3> {
            let mut x = self.embed_tokens(ids);
            for l in 0..self.layers() {
                x = self.run_layer(l, x, watch);
            }
            x
        }
        fn head(&self, x: Tensor<3>) -> Tensor<3> {
            let logits = x.matmul(self.head.clone().transpose().unsqueeze());
            activation::log_softmax(logits, 2)
        }
        fn embed_ids(&self, ids: &Tensor<2, Int>) -> Option<Tensor<3>> {
            self.use_embed_ids.then(|| self.embed_tokens(ids))
        }
        fn one_layer<W: Watch>(&self, l: usize, x: Tensor<3>, watch: &mut W) -> Tensor<3> {
            self.run_layer(l, x, watch)
        }
        fn activation_sign(&self, l: usize) -> ActivationSign {
            ActivationSign::from_act(self.act.at(l))
        }
    }

    /// Watch that injects a scalar perturbation `eps` at `(target_layer, target_pos, target_neuron)`.
    struct PerturbWatch {
        target_layer: usize,
        target_pos: usize,
        target_neuron: usize,
        eps: f32,
    }

    impl Watch for PerturbWatch {
        fn nudge(&mut self, l: usize, fire: Tensor<3>) -> Tensor<3> {
            if l != self.target_layer {
                return fire;
            }
            let [n, t, inter] = fire.dims();
            let mut delta = vec![0.0f32; n * t * inter];
            delta[self.target_pos * inter + self.target_neuron] = self.eps;
            let dev = fire.device();
            fire + Tensor::from_data(TensorData::new(delta, [n, t, inter]), &dev)
        }
    }

    #[test]
    fn zero_probe_recovers_exact_gradients_next_token() {
        let dev = Device::flex();
        let model = ToyBody::new(16, 6, 8, 2, Act::Silu, false, &dev);
        let ad = model.on_autodiff();
        let passage = vec![1i32, 4, 7, 2, 9];
        let at = vec![1i64, 2, 3];

        let grads = zero_probe_sensitivity(
            &ad,
            &dev,
            &passage,
            &at,
            &TaskObjective::NextToken,
            0,
        );
        assert_eq!(grads.len(), 2);

        let eval_loss = |layer: usize, pos: usize, neuron: usize, eps: f32| -> f32 {
            let ids = ints(passage.iter().map(|&v| i64::from(v)).collect(), [1, passage.len()], &dev);
            let mut w = PerturbWatch {
                target_layer: layer,
                target_pos: pos,
                target_neuron: neuron,
                eps,
            };
            let x = model.body(&ids, &mut w);
            let logp = model.head(x.slice([0..1, 0..passage.len() - 1, 0..6]));
            let next = ints(passage[1..].iter().map(|&v| i64::from(v)).collect(), [1, passage.len() - 1, 1], &dev);
            host(logp.gather(2, next).sum())[0]
        };

        let eps = 1e-3f32;
        for l in 0..2 {
            for (ti, &pos) in at.iter().enumerate() {
                for i in 0..8 {
                    let fd = (eval_loss(l, pos as usize, i, eps) - eval_loss(l, pos as usize, i, -eps)) / (2.0 * eps);
                    let got = grads[l][ti * 8 + i];
                    assert!(
                        (got - fd).abs() < 2e-3,
                        "NextToken grad mismatch at layer={l}, pos={pos}, neuron={i}: got={got}, fd={fd}"
                    );
                }
            }
        }
    }

    #[test]
    fn zero_probe_recovers_exact_gradients_readout_and_speech() {
        let dev = Device::flex();
        let passage = vec![2i32, 5, 3, 8];
        let at = vec![1i64, 2];

        // 1. Readout with layer-by-layer checkpointing (use_embed_ids = true).
        let model_r = ToyBody::new(16, 6, 8, 2, Act::GeluTanh, true, &dev);
        let ad_r = model_r.on_autodiff();
        let readout_fn = |_idx: usize, x: Tensor<3>| -> Tensor<1> { (x.clone() * x).sum().reshape([1]) };
        let grads_r = zero_probe_sensitivity(
            &ad_r,
            &dev,
            &passage,
            &at,
            &TaskObjective::Readout(&readout_fn),
            0,
        );

        let eval_readout = |layer: usize, pos: usize, neuron: usize, eps: f32| -> f32 {
            let ids = ints(passage.iter().map(|&v| i64::from(v)).collect(), [1, passage.len()], &dev);
            let mut w = PerturbWatch {
                target_layer: layer,
                target_pos: pos,
                target_neuron: neuron,
                eps,
            };
            let x = model_r.body(&ids, &mut w);
            host((x.clone() * x).sum())[0]
        };

        let eps = 1e-3f32;
        for l in 0..2 {
            for (ti, &pos) in at.iter().enumerate() {
                for i in 0..8 {
                    let fd = (eval_readout(l, pos as usize, i, eps) - eval_readout(l, pos as usize, i, -eps)) / (2.0 * eps);
                    let got = grads_r[l][ti * 8 + i];
                    assert!(
                        (got - fd).abs() < 2e-3,
                        "Readout grad mismatch at layer={l}, pos={pos}, neuron={i}: got={got}, fd={fd}"
                    );
                }
            }
        }

        // 2. SpeechAcoustic without checkpointing (use_embed_ids = false).
        let model_s = ToyBody::new(16, 6, 8, 2, Act::Tanh, false, &dev);
        let ad_s = model_s.on_autodiff();
        let speech_fn = |_idx: usize, x: Tensor<3>| -> Tensor<1> { x.sum().reshape([1]) };
        let grads_s = zero_probe_sensitivity(
            &ad_s,
            &dev,
            &passage,
            &at,
            &TaskObjective::SpeechAcoustic(&speech_fn),
            0,
        );

        let eval_speech = |layer: usize, pos: usize, neuron: usize, eps: f32| -> f32 {
            let ids = ints(passage.iter().map(|&v| i64::from(v)).collect(), [1, passage.len()], &dev);
            let mut w = PerturbWatch {
                target_layer: layer,
                target_pos: pos,
                target_neuron: neuron,
                eps,
            };
            let x = model_s.body(&ids, &mut w);
            host(x.sum())[0]
        };

        for l in 0..2 {
            for (ti, &pos) in at.iter().enumerate() {
                for i in 0..8 {
                    let fd = (eval_speech(l, pos as usize, i, eps) - eval_speech(l, pos as usize, i, -eps)) / (2.0 * eps);
                    let got = grads_s[l][ti * 8 + i];
                    assert!(
                        (got - fd).abs() < 2e-3,
                        "SpeechAcoustic grad mismatch at layer={l}, pos={pos}, neuron={i}: got={got}, fd={fd}"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_stats_exact_equivalence_to_batch() {
        let dim = 4;
        let units = 3;
        let down = vec![1.0, 2.0, 3.0];

        let raw_x_local: Vec<f32> = vec![
            1.0, 2.0, 0.0, -1.0,
            0.5, 1.5, 0.2, -0.3,
            -0.4, 2.1, 0.7, 0.1,
            1.2, 0.8, -0.5, 0.4,
            0.3, -1.1, 0.9, 0.6,
        ];
        let raw_x_anc: Vec<f32> = vec![
            0.2, 0.9, -0.1, 0.4,
            0.3, 0.8, 0.1, 0.2,
            0.1, 0.7, 0.3, -0.2,
            0.5, 0.6, -0.4, 0.1,
            -0.2, 0.5, 0.6, 0.3,
        ];
        let norm_local = normalize_rows(&raw_x_local, dim);
        let norm_anc = normalize_rows(&raw_x_anc, dim);
        let imp: Vec<f32> = vec![
            0.5, 1.2, 0.0,
            0.8, 0.3, 2.0,
            1.1, 0.9, 0.4,
            0.2, 1.5, 0.7,
            0.6, 0.4, 1.3,
        ];
        let signs: Vec<f32> = vec![
            1.0, -1.0, 1.0,
            1.0, 1.0, -1.0,
            -1.0, 1.0, 1.0,
            1.0, -1.0, 1.0,
            -1.0, 1.0, -1.0,
        ];

        // Single-shot batch accumulation.
        let mut batch = LayerStats::new(2, units, dim, ActivationSign::SymmetricUngated, down.clone(), &[0]);
        batch.accumulate_tokens(&norm_local, &[(0, &norm_anc)], &imp, &signs, 5);

        // Multi-chunk streaming accumulation + merge.
        let mut stream_a = LayerStats::new(2, units, dim, ActivationSign::SymmetricUngated, down.clone(), &[0]);
        stream_a.accumulate_tokens(
            &norm_local[0..2 * dim],
            &[(0, &norm_anc[0..2 * dim])],
            &imp[0..2 * units],
            &signs[0..2 * units],
            2,
        );
        stream_a.accumulate_tokens(
            &norm_local[2 * dim..3 * dim],
            &[(0, &norm_anc[2 * dim..3 * dim])],
            &imp[2 * units..3 * units],
            &signs[2 * units..3 * units],
            1,
        );
        let mut stream_b = LayerStats::new(2, units, dim, ActivationSign::SymmetricUngated, down, &[0]);
        stream_b.accumulate_tokens(
            &norm_local[3 * dim..5 * dim],
            &[(0, &norm_anc[3 * dim..5 * dim])],
            &imp[3 * units..5 * units],
            &signs[3 * units..5 * units],
            2,
        );
        stream_a.merge(&stream_b);

        assert_eq!(stream_a.tokens, batch.tokens);
        for i in 0..units {
            assert!((stream_a.total_importance[i] - batch.total_importance[i]).abs() < 1e-6);
            assert!((stream_a.concentration(i) - batch.concentration(i)).abs() < 1e-5);
            assert!((stream_a.ancestor_concentration(0, i) - batch.ancestor_concentration(0, i)).abs() < 1e-5);
            let d_s = stream_a.mean_direction(i).expect("dir");
            let d_b = batch.mean_direction(i).expect("dir");
            let ad_s = stream_a.ancestor_mean_direction(0, i).expect("anc dir");
            let ad_b = batch.ancestor_mean_direction(0, i).expect("anc dir");
            for d in 0..dim {
                assert!((d_s[d] - d_b[d]).abs() < 1e-5);
                assert!((ad_s[d] - ad_b[d]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn sign_alignment_prevents_antipodal_cancellation_on_symmetric_ungated() {
        let dim = 4;
        // Two tokens with exact antipodal hidden states +v and -v.
        let xs = normalize_rows(&[1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dim);
        let imp = vec![1.0f32, 1.0f32];
        // Pre-activations have opposite signs (+2.0 and -2.0) on antipodal inputs.
        let sym_signs: Vec<f32> = [2.0f32, -2.0f32]
            .into_iter()
            .map(|u| ActivationSign::SymmetricUngated.sign_of(u))
            .collect();
        let gated_signs = vec![1.0f32, 1.0f32];

        let mut sym = LayerStats::new(0, 1, dim, ActivationSign::SymmetricUngated, vec![1.0], &[]);
        sym.accumulate_tokens(&xs, &[], &imp, &sym_signs, 2);

        let mut gated = LayerStats::new(0, 1, dim, ActivationSign::Gated, vec![1.0], &[]);
        gated.accumulate_tokens(&xs, &[], &imp, &gated_signs, 2);

        // Sign alignment collapses antipodal lobes into a single perfectly concentrated direction.
        assert!((sym.concentration(0) - 1.0).abs() < 1e-6);
        let dir = sym.mean_direction(0).expect("aligned direction");
        assert!((dir[0] - 1.0).abs() < 1e-6);

        // Without sign alignment, antipodal lobes cancel completely to zero concentration.
        assert!(gated.concentration(0) < 1e-6);
        assert!(gated.mean_direction(0).is_none());
    }

    #[test]
    fn vmf_concentration_bounds_cone_vs_isotropic() {
        let dim = 4;
        // Perfectly aligned cone: all tokens point along e_0.
        let cone_xs = normalize_rows(&[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0], dim);
        let mut cone = LayerStats::new(0, 1, dim, ActivationSign::Gated, vec![1.0], &[]);
        cone.accumulate_tokens(&cone_xs, &[], &[0.5, 1.5, 3.0], &[1.0, 1.0, 1.0], 3);
        assert!((cone.concentration(0) - 1.0).abs() < 1e-6);

        // Perfectly balanced isotropic directions: +-e_0, +-e_1, +-e_2, +-e_3 with equal importance.
        let iso_xs = normalize_rows(
            &[
                1.0, 0.0, 0.0, 0.0,
                -1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, -1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, -1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
                0.0, 0.0, 0.0, -1.0,
            ],
            dim,
        );
        let mut iso = LayerStats::new(0, 1, dim, ActivationSign::Gated, vec![1.0], &[]);
        iso.accumulate_tokens(&iso_xs, &[], &[1.0; 8], &[1.0; 8], 8);
        assert!(iso.concentration(0) < 1e-6);
        assert!((0.0..=1.0).contains(&iso.concentration(0)));
    }

    #[test]
    fn convergence_stops_after_two_consecutive_batches_and_rejects_single_lucky_batch() {
        let cfg = ConvergenceConfig {
            epsilon_theta: 0.01,
            epsilon_flip: 0.002,
            consecutive_batches: 2,
            max_batches: 20,
            num_prototypes: 4,
            min_importance: 1e-9,
        };
        let mut monitor = ConvergenceMonitor::new(cfg);

        // Helper to build StreamingStats whose 8 neurons point at specific angles in R^2.
        let make_stats = |angles: &[f32]| -> StreamingStats {
            let units = angles.len();
            let mut layer = LayerStats::new(0, units, 2, ActivationSign::Gated, vec![1.0; units], &[]);
            for (i, &theta) in angles.iter().enumerate() {
                layer.mu[i * 2] = theta.cos();
                layer.mu[i * 2 + 1] = theta.sin();
                layer.total_importance[i] = 1.0;
            }
            StreamingStats::new(vec![layer], 0)
        };

        let base = vec![0.0, 0.05, 1.5, 1.55, 3.0, 3.05, 4.5, 4.55];

        // Batch 1: establishes baseline, never stops.
        let c1 = monitor.observe(&make_stats(&base), 8, 64);
        assert!(!c1.should_stop);
        assert_eq!(c1.consecutive_below, 0);

        // Batch 2: large angular drift (0.2 rad > 0.01).
        let drifted: Vec<f32> = base.iter().map(|&a| a + 0.2).collect();
        let c2 = monitor.observe(&make_stats(&drifted), 8, 64);
        assert!(!c2.should_stop);
        assert!(c2.median_angular_drift > 0.15);
        assert_eq!(c2.consecutive_below, 0);

        // Batch 3: single lucky batch (tiny drift 0.001 < 0.01, 0 flips) -> must NOT stop yet!
        let lucky: Vec<f32> = drifted.iter().map(|&a| a + 0.001).collect();
        let c3 = monitor.observe(&make_stats(&lucky), 8, 64);
        assert!(!c3.should_stop, "must not stop on a single lucky batch");
        assert!(c3.median_angular_drift < 0.01);
        assert_eq!(c3.flip_rate, 0.0);
        assert_eq!(c3.consecutive_below, 1);

        // Batch 4: spike again -> resets consecutive_below to 0.
        let spike: Vec<f32> = lucky.iter().map(|&a| a + 0.15).collect();
        let c4 = monitor.observe(&make_stats(&spike), 8, 64);
        assert!(!c4.should_stop);
        assert_eq!(c4.consecutive_below, 0);

        // Batch 5: first converged batch after spike.
        let conv1: Vec<f32> = spike.iter().map(|&a| a + 0.002).collect();
        let c5 = monitor.observe(&make_stats(&conv1), 8, 64);
        assert!(!c5.should_stop);
        assert_eq!(c5.consecutive_below, 1);

        // Batch 6: second consecutive converged batch -> stops naturally!
        let conv2: Vec<f32> = conv1.iter().map(|&a| a + 0.001).collect();
        let c6 = monitor.observe(&make_stats(&conv2), 8, 64);
        assert!(c6.should_stop);
        assert_eq!(c6.consecutive_below, 2);
        assert!(c6.median_angular_drift < 0.01);
        assert_eq!(c6.flip_rate, 0.0);
    }

    #[test]
    fn trace_streaming_keeps_validation_disjoint_and_converges() {
        let dev = Device::flex();
        let vocab = 32usize;
        let model = ToyBody::new(vocab, 6, 8, 3, Act::Silu, false, &dev);
        let ad = model.on_autodiff();

        // Build a small deterministic 20-passage corpus across all 5 domains.
        let mut passages = Vec::new();
        for (di, domain) in Domain::ALL.into_iter().enumerate() {
            for k in 0..4 {
                passages.push(Passage {
                    id: format!("test:{}:{k}", domain.as_str()),
                    domain,
                    text: format!("domain {di} sample {k} deterministic calibration passage text"),
                });
            }
        }
        let corpus = CalibrationCorpus::from_passages(passages, CorpusSource::Builtin);

        let cfg = StreamingTraceConfig {
            stream: StreamConfig {
                batch_size: 5,
                seed: 7,
                val_fraction: 0.25,
                repeat: true,
            },
            convergence: ConvergenceConfig {
                epsilon_theta: 0.05,
                epsilon_flip: 0.05,
                consecutive_batches: 2,
                max_batches: 12,
                num_prototypes: 4,
                min_importance: 1e-12,
            },
            tokens_per_passage: 4,
            max_seq_len: 12,
            skip_first_token: true,
            ancestor_offsets: vec![1, 2],
            seed: 99,
        };

        let tokenize = |p: &Passage| -> Vec<i32> {
            let mut ids = vec![1i32]; // BOS
            for b in p.text.bytes().take(10) {
                ids.push((usize::from(b) % (vocab - 2) + 2) as i32);
            }
            ids
        };

        let result = trace_streaming(&model, &ad, &corpus, tokenize, &TaskObjective::NextToken, &cfg);

        // Validation stream was strictly reserved and untouched, and is content-hash disjoint from train.
        let (train_split, val_split) = corpus.split(cfg.stream.seed, cfg.stream.val_fraction);
        assert!(are_disjoint(&train_split, &val_split));
        assert_eq!(result.stats.validation_passages_reserved, val_split.len());
        let val_from_result: Vec<Passage> = result.validation_stream.flatten().collect();
        assert_eq!(val_from_result.len(), val_split.len());
        assert!(are_disjoint(&train_split, &val_from_result));

        // Streaming stats populated all layers, down norms, and candidate ancestor accumulators.
        assert_eq!(result.stats.layers.len(), 3);
        assert!(result.stats.batches_processed >= 3);
        assert!(result.stats.batches_processed <= cfg.convergence.max_batches);
        assert!(result.stats.tokens_processed > 0);
        assert_eq!(result.stats.layers[0].ancestors.len(), 0);
        assert_eq!(result.stats.layers[1].ancestors.len(), 1); // entry_layer 0
        assert_eq!(result.stats.layers[2].ancestors.len(), 2); // entry_layer 0, 1
        for l in 0..3 {
            assert_eq!(result.stats.layers[l].down_norms.len(), 8);
            for i in 0..8 {
                let k = result.stats.concentration(l, i);
                assert!((0.0..=1.0).contains(&k));
            }
        }
    }
}
