//! What every neuron of every feed-forward layer fires on a sample of text:
//! the patterns the splines are fitted to.

use burn::tensor::Tensor;

use super::teacher::{Teacher, Watch};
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

/// A zero added to every layer's firing, whose gradient is the firing's.
struct Probe(Vec<Tensor<3>>);

impl Watch for Probe {
    fn nudge(&mut self, _l: usize, fire: Tensor<3>) -> Tensor<3> {
        let z = Tensor::<3>::zeros(fire.dims(), &fire.device()).require_grad();
        self.0.push(z.clone());
        fire + z
    }
}

/// Per layer, the gradient of the passage's answers (the log-likelihood of
/// each next token) by every neuron's firing at tokens `at`: `[at, inter]`.
fn sensitivity(ad: &Teacher, plain: &burn::tensor::Device, p: &[i32], at: &[i64]) -> Vec<Vec<f32>> {
    let t = p.len();
    let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], &ad.device);
    let mut probe = Probe(Vec::new());
    let x = ad.body(&ids, &mut probe);
    // The answers' gradient at the last state, 64 positions at a time, then back through every layer at once.
    let xd = Tensor::from_inner(x.clone().no_grad()).require_grad();
    let width = x.dims()[2];
    let mut gx = Tensor::<3>::zeros([1, t, width], plain);
    let mut i = 0;
    while i < t - 1 {
        let j = (i + 64).min(t - 1);
        let got = ad.head(xd.clone().slice([0..1, i..j, 0..width]));
        let next = ints(p[i + 1..j + 1].iter().map(|&v| i64::from(v)).collect(), [1, j - i, 1], &ad.device);
        let ll = got.gather(2, next).sum();
        let g = ll.backward();
        if let Some(d) = xd.grad(&g) {
            gx = gx + Tensor::<3>::zeros([1, t, width], plain).slice_assign([0..1, i..j, 0..width], d.slice([0..1, i..j, 0..width]));
        }
        i = j;
    }
    let g = (x * Tensor::from_inner(gx)).sum().backward();
    let idx = ints(at.to_vec(), [at.len()], plain);
    probe.0.iter().map(|z| host(z.grad(&g).expect("probe gradient").squeeze_dim::<2>(0).select(0, idx.clone()))).collect()
}

struct Keep {
    at: Vec<i64>,
    /// Per layer, the sampled tokens' normed states `[at, width]`, one entry a passage.
    xs: Vec<Vec<Tensor<2>>>,
    /// Per layer, the sampled tokens' firings `[at, inter]`, one entry a passage.
    kept: Vec<Vec<Vec<f32>>>,
    first: Vec<Vec<f32>>,
}

impl Watch for Keep {
    fn fired(&mut self, l: usize, _x: &Tensor<3>, fire: &Tensor<3>) {
        let [_, _, inter] = fire.dims();
        let f: Tensor<2> = fire.clone().squeeze_dim(0);
        let idx = ints(self.at.clone(), [self.at.len()], &f.device());
        self.xs[l].push(_x.clone().squeeze_dim::<2>(0).select(0, idx.clone()).no_grad());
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
    let (layers, inter) = (m.layers(), m.inter);
    let mut rng = Rng::new(seed);
    let mut keep = Keep { at: Vec::new(), xs: vec![Vec::new(); layers], kept: vec![Vec::new(); layers], first: vec![vec![0.0; inter]; layers] };
    let mut sens: Vec<Vec<Vec<f32>>> = vec![Vec::new(); layers];
    for p in passages {
        let t = p.len();
        keep.at = rng.order(t - 1).into_iter().take(at).map(|i| (i + 1) as i64).collect();
        let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
        let _ = m.body(&ids, &mut keep);
        if let Some(ad) = ad {
            let s = sensitivity(ad, &m.device, p, &keep.at);
            for (l, v) in s.into_iter().enumerate() {
                sens[l].push(v);
            }
        }
    }
    let held_of = |i: usize| i % 4 == 3;
    let n_fit = passages.len() - passages.len() / 4;
    let (fit_tokens, held_tokens) = (n_fit * at, (passages.len() - n_fit) * at);
    let neurons = layers * inter;
    let lay_out = |src: &Vec<Vec<Vec<f32>>>| {
        let mut fit = vec![0.0f32; neurons * fit_tokens];
        let mut held = vec![0.0f32; neurons * held_tokens];
        for l in 0..layers {
            let (mut cf, mut ch) = (0, 0);
            for (i, k) in src[l].iter().enumerate() {
                let (dst, tokens, col) = if held_of(i) { (&mut held, held_tokens, &mut ch) } else { (&mut fit, fit_tokens, &mut cf) };
                for a in 0..at {
                    for n in 0..inter {
                        dst[(l * inter + n) * tokens + *col + a] = k[a * inter + n];
                    }
                }
                *col += at;
            }
        }
        (fit, held)
    };
    let (fit, held) = lay_out(&keep.kept);
    let (gfit, gheld) = if ad.is_some() { lay_out(&sens) } else { (Vec::new(), Vec::new()) };
    // The two ways in: gate and up pre-activations, and the state's length.
    let (mut gsrc, mut usrc): (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>) = (vec![Vec::new(); layers], vec![Vec::new(); layers]);
    let (mut xl_fit, mut xl_held) = (vec![0.0f32; layers * fit_tokens], vec![0.0f32; layers * held_tokens]);
    for l in 0..layers {
        let ffn = m.ffn(l);
        let (mut cf, mut ch) = (0, 0);
        for (i, xs) in keep.xs[l].iter().enumerate() {
            gsrc[l].push(host(xs.clone().matmul(ffn.gate.clone().transpose())));
            usrc[l].push(host(xs.clone().matmul(ffn.up.clone().transpose())));
            let len = host(xs.clone().powi_scalar(2).sum_dim(1).sqrt());
            let (dst, tokens, col) = if held_of(i) { (&mut xl_held, held_tokens, &mut ch) } else { (&mut xl_fit, fit_tokens, &mut cf) };
            dst[l * tokens + *col..l * tokens + *col + at].copy_from_slice(&len);
            *col += at;
        }
    }
    let (gate_fit, gate_held) = lay_out(&gsrc);
    let (up_fit, up_held) = lay_out(&usrc);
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
