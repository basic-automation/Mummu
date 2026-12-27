//! What every neuron of every feed-forward layer fires on a sample of text:
//! the patterns the splines are fitted to.

use burn::tensor::Tensor;

use super::teacher::{Teacher, Watch};
use super::util::{Rng, host, ints};

/// Patterns of every neuron (`layer * inter + i`), on tokens the splines are
/// fitted on and on tokens they are judged on.
pub struct Traced {
    pub layers: usize,
    pub inter: usize,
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
}

struct Keep {
    at: Vec<i64>,
    /// Per layer, the sampled tokens' firings `[at, inter]`, one entry a passage.
    kept: Vec<Vec<Vec<f32>>>,
    first: Vec<Vec<f32>>,
}

impl Watch for Keep {
    fn fired(&mut self, l: usize, _x: &Tensor<3>, fire: &Tensor<3>) {
        let [_, _, inter] = fire.dims();
        let f: Tensor<2> = fire.clone().squeeze_dim(0);
        let idx = ints(self.at.clone(), [self.at.len()], &f.device());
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
pub fn trace(m: &Teacher, passages: &[Vec<i32>], at: usize, seed: u64) -> Traced {
    let (layers, inter) = (m.layers(), m.inter);
    let mut rng = Rng::new(seed);
    let mut keep = Keep { at: Vec::new(), kept: vec![Vec::new(); layers], first: vec![vec![0.0; inter]; layers] };
    for p in passages {
        let t = p.len();
        keep.at = rng.order(t - 1).into_iter().take(at).map(|i| (i + 1) as i64).collect();
        let ids = ints(p.iter().map(|&i| i64::from(i)).collect(), [1, t], &m.device);
        let _ = m.body(&ids, &mut keep);
    }
    let held_of = |i: usize| i % 4 == 3;
    let n_fit = passages.len() - passages.len() / 4;
    let (fit_tokens, held_tokens) = (n_fit * at, (passages.len() - n_fit) * at);
    let neurons = layers * inter;
    let mut fit = vec![0.0f32; neurons * fit_tokens];
    let mut held = vec![0.0f32; neurons * held_tokens];
    for l in 0..layers {
        let (mut cf, mut ch) = (0, 0);
        for (i, k) in keep.kept[l].iter().enumerate() {
            let (dst, tokens, col) = if held_of(i) { (&mut held, held_tokens, &mut ch) } else { (&mut fit, fit_tokens, &mut cf) };
            for a in 0..at {
                for n in 0..inter {
                    dst[(l * inter + n) * tokens + *col + a] = k[a * inter + n];
                }
            }
            *col += at;
        }
    }
    let first = keep.first.into_iter().flatten().map(|v| v / passages.len() as f32).collect();
    let mut down = Vec::with_capacity(neurons);
    for l in 0..layers {
        // down is [width, inter]: a neuron's output weights are its column.
        let d = host(m.ffn(l).down.clone().powi_scalar(2).sum_dim(0).sqrt());
        down.extend(d);
    }
    Traced { layers, inter, fit, fit_tokens, held, held_tokens, first, down }
}
