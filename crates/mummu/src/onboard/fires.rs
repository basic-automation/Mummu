//! What a model's dense FFN neurons do on a text: what [`super::spline`]
//! chooses by.
//!
//! A passage's first token is unlike all others: in some layers of some models
//! a few neurons make the FFN's output there hundreds of times as long as
//! anywhere else, and the model is broken without them. So it is in no pattern,
//! and two guards come from it. The *giants*, which make that output, are never
//! taken; and no neuron that fires far harder there than elsewhere stands in
//! for another, for what it was fitted to give elsewhere would be hundreds of
//! times too much there.

use std::cell::RefCell;
use std::rc::Rc;

use burn::tensor::{Device, Tensor, TensorData};
use half::f16;
use mummu_num::f32_from_usize;
use rayon::prelude::*;

use super::ir::Graph;
use super::spline::{Neurons, Patterns};
use super::watch::{ExpertFloats, replacing};
use crate::models::CausalLm;
use crate::nn::Activation;

/// Every fourth passage is only judged on.
const HELD_OUT: usize = 4;
/// The first token's output is a giant's work when it is this many times as
/// long as the passage's middle one.
const UNLIKE: f32 = 5.0;
/// A giant gives more than this part of its layer's output there.
const GIANT: f32 = 0.01;
/// One that fires this many times as hard there as it does on a usual token
/// stands in for nobody.
const HARDER: f32 = 5.0;

/// The patterns of all neurons of a model, layer after layer, and what the
/// search is told beside them.
pub struct Fires {
    pub patterns: Patterns,
    /// The layer of each neuron.
    pub layer: Vec<u32>,
    /// Its part of its layer's output, squared.
    pub weigh: Vec<f32>,
    pub giant: Vec<bool>,
    /// Fires far harder on a passage's first token.
    pub first: Vec<bool>,
}

impl Fires {
    #[must_use]
    pub fn neurons(&self) -> Neurons<'_> {
        Neurons { group: &self.layer, weigh: &self.weigh, stays: &self.giant, never: &self.first }
    }
}

fn floats<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
}

/// One layer while the text runs.
struct Layer {
    n: usize,
    /// `[width, n]`, as inputs are multiplied.
    gate: Tensor<2>,
    up: Tensor<2>,
    /// `[n, width]`.
    down: Tensor<2>,
    /// Lengths of the neurons' output weights.
    out: Vec<f32>,
    act: Activation,
    /// `[tokens, n]`.
    fit: Vec<f16>,
    held: Vec<f16>,
    /// How hard each fires on a first token, on average.
    first: Vec<f32>,
    /// The most each was of the output on one.
    giant: Vec<f32>,
}

impl Layer {
    fn new(w: ExpertFloats, act: Activation, device: &Device) -> Self {
        let (n, width) = (w.neurons, w.width);
        let mut out = vec![0f32; n];
        for row in w.down.chunks(n) {
            out.iter_mut().zip(row).for_each(|(o, d)| *o += d * d);
        }
        out.iter_mut().for_each(|o| *o = o.sqrt());
        let turned = |v: Vec<f32>, d: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, d), device).transpose();
        let (gate, up, down) = (turned(w.gate, [n, width]), turned(w.up, [n, width]), turned(w.down, [width, n]));
        Self { n, gate, up, down, out, act, fit: Vec::new(), held: Vec::new(), first: vec![0.0; n], giant: vec![0.0; n] }
    }

    /// A passage's inputs `x`, a row a token; of the patterns the tokens
    /// `keep`; `part` is what the passage is of all.
    fn see(&mut self, x: Tensor<2>, keep: &[usize], held: bool, part: f32) {
        let fire = self.act.gate(x.clone().matmul(self.gate.clone()), x.matmul(self.up.clone()));
        let long: Vec<f32> = floats(fire.clone().matmul(self.down.clone()).powi_scalar(2).sum_dim(1)).into_iter().map(f32::sqrt).collect();
        let fire = floats(fire);
        let to = if held { &mut self.held } else { &mut self.fit };
        for &r in keep {
            to.extend(fire[r * self.n..][..self.n].iter().map(|&v| f16::from_f32(v)));
        }
        let mut order = long.clone();
        order.sort_by(f32::total_cmp);
        let unlike = long[0] > UNLIKE * order[(order.len() - 1) / 2];
        for (i, v) in fire[..self.n].iter().enumerate() {
            self.first[i] += v.abs() * part;
            if unlike {
                self.giant[i] = self.giant[i].max(v.abs() * self.out[i] / long[0]);
            }
        }
    }
}

/// `rows [tokens, n]` as `[n, tokens]`, put behind what `to` holds.
fn turned(rows: &[f16], n: usize, to: &mut Vec<f16>) {
    let (t, at) = (rows.len() / n, to.len());
    to.resize(at + rows.len(), f16::ZERO);
    to[at..].par_chunks_mut(t).enumerate().for_each(|(i, out)| out.iter_mut().zip(rows.iter().skip(i).step_by(n)).for_each(|(o, v)| *o = *v));
}

/// `most` of the numbers from 1 to below `len`, in any order.
fn some_of(len: usize, most: usize, seed: &mut u64) -> Vec<usize> {
    let mut all: Vec<usize> = (1..len).collect();
    for i in (1..all.len()).rev() {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        all.swap(i, usize::try_from(*seed % (i as u64 + 1)).expect("below the count"));
    }
    all.truncate(most);
    all
}

/// Run `passages` through `g`, a model whole on the processor, and keep what
/// its dense FFN neurons do on `each` tokens of each, the first never among
/// them. `weights` has a layer's own for each row of its pool.
///
/// # Errors
/// No dense layers, weights that are not theirs, too few passages, or a layer
/// that no forward reached.
pub fn watch(g: &Graph, weights: Vec<ExpertFloats>, passages: &[Vec<u32>], each: usize) -> Result<Fires, String> {
    let device = crate::backend::cpu_device();
    let pool = super::moe::ffn_pool(g).ok_or("the model has no dense FFN")?;
    if weights.len() != pool.num_layers() {
        return Err(format!("weights of {} layers for {}", weights.len(), pool.num_layers()));
    }
    if passages.len() < HELD_OUT || passages.iter().any(|p| p.len() <= each) {
        return Err(format!("the text is too short: {} passages, and {HELD_OUT} of more than {each} tokens are needed", passages.len()));
    }
    let mut layers = Vec::with_capacity(weights.len());
    for (l, w) in weights.into_iter().enumerate() {
        let [own] = &pool.always(l)[..] else { return Err(format!("layer {l} is not one dense FFN")) };
        if own.folds.is_some() || own.weights.gate.val().dims() != [w.width, w.neurons] {
            return Err(format!("layer {l}: weights of another shape, or folded"));
        }
        layers.push(Layer::new(w, own.weights.act, &device));
    }
    let given: Rc<RefCell<Vec<Vec<f32>>>> = Rc::new(RefCell::new(vec![Vec::new(); layers.len()]));
    let (to, mut seed) = (Rc::clone(&given), 3u64);
    replacing(
        move |l, x| {
            to.borrow_mut()[l].extend(floats(x.clone()));
            None
        },
        || {
            for (i, ids) in passages.iter().enumerate() {
                crate::init::checkpoint();
                let mut cache = g.new_cache();
                let _ = g.forward(ids, 0, &mut cache, &device).into_data();
                let keep = some_of(ids.len(), each, &mut seed);
                for (l, (layer, x)) in layers.iter_mut().zip(given.borrow_mut().iter_mut()).enumerate() {
                    let x = std::mem::take(x);
                    if x.is_empty() || !x.len().is_multiple_of(ids.len()) {
                        return Err(format!("layer {l} was given {} values for {} tokens", x.len(), ids.len()));
                    }
                    let width = x.len() / ids.len();
                    layer.see(Tensor::from_data(TensorData::new(x, [ids.len(), width]), &device), &keep, i % HELD_OUT == HELD_OUT - 1, 1.0 / f32_from_usize(passages.len()));
                }
            }
            Ok(())
        },
    )?;
    let (mut fit, mut held) = (Vec::new(), Vec::new());
    let (mut layer, mut out, mut giant, mut first) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (l, x) in layers.into_iter().enumerate() {
        turned(&x.fit, x.n, &mut fit);
        turned(&x.held, x.n, &mut held);
        layer.extend(std::iter::repeat_n(u32::try_from(l).expect("a layer"), x.n));
        out.extend(x.out);
        giant.extend(x.giant.into_iter().map(|g| g > GIANT));
        first.extend(x.first);
    }
    let patterns = Patterns::new(layer.len(), fit, held);
    let strength: Vec<f32> = out.iter().enumerate().map(|(i, o)| (patterns.length(i) * o).powi(2)).collect();
    let mut sums = vec![0f32; pool.num_layers()];
    let of = |i: usize| usize::try_from(layer[i]).expect("a layer");
    strength.iter().enumerate().for_each(|(i, s)| sums[of(i)] += s);
    let weigh = strength.iter().enumerate().map(|(i, s)| s / sums[of(i)].max(f32::MIN_POSITIVE)).collect();
    let first = first.iter().enumerate().map(|(i, &f)| f > HARDER * patterns.usual(i)).collect();
    Ok(Fires { patterns, layer, weigh, giant, first })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::onboard::spline::{Host, Rule, pick};
    use crate::onboard::toys::Toy;
    use crate::onboard::watch::dense_floats;
    use crate::onboard::{Options, onboard_gguf};

    #[test]
    fn a_models_neurons_are_watched_and_chosen_from() {
        let device = crate::backend::cpu_device();
        let file = Toy::plain().file(false);
        let g = onboard_gguf(&file, &device, Options::default()).expect("the toy loads").graph;
        let f = GgufFile::open_sharded(&file).expect("its header");
        let weights = || (0..g.ffn_nodes().len()).map(|l| dense_floats(&f, l).expect("its weights")).collect::<Vec<_>>();
        let n: usize = weights().iter().map(|w| w.neurons).sum();
        let passages: Vec<Vec<u32>> = (0..8u32).map(|p| (0..24).map(|i| 1 + (i * 7 + p * 5) % 23).collect()).collect();
        let seen = watch(&g, weights(), &passages, 16).expect("it runs");
        assert_eq!((seen.patterns.count(), seen.patterns.tokens()), (n, 6 * 16), "every fourth passage is held out");
        assert_eq!([seen.layer.len(), seen.weigh.len(), seen.giant.len(), seen.first.len()], [n; 4]);
        assert!((seen.weigh.iter().sum::<f32>() - f32_from_usize(g.ffn_nodes().len())).abs() < 1e-3, "a layer's parts are all of it");
        let got = pick(&seen.patterns, &seen.neurons(), Rule::holding(0.9), &mut Host, |_| {});
        assert!(got.gone() > 0 && got.worst(&seen.neurons()) <= 0.115, "{} gone, {}", got.gone(), got.worst(&seen.neurons()));
        assert!(watch(&g, weights(), &passages[..2], 16).is_err(), "too short a text");
        assert!(watch(&g, weights()[..1].to_vec(), &passages, 16).is_err(), "weights of another model");
    }

    /// One neuron made to fire on the first token alone, and hard: a giant,
    /// and nobody's helper.
    #[test]
    fn what_makes_the_first_token_is_kept() {
        let device = crate::backend::cpu_device();
        let one = |v: Vec<f32>, d: [usize; 2]| Tensor::<2>::from_data(TensorData::new(v, d), &device);
        // Three neurons over an input of two: the second sees the first token.
        let w = ExpertFloats { width: 2, neurons: 3, gate: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.1], up: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.1], down: vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0], stored_bytes: 0 };
        let mut l = Layer::new(w, Activation::Silu, &device);
        l.see(one([[0.0, 90.0], [1.0, 0.1], [2.0, 0.0], [1.5, 0.1]].concat(), [4, 2]), &[1, 2, 3], false, 1.0);
        assert_eq!(l.fit.len(), 9, "the first token is in no pattern");
        assert!(l.giant[1] > 0.9 && l.giant[0] == 0.0, "{:?}", l.giant);
        assert!(l.first[1] > 1000.0 && l.first[0] == 0.0, "{:?}", l.first);
        l.see(one([[1.0, 0.1], [1.0, 0.1], [2.0, 0.0], [1.5, 0.1]].concat(), [4, 2]), &[1, 2, 3], true, 1.0);
        assert_eq!((l.fit.len(), l.held.len()), (9, 9));
        assert!(l.giant[0] == 0.0, "a first token like the others has no giants");
    }

    #[test]
    fn the_first_token_is_never_drawn() {
        let mut seed = 3;
        for _ in 0..50 {
            let mut v = some_of(20, 12, &mut seed);
            v.sort_unstable();
            v.dedup();
            assert!(v.len() == 12 && v[0] > 0 && v[11] < 20);
        }
        let mut to = vec![f16::ONE];
        turned(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(f16::from_f32), 3, &mut to);
        assert_eq!(to, [1.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0].map(f16::from_f32));
    }
}
