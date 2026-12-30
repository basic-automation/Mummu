//! Alternating updates (AltUp) and the learned augmented residual
//! (LAuReL): several residual streams side by side, of which one is the
//! active stream a layer reads and writes.
//!
//! The residual is `S` streams (`[b, t, S·E]`, stream-major like the
//! hyper-connections'). A layer first predicts every stream from all of
//! them, runs on the active prediction, and then corrects every stream by
//! a routed share of how far the layer's output landed from that
//! prediction. Beside the attention, a low-rank path (LAuReL) reads the
//! normed active stream and is added back with it. The per-layer rows a
//! layer is given are added to the streams it did not write.
//!
//! Ported from llama.cpp's `gemma3n` graph and ollama's `gemma3n` text
//! model, which agree step for step:
//!
//! ```text
//! modalities(x) = tanh(router · (rms_norm(x, router_norm) / E))
//! predict(res):  coef = predict_coef · modalities(res[active])   # [S, S]
//!                pred[s] = res[s] + Σ_j coef[s, j] · res[j]
//! correct(pred, y): innovation = y - pred[active]
//!                coef = correct_coef · modalities(y) + 1        # [S]
//!                out[s] = pred[s] + coef[s] · innovation
//! laurel(x) = x + post_norm(right · (left · x))
//! ```
//!
//! The streams are made from the token rows by one projection a stream
//! past the first, each rescaled to the rows' own root mean square, and
//! folded back by the matching un-projections, rescaled to the first
//! stream's, and averaged.

use burn::module::{Module, Param};
use burn::nn::{Linear, RmsNorm};
use burn::tensor::Tensor;

use super::layer_rows::LayerInput;

/// One layer's alternating update: the router both steps share and the
/// coefficients each reads off it.
#[derive(Module, Debug)]
pub struct AltUp {
    /// `hidden → inputs`, on the normed active stream over its width.
    pub router: Linear,
    pub router_norm: RmsNorm,
    /// `inputs → inputs · inputs`, row `s` over the streams as they stand.
    pub predict_coef: Linear,
    /// `inputs → inputs`, one share of the innovation a stream.
    pub correct_coef: Linear,
    /// On the corrected active stream before its per-layer rows are read.
    pub correct_scale: Param<Tensor<1>>,
    /// Streams side by side.
    #[module(skip)]
    pub inputs: usize,
    /// The stream the layer runs on.
    #[module(skip)]
    pub active: usize,
}

impl AltUp {
    fn modalities(&self, x: Tensor<3>) -> Tensor<3> {
        let e = x.dims()[2];
        #[allow(clippy::cast_precision_loss)]
        let normed = super::kquant_gpu::rms_norm(&self.router_norm, x).div_scalar(e as f32);
        super::linear(&self.router, normed).tanh()
    }

    /// The active stream of `res [b, t, S·E]`.
    #[must_use]
    pub fn active_of(&self, res: Tensor<3>) -> Tensor<3> {
        let e = res.dims()[2] / self.inputs;
        res.narrow(2, self.active * e, e)
    }

    /// Every stream predicted from all of them: `[b, t, S·E]`.
    #[must_use]
    pub fn predict(&self, res: Tensor<3>) -> Tensor<3> {
        let [b, t, wide] = res.dims();
        let (s, e) = (self.inputs, wide / self.inputs);
        let coef = super::linear(&self.predict_coef, self.modalities(self.active_of(res.clone())));
        // coef[b, t, i, j] mixes stream j into the prediction of stream i.
        let coef = coef.reshape([b * t, s, s]);
        let streams = res.reshape([b * t, s, e]);
        coef.matmul(streams.clone()).add(streams).reshape([b, t, wide])
    }

    /// `pred` corrected by the layer's output `y [b, t, E]`: `[b, t, S·E]`.
    #[must_use]
    pub fn correct(&self, pred: Tensor<3>, y: Tensor<3>) -> Tensor<3> {
        let [b, t, wide] = pred.dims();
        let (s, e) = (self.inputs, wide / self.inputs);
        let innovation = y.clone().sub(self.active_of(pred.clone()));
        let coef = super::linear(&self.correct_coef, self.modalities(y)).add_scalar(1.0);
        // One share a stream, over the whole innovation.
        let share = coef.reshape([b, t, s, 1]).mul(innovation.reshape([b, t, 1, e]));
        pred.reshape([b, t, s, e]).add(share).reshape([b, t, wide])
    }
}

/// A low-rank path past a layer's attention: down to its rank and back,
/// normed, added to what it read.
#[derive(Module, Debug)]
pub struct Laurel {
    /// `hidden → rank`.
    pub left: Linear,
    /// `rank → hidden`.
    pub right: Linear,
    pub post_norm: RmsNorm,
}

impl Laurel {
    /// `x + post_norm(right(left(x)))`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = super::linear(&self.right, super::linear(&self.left, x.clone()));
        x.add(super::kquant_gpu::rms_norm(&self.post_norm, y))
    }
}

/// The projections that make the streams past the first from the token
/// rows, and the ones that fold them back.
#[derive(Module, Debug)]
pub struct AltUpEnds {
    /// One `hidden → hidden` a stream past the first.
    pub proj: Vec<Linear>,
}

impl AltUpEnds {
    /// `x [b, t, E]` → `[b, t, S·E]`: itself, then each projection of it
    /// rescaled to its own root mean square.
    #[must_use]
    pub fn expand(&self, x: Tensor<3>) -> Tensor<3> {
        let mut streams = vec![x.clone()];
        for p in &self.proj {
            streams.push(rescaled(super::linear(p, x.clone()), &x));
        }
        Tensor::cat(streams, 2)
    }

    /// `[b, t, S·E]` → `[b, t, E]`: the first stream and each other
    /// un-projected and rescaled to the first's root mean square, averaged.
    #[must_use]
    pub fn collapse(&self, res: Tensor<3>) -> Tensor<3> {
        let [_, _, wide] = res.dims();
        let inputs = self.proj.len() + 1;
        let e = wide / inputs;
        let first = res.clone().narrow(2, 0, e);
        let mut sum = first.clone();
        for (i, p) in self.proj.iter().enumerate() {
            let stream = res.clone().narrow(2, (i + 1) * e, e);
            sum = sum.add(rescaled(super::linear(p, stream), &first));
        }
        #[allow(clippy::cast_precision_loss)]
        sum.div_scalar(inputs as f32)
    }
}

/// `y` at `x`'s root mean square, row by row.
fn rescaled(y: Tensor<3>, x: &Tensor<3>) -> Tensor<3> {
    let rms = |v: &Tensor<3>| v.clone().powi_scalar(2).mean_dim(2).sqrt();
    let scale = rms(x).div(rms(&y));
    y.mul(scale)
}

/// A layer's per-layer rows under alternating updates: read through the
/// corrected active stream scaled by `scale`, added to every stream but
/// the active one.
#[derive(Module, Debug)]
pub struct AltUpRows {
    pub rows: LayerInput,
    pub scale: Param<Tensor<1>>,
    #[module(skip)]
    pub inputs: usize,
    #[module(skip)]
    pub active: usize,
}

impl AltUpRows {
    /// `res [b, t, S·E]` and the rows `[b, t, layers · d]` → `res` with
    /// the layer's rows added beside the active stream.
    #[must_use]
    pub fn forward(&self, res: Tensor<3>, rows: Tensor<3>) -> Tensor<3> {
        let wide = res.dims()[2];
        let (s, e) = (self.inputs, wide / self.inputs);
        let active = res.clone().narrow(2, self.active * e, e).mul(self.scale.val().reshape([1, 1, e]));
        let add = self.rows.forward(active, rows);
        // The active stream is left as the correction made it.
        let mut streams: Vec<Tensor<3>> = (0..s).map(|i| res.clone().narrow(2, i * e, e)).collect();
        for (i, stream) in streams.iter_mut().enumerate() {
            if i != self.active {
                *stream = stream.clone().add(add.clone());
            }
        }
        Tensor::cat(streams, 2)
    }
}

/// The gate of a feed-forward part that keeps only its largest
/// activations: `relu(gate - (mean + scale · std))` over the gate's
/// width, a token at a time, before the activation itself. `scale` is
/// the file's `activation_sparsity_scale` for the layer (the Gaussian
/// quantile of the share kept); 0 keeps everything, shifted by the mean
/// alone, so a layer that does not sparsify does not call this.
///
/// A converted model's experts do not take it: the sparsity shaped the
/// dense part they were trained from, and their own gates are whole.
#[must_use]
pub fn sparse_gate(gate: Tensor<3>, scale: f32) -> Tensor<3> {
    let mean = gate.clone().mean_dim(2);
    let var = gate.clone().sub(mean.clone()).powi_scalar(2).mean_dim(2);
    let cutoff = mean.add(var.sqrt().mul_scalar(scale));
    gate.sub(cutoff).clamp_min(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    fn linear(weight: &[f32], inp: usize, out: usize, device: &Device) -> Linear {
        Linear { weight: Param::from_tensor(Tensor::from_data(TensorData::new(weight.to_vec(), [inp, out]), device)), bias: None }
    }

    fn norm(gamma: &[f32], device: &Device) -> RmsNorm {
        let mut n = crate::nn::rms_norm(gamma.len(), 1e-12, device);
        n.gamma = Param::from_tensor(Tensor::from_data(TensorData::new(gamma.to_vec(), [gamma.len()]), device));
        n
    }

    fn values(x: Tensor<3>) -> Vec<f32> {
        x.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    /// Two streams of two: the router reads the active stream, prediction
    /// mixes, correction shares the innovation, and the rows land beside
    /// the active stream only.
    #[test]
    fn predict_correct_and_rows_by_hand() {
        let device = crate::backend::cpu_device();
        // Router: modalities = tanh(norm([3, 4]) / 2 · I); norm([3,4]) at
        // eps 0 is [3, 4] / sqrt(12.5).
        let alt = AltUp {
            router: linear(&[1.0, 0.0, 0.0, 1.0], 2, 2, &device),
            router_norm: norm(&[1.0, 1.0], &device),
            // coef out = [m0, 0, m1, 0]: each stream takes a share of
            // stream 0, read off its own modality.
            predict_coef: linear(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 4, &device),
            correct_coef: linear(&[0.0, -1.0, 0.0, 0.0], 2, 2, &device),
            correct_scale: Param::from_tensor(Tensor::from_data(TensorData::new(vec![2.0, 1.0], [2]), &device)),
            inputs: 2,
            active: 0,
        };
        let res = Tensor::from_data(TensorData::new(vec![3.0, 4.0, 10.0, 20.0], [1, 1, 4]), &device);
        // Read the mixing off the modalities the router makes.
        let m: Vec<f32> = [3.0f32, 4.0].iter().map(|v| (v / 12.5f32.sqrt() / 2.0).tanh()).collect();
        // coef = [[m0, 0], [m1, 0]] in output order [s0j0, s0j1, s1j0, s1j1]
        // from the weight above: out0 = m0, out1 = 0, out2 = m1, out3 = 0.
        let pred = values(alt.predict(res));
        let want = [3.0 + m[0] * 3.0, 4.0 + m[0] * 4.0, 10.0 + m[1] * 3.0, 20.0 + m[1] * 4.0];
        for (got, want) in pred.iter().zip(want) {
            assert!((got - want).abs() < 1e-5, "{pred:?} against {want:?}");
        }
        // Correction with y = the active prediction: no innovation, no move.
        let pred_t = Tensor::from_data(TensorData::new(pred.clone(), [1, 1, 4]), &device);
        let y = Tensor::from_data(TensorData::new(pred[..2].to_vec(), [1, 1, 2]), &device);
        assert_eq!(values(alt.correct(pred_t, y)), pred);
    }

    #[test]
    fn rows_land_beside_the_active_stream() {
        let device = crate::backend::cpu_device();
        // The gate reads the active stream scaled by [2, 1] through a
        // sigmoid; rows [1, 0] keep its first half, up doubles it, and
        // the norm at eps 0 makes [sqrt2, 0].
        let rows = AltUpRows {
            rows: LayerInput {
                down: linear(&[1.0, 0.0, 0.0, 1.0], 2, 2, &device),
                up: linear(&[2.0, 0.0, 0.0, 2.0], 2, 2, &device),
                norm: norm(&[1.0, 1.0], &device),
                act: crate::nn::Activation::Sigmoid,
                start: 0,
            },
            scale: Param::from_tensor(Tensor::from_data(TensorData::new(vec![2.0, 1.0], [2]), &device)),
            inputs: 2,
            active: 0,
        };
        let res = Tensor::from_data(TensorData::new(vec![3.0, 4.0, 10.0, 20.0], [1, 1, 4]), &device);
        let given = Tensor::from_data(TensorData::new(vec![1.0, 0.0], [1, 1, 2]), &device);
        let y = values(rows.forward(res, given));
        assert_eq!(y[..2], [3.0, 4.0], "{y:?}");
        assert!((y[2] - (10.0 + 2f32.sqrt())).abs() < 1e-5 && y[3] == 20.0, "{y:?}");
    }

    #[test]
    fn sparse_gate_keeps_the_largest() {
        let device = crate::backend::cpu_device();
        // Mean 2.5, std sqrt(1.25); at scale 1 the cutoff is about 3.618,
        // so only the 4 survives, less the cutoff.
        let gate = Tensor::from_data(TensorData::new(vec![1.0, 2.0, 3.0, 4.0], [1, 1, 4]), &device);
        let y = values(sparse_gate(gate, 1.0));
        let cutoff = 2.5 + 1.25f32.sqrt();
        assert_eq!(y[..3], [0.0, 0.0, 0.0], "{y:?}");
        assert!((y[3] - (4.0 - cutoff)).abs() < 1e-6, "{y:?}");
    }

    #[test]
    fn laurel_and_ends_by_hand() {
        let device = crate::backend::cpu_device();
        let laurel = Laurel {
            left: linear(&[1.0, 0.0], 2, 1, &device),
            right: linear(&[2.0, 0.0], 1, 2, &device),
            post_norm: norm(&[1.0, 1.0], &device),
        };
        // left([3,4]) = 3, right = [6, 0], normed at eps 0 to [sqrt2, 0].
        let y = values(laurel.forward(Tensor::from_data(TensorData::new(vec![3.0, 4.0], [1, 1, 2]), &device)));
        assert!((y[0] - (3.0 + 2f32.sqrt())).abs() < 1e-5 && y[1] == 4.0, "{y:?}");
        // Expand with the identity: the second stream is the row itself,
        // already at its own magnitude; collapse averages the two.
        let ends = AltUpEnds { proj: vec![linear(&[1.0, 0.0, 0.0, 1.0], 2, 2, &device)] };
        let x = Tensor::from_data(TensorData::new(vec![3.0, 4.0], [1, 1, 2]), &device);
        assert_eq!(values(ends.expand(x.clone())), vec![3.0, 4.0, 3.0, 4.0]);
        assert_eq!(values(ends.collapse(ends.expand(x))), vec![3.0, 4.0]);
        // A projection twice as large is rescaled back to the row's size.
        let ends = AltUpEnds { proj: vec![linear(&[2.0, 0.0, 0.0, 2.0], 2, 2, &device)] };
        let x = Tensor::from_data(TensorData::new(vec![3.0, 4.0], [1, 1, 2]), &device);
        assert_eq!(values(ends.expand(x)), vec![3.0, 4.0, 3.0, 4.0]);
    }
}
