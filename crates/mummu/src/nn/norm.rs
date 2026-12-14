//! Layer normalization, shared by the encoders (BERT/ALBERT) and the TTS
//! stacks. The affine form is burn's [`LayerNorm`] module (its own backend
//! op, f32-widened on half backends); the affine-free form is
//! [`norm_last`], which the style-conditioned norms (`AdaLayerNorm`) scale
//! themselves.

use burn::module::Param;
use burn::nn::{LayerNorm, LayerNormConfig};
use burn::tensor::Tensor;

/// Normalize over the last dim (biased variance), no affine.
#[must_use]
pub fn norm_last<const D: usize>(x: Tensor<D>, eps: f64) -> Tensor<D> {
    let (var, mean) = x.clone().var_mean_bias(D - 1);
    (x - mean) / var.add_scalar(eps).sqrt()
}

/// A [`LayerNorm`] over already-loaded `gamma`/`beta` `[d]`.
#[must_use]
pub fn layer_norm_from(gamma: Tensor<1>, beta: Option<Tensor<1>>, eps: f64) -> LayerNorm {
    let d = gamma.dims()[0];
    let device = gamma.device();
    let mut ln = LayerNormConfig::new(d)
        .with_epsilon(eps)
        .with_bias(beta.is_some())
        .init(&device);
    ln.gamma = Param::from_tensor(gamma);
    ln.beta = beta.map(Param::from_tensor);
    ln
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// The burn module and the affine-free form agree once the affine is
    /// applied by hand.
    #[test]
    fn layer_norm_matches_norm_last_plus_affine() {
        let device = crate::backend::cpu_device();
        let f = |v: Vec<f32>, n| Tensor::<1>::from_data(TensorData::new(v, [n]), &device);
        let x = f((0..12).map(|i| (i as f32 * 0.7).sin()).collect(), 12).reshape([3, 4]);
        let g = f(vec![1.0, 0.5, -2.0, 3.0], 4);
        let b = f(vec![0.1, 0.2, 0.3, 0.4], 4);
        let ln = layer_norm_from(g.clone(), Some(b.clone()), 1e-5);
        let a = ln.forward(x.clone()).into_data().try_to_vec::<f32>().unwrap();
        let r = (norm_last(x, 1e-5) * g.unsqueeze::<2>() + b.unsqueeze::<2>())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (p, q) in a.iter().zip(&r) {
            assert!((p - q).abs() < 1e-5, "{p} vs {q}");
        }
    }
}
