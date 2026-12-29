//! Rows of their own for every layer, looked up by token and mixed into the
//! residual behind each.
//!
//! A table holds, for each token, `d` values a layer. They are added to a
//! projection of the token's own row, `d` columns a layer too ([`LayerRows`]),
//! and each layer takes its columns through a gate it computes from the
//! residual ([`LayerInput`]). Both are linear maps, a gather and a norm: they
//! run and are recorded wherever those do.

use burn::module::Module;
use burn::nn::{Embedding, Linear, RmsNorm};
use burn::tensor::{Int, Tensor};

use super::Activation;

/// Token ids and the first layer's input to every layer's rows.
#[derive(Module, Debug)]
pub struct LayerRows {
    /// `[vocab, layers x d]`.
    pub table: Embedding,
    /// `hidden → layers x d`, normed `d` columns at a time by [`Self::norm`].
    pub proj: Linear,
    /// Over `d` columns, the same for every layer.
    pub norm: RmsNorm,
    /// On the table's rows.
    #[module(skip)]
    pub scale: f32,
}

impl LayerRows {
    /// `x [b, t, hidden]` and its `ids [b, t]` → `[b, t, layers x d]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>, ids: Tensor<2, Int>) -> Tensor<3> {
        let rows = self.row(ids);
        let rows = if rows.device() == x.device() { rows } else { rows.to_device(&x.device()) };
        self.forward_rows(x, rows)
    }

    /// The table rows of `ids [b, t]`, gathered where the table lives:
    /// `[b, t, layers x d]`. They depend on the ids alone, so a decode step
    /// whose table is at home looks them up before it starts and records
    /// only [`Self::forward_rows`].
    #[must_use]
    pub fn row(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let home = self.table.weight.val().device();
        let ids = if ids.device() == home { ids } else { ids.to_device(&home) };
        super::kquant::embed(&self.table, ids)
    }

    /// [`Self::forward`] with the rows already gathered, on `x`'s device.
    #[must_use]
    pub fn forward_rows(&self, x: Tensor<3>, rows: Tensor<3>) -> Tensor<3> {
        let y = super::linear(&self.proj, x);
        let [b, t, w] = y.dims();
        let d = self.norm.gamma.dims()[0];
        let y = super::kquant_gpu::rms_norm(&self.norm, y.reshape([b, t, w / d, d])).reshape([b, t, w]);
        rows.cast(y.dtype()).mul_scalar(self.scale).add(y)
    }
}

/// One layer's use of its rows: `norm(up(act(down(x)) · rows))`.
#[derive(Module, Debug)]
pub struct LayerInput {
    /// `hidden → d`.
    pub down: Linear,
    /// `d → hidden`.
    pub up: Linear,
    pub norm: RmsNorm,
    #[module(skip)]
    pub act: Activation,
    /// Its first column of the rows.
    #[module(skip)]
    pub start: usize,
}

impl LayerInput {
    /// What the layer adds to its output `x [b, t, hidden]`, from the rows
    /// `[b, t, layers x d]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>, rows: Tensor<3>) -> Tensor<3> {
        let gate = self.act.apply(super::linear(&self.down, x));
        let d = gate.dims()[2];
        let y = super::linear(&self.up, gate.mul(rows.narrow(2, self.start, d)));
        super::kquant_gpu::rms_norm(&self.norm, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::Param;
    use burn::tensor::TensorData;

    /// The split a recorded step uses — row gathered first, the rest after —
    /// is the whole forward, bit for bit.
    #[test]
    fn a_row_looked_up_first_gives_the_whole_forward() {
        let device = crate::backend::cpu_device();
        let vals = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    mummu_num::f32_from_u64(s >> 40) / mummu_num::f32_from_u64(1 << 24) * 2.0 - 1.0
                })
                .collect()
        };
        // vocab 9, two layers of d 4, hidden 6.
        let rows = LayerRows {
            table: Embedding { weight: Param::from_tensor(Tensor::<2>::from_data(TensorData::new(vals(9 * 8, 3), [9, 8]), &device)) },
            proj: Linear { weight: Param::from_tensor(Tensor::<2>::from_data(TensorData::new(vals(6 * 8, 5), [6, 8]), &device)), bias: None },
            norm: crate::nn::rms_norm(4, 1e-6, &device),
            scale: 1.5,
        };
        let x = Tensor::<3>::from_data(TensorData::new(vals(2 * 6, 7), [1, 2, 6]), &device);
        let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![3i32, 8], [1, 2]), (&device, crate::backend::int_dtype(&device)));
        let whole = rows.forward(x.clone(), ids.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let split = rows.forward_rows(x, rows.row(ids)).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        assert_eq!(whole, split);
    }
}
