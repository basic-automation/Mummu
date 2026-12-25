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
        let (device, home) = (x.device(), self.table.weight.val().device());
        let ids = if ids.device() == home { ids } else { ids.to_device(&home) };
        let rows = super::kquant::embed(&self.table, ids);
        let rows = if rows.device() == device { rows } else { rows.to_device(&device) };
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
