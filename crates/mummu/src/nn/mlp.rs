//! `SwiGLU` feed-forward block: `down(silu(gate(x)) * up(x))`. Field names
//! mirror the HF Qwen2 layout (`gate_proj`/`up_proj`/`down_proj`); LFM2's
//! `w1`/`w3`/`w2` remap onto these at load time.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::{Tensor, activation};

/// A function of each value on its own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    /// `x sigmoid(x)`.
    Silu,
    /// Exact (erf) `GELU`.
    Gelu,
    /// `GELU` through its tanh approximation.
    GeluTanh,
    /// The value, times this below zero.
    Leaky(f64),
    Sigmoid,
}

impl Activation {
    /// By the name a `config.json` gives it.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "silu" | "swish" => Some(Self::Silu),
            "gelu" => Some(Self::Gelu),
            "gelu_new" | "gelu_pytorch_tanh" => Some(Self::GeluTanh),
            _ => None,
        }
    }

    #[must_use]
    pub fn apply<const D: usize>(self, x: Tensor<D>) -> Tensor<D> {
        match self {
            Self::Silu => activation::silu(x),
            Self::Gelu => activation::gelu(x),
            Self::GeluTanh => {
                // Not `powf(3)`: a shader's `pow` of a negative base is
                // undefined.
                let cube = x.clone() * x.clone() * x.clone();
                let inner = (x.clone() + cube * 0.044_715) * GELU_TANH;
                x * (inner.tanh() + 1.0) * 0.5
            }
            Self::Leaky(slope) => activation::leaky_relu(x, slope),
            Self::Sigmoid => activation::sigmoid(x),
        }
    }

    /// `act(gate) * up`: the middle of a gated feed-forward part.
    #[must_use]
    pub fn gate<const D: usize>(self, gate: Tensor<D>, up: Tensor<D>) -> Tensor<D> {
        crate::flex::elementwise::gate_mul(self, gate, up)
    }
}

/// `sqrt(2 / pi)`, inside the tanh of [`Activation::GeluTanh`].
pub(crate) const GELU_TANH: f32 = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;

/// The weights of an expert every token runs beside the routed ones, as a
/// loader reads them ([`crate::onboard::moe::with_shared`]). It has no way to
/// run by itself.
#[derive(Module, Debug)]
pub struct SwiGluMlp {
    /// `SiLU` branch (LFM2: `w1`).
    pub gate_proj: Linear,
    /// Multiplicative branch (LFM2: `w3`).
    pub up_proj: Linear,
    /// Projection back to the model width (LFM2: `w2`).
    pub down_proj: Linear,
    /// On the gate branch.
    #[module(skip)]
    pub act: Activation,
}
