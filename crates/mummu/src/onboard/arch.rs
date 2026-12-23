//! What a checkpoint's file does not say about its architecture: the one
//! table that knows families by name.
//!
//! Everything else follows from the tensors, their shapes and the metadata
//! ([`super::features`]). A family that needs nothing special has no entry
//! and gets [`Facts::default`]; an unknown one is treated the same way.

use crate::nn::GdnGate;
use crate::tok_config::ToolCallConvention;

/// Which components of a head one rotary frequency turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairs {
    /// `(i, i + d/2)`: what the kernels compute.
    Halves,
    /// `(2i, 2i + 1)`: the file's q and k rows are in that order, and are put
    /// back in the other on load.
    Adjacent,
}

/// The facts of one architecture that its file leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Facts {
    pub rope_pairs: RopePairs,
    /// Activation on `z` in a Gated `DeltaNet`'s output norm.
    pub delta_gate: GdnGate,
    /// A routed mixture's top-k weights sum to one again, when the header
    /// does not say (`expert_weights_norm`).
    pub renormalize: bool,
    /// The tool-call convention a chat template beside the weights must use.
    pub tool_calls: Option<ToolCallConvention>,
    /// Something it computes that no tensor or key shows and no block does.
    pub unsupported: Option<&'static str>,
}

impl Default for Facts {
    fn default() -> Self {
        Self { rope_pairs: RopePairs::Halves, delta_gate: GdnGate::Silu, renormalize: true, tool_calls: None, unsupported: None }
    }
}

/// The facts of `arch` (`general.architecture`, or `model_type` of a
/// `config.json`).
#[must_use]
pub fn facts(arch: &str) -> Facts {
    let d = Facts::default();
    let hermes = Some(ToolCallConvention::Hermes);
    match arch {
        "qwen2" | "qwen3" => Facts { tool_calls: hermes, ..d },
        "lfm2" => Facts { tool_calls: Some(ToolCallConvention::Lfm), ..d },
        "olmoe" | "qwen2moe" => Facts { renormalize: false, ..d },
        "qwen4exp" => Facts { delta_gate: GdnGate::Sigmoid, ..d },
        // Converted with q and k rows reordered for adjacent pairs.
        "llama" | "mistral3" | "internlm2" | "xverse" | "baichuan" | "ernie4_5" | "ernie4_5-moe" | "granite" | "granitemoe" | "minicpm"
        | "deepseek" | "arctic" | "bailingmoe" | "plm" => Facts { rope_pairs: RopePairs::Adjacent, ..d },
        "gemma" | "gemma2" | "gemma3" | "gemma3n" | "gemma4" | "gemma-embedding" => {
            Facts { unsupported: Some("a GELU gate and token rows scaled by the square root of the width"), ..d }
        }
        "smollm3" => Facts { unsupported: Some("layers without rotary positions"), ..d },
        "exaone4" | "cohere2" => Facts { unsupported: Some("attention windows that differ by layer"), ..d },
        _ => d,
    }
}
