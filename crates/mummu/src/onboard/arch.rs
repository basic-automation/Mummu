//! What a checkpoint's file does not say about its architecture: the one
//! table that knows families by name.
//!
//! Everything else follows from the tensors, their shapes and the metadata
//! ([`super::features`]). A family that needs nothing special has no entry
//! and gets [`Facts::default`]; an unknown one is treated the same way.

use crate::nn::{Activation, GdnGate};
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

/// Attention that sees the last so many tokens only in some layers, as far as
/// the header leaves it out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Windows {
    /// Of so many layers in a row the last sees every token
    /// (`attention.sliding_window_pattern`).
    pub every: usize,
    /// How many tokens the others see (`attention.sliding_window`); `None`:
    /// without the key every layer sees all.
    pub tokens: Option<usize>,
    /// The others' rotary base (`rope.freq_base_swa`), which no scaling of
    /// the header's touches; `None`: the model's one rotation.
    pub theta: Option<f32>,
}

/// Layers that run without rotary positions, as far as the header leaves
/// it out (`attention.rope_pattern` in the header says it outright).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoRope {
    /// Every layer turns.
    Never,
    /// Every so many-th layer does not: of four, the fourth.
    Every(usize),
    /// The layers that see the whole text do not; the windowed ones turn.
    /// Without a window anywhere, every layer turns.
    Global,
}

/// The facts of one architecture that its file leaves out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Facts {
    pub rope_pairs: RopePairs,
    /// Activation on `z` in a Gated `DeltaNet`'s output norm.
    pub delta_gate: GdnGate,
    /// A routed mixture's top-k weights sum to one again, when the header
    /// does not say (`expert_weights_norm`).
    pub renormalize: bool,
    /// A token sees the ones before it only, when the header does not say
    /// (`attention.causal`). Frames see each other either way.
    pub causal: bool,
    /// Between the two matrices of a feed-forward part without a gate, when
    /// the header does not say (`feed_forward.activation`).
    pub activation: Option<Activation>,
    /// On the gate of a gated feed-forward part, when the header does not say.
    pub gate: Activation,
    /// Token rows are scaled by the square root of their width, when the
    /// header does not say (`embedding_scale`).
    pub scaled_rows: bool,
    /// Its parts are normed before they run and again before they join the
    /// residual. The tensors show it; that nothing else is hidden behind
    /// them has been checked for the families that say so here.
    pub normed_twice: bool,
    /// Which layers see the last tokens only. A window in the header of a
    /// family without this is refused.
    pub windows: Option<Windows>,
    /// Which layers run without rotary positions.
    pub no_rope: NoRope,
    /// A checkpoint's `post_attention_layernorm` stands on the
    /// attention's output, not before the feed-forward part.
    pub output_norms: bool,
    /// Its header's `logit_scale` multiplies the logits; elsewhere the
    /// same key divides them.
    pub logits_scaled: bool,
    /// The size with this many layers divides attention scores by the root of
    /// `hidden / heads`, not of a head's width.
    pub scores_by_share: Option<usize>,
    /// Attention scores are `q.k` as it is.
    pub plain_scores: bool,
    /// Values are normed head by head, without a scale of their own.
    pub normed_values: bool,
    /// The bounds of its attention scores and of its logits, when the header
    /// does not say (`attn_logit_softcapping`, `final_logit_softcapping`).
    pub caps: [Option<f32>; 2],
    /// The epsilon of norms that only divide by the root mean square, when the
    /// header has none.
    pub rms_eps: Option<f64>,
    /// The rotary base when the header has none (`rope.freq_base`).
    pub theta: f32,
    /// A header that says nothing of its rotation leaves this out as well:
    /// positions are divided by the first in the sizes with so many layers.
    pub stretch: Option<(f64, &'static [usize])>,
    /// The epsilon of norms that remove the mean, when the header has none.
    pub layer_eps: Option<f64>,
    /// A file with fewer layers than its header counts runs each more than
    /// once.
    pub shares_layers: bool,
    /// Steps of the convolutions ahead of the layers, when the header does
    /// not say (`stem.strides`).
    pub stem_strides: &'static [usize],
    /// A `SentencePiece` tokenizer puts a space before a text, when the header
    /// does not say (`tokenizer.ggml.add_space_prefix`).
    pub space_before: bool,
    /// The tool-call convention a chat template beside the weights must use.
    pub tool_calls: Option<ToolCallConvention>,
    /// Something it computes that no tensor or key shows and no block does.
    pub unsupported: Option<&'static str>,
}

impl Default for Facts {
    fn default() -> Self {
        Self { rope_pairs: RopePairs::Halves, delta_gate: GdnGate::Silu, renormalize: true, causal: true, activation: None, gate: Activation::Silu, scaled_rows: false, normed_twice: false, windows: None, no_rope: NoRope::Never, output_norms: false, logits_scaled: false, scores_by_share: None, plain_scores: false, normed_values: false, caps: [None; 2], rms_eps: None, theta: 10_000.0, stretch: None, layer_eps: None, shares_layers: false, stem_strides: &[], space_before: true, tool_calls: None, unsupported: None }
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
        "bert" => Facts { causal: false, activation: Some(Activation::Gelu), layer_eps: Some(1e-12), ..d },
        // A BERT that turns its queries and keys instead of learning
        // positions, and gates its feed-forward part (silu, the default
        // gate): post-normed, token-type rows and an embedding norm beside
        // the table, rotary base 1000 where the header does not say.
        "nomic-bert" | "nomic_bert" => Facts { causal: false, layer_eps: Some(1e-12), theta: 1_000.0, ..d },
        "albert" => Facts { causal: false, activation: Some(Activation::GeluTanh), layer_eps: Some(1e-12), shares_layers: true, ..d },
        // Torch's default epsilon, which its config does not repeat.
        "whisper" => Facts { activation: Some(Activation::Gelu), layer_eps: Some(1e-5), stem_strides: &[1, 2], ..d },
        // Converted with q and k rows reordered for adjacent pairs.
        "llama" | "mistral3" | "internlm2" | "xverse" | "baichuan" | "ernie4_5" | "ernie4_5-moe" | "granite" | "granitemoe" | "minicpm"
        | "deepseek" | "arctic" | "bailingmoe" | "plm" => Facts { rope_pairs: RopePairs::Adjacent, ..d },
        "gemma3" => Facts {
            gate: Activation::GeluTanh,
            scaled_rows: true,
            normed_twice: true,
            space_before: false,
            windows: Some(Windows { every: 6, tokens: None, theta: Some(10_000.0) }),
            scores_by_share: Some(62),
            // Files from before the converters wrote these.
            rms_eps: Some(1e-6),
            theta: 1_000_000.0,
            stretch: Some((8.0, &[34, 48, 62])),
            ..d
        },
        "gemma2" => Facts {
            gate: Activation::GeluTanh,
            scaled_rows: true,
            normed_twice: true,
            space_before: false,
            windows: Some(Windows { every: 2, tokens: Some(4096), theta: None }),
            scores_by_share: Some(46),
            caps: [Some(50.0), Some(30.0)],
            ..d
        },
        // Every feature of it runs, but no file of it has been compared.
        "gemma" => Facts { unsupported: Some("numerics that have not been compared with a real file"), space_before: false, ..d },
        // Gemma 3's trunk read both ways as an encoder: the same windows,
        // normed-twice parts and scaled rows, no causal mask, and no
        // stretch of positions (its texts are short). The window in its
        // header is the whole width; a row sees half of it either side
        // (`both_ways_mask`).
        "gemma-embedding" => Facts {
            causal: false,
            gate: Activation::GeluTanh,
            scaled_rows: true,
            normed_twice: true,
            space_before: false,
            windows: Some(Windows { every: 6, tokens: None, theta: Some(10_000.0) }),
            rms_eps: Some(1e-6),
            theta: 1_000_000.0,
            ..d
        },
        "gemma4" => Facts {
            gate: Activation::GeluTanh,
            scaled_rows: true,
            normed_twice: true,
            space_before: false,
            // Its header lists the layers.
            windows: Some(Windows { every: 0, tokens: None, theta: Some(10_000.0) }),
            plain_scores: true,
            normed_values: true,
            ..d
        },
        "gemma3n" => Facts {
            gate: Activation::GeluTanh,
            scaled_rows: true,
            normed_twice: true,
            space_before: false,
            windows: Some(Windows { every: 6, tokens: None, theta: Some(10_000.0) }),
            plain_scores: true,
            normed_values: true,
            rms_eps: Some(1e-6),
            theta: 1_000_000.0,
            ..d
        },
        // Every fourth layer runs without rotary positions; the header
        // does not say so.
        "smollm3" => Facts { no_rope: NoRope::Every(4), ..d },
        // Three windowed layers that turn, then one over the whole text
        // that does not; the size without a window turns throughout. Its
        // norms stand on the parts' outputs (the tensors show it).
        "exaone4" => Facts { windows: Some(Windows { every: 4, tokens: None, theta: None }), no_rope: NoRope::Global, output_norms: true, ..d },
        // Three windowed layers that turn, then one over the whole text
        // that does not; attention beside the feed-forward part over one
        // shared norm (the tensors show it), and `logit_scale` multiplies.
        "cohere2" => Facts { windows: Some(Windows { every: 4, tokens: None, theta: None }), no_rope: NoRope::Global, logits_scaled: true, ..d },
        // Its MXFP4 experts compute now; the family around them does not.
        "gpt-oss" => Facts { unsupported: Some("attention sinks and its clamped swiglu"), ..d },
        _ => d,
    }
}
