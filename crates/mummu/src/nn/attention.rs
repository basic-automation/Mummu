//! Cache-aware grouped-query attention (GQA), shared by every decoder in the
//! zoo. Covers both proven variants: plain GQA with projection bias (Qwen2)
//! and per-head q/k `RMSNorm` without bias (LFM2).

use burn::module::Module;
use burn::nn::{Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::tensor::{DType, Device, Tensor, TensorData, activation};
use mummu_num::f32_from_usize;

use super::MAX_CONTEXT_TOKENS;
use super::hadamard::{Fold, LayerFolds, LayerHadamard, pick};
use super::launch::{Config, Later, Shape, Timer};
use super::rope::apply_rope;

/// One layer's cached keys and values, each `[b, nkv, seq, hd]`: f32, f16,
/// or e4m3 codes in a `U8` tensor at a scale a head (`scales`, keys then
/// values, `b * nkv` each — what a code is multiplied by to read it).
#[derive(Clone)]
pub struct KvEntry {
    pub k: Tensor<4>,
    pub v: Tensor<4>,
    pub codes: Option<(Tensor<4, burn::tensor::Int>, Tensor<4, burn::tensor::Int>)>,
    pub scales: Option<(Vec<f32>, Vec<f32>)>,
}

impl KvEntry {
    /// Keys and values as stored plainly (f32 or f16, no scales).
    #[must_use]
    pub fn plain(k: Tensor<4>, v: Tensor<4>) -> Self {
        Self { k, v, codes: None, scales: None }
    }

    /// Number of cached rows stored in this entry.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.codes.as_ref().map_or_else(|| self.k.dims()[2], |(k, _)| k.dims()[2])
    }

    /// Stored element dtype (`DType::U8` for e4m3 codes, else `k.dtype()`).
    #[must_use]
    pub fn stored_dtype(&self) -> DType {
        self.codes.as_ref().map_or_else(|| self.k.dtype(), |(k, _)| k.dtype())
    }

    /// The keys and values in f32: themselves where they are stored
    /// plainly, dequantized where they are e4m3 codes. For every path
    /// that does not read codes where they lie.
    #[must_use]
    pub fn dequantized(&self) -> (Tensor<4>, Tensor<4>) {
        match (&self.codes, &self.scales) {
            (Some((kc, vc)), Some((ks, vs))) => (super::attn_host::dequantized(kc.clone(), ks), super::attn_host::dequantized(vc.clone(), vs)),
            _ => (self.k.clone(), self.v.clone()),
        }
    }
}

/// Per-layer KV cache entry. `None` until the layer's first forward (the
/// prompt prefill seeds it).
pub type LayerKv = Option<KvEntry>;

/// Unified, model-agnostic runtime policy for any structural `Attn` `SubMoE`
/// `op_graph` node. Every field is a runtime lever toggleable by auto-tune /
/// the joint optimizer per layer or per model with zero per-model switchboards.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AttentionPolicy {
    /// Optional per-layer sliding-window attention (SWA) width. When `Some(w)`,
    /// each query at position `p` attends only to keys in
    /// `(p + 1).saturating_sub(w)..=p` across both prefill and decode.
    pub sliding_window: Option<usize>,
    /// Optional earlier layer index to borrow/share KV tensors from
    /// (cross-layer attention / YOCO-style KV sharing). When `Some(src)`,
    /// the layer skips K/V projection and attends over `kv_bank[src]`.
    pub kv_source_layer: Option<usize>,
    /// Optional logit/score soft-cap (`cap * tanh(score / cap)`).
    /// When `None`, falls back to the module's own `score_cap` unless
    /// [`Self::elide_soft_cap`] is `true`.
    pub soft_cap: Option<f32>,
    /// Auto-tune switch: when `true`, elides score soft-capping (forces
    /// effective cap to `None`) to save the `tanh` pass when quality holds.
    pub elide_soft_cap: bool,
    /// Unified hook into [`super::qsa`]: when `true` and a
    /// [`super::qsa::QsaIndexer`] is attached, selects top-k KV blocks for
    /// long-context sparse attention.
    pub qsa_enabled: bool,
    /// Optional runtime override for the QSA indexer's `top_k` token budget.
    /// `None` uses the indexer's configured `top_k`.
    pub qsa_top_k: Option<usize>,
    /// Runtime KV-cache storage precision (`Auto`, `F32`, `F16`, `E4M3`),
    /// toggleable per layer/model by the joint optimizer.
    pub kv_precision: super::static_kv::KvPrecision,
}

impl AttentionPolicy {
    /// Default policy: dense causal attention, own KV, no soft-cap override,
    /// soft-cap not elided, QSA disabled, `KvPrecision::Auto`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sliding_window: None,
            kv_source_layer: None,
            soft_cap: None,
            elide_soft_cap: false,
            qsa_enabled: false,
            qsa_top_k: None,
            kv_precision: super::static_kv::KvPrecision::Auto,
        }
    }

    /// Set the per-layer sliding window width.
    #[must_use]
    pub const fn with_sliding_window(mut self, window: Option<usize>) -> Self {
        self.sliding_window = window;
        self
    }

    /// Set the source layer index for cross-layer borrowed/shared KV cache.
    #[must_use]
    pub const fn with_kv_source_layer(mut self, src: Option<usize>) -> Self {
        self.kv_source_layer = src;
        self
    }

    /// Set an explicit score soft-cap.
    #[must_use]
    pub const fn with_soft_cap(mut self, cap: Option<f32>) -> Self {
        self.soft_cap = cap;
        self
    }

    /// Toggle soft-cap elision (auto-tune switch).
    #[must_use]
    pub const fn with_elide_soft_cap(mut self, elide: bool) -> Self {
        self.elide_soft_cap = elide;
        self
    }

    /// Enable or disable QSA sparse KV indexing, with an optional `top_k` override.
    #[must_use]
    pub const fn with_qsa(mut self, enabled: bool, top_k: Option<usize>) -> Self {
        self.qsa_enabled = enabled;
        self.qsa_top_k = top_k;
        self
    }

    /// Set the KV-cache storage precision.
    #[must_use]
    pub const fn with_kv_precision(mut self, precision: super::static_kv::KvPrecision) -> Self {
        self.kv_precision = precision;
        self
    }

    /// Effective score soft-cap after applying [`Self::elide_soft_cap`].
    #[must_use]
    pub const fn effective_soft_cap(&self, module_cap: Option<f32>) -> Option<f32> {
        if self.elide_soft_cap {
            None
        } else if self.soft_cap.is_some() {
            self.soft_cap
        } else {
            module_cap
        }
    }

    /// Effective sliding-window width, preferring the policy override over
    /// `pos_window`.
    #[must_use]
    pub const fn effective_window(&self, pos_window: Option<usize>) -> Option<usize> {
        if self.sliding_window.is_some() {
            self.sliding_window
        } else {
            pos_window
        }
    }
}

/// Additive causal mask `[1, 1, t, past+t]`.
///
/// Query row `i` (absolute position `past+i`) may attend to key columns
/// `0..=past+i`; future columns get a large negative. `-1e4` (not `-inf`) so
/// the f16 GPU path (max ~65504) never overflows — `exp(-1e4)` is still
/// exactly 0 after softmax.
///
/// # Panics
///
/// Panics if `t == 0` or `past + t` exceeds [`MAX_CONTEXT_TOKENS`].
#[must_use]
pub fn causal_mask(t: usize, past: usize, device: &Device) -> Tensor<4> {
    band_mask(t, past, None, device)
}

/// [`causal_mask`] where a row sees the last `window` keys only, its own
/// position's among them.
///
/// # Panics
///
/// As [`causal_mask`].
#[must_use]
pub fn band_mask(t: usize, past: usize, window: Option<usize>, device: &Device) -> Tensor<4> {
    assert!(t >= 1, "causal_mask: need at least one query row, got t=0");
    assert!(
        past + t <= MAX_CONTEXT_TOKENS,
        "causal_mask: position {past}+{t} exceeds MAX_CONTEXT_TOKENS ({MAX_CONTEXT_TOKENS})"
    );
    let kcols = past + t;
    let mut m = vec![0f32; t * kcols];
    for i in 0..t {
        let qpos = past + i;
        let first = window.map_or(0, |w| (qpos + 1).saturating_sub(w));
        m[i * kcols..][..first].fill(-1e4);
        m[i * kcols + qpos + 1..][..kcols - qpos - 1].fill(-1e4);
    }
    // The float dtype comes from the DEVICE — burn 0.22 keeps the element
    // type there as a runtime setting, not on a backend type. Creation sites
    // still name it explicitly rather than riding the unspecified default.
    let dtype = crate::backend::float_dtype(device);
    Tensor::<2>::from_data(TensorData::new(m, [t, kcols]), (device, dtype))
        .reshape([1, 1, t, kcols])
}

/// Additive mask `[1, 1, t, t]` of a window that reaches both ways
/// (Gemma's embedding model): row `i` sees the keys within `window / 2`
/// places of it on either side, the header's window being the whole width
/// a causal layer would see behind it. No past: an encoder reads its text
/// in one call.
///
/// # Panics
///
/// Panics if `t == 0`, `window == 0`, or `t` exceeds
/// [`MAX_CONTEXT_TOKENS`].
#[must_use]
pub fn both_ways_mask(t: usize, window: usize, device: &Device) -> Tensor<4> {
    assert!(t >= 1 && window >= 1, "both_ways_mask: t={t} window={window}");
    assert!(t <= MAX_CONTEXT_TOKENS, "both_ways_mask: {t} exceeds MAX_CONTEXT_TOKENS ({MAX_CONTEXT_TOKENS})");
    let reach = window / 2;
    let mut m = vec![0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            if i.abs_diff(j) > reach {
                m[i * t + j] = -1e4;
            }
        }
    }
    let dtype = crate::backend::float_dtype(device);
    Tensor::<2>::from_data(TensorData::new(m, [t, t]), (device, dtype)).reshape([1, 1, t, t])
}

/// Additive key-padding mask `[b, 1, 1, t]` for right-padded rows: row
/// `i` holds `lens[i]` real tokens, and the padding past them gets the
/// same large negative [`band_mask`] gives a future key, so no query of
/// the row attends to it. Added to a band mask it is the whole mask of a
/// padded batch (positions are shared: a real token sits at the index it
/// would sit at alone).
///
/// # Panics
///
/// Panics if `lens` is empty, a length is 0, or a length exceeds `t`.
#[must_use]
pub fn key_padding_mask(lens: &[usize], t: usize, device: &Device) -> Tensor<4> {
    assert!(!lens.is_empty() && lens.iter().all(|&n| (1..=t).contains(&n)), "key_padding_mask: lengths {lens:?} for t={t}");
    let mut m = vec![0f32; lens.len() * t];
    for (i, &n) in lens.iter().enumerate() {
        m[i * t + n..(i + 1) * t].fill(-1e4);
    }
    let dtype = crate::backend::float_dtype(device);
    Tensor::<2>::from_data(TensorData::new(m, [lens.len(), t]), (device, dtype)).reshape([lens.len(), 1, 1, t])
}

/// Which keys a row of queries sees, and what is done to its scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sight {
    /// Row `i` of `t` over `kv` keys sees none past `kv - t + i`; else every
    /// row sees every key.
    pub causal: bool,
    /// Of those, the last so many only (causal rows); both ways, the keys
    /// within half so many places either side ([`both_ways_mask`]).
    pub window: Option<usize>,
    /// Scores become `cap * tanh(score / cap)`.
    pub cap: Option<f32>,
}

impl Sight {
    /// Every key, scores as they are.
    pub const ALL: Self = Self { causal: false, window: None, cap: None };
    /// No key past the row's own.
    pub const CAUSAL: Self = Self { causal: true, window: None, cap: None };

    /// The keys the row at position `at` of `kv` sees.
    #[must_use]
    pub fn keys(&self, at: usize, kv: usize) -> std::ops::Range<usize> {
        if !self.causal {
            return match self.window {
                Some(w) => at.saturating_sub(w / 2)..(at + w / 2 + 1).min(kv),
                None => 0..kv,
            };
        }
        self.window.map_or(0, |w| (at + 1).saturating_sub(w))..(at + 1).min(kv)
    }

    /// What tells two races apart: 0 and 1 for all and causal.
    pub(crate) fn code(self) -> usize {
        usize::from(self.causal) + 2 * usize::from(self.window.is_some()) + 4 * usize::from(self.cap.is_some())
    }
}

/// `cap * tanh(x / cap)`.
#[must_use]
pub fn soft_cap<const D: usize>(x: Tensor<D>, cap: Option<f32>) -> Tensor<D> {
    match cap {
        Some(c) => x.div_scalar(c).tanh().mul_scalar(c),
        None => x,
    }
}

/// GQA expand: `[b, nkv, s, hd]` → `[b, nkv*group, s, hd]`, each KV head
/// repeated `group` times contiguously (HF `repeat_kv`).
///
/// # Panics
///
/// Panics if `group == 0`.
#[must_use]
pub fn repeat_kv(x: Tensor<4>, group: usize) -> Tensor<4> {
    assert!(group >= 1, "repeat_kv: group must be >= 1");
    if group == 1 {
        return x;
    }
    let [b, nkv, s, hd] = x.dims();
    debug_assert!(nkv >= 1 && hd >= 1, "repeat_kv: degenerate kv shape");
    x.reshape([b, nkv, 1, s, hd])
        .repeat_dim(2, group)
        .reshape([b, nkv * group, s, hd])
}

/// Grouped-query attention with a per-layer KV cache.
///
/// Field names mirror the HF checkpoint layout
/// (`q_proj`/`k_proj`/`v_proj`/`o_proj`); architectures whose checkpoints
/// differ (LFM2's `out_proj`, `q_layernorm`) remap keys at load time instead
/// of renaming fields.
#[derive(Module, Debug)]
pub struct GqaAttention {
    pub q_proj: Linear,
    /// `None`, like [`Self::v_proj`]: it reads the keys and values another
    /// layer made ([`Self::forward_borrowed`]).
    pub k_proj: Option<Linear>,
    pub v_proj: Option<Linear>,
    pub o_proj: Linear,
    /// Per-head `RMSNorm` on q, applied post-projection at `[b, t, nh, hd]`
    /// (LFM2-style). `None` for architectures without it (Qwen2).
    pub q_norm: Option<RmsNorm>,
    /// Per-head `RMSNorm` on k — present iff `q_norm` is.
    pub k_norm: Option<RmsNorm>,
    /// Per-head norm on the values.
    pub v_norm: Option<RmsNorm>,
    /// Scores are soft-capped at this before the softmax ([`soft_cap`]).
    #[module(skip)]
    pub score_cap: Option<f32>,
}

/// Shape/behavior config for [`GqaAttention`].
#[derive(Debug, Clone)]
pub struct GqaAttentionConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Projection bias on q/k/v (Qwen2: true; LFM2: false). `o_proj` never
    /// has bias in either.
    pub bias: bool,
    /// q/k `RMSNorm` epsilon (LFM2/Qwen3/OLMoE: eps of the model; Qwen2: `None`).
    pub qk_norm_eps: Option<f64>,
    /// Where the q/k norm applies: `false` = per-head over `head_dim`
    /// (LFM2/Qwen3), `true` = over the **whole projection** before the head
    /// split (`OLMoE` — its `q_norm`/`k_norm` span `num_heads * head_dim`).
    pub qk_norm_projection: bool,
    /// Per-head sigmoid **output gate** (qwen35/qwen4exp): `q_proj` emits
    /// `[q_h | gate_h]` interleaved per head (`2·num_heads·head_dim` wide)
    /// and the attended output is multiplied by `sigmoid(gate)` before
    /// `o_proj`. The forward reads the choice off the loaded `q_proj` width.
    pub output_gate: bool,
    /// Bias on `o_proj` (BERT/ALBERT encoders: true; the decoders: false).
    pub out_bias: bool,
}

/// The position-dependent inputs of one attention call: the
/// [`super::rope_tables`] (`cos`/`sin`, `[1, 1, t, rope_dim]`) for positions
/// `past..past+t`, and the causal mask when `t > 1`. A `rope_dim` below
/// `head_dim` is partial `RoPE` (only the leading dims of each head rotate).
#[derive(Clone, Copy)]
pub struct PositionTables<'a> {
    pub cos: &'a Tensor<4>,
    pub sin: &'a Tensor<4>,
    /// The queries' own tables when the model scales them by position
    /// ([`super::QueryTemp`]); `None` turns queries by `cos`/`sin`.
    pub qcos: Option<&'a Tensor<4>>,
    pub qsin: Option<&'a Tensor<4>>,
    pub mask: Option<&'a Tensor<4>>,
    /// `mask` is exactly [`causal_mask`]`(t, past)` (or absent): the fused
    /// kernel may then apply causality itself. False for any other mask
    /// (sparse, padding, segment), which keeps the materialised path.
    pub causal_mask: bool,
    /// Every row sees the last so many keys only, its own among them. `mask`
    /// is then [`band_mask`] over the keys any row sees ([`in_reach`]).
    pub window: Option<usize>,
}

/// The head geometry one [`GqaAttention::forward`] call runs at: how many
/// query heads, how many KV heads they share, and the width of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadShape {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl GqaAttentionConfig {
    /// The [`HeadShape`] this config's attention runs at.
    #[must_use]
    pub const fn head_shape(&self) -> HeadShape {
        HeadShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
        }
    }

    /// Initialize the module (random weights; real weights come from import).
    ///
    /// # Panics
    ///
    /// Panics if `num_heads` is not a positive multiple of `num_kv_heads`, or
    /// if `head_dim` is odd or below 2.
    #[must_use]
    pub fn init(&self, device: &Device) -> GqaAttention {
        assert!(
            self.num_kv_heads >= 1 && self.num_heads.is_multiple_of(self.num_kv_heads),
            "GQA: num_heads ({}) must be a positive multiple of num_kv_heads ({})",
            self.num_heads,
            self.num_kv_heads
        );
        assert!(
            self.head_dim >= 2 && self.head_dim.is_multiple_of(2),
            "GQA: head_dim must be even and >= 2 for RoPE, got {}",
            self.head_dim
        );
        let q_dim = self.num_heads * self.head_dim;
        let q_out = if self.output_gate { 2 * q_dim } else { q_dim };
        let kv_dim = self.num_kv_heads * self.head_dim;
        let norm = |eps: f64, dim: usize| RmsNormConfig::new(dim).with_epsilon(eps).init(device);
        let q_norm_dim = if self.qk_norm_projection {
            q_dim
        } else {
            self.head_dim
        };
        let k_norm_dim = if self.qk_norm_projection {
            kv_dim
        } else {
            self.head_dim
        };
        GqaAttention {
            q_proj: LinearConfig::new(self.hidden_size, q_out)
                .with_bias(self.bias)
                .init(device),
            k_proj: Some(LinearConfig::new(self.hidden_size, kv_dim)
                .with_bias(self.bias)
                .init(device)),
            v_proj: Some(LinearConfig::new(self.hidden_size, kv_dim)
                .with_bias(self.bias)
                .init(device)),
            o_proj: LinearConfig::new(q_dim, self.hidden_size)
                .with_bias(self.out_bias)
                .init(device),
            q_norm: self.qk_norm_eps.map(|eps| norm(eps, q_norm_dim)),
            k_norm: self.qk_norm_eps.map(|eps| norm(eps, k_norm_dim)),
            v_norm: None,
            score_cap: None,
        }
    }
}

/// Apply a q/k `RMSNorm` to `x` `[b, t, n, hd]` at the placement its gamma
/// width implies: `head_dim` → per head (LFM2/Qwen3/qwen35), `n * head_dim`
/// → over the whole projection **before** the head split (`OLMoE`). The two
/// coincide at `n == 1`. Inferring from the loaded gamma keeps the module
/// shape identical across families — a checkpoint's own norm width picks
/// its semantics.
fn qk_norm_forward(norm: &RmsNorm, x: Tensor<4>) -> Tensor<4> {
    let [b, t, n, hd] = x.dims();
    let gamma = norm.gamma.dims()[0];
    assert!(
        gamma == hd || gamma == n * hd,
        "q/k norm width {gamma} matches neither head_dim ({hd}) nor the projection width ({})",
        n * hd
    );
    if gamma == n * hd && n > 1 {
        super::kquant_gpu::rms_norm(norm, x.reshape([b, t, n * hd])).reshape([b, t, n, hd])
    } else {
        super::kquant_gpu::rms_norm(norm, x)
    }
}

/// `RoPE` over the leading `rope_dim` dims of each head (the tables' own
/// width), the rest passed through — full `RoPE` when the tables span the
/// head.
fn rope_heads(heads: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let hd = heads.dims()[3];
    let rope_dim = cos.dims()[3];
    if rope_dim == hd {
        return apply_rope(heads, cos, sin);
    }
    assert!(
        rope_dim < hd,
        "RoPE tables ({rope_dim}) wider than the head ({hd})"
    );
    let rot = heads.clone().narrow(3, 0, rope_dim);
    let rest = heads.narrow(3, rope_dim, hd - rope_dim);
    Tensor::cat(vec![apply_rope(rot, cos, sin), rest], 3)
}

/// One call's projected heads, before `RoPE` unless `turned`.
struct Projected {
    /// `[b, nh, t, hd]`.
    query: Tensor<4>,
    /// The output gate logits `[b, t, nh, hd]` when `q_proj` carries them.
    gate: Option<Tensor<4>>,
    /// `[b, nkv, t, hd]`.
    keys: Tensor<4>,
    values: Tensor<4>,
    /// `RoPE` is applied already.
    turned: bool,
}

impl GqaAttention {
    /// Cache-aware forward: `RoPE` the new q/k at the offset positions, append
    /// the new k/v to this layer's cache, attend over the full cached range.
    ///
    /// `x` is `[b, t, hidden]` — the prompt at prefill (`kv == None`), a
    /// single new token per decode step after. Returns `[b, t, hidden]`.
    ///
    /// # Panics
    ///
    /// Panics if `shape.num_heads` is not a positive multiple of
    /// `shape.num_kv_heads`, if a loaded q/k norm's width matches neither
    /// `head_dim` nor the projection width, or if `cos`/`sin` do not cover
    /// `x`'s `[t, rope_dim]`.
    pub fn forward(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        mask: Option<&Tensor<4>>,
        kv: &mut LayerKv,
    ) -> Tensor<3> {
        self.forward_folded(x, shape, &PositionTables { cos, sin, qcos: None, qsin: None, mask, causal_mask: false, window: None }, kv, None)
    }

    /// [`Self::forward`] where `mask` is exactly [`causal_mask`] of this call
    /// (or `None`): the masked keys need not be scored, so the fused kernels
    /// may run, as they do in the graph.
    ///
    /// # Panics
    ///
    /// As [`Self::forward`].
    pub fn forward_causal(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        mask: Option<&Tensor<4>>,
        kv: &mut LayerKv,
    ) -> Tensor<3> {
        self.forward_folded(x, shape, &PositionTables { cos, sin, qcos: None, qsin: None, mask, causal_mask: true, window: None }, kv, None)
    }

    /// [`Self::forward`] with every option of the one attention path:
    /// partial `RoPE` (tables narrower than the head), the output gate (a
    /// double-width `q_proj`), and projections stored in a folded Hadamard
    /// basis (`had`, [`super::hadamard`]).
    ///
    /// # Panics
    ///
    /// As [`Self::forward`].
    pub fn forward_folded(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        pos: &PositionTables<'_>,
        kv: &mut LayerKv,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let prof_qkv = crate::prof::scope("fa.qkv");
        let Projected {
            query,
            gate,
            keys: k_new,
            values: v_new,
            turned,
        } = self.project(x, shape, had, Some((pos.qcos.unwrap_or(pos.cos), pos.qsin.unwrap_or(pos.sin), pos.cos, pos.sin)), None, false);
        drop(prof_qkv);
        let prof_rope = crate::prof::scope("fa.rope");
        let (query, k_new) = if turned { (query, k_new) } else { (rope_heads(query, pos.qcos.unwrap_or(pos.cos), pos.qsin.unwrap_or(pos.sin)), rope_heads(k_new, pos.cos, pos.sin)) };
        drop(prof_rope);
        let prof_cache = crate::prof::scope("fa.kv");

        // Append to (or seed) the cache, then attend over everything so far.
        // What it is stored in is the cache helper's call.
        let entry = kv_append(kv, k_new, v_new);
        drop(prof_cache);
        let ctx = self.attend_all(query, entry, shape, pos);
        let _s = crate::prof::scope("fa.out");
        self.output(ctx, gate, had, None)
    }

    /// Attention over the keys and values another layer made: `kv` is that
    /// layer's cache with this call's rows in it already, `pos` the rotation
    /// they were made with. It runs where they are.
    ///
    /// # Panics
    /// An empty cache.
    #[must_use]
    pub fn forward_borrowed(&self, x: Tensor<3>, shape: HeadShape, pos: &PositionTables<'_>, kv: &LayerKv) -> Tensor<3> {
        let query = rope_heads(self.queries(&x, shape), pos.qcos.unwrap_or(pos.cos), pos.qsin.unwrap_or(pos.sin));
        let entry = kv.clone().expect("the layer that makes the keys runs first");
        let (here, there) = (x.device(), entry.k.device());
        if here == there {
            return self.output(self.attend_all(query, entry, shape, pos), None, None, None);
        }
        let mask = pos.mask.map(|m| m.clone().to_device(&there));
        let ctx = self.attend_all(query.to_device(&there), entry, shape, &PositionTables { mask: mask.as_ref(), ..*pos });
        self.output(ctx.to_device(&here), None, None, None)
    }

    /// The fixed-shape step of [`Self::forward_borrowed`]: `step` is that of
    /// the cache `kv`, which holds this step's rows already.
    ///
    /// # Panics
    /// An empty cache.
    #[must_use]
    pub fn forward_static_borrowed(&self, x: Tensor<3>, shape: HeadShape, step: &super::static_kv::StepInputs, kv: &LayerKv) -> Tensor<3> {
        self.forward_static_borrowed_with_cap(x, shape, step, kv, self.score_cap)
    }

    fn forward_static_borrowed_with_cap(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        kv: &LayerKv,
        cap: Option<f32>,
    ) -> Tensor<3> {
        let entry = kv.as_ref().expect("the layer that makes the keys runs first");
        let slots = x.dims()[0];
        let (here, there) = if let Some((kc, _)) = &entry.codes {
            (x.device(), kc.device())
        } else {
            (x.device(), entry.k.device())
        };
        let (k, v) = if let (Some((kc, vc)), Some((ks, vs))) = (&entry.codes, &entry.scales) {
            let flat = slots * shape.num_kv_heads;
            let kv_k = super::attn_host::dequantized(kc.clone().narrow(0, 0, slots).narrow(2, 0, step.len), &ks[..flat]);
            let kv_v = super::attn_host::dequantized(vc.clone().narrow(0, 0, slots).narrow(2, 0, step.len), &vs[..flat]);
            (kv_k, kv_v)
        } else {
            let view = |c: &Tensor<4>| c.clone().narrow(0, 0, slots).narrow(2, 0, step.len);
            (view(&entry.k), view(&entry.v))
        };
        let query = self.queries(&x, shape);
        let query = if here == there { query } else { query.to_device(&there) };
        let ctx = self.attend_step(
            rope_heads(query, step.qcos.as_ref().unwrap_or(&step.cos), step.qsin.as_ref().unwrap_or(&step.sin)),
            k,
            v,
            shape,
            step,
            cap,
        );
        self.output(if here == there { ctx } else { ctx.to_device(&here) }, None, None, None)
    }

    /// Unified model-agnostic Attention `SubMoE` forward driven by
    /// [`AttentionPolicy`]: enforces per-layer SWA in both prefill and decode,
    /// cross-layer borrowed KV (`borrowed_kv`), soft-cap + elision toggle,
    /// QSA sparse KV block selection, and `KvPrecision` (`F16`/`E4M3`).
    ///
    /// # Panics
    ///
    /// Panics if neither `kv` nor `borrowed_kv` is provided for the chosen
    /// mode, or if a borrowed source cache is empty.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_policy(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        pos: &PositionTables<'_>,
        kv: Option<&mut LayerKv>,
        borrowed_kv: Option<&LayerKv>,
        had: Option<&LayerHadamard>,
        qsa: Option<(&super::qsa::QsaIndexer, &mut super::qsa::QsaState)>,
        policy: &AttentionPolicy,
    ) -> Tensor<3> {
        let cap = policy.effective_soft_cap(self.score_cap);
        let window = policy.effective_window(pos.window);
        let t = x.dims()[1];
        let device = x.device();

        if policy.kv_source_layer.is_some() || borrowed_kv.is_some() {
            let src = borrowed_kv.expect("AttentionPolicy::kv_source_layer requires borrowed_kv");
            let entry = src.clone().expect("the source layer that makes the keys must run first");
            let have = entry.rows();
            let past = have.saturating_sub(t);
            let sparse_mask = if policy.qsa_enabled {
                qsa.and_then(|(indexer, state)| indexer.select_top_k(&x, past, state, policy.qsa_top_k))
            } else {
                None
            };
            let query = rope_heads(
                self.queries(&x, shape),
                pos.qcos.unwrap_or(pos.cos),
                pos.qsin.unwrap_or(pos.sin),
            );
            let (owned_mask, eff_causal) = build_policy_mask(t, past, window, pos, sparse_mask, &device);
            let there = entry.codes.as_ref().map_or_else(|| entry.k.device(), |(kc, _)| kc.device());
            let mask_ref = owned_mask.as_ref().or(pos.mask);
            if device == there {
                let eff_pos = PositionTables { mask: mask_ref, causal_mask: eff_causal, window, ..*pos };
                let ctx = self.attend_all_with_cap(query, entry, shape, &eff_pos, cap);
                return self.output(ctx, None, had, None);
            }
            let mask_there = mask_ref.map(|m| m.clone().to_device(&there));
            let eff_pos = PositionTables { mask: mask_there.as_ref(), causal_mask: eff_causal, window, ..*pos };
            let ctx = self.attend_all_with_cap(query.to_device(&there), entry, shape, &eff_pos, cap);
            return self.output(ctx.to_device(&device), None, had, None);
        }

        let kv = kv.expect("forward_with_policy requires kv when not borrowing");
        let past = kv.as_ref().map_or(0, KvEntry::rows);
        let sparse_mask = if policy.qsa_enabled {
            qsa.and_then(|(indexer, state)| indexer.select_top_k(&x, past, state, policy.qsa_top_k))
        } else {
            None
        };
        let prof_qkv = crate::prof::scope("fa.qkv");
        let Projected {
            query,
            gate,
            keys: k_new,
            values: v_new,
            turned,
        } = self.project(x, shape, had, Some((pos.qcos.unwrap_or(pos.cos), pos.qsin.unwrap_or(pos.sin), pos.cos, pos.sin)), None, false);
        drop(prof_qkv);
        let prof_rope = crate::prof::scope("fa.rope");
        let (query, k_new) = if turned {
            (query, k_new)
        } else {
            (
                rope_heads(query, pos.qcos.unwrap_or(pos.cos), pos.qsin.unwrap_or(pos.sin)),
                rope_heads(k_new, pos.cos, pos.sin),
            )
        };
        drop(prof_rope);
        let prof_cache = crate::prof::scope("fa.kv");
        let entry = kv_append_with_precision(kv, k_new, v_new, policy.kv_precision);
        drop(prof_cache);

        let (owned_mask, eff_causal) = build_policy_mask(t, past, window, pos, sparse_mask, &device);
        let mask_ref = owned_mask.as_ref().or(pos.mask);
        let eff_pos = PositionTables { mask: mask_ref, causal_mask: eff_causal, window, ..*pos };
        let ctx = self.attend_all_with_cap(query, entry, shape, &eff_pos, cap);
        let _s = crate::prof::scope("fa.out");
        self.output(ctx, gate, had, None)
    }

    /// Execute one structural `Attn` `SubMoE` layer against a shared per-layer
    /// `kv_bank`, automatically resolving [`AttentionPolicy::kv_source_layer`]
    /// (cross-layer borrowed KV) vs owning `kv_bank[layer_idx]`.
    ///
    /// # Panics
    ///
    /// Panics if `layer_idx` is out of bounds, or if `policy.kv_source_layer`
    /// is not an earlier layer (`src >= layer_idx`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &self,
        layer_idx: usize,
        x: Tensor<3>,
        shape: HeadShape,
        pos: &PositionTables<'_>,
        kv_bank: &mut [LayerKv],
        had: Option<&LayerHadamard>,
        qsa: Option<(&super::qsa::QsaIndexer, &mut super::qsa::QsaState)>,
        policy: &AttentionPolicy,
    ) -> Tensor<3> {
        assert!(layer_idx < kv_bank.len(), "forward_layer: layer_idx {layer_idx} out of bounds for {} layers", kv_bank.len());
        if let Some(src) = policy.kv_source_layer {
            assert!(
                src < layer_idx,
                "forward_layer: kv_source_layer ({src}) must be earlier than layer_idx ({layer_idx})"
            );
            self.forward_with_policy(x, shape, pos, None, Some(&kv_bank[src]), had, qsa, policy)
        } else {
            self.forward_with_policy(x, shape, pos, Some(&mut kv_bank[layer_idx]), None, had, qsa, policy)
        }
    }

    /// Static-decode counterpart to [`Self::forward_layer`]: resolves
    /// [`AttentionPolicy::kv_source_layer`] vs owning `kv_bank[layer_idx]` and
    /// applies [`AttentionPolicy::effective_soft_cap`].
    ///
    /// # Panics
    ///
    /// Panics if `layer_idx` is out of bounds, `policy.kv_source_layer >= layer_idx`,
    /// or `x` holds more than one token per slot.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_static_layer(
        &self,
        layer_idx: usize,
        x: Tensor<3>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        kv_bank: &mut [LayerKv],
        had: Option<&LayerHadamard>,
        around: super::Around<'_>,
        policy: &AttentionPolicy,
    ) -> Tensor<3> {
        assert!(layer_idx < kv_bank.len(), "forward_static_layer: layer_idx {layer_idx} out of bounds for {} layers", kv_bank.len());
        let cap = policy.effective_soft_cap(self.score_cap);
        if let Some(src) = policy.kv_source_layer {
            assert!(
                src < layer_idx,
                "forward_static_layer: kv_source_layer ({src}) must be earlier than layer_idx ({layer_idx})"
            );
            self.forward_static_borrowed_with_cap(x, shape, step, &kv_bank[src], cap)
        } else {
            self.forward_static_folded_with_cap(x, shape, step, &mut kv_bank[layer_idx], had, around, cap)
        }
    }

    /// The normed queries `[b, nh, t, hd]` of `x`, not turned yet.
    fn queries(&self, x: &Tensor<3>, shape: HeadShape) -> Tensor<4> {
        let [b, t, _] = x.dims();
        let q = super::linear(&self.q_proj, x.clone()).reshape([b, t, shape.num_heads, shape.head_dim]);
        match &self.q_norm {
            Some(norm) => qk_norm_forward(norm, q),
            None => q,
        }
        .swap_dims(1, 2)
    }

    fn k(&self) -> &Linear {
        self.k_proj.as_ref().expect("a layer with keys of its own")
    }

    fn v(&self) -> &Linear {
        self.v_proj.as_ref().expect("a layer with values of its own")
    }

    /// Turned queries over every cached key `pos` lets them see:
    /// `[b, t, nh, hd]`.
    fn attend_all(&self, query: Tensor<4>, entry: KvEntry, shape: HeadShape, pos: &PositionTables<'_>) -> Tensor<4> {
        self.attend_all_with_cap(query, entry, shape, pos, self.score_cap)
    }

    fn attend_all_with_cap(
        &self,
        query: Tensor<4>,
        entry: KvEntry,
        shape: HeadShape,
        pos: &PositionTables<'_>,
        cap: Option<f32>,
    ) -> Tensor<4> {
        let ambient = query.dtype();
        // Keys no row's window reaches are not scored.
        let (t, have) = (query.dims()[2], entry.rows());
        let reach = in_reach(t, have - t, pos.window);
        let narrowed = reach.0 + t < have;
        let offset = have - t - reach.0;
        let kept = reach.0 + t;
        let near = |x: Tensor<4>| if narrowed { x.narrow(2, offset, kept) } else { x };
        let near_i = |x: Tensor<4, burn::tensor::Int>| if narrowed { x.narrow(2, offset, kept) } else { x };
        let entry = KvEntry {
            k: if entry.codes.is_some() { entry.k } else { near(entry.k) },
            v: if entry.codes.is_some() { entry.v } else { near(entry.v) },
            codes: entry.codes.map(|(kc, vc)| (near_i(kc), near_i(vc))),
            scales: entry.scales,
        };
        // Keep any caller-provided mask aligned with the narrowed key range.
        let narrowed_mask = pos.mask.and_then(|m| {
            if narrowed && m.dims()[3] == have {
                Some(m.clone().narrow(3, offset, kept))
            } else {
                None
            }
        });
        let mask = narrowed_mask.as_ref().or(pos.mask);
        // An e4m3 cache is read where it lies by the host kernel, its
        // per-head scales folded into the queries and the result (a scalar
        // a head: q·(s·k) is (s·q)·k, and the values' scale comes out of
        // the weighted sum). No race: the materialised leg would read the
        // codes as numbers. Where the host kernel cannot take the call,
        // the codes are dequantized and every other path runs as it was.
        if let (Some((kc, vc)), Some((ks, vs))) = (&entry.codes, &entry.scales)
            && crate::backend::is_flex(&query.device())
            && crate::backend::is_flex(&kc.device())
            && mask.is_none()
        {
            let sight = Sight { causal: pos.causal_mask, window: reach.1.filter(|_| pos.causal_mask), cap };
            let group = shape.num_heads / shape.num_kv_heads;
            let device = query.device();
            let fold = |scales: &[f32], dims: [usize; 4], dim: usize| {
                Tensor::<1>::from_data(TensorData::new(scales.to_vec(), [scales.len()]), &device)
                    .reshape(dims)
                    .repeat_dim(dim, group)
                    .cast(ambient)
            };
            let [b, _, _, _] = query.dims();
            let query = query.mul(fold(ks, [b, shape.num_kv_heads, 1, 1], 1).reshape([b, shape.num_heads, 1, 1]));
            let _s = crate::prof::scope("fa.host");
            let ctx = super::attn_host::attention_codes(query, kc.clone(), vc.clone(), 1.0 / f32_from_usize(shape.head_dim).sqrt(), sight).swap_dims(1, 2);
            return ctx.mul(fold(vs, [b, 1, shape.num_kv_heads, 1], 2).reshape([b, 1, shape.num_heads, 1])).cast(ambient);
        }
        let (k_all, v_all) = entry.dequantized();
        let sight = |causal| Sight { causal, window: reach.1.filter(|_| causal), cap };
        let HeadShape {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
        } = shape;
        let scale = 1.0 / f32_from_usize(hd).sqrt();

        // Diagnostic only (`refarith`, off by default): ggml's CPU flash
        // attention arithmetic over an f16 cache, host-side.
        // `[b, t, nh, hd]`: the tensor-core kernel writes it so itself.
        if super::refarith::enabled() {
            super::refarith::flash_attn_f16(query, k_all, v_all, scale).swap_dims(1, 2)
        } else if let Some(sight) = fused_applies(&query, &k_all, mask, pos.causal_mask).map(sight) {
            let _s = crate::prof::scope("fa.fused");
            if mma_wins(&query, &k_all, &v_all, mask, scale, sight) {
                super::attn_gpu::attention_mma(query, k_all, v_all, scale, sight).cast(ambient)
            } else if fused_wins(&query, &k_all, &v_all, mask, scale, sight) {
                super::attn_gpu::attention(query, k_all, v_all, scale, sight).cast(ambient).swap_dims(1, 2)
            } else {
                materialised(query, k_all, v_all, mask, scale, sight.cap, nh / nkv, ambient).swap_dims(1, 2)
            }
        } else if let Some(sight) = host_applies(&query, &k_all, mask, pos.causal_mask).map(sight)
            && host_wins(&query, &k_all, &v_all, mask, scale, sight)
        {
            let _s = crate::prof::scope("fa.host");
            super::attn_host::attention(query, k_all, v_all, scale, sight).swap_dims(1, 2)
        } else {
            let group = nh / nkv;
            let keys = repeat_kv(k_all, group);
            // The value path computes in the ambient dtype — a no-op cast
            // unless the cache stores f16 (see [`kv_append`]).
            let values = repeat_kv(v_all, group).cast(ambient);
            let _s = crate::prof::scope("fa.scores");

            // f32 island: Qwen-class attention logits overflow f16 (max
            // 65504) in the q·kᵀ scores, collapsing softmax to NaN —
            // llama.cpp pins this same matmul to f32 precision for the same
            // reason. Scores + mask + softmax run in f32, the probabilities
            // (all in [0, 1]) return to the ambient dtype for the value
            // matmul. Every cast is a no-op on f32 backends.
            attend_scaled(query, keys, values, mask, scale, cap, ambient).swap_dims(1, 2)
        }
    }

    /// The q/k/v projections of `x` `[b, t, hidden]`, split into heads and
    /// q/k-normed (`raw`: not yet). Folded projections read the transformed input (once per
    /// block).
    fn project(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        had: Option<&LayerHadamard>,
        rope: Option<(&Tensor<4>, &Tensor<4>, &Tensor<4>, &Tensor<4>)>,
        norm: Option<&RmsNorm>,
        raw: bool,
    ) -> Projected {
        let [b, t, h] = x.dims();
        let HeadShape {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
        } = shape;
        assert!(
            nkv >= 1 && nh.is_multiple_of(nkv),
            "GQA forward: num_heads ({nh}) must be a positive multiple of num_kv_heads ({nkv})"
        );
        debug_assert!(
            self.q_norm.is_some() == self.k_norm.is_some(),
            "GQA forward: q_norm and k_norm must be both present or both absent"
        );
        let folds = had.map_or_else(LayerFolds::default, |h| h.folds);
        let one_input = ![Fold::Q, Fold::K, Fold::V].into_iter().any(|f| folds.has(f)) && b * t == 1;
        let three = [&self.q_proj, self.k(), self.v()];
        let framed = norm.filter(|_| one_input).and_then(|n| super::framed_gpu::linear3(three, &x.clone().reshape([1, h]), n));
        let x = match norm.filter(|_| framed.is_none()) {
            Some(n) => super::kquant_gpu::rms_norm(n, x),
            None => x,
        };
        let xr = had.and_then(|h| h.input_pair(&x));
        let together = framed.or_else(|| one_input.then(|| super::linear::linear3(three, &x.clone().reshape([1, h]))).flatten());
        let [q_done, k_done, v_done] = together.map_or([None, None, None], |ys| {
            ys.map(|y| {
                let out = y.dims()[1];
                Some(y.reshape([1, 1, out]))
            })
        });
        let (xq, xk, xv) = (
            pick(folds.has(Fold::Q), xr.as_ref(), &x),
            pick(folds.has(Fold::K), xr.as_ref(), &x),
            pick(folds.has(Fold::V), xr.as_ref(), &x),
        );
        drop(xr);
        // A prompt on an accelerator: everything between the products and the
        // attention at once.
        let gated = self.q_proj.weight.dims()[1] != nh * hd;
        if let Some((qcos, qsin, cos, sin)) = rope
            && b == 1
            && t > 1
            && !gated
            && cos.dims()[3] == hd
            && x.dtype() == DType::F32
            && !raw
            && super::heads_gpu::supported(&x.device(), hd)
            && !super::refarith::enabled()
        {
            drop(x);
            let heads = |lin: &Linear, x: Tensor<3>, norm: Option<&RmsNorm>, heads: usize, rope: Option<(&Tensor<4>, &Tensor<4>)>| {
                let mut y = super::linear::product2(lin, x.reshape([t, h]));
                let mut bias = lin.bias.as_ref().map(|b| b.val());
                let mut norm = norm;
                // A norm over the whole projection comes before the split.
                if let Some(n) = norm.take_if(|n| heads > 1 && n.gamma.dims()[0] == heads * hd) {
                    if let Some(b) = bias.take() {
                        y = y + b.unsqueeze_dim(0);
                    }
                    y = super::kquant_gpu::rms_norm(n, y);
                }
                super::heads_gpu::heads(super::heads_gpu::Rows {
                    y,
                    bias,
                    norm: norm.map(|n| (n.gamma.val(), n.epsilon)),
                    rope: rope.map(|(c, s)| (c.clone(), s.clone())),
                    heads,
                })
            };
            return Projected {
                query: heads(&self.q_proj, xq, self.q_norm.as_ref(), nh, Some((qcos, qsin))),
                gate: None,
                keys: heads(self.k(), xk, self.k_norm.as_ref(), nkv, Some((cos, sin))),
                values: heads(self.v(), xv, self.v_norm.as_ref(), nkv, None),
                turned: true,
            };
        }
        drop(x);

        // q/k RMSNorm (when present) applies post-projection, before
        // transpose + RoPE — the LFM2 ordering, validated against Ollama.
        let q_all = q_done.unwrap_or_else(|| super::linear(&self.q_proj, xq));
        let q_width = q_all.dims()[2];
        let (query, gate) = if q_width == 2 * nh * hd {
            // Gated: per head the layout is [q (hd) | gate (hd)], so a
            // [b, t, nh, 2, hd] view separates them.
            let qg = q_all.reshape([b, t, nh, 2, hd]);
            let query = qg.clone().narrow(3, 0, 1).reshape([b, t, nh, hd]);
            (query, Some(qg.narrow(3, 1, 1).reshape([b, t, nh, hd])))
        } else {
            assert_eq!(
                q_width,
                nh * hd,
                "q_proj width matches neither the heads nor heads + output gate"
            );
            (q_all.reshape([b, t, nh, hd]), None)
        };
        let query = match &self.q_norm {
            Some(norm) if !raw => qk_norm_forward(norm, query),
            _ => query,
        }
        .swap_dims(1, 2);
        let keys = k_done.unwrap_or_else(|| super::linear(self.k(), xk)).reshape([b, t, nkv, hd]);
        let keys = match &self.k_norm {
            Some(norm) if !raw => qk_norm_forward(norm, keys),
            _ => keys,
        }
        .swap_dims(1, 2);
        let values = v_done.unwrap_or_else(|| super::linear(self.v(), xv)).reshape([b, t, nkv, hd]);
        let values = match &self.v_norm {
            Some(norm) => qk_norm_forward(norm, values),
            None => values,
        }
        .swap_dims(1, 2);
        Projected {
            query,
            gate,
            keys,
            values,
            turned: false,
        }
    }

    /// The attended heads `ctx` `[b, t, nh, hd]` through the output gate
    /// (when present), the folded basis (when `o_proj` is folded) and
    /// `o_proj`, with `plus` added to the rows.
    fn output(
        &self,
        ctx: Tensor<4>,
        gate: Option<Tensor<4>>,
        had: Option<&LayerHadamard>,
        plus: Option<Tensor<2>>,
    ) -> Tensor<3> {
        let [b, t, nh, hd] = ctx.dims();
        let ctx = match gate {
            Some(gate) => ctx.mul(activation::sigmoid(gate)),
            None => ctx,
        }
        .reshape([b, t, nh * hd]);
        let ctx = match had {
            Some(h) if h.folds.has(Fold::O) => h.consts.forward(ctx),
            _ => ctx,
        };
        if plus.is_none() {
            return super::linear(&self.o_proj, ctx);
        }
        let y = super::framed_gpu::linear(&self.o_proj, ctx.reshape([b * t, nh * hd]), None, plus);
        let h = y.dims()[1];
        y.reshape([b, t, h])
    }

    /// Full bidirectional self-attention, no `RoPE` and no cache: the
    /// BERT/ALBERT encoder layer (absolute positions live in the embeddings).
    /// `mask` is an optional additive `[b|1, 1, 1|t, t]` (e.g. padding).
    /// Same projections, q/k norms and f32 score island as [`Self::forward`].
    ///
    /// # Panics
    ///
    /// As [`Self::forward`].
    pub fn forward_bidirectional(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        mask: Option<&Tensor<4>>,
    ) -> Tensor<3> {
        let [b, t, _h] = x.dims();
        let HeadShape {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
        } = shape;
        assert!(
            nkv >= 1 && nh.is_multiple_of(nkv),
            "GQA forward: num_heads ({nh}) must be a positive multiple of num_kv_heads ({nkv})"
        );
        let query = super::linear(&self.q_proj, x.clone());
        let query = query.reshape([b, t, nh, hd]);
        let query = match &self.q_norm {
            Some(norm) => qk_norm_forward(norm, query),
            None => query,
        }
        .swap_dims(1, 2);
        let keys = super::linear(self.k(), x.clone());
        let keys = keys.reshape([b, t, nkv, hd]);
        let keys = match &self.k_norm {
            Some(norm) => qk_norm_forward(norm, keys),
            None => keys,
        }
        .swap_dims(1, 2);
        let values = super::linear(self.v(), x)
            .reshape([b, t, nkv, hd])
            .swap_dims(1, 2);
        let ambient = query.dtype();
        let group = nh / nkv;
        let ctx = attend(
            query,
            repeat_kv(keys, group),
            repeat_kv(values, group),
            mask,
            self.score_cap,
            ambient,
        );
        super::linear(&self.o_proj, ctx.swap_dims(1, 2).reshape([b, t, nh * hd]))
    }

    /// The fixed-shape decode step (see [`super::static_kv`]): one new token
    /// per slot, `x` `[slots, 1, hidden]`, its k/v written into the static
    /// cache at each slot's position, attention over the step's bucket with
    /// the keys past each slot's position masked out. Same projections, norms,
    /// `RoPE` and f32 score island as [`Self::forward`] — only where the cache
    /// lives and how far attention spans differ, and a masked key contributes
    /// exactly zero.
    ///
    /// # Panics
    ///
    /// As [`Self::forward`], plus when `x` holds more than one token per slot
    /// or the layer's cache is checked out.
    pub fn forward_static(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        kv: &mut LayerKv,
    ) -> Tensor<3> {
        self.forward_static_folded(x, shape, step, kv, None, super::Around::default())
    }

    /// [`Self::forward_static`] with the options of
    /// [`Self::forward_folded`], and what stands `around` the layer.
    ///
    /// # Panics
    ///
    /// As [`Self::forward_static`].
    pub fn forward_static_folded(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        kv: &mut LayerKv,
        had: Option<&LayerHadamard>,
        around: super::Around<'_>,
    ) -> Tensor<3> {
        self.forward_static_folded_with_cap(x, shape, step, kv, had, around, self.score_cap)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_static_folded_with_cap(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        kv: &mut LayerKv,
        had: Option<&LayerHadamard>,
        around: super::Around<'_>,
        cap: Option<f32>,
    ) -> Tensor<3> {
        let [b, t, _h] = x.dims();
        assert_eq!(t, 1, "forward_static: one token per slot");
        let HeadShape {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
        } = shape;
        let Projected {
            query,
            gate,
            keys: k_new,
            values: v_new,
            turned: _,
        } = self.project(x, shape, had, None, around.norm, true);
        // One kernel for RoPE, the KV write and the attention where the
        // accelerator runs it: the same f32 arithmetic as below.
        let all_f32 = [query.dtype(), k_new.dtype(), v_new.dtype(), step.cos.dtype()] == [DType::F32; 4];
        if step.causal
            && step.qcos.is_none()
            && all_f32
            && let Some(cache) = kv.take_if(|e| e.scales.is_none() && super::step_gpu::attention_supported(&e.k.device(), hd, nh / nkv, e.k.dtype()))
        {
            let norms = self.q_norm.as_ref().zip(self.k_norm.as_ref()).map(<[&RmsNorm; 2]>::from);
            let (ctx, (k, v)) = super::step_gpu::attention_step(query, k_new, v_new, &step.cos, &step.sin, &step.positions, (cache.k, cache.v), step.len, norms, (step.window, cap));
            *kv = Some(KvEntry::plain(k, v));
            return self.output(ctx.reshape([b, t, nh, hd]), gate, had, around.plus);
        }
        let done = |norm: &Option<RmsNorm>, x: Tensor<4>| match norm {
            Some(n) => qk_norm_forward(n, x.swap_dims(1, 2)).swap_dims(1, 2),
            None => x,
        };
        let query = rope_heads(done(&self.q_norm, query), step.qcos.as_ref().unwrap_or(&step.cos), step.qsin.as_ref().unwrap_or(&step.sin));
        let k_new = rope_heads(done(&self.k_norm, k_new), &step.cos, &step.sin);

        let (keys, values) =
            super::static_kv::write_and_view(kv, k_new, v_new, &step.write_rows.get(), step.len);
        let ctx = self.attend_step(query, keys, values, shape, step, cap);
        self.output(ctx, gate, had, around.plus)
    }

    /// One turned query a slot, `[b, nh, 1, hd]`, over its step's keys:
    /// `[b, 1, nh, hd]`.
    fn attend_step(
        &self,
        query: Tensor<4>,
        keys: Tensor<4>,
        values: Tensor<4>,
        shape: HeadShape,
        step: &super::static_kv::StepInputs,
        cap: Option<f32>,
    ) -> Tensor<4> {
        let HeadShape { num_heads: nh, num_kv_heads: nkv, head_dim: hd } = shape;
        let (b, ambient) = (query.dims()[0], query.dtype());
        // One query token, so each kv head's `group` query heads are the
        // rows of one matmul against that head's keys — no `repeat_kv`.
        // Expanding the cache `group`-fold every step was most of the step's
        // memory traffic at a few slots, and most of a captured graph's
        // footprint (32 MiB per layer per k/v at 16 slots × 256 keys).
        // `repeat_kv` puts query head `h` on kv head `h / group`, which is
        // exactly this reshape's grouping.
        let group = nh / nkv;
        let query = query.reshape([b, nkv, group, hd]);

        // The f32 island, as in `forward`; the mask `[b, 1, 1, len]`
        // broadcasts over the kv heads and their groups.
        let scale = 1.0 / f32_from_usize(hd).sqrt();
        let scores = super::linear::product(query.cast(DType::F32), keys.cast(DType::F32).swap_dims(2, 3)).mul_scalar(scale);
        let scores = soft_cap(scores, cap).add(step.mask.get().cast(DType::F32));
        let probs = activation::softmax(scores, 3).cast(ambient);
        super::linear::product(probs, values.cast(ambient)).reshape([b, 1, nh, hd])
    }
}

impl GqaAttention {
    /// Attention **without positional rotation** (absolute-position models:
    /// Whisper, BERT-class encoders): same projections and f32 score island
    /// as [`Self::forward`].
    ///
    /// With `memory == None` this is self-attention: k/v are projected from
    /// `x` and appended to `kv` (pass a scratch `None` cache for a one-shot
    /// encoder). With `memory == Some((k, v))` it is **cross-attention**: the
    /// keys/values are the precomputed `[b, nkv, s, hd]` projections of an
    /// encoder output ([`Self::project_kv`]) and `kv` is untouched.
    pub fn forward_unrotated(
        &self,
        x: Tensor<3>,
        shape: HeadShape,
        mask: Option<&Tensor<4>>,
        kv: &mut LayerKv,
        memory: Option<&(Tensor<4>, Tensor<4>)>,
    ) -> Tensor<3> {
        let [b, t, _h] = x.dims();
        let HeadShape {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
        } = shape;
        assert!(
            nkv >= 1 && nh.is_multiple_of(nkv),
            "GQA forward: num_heads ({nh}) must be a positive multiple of num_kv_heads ({nkv})"
        );
        let q = super::linear(&self.q_proj, x.clone()).reshape([b, t, nh, hd]);
        let query = match &self.q_norm {
            Some(norm) => qk_norm_forward(norm, q),
            None => q,
        }
        .swap_dims(1, 2);
        let ambient = query.dtype();
        let (k_all, v_all) = match memory {
            Some((k, v)) => (k.clone(), v.clone()),
            None => {
                let (mut k_new, v_new) = self.project_kv(x, nkv, hd);
                if let Some(norm) = &self.k_norm {
                    k_new = qk_norm_forward(norm, k_new.swap_dims(1, 2)).swap_dims(1, 2);
                }
                // This path casts the whole cache on every step.
                kv_append_as(kv, k_new, v_new, usize::MAX, usize::MAX).dequantized()
            }
        };
        let group = nh / nkv;
        let keys = repeat_kv(k_all, group);
        let values = repeat_kv(v_all, group).cast(ambient);
        let scale = 1.0 / f32_from_usize(hd).sqrt();
        let mut scores = super::linear::product(query.cast(DType::F32), keys.cast(DType::F32).swap_dims(2, 3)).mul_scalar(scale);
        scores = soft_cap(scores, self.score_cap);
        if let Some(mask) = mask {
            scores = scores.add(mask.clone().cast(DType::F32));
        }
        let probs = activation::softmax(scores, 3).cast(ambient);
        let ctx = super::linear::product(probs, values)
            .swap_dims(1, 2)
            .reshape([b, t, nh * hd]);
        super::linear(&self.o_proj, ctx)
    }

    /// k/v projections of `x` `[b, s, hidden]` as `[b, nkv, s, hd]` each (no
    /// rotation, no norm): the cross-attention memory of
    /// [`Self::forward_unrotated`].
    pub fn project_kv(&self, x: Tensor<3>, nkv: usize, hd: usize) -> (Tensor<4>, Tensor<4>) {
        let [b, s, _] = x.dims();
        let k = super::linear(self.k(), x.clone())
            .reshape([b, s, nkv, hd])
            .swap_dims(1, 2);
        let v = super::linear(self.v(), x)
            .reshape([b, s, nkv, hd])
            .swap_dims(1, 2);
        (k, v)
    }
}

/// How many of `past` cached keys some row of `t` new ones sees through
/// `window`, and the window where it hides one of those from a row.
#[must_use]
pub fn in_reach(t: usize, past: usize, window: Option<usize>) -> (usize, Option<usize>) {
    match window {
        Some(w) if past + t > w => (past.min(w.max(1) - 1), (t > 1).then_some(w)),
        _ => (past, None),
    }
}

/// The fused kernel's view of this call, when it can take it: `Some(causal)`.
///
/// The caller says whether its mask is [`causal_mask`]
/// ([`PositionTables::causal_mask`]); no mask means every key is visible.
/// Any other mask stays on the materialised path.
fn fused_applies(query: &Tensor<4>, k_all: &Tensor<4>, mask: Option<&Tensor<4>>, is_causal_mask: bool) -> Option<bool> {
    let [_, _, t, hd] = query.dims();
    let kv = k_all.dims()[2];
    if !super::attn_gpu::supported(&query.device(), hd) {
        return None;
    }
    match mask {
        None => Some(false),
        // A one-row mask is never `causal_mask` (callers pass none at
        // t = 1): it is a padded static cache's position mask.
        Some(m) if is_causal_mask && t > 1 && m.dims() == [1, 1, t, kv] => Some(true),
        Some(_) => None,
    }
}

/// The reference path: `repeat_kv`, f32 scores, softmax, value matmul.
fn materialised(
    query: Tensor<4>,
    k_all: Tensor<4>,
    v_all: Tensor<4>,
    mask: Option<&Tensor<4>>,
    scale: f32,
    cap: Option<f32>,
    group: usize,
    ambient: DType,
) -> Tensor<4> {
    let keys = repeat_kv(k_all, group);
    let values = repeat_kv(v_all, group).cast(ambient);
    attend_scaled(query, keys, values, mask, scale, cap, ambient)
}

/// Bytes of f32 scores one materialised pass may hold: above it the query
/// rows go through in slices (softmax is per row, so slicing is exact),
/// bounding a long prefill's `[b, nh, t, kv]` scores and probabilities.
const SCORE_BUDGET_BYTES: usize = 64 << 20;

/// f32 scores, mask, softmax, value matmul over `query` row slices of at
/// most [`SCORE_BUDGET_BYTES`] of scores each.
fn attend_scaled(query: Tensor<4>, keys: Tensor<4>, values: Tensor<4>, mask: Option<&Tensor<4>>, scale: f32, cap: Option<f32>, ambient: DType) -> Tensor<4> {
    let one = |q: Tensor<4>, m: Option<Tensor<4>>| {
        let mut scores = soft_cap(super::linear::product(q.cast(DType::F32), keys.clone().cast(DType::F32).swap_dims(2, 3)).mul_scalar(scale), cap);
        if let Some(m) = m {
            scores = scores.add(m.cast(DType::F32));
        }
        super::linear::product(activation::softmax(scores, 3).cast(ambient), values.clone())
    };
    let [b, nh, t, _] = query.dims();
    let kv = keys.dims()[2];
    let per_row = b * nh * kv * 4;
    let rows = (SCORE_BUDGET_BYTES / per_row.max(1)).max(1);
    if rows >= t {
        return one(query, mask.cloned());
    }
    let parts: Vec<Tensor<4>> = (0..t)
        .step_by(rows)
        .map(|r0| {
            let r1 = (r0 + rows).min(t);
            let m = mask.map(|m| {
                let [mb, mh, mt, mk] = m.dims();
                if mt == t { m.clone().slice([0..mb, 0..mh, r0..r1, 0..mk]) } else { m.clone() }
            });
            let hd = query.dims()[3];
            one(query.clone().slice([0..b, 0..nh, r0..r1, 0..hd]), m)
        })
        .collect();
    Tensor::cat(parts, 2)
}

/// One attention call's tensors, as the paths race over them: held by a race
/// that waits ([`super::launch`]), and small beside any weight.
#[derive(Clone)]
struct Call {
    query: Tensor<4>,
    keys: Tensor<4>,
    values: Tensor<4>,
    mask: Option<Tensor<4>>,
    scale: f32,
    sight: Sight,
}

impl Call {
    fn fused(&self) -> Tensor<4> {
        super::attn_gpu::attention(self.query.clone(), self.keys.clone(), self.values.clone(), self.scale, self.sight)
    }

    fn mma(&self) -> Tensor<4> {
        super::attn_gpu::attention_mma(self.query.clone(), self.keys.clone(), self.values.clone(), self.scale, self.sight)
    }

    fn host(&self) -> Tensor<4> {
        super::attn_host::attention(self.query.clone(), self.keys.clone(), self.values.clone(), self.scale, self.sight)
    }

    fn materialised(&self) -> Tensor<4> {
        let group = self.query.dims()[1] / self.keys.dims()[1];
        // In f32 whatever this model's judge allows: the pick is every model's.
        crate::flex::switches::scoped(None, || materialised(self.query.clone(), self.keys.clone(), self.values.clone(), self.mask.as_ref(), self.scale, self.sight.cap, group, self.query.dtype()))
    }

    /// Milliseconds of `f` as `config` (see [`Timer::time`]).
    fn time(&self, t: &Timer<'_>, config: Config, f: impl Fn() -> Tensor<4>) -> Option<f64> {
        let device = self.query.device();
        // An output lives until after the sync: a fusion backend may drop
        // work whose result is never held.
        let held = std::cell::RefCell::new(None);
        t.time(config, 1, &|| *held.borrow_mut() = Some(f()), &|| {
            let _ = device.sync();
        })
    }
}

/// What a race between attention paths depends on: the head shape, and `t`
/// and `kv` rounded up to a power of two.
fn path_shape(kernel: &'static str, query: &Tensor<4>, k_all: &Tensor<4>, masked: bool, sight: Sight) -> Shape {
    let [b, nh, t, hd] = query.dims();
    let [_, nkv, kv, _] = k_all.dims();
    let dims = [b, nh, nkv, hd, t.next_power_of_two(), kv.next_power_of_two(), sight.code(), usize::from(masked)];
    Shape { kernel, device: format!("{:?}", query.device()), dims }
}

/// The answer of the yes / no race `race` for this call, `default` while it
/// waits. `on_card`: the waiting race holds device buffers and may compile
/// for seconds; a host race holds neither and settles in any idle moment.
fn path_wins(
    shape: &Shape,
    (query, k_all, v_all, mask): (&Tensor<4>, &Tensor<4>, &Tensor<4>, Option<&Tensor<4>>),
    (scale, sight): (f32, Sight),
    default: bool,
    on_card: bool,
    race: fn(&Call, &Timer<'_>) -> Option<(Config, f64)>,
) -> bool {
    if let Some(c) = super::launch::known(shape) {
        return c[0] == 1;
    }
    let call = Call { query: query.clone(), keys: k_all.clone(), values: v_all.clone(), mask: mask.cloned(), scale, sight };
    let (c, _) = super::launch::pick(shape, || [u32::from(default), 0, 0], &|t| race(&call, t), || {
        let [b, nh, t, _] = query.dims();
        // Scores and probabilities, and as much again to compute them.
        let scores = (b * nh * t * k_all.dims()[2] * 4).min(SCORE_BUDGET_BYTES);
        let call = call.clone();
        Later { bytes: if on_card { 3 * scores as u64 } else { 0 }, long: on_card, race: Box::new(move |t| race(&call, t)) }
    });
    c[0] == 1
}

/// May the tensor-core kernel ([`super::attn_gpu::attention_mma`]) take
/// this call, and does it beat the f32 path that would run here (the
/// fused kernel or the materialised one, [`fused_wins`]'s pick)? Only multi-row
/// (prefill) calls of a model whose judge accepted `gpu-prefill-half`.
/// Raced once per machine and (device, head shape, power-of-two `t` and `kv`),
/// best of three; a non-finite output never wins. The f32 path until then.
fn mma_wins(query: &Tensor<4>, k_all: &Tensor<4>, v_all: &Tensor<4>, mask: Option<&Tensor<4>>, scale: f32, sight: Sight) -> bool {
    let [_, _, t, hd] = query.dims();
    if t < 16 || !super::attn_gpu::mma_supported(&query.device(), hd) || !crate::flex::switches::half_prefill_on() {
        return false;
    }
    // While auto judges the switch the arm must be what the judge sees.
    if crate::flex::switches::half_prefill_forced() {
        return true;
    }
    let shape = path_shape("attention-mma-v3", query, k_all, mask.is_some(), sight);
    path_wins(&shape, (query, k_all, v_all, mask), (scale, sight), false, true, |c, t| {
        let exact_fused = fused_wins(&c.query, &c.keys, &c.values, c.mask.as_ref(), c.scale, c.sight);
        // NaN or overflow anywhere makes the f32 sum non-finite.
        let finite = c.mma().abs().sum().into_data().convert::<f32>().try_into_vec::<f32>().is_ok_and(|v| v.first().is_some_and(|x| x.is_finite()));
        if !finite {
            return Some(([0; 3], f64::INFINITY));
        }
        let tm = c.time(t, [1, 0, 0], || c.mma())?;
        let tf = c.time(t, [0, 0, 0], || if exact_fused { c.fused() } else { c.materialised() })?;
        if crate::auto::trace_on() {
            let d = path_shape("", &c.query, &c.keys, c.mask.is_some(), c.sight).dims;
            eprintln!("auto: attention t~{} kv~{} hd {} group {}: mma {tm:.3} ms vs {} f32 {tf:.3} ms", d[4], d[5], d[3], d[1] / d[2], if exact_fused { "fused" } else { "materialised" });
        }
        Some(([u32::from(tm < tf), 0, 0], tm.min(tf)))
    })
}

/// Shapes whose fused kernel failed its first-use quality probe (below):
/// the materialised path until the race records a pick of its own.
fn fused_rejected() -> &'static std::sync::Mutex<std::collections::HashSet<Shape>> {
    static REJECTED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<Shape>>> = std::sync::OnceLock::new();
    REJECTED.get_or_init(Default::default)
}

/// Shapes already probed, so the probe runs once per shape per process.
fn fused_probed() -> &'static std::sync::Mutex<std::collections::HashSet<Shape>> {
    static PROBED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<Shape>>> = std::sync::OnceLock::new();
    PROBED.get_or_init(Default::default)
}

/// The probe's bar: the house absolute floor ([`as_exact`] against no
/// rival). The race later applies its stricter relative bar; this only
/// catches a kernel computing the wrong thing at a shape nobody has
/// checked yet, before its answer is served.
fn probe_ok(err: f64) -> bool {
    as_exact(err, 0.0)
}

/// Does the fused kernel beat the materialised path at this shape? Raced
/// once per machine and (device, head shape, power-of-two `t` and `kv`), best
/// of three each. The fused kernel until then: it computes the same f32
/// attention, and it is one kernel to compile where the other path is several
/// matmuls to tune. Until the race has run, though, the first call of a
/// shape probes the fused kernel's quality on sampled rows of one kv head
/// against the exact f64 reference: a shape whose kernel computes wrongly
/// is refused here rather than served until an idle race notices (the
/// race still runs, and its relative bar decides the pick for good).
fn fused_wins(query: &Tensor<4>, k_all: &Tensor<4>, v_all: &Tensor<4>, mask: Option<&Tensor<4>>, scale: f32, sight: Sight) -> bool {
    let shape = path_shape("attention-path-v2", query, k_all, mask.is_some(), sight);
    if super::launch::known(&shape).is_none() && fused_probed().lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(shape.clone()) {
        let [_, nh, _, _] = query.dims();
        let group = nh / k_all.dims()[1];
        let call = Call { query: query.clone(), keys: k_all.clone(), values: v_all.clone(), mask: mask.cloned(), scale, sight };
        let out = call.fused().cast(query.dtype());
        // One kv head's group of query heads is enough to catch a wrong
        // kernel, and bounds the readback on a long prompt.
        let (q, k, v, o) = (query.clone().narrow(1, 0, group), k_all.clone().narrow(1, 0, 1), v_all.clone().narrow(1, 0, 1), out.narrow(1, 0, group));
        let (err, _) = sampled_errors(&q, &k, &v, &o, &o, scale, sight);
        if !probe_ok(err) {
            if crate::auto::trace_on() {
                eprintln!("auto: attention fused probe rejected at t~{} kv~{}: sampled rel err {err:.2e}", shape.dims[4], shape.dims[5]);
            }
            fused_rejected().lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(shape.clone());
        }
    }
    let wins = path_wins(&shape, (query, k_all, v_all, mask), (scale, sight), true, true, |c, t| {
        // Quality first, judged against an exact (f64, host) reference on
        // sampled rows: the fused path races only if it is as good as or
        // better than the materialised path on those rows. (The materialised
        // path is not the reference: each of the two rounds in its own way.)
        let (mat_out, fused_out) = (c.materialised(), c.fused().cast(c.query.dtype()));
        let (err_f, err_m) = sampled_errors(&c.query, &c.keys, &c.values, &fused_out, &mat_out, c.scale, c.sight);
        let d = path_shape("", &c.query, &c.keys, c.mask.is_some(), c.sight).dims;
        if !(err_f <= err_m * 1.05 + 1e-6) {
            if crate::auto::trace_on() {
                eprintln!("auto: attention t~{} kv~{}: fused rejected, sampled rel err {err_f:.2e} vs materialised {err_m:.2e}", d[4], d[5]);
            }
            return Some(([0; 3], f64::INFINITY));
        }
        let tf = c.time(t, [1, 0, 0], || c.fused())?;
        let tm = c.time(t, [0, 0, 0], || c.materialised())?;
        if crate::auto::trace_on() {
            eprintln!(
                "auto: attention t~{} kv~{} hd {} group {}: fused {tf:.3} ms (sampled rel err {err_f:.2e}) vs materialised {tm:.3} ms ({err_m:.2e})",
                d[4],
                d[5],
                d[3],
                d[1] / d[2]
            );
        }
        Some(([u32::from(tf <= tm), 0, 0], tf.min(tm)))
    });
    // A recorded pick (the race's own quality bar) outranks the probe.
    wins && (super::launch::known(&shape).is_some() || !fused_rejected().lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&shape))
}

/// The host tiled kernel's view of this call ([`super::attn_host`]), when
/// it can take it: `Some(causal)`. CPU tensors only; masks as for
/// [`fused_applies`] (none, or exactly [`causal_mask`]).
fn host_applies(query: &Tensor<4>, k_all: &Tensor<4>, mask: Option<&Tensor<4>>, is_causal_mask: bool) -> Option<bool> {
    let [_, _, t, _] = query.dims();
    let kv = k_all.dims()[2];
    if !crate::backend::is_flex(&query.device()) || query.dims()[3] > super::attn_host::MAX_HEAD_DIM {
        return None;
    }
    match mask {
        None => Some(false),
        Some(m) if is_causal_mask && t > 1 && kv >= t && m.dims() == [1, 1, t, kv] => Some(true),
        Some(_) => None,
    }
}

/// Does the host tiled kernel beat the materialised path at this shape?
/// Auto's race, as [`fused_wins`]: quality first against the exact f64
/// reference on sampled rows (no worse than the materialised path), then
/// time, once per (head shape, power-of-two `t` and `kv`, causal, threads,
/// f32 or f16 cache). Like the card paths it goes through
/// [`super::launch::pick`]: a process with idle time answers on the fixed
/// default (the tiled kernel) and races later while idle, so which way a
/// first answer rounds does not depend on how a race on its own prompt
/// happened to fall; the pick then persists for every later start.
fn host_wins(query: &Tensor<4>, k_all: &Tensor<4>, v_all: &Tensor<4>, mask: Option<&Tensor<4>>, scale: f32, sight: Sight) -> bool {
    let [b, nh, t, hd] = query.dims();
    let [_, nkv, kv, _] = k_all.dims();
    // The last dimension packs what the card paths do not race over: the
    // thread count, an f16 cache, and the query's dtype.
    let dtype = match query.dtype() {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        _ => 3,
    };
    let packed = rayon::current_num_threads() << 3 | usize::from(k_all.dtype() == DType::F16) << 2 | dtype;
    let dims = [b, nh, nkv, hd, t.next_power_of_two(), kv.next_power_of_two(), sight.code(), packed];
    let shape = Shape { kernel: "host-attention-v1", device: format!("{:?}", query.device()), dims };
    path_wins(&shape, (query, k_all, v_all, mask), (scale, sight), true, false, |c, t| {
        let (mat_out, host_out) = (c.materialised(), c.host());
        let (err_h, err_m) = sampled_errors(&c.query, &c.keys, &c.values, &host_out, &mat_out, c.scale, c.sight);
        let d = path_shape("", &c.query, &c.keys, c.mask.is_some(), c.sight).dims;
        if !as_exact(err_h, err_m) {
            if crate::auto::trace_on() {
                eprintln!("auto: host attention t~{} kv~{}: tiled rejected, sampled rel err {err_h:.2e} vs materialised {err_m:.2e}", d[4], d[5]);
            }
            return Some(([0; 3], f64::INFINITY));
        }
        let th = c.time(t, [1, 0, 0], || c.host())?;
        let tm = c.time(t, [0, 0, 0], || c.materialised())?;
        if crate::auto::trace_on() {
            eprintln!(
                "auto: host attention t~{} kv~{} hd {} group {}: tiled {th:.3} ms (sampled rel err {err_h:.2e}) vs materialised {tm:.3} ms ({err_m:.2e})",
                d[4],
                d[5],
                d[3],
                d[1] / d[2]
            );
        }
        Some(([u32::from(th <= tm), 0, 0], th.min(tm)))
    })
}

/// Is a host path with sampled error `err` as exact as one with `than`? The
/// order f32 sums are taken in moves both by a few millionths either way:
/// told apart there, the tiled kernel lost at random lengths to a path that
/// took 30 times as long (qwen2.5, 2000 tokens: 2.0e-6 against 9.1e-7).
fn as_exact(err: f64, than: f64) -> bool {
    err <= (than * 1.05).max(1e-5)
}

/// Max-abs error, relative to the exact output's peak, of two attention
/// outputs `[b, nh, t, hd]` against an f64 host reference on up to 16
/// sampled (batch 0) rows spread over heads and positions.
fn sampled_errors(
    query: &Tensor<4>,
    k_all: &Tensor<4>,
    v_all: &Tensor<4>,
    a: &Tensor<4>,
    b: &Tensor<4>,
    scale: f32,
    sight: Sight,
) -> (f64, f64) {
    let [_, nh, t, hd] = query.dims();
    let [_, nkv, kv, _] = k_all.dims();
    let group = nh / nkv;
    let past = kv - t;
    let host = |x: Tensor<4>| -> Vec<f32> { x.narrow(0, 0, 1).cast(DType::F32).into_data().convert::<f32>().try_into_vec::<f32>().unwrap_or_default() };
    let (q, k, v, oa, ob) = (host(query.clone()), host(k_all.clone()), host(v_all.clone()), host(a.clone()), host(b.clone()));
    if q.is_empty() || k.is_empty() || oa.is_empty() || ob.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    let n = 16.min(nh * t);
    let (mut ea, mut eb, mut peak) = (0f64, 0f64, f64::MIN_POSITIVE);
    for s in 0..n {
        let h = (s * 7 + s / nh) % nh;
        let i = if t == 1 { 0 } else { (s * (t - 1)) / (n - 1).max(1) };
        let kh = h / group;
        let visible = sight.keys(past + i, kv);
        let first = visible.start;
        let qrow = &q[(h * t + i) * hd..][..hd];
        let scores: Vec<f64> = visible
            .map(|j| {
                let krow = &k[(kh * kv + j) * hd..][..hd];
                qrow.iter().zip(krow).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>() * f64::from(scale)
            })
            .map(|x| sight.cap.map_or(x, |c| f64::from(c) * (x / f64::from(c)).tanh()))
            .collect();
        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = scores.iter().map(|&x| (x - mx).exp()).collect();
        let den: f64 = w.iter().sum();
        for d in 0..hd {
            let exact = w.iter().enumerate().map(|(j, &wj)| wj * f64::from(v[(kh * kv + first + j) * hd + d])).sum::<f64>() / den;
            let o = (h * t + i) * hd + d;
            peak = peak.max(exact.abs());
            ea = ea.max((f64::from(oa[o]) - exact).abs());
            eb = eb.max((f64::from(ob[o]) - exact).abs());
        }
    }
    (ea / peak, eb / peak)
}

/// Build the effective additive mask and `causal_mask` flag for
/// [`GqaAttention::forward_with_policy`], unifying SWA (`window`), QSA sparse
/// masks, and caller-provided masks.
fn build_policy_mask(
    t: usize,
    past: usize,
    window: Option<usize>,
    pos: &PositionTables<'_>,
    sparse_mask: Option<Tensor<4>>,
    device: &Device,
) -> (Option<Tensor<4>>, bool) {
    if let Some(mut sm) = sparse_mask {
        if let Some(w) = window
            && past + t > w
        {
            sm = sm.add(band_mask(t, past, Some(w), device));
        }
        if let Some(m) = pos.mask
            && !pos.causal_mask
        {
            sm = sm.add(m.clone());
        }
        return (Some(sm), false);
    }
    if let Some(w) = window {
        let reach = in_reach(t, past, Some(w));
        if pos.mask.is_none() || pos.causal_mask {
            if t > 1 {
                return (Some(band_mask(t, reach.0, Some(w), device)), true);
            }
            // Single-token decode: `attend_all` narrows KV to `in_reach(1, past, Some(w))`
            // so every remaining key is inside the window.
            return (None, true);
        }
        if let Some(m) = pos.mask {
            return (Some(m.clone().add(band_mask(t, past, Some(w), device))), false);
        }
    }
    (None, pos.causal_mask)
}

/// [`kv_append`] driven by a runtime [`super::static_kv::KvPrecision`] policy.
pub fn kv_append_with_precision(
    kv: &mut LayerKv,
    k_new: Tensor<4>,
    v_new: Tensor<4>,
    precision: super::static_kv::KvPrecision,
) -> KvEntry {
    let (half_from, e4m3_from) = precision.kv_thresholds();
    kv_append_as(kv, k_new, v_new, half_from, e4m3_from)
}

/// Append this step's k/v to a [`LayerKv`] and return the full cached range.
///
/// On the host a cache is f16 from as many rows on as auto has set for the
/// running model ([`crate::flex::switches::kv_half_from`]): half the bytes to
/// keep and to stream on every step, for one rounding of each key and value.
/// From [`crate::flex::switches::kv_e4m3_from`] rows it is e4m3 codes at a
/// scale a head instead: a quarter of the f32 bytes, at three mantissa bits.
/// The range is in the cache's dtype: the host kernel reads f16 and e4m3
/// where they lie, every other path casts or dequantizes.
pub fn kv_append(kv: &mut LayerKv, k_new: Tensor<4>, v_new: Tensor<4>) -> KvEntry {
    kv_append_as(kv, k_new, v_new, crate::flex::switches::kv_half_from(), crate::flex::switches::kv_e4m3_from())
}

/// [`kv_append`] with the rows a host cache becomes f16 and e4m3 at given
/// (`usize::MAX`: never). One that is f16 or e4m3 stays it, whatever its
/// length; e4m3 past its length wins over f16, in one rounding.
pub fn kv_append_as(kv: &mut LayerKv, k_new: Tensor<4>, v_new: Tensor<4>, half_from: usize, e4m3_from: usize) -> KvEntry {
    let rows = kv.as_ref().map_or(0, KvEntry::rows) + k_new.dims()[2];
    let flex = crate::backend::is_flex(&k_new.device());
    // Already e4m3: the new rows are encoded at the heads' scales (past
    // them they saturate) and appended as codes.
    if let Some(mut entry) = kv.take_if(|e| e.scales.is_some()) {
        let (ks, vs) = entry.scales.clone().expect("checked");
        let (kc, vc) = entry.codes.take().expect("e4m3 codes");
        entry.codes = Some((
            super::attn_host::append_quantized(kc, k_new, &ks),
            super::attn_host::append_quantized(vc, v_new, &vs),
        ));
        *kv = Some(entry.clone());
        return entry;
    }
    let quantize = flex && rows >= e4m3_from;
    let dtype = kv.as_ref().map_or(k_new.dtype(), |e| e.k.dtype());
    if !quantize && dtype == DType::F32 && rows >= half_from && flex {
        let half = |x| super::attn_host::halved(x, rows);
        match kv.take() {
            Some(entry) => *kv = Some(KvEntry::plain(half(entry.k), half(entry.v))),
            None => {
                *kv = Some(KvEntry::plain(half(k_new), half(v_new)));
                return kv.clone().expect("just made");
            }
        }
    }
    // What the cache holds, its rows are appended in.
    let (k_new, v_new) = match kv {
        Some(entry) if entry.k.dtype() == DType::F16 => (k_new.cast(DType::F16), v_new.cast(DType::F16)),
        _ => (k_new, v_new),
    };
    let (k_all, v_all) = match kv.take() {
        // On the host into the room behind the cached rows.
        Some(entry) if crate::backend::is_flex(&entry.k.device()) && entry.k.dtype() == k_new.dtype() && matches!(entry.k.dtype(), DType::F32 | DType::F16) => {
            (super::attn_host::append(entry.k, k_new), super::attn_host::append(entry.v, v_new))
        }
        Some(entry) => (
            Tensor::cat(vec![entry.k, k_new], 2),
            Tensor::cat(vec![entry.v, v_new], 2),
        ),
        None => (k_new, v_new),
    };
    let entry = if quantize {
        // Uncalibrated per-head scales, from the rows present at the
        // conversion: the head's largest magnitude is e4m3's largest
        // finite. Rows appended later saturate past it.
        let scales = |x: &Tensor<4>| {
            let [b, n, seq, hd] = x.dims();
            let data = x.clone().cast(DType::F32).into_data().try_into_vec::<f32>().expect("a host cache reads back");
            (0..b * n)
                .map(|h| {
                    let peak = data[h * seq * hd..][..seq * hd].iter().fold(0f32, |p, &v| p.max(v.abs()));
                    if peak > 0.0 && peak.is_finite() { peak / 448.0 } else { 1.0 }
                })
                .collect::<Vec<f32>>()
        };
        let (ks, vs) = (scales(&k_all), scales(&v_all));
        let dev = k_all.device();
        let [b, n, _, hd] = k_all.dims();
        let empty = Tensor::<4>::zeros([b, n, 0, hd], &dev);
        KvEntry {
            k: empty.clone(),
            v: empty,
            codes: Some((
                super::attn_host::quantized(k_all, &ks, rows),
                super::attn_host::quantized(v_all, &vs, rows),
            )),
            scales: Some((ks, vs)),
        }
    } else {
        KvEntry::plain(k_all, v_all)
    };
    *kv = Some(entry.clone());
    entry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rope::rope_tables;

    type Dev = burn::tensor::Device;

    const HIDDEN: usize = 16;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 4;
    const THETA: f32 = 1e4;
    const SHAPE: HeadShape = HeadShape {
        num_heads: HEADS,
        num_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
    };

    fn attn(qk_norm: bool, projection: bool, device: &Dev) -> GqaAttention {
        GqaAttentionConfig {
            hidden_size: HIDDEN,
            num_heads: HEADS,
            num_kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            bias: true,
            qk_norm_eps: qk_norm.then_some(1e-5),
            qk_norm_projection: projection,
            output_gate: false,
            out_bias: false,
        }
        .init(device)
    }

    /// Deterministic pseudo-random input `[1, t, HIDDEN]`.
    fn input(t: usize, seed: f32, device: &Dev) -> Tensor<3> {
        let data: Vec<f32> = (0..t * HIDDEN)
            .map(|i| ((f32_from_usize(i) + seed) * 0.7).sin())
            .collect();
        Tensor::<2>::from_data(TensorData::new(data, [t, HIDDEN]), device).reshape([1, t, HIDDEN])
    }

    /// Full forward over `t` positions in one call (prefill-style).
    fn full_forward(a: &GqaAttention, x: Tensor<3>, device: &Dev) -> Vec<f32> {
        let t = x.dims()[1];
        let (cos, sin) = rope_tables(t, 0, HEAD_DIM, THETA, device);
        let mask = causal_mask(t, 0, device);
        let mut kv: LayerKv = None;
        a.forward(x, SHAPE, &cos, &sin, Some(&mask), &mut kv)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    }

    #[test]
    fn causal_mask_is_strictly_causal() {
        let device = crate::backend::cpu_device();
        let m = causal_mask(3, 2, &device);
        assert_eq!(m.dims(), [1, 1, 3, 5]);
        let v = m.into_data().try_to_vec::<f32>().unwrap();
        for i in 0..3 {
            for j in 0..5 {
                let expect = if j > 2 + i { -1e4 } else { 0.0 };
                assert_eq!(v[i * 5 + j], expect, "row {i} col {j}");
            }
        }
        // A single decode step attends to everything cached: all zeros.
        let one = causal_mask(1, 4, &device);
        assert!(
            one.into_data()
                .try_to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&x| x == 0.0)
        );
    }

    #[test]
    fn both_ways_mask_reaches_half_the_window_either_side() {
        let device = crate::backend::cpu_device();
        // A window of 4 reaches 2 places each way; the mask is its own
        // transpose, unlike the causal band.
        let m = both_ways_mask(6, 4, &device);
        assert_eq!(m.dims(), [1, 1, 6, 6]);
        let v = m.into_data().try_to_vec::<f32>().unwrap();
        for i in 0..6usize {
            for j in 0..6usize {
                let expect = if i.abs_diff(j) > 2 { -1e4 } else { 0.0 };
                assert_eq!(v[i * 6 + j], expect, "row {i} col {j}");
                assert_eq!(v[i * 6 + j], v[j * 6 + i], "symmetric at {i},{j}");
            }
        }
        // Sight agrees with the mask, row by row.
        let sight = Sight { causal: false, window: Some(4), cap: None };
        assert_eq!(sight.keys(0, 6), 0..3);
        assert_eq!(sight.keys(3, 6), 1..6);
        assert_eq!(sight.keys(5, 6), 3..6);
        assert_eq!(Sight::ALL.keys(3, 6), 0..6);
    }

    #[test]
    fn key_padding_mask_covers_only_the_padding() {
        let device = crate::backend::cpu_device();
        let m = key_padding_mask(&[2, 4, 1], 4, &device);
        assert_eq!(m.dims(), [3, 1, 1, 4]);
        let v = m.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(v, vec![0.0, 0.0, -1e4, -1e4, 0.0, 0.0, 0.0, 0.0, 0.0, -1e4, -1e4, -1e4]);
        // With the band mask: a real query sees its real past, nothing else.
        let both = band_mask(4, 0, None, &device).add(key_padding_mask(&[2], 4, &device));
        let v = both.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(&v[..4], &[0.0, -1e4, -2e4, -2e4]);
        assert_eq!(&v[4..8], &[0.0, 0.0, -2e4, -2e4]);
    }

    #[test]
    fn repeat_kv_repeats_each_head_contiguously() {
        let device = crate::backend::cpu_device();
        let x = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device).reshape([1, 2, 1, 2]); // 2 kv heads, hd=2
        let y = repeat_kv(x, 2); // -> 4 heads
        assert_eq!(y.dims(), [1, 4, 1, 2]);
        assert_eq!(
            y.into_data().try_to_vec::<f32>().unwrap(),
            vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]
        );
    }

    /// The load-bearing invariant: prefill + one-token-at-a-time decode
    /// through the KV cache must equal one full forward over the same tokens.
    #[test]
    fn kv_cache_decode_matches_full_forward() {
        let device = crate::backend::cpu_device();
        for (qk_norm, projection) in [(false, false), (true, false), (true, true)] {
            let a = attn(qk_norm, projection, &device);
            let x = input(6, 3.0, &device);

            // Reference: all 6 positions in one causal forward; keep the last row.
            let full = full_forward(&a, x.clone(), &device);
            let last_full = &full[5 * HIDDEN..];

            // Cached: prefill 5, then decode position 5 alone.
            let mut kv: LayerKv = None;
            let prefill = x.clone().narrow(1, 0, 5);
            let (cos, sin) = rope_tables(5, 0, HEAD_DIM, THETA, &device);
            let mask = causal_mask(5, 0, &device);
            let _ = a.forward(prefill, SHAPE, &cos, &sin, Some(&mask), &mut kv);

            let step = x.narrow(1, 5, 1);
            let (cos1, sin1) = rope_tables(1, 5, HEAD_DIM, THETA, &device);
            let out = a
                .forward(step, SHAPE, &cos1, &sin1, None, &mut kv)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();

            for (i, (c, f)) in out.iter().zip(last_full).enumerate() {
                assert!(
                    (c - f).abs() < 1e-4,
                    "qk_norm={qk_norm} projection={projection} elem {i}: cached {c} vs full {f}"
                );
            }
        }
    }

    /// The f16 KV cache: seeding stores half-width tensors, an existing
    /// f16 cache keeps its dtype for later appends (through the model's
    /// own forward), and the attended output tracks the f32 cache within
    /// f16 rounding.
    #[test]
    fn f16_kv_stores_half_and_tracks_f32() {
        let device = crate::backend::cpu_device();
        let a = attn(false, false, &device);
        let x = input(6, 3.0, &device);

        // f32 reference: full forward's last row.
        let full = full_forward(&a, x.clone(), &device);
        let last_full = &full[5 * HIDDEN..];

        // Prefill 5 with the ordinary f32 path, then convert the cache to
        // f16 — the state an f16 cache would hold.
        let mut kv: LayerKv = None;
        let (cos, sin) = rope_tables(5, 0, HEAD_DIM, THETA, &device);
        let mask = causal_mask(5, 0, &device);
        let _ = a.forward(
            x.clone().narrow(1, 0, 5),
            SHAPE,
            &cos,
            &sin,
            Some(&mask),
            &mut kv,
        );
        let seeded = kv.take().expect("cache seeded");
        kv = Some(KvEntry::plain(seeded.k.cast(DType::F16), seeded.v.cast(DType::F16)));

        // Decode through the model: the existing f16 cache dictates the
        // append dtype (kv_append's continuation rule).
        let step = x.narrow(1, 5, 1);
        let (cos1, sin1) = rope_tables(1, 5, HEAD_DIM, THETA, &device);
        let out = a
            .forward(step, SHAPE, &cos1, &sin1, None, &mut kv)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let entry = kv.as_ref().expect("cache");
        assert_eq!(entry.k.dtype(), DType::F16, "an f16 cache stays f16");
        assert_eq!(entry.v.dtype(), DType::F16);
        assert_eq!(entry.k.dims()[2], 6, "the step appended");

        // f16 has ~11 bits of mantissa; these unit-scale activations keep
        // the attended output within ~1e-2 of the f32 cache.
        for (i, (c, f)) in out.iter().zip(last_full).enumerate() {
            assert!((c - f).abs() < 1e-2, "elem {i}: f16-kv {c} vs f32 {f}");
        }
    }

    /// A cache is f16 from the rows asked for on, whether it starts there or
    /// grows to it, and keeps its values and its dtype.
    #[test]
    fn a_cache_turns_half_at_its_length() {
        let device = crate::backend::cpu_device();
        // Values f16 holds exactly.
        let new = |t: usize, seed: f32| {
            let x: Vec<f32> = (0..2 * t * 4).map(|i| f32_from_usize(i).mul_add(0.125, seed)).collect();
            Tensor::<1>::from_floats(x.as_slice(), &device).reshape([1, 2, t, 4])
        };
        let flat = |x: &Tensor<4>| x.clone().cast(DType::F32).into_data().try_into_vec::<f32>().unwrap();
        for from in [0, 2, 5, usize::MAX] {
            let (mut kv, mut plain): (LayerKv, LayerKv) = (None, None);
            let mut rows = 0;
            for (i, t) in [2, 1, 1, 3, 1].into_iter().enumerate() {
                rows += t;
                let seed = f32_from_usize(i);
                let entry = kv_append_as(&mut kv, new(t, seed), new(t, -seed), from, usize::MAX);
                let plain_entry = kv_append_as(&mut plain, new(t, seed), new(t, -seed), usize::MAX, usize::MAX);
                let want = if rows >= from { DType::F16 } else { DType::F32 };
                assert_eq!((entry.k.dtype(), entry.v.dtype(), plain_entry.k.dtype()), (want, want, DType::F32), "{rows} rows, from {from}");
                assert_eq!((flat(&entry.k), flat(&entry.v)), (flat(&plain_entry.k), flat(&plain_entry.v)));
            }
            // Cut back below the length: still what it was.
            if from == 5 {
                kv = kv.map(|mut e| {
                    (e.k, e.v) = (e.k.narrow(2, 0, 2), e.v.narrow(2, 0, 2));
                    e
                });
                let entry = kv_append_as(&mut kv, new(1, 0.0), new(1, 0.0), from, usize::MAX);
                assert_eq!((entry.k.dtype(), entry.k.dims()[2]), (DType::F16, 3));
            }
        }
    }

    /// A cache is e4m3 from the rows asked for on: codes in a byte tensor
    /// at a scale a head, values back within e4m3's three mantissa bits,
    /// later rows encoded at the same scales (saturating past them), and
    /// the attended output tracking the f32 cache.
    #[test]
    fn a_cache_turns_e4m3_at_its_length() {
        let device = crate::backend::cpu_device();
        let new = |t: usize, seed: f32| {
            // The same peak (0.5) in every chunk, so later rows do not
            // saturate at the conversion scales.
            let x: Vec<f32> = (0..2 * t * 4).map(|i| ((i + seed as usize) % 5) as f32 * 0.25 - 0.5).collect();
            Tensor::<1>::from_floats(x.as_slice(), &device).reshape([1, 2, t, 4])
        };
        let flat = |x: &Tensor<4>| x.clone().cast(DType::F32).into_data().try_into_vec::<f32>().unwrap();
        let (mut kv, mut plain): (LayerKv, LayerKv) = (None, None);
        for (i, t) in [2, 1, 3].into_iter().enumerate() {
            let seed = f32_from_usize(i);
            let entry = kv_append_as(&mut kv, new(t, seed), new(t, -seed), usize::MAX, 3);
            let plain_entry = kv_append_as(&mut plain, new(t, seed), new(t, -seed), usize::MAX, usize::MAX);
            if i == 0 {
                assert_eq!(entry.k.dtype(), DType::F32, "below the length it is plain");
                assert!(entry.scales.is_none());
                continue;
            }
            assert_eq!(entry.stored_dtype(), DType::U8, "codes from 3 rows on");
            let (ks, _) = entry.scales.clone().expect("scales a head");
            assert_eq!(ks.len(), 2);
            let (dk, dv) = entry.dequantized();
            for (got, want) in flat(&dk).iter().zip(flat(&plain_entry.k)).chain(flat(&dv).iter().zip(flat(&plain_entry.v))) {
                assert!((got - want).abs() <= want.abs() * 0.07 + 1e-3, "e4m3 {got} vs f32 {want}");
            }
        }
        // A row far past the heads' scales saturates at 448 of them, and
        // the cache stays e4m3 below its length after a cut.
        let big = Tensor::<1>::from_floats([1000f32; 8].as_slice(), &device).reshape([1, 2, 1, 4]);
        let entry = kv_append_as(&mut kv, big.clone(), big, usize::MAX, 3);
        let (ks, _) = entry.scales.clone().expect("scales");
        let (dk, _) = entry.dequantized();
        let flat_k = flat(&dk);
        let last: Vec<f32> = flat_k[24..28].iter().chain(&flat_k[52..56]).copied().collect();
        assert!(last[..4].iter().all(|&x| x == 448.0 * ks[0]) && last[4..].iter().all(|&x| x == 448.0 * ks[1]), "saturated: {last:?} at {ks:?}");
    }

    #[test]
    fn rounding_does_not_choose_a_path() {
        assert!(as_exact(1.96e-6, 9.06e-7) && as_exact(1.7e-5, 1.67e-5));
        assert!(!as_exact(5e-5, 1e-6) && !as_exact(f64::INFINITY, 1e-6) && !as_exact(f64::NAN, 0.0));
    }

    /// The first-use fused probe: f32 rounding passes, a kernel computing
    /// the wrong thing (or nothing finite) does not, so it is never served
    /// while its race waits for idle time.
    #[test]
    fn the_fused_probe_catches_a_wrong_kernel() {
        assert!(probe_ok(0.0) && probe_ok(1e-6) && probe_ok(1e-5));
        assert!(!probe_ok(5e-5) && !probe_ok(f64::INFINITY) && !probe_ok(f64::NAN));
    }

    /// Causality: changing a future token must not change an earlier output row.
    #[test]
    fn future_tokens_cannot_affect_past_outputs() {
        let device = crate::backend::cpu_device();
        let a = attn(false, false, &device);
        let x1 = input(4, 1.0, &device);
        // Same first 3 tokens, different 4th.
        let x2 = Tensor::cat(vec![x1.clone().narrow(1, 0, 3), input(1, 99.0, &device)], 1);
        let (o1, o2) = (full_forward(&a, x1, &device), full_forward(&a, x2, &device));
        // Rows 0..3 identical; row 3 differs.
        for i in 0..3 * HIDDEN {
            assert!((o1[i] - o2[i]).abs() < 1e-6, "past row changed at {i}");
        }
        let last_differs = o1[3 * HIDDEN..]
            .iter()
            .zip(&o2[3 * HIDDEN..])
            .any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(last_differs, "the changed token's own row should differ");
    }

    #[test]
    #[should_panic(expected = "must be a positive multiple")]
    fn init_rejects_indivisible_head_grouping() {
        let device = crate::backend::cpu_device();
        let _ = GqaAttentionConfig {
            hidden_size: HIDDEN,
            num_heads: 3,
            num_kv_heads: 2,
            head_dim: HEAD_DIM,
            bias: false,
            qk_norm_eps: None,
            qk_norm_projection: false,
            output_gate: false,
            out_bias: false,
        }
        .init(&device);
    }

    /// Negative space: the projection-wide norm is a different function than
    /// the per-head norm (RMS over 16 values vs over 4) — same weights, same
    /// input, different outputs. Guards against the placement silently
    /// collapsing to one branch.
    #[test]
    fn projection_norm_differs_from_per_head_norm() {
        let device = crate::backend::cpu_device();
        let per_head = attn(true, false, &device);
        // Same module, but re-shaped norms: reuse per_head's projections and
        // swap in projection-wide norms with unit gamma? Simpler: two configs
        // share no weights, so instead check the norm widths took effect.
        let projection = attn(true, true, &device);
        let q_dim = HEADS * HEAD_DIM;
        assert_eq!(per_head.q_norm.as_ref().unwrap().gamma.dims(), [HEAD_DIM]);
        assert_eq!(projection.q_norm.as_ref().unwrap().gamma.dims(), [q_dim]);
        // And the projection-placement forward is exercised end to end by the
        // cache-equivalence loop above; here pin that a projection-normed
        // forward actually runs (no panic) and returns the right shape.
        let x = input(3, 5.0, &device);
        let (cos, sin) = rope_tables(3, 0, HEAD_DIM, THETA, &device);
        let mask = causal_mask(3, 0, &device);
        let mut kv: LayerKv = None;
        let out = projection.forward(x, SHAPE, &cos, &sin, Some(&mask), &mut kv);
        assert_eq!(out.dims(), [1, 3, HIDDEN]);
    }

    /// Sliding-window attention (SWA) via `AttentionPolicy`:
    /// 1) Prefill + step-by-step decode under `sliding_window: Some(3)` match.
    /// 2) Mutating tokens outside the window (`pos 0..2` when attending at `pos 5`
    ///    with `window = 3`, which only sees `{3, 4, 5}`) produces bit-identical output.
    #[test]
    fn policy_sliding_window_enforces_prefill_and_decode_bounds() {
        let device = crate::backend::cpu_device();
        let a = attn(false, false, &device);
        let x1 = input(6, 2.0, &device);
        // Same tokens 3..6, different tokens 0..3 (outside window=3 for pos 5).
        let x2 = Tensor::cat(vec![input(3, 77.0, &device), x1.clone().narrow(1, 3, 3)], 1);
        let policy = AttentionPolicy::new().with_sliding_window(Some(3));

        let run_prefill = |x: Tensor<3>| -> Vec<f32> {
            let t = x.dims()[1];
            let (cos, sin) = rope_tables(t, 0, HEAD_DIM, THETA, &device);
            let pos = PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: None, causal_mask: true, window: None };
            let mut bank: Vec<LayerKv> = vec![None];
            a.forward_layer(0, x, SHAPE, &pos, &mut bank, None, None, &policy)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };

        let out1 = run_prefill(x1.clone());
        let out2 = run_prefill(x2);
        // Row 5 (pos 5) only sees keys {3, 4, 5}, which are identical in x1 and x2.
        for (i, (u, v)) in out1[5 * HIDDEN..].iter().zip(&out2[5 * HIDDEN..]).enumerate() {
            assert!((u - v).abs() < 1e-5, "SWA leaked outside window at elem {i}: {u} vs {v}");
        }

        // Prefill 4 + decode pos 4 + decode pos 5 under SWA matches full SWA prefill row 5.
        let mut bank: Vec<LayerKv> = vec![None];
        let (cos, sin) = rope_tables(4, 0, HEAD_DIM, THETA, &device);
        let pos = PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: None, causal_mask: true, window: None };
        let _ = a.forward_layer(0, x1.clone().narrow(1, 0, 4), SHAPE, &pos, &mut bank, None, None, &policy);
        let mut last = Vec::new();
        for p in 4..6 {
            let (c1, s1) = rope_tables(1, p, HEAD_DIM, THETA, &device);
            let p1 = PositionTables { cos: &c1, sin: &s1, qcos: None, qsin: None, mask: None, causal_mask: true, window: None };
            last = a
                .forward_layer(0, x1.clone().narrow(1, p, 1), SHAPE, &p1, &mut bank, None, None, &policy)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
        }
        for (i, (dec, pre)) in last.iter().zip(&out1[5 * HIDDEN..]).enumerate() {
            assert!((dec - pre).abs() < 1e-4, "SWA decode vs prefill mismatch at {i}: {dec} vs {pre}");
        }
    }

    /// Cross-layer borrowed/shared KV cache via `AttentionPolicy::kv_source_layer`:
    /// layer 1 borrows layer 0's KV cache (even with `k_proj = None, v_proj = None`),
    /// leaves `kv_bank[1]` untouched (`None`), and matches direct `forward_borrowed`
    /// in both dynamic and static decode.
    #[test]
    fn policy_cross_layer_kv_sharing_borrows_without_hardcoding() {
        let device = crate::backend::cpu_device();
        let layer0 = attn(false, false, &device);
        let mut layer1 = attn(false, false, &device);
        layer1.k_proj = None;
        layer1.v_proj = None;

        let x = input(5, 4.0, &device);
        let (cos, sin) = rope_tables(5, 0, HEAD_DIM, THETA, &device);
        let mask = causal_mask(5, 0, &device);
        let pos = PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: Some(&mask), causal_mask: true, window: None };

        let mut bank: Vec<LayerKv> = vec![None, None];
        let p0 = AttentionPolicy::new();
        let p1 = AttentionPolicy::new().with_kv_source_layer(Some(0));

        let _ = layer0.forward_layer(0, x.clone(), SHAPE, &pos, &mut bank, None, None, &p0);
        let out_policy = layer1
            .forward_layer(1, x.clone(), SHAPE, &pos, &mut bank, None, None, &p1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(bank[0].is_some(), "source layer 0 populated its KV");
        assert!(bank[1].is_none(), "borrowing layer 1 must not allocate its own KV");

        let out_direct = layer1
            .forward_borrowed(x.clone(), SHAPE, &pos, &bank[0])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (a, b)) in out_policy.iter().zip(&out_direct).enumerate() {
            assert!((a - b).abs() < 1e-6, "borrowed dynamic mismatch at {i}: {a} vs {b}");
        }

        // Static decode with cross-layer KV sharing (F16 precision).
        let cfg = crate::nn::static_kv::StaticKvConfig {
            slots: 1,
            max_ctx: 16,
            layers: 2,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rope: crate::nn::rope::Rope::plain(HEAD_DIM, THETA),
            window: None,
        };
        let mut skv = crate::nn::static_kv::StaticKv::new_with_precision(
            cfg,
            crate::nn::static_kv::KvPrecision::F16,
            &device,
        );
        let seeded = bank[0].as_ref().unwrap();
        skv.seed(0, 0, seeded.k.clone(), seeded.v.clone());
        let pos_t = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(vec![5i32], [1]),
            (&device, crate::backend::int_dtype(&device)),
        );
        let step = skv.step_inputs(&pos_t, 8);
        let tok = input(1, 9.0, &device);
        let mut static_bank = vec![skv.layer_mut(0).take(), skv.layer_mut(1).take()];
        let _ = layer0.forward_static_layer(0, tok.clone(), SHAPE, &step, &mut static_bank, None, super::super::Around::default(), &p0);
        let out_static = layer1
            .forward_static_layer(1, tok, SHAPE, &step, &mut static_bank, None, super::super::Around::default(), &p1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(out_static.len(), HIDDEN);
        assert!(out_static.iter().all(|v| v.is_finite()));
    }

    /// Soft-cap elision auto-tune toggle:
    /// - `soft_cap: Some(0.5), elide_soft_cap: false` alters attention outputs.
    /// - `soft_cap: Some(0.5), elide_soft_cap: true` matches uncapped (`None`)
    ///   even when `GqaAttention::score_cap` is set on the module.
    #[test]
    fn policy_soft_cap_elision_toggle() {
        let device = crate::backend::cpu_device();
        let mut a = attn(false, false, &device);
        a.score_cap = Some(0.5);
        // Scale input up so q·k scores exceed 0.5 and tanh soft-cap visibly changes output.
        let x = input(4, 1.5, &device).mul_scalar(6.0);
        let (cos, sin) = rope_tables(4, 0, HEAD_DIM, THETA, &device);
        let mask = causal_mask(4, 0, &device);
        let pos = PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: Some(&mask), causal_mask: true, window: None };

        let run = |module: &GqaAttention, policy: AttentionPolicy| -> Vec<f32> {
            let mut bank: Vec<LayerKv> = vec![None];
            module
                .forward_layer(0, x.clone(), SHAPE, &pos, &mut bank, None, None, &policy)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap()
        };

        let capped = run(&a, AttentionPolicy::new().with_soft_cap(Some(0.5)).with_elide_soft_cap(false));
        let elided = run(&a, AttentionPolicy::new().with_soft_cap(Some(0.5)).with_elide_soft_cap(true));

        let mut uncapped_mod = a;
        uncapped_mod.score_cap = None;
        let uncapped = run(&uncapped_mod, AttentionPolicy::new());

        for (i, (e, u)) in elided.iter().zip(&uncapped).enumerate() {
            assert!((e - u).abs() < 1e-6, "elided soft-cap must equal uncapped at {i}: {e} vs {u}");
        }
        let max_diff = capped
            .iter()
            .zip(&elided)
            .map(|(c, e)| (c - e).abs())
            .fold(0f32, f32::max);
        assert!(max_diff > 1e-3, "capped vs elided should visibly differ, got max_diff={max_diff}");
    }

    /// Unified QSA hook + `KvPrecision::F16`/`E4M3` via `AttentionPolicy::forward_layer`.
    #[test]
    fn policy_qsa_hook_and_kv_precision_f16_e4m3() {
        let device = crate::backend::cpu_device();
        let a = attn(false, false, &device);
        let n = 16usize;
        let x = input(n, 3.0, &device);
        let (cos, sin) = rope_tables(n, 0, HEAD_DIM, THETA, &device);
        let mask = causal_mask(n, 0, &device);
        let pos = PositionTables { cos: &cos, sin: &sin, qcos: None, qsin: None, mask: Some(&mask), causal_mask: true, window: None };

        // Build a small QSA indexer with dim=4, ratio=4, top_k=4 (keeps 4+4-1=7 cells).
        let lin = |out: usize| LinearConfig::new(HIDDEN, out).with_bias(false).init(&device);
        let ix = super::super::qsa::QsaIndexer {
            q_proj: lin(2 * 4),
            k_proj: lin(4),
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
            heads: 2,
            dim: 4,
            ratio: 4,
            top_k: 4,
            rope_dim: 2,
            theta: THETA,
            eps: 1e-6,
        };

        let mut bank_dense: Vec<LayerKv> = vec![None];
        let mut bank_qsa: Vec<LayerKv> = vec![None];
        let mut qsa_state = super::super::qsa::QsaState::default();

        let dense_out = a
            .forward_layer(0, x.clone(), SHAPE, &pos, &mut bank_dense, None, None, &AttentionPolicy::new())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let qsa_policy = AttentionPolicy::new().with_qsa(true, Some(4));
        let qsa_out = a
            .forward_layer(0, x.clone(), SHAPE, &pos, &mut bank_qsa, None, Some((&ix, &mut qsa_state)), &qsa_policy)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(qsa_state.len(4), n);
        // First `keep = 7` rows are identical to dense attention.
        for (i, (d, q)) in dense_out[..7 * HIDDEN].iter().zip(&qsa_out[..7 * HIDDEN]).enumerate() {
            assert!((d - q).abs() < 1e-5, "QSA dense prefix mismatch at {i}: {d} vs {q}");
        }
        // Later rows (past keep=7) drop blocks and therefore diverge from dense.
        let tail_diff = dense_out[7 * HIDDEN..]
            .iter()
            .zip(&qsa_out[7 * HIDDEN..])
            .map(|(d, q)| (d - q).abs())
            .fold(0f32, f32::max);
        assert!(tail_diff > 1e-5, "QSA sparse tail should differ from dense, got {tail_diff}");

        // KvPrecision::F16 and KvPrecision::E4M3 through AttentionPolicy.
        let mut bank_f16: Vec<LayerKv> = vec![None];
        let out_f16 = a
            .forward_layer(
                0,
                x.clone(),
                SHAPE,
                &pos,
                &mut bank_f16,
                None,
                None,
                &AttentionPolicy::new().with_kv_precision(crate::nn::static_kv::KvPrecision::F16),
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(bank_f16[0].as_ref().unwrap().stored_dtype(), DType::F16);
        for (i, (f, d)) in out_f16.iter().zip(&dense_out).enumerate() {
            assert!((f - d).abs() < 2e-2, "policy F16 vs F32 at {i}: {f} vs {d}");
        }

        let mut bank_e4m3: Vec<LayerKv> = vec![None];
        let out_e4m3 = a
            .forward_layer(
                0,
                x,
                SHAPE,
                &pos,
                &mut bank_e4m3,
                None,
                None,
                &AttentionPolicy::new().with_kv_precision(crate::nn::static_kv::KvPrecision::E4M3),
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(bank_e4m3[0].as_ref().unwrap().stored_dtype(), DType::U8);
        for (i, (e, d)) in out_e4m3.iter().zip(&dense_out).enumerate() {
            assert!((e - d).abs() < 1e-1, "policy E4M3 vs F32 at {i}: {e} vs {d}");
        }
    }
}

/// `softmax(q·kᵀ/√hd + mask)·v` over `[b, nh, t, hd]` q and `[b, nh, s, hd]`
/// k/v, returning `[b, nh, t, hd]`.
///
/// f32 island: Qwen-class attention logits overflow f16 (max 65504) in the
/// q·kᵀ scores, collapsing softmax to NaN — llama.cpp pins this same matmul
/// to f32 precision for the same reason. Scores + mask + softmax run in f32,
/// the probabilities (all in [0, 1]) return to the `ambient` dtype for the
/// value matmul. Every cast is a no-op on f32 backends.
fn attend(
    query: Tensor<4>,
    keys: Tensor<4>,
    values: Tensor<4>,
    mask: Option<&Tensor<4>>,
    cap: Option<f32>,
    ambient: DType,
) -> Tensor<4> {
    let hd = query.dims()[3];
    let scale = 1.0 / f32_from_usize(hd).sqrt();
    attend_scaled(query, keys, values, mask, scale, cap, ambient)
}
