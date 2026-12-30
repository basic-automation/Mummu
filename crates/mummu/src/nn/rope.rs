//! Rotary position embeddings (`RoPE`), HF duplicated-half layout, computed
//! manually so the same tables serve every architecture (Qwen theta 1e6 vs
//! LFM2 theta 1e6 vs others) and every backend.

use std::sync::Arc;

use burn::tensor::{Device, Tensor, TensorData};
use mummu_num::f32_from_usize;

use super::MAX_CONTEXT_TOKENS;

/// Scaling that depends on how long the sequence has grown, so its divisors
/// are settled per table rather than at load: dynamic NTK and `LongRoPE`, in
/// transformers' semantics. Like transformers, a table built for a longer
/// sequence rotates every position by the longer sequence's factors — keys
/// already cached under a shorter length's factors are not re-rotated.
#[derive(Debug, Clone, PartialEq)]
pub enum Stretch {
    /// Dynamic NTK: plain up to the trained length; past it the base grows
    /// to `theta * ((factor * seq / trained) - (factor - 1))^(dim / (dim - 2))`.
    Dynamic {
        factor: f64,
        /// The context length the checkpoint was trained at.
        trained: usize,
    },
    /// `LongRoPE`: one divisor a pair within the trained length, another
    /// past it, and a gain on the cosines and sines.
    Long {
        short: Arc<[f32]>,
        long: Arc<[f32]>,
        /// The context length the checkpoint was trained at.
        trained: usize,
        /// Said outright, or `None` for
        /// `sqrt(1 + ln(max(seq / trained, 1)) / ln(trained))`.
        attention_factor: Option<f64>,
    },
}

impl Stretch {
    /// The divisors and gain at sequence length `seq` for `dim` rotated
    /// components. Divisors of all ones come back as `None`.
    #[must_use]
    pub fn at(&self, dim: usize, seq: usize) -> (Option<Vec<f32>>, f32) {
        #[allow(clippy::cast_precision_loss)]
        let (seq, d) = (seq as f64, dim as f64);
        #[allow(clippy::cast_possible_truncation)]
        match self {
            Self::Dynamic { factor, trained } => {
                #[allow(clippy::cast_precision_loss)]
                let trained = *trained as f64;
                if seq <= trained || dim <= 2 {
                    return (None, 1.0);
                }
                // freq_k = base'^(-2k/dim) with base' = theta * g^(dim/(dim-2)),
                // so pair k is divided by g^(2k/(dim-2)).
                let g = factor * seq / trained - (factor - 1.0);
                (Some((0..dim / 2).map(|k| g.powf(2.0 * k as f64 / (d - 2.0)) as f32).collect()), 1.0)
            }
            Self::Long { short, long, trained, attention_factor } => {
                #[allow(clippy::cast_precision_loss)]
                let trained_f = *trained as f64;
                let divide = if seq > trained_f { long } else { short };
                let gain = attention_factor.unwrap_or_else(|| (1.0 + (seq / trained_f).max(1.0).ln() / trained_f.ln()).sqrt());
                (Some(divide.to_vec()), gain as f32)
            }
        }
    }
}

/// Queries scaled by position past the trained context (llama-4
/// temperature tuning, as Mistral 3 declares it): a query at position `p`
/// is multiplied by `1 + beta * ln(1 + floor(p / every))`, so scores keep
/// their sharpness as the keys multiply. One at every trained position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueryTemp {
    pub beta: f32,
    /// The trained context: the span each step of the logarithm covers.
    pub every: usize,
}

impl QueryTemp {
    /// The factor on a query at `pos`.
    #[must_use]
    pub fn at(&self, pos: usize) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let steps = (pos / self.every.max(1)) as f32;
        1.0 + self.beta * (1.0 + steps).ln()
    }
}

/// Parameters for YaRN (Yet another RoPE extensioN) frequency scaling and
/// attention temperature factor (`mscale`), matching HF transformers /
/// llama.cpp YaRN semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnConfig {
    /// Context extension scale factor (`s = L' / L`, e.g. `4.0` for 8K -> 32K).
    pub factor: f64,
    /// Original trained context length (`original_max_position_embeddings`).
    pub original_max_position_embeddings: usize,
    /// Fast-rotation boundary (standard default: `32.0`).
    pub beta_fast: f64,
    /// Slow-rotation boundary (standard default: `1.0`).
    pub beta_slow: f64,
    /// Optional explicit attention temperature factor (`mscale`). When `None`,
    /// uses [`yarn_attention_factor`]`(factor)` (`0.1 * ln(factor) + 1.0`).
    pub attention_factor: Option<f64>,
}

impl YarnConfig {
    /// Standard YaRN parameters (`beta_fast = 32.0`, `beta_slow = 1.0`,
    /// default logarithmic attention temperature factor).
    #[must_use]
    pub const fn new(factor: f64, original_max_position_embeddings: usize) -> Self {
        Self {
            factor,
            original_max_position_embeddings,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: None,
        }
    }

    /// Override `(beta_fast, beta_slow)` frequency ramp bounds.
    #[must_use]
    pub const fn with_betas(mut self, beta_fast: f64, beta_slow: f64) -> Self {
        self.beta_fast = beta_fast;
        self.beta_slow = beta_slow;
        self
    }

    /// Override the attention temperature factor (`mscale`).
    #[must_use]
    pub const fn with_attention_factor(mut self, attention_factor: f64) -> Self {
        self.attention_factor = Some(attention_factor);
        self
    }
}

/// Default YaRN attention temperature factor (`sqrt(1/t) = 0.1 * ln(s) + 1.0`
/// for `s > 1`, else `1.0`).
#[must_use]
pub fn yarn_attention_factor(factor: f64) -> f64 {
    if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 }
}

/// The rotation of one attention: how fast each pair of components turns.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    /// Rotated width per head (`head_dim` unless partial `RoPE`).
    pub dim: usize,
    pub theta: f32,
    /// What each pair's frequency is divided by (`dim / 2` of them): how a
    /// context longer than the trained one is reached.
    pub divide: Option<Arc<[f32]>>,
    /// Factor on every cosine and sine: attention scores grow by its square.
    pub gain: f32,
    /// Length-dependent scaling, settled per table; never set together with
    /// `divide`.
    pub stretch: Option<Arc<Stretch>>,
    /// Queries scaled by position ([`QueryTemp`]): their tables carry the
    /// factor row by row, the keys' do not. The whole head must turn, or
    /// the unturned part would go unscaled.
    pub query_temp: Option<QueryTemp>,
}

impl Rope {
    /// Every pair at its own frequency, nothing scaled.
    #[must_use]
    pub const fn plain(dim: usize, theta: f32) -> Self {
        Self { dim, theta, divide: None, gain: 1.0, stretch: None, query_temp: None }
    }

    /// Build a YaRN-scaled [`Rope`] with per-pair NTK-by-parts frequency
    /// divisors and the YaRN attention temperature factor (`gain = mscale`).
    ///
    /// High-frequency pairs (`k <= low`) remain unscaled (`divide = 1.0`),
    /// low-frequency pairs (`k >= high`) are scaled linearly by `cfg.factor`,
    /// and intermediate pairs ramp smoothly in frequency space.
    ///
    /// # Panics
    ///
    /// Panics if `dim` is odd or below 2, `theta <= 0`, `cfg.factor <= 0`,
    /// or `cfg.original_max_position_embeddings == 0`.
    #[must_use]
    pub fn yarn(dim: usize, theta: f32, cfg: YarnConfig) -> Self {
        assert!(dim >= 2 && dim.is_multiple_of(2), "Rope::yarn: dim must be even and >= 2, got {dim}");
        assert!(theta > 0.0, "Rope::yarn: theta must be positive, got {theta}");
        assert!(cfg.factor > 0.0 && cfg.factor.is_finite(), "Rope::yarn: factor must be positive and finite, got {}", cfg.factor);
        assert!(cfg.original_max_position_embeddings > 0, "Rope::yarn: original_max_position_embeddings must be > 0");
        let pairs = dim / 2;
        #[allow(clippy::cast_precision_loss)]
        let (d, trained, base) = (dim as f64, cfg.original_max_position_embeddings as f64, f64::from(theta));
        let tau = std::f64::consts::TAU;
        let at = |beta: f64| d * (trained / (beta * tau)).ln() / (2.0 * base.ln());
        let low = at(cfg.beta_fast).floor().max(0.0);
        let high = at(cfg.beta_slow).ceil().min(d - 1.0);
        let span = (high - low).max(0.001);
        let gain = cfg.attention_factor.unwrap_or_else(|| yarn_attention_factor(cfg.factor));
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let divide: Arc<[f32]> = (0..pairs)
            .map(|k| {
                let slow = ((k as f64 - low) / span).clamp(0.0, 1.0);
                (1.0 / ((1.0 - slow) + slow / cfg.factor)) as f32
            })
            .collect();
        #[allow(clippy::cast_possible_truncation)]
        Self {
            dim,
            theta,
            divide: Some(divide),
            gain: gain as f32,
            stretch: None,
            query_temp: None,
        }
    }

    /// Whether this is [`Self::plain`].
    #[must_use]
    pub fn is_plain(&self) -> bool {
        self.divide.is_none() && self.stretch.is_none() && self.gain.to_bits() == 1f32.to_bits() && self.query_temp.is_none()
    }

    /// The frequency of pair `k`, divided by `divide[k]` when there is one.
    fn frequency(&self, k: usize, divide: Option<&[f32]>) -> f32 {
        let inv = 1.0f32 / self.theta.powf(2.0 * f32_from_usize(k) / f32_from_usize(self.dim));
        divide.map_or(inv, |d| inv / d[k])
    }

    /// Cos/sin tables `[1, 1, t, dim]` for absolute positions
    /// `past..past+t`.
    ///
    /// # Panics
    /// As [`rope_tables`], or for factors that are not one a pair.
    #[must_use]
    pub fn tables(&self, t: usize, past: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
        tables(self, t, past, device, false)
    }

    /// The queries' tables: [`Self::tables`] with each row scaled by
    /// [`QueryTemp::at`] when the model scales its queries, the same
    /// tables when it does not.
    ///
    /// # Panics
    /// As [`Self::tables`].
    #[must_use]
    pub fn query_tables(&self, t: usize, past: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
        tables(self, t, past, device, true)
    }
}

/// `RoPE` cos/sin tables `[1, 1, t, head_dim]` for absolute positions
/// `past..past+t`.
///
/// HF duplicated-half layout (each frequency written to both halves of the
/// head dim, so [`apply_rope`]'s rotate-half math lines up).
///
/// # Panics
///
/// Panics if `t == 0`, if `head_dim` is odd or below 2, or if `past + t`
/// exceeds [`MAX_CONTEXT_TOKENS`].
#[must_use]
pub fn rope_tables(
    t: usize,
    past: usize,
    head_dim: usize,
    theta: f32,
    device: &Device,
) -> (Tensor<4>, Tensor<4>) {
    tables(&Rope::plain(head_dim, theta), t, past, device, false)
}

fn tables(rope: &Rope, t: usize, past: usize, device: &Device, queries: bool) -> (Tensor<4>, Tensor<4>) {
    let head_dim = rope.dim;
    assert!(t >= 1, "rope_tables: need at least one position, got t=0");
    assert!(
        head_dim >= 2 && head_dim.is_multiple_of(2),
        "rope_tables: head_dim must be even and >= 2, got {head_dim}"
    );
    assert!(
        past + t <= MAX_CONTEXT_TOKENS,
        "rope_tables: position {past}+{t} exceeds MAX_CONTEXT_TOKENS ({MAX_CONTEXT_TOKENS})"
    );
    debug_assert!(rope.theta > 0.0, "rope_tables: theta must be positive");
    assert!(rope.divide.as_ref().is_none_or(|d| d.len() == head_dim / 2), "rope_tables: one factor a pair");
    assert!(rope.divide.is_none() || rope.stretch.is_none(), "rope_tables: fixed divisors and a stretch both set");

    // A stretch is settled by the length the table reaches, as transformers
    // settles it by the sequence it is handed.
    let stretched = rope.stretch.as_ref().map(|s| s.at(head_dim, past + t));
    let (divide, gain) = match &stretched {
        Some((divide, gain)) => (divide.as_deref(), rope.gain * gain),
        None => (rope.divide.as_deref(), rope.gain),
    };
    assert!(divide.is_none_or(|d| d.len() == head_dim / 2), "rope_tables: one factor a pair");

    let half = head_dim / 2;
    let mut cos = vec![0f32; t * head_dim];
    let mut sin = vec![0f32; t * head_dim];
    let freq: Vec<f32> = (0..half).map(|k| rope.frequency(k, divide)).collect();
    for i in 0..t {
        let pos = f32_from_usize(past + i);
        let gain = if queries { gain * rope.query_temp.map_or(1.0, |q| q.at(past + i)) } else { gain };
        for k in 0..half {
            let (s, c) = (pos * freq[k]).sin_cos();
            let (s, c) = (s * gain, c * gain);
            cos[i * head_dim + k] = c;
            cos[i * head_dim + k + half] = c;
            sin[i * head_dim + k] = s;
            sin[i * head_dim + k + half] = s;
        }
    }
    // The float dtype comes from the DEVICE — burn 0.22 keeps the element
    // type there as a runtime setting, not on a backend type. Creation sites
    // still name it explicitly rather than riding the unspecified default.
    let dtype = crate::backend::float_dtype(device);
    let cos = Tensor::<2>::from_data(TensorData::new(cos, [t, head_dim]), (device, dtype))
        .reshape([1, 1, t, head_dim]);
    let sin = Tensor::<2>::from_data(TensorData::new(sin, [t, head_dim]), (device, dtype))
        .reshape([1, 1, t, head_dim]);
    (cos, sin)
}

/// `rotate_half`: split the last dim in two, return `cat([-x2, x1])`.
///
/// # Panics
///
/// Panics if the last dim of `x` is odd or below 2.
#[must_use]
pub fn rotate_half(x: Tensor<4>) -> Tensor<4> {
    let dims = x.dims();
    let half = dims[3] / 2;
    assert!(
        dims[3].is_multiple_of(2) && half >= 1,
        "rotate_half: last dim must be even and >= 2, got {}",
        dims[3]
    );
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.narrow(3, half, half);
    Tensor::cat(vec![x2.neg(), x1], 3)
}

/// Apply `RoPE`: `x*cos + rotate_half(x)*sin`. `cos`/`sin` come from
/// [`rope_tables`] and must cover the same `t` and `head_dim` as `x`.
///
/// # Panics
///
/// Panics if `x` and `cos` disagree on `[t, head_dim]`, or (via
/// [`rotate_half`]) if the head dim is odd or below 2.
#[must_use]
pub fn apply_rope(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let (xd, cd) = (x.dims(), cos.dims());
    assert!(
        xd[2] == cd[2] && xd[3] == cd[3],
        "apply_rope: x {xd:?} and tables {cd:?} disagree on [t, head_dim]"
    );
    debug_assert!(
        cos.dims() == sin.dims(),
        "apply_rope: cos/sin shape mismatch"
    );
    if let Some(y) = crate::flex::elementwise::rope(&x, cos, sin) {
        return y;
    }
    let rh = rotate_half(x.clone());
    x.mul(cos.clone()).add(rh.mul(sin.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_vec(t: Tensor<4>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn rope_tables_position_zero_is_identity_rotation() {
        let device = crate::backend::cpu_device();
        let (cos, sin) = rope_tables(1, 0, 8, 1e6, &device);
        assert!(to_vec(cos).iter().all(|&c| (c - 1.0).abs() < 1e-7));
        assert!(to_vec(sin).iter().all(|&s| s.abs() < 1e-7));
    }

    #[test]
    fn rope_tables_are_unit_norm_and_offset_consistent() {
        let device = crate::backend::cpu_device();
        // cos^2 + sin^2 == 1 everywhere.
        let (cos, sin) = rope_tables(3, 2, 16, 1e4, &device);
        let (c, s) = (to_vec(cos), to_vec(sin));
        for (ci, si) in c.iter().zip(&s) {
            assert!((ci * ci + si * si - 1.0).abs() < 1e-5);
        }
        // Row for absolute position 4 must match whether reached via past=2+i=2
        // (prefill) or past=4,t=1 (decode) — the KV-cache offset invariant.
        let (cos_dec, sin_dec) = rope_tables(1, 4, 16, 1e4, &device);
        let (cd, sd) = (to_vec(cos_dec), to_vec(sin_dec));
        assert_eq!(&c[2 * 16..3 * 16], &cd[..]);
        assert_eq!(&s[2 * 16..3 * 16], &sd[..]);
    }

    /// Dynamic NTK by hand: dim 4, factor 2, trained 100. At seq 200 the
    /// growth is g = 2*200/100 - 1 = 3, pair k divided by g^(2k/(dim-2)) =
    /// 3^k. At or under the trained length it is plain.
    #[test]
    fn dynamic_stretch_divides_by_the_grown_base() {
        let s = Stretch::Dynamic { factor: 2.0, trained: 100 };
        assert_eq!(s.at(4, 100), (None, 1.0));
        assert_eq!(s.at(4, 50), (None, 1.0));
        let (divide, gain) = s.at(4, 200);
        assert_eq!(divide.as_deref(), Some([1.0, 3.0].as_slice()));
        assert!((gain - 1.0).abs() < 1e-9);
        // seq 300: g = 2*3 - 1 = 5, divisors 5^k.
        assert_eq!(s.at(4, 300).0.as_deref(), Some([1.0, 5.0].as_slice()));
    }

    /// `LongRoPE` by hand: short within the trained length, long past it;
    /// the unsaid gain at seq = trained^2 is sqrt(1 + ln(trained)/ln(trained))
    /// = sqrt(2), and 1 at the trained length itself.
    #[test]
    fn long_stretch_switches_divisors_and_gains() {
        let s = Stretch::Long { short: [1.0, 2.0].into(), long: [3.0, 4.0].into(), trained: 100, attention_factor: None };
        let (divide, gain) = s.at(4, 100);
        assert_eq!(divide.as_deref(), Some([1.0, 2.0].as_slice()));
        assert!((gain - 1.0).abs() < 1e-6, "{gain}");
        let (divide, gain) = s.at(4, 10_000);
        assert_eq!(divide.as_deref(), Some([3.0, 4.0].as_slice()));
        assert!((gain - std::f32::consts::SQRT_2).abs() < 1e-6, "{gain}");
        // Said outright, the gain is that at any length.
        let s = Stretch::Long { short: [1.0].into(), long: [1.0].into(), trained: 100, attention_factor: Some(1.5) };
        assert!((s.at(2, 10_000).1 - 1.5).abs() < 1e-9);
    }

    /// Temperature tuning by hand: beta 0.1 every 16,384 — one through the
    /// trained context, `1 + 0.1 ln 2` at its end, `1 + 0.1 ln 3` a span
    /// later; the keys' rows never move.
    #[test]
    fn query_tables_scale_by_position_and_key_tables_do_not() {
        let device = crate::backend::cpu_device();
        let rope = Rope { query_temp: Some(QueryTemp { beta: 0.1, every: 16_384 }), ..Rope::plain(4, 1e4) };
        assert_eq!(rope.query_temp.unwrap().at(16_383), 1.0);
        for (pos, want) in [(16_384, 1.0 + 0.1 * 2f32.ln()), (32_768, 1.0 + 0.1 * 3f32.ln())] {
            let (qc, qs) = rope.query_tables(1, pos, &device);
            let (kc, ks) = rope.tables(1, pos, &device);
            for (q, k) in to_vec(qc).iter().zip(to_vec(kc)).chain(to_vec(qs).iter().zip(to_vec(ks))) {
                assert!((q - k * want).abs() < 1e-6, "pos {pos}: {q} vs {k} * {want}");
            }
        }
        // No temperature: the queries' tables are the keys'.
        let plain = Rope::plain(4, 1e4);
        assert_eq!(to_vec(plain.query_tables(2, 3, &device).0), to_vec(plain.tables(2, 3, &device).0));
    }

    #[test]
    fn rotate_half_swaps_and_negates() {
        let device = crate::backend::cpu_device();
        let x = Tensor::<1>::from_floats([1.0, 2.0, 3.0, 4.0], &device).reshape([1, 1, 1, 4]);
        assert_eq!(to_vec(rotate_half(x)), vec![-3.0, -4.0, 1.0, 2.0]);
    }

    #[test]
    fn apply_rope_at_position_zero_is_identity() {
        let device = crate::backend::cpu_device();
        let x = Tensor::<1>::from_floats([0.5, -1.5, 2.0, 3.5], &device).reshape([1, 1, 1, 4]);
        let (cos, sin) = rope_tables(1, 0, 4, 1e6, &device);
        let y = apply_rope(x.clone(), &cos, &sin);
        let (xv, yv) = (to_vec(x), to_vec(y));
        for (a, b) in xv.iter().zip(&yv) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    #[should_panic(expected = "head_dim must be even")]
    fn rope_tables_rejects_odd_head_dim() {
        let device = crate::backend::cpu_device();
        let _ = rope_tables(1, 0, 7, 1e6, &device);
    }

    #[test]
    #[should_panic(expected = "MAX_CONTEXT_TOKENS")]
    fn rope_tables_rejects_runaway_positions() {
        let device = crate::backend::cpu_device();
        let _ = rope_tables(1, MAX_CONTEXT_TOKENS, 8, 1e6, &device);
    }

    /// YaRN frequency scaling + attention temperature factor verified beyond
    /// 16,384 tokens (20K–32K): high-frequency pairs stay unscaled,
    /// low-frequency pairs scale by `factor`, `cos^2 + sin^2 == mscale^2`,
    /// prefill/decode offset consistency holds, and relative-position dot
    /// products are shift-invariant at 24K+ tokens.
    #[test]
    fn yarn_stretched_positions_beyond_16k_match_frequency_and_temperature() {
        let device = crate::backend::cpu_device();
        let dim = 64usize;
        let theta = 10_000.0f32;
        let factor = 4.0f64;
        let trained = 8_192usize;
        let cfg = YarnConfig::new(factor, trained);
        let rope = Rope::yarn(dim, theta, cfg);

        // Verify attention temperature factor: 0.1 * ln(4) + 1.0.
        let want_gain = (0.1 * factor.ln() + 1.0) as f32;
        assert!((rope.gain - want_gain).abs() < 1e-6, "gain {} vs {want_gain}", rope.gain);

        // Verify per-pair frequency ramp bounds: pair 0 is high-freq (unscaled),
        // last pair is low-freq (scaled by factor), monotonic non-decreasing.
        let div = rope.divide.as_ref().expect("yarn sets divisors");
        assert_eq!(div.len(), dim / 2);
        assert!((div[0] - 1.0).abs() < 1e-6, "fast pair should be unscaled, got {}", div[0]);
        assert!((div[dim / 2 - 1] - factor as f32).abs() < 1e-5, "slow pair should scale by factor, got {}", div[dim / 2 - 1]);
        for w in div.windows(2) {
            assert!(w[1] >= w[0] - 1e-6, "divisors must be monotonic: {} -> {}", w[0], w[1]);
        }

        // Verify stretched positions past 16,384 tokens (20,480 and 32,764..32,768).
        for &pos in &[20_480usize, 24_576, 32_764] {
            let (cos, sin) = rope.tables(4, pos, &device);
            let (c, s) = (to_vec(cos), to_vec(sin));
            assert!(c.iter().chain(&s).all(|v| v.is_finite()), "non-finite at pos {pos}");
            // Norm of each (cos, sin) pair equals gain^2 (the YaRN temperature factor^2).
            for (ci, si) in c.iter().zip(&s) {
                let norm2 = ci * ci + si * si;
                assert!((norm2 - want_gain * want_gain).abs() < 1e-4, "pos {pos}: norm2={norm2} vs {}", want_gain * want_gain);
            }
            // Prefill row 3 at `pos` matches single-token decode at `pos + 3`.
            let (cd, sd) = rope.tables(1, pos + 3, &device);
            assert_eq!(&c[3 * dim..4 * dim], &to_vec(cd)[..], "cos offset mismatch at {}", pos + 3);
            assert_eq!(&s[3 * dim..4 * dim], &to_vec(sd)[..], "sin offset mismatch at {}", pos + 3);
        }

        // Verify relative-position invariance of q·k at 24,576 vs 100 tokens
        // for the same offset delta = 17, including the mscale^2 score gain.
        let q_vec: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37).sin()).collect();
        let k_vec: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.53 + 1.0).cos()).collect();
        let q = Tensor::<1>::from_floats(q_vec.as_slice(), &device).reshape([1, 1, 1, dim]);
        let k = Tensor::<1>::from_floats(k_vec.as_slice(), &device).reshape([1, 1, 1, dim]);
        let dot_at = |p: usize, delta: usize| -> f32 {
            let (cq, sq) = rope.tables(1, p + delta, &device);
            let (ck, sk) = rope.tables(1, p, &device);
            let rq = to_vec(apply_rope(q.clone(), &cq, &sq));
            let rk = to_vec(apply_rope(k.clone(), &ck, &sk));
            rq.iter().zip(&rk).map(|(a, b)| a * b).sum()
        };
        let d_near = dot_at(100, 17);
        let d_far = dot_at(24_576, 17);
        assert!((d_near - d_far).abs() < 1e-3, "relative dot product drifted past 16K: near={d_near} vs far={d_far}");

        // Compare against unscaled gain=1.0 version to confirm temperature factor^2 scales dot product.
        let no_temp = Rope::yarn(dim, theta, cfg.with_attention_factor(1.0));
        let (cq, sq) = no_temp.tables(1, 24_576 + 17, &device);
        let (ck, sk) = no_temp.tables(1, 24_576, &device);
        let d_unit: f32 = to_vec(apply_rope(q, &cq, &sq))
            .iter()
            .zip(to_vec(apply_rope(k, &ck, &sk)))
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            (d_far - d_unit * want_gain * want_gain).abs() < 1e-3,
            "temperature scaling mismatch: {d_far} vs {} * {}",
            d_unit,
            want_gain * want_gain
        );
    }

    /// Dynamic NTK and LongRoPE stretch tables past 16,384 tokens (20K–32K).
    #[test]
    fn dynamic_and_long_stretch_beyond_16k_produce_finite_scaled_tables() {
        let device = crate::backend::cpu_device();
        let dyn_rope = Rope {
            stretch: Some(Arc::new(Stretch::Dynamic { factor: 4.0, trained: 8_192 })),
            ..Rope::plain(16, 1e4)
        };
        let (c, s) = dyn_rope.tables(2, 24_576, &device);
        let (cv, sv) = (to_vec(c), to_vec(s));
        for (ci, si) in cv.iter().zip(&sv) {
            assert!(ci.is_finite() && si.is_finite());
            assert!((ci * ci + si * si - 1.0).abs() < 1e-4);
        }

        let long_rope = Rope {
            stretch: Some(Arc::new(Stretch::Long {
                short: vec![1.0; 8].into(),
                long: vec![2.0; 8].into(),
                trained: 8_192,
                attention_factor: None,
            })),
            ..Rope::plain(16, 1e4)
        };
        let seq = 32_768usize;
        let want_gain = (1.0 + (seq as f64 / 8_192.0).ln() / 8_192.0f64.ln()).sqrt() as f32;
        let (c, s) = long_rope.tables(1, seq - 1, &device);
        for (ci, si) in to_vec(c).iter().zip(to_vec(s)) {
            assert!(((ci * ci + si * si) - want_gain * want_gain).abs() < 1e-4);
        }
    }
}
