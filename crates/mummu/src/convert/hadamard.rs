//! Universal conversion-time Walsh–Hadamard rotation pass.
//!
//! Applies an exact orthogonal transform `Q_d = H_d D_s` (`Q_dᵀ Q_d = I_d`) to
//! residual-stream weight pairs during conversion — for any model architecture
//! and any hidden dimension `d` — before AESB tracing and quantization:
//!
//! - Input-reading weights `W_in ∈ ℝ^{u × d}` (`gate`, `up`, `q`, `k`, `v`,
//!   `head`) are right-multiplied: `W_in' = W_in Q_d`.
//! - Output-writing weights `W_out ∈ ℝ^{d × u}` (`down`, `o`, column-layout
//!   `embed`) are left-multiplied: `W_out' = Q_dᵀ W_out` (and row-layout
//!   embeddings `E ∈ ℝ^{V × d}` have each row transformed by `Q_dᵀ`).
//! - Adjacent `RMSNorm` / `LayerNorm` gain `γ` is folded into `W_in` before
//!   rotation (`W_in ← W_in diag(γ)`, `γ ← 1`) so the rotated residual stream
//!   `x' = Q_dᵀ x` satisfies `W_in' x' = W_in x` and
//!   `W_out' φ(W_in' Q_dᵀ x) = Q_dᵀ W_out φ(W_in x)` to floating-point
//!   precision.
//!
//! For power-of-two dimensions `d = 2^k`, `H_d` is the full normalized
//! Sylvester Walsh–Hadamard transform (`O(d log d)` in-place butterfly). For
//! non-power-of-two dimensions, `H_d` is an exact block-diagonal orthogonal
//! Walsh–Hadamard transform — using uniform `2^k`-blocks when `d = 2^k · m`
//! with `2^k ≥ 16` (covering 96, 192, 384, 768, 1536, 3072, …) and exact
//! dyadic power-of-two decomposition otherwise — so `Q_dᵀ Q_d = I_d` holds for
//! every dimension `d ≥ 1`.

use burn::tensor::{Tensor, TensorData};
use mummu_num::{f64_from_usize, narrow};

use crate::nn::hadamard::apply_blocks_fwht;

/// Minimum uniform power-of-two block size before falling back to a dyadic
/// (power-of-two sum) decomposition for non-power-of-two dimensions.
const MIN_UNIFORM_BLOCK: usize = 16;

/// Decompose any `dim > 0` into distinct powers of two from largest to
/// smallest whose sum equals `dim`.
///
/// # Panics
///
/// Panics if `dim == 0`.
#[must_use]
pub fn pow2_decomposition(dim: usize) -> Vec<usize> {
    assert!(dim > 0, "pow2_decomposition: dimension must be positive");
    let mut blocks = Vec::new();
    let mut rem = dim;
    while rem > 0 {
        let bit = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        blocks.push(bit);
        rem -= bit;
    }
    blocks
}

/// Choose the exact power-of-two block partition for dimension `dim > 0`:
///
/// - If `dim` is a power of two: `[dim]` (single full WHT block).
/// - Else if `dim = 2^k · m` with `2^k ≥ 16`: `m` uniform blocks of size `2^k`
///   (matches `nn::hadamard::HadamardSpec`'s uniform block contract).
/// - Else: exact dyadic power-of-two decomposition via [`pow2_decomposition`].
///
/// Every returned block is a positive power of two and their sum equals `dim`.
///
/// # Panics
///
/// Panics if `dim == 0`.
#[must_use]
pub fn block_partition(dim: usize) -> Vec<usize> {
    assert!(dim > 0, "block_partition: dimension must be positive");
    if dim.is_power_of_two() {
        return vec![dim];
    }
    let lsb = 1usize << dim.trailing_zeros();
    if lsb >= MIN_UNIFORM_BLOCK {
        vec![lsb; dim / lsb]
    } else {
        pow2_decomposition(dim)
    }
}

/// Exact orthogonal Walsh–Hadamard rotation `Q_d = H_d D_s ∈ ℝ^{d × d}`,
/// where `H_d = diag(H_{b_0}, H_{b_1}, …)` is block-diagonal orthonormal WHT
/// (`H_dᵀ = H_d`, `H_d² = I_d`) and `D_s = diag(s)` has `s_i ∈ {±1}`.
///
/// Because both factors are orthogonal, `Q_dᵀ Q_d = Q_d Q_dᵀ = I_d` holds for
/// every dimension `d ≥ 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct HadamardRotation {
    dim: usize,
    blocks: Vec<usize>,
    signs: Vec<f32>,
}

impl HadamardRotation {
    /// Build a deterministic randomized sign-flip Walsh–Hadamard rotation
    /// `Q_d = H_d D_s` for dimension `dim` from `seed`.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`.
    #[must_use]
    pub fn new(dim: usize, seed: u64) -> Self {
        let blocks = block_partition(dim);
        let signs = mummu_mix::hadamard::sign_diagonal(seed, dim);
        Self { dim, blocks, signs }
    }

    /// Build a pure (unsigned, `D_s = I_d`) Walsh–Hadamard rotation `H_d` for
    /// dimension `dim`.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`.
    #[must_use]
    pub fn plain(dim: usize) -> Self {
        let blocks = block_partition(dim);
        let signs = vec![1.0f32; dim];
        Self { dim, blocks, signs }
    }

    /// Build a rotation with uniform power-of-two blocks of size `block_size`
    /// dividing `dim` (compatible with [`crate::nn::hadamard::HadamardSpec`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `dim == 0`, `block_size` is not a power of two, or
    /// `block_size` does not divide `dim`.
    pub fn with_block_size(dim: usize, block_size: usize, seed: u64) -> Result<Self, String> {
        if dim == 0 {
            return Err("HadamardRotation: dim must be positive".into());
        }
        if !block_size.is_power_of_two() {
            return Err(format!(
                "HadamardRotation: block_size {block_size} is not a power of two"
            ));
        }
        if !dim.is_multiple_of(block_size) {
            return Err(format!(
                "HadamardRotation: block_size {block_size} does not divide dim {dim}"
            ));
        }
        let blocks = vec![block_size; dim / block_size];
        let signs = mummu_mix::hadamard::sign_diagonal(seed, dim);
        Ok(Self { dim, blocks, signs })
    }

    /// Build a rotation using the exact dyadic power-of-two decomposition of
    /// `dim`.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`.
    #[must_use]
    pub fn with_pow2_decomposition(dim: usize, seed: u64) -> Self {
        let blocks = pow2_decomposition(dim);
        let signs = mummu_mix::hadamard::sign_diagonal(seed, dim);
        Self { dim, blocks, signs }
    }

    /// Build a rotation from explicit power-of-two block sizes and `±1` signs.
    ///
    /// # Errors
    ///
    /// Returns an error if `blocks` is empty, any block is not a power of two,
    /// the block sum does not equal `signs.len()`, or any sign is not `±1.0`.
    pub fn from_parts(blocks: Vec<usize>, signs: Vec<f32>) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err("HadamardRotation: blocks must not be empty".into());
        }
        for &b in &blocks {
            if !b.is_power_of_two() {
                return Err(format!("HadamardRotation: block {b} is not a power of two"));
            }
        }
        let dim: usize = blocks.iter().sum();
        if dim != signs.len() {
            return Err(format!(
                "HadamardRotation: block sum {dim} does not match signs length {}",
                signs.len()
            ));
        }
        for &s in &signs {
            if (s - 1.0).abs() > 0.0 && (s + 1.0).abs() > 0.0 {
                return Err(format!("HadamardRotation: sign {s} is not ±1"));
            }
        }
        Ok(Self { dim, blocks, signs })
    }

    /// The vector / residual-stream dimension `d`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The power-of-two block sizes summing to `d`.
    #[must_use]
    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    /// The `±1` diagonal sign vector `s` of length `d`.
    #[must_use]
    pub fn signs(&self) -> &[f32] {
        &self.signs
    }

    /// If every block has the same size `b`, returns `Some(b)`; otherwise
    /// `None` (dyadic decomposition).
    #[must_use]
    pub fn uniform_block_size(&self) -> Option<usize> {
        let first = *self.blocks.first()?;
        self.blocks.iter().all(|&b| b == first).then_some(first)
    }

    /// Apply `Q_d` in-place to a column vector `x ∈ ℝ^d`:
    /// `x ← Q_d x = H_d (D_s x)` (signs first, then blockwise normalized WHT).
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim()`.
    pub fn apply_vec(&self, x: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.dim,
            "HadamardRotation::apply_vec: expected len {}, got {}",
            self.dim,
            x.len()
        );
        for (v, &s) in x.iter_mut().zip(&self.signs) {
            *v *= s;
        }
        apply_blocks_fwht(x, &self.blocks);
    }

    /// Apply `Q_dᵀ = Q_d⁻¹` in-place to a column vector `x ∈ ℝ^d`:
    /// `x ← Q_dᵀ x = D_s (H_d x)` (blockwise normalized WHT first, then signs).
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim()`.
    pub fn apply_transpose_vec(&self, x: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.dim,
            "HadamardRotation::apply_transpose_vec: expected len {}, got {}",
            self.dim,
            x.len()
        );
        apply_blocks_fwht(x, &self.blocks);
        for (v, &s) in x.iter_mut().zip(&self.signs) {
            *v *= s;
        }
    }

    /// Materialize the dense `d × d` row-major matrix `Q_d` (intended for
    /// verification, diagnostics, and small-dimension tests).
    #[must_use]
    pub fn to_dense(&self) -> Vec<f32> {
        let d = self.dim;
        let mut mat = vec![0.0f32; d * d];
        let mut col = vec![0.0f32; d];
        for j in 0..d {
            col.fill(0.0);
            col[j] = 1.0;
            self.apply_vec(&mut col);
            for i in 0..d {
                mat[i * d + j] = col[i];
            }
        }
        mat
    }

    /// Rotate an input-reading weight matrix `W_in ∈ ℝ^{rows × d}` (row-major;
    /// e.g. `gate`, `up`, `q`, `k`, `v`, `head`) in-place:
    /// `W_in' = W_in Q_d`.
    ///
    /// Because `(W_in Q_d)_{i,:} = (Q_dᵀ (W_in)_{i,:}ᵀ)ᵀ`, this applies `Q_dᵀ`
    /// to each length-`d` row, preserving `W_in' (Q_dᵀ x) = W_in x`.
    ///
    /// # Panics
    ///
    /// Panics if `w.len() != rows * self.dim()`.
    pub fn rotate_input_weight(&self, w: &mut [f32], rows: usize) {
        assert_eq!(
            w.len(),
            rows * self.dim,
            "rotate_input_weight: expected {}x{} ({}), got {}",
            rows,
            self.dim,
            rows * self.dim,
            w.len()
        );
        for row in w.chunks_exact_mut(self.dim) {
            self.apply_transpose_vec(row);
        }
    }

    /// Rotate an output-writing weight matrix `W_out ∈ ℝ^{d × cols}`
    /// (row-major; e.g. `down`, `o`) in-place:
    /// `W_out' = Q_dᵀ W_out`.
    ///
    /// Applies `Q_dᵀ` to each length-`d` column so `W_out' h = Q_dᵀ (W_out h)`.
    ///
    /// # Panics
    ///
    /// Panics if `w.len() != self.dim() * cols`.
    pub fn rotate_output_weight(&self, w: &mut [f32], cols: usize) {
        assert_eq!(
            w.len(),
            self.dim * cols,
            "rotate_output_weight: expected {}x{} ({}), got {}",
            self.dim,
            cols,
            self.dim * cols,
            w.len()
        );
        if cols == 0 {
            return;
        }
        let mut col = vec![0.0f32; self.dim];
        for j in 0..cols {
            for i in 0..self.dim {
                col[i] = w[i * cols + j];
            }
            self.apply_transpose_vec(&mut col);
            for i in 0..self.dim {
                w[i * cols + j] = col[i];
            }
        }
    }

    /// Rotate a row-major embedding table `E ∈ ℝ^{vocab × d}` in-place so each
    /// token row `e_t ∈ ℝ^d` becomes `e_t' = Q_dᵀ e_t`, feeding rotated
    /// activations directly into the residual stream.
    ///
    /// # Panics
    ///
    /// Panics if `embed.len() != vocab * self.dim()`.
    pub fn rotate_embedding_rows(&self, embed: &mut [f32], vocab: usize) {
        self.rotate_input_weight(embed, vocab);
    }

    /// Rotate an output-writing bias `b ∈ ℝ^d` in-place: `b' = Q_dᵀ b`, so
    /// `W_out' h + b' = Q_dᵀ (W_out h + b)`.
    ///
    /// # Panics
    ///
    /// Panics if `bias.len() != self.dim()`.
    pub fn rotate_bias(&self, bias: &mut [f32]) {
        self.apply_transpose_vec(bias);
    }

    /// Universal conversion-time rotation of a residual-stream weight pair
    /// `(W_in ∈ ℝ^{u_in × d}, W_out ∈ ℝ^{d × u_out})`, optionally folding an
    /// adjacent `RMSNorm` / `LayerNorm` gain `γ ∈ ℝ^d` into `W_in` first so the
    /// transformed layer stays mathematically invariant.
    ///
    /// Returns before/after outlier diagnostics (`peak_to_rms`, `kurtosis`)
    /// for both matrices.
    ///
    /// # Panics
    ///
    /// Panics if `w_in`, `w_out`, or `norm_gamma` lengths do not match the
    /// declared dimensions.
    pub fn rotate_residual_pair(
        &self,
        w_in: &mut [f32],
        u_in: usize,
        w_out: &mut [f32],
        u_out: usize,
        norm_gamma: Option<&mut [f32]>,
    ) -> RotationPairReport {
        if let Some(gamma) = norm_gamma {
            fold_norm_gain(w_in, u_in, self.dim, gamma);
        }
        let in_before = OutlierMetrics::of(w_in);
        let out_before = OutlierMetrics::of(w_out);

        self.rotate_input_weight(w_in, u_in);
        self.rotate_output_weight(w_out, u_out);

        let in_after = OutlierMetrics::of(w_in);
        let out_after = OutlierMetrics::of(w_out);
        RotationPairReport {
            input: RotationReport {
                before: in_before,
                after: in_after,
            },
            output: RotationReport {
                before: out_before,
                after: out_after,
            },
        }
    }

    /// Convenience Burn `Tensor<2>` wrapper for [`Self::rotate_input_weight`]
    /// (`[u, d] → W_in Q_d`).
    ///
    /// # Panics
    ///
    /// Panics if `w.dims()[1] != self.dim()`.
    #[must_use]
    pub fn rotate_input_tensor(&self, w: Tensor<2>) -> Tensor<2> {
        let [rows, cols] = w.dims();
        assert_eq!(cols, self.dim, "rotate_input_tensor: cols {cols} != {}", self.dim);
        let device = w.device();
        let mut host = w
            .into_data()
            .convert::<f32>()
            .into_vec::<f32>()
            .expect("f32 tensor");
        self.rotate_input_weight(&mut host, rows);
        Tensor::from_data(TensorData::new(host, [rows, cols]), &device)
    }

    /// Convenience Burn `Tensor<2>` wrapper for [`Self::rotate_output_weight`]
    /// (`[d, u] → Q_dᵀ W_out`).
    ///
    /// # Panics
    ///
    /// Panics if `w.dims()[0] != self.dim()`.
    #[must_use]
    pub fn rotate_output_tensor(&self, w: Tensor<2>) -> Tensor<2> {
        let [rows, cols] = w.dims();
        assert_eq!(rows, self.dim, "rotate_output_tensor: rows {rows} != {}", self.dim);
        let device = w.device();
        let mut host = w
            .into_data()
            .convert::<f32>()
            .into_vec::<f32>()
            .expect("f32 tensor");
        self.rotate_output_weight(&mut host, cols);
        Tensor::from_data(TensorData::new(host, [rows, cols]), &device)
    }

    /// Convenience Burn `Tensor<2>` wrapper for [`Self::rotate_embedding_rows`]
    /// (`[vocab, d] → row-wise Q_dᵀ`).
    ///
    /// # Panics
    ///
    /// Panics if `embed.dims()[1] != self.dim()`.
    #[must_use]
    pub fn rotate_embedding_tensor(&self, embed: Tensor<2>) -> Tensor<2> {
        self.rotate_input_tensor(embed)
    }
}

/// Fold an `RMSNorm` or `LayerNorm` gain vector `γ ∈ ℝ^cols` into an input-reading
/// weight matrix `W_in ∈ ℝ^{rows × cols}` (`W_{i,j} ← W_{i,j} · γ_j`) and
/// reset `γ` to all ones.
///
/// After folding, `RMSNorm` with unit gain commutes with any orthogonal rotation
/// `Q_d`: `RMSNorm(Q_dᵀ x; 1) = Q_dᵀ RMSNorm(x; 1)`, so
/// `(W_in diag(γ) Q_d) RMSNorm(Q_dᵀ x; 1) = W_in RMSNorm(x; γ)`.
///
/// # Panics
///
/// Panics if `w_in.len() != rows * cols` or `gamma.len() != cols`.
pub fn fold_norm_gain(w_in: &mut [f32], rows: usize, cols: usize, gamma: &mut [f32]) {
    assert_eq!(
        w_in.len(),
        rows * cols,
        "fold_norm_gain: expected {rows}x{cols}, got {}",
        w_in.len()
    );
    assert_eq!(
        gamma.len(),
        cols,
        "fold_norm_gain: gamma len {} != cols {cols}",
        gamma.len()
    );
    for row in w_in.chunks_exact_mut(cols) {
        for (w, &g) in row.iter_mut().zip(gamma.iter()) {
            *w *= g;
        }
    }
    gamma.fill(1.0);
}

/// Fold `LayerNorm`'s affine parameters `(γ, β)` into `(W_in, bias_in)`:
/// `bias_in ← bias_in + W_in β`, `W_in ← W_in diag(γ)`, resetting `γ ← 1` and
/// `β ← 0`.
///
/// # Panics
///
/// Panics if `w_in.len() != rows * cols`, `bias_in.len() != rows`,
/// `gamma.len() != cols`, or `beta.len() != cols`.
pub fn fold_layernorm_affine(
    w_in: &mut [f32],
    bias_in: &mut [f32],
    rows: usize,
    cols: usize,
    gamma: &mut [f32],
    beta: &mut [f32],
) {
    assert_eq!(w_in.len(), rows * cols, "fold_layernorm_affine: w_in shape");
    assert_eq!(bias_in.len(), rows, "fold_layernorm_affine: bias_in len");
    assert_eq!(gamma.len(), cols, "fold_layernorm_affine: gamma len");
    assert_eq!(beta.len(), cols, "fold_layernorm_affine: beta len");
    for (i, row) in w_in.chunks_exact_mut(cols).enumerate() {
        let mut shift = 0.0f64;
        for (w, (&g, &b)) in row.iter_mut().zip(gamma.iter().zip(beta.iter())) {
            shift = f64::mul_add(f64::from(*w), f64::from(b), shift);
            *w *= g;
        }
        bias_in[i] = narrow(f64::from(bias_in[i]) + shift);
    }
    gamma.fill(1.0);
    beta.fill(0.0);
}

/// Crest factor (peak-to-RMS ratio): `max_i |x_i| / sqrt(mean(x_i²))`.
///
/// Returns `0.0` for empty or all-zero slices. A perfectly flat vector scores
/// `1.0`; a single spike in an otherwise-zero vector scores `√n`. Orthogonal
/// Hadamard rotation drives spikes toward `O(√(log n))`.
#[must_use]
pub fn peak_to_rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let max_abs = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let mean_sq = x
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        / f64_from_usize(x.len());
    let rms = mean_sq.sqrt();
    if rms == 0.0 {
        return 0.0;
    }
    narrow(f64::from(max_abs) / rms)
}

/// Raw fourth-moment kurtosis: `mean(x_i⁴) / (mean(x_i²))²`.
///
/// Returns `0.0` for empty or all-zero slices. A Gaussian scores `~3.0`,
/// uniform `±1` scores `1.0`, and a single spike scores `n`.
#[must_use]
pub fn kurtosis(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let n = f64_from_usize(x.len());
    let mut sum2 = 0.0f64;
    let mut sum4 = 0.0f64;
    for &v in x {
        let v2 = f64::from(v) * f64::from(v);
        sum2 += v2;
        sum4 = f64::mul_add(v2, v2, sum4);
    }
    let m2 = sum2 / n;
    if m2 == 0.0 {
        return 0.0;
    }
    let m4 = sum4 / n;
    narrow(m4 / (m2 * m2))
}

/// Excess kurtosis (`kurtosis(x) - 3.0`), or `0.0` for empty / all-zero slices.
#[must_use]
pub fn excess_kurtosis(x: &[f32]) -> f32 {
    let k = kurtosis(x);
    if k == 0.0 { 0.0 } else { k - 3.0 }
}

/// Summary outlier statistics for a weight or activation tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlierMetrics {
    pub peak_to_rms: f32,
    pub kurtosis: f32,
    pub max_abs: f32,
    pub rms: f32,
}

impl OutlierMetrics {
    /// Measure outlier statistics on `x`.
    #[must_use]
    pub fn of(x: &[f32]) -> Self {
        if x.is_empty() {
            return Self {
                peak_to_rms: 0.0,
                kurtosis: 0.0,
                max_abs: 0.0,
                rms: 0.0,
            };
        }
        let n = f64_from_usize(x.len());
        let mut max_abs = 0.0f32;
        let mut sum2 = 0.0f64;
        let mut sum4 = 0.0f64;
        for &v in x {
            max_abs = max_abs.max(v.abs());
            let v2 = f64::from(v) * f64::from(v);
            sum2 += v2;
            sum4 = f64::mul_add(v2, v2, sum4);
        }
        let m2 = sum2 / n;
        let rms = m2.sqrt();
        if rms == 0.0 {
            return Self {
                peak_to_rms: 0.0,
                kurtosis: 0.0,
                max_abs: 0.0,
                rms: 0.0,
            };
        }
        let m4 = sum4 / n;
        Self {
            peak_to_rms: narrow(f64::from(max_abs) / rms),
            kurtosis: narrow(m4 / (m2 * m2)),
            max_abs,
            rms: narrow(rms),
        }
    }
}

/// Before/after outlier comparison for one rotated tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationReport {
    pub before: OutlierMetrics,
    pub after: OutlierMetrics,
}

impl RotationReport {
    /// Factor by which `peak_to_rms` dropped (`before / after`; `> 1.0` means
    /// outliers were suppressed).
    #[must_use]
    pub fn peak_to_rms_reduction(&self) -> f32 {
        if self.after.peak_to_rms == 0.0 {
            1.0
        } else {
            self.before.peak_to_rms / self.after.peak_to_rms
        }
    }

    /// Factor by which `kurtosis` dropped (`before / after`; `> 1.0` means
    /// tails were pulled in).
    #[must_use]
    pub fn kurtosis_reduction(&self) -> f32 {
        if self.after.kurtosis == 0.0 {
            1.0
        } else {
            self.before.kurtosis / self.after.kurtosis
        }
    }
}

/// Before/after outlier comparison for a rotated residual-stream weight pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationPairReport {
    pub input: RotationReport,
    pub output: RotationReport,
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_num::f32_from_usize;

    fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for i in 0..rows {
            let mut acc = 0.0f64;
            for j in 0..cols {
                acc += f64::from(w[i * cols + j]) * f64::from(x[j]);
            }
            y[i] = narrow(acc);
        }
        y
    }

    fn silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    fn rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = x
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / f64_from_usize(x.len());
        let inv_rms = 1.0 / (mean_sq + f64::from(eps)).sqrt();
        x.iter()
            .zip(gamma)
            .map(|(&v, &g)| narrow(f64::from(v) * inv_rms * f64::from(g)))
            .collect()
    }

    /// Check `‖Qᵀ Q − I‖_∞ < 1e-5` and `‖Q Qᵀ − I‖_∞ < 1e-5`.
    fn assert_orthogonal(rot: &HadamardRotation, tol: f32) {
        let d = rot.dim();
        let q = rot.to_dense();
        let mut max_qtq = 0.0f32;
        let mut max_qqt = 0.0f32;
        for i in 0..d {
            for j in 0..d {
                let mut qtq = 0.0f64;
                let mut qqt = 0.0f64;
                for k in 0..d {
                    qtq += f64::from(q[k * d + i]) * f64::from(q[k * d + j]);
                    qqt += f64::from(q[i * d + k]) * f64::from(q[j * d + k]);
                }
                let want = if i == j { 1.0 } else { 0.0 };
                max_qtq = max_qtq.max(narrow((qtq - want).abs()));
                max_qqt = max_qqt.max(narrow((qqt - want).abs()));
            }
        }
        assert!(
            max_qtq < tol && max_qqt < tol,
            "dim={d} blocks={:?}: ||Q^T Q - I||_inf = {max_qtq}, ||Q Q^T - I||_inf = {max_qqt}",
            rot.blocks()
        );
    }

    /// 1a. Exact orthogonality `‖Q_dᵀ Q_d − I_d‖_∞ < 1e-5` for power-of-two
    /// dimensions (both randomized signed `Q_d = H_d D_s` and plain `H_d`).
    #[test]
    fn orthogonality_power_of_two() {
        for &d in &[1usize, 2, 16, 64, 256] {
            let signed = HadamardRotation::new(d, 0x5EED + d as u64);
            assert_eq!(signed.blocks(), &[d]);
            assert_orthogonal(&signed, 1e-5);

            let plain = HadamardRotation::plain(d);
            assert_orthogonal(&plain, 1e-5);
        }
    }

    /// 1b. Exact orthogonality `‖Q_dᵀ Q_d − I_d‖_∞ < 1e-5` for non-power-of-two
    /// dimensions (uniform `2^k · m` blocks and dyadic power-of-two fallback).
    #[test]
    fn orthogonality_non_power_of_two() {
        for &d in &[12usize, 77, 96, 100, 192, 384, 768] {
            let rot = HadamardRotation::new(d, 42 + d as u64);
            assert_eq!(rot.blocks().iter().sum::<usize>(), d);
            assert_orthogonal(&rot, 1e-5);

            // Also check explicit dyadic decomposition on uniform-block dims.
            if d <= 192 {
                let dyadic = HadamardRotation::with_pow2_decomposition(d, 99 + d as u64);
                assert_eq!(dyadic.blocks().iter().sum::<usize>(), d);
                assert_orthogonal(&dyadic, 1e-5);
            }
        }
        // Check uniform block sizes for classic transformer hidden sizes.
        assert_eq!(HadamardRotation::new(96, 1).uniform_block_size(), Some(32));
        assert_eq!(HadamardRotation::new(192, 1).uniform_block_size(), Some(64));
        assert_eq!(HadamardRotation::new(384, 1).uniform_block_size(), Some(128));
        assert_eq!(HadamardRotation::new(768, 1).uniform_block_size(), Some(256));
        // Odd / small-lsb dims fall back to dyadic decomposition.
        assert_eq!(HadamardRotation::new(77, 1).blocks(), &[64, 8, 4, 1]);
        assert_eq!(HadamardRotation::new(100, 1).blocks(), &[64, 32, 4]);
    }

    /// 2. Exact functional invariance of a linear / MLP pair
    /// `W_out' φ(W_in' Q_dᵀ x) = Q_dᵀ W_out φ(W_in x)` to `< 1e-5`,
    /// including RMSNorm gain folding and gated SwiGLU MLPs.
    #[test]
    fn linear_and_mlp_functional_invariance() {
        for &(d, u) in &[(64usize, 48usize), (96, 64), (100, 40)] {
            let rot = HadamardRotation::new(d, 777 + d as u64);
            let x: Vec<f32> = (0..d)
                .map(|i| (f32_from_usize(i) * 0.37).sin() * 1.5)
                .collect();
            let gamma: Vec<f32> = (0..d)
                .map(|i| 0.5 + 0.8 * (f32_from_usize(i) * 0.19).cos().abs())
                .collect();
            let w_gate: Vec<f32> = (0..u * d)
                .map(|i| (f32_from_usize(i) * 0.13).sin() * 0.25)
                .collect();
            let w_up: Vec<f32> = (0..u * d)
                .map(|i| (f32_from_usize(i) * 0.17).cos() * 0.25)
                .collect();
            let w_out: Vec<f32> = (0..d * u)
                .map(|i| (f32_from_usize(i) * 0.23).sin() * 0.25)
                .collect();
            let eps = 1e-6f32;

            // Reference unrotated forward: y = W_out (silu(W_gate · RMSNorm(x; γ)) ⊙ (W_up · RMSNorm(x; γ))).
            let xn = rms_norm(&x, &gamma, eps);
            let g_ref = matvec(&w_gate, u, d, &xn);
            let u_ref = matvec(&w_up, u, d, &xn);
            let h_ref: Vec<f32> = g_ref
                .iter()
                .zip(&u_ref)
                .map(|(&g, &up)| silu(g) * up)
                .collect();
            let y_ref = matvec(&w_out, d, u, &h_ref);
            let mut y_ref_rot = y_ref;
            rot.apply_transpose_vec(&mut y_ref_rot);

            // Fold γ into both input matrices and rotate weights.
            let mut w_gate_rot = w_gate;
            let mut w_up_rot = w_up;
            let mut w_out_rot = w_out;
            let mut gamma_gate = gamma.clone();
            let mut gamma_up = gamma;
            let _rep = rot.rotate_residual_pair(
                &mut w_gate_rot,
                u,
                &mut w_out_rot,
                u,
                Some(&mut gamma_gate),
            );
            fold_norm_gain(&mut w_up_rot, u, d, &mut gamma_up);
            rot.rotate_input_weight(&mut w_up_rot, u);
            assert!(gamma_gate.iter().all(|&g| (g - 1.0).abs() == 0.0));

            // Rotated forward on x' = Q_dᵀ x with unit-gain RMSNorm.
            let mut x_rot = x;
            rot.apply_transpose_vec(&mut x_rot);
            let xn_rot = rms_norm(&x_rot, &gamma_gate, eps);
            let g_got = matvec(&w_gate_rot, u, d, &xn_rot);
            let u_got = matvec(&w_up_rot, u, d, &xn_rot);
            let h_got: Vec<f32> = g_got
                .iter()
                .zip(&u_got)
                .map(|(&g, &up)| silu(g) * up)
                .collect();
            let y_got = matvec(&w_out_rot, d, u, &h_got);

            let max_err = y_got
                .iter()
                .zip(&y_ref_rot)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "dim={d} u={u}: max functional invariance error = {max_err}"
            );
        }
    }

    /// 3. Measurable outlier `peak_to_rms` and `kurtosis` reduction on spiky
    /// synthetic activations and weights (power-of-two and non-power-of-two).
    #[test]
    fn outlier_peak_to_rms_and_kurtosis_reduction() {
        for &d in &[256usize, 384, 768] {
            let rot = HadamardRotation::new(d, 12345 + d as u64);

            // Spiky activation vector with a few massive outlier channels.
            let mut act: Vec<f32> = (0..d)
                .map(|i| (f32_from_usize(i) * 0.09).sin() * 0.05)
                .collect();
            act[7] = 50.0;
            act[d / 2 + 3] = -40.0;

            let act_before = OutlierMetrics::of(&act);
            rot.apply_transpose_vec(&mut act);
            let act_after = OutlierMetrics::of(&act);

            assert!(
                act_after.peak_to_rms < act_before.peak_to_rms / 3.0,
                "dim={d}: activation peak_to_rms did not drop enough: {} -> {}",
                act_before.peak_to_rms,
                act_after.peak_to_rms
            );
            assert!(
                act_after.kurtosis < act_before.kurtosis / 5.0,
                "dim={d}: activation kurtosis did not drop enough: {} -> {}",
                act_before.kurtosis,
                act_after.kurtosis
            );

            // Spiky weight pair via `rotate_residual_pair`.
            let u = 16;
            let mut w_in: Vec<f32> = (0..u * d)
                .map(|i| (f32_from_usize(i) * 0.07).cos() * 0.02)
                .collect();
            let mut w_out: Vec<f32> = (0..d * u)
                .map(|i| (f32_from_usize(i) * 0.11).sin() * 0.02)
                .collect();
            for r in 0..u {
                w_in[r * d + 5] = 25.0;
                w_out[11 * u + r] = -30.0;
            }
            let report = rot.rotate_residual_pair(&mut w_in, u, &mut w_out, u, None);
            assert!(
                report.input.peak_to_rms_reduction() > 3.0,
                "dim={d}: input weight peak_to_rms reduction = {}",
                report.input.peak_to_rms_reduction()
            );
            assert!(
                report.output.peak_to_rms_reduction() > 3.0,
                "dim={d}: output weight peak_to_rms reduction = {}",
                report.output.peak_to_rms_reduction()
            );
            assert!(report.input.kurtosis_reduction() > 5.0);
            assert!(report.output.kurtosis_reduction() > 5.0);
        }
    }

    /// Embedding row rotation + output bias rotation keep the residual stream
    /// invariant: `e_t' + W_out' h + b' = Q_dᵀ (e_t + W_out h + b)`.
    #[test]
    fn embedding_and_bias_invariance() {
        let (vocab, d, u) = (4usize, 96usize, 32usize);
        let rot = HadamardRotation::new(d, 31415);
        let embed: Vec<f32> = (0..vocab * d)
            .map(|i| (f32_from_usize(i) * 0.21).sin())
            .collect();
        let w_out: Vec<f32> = (0..d * u)
            .map(|i| (f32_from_usize(i) * 0.17).cos() * 0.2)
            .collect();
        let bias: Vec<f32> = (0..d)
            .map(|i| (f32_from_usize(i) * 0.31).sin() * 0.1)
            .collect();
        let h: Vec<f32> = (0..u)
            .map(|i| (f32_from_usize(i) * 0.43).cos())
            .collect();

        let tok = 2usize;
        let e_ref = &embed[tok * d..(tok + 1) * d];
        let wh_ref = matvec(&w_out, d, u, &h);
        let mut y_ref_rot: Vec<f32> = (0..d).map(|i| e_ref[i] + wh_ref[i] + bias[i]).collect();
        rot.apply_transpose_vec(&mut y_ref_rot);

        let mut embed_rot = embed;
        let mut w_out_rot = w_out;
        let mut bias_rot = bias;
        rot.rotate_embedding_rows(&mut embed_rot, vocab);
        rot.rotate_output_weight(&mut w_out_rot, u);
        rot.rotate_bias(&mut bias_rot);

        let e_got = &embed_rot[tok * d..(tok + 1) * d];
        let wh_got = matvec(&w_out_rot, d, u, &h);
        let max_err = (0..d)
            .map(|i| ((e_got[i] + wh_got[i] + bias_rot[i]) - y_ref_rot[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "embedding + bias error = {max_err}");
    }

    /// `fold_layernorm_affine` preserves `W_in (γ ⊙ x̂ + β) + b_in`.
    #[test]
    fn layernorm_affine_folding() {
        let (rows, cols) = (16usize, 32usize);
        let x_hat: Vec<f32> = (0..cols)
            .map(|i| (f32_from_usize(i) * 0.29).sin())
            .collect();
        let mut gamma: Vec<f32> = (0..cols)
            .map(|i| 0.7 + 0.3 * (f32_from_usize(i) * 0.13).cos())
            .collect();
        let mut beta: Vec<f32> = (0..cols)
            .map(|i| (f32_from_usize(i) * 0.19).sin() * 0.4)
            .collect();
        let mut w: Vec<f32> = (0..rows * cols)
            .map(|i| (f32_from_usize(i) * 0.11).cos() * 0.3)
            .collect();
        let mut bias: Vec<f32> = (0..rows)
            .map(|i| (f32_from_usize(i) * 0.37).sin() * 0.2)
            .collect();

        let affine: Vec<f32> = (0..cols).map(|j| gamma[j] * x_hat[j] + beta[j]).collect();
        let y_ref: Vec<f32> = matvec(&w, rows, cols, &affine)
            .into_iter()
            .zip(&bias)
            .map(|(v, &b)| v + b)
            .collect();

        fold_layernorm_affine(&mut w, &mut bias, rows, cols, &mut gamma, &mut beta);
        assert!(gamma.iter().all(|&g| (g - 1.0).abs() == 0.0));
        assert!(beta.iter().all(|&b| b == 0.0));

        let y_got: Vec<f32> = matvec(&w, rows, cols, &x_hat)
            .into_iter()
            .zip(&bias)
            .map(|(v, &b)| v + b)
            .collect();
        let max_err = y_got
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "layernorm fold error = {max_err}");
    }
}
