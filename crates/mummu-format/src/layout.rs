//! Ragged power-of-2 / sum-of-two-powers-of-2 expert widths, precision tiers,
//! generalized $N$-D lookup roles, and buddy-packed `mmap` byte allocation.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::header::{CACHE_ALIGN, PAGE_ALIGN, align_up};

/// Errors validating expert widths, precisions, or payload layouts.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LayoutError {
    #[error("invalid expert width {0}: must be 0 (skipped layer) or 2^a / 2^a + 2^b with width >= 2")]
    InvalidExpertWidth(usize),
    #[error("precision {stored:?} is higher than source native precision {source_native:?}; redundant up-cast blobs are forbidden")]
    UpcastPrecision { stored: Precision, source_native: Precision },
}

/// Validated expert width: `0` (pathway skips this layer) or a power of two /
/// sum of two powers of two (`2^a` or `2^a + 2^b`, minimum 2 neurons, no upper cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExpertWidth(usize);

impl ExpertWidth {
    /// Zero width — indicates this expert's pathway skips the layer.
    pub const SKIP: Self = Self(0);

    /// Construct a validated [`ExpertWidth`].
    ///
    /// # Errors
    /// Returns [`LayoutError::InvalidExpertWidth`] if `width` is neither `0` nor
    /// a power of two or sum of two distinct powers of two (`>= 2`).
    pub const fn new(width: usize) -> Result<Self, LayoutError> {
        if Self::is_valid(width) {
            Ok(Self(width))
        } else {
            Err(LayoutError::InvalidExpertWidth(width))
        }
    }

    /// Check whether `width` is `0` or decomposes into at most two powers of two (`>= 2`).
    #[must_use]
    pub const fn is_valid(width: usize) -> bool {
        if width == 0 {
            return true;
        }
        if width < 2 {
            return false;
        }
        // `count_ones() <= 2` is exact: 1 bit = 2^a, 2 bits = 2^a + 2^b (b < a).
        // For width >= 2, the only invalid 2-bit cases would be if the lower bit is 1 (e.g. 3 = 2 + 1).
        // Allow both 2^a (count_ones == 1) and 2^a + 2^b (count_ones == 2, including 3 = 2 + 1).
        width.count_ones() <= 2
    }

    /// Raw neuron/unit count.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// Decompose this width into at most two exact power-of-2 tiles `(high, low)`.
    ///
    /// - `0` -> `(0, 0)`
    /// - `2^a` -> `(2^a, 0)`
    /// - `2^a + 2^b` (`b < a`) -> `(2^a, 2^b)`
    #[must_use]
    pub const fn tiles(self) -> (usize, usize) {
        let w = self.0;
        if w == 0 {
            return (0, 0);
        }
        let high = 1usize << (usize::BITS - 1 - w.leading_zeros());
        let low = w - high;
        (high, low)
    }
}

/// Stored weight precision tiers, ordered from smallest to largest.
///
/// `.mummu` v2 stores only the source's native precision plus *lower* tiers —
/// never redundant up-cast blobs (e.g. `F16`/`F32` for weights born in `Q4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// 2-bit native ternary (unified precision tier, no bespoke legacy path).
    Q2,
    Q4,
    Q5,
    Q6,
    Q8,
    F16,
    Bf16,
    F32,
}

impl Precision {
    /// Verify `self` does not exceed `source_native` (forbidding redundant up-casts).
    ///
    /// # Errors
    /// Returns [`LayoutError::UpcastPrecision`] if `self > source_native`.
    pub const fn check_not_upcast(self, source_native: Self) -> Result<(), LayoutError> {
        if (self as u8) <= (source_native as u8) {
            Ok(())
        } else {
            Err(LayoutError::UpcastPrecision { stored: self, source_native })
        }
    }
}

/// Generalized tensor role inside a `.mummu` file (zero model-specific roles).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum TensorRole {
    /// Weight slice belonging to an expert in a `SubMoE` bank.
    ExpertWeight,
    /// Router projection or bias for an adaptive block / `SubMoE`.
    Router,
    /// 1D normalization vector (gain / bias).
    Norm,
    /// Generalized $N$-dimensional indexed lookup table (2D token/pos/type embeddings,
    /// 3D per-layer token embeddings, or arbitrary $N$-D indexed tables).
    Lookup { ndim: usize },
    /// Curve-guided `adjust` correction delta tensor.
    AdjustDelta,
    /// Alignment anchor basis or `Bridge` projection matrix.
    Bridge,
}

/// Byte range inside the `.mummu` payload (relative to `Header::payload_offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ByteSpan {
    pub offset: u64,
    pub len: u64,
}

/// Buddy-style payload packer that groups slices by descending size into
/// 64-byte cache-line and 4 KiB page-aligned regions with zero wasted padding
/// between power-of-2 tiles.
#[derive(Debug, Default)]
pub struct BuddyPacker {
    items: Vec<(usize, u64, u64)>, // (original_idx, len, align)
}

impl BuddyPacker {
    #[must_use]
    pub const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Queue a slice of `len` bytes requiring `align` (clamped to at least [`CACHE_ALIGN`]).
    /// Returns its item index so its final [`ByteSpan`] can be read from [`Self::pack`].
    pub fn push(&mut self, len: u64, page_aligned: bool) -> usize {
        let idx = self.items.len();
        let align = if page_aligned || len >= PAGE_ALIGN { PAGE_ALIGN } else { CACHE_ALIGN };
        self.items.push((idx, len, align));
        idx
    }

    /// Pack all queued slices (largest / strictest alignment first for buddy-style packing)
    /// and return `(spans_in_push_order, total_payload_bytes)`.
    #[must_use]
    pub fn pack(mut self) -> (Vec<ByteSpan>, u64) {
        self.items.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| a.0.cmp(&b.0)));
        let mut spans = vec![ByteSpan { offset: 0, len: 0 }; self.items.len()];
        let mut cursor = 0u64;
        for (idx, len, align) in self.items {
            cursor = align_up(cursor, align);
            spans[idx] = ByteSpan { offset: cursor, len };
            cursor = cursor.saturating_add(len);
        }
        let total = align_up(cursor, PAGE_ALIGN);
        (spans, total)
    }
}
