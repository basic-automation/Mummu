//! Universal device-agnostic recorded-step capture and replay (Phase 4).
//!
//! Abstracts recorded-step execution across every backend and `.mummu` v2
//! model:
//! - NVIDIA CUDA Graphs (`CaptureBackend::CudaGraph`)
//! - Pre-recorded Vulkan `VkCommandBuffer` (`CaptureBackend::VulkanCommandBuffer`)
//! - Apple Metal Indirect Command Buffers (`CaptureBackend::MetalIndirectCommandBuffer`)
//! - AMD ROCm HIP Graphs (`CaptureBackend::HipGraph`)
//! - Pre-planned static op tapes on CPU (`CaptureBackend::CpuStaticOpTape`)
//!
//! Key capabilities:
//! - [`StepKey`] uniquely keys recorded steps by batch size, bucketed KV
//!   capacity, active-slot / role / splice mask hash, and vision-splice flag.
//! - [`SharedStepArena`] reuses one working-memory arena across sequential
//!   recorded parts so split / multi-part recordings never multiply scratch
//!   VRAM.
//! - [`RecordedStepTape`] executes a deterministic static op tape on CPU and
//!   fallback paths, or invokes a pluggable [`RecordedBackendHook`] on GPU
//!   backends, with fused [`EndOfStepPick`] (greedy argmax / top-k) and
//!   OOM-safe fallback ([`ReplayOutcome`]).
//! - First-class support for spliced multimodal vision prefills
//!   ([`VisionSpliceRange`]) and encoder / speculative-drafting static steps
//!   ([`StepKind`]).

use std::collections::HashMap;

use burn::tensor::{Device, Tensor};

pub use crate::capture::{CaptureBackend, DeviceTarget, ReplayOutcome, oom_safe_replay};
use crate::onboard::place::short_of_memory;

/// Role of a recorded static step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StepKind {
    /// Autoregressive decode step (1 token per active slot).
    #[default]
    Decode,
    /// Multimodal prefill step carrying spliced vision-tower embeddings.
    VisionPrefill,
    /// Static encoder forward step (vision/audio/embedding tower).
    Encoder,
    /// Speculative drafting static step (draft model / drafting head).
    Draft,
}

impl StepKind {
    const fn tag(self) -> u64 {
        match self {
            Self::Decode => 0x01,
            Self::VisionPrefill => 0x02,
            Self::Encoder => 0x03,
            Self::Draft => 0x04,
        }
    }
}

/// Contiguous span of prompt placeholder positions replaced by vision-tower
/// embeddings during a multimodal prefill step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionSpliceRange {
    /// First token position in the prompt where vision embeddings are spliced.
    pub start_pos: usize,
    /// Number of consecutive vision tokens spliced starting at `start_pos`.
    pub token_count: usize,
}

impl VisionSpliceRange {
    /// Construct a new splice range.
    #[must_use]
    pub const fn new(start_pos: usize, token_count: usize) -> Self {
        Self {
            start_pos,
            token_count,
        }
    }

    /// Exclusive end position of the splice range.
    #[must_use]
    pub const fn end_pos(self) -> usize {
        self.start_pos.saturating_add(self.token_count)
    }

    /// Whether `pos` falls inside this splice range.
    #[must_use]
    pub const fn contains(self, pos: usize) -> bool {
        pos >= self.start_pos && pos < self.end_pos()
    }

    /// Whether this splice range covers zero tokens.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.token_count == 0
    }
}

/// Deterministic 64-bit FNV-1a hasher for step-key masks.
struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    const fn write_u64(&mut self, value: u64) {
        let bytes = value.to_le_bytes();
        let mut i = 0;
        while i < bytes.len() {
            self.0 ^= bytes[i] as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
            i += 1;
        }
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

/// Compute a deterministic hash over step role, active-slot mask, extra shape
/// discriminant (e.g. encoder sequence length or draft width), and vision
/// splice ranges.
#[must_use]
pub fn compute_active_mask_hash(
    kind: StepKind,
    active_slots: &[bool],
    extra: u64,
    splices: &[VisionSpliceRange],
) -> u64 {
    let mut h = Fnv1a::new();
    h.write_u64(kind.tag());
    h.write_u64(extra);
    h.write_u64(active_slots.len() as u64);
    for &active in active_slots {
        h.write_u64(u64::from(active));
    }
    h.write_u64(splices.len() as u64);
    for s in splices {
        h.write_u64(s.start_pos as u64);
        h.write_u64(s.token_count as u64);
    }
    h.finish()
}

/// Cache key uniquely identifying a recorded static step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StepKey {
    /// Slot tier / batch size of the recorded step.
    pub batch_size: usize,
    /// Bucketed KV capacity (`0` for stateless encoder steps).
    pub kv_bucket: usize,
    /// Deterministic hash of the active-slot mask, step kind, and any vision
    /// splice geometry.
    pub active_mask_hash: u64,
    /// Whether this step splices multimodal vision embeddings.
    pub has_vision_splice: bool,
}

impl StepKey {
    /// Key for an autoregressive decode step.
    #[must_use]
    pub fn decode(batch_size: usize, kv_bucket: usize, active_slots: &[bool]) -> Self {
        Self {
            batch_size,
            kv_bucket,
            active_mask_hash: compute_active_mask_hash(StepKind::Decode, active_slots, 0, &[]),
            has_vision_splice: false,
        }
    }

    /// Key for a spliced multimodal vision prefill step.
    #[must_use]
    pub fn vision_prefill(
        batch_size: usize,
        kv_bucket: usize,
        active_slots: &[bool],
        splices: &[VisionSpliceRange],
    ) -> Self {
        let has_vision_splice = splices.iter().any(|s| !s.is_empty());
        Self {
            batch_size,
            kv_bucket,
            active_mask_hash: compute_active_mask_hash(
                StepKind::VisionPrefill,
                active_slots,
                0,
                splices,
            ),
            has_vision_splice,
        }
    }

    /// Key for a static encoder step (stateless: `kv_bucket == 0`).
    #[must_use]
    pub fn encoder(batch_size: usize, seq_len: usize) -> Self {
        Self {
            batch_size,
            kv_bucket: 0,
            active_mask_hash: compute_active_mask_hash(
                StepKind::Encoder,
                &[],
                seq_len as u64,
                &[],
            ),
            has_vision_splice: false,
        }
    }

    /// Key for a speculative drafting static step.
    #[must_use]
    pub fn draft(
        batch_size: usize,
        kv_bucket: usize,
        draft_tokens: usize,
        active_slots: &[bool],
    ) -> Self {
        Self {
            batch_size,
            kv_bucket,
            active_mask_hash: compute_active_mask_hash(
                StepKind::Draft,
                active_slots,
                draft_tokens as u64,
                &[],
            ),
            has_vision_splice: false,
        }
    }
}

/// Sub-allocation handle inside a [`SharedStepArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArenaSlice {
    /// Recorded part that owns this slice during its turn.
    pub part_id: usize,
    /// Byte offset from the start of the shared arena.
    pub offset: usize,
    /// Length in bytes.
    pub len: usize,
}

impl ArenaSlice {
    /// Number of `f32` elements fitting in this slice.
    #[must_use]
    pub const fn len_f32(self) -> usize {
        self.len / std::mem::size_of::<f32>()
    }
}

/// Shared working-memory arena reused across sequential recorded parts so
/// split/multi-part recordings hold only the high-water mark of scratch memory
/// rather than the sum across all parts.
#[derive(Debug, Clone)]
pub struct SharedStepArena {
    alignment: usize,
    current_part: usize,
    cursor: usize,
    peak_bytes: usize,
    cumulative_requested: usize,
    parts_recorded: usize,
    /// Backing storage in `f32` units for CPU static op tape execution.
    host_buf: Vec<f32>,
}

impl SharedStepArena {
    /// Create a shared arena with `alignment` bytes (clamped to a power of two
    /// of at least 4 bytes for `f32` alignment).
    #[must_use]
    pub fn new(alignment: usize) -> Self {
        let align = alignment.max(std::mem::size_of::<f32>()).next_power_of_two();
        Self {
            alignment: align,
            current_part: 0,
            cursor: 0,
            peak_bytes: 0,
            cumulative_requested: 0,
            parts_recorded: 0,
            host_buf: Vec::new(),
        }
    }

    /// Create a shared arena pre-reserved to `initial_bytes`.
    #[must_use]
    pub fn with_capacity(initial_bytes: usize, alignment: usize) -> Self {
        let mut arena = Self::new(alignment);
        let aligned = align_up(initial_bytes, arena.alignment);
        arena.peak_bytes = aligned;
        arena
            .host_buf
            .resize(aligned.div_ceil(std::mem::size_of::<f32>()), 0.0);
        arena
    }

    /// Begin recording or executing sequential `part_id`, resetting the bump
    /// cursor to byte 0 so this part reuses the same backing memory as earlier
    /// parts.
    pub const fn begin_part(&mut self, part_id: usize) {
        self.current_part = part_id;
        self.cursor = 0;
        self.parts_recorded += 1;
    }

    /// Allocate `bytes` from the shared arena for the current part.
    ///
    /// # Panics
    ///
    /// Panics if byte offset arithmetic overflows `usize`.
    pub fn alloc_bytes(&mut self, bytes: usize) -> ArenaSlice {
        let offset = align_up(self.cursor, self.alignment);
        let end = offset
            .checked_add(bytes)
            .expect("SharedStepArena byte offset overflow");
        self.cursor = end;
        self.cumulative_requested = self.cumulative_requested.saturating_add(bytes);
        let aligned_end = align_up(end, self.alignment);
        if aligned_end > self.peak_bytes {
            self.peak_bytes = aligned_end;
            let words = aligned_end.div_ceil(std::mem::size_of::<f32>());
            if self.host_buf.len() < words {
                self.host_buf.resize(words, 0.0);
            }
        }
        ArenaSlice {
            part_id: self.current_part,
            offset,
            len: bytes,
        }
    }

    /// Allocate space for `count` `f32` values from the shared arena.
    pub fn alloc_f32(&mut self, count: usize) -> ArenaSlice {
        self.alloc_bytes(count.saturating_mul(std::mem::size_of::<f32>()))
    }

    /// Backing capacity in bytes (the high-water mark across all recorded parts).
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Total bytes requested across all parts (before reuse).
    #[must_use]
    pub const fn cumulative_requested_bytes(&self) -> usize {
        self.cumulative_requested
    }

    /// Number of parts started via [`Self::begin_part`].
    #[must_use]
    pub const fn parts_recorded(&self) -> usize {
        self.parts_recorded
    }

    /// Ratio of cumulative requested scratch bytes to actual arena capacity
    /// (`>= 1.0` once reused across multiple parts).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn reuse_ratio(&self) -> f64 {
        if self.peak_bytes == 0 {
            1.0
        } else {
            self.cumulative_requested as f64 / self.peak_bytes as f64
        }
    }

    /// Borrow `slice` as an immutable `&[f32]` view into the host backing store.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is out of bounds or not `f32`-aligned.
    #[must_use]
    pub fn slice_f32(&self, slice: ArenaSlice) -> &[f32] {
        let word_off = slice.offset / std::mem::size_of::<f32>();
        let word_len = slice.len_f32();
        &self.host_buf[word_off..word_off + word_len]
    }

    /// Borrow `slice` as a mutable `&mut [f32]` view into the host backing store.
    ///
    /// # Panics
    ///
    /// Panics if `slice` is out of bounds or not `f32`-aligned.
    pub fn slice_f32_mut(&mut self, slice: ArenaSlice) -> &mut [f32] {
        let word_off = slice.offset / std::mem::size_of::<f32>();
        let word_len = slice.len_f32();
        &mut self.host_buf[word_off..word_off + word_len]
    }

    /// Release all backing memory and reset counters (e.g. on OOM recovery).
    pub fn release(&mut self) {
        self.cursor = 0;
        self.peak_bytes = 0;
        self.cumulative_requested = 0;
        self.parts_recorded = 0;
        self.host_buf.clear();
        self.host_buf.shrink_to_fit();
    }
}

const fn align_up(value: usize, align: usize) -> usize {
    let mask = align - 1;
    (value + mask) & !mask
}

/// End-of-step token-selection strategy fused into a recorded step so greedy
/// argmax or top-k selection runs before host readback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EndOfStepPick {
    /// Return full logits without fusing a pick.
    #[default]
    LogitsOnly,
    /// Fused greedy argmax over the vocabulary dimension (`[batch]`).
    GreedyArgmax,
    /// Fused top-k selection over the vocabulary dimension (`[batch, k]`).
    TopK {
        /// Number of highest-scoring tokens to keep per batch row.
        k: usize,
    },
}

/// Output produced by a fused [`EndOfStepPick`].
#[derive(Debug, Clone, PartialEq)]
pub enum StepPickResult {
    /// No fused pick requested; caller reads the logits buffer directly.
    None,
    /// One argmax token id per batch row.
    Argmax(Vec<u32>),
    /// Up to `k` descending `(token_id, logit)` pairs per batch row.
    TopK(Vec<Vec<(u32, f32)>>),
}

impl EndOfStepPick {
    /// Apply this fused pick strategy to flat row-major logits
    /// `[batch_size, vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `batch_size == 0`, `vocab_size == 0`, `logits.len()`
    /// does not equal `batch_size * vocab_size`, or `k == 0` for `TopK`.
    pub fn apply_host(
        self,
        logits: &[f32],
        batch_size: usize,
        vocab_size: usize,
    ) -> Result<StepPickResult, String> {
        if batch_size == 0 || vocab_size == 0 {
            return Err("EndOfStepPick: batch_size and vocab_size must be non-zero".to_owned());
        }
        let expected = batch_size.saturating_mul(vocab_size);
        if logits.len() != expected {
            return Err(format!(
                "EndOfStepPick: expected {expected} logits for [{batch_size}, {vocab_size}], got {}",
                logits.len()
            ));
        }
        match self {
            Self::LogitsOnly => Ok(StepPickResult::None),
            Self::GreedyArgmax => {
                let mut picked = Vec::with_capacity(batch_size);
                for row in logits.chunks_exact(vocab_size) {
                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for (idx, &val) in row.iter().enumerate() {
                        if val.is_nan() {
                            return Err(format!("EndOfStepPick: NaN logit at token {idx}"));
                        }
                        if val > best_val {
                            best_val = val;
                            best_idx = idx;
                        }
                    }
                    let id = u32::try_from(best_idx)
                        .map_err(|_| format!("EndOfStepPick: token id {best_idx} overflows u32"))?;
                    picked.push(id);
                }
                Ok(StepPickResult::Argmax(picked))
            }
            Self::TopK { k } => {
                if k == 0 {
                    return Err("EndOfStepPick::TopK requires k >= 1".to_owned());
                }
                let take = k.min(vocab_size);
                let mut rows = Vec::with_capacity(batch_size);
                for row in logits.chunks_exact(vocab_size) {
                    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(vocab_size);
                    for (idx, &val) in row.iter().enumerate() {
                        if val.is_nan() {
                            return Err(format!("EndOfStepPick: NaN logit at token {idx}"));
                        }
                        let id = u32::try_from(idx)
                            .map_err(|_| format!("EndOfStepPick: token id {idx} overflows u32"))?;
                        pairs.push((id, val));
                    }
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    pairs.truncate(take);
                    rows.push(pairs);
                }
                Ok(StepPickResult::TopK(rows))
            }
        }
    }

    /// Apply this fused pick strategy directly on a `burn::tensor::Tensor<2>`
    /// (`[batch, vocab]`), running argmax on-device before host readback.
    ///
    /// # Errors
    ///
    /// Returns an error if device readback fails or logits contain NaN.
    pub fn apply_tensor(self, logits: &Tensor<2>) -> Result<StepPickResult, String> {
        let [batch_size, vocab_size] = logits.dims();
        match self {
            Self::LogitsOnly => Ok(StepPickResult::None),
            Self::GreedyArgmax => {
                let ids = logits
                    .clone()
                    .argmax(1)
                    .into_data()
                    .convert::<i64>()
                    .try_to_vec::<i64>()
                    .map_err(|e| format!("EndOfStepPick argmax readback: {e:?}"))?;
                let mut out = Vec::with_capacity(ids.len());
                for id in ids {
                    let tok = u32::try_from(id).map_err(|_| {
                        format!("EndOfStepPick: argmax id {id} outside u32 range")
                    })?;
                    out.push(tok);
                }
                Ok(StepPickResult::Argmax(out))
            }
            Self::TopK { .. } => {
                let host = logits
                    .clone()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .map_err(|e| format!("EndOfStepPick top-k readback: {e:?}"))?;
                self.apply_host(&host, batch_size, vocab_size)
            }
        }
    }
}

/// One pre-planned static operation in a CPU / fallback [`RecordedStepTape`].
#[derive(Debug, Clone)]
pub enum StaticOp {
    /// `dst[i] = src[i]`
    Copy { dst: ArenaSlice, src: ArenaSlice },
    /// `dst[i] = src[i] * factor`
    Scale {
        dst: ArenaSlice,
        src: ArenaSlice,
        factor: f32,
    },
    /// `dst[i] = lhs[i] + rhs[i]`
    Add {
        dst: ArenaSlice,
        lhs: ArenaSlice,
        rhs: ArenaSlice,
    },
    /// `dst[i] = lhs[i] * rhs[i]`
    Mul {
        dst: ArenaSlice,
        lhs: ArenaSlice,
        rhs: ArenaSlice,
    },
    /// `dst[i] = src[i] / (1 + exp(-src[i]))`
    Silu { dst: ArenaSlice, src: ArenaSlice },
    /// Row-major matrix-vector multiply: `dst[r] = sum_c weights[r * cols + c] * src[c]`.
    MatVec {
        dst: ArenaSlice,
        src: ArenaSlice,
        weights: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    /// Splice vision-tower embeddings into `dst` at `range` (each token has
    /// `hidden_dim` floats).
    VisionSplice {
        dst: ArenaSlice,
        vision_embeddings: Vec<f32>,
        range: VisionSpliceRange,
        hidden_dim: usize,
    },
}

impl StaticOp {
    fn execute(&self, arena: &mut SharedStepArena) -> Result<(), String> {
        match self {
            Self::Copy { dst, src } => {
                let data = arena.slice_f32(*src).to_vec();
                let out = arena.slice_f32_mut(*dst);
                if out.len() != data.len() {
                    return Err(format!(
                        "StaticOp::Copy length mismatch: dst {} != src {}",
                        out.len(),
                        data.len()
                    ));
                }
                out.copy_from_slice(&data);
                Ok(())
            }
            Self::Scale { dst, src, factor } => {
                let data = arena.slice_f32(*src).to_vec();
                let out = arena.slice_f32_mut(*dst);
                if out.len() != data.len() {
                    return Err(format!(
                        "StaticOp::Scale length mismatch: dst {} != src {}",
                        out.len(),
                        data.len()
                    ));
                }
                for (o, &x) in out.iter_mut().zip(&data) {
                    *o = x * factor;
                }
                Ok(())
            }
            Self::Add { dst, lhs, rhs } => {
                let a = arena.slice_f32(*lhs).to_vec();
                let b = arena.slice_f32(*rhs).to_vec();
                let out = arena.slice_f32_mut(*dst);
                if out.len() != a.len() || a.len() != b.len() {
                    return Err("StaticOp::Add length mismatch".to_owned());
                }
                for ((o, &x), &y) in out.iter_mut().zip(&a).zip(&b) {
                    *o = x + y;
                }
                Ok(())
            }
            Self::Mul { dst, lhs, rhs } => {
                let a = arena.slice_f32(*lhs).to_vec();
                let b = arena.slice_f32(*rhs).to_vec();
                let out = arena.slice_f32_mut(*dst);
                if out.len() != a.len() || a.len() != b.len() {
                    return Err("StaticOp::Mul length mismatch".to_owned());
                }
                for ((o, &x), &y) in out.iter_mut().zip(&a).zip(&b) {
                    *o = x * y;
                }
                Ok(())
            }
            Self::Silu { dst, src } => {
                let data = arena.slice_f32(*src).to_vec();
                let out = arena.slice_f32_mut(*dst);
                if out.len() != data.len() {
                    return Err("StaticOp::Silu length mismatch".to_owned());
                }
                for (o, &x) in out.iter_mut().zip(&data) {
                    *o = x / (1.0 + (-x).exp());
                }
                Ok(())
            }
            Self::MatVec {
                dst,
                src,
                weights,
                rows,
                cols,
            } => {
                let input = arena.slice_f32(*src).to_vec();
                if input.len() != *cols || weights.len() != rows.saturating_mul(*cols) {
                    return Err(format!(
                        "StaticOp::MatVec shape mismatch: input {}, weights {}, expected [{rows}, {cols}]",
                        input.len(),
                        weights.len()
                    ));
                }
                let out = arena.slice_f32_mut(*dst);
                if out.len() != *rows {
                    return Err(format!(
                        "StaticOp::MatVec output mismatch: dst {}, expected {rows}",
                        out.len()
                    ));
                }
                for (r, o) in out.iter_mut().enumerate() {
                    let row = &weights[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for (&w, &x) in row.iter().zip(&input) {
                        acc += w * x;
                    }
                    *o = acc;
                }
                Ok(())
            }
            Self::VisionSplice {
                dst,
                vision_embeddings,
                range,
                hidden_dim,
            } => {
                let expected = range.token_count.saturating_mul(*hidden_dim);
                if vision_embeddings.len() != expected {
                    return Err(format!(
                        "StaticOp::VisionSplice embedding length {} != token_count({}) * hidden_dim({hidden_dim})",
                        vision_embeddings.len(),
                        range.token_count
                    ));
                }
                let start = range.start_pos.saturating_mul(*hidden_dim);
                let end = start.saturating_add(expected);
                let out = arena.slice_f32_mut(*dst);
                if end > out.len() {
                    return Err(format!(
                        "StaticOp::VisionSplice range {start}..{end} exceeds destination length {}",
                        out.len()
                    ));
                }
                out[start..end].copy_from_slice(vision_embeddings);
                Ok(())
            }
        }
    }
}

/// Pluggable GPU backend handle for a recorded step (CUDA Graph, Vulkan
/// `VkCommandBuffer`, Metal Indirect Command Buffer, or ROCm HIP Graph).
pub trait RecordedBackendHook: Send + Sync {
    /// Backend that owns this recorded handle.
    fn backend(&self) -> CaptureBackend;

    /// Replay the recorded GPU handle.
    ///
    /// # Errors
    ///
    /// Returns an error string on device failure. Out-of-memory errors
    /// (matching [`short_of_memory`]) trigger [`ReplayOutcome::FallbackUnrecorded`].
    fn replay(&mut self) -> Result<(), String>;

    /// Estimated device scratch bytes held by this recorded handle.
    fn scratch_bytes(&self) -> usize {
        0
    }
}

/// Device-agnostic recorded step: holds either a GPU [`RecordedBackendHook`]
/// or a pre-planned CPU [`StaticOp`] tape (or both, with the CPU tape serving
/// as a deterministic fallback), plus fused [`EndOfStepPick`] metadata.
pub struct RecordedStepTape {
    key: StepKey,
    kind: StepKind,
    backend: CaptureBackend,
    ops: Vec<StaticOp>,
    pick: EndOfStepPick,
    vision_splices: Vec<VisionSpliceRange>,
    output_slice: Option<ArenaSlice>,
    output_vocab: usize,
    backend_handle: Option<Box<dyn RecordedBackendHook>>,
    replays: u64,
}

impl std::fmt::Debug for RecordedStepTape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordedStepTape")
            .field("key", &self.key)
            .field("kind", &self.kind)
            .field("backend", &self.backend)
            .field("ops", &self.ops.len())
            .field("pick", &self.pick)
            .field("vision_splices", &self.vision_splices)
            .field("has_backend_handle", &self.backend_handle.is_some())
            .field("replays", &self.replays)
            .finish()
    }
}

impl RecordedStepTape {
    /// Create a new recorded step tape for `key` on `backend`.
    #[must_use]
    pub const fn new(key: StepKey, kind: StepKind, backend: CaptureBackend) -> Self {
        Self {
            key,
            kind,
            backend,
            ops: Vec::new(),
            pick: EndOfStepPick::LogitsOnly,
            vision_splices: Vec::new(),
            output_slice: None,
            output_vocab: 0,
            backend_handle: None,
            replays: 0,
        }
    }

    /// Record a static operation onto the CPU / fallback op tape.
    pub fn push_op(&mut self, op: StaticOp) {
        self.ops.push(op);
    }

    /// Configure the fused end-of-step token pick and output logits slice.
    pub const fn set_end_of_step_pick(
        &mut self,
        output_slice: ArenaSlice,
        vocab_size: usize,
        pick: EndOfStepPick,
    ) {
        self.output_slice = Some(output_slice);
        self.output_vocab = vocab_size;
        self.pick = pick;
    }

    /// Attach multimodal vision splice ranges covered by this step.
    pub fn set_vision_splices(&mut self, splices: Vec<VisionSpliceRange>) {
        self.vision_splices = splices;
    }

    /// Attach a backend-recorded GPU handle hook.
    pub fn attach_backend_handle(&mut self, handle: Box<dyn RecordedBackendHook>) {
        self.backend = handle.backend();
        self.backend_handle = Some(handle);
    }

    /// Step cache key.
    #[must_use]
    pub const fn key(&self) -> StepKey {
        self.key
    }

    /// Step role (decode, vision prefill, encoder, or draft).
    #[must_use]
    pub const fn kind(&self) -> StepKind {
        self.kind
    }

    /// Selected capture backend.
    #[must_use]
    pub const fn backend(&self) -> CaptureBackend {
        self.backend
    }

    /// Configured end-of-step pick strategy.
    #[must_use]
    pub const fn pick(&self) -> EndOfStepPick {
        self.pick
    }

    /// Vision splice ranges associated with this step.
    #[must_use]
    pub fn vision_splices(&self) -> &[VisionSpliceRange] {
        &self.vision_splices
    }

    /// Number of recorded CPU/fallback ops in the tape.
    #[must_use]
    pub const fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Number of successful recorded replays executed so far.
    #[must_use]
    pub const fn replays(&self) -> u64 {
        self.replays
    }

    /// Whether a hardware GPU backend handle is currently attached.
    #[must_use]
    pub const fn has_backend_handle(&self) -> bool {
        self.backend_handle.is_some()
    }

    /// Execute the static op tape on CPU against `arena` and apply any
    /// configured [`EndOfStepPick`].
    ///
    /// # Errors
    ///
    /// Returns an error if any op encounters a shape mismatch or the fused
    /// token pick fails.
    pub fn replay_cpu(&mut self, arena: &mut SharedStepArena) -> Result<StepPickResult, String> {
        for op in &self.ops {
            op.execute(arena)?;
        }
        self.replays += 1;
        self.apply_arena_pick(arena)
    }

    /// Execute this recorded step on `device` with OOM-safe fallback:
    /// - If a GPU [`RecordedBackendHook`] is attached, replay it first.
    /// - Otherwise replay the static op tape on CPU against `arena`.
    /// - If replay fails with an out-of-memory error ([`short_of_memory`]),
    ///   drop the GPU handle, release device pool memory, and invoke
    ///   `fallback(arena)` returning [`ReplayOutcome::FallbackUnrecorded`].
    /// - Non-OOM errors are propagated without masking.
    ///
    /// # Errors
    ///
    /// Returns non-OOM errors from replay, or any error from `fallback`.
    pub fn replay_with_fallback<F>(
        &mut self,
        device: &Device,
        arena: &mut SharedStepArena,
        fallback: F,
    ) -> Result<(StepPickResult, ReplayOutcome), String>
    where
        F: FnOnce(&mut SharedStepArena) -> Result<StepPickResult, String>,
    {
        let attempt = if let Some(handle) = self.backend_handle.as_mut() {
            match handle.replay() {
                Ok(()) => {
                    self.replays += 1;
                    self.apply_arena_pick(arena)
                }
                Err(err) => Err(err),
            }
        } else {
            self.replay_cpu(arena)
        };

        match attempt {
            Ok(pick) => Ok((pick, ReplayOutcome::Replayed)),
            Err(err) if short_of_memory(&err) => {
                crate::onboard::place::note_did_not_fit();
                self.backend_handle = None;
                crate::backend::return_memory(device);
                let pick = fallback(arena)?;
                Ok((pick, ReplayOutcome::FallbackUnrecorded))
            }
            Err(err) => Err(err),
        }
    }

    fn apply_arena_pick(&self, arena: &SharedStepArena) -> Result<StepPickResult, String> {
        if self.pick == EndOfStepPick::LogitsOnly {
            return Ok(StepPickResult::None);
        }
        let Some(slice) = self.output_slice else {
            return Ok(StepPickResult::None);
        };
        let logits = arena.slice_f32(slice);
        let vocab = if self.output_vocab == 0 {
            logits.len() / self.key.batch_size.max(1)
        } else {
            self.output_vocab
        };
        self.pick
            .apply_host(logits, self.key.batch_size.max(1), vocab)
    }
}

/// Registry of recorded steps sharing one [`SharedStepArena`] and invalidated
/// together when model weights or expert placements change (`recording_stamp`).
#[derive(Debug)]
pub struct RecordedStepCache {
    backend: CaptureBackend,
    recording_stamp: u64,
    arena: SharedStepArena,
    steps: HashMap<StepKey, RecordedStepTape>,
}

impl RecordedStepCache {
    /// Create a cache auto-selecting [`CaptureBackend`] from `device`.
    #[must_use]
    pub fn for_device(device: &Device, alignment: usize) -> Self {
        Self {
            backend: CaptureBackend::for_device(device),
            recording_stamp: 0,
            arena: SharedStepArena::new(alignment),
            steps: HashMap::new(),
        }
    }

    /// Create a cache for an explicit [`CaptureBackend`].
    #[must_use]
    pub fn with_backend(backend: CaptureBackend, alignment: usize) -> Self {
        Self {
            backend,
            recording_stamp: 0,
            arena: SharedStepArena::new(alignment),
            steps: HashMap::new(),
        }
    }

    /// Selected backend for this cache.
    #[must_use]
    pub const fn backend(&self) -> CaptureBackend {
        self.backend
    }

    /// Number of currently cached recorded steps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the cache holds no recorded steps.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Shared working-memory arena used across all recorded parts.
    #[must_use]
    pub const fn arena(&self) -> &SharedStepArena {
        &self.arena
    }

    /// Mutable access to the shared working-memory arena.
    pub const fn arena_mut(&mut self) -> &mut SharedStepArena {
        &mut self.arena
    }

    /// Invalidate all recorded steps if `stamp` differs from the cached stamp.
    pub fn sync_stamp(&mut self, stamp: u64, device: &Device) {
        if self.recording_stamp != stamp {
            self.invalidate_all(device);
            self.recording_stamp = stamp;
        }
    }

    /// Drop every recorded step and release shared arena / device pool memory.
    pub fn invalidate_all(&mut self, device: &Device) {
        self.steps.clear();
        self.arena.release();
        crate::backend::return_memory(device);
    }

    /// Insert a recorded step into the cache.
    pub fn insert(&mut self, step: RecordedStepTape) -> Option<RecordedStepTape> {
        self.steps.insert(step.key(), step)
    }

    /// Look up a cached step mutably by [`StepKey`].
    pub fn get_mut(&mut self, key: &StepKey) -> Option<&mut RecordedStepTape> {
        self.steps.get_mut(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockGpuHook {
        backend: CaptureBackend,
        fail_with: Option<String>,
        calls: usize,
        scratch: usize,
    }

    impl RecordedBackendHook for MockGpuHook {
        fn backend(&self) -> CaptureBackend {
            self.backend
        }

        fn replay(&mut self) -> Result<(), String> {
            self.calls += 1;
            if let Some(err) = &self.fail_with {
                return Err(err.clone());
            }
            Ok(())
        }

        fn scratch_bytes(&self) -> usize {
            self.scratch
        }
    }

    #[test]
    fn backend_selection_covers_all_five_targets() {
        assert_eq!(
            CaptureBackend::from_target(DeviceTarget::Cuda),
            CaptureBackend::CudaGraph
        );
        assert_eq!(
            CaptureBackend::from_target(DeviceTarget::Vulkan),
            CaptureBackend::VulkanCommandBuffer
        );
        assert_eq!(
            CaptureBackend::from_target(DeviceTarget::Metal),
            CaptureBackend::MetalIndirectCommandBuffer
        );
        assert_eq!(
            CaptureBackend::from_target(DeviceTarget::Rocm),
            CaptureBackend::HipGraph
        );
        assert_eq!(
            CaptureBackend::from_target(DeviceTarget::Cpu),
            CaptureBackend::CpuStaticOpTape
        );

        // Debug-string auto-detection across all 5 backends.
        assert_eq!(
            CaptureBackend::from_device_debug("Cuda(CudaDevice(0))", false),
            CaptureBackend::CudaGraph
        );
        assert_eq!(
            CaptureBackend::from_device_debug("Wgpu(DiscreteGpu(0))", false),
            CaptureBackend::VulkanCommandBuffer
        );
        assert_eq!(
            CaptureBackend::from_device_debug("Wgpu(IntegratedGpu(0))", true),
            CaptureBackend::MetalIndirectCommandBuffer
        );
        assert_eq!(
            CaptureBackend::from_device_debug("Rocm(HipDevice(0))", false),
            CaptureBackend::HipGraph
        );
        assert_eq!(
            CaptureBackend::from_device_debug("Flex(Cpu)", false),
            CaptureBackend::CpuStaticOpTape
        );

        // Live CPU device selects CpuStaticOpTape.
        let cpu = crate::backend::cpu_device();
        assert_eq!(
            CaptureBackend::for_device(&cpu),
            CaptureBackend::CpuStaticOpTape
        );
        assert!(!CaptureBackend::CpuStaticOpTape.is_hardware());
        assert!(CaptureBackend::CudaGraph.is_hardware());
        assert!(CaptureBackend::VulkanCommandBuffer.is_hardware());
        assert!(CaptureBackend::MetalIndirectCommandBuffer.is_hardware());
        assert!(CaptureBackend::HipGraph.is_hardware());
    }

    #[test]
    fn shared_step_arena_reuses_memory_across_recorded_parts() {
        let mut arena = SharedStepArena::new(64);

        // Part 0 allocates 1024 + 512 bytes = 1536 bytes.
        arena.begin_part(0);
        let p0_a = arena.alloc_bytes(1024);
        let p0_b = arena.alloc_bytes(512);
        assert_eq!(p0_a.offset, 0);
        assert_eq!(p0_b.offset, 1024);
        assert_eq!(arena.capacity_bytes(), 1536);

        // Part 1 resets cursor to 0 and allocates 2048 bytes (new high-water mark).
        arena.begin_part(1);
        let p1_a = arena.alloc_bytes(2048);
        assert_eq!(p1_a.offset, 0);
        assert_eq!(arena.capacity_bytes(), 2048);

        // Part 2 allocates 1280 bytes — fits completely inside existing arena.
        arena.begin_part(2);
        let p2_a = arena.alloc_bytes(1280);
        assert_eq!(p2_a.offset, 0);
        assert_eq!(arena.capacity_bytes(), 2048);

        // Cumulative requests = 1536 + 2048 + 1280 = 4864, capacity stays 2048.
        assert_eq!(arena.cumulative_requested_bytes(), 4864);
        assert_eq!(arena.parts_recorded(), 3);
        assert!(arena.reuse_ratio() > 2.3);
    }

    #[test]
    fn cpu_static_op_tape_records_and_replays_bit_exact() {
        let mut arena = SharedStepArena::new(16);
        arena.begin_part(0);
        let input = arena.alloc_f32(4);
        let scaled = arena.alloc_f32(4);
        let act = arena.alloc_f32(4);
        let logits = arena.alloc_f32(6);

        let weights = vec![
            0.5, -1.0, 0.25, 0.75, // row 0
            -0.2, 0.4, 0.9, -0.1, // row 1
            1.2, 0.8, 0.6, 0.4, // row 2 (largest for positive inputs)
            -1.0, -0.5, 0.1, 0.2, // row 3
            0.3, 0.3, 0.3, 0.3, // row 4
            0.1, -0.2, 0.0, 0.5, // row 5
        ];

        let key = StepKey::decode(1, 256, &[true]);
        let mut tape = RecordedStepTape::new(key, StepKind::Decode, CaptureBackend::CpuStaticOpTape);
        tape.push_op(StaticOp::Scale {
            dst: scaled,
            src: input,
            factor: 1.5,
        });
        tape.push_op(StaticOp::Silu {
            dst: act,
            src: scaled,
        });
        tape.push_op(StaticOp::MatVec {
            dst: logits,
            src: act,
            weights: weights.clone(),
            rows: 6,
            cols: 4,
        });
        tape.set_end_of_step_pick(logits, 6, EndOfStepPick::GreedyArgmax);

        let x = [1.0f32, 0.5, -0.25, 2.0];
        arena.slice_f32_mut(input).copy_from_slice(&x);
        let first_pick = tape.replay_cpu(&mut arena).expect("first replay");
        let first_logits = arena.slice_f32(logits).to_vec();

        // Compute direct reference without the tape and verify bit-exact match.
        let ref_act: Vec<f32> = x
            .iter()
            .map(|&v| {
                let s = v * 1.5;
                s / (1.0 + (-s).exp())
            })
            .collect();
        let mut ref_logits = vec![0.0f32; 6];
        for (r, out) in ref_logits.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for c in 0..4 {
                acc += weights[r * 4 + c] * ref_act[c];
            }
            *out = acc;
        }
        assert_eq!(first_logits.len(), ref_logits.len());
        for (a, b) in first_logits.iter().zip(&ref_logits) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-exact CPU tape replay");
        }
        assert_eq!(first_pick, StepPickResult::Argmax(vec![2]));

        // Second replay with the same input produces bit-identical output.
        arena.slice_f32_mut(input).copy_from_slice(&x);
        let second_pick = tape.replay_cpu(&mut arena).expect("second replay");
        let second_logits = arena.slice_f32(logits).to_vec();
        assert_eq!(first_pick, second_pick);
        for (a, b) in first_logits.iter().zip(&second_logits) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(tape.replays(), 2);
    }

    #[test]
    fn vision_splice_prefill_keys_and_encoder_draft_steps_do_not_alias() {
        let s1 = [VisionSpliceRange::new(4, 16)];
        let s2 = [VisionSpliceRange::new(8, 16)];
        let empty: [VisionSpliceRange; 0] = [];

        let decode_key = StepKey::decode(1, 256, &[true]);
        let vis_key_1 = StepKey::vision_prefill(1, 256, &[true], &s1);
        let vis_key_2 = StepKey::vision_prefill(1, 256, &[true], &s2);
        let vis_empty = StepKey::vision_prefill(1, 256, &[true], &empty);
        let enc_key = StepKey::encoder(1, 196);
        let draft_key = StepKey::draft(1, 256, 4, &[true]);

        assert!(!decode_key.has_vision_splice);
        assert!(vis_key_1.has_vision_splice);
        assert!(vis_key_2.has_vision_splice);
        assert!(!vis_empty.has_vision_splice);
        assert_eq!(enc_key.kv_bucket, 0);

        // Every distinct step role and splice layout produces a unique key.
        let all = [decode_key, vis_key_1, vis_key_2, vis_empty, enc_key, draft_key];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j], "keys {i} and {j} must not alias");
            }
        }

        // Verify VisionSplice op writes vision rows into the exact range.
        let mut arena = SharedStepArena::new(16);
        arena.begin_part(0);
        let hidden = arena.alloc_f32(6 * 2); // 6 tokens, hidden_dim = 2
        arena
            .slice_f32_mut(hidden)
            .copy_from_slice(&[1.0; 12]);
        let mut tape = RecordedStepTape::new(
            vis_key_1,
            StepKind::VisionPrefill,
            CaptureBackend::CpuStaticOpTape,
        );
        let splice = VisionSpliceRange::new(2, 2);
        tape.set_vision_splices(vec![splice]);
        tape.push_op(StaticOp::VisionSplice {
            dst: hidden,
            vision_embeddings: vec![9.0, 8.0, 7.0, 6.0],
            range: splice,
            hidden_dim: 2,
        });
        let _ = tape.replay_cpu(&mut arena).expect("vision splice replay");
        assert_eq!(
            arena.slice_f32(hidden),
            &[1.0, 1.0, 1.0, 1.0, 9.0, 8.0, 7.0, 6.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn end_of_step_pick_fusion_supports_argmax_and_top_k() {
        // Batch of 2, vocab of 5.
        let logits = [
            0.1f32, 2.5, -0.5, 2.5, 1.0, // row 0: tie at 1 & 3 -> idx 1 wins
            -3.0, -1.0, -2.0, -0.5, -4.0, // row 1: idx 3 wins
        ];
        let argmax = EndOfStepPick::GreedyArgmax
            .apply_host(&logits, 2, 5)
            .expect("argmax");
        assert_eq!(argmax, StepPickResult::Argmax(vec![1, 3]));

        let topk = EndOfStepPick::TopK { k: 3 }
            .apply_host(&logits, 2, 5)
            .expect("top-k");
        assert_eq!(
            topk,
            StepPickResult::TopK(vec![
                vec![(1, 2.5), (3, 2.5), (4, 1.0)],
                vec![(3, -0.5), (1, -1.0), (2, -2.0)],
            ])
        );

        // Also verify on-device tensor path on CPU.
        let device = crate::backend::cpu_device();
        let tensor = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(logits.to_vec(), [2, 5]),
            &device,
        );
        let tensor_argmax = EndOfStepPick::GreedyArgmax
            .apply_tensor(&tensor)
            .expect("tensor argmax");
        assert_eq!(tensor_argmax, StepPickResult::Argmax(vec![1, 3]));
    }

    #[test]
    fn oom_safe_fallback_recovers_from_oom_and_propagates_non_oom() {
        let device = crate::backend::cpu_device();
        let mut arena = SharedStepArena::new(16);
        let key = StepKey::decode(2, 512, &[true, true]);

        // 1. Successful GPU hook replay -> ReplayOutcome::Replayed.
        let mut ok_tape =
            RecordedStepTape::new(key, StepKind::Decode, CaptureBackend::CudaGraph);
        ok_tape.attach_backend_handle(Box::new(MockGpuHook {
            backend: CaptureBackend::CudaGraph,
            fail_with: None,
            calls: 0,
            scratch: 1024,
        }));
        let (pick, outcome) = ok_tape
            .replay_with_fallback(&device, &mut arena, |_| {
                panic!("fallback must not run on successful replay")
            })
            .expect("replay succeeds");
        assert_eq!(pick, StepPickResult::None);
        assert_eq!(outcome, ReplayOutcome::Replayed);
        assert_eq!(ok_tape.replays(), 1);

        // 2. OOM on GPU hook replay -> drops handle, falls back unrecorded.
        let mut oom_tape =
            RecordedStepTape::new(key, StepKind::Decode, CaptureBackend::VulkanCommandBuffer);
        oom_tape.attach_backend_handle(Box::new(MockGpuHook {
            backend: CaptureBackend::VulkanCommandBuffer,
            fail_with: Some(
                "failed to reserve 64 MiB of device memory: out of device memory".to_owned(),
            ),
            calls: 0,
            scratch: 64 << 20,
        }));
        let (pick, outcome) = oom_tape
            .replay_with_fallback(&device, &mut arena, |_| {
                Ok(StepPickResult::Argmax(vec![42, 7]))
            })
            .expect("OOM falls back cleanly");
        assert_eq!(pick, StepPickResult::Argmax(vec![42, 7]));
        assert_eq!(outcome, ReplayOutcome::FallbackUnrecorded);
        assert!(
            !oom_tape.has_backend_handle(),
            "failed GPU handle is dropped on OOM fallback"
        );

        // 3. Non-OOM error -> propagated unchanged (never masked).
        let mut bug_tape =
            RecordedStepTape::new(key, StepKind::Decode, CaptureBackend::HipGraph);
        bug_tape.attach_backend_handle(Box::new(MockGpuHook {
            backend: CaptureBackend::HipGraph,
            fail_with: Some("index out of bounds in kernel".to_owned()),
            calls: 0,
            scratch: 0,
        }));
        let err = bug_tape
            .replay_with_fallback(&device, &mut arena, |_| {
                panic!("fallback must not run on non-OOM error")
            })
            .expect_err("non-OOM error must propagate");
        assert!(err.contains("index out of bounds"));

        // 4. Standalone oom_safe_replay helper in capture.rs.
        let (val, outcome) = oom_safe_replay(
            &device,
            || Err::<u32, String>("out of device memory allocating scratch".to_owned()),
            || Ok(99u32),
        )
        .expect("helper falls back on OOM");
        assert_eq!(val, 99);
        assert_eq!(outcome, ReplayOutcome::FallbackUnrecorded);
    }
}
