//! Pillar 1 zero-sync split execution modes on top of [`UnifiedExpertCache`]
//! and universal recorded-step capture ([`crate::capture_v2`]).
//!
//! Eliminates per-layer host–GPU sync cuts ($L - 1$ cuts per decode step) via
//! two auto-raced execution modes:
//!
//! - **Mode A (Async PCIe prefetch into GPU scratch ring, unbroken recorded
//!   graph):**
//!   - Discrete-router `SubMoE`s (`RouterSpec::DiscreteIndex`, e.g., Embeddings
//!     / $N$-D Lookup / PLE) emit a single upfront async DMA batch before layer 0
//!     covering every needed non-resident layer for the current token(s).
//!   - Hidden-state-router `SubMoE`s (`RouterSpec::Linear`) use adaptive
//!     `expert_route_block` lookahead ([`RouteBlock`] /
//!     [`mummu_format::AdaptiveBlock`]) to schedule async PCIe prefetch of cold
//!     experts from a bounded page-aligned [`PinnedStagingPool`] (`mlock` +
//!     `cudaHostRegister` hook) into a fixed-slot [`GpuScratchRing`] ahead of
//!     block execution, keeping `sync_cuts == 0` inside the recorded graph.
//! - **Mode B (Single contiguous host segment + GPU prefill upload):**
//!   - When PCIe transfer loses to CPU DRAM on 1-token decode, cold layers are
//!     grouped into **at most one contiguous host CPU segment**
//!     (`host_start..host_end`, so `handoff_count <= 1` across the entire model
//!     instead of $L - 1$ per-layer cuts).
//!   - On large prefills (`ubatch >= 32`), Mode B switches automatically to
//!     pinned-RAM active-expert upload to GPU ([`PrefillUploadPlan`]).
//! - **Auto-Raced Split Mode Selector ([`SplitModeSelector`]):**
//!   - Compares estimated or measured Mode A (PCIe prefetch) vs. Mode B (CPU
//!     DRAM compute + 1 handoff) latency for `(bytes_per_token, pcie_gbps,
//!     dram_gbps, ubatch)` with hysteresis, and always selects GPU pinned-RAM
//!     upload when `ubatch >= 32`.

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

pub use mummu_format::AdaptiveBlock as RouteBlock;
use mummu_format::{PAGE_ALIGN, RouterSpec};
use mummu_num::f64_from_u64;

use crate::capture_v2::{CaptureBackend, SharedStepArena, StepKey};
use crate::onboard::unified_cache::{ExpertKey, UnifiedExpertCache};

/// Page alignment (4 KiB) enforced on every [`PinnedStagingPool`] host slab.
pub const STAGING_PAGE_ALIGN: usize = 4096;

/// Micro-batch threshold at or above which Mode B and [`SplitModeSelector`]
/// switch to pinned-RAM active-expert upload to GPU.
pub const PREFILL_UPLOAD_UBATCH_THRESHOLD: usize = 32;

/// Default hysteresis ratio (`1.10` = 10% advantage required to switch modes).
pub const DEFAULT_HYSTERESIS_RATIO: f64 = 1.10;

/// Default single GPU→CPU→GPU activation handoff overhead in microseconds for
/// Mode B latency estimation.
pub const DEFAULT_HANDOFF_OVERHEAD_US: f64 = 25.0;

/// Default EMA smoothing factor for measured Mode A / Mode B latency races.
pub const DEFAULT_RACE_EMA_ALPHA: f64 = 0.25;

/// Round `bytes` up to a multiple of [`STAGING_PAGE_ALIGN`] (4 KiB).
#[must_use]
pub const fn align_up_page(bytes: usize) -> usize {
    let rem = bytes % STAGING_PAGE_ALIGN;
    if rem == 0 {
        bytes
    } else {
        bytes.saturating_add(STAGING_PAGE_ALIGN - rem)
    }
}

/// Pluggable host-memory DMA registration hook (e.g. `cudaHostRegister` /
/// `cudaHostUnregister` on CUDA, or Vulkan/Metal external host-memory import).
pub trait HostRegisterHook: Send + Sync {
    /// Register a page-aligned host slab `[ptr, ptr + len)` for async GPU DMA.
    ///
    /// # Errors
    /// Returns a diagnostic message if the GPU runtime rejects host registration
    /// (for example due to driver pin limits). [`PinnedStagingPool`] treats
    /// registration failure as best-effort and still serves the page-aligned
    /// slab.
    fn register(&self, ptr: *const u8, len: usize) -> Result<(), String>;

    /// Unregister a previously registered host slab `[ptr, ptr + len)` before
    /// it is unlocked and freed.
    fn unregister(&self, ptr: *const u8, len: usize);
}

/// Default no-op [`HostRegisterHook`] used on CPU-only hosts or backends that
/// do not require explicit `cudaHostRegister`.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopHostRegisterHook;

impl HostRegisterHook for NoopHostRegisterHook {
    fn register(&self, _ptr: *const u8, _len: usize) -> Result<(), String> {
        Ok(())
    }

    fn unregister(&self, _ptr: *const u8, _len: usize) {}
}

/// One 4 KiB-aligned pinned host staging slab.
struct PinnedSlab {
    ptr: *mut u8,
    payload_len: usize,
    slab_bytes: usize,
    layout: Layout,
    mlocked: bool,
    cuda_registered: bool,
}

// SAFETY: `PinnedSlab` owns its heap allocation exclusively and only exposes
// slices through `&self`/`&mut self`.
unsafe impl Send for PinnedSlab {}
unsafe impl Sync for PinnedSlab {}

impl std::fmt::Debug for PinnedSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedSlab")
            .field("addr", &(self.ptr as usize))
            .field("payload_len", &self.payload_len)
            .field("slab_bytes", &self.slab_bytes)
            .field("mlocked", &self.mlocked)
            .field("cuda_registered", &self.cuda_registered)
            .finish()
    }
}

impl PinnedSlab {
    fn from_slice(payload: &[u8], hook: &dyn HostRegisterHook) -> Result<Self, String> {
        let slab_bytes = align_up_page(payload.len().max(1));
        let layout = Layout::from_size_align(slab_bytes, STAGING_PAGE_ALIGN)
            .map_err(|e| format!("invalid 4 KiB staging layout ({slab_bytes} bytes): {e}"))?;

        // SAFETY: `slab_bytes >= STAGING_PAGE_ALIGN` and `STAGING_PAGE_ALIGN` is a power of two.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            return Err(format!(
                "failed to allocate {slab_bytes} bytes for pinned staging slab"
            ));
        }

        if !payload.is_empty() {
            // SAFETY: `ptr` is freshly allocated with capacity `slab_bytes >= payload.len()`,
            // non-overlapping with `payload`.
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
            }
        }
        // Zero trailing page padding so DMA never observes uninitialized host bytes.
        let tail = slab_bytes - payload.len();
        if tail > 0 {
            // SAFETY: `[ptr + payload.len(), ptr + slab_bytes)` lies inside the allocation.
            unsafe {
                std::ptr::write_bytes(ptr.add(payload.len()), 0, tail);
            }
        }

        #[cfg(target_os = "linux")]
        // SAFETY: `[ptr, ptr + slab_bytes)` is a valid page-aligned mapping.
        let mlocked = unsafe { libc::mlock(ptr.cast::<libc::c_void>(), slab_bytes) == 0 };
        #[cfg(not(target_os = "linux"))]
        let mlocked = false;

        let cuda_registered = hook.register(ptr.cast_const(), slab_bytes).is_ok();

        Ok(Self {
            ptr,
            payload_len: payload.len(),
            slab_bytes,
            layout,
            mlocked,
            cuda_registered,
        })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `payload_len` bytes starting at `ptr` were initialized in `from_slice`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.payload_len) }
    }

    fn overwrite_same_slab(&mut self, payload: &[u8]) {
        debug_assert!(payload.len() <= self.slab_bytes);
        if !payload.is_empty() {
            // SAFETY: `payload.len() <= self.slab_bytes` and buffers do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(payload.as_ptr(), self.ptr, payload.len());
            }
        }
        self.payload_len = payload.len();
    }

    fn addr(&self) -> usize {
        self.ptr as usize
    }
}

impl Drop for PinnedSlab {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.mlocked {
            // SAFETY: `ptr` was locked with `mlock(ptr, slab_bytes)`.
            unsafe {
                libc::munlock(self.ptr.cast::<libc::c_void>(), self.slab_bytes);
            }
        }
        // SAFETY: `ptr` was allocated with `alloc(self.layout)`.
        unsafe {
            dealloc(self.ptr, self.layout);
        }
    }
}

#[derive(Debug)]
struct PinnedEntry {
    slab: PinnedSlab,
    last_access: u64,
}

/// Handle returned by [`PinnedStagingPool::stage`] describing the staged slab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedExpertRef {
    pub key: ExpertKey,
    pub host_addr: usize,
    pub payload_len: usize,
    pub slab_bytes: usize,
    pub mlocked: bool,
    pub cuda_registered: bool,
    /// `true` if the expert was already present in pinned staging (LRU hit).
    pub staging_hit: bool,
    /// Coldest staged experts evicted (LRU) to stay within the hard byte cap.
    pub evicted: Vec<ExpertKey>,
}

/// Cumulative telemetry for [`PinnedStagingPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StagingPoolStats {
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub evictions: u64,
    pub bytes_allocated: usize,
    pub payload_bytes: usize,
    pub cap_bytes: usize,
}

/// Bounded page-aligned (4 KiB) pinned host staging pool for warm GPU-streamed
/// experts promoted from cold `mmap` files.
///
/// Guarantees:
/// - Every slab starts on a 4 KiB page boundary and has a 4 KiB-multiple size.
/// - Best-effort Linux `mlock` + pluggable `cudaHostRegister` ([`HostRegisterHook`]).
/// - Strictly bounded by `cap_bytes`: `bytes_allocated() <= cap_bytes()` always
///   holds, with deterministic LRU eviction when promoting new experts.
pub struct PinnedStagingPool {
    cap_bytes: usize,
    bytes_allocated: usize,
    payload_bytes: usize,
    entries: HashMap<ExpertKey, PinnedEntry>,
    access_clock: u64,
    hook: Arc<dyn HostRegisterHook>,
    hits: u64,
    misses: u64,
    promotions: u64,
    evictions: u64,
}

impl std::fmt::Debug for PinnedStagingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedStagingPool")
            .field("cap_bytes", &self.cap_bytes)
            .field("bytes_allocated", &self.bytes_allocated)
            .field("payload_bytes", &self.payload_bytes)
            .field("entries", &self.entries.len())
            .field("hits", &self.hits)
            .field("misses", &self.misses)
            .field("promotions", &self.promotions)
            .field("evictions", &self.evictions)
            .finish()
    }
}

impl PinnedStagingPool {
    /// Create a bounded pinned staging pool with a hard byte cap of `cap_bytes`
    /// and a no-op GPU registration hook.
    #[must_use]
    pub fn new(cap_bytes: usize) -> Self {
        Self::with_register_hook(cap_bytes, Arc::new(NoopHostRegisterHook))
    }

    /// Create a bounded pinned staging pool with an explicit `cudaHostRegister`
    /// (or backend-equivalent) registration hook.
    #[must_use]
    pub fn with_register_hook(cap_bytes: usize, hook: Arc<dyn HostRegisterHook>) -> Self {
        debug_assert_eq!(
            u64::try_from(STAGING_PAGE_ALIGN).unwrap_or(0),
            PAGE_ALIGN,
            "staging page alignment must match mummu_format::PAGE_ALIGN"
        );
        Self {
            cap_bytes,
            bytes_allocated: 0,
            payload_bytes: 0,
            entries: HashMap::new(),
            access_clock: 0,
            hook,
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        }
    }

    /// Configured hard byte cap (in allocated slab bytes).
    #[must_use]
    pub const fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    /// Total page-aligned slab bytes currently allocated (`<= cap_bytes()`).
    #[must_use]
    pub const fn bytes_allocated(&self) -> usize {
        self.bytes_allocated
    }

    /// Total live payload bytes staged across all entries.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Number of currently staged experts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the staging pool currently holds zero experts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `key` is currently staged in pinned host RAM.
    #[must_use]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Snapshot of cumulative pool statistics.
    #[must_use]
    pub const fn stats(&self) -> StagingPoolStats {
        StagingPoolStats {
            hits: self.hits,
            misses: self.misses,
            promotions: self.promotions,
            evictions: self.evictions,
            bytes_allocated: self.bytes_allocated,
            payload_bytes: self.payload_bytes,
            cap_bytes: self.cap_bytes,
        }
    }

    /// Stage or promote `key` with bytes `payload` (e.g. from cold `mmap`) into
    /// pinned host RAM, evicting least-recently-used slabs as needed to stay
    /// strictly within `cap_bytes()`.
    ///
    /// # Errors
    /// Returns an error if the page-aligned slab size for `payload` exceeds
    /// `cap_bytes()` or if host memory allocation fails.
    pub fn stage(&mut self, key: ExpertKey, payload: &[u8]) -> Result<StagedExpertRef, String> {
        let needed_slab = align_up_page(payload.len().max(1));
        if needed_slab > self.cap_bytes {
            return Err(format!(
                "expert {key:?} requires {needed_slab} aligned staging bytes, exceeding pool cap {}",
                self.cap_bytes
            ));
        }

        // Fast path: already staged in pinned host RAM.
        if let Some(existing) = self.entries.get(&key)
            && existing.slab.slab_bytes == needed_slab
        {
            self.access_clock = self.access_clock.wrapping_add(1);
            let tick = self.access_clock;
            self.hits += 1;
            let entry = self
                .entries
                .get_mut(&key)
                .expect("checked entry existence");
            let old_len = entry.slab.payload_len;
            if entry.slab.as_slice() != payload {
                entry.slab.overwrite_same_slab(payload);
                self.payload_bytes = self
                    .payload_bytes
                    .saturating_sub(old_len)
                    .saturating_add(payload.len());
            }
            entry.last_access = tick;
            return Ok(StagedExpertRef {
                key,
                host_addr: entry.slab.addr(),
                payload_len: entry.slab.payload_len,
                slab_bytes: entry.slab.slab_bytes,
                mlocked: entry.slab.mlocked,
                cuda_registered: entry.slab.cuda_registered,
                staging_hit: true,
                evicted: Vec::new(),
            });
        }

        // If `key` was staged with a different slab size, evict the stale slab first.
        let _ = self.evict(&key);

        self.misses += 1;
        let mut evicted = Vec::new();
        while self.bytes_allocated.saturating_add(needed_slab) > self.cap_bytes {
            let Some(lru_key) = self.lru_victim_key() else {
                break;
            };
            if self.evict(&lru_key) {
                self.evictions += 1;
                evicted.push(lru_key);
            } else {
                break;
            }
        }

        let slab = PinnedSlab::from_slice(payload, self.hook.as_ref())?;
        let host_addr = slab.addr();
        let payload_len = slab.payload_len;
        let slab_bytes = slab.slab_bytes;
        let mlocked = slab.mlocked;
        let cuda_registered = slab.cuda_registered;

        self.access_clock = self.access_clock.wrapping_add(1);
        let tick = self.access_clock;
        self.bytes_allocated = self.bytes_allocated.saturating_add(slab_bytes);
        self.payload_bytes = self.payload_bytes.saturating_add(payload_len);
        self.promotions += 1;
        self.entries.insert(
            key.clone(),
            PinnedEntry {
                slab,
                last_access: tick,
            },
        );

        debug_assert!(self.bytes_allocated <= self.cap_bytes);
        Ok(StagedExpertRef {
            key,
            host_addr,
            payload_len,
            slab_bytes,
            mlocked,
            cuda_registered,
            staging_hit: false,
            evicted,
        })
    }

    /// Borrow staged bytes for `key`, updating its LRU recency.
    pub fn get(&mut self, key: &ExpertKey) -> Option<&[u8]> {
        if self.entries.contains_key(key) {
            self.access_clock = self.access_clock.wrapping_add(1);
            let tick = self.access_clock;
            self.hits += 1;
            let entry = self.entries.get_mut(key)?;
            entry.last_access = tick;
            Some(entry.slab.as_slice())
        } else {
            None
        }
    }

    /// Borrow staged bytes for `key` without mutating LRU order.
    #[must_use]
    pub fn peek(&self, key: &ExpertKey) -> Option<&[u8]> {
        self.entries.get(key).map(|e| e.slab.as_slice())
    }

    /// Host pointer address of the staged slab for `key`, if present.
    #[must_use]
    pub fn slab_address(&self, key: &ExpertKey) -> Option<usize> {
        self.entries.get(key).map(|e| e.slab.addr())
    }

    /// Check whether `key`'s staged slab address and byte capacity are 4 KiB
    /// page-aligned.
    #[must_use]
    pub fn is_page_aligned(&self, key: &ExpertKey) -> Option<bool> {
        self.entries.get(key).map(|e| {
            e.slab.addr().is_multiple_of(STAGING_PAGE_ALIGN)
                && e.slab.slab_bytes.is_multiple_of(STAGING_PAGE_ALIGN)
        })
    }

    /// Whether `key`'s staged slab succeeded in calling [`HostRegisterHook::register`].
    #[must_use]
    pub fn is_cuda_registered(&self, key: &ExpertKey) -> Option<bool> {
        self.entries.get(key).map(|e| e.slab.cuda_registered)
    }

    /// Whether `key`'s staged slab is `mlock`-ed in RAM.
    #[must_use]
    pub fn is_mlocked(&self, key: &ExpertKey) -> Option<bool> {
        self.entries.get(key).map(|e| e.slab.mlocked)
    }

    /// Explicitly evict `key` from pinned staging, unregistering and freeing
    /// its slab.
    pub fn evict(&mut self, key: &ExpertKey) -> bool {
        let Some(entry) = self.entries.remove(key) else {
            return false;
        };
        if entry.slab.cuda_registered {
            self.hook
                .unregister(entry.slab.ptr.cast_const(), entry.slab.slab_bytes);
        }
        self.bytes_allocated = self.bytes_allocated.saturating_sub(entry.slab.slab_bytes);
        self.payload_bytes = self.payload_bytes.saturating_sub(entry.slab.payload_len);
        true
    }

    /// Unregister and free all staged slabs.
    pub fn clear(&mut self) {
        for (_, entry) in self.entries.drain() {
            if entry.slab.cuda_registered {
                self.hook
                    .unregister(entry.slab.ptr.cast_const(), entry.slab.slab_bytes);
            }
        }
        self.bytes_allocated = 0;
        self.payload_bytes = 0;
    }

    fn lru_victim_key(&self) -> Option<ExpertKey> {
        self.entries
            .iter()
            .min_by(|(ka, ea), (kb, eb)| {
                ea.last_access.cmp(&eb.last_access).then_with(|| ka.cmp(kb))
            })
            .map(|(k, _)| k.clone())
    }
}

impl Drop for PinnedStagingPool {
    fn drop(&mut self) {
        self.clear();
    }
}

/// One fixed slot inside [`GpuScratchRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingSlot {
    pub slot_index: usize,
    pub vram_offset: u64,
    pub occupant: Option<ExpertKey>,
    pub payload_bytes: usize,
    pub target_layer: usize,
    pub fence_id: u64,
    pub consumed: bool,
}

/// Reservation ticket returned when scheduling an async DMA prefetch into
/// [`GpuScratchRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingSlotTicket {
    pub slot_index: usize,
    pub vram_offset: u64,
    pub key: ExpertKey,
    pub payload_bytes: usize,
    pub target_layer: usize,
    pub fence_id: u64,
}

/// Fixed-slot VRAM scratch ring buffer receiving async PCIe DMA prefetches
/// without reallocating VRAM or stalling the recorded GPU decode graph.
#[derive(Debug, Clone)]
pub struct GpuScratchRing {
    slots: Vec<RingSlot>,
    slot_bytes: usize,
    cursor: usize,
    next_fence: u64,
    total_allocations: u64,
    wrap_count: u64,
}

impl GpuScratchRing {
    /// Allocate logical ring descriptors for `num_slots` fixed VRAM slots of
    /// `slot_bytes` bytes each.
    ///
    /// # Panics
    /// Panics if `num_slots == 0` or `slot_bytes == 0`.
    #[must_use]
    pub fn new(num_slots: usize, slot_bytes: usize) -> Self {
        assert!(num_slots > 0, "GpuScratchRing requires num_slots > 0");
        assert!(slot_bytes > 0, "GpuScratchRing requires slot_bytes > 0");
        let slots = (0..num_slots)
            .map(|slot_index| RingSlot {
                slot_index,
                vram_offset: u64::try_from(slot_index.saturating_mul(slot_bytes))
                    .unwrap_or(u64::MAX),
                occupant: None,
                payload_bytes: 0,
                target_layer: 0,
                fence_id: 0,
                consumed: true,
            })
            .collect();
        Self {
            slots,
            slot_bytes,
            cursor: 0,
            next_fence: 1,
            total_allocations: 0,
            wrap_count: 0,
        }
    }

    /// Number of fixed slots in the ring.
    #[must_use]
    pub const fn num_slots(&self) -> usize {
        self.slots.len()
    }

    /// Fixed byte capacity of each ring slot.
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Total fixed VRAM footprint (`num_slots * slot_bytes`).
    #[must_use]
    pub fn total_vram_bytes(&self) -> u64 {
        u64::try_from(self.slots.len().saturating_mul(self.slot_bytes)).unwrap_or(u64::MAX)
    }

    /// Number of times the ring cursor has wrapped around slot 0.
    #[must_use]
    pub const fn wrap_count(&self) -> u64 {
        self.wrap_count
    }

    /// Total slot reservations issued over the ring's lifetime.
    #[must_use]
    pub const fn total_allocations(&self) -> u64 {
        self.total_allocations
    }

    /// Reserve the next ring slot for an async DMA prefetch of `key`
    /// (`payload_bytes` bytes) targeted at `target_layer`.
    ///
    /// # Errors
    /// Returns an error if `payload_bytes > self.slot_bytes()`.
    pub fn reserve_next(
        &mut self,
        key: ExpertKey,
        payload_bytes: usize,
        target_layer: usize,
    ) -> Result<RingSlotTicket, String> {
        if payload_bytes > self.slot_bytes {
            return Err(format!(
                "expert {key:?} payload {payload_bytes} exceeds GpuScratchRing slot_bytes {}",
                self.slot_bytes
            ));
        }
        let slot_index = self.cursor;
        let fence_id = self.next_fence;
        self.next_fence = self.next_fence.wrapping_add(1);
        self.total_allocations += 1;

        let next_cursor = (self.cursor + 1) % self.slots.len();
        if next_cursor == 0 && self.total_allocations >= self.slots.len() as u64 {
            self.wrap_count += 1;
        }
        self.cursor = next_cursor;

        let slot = &mut self.slots[slot_index];
        slot.occupant = Some(key.clone());
        slot.payload_bytes = payload_bytes;
        slot.target_layer = target_layer;
        slot.fence_id = fence_id;
        slot.consumed = false;

        Ok(RingSlotTicket {
            slot_index,
            vram_offset: slot.vram_offset,
            key,
            payload_bytes,
            target_layer,
            fence_id,
        })
    }

    /// Look up the ring slot currently holding `key`, if any.
    #[must_use]
    pub fn lookup(&self, key: &ExpertKey) -> Option<&RingSlot> {
        self.slots
            .iter()
            .find(|s| s.occupant.as_ref() == Some(key))
    }

    /// Inspect slot `slot_index`.
    #[must_use]
    pub fn slot(&self, slot_index: usize) -> Option<&RingSlot> {
        self.slots.get(slot_index)
    }

    /// Mark `slot_index` as consumed by the recorded GPU compute stream.
    pub fn mark_consumed(&mut self, slot_index: usize) {
        if let Some(slot) = self.slots.get_mut(slot_index) {
            slot.consumed = true;
        }
    }

    /// Reset all slots to empty without releasing the ring capacity.
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.occupant = None;
            slot.payload_bytes = 0;
            slot.target_layer = 0;
            slot.fence_id = 0;
            slot.consumed = true;
        }
        self.cursor = 0;
    }
}

/// Phase in which a Mode A async PCIe DMA prefetch is issued on the copy
/// stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefetchPhase {
    /// Single upfront async DMA batch emitted before layer 0 for
    /// discrete-router `SubMoE`s (Embeddings / $N$-D Lookup / PLE).
    UpfrontBeforeLayer0,
    /// Adaptive `expert_route_block` lookahead prefetch emitted at block entry
    /// for hidden-state-router `SubMoE`s.
    BlockLookahead {
        block_index: usize,
        block_start: usize,
        block_end: usize,
    },
}

/// One async host-to-GPU DMA prefetch scheduled by [`ModeAPrefetchPlanner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncPrefetchOp {
    pub key: ExpertKey,
    pub phase: PrefetchPhase,
    /// Layer index at which the async DMA copy is enqueued on the copy stream.
    pub issue_layer: usize,
    /// Layer index at which the recorded compute stream consumes the slot.
    pub target_layer: usize,
    /// Host pointer address inside [`PinnedStagingPool`] (4 KiB-aligned).
    pub staged_host_addr: usize,
    /// Destination slot reservation inside [`GpuScratchRing`].
    pub ring_ticket: RingSlotTicket,
    /// `true` if the expert was already warm in [`PinnedStagingPool`].
    pub staging_hit: bool,
}

/// Cold expert descriptor submitted to [`ModeAPrefetchPlanner`] or
/// [`PrefillUploadPlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPrefetchTarget {
    pub key: ExpertKey,
    pub payload_bytes: usize,
}

/// Discrete-router `SubMoE` prefetch input (e.g. token embeddings / PLE / $N$-D
/// lookup) whose exact active experts across all layers are known before layer 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscreteRouterDemand {
    pub sub_moe_id: String,
    pub router: RouterSpec,
    /// Active `(layer, expert_id, payload_bytes)` entries across all layers for
    /// the current token(s).
    pub active_experts: Vec<(usize, usize, usize)>,
}

/// Hidden-state-router `SubMoE` prefetch input driven by adaptive
/// `expert_route_block` lookahead ([`RouteBlock`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiddenBlockDemand {
    pub sub_moe_id: String,
    pub router: RouterSpec,
    /// Adaptive routing blocks covering contiguous layer spans.
    pub blocks: Vec<RouteBlock>,
    /// Predicted active `(layer, expert_id, payload_bytes)` entries for each
    /// layer in `blocks`.
    pub predicted_experts: Vec<(usize, usize, usize)>,
}

/// Complete Mode A zero-sync prefetch schedule for one recorded decode step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeAPlan {
    pub capture_backend: CaptureBackend,
    pub step_key: Option<StepKey>,
    /// Always `0`: Mode A keeps the recorded GPU graph completely unbroken with
    /// zero per-layer host–GPU sync cuts.
    pub sync_cuts: usize,
    /// Single upfront async DMA batch issued before layer 0 for discrete-router
    /// `SubMoE`s.
    pub upfront_discrete_batch: Vec<AsyncPrefetchOp>,
    /// Adaptive `expert_route_block` lookahead DMA ops for hidden-state-router
    /// `SubMoE`s.
    pub block_lookahead_ops: Vec<AsyncPrefetchOp>,
    /// Experts satisfied directly from [`UnifiedExpertCache`] in VRAM (0 DMA).
    pub vram_hits: usize,
    /// Cold experts served from warm [`PinnedStagingPool`] without `mmap` copy.
    pub staging_hits: usize,
    /// Cold experts promoted from `mmap` into [`PinnedStagingPool`].
    pub staging_promotions: usize,
    /// Total bytes scheduled across async PCIe DMA.
    pub total_dma_bytes: u64,
    /// Indirect slot-table bytes reserved in [`SharedStepArena`], if bound.
    pub arena_descriptor_bytes: usize,
}

impl ModeAPlan {
    /// Total number of async DMA prefetch operations scheduled.
    #[must_use]
    pub const fn total_dma_ops(&self) -> usize {
        self.upfront_discrete_batch.len() + self.block_lookahead_ops.len()
    }

    /// Bind this Mode A plan to a recorded [`StepKey`] and reserve indirect
    /// scratch-ring descriptor slots inside [`SharedStepArena`] without
    /// breaking the recorded graph.
    pub fn bind_recorded_step(&mut self, step_key: StepKey, arena: &mut SharedStepArena) {
        self.step_key = Some(step_key);
        // Reserve 2 x u64 (slot_index, vram_offset) per scheduled DMA op inside
        // the shared working-memory arena so indirect kernels read ring slots
        // with zero per-layer host sync.
        let desc_bytes = self.total_dma_ops().saturating_mul(16);
        if desc_bytes > 0 {
            let slice = arena.alloc_bytes(desc_bytes);
            self.arena_descriptor_bytes = slice.len;
        }
    }
}

/// Mode A planner: schedules upfront discrete-router DMA before layer 0 and
/// adaptive `expert_route_block` lookahead DMA into [`GpuScratchRing`] from
/// [`PinnedStagingPool`], guaranteeing `sync_cuts == 0` inside the recorded GPU
/// graph.
#[derive(Debug, Clone)]
pub struct ModeAPrefetchPlanner {
    capture_backend: CaptureBackend,
    /// Optional inter-block lookahead lead in layers (0 = issue at block entry
    /// `block.start_layer` as soon as the block router runs).
    block_lead_layers: usize,
}

impl ModeAPrefetchPlanner {
    /// Create a Mode A planner targeting `capture_backend`.
    #[must_use]
    pub const fn new(capture_backend: CaptureBackend) -> Self {
        Self {
            capture_backend,
            block_lead_layers: 0,
        }
    }

    /// Configure how many layers ahead of a block's `start_layer` to issue
    /// prefetch copies (clamped via saturating subtraction to layer 0).
    #[must_use]
    pub const fn with_block_lead_layers(mut self, lead_layers: usize) -> Self {
        self.block_lead_layers = lead_layers;
        self
    }

    /// Build a zero-sync Mode A prefetch plan for one decode step using
    /// `vram_cache` to skip VRAM-resident experts, `staging` to stage cold
    /// experts in bounded 4 KiB-aligned pinned host RAM, and `ring` to assign
    /// fixed VRAM scratch slots.
    ///
    /// `fetch_cold_bytes` provides the cold `mmap` byte slice for any expert
    /// that is neither in VRAM nor already staged in `staging`.
    ///
    /// # Errors
    /// Returns an error if a discrete demand carries a non-`DiscreteIndex`
    /// router, a hidden demand carries a non-`Linear` router, staging exceeds
    /// the pool cap, or a payload exceeds `ring.slot_bytes()`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_step<F>(
        &self,
        discrete_demands: &[DiscreteRouterDemand],
        hidden_demands: &[HiddenBlockDemand],
        vram_cache: &UnifiedExpertCache,
        staging: &mut PinnedStagingPool,
        ring: &mut GpuScratchRing,
        mut fetch_cold_bytes: F,
    ) -> Result<ModeAPlan, String>
    where
        F: FnMut(&ExpertKey, usize) -> Vec<u8>,
    {
        let mut upfront_discrete_batch = Vec::new();
        let mut block_lookahead_ops = Vec::new();
        let mut vram_hits = 0usize;
        let mut staging_hits = 0usize;
        let mut staging_promotions = 0usize;
        let mut total_dma_bytes = 0u64;

        // 1. Discrete-router SubMoEs (Embeddings / N-D Lookup / PLE):
        //    emit one upfront async DMA batch before layer 0 covering all needed layers.
        let mut seen_discrete = HashSet::new();
        for demand in discrete_demands {
            if !matches!(demand.router, RouterSpec::DiscreteIndex { .. }) {
                return Err(format!(
                    "ModeAPrefetchPlanner: discrete demand '{}' must use RouterSpec::DiscreteIndex",
                    demand.sub_moe_id
                ));
            }
            for &(layer, expert_id, payload_bytes) in &demand.active_experts {
                let key = ExpertKey::new(demand.sub_moe_id.clone(), layer, expert_id);
                if !seen_discrete.insert(key.clone()) {
                    continue;
                }
                if vram_cache.is_resident(&key) {
                    vram_hits += 1;
                    continue;
                }
                let staged = stage_or_promote(staging, key.clone(), payload_bytes, &mut fetch_cold_bytes)?;
                if staged.staging_hit {
                    staging_hits += 1;
                } else {
                    staging_promotions += 1;
                }
                let ticket = ring.reserve_next(key.clone(), payload_bytes, layer)?;
                total_dma_bytes =
                    total_dma_bytes.saturating_add(u64::try_from(payload_bytes).unwrap_or(u64::MAX));
                upfront_discrete_batch.push(AsyncPrefetchOp {
                    key,
                    phase: PrefetchPhase::UpfrontBeforeLayer0,
                    issue_layer: 0,
                    target_layer: layer,
                    staged_host_addr: staged.host_addr,
                    ring_ticket: ticket,
                    staging_hit: staged.staging_hit,
                });
            }
        }

        // 2. Hidden-state-router SubMoEs:
        //    use adaptive `expert_route_block` lookahead (`RouteBlock`) to schedule
        //    async PCIe prefetch ahead of block execution with 0 per-layer sync cuts.
        for demand in hidden_demands {
            if !matches!(demand.router, RouterSpec::Linear { .. }) {
                return Err(format!(
                    "ModeAPrefetchPlanner: hidden demand '{}' must use RouterSpec::Linear",
                    demand.sub_moe_id
                ));
            }
            for (block_index, block) in demand.blocks.iter().enumerate() {
                if block.end_layer <= block.start_layer {
                    continue;
                }
                let issue_layer = block.start_layer.saturating_sub(self.block_lead_layers);
                let mut seen_in_block = HashSet::new();
                for &(layer, expert_id, payload_bytes) in &demand.predicted_experts {
                    if layer < block.start_layer || layer >= block.end_layer {
                        continue;
                    }
                    let key = ExpertKey::new(demand.sub_moe_id.clone(), layer, expert_id);
                    if !seen_in_block.insert(key.clone()) {
                        continue;
                    }
                    if vram_cache.is_resident(&key) {
                        vram_hits += 1;
                        continue;
                    }
                    let staged =
                        stage_or_promote(staging, key.clone(), payload_bytes, &mut fetch_cold_bytes)?;
                    if staged.staging_hit {
                        staging_hits += 1;
                    } else {
                        staging_promotions += 1;
                    }
                    let ticket = ring.reserve_next(key.clone(), payload_bytes, layer)?;
                    total_dma_bytes = total_dma_bytes
                        .saturating_add(u64::try_from(payload_bytes).unwrap_or(u64::MAX));
                    block_lookahead_ops.push(AsyncPrefetchOp {
                        key,
                        phase: PrefetchPhase::BlockLookahead {
                            block_index,
                            block_start: block.start_layer,
                            block_end: block.end_layer,
                        },
                        issue_layer,
                        target_layer: layer,
                        staged_host_addr: staged.host_addr,
                        ring_ticket: ticket,
                        staging_hit: staged.staging_hit,
                    });
                }
            }
        }

        Ok(ModeAPlan {
            capture_backend: self.capture_backend,
            step_key: None,
            sync_cuts: 0,
            upfront_discrete_batch,
            block_lookahead_ops,
            vram_hits,
            staging_hits,
            staging_promotions,
            total_dma_bytes,
            arena_descriptor_bytes: 0,
        })
    }
}

fn stage_or_promote<F>(
    staging: &mut PinnedStagingPool,
    key: ExpertKey,
    payload_bytes: usize,
    fetch_cold_bytes: &mut F,
) -> Result<StagedExpertRef, String>
where
    F: FnMut(&ExpertKey, usize) -> Vec<u8>,
{
    if let Some(existing) = staging.peek(&key)
        && existing.len() == payload_bytes
    {
        let existing_copy = existing.to_vec();
        return staging.stage(key, &existing_copy);
    }
    let cold_bytes = fetch_cold_bytes(&key, payload_bytes);
    staging.stage(key, &cold_bytes)
}

/// Mode B contiguous host-segment partition for 1-token (and small-batch)
/// decode when CPU DRAM beats PCIe transfer.
///
/// Guarantees **at most one contiguous host CPU segment**
/// (`host_start..host_end`), so across the entire model there is at most 1
/// GPU→CPU→GPU handoff (`handoff_count <= 1`) instead of $L - 1$ per-layer
/// sync cuts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeBSegmentPlan {
    pub num_layers: usize,
    /// Leading layers running on GPU (`0..host_start`).
    pub gpu_prefix: Range<usize>,
    /// Single contiguous host CPU segment (`host_start..host_end`), or `None`
    /// if all layers fit on GPU.
    pub host_segment: Option<Range<usize>>,
    /// Trailing layers running on GPU (`host_end..num_layers`).
    pub gpu_suffix: Range<usize>,
    /// Total layer bytes remaining on GPU.
    pub gpu_bytes: u64,
    /// Total layer bytes placed in the contiguous host segment.
    pub host_bytes: u64,
    /// Number of GPU↔CPU host-segment handoffs across the whole model
    /// (strictly `0` or `1`, never `> 1`).
    pub handoff_count: usize,
}

impl ModeBSegmentPlan {
    /// Partition `layer_bytes` across GPU and at most one contiguous host CPU
    /// segment so `gpu_bytes <= vram_budget_bytes` with `handoff_count <= 1`.
    #[must_use]
    pub fn plan_by_vram_budget(layer_bytes: &[u64], vram_budget_bytes: u64) -> Self {
        let uniform_heat = vec![1.0; layer_bytes.len()];
        Self::plan_with_cold_scores(layer_bytes, &uniform_heat, vram_budget_bytes)
    }

    /// Partition `layer_bytes` using per-layer `layer_heat` scores (higher =
    /// hotter / more valuable to keep on GPU) into at most one contiguous host
    /// CPU segment satisfying `gpu_bytes <= vram_budget_bytes` and
    /// `handoff_count <= 1`.
    ///
    /// Uses an $O(L)$ two-pointer sliding window to choose the minimal-heat
    /// contiguous window covering the required VRAM overflow.
    #[must_use]
    pub fn plan_with_cold_scores(
        layer_bytes: &[u64],
        layer_heat: &[f64],
        vram_budget_bytes: u64,
    ) -> Self {
        let num_layers = layer_bytes.len();
        let total_bytes: u64 = layer_bytes.iter().copied().sum();
        if num_layers == 0 || total_bytes <= vram_budget_bytes {
            return Self {
                num_layers,
                gpu_prefix: 0..num_layers,
                host_segment: None,
                gpu_suffix: num_layers..num_layers,
                gpu_bytes: total_bytes,
                host_bytes: 0,
                handoff_count: 0,
            };
        }

        let needed_offload = total_bytes.saturating_sub(vram_budget_bytes);
        let heat_at = |i: usize| layer_heat.get(i).copied().unwrap_or(1.0).max(0.0);

        let mut best: Option<(f64, u64, usize, usize)> = None;
        let mut left = 0usize;
        let mut cur_bytes = 0u64;
        let mut cur_heat = 0.0f64;

        for right in 0..num_layers {
            cur_bytes = cur_bytes.saturating_add(layer_bytes[right]);
            cur_heat += heat_at(right);

            while cur_bytes >= needed_offload && left <= right {
                let candidate = (cur_heat, cur_bytes, left, right + 1);
                let is_better = match best {
                    None => true,
                    Some((best_heat, best_bytes, best_l, _)) => {
                        candidate.0 < best_heat - 1e-12
                            || ((candidate.0 - best_heat).abs() <= 1e-12
                                && (candidate.1 < best_bytes
                                    || (candidate.1 == best_bytes && candidate.2 > best_l)))
                    }
                };
                if is_better {
                    best = Some(candidate);
                }

                cur_bytes = cur_bytes.saturating_sub(layer_bytes[left]);
                cur_heat = (cur_heat - heat_at(left)).max(0.0);
                left += 1;
            }
        }

        let (_, host_bytes, host_start, host_end) = best.unwrap_or((0.0, total_bytes, 0, num_layers));
        let gpu_bytes = total_bytes.saturating_sub(host_bytes);
        let covers_all = host_start == 0 && host_end == num_layers;
        let handoff_count = usize::from(!covers_all && host_start < host_end);

        Self {
            num_layers,
            gpu_prefix: 0..host_start,
            host_segment: Some(host_start..host_end),
            gpu_suffix: host_end..num_layers,
            gpu_bytes,
            host_bytes,
            handoff_count,
        }
    }

    /// Partition `num_layers` given an explicit count of `cold_layers` to run
    /// on host CPU (each of `bytes_per_layer` bytes), placing them in a single
    /// contiguous host segment with `handoff_count <= 1`.
    #[must_use]
    pub fn from_cold_layer_budget(
        num_layers: usize,
        cold_layers: usize,
        bytes_per_layer: u64,
    ) -> Self {
        let clamped_cold = cold_layers.min(num_layers);
        let gpu_layers = num_layers.saturating_sub(clamped_cold);
        let total_bytes = u64::try_from(num_layers)
            .unwrap_or(u64::MAX)
            .saturating_mul(bytes_per_layer);
        let host_bytes = u64::try_from(clamped_cold)
            .unwrap_or(u64::MAX)
            .saturating_mul(bytes_per_layer);
        let gpu_bytes = total_bytes.saturating_sub(host_bytes);

        if clamped_cold == 0 {
            return Self {
                num_layers,
                gpu_prefix: 0..num_layers,
                host_segment: None,
                gpu_suffix: num_layers..num_layers,
                gpu_bytes: total_bytes,
                host_bytes: 0,
                handoff_count: 0,
            };
        }

        let host_start = gpu_layers;
        let host_end = num_layers;
        let handoff_count = usize::from(host_start > 0);
        Self {
            num_layers,
            gpu_prefix: 0..host_start,
            host_segment: Some(host_start..host_end),
            gpu_suffix: host_end..num_layers,
            gpu_bytes,
            host_bytes,
            handoff_count,
        }
    }

    /// Number of host CPU segments (strictly `0` or `1`).
    #[must_use]
    pub const fn segment_count(&self) -> usize {
        if self.host_segment.is_some() { 1 } else { 0 }
    }

    /// Whether `layer` executes on host CPU under this plan.
    #[must_use]
    pub fn is_layer_on_host(&self, layer: usize) -> bool {
        self.host_segment
            .as_ref()
            .is_some_and(|seg| seg.contains(&layer))
    }
}

/// One deduplicated active cold expert staged in pinned RAM for GPU upload
/// during a large prefill (`ubatch >= 32`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillUploadExpert {
    pub key: ExpertKey,
    pub host_addr: usize,
    pub payload_bytes: usize,
    pub slab_bytes: usize,
    pub staging_hit: bool,
}

/// Mode B large-prefill (`ubatch >= 32`) pinned-RAM active-expert upload plan
/// to GPU, avoiding CPU-bound prefill compute and zeroing host-segment
/// handoffs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillUploadPlan {
    pub ubatch: usize,
    pub experts: Vec<PrefillUploadExpert>,
    pub total_upload_bytes: u64,
    pub vram_hits: usize,
    pub staging_hits: usize,
    pub staging_promotions: usize,
    pub use_gpu_upload: bool,
    pub handoff_count: usize,
}

impl PrefillUploadPlan {
    /// Build a pinned-RAM GPU upload plan for `active_experts` across a large
    /// prefill micro-batch (`ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD`).
    ///
    /// Deduplicates experts across the micro-batch, skips VRAM-resident experts
    /// in `vram_cache`, and stages cold experts in `staging`.
    ///
    /// # Errors
    /// Returns an error if `ubatch < PREFILL_UPLOAD_UBATCH_THRESHOLD` or if
    /// staging an expert exceeds `staging.cap_bytes()`.
    pub fn build<F>(
        ubatch: usize,
        active_experts: &[ExpertPrefetchTarget],
        vram_cache: &UnifiedExpertCache,
        staging: &mut PinnedStagingPool,
        mut fetch_cold_bytes: F,
    ) -> Result<Self, String>
    where
        F: FnMut(&ExpertKey, usize) -> Vec<u8>,
    {
        if ubatch < PREFILL_UPLOAD_UBATCH_THRESHOLD {
            return Err(format!(
                "PrefillUploadPlan requires ubatch >= {PREFILL_UPLOAD_UBATCH_THRESHOLD}, got {ubatch}"
            ));
        }

        let mut seen = HashSet::new();
        let mut experts = Vec::new();
        let mut total_upload_bytes = 0u64;
        let mut vram_hits = 0usize;
        let mut staging_hits = 0usize;
        let mut staging_promotions = 0usize;

        for target in active_experts {
            if !seen.insert(target.key.clone()) {
                continue;
            }
            if vram_cache.is_resident(&target.key) {
                vram_hits += 1;
                continue;
            }
            let staged = stage_or_promote(
                staging,
                target.key.clone(),
                target.payload_bytes,
                &mut fetch_cold_bytes,
            )?;
            if staged.staging_hit {
                staging_hits += 1;
            } else {
                staging_promotions += 1;
            }
            total_upload_bytes = total_upload_bytes
                .saturating_add(u64::try_from(target.payload_bytes).unwrap_or(u64::MAX));
            experts.push(PrefillUploadExpert {
                key: target.key.clone(),
                host_addr: staged.host_addr,
                payload_bytes: target.payload_bytes,
                slab_bytes: staged.slab_bytes,
                staging_hit: staged.staging_hit,
            });
        }

        Ok(Self {
            ubatch,
            experts,
            total_upload_bytes,
            vram_hits,
            staging_hits,
            staging_promotions,
            use_gpu_upload: true,
            handoff_count: 0,
        })
    }
}

/// Dispatch outcome for a Mode B step: single contiguous host segment for
/// decode (`ubatch < 32`), or pinned-RAM active-expert GPU upload for large
/// prefills (`ubatch >= 32`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModeBStepPlan {
    HostSegment(ModeBSegmentPlan),
    GpuPrefillUpload(PrefillUploadPlan),
}

/// Plan one Mode B step: uses [`ModeBSegmentPlan`] for `ubatch < 32` and
/// automatically switches to [`PrefillUploadPlan`] (pinned-RAM GPU upload) when
/// `ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD`.
///
/// # Errors
/// Returns an error if pinned staging fails during large-prefill upload
/// planning.
#[allow(clippy::too_many_arguments)]
pub fn plan_mode_b_step<F>(
    ubatch: usize,
    layer_bytes: &[u64],
    vram_budget_bytes: u64,
    active_experts: &[ExpertPrefetchTarget],
    vram_cache: &UnifiedExpertCache,
    staging: &mut PinnedStagingPool,
    fetch_cold_bytes: F,
) -> Result<ModeBStepPlan, String>
where
    F: FnMut(&ExpertKey, usize) -> Vec<u8>,
{
    if ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD {
        let upload = PrefillUploadPlan::build(
            ubatch,
            active_experts,
            vram_cache,
            staging,
            fetch_cold_bytes,
        )?;
        Ok(ModeBStepPlan::GpuPrefillUpload(upload))
    } else {
        Ok(ModeBStepPlan::HostSegment(
            ModeBSegmentPlan::plan_by_vram_budget(layer_bytes, vram_budget_bytes),
        ))
    }
}

/// Zero-sync split execution mode chosen by [`SplitModeSelector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SplitMode {
    /// Mode A: unbroken recorded GPU graph + async PCIe prefetch into
    /// [`GpuScratchRing`].
    ModeA,
    /// Mode B: at most one contiguous host CPU segment on 1-token decode,
    /// switching to GPU pinned-RAM upload on large prefills (`ubatch >= 32`).
    ModeB,
}

/// Decision emitted by [`SplitModeSelector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitDecision {
    pub mode: SplitMode,
    /// `true` whenever `ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD`, instructing
    /// the executor to upload active experts from pinned host RAM to GPU.
    pub gpu_prefill_upload: bool,
    pub mode_a_us: f64,
    pub mode_b_us: f64,
    /// `true` if this call switched away from the previously latched mode.
    pub switched: bool,
}

/// Auto-raced split mode selector comparing Mode A (PCIe prefetch latency) vs.
/// Mode B (CPU DRAM compute + 1 handoff latency) with hysteresis.
#[derive(Debug, Clone)]
pub struct SplitModeSelector {
    current_mode: Option<SplitMode>,
    hysteresis_ratio: f64,
    handoff_overhead_us: f64,
    ema_alpha: f64,
    measured_mode_a_us: Option<f64>,
    measured_mode_b_us: Option<f64>,
}

impl Default for SplitModeSelector {
    fn default() -> Self {
        Self::new()
    }
}

impl SplitModeSelector {
    /// Create a selector with default hysteresis (`1.10`) and single-handoff
    /// overhead (`25.0` µs).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current_mode: None,
            hysteresis_ratio: DEFAULT_HYSTERESIS_RATIO,
            handoff_overhead_us: DEFAULT_HANDOFF_OVERHEAD_US,
            ema_alpha: DEFAULT_RACE_EMA_ALPHA,
            measured_mode_a_us: None,
            measured_mode_b_us: None,
        }
    }

    /// Create a selector with explicit hysteresis ratio (`>= 1.0`) and Mode B
    /// handoff overhead in microseconds (`>= 0.0`).
    #[must_use]
    pub const fn with_params(hysteresis_ratio: f64, handoff_overhead_us: f64) -> Self {
        let ratio = if hysteresis_ratio < 1.0 {
            1.0
        } else {
            hysteresis_ratio
        };
        let handoff = if handoff_overhead_us < 0.0 {
            0.0
        } else {
            handoff_overhead_us
        };
        Self {
            current_mode: None,
            hysteresis_ratio: ratio,
            handoff_overhead_us: handoff,
            ema_alpha: DEFAULT_RACE_EMA_ALPHA,
            measured_mode_a_us: None,
            measured_mode_b_us: None,
        }
    }

    /// Currently latched decode mode, if any.
    #[must_use]
    pub const fn current_mode(&self) -> Option<SplitMode> {
        self.current_mode
    }

    /// Configured hysteresis ratio.
    #[must_use]
    pub const fn hysteresis_ratio(&self) -> f64 {
        self.hysteresis_ratio
    }

    /// Clear latched mode and measured latency EMAs.
    pub const fn reset(&mut self) {
        self.current_mode = None;
        self.measured_mode_a_us = None;
        self.measured_mode_b_us = None;
    }

    /// Estimate `(mode_a_us, mode_b_us)` from `(bytes_per_token, pcie_gbps,
    /// dram_gbps, ubatch)`.
    ///
    /// - Mode A transfers `bytes_per_token` once over PCIe (amortized over the
    ///   batch on GPU): `bytes / (pcie_gbps * 1000.0)` µs.
    /// - Mode B streams `bytes_per_token` from CPU DRAM per token in `ubatch`
    ///   plus one GPU→CPU→GPU activation handoff (`handoff_overhead_us`).
    #[must_use]
    pub fn estimate_latencies_us(
        &self,
        bytes_per_token: u64,
        pcie_gbps: f64,
        dram_gbps: f64,
        ubatch: usize,
    ) -> (f64, f64) {
        let bytes_f = f64_from_u64(bytes_per_token);
        let ubatch_f = f64_from_u64(u64::try_from(ubatch.max(1)).unwrap_or(u64::MAX));
        let mode_a_us = if pcie_gbps > 0.0 {
            bytes_f / (pcie_gbps * 1000.0)
        } else {
            f64::INFINITY
        };
        let mode_b_us = if dram_gbps > 0.0 {
            (bytes_f * ubatch_f) / (dram_gbps * 1000.0) + self.handoff_overhead_us
        } else {
            f64::INFINITY
        };
        (mode_a_us, mode_b_us)
    }

    /// Select Mode A or Mode B for `(bytes_per_token, pcie_gbps, dram_gbps,
    /// ubatch)`.
    ///
    /// When `ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD` (`32`), always chooses
    /// GPU pinned-RAM upload (`gpu_prefill_upload == true`, `mode == ModeA`).
    pub fn select(
        &mut self,
        bytes_per_token: u64,
        pcie_gbps: f64,
        dram_gbps: f64,
        ubatch: usize,
    ) -> SplitDecision {
        let (mode_a_us, mode_b_us) =
            self.estimate_latencies_us(bytes_per_token, pcie_gbps, dram_gbps, ubatch);
        self.apply_decision(mode_a_us, mode_b_us, ubatch)
    }

    /// Record a measured wall-clock latency sample (microseconds) for `mode`
    /// into the selector's EMA state.
    pub fn record_measurement(&mut self, mode: SplitMode, latency_us: f64) {
        if !latency_us.is_finite() || latency_us < 0.0 {
            return;
        }
        let alpha = self.ema_alpha;
        let slot = match mode {
            SplitMode::ModeA => &mut self.measured_mode_a_us,
            SplitMode::ModeB => &mut self.measured_mode_b_us,
        };
        *slot = Some(match *slot {
            Some(prev) => prev.mul_add(1.0 - alpha, alpha * latency_us),
            None => latency_us,
        });
    }

    /// Race directly on measured Mode A vs. Mode B latencies (microseconds),
    /// updating EMA telemetry and applying hysteresis (while always using GPU
    /// pinned-RAM upload on `ubatch >= 32`).
    pub fn race_measured(
        &mut self,
        mode_a_us: f64,
        mode_b_us: f64,
        ubatch: usize,
    ) -> SplitDecision {
        self.record_measurement(SplitMode::ModeA, mode_a_us);
        self.record_measurement(SplitMode::ModeB, mode_b_us);
        let a = self.measured_mode_a_us.unwrap_or(mode_a_us);
        let b = self.measured_mode_b_us.unwrap_or(mode_b_us);
        self.apply_decision(a, b, ubatch)
    }

    fn apply_decision(&mut self, mode_a_us: f64, mode_b_us: f64, ubatch: usize) -> SplitDecision {
        if ubatch >= PREFILL_UPLOAD_UBATCH_THRESHOLD {
            let switched = self.current_mode.is_some_and(|m| m != SplitMode::ModeA);
            return SplitDecision {
                mode: SplitMode::ModeA,
                gpu_prefill_upload: true,
                mode_a_us,
                mode_b_us,
                switched,
            };
        }

        let prev = self.current_mode;
        let chosen = match prev {
            None => {
                if mode_b_us < mode_a_us {
                    SplitMode::ModeB
                } else {
                    SplitMode::ModeA
                }
            }
            Some(SplitMode::ModeA) => {
                if mode_a_us > mode_b_us * self.hysteresis_ratio {
                    SplitMode::ModeB
                } else {
                    SplitMode::ModeA
                }
            }
            Some(SplitMode::ModeB) => {
                if mode_b_us > mode_a_us * self.hysteresis_ratio {
                    SplitMode::ModeA
                } else {
                    SplitMode::ModeB
                }
            }
        };
        self.current_mode = Some(chosen);
        let switched = prev.is_some_and(|p| p != chosen);

        SplitDecision {
            mode: chosen,
            gpu_prefill_upload: false,
            mode_a_us,
            mode_b_us,
            switched,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use mummu_format::StateSpec;

    use super::*;
    use crate::onboard::unified_cache::EvictionBoundary;

    #[derive(Default)]
    struct CountingRegisterHook {
        registers: AtomicUsize,
        unregisters: AtomicUsize,
    }

    impl HostRegisterHook for CountingRegisterHook {
        fn register(&self, ptr: *const u8, len: usize) -> Result<(), String> {
            assert_eq!(
                (ptr as usize) % STAGING_PAGE_ALIGN,
                0,
                "cudaHostRegister pointer must be 4 KiB-aligned"
            );
            assert_eq!(
                len % STAGING_PAGE_ALIGN,
                0,
                "cudaHostRegister length must be 4 KiB-aligned"
            );
            self.registers.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn unregister(&self, ptr: *const u8, len: usize) {
            assert_eq!((ptr as usize) % STAGING_PAGE_ALIGN, 0);
            assert_eq!(len % STAGING_PAGE_ALIGN, 0);
            self.unregisters.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn pinned_staging_pool_enforces_hard_cap_4k_alignment_and_lru_eviction() {
        let hook = Arc::new(CountingRegisterHook::default());
        // Hard cap = 2 pages (8 KiB): can hold at most two 4 KiB slabs.
        let mut pool = PinnedStagingPool::with_register_hook(8192, hook.clone());

        let k0 = ExpertKey::new("ffn", 0, 0);
        let k1 = ExpertKey::new("ffn", 0, 1);
        let k2 = ExpertKey::new("ffn", 0, 2);
        let oversized = ExpertKey::new("ffn", 0, 99);

        // Oversized expert (> cap) is rejected without mutating pool.
        let err = pool
            .stage(oversized, &vec![0xAA; 12_000])
            .expect_err("oversized slab must be rejected");
        assert!(err.contains("exceeding pool cap"));
        assert_eq!(pool.bytes_allocated(), 0);

        // Promote k0 (1000 bytes -> 4096 aligned slab) and k1 (3000 bytes -> 4096 aligned slab).
        let r0 = pool.stage(k0.clone(), &vec![1u8; 1000]).unwrap();
        assert!(!r0.staging_hit);
        assert_eq!(r0.slab_bytes, STAGING_PAGE_ALIGN);
        assert_eq!(r0.host_addr % STAGING_PAGE_ALIGN, 0);
        assert!(r0.cuda_registered);
        assert_eq!(pool.is_page_aligned(&k0), Some(true));

        let r1 = pool.stage(k1.clone(), &vec![2u8; 3000]).unwrap();
        assert!(!r1.staging_hit);
        assert_eq!(r1.slab_bytes, STAGING_PAGE_ALIGN);
        assert_eq!(r1.host_addr % STAGING_PAGE_ALIGN, 0);
        assert_eq!(pool.bytes_allocated(), 8192);
        assert!(pool.bytes_allocated() <= pool.cap_bytes());

        // Touch k0 so k1 becomes the LRU victim.
        assert_eq!(pool.get(&k0).unwrap().len(), 1000);

        // Promoting k2 must evict k1 (LRU), keep k0, and never exceed 8 KiB.
        let r2 = pool.stage(k2.clone(), &vec![3u8; 2048]).unwrap();
        assert!(!r2.staging_hit);
        assert_eq!(r2.evicted, vec![k1.clone()]);
        assert_eq!(pool.bytes_allocated(), 8192);
        assert!(pool.contains(&k0));
        assert!(!pool.contains(&k1));
        assert!(pool.contains(&k2));

        // Re-staging k2 is an LRU hit with zero extra promotions/evictions.
        let r2_hit = pool.stage(k2.clone(), &vec![3u8; 2048]).unwrap();
        assert!(r2_hit.staging_hit);
        assert!(r2_hit.evicted.is_empty());

        let stats = pool.stats();
        assert_eq!(stats.promotions, 3);
        assert_eq!(stats.evictions, 1);
        assert!(stats.hits >= 2);
        assert_eq!(hook.registers.load(Ordering::SeqCst), 3);
        assert_eq!(hook.unregisters.load(Ordering::SeqCst), 1);

        // Dropping the pool unregisters the remaining 2 slabs cleanly.
        drop(pool);
        assert_eq!(hook.unregisters.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn mode_a_upfront_discrete_batch_and_block_lookahead_zero_sync_cuts() {
        // Put one FFN expert (layer 0, expert 0) in VRAM so it is skipped by DMA.
        let mut vram = UnifiedExpertCache::new(64 * 1024);
        let resident_ffn = ExpertKey::new("ffn", 0, 0);
        let admit = vram.admit(
            resident_ffn.clone(),
            4096,
            &StateSpec::Stateless,
            0.9,
            50.0,
            1,
            EvictionBoundary::SessionInit,
            &[],
        );
        assert!(admit.admitted);

        let mut staging = PinnedStagingPool::new(64 * 1024);
        let mut ring = GpuScratchRing::new(4, 4096);
        let planner = ModeAPrefetchPlanner::new(CaptureBackend::CudaGraph);

        // Discrete-router SubMoE (PLE / Lookup) needing layers 0, 1, 2.
        let discrete = vec![DiscreteRouterDemand {
            sub_moe_id: "ple_lookup".into(),
            router: RouterSpec::DiscreteIndex {
                table_size: 32_000,
                expert_count: 8,
            },
            active_experts: vec![(0, 5, 1024), (1, 5, 1024), (2, 5, 1024)],
        }];

        // Hidden-state-router SubMoE with two adaptive RouteBlocks: [0..2) and [2..4).
        let hidden = vec![HiddenBlockDemand {
            sub_moe_id: "ffn".into(),
            router: RouterSpec::Linear {
                in_dim: 512,
                expert_count: 16,
                selection_only: true,
            },
            blocks: vec![
                RouteBlock {
                    start_layer: 0,
                    end_layer: 2,
                    router_tensor: "ffn.block0.router".into(),
                },
                RouteBlock {
                    start_layer: 2,
                    end_layer: 4,
                    router_tensor: "ffn.block1.router".into(),
                },
            ],
            predicted_experts: vec![
                (0, 0, 2048), // VRAM hit
                (0, 3, 2048), // cold -> block 0 lookahead
                (1, 7, 2048), // cold -> block 0 lookahead (issued at layer 0)
                (2, 4, 2048), // cold -> block 1 lookahead (issued at layer 2)
                (3, 9, 2048), // cold -> block 1 lookahead (issued at layer 2)
            ],
        }];

        let mut plan = planner
            .plan_step(
                &discrete,
                &hidden,
                &vram,
                &mut staging,
                &mut ring,
                |_key, len| vec![0x5Au8; len],
            )
            .expect("Mode A plan must succeed");

        // Bind to a recorded step and shared arena.
        let mut arena = SharedStepArena::new(64);
        arena.begin_part(0);
        let step_key = StepKey::decode(1, 2048, &[true]);
        plan.bind_recorded_step(step_key, &mut arena);

        // Zero per-layer host-GPU sync cuts!
        assert_eq!(plan.sync_cuts, 0);
        assert_eq!(plan.step_key, Some(step_key));
        assert!(plan.arena_descriptor_bytes > 0);

        // 3 discrete-router experts all batched upfront before layer 0.
        assert_eq!(plan.upfront_discrete_batch.len(), 3);
        for op in &plan.upfront_discrete_batch {
            assert_eq!(op.phase, PrefetchPhase::UpfrontBeforeLayer0);
            assert_eq!(op.issue_layer, 0);
            assert_eq!(op.staged_host_addr % STAGING_PAGE_ALIGN, 0);
        }

        // 1 VRAM hit (ffn layer 0 expert 0) + 4 cold block-lookahead prefetches.
        assert_eq!(plan.vram_hits, 1);
        assert_eq!(plan.block_lookahead_ops.len(), 4);
        assert_eq!(plan.block_lookahead_ops[0].issue_layer, 0);
        assert_eq!(plan.block_lookahead_ops[1].issue_layer, 0);
        assert_eq!(plan.block_lookahead_ops[1].target_layer, 1);
        assert_eq!(plan.block_lookahead_ops[2].issue_layer, 2);
        assert_eq!(plan.block_lookahead_ops[3].issue_layer, 2);
        assert_eq!(plan.block_lookahead_ops[3].target_layer, 3);

        // 7 total DMA ops wrapped cleanly around the 4-slot GPU scratch ring.
        assert_eq!(plan.total_dma_ops(), 7);
        assert_eq!(ring.total_allocations(), 7);
        assert!(ring.wrap_count() >= 1);
        assert_eq!(ring.total_vram_bytes(), 4 * 4096);
    }

    #[test]
    fn mode_b_guarantees_at_most_one_contiguous_host_segment_and_prefill_gpu_upload() {
        // Test across every possible cold-layer budget from 0..=32 layers.
        let num_layers = 32usize;
        let bytes_per_layer = 10_000_000u64;
        for cold_layers in 0..=num_layers {
            let plan = ModeBSegmentPlan::from_cold_layer_budget(
                num_layers,
                cold_layers,
                bytes_per_layer,
            );
            assert!(
                plan.handoff_count <= 1,
                "cold_layers={cold_layers} must have handoff_count <= 1, got {}",
                plan.handoff_count
            );
            assert!(plan.segment_count() <= 1);
            let host_count = plan.host_segment.as_ref().map_or(0, Range::len);
            assert_eq!(host_count, cold_layers);
            assert_eq!(
                plan.gpu_prefix.len() + host_count + plan.gpu_suffix.len(),
                num_layers
            );
        }

        // Test VRAM-budgeted sliding window with non-uniform layer heat:
        // middle layers [2..5) are coldest and should be chosen as the single contiguous segment.
        let layer_bytes = vec![100u64; 8];
        let layer_heat = vec![10.0, 10.0, 0.1, 0.1, 0.1, 10.0, 10.0, 10.0];
        let plan = ModeBSegmentPlan::plan_with_cold_scores(&layer_bytes, &layer_heat, 500);
        assert_eq!(plan.host_segment, Some(2..5));
        assert_eq!(plan.gpu_prefix, 0..2);
        assert_eq!(plan.gpu_suffix, 5..8);
        assert_eq!(plan.handoff_count, 1);
        assert_eq!(plan.gpu_bytes, 500);
        assert_eq!(plan.host_bytes, 300);
        assert!(plan.is_layer_on_host(3));
        assert!(!plan.is_layer_on_host(1));
        assert!(!plan.is_layer_on_host(5));

        // On ubatch < 32, `plan_mode_b_step` returns HostSegment;
        // on ubatch >= 32, it switches to pinned-RAM active-expert GPU upload.
        let vram = UnifiedExpertCache::new(64 * 1024);
        let mut staging = PinnedStagingPool::new(64 * 1024);
        let targets = vec![
            ExpertPrefetchTarget {
                key: ExpertKey::new("ffn", 0, 1),
                payload_bytes: 2048,
            },
            ExpertPrefetchTarget {
                key: ExpertKey::new("ffn", 0, 1), // duplicate across batch
                payload_bytes: 2048,
            },
            ExpertPrefetchTarget {
                key: ExpertKey::new("ffn", 1, 2),
                payload_bytes: 2048,
            },
        ];

        let decode_step = plan_mode_b_step(
            1,
            &layer_bytes,
            500,
            &targets,
            &vram,
            &mut staging,
            |_k, n| vec![0x11; n],
        )
        .unwrap();
        assert!(matches!(decode_step, ModeBStepPlan::HostSegment(ref s) if s.handoff_count <= 1));

        let prefill_step = plan_mode_b_step(
            PREFILL_UPLOAD_UBATCH_THRESHOLD,
            &layer_bytes,
            500,
            &targets,
            &vram,
            &mut staging,
            |_k, n| vec![0x22; n],
        )
        .unwrap();
        match prefill_step {
            ModeBStepPlan::GpuPrefillUpload(upload) => {
                assert!(upload.use_gpu_upload);
                assert_eq!(upload.ubatch, 32);
                assert_eq!(upload.handoff_count, 0);
                // Deduplicated: 2 unique cold experts uploaded once across all 32 tokens.
                assert_eq!(upload.experts.len(), 2);
                assert_eq!(upload.total_upload_bytes, 4096);
            }
            ModeBStepPlan::HostSegment(_) => {
                panic!("ubatch >= 32 must switch to GPU pinned-RAM upload");
            }
        }
    }

    #[test]
    fn split_mode_selector_picks_faster_mode_with_hysteresis_and_gpu_upload_on_prefill() {
        let mut selector = SplitModeSelector::with_params(1.15, 25.0);

        // Case 1: PCIe (50 GB/s) beats CPU DRAM (20 GB/s) on 1-token decode -> Mode A.
        let d1 = selector.select(100_000_000, 50.0, 20.0, 1);
        assert_eq!(d1.mode, SplitMode::ModeA);
        assert!(!d1.gpu_prefill_upload);
        assert!(d1.mode_a_us < d1.mode_b_us);

        // Small noise where Mode B is only ~5% faster than Mode A stays latched on Mode A
        // due to 15% hysteresis.
        let d_hyst = selector.select(100_000_000, 24.0, 25.5, 1);
        assert_eq!(d_hyst.mode, SplitMode::ModeA);
        assert!(!d_hyst.switched);

        // Case 2: CPU DRAM (80 GB/s) clearly beats PCIe (12 GB/s) on 1-token decode -> Mode B.
        let d2 = selector.select(100_000_000, 12.0, 80.0, 1);
        assert_eq!(d2.mode, SplitMode::ModeB);
        assert!(!d2.gpu_prefill_upload);
        assert!(d2.switched);
        assert!(d2.mode_b_us < d2.mode_a_us);

        // Case 3: Large prefill (ubatch >= 32) ALWAYS uses GPU pinned-RAM upload
        // even when 1-token DRAM bandwidth (80 GB/s) exceeded PCIe (12 GB/s).
        let d_prefill = selector.select(100_000_000, 12.0, 80.0, 32);
        assert!(d_prefill.gpu_prefill_upload);
        assert_eq!(d_prefill.mode, SplitMode::ModeA);

        // Measured racing also respects hysteresis and switches cleanly.
        selector.reset();
        let r1 = selector.race_measured(500.0, 200.0, 1);
        assert_eq!(r1.mode, SplitMode::ModeB);
        let r2 = selector.race_measured(195.0, 200.0, 1);
        assert_eq!(r2.mode, SplitMode::ModeB, "within hysteresis stays Mode B");
        let mut r3 = selector.race_measured(50.0, 500.0, 1);
        for _ in 0..3 {
            if r3.mode == SplitMode::ModeA {
                break;
            }
            r3 = selector.race_measured(50.0, 500.0, 1);
        }
        assert_eq!(r3.mode, SplitMode::ModeA, "decisive win switches to Mode A");
        assert!(r3.switched);
    }
}
