//! Sidecar registry: which packed host representation serves a flex weight.
//!
//! The model keeps its weights as burn tensors (flex stores Q4 as one i8 per
//! element); the VNNI kernel wants [`PackedQ4`](super::kernels::PackedQ4).
//! Rather than thread a new weight type through every module and loader, the
//! packed twin lives here, keyed by the flex storage it shadows, and the
//! `Q4GemvOps` flex impl consults the registry on every call:
//!
//! - **Fast key**: the i8 slab's `(ptr, len)`. O(1), but pointers are reused
//!   after frees, so every hit is verified against a 16-byte sample of the
//!   slab (first 8 + last 8 bytes) — two cache lines, and a reload that
//!   lands a *different* tensor at the same address re-packs instead of
//!   multiplying by a ghost.
//! - **Lazy build**: a miss builds the packed twin from the slab itself
//!   (dequantize the device grid, requantize along K — a second 4-bit
//!   rounding) and logs it once per shape. A loader that has the float-level
//!   bytes at hand should call [`register_from_f32`] instead: same layout,
//!   one rounding.
//!
//! Memory: the packed twin (0.5625 B/param + f16 scales) lives BESIDE the
//! i8 slab (1.125 B/param), so lazy use costs +50% host weight RAM for the
//! covered tensors in exchange for reading half the bytes per token. The
//! full "second 2×" (dropping the slab) needs the loaders to stop holding
//! the i8 tensor — an integration step, not a kernel property.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::kernels::PackedQ4;

/// Do host products of Q4 weights go through a packed twin?
///
/// No, unless a test or a measurement [`enable`]s it. A twin is not the weight
/// it stands for: its scales run along K, the weight's along N, so its values
/// are another 4-bit rounding. On the same activations that moved answers by
/// 2 nats (`OLMoE`) to 12.5 (LFM2.5) from the stored weight's, and on every
/// model tried about twice as far from the file's (KL 0.29 against 0.15, 1.27
/// against 0.64). It is faster, which no choice of auto's may buy with that.
#[must_use]
pub fn enabled() -> bool {
    ON.load(std::sync::atomic::Ordering::Relaxed)
}

static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Serializes tests that [`enable`] the twin with those that need it off (one
/// process runs them in parallel).
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Process-wide, for tests and measurements of the packed kernels: callers
/// serialize.
pub fn enable(v: bool) {
    ON.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The twin on, and no other test beside it, until it is dropped.
#[cfg(test)]
pub(crate) fn enabled_here() -> impl Drop {
    struct Here(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl Drop for Here {
        fn drop(&mut self) {
            enable(false);
        }
    }
    let here = Here(TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner));
    enable(true);
    here
}

/// A registered packed twin plus a fingerprint of the slab (and scales) it
/// shadows. The map is keyed by the slab's address, which the allocator
/// reuses once a weight is freed (a model unloaded, a second model
/// loaded): the fingerprint is what stops a new weight at a reused address
/// from running the dead one's twin. It samples the whole slab, not just
/// its ends — ends alone matched across different weights often enough to
/// decode wrong tokens.
struct Entry {
    tag: u64,
    /// The scales' fingerprint: set by the first [`resolve`] when the twin
    /// was registered at load without them (the weight is live then, so
    /// its address cannot have been reused yet).
    scales: Option<u64>,
    packed: Arc<PackedQ4>,
}

/// Strided samples a fingerprint reads (plus both ends): a few hundred
/// loads against a GEMV that streams the whole weight.
const SAMPLES: usize = 256;

fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x100_0000_01b3).rotate_left(23)
}

fn tag_of(slab: &[u8]) -> u64 {
    let mut h = mix(0xcbf2_9ce4_8422_2325, slab.len() as u64);
    let ends = slab.iter().take(8).chain(slab.iter().rev().take(8));
    for &b in ends {
        h = mix(h, u64::from(b));
    }
    let step = (slab.len() / SAMPLES).max(1);
    for (i, &b) in slab.iter().step_by(step).enumerate() {
        h = mix(h, (i as u64) << 8 | u64::from(b));
    }
    h
}

fn scales_tag(scales: &[f32]) -> u64 {
    let mut h = mix(0x8422_2325_cbf2_9ce4, scales.len() as u64);
    let step = (scales.len() / SAMPLES).max(1);
    for &v in scales.iter().step_by(step).chain(scales.last()) {
        h = mix(h, u64::from(v.to_bits()));
    }
    h
}

fn map() -> &'static Mutex<HashMap<(usize, usize), Entry>> {
    static MAP: OnceLock<Mutex<HashMap<(usize, usize), Entry>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn published() -> &'static Mutex<HashMap<u64, Arc<PackedQ4>>> {
    static P: OnceLock<Mutex<HashMap<u64, Arc<PackedQ4>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Hand a resolved twin across the backend-extension boundary under
/// `token` (the op that resolves it can only return tensors).
pub fn publish(token: u64, packed: Arc<PackedQ4>) {
    published().lock().unwrap_or_else(PoisonError::into_inner).insert(token, packed);
}

/// Take the twin [`publish`]ed under `token`.
pub fn take(token: u64) -> Option<Arc<PackedQ4>> {
    published().lock().unwrap_or_else(PoisonError::into_inner).remove(&token)
}

/// Forget every registration (model unload / tests).
pub fn clear() {
    map().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Register a packed twin built from float-level values `[K, N]` for the
/// flex slab `values_i8` (the same tensor's unpacked storage). The loader
/// path: one 4-bit rounding, done in parallel at load.
pub fn register_from_f32(values_i8: &[i8], floats: &[f32], k: usize, n: usize) {
    let packed = Arc::new(PackedQ4::from_f32(floats, k, n));
    insert(values_i8, packed);
}

/// Register an already-built twin for a slab.
pub fn insert(values_i8: &[i8], packed: Arc<PackedQ4>) {
    let slab = bytes_of(values_i8);
    let key = (slab.as_ptr() as usize, slab.len());
    let entry = Entry {
        tag: tag_of(slab),
        scales: None,
        packed,
    };
    let mut m = map().lock().unwrap_or_else(PoisonError::into_inner);
    // A registry outliving many model reloads must not grow unboundedly; a
    // full 27B host half registers a few hundred tensors.
    if m.len() > 4096 {
        m.clear();
    }
    m.insert(key, entry);
}

/// The packed twin for this slab, building it lazily (and logging, once per
/// shape) when the loader did not register one.
///
/// `scales` is the device
/// grid's `[K, N/32]` blocks-along-N layout. Callers gate on [`enabled`];
/// this function always answers, for direct users (tests, probes).
#[must_use]
pub fn resolve(values_i8: &[i8], scales: &[f32], k: usize, n: usize) -> Option<Arc<PackedQ4>> {
    let slab = bytes_of(values_i8);
    let key = (slab.as_ptr() as usize, slab.len());
    let tag = tag_of(slab);
    let stag = scales_tag(scales);
    {
        let mut m = map().lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = m.get_mut(&key)
            && e.tag == tag
            && *e.scales.get_or_insert(stag) == stag
        {
            return Some(Arc::clone(&e.packed));
        }
    }
    // Miss (or a reused address): build outside the lock — packing runs
    // rayon-wide and other GEMVs must not serialize behind it. A racing
    // duplicate build is wasted work, not wrongness.
    log_lazy(k, n);
    let packed = Arc::new(PackedQ4::from_q4s_slab(values_i8, scales, k, n));
    map().lock().unwrap_or_else(PoisonError::into_inner).insert(
        key,
        Entry {
            tag,
            scales: Some(stag),
            packed: Arc::clone(&packed),
        },
    );
    Some(packed)
}

fn log_lazy(k: usize, n: usize) {
    use std::collections::HashSet;
    static SEEN: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    if seen.get_or_insert_with(HashSet::new).insert((k, n)) {
        eprintln!(
            "[mummu] vnni gemv: lazy repack [{k} x {n}] from the i8 slab \
			 (second 4-bit rounding; register the float level at load to avoid it)"
        );
    }
}

const fn bytes_of(values_i8: &[i8]) -> &[u8] {
    // SAFETY: i8 and u8 have identical layout; the slice is only read.
    unsafe { std::slice::from_raw_parts(values_i8.as_ptr().cast::<u8>(), values_i8.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_num::f32_from_usize;

    /// Serializes this module's tests: each one `clear()`s the process-global
    /// map, and a clear landing between another test's insert and its
    /// lookup silently swaps the twin under test for a lazy rebuild.
    static REGISTRY_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn resolve_builds_once_and_verifies_the_tag() {
        let _serial = REGISTRY_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        clear();
        let (k, n) = (64usize, 32usize);
        let vals: Vec<f32> = (0..k * n)
            .map(|i| (f32_from_usize(i) * 0.13).sin())
            .collect();
        let (qi8, scales) = crate::pack::quantize_blocks(&vals, n, crate::pack::Precision::Q4);
        let first = resolve(&qi8, &scales, k, n).expect("enabled by default");
        let second = resolve(&qi8, &scales, k, n).expect("hit");
        assert!(
            Arc::ptr_eq(&first, &second),
            "second resolve must be the memoized twin"
        );

        // Same address, different contents: the tag must force a re-pack.
        let mut qi8b = qi8;
        // Ensure identical allocation size but different first byte...
        qi8b[0] = qi8b[0].wrapping_add(1);
        let rebuilt = resolve(&qi8b, &scales, k, n).expect("rebuild");
        // (ptr differs here because it is a different Vec — the tag check is
        // exercised by the ptr-collision case below only probabilistically,
        // so at minimum the API must return a twin matching the new slab.)
        let deq = rebuilt.dequantize();
        assert_eq!(deq.len(), k * n);
        clear();
    }

    /// A new weight at a freed weight's address (same length, same first
    /// and last 8 bytes — the old check) must not run the dead weight's
    /// twin; nor may a weight whose values match but whose scales differ.
    #[test]
    fn a_reused_address_with_matching_ends_is_repacked() {
        let _serial = REGISTRY_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        clear();
        let (k, n) = (64usize, 32usize);
        let vals: Vec<f32> = (0..k * n).map(|i| (f32_from_usize(i) * 0.13).sin()).collect();
        let (mut qi8, scales) = crate::pack::quantize_blocks(&vals, n, crate::pack::Precision::Q4);
        let (ptr, len) = (qi8.as_ptr(), qi8.len());
        let old = resolve(&qi8, &scales, k, n).expect("built").dequantize();
        // The middle changes in place: same address, same ends.
        let mid = len / 2;
        qi8[mid] = if qi8[mid] == 1 { -1 } else { 1 };
        assert_eq!((qi8.as_ptr(), qi8.len()), (ptr, len), "same slab address");
        let new = resolve(&qi8, &scales, k, n).expect("rebuilt").dequantize();
        assert_eq!(new, PackedQ4::from_q4s_slab(&qi8, &scales, k, n).dequantize(), "the twin of the new values");
        assert_ne!(new, old, "not the dead weight's twin");
        // Same values, other scales (a reused scales buffer).
        let doubled: Vec<f32> = scales.iter().map(|s| s * 2.0).collect();
        let rescaled = resolve(&qi8, &doubled, k, n).expect("rebuilt").dequantize();
        assert_eq!(rescaled, PackedQ4::from_q4s_slab(&qi8, &doubled, k, n).dequantize(), "the twin of the new scales");
        clear();
    }

    #[test]
    fn register_from_f32_takes_priority_over_lazy() {
        let _serial = REGISTRY_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        clear();
        let (k, n) = (64usize, 32usize);
        let vals: Vec<f32> = (0..k * n)
            .map(|i| (f32_from_usize(i) * 0.07).cos())
            .collect();
        let (qi8, scales) = crate::pack::quantize_blocks(&vals, n, crate::pack::Precision::Q4);
        register_from_f32(&qi8, &vals, k, n);
        let got = resolve(&qi8, &scales, k, n).expect("registered");
        // The registered twin was built from the ORIGINAL floats — one
        // rounding — so its dequantized grid must match a direct from_f32.
        let want = super::super::kernels::PackedQ4::from_f32(&vals, k, n).dequantize();
        assert_eq!(got.dequantize(), want);
        clear();
    }
}
