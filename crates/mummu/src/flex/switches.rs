//! Host-path alternatives auto chooses between: each is a [`Knob`] raced on
//! the model's own sample and judged like every other knob
//! ([`crate::auto::search_knob`]), and its pick is persisted per weights ×
//! machine with the other knob picks. Nothing here is a constant verdict:
//! which side wins depends on the chip, the model and the shapes it runs.
//!
//! Setting 0 of each knob is the side that is never worse in quality (the
//! judge's reference); the other side must be judged acceptable and race
//! [`crate::auto::KNOB_SPEED_MARGIN`] faster to be picked.
//!
//! - `host-fused-gdn`: the fused host gated-delta-net middle vs the tensor
//!   path (only offered when the graph has a delta-net block).
//! - `host-vnni-limit`: the activation-quality limit above which a packed
//!   host GEMV falls back to the exact f32 path ([`VNNI_LIMIT_STEPS`],
//!   0 = exact everywhere). The judge sets it per model.
//! - `host-twin-gemv`: the packed (VNNI / NEON) twin GEMV vs the plain i8
//!   path.
//! - `host-conv-kernel` (aarch64 with `i8mm` only): `smmla` vs `sdot`
//!   conv kernel.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::auto::Knob;

/// Dispatch limits `host-vnni-limit` steps through, mildest first: setting
/// 0 sends every row to the exact path (the reference), the last sends
/// every row to the integer path.
pub const VNNI_LIMIT_STEPS: [f32; 6] = [0.0, 0.03, 0.06, 0.12, 0.25, f32::INFINITY];

/// The packed GEMV's limit before auto has picked one (what an untuned
/// process runs).
pub const VNNI_LIMIT_DEFAULT: f32 = 0.12;

static VNNI_LIMIT: AtomicU32 = AtomicU32::new(0x3df5_c28f); // 0.12f32

/// Current packed-GEMV quality limit (see [`crate::flex::kernels::quality_limit`]).
#[must_use]
pub fn vnni_limit() -> f32 {
    f32::from_bits(VNNI_LIMIT.load(Ordering::Relaxed))
}

/// Set the packed-GEMV quality limit (auto's pick).
pub fn set_vnni_limit(v: f32) {
    VNNI_LIMIT.store(v.to_bits(), Ordering::Relaxed);
}

/// aarch64 conv kernel: 0 = `smmla` when the chip has `i8mm`, 1 = `sdot`.
static CONV_KERNEL: AtomicUsize = AtomicUsize::new(0);

/// Does the conv prefer `sdot` over `smmla` (auto's pick)?
#[must_use]
pub fn conv_prefers_sdot() -> bool {
    CONV_KERNEL.load(Ordering::Relaxed) == 1
}

/// Does this chip have both conv kernels to choose between?
#[must_use]
pub fn conv_kernel_choice() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

type Switch = (Knob, Box<dyn Fn(usize)>);

/// `host-fused-gdn`: 0 fused, 1 tensor path.
#[must_use]
pub fn fused_gdn_knob() -> Switch {
    (Knob { name: "host-fused-gdn".into(), settings: 2 }, Box::new(|s| super::gdn::force_disable(s == 1)))
}

/// `host-vnni-limit` over [`VNNI_LIMIT_STEPS`].
#[must_use]
pub fn vnni_limit_knob() -> Switch {
    (
        Knob { name: "host-vnni-limit".into(), settings: VNNI_LIMIT_STEPS.len() },
        Box::new(|s| set_vnni_limit(VNNI_LIMIT_STEPS[s.min(VNNI_LIMIT_STEPS.len() - 1)])),
    )
}

/// `host-twin-gemv`: 0 packed twin, 1 plain i8.
#[must_use]
pub fn twin_gemv_knob() -> Switch {
    (Knob { name: "host-twin-gemv".into(), settings: 2 }, Box::new(|s| super::registry::force_disable(s == 1)))
}

/// `host-conv-kernel`: 0 `smmla`, 1 `sdot`.
#[must_use]
pub fn conv_kernel_knob() -> Switch {
    (Knob { name: "host-conv-kernel".into(), settings: 2 }, Box::new(|s| CONV_KERNEL.store(s.min(1), Ordering::Relaxed)))
}

/// The host-path switches a model on `device` exposes. `has_gdn`: the
/// model has a gated-delta-net block; `has_conv`: it runs the int8 conv.
/// Accelerator-resident models expose none (these paths do not run there).
#[must_use]
pub fn host_knobs(device: &burn::tensor::Device, has_gdn: bool, has_conv: bool) -> Vec<Switch> {
    if !crate::backend::is_flex(device) {
        return Vec::new();
    }
    let mut v = Vec::new();
    if has_gdn {
        v.push(fused_gdn_knob());
    }
    if super::kernels::vnni_available() || cfg!(target_arch = "aarch64") {
        // Limit first: the twin-vs-i8 race then runs at the chosen limit.
        v.push(vnni_limit_knob());
        v.push(twin_gemv_knob());
    }
    if has_conv && conv_kernel_choice() {
        v.push(conv_kernel_knob());
    }
    v
}

/// Serializes tests that flip these process-global switches.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::{AutoModel, Output, QuantSite, search_knob};
    use std::sync::Arc;

    /// A model whose sample reads one real switch: `time(s)` ms and wrong
    /// rows when `bad(s)`, where `s` is what `read` reports.
    struct Probe {
        knob: Switch,
        read: Box<dyn Fn() -> usize>,
        time: fn(usize) -> u64,
        bad: fn(usize) -> bool,
    }

    impl AutoModel for Probe {
        fn weights_id(&self) -> String {
            "probe".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            let s = (self.read)();
            std::thread::sleep(std::time::Duration::from_millis((self.time)(s)));
            let mut rows = vec![0f32; 100];
            for i in 0..50 {
                rows[i * 2 + usize::from((self.bad)(s) && i < 10)] = 1.0;
            }
            Ok(Output::Logits { rows, vocab: 2 })
        }
        fn quant_sites(&mut self) -> Vec<(usize, &mut dyn QuantSite)> {
            Vec::new()
        }
        fn set_pool(&mut self, _: Option<Arc<rayon::ThreadPool>>) {}
        fn knobs(&self) -> Vec<Knob> {
            vec![self.knob.0.clone()]
        }
        fn set_knob(&mut self, _: usize, s: usize) {
            (self.knob.1)(s);
        }
    }

    fn pick(mut p: Probe) -> usize {
        (p.knob.1)(0);
        let base = p.run_sample().unwrap();
        let n = p.knob.0.settings;
        search_knob(&mut p, 0, n, &base).unwrap()
    }

    fn gdn_side() -> usize {
        usize::from(!super::super::gdn::enabled())
    }
    fn twin_side() -> usize {
        usize::from(!super::super::registry::enabled())
    }
    fn limit_side() -> usize {
        VNNI_LIMIT_STEPS.iter().position(|v| v.to_bits() == vnni_limit().to_bits()).unwrap()
    }

    #[test]
    fn auto_picks_each_side_of_the_binary_switches() {
        let _g = TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _gdn = super::super::gdn::TOGGLE_LOCK.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reg = super::super::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = |_| false;
        for (make, read) in [
            (fused_gdn_knob as fn() -> Switch, gdn_side as fn() -> usize),
            (twin_gemv_knob, twin_side),
            (conv_kernel_knob, || usize::from(conv_prefers_sdot())),
        ] {
            // The alternative is faster and as good: picked, and left applied.
            let s = pick(Probe { knob: make(), read: Box::new(read), time: |s| if s == 1 { 8 } else { 20 }, bad: ok });
            assert_eq!((s, read()), (1, 1));
            // The default is faster: kept.
            let s = pick(Probe { knob: make(), read: Box::new(read), time: |s| if s == 1 { 20 } else { 8 }, bad: ok });
            assert_eq!((s, read()), (0, 0));
            // Faster but worse: the judge keeps the default.
            let s = pick(Probe { knob: make(), read: Box::new(read), time: |s| if s == 1 { 8 } else { 20 }, bad: |s| s == 1 });
            assert_eq!((s, read()), (0, 0));
        }
        super::super::gdn::force_disable(false);
        super::super::registry::force_disable(false);
        CONV_KERNEL.store(0, Ordering::Relaxed);
    }

    #[test]
    fn auto_sets_the_vnni_limit_from_the_judge() {
        let _g = TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        // Looser limits are faster; quality breaks past 0.12: 0.12 is picked.
        let s = pick(Probe {
            knob: vnni_limit_knob(),
            read: Box::new(limit_side),
            time: |s| 30 - 4 * s as u64,
            bad: |s| VNNI_LIMIT_STEPS[s] > 0.12,
        });
        assert_eq!(VNNI_LIMIT_STEPS[s], 0.12);
        assert_eq!(vnni_limit(), 0.12);
        // A model whose activations tolerate everything: no fallback at all.
        let s = pick(Probe { knob: vnni_limit_knob(), read: Box::new(limit_side), time: |s| 30 - 4 * s as u64, bad: |_| false });
        assert_eq!(s, VNNI_LIMIT_STEPS.len() - 1);
        // A model where only the tightest limit is good enough.
        let s = pick(Probe {
            knob: vnni_limit_knob(),
            read: Box::new(limit_side),
            time: |s| 30 - 4 * s as u64,
            bad: |s| VNNI_LIMIT_STEPS[s] > 0.03,
        });
        assert_eq!(VNNI_LIMIT_STEPS[s], 0.03);
        set_vnni_limit(VNNI_LIMIT_DEFAULT);
    }

    #[test]
    fn default_limit_matches_its_bits() {
        assert_eq!(f32::from_bits(0x3df5_c28f), VNNI_LIMIT_DEFAULT);
    }
}
