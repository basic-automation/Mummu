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
//! - `host-prefill-8bit`: whether a native k-quant site's multi-row
//!   (prefill) product may run an activation-quantizing arm (the Q8_K
//!   integer kernel or its panel GEMM) where that arm races faster, or must
//!   stay on the exact f32-activation arm (dequantized weights). Setting 0
//!   (exact) is the reference; the integer arms win only through the judge.
//! - `gpu-prefill-half` (accelerator graphs): whether a native k-quant
//!   site's multi-row product on the accelerator may run the tensor-core
//!   arm (weights decoded to f16, activations rounded to f16, f32
//!   accumulation) where it races faster, or must stay on the exact f32
//!   arms. Setting 0 (exact) is the reference; the half arm wins only
//!   through the judge. Setting 2 sums 128 terms at a time in f16. The
//!   integer tensor cores (activations as i8 with a scale per 256) were
//!   setting 3 and are deleted, kernel and all: they moved the answers of
//!   a model with outliers in its activations by 1.7 nats while its
//!   perplexity got better, and were barely faster than setting 2. A saved
//!   pick of 3 still reads as 2 ([`still_offered`]).
//! - `host-head-two-pass`: the output layer in one pass over the file's blocks,
//!   or in two ([`crate::nn::kquant::coarse`]) where the best token is all
//!   that is read ([`crate::models::BestOnly`]).
//! - `host-head-bounded`: the packed host output layer dense, or by the
//!   norm-bounded exact top-k walk ([`super::head`]) whose unevaluated
//!   coordinates are sentinels. Exact for the candidates a request reads,
//!   so it is timed like the two-pass head and never judged by: the judge
//!   reads every logit, and a sentinel is not one.
//! - `host-conv-kernel` (aarch64 with `i8mm` only): `smmla` vs `sdot`
//!   conv kernel.
//! - `conv-winograd`: size-3 dense convs in the shared convolution by
//!   Winograd F(2,3) (four half-length products for two outputs, a third
//!   fewer multiplies, transforms on both sides) vs the direct shifted
//!   products. Float only: in int8 the transform error grows, so an int8
//!   conv never takes it, and a model whose convs all run int8 races a
//!   tie and keeps the direct side.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use crate::auto::Knob;

/// Prompt micro-batches auto races on a host graph
/// ([`crate::auto::tune_graph`]): the rows of one walk over the layers.
/// Fewer rows keep a layer's activations in cache between its ops, more
/// rows spread each weight tile's unpacking over more products.
pub const MICRO_BATCH_STEPS: [usize; 4] = [128, 256, 512, 1024];

/// The same on an accelerator, where every piece costs the host another walk
/// of launches. Raced ([`crate::auto::BatchRace`]) up to the widest the free
/// memory has room for beside a model that is wholly on the card. (512 lost
/// to 1024 on qwen2.5, LFM2.5 and `OLMoE`.)
pub const DEVICE_BATCH_STEPS: [usize; 3] = [1024, 2048, 4096];

/// The prompt micro-batch before auto has raced one.
pub const MICRO_BATCH_DEFAULT: usize = 512;

/// One model's host-path picks. Every model (graph or pool-holding model)
/// owns its own, auto's knobs write only that one, and the model installs
/// it ([`scoped`]) around its own work: two models in one process never
/// see each other's picks, so each runs only what its own judge accepted.
#[derive(Debug)]
pub struct Profile {
    no_gdn: AtomicBool,
    sdot: AtomicBool,
    winograd: AtomicBool,
    int_prefill: AtomicBool,
    micro_batch: AtomicUsize,
    device_batch: AtomicUsize,
    team: AtomicBool,
    draft_team: AtomicBool,
    wide_draft_team: AtomicBool,
    /// 0 exact, 1 f16 tensor cores too, 2 their f16 sums.
    half_prefill: AtomicU8,
    gpu_share: AtomicBool,
    two_pass_head: AtomicBool,
    bounded_head: AtomicBool,
    kv_half_from: AtomicUsize,
    kv_e4m3_from: AtomicUsize,
    ways: std::sync::Mutex<Option<Arc<super::ways::Ways>>>,
    draft_ways: std::sync::Mutex<Option<Arc<super::ways::Ways>>>,
    wide_draft_ways: std::sync::Mutex<Option<Arc<super::ways::Ways>>>,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            no_gdn: AtomicBool::new(false),
            sdot: AtomicBool::new(false),
            winograd: AtomicBool::new(false),
            int_prefill: AtomicBool::new(false),
            micro_batch: AtomicUsize::new(MICRO_BATCH_DEFAULT),
            device_batch: AtomicUsize::new(usize::MAX),
            team: AtomicBool::new(false),
            draft_team: AtomicBool::new(false),
            wide_draft_team: AtomicBool::new(false),
            half_prefill: AtomicU8::new(0),
            gpu_share: AtomicBool::new(false),
            two_pass_head: AtomicBool::new(false),
            bounded_head: AtomicBool::new(false),
            kv_half_from: AtomicUsize::new(usize::MAX),
            kv_e4m3_from: AtomicUsize::new(usize::MAX),
            ways: std::sync::Mutex::new(None),
            draft_ways: std::sync::Mutex::new(None),
            wide_draft_ways: std::sync::Mutex::new(None),
        }
    }
}

impl Profile {
    /// Prompt rows one host forward walks the graph with at a time.
    #[must_use]
    pub fn micro_batch(&self) -> usize {
        self.micro_batch.load(Ordering::Relaxed).max(1)
    }
    /// Set the prompt micro-batch (auto's pick).
    pub fn set_micro_batch(&self, n: usize) {
        self.micro_batch.store(n, Ordering::Relaxed);
    }
    /// Prompt rows one accelerator forward walks the graph with at a time
    /// (untuned: all of them).
    #[must_use]
    pub fn device_batch(&self) -> usize {
        self.device_batch.load(Ordering::Relaxed).max(1)
    }
    /// Set [`Self::device_batch`] (auto's pick).
    pub fn set_device_batch(&self, n: usize) {
        self.device_batch.store(n, Ordering::Relaxed);
    }
    /// Do decode steps run as one [`crate::flex::team`] region?
    #[must_use]
    pub fn team(&self) -> bool {
        self.team.load(Ordering::Relaxed)
    }
    /// Set [`Self::team`] (auto's pick).
    pub fn set_team(&self, on: bool) {
        self.team.store(on, Ordering::Relaxed);
    }
    /// Do the steps that verify a draft run as one region? They are a few
    /// rows wide, one that decodes a token is one.
    #[must_use]
    pub fn draft_team(&self) -> bool {
        self.draft_team.load(Ordering::Relaxed)
    }
    /// Set [`Self::draft_team`] (auto's pick).
    pub fn set_draft_team(&self, on: bool) {
        self.draft_team.store(on, Ordering::Relaxed);
    }
    /// [`Self::draft_team`] of the wide steps that verify a draft (six rows
    /// and more): they compute more on the same bytes, so the team that is
    /// fastest for a short draft need not be fastest for them.
    #[must_use]
    pub fn wide_draft_team(&self) -> bool {
        self.wide_draft_team.load(Ordering::Relaxed)
    }
    /// Set [`Self::wide_draft_team`] (auto's pick).
    pub fn set_wide_draft_team(&self, on: bool) {
        self.wide_draft_team.store(on, Ordering::Relaxed);
    }
    /// The ways decode steps choose among as they run ([`super::ways`]);
    /// `None`: they run on the graph's pool as [`Self::team`] says.
    #[must_use]
    pub fn ways(&self) -> Option<Arc<super::ways::Ways>> {
        self.ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
    /// Set [`Self::ways`]: once every pick is made, as a race needs its arms
    /// to stay what they are.
    pub fn set_ways(&self, ways: Option<Arc<super::ways::Ways>>) {
        *self.ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = ways;
    }
    /// [`Self::ways`] of the steps that verify a draft.
    #[must_use]
    pub fn draft_ways(&self) -> Option<Arc<super::ways::Ways>> {
        self.draft_ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
    /// Set [`Self::draft_ways`].
    pub fn set_draft_ways(&self, ways: Option<Arc<super::ways::Ways>>) {
        *self.draft_ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = ways;
    }
    /// [`Self::ways`] of the wide steps that verify a draft.
    #[must_use]
    pub fn wide_draft_ways(&self) -> Option<Arc<super::ways::Ways>> {
        self.wide_draft_ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
    /// Set [`Self::wide_draft_ways`].
    pub fn set_wide_draft_ways(&self, ways: Option<Arc<super::ways::Ways>>) {
        *self.wide_draft_ways.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = ways;
    }
    /// May the output layer run in two passes?
    #[must_use]
    pub fn two_pass_head(&self) -> bool {
        self.two_pass_head.load(Ordering::Relaxed)
    }
    /// May the packed host output layer run the bounded top-k walk
    /// ([`super::head`]) instead of the dense product?
    #[must_use]
    pub fn bounded_head(&self) -> bool {
        self.bounded_head.load(Ordering::Relaxed)
    }
    /// Rows from which the host's key/value cache is kept in f16
    /// (`usize::MAX`: never, 0: always).
    #[must_use]
    pub fn kv_half_from(&self) -> usize {
        self.kv_half_from.load(Ordering::Relaxed)
    }
    /// Set [`Self::kv_half_from`] (auto's pick).
    pub fn set_kv_half_from(&self, rows: usize) {
        self.kv_half_from.store(rows, Ordering::Relaxed);
    }
    /// Rows from which the host's key/value cache is kept as e4m3 codes
    /// with a scale a head (`usize::MAX`: never, 0: always). Past
    /// [`Self::kv_half_from`] it wins: a quarter of the f32 bytes, half
    /// the f16 ones. Nothing sets it yet — auto has not judged e4m3
    /// against the quality budget the way it judges f16, so the default
    /// never takes it.
    #[must_use]
    pub fn kv_e4m3_from(&self) -> usize {
        self.kv_e4m3_from.load(Ordering::Relaxed)
    }
    /// Set [`Self::kv_e4m3_from`].
    pub fn set_kv_e4m3_from(&self, rows: usize) {
        self.kv_e4m3_from.store(rows, Ordering::Relaxed);
    }}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Profile>>> = const { RefCell::new(None) };
}

/// The profile installed on this thread (None: defaults).
#[must_use]
pub fn current() -> Option<Arc<Profile>> {
    CURRENT.with(|c| c.borrow().clone())
}

/// Run `f` with `p` installed on this thread, restoring what was there.
/// Parallel fan-outs that call dispatching kernels from worker threads
/// capture [`current`] and re-install it in each task.
pub fn scoped<R>(p: Option<Arc<Profile>>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<Profile>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            CURRENT.with(|c| *c.borrow_mut() = prev);
        }
    }
    let _restore = Restore(CURRENT.with(|c| std::mem::replace(&mut *c.borrow_mut(), p)));
    f()
}

// Every decision site must call this on the thread that `scoped` set up
// (Graph::run, or the MoE fan-outs that re-install the
// profile on their workers). A read inside a rayon worker closure that was
// not wrapped in `scoped` silently gets the untuned defaults `d`: move such
// a read before the `par_iter`, or wrap the closure in
// `scoped(current(), ..)` as nn/moe.rs does.
fn read<R>(f: impl FnOnce(&Profile) -> R, d: R) -> R {
    CURRENT.with(|c| c.borrow().as_deref().map_or(d, f))
}

/// Rows from which the running model's host cache is f16
/// ([`Profile::kv_half_from`]).
#[must_use]
pub fn kv_half_from() -> usize {
    read(Profile::kv_half_from, usize::MAX)
}

/// Rows from which the running model's host cache is e4m3
/// ([`Profile::kv_e4m3_from`]).
#[must_use]
pub fn kv_e4m3_from() -> usize {
    read(Profile::kv_e4m3_from, usize::MAX)
}

/// Does the running model keep the fused host gated-delta-net?
#[must_use]
pub fn gdn_on() -> bool {
    read(|p| !p.no_gdn.load(Ordering::Relaxed), true)
}

/// May the running model's native k-quant prefill run an
/// activation-quantizing arm (auto's judged pick; untuned: no, the exact
/// f32-activation arm)?
#[must_use]
pub fn int_prefill_on() -> bool {
    read(|p| p.int_prefill.load(Ordering::Relaxed), false)
}

/// May the running model's accelerator k-quant prefill run the f16
/// tensor-core arm (auto's judged pick; untuned: no, the exact f32 arms)?
#[must_use]
pub fn half_prefill_on() -> bool {
    lossy_prefill() > 0
}

/// How far that arm may round: 0 not at all, else as
/// [`crate::nn::tile_gpu::Cores::of`] that level says.
#[must_use]
pub fn lossy_prefill() -> u8 {
    read(|p| p.half_prefill.load(Ordering::Relaxed), 0)
}

/// May the running model's host prompt products leave rows to a GPU that
/// computes in the host's memory (auto's timed pick; untuned: no)?
#[must_use]
pub fn gpu_share_on() -> bool {
    read(|p| p.gpu_share.load(Ordering::Relaxed), false)
}

/// Runs of [`judged`] in progress (a count: tunes of two models may overlap,
/// and one ending must not end the other's).
static JUDGING: AtomicU32 = AtomicU32::new(0);

/// Run `f` with every accepted accelerator half-precision arm forced on:
/// the arms are raced where they run, so at the judge's short sample the
/// exact arm may win the clock (and a racing call answers with the exact
/// arm) and the judge would score an output the lossy arm never touched.
/// Process-wide: another model reading it only runs an arm its own switch
/// already allows.
pub fn judged<R>(f: impl FnOnce() -> R) -> R {
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            JUDGING.fetch_sub(1, Ordering::Relaxed);
        }
    }
    JUDGING.fetch_add(1, Ordering::Relaxed);
    let _leave = Leave;
    f()
}

/// Is auto taking the sample a setting is judged on ([`judged`])? What a
/// setting races on its own has to be raced now, or the timing that follows
/// compares a setting with itself.
#[must_use]
pub fn judging() -> bool {
    JUDGING.load(Ordering::Relaxed) > 0
}

/// Must an allowed half-precision arm run without a race (see [`judged`])?
#[must_use]
pub fn half_prefill_forced() -> bool {
    judging() && half_prefill_on()
}

/// May the running model's packed host output layer run the bounded
/// top-k walk (auto's timed pick; untuned: no, the dense head)?
#[must_use]
pub fn bounded_head_on() -> bool {
    read(Profile::bounded_head, false)
}

/// Does the running model's conv prefer `sdot` over `smmla` (auto's pick)?
#[must_use]
pub fn conv_prefers_sdot() -> bool {
    read(|p| p.sdot.load(Ordering::Relaxed), false)
}

/// May the running model's size-3 dense convs run Winograd F(2,3) in
/// the shared convolution (auto's judged pick; untuned: no, the direct
/// shifted products are the reference)?
#[must_use]
pub fn winograd_on() -> bool {
    read(|p| p.winograd.load(Ordering::Relaxed), false)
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

/// `host-fused-gdn` on `p`: 0 fused, 1 tensor path.
#[must_use]
pub fn fused_gdn_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-fused-gdn".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.no_gdn.store(s == 1, Ordering::Relaxed)))
}

/// `host-prefill-8bit` on `p`: 0 exact f32-activation prefill, 1 the
/// timed race may pick the integer / panel arms.
#[must_use]
pub fn int_prefill_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-prefill-8bit".into(), settings: 2, raced_inside: true }, Box::new(move |s| p.int_prefill.store(s == 1, Ordering::Relaxed)))
}

/// `gpu-prefill-half` on `p`: 0 exact f32 prefill, 1 the timed race may
/// pick the f16 tensor-core arm, 2 its f16 sums as well.
/// From 1 on the backend's tuner may also round a float product's factors
/// ([`crate::nn::full_gpu`]).
#[must_use]
pub fn half_prefill_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (
        Knob { name: HALF_PREFILL.into(), settings: HALF_PREFILL_SETTINGS, raced_inside: true },
        Box::new(move |s| p.half_prefill.store(s.min(HALF_PREFILL_SETTINGS - 1) as u8, Ordering::Relaxed)),
    )
}

const HALF_PREFILL: &str = "gpu-prefill-half";
const HALF_PREFILL_SETTINGS: usize = 3;

/// The setting a pick saved for `knob` stands for now: one it no longer has
/// is the most it still offers of the same arms, which was judged on the way
/// to it.
#[must_use]
pub fn still_offered(knob: &str, setting: usize) -> usize {
    if knob == HALF_PREFILL { setting.min(HALF_PREFILL_SETTINGS - 1) } else { setting }
}

/// `host-prefill-gpu-share` on `p`: 0 the host alone, 1 a GPU in the host's
/// memory may compute rows of a prompt's products, as many as a race per shape
/// says. The answers are the same; the whole sample is timed, because a share
/// that wins on one product can still lose over a prompt (Ryzen 9 7950X3D and
/// its Radeon, 128 rows: 10% faster alone, 19% slower over the layers).
#[must_use]
pub fn gpu_share_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-prefill-gpu-share".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.gpu_share.store(s == 1, Ordering::Relaxed)))
}

/// `host-head-two-pass` on `p`: 0 one pass over the file's blocks, 1 two
/// where nothing but the best token is read.
#[must_use]
pub fn two_pass_head_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-head-two-pass".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.two_pass_head.store(s == 1, Ordering::Relaxed)))
}

/// `host-head-bounded` on `p`: 0 the dense packed head, 1 the
/// norm-bounded exact top-k walk. The walk's sentinels are exact only
/// for the candidates a request reads, so like the two-pass head it is
/// timed as a best-token request runs it and judged on the dense logits
/// ([`judging`] keeps it out of the judge's sample).
#[must_use]
pub fn bounded_head_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-head-bounded".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.bounded_head.store(s == 1, Ordering::Relaxed)))
}

/// `host-conv-kernel` on `p`: 0 `smmla`, 1 `sdot`.
#[must_use]
pub fn conv_kernel_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "host-conv-kernel".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.sdot.store(s == 1, Ordering::Relaxed)))
}

/// `conv-winograd` on `p`: 0 direct shifted products, 1 Winograd F(2,3)
/// where the shared convolution applies it (dense, kernel 3, stride and
/// dilation 1, float; see [`crate::nn::conv`]).
#[must_use]
pub fn winograd_knob(p: &Arc<Profile>) -> Switch {
    let p = Arc::clone(p);
    (Knob { name: "conv-winograd".into(), settings: 2, raced_inside: false }, Box::new(move |s| p.winograd.store(s == 1, Ordering::Relaxed)))
}

/// The host-path switches a graph on `device` exposes, writing `p`.
/// `has_gdn`: the graph has a gated-delta-net block. Accelerator-resident
/// graphs expose only the accelerator prefill switch ([`half_prefill_knob`]).
/// The conv kernel has a knob of its own ([`conv_kernel_knob`]), offered
/// where convs run in int8.
pub fn host_knobs(p: &Arc<Profile>, device: &burn::tensor::Device, has_gdn: bool) -> Vec<Switch> {
    if !crate::backend::is_flex(device) {
        return if crate::nn::kquant_gpu::supported(device) { vec![half_prefill_knob(p)] } else { Vec::new() };
    }
    let mut v = vec![int_prefill_knob(p)];
    // It takes rows of the arm the knob before it allows.
    if crate::backend::has_integrated_gpu() {
        v.push(gpu_share_knob(p));
    }
    if has_gdn {
        v.push(fused_gdn_knob(p));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto::{AutoModel, Output, QuantSite, search_knob};

    /// A model whose sample reads its own profile: `time(s)` ms and wrong
    /// rows when `bad(s)`, where `s` is what `read` reports with the
    /// profile installed.
    struct Probe {
        profile: Arc<Profile>,
        knob: Switch,
        read: fn() -> usize,
        time: fn(usize) -> u64,
        bad: fn(usize) -> bool,
    }

    impl AutoModel for Probe {
        fn weights_id(&self) -> String {
            "probe".into()
        }
        fn run_sample(&self) -> Result<Output, String> {
            let s = scoped(Some(Arc::clone(&self.profile)), self.read);
            crate::auto::clock::spend(std::time::Duration::from_millis((self.time)(s)));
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

    fn pick(mut p: Probe) -> (usize, usize) {
        (p.knob.1)(0);
        let base = p.run_sample().unwrap();
        let n = p.knob.0.settings;
        let s = search_knob(&mut p, 0, n, &base).unwrap();
        (s, scoped(Some(Arc::clone(&p.profile)), p.read))
    }

    fn probe(make: fn(&Arc<Profile>) -> Switch, read: fn() -> usize, time: fn(usize) -> u64, bad: fn(usize) -> bool) -> Probe {
        let profile = Arc::new(Profile::default());
        Probe { knob: make(&profile), profile, read, time, bad }
    }

    #[test]
    fn auto_picks_each_side_of_the_binary_switches() {
        let ok = |_| false;
        for (make, read) in [
            (fused_gdn_knob as fn(&Arc<Profile>) -> Switch, (|| usize::from(!gdn_on())) as fn() -> usize),
            (conv_kernel_knob, || usize::from(conv_prefers_sdot())),
            (winograd_knob, || usize::from(winograd_on())),
            (gpu_share_knob, || usize::from(gpu_share_on())),
        ] {
            // The alternative is faster and as good: picked, and left applied.
            assert_eq!(pick(probe(make, read, |s| if s == 1 { 8 } else { 20 }, ok)), (1, 1));
            // The default is faster: kept.
            assert_eq!(pick(probe(make, read, |s| if s == 1 { 20 } else { 8 }, ok)), (0, 0));
            // Faster but worse: the judge keeps the default.
            assert_eq!(pick(probe(make, read, |s| if s == 1 { 8 } else { 20 }, |s| s == 1)), (0, 0));
        }
        // Nothing leaked to this thread or the process.
        assert!(gdn_on() && !conv_prefers_sdot() && !winograd_on());
    }

    #[test]
    fn prefill_int_is_judged_on_quality_alone() {
        let read = || usize::from(int_prefill_on());
        // The sample cannot time the prefill arms (they race per site):
        // a setting tied on quality is taken even when the sample is no
        // faster (a quality tie goes to the faster arm, raced per site).
        assert_eq!(pick(probe(int_prefill_knob, read, |_| 5, |_| false)), (1, 1));
        // A worse one is never taken, however fast.
        assert_eq!(pick(probe(int_prefill_knob, read, |s| if s == 1 { 1 } else { 20 }, |s| s == 1)), (0, 0));
        assert!(!int_prefill_on());
        // Three settings, each allowing the arms of the one before: the last
        // that ties on quality. The integer tensor cores are none of them.
        let read = || usize::from(lossy_prefill());
        assert_eq!(pick(probe(half_prefill_knob, read, |_| 5, |_| false)), (2, 2));
        // The f16 sums are worse.
        assert_eq!(pick(probe(half_prefill_knob, read, |s| [20, 5, 3][s], |s| s == 2)), (1, 1));
        // All are worse, however fast: exact.
        assert_eq!(pick(probe(half_prefill_knob, read, |s| [20, 5, 3][s], |s| s > 0)), (0, 0));
        assert!(!half_prefill_on());
    }

    #[test]
    fn two_models_keep_their_own_picks() {
        let micro_batch = || read(Profile::micro_batch, MICRO_BATCH_DEFAULT);
        let a = Arc::new(Profile::default());
        let b = Arc::new(Profile::default());
        a.set_micro_batch(128);
        (fused_gdn_knob(&a).1)(1);
        b.set_micro_batch(256);
        let on_a = scoped(Some(Arc::clone(&a)), || (micro_batch(), gdn_on()));
        let on_b = scoped(Some(Arc::clone(&b)), || (micro_batch(), gdn_on()));
        assert_eq!(on_a, (128, false));
        assert_eq!(on_b, (256, true));
        // Nested: the inner model's, then the outer's back.
        scoped(Some(Arc::clone(&a)), || {
            scoped(Some(Arc::clone(&b)), || assert_eq!(micro_batch(), 256));
            assert_eq!(micro_batch(), 128);
        });
        assert_eq!(micro_batch(), MICRO_BATCH_DEFAULT);
        // A worker thread sees only what is installed on it.
        let got = std::thread::scope(|sc| sc.spawn(|| scoped(Some(Arc::clone(&a)), micro_batch)).join().unwrap());
        assert_eq!(got, 128);
    }

    /// The bounded head is one model's pick, not the process's: untuned
    /// and uninstalled both read dense, and turning it on for one model
    /// leaves another's head dense.
    #[test]
    fn the_bounded_head_is_each_models_own_pick() {
        assert!(!bounded_head_on(), "no model installed: dense");
        let a = Arc::new(Profile::default());
        let b = Arc::new(Profile::default());
        assert!(!a.bounded_head() && !b.bounded_head(), "untuned: dense");
        (bounded_head_knob(&a).1)(1);
        assert!(scoped(Some(Arc::clone(&a)), bounded_head_on));
        assert!(!scoped(Some(Arc::clone(&b)), bounded_head_on));
        (bounded_head_knob(&a).1)(0);
        assert!(!scoped(Some(a), bounded_head_on), "the race can take it back");
    }
}
