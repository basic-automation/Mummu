//! Choosing the version at load, before reading weights.
//!
//! Every other leg of switching neurons off starts from a model
//! already in memory: [`super::skip`] narrows it, [`super::skip_cut`]
//! cuts it, [`super::skip_drop`] frees the tail of it. On a phone
//! that order is the failure — loading the whole model first and
//! shrinking it after is exactly the peak that does not fit. This
//! module decides first, from sizes alone: the removal order is a
//! small list beside the model ([`super::skip::Order`], tens of
//! kilobytes), the fixed bytes (embedding, attention, norms, the
//! KV reserve) and the expert bytes are read off the file header,
//! and the budget is the memory the load may use. No weight is
//! read to make the choice, and the plan's peak — resident bytes
//! plus one expert's staging buffer, the largest single read — is
//! held inside the budget at every stage, never at the whole
//! model's size unless the whole model is what was chosen.
//!
//! Two ways to choose, as the roadmap names them:
//!
//! - [`Mode::Largest`]: the largest version that fits — the
//!   smallest level whose peak stays in budget, headroom kept
//!   free. Level 0 when the whole model fits; refused by name,
//!   with the shortfall, when even the smallest runnable version
//!   (the highest level that empties no group — taking whole
//!   experts out of the router is [`super::skip_experts`]' leg)
//!   does not fit. A load that cannot fit is not started and
//!   then shrunk; it is not started.
//! - [`Mode::StartSmall`]: start at a higher level than the
//!   budget requires, so the first answer waits on fewer bytes
//!   read, then grow in the background ([`Plan::grow_background`])
//!   through stages down to the largest that fits. Each stage
//!   reads only the neurons between its level and the last —
//!   levels nest, so growing is reading the next slice of the
//!   prefix, never re-reading what is resident — and every
//!   stage's peak is inside the budget because the final one is
//!   and the earlier ones are smaller.
//!
//! What a level holds is estimated the way
//! [`super::skip_auto`] estimates what it frees:
//! [`super::skip::Order::saved`] times the expert bytes subject
//! to skipping. `subject` is those bytes — all of the expert
//! bytes where the down weight reorders with the rest, two
//! thirds of them where only gate and up can be left unread
//! ([`super::skip_drop::Parts::GateUp`]). The estimate decides
//! the level; the loader still measures what it actually read,
//! and [`super::skip_auto`] remains the hand that moves the
//! level afterwards if the estimate was wrong.
//!
//! Not wired yet: no loader call site asks for a plan (the
//! header-side sizes and the prefix-only read belong to
//! `onboard/weights.rs` and the pool, and the level still has
//! no loader call site at all — that open leg is
//! [`super::skip`]'s), and nothing here has run under a
//! phone-sized memory limit on a PC, which the roadmap asks
//! for before a phone. The plan and its peak bound are what
//! that test would hold the loader to.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use mummu_format::CurveSection;

use super::skip::{Group, Order};

/// The sizes a choice is made from, all known before any weight
/// is read: off the file header and the order beside the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sizes {
    /// Bytes no level changes: embedding, attention, norms, the
    /// KV reserve, the order itself.
    pub fixed: u64,
    /// Every expert's gate, up and down bytes at level 0.
    pub expert: u64,
    /// The part of `expert` a level can leave unread: all of it,
    /// or gate and up only where the down weight cannot reorder.
    pub subject: u64,
    /// The largest single read's buffer, held beside the resident
    /// weights while it lands: the peak counts it.
    pub staging: u64,
}

impl Sizes {
    /// Total bytes of fixed skeleton + all experts at level 0.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.fixed.saturating_add(self.expert)
    }

    /// Fraction of total bytes occupied by the fixed non-expert skeleton + routers.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn skeleton_fraction(&self) -> f64 {
        let total = self.total_bytes();
        if total == 0 { 0.0 } else { self.fixed as f64 / total as f64 }
    }
}

/// How the version is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// The largest version that fits the budget.
    Largest,
    /// Start at `start` (more neurons off than the budget
    /// requires, for a quick first answer) and grow in the
    /// background to the largest that fits. A `start` below
    /// what fits is just [`Mode::Largest`].
    StartSmall { start: f32 },
}

/// One stage of a load: read to `level`, holding `resident`
/// bytes when it lands, peaking at `peak` while it reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stage {
    pub level: f32,
    /// Expert bytes this stage reads: the first stage reads its
    /// whole prefix, later stages only the slice between levels.
    pub read: u64,
    pub resident: u64,
    pub peak: u64,
}

/// A chosen version and the stages that load it, decided before
/// any weight was read. Every stage's peak is inside `budget`
/// with `keep_free` still free.
#[derive(Debug, Clone)]
pub struct Plan {
    order: Arc<Order>,
    sizes: Sizes,
    budget: u64,
    keep_free: u64,
    stages: Vec<Stage>,
}

fn size(bytes: u64) -> String {
    if bytes >= 1 << 20 { format!("{} MiB", bytes >> 20) } else { format!("{bytes} bytes") }
}

/// The highest level that empties no group, in permille: past it
/// a group has nothing left to run and whole experts must leave
/// the router first. `None` when even level 0 empties one (an
/// order naming a group of width 0 is not a model).
fn ceiling(order: &Order) -> Option<u32> {
    let runnable = |permille: u32| (0..order.groups.len()).all(|g| !order.kept(g, permille as f32 / 1000.0).is_empty());
    if !runnable(0) {
        return None;
    }
    let (mut lo, mut hi) = (0u32, 1000u32);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if runnable(mid) { lo = mid } else { hi = mid - 1 }
    }
    Some(lo)
}

impl Plan {
    /// Bytes resident at `level`: fixed, plus the experts, minus
    /// what the level leaves unread.
    #[must_use]
    pub fn resident(&self, level: f32) -> u64 {
        let unread = (self.sizes.subject as f64 * (f64::from(self.order.saved(level)) + 1e-7)) as u64;
        self.sizes.fixed + self.sizes.expert - unread.min(self.sizes.expert)
    }

    /// The load's peak while reading to `level`: resident plus
    /// one staging buffer. This, not the resident size, is what
    /// the budget must hold — and it is never the whole model
    /// unless level 0 is the chosen version.
    #[must_use]
    pub fn peak(&self, level: f32) -> u64 {
        self.resident(level) + self.sizes.staging
    }

    /// The level the first answer runs at.
    #[must_use]
    pub fn first_level(&self) -> f32 {
        self.stages[0].level
    }

    /// The level the load settles at: the largest that fits.
    #[must_use]
    pub fn target_level(&self) -> f32 {
        self.stages[self.stages.len() - 1].level
    }

    #[must_use]
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    #[must_use]
    pub const fn sizes(&self) -> Sizes {
        self.sizes
    }

    #[must_use]
    pub const fn budget(&self) -> u64 {
        self.budget
    }

    #[must_use]
    pub const fn keep_free(&self) -> u64 {
        self.keep_free
    }

    #[must_use]
    pub const fn order(&self) -> &Arc<Order> {
        &self.order
    }

    /// The choice, said plainly: what loads first, what it grows
    /// to, and the peak held against the budget. Choosing a
    /// smaller version than the file holds is never silent.
    #[must_use]
    pub fn report(&self) -> String {
        let first = self.stages[0];
        let target = self.stages[self.stages.len() - 1];
        if self.stages.len() == 1 {
            format!(
                "[mummu] loading level {:.3} ({} resident, peak {} of {} budget, {} kept free)",
                target.level,
                size(target.resident),
                size(target.peak),
                size(self.budget),
                size(self.keep_free)
            )
        } else {
            format!(
                "[mummu] loading level {:.3} first ({} read) for a quick first answer, growing in the background to level {:.3} ({} resident, peak {} of {} budget, {} kept free)",
                first.level,
                size(first.read),
                target.level,
                size(target.resident),
                size(target.peak),
                size(self.budget),
                size(self.keep_free)
            )
        }
    }

    /// Grow from the first stage to the target in the background:
    /// `apply` is called with each later stage's level in order
    /// and reads that stage's slice (the neurons between the
    /// level it holds and the one it is given). The first stage
    /// is the caller's to load before answering; this never
    /// re-reads it. Stopping is cooperative between stages — a
    /// stage being read finishes, since half a slice is not a
    /// level anything can run at.
    pub fn grow_background<F>(&self, mut apply: F) -> Growing
    where
        F: FnMut(f32) -> Result<(), String> + Send + 'static,
    {
        let levels: Vec<f32> = self.stages[1..].iter().map(|s| s.level).collect();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            for level in levels {
                if flag.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                apply(level)?;
            }
            Ok(true)
        });
        Growing { stop, handle: Some(handle) }
    }
}

/// A background grow in flight. Dropping it does not stop the
/// thread; [`Growing::stop`] asks it to stop between stages and
/// [`Growing::join`] waits and reports whether the target was
/// reached.
pub struct Growing {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Result<bool, String>>>,
}

impl Growing {
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Wait for the grow: `Ok(true)` reached the target level,
    /// `Ok(false)` was stopped between stages and holds an
    /// earlier one.
    ///
    /// # Errors
    /// A stage's read failed, or the grow thread panicked.
    pub fn join(mut self) -> Result<bool, String> {
        let handle = self.handle.take().expect("joined once");
        handle.join().map_err(|_| "the background grow panicked".to_string())?
    }
}

/// Choose the version to load, before reading weights: the
/// largest whose peak fits `budget` with `keep_free` held back,
/// or that version grown to from a smaller start. Levels are
/// chosen in permille, the grain corrections are filed at.
///
/// # Errors
/// The order empties a group at level 0, `subject` exceeds the
/// expert bytes, or even the smallest runnable version's peak
/// does not fit — named with the shortfall, so the refusal is a
/// number and not a shrug. Nothing is loaded on an error.
pub fn choose(order: Arc<Order>, sizes: Sizes, budget: u64, keep_free: u64, mode: Mode) -> Result<Plan, String> {
    if sizes.subject > sizes.expert {
        return Err(format!("{} of expert bytes subject to skipping, of {} expert bytes in all", size(sizes.subject), size(sizes.expert)));
    }
    let Some(ceiling) = ceiling(&order) else {
        return Err("the removal order empties a group at level 0: not a model that can load at any level".to_string());
    };
    let plan = Plan { order, sizes, budget, keep_free, stages: Vec::new() };
    let fits = |permille: u32| plan.peak(permille as f32 / 1000.0) + keep_free <= budget;
    if !fits(ceiling) {
        let smallest = plan.peak(ceiling as f32 / 1000.0) + keep_free;
        return Err(format!(
            "the smallest runnable version (level {:.3}) peaks at {} with {} kept free, {} over the {} budget: not loading the whole model to shrink it after",
            ceiling as f32 / 1000.0,
            size(plan.peak(ceiling as f32 / 1000.0)),
            size(keep_free),
            size(smallest - budget),
            size(budget)
        ));
    }
    // The smallest level that fits: resident falls as the level
    // rises, so the fitting levels are a suffix and bisection
    // finds its start.
    let (mut lo, mut hi) = (0u32, ceiling);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if fits(mid) { hi = mid } else { lo = mid + 1 }
    }
    let target = lo;
    let start = match mode {
        Mode::Largest => target,
        Mode::StartSmall { start } => ((start.clamp(0.0, 1.0) * 1000.0).round() as u32).clamp(target, ceiling),
    };
    // Stages from the start down to the target, halving the gap
    // each time: the first answer waits on the smallest read,
    // and no stage reads a slice larger than the one before.
    let mut permilles = vec![start];
    while *permilles.last().expect("the start") > target {
        let last = *permilles.last().expect("the start");
        permilles.push(target + (last - target) / 2);
    }
    let mut stages = Vec::with_capacity(permilles.len());
    let mut read_so_far = 0u64;
    for &permille in &permilles {
        let level = permille as f32 / 1000.0;
        let expert_read = plan.resident(level) - sizes.fixed;
        stages.push(Stage { level, read: expert_read - read_so_far, resident: plan.resident(level), peak: plan.peak(level) });
        read_so_far = expert_read;
    }
    Ok(Plan { stages, ..plan })
}

/// [`choose`] against the memory free right now
/// ([`crate::auto::mem_available_bytes`]): the budget is what is
/// free, `keep_free` of it held back.
///
/// # Errors
/// As [`choose`], or the free memory cannot be read at all —
/// choosing blind is how the whole model gets loaded first.
pub fn choose_now(order: Arc<Order>, sizes: Sizes, keep_free: u64, mode: Mode) -> Result<Plan, String> {
    let free = crate::auto::mem_available_bytes().ok_or("the free memory cannot be read: not choosing a version blind")?;
    choose(order, sizes, free, keep_free, mode)
}

/// Build a [`skip::Order`] from a `.mummu` v2 [`CurveSection`] hierarchy
/// $\mathcal{H}$ (ordered from lowest `worst_miss` to highest).
///
/// # Errors
/// Returns an error if `curve.validate()` fails or the resulting order is invalid.
pub fn order_from_curve(curve: &CurveSection) -> Result<Arc<Order>, String> {
    curve.validate()?;
    let width = u32::try_from(curve.hierarchy.len())
        .map_err(|_| "curve hierarchy exceeds u32 expert count".to_string())?;
    let order = (0..width).collect();
    Ok(Arc::new(Order::new(vec![Group { width, order }])?))
}

/// Choose a load [`Plan`] directly from a `.mummu` v2 [`CurveSection`]
/// hierarchy $\mathcal{H}$ without reading any expert weight payload.
///
/// # Errors
/// Returns an error if `curve` is invalid or the smallest runnable version
/// exceeds `budget` with `keep_free` held back.
pub fn choose_from_curve(
    curve: &CurveSection,
    fixed_bytes: u64,
    staging_bytes: u64,
    budget: u64,
    keep_free: u64,
    mode: Mode,
) -> Result<Plan, String> {
    let order = order_from_curve(curve)?;
    let expert_bytes: u64 = curve.hierarchy.iter().map(|e| e.native_bytes).sum();
    let sizes = Sizes {
        fixed: fixed_bytes,
        expert: expert_bytes,
        subject: expert_bytes,
        staging: staging_bytes,
    };
    choose(order, sizes, budget, keep_free, mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboard::skip::Group;

    /// Two groups of 1000, every neuron named: saved(level) is
    /// the level itself, so the arithmetic is checkable by hand.
    fn order() -> Arc<Order> {
        let group = || Group { width: 1000, order: (0..1000).collect() };
        Arc::new(Order::new(vec![group(), group()]).expect("a checked order"))
    }

    /// 100 fixed, 1000 expert, all of it subject, 10 staging.
    fn sizes() -> Sizes {
        Sizes { fixed: 100, expert: 1000, subject: 1000, staging: 10 }
    }

    #[test]
    fn the_largest_that_fits_is_chosen_before_anything_is_read() {
        // Roomy: the whole model, level 0.
        let plan = choose(order(), sizes(), 2000, 100, Mode::Largest).expect("fits whole");
        assert_eq!(plan.target_level(), 0.0);
        assert_eq!(plan.stages().len(), 1);
        // 710 budget, 100 kept free: peak + 100 <= 710 means
        // resident <= 600, saved >= 0.5, level 0.500 exactly —
        // and the peak never touches the whole model's 1110.
        let plan = choose(order(), sizes(), 710, 100, Mode::Largest).expect("fits at half");
        assert_eq!(plan.target_level(), 0.5);
        assert_eq!(plan.stages()[0].resident, 600);
        assert_eq!(plan.stages()[0].peak, 610);
        assert!(plan.stages()[0].peak + 100 <= 710);
        assert_eq!(plan.stages()[0].read, 500, "only the kept prefix is read, never the whole 1000");
    }

    #[test]
    fn a_version_that_cannot_fit_is_refused_with_the_shortfall() {
        // The ceiling keeps one neuron a group: level 0.999,
        // resident 101, peak 111. A budget of 150 keeping 100
        // free is 61 short, and the refusal says so.
        let err = choose(order(), sizes(), 150, 100, Mode::Largest).expect_err("cannot fit");
        assert!(err.contains("61 bytes over"), "{err}");
        assert!(err.contains("not loading the whole model"), "{err}");
    }

    #[test]
    fn starting_small_reads_less_first_and_grows_by_slices() {
        let plan = choose(order(), sizes(), 710, 100, Mode::StartSmall { start: 0.9 }).expect("fits at half");
        assert_eq!(plan.first_level(), 0.9);
        assert_eq!(plan.target_level(), 0.5);
        let levels: Vec<f32> = plan.stages().iter().map(|s| s.level).collect();
        assert_eq!(levels, vec![0.9, 0.7, 0.6, 0.55, 0.525, 0.512, 0.506, 0.503, 0.501, 0.5]);
        // The first answer waits on 100 of the 500 expert bytes
        // the target holds; the slices sum to exactly those 500,
        // nothing read twice, nothing beyond the target read.
        assert_eq!(plan.stages()[0].read, 100);
        assert_eq!(plan.stages().iter().map(|s| s.read).sum::<u64>(), 500);
        for stage in plan.stages() {
            assert!(stage.peak + 100 <= 710, "every stage's peak in budget: {stage:?}");
        }
        // A start below what fits is just the largest that fits.
        let plan = choose(order(), sizes(), 710, 100, Mode::StartSmall { start: 0.2 }).expect("fits at half");
        assert_eq!(plan.stages().len(), 1);
        assert_eq!(plan.first_level(), 0.5);
    }

    #[test]
    fn growing_visits_the_stages_in_order_and_can_stop_between_them() {
        let plan = choose(order(), sizes(), 710, 100, Mode::StartSmall { start: 0.9 }).expect("fits at half");
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let reached = plan
            .grow_background(move |level| {
                sink.lock().expect("the sink").push(level);
                Ok(())
            })
            .join()
            .expect("the grow");
        assert!(reached);
        assert_eq!(*seen.lock().expect("the sink"), vec![0.7, 0.6, 0.55, 0.525, 0.512, 0.506, 0.503, 0.501, 0.5]);
        // Stopped while a stage is being read: that stage
        // finishes (half a slice is not a level), no later one
        // is applied, and the load holds the level it reached.
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let applied = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&applied);
        let growing = plan.grow_background(move |level| {
            sink.lock().expect("the sink").push(level);
            let _ = started_tx.send(());
            let _ = release_rx.recv();
            Ok(())
        });
        started_rx.recv().expect("the first grow stage started");
        growing.stop();
        release_tx.send(()).expect("release the stage");
        assert!(!growing.join().expect("the stopped grow"));
        assert_eq!(*applied.lock().expect("the sink"), vec![0.7]);
    }

    #[test]
    fn gate_and_up_only_subjects_two_thirds_of_the_experts() {
        // Down cannot reorder: subject 600 of 900 expert bytes.
        // Resident at level L is 100 + 900 - 600L; budget 710
        // keeping 100 free needs resident <= 600, so L >= 2/3.
        let sizes = Sizes { fixed: 100, expert: 900, subject: 600, staging: 10 };
        let plan = choose(order(), sizes, 710, 100, Mode::Largest).expect("fits at two thirds");
        assert_eq!(plan.target_level(), 0.667);
        assert!(plan.peak(plan.target_level()) + 100 <= 710);
        assert!(plan.peak(0.666) + 100 > 710, "one permille less does not fit");
        // Subject past the expert bytes is refused by name.
        let bad = Sizes { subject: 901, ..sizes };
        assert!(choose(order(), bad, 710, 100, Mode::Largest).is_err());
    }
}
