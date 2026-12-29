//! Adjusting the level to the memory by itself.
//!
//! [`super::skip_switch::Level`] can move between tokens and
//! [`super::skip_drop::Droppable`] can free the switched-off tail and
//! read it back; this module is the hand on the dial: while it is
//! turned on, a caller ticks it with the memory free and it turns
//! more neurons off when memory is short and back on when there is
//! room. The roadmap's rules for it are the design:
//!
//! - **Off unless turned on.** A fresh [`AutoLevel`] does nothing;
//!   [`AutoLevel::enable`] is the turning on, and it says so.
//! - **No quality limit.** Memory alone decides. The only ceiling is
//!   the highest level the router can run — a level that empties a
//!   group needs [`super::skip_experts`]' leg first — and reaching
//!   that ceiling while still short is reported, not refused and
//!   not hidden. It never goes below the level the user chose
//!   (`base`): room coming back restores the user's level, it does
//!   not improve on it unasked.
//! - **Never silently.** Every change is printed as it happens and
//!   kept in [`AutoLevel::history`], with the new level's scores
//!   beside it — ARC and MMLU where they have been measured for that
//!   level, "not measured" where they have not. Scores are never
//!   interpolated from a neighbouring level: a level nobody asked
//!   questions at is reported as exactly that. Being short at the
//!   ceiling, and being unable to read the free memory at all, are
//!   each said once rather than repeated every tick.
//!
//! Raising is immediate and sized to the shortfall — memory short
//! is the urgent direction. Lowering is deliberately slower: the
//! surplus must hold for a while and each step down must still
//! leave the headroom standing after the neurons it restores are
//! back, so a machine hovering at the line does not thrash between
//! levels (and between dropping tails and reading them back).
//!
//! What a level frees is estimated from [`super::skip::Order::saved`]
//! — the part of the neurons off — times the expert bytes the
//! caller says are subject to skipping. That is an estimate: the
//! drop itself measures what it freed, and the next tick sees the
//! result in the free memory either way. Switching alone frees
//! nothing ([`super::skip_switch::Switching`] holds the original
//! whole), so the raise hook is where `Droppable::drop_tail` goes
//! and the lower hook where `restore_background` goes; without
//! hooks this moves the level and the work, not the memory.
//!
//! Not wired yet: no loader or placement call site ticks this
//! (`onboard/place.rs` owns where experts live and is where the
//! free-memory signal belongs), and no scores table is populated —
//! the question check that would measure a level is its own open
//! roadmap item, so until it lands every change honestly reports
//! "not measured" unless a caller supplies measured scores.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::skip::Order;
use super::skip_switch::Level;

/// A level's measured scores: right answers of questions asked, per
/// set, where measured. `None` is "not measured", never a guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Scores {
    pub arc_easy: Option<(u32, u32)>,
    pub arc_hard: Option<(u32, u32)>,
    pub mmlu: Option<(u32, u32)>,
}

impl Scores {
    #[must_use]
    pub fn measured(&self) -> bool {
        self.arc_easy.is_some() || self.arc_hard.is_some() || self.mmlu.is_some()
    }
}

impl std::fmt::Display for Scores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.measured() {
            return write!(f, "not measured");
        }
        let mut first = true;
        for (name, score) in [("ARC easy", self.arc_easy), ("ARC hard", self.arc_hard), ("MMLU", self.mmlu)] {
            if let Some((right, asked)) = score {
                if !first {
                    write!(f, ", ")?;
                }
                first = false;
                // The standard error of the share, in points: a score
                // without it invites reading noise as a difference.
                let p = f64::from(right) / f64::from(asked.max(1));
                let se = 100.0 * (p * (1.0 - p) / f64::from(asked.max(1))).sqrt();
                write!(f, "{name} {right}/{asked} (±{se:.1})")?;
            }
        }
        Ok(())
    }
}

/// One automatic change of level, as reported when it happened.
#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub from: f32,
    pub to: f32,
    /// Memory free when the change was decided.
    pub free_bytes: u64,
    /// The headroom the controller keeps free.
    pub keep_free: u64,
    /// Still short of that headroom at the highest runnable level.
    pub still_short: bool,
    /// The new level's scores, or not measured.
    pub scores: Scores,
}

fn size(bytes: u64) -> String {
    if bytes >= 1 << 20 { format!("{} MiB", bytes >> 20) } else { format!("{bytes} bytes") }
}

impl std::fmt::Display for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let why = if self.to > self.from { "memory short" } else { "room again" };
        write!(f, "[mummu] neurons off: level {:.2} -> {:.2} ({why}: {} free, keeping {} free", self.from, self.to, size(self.free_bytes), size(self.keep_free))?;
        if self.still_short {
            write!(f, "; still short at the highest level the router can run")?;
        }
        write!(f, "); scores at level {:.2}: {}", self.to, self.scores)
    }
}

type Hook = Arc<dyn Fn(f32) + Send + Sync>;

/// The automatic hand on the level dial. See the module note.
pub struct AutoLevel {
    level: Level,
    order: Arc<Order>,
    /// The level the user chose: automatic changes never go below it.
    base: f32,
    /// The user's own ceiling, if any; the runnable ceiling applies
    /// under it regardless. No quality limit means this defaults to
    /// the top.
    max: f32,
    /// Expert bytes subject to skipping, for sizing a raise.
    expert_bytes: u64,
    /// Headroom to keep free.
    keep_free: u64,
    /// Smallest move worth making, and the step back down.
    step: f32,
    /// Surplus beyond `keep_free` before room counts as room.
    hysteresis: u64,
    /// How long a surplus must hold before neurons come back.
    restore_after: Duration,
    /// Measured scores by level, as supplied; never interpolated.
    scores: Vec<(f32, Scores)>,
    on_raise: Option<Hook>,
    on_lower: Option<Hook>,
    enabled: bool,
    history: Vec<Change>,
    surplus_since: Option<Instant>,
    last_change: Option<Instant>,
    short_said: bool,
    unknown_said: bool,
}

impl AutoLevel {
    /// A controller for `level`, off until [`Self::enable`]. `base`
    /// is the level the user chose (automatic moves stay at or above
    /// it), `expert_bytes` the bytes skipping can free at most, and
    /// `keep_free` the headroom to hold.
    #[must_use]
    pub fn new(level: Level, order: Arc<Order>, base: f32, expert_bytes: u64, keep_free: u64) -> Self {
        Self {
            level,
            order,
            base: base.clamp(0.0, 1.0),
            max: 1.0,
            expert_bytes,
            keep_free,
            step: 0.05,
            hysteresis: keep_free / 4,
            restore_after: Duration::from_secs(30),
            scores: Vec::new(),
            on_raise: None,
            on_lower: None,
            enabled: false,
            history: Vec::new(),
            surplus_since: None,
            last_change: None,
            short_said: false,
            unknown_said: false,
        }
    }

    /// The user's own ceiling on the level. The default is the top:
    /// no quality limit.
    #[must_use]
    pub fn with_max(mut self, max: f32) -> Self {
        self.max = max.clamp(self.base, 1.0);
        self
    }

    /// Measured scores by level, for the report beside each change.
    #[must_use]
    pub fn with_scores(mut self, scores: Vec<(f32, Scores)>) -> Self {
        self.scores = scores;
        self
    }

    /// Where dropping and restoring go: `on_raise` runs after the
    /// level rises (drop the tails), `on_lower` before it falls
    /// (start reading them back in the background; a snapshot past
    /// the prefix waits for that read, as `Droppable` already does).
    #[must_use]
    pub fn with_hooks(mut self, on_raise: Hook, on_lower: Hook) -> Self {
        self.on_raise = Some(on_raise);
        self.on_lower = Some(on_lower);
        self
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Every automatic change made, in order.
    #[must_use]
    pub fn history(&self) -> &[Change] {
        &self.history
    }

    /// Turn it on, saying so with the level and its scores.
    pub fn enable(&mut self) {
        if !self.enabled {
            self.enabled = true;
            eprintln!("[mummu] neuron level adjusts to memory by itself: on (level {:.2}, keeping {} free); scores at level {:.2}: {}", self.level.get(), size(self.keep_free), self.level.get(), self.scores_at(self.level.get()));
        }
    }

    /// Turn it off, saying so. The level stays where it stands.
    pub fn disable(&mut self) {
        if self.enabled {
            self.enabled = false;
            self.surplus_since = None;
            eprintln!("[mummu] neuron level adjusts to memory by itself: off (level stays {:.2})", self.level.get());
        }
    }

    fn scores_at(&self, level: f32) -> Scores {
        // The measured level nearest this one, within a point; a
        // level further than that from any measurement is unmeasured.
        self.scores.iter().filter(|(at, _)| (at - level).abs() <= 0.01).min_by(|a, b| (a.0 - level).abs().total_cmp(&(b.0 - level).abs())).map_or_else(Scores::default, |(_, s)| *s)
    }

    /// Bytes a level frees, estimated: the part of the neurons off
    /// times the expert bytes subject to skipping.
    fn freed(&self, level: f32) -> u64 {
        (self.expert_bytes as f64 * f64::from(self.order.saved(level))) as u64
    }

    /// The highest level the router can run under the user's
    /// ceiling: no group emptied. `None` when even `base` empties
    /// one, which is the router leg's to fix, not this dial's.
    fn ceiling(&self) -> Option<f32> {
        let runnable = |level: f32| (0..self.order.groups.len()).all(|g| !self.order.kept(g, level).is_empty());
        if !runnable(self.base) {
            return None;
        }
        if runnable(self.max) {
            return Some(self.max);
        }
        let (mut lo, mut hi) = (self.base, self.max);
        for _ in 0..40 {
            let mid = (lo + hi) / 2.0;
            if runnable(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    }

    fn apply(&mut self, to: f32, free: u64, still_short: bool, now: Instant) -> Option<Change> {
        let from = self.level.get();
        if (to - from).abs() < f32::EPSILON {
            return None;
        }
        if to < from {
            if let Some(hook) = &self.on_lower {
                hook(to);
            }
        }
        // The ceiling already keeps every group non-empty; a refusal
        // here means the order changed under us, and standing still
        // loudly beats running a level nobody chose.
        if let Err(e) = self.level.set_checked(&self.order, to) {
            eprintln!("[mummu] neuron level not adjusted to {to:.2}: {e}");
            return None;
        }
        if to > from {
            if let Some(hook) = &self.on_raise {
                hook(to);
            }
        }
        let change = Change { from, to, free_bytes: free, keep_free: self.keep_free, still_short, scores: self.scores_at(to) };
        eprintln!("{change}");
        self.history.push(change.clone());
        self.last_change = Some(now);
        self.surplus_since = None;
        Some(change)
    }

    /// One look at the memory. `free` is the bytes free now (`None`
    /// where the system will not say); `now` is the caller's clock,
    /// so the sustained-surplus rule is testable. Returns the change
    /// made, if any — it has already been reported either way.
    pub fn tick(&mut self, free: Option<u64>, now: Instant) -> Option<Change> {
        if !self.enabled {
            return None;
        }
        if self.expert_bytes == 0 {
            if !self.short_said {
                self.short_said = true;
                eprintln!("[mummu] neuron level cannot adjust to memory: no expert bytes are subject to skipping; level stays {:.2}", self.level.get());
            }
            return None;
        }
        let Some(free) = free else {
            if !self.unknown_said {
                self.unknown_said = true;
                eprintln!("[mummu] neuron level cannot adjust to memory: free memory unreadable on this system; level stays {:.2}", self.level.get());
            }
            return None;
        };
        let current = self.level.get();
        if free < self.keep_free {
            self.surplus_since = None;
            let deficit = self.keep_free - free;
            let Some(ceiling) = self.ceiling() else {
                if !self.short_said {
                    self.short_said = true;
                    eprintln!("[mummu] memory short ({} free, keeping {} free) but the level {:.2} already empties a group; taking whole experts out of the router is a separate leg", size(free), size(self.keep_free), current);
                }
                return None;
            };
            if current >= ceiling {
                if !self.short_said {
                    self.short_said = true;
                    eprintln!("[mummu] memory short ({} free, keeping {} free) at the highest neuron level the router can run ({:.2}); scores at level {:.2}: {}", size(free), size(self.keep_free), current, current, self.scores_at(current));
                }
                return None;
            }
            // The smallest level freeing the shortfall, at least one
            // step up, never past the ceiling. No quality limit: if
            // the ceiling cannot free enough, go there and say so.
            let want = self.freed(current).saturating_add(deficit);
            let (mut lo, mut hi) = (current, ceiling);
            for _ in 0..40 {
                let mid = (lo + hi) / 2.0;
                if self.freed(mid) >= want {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let to = hi.max((current + self.step).min(ceiling));
            let still_short = free.saturating_add(self.freed(to).saturating_sub(self.freed(current))) < self.keep_free;
            self.short_said = still_short;
            return self.apply(to, free, still_short, now);
        }
        self.short_said = false;
        // Room again: only a held surplus, only a step at a time,
        // only while the headroom still stands after the restore,
        // and never below the user's level.
        if current <= self.base || free <= self.keep_free.saturating_add(self.hysteresis) {
            self.surplus_since = None;
            return None;
        }
        let since = *self.surplus_since.get_or_insert(now);
        if now.duration_since(since) < self.restore_after {
            return None;
        }
        if self.last_change.is_some_and(|at| now.duration_since(at) < self.restore_after) {
            return None;
        }
        let to = (current - self.step).max(self.base);
        let back = self.freed(current).saturating_sub(self.freed(to));
        if free.saturating_sub(back) <= self.keep_free {
            return None;
        }
        self.apply(to, free, false, now)
    }

    /// [`Self::tick`] on the system's own reading and clock.
    pub fn tick_now(&mut self) -> Option<Change> {
        self.tick(crate::auto::mem_available_bytes(), Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::super::skip::Group;
    use super::*;

    fn order() -> Arc<Order> {
        // Two groups of 100, every neuron named: saved(level) is the
        // level itself, so the arithmetic is checkable by eye.
        let group = || Group { width: 100, order: (0..100).collect() };
        Arc::new(Order::new(vec![group(), group()]).expect("order"))
    }

    fn controller(base: f32) -> (Level, AutoLevel) {
        let level = Level::new(base);
        // 1,000,000 expert bytes, 200,000 to keep free.
        let auto = AutoLevel::new(level.clone(), order(), base, 1_000_000, 200_000);
        (level, auto)
    }

    #[test]
    fn off_until_turned_on_and_every_change_is_reported() {
        let (level, mut auto) = controller(0.0);
        let now = Instant::now();
        assert!(auto.tick(Some(0), now).is_none(), "off means off, however short memory is");
        assert_eq!(level.get(), 0.0);
        auto.enable();
        // 100,000 free of 200,000 kept: free another 100,000, a
        // tenth of the expert bytes, so the level goes to about 0.10.
        let change = auto.tick(Some(100_000), now).expect("a raise");
        assert!((0.09..=0.11).contains(&change.to), "level {}", change.to);
        assert_eq!(level.get(), change.to);
        assert!(!change.still_short);
        assert_eq!(auto.history().len(), 1);
        let said = change.to_string();
        assert!(said.contains("memory short") && said.contains("not measured"), "{said}");
        // Headroom restored: no further move.
        assert!(auto.tick(Some(200_000), now).is_none());
    }

    #[test]
    fn no_quality_limit_only_the_runnable_ceiling() {
        let level = Level::new(0.0);
        // Keeping 2,000,000 free of 1,000,000 expert bytes: short by
        // more than skipping can ever free.
        let mut auto = AutoLevel::new(level.clone(), order(), 0.0, 1_000_000, 2_000_000);
        auto.enable();
        // Short by more than every expert byte: go to the highest
        // level that empties no group (99 of 100 off) and say it is
        // still short, rather than refusing on quality.
        let change = auto.tick(Some(0), Instant::now()).expect("a raise to the ceiling");
        assert!(change.to > 0.99, "level {}", change.to);
        assert!(change.still_short);
        assert!(change.to_string().contains("still short"));
        assert_eq!(order().kept(0, level.get()).len(), 1, "one neuron stays: the router leg owns emptying");
        // Still short next tick: no new change, and not said again.
        assert!(auto.tick(Some(0), Instant::now()).is_none());
        assert_eq!(auto.history().len(), 1);
    }

    #[test]
    fn room_brings_neurons_back_slowly_and_never_below_the_users_level() {
        let (level, mut auto) = controller(0.10);
        auto.enable();
        let t0 = Instant::now();
        auto.tick(Some(0), t0).expect("raise under pressure");
        let raised = level.get();
        assert!(raised > 0.10);
        // A surplus must hold before anything comes back: the clock
        // starts at the first roomy tick.
        let mut at = t0 + Duration::from_secs(31);
        assert!(auto.tick(Some(10_000_000), at).is_none());
        at += Duration::from_secs(31);
        let down = auto.tick(Some(10_000_000), at).expect("a step back down");
        assert!(down.to < raised && down.to >= 0.10);
        assert!(down.to_string().contains("room again"));
        // Keep the room coming: it settles at the user's level.
        for _ in 0..40 {
            at += Duration::from_secs(31);
            auto.tick(Some(10_000_000), at);
            at += Duration::from_secs(31);
            auto.tick(Some(10_000_000), at);
        }
        assert_eq!(level.get(), 0.10, "back to the user's level, not below it");
    }

    #[test]
    fn hovering_at_the_line_does_not_thrash() {
        let (level, mut auto) = controller(0.0);
        auto.enable();
        let t0 = Instant::now();
        auto.tick(Some(100_000), t0).expect("raise");
        let raised = level.get();
        // Just over the headroom, held for ages: inside the
        // hysteresis band, so nothing comes back and nothing flips.
        for s in [31, 62, 93, 124] {
            assert!(auto.tick(Some(210_000), t0 + Duration::from_secs(s)).is_none());
        }
        assert_eq!(level.get(), raised);
        assert_eq!(auto.history().len(), 1);
    }

    #[test]
    fn unreadable_memory_moves_nothing_and_is_said_once() {
        let (level, mut auto) = controller(0.0);
        auto.enable();
        assert!(auto.tick(None, Instant::now()).is_none());
        assert!(auto.unknown_said);
        assert!(auto.tick(None, Instant::now()).is_none());
        assert_eq!(level.get(), 0.0);
        assert!(auto.history().is_empty());
    }

    #[test]
    fn measured_scores_ride_the_report_unmeasured_ones_say_so() {
        let scores = Scores { arc_easy: Some((196, 300)), arc_hard: Some((137, 300)), mmlu: Some((98, 290)) };
        let (_level, mut auto) = controller(0.0);
        auto = auto.with_scores(vec![(0.10, scores)]);
        auto.enable();
        let change = auto.tick(Some(100_000), Instant::now()).expect("raise to the measured level");
        assert_eq!(change.scores, scores);
        let said = change.to_string();
        assert!(said.contains("ARC easy 196/300") && said.contains("MMLU 98/290"), "{said}");
        // A level far from any measurement does not borrow its scores.
        assert_eq!(auto.scores_at(0.50), Scores::default());
        assert_eq!(Scores::default().to_string(), "not measured");
    }

    #[test]
    fn hooks_drop_on_the_way_up_and_restore_on_the_way_down() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let (up, down) = (calls.clone(), calls.clone());
        let (_level, mut auto) = controller(0.0);
        auto = auto.with_hooks(
            Arc::new(move |to| up.lock().expect("calls").push(("drop", to))),
            Arc::new(move |to| down.lock().expect("calls").push(("restore", to))),
        );
        auto.enable();
        let t0 = Instant::now();
        auto.tick(Some(100_000), t0).expect("raise");
        auto.tick(Some(10_000_000), t0 + Duration::from_secs(1));
        auto.tick(Some(10_000_000), t0 + Duration::from_secs(32)).expect("step down");
        let calls = calls.lock().expect("calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "drop");
        assert_eq!(calls[1].0, "restore");
        assert!(calls[1].1 < calls[0].1);
    }
}
