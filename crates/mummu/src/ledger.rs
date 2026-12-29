//! **One quality budget per model and machine.** Everything
//! [`crate::auto`] decides that can change a model's answers takes its loss
//! out of the same [`QUALITY_BUDGET`]: the level its weights run at, where
//! they run, the knobs, the captured step, speculation's lossy acceptance.
//! Each is judged against what the others leave ([`Ledger::left`]) and
//! enters what it was measured to lose ([`Ledger::debit`]), a tie's loss
//! too: ten ties of 0.5% are 5%.
//!
//! The order the races run in does not matter, nor when they do: a race in
//! idle time, or one repeated on a quiet machine, reads the entries as they
//! are when it judges. An entry stands for the choice in effect, so a
//! repeated race replaces its own. The losses are also saved with the
//! choices themselves, and a choice that no longer fits beside the others
//! is judged again before it is used.
//!
//! A measured gain is entered at zero, never below it: booked as a gain it
//! would let the other choices spend past the budget, and undoing it later
//! (a re-race, a setting turned off) would leave the total over.
//!
//! Every entry is a loss against Mummu's own exact path. The gap between
//! that path and llama.cpp on the same file is not an entry: it is measured
//! per model by `examples/xkl` and assumed parity within its sigma (see
//! [`crate::auto::QUALITY_BUDGET`]), so a model whose exact path is worse
//! than llama.cpp's spends budget nobody entered. That, and the forced
//! precision drop in [`LEVELS`], are the two losses still outside this
//! ledger (roadmap, 23 Dec 2026).

use crate::auto::QUALITY_BUDGET;
use std::collections::BTreeMap;

/// The level the weights of a file with several run at, below the best one
/// this machine can hold. The drop to that best level itself, when the
/// exact weights do not fit, is not entered here: the race's baseline is
/// the best level, so nothing measures exact against it. That forced loss
/// is still uncounted (roadmap, 23 Dec 2026); entering it wants a judge
/// run of the exact weights somewhere they do fit, e.g. a host copy.
pub const LEVELS: &str = "levels";
/// Where the weights of a model that does not fit the card run.
pub const PLACEMENT: &str = "placement";
/// Every knob of [`crate::auto::graph_knobs`], judged together.
pub const KNOBS: &str = "knobs";
/// The captured decode step.
pub const CAPTURED_STEP: &str = "captured-step";
/// The host's key/value cache in f16.
pub const KV_CACHE: &str = "kv-cache";
/// Lossy speculative acceptance.
pub const ACCEPTANCE: &str = "acceptance";

/// The entries of one set of weights on one device of this machine. Holds
/// no state of its own: every call reads the saved ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ledger {
    key: String,
}

/// A reader never sees half of another's change.
static ENTRIES: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl Ledger {
    /// The ledger of the weights `id` run on `device`. The host and an
    /// accelerator run other kernels under other choices: each has its own.
    #[must_use]
    pub fn of(id: &str, device: &burn::tensor::Device) -> Self {
        let device = format!("{device:?}").replace(|c: char| !c.is_ascii_alphanumeric(), "");
        Self { key: format!("quality-ledger-v1-{id}-{device}-{}", crate::persist::cpu_fingerprint()) }
    }

    /// Relative perplexity loss per choice in effect. Only losses stand
    /// here: a gain an older build entered below zero is read as none, so
    /// it stops crediting the other choices.
    #[must_use]
    pub fn entries(&self) -> BTreeMap<String, f64> {
        let saved: BTreeMap<String, f64> = crate::persist::read(&self.key).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
        saved.into_iter().filter(|(_, l)| *l > 0.0).collect()
    }

    /// What `choice` is entered at (0: not at all).
    #[must_use]
    pub fn entry(&self, choice: &str) -> f64 {
        self.entries().get(choice).copied().unwrap_or(0.0)
    }

    /// What `choice` may lose: the budget less every other entry. Ratios of
    /// perplexity multiply (each choice is measured against the ones before
    /// it), so the entries do too.
    #[must_use]
    pub fn left(&self, choice: &str) -> f64 {
        let others: f64 = self.entries().iter().filter(|(c, _)| *c != choice).map(|(_, l)| 1.0 + l).product();
        ((1.0 + QUALITY_BUDGET) / others - 1.0).max(0.0)
    }

    /// Does `choice` at `loss` fit beside the others?
    #[must_use]
    pub fn fits(&self, choice: &str, loss: f64) -> bool {
        fits(loss, self.left(choice))
    }

    /// Does the saved `choice`, let in at `loss` before, still fit?
    #[must_use]
    pub fn still_fits(&self, choice: &str, loss: f64) -> bool {
        still_fits(loss, self.left(choice))
    }

    /// `choice` is in effect and loses `loss` (0 or below: it is exact, not
    /// in use, or measured better than exact — a gain is entered at zero),
    /// instead of what it was entered at before.
    pub fn debit(&self, choice: &str, loss: f64) {
        let loss = if loss <= 0.0 { 0.0 } else { loss };
        let _one = ENTRIES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = self.entries();
        let mut now = before.clone();
        if loss == 0.0 {
            now.remove(choice);
        } else {
            now.insert(choice.to_string(), loss);
        }
        if now != before
            && let Ok(j) = serde_json::to_string(&now)
        {
            crate::persist::write(&self.key, &j);
        }
        if crate::auto::trace_on() {
            let all: f64 = now.values().map(|l| 1.0 + l).product();
            eprintln!("mummu::auto: ledger: {choice} loses {:.3}%, all choices {:.3}% of {:.0}%", loss * 100.0, (all - 1.0) * 100.0, QUALITY_BUDGET * 100.0);
        }
    }
}

/// Is `loss` inside `left`? No loss always is. The slack is for a number
/// that went through a file.
#[must_use]
pub(crate) fn fits(loss: f64, left: f64) -> bool {
    loss <= 0.0 || loss <= left + 1e-9
}

/// [`fits`] for a choice that was let in before. Each choice made after it
/// may have used the slack as well: a load must not find the first of them
/// over by that, and race again what is settled.
#[must_use]
pub(crate) fn still_fits(loss: f64, left: f64) -> bool {
    fits(loss, left + 1e-7)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the order they were made in, choices that were each let in
    /// stay in, also where the budget is spent to the last digit.
    #[test]
    fn what_was_let_in_stays_in() {
        let l = Ledger::of("ledger-order", &crate::backend::cpu_device());
        let all = [KNOBS, CAPTURED_STEP, KV_CACHE, ACCEPTANCE, LEVELS, PLACEMENT];
        for first in 0..all.len() {
            all.iter().for_each(|c| l.debit(c, 0.0));
            for i in 0..all.len() {
                let c = all[(first + i) % all.len()];
                let loss = l.left(c) + 0.9e-9;
                assert!(l.fits(c, loss));
                l.debit(c, loss);
            }
            for (c, loss) in l.entries() {
                assert!(l.still_fits(&c, loss), "{c} at {loss}, made {first}th");
            }
        }
        assert!(!l.still_fits(KNOBS, 0.0301), "the budget is as it was");
    }

    /// A gain gives the other choices nothing to spend: entered at zero,
    /// undoing it cannot leave the total past the budget. One an older
    /// build saved below zero is read the same way.
    #[test]
    fn a_gain_is_entered_at_zero() {
        let l = Ledger::of("ledger-gain", &crate::backend::cpu_device());
        l.debit(KNOBS, -0.01);
        assert!(l.entries().is_empty() && l.entry(KNOBS) == 0.0);
        assert!((l.left(CAPTURED_STEP) - QUALITY_BUDGET).abs() < 1e-12, "no credit beside a gain");
        // The others may spend the whole budget, and no more for the gain.
        l.debit(CAPTURED_STEP, QUALITY_BUDGET);
        assert!(!l.fits(ACCEPTANCE, 1e-4));
        // Undoing the gain afterwards changes nothing.
        l.debit(KNOBS, 0.0);
        let all: f64 = l.entries().values().map(|l| 1.0 + l).product();
        assert!(all <= 1.0 + QUALITY_BUDGET + 1e-12, "all choices {all}");
        // A gain saved below zero by an older build credits nothing either.
        crate::persist::write(&l.key, &format!("{{\"{KNOBS}\":-0.01,\"{CAPTURED_STEP}\":0.02}}"));
        assert_eq!(l.entries().len(), 1);
        assert!((1.02 * (1.0 + l.left(ACCEPTANCE)) - 1.03).abs() < 1e-12);
    }

    #[test]
    fn entries_share_one_budget_and_replace_themselves() {
        let l = Ledger::of("ledger-shared", &crate::backend::cpu_device());
        assert!((l.left(KNOBS) - QUALITY_BUDGET).abs() < 1e-12);
        l.debit(LEVELS, 0.02);
        // Each fits alone; not together.
        assert!(l.fits(LEVELS, 0.02) && !l.fits(KNOBS, 0.02));
        assert!((1.02 * (1.0 + l.left(KNOBS)) - 1.03).abs() < 1e-12);
        // The same choice again is not a second loss.
        l.debit(LEVELS, 0.01);
        assert!((1.01 * (1.0 + l.left(KNOBS)) - 1.03).abs() < 1e-12);
        l.debit(LEVELS, 0.0);
        assert!(l.entries().is_empty());
        // Spent: only what loses nothing still fits.
        l.debit(KNOBS, 0.03);
        assert!(l.fits(ACCEPTANCE, 0.0) && !l.fits(ACCEPTANCE, 1e-4));
        // Other weights have their own.
        assert!(Ledger::of("ledger-other", &crate::backend::cpu_device()).fits(ACCEPTANCE, 0.03));
    }
}
