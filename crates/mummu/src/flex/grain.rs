//! How many tasks a parallel product is cut into, raced per product shape.
//!
//! Long tasks let the hardware prefetcher settle on each stream, short ones
//! even out a late thread; which counts for more depends on the product, the
//! thread count and the machine. The cut never changes a bit of the result,
//! so the race runs on real work: the first products of a shape take the
//! arms in turn, and every later one takes the winner. That is over within a
//! few tokens, so nothing is kept between processes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};
use std::time::Instant;

/// Tasks per thread. The first is the incumbent.
const ARMS: [usize; 4] = [8, 2, 4, 16];
/// Timed products per arm; their median counts, so a few disturbed ones do
/// not.
const SAMPLES: usize = 25;

/// What makes two products alike.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Shape {
    /// Output values of one input row.
    pub out: usize,
    /// Bytes of weights.
    pub bytes: usize,
    /// Input rows; counts within a factor of two race together.
    pub rows: usize,
}

#[derive(Default)]
struct Race {
    /// The tasks per thread that won; 0 while the race runs.
    won: AtomicUsize,
    turn: AtomicUsize,
    times: Mutex<[Vec<f64>; ARMS.len()]>,
}

impl Race {
    /// The arm of the `n`-th product. The order shifts every round, so an
    /// arm does not always meet the same layer.
    fn arm(n: usize) -> usize {
        (n + n / ARMS.len()) % ARMS.len()
    }

    fn record(&self, arm: usize, secs: f64) {
        let mut times = self.times.lock().unwrap_or_else(PoisonError::into_inner);
        times[arm].push(secs);
        if self.won.load(Ordering::Relaxed) != 0 || times.iter().any(|t| t.len() < SAMPLES) {
            return;
        }
        let median = times.each_mut().map(|t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        let best = (0..ARMS.len()).min_by(|&a, &b| median[a].total_cmp(&median[b])).unwrap_or(0);
        let best = if crate::auto::take_faster(median[0] / median[best] - 1.0, None, 0.0) { best } else { 0 };
        self.won.store(ARMS[best], Ordering::Relaxed);
        *times = Default::default();
    }
}

/// The shape, the threads and whether a team is open.
type Key = (Shape, usize, bool);

/// Runs `product(tasks per thread)`.
pub fn raced<R>(mut shape: Shape, threads: usize, product: impl FnOnce(usize) -> R) -> R {
    static RACES: LazyLock<RwLock<HashMap<Key, Arc<Race>>>> = LazyLock::new(RwLock::default);
    let rows = shape.rows.max(1);
    shape.rows = rows.next_power_of_two();
    let key = (shape, threads, super::team::open());
    let known = RACES.read().unwrap_or_else(PoisonError::into_inner).get(&key).cloned();
    let race = known.unwrap_or_else(|| RACES.write().unwrap_or_else(PoisonError::into_inner).entry(key).or_default().clone());
    race_one(&race, rows, product)
}

fn race_one<R>(race: &Race, rows: usize, product: impl FnOnce(usize) -> R) -> R {
    let won = race.won.load(Ordering::Relaxed);
    if won != 0 {
        return product(won);
    }
    let arm = Race::arm(race.turn.fetch_add(1, Ordering::Relaxed));
    let start = Instant::now();
    let out = product(ARMS[arm]);
    #[allow(clippy::cast_precision_loss)]
    race.record(arm, start.elapsed().as_secs_f64() / rows as f64);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every arm gets its samples, and the race ends on the fastest one; one
    /// that is no faster than the incumbent does not replace it.
    #[test]
    fn the_fastest_cut_wins_and_a_tie_keeps_the_incumbent() {
        for (fast, want) in [(2, 4), (0, 8)] {
            let race = Race::default();
            for n in 0..ARMS.len() * SAMPLES {
                assert_eq!(race.won.load(Ordering::Relaxed), 0, "still racing at {n}");
                let arm = Race::arm(n);
                // Every fifth sample is disturbed.
                let noise = if n % 5 == 0 { 50.0 } else { 0.0 };
                race.record(arm, if arm == fast { 0.9 } else { 1.0 } + noise);
            }
            assert_eq!(race.won.load(Ordering::Relaxed), want);
            assert_eq!(race_one(&race, 1, |tasks| tasks), want);
        }
    }

    #[test]
    fn a_real_race_ends() {
        let shape = Shape { out: 48, bytes: 7, rows: 3 };
        let seen: Vec<usize> = (0..ARMS.len() * SAMPLES + 9).map(|_| raced(shape, 3, |tasks| tasks)).collect();
        assert!(ARMS.iter().all(|a| seen.contains(a)));
        assert!(seen[seen.len() - 9..].windows(2).all(|w| w[0] == w[1]));
    }
}
