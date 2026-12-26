//! How a decode step shares its work out, kept to what is fastest now.
//!
//! Auto picks threads and team ([`super::team`]) once per machine, and a
//! pick holds for the minutes it was made in. Afterwards another program may
//! take one of the cores: every kernel then waits for the thread on it, a
//! team worse than rayon calls, and a phone's cores differ besides. So the
//! steps themselves are the measurement. A few of them run another way, each
//! timed against the current way's steps around it, and a way that is faster
//! by a margin takes over. The same kernels run in all of them.
//!
//! Steps that verify a draft choose for themselves. They are two to nine rows
//! wide and take longer the wider they are, so each is measured in what a
//! step of its width usually takes.
//!
//! What trying costs is bounded: ways are tried once when a graph starts to
//! decode, again when its steps have become much slower than they were, and
//! otherwise only as far as [`SHARE`] of the time pays for.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// Steps the current way's time is the median of.
const WINDOW: usize = 9;
/// Of those, the last ones a try is held against.
const LATELY: usize = 5;
/// Timed steps of a way before it can take over, after one untimed step
/// (its threads wake, its kernels' own races start).
const TRIES: usize = 3;
/// Another way takes over at this part of the current one's time.
const FASTER: f64 = 0.93;
/// A way this many times as slow is not tried further this round.
const HOPELESS: f64 = 1.5;
/// Steps this many times as slow as when the ways were last compared: they
/// are compared anew.
const CHANGED: f64 = 1.3;
/// Share of the decoding time that trying slower ways may take.
const SHARE: f64 = 0.01;
/// The same while the steps do not run auto's pick, the fastest way on a
/// quiet machine: it is likely to be that again, and steps on few threads
/// do not show when the cores are back.
const SHARE_AWAY: f64 = 0.03;
/// The same where the steps have become slower: a machine that is never the
/// same for long would otherwise compare all the time.
const SHARE_CHANGED: f64 = 0.1;

/// Which way the next step runs, from the times of the last ones.
#[derive(Debug)]
struct Choice {
    ways: usize,
    now: usize,
    /// The last times of the current way, oldest first.
    recent: Vec<f64>,
    /// [`Self::usual`] when the ways were last compared.
    then: Option<f64>,
    /// The ways left to try this round, the one being tried last.
    left: Vec<usize>,
    /// Of the way being tried: its times over the current way's.
    ratios: Vec<f64>,
    warm: bool,
    /// Does the current way run next, between two tries?
    pause: bool,
    /// Seconds the last round lost, and decoded since.
    lost: f64,
    since: f64,
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

impl Choice {
    fn new(ways: usize) -> Self {
        Self {
            ways,
            now: 0,
            recent: Vec::new(),
            then: None,
            left: Vec::new(),
            ratios: Vec::new(),
            warm: false,
            pause: false,
            lost: 0.0,
            since: 0.0,
        }
    }

    /// The way the next step runs.
    fn next(&self) -> usize {
        if self.pause { self.now } else { self.left.last().copied().unwrap_or(self.now) }
    }

    /// The current way's time by its last steps, once there are enough.
    fn usual(&self) -> Option<f64> {
        (self.recent.len() > TRIES).then(|| median(&self.recent))
    }

    /// Its time just now, which is what a try is held against: the machine
    /// may have become faster or slower a few steps ago.
    fn lately(&self) -> f64 {
        median(&self.recent[self.recent.len().saturating_sub(LATELY)..])
    }

    /// Way `way` took `secs` for a step.
    fn took(&mut self, way: usize, secs: f64) {
        self.since += secs;
        if way == self.now {
            self.pause = false;
            self.recent.push(secs);
            if self.recent.len() > WINDOW {
                self.recent.remove(0);
            }
            if self.left.is_empty()
                && let Some(usual) = self.usual()
                && self.due(usual)
            {
                // The last of them runs first: auto's pick, which was the
                // fastest once, then few threads, the way out of the worst
                // that can have happened.
                self.left = (1..self.ways).chain([0]).filter(|w| *w != self.now).collect();
                self.then = Some(usual);
                (self.lost, self.since) = (0.0, 0.0);
            }
            return;
        }
        if self.recent.len() <= TRIES {
            return;
        }
        let usual = self.lately();
        self.lost += (secs - usual).max(0.0);
        // Turn by turn, so a disturbance does not fall on one of the two.
        self.pause = true;
        if !std::mem::replace(&mut self.warm, true) {
            return;
        }
        self.ratios.push(secs / usual);
        if self.ratios.len() < TRIES && secs < HOPELESS * usual {
            return;
        }
        if self.ratios.len() >= TRIES && median(&self.ratios) < FASTER {
            self.now = way;
            // Its own times from here on, starting with what was seen.
            self.recent = self.ratios.iter().map(|r| r * usual).collect();
            self.then = Some(median(&self.recent));
        }
        self.left.pop();
        self.ratios.clear();
        self.warm = false;
    }

    /// Is it time to compare the ways, at `usual` seconds a step?
    fn due(&self, usual: f64) -> bool {
        // A comparison that lost nothing still had its price in doubt.
        let price = self.lost.max(usual);
        let paid = self.since * if self.now == 0 { SHARE } else { SHARE_AWAY } >= price;
        // Much slower than before: something changed, and a wrong way can
        // cost more than a round does.
        let changed = self.then.is_none_or(|t| usual > CHANGED * t) && self.since * SHARE_CHANGED >= self.lost;
        paid || changed
    }
}

/// One way: the pool, and whether its threads stay in one region.
struct Way {
    pool: Arc<rayon::ThreadPool>,
    team: bool,
}

/// What a step of one width takes: the median of its first [`TRIES`] times
/// the current way.
#[derive(Debug, Default)]
struct Width {
    seen: Vec<f64>,
    usual: Option<f64>,
}

impl Width {
    fn learn(&mut self, secs: f64) {
        self.seen.push(secs);
        if self.seen.len() >= TRIES {
            self.usual = Some(median(&self.seen));
        }
    }
}

#[derive(Debug)]
struct State {
    choice: Choice,
    /// By rows.
    widths: std::collections::BTreeMap<usize, Width>,
}

impl State {
    fn new(ways: usize) -> Self {
        Self { choice: Choice::new(ways), widths: std::collections::BTreeMap::new() }
    }

    /// The way a step of `rows` rows runs. A width not known yet cannot tell
    /// two ways apart.
    fn next(&self, rows: usize) -> usize {
        let known = self.widths.get(&rows).is_some_and(|w| w.usual.is_some());
        if known { self.choice.next() } else { self.choice.now }
    }

    /// Such a step took `secs` on `way`.
    fn took(&mut self, rows: usize, way: usize, secs: f64) {
        let width = self.widths.entry(rows).or_default();
        match width.usual {
            Some(usual) => self.choice.took(way, secs / usual),
            None => width.learn(secs),
        }
    }
}

/// The ways one graph's decode steps can run, and the one they do.
pub struct Ways {
    ways: Vec<Way>,
    state: Mutex<State>,
}

impl std::fmt::Debug for Ways {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ways").field("state", &self.state).finish_non_exhaustive()
    }
}

impl Ways {
    /// The ways around auto's pick, `pool` with or without a `team`: the
    /// other of the two on the same threads, and a thread fewer on the same
    /// CPUs, which leaves the scheduler one to give away. Then rayon calls on
    /// an `other` pool, for a machine that has changed more than that, and
    /// teams of `few`: more threads than the cores they may use take several
    /// times as long, as every kernel waits for a thread that waits for a
    /// core. Android moves an app to two or three slow cores just so. The
    /// last way is tried first.
    #[must_use]
    pub fn around(pool: &Arc<rayon::ThreadPool>, team: bool, fewer: Option<Arc<rayon::ThreadPool>>, other: Option<Arc<rayon::ThreadPool>>, few: Vec<Arc<rayon::ThreadPool>>) -> Self {
        let mut ways = vec![Way { pool: Arc::clone(pool), team }];
        if pool.current_num_threads() > 1 {
            ways.push(Way { pool: Arc::clone(pool), team: !team });
        }
        if let Some(pool) = fewer {
            ways.push(Way { team: pool.current_num_threads() > 1, pool });
        }
        ways.extend(other.map(|pool| Way { team: false, pool }));
        ways.extend(few.into_iter().map(|pool| Way { team: true, pool }));
        let state = Mutex::new(State::new(ways.len()));
        Self { ways, state }
    }

    /// Runs `step(pool, team)`, `rows` rows wide, the way that is fastest now.
    pub fn run<R>(&self, rows: usize, step: impl FnOnce(&rayon::ThreadPool, bool) -> R) -> R {
        let state = || self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let way = state().next(rows);
        let start = Instant::now();
        let out = step(&self.ways[way].pool, self.ways[way].team);
        let secs = start.elapsed().as_secs_f64();
        let mut state = state();
        let before = state.choice.now;
        state.took(rows, way, secs);
        if state.choice.now != before && crate::auto::trace_on() {
            let w = &self.ways[state.choice.now];
            eprintln!(
                "auto: steps of {rows} rows move to {} threads{}: {:.1} ms a step",
                w.pool.current_num_threads(),
                if w.team { " as a team" } else { "" },
                secs * 1e3
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `steps` steps of the given cost; the seconds they took and the
    /// way at the end.
    fn play(c: &mut Choice, steps: usize, cost: impl Fn(usize, usize) -> f64) -> f64 {
        (0..steps)
            .map(|i| {
                let way = c.next();
                let secs = cost(i, way);
                c.took(way, secs);
                secs
            })
            .sum()
    }

    #[test]
    fn a_lost_core_moves_the_steps_and_its_return_moves_them_back() {
        let quiet = [0.050, 0.055, 0.060];
        let taken = [0.200, 0.120, 0.070];
        let mut c = Choice::new(3);
        play(&mut c, 200, |_, w| quiet[w]);
        assert_eq!(c.now, 0);
        play(&mut c, 40, |_, w| taken[w]);
        assert_eq!(c.now, 2, "within 40 steps");
        // Faster steps give no sign that another way is faster still: found
        // by the tries the time pays for.
        play(&mut c, 600, |_, w| quiet[w]);
        assert_eq!(c.now, 0);
    }

    /// All threads on two cores for a while, times as measured: 4 as a team,
    /// as calls, 3, 8 as calls, 2.
    #[test]
    fn a_model_squeezed_onto_two_cores_goes_to_two_threads_and_back() {
        let quiet = [0.018, 0.019, 0.020, 0.017, 0.031];
        let squeezed = [0.092, 0.080, 0.075, 0.110, 0.034];
        let mut c = Choice::new(5);
        play(&mut c, 400, |_, w| quiet[w]);
        assert_eq!(c.now, 0);
        let (mut secs, mut steps) = (0.0, 0);
        while c.now != 4 {
            secs += play(&mut c, 1, |_, w| squeezed[w]);
            steps += 1;
            assert!(steps < 100, "stays at {}", c.now);
        }
        assert!(secs < 1.2, "{secs} s");
        play(&mut c, 40, |_, w| squeezed[w]);
        assert_eq!(c.now, 4);
        let mut secs = 0.0;
        while c.now == 4 {
            secs += play(&mut c, 1, |_, w| quiet[w]);
            assert!(secs < 30.0, "stays on two threads");
        }
    }

    #[test]
    fn trying_ways_that_stay_slower_costs_about_a_hundredth() {
        let cost = [0.050, 0.070, 0.140];
        let mut c = Choice::new(3);
        // The first comparison is a one-off.
        let first = play(&mut c, 30, |_, w| cost[w]) - 30.0 * cost[0];
        assert!(first < 7.0 * cost[0], "{first}");
        let over = play(&mut c, 5000, |_, w| cost[w]) / (5000.0 * cost[0]) - 1.0;
        assert!(c.now == 0 && over < 0.015, "{over}");
    }

    #[test]
    fn a_restless_machine_is_not_compared_on_all_the_time() {
        let mut c = Choice::new(3);
        // Every 20 steps all ways double or halve their time.
        let level = |i: usize| if i / 20 % 2 == 0 { 0.050 } else { 0.100 };
        let took = play(&mut c, 4000, |i, w| level(i) * [1.0, 1.4, 1.45][w]);
        let least: f64 = (0..4000).map(level).sum();
        assert!(took < 1.12 * least, "{}", took / least);
    }

    #[test]
    fn a_hiccup_or_a_growing_cache_moves_nothing() {
        let mut c = Choice::new(3);
        play(&mut c, 3000, |i, w| {
            let grown = 0.050 * (1.0 + i as f64 / 1000.0);
            let hiccup = if i % 7 == 0 { 3.0 } else { 1.0 };
            grown * hiccup * [1.0, 1.02, 1.1][w]
        });
        assert_eq!(c.now, 0);
    }

    /// Drafts of every length in turn: how wide a step is moves nothing, a
    /// lost core does, as soon as with steps of one width.
    #[test]
    fn steps_of_changing_width_are_compared_width_by_width() {
        let widths = [3, 9, 2, 5, 9, 4];
        let mut s = State::new(3);
        let mut play = |steps: usize, cost: [f64; 3]| {
            for i in 0..steps {
                let rows = widths[(i * 7 + i / 5) % widths.len()];
                let way = s.next(rows);
                s.took(rows, way, cost[way] * (1.0 + 0.2 * rows as f64));
            }
            s.choice.now
        };
        assert_eq!(play(400, [0.020, 0.021, 0.024]), 0);
        assert_eq!(play(40, [0.080, 0.060, 0.026]), 2, "within 40 steps");
        assert_eq!(play(800, [0.020, 0.021, 0.024]), 0);
    }

    #[test]
    fn every_way_runs_the_step() {
        let pool = |n| Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
        let ways = Ways::around(&pool(3), true, Some(pool(2)), Some(pool(4)), vec![pool(5)]);
        let seen = Mutex::new(std::collections::BTreeSet::new());
        for i in 0..100 {
            let got = ways.run(1 + i % 3, |p, team| {
                seen.lock().unwrap().insert((p.current_num_threads(), team));
                std::thread::sleep(std::time::Duration::from_micros(200));
                i
            });
            assert_eq!(got, i);
        }
        assert_eq!(seen.into_inner().unwrap().into_iter().collect::<Vec<_>>(), [(2, true), (3, false), (3, true), (4, false), (5, true)]);
        assert_eq!(Ways::around(&pool(1), false, None, None, Vec::new()).ways.len(), 1);
    }
}
