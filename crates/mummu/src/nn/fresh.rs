//! Which experts of the partly resident rows should be on the device, judged
//! by the last few dozen tokens instead of the last few thousand.
//!
//! [`super::placement::Usage`] plans how much of each row a device holds, and
//! needs steady counts for it. Who fills those places is another question:
//! consecutive tokens run many of the same experts, so counts that fade
//! quickly ([`Rule::fade`]) and small swaps every few tokens catch far more
//! runs. How quickly, how often and how many at most differs by model and by
//! machine, so nothing here is fixed: the last written tokens are kept
//! ([`Routes`]), [`Routes::replay`] says what a rule would have done with
//! them, and [`best`] prices that. Pure data, no device; a pick made here is
//! a forecast, and is to be timed before it is kept.
//!
//! A swap takes two looks. The leaving expert is not served from the moment
//! its bytes are being written over, and the arriving one only from the next
//! look on, once its bytes are confirmed. The replay counts both as misses.

use std::collections::VecDeque;

/// How experts change places.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Rule {
    /// What a count is worth one token later.
    pub fade: f32,
    /// Written tokens between two looks.
    pub every: u32,
    /// Most experts sent per look, all rows together.
    pub most: u32,
}

/// An arriving expert must have been run this much more, in faded runs, than
/// the one it replaces: two that ran equally often must not trade places.
pub const GAIN: f32 = 1.5;

/// A prompt weighs at most as much as this many written tokens: its counts
/// are of another text than the answer, and there can be thousands of them.
pub const PROMPT_TOKENS: f32 = 64.0;

/// The rules a replay chooses from.
#[must_use]
pub fn rules() -> Vec<Rule> {
    let mut out = Vec::new();
    for fade in [0.92, 0.96, 0.98, 0.99] {
        for every in [2, 4, 16] {
            for most in [8, 32, 128] {
                out.push(Rule { fade, every, most });
            }
        }
    }
    out
}

/// One expert taking another's slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    pub row: usize,
    pub out: u16,
    pub into: u16,
}

/// Runs of some experts of one row: `(expert, runs)`.
pub type Ran = Vec<(u16, u16)>;

/// Faded runs of every expert.
#[derive(Debug, Clone, Default)]
pub struct Heat {
    rows: Vec<Vec<f32>>,
}

impl Heat {
    #[must_use]
    pub fn new(units: &[usize]) -> Self {
        Self { rows: units.iter().map(|n| vec![0.0; *n]).collect() }
    }

    /// Fold in `tokens` written ones, which ran `ran[row]`.
    pub fn wrote(&mut self, rule: &Rule, tokens: f32, ran: &[Ran]) {
        self.add(rule.fade.powf(tokens), 1.0, ran);
    }

    /// Fold in a prompt of `tokens`, at most [`PROMPT_TOKENS`] worth.
    pub fn read(&mut self, rule: &Rule, tokens: f32, ran: &[Ran]) {
        if tokens > 0.0 {
            let worth = tokens.min(PROMPT_TOKENS);
            self.add(rule.fade.powf(worth), worth / tokens, ran);
        }
    }

    fn add(&mut self, fade: f32, worth: f32, ran: &[Ran]) {
        for (heat, ran) in self.rows.iter_mut().zip(ran) {
            heat.iter_mut().for_each(|h| *h *= fade);
            for &(e, n) in ran {
                if let Some(h) = heat.get_mut(usize::from(e)) {
                    *h += f32::from(n) * worth;
                }
            }
        }
    }

    /// The swaps `rule` asks for, given who is on the device: the largest
    /// gains first, at most [`Rule::most`]. Rows that are whole or wholly at
    /// home have none.
    #[must_use]
    pub fn swaps(&self, rule: &Rule, on: &[Vec<bool>]) -> Vec<Swap> {
        let mut all: Vec<(f32, Swap)> = Vec::new();
        for (row, (heat, on)) in self.rows.iter().zip(on).enumerate() {
            let side = |here: bool| (0..heat.len()).filter(move |&e| on[e] == here);
            let mut here: Vec<usize> = side(true).collect();
            let mut home: Vec<usize> = side(false).filter(|&e| heat[e] >= GAIN).collect();
            if here.is_empty() || home.is_empty() {
                continue;
            }
            home.sort_by(|&a, &b| heat[b].total_cmp(&heat[a]).then(a.cmp(&b)));
            here.sort_by(|&a, &b| heat[a].total_cmp(&heat[b]).then(a.cmp(&b)));
            for (&out, &into) in here.iter().zip(&home) {
                let gain = heat[into] - heat[out];
                if gain < GAIN {
                    break;
                }
                all.push((gain, Swap { row, out: out as u16, into: into as u16 }));
            }
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(rule.most as usize);
        all.into_iter().map(|(_, s)| s).collect()
    }
}

/// What the last written tokens ran, oldest first.
#[derive(Debug, Clone, Default)]
pub struct Routes {
    steps: VecDeque<Vec<Ran>>,
}

/// Written tokens a replay looks back over.
pub const LOOK_BACK: usize = 1024;

/// What a rule came to over a replay, per token.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Came {
    /// Experts run at home.
    pub misses: f64,
    /// Partly resident rows with at least one of them.
    pub stops: f64,
    /// Experts sent.
    pub sent: f64,
    /// Looks that sent any.
    pub looks: f64,
}

/// What each of [`Came`]'s counts costs on this machine, in seconds.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Prices {
    pub miss: f64,
    pub stop: f64,
    pub sent: f64,
    pub look: f64,
}

impl Prices {
    #[must_use]
    pub fn of(&self, c: &Came) -> f64 {
        c.misses * self.miss + c.stops * self.stop + c.sent * self.sent + c.looks * self.look
    }
}

impl Routes {
    pub fn push(&mut self, ran: Vec<Ran>) {
        if self.steps.len() == LOOK_BACK {
            self.steps.pop_front();
        }
        self.steps.push_back(ran);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Run the kept tokens again from residents `on`: under `rule`, or with
    /// nobody moving (`None`). The first quarter only warms the counts up.
    #[must_use]
    pub fn replay(&self, rule: Option<&Rule>, on: &[Vec<bool>]) -> Came {
        let mut on = on.to_vec();
        let split: Vec<bool> = on.iter().map(|r| r.contains(&true) && r.contains(&false)).collect();
        let mut heat = Heat::new(&on.iter().map(Vec::len).collect::<Vec<_>>());
        let mut landing: Vec<Swap> = Vec::new();
        let (warm, mut c) = (self.steps.len() / 4, Came::default());
        for (t, ran) in self.steps.iter().enumerate() {
            let counted = t >= warm;
            for (l, ran) in ran.iter().enumerate().filter(|(l, _)| counted && split.get(*l) == Some(&true)) {
                let missed: u64 = ran.iter().filter(|(e, _)| !on[l].get(usize::from(*e)).copied().unwrap_or(false)).map(|(_, n)| u64::from(*n)).sum();
                c.misses += missed as f64;
                c.stops += f64::from(u8::from(missed > 0));
            }
            let Some(rule) = rule else { continue };
            heat.wrote(rule, 1.0, ran);
            if (t + 1) % rule.every.max(1) as usize == 0 {
                landing.drain(..).for_each(|s| on[s.row][usize::from(s.into)] = true);
                landing = heat.swaps(rule, &on);
                landing.iter().for_each(|s| on[s.row][usize::from(s.out)] = false);
                if counted {
                    c.sent += landing.len() as f64;
                    c.looks += f64::from(u8::from(!landing.is_empty()));
                }
            }
        }
        let n = (self.steps.len() - warm).max(1) as f64;
        Came { misses: c.misses / n, stops: c.stops / n, sent: c.sent / n, looks: c.looks / n }
    }
}

/// The rule of `rules` that would have been cheapest at `prices`, and what it
/// would have saved per token over nobody moving. `None`: none saves
/// anything, or fewer tokens are kept than a replay needs.
#[must_use]
pub fn best(routes: &Routes, on: &[Vec<bool>], prices: &Prices, rules: &[Rule]) -> Option<(Rule, f64)> {
    if routes.len() < LOOK_BACK / 4 {
        return None;
    }
    let still = prices.of(&routes.replay(None, on));
    rules
        .iter()
        .map(|r| (*r, still - prices.of(&routes.replay(Some(r), on))))
        .filter(|(_, saved)| *saved > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULE: Rule = Rule { fade: 0.92, every: 2, most: 8 };
    const PRICES: Prices = Prices { miss: 77e-6, stop: 0.4e-3, sent: 90e-6, look: 50e-6 };

    fn half(rows: usize, units: usize) -> Vec<Vec<bool>> {
        vec![(0..units).map(|e| e < units / 2).collect(); rows]
    }

    /// Topics of `len` tokens, each running its own two experts at home.
    fn topics(tokens: usize, len: usize) -> Routes {
        let mut r = Routes::default();
        for t in 0..tokens {
            let e = 8 + 2 * (t / len % 4) as u16;
            r.push(vec![vec![(e, 1), (e + 1, 1)]]);
        }
        r
    }

    #[test]
    fn a_repeated_expert_takes_an_idle_ones_place() {
        let mut h = Heat::new(&[4]);
        h.wrote(&RULE, 1.0, &[vec![(0, 1), (3, 1)]]);
        assert!(h.swaps(&RULE, &half(1, 4)).is_empty(), "one run is no reason");
        h.wrote(&RULE, 1.0, &[vec![(0, 1), (3, 1)]]);
        assert_eq!(h.swaps(&RULE, &half(1, 4)), [Swap { row: 0, out: 1, into: 3 }]);
    }

    #[test]
    fn whole_rows_and_rows_at_home_stay_and_the_limit_holds() {
        let ran = |e: std::ops::Range<u16>| e.map(|e| (e, 9)).collect::<Ran>();
        let mut h = Heat::new(&[8, 8, 8]);
        h.wrote(&RULE, 1.0, &[ran(0..8), ran(0..8), ran(4..8)]);
        let on = vec![vec![true; 8], vec![false; 8], half(1, 8).remove(0)];
        let s = h.swaps(&Rule { most: 3, ..RULE }, &on);
        assert_eq!(s.len(), 3);
        assert!(s.iter().all(|s| s.row == 2));
    }

    #[test]
    fn a_long_prompt_does_not_drown_the_answer() {
        let mut h = Heat::new(&[4]);
        h.read(&RULE, 6000.0, &[vec![(0, 6000), (1, 6000)]]);
        for _ in 0..64 {
            h.wrote(&RULE, 1.0, &[vec![(2, 1), (3, 1)]]);
        }
        assert_eq!(h.swaps(&RULE, &half(1, 4)).len(), 2);
    }

    #[test]
    fn an_arriving_expert_serves_from_the_next_look_on() {
        let mut r = Routes::default();
        (0..8).for_each(|_| r.push(vec![vec![(3, 1)]]));
        // Counted from the third token on. Sent after the second, served
        // after the fourth.
        let c = r.replay(Some(&RULE), &half(1, 4));
        assert!((c.misses - 2.0 / 6.0).abs() < 1e-9, "{c:?}");
        assert!((r.replay(None, &half(1, 4)).misses - 1.0).abs() < 1e-9);
    }

    #[test]
    fn long_topics_are_followed_and_noise_is_left_alone() {
        let on = half(1, 16);
        let (_, saved) = best(&topics(1024, 128), &on, &PRICES, &rules()).expect("worth following");
        assert!(saved > 0.4e-3, "{saved}");
        // Every expert runs as often as any other: nothing to gain.
        let mut even = Routes::default();
        (0..1024).for_each(|t| even.push(vec![vec![(2 * (t % 8), 1), (2 * (t % 8) + 1, 1)]]));
        assert_eq!(best(&even, &on, &PRICES, &rules()), None);
        assert_eq!(best(&topics(64, 32), &on, &PRICES, &rules()), None, "too few tokens");
    }
}
