//! Which experts of the partly resident rows should be on the device, judged
//! by the last few dozen tokens instead of the last few thousand.
//!
//! [`super::placement::Usage`] plans how much of each row a device holds, and
//! needs steady counts for it. Who fills those places is another question:
//! consecutive tokens run many of the same experts, so counts that fade
//! quickly and small swaps every few tokens catch far more runs. An expert
//! moves only when its use pays for the move ([`need`]), at the prices of
//! this machine. Pure data, no device.
//!
//! The constants are of three models' recorded routes (Qwen4-35B,
//! Qwen3.6-35B, `OLMoE`), at swaps of 0.15 to 1.2 ms and runs at home of 49 to
//! 115 us: with the threshold following the prices, one set came within 4%
//! of the best of 54 rules picked in hindsight for each case.

/// What a count is worth one token later.
pub const FADE: f32 = 0.98;

/// Written tokens between two looks.
pub const EVERY: u64 = 2;

/// Most experts sent per look, all rows together.
pub const MOST: usize = 32;

/// Faded runs an arriving expert must have more than the one it replaces,
/// however cheap a swap is: two that run equally often must not trade places.
pub const LEAST: f64 = 3.0;

/// A prompt weighs at most as much as this many written tokens: its counts
/// are of another text than the answer, and there can be thousands of them.
pub const PROMPT_TOKENS: f32 = 64.0;

/// One expert taking another's slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    pub row: usize,
    pub out: u16,
    pub into: u16,
}

/// Faded runs an arriving expert must have more than the one it replaces,
/// where a swap takes `swap_s` and a run at home `miss_s` longer than one on
/// the device. The gain in faded runs is about what the next 1 / (1 -
/// [`FADE`]) tokens bring; an expert that moved stays for longer than that,
/// so half the swap's price is asked of them. `None`: a run at home costs
/// nothing more, and nothing moves.
#[must_use]
pub fn need(swap_s: f64, miss_s: f64) -> Option<f64> {
    (miss_s > 0.0 && swap_s >= 0.0).then(|| (swap_s / miss_s / 2.0).max(LEAST))
}

/// Faded runs of every expert.
#[derive(Debug, Clone, Default)]
pub struct Heat {
    rows: Vec<Vec<f32>>,
}

impl Heat {
    /// Fold in the runs `runs[row][expert]` of `tokens` tokens. More than a
    /// few looks' worth are a prompt's.
    pub fn add(&mut self, runs: &[Vec<u64>], tokens: u64) {
        if tokens == 0 {
            return;
        }
        let tokens = tokens as f32;
        let weigh = if tokens > 4.0 * EVERY as f32 { tokens.min(PROMPT_TOKENS) } else { tokens };
        let (fade, worth) = (FADE.powf(weigh), weigh / tokens);
        self.rows.resize_with(runs.len(), Vec::new);
        for (heat, runs) in self.rows.iter_mut().zip(runs) {
            heat.resize(runs.len(), 0.0);
            heat.iter_mut().zip(runs).for_each(|(h, &n)| *h = *h * fade + n as f32 * worth);
        }
    }

    /// The swaps that pay: per row who is on the device and what a swap has
    /// to gain there ([`need`]), `None` for a row that stays as it is. The
    /// largest gains first, at most [`MOST`].
    #[must_use]
    pub fn swaps(&self, rows: &[Option<(Vec<bool>, f64)>]) -> Vec<Swap> {
        let mut all: Vec<(f64, Swap)> = Vec::new();
        for (row, (heat, on)) in self.rows.iter().zip(rows).enumerate() {
            let Some((on, need)) = on else { continue };
            let heat = |e: usize| heat.get(e).copied().map_or(0.0, f64::from);
            let mut here: Vec<usize> = (0..on.len()).filter(|&e| on[e]).collect();
            let mut home: Vec<usize> = (0..on.len()).filter(|&e| !on[e] && heat(e) >= *need).collect();
            home.sort_by(|&a, &b| heat(b).total_cmp(&heat(a)).then(a.cmp(&b)));
            here.sort_by(|&a, &b| heat(a).total_cmp(&heat(b)).then(a.cmp(&b)));
            for (&out, &into) in here.iter().zip(&home) {
                let gain = heat(into) - heat(out);
                if gain < *need {
                    break;
                }
                if let (Ok(out), Ok(into)) = (u16::try_from(out), u16::try_from(into)) {
                    all.push((gain / need, Swap { row, out, into }));
                }
            }
        }
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(MOST);
        all.into_iter().map(|(_, s)| s).collect()
    }
}

/// What a swap was seen to take, seconds, from being started to being done.
#[derive(Debug, Clone, Copy, Default)]
pub struct Price {
    took: f64,
    swaps: f64,
    looks: u64,
}

impl Price {
    /// Is this look's sending to be waited for and timed? The first few, then
    /// one in 64: waiting is what a swap otherwise does not cost.
    pub fn due(&mut self) -> bool {
        self.looks += 1;
        self.looks <= 4 || self.looks.is_multiple_of(64)
    }

    /// `swaps` took `s` seconds in all.
    pub fn saw(&mut self, swaps: usize, s: f64) {
        self.took = self.took * 0.75 + s;
        self.swaps = self.swaps * 0.75 + swaps as f64;
    }

    /// Seconds a swap; `None`: none was timed.
    #[must_use]
    pub fn swap_s(&self) -> Option<f64> {
        (self.swaps > 0.0).then(|| self.took / self.swaps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn half(units: usize) -> Vec<bool> {
        (0..units).map(|e| e < units / 2).collect()
    }

    #[test]
    fn an_expert_moves_when_its_use_pays_for_the_swap() {
        let mut h = Heat::default();
        let ran = [vec![0u64, 0, 0, 2]];
        // Cheap swaps: a few runs are enough. Dear ones: it takes more.
        let (cheap, dear) = (need(0.1e-3, 77e-6).expect("dearer at home"), need(1.2e-3, 77e-6).expect("dearer at home"));
        assert!((cheap - LEAST).abs() < 1e-9 && dear > 7.0, "{cheap} {dear}");
        h.add(&ran, EVERY);
        assert!(h.swaps(&[Some((half(4), cheap))]).is_empty(), "two runs are no reason");
        h.add(&ran, EVERY);
        assert_eq!(h.swaps(&[Some((half(4), cheap))]), [Swap { row: 0, out: 0, into: 3 }]);
        assert!(h.swaps(&[Some((half(4), dear))]).is_empty(), "not at that price");
        (0..4).for_each(|_| h.add(&ran, EVERY));
        assert_eq!(h.swaps(&[Some((half(4), dear))]).len(), 1);
        assert_eq!(need(1e-3, 0.0), None, "a run at home is no dearer");
    }

    #[test]
    fn equal_use_moves_nothing_and_the_limit_holds() {
        let mut h = Heat::default();
        h.add(&[vec![9u64; 8], vec![9; 8]], EVERY);
        assert!(h.swaps(&[Some((half(8), 0.1)), None]).is_empty());
        let mut h = Heat::default();
        let busy: Vec<u64> = (0..256).map(|e| if e < 128 { 0 } else { e }).collect();
        h.add(&[busy.clone(), busy], EVERY);
        let s = h.swaps(&[Some((half(256), LEAST)), None]);
        assert_eq!(s.len(), MOST);
        assert!(s.iter().all(|s| s.row == 0), "a row that stays has no swaps");
        assert_eq!(s[0].into, 255, "the busiest first");
    }

    #[test]
    fn a_long_prompt_does_not_drown_the_answer() {
        let mut h = Heat::default();
        h.add(&[vec![6000, 6000, 0, 0]], 6000);
        for _ in 0..64 {
            h.add(&[vec![0, 0, 2, 2]], EVERY);
        }
        assert_eq!(h.swaps(&[Some((half(4), LEAST))]).len(), 2);
    }

    #[test]
    fn a_price_is_the_mean_of_what_was_timed() {
        let mut p = Price::default();
        assert_eq!(p.swap_s(), None);
        p.saw(4, 4e-3);
        assert!((p.swap_s().expect("timed") - 1e-3).abs() < 1e-12);
        (0..40).for_each(|_| p.saw(2, 1e-3));
        assert!((p.swap_s().expect("timed") - 0.5e-3).abs() < 1e-6, "it follows");
        assert_eq!((0..128).filter(|_| p.due()).count(), 6);
    }
}
