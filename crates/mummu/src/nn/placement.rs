//! **One placement plan for every model**: which weights a device holds.
//!
//! Every weight's home is the host (the mapped file, or a copy that can
//! rebuild it); device memory only caches it. So any unit can run on the
//! host at any time, and taking one off a device needs neither an upload
//! nor an allocation.
//!
//! What can be on a device:
//! - a pool **row** ([`Row`]): the experts of one layer, whole or in part;
//! - the **trunk** ([`Span`]): everything that is not a pool row (mixers,
//!   norms, converted dense FFNs, the head), as one contiguous run of
//!   layers, so a split model crosses devices at most twice a token.
//!
//! This module is pure: [`decide`] turns sizes, measured costs, measured
//! use and measured room into candidate [`Plan`]s, [`swaps`] and [`shed`]
//! follow the traffic and the memory, and [`apply`] drives a [`Devices`] in
//! the only safe order (releases first, then one checked upload at a time).
//! The real devices are [`crate::onboard::place`]'s; the tests use fakes.
//!
//! No layer order, layer count or memory share is fixed here: when
//! everything fits the plan is [`Arm::All`] with nothing measured, otherwise
//! the candidates differ in how many rows are whole and `auto` races them.

/// One pool row as the planner sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Device bytes of one expert.
    pub unit_bytes: u64,
    pub units: usize,
    /// Experts run per token.
    pub k: usize,
    /// Rows of one class (same shape and block kinds) share one [`Rates`].
    pub class: usize,
    /// Measured runs per token of each expert; `None`: never counted, which
    /// is *unknown*, not cold.
    pub uses: Option<Vec<f64>>,
}

impl Row {
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.unit_bytes * self.units as u64
    }

    /// Expected runs of `e` per token: measured, else every expert alike.
    #[must_use]
    pub fn p(&self, e: usize) -> f64 {
        match &self.uses {
            Some(u) => u.get(e).copied().unwrap_or(0.0),
            None => self.k as f64 / self.units.max(1) as f64,
        }
    }
}

/// Seconds a row of one class costs per token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    /// Every expert resident (nothing crosses).
    pub full_s: f64,
    /// None resident: the host's work and both crossings.
    pub host_s: f64,
    /// A partly resident row: `a + b·hits + c·misses`.
    pub mixed: [f64; 3],
}

impl Rates {
    /// Seconds of `row` with `hits` of its experts' runs on the device.
    #[must_use]
    pub fn partial_s(&self, row: &Row, hits: f64) -> f64 {
        let k = row.k as f64;
        let [a, b, c] = self.mixed;
        a + b * hits + c * (k - hits).max(0.0)
    }

    /// `[a, b, c]` through three timed points `(hits, seconds)` of a row
    /// running `k` experts (least squares, every slope at least 0).
    #[must_use]
    pub fn fit(points: &[(f64, f64)], k: f64) -> [f64; 3] {
        // seconds = (a + c·k) + (b - c)·hits: a line in hits. `a` and `c`
        // are not separable at one k; what plans need is the line, so the
        // fixed part is `a` and the slope is split as b = 0 or c = 0.
        let n = points.len().max(1) as f64;
        let (mx, my) = (points.iter().map(|p| p.0).sum::<f64>() / n, points.iter().map(|p| p.1).sum::<f64>() / n);
        let sxx: f64 = points.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum();
        let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        let at0 = (my - slope * mx).max(0.0);
        if slope <= 0.0 {
            // Each hit saves `-slope`: that is what a miss costs.
            let c = -slope;
            [(at0 - c * k).max(0.0), 0.0, c]
        } else {
            [at0, slope, 0.0]
        }
    }
}

/// One layer of the trunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    /// Weights plus the per-generation state that lives beside them.
    pub bytes: u64,
    /// Seconds per token the device saves over the host.
    pub saves_s: f64,
}

/// How much of a model is on the devices, by kind: what auto races and
/// saves. The unit lists follow from it, the measured use and the room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Arm {
    /// Everything fits: everything is there.
    All,
    /// `full` rows whole, the rest of the room for the most used experts of
    /// the other rows (`usize::MAX`: whole rows only).
    Split { full: usize },
    /// No pool row on a device.
    Host,
}

/// Where everything goes.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub arm: Arm,
    /// The run of trunk spans on device 0.
    pub trunk: std::ops::Range<usize>,
    /// Per row: the device and the experts resident there, ascending.
    pub rows: Vec<Option<(usize, Vec<u16>)>>,
    /// Predicted seconds per token of the rows (0 when nothing was
    /// measured, i.e. [`Arm::All`]).
    pub predicted_s: f64,
}

impl Plan {
    /// Rows wholly resident.
    #[must_use]
    pub fn whole(&self, rows: &[Row]) -> usize {
        self.rows.iter().zip(rows).filter(|(h, r)| h.as_ref().is_some_and(|(_, e)| e.len() == r.units)).count()
    }

    /// Experts resident in rows that are not whole.
    #[must_use]
    pub fn slots(&self, rows: &[Row]) -> usize {
        self.rows.iter().zip(rows).filter_map(|(h, r)| h.as_ref().map(|(_, e)| e.len()).filter(|n| *n < r.units)).sum()
    }

    /// Row bytes on device `d`.
    #[must_use]
    pub fn bytes(&self, rows: &[Row], d: usize) -> u64 {
        held_bytes(&self.rows, rows, d)
    }
}

/// Row bytes `held` keeps on device `d`.
#[must_use]
pub fn held_bytes(held: &[Option<(usize, Vec<u16>)>], rows: &[Row], d: usize) -> u64 {
    held.iter().zip(rows).filter_map(|(h, r)| h.as_ref().filter(|(at, _)| *at == d).map(|(_, e)| e.len() as u64 * r.unit_bytes)).sum()
}

/// Seconds per token of `rows` held as `held`.
#[must_use]
pub fn predict(rows: &[Row], rates: &[Rates], held: &[Option<(usize, Vec<u16>)>]) -> f64 {
    rows.iter().zip(held).map(|(r, h)| row_s(r, &rates[r.class], h.as_ref().map_or(&[], |(_, e)| e))).sum()
}

fn row_s(row: &Row, rates: &Rates, on: &[u16]) -> f64 {
    if on.is_empty() {
        rates.host_s
    } else if on.len() == row.units {
        rates.full_s
    } else {
        rates.partial_s(row, on.iter().map(|&e| row.p(usize::from(e))).sum())
    }
}

/// Everything a plan is made from.
#[derive(Debug, Clone, Copy)]
pub struct Problem<'a> {
    pub trunk: &'a [Span],
    pub rows: &'a [Row],
    /// Bytes each device may take now, its run-time reserve already out.
    pub rooms: &'a [u64],
}

impl Problem<'_> {
    /// Does everything fit? Then the only plan is [`Arm::All`].
    #[must_use]
    pub fn all(&self) -> Option<Plan> {
        let trunk: u64 = self.trunk.iter().map(|s| s.bytes).sum();
        let mut left = self.rooms.to_vec();
        *left.first_mut()? = left[0].checked_sub(trunk)?;
        let mut rows = Vec::with_capacity(self.rows.len());
        for r in self.rows {
            let d = left.iter().position(|&b| b >= r.bytes())?;
            left[d] -= r.bytes();
            rows.push(Some((d, every(r))));
        }
        Some(Plan { arm: Arm::All, trunk: 0..self.trunk.len(), rows, predicted_s: 0.0 })
    }

    /// The trunk on device 0: all of it when it fits, else the contiguous
    /// run of layers that saves the most (one run: each break is two more
    /// crossings a token).
    #[must_use]
    pub fn trunk_run(&self) -> std::ops::Range<usize> {
        let room = self.rooms.first().copied().unwrap_or(0);
        let (mut best, mut best_s) = (0..0, 0.0);
        let (mut from, mut bytes, mut saves) = (0, 0u64, 0.0);
        for (to, s) in self.trunk.iter().enumerate() {
            bytes += s.bytes;
            saves += s.saves_s;
            while bytes > room && from <= to {
                bytes -= self.trunk[from].bytes;
                saves -= self.trunk[from].saves_s;
                from += 1;
            }
            // Ties go to the later run: it ends nearer the head.
            if from <= to && saves >= best_s {
                (best, best_s) = (from..to + 1, saves);
            }
        }
        best
    }

    /// The plan of `arm` for the room there is now. `full` is capped at
    /// what fits.
    #[must_use]
    pub fn solve(&self, arm: Arm, rates: &[Rates]) -> Plan {
        if let (Arm::All, Some(p)) = (arm, self.all()) {
            return p;
        }
        let trunk = self.trunk_run();
        let used: u64 = self.trunk[trunk.clone()].iter().map(|s| s.bytes).sum();
        let mut left = self.rooms.to_vec();
        if let Some(l) = left.first_mut() {
            *l = l.saturating_sub(used);
        }
        let mut held: Vec<Option<(usize, Vec<u16>)>> = vec![None; self.rows.len()];
        let (full, fill) = match arm {
            Arm::Host => (0, false),
            Arm::All | Arm::Split { full: usize::MAX } => (usize::MAX, false),
            Arm::Split { full } => (full, true),
        };
        // Whole rows, by seconds saved per byte.
        let gain = |l: usize| {
            let r = &self.rows[l];
            let c = &rates[r.class];
            (c.host_s - c.full_s) / r.bytes().max(1) as f64
        };
        let mut order: Vec<usize> = (0..self.rows.len()).filter(|&l| gain(l) > 0.0).collect();
        order.sort_by(|&a, &b| gain(b).total_cmp(&gain(a)).then(a.cmp(&b)));
        let mut whole = 0;
        for &l in &order {
            if whole >= full {
                break;
            }
            let need = self.rows[l].bytes();
            let Some(d) = left.iter().position(|&b| b >= need) else { continue };
            left[d] -= need;
            held[l] = Some((d, every(&self.rows[l])));
            whole += 1;
        }
        if fill {
            self.fill(rates, &mut held, &left);
        }
        // A row that got every expert after all is a whole row: the arm's
        // name says what was asked, the plan what came out.
        let predicted_s = predict(self.rows, rates, &held);
        let arm = match arm {
            Arm::Split { full } if full != usize::MAX => Arm::Split { full: whole.min(full) },
            Arm::All => Arm::Split { full: usize::MAX },
            a => a,
        };
        Plan { arm, trunk, rows: held, predicted_s }
    }

    /// Give what is `left` to the most used experts of the rows not yet
    /// held, dropping rows whose residents do not pay for the row's own
    /// overhead and handing their room to the others.
    fn fill(&self, rates: &[Rates], held: &mut [Option<(usize, Vec<u16>)>], left: &[u64]) {
        let mut open: Vec<usize> = (0..self.rows.len()).filter(|&l| held[l].is_none()).collect();
        loop {
            // (saving per byte, row, expert), best first; equal uses keep
            // row order, so with nothing measured the slots pool into rows.
            let mut want: Vec<(f64, usize, u16)> = open
                .iter()
                .flat_map(|&l| {
                    let r = &self.rows[l];
                    let [_, b, c] = rates[r.class].mixed;
                    (0..r.units).map(move |e| (r.p(e) * (c - b) / r.unit_bytes.max(1) as f64, l, u16::try_from(e).unwrap_or(u16::MAX)))
                })
                .filter(|w| w.0 > 0.0)
                .collect();
            want.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            let mut left = left.to_vec();
            let mut got: Vec<Option<(usize, Vec<u16>)>> = vec![None; self.rows.len()];
            for (_, l, e) in want {
                let need = self.rows[l].unit_bytes;
                // A row's slots are one allocation on one device.
                let d = match &got[l] {
                    Some((d, _)) => Some(*d).filter(|&d| left[d] >= need),
                    None => left.iter().position(|&b| b >= need),
                };
                let Some(d) = d else { continue };
                left[d] -= need;
                got[l].get_or_insert_with(|| (d, Vec::new())).1.push(e);
            }
            // The row that pays least for its overhead goes first; one at a
            // time, as its room may make another row pay.
            let worst = open
                .iter()
                .filter_map(|&l| {
                    let (_, on) = got[l].as_ref()?;
                    let r = &self.rows[l];
                    let c = &rates[r.class];
                    Some((c.host_s - row_s(r, c, on), l))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match worst {
                Some((g, l)) if g <= 0.0 => open.retain(|&o| o != l),
                _ => {
                    for (h, g) in held.iter_mut().zip(got) {
                        if let Some((d, mut on)) = g {
                            on.sort_unstable();
                            *h = Some((d, on));
                        }
                    }
                    return;
                }
            }
        }
    }

    /// The plans worth racing, the best predicted first: whole rows only,
    /// the most used experts of every row, the best mix between, and the
    /// host when it is predicted within [`HOST_MARGIN`] of the best.
    /// Duplicates (the same residents) are dropped.
    #[must_use]
    pub fn candidates(&self, rates: &[Rates]) -> Vec<Plan> {
        let most = self.solve(Arm::Split { full: usize::MAX }, rates);
        let n = most.whole(self.rows);
        let mut out = vec![most, self.solve(Arm::Split { full: 0 }, rates)];
        out.extend((1..n).map(|m| self.solve(Arm::Split { full: m }, rates)).min_by(|a, b| a.predicted_s.total_cmp(&b.predicted_s)));
        out.sort_by(|a, b| a.predicted_s.total_cmp(&b.predicted_s));
        let host = self.solve(Arm::Host, rates);
        if out.first().is_none_or(|b| host.predicted_s <= b.predicted_s * HOST_MARGIN) {
            out.push(host);
            out.sort_by(|a, b| a.predicted_s.total_cmp(&b.predicted_s));
        }
        let mut seen: Vec<Vec<Option<(usize, Vec<u16>)>>> = Vec::new();
        out.retain(|p| {
            let new = !seen.contains(&p.rows);
            if new {
                seen.push(p.rows.clone());
            }
            new
        });
        out
    }
}

/// The host-only plan is raced when predicted within this factor of the
/// best: farther off, timing it cannot change the pick.
pub const HOST_MARGIN: f64 = 1.5;

fn every(r: &Row) -> Vec<u16> {
    (0..r.units).map(|e| u16::try_from(e).unwrap_or(u16::MAX)).collect()
}

/// The devices a plan is applied to.
pub trait Devices {
    /// Bytes device `d` can take right now beyond what it holds, its
    /// reserve already out. `None`: nothing will say, so nothing is put.
    fn room(&mut self, d: usize) -> Option<u64>;
    /// Seconds per row class. Called only when not everything fits.
    ///
    /// # Errors
    /// A probe fails.
    fn rates(&mut self) -> Result<Vec<Rates>, String>;
    /// Upload `experts` of `row` to `d` and confirm they landed.
    ///
    /// # Errors
    /// They did not: the row must then hold nothing on `d`.
    fn put(&mut self, d: usize, row: usize, experts: &[u16]) -> Result<(), String>;
    /// Drop every expert of `row` from the devices.
    fn release(&mut self, row: usize);
}

/// What is on the devices: per row its device and residents.
pub type Held = Vec<Option<(usize, Vec<u16>)>>;

/// Bring `held` to `want`. Everything leaving goes first; then each row is
/// uploaded only if the room read just before it says it fits. The first
/// row that does not fit, or whose upload is not confirmed, stops the
/// arrivals: it and the rest stay home, which always runs. Returns the
/// reason when it stopped early.
///
/// # Errors
/// Never fails as a whole; the `Err` names what stopped the arrivals.
pub fn apply(devs: &mut dyn Devices, rows: &[Row], held: &mut Held, want: &[Option<(usize, Vec<u16>)>]) -> Result<(), String> {
    held.resize(rows.len(), None);
    for l in 0..rows.len() {
        if held[l].is_some() && held[l] != want[l] {
            devs.release(l);
            held[l] = None;
        }
    }
    for (l, w) in want.iter().enumerate() {
        let Some((d, on)) = w else { continue };
        if held[l].is_some() || on.is_empty() {
            continue;
        }
        let need = on.len() as u64 * rows[l].unit_bytes;
        let room = devs.room(*d).unwrap_or(0);
        if need > room {
            return Err(format!("row {l} needs {need} bytes, device {d} has room for {room}"));
        }
        devs.put(*d, l, on).map_err(|e| format!("row {l}: {e}"))?;
        held[l] = Some((*d, on.clone()));
    }
    Ok(())
}

/// One slot changing its expert, in place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swap {
    pub row: usize,
    pub out: u16,
    pub new: u16,
    /// Seconds per token it saves.
    pub saves_s: f64,
}

/// The slot swaps worth making in partly resident rows, best first: the
/// most used missing expert for the least used resident one, when what it
/// saves over `horizon` tokens pays for its upload `margin` times over. A
/// row never counted is left alone.
#[must_use]
pub fn swaps(rows: &[Row], rates: &[Rates], held: &Held, horizon: f64, upload_s: impl Fn(&Row) -> f64) -> Vec<Swap> {
    let mut out = Vec::new();
    for (l, (r, h)) in rows.iter().zip(held).enumerate() {
        let (Some((_, on)), Some(_)) = (h, &r.uses) else { continue };
        if on.len() >= r.units {
            continue;
        }
        let [_, b, c] = rates[r.class].mixed;
        let by_use = |mut v: Vec<u16>| {
            v.sort_by(|&x, &y| r.p(usize::from(y)).total_cmp(&r.p(usize::from(x))).then(x.cmp(&y)));
            v
        };
        let away = by_use(every(r).into_iter().filter(|e| !on.contains(e)).collect());
        let here = by_use(on.clone());
        for (&new, &old) in away.iter().zip(here.iter().rev()) {
            let saves_s = (r.p(usize::from(new)) - r.p(usize::from(old))) * (c - b);
            if saves_s <= 0.0 || saves_s * horizon <= SWAP_MARGIN * upload_s(r) {
                break;
            }
            out.push(Swap { row: l, out: old, new, saves_s });
        }
    }
    out.sort_by(|a, b| b.saves_s.total_cmp(&a.saves_s));
    out
}

/// A swap must repay its upload this many times over its horizon: counts
/// are samples, and a tie must not swap back and forth.
pub const SWAP_MARGIN: f64 = 2.0;

/// The rows to give up so that device `d` gets `need` bytes back: the least
/// seconds lost per byte first.
#[must_use]
pub fn shed(rows: &[Row], rates: &[Rates], held: &Held, d: usize, need: u64) -> Vec<usize> {
    let mut on: Vec<(f64, usize, u64)> = rows
        .iter()
        .zip(held)
        .enumerate()
        .filter_map(|(l, (r, h))| {
            let (at, e) = h.as_ref()?;
            let bytes = e.len() as u64 * r.unit_bytes;
            let c = &rates[r.class];
            (*at == d).then(|| ((c.host_s - row_s(r, c, e)) / bytes.max(1) as f64, l, bytes))
        })
        .collect();
    on.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut freed = 0;
    on.into_iter()
        .take_while(|x| {
            let more = freed < need;
            freed += x.2;
            more
        })
        .map(|x| x.1)
        .collect()
}

/// Measured use of every row's experts, fading so that it follows the
/// traffic: counts weigh half after [`HALF_LIFE`] tokens.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Usage {
    /// Per row, faded runs of each expert.
    pub runs: Vec<Vec<f64>>,
    /// Per row, faded tokens those runs were counted over.
    pub tokens: Vec<f64>,
}

/// Tokens after which a count weighs half.
pub const HALF_LIFE: f64 = 4096.0;

impl Usage {
    /// Fold in the counts since the last call: `runs[row][expert]` over
    /// `tokens[row]` counted tokens. A row without tokens is untouched.
    pub fn fold(&mut self, runs: &[Vec<u64>], tokens: &[u64]) {
        self.runs.resize_with(runs.len(), Vec::new);
        self.tokens.resize(runs.len(), 0.0);
        for (l, (new, &t)) in runs.iter().zip(tokens).enumerate() {
            if t == 0 {
                continue;
            }
            let t = t as f64;
            let fade = 0.5f64.powf(t / HALF_LIFE);
            self.runs[l].resize(new.len(), 0.0);
            for (a, &n) in self.runs[l].iter_mut().zip(new) {
                *a = *a * fade + n as f64;
            }
            self.tokens[l] = self.tokens[l] * fade + t;
        }
    }

    /// Runs per token of `row`'s experts; `None`: never counted.
    #[must_use]
    pub fn per_token(&self, row: usize) -> Option<Vec<f64>> {
        let t = self.tokens.get(row).copied().filter(|t| *t > 0.0)?;
        Some(self.runs[row].iter().map(|r| r / t).collect())
    }

    /// Does it describe rows of these sizes?
    #[must_use]
    pub fn fits(&self, units: &[usize]) -> bool {
        self.runs.len() == units.len() && self.runs.iter().zip(units).all(|(r, n)| r.is_empty() || r.len() == *n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn rates() -> Rates {
        // A resident row 1 ms, a host row 4 ms; a mixed row pays 0.6 ms
        // for being mixed, then 0.05 a hit and 0.4 a miss.
        Rates { full_s: 1.0e-3, host_s: 4.0e-3, mixed: [0.6e-3, 0.05e-3, 0.4e-3] }
    }

    fn row(units: usize, k: usize) -> Row {
        Row { unit_bytes: MIB, units, k, class: 0, uses: None }
    }

    /// A row whose first `hot` experts take `share` of its runs, rotated
    /// by `at`.
    fn skewed(units: usize, k: usize, hot: usize, share: f64, at: usize) -> Row {
        let mut u = vec![0.0; units];
        for e in 0..units {
            let n = if e < hot { share / hot as f64 } else { (1.0 - share) / (units - hot) as f64 };
            u[(e + at) % units] = n * k as f64;
        }
        Row { uses: Some(u), ..row(units, k) }
    }

    /// Fake cards: bytes held per device, checked at every step.
    struct Fake {
        rooms: Vec<u64>,
        rows: Vec<Row>,
        on: Held,
        rates: Rates,
        probes: usize,
        puts: usize,
        /// This row's upload fails without a word; the check finds it.
        silent: Option<usize>,
    }

    impl Fake {
        fn new(rooms: &[u64], rows: &[Row]) -> Self {
            Self { rooms: rooms.to_vec(), rows: rows.to_vec(), on: vec![None; rows.len()], rates: rates(), probes: 0, puts: 0, silent: None }
        }
        fn check(&self) {
            for (d, &room) in self.rooms.iter().enumerate() {
                let have = held_bytes(&self.on, &self.rows, d);
                assert!(have <= room, "device {d}: {have} of {room}");
            }
        }
    }

    impl Devices for Fake {
        fn room(&mut self, d: usize) -> Option<u64> {
            Some(self.rooms[d].saturating_sub(held_bytes(&self.on, &self.rows, d)))
        }
        fn rates(&mut self) -> Result<Vec<Rates>, String> {
            self.probes += 1;
            Ok(vec![self.rates])
        }
        fn put(&mut self, d: usize, row: usize, experts: &[u16]) -> Result<(), String> {
            assert!(self.on[row].is_none(), "row {row}: a second copy");
            if self.silent == Some(row) {
                return Err("read back nothing".into());
            }
            self.on[row] = Some((d, experts.to_vec()));
            self.puts += 1;
            self.check();
            Ok(())
        }
        fn release(&mut self, row: usize) {
            self.on[row] = None;
        }
    }

    #[test]
    fn everything_fits_is_all_without_a_probe() {
        let rows = vec![row(8, 2); 4];
        let trunk = [Span { bytes: 4 * MIB, saves_s: 1e-3 }; 4];
        let p = Problem { trunk: &trunk, rows: &rows, rooms: &[48 * MIB] };
        let plan = p.all().expect("it fits exactly");
        assert_eq!((plan.arm, plan.trunk.clone(), plan.whole(&rows)), (Arm::All, 0..4, 4));
        let (mut f, mut held) = (Fake::new(&[32 * MIB], &rows), Vec::new());
        apply(&mut f, &rows, &mut held, &plan.rows).unwrap();
        assert_eq!((f.probes, f.puts), (0, 4));
        assert!(swaps(&rows, &[rates()], &held, 1e9, |_| 0.0).is_empty(), "whole rows never swap");
        assert!(Problem { rooms: &[48 * MIB - 1], ..p }.all().is_none(), "one byte short");
    }

    #[test]
    fn uniform_use_takes_whole_rows_and_skewed_use_splits() {
        let room = [32 * MIB]; // 2 of 4 rows
        let even = vec![row(16, 4); 4];
        let p = Problem { trunk: &[], rows: &even, rooms: &room };
        let best = &p.candidates(&[rates()])[0];
        assert_eq!((best.whole(&even), best.slots(&even)), (2, 0), "{best:?}");
        // 8 of 16 experts do 98% of the runs of every row.
        let hot = vec![skewed(16, 4, 8, 0.98, 3); 4];
        let p = Problem { trunk: &[], rows: &hot, rooms: &room };
        let c = p.candidates(&[rates()]);
        assert_eq!((c[0].whole(&hot), c[0].slots(&hot)), (0, 32), "{:?}", c[0]);
        assert!(c.iter().any(|x| x.whole(&hot) == 2), "whole rows are raced too");
        let e = &c[0].rows[0].as_ref().unwrap().1;
        assert_eq!(e, &(3..11).collect::<Vec<u16>>(), "the used ones");
    }

    #[test]
    fn a_plan_never_loses_to_the_host_by_its_own_numbers() {
        // Being mixed costs more than the few hits save.
        let r = Rates { mixed: [3.9e-3, 0.0, 0.1e-3], ..rates() };
        let rows = vec![skewed(16, 4, 4, 0.9, 0); 4];
        let p = Problem { trunk: &[], rows: &rows, rooms: &[8 * MIB] };
        let s = p.solve(Arm::Split { full: 0 }, &[r]);
        assert_eq!(s.slots(&rows), 0, "a row that does not pay holds nothing: {s:?}");
        assert!(p.candidates(&[r]).iter().all(|c| c.predicted_s <= 4.0 * r.host_s + 1e-12));
    }

    #[test]
    fn hot_experts_move_in_and_cold_ones_out() {
        let mut usage = Usage::default();
        let units = 16;
        let counts = |hot: std::ops::Range<usize>| -> Vec<Vec<u64>> { vec![(0..units).map(|e| if hot.contains(&e) { 100 } else { 1 }).collect(); 2] };
        let to_rows = |u: &Usage| -> Vec<Row> { (0..2).map(|l| Row { uses: u.per_token(l), ..row(units, 4) }).collect() };
        // Nothing measured: cost alone, slots pool into whole rows.
        let rows = to_rows(&usage);
        assert!(rows[0].uses.is_none());
        let room = [16 * MIB];
        let first = Problem { trunk: &[], rows: &rows, rooms: &room }.candidates(&[rates()])[0].clone();
        assert_eq!(first.whole(&rows), 1);
        // Counts arrive: the hottest half of both rows beats one whole row.
        usage.fold(&counts(0..8), &[200, 200]);
        let rows = to_rows(&usage);
        let p = Problem { trunk: &[], rows: &rows, rooms: &room };
        let then = p.candidates(&[rates()])[0].clone();
        assert!(then.predicted_s < predict(&rows, &[rates()], &first.rows), "use improves the plan");
        assert_eq!(then.slots(&rows), 16);
        let (mut f, mut held) = (Fake::new(&room, &rows), Vec::new());
        apply(&mut f, &rows, &mut held, &then.rows).unwrap();
        // The traffic flips: residency follows within a few half-lives.
        let mut seen = 0;
        for step in 1..=40 {
            usage.fold(&counts(8..16), &[200, 200]);
            for s in swaps(&to_rows(&usage), &[rates()], &held, 4096.0, |_| 1e-3) {
                let on = &mut held[s.row].as_mut().unwrap().1;
                let i = on.iter().position(|&e| e == s.out).expect("the victim is resident");
                on[i] = s.new;
                on.sort_unstable();
                seen = step;
            }
        }
        assert_eq!(held[0].as_ref().unwrap().1, (8..16).collect::<Vec<u16>>());
        assert!(seen > 0 && seen * 200 <= 2 * HALF_LIFE as usize, "settled after {} tokens", seen * 200);
        // A small change moves nothing.
        let mut c = counts(8..16);
        c[0][2] += 3;
        usage.fold(&c, &[200, 200]);
        assert!(swaps(&to_rows(&usage), &[rates()], &held, 4096.0, |_| 1e-3).is_empty());
    }

    #[test]
    fn a_row_never_counted_is_unknown_not_cold() {
        let rows = vec![row(16, 4), skewed(16, 4, 4, 0.9, 0)];
        let held: Held = vec![Some((0, (0..8).collect())), Some((0, (8..16).collect()))];
        let s = swaps(&rows, &[rates()], &held, 1e6, |_| 1e-3);
        assert!(!s.is_empty() && s.iter().all(|s| s.row == 1), "{s:?}");
        let mut u = Usage::default();
        u.fold(&[vec![0; 4], vec![1; 4]], &[0, 2]);
        assert!(u.per_token(0).is_none() && u.per_token(1).is_some());
    }

    #[test]
    fn bytes_never_exceed_the_room_whatever_changes() {
        let rows: Vec<Row> = (0..6).map(|l| Row { unit_bytes: MIB * (1 + l as u64 % 2), ..skewed(16, 4, 4, 0.8, l) }).collect();
        let (mut f, mut held) = (Fake::new(&[60 * MIB, 20 * MIB], &rows), Vec::new());
        let mut s = 7u64;
        for i in 0..200 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let rooms: Vec<u64> = vec![((s >> 33) % 120) * MIB, ((s >> 40) % 40) * MIB];
            // Memory left the card: give rows up before anything else.
            for d in 0..2 {
                let have = held_bytes(&held, &rows, d);
                for l in shed(&rows, &[rates()], &held, d, have.saturating_sub(rooms[d])) {
                    f.release(l);
                    held[l] = None;
                }
            }
            f.rooms.clone_from(&rooms);
            f.check();
            let p = Problem { trunk: &[], rows: &rows, rooms: &rooms };
            let c = p.candidates(&[rates()]);
            let plan = &c[(s >> 50) as usize % c.len()];
            apply(&mut f, &rows, &mut held, &plan.rows).unwrap_or_else(|e| panic!("step {i}: {e}"));
            assert_eq!(held, f.on, "step {i}: no stale copy on either card");
        }
        assert!(f.puts > 100);
    }

    #[test]
    fn an_upload_that_fails_silently_is_never_published() {
        let rows = vec![row(8, 2); 4];
        let p = Problem { trunk: &[], rows: &rows, rooms: &[24 * MIB] };
        let plan = p.solve(Arm::Split { full: usize::MAX }, &[rates()]);
        assert_eq!(plan.whole(&rows), 3);
        let (mut f, mut held) = (Fake::new(&[24 * MIB], &rows), Vec::new());
        f.silent = Some(1);
        let e = apply(&mut f, &rows, &mut held, &plan.rows).unwrap_err();
        assert!(e.contains("row 1"), "{e}");
        assert_eq!(held.iter().filter(|h| h.is_some()).count(), 1, "row 0 stays, row 1 and what follows run at home");
    }

    #[test]
    fn a_spilled_trunk_is_one_contiguous_run() {
        let trunk: Vec<Span> = (0..10).map(|i| Span { bytes: MIB * (1 + i % 3), saves_s: 1e-3 }).collect();
        for room in 0..25u64 {
            let p = Problem { trunk: &trunk, rows: &[], rooms: &[room * MIB] };
            let r = p.trunk_run();
            let b: u64 = trunk[r.clone()].iter().map(|s| s.bytes).sum();
            assert!(b <= room * MIB);
            assert!(room < 1 || !r.is_empty());
        }
        let p = Problem { trunk: &trunk, rows: &[], rooms: &[100 * MIB] };
        assert_eq!(p.trunk_run(), 0..10);
    }

    #[test]
    fn the_mixed_line_goes_through_its_points() {
        let r = Rates { mixed: Rates::fit(&[(0.0, 4.0), (4.0, 2.6), (8.0, 1.2)], 8.0), ..rates() };
        let row = row(16, 8);
        for (h, s) in [(0.0, 4.0), (4.0, 2.6), (8.0, 1.2)] {
            assert!((r.partial_s(&row, h) - s).abs() < 1e-9, "{h}: {}", r.partial_s(&row, h));
        }
    }
}
