//! **One placement plan for every model**: which weights a device holds.
//!
//! Every weight's home is the host (the mapped file, or a copy that can
//! rebuild it); device memory only caches it. So any unit can run on the
//! host at any time, and taking one off a device needs neither an upload
//! nor an allocation.
//!
//! A pool row ([`Row`]: the experts of one layer) can be on a device whole,
//! in part or not at all. Which, is one multiple-choice problem per device
//! ([`mummu_schedule::choices`]): a row is an item, its hottest experts at a
//! few sizes are its options, their bytes and measured seconds the price.
//!
//! This module is pure: [`Problem`] turns sizes, measured costs, measured
//! use and measured room into candidate [`Plan`]s, [`shed`] gives memory
//! back, and [`apply`] drives a [`Devices`] in the only safe order (releases
//! first, then one checked upload at a time). The real devices are
//! [`crate::onboard::place`]'s; the tests use fakes.
//!
//! The weights that are not experts (attention, norms, the head)
//! are placed by the same solve: each part of the trunk
//! ([`crate::onboard::rehome::Part`]) is a [`Row`] of one unit, and
//! [`Link`]s say in what order the parts run and which pool row each
//! routes to. A row's experts can be on the device only where its router is.
//!
//! A part whose file stores it at more than one precision has [`Level`]s: the
//! solve picks the device and the level of it together, from what each level
//! was timed at and the bytes it takes.
//!
//! No layer order, layer count or memory share is fixed here: when
//! everything fits the plan is [`Arm::All`] with nothing measured, otherwise
//! `auto` races the candidates.

/// One precision a [`Row`] of one unit can be held at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Level {
    /// Its name in [`Held`] (the resident list of such a row is `[id]`).
    pub id: u16,
    /// Bytes it takes on a device.
    pub bytes: u64,
    /// What it costs, on the device and at home.
    pub class: usize,
    /// May a plan choose it now?
    pub open: bool,
}

/// A lower precision has to be faster by more than this share: the speed the
/// quality rule gives up for quality (3%).
pub const LEVEL_MARGIN: f64 = 0.03;

/// One pool row as the planner sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Device bytes of one expert (unused with [`Self::levels`]), one with
    /// another where they differ.
    pub unit_bytes: u64,
    /// Those of each expert; empty: all alike.
    pub sizes: Vec<u64>,
    pub units: usize,
    /// Experts run per token.
    pub k: usize,
    /// Rows of one class (same shape and block kinds) share one [`Rates`].
    pub class: usize,
    /// Times a token the row runs: 1, or less for a row only drafting uses.
    pub calls: f64,
    /// Measured runs per token of each expert; `None`: never counted, which
    /// is *unknown*, not cold.
    pub uses: Option<Vec<f64>>,
    /// The precisions this row of one unit is stored at, the best first;
    /// empty: the one it has.
    pub levels: Vec<Level>,
}

impl Row {
    /// The least bytes all of it takes on a device.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.held(&every(self))
    }

    /// Device bytes of the residents `on`.
    #[must_use]
    pub fn held(&self, on: &[u16]) -> u64 {
        match on.first().and_then(|id| self.level(*id)) {
            Some(l) => l.bytes,
            None => on.iter().map(|&e| self.unit(e)).sum(),
        }
    }

    /// Device bytes of expert `e`.
    #[must_use]
    pub fn unit(&self, e: u16) -> u64 {
        self.sizes.get(usize::from(e)).copied().unwrap_or(self.unit_bytes)
    }

    fn level(&self, id: u16) -> Option<&Level> {
        self.levels.iter().find(|l| l.id == id)
    }

    /// The levels a plan may choose from.
    pub fn open(&self) -> impl Iterator<Item = &Level> {
        self.levels.iter().filter(|l| l.open)
    }

    /// The level it runs at on the host: the fastest, a lower one only when
    /// it is faster by more than [`LEVEL_MARGIN`]. `None`: it has one level,
    /// or none was timed there.
    #[must_use]
    pub fn home_level(&self, rates: &[Rates]) -> Option<Level> {
        let s = |l: &Level| rates.get(l.class).map_or(0.0, |r| r.host_s);
        cheapest(self.open().filter(|l| s(l) > 0.0).map(|l| (*l, s(l))))
    }

    /// Seconds a token of it takes on the host.
    fn host_s(&self, rates: &[Rates]) -> f64 {
        rates[self.home_level(rates).map_or(self.class, |l| l.class)].host_s
    }
}

/// The cheapest of `(level, seconds)`, the best level first; see
/// [`LEVEL_MARGIN`].
fn cheapest(levels: impl Iterator<Item = (Level, f64)>) -> Option<Level> {
    let mut best: Option<(Level, f64)> = None;
    for (l, s) in levels {
        if best.is_none_or(|(_, b)| s < b * (1.0 - LEVEL_MARGIN)) {
            best = Some((l, s));
        }
    }
    best.map(|(l, _)| l)
}

impl Row {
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
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Rates {
    /// Every expert resident (nothing crosses).
    pub full_s: f64,
    /// None resident: the host's work and both crossings.
    pub host_s: f64,
    /// A partly resident row, timed at these `(hits, seconds)` and priced
    /// between them: past a balance point more experts on the device can
    /// slow the row again, and a split can beat the whole row, where host
    /// and device share one memory (phones, integrated GPUs). A line
    /// through the points can say neither. Sorted by hits; empty: never
    /// timed in part.
    pub mixed: Vec<(f64, f64)>,
}

impl Rates {
    /// Nothing timed yet.
    pub const UNKNOWN: Self = Self { full_s: f64::MAX, host_s: 0.0, mixed: Vec::new() };

    /// Was everything timed that a plan for a row of `units` can use? What
    /// was not (no room at the time, a failed upload) is never planned, so
    /// it has to be timed again once there is room.
    #[must_use]
    pub fn complete(&self, units: usize) -> bool {
        self.host_s > 0.0 && self.full_s < f64::MAX && (units <= 1 || !self.mixed.is_empty())
    }

    /// Seconds of a partly resident row with `hits` of its experts' runs on
    /// the device: between the timed points, and no dearer or cheaper
    /// than the nearest of them outside their range.
    #[must_use]
    pub fn partial_s(&self, _row: &Row, hits: f64) -> f64 {
        let Some(&first) = self.mixed.first() else { return f64::MAX };
        let mut prev = first;
        if hits <= prev.0 {
            return prev.1;
        }
        for &p in &self.mixed[1..] {
            if hits <= p.0 {
                return if p.0 > prev.0 { prev.1 + (p.1 - prev.1) * (hits - prev.0) / (p.0 - prev.0) } else { p.1 };
            }
            prev = p;
        }
        prev.1
    }

    /// Seconds one more hit saves at `hits`: the fall of the timed segment
    /// there. At or below 0, more experts on the device make the row
    /// slower, or no segment was timed there.
    #[must_use]
    pub fn miss_saving(&self, hits: f64) -> f64 {
        if self.mixed.len() < 2 {
            return 0.0;
        }
        let seg = self.mixed.windows(2).find(|w| hits < w[1].0).unwrap_or(&self.mixed[self.mixed.len() - 2..]);
        let ((ha, sa), (hb, sb)) = (seg[0], seg[1]);
        if hb > ha { (sa - sb) / (hb - ha) } else { 0.0 }
    }

    /// The timed points themselves, sorted by hits, points at one hit
    /// count taken at their median seconds: a partly resident row is
    /// priced between them, not by a line through them.
    #[must_use]
    pub fn fit(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let mut pts: Vec<(f64, f64)> = points.iter().copied().filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<(f64, f64)> = Vec::new();
        let mut i = 0;
        while i < pts.len() {
            let mut j = i + 1;
            while j < pts.len() && pts[j].0 == pts[i].0 {
                j += 1;
            }
            let mut secs: Vec<f64> = pts[i..j].iter().map(|p| p.1).collect();
            secs.sort_by(f64::total_cmp);
            out.push((pts[i].0, secs[secs.len() / 2]));
            i = j;
        }
        out
    }
}

/// How much of a model's rows is on the devices, by kind: what auto races
/// and saves. The expert lists follow from it, the measured use and the
/// room there is, so a saved arm still fits when either has changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Arm {
    /// Everything fits: everything is there, nothing measured or raced.
    All,
    /// The cheapest plan by the measured costs: a row whole, in part or not
    /// at all, whichever pays best.
    Mixed,
    /// Rows whole or not at all.
    Whole,
    /// Rows in part or not at all.
    Hot,
    /// The whole trunk, then the rows that pay most: a part timed alone does
    /// not show what the parts around it save, so this is worth a race.
    Trunk,
    /// No row on a device.
    Host,
    /// Half of [`Arm::Whole`]'s rows whole, the room of the others shared
    /// evenly by every split row, and their experts follow the last tokens
    /// ([`super::fresh`]).
    Fresh,
}

/// The arms auto times, in a fixed order (their place is what it saves). The
/// first is what runs until they were: whole rows. A split row is priced by
/// runs of that row alone, which leaves out what a stop at both places costs
/// among the layers around it: on Qwen4-35B the plan with split rows was
/// forecast 2% faster, wrote 4 to 9% slower and took twice as long for a
/// 4096-token prompt. So split rows have to win end to end.
pub const RACED: [Arm; 6] = [Arm::Whole, Arm::Mixed, Arm::Hot, Arm::Trunk, Arm::Host, Arm::Fresh];

/// Where every row goes.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub arm: Arm,
    /// Per row: the device and the experts resident there, ascending.
    pub rows: Held,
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
}

/// Row bytes `held` keeps on device `d`.
#[must_use]
pub fn held_bytes(held: &[Option<(usize, Vec<u16>)>], rows: &[Row], d: usize) -> u64 {
    held.iter().zip(rows).filter_map(|(h, r)| h.as_ref().filter(|(at, _)| *at == d).map(|(_, e)| r.held(e))).sum()
}

/// Share of the rows' runs that `held` serves from a device.
#[must_use]
pub fn hit_rate(held: &[Option<(usize, Vec<u16>)>], rows: &[Row]) -> f64 {
    let (mut hit, mut all) = (0.0, 0.0);
    for (h, r) in held.iter().zip(rows) {
        all += (0..r.units).map(|e| r.p(e)).sum::<f64>();
        hit += h.as_ref().map_or(0.0, |(_, on)| on.iter().map(|&e| r.p(usize::from(e))).sum::<f64>());
    }
    if all > 0.0 { hit / all } else { 0.0 }
}

/// Seconds per token of `rows` held as `held`.
#[must_use]
pub fn predict(rows: &[Row], rates: &[Rates], held: &[Option<(usize, Vec<u16>)>]) -> f64 {
    rows.iter().zip(held).map(|(r, h)| row_s(r, rates, h.as_ref().map_or(&[], |(_, e)| e))).sum()
}

/// Share of a partly resident row's counted edge over alike experts that
/// a plan may price: as topics change its hits fell from 0.87 to 0.73 of
/// runs (proof 26), so the first share overstates every later one. The
/// discount is towards every expert alike, which topic change cannot
/// take away; a whole row and a row at home are not discounted.
pub const HIT_DISCOUNT: f64 = 0.73 / 0.87;

fn row_s(row: &Row, all: &[Rates], on: &[u16]) -> f64 {
    let rates = &all[on.first().and_then(|id| row.level(*id)).map_or(row.class, |l| l.class)];
    row.calls
        * if on.is_empty() {
        row.host_s(all)
    } else if on.len() == row.units {
        rates.full_s
    } else {
        let counted: f64 = on.iter().map(|&e| row.p(usize::from(e))).sum();
        let alike = row.k as f64 * on.len() as f64 / row.units.max(1) as f64;
        let hits = alike + HIT_DISCOUNT * (counted - alike);
        // Between the timed points, which may say a part beats the whole
        // where host and device share one memory: the points, not the
        // whole row, are the floor.
        rates.partial_s(row, hits)
    }
}

/// One step of the trunk, in the order the steps run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Link {
    /// The trunk part, an index into [`Problem::rows`] (one unit), priced
    /// alone on either side. Its row's experts at home cost the same work
    /// wherever the part is, so they are priced once, by the row's own
    /// [`Rates::host_s`]: timed twice, the noise between the two decided
    /// where the part went (Qwen3.6-35B: 82 parts on the card or 60).
    pub part: usize,
    /// The pool row the step routes to, an index into [`Problem::rows`].
    pub row: Option<usize>,
}

/// Everything a plan is made from.
#[derive(Debug, Clone, Copy)]
pub struct Problem<'a> {
    pub rows: &'a [Row],
    /// The trunk's steps; empty: the trunk is on the device already and
    /// only rows are placed.
    pub links: &'a [Link],
    /// Seconds one value takes between the host and the device.
    pub cross_s: f64,
    /// Bytes each device may give to rows, everything else already out.
    pub rooms: &'a [u64],
}

/// Sizes a partly resident row is offered at: every `1 / PART_STEPS` of it.
const PART_STEPS: usize = 16;

/// The budget's grain in the solve: fine enough that rounding costs less
/// than an expert, coarse enough that 40 rows solve in milliseconds.
fn grain(room: u64) -> u64 {
    (room / 8192).max(1 << 20)
}

impl Problem<'_> {
    /// Does everything fit? Then the only plan is [`Arm::All`].
    #[must_use]
    pub fn all(&self) -> Option<Plan> {
        let mut left = self.rooms.to_vec();
        let mut rows = Vec::with_capacity(self.rows.len());
        for r in self.rows {
            let d = left.iter().position(|&b| b >= r.bytes())?;
            left[d] -= r.bytes();
            rows.push(Some((d, every(r))));
        }
        Some(Plan { arm: Arm::All, rows, predicted_s: 0.0 })
    }

    /// What `arm` lets row `r` be: nothing resident first, then its hottest
    /// experts, then all. Options that cost no less than staying home are
    /// left out.
    fn options(r: &Row, rates: &[Rates], arm: Arm) -> Vec<Vec<u16>> {
        let mut out = vec![Vec::new()];
        if matches!(arm, Arm::Mixed | Arm::Hot | Arm::Trunk) {
            let mut hot = every(r);
            hot.sort_by(|&x, &y| r.p(usize::from(y)).total_cmp(&r.p(usize::from(x))).then(x.cmp(&y)));
            let mut sizes: Vec<usize> = (1..PART_STEPS).map(|i| r.units * i / PART_STEPS).filter(|&n| n > 0 && n < r.units).collect();
            sizes.dedup();
            out.extend(sizes.into_iter().map(|n| {
                let mut on = hot[..n].to_vec();
                on.sort_unstable();
                on
            }));
        }
        if matches!(arm, Arm::Mixed | Arm::Whole | Arm::Trunk | Arm::All) {
            out.push(every(r));
        }
        out.retain(|on| on.is_empty() || row_s(r, rates, on) < row_s(r, rates, &[]));
        out
    }

    /// The plan of `arm` for the room there is now:
    /// [`mummu_schedule::choices::place_choices`] over one item per row, a
    /// device at a time (the rows one device leaves home are offered to the
    /// next).
    ///
    /// The solver adds costs as if devices took turns; here the host and
    /// the device overlap, but only inside a row, and a row's cost was
    /// timed that way ([`Rates::mixed`]).
    #[must_use]
    pub fn solve(&self, arm: Arm, rates: &[Rates]) -> Plan {
        use mummu_schedule::choices::{Choice, Item, place_choices};
        if let (Arm::All, Some(p)) = (arm, self.all()) {
            return p;
        }
        if arm == Arm::Fresh {
            return self.solve_fresh(rates);
        }
        if !self.links.is_empty() {
            return self.solve_links(arm, rates);
        }
        let mut held: Held = vec![None; self.rows.len()];
        for (d, &room) in self.rooms.iter().enumerate() {
            let open: Vec<usize> = (0..self.rows.len()).filter(|&l| held[l].is_none()).collect();
            let options: Vec<Vec<Vec<u16>>> = open.iter().map(|&l| Self::options(&self.rows[l], rates, arm)).collect();
            let items: Vec<Item> = open
                .iter()
                .zip(&options)
                .map(|(&l, os)| {
                    let r = &self.rows[l];
                    let choice = |on: &Vec<u16>| Choice { bytes: r.held(on), cost_ms: row_s(r, rates, on) * 1e3 };
                    Item { name: format!("row {l}"), options: os.iter().map(choice).collect() }
                })
                .collect();
            for ((&l, mut os), o) in open.iter().zip(options).zip(place_choices(&items, room, grain(room)).chosen) {
                let on = os.swap_remove(o);
                held[l] = (!on.is_empty()).then_some((d, on));
            }
        }
        let predicted_s = predict(self.rows, rates, &held);
        Plan { arm: if arm == Arm::All { Arm::Mixed } else { arm }, rows: held, predicted_s }
    }

    /// [`Arm::Fresh`]: parts are not chosen by what is counted so far, that
    /// is what they follow. Where nothing can be split it is [`Arm::Whole`]'s
    /// plan.
    fn solve_fresh(&self, rates: &[Rates]) -> Plan {
        let mut plan = self.solve(Arm::Whole, rates);
        plan.arm = Arm::Fresh;
        let [room] = *self.rooms else { return plan };
        // A row can be split where its part of the trunk is on the device.
        let there = |i: usize| self.links.iter().find(|l| l.row == Some(i)).is_none_or(|l| plan.rows[l.part].is_some());
        let routed: Vec<usize> = (0..self.rows.len()).filter(|&i| self.rows[i].units > 1 && self.rows[i].levels.is_empty() && there(i)).collect();
        let able = |i: usize| !rates[self.rows[i].class].mixed.is_empty();
        let whole: Vec<usize> = routed.iter().copied().filter(|&i| plan.rows[i].is_some()).collect();
        let split: Vec<usize> = routed.iter().copied().filter(|&i| able(i) && !whole[..whole.len() / 2].contains(&i)).collect();
        let mut rows = plan.rows.clone();
        split.iter().for_each(|&i| rows[i] = None);
        let left = room.saturating_sub(held_bytes(&rows, self.rows, 0));
        let each = usize::try_from(left / split.iter().map(|&i| self.rows[i].unit_bytes).sum::<u64>().max(1)).unwrap_or(usize::MAX);
        if split.is_empty() || split.iter().any(|&i| each < self.rows[i].k || each >= self.rows[i].units) {
            return plan;
        }
        for &i in &split {
            let r = &self.rows[i];
            let mut on = every(r);
            on.sort_by(|&x, &y| r.p(usize::from(y)).total_cmp(&r.p(usize::from(x))).then(x.cmp(&y)));
            on.truncate(each);
            // The hottest may be the largest.
            let share = each as u64 * r.unit_bytes;
            while r.held(&on) > share && on.len() > 1 {
                on.pop();
            }
            on.sort_unstable();
            rows[i] = Some((0, on));
        }
        let predicted_s = self.predict(rates, &rows);
        Plan { arm: Arm::Fresh, rows, predicted_s }
    }

    /// [`Self::solve`] when the trunk is placed too: one item per step of
    /// [`mummu_schedule::choices::place_chain`], on the host as a whole, or
    /// its part on the device with any of its row's options.
    fn solve_links(&self, arm: Arm, rates: &[Rates]) -> Plan {
        use mummu_schedule::choices::{ChainItem, Choice, Sided, granule, place_chain};
        let room = self.rooms.first().copied().unwrap_or(0);
        // Only when there is room for all of it: else it is Mixed's to say
        // what spills.
        let trunk: u64 = self.links.iter().map(|l| self.rows[l.part].bytes()).sum();
        let stay = arm != Arm::Trunk || trunk > room || self.links.iter().any(|l| row_s(&self.rows[l.part], rates, &every(&self.rows[l.part])) >= f64::MAX);
        let options: Vec<Vec<(Option<u16>, Vec<u16>, u64, f64)>> = self
            .links
            .iter()
            .map(|l| {
                let part = &self.rows[l.part];
                let mut out = Vec::new();
                // Each level of the part, a lower one marked up so that a tie
                // goes to the better.
                let at: Vec<u16> = if part.levels.is_empty() { vec![0] } else { part.open().map(|l| l.id).collect() };
                let mut dearer = 1.0;
                for id in at.into_iter().filter(|_| arm != Arm::Host) {
                    let (here, bytes) = (row_s(part, rates, &[id]) * dearer, part.held(&[id]));
                    if here >= f64::MAX {
                        continue;
                    }
                    dearer *= 1.0 + LEVEL_MARGIN;
                    match l.row {
                        None => out.push((Some(id), Vec::new(), bytes, here)),
                        Some(r) => {
                            let row = &self.rows[r];
                            out.extend(Self::options(row, rates, arm).into_iter().map(|on| {
                                let (b, s) = (row.held(&on), row_s(row, rates, &on));
                                (Some(id), on, bytes + b, here + s)
                            }));
                        }
                    }
                }
                if stay {
                    let row = l.row.map_or(0.0, |r| row_s(&self.rows[r], rates, &[]));
                    out.push((None, Vec::new(), 0, row_s(part, rates, &[]) + row));
                }
                out
            })
            .collect();
        let items: Vec<ChainItem> = self
            .links
            .iter()
            .zip(&options)
            .map(|(l, os)| ChainItem {
                name: format!("part {}", l.part),
                options: os.iter().map(|o| Sided { choice: Choice { bytes: o.2, cost_ms: o.3 * 1e3 }, on_card: o.0.is_some() }).collect(),
                // A part only drafting runs crosses only when drafting does.
                switch_ms: self.cross_s * self.rows[l.part].calls * 1e3,
            })
            // Token ids come from the host and the sampler reads the logits
            // there: both ends of the chain are on it.
            .collect();
        let end = |name: &str| ChainItem { name: name.into(), options: vec![Sided { choice: Choice { bytes: 0, cost_ms: 0.0 }, on_card: false }], switch_ms: self.cross_s * 1e3 };
        let chain: Vec<ChainItem> = std::iter::once(end("ids")).chain(items).chain(std::iter::once(end("logits"))).collect();
        let g = granule(options.iter().flatten().map(|o| o.2), room, 8192);
        let plan = place_chain(&chain, room, g);
        let mut held: Held = vec![None; self.rows.len()];
        for ((l, mut os), o) in self.links.iter().zip(options).zip(&plan.chosen[1..]) {
            let (at, on, ..) = os.swap_remove(*o);
            held[l.part] = at.map(|id| (0, vec![id]));
            if let Some(r) = l.row.filter(|_| !on.is_empty()) {
                held[r] = Some((0, on));
            }
        }
        let predicted_s = self.predict(rates, &held);
        Plan { arm: if arm == Arm::All { Arm::Mixed } else { arm }, rows: held, predicted_s }
    }

    /// Seconds per token with `held` on the devices.
    #[must_use]
    pub fn predict(&self, rates: &[Rates], held: &[Option<(usize, Vec<u16>)>]) -> f64 {
        if self.links.is_empty() {
            return predict(self.rows, rates, held);
        }
        let (mut s, mut side) = (0.0, false);
        for l in self.links {
            let on = held[l.part].is_some();
            s += row_s(&self.rows[l.part], rates, held[l.part].as_ref().map_or(&[], |(_, e)| e));
            if let Some(i) = l.row {
                s += row_s(&self.rows[i], rates, held[i].as_ref().filter(|_| on).map_or(&[], |(_, e)| e));
            }
            s += if on == side { 0.0 } else { self.cross_s * self.rows[l.part].calls };
            side = on;
        }
        s + if side { self.cross_s } else { 0.0 }
    }

    /// The items to give up so that device `d` gets `need` bytes back:
    /// the cheapest set that frees enough, solved exactly, not greedily
    /// by worth a byte — greedy evicted a large row where a small one
    /// would do. With links the solve is [`place_chain`]'s, so a part
    /// sent home between two on the device is charged its crossings; a
    /// part that leaves takes its row's experts along. Without links
    /// (or with held rows no link covers) it is the plain knapsack over
    /// the same groups.
    ///
    /// [`place_chain`]: mummu_schedule::choices::place_chain
    #[must_use]
    pub fn shed(&self, rates: &[Rates], held: &Held, d: usize, need: u64) -> Vec<usize> {
        if need == 0 {
            return Vec::new();
        }
        let on_d = |i: usize| held.get(i).and_then(Option::as_ref).filter(|(at, _)| *at == d);
        let bytes_of = |i: usize| on_d(i).map_or(0, |(_, e)| self.rows[i].held(e));
        let total: u64 = (0..self.rows.len()).map(bytes_of).sum();
        let budget = total.saturating_sub(need);
        // Seconds of row `i` with `e` resident; nothing timed, nothing lost.
        let secs = |i: usize, e: &[u16]| {
            // An untimed side is dear, not infinite: the solve needs finite costs.
            let s = if rates.is_empty() { 0.0 } else { row_s(&self.rows[i], rates, e) };
            if s.is_finite() { s } else { 1e6 }
        };
        let covered = |i: usize| self.links.iter().any(|l| l.part == i || l.row == Some(i));
        if !self.links.is_empty() && (0..self.rows.len()).all(|i| on_d(i).is_none() || covered(i)) {
            use mummu_schedule::choices::{ChainItem, Choice, Sided, granule, place_chain};
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut items: Vec<ChainItem> = Vec::new();
            for l in self.links {
                let part_on = held.get(l.part).and_then(Option::as_ref);
                let row_on = l.row.and_then(|r| held.get(r).and_then(Option::as_ref));
                let home_s = secs(l.part, &[]) + l.row.map_or(0.0, |r| secs(r, &[]));
                let freed = bytes_of(l.part) + l.row.map_or(0, bytes_of);
                let mut options = Vec::new();
                // Keep as it is, unless it is already home. A part held on
                // another device is not this solve's to send home.
                if part_on.is_some() || row_on.is_some() {
                    let here = part_on.is_some_and(|(at, _)| *at == d);
                    let keep_s = secs(l.part, part_on.map_or(&[][..], |(_, e)| e))
                        + l.row.map_or(0.0, |r| secs(r, if here { row_on.map_or(&[][..], |(_, e)| e) } else { &[] }));
                    options.push(Sided { choice: Choice { bytes: freed, cost_ms: keep_s * 1e3 }, on_card: part_on.is_some() });
                    if part_on.is_none_or(|(at, _)| *at == d) && row_on.is_none_or(|(at, _)| *at == d) {
                        options.push(Sided { choice: Choice { bytes: 0, cost_ms: home_s * 1e3 + freed as f64 * SHED_EPS_MS }, on_card: false });
                    }
                } else {
                    options.push(Sided { choice: Choice { bytes: 0, cost_ms: home_s * 1e3 }, on_card: false });
                }
                groups.push(std::iter::once(l.part).chain(l.row).filter(|&i| on_d(i).is_some()).collect());
                items.push(ChainItem { name: format!("part {}", l.part), options, switch_ms: self.cross_s * 1e3 });
            }
            // Token ids come from the host and the sampler reads the logits
            // there: both ends of the chain are on it.
            let end = |name: &str| ChainItem { name: name.into(), options: vec![Sided { choice: Choice { bytes: 0, cost_ms: 0.0 }, on_card: false }], switch_ms: self.cross_s * 1e3 };
            let chain: Vec<ChainItem> = std::iter::once(end("ids")).chain(items).chain(std::iter::once(end("logits"))).collect();
            let g = granule(chain.iter().flat_map(|it| it.options.iter().map(|o| o.choice.bytes)), budget, 8192);
            let plan = place_chain(&chain, budget, g);
            return groups.into_iter().zip(&plan.chosen[1..]).filter(|(_, o)| **o == 1).flat_map(|(g, _)| g).collect();
        }
        // Groups: a part with its row, then every other held row alone.
        let mut groups: Vec<(Vec<usize>, u64, f64)> = Vec::new();
        let mut grouped = vec![false; self.rows.len()];
        for l in self.links {
            let all: Vec<usize> = std::iter::once(l.part).chain(l.row).filter(|&i| on_d(i).is_some()).collect();
            if all.is_empty() {
                continue;
            }
            all.iter().for_each(|&i| grouped[i] = true);
            let loss: f64 = all.iter().map(|&i| secs(i, &[]) - secs(i, on_d(i).map_or(&[][..], |(_, e)| e))).sum();
            groups.push((all.clone(), all.iter().map(|&i| bytes_of(i)).sum(), loss));
        }
        for i in 0..self.rows.len() {
            if on_d(i).is_some() && !grouped[i] {
                groups.push((vec![i], bytes_of(i), secs(i, &[]) - secs(i, on_d(i).map_or(&[][..], |(_, e)| e))));
            }
        }
        shed_groups(groups, budget)
    }

    /// The plans worth timing in [`RACED`]'s order:
    /// without those that put the same experts in the same places as an
    /// earlier one, and without the host's when it is predicted slower than
    /// [`HOST_MARGIN`] times the best of the others.
    #[must_use]
    pub fn candidates(&self, rates: &[Rates]) -> Vec<Plan> {
        let mut out: Vec<Plan> = Vec::new();
        for arm in RACED {
            let p = self.solve(arm, rates);
            let far = arm == Arm::Host && out.iter().any(|b| p.predicted_s > b.predicted_s * HOST_MARGIN);
            if !far && out.iter().all(|q| q.rows != p.rows) {
                out.push(p);
            }
        }
        out
    }
}

/// The plan for `rows` in `rooms`: everything when it fits, and then
/// `rates` is never asked; else `arm` at those costs.
pub fn decide(rows: &[Row], rooms: &[u64], arm: Arm, rates: impl FnOnce() -> Vec<Rates>) -> Plan {
    let p = Problem { rows, links: &[], cross_s: 0.0, rooms };
    p.all().unwrap_or_else(|| p.solve(arm, &rates()))
}

/// Tokens the measured use is expected to hold for: what an upload has to be
/// repaid in.
pub const HORIZON: f64 = HALF_LIFE;

/// A move must repay its uploads this many times over: counts are samples,
/// and a tie must not move back and forth.
pub const MOVE_MARGIN: f64 = 2.0;

/// Does going from `held` to `want` repay its uploads at `upload_bps` bytes
/// per second?
#[must_use]
pub fn repays(p: &Problem<'_>, rates: &[Rates], held: &[Option<(usize, Vec<u16>)>], want: &[Option<(usize, Vec<u16>)>], upload_bps: f64) -> bool {
    let rows = p.rows;
    let saves = p.predict(rates, held) - p.predict(rates, want);
    let sent: u64 = want.iter().zip(held).zip(rows).filter(|((w, h), _)| w != h).map(|((w, _), r)| w.as_ref().map_or(0, |(_, e)| r.held(e))).sum();
    upload_bps > 0.0 && saves * HORIZON > MOVE_MARGIN * sent as f64 / upload_bps
}

/// The host-only plan is raced when predicted within this factor of the
/// best: farther off, timing it cannot change the pick.
pub const HOST_MARGIN: f64 = 1.5;

/// All of `r`, at the level that takes the least room.
/// `on`, residents of `row`, with the least used ones replaced by busier
/// experts at home wherever the runs it moves to the device repay the upload
/// ([`MOVE_MARGIN`] over [`HORIZON`]). As many as before, ascending.
#[must_use]
pub fn busier(row: &Row, rates: &Rates, on: &[u16], upload_bps: f64) -> Vec<u16> {
    let hits: f64 = on.iter().map(|&e| row.p(usize::from(e))).sum();
    let miss_s = rates.miss_saving(hits).max(0.0) * HIT_DISCOUNT * row.calls;
    if row.uses.is_none() || miss_s <= 0.0 || upload_bps <= 0.0 {
        return on.to_vec();
    }
    let p = |e: u16| row.p(usize::from(e));
    let mut here = on.to_vec();
    here.sort_by(|&a, &b| p(a).total_cmp(&p(b)).then(b.cmp(&a)));
    let mut home: Vec<u16> = every(row).into_iter().filter(|e| !on.contains(e)).collect();
    home.sort_by(|&a, &b| p(b).total_cmp(&p(a)).then(a.cmp(&b)));
    let needed = MOVE_MARGIN * row.unit_bytes as f64 / upload_bps / (miss_s * HORIZON);
    for (h, e) in here.iter_mut().zip(home) {
        if p(e) - p(*h) <= needed {
            break;
        }
        *h = e;
    }
    here.sort_unstable();
    here
}

fn every(r: &Row) -> Vec<u16> {
    if let Some(l) = r.open().min_by_key(|l| l.bytes) {
        return vec![l.id];
    }
    (0..r.units).map(|e| u16::try_from(e).unwrap_or(u16::MAX)).collect()
}

/// The devices a plan is applied to.
pub trait Devices {
    /// Bytes device `d` can take right now beyond what it holds, its
    /// reserve already out. `None`: nothing will say, so nothing is put.
    fn room(&mut self, d: usize) -> Option<u64>;
    /// Upload `experts` of `row` to `d` and confirm they landed.
    ///
    /// # Errors
    /// They did not: the row must then hold nothing on `d`.
    fn put(&mut self, d: usize, row: usize, experts: &[u16]) -> Result<(), String>;
    /// Drop every expert of `row` from the devices.
    ///
    /// # Errors
    /// Its home could not be read again: it stays where it is.
    fn release(&mut self, row: usize) -> Result<(), String>;
    /// Replace `row`'s residents on `d` by as many others, in place. `false`:
    /// this device cannot, nothing changed.
    fn exchange(&mut self, _d: usize, _row: usize, _experts: &[u16]) -> bool {
        false
    }
    /// Every release is done: hand the memory back before anything arrives.
    fn settle(&mut self) {}
}

/// What is on the devices: per row its device and residents.
pub type Held = Vec<Option<(usize, Vec<u16>)>>;

/// Bring `held` to `want`. Everything leaving goes first; then each row is
/// uploaded only if the room read just before it says it fits. The first
/// row that does not fit, or whose upload is not confirmed, stops the
/// arrivals: it and the rest stay home, which always runs. Returns the
/// reason when it stopped early. A row that cannot leave stays as it is.
///
/// # Errors
/// Never fails as a whole; the `Err` names what stopped the arrivals.
pub fn apply(devs: &mut dyn Devices, rows: &[Row], held: &mut Held, want: &[Option<(usize, Vec<u16>)>]) -> Result<(), String> {
    held.resize(rows.len(), None);
    let (mut left, mut stuck) = (false, None);
    for l in 0..rows.len() {
        if let (Some((d, was)), Some((at, on))) = (&held[l], &want[l])
            && rows[l].units > 1
            && d == at
            && was != on
            && was.len() == on.len()
            && devs.exchange(*at, l, on)
        {
            held[l] = want[l].clone();
        }
        if held[l].is_some() && held[l] != want[l] {
            match devs.release(l) {
                Ok(()) => held[l] = None,
                Err(e) => stuck = Some(format!("row {l} cannot leave: {e}")),
            }
            left = true;
        }
    }
    if left {
        devs.settle();
    }
    for (l, w) in want.iter().enumerate() {
        let Some((d, on)) = w else { continue };
        if held[l].is_some() || on.is_empty() {
            continue;
        }
        let need = rows[l].held(on);
        let room = devs.room(*d).unwrap_or(0);
        if need > room {
            return Err(format!("row {l} needs {need} bytes, device {d} has room for {room}"));
        }
        devs.put(*d, l, on).map_err(|e| format!("row {l}: {e}"))?;
        held[l] = Some((*d, on.clone()));
    }
    stuck.map_or(Ok(()), Err)
}

/// Milliseconds a byte sent home is charged beyond what losing it costs,
/// so ties free the least that is enough and no more.
const SHED_EPS_MS: f64 = 1e-15;

/// The groups to give up so at most `budget` of their bytes stay: the
/// exact knapsack ([`place_choices`]), keep against home, a group's home
/// cost what losing it loses a token plus [`SHED_EPS_MS`] a byte.
///
/// [`place_choices`]: mummu_schedule::choices::place_choices
fn shed_groups(groups: Vec<(Vec<usize>, u64, f64)>, budget: u64) -> Vec<usize> {
    use mummu_schedule::choices::{Choice, Item, granule, place_choices};
    let items: Vec<Item> = groups
        .iter()
        .map(|(g, bytes, loss)| Item {
            name: format!("rows {g:?}"),
            options: vec![Choice { bytes: *bytes, cost_ms: 0.0 }, Choice { bytes: 0, cost_ms: (loss * 1e3).clamp(-1e9, 1e9) + *bytes as f64 * SHED_EPS_MS }],
        })
        .collect();
    let g = granule(groups.iter().map(|x| x.1), budget, 8192);
    let plan = place_choices(&items, budget, g);
    groups.into_iter().zip(plan.chosen).filter(|(_, o)| *o == 1).flat_map(|(g, _)| g.0).collect()
}

/// The rows to give up so that device `d` gets `need` bytes back: the
/// cheapest set that frees enough, solved exactly — greedy by worth a
/// byte evicted a large row where a small one would do.
#[must_use]
pub fn shed(rows: &[Row], rates: &[Rates], held: &Held, d: usize, need: u64) -> Vec<usize> {
    if need == 0 {
        return Vec::new();
    }
    let groups: Vec<(Vec<usize>, u64, f64)> = rows
        .iter()
        .zip(held)
        .enumerate()
        .filter_map(|(l, (r, h))| {
            let (at, e) = h.as_ref()?;
            // Without rates (everything fitted) every byte is worth the same.
            let loss = if rates.is_empty() { 0.0 } else { row_s(r, rates, &[]) - row_s(r, rates, e) };
            (*at == d).then_some((vec![l], r.held(e), loss))
        })
        .collect();
    let total: u64 = groups.iter().map(|x| x.1).sum();
    shed_groups(groups, total.saturating_sub(need))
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

/// Counted tokens that weigh as much as knowing nothing (every expert alike).
/// The experts a few hundred tokens ran are picked and scored on the same
/// tokens, and the next request is about something else: Qwen3.6-35B's parts
/// of rows were planned to catch 59% of the runs after one answer and caught
/// 39% of the later ones, which cost more than the whole rows they replaced.
pub const DOUBT: f64 = 512.0;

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

    /// Expected runs per token of `row`'s experts: the counted ones, drawn
    /// towards every expert alike as far as few tokens were counted
    /// ([`DOUBT`]); `None`: never counted.
    #[must_use]
    pub fn per_token(&self, row: usize) -> Option<Vec<f64>> {
        let t = self.tokens.get(row).copied().filter(|t| *t > 0.0)?;
        let runs = &self.runs[row];
        let alike = runs.iter().sum::<f64>() / t / runs.len().max(1) as f64;
        Some(runs.iter().map(|r| (r + DOUBT * alike) / (t + DOUBT)).collect())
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
        // A resident row 1 ms, a host row 4 ms; a mixed row was timed at
        // 4 ms with no hits and 1.4 ms with all four of its runs hitting.
        Rates { full_s: 1.0e-3, host_s: 4.0e-3, mixed: vec![(0.0, 4.0e-3), (4.0, 1.4e-3)] }
    }

    fn row(units: usize, k: usize) -> Row {
        Row { unit_bytes: MIB, sizes: Vec::new(), units, k, class: 0, calls: 1.0, uses: None, levels: Vec::new() }
    }

    /// Busier experts change places with idle ones, only where it pays, and
    /// a settled row stays as it is.
    #[test]
    fn busier_experts_take_the_idle_ones_places() {
        let r = skewed(16, 4, 4, 0.8, 8);
        let got = busier(&r, &rates(), &[0, 1, 2, 9], 1e10);
        assert_eq!(got, [8, 9, 10, 11], "the hot four are 8 to 11");
        assert_eq!(busier(&r, &rates(), &got, 1e10), got);
        assert_eq!(busier(&r, &rates(), &[0, 1, 2, 9], 1e3), [0, 1, 2, 9], "uploads never repaid");
        assert_eq!(busier(&row(16, 4), &rates(), &[0, 1], 1e10), [0, 1], "nothing counted yet");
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
        puts: usize,
        /// This row's upload fails without a word; the check finds it.
        silent: Option<usize>,
        /// How an in-place swap answers: it lands, it is refused with
        /// nothing changed, or a write fails and the row holds nothing.
        swap: Option<Swap>,
        /// Room left when the releases are done: another program took the
        /// rest between the two stages of a swap.
        shrink: Option<u64>,
    }

    #[derive(Clone, Copy)]
    enum Swap {
        Lands,
        Refused,
        Lost,
    }

    impl Fake {
        fn new(rooms: &[u64], rows: &[Row]) -> Self {
            Self { rooms: rooms.to_vec(), rows: rows.to_vec(), on: vec![None; rows.len()], puts: 0, silent: None, swap: None, shrink: None }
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
        fn release(&mut self, row: usize) -> Result<(), String> {
            self.on[row] = None;
            Ok(())
        }
        fn exchange(&mut self, d: usize, row: usize, experts: &[u16]) -> bool {
            match self.swap {
                Some(Swap::Lands) => {
                    self.on[row] = Some((d, experts.to_vec()));
                    self.check();
                    true
                }
                Some(Swap::Lost) => {
                    self.on[row] = None;
                    false
                }
                _ => false,
            }
        }
        fn settle(&mut self) {
            if let Some(room) = self.shrink.take() {
                self.rooms[0] = room;
            }
        }
    }

    #[test]
    fn everything_fits_is_all_without_a_probe() {
        let rows = vec![row(8, 2); 4];
        let mut probes = 0;
        let mut plan = |room: u64| {
            decide(&rows, &[room], Arm::Mixed, || {
                probes += 1;
                vec![rates()]
            })
        };
        let all = plan(32 * MIB);
        assert_eq!((all.arm, all.whole(&rows)), (Arm::All, 4));
        let less = plan(32 * MIB - 1);
        assert_eq!((less.arm, less.whole(&rows)), (Arm::Mixed, 3), "one byte short");
        assert_eq!(probes, 1, "measured only when something has to stay home");
        let (mut f, mut held) = (Fake::new(&[32 * MIB], &rows), Vec::new());
        apply(&mut f, &rows, &mut held, &all.rows).unwrap();
        apply(&mut f, &rows, &mut held, &all.rows).unwrap();
        assert_eq!(f.puts, 4, "what is there already is not sent again");
    }

    #[test]
    fn uniform_use_takes_whole_rows_and_skewed_use_splits() {
        let room = [32 * MIB]; // 2 of 4 rows
        let even = vec![row(16, 4); 4];
        let p = Problem { rows: &even, links: &[], cross_s: 0.0, rooms: &room };
        let best = &p.candidates(&[rates()])[0];
        assert_eq!((best.whole(&even), best.slots(&even)), (2, 0), "{best:?}");
        // 8 of 16 experts do 98% of the runs of every row.
        let hot = vec![skewed(16, 4, 8, 0.98, 3); 4];
        let p = Problem { rows: &hot, links: &[], cross_s: 0.0, rooms: &room };
        let c = p.candidates(&[rates()]);
        assert_eq!((c[0].whole(&hot), c[0].slots(&hot)), (2, 0), "whole rows until split ones were raced: {:?}", c[0]);
        let split = c.iter().find(|x| x.arm == Arm::Mixed).expect("split rows are raced");
        assert_eq!((split.whole(&hot), split.slots(&hot)), (0, 32), "{split:?}");
        assert!(split.predicted_s < c[0].predicted_s, "a better forecast alone does not split rows");
        let e = &split.rows[0].as_ref().unwrap().1;
        assert_eq!(e, &(3..11).collect::<Vec<u16>>(), "the used ones");
    }

    #[test]
    fn a_plan_never_loses_to_the_host_by_its_own_numbers() {
        // Being mixed costs more than the few hits save.
        let r = Rates { mixed: vec![(0.0, 4.38e-3), (4.0, 3.98e-3)], ..rates() };
        let rows = vec![skewed(16, 4, 4, 0.9, 0); 4];
        let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[8 * MIB] };
        let s = p.solve(Arm::Hot, &[r.clone()]);
        assert_eq!(s.slots(&rows), 0, "a row that does not pay holds nothing: {s:?}");
        assert!(p.candidates(&[r.clone()]).iter().all(|c| c.predicted_s <= 4.0 * r.host_s + 1e-12));
    }

    #[test]
    fn a_longer_context_holds_fewer_experts() {
        let rows = vec![skewed(16, 4, 8, 0.9, 0); 4];
        let held = |room: u64| held_bytes(&Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[room * MIB] }.solve(Arm::Mixed, &[rates()]).rows, &rows, 0);
        assert!(held(20) < held(40));
    }

    #[test]
    fn a_row_only_drafting_runs_waits_for_the_others() {
        let mut rows = vec![row(16, 4); 3];
        rows[0].calls = 0.0;
        let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[32 * MIB] }.solve(Arm::Mixed, &[rates()]);
        assert!(p.rows[0].is_none() && p.whole(&rows) == 2, "{p:?}");
    }

    /// The drafting graph's part is priced as often as drafting runs: at
    /// nothing it gives its room to experts and adds nothing to the
    /// prediction; at every token it wins the room back.
    #[test]
    fn a_drafting_part_waits_for_drafting() {
        let part = |mib: u64, class, calls| Row { unit_bytes: mib * MIB, sizes: Vec::new(), units: 1, k: 1, class, calls, uses: None, levels: Vec::new() };
        // Main part, drafting part, one row of experts; room for the main
        // part and one of the other two.
        let rows = |calls| vec![part(4, 0, 1.0), part(16, 2, calls), row(16, 4)];
        let links = [Link { part: 0, row: Some(2) }, Link { part: 1, row: None }];
        let dear = Rates { host_s: 20.0e-3, ..rates() };
        let plan = |calls| {
            Problem { rows: &rows(calls), links: &links, cross_s: 1.0e-5, rooms: &[20 * MIB] }.solve(Arm::Whole, &[rates(), rates(), dear.clone()])
        };
        let idle = plan(0.0);
        assert!(idle.rows[0].is_some() && idle.rows[1].is_none() && idle.rows[2].is_some(), "{idle:?}");
        // Main part and experts on the card, one crossing in, and the
        // drafting part priced at nothing.
        assert!((idle.predicted_s - 2.01e-3).abs() < 1e-9, "{idle:?}");
        let drafting = plan(1.0);
        assert!(drafting.rows[1].is_some() && drafting.rows[2].is_none(), "{drafting:?}");
    }

    #[test]
    fn a_drafting_part_is_charged_as_often_as_drafting_runs() {
        // A trunk part, its row, and a drafting part with its row: the
        // drafting pair at a quarter of tokens. Each priced once, at its
        // share: charged every token, the drafting graph alone added
        // milliseconds no token paid (Qwen4-35B, 2026-12).
        let part = Row { unit_bytes: MIB, units: 1, k: 1, ..row(1, 1) };
        let mut rows = vec![part.clone(), part, row(16, 4), row(16, 4)];
        rows[1].calls = 0.25;
        rows[3].calls = 0.25;
        let links = [Link { part: 0, row: Some(2) }, Link { part: 1, row: Some(3) }];
        let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[64 * MIB] };
        let held: Held = vec![None; 4];
        // Host prices: part 4 ms + row 4 ms, the drafting pair a quarter.
        assert!((p.predict(&[rates()], &held) - 10.0e-3).abs() < 1e-12, "{}", p.predict(&[rates()], &held));
        rows[1].calls = 0.0;
        rows[3].calls = 0.0;
        let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[64 * MIB] };
        assert!((p.predict(&[rates()], &held) - 8.0e-3).abs() < 1e-12, "unmeasured drafting is not charged");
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
        let first = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &room }.candidates(&[rates()])[0].clone();
        assert_eq!(first.whole(&rows), 1);
        // Counts arrive: the hottest half of both rows beats one whole row,
        // which is still what runs until split rows won a race.
        usage.fold(&counts(0..8), &[200, 200]);
        let rows = to_rows(&usage);
        let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &room };
        let c = p.candidates(&[rates()]);
        assert_eq!((c[0].arm, c[0].whole(&rows)), (Arm::Whole, 1));
        let then = c.iter().find(|p| p.arm == Arm::Mixed).expect("split rows are raced").clone();
        assert!(then.predicted_s < predict(&rows, &[rates()], &first.rows), "use improves the plan");
        assert_eq!(then.slots(&rows), 16);
        let (mut f, mut held) = (Fake::new(&room, &rows), Vec::new());
        apply(&mut f, &rows, &mut held, &then.rows).unwrap();
        // The traffic flips: residency follows within a few half-lives.
        let bps = 10.0 * (1u64 << 30) as f64;
        let mut step = |usage: &mut Usage, hot: std::ops::Range<usize>, extra: u64| {
            let mut c = counts(hot);
            c[0][2] += extra;
            usage.fold(&c, &[200, 200]);
            let rows = to_rows(usage);
            let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &room }.solve(Arm::Mixed, &[rates()]);
            let go = repays(&Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &room }, &[rates()], &held, &p.rows, bps);
            if go {
                apply(&mut f, &rows, &mut held, &p.rows).unwrap();
            }
            (go, held.clone())
        };
        let last = (1..=80).filter(|_| step(&mut usage, 8..16, 0).0).count();
        assert!(last > 0);
        let (_, now) = step(&mut usage, 8..16, 0);
        assert!(now.iter().all(|h| h.as_ref().unwrap().1 == (8..16).collect::<Vec<u16>>()), "{now:?}");
        // A small change moves nothing.
        assert!(!step(&mut usage, 8..16, 3).0);
    }

    #[test]
    fn a_row_never_counted_is_unknown_not_cold() {
        let mut u = Usage::default();
        u.fold(&[vec![0; 4], vec![1; 4]], &[0, 2]);
        assert!(u.per_token(0).is_none() && u.per_token(1).is_some());
        assert!((row(16, 4).p(3) - 0.25).abs() < 1e-12, "every expert alike");
    }

    /// How long a row's experts take at home says nothing of where its part
    /// belongs: whatever they were timed at, the part goes where it is faster.
    #[test]
    fn a_rows_price_at_home_does_not_move_its_part() {
        let part = Row { unit_bytes: MIB, sizes: Vec::new(), units: 1, k: 1, class: 0, calls: 1.0, uses: None, levels: Vec::new() };
        let rows = [part, Row { class: 1, ..row(256, 8) }];
        let links = [Link { part: 0, row: Some(1) }];
        for (card, on) in [(0.09e-3, true), (0.4e-3, false)] {
            for host_s in [0.7e-3, 1.3e-3, 1.9e-3] {
                let rates = [Rates { full_s: card, host_s: 0.3e-3, ..Rates::UNKNOWN }, Rates { full_s: 0.1e-3, host_s, ..Rates::UNKNOWN }];
                // Room for the part, none for the row.
                let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[2 * MIB] };
                let plan = p.solve(Arm::Mixed, &rates);
                assert_eq!(plan.rows[0].is_some(), on, "{card} with experts at {host_s}");
                assert!((plan.predicted_s - card.min(0.3e-3) - host_s).abs() < 1e-9);
            }
        }
    }

    /// A part between two on the card stays there when its row's experts are
    /// at home: that saves less than the two crossings it adds. A run of them
    /// at the end pays those once. Prices of Qwen3.6-35B, whose routing parts
    /// were left at home one by one.
    #[test]
    fn a_part_alone_at_home_pays_its_crossings() {
        let part = |class| Row { unit_bytes: MIB, sizes: Vec::new(), units: 1, k: 1, class, calls: 1.0, uses: None, levels: Vec::new() };
        let rows = [part(0), part(1), part(0), part(1), part(0)];
        let links: Vec<Link> = (0..rows.len()).map(|part| Link { part, row: None }).collect();
        let on = |full_s, host_s| Rates { full_s, host_s, ..Rates::UNKNOWN };
        let rates = [on(0.3e-3, 3e-3), on(0.05e-3, 0.03e-3)];
        let homes = |cross_s| Problem { rows: &rows, links: &links, cross_s, rooms: &[64 * MIB] }.solve(Arm::Mixed, &rates).rows.iter().filter(|h| h.is_none()).count();
        assert_eq!(homes(30e-6), 0);
        assert_eq!(homes(1e-6), 2);
    }

    /// A few hundred tokens' favourites do not break up whole rows; the same
    /// favourites over many tokens do, where a part then costs less. The rates
    /// are Qwen3.6-35B's: a quarter of a row beats whole rows for its bytes
    /// from about six of eight runs on.
    #[test]
    fn parts_of_rows_take_evidence() {
        let (units, k) = (256, 8);
        let r = Rates { full_s: 0.110e-3, host_s: 0.789e-3, mixed: vec![(0.0, 0.9756e-3), (8.0, 0.478e-3)] };
        // A quarter of the experts take 13 of every 16 runs.
        let plan = |tokens: u64| {
            let mut u = Usage::default();
            let runs = |e: usize| if e < units / 4 { tokens * 13 / 128 } else { tokens / 128 };
            u.fold(&vec![(0..units).map(runs).collect(); 4], &[tokens; 4]);
            let rows: Vec<Row> = (0..4).map(|l| Row { uses: u.per_token(l), ..row(units, k) }).collect();
            let sum: f64 = (0..units).map(|e| rows[0].p(e)).sum();
            assert!((sum - k as f64).abs() < 1e-9, "still {k} runs a token: {sum}");
            let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[units as u64 * MIB] }.solve(Arm::Mixed, &[r.clone()]);
            (p.whole(&rows), p.slots(&rows))
        };
        assert_eq!(plan(256), (1, 0), "one answer");
        assert_eq!(plan(1 << 20).0, 0, "a lasting pattern");
    }

    /// Half the whole rows stay whole, the others share their room evenly
    /// and fill it no further; where a part would be smaller than what a
    /// token runs, nothing is split.
    #[test]
    fn rows_that_follow_the_tokens_share_the_room_of_half_the_whole_ones() {
        let rows = vec![row(64, 8); 10];
        let solve = |room: u64, arm| Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[room * MIB] }.solve(arm, &[rates()]);
        let p = solve(4 * 64 + 30, Arm::Fresh);
        assert_eq!((p.arm, p.whole(&rows)), (Arm::Fresh, 2));
        let parts: Vec<usize> = p.rows.iter().flatten().map(|(_, e)| e.len()).filter(|n| *n < 64).collect();
        assert_eq!(parts, [(2 * 64 + 30) / 8; 8]);
        assert!(held_bytes(&p.rows, &rows, 0) <= (4 * 64 + 30) * MIB);
        assert_eq!(solve(40, Arm::Fresh).rows, solve(40, Arm::Whole).rows, "4 of 64 catch less than a token's 8");
    }

    /// The time this thread has computed for: other work on the machine does
    /// not count, as it does on a clock.
    #[cfg(target_os = "linux")]
    fn thread_time() -> std::time::Duration {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: the call only writes the `timespec` it is given.
        assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &raw mut t) }, 0);
        std::time::Duration::new(t.tv_sec.try_into().expect("not negative"), t.tv_nsec.try_into().expect("below a second"))
    }

    #[cfg(not(target_os = "linux"))]
    fn thread_time() -> std::time::Duration {
        static START: std::sync::LazyLock<std::time::Instant> = std::sync::LazyLock::new(std::time::Instant::now);
        START.elapsed()
    }

    /// Any subset that fits, priced by the same costs, is no better than
    /// what the solver returned; 40 rows solve in milliseconds.
    #[test]
    fn forty_rows_solve_fast_and_fill_the_room() {
        let unit = 8 * MIB;
        let rows: Vec<Row> = (0..40).map(|l| Row { unit_bytes: unit, ..skewed(64, 8, 20, 0.6, l) }).collect();
        let r = Rates { full_s: 0.3e-3, host_s: 2.5e-3, mixed: vec![(0.0, 2.5e-3), (8.0, 0.5e-3)] };
        let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[10 << 30] };
        let t = thread_time();
        let plan = p.solve(Arm::Mixed, &[r.clone()]);
        let took = thread_time() - t;
        let used = held_bytes(&plan.rows, &rows, 0);
        assert!(used <= 10 << 30 && used > (10 << 30) - (64 / 16) * unit * 2, "{used}");
        for arm in [Arm::Whole, Arm::Hot, Arm::Host] {
            assert!(plan.predicted_s <= p.solve(arm, &[r.clone()]).predicted_s + 1e-9, "{arm:?}");
        }
        eprintln!("40 rows solved in {took:?}");
        assert!(cfg!(debug_assertions) || took.as_millis() < 100, "{took:?}");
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
                    f.release(l).unwrap();
                    held[l] = None;
                }
            }
            f.rooms.clone_from(&rooms);
            f.check();
            let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &rooms };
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
        let p = Problem { rows: &rows, links: &[], cross_s: 0.0, rooms: &[24 * MIB] };
        let plan = p.solve(Arm::Whole, &[rates()]);
        assert_eq!(plan.whole(&rows), 3);
        let (mut f, mut held) = (Fake::new(&[24 * MIB], &rows), Vec::new());
        f.silent = Some(2);
        let e = apply(&mut f, &rows, &mut held, &plan.rows).unwrap_err();
        assert!(e.contains("row 2"), "{e}");
        assert_eq!(held.iter().filter(|h| h.is_some()).count(), 1, "the one before stays, it and what follows run at home");
    }

    /// A swap is recorded only as the device confirms it: refused, the old
    /// residents are released and the new ones uploaded; lost mid-write,
    /// the row holds nothing until the upload lands; and where that upload
    /// then fails, nothing is recorded as resident.
    #[test]
    fn an_unconfirmed_swap_is_never_recorded_as_done() {
        let rows = vec![row(8, 2); 2];
        let (was, want): (Held, Held) = (vec![Some((0, vec![0, 1])), None], vec![Some((0, vec![2, 3])), None]);
        for swap in [Swap::Lands, Swap::Refused, Swap::Lost] {
            let (mut f, mut held) = (Fake::new(&[16 * MIB], &rows), was.clone());
            f.on.clone_from(&held);
            f.swap = Some(swap);
            apply(&mut f, &rows, &mut held, &want).unwrap();
            assert_eq!(held, want);
            assert_eq!(held, f.on, "held is what the device holds");
        }
        // The write is lost and the upload after it fails too.
        let (mut f, mut held) = (Fake::new(&[16 * MIB], &rows), was);
        f.on.clone_from(&held);
        f.swap = Some(Swap::Lost);
        f.silent = Some(0);
        assert!(apply(&mut f, &rows, &mut held, &want).is_err());
        assert_eq!(held, vec![None, None], "neither the old nor the new residents are recorded");
        assert_eq!(held, f.on);
    }

    /// A failed allocation can fall between the two stages of a swap: the
    /// old row has left, the new one cannot arrive. What is recorded is
    /// neither, the rest stay home, and a later try lands the whole plan.
    #[test]
    fn a_failed_allocation_between_the_stages_of_a_swap_records_neither_side() {
        let rows = vec![row(8, 2); 2];
        let (was, want): (Held, Held) = (vec![Some((0, (0..8).collect())), None], vec![None, Some((0, (0..8).collect()))]);
        // The upload itself fails after the release.
        let (mut f, mut held) = (Fake::new(&[8 * MIB], &rows), was.clone());
        f.on.clone_from(&held);
        f.silent = Some(1);
        assert!(apply(&mut f, &rows, &mut held, &want).is_err());
        assert_eq!(held, vec![None, None]);
        assert_eq!(held, f.on);
        f.silent = None;
        apply(&mut f, &rows, &mut held, &want).unwrap();
        assert_eq!(held, want, "the retry lands it");
        // The room goes between the release and the arrival instead.
        let (mut f, mut held) = (Fake::new(&[8 * MIB], &rows), was);
        f.on.clone_from(&held);
        f.shrink = Some(4 * MIB);
        let e = apply(&mut f, &rows, &mut held, &want).unwrap_err();
        assert!(e.contains("room"), "{e}");
        assert_eq!(held, vec![None, None], "what left is not recorded as back, what could not arrive is not recorded as there");
        assert_eq!(held, f.on);
    }

    #[test]
    fn a_split_row_is_priced_between_its_timed_points() {
        let r = Rates { mixed: Rates::fit(&[(8.0, 1.2), (0.0, 4.0), (4.0, 2.6)]), ..rates() };
        let row = row(16, 8);
        for (h, s) in [(0.0, 4.0), (2.0, 3.3), (4.0, 2.6), (6.0, 1.9), (8.0, 1.2)] {
            assert!((r.partial_s(&row, h) - s).abs() < 1e-9, "{h}: {}", r.partial_s(&row, h));
        }
        // Points at one hit count are taken at their median.
        assert_eq!(Rates::fit(&[(2.0, 1.0), (2.0, 3.0), (2.0, 2.0), (6.0, 0.5)]), [(2.0, 2.0), (6.0, 0.5)]);
    }

    /// Past the balance point more experts on the device slow the row, and
    /// at the balance point a split beats the whole row: both are in the
    /// timed points, so both are in the price.
    #[test]
    fn a_split_row_can_beat_the_whole_and_then_slow_again() {
        let r = Rates { full_s: 1.0, host_s: 4.0, mixed: Rates::fit(&[(0.0, 4.0), (4.0, 0.8), (8.0, 1.2)]) };
        let row = row(16, 8);
        assert!(r.partial_s(&row, 4.0) < r.full_s, "the balance point beats the whole row");
        assert!(r.partial_s(&row, 8.0) > r.partial_s(&row, 4.0), "past it the row slows again");
        assert!(r.miss_saving(2.0) > 0.0 && r.miss_saving(6.0) < 0.0, "a hit stops paying past the balance point");
        // Half the experts resident, half the runs hitting: the plan is
        // priced at the balance point, below the whole row.
        let held = [Some((0, (0..8).collect::<Vec<u16>>()))];
        assert!((predict(&[row], &[r], &held) - 0.8).abs() < 1e-9);
    }

    /// Timed points that turn up again are priced as they stand, not by a
    /// line through them: past the turn more hits make the row slower,
    /// which a line cannot say.
    #[test]
    fn a_split_row_that_slows_down_again_keeps_its_points() {
        let points: Vec<(f64, f64)> = (0..=4).map(|i| { let h = 2.0 * i as f64; (h, 3.0 - 0.3 * h + 0.05 * h * h) }).collect();
        let r = Rates { mixed: Rates::fit(&points), ..rates() };
        let row = row(16, 8);
        assert_eq!(r.mixed, points, "{r:?}");
        for (h, want) in points {
            assert!((r.partial_s(&row, h) - want).abs() < 1e-9, "{h}: {}", r.partial_s(&row, h));
        }
        assert!(r.partial_s(&row, 8.0) > r.partial_s(&row, 4.0), "more on the device, slower");
        assert!(r.miss_saving(0.0) > 0.0 && r.miss_saving(8.0) < 0.0);
        // Points on a line stay the points they were timed at.
        assert_eq!(Rates::fit(&[(0.0, 4.0), (4.0, 2.6), (8.0, 1.2)]), [(0.0, 4.0), (4.0, 2.6), (8.0, 1.2)]);
    }

    /// A partly resident row is priced at the share it keeps as topics
    /// change, not the share it was counted at.
    #[test]
    fn a_partly_resident_row_is_priced_at_a_discounted_share() {
        let rows = vec![skewed(16, 4, 4, 0.87, 0)];
        let held = vec![Some((0, vec![0, 1, 2, 3]))];
        let priced = predict(&rows, &[rates()], &held);
        // Counted hits 3.48 of 4, alike 1: priced at 1 + 0.73/0.87 · 2.48.
        let hits = 1.0 + HIT_DISCOUNT * 2.48;
        let want = (4.0 - 0.65 * hits) * 1e-3;
        assert!((priced - want).abs() < 1e-12, "{priced} against {want}");
        assert!(priced > (4.0 - 0.65 * 3.48) * 1e-3, "dearer than the counted share");
    }

    /// Shedding frees enough at the least loss, exactly: a small row
    /// goes where greedy by worth a byte took the large one.
    #[test]
    fn shedding_takes_the_small_row_that_would_do() {
        let one = |mib: u64, class| Row { unit_bytes: mib * MIB, sizes: Vec::new(), units: 1, k: 1, class, calls: 1.0, uses: None, levels: Vec::new() };
        let rows = vec![one(16, 0), one(8, 1), one(8, 1)];
        let rates = [Rates { full_s: 1e-3, host_s: 2.2e-3, ..Rates::UNKNOWN }, Rates { full_s: 1e-3, host_s: 2e-3, ..Rates::UNKNOWN }];
        let held: Held = vec![Some((0, vec![0])); 3];
        // 8 MiB wanted: the large row loses 1.2 ms, a small one 1.0 ms,
        // though the large is worth less a byte.
        let s = shed(&rows, &rates, &held, 0, 8 * MIB);
        assert!(s == [1] || s == [2], "expected small row 1 or 2, got {s:?}");
        assert!(shed(&rows, &rates, &held, 0, 0).is_empty());
    }

    /// A part sent home between two on the device pays two crossings:
    /// shedding takes an end part instead, though it loses more alone.
    #[test]
    fn shedding_counts_the_crossings_it_makes() {
        let part = |class| Row { unit_bytes: 10 * MIB, sizes: Vec::new(), units: 1, k: 1, class, calls: 1.0, uses: None, levels: Vec::new() };
        let rows = vec![part(0), part(1), part(0)];
        let links: Vec<Link> = (0..3).map(|part| Link { part, row: None }).collect();
        let rates = [Rates { full_s: 0.5e-3, host_s: 3e-3, ..Rates::UNKNOWN }, Rates { full_s: 0.5e-3, host_s: 2.9e-3, ..Rates::UNKNOWN }];
        let held: Held = vec![Some((0, vec![0])); 3];
        let p = Problem { rows: &rows, links: &links, cross_s: 1e-3, rooms: &[20 * MIB] };
        let out = p.shed(&rates, &held, 0, 10 * MIB);
        assert_eq!(out.len(), 1);
        assert_ne!(out[0], 1, "the middle part would add two crossings: {out:?}");
        // Without crossings to pay, the middle is the cheapest to lose.
        let p = Problem { cross_s: 0.0, ..p };
        assert_eq!(p.shed(&rates, &held, 0, 10 * MIB), [1]);
    }

    /// Four steps of a trunk: parts 0..4 of one unit, the last two routing
    /// to pool rows 4 and 5.
    fn trunk(part_mib: u64) -> (Vec<Row>, Vec<Link>, Vec<Rates>) {
        let part = Row { unit_bytes: part_mib * MIB, sizes: Vec::new(), units: 1, k: 1, class: 1, calls: 1.0, uses: None, levels: Vec::new() };
        let mut rows = vec![part; 4];
        rows[2].class = 2;
        rows[3].class = 2;
        rows.extend(vec![row(16, 4); 2]);
        let links = (0..4).map(|p| Link { part: p, row: (p >= 2).then_some(p + 2) }).collect();
        let dense = Rates { full_s: 0.5e-3, host_s: 3.0e-3, ..Rates::UNKNOWN };
        let routed = Rates { full_s: 0.2e-3, host_s: 5.0e-3, ..Rates::UNKNOWN };
        (rows, links, vec![rates(), dense, routed])
    }

    /// The trunk spills like rows do: whole when it fits, in one run when it
    /// does not, and experts only where their router is.
    #[test]
    fn a_trunk_that_does_not_fit_spills_in_one_run() {
        let (rows, links, rates) = trunk(10);
        let solve = |mib: u64, cross_s: f64| {
            let room = [mib * MIB];
            Problem { rows: &rows, links: &links, cross_s, rooms: &room }.solve(Arm::Mixed, &rates)
        };
        let full = solve(72, 0.1e-3);
        assert!(full.rows.iter().all(Option::is_some), "{full:?}");
        for mib in 0..72 {
            let p = solve(mib, 0.1e-3);
            assert!(held_bytes(&p.rows, &rows, 0) <= mib * MIB);
            assert!(links.iter().all(|l| l.row.is_none_or(|r| p.rows[r].is_none() || p.rows[l.part].is_some())), "{mib}: {p:?}");
            let on: Vec<bool> = links.iter().map(|l| p.rows[l.part].is_some()).collect();
            assert!(on.windows(2).filter(|w| w[0] != w[1]).count() <= 2, "{mib}: {on:?}");
            let q = Problem { rows: &rows, links: &links, cross_s: 0.1e-3, rooms: &[mib * MIB] };
            assert!((q.predict(&rates, &p.rows) - p.predicted_s).abs() < 1e-9, "{mib}");
        }
        assert!(solve(9, 0.1e-3).rows.iter().all(Option::is_none));
        // The arm that keeps the trunk together does so whatever parts cost.
        let room = [45 * MIB];
        let slow = vec![rates[0].clone(), Rates { full_s: 9e-3, ..rates[1].clone() }, rates[2].clone()];
        let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &room };
        assert!(p.solve(Arm::Trunk, &slow).rows[..4].iter().all(Option::is_some));
        assert!(p.solve(Arm::Mixed, &slow).rows[..2].iter().all(Option::is_none));
        // Crossing costs more than the card saves: everything stays home.
        assert!(solve(20, 1.0).rows.iter().all(Option::is_none));
        // Nothing of the trunk was timed on the device: nothing goes.
        let blind = vec![rates[0].clone(), Rates { host_s: 1.0, ..Rates::UNKNOWN }, Rates { host_s: 1.0, ..Rates::UNKNOWN }];
        let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[72 * MIB] }.solve(Arm::Mixed, &blind);
        assert!(p.rows.iter().all(Option::is_none));
    }

    #[test]
    fn a_part_that_leaves_takes_its_experts() {
        let (rows, links, rates) = trunk(10);
        let room = [72 * MIB];
        let p = Problem { rows: &rows, links: &links, cross_s: 0.1e-3, rooms: &room };
        let held = p.solve(Arm::Mixed, &rates).rows;
        for need in 1..72 {
            let out = p.shed(&rates, &held, 0, need * MIB);
            assert!(links.iter().all(|l| l.row.is_none_or(|r| !out.contains(&l.part) || out.contains(&r))), "{need}: {out:?}");
        }
    }

    #[test]
    fn what_could_not_be_timed_is_asked_for_again() {
        assert!(rates().complete(16));
        assert!(!Rates { full_s: f64::MAX, ..rates() }.complete(16));
        assert!(!Rates { mixed: Vec::new(), ..rates() }.complete(16));
        assert!(Rates { mixed: Vec::new(), ..rates() }.complete(1));
    }

    /// Parts whose file stores them at two precisions: the solve picks the
    /// level with the device. All of it at the better one when there is room
    /// and it costs nothing, some at the lower one when that is what lets
    /// more of it be there; at home the faster level, a tie to the better.
    #[test]
    fn a_part_is_placed_at_the_level_that_pays() {
        // Per part: Q8 of 10 MiB or Q4 of 5, each with its own costs.
        let rows: Vec<Row> = (0..4)
            .map(|_| Row {
                unit_bytes: 0,
                sizes: Vec::new(),
                units: 1,
                k: 1,
                class: 0,
                calls: 1.0,
                uses: None,
                levels: vec![Level { id: 1, bytes: 10 * MIB, class: 0, open: true }, Level { id: 2, bytes: 5 * MIB, class: 1, open: true }],
            })
            .collect();
        let links: Vec<Link> = (0..4).map(|part| Link { part, row: None }).collect();
        let level = |full: f64, host: f64| Rates { full_s: full, host_s: host, ..Rates::UNKNOWN };
        let at = |mib: u64, rates: &[Rates]| -> Vec<Option<u16>> {
            let p = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[mib * MIB] }.solve(Arm::Mixed, rates);
            assert!(held_bytes(&p.rows, &rows, 0) <= mib * MIB);
            p.rows.iter().map(|h| h.as_ref().map(|(_, e)| e[0])).collect()
        };
        // As fast at either level on the device: the better one while there
        // is room, and only as many at the lower one as the room asks for.
        let tie = [level(1.0e-3, 9.0e-3), level(1.0e-3, 5.0e-3)];
        assert_eq!(at(40, &tie), [Some(1); 4]);
        let some = at(30, &tie);
        assert_eq!((some.iter().filter(|x| **x == Some(1)).count(), some.iter().filter(|x| **x == Some(2)).count()), (2, 2), "{some:?}");
        assert_eq!(at(20, &tie), [Some(2); 4]);
        assert_eq!(rows[0].home_level(&tie).unwrap().id, 2);
        // Everything fits at the least bytes: that is the unmeasured plan.
        let all = Problem { rows: &rows, links: &links, cross_s: 0.0, rooms: &[20 * MIB] }.all().unwrap();
        assert!(all.rows.iter().all(|h| h.as_ref().unwrap().1 == [2]));
        // A lower level twice as fast is taken with room for either; one
        // within the margin is not.
        assert_eq!(at(40, &[level(2.0e-3, 9.0e-3), level(1.0e-3, 9.0e-3)]), [Some(2); 4]);
        assert_eq!(at(40, &[level(1.0e-3, 9.0e-3), level(0.98e-3, 8.9e-3)]), [Some(1); 4]);
        assert_eq!(rows[0].home_level(&[level(1.0, 9.0e-3), level(1.0, 8.9e-3)]).unwrap().id, 1);
    }
}
