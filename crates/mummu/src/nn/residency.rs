//! Pool rows on a device: a row's experts, whole or in part, as slots of
//! one upload per projection ([`RowBank`]).
//!
//! The pool's units keep their home on the host; a bank is a copy that
//! serves in their place ([`ExpertPool::get`]) while the row holds one.
//! [`ExpertPool::set_resident`] is the only way experts reach a device, and
//! [`crate::onboard::place`] its only caller outside tests. A row whose
//! every routed expert is resident, in order, runs the whole-row grouped
//! kernels with the routing on the device ([`ExpertPool::run_routed_device`]);
//! a partial one is routed on the host, its residents run in one grouped
//! launch while the host computes the rest, and the two sums are added.

use std::sync::{Arc, PoisonError, RwLock};
use std::sync::atomic::Ordering;

use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use super::fresh::Swap;
use super::kquant::SiteGuard;
use super::kquant_gpu::GpuBank;
use super::Activation;
use super::moe::{Choice, DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};
use super::packed_gpu::{PackedBank, PackedCopy, route_of};

/// Who is in a bank.
struct Members {
    /// Expert → slot.
    slot_of: Vec<Option<u16>>,
    /// Slot → what runs it there.
    slots: Vec<Arc<dyn ExpertExec>>,
}

/// Some of a row's experts on one device.
pub struct RowBank {
    device: Device,
    /// Changed by [`ExpertPool::exchange`] alone, between steps.
    members: RwLock<Members>,
    /// [`Members::slot_of`] on the device, `[1, experts]` u32: the slot plus
    /// one, 0 for an expert at home; in a bank of experts end to end every
    /// expert there has its own number plus one, which is how those go by
    /// ([`Self::launch`]). For both kinds of bank that run launches.
    table: Option<Tensor<2, Int>>,
    /// The experts end to end, when their file has them so.
    packed: Option<Arc<PackedBank>>,
    /// The three projections' stacked blocks, when the experts are native
    /// k-quants: one launch reads any slot.
    banks: Option<[Arc<GpuBank>; 3]>,
    /// Of every expert's gate.
    act: Activation,
    bytes: u64,
}

impl RowBank {
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// `expert`'s slot.
    #[must_use]
    pub fn slot(&self, expert: usize) -> Option<usize> {
        self.members().slot_of.get(expert).copied().flatten().map(usize::from)
    }

    fn members(&self) -> std::sync::RwLockReadGuard<'_, Members> {
        self.members.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Every expert's slot, on the device ([`Self::table`]'s field): stays
    /// this buffer when experts are exchanged.
    #[must_use]
    pub const fn table(&self) -> Option<&Tensor<2, Int>> {
        self.table.as_ref()
    }

    /// The resident copy of `expert`.
    #[must_use]
    pub fn get(&self, expert: usize) -> Option<Arc<dyn ExpertExec>> {
        let m = self.members();
        m.slot_of.get(expert).copied().flatten().map(|s| Arc::clone(&m.slots[usize::from(s)]))
    }

    /// Experts held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members().slots.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members().slots.is_empty()
    }

    /// Device bytes held.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Resident experts, ascending.
    #[must_use]
    pub fn experts(&self) -> Vec<u16> {
        self.members().slot_of.iter().enumerate().filter(|(_, s)| s.is_some()).filter_map(|(e, _)| u16::try_from(e).ok()).collect()
    }

    /// Slot `e` holds expert `e` for all of them: a device-made route's ids
    /// are slot ids.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.members().slot_of.iter().enumerate().all(|(e, s)| s.map(usize::from) == Some(e))
    }

    /// The activation of its experts' gates: whatever runs its blocks takes
    /// it along.
    #[must_use]
    pub const fn act(&self) -> Activation {
        self.act
    }

    /// The experts end to end, when they lie so.
    #[must_use]
    pub const fn packed(&self) -> Option<&Arc<PackedBank>> {
        self.packed.as_ref()
    }

    /// Does it run a route made on its device ([`Self::launch`])?
    #[must_use]
    pub fn launches(&self) -> bool {
        self.packed.is_some() || self.native().is_some()
    }

    /// `Σ w · expert(x)` over the experts `route` names, `k` weights and then
    /// `k` ids a row of `x`: an id is what [`Self::table`] has for an expert,
    /// less one, which in a [`Self::whole`] bank is the expert itself.
    #[must_use]
    pub fn launch(&self, x: Tensor<2>, route: &Tensor<2>, k: usize) -> Option<Tensor<2>> {
        if let Some(p) = &self.packed {
            return Some(p.run(x, route));
        }
        let [g, u, d] = self.native()?;
        super::kquant_gpu::moe_swiglu(g, u, d, self.act, x, route, k)
    }

    /// [`Self::table`] as the experts lie now.
    fn table_now(&self) -> Tensor<2, Int> {
        table_of(&self.members().slot_of, self.packed.is_some(), &self.device)
    }

    /// Start telling the device who is where; done when these are.
    fn tell(&self) -> Vec<Tensor<1>> {
        let mut done: Vec<_> = self.table.iter().map(|t| super::kquant_gpu::write_rows(t, self.table_now(), 0)).collect();
        done.extend(self.packed.iter().map(|p| p.own(&self.members().slot_of)));
        done
    }

    /// May expert `e` be written over the one in `slot`?
    fn takes(&self, slot: usize, e: usize) -> bool {
        match &self.packed {
            Some(p) => p.fits(slot, e),
            None => self.native().is_some(),
        }
    }

    /// The stacked blocks, while the experts run at the file's precision and
    /// the grouped kernels have their gates' activation.
    #[must_use]
    pub fn native(&self) -> Option<&[Arc<GpuBank>; 3]> {
        self.banks.as_ref().filter(|_| super::kquant_gpu::gates(self.act)).filter(|_| self.members().slots.first().and_then(|x| x.kquant_sites()).is_some_and(|s| s.iter().all(|x| x.is_native())))
    }
}

impl std::fmt::Debug for RowBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RowBank({} of {} on {:?})", self.len(), self.members().slot_of.len(), self.device)
    }
}

/// Experts on their way into the slots of others
/// ([`ExpertPool::exchange_later`]): nobody serves from those until it is
/// given back there. Dropped instead, its rows must be brought home.
pub struct Sent {
    rows: Vec<SentRow>,
    done: Vec<Tensor<1>>,
}

impl std::fmt::Debug for Sent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sent({:?})", self.coming().collect::<Vec<_>>())
    }
}

struct SentRow {
    layer: usize,
    bank: Arc<RowBank>,
    /// Expert, its slot, and what runs it there.
    arriving: Vec<(u16, u16, Arc<dyn ExpertExec>)>,
}

impl Sent {
    /// Experts on their way.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.iter().map(|r| r.arriving.len()).sum()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Each with its row.
    pub fn coming(&self) -> impl Iterator<Item = (usize, u16)> + '_ {
        self.rows.iter().flat_map(|r| r.arriving.iter().map(|a| (r.layer, a.0)))
    }

    /// The rows they go to.
    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows.iter().map(|r| r.layer)
    }
}

/// Decode pieces queued on the card against a pool's banks while the host
/// is still queueing the step that holds them: a split layer's route read
/// and residents are queued before the host has read the route, decided
/// which experts are away and written their sum, and the pieces behind it
/// are queued as that sum lands. An exchange in that window would change
/// who is resident under a route already made — the card would run one set
/// of experts, the host would cover another — so
/// [`ExpertPool::exchange`] and [`ExpertPool::exchange_later`] defer while
/// the count stands. Between steps nothing is held: an exchange then is
/// ordered behind whatever the card still has by the stream and by the
/// confirmed table write both paths make before any byte is written over.
#[derive(Clone, Default)]
pub struct QueuedPieces(std::sync::Arc<std::sync::atomic::AtomicUsize>);

/// One step's pieces being queued ([`QueuedPieces`]): dropped however the
/// step leaves, panic included, so a failed step never bars exchanges for
/// good.
#[must_use]
pub struct QueuedGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl QueuedPieces {
    fn begin(&self) -> QueuedGuard {
        self.0.fetch_add(1, Ordering::AcqRel);
        QueuedGuard(std::sync::Arc::clone(&self.0))
    }

    fn any(&self) -> bool {
        self.0.load(Ordering::Acquire) > 0
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Wait for writes of [`super::kquant_gpu::write_rows`].
fn confirmed(done: Vec<Tensor<1>>) -> Result<(), String> {
    if done.is_empty() {
        return Ok(());
    }
    let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Tensor::cat(done, 0).try_into_data()));
    let d = read.map_err(|_| "the device failed".to_string())?.map_err(|e| format!("{e:?}"))?;
    let missing = d.iter::<f32>().filter(|v| *v != 1.0).count();
    if missing == 0 { Ok(()) } else { Err(format!("{missing} writes did not land")) }
}

/// Take the copies of `rows` off their device after a write to them failed,
/// unless a row has been given another bank since.
fn lose<'a>(pool: &ExpertPool, lost: &mut Vec<usize>, rows: impl Iterator<Item = (usize, &'a Arc<RowBank>)>, why: &str) {
    for (l, bank) in rows.filter(|(l, _)| !lost.contains(l)).collect::<Vec<_>>() {
        if pool.bank(l).is_some_and(|b| Arc::ptr_eq(&b, bank)) {
            eprintln!("[mummu] experts could not change places in row {l} ({why}): the row runs at home");
            let _ = pool.set_resident(l, &[], &bank.device);
            lost.push(l);
        }
    }
}

/// [`RowBank::table`] of `slot_of`, `packed`: of experts end to end.
fn table_of(slot_of: &[Option<u16>], packed: bool, device: &Device) -> Tensor<2, Int> {
    let v: Vec<u32> = (0u32..).zip(slot_of).map(|(e, s)| s.map_or(0, |s| if packed { e } else { u32::from(s) } + 1)).collect();
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [1, n]), (device, DType::U32))
}

/// How far the tiles of a prompt may round on `bank` (0: they may not run):
/// they round as those a single expert may pick, under the same judged switch
/// ([`crate::flex::switches::lossy_prefill`]).
fn tiles_level(bank: &RowBank) -> u32 {
    let level = u32::from(crate::flex::switches::lossy_prefill());
    if level > 0 && bank.native().is_some() && super::tile_gpu::supported(&bank.device) { level } else { 0 }
}

/// What a race over a prompt of `rows` tokens through `bank` depends on.
fn prompt_shape(kernel: &'static str, bank: &RowBank, banks: &[Arc<GpuBank>; 3], tokens: usize, experts: usize, level: u32) -> super::launch::Shape {
    let ((_, cg, wide, inp), (_, cu, ..), (_, cd, ..)) = (banks[0].parts(), banks[1].parts(), banks[2].parts());
    super::launch::Shape {
        kernel,
        device: format!("{:?}", bank.device),
        dims: [inp, wide, (cg | cu << 4 | cd << 8) as usize, tokens.next_power_of_two(), experts.next_power_of_two(), level as usize, 0, 0],
    }
}

/// Times `arms`, holding each result until the device is through: a fusion
/// backend may drop work whose result nobody has.
fn race_prompt(t: &super::launch::Timer<'_>, device: &Device, arms: &[u32], what: &str, run: &dyn Fn(u32) -> Tensor<2>) -> Option<(super::launch::Config, f64)> {
    let held = std::cell::RefCell::new(None);
    let best = t.fastest(arms.iter().map(|&a| [a, 0, 0]), 1, &|c| *held.borrow_mut() = Some(run(c[0])), &|| {
        let _ = Device::sync(device);
    })?;
    if crate::auto::trace_on() {
        eprintln!("[mummu] {what}: arm {} of {arms:?} {:.3} ms", best.0[0], best.1);
    }
    Some(best)
}

/// A prompt's tokens `xt` through their routed experts (`execs[i]` is
/// `active[i]`'s), `[bt, h]`: expert by expert
/// ([`ExpertPool::run_each_resident`]), or, where they are one stack of
/// native blocks, all of them in the same launches
/// ([`super::moe_tiles_gpu`]). Raced per shape and size of the runs.
pub(super) fn prompt_rows(bank: Option<&RowBank>, xt: &Tensor<2>, active: &[Routed<'_>], execs: &[Arc<dyn ExpertExec>]) -> Tensor<2> {
    use super::launch::Later;
    type Owned = Vec<(usize, (Vec<i32>, Vec<f32>))>;
    fn run(arm: u32, slots: &[u32], banks: &[Arc<GpuBank>; 3], act: Activation, active: &[Routed<'_>], execs: &[Arc<dyn ExpertExec>], xt: &Tensor<2>) -> Tensor<2> {
        use super::tile_gpu::Cores;
        let grouped = Cores::of(arm).map(|cores| {
            let _s = crate::prof::scope("moe.tiles");
            let active: Vec<_> = slots.iter().copied().zip(active.iter().map(|a| a.1)).collect();
            let plan = super::moe_tiles_gpu::Plan::of(&active, xt.dims()[0], &xt.device());
            super::moe_tiles_gpu::experts(xt.clone(), [&banks[0], &banks[1], &banks[2]], act, &plan, cores)
        });
        grouped.flatten().unwrap_or_else(|| ExpertPool::run_each_resident(xt, active, execs))
    }
    let slots = |b: &RowBank| active.iter().map(|(e, _)| b.slot(*e).and_then(|s| u32::try_from(s).ok())).collect::<Option<Vec<u32>>>();
    let Some((bank, banks, level, slots)) = bank.and_then(|b| Some((b, b.native()?, tiles_level(b), slots(b)?))).filter(|b| b.2 > 0) else {
        return ExpertPool::run_each_resident(xt, active, execs);
    };
    let act = bank.act();
    // The arm that rounds most is what the switch's judge has to see.
    if crate::flex::switches::half_prefill_forced() {
        return run(level, &slots, banks, act, active, execs, xt);
    }
    let arms: Vec<u32> = (0..=level).rev().collect();
    let shape = prompt_shape("kq-moe-prefill-v3", bank, banks, xt.dims()[0], active.len(), level);
    let now = |t: &super::launch::Timer<'_>| race_prompt(t, &bank.device, &arms, "a prompt's experts, tiles or one by one", &|a| run(a, &slots, banks, act, active, execs, xt));
    let (c, _) = super::launch::pick(&shape, || [level, 0, 0], &now, || {
        // A waiting race keeps no weight alive.
        let weak = (banks.each_ref().map(Arc::downgrade), execs.iter().map(Arc::downgrade).collect::<Vec<_>>());
        let active: Owned = active.iter().map(|(e, r)| (*e, (*r).clone())).collect();
        let (slots, arms, device, dims) = (slots.clone(), arms.clone(), bank.device.clone(), xt.dims());
        let rows: usize = active.iter().map(|a| a.1.0.len()).sum();
        let wide = banks[0].out();
        Later {
            bytes: (rows * (3 * wide + 3 * dims[1]) * 4) as u64,
            long: false,
            race: Box::new(move |t| {
                let banks = [weak.0[0].upgrade()?, weak.0[1].upgrade()?, weak.0[2].upgrade()?];
                let execs = weak.1.iter().map(std::sync::Weak::upgrade).collect::<Option<Vec<_>>>()?;
                let active: Vec<Routed<'_>> = active.iter().map(|(e, r)| (*e, r)).collect();
                let xt = Tensor::ones(dims, (&device, crate::backend::float_dtype(&device)));
                race_prompt(t, &device, &arms, "a prompt's experts, tiles or one by one", &|a| run(a, &slots, &banks, act, &active, &execs, &xt))
            }),
        }
    });
    run(c[0], &slots, banks, act, active, execs, xt)
}

/// A prompt's tokens through a row that lies whole and in order on their
/// card, routed there: the host reads nothing back. The rows each expert got
/// come along ([`super::moe_tiles_gpu::Plan::counts`]). `None`: the row or
/// the card is not of that kind, or the route by the host measured faster.
fn prompt_on_card(bank: &Arc<RowBank>, choice: Choice<'_>, xt: &Tensor<2>) -> Option<(Tensor<2>, Tensor<1, Int>)> {
    use super::launch::{Later, Timer};
    use super::tile_gpu::Cores;
    fn card(bank: &RowBank, choice: Choice<'_>, xt: &Tensor<2>, cores: Cores) -> Option<(Tensor<2>, Tensor<1, Int>)> {
        let [g, u, d] = bank.native()?;
        let plan = {
            let _s = crate::prof::scope("moe.route");
            super::moe_tiles_gpu::route_plan(choice.on_card(xt), bank.len())
        };
        let _s = crate::prof::scope("moe.tiles");
        Some((super::moe_tiles_gpu::experts(xt.clone(), [g, u, d], bank.act(), &plan, cores)?, plan.counts()))
    }
    /// The layer as the host routes it.
    fn host(bank: &RowBank, choice: Choice<'_>, xt: &Tensor<2>) -> Tensor<2> {
        let routing = choice.read(xt, bank.len());
        let active: Vec<Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, r)| !r.0.is_empty()).collect();
        let execs: Vec<_> = active.iter().map(|(e, _)| bank.get(*e).expect("the row is whole")).collect();
        prompt_rows(Some(bank), xt, &active, &execs)
    }
    /// Arm 0 routes on the host; the others are the tiles' levels.
    fn race(t: &Timer<'_>, arms: &[u32], bank: &RowBank, choice: Choice<'_>, xt: &Tensor<2>) -> Option<(super::launch::Config, f64)> {
        race_prompt(t, &bank.device, arms, "a prompt's experts routed by the host, or on the card by tiles", &|a| {
            Cores::of(a).and_then(|cores| card(bank, choice.clone(), xt, cores)).map_or_else(|| host(bank, choice.clone(), xt), |y| y.0)
        })
    }
    let level = tiles_level(bank);
    if level == 0 || !bank.whole() || bank.device != xt.device() {
        return None;
    }
    let banks = bank.native()?;
    let [tokens, hidden] = xt.dims();
    if crate::flex::switches::half_prefill_forced() {
        return card(bank, choice, xt, Cores::of(level)?);
    }
    let arms: Vec<u32> = (0..=level).rev().collect();
    let k = choice.k();
    // A made choice costs neither arm a router.
    let kernel = if matches!(choice, Choice::Made(_)) { "moe-prompt-made-v1" } else { "moe-prompt-route-v2" };
    let shape = prompt_shape(kernel, bank, banks, tokens, k, level);
    let (c, _) = super::launch::pick(&shape, || [level, 0, 0], &|t| race(t, &arms, bank, choice.clone(), xt), || {
        let router = if let Choice::Router { router, shares, score, bias, .. } = &choice { Some(((*router).clone(), *shares, *score, bias.clone())) } else { None };
        let (bank, device, arms) = (Arc::downgrade(bank), bank.device.clone(), arms.clone());
        Later {
            bytes: (tokens * k * (3 * banks[0].out() + 3 * hidden) * 4) as u64,
            long: false,
            race: Box::new(move |t| {
                let bank = bank.upgrade()?;
                // Rows that differ, for a route that spreads.
                let mut seed = 1u32;
                let v: Vec<f32> = (0..tokens * hidden)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / 8_388_608.0 - 1.0
                    })
                    .collect();
                let xt = Tensor::from_data(TensorData::new(v, [tokens, hidden]), (&device, crate::backend::float_dtype(&device)));
                let made = made_up(tokens, bank.len(), k, tokens, &device);
                let choice = router.as_ref().map_or(Choice::Made(&made), |(router, shares, score, bias)| Choice::Router { router, k, shares: *shares, score: *score, bias: bias.clone() });
                race(t, &arms, &bank, choice, &xt)
            }),
        }
    });
    card(bank, choice, xt, Cores::of(c[0])?)
}

/// A choice for `rows` rows that no router made, spread over `n` experts: what
/// a layer that follows another's is timed with.
pub(crate) fn made_up(rows: usize, n: usize, k: usize, seed: usize, device: &Device) -> Tensor<2> {
    let k = k.min(n);
    let v: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let from = seed.wrapping_add(r).wrapping_mul(2_654_435_761) >> 7;
            let weight = 1.0 / mummu_num::f32_from_usize(k);
            (0..k).map(move |_| weight).chain((0..k).map(move |s| mummu_num::f32_from_usize((from + s) % n)))
        })
        .collect();
    Tensor::from_data(TensorData::new(v, [rows, 2 * k]), (device, DType::F32))
}

/// The activation `homes`, experts of one row, have in common.
fn act_of(homes: &[Arc<dyn ExpertExec>]) -> Result<Activation, String> {
    let act = homes.first().and_then(|h| h.act()).ok_or("an expert without a gate cannot be copied to a device")?;
    if homes.iter().all(|h| h.act() == Some(act)) { Ok(act) } else { Err("experts of one row differ in their gates' activation".into()) }
}

/// One routed expert of a layer call: its index and `(rows, weights)`.
pub(super) type Routed<'a> = (usize, &'a (Vec<i32>, Vec<f32>));

impl ExpertPool {
    /// The experts `layer` routes to.
    #[must_use]
    pub fn routed_len(&self, layer: usize) -> usize {
        self.row_len(layer)
    }

    /// Say how much of a card's memory is kept for prompts (0: all that is
    /// free).
    pub(crate) fn keep_for_prompts(&self, bytes: u64) {
        self.kept.store(bytes, Ordering::Relaxed);
    }

    /// Bytes a prompt may still take on `device`: of what is kept for it, the
    /// part it does not use yet. Taking what is free beyond that would be
    /// measured as what prompts need, and the next plan would keep it empty
    /// at the cost of weights.
    fn prompt_room(&self, device: &Device) -> Option<u64> {
        let free = crate::vram::available_on(device)?;
        match (self.kept.load(Ordering::Relaxed), crate::backend::transient_in_use(device)) {
            (0, _) | (_, None) => Some(free),
            (kept, Some(used)) => Some(free.min(kept.saturating_sub(used))),
        }
    }

    /// Tokens of a prompt that go through `layer`'s experts at once on
    /// `device`: what half of [`Self::prompt_room`] holds of their routed
    /// rows, `k` a token. Through the tiles those are the experts' f16
    /// activations and answers; expert by expert the rows are gathered too.
    #[must_use]
    pub fn prompt_batch(&self, layer: usize, k: usize, device: &Device) -> usize {
        let home = self.home(layer, 0);
        let free = || self.prompt_room(device).map_or(0, |m| m / 2);
        if let Some((row, _)) = home.packed() {
            // Every unit there is, for each token, whoever it goes to.
            let [units, hidden] = row.shape();
            let token = 4 * (3 * units + 4 * hidden + 2 * k + self.routed_len(layer));
            return usize::try_from(free() / token as u64).unwrap_or(usize::MAX);
        }
        let (wide, hidden) = home.kquant_sites().map_or((0, 0), |s| s[0].shape());
        let row = if crate::flex::switches::lossy_prefill() > 0 { 2 * (wide + hidden) } else { 4 * (3 * wide + 2 * hidden) };
        // The layer's own rows in and out, and the router's logits.
        let token = k * row + 4 * (4 * hidden + self.routed_len(layer));
        usize::try_from(free() / token.max(1) as u64).unwrap_or(usize::MAX)
    }

    /// `layer`'s resident experts, if any.
    #[must_use]
    pub fn bank(&self, layer: usize) -> Option<Arc<RowBank>> {
        self.banks.get(layer)?.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Device bytes the routed experts of `layer` take on an accelerator, one
    /// with another.
    #[must_use]
    pub fn unit_device_bytes(&self, layer: usize) -> u64 {
        let n = self.row_len(layer) as u64;
        self.expert_device_bytes(layer).iter().sum::<u64>().checked_div(n).unwrap_or(0)
    }

    /// Device bytes of each routed expert of `layer`.
    #[must_use]
    pub fn expert_device_bytes(&self, layer: usize) -> Vec<u64> {
        (0..self.row_len(layer)).map(|e| self.home(layer, e).device_bytes()).collect()
    }

    /// Put `experts` of `layer` on `device`, replacing whatever the row held
    /// there: the old copy is dropped first (it is only a copy), so the row
    /// never holds two. The upload is confirmed before anything serves from
    /// it. An empty list just drops the row's copy.
    ///
    /// # Errors
    /// The upload did not land: the row then runs from home.
    pub fn set_resident(&self, layer: usize, experts: &[u16], device: &Device) -> Result<(), String> {
        let cell = self.banks.get(layer).ok_or_else(|| format!("no pool row {layer}"))?;
        self.moves.fetch_add(1, Ordering::Release);
        *cell.write().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        if experts.is_empty() {
            return Ok(());
        }
        let bank = self.build_bank(layer, experts, device)?;
        *cell.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(bank));
        Ok(())
    }

    /// Pieces of a decode step are being queued against this pool's banks
    /// until the guard is dropped: no expert changes places meanwhile
    /// ([`QueuedPieces`]). Held for the whole host side of a step recorded
    /// in parts, and while a row is timed as such a step runs it.
    pub fn queueing_pieces(&self) -> QueuedGuard {
        self.queued.begin()
    }

    /// Are pieces queued against this pool's banks now
    /// ([`Self::queueing_pieces`])?
    #[must_use]
    pub fn pieces_queued(&self) -> bool {
        self.queued.any()
    }

    /// Make `experts` the residents of `layer`, as many as there are now, by
    /// writing the arriving ones over the leaving ones: nothing is allocated
    /// and nothing that reads the bank has to be made again. Only between
    /// steps. The bytes written; `None`: the row holds no native bank of that
    /// size, or a write failed, and the row holds nothing
    /// ([`Self::set_resident`] is the way then). `None` also while pieces
    /// are queued ([`QueuedPieces`]): nothing changed, ask again between
    /// steps.
    pub fn exchange(&self, layer: usize, experts: &[u16]) -> Option<u64> {
        if self.pieces_queued() {
            return None;
        }
        let bank = self.bank(layer)?;
        if bank.table().is_none() || !bank.launches() {
            return None;
        }
        let now = bank.experts();
        let leaving: Vec<u16> = now.iter().copied().filter(|e| !experts.contains(e)).collect();
        let arriving: Vec<u16> = experts.iter().copied().filter(|e| !now.contains(e)).collect();
        if experts.len() != now.len() || leaving.len() != arriving.len() || arriving.iter().any(|&e| usize::from(e) >= self.routed_len(layer)) {
            return None;
        }
        if leaving.iter().zip(&arriving).any(|(&out, &e)| bank.slot(usize::from(out)).is_none_or(|s| !bank.takes(s, usize::from(e)))) {
            return None;
        }
        let device = bank.device.clone();
        let mut done = Vec::new();
        let wrote = (|| -> Result<(), String> {
            for (&out, &e) in leaving.iter().zip(&arriving) {
                let slot = bank.slot(usize::from(out)).ok_or("not resident")?;
                let x = self.start(layer, usize::from(e), &bank, slot, &mut done)?;
                let mut m = bank.members.write().unwrap_or_else(PoisonError::into_inner);
                m.slot_of[usize::from(out)] = None;
                m.slot_of[usize::from(e)] = u16::try_from(slot).ok();
                m.slots[slot] = x;
            }
            done.extend(bank.tell());
            Ok(())
        })();
        let landed = wrote.and_then(|()| confirmed(done));
        if let Err(e) = landed {
            eprintln!("[mummu] {} experts could not change places in row {layer} ({e}): the row runs at home", arriving.len());
            let _ = self.set_resident(layer, &[], &device);
            return None;
        }
        Some(arriving.iter().map(|&e| self.home(layer, usize::from(e)).device_bytes()).sum())
    }

    /// Let experts change places without waiting for their bytes. First
    /// `before`'s are confirmed and served; then the experts leaving by
    /// `swaps` stop being served and the bytes of the arriving ones are
    /// started over theirs: those serve from the next call on, and run at
    /// home until then. Only between steps. The rows a write failed in hold
    /// nothing afterwards; they are named. While pieces are queued
    /// ([`QueuedPieces`]) the whole call is deferred: `before` is handed
    /// back untouched — its experts are not served yet either — and no swap
    /// is sent, so the caller asks again between steps with what it got.
    pub fn exchange_later(&self, before: Option<Sent>, swaps: &[Swap]) -> (Vec<usize>, Option<Sent>) {
        if self.pieces_queued() {
            return (Vec::new(), before);
        }
        let mut lost = Vec::new();
        let mut touched: Vec<(usize, Arc<RowBank>)> = Vec::new();
        if let Some(sent) = before {
            if let Err(e) = confirmed(sent.done) {
                lose(self, &mut lost, sent.rows.iter().map(|r| (r.layer, &r.bank)), &e);
            } else {
                for r in sent.rows {
                    let mut m = r.bank.members.write().unwrap_or_else(PoisonError::into_inner);
                    for (e, slot, x) in r.arriving {
                        m.slot_of[usize::from(e)] = Some(slot);
                        m.slots[usize::from(slot)] = x;
                    }
                    drop(m);
                    touched.push((r.layer, r.bank));
                }
            }
        }
        // Who leaves, and the slot that is free then.
        let mut free: Vec<(Swap, u16, Arc<RowBank>)> = Vec::new();
        for s in swaps {
            let Some(bank) = self.bank(s.row).filter(|b| b.table().is_some()) else { continue };
            {
                let fits: Vec<bool> = (0..bank.len()).map(|slot| bank.takes(slot, usize::from(s.into))).collect();
                let fits = |slot: usize| fits.get(slot) == Some(&true);
                let mut m = bank.members.write().unwrap_or_else(PoisonError::into_inner);
                let there = m.slot_of.get(usize::from(s.out)).copied().flatten();
                if m.slot_of.get(usize::from(s.into)) != Some(&None) || !there.is_some_and(|slot| fits(usize::from(slot))) {
                    continue;
                }
                let Some(slot) = m.slot_of.get_mut(usize::from(s.out)).and_then(Option::take) else { continue };
                free.push((*s, slot, Arc::clone(&bank)));
            }
            if touched.iter().all(|(l, _)| *l != s.row) {
                touched.push((s.row, bank));
            }
        }
        // The device has to know before anything is written over, and before
        // the host leaves an expert to it.
        let tables = touched.iter().flat_map(|(_, b)| b.tell()).collect();
        if let Err(e) = confirmed(tables) {
            lose(self, &mut lost, touched.iter().map(|(l, b)| (*l, b)), &e);
            return (lost, None);
        }
        let mut sent = Sent { rows: Vec::new(), done: Vec::new() };
        for (s, slot, bank) in free {
            match self.start(s.row, usize::from(s.into), &bank, usize::from(slot), &mut sent.done) {
                Ok(x) => {
                    let at = sent.rows.iter().position(|r| r.layer == s.row).unwrap_or_else(|| {
                        sent.rows.push(SentRow { layer: s.row, bank, arriving: Vec::new() });
                        sent.rows.len() - 1
                    });
                    sent.rows[at].arriving.push((s.into, slot, x));
                }
                Err(e) => lose(self, &mut lost, std::iter::once((s.row, &bank)), &e),
            }
        }
        sent.rows.retain(|r| !lost.contains(&r.layer));
        if let Some(r) = sent.rows.first() {
            r.bank.device.flush();
        }
        (lost, (!sent.rows.is_empty()).then_some(sent))
    }

    /// Start writing `expert` of `layer` into `slot` of `bank`; what `done`
    /// gets says when it is there.
    fn start(&self, layer: usize, expert: usize, bank: &RowBank, slot: usize, done: &mut Vec<Tensor<1>>) -> Result<Arc<dyn ExpertExec>, String> {
        let home = self.home(layer, expert);
        if let Some(p) = &bank.packed {
            p.write(expert, slot, done)?;
            return Ok(Arc::new(PackedCopy::new(Arc::clone(p), expert)));
        }
        let (sites, banks) = (home.kquant_sites().ok_or("not native")?, bank.native().ok_or("not native")?);
        let mut guard = SiteGuard::default();
        let mut put = |p: usize| super::kquant::resident_at(&sites[p], &banks[p], slot, &bank.device, &mut guard).map(|(w, d)| {
            done.push(d);
            w
        });
        let (gate, up, down) = (put(0)?, put(1)?, put(2)?);
        let mut x = DeviceExpert::new(ExpertWeights { gate, up, down, act: bank.act }, bank.device.clone(), home.tier(), home.device_bytes());
        x.sites = Arc::new(guard);
        Ok(Arc::new(x))
    }

    fn build_bank(&self, layer: usize, experts: &[u16], device: &Device) -> Result<RowBank, String> {
        let n = self.routed_len(layer);
        let mut slot_of = vec![None; n];
        for (s, &e) in experts.iter().enumerate() {
            let at = slot_of.get_mut(usize::from(e)).ok_or_else(|| format!("row {layer} has no routed expert {e}"))?;
            if at.replace(u16::try_from(s).map_err(|e| e.to_string())?).is_some() {
                return Err(format!("expert {e} twice"));
            }
        }
        let homes: Vec<Arc<dyn ExpertExec>> = experts.iter().map(|&e| self.home(layer, usize::from(e))).collect();
        let bytes = homes.iter().map(|h| h.device_bytes()).sum();
        if let Some(row) = super::packed::row_of(&homes).filter(|_| super::packed_gpu::runs_on(device)) {
            let which: Vec<usize> = experts.iter().map(|&e| usize::from(e)).collect();
            let packed = Arc::new(PackedBank::upload(row, &which, device)?);
            let slots = which.iter().map(|&e| Arc::new(PackedCopy::new(Arc::clone(&packed), e)) as Arc<dyn ExpertExec>).collect();
            let table = crate::backend::persistent(device, || table_of(&slot_of, true, device));
            return Ok(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: Some(table), packed: Some(packed), banks: None, act: row.act, bytes });
        }
        let gates = act_of(&homes);
        let sites = homes.iter().map(|h| h.kquant_sites()).collect::<Option<Vec<_>>>().filter(|_| super::kquant::supported(device));
        if let Some(sites) = sites {
            let act = gates?;
            // Every slot's sites, freed with the last executor.
            let mut guard = SiteGuard::default();
            let mut put = |p: usize| super::kquant::resident(&sites.iter().map(|s| Arc::clone(&s[p])).collect::<Vec<_>>(), device, &mut guard);
            let ((gb, g), (ub, u), (db, d)) = (put(0)?, put(1)?, put(2)?);
            let guard = Arc::new(guard);
            let slots = g
                .into_iter()
                .zip(u)
                .zip(d)
                .zip(&homes)
                .map(|(((gate, up), down), h)| {
                    let mut x = DeviceExpert::new(ExpertWeights { gate, up, down, act }, device.clone(), h.tier(), h.device_bytes());
                    x.sites = Arc::clone(&guard);
                    Arc::new(x) as Arc<dyn ExpertExec>
                })
                .collect();
            let table = crate::backend::persistent(device, || table_of(&slot_of, false, device));
            return Ok(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: Some(table), packed: None, banks: Some([gb, ub, db]), act, bytes });
        }
        let slots = homes
            .iter()
            .map(|h| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::backend::persistent(device, || h.copy_to(device))))
                    .map_err(|_| "the upload failed on the device".to_string())?
                    .ok_or_else(|| "this expert kind cannot be copied to a device".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Device::sync(device).map_err(|e| format!("the upload did not land: {e:?}"))?;
        // Copies run themselves: a gate's activation only matters to the
        // kernels of native banks, which experts without a gate never get.
        let act = match gates {
            Ok(a) => a,
            Err(_) if homes.iter().all(|h| h.act().is_none()) => Activation::Silu,
            Err(e) => return Err(e),
        };
        Ok(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: None, packed: None, banks: None, act, bytes })
    }

    /// Copies of the experts `which` of `layer` on `device` for one batch of
    /// rows, as few stacks as the allocator's slices allow. `None`: they are
    /// not file blocks, or `device` has no kernels for them.
    fn lend(&self, layer: usize, which: &[usize], device: &Device) -> Option<impl Iterator<Item = RowBank> + '_> {
        let n = self.routed_len(layer);
        if !super::kquant_gpu::supported(device) || which.iter().any(|&e| e >= n) {
            return None;
        }
        let homes: Vec<Arc<dyn ExpertExec>> = which.iter().map(|&e| self.home(layer, e)).collect();
        let act = act_of(&homes).ok()?;
        let sites = homes.iter().map(|h| h.kquant_sites()).collect::<Option<Vec<_>>>()?;
        if !sites.iter().flatten().all(|s| s.is_native()) {
            return None;
        }
        let largest = homes.iter().map(|h| h.device_bytes()).max()?.max(1);
        // A third of an expert's bytes is about one of its three products.
        let slice = crate::backend::largest_slice(device).map_or(u64::MAX, |s| 3 * s / largest / 2);
        // The copies share the room with the batch's own tensors, those of
        // the copies before them among them: half of what it has left.
        let room = self.prompt_room(device).map_or(u64::MAX, |m| m / 2 / largest);
        if room == 0 {
            return None;
        }
        let each = usize::try_from(slice.min(room)).unwrap_or(usize::MAX).max(1);
        let jobs: Vec<_> = which.iter().copied().zip(homes).zip(sites).collect();
        let (device, mut from) = (device.clone(), 0);
        Some(std::iter::from_fn(move || {
            let part = jobs.get(from..(from + each).min(jobs.len())).filter(|p| !p.is_empty())?;
            from += part.len();
            let mut guard = SiteGuard::default();
            let mut put = |p: usize| super::kquant::lent(&part.iter().map(|(_, s)| Arc::clone(&s[p])).collect::<Vec<_>>(), &device, &mut guard).expect("the experts of a row are alike");
            let ((gb, g), (ub, u), (db, d)) = (put(0), put(1), put(2));
            let guard = Arc::new(guard);
            let mut slot_of = vec![None; n];
            let mut slots = Vec::with_capacity(part.len());
            for (((((e, h), _), gate), up), down) in part.iter().zip(g).zip(u).zip(d) {
                slot_of[*e] = u16::try_from(slots.len()).ok();
                let mut x = DeviceExpert::new(ExpertWeights { gate, up, down, act }, device.clone(), h.tier(), h.device_bytes());
                x.sites = Arc::clone(&guard);
                slots.push(Arc::new(x) as Arc<dyn ExpertExec>);
            }
            let bytes = part.iter().map(|((_, h), _)| h.device_bytes()).sum();
            Some(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: None, packed: None, banks: Some([gb, ub, db]), act, bytes })
        }))
    }

    /// `Σ w·expert(x)` over `away`, experts that are not resident, on copies
    /// lent to `xt`'s device for this batch. `None`: they cannot be.
    pub(super) fn run_lent(&self, layer: usize, xt: &Tensor<2>, away: &[Routed<'_>]) -> Option<Tensor<2>> {
        let _s = crate::prof::scope("moe.lend");
        let which: Vec<usize> = away.iter().map(|(e, _)| *e).collect();
        self.lend(layer, &which, &xt.device())?.filter_map(|b| Self::start_residents(&b, xt, away)).reduce(Tensor::add)
    }

    /// Bytes all rows hold on devices.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        (0..self.num_layers()).filter_map(|l| self.bank(l)).map(|b| b.bytes).sum()
    }

    /// `(whole rows, slots in partial rows)` on devices.
    #[must_use]
    pub fn residency(&self) -> (usize, usize) {
        (0..self.num_layers()).filter_map(|l| self.bank(l)).fold((0, 0), |(w, s), b| if b.whole() { (w + 1, s) } else { (w, s + b.len()) })
    }

    /// [`prompt_on_card`] for `layer`, its use of the row noted for
    /// [`Self::take_uses`].
    pub(super) fn run_prompt_on_card(&self, layer: usize, choice: Choice<'_>, xt: &Tensor<2>) -> Option<Tensor<2>> {
        let bank = self.bank(layer)?;
        let (y, counts) = match bank.packed() {
            Some(p) if bank.whole() && bank.device == xt.device() => {
                let route = choice.on_card(xt);
                (p.run(xt.clone(), &route), super::moe_tiles_gpu::route_plan(route, bank.len()).counts())
            }
            _ => prompt_on_card(&bank, choice, xt)?,
        };
        let mut seen = self.card_uses.lock().unwrap_or_else(PoisonError::into_inner);
        let tokens = xt.dims()[0] as u64;
        // One small buffer per row, however many prompts pass before somebody
        // asks.
        let (counts, tokens) = match seen.remove(&layer) {
            Some((c, t)) => (c.add(counts), t + tokens),
            None => (counts.add_scalar(0), tokens),
        };
        seen.insert(layer, (counts, tokens));
        Some(y)
    }

    /// Counted runs per expert and counted tokens per row since the last
    /// call; resets. A single-token step whose routing stays on the device
    /// is not counted, so compare runs per *counted* token.
    #[must_use]
    pub fn take_uses(&self) -> (Vec<Vec<u64>>, Vec<u64>) {
        // What prompts routed on a card left there.
        let seen = std::mem::take(&mut *self.card_uses.lock().unwrap_or_else(PoisonError::into_inner));
        for (layer, (counts, tokens)) in seen {
            let counts = counts.into_data().convert::<i64>().try_into_vec::<i64>().expect("the counts read back");
            for (e, n) in counts.into_iter().enumerate() {
                self.hits_add(layer, e, u64::try_from(n).unwrap_or(0));
            }
            self.counted[layer].fetch_add(tokens, Ordering::Relaxed);
        }
        let runs = self
            .hits
            .iter()
            .map(|l| l.read().unwrap_or_else(PoisonError::into_inner).iter().map(|h| h.swap(0, Ordering::Relaxed)).collect())
            .collect();
        (runs, self.counted.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect())
    }

    /// The residents' share of a routed layer, started on their device and
    /// not waited for: `Σ w·expert(x)` over the resident members of
    /// `active`, `[bt, h]` there. `None`: nothing resident is active.
    pub(super) fn start_residents(bank: &RowBank, xt: &Tensor<2>, active: &[Routed<'_>]) -> Option<Tensor<2>> {
        let here: Vec<Routed<'_>> = active.iter().filter(|(e, _)| bank.slot(*e).is_some()).copied().collect();
        if here.is_empty() {
            return None;
        }
        let x = crate::backend::move_to(xt.clone(), &bank.device);
        let [bt, _] = x.dims();
        if let Some(p) = &bank.packed {
            let y = p.run(x, &route_of(&here, bt, &bank.device));
            bank.device.flush();
            return Some(y);
        }
        let y = match bank.native() {
            // One token: one grouped launch over a host-made route whose
            // ids are slots. `k` stays the layer's own, so every step uses
            // the same compiled kernel; a miss is weight 0 on slot 0.
            Some([g, u, d]) if bt == 1 => {
                let k = active.len();
                let mut route = vec![0f32; 2 * k];
                for (i, (e, (_, w))) in here.iter().enumerate() {
                    route[i] = w[0];
                    route[k + i] = mummu_num::f32_from_usize(bank.slot(*e).expect("resident"));
                }
                let route = Tensor::<2>::from_data(TensorData::new(route, [1, 2 * k]), (&bank.device, burn::tensor::DType::F32));
                super::kquant_gpu::moe_swiglu(g, u, d, bank.act(), x.clone(), &route, k)
            }
            _ => None,
        };
        let y = y.unwrap_or_else(|| {
            let execs: Vec<Arc<dyn ExpertExec>> = here.iter().map(|(e, _)| bank.get(*e).expect("resident")).collect();
            prompt_rows(Some(bank), &x, &here, &execs)
        });
        // Out of the lazy queue, so the device works while the host does.
        bank.device.flush();
        Some(y)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::nn::kquant::{Kind, KQuantWeight, bank_params};
    use crate::nn::moe::Routing;

    /// A prompt's rows answer the same whether the experts that are not
    /// resident run at home or on copies lent to the card, however many rows
    /// one has to have for that, and nothing stays on the card.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_lent_experts_answer_as_at_home() {
        let (n, hidden, mid, rows) = (8usize, 512usize, 256usize, 64usize);
        let host = crate::backend::cpu_device();
        let gpu = crate::backend::cuda_device();
        let bank = |kind: Kind, out: usize, inp: usize| {
            let w = KQuantWeight::new(kind, n * out, inp, crate::nn::kquant::tests::blocks(kind, n * out, inp)).unwrap();
            bank_params(&w, n, "lend-test")
        };
        let (g, u, d) = (bank(Kind::Q5K, mid, hidden), bank(Kind::Q5K, mid, hidden), bank(Kind::Q6K, hidden, mid));
        let tier = crate::tier::Tier { device: 0, precision: crate::tier::Precision::Q4 };
        let row: Vec<Arc<dyn ExpertExec>> = g
            .into_iter()
            .zip(u)
            .zip(d)
            .map(|((gate, up), down)| Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down, act: crate::nn::Activation::Silu }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>)
            .collect();
        let pool = ExpertPool::new(vec![row]);
        let x: Vec<f32> = (0..rows * hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        let xt = Tensor::<2>::from_data(TensorData::new(x, [rows, hidden]), (&gpu, DType::F32));
        // Expert e gets every (e + 1)-th row: many rows here, few there.
        let mut routing = Routing { tokens: rows, per_expert: vec![(Vec::new(), Vec::new()); n] };
        for (e, (r, w)) in routing.per_expert.iter_mut().enumerate() {
            r.extend((0..rows as i32).step_by(e + 1));
            w.extend((0..r.len()).map(|i| 0.1 + (i % 7) as f32 / 10.0));
        }
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        pool.set_resident(0, &[1, 4], &gpu).unwrap();
        let want = read(pool.run_layer_lending(0, xt.clone(), &routing, None, None));
        for least in [1, 16, 40] {
            let got = read(pool.run_layer_lending(0, xt.clone(), &routing, None, Some(least)));
            let (num, den) = got.iter().zip(&want).fold((0f32, 0f32), |(n, d), (a, b)| (n + (a - b) * (a - b), d + b * b));
            assert!((num / den).sqrt() < 2e-2, "from {least} rows on: {}", (num / den).sqrt());
        }
        assert_eq!(pool.bank(0).unwrap().experts(), [1, 4], "residents stay the residents");
        // And by auto's setting.
        for least in [Some(16), None] {
            pool.set_lend(least);
            let got = read(pool.run_layer(0, xt.clone(), &routing));
            let (num, den) = got.iter().zip(&want).fold((0f32, 0f32), |(n, d), (a, b)| (n + (a - b) * (a - b), d + b * b));
            assert!((num / den).sqrt() < 2e-2, "{}", (num / den).sqrt());
        }
    }

    /// A row whose residents are exchanged in place answers as it does from
    /// home, by either path, and a reader of the old table sees the new one.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_exchanged_experts_answer_as_at_home() {
        let (n, hidden, mid) = (8usize, 512usize, 256usize);
        let host = crate::backend::cpu_device();
        let gpu = crate::backend::cuda_device();
        let bank = |kind: Kind, out: usize, inp: usize| {
            let w = KQuantWeight::new(kind, n * out, inp, crate::nn::kquant::tests::blocks(kind, n * out, inp)).unwrap();
            bank_params(&w, n, "exchange-test")
        };
        let (g, u, d) = (bank(Kind::Q5K, mid, hidden), bank(Kind::Q5K, mid, hidden), bank(Kind::Q6K, hidden, mid));
        let tier = crate::tier::Tier { device: 0, precision: crate::tier::Precision::Q4 };
        let row: Vec<Arc<dyn ExpertExec>> = g
            .into_iter()
            .zip(u)
            .zip(d)
            .map(|((gate, up), down)| Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down, act: crate::nn::Activation::Silu }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>)
            .collect();
        let pool = ExpertPool::new(vec![row]);
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, hidden]), (&gpu, DType::F32));
        let mut routing = Routing { tokens: 1, per_expert: vec![(Vec::new(), Vec::new()); n] };
        for (e, w) in [(1usize, 0.4f32), (5, 0.35), (6, 0.25)] {
            routing.per_expert[e] = (vec![0], vec![w]);
        }
        let run = || pool.run_layer(0, xt.clone(), &routing).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let want = run();
        let close = |got: &[f32], what: &str| {
            let (num, den) = got.iter().zip(&want).fold((0f32, 0f32), |(n, d), (a, b)| (n + (a - b) * (a - b), d + b * b));
            // The host rounds its activations to 8 bits, the card does not.
            assert!((num / den).sqrt() < 2e-2, "{what}: {}", (num / den).sqrt());
        };
        pool.set_resident(0, &[0, 1, 2], &gpu).unwrap();
        let moves = pool.moves();
        let kept = pool.bank(0).unwrap();
        close(&run(), "one of three resident");
        for set in [[0u16, 2, 5], [1, 5, 6], [3, 4, 7]] {
            assert!(pool.exchange(0, &set).is_some(), "{set:?}");
            assert_eq!(kept.experts(), set, "the same bank");
            let table = kept.table().unwrap().clone().into_data().convert::<i64>().try_into_vec::<i64>().unwrap();
            for (e, &at) in table.iter().enumerate() {
                assert_eq!(kept.slot(e).map_or(0, |s| s as i64 + 1), at, "expert {e}");
            }
            close(&run(), "after an exchange");
        }
        assert_eq!(pool.moves(), moves, "no recording is lost");
        assert!(pool.exchange(0, &[1, 2]).is_none(), "another size is a new bank");
        // The same without waiting: right with bytes on the way, and after.
        let mut sent = None;
        for round in 0..60u16 {
            let on: Vec<u16> = kept.experts().into_iter().chain(sent.iter().flat_map(Sent::coming).map(|(_, e)| e)).collect();
            let (out, into) = (on[usize::from(round % 3)], (0..n as u16).map(|e| (e + round * 5) % n as u16).find(|e| !on.contains(e)).unwrap());
            let (lost, next) = pool.exchange_later(sent, &[Swap { row: 0, out, into }]);
            assert!(lost.is_empty());
            assert_eq!(kept.experts().len(), 2, "one is on its way");
            assert_eq!(kept.slot(usize::from(out)).or(kept.slot(usize::from(into))), None);
            close(&run(), "with one on its way");
            sent = next;
        }
        assert!(matches!(pool.exchange_later(sent, &[]), (lost, None) if lost.is_empty()));
        assert_eq!(kept.experts().len(), 3);
        let table = kept.table().unwrap().clone().into_data().convert::<i64>().try_into_vec::<i64>().unwrap();
        assert!(table.iter().enumerate().all(|(e, &at)| kept.slot(e).map_or(0, |s| s as i64 + 1) == at));
        close(&run(), "all landed");
    }
    /// A prompt through a whole row, routed on the card and by the host,
    /// answers as the experts do one by one, and the row's use is counted
    /// alike.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_prompt_routed_on_the_card_is_the_hosts() {
        let (n, hidden, mid, k, tokens) = (8usize, 512usize, 256usize, 3usize, 150usize);
        let gpu = crate::backend::cuda_device();
        let host = crate::backend::cpu_device();
        let bank = |kind: Kind, out: usize, inp: usize| {
            let w = KQuantWeight::new(kind, n * out, inp, crate::nn::kquant::tests::blocks(kind, n * out, inp)).unwrap();
            bank_params(&w, n, "prompt-test")
        };
        let (g, u, d) = (bank(Kind::Q4K, mid, hidden), bank(Kind::Q4K, mid, hidden), bank(Kind::Q4K, hidden, mid));
        let tier = crate::tier::Tier { device: 0, precision: crate::tier::Precision::Q4 };
        let row: Vec<Arc<dyn ExpertExec>> = g
            .into_iter()
            .zip(u)
            .zip(d)
            .map(|((gate, up), down)| Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down, act: crate::nn::Activation::Silu }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>)
            .collect();
        let pool = ExpertPool::new(vec![row]);
        let all: Vec<u16> = (0..n as u16).collect();
        pool.set_resident(0, &all, &gpu).unwrap();
        let fill = |r: usize, c: usize, by: usize| Tensor::<2>::from_data(TensorData::new((0..r * c).map(|i| ((i * by % 211) as f32 - 100.0) / 300.0).collect::<Vec<_>>(), [r, c]), (&gpu, DType::F32));
        let router = burn::nn::Linear { weight: burn::module::Param::from_tensor(fill(hidden, n, 53)), bias: None };
        // Small enough that the random blocks' answers are f16 numbers.
        let xt = fill(tokens, hidden, 37) / 20.0;
        let read = |t: Tensor<2>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();

        let choice = Choice::Router { router: &router, k, shares: crate::nn::Shares::Renormalized, score: crate::nn::Score::Softmax, bias: None };
        let routing = crate::nn::moe::softmax_route(&router, xt.clone(), n, k, true);
        let active: Vec<Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, r)| !r.0.is_empty()).collect();
        let execs: Vec<_> = active.iter().map(|(e, _)| pool.get(0, *e)).collect();
        let want = read(ExpertPool::run_each_resident(&xt, &active, &execs));
        let peak = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        let uses: Vec<u64> = routing.per_expert.iter().map(|r| r.0.len() as u64).collect();
        assert!(pool.run_prompt_on_card(0, choice.clone(), &xt).is_none(), "tiles round, and nobody allowed it");
        let _ = pool.take_uses();

        let p = Arc::new(crate::flex::switches::Profile::default());
        let (_, set) = crate::flex::switches::half_prefill_knob(&p);
        set(1);
        crate::flex::switches::scoped(Some(p), || {
            let close = |got: Vec<f32>, what: &str| {
                let worst = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(peak > 0.0 && worst <= 4e-3 * peak, "{what}: {worst} of {peak}");
            };
            let judged = || crate::flex::switches::judged(|| pool.run_prompt_on_card(0, choice.clone(), &xt));
            for _ in 0..2 {
                close(read(judged().expect("a whole row of tiles")), "routed on the card");
            }
            let (runs, counted) = pool.take_uses();
            assert_eq!(runs[0], uses.iter().map(|u| 2 * u).collect::<Vec<_>>());
            assert_eq!(counted, [2 * tokens as u64]);
            close(read(crate::flex::switches::judged(|| pool.run_layer(0, xt.clone(), &routing))), "routed by the host");
            assert_eq!(pool.take_uses().0[0], uses);
            // Whichever wins the race.
            let y = pool.run_routed_device(0, choice, xt.clone(), false, &|x| pool.run_layer(0, x, &routing));
            close(read(y), "raced");
        });
    }
}

#[cfg(test)]
mod queued_tests {
    use super::*;

    /// While pieces are queued no expert changes places, by either path,
    /// and what was on its way is handed back untouched; the bar lifts
    /// when the last guard drops, a failed step's included.
    #[test]
    fn experts_are_not_exchanged_while_pieces_are_queued() {
        let pool = ExpertPool::new(vec![Vec::<Arc<dyn ExpertExec>>::new()]);
        assert!(!pool.pieces_queued());
        let guard = pool.queueing_pieces();
        assert!(pool.pieces_queued());
        assert!(pool.exchange(0, &[]).is_none(), "deferred, not exchanged");
        let (lost, sent) = pool.exchange_later(None, &[Swap { row: 0, out: 0, into: 1 }]);
        assert!(lost.is_empty() && sent.is_none(), "no swap sent, nothing lost");
        // A second step's pieces, and one that fails while queueing.
        let inner = pool.queueing_pieces();
        drop(inner);
        assert!(pool.pieces_queued(), "the first step still queues");
        drop(guard);
        assert!(!pool.pieces_queued());
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _queued = pool.queueing_pieces();
            panic!("a step that fails while its pieces are queued");
        }));
        assert!(failed.is_err());
        assert!(!pool.pieces_queued(), "a failed step bars nothing for good");
    }
}
