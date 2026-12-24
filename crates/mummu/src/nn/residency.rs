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

use super::kquant::SiteGuard;
use super::kquant_gpu::GpuBank;
use super::moe::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};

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
    /// one, 0 for an expert at home. Native banks only.
    table: Option<Tensor<2, Int>>,
    /// The three projections' stacked blocks, when the experts are native
    /// k-quants: one launch reads any slot.
    banks: Option<[Arc<GpuBank>; 3]>,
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

    /// The stacked blocks, while the experts run at the file's precision.
    #[must_use]
    pub fn native(&self) -> Option<&[Arc<GpuBank>; 3]> {
        self.banks.as_ref().filter(|_| self.members().slots.first().and_then(|x| x.kquant_sites()).is_some_and(|s| s.iter().all(|x| x.is_native())))
    }
}

impl std::fmt::Debug for RowBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RowBank({} of {} on {:?})", self.len(), self.members().slot_of.len(), self.device)
    }
}

/// [`RowBank::table`] of `slot_of`.
fn table_of(slot_of: &[Option<u16>], device: &Device) -> Tensor<2, Int> {
    let v: Vec<u32> = slot_of.iter().map(|s| s.map_or(0, |s| u32::from(s) + 1)).collect();
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [1, n]), (device, DType::U32))
}

/// A prompt's routed rows `xs`, together by expert in `active`'s order, each
/// through its expert (`execs[i]` is `active[i]`'s): expert by expert, or,
/// where they are one stack of native blocks, all of them in the same
/// launches ([`super::tile_gpu::swiglu_stacked`]). Raced per shape and size
/// of the runs. The grouped arms round as the tiles do that a single expert
/// may pick, under the same judged switch
/// ([`crate::flex::switches::lossy_prefill`]).
pub(super) fn expert_rows(bank: Option<&RowBank>, active: &[Routed<'_>], execs: &[Arc<dyn ExpertExec>], xs: Tensor<2>) -> Tensor<2> {
    use super::launch::{Config, Later, Shape, Timer};
    fn each(execs: &[Arc<dyn ExpertExec>], spans: &[[u32; 3]], xs: &Tensor<2>) -> Tensor<2> {
        let ys = execs.iter().zip(spans).map(|(x, &[_, from, n])| x.run_tensor_resident(xs.clone().narrow(0, from as usize, n as usize)));
        Tensor::cat(ys.collect(), 0)
    }
    fn run(arm: u32, banks: &[Arc<GpuBank>; 3], execs: &[Arc<dyn ExpertExec>], spans: &super::tile_gpu::Spans, xs: &Tensor<2>) -> Tensor<2> {
        let grouped = (arm > 0).then(|| {
            let _s = crate::prof::scope("moe.tiles");
            super::tile_gpu::swiglu_stacked(xs.clone(), [&banks[0], &banks[1], &banks[2]], Arc::clone(spans), arm == 2)
        });
        grouped.flatten().unwrap_or_else(|| each(execs, spans, xs))
    }
    fn race(level: u32, banks: &[Arc<GpuBank>; 3], execs: &[Arc<dyn ExpertExec>], spans: &super::tile_gpu::Spans, xs: &Tensor<2>, t: &Timer<'_>) -> Option<(Config, f64)> {
        // Held until after the sync: a fusion backend may drop work whose
        // result nobody has.
        let held = std::cell::RefCell::new(None);
        let best = t.fastest((0..=level).rev().map(|a| [a, 0, 0]), 1, &|c| *held.borrow_mut() = Some(run(c[0], banks, execs, spans, xs)), &|| {
            let _ = Device::sync(&xs.device());
        })?;
        if crate::auto::trace_on() {
            eprintln!("[mummu] {} rows over {} experts: {} {:.3} ms", xs.dims()[0], spans.len(), ["one by one", "grouped tiles", "grouped integer tiles"][best.0[0] as usize], best.1);
        }
        Some(best)
    }
    let mut from = 0u32;
    let spans: Vec<[u32; 3]> = active
        .iter()
        .map(|(e, (rows, _))| {
            let n = u32::try_from(rows.len()).expect("routed rows fit u32");
            from += n;
            [bank.and_then(|b| b.slot(*e)).map_or(0, |s| u32::try_from(s).expect("slots fit u32")), from - n, n]
        })
        .collect();
    let level = u32::from(crate::flex::switches::lossy_prefill());
    let Some((bank, banks)) = bank.and_then(|b| Some((b, b.native()?))).filter(|(b, _)| level > 0 && super::tile_gpu::supported(&b.device)) else {
        return each(execs, &spans, &xs);
    };
    let spans = Arc::new(spans);
    // The arm that rounds most is what the switch's judge has to see.
    if crate::flex::switches::half_prefill_forced() {
        return run(level, banks, execs, &spans, &xs);
    }
    let ((_, cg, wide, inp), (_, cu, ..), (_, cd, ..)) = (banks[0].parts(), banks[1].parts(), banks[2].parts());
    let shape = Shape {
        kernel: "kq-moe-prefill-v1",
        device: format!("{:?}", bank.device),
        dims: [inp, wide, (cg | cu << 4 | cd << 8) as usize, xs.dims()[0].next_power_of_two(), spans.len().next_power_of_two(), level as usize, 0, 0],
    };
    let (c, _) = super::launch::pick(&shape, || [level, 0, 0], &|t| race(level, banks, execs, &spans, &xs, t), || {
        // A waiting race keeps no weight alive.
        let weak = (banks.each_ref().map(Arc::downgrade), execs.iter().map(Arc::downgrade).collect::<Vec<_>>());
        let (spans, device, rows) = (Arc::clone(&spans), bank.device.clone(), xs.dims());
        Later {
            bytes: (rows[0] * (3 * wide + 2 * inp) * 4) as u64,
            long: false,
            race: Box::new(move |t| {
                let banks = [weak.0[0].upgrade()?, weak.0[1].upgrade()?, weak.0[2].upgrade()?];
                let execs = weak.1.iter().map(std::sync::Weak::upgrade).collect::<Option<Vec<_>>>()?;
                race(level, &banks, &execs, &spans, &Tensor::ones(rows, (&device, crate::backend::float_dtype(&device))), t)
            }),
        }
    });
    run(c[0], banks, execs, &spans, &xs)
}

/// One routed expert of a layer call: its index and `(rows, weights)`.
pub(super) type Routed<'a> = (usize, &'a (Vec<i32>, Vec<f32>));

impl ExpertPool {
    /// Routed units of `layer` (a shared expert joined to the row is a view
    /// of its whole weights and never routed to).
    #[must_use]
    pub fn routed_len(&self, layer: usize) -> usize {
        (0..self.row_len(layer)).take_while(|&e| self.home(layer, e).view_ranges().is_none()).count()
    }

    /// `layer`'s resident experts, if any.
    #[must_use]
    pub fn bank(&self, layer: usize) -> Option<Arc<RowBank>> {
        self.banks.get(layer)?.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Device bytes one routed expert of `layer` takes on an accelerator.
    #[must_use]
    pub fn unit_device_bytes(&self, layer: usize) -> u64 {
        if self.row_len(layer) == 0 { 0 } else { self.home(layer, 0).device_bytes() }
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

    /// Make `experts` the residents of `layer`, as many as there are now, by
    /// writing the arriving ones over the leaving ones: nothing is allocated
    /// and nothing that reads the bank has to be made again. Only between
    /// steps. The bytes written; `None`: the row holds no native bank of that
    /// size, or a write failed, and the row holds nothing
    /// ([`Self::set_resident`] is the way then).
    pub fn exchange(&self, layer: usize, experts: &[u16]) -> Option<u64> {
        let bank = self.bank(layer)?;
        let (banks, table) = (bank.native()?, bank.table()?);
        let now = bank.experts();
        let leaving: Vec<u16> = now.iter().copied().filter(|e| !experts.contains(e)).collect();
        let arriving: Vec<u16> = experts.iter().copied().filter(|e| !now.contains(e)).collect();
        if experts.len() != now.len() || leaving.len() != arriving.len() || arriving.iter().any(|&e| usize::from(e) >= self.routed_len(layer)) {
            return None;
        }
        let device = bank.device.clone();
        let mut done = Vec::new();
        let wrote = (|| -> Result<(), String> {
            for (&out, &e) in leaving.iter().zip(&arriving) {
                let slot = bank.slot(usize::from(out)).ok_or("not resident")?;
                let home = self.home(layer, usize::from(e));
                let sites = home.kquant_sites().ok_or("not native")?;
                let mut guard = SiteGuard::default();
                let mut put = |p: usize| super::kquant::resident_at(&sites[p], &banks[p], slot, &device, &mut guard).map(|(w, d)| {
                    done.push(d);
                    w
                });
                let (gate, up, down) = (put(0)?, put(1)?, put(2)?);
                let mut x = DeviceExpert::new(ExpertWeights { gate, up, down }, device.clone(), home.tier(), home.device_bytes());
                x.sites = Arc::new(guard);
                let mut m = bank.members.write().unwrap_or_else(PoisonError::into_inner);
                m.slot_of[usize::from(out)] = None;
                m.slot_of[usize::from(e)] = u16::try_from(slot).ok();
                m.slots[slot] = Arc::new(x);
            }
            let new = table_of(&bank.members().slot_of, &device);
            done.push(super::kquant_gpu::write_rows(table, new, 0));
            Ok(())
        })();
        let landed = wrote.is_ok() && matches!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Tensor::cat(done, 0).into_data())), Ok(d) if d.iter::<f32>().all(|v| v == 1.0));
        if !landed {
            let _ = self.set_resident(layer, &[], &device);
            return None;
        }
        Some(arriving.len() as u64 * self.unit_device_bytes(layer))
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
        let sites = homes.iter().map(|h| h.kquant_sites()).collect::<Option<Vec<_>>>().filter(|_| super::kquant::supported(device));
        if let Some(sites) = sites {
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
                    let mut x = DeviceExpert::new(ExpertWeights { gate, up, down }, device.clone(), h.tier(), h.device_bytes());
                    x.sites = Arc::clone(&guard);
                    Arc::new(x) as Arc<dyn ExpertExec>
                })
                .collect();
            let table = crate::backend::persistent(device, || table_of(&slot_of, device));
            return Ok(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: Some(table), banks: Some([gb, ub, db]), bytes });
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
        Ok(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: None, banks: None, bytes })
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
        let sites = homes.iter().map(|h| h.kquant_sites()).collect::<Option<Vec<_>>>()?;
        if !sites.iter().flatten().all(|s| s.is_native()) {
            return None;
        }
        let largest = homes.iter().map(|h| h.device_bytes()).max()?.max(1);
        // A third of an expert's bytes is about one of its three products.
        let each = crate::backend::largest_slice(device).map_or(which.len(), |s| usize::try_from(3 * s / largest / 2).unwrap_or(usize::MAX)).max(1);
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
                let mut x = DeviceExpert::new(ExpertWeights { gate, up, down }, device.clone(), h.tier(), h.device_bytes());
                x.sites = Arc::clone(&guard);
                slots.push(Arc::new(x) as Arc<dyn ExpertExec>);
            }
            let bytes = part.iter().map(|((_, h), _)| h.device_bytes()).sum();
            Some(RowBank { device: device.clone(), members: RwLock::new(Members { slot_of, slots }), table: None, banks: Some([gb, ub, db]), bytes })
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

    /// Counted runs per expert and counted tokens per row since the last
    /// call; resets. A single-token step whose routing stays on the device
    /// is not counted, so compare runs per *counted* token.
    #[must_use]
    pub fn take_uses(&self) -> (Vec<Vec<u64>>, Vec<u64>) {
        let runs = self.hits.iter().map(|l| l.iter().map(|h| h.swap(0, Ordering::Relaxed)).collect()).collect();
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
                super::kquant_gpu::moe_swiglu(g, u, d, x.clone(), &route, k)
            }
            _ => None,
        };
        let y = y.unwrap_or_else(|| {
            let execs: Vec<Arc<dyn ExpertExec>> = here.iter().map(|(e, _)| bank.get(*e).expect("resident")).collect();
            Self::run_layer_resident(&x, &here, &execs, Some(bank))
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
            .map(|((gate, up), down)| Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>)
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
        // And by the timed choice, whatever it picks.
        for _ in 0..40 {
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
            .map(|((gate, up), down)| Arc::new(DeviceExpert::new(ExpertWeights { gate, up, down }, host.clone(), tier, 1)) as Arc<dyn ExpertExec>)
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
    }
}
