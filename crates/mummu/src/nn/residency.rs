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

use std::sync::Arc;
use std::sync::atomic::Ordering;

use burn::tensor::{Device, Tensor, TensorData};

use super::kquant::SiteGuard;
use super::kquant_gpu::GpuBank;
use super::moe::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights};

/// Some of a row's experts on one device.
pub struct RowBank {
    device: Device,
    /// Expert → slot.
    slot_of: Vec<Option<u16>>,
    /// Slot → what runs it there.
    slots: Vec<Arc<dyn ExpertExec>>,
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
        self.slot_of.get(expert).copied().flatten().map(usize::from)
    }

    /// The resident copy of `expert`.
    #[must_use]
    pub fn get(&self, expert: usize) -> Option<&Arc<dyn ExpertExec>> {
        self.slot(expert).map(|s| &self.slots[s])
    }

    /// Experts held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Device bytes held.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Resident experts, ascending.
    #[must_use]
    pub fn experts(&self) -> Vec<u16> {
        (0..self.slot_of.len()).filter(|&e| self.slot_of[e].is_some()).filter_map(|e| u16::try_from(e).ok()).collect()
    }

    /// Slot `e` holds expert `e` for all of them: a device-made route's ids
    /// are slot ids.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.slot_of.iter().enumerate().all(|(e, s)| s.map(usize::from) == Some(e))
    }

    /// The stacked blocks, while the experts run at the file's precision.
    #[must_use]
    pub fn native(&self) -> Option<&[Arc<GpuBank>; 3]> {
        self.banks.as_ref().filter(|_| self.slots.first().and_then(|x| x.kquant_sites()).is_some_and(|s| s.iter().all(|x| x.is_native())))
    }
}

impl std::fmt::Debug for RowBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RowBank({} of {} on {:?})", self.slots.len(), self.slot_of.len(), self.device)
    }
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
            return Ok(RowBank { device: device.clone(), slot_of, slots, banks: Some([gb, ub, db]), bytes });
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
        Ok(RowBank { device: device.clone(), slot_of, slots, banks: None, bytes })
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
            let execs: Vec<Arc<dyn ExpertExec>> = here.iter().map(|(e, _)| Arc::clone(bank.get(*e).expect("resident"))).collect();
            Self::run_layer_resident(&x, &here, &execs)
        });
        // Out of the lazy queue, so the device works while the host does.
        bank.device.flush();
        Some(y)
    }
}
