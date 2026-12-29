//! A layer's experts end to end ([`super::packed`]) on a card.
//!
//! [`PackedBank`] holds the experts that are resident, one behind the other,
//! in the file's blocks. Here `gate` and `up` have a row for every column of
//! `down`, the padding included (rows of zeros): a unit is one number in all
//! three. The bank runs as one dense part, two products however many experts
//! are there, and between them one launch multiplies every unit by the weight
//! its expert has for the token, 0 where the token's choice leaves it out
//! ([`PackedOps::packed_weigh`]). That launch reads the choice from the card
//! and names experts, not places: nothing is read back, whoever is resident.

use std::sync::{Arc, Weak};

use burn::backend::Backend;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::Wgpu;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, Device, FloatDType, Int, Tensor, TensorData};

use super::kquant::{KQuantWeight, Site, SiteGuard};
use super::kquant_gpu::HALF_RANGE;
use super::moe::ExpertExec;
use super::packed::{Mat, PackedRow};
use super::tile_gpu::Cores;

/// Units with one owner in [`PackedBank::owner`]: every expert starts at a
/// multiple of it, whatever `down`'s blocks are.
const LANE: usize = 32;
/// The owner of a lane nobody fills.
const NOBODY: u32 = u32::MAX;

/// Columns expert `e` takes in a bank: at least a lane, so that one without
/// units has a slot too.
fn columns(row: &PackedRow, e: usize) -> usize {
    row.cols(&(e..e + 1)).len().max(1).next_multiple_of(row.down.block().max(LANE))
}

/// Has `device` the kernels of a [`PackedBank`]?
#[must_use]
pub fn runs_on(device: &Device) -> bool {
    super::kquant_gpu::blocks_supported(device) && !crate::backend::is_flex(device)
}

/// Bytes expert `e` of `row` takes on a card.
#[must_use]
pub fn bytes_of(row: &PackedRow, e: usize) -> u64 {
    let n = columns(row, e) as u64;
    let [_, hidden] = row.shape();
    let of = |m: &Mat, values: u64| match m {
        Mat::Blocks(w) => super::kquant_gpu::blocks_bytes(w.kind, values),
        Mat::Floats(w) => values * w.dtype.size() as u64,
    };
    row.gate.iter().chain([&row.up]).map(|m| of(m, n * hidden as u64)).sum::<u64>() + of(&row.down, n * row.down.out() as u64) + row.bias.as_ref().map_or(0, |_| 4 * n)
}

/// A projection there.
enum Held {
    Blocks(Arc<Site>),
    /// `[out, in]`, as the file has it.
    Floats(Tensor<2>),
}

impl Held {
    fn of(m: Mat, bytes: Vec<u8>, [out, inp]: [usize; 2], device: &Device, guard: &mut SiteGuard) -> Result<Self, String> {
        match m {
            Mat::Blocks(w) => Site::uploaded(KQuantWeight::new(w.kind, out, inp, bytes).ok_or("not whole blocks")?, device, guard).map(Self::Blocks),
            Mat::Floats(w) => {
                let dtype = w.dtype;
                let up = || crate::backend::persistent(device, || Tensor::<1>::from_data(TensorData::from_bytes_vec(bytes, [out * inp], dtype), (device, dtype)).reshape([out, inp]));
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(up)).map(Self::Floats).map_err(|_| "the upload failed on the device".into())
            }
        }
    }

    fn product(&self, x: Tensor<2>) -> Tensor<2> {
        match self {
            Self::Blocks(s) => s.forward(x),
            // One row reads the numbers as they are stored.
            Self::Floats(w) if x.dims()[0] == 1 && w.dims()[1] % 4 == 0 => {
                Tensor::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_row(x.cast(FloatDType::F32).into_dispatch(), w.clone().into_dispatch()))
            }
            // An activation may be more than f16 holds: over the range there,
            // and the sums, which are f32, times it.
            Self::Floats(w) if matches!(w.dtype(), DType::F16 | DType::BF16) => {
                let x = x.cast(FloatDType::F32) * HALF_RANGE.recip();
                Tensor::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_half(x.into_dispatch(), w.clone().into_dispatch())) * HALF_RANGE
            }
            Self::Floats(w) => super::linear::product(x.cast(FloatDType::F32), w.clone().transpose()),
        }
    }

    fn blocks(&self) -> Option<&super::kquant_gpu::GpuWeight> {
        match self {
            Self::Blocks(s) => s.gpu_native(),
            Self::Floats(_) => None,
        }
    }

    /// Can the framed kernels read it ([`Self::framed`])?
    fn frames(&self) -> bool {
        match self {
            Self::Blocks(_) => self.blocks().is_some(),
            Self::Floats(w) => w.dims()[1] % 32 == 0 && super::kquant_gpu::float_code(w.dtype()).is_some(),
        }
    }

    /// As the framed kernels read it: its blocks, or its floats seen as
    /// their words in blocks of 32 ([`super::kquant_gpu::float_code`]).
    /// `None`: a width no block holds whole.
    fn framed(&self) -> Option<super::kquant_gpu::GpuWeight> {
        match self {
            Self::Blocks(_) => self.blocks().cloned(),
            Self::Floats(w) => {
                let [out, inp] = w.dims();
                let code = super::kquant_gpu::float_code(w.dtype())?;
                if inp % 32 != 0 {
                    return None;
                }
                let words = Tensor::<2, Int>::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_words(w.clone().into_dispatch(), inp * w.dtype().size() / 4));
                Some(super::kquant_gpu::GpuWeight::of_words(words, code, out, inp))
            }
        }
    }
}

/// `x · w` as a bank runs it, `w` on `device`.
#[cfg(test)]
pub(super) fn product_of(w: &Mat, device: &Device) -> impl Fn(Tensor<2>) -> Tensor<2> + use<> {
    let mut guard = SiteGuard::default();
    let held = Held::of(w.clone(), w.gathered(), [w.out(), w.inp()], device, &mut guard).expect("lands");
    move |x| {
        let _ = &guard;
        held.product(x)
    }
}

/// Some experts of one [`PackedRow`] on a card.
pub struct PackedBank {
    row: Arc<PackedRow>,
    device: Device,
    gate: Option<Held>,
    up: Held,
    /// `[1, columns]`.
    bias: Option<Tensor<2>>,
    down: Held,
    /// `[1, columns / LANE]` u32: the expert each lane of units belongs to.
    owner: Tensor<2, Int>,
    /// Per slot its first column and how many it has: those of the largest
    /// expert it may hold.
    slots: Vec<(usize, usize)>,
    width: usize,
    /// Keeps the blocks listed.
    _sites: SiteGuard,
}

impl std::fmt::Debug for PackedBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedBank({} slots, {} units on {:?})", self.slots.len(), self.width, self.device)
    }
}

/// The stored bytes of `experts` as a bank lays them: `m` has their units as
/// rows (`by_row`) or as columns, each followed by zeros up to its columns
/// here.
fn laid(row: &PackedRow, m: &Mat, experts: &[usize], by_row: bool) -> Vec<u8> {
    let size = m.bytes() / (m.out() * m.inp()).max(1);
    // Bytes of `n` values, whole blocks.
    let of = |n: usize| match m {
        Mat::Blocks(w) => n / w.kind.block() * w.kind.block_bytes(),
        Mat::Floats(_) => n * size,
    };
    if by_row {
        let mut out = Vec::new();
        for &e in experts {
            let one = e..e + 1;
            out.extend(m.rows(&row.units(&one)).gathered());
            let blank = columns(row, e) - row.units(&one).len();
            out.resize(out.len() + of(m.inp()) * blank, 0);
        }
        return out;
    }
    let parts: Vec<(Vec<u8>, usize, usize)> = experts
        .iter()
        .map(|&e| {
            let cols = row.cols(&(e..e + 1));
            (m.cols(&cols).gathered(), of(cols.len()), of(columns(row, e)))
        })
        .collect();
    let mut out = Vec::with_capacity(m.out() * parts.iter().map(|p| p.2).sum::<usize>());
    for o in 0..m.out() {
        for (bytes, n, wide) in &parts {
            out.extend(&bytes[o * n..(o + 1) * n]);
            out.resize(out.len() + wide - n, 0);
        }
    }
    out
}

/// The biases of `experts` as a bank lays them.
fn laid_bias(row: &PackedRow, bias: &[f32], experts: &[usize]) -> Vec<f32> {
    experts.iter().flat_map(|&e| {
        let units = row.units(&(e..e + 1));
        let blank = columns(row, e) - units.len();
        bias[units].iter().copied().chain(std::iter::repeat_n(0.0, blank))
    }).collect()
}

impl PackedBank {
    /// `experts` of `row` on `device`, a slot each, in that order.
    ///
    /// # Errors
    /// No kernels there for how they are stored, or an upload that did not
    /// land.
    pub fn upload(row: &Arc<PackedRow>, experts: &[usize], device: &Device) -> Result<Self, String> {
        if !runs_on(device) {
            return Err("experts stored end to end run on the host and on a CUDA, wgpu or Vulkan card; this device has no kernels for them".into());
        }
        if experts.is_empty() || experts.iter().any(|&e| e >= row.len()) {
            return Err(format!("experts {experts:?} of {}", row.len()));
        }
        let mut slots = Vec::with_capacity(experts.len());
        let mut width = 0;
        for &e in experts {
            slots.push((width, columns(row, e)));
            width += columns(row, e);
        }
        let [_, hidden] = row.shape();
        let mut guard = SiteGuard::default();
        let mut put = |m: &Mat, by_row: bool| {
            let shape = if by_row { [width, hidden] } else { [m.out(), width] };
            Held::of(m.clone(), laid(row, m, experts, by_row), shape, device, &mut guard)
        };
        let gate = row.gate.as_ref().map(|g| put(g, true)).transpose()?;
        let (up, down) = (put(&row.up, true)?, put(&row.down, false)?);
        let bias = row.bias.as_ref().map(|b| {
            let v = laid_bias(row, b, experts);
            crate::backend::persistent(device, || Tensor::from_data(TensorData::new(v, [1, width]), (device, DType::F32)))
        });
        let mut slot_of = vec![None; row.len()];
        for (s, &e) in experts.iter().enumerate() {
            slot_of[e] = Some(u16::try_from(s).map_err(|e| e.to_string())?);
        }
        let owner = owners(row, &slots, width, &slot_of, device);
        let owner = crate::backend::persistent(device, || owner);
        // The device serves them now: what the upload read of the file is not
        // this process's to keep.
        for m in row.gate.iter().chain([&row.up, &row.down]) {
            for &e in experts {
                match m {
                    Mat::Blocks(w) if !std::ptr::eq(m, &raw const row.down) => w.split_rows(row.units(&(e..e + 1))).release_resident(),
                    _ => {}
                }
            }
        }
        if experts.len() == row.len()
            && let Mat::Blocks(w) = &row.down
        {
            w.release_resident();
        }
        Ok(Self { row: Arc::clone(row), device: device.clone(), gate, up, bias, down, owner, slots, width, _sites: guard })
    }

    #[must_use]
    pub const fn row(&self) -> &Arc<PackedRow> {
        &self.row
    }

    /// Are all its weights blocks?
    fn all_blocks(&self) -> bool {
        self.gate.iter().chain([&self.up, &self.down]).all(|h| h.blocks().is_some())
    }

    /// Has slot `slot` room for expert `e`?
    #[must_use]
    pub fn fits(&self, slot: usize, e: usize) -> bool {
        self.slots.get(slot).is_some_and(|s| e < self.row.len() && columns(&self.row, e) <= s.1)
    }

    /// Say on the card whose units are whose, by `slot_of` (expert → slot);
    /// done once what this returns has been waited for.
    pub(super) fn own(&self, slot_of: &[Option<u16>]) -> Tensor<1> {
        super::kquant_gpu::write_rows(&self.owner, owners(&self.row, &self.slots, self.width, slot_of, &self.device), 0)
    }

    /// Write expert `e` over what is in `slot`. Nobody may own its units
    /// meanwhile; `done` gets what to wait for.
    ///
    /// # Errors
    /// It does not fit.
    pub(super) fn write(&self, e: usize, slot: usize, done: &mut Vec<Tensor<1>>) -> Result<(), String> {
        if !self.fits(slot, e) {
            return Err(format!("expert {e} does not fit slot {slot}"));
        }
        let (at, n) = (self.slots[slot].0, columns(&self.row, e));
        let hidden = self.row.up.inp();
        let put = |held: &Held, m: &Mat, by_row: bool| -> Result<Tensor<1>, String> {
            let [out, inp] = if by_row { [n, hidden] } else { [m.out(), n] };
            let bytes = laid(&self.row, m, &[e], by_row);
            match (held, m) {
                (Held::Blocks(site), Mat::Blocks(w)) => {
                    let (into, code, ..) = site.gpu_native().ok_or("not as stored")?.parts();
                    let new = super::kquant_gpu::words_on(&KQuantWeight::new(w.kind, out, inp, bytes).ok_or("not whole blocks")?, &self.device);
                    if by_row {
                        return Ok(super::kquant_gpu::write_rows(&into, new, at));
                    }
                    let first = at / super::kquant_gpu::block_values(code) * super::kquant_gpu::block_words(code);
                    Ok(Tensor::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_write_cols(into.into_dispatch(), new.into_dispatch(), first)))
                }
                (Held::Floats(into), Mat::Floats(w)) => {
                    let new = Tensor::<2>::from_data(TensorData::from_bytes_vec(bytes, [out, inp], w.dtype), (&self.device, w.dtype));
                    Ok(write_floats(into, new, if by_row { [at, 0] } else { [0, at] }))
                }
                _ => Err("not as stored".into()),
            }
        };
        for (held, m) in self.gate.iter().zip(&self.row.gate).chain([(&self.up, &self.row.up)]) {
            done.push(put(held, m, true)?);
        }
        done.push(put(&self.down, &self.row.down, false)?);
        if let (Some(b), Some(v)) = (&self.bias, &self.row.bias) {
            let new = Tensor::<2>::from_data(TensorData::new(laid_bias(&self.row, v, &[e]), [1, n]), (&self.device, DType::F32));
            done.push(write_floats(b, new, [0, at]));
        }
        Ok(())
    }

    /// `Σ w · expert(x)` for the rows `x [m, hidden]` over the experts that
    /// are here and that `route [m, 2k]` names (weights, then ids): `[m,
    /// out]` f32. Nothing is read back.
    #[must_use]
    pub fn run(self: &Arc<Self>, x: Tensor<2>, route: &Tensor<2>) -> Tensor<2> {
        use super::launch::{Later, Shape};
        let x = x.cast(FloatDType::F32);
        let [m, inp] = x.dims();
        let level = self.level(m);
        if level == 0 {
            return self.apart(x, route);
        }
        let tiles = |level: u32| Cores::of(level).and_then(|c| self.tiles(x.clone(), route, c));
        if crate::flex::switches::half_prefill_forced() {
            return tiles(level).unwrap_or_else(|| self.apart(x.clone(), route));
        }
        let kinds = [self.gate.as_ref(), Some(&self.up), Some(&self.down)].into_iter().flatten().filter_map(Held::blocks).fold(0, |k, w| k * 8 + w.parts().1 as usize);
        let shape = Shape {
            kernel: "packed-prefill-v1",
            device: format!("{:?}", self.device),
            dims: [inp, self.width, kinds, m.next_power_of_two(), level as usize, usize::from(self.row.act != super::Activation::Silu), 0, 0],
        };
        let (c, _) = super::launch::pick(&shape, || [level, 0, 0], &|t| self.race(&x, route, level, t), || {
            // A waiting race keeps no weight alive.
            let weak: Weak<Self> = Arc::downgrade(self);
            let k = route.dims()[1] / 2;
            Later {
                bytes: (4 * 3 * m * self.width + 4 * inp * self.width) as u64,
                long: true,
                race: Box::new(move |t| {
                    let bank = weak.upgrade()?;
                    let x = Tensor::ones([m, inp], (&bank.device, DType::F32));
                    let route = super::residency::made_up(m, bank.row.len(), k, m, &bank.device);
                    bank.race(&x, &route, level, t)
                }),
            }
        });
        tiles(c[0]).unwrap_or_else(|| self.apart(x.clone(), route))
    }

    /// Has [`Self::framed`] kernels for its experts?
    #[must_use]
    pub fn frames(&self) -> bool {
        // The framed launches are the CUDA card's; elsewhere the bank runs
        // its three products apart ([`Self::apart`]).
        super::kquant_gpu::supported(&self.device)
            && super::framed_gpu::units_fit(self.row.act, self.gate.is_some())
            && self.gate.iter().chain([&self.up, &self.down]).all(Held::frames)
            && !super::refarith::enabled()
    }

    /// Is every expert of the row here, in room of its own?
    fn all(&self) -> bool {
        self.slots.len() == self.row.len() && self.slots.iter().enumerate().all(|(e, s)| s.1 == columns(&self.row, e))
    }

    /// Gate (where there is one), up and down as the framed kernels read
    /// them.
    fn units(&self) -> Option<super::framed_gpu::Units> {
        let gate = match &self.gate {
            Some(g) => Some(g.framed()?),
            None => None,
        };
        Some((gate, self.up.framed()?, self.down.framed()?))
    }

    /// For one decode row `x`, `around` it what stands there: the experts
    /// `choice` names, `None`: every one of the row with weight one, and in
    /// the same launches all of `beside`, a bank of one expert.
    ///
    /// # Panics
    /// Without the kernels ([`Self::frames`]), or experts elsewhere where all
    /// are to run.
    #[must_use]
    pub fn framed(&self, choice: Option<super::Choice<'_>>, beside: Option<&Self>, x: Tensor<2>, around: super::Around<'_>) -> Tensor<2> {
        assert!(choice.is_some() || self.all(), "every expert is to run and some are elsewhere");
        let bias = [self.bias.clone(), beside.and_then(|b| b.bias.clone())];
        let beside = beside.map(|b| b.units().expect("a bank with kernels"));
        super::framed_gpu::units(self.units().expect("a bank with kernels"), choice.map(|c| (c, &self.owner)), beside, bias, self.row.act, x, around)
    }

    /// Can `other` run in [`Self::framed`] with this?
    fn takes(&self, other: &Self) -> bool {
        other.frames() && other.all() && other.row.len() == 1 && other.row.act == self.row.act && other.device == self.device
    }

    /// The first of `execs` that runs in the same launches as these.
    pub(super) fn beside<'a>(&self, execs: &'a [Arc<dyn ExpertExec>]) -> Option<(usize, &'a Arc<Self>)> {
        execs.iter().enumerate().find_map(|(i, x)| x.bank().filter(|b| self.takes(b)).map(|b| (i, b)))
    }

    /// Times the ways a prompt can go: 0 the three products by their own
    /// routes, else the tiles' levels.
    fn race(&self, x: &Tensor<2>, route: &Tensor<2>, level: u32, t: &super::launch::Timer<'_>) -> Option<(super::launch::Config, f64)> {
        let held = std::cell::RefCell::new(None);
        let run = |c: super::launch::Config| *held.borrow_mut() = Cores::of(c[0]).map_or_else(|| Some(self.apart(x.clone(), route)), |cores| self.tiles(x.clone(), route, cores));
        let best = t.fastest((0..=level).rev().map(|a| [a, 0, 0]), 1, &run, &|| {
            let _ = Device::sync(&self.device);
        })?;
        if crate::auto::trace_on() {
            eprintln!("[mummu] experts end to end, {} units, m={}: way {} {:.3} ms", self.width, x.dims()[0], best.0[0], best.1);
        }
        Some(best)
    }

    /// How far tiles may round `m` rows here, 0: not at all.
    fn level(&self, m: usize) -> u32 {
        use crate::flex::switches;
        let level = if m > 1 && switches::half_prefill_on() && !super::refarith::enabled() { u32::from(switches::lossy_prefill()) } else { 0 };
        if level > 0 && self.gate.is_some() && self.all_blocks() && super::kquant_gpu::gates(self.row.act) && super::tile_gpu::supported(&self.device) { level } else { 0 }
    }

    /// The three products apart, exact where their routes are.
    fn apart(&self, x: Tensor<2>, route: &Tensor<2>) -> Tensor<2> {
        let act = self.row.act;
        // One row: gate and up in one pass over it.
        let one = (x.dims()[0] == 1).then(|| self.gate.as_ref()?.blocks()?.swiglu(self.up.blocks()?, x.clone(), act)).flatten();
        let mid = one.unwrap_or_else(|| {
            let up = self.up.product(x.clone());
            match (&self.gate, &self.bias) {
                (Some(g), _) => act.gate(g.product(x), up),
                (None, Some(b)) => act.apply(up.add(b.clone())),
                (None, None) => act.apply(up),
            }
        });
        let mid = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_weigh(mid.cast(FloatDType::F32).into_dispatch(), route.clone().into_dispatch(), self.owner.clone().into_dispatch()));
        self.down.product(mid)
    }

    /// All of it in tiles.
    fn tiles(&self, x: Tensor<2>, route: &Tensor<2>, cores: Cores) -> Option<Tensor<2>> {
        let _s = crate::prof::scope("moe.packed.tiles");
        let gelu = match self.row.act {
            super::Activation::Silu => 0,
            super::Activation::GeluTanh => super::tile_gpu::GELU,
            _ => return None,
        };
        let ((g, cg, ..), (u, cu, ..), (d, cd, out, _)) = (self.gate.as_ref()?.blocks()?.parts(), self.up.blocks()?.parts(), self.down.blocks()?.parts());
        Some(Tensor::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_tiles(
            x.into_dispatch(),
            g.into_dispatch(),
            u.into_dispatch(),
            d.into_dispatch(),
            route.clone().into_dispatch(),
            self.owner.clone().into_dispatch(),
            [cg, cu | gelu, cd],
            [self.width, out],
            cores,
        )))
    }
}

/// [`PackedOps::packed_write_floats`].
fn write_floats(into: &Tensor<2>, new: Tensor<2>, at: [usize; 2]) -> Tensor<1> {
    Tensor::from_dispatch(<burn::backend::Dispatch as PackedOps>::packed_write_floats(into.clone().into_dispatch(), new.into_dispatch(), at))
}

/// [`PackedBank::owner`] of a bank whose experts are where `slot_of` says.
fn owners(row: &PackedRow, slots: &[(usize, usize)], width: usize, slot_of: &[Option<u16>], device: &Device) -> Tensor<2, Int> {
    let mut v = vec![NOBODY; width / LANE];
    for (e, s) in slot_of.iter().enumerate().filter_map(|(e, s)| Some((e, (*s)?))) {
        let at = slots[usize::from(s)].0;
        v[at / LANE..(at + columns(row, e)) / LANE].fill(u32::try_from(e).expect("experts fit u32"));
    }
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [1, n]), (device, DType::U32))
}

/// Expert `e` as its bank runs it: alone, for whoever asks for one.
pub struct PackedCopy {
    bank: Arc<PackedBank>,
    e: usize,
    /// The choice of it alone, made once: a recorded step has to find it on
    /// the card.
    alone: std::sync::OnceLock<Tensor<2>>,
}

impl PackedCopy {
    #[must_use]
    pub const fn new(bank: Arc<PackedBank>, e: usize) -> Self {
        Self { bank, e, alone: std::sync::OnceLock::new() }
    }
}

impl ExpertExec for PackedCopy {
    fn tier(&self) -> crate::tier::Tier {
        super::packed::PackedExpert { row: Arc::clone(&self.bank.row), e: self.e }.tier()
    }

    fn resident_bytes(&self) -> u64 {
        bytes_of(&self.bank.row, self.e)
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&self.bank.device, DType::F32));
        self.run_tensor_resident(x).into_data().convert::<f32>().try_into_vec::<f32>().expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let (caller, dtype) = (x.device(), x.dtype());
        crate::backend::move_to(self.run_tensor_resident(x), &caller).cast(dtype)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        let x = crate::backend::move_to(x, &self.bank.device);
        let route = self.alone.get_or_init(|| Tensor::from_data(TensorData::new(vec![1.0, mummu_num::f32_from_usize(self.e)], [1, 2]), (&self.bank.device, DType::F32)));
        let route = route.clone().repeat_dim(0, x.dims()[0]);
        self.bank.run(x, &route)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.bank.device == *device
    }

    fn bank(&self) -> Option<&Arc<PackedBank>> {
        Some(&self.bank)
    }

    fn act(&self) -> Option<super::Activation> {
        self.bank.row.gate.as_ref().map(|_| self.bank.row.act)
    }
}

/// `active` as a route for the rows of one batch, `[rows, 2k]`: weights, then
/// ids, a token with fewer than `k` filled up with weight 0.
pub(super) fn route_of(active: &[super::residency::Routed<'_>], rows: usize, device: &Device) -> Tensor<2> {
    let mut filled = vec![0usize; rows];
    active.iter().flat_map(|(_, (r, _))| r).for_each(|&r| filled[r as usize] += 1);
    let k = filled.iter().copied().max().unwrap_or(0).max(1);
    let mut v = vec![0f32; rows * 2 * k];
    for row in v.chunks_exact_mut(2 * k) {
        // No expert: what is not written over names none.
        row[k..].fill(-1.0);
    }
    filled.fill(0);
    for (e, (r, w)) in active {
        for (&r, &w) in r.iter().zip(w) {
            let (r, s) = (r as usize, filled[r as usize]);
            v[r * 2 * k + s] = w;
            v[r * 2 * k + k + s] = mummu_num::f32_from_usize(*e);
            filled[r] += 1;
        }
    }
    Tensor::from_data(TensorData::new(v, [rows, 2 * k]), (device, DType::F32))
}

#[backend_extension(
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
#[allow(clippy::too_many_arguments)]
/// What a bank of experts end to end runs beside the products of a dense
/// part.
pub trait PackedOps: Backend {
    /// `mid [m, units]` f32, each unit times the weight `route [m, 2k]` gives
    /// the expert `owner` says it belongs to, 0 for one it does not name.
    fn packed_weigh(mid: FloatTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>) -> FloatTensor<Self>;
    /// `(act(x · gate) ⊙ (x · up) ⊙ weight) · down`, as
    /// [`super::tile_gpu::TileGpuOps::kq_tiles_swiglu`] with the weights
    /// between its products.
    fn packed_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self>;
    /// `x [1, in]` f32 times the rows of `w [out, in]` f32, f16 or bf16, `in`
    /// a multiple of 4: `[1, out]`, exact but for the sum's order.
    fn packed_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
    /// `x [m, in]` f32 times the rows of `w [out, in]` f16 or bf16: `[m,
    /// out]`, `x` rounded to f16, summed in f32.
    fn packed_half(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
    /// Write `new [rows, n]` over columns `at..at + n` of `into`, in its own
    /// buffer; done once the scalar has been waited for.
    fn packed_write_cols(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self>;
    /// The same for f32, f16 and bf16 in their own type, from row `at[0]` and
    /// column `at[1]` on.
    fn packed_write_floats(into: FloatTensor<Self>, new: FloatTensor<Self>, at: [usize; 2]) -> FloatTensor<Self>;
    /// `w [out, in]` floats seen as their words, `[out, words]` u32 over the
    /// same buffer: what the framed kernels read.
    fn packed_words(w: FloatTensor<Self>, words: usize) -> IntTensor<Self>;
}

mod cube_impl {
    use super::{LANE, PackedOps};
    use crate::nn::tile_gpu::Cores;
    #[cfg(feature = "cuda")]
    use crate::nn::tile_gpu::cube_impl::product;
    #[cfg(feature = "cuda")]
    use crate::nn::tile_int_gpu as int_tiles;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    #[cfg(feature = "cuda")]
    use burn_cubecl::kernel::cast;
    use burn_cubecl::{CubeBackend, CubeRuntime, ops::numeric::empty_device_dtype, tensor::CubeTensor};
    use crate::nn::kquant_gpu::cube_impl::into_contiguous;
    use cubecl::prelude::*;
    use half::f16;

    /// One invocation a lane of units and row.
    #[cube(launch)]
    fn weigh_kernel<F: Float>(mid: &Tensor<F>, route: &Tensor<f32>, owner: &Tensor<u32>, out: &mut Tensor<F>, lanes: u32, k: u32) {
        let lanes = usize::cast_from(lanes);
        let k = usize::cast_from(k);
        let id = ABSOLUTE_POS;
        if id < out.shape(0) * lanes {
            let r = id / lanes;
            let lane = id % lanes;
            let who = f32::cast_from(owner[lane]);
            let chosen = r * route.stride(0);
            let mut w = 0.0f32;
            for j in 0..k {
                // A choice that is not here has weight 0 on any id.
                if route[chosen + k + j] == who {
                    w += route[chosen + j];
                }
            }
            let from = r * mid.stride(0) + lane * comptime!(LANE);
            let to = r * out.stride(0) + lane * comptime!(LANE);
            #[unroll]
            for i in 0..32usize {
                out[to + i] = F::cast_from(f32::cast_from(mid[from + i]) * w);
            }
        }
    }

    fn weigh<R: CubeRuntime>(mid: CubeTensor<R>, route: CubeTensor<R>, owner: CubeTensor<R>) -> CubeTensor<R> {
        let (mid, route, owner) = (into_contiguous(mid), into_contiguous(route), into_contiguous(owner));
        let [m, units] = mid.meta.shape().dims::<2>();
        let [rows, wide] = route.meta.shape().dims::<2>();
        let lanes = units / LANE;
        assert!(rows == m && units % LANE == 0 && owner.meta.shape().num_elements() == lanes, "{rows} choices for {m} rows of {units} units");
        let out = empty_device_dtype(mid.client.clone(), mid.device.clone(), Shape::new([m, units]), mid.dtype);
        let small = |n: usize| u32::try_from(n).expect("units fit u32");
        let count = CubeCount::Static(small((m * lanes).div_ceil(64)), 1, 1);
        let client = mid.client.clone();
        let dim = CubeDim::new_1d(64);
        let (lanes, k) = (small(lanes), small(wide / 2));
        if mid.dtype == DType::F16 {
            weigh_kernel::launch::<f16, R>(&client, count, dim, mid.into_tensor_arg(), route.into_tensor_arg(), owner.into_tensor_arg(), out.clone().into_tensor_arg(), lanes, k);
        } else {
            weigh_kernel::launch::<f32, R>(&client, count, dim, mid.into_tensor_arg(), route.into_tensor_arg(), owner.into_tensor_arg(), out.clone().into_tensor_arg(), lanes, k);
        }
        out
    }

    /// `out[row] = x · w[row]`: a plane a row, its lanes every 32nd run of 4.
    #[cube(launch)]
    fn row_kernel<F: Float, N: Size>(x: &Tensor<Vector<f32, N>>, w: &Tensor<Vector<F, N>>, out: &mut Tensor<f32>, #[comptime] rows: u32) {
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        let lane = usize::cast_from(UNIT_POS_X);
        let mut acc = Vector::<f32, N>::new(0.0f32);
        if row < out.shape(1) {
            let from = row * w.stride(0) / 4;
            let runs = x.shape(1) / 4;
            let mut b = lane;
            while b + 96 < runs {
                // All loads before the first product.
                let (w0, w1, w2, w3) = (w[from + b], w[from + b + 32], w[from + b + 64], w[from + b + 96]);
                let (x0, x1, x2, x3) = (x[b], x[b + 32], x[b + 64], x[b + 96]);
                acc += Vector::<f32, N>::cast_from(w0) * x0;
                acc += Vector::<f32, N>::cast_from(w1) * x1;
                acc += Vector::<f32, N>::cast_from(w2) * x2;
                acc += Vector::<f32, N>::cast_from(w3) * x3;
                b += 128;
            }
            while b < runs {
                acc += Vector::<f32, N>::cast_from(w[from + b]) * x[b];
                b += 32;
            }
        }
        let mut sum = 0.0f32;
        #[unroll]
        for i in 0..4usize {
            sum += acc.extract(i);
        }
        let total = plane_sum(sum);
        if row < out.shape(1) && lane == 0 {
            out[row] = total;
        }
    }

    #[cube(launch)]
    fn write_at_kernel<N: Numeric>(into: &mut Tensor<N>, new: &Tensor<N>, done: &mut Tensor<f32>, row: u32, col: u32) {
        let cols = new.shape(1);
        let i = ABSOLUTE_POS;
        if i < new.shape(0) * cols {
            let (r, c) = (i / cols, i % cols);
            let to = (usize::cast_from(row) + r) * into.stride(0) + usize::cast_from(col) + c;
            into[to] = new[r * new.stride(0) + c];
        }
        if i == 0 {
            done[0] = 1.0f32;
        }
    }

    fn write_at<N: Numeric, R: CubeRuntime>(into: CubeTensor<R>, new: CubeTensor<R>, [row, col]: [usize; 2]) -> CubeTensor<R> {
        let client = into.client.clone();
        let done = empty_device_dtype(client.clone(), into.device.clone(), Shape::new([1]), DType::F32);
        let [rows, cols] = new.meta.shape().dims::<2>();
        let [have, wide] = into.meta.shape().dims::<2>();
        assert!(row + rows <= have && col + cols <= wide, "[{rows}, {cols}] at [{row}, {col}] of [{have}, {wide}]");
        let small = |n: usize| u32::try_from(n).expect("words fit u32");
        write_at_kernel::launch::<N, R>(&client, CubeCount::Static(small((rows * cols).div_ceil(256)), 1, 1), CubeDim::new_1d(256), into.into_tensor_arg(), new.into_tensor_arg(), done.clone().into_tensor_arg(), small(row), small(col));
        done
    }

    impl<R: CubeRuntime> PackedOps for CubeBackend<R> {
        fn packed_weigh(mid: FloatTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>) -> FloatTensor<Self> {
            weigh(mid, route, owner)
        }

        fn packed_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self> {
            // The tiles are register-level `mma`: the CUDA card's alone,
            // and [`super::PackedBank::level`] never offers them elsewhere.
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (x, gate, up, down, route, owner, codes, outs, cores);
                panic!("packed tiles run on the CUDA card only");
            }
            #[cfg(feature = "cuda")]
            {
            let x = into_contiguous(x);
            if cores == Cores::Int {
                let mid = int_tiles::product(&int_tiles::quantize(&x), x.meta.shape()[1], &gate, Some(&up), None, (codes[0], codes[1]), outs[0], DType::F16);
                let mid = weigh(mid, route, owner);
                return int_tiles::product(&int_tiles::quantize(&mid), outs[0], &down, None, None, (codes[2], codes[2]), outs[1], DType::F32);
            }
            let sums = cores == Cores::F16Sums;
            let mid = product(&cast(x, DType::F16), &gate, Some(&up), None, (codes[0], codes[1]), sums, outs[0], DType::F16);
            product(&weigh(mid, route, owner), &down, None, None, (codes[2], codes[2]), sums, outs[1], DType::F32)
            }
        }

        fn packed_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
            const ROWS: u32 = 4;
            let x = into_contiguous(x);
            let w = if w.meta.strides()[1] == 1 && w.meta.strides()[0] % 4 == 0 { w } else { into_contiguous(w) };
            let [rows, inp] = w.meta.shape().dims::<2>();
            assert!(x.meta.shape().dims::<2>() == [1, inp] && inp % 4 == 0, "{:?} times rows of {inp}", x.meta.shape());
            let client = x.client.clone();
            let out = empty_device_dtype(client.clone(), x.device.clone(), Shape::new([1, rows]), DType::F32);
            let count = CubeCount::Static(u32::try_from(rows.div_ceil(ROWS as usize)).expect("rows fit u32"), 1, 1);
            let dim = CubeDim::new_2d(32, ROWS);
            let dtype = w.dtype;
            let (x, w, o) = (x.into_tensor_arg(), w.into_tensor_arg(), out.clone().into_tensor_arg());
            match dtype {
                DType::F16 => row_kernel::launch::<f16, R>(&client, count, dim, 4, x, w, o, ROWS),
                DType::BF16 => row_kernel::launch::<half::bf16, R>(&client, count, dim, 4, x, w, o, ROWS),
                _ => row_kernel::launch::<f32, R>(&client, count, dim, 4, x, w, o, ROWS),
            }
            out
        }

        fn packed_half(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
            use burn_cubecl::kernel::matmul::{MatmulStrategy, matmul};
            let x = cast(into_contiguous(x), DType::F16);
            // The product reads bf16 rows as f16 ones (cubecl 0.11.0-pre.3,
            // 2026-12-28: off by 39 times the answer). They are f16 while it
            // runs, which holds every bit of a weight above 6e-5.
            let w = if w.dtype == DType::BF16 { cast(into_contiguous(w), DType::F16) } else { w };
            matmul(x, burn_cubecl::ops::permute(w, &[1, 0]), None, MatmulStrategy::default(), DType::F32).expect("f16 matmul with f32 output launches")
        }

        fn packed_write_cols(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self> {
            write_at::<u32, R>(into, new, [0, at])
        }

        fn packed_write_floats(into: FloatTensor<Self>, new: FloatTensor<Self>, at: [usize; 2]) -> FloatTensor<Self> {
            assert_eq!(into.dtype, new.dtype, "written as it is stored");
            match into.dtype {
                DType::F16 => write_at::<f16, R>(into, new, at),
                DType::BF16 => write_at::<half::bf16, R>(into, new, at),
                DType::F32 => write_at::<f32, R>(into, new, at),
                other => panic!("{other:?} is no stored float"),
            }
        }

        fn packed_words(w: FloatTensor<Self>, words: usize) -> IntTensor<Self> {
            let [out, inp] = w.meta.shape().dims::<2>();
            assert!(w.meta.strides() == [inp, 1] && inp * w.dtype.size() == words * 4, "floats back to back: {:?} as {words} words a row", w.meta);
            let meta = cubecl::zspace::metadata::Metadata::new([out, words], [words, 1]);
            CubeTensor::new(w.client.clone(), w.handle.clone(), meta, w.device.clone(), DType::U32)
        }
    }
}

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::PackedOps;
    use crate::nn::tile_gpu::Cores;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Copy, Debug)]
    enum What {
        Weigh,
        Tiles { codes: [u32; 3], outs: [usize; 2], cores: Cores },
        Half,
        Row,
        Cols { at: usize },
        Floats { at: [usize; 2] },
        Words { words: usize },
    }

    #[derive(Clone, Debug)]
    struct Packed<B> {
        desc: CustomOpIr,
        what: What,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + PackedOps> Operation<B1::FusionRuntime> for Packed<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ins = &self.desc.inputs;
            if let What::Words { words } = self.what {
                let y = B1::packed_words(handles.get_float_tensor::<B1>(&ins[0]), words);
                handles.register_int_tensor::<B1>(&self.desc.outputs[0].id, y);
                return;
            }
            let y = match self.what {
                What::Weigh => {
                    let (mid, route) = (handles.get_float_tensor::<B1>(&ins[0]), handles.get_float_tensor::<B1>(&ins[1]));
                    B1::packed_weigh(mid, route, handles.get_int_tensor::<B1>(&ins[2]))
                }
                What::Tiles { codes, outs, cores } => {
                    let (x, route) = (handles.get_float_tensor::<B1>(&ins[0]), handles.get_float_tensor::<B1>(&ins[4]));
                    let [g, u, d, owner] = [1, 2, 3, 5].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    B1::packed_tiles(x, g, u, d, route, owner, codes, outs, cores)
                }
                What::Half => {
                    let (x, w) = (handles.get_float_tensor::<B1>(&ins[0]), handles.get_float_tensor::<B1>(&ins[1]));
                    B1::packed_half(x, w)
                }
                What::Row => {
                    let (x, w) = (handles.get_float_tensor::<B1>(&ins[0]), handles.get_float_tensor::<B1>(&ins[1]));
                    B1::packed_row(x, w)
                }
                What::Cols { at } => {
                    let [into, new] = [0, 1].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    B1::packed_write_cols(into, new, at)
                }
                What::Floats { at } => {
                    let [into, new] = [0, 1].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    B1::packed_write_floats(into, new, at)
                }
                What::Words { .. } => unreachable!("words answer an int tensor, registered apart"),
            };
            handles.register_float_tensor::<B1>(&self.desc.outputs[0].id, y);
        }
    }

    fn register<B: FusionBackend + PackedOps>(client: &burn_fusion::Client<B::FusionRuntime>, name: &'static str, inputs: &[TensorIr], shape: Shape, what: What) -> FloatTensor<Fusion<B>> {
        let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
        let desc = CustomOpIr::new(name, inputs, &[o]);
        client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Packed::<B> { desc, what, _b: core::marker::PhantomData }).output()
    }

    impl<B: FusionBackend + PackedOps> PackedOps for Fusion<B> {
        fn packed_weigh(mid: FloatTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>) -> FloatTensor<Self> {
            let (client, shape) = (mid.client.clone(), mid.shape.clone());
            register::<B>(&client, "mummu_packed_weigh", &[mid.into_ir(), route.into_ir(), owner.into_ir()], shape, What::Weigh)
        }

        fn packed_tiles(x: FloatTensor<Self>, gate: IntTensor<Self>, up: IntTensor<Self>, down: IntTensor<Self>, route: FloatTensor<Self>, owner: IntTensor<Self>, codes: [u32; 3], outs: [usize; 2], cores: Cores) -> FloatTensor<Self> {
            let (client, shape) = (x.client.clone(), Shape::new([x.shape[0], outs[1]]));
            register::<B>(&client, "mummu_packed_tiles", &[x.into_ir(), gate.into_ir(), up.into_ir(), down.into_ir(), route.into_ir(), owner.into_ir()], shape, What::Tiles { codes, outs, cores })
        }

        fn packed_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
            let (client, shape) = (x.client.clone(), Shape::new([1, w.shape[0]]));
            register::<B>(&client, "mummu_packed_row", &[x.into_ir(), w.into_ir()], shape, What::Row)
        }

        fn packed_half(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
            let (client, shape) = (x.client.clone(), Shape::new([x.shape[0], w.shape[0]]));
            register::<B>(&client, "mummu_packed_half", &[x.into_ir(), w.into_ir()], shape, What::Half)
        }

        fn packed_write_cols(into: IntTensor<Self>, new: IntTensor<Self>, at: usize) -> FloatTensor<Self> {
            let client = into.client.clone();
            register::<B>(&client, "mummu_packed_write_cols", &[into.into_ir(), new.into_ir()], Shape::new([1]), What::Cols { at })
        }

        fn packed_write_floats(into: FloatTensor<Self>, new: FloatTensor<Self>, at: [usize; 2]) -> FloatTensor<Self> {
            let client = into.client.clone();
            register::<B>(&client, "mummu_packed_write_floats", &[into.into_ir(), new.into_ir()], Shape::new([1]), What::Floats { at })
        }

        fn packed_words(w: FloatTensor<Self>, words: usize) -> IntTensor<Self> {
            let client = w.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([w.shape[0], words]), DType::U32);
            let desc = CustomOpIr::new("mummu_packed_words", &[w.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Packed::<B> { desc, what: What::Words { words }, _b: core::marker::PhantomData }).output()
        }
    }
}
