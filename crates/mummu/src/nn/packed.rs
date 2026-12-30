//! A layer's experts end to end, as a compact file stores them
//! ([`PackedRow`]): every projection is one matrix over the units of all
//! experts, in the type the file gave it, and an expert is a span of units.
//!
//! - `gate` and `up` have a row a unit, experts one behind the other.
//! - `down` has a row an output and a column a unit. A row is made of blocks,
//!   so every expert's columns start at a block: its width is rounded up and
//!   the columns nobody fills are zero.
//!
//! So neighbours that run for the same tokens are one span, and run as one
//! product each way ([`spans`]): a layer with every expert on costs what the
//! layer it was split from costs, and one with some off costs a product more
//! for every gap. Between the products every unit is multiplied by its
//! expert's weight and put at its column ([`PackedRow::spread`]), instead of
//! a sum over the experts' answers behind them.

use std::ops::Range;
use std::sync::Arc;

use burn::tensor::{DType, Device, Tensor, TensorData};
use rayon::prelude::*;

use super::Activation;
use super::kquant::{self, Acts, Blocks, KQuantWeight, Kind, Site};
use super::moe::ExpertExec;
use super::residency::Routed;

/// A matrix of floats as a file stores them, `out` rows of `inp`.
#[derive(Debug, Clone)]
pub struct FloatRows {
    pub out: usize,
    pub inp: usize,
    /// f32, f16 or bf16; little-endian.
    pub dtype: DType,
    bytes: Blocks,
    /// Values from one row to the next.
    pitch: usize,
}

/// The f16 `raw` as f32.
#[cfg(target_arch = "aarch64")]
fn widened(raw: &[u8], to: &mut [f32]) {
    let ((fours, tail), (into, rest)) = (raw.as_chunks::<8>(), to.as_chunks_mut::<4>());
    for (t, b) in into.iter_mut().zip(fours) {
        // SAFETY: `fcvtl` from half to single is in every aarch64; the load
        // reads the 8 bytes of `b`, the store writes the 4 floats of `t`.
        unsafe {
            let v: std::arch::aarch64::float32x4_t;
            std::arch::asm!("ldr {v:d}, [{b}]", "fcvtl {v:v}.4s, {v:v}.4h", v = out(vreg) v, b = in(reg) b.as_ptr(), options(pure, readonly, nostack));
            std::arch::aarch64::vst1q_f32(t.as_mut_ptr(), v);
        }
    }
    rest.iter_mut().zip(tail.as_chunks::<2>().0).for_each(|(t, b)| *t = half::f16::from_le_bytes(*b).to_f32());
}

/// The f16 `raw` as f32.
#[cfg(not(target_arch = "aarch64"))]
fn widened(raw: &[u8], to: &mut [f32]) {
    use half::slice::HalfFloatSliceExt as _;
    // SAFETY: any two bytes are an f16; only the aligned middle is read as
    // such.
    let (a, mid, b) = unsafe { raw.align_to::<half::f16>() };
    if cfg!(target_endian = "little") && a.is_empty() && b.is_empty() {
        mid.convert_to_f32_slice(to);
    } else {
        to.iter_mut().zip(raw.as_chunks::<2>().0).for_each(|(t, b)| *t = half::f16::from_le_bytes(*b).to_f32());
    }
}

impl FloatRows {
    /// `None` when `bytes` are not that many values, or of another type.
    #[must_use]
    pub fn new(dtype: DType, out: usize, inp: usize, bytes: impl Into<Blocks>) -> Option<Self> {
        let bytes = bytes.into();
        (matches!(dtype, DType::F32 | DType::F16 | DType::BF16) && bytes.len() == out * inp * dtype.size()).then_some(Self { out, inp, dtype, bytes, pitch: inp })
    }

    /// `values` as they are, a row after another.
    #[must_use]
    pub fn of(values: &[f32], out: usize, inp: usize) -> Self {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Self::new(DType::F32, out, inp, bytes).expect("as many values as rows and inputs make")
    }

    const fn size(&self) -> usize {
        self.dtype.size()
    }

    /// Rows `rows` over inputs `cols`: a window of the same bytes.
    fn part(&self, rows: &Range<usize>, cols: &Range<usize>) -> Self {
        let n = self.size();
        let at = |r: usize, c: usize| (r * self.pitch + c) * n;
        let span = if rows.is_empty() || cols.is_empty() { 0..0 } else { at(rows.start, cols.start)..at(rows.end - 1, cols.end) };
        Self { out: rows.len(), inp: cols.len(), dtype: self.dtype, bytes: self.bytes.slice(span), pitch: self.pitch }
    }

    fn raw(&self, o: usize) -> &[u8] {
        let n = self.size();
        if self.inp == 0 {
            return &[];
        }
        &self.bytes[o * self.pitch * n..(o * self.pitch + self.inp) * n]
    }

    /// Row `o` as numbers.
    fn row(&self, o: usize, to: &mut [f32]) {
        let raw = self.raw(o);
        if self.dtype == DType::BF16 {
            // The upper half of an f32: no branch for NaN, so that it is one
            // shift a register.
            to.iter_mut().zip(raw.as_chunks::<2>().0).for_each(|(t, b)| *t = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16));
        } else if self.dtype == DType::F16 {
            widened(raw, to);
        } else {
            to.iter_mut().zip(raw.as_chunks::<4>().0).for_each(|(t, b)| *t = f32::from_le_bytes(*b));
        }
    }

    fn rows(&self, r: Range<usize>) -> Vec<f32> {
        let mut v = vec![0f32; r.len() * self.inp];
        if self.inp > 0 {
            v.chunks_exact_mut(self.inp).zip(r).for_each(|(v, o)| self.row(o, v));
        }
        v
    }

    /// `x [m, inp]` times this: `[m, out]`. A tile of rows at a time is made
    /// f32, inside the product.
    fn product(&self, x: &[f32], m: usize) -> Vec<f32> {
        const TILE: usize = 32;
        assert_eq!(x.len(), m * self.inp, "activation shape");
        let mut y = vec![0f32; m * self.out];
        let yp = y.as_mut_ptr() as usize;
        (0..self.out.div_ceil(TILE)).into_par_iter().for_each(|t| {
            let o0 = t * TILE;
            let n = TILE.min(self.out - o0);
            let tile = self.rows(o0..o0 + n);
            // SAFETY: each task owns columns `[o0, o0 + n)` of `y`, which
            // outlives the loop.
            unsafe { kquant::tile_product(x, &tile, [m, self.inp, n], (yp as *mut f32).add(o0), self.out) };
        });
        y
    }
}

/// One projection of a layer's experts, in the type its file gave it.
#[derive(Debug, Clone)]
pub enum Mat {
    Blocks(KQuantWeight),
    Floats(FloatRows),
}

impl Mat {
    #[must_use]
    pub const fn out(&self) -> usize {
        match self {
            Self::Blocks(w) => w.out,
            Self::Floats(w) => w.out,
        }
    }

    #[must_use]
    pub const fn inp(&self) -> usize {
        match self {
            Self::Blocks(w) => w.inp,
            Self::Floats(w) => w.inp,
        }
    }

    /// Stored bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match self {
            Self::Blocks(w) => w.bytes(),
            Self::Floats(w) => w.out * w.inp * w.size(),
        }
    }

    /// Values a block.
    #[must_use]
    pub const fn block(&self) -> usize {
        match self {
            Self::Blocks(w) => w.kind.block(),
            Self::Floats(_) => 1,
        }
    }

    /// Output rows `r`: a view.
    #[must_use]
    pub fn rows(&self, r: &Range<usize>) -> Self {
        match self {
            Self::Blocks(w) => Self::Blocks(w.split_rows(r.clone())),
            Self::Floats(w) => Self::Floats(w.part(r, &(0..w.inp))),
        }
    }

    /// Inputs `r`, whole blocks: a view.
    #[must_use]
    pub fn cols(&self, r: &Range<usize>) -> Self {
        match self {
            Self::Blocks(w) => Self::Blocks(w.split_cols(r)),
            Self::Floats(w) => Self::Floats(w.part(&(0..w.out), r)),
        }
    }

    /// Read output rows `r` in ahead of use, where they are a mapped
    /// file's pages (the disk tier's read-ahead). Bytes advised.
    pub fn prefetch_rows(&self, r: &Range<usize>) -> u64 {
        match self {
            Self::Blocks(w) => w.split_rows(r.clone()).prefetch(),
            Self::Floats(w) => {
                let n = w.size();
                if w.pitch == w.inp {
                    w.bytes.prefetch_range(r.start * w.pitch * n..r.end * w.pitch * n)
                } else {
                    r.clone().map(|o| w.bytes.prefetch_range(o * w.pitch * n..(o * w.pitch + w.inp) * n)).sum()
                }
            }
        }
    }

    /// Read inputs `r` of every row in ahead of use, as
    /// [`Self::prefetch_rows`].
    pub fn prefetch_cols(&self, r: &Range<usize>) -> u64 {
        match self {
            Self::Blocks(w) => w.split_cols(r).prefetch(),
            Self::Floats(w) => {
                let n = w.size();
                (0..w.out).map(|o| w.bytes.prefetch_range((o * w.pitch + r.start) * n..(o * w.pitch + r.end) * n)).sum()
            }
        }
    }

    /// Row `o`'s stored bytes over its inputs.
    pub(crate) fn gathered(&self) -> Vec<u8> {
        match self {
            Self::Blocks(w) => w.gathered(),
            Self::Floats(w) => (0..w.out).flat_map(|o| w.raw(o)).copied().collect(),
        }
    }

    /// Is it a view of a mapped file?
    #[cfg(test)]
    pub(crate) fn mapped(&self) -> bool {
        match self {
            Self::Blocks(w) => w.is_mapped(),
            Self::Floats(w) => matches!(w.bytes, Blocks::Mapped(..)),
        }
    }

    /// Do both read the same bytes in memory?
    #[cfg(test)]
    pub(crate) fn shares(&self, part: &Self) -> bool {
        let at = |m: &Self| match m {
            Self::Blocks(w) => w.place(),
            Self::Floats(w) => w.bytes.as_ptr_range(),
        };
        let (a, b) = (at(self), at(part));
        a.start <= b.start && b.end <= a.end
    }

    /// The storage tier it is, for labels.
    fn precision(&self) -> crate::pack::Precision {
        use crate::pack::Precision as P;
        match self {
            Self::Blocks(w) if matches!(w.kind, Kind::Q4K | Kind::Q5K | Kind::Mxfp4) => P::Q4,
            Self::Blocks(_) => P::Q8,
            Self::Floats(_) => P::F32,
        }
    }

    /// `x [m, inp]` times this: `[m, out]` on the host, blocks by the route
    /// raced for that shape.
    fn product(&self, x: Vec<f32>, m: usize) -> Vec<f32> {
        match self {
            Self::Floats(w) => w.product(&x, m),
            Self::Blocks(w) => {
                let x = Tensor::<2>::from_data(TensorData::new(x, [m, w.inp]), &crate::backend::cpu_device());
                values(Site::unlisted(w.clone()).forward(x))
            }
        }
    }

    /// Output rows `[o0, o0 + n)` of the product with one row, each handed to
    /// `p` as (output row, value).
    fn span(&self, x: &RowInput<'_>, o0: usize, n: usize, p: &mut dyn FnMut(usize, f32)) {
        const AT_ONCE: usize = 8;
        match self {
            Self::Blocks(w) => kquant::row_span(w, x.acts(w.kind), o0, n, p),
            Self::Floats(w) if w.dtype != DType::F32 && n > 0 && super::float_row::half_dot(&[], &[], false).is_some() => {
                for o in o0..o0 + n {
                    p(o, super::float_row::half_dot(x.x, w.raw(o), w.dtype == DType::BF16).expect("the processor has it"));
                }
            }
            Self::Floats(w) => {
                let mut y = [0f32; AT_ONCE];
                for from in (o0..o0 + n).step_by(AT_ONCE) {
                    let n = AT_ONCE.min(o0 + n - from);
                    super::float_row::dots(x.x, &w.rows(from..from + n), &mut y[..n]);
                    y[..n].iter().enumerate().for_each(|(i, &v)| p(from + i, v));
                }
            }
        }
    }
}

/// One row, quantized once for each kind of activation block read from it.
struct RowInput<'a> {
    x: &'a [f32],
    acts: [std::sync::OnceLock<Acts>; 2],
}

impl<'a> RowInput<'a> {
    fn new(x: &'a [f32]) -> Self {
        Self { x, acts: Default::default() }
    }

    fn acts(&self, kind: Kind) -> &Acts {
        // As `kquant_group::Shared::of`: outside the cell's lock.
        crate::init::once(&self.acts[usize::from(kind.is_flat())], || kquant::acts_row(kind, self.x))
    }

    /// Quantize for `w` now, so that no task waits for one that does.
    fn ready(&self, w: &Mat) {
        if let Mat::Blocks(w) = w {
            self.acts(w.kind);
        }
    }
}

fn values(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_into_vec::<f32>().expect("host values")
}

/// One layer's experts end to end.
#[derive(Debug)]
pub struct PackedRow {
    /// `None`: experts without a gate, `act` between their two matrices.
    pub gate: Option<Mat>,
    pub up: Mat,
    /// A value a unit, on `up`'s output.
    pub bias: Option<Vec<f32>>,
    pub down: Mat,
    pub act: Activation,
    /// The weights id of the file they are from.
    group: String,
    /// Where each expert's units start, and the end of the last.
    units: Vec<usize>,
    /// Where each expert's columns of `down` start, and the end of the last.
    cols: Vec<usize>,
}

/// Neighbouring experts that run for the same rows of a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct Span<'a> {
    pub experts: Range<usize>,
    pub rows: &'a [i32],
    /// An expert's weight on each of the rows.
    pub weights: Vec<&'a [f32]>,
}

/// `active`, ascending by expert, as the fewest spans.
#[must_use]
pub fn spans<'a>(active: &[Routed<'a>]) -> Vec<Span<'a>> {
    let mut out: Vec<Span<'a>> = Vec::new();
    for (e, (rows, weights)) in active {
        match out.last_mut().filter(|s| s.experts.end == *e && s.rows == rows) {
            Some(s) => {
                s.experts.end += 1;
                s.weights.push(weights);
            }
            None => out.push(Span { experts: *e..*e + 1, rows, weights: vec![weights] }),
        }
    }
    out
}

/// Neighbouring experts run together for rows of a batch any of them runs
/// for.
struct Joined {
    experts: Range<usize>,
    rows: Vec<i32>,
    /// `[rows, experts]`; 0: off.
    weights: Vec<f32>,
}

/// What another product costs, in rows of a batch times units: some 30 us at
/// some 200 G products a second (2026-12-28, 8 threads, a hidden size of
/// 1024).
const APART: usize = 2048;

/// `active`, ascending by expert, joined where running a neighbour for rows
/// it is off for, with weight 0, costs less than running it alone.
fn joined(active: &[Routed<'_>], units: &dyn Fn(&Range<usize>) -> usize) -> Vec<Joined> {
    let mut out: Vec<(Range<usize>, Vec<i32>)> = Vec::new();
    for (e, (rows, _)) in active {
        let u = units(&(*e..*e + 1));
        if u == 0 {
            continue;
        }
        if let Some((at, have)) = out.last_mut() {
            let both = if have == rows { have.clone() } else { union(have, rows) };
            let all = at.start..*e + 1;
            if units(&all) * both.len() <= units(at) * have.len() + u * rows.len() + APART {
                (*at, *have) = (all, both);
                continue;
            }
        }
        out.push((*e..*e + 1, rows.clone()));
    }
    let mut from = 0;
    out.into_iter().map(|(experts, rows)| {
        let mut weights = vec![0f32; rows.len() * experts.len()];
        while let Some((e, (theirs, w))) = active.get(from).filter(|(e, _)| *e < experts.end) {
            let mut i = 0;
            if *e >= experts.start {
                for (r, w) in theirs.iter().zip(w) {
                    while rows[i] < *r {
                        i += 1;
                    }
                    weights[i * experts.len() + e - experts.start] = *w;
                }
            }
            from += 1;
        }
        Joined { experts, rows, weights }
    }).collect()
}

/// All of two ascending lists, each once.
fn union(a: &[i32], b: &[i32]) -> Vec<i32> {
    let (mut i, mut j, mut out) = (0, 0, Vec::with_capacity(a.len().max(b.len())));
    while i < a.len() || j < b.len() {
        let v = a.get(i).copied().unwrap_or(i32::MAX).min(b.get(j).copied().unwrap_or(i32::MAX));
        out.push(v);
        i += usize::from(a.get(i) == Some(&v));
        j += usize::from(b.get(j) == Some(&v));
    }
    out
}

impl PackedRow {
    /// `gate` and `up` with a row a unit, `down` with a column a unit, each
    /// expert's columns rounded up to `block`: that of the type `down` is
    /// stored in, whatever it was read as.
    ///
    /// # Errors
    /// Matrices that `widths` do not make up.
    pub fn new(gate: Option<Mat>, up: Mat, bias: Option<Vec<f32>>, down: Mat, widths: &[usize], block: usize, act: Activation) -> Result<Self, String> {
        let ends = |f: &dyn Fn(usize) -> usize| -> Vec<usize> { std::iter::once(0).chain(widths.iter().scan(0, |at, &w| { *at += f(w); Some(*at) })).collect() };
        let (units, cols) = (ends(&|w| w), ends(&|w| w.next_multiple_of(block)));
        let (n, wide) = (units[widths.len()], cols[widths.len()]);
        let gates = gate.as_ref().is_none_or(|g| (g.out(), g.inp()) == (n, up.inp()));
        if n == 0 || up.out() != n || !gates || down.inp() != wide || bias.as_ref().is_some_and(|b| b.len() != n) {
            let shape = |m: &Mat| [m.out(), m.inp()];
            return Err(format!("experts {widths:?} wide make {n} units and {wide} columns; gate {:?}, up {:?}, down {:?}", gate.as_ref().map(shape), shape(&up), shape(&down)));
        }
        Ok(Self { gate, up, bias, down, act, group: "float".into(), units, cols })
    }

    /// The same, from the file whose weights id is `group`.
    #[must_use]
    pub fn of(mut self, group: &str) -> Self {
        self.group = group.into();
        self
    }

    /// The weights id of the file they are from.
    #[must_use]
    pub fn group(&self) -> &str {
        &self.group
    }

    /// How many experts.
    #[must_use]
    #[allow(clippy::len_without_is_empty)] // it has at least one
    pub fn len(&self) -> usize {
        self.units.len() - 1
    }

    /// The units of `experts`.
    #[must_use]
    pub fn units(&self, experts: &Range<usize>) -> Range<usize> {
        self.units[experts.start]..self.units[experts.end]
    }

    /// The columns of `experts` in `down`.
    #[must_use]
    pub fn cols(&self, experts: &Range<usize>) -> Range<usize> {
        self.cols[experts.start]..self.cols[experts.end]
    }

    /// Units and hidden size.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.up.out(), self.up.inp()]
    }

    /// What it is, for a list of what was measured: its shape and types.
    #[must_use]
    pub fn kinds(&self) -> String {
        let of = |m: &Mat| match m {
            Mat::Blocks(w) => format!("{:?}", w.kind),
            Mat::Floats(w) => w.dtype.name().to_uppercase(),
        };
        let [units, hidden] = self.shape();
        format!("{units}x{hidden} {} {} {}", self.gate.as_ref().map_or_else(|| "-".to_string(), of), of(&self.up), of(&self.down))
    }

    /// Stored bytes of expert `e`.
    #[must_use]
    pub fn bytes_of(&self, e: usize) -> u64 {
        let (units, cols) = (self.units(&(e..e + 1)).len(), self.cols(&(e..e + 1)).len());
        let rows = |m: &Mat| (m.bytes() / m.out() * units) as u64;
        let down = self.down.bytes() as u64 * cols as u64 / self.down.inp() as u64;
        self.gate.as_ref().map_or(0, rows) + rows(&self.up) + down + self.bias.as_ref().map_or(0, |_| 4 * units as u64)
    }

    /// Read expert `e`'s blocks in ahead of use where they are a mapped
    /// file's pages: gate/up rows of its units and its columns of `down`.
    /// Bytes advised; 0 where the weights are already in RAM.
    pub fn prefetch(&self, e: usize) -> u64 {
        let one = e..e + 1;
        let (units, cols) = (self.units(&one), self.cols(&one));
        self.gate.as_ref().map_or(0, |g| g.prefetch_rows(&units)) + self.up.prefetch_rows(&units) + self.down.prefetch_cols(&cols)
    }

    /// Expert `e` as floats on `device`, one without kernels for blocks.
    fn floats(&self, e: usize, device: &Device) -> Arc<dyn ExpertExec> {
        use crate::nn::{DeviceExpert, ExpertWeights, PlainExpert};
        let one = e..e + 1;
        let (units, cols) = (self.units(&one), self.cols(&one));
        if units.is_empty() {
            // No device takes a matrix of nothing: one unit that is zero.
            let none = |out, inp| Mat::Floats(FloatRows::of(&vec![0.0; out * inp], out, inp));
            let (hidden, out) = (self.up.inp(), self.down.out());
            let one = Self::new(self.gate.as_ref().map(|_| none(1, hidden)), none(1, hidden), self.bias.as_ref().map(|_| vec![0.0]), none(out, 1), &[1], 1, self.act);
            return one.expect("one unit").floats(0, device);
        }
        let part = |m: &Mat| match m.rows(&units) {
            Mat::Blocks(w) => w.dequantize_out_in(),
            Mat::Floats(w) => w.rows(0..w.out),
        };
        let down: Vec<f32> = match self.down.cols(&cols) {
            Mat::Blocks(w) => w.dequantize_out_in(),
            Mat::Floats(w) => w.rows(0..w.out),
        };
        let down: Vec<f32> = down.chunks_exact(cols.len()).flat_map(|r| &r[..units.len()]).copied().collect();
        let (up, hidden) = (part(&self.up), self.up.inp());
        let tier = crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 };
        match &self.gate {
            None => Arc::new(PlainExpert::from_rows(&up, self.bias.as_ref().map(|b| &b[units.clone()]), &down, [hidden, units.len()], self.act, device, tier)),
            Some(g) => {
                // `[in, out]`, as every linear.
                let weight = |v: Vec<f32>, out: usize, inp: usize| burn::module::Param::from_tensor(crate::import::packed_or_float(&v, out, inp, crate::quant::QuantPolicy::Off, device));
                let weights = ExpertWeights { gate: weight(part(g), units.len(), hidden), up: weight(up, units.len(), hidden), down: weight(down, self.down.out(), units.len()), act: self.act };
                let bytes = weights.device_bytes().unwrap_or_else(|| self.bytes_of(e));
                Arc::new(DeviceExpert::new(weights, device.clone(), tier, bytes))
            }
        }
    }

    /// Its experts as units of a pool.
    #[must_use]
    pub fn experts(self) -> Vec<Arc<dyn ExpertExec>> {
        let row = Arc::new(self);
        (0..row.len()).map(|e| Arc::new(PackedExpert { row: Arc::clone(&row), e }) as Arc<dyn ExpertExec>).collect()
    }

    /// `act(gate) * up`, or `act(up + bias)` without a gate, over the units
    /// `at`.
    fn fire(&self, gate: Option<Vec<f32>>, mut up: Vec<f32>, at: &Range<usize>) -> Vec<f32> {
        let wide = at.len();
        if let Some(b) = &self.bias {
            up.chunks_exact_mut(wide).for_each(|r| r.iter_mut().zip(&b[at.clone()]).for_each(|(v, b)| *v += b));
        }
        let host = |v: Vec<f32>| {
            let m = v.len() / wide;
            Tensor::<2>::from_data(TensorData::new(v, [m, wide]), &crate::backend::cpu_device())
        };
        values(match gate {
            Some(g) => self.act.gate(host(g), host(up)),
            None => self.act.apply(host(up)),
        })
    }

    /// One row's units `from..from + v.len()`, each times its expert's weight,
    /// at their columns: `to` is what lies from column `first` on.
    fn spread(&self, experts: &Range<usize>, weight: &dyn Fn(usize) -> f32, v: &[f32], from: usize, to: &mut dyn FnMut(usize, f32)) {
        let end = from + v.len();
        for e in experts.clone() {
            let (a, b) = (self.units[e].max(from), self.units[e + 1].min(end));
            if a < b {
                let w = weight(e);
                let col = self.cols[e] + a - self.units[e];
                v[a - from..b - from].iter().enumerate().for_each(|(i, &v)| to(col + i, w * v));
            }
        }
    }

    /// `Σ w · expert(x)` over `active` (ascending by expert) for the rows
    /// `host [bt, hidden]`, on the host.
    #[must_use]
    pub fn run(&self, host: &[f32], bt: usize, active: &[Routed<'_>]) -> Vec<f32> {
        if bt == 1 && !super::refarith::enabled() {
            let mut spans = spans(active);
            // An expert may have no units: it answers nothing.
            spans.retain(|s| !self.units(&s.experts).is_empty());
            if let Some(y) = step(&spans.into_iter().map(|s| (self, s)).collect::<Vec<_>>(), host) {
                return y;
            }
        }
        let spans = joined(active, &|e| self.units(e).len());
        let out = self.down.out();
        let mut y = vec![0f32; bt * out];
        // Workers run under the calling model's host picks.
        let prof = crate::flex::switches::current();
        let run = |s: &Joined| crate::flex::switches::scoped(prof.clone(), || self.batch(host, bt, s));
        let ys: Vec<Vec<f32>> = if let [s] = &spans[..] { vec![run(s)] } else { spans.par_iter().map(run).collect() };
        for (s, part) in spans.iter().zip(&ys) {
            for (&r, part) in s.rows.iter().zip(part.chunks_exact(out)) {
                let r = usize::try_from(r).expect("token row is non-negative");
                y[r * out..(r + 1) * out].iter_mut().zip(part).for_each(|(y, v)| *y += v);
            }
        }
        y
    }

    /// One span over its rows of `host [bt, hidden]`: `[rows, out]`.
    fn batch(&self, host: &[f32], bt: usize, s: &Joined) -> Vec<f32> {
        let h = self.up.inp();
        let n = s.experts.len();
        let m = s.rows.len();
        // Rows are ascending: as many as there are is all of them.
        let x: Vec<f32> = if m == bt { host.to_vec() } else { s.rows.iter().flat_map(|&r| &host[r as usize * h..][..h]).copied().collect() };
        let (units, cols) = (self.units(&s.experts), self.cols(&s.experts));
        let gate = self.gate.as_ref().map(|g| {
            let _s = crate::prof::scope("exp.gate");
            g.rows(&units).product(x.clone(), m)
        });
        let up = {
            let _s = crate::prof::scope("exp.up");
            self.up.rows(&units).product(x, m)
        };
        let prof_fire = crate::prof::scope("exp.fire");
        let v = self.fire(gate, up, &units);
        let mut wide = vec![0f32; m * cols.len()];
        wide.par_chunks_exact_mut(cols.len()).zip(v.par_chunks_exact(units.len())).enumerate().for_each(|(i, (to, v))| {
            self.spread(&s.experts, &|e| s.weights[i * n + e - s.experts.start], v, units.start, &mut |c, v| to[c - cols.start] = v);
        });
        drop(v);
        drop(prof_fire);
        let _s = crate::prof::scope("exp.down");
        self.down.cols(&cols).product(wide, m)
    }
}

/// Bytes of one output of `down` that cost less to read than to skip: what a
/// thread's share of the memory hands over while a row starts anew.
const BRIDGE: usize = 256;

/// One token through spans of layers' experts, on the host: `Σ w · expert(x)`
/// over all of them. Two parallel jobs however many there are, as
/// [`kquant::experts_step`]: every unit with its activation, then every output
/// summed over the spans. `None`: an activation without a row kernel.
fn step(parts: &[(&PackedRow, Span<'_>)], x: &[f32]) -> Option<Vec<f32>> {
    let act = parts.iter().map(|(r, _)| crate::flex::elementwise::gate_row(r.act)).collect::<Option<Vec<_>>>()?;
    let out = parts.first()?.0.down.out();
    if parts.iter().any(|(r, _)| r.down.out() != out || r.up.inp() != x.len()) {
        return None;
    }
    let _s = crate::prof::scope("moe.packed");
    let row = RowInput::new(x);
    parts.iter().for_each(|(r, _)| r.gate.iter().chain([&r.up]).for_each(|w| row.ready(w)));
    let threads = rayon::current_num_threads();
    let share = |total: usize, bytes: usize| crate::flex::grain::Shape { out: total, bytes, rows: 1 };
    // Of each part its units, and where its columns start among all. Parts a
    // few bytes of `down` apart are one range of it: what lies between is
    // multiplied by zeros, which costs less than to stop and start again at
    // every output.
    let at: Vec<Range<usize>> = parts.iter().map(|(r, s)| r.units(&s.experts)).collect();
    let cols: Vec<Range<usize>> = parts.iter().map(|(r, s)| r.cols(&s.experts)).collect();
    let mut ranges: Vec<(&PackedRow, Range<usize>)> = Vec::with_capacity(parts.len());
    let (mut starts, mut end) = (Vec::with_capacity(parts.len()), 0);
    for ((r, _), c) in parts.iter().zip(&cols) {
        let near = |to: usize| (c.start - to) * r.down.bytes() <= BRIDGE * r.down.inp() * out;
        match ranges.last_mut().filter(|(o, to)| std::ptr::eq(*o, *r) && to.end <= c.start && near(to.end)) {
            Some((_, to)) => {
                end += c.end - to.end;
                to.end = c.end;
            }
            None => {
                end += c.len();
                ranges.push((r, c.clone()));
            }
        }
        starts.push(end - c.len());
    }
    let units: usize = at.iter().map(Range::len).sum();
    let mut mid = vec![0f32; end];
    let mp = mid.as_mut_ptr() as usize;
    let first = |each: usize| {
        let per = kquant::row_share(units, each * threads);
        let pieces: Vec<(usize, Range<usize>)> = at.iter().enumerate().flat_map(|(i, r)| r.clone().step_by(per).map(move |a| (i, a..(a + per).min(r.end)))).collect();
        // Narrow parts share a task: `per` units or more each.
        let (mut tasks, mut from, mut held) = (Vec::new(), 0, 0);
        for (i, (_, r)) in pieces.iter().enumerate() {
            held += r.len();
            if held >= per || i + 1 == pieces.len() {
                tasks.push(from..i + 1);
                (from, held) = (i + 1, 0);
            }
        }
        // In pieces a free thread can take over: a thread that loses its
        // core mid-task holds up the job by a quarter of its units at most.
        crate::flex::team::each_units(tasks.len(), |t| pieces[tasks[t].clone()].iter().map(|(_, r)| r.len()).sum(), |t, taken| {
            let mut at = 0;
            for (i, whole) in &pieces[tasks[t].clone()] {
                let (from, to) = (at, at + whole.len());
                at = to;
                let (lo, hi) = (taken.start.max(from), taken.end.min(to));
                if lo >= hi {
                    continue;
                }
                let r = whole.start + lo - from..whole.start + hi - from;
                let (p, s) = &parts[*i];
                let mut u = vec![0f32; r.len()];
                p.up.span(&row, r.start, r.len(), &mut |o, v| u[o - r.start] = v);
                if let Some(b) = &p.bias {
                    u.iter_mut().zip(&b[r.clone()]).for_each(|(v, b)| *v += b);
                }
                let mut g = match &p.gate {
                    Some(gate) => {
                        let mut g = vec![0f32; r.len()];
                        gate.span(&row, r.start, r.len(), &mut |o, v| g[o - r.start] = v);
                        g
                    }
                    None => std::mem::replace(&mut u, vec![1f32; r.len()]),
                };
                act[*i](&mut g, &u);
                // SAFETY: a unit has a column of its own, and no piece
                // shares a unit; `mid` outlives the job.
                p.spread(&s.experts, &|e| s.weights[e - s.experts.start][0], &g, r.start, &mut |c, v| unsafe { *(mp as *mut f32).add(starts[*i] + c - cols[*i].start) = v });
            }
        });
    };
    let read: usize = parts.iter().zip(&at).map(|((r, _), at)| r.gate.iter().chain([&r.up]).map(|w| w.bytes() / w.out() * at.len()).sum::<usize>()).sum();
    let prof = crate::prof::scope("packed.up");
    crate::flex::grain::raced(share(units, read), threads, first);
    drop(prof);
    let prof = crate::prof::scope("packed.round");
    let downs: Vec<Mat> = ranges.iter().map(|(r, c)| r.down.cols(c)).collect();
    let mids: Vec<RowInput<'_>> = ranges.iter().scan(0, |a, (_, c)| { *a += c.len(); Some(RowInput::new(&mid[*a - c.len()..*a])) }).collect();
    mids.iter().zip(&downs).for_each(|(m, d)| m.ready(d));
    drop(prof);
    let _s = crate::prof::scope("packed.down");
    let mut y = vec![0f32; out];
    let yp = y.as_mut_ptr() as usize;
    let second = |each: usize| {
        let per = kquant::row_share(out, each * threads);
        crate::flex::team::each_units(out.div_ceil(per), |t| per.min(out - t * per), |t, taken| {
            let o0 = t * per + taken.start;
            let n = taken.len();
            // SAFETY: each piece owns outputs `[o0, o0 + n)`; `y` outlives the job.
            let y = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(o0), n) };
            for (d, m) in downs.iter().zip(&mids) {
                d.span(m, o0, n, &mut |o, v| y[o - o0] += v);
            }
        });
    };
    crate::flex::grain::raced(share(out, downs.iter().map(Mat::bytes).sum()), threads, second);
    Some(y)
}

/// A prompt through spans of layers' experts, on the host: `Σ w · expert(x)` over
/// all of them for `x [bt, hidden]`. Every input is rounded once for all that
/// read it, all of `gate` and `up` are one parallel job, and so are all of
/// `down`. `None`: not all blocks that run through the panels, or an
/// activation without a row kernel; nothing ran.
fn prompt(parts: &[(&PackedRow, Joined)], x: &[f32], bt: usize) -> Option<Vec<f32>> {
    use kquant::Rounded;
    fn blocks(m: Mat) -> Option<KQuantWeight> {
        match m {
            Mat::Blocks(w) => Some(w),
            Mat::Floats(_) => None,
        }
    }
    let act = parts.iter().map(|(r, _)| crate::flex::elementwise::gate_row(r.act)).collect::<Option<Vec<_>>>()?;
    let (first, _) = parts.first()?;
    let (h, out) = (first.up.inp(), first.down.out());
    if parts.iter().any(|(r, _)| r.up.inp() != h || r.down.out() != out) {
        return None;
    }
    // Of each part its `up`, its `gate` and its `down`.
    let ups = parts.iter().map(|(r, s)| blocks(r.up.rows(&r.units(&s.experts)))).collect::<Option<Vec<_>>>()?;
    let gates = parts.iter().filter_map(|(r, s)| r.gate.as_ref().map(|g| blocks(g.rows(&r.units(&s.experts))))).collect::<Option<Vec<_>>>()?;
    let downs = parts.iter().map(|(r, s)| blocks(r.down.cols(&r.cols(&s.experts)))).collect::<Option<Vec<_>>>()?;
    // The largest part is most of the work: what was raced for its shapes
    // holds for all.
    let most = (0..parts.len()).max_by_key(|&i| ups[i].out * parts[i].1.rows.len())?;
    let m = parts[most].1.rows.len();
    if !kquant::by_panels(&ups[most], m) || !kquant::by_panels(&downs[most], m) || !ups.iter().chain(&gates).chain(&downs).all(KQuantWeight::has_gemm) {
        return None;
    }
    let _s = crate::prof::scope("moe.prompt");
    // The weights over the hidden rows, each with the input it reads.
    let mut inputs: Vec<(Kind, &[i32], Rounded)> = Vec::new();
    let mut find = |kind: Kind, part: usize| -> usize {
        let rows = &parts[part].1.rows[..];
        if let Some(i) = inputs.iter().position(|(k, r, _)| Rounded::alike(*k, kind) && *r == rows) {
            return i;
        }
        let x = if rows.len() == bt { x.to_vec() } else { rows.iter().flat_map(|&r| &x[r as usize * h..][..h]).copied().collect() };
        inputs.push((kind, rows, Rounded::new(kind, x, h)));
        inputs.len() - 1
    };
    let gated: Vec<usize> = (0..parts.len()).filter(|&i| parts[i].0.gate.is_some()).collect();
    let mut jobs: Vec<(&KQuantWeight, usize)> = ups.iter().enumerate().map(|(i, w)| (w, find(w.kind, i))).collect();
    jobs.extend(gates.iter().zip(&gated).map(|(w, &i)| (w, find(w.kind, i))));
    let mut ys = {
        let _s = crate::prof::scope("moe.prompt.up");
        kquant::products(&jobs.iter().map(|(w, i)| (*w, &inputs[*i].2)).collect::<Vec<_>>())
    };
    let mut gs: Vec<Option<Vec<f32>>> = parts.iter().map(|_| None).collect();
    for (&i, g) in gated.iter().zip(ys.split_off(parts.len())) {
        gs[i] = Some(g);
    }
    // Each unit with its activation and weight, at its column of `down`.
    let mids: Vec<Rounded> = {
        let _s = crate::prof::scope("moe.prompt.fire");
        let fire = |i: usize| {
            let (p, s) = &parts[i];
            let (units, cols, n) = (p.units(&s.experts), p.cols(&s.experts), s.experts.len());
            let wide = units.len();
            let row = |r: usize, to: &mut [f32]| {
                let mut u = ys[i][r * wide..][..wide].to_vec();
                if let Some(b) = &p.bias {
                    u.iter_mut().zip(&b[units.clone()]).for_each(|(v, b)| *v += b);
                }
                let mut g = match &gs[i] {
                    Some(g) => g[r * wide..][..wide].to_vec(),
                    None => std::mem::replace(&mut u, vec![1f32; wide]),
                };
                act[i](&mut g, &u);
                p.spread(&s.experts, &|e| s.weights[r * n + e - s.experts.start], &g, units.start, &mut |c, v| to[c - cols.start] = v);
            };
            Rounded::made(downs[i].kind, s.rows.len(), cols.len(), &row)
        };
        (0..parts.len()).into_par_iter().map(fire).collect()
    };
    ys.into_iter().chain(gs.into_iter().flatten()).for_each(kquant::give_back);
    let ys = {
        let _s = crate::prof::scope("moe.prompt.down");
        kquant::products(&downs.iter().zip(&mids).collect::<Vec<_>>())
    };
    let mut y = vec![0f32; bt * out];
    y.par_chunks_exact_mut(out).with_min_len(16).enumerate().for_each(|(r, y)| {
        for ((_, s), part) in parts.iter().zip(&ys) {
            let at = if s.rows.len() == bt { Some(r) } else { s.rows.binary_search(&i32::try_from(r).expect("a token's row")).ok() };
            if let Some(i) = at {
                y.iter_mut().zip(&part[i * out..(i + 1) * out]).for_each(|(y, v)| *y += v);
            }
        }
    });
    ys.into_iter().for_each(kquant::give_back);
    Some(y)
}

/// What every row runs beside a layer's experts, as one more row of units:
/// `None` where its matrices are not file blocks on the host as they are.
fn beside(a: &super::AlwaysOn) -> Option<PackedRow> {
    if a.gate.is_some() {
        return None;
    }
    let w = &a.weights;
    let of = |p: &burn::module::Param<Tensor<2>>| kquant::site(&p.id)?.native_on_host().cloned().map(Mat::Blocks);
    let gate = of(&w.gate)?;
    let wide = gate.out();
    PackedRow::new(Some(gate), of(&w.up)?, None, of(&w.down)?, &[wide], 1, w.act).ok()
}

impl PackedRow {
    /// [`Self::run`] over one token, with what every token runs in the same
    /// two parallel jobs. `None`: they do not go together, nothing ran.
    pub(super) fn step_with(&self, always: &[super::AlwaysOn], plain: &[Arc<dyn ExpertExec>], x: &[f32], active: &[Routed<'_>]) -> Option<Vec<f32>> {
        let always: Vec<PackedRow> = always.iter().map(beside).collect::<Option<_>>()?;
        let (row, one) = ([0i32], [1f32]);
        let mut parts: Vec<(&Self, Span<'_>)> = spans(active).into_iter().filter(|s| !self.units(&s.experts).is_empty()).map(|s| (self, s)).collect();
        parts.extend(always.iter().map(|a| (a, Span { experts: 0..1, rows: &row, weights: vec![&one[..]] })));
        let plain: Vec<(&Arc<PackedRow>, usize)> = plain.iter().map(|x| x.packed()).collect::<Option<_>>()?;
        let plain = plain.iter().map(|&(r, e)| (&**r, Span { experts: e..e + 1, rows: &row[..], weights: vec![&one[..]] }));
        parts.extend(plain.filter(|(r, s)| !r.units(&s.experts).is_empty()));
        step(&parts, x)
    }

    /// [`Self::run`] over a prompt `x [bt, hidden]`, with what every token runs
    /// in the same parallel jobs ([`prompt`]). `None`: nothing ran.
    pub(super) fn prompt_with(&self, always: &[super::AlwaysOn], plain: &[Arc<dyn ExpertExec>], x: &[f32], bt: usize, active: &[Routed<'_>]) -> Option<Vec<f32>> {
        let always: Vec<PackedRow> = always.iter().map(beside).collect::<Option<_>>()?;
        let plain: Vec<(&Arc<PackedRow>, usize)> = plain.iter().map(|x| x.packed()).collect::<Option<_>>()?;
        let whole = |experts| Joined { experts, rows: (0..).take(bt).collect(), weights: vec![1f32; bt] };
        let mut parts: Vec<(&Self, Joined)> = joined(active, &|e| self.units(e).len()).into_iter().map(|s| (self, s)).collect();
        parts.extend(always.iter().map(|a| (a, whole(0..1))));
        parts.extend(plain.iter().map(|&(r, e)| (&**r, whole(e..e + 1))).filter(|(r, s)| !r.units(&s.experts).is_empty()));
        prompt(&parts, x, bt)
    }
}

/// Expert `e` of a layer stored end to end: a unit of the pool that holds
/// nothing of its own.
pub struct PackedExpert {
    pub row: Arc<PackedRow>,
    pub e: usize,
}

impl ExpertExec for PackedExpert {
    fn tier(&self) -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: self.row.up.precision() }
    }

    fn resident_bytes(&self) -> u64 {
        self.row.bytes_of(self.e)
    }

    fn device_bytes(&self) -> u64 {
        super::packed_gpu::bytes_of(&self.row, self.e)
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let all = ((0..).take(rows).collect(), vec![1f32; rows]);
        self.row.run(x, rows, &[(self.e, &all)])
    }

    fn copy_to(&self, device: &Device) -> Option<Arc<dyn ExpertExec>> {
        if !super::packed_gpu::runs_on(device) {
            return Some(self.row.floats(self.e, device));
        }
        let bank = Arc::new(super::packed_gpu::PackedBank::upload(&self.row, &[self.e], device).ok()?);
        Some(Arc::new(super::packed_gpu::PackedCopy::new(bank, self.e)))
    }

    fn on_host(&self) -> bool {
        true
    }

    fn act(&self) -> Option<Activation> {
        self.row.gate.as_ref().map(|_| self.row.act)
    }

    fn packed(&self) -> Option<(&Arc<PackedRow>, usize)> {
        Some((&self.row, self.e))
    }

    fn prefetch(&self) -> u64 {
        self.row.prefetch(self.e)
    }
}

/// The one row all of `execs` are experts of.
pub(super) fn row_of(execs: &[Arc<dyn ExpertExec>]) -> Option<&Arc<PackedRow>> {
    let (row, _) = execs.first()?.packed()?;
    execs.iter().all(|x| x.packed().is_some_and(|(r, _)| Arc::ptr_eq(r, row))).then_some(row)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::nn::kquant::tests::blocks;
    use crate::nn::moe::{ExpertPool, Routing};

    pub(crate) const HIDDEN: usize = 256;
    /// None a multiple of 32, one narrower than any block, one wider, one
    /// without a unit.
    pub(crate) const WIDTHS: [usize; 7] = [40, 7, 97, 1, 300, 33, 0];

    /// How a projection is stored: blocks, f16 or f32.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) enum Stored {
        Blocks(Kind),
        F16,
        BF16,
        F32,
    }
    pub(crate) const ALL: [Stored; 9] = [Stored::Blocks(Kind::Q4K), Stored::Blocks(Kind::Q6K), Stored::Blocks(Kind::Q80), Stored::Blocks(Kind::Q40), Stored::Blocks(Kind::Q50), Stored::Blocks(Kind::Mxfp4), Stored::F16, Stored::BF16, Stored::F32];

    impl Stored {
        const fn block(self) -> usize {
            match self {
                Self::Blocks(k) => k.block(),
                _ => 1,
            }
        }
    }

    /// Any matrix so stored, and its values.
    fn made(how: Stored, out: usize, inp: usize, seed: u32) -> (Mat, Vec<f32>) {
        match how {
            Stored::Blocks(k) => {
                let w = KQuantWeight::new(k, out, inp, blocks(k, out, inp)).unwrap();
                let v = w.dequantize_out_in();
                (Mat::Blocks(w), v)
            }
            Stored::F16 | Stored::BF16 | Stored::F32 => {
                let mut s = seed;
                let v: Vec<f32> = (0..out * inp)
                    .map(|_| {
                        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        half::f16::from_f32(((s >> 12) as f32 / 1_048_576.0 - 0.5) * 0.1).to_f32()
                    })
                    .collect();
                let (dtype, v, bytes): (_, Vec<f32>, Vec<u8>) = match how {
                    Stored::F16 => (DType::F16, v.clone(), v.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()),
                    Stored::BF16 => (DType::BF16, v.iter().map(|v| half::bf16::from_f32(*v).to_f32()).collect(), v.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect()),
                    _ => (DType::F32, v.clone(), v.iter().flat_map(|v| v.to_le_bytes()).collect()),
                };
                (Mat::Floats(FloatRows::new(dtype, out, inp, bytes).unwrap()), v)
            }
        }
    }

    /// A row of experts [`WIDTHS`] wide and the values of its matrices.
    pub(crate) struct Case {
        pub(crate) row: Option<PackedRow>,
        gate: Option<Vec<f32>>,
        up: Vec<f32>,
        bias: Option<Vec<f32>>,
        down: Vec<f32>,
        cols: Vec<usize>,
        act: Activation,
        widths: Vec<usize>,
    }

    impl Case {
        pub(crate) fn new(mix: [Stored; 3], gated: bool, act: Activation) -> Self {
            Self::of(mix, gated, act, &WIDTHS)
        }

        fn of([g, u, d]: [Stored; 3], gated: bool, act: Activation, widths: &[usize]) -> Self {
            let units: usize = widths.iter().sum();
            let mut cols = vec![0];
            widths.iter().for_each(|w| cols.push(cols[cols.len() - 1] + w.next_multiple_of(d.block())));
            let gate = gated.then(|| made(g, units, HIDDEN, 1));
            let (up, uv) = made(u, units, HIDDEN, 2);
            let (down, dv) = made(d, HIDDEN, cols[widths.len()], 3);
            let bias = (!gated).then(|| (0..units).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect::<Vec<f32>>());
            let (gate, gv) = gate.unzip();
            let row = PackedRow::new(gate, up, bias.clone(), down, widths, d.block(), act).unwrap();
            Self { widths: widths.to_vec(), row: Some(row), gate: gv, up: uv, bias, down: dv, cols, act }
        }

        /// What every expert adds to a token, by its values alone.
        fn expert(&self, x: &[f32], e: usize) -> Vec<f64> {
            let start: usize = self.widths[..e].iter().sum();
            let wide = self.cols[self.widths.len()];
            let dot = |m: &[f32], u: usize| m[u * HIDDEN..(u + 1) * HIDDEN].iter().zip(x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
            let bend = |v: f64| {
                let t = Tensor::<1>::from_data(TensorData::new(vec![v as f32], [1]), &crate::backend::cpu_device()).reshape([1, 1]);
                f64::from(values(self.act.apply(t))[0])
            };
            let mid: Vec<f64> = (0..self.widths[e])
                .map(|i| {
                    let (u, b) = (start + i, self.bias.as_ref().map_or(0.0, |b| f64::from(b[start + i])));
                    match &self.gate {
                        Some(g) => bend(dot(g, u)) * dot(&self.up, u),
                        None => bend(dot(&self.up, u) + b),
                    }
                })
                .collect();
            (0..HIDDEN).map(|o| mid.iter().enumerate().map(|(i, m)| m * f64::from(self.down[o * wide + self.cols[e] + i])).sum()).collect()
        }

        pub(crate) fn want(&self, x: &[f32], routing: &Routing) -> Vec<f64> {
            let mut y = vec![0f64; x.len()];
            for (e, (rows, w)) in routing.per_expert.iter().enumerate() {
                for (&r, &w) in rows.iter().zip(w) {
                    let r = r as usize * HIDDEN;
                    y[r..r + HIDDEN].iter_mut().zip(self.expert(&x[r..r + HIDDEN], e)).for_each(|(y, v)| *y += f64::from(w) * v);
                }
            }
            y
        }

        pub(crate) fn pool(&mut self) -> ExpertPool {
            ExpertPool::new(vec![self.row.take().expect("one pool a case").experts()])
        }
    }

    /// How far apart, against the size of what is wanted.
    pub(crate) fn apart(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let (n, d) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + (f64::from(*a) - b).powi(2), d + b * b));
        assert!(d > 0.0);
        (n / d).sqrt()
    }

    pub(crate) fn input(rows: usize) -> Vec<f32> {
        (0..rows * HIDDEN).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect()
    }

    /// Every expert on for every token; some off; each token its own choice.
    pub(crate) fn choices(rows: usize) -> [Routing; 3] {
        let n = WIDTHS.len();
        let of = |on: &dyn Fn(usize, usize) -> bool| Routing {
            tokens: rows,
            per_expert: (0..n)
                .map(|e| {
                    let r: Vec<i32> = (0..rows).filter(|&r| on(r, e)).map(|r| r as i32).collect();
                    let w = r.iter().map(|&r| 0.1 + ((r as usize + 3 * e) % 7) as f32 / 10.0).collect();
                    (r, w)
                })
                .collect(),
        };
        [of(&|_, _| true), of(&|_, e| e != 1 && e != 4), of(&|r, e| (r + e) % 3 != 0)]
    }

    /// The kinds a compact file mixes, and every kind in every place.
    pub(crate) fn mixes() -> Vec<[Stored; 3]> {
        ALL.iter().flat_map(|&a| ALL.iter().filter(move |&&d| a == d || a == ALL[0] || d == ALL[2] || d == ALL[5]).map(move |&d| [a, a, d])).chain([[ALL[0], ALL[2], ALL[1]], [ALL[5], ALL[0], ALL[2]]]).collect()
    }

    /// Experts of unequal widths answer on the host as their values say, in
    /// every mix of types, whoever is on.
    #[test]
    fn packed_rows_answer_as_their_values() {
        let host = crate::backend::cpu_device();
        for mix in mixes() {
            for (gated, act) in [(true, Activation::Silu), (true, Activation::GeluTanh), (true, Activation::Gelu), (false, Activation::Gelu)] {
                if act != Activation::Silu && mix[2] == ALL[6] && mix[0] != ALL[0] {
                    continue;
                }
                let mut c = Case::new(mix, gated, act);
                let pool = c.pool();
                // The host rounds what it multiplies with blocks to 8 bits.
                let limit = if mix.iter().all(|m| !matches!(m, Stored::Blocks(_))) { 1e-4 } else { 3e-2 };
                for rows in [1, 5] {
                    let x = input(rows);
                    for (i, routing) in choices(rows).iter().enumerate() {
                        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [rows, HIDDEN]), &host);
                        let d = apart(&values(pool.run_layer(0, xt, routing)), &c.want(&x, routing));
                        assert!(d < limit, "{mix:?} gated {gated} {act:?}, {rows} rows, choice {i}: {d:.2e}");
                    }
                }
            }
        }
    }

    /// A prompt through a layer's experts and what every token runs beside
    /// them, each input rounded once: as their values say, whoever is on.
    #[test]
    fn a_prompt_runs_a_whole_layer_at_once() {
        let blocks = mixes().into_iter().filter(|m| m.iter().all(|m| matches!(m, Stored::Blocks(_))));
        for (mix, gated) in blocks.flat_map(|m| [(m, true), (m, false)]) {
            // Without a gate only an activation that has a row kernel.
            let act = if gated { Activation::Silu } else { Activation::GeluTanh };
            let rows = 9;
            let x = input(rows);
            for (i, routing) in choices(rows).iter().enumerate() {
                let (mut c, mut beside) = (Case::new(mix, gated, act), Case::of(mix, gated, act, &[70]));
                let (row, plain) = (c.row.take().unwrap(), beside.row.take().unwrap().experts());
                let active: Vec<Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, r)| !r.0.is_empty()).collect();
                let of = |p: &PackedRow| [p.gate.as_ref(), Some(&p.up), Some(&p.down)].into_iter().flatten().all(|m| matches!(m, Mat::Blocks(w) if w.has_gemm()));
                if !of(&row) {
                    return;
                }
                let prof = Arc::new(crate::flex::switches::Profile::default());
                (crate::flex::switches::int_prefill_knob(&prof).1)(1);
                let got = crate::flex::switches::scoped(Some(prof), || kquant::with_panels(|| row.prompt_with(&[], &plain, &x, rows, &active))).expect("blocks through the panels");
                let mut want = c.want(&x, routing);
                let one = Routing { tokens: rows, per_expert: vec![((0..rows as i32).collect(), vec![1.0; rows])] };
                want.iter_mut().zip(beside.want(&x, &one)).for_each(|(a, b)| *a += b);
                let d = apart(&got, &want);
                assert!(d < 3e-2, "{mix:?} gated {gated}, choice {i}: {d:.2e}");
            }
        }
    }

    /// Neighbours with the same tokens are one span, whatever the set is.
    #[test]
    fn packed_neighbours_run_as_one_span() {
        let ranges = |r: &Routing| {
            let active: Vec<Routed<'_>> = r.per_expert.iter().enumerate().filter(|(_, r)| !r.0.is_empty()).collect();
            spans(&active).iter().map(|s| s.experts.clone()).collect::<Vec<_>>()
        };
        let [all, some, own] = choices(5);
        assert_eq!(ranges(&all), [0..7]);
        assert_eq!(ranges(&some), [0..1, 2..4, 5..7]);
        assert_eq!(ranges(&own), [0..1, 1..2, 2..3, 3..4, 4..5, 5..6, 6..7]);
    }

    /// Widths that the matrices do not have are refused.
    /// Experts of floats as one product against each by itself: they add the
    /// same numbers in another order, so both are as far from the exact sums
    /// as f32 is, and no further from each other. The size of the text
    /// encoder's layer in Kokoro, whose vocoder amplifies what is lost here.
    #[test]
    fn one_range_rounds_as_its_experts_do() {
        let widths = [8, 192, 18, 32, 96, 96, 128, 64, 34, 48, 384, 48, 544, 2, 48, 24];
        let (hidden, units, rows) = (768, widths.iter().sum(), 24);
        let ((up, vu), (down, vd)) = (made(Stored::F32, units, hidden, 5), made(Stored::F32, hidden, units, 6));
        let row = PackedRow::new(None, up, None, down, &widths, 1, Activation::Gelu).unwrap();
        let x = input(rows * hidden / HIDDEN);
        let all = ((0..).take(rows).collect(), vec![1f32; rows]);
        let one = row.run(&x, rows, &(0..16).map(|e| (e, &all)).collect::<Vec<_>>());
        let mut alone = vec![0f32; rows * hidden];
        for e in 0..16 {
            alone.iter_mut().zip(row.run(&x, rows, &[(e, &all)])).for_each(|(s, v)| *s += v);
        }
        // The layer in f64, on the activation the kernels have.
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        let exact: Vec<f64> = x
            .chunks_exact(hidden)
            .flat_map(|x| {
                #[allow(clippy::cast_possible_truncation)]
                let mid: Vec<f32> = vu.chunks_exact(hidden).map(|w| dot(x, w) as f32).collect();
                let mid = row.fire(None, mid, &(0..units));
                vd.chunks_exact(units).map(|w| dot(&mid, w)).collect::<Vec<_>>()
            })
            .collect();
        let size = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
        let off = |a: &[f32], b: &dyn Fn(usize) -> f64| (a.iter().enumerate().map(|(i, v)| (f64::from(*v) - b(i)).powi(2)).sum::<f64>()).sqrt() / size;
        let (a, b, ab) = (off(&one, &|i| exact[i]), off(&alone, &|i| exact[i]), off(&one, &|i| f64::from(alone[i])));
        println!("off the exact sums: one product {a:.1e}, one by one {b:.1e}; from each other {ab:.1e}");
        assert!(a < 2e-6 && b < 2e-6 && ab < 2e-6, "{a:.1e} {b:.1e} {ab:.1e}: more than rounding");
    }

    /// One token through a layer of 16 experts and an always-on part, all on:
    /// the two apart, both in one step, and the same units as one range.
    #[test]
    #[ignore = "times kernels"]
    fn packed_all_on_costs_one_range() {
        let (hidden, own, widths) = (1024usize, 768usize, [112usize; 16]);
        let all: usize = widths.iter().sum();
        let mat = |kind, out, inp| Mat::Blocks(KQuantWeight::new(kind, out, inp, blocks(kind, out, inp)).unwrap());
        let row = |w: &[usize]| {
            let wide = w.iter().map(|w| w.next_multiple_of(32)).sum();
            let n = w.iter().sum();
            PackedRow::new(Some(mat(Kind::Q4K, n, hidden)), mat(Kind::Q4K, n, hidden), None, mat(Kind::Q80, hidden, wide), w, 32, Activation::Silu).unwrap()
        };
        let (experts, always, one) = (row(&widths), row(&[own]), row(&[all + own]));
        let x: Vec<f32> = (0..hidden).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect();
        let (rows, w) = ([0i32], [1f32]);
        let span = |n: usize| Span { experts: 0..n, rows: &rows, weights: vec![&w[..]; n] };
        for threads in [1usize, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for team in [false, true] {
                let mut times = [const { Vec::new() }; 3];
                let mut all = || {
                    for r in 0..1500 {
                        for i in 0..3 {
                            let way = (r + i) % 3;
                            let t = std::time::Instant::now();
                            match way {
                                0 => { std::hint::black_box((step(&[(&experts, span(16))], &x), step(&[(&always, span(1))], &x))); }
                                1 => { std::hint::black_box(step(&[(&experts, span(16)), (&always, span(1))], &x)); }
                                _ => { std::hint::black_box(step(&[(&one, span(1))], &x)); }
                            }
                            times[way].push(t.elapsed().as_secs_f64() * 1e6);
                        }
                    }
                };
                pool.install(|| if team { crate::flex::team::scoped(&mut all) } else { all() });
                let at = |q: usize| times.each_ref().map(|t| { let mut t = t[600..].to_vec(); t.sort_by(f64::total_cmp); t[t.len() * q / 100] });
                println!("{threads} threads, team {team}: apart, together, one range: median {:.0?} us, best tenth {:.0?} us", at(50), at(10));
            }
        }
    }

    /// Every type a file may hold, `gate` and `up` with the same `down` and
    /// with the smaller ones.
    fn type_pairs() -> Vec<(Stored, Stored)> {
        let [q8, q4, q5, k4, k5, k6] = [Kind::Q80, Kind::Q40, Kind::Q50, Kind::Q4K, Kind::Q5K, Kind::Q6K].map(Stored::Blocks);
        [Stored::F32, Stored::F16, Stored::BF16, q8, q4, q5].map(|t| (t, t)).into_iter().chain([(k4, q8), (k4, q4), (k4, q5), (k5, q8), (k6, q8)]).collect()
    }

    /// How those types are cut, the layers of LFM2.5 350M (its median width
    /// first) and of all-MiniLM-L6-v2, which has no gate: `ms` is what one
    /// layer takes, for so many rows, the experts `on`.
    fn cost_by_type(ms: &dyn Fn(&PackedRow, usize, &[usize]) -> f64) {
        for (hidden, units, gated, cuts) in [(1024usize, 2560usize, true, &[160usize, 48, 8, 2][..]), (384, 1536, false, &[48, 2])] {
            for (rows, down) in type_pairs() {
                if hidden % rows.block() != 0 {
                    continue;
                }
                for &w in cuts {
                    let (widths, block) = (vec![w; units / w], down.block());
                    let units = units / w * w;
                    let made_up = |seed| made(rows, units, hidden, seed).0;
                    let r = PackedRow::new(gated.then(|| made_up(1)), made_up(2), None, made(down, hidden, units / w * w.next_multiple_of(block), 3).0, &widths, block, if gated { Activation::Silu } else { Activation::GeluTanh }).unwrap();
                    let all: Vec<usize> = (0..r.len()).collect();
                    let half: Vec<usize> = (0..r.len()).step_by(2).collect();
                    let mb = r.gate.iter().chain([&r.up, &r.down]).map(Mat::bytes).sum::<usize>() as f64 / 1e6;
                    let (one, prompt, some, half_prompt) = (ms(&r, 1, &all), ms(&r, 256, &all), ms(&r, 1, &half), ms(&r, 256, &half));
                    println!("| {hidden}: {} {} | {w} | {mb:.1} | {one:.3} | {:.1} | {prompt:.1} | {some:.3} | {half_prompt:.1} |", r.kinds(), r.len(), mb / one);
                }
            }
        }
    }

    /// The products alone, LFM2.5 350M's: `ms` is what `x · w` takes for so
    /// many rows.
    fn cost_by_part(ms: &dyn Fn(&Mat, usize) -> f64) {
        println!("| part | type | MB | ms a token | GB/s | ms 256 tokens |");
        for (part, out, inp) in [("gate or up", 2560, 1024), ("down", 1024, 2560)] {
            for t in [Stored::F32, Stored::F16, Stored::BF16].into_iter().chain([Kind::Q80, Kind::Q40, Kind::Q50, Kind::Q4K, Kind::Q5K, Kind::Q6K].map(Stored::Blocks)) {
                let w = made(t, out, inp, 5).0;
                let (mb, one, prompt) = (w.bytes() as f64 / 1e6, ms(&w, 1), ms(&w, 256));
                println!("| {part} | {} | {mb:.1} | {one:.3} | {:.1} | {prompt:.2} |", kind_name(&w), mb / one);
            }
        }
    }

    fn kind_name(m: &Mat) -> String {
        match m {
            Mat::Blocks(w) => format!("{:?}", w.kind),
            Mat::Floats(w) => w.dtype.name().to_uppercase(),
        }
    }

    /// The same bytes at another place.
    fn elsewhere(r: &PackedRow) -> PackedRow {
        let m = |m: &Mat| match m {
            Mat::Blocks(w) => Mat::Blocks(KQuantWeight::new(w.kind, w.out, w.inp, w.raw().to_vec()).unwrap()),
            Mat::Floats(w) => Mat::Floats(FloatRows::new(w.dtype, w.out, w.inp, w.bytes.to_vec()).unwrap()),
        };
        PackedRow { gate: r.gate.as_ref().map(m), up: m(&r.up), bias: None, down: m(&r.down), act: r.act, group: r.group.clone(), units: r.units.clone(), cols: r.cols.clone() }
    }

    fn small(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 40.0).collect()
    }

    fn median(mut t: Vec<f64>) -> f64 {
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    }

    /// Reads 512 MB as the kernels would at best: GB/s.
    fn bandwidth(v: &[u64]) -> f64 {
        let t = std::time::Instant::now();
        let per = v.len().div_ceil(rayon::current_num_threads());
        std::hint::black_box(v.par_chunks(per).map(|c| c.chunks_exact(8).fold([0u64; 8], |mut a, c| { a.iter_mut().zip(c).for_each(|(a, c)| *a ^= c); a })[0]).reduce(|| 0, |a, b| a ^ b));
        v.len() as f64 * 8e-9 / t.elapsed().as_secs_f64()
    }

    #[test]
    #[ignore = "times kernels"]
    fn packed_types_cost_on_the_host() {
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get().min(8));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let big: Vec<u64> = (0..1u64 << 26).collect();
        println!("{threads} threads read {:.0} GB/s", pool.install(|| (0..5).map(|_| bandwidth(&big)).fold(0.0, f64::max)));
        cost_by_part(&|w, m| {
            let copies: Vec<Mat> = (0..if m == 1 { ((400 << 20) / w.bytes()).clamp(8, 128) } else { 1 }).map(|_| match w {
                Mat::Blocks(w) => Mat::Blocks(KQuantWeight::new(w.kind, w.out, w.inp, w.raw().to_vec()).unwrap()),
                Mat::Floats(w) => Mat::Floats(FloatRows::new(w.dtype, w.out, w.inp, w.bytes.to_vec()).unwrap()),
            }).collect();
            let x = small(m * w.inp());
            let one = |w: &Mat| {
                let row = RowInput::new(&x);
                row.ready(w);
                let per = w.out() / (4 * threads);
                crate::flex::team::each(w.out().div_ceil(per), |t| w.span(&row, t * per, per.min(w.out() - t * per), &mut |_, v| { std::hint::black_box(v); }));
            };
            let mut run = || (0..14).map(|_| {
                let t = std::time::Instant::now();
                copies.iter().for_each(|w| if m == 1 { one(w) } else { drop(std::hint::black_box(w.product(x.clone(), m))) });
                t.elapsed().as_secs_f64() * 1e3 / copies.len() as f64
            }).collect::<Vec<_>>();
            median(pool.install(|| if m == 1 { crate::flex::team::scoped(&mut run) } else { run() })[7..].to_vec())
        });
        println!("| hidden: types, experts | units each | MB a layer | ms a token | GB/s | ms 256 tokens | ms a token, half on | ms 256 tokens, half on |");
        cost_by_type(&|row, m, on| {
            // More than any cache holds: a token meets every layer cold.
            let mb = row.gate.iter().chain([&row.up, &row.down]).map(Mat::bytes).sum::<usize>() >> 20;
            let layers: Vec<PackedRow> = (0..if m == 1 { (400 / mb.max(1)).clamp(8, 64) } else { 1 }).map(|_| elsewhere(row)).collect();
            let x = small(m * row.up.inp());
            // Half on in a prompt: each token its own half.
            let (whole, n) = (on.len() == row.len(), row.len());
            let choice: Vec<(Vec<i32>, Vec<f32>)> = (0..n).map(|e| {
                let rows: Vec<i32> = (0..i32::try_from(m).unwrap()).filter(|r| whole || (e as u64 * 0x9E37_79B9 ^ (*r as u64 + 7) * 0x85EB_CA6B).count_ones() % 2 == 0 || m == 1 && e % 2 == 0).collect();
                let w = vec![1f32; rows.len()];
                (rows, w)
            }).collect();
            let active: Vec<Routed<'_>> = (0..n).filter(|&e| if m == 1 { on.contains(&e) } else { !choice[e].0.is_empty() }).map(|e| (e, &choice[e])).collect();
            let mut run = || {
                (0..if m == 1 { 14 } else { 7 }).map(|_| {
                    let t = std::time::Instant::now();
                    layers.iter().for_each(|r| drop(std::hint::black_box(r.run(&x, m, &active))));
                    t.elapsed().as_secs_f64() * 1e3 / layers.len() as f64
                }).collect::<Vec<_>>()
            };
            let t = pool.install(|| if m == 1 { crate::flex::team::scoped(&mut run) } else { run() });
            median(t[t.len() / 2..].to_vec())
        });
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device; times kernels"]
    fn packed_types_cost_on_the_card() {
        let gpu = crate::backend::cuda_device();
        cost_by_part(&|w, m| {
            let product = super::super::packed_gpu::product_of(w, &gpu);
            let x = Tensor::<2>::from_data(TensorData::new(small(m * w.inp()), [m, w.inp()]), (&gpu, DType::F32));
            let t: Vec<f64> = (0..24).map(|_| {
                let t = std::time::Instant::now();
                // Every product waits for the one before it.
                let y = (0..16).fold(x.clone(), |x_, _| x.clone() + product(x_).slice([0..m, 0..1]) * 1e-9);
                drop(values(y.slice([0..1, 0..1])));
                t.elapsed().as_secs_f64() * 1e3 / 16.0
            }).collect();
            median(t[12..].to_vec())
        });
        println!("| hidden: types, experts | units each | MB a layer | ms a token | GB/s | ms 256 tokens | ms a token, half on | ms 256 tokens, half on |");
        cost_by_type(&|row, m, on| {
            let hidden = row.up.inp();
            let row = Arc::new(elsewhere(row));
            let all: Vec<usize> = (0..row.len()).collect();
            let bank = Arc::new(super::super::packed_gpu::PackedBank::upload(&row, &all, &gpu).expect("lands"));
            let x = Tensor::<2>::from_data(TensorData::new(small(m * hidden), [m, hidden]), (&gpu, DType::F32));
            let one: Vec<f32> = on.iter().map(|_| 1.0).chain(on.iter().map(|&e| e as f32)).collect();
            let route = Tensor::<2>::from_data(TensorData::new(one.repeat(m), [m, 2 * on.len()]), (&gpu, DType::F32));
            let layers = 16;
            let t: Vec<f64> = (0..24).map(|_| {
                let t = std::time::Instant::now();
                // Each reads the one before it, scaled so that nothing grows.
                let y = (0..layers).fold(x.clone(), |y, _| x.clone() + bank.run(y, &route) * 1e-9);
                drop(values(y.slice([0..1, 0..1])));
                t.elapsed().as_secs_f64() * 1e3 / f64::from(layers)
            }).collect();
            median(t[12..].to_vec())
        });
    }

    #[test]
    fn packed_widths_must_fit() {
        let (q4, q8) = (Stored::Blocks(Kind::Q4K), Stored::Blocks(Kind::Q80));
        let row = |units: usize, cols: usize, widths: &[usize]| PackedRow::new(Some(made(q4, units, HIDDEN, 1).0), made(q4, units, HIDDEN, 1).0, None, made(q8, HIDDEN, cols, 1).0, widths, 32, Activation::Silu);
        assert!(row(50, 96, &[40, 10]).is_ok());
        assert!(row(50, 64, &[40, 10]).is_err(), "a down matrix without the padding");
        assert!(row(51, 96, &[40, 10]).is_err());
        assert!(row(50, 96, &[50, 0]).is_err());
        assert!(row(50, 96, &[]).is_err());
    }

    /// The same on a card, whole and in part, and after experts changed
    /// places there: every type a converted file holds, at the widths
    /// [`WIDTHS`] cuts them.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_packed_rows_answer_as_their_values() {
        packed_rows_on_a_card(&crate::backend::cuda_device());
    }

    /// The same on a wgpu card — a phone's GPU, a Mac, an AMD card —
    /// which read the blocks as stored since the block kernels stopped
    /// being the CUDA card's alone.
    #[test]
    #[ignore = "needs a wgpu device"]
    fn wgpu_packed_rows_answer_as_their_values() {
        packed_rows_on_a_card(&crate::backend::wgpu_device());
    }

    fn packed_rows_on_a_card(gpu: &Device) {
        let gpu = gpu.clone();
        for mix in mixes() {
            for (gated, act) in [(true, Activation::Silu), (true, Activation::GeluTanh), (false, Activation::Gelu)] {
                if act != Activation::Silu && mix[0] != ALL[0] && mix[0] != ALL[5] {
                    continue;
                }
                let mut c = Case::new(mix, gated, act);
                let pool = c.pool();
                let limit = if mix.iter().any(|m| matches!(m, Stored::Blocks(_))) { 3e-2 } else { 2e-3 };
                let check = |what: &str| {
                    for rows in [1, 40] {
                        let x = input(rows);
                        for (i, routing) in choices(rows).iter().enumerate() {
                            let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [rows, HIDDEN]), (&gpu, burn::tensor::DType::F32));
                            let d = apart(&values(pool.run_layer(0, xt, routing)), &c.want(&x, routing));
                            assert!(d < limit, "{mix:?} gated {gated} {act:?}, {rows} rows, choice {i}, {what}: {d:.2e}");
                        }
                    }
                };
                pool.set_resident(0, &[0, 1, 2, 3, 4, 5, 6], &gpu).unwrap();
                let bank = pool.bank(0).unwrap();
                assert!(bank.whole() && bank.launches());
                assert_eq!(bank.bytes(), pool.expert_device_bytes(0).iter().sum::<u64>());
                check("whole");
                pool.set_resident(0, &[4, 0, 2], &gpu).unwrap();
                check("three of seven");
                // Into the places of wider ones, and not of narrower.
                assert!(pool.exchange(0, &[1, 2, 5]).is_some());
                assert_eq!(pool.bank(0).unwrap().experts(), [1, 2, 5]);
                check("after an exchange");
                let (lost, sent) = pool.exchange_later(None, &[crate::nn::fresh::Swap { row: 0, out: 5, into: 3 }]);
                assert!(lost.is_empty() && sent.is_some());
                check("with one on its way");
                assert!(pool.exchange_later(sent, &[]).1.is_none());
                assert_eq!(pool.bank(0).unwrap().experts(), [1, 2, 3]);
                check("all landed");
            }
        }
    }

    /// One token through framed launches: some experts by a choice, or every
    /// one with nothing to choose, alone and with another part's units in the
    /// same launches, norm and residual inside.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_framed_packed_rows_answer_as_their_values() {
        use crate::nn::{Around, Choice, framed_gpu, packed_gpu};
        let gpu = crate::backend::cuda_device();
        let row = |v: &[f32]| Tensor::<2>::from_data(TensorData::new(v.to_vec(), [1, v.len()]), (&gpu, burn::tensor::DType::F32));
        let (x, plus) = (input(1), (0..HIDDEN).map(|i| (i % 9) as f32 - 4.0).collect::<Vec<_>>());
        let mut norm = crate::nn::rms_norm(HIDDEN, 1e-5, &gpu);
        let gamma: Vec<f32> = (0..HIDDEN).map(|i| 0.5 + (i % 7) as f32 / 4.0).collect();
        norm.gamma = burn::module::Param::from_tensor(Tensor::<1>::from_data(TensorData::new(gamma.clone(), [HIDDEN]), &gpu));
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / HIDDEN as f32 + 1e-5).sqrt();
        let normed: Vec<f32> = x.iter().zip(&gamma).map(|(x, g)| x / rms * g).collect();
        // Every mix of types, gated and gateless: f16, bf16 and f32 experts
        // and experts without a gate take the same two launches as blocks.
        for (i, mix) in mixes().into_iter().enumerate() {
            for (gated, act) in [(true, if i % 2 == 0 { Activation::Silu } else { Activation::GeluTanh }), (false, Activation::Gelu), (false, Activation::GeluTanh)] {
            let mut c = Case::new(mix, gated, act);
            let all: Vec<usize> = (0..WIDTHS.len()).collect();
            let bank = Arc::new(packed_gpu::PackedBank::upload(&Arc::new(c.row.take().unwrap()), &all, &gpu).expect("lands"));
            // Another row of one expert, its types the other way round.
            let mut other = Case::of([mix[2], mix[0], mix[1]], gated, act, &[90]);
            let beside = Arc::new(packed_gpu::PackedBank::upload(&Arc::new(other.row.take().unwrap()), &[0], &gpu).expect("lands"));
            assert!(bank.frames() && beside.frames());
            // The same two launches a Q4_K layer takes: units, then sums.
            let route = packed_gpu::route_of(&[(0, &((vec![0i32], vec![1f32])))], 1, &gpu);
            let before = framed_gpu::launched();
            drop(values(bank.framed(Some(Choice::Made(&route)), Some(&*beside), row(&x), Around { norm: Some(&norm), plus: Some(row(&plus)) })));
            assert_eq!(framed_gpu::launched() - before, 2, "{mix:?} gated {gated}: launches a layer");
            let (one, whole) = (([0i32].to_vec(), vec![1f32]), choices(1));
            let ones = Routing { tokens: 1, per_expert: vec![one.clone(); WIDTHS.len()] };
            let more = other.want(&normed, &Routing { tokens: 1, per_expert: vec![one] });
            for c3 in [[1u32, 1, 0], [4, 2, 1], [8, 4, 3]] {
                // The launches' shapes are raced elsewhere, for minutes.
                framed_gpu::pin(Some(c3));
                for (j, routing) in whole.iter().chain([&ones]).enumerate() {
                    let active: Vec<Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, r)| !r.0.is_empty()).collect();
                    let route = packed_gpu::route_of(&active, 1, &gpu);
                    let want = c.want(&normed, routing);
                    for with in [None, Some(&*beside)] {
                        let want: Vec<f64> = want.iter().zip(&more).zip(&plus).map(|((w, m), p)| w + if with.is_some() { *m } else { 0.0 } + f64::from(*p)).collect();
                        for made in [Some(Choice::Made(&route)), None].into_iter().take(if j == whole.len() { 2 } else { 1 }) {
                            let got = values(bank.framed(made.clone(), with, row(&x), Around { norm: Some(&norm), plus: Some(row(&plus)) }));
                            let d = apart(&got, &want);
                            assert!(d < 1e-4, "{mix:?} gated {gated} {act:?} {c3:?}, choice {j}, chosen {}, beside {}: {d:.2e}", made.is_some(), with.is_some());
                        }
                    }
                }
            }
            framed_gpu::pin(None);
            }
        }
    }

    /// An expert does not go where it has no room: the row is made anew.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_a_wider_packed_expert_does_not_fit() {
        let gpu = crate::backend::cuda_device();
        let mut c = Case::new([ALL[0], ALL[0], ALL[2]], true, Activation::Silu);
        let pool = c.pool();
        pool.set_resident(0, &[1, 3], &gpu).unwrap();
        assert!(pool.exchange(0, &[1, 4]).is_none());
        assert_eq!(pool.bank(0).unwrap().experts(), [1, 3], "nothing changed");
        let (lost, sent) = pool.exchange_later(None, &[crate::nn::fresh::Swap { row: 0, out: 3, into: 4 }]);
        assert!(lost.is_empty() && sent.is_none());
        assert_eq!(pool.bank(0).unwrap().experts(), [1, 3]);
    }
}
