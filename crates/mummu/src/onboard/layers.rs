//! **Layer onboarding** (conv, transposed conv, LSTM, projection) onto the expert path. Any model's conv, transposed conv,
//! bidirectional LSTM or projection becomes a sequence MoE layer
//! ([`MoeLayer`]) on the shared [`ExpertPool`]: its output channels are split
//! into experts ([`ExpertExec`]s with a time halo or carried state), and the
//! dense layer stays as the grouped executor of all of them. Every layer
//! then runs through [`ExpertPool::run_seq`]:
//!
//! - keep 1 (the default): every expert is active, so the grouped executor
//!   runs: the dense layer, bit for bit;
//! - [`crate::nn::set_experts_only`] (a check hook for tests, not a
//!   setting): every expert runs on its own and the pool scatters their
//!   channels: the dense layer again — bit for bit on the processor, and
//!   on a card to rounding only, since the grouped product's tiles differ
//!   from an expert's own (the tests below and the parity test check both);
//! - keep < 1: the coverage router drops experts (their channels are zero).
//!
//! Experts are contiguous, balanced runs of output channels (whole groups
//! for grouped convs; one per direction for an LSTM). Int8 is a property of
//! experts: once a conv is quantised its experts are lane groups of the int8
//! kernel ([`QConvExpert`]), and the host int8 path runs through
//! [`ExpertPool::run_int8`] with them. Clustering by
//! co-activation, the learned router and fine-tuning come later; they only
//! change which channels an expert holds and how it is picked, not this path.

use std::ops::Range;
use std::sync::Arc;

use burn::nn::Linear;
use burn::tensor::{Tensor, TensorData};

use crate::nn::conv::{Conv, ConvT};
use crate::nn::lstm::BiLstm;
use crate::nn::moe::{ExpertExec, ExpertPool, SeqLayout, SeqState};
use crate::flex::conv_i8::{LANE, Moments, Plan, QConv1d};
use crate::tier::{Precision, Tier};

/// Default experts per conv / projection layer.
pub const EXPERTS: usize = 8;

/// `units` split into at most `experts` contiguous runs, sizes differing by
/// at most one.
#[must_use]
pub fn split(units: usize, experts: usize) -> Vec<Range<usize>> {
    let n = experts.clamp(1, units.max(1));
    (0..n).map(|e| (e * units / n)..((e + 1) * units / n)).filter(|r| !r.is_empty()).collect()
}

/// Channel alignment of an ungrouped layer's experts: a GEMM's output
/// column is the same bits whatever other columns share the call only when
/// the columns sit at the same offset in the kernel's register tiles, so
/// experts start on multiples of this (when the layer is wide enough).
pub const ALIGN: usize = 32;

/// [`split`] in whole [`ALIGN`]-channel blocks (the last may be short);
/// plain [`split`] for a layer narrower than one block per expert.
#[must_use]
pub fn split_aligned(units: usize, experts: usize) -> Vec<Range<usize>> {
    let blocks = units.div_ceil(ALIGN);
    if blocks < experts.max(1) {
        return split(units, experts);
    }
    split(blocks, experts).into_iter().map(|r| r.start * ALIGN..(r.end * ALIGN).min(units)).collect()
}

/// The grouped executor of a layer: any subset of its output channels
/// (`ranges`, ascending, disjoint; the coalesced channels of the active
/// experts) in ONE call over the layer's whole weights, in the layer's
/// [`SeqLayout`]. All channels: the dense layer. Every expert is a view that
/// runs this same executor over its own channels, so experts alone and
/// grouped are the same arithmetic — the same bits on the processor, the
/// same to rounding on a card, where the product's tiles differ.
pub trait Dense: Send + Sync {
    fn dense(&self, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3>;
}

impl Dense for Conv {
    fn dense(&self, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3> {
        self.forward_channels(x, ranges)
    }
}

impl Dense for ConvT {
    fn dense(&self, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3> {
        self.forward_channels(x, ranges)
    }
}

impl Dense for Linear {
    fn dense(&self, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3> {
        linear_channels(self, x, ranges)
    }
}

impl Dense for BiLstm {
    fn dense(&self, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3> {
        let [_, t, c] = x.dims();
        let h = self.hidden();
        let dirs = [0, 1].map(|d| ranges.iter().any(|r| r.start < (d + 1) * h && r.end > d * h));
        for r in ranges {
            assert!(r.start % h == 0 && r.end % h == 0, "LSTM channels: whole directions");
        }
        self.fwd_dirs(x.reshape([t, c]), dirs).unsqueeze::<3>()
    }
}

/// A projection's output columns `ranges` only, concatenated: the whole
/// projection, then its columns. A float GEMM's output column depends on
/// the other columns sharing the call (its register tiling), so a narrower
/// GEMM would not be the same bits (measured: Kokoro's projections run alone
/// moved two sentences by 0.2-0.6 dB); the projections are small next to the
/// convs, so the whole call costs little.
fn linear_channels(l: &Linear, x: Tensor<3>, ranges: &[Range<usize>]) -> Tensor<3> {
    let out = l.weight.val().dims()[1];
    let y = crate::nn::linear(l, x);
    if ranges.len() == 1 && ranges[0] == (0..out) {
        return y;
    }
    let parts: Vec<Tensor<3>> = ranges.iter().map(|r| y.clone().narrow(2, r.start, r.len())).collect();
    if parts.len() == 1 { parts.into_iter().next().expect("one") } else { Tensor::cat(parts, 2) }
}

/// A layer on the expert path: the dense (grouped) form plus its experts,
/// one row of an [`ExpertPool`] — its own one-row pool until the model's
/// layers are gathered into one ([`super::knobs::unify_pools`]).
pub struct MoeLayer<L> {
    dense: L,
    pool: Arc<ExpertPool>,
    /// Its row in `pool`.
    row: usize,
    layout: SeqLayout,
    out_dim: usize,
    /// The experts' channels as a file cut them ([`conv_ranges`]), kept
    /// through a rebuild of float experts.
    cut: Option<Vec<Range<usize>>>,
}

impl<L: Dense> MoeLayer<L> {
    /// Through the expert path, whole sequence.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_with(x, &mut SeqState::new())
    }

    /// Through the expert path with carried `state`.
    pub fn forward_with(&self, x: Tensor<3>, state: &mut SeqState) -> Tensor<3> {
        let grouped = |x: Tensor<3>, r: &[Range<usize>]| self.dense.dense(x, r);
        self.pool.run_seq(self.row, x, self.layout, self.out_dim, Some(&grouped), state)
    }
}

impl<L> MoeLayer<L> {
    /// The layer's pool (keep fraction, hit counters, tiers).
    #[must_use]
    pub const fn pool(&self) -> &Arc<ExpertPool> {
        &self.pool
    }

    /// The dense form.
    #[must_use]
    pub const fn inner(&self) -> &L {
        &self.dense
    }

    fn new(dense: L, experts: Vec<Arc<dyn ExpertExec>>, layout: SeqLayout, out_dim: usize) -> Self {
        Self { dense, pool: Arc::new(ExpertPool::new(vec![experts])), row: 0, layout, out_dim, cut: None }
    }

    /// Its experts, as they stand in its pool.
    pub fn experts(&self) -> Vec<Arc<dyn ExpertExec>> {
        (0..self.pool.row_len(self.row)).map(|e| self.pool.home(self.row, e)).collect()
    }

    /// Put it in `pool` at `row` (its experts are already there:
    /// [`super::knobs::unify_pools`] built the pool from them).
    pub fn set_pool(&mut self, pool: Arc<ExpertPool>, row: usize) {
        self.pool = pool;
        self.row = row;
    }
}

/// A layer that sits in an [`ExpertPool`] as one row, whatever it computes:
/// what gathering a model's layers into one pool needs of it.
pub trait Pooled {
    /// Its experts, as they stand in its pool.
    fn experts(&self) -> Vec<Arc<dyn ExpertExec>>;
    /// Put it in `pool` at `row`.
    fn set_pool(&mut self, pool: Arc<ExpertPool>, row: usize);
}

impl<L> Pooled for MoeLayer<L> {
    fn experts(&self) -> Vec<Arc<dyn ExpertExec>> {
        MoeLayer::experts(self)
    }
    fn set_pool(&mut self, pool: Arc<ExpertPool>, row: usize) {
        MoeLayer::set_pool(self, pool, row);
    }
}

macro_rules! deref_to_dense {
    ($t:ty) => {
        impl std::ops::Deref for MoeLayer<$t> {
            type Target = $t;
            fn deref(&self) -> &$t {
                &self.dense
            }
        }
        impl std::ops::DerefMut for MoeLayer<$t> {
            fn deref_mut(&mut self) -> &mut $t {
                &mut self.dense
            }
        }
    };
}
// Not for `Linear`: `linear2(&layer, x)` would silently bypass the experts.
deref_to_dense!(Conv);
deref_to_dense!(ConvT);
deref_to_dense!(BiLstm);

impl crate::auto::QuantSite for MoeLayer<Conv> {
    fn begin_calibration(&mut self) {
        self.dense.begin_calibration();
    }
    fn quantise(&mut self, amax: Option<Vec<f32>>) -> Result<(), String> {
        self.dense.quantise(amax)?;
        self.rebuild();
        Ok(())
    }
    fn quantise_packed(&mut self, amax: Option<Vec<f32>>, key: Option<&str>) -> Result<(), String> {
        self.dense.quantise_packed(amax, key)?;
        self.rebuild();
        Ok(())
    }
    fn calibration(&self) -> Option<Vec<f32>> {
        self.dense.calibration()
    }
    fn fits(&self, amax: &[f32]) -> bool {
        self.dense.fits(amax)
    }
    fn release(&mut self) {
        self.dense.release();
        self.rebuild();
    }
    fn settle(&mut self) {
        self.dense.settle();
    }
}

const fn host_tier() -> Tier {
    Tier { device: 0, precision: Precision::F32 }
}

// ------------------------------------------------------------------ conv

/// Output channels `out` of a conv (whole groups when grouped): a view of
/// the layer's weights (shared tensors), run by the layer's own grouped
/// executor over its channels.
struct ConvExpert {
    conv: Conv,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("conv expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn halo(&self) -> (usize, usize) {
        self.halo
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        self.conv.forward_channels(x, &[self.out[0]..self.out[0] + self.out.len()])
    }
}

/// Output lane groups `groups` of a conv's int8 kernel: the int8 expert.
struct QConvExpert {
    conv: Conv,
    q: Arc<QConv1d>,
    mask: u64,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for QConvExpert {
    fn tier(&self) -> Tier {
        Tier { device: 0, precision: Precision::Q8 }
    }
    fn resident_bytes(&self) -> u64 {
        (self.out.len() * self.q.ci()) as u64
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("int8 conv expert: sequence form only (run_seq / run_int8)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn halo(&self) -> (usize, usize) {
        self.halo
    }
    fn int8_groups(&self) -> u64 {
        self.mask
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        self.conv.forward_channels(x, &[self.out[0]..self.out[0] + self.out.len()])
    }
}

fn conv_experts(c: &Conv, experts: usize) -> Vec<Arc<dyn ExpertExec>> {
    let spec = *c.spec();
    if let Some(q) = c.int8_shared() {
        let co = c.channels().1;
        let lanes = q.co_padded().div_ceil(LANE);
        assert!(lanes <= 64, "int8 experts: at most 64 lane groups");
        return split(lanes, experts)
            .into_iter()
            .map(|r| {
                let mask = r.clone().fold(0u64, |m, g| m | 1 << g);
                let out = (r.start * LANE..(r.end * LANE).min(co)).collect();
                Arc::new(QConvExpert { conv: c.shallow(), q: q.clone(), mask, out, halo: spec.pads() }) as Arc<dyn ExpertExec>
            })
            .collect();
    }
    let co = c.channels().1;
    let g = spec.groups;
    let cog = co / g;
    let units = if g > 1 { g } else { co };
    if g > 1 { split(units, experts) } else { split_aligned(units, experts) }
        .into_iter()
        .map(|r| {
            let o = if g > 1 { r.start * cog..r.end * cog } else { r };
            Arc::new(ConvExpert { conv: c.shallow(), out: o.collect(), halo: spec.pads() }) as Arc<dyn ExpertExec>
        })
        .collect()
}

fn cut_experts(c: &Conv, ranges: &[Range<usize>]) -> Vec<Arc<dyn ExpertExec>> {
    let halo = c.spec().pads();
    ranges.iter().map(|r| Arc::new(ConvExpert { conv: c.shallow(), out: r.clone().collect(), halo }) as Arc<dyn ExpertExec>).collect()
}

/// A conv on the expert path whose experts are the output channels
/// `ranges` (contiguous, in order, covering every channel): a file's cut.
///
/// # Panics
/// `ranges` do not cover the channels one after another, or the conv is
/// grouped or int8.
#[must_use]
pub fn conv_ranges(c: Conv, ranges: &[Range<usize>]) -> MoeLayer<Conv> {
    let co = c.channels().1;
    let spec = *c.spec();
    assert!(spec.groups == 1 && c.int8_shared().is_none(), "a file's experts: an ungrouped float conv");
    assert!(ranges.first().is_some_and(|r| r.start == 0) && ranges.last().is_some_and(|r| r.end == co) && ranges.windows(2).all(|w| w[0].end == w[1].start), "experts {ranges:?} of {co} channels");
    let e = cut_experts(&c, ranges);
    let mut m = MoeLayer::new(c, e, SeqLayout::Channels, co);
    m.cut = Some(ranges.to_vec());
    m
}

/// A conv on the expert path.
#[must_use]
pub fn conv(c: Conv, experts: usize) -> MoeLayer<Conv> {
    let e = conv_experts(&c, experts);
    let co = c.channels().1;
    MoeLayer::new(c, e, SeqLayout::Channels, co)
}

impl MoeLayer<Conv> {
    /// Replace the weights (dense and experts).
    pub fn set_weights(&mut self, w: Tensor<3>, bias: Option<Tensor<1>>) {
        self.dense.set_weights(w, bias);
        self.rebuild();
    }

    /// Experts again from the dense layer (after its weights or int8 form
    /// changed), hot-swapped into the same pool, so whoever holds the pool
    /// (its knobs, placement) keeps it.
    fn rebuild(&mut self) {
        let n = self.pool.row_len(self.row);
        let experts = match &self.cut {
            Some(cut) if self.dense.int8_shared().is_none() => cut_experts(&self.dense, cut),
            _ => conv_experts(&self.dense, n),
        };
        if experts.len() == n {
            for (e, x) in experts.into_iter().enumerate() {
                drop(self.pool.swap(self.row, e, x));
            }
        } else {
            // Another count (int8 lane groups for float channels, or
            // back): the row is replaced in the same pool, so the model's
            // one pool — and whoever holds it — keeps the layer.
            drop(self.pool.replace_row(self.row, experts));
        }
    }

    /// The host int8 path through the expert pool: pre-quantised time-major
    /// input, the caller's per-chunk routing in `plan`. `kernel`: the layer's
    /// int8 kernel, or a channel-permuted copy of it
    /// ([`crate::nn::conv_moe::ConvMoe`]).
    #[allow(clippy::too_many_arguments)]
    pub fn run_int8(
        &self,
        kernel: &QConv1d,
        xq: &[i8],
        xs: &[f32],
        t: usize,
        out: &mut [f32],
        accumulate: bool,
        plan: &Plan<'_>,
    ) -> Moments {
        self.pool.run_int8(self.row, kernel, xq, xs, t, out, accumulate, plan)
    }
}

// --------------------------------------------------------- transposed conv

/// Output channels `out` of a transposed conv: a view run by the layer's
/// grouped executor.
struct ConvTExpert {
    conv: ConvT,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvTExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("transposed-conv expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn halo(&self) -> (usize, usize) {
        self.halo
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        self.conv.forward_channels(x, &[self.out[0]..self.out[0] + self.out.len()])
    }
}

/// A transposed conv on the expert path.
#[must_use]
pub fn conv_t(c: ConvT, experts: usize) -> MoeLayer<ConvT> {
    let (stride, _, _, g) = c.shape();
    let [_, cog, k] = c.weight().dims();
    let co = cog * g;
    let halo = (k.div_ceil(stride), k.div_ceil(stride));
    let units = if g > 1 { g } else { co };
    let e = (if g > 1 { split(units, experts) } else { split_aligned(units, experts) })
        .into_iter()
        .map(|r| {
            let o = if g > 1 { r.start * cog..r.end * cog } else { r };
            Arc::new(ConvTExpert { conv: c.shallow(), out: o.collect(), halo }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(c, e, SeqLayout::Channels, co)
}

// -------------------------------------------------------------- projection

/// Output columns `out` of a projection: a view of the layer (shared
/// tensors), run by the layer's grouped executor.
struct LinearExpert {
    lin: Linear,
    out: Vec<usize>,
}

impl LinearExpert {
    fn cols(&self) -> [Range<usize>; 1] {
        [self.out[0]..self.out[0] + self.out.len()]
    }
}

impl ExpertExec for LinearExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer
    }
    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.lin.weight.val().device();
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), &device);
        self.run_tensor(x).into_data().convert::<f32>().try_into_vec::<f32>().expect("expert readback")
    }
    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        linear_channels(&self.lin, x.unsqueeze::<3>(), &self.cols()).squeeze_dim::<2>(0)
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        linear_channels(&self.lin, x, &self.cols())
    }
}

/// A projection on the expert path.
#[must_use]
pub fn linear(l: Linear, experts: usize) -> MoeLayer<Linear> {
    let out = l.weight.val().dims()[1];
    let e = split_aligned(out, experts)
        .into_iter()
        .map(|r| Arc::new(LinearExpert { lin: l.clone(), out: r.collect() }) as Arc<dyn ExpertExec>)
        .collect();
    MoeLayer::new(l, e, SeqLayout::Rows, out)
}

impl MoeLayer<Linear> {
    /// `[rows, in]` → `[rows, out]` through the expert path.
    pub fn fwd2(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x.unsqueeze::<3>()).squeeze_dim::<2>(0)
    }
}

// ------------------------------------------------------------------- LSTM

/// One direction of a bidirectional LSTM: a recurrent expert whose `(h, c)`
/// carries across calls when the state does. A view of the layer (its
/// weights are shared), run by the layer's own [`BiLstm::dir_from`].
struct LstmExpert {
    lstm: Arc<BiLstm>,
    dir: usize,
    out: Vec<usize>,
}

impl ExpertExec for LstmExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer
    }
    fn run(&self, _x: &[f32], _rows: usize, _hidden: usize) -> Vec<f32> {
        unimplemented!("recurrent expert: sequence form only (run_seq)")
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn run_seq(&self, x: Tensor<3>, e: usize, state: &mut SeqState) -> Tensor<3> {
        let [b, t, c] = x.dims();
        assert_eq!(b, 1, "LSTM expert: batch 1");
        let device = x.device();
        let init = state.take::<(Vec<f32>, Vec<f32>)>(e);
        let (y, hc) = self.lstm.dir_from(x.reshape([t, c]), self.dir, init);
        state.put(e, hc);
        let h = self.out.len();
        Tensor::<1>::from_data(TensorData::new(y, [t * h]), (&device, crate::backend::float_dtype(&device))).reshape([1, t, h])
    }
}

/// A bidirectional LSTM on the expert path: one recurrent expert per
/// direction.
#[must_use]
pub fn lstm(l: BiLstm) -> MoeLayer<BiLstm> {
    let (wih, b, whh, h) = l.parts();
    // The experts' view: the same tensors and recurrent weights (shared).
    let view = Arc::new(BiLstm::new_shared(wih, b, whh, h));
    let e = (0..2)
        .map(|d| Arc::new(LstmExpert { lstm: Arc::clone(&view), dir: d, out: (d * h..(d + 1) * h).collect() }) as Arc<dyn ExpertExec>)
        .collect();
    MoeLayer::new(l, e, SeqLayout::Rows, 2 * h)
}

impl MoeLayer<BiLstm> {
    /// `[T, in]` → `[T, 2H]` through the expert path.
    pub fn fwd(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x.unsqueeze::<3>()).squeeze_dim::<2>(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::conv::{ConvSpec, Pad};

    type Dev = burn::tensor::Device;

    fn rnd<const D: usize>(shape: [usize; D], seed: u64, dev: &Dev) -> Tensor<D> {
        let n: usize = shape.iter().product();
        let mut s = seed;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        Tensor::<1>::from_data(TensorData::new(v, [n]), dev).reshape(shape)
    }

    fn close(a: Tensor<3>, b: Tensor<3>) {
        assert_eq!(a.dims(), b.dims());
        let d = (a - b).abs().max().into_data().convert::<f32>().try_to_vec::<f32>().expect("host")[0];
        assert!(d < 1e-5, "experts vs dense: {d}");
    }

    /// Bit-identical: the experts alone are the grouped arithmetic. On the
    /// processor, that is; on a card see
    /// `gpu_experts_alone_agree_with_grouped_to_rounding`.
    fn exact(a: Tensor<3>, b: Tensor<3>, what: &str) {
        assert_eq!(a.dims(), b.dims());
        let (a, b) = (a.into_data().convert::<f32>().try_to_vec::<f32>().expect("host"), b.into_data().convert::<f32>().try_to_vec::<f32>().expect("host"));
        let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert!(bad == 0, "{what}: experts alone vs grouped differ in {bad} of {} values", a.len());
    }

    /// Every expert run on its own and scattered = the dense layer; with
    /// experts dropped, their channels are zero and the rest unchanged.
    #[test]
    fn every_kind_is_dense_exact() {
        let dev = crate::backend::cpu_device(); // the host path (Kokoro)
        let ungrouped = |l: &dyn Fn(&mut SeqState) -> Tensor<3>| l(&mut SeqState::carrying());
        // conv: plain, dilated, grouped, depthwise
        for (co, ci, g, dil) in [(12, 6, 1, 1), (8, 8, 1, 3), (8, 4, 2, 1), (6, 6, 6, 1), (256, 192, 1, 1)] {
            let spec = ConvSpec::new(3).with_dilation(dil).with_groups(g).with_pad(Pad::Same);
            let c = Conv::new(rnd([co, ci / g, 3], 1, &dev), Some(rnd([co], 2, &dev)), spec);
            let x = rnd([1, ci, 17], 3, &dev);
            let dense = c.forward(x.clone());
            let m = conv(c, 3);
            close(m.forward(x.clone()), dense.clone());
            exact(ungrouped(&|s| m.forward_with(x.clone(), s)), dense, &format!("conv co{co} ci{ci} g{g} dil{dil}"));
        }
        // int8: experts are lane groups of the kernel; alone == grouped
        {
            use crate::auto::QuantSite;
            let spec = ConvSpec::new(3).with_pad(Pad::Same);
            let c = Conv::new(rnd([96, 40, 3], 14, &dev), Some(rnd([96], 15, &dev)), spec);
            let x = rnd([1, 40, 150], 16, &dev);
            let mut m = conv(c, 3);
            m.quantise(None).expect("int8");
            assert!(m.int8().is_some());
            let dense = m.forward(x.clone());
            exact(ungrouped(&|s| m.forward_with(x.clone(), s)), dense, "int8 conv");
            // The host path: pre-quantised input, grouped vs experts alone.
            let q = m.int8_shared().expect("int8");
            let t = 150;
            let h = x.into_data().convert::<f32>().try_into_vec::<f32>().expect("host");
            let (xq, xs) = q.quantise_tm(t, |step, row| {
                for (c, v) in row.iter_mut().enumerate().take(40) {
                    *v = h[c * t + step];
                }
            });
            let cop = q.co_padded();
            for acc in [false, true] {
                let base: Vec<f32> = (0..t * cop).map(|i| (i % 7) as f32 * 0.1).collect();
                let (mut a, mut b) = (base.clone(), base.clone());
                let _hook = crate::nn::moe::experts_only_lock();
                let pa = m.run_int8(&q, &xq, &xs, t, &mut a, acc, &Plan::default());
                crate::nn::set_experts_only(true);
                let pb = m.run_int8(&q, &xq, &xs, t, &mut b, acc, &Plan::default());
                crate::nn::set_experts_only(false);
                let d = a.iter().zip(&b).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
                assert!(d == 0.0, "run_int8 experts alone vs grouped: {d}");
                let dm = pa.mean.iter().zip(&pb.mean).fold(0f64, |d, (x, y)| d.max((x - y).abs()));
                let dv = pa.m2.iter().zip(&pb.m2).fold(0f64, |d, (x, y)| d.max((x - y).abs() / x.abs().max(1.0)));
                assert!(pa.n == pb.n && dm == 0.0 && dv == 0.0, "moments: n {} vs {}, mean {dm}, m2 {dv}", pa.n, pb.n);
            }
        }
        // transposed conv: plain and grouped
        for (ci, co, g) in [(6, 4, 1), (6, 6, 3)] {
            let c = ConvT::new(rnd([ci, co / g, 5], 4, &dev), Some(rnd([co], 5, &dev)), 2, 1, 1, g);
            let x = rnd([1, ci, 9], 6, &dev);
            let dense = c.forward(x.clone());
            let m = conv_t(c, 2);
            exact(ungrouped(&|s| m.forward_with(x.clone(), s)), dense, &format!("conv_t ci{ci} co{co} g{g}"));
        }
        // projection
        let l = crate::nn::linear_from(rnd([10, 7], 7, &dev), Some(rnd([7], 8, &dev)));
        let x = rnd([1, 5, 10], 9, &dev);
        let dense = crate::nn::linear(&l, x.clone());
        let m = linear(l, 3);
        exact(ungrouped(&|s| m.forward_with(x.clone(), s)), dense, "linear");
        // LSTM: both directions, and state carried in two halves = one call
        let h = 4;
        let l = BiLstm::new(rnd([5, 8 * h], 10, &dev), rnd([8 * h], 11, &dev), {
            let w: Tensor<1> = rnd([2 * h * 4 * h], 12, &dev);
            w.into_data().try_into_vec::<f32>().expect("host")
        }, h);
        let x = rnd([1, 6, 5], 13, &dev);
        let [_, t, c] = x.dims();
        let dense = l.fwd(x.clone().reshape([t, c])).unsqueeze::<3>();
        let m = lstm(l);
        exact(ungrouped(&|s| m.forward_with(x.clone(), s)), dense.clone(), "lstm");
        let mut s = SeqState::carrying();
        let a = m.forward_with(x.clone().narrow(1, 0, 3), &mut s);
        let b = m.forward_with(x.narrow(1, 3, 3), &mut s);
        // Forward direction streams exactly.
        close(Tensor::cat(vec![a, b], 1).narrow(2, 0, h), dense.narrow(2, 0, h));
    }

    /// On a card the grouped product's tiles differ from an expert's own, so
    /// experts alone agree with grouped only to rounding (exact on the
    /// processor: `every_kind_is_dense_exact`). The tolerance: an output
    /// sums ci·k products, and the card may round both factors to 16 bits —
    /// half a unit in the last place each, over products of mean size 1/4
    /// (as in `gpu_convs_run_every_length`); two roundings of the same sum
    /// differ by at most twice that. A projection is exact even here: its
    /// executor runs the whole call and slices it (`linear_channels`).
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_experts_alone_agree_with_grouped_to_rounding() {
        let card = crate::backend::cuda_device();
        let (co, ci, k, t) = (256usize, 192usize, 3usize, 161usize);
        let spec = ConvSpec::new(k).with_pad(Pad::Same);
        let c = Conv::new(rnd([co, ci, k], 1, &card), Some(rnd([co], 2, &card)), spec);
        let x = rnd([1, ci, t], 3, &card);
        let m = conv(c, 8);
        let _hook = crate::nn::moe::experts_only_lock();
        let grouped = m.forward(x.clone());
        crate::nn::set_experts_only(true);
        let alone = m.forward(x);
        crate::nn::set_experts_only(false);
        let read = |y: Tensor<3>| y.into_data().convert::<f32>().try_to_vec::<f32>().expect("host");
        let (g, a) = (read(grouped), read(alone));
        assert_eq!(g.len(), a.len());
        let worst = g.iter().zip(&a).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
        let peak = g.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        eprintln!("conv experts alone vs grouped on the card: worst {worst:.2e} of peak {peak:.2}");
        assert!(peak > 0.0);
        let limit = 2.0 * (ci * k) as f32 / 4.0 * 2.0 * 2.0f32.powi(-11);
        assert!(worst < limit, "experts alone vs grouped: {worst} of {peak}, limit {limit}");
        // A projection's experts slice the whole call: exact on the card too.
        let l = crate::nn::linear_from(rnd([64, 96], 7, &card), Some(rnd([96], 8, &card)));
        let x = rnd([1, t, 64], 9, &card);
        let m = linear(l, 3);
        let grouped = m.forward(x.clone());
        crate::nn::set_experts_only(true);
        let alone = m.forward(x);
        crate::nn::set_experts_only(false);
        exact(alone, grouped, "linear on the card");
    }
}
