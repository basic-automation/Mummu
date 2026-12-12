//! **Onboarding to the expert path.** Any model's conv, transposed conv,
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
//!   channels: the dense layer again (the test below and the parity test
//!   check it);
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
use burn::tensor::{Int, Tensor, TensorData};

use super::conv::{Conv, ConvT};
use super::lstm::BiLstm;
use super::moe::{ExpertExec, ExpertPool, SeqLayout, SeqState};
use crate::flex::conv_i8::{CHUNK, LANE, Moments, Plan, QConv1d};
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

/// The dense form of a layer: all its experts as one grouped executor, in
/// the layer's [`SeqLayout`].
pub trait Dense: Send + Sync {
    fn dense(&self, x: Tensor<3>) -> Tensor<3>;
}

impl Dense for Conv {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

impl Dense for ConvT {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

impl Dense for Linear {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        super::linear(self, x)
    }
}

impl Dense for BiLstm {
    fn dense(&self, x: Tensor<3>) -> Tensor<3> {
        let [_, t, c] = x.dims();
        self.fwd(x.reshape([t, c])).unsqueeze::<3>()
    }
}

/// A layer on the expert path: the dense (grouped) form plus its experts in
/// a one-layer [`ExpertPool`].
pub struct MoeLayer<L> {
    dense: L,
    pool: Arc<ExpertPool>,
    layout: SeqLayout,
    out_dim: usize,
}

impl<L: Dense> MoeLayer<L> {
    /// Through the expert path, whole sequence.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_with(x, &mut SeqState::new())
    }

    /// Through the expert path with carried `state`.
    pub fn forward_with(&self, x: Tensor<3>, state: &mut SeqState) -> Tensor<3> {
        let grouped = |x: Tensor<3>| self.dense.dense(x);
        super::tap::run(super::tap::id(&self.dense), x, |x| {
            self.pool.run_seq(0, x, self.layout, self.out_dim, Some(&grouped), state)
        })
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
        Self { dense, pool: Arc::new(ExpertPool::new(vec![experts])), layout, out_dim }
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
    fn calibration(&self) -> Option<Vec<f32>> {
        self.dense.calibration()
    }
    fn release(&mut self) {
        self.dense.release();
        self.rebuild();
    }
}

fn f32_bytes(n: usize) -> u64 {
    4 * n as u64
}

const fn host_tier() -> Tier {
    Tier { device: 0, precision: Precision::F32 }
}

fn index(v: Range<usize>, device: &burn::tensor::Device) -> Tensor<1, Int> {
    let idx: Vec<i64> = v.map(|i| i64::try_from(i).expect("channel fits i64")).collect();
    let n = idx.len();
    Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), device)
}

// ------------------------------------------------------------------ conv

/// Output channels `out` of a conv (whole groups when grouped), reading input
/// channels `inp`.
struct ConvExpert {
    conv: Conv,
    inp: Option<Tensor<1, Int>>,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn stageable(&self) -> bool {
        self.conv.int8().is_none()
    }
    fn is_staged(&self) -> bool {
        false
    }
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        // The int8 form runs on the host kernel only.
        if self.conv.int8().is_some() {
            return None;
        }
        let conv = Conv::new(self.conv.weight().to_device(device), self.conv.bias().map(|b| b.to_device(device)), *self.conv.spec());
        Some(Arc::new(Self { conv, inp: self.inp.as_ref().map(|i| i.clone().to_device(device)), out: self.out.clone(), halo: self.halo }))
    }
    fn resident_bytes(&self) -> u64 {
        let (ci, co) = self.conv.channels();
        f32_bytes(co * ci / self.conv.spec().groups * self.conv.spec().kernel)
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
        let x = match &self.inp {
            Some(i) => x.select(1, i.clone()),
            None => x,
        };
        self.conv.forward(x)
    }
}

/// Output lane groups `groups` of a conv's int8 kernel: the int8 expert.
struct QConvExpert {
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
        let [b, ci, t] = x.dims();
        assert_eq!(b, 1, "int8 conv expert: batch 1");
        let device = x.device();
        let h = x.into_data().convert::<f32>().try_into_vec::<f32>().expect("conv readback");
        let (xq, xs) = self.q.quantise_tm(t, |step, row| {
            for (c, v) in row.iter_mut().enumerate().take(ci) {
                *v = h[c * t + step];
            }
        });
        let (n, cop) = (self.q.out_len(t), self.q.co_padded());
        let masks = vec![self.mask; n.div_ceil(CHUNK)];
        let plan = Plan { out_groups: Some(&masks), out_group: LANE, ..Plan::default() };
        let mut y = vec![0.0f32; n * cop];
        let _ = self.q.conv_plan(&xq, &xs, t, &mut y, false, &plan);
        let o = self.out.len();
        let mut v = vec![0.0f32; o * n];
        for (i, &c) in self.out.iter().enumerate() {
            for s in 0..n {
                v[i * n + s] = y[s * cop + c];
            }
        }
        Tensor::<1>::from_data(TensorData::new(v, [o * n]), (&device, crate::backend::float_dtype(&device)))
            .reshape([1, o, n])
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
                Arc::new(QConvExpert { q: q.clone(), mask, out, halo: spec.pads() }) as Arc<dyn ExpertExec>
            })
            .collect();
    }
    let (ci, co) = c.channels();
    let g = spec.groups;
    let (cig, cog) = (ci / g, co / g);
    let (w, b) = (c.weight(), c.bias());
    let device = w.device();
    let units = if g > 1 { g } else { co };
    split(units, experts)
        .into_iter()
        .map(|r| {
            let (o, inp, gs) = if g > 1 {
                (r.start * cog..r.end * cog, Some(index(r.start * cig..r.end * cig, &device)), r.len())
            } else {
                (r.clone(), None, 1)
            };
            let conv = Conv::new(
                w.clone().narrow(0, o.start, o.len()),
                b.clone().map(|b| b.narrow(0, o.start, o.len())),
                spec.with_groups(gs),
            );
            Arc::new(ConvExpert { conv, inp, out: o.collect(), halo: spec.pads() }) as Arc<dyn ExpertExec>
        })
        .collect()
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
    /// changed), keeping the pool's keep fraction.
    fn rebuild(&mut self) {
        let n = self.pool.row_len(0);
        let keep = self.pool.keep_fraction();
        self.pool = Arc::new(ExpertPool::new(vec![conv_experts(&self.dense, n)]));
        self.pool.set_keep_fraction(keep);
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
        self.pool.run_int8(0, kernel, xq, xs, t, out, accumulate, plan)
    }
}

// --------------------------------------------------------- transposed conv

struct ConvTExpert {
    conv: ConvT,
    inp: Option<Tensor<1, Int>>,
    out: Vec<usize>,
    halo: (usize, usize),
}

impl ExpertExec for ConvTExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn stageable(&self) -> bool {
        true
    }
    fn is_staged(&self) -> bool {
        false
    }
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        let (stride, pad, out_pad, groups) = self.conv.shape();
        let conv = ConvT::new(self.conv.weight().to_device(device), self.conv.bias().map(|b| b.to_device(device)), stride, pad, out_pad, groups);
        Some(Arc::new(Self { conv, inp: self.inp.as_ref().map(|i| i.clone().to_device(device)), out: self.out.clone(), halo: self.halo }))
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.conv.weight().dims().iter().product())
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
        let x = match &self.inp {
            Some(i) => x.select(1, i.clone()),
            None => x,
        };
        self.conv.forward(x)
    }
}

/// A transposed conv on the expert path.
#[must_use]
pub fn conv_t(c: ConvT, experts: usize) -> MoeLayer<ConvT> {
    let (w, b) = (c.weight(), c.bias());
    let (stride, pad, out_pad, g) = c.shape();
    let [ci, cog, k] = w.dims();
    let (cig, co) = (ci / g, cog * g);
    let device = w.device();
    let halo = (k.div_ceil(stride), k.div_ceil(stride));
    let units = if g > 1 { g } else { co };
    let e = split(units, experts)
        .into_iter()
        .map(|r| {
            let (wr, o, inp, gs) = if g > 1 {
                (
                    w.clone().narrow(0, r.start * cig, r.len() * cig),
                    r.start * cog..r.end * cog,
                    Some(index(r.start * cig..r.end * cig, &device)),
                    r.len(),
                )
            } else {
                (w.clone().narrow(1, r.start, r.len()), r.clone(), None, 1)
            };
            let conv = ConvT::new(wr, b.clone().map(|b| b.narrow(0, o.start, o.len())), stride, pad, out_pad, gs);
            Arc::new(ConvTExpert { conv, inp, out: o.collect(), halo }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(c, e, SeqLayout::Channels, co)
}

// -------------------------------------------------------------- projection

/// Output columns `out` of a projection: the row FFN expert.
struct LinearExpert {
    lin: Linear,
    out: Vec<usize>,
}

impl ExpertExec for LinearExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn stageable(&self) -> bool {
        true
    }
    fn is_staged(&self) -> bool {
        false
    }
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        use burn::module::Module;
        Some(Arc::new(Self { lin: self.lin.clone().to_device(device), out: self.out.clone() }))
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.lin.weight.val().dims().iter().product())
    }
    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.lin.weight.val().device();
        let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), &device);
        super::linear2(&self.lin, x).into_data().convert::<f32>().try_into_vec::<f32>().expect("expert readback")
    }
    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        super::linear2(&self.lin, x)
    }
    fn out_channels(&self) -> &[usize] {
        &self.out
    }
    fn run_seq(&self, x: Tensor<3>, _e: usize, _s: &mut SeqState) -> Tensor<3> {
        super::linear(&self.lin, x)
    }
}

/// A projection on the expert path.
#[must_use]
pub fn linear(l: Linear, experts: usize) -> MoeLayer<Linear> {
    let w = l.weight.val();
    let out = w.dims()[1];
    let b = l.bias.as_ref().map(burn::module::Param::val);
    let e = split(out, experts)
        .into_iter()
        .map(|r| {
            let lin = super::linear_from(
                w.clone().narrow(1, r.start, r.len()),
                b.clone().map(|b| b.narrow(0, r.start, r.len())),
            );
            Arc::new(LinearExpert { lin, out: r.collect() }) as Arc<dyn ExpertExec>
        })
        .collect();
    MoeLayer::new(l, e, SeqLayout::Rows, out)
}

impl MoeLayer<Linear> {
    /// `[rows, in]` → `[rows, out]` through the expert path.
    pub fn fwd2(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x.unsqueeze::<3>()).squeeze_dim::<2>(0)
    }

    /// `[b, t, in]` → `[b, t, out]` through the expert path.
    pub fn fwd3(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward(x)
    }
}

// ------------------------------------------------------------------- LSTM

/// One direction of a bidirectional LSTM: a recurrent expert whose `(h, c)`
/// carries across calls when the state does.
struct LstmExpert {
    wih: Tensor<2>, // [in, 4H]
    b: Tensor<1>,   // [4H]
    whh: Vec<f32>,  // [H][4H]
    h: usize,
    reverse: bool,
    out: Vec<usize>,
}

impl ExpertExec for LstmExpert {
    fn tier(&self) -> Tier {
        host_tier()
    }
    fn stageable(&self) -> bool {
        true
    }
    fn is_staged(&self) -> bool {
        false
    }
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        Some(Arc::new(Self {
            wih: self.wih.clone().to_device(device),
            b: self.b.clone().to_device(device),
            whh: self.whh.clone(),
            h: self.h,
            reverse: self.reverse,
            out: self.out.clone(),
        }))
    }
    fn resident_bytes(&self) -> u64 {
        f32_bytes(self.wih.dims().iter().product::<usize>() + self.whh.len() + 4 * self.h)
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
        let h4 = 4 * self.h;
        let xw: Vec<f32> = (x.reshape([t, c]).matmul(self.wih.clone()) + self.b.clone().unsqueeze::<2>())
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("lstm readback");
        let seq: Vec<f32> = if self.reverse {
            (0..t).rev().flat_map(|s| xw[s * h4..(s + 1) * h4].iter().copied()).collect()
        } else {
            xw
        };
        let init = state.take::<(Vec<f32>, Vec<f32>)>(e);
        let (y, hc) = super::lstm::lstm_dir_from(&seq, &self.whh, self.h, init);
        state.put(e, hc);
        let y: Vec<f32> = if self.reverse {
            (0..t).rev().flat_map(|s| y[s * self.h..(s + 1) * self.h].iter().copied()).collect()
        } else {
            y
        };
        Tensor::<1>::from_data(TensorData::new(y, [t * self.h]), (&device, crate::backend::float_dtype(&device)))
            .reshape([1, t, self.h])
    }
}

/// A bidirectional LSTM on the expert path: one recurrent expert per
/// direction.
#[must_use]
pub fn lstm(l: BiLstm) -> MoeLayer<BiLstm> {
    let (wih, b, whh, h) = l.parts();
    let h4 = 4 * h;
    let e = (0..2)
        .map(|d| {
            Arc::new(LstmExpert {
                wih: wih.clone().narrow(1, d * h4, h4),
                b: b.clone().narrow(0, d * h4, h4),
                whh: whh[d * h * h4..(d + 1) * h * h4].to_vec(),
                h,
                reverse: d == 1,
                out: (d * h..(d + 1) * h).collect(),
            }) as Arc<dyn ExpertExec>
        })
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

    /// Every expert run on its own and scattered = the dense layer; with
    /// experts dropped, their channels are zero and the rest unchanged.
    #[test]
    fn every_kind_is_dense_exact() {
        let dev = Dev::default();
        let ungrouped = |l: &dyn Fn(&mut SeqState) -> Tensor<3>| l(&mut SeqState::carrying());
        // conv: plain, dilated, grouped, depthwise
        for (co, ci, g, dil) in [(12, 6, 1, 1), (8, 8, 1, 3), (8, 4, 2, 1), (6, 6, 6, 1)] {
            let spec = ConvSpec::new(3).with_dilation(dil).with_groups(g).with_pad(Pad::Same);
            let c = Conv::new(rnd([co, ci / g, 3], 1, &dev), Some(rnd([co], 2, &dev)), spec);
            let x = rnd([1, ci, 17], 3, &dev);
            let dense = c.forward(x.clone());
            let m = conv(c, 3);
            close(m.forward(x.clone()), dense.clone());
            close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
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
            close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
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
            close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
        }
        // projection
        let l = super::super::linear_from(rnd([10, 7], 7, &dev), Some(rnd([7], 8, &dev)));
        let x = rnd([1, 5, 10], 9, &dev);
        let dense = super::super::linear(&l, x.clone());
        let m = linear(l, 3);
        close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense);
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
        close(ungrouped(&|s| m.forward_with(x.clone(), s)), dense.clone());
        let mut s = SeqState::carrying();
        let a = m.forward_with(x.clone().narrow(1, 0, 3), &mut s);
        let b = m.forward_with(x.narrow(1, 3, 3), &mut s);
        // Forward direction streams exactly.
        close(Tensor::cat(vec![a, b], 1).narrow(2, 0, h), dense.narrow(2, 0, h));
    }
}
