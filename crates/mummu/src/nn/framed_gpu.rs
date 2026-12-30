//! A decode step's products with what stands around them, in one launch.
//!
//! At one row of activations a launch costs about as much as the small work
//! many of them do, and each waits for the one before. What a residual layer
//! puts around a product needs no launch of its own:
//!
//! - **the norm before it.** Every row of `x · W` reads all of `x` anyway: it
//!   sums the squares on the way, multiplies by `gamma` as it reads and
//!   divides its sum by the RMS at the end. No barrier, one more vector read;
//! - **the residual behind it.** A row adds its own element of the residual,
//!   as it adds a bias;
//! - **a gated short convolution's middle.** Channel `d` needs rows `d` of
//!   the three products alone, so the workgroup that sums them does the step;
//! - **a routed layer's choice.** Many workgroups read the router, one adds
//!   up their logits and picks the experts too; their gates take the norm and their weighted sum
//!   the residual.
//!
//! An attention layer is then `q/k/v`, the attention, `o`; a feed-forward
//! layer the gates and `down` (behind the route, where it has one); a
//! convolution its two products: what the data flow asks for. Whether the norm
//! goes inside the product or keeps a launch of its own is raced per shape
//! with the product's launch shape ([`super::launch`]). [`crate::onboard`] says which node stands beside
//! which; where a product cannot take its neighbour ([`fits`]) the functions
//! here do the same in separate steps.

use burn::backend::Backend;
use burn::backend::backend_extension;
use burn::backend::tensor::{FloatTensor, IntTensor};
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::module::Param;
use burn::nn::{Linear, RmsNorm};
use burn::tensor::{DType, Device, FloatDType, Tensor};

use super::Activation;
use super::kquant_gpu::{GpuBank, GpuWeight};

/// What a residual layer does before and behind its block, handed to the
/// block: it answers `plus + block(norm(x))` for one decode row `x`.
#[derive(Debug, Clone, Default)]
pub struct Around<'a> {
    pub norm: Option<&'a RmsNorm>,
    /// `[1, hidden]`.
    pub plus: Option<Tensor<2>>,
}

/// What a kernel does besides the product.
const NORM: u32 = 1;
const BIAS: u32 = 2;
const PLUS: u32 = 4;
/// `act(x · w) ⊙ (x · w2)`, `act` SiLU,
const PAIR: u32 = 8;
/// or [`Activation::GeluTanh`].
const TANH: u32 = 16;
/// The product times the first value beside it (in the bias's place), ahead
/// of [`PLUS`].
const SCALE: u32 = 32;
/// A router of one column answers its sigmoid, not a choice.
const SIGMOID: u32 = 64;
/// Experts end to end: there is a second run of units behind the first, over
/// weights of its own.
const TWO: u32 = 128;
/// The first run's units are weighed by the choice of their owners.
const OWNED: u32 = 256;
/// The first run has no gate: `act(up + bias)`, the bias where [`BIAS`].
const GATELESS: u32 = 512;
/// The second run has no gate.
const GATELESS2: u32 = 1024;
/// The second run's units have a bias of their own.
const BIAS2: u32 = 2048;
/// `act` is exact (erf) GELU, not SiLU or the tanh approximation.
const EXACT: u32 = 4096;

/// What `act` adds to [`PAIR`]; `None`: no kernel here has it.
const fn gate_bits(act: Activation) -> Option<u32> {
    match act {
        Activation::Silu => Some(PAIR),
        Activation::GeluTanh => Some(PAIR | TANH),
        _ => None,
    }
}

/// Does the gate of a [`swiglu`] with `act` take the norm before it?
#[must_use]
pub const fn gated(act: Activation) -> bool {
    gate_bits(act).is_some()
}

/// What a run of units with `act` adds, gated or not; `None`: no kernel
/// here has it. Without a gate the activation stands alone, so exact GELU
/// (Whisper, MiniLM) has one too.
const fn units_bits(act: Activation, gated: bool) -> Option<u32> {
    if gated {
        return gate_bits(act);
    }
    match act {
        Activation::Silu => Some(0),
        Activation::GeluTanh => Some(TANH),
        Activation::Gelu => Some(EXACT),
        _ => None,
    }
}

/// Do the units of a run with `act`, gated or not, run framed?
#[must_use]
pub const fn units_fit(act: Activation, gated: bool) -> bool {
    units_bits(act, gated).is_some()
}

thread_local! {
    static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` with every product on this thread in launches of its own: what the
/// framed step is compared with.
pub fn without<T>(f: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            OFF.set(self.0);
        }
    }
    let _back = Back(OFF.replace(true));
    f()
}

/// Kernels of routed experts launched in this process, those of a recording
/// once: a benchmark's proof that it ran them.
#[must_use]
pub fn experts_launched() -> u64 {
    EXPERTS.load(std::sync::atomic::Ordering::Relaxed)
}

static EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Framed kernels of every kind launched in this process, counted like
/// [`experts_launched`].
#[must_use]
pub fn launched() -> u64 {
    ALL.load(std::sync::atomic::Ordering::Relaxed)
}

static ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every framed launch from here on this way, without a race; `None`: raced
/// again.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn pin(c: Option<[u32; 3]>) {
    *cube_impl::FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = c;
}

/// Not inside [`without`].
#[must_use]
pub fn on() -> bool {
    !OFF.get()
}

/// `p`'s blocks on `device`, when a kernel here can read them.
fn blocks(p: &Param<Tensor<2>>, device: &Device) -> Option<GpuWeight> {
    if !on() || !super::kquant_gpu::supported(device) || super::refarith::enabled() {
        return None;
    }
    let w = super::kquant::site(&p.id)?.gpu_native()?.clone();
    (w.parts().0.device() == *device).then_some(w)
}

/// Does a product with `p` take its neighbours on `device`?
#[must_use]
pub fn fits(p: &Param<Tensor<2>>, device: &Device) -> bool {
    blocks(p, device).is_some()
}

/// [`fits`] for all of `ps`, over one input.
#[must_use]
pub fn all_fit(ps: &[&Param<Tensor<2>>], device: &Device) -> bool {
    let width = |p: &&Param<Tensor<2>>| blocks(p, device).map(|w| w.parts().3);
    let first = ps.first().and_then(width);
    first.is_some() && ps.iter().all(|p| width(p) == first)
}

/// `norm`'s weight and epsilon for a row of `width` values.
fn gamma_of(norm: Option<&RmsNorm>, width: usize) -> Option<(Tensor<1>, f32)> {
    norm.map(|n| {
        let g = n.gamma.val();
        assert_eq!(g.dims(), [width], "a norm as wide as the row it reads");
        (g.cast(FloatDType::F32), n.epsilon as f32)
    })
}

fn one_f32_row(x: &Tensor<2>) -> bool {
    x.dims()[0] == 1 && x.dtype() == DType::F32
}

/// The optional inputs of one launch; what is absent is stood in for by the
/// product's own input and never read.
fn frame(x: &Tensor<2>, gamma: Option<Tensor<1>>, bias: Option<Tensor<1>>, plus: Option<Tensor<2>>) -> ([Tensor<1>; 3], u32) {
    let has = u32::from(gamma.is_some()) * NORM | u32::from(bias.is_some()) * BIAS | u32::from(plus.is_some()) * PLUS;
    let flat = |t: Tensor<2>| {
        let n = t.dims()[1];
        t.reshape([n])
    };
    let or_x = |t: Option<Tensor<1>>| t.map_or_else(|| flat(x.clone()), |t| t.cast(FloatDType::F32));
    ([or_x(gamma), or_x(bias), or_x(plus.map(flat))], has)
}

/// `plus + norm(x) · lin + bias` for a decode row `x [1, in]`.
#[must_use]
pub fn linear(lin: &Linear, x: Tensor<2>, norm: Option<&RmsNorm>, plus: Option<Tensor<2>>) -> Tensor<2> {
    if (norm.is_some() || plus.is_some())
        && one_f32_row(&x)
        && let Some(w) = blocks(&lin.weight, &x.device())
    {
        return product(&w, None, x, norm, lin.bias.as_ref().map(|b| b.val()), plus);
    }
    let y = super::linear2(lin, normed(norm, x));
    added(y, plus)
}

/// [`linear`] with a weight that has no bias.
#[must_use]
pub fn param(p: &Param<Tensor<2>>, x: Tensor<2>, norm: Option<&RmsNorm>, plus: Option<Tensor<2>>) -> Tensor<2> {
    if (norm.is_some() || plus.is_some())
        && one_f32_row(&x)
        && let Some(w) = blocks(p, &x.device())
    {
        return product(&w, None, x, norm, None, plus);
    }
    let y = super::linear::project_param(normed(norm, x), p);
    added(y, plus)
}

/// Can [`always`] run `a` in framed launches on `device`?
#[must_use]
pub fn always_fits(a: &super::AlwaysOn, device: &Device) -> bool {
    let w = &a.weights;
    gated(w.act) && all_fit(&[&w.gate, &w.up], device) && fits(&w.down, device) && a.gate.as_ref().is_none_or(|g| g.val().device() == *device)
}

/// `plus + s · expert(n)` for a decode row `x [1, in]` over `n = norm(x)`,
/// `s` the sigmoid of `n ·` its gate (1 without one): one launch for `s` and
/// two for the expert. Where they do not fit ([`always_fits`]) the same in
/// separate ones.
#[must_use]
pub fn always(a: &super::AlwaysOn, x: Tensor<2>, norm: Option<&RmsNorm>, plus: Option<Tensor<2>>) -> Tensor<2> {
    let (w, device) = (&a.weights, x.device());
    if !one_f32_row(&x) || !always_fits(a, &device) {
        return added(a.run(normed(norm, x)), plus);
    }
    let Some(gate) = &a.gate else { return swiglu([&w.gate, &w.up, &w.down], w.act, x, norm, plus) };
    let inp = x.dims()[1];
    let (gamma, eps) = gamma_of(norm, inp).unzip();
    let ([gamma, ..], has) = frame(&x, gamma, None, None);
    let s = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_route(
        x.clone().into_dispatch(),
        gate.val().cast(FloatDType::F32).reshape([inp, 1]).into_dispatch(),
        gamma.into_dispatch(),
        eps.unwrap_or(0.0),
        has | SIGMOID,
        1,
        super::Shares::Scores.code(),
    ));
    let bits = gate_bits(w.act).expect("always_fits");
    let [g, u, d] = [&w.gate, &w.up, &w.down].map(|p| blocks(p, &device).expect("always_fits"));
    let mid = if norm.is_some() { product(&g, Some((&u, bits)), x, norm, None, None) } else { super::linear::swiglu_param(x, &w.gate, &w.up, w.act) };
    let (words, code, out, _) = d.parts();
    let ([gamma, scale, plus], has) = frame(&mid, None, Some(s.reshape([2])), plus);
    Tensor::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_row(
        mid.into_dispatch(),
        words.clone().into_dispatch(),
        words.into_dispatch(),
        gamma.into_dispatch(),
        scale.into_dispatch(),
        plus.into_dispatch(),
        0.0,
        [code, code],
        has & !BIAS | SCALE,
        out,
    ))
}

/// `plus + (act(n · gate) ⊙ (n · up)) · down` over `n = norm(x)`.
#[must_use]
pub fn swiglu([gate, up, down]: [&Param<Tensor<2>>; 3], act: Activation, x: Tensor<2>, norm: Option<&RmsNorm>, plus: Option<Tensor<2>>) -> Tensor<2> {
    if one_f32_row(&x)
        && let device = x.device()
        && all_fit(&[gate, up], &device)
        && fits(down, &device)
        && let (Some(g), Some(u)) = (blocks(gate, &device), blocks(up, &device))
        && g.parts().2 == u.parts().2
        && let Some(bits) = gate_bits(act)
    {
        let mid = if norm.is_some() { product(&g, Some((&u, bits)), x, norm, None, None) } else { super::linear::swiglu_param(x, gate, up, act) };
        return param(down, mid, None, plus);
    }
    let y = super::linear::swiglu_layer(normed(norm, x), [gate, up, down], act);
    added(y, plus)
}

fn normed(norm: Option<&RmsNorm>, x: Tensor<2>) -> Tensor<2> {
    match norm {
        Some(n) => super::kquant_gpu::rms_norm(n, x),
        None => x,
    }
}

fn added(y: Tensor<2>, plus: Option<Tensor<2>>) -> Tensor<2> {
    match plus {
        Some(p) => y + p,
        None => y,
    }
}

fn product(w: &GpuWeight, w2: Option<(&GpuWeight, u32)>, x: Tensor<2>, norm: Option<&RmsNorm>, bias: Option<Tensor<1>>, plus: Option<Tensor<2>>) -> Tensor<2> {
    let (words, code, out, inp) = w.parts();
    let (gamma, eps) = gamma_of(norm, inp).unzip();
    let ([gamma, bias, plus], has) = frame(&x, gamma, bias, plus);
    let (words2, code2) = w2.map_or_else(|| (words.clone(), code), |(w, _)| (w.parts().0, w.parts().1));
    let has = has | w2.map_or(0, |w| w.1);
    Tensor::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_row(
        x.into_dispatch(),
        words.into_dispatch(),
        words2.into_dispatch(),
        gamma.into_dispatch(),
        bias.into_dispatch(),
        plus.into_dispatch(),
        eps.unwrap_or(0.0),
        [code, code2],
        has,
        out,
    ))
}

/// `norm(x) · w + bias` for the three weights of an attention over one
/// decode row; `None` where a product cannot take the norm.
#[must_use]
pub fn linear3(lins: [&Linear; 3], x: &Tensor<2>, norm: &RmsNorm) -> Option<[Tensor<2>; 3]> {
    let device = x.device();
    if !one_f32_row(x) || !all_fit(&lins.map(|l| &l.weight), &device) {
        return None;
    }
    let [a, b, c] = lins.map(|l| blocks(&l.weight, &device).map(|w| w.parts()));
    let (a, b, c) = (a?, b?, c?);
    let (gamma, eps) = gamma_of(Some(norm), a.3)?;
    let has = lins.iter().enumerate().map(|(i, l)| u32::from(l.bias.is_some()) << i).sum();
    // A missing bias is never read: `gamma` stands in for it.
    let [ba, bb, bc] = lins.map(|l| l.bias.as_ref().map_or_else(|| gamma.clone(), |b| b.val().cast(FloatDType::F32)));
    let (q, k, v) = <burn::backend::Dispatch as FramedGpuOps>::framed_heads(
        x.clone().into_dispatch(),
        a.0.into_dispatch(),
        b.0.into_dispatch(),
        c.0.into_dispatch(),
        gamma.into_dispatch(),
        ba.into_dispatch(),
        bb.into_dispatch(),
        bc.into_dispatch(),
        eps,
        [a.1, b.1, c.1],
        has,
        [a.2, b.2, c.2],
    );
    Some([Tensor::from_dispatch(q), Tensor::from_dispatch(k), Tensor::from_dispatch(v)])
}

/// What `choice` says of `norm(x)`, `[1, 2k]`.
fn chosen(choice: super::Choice<'_>, x: &Tensor<2>, norm: Option<&RmsNorm>) -> Tensor<2> {
    let (router, k, shares, score, bias) = match choice {
        super::Choice::Made(route) => return route.clone(),
        super::Choice::Router { router, k, shares, score, bias } => (router, k, shares, score, bias),
    };
    let w = router.weight.val();
    // The framed route kernel scores by softmax without a bias; any other
    // gate is the shared routing kernel's, still on the card.
    let whole = score == super::Score::Softmax && bias.is_none() && super::kquant::site(&router.weight.id).is_none() && router.bias.is_none() && w.dtype() == DType::F32 && w.device() == x.device();
    if !whole {
        return super::kquant_gpu::moe_route(linear(router, x.clone(), norm, None), k, shares, score, bias);
    }
    let (gamma, eps) = gamma_of(norm, x.dims()[1]).unzip();
    let ([gamma, ..], has) = frame(x, gamma, None, None);
    Tensor::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_route(
        x.clone().into_dispatch(),
        w.into_dispatch(),
        gamma.into_dispatch(),
        eps.unwrap_or(0.0),
        has,
        k,
        shares.code(),
    ))
}

/// Units end to end: gate (where the experts have one), up and down.
pub type Units = (Option<GpuWeight>, GpuWeight, GpuWeight);

/// `plus + Σ weight · expert(n)` for a decode row `x [1, in]`, `n = norm(x)`,
/// over experts that lie end to end: every unit of `first`, those of an
/// expert by the weight `choice` gives it (its lanes' owners beside it;
/// `None`: one each), and every unit of `beside` as it is. `bias`: each
/// run's unit bias `[1, units]`, added before the activation where a run
/// has no gate. Two launches, the units and their sum, behind the choice's
/// own.
///
/// # Panics
/// No kernel here has `act` for these runs ([`units_fit`]), or more than
/// one row.
#[must_use]
pub fn units(first: Units, choice: Option<(super::Choice<'_>, &Tensor<2, burn::tensor::Int>)>, beside: Option<Units>, bias: [Option<Tensor<2>>; 2], act: Activation, x: Tensor<2>, around: Around<'_>) -> Tensor<2> {
    assert!(x.dims()[0] == 1, "one decode row");
    let x = x.cast(FloatDType::F32);
    let bits = units_bits(act, first.0.is_some()).expect("units with a kernel");
    // A gateless run's gate place holds its up again, unread.
    let parts = |run: &Units| {
        let (u, d) = (run.1.parts(), run.2.parts());
        [run.0.as_ref().map_or_else(|| u.clone(), GpuWeight::parts), u, d]
    };
    let ([g, u, d], b) = (parts(&first), beside.as_ref().map(parts));
    let [g2, u2, d2] = b.clone().unwrap_or_else(|| [g.clone(), u.clone(), d.clone()]);
    let outs = [u.2, if b.is_some() { u2.2 } else { 0 }];
    let k = choice.as_ref().map_or(0, |c| c.0.k());
    let owners = choice.as_ref().map(|c| c.1.clone());
    let route = choice.map(|(c, _)| chosen(c, &x, around.norm));
    let (gamma, eps) = gamma_of(around.norm, x.dims()[1]).unzip();
    let ([gamma, ..], has) = frame(&x, gamma, None, None);
    let two = u32::from(b.is_some()) * TWO;
    let gateless = u32::from(first.0.is_none()) * GATELESS | u32::from(beside.is_some_and(|run| run.0.is_none())) * GATELESS2;
    let biased = u32::from(bias[0].is_some()) * BIAS | u32::from(bias[1].is_some()) * BIAS2;
    let [bias, bias2] = bias.map(|b| b.map_or_else(|| x.clone(), |b| b.cast(FloatDType::F32)));
    let mid = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_units(
        x.clone().into_dispatch(),
        gamma.into_dispatch(),
        route.unwrap_or_else(|| x.clone()).into_dispatch(),
        bias.into_dispatch(),
        bias2.into_dispatch(),
        g.0.clone().into_dispatch(),
        u.0.into_dispatch(),
        g2.0.into_dispatch(),
        u2.0.into_dispatch(),
        owners.unwrap_or(g.0).into_dispatch(),
        eps.unwrap_or(0.0),
        [g.1, u.1, g2.1, u2.1],
        has | bits | two | gateless | biased | u32::from(k > 0) * OWNED,
        outs,
        k,
    ));
    // No stand-in here: flattening one would copy it.
    let has = u32::from(around.plus.is_some()) * PLUS;
    let plus = around.plus.map_or_else(|| mid.clone(), |p| p.cast(FloatDType::F32));
    Tensor::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_sums(
        mid.into_dispatch(),
        plus.into_dispatch(),
        d.0.into_dispatch(),
        d2.0.into_dispatch(),
        [d.1, d2.1],
        has | two,
        d.2,
        outs[0],
    ))
}

/// A routed layer's experts on one card for a decode row `x [1, in]`:
/// `plus + Σ weight · expert(n)`, `act` on the experts' gates, over the ones
/// `choice` names for `n = norm(x)` ([`super::kquant_gpu::moe_route`],
/// [`super::kquant_gpu::moe_swiglu`]). `banks`: gate, up and down of every
/// expert. `None` where the shapes do not fit or no kernel has `act`.
#[must_use]
pub fn experts(choice: super::Choice<'_>, banks: [&GpuBank; 3], act: Activation, x: Tensor<2>, around: Around<'_>) -> Option<Tensor<2>> {
    let [g, u, d] = banks.map(GpuBank::parts);
    let inp = x.dims()[1];
    if !one_f32_row(&x) || (g.2, g.3) != (u.2, u.3) || d.3 != g.2 || g.3 != inp {
        return None;
    }
    let (bits, k) = (gate_bits(act)?, choice.k());
    let (gamma, eps) = gamma_of(around.norm, inp).unzip();
    let eps = eps.unwrap_or(0.0);
    let ([gamma, ..], has) = frame(&x, gamma, None, None);
    let route = chosen(choice, &x, around.norm);
    let acts = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_experts(
        x.clone().into_dispatch(),
        g.0.into_dispatch(),
        u.0.into_dispatch(),
        route.clone().into_dispatch(),
        gamma.into_dispatch(),
        eps,
        [g.1, u.1],
        has | bits,
        g.2,
        k,
    ));
    let ([_, _, plus], has) = frame(&x, None, None, around.plus);
    Some(Tensor::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_experts(
        acts.into_dispatch(),
        d.0.clone().into_dispatch(),
        d.0.into_dispatch(),
        route.into_dispatch(),
        plus.into_dispatch(),
        0.0,
        [d.1, d.1],
        has,
        d.2,
        k,
    )))
}

/// Can [`conv`] run `in_proj` and the step over `window` in one launch?
#[must_use]
pub fn conv_fits(in_proj: &Linear, window: &Tensor<3>) -> bool {
    super::step_gpu::conv_supported(&window.device(), window.dtype()) && conv_fits_weight(in_proj, &window.device())
}

/// [`conv_fits`] short of the window.
#[must_use]
pub fn conv_fits_weight(in_proj: &Linear, device: &Device) -> bool {
    in_proj.bias.is_none() && fits(&in_proj.weight, device)
}

/// One step of a gated short convolution for a decode row `x [1, d]`, from
/// the norm before it to its gated sum: [`super::step_gpu::conv_step`] of
/// `norm(x) · in_proj` (see [`conv_fits`]).
#[must_use]
pub fn conv(in_proj: &Linear, x: Tensor<2>, norm: Option<&RmsNorm>, window: Tensor<3>, taps: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
    let (words, code, _, inp) = blocks(&in_proj.weight, &x.device()).expect("conv_fits").parts();
    let (gamma, eps) = gamma_of(norm, inp).unzip();
    let ([gamma, ..], has) = frame(&x, gamma, None, None);
    let (y, w) = <burn::backend::Dispatch as FramedGpuOps>::framed_conv(
        x.into_dispatch(),
        words.into_dispatch(),
        gamma.into_dispatch(),
        window.into_dispatch(),
        taps.into_dispatch(),
        eps.unwrap_or(0.0),
        code,
        has,
    );
    (Tensor::from_dispatch(y), Tensor::from_dispatch(w))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The framed products (see the module docs). `x [1, in]` f32, weights the
/// words of a [`GpuWeight`], `gamma [in]`; `has`: [`NORM`] and the others.
pub trait FramedGpuOps: Backend {
    /// See [`linear`] and [`swiglu`]: `[1, n_out]`.
    #[allow(clippy::too_many_arguments)]
    fn framed_row(
        x: FloatTensor<Self>,
        w: IntTensor<Self>,
        w2: IntTensor<Self>,
        gamma: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        plus: FloatTensor<Self>,
        eps: f32,
        codes: [u32; 2],
        has: u32,
        n_out: usize,
    ) -> FloatTensor<Self>;
    /// See [`linear3`]; bit `i` of `has`: weight `i` has a bias.
    #[allow(clippy::too_many_arguments)]
    fn framed_heads(
        x: FloatTensor<Self>,
        a: IntTensor<Self>,
        b: IntTensor<Self>,
        c: IntTensor<Self>,
        gamma: FloatTensor<Self>,
        ba: FloatTensor<Self>,
        bb: FloatTensor<Self>,
        bc: FloatTensor<Self>,
        eps: f32,
        codes: [u32; 3],
        has: u32,
        outs: [usize; 3],
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
    /// The router's choice for one row, `[1, 2k]`: weights, then ids. `w
    /// [in, experts]` f32. With [`SIGMOID`], `k` and `experts` 1: the weight
    /// is the product's sigmoid.
    #[allow(clippy::too_many_arguments)]
    fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, shares: u32) -> FloatTensor<Self>;
    /// One product of the `k` experts in `route` over their stacked weights:
    /// with [`PAIR`] the gates of `x [1, in]` as `[k, n_out]` (`beside`:
    /// `gamma`), else their weighted sum over `x [k, in]` as `[1, n_out]`
    /// (`beside`: the residual).
    #[allow(clippy::too_many_arguments)]
    fn framed_experts(
        x: FloatTensor<Self>,
        w: IntTensor<Self>,
        w2: IntTensor<Self>,
        route: FloatTensor<Self>,
        beside: FloatTensor<Self>,
        eps: f32,
        codes: [u32; 2],
        has: u32,
        n_out: usize,
        k: usize,
    ) -> FloatTensor<Self>;
    /// The gated units of [`units`], `[1, outs[0] + outs[1]]`: `g` and `u`
    /// over `outs[0]` rows, with [`TWO`] `g2` and `u2` behind them; with
    /// [`OWNED`] the first weighed by `route [1, 2k]`, `owner` u32 saying
    /// whose each 32 of them are.
    #[allow(clippy::too_many_arguments)]
    fn framed_units(
        x: FloatTensor<Self>,
        gamma: FloatTensor<Self>,
        route: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        bias2: FloatTensor<Self>,
        g: IntTensor<Self>,
        u: IntTensor<Self>,
        g2: IntTensor<Self>,
        u2: IntTensor<Self>,
        owner: IntTensor<Self>,
        eps: f32,
        codes: [u32; 4],
        has: u32,
        outs: [usize; 2],
        k: usize,
    ) -> FloatTensor<Self>;
    /// Their sum, `[1, n_out]`: the first `split` of `x` through `d`, with
    /// [`TWO`] the rest through `d2`.
    #[allow(clippy::too_many_arguments)]
    fn framed_sums(x: FloatTensor<Self>, plus: FloatTensor<Self>, d: IntTensor<Self>, d2: IntTensor<Self>, codes: [u32; 2], has: u32, n_out: usize, split: usize) -> FloatTensor<Self>;
    /// See [`conv`].
    #[allow(clippy::too_many_arguments)]
    fn framed_conv(
        x: FloatTensor<Self>,
        w: IntTensor<Self>,
        gamma: FloatTensor<Self>,
        window: FloatTensor<Self>,
        taps: FloatTensor<Self>,
        eps: f32,
        code: u32,
        has: u32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::{BIAS, BIAS2, EXACT, FramedGpuOps, GATELESS, GATELESS2, NORM, OWNED, PAIR, PLUS, SCALE, SIGMOID, TANH, TWO};
    use crate::nn::GELU_TANH;
    use crate::nn::kquant_gpu::{KQuantGpuOps, block_values, block_words, cube_impl::flat};
    use crate::nn::launch::{self, Cold, Like};
    use crate::nn::step_gpu::cube_impl::{launch_conv_step, owned};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, ops::numeric::empty_device, tensor::CubeTensor};
    use crate::nn::kquant_gpu::cube_impl::into_contiguous;
    use cubecl::prelude::*;

    #[cfg(test)]
    mod bench;

    /// What a product does with `gamma`: nothing, scale `x` by it and sum the
    /// squares, or scale alone (a second product over the same `x`).
    const PLAIN: u32 = 0;
    const SQUARES: u32 = 1;
    const SCALED: u32 = 2;

    /// Words [`fetch`] reads for a lane and block.
    const RAW: usize = 6;

    /// The words of the block at `blk` that lane `t` of its group needs:
    /// `d`, `dmin`, scales, minimums, codes, their high bits (what a kind
    /// does not have stays out).
    #[cube]
    fn fetch(w: &Tensor<u32>, blk: usize, t: usize, raw: &mut Array<u32>, at: usize, #[comptime] code: u32) {
        raw[at] = w[blk];
        if comptime!(code == 0 || code == 1) {
            let s = t / 16;
            raw[at + 1] = w[blk + 1];
            raw[at + 2] = w[blk + 2 + s];
            raw[at + 3] = w[blk + 4 + s];
            if comptime!(code == 0) {
                raw[at + 4] = w[blk + 6 + t];
            } else {
                raw[at + 4] = w[blk + 14 + t];
                raw[at + 5] = w[blk + 6 + t % 8];
            }
        } else if comptime!(code == 2) {
            let n = t / 16;
            raw[at + 2] = w[blk + 1 + 2 * n];
            raw[at + 3] = w[blk + 2 + 2 * n];
            raw[at + 4] = w[blk + 21 + t];
            raw[at + 5] = w[blk + 5 + n * 8 + t % 8];
        } else if comptime!(code >= 7) {
            // Stored floats, 32 to a block: a lane's four values, f32 a word
            // each, f16 and bf16 two to a word.
            if comptime!(code == 9) {
                #[unroll]
                for i in 0..4usize {
                    raw[at + i] = w[blk + 4 * t + i];
                }
            } else {
                raw[at] = w[blk + 2 * t];
                raw[at + 1] = w[blk + 2 * t + 1];
            }
        } else {
            raw[at + 4] = flat(w, blk, t, code);
        }
    }

    /// Where a lane's two runs of 4 values start in a block (of 32: one).
    #[cube]
    fn starts(t: usize, #[comptime] code: u32) -> (usize, usize) {
        let mut a = 4 * t;
        let mut b = 0usize;
        if comptime!(code == 0 || code == 1) {
            a = 64 * (t / 8) + 4 * (t % 8);
            b = a + 32;
        } else if comptime!(code == 2) {
            a = 128 * (t / 16) + 4 * (t % 16);
            b = a + 64;
        }
        (a, b)
    }

    /// Whether two kinds hold the same values in the same lanes.
    const fn alike(a: u32, b: u32) -> bool {
        a == b || (a < 2 && b < 2) || (a >= 3 && b >= 3)
    }

    /// Bits `from..` of `q` moved to `to..`.
    #[cube]
    fn shifted(q: u32, #[comptime] from: u32, #[comptime] to: u32) -> u32 {
        if comptime!(to >= from) { q << comptime!(to.saturating_sub(from)) } else { q >> comptime!(from.saturating_sub(to)) }
    }

    /// The bits of `1.0`: with a code of `b` bits right below the exponent it
    /// is `1 + code / 2^b`. Two integer operations and no conversion, which a
    /// card does at a quarter of the rate of the rest.
    const ONE: u32 = 0x3F80_0000;

    /// `Σ values · xs` over a lane's part of one block, the values as
    /// [`fetch`] left them, `xs` its runs from `x_at` on.
    ///
    /// With `f = 1 + code / 2^b`, `Σ (s · code - m) x` is
    /// `2^b s Σ f x - (2^b s + m) Σ x`: scale and minimum are applied to the
    /// run's sums, not to each value.
    #[cube]
    fn share(raw: &Array<u32>, at: usize, t: usize, xs: &Array<f32>, x_at: usize, #[comptime] code: u32) -> f32 {
        let mut acc = 0.0f32;
        if comptime!(code >= 7) {
            // Stored floats: the values themselves, widened exact.
            #[unroll]
            for i in 0..4usize {
                let mut v = 0.0f32;
                if comptime!(code == 9) {
                    v = f32::reinterpret(raw[at + i]);
                } else {
                    let bits = (raw[at + i / 2] >> comptime!((16 * (i % 2)) as u32)) & 0xFFFF;
                    if comptime!(code == 8) {
                        v = f32::reinterpret(bits << 16);
                    } else {
                        v = f32::cast_from(half::f16::reinterpret(u16::cast_from(bits)));
                    }
                }
                acc += v * xs[x_at + i];
            }
        } else {
        let d = f32::reinterpret(raw[at]);
        let q = raw[at + 4];
        let runs = comptime!(if code >= 3 { 1usize } else { 2usize });
        // Per run: what `Σ f x` and `Σ x` count.
        let mut by = Array::<f32>::new(2usize);
        let mut less = Array::<f32>::new(2usize);
        let mut high = 0u32;
        if comptime!(code == 0 || code == 1) {
            let dmin = f32::reinterpret(raw[at + 1]);
            let j = u32::cast_from(t / 8);
            let sh = (j & 1) * 16;
            let (sc, mn) = (raw[at + 2] >> sh, raw[at + 3] >> sh);
            let levels = comptime!(if code == 0 { 16.0f32 } else { 32.0f32 });
            #[unroll]
            for r in 0..2u32 {
                let s = d * levels * f32::cast_from((sc >> comptime!(8 * r)) & 0xFF);
                let i = comptime!(r as usize);
                by[i] = s;
                less[i] = s + dmin * f32::cast_from((mn >> comptime!(8 * r)) & 0xFF);
            }
            if comptime!(code == 1) {
                high = raw[at + 5] >> (2 * j);
            }
        } else if comptime!(code == 2) {
            // Its scales are i8: moved to the top, the sign comes along.
            let u = u32::cast_from(t % 16);
            let sh = ((u % 8) / 4 + 2 * (u / 8)) * 8;
            #[unroll]
            for r in 0..2usize {
                let sc = i32::reinterpret((raw[at + 2 + r] >> sh) << 24);
                let s = d * comptime!(64.0f32 / 16_777_216.0f32) * f32::cast_from(sc);
                by[r] = s;
                less[r] = 1.5f32 * s;
            }
            high = raw[at + 5] >> (2 * (u / 8));
        } else {
            // Whole numbers from `-levels / 2` on.
            let levels = comptime!(if code == 3 || code == 6 { 256.0f32 } else if code == 4 { 16.0f32 } else { 32.0f32 });
            by[0usize] = d * levels;
            less[0usize] = d * comptime!(if code == 3 || code == 6 { 384.0f32 } else if code == 4 { 24.0f32 } else { 48.0f32 });
        }
        #[unroll]
        for r in 0..runs {
            let mut fx = 0.0f32;
            let mut sx = 0.0f32;
            #[unroll]
            for i in 0..4usize {
                let mut bits = 0u32;
                if comptime!(code == 0) {
                    bits = (shifted(q, comptime!((8 * i + 4 * r) as u32), 19u32) & 0x0078_0000) | ONE;
                } else if comptime!(code == 1) {
                    bits = (shifted(q, comptime!((8 * i + 4 * r) as u32), 18u32) & 0x003C_0000) | ONE;
                    bits |= shifted(high, comptime!((8 * i + r) as u32), 22u32) & 0x0040_0000;
                } else if comptime!(code == 2) {
                    bits = (shifted(q, comptime!((8 * i + 4 * r) as u32), 17u32) & 0x001E_0000) | ONE;
                    bits |= shifted(high, comptime!((8 * i + 4 * r) as u32), 21u32) & 0x0060_0000;
                } else if comptime!(code == 4) {
                    // `v + 8` in 4 bits.
                    bits = (shifted(q ^ 0x0808_0808, comptime!((8 * i) as u32), 19u32) & 0x0078_0000) | ONE;
                } else if comptime!(code == 5) {
                    // `v + 16` in 5 bits.
                    bits = (shifted(q ^ 0x1010_1010, comptime!((8 * i) as u32), 18u32) & 0x007C_0000) | ONE;
                } else {
                    // `v + 128` in 8 bits.
                    bits = (shifted(q ^ 0x8080_8080, comptime!((8 * i) as u32), 15u32) & 0x007F_8000) | ONE;
                }
                let v = xs[x_at + 4 * r + i];
                fx += f32::reinterpret(bits) * v;
                sx += v;
            }
            acc += by[r] * fx - less[r] * sx;
        }
        }
        acc
    }

    /// The values of `x` (times `gamma`) a lane needs for blocks from `b` on.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn load_x<N: Size>(
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        xrow: usize,
        at: usize,
        xs: &mut Array<f32>,
        gs: &mut Array<f32>,
        to: usize,
        #[comptime] norm: u32,
    ) {
        let vs = N::value();
        if comptime!(vs == 4) {
            let xv = x[(xrow + at) / 4];
            #[unroll]
            for i in 0..4usize {
                xs[to + i] = xv.extract(i);
            }
            if comptime!(norm != PLAIN) {
                let gv = gamma[at / 4];
                #[unroll]
                for i in 0..4usize {
                    gs[to + i] = gv.extract(i);
                }
            }
        } else {
            #[unroll]
            for i in 0..4usize {
                xs[to + i] = x[xrow + at + i].extract(0usize);
                if comptime!(norm != PLAIN) {
                    gs[to + i] = gamma[at + i].extract(0usize);
                }
            }
        }
    }

    /// Adds to `acc` this lane's share of `x · w[row]` over `un` steps of
    /// blocks from `b` on, and to `acc[1]` that of `w2` (`two`), every load
    /// of them (weights, `x`, `gamma`) before the first multiply. `N`: floats
    /// per load of `x` and `gamma`; every run of 4 values starts at a
    /// multiple of 4. `tail`: some of the blocks lie past the row's `nb` and
    /// count nothing; the row's last is read there.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn blocks<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        rows_w: (usize, usize),
        xrow: usize,
        b: usize,
        nb: usize,
        times: f32,
        acc: &mut Array<f32>,
        sq: &mut Array<f32>,
        #[comptime] codes: [u32; 2],
        #[comptime] two: bool,
        #[comptime] un: u32,
        #[comptime] norm: u32,
        #[comptime] tail: bool,
    ) {
        let bv = comptime!(block_values(codes[0]));
        let nv = comptime!(if codes[0] >= 3 { 4usize } else { 8usize });
        let lpb = comptime!(if codes[0] >= 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if codes[0] >= 3 { 8usize } else { 32usize });
        let t = usize::cast_from(UNIT_POS_X) % lpb;
        let steps = comptime!(un as usize);
        // A second kind with its values elsewhere reads `x` for itself.
        let sets = comptime!(if two && !alike(codes[0], codes[1]) { 2usize } else { 1usize });
        let all = comptime!(un as usize * if codes[0] >= 3 { 4usize } else { 8usize });
        let mut raw = Array::<u32>::new(comptime!(2 * un as usize * RAW));
        let mut xs = Array::<f32>::new(comptime!(sets * all));
        let mut gs = Array::<f32>::new(comptime!(sets * all));
        let mut counts = Array::<f32>::new(steps);
        #[unroll]
        for u in 0..steps {
            let mut bb = b + u * bps;
            counts[u] = times;
            if comptime!(tail) {
                counts[u] = select(bb < nb, times, 0.0f32);
                bb = usize::min(bb, nb - 1);
            }
            fetch(w, rows_w.0 + bb * comptime!(block_words(codes[0])), t, &mut raw, comptime!(u * RAW), comptime!(codes[0]));
            if comptime!(two) {
                fetch(w2, rows_w.1 + bb * comptime!(block_words(codes[1])), t, &mut raw, comptime!((un as usize + u) * RAW), comptime!(codes[1]));
            }
            #[unroll]
            for s in 0..sets {
                let (p0, p1) = starts(t, comptime!(codes[s]));
                load_x::<N>(x, gamma, xrow, bb * bv + p0, &mut xs, &mut gs, comptime!(s * all + u * nv), norm);
                if comptime!(nv == 8) {
                    load_x::<N>(x, gamma, xrow, bb * bv + p1, &mut xs, &mut gs, comptime!(s * all + u * nv + 4), norm);
                }
            }
        }
        #[unroll]
        for u in 0..steps {
            #[unroll]
            for i in 0..comptime!(sets * nv) {
                let at = comptime!(i / nv * all + u * nv + i % nv);
                if comptime!(norm == SQUARES && i < nv) {
                    // A block past the row's end is not part of `x`.
                    let mut v = xs[at];
                    if comptime!(tail) {
                        v = select(counts[u] == 0.0f32, 0.0f32, v);
                    }
                    sq[0] += v * v;
                }
                if comptime!(norm != PLAIN) {
                    xs[at] *= gs[at];
                }
            }
            acc[0] += counts[u] * share(&raw, comptime!(u * RAW), t, &xs, comptime!(u * nv), comptime!(codes[0]));
            if comptime!(two) {
                acc[1] += counts[u] * share(&raw, comptime!((un as usize + u) * RAW), t, &xs, comptime!((sets - 1) * all + u * nv), comptime!(codes[1]));
            }
        }
    }

    /// Adds `times · x · w[row]` for the row of `x` at `xrow` to `acc[0]`,
    /// and with `two` that of `w2[row]` to `acc[1]`: each lane its share, the
    /// caller sums the plane. `inp` values of `x`, `pitch` words from one row
    /// of the weights to the next.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn dots<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        row: usize,
        xrow: usize,
        inp: u32,
        pitch: (u32, u32),
        times: f32,
        acc: &mut Array<f32>,
        sq: &mut Array<f32>,
        #[comptime] codes: [u32; 2],
        #[comptime] two: bool,
        #[comptime] unroll: u32,
        #[comptime] norm: u32,
    ) {
        let lpb = comptime!(if codes[0] >= 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if codes[0] >= 3 { 8usize } else { 32usize });
        let un = comptime!(unroll as usize);
        let nb = usize::cast_from(inp) / comptime!(block_values(codes[0]));
        let rows_w = (row * usize::cast_from(pitch.0), row * usize::cast_from(pitch.1));
        let mut b = usize::cast_from(UNIT_POS_X) / lpb;
        while b + (un - 1) * bps < nb {
            blocks::<N>(w, w2, x, gamma, rows_w, xrow, b, nb, times, acc, sq, codes, two, unroll, norm, false);
            b += un * bps;
        }
        // What is left in one more step: block by block each would wait for
        // the card's memory in turn.
        if comptime!(unroll > 1) {
            if b < nb {
                blocks::<N>(w, w2, x, gamma, rows_w, xrow, b, nb, times, acc, sq, codes, two, unroll, norm, true);
            }
        }
    }

    /// `x · w[row]` in every lane of the plane that sums it ([`dots`]).
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn dot<N: Size>(
        w: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        row: usize,
        xrow: usize,
        inp: u32,
        pitch: u32,
        sq: &mut Array<f32>,
        #[comptime] code: u32,
        #[comptime] unroll: u32,
        #[comptime] norm: u32,
    ) -> f32 {
        let mut acc = Array::<f32>::new(1usize);
        acc[0] = 0.0f32;
        dots::<N>(w, w, x, gamma, row, xrow, inp, (pitch, pitch), 1.0f32, &mut acc, sq, comptime!([code, code]), false, unroll, norm);
        plane_sum(acc[0])
    }

    /// The lanes' shares of `x · w[row]`, and with `two` of `x · w2[row]`:
    /// in one loop, so that `x` is read and scaled once, where their blocks
    /// are equally long.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn pair<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        row: usize,
        inp: u32,
        pitch: (u32, u32),
        acc: &mut Array<f32>,
        sq: &mut Array<f32>,
        #[comptime] codes: [u32; 2],
        #[comptime] two: bool,
        #[comptime] unroll: u32,
        #[comptime] norm: u32,
    ) {
        if comptime!(!two || (codes[0] >= 3) == (codes[1] >= 3)) {
            dots::<N>(w, w2, x, gamma, row, 0usize, inp, pitch, 1.0f32, acc, sq, codes, two, unroll, norm);
        } else {
            let mut other = Array::<f32>::new(1usize);
            other[0] = 0.0f32;
            dots::<N>(w, w, x, gamma, row, 0usize, inp, pitch, 1.0f32, acc, sq, comptime!([codes[0], codes[0]]), false, unroll, norm);
            dots::<N>(w2, w2, x, gamma, row, 0usize, inp, (pitch.1, pitch.1), 1.0f32, &mut other, sq, comptime!([codes[1], codes[1]]), false, unroll, comptime!(if norm == PLAIN { PLAIN } else { SCALED }));
            acc[1] += other[0];
        }
    }

    /// The gate's activation; without a gate it stands alone, exact GELU
    /// included (erf by Abramowitz and Stegun 7.1.26, good to 1.5e-7).
    #[cube]
    fn act(y: f32, #[comptime] has: u32) -> f32 {
        let mut a = 0.0f32;
        if comptime!(has & EXACT != 0) {
            let z = y * core::f32::consts::FRAC_1_SQRT_2;
            let t = 1.0f32 / (1.0f32 + 0.327_591_1f32 * f32::abs(z));
            let p = t * (0.254_829_6f32 + t * (-0.284_496_7f32 + t * (1.421_413_7f32 + t * (-1.453_152_0f32 + t * 1.061_405_4f32))));
            let e = 1.0f32 - p * f32::exp(-z * z);
            a = 0.5f32 * y * (1.0f32 + select(z < 0.0f32, -e, e));
        } else if comptime!(has & TANH != 0) {
            a = 0.5f32 * y * (1.0f32 + f32::tanh((y + y * y * y * 0.044_715f32) * GELU_TANH));
        } else {
            a = y / (1.0f32 + f32::exp(-y));
        }
        a
    }

    /// What a sum over the scaled `x` is divided by, from the lanes' squares.
    #[cube]
    fn rms(sq: &Array<f32>, d: u32, eps: f32) -> f32 {
        f32::sqrt(plane_sum(sq[0]) / f32::cast_from(d) + eps)
    }

    /// One plane per row of the output.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn row_kernel<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        bias: &Tensor<f32>,
        plus: &Tensor<f32>,
        out: &mut Tensor<f32>,
        eps: f32,
        n: u32,
        inp: u32,
        pitch: u32,
        pitch2: u32,
        #[comptime] codes: [u32; 2],
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        if row < usize::cast_from(n) {
            let mut sq = Array::<f32>::new(1usize);
            sq[0] = 0.0f32;
            let mut acc = Array::<f32>::new(2usize);
            acc[0] = 0.0f32;
            acc[1] = 0.0f32;
            let norm = comptime!(if has & NORM != 0 { SQUARES } else { PLAIN });
            pair::<N>(w, w2, x, gamma, row, inp, (pitch, pitch2), &mut acc, &mut sq, codes, comptime!(has & PAIR != 0), unroll, norm);
            let mut y = plane_sum(acc[0]);
            let mut by = 1.0f32;
            if comptime!(has & NORM != 0) {
                by = rms(&sq, inp, eps);
                y /= by;
            }
            if comptime!(has & PAIR != 0) {
                y = act(y, has) * (plane_sum(acc[1]) / by);
            }
            if comptime!(has & SCALE != 0) {
                y *= bias[0];
            }
            if comptime!(has & BIAS != 0) {
                y += bias[row];
            }
            if comptime!(has & PLUS != 0) {
                y += plus[row];
            }
            if UNIT_POS_X == 0 {
                out[row] = y;
            }
        }
    }

    /// One plane per gated unit: rows `0..na` are the first run's, the rest
    /// the second's.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn units_kernel<N: Size>(
        g: &Tensor<u32>,
        u: &Tensor<u32>,
        g2: &Tensor<u32>,
        u2: &Tensor<u32>,
        owner: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        route: &Tensor<f32>,
        bias: &Tensor<f32>,
        bias2: &Tensor<f32>,
        out: &mut Tensor<f32>,
        eps: f32,
        na: u32,
        n: u32,
        inp: u32,
        k: u32,
        pg: u32,
        pu: u32,
        pg2: u32,
        pu2: u32,
        #[comptime] codes: [u32; 4],
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let na = usize::cast_from(na);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        if row < usize::cast_from(n) {
            let norm = comptime!(if has & NORM != 0 { SQUARES } else { PLAIN });
            let mut sq = Array::<f32>::new(1usize);
            sq[0] = 0.0f32;
            let mut acc = Array::<f32>::new(2usize);
            acc[0] = 0.0f32;
            acc[1] = 0.0f32;
            let mut weight = 1.0f32;
            if comptime!(has & OWNED != 0) {
                if row < na {
                    let who = f32::cast_from(owner[row / 32]);
                    let k = usize::cast_from(k);
                    weight = 0.0f32;
                    for j in 0..k {
                        if route[k + j] == who {
                            weight += route[j];
                        }
                    }
                }
            }
            // The units of an expert that is off are not read. Without a
            // gate only `up` runs, into `acc[0]`.
            if weight != 0.0f32 {
                if comptime!(has & TWO != 0) {
                    if row < na {
                        if comptime!(has & GATELESS != 0) {
                            pair::<N>(u, u, x, gamma, row, inp, (pu, pu), &mut acc, &mut sq, comptime!([codes[1], codes[1]]), false, unroll, norm);
                        } else {
                            pair::<N>(g, u, x, gamma, row, inp, (pg, pu), &mut acc, &mut sq, comptime!([codes[0], codes[1]]), true, unroll, norm);
                        }
                    } else if comptime!(has & GATELESS2 != 0) {
                        pair::<N>(u2, u2, x, gamma, row - na, inp, (pu2, pu2), &mut acc, &mut sq, comptime!([codes[3], codes[3]]), false, unroll, norm);
                    } else {
                        pair::<N>(g2, u2, x, gamma, row - na, inp, (pg2, pu2), &mut acc, &mut sq, comptime!([codes[2], codes[3]]), true, unroll, norm);
                    }
                } else if comptime!(has & GATELESS != 0) {
                    pair::<N>(u, u, x, gamma, row, inp, (pu, pu), &mut acc, &mut sq, comptime!([codes[1], codes[1]]), false, unroll, norm);
                } else {
                    pair::<N>(g, u, x, gamma, row, inp, (pg, pu), &mut acc, &mut sq, comptime!([codes[0], codes[1]]), true, unroll, norm);
                }
            }
            let mut y = plane_sum(acc[0]);
            let mut up = plane_sum(acc[1]);
            if comptime!(has & NORM != 0) {
                let by = rms(&sq, inp, eps);
                y /= by;
                up /= by;
            }
            if UNIT_POS_X == 0 {
                let mut answer = 0.0f32;
                if weight != 0.0f32 {
                    if comptime!(has & GATELESS != 0) && row < na {
                        if comptime!(has & BIAS != 0) {
                            y += bias[row];
                        }
                        answer = act(y, has) * weight;
                    } else if comptime!(has & GATELESS2 != 0) && row >= na {
                        if comptime!(has & BIAS2 != 0) {
                            y += bias2[row - na];
                        }
                        answer = act(y, has) * weight;
                    } else {
                        answer = act(y, has) * up * weight;
                    }
                }
                out[row] = answer;
            }
        }
    }

    /// One plane per output: its row of `d` over the first `na` units, that
    /// of `d2` over the `nb` behind them.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn sums_kernel<N: Size>(
        d: &Tensor<u32>,
        d2: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        plus: &Tensor<f32>,
        out: &mut Tensor<f32>,
        n: u32,
        na: u32,
        nb: u32,
        pd: u32,
        pd2: u32,
        #[comptime] codes: [u32; 2],
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        if row < usize::cast_from(n) {
            let mut sq = Array::<f32>::new(1usize);
            sq[0] = 0.0f32;
            // The lanes keep their shares of both runs: one sum a plane.
            let mut acc = Array::<f32>::new(1usize);
            acc[0] = 0.0f32;
            dots::<N>(d, d, x, x, row, 0usize, na, (pd, pd), 1.0f32, &mut acc, &mut sq, comptime!([codes[0], codes[0]]), false, unroll, PLAIN);
            if comptime!(has & TWO != 0) {
                dots::<N>(d2, d2, x, x, row, usize::cast_from(na), nb, (pd2, pd2), 1.0f32, &mut acc, &mut sq, comptime!([codes[1], codes[1]]), false, unroll, PLAIN);
            }
            let mut y = plane_sum(acc[0]);
            if comptime!(has & PLUS != 0) {
                y += plus[row];
            }
            if UNIT_POS_X == 0 {
                out[row] = y;
            }
        }
    }

    /// Three products over one normed `x`: rows `0..na` are `a`'s, the next
    /// `b`'s, the rest `c`'s.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn heads_kernel<N: Size>(
        a: &Tensor<u32>,
        b: &Tensor<u32>,
        c: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        ba: &Tensor<f32>,
        bb: &Tensor<f32>,
        bc: &Tensor<f32>,
        oa: &mut Tensor<f32>,
        ob: &mut Tensor<f32>,
        oc: &mut Tensor<f32>,
        eps: f32,
        na: u32,
        nb: u32,
        nc: u32,
        inp: u32,
        pa: u32,
        pb: u32,
        pc: u32,
        #[comptime] codes: [u32; 3],
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let (na, nb, nc) = (usize::cast_from(na), usize::cast_from(nb), usize::cast_from(nc));
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        let mut sq = Array::<f32>::new(1usize);
        sq[0] = 0.0f32;
        if row < na {
            let mut y = dot::<N>(a, x, gamma, row, 0usize, inp, pa, &mut sq, comptime!(codes[0]), unroll, SQUARES) / rms(&sq, inp, eps);
            if comptime!(has & 1 != 0) {
                y += ba[row];
            }
            if UNIT_POS_X == 0 {
                oa[row] = y;
            }
        } else if row < na + nb {
            let row = row - na;
            let mut y = dot::<N>(b, x, gamma, row, 0usize, inp, pb, &mut sq, comptime!(codes[1]), unroll, SQUARES) / rms(&sq, inp, eps);
            if comptime!(has & 2 != 0) {
                y += bb[row];
            }
            if UNIT_POS_X == 0 {
                ob[row] = y;
            }
        } else if row < na + nb + nc {
            let row = row - na - nb;
            let mut y = dot::<N>(c, x, gamma, row, 0usize, inp, pc, &mut sq, comptime!(codes[2]), unroll, SQUARES) / rms(&sq, inp, eps);
            if comptime!(has & 4 != 0) {
                y += bc[row];
            }
            if UNIT_POS_X == 0 {
                oc[row] = y;
            }
        }
    }

    /// `rows` channels per workgroup, three planes each: rows `d`, `d + n`
    /// and `d + 2n` of the products are the channel's input gate, output
    /// gate and value; then one unit per channel does its step.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn conv_kernel<N: Size>(
        w: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        window: &mut Tensor<f32>,
        taps: &Tensor<f32>,
        out: &mut Tensor<f32>,
        eps: f32,
        n: u32,
        inp: u32,
        pitch: u32,
        wide: u32,
        tap: u32,
        #[comptime] past: u32,
        #[comptime] code: u32,
        #[comptime] has: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let r = comptime!(rows as usize);
        let plane = usize::cast_from(UNIT_POS_Y);
        let n = usize::cast_from(n);
        let d = usize::cast_from(CUBE_POS_X) * r + plane % r;
        let mut parts = Shared::<[f32]>::new_slice(comptime!(3 * rows as usize));
        if d < n {
            let mut sq = Array::<f32>::new(1usize);
            sq[0] = 0.0f32;
            let mut y = dot::<N>(w, x, gamma, plane / r * n + d, 0usize, inp, pitch, &mut sq, code, unroll, comptime!(if has & NORM != 0 { SQUARES } else { PLAIN }));
            if comptime!(has & NORM != 0) {
                y /= rms(&sq, inp, eps);
            }
            if UNIT_POS_X == 0 {
                parts[plane] = y;
            }
        }
        sync_cube();
        if UNIT_POS_X == 0 && plane < r && d < n {
            let p_n = comptime!(past as usize);
            let new = parts[plane] * parts[plane + 2 * r];
            let wb = d * usize::cast_from(wide);
            let tb = d * usize::cast_from(tap);
            let mut sum = 0.0f32;
            // `window[j]` is read before `window[j + 1]` replaces it.
            #[unroll]
            for j in 0..p_n {
                let v = window[wb + j];
                sum += v * taps[tb + j];
                if comptime!(j > 0) {
                    window[wb + j - 1] = v;
                }
            }
            sum += new * taps[tb + p_n];
            window[wb + p_n - 1] = new;
            out[d] = sum * parts[plane + r];
        }
    }

    /// The gates of the routed experts ([`PAIR`]): `CUBE_POS_Y` the slot, one
    /// plane per output. Or their weighted sum in slot order, one plane per
    /// output over all slots. A choice made over NaNs is no expert: `last` is
    /// the bank's last.
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn experts_kernel<N: Size>(
        w: &Tensor<u32>,
        w2: &Tensor<u32>,
        route: &Tensor<f32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        plus: &Tensor<f32>,
        out: &mut Tensor<f32>,
        eps: f32,
        n: u32,
        inp: u32,
        pitch: u32,
        pitch2: u32,
        last: u32,
        wide: u32,
        #[comptime] codes: [u32; 2],
        #[comptime] has: u32,
        #[comptime] k: u32,
        #[comptime] rows: u32,
        #[comptime] unroll: u32,
    ) {
        let n = usize::cast_from(n);
        let kk = comptime!(k as usize);
        let row = usize::cast_from(CUBE_POS_X) * comptime!(rows as usize) + usize::cast_from(UNIT_POS_Y);
        if row < n {
            let mut sq = Array::<f32>::new(1usize);
            sq[0] = 0.0f32;
            if comptime!(has & PAIR != 0) {
                let slot = usize::cast_from(CUBE_POS_Y);
                let at = usize::cast_from(u32::min(u32::cast_from(route[kk + slot]), last)) * n + row;
                let mut acc = Array::<f32>::new(2usize);
                acc[0] = 0.0f32;
                acc[1] = 0.0f32;
                pair::<N>(w, w2, x, gamma, at, inp, (pitch, pitch2), &mut acc, &mut sq, codes, true, unroll, comptime!(if has & NORM != 0 { SQUARES } else { PLAIN }));
                let mut y = plane_sum(acc[0]);
                let mut up = plane_sum(acc[1]);
                if comptime!(has & NORM != 0) {
                    let by = rms(&sq, inp, eps);
                    y /= by;
                    up /= by;
                }
                if UNIT_POS_X == 0 {
                    let to = slot * usize::cast_from(wide) + row;
                    out[to] = act(y, has) * up;
                }
            } else {
                // The lanes keep their shares until the last slot: one sum
                // over the plane, not one a slot.
                let mut acc = Array::<f32>::new(1usize);
                acc[0] = 0.0f32;
                #[unroll]
                for s in 0..kk {
                    let at = usize::cast_from(u32::min(u32::cast_from(route[kk + s]), last)) * n + row;
                    dots::<N>(w, w, x, gamma, at, s * usize::cast_from(inp), inp, (pitch, pitch), route[s], &mut acc, &mut sq, comptime!([codes[0], codes[0]]), false, unroll, PLAIN);
                }
                let mut y = plane_sum(acc[0]);
                if comptime!(has & PLUS != 0) {
                    y += plus[row];
                }
                if UNIT_POS_X == 0 {
                    out[row] = y;
                }
            }
        }
    }

    /// The router's rows over many workgroups: plane `t` of all sums every
    /// `of`-th row of `x · w` from its own on, a lane for each expert in 32,
    /// and leaves `ne` sums and that of its squares in `part [of, ne + 1]`.
    /// (One workgroup alone reads a tenth of what the card's memory gives:
    /// 68 of the 150 us of an `OLMoE` layer, 2026-12-25.)
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn route_part_kernel(
        w: &Tensor<f32>,
        x: &Tensor<f32>,
        gamma: &Tensor<f32>,
        part: &mut Tensor<f32>,
        inp: u32,
        pitch: u32,
        of: u32,
        #[comptime] ne: u32,
        #[comptime] has: u32,
        #[comptime] planes: u32,
        #[comptime] unroll: u32,
    ) {
        let lane = usize::cast_from(UNIT_POS_X);
        let t = usize::cast_from(CUBE_POS_X) * comptime!(planes as usize) + usize::cast_from(UNIT_POS_Y);
        let ne_u = comptime!(ne as usize);
        let un = comptime!(unroll as usize);
        // Experts per lane.
        let own = comptime!((ne as usize).div_ceil(32));
        let (d, pitch, of) = (usize::cast_from(inp), usize::cast_from(pitch), usize::cast_from(of));
        let mut acc = Array::<f32>::new(own);
        #[unroll]
        for q in 0..own {
            acc[q] = 0.0f32;
        }
        let mut sq = 0.0f32;
        let mut i = t;
        while i < d {
            // Loads first; a row past the end is read as the last and
            // counts nothing.
            let mut xs = Array::<f32>::new(un);
            let mut gs = Array::<f32>::new(un);
            let mut ws = Array::<f32>::new(comptime!(unroll as usize * (ne as usize).div_ceil(32)));
            #[unroll]
            for u in 0..un {
                let at = i + of * u;
                let row = usize::min(at, d - 1);
                xs[u] = x[row];
                gs[u] = 1.0f32;
                if comptime!(has & NORM != 0) {
                    gs[u] = gamma[row];
                }
                #[unroll]
                for q in 0..own {
                    ws[u * own + q] = w[row * pitch + usize::min(lane + q * 32, ne_u - 1)];
                }
            }
            #[unroll]
            for u in 0..un {
                let v = select(i + of * u < d, xs[u], 0.0f32);
                sq += v * v;
                let v = v * gs[u];
                #[unroll]
                for q in 0..own {
                    acc[q] += v * ws[u * own + q];
                }
            }
            i += of * un;
        }
        let to = t * (ne_u + 1);
        #[unroll]
        for q in 0..own {
            let e = lane + q * 32;
            if e < ne_u {
                part[to + e] = acc[q];
            }
        }
        if lane == 0 {
            part[to + ne_u] = sq;
        }
    }

    /// Planes of [`route_pick_kernel`].
    const PICKERS: u32 = 8;

    /// Adds up what [`route_part_kernel`] left, then the first plane
    /// softmaxes the logits and takes the best `k`
    /// ([`KQuantGpuOps::kq_moe_route`]).
    #[cube(launch_unchecked)]
    fn route_pick_kernel(part: &Tensor<f32>, out: &mut Tensor<f32>, eps: f32, inp: u32, of: u32, #[comptime] ne: u32, #[comptime] k: u32, #[comptime] shares: u32, #[comptime] has: u32) {
        let lane = usize::cast_from(UNIT_POS_X);
        let plane = usize::cast_from(UNIT_POS_Y);
        let ne_u = comptime!(ne as usize);
        let kk = comptime!(k as usize);
        let p_n = comptime!(PICKERS as usize);
        let of = usize::cast_from(of);
        // The squares are one column more.
        let wide = comptime!(ne as usize + 1);
        let own = comptime!((ne as usize + 1).div_ceil(32));
        let mut acc = Array::<f32>::new(own);
        #[unroll]
        for q in 0..own {
            acc[q] = 0.0f32;
        }
        let mut t = plane;
        while t < of {
            let mut ps = Array::<f32>::new(comptime!(4 * (ne as usize + 1).div_ceil(32)));
            #[unroll]
            for u in 0..4usize {
                #[unroll]
                for q in 0..own {
                    ps[u * own + q] = part[usize::min(t + u * p_n, of - 1) * wide + usize::min(lane + q * 32, ne_u)];
                }
            }
            #[unroll]
            for u in 0..4usize {
                let counts = select(t + u * p_n < of, 1.0f32, 0.0f32);
                #[unroll]
                for q in 0..own {
                    acc[q] += counts * ps[u * own + q];
                }
            }
            t += 4 * p_n;
        }
        let mut sums = Shared::<[f32]>::new_slice(comptime!(PICKERS as usize * (ne as usize + 1)));
        #[unroll]
        for q in 0..own {
            let e = lane + q * 32;
            if e < wide {
                sums[plane * wide + e] = acc[q];
            }
        }
        sync_cube();
        let mut p = Shared::<[f32]>::new_slice(ne_u);
        if plane == 0 {
            let mut by = 1.0f32;
            if comptime!(has & NORM != 0) {
                let mut sq = 0.0f32;
                #[unroll]
                for o in 0..p_n {
                    sq += sums[o * wide + ne_u];
                }
                by = f32::sqrt(sq / f32::cast_from(inp) + eps);
            }
            let mut i = lane;
            while i < ne_u {
                let mut y = 0.0f32;
                #[unroll]
                for o in 0..p_n {
                    y += sums[o * wide + i];
                }
                y /= by;
                if comptime!(has & SIGMOID != 0) {
                    y = 1.0f32 / (1.0f32 + f32::exp(-y));
                }
                p[i] = y;
                i += 32;
            }
        }
        // Each of its lanes owns experts lane, lane + 32, …
        if plane == 0 {
            if comptime!(has & SIGMOID == 0) {
                let mut m = f32::new(-3.0e38f32);
                let mut i = lane;
                while i < ne_u {
                    m = f32::max(m, p[i]);
                    i += 32;
                }
                let top = plane_max(m);
                let mut sum = 0.0f32;
                let mut i = lane;
                while i < ne_u {
                    let e = f32::exp(p[i] - top);
                    p[i] = e;
                    sum += e;
                    i += 32;
                }
                let total = plane_sum(sum);
                let mut i = lane;
                while i < ne_u {
                    p[i] = p[i] / total;
                    i += 32;
                }
            }
            let mut kept = 0.0f32;
            let mut picked = Array::<f32>::new(kk);
            #[unroll]
            for j in 0..kk {
                // The lane's best (lowest id on ties), then the plane's.
                let mut bv = f32::new(-2.0f32);
                let mut bi = 0usize;
                let mut i = lane;
                while i < ne_u {
                    if p[i] > bv {
                        bv = p[i];
                        bi = i;
                    }
                    i += 32;
                }
                let best = plane_max(bv);
                let win = usize::cast_from(plane_min(select(bv == best, u32::cast_from(bi), 0xFFFF_FFFFu32)));
                if lane == win % 32 {
                    p[win] = f32::new(-1.0f32);
                }
                picked[j] = best;
                kept += best;
                if lane == 0 {
                    out[kk + j] = f32::cast_from(u32::cast_from(win));
                }
            }
            if lane == 0 {
                #[unroll]
                for j in 0..kk {
                    let mut v = picked[j];
                    if comptime!(shares == 1) {
                        v /= kept;
                    }
                    if comptime!(shares == 2) {
                        v = 1.0f32;
                    }
                    out[j] = v;
                }
            }
        }
    }

    /// A launch: rows per workgroup, steps of blocks in flight, and the two
    /// switches below.
    type Config = launch::Config;
    /// `x` is read 4 floats at a time.
    const VEC4: u32 = 1;
    /// The norm (and a convolution's step) in launches of their own.
    const APART: u32 = 2;

    /// From here on: over how many workgroups a router's rows are spread.
    const SPREAD_SHIFT: u32 = 8;

    fn spread(c: Config) -> u32 {
        (c[2] >> SPREAD_SHIFT).max(1)
    }

    /// Tests pin the launch.
    #[cfg(test)]
    pub(in crate::nn) static FORCE: std::sync::Mutex<Option<Config>> = std::sync::Mutex::new(None);

    fn width<R: CubeRuntime>(x: &CubeTensor<R>, c: Config) -> usize {
        if c[2] & VEC4 != 0 && x.meta.shape()[1] % 4 == 0 { 4 } else { 1 }
    }

    fn groups(rows: usize, per: u32) -> CubeCount {
        CubeCount::Static(u32::try_from(rows.div_ceil(per as usize)).expect("rows fit u32"), 1, 1)
    }

    /// The tensors of one launch, whichever it is.
    #[derive(Clone)]
    struct Launch<R: CubeRuntime> {
        kind: Kind,
        x: CubeTensor<R>,
        gamma: CubeTensor<R>,
        /// The weights' words, one to three.
        w: Vec<CubeTensor<R>>,
        /// Read beside them: biases, a residual, the taps.
        aux: Vec<CubeTensor<R>>,
        outs: Vec<CubeTensor<R>>,
        eps: f32,
        codes: [u32; 4],
        has: u32,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Row,
        Heads,
        /// Its window is `outs[1]`, rolled in place.
        Conv,
        /// The route is `aux[0]`; `gamma` a norm's or the residual.
        Experts { k: u32 },
        /// `aux`: the choice, and the owners of the first run's units, `na`.
        Units { k: u32, na: u32 },
        /// `gamma` is the residual.
        Sums { na: u32 },
        /// The router is `w[0]`.
        Route { k: u32, shares: u32 },
    }

    const fn three([a, b, c, _]: [u32; 4]) -> [u32; 3] {
        [a, b, c]
    }

    impl<R: CubeRuntime> Launch<R> {
        fn normed(&self) -> bool {
            self.kind == Kind::Heads || self.has & NORM != 0
        }

        fn run(&self, c: Config) {
            if c[2] & APART == 0 {
                return self.whole(c);
            }
            let mut it = self.clone();
            if self.normed() {
                it.x = into_contiguous(<CubeBackend<R> as KQuantGpuOps>::fused_rms_norm(self.x.clone(), self.gamma.clone(), self.eps));
            }
            match self.kind {
                Kind::Row | Kind::Experts { .. } | Kind::Units { .. } | Kind::Sums { .. } | Kind::Route { .. } => {
                    it.has &= !NORM;
                    it.whole(c);
                }
                Kind::Heads => {
                    let [a, b, d] = [0, 1, 2].map(|i| self.w[i].clone());
                    let [ba, bb, bc] = [0, 1, 2].map(|i| self.aux[i].clone());
                    let ws = [a, b, d, ba, bb, bc];
                    let outs = [0, 1, 2].map(|i| self.outs[i].clone());
                    crate::nn::kquant_gpu::cube_impl::launch_heads(&it.x, &ws, &outs, three(self.codes), self.has, c[0], c[1], c[2] & VEC4 != 0);
                }
                Kind::Conv => {
                    let n = self.outs[0].meta.shape()[1];
                    let bcx = empty_device::<R, f32>(self.x.client.clone(), self.x.device.clone(), Shape::new([1, 3 * n]));
                    let step = (self.outs[1].clone(), self.aux[0].clone(), self.outs[0].clone());
                    it.kind = Kind::Row;
                    it.has = 0;
                    it.outs = vec![bcx.clone()];
                    it.w = vec![self.w[0].clone(); 2];
                    it.aux = vec![it.x.clone(); 2];
                    it.whole(c);
                    launch_conv_step(&bcx, &step.0, &into_contiguous(step.1), &step.2);
                }
            }
        }

        /// The kernels run without bounds checks (a `min` before every load,
        /// on 64 bits, where a load is all a lane does for eight values), and
        /// are told the sizes as arguments: a tensor's own shape lies in the
        /// card's memory, and reading it there is one more wait before the
        /// first load. So the sizes are held against the tensors here.
        fn check(&self) {
            let Self { kind, x, gamma, w, aux, outs, codes, has, .. } = self;
            let [m, inp] = x.meta.shape().dims::<2>();
            let long = |t: &CubeTensor<R>, n: usize, what: &str| assert!(t.meta.shape().num_elements() >= n && t.meta.strides().last() == Some(&1), "{what}: {:?} for {n}", t.meta);
            let words_of = |i: usize, rows: usize, inp: usize| {
                let (blocks, len) = (block_values(codes[i]), block_words(codes[i]));
                let [have, row] = w[i].meta.shape().dims::<2>();
                assert!(have >= rows && inp % blocks == 0 && row >= inp / blocks * len, "weight {i}: {have} rows of {row} words for {rows} of {inp} values");
            };
            let words = |i: usize, rows: usize| words_of(i, rows, inp);
            let n = outs[0].meta.shape()[1];
            assert!(m == 1 || x.meta.strides()[0] == inp, "x is contiguous");
            if self.normed() {
                long(gamma, inp, "gamma");
            }
            match *kind {
                Kind::Row => {
                    words(0, n);
                    if has & PAIR != 0 {
                        words(1, n);
                    }
                    if has & SCALE != 0 {
                        long(&aux[0], 1, "scale");
                    }
                    for (bit, t) in [(BIAS, &aux[0]), (PLUS, &aux[1])] {
                        if has & bit != 0 {
                            long(t, n, "beside a row");
                        }
                    }
                }
                Kind::Heads => {
                    for i in 0..3 {
                        let n = outs[i].meta.shape()[1];
                        words(i, n);
                        if has & (1 << i) != 0 {
                            long(&aux[i], n, "bias");
                        }
                    }
                }
                Kind::Conv => {
                    words(0, 3 * n);
                    let [_, d, past] = outs[1].meta.shape().dims::<3>();
                    assert!(d == n && past > 0, "window {:?} for {n} channels", outs[1].meta);
                    long(&outs[1], n * past, "window");
                    long(&aux[0], n * (past + 1), "taps");
                    assert!(aux[0].meta.shape()[0] == n && u32::try_from(aux[0].meta.strides()[0]).is_ok(), "taps {:?} for {n} channels", aux[0].meta);
                }
                Kind::Experts { k } => {
                    // A choice past the last expert is read as the last.
                    words(0, n);
                    words(1, n);
                    long(&aux[0], 2 * k as usize, "route");
                    if has & PAIR == 0 {
                        assert!(m >= k as usize, "{m} rows of x for {k} experts");
                    }
                    if has & PLUS != 0 {
                        long(gamma, n, "residual");
                    }
                }
                Kind::Units { k, na } => {
                    let (na, nb) = (na as usize, n - na as usize);
                    let runs = if has & TWO != 0 { vec![na, na, nb, nb] } else { vec![n, n] };
                    runs.iter().enumerate().for_each(|(i, rows)| words(i, *rows));
                    if has & OWNED != 0 {
                        long(&aux[0], 2 * k as usize, "choice");
                        long(&aux[1], na.div_ceil(32), "owners");
                    }
                    if has & BIAS != 0 {
                        long(&aux[2], na, "unit bias");
                    }
                    if has & BIAS2 != 0 {
                        long(&aux[3], nb, "unit bias");
                    }
                }
                Kind::Sums { na } => {
                    let na = na as usize;
                    assert!(na % 4 == 0 && if has & TWO != 0 { na < inp } else { na == inp }, "{na} of {inp} units");
                    words_of(0, n, na);
                    if has & TWO != 0 {
                        words_of(1, n, inp - na);
                    }
                    if has & PLUS != 0 {
                        long(gamma, n, "residual");
                    }
                }
                Kind::Route { k, .. } => {
                    let [rows, ne] = w[0].meta.shape().dims::<2>();
                    assert!(rows >= inp && k as usize <= ne && n >= 2 * k as usize, "router {rows} x {ne} for {inp} values and {k} experts");
                }
            }
        }

        fn whole(&self, c: Config) {
            let Self { x, gamma, w, aux, outs, eps, codes, has, .. } = self;
            let (client, vs) = (&x.client, width(x, c));
            let arg = |t: &CubeTensor<R>| t.clone().into_tensor_arg();
            let u = |v: usize| u32::try_from(v).expect("a size fits u32");
            let (width_of, pitch) = (|t: &CubeTensor<R>| u(t.meta.shape()[1]), |t: &CubeTensor<R>| u(t.meta.strides()[0]));
            let inp = width_of(x);
            self.check();
            super::ALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY, for every launch here: `check` has just held each
            // tensor against what the kernel reads and writes of it.
            match self.kind {
                Kind::Row => unsafe {
                    row_kernel::launch_unchecked::<R>(
                        client,
                        groups(outs[0].meta.shape()[1], c[0]),
                        CubeDim::new_2d(32, c[0]),
                        vs,
                        arg(&w[0]),
                        arg(&w[1]),
                        arg(x),
                        arg(gamma),
                        arg(&aux[0]),
                        arg(&aux[1]),
                        arg(&outs[0]),
                        *eps,
                        width_of(&outs[0]),
                        inp,
                        pitch(&w[0]),
                        pitch(&w[1]),
                        [codes[0], codes[1]],
                        *has,
                        c[0],
                        c[1],
                    )
                },
                Kind::Heads => unsafe {
                    heads_kernel::launch_unchecked::<R>(
                        client,
                        groups(outs.iter().map(|o| o.meta.shape()[1]).sum(), c[0]),
                        CubeDim::new_2d(32, c[0]),
                        vs,
                        arg(&w[0]),
                        arg(&w[1]),
                        arg(&w[2]),
                        arg(x),
                        arg(gamma),
                        arg(&aux[0]),
                        arg(&aux[1]),
                        arg(&aux[2]),
                        arg(&outs[0]),
                        arg(&outs[1]),
                        arg(&outs[2]),
                        *eps,
                        width_of(&outs[0]),
                        width_of(&outs[1]),
                        width_of(&outs[2]),
                        inp,
                        pitch(&w[0]),
                        pitch(&w[1]),
                        pitch(&w[2]),
                        three(*codes),
                        *has,
                        c[0],
                        c[1],
                    )
                },
                Kind::Conv => unsafe {
                    conv_kernel::launch_unchecked::<R>(
                        client,
                        groups(outs[0].meta.shape()[1], c[0]),
                        CubeDim::new_2d(32, 3 * c[0]),
                        vs,
                        arg(&w[0]),
                        arg(x),
                        arg(gamma),
                        arg(&outs[1]),
                        arg(&aux[0]),
                        arg(&outs[0]),
                        *eps,
                        width_of(&outs[0]),
                        inp,
                        pitch(&w[0]),
                        u(outs[1].meta.strides()[1]),
                        u(aux[0].meta.strides()[0]),
                        outs[1].meta.shape()[2] as u32,
                        codes[0],
                        *has,
                        c[0],
                        c[1],
                    )
                },
                Kind::Experts { k } => {
                    super::EXPERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let CubeCount::Static(groups, ..) = groups(outs[0].meta.shape()[1], c[0]) else { unreachable!("counted here") };
                    let n = outs[0].meta.shape()[1];
                    unsafe {
                        experts_kernel::launch_unchecked::<R>(
                            client,
                            CubeCount::Static(groups, if has & PAIR != 0 { k } else { 1 }, 1),
                            CubeDim::new_2d(32, c[0]),
                            vs,
                            arg(&w[0]),
                            arg(&w[1]),
                            arg(&aux[0]),
                            arg(x),
                            arg(gamma),
                            arg(gamma),
                            arg(&outs[0]),
                            *eps,
                            u(n),
                            inp,
                            pitch(&w[0]),
                            pitch(&w[1]),
                            u(w[0].meta.shape()[0].min(w[1].meta.shape()[0]) / n - 1),
                            pitch(&outs[0]),
                            [codes[0], codes[1]],
                            *has,
                            k,
                            c[0],
                            c[1],
                        );
                    }
                }
                Kind::Units { k, na } => {
                    super::EXPERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    unsafe {
                        units_kernel::launch_unchecked::<R>(
                            client,
                            groups(outs[0].meta.shape()[1], c[0]),
                            CubeDim::new_2d(32, c[0]),
                            vs,
                            arg(&w[0]),
                            arg(&w[1]),
                            arg(&w[2]),
                            arg(&w[3]),
                            arg(&aux[1]),
                            arg(x),
                            arg(gamma),
                            arg(&aux[0]),
                            arg(&aux[2]),
                            arg(&aux[3]),
                            arg(&outs[0]),
                            *eps,
                            na,
                            width_of(&outs[0]),
                            inp,
                            k,
                            pitch(&w[0]),
                            pitch(&w[1]),
                            pitch(&w[2]),
                            pitch(&w[3]),
                            *codes,
                            *has,
                            c[0],
                            c[1],
                        );
                    }
                }
                Kind::Sums { na } => {
                    super::EXPERTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    unsafe {
                        sums_kernel::launch_unchecked::<R>(
                            client,
                            groups(outs[0].meta.shape()[1], c[0]),
                            CubeDim::new_2d(32, c[0]),
                            vs,
                            arg(&w[0]),
                            arg(&w[1]),
                            arg(x),
                            arg(gamma),
                            arg(&outs[0]),
                            width_of(&outs[0]),
                            na,
                            inp - na,
                            pitch(&w[0]),
                            pitch(&w[1]),
                            [codes[0], codes[1]],
                            *has,
                            c[0],
                            c[1],
                        );
                    }
                }
                Kind::Route { k, shares } => {
                    let ne = w[0].meta.shape()[1];
                    let spread = spread(c);
                    let of = spread * c[0];
                    let part = empty_device::<R, f32>(client.clone(), x.device.clone(), Shape::new([of as usize * (ne + 1)]));
                    unsafe {
                        route_part_kernel::launch_unchecked::<R>(
                            client,
                            CubeCount::Static(spread, 1, 1),
                            CubeDim::new_2d(32, c[0]),
                            arg(&w[0]),
                            arg(x),
                            arg(gamma),
                            arg(&part),
                            inp,
                            pitch(&w[0]),
                            of,
                            u(ne),
                            *has,
                            c[0],
                            c[1],
                        );
                        route_pick_kernel::launch_unchecked::<R>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_2d(32, PICKERS),
                            arg(&part),
                            arg(&outs[0]),
                            *eps,
                            inp,
                            of,
                            u(ne),
                            k,
                            shares,
                            *has,
                        );
                    }
                }
            }
        }

        /// Whether two launches could do what one does.
        fn parts(&self) -> bool {
            self.normed() || self.kind == Kind::Conv
        }

        fn shape(&self) -> launch::Shape {
            let (kernel, extra) = match self.kind {
                Kind::Row => ("framed-row-v7", 0),
                Kind::Heads => ("framed-heads-v7", 0),
                Kind::Conv => ("framed-conv-v7", self.outs[1].meta.shape()[2]),
                Kind::Experts { k } => ("framed-experts-v7", k as usize),
                Kind::Units { k, .. } => ("framed-units-v2", k as usize),
                Kind::Sums { .. } => ("framed-sums-v1", 0),
                Kind::Route { k, .. } => ("framed-route-v7", self.w[0].meta.shape()[1] * 1024 + k as usize),
            };
            let out = |i: usize| self.outs.get(i).filter(|_| self.kind != Kind::Conv || i == 0).map_or(0, |o| o.meta.shape()[1]);
            let codes = self.codes.iter().enumerate().map(|(i, c)| c << (4 * i)).sum::<u32>() as usize;
            // Experts end to end make another number of units in every layer:
            // those of about a size share a race.
            let inp = self.x.meta.shape()[1];
            let (first, inp) = match self.kind {
                Kind::Units { .. } => (out(0).next_power_of_two(), inp),
                Kind::Sums { .. } => (out(0), inp.next_power_of_two()),
                _ => (out(0), inp),
            };
            launch::Shape { kernel, device: format!("{:?}", self.x.device), dims: [first, out(1), out(2), inp, codes, self.has as usize, extra, 0] }
        }

        /// The weights one run reads, for a race to make its own of: of
        /// stacked experts only as many as a row is routed to.
        fn reads(&self) -> Vec<Like<R>> {
            let n = self.outs[0].meta.shape()[1];
            let rows = |i: usize| match self.kind {
                Kind::Row => n,
                Kind::Heads => self.outs[i].meta.shape()[1],
                Kind::Conv => 3 * n,
                Kind::Experts { k } => k as usize * n,
                Kind::Units { na, .. } => if i < 2 { na as usize } else { n - na as usize },
                Kind::Sums { .. } => n,
                Kind::Route { .. } => self.x.meta.shape()[1],
            };
            (0..self.weights()).map(|i| Like::rows(&self.w[i], rows(i))).collect()
        }

        /// How many of `w` the kernel reads; the rest only fill its bindings.
        fn weights(&self) -> usize {
            match self.kind {
                Kind::Row | Kind::Experts { .. } if self.has & PAIR == 0 => 1,
                Kind::Units { .. } | Kind::Sums { .. } if self.has & TWO == 0 => self.w.len() / 2,
                _ => self.w.len(),
            }
        }

        /// `self` with weights of `cold`'s. Its experts are the first ones.
        fn cooled(&self, cold: Option<&Cold<R>>) -> Self {
            let mut it = self.clone();
            if let Some(cold) = cold {
                let mut w = cold.next();
                w.resize(self.w.len(), w[0].clone());
                it.w = w;
            }
            it
        }

        /// A route to the first `k` experts.
        fn first_experts(&self, k: u32) -> CubeTensor<R> {
            let route: Vec<f32> = (0..2 * k).map(|i| if i < k { 1.0 / k as f32 } else { (i - k) as f32 }).collect();
            let mut it = self.aux[0].clone();
            it.handle = it.client.create_from_slice(f32::as_bytes(&route));
            it.meta = Box::new(cubecl::zspace::metadata::Metadata::new([1, route.len()], [route.len(), 1]));
            it
        }

        /// Launch it the way that is fastest for its shape, raced once per
        /// machine ([`launch`]).
        fn go(&self) {
            #[cfg(test)]
            if let Some(c) = *FORCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
                return self.run(c);
            }
            let (shape, parts) = (self.shape(), self.parts());
            let name = shape.kernel;
            let route = matches!(self.kind, Kind::Route { .. });
            let what = shape.dims;
            let race = move |client: &ComputeClient<R>, t: &launch::Timer<'_>, run: &dyn Fn(Config)| {
                let hows = match (route, parts) {
                    (true, _) => vec![VEC4 | (16 << SPREAD_SHIFT), VEC4 | (32 << SPREAD_SHIFT), VEC4 | (64 << SPREAD_SHIFT)],
                    (_, true) => vec![0, VEC4, APART, APART | VEC4],
                    _ => vec![0, VEC4],
                };
                let all = [1u32, 2, 4, 8].into_iter().flat_map(|rows| [1u32, 2, 4].map(|un| (rows, un)));
                let all = all.flat_map(|(rows, un)| hows.iter().map(move |&how| [rows, un, how]));
                let since = std::time::Instant::now();
                let best = t.fastest_queued(client, all, &|c| run(c))?;
                let [rows, un, how] = best.0;
                eprintln!(
                    "[mummu] {name} {what:?}: {rows} rows/workgroup x {un} blocks/step, x{} loads, {}, spread {} at {:.3} ms, raced in {:.1} s",
                    if how & VEC4 != 0 { 4 } else { 1 },
                    if how & APART != 0 { "in parts" } else { "in one" },
                    spread(best.0),
                    best.1,
                    since.elapsed().as_secs_f64()
                );
                Some(best)
            };
            let client = self.x.client.clone();
            let ours = |cold: bool| {
                let mut it = self.clone();
                match self.kind {
                    // The race writes a window of its own.
                    Kind::Conv => it.outs[1] = self.outs[1].copy(),
                    Kind::Experts { k } if cold => it.aux[0] = self.first_experts(k),
                    _ => {}
                }
                it
            };
            let now = |t: &launch::Timer<'_>| {
                // On the caller's own weights where there is no room for more.
                let room = crate::vram::memory().is_some_and(|m| m.free > 8 * Cold::<R>::BYTES);
                let cold = room.then(|| Cold::new(self.reads())).flatten();
                let it = ours(cold.is_some());
                race(&client, t, &|c| it.cooled(cold.as_ref()).run(c))
            };
            let (c, _) = launch::pick(&shape, move || [4, 2, if route { VEC4 | (32 << SPREAD_SHIFT) } else { VEC4 }], &now, || {
                // The route says which experts are read: a real one, or with
                // weights of the race's own the first ones.
                let reads = self.reads();
                let bytes: u64 = reads.iter().map(Like::bytes).sum();
                let cold = bytes * 2 <= Cold::<R>::BYTES;
                let route_of: Vec<_> = match self.kind {
                    Kind::Experts { k } if cold => vec![self.first_experts(k)],
                    Kind::Experts { .. } => vec![self.aux[0].clone()],
                    // Whose units run, which decides what is read.
                    Kind::Units { .. } => self.aux.clone(),
                    _ => Vec::new(),
                };
                let aux = &self.aux[route_of.len()..];
                let like: Vec<_> = [&self.x, &self.gamma].into_iter().chain(aux).chain(&self.outs).map(Like::new).collect();
                // Only the shapes are kept: a waiting race holds no weight.
                let whole: Vec<_> = if cold { Vec::new() } else { self.w.iter().map(Like::new).collect() };
                let bytes = like.iter().chain(&whole).map(Like::bytes).sum::<u64>() + if cold { Cold::<R>::BYTES } else { 0 };
                let (kind, eps, codes, has, weights) = (self.kind, self.eps, self.codes, self.has, self.w.len());
                let n = [aux.len(), self.outs.len()];
                let client = self.x.client.clone();
                launch::Later {
                    bytes,
                    long: false,
                    race: Box::new(move |t| {
                        let mut made = like.iter().map(Like::make);
                        let mut some = |n: usize| made.by_ref().take(n).collect::<Vec<_>>();
                        let mut one = || some(1).remove(0);
                        let (x, gamma) = (one(), one());
                        let [aux, outs] = n.map(|n| some(n));
                        let cold = whole.is_empty().then(|| Cold::new(reads.clone())).flatten();
                        let w = cold.as_ref().map_or_else(|| whole.iter().map(Like::make).collect(), Cold::next);
                        let w = (0..weights).map(|i| w.get(i).unwrap_or(&w[0]).clone()).collect();
                        let it = Launch { kind, x, gamma, w, aux: route_of.iter().cloned().chain(aux).collect(), outs, eps, codes, has };
                        race(&client, t, &|c| it.cooled(cold.as_ref()).run(c))
                    }),
                }
            });
            self.run(c);
        }
    }

    impl<R: CubeRuntime> FramedGpuOps for CubeBackend<R> {
        fn framed_row(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            w2: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            plus: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 2],
            has: u32,
            n_out: usize,
        ) -> FloatTensor<Self> {
            let [x, gamma, bias, plus] = [x, gamma, bias, plus].map(into_contiguous);
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, n_out]));
            let it = Launch { kind: Kind::Row, x, gamma, w: vec![w, w2], aux: vec![bias, plus], outs: vec![out], eps, codes: [codes[0], codes[1], 0, 0], has };
            it.go();
            it.outs[0].clone()
        }

        fn framed_heads(
            x: FloatTensor<Self>,
            a: IntTensor<Self>,
            b: IntTensor<Self>,
            c: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            ba: FloatTensor<Self>,
            bb: FloatTensor<Self>,
            bc: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 3],
            has: u32,
            outs: [usize; 3],
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let [x, gamma, ba, bb, bc] = [x, gamma, ba, bb, bc].map(into_contiguous);
            let outs = outs.map(|n| empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, n])));
            let it = Launch { kind: Kind::Heads, x, gamma, w: vec![a, b, c], aux: vec![ba, bb, bc], outs: outs.to_vec(), eps, codes: [codes[0], codes[1], codes[2], 0], has };
            it.go();
            let [q, k, v] = outs;
            (q, k, v)
        }

        fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, shares: u32) -> FloatTensor<Self> {
            let [x, w, gamma] = [x, w, gamma].map(into_contiguous);
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, 2 * k]));
            let kind = Kind::Route { k: k as u32, shares };
            Launch { kind, x, gamma, w: vec![w], aux: vec![], outs: vec![out.clone()], eps, codes: [0; 4], has }.go();
            out
        }

        fn framed_experts(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            w2: IntTensor<Self>,
            route: FloatTensor<Self>,
            beside: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 2],
            has: u32,
            n_out: usize,
            k: usize,
        ) -> FloatTensor<Self> {
            let [x, route, beside] = [x, route, beside].map(into_contiguous);
            let rows = if has & PAIR != 0 { k } else { 1 };
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([rows, n_out]));
            let kind = Kind::Experts { k: k as u32 };
            Launch { kind, x, gamma: beside, w: vec![w, w2], aux: vec![route], outs: vec![out.clone()], eps, codes: [codes[0], codes[1], 0, 0], has }.go();
            out
        }

        fn framed_units(
            x: FloatTensor<Self>,
            gamma: FloatTensor<Self>,
            route: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            bias2: FloatTensor<Self>,
            g: IntTensor<Self>,
            u: IntTensor<Self>,
            g2: IntTensor<Self>,
            u2: IntTensor<Self>,
            owner: IntTensor<Self>,
            eps: f32,
            codes: [u32; 4],
            has: u32,
            outs: [usize; 2],
            k: usize,
        ) -> FloatTensor<Self> {
            let [x, gamma, route, bias, bias2] = [x, gamma, route, bias, bias2].map(into_contiguous);
            // What stands in for it where nothing is chosen is a weight.
            let owner = if has & OWNED != 0 { into_contiguous(owner) } else { owner };
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, outs.iter().sum()]));
            let small = |n: usize| u32::try_from(n).expect("a size fits u32");
            let kind = Kind::Units { k: small(k), na: small(outs[0]) };
            Launch { kind, x, gamma, w: vec![g, u, g2, u2], aux: vec![route, owner, bias, bias2], outs: vec![out.clone()], eps, codes, has }.go();
            out
        }

        fn framed_sums(x: FloatTensor<Self>, plus: FloatTensor<Self>, d: IntTensor<Self>, d2: IntTensor<Self>, codes: [u32; 2], has: u32, n_out: usize, split: usize) -> FloatTensor<Self> {
            let [x, plus] = [x, plus].map(into_contiguous);
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, n_out]));
            let kind = Kind::Sums { na: u32::try_from(split).expect("a size fits u32") };
            Launch { kind, x, gamma: plus, w: vec![d, d2], aux: vec![], outs: vec![out.clone()], eps: 0.0, codes: [codes[0], codes[1], 0, 0], has }.go();
            out
        }

        fn framed_conv(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            window: FloatTensor<Self>,
            taps: FloatTensor<Self>,
            eps: f32,
            code: u32,
            has: u32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let window = owned(window);
            let [x, gamma] = [x, gamma].map(into_contiguous);
            // Three numbers a channel, which the card spreads out: the kernel
            // is told how far.
            let taps = if taps.meta.strides()[2] == 1 { taps } else { into_contiguous(taps) };
            let n = window.meta.shape()[1];
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, n]));
            let it = Launch { kind: Kind::Conv, x, gamma, w: vec![w], aux: vec![taps], outs: vec![out.clone(), window.clone()], eps, codes: [code, 0, 0, 0], has };
            it.go();
            (out, window)
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::FramedGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    /// Which [`FramedGpuOps`] op a stream op re-enters. Its inputs are the
    /// floats, then the weights.
    #[derive(Clone, Copy, Debug)]
    enum Kind {
        Row { eps: f32, codes: [u32; 2], has: u32, out: usize },
        Heads { eps: f32, codes: [u32; 3], has: u32, outs: [usize; 3] },
        Conv { eps: f32, code: u32, has: u32 },
        Route { eps: f32, has: u32, k: usize, shares: u32 },
        Experts { eps: f32, codes: [u32; 2], has: u32, out: usize, k: usize },
        Units { eps: f32, codes: [u32; 4], has: u32, outs: [usize; 2], k: usize },
        Sums { codes: [u32; 2], has: u32, out: usize, split: usize },
    }

    #[derive(Clone, Debug)]
    struct Framed<B> {
        desc: CustomOpIr,
        kind: Kind,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + FramedGpuOps> Operation<B1::FusionRuntime> for Framed<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ins = &self.desc.inputs;
            let outs: Vec<FloatTensor<B1>> = match self.kind {
                Kind::Row { eps, codes, has, out } => {
                    let [x, gamma, bias, plus] = [0, 1, 2, 3].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [w, w2] = [4, 5].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    vec![B1::framed_row(x, w, w2, gamma, bias, plus, eps, codes, has, out)]
                }
                Kind::Heads { eps, codes, has, outs } => {
                    let [x, gamma, ba, bb, bc] = [0, 1, 2, 3, 4].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [a, b, c] = [5, 6, 7].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    let (q, k, v) = B1::framed_heads(x, a, b, c, gamma, ba, bb, bc, eps, codes, has, outs);
                    vec![q, k, v]
                }
                Kind::Conv { eps, code, has } => {
                    let [x, gamma, window, taps] = [0, 1, 2, 3].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let w = handles.get_int_tensor::<B1>(&ins[4]);
                    let (y, window) = B1::framed_conv(x, w, gamma, window, taps, eps, code, has);
                    vec![y, window]
                }
                Kind::Route { eps, has, k, shares } => {
                    let [x, w, gamma] = [0, 1, 2].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    vec![B1::framed_route(x, w, gamma, eps, has, k, shares)]
                }
                Kind::Experts { eps, codes, has, out, k } => {
                    let [x, route, beside] = [0, 1, 2].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [w, w2] = [3, 4].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    vec![B1::framed_experts(x, w, w2, route, beside, eps, codes, has, out, k)]
                }
                Kind::Units { eps, codes, has, outs, k } => {
                    let [x, gamma, route, bias, bias2] = [0, 1, 2, 3, 4].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [g, u, g2, u2, owner] = [5, 6, 7, 8, 9].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    vec![B1::framed_units(x, gamma, route, bias, bias2, g, u, g2, u2, owner, eps, codes, has, outs, k)]
                }
                Kind::Sums { codes, has, out, split } => {
                    let [x, plus] = [0, 1].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [d, d2] = [2, 3].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    vec![B1::framed_sums(x, plus, d, d2, codes, has, out, split)]
                }
            };
            for (ir, t) in self.desc.outputs.iter().zip(outs) {
                handles.register_float_tensor::<B1>(&ir.id, t);
            }
        }
    }

    fn register<B: FusionBackend + FramedGpuOps, const N: usize>(
        client: &burn_fusion::Client<B::FusionRuntime>,
        name: &'static str,
        kind: Kind,
        inputs: &[TensorIr],
        shapes: [Shape; N],
    ) -> [FloatTensor<Fusion<B>>; N] {
        let outs = shapes.map(|s| TensorIr::uninit(client.create_empty_handle(), s, DType::F32));
        let desc = CustomOpIr::new(name, inputs, &outs);
        client
            .register(StreamId::current(), OperationIr::Custom(desc.clone()), Framed::<B> { desc, kind, _b: core::marker::PhantomData })
            .outputs()
    }

    impl<B: FusionBackend + FramedGpuOps> FramedGpuOps for Fusion<B> {
        fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, shares: u32) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), w.into_ir(), gamma.into_ir()];
            let [y] = register::<B, 1>(&client, "mummu_framed_route", Kind::Route { eps, has, k, shares }, &ins, [Shape::new([1, 2 * k])]);
            y
        }

        fn framed_experts(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            w2: IntTensor<Self>,
            route: FloatTensor<Self>,
            beside: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 2],
            has: u32,
            n_out: usize,
            k: usize,
        ) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), route.into_ir(), beside.into_ir(), w.into_ir(), w2.into_ir()];
            let rows = if has & super::PAIR != 0 { k } else { 1 };
            let [y] = register::<B, 1>(&client, "mummu_framed_experts", Kind::Experts { eps, codes, has, out: n_out, k }, &ins, [Shape::new([rows, n_out])]);
            y
        }

        fn framed_row(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            w2: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            plus: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 2],
            has: u32,
            n_out: usize,
        ) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), gamma.into_ir(), bias.into_ir(), plus.into_ir(), w.into_ir(), w2.into_ir()];
            let [y] = register::<B, 1>(&client, "mummu_framed_row", Kind::Row { eps, codes, has, out: n_out }, &ins, [Shape::new([1, n_out])]);
            y
        }

        fn framed_heads(
            x: FloatTensor<Self>,
            a: IntTensor<Self>,
            b: IntTensor<Self>,
            c: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            ba: FloatTensor<Self>,
            bb: FloatTensor<Self>,
            bc: FloatTensor<Self>,
            eps: f32,
            codes: [u32; 3],
            has: u32,
            outs: [usize; 3],
        ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>) {
            let client = x.client.clone();
            let ins = [x.into_ir(), gamma.into_ir(), ba.into_ir(), bb.into_ir(), bc.into_ir(), a.into_ir(), b.into_ir(), c.into_ir()];
            let [q, k, v] = register::<B, 3>(&client, "mummu_framed_heads", Kind::Heads { eps, codes, has, outs }, &ins, outs.map(|n| Shape::new([1, n])));
            (q, k, v)
        }

        fn framed_units(
            x: FloatTensor<Self>,
            gamma: FloatTensor<Self>,
            route: FloatTensor<Self>,
            bias: FloatTensor<Self>,
            bias2: FloatTensor<Self>,
            g: IntTensor<Self>,
            u: IntTensor<Self>,
            g2: IntTensor<Self>,
            u2: IntTensor<Self>,
            owner: IntTensor<Self>,
            eps: f32,
            codes: [u32; 4],
            has: u32,
            outs: [usize; 2],
            k: usize,
        ) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), gamma.into_ir(), route.into_ir(), bias.into_ir(), bias2.into_ir(), g.into_ir(), u.into_ir(), g2.into_ir(), u2.into_ir(), owner.into_ir()];
            let [y] = register::<B, 1>(&client, "mummu_framed_units", Kind::Units { eps, codes, has, outs, k }, &ins, [Shape::new([1, outs.iter().sum()])]);
            y
        }

        fn framed_sums(x: FloatTensor<Self>, plus: FloatTensor<Self>, d: IntTensor<Self>, d2: IntTensor<Self>, codes: [u32; 2], has: u32, n_out: usize, split: usize) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), plus.into_ir(), d.into_ir(), d2.into_ir()];
            let [y] = register::<B, 1>(&client, "mummu_framed_sums", Kind::Sums { codes, has, out: n_out, split }, &ins, [Shape::new([1, n_out])]);
            y
        }

        fn framed_conv(
            x: FloatTensor<Self>,
            w: IntTensor<Self>,
            gamma: FloatTensor<Self>,
            window: FloatTensor<Self>,
            taps: FloatTensor<Self>,
            eps: f32,
            code: u32,
            has: u32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let client = x.client.clone();
            let shapes = [Shape::new([1, window.shape[1]]), window.shape.clone()];
            let ins = [x.into_ir(), gamma.into_ir(), window.into_ir(), taps.into_ir(), w.into_ir()];
            let [y, window] = register::<B, 2>(&client, "mummu_framed_conv", Kind::Conv { eps, code, has }, &ins, shapes);
            (y, window)
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::nn::kquant::Kind;
    use crate::nn::kquant_gpu::tests::random_weight;
    use burn::tensor::TensorData;

    fn row(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0).collect()
    }

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    fn two(v: &[f32], d: &Device) -> Tensor<2> {
        Tensor::from_data(TensorData::new(v.to_vec(), [1, v.len()]), d)
    }

    /// `Σ` in f64, and what its rounding is bounded by.
    fn dot(w: &[f32], x: &[f64], r: usize) -> (f64, f64) {
        let terms = x.iter().zip(&w[r * x.len()..]).map(|(x, w)| x * f64::from(*w));
        terms.fold((0.0, 0.0), |(s, m), t| (s + t, m + t.abs()))
    }

    fn near(what: &str, got: &[f32], want: &[(f64, f64)]) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, (w, by))) in got.iter().zip(want).enumerate() {
            assert!((f64::from(*g) - w).abs() <= 2e-5 * by.max(1.0), "{what} [{i}]: {g} for {w} (terms {by})");
        }
    }

    /// A routed layer over stacked experts, framed and by the kernels it
    /// stands for, on routers of 8 and 40 experts.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_framed_experts_match_their_parts() {
        use crate::nn::kquant_gpu::{moe_route, moe_swiglu, rms_norm};
        let device = crate::backend::cuda_device();
        let (inp, inner) = (512usize, 256usize);
        let mut norm = crate::nn::rms_norm(inp, 1e-5, &device);
        norm.gamma = Param::from_tensor(Tensor::<1>::from_data(TensorData::new(row(inp, 5).iter().map(|v| v + 1.5).collect::<Vec<_>>(), [inp]), &device));
        let (x, plus) = (two(&row(inp, 1), &device), two(&row(inp, 9), &device));
        for (ne, k, shares) in [(8usize, 2usize, crate::nn::Shares::Renormalized), (40, 8, crate::nn::Shares::Scores), (16, 16, crate::nn::Shares::Ones)] {
            let bank = |out: usize, inp: usize, kind: Kind, seed: usize| {
                let ws: Vec<_> = (0..ne).map(|e| random_weight(kind, out, inp, (seed + e) as u64)).collect();
                GpuBank::upload(&ws.iter().collect::<Vec<_>>(), &device).expect("lands")
            };
            let (g, u, d) = (bank(inner, inp, Kind::Q4K, 100), bank(inner, inp, Kind::Q6K, 200), bank(inp, inner, Kind::Q5K, 300));
            // Logits as far apart as a trained router's: at hundreds the
            // softmax makes the sums' own rounding visible.
            let rw: Vec<f32> = row(inp * ne, 21).iter().map(|v| v / 16.0).collect();
            let router = crate::nn::linear_from(Tensor::from_data(TensorData::new(rw.clone(), [inp, ne]), &device), None);
            for n in [Some(&norm), None] {
                let nx = n.map_or_else(|| x.clone(), |n| rms_norm(n, x.clone()));
                // Summed in f64: a matmul on the card may round to f16.
                let nh = host(nx.clone());
                let logits: Vec<f32> = (0..ne).map(|e| (0..inp).map(|i| f64::from(nh[i]) * f64::from(rw[i * ne + e])).sum::<f64>() as f32).collect();
                let route = moe_route(two(&logits, &device), k, shares, crate::nn::Score::Softmax, None);
                // The norm ahead has nothing to do with the activation.
                for act in if n.is_some() { &[Activation::Silu, Activation::GeluTanh][..] } else { &[Activation::GeluTanh] }.iter().copied() {
                let choice = crate::nn::Choice::Router { router: &router, k, shares, score: crate::nn::Score::Softmax, bias: None };
                let want = host(moe_swiglu(&g, &u, &d, act, nx.clone(), &route, k).expect("shapes") + plus.clone());
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                for c in [[1u32, 1u32], [4, 2], [8, 4], [2, 4]].into_iter().flat_map(|[r, u]| (0..4).map(move |how| [r, u, how | (3 * how) << 8])).map(Some).chain([None]) {
                    // `None`: whichever wins the race.
                    *cube_impl::FORCE.lock().unwrap() = c;
                    let got = experts(choice.clone(), [&g, &u, &d], act, x.clone(), Around { norm: n, plus: Some(plus.clone()) }).map(host);
                    // The same, chosen before.
                    let made = experts(crate::nn::Choice::Made(&route), [&g, &u, &d], act, x.clone(), Around { norm: n, plus: Some(plus.clone()) }).map(host).expect("shapes");
                    assert!(made.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-4 * scale), "{ne} experts, chosen before");
                    *cube_impl::FORCE.lock().unwrap() = None;
                    for (i, (a, b)) in got.expect("shapes").iter().zip(&want).enumerate() {
                        assert!((a - b).abs() <= 1e-4 * scale, "{ne} experts {act:?} {c:?} [{i}]: {a} for {b}");
                    }
                }
                // Nothing is checked on the card: a choice over NaNs has to
                // stay inside the banks.
                let nan = two(&vec![f32::NAN; inp], &device);
                *cube_impl::FORCE.lock().unwrap() = Some([4, 2, 1]);
                let got = host(experts(choice, [&g, &u, &d], act, nan, Around { norm: n, plus: Some(plus.clone()) }).expect("shapes"));
                *cube_impl::FORCE.lock().unwrap() = None;
                assert!(got.iter().all(|v| v.is_nan()));
                }
            }
        }
    }

    /// Every launch, the norm inside and apart, against f64 on the host: a
    /// row with bias and residual, the gates and `down`, three products of
    /// unequal widths and kinds, and three steps of a convolution with the
    /// window they leave.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_framed_products_match_their_parts() {
        let device = crate::backend::cuda_device();
        let inp = 768usize;
        let mut norm = crate::nn::rms_norm(inp, 1e-5, &device);
        let gamma: Vec<f32> = row(inp, 5).iter().map(|v| v + 1.5).collect();
        norm.gamma = Param::from_tensor(Tensor::<1>::from_data(TensorData::new(gamma.clone(), [inp]), &device));
        let x = row(inp, 1);
        let rms = (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / inp as f64 + 1e-5).sqrt();
        let normed: Vec<f64> = x.iter().zip(&gamma).map(|(x, g)| f64::from(*x) / rms * f64::from(*g)).collect();
        let raw: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        let lin = |kind: Kind, out: usize, inp: usize, seed: u64, bias: bool| {
            let w = random_weight(kind, out, inp, seed);
            let b = bias.then(|| row(out, seed as usize));
            let l = Linear {
                weight: crate::nn::kquant::param(w.clone(), &device, &format!("framed-{seed}")),
                bias: b.clone().map(|b| Param::from_tensor(Tensor::<1>::from_data(TensorData::new(b, [out]), &device))),
            };
            (l, w.dequantize_out_in(), b.unwrap_or_else(|| vec![0.0; out]))
        };
        let configs: Vec<_> = [[1u32, 1u32], [4, 2], [8, 4], [2, 4]].into_iter().flat_map(|[r, u]| (0..4).map(move |how| [r, u, how])).collect();
        for (i, kind) in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80, Kind::Q40, Kind::Q50, Kind::Mxfp4].into_iter().enumerate() {
            let s = 10 * i as u64;
            let out = 72usize;
            let (l, w, b) = lin(kind, out, inp, 1 + s, true);
            let plus = row(out, 9);
            let (g, gw, _) = lin(kind, out * 32, inp, 2 + s, false);
            let (u, uw, _) = lin(Kind::Q4K, out * 32, inp, 3 + s, false);
            let (dn, dw, _) = lin(kind, out, out * 32, 4 + s, false);
            let (q, qw, qb) = lin(Kind::Q6K, 96, inp, 5 + s, true);
            let (k, kw, kb) = lin(kind, 24, inp, 6 + s, false);
            let (v, vw, vb) = lin(Kind::Q4K, 40, inp, 7 + s, true);
            let (ip, iw, _) = lin(kind, 3 * out, inp, 8 + s, false);
            assert!(all_fit(&[&q.weight, &k.weight, &v.weight], &device) && !all_fit(&[&q.weight, &dn.weight], &device));
            let taps = row(out * 3, 12);
            for c in &configs {
                *cube_impl::FORCE.lock().unwrap() = Some(*c);
                let what = |s: &str| format!("{kind:?} {c:?} {s}");
                for (n, xs) in [(Some(&norm), &normed), (None, &raw)] {
                    let got = host(linear(&l, two(&x, &device), n, Some(two(&plus, &device))));
                    let want: Vec<_> = (0..out).map(|r| dot(&w, xs, r)).zip(b.iter().zip(&plus)).map(|((y, m), (b, p))| (y + f64::from(*b) + f64::from(*p), m)).collect();
                    near(&what("row"), &got, &want);

                    let mut window = row(2 * out, 13);
                    let mut wt = Tensor::<3>::from_data(TensorData::new(window.clone(), [1, out, 2]), &device);
                    assert!(conv_fits(&ip, &wt));
                    for step in 0..3 {
                        let tt = Tensor::<3>::from_data(TensorData::new(taps.clone(), [out, 1, 3]), &device);
                        let (y, rolled) = conv(&ip, two(&x, &device), n, wt, tt);
                        wt = rolled;
                        let bcx: Vec<_> = (0..3 * out).map(|r| dot(&iw, xs, r)).collect();
                        let want: Vec<_> = (0..out)
                            .map(|d| {
                                let new = bcx[d].0 * bcx[d + 2 * out].0;
                                let full = [f64::from(window[2 * d]), f64::from(window[2 * d + 1]), new];
                                let sum: f64 = full.iter().zip(&taps[3 * d..]).map(|(a, t)| a * f64::from(*t)).sum();
                                window[2 * d] = window[2 * d + 1];
                                window[2 * d + 1] = new as f32;
                                let by = [d, d + out, d + 2 * out].map(|r| bcx[r].1.max(1.0));
                                (sum * bcx[d + out].0, 4.0 * by[0] * by[1] * by[2])
                            })
                            .collect();
                        near(&what(&format!("conv step {step}")), &host(y), &want);
                    }
                    let bound: Vec<_> = window.iter().map(|w| (f64::from(*w), 1e2 * f64::from(w.abs()) + 1e3)).collect();
                    near(&what("window"), &host(wt), &bound);
                }
                let act = if i % 2 == 0 { Activation::Silu } else { Activation::GeluTanh };
                let gate = |g: f64| if act == Activation::Silu { g / (1.0 + (-g).exp()) } else { 0.5 * g * (1.0 + (f64::from(crate::nn::GELU_TANH) * (g + 0.044_715 * g * g * g)).tanh()) };
                let mid: Vec<f64> = (0..out * 32).map(|r| gate(dot(&gw, &normed, r).0) * dot(&uw, &normed, r).0).collect();
                let want: Vec<_> = (0..out).map(|r| dot(&dw, &mid, r)).zip(&plus).map(|((y, m), p)| (y + f64::from(*p), 20.0 * m)).collect();
                near(&what("swiglu"), &host(swiglu([&g.weight, &u.weight, &dn.weight], act, two(&x, &device), Some(&norm), Some(two(&plus, &device)))), &want);

                let got = linear3([&q, &k, &v], &two(&x, &device), &norm).expect("all three fit").map(host);
                for (y, (w, b)) in got.iter().zip([(&qw, &qb), (&kw, &kb), (&vw, &vb)]) {
                    let want: Vec<_> = (0..y.len()).map(|r| dot(w, &normed, r)).zip(b.iter()).map(|((y, m), b)| (y + f64::from(*b), m)).collect();
                    near(&what("heads"), y, &want);
                }
                *cube_impl::FORCE.lock().unwrap() = None;
            }
        }
    }
}
