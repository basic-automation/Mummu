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

/// A routed layer's experts on one card for a decode row `x [1, in]`:
/// `plus + Σ weight · expert(n)` over the top `k` that `router` picks for
/// `n = norm(x)` ([`super::kquant_gpu::moe_route`],
/// [`super::kquant_gpu::moe_swiglu`]). `banks`: gate, up and down of every
/// expert. `None` where the shapes do not fit.
#[must_use]
pub fn experts(router: &Linear, banks: [&GpuBank; 3], x: Tensor<2>, k: usize, renorm: bool, around: Around<'_>) -> Option<Tensor<2>> {
    let [g, u, d] = banks.map(GpuBank::parts);
    let inp = x.dims()[1];
    if !one_f32_row(&x) || (g.2, g.3) != (u.2, u.3) || d.3 != g.2 || g.3 != inp {
        return None;
    }
    let w = router.weight.val();
    let whole = super::kquant::site(&router.weight.id).is_none() && router.bias.is_none() && w.dtype() == DType::F32 && w.device() == x.device();
    let (gamma, eps) = gamma_of(around.norm, inp).unzip();
    let eps = eps.unwrap_or(0.0);
    let ([gamma, ..], has) = frame(&x, gamma, None, None);
    let route = if whole {
        Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_route(
            x.clone().into_dispatch(),
            w.into_dispatch(),
            gamma.clone().into_dispatch(),
            eps,
            has,
            k,
            renorm,
        ))
    } else {
        super::kquant_gpu::moe_route(linear(router, x.clone(), around.norm, None), k, renorm)
    };
    let acts = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FramedGpuOps>::framed_experts(
        x.clone().into_dispatch(),
        g.0.into_dispatch(),
        u.0.into_dispatch(),
        route.clone().into_dispatch(),
        gamma.into_dispatch(),
        eps,
        [g.1, u.1],
        has | PAIR,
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
    /// [in, experts]` f32.
    #[allow(clippy::too_many_arguments)]
    fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, renorm: bool) -> FloatTensor<Self>;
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
    use super::{BIAS, FramedGpuOps, NORM, PAIR, PLUS, TANH};
    use crate::nn::GELU_TANH;
    use crate::nn::kquant_gpu::{KQuantGpuOps, block_values, block_words, cube_impl::decode};
    use crate::nn::launch::{self, Like};
    use crate::nn::step_gpu::cube_impl::{launch_conv_step, owned};
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device, tensor::CubeTensor};
    use cubecl::prelude::*;

    /// What a product does with `gamma`: nothing, scale `x` by it and sum the
    /// squares, or scale alone (a second product over the same `x`).
    const PLAIN: u32 = 0;
    const SQUARES: u32 = 1;
    const SCALED: u32 = 2;

    /// This lane's share of `x · w[row]` over `un` steps of blocks from `b`
    /// on, every load of them (weights, `x`, `gamma`) before the first
    /// multiply. `N`: floats per load of `x` and `gamma`; every decoded run
    /// of 4 values starts at a multiple of 4. `tail`: some of them lie past
    /// the row's `nb` blocks and count nothing; the row's last is read there.
    #[cube]
    #[allow(clippy::too_many_arguments)]
    fn blocks<N: Size>(
        w: &Tensor<u32>,
        x: &Tensor<Vector<f32, N>>,
        gamma: &Tensor<Vector<f32, N>>,
        row_w: usize,
        xrow: usize,
        b: usize,
        nb: usize,
        sq: &mut Array<f32>,
        #[comptime] code: u32,
        #[comptime] un: u32,
        #[comptime] norm: u32,
        #[comptime] tail: bool,
    ) -> f32 {
        let bw = comptime!(block_words(code));
        let bv = comptime!(block_values(code));
        let nv = comptime!(if code == 3 { 4usize } else { 8usize });
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if code == 3 { 8usize } else { 32usize });
        let vs = N::value();
        let t = usize::cast_from(UNIT_POS_X) % lpb;
        let all = comptime!(un as usize * if code == 3 { 4usize } else { 8usize });
        let mut vals = Array::<f32>::new(all);
        let mut xs = Array::<f32>::new(all);
        let mut gs = Array::<f32>::new(all);
        #[unroll]
        for u in 0..comptime!(un as usize) {
            let mut bb = b + u * bps;
            let mut counts = 1.0f32;
            if comptime!(tail) {
                counts = select(bb < nb, 1.0f32, 0.0f32);
                bb = usize::min(bb, nb - 1);
            }
            let mut v = Array::<f32>::new(nv);
            let mut pos = Array::<usize>::new(nv);
            decode(w, row_w + bb * bw, t, &mut v, &mut pos, code);
            #[unroll]
            for g in 0..comptime!(nv / 4) {
                let at = bb * bv + pos[4 * g];
                let base = xrow + at;
                if comptime!(vs == 4) {
                    let xv = x[base / 4];
                    #[unroll]
                    for i in 0..4usize {
                        xs[u * nv + 4 * g + i] = xv.extract(i);
                    }
                    if comptime!(norm != PLAIN) {
                        let gv = gamma[at / 4];
                        #[unroll]
                        for i in 0..4usize {
                            gs[u * nv + 4 * g + i] = gv.extract(i);
                        }
                    }
                } else {
                    #[unroll]
                    for i in 0..4usize {
                        xs[u * nv + 4 * g + i] = x[base + i].extract(0usize);
                        if comptime!(norm != PLAIN) {
                            gs[u * nv + 4 * g + i] = gamma[at + i].extract(0usize);
                        }
                    }
                }
            }
            #[unroll]
            for i in 0..nv {
                vals[u * nv + i] = v[i];
                if comptime!(tail) {
                    xs[u * nv + i] *= counts;
                }
            }
        }
        let mut acc = 0.0f32;
        #[unroll]
        for i in 0..all {
            let mut v = xs[i];
            if comptime!(norm == SQUARES) {
                sq[0] += v * v;
            }
            if comptime!(norm != PLAIN) {
                v *= gs[i];
            }
            acc += vals[i] * v;
        }
        acc
    }

    /// `x · w[row]` for the row of `x` at `xrow`, in every lane of the plane
    /// that sums it. `inp` values of `x`, `pitch` words from one row of `w`
    /// to the next.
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
        let lpb = comptime!(if code == 3 { 8usize } else { 32usize });
        let bps = comptime!(32 / if code == 3 { 8usize } else { 32usize });
        let un = comptime!(unroll as usize);
        let nb = usize::cast_from(inp) / comptime!(block_values(code));
        let row_w = row * usize::cast_from(pitch);
        let mut acc = 0.0f32;
        let mut b = usize::cast_from(UNIT_POS_X) / lpb;
        while b + (un - 1) * bps < nb {
            acc += blocks::<N>(w, x, gamma, row_w, xrow, b, nb, sq, code, unroll, norm, false);
            b += un * bps;
        }
        // What is left in one more step: block by block each would wait for
        // the card's memory in turn.
        if comptime!(unroll > 1) {
            if b < nb {
                acc += blocks::<N>(w, x, gamma, row_w, xrow, b, nb, sq, code, unroll, norm, true);
            }
        }
        plane_sum(acc)
    }

    /// The gate's activation.
    #[cube]
    fn act(y: f32, #[comptime] has: u32) -> f32 {
        let mut a = 0.0f32;
        if comptime!(has & TANH != 0) {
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
            let mut y = dot::<N>(w, x, gamma, row, 0usize, inp, pitch, &mut sq, comptime!(codes[0]), unroll, comptime!(if has & NORM != 0 { SQUARES } else { PLAIN }));
            let mut by = 1.0f32;
            if comptime!(has & NORM != 0) {
                by = rms(&sq, inp, eps);
                y /= by;
            }
            if comptime!(has & PAIR != 0) {
                let mut up = dot::<N>(w2, x, gamma, row, 0usize, inp, pitch2, &mut sq, comptime!(codes[1]), unroll, comptime!(if has & NORM != 0 { SCALED } else { PLAIN }));
                if comptime!(has & NORM != 0) {
                    up /= by;
                }
                y = act(y, has) * up;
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
            let tb = d * comptime!(past as usize + 1);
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
                let mut y = dot::<N>(w, x, gamma, at, 0usize, inp, pitch, &mut sq, comptime!(codes[0]), unroll, comptime!(if has & NORM != 0 { SQUARES } else { PLAIN }));
                let mut up = dot::<N>(w2, x, gamma, at, 0usize, inp, pitch2, &mut sq, comptime!(codes[1]), unroll, comptime!(if has & NORM != 0 { SCALED } else { PLAIN }));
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
                let mut y = 0.0f32;
                #[unroll]
                for s in 0..kk {
                    let at = usize::cast_from(u32::min(u32::cast_from(route[kk + s]), last)) * n + row;
                    y += route[s] * dot::<N>(w, x, gamma, at, s * usize::cast_from(inp), inp, pitch, &mut sq, comptime!(codes[0]), unroll, PLAIN);
                }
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
    fn route_pick_kernel(part: &Tensor<f32>, out: &mut Tensor<f32>, eps: f32, inp: u32, of: u32, #[comptime] ne: u32, #[comptime] k: u32, #[comptime] renorm: bool, #[comptime] has: u32) {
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
                p[i] = y / by;
                i += 32;
            }
        }
        // Each of its lanes owns experts lane, lane + 32, …
        if plane == 0 {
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
                    if comptime!(renorm) {
                        v /= kept;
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
        codes: [u32; 3],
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
        /// The router is `w[0]`.
        Route { k: u32, renorm: bool },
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
                Kind::Row | Kind::Experts { .. } | Kind::Route { .. } => {
                    it.has &= !NORM;
                    it.whole(c);
                }
                Kind::Heads => {
                    let [a, b, d] = [0, 1, 2].map(|i| self.w[i].clone());
                    let [ba, bb, bc] = [0, 1, 2].map(|i| self.aux[i].clone());
                    let ws = [a, b, d, ba, bb, bc];
                    let outs = [0, 1, 2].map(|i| self.outs[i].clone());
                    crate::nn::kquant_gpu::cube_impl::launch_heads(&it.x, &ws, &outs, self.codes, self.has, c[0], c[1], c[2] & VEC4 != 0);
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
                    launch_conv_step(&bcx, &step.0, &step.1, &step.2);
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
            let words = |i: usize, rows: usize| {
                let (blocks, len) = (block_values(codes[i]), block_words(codes[i]));
                let [have, row] = w[i].meta.shape().dims::<2>();
                assert!(have >= rows && inp % blocks == 0 && row >= inp / blocks * len, "weight {i}: {have} rows of {row} words for {rows} of {inp} values");
            };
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
                        *codes,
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
                        outs[1].meta.shape()[2] as u32,
                        codes[0],
                        *has,
                        c[0],
                        c[1],
                    )
                },
                Kind::Experts { k } => {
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
                Kind::Route { k, renorm } => {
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
                            renorm,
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
                Kind::Row => ("framed-row-v5", 0),
                Kind::Heads => ("framed-heads-v5", 0),
                Kind::Conv => ("framed-conv-v5", self.outs[1].meta.shape()[2]),
                Kind::Experts { k } => ("framed-experts-v5", k as usize),
                Kind::Route { k, .. } => ("framed-route-v6", self.w[0].meta.shape()[1] * 1024 + k as usize),
            };
            let out = |i: usize| self.outs.get(i).filter(|_| self.kind != Kind::Conv || i == 0).map_or(0, |o| o.meta.shape()[1]);
            let codes = self.codes.iter().enumerate().map(|(i, c)| c << (4 * i)).sum::<u32>() as usize;
            launch::Shape { kernel, device: format!("{:?}", self.x.device), dims: [out(0), out(1), out(2), self.x.meta.shape()[1], codes, self.has as usize, extra, 0] }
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
                let all = [1u32, 2, 4, 8].into_iter().flat_map(|rows| [1u32, 2, 4, 8].map(|un| (rows, un)));
                let all = all.flat_map(|(rows, un)| hows.iter().map(move |&how| [rows, un, how]));
                let best = t.fastest_queued(client, all, &|c| run(c))?;
                let [rows, un, how] = best.0;
                eprintln!(
                    "[mummu] {name} {what:?}: {rows} rows/workgroup x {un} blocks/step, x{} loads, {}, spread {} at {:.3} ms",
                    if how & VEC4 != 0 { 4 } else { 1 },
                    if how & APART != 0 { "in parts" } else { "in one" },
                    spread(best.0),
                    best.1
                );
                Some(best)
            };
            // The race writes a window of its own.
            let trial = std::cell::OnceCell::new();
            let run = |c: Config| {
                trial
                    .get_or_init(|| {
                        let mut it = self.clone();
                        if self.kind == Kind::Conv {
                            it.outs[1] = self.outs[1].copy();
                        }
                        it
                    })
                    .run(c);
            };
            let client = self.x.client.clone();
            let (c, _) = launch::pick(&shape, move || [4, 2, if route { VEC4 | (32 << SPREAD_SHIFT) } else { VEC4 }], &|t| race(&client, t, &run), || {
                // The route says which experts are read: a real one.
                let route_of: Vec<_> = self.aux.iter().filter(|_| matches!(self.kind, Kind::Experts { .. })).cloned().collect();
                let aux = &self.aux[route_of.len()..];
                let like: Vec<_> = [&self.x, &self.gamma].into_iter().chain(&self.w).chain(aux).chain(&self.outs).map(Like::new).collect();
                let bytes = like.iter().map(Like::bytes).sum();
                // Only the shapes are kept: a waiting race holds no weight.
                let (kind, eps, codes, has) = (self.kind, self.eps, self.codes, self.has);
                let n = [self.w.len(), aux.len(), self.outs.len()];
                let client = self.x.client.clone();
                launch::Later {
                    bytes,
                    long: false,
                    race: Box::new(move |t| {
                        let mut made = like.iter().map(Like::make);
                        let mut some = |n: usize| made.by_ref().take(n).collect::<Vec<_>>();
                        let mut one = || some(1).remove(0);
                        let (x, gamma) = (one(), one());
                        let [w, aux, outs] = n.map(|n| some(n));
                        let it = Launch { kind, x, gamma, w, aux: route_of.iter().cloned().chain(aux).collect(), outs, eps, codes, has };
                        race(&client, t, &|c| it.run(c))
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
            let it = Launch { kind: Kind::Row, x, gamma, w: vec![w, w2], aux: vec![bias, plus], outs: vec![out], eps, codes: [codes[0], codes[1], 0], has };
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
            let it = Launch { kind: Kind::Heads, x, gamma, w: vec![a, b, c], aux: vec![ba, bb, bc], outs: outs.to_vec(), eps, codes, has };
            it.go();
            let [q, k, v] = outs;
            (q, k, v)
        }

        fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, renorm: bool) -> FloatTensor<Self> {
            let [x, w, gamma] = [x, w, gamma].map(into_contiguous);
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, 2 * k]));
            let kind = Kind::Route { k: k as u32, renorm };
            Launch { kind, x, gamma, w: vec![w], aux: vec![], outs: vec![out.clone()], eps, codes: [0; 3], has }.go();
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
            Launch { kind, x, gamma: beside, w: vec![w, w2], aux: vec![route], outs: vec![out.clone()], eps, codes: [codes[0], codes[1], 0], has }.go();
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
            let [x, gamma, taps] = [x, gamma, taps].map(into_contiguous);
            let n = window.meta.shape()[1];
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([1, n]));
            let it = Launch { kind: Kind::Conv, x, gamma, w: vec![w], aux: vec![taps], outs: vec![out.clone(), window.clone()], eps, codes: [code, 0, 0], has };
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
        Route { eps: f32, has: u32, k: usize, renorm: bool },
        Experts { eps: f32, codes: [u32; 2], has: u32, out: usize, k: usize },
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
                Kind::Route { eps, has, k, renorm } => {
                    let [x, w, gamma] = [0, 1, 2].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    vec![B1::framed_route(x, w, gamma, eps, has, k, renorm)]
                }
                Kind::Experts { eps, codes, has, out, k } => {
                    let [x, route, beside] = [0, 1, 2].map(|i| handles.get_float_tensor::<B1>(&ins[i]));
                    let [w, w2] = [3, 4].map(|i| handles.get_int_tensor::<B1>(&ins[i]));
                    vec![B1::framed_experts(x, w, w2, route, beside, eps, codes, has, out, k)]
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
        fn framed_route(x: FloatTensor<Self>, w: FloatTensor<Self>, gamma: FloatTensor<Self>, eps: f32, has: u32, k: usize, renorm: bool) -> FloatTensor<Self> {
            let client = x.client.clone();
            let ins = [x.into_ir(), w.into_ir(), gamma.into_ir()];
            let [y] = register::<B, 1>(&client, "mummu_framed_route", Kind::Route { eps, has, k, renorm }, &ins, [Shape::new([1, 2 * k])]);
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
        for (ne, k, renorm) in [(8usize, 2usize, true), (40, 8, false)] {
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
                let route = moe_route(two(&logits, &device), k, renorm);
                let want = host(moe_swiglu(&g, &u, &d, nx, &route, k).expect("shapes") + plus.clone());
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                for c in [[1u32, 1u32], [4, 2], [8, 4], [2, 8]].into_iter().flat_map(|[r, u]| (0..4).map(move |how| [r, u, how | (3 * how) << 8])) {
                    *cube_impl::FORCE.lock().unwrap() = Some(c);
                    let got = experts(&router, [&g, &u, &d], x.clone(), k, renorm, Around { norm: n, plus: Some(plus.clone()) }).map(host);
                    *cube_impl::FORCE.lock().unwrap() = None;
                    for (i, (a, b)) in got.expect("shapes").iter().zip(&want).enumerate() {
                        assert!((a - b).abs() <= 1e-4 * scale, "{ne} experts {c:?} [{i}]: {a} for {b}");
                    }
                }
                // Nothing is checked on the card: a choice over NaNs has to
                // stay inside the banks.
                let nan = two(&vec![f32::NAN; inp], &device);
                *cube_impl::FORCE.lock().unwrap() = Some([4, 2, 1]);
                let got = host(experts(&router, [&g, &u, &d], nan, k, renorm, Around { norm: n, plus: Some(plus.clone()) }).expect("shapes"));
                *cube_impl::FORCE.lock().unwrap() = None;
                assert!(got.iter().all(|v| v.is_nan()));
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
        let configs: Vec<_> = [[1u32, 1u32], [4, 2], [8, 4], [2, 8]].into_iter().flat_map(|[r, u]| (0..4).map(move |how| [r, u, how])).collect();
        for (i, kind) in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q80].into_iter().enumerate() {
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
