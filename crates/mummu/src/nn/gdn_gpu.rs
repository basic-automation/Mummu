//! The `DeltaNet` recurrence on the accelerator, in one launch.
//!
//! Token `τ` updates a head's memory `S[i, j]` (key dim `i`, value dim `j`)
//! and reads it ([`super::gdn::gdn_recurrence_sequential`]). Column `j` never
//! meets another one: its next values need only its own, the head's `k`, `q`,
//! decay and gate, and `v[j]`. So a plane walks the tokens with one column in
//! its registers, and thousands of columns walk at once: the sequential form
//! itself, in the order it is defined in, for a prompt and for a step alike.
//!
//! As tensor ops the same span is a chain of launches: about 9 a token one
//! by one, about 56 per 64 tokens in the chunkwise form
//! ([`super::gdn::gdn_recurrence_chunked`]), for each of a model's layers.

use burn::backend::Backend;
use burn::backend::backend_extension;
use burn::backend::tensor::FloatTensor;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::tensor::{DType, Tensor};

use super::gdn::RecurrenceInputs;

/// Lanes of a plane; a head's width is a multiple of it.
const LANES: usize = 32;
/// Most key dims a lane keeps (vectors of up to 16 floats).
const MOST: usize = 16;

/// Does [`recurrence`] take these inputs and this state?
#[must_use]
pub(crate) fn supported(inputs: &RecurrenceInputs<'_>, state: &Tensor<4>) -> bool {
    let ds = inputs.q.dims()[3];
    let per_lane = ds / LANES;
    super::kquant_gpu::supported(&state.device())
        && !super::refarith::enabled()
        && ds.is_multiple_of(LANES)
        && per_lane.is_power_of_two()
        && per_lane <= MOST
        && [inputs.q.dtype(), inputs.k.dtype(), inputs.v.dtype(), inputs.g.dtype(), inputs.beta.dtype(), state.dtype()] == [DType::F32; 6]
}

/// The recurrence over the inputs' `t` tokens from `state [slots, hv, ds,
/// ds]`, the first `b` slots of it: the outputs `[b, hv, t, ds]` and the
/// state after them, written in place when nobody else holds it. Only where
/// [`supported`].
#[must_use]
pub(crate) fn recurrence(inputs: &RecurrenceInputs<'_>, state: Tensor<4>, scale: f32) -> (Tensor<4>, Tensor<4>) {
    debug_assert!(inputs.q.dims()[0] <= state.dims()[0], "recurrence: more sequences than states");
    let (out, state) = <burn::backend::Dispatch as GdnGpuOps>::gdn_recurrence(
        inputs.q.clone().into_dispatch(),
        inputs.k.clone().into_dispatch(),
        inputs.v.clone().into_dispatch(),
        inputs.g.clone().into_dispatch(),
        inputs.beta.clone().into_dispatch(),
        state.into_dispatch(),
        scale,
    );
    (Tensor::from_dispatch(out), Tensor::from_dispatch(state))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The recurrence's one op.
pub trait GdnGpuOps: Backend {
    /// See [`recurrence`]: `q`, `k`, `v [b, hv, t, ds]`, `g`, `beta
    /// [b, t, hv]`, `state [slots, hv, ds, ds]`.
    fn gdn_recurrence(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        v: FloatTensor<Self>,
        g: FloatTensor<Self>,
        beta: FloatTensor<Self>,
        state: FloatTensor<Self>,
        scale: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::{GdnGpuOps, LANES};
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device, tensor::CubeTensor};
    use cubecl::prelude::*;

    /// Planes in a workgroup: neighbours read the same rows of `q` and `k`,
    /// which their core then fetches once.
    const PLANES: u32 = 8;

    /// One plane per column of a head's memory, a lane holding `N = ds / 32`
    /// consecutive key dims of it.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn recurrence_kernel<N: Size>(
        q: &Tensor<Vector<f32, N>>,
        k: &Tensor<Vector<f32, N>>,
        v: &Tensor<f32>,
        g: &Tensor<f32>,
        beta: &Tensor<f32>,
        state: &mut Tensor<f32>,
        out: &mut Tensor<f32>,
        scale: f32,
        tokens: u32,
        #[comptime] width: u32,
    ) {
        let w = comptime!(width as usize);
        let lane = usize::cast_from(UNIT_POS_X);
        let ds = out.shape(3);
        let hv = out.shape(1);
        let column = usize::cast_from(CUBE_POS_X) * comptime!(PLANES as usize) + usize::cast_from(UNIT_POS_Y);
        let j = column % ds;
        let head = usize::cast_from(CUBE_POS_Y) % hv;
        let slot = usize::cast_from(CUBE_POS_Y) / hv;
        if column < ds {
            let d0 = lane * w;
            let (srow, orow) = (state.stride(2), out.stride(2));
            let sb = slot * state.stride(0) + head * state.stride(1) + j;
            let mut s = Vector::<f32, N>::empty();
            #[unroll]
            for i in 0..w {
                s.insert(i, state[sb + (d0 + i) * srow]);
            }
            let qb = slot * q.stride(0) + head * q.stride(1) + d0;
            let kb = slot * k.stride(0) + head * k.stride(1) + d0;
            let vb = slot * v.stride(0) + head * v.stride(1) + j;
            let ob = slot * out.stride(0) + head * out.stride(1) + j;
            let gb = slot * g.stride(0) + head * g.stride(2);
            let bb = slot * beta.stride(0) + head * beta.stride(2);
            for t in 0..usize::cast_from(tokens) {
                let kt = k[(kb + t * k.stride(2)) / w];
                let qt = q[(qb + t * q.stride(2)) / w];
                s *= Vector::new(f32::exp(g[gb + t * g.stride(1)]));
                let sk = s * kt;
                let mut part = 0.0f32;
                #[unroll]
                for i in 0..w {
                    part += sk.extract(i);
                }
                let d = (v[vb + t * v.stride(2)] - plane_sum(part)) * beta[bb + t * beta.stride(1)];
                s += kt * Vector::new(d);
                let sq = s * qt;
                let mut part = 0.0f32;
                #[unroll]
                for i in 0..w {
                    part += sq.extract(i);
                }
                let y = plane_sum(part);
                if lane == 0 {
                    out[ob + t * orow] = y * scale;
                }
            }
            #[unroll]
            for i in 0..w {
                state[sb + (d0 + i) * srow] = s.extract(i);
            }
        }
    }

    /// `t` with its rows of `ds` floats whole and next to each other.
    fn rows<R: CubeRuntime>(t: CubeTensor<R>) -> CubeTensor<R> {
        if t.meta.strides()[3] == 1 { t } else { into_contiguous(t) }
    }

    impl<R: CubeRuntime> GdnGpuOps for CubeBackend<R> {
        fn gdn_recurrence(
            q: FloatTensor<Self>,
            k: FloatTensor<Self>,
            v: FloatTensor<Self>,
            g: FloatTensor<Self>,
            beta: FloatTensor<Self>,
            state: FloatTensor<Self>,
            scale: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let (q, k, v) = (rows(q), rows(k), rows(v));
            let state = if state.can_mut() && state.is_nonoverlapping() { state } else { state.copy() };
            let [b, hv, t, ds] = q.meta.shape().dims::<4>();
            let client = q.client.clone();
            let out = empty_device::<R, f32>(client.clone(), q.device.clone(), Shape::new([b, hv, t, ds]));
            let fit = |n: usize| u32::try_from(n).expect("a recurrence's sizes fit u32");
            recurrence_kernel::launch::<R>(
                &client,
                CubeCount::Static(fit(ds).div_ceil(PLANES), fit(b * hv), 1),
                CubeDim::new_2d(LANES as u32, PLANES),
                ds / LANES,
                q.into_tensor_arg(),
                k.into_tensor_arg(),
                v.into_tensor_arg(),
                g.into_tensor_arg(),
                beta.into_tensor_arg(),
                state.clone().into_tensor_arg(),
                out.clone().into_tensor_arg(),
                scale,
                fit(t),
                fit(ds / LANES),
            );
            (out, state)
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::GdnGpuOps;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::DType;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Span<B> {
        desc: CustomOpIr,
        scale: f32,
        _b: core::marker::PhantomData<B>,
    }

    impl<B1: FusionBackend + GdnGpuOps> Operation<B1::FusionRuntime> for Span<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let mut f = |i: usize| handles.get_float_tensor::<B1>(&self.desc.inputs[i]);
            let (q, k, v, g, beta, state) = (f(0), f(1), f(2), f(3), f(4), f(5));
            let (out, state) = B1::gdn_recurrence(q, k, v, g, beta, state, self.scale);
            handles.register_float_tensor::<B1>(&self.desc.outputs[0].id, out);
            handles.register_float_tensor::<B1>(&self.desc.outputs[1].id, state);
        }
    }

    impl<B: FusionBackend + GdnGpuOps> GdnGpuOps for Fusion<B> {
        fn gdn_recurrence(
            q: FloatTensor<Self>,
            k: FloatTensor<Self>,
            v: FloatTensor<Self>,
            g: FloatTensor<Self>,
            beta: FloatTensor<Self>,
            state: FloatTensor<Self>,
            scale: f32,
        ) -> (FloatTensor<Self>, FloatTensor<Self>) {
            let client = q.client.clone();
            let outs = [q.shape.clone(), state.shape.clone()].map(|s| TensorIr::uninit(client.create_empty_handle(), s, DType::F32));
            let ins = [q.into_ir(), k.into_ir(), v.into_ir(), g.into_ir(), beta.into_ir(), state.into_ir()];
            let desc = CustomOpIr::new("mummu_gdn_recurrence", &ins, &outs);
            let [out, state] = client
                .register(StreamId::current(), OperationIr::Custom(desc.clone()), Span::<B> { desc, scale, _b: core::marker::PhantomData })
                .outputs();
            (out, state)
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::super::gdn::{RecurrenceInputs, gdn_recurrence_sequential};
    use burn::tensor::{Device, Distribution, Tensor};

    fn host<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec().unwrap()
    }

    /// The kernel against the recurrence as defined, on the host: spans of
    /// one token to several hundred, one and two sequences, keys that repeat,
    /// and a state it goes on from. A slot past the sequences stays as it was.
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_recurrence_matches_the_sequential_form() {
        let (cpu, gpu) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        for (b, slots, hv, ds, t, repeat) in [(1usize, 1usize, 4usize, 32usize, 7usize, false), (1, 1, 6, 128, 1, false), (1, 1, 6, 128, 300, false), (2, 3, 4, 64, 33, false), (1, 1, 4, 128, 192, true)] {
            let uni = |lo: f64, hi: f64| Distribution::Uniform(lo, hi);
            let unit = |x: Tensor<4>| {
                let n = x.clone().powi_scalar(2).sum_dim(3).sqrt().clamp_min(1e-6);
                x.div(n)
            };
            let q = unit(Tensor::<4>::random([b, hv, t, ds], uni(-1.0, 1.0), &cpu));
            let k = if repeat {
                let one = Tensor::<4>::random([b, hv, 1, ds], uni(-1.0, 1.0), &cpu).repeat_dim(2, t);
                unit(one.add(Tensor::random([b, hv, t, ds], uni(-1e-3, 1e-3), &cpu)))
            } else {
                unit(Tensor::<4>::random([b, hv, t, ds], uni(-1.0, 1.0), &cpu))
            };
            let v = Tensor::<4>::random([b, hv, t, ds], uni(-1.0, 1.0), &cpu);
            let g = Tensor::<3>::random([b, t, hv], uni(-0.5, 0.0), &cpu);
            let beta = Tensor::<3>::random([b, t, hv], uni(0.05, 0.99), &cpu);
            let s0 = Tensor::<4>::random([slots, hv, ds, ds], uni(-1.0, 1.0), &cpu);
            let scale = 1.0 / (ds as f32).sqrt();
            let of = |d: &Device| [&q, &k, &v].map(|x| x.clone().to_device(d));
            let small = |d: &Device| [&g, &beta].map(|x| x.clone().to_device(d));
            let ([q, k, v], [g, beta]) = (of(&cpu), small(&cpu));
            let (o, s) = gdn_recurrence_sequential(&RecurrenceInputs { q: &q, k: &k, v: &v, g: &g, beta: &beta }, s0.clone().narrow(0, 0, b), scale);
            // As the block hands them over: heads swapped, not next to each other.
            let ([q, k, v], [g, beta]) = (of(&gpu).map(|x| x.swap_dims(1, 2).mul_scalar(1.0).swap_dims(1, 2)), small(&gpu));
            let inputs = RecurrenceInputs { q: &q, k: &k, v: &v, g: &g, beta: &beta };
            let state = s0.clone().to_device(&gpu);
            assert!(super::supported(&inputs, &state));
            // Somebody keeps the state, as a stored prompt does.
            let kept = state.clone();
            let (og, sg) = super::recurrence(&inputs, state, scale);
            assert_eq!(host(kept), host(s0.clone()), "a kept state stays what it was");
            let far = |a: Vec<f32>, b: Vec<f32>| a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let sg = host(sg);
            let whole = host(s0);
            let each = hv * ds * ds;
            assert_eq!(sg[b * each..], whole[b * each..], "a slot nobody stepped");
            let (od, sd) = (far(host(o), host(og)), far(host(s), sg[..b * each].to_vec()));
            assert!(od < 1e-5 && sd < 2e-5, "b {b} hv {hv} ds {ds} t {t} repeat {repeat}: outputs {od:.1e}, state {sd:.1e}");
        }
    }

    /// The kernel beside the chunkwise form at a real head geometry (32 value
    /// heads of 128). Timing, not a check.
    #[test]
    #[ignore = "timing measurement"]
    fn span_bench_cuda() {
        let gpu = crate::backend::cuda_device();
        let (hv, ds) = (32usize, 128usize);
        for t in [1usize, 16, 128, 512, 4096] {
            let normal = |dims: [usize; 4]| Tensor::<4>::random(dims, Distribution::Normal(0.0, 0.08), &gpu);
            let (q, k, v) = (normal([1, hv, t, ds]), normal([1, hv, t, ds]), normal([1, hv, t, ds]));
            let g = Tensor::<3>::random([1, t, hv], Distribution::Uniform(-0.5, 0.0), &gpu);
            let beta = Tensor::<3>::random([1, t, hv], Distribution::Uniform(0.05, 0.95), &gpu);
            let inputs = RecurrenceInputs { q: &q, k: &k, v: &v, g: &g, beta: &beta };
            let s0 = Tensor::<4>::zeros([1, hv, ds, ds], &gpu);
            let time = |f: &dyn Fn() -> (Tensor<4>, Tensor<4>)| {
                let mut ms: Vec<f64> = (0..8)
                    .map(|_| {
                        let _ = Device::sync(&gpu);
                        let at = std::time::Instant::now();
                        let held = f();
                        let _ = Device::sync(&gpu);
                        drop(held);
                        at.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                ms.sort_by(f64::total_cmp);
                ms[2]
            };
            let one = time(&|| super::recurrence(&inputs, s0.clone(), 0.1));
            let chunked = time(&|| if t > 4 { super::super::gdn::gdn_recurrence_chunked(&inputs, s0.clone(), 0.1, 64) } else { gdn_recurrence_sequential(&inputs, s0.clone(), 0.1) });
            eprintln!("t={t:4}  one kernel {one:8.3} ms   tensor ops {chunked:8.3} ms");
        }
    }
}
