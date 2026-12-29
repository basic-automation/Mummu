//! The hyper-connection mix and the residency slot lookup, one launch each.
//!
//! As tensor ops a mix is a chain around its three products: the grouped
//! norm is eight passes over the residual, the gate tail (sigmoid, multiply,
//! sum over streams, scale) four more, the combine five, and the slot lookup
//! that prices a split row's experts (slice the ids, select the table, clamp
//! twice, join) six launches for `2k` values. On a recorded decode step each
//! is a pass over memory and a trip through the host's queue, twice a layer.
//! These kernels do the same f32 arithmetic in one launch apiece; the
//! products between them stay where they are (their weights may be native
//! blocks no elementwise kernel should dequantize). Off the CUDA card, or
//! under reference arithmetic, every wrapper answers `None` and the tensor
//! ops run unchanged.

use burn::backend::Backend;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
use burn::backend::tensor::{FloatTensor, IntTensor};
use burn::tensor::{DType, Int, Tensor};

fn fits(tensors: &[&Tensor<3>]) -> bool {
    let device = tensors[0].device();
    super::kquant_gpu::supported(&device) && !super::refarith::enabled() && tensors.iter().all(|t| t.dtype() == DType::F32 && t.device() == device)
}

/// Grouped RMS norm of `x [b, t, H·E]` by `gamma [H·E]`, one launch: the
/// tensor-op form in [`super::hyper::grouped_rms`] when this answers `None`.
#[must_use]
pub fn grouped_rms(x: &Tensor<3>, gamma: &Tensor<1>, groups: usize, eps: f64) -> Option<Tensor<3>> {
    if !fits(&[x]) || gamma.dtype() != DType::F32 || gamma.device() != x.device() {
        return None;
    }
    let [b, t, width] = x.dims();
    if groups == 0 || !width.is_multiple_of(groups) || gamma.dims() != [width] {
        return None;
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as HyperGpuOps>::hc_grouped_rms(
        x.clone().reshape([b * t, width]).into_dispatch(),
        gamma.clone().into_dispatch(),
        groups,
        eps as f32,
    ));
    Some(y.reshape([b, t, width]))
}

/// `(1/H) · Σ_s xn[s] · sigmoid(gate[s])` for `xn`/`gate [b, t, H·E]`, one
/// launch, or `None` for the tensor ops.
#[must_use]
pub fn gate_mix(xn: &Tensor<3>, gate: &Tensor<3>, streams: usize) -> Option<Tensor<3>> {
    if !fits(&[xn, gate]) || xn.dims() != gate.dims() {
        return None;
    }
    let [b, t, width] = xn.dims();
    if streams == 0 || !width.is_multiple_of(streams) {
        return None;
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as HyperGpuOps>::hc_gate_mix(
        xn.clone().reshape([b * t, width]).into_dispatch(),
        gate.clone().reshape([b * t, width]).into_dispatch(),
        streams,
    ));
    Some(y.reshape([b, t, width / streams]))
}

/// `res[s] += block · 2·sigmoid(inject[s] / H)`, one launch, or `None` for
/// the tensor ops in [`super::hyper::hc_combine`].
#[must_use]
pub fn combine(res: &Tensor<3>, block: &Tensor<3>, inject: &Tensor<3>, streams: usize) -> Option<Tensor<3>> {
    if !fits(&[res, block, inject]) {
        return None;
    }
    let ([b, t, width], [_, _, hidden]) = (res.dims(), block.dims());
    if streams == 0 || width != streams * hidden || inject.dims() != [b, t, streams] || block.dims()[..2] != [b, t] {
        return None;
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as HyperGpuOps>::hc_combine(
        res.clone().reshape([b * t, width]).into_dispatch(),
        block.clone().reshape([b * t, hidden]).into_dispatch(),
        inject.clone().reshape([b * t, streams]).into_dispatch(),
        streams,
    ));
    Some(y.reshape([b, t, width]))
}

/// A split row's residency weights in one launch: `route [1, 2k]` holds the
/// chosen weights then the expert ids, `table [1, e]` each expert's slot
/// plus one (zero: not resident). Answers `[1, 2k]`: each weight times
/// whether its expert is resident, then the slot itself (zero at home) —
/// the slice/select/clamp/cat chain in `onboard::pieces` when `None`.
#[must_use]
pub fn slot_weights(route: &Tensor<2>, table: &Tensor<2, Int>, k: usize) -> Option<Tensor<2>> {
    let device = route.device();
    if !super::kquant_gpu::supported(&device) || super::refarith::enabled() || route.dtype() != DType::F32 || table.dtype() != DType::U32 || table.device() != device {
        return None;
    }
    if k == 0 || route.dims() != [1, 2 * k] || table.dims()[0] != 1 {
        return None;
    }
    Some(Tensor::from_dispatch(<burn::backend::Dispatch as HyperGpuOps>::slot_weights(
        route.clone().into_dispatch(),
        table.clone().into_dispatch(),
        k,
    )))
}

#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// The hyper-connection and slot-lookup kernels.
pub trait HyperGpuOps: Backend {
    /// Grouped RMS norm of rows `[rows, H·E]` by `gamma [H·E]`.
    fn hc_grouped_rms(x: FloatTensor<Self>, gamma: FloatTensor<Self>, groups: usize, eps: f32) -> FloatTensor<Self>;
    /// `(1/H) · Σ_s xn[s] · sigmoid(gate[s])`, rows `[rows, H·E]` to `[rows, E]`.
    fn hc_gate_mix(xn: FloatTensor<Self>, gate: FloatTensor<Self>, streams: usize) -> FloatTensor<Self>;
    /// `res[s] += block · 2·sigmoid(inject[s] / H)`, rows to `[rows, H·E]`.
    fn hc_combine(res: FloatTensor<Self>, block: FloatTensor<Self>, inject: FloatTensor<Self>, streams: usize) -> FloatTensor<Self>;
    /// See [`slot_weights`].
    fn slot_weights(route: FloatTensor<Self>, table: IntTensor<Self>, k: usize) -> FloatTensor<Self>;
}

#[cfg(feature = "cuda")]
mod cube_impl {
    use super::HyperGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device};
    use cubecl::prelude::*;

    /// Planes of a workgroup, one row (or row-stream) each.
    const PLANES: usize = 8;

    #[cube]
    fn sigmoid(x: f32) -> f32 {
        1.0f32 / (1.0f32 + f32::exp(-x))
    }

    #[cube(launch)]
    fn grouped_rms_kernel(x: &Tensor<f32>, gamma: &Tensor<f32>, out: &mut Tensor<f32>, eps: f32, #[comptime] groups: usize) {
        let width = x.shape(1);
        let hidden = width / groups;
        let id = usize::cast_from(CUBE_POS_X) * PLANES + usize::cast_from(UNIT_POS_Y);
        let lane = usize::cast_from(UNIT_POS_X);
        if id < x.shape(0) * groups {
            let (row, stream) = (id / groups, id % groups);
            let base = row * width + stream * hidden;
            let mut sum = 0.0f32;
            let mut i = lane;
            while i < hidden {
                let v = x[base + i];
                sum += v * v;
                i += 32;
            }
            // eps inside the root, as the tensor ops and both references have it.
            let rms = f32::sqrt(plane_sum(sum) / f32::cast_from(hidden) + eps);
            let mut i = lane;
            while i < hidden {
                out[base + i] = x[base + i] / rms * gamma[stream * hidden + i];
                i += 32;
            }
        }
    }

    #[cube(launch)]
    fn gate_mix_kernel(xn: &Tensor<f32>, gate: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] streams: usize) {
        let width = xn.shape(1);
        let hidden = width / streams;
        let row = usize::cast_from(CUBE_POS_X) * PLANES + usize::cast_from(UNIT_POS_Y);
        let lane = usize::cast_from(UNIT_POS_X);
        if row < xn.shape(0) {
            let base = row * width;
            let mut i = lane;
            while i < hidden {
                let mut sum = 0.0f32;
                let mut s = 0usize;
                while s < streams {
                    let at = base + s * hidden + i;
                    sum += xn[at] * sigmoid(gate[at]);
                    s += 1;
                }
                out[row * hidden + i] = sum / f32::cast_from(streams);
                i += 32;
            }
        }
    }

    #[cube(launch)]
    fn combine_kernel(res: &Tensor<f32>, block: &Tensor<f32>, inject: &Tensor<f32>, out: &mut Tensor<f32>, #[comptime] streams: usize) {
        let width = res.shape(1);
        let hidden = width / streams;
        let id = usize::cast_from(CUBE_POS_X) * PLANES + usize::cast_from(UNIT_POS_Y);
        let lane = usize::cast_from(UNIT_POS_X);
        if id < res.shape(0) * streams {
            let (row, stream) = (id / streams, id % streams);
            let w = 2.0f32 * sigmoid(inject[row * streams + stream] / f32::cast_from(streams));
            let base = row * width + stream * hidden;
            let mut i = lane;
            while i < hidden {
                out[base + i] = res[base + i] + block[row * hidden + i] * w;
                i += 32;
            }
        }
    }

    #[cube(launch)]
    fn slot_kernel(route: &Tensor<f32>, table: &Tensor<u32>, out: &mut Tensor<f32>, #[comptime] k: usize) {
        let lane = usize::cast_from(UNIT_POS_X);
        if lane < k {
            // The id rides the route as a float, as the choice made it.
            let id = usize::cast_from(u32::cast_from(route[k + lane]));
            let at = f32::cast_from(table[id]);
            out[lane] = route[lane] * f32::min(at, 1.0f32);
            out[k + lane] = f32::max(at - 1.0f32, 0.0f32);
        }
    }

    fn count(planes: usize) -> CubeCount {
        CubeCount::Static(u32::try_from(planes.div_ceil(PLANES)).expect("rows fit u32"), 1, 1)
    }

    impl<R: CubeRuntime> HyperGpuOps for CubeBackend<R> {
        fn hc_grouped_rms(x: FloatTensor<Self>, gamma: FloatTensor<Self>, groups: usize, eps: f32) -> FloatTensor<Self> {
            let (x, gamma) = (into_contiguous(x), into_contiguous(gamma));
            let [rows, width] = x.meta.shape().dims::<2>();
            let out = empty_device::<R, f32>(x.client.clone(), x.device.clone(), Shape::new([rows, width]));
            grouped_rms_kernel::launch::<R>(&x.client, count(rows * groups), CubeDim::new_2d(32, PLANES as u32), x.clone().into_tensor_arg(), gamma.into_tensor_arg(), out.clone().into_tensor_arg(), eps, groups);
            out
        }

        fn hc_gate_mix(xn: FloatTensor<Self>, gate: FloatTensor<Self>, streams: usize) -> FloatTensor<Self> {
            let (xn, gate) = (into_contiguous(xn), into_contiguous(gate));
            let [rows, width] = xn.meta.shape().dims::<2>();
            let out = empty_device::<R, f32>(xn.client.clone(), xn.device.clone(), Shape::new([rows, width / streams]));
            gate_mix_kernel::launch::<R>(&xn.client, count(rows), CubeDim::new_2d(32, PLANES as u32), xn.clone().into_tensor_arg(), gate.into_tensor_arg(), out.clone().into_tensor_arg(), streams);
            out
        }

        fn hc_combine(res: FloatTensor<Self>, block: FloatTensor<Self>, inject: FloatTensor<Self>, streams: usize) -> FloatTensor<Self> {
            let (res, block, inject) = (into_contiguous(res), into_contiguous(block), into_contiguous(inject));
            let [rows, width] = res.meta.shape().dims::<2>();
            let out = empty_device::<R, f32>(res.client.clone(), res.device.clone(), Shape::new([rows, width]));
            combine_kernel::launch::<R>(
                &res.client,
                count(rows * streams),
                CubeDim::new_2d(32, PLANES as u32),
                res.clone().into_tensor_arg(),
                block.into_tensor_arg(),
                inject.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                streams,
            );
            out
        }

        fn slot_weights(route: FloatTensor<Self>, table: IntTensor<Self>, k: usize) -> FloatTensor<Self> {
            let (route, table) = (into_contiguous(route), into_contiguous(table));
            let out = empty_device::<R, f32>(route.client.clone(), route.device.clone(), Shape::new([1, 2 * k]));
            slot_kernel::launch::<R>(&route.client, CubeCount::Static(1, 1, 1), CubeDim::new_1d(32), route.clone().into_tensor_arg(), table.into_tensor_arg(), out.clone().into_tensor_arg(), k);
            out
        }
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::HyperGpuOps;
    use burn::backend::tensor::{FloatTensor, IntTensor};
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    /// One custom op: its description and the scalars the kernel takes.
    #[derive(Clone, Debug)]
    struct Op<B> {
        desc: CustomOpIr,
        name: &'static str,
        n: usize,
        eps: f32,
        _b: core::marker::PhantomData<B>,
    }

    impl<B1: FusionBackend + HyperGpuOps> Operation<B1::FusionRuntime> for Op<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            // Three inputs always: an absent third is a stand-in, never read.
            let ([a, b, c], [out]) = self.desc.as_fixed();
            let z = match self.name {
                "mummu_hc_grouped_rms" => B1::hc_grouped_rms(handles.get_float_tensor::<B1>(a), handles.get_float_tensor::<B1>(b), self.n, self.eps),
                "mummu_hc_gate_mix" => B1::hc_gate_mix(handles.get_float_tensor::<B1>(a), handles.get_float_tensor::<B1>(b), self.n),
                "mummu_hc_combine" => B1::hc_combine(handles.get_float_tensor::<B1>(a), handles.get_float_tensor::<B1>(b), handles.get_float_tensor::<B1>(c), self.n),
                _ => B1::slot_weights(handles.get_float_tensor::<B1>(a), handles.get_int_tensor::<B1>(b), self.n),
            };
            handles.register_float_tensor::<B1>(&out.id, z);
        }
    }

    fn register<B: FusionBackend + HyperGpuOps>(name: &'static str, inputs: Vec<TensorIr>, shape: Shape, n: usize, eps: f32, client: burn_fusion::FusionClient<B::FusionRuntime>) -> FloatTensor<Fusion<B>> {
        let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
        let desc = CustomOpIr::new(name, &inputs, &[o]);
        client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Op::<B> { desc, name, n, eps, _b: core::marker::PhantomData }).output()
    }

    impl<B: FusionBackend + HyperGpuOps> HyperGpuOps for Fusion<B> {
        fn hc_grouped_rms(x: FloatTensor<Self>, gamma: FloatTensor<Self>, groups: usize, eps: f32) -> FloatTensor<Self> {
            let (client, shape) = (x.client.clone(), Shape::new([x.shape[0], x.shape[1]]));
            register::<B>("mummu_hc_grouped_rms", vec![x.clone().into_ir(), gamma.into_ir(), x.into_ir()], shape, groups, eps, client)
        }

        fn hc_gate_mix(xn: FloatTensor<Self>, gate: FloatTensor<Self>, streams: usize) -> FloatTensor<Self> {
            let (client, shape) = (xn.client.clone(), Shape::new([xn.shape[0], xn.shape[1] / streams]));
            register::<B>("mummu_hc_gate_mix", vec![xn.clone().into_ir(), gate.into_ir(), xn.into_ir()], shape, streams, 0.0, client)
        }

        fn hc_combine(res: FloatTensor<Self>, block: FloatTensor<Self>, inject: FloatTensor<Self>, streams: usize) -> FloatTensor<Self> {
            let (client, shape) = (res.client.clone(), Shape::new([res.shape[0], res.shape[1]]));
            register::<B>("mummu_hc_combine", vec![res.into_ir(), block.into_ir(), inject.into_ir()], shape, streams, 0.0, client)
        }

        fn slot_weights(route: FloatTensor<Self>, table: IntTensor<Self>, k: usize) -> FloatTensor<Self> {
            let client = route.client.clone();
            register::<B>("mummu_slot_weights", vec![route.clone().into_ir(), table.into_ir(), route.into_ir()], Shape::new([1, 2 * k]), k, 0.0, client)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// Off the card every wrapper declines, so the tensor ops keep answering.
    #[test]
    fn the_host_declines_every_kernel() {
        let device = crate::backend::cpu_device();
        let x = Tensor::<3>::zeros([1, 1, 8], &device);
        let gamma = Tensor::<1>::ones([8], &device);
        assert!(grouped_rms(&x, &gamma, 2, 1e-6).is_none());
        assert!(gate_mix(&x, &x, 2).is_none());
        let block = Tensor::<3>::zeros([1, 1, 4], &device);
        let inject = Tensor::<3>::zeros([1, 1, 2], &device);
        assert!(combine(&x, &block, &inject, 2).is_none());
        let route = Tensor::<2>::zeros([1, 4], &device);
        let table = Tensor::<2, Int>::from_data(TensorData::new(vec![0u32, 1, 2], [1, 3]), (&device, DType::U32));
        assert!(slot_weights(&route, &table, 2).is_none());
    }

    /// The kernels are the tensor ops to f32 rounding, at stream counts and
    /// widths either side of a plane's stride.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_kernels_match_the_tensor_ops() {
        let device = crate::backend::cuda_device();
        let fill = |n: usize, by: usize| (0..n).map(|i| ((i * by % 211) as f32 - 100.0) / 60.0).collect::<Vec<_>>();
        let flat = |t: Tensor<3>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let close = |want: &[f32], got: &[f32], what: &str| {
            assert_eq!(want.len(), got.len(), "{what}: length");
            for (i, (a, b)) in want.iter().zip(got).enumerate() {
                assert!((a - b).abs() <= 2e-6 * (1.0 + a.abs()), "{what}[{i}]: {a} vs {b}");
            }
        };
        for (h, e, rows) in [(4usize, 2560usize, 1usize), (4, 128, 33), (2, 24, 7), (3, 65, 5)] {
            let width = h * e;
            let x = Tensor::<3>::from_data(TensorData::new(fill(rows * width, 37), [rows, 1, width]), &device);
            let gamma = Tensor::<1>::from_data(TensorData::new(fill(width, 53).into_iter().map(|v| 1.0 + v / 4.0).collect::<Vec<_>>(), [width]), &device);
            close(&flat(super::super::hyper::grouped_rms(x.clone(), gamma.clone(), h, 1e-6)), &flat(grouped_rms(&x, &gamma, h, 1e-6).expect("the card")), "grouped rms");
            let gate = Tensor::<3>::from_data(TensorData::new(fill(rows * width, 71), [rows, 1, width]), &device);
            let want = x
                .clone()
                .mul(burn::tensor::activation::sigmoid(gate.clone()))
                .reshape([rows, 1, h, e])
                .sum_dim(2)
                .reshape([rows, 1, e])
                .div_scalar(h as f32);
            close(&flat(want), &flat(gate_mix(&x, &gate, h).expect("the card")), "gate mix");
            let block = Tensor::<3>::from_data(TensorData::new(fill(rows * e, 97), [rows, 1, e]), &device);
            let inject = Tensor::<3>::from_data(TensorData::new(fill(rows * h, 31), [rows, 1, h]), &device);
            close(
                &flat(super::super::hyper::hc_combine(x.clone(), block.clone(), inject.clone(), h)),
                &flat(combine(&x, &block, &inject, h).expect("the card")),
                "combine",
            );
        }
        // Resident, at home, and in a later slot, weights kept and zeroed.
        let route = Tensor::<2>::from_data(TensorData::new(vec![0.5f32, 0.25, 0.125, 2.0, 0.0, 1.0], [1, 6]), &device);
        let table = Tensor::<2, Int>::from_data(TensorData::new(vec![3u32, 0, 1], [1, 3]), (&device, DType::U32));
        let got = slot_weights(&route, &table, 3).expect("the card").into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(got, vec![0.0, 0.25, 0.125, 0.0, 0.0, 2.0]);
    }
}
