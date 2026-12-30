//! What stands between a prompt's q/k/v products and its attention, in one
//! launch per projection: bias, the per-head RMS norm, the split into heads
//! and `RoPE`.
//!
//! As tensor ops these are ten launches a projection (a slice, a negation and
//! a join for `rotate_half` among them), each a pass over the prompt's rows
//! in memory and a trip through the host's queue. The arithmetic is the same
//! f32 one; [`heads`] races the two per shape.
//!
//! The kernel is portable — wgpu (Vulkan/DX12/Metal, so Mali included) as
//! well as CUDA. Its one reduction, the norm's sum over a head, meets in
//! shared memory rather than a `plane_sum`: a plane is the device's
//! subgroup, whose width is 32 on CUDA but not everywhere (a Radeon's 64
//! already mixes two rows in `kq_gemv_kernel`), so a plane reduction over a
//! 32-lane row is a wrong answer waiting for a different card. See
//! `docs/kernel-carry-over.md` for the rest of the kernels.

use burn::backend::Backend;
use burn::backend::Wgpu;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::tensor::FloatTensor;
use burn::nn::RmsNorm;
use burn::tensor::{DType, Device, Tensor};

use super::launch::{self, Config, Later, Shape, Timer};
use super::rope::apply_rope;

/// Can `device` run the kernel for heads of width `hd`? CUDA and wgpu
/// alike; the host keeps the tensor ops.
#[must_use]
pub fn supported(device: &Device, hd: usize) -> bool {
    (super::kquant_gpu::supported(device) || super::linear::is_wgpu(device)) && hd.is_multiple_of(8)
}

/// One projection's rows `y [t, n · hd]` f32 (before its bias) on their way
/// to `[1, n, t, hd]`.
#[derive(Clone)]
pub struct Rows {
    pub y: Tensor<2>,
    pub bias: Option<Tensor<1>>,
    /// Gamma (`[hd]`) and epsilon of a norm over each head.
    pub norm: Option<(Tensor<1>, f64)>,
    /// `cos` and `sin`, `[1, 1, t, hd]`.
    pub rope: Option<(Tensor<4>, Tensor<4>)>,
    pub heads: usize,
}

impl Rows {
    /// Of the kinds the kernel takes?
    fn fits(&self) -> bool {
        let [t, width] = self.y.dims();
        let hd = width / self.heads;
        let f32s = [Some(self.y.dtype()), self.bias.as_ref().map(Tensor::dtype), self.norm.as_ref().map(|n| n.0.dtype()), self.rope.as_ref().map(|r| r.0.dtype())];
        t > 1
            && supported(&self.y.device(), hd)
            && f32s.into_iter().flatten().all(|d| d == DType::F32)
            && self.norm.as_ref().is_none_or(|(g, _)| g.dims() == [hd])
            && self.rope.as_ref().is_none_or(|(c, s)| c.dims() == [1, 1, t, hd] && s.dims() == c.dims())
    }

    fn tensor_ops(self) -> Tensor<4> {
        let [t, width] = self.y.dims();
        let hd = width / self.heads;
        let y = match self.bias {
            Some(b) => self.y + b.unsqueeze_dim(0),
            None => self.y,
        }
        .reshape([1, t, self.heads, hd]);
        let y = match self.norm {
            Some((gamma, epsilon)) => {
                let norm = RmsNorm { gamma: burn::module::Param::from_tensor(gamma), epsilon };
                super::kquant_gpu::rms_norm(&norm, y)
            }
            None => y,
        }
        .swap_dims(1, 2);
        match self.rope {
            Some((cos, sin)) => apply_rope(y, &cos, &sin),
            None => y,
        }
    }

    fn kernel(self) -> Tensor<4> {
        let has = u32::from(self.bias.is_some()) | u32::from(self.norm.is_some()) << 1 | u32::from(self.rope.is_some()) << 2;
        // An absent input is never read: the rows stand in for it.
        let one = || self.y.clone().into_dispatch();
        let bias = self.bias.map_or_else(one, Tensor::into_dispatch);
        let (gamma, eps) = self.norm.map_or_else(|| (one(), 0.0), |(g, e)| (g.into_dispatch(), e as f32));
        let (cos, sin) = self.rope.map_or_else(|| (one(), one()), |(c, s)| (c.into_dispatch(), s.into_dispatch()));
        let y = self.y.clone().into_dispatch();
        Tensor::from_dispatch(<burn::backend::Dispatch as HeadsGpuOps>::prompt_heads(y, bias, gamma, cos, sin, self.heads, eps, has))
    }

    fn run(self, kernel: bool) -> Tensor<4> {
        if kernel { self.kernel() } else { self.tensor_ops() }
    }
}

/// `rows` as `[1, heads, t, hd]`, by the kernel or the tensor ops, whichever
/// this machine runs faster at the shape.
#[must_use]
pub fn heads(rows: Rows) -> Tensor<4> {
    if !rows.fits() {
        return rows.tensor_ops();
    }
    fn race(r: &Rows, t: &Timer<'_>) -> Option<(Config, f64)> {
        // Held until after the sync: a fusion backend may drop work whose
        // result nobody has.
        let held = std::cell::RefCell::new(None);
        let device = r.y.device();
        let best = t.fastest([[1, 0, 0], [0, 0, 0]], 1, &|c| *held.borrow_mut() = Some(r.clone().run(c[0] == 1)), &|| {
            let _ = Device::sync(&device);
        })?;
        if crate::auto::trace_on() {
            eprintln!("[mummu] prompt heads {:?} x {}: {} {:.3} ms", r.y.dims(), r.heads, if best.0[0] == 1 { "one kernel" } else { "tensor ops" }, best.1);
        }
        Some(best)
    }
    let [t, width] = rows.y.dims();
    let shape = Shape {
        kernel: "prompt-heads-v1",
        device: format!("{:?}", rows.y.device()),
        dims: [width, rows.heads, t.next_power_of_two(), usize::from(rows.bias.is_some()), usize::from(rows.norm.is_some()), usize::from(rows.rope.is_some()), 0, 0],
    };
    let (c, _) = launch::pick(&shape, || [1, 0, 0], &|timer| race(&rows, timer), || {
        let rows = rows.clone();
        Later { bytes: 8 * (t * width * 4) as u64, long: false, race: Box::new(move |timer| race(&rows, timer)) }
    });
    rows.run(c[0] == 1)
}

#[backend_extension(
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
/// The prompt's head kernel.
pub trait HeadsGpuOps: Backend {
    /// See [`Rows`]; `has`: bit 0 a bias, 1 a norm, 2 `RoPE`.
    #[allow(clippy::too_many_arguments)]
    fn prompt_heads(y: FloatTensor<Self>, bias: FloatTensor<Self>, gamma: FloatTensor<Self>, cos: FloatTensor<Self>, sin: FloatTensor<Self>, heads: usize, eps: f32, has: u32) -> FloatTensor<Self>;
}

mod cube_impl {
    use super::HeadsGpuOps;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::Shape;
    use burn_cubecl::{CubeBackend, CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device};
    use cubecl::prelude::*;

    /// Rows of a workgroup, one head of one prompt row each, 32 lanes wide.
    const PLANES: usize = 8;

    /// Four values of a head after bias and norm.
    #[cube]
    fn value(y: &Tensor<Vector<f32, Const<4>>>, bias: &Tensor<Vector<f32, Const<4>>>, at: usize, in_row: usize, #[comptime] has: u32) -> Vector<f32, Const<4>> {
        let v = y[at + in_row];
        if comptime!(has & 1 != 0) { v + bias[in_row] } else { v }
    }

    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    fn heads_kernel(
        y: &Tensor<Vector<f32, Const<4>>>,
        bias: &Tensor<Vector<f32, Const<4>>>,
        gamma: &Tensor<Vector<f32, Const<4>>>,
        cos: &Tensor<Vector<f32, Const<4>>>,
        sin: &Tensor<Vector<f32, Const<4>>>,
        out: &mut Tensor<Vector<f32, Const<4>>>,
        eps: f32,
        #[comptime] hd: usize,
        #[comptime] has: u32,
    ) {
        let (n, t) = (out.shape(1), out.shape(2));
        let (by_head, by_row) = (out.stride(1) / 4, out.stride(2) / 4);
        let words = comptime!(hd / 4);
        let half = comptime!(hd / 8);
        let id = usize::cast_from(CUBE_POS_X) * PLANES + usize::cast_from(UNIT_POS_Y);
        let lane = usize::cast_from(UNIT_POS_X);
        let (r, h) = (id / n, id % n);
        let at = r * (y.stride(0) / 4);
        let mut rms = 1.0f32;
        if comptime!(has & 2 != 0) {
            // The lanes' partial sums meet in shared memory, not a
            // `plane_sum`: a plane is the subgroup, 32 wide on CUDA and
            // not everywhere, and this row is 32 lanes by construction.
            // Every unit reaches the barrier — a row past the end
            // contributes zero — since a barrier some units skip is not
            // one a Vulkan device owes anybody.
            let mut sum = 0.0f32;
            if id < n * t {
                let mut i = lane;
                while i < words {
                    let v = value(y, bias, at, h * words + i, has);
                    let v = v * v;
                    sum += v.extract(0usize) + v.extract(1usize) + v.extract(2usize) + v.extract(3usize);
                    i += 32;
                }
            }
            let mut partials = Shared::<[f32]>::new_slice(comptime!(PLANES * 32));
            let row = usize::cast_from(UNIT_POS_Y) * 32;
            partials[row + lane] = sum;
            sync_cube();
            let mut total = 0.0f32;
            for j in 0..32usize {
                total += partials[row + j];
            }
            rms = f32::sqrt(total / f32::cast_from(hd) + eps);
        }
        if id < n * t {
            let mut i = lane;
            while i < words {
                let mut v = value(y, bias, at, h * words + i, has);
                if comptime!(has & 2 != 0) {
                    v = v / Vector::new(rms) * gamma[i];
                }
                if comptime!(has & 4 != 0) {
                    // `rotate_half`: the first half takes minus the second.
                    let first = i < half;
                    let j = select(first, i + half, i - select(first, 0usize, half));
                    let mut w = value(y, bias, at, h * words + j, has);
                    if comptime!(has & 2 != 0) {
                        w = w / Vector::new(rms) * gamma[j];
                    }
                    let c = r * (cos.stride(2) / 4) + i;
                    let sign = select(first, -1.0f32, 1.0f32);
                    v = v * cos[c] + w * Vector::new(sign) * sin[c];
                }
                out[h * by_head + r * by_row + i] = v;
                i += 32;
            }
        }
    }

    impl<R: CubeRuntime> HeadsGpuOps for CubeBackend<R> {
        fn prompt_heads(y: FloatTensor<Self>, bias: FloatTensor<Self>, gamma: FloatTensor<Self>, cos: FloatTensor<Self>, sin: FloatTensor<Self>, heads: usize, eps: f32, has: u32) -> FloatTensor<Self> {
            let y = into_contiguous(y);
            let or_y = |x: FloatTensor<Self>, bit: u32| if has & bit == 0 { y.clone() } else { into_contiguous(x) };
            let (bias, gamma, cos) = (or_y(bias, 1), or_y(gamma, 2), or_y(cos, 4));
            // Without `RoPE` the tables are the rows, which have no third axis:
            // the kernel does not read them.
            let sin = or_y(sin, 4);
            let [t, width] = y.meta.shape().dims::<2>();
            let hd = width / heads;
            let out = empty_device::<R, f32>(y.client.clone(), y.device.clone(), Shape::new([1, heads, t, hd]));
            let count = CubeCount::Static(u32::try_from((heads * t).div_ceil(PLANES)).expect("rows fit u32"), 1, 1);
            heads_kernel::launch::<R>(
                &y.client,
                count,
                CubeDim::new_2d(32, PLANES as u32),
                y.clone().into_tensor_arg(),
                bias.into_tensor_arg(),
                gamma.into_tensor_arg(),
                cos.into_tensor_arg(),
                sin.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                eps,
                hd,
                has,
            );
            out
        }
    }
}

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::HeadsGpuOps;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::{DType, Shape};
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Heads<B> {
        desc: CustomOpIr,
        heads: usize,
        eps: f32,
        has: u32,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + HeadsGpuOps> Operation<B1::FusionRuntime> for Heads<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([y, bias, gamma, cos, sin], [out]) = self.desc.as_fixed();
            let [y, bias, gamma, cos, sin] = [y, bias, gamma, cos, sin].map(|t| handles.get_float_tensor::<B1>(t));
            let z = B1::prompt_heads(y, bias, gamma, cos, sin, self.heads, self.eps, self.has);
            handles.register_float_tensor::<B1>(&out.id, z);
        }
    }

    impl<B: FusionBackend + HeadsGpuOps> HeadsGpuOps for Fusion<B> {
        fn prompt_heads(y: FloatTensor<Self>, bias: FloatTensor<Self>, gamma: FloatTensor<Self>, cos: FloatTensor<Self>, sin: FloatTensor<Self>, heads: usize, eps: f32, has: u32) -> FloatTensor<Self> {
            let client = y.client.clone();
            let (t, width) = (y.shape[0], y.shape[1]);
            let o = TensorIr::uninit(client.create_empty_handle(), Shape::new([1, heads, t, width / heads]), DType::F32);
            let desc = CustomOpIr::new("mummu_prompt_heads", &[y.into_ir(), bias.into_ir(), gamma.into_ir(), cos.into_ir(), sin.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Heads::<B> { desc, heads, eps, has, _b: core::marker::PhantomData }).output()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// The gate admits wgpu beside CUDA and keeps the host on tensor ops.
    #[test]
    fn wgpu_is_supported_and_the_host_is_not() {
        assert!(supported(&crate::backend::wgpu_device(), 128));
        assert!(!supported(&crate::backend::wgpu_device(), 100));
        assert!(!supported(&crate::backend::cpu_device(), 128));
    }

    /// The kernel is the tensor ops to f32 rounding: with and without bias,
    /// norm and `RoPE`, for heads narrower and wider than a row's words.
    /// Run on wgpu as well as CUDA: the norm's reduction is shared memory
    /// precisely so a subgroup that is not 32 wide (Mali, a Radeon) still
    /// answers, and only a run on such a device proves it.
    fn prompt_heads_match_the_tensor_ops(device: &Device) {
        let fill = |n: usize, by: usize| TensorData::new((0..n).map(|i| ((i * by % 211) as f32 - 100.0) / 60.0).collect::<Vec<_>>(), [n]);
        for (heads, hd, t) in [(12usize, 128usize, 33usize), (3, 64, 130), (2, 24, 7), (2, 256, 19)] {
            let (cos, sin) = crate::nn::rope::rope_tables(t, 5, hd, 1e4, device);
            for has in 0..8 {
                let rows = Rows {
                    y: Tensor::<1>::from_data(fill(t * heads * hd, 37), device).reshape([t, heads * hd]),
                    bias: (has & 1 != 0).then(|| Tensor::from_data(fill(heads * hd, 53), device)),
                    norm: (has & 2 != 0).then(|| (Tensor::from_data(fill(hd, 71), device), 1e-5)),
                    rope: (has & 4 != 0).then(|| (cos.clone(), sin.clone())),
                    heads,
                };
                assert!(rows.fits());
                let [want, got] = [false, true].map(|kernel| rows.clone().run(kernel).into_data().convert::<f32>().try_into_vec::<f32>().unwrap());
                assert_eq!(want.len(), got.len());
                for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                    assert!((a - b).abs() <= 2e-6 * (1.0 + a.abs()), "{heads} x {hd}, t {t}, has {has}, [{i}]: {a} vs {b}");
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_prompt_heads_match_the_tensor_ops() {
        prompt_heads_match_the_tensor_ops(&crate::backend::cuda_device());
    }

    #[test]
    #[ignore = "needs a wgpu device"]
    fn wgpu_prompt_heads_match_the_tensor_ops() {
        prompt_heads_match_the_tensor_ops(&crate::backend::wgpu_device());
    }
}
