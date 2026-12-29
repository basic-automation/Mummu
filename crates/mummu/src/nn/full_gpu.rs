//! **f32 matrix products in f32** on an accelerator.
//!
//! The backend's tuner races its matrix kernels on speed alone, and all of
//! its tensor-core ones compute an f32 product with factors rounded to 16
//! bits (cubek's `adjust_dtypes`: TF32). They win nearly every race, so the
//! choice of a kernel was a choice of precision nobody judged: 42 sentences
//! of a speech model came out 1.41 dB from the reference, against 0.77 dB in
//! f32, the host's distance (RTX 4070 Ti SUPER, 2026-12-26).
//!
//! So an f32 product takes a kernel that keeps f32 ([`product`]), for any
//! model, until the judge of the model that runs has accepted rounded prompt
//! kernels ([`crate::flex::switches::half_prefill_on`]): then the tuner picks
//! among all of them, as before.

use burn::backend::Backend;
use burn::backend::Wgpu;
use burn::backend::backend_extension;
#[cfg(feature = "cuda")]
use burn::backend::Cuda;
#[cfg(feature = "vulkan-spirv")]
use burn::backend::Vulkan;
use burn::backend::tensor::FloatTensor;
use burn::tensor::{DType, Device, Tensor};

/// Does `device` run these kernels? They are cubek strategies over plain
/// CubeCL — no plane of a named width, no `mma` — so every accelerator
/// runtime compiled in runs them: CUDA, wgpu (Metal on a Mac, Vulkan or
/// DX12 elsewhere) and the direct Vulkan runtime. The host does not need
/// them; its product already keeps f32. This was the first of the
/// CUDA-only kernels to be made portable; the rest and what holds each
/// are listed in `docs/kernel-portability.md`.
#[must_use]
pub fn runs_on(device: &Device) -> bool {
    let name = format!("{device:?}");
    name.contains("Wgpu") || name.contains("Vulkan") || (cfg!(feature = "cuda") && name.contains("Cuda"))
}

/// Is `x · w` one that the backend might round, and nobody allowed it to?
#[must_use]
pub fn applies<const D: usize>(x: &Tensor<D>, w: &Tensor<D>) -> bool {
    x.dtype() == DType::F32 && w.dtype() == DType::F32 && runs_on(&x.device()) && !crate::flex::switches::half_prefill_on()
}

/// `x · w`, both f32 ([`applies`]), by a kernel that multiplies in f32.
#[must_use]
pub fn product<const D: usize>(x: Tensor<D>, w: Tensor<D>) -> Tensor<D> {
    run(x, w, 0)
}

/// [`product`] by kernel `way` (`cube_impl::strategy`).
fn run<const D: usize>(x: Tensor<D>, w: Tensor<D>, way: u32) -> Tensor<D> {
    Tensor::from_dispatch(<burn::backend::Dispatch as FullGpuOps>::full_product(x.into_dispatch(), w.into_dispatch(), way))
}

#[backend_extension(
    Wgpu,
    Vulkan: cfg(feature = "vulkan-spirv"),
    Cuda: cfg(feature = "cuda"),
)]
/// The product kernels that keep f32.
pub trait FullGpuOps: Backend {
    /// `x · w` over the last two dimensions; `way`: which kernel.
    fn full_product(x: FloatTensor<Self>, w: FloatTensor<Self>, way: u32) -> FloatTensor<Self>;
}

mod cube_impl {
    use super::FullGpuOps;
    use burn::backend::tensor::FloatTensor;
    use burn::tensor::DType;
    use burn_cubecl::kernel::matmul::init_matmul_output;
    use burn_cubecl::{CubeBackend, CubeRuntime, tensor::CubeTensor};
    use cubecl::prelude::*;
    use cubek::matmul::definition::{MatmulElems, MatmulGlobalElems, MatmulSetupError};
    use cubek::matmul::launch::launch_ref;
    use cubek::matmul::multi_level::Strategy;
    use cubek::matmul::multi_level::routines::TileSizeSelection::{MaxTileSize, MinTileSize};
    use cubek::matmul::multi_level::routines::batch::{double_unit::DoubleUnitSelectionArgs, simple_unit::SimpleUnitSelectionArgs};
    use cubek::matmul::multi_level::routines::gemm::GemmStrategy;
    use cubek::matmul::routine::BlueprintStrategy::Inferred;
    use cubek::std::InputBinding;

    /// Kernels without tensor cores; the first is what the tuner picked for
    /// 19 of 22 products it raced these for.
    fn strategy(way: u32) -> Strategy {
        match way {
            0 => Strategy::SimpleUnit(Inferred(SimpleUnitSelectionArgs { tile_size: MaxTileSize })),
            1 => Strategy::DoubleUnit(Inferred(DoubleUnitSelectionArgs { tile_size: MaxTileSize })),
            2 => Strategy::SimpleUnit(Inferred(SimpleUnitSelectionArgs { tile_size: MinTileSize })),
            3 => Strategy::Gemm(Inferred(GemmStrategy { target_num_planes: None })),
            // It has no shape it refuses.
            _ => Strategy::Naive,
        }
    }

    fn launch<R: CubeRuntime>(way: u32, x: &CubeTensor<R>, w: &CubeTensor<R>, out: &CubeTensor<R>) -> Result<(), MatmulSetupError> {
        let f32s = f32::elem_type_native();
        let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems { lhs: f32s, rhs: f32s, out: f32s });
        let of = |t: &CubeTensor<R>| InputBinding::new(t.clone().binding(), f32s);
        launch_ref(&strategy(way).into(), &out.client, of(x), of(w), out.clone().binding(), &mut dtypes)
    }

    impl<R: CubeRuntime> FullGpuOps for CubeBackend<R> {
        fn full_product(x: FloatTensor<Self>, w: FloatTensor<Self>, way: u32) -> FloatTensor<Self> {
            let out = init_matmul_output(&x, &w, DType::F32);
            launch(way, &x, &w, &out).or_else(|_| launch(u32::MAX, &x, &w, &out)).unwrap_or_else(|e| panic!("f32 product {:?} x {:?}: {e:?}", x.meta.shape(), w.meta.shape()));
            out
        }
    }
}

#[cfg(feature = "fusion")]
mod fusion_impl {
    use super::FullGpuOps;
    use burn::backend::tensor::FloatTensor;
    use burn::backend::calculate_matmul_output;
    use burn::tensor::DType;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Product<B> {
        desc: CustomOpIr,
        way: u32,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + FullGpuOps> Operation<B1::FusionRuntime> for Product<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x, w], [out]) = self.desc.as_fixed();
            let [x, w] = [x, w].map(|t| handles.get_float_tensor::<B1>(t));
            handles.register_float_tensor::<B1>(&out.id, B1::full_product(x, w, self.way));
        }
    }

    impl<B: FusionBackend + FullGpuOps> FullGpuOps for Fusion<B> {
        fn full_product(x: FloatTensor<Self>, w: FloatTensor<Self>, way: u32) -> FloatTensor<Self> {
            let client = x.client.clone();
            let shape = calculate_matmul_output(&x.shape, &w.shape).expect("the factors of a product");
            let o = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
            let desc = CustomOpIr::new("mummu_full_product", &[x.into_ir(), w.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Product::<B> { desc, way, _b: core::marker::PhantomData }).output()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    fn values(n: usize, by: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * by % 9973) as f32 - 4986.3) / 3000.7).collect()
    }

    /// The host needs no kernel to keep f32; a wgpu card (a Mac, a phone)
    /// runs them, and is not asked to be the CUDA card.
    #[test]
    fn full_products_run_where_the_card_is_not_cuda() {
        assert!(!runs_on(&crate::backend::cpu_device()));
        let wgpu = crate::backend::wgpu_device();
        assert!(runs_on(&wgpu), "{wgpu:?}");
    }

    /// Every way is the f64 product to f32 rounding, at lengths that fill
    /// rows and that do not, batched, and with a transposed factor. (A kernel
    /// that rounds its factors to 16 bits is some 1e-4 off.)
    fn keeps_f32(device: &Device) {
        for (b, m, k, n) in [(1usize, 1usize, 512usize, 512usize), (1, 46, 512, 128), (1, 46, 46, 77), (12, 31, 64, 31), (1, 2300, 256, 256), (1, 7, 3, 5)] {
            let (x, w) = (values(b * m * k, 7919), values(b * k * n, 6271));
            let (tx, tw) = (
                Tensor::<3>::from_data(TensorData::new(x.clone(), [b, m, k]), device),
                Tensor::<3>::from_data(TensorData::new(w.clone(), [b, k, n]), device),
            );
            // The same values, in memory by column.
            let turned = tw.clone().swap_dims(1, 2).add_scalar(0.0).swap_dims(1, 2);
            for way in 0..5 {
                for tw in [tw.clone(), turned.clone()] {
                    let got = run(tx.clone(), tw, way).into_data().try_to_vec::<f32>().unwrap();
                    for (at, &g) in got.iter().enumerate().step_by(got.len() / 997 + 1) {
                        let (q, r, c) = (at / (m * n), at / n % m, at % n);
                        let terms = || (0..k).map(|i| f64::from(x[(q * m + r) * k + i]) * f64::from(w[(q * k + i) * n + c]));
                        let (want, size) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
                        assert!((f64::from(g) - want).abs() <= 2e-6 * size + 1e-6, "way {way}, {b} x {m} x {k} x {n} [{at}]: {g} vs {want}");
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_full_products_keep_f32() {
        keeps_f32(&crate::backend::cuda_device());
    }

    /// The same check where the card is not CUDA: a Mac or a phone GPU
    /// through wgpu. This is the gate for the port above.
    #[test]
    #[ignore = "needs a wgpu device"]
    fn wgpu_full_products_keep_f32() {
        keeps_f32(&crate::backend::wgpu_device());
    }

    /// What each way takes at a speech model's shapes, against the tuner's
    /// pick (which rounds). Prints; for choosing the default.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device; a timing"]
    fn gpu_full_product_times() {
        let device = crate::backend::cuda_device();
        let sync = || drop(burn::tensor::Device::sync(&device));
        for (b, m, k, n) in [(1usize, 1usize, 640usize, 1024usize), (1, 64, 512, 512), (1, 200, 768, 768), (12, 200, 64, 200), (1, 1120, 512, 512), (1, 13440, 256, 256), (1, 67200, 64, 64), (1, 134_400, 128, 128)] {
            let of = |d: [usize; 3], by| Tensor::<3>::from_data(TensorData::new(values(d.iter().product(), by), d), &device);
            let (x, w) = (of([b, m, k], 7919), of([b, k, n], 6271));
            let time = |f: &dyn Fn() -> Tensor<3>| {
                let mut best = f64::MAX;
                for i in 0..12 {
                    let t = std::time::Instant::now();
                    let held: Vec<_> = (0..4).map(|_| f()).collect();
                    sync();
                    drop(held);
                    if i > 1 {
                        best = best.min(t.elapsed().as_secs_f64() * 250.0);
                    }
                }
                best
            };
            let tuner = time(&|| x.clone().matmul(w.clone()));
            let ways: Vec<String> = (0..5).map(|way| format!("{:.3}", time(&|| run(x.clone(), w.clone(), way)))).collect();
            eprintln!("{b} x {m} x {k} x {n}: tuner {tuner:.3} ms, ways {}", ways.join(" "));
        }
    }
}
