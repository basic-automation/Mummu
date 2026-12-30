//! **The one linear path.** Every projection in every model goes through
//! [`linear`] / [`linear2`]: quantized weights take the packed GEMV/GEMM where
//! it applies (decode rows on any backend, prefill on the host), float
//! weights a plain matmul, with optional reference-arithmetic emulation and
//! bias. An optimisation added here reaches every model.
//!
//! Burn's `Linear::forward` is not used because it unsqueezes the weight to
//! the input rank, and a reshape on **packed** quantized storage is broken in
//! burn 0.21 (physical element count differs from the logical one, measured
//! with Q4 on flex and wgpu, 2026-08-21). Here the FLOAT input is flattened
//! and the weight goes into the matmul as stored.

use burn::nn::Linear;
use burn::tensor::{DType, Device, Tensor, TensorData};
use mummu_num::f32_from_usize;

/// `[b, t, in]` → `[b, t, out]`.
pub fn linear(lin: &Linear, x: Tensor<3>) -> Tensor<3> {
    let [b, t, d_in] = x.dims();
    let y = linear2(lin, x.reshape([b * t, d_in]));
    let d_out = y.dims()[1];
    y.reshape([b, t, d_out])
}

/// `[rows, in]` → `[rows, out]`.
pub fn linear2(lin: &Linear, x: Tensor<2>) -> Tensor<2> {
    let site = super::kquant::site(&lin.weight.id);
    // A decode row on an accelerator site: the bias rides the GEMV's
    // epilogue (one kernel instead of two).
    if let (Some(site), Some(b)) = (&site, &lin.bias)
        && x.dims()[0] == 1
        && !super::refarith::enabled()
        && let Some(g) = site.gpu_native()
    {
        return g.gemv_bias(x, b.val());
    }
    let y = product2(lin, x);
    match &lin.bias {
        Some(b) => y + b.val().unsqueeze_dim(0),
        None => y,
    }
}

/// [`linear2`] short of the bias.
pub fn product2(lin: &Linear, x: Tensor<2>) -> Tensor<2> {
    match super::kquant::site(&lin.weight.id) {
        Some(site) => site.forward(x),
        None => project(x, super::precision::converted(&lin.weight.id).unwrap_or_else(|| lin.weight.val())),
    }
}

/// Three projections of the same decode row `x [1, in]` in one kernel, when
/// all three are k-quant sites at native precision (an attention's q/k/v);
/// `None` otherwise, and the caller runs them apart.
pub fn linear3(lins: [&Linear; 3], x: &Tensor<2>) -> Option<[Tensor<2>; 3]> {
    if x.dims()[0] != 1 || super::refarith::enabled() {
        return None;
    }
    let [a, b, c] = lins.map(|l| super::kquant::site(&l.weight.id));
    let (a, b, c) = (a?, b?, c?);
    if crate::backend::is_flex(a.device()) {
        let (device, dtype) = (x.device(), x.dtype());
        let ys = super::kquant::products_row(&[&a, &b, &c], &host_row(x)?)?;
        let mut ys = ys.into_iter().zip(lins).map(|(y, l)| {
            let y = Tensor::from_data(TensorData::new(y, [1, l.weight.dims()[1]]), (&device, dtype));
            match &l.bias {
                Some(b) => y + b.val().unsqueeze_dim(0),
                None => y,
            }
        });
        return Some([ys.next()?, ys.next()?, ys.next()?]);
    }
    let ws = [a.gpu_native()?, b.gpu_native()?, c.gpu_native()?];
    super::kquant_gpu::GpuWeight::gemv3(ws, lins.map(|l| l.bias.as_ref().map(|b| b.val())), x.clone())
}

/// The values of `x` where it is one f32 row on the host.
fn host_row(x: &Tensor<2>) -> Option<Vec<f32>> {
    (x.dims()[0] == 1 && x.dtype() == DType::F32 && crate::backend::is_flex(&x.device())).then(|| x.clone().into_data().try_into_vec::<f32>().ok()).flatten()
}

/// `x · gate/up/down` as one `SwiGLU` layer: for a decode row over native
/// host blocks one call ([`super::kquant::experts_step`]), for prompt rows on
/// an accelerator where it wins the tiled layer
/// ([`super::kquant::swiglu_tiled`]), else
/// [`swiglu_param`] and [`project_param`].
pub fn swiglu_layer(x: Tensor<2>, [gate, up, down]: [&burn::module::Param<Tensor<2>>; 3], act: super::Activation) -> Tensor<2> {
    if !super::refarith::enabled()
        && x.dims()[0] == 1
        && crate::backend::is_flex(&x.device())
        && let (Some(g), Some(u), Some(d)) = (super::kquant::site(&gate.id), super::kquant::site(&up.id), super::kquant::site(&down.id))
        && let Some(row) = host_row(&x)
        && let Some(y) = super::kquant::experts_step(&[[g, u, d]], &[1.0], &row, act)
    {
        let n = y.len();
        return Tensor::from_data(TensorData::new(y, [1, n]), (&x.device(), DType::F32));
    }
    if let Some(y) = super::kquant::swiglu_tiled(&x, [gate, up, down], act) {
        return y;
    }
    let acts = {
        let _s = crate::prof::scope("ffn.gate_up");
        swiglu_param(x, gate, up, act)
    };
    let _s = crate::prof::scope("ffn.down");
    project_param(acts, down)
}

/// The bias-free core of [`linear2`]: `x [rows, in] · weight [in, out]`.
/// Quantized weights take the packed GEMV/GEMM where it applies, otherwise
/// a matmul against [`matmul_ready`] (native quantized multiply where the
/// device does it right, dequantize-first where it does not); float
/// weights a plain matmul, one host row of them shared by the step's team
/// ([`super::float_row`]). Experts, routers and dense layers all land here.
pub fn project(x: Tensor<2>, weight: Tensor<2>) -> Tensor<2> {
    let [w_in, w_out] = weight.dims();
    let x = super::refarith::linear_input2(x, w_in, w_out);
    // A weight kept in half precision (an image tower's, loaded so) is
    // widened for the product and only there: burn refuses a product of
    // mixed types, and the widening is exact, so the answer is the one
    // the widened-at-load weight gave. What stays on the device between
    // products is the half form.
    let weight = if matches!(weight.dtype(), DType::F16 | DType::BF16) && weight.dtype() != x.dtype() { weight.cast(x.dtype()) } else { weight };
    if let Some(y) = super::float_row::product(&x, &weight) {
        return y;
    }
    super::try_q4s_gemv(&x, &weight).unwrap_or_else(|| product(x, matmul_ready(weight)))
}

/// `x · w` for float tensors whose rows may have any length. On an
/// accelerator the backend's tuner may pick a kernel that copies rows by 16
/// bytes and refuses rows that do not fill them (cubecl 0.11.0-pre.3: an
/// attention over an odd number of keys, 2026-12-25). Such rows get zeros up
/// to the next 16 bytes: added to both factors they change nothing, and the
/// added columns of the result are cut off. A transposed view keeps the rows
/// it had: [`super::conv::time_major`] lays those out.
///
/// An f32 product stays f32 there ([`super::full_gpu`]).
pub(crate) fn product<const D: usize>(x: Tensor<D>, w: Tensor<D>) -> Tensor<D> {
    // As in [`project`]: a half-precision weight widens for the product.
    let w = if matches!(w.dtype(), DType::F16 | DType::BF16) && w.dtype() != x.dtype() { w.cast(x.dtype()) } else { w };
    if crate::backend::is_flex(&x.device()) || matches!(w.dtype(), DType::QFloat(_)) {
        return x.matmul(w);
    }
    padded_product(x, w)
}

/// [`product`] on any device.
fn padded_product<const D: usize>(x: Tensor<D>, w: Tensor<D>) -> Tensor<D> {
    let wide = |n: usize, t: &Tensor<D>| n.next_multiple_of((16 / t.dtype().size()).max(1));
    let (k, n) = (w.dims()[D - 2], w.dims()[D - 1]);
    let (kp, np) = (wide(k, &x), wide(n, &w));
    let (x, w) = (zeros_after(x, D - 1, kp - k), zeros_after(zeros_after(w, D - 2, kp - k), D - 1, np - n));
    let y = if super::full_gpu::applies(&x, &w) { super::full_gpu::product(x, w) } else { x.matmul(w) };
    if np == n { y } else { y.narrow(D - 1, 0, n) }
}

/// `t` with `n` zeros after it along `dim`.
fn zeros_after<const D: usize>(t: Tensor<D>, dim: usize, n: usize) -> Tensor<D> {
    if n == 0 {
        return t;
    }
    let mut shape = t.dims();
    shape[dim] = n;
    let zeros = Tensor::<D>::zeros(shape, (&t.device(), t.dtype()));
    Tensor::cat(vec![t, zeros], dim)
}

/// `act(x · gate) ⊙ (x · up)`: one fused kernel when both weights are
/// accelerator k-quant sites at native precision and `x` is a decode row,
/// else the two projections and the elementwise tail.
pub fn swiglu_param(x: Tensor<2>, gate: &burn::module::Param<Tensor<2>>, up: &burn::module::Param<Tensor<2>>, act: super::Activation) -> Tensor<2> {
    if x.dims()[0] == 1
        && !super::refarith::enabled()
        && let (Some(g), Some(u)) = (super::kquant::site(&gate.id), super::kquant::site(&up.id))
        && let (Some(gw), Some(uw)) = (g.gpu_native(), u.gpu_native())
        && let Some(y) = gw.swiglu(uw, x.clone(), act)
    {
        return y;
    }
    act.gate(project_param(x.clone(), gate), project_param(x, up))
}

/// [`project`] against a `Param`: a native k-quant site
/// ([`super::kquant`]) runs its own kernels, any other weight [`project`].
pub fn project_param(x: Tensor<2>, p: &burn::module::Param<Tensor<2>>) -> Tensor<2> {
    match super::kquant::site(&p.id) {
        Some(site) => site.forward(x),
        None => project(x, super::precision::converted(&p.id).unwrap_or_else(|| p.val())),
    }
}

#[cfg(test)]
/// A bank of same-shape projections at once: `x [1|e, rows, in]` against
/// `weight [e, out, in]` (the fused GGUF `*_exps` layout) → `[e, rows, out]`.
/// Float banks only (a packed bank is never reshaped; per-expert storage
/// goes through [`project`]).
pub fn project_bank(x: Tensor<3>, weight: Tensor<3>) -> Tensor<3> {
    x.matmul(weight.swap_dims(1, 2))
}

/// A copy of `l` on `device` with fresh parameters. Not
/// `l.clone().to_device(device)`: a lazily initialised [`burn::module::Param`]
/// shares its pending initialiser with its clones, so moving the clone
/// would also move the original (a host layer whose weights land on the GPU).
#[must_use]
pub fn linear_copied_to(l: &Linear, device: &burn::tensor::Device) -> Linear {
    linear_from(l.weight.val().to_device(device), l.bias.as_ref().map(|b| b.val().to_device(device)))
}

/// A [`Linear`] over already-loaded tensors: `weight` `[in, out]` (burn's
/// layout, i.e. a PyTorch weight transposed), optional `bias` `[out]`. For
/// models whose loaders read raw tensors rather than through a burn store;
/// the result runs through [`linear`] / [`linear2`] like any other.
#[must_use]
pub fn linear_from(weight: Tensor<2>, bias: Option<Tensor<1>>) -> Linear {
    Linear {
        weight: burn::module::Param::from_tensor(weight),
        bias: bias.map(burn::module::Param::from_tensor),
    }
}

/// A weight, ready to multiply.
///
/// A quantized weight is handed to `matmul` **as-is** when this device's
/// backend multiplies it natively — that reads 4–8x fewer weight bytes and
/// skips materializing an f32 copy. Where the native path is broken it is
/// dequantized first instead (transient; the `Param` stays quantized).
///
/// Which backends work is a property of the burn version and the device, so
/// it is **probed**, not hardcoded — see [`native_qmatmul_ok`].
pub fn matmul_ready(t: Tensor<2>) -> Tensor<2> {
    match t.dtype() {
        // wgpu: dequantize the 8-BIT family before the multiply — and only
        // that family. This is not the retracted "wgpu Q4 is broken" claim
        // of 2026-08-23 (a probe artifact); it has a production backtrace:
        // burn 0.22's wgpu q_matmul panics at cubecl-std quant/view.rs:223
        // ("quantized view float vector size 1 must be a positive multiple
        // of num_quants 4") when the kernel chosen for an m=1 decode step
        // vectorizes the float side at 1. `num_quants 4` is four values per
        // u32 — the 8-bit schemes. Q4S packs eight and has never produced
        // this panic in any log; a blanket wgpu-dequantize guard was tried
        // and traded the panic for something worse: dequantizing every Q4
        // group churned ~90-210 MB f32 transients through a pool that
        // allocates ~1 GiB chunks, and OOM-killed generations once other
        // apps held part of the card. Narrow beats broad here:
        //   Q8-family -> dequantize (small groups, tiny transients, covers
        //                the entire observed panic family);
        //   Q4S       -> native, zero transients (speed measured identical
        //                either way: 1.61 ms both, bit-identical results).
        // CUDA keeps the probed native path for everything.
        DType::QFloat(scheme)
            if is_wgpu(&t.device())
                && matches!(
                    scheme.value,
                    burn::tensor::quantization::QuantValue::Q8S
                        | burn::tensor::quantization::QuantValue::Q8F
                        | burn::tensor::quantization::QuantValue::E4M3
                        | burn::tensor::quantization::QuantValue::E5M2
                ) =>
        {
            t.dequantize()
        }
        DType::QFloat(_) if native_qmatmul_ok(&t.device(), t.dtype()) => t,
        DType::QFloat(_) => t.dequantize(),
        _ => t,
    }
}

/// Is this a wgpu device? burn 0.22 selects backends by runtime `Device`
/// value and exposes no kind accessor, so the debug form is the handle
/// available. Covers the discrete and integrated adapters alike.
pub(crate) fn is_wgpu(device: &Device) -> bool {
    format!("{device:?}").contains("Wgpu")
}

/// Does this device multiply a quantized weight natively — without panicking,
/// and with the right answer?
///
/// Probed once per (device, scheme) and cached. Burn 0.21's CUDA `q_matmul`
/// panicked in kernel expansion; 0.22 fixed CUDA but wgpu still panics on Q4,
/// and upstream's own autotune candidates are documented as panicking "on the
/// level rather than declining it". A capability that varies by version,
/// backend and dtype is exactly the kind that should be measured on the
/// machine in front of us rather than asserted from a table.
///
/// Conservative by construction: any panic, or an answer that disagrees with
/// the dequantized path, means "no".
fn native_qmatmul_ok(device: &Device, dtype: DType) -> bool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let key = format!("{device:?}/{dtype:?}");
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&hit) = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key)
    {
        return hit;
    }

    // Small enough to be free, wide enough to cross a quantization block.
    let (k, n) = (64usize, 64usize);
    let ok = std::panic::catch_unwind(|| {
        let x = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vec![0.5f32; k], [1, k]),
            (device, crate::backend::float_dtype(device)),
        );
        let weight = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                (0..k * n)
                    .map(|i| (f32_from_usize(i % 17) - 8.0) * 0.1)
                    .collect::<Vec<f32>>(),
                [k, n],
            ),
            (device, crate::backend::float_dtype(device)),
        );
        let DType::QFloat(scheme) = dtype else {
            return false;
        };
        let qw = weight.quantize_dynamic(&scheme);
        let native = x
            .clone()
            .matmul(qw.clone())
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>();
        let deq = x
            .matmul(qw.dequantize())
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>();
        match (native, deq) {
            (Ok(native_out), Ok(deq_out)) => {
                // Agreement, not just absence of a panic: a native path that
                // silently computes something else is worse than one that fails.
                let scale = deq_out.iter().map(|val| val.abs()).fold(1e-3, f32::max);
                native_out
                    .iter()
                    .zip(&deq_out)
                    .all(|(nv, dv)| (nv - dv).abs() <= 0.05 * scale)
            }
            _ => false,
        }
    })
    .unwrap_or(false);

    if !ok {
        // Worth saying once: it silently costs bandwidth on every matmul.
        eprintln!(
            "[mummu] {key}: no usable native quantized matmul — dequantizing before each matmul"
        );
    }
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, ok);
    ok
}


#[cfg(test)]
mod product_tests {
    use super::*;

    fn wave(shape: [usize; 4], by: usize, device: &Device) -> Tensor<4> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| f32_from_usize(i * by % 211) / 105.0 - 1.0).collect();
        Tensor::<4>::from_data(TensorData::new(v, shape), device)
    }

    fn worst(a: Tensor<4>, b: Tensor<4>) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let v = |t: Tensor<4>| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        v(a).iter().zip(&v(b)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    }

    /// A weight kept in half precision answers exactly as its widening
    /// does, through both product paths, and stays half meanwhile.
    #[test]
    fn a_half_weight_widens_only_for_the_product() {
        let device = crate::backend::cpu_device();
        let x = wave([1, 1, 5, 8], 37, &device).reshape([5, 8]);
        // Values a half holds exactly, so the widening is the identity.
        let v: Vec<f32> = (0..8 * 6).map(|i| f32_from_usize(i % 13) / 4.0 - 1.5).collect();
        let wide = Tensor::<2>::from_data(TensorData::new(v, [8, 6]), &device);
        for dtype in [DType::F16, DType::BF16] {
            let half = wide.clone().cast(dtype);
            let want = project(x.clone(), wide.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            let got = project(x.clone(), half.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert_eq!(got, want, "{dtype:?}");
            assert_eq!(half.dtype(), dtype, "the stored weight is not widened in place");
            let lin = linear_from(half, None);
            let got = linear2(&lin, x.clone()).into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
            assert_eq!(got, want, "{dtype:?} through linear2");
        }
    }

    #[test]
    fn zeros_change_no_product() {
        let device = crate::backend::cpu_device();
        for (m, k, n) in [(1, 1, 1), (5, 7, 3), (4, 8, 12), (6, 9, 8), (3, 8, 5)] {
            let (x, w) = (wave([2, 3, m, k], 37, &device), wave([2, 3, k, n], 53, &device));
            assert!(worst(padded_product(x.clone(), w.clone()), x.matmul(w)) < 1e-5, "{m} {k} {n}");
        }
    }

    /// Attention scores over any number of keys times the values, the way a
    /// graph makes them, against the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA device"]
    fn gpu_products_run_every_row_length() {
        let (host, card) = (crate::backend::cpu_device(), crate::backend::cuda_device());
        for s in [32, 33, 34, 35, 46, 48, 161, 162, 511] {
            let run = |d: &Device| {
                let (q, k) = (wave([1, 12, s, 64], 37, d), wave([1, 12, s, 64], 53, d));
                let probs = burn::tensor::activation::softmax(q.matmul(k.swap_dims(2, 3)).mul_scalar(0.125), 3);
                product(probs, wave([1, 12, s, 64], 71, d))
            };
            let e = worst(run(&host), run(&card));
            eprintln!("{s} keys: worst error {e:.2e}");
            // Rounded factors (10 fraction bits) of a mean of values up to 1.
            assert!(e < 1e-2, "{s} keys: off by {e}");
        }
    }
}
