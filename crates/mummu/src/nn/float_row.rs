//! One row times a float matrix on the host, shared by the step's team.
//!
//! What stays a float on the host is small beside the quantized products (a
//! router, a head's mix), but a decode step reads it from memory like they
//! are read, and the general matmul does so on one thread while the team
//! spins: `OLMoE`'s sixteen routers of 512 KB took 0.6 ms of a 20 ms token.

use burn::backend::tensor::FloatTensor;
use burn::backend::{Backend, Flex, backend_extension};
use burn::tensor::{DType, Tensor};

use crate::flex::elementwise::simd;

/// Fewest weights worth it: below, the general product is as good.
const MIN: usize = 1 << 16;
/// Parts of the sum over the inputs, where a part streams whole rows. The
/// count is fixed, so the threads there are change no bit.
const PARTS: usize = 16;

/// `x [1, in] · w [in, out]`, `None` where the general product must run: not
/// one f32 row on the host, a small matrix, or one that is not stored dense.
pub(super) fn product(x: &Tensor<2>, w: &Tensor<2>) -> Option<Tensor<2>> {
    let [inp, out] = w.dims();
    if x.dims() != [1, inp] || inp * out < MIN || x.dtype() != DType::F32 || w.dtype() != DType::F32 || !crate::backend::is_flex(&x.device()) || !crate::backend::is_flex(&w.device()) {
        return None;
    }
    let y = Tensor::<2>::from_dispatch(<burn::backend::Dispatch as FloatRowOps>::float_row(x.clone().into_dispatch(), w.clone().into_dispatch()));
    // An empty answer: the matrix is a view the kernels do not read.
    (y.dims() == [1, out]).then_some(y)
}

#[backend_extension(Flex)]
/// [`product`] over the host tensors' own buffers (the weights are shared
/// with their param, so taking their data would copy them).
pub trait FloatRowOps: Backend {
    /// The product, or `[1, 0]` for weights that are not stored dense.
    fn float_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl FloatRowOps for Flex {
    fn float_row(x: FloatTensor<Self>, w: FloatTensor<Self>) -> FloatTensor<Self> {
        let x = x.to_contiguous();
        let xs = x.as_slice::<f32>().expect("contiguous f32");
        let [inp, out]: [usize; 2] = w.layout().shape().dims();
        let strides = w.layout().strides().iter().map(|&s| usize::try_from(s).ok()).collect::<Option<Vec<_>>>();
        let ws = w.storage::<f32>().get(w.layout().start_offset()..).and_then(|s| s.get(..inp * out));
        let y = match (strides.as_deref(), ws) {
            (Some(&[1, s]), Some(ws)) if s == inp => by_output(xs, ws),
            (Some(&[s, 1]), Some(ws)) if s == out => by_input(xs, ws, out),
            _ => Vec::new(),
        };
        let n = y.len();
        burn_flex::FlexTensor::from_data(burn::tensor::TensorData::new(y, [1, n]))
    }
}

/// Runs `f(0..tasks)` on the open team, else here: the bits are the same.
fn each(tasks: usize, f: impl Fn(usize) + Sync) {
    if crate::flex::team::open() { crate::flex::team::each(tasks, f) } else { (0..tasks).for_each(f) }
}

/// `w` holds one output's weights after another's.
fn by_output(x: &[f32], w: &[f32]) -> Vec<f32> {
    let out = w.len() / x.len();
    let mut y = vec![0f32; out];
    let per = out.div_ceil(PARTS);
    let yp = y.as_mut_ptr() as usize;
    each(out.div_ceil(per), |t| {
        let at = t * per;
        let n = per.min(out - at);
        // SAFETY: tasks own disjoint outputs of `y`, which outlives the loop.
        let y = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(at), n) };
        dots(x, &w[at * x.len()..][..n * x.len()], y);
    });
    y
}

/// `w` holds one input's weights after another's.
fn by_input(x: &[f32], w: &[f32], out: usize) -> Vec<f32> {
    let per = x.len().div_ceil(PARTS);
    let parts = x.len().div_ceil(per);
    let mut sums = vec![0f32; parts * out];
    let sp = sums.as_mut_ptr() as usize;
    each(parts, |t| {
        let at = t * per;
        let n = per.min(x.len() - at);
        // SAFETY: tasks own disjoint parts of `sums`, which outlives the loop.
        let sum = unsafe { std::slice::from_raw_parts_mut((sp as *mut f32).add(t * out), out) };
        axpys(&x[at..][..n], &w[at * out..][..n * out], sum);
    });
    let (y, rest) = sums.split_at_mut(out);
    for part in rest.chunks_exact(out) {
        y.iter_mut().zip(part).for_each(|(y, p)| *y += p);
    }
    sums.truncate(out);
    sums
}

simd! {
    /// `y[o] = x · w[o]`.
    pub(super) fn dots(x: &[f32], w: &[f32], y: &mut [f32]) {
        const L: usize = 64;
        for (y, w) in y.iter_mut().zip(w.chunks_exact(x.len())) {
            let mut acc = [0f32; L];
            let (xs, ws) = (x.chunks_exact(L), w.chunks_exact(L));
            let tail: f32 = xs.remainder().iter().zip(ws.remainder()).map(|(a, b)| a * b).sum();
            for (a, b) in xs.zip(ws) {
                for i in 0..L {
                    acc[i] = a[i].mul_add(b[i], acc[i]);
                }
            }
            *y = acc.iter().sum::<f32>() + tail;
        }
    }
}

simd! {
    /// `sum += Σ x[i] · w[i]`, four inputs to a pass over the sum.
    fn axpys(x: &[f32], w: &[f32], sum: &mut [f32]) {
        let out = sum.len();
        for (x, w) in x.chunks(4).zip(w.chunks(4 * out)) {
            if let &[a, b, c, d] = x {
                let (w0, w) = w.split_at(out);
                let (w1, w) = w.split_at(out);
                let (w2, w3) = w.split_at(out);
                for i in 0..out {
                    sum[i] = d.mul_add(w3[i], c.mul_add(w2[i], b.mul_add(w1[i], a.mul_add(w0[i], sum[i]))));
                }
            } else {
                for (&x, w) in x.iter().zip(w.chunks_exact(out)) {
                    sum.iter_mut().zip(w).for_each(|(s, &w)| *s = x.mul_add(w, *s));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    /// The general product's values, in either layout and at uneven sizes,
    /// and the same bits on a team as alone.
    #[test]
    fn one_row_is_the_general_product() {
        let d = crate::backend::cpu_device();
        let data = |n: usize, k: usize| (0..n).map(|i| ((i * k % 1009) as f32 - 504.0) / 300.0).collect::<Vec<_>>();
        let flat = |t: Tensor<2>| t.into_data().try_into_vec::<f32>().unwrap();
        for (inp, out) in [(2048, 64), (2050, 37), (1000, 333), (70_000, 1)] {
            let x = Tensor::<2>::from_data(TensorData::new(data(inp, 37), [1, inp]), &d);
            let rows = Tensor::<2>::from_data(TensorData::new(data(inp * out, 101), [inp, out]), &d);
            let turned = Tensor::<2>::from_data(TensorData::new(data(inp * out, 101), [out, inp]), &d).swap_dims(0, 1);
            for w in [rows, turned] {
                let want = flat(x.clone().matmul(w.clone()));
                let got = flat(product(&x, &w).expect("a dense matrix"));
                let top = want.iter().fold(1f32, |a, b| a.max(b.abs()));
                assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 1e-4 * top), "{inp} x {out}");
                let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
                let teamed = pool.install(|| crate::flex::team::scoped(|| flat(product(&x, &w).unwrap())));
                assert_eq!(teamed, got, "{inp} x {out} on a team");
            }
        }
        // Not one row, or too small.
        let two = Tensor::<2>::zeros([2, 2048], &d);
        let w = Tensor::<2>::zeros([2048, 64], &d);
        assert!(product(&two, &w).is_none());
        assert!(product(&two.narrow(0, 0, 1), &w.narrow(1, 0, 8)).is_none());
    }
}
