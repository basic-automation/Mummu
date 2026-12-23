//! Several one-row products as one parallel call, and `SwiGLU` layers (a
//! dense one, or a mixture's routed experts) made of them.
//!
//! A decode step is products too short to share well: each one alone wakes
//! the threads, waits for the slowest and leaves the memory idle in between.
//! It is worst for a mixture, where one by one each expert's three small products are three hand-offs that few threads can
//! share, and experts running side by side finish at different times. Here
//! the rows of all gates and ups are one list of tasks, then the activations,
//! then the rows of all downs (ggml's `mul_mat_id`, which also quantizes the
//! shared input once).

use std::sync::{Arc, OnceLock};

use super::{Acts, KQuantWeight, Kind, NATIVE, Ordering, Site, SmallVec, simd};

/// One product of [`simd::run`]: the row `a`, and where its results go.
pub(super) struct Job<'a> {
    pub w: &'a KQuantWeight,
    pub a: &'a Acts,
    pub y: &'a mut [f32],
}

impl Site {
    /// The blocks, where this site runs them natively on the host.
    pub(super) fn host_native(&self) -> Option<&KQuantWeight> {
        (self.gpu.is_none() && self.mode.load(Ordering::Relaxed) == NATIVE).then_some(&self.w)
    }
}

/// `x · W` for each of `sites` at once (a decode row's q/k/v), the bits of
/// each on its own. `None` unless all of them run natively on the host.
///
/// # Panics
/// A site of another input width than `x`.
pub(crate) fn products_row(sites: &[&Site], x: &[f32]) -> Option<Vec<Vec<f32>>> {
    let ws: SmallVec<[&KQuantWeight; 3]> = sites.iter().map(|s| s.host_native()).collect::<Option<_>>()?;
    let _s = crate::prof::scope("kq.products");
    let shared = Shared::new(x);
    let mut ys: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; w.out]).collect();
    let mut jobs: SmallVec<[Job<'_>; 3]> = ws.iter().zip(&mut ys).map(|(w, y)| Job { w, a: shared.of(w), y }).collect();
    simd::rows(&mut jobs);
    drop(jobs);
    Some(ys)
}

/// One row, quantized once for each kind of activation block read from it:
/// the k-quants share theirs, `Q8_0` has its own.
pub(super) struct Shared<'a> {
    x: &'a [f32],
    acts: [OnceLock<Acts>; 2],
}

impl<'a> Shared<'a> {
    pub(super) fn new(x: &'a [f32]) -> Self {
        Self { x, acts: Default::default() }
    }

    pub(super) fn of(&self, w: &KQuantWeight) -> &Acts {
        assert_eq!(w.inp, self.x.len(), "activation shape");
        self.acts[usize::from(w.kind == Kind::Q80)].get_or_init(|| Acts::quantize(w.kind, self.x, 1, w.inp))
    }
}

/// Fewest activations worth a task of their own (a microsecond of `exp`).
/// Whole blocks of every kind.
const SPAN: usize = 1024;

/// `Σ weight · expert(x)` over `experts` (`gate`, `up`, `down`), the bits of
/// running them one after another; a dense `SwiGLU` layer is one expert of
/// weight 1. `None` unless all of them run natively on the host.
///
/// # Panics
/// Experts of different widths, or `x` of another one.
pub(crate) fn experts_row(experts: &[[Arc<Site>; 3]], weights: &[f32], x: &[f32]) -> Option<Vec<f32>> {
    let ws: SmallVec<[[&KQuantWeight; 3]; 8]> =
        experts.iter().map(|e| Some([e[0].host_native()?, e[1].host_native()?, e[2].host_native()?])).collect::<Option<_>>()?;
    let (inter, h) = (ws.first()?[0].out, x.len());
    for [g, u, d] in &ws {
        assert!(d.out == h && [g.out, u.out, d.inp] == [inter; 3], "experts of one shape");
    }
    let _s = crate::prof::scope("kq.experts");
    let shared = Shared::new(x);
    let mut gu = vec![0f32; 2 * ws.len() * inter];
    let mut jobs: SmallVec<[Job<'_>; 16]> =
        ws.iter().flat_map(|[g, u, _]| [*g, *u]).zip(gu.chunks_mut(inter)).map(|(w, y)| Job { w, a: shared.of(w), y }).collect();
    simd::rows(&mut jobs);
    drop(jobs);
    // The activations, quantized for the downs by the tasks that made them.
    let mut mids: SmallVec<[Acts; 8]> = ws.iter().map(|w| Acts::blank(w[2].kind, inter)).collect();
    let threads = rayon::current_num_threads();
    let span = (ws.len() * inter).div_ceil(threads).next_multiple_of(SPAN).min(inter.next_multiple_of(SPAN));
    let per = inter.div_ceil(span);
    let outs: SmallVec<[_; 8]> = mids.iter_mut().map(Acts::parts).collect();
    crate::flex::team::each(ws.len() * per, |t| {
        let (e, at) = (t / per, t % per * span);
        let len = span.min(inter - at);
        let mut act = SmallVec::<[f32; SPAN]>::from_slice(&gu[2 * e * inter + at..][..len]);
        crate::flex::elementwise::silu_mul_row(&mut act, &gu[(2 * e + 1) * inter + at..][..len]);
        // SAFETY: tasks own disjoint spans of whole blocks of `mids`, which
        // outlives the loop.
        unsafe { outs[e].fill(ws[e][2].kind, at, &act) };
    });
    drop(outs);
    let mut ys = vec![0f32; ws.len() * h];
    let mut jobs: SmallVec<[Job<'_>; 8]> = ws.iter().zip(&mids).zip(ys.chunks_mut(h)).map(|(([_, _, w], a), y)| Job { w, a, y }).collect();
    simd::rows(&mut jobs);
    drop(jobs);
    if ws.len() == 1 && weights == [1.0] {
        return Some(ys);
    }
    let mut out = vec![0f32; h];
    for (y, &w) in ys.chunks(h).zip(weights) {
        for (o, &v) in out.iter_mut().zip(y) {
            // Two roundings, as the per-expert sum.
            let scaled = w * v;
            *o += scaled;
        }
    }
    Some(out)
}

/// Where the tasks of [`experts_row`] put one row's activation blocks.
struct Parts {
    qs: usize,
    d: usize,
    bsums: usize,
}

impl Acts {
    /// One row of `inp` values, to be filled block by block.
    fn blank(kind: Kind, inp: usize) -> Self {
        let nb = inp / kind.block();
        Self { m: 1, nb, qs: vec![0; inp], d: vec![0.0; nb], bsums: vec![0; if kind == Kind::Q80 { 0 } else { nb * 16 }] }
    }

    fn parts(&mut self) -> Parts {
        Parts { qs: self.qs.as_mut_ptr() as usize, d: self.d.as_mut_ptr() as usize, bsums: self.bsums.as_mut_ptr() as usize }
    }
}

impl Parts {
    /// Quantizes `x`, the row's values from `at`.
    ///
    /// # Safety
    /// The row is alive, `at` starts a block, `x` is whole blocks inside the
    /// row, and nothing else touches them meanwhile.
    unsafe fn fill(&self, kind: Kind, at: usize, x: &[f32]) {
        let (b0, nb) = (at / kind.block(), x.len() / kind.block());
        let sums = if kind == Kind::Q80 { 0 } else { 16 };
        // SAFETY: the caller's.
        let (qs, d, bsums) = unsafe {
            (
                std::slice::from_raw_parts_mut((self.qs as *mut i8).add(at), x.len()),
                std::slice::from_raw_parts_mut((self.d as *mut f32).add(b0), nb),
                std::slice::from_raw_parts_mut((self.bsums as *mut i32).add(b0 * sums), nb * sums),
            )
        };
        Acts::fill(kind, x, qs, d, bsums);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::blocks;
    use super::*;

    /// Experts in one call have the bits of the experts one by one, on a
    /// team, on rayon and on one thread, and a mixed bank of block kinds.
    #[test]
    fn grouped_experts_are_the_single_ones() {
        let device = crate::backend::cpu_device();
        let (h, inter) = (512usize, 2816usize);
        let kinds = [[Kind::Q4K, Kind::Q4K, Kind::Q6K], [Kind::Q5K, Kind::Q80, Kind::Q80], [Kind::Q6K, Kind::Q4K, Kind::Q4K]];
        let ids: Vec<[burn::module::Param<burn::tensor::Tensor<2>>; 3]> = kinds
            .iter()
            .map(|k| {
                [(k[0], inter, h), (k[1], inter, h), (k[2], h, inter)]
                    .map(|(k, out, inp)| super::super::param(KQuantWeight::new(k, out, inp, blocks(k, out, inp)).unwrap(), &device, "grouped-experts"))
            })
            .collect();
        let sites: Vec<[Arc<Site>; 3]> = ids.iter().map(|p| std::array::from_fn(|i| super::super::site(&p[i].id).unwrap())).collect();
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..h).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let weights = [0.5f32, 0.3, 0.15];
        let one = |s: &[Arc<Site>; 3]| {
            let mut g = s[0].w.matmul(&x, 1);
            crate::flex::elementwise::silu_mul_row(&mut g, &s[1].w.matmul(&x, 1));
            s[2].w.matmul(&g, 1)
        };
        let mut want = vec![0f32; h];
        for (s, w) in sites.iter().zip(weights) {
            for (o, v) in want.iter_mut().zip(one(s)) {
                let scaled = w * v;
                *o += scaled;
            }
        }
        assert!(want.iter().any(|v| *v != 0.0));
        for n in [1usize, 3] {
            rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| {
                assert_eq!(experts_row(&sites, &weights, &x).unwrap(), want);
                crate::flex::team::scoped(|| assert_eq!(experts_row(&sites, &weights, &x).unwrap(), want));
            });
        }
        // One expert is a dense layer; products of one input at once.
        assert_eq!(experts_row(&sites[..1], &[1.0], &x).unwrap(), one(&sites[0]));
        let ups = [&*sites[0][1], &*sites[1][1], &*sites[2][1]];
        assert_eq!(products_row(&ups, &x).unwrap(), ups.map(|s| s.w.matmul(&x, 1)));
        // A site at another precision runs on its own path.
        sites[1][0].set_mode(super::super::F32);
        assert!(experts_row(&sites, &weights, &x).is_none());
        super::super::unregister(ids.iter().flatten().map(|p| p.id));
    }
}
