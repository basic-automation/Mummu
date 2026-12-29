//! Several one-row products as one parallel call.
//!
//! A decode step is products too short to share well: each one alone wakes
//! the threads, waits for the slowest and leaves the memory idle in between.

use std::sync::OnceLock;

use super::{Acts, KQuantWeight, NATIVE, Ordering, Site, SmallVec, simd};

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
        // Quantizing a wide row splits over the pool: made outside the
        // cell's lock (`init::once`), so a worker waiting in it can take
        // up another expert that reads these same acts.
        crate::init::once(&self.acts[usize::from(w.kind.is_flat())], || Acts::of(w.kind, self.x, 1, w.inp))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Kind, tests::blocks};
    use super::*;

    /// Products of one row in one call have the bits of each on its own,
    /// whatever their block kinds and heights.
    #[test]
    fn grouped_products_are_the_single_ones() {
        let device = crate::backend::cpu_device();
        let inp = 512;
        let ids = [(Kind::Q4K, 2816), (Kind::Q80, 100), (Kind::Q6K, 40)]
            .map(|(k, out)| super::super::param(KQuantWeight::new(k, out, inp, blocks(k, out, inp)).unwrap(), &device, "grouped-products"));
        let sites = ids.each_ref().map(|p| super::super::site(&p.id).unwrap());
        let sites = sites.each_ref().map(|s| &**s);
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f32> = (0..inp).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let want = sites.map(|s| s.w.matmul(&x, 1));
        for n in [1usize, 3] {
            rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| {
                assert_eq!(products_row(&sites, &x).unwrap(), want);
                crate::flex::team::scoped(|| assert_eq!(products_row(&sites, &x).unwrap(), want));
            });
        }
        // A site at another precision runs on its own path.
        sites[1].set_mode(super::super::F32);
        assert!(products_row(&sites, &x).is_none());
        super::super::unregister(ids.iter().map(|p| p.id));
    }
}
