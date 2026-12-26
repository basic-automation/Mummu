//! What a graph's feed-forward layers run on: the rows of an [`ExpertPool`],
//! with the experts a router picks and those every token runs
//! ([`with_shared`]).
//!
//! [`ClusterView`] is an expert that is a set of neurons of whole weights:
//! columns of `gate`/`up` and rows of `down`, never copies, so nothing is
//! rounded a second time. The clusters of a partitioned pack
//! ([`crate::partition`]) are such sets; no router picks among them yet, and a
//! pack that has no more than them is refused ([`super::mixture`]).

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Int, Tensor, TensorData};

use super::ir::{Block, ExpertLayer, Graph};
use crate::nn::hadamard::LayerHadamard;
use crate::nn::{AlwaysOn, ExpertExec, ExpertPool, ExpertWeights, SwiGluMlp};

/// One expert: a set of neurons of a layer's whole weights.
pub struct ClusterView {
    whole: ExpertWeights,
    /// Neuron indices (ascending), on the weights' device.
    idx: Tensor<1, Int>,
    /// The same neurons as contiguous ranges (what the grouped path gathers).
    ranges: Vec<std::ops::Range<usize>>,
    /// The pool's router gate sample stride.
    stride: std::sync::atomic::AtomicUsize,
    tier: crate::tier::Tier,
}

impl ClusterView {
    fn new(whole: &ExpertWeights, neurons: &[usize]) -> Self {
        let device = whole.gate.val().device();
        let v: Vec<i32> = neurons.iter().map(|&j| i32::try_from(j).expect("neuron index fits i32")).collect();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(v, [neurons.len()]), (&device, crate::backend::int_dtype(&device)));
        // A native k-quant weight's value is a shape placeholder: its
        // site knows the real tier.
        let precision = match crate::nn::kquant::site(&whole.gate.id) {
            Some(s) => s.precision(),
            None => match whole.gate.val().dtype() {
                DType::QFloat(_) => crate::pack::Precision::Q4,
                _ => crate::pack::Precision::F32,
            },
        };
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
        for &j in neurons {
            match ranges.last_mut() {
                Some(r) if r.end == j => r.end += 1,
                _ => ranges.push(j..j + 1),
            }
        }
        Self { whole: whole.clone(), idx, ranges, stride: std::sync::atomic::AtomicUsize::new(1), tier: crate::tier::Tier { device: 0, precision } }
    }

    /// The view's gate activations: its columns of the layer's `gate`, read
    /// through the layer's own (possibly packed) blocks — the same kernel
    /// and terms the pool's grouped path uses for these columns.
    fn gate_act(&self, x: Tensor<2>) -> Tensor<2> {
        self.whole.act.apply(crate::nn::project_ranges_param(x, &self.whole.gate, &self.ranges, false))
    }
}

impl ExpertExec for ClusterView {
    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer's whole weights
    }

    fn view_ranges(&self) -> Option<&[std::ops::Range<usize>]> {
        Some(&self.ranges)
    }

    fn follow(&self, whole: &ExpertWeights) -> Option<Arc<dyn ExpertExec>> {
        let v = Self::new(whole, &self.ranges.iter().cloned().flatten().collect::<Vec<_>>());
        v.set_probe_stride(self.stride.load(std::sync::atomic::Ordering::Relaxed));
        Some(Arc::new(v))
    }

    fn set_probe_stride(&self, stride: usize) {
        self.stride.store(stride, std::sync::atomic::Ordering::Relaxed);
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.idx.device();
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&device, crate::backend::float_dtype(&device)));
        self.run_tensor(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("cluster output reads back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let up = crate::nn::project_ranges_param(x.clone(), &self.whole.up, &self.ranges, false);
        let act = self.gate_act(x).mul(up);
        crate::nn::project_ranges_param(act, &self.whole.down, &self.ranges, true)
    }

    fn gate_energy(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.idx.device();
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&device, crate::backend::float_dtype(&device)));
        // The router's sample of this unit's gate, as the pool's grouped
        // router reads it (same columns, same order, same scale).
        let probe = crate::nn::moe::probe_ranges(&self.ranges, self.stride.load(std::sync::atomic::Ordering::Relaxed));
        let scale = crate::nn::moe::probe_scale(&self.ranges, &probe);
        let g = self.whole.act.apply(crate::nn::project_ranges_param(xt, &self.whole.gate, &probe, false));
        let g = g.into_data().convert::<f32>().try_to_vec::<f32>().expect("gate reads back");
        let w = g.len() / rows.max(1);
        (0..rows).map(|r| g[r * w..(r + 1) * w].iter().map(|x| x * x).sum::<f32>() * scale).collect()
    }
}

fn whole_of(m: &SwiGluMlp) -> ExpertWeights {
    ExpertWeights {
        gate: m.gate_proj.weight.clone(),
        up: m.up_proj.weight.clone(),
        down: m.down_proj.weight.clone(),
        act: m.act,
    }
}

/// The whole weights of the router-less `layer`.
fn only(pool: &ExpertPool, layer: usize) -> AlwaysOn {
    pool.always(layer).pop().expect("a layer without a router keeps its whole weights")
}

/// One pool over `layers`: per layer its views (the near tier, covered by
/// the whole weights) then its `far` units (clusters held elsewhere).
fn pool_of_folded(
    layers: &[ExpertWeights],
    views: &[Vec<Vec<usize>>],
    folds: &[Option<LayerHadamard>],
    far: &[Vec<Arc<dyn ExpertExec>>],
) -> Arc<ExpertPool> {
    let slots = layers
        .iter()
        .zip(views)
        .enumerate()
        .map(|(l, (w, v))| {
            v.iter()
                .map(|n| Arc::new(ClusterView::new(w, n)) as Arc<dyn ExpertExec>)
                .chain(far.get(l).into_iter().flatten().cloned())
                .collect()
        })
        .collect();
    let pool = Arc::new(ExpertPool::new(slots));
    for (l, w) in layers.iter().enumerate() {
        pool.set_always(l, vec![AlwaysOn { weights: w.clone(), folds: folds[l].clone(), gate: None }]);
        pool.set_near(l, views[l].len());
    }
    pool
}

/// Join units held elsewhere (`far[layer]`: a partitioned FFN's remote
/// clusters) to `g`'s router-less rows as their far tier.
pub(crate) fn attach_far(g: &mut Graph, far: &[Vec<Arc<dyn ExpertExec>>]) {
    let Some(old) = g.nodes.iter().find_map(|n| n.block.unrouted().map(|p| Arc::clone(&p.pool))) else { return };
    let n = old.num_layers();
    let layers: Vec<ExpertWeights> = (0..n).map(|l| only(&old, l).weights).collect();
    let views: Vec<Vec<Vec<usize>>> = layers.iter().map(|w| vec![(0..w.gate.val().dims()[1]).collect()]).collect();
    let folds: Vec<Option<LayerHadamard>> = (0..n).map(|l| only(&old, l).folds).collect();
    let pool = pool_of_folded(&layers, &views, &folds, far);
    for (l, ni) in g.ffn_nodes().into_iter().enumerate() {
        g.nodes[ni].block = Block::Experts(ExpertLayer { pool: Arc::clone(&pool), layer: l, routed: None });
        if pool.has_far(l) && g.nodes[ni].inputs.len() == 1 {
            // A far tier also reads the residual the FFN adds onto.
            let residual = g.nodes[ni + 1].inputs[0];
            g.nodes[ni].inputs.push(residual);
            g.nodes[ni].take.push(false);
        }
    }
    g.finalize().expect("the graph stays well-formed");
}

/// The pool `g` routes in (one row per routed layer, routed and shared experts
/// alike).
#[must_use]
pub fn pool(g: &Graph) -> Option<Arc<ExpertPool>> {
    g.nodes.iter().find_map(|n| n.block.routed().map(|r| Arc::clone(&r.pool)))
}

/// A routed pool (`slots`, `[layer][expert]`) with the experts every token of
/// a layer runs beside those it is routed to (`shared[layer]`: each with its
/// gate, if it has one).
#[must_use]
pub fn with_shared(slots: Vec<Vec<Arc<dyn ExpertExec>>>, shared: Vec<Vec<(SwiGluMlp, Option<Param<Tensor<1>>>)>>) -> ExpertPool {
    assert_eq!(slots.len(), shared.len(), "one list of shared experts a routed layer");
    let pool = ExpertPool::new(slots);
    for (l, experts) in shared.into_iter().enumerate() {
        pool.set_always(l, experts.into_iter().map(|(m, gate)| AlwaysOn { weights: whole_of(&m), folds: None, gate }).collect());
    }
    pool
}

/// A pool whose layers have no other expert than the one given, with its folds
/// ([`crate::nn::hadamard`]): the layers ahead of a mixture's routed ones.
pub(super) fn leading(layers: Vec<(SwiGluMlp, Option<LayerHadamard>)>) -> ExpertPool {
    let pool = ExpertPool::new(layers.iter().map(|_| Vec::new()).collect());
    for (l, (m, folds)) in layers.into_iter().enumerate() {
        pool.set_always(l, vec![AlwaysOn { weights: whole_of(&m), folds, gate: None }]);
    }
    pool
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    fn mlp(hidden: usize, inter: usize, q4: bool, dev: &burn::tensor::Device) -> ExpertWeights {
        let w = |a: usize, b: usize| {
            let t = Tensor::<2>::random([a, b], Distribution::Uniform(-0.5, 0.5), dev);
            Param::from_tensor(if q4 { crate::quant::quantize_weight(crate::quant::QuantPolicy::Q4, t) } else { t })
        };
        ExpertWeights { gate: w(hidden, inter), up: w(hidden, inter), down: w(inter, hidden), act: crate::nn::Activation::Silu }
    }

    /// A far tier (clusters held elsewhere) joins the FFN's own row: at
    /// keep-all the row is the near tier's whole layer plus the far units'
    /// sum, bit for bit what a separate remote pool added onto the local
    /// layer, and the same FFN as the unsplit layer to rounding.
    #[test]
    fn a_far_tier_is_the_remote_share_in_the_same_row() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let dev = crate::backend::cpu_device();
        let (hidden, inter, near) = (64, 256, 128);
        let full = mlp(hidden, inter, false, &dev);
        let cols = |p: &Param<Tensor<2>>, r: std::ops::Range<usize>, dim: usize| Param::from_tensor(p.val().narrow(dim, r.start, r.len()));
        let local = ExpertWeights { gate: cols(&full.gate, 0..near, 1), up: cols(&full.up, 0..near, 1), down: cols(&full.down, 0..near, 0), act: crate::nn::Activation::Silu };
        let far: Vec<Arc<dyn ExpertExec>> = [near..near + 64, near + 64..inter]
            .into_iter()
            .map(|r| {
                let w = ExpertWeights { gate: cols(&full.gate, r.clone(), 1), up: cols(&full.up, r.clone(), 1), down: cols(&full.down, r, 0), act: crate::nn::Activation::Silu };
                Arc::new(crate::nn::DeviceExpert::new(w, dev.clone(), crate::tier::Tier { device: 1, precision: crate::pack::Precision::F32 }, 0)) as Arc<dyn ExpertExec>
            })
            .collect();
        let remote = ExpertPool::new(vec![far.clone()]);
        let pool = pool_of_folded(std::slice::from_ref(&local), &[vec![(0..near).collect()]], &[None], &[far]);
        assert_eq!((pool.near(0), pool.row_len(0), pool.has_far(0)), (1, 3, true));
        for rows in [1, 3] {
            let x = Tensor::<2>::random([rows, hidden], Distribution::Uniform(-1.0, 1.0), &dev);
            let got = pool.run_dense(0, x.clone(), None).expect("tiered row");
            let want = local.swiglu(x.clone()).add(remote.run_dense_pending(0, &x).and_then(crate::nn::moe::PendingRemote::resolve).expect("remote share"));
            assert_eq!(got.clone().into_data(), want.into_data(), "rows {rows}: near + far is the old local + remote");
            let d: f32 = (got - full.swiglu(x)).abs().max().into_scalar();
            assert!(d < 1e-4, "rows {rows}: tiered vs unsplit {d}");
        }
    }

    /// A partial keep runs every kept unit of a layer in one grouped call;
    /// it agrees with the units run one by one (which sum per-unit partials,
    /// so only to rounding), keeps fewer units as keep drops, and keep-all
    /// stays the whole layer.
    #[test]
    fn grouped_partial_keep_matches_units_alone() {
        // The experts-only hook is process-wide, the keep-all asserts
        // below are bit-exact, and the q4 path reads the flex switches:
        // hold both locks for the whole test.
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let dev = crate::backend::cpu_device();
        let (hidden, inter) = (64, 512);
        for q4 in [false, true] {
            let w = mlp(hidden, inter, q4, &dev);
            // 16 views of 32 neurons, interleaved so coalescing matters.
            let views: Vec<Vec<usize>> = (0..16).map(|u| ((u % 2) * 8 + u / 2) * 32).map(|s| (s..s + 32).collect()).collect();
            let pool = pool_of_folded(std::slice::from_ref(&w), &[views], &[None], &[]);
            for rows in [1, 4] {
                let x = Tensor::<2>::random([rows, hidden], Distribution::Uniform(-1.0, 1.0), &dev);
                let whole = pool.run_dense(0, x.clone(), None).expect("whole");
                assert_eq!(whole.clone().into_data(), w.swiglu(x.clone()).into_data(), "keep-all is the whole layer");
                if rows == 1 {
                    // Every unit kept through the grouped path: the whole
                    // layer's numerics, bit for bit (decode).
                    let all = pool.run_dense(0, x.clone(), Some((0.0, &[]))).expect("grouped all");
                    assert_eq!(all.into_data(), whole.into_data(), "q4 {q4}: grouped with every unit vs keep-all");
                }
                for keep in [0.75, 0.5, 0.25] {
                    pool.set_keep_fraction(keep);
                    let _ = pool.take_dense_rows();
                    let g = pool.run_dense(0, x.clone(), None).expect("grouped");
                    let (kept, offered) = pool.take_dense_rows();
                    assert!(kept < offered, "keep {keep}: {kept} of {offered}");
                    crate::nn::set_experts_only(true);
                    let a = pool.run_dense(0, x.clone(), None).expect("alone");
                    crate::nn::set_experts_only(false);
                    let scale = a.clone().abs().max().into_data().convert::<f32>().try_to_vec::<f32>().unwrap()[0].max(1e-3);
                    let d = (g.clone() - a).abs().max().into_data().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
                    // Or the layer measured keep-all faster and ran it whole.
                    let whole = (g - w.swiglu(x.clone())).abs().max().into_data().convert::<f32>().try_to_vec::<f32>().unwrap()[0];
                    assert!(d / scale < 1e-4 || whole == 0.0, "q4 {q4} rows {rows} keep {keep}: {d}");
                }
                pool.set_keep_fraction(1.0);
            }
        }
    }
}
