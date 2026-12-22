//! Dense → `MoE` on onboarding, for every graph: each dense `SwiGLU` FFN
//! becomes one row of a shared [`ExpertPool`], and the pool is the only FFN
//! path there is.
//!
//! **Exact by construction.** The pool keeps the layer's own weights whole
//! ([`ExpertPool::set_whole`]) and its experts are *views* into them — sets
//! of neuron columns of `gate`/`up` and rows of `down`, never copies. So:
//!
//! - no second rounding: every quantized block is the loader's own;
//! - keep-all (the baseline every model pays) runs the whole layer as one
//!   matmul per projection — bit-identical to the dense FFN, same weights
//!   and summation order (a SUM of per-cluster outputs could not be: the
//!   down projection's partials would add in another order);
//! - lossy keep-fractions (auto's to choose — the tuning is parked until
//!   every model is on this path) route per row over the views.
//!
//! [`convert`] makes the conversion with one all-neuron view per layer, so
//! onboarding costs nothing. [`partition`] replaces the views with
//! `MoEfication` clusters ([`crate::partition::cluster_neurons`]; balanced
//! k-means, persisted per weights id) whole quant blocks at a time.

use std::sync::Arc;

use burn::module::Param;
use burn::tensor::{DType, Int, Tensor, TensorData};

use super::ir::{Block, Graph, PartFfn};
use crate::nn::hadamard::LayerHadamard;
use crate::nn::{ExpertExec, ExpertPool, ExpertWeights, SwiGluMlp};

/// Bump when the clustering or its cache format changes.
const PASS_VERSION: u32 = 2;
/// Neurons move between clusters in whole quant blocks (the Q4S block along
/// the neuron axis of `gate`/`up`), so a view never splits a block.
pub(crate) const CLUSTER_BLOCK: usize = 32;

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

    /// A projection's weight, float (a quantized one is read through its
    /// own blocks: dequantized, never re-rounded).
    fn float(p: &Param<Tensor<2>>) -> Tensor<2> {
        let t = crate::nn::kquant::value(p);
        match t.dtype() {
            DType::QFloat(_) => t.dequantize(),
            _ => t,
        }
    }

    /// The view's gate activations: its columns of the layer's `gate`, read
    /// through the layer's own (possibly packed) blocks — the same kernel
    /// and terms the pool's grouped path uses for these columns.
    fn gate_act(&self, x: Tensor<2>) -> Tensor<2> {
        burn::tensor::activation::silu(crate::nn::project_ranges_param(x, &self.whole.gate, &self.ranges, false))
    }
}

impl ExpertExec for ClusterView {
    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    fn stageable(&self) -> bool {
        true
    }

    fn is_staged(&self) -> bool {
        false
    }

    fn stage_bytes(&self) -> u64 {
        let [hidden, _] = self.whole.gate.val().dims();
        4 * 3 * (hidden * self.idx.dims()[0]) as u64
    }

    /// The view's neurons materialised on `device` (dequantized once, the
    /// arithmetic of [`Self::run_tensor`]).
    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        let take = |p: &Param<Tensor<2>>, dim: usize| Param::from_tensor(Self::float(p).select(dim, self.idx.clone()).to_device(device));
        let w = ExpertWeights { gate: take(&self.whole.gate, 1), up: take(&self.whole.up, 1), down: take(&self.whole.down, 0) };
        let bytes = self.stage_bytes();
        Some(Arc::new(crate::nn::DeviceExpert::new(w, device.clone(), self.tier, bytes)))
    }

    fn resident_bytes(&self) -> u64 {
        0 // a view: the bytes belong to the layer's whole weights
    }

    fn view_ranges(&self) -> Option<&[std::ops::Range<usize>]> {
        Some(&self.ranges)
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
        let g = burn::tensor::activation::silu(crate::nn::project_ranges_param(xt, &self.whole.gate, &probe, false));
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
    }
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
        pool.set_whole_folded(l, w.clone(), folds[l].clone());
        pool.set_near(l, views[l].len());
    }
    pool
}

/// Give row `layer` of `pool` other whole weights for the same neurons (the
/// layer moved to another device or level): its views are made again over
/// them, its far tier and settings stay.
pub(crate) fn replace_whole(pool: &ExpertPool, layer: usize, whole: ExpertWeights, folds: Option<LayerHadamard>) {
    // Every unit with ranges is a view into the whole weights: a dense FFN's
    // clusters, or a routed row's shared expert.
    for e in 0..pool.row_len(layer) {
        let neurons: Option<Vec<usize>> = pool.home(layer, e).view_ranges().map(|r| r.iter().cloned().flatten().collect());
        if let Some(n) = neurons {
            pool.swap(layer, e, Arc::new(ClusterView::new(&whole, &n)));
        }
    }
    pool.set_whole_folded(layer, whole, folds);
}

/// Join units held elsewhere (`far[layer]`: a partitioned FFN's remote
/// clusters) to `g`'s dense FFN rows as their far tier.
pub(crate) fn attach_far(g: &mut Graph, far: &[Vec<Arc<dyn ExpertExec>>]) {
    let Some(old) = pool(g) else { return };
    let n = old.num_layers();
    let layers: Vec<ExpertWeights> = (0..n).map(|l| old.whole_weights(l).expect("a converted layer keeps its whole weights")).collect();
    let views: Vec<Vec<Vec<usize>>> = layers.iter().map(|w| vec![(0..w.gate.val().dims()[1]).collect()]).collect();
    let folds: Vec<Option<LayerHadamard>> = (0..n).map(|l| old.whole_folds(l)).collect();
    let pool = pool_of_folded(&layers, &views, &folds, far);
    for (l, ni) in g.ffn_nodes().into_iter().enumerate() {
        g.nodes[ni].block = Block::Ffn(PartFfn { pool: Arc::clone(&pool), layer: l });
        if pool.has_far(l) && g.nodes[ni].inputs.len() == 1 {
            // A far tier also reads the residual the FFN adds onto.
            let residual = g.nodes[ni + 1].inputs[0];
            g.nodes[ni].inputs.push(residual);
            g.nodes[ni].take.push(false);
        }
    }
    g.finalize().expect("the graph stays well-formed");
}

/// Convert dense FFNs (`mlps`, in layer order) into one shared pool: one
/// all-neuron view per layer until [`partition`] clusters them. The
/// returned parts go into the graph's FFN nodes.
#[must_use]
pub fn convert(mlps: &[SwiGluMlp]) -> Vec<PartFfn> {
    convert_folded(mlps, &vec![None; mlps.len()])
}

/// [`convert`] for FFNs whose weights are partly stored in a folded
/// Hadamard basis (`folds`, per FFN): keep-all applies the folds exactly.
/// A layer with a folded `down` keeps one all-neuron view (its rotation
/// mixes every neuron, so no subset is a valid expert).
#[must_use]
pub fn convert_folded(mlps: &[SwiGluMlp], folds: &[Option<LayerHadamard>]) -> Vec<PartFfn> {
    convert_tiered(mlps, folds, &[])
}

/// [`convert_folded`] with each FFN's clusters held on other devices
/// (`far[layer]`, e.g. a partitioned pack's remote share) joined to its row
/// as the far tier: one pool, one row per FFN.
#[must_use]
pub fn convert_tiered(mlps: &[SwiGluMlp], folds: &[Option<LayerHadamard>], far: &[Vec<Arc<dyn ExpertExec>>]) -> Vec<PartFfn> {
    let layers: Vec<ExpertWeights> = mlps.iter().map(whole_of).collect();
    let views: Vec<Vec<Vec<usize>>> = layers.iter().map(|w| vec![(0..w.gate.val().dims()[1]).collect()]).collect();
    let pool = pool_of_folded(&layers, &views, folds, far);
    (0..layers.len()).map(|layer| PartFfn { pool: Arc::clone(&pool), layer }).collect()
}

/// The pool of `g`'s FFNs (all FFN nodes share one).
#[must_use]
pub fn pool(g: &Graph) -> Option<Arc<ExpertPool>> {
    g.nodes.iter().find_map(|n| match &n.block {
        Block::Ffn(p) => Some(Arc::clone(&p.pool)),
        _ => None,
    })
}

fn host(t: Tensor<2>) -> Vec<f32> {
    let t = match t.dtype() {
        DType::QFloat(_) => t.dequantize(),
        _ => t,
    };
    t.into_data().convert::<f32>().try_to_vec::<f32>().expect("FFN weight reads back as f32")
}

/// The persisted block clustering of FFN `layer`, or a fresh one: balanced
/// k-means over whole [`CLUSTER_BLOCK`]-neuron blocks (each block's feature
/// is its neurons' mean `gate ‖ up` vector). Returns neuron lists.
fn clusters(id: &str, layer: usize, w: &ExpertWeights, want: usize) -> Vec<Vec<usize>> {
    // Shapes only: a persisted clustering never dequantizes the weights.
    let [hidden, inter] = w.gate.val().dims();
    let blocks = inter / CLUSTER_BLOCK;
    let count = crate::partition::cluster_count(blocks, want, 1);
    let key = format!("onboard-blocks-v{PASS_VERSION}-{id}-c{count}-l{layer}");
    let perm = crate::persist::read(&key)
        .and_then(|s| serde_json::from_str::<Vec<usize>>(&s).ok())
        .filter(|p| p.len() == blocks)
        .unwrap_or_else(|| {
            let gate = host(crate::nn::kquant::value(&w.gate));
            let up = host(crate::nn::kquant::value(&w.up));
            debug_assert_eq!(gate.len(), hidden * inter, "gate is [hidden, inter]");
            // Mean feature per block.
            let mean = |m: &[f32]| -> Vec<f32> {
                let mut out = vec![0f32; hidden * blocks];
                for h in 0..hidden {
                    for b in 0..blocks {
                        let row = &m[h * inter + b * CLUSTER_BLOCK..h * inter + (b + 1) * CLUSTER_BLOCK];
                        out[h * blocks + b] = row.iter().sum::<f32>() / CLUSTER_BLOCK as f32;
                    }
                }
                out
            };
            let (perm, _) = crate::partition::cluster_neurons(&mean(&gate), &mean(&up), hidden, blocks, count, layer as u64);
            if !id.is_empty()
                && let Ok(s) = serde_json::to_string(&perm)
            {
                crate::persist::write(&key, &s);
            }
            perm
        });
    perm.chunks(blocks / count)
        .map(|bs| {
            let mut n: Vec<usize> = bs.iter().flat_map(|&b| b * CLUSTER_BLOCK..(b + 1) * CLUSTER_BLOCK).collect();
            n.sort_unstable();
            n
        })
        .collect()
}

/// Cluster every FFN of `g` into about `want` experts per layer (views
/// over whole quant blocks) — what a lossy keep-fraction routes over.
/// Keep-all is unchanged (the whole layer, fused). `id` keys the cache.
pub fn partition(g: &mut Graph, id: &str, want: usize) {
    let ffns = g.ffn_nodes();
    let Some(old) = pool(g) else { return };
    let layers: Vec<ExpertWeights> = (0..old.num_layers())
        .map(|l| old.whole_weights(l).expect("a converted layer keeps its whole weights"))
        .collect();
    let folds: Vec<Option<LayerHadamard>> = (0..layers.len()).map(|l| old.whole_folds(l)).collect();
    let views: Vec<Vec<Vec<usize>>> = layers
        .iter()
        .enumerate()
        .map(|(l, w)| match &folds[l] {
            // Folded bases need the rotation inside each view: not yet.
            Some(_) => vec![(0..w.gate.val().dims()[1]).collect()],
            None => clusters(id, l, w, want),
        })
        .collect();
    let far: Vec<Vec<Arc<dyn ExpertExec>>> = (0..layers.len()).map(|l| old.far_units(l)).collect();
    let pool = pool_of_folded(&layers, &views, &folds, &far);
    pool.set_keep_fraction(old.keep_fraction());
    pool.set_probe_stride(old.probe_stride());
    for (l, &ni) in ffns.iter().enumerate() {
        g.nodes[ni].block = Block::Ffn(PartFfn { pool: Arc::clone(&pool), layer: l });
    }
}

/// A routed pool (`slots`, `[layer][expert]`) with each layer's shared
/// expert (`shared[layer]`) joined as one more unit of the same row: an
/// all-neuron view whose whole weights run fused at keep-all
/// ([`ExpertPool::run_dense`]) — routed and shared experts in one pool.
#[must_use]
pub fn with_shared(slots: Vec<Vec<Arc<dyn ExpertExec>>>, shared: &[SwiGluMlp]) -> ExpertPool {
    assert_eq!(slots.len(), shared.len(), "one shared expert per routed layer");
    let wholes: Vec<ExpertWeights> = shared.iter().map(whole_of).collect();
    let slots = slots
        .into_iter()
        .zip(&wholes)
        .map(|(mut row, w)| {
            row.push(Arc::new(ClusterView::new(w, &(0..w.gate.val().dims()[1]).collect::<Vec<_>>())) as Arc<dyn ExpertExec>);
            row
        })
        .collect();
    let pool = ExpertPool::new(slots);
    for (l, w) in wholes.into_iter().enumerate() {
        pool.set_whole(l, w);
    }
    pool
}

/// A dense `fc2(gelu(fc1(x)))` FFN (biased; Whisper/BERT-style) as one pool
/// unit: the whole layer, run as it was — the keep-all baseline for an FFN
/// whose expert form (a GELU [`ExpertExec`] family) is not split yet.
pub struct GeluMlp {
    pub fc1: burn::nn::Linear,
    pub fc2: burn::nn::Linear,
}

impl GeluMlp {
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let [n, h] = x.dims();
        let y = crate::nn::linear(&self.fc2, burn::tensor::activation::gelu(crate::nn::linear(&self.fc1, x.reshape([1, n, h]))));
        y.reshape([n, h])
    }
}

impl ExpertExec for GeluMlp {
    fn tier(&self) -> crate::tier::Tier {
        crate::tier::Tier { device: 0, precision: crate::pack::Precision::F32 }
    }

    fn stageable(&self) -> bool {
        true
    }

    fn is_staged(&self) -> bool {
        false
    }

    fn stage_bytes(&self) -> u64 {
        4 * (self.fc1.weight.val().dims().iter().product::<usize>() + self.fc2.weight.val().dims().iter().product::<usize>()) as u64
    }

    fn copy_to(&self, device: &burn::tensor::Device) -> Option<Arc<dyn ExpertExec>> {
        Some(Arc::new(Self { fc1: crate::nn::linear_copied_to(&self.fc1, device), fc2: crate::nn::linear_copied_to(&self.fc2, device) }))
    }

    fn resident_bytes(&self) -> u64 {
        0 // the layer's own weights
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let device = self.fc1.weight.val().device();
        let xt = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [rows, hidden]), (&device, crate::backend::float_dtype(&device)));
        self.forward(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("FFN output reads back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x)
    }
}

/// Dense GELU FFNs (`(fc1, fc2)` per layer) as rows of one shared pool,
/// one whole-layer unit each.
#[must_use]
pub fn convert_gelu(mlps: Vec<GeluMlp>) -> Vec<PartFfn> {
    let n = mlps.len();
    let pool = Arc::new(ExpertPool::new(mlps.into_iter().map(|m| vec![Arc::new(m) as Arc<dyn ExpertExec>]).collect()));
    (0..n).map(|layer| PartFfn { pool: Arc::clone(&pool), layer }).collect()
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
        ExpertWeights { gate: w(hidden, inter), up: w(hidden, inter), down: w(inter, hidden) }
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
        let local = ExpertWeights { gate: cols(&full.gate, 0..near, 1), up: cols(&full.up, 0..near, 1), down: cols(&full.down, 0..near, 0) };
        let far: Vec<Arc<dyn ExpertExec>> = [near..near + 64, near + 64..inter]
            .into_iter()
            .map(|r| {
                let w = ExpertWeights { gate: cols(&full.gate, r.clone(), 1), up: cols(&full.up, r.clone(), 1), down: cols(&full.down, r, 0) };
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
