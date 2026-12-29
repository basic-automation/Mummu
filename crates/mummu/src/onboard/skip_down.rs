//! Skipping the down weights too: neurons reordered in memory at load,
//! switched-off ones at the end, so a level is a prefix.
//!
//! [`super::skip`] narrows an expert to the neurons that stay, which
//! already skips their down rows in the float layout. What it cannot do
//! is make the kept neurons one run: the down rows of the kept are
//! scattered through the stored weight, so nothing can be dropped from
//! memory as one piece, and a native k-quant expert is refused outright
//! because its down blocks are shared between neurons. Reordering at
//! load fixes the first and half of the second.
//!
//! The layout is fixed for every level, not chosen per level: neurons
//! the order never names first, in their own order, then the named ones
//! in reverse removal order (last to go first). Levels nest, so the
//! neurons that stay at any level are exactly a prefix of the layout,
//! and raising the level only shortens the prefix. A fixed list is what
//! avoids the parked `claude/neuron-layout` result, where each token
//! wanted different neurons and 96 to 98% of down groups stayed live:
//! here the switched-off set is the same for every token, so the tail
//! is dead for all of them at once.
//!
//! What reordering is exact for, and what it is not:
//!
//! - Float weights: gate and up columns and down rows permute exactly.
//!   [`reorder`] then [`prefix`] computes what [`super::skip::narrow`]
//!   computes, with the kept down rows one contiguous run at the front
//!   — the shape the drop-from-memory item needs.
//! - Native k-quant gate and up: a neuron is its own row of blocks, so
//!   rows permute exactly ([`reorder_rows`]) and a level is a row
//!   prefix, a window of the reordered bytes.
//! - Native k-quant down: a neuron is one input inside blocks of 256
//!   (32 for the flat kinds) shared with other neurons, each block
//!   under its own scales. Permuting neurons across blocks would move
//!   values under other blocks' scales, so no exact reorder gathers
//!   the switched-off at the end; [`down_prefix`] accepts only the
//!   case that is already exact (the kept prefix is whole original
//!   blocks) and refuses the rest by name. Closing that leg means
//!   re-quantizing the down weight in layout order or transposing it
//!   to a neuron-major layout — both change the answers, so both are a
//!   judged auto choice, not a silent load step (the parked
//!   `claude/neuron-layout` layout is exactly that, lossy by its own
//!   account). [`live_blocks`] counts what a level would actually
//!   save there, so the claim is measured, not assumed: with a removal
//!   order scattered through the blocks, every block still holds kept
//!   neurons at 20% off and the native down saving is nothing until
//!   the re-quantized form exists.

use burn::module::Param;
use burn::tensor::{DType, Int, Tensor, TensorData};

use super::skip::{Order, narrow};
use crate::nn::kquant::KQuantWeight;
use crate::nn::ExpertWeights;

/// Group `g`'s neurons in layout order: never named first, then named
/// in reverse removal order. The neurons that stay at any level are a
/// prefix of this (levels nest), of length [`kept_prefix`].
#[must_use]
pub fn layout(order: &Order, g: usize) -> Vec<u32> {
    let group = &order.groups[g];
    let mut named = vec![false; group.width as usize];
    for &n in &group.order {
        named[n as usize] = true;
    }
    let mut out: Vec<u32> = (0..group.width).filter(|n| !named[*n as usize]).collect();
    out.extend(group.order.iter().rev());
    out
}

/// How many of group `g`'s neurons stay at `level`: the length of the
/// layout prefix that runs.
#[must_use]
pub fn kept_prefix(order: &Order, g: usize, level: f32) -> usize {
    order.groups[g].width as usize - order.off_count(g, level)
}

/// `weights` with its neurons in `layout` order: gate and up columns
/// and down rows permuted, nothing else touched. The identity layout
/// returns the original parameters themselves, so level 0 of a model
/// whose order names nothing computes bit for bit what the untouched
/// model computes.
///
/// # Errors
/// A layout that is not a permutation of the expert's neurons, or a
/// weight in a form whose blocks are shared between neurons (a native
/// k-quant site, or quantized storage): those reorder by rows
/// ([`reorder_rows`]) or not exactly at all (the module docs).
pub fn reorder(weights: &ExpertWeights, layout: &[u32]) -> Result<ExpertWeights, String> {
    let neurons = weights.gate.val().dims()[1];
    check_permutation(layout, neurons)?;
    if layout.iter().enumerate().all(|(i, &n)| n as usize == i) {
        return Ok(weights.clone());
    }
    for p in [&weights.gate, &weights.up, &weights.down] {
        if crate::nn::kquant::site(&p.id).is_some() || matches!(p.val().dtype(), DType::QFloat(_)) {
            return Err("a quantized expert does not reorder as floats: its blocks are shared between neurons".into());
        }
    }
    let device = weights.gate.val().device();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(layout.iter().map(|&n| i64::from(n)).collect::<Vec<_>>(), [layout.len()]), (&device, crate::backend::int_dtype(&device)));
    let columns = |p: &Param<Tensor<2>>| Param::from_tensor(p.val().select(1, ids.clone()));
    Ok(ExpertWeights { gate: columns(&weights.gate), up: columns(&weights.up), down: Param::from_tensor(weights.down.val().select(0, ids)), act: weights.act })
}

/// The first `kept` neurons of reordered `weights`: the level's prefix,
/// down rows one run at the front. Computes what
/// [`super::skip::narrow`] on the kept set computes.
///
/// # Errors
/// As [`super::skip::narrow`].
pub fn prefix(weights: &ExpertWeights, kept: usize) -> Result<ExpertWeights, String> {
    narrow(weights, &(0..kept as u32).collect::<Vec<_>>())
}

/// A native weight's rows in `layout` order, copied block for block:
/// exact, because a row is whole blocks. For gate and up a row is a
/// neuron, so a level afterwards is `split_rows(0..kept)`, a window
/// of these bytes with the switched-off rows behind it.
///
/// # Errors
/// A layout that is not a permutation of the weight's rows.
pub fn reorder_rows(w: &KQuantWeight, layout: &[u32]) -> Result<KQuantWeight, String> {
    check_permutation(layout, w.out)?;
    let bytes: Vec<u8> = layout.iter().flat_map(|&o| w.split_rows(o as usize..o as usize + 1).gathered()).collect();
    KQuantWeight::new(w.kind, w.out, w.inp, bytes).ok_or_else(|| "reordered rows are not whole blocks".to_string())
}

/// The native down weight of a level, when it is exact as stored: the
/// kept prefix of `layout` must be whole original input blocks, in
/// which case it is a column window of the file's own bytes. Anything
/// else would move values under other blocks' scales.
///
/// # Errors
/// The kept neurons are not whole original blocks — the usual case,
/// named so the caller falls back instead of quietly re-quantizing.
pub fn down_prefix(w: &KQuantWeight, layout: &[u32], kept: usize) -> Result<KQuantWeight, String> {
    check_permutation(layout, w.inp)?;
    if kept == 0 || kept > w.inp {
        return Err(format!("keeping {kept} of {} down inputs", w.inp));
    }
    let block = w.kind.block();
    let whole = kept.is_multiple_of(block) && layout[..kept].iter().all(|&n| (n as usize) < kept);
    if !whole {
        return Err(format!("the kept down neurons are not whole {block}-value blocks of the file: skipping them exactly needs a re-quantized or transposed down weight"));
    }
    Ok(w.split_cols(&(0..kept)))
}

/// Of group `g`'s down blocks of `block` neurons, how many still hold
/// a kept neuron at `level`, and how many there are: what skipping
/// whole blocks would save, before any re-quantized form exists.
#[must_use]
pub fn live_blocks(order: &Order, g: usize, level: f32, block: usize) -> (usize, usize) {
    let width = order.groups[g].width as usize;
    let blocks = width.div_ceil(block.max(1));
    let mut live = vec![false; blocks];
    for n in order.kept(g, level) {
        live[n as usize / block.max(1)] = true;
    }
    (live.iter().filter(|&&l| l).count(), blocks)
}

fn check_permutation(layout: &[u32], width: usize) -> Result<(), String> {
    if layout.len() != width {
        return Err(format!("a layout of {} for {width} neurons", layout.len()));
    }
    let mut seen = vec![false; width];
    for &n in layout {
        let Some(slot) = seen.get_mut(n as usize) else { return Err(format!("neuron {n} of {width}")) };
        if *slot {
            return Err(format!("neuron {n} laid out twice"));
        }
        *slot = true;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::kquant::Kind;
    use crate::nn::Activation;
    use burn::tensor::Device;
    use mummu_num::f32_from_usize;

    fn weights(device: &Device) -> ExpertWeights {
        // [hidden 3, neurons 5] gate/up, [5, 3] down; no two alike.
        let t = |seed: f32, dims: [usize; 2]| {
            let n = dims[0] * dims[1];
            Param::from_tensor(Tensor::<2>::from_data(TensorData::new((0..n).map(|i| ((f32_from_usize(i) + seed) % 7.0 - 3.0) * 0.25).collect::<Vec<_>>(), dims), device))
        };
        ExpertWeights { gate: t(0.0, [3, 5]), up: t(2.0, [3, 5]), down: t(4.0, [5, 3]), act: Activation::Silu }
    }

    fn order() -> Order {
        super::super::skip::Order::new(vec![super::super::skip::Group { width: 5, order: vec![3, 0, 4] }]).expect("a sound order")
    }

    fn values(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_into_vec::<f32>().expect("read back")
    }

    #[test]
    fn every_level_is_a_prefix_of_the_layout() {
        let order = order();
        assert_eq!(layout(&order, 0), [1, 2, 4, 0, 3], "never named, then named last-to-go first");
        for level in [0.0, 0.2, 0.4, 0.6, 1.0] {
            let kept = kept_prefix(&order, 0, level);
            let mut prefix: Vec<u32> = layout(&order, 0)[..kept].to_vec();
            prefix.sort_unstable();
            assert_eq!(prefix, order.kept(0, level), "level {level} keeps its prefix");
        }
    }

    #[test]
    fn reordered_prefix_computes_what_narrowing_computes() {
        let device = crate::backend::cpu_device();
        let (w, order) = (weights(&device), order());
        let x = Tensor::<2>::from_data(TensorData::new(vec![0.5, -1.0, 2.0, 1.0, 0.25, -0.5], [2, 3]), &device);
        let laid = reorder(&w, &layout(&order, 0)).expect("float weights reorder");
        let (a, b) = (values(laid.swiglu(x.clone())), values(w.swiglu(x.clone())));
        assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6), "reordering alone changes nothing: {a:?} vs {b:?}");
        for level in [0.2, 0.4, 0.6, 1.0] {
            let cut = prefix(&laid, kept_prefix(&order, 0, level)).expect("a prefix");
            let narrowed = narrow(&w, &order.kept(0, level)).expect("narrows");
            assert_eq!(cut.down.val().dims(), narrowed.down.val().dims());
            let (a, b) = (values(cut.swiglu(x.clone())), values(narrowed.swiglu(x.clone())));
            assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-6), "level {level}: {a:?} against narrowed {b:?}");
        }
        let same = reorder(&w, &[0, 1, 2, 3, 4]).expect("the identity layout");
        assert_eq!((same.gate.id, same.up.id, same.down.id), (w.gate.id, w.up.id, w.down.id), "the original parameters, bit for bit");
        assert!(reorder(&w, &[0, 1, 2, 3, 3]).is_err(), "named twice");
        assert!(reorder(&w, &[0, 1, 2, 3]).is_err(), "short a neuron");
    }

    /// A Q8_0 weight of `out` rows: scale 1, codes the row's own index.
    fn q80(out: usize, inp: usize) -> KQuantWeight {
        let mut bytes = Vec::new();
        for o in 0..out {
            for _ in 0..inp / 32 {
                bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                bytes.extend(std::iter::repeat_n(o as u8, 32));
            }
        }
        KQuantWeight::new(Kind::Q80, out, inp, bytes).expect("whole blocks")
    }

    #[test]
    fn native_rows_reorder_exactly_and_a_level_is_a_prefix() {
        let w = q80(5, 64);
        let laid = reorder_rows(&w, &[1, 2, 4, 0, 3]).expect("rows permute");
        let rows = |w: &KQuantWeight| w.dequantize_out_in().chunks_exact(64).map(|r| r[0]).collect::<Vec<_>>();
        assert_eq!(rows(&laid), [1.0, 2.0, 4.0, 0.0, 3.0], "each row's blocks moved whole");
        assert_eq!(rows(&laid.split_rows(0..3)), [1.0, 2.0, 4.0], "the level is a window");
        assert!(reorder_rows(&w, &[0, 1, 2, 3]).is_err(), "short a row");
    }

    #[test]
    fn native_down_is_exact_only_in_whole_blocks() {
        // Down shape: hidden rows, neuron inputs in 32-value blocks.
        let w = q80(3, 64);
        let identity: Vec<u32> = (0..64).collect();
        let cut = down_prefix(&w, &identity, 32).expect("whole original blocks");
        assert_eq!((cut.out, cut.inp), (3, 32));
        let mut scattered = identity.clone();
        scattered.swap(0, 40);
        assert!(down_prefix(&w, &scattered, 32).is_err(), "a kept neuron from the second block");
        assert!(down_prefix(&w, &identity, 40).is_err(), "not whole blocks");
        assert!(down_prefix(&w, &identity, 0).is_err(), "none kept");
    }

    #[test]
    fn live_blocks_counts_what_block_skipping_would_save() {
        // 512 neurons, removal order scattered: at 20% off every
        // 256-block still holds kept neurons, so native down saves
        // nothing; clustered at the end, it saves whole blocks.
        let scattered = Order::new(vec![super::super::skip::Group { width: 512, order: (0..512).step_by(5).collect() }]).expect("sound");
        assert_eq!(live_blocks(&scattered, 0, 0.2, 256), (2, 2));
        let clustered = Order::new(vec![super::super::skip::Group { width: 512, order: (256..512).collect() }]).expect("sound");
        assert_eq!(live_blocks(&clustered, 0, 0.5, 256), (1, 2));
        assert_eq!(live_blocks(&clustered, 0, 0.0, 256), (2, 2));
    }
}
