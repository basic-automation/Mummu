//! What [`crate::auto`] can turn on graphs of audio blocks, offered by the
//! blocks they hold: any graph with residual conv stacks, LSTMs or convs that
//! run in int8 has these, whatever model it is.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::ir::{Block, Graph};
use super::layers::MoeLayer;
use super::styled::{GATE_QUANTILES, ResStack, StackCalib, Stacks, TEAL_SPARSITY};
use crate::auto::QuantSite;
use crate::nn::ExpertPool;
use crate::nn::conv_moe::{ConvMoeSpec, Teal};
use crate::nn::lstm::{BiLstm, KEEP, LstmCalib, RANK};

/// One setting of the graphs, exact at 0.
pub struct Setting<'a> {
    pub name: &'static str,
    pub count: usize,
    pub set: Box<dyn Fn(usize) + 'a>,
    pub describe: Box<dyn Fn(usize) -> String>,
}

fn stacks<'a>(graphs: &[&'a Graph]) -> impl Iterator<Item = &'a Stacks> {
    graphs.iter().flat_map(|g| &g.nodes).filter_map(|n| if let Block::Stacks(s) = &n.block { Some(s) } else { None })
}

fn lstms<'a>(graphs: &[&'a Graph]) -> impl Iterator<Item = &'a MoeLayer<BiLstm>> {
    graphs.iter().flat_map(|g| &g.nodes).filter_map(|n| if let Block::Lstm { layer, exact: false } = &n.block { Some(layer) } else { None })
}

/// The settings `graphs` offer, mildest effect first.
#[must_use]
pub fn settings<'a>(graphs: &[&'a Graph]) -> Vec<Setting<'a>> {
    let mut out: Vec<Setting<'a>> = Vec::new();
    if let Some(levels) = stacks(graphs).next().map(|s| Arc::clone(&s.levels)) {
        let quiet: Vec<f32> = levels.thresholds.read().map(|t| t.clone()).unwrap_or_default();
        let droppable = stacks(graphs).filter(|s| s.drop_at.is_some()).count();
        let magnitudes = stacks(graphs).any(Stacks::has_magnitudes);
        let level = |pick: fn(&super::styled::Levels) -> &std::sync::atomic::AtomicUsize| -> Box<dyn Fn(usize)> {
            let levels = Arc::clone(&levels);
            Box::new(move |s| pick(&levels).store(s, Ordering::Relaxed))
        };
        out.push(Setting {
            name: "conv.frame_gate",
            count: quiet.len() + 1,
            set: level(|l| &l.gate),
            describe: Box::new(move |s| match s {
                0 => "off".into(),
                s => format!("skip below energy {:.3} ({:.0} % of sample frames)", quiet[s - 1], GATE_QUANTILES[s - 1] * 100.0),
            }),
        });
        out.push(Setting {
            name: "conv.branch_drop",
            count: droppable + 1,
            set: level(|l| &l.branch),
            describe: Box::new(|s| if s == 0 { "every stack".into() } else { format!("one stack less in the last {s} stages") }),
        });
        out.push(Setting {
            name: "conv.magnitude_threshold",
            count: if magnitudes { TEAL_SPARSITY.len() } else { 1 },
            set: level(|l| &l.teal),
            describe: Box::new(|s| format!("input-group sparsity {:.0} %", TEAL_SPARSITY[s] * 100.0)),
        });
    }
    let lstms: Vec<&'a MoeLayer<BiLstm>> = lstms(graphs).collect();
    if !lstms.is_empty() {
        let known = lstms.iter().all(|l| l.stats.is_some());
        let each = |set: fn(&BiLstm, usize)| -> Box<dyn Fn(usize) + 'a> {
            let lstms = lstms.clone();
            Box::new(move |s| lstms.iter().for_each(|l| set(l, s)))
        };
        out.push(Setting {
            name: "lstm.prune",
            count: if known { KEEP.len() } else { 1 },
            set: each(BiLstm::set_keep),
            describe: Box::new(|s| format!("keep {:.0} % of hidden units", KEEP[s] * 100.0)),
        });
        out.push(Setting {
            name: "lstm.low_rank",
            count: if known { RANK.len() } else { 1 },
            set: each(BiLstm::set_rank),
            describe: Box::new(|s| if s == 0 { "full rank".into() } else { format!("input projection of rank {:.0} % of its width", RANK[s] * 100.0) }),
        });
    }
    out
}

/// The expert pools of every layer that is one: `graphs`' feed-forward rows
/// are not among them.
#[must_use]
pub fn pools(graphs: &[&Graph]) -> Vec<Arc<ExpertPool>> {
    let mut out: Vec<Arc<ExpertPool>> = Vec::new();
    for n in graphs.iter().flat_map(|g| &g.nodes) {
        match &n.block {
            Block::Linear(l) | Block::AdaIn(l) | Block::AdaNorm(l) => out.push(Arc::clone(l.pool())),
            Block::Conv { layer, .. } => out.push(Arc::clone(layer.pool())),
            Block::ConvT(l) => out.push(Arc::clone(l.pool())),
            Block::Lstm { layer, .. } => out.push(Arc::clone(layer.pool())),
            Block::Stacks(s) => out.extend(s.stacks.iter().flat_map(ResStack::pools).cloned()),
            _ => {}
        }
    }
    out
}

/// The convs that can run in int8, those of one number together.
pub fn sites<'a>(graphs: impl IntoIterator<Item = &'a mut Graph>) -> Vec<(usize, &'a mut dyn QuantSite)> {
    let mut out: Vec<(usize, &mut dyn QuantSite)> = Vec::new();
    for n in graphs.into_iter().flat_map(|g| &mut g.nodes) {
        match &mut n.block {
            Block::Conv { layer, site: Some(k) } => out.push((*k, layer)),
            Block::Stacks(s) => {
                for r in &mut s.stacks {
                    let k = r.group;
                    out.extend(r.sites().map(|c| (k, c as &mut dyn QuantSite)));
                }
            }
            _ => {}
        }
    }
    out.sort_by_key(|(k, _)| *k);
    out
}

/// What the settings were calibrated to on the sample (cacheable).
#[derive(serde::Serialize, serde::Deserialize, Default)]
pub struct Calib {
    /// Frame-gate thresholds, one a level above 0.
    gate: Vec<f32>,
    /// Per residual stack, by its number, per layer.
    moe: Vec<Vec<Option<ConvMoeSpec>>>,
    teal: Vec<Vec<[Teal; 2]>>,
    lstm: Vec<Option<LstmCalib>>,
}

fn stacks_mut<'a>(graphs: &'a mut [&mut Graph]) -> Vec<&'a mut Stacks> {
    graphs.iter_mut().flat_map(|g| &mut g.nodes).filter_map(|n| if let Block::Stacks(s) = &mut n.block { Some(s) } else { None }).collect()
}

fn lstms_mut<'a>(graphs: &'a mut [&mut Graph]) -> impl Iterator<Item = &'a mut MoeLayer<BiLstm>> {
    graphs.iter_mut().flat_map(|g| &mut g.nodes).filter_map(|n| if let Block::Lstm { layer, exact: false } = &mut n.block { Some(layer) } else { None })
}

/// Every setting exact, and what they need recorded on the next runs.
pub fn begin_calibration(graphs: &mut [&mut Graph]) {
    for s in settings(&graphs.iter().map(|g| &**g).collect::<Vec<_>>()) {
        (s.set)(0);
    }
    stacks_mut(graphs).into_iter().for_each(Stacks::begin_calibration);
    lstms_mut(graphs).for_each(|l| l.begin_calibration());
}

/// Stop recording.
pub fn end_calibration(graphs: &mut [&mut Graph]) -> Calib {
    let (mut energy, mut each) = (Vec::new(), Vec::new());
    for s in stacks_mut(graphs) {
        let (e, stacks) = s.end_calibration();
        // Every node sees the same curve.
        if energy.is_empty() {
            energy = e;
        }
        each.extend(s.stacks.iter().map(|r| r.group).zip(stacks));
    }
    each.sort_by_key(|(k, _)| *k);
    energy.retain(|v| v.is_finite());
    energy.sort_by(f32::total_cmp);
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let at = |q: &f32| energy[((energy.len() as f32 * q) as usize).min(energy.len() - 1)];
    let gate = if energy.is_empty() { Vec::new() } else { GATE_QUANTILES.iter().map(at).collect() };
    let (moe, teal) = each.into_iter().map(|(_, c)| (c.moe, c.teal)).unzip();
    let lstm = lstms_mut(graphs)
        .map(|l| {
            l.end_calibration();
            l.stats.clone()
        })
        .collect();
    Calib { gate, moe, teal, lstm }
}

/// Install what [`end_calibration`] gave.
pub fn install(graphs: &mut [&mut Graph], c: &Calib) {
    let mut all: Vec<&mut ResStack> = Vec::new();
    for s in stacks_mut(graphs) {
        if let Ok(mut t) = s.levels.thresholds.write() {
            t.clone_from(&c.gate);
        }
        all.extend(&mut s.stacks);
    }
    all.sort_by_key(|r| r.group);
    for ((r, moe), teal) in all.into_iter().zip(&c.moe).zip(&c.teal) {
        r.install(&StackCalib { moe: moe.clone(), teal: teal.clone() });
    }
    for (l, stats) in lstms_mut(graphs).zip(&c.lstm) {
        l.stats.clone_from(stats);
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};

    use super::*;
    use crate::nn::conv::{Conv, ConvSpec, Pad};
    use crate::onboard::layers;
    use crate::onboard::styled::{Layer, Levels};
    use crate::onboard::{Modality, Origin};

    fn made<const D: usize>(shape: [usize; D], seed: u64) -> Tensor<D> {
        let mut s = seed;
        let v: Vec<f32> = (0..shape.iter().product())
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect();
        Tensor::from_data(TensorData::new(v, shape), &crate::backend::cpu_device())
    }

    fn conv(seed: u64) -> MoeLayer<Conv> {
        layers::conv(Conv::new(made([16, 16, 3], seed), Some(made([16], seed + 1)), ConvSpec::new(3).with_pad(Pad::Same)), layers::EXPERTS)
    }

    fn stack(group: usize, seed: u64) -> ResStack {
        let affine = |s| layers::linear(crate::nn::linear_from(made([4, 32], s), Some(made([32], s + 1))), layers::EXPERTS);
        let layer = |s: u64| Layer {
            convs: [conv(s), conv(s + 2)],
            norms: [affine(s + 4), affine(s + 6)],
            slopes: [made([1, 16, 1], s + 8).add_scalar(1.5), made([1, 16, 1], s + 9).add_scalar(1.5)],
        };
        ResStack::new(vec![layer(seed), layer(seed + 20)], group)
    }

    fn lstm(seed: u64, exact: bool) -> Block {
        let h = 8;
        let whh = made([2 * h * 4 * h], seed).into_data().try_into_vec::<f32>().unwrap();
        Block::Lstm { layer: layers::lstm(BiLstm::new(made([16, 8 * h], seed + 1), made([8 * h], seed + 2), whh, h)), exact }
    }

    /// Rows through two LSTMs and stacks: a graph no model here is.
    fn graph() -> Graph {
        let mut g = Graph::new(Modality::FeatureEncoder, 16, 0, Vec::new());
        for k in 0..3 {
            g.push(Block::Side(k), &[], k, Origin::Exact);
        }
        g.push(lstm(1, true), &[0], 0, Origin::Exact);
        g.push(lstm(5, false), &[0], 0, Origin::Exact);
        g.push(Block::Transpose, &[0], 0, Origin::Exact);
        g.push(Block::Conv { layer: conv(9), site: Some(2) }, &[0], 0, Origin::Exact);
        g.push(Block::Stacks(Stacks::new(vec![stack(1, 30), stack(0, 90)], Arc::new(Levels::default()), Some(1))), &[0, 1, 2], 0, Origin::Exact);
        g.outputs = vec![0];
        g.finalize().unwrap();
        g
    }

    fn run(g: &Graph) -> Vec<f32> {
        // Louder and louder: the first chunks are the quiet ones.
        let energy = Tensor::from_data(TensorData::new((0..50u8).map(f32::from).collect::<Vec<_>>(), [1, 1, 50]), &crate::backend::cpu_device());
        let side = [made([1, 400, 16], 70), made([1, 1, 4], 71), energy];
        g.run_all(&[], &side, &crate::backend::cpu_device()).remove(0).into_data().try_into_vec::<f32>().unwrap()
    }

    fn apart(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / a.iter().fold(0f32, |m, v| m.max(v.abs()))
    }

    /// Any graph with these blocks is offered their settings; each does
    /// something, and exact again is exact again.
    #[test]
    fn a_graphs_blocks_offer_their_settings() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut g = graph();
        let float = run(&g);
        let sites = sites([&mut g]);
        assert_eq!(sites.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [0, 0, 0, 0, 1, 1, 1, 1, 2]);
        for (_, s) in sites {
            s.quantise(None).unwrap();
        }
        let exact = run(&g);
        assert!(apart(&float, &exact) < 0.05, "int8 is near: {}", apart(&float, &exact));
        begin_calibration(&mut [&mut g]);
        let _ = run(&g);
        let calib = end_calibration(&mut [&mut g]);
        assert_eq!((calib.moe.len(), calib.teal.len(), calib.lstm.len()), (2, 2, 1), "the exact LSTM is left alone");
        install(&mut [&mut g], &calib);
        assert_eq!(run(&g), exact);
        for s in settings(&[&g]) {
            assert!(s.count > 1, "{}", s.name);
            (s.set)(s.count - 1);
            assert!(apart(&exact, &run(&g)) > 0.0, "{}: {} changes something", s.name, (s.describe)(s.count - 1));
            (s.set)(0);
            assert_eq!(run(&g), exact, "{}", s.name);
        }
        assert_eq!(settings(&[&g]).iter().map(|s| s.name).collect::<Vec<_>>(), ["conv.frame_gate", "conv.branch_drop", "conv.magnitude_threshold", "lstm.prune", "lstm.low_rank"]);
    }
}
