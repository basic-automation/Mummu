//! The on-device fine-tune loop: LoRA deltas trained where the model runs,
//! producing exactly the PEFT-shaped artifact [`super::lora`] consumes
//! (merge-on-load and unmerged alike).
//!
//! Shape of the loop, deliberately small:
//!
//! - The base graph is frozen. The only trainable tensors are each target's
//!   `lora_A` / `lora_B` pair, in the unmerged representation, injected into
//!   the plain forward ([`super::reference::Reference::forward_deltas`]) at
//!   the graph's `Linear` nodes. Burn's autodiff carries the gradient from
//!   the loss back to those leaves and nowhere else.
//! - An [`Example`] is a token sequence with a `train_from` boundary: the
//!   loss is next-token cross-entropy over the completion only, so a
//!   learn-by-format example (a fixed prompt shape, the answer to learn)
//!   never trains on its own prompt.
//! - Adam, one example a step, global-norm clipping. `A` starts small
//!   random (deterministic from the config seed), `B` starts at zero, so
//!   step zero is the base model exactly, as PEFT inits it.
//! - [`Trainer::export`] writes `adapter_config.json` +
//!   `adapter_model.safetensors` that [`super::lora::Adapter::open`] reads
//!   back — the round trip is pinned by a test.
//!
//! Limits, stated plainly: targets are the graph's `Linear` nodes (tower
//! feed-forward projections and the widening projection today); attention
//! and expert projections live inside their blocks and get targets when
//! the hot-swap item gives nodes module names. The plain forward's expert
//! path runs on the host, so no gradient crosses an `Experts` node — the
//! residual stream carries it around. The graph should be built on the
//! autodiff device (`device.autodiff()`) so its tensors and the leaves
//! share one backend; a real-model personalization run is release testing.

use std::path::Path;

use burn::tensor::{Device, Tensor, TensorData, activation};

use super::ir::{Block, Graph};
use super::lora::Delta;
use super::reference::Reference;
use crate::models::CausalLm as _;

/// One training sequence: loss over `ids[train_from..]`, each predicted
/// from the position before it. `train_from` is at least 1 (the first
/// trained token needs a predecessor) and below `ids.len()`.
#[derive(Debug, Clone)]
pub struct Example {
    /// Prompt and completion together, as the model reads them.
    pub ids: Vec<u32>,
    /// First trained position.
    pub train_from: usize,
}

/// A graph `Linear` node a delta can train on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearTarget {
    /// Node index in the graph.
    pub node: usize,
    /// Input width A reads.
    pub input: usize,
    /// Output width B writes.
    pub output: usize,
}

/// Every `Linear` node of `g`, in node order: the targets on offer.
#[must_use]
pub fn linear_targets(g: &Graph) -> Vec<LinearTarget> {
    g.nodes
        .iter()
        .enumerate()
        .filter_map(|(node, n)| match &n.block {
            Block::Linear(l) => {
                let [input, output] = l.inner().weight.dims();
                Some(LinearTarget { node, input, output })
            }
            _ => None,
        })
        .collect()
}

/// How a fine-tune runs. Defaults are PEFT's usual small-adapter shape.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// LoRA rank.
    pub rank: usize,
    /// LoRA alpha; scaling is `alpha / rank`.
    pub alpha: f32,
    /// Adam learning rate.
    pub lr: f64,
    /// Global gradient-norm clip; `0` disables it.
    pub grad_clip: f64,
    /// Seed for A's init, so a run repeats.
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self { rank: 8, alpha: 16.0, lr: 1e-4, grad_clip: 1.0, seed: 0x6d75_6d6d_75 }
    }
}

/// One target's trainable pair and its Adam state, host-side between steps.
struct Pair {
    module: String,
    node: usize,
    input: usize,
    output: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    ma: Vec<f32>,
    va: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

/// A fine-tune in progress: the pairs, the config, the step count.
pub struct Trainer {
    cfg: Config,
    pairs: Vec<Pair>,
    step: usize,
}

/// Deterministic uniform in `[-bound, bound]` (xorshift64*), so A's init
/// needs no rng dependency and repeats from the seed.
fn uniforms(seed: u64, n: usize, bound: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            #[allow(clippy::cast_precision_loss)]
            let u = (v >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * bound
        })
        .collect()
}

impl Trainer {
    /// A trainer over `targets` (node, module name) of `g`. The module
    /// name is what the exported adapter calls the target
    /// (`model.layers.0.mlp.up_proj`); it must name a tensor the base
    /// checkpoint has, or merge-on-load will refuse the adapter by name.
    ///
    /// # Errors
    /// A target that is not a `Linear` node of `g`, a repeated node or
    /// module, or a rank of zero.
    pub fn new(g: &Graph, targets: &[(usize, &str)], cfg: Config) -> Result<Self, String> {
        if cfg.rank == 0 {
            return Err("fine-tune: rank is zero".into());
        }
        if targets.is_empty() {
            return Err("fine-tune: no targets".into());
        }
        let offered = linear_targets(g);
        let mut pairs = Vec::new();
        for (i, &(node, module)) in targets.iter().enumerate() {
            let t = offered.iter().find(|t| t.node == node).ok_or_else(|| format!("fine-tune: node {node} is not a Linear node of this graph"))?;
            if pairs.iter().any(|p: &Pair| p.node == node || p.module == module) {
                return Err(format!("fine-tune: target {module} (node {node}) is named twice"));
            }
            #[allow(clippy::cast_precision_loss)]
            let bound = 1.0 / (cfg.rank as f32).sqrt();
            let a = uniforms(cfg.seed.wrapping_add(i as u64), cfg.rank * t.input, bound);
            pairs.push(Pair {
                module: module.to_string(),
                node,
                input: t.input,
                output: t.output,
                ma: vec![0.0; a.len()],
                va: vec![0.0; a.len()],
                a,
                b: vec![0.0; t.output * cfg.rank],
                mb: vec![0.0; t.output * cfg.rank],
                vb: vec![0.0; t.output * cfg.rank],
            });
        }
        Ok(Self { cfg, pairs, step: 0 })
    }

    /// `alpha / rank`.
    #[must_use]
    pub fn scaling(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let r = self.cfg.rank as f32;
        self.cfg.alpha / r
    }

    /// The pairs as [`Delta`]s, current values: what export writes and
    /// what an unmerged load would swap in.
    #[must_use]
    pub fn deltas(&self) -> Vec<Delta> {
        self.pairs
            .iter()
            .map(|p| Delta {
                module: p.module.clone(),
                a: p.a.clone(),
                b: p.b.clone(),
                r: self.cfg.rank,
                input: p.input,
                output: p.output,
                scaling: self.scaling(),
                fan_in_fan_out: false,
                embedding: false,
            })
            .collect()
    }

    /// One Adam step on one example; returns its mean completion loss.
    /// The graph's weights are read, never written.
    ///
    /// # Errors
    /// An example with nothing to train on, or a trained token outside
    /// the vocabulary the logits cover.
    pub fn step(&mut self, g: &Graph, ex: &Example, device: &Device) -> Result<f32, String> {
        let t = ex.ids.len();
        if ex.train_from == 0 || ex.train_from >= t {
            return Err(format!("fine-tune: train_from {} trains on nothing in {} tokens", ex.train_from, t));
        }
        let ad = device.clone().autodiff();
        let leaves: Vec<(Tensor<2>, Tensor<2>)> = self
            .pairs
            .iter()
            .map(|p| {
                let a = Tensor::from_data(TensorData::new(p.a.clone(), [self.cfg.rank, p.input]), &ad).require_grad();
                let b = Tensor::from_data(TensorData::new(p.b.clone(), [p.output, self.cfg.rank]), &ad).require_grad();
                (a, b)
            })
            .collect();
        let deltas: Vec<(usize, Tensor<2>, Tensor<2>, f32)> =
            self.pairs.iter().zip(&leaves).map(|(p, (a, b))| (p.node, a.clone(), b.clone(), self.scaling())).collect();
        let reference = Reference(g);
        let mut cache = reference.new_cache();
        let logits = reference.forward_deltas(&ex.ids, &mut cache, &ad, &deltas);
        let [rows, vocab] = logits.dims();
        if rows != t {
            return Err(format!("fine-tune: forward gave {rows} logit rows for {t} tokens"));
        }
        // Positions train_from-1 .. t-1 predict ids[train_from..].
        let n = t - ex.train_from;
        let picked = logits.narrow(0, ex.train_from - 1, n);
        let logp = activation::log_softmax(picked, 1);
        let mut onehot = vec![0.0f32; n * vocab];
        for (i, &id) in ex.ids[ex.train_from..].iter().enumerate() {
            let id = usize::try_from(id).unwrap_or(usize::MAX);
            if id >= vocab {
                return Err(format!("fine-tune: token {id} is outside the {vocab}-wide logits"));
            }
            onehot[i * vocab + id] = 1.0;
        }
        let target = Tensor::from_data(TensorData::new(onehot, [n, vocab]), &ad);
        let loss = (logp * target).sum().neg() / n as f64;
        let value: Vec<f32> = loss.clone().no_grad().into_data().try_into_vec().map_err(|e| format!("fine-tune: loss unreadable: {e}"))?;
        let grads = loss.backward();
        let mut grad: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for (a, b) in &leaves {
            let read = |leaf: &Tensor<2>| -> Result<Vec<f32>, String> {
                let g = leaf.grad(&grads).ok_or("fine-tune: a pair took no gradient (its node is not on the loss path)")?;
                g.no_grad().into_data().try_into_vec().map_err(|e| format!("fine-tune: gradient unreadable: {e}"))
            };
            grad.push((read(a)?, read(b)?));
        }
        if self.cfg.grad_clip > 0.0 {
            let norm: f64 = grad.iter().flat_map(|(a, b)| a.iter().chain(b)).map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>().sqrt();
            if norm > self.cfg.grad_clip {
                #[allow(clippy::cast_possible_truncation)]
                let s = (self.cfg.grad_clip / norm) as f32;
                for (a, b) in &mut grad {
                    a.iter_mut().chain(b.iter_mut()).for_each(|v| *v *= s);
                }
            }
        }
        self.step += 1;
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let (b1, b2) = (1.0 - 0.9f64.powi(self.step as i32), 1.0 - 0.999f64.powi(self.step as i32));
        let adam = |w: &mut [f32], m: &mut [f32], v: &mut [f32], g: &[f32], lr: f64| {
            for (((w, m), v), g) in w.iter_mut().zip(m).zip(v).zip(g) {
                *m = 0.9 * *m + 0.1 * g;
                *v = 0.999 * *v + 0.001 * g * g;
                let step = lr * (f64::from(*m) / b1) / ((f64::from(*v) / b2).sqrt() + 1e-8);
                #[allow(clippy::cast_possible_truncation)]
                {
                    *w -= step as f32;
                }
            }
        };
        for (p, (ga, gb)) in self.pairs.iter_mut().zip(&grad) {
            adam(&mut p.a, &mut p.ma, &mut p.va, ga, self.cfg.lr);
            adam(&mut p.b, &mut p.mb, &mut p.vb, gb, self.cfg.lr);
        }
        Ok(value[0])
    }

    /// `epochs` passes over `examples`, in order; the mean loss of each
    /// epoch. Examples are the personalization set as-is — shuffling and
    /// batching are the caller's, if it wants them.
    ///
    /// # Errors
    /// As [`Self::step`], or an empty example set.
    pub fn train(&mut self, g: &Graph, examples: &[Example], epochs: usize, device: &Device) -> Result<Vec<f32>, String> {
        if examples.is_empty() {
            return Err("fine-tune: no examples".into());
        }
        let mut means = Vec::new();
        for _ in 0..epochs {
            let mut total = 0.0f32;
            for ex in examples {
                total += self.step(g, ex, device)?;
            }
            #[allow(clippy::cast_precision_loss)]
            means.push(total / examples.len() as f32);
        }
        Ok(means)
    }

    /// Write the PEFT artifact in `dir` (created if absent):
    /// `adapter_config.json` + `adapter_model.safetensors`, readable by
    /// [`super::lora::Adapter::open`] and by peft.
    ///
    /// # Errors
    /// The directory or files cannot be written.
    pub fn export(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("fine-tune export {}: {e}", dir.display()))?;
        let mut suffixes: Vec<&str> = self.pairs.iter().map(|p| p.module.rsplit('.').next().unwrap_or(&p.module)).collect();
        suffixes.sort_unstable();
        suffixes.dedup();
        let config = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.cfg.rank,
            "lora_alpha": self.cfg.alpha,
            "lora_dropout": 0.0,
            "fan_in_fan_out": false,
            "use_dora": false,
            "use_rslora": false,
            "target_modules": suffixes,
            "base_model_name_or_path": "",
        });
        let config_path = dir.join("adapter_config.json");
        std::fs::write(&config_path, serde_json::to_vec_pretty(&config).expect("config serializes"))
            .map_err(|e| format!("fine-tune export {}: {e}", config_path.display()))?;
        let mut header = serde_json::Map::new();
        let mut payload: Vec<u8> = Vec::new();
        for p in &self.pairs {
            for (kind, shape, values) in [
                ("lora_A", vec![self.cfg.rank as u64, p.input as u64], &p.a),
                ("lora_B", vec![p.output as u64, self.cfg.rank as u64], &p.b),
            ] {
                let start = payload.len();
                payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                header.insert(
                    format!("base_model.model.{}.{kind}.weight", p.module),
                    serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]}),
                );
            }
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header serializes");
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(payload);
        let path = dir.join("adapter_model.safetensors");
        std::fs::write(&path, file).map_err(|e| format!("fine-tune export {}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onboard::lora::Adapter;
    use crate::onboard::toys::Toy;

    #[test]
    fn a_trained_adapter_exports_and_reads_back() {
        let device = crate::backend::cpu_device();
        let g = Toy::plain().plain_dense().graph(&device.clone().autodiff());
        let targets = linear_targets(&g);
        assert!(!targets.is_empty(), "the tower toy has Linear nodes");
        // One module name a node: up/down alternate in the tower.
        let named: Vec<(usize, String)> =
            targets.iter().enumerate().map(|(i, t)| (t.node, format!("model.layers.{}.mlp.{}_proj", i / 2, if i % 2 == 0 { "up" } else { "down" }))).collect();
        let refs: Vec<(usize, &str)> = named.iter().map(|(n, m)| (*n, m.as_str())).collect();
        let cfg = Config { rank: 4, alpha: 8.0, lr: 0.05, ..Config::default() };
        let mut trainer = Trainer::new(&g, &refs, cfg).unwrap();
        // Step zero is the base model: B is zero, so every delta is zero.
        assert!(trainer.deltas().iter().all(|d| d.dense().iter().all(|v| *v == 0.0)));
        let ex = Example { ids: vec![1, 2, 3, 4, 5, 6, 7, 8], train_from: 4 };
        let losses = trainer.train(&g, std::slice::from_ref(&ex), 12, &device).unwrap();
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert!(losses.last() < losses.first(), "loss falls on one repeated example: {losses:?}");
        let dir = std::env::temp_dir().join(format!("mummu-finetune-{}", std::process::id()));
        trainer.export(&dir).unwrap();
        let adapter = Adapter::open(&dir).unwrap();
        assert_eq!(adapter.deltas.len(), targets.len());
        for (read, trained) in adapter.deltas.iter().zip(trainer.deltas()) {
            assert_eq!(read.module, trained.module);
            assert_eq!(read.a, trained.a);
            assert_eq!(read.b, trained.b);
            assert_eq!(read.scaling, trained.scaling);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_example_with_nothing_to_train_is_refused() {
        let device = crate::backend::cpu_device();
        let g = Toy::plain().plain_dense().graph(&device.clone().autodiff());
        let t = linear_targets(&g)[0];
        let mut trainer = Trainer::new(&g, &[(t.node, "model.layers.0.mlp.up_proj")], Config::default()).unwrap();
        let err = trainer.step(&g, &Example { ids: vec![1, 2], train_from: 2 }, &device).unwrap_err();
        assert!(err.contains("trains on nothing"), "{err}");
    }
}
