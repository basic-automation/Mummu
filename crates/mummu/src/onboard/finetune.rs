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

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData, activation};
use mummu_format::{
    AdjustLevel, AlignmentAnchor, Bridge, CapsuleManifest, CurveFamily, CurveMissEntry,
    CurveSection, DeltaTensorRef, ExpertWidth, FORMAT_VERSION, GraphTopology, Header,
    InterfaceSpec, Manifest, MummuFile, MummuWriter, Op, OverlayMode, OverlayMount, Precision,
    ProbeSetId, RouteRate, RouterPrototype, StateSpec, SubMoE, TensorEntry, TensorRole,
    TokenizerBlock, canonical_v1_id,
};
use sha2::{Digest, Sha256};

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

    /// Number of Adam steps completed so far.
    #[must_use]
    pub const fn step_count(&self) -> usize {
        self.step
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

    /// Package the trained adaptation directly into a standalone, content-addressed
    /// `.mummu` v2 expert capsule at `out_path` ready for [`mummu_format::OverlaySession`]
    /// hot-mounting.
    ///
    /// # Errors
    /// Returns an error if the configuration is invalid or the `.mummu` capsule cannot be written.
    pub fn export_mummu_capsule(
        &self,
        cfg: &CapsuleFineTuneConfig,
        out_path: &Path,
    ) -> Result<FineTunedCapsule, String> {
        export_mummu_capsule(self, cfg, out_path)
    }
}

/// Configuration for exporting an on-device fine-tuned adaptation as a portable,
/// content-addressed `.mummu` v2 expert capsule.
#[derive(Debug, Clone)]
pub struct CapsuleFineTuneConfig {
    /// Human-readable capsule name stored in the `.mummu` v2 manifest.
    pub capsule_name: String,
    /// Target `SubMoE` identifier in the base `.mummu` model for overlay mounting.
    pub target_sub_moe: String,
    /// Structural compute ops of the target `SubMoE`. When empty, synthesized as
    /// `Op::Linear` entries matching the trained target nodes.
    pub op_graph: Vec<Op>,
    /// Input hidden dimension (`None` derives from the first trained target).
    pub in_dim: Option<usize>,
    /// Output hidden dimension (`None` derives from the last trained target).
    pub out_dim: Option<usize>,
    /// Structural state contract of the target `SubMoE`.
    pub state_spec: StateSpec,
    /// Execution cadence of the target `SubMoE`.
    pub route_rate: RouteRate,
    /// Overlay mount mode when applied to a base `.mummu` model.
    pub overlay_mode: OverlayMode,
    /// First-class coordinate bridge (defaults to [`Bridge::Identity`] for same-base drop-in).
    pub bridge: Bridge,
    /// Canonical alignment probe set ID (defaults to [`canonical_v1_id`]).
    pub probe_set_id: ProbeSetId,
    /// Residual basis dimensionality for the alignment anchor.
    pub anchor_basis_dim: usize,
    /// Optional alignment anchor basis bytes copied from a resident `.mummu` v2 base.
    pub anchor_basis_bytes: Option<Vec<u8>>,
    /// Parametric curve family for the required [`CurveSection`].
    pub curve_family: CurveFamily,
    /// Adaptive $N$-D tangent dimensionality (`>= 1`).
    pub tangent_dim: usize,
    /// Optional caller-supplied $N$-D angular prototypes $(\bar{x}_e, \kappa_e)$.
    /// When `None`, derived directly from the trained `lora_A`/`lora_B` weights.
    pub prototypes: Option<Vec<RouterPrototype>>,
    /// Non-binding capability hints (e.g. `"personalization"`, `"format:json"`).
    pub hints: Vec<String>,
}

impl Default for CapsuleFineTuneConfig {
    fn default() -> Self {
        Self {
            capsule_name: "finetuned-capsule".into(),
            target_sub_moe: "moe_block_0".into(),
            op_graph: Vec::new(),
            in_dim: None,
            out_dim: None,
            state_spec: StateSpec::Stateless,
            route_rate: RouteRate::Token,
            overlay_mode: OverlayMode::Add,
            bridge: Bridge::Identity,
            probe_set_id: canonical_v1_id(),
            anchor_basis_dim: 16,
            anchor_basis_bytes: None,
            curve_family: CurveFamily::CubicHermite,
            tangent_dim: 8,
            prototypes: None,
            hints: vec!["personalization".into()],
        }
    }
}

impl CapsuleFineTuneConfig {
    /// Build a capsule export config directly from a resident `.mummu` v2 [`SubMoE`]
    /// so the resulting capsule hot-mounts cleanly onto [`mummu_format::OverlaySession`]
    /// with [`Bridge::Identity`].
    ///
    /// # Errors
    /// Returns an error if the base model's alignment anchor slice cannot be read.
    pub fn from_sub_moe(
        capsule_name: impl Into<String>,
        sub: &SubMoE,
        base: &MummuFile,
    ) -> Result<Self, String> {
        let anchor_bytes = base
            .slice(sub.alignment_anchor.basis_span)
            .map_err(|e| format!("fine-tune capsule: read alignment anchor: {e}"))?
            .to_vec();
        Ok(Self {
            capsule_name: capsule_name.into(),
            target_sub_moe: sub.id.clone(),
            op_graph: sub.op_graph.clone(),
            in_dim: Some(sub.in_dim),
            out_dim: Some(sub.out_dim),
            state_spec: sub.state_spec.clone(),
            route_rate: sub.route_rate,
            overlay_mode: OverlayMode::Add,
            bridge: Bridge::Identity,
            probe_set_id: sub.alignment_anchor.probe_set_id,
            anchor_basis_dim: sub.alignment_anchor.basis_dim,
            anchor_basis_bytes: Some(anchor_bytes),
            curve_family: sub.curve.family,
            tangent_dim: sub.curve.tangent_dim.max(1),
            prototypes: None,
            hints: vec!["personalization".into()],
        })
    }
}

/// Summary of an exported, content-addressed `.mummu` v2 expert capsule.
#[derive(Debug, Clone)]
pub struct FineTunedCapsule {
    /// Path to the written `.mummu` v2 capsule file.
    pub path: PathBuf,
    /// Written `.mummu` v2 binary header (carrying file-level SHA-256 `content_id`
    /// and 4 KiB-aligned `payload_offset`).
    pub header: Header,
    /// Content-addressed SHA-256 ID of the capsule's weights and structural spec.
    pub content_id: [u8; 32],
    /// First-class [`Bridge`] recorded for mounting this capsule.
    pub bridge: Bridge,
    /// Full [`CapsuleManifest`] written into the `.mummu` file.
    pub manifest: CapsuleManifest,
    /// Total Frobenius L2 norm across all learned dense weight deltas.
    pub delta_l2_norm: f32,
    /// Number of Adam steps completed before export.
    pub steps: usize,
}

/// Snap `n` up to the smallest valid ragged [`ExpertWidth`] (`2^a` or `2^a + 2^b`, `>= 2`).
fn nearest_valid_width(n: usize) -> ExpertWidth {
    let mut w = n.max(2);
    while !ExpertWidth::is_valid(w) {
        w += 1;
    }
    ExpertWidth::new(w).expect("w satisfies ExpertWidth::is_valid")
}

/// Derive a portable, unit-normalized $N$-D angular prototype $(\bar{x}_e, \kappa_e)$
/// from a trained LoRA pair's input projection rows (`lora_A`, `[r, input]`) weighted
/// by the output column norms of `lora_B` (`[output, r]`).
fn derive_router_prototype(expert_id: u32, p: &Pair, rank: usize, target_dim: usize) -> RouterPrototype {
    let dim = target_dim.max(1);
    let mut weighted_sum = vec![0.0f64; dim];
    let mut weight_total = 0.0f64;

    for r in 0..rank {
        let a_row = &p.a[r * p.input..(r + 1) * p.input];
        let a_norm = a_row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        if a_norm <= 1e-12 {
            continue;
        }
        let mut b_col_sq = 0.0f64;
        for out_row in 0..p.output {
            let v = f64::from(p.b[out_row * rank + r]);
            b_col_sq += v * v;
        }
        let b_norm = b_col_sq.sqrt();
        let w = if b_norm > 1e-12 { b_norm * a_norm } else { a_norm };
        weight_total += w;
        for (i, &val) in a_row.iter().enumerate() {
            weighted_sum[i % dim] += w * (f64::from(val) / a_norm);
        }
    }

    let mut direction = vec![0.0f32; dim];
    let concentration = if weight_total > 1e-12 {
        let mean: Vec<f64> = weighted_sum.iter().map(|&s| s / weight_total).collect();
        let r_len = mean.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if r_len > 1e-12 {
            for (dst, &m) in direction.iter_mut().zip(&mean) {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *dst = (m / r_len) as f32;
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                (r_len as f32).clamp(0.0, 1.0)
            }
        } else {
            direction[0] = 1.0;
            0.0
        }
    } else {
        direction[0] = 1.0;
        0.0
    };

    RouterPrototype { expert_id, direction, concentration }
}

/// Fold a unit direction into a compact `tangent_dim`-wide unit summary for [`CurveMissEntry`].
fn tangent_summary(direction: &[f32], tangent_dim: usize) -> Vec<f32> {
    let n = tangent_dim.max(1);
    let mut out = vec![0.0f32; n];
    for (i, &v) in direction.iter().enumerate() {
        out[i % n] += v;
    }
    let norm = out.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for v in &mut out {
            *v /= norm;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

/// Package a trained [`Trainer`] adaptation into a standalone, content-addressed
/// (SHA-256) `.mummu` v2 expert capsule at `out_path`, carrying:
/// - 4 KiB page-aligned `lora_A` / `lora_B` tensors via [`MummuWriter`]
/// - structural [`InterfaceSpec`] and canonical [`AlignmentAnchor`]
/// - first-class [`Bridge`] recorded in the manifest's [`OverlayMount`]
/// - portable $N$-D angular prototypes $(\bar{x}_e, \kappa_e)$ ([`RouterPrototype`])
/// - validated required [`CurveSection`] with curve-miss hierarchy and `adjust` delta refs
///
/// # Errors
/// Returns an error if `trainer` has no targets, `cfg` is invalid, or writing fails.
#[allow(clippy::too_many_lines)]
pub fn export_mummu_capsule(
    trainer: &Trainer,
    cfg: &CapsuleFineTuneConfig,
    out_path: &Path,
) -> Result<FineTunedCapsule, String> {
    if trainer.pairs.is_empty() {
        return Err("fine-tune capsule: trainer has no target pairs".into());
    }
    if cfg.capsule_name.is_empty() {
        return Err("fine-tune capsule: capsule_name must not be empty".into());
    }
    if cfg.target_sub_moe.is_empty() {
        return Err("fine-tune capsule: target_sub_moe must not be empty".into());
    }
    if cfg.tangent_dim == 0 {
        return Err("fine-tune capsule: tangent_dim must be >= 1".into());
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("fine-tune capsule create dir {}: {e}", parent.display()))?;
    }

    let in_dim = cfg.in_dim.unwrap_or(trainer.pairs[0].input);
    let out_dim = cfg.out_dim.unwrap_or_else(|| trainer.pairs.last().map_or(in_dim, |p| p.output));
    let op_graph = if cfg.op_graph.is_empty() {
        trainer
            .pairs
            .iter()
            .map(|p| Op::Linear { in_dim: p.input, out_dim: p.output, bias: false })
            .collect()
    } else {
        cfg.op_graph.clone()
    };

    let mut writer = MummuWriter::new();
    let anchor_bytes = cfg.anchor_basis_bytes.clone().unwrap_or_else(|| {
        let dim = cfg.anchor_basis_dim.max(1);
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0f32 / (dim as f32).sqrt();
        (0..dim).flat_map(|_| inv.to_le_bytes()).collect()
    });
    let anchor_handle = writer.push_blob(anchor_bytes, false);

    let trained_deltas = trainer.deltas();
    let mut staged = Vec::with_capacity(trainer.pairs.len() * 2);
    let mut prototypes = Vec::with_capacity(trainer.pairs.len());
    let mut hierarchy = Vec::with_capacity(trainer.pairs.len());
    let mut delta_sq_sum = 0.0f64;

    let mut id_hasher = Sha256::new();
    id_hasher.update(cfg.capsule_name.as_bytes());
    id_hasher.update(cfg.target_sub_moe.as_bytes());
    id_hasher.update((in_dim as u64).to_le_bytes());
    id_hasher.update((out_dim as u64).to_le_bytes());
    id_hasher.update((trainer.cfg.rank as u64).to_le_bytes());
    id_hasher.update(trainer.cfg.alpha.to_le_bytes());

    for (idx, (p, delta)) in trainer.pairs.iter().zip(&trained_deltas).enumerate() {
        let a_name = format!("base_model.model.{}.lora_A.weight", p.module);
        let b_name = format!("base_model.model.{}.lora_B.weight", p.module);
        let a_bytes: Vec<u8> = p.a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = p.b.iter().flat_map(|v| v.to_le_bytes()).collect();

        id_hasher.update(a_name.as_bytes());
        id_hasher.update(&a_bytes);
        id_hasher.update(b_name.as_bytes());
        id_hasher.update(&b_bytes);

        let h_a = writer.push_blob(a_bytes, true);
        let h_b = writer.push_blob(b_bytes, true);
        staged.push((a_name, vec![trainer.cfg.rank, p.input], h_a));
        staged.push((b_name, vec![p.output, trainer.cfg.rank], h_b));

        let pair_sq: f64 = delta.dense().iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        delta_sq_sum += pair_sq;
        #[allow(clippy::cast_possible_truncation)]
        let worst_miss = pair_sq.sqrt() as f32;

        let expert_id = u32::try_from(idx).map_err(|_| "fine-tune capsule: too many targets".to_string())?;
        let proto = derive_router_prototype(expert_id, p, trainer.cfg.rank, in_dim);
        let summary = tangent_summary(&proto.direction, cfg.tangent_dim);
        prototypes.push(proto);

        let native_bytes = ((p.a.len() + p.b.len()) * std::mem::size_of::<f32>()) as u64;
        hierarchy.push(CurveMissEntry {
            expert_id,
            worst_miss,
            unit_count: trainer.cfg.rank,
            native_bytes,
            tangent_summary: summary,
        });
    }

    if let Some(custom) = &cfg.prototypes {
        prototypes = custom.clone();
    }
    hierarchy.sort_by(|a, b| a.worst_miss.total_cmp(&b.worst_miss));

    let content_id: [u8; 32] = id_hasher.finalize().into();
    let width = nearest_valid_width(trainer.cfg.rank);
    #[allow(clippy::cast_possible_truncation)]
    let delta_l2_norm = delta_sq_sum.sqrt() as f32;

    let mut built_capsule: Option<CapsuleManifest> = None;
    let header = writer
        .write_to(out_path, |resolve| {
            let anchor = AlignmentAnchor {
                probe_set_id: cfg.probe_set_id,
                basis_dim: cfg.anchor_basis_dim.max(1),
                basis_span: resolve(anchor_handle),
            };
            let mut tensors = Vec::with_capacity(staged.len());
            let mut adjust_deltas = Vec::with_capacity(staged.len());
            for (name, shape, handle) in &staged {
                let span = resolve(*handle);
                let mut tiers = BTreeMap::new();
                tiers.insert(Precision::F32, span);
                tensors.push(TensorEntry {
                    name: name.clone(),
                    role: TensorRole::AdjustDelta,
                    shape: shape.clone(),
                    source_native: Precision::F32,
                    tiers,
                });
                adjust_deltas.push(DeltaTensorRef {
                    target_tensor: name.clone(),
                    precision: Precision::F32,
                    shape: shape.clone(),
                    span,
                });
            }
            let curve = CurveSection {
                family: cfg.curve_family,
                tangent_dim: cfg.tangent_dim,
                hierarchy: hierarchy.clone(),
                adjust_levels: vec![AdjustLevel {
                    miss_threshold: 0.0,
                    deltas: adjust_deltas,
                }],
                coupling_hints: Vec::new(),
            };
            let capsule = CapsuleManifest {
                content_id,
                interface: InterfaceSpec {
                    op_graph: op_graph.clone(),
                    in_dim,
                    out_dim,
                    width,
                    state_spec: cfg.state_spec.clone(),
                    precisions: vec![Precision::F32],
                    route_rate: cfg.route_rate,
                },
                anchor,
                prototypes: prototypes.clone(),
                curve,
                hints: cfg.hints.clone(),
            };
            built_capsule = Some(capsule.clone());
            let overlay = OverlayMount {
                capsule_id: content_id,
                target_sub_moe: cfg.target_sub_moe.clone(),
                mode: cfg.overlay_mode,
                bridge: cfg.bridge.clone(),
            };
            Manifest {
                version: FORMAT_VERSION,
                model_name: cfg.capsule_name.clone(),
                topology: GraphTopology {
                    execution_order: Vec::new(),
                    sub_moes: Vec::new(),
                    norm_tensors: Vec::new(),
                    tokenizer: TokenizerBlock {
                        tokenizer_json: String::new(),
                        bos_id: None,
                        eos_ids: Vec::new(),
                        chat_template: None,
                    },
                },
                tensors,
                capsules: vec![capsule],
                overlays: vec![overlay],
            }
        })
        .map_err(|e| format!("fine-tune capsule write {}: {e}", out_path.display()))?;

    let manifest = built_capsule.expect("write_to invoked manifest closure");
    manifest.curve.validate().map_err(|e| format!("fine-tune capsule curve: {e}"))?;

    Ok(FineTunedCapsule {
        path: out_path.to_path_buf(),
        header,
        content_id,
        bridge: cfg.bridge.clone(),
        manifest,
        delta_l2_norm,
        steps: trainer.step,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mummu_format::{
        ActivationKind, AdaptiveBlock, CouplingHint, OverlaySession, PAGE_ALIGN, RouterSpec,
    };
    use crate::onboard::lora::Adapter;
    use crate::onboard::toys::Toy;

    /// Build a routed MoE toy whose narrow embedding table widens into `hidden`
    /// via a `Block::Linear` projection (`token_embd_proj`), giving Burn autodiff
    /// a trainable `Linear` target inside a routed MoE `Graph`.
    /// Uses `rope: false` on attention so the plain reference forward takes the
    /// pure-Burn matmul/softmax path (which supports autodiff) instead of the
    /// inference-only `host_attention` custom op.
    fn routed_moe_with_linear(device: &Device) -> Graph {
        let mut toy = Toy::plain();
        toy.x.table = 16;
        for layer in &mut toy.x.layers {
            if let crate::onboard::features::Mixer::Attention(a) = &mut layer.mixer {
                a.rope = false;
            }
        }
        toy.graph(&device.clone().autodiff())
    }

    #[test]
    fn a_trained_adapter_exports_and_reads_back() {
        let device = crate::backend::cpu_device();
        let g = routed_moe_with_linear(&device);
        let targets = linear_targets(&g);
        assert!(!targets.is_empty(), "the routed MoE toy has a Linear widening node");
        let named: Vec<(usize, String)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| (t.node, format!("model.embed_proj.{i}")))
            .collect();
        let refs: Vec<(usize, &str)> = named.iter().map(|(n, m)| (*n, m.as_str())).collect();
        let cfg = Config { rank: 4, alpha: 8.0, lr: 0.05, ..Config::default() };
        let mut trainer = Trainer::new(&g, &refs, cfg).unwrap();
        // Step zero is the base model: B is zero, so every delta is zero.
        assert!(trainer.deltas().iter().all(|d| d.dense().iter().all(|v| *v == 0.0)));
        let ex = Example { ids: vec![1, 2, 3, 4, 5, 6, 7, 8], train_from: 4 };
        let losses = trainer.train(&g, std::slice::from_ref(&ex), 12, &device).unwrap();
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
        assert!(losses.last() < losses.first(), "loss falls on one repeated example: {losses:?}");
        let dir = std::env::temp_dir().join(format!("mummu-finetune-peft-{}", std::process::id()));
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
        let g = routed_moe_with_linear(&device);
        let t = linear_targets(&g)[0];
        let mut trainer = Trainer::new(&g, &[(t.node, "model.embed_proj.0")], Config::default()).unwrap();
        let err = trainer.step(&g, &Example { ids: vec![1, 2], train_from: 2 }, &device).unwrap_err();
        assert!(err.contains("trains on nothing"), "{err}");
    }

    #[test]
    fn on_device_finetune_exports_verified_v2_mummu_capsule_and_mounts_overlay() {
        let device = crate::backend::cpu_device();
        let g = routed_moe_with_linear(&device);
        let targets = linear_targets(&g);
        assert!(!targets.is_empty());
        let t = targets[0];

        let train_cfg = Config { rank: 4, alpha: 8.0, lr: 0.05, ..Config::default() };
        let mut trainer = Trainer::new(&g, &[(t.node, "model.embed_proj.0")], train_cfg).unwrap();
        let ex = Example { ids: vec![1, 2, 3, 4, 5, 6, 7, 8], train_from: 4 };
        let losses = trainer.train(&g, std::slice::from_ref(&ex), 8, &device).unwrap();
        assert!(losses.last() < losses.first(), "loss should decrease: {losses:?}");
        assert_eq!(trainer.step_count(), 8);

        let dir = std::env::temp_dir().join(format!("mummu-finetune-capsule-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Build a minimal resident base `.mummu` v2 file whose `SubMoE` matches the target.
        let base_path = dir.join("base.mummu");
        let probe_id = canonical_v1_id();
        let mut base_writer = MummuWriter::new();
        let h_e0 = base_writer.push_blob(vec![0x42; 4096], true);
        let h_anchor = base_writer.push_blob(vec![0x11; 64], false);
        base_writer
            .write_to(&base_path, |at| {
                let mut tiers = BTreeMap::new();
                tiers.insert(Precision::F32, at(h_e0));
                let sub = SubMoE {
                    id: "moe_block_0".into(),
                    in_dim: t.input,
                    out_dim: t.output,
                    route_rate: RouteRate::Token,
                    op_graph: vec![
                        Op::Linear { in_dim: t.input, out_dim: t.output, bias: false },
                        Op::Activation { name: ActivationKind::Silu },
                    ],
                    router: RouterSpec::Linear {
                        in_dim: t.input,
                        expert_count: 1,
                        selection_only: true,
                    },
                    state_spec: StateSpec::Stateless,
                    blocks: vec![AdaptiveBlock {
                        start_layer: 0,
                        end_layer: 1,
                        router_tensor: "r0".into(),
                    }],
                    expert_widths: vec![vec![ExpertWidth::new(4).unwrap()]],
                    expert_tensors: vec![vec![vec!["base_e0".into()]]],
                    alignment_anchor: AlignmentAnchor {
                        probe_set_id: probe_id,
                        basis_dim: 16,
                        basis_span: at(h_anchor),
                    },
                    curve: CurveSection {
                        family: CurveFamily::CubicHermite,
                        tangent_dim: 8,
                        hierarchy: vec![CurveMissEntry {
                            expert_id: 0,
                            worst_miss: 0.05,
                            unit_count: 4,
                            native_bytes: 4096,
                            tangent_summary: vec![0.1; 8],
                        }],
                        adjust_levels: vec![AdjustLevel { miss_threshold: 0.0, deltas: Vec::new() }],
                        coupling_hints: vec![CouplingHint {
                            from_sub_moe: "attn_0".into(),
                            to_sub_moe: "moe_block_0".into(),
                            strength: 0.5,
                        }],
                    },
                };
                Manifest {
                    version: FORMAT_VERSION,
                    model_name: "toy-base".into(),
                    topology: GraphTopology {
                        execution_order: vec!["moe_block_0".into()],
                        sub_moes: vec![sub],
                        norm_tensors: Vec::new(),
                        tokenizer: TokenizerBlock {
                            tokenizer_json: "{}".into(),
                            bos_id: Some(1),
                            eos_ids: vec![2],
                            chat_template: None,
                        },
                    },
                    tensors: vec![TensorEntry {
                        name: "base_e0".into(),
                        role: TensorRole::ExpertWeight,
                        shape: vec![t.output, t.input],
                        source_native: Precision::F32,
                        tiers,
                    }],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .unwrap();

        let base = MummuFile::open(&base_path).unwrap();
        let sub = &base.manifest().topology.sub_moes[0];
        let cap_cfg = CapsuleFineTuneConfig::from_sub_moe("personal-format-v1", sub, &base).unwrap();
        let cap_path = dir.join("personal.capsule.mummu");

        let exported = export_mummu_capsule(&trainer, &cap_cfg, &cap_path).unwrap();
        assert!(exported.delta_l2_norm > 0.0, "learned adaptation must be non-zero");
        assert_eq!(exported.bridge, Bridge::Identity);
        assert_ne!(exported.content_id, [0u8; 32]);
        assert_eq!(exported.header.payload_offset % PAGE_ALIGN, 0);

        // Round-trip through `MummuFile::open` and verify SHA-256, 4 KiB alignment, Bridge,
        // N-D prototype, CurveSection, and exact tensor payload bytes.
        let opened = MummuFile::open(&cap_path).unwrap();
        opened.verify_checksum().expect("capsule SHA-256 must verify");
        assert_eq!(opened.header().content_id, exported.header.content_id);
        assert_eq!(opened.header().payload_offset % PAGE_ALIGN, 0);

        let cap_manifest = &opened.manifest().capsules[0];
        assert_eq!(cap_manifest.content_id, exported.content_id);
        cap_manifest.curve.validate().expect("required CurveSection must validate");
        assert_eq!(cap_manifest.prototypes.len(), 1);
        let proto = &cap_manifest.prototypes[0];
        assert_eq!(proto.direction.len(), t.input);
        let dir_norm: f32 = proto.direction.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((dir_norm - 1.0).abs() < 1e-4, "prototype direction must be unit-normalized: {dir_norm}");
        assert!((0.0..=1.0).contains(&proto.concentration), "concentration in [0, 1]: {}", proto.concentration);

        assert_eq!(opened.manifest().overlays.len(), 1);
        assert_eq!(opened.manifest().overlays[0].bridge, Bridge::Identity);
        assert_eq!(opened.manifest().overlays[0].capsule_id, exported.content_id);

        // Every stored delta tensor is 4 KiB-aligned and decodes back to the exact trained weights.
        for entry in &opened.manifest().tensors {
            let span = entry.tiers[&Precision::F32];
            let abs_off = opened.header().payload_offset + span.offset;
            assert_eq!(abs_off % PAGE_ALIGN, 0, "tensor {} must be 4 KiB page-aligned", entry.name);
        }
        let trained = &trainer.deltas()[0];
        let b_bytes = opened
            .tensor_bytes("base_model.model.model.embed_proj.0.lora_B.weight", Precision::F32)
            .unwrap()
            .to_vec();
        let b_vals: Vec<f32> = b_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(b_vals, trained.b);
        assert!(b_vals.iter().any(|&v| v.abs() > 1e-6), "lora_B must carry non-zero learned weights");

        // Hot-mount onto `OverlaySession` with first-class `Bridge::Identity` and verify resolution.
        let mut session = OverlaySession::new(base);
        session
            .mount_overlay(opened, "moe_block_0", OverlayMode::Add, Bridge::Identity)
            .expect("capsule must hot-mount cleanly onto OverlaySession");
        assert_eq!(session.mounts().len(), 1);
        let resolved = session
            .resolve_tensor_bytes("base_model.model.model.embed_proj.0.lora_B.weight", Precision::F32)
            .unwrap();
        assert_eq!(resolved, b_bytes.as_slice());
        assert!(session.unmount(&exported.content_id));
        assert!(session.mounts().is_empty());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
