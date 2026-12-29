//! A HF PEFT LoRA adapter (`adapter_config.json` +
//! `adapter_model.safetensors`) read beside the checkpoint it adapts.
//!
//! Two application modes, as the roadmap asks:
//!
//! - **Merge-on-load** ([`Adapter::merge_into`], reached through
//!   [`super::hf::open_with_adapter`]): `W ← W + (α/r)·B·A` at import, the
//!   merged matrix held in memory under its GGUF name — zero per-token cost,
//!   and the one loader sees no difference. The merge is done in f32 from
//!   the dequantized base, so a merged load matches a `peft`
//!   `merge_and_unload` export up to the export's own rounding.
//! - **Unmerged** ([`LoraLinear`]): A and B kept beside the base matmul, a
//!   small per-token cost that buys instant swap — the representation the
//!   fine-tune loop trains in and adapter hot-swap exchanges.
//! - **Hot-swap** ([`Adapters`] + [`AdaptedLinear`]): named adapters loaded
//!   and unloaded at runtime beside a resident base; activating one swaps
//!   only the delta tensors on every bound projection, the base weights
//!   never move. A library call ([`Adapters::with_adapter`]), not a server
//!   route — per-request serving stays consumer glue. Embedding deltas and
//!   `modules_to_save` replacements are refused for unmerged swap by name:
//!   they have no beside-the-matmul form here and pay a re-merge instead.
//!
//! Refused by name rather than half-applied: DoRA (its magnitude vector is
//! a different merge), non-LoRA PEFT types, adapters whose target has no
//! tensor in the base, and shape disagreements between A, B and the base.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::nn::Linear;
use burn::tensor::{Device, Tensor, TensorData};
use serde_json::Value;

use crate::gguf::{GgmlType, GgufFile, GgufShard, GgufTensorInfo};
use crate::safetensors::SafetensorsHeader;

/// One adapted module: its base tensor's checkpoint name (`model.layers.0.
/// self_attn.q_proj`, as `adapter_config.json`'s `target_modules` suffixes
/// match it) and the low-rank pair.
#[derive(Debug, Clone)]
pub struct Delta {
    /// Checkpoint module path, wrappers stripped.
    pub module: String,
    /// `lora_A`, row-major `[r, in]` (embedding: `[r, vocab]`).
    pub a: Vec<f32>,
    /// `lora_B`, row-major `[out, r]` (embedding: `[dim, r]`).
    pub b: Vec<f32>,
    /// Rank.
    pub r: usize,
    /// Input width A reads.
    pub input: usize,
    /// Output width B writes.
    pub output: usize,
    /// `α/r` (or `α/√r` under rsLoRA), per-module patterns applied.
    pub scaling: f32,
    /// The base weight is stored `[in, out]` (GPT-2-style Conv1D), so the
    /// delta lands transposed.
    pub fan_in_fan_out: bool,
    /// An embedding table: the delta is `(B·A)ᵀ` over `[vocab, dim]`.
    pub embedding: bool,
}

impl Delta {
    /// The dense delta `scaling · B·A`, row-major `[output, input]` — or
    /// `[input, output]` under `fan_in_fan_out`, `[vocab, dim]` (that is
    /// `[input, output]` in this type's terms) for an embedding. Either way
    /// it is shaped exactly as the base tensor it adds to.
    #[must_use]
    pub fn dense(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.output * self.input];
        for o in 0..self.output {
            for k in 0..self.r {
                let b = self.scaling * self.b[o * self.r + k];
                if b == 0.0 {
                    continue;
                }
                for i in 0..self.input {
                    out[o * self.input + i] += b * self.a[k * self.input + i];
                }
            }
        }
        if self.fan_in_fan_out || self.embedding {
            let mut t = vec![0.0f32; out.len()];
            for o in 0..self.output {
                for i in 0..self.input {
                    t[i * self.output + o] = out[o * self.input + i];
                }
            }
            return t;
        }
        out
    }

    /// The base tensor's checkpoint name this delta adapts.
    #[must_use]
    pub fn base_name(&self) -> String {
        format!("{}.weight", self.module)
    }
}

/// A whole adapter: every delta, plus any `modules_to_save` replacements
/// (whole tensors that stand in for the base's).
#[derive(Debug, Clone)]
pub struct Adapter {
    /// The adapter directory.
    pub dir: PathBuf,
    /// One per adapted module, in name order.
    pub deltas: Vec<Delta>,
    /// `modules_to_save`: checkpoint tensor name → (shape, f32 values).
    pub saved: Vec<(String, Vec<u64>, Vec<f32>)>,
}

/// The module path a PEFT tensor name adapts, wrappers stripped:
/// `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` →
/// `model.layers.0.self_attn.q_proj`. `None` for a name that is no LoRA
/// tensor of either kind.
fn module_of(name: &str) -> Option<(&str, &'static str)> {
    let name = name.strip_prefix("base_model.model.").or_else(|| name.strip_prefix("base_model.")).unwrap_or(name);
    for (suffix, kind) in [
        (".lora_A.weight", "a"),
        (".lora_B.weight", "b"),
        (".lora_embedding_A", "embedding_a"),
        (".lora_embedding_B", "embedding_b"),
        // Older PEFT wrote the adapter name in: `lora_A.default.weight`.
        (".lora_A.default.weight", "a"),
        (".lora_B.default.weight", "b"),
    ] {
        if let Some(m) = name.strip_suffix(suffix) {
            return Some((m, kind));
        }
    }
    None
}

/// Read one adapter tensor as f32 values and shape.
fn floats(path: &Path, h: &SafetensorsHeader, name: &str) -> Result<(Vec<u64>, Vec<f32>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let t = h.tensors.iter().find(|(n, _)| n == name).map(|(_, t)| t).ok_or_else(|| format!("adapter {}: no tensor '{name}'", path.display()))?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("adapter {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(h.data_offset + t.offsets.0)).map_err(|e| format!("adapter {}: {e}", path.display()))?;
    let mut bytes = vec![0u8; usize::try_from(t.byte_len()).map_err(|_| format!("adapter '{name}' is wider than memory"))?];
    file.read_exact(&mut bytes).map_err(|e| format!("adapter {}: {e}", path.display()))?;
    let values = match t.dtype.as_str() {
        "F32" => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect(),
        "F16" => bytes.chunks_exact(2).map(|c| f32::from(half::f16::from_bits(u16::from_le_bytes(c.try_into().expect("2 bytes"))))).collect(),
        "BF16" => bytes.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes(c.try_into().expect("2 bytes"))) << 16)).collect(),
        other => return Err(format!("adapter '{name}' is {other}, not a float type")),
    };
    Ok((t.shape.clone(), values))
}

impl Adapter {
    /// The adapter in `dir`.
    ///
    /// # Errors
    /// A missing or malformed `adapter_config.json` /
    /// `adapter_model.safetensors`; a non-LoRA or DoRA adapter; a delta
    /// missing half its pair, or whose A/B shapes disagree.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let config_path = dir.join("adapter_config.json");
        let bytes = std::fs::read(&config_path).map_err(|e| format!("adapter {}: {e}", config_path.display()))?;
        let config: Value = serde_json::from_slice(&bytes).map_err(|e| format!("adapter {}: {e}", config_path.display()))?;
        let get = |k: &str| config.get(k);
        match get("peft_type").and_then(Value::as_str) {
            Some("LORA") | None => {}
            Some(other) => return Err(format!("adapter {}: peft_type {other} is not LORA; only LoRA adapters are read here", dir.display())),
        }
        if get("use_dora").and_then(Value::as_bool) == Some(true) {
            return Err(format!("adapter {}: DoRA is not merged here (its magnitude vector is a different merge); export it merged with peft first", dir.display()));
        }
        let r = get("r").and_then(Value::as_u64).filter(|&r| r > 0).ok_or_else(|| format!("adapter {}: no positive r in adapter_config.json", dir.display()))? as usize;
        #[allow(clippy::cast_possible_truncation)]
        let alpha = get("lora_alpha").and_then(Value::as_f64).unwrap_or(r as f64) as f32;
        let rs = get("use_rslora").and_then(Value::as_bool) == Some(true);
        let fan_in_fan_out = get("fan_in_fan_out").and_then(Value::as_bool) == Some(true);
        let pattern = |k: &str| -> HashMap<String, f64> {
            get(k).and_then(Value::as_object).map(|o| o.iter().filter_map(|(k, v)| v.as_f64().map(|v| (k.clone(), v))).collect()).unwrap_or_default()
        };
        let (rank_pattern, alpha_pattern) = (pattern("rank_pattern"), pattern("alpha_pattern"));
        // A pattern key matches a module by suffix, as PEFT matches it.
        let patterned = |p: &HashMap<String, f64>, module: &str| p.iter().find(|(k, _)| module == *k || module.ends_with(&format!(".{k}"))).map(|(_, v)| *v);

        let path = dir.join("adapter_model.safetensors");
        let h = SafetensorsHeader::open(&path).map_err(|e| format!("adapter {}: {e}", path.display()))?;
        let mut halves: HashMap<String, HashMap<&'static str, String>> = HashMap::new();
        let mut saved = Vec::new();
        for (name, _) in &h.tensors {
            if let Some((module, kind)) = module_of(name) {
                halves.entry(module.to_string()).or_default().insert(kind, name.clone());
            } else if let Some(rest) = name.strip_prefix("base_model.model.").unwrap_or(name).split_once(".modules_to_save.") {
                // `…<module>.modules_to_save.default.weight` replaces the
                // base tensor whole.
                let tensor = format!("{}.{}", rest.0, rest.1.strip_prefix("default.").unwrap_or(rest.1));
                let (shape, values) = floats(&path, &h, name)?;
                saved.push((tensor, shape, values));
            } else {
                return Err(format!("adapter {}: no block takes the tensor '{name}'", path.display()));
            }
        }
        if halves.is_empty() && saved.is_empty() {
            return Err(format!("adapter {}: no LoRA tensors in adapter_model.safetensors", path.display()));
        }
        let mut modules: Vec<String> = halves.keys().cloned().collect();
        modules.sort();
        let mut deltas = Vec::new();
        for module in modules {
            let kinds = &halves[&module];
            let embedding = kinds.contains_key("embedding_a") || kinds.contains_key("embedding_b");
            let (a_name, b_name) = if embedding { ("embedding_a", "embedding_b") } else { ("a", "b") };
            let (Some(a_name), Some(b_name)) = (kinds.get(a_name), kinds.get(b_name)) else {
                return Err(format!("adapter {}: '{module}' has only half its LoRA pair", path.display()));
            };
            let (a_shape, a) = floats(&path, &h, a_name)?;
            let (b_shape, b) = floats(&path, &h, b_name)?;
            let matrix = |shape: &[u64], what: &str| -> Result<[usize; 2], String> {
                match shape {
                    [x, y] => Ok([usize::try_from(*x).unwrap_or(usize::MAX), usize::try_from(*y).unwrap_or(usize::MAX)]),
                    s => Err(format!("adapter '{module}' {what} shape {s:?} is not a matrix")),
                }
            };
            let ([a_rows, input], [output, b_cols]) = (matrix(&a_shape, "lora_A")?, matrix(&b_shape, "lora_B")?);
            if a_rows != b_cols {
                return Err(format!("adapter '{module}': lora_A rank {a_rows} and lora_B rank {b_cols} disagree"));
            }
            let rank = patterned(&rank_pattern, &module).map_or(r, |v| v as usize);
            if rank != a_rows {
                return Err(format!("adapter '{module}': rank {a_rows} in the tensors, {rank} in adapter_config.json"));
            }
            #[allow(clippy::cast_possible_truncation)]
            let alpha = patterned(&alpha_pattern, &module).map_or(alpha, |v| v as f32);
            let scaling = if rs { alpha / (rank as f32).sqrt() } else { alpha / rank as f32 };
            deltas.push(Delta { module, a, b, r: rank, input, output, scaling, fan_in_fan_out: fan_in_fan_out && !embedding, embedding });
        }
        saved.sort_by(|x, y| x.0.cmp(&y.0));
        Ok(Self { dir: dir.to_path_buf(), deltas, saved })
    }

    /// Merge every delta (and `modules_to_save` replacement) into the base
    /// header `f`, whose tensors carry GGUF names: each adapted tensor is
    /// read, summed in f32, and re-homed in one held shard at the end of
    /// the table. A target with no tensor in the base is refused by name —
    /// an adapter for another model must not load as a no-op.
    ///
    /// # Errors
    /// A target or saved tensor absent from the base, or shaped unlike its
    /// delta.
    pub fn merge_into(&self, f: &mut GgufFile) -> Result<(), String> {
        // (gguf name, shape as stored, merged values)
        let mut merged: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        for d in &self.deltas {
            let name = super::hf::gguf_name(&d.base_name(), f.architecture().unwrap_or("")).ok_or_else(|| format!("adapter {}: no block takes the adapted tensor '{}'", self.dir.display(), d.base_name()))?;
            let info = f.tensor(&name).ok_or_else(|| format!("adapter {}: '{}' adapts {name}, which the base checkpoint does not have", self.dir.display(), d.module))?;
            let shape: Vec<u64> = info.dims.iter().rev().copied().collect();
            let want: Vec<u64> = if d.fan_in_fan_out || d.embedding { vec![d.input as u64, d.output as u64] } else { vec![d.output as u64, d.input as u64] };
            if shape != want {
                return Err(format!("adapter '{}': delta is {want:?}, base {name} is {shape:?}", d.module));
            }
            let mut w = f.read_tensor_f32(&name).map_err(|e| e.to_string())?;
            for (w, delta) in w.iter_mut().zip(d.dense()) {
                *w += delta;
            }
            merged.push((name, shape, w));
        }
        for (tensor, shape, values) in &self.saved {
            let name = super::hf::gguf_name(tensor, f.architecture().unwrap_or("")).ok_or_else(|| format!("adapter {}: no block takes the saved tensor '{tensor}'", self.dir.display()))?;
            let info = f.tensor(&name).ok_or_else(|| format!("adapter {}: saved '{tensor}' is {name}, which the base checkpoint does not have", self.dir.display()))?;
            let base_shape: Vec<u64> = info.dims.iter().rev().copied().collect();
            if &base_shape != shape {
                return Err(format!("adapter saved '{tensor}' is {shape:?}, base {name} is {base_shape:?}"));
            }
            merged.push((name, shape.clone(), values.clone()));
        }
        if merged.is_empty() {
            return Ok(());
        }
        // Re-home: surviving tensors keep their shards (ranges rebuilt over
        // the survivors, in order), merged ones move to one held shard.
        let replaced: std::collections::HashSet<&str> = merged.iter().map(|(n, _, _)| n.as_str()).collect();
        let old_tensors = std::mem::take(&mut f.tensors);
        let old_shards = std::mem::take(&mut f.shards);
        let mut remap: HashMap<usize, usize> = HashMap::new();
        for (i, t) in old_tensors.iter().enumerate() {
            if !replaced.contains(t.name.as_str()) {
                remap.insert(i, f.tensors.len());
                f.tensors.push(t.clone());
            }
        }
        for shard in old_shards {
            let kept: Vec<usize> = shard.tensors.filter_map(|i| remap.get(&i).copied()).collect();
            if let (Some(&first), Some(&last)) = (kept.first(), kept.last()) {
                f.shards.push(GgufShard { tensors: first..last + 1, ..shard });
            }
        }
        let start = f.tensors.len();
        let mut bytes: Vec<u8> = Vec::new();
        for (name, shape, values) in merged {
            let offset = bytes.len() as u64;
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            f.tensors.push(GgufTensorInfo { name, dims: shape.iter().rev().copied().collect(), dtype: GgmlType::F32, offset });
        }
        f.shards.push(GgufShard { path: self.dir.join("adapter_model.safetensors"), data_offset: 0, tensors: start..f.tensors.len(), held: Some(Arc::new(bytes)) });
        Ok(())
    }
}

/// A base linear with its adapter kept beside it, unmerged: the swap unit.
/// `y = base(x) + scaling · (x·Aᵀ)·Bᵀ`.
pub struct LoraLinear {
    /// The base projection.
    pub base: Linear,
    /// `lora_A` as stored, `[r, in]`.
    pub a: Tensor<2>,
    /// `lora_B` as stored, `[out, r]`.
    pub b: Tensor<2>,
    /// `α/r`.
    pub scaling: f32,
}

impl LoraLinear {
    /// The unmerged form of `delta` beside `base`, on `device`.
    #[must_use]
    pub fn new(base: Linear, delta: &Delta, device: &Device) -> Self {
        Self {
            base,
            a: Tensor::from_data(TensorData::new(delta.a.clone(), [delta.r, delta.input]), device),
            b: Tensor::from_data(TensorData::new(delta.b.clone(), [delta.output, delta.r]), device),
            scaling: delta.scaling,
        }
    }

    /// `[rows, in]` → `[rows, out]`, base and delta summed. Equals the
    /// merged linear to summation-order tolerance.
    #[must_use]
    pub fn forward2(&self, x: Tensor<2>) -> Tensor<2> {
        let delta = super::super::nn::linear::project(super::super::nn::linear::project(x.clone(), self.a.clone().transpose()), self.b.clone().transpose());
        super::super::nn::linear::linear2(&self.base, x) + delta * self.scaling
    }

    /// `[b, t, in]` → `[b, t, out]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d_in] = x.dims();
        let y = self.forward2(x.reshape([b * t, d_in]));
        let d_out = y.dims()[1];
        y.reshape([b, t, d_out])
    }
}

/// The delta currently swapped onto an [`AdaptedLinear`]: A/B tensors on
/// the base's device plus scaling, replaced whole on every swap.
struct Active {
    adapter: String,
    a: Tensor<2>,
    b: Tensor<2>,
    scaling: f32,
}

/// A base projection that stays resident while adapters swap beside it:
/// the hot-swap unit. Clones share the one slot, so a registry holding a
/// clone swaps the projection the graph holds. A forward snapshots the
/// slot, so a swap mid-token lands on the next token, never inside one.
pub struct AdaptedLinear {
    /// The base projection, never replaced by a swap.
    pub base: Linear,
    slot: std::sync::RwLock<Option<Active>>,
}

impl AdaptedLinear {
    /// `base` with no adapter on it.
    #[must_use]
    pub fn new(base: Linear) -> Self {
        Self { base, slot: std::sync::RwLock::new(None) }
    }

    /// The name of the adapter currently on it, if any.
    #[must_use]
    pub fn adapter(&self) -> Option<String> {
        self.slot.read().expect("adapter slot").as_ref().map(|a| a.adapter.clone())
    }

    /// Swap `delta` (of adapter `name`) onto the base, or clear it with
    /// `None`. Only the delta tensors are replaced; the base is untouched.
    ///
    /// # Errors
    /// The delta's shape disagrees with the base, or it is an embedding
    /// delta (no beside-the-matmul form; merge it instead).
    pub fn with_adapter(&self, name: Option<(&str, &Delta)>) -> Result<Option<String>, String> {
        let next = match name {
            None => None,
            Some((name, delta)) => {
                if delta.embedding {
                    return Err(format!("adapter '{name}': '{}' is an embedding delta, which swaps by re-merge, not beside the matmul", delta.module));
                }
                let [d_in, d_out] = self.base.weight.val().dims();
                if delta.input != d_in || delta.output != d_out {
                    return Err(format!("adapter '{name}': '{}' is {}→{}, the base projection is {d_in}→{d_out}", delta.module, delta.input, delta.output));
                }
                let device = self.base.weight.val().device();
                Some(Active {
                    adapter: name.to_string(),
                    a: Tensor::from_data(TensorData::new(delta.a.clone(), [delta.r, delta.input]), &device),
                    b: Tensor::from_data(TensorData::new(delta.b.clone(), [delta.output, delta.r]), &device),
                    scaling: delta.scaling,
                })
            }
        };
        let prev = std::mem::replace(&mut *self.slot.write().expect("adapter slot"), next);
        Ok(prev.map(|a| a.adapter))
    }

    /// `[rows, in]` → `[rows, out]`: the base, plus the swapped delta when
    /// one is on. With none on, exactly the base projection.
    #[must_use]
    pub fn forward2(&self, x: Tensor<2>) -> Tensor<2> {
        let y = super::super::nn::linear::linear2(&self.base, x.clone());
        // Snapshot under the read lock, compute outside it: a swap waits
        // for the snapshot, never for a forward.
        let active = {
            let slot = self.slot.read().expect("adapter slot");
            slot.as_ref().map(|a| (a.a.clone(), a.b.clone(), a.scaling))
        };
        match active {
            None => y,
            Some((a, b, scaling)) => {
                let delta = super::super::nn::linear::project(super::super::nn::linear::project(x, a.transpose()), b.transpose());
                y + delta * scaling
            }
        }
    }

    /// `[b, t, in]` → `[b, t, out]`.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, t, d_in] = x.dims();
        let y = self.forward2(x.reshape([b * t, d_in]));
        let d_out = y.dims()[1];
        y.reshape([b, t, d_out])
    }
}

/// Named adapters beside one resident base model: load and unload them at
/// runtime, activate one (or none) by swapping deltas on every bound
/// projection. The base weights are never dropped, moved or re-merged.
#[derive(Default)]
pub struct Adapters {
    loaded: HashMap<String, Adapter>,
    active: Option<String>,
    /// Module path → the projection a swap writes to.
    bound: HashMap<String, Arc<AdaptedLinear>>,
}

impl Adapters {
    /// No adapters loaded, none active.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind `module`'s projection, so activating an adapter swaps its
    /// delta there. Bind every projection an adapter may target before
    /// activating it; an unbound target is refused at activation, by name.
    pub fn bind(&mut self, module: impl Into<String>, linear: Arc<AdaptedLinear>) {
        self.bound.insert(module.into(), linear);
    }

    /// Load the adapter in `dir` under `name`, replacing any adapter of
    /// that name (the active one is re-swapped from the new tensors).
    ///
    /// # Errors
    /// The adapter does not open, or it carries an embedding delta or a
    /// `modules_to_save` replacement — neither swaps unmerged.
    pub fn load(&mut self, name: &str, dir: &Path) -> Result<(), String> {
        let adapter = Adapter::open(dir)?;
        self.insert(name, adapter)
    }

    /// [`Self::load`] for an adapter already read.
    ///
    /// # Errors
    /// As [`Self::load`], minus opening.
    pub fn insert(&mut self, name: &str, adapter: Adapter) -> Result<(), String> {
        if let Some(d) = adapter.deltas.iter().find(|d| d.embedding) {
            return Err(format!("adapter '{name}': '{}' is an embedding delta, which swaps by re-merge, not beside the matmul", d.module));
        }
        if let Some((tensor, _, _)) = adapter.saved.first() {
            return Err(format!("adapter '{name}': saved tensor '{tensor}' replaces a base tensor whole, which swaps by re-merge, not beside the matmul"));
        }
        let was_active = self.active.as_deref() == Some(name);
        self.loaded.insert(name.to_string(), adapter);
        if was_active {
            self.swap(name)?;
        }
        Ok(())
    }

    /// Unload `name`; unloading the active adapter clears its deltas from
    /// every bound projection first. Returns whether it was loaded.
    pub fn unload(&mut self, name: &str) -> bool {
        if self.active.as_deref() == Some(name) {
            self.clear();
            self.active = None;
        }
        self.loaded.remove(name).is_some()
    }

    /// The loaded adapter names, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.loaded.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// The active adapter's name, if one is on.
    #[must_use]
    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// Put adapter `name` on the base, or take every adapter off with
    /// `None`: the library call. Every bound projection's delta is
    /// replaced (a module the adapter does not target is cleared); the
    /// base stays resident throughout. Returns the adapter replaced.
    ///
    /// # Errors
    /// `name` is not loaded, a delta targets a module with no bound
    /// projection, or a delta's shape disagrees with its base. On error
    /// nothing is swapped — the previous adapter stays on whole.
    pub fn with_adapter(&mut self, name: Option<&str>) -> Result<Option<String>, String> {
        let prev = self.active.clone();
        match name {
            None => {
                self.clear();
                self.active = None;
            }
            Some(name) => {
                if !self.loaded.contains_key(name) {
                    return Err(format!("adapter '{name}' is not loaded; loaded: {:?}", self.names()));
                }
                self.swap(name)?;
                self.active = Some(name.to_string());
            }
        }
        Ok(prev)
    }

    /// Swap `name`'s deltas onto the bound projections, all or nothing:
    /// every target and shape is checked before the first tensor moves.
    fn swap(&self, name: &str) -> Result<(), String> {
        let adapter = &self.loaded[name];
        for d in &adapter.deltas {
            let linear = self.bound.get(&d.module).ok_or_else(|| format!("adapter '{name}': no bound projection for '{}'", d.module))?;
            let [d_in, d_out] = linear.base.weight.val().dims();
            if d.input != d_in || d.output != d_out {
                return Err(format!("adapter '{name}': '{}' is {}→{}, the base projection is {d_in}→{d_out}", d.module, d.input, d.output));
            }
        }
        for (module, linear) in &self.bound {
            let delta = adapter.deltas.iter().find(|d| &d.module == module);
            linear.with_adapter(delta.map(|d| (name, d)))?;
        }
        Ok(())
    }

    fn clear(&self) {
        for linear in self.bound.values() {
            let _ = linear.with_adapter(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta() -> Delta {
        // r=2, in=3, out=2, α=4 → scaling 2.
        Delta {
            module: "model.layers.0.self_attn.q_proj".into(),
            a: vec![1.0, 0.0, 2.0, 0.0, 1.0, 1.0],
            b: vec![1.0, 2.0, 3.0, 0.0],
            r: 2,
            input: 3,
            output: 2,
            scaling: 2.0,
            fan_in_fan_out: false,
            embedding: false,
        }
    }

    #[test]
    fn dense_delta_is_scaled_ba() {
        // B·A = [[1,2,4],[3,0,6]]; scaled by 2.
        assert_eq!(delta().dense(), vec![2.0, 4.0, 8.0, 6.0, 0.0, 12.0]);
    }

    #[test]
    fn fan_in_fan_out_lands_transposed() {
        let mut d = delta();
        d.fan_in_fan_out = true;
        assert_eq!(d.dense(), vec![2.0, 6.0, 4.0, 0.0, 8.0, 12.0]);
    }

    #[test]
    fn peft_names_strip_to_the_module() {
        assert_eq!(module_of("base_model.model.model.layers.3.mlp.down_proj.lora_A.weight"), Some(("model.layers.3.mlp.down_proj", "a")));
        assert_eq!(module_of("base_model.model.lm_head.lora_B.default.weight"), Some(("lm_head", "b")));
        assert_eq!(module_of("base_model.model.model.embed_tokens.lora_embedding_A"), Some(("model.embed_tokens", "embedding_a")));
        assert_eq!(module_of("model.layers.0.self_attn.q_proj.weight"), None);
    }

    /// A safetensors file holding `tensors` (name, shape, f32 values).
    fn write_adapter(dir: &Path, config: &str, tensors: &[(&str, &[u64], &[f32])]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("adapter_config.json"), config).unwrap();
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, values) in tensors {
            let start = payload.len();
            payload.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(
                (*name).into(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(payload);
        std::fs::write(dir.join("adapter_model.safetensors"), file).unwrap();
    }

    #[test]
    fn an_adapter_opens_with_its_scaling() {
        let dir = std::env::temp_dir().join(format!("mummu-lora-{}", std::process::id()));
        let d = delta();
        write_adapter(
            &dir,
            r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}"#,
            &[
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", &[2, 3], &d.a),
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", &[2, 2], &d.b),
            ],
        );
        let adapter = Adapter::open(&dir).unwrap();
        assert_eq!(adapter.deltas.len(), 1);
        assert_eq!(adapter.deltas[0].scaling, 2.0);
        assert_eq!(adapter.deltas[0].dense(), d.dense());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dora_is_refused_by_name() {
        let dir = std::env::temp_dir().join(format!("mummu-lora-dora-{}", std::process::id()));
        write_adapter(&dir, r#"{"peft_type": "LORA", "r": 2, "use_dora": true}"#, &[]);
        let err = Adapter::open(&dir).unwrap_err();
        assert!(err.contains("DoRA"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unmerged_equals_merged_on_a_toy() {
        let device = Device::flex();
        let d = delta();
        // Base W [out, in] as burn stores it transposed: [in, out].
        let base_w = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let base = super::super::nn::linear::linear_from(Tensor::from_data(TensorData::new(base_w.clone(), [3, 2]), &device), None);
        let lora = LoraLinear::new(base, &d, &device);
        let x = Tensor::from_data(TensorData::new(vec![1.0, 2.0, 3.0], [1, 3]), &device);
        let y: Vec<f32> = lora.forward2(x).into_data().try_into_vec().unwrap();
        // x·Wᵀ = [1+3, 2+3] = [4, 5]; x·deltaᵀ = [2+8+24, 6+36] = [34, 42].
        assert_eq!(y, vec![38.0, 47.0]);
    }

    fn toy_adapter(scaling: f32) -> Adapter {
        let mut d = delta();
        d.scaling = scaling;
        Adapter { dir: PathBuf::from("toy"), deltas: vec![d], saved: Vec::new() }
    }

    fn toy_linear() -> Arc<AdaptedLinear> {
        let device = Device::flex();
        let base_w = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let base = super::super::nn::linear::linear_from(Tensor::from_data(TensorData::new(base_w, [3, 2]), &device), None);
        Arc::new(AdaptedLinear::new(base))
    }

    fn run(linear: &AdaptedLinear) -> Vec<f32> {
        let device = Device::flex();
        let x = Tensor::from_data(TensorData::new(vec![1.0, 2.0, 3.0], [1, 3]), &device);
        linear.forward2(x).into_data().try_into_vec().unwrap()
    }

    #[test]
    fn hot_swap_exchanges_only_the_delta() {
        let linear = toy_linear();
        let base_id = linear.base.weight.id.clone();
        assert_eq!(run(&linear), vec![4.0, 5.0]);
        let mut adapters = Adapters::new();
        adapters.bind("model.layers.0.self_attn.q_proj", Arc::clone(&linear));
        adapters.insert("a", toy_adapter(2.0)).unwrap();
        adapters.insert("b", toy_adapter(1.0)).unwrap();
        assert_eq!(adapters.names(), vec!["a", "b"]);
        assert_eq!(adapters.with_adapter(Some("a")).unwrap(), None);
        assert_eq!(linear.adapter().as_deref(), Some("a"));
        assert_eq!(run(&linear), vec![38.0, 47.0]);
        // Swap straight to b: half the delta, same resident base.
        assert_eq!(adapters.with_adapter(Some("b")).unwrap().as_deref(), Some("a"));
        assert_eq!(run(&linear), vec![21.0, 26.0]);
        assert_eq!(linear.base.weight.id, base_id);
        // Unloading the active adapter takes it off.
        assert!(adapters.unload("b"));
        assert_eq!(adapters.active(), None);
        assert_eq!(run(&linear), vec![4.0, 5.0]);
        assert!(!adapters.unload("b"));
    }

    #[test]
    fn a_refused_swap_leaves_the_previous_adapter_on() {
        let linear = toy_linear();
        let mut adapters = Adapters::new();
        adapters.bind("model.layers.0.self_attn.q_proj", Arc::clone(&linear));
        adapters.insert("a", toy_adapter(2.0)).unwrap();
        adapters.with_adapter(Some("a")).unwrap();
        // An adapter targeting an unbound module, and one never loaded.
        let mut stray = toy_adapter(1.0);
        stray.deltas[0].module = "model.layers.0.self_attn.v_proj".into();
        adapters.insert("stray", stray).unwrap();
        let err = adapters.with_adapter(Some("stray")).unwrap_err();
        assert!(err.contains("v_proj"), "{err}");
        assert!(adapters.with_adapter(Some("missing")).is_err());
        assert_eq!(adapters.active(), Some("a"));
        assert_eq!(run(&linear), vec![38.0, 47.0]);
        // Embedding and saved legs refuse at load, by name.
        let mut emb = toy_adapter(1.0);
        emb.deltas[0].embedding = true;
        assert!(adapters.insert("emb", emb).unwrap_err().contains("embedding"));
        let mut saved = toy_adapter(1.0);
        saved.saved.push(("lm_head.weight".into(), vec![2, 3], vec![0.0; 6]));
        assert!(adapters.insert("saved", saved).unwrap_err().contains("lm_head.weight"));
    }
}
