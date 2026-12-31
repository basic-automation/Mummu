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

// ============================================================================
// Phase 7B: `.mummu` v2 Portable Capsules, First-Class Bridges & Unified Overlay
// ============================================================================

use mummu_format::{
    AdjustLevel, AlignmentAnchor, BlobHandle, Bridge, ByteSpan, CapsuleManifest, CurveSection,
    DeltaTensorRef, ExpertWidth, FORMAT_VERSION, GraphTopology, Header, InterfaceSpec, Manifest,
    MummuFile, MummuWriter, OverlayMode, OverlayMount, OverlaySession, Precision, RouterPrototype,
    TensorEntry, TokenizerBlock,
};
use sha2::{Digest, Sha256};

/// Normalize a vector to unit L2 norm (returns a zero vector if norm <= 1e-12).
fn normalize_unit(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return vec![0.0; v.len()];
    }
    #[allow(clippy::cast_possible_truncation)]
    v.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
}

fn normalize_prototypes(prototypes: Vec<RouterPrototype>) -> Vec<RouterPrototype> {
    prototypes
        .into_iter()
        .map(|p| RouterPrototype {
            expert_id: p.expert_id,
            direction: normalize_unit(&p.direction),
            concentration: p.concentration.clamp(0.0, 1.0),
        })
        .collect()
}

/// Encode a row-major f32 anchor basis matrix `[n_probes, basis_dim]` as little-endian bytes.
#[must_use]
pub fn encode_anchor_basis(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode a little-endian f32 anchor basis byte slice into `(values, n_probes)`.
///
/// # Errors
/// Returns an error if `basis_dim == 0`, the byte length is not a multiple of 4,
/// or the float count is not divisible by `basis_dim`.
pub fn decode_anchor_basis(bytes: &[u8], basis_dim: usize) -> Result<(Vec<f32>, usize), String> {
    if basis_dim == 0 {
        return Err("alignment anchor basis_dim must be > 0".into());
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("alignment anchor byte length {} is not a multiple of 4", bytes.len()));
    }
    let count = bytes.len() / 4;
    if count == 0 || !count.is_multiple_of(basis_dim) {
        return Err(format!(
            "alignment anchor float count {count} is not a positive multiple of basis_dim {basis_dim}"
        ));
    }
    let values = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((values, count / basis_dim))
}

/// Extract a single content-addressed (SHA-256) expert from `sub_moe_id` in `base`
/// into a standalone `.mummu` v2 capsule at `out_path`, carrying its structural
/// [`InterfaceSpec`], canonical `probe_set_id` [`AlignmentAnchor`], unit-normalized
/// $N$-D angular [`RouterPrototype`]s $(\bar{x}_e, \kappa_e)$, and curve metadata.
///
/// # Errors
/// Returns an error if `sub_moe_id` or `expert_id` does not exist in `base`,
/// or if writing the capsule fails.
pub fn extract_expert_capsule(
    base: &MummuFile,
    sub_moe_id: &str,
    expert_id: usize,
    prototypes: Vec<RouterPrototype>,
    hints: Vec<String>,
    out_path: &Path,
) -> Result<Header, String> {
    let normalized = normalize_prototypes(prototypes);
    base.extract_capsule(sub_moe_id, expert_id, normalized, hints, out_path)
        .map_err(|e| e.to_string())
}

/// Extract an entire content-addressed (SHA-256) `SubMoE` from `base` into a
/// standalone `.mummu` v2 capsule at `out_path`, preserving its structural
/// [`InterfaceSpec`], canonical `probe_set_id` [`AlignmentAnchor`], all expert
/// and router tensors, unit-normalized $N$-D angular [`RouterPrototype`]s,
/// and full [`CurveSection`] (hierarchy, `adjust` deltas, and coupling hints).
///
/// # Errors
/// Returns an error if `sub_moe_id` or any referenced tensor/span is missing,
/// or if writing the capsule fails.
#[allow(clippy::too_many_lines)]
pub fn extract_sub_moe_capsule(
    base: &MummuFile,
    sub_moe_id: &str,
    prototypes: Vec<RouterPrototype>,
    hints: Vec<String>,
    out_path: &Path,
) -> Result<Header, String> {
    let sub = base
        .manifest()
        .topology
        .sub_moes
        .iter()
        .find(|s| s.id == sub_moe_id)
        .ok_or_else(|| format!("SubMoE '{sub_moe_id}' not found in base .mummu"))?;

    let mut writer = MummuWriter::new();
    let anchor_bytes = base
        .slice(sub.alignment_anchor.basis_span)
        .map_err(|e| e.to_string())?
        .to_vec();
    let anchor_handle = writer.push_blob(anchor_bytes.clone(), false);

    // Collect every unique tensor belonging to this SubMoE (all experts + routers).
    let mut tensor_names: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut max_width = ExpertWidth::SKIP;
    for (l, layer_experts) in sub.expert_tensors.iter().enumerate() {
        for (e, names) in layer_experts.iter().enumerate() {
            for name in names {
                if seen.insert(name.clone()) {
                    tensor_names.push(name.clone());
                }
            }
            if let Some(&w) = sub.expert_widths.get(l).and_then(|row| row.get(e))
                && w > max_width
            {
                max_width = w;
            }
        }
    }
    for block in &sub.blocks {
        if !block.router_tensor.is_empty()
            && base.manifest().tensors.iter().any(|t| t.name == block.router_tensor)
            && seen.insert(block.router_tensor.clone())
        {
            tensor_names.push(block.router_tensor.clone());
        }
    }

    let mut staged: Vec<(TensorEntry, Vec<(Precision, BlobHandle)>)> = Vec::new();
    let mut precisions: Vec<Precision> = Vec::new();
    for name in &tensor_names {
        let entry = base
            .manifest()
            .tensors
            .iter()
            .find(|t| &t.name == name)
            .ok_or_else(|| format!("tensor '{name}' missing from base manifest"))?;
        let mut tier_handles = Vec::with_capacity(entry.tiers.len());
        for (&prec, &span) in &entry.tiers {
            let bytes = base.slice(span).map_err(|e| e.to_string())?.to_vec();
            let h = writer.push_blob(bytes, true);
            tier_handles.push((prec, h));
            if !precisions.contains(&prec) {
                precisions.push(prec);
            }
        }
        staged.push((entry.clone(), tier_handles));
    }
    precisions.sort();

    // Stage any adjust-level delta blobs referenced by `sub.curve`.
    let mut staged_levels: Vec<(f32, Vec<(DeltaTensorRef, BlobHandle)>)> =
        Vec::with_capacity(sub.curve.adjust_levels.len());
    for level in &sub.curve.adjust_levels {
        let mut delta_handles = Vec::with_capacity(level.deltas.len());
        for delta in &level.deltas {
            let bytes = base.slice(delta.span).map_err(|e| e.to_string())?.to_vec();
            let h = writer.push_blob(bytes, false);
            delta_handles.push((delta.clone(), h));
        }
        staged_levels.push((level.miss_threshold, delta_handles));
    }

    // Content-addressed SHA-256 ID over SubMoE identity, anchor, and weights.
    let mut id_hasher = Sha256::new();
    id_hasher.update(b"sub_moe:");
    id_hasher.update(sub_moe_id.as_bytes());
    id_hasher.update(sub.alignment_anchor.probe_set_id);
    id_hasher.update(&anchor_bytes);
    for (entry, _) in &staged {
        id_hasher.update(entry.name.as_bytes());
        for &span in entry.tiers.values() {
            id_hasher.update(base.slice(span).map_err(|e| e.to_string())?);
        }
    }
    let capsule_content_id: [u8; 32] = id_hasher.finalize().into();

    let normalized_prototypes = normalize_prototypes(prototypes);
    let model_name = format!("{}-{sub_moe_id}-submoe", base.manifest().model_name);

    writer
        .write_to(out_path, |resolve| {
            let anchor = AlignmentAnchor {
                probe_set_id: sub.alignment_anchor.probe_set_id,
                basis_dim: sub.alignment_anchor.basis_dim,
                basis_span: resolve(anchor_handle),
            };
            let tensors: Vec<TensorEntry> = staged
                .iter()
                .map(|(entry, handles)| TensorEntry {
                    name: entry.name.clone(),
                    role: entry.role.clone(),
                    shape: entry.shape.clone(),
                    source_native: entry.source_native,
                    tiers: handles.iter().map(|&(p, h)| (p, resolve(h))).collect(),
                })
                .collect();
            let adjust_levels: Vec<AdjustLevel> = staged_levels
                .iter()
                .map(|(threshold, deltas)| AdjustLevel {
                    miss_threshold: *threshold,
                    deltas: deltas
                        .iter()
                        .map(|(d, h)| DeltaTensorRef {
                            target_tensor: d.target_tensor.clone(),
                            precision: d.precision,
                            shape: d.shape.clone(),
                            span: resolve(*h),
                        })
                        .collect(),
                })
                .collect();
            let cap_curve = CurveSection {
                family: sub.curve.family,
                tangent_dim: sub.curve.tangent_dim,
                hierarchy: sub.curve.hierarchy.clone(),
                adjust_levels,
                coupling_hints: sub.curve.coupling_hints.clone(),
            };
            let capsule = CapsuleManifest {
                content_id: capsule_content_id,
                interface: InterfaceSpec {
                    op_graph: sub.op_graph.clone(),
                    in_dim: sub.in_dim,
                    out_dim: sub.out_dim,
                    width: max_width,
                    state_spec: sub.state_spec.clone(),
                    precisions: precisions.clone(),
                    route_rate: sub.route_rate,
                },
                anchor,
                prototypes: normalized_prototypes,
                curve: cap_curve,
                hints,
            };
            Manifest {
                version: FORMAT_VERSION,
                model_name,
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
                overlays: Vec::new(),
            }
        })
        .map_err(|e| e.to_string())
}

// ----------------------------------------------------------------------------
// First-class Bridge fitting (faer when `convert` is enabled, pure-Rust f64
// Jacobi SVD / Cholesky fallback otherwise)
// ----------------------------------------------------------------------------

/// Thin SVD result `M = U diag(S) V^T` for an `m x n` matrix (`k = min(m, n)`).
struct ThinSvdResult {
    /// Row-major `[m, k]`.
    u: Vec<f64>,
    /// Length `k`, sorted descending.
    s: Vec<f64>,
    /// Row-major `[n, k]`.
    v: Vec<f64>,
    k: usize,
}

#[cfg(feature = "convert")]
fn compute_thin_svd(a: &[f64], m: usize, n: usize) -> Result<ThinSvdResult, String> {
    use faer::Mat;
    let mat = Mat::<f64>::from_fn(m, n, |r, c| a[r * n + c]);
    let svd = mat.thin_svd().map_err(|e| format!("faer thin_svd failed: {e:?}"))?;
    let s_col = svd.S().column_vector();
    let k = s_col.nrows();
    let u_mat = svd.U();
    let v_mat = svd.V();
    let mut u = vec![0.0f64; m * k];
    for r in 0..m {
        for c in 0..k {
            u[r * k + c] = u_mat[(r, c)];
        }
    }
    let s = (0..k).map(|i| s_col[i]).collect();
    let mut v = vec![0.0f64; n * k];
    for r in 0..n {
        for c in 0..k {
            v[r * k + c] = v_mat[(r, c)];
        }
    }
    Ok(ThinSvdResult { u, s, v, k })
}

#[cfg(not(feature = "convert"))]
fn compute_thin_svd(a: &[f64], m: usize, n: usize) -> Result<ThinSvdResult, String> {
    // One-sided Jacobi SVD on `m >= n`; if `m < n`, transpose and swap U/V.
    if m < n {
        let mut at = vec![0.0f64; n * m];
        for r in 0..m {
            for c in 0..n {
                at[c * m + r] = a[r * n + c];
            }
        }
        let res = compute_thin_svd(&at, n, m)?;
        return Ok(ThinSvdResult { u: res.v, s: res.s, v: res.u, k: res.k });
    }
    let k = n;
    // Column-major working copy `w` of shape [m, n] and `v` of shape [n, n].
    let mut w: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| a[r * n + c]).collect())
        .collect();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let mut col = vec![0.0f64; n];
            col[c] = 1.0;
            col
        })
        .collect();

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for r in 0..m {
                    let wp = w[p][r];
                    let wq = w[q][r];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                let denom = (alpha * beta).sqrt();
                if denom <= 1e-30 || gamma.abs() <= 1e-13 * denom {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for r in 0..m {
                    let wp = w[p][r];
                    let wq = w[q][r];
                    w[p][r] = c * wp - s * wq;
                    w[q][r] = s * wp + c * wq;
                }
                for r in 0..n {
                    let vp = v[p][r];
                    let vq = v[q][r];
                    v[p][r] = c * vp - s * vq;
                    v[q][r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut cols: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(k);
    for j in 0..n {
        let sigma = w[j].iter().map(|x| x * x).sum::<f64>().sqrt();
        let u_col = if sigma > 1e-14 {
            w[j].iter().map(|x| x / sigma).collect()
        } else {
            vec![0.0f64; m]
        };
        cols.push((sigma, u_col, v[j].clone()));
    }
    cols.sort_by(|x, y| y.0.total_cmp(&x.0));

    // Complete any zero-singular-value U columns via modified Gram-Schmidt so U^T U = I.
    let mut u_cols: Vec<Vec<f64>> = cols.iter().map(|c| c.1.clone()).collect();
    for j in 0..k {
        if cols[j].0 > 1e-14 {
            continue;
        }
        let mut candidate = vec![0.0f64; m];
        for e_idx in 0..m {
            candidate.fill(0.0);
            candidate[e_idx] = 1.0;
            for prev in &u_cols[..j] {
                let dot: f64 = candidate.iter().zip(prev).map(|(x, y)| x * y).sum();
                for (x, y) in candidate.iter_mut().zip(prev) {
                    *x -= dot * *y;
                }
            }
            let norm = candidate.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for x in &mut candidate {
                    *x /= norm;
                }
                u_cols[j].clone_from(&candidate);
                break;
            }
        }
    }

    let mut u_out = vec![0.0f64; m * k];
    let mut s_out = vec![0.0f64; k];
    let mut v_out = vec![0.0f64; n * k];
    for c in 0..k {
        s_out[c] = cols[c].0;
        for r in 0..m {
            u_out[r * k + c] = u_cols[c][r];
        }
        for r in 0..n {
            v_out[r * k + c] = cols[c].2[r];
        }
    }
    Ok(ThinSvdResult { u: u_out, s: s_out, v: v_out, k })
}

/// Solve SPD system `G X = R` where `G` is `[d, d]` row-major and `R` is `[d, out_cols]` row-major.
#[cfg(feature = "convert")]
fn solve_spd_system(g: &[f64], r: &[f64], d: usize, out_cols: usize) -> Result<Vec<f64>, String> {
    use faer::linalg::solvers::Solve as _;
    use faer::{Mat, Side};
    let g_mat = Mat::<f64>::from_fn(d, d, |row, col| g[row * d + col]);
    let r_mat = Mat::<f64>::from_fn(d, out_cols, |row, col| r[row * out_cols + col]);
    let chol = g_mat
        .llt(Side::Lower)
        .map_err(|e| format!("faer Cholesky failed on ridge system: {e:?}"))?;
    let x_mat = chol.solve(&r_mat);
    let mut out = vec![0.0f64; d * out_cols];
    for row in 0..d {
        for col in 0..out_cols {
            out[row * out_cols + col] = x_mat[(row, col)];
        }
    }
    Ok(out)
}

#[cfg(not(feature = "convert"))]
fn solve_spd_system(g: &[f64], r: &[f64], d: usize, out_cols: usize) -> Result<Vec<f64>, String> {
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = g[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if sum <= 1e-18 {
                    return Err("ridge normal matrix is not positive definite".into());
                }
                l[i * d + j] = sum.sqrt();
            } else {
                l[i * d + j] = sum / l[j * d + j];
            }
        }
    }
    let mut x = vec![0.0f64; d * out_cols];
    let mut y = vec![0.0f64; d];
    for col in 0..out_cols {
        for i in 0..d {
            let mut sum = r[i * out_cols + col];
            for k in 0..i {
                sum -= l[i * d + k] * y[k];
            }
            y[i] = sum / l[i * d + i];
        }
        for i in (0..d).rev() {
            let mut sum = y[i];
            for k in (i + 1)..d {
                sum -= l[k * d + i] * x[k * out_cols + col];
            }
            x[i * out_cols + col] = sum / l[i * d + i];
        }
    }
    Ok(x)
}

/// Fitted runtime coordinate bridge between a host `SubMoE` (`host_dim`) and a
/// portable capsule (`capsule_dim`).
#[derive(Debug, Clone, PartialEq)]
pub enum FittedBridge {
    /// Same-base, same-dimension zero-shot drop-in bridge.
    Identity { dim: usize },
    /// Cross-base same-dimension orthogonal Procrustes bridge (`d_host == d_capsule`):
    /// `in_proj` is `P = U V^T` (`[dim, dim]`, row-major) mapping host -> capsule,
    /// `out_proj` is `P^T` (`[dim, dim]`, row-major) mapping capsule -> host.
    Procrustes {
        dim: usize,
        in_proj: Vec<f32>,
        out_proj: Vec<f32>,
        /// Relative Frobenius alignment residual `||A P^T - B||_F / ||B||_F`.
        residual_error: f32,
    },
    /// Cross-dimension (`d_host != d_capsule`) low-rank / ridge bridge:
    /// `P_in = in_b * in_a` (`[capsule_dim, rank] * [rank, host_dim]`) and
    /// `P_out = out_b * out_a` (`[host_dim, rank] * [rank, capsule_dim]`).
    LowRank {
        host_dim: usize,
        capsule_dim: usize,
        rank: usize,
        /// Row-major `[rank, host_dim]`.
        in_a: Vec<f32>,
        /// Row-major `[capsule_dim, rank]`.
        in_b: Vec<f32>,
        /// Row-major `[rank, capsule_dim]`.
        out_a: Vec<f32>,
        /// Row-major `[host_dim, rank]`.
        out_b: Vec<f32>,
        /// Relative Frobenius residual on host -> capsule mapping.
        in_residual_error: f32,
        /// Relative Frobenius residual on capsule -> host mapping.
        out_residual_error: f32,
    },
}

impl FittedBridge {
    /// Host residual dimensionality $d_A$.
    #[must_use]
    pub const fn host_dim(&self) -> usize {
        match *self {
            Self::Identity { dim } | Self::Procrustes { dim, .. } => dim,
            Self::LowRank { host_dim, .. } => host_dim,
        }
    }

    /// Capsule residual dimensionality $d_B$.
    #[must_use]
    pub const fn capsule_dim(&self) -> usize {
        match *self {
            Self::Identity { dim } | Self::Procrustes { dim, .. } => dim,
            Self::LowRank { capsule_dim, .. } => capsule_dim,
        }
    }

    /// Convert to a [`mummu_format::Bridge`] descriptor whose [`ByteSpan`]s match
    /// the contiguous f32 byte layout of this bridge.
    #[must_use]
    pub fn to_format_bridge(&self) -> Bridge {
        match self {
            Self::Identity { .. } => Bridge::Identity,
            Self::Procrustes { in_proj, out_proj, .. } => {
                let in_len = (in_proj.len() * 4) as u64;
                let out_len = (out_proj.len() * 4) as u64;
                Bridge::Procrustes {
                    in_proj: ByteSpan { offset: 0, len: in_len },
                    out_proj: ByteSpan { offset: in_len, len: out_len },
                }
            }
            Self::LowRank { rank, in_a, in_b, out_a, out_b, .. } => {
                let l_ia = (in_a.len() * 4) as u64;
                let l_ib = (in_b.len() * 4) as u64;
                let l_oa = (out_a.len() * 4) as u64;
                let l_ob = (out_b.len() * 4) as u64;
                Bridge::LowRank {
                    rank: *rank,
                    in_a: ByteSpan { offset: 0, len: l_ia },
                    in_b: ByteSpan { offset: l_ia, len: l_ib },
                    out_a: ByteSpan { offset: l_ia + l_ib, len: l_oa },
                    out_b: ByteSpan { offset: l_ia + l_ib + l_oa, len: l_ob },
                }
            }
        }
    }

    /// Project a host vector $x_{\text{host}} \in \mathbb{R}^{d_A}$ into capsule space:
    /// $x_{\text{cap}} = P_{\text{in}} x_{\text{host}} \in \mathbb{R}^{d_B}$.
    ///
    /// # Errors
    /// Returns an error if `x_host.len() != self.host_dim()`.
    pub fn project_in(&self, x_host: &[f32]) -> Result<Vec<f32>, String> {
        if x_host.len() != self.host_dim() {
            return Err(format!(
                "bridge project_in: input len {} != host_dim {}",
                x_host.len(),
                self.host_dim()
            ));
        }
        match self {
            Self::Identity { .. } => Ok(x_host.to_vec()),
            Self::Procrustes { dim, in_proj, .. } => {
                let mut out = vec![0.0f32; *dim];
                for r in 0..*dim {
                    let mut sum = 0.0f64;
                    for c in 0..*dim {
                        sum += f64::from(in_proj[r * *dim + c]) * f64::from(x_host[c]);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[r] = sum as f32;
                    }
                }
                Ok(out)
            }
            Self::LowRank { host_dim, capsule_dim, rank, in_a, in_b, .. } => {
                let mut mid = vec![0.0f64; *rank];
                for k in 0..*rank {
                    let mut sum = 0.0f64;
                    for c in 0..*host_dim {
                        sum += f64::from(in_a[k * *host_dim + c]) * f64::from(x_host[c]);
                    }
                    mid[k] = sum;
                }
                let mut out = vec![0.0f32; *capsule_dim];
                for r in 0..*capsule_dim {
                    let mut sum = 0.0f64;
                    for k in 0..*rank {
                        sum += f64::from(in_b[r * *rank + k]) * mid[k];
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[r] = sum as f32;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Project a capsule output $y_{\text{cap}} \in \mathbb{R}^{d_B}$ back into host space:
    /// $y_{\text{host}} = P_{\text{out}} y_{\text{cap}} \in \mathbb{R}^{d_A}$.
    ///
    /// # Errors
    /// Returns an error if `y_cap.len() != self.capsule_dim()`.
    pub fn project_out(&self, y_cap: &[f32]) -> Result<Vec<f32>, String> {
        if y_cap.len() != self.capsule_dim() {
            return Err(format!(
                "bridge project_out: input len {} != capsule_dim {}",
                y_cap.len(),
                self.capsule_dim()
            ));
        }
        match self {
            Self::Identity { .. } => Ok(y_cap.to_vec()),
            Self::Procrustes { dim, out_proj, .. } => {
                let mut out = vec![0.0f32; *dim];
                for r in 0..*dim {
                    let mut sum = 0.0f64;
                    for c in 0..*dim {
                        sum += f64::from(out_proj[r * *dim + c]) * f64::from(y_cap[c]);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[r] = sum as f32;
                    }
                }
                Ok(out)
            }
            Self::LowRank { host_dim, capsule_dim, rank, out_a, out_b, .. } => {
                let mut mid = vec![0.0f64; *rank];
                for k in 0..*rank {
                    let mut sum = 0.0f64;
                    for c in 0..*capsule_dim {
                        sum += f64::from(out_a[k * *capsule_dim + c]) * f64::from(y_cap[c]);
                    }
                    mid[k] = sum;
                }
                let mut out = vec![0.0f32; *host_dim];
                for r in 0..*host_dim {
                    let mut sum = 0.0f64;
                    for k in 0..*rank {
                        sum += f64::from(out_b[r * *rank + k]) * mid[k];
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[r] = sum as f32;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Apply the transpose of the input bridge $P_{\text{in}}^\top v \in \mathbb{R}^{d_A}$
    /// to a vector $v \in \mathbb{R}^{d_B}$ in capsule coordinates (used for host router-row
    /// synthesis $r_{\text{host}, e} = P_{\text{in}}^\top \bar{x}_e$).
    ///
    /// # Errors
    /// Returns an error if `v_cap.len() != self.capsule_dim()`.
    pub fn project_in_transpose(&self, v_cap: &[f32]) -> Result<Vec<f32>, String> {
        if v_cap.len() != self.capsule_dim() {
            return Err(format!(
                "bridge project_in_transpose: input len {} != capsule_dim {}",
                v_cap.len(),
                self.capsule_dim()
            ));
        }
        match self {
            Self::Identity { .. } => Ok(v_cap.to_vec()),
            Self::Procrustes { dim, in_proj, .. } => {
                let mut out = vec![0.0f32; *dim];
                for c in 0..*dim {
                    let mut sum = 0.0f64;
                    for r in 0..*dim {
                        sum += f64::from(in_proj[r * *dim + c]) * f64::from(v_cap[r]);
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[c] = sum as f32;
                    }
                }
                Ok(out)
            }
            Self::LowRank { host_dim, capsule_dim, rank, in_a, in_b, .. } => {
                // P_in = in_b * in_a => P_in^T v = in_a^T * (in_b^T * v)
                let mut mid = vec![0.0f64; *rank];
                for k in 0..*rank {
                    let mut sum = 0.0f64;
                    for r in 0..*capsule_dim {
                        sum += f64::from(in_b[r * *rank + k]) * f64::from(v_cap[r]);
                    }
                    mid[k] = sum;
                }
                let mut out = vec![0.0f32; *host_dim];
                for c in 0..*host_dim {
                    let mut sum = 0.0f64;
                    for k in 0..*rank {
                        sum += f64::from(in_a[k * *host_dim + c]) * mid[k];
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        out[c] = sum as f32;
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Fit a zero-shot identity [`FittedBridge`] for same-base, same-dimension composition.
///
/// # Errors
/// Returns an error if `host_dim == 0` or `host_dim != capsule_dim`.
pub fn fit_bridge_identity(host_dim: usize, capsule_dim: usize) -> Result<FittedBridge, String> {
    if host_dim == 0 {
        return Err("identity bridge dimension must be > 0".into());
    }
    if host_dim != capsule_dim {
        return Err(format!(
            "identity bridge requires matching dimensions (host {host_dim} != capsule {capsule_dim})"
        ));
    }
    Ok(FittedBridge::Identity { dim: host_dim })
}

/// Fit a cross-base, same-dimension ($d_A = d_B = \text{dim}$) orthogonal Procrustes
/// [`FittedBridge`] $P = U V^\top$ from the thin SVD of $B^\top A$ on canonical
/// `probe_set_id` anchor bases `host_anchor` ($A \in \mathbb{R}^{N \times d}$) and
/// `capsule_anchor` ($B \in \mathbb{R}^{N \times d}$), both row-major.
///
/// # Errors
/// Returns an error if dimensions are zero, slice lengths disagree, or SVD fails.
pub fn fit_bridge_procrustes(
    host_anchor: &[f32],
    capsule_anchor: &[f32],
    n_probes: usize,
    dim: usize,
) -> Result<FittedBridge, String> {
    if n_probes == 0 || dim == 0 {
        return Err("Procrustes bridge requires n_probes > 0 and dim > 0".into());
    }
    let expected = n_probes * dim;
    if host_anchor.len() != expected || capsule_anchor.len() != expected {
        return Err(format!(
            "Procrustes anchor length mismatch: expected {expected}, got host {} and capsule {}",
            host_anchor.len(),
            capsule_anchor.len()
        ));
    }

    // Cross-covariance M = B^T A in R^{d x d}.
    let mut m = vec![0.0f64; dim * dim];
    for p in 0..n_probes {
        let a_row = &host_anchor[p * dim..(p + 1) * dim];
        let b_row = &capsule_anchor[p * dim..(p + 1) * dim];
        for i in 0..dim {
            let bi = f64::from(b_row[i]);
            for j in 0..dim {
                m[i * dim + j] += bi * f64::from(a_row[j]);
            }
        }
    }

    let svd = compute_thin_svd(&m, dim, dim)?;
    // P = U V^T (row-major [dim, dim]), P_out = P^T.
    let mut in_proj = vec![0.0f32; dim * dim];
    let mut out_proj = vec![0.0f32; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = 0.0f64;
            for k in 0..svd.k {
                sum += svd.u[i * svd.k + k] * svd.v[j * svd.k + k];
            }
            #[allow(clippy::cast_possible_truncation)]
            let val = sum as f32;
            in_proj[i * dim + j] = val;
            out_proj[j * dim + i] = val;
        }
    }

    // Compute relative Frobenius residual ||A P^T - B||_F / ||B||_F.
    let mut err_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    for p in 0..n_probes {
        let a_row = &host_anchor[p * dim..(p + 1) * dim];
        let b_row = &capsule_anchor[p * dim..(p + 1) * dim];
        for i in 0..dim {
            let mut pred = 0.0f64;
            for j in 0..dim {
                pred += f64::from(in_proj[i * dim + j]) * f64::from(a_row[j]);
            }
            let diff = pred - f64::from(b_row[i]);
            err_sq += diff * diff;
            b_sq += f64::from(b_row[i]) * f64::from(b_row[i]);
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let residual_error = (err_sq.sqrt() / b_sq.sqrt().max(1e-12)) as f32;

    Ok(FittedBridge::Procrustes { dim, in_proj, out_proj, residual_error })
}

/// Fit a cross-dimension ($d_A \ne d_B$, or general) low-rank / ridge [`FittedBridge`]
/// $(P_{\text{in}}, P_{\text{out}})$ from canonical `probe_set_id` anchor bases
/// `host_anchor` ($A \in \mathbb{R}^{N \times d_A}$) and `capsule_anchor`
/// ($B \in \mathbb{R}^{N \times d_B}$).
///
/// Solves ridge normal equations for $P_{\text{in}} \in \mathbb{R}^{d_B \times d_A}$ and
/// $P_{\text{out}} \in \mathbb{R}^{d_A \times d_B}$, then factors each via thin SVD to
/// rank `r = max_rank.min(host_dim).min(capsule_dim)`.
///
/// # Errors
/// Returns an error if dimensions/rank are zero, `ridge_lambda < 0`, slice lengths disagree,
/// or linear algebra fails.
#[allow(clippy::too_many_lines)]
pub fn fit_bridge_low_rank(
    host_anchor: &[f32],
    capsule_anchor: &[f32],
    n_probes: usize,
    host_dim: usize,
    capsule_dim: usize,
    max_rank: usize,
    ridge_lambda: f64,
) -> Result<FittedBridge, String> {
    if n_probes == 0 || host_dim == 0 || capsule_dim == 0 || max_rank == 0 {
        return Err("low-rank bridge requires positive n_probes, host_dim, capsule_dim, and max_rank".into());
    }
    if ridge_lambda < 0.0 || !ridge_lambda.is_finite() {
        return Err(format!("ridge_lambda must be finite and >= 0, got {ridge_lambda}"));
    }
    if host_anchor.len() != n_probes * host_dim {
        return Err(format!(
            "host_anchor len {} != n_probes ({n_probes}) * host_dim ({host_dim})",
            host_anchor.len()
        ));
    }
    if capsule_anchor.len() != n_probes * capsule_dim {
        return Err(format!(
            "capsule_anchor len {} != n_probes ({n_probes}) * capsule_dim ({capsule_dim})",
            capsule_anchor.len()
        ));
    }

    let lambda = ridge_lambda.max(1e-8);
    let rank = max_rank.min(host_dim).min(capsule_dim);

    // 1. Fit P_in: (A^T A + lambda I) P_in^T = A^T B  => P_in in R^{d_B x d_A}.
    let mut ata = vec![0.0f64; host_dim * host_dim];
    let mut atb = vec![0.0f64; host_dim * capsule_dim];
    for p in 0..n_probes {
        let a_row = &host_anchor[p * host_dim..(p + 1) * host_dim];
        let b_row = &capsule_anchor[p * capsule_dim..(p + 1) * capsule_dim];
        for i in 0..host_dim {
            let ai = f64::from(a_row[i]);
            for j in 0..host_dim {
                ata[i * host_dim + j] += ai * f64::from(a_row[j]);
            }
            for j in 0..capsule_dim {
                atb[i * capsule_dim + j] += ai * f64::from(b_row[j]);
            }
        }
    }
    for i in 0..host_dim {
        ata[i * host_dim + i] += lambda;
    }
    let p_in_t = solve_spd_system(&ata, &atb, host_dim, capsule_dim)?;
    let mut p_in = vec![0.0f64; capsule_dim * host_dim];
    for r in 0..capsule_dim {
        for c in 0..host_dim {
            p_in[r * host_dim + c] = p_in_t[c * capsule_dim + r];
        }
    }

    // 2. Fit P_out: (B^T B + lambda I) P_out^T = B^T A  => P_out in R^{d_A x d_B}.
    let mut btb = vec![0.0f64; capsule_dim * capsule_dim];
    let mut bta = vec![0.0f64; capsule_dim * host_dim];
    for p in 0..n_probes {
        let a_row = &host_anchor[p * host_dim..(p + 1) * host_dim];
        let b_row = &capsule_anchor[p * capsule_dim..(p + 1) * capsule_dim];
        for i in 0..capsule_dim {
            let bi = f64::from(b_row[i]);
            for j in 0..capsule_dim {
                btb[i * capsule_dim + j] += bi * f64::from(b_row[j]);
            }
            for j in 0..host_dim {
                bta[i * host_dim + j] += bi * f64::from(a_row[j]);
            }
        }
    }
    for i in 0..capsule_dim {
        btb[i * capsule_dim + i] += lambda;
    }
    let p_out_t = solve_spd_system(&btb, &bta, capsule_dim, host_dim)?;
    let mut p_out = vec![0.0f64; host_dim * capsule_dim];
    for r in 0..host_dim {
        for c in 0..capsule_dim {
            p_out[r * capsule_dim + c] = p_out_t[c * host_dim + r];
        }
    }

    // 3. Low-rank factor P_in = in_b * in_a and P_out = out_b * out_a via thin SVD.
    let svd_in = compute_thin_svd(&p_in, capsule_dim, host_dim)?;
    let mut in_a = vec![0.0f32; rank * host_dim];
    let mut in_b = vec![0.0f32; capsule_dim * rank];
    for k in 0..rank {
        let root_s = svd_in.s[k].max(0.0).sqrt();
        for c in 0..host_dim {
            #[allow(clippy::cast_possible_truncation)]
            {
                in_a[k * host_dim + c] = (root_s * svd_in.v[c * svd_in.k + k]) as f32;
            }
        }
        for r in 0..capsule_dim {
            #[allow(clippy::cast_possible_truncation)]
            {
                in_b[r * rank + k] = (svd_in.u[r * svd_in.k + k] * root_s) as f32;
            }
        }
    }

    let svd_out = compute_thin_svd(&p_out, host_dim, capsule_dim)?;
    let mut out_a = vec![0.0f32; rank * capsule_dim];
    let mut out_b = vec![0.0f32; host_dim * rank];
    for k in 0..rank {
        let root_s = svd_out.s[k].max(0.0).sqrt();
        for c in 0..capsule_dim {
            #[allow(clippy::cast_possible_truncation)]
            {
                out_a[k * capsule_dim + c] = (root_s * svd_out.v[c * svd_out.k + k]) as f32;
            }
        }
        for r in 0..host_dim {
            #[allow(clippy::cast_possible_truncation)]
            {
                out_b[r * rank + k] = (svd_out.u[r * svd_out.k + k] * root_s) as f32;
            }
        }
    }

    let mut bridge = FittedBridge::LowRank {
        host_dim,
        capsule_dim,
        rank,
        in_a,
        in_b,
        out_a,
        out_b,
        in_residual_error: 0.0,
        out_residual_error: 0.0,
    };

    // 4. Measure relative Frobenius residuals on both directions.
    let mut in_err_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    let mut out_err_sq = 0.0f64;
    let mut a_sq = 0.0f64;
    for p in 0..n_probes {
        let a_row = &host_anchor[p * host_dim..(p + 1) * host_dim];
        let b_row = &capsule_anchor[p * capsule_dim..(p + 1) * capsule_dim];
        let pred_b = bridge.project_in(a_row)?;
        let pred_a = bridge.project_out(b_row)?;
        for (&pb, &b) in pred_b.iter().zip(b_row) {
            let d = f64::from(pb) - f64::from(b);
            in_err_sq += d * d;
            b_sq += f64::from(b) * f64::from(b);
        }
        for (&pa, &a) in pred_a.iter().zip(a_row) {
            let d = f64::from(pa) - f64::from(a);
            out_err_sq += d * d;
            a_sq += f64::from(a) * f64::from(a);
        }
    }
    if let FittedBridge::LowRank { in_residual_error, out_residual_error, .. } = &mut bridge {
        #[allow(clippy::cast_possible_truncation)]
        {
            *in_residual_error = (in_err_sq.sqrt() / b_sq.sqrt().max(1e-12)) as f32;
            *out_residual_error = (out_err_sq.sqrt() / a_sq.sqrt().max(1e-12)) as f32;
        }
    }
    Ok(bridge)
}

/// Immediately synthesize a unit-normalized host router row
/// $r_{\text{host}, e} = P_{\text{in}}^\top \bar{x}_e / \|P_{\text{in}}^\top \bar{x}_e\|_2$
/// from a capsule's portable angular [`RouterPrototype`] and its fitted [`FittedBridge`],
/// enabling zero-retraining self-routing on mount.
///
/// # Errors
/// Returns an error if `prototype.direction.len() != bridge.capsule_dim()`.
pub fn synthesize_router_row(
    bridge: &FittedBridge,
    prototype: &RouterPrototype,
) -> Result<Vec<f32>, String> {
    let raw = bridge.project_in_transpose(&prototype.direction)?;
    Ok(normalize_unit(&raw))
}

// ----------------------------------------------------------------------------
// Unified RuntimeOverlayManager (wrapping mummu_format::OverlaySession + LoRA)
// ----------------------------------------------------------------------------

/// Synthesized host router entry produced when mounting a portable capsule.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesizedRouterEntry {
    pub expert_id: u32,
    /// Unit-normalized host router row $r_{\text{host}, e} = \widehat{P_{\text{in}}^\top \bar{x}_e}$.
    pub row: Vec<f32>,
    /// Carried von Mises-Fisher angular concentration $\kappa_e \in [0, 1]$.
    pub concentration: f32,
}

/// Summary of a successfully mounted capsule returned by [`RuntimeOverlayManager::mount_capsule`].
#[derive(Debug, Clone, PartialEq)]
pub struct MountedCapsuleInfo {
    pub capsule_id: [u8; 32],
    pub target_sub_moe: String,
    pub mode: OverlayMode,
    pub synthesized_routers: Vec<SynthesizedRouterEntry>,
}

/// Unified runtime overlay manager wrapping [`mummu_format::OverlaySession`] and
/// [`Adapters`]: hot-mounts and unmounts external `.mummu` expert/`SubMoE` capsules
/// AND legacy-style LoRA deltas onto an immutable base `.mummu` file with
/// `Add` / `Replace` / `Remove` semantics and atomic rollback on refusal.
pub struct RuntimeOverlayManager {
    session: OverlaySession,
    bridges: HashMap<[u8; 32], FittedBridge>,
    synthesized_routers: HashMap<[u8; 32], Vec<SynthesizedRouterEntry>>,
    adapters: Adapters,
}

impl RuntimeOverlayManager {
    /// Create a unified overlay manager backed by an immutable base `.mummu` v2 file.
    #[must_use]
    pub fn new(base: MummuFile) -> Self {
        Self {
            session: OverlaySession::new(base),
            bridges: HashMap::new(),
            synthesized_routers: HashMap::new(),
            adapters: Adapters::new(),
        }
    }

    /// The immutable base `.mummu` file.
    #[must_use]
    pub const fn base(&self) -> &MummuFile {
        self.session.base()
    }

    /// Underlying [`OverlaySession`].
    #[must_use]
    pub const fn session(&self) -> &OverlaySession {
        &self.session
    }

    /// Active capsule mounts in mount order.
    #[must_use]
    pub fn mounts(&self) -> &[(OverlayMount, MummuFile)] {
        self.session.mounts()
    }

    /// Fitted runtime [`FittedBridge`] for a mounted capsule.
    #[must_use]
    pub fn bridge(&self, capsule_id: &[u8; 32]) -> Option<&FittedBridge> {
        self.bridges.get(capsule_id)
    }

    /// Immediately synthesized host router rows for a mounted capsule.
    #[must_use]
    pub fn synthesized_routers(&self, capsule_id: &[u8; 32]) -> Option<&[SynthesizedRouterEntry]> {
        self.synthesized_routers.get(capsule_id).map(Vec::as_slice)
    }

    /// Hot-mount a standalone `.mummu` capsule onto `target_sub_moe` with `mode`
    /// (`Add`, `Replace`, or `Remove`) and a required [`FittedBridge`].
    ///
    /// Atomic: every structural (`op_graph`, `state_spec`, `route_rate`, `probe_set_id`),
    /// bridge, and prototype check completes before any state mutates. On refusal the
    /// session, bridges, and synthesized routers are left completely untouched.
    ///
    /// # Errors
    /// Returns an error if `bridge` is `None`, the capsule file is missing a manifest,
    /// `target_sub_moe` does not exist, structural compatibility fails, bridge dimensions
    /// disagree with host/capsule dimensions, or prototype synthesis fails.
    pub fn mount_capsule(
        &mut self,
        capsule_file: MummuFile,
        target_sub_moe: &str,
        mode: OverlayMode,
        bridge: Option<FittedBridge>,
    ) -> Result<MountedCapsuleInfo, String> {
        let fitted = bridge.ok_or_else(|| {
            format!("refused mount onto '{target_sub_moe}': missing required Bridge")
        })?;

        let cap = capsule_file
            .manifest()
            .capsules
            .first()
            .ok_or_else(|| "refused mount: overlay .mummu contains no CapsuleManifest".to_string())?;

        let target = self
            .session
            .base()
            .manifest()
            .topology
            .sub_moes
            .iter()
            .find(|s| s.id == target_sub_moe)
            .ok_or_else(|| format!("refused mount: target SubMoE '{target_sub_moe}' not found"))?;

        if fitted.host_dim() != target.in_dim {
            return Err(format!(
                "refused mount: bridge host_dim {} != target SubMoE '{target_sub_moe}' in_dim {}",
                fitted.host_dim(),
                target.in_dim
            ));
        }
        if fitted.capsule_dim() != cap.interface.in_dim {
            return Err(format!(
                "refused mount: bridge capsule_dim {} != capsule in_dim {}",
                fitted.capsule_dim(),
                cap.interface.in_dim
            ));
        }

        let format_bridge = fitted.to_format_bridge();
        // Validate structural compatibility before mutating any state.
        cap.check_compatible(target, &format_bridge)
            .map_err(|e| format!("refused mount onto '{target_sub_moe}': {e}"))?;

        // Pre-synthesize all host router rows before mutating any state.
        let mut synth = Vec::with_capacity(cap.prototypes.len());
        if mode != OverlayMode::Remove {
            for proto in &cap.prototypes {
                let row = synthesize_router_row(&fitted, proto)?;
                synth.push(SynthesizedRouterEntry {
                    expert_id: proto.expert_id,
                    row,
                    concentration: proto.concentration,
                });
            }
        }

        let capsule_id = cap.content_id;
        // Commit atomically: OverlaySession::mount_overlay re-checks compatibility and pushes.
        self.session
            .mount_overlay(capsule_file, target_sub_moe, mode, format_bridge)
            .map_err(|e| format!("refused mount onto '{target_sub_moe}': {e}"))?;

        self.bridges.insert(capsule_id, fitted);
        self.synthesized_routers.insert(capsule_id, synth.clone());

        Ok(MountedCapsuleInfo {
            capsule_id,
            target_sub_moe: target_sub_moe.to_string(),
            mode,
            synthesized_routers: synth,
        })
    }

    /// Hot-mount a capsule while automatically fitting the appropriate [`FittedBridge`]
    /// from the base `SubMoE`'s and capsule's canonical `probe_set_id` [`AlignmentAnchor`]s:
    /// - Identical anchor bytes & matching dims -> [`fit_bridge_identity`]
    /// - Different bases, matching dims -> [`fit_bridge_procrustes`]
    /// - Cross-dimension (`d_A != d_B`) -> [`fit_bridge_low_rank`]
    ///
    /// # Errors
    /// Returns an error if anchors are incompatible, bridge fitting fails, or mounting is refused.
    pub fn mount_capsule_auto_bridge(
        &mut self,
        capsule_file: MummuFile,
        target_sub_moe: &str,
        mode: OverlayMode,
        max_low_rank: usize,
        ridge_lambda: f64,
    ) -> Result<MountedCapsuleInfo, String> {
        let cap = capsule_file
            .manifest()
            .capsules
            .first()
            .ok_or_else(|| "refused mount: overlay .mummu contains no CapsuleManifest".to_string())?;
        let target = self
            .session
            .base()
            .manifest()
            .topology
            .sub_moes
            .iter()
            .find(|s| s.id == target_sub_moe)
            .ok_or_else(|| format!("refused mount: target SubMoE '{target_sub_moe}' not found"))?;

        if cap.anchor.probe_set_id != target.alignment_anchor.probe_set_id {
            return Err("refused mount: alignment probe_set_id mismatch".into());
        }

        let host_bytes = self
            .session
            .base()
            .slice(target.alignment_anchor.basis_span)
            .map_err(|e| e.to_string())?;
        let cap_bytes = capsule_file
            .slice(cap.anchor.basis_span)
            .map_err(|e| e.to_string())?;

        let fitted = if target.in_dim == cap.interface.in_dim && host_bytes == cap_bytes {
            fit_bridge_identity(target.in_dim, cap.interface.in_dim)?
        } else {
            let (host_vals, n_host) = decode_anchor_basis(host_bytes, target.alignment_anchor.basis_dim)?;
            let (cap_vals, n_cap) = decode_anchor_basis(cap_bytes, cap.anchor.basis_dim)?;
            if n_host != n_cap {
                return Err(format!(
                    "refused mount: anchor probe count mismatch (host {n_host} != capsule {n_cap})"
                ));
            }
            if target.in_dim == cap.interface.in_dim && target.alignment_anchor.basis_dim == target.in_dim {
                fit_bridge_procrustes(&host_vals, &cap_vals, n_host, target.in_dim)?
            } else {
                fit_bridge_low_rank(
                    &host_vals,
                    &cap_vals,
                    n_host,
                    target.alignment_anchor.basis_dim,
                    cap.anchor.basis_dim,
                    max_low_rank,
                    ridge_lambda,
                )?
            }
        };

        self.mount_capsule(capsule_file, target_sub_moe, mode, Some(fitted))
    }

    /// Unmount a previously mounted capsule by `capsule_id`, returning `true` if removed.
    pub fn unmount_capsule(&mut self, capsule_id: &[u8; 32]) -> bool {
        let removed = self.session.unmount(capsule_id);
        if removed {
            self.bridges.remove(capsule_id);
            self.synthesized_routers.remove(capsule_id);
        }
        removed
    }

    /// Resolve a tensor's zero-copy bytes across the mounted overlay stack and immutable base:
    /// - Most-recent `Add` / `Replace` mount containing `name` wins over older mounts and base.
    /// - A most-recent `Remove` mount referencing `name` hides the tensor and returns an error.
    ///
    /// # Errors
    /// Returns an error if the tensor was removed by an overlay or is absent from all layers.
    pub fn resolve_tensor_bytes(&self, name: &str, precision: Precision) -> Result<&[u8], String> {
        for (mount, file) in self.session.mounts().iter().rev() {
            let has_tensor = file.manifest().tensors.iter().any(|t| t.name == name);
            if mount.mode == OverlayMode::Remove {
                if has_tensor {
                    return Err(format!("tensor '{name}' removed by overlay mount"));
                }
                continue;
            }
            if let Ok(bytes) = file.tensor_bytes(name, precision) {
                return Ok(bytes);
            }
        }
        self.session
            .base()
            .tensor_bytes(name, precision)
            .map_err(|e| e.to_string())
    }

    // -- Unified legacy LoRA hot-swap surface beside the .mummu overlay session --

    /// Bind a base linear projection so legacy LoRA mounts can swap deltas onto it.
    pub fn bind_lora(&mut self, module: impl Into<String>, linear: Arc<AdaptedLinear>) {
        self.adapters.bind(module, linear);
    }

    /// Load and immediately activate a legacy LoRA [`Adapter`] under `name`.
    /// Atomic: if activation is refused (unbound target or shape mismatch), the
    /// adapter is rolled back and the previously active adapter stays on.
    ///
    /// # Errors
    /// Returns an error if the adapter carries unsupported legs or cannot bind/activate.
    pub fn mount_lora(&mut self, name: &str, adapter: Adapter) -> Result<Option<String>, String> {
        let had_existing = self.adapters.loaded.contains_key(name);
        let prev_adapter = self.adapters.loaded.get(name).cloned();
        self.adapters.insert(name, adapter)?;
        match self.adapters.with_adapter(Some(name)) {
            Ok(prev) => Ok(prev),
            Err(err) => {
                // Atomic rollback of the failed mount.
                if had_existing {
                    if let Some(old) = prev_adapter {
                        let _ = self.adapters.insert(name, old);
                    }
                } else {
                    self.adapters.unload(name);
                }
                Err(err)
            }
        }
    }

    /// Activate an already-loaded legacy LoRA adapter (or `None` to clear).
    ///
    /// # Errors
    /// As [`Adapters::with_adapter`].
    pub fn activate_lora(&mut self, name: Option<&str>) -> Result<Option<String>, String> {
        self.adapters.with_adapter(name)
    }

    /// Unmount (unload and deactivate if active) a legacy LoRA adapter.
    pub fn unmount_lora(&mut self, name: &str) -> bool {
        self.adapters.unload(name)
    }

    /// Currently active legacy LoRA adapter name, if any.
    #[must_use]
    pub fn active_lora(&self) -> Option<&str> {
        self.adapters.active()
    }

    /// Access the underlying legacy [`Adapters`] registry.
    #[must_use]
    pub const fn adapters(&self) -> &Adapters {
        &self.adapters
    }

    /// Mutably access the underlying legacy [`Adapters`] registry.
    #[must_use]
    pub const fn adapters_mut(&mut self) -> &mut Adapters {
        &mut self.adapters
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
        let base = crate::nn::linear::linear_from(Tensor::from_data(TensorData::new(base_w.clone(), [3, 2]), &device), None);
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
        let base = crate::nn::linear::linear_from(Tensor::from_data(TensorData::new(base_w, [3, 2]), &device), None);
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

    // ------------------------------------------------------------------------
    // Phase 7B tests: Procrustes & Low-Rank Bridge fitting, router synthesis,
    // capsule extraction, and RuntimeOverlayManager hot-mount / rollback
    // ------------------------------------------------------------------------

    #[test]
    fn procrustes_bridge_recovers_known_rotation_exactly() {
        let dim = 4usize;
        let n_probes = 12usize;

        // Build a known 4x4 orthogonal matrix Q as a product of two Givens rotations.
        let mut q = vec![0.0f64; dim * dim];
        for i in 0..dim {
            q[i * dim + i] = 1.0;
        }
        let apply_givens = |mat: &mut [f64], i: usize, j: usize, theta: f64| {
            let (c, s) = (theta.cos(), theta.sin());
            for col in 0..dim {
                let a = mat[i * dim + col];
                let b = mat[j * dim + col];
                mat[i * dim + col] = c * a - s * b;
                mat[j * dim + col] = s * a + c * b;
            }
        };
        apply_givens(&mut q, 0, 1, 0.73);
        apply_givens(&mut q, 2, 3, -1.12);
        apply_givens(&mut q, 1, 2, 0.41);

        // Full-rank host anchor A [n_probes, dim] and rotated capsule anchor B = A Q^T (so b_p = Q a_p).
        let mut host_anchor = vec![0.0f32; n_probes * dim];
        let mut cap_anchor = vec![0.0f32; n_probes * dim];
        for p in 0..n_probes {
            for c in 0..dim {
                let v = (((p * 7 + c * 3 + 1) as f64).sin() * 1.5
                    + ((p + 1) as f64 * (c + 1) as f64 * 0.23).cos()) as f32;
                host_anchor[p * dim + c] = v;
            }
            for i in 0..dim {
                let mut sum = 0.0f64;
                for j in 0..dim {
                    sum += q[i * dim + j] * f64::from(host_anchor[p * dim + j]);
                }
                cap_anchor[p * dim + i] = sum as f32;
            }
        }

        let bridge = fit_bridge_procrustes(&host_anchor, &cap_anchor, n_probes, dim)
            .expect("fit procrustes");
        let FittedBridge::Procrustes { in_proj, out_proj, residual_error, .. } = &bridge else {
            panic!("expected Procrustes bridge");
        };
        assert!(*residual_error < 1e-5, "residual_error={residual_error}");
        for i in 0..dim {
            for j in 0..dim {
                let got = f64::from(in_proj[i * dim + j]);
                let want = q[i * dim + j];
                assert!(
                    (got - want).abs() < 1e-5,
                    "P[{i},{j}] = {got}, expected {want}"
                );
                let got_out = f64::from(out_proj[j * dim + i]);
                assert!(
                    (got_out - want).abs() < 1e-5,
                    "P_out[{j},{i}] = {got_out}, expected {want}"
                );
            }
        }

        // Verify router-row synthesis preserves dot product: <r_host, x_host> == <x_bar_e, P x_host>.
        let x_host = vec![0.3f32, -0.7, 0.5, 0.2];
        let x_cap = bridge.project_in(&x_host).unwrap();
        let proto = RouterPrototype {
            expert_id: 0,
            direction: normalize_unit(&[1.0, -2.0, 0.5, 1.5]),
            concentration: 0.9,
        };
        let r_host = synthesize_router_row(&bridge, &proto).unwrap();
        let lhs: f32 = r_host.iter().zip(&x_host).map(|(a, b)| a * b).sum();
        let rhs: f32 = proto.direction.iter().zip(&x_cap).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-5, "router score mismatch: {lhs} vs {rhs}");
    }

    #[test]
    fn cross_dimension_low_rank_bridge_and_router_synthesis() {
        let d_host = 6usize;
        let d_cap = 4usize;
        let n_probes = 24usize;

        // True rank-3 linear map M [d_cap, d_host] generating B = A M^T.
        let mut true_m = vec![0.0f64; d_cap * d_host];
        for r in 0..d_cap {
            for c in 0..d_host {
                true_m[r * d_host + c] =
                    ((r + 1) as f64 * 0.4 * ((c + 1) as f64 * 0.7).sin())
                        + ((r + c + 1) as f64 * 0.3).cos() * 0.25;
            }
        }
        let mut host_anchor = vec![0.0f32; n_probes * d_host];
        let mut cap_anchor = vec![0.0f32; n_probes * d_cap];
        for p in 0..n_probes {
            for c in 0..d_host {
                host_anchor[p * d_host + c] =
                    (((p * 11 + c * 5 + 2) as f64 * 0.37).sin()
                        + ((p + 2) as f64 * (c + 1) as f64 * 0.19).cos()) as f32;
            }
            for r in 0..d_cap {
                let mut sum = 0.0f64;
                for c in 0..d_host {
                    sum += true_m[r * d_host + c] * f64::from(host_anchor[p * d_host + c]);
                }
                cap_anchor[p * d_cap + r] = sum as f32;
            }
        }

        let bridge =
            fit_bridge_low_rank(&host_anchor, &cap_anchor, n_probes, d_host, d_cap, 4, 1e-6)
                .expect("fit low-rank bridge");
        let FittedBridge::LowRank { rank, in_residual_error, .. } = &bridge else {
            panic!("expected LowRank bridge");
        };
        assert_eq!(*rank, 4);
        assert!(
            *in_residual_error < 1e-3,
            "in_residual_error={in_residual_error}"
        );

        // Verify router-row synthesis r_host = normalize(P_in^T x_bar_e).
        let proto = RouterPrototype {
            expert_id: 2,
            direction: normalize_unit(&[0.5, -1.0, 0.25, 0.75]),
            concentration: 0.85,
        };
        let r_host = synthesize_router_row(&bridge, &proto).unwrap();
        assert_eq!(r_host.len(), d_host);
        let r_norm: f32 = r_host.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((r_norm - 1.0).abs() < 1e-5, "router row must be unit norm, got {r_norm}");

        // Check proportionality with exact transpose P_in^T x_bar_e:
        // <P_in^T x_bar_e, x_host> == <x_bar_e, P_in x_host>.
        let raw = bridge.project_in_transpose(&proto.direction).unwrap();
        let x_host = vec![0.4f32, -0.2, 0.8, -0.5, 0.1, 0.6];
        let x_cap = bridge.project_in(&x_host).unwrap();
        let lhs: f32 = raw.iter().zip(&x_host).map(|(a, b)| a * b).sum();
        let rhs: f32 = proto.direction.iter().zip(&x_cap).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-5, "adjoint identity failed: {lhs} vs {rhs}");
    }

    fn write_test_mummu_base(
        path: &Path,
        sub_id: &str,
        dim: usize,
        probe_set_id: [u8; 32],
        anchor_vals: &[f32],
        e0_byte: u8,
        e1_byte: u8,
        state_spec: mummu_format::StateSpec,
    ) {
        use std::collections::BTreeMap;
        use mummu_format::{
            ActivationKind, AdaptiveBlock, CouplingHint, CurveFamily, CurveMissEntry, Op,
            RouteRate, RouterSpec, SubMoE, TensorRole,
        };

        let mut writer = MummuWriter::new();
        let h_e0 = writer.push_blob(vec![e0_byte; 256], true);
        let h_e1 = writer.push_blob(vec![e1_byte; 256], true);
        let h_anchor = writer.push_blob(encode_anchor_basis(anchor_vals), false);

        writer
            .write_to(path, |at| {
                let mut t0 = BTreeMap::new();
                t0.insert(Precision::Q4, at(h_e0));
                let mut t1 = BTreeMap::new();
                t1.insert(Precision::Q4, at(h_e1));
                let sub = SubMoE {
                    id: sub_id.into(),
                    in_dim: dim,
                    out_dim: dim,
                    route_rate: RouteRate::Token,
                    op_graph: vec![
                        Op::Linear { in_dim: dim, out_dim: 16, bias: false },
                        Op::Activation { name: ActivationKind::Silu },
                        Op::Linear { in_dim: 16, out_dim: dim, bias: false },
                    ],
                    router: RouterSpec::Linear { in_dim: dim, expert_count: 2, selection_only: true },
                    state_spec,
                    blocks: vec![AdaptiveBlock {
                        start_layer: 0,
                        end_layer: 1,
                        router_tensor: String::new(),
                    }],
                    expert_widths: vec![vec![
                        ExpertWidth::new(16).unwrap(),
                        ExpertWidth::new(8).unwrap(),
                    ]],
                    expert_tensors: vec![vec![vec!["e0_l0".into()], vec!["e1_l0".into()]]],
                    alignment_anchor: AlignmentAnchor {
                        probe_set_id,
                        basis_dim: dim,
                        basis_span: at(h_anchor),
                    },
                    curve: CurveSection {
                        family: CurveFamily::CubicHermite,
                        tangent_dim: 4,
                        hierarchy: vec![
                            CurveMissEntry {
                                expert_id: 1,
                                worst_miss: 0.02,
                                unit_count: 8,
                                native_bytes: 256,
                                tangent_summary: vec![0.1; 4],
                            },
                            CurveMissEntry {
                                expert_id: 0,
                                worst_miss: 0.15,
                                unit_count: 16,
                                native_bytes: 256,
                                tangent_summary: vec![0.2; 4],
                            },
                        ],
                        adjust_levels: vec![AdjustLevel { miss_threshold: 0.0, deltas: Vec::new() }],
                        coupling_hints: vec![CouplingHint {
                            from_sub_moe: "in".into(),
                            to_sub_moe: sub_id.into(),
                            strength: 0.5,
                        }],
                    },
                };
                Manifest {
                    version: FORMAT_VERSION,
                    model_name: format!("test-{sub_id}"),
                    topology: GraphTopology {
                        execution_order: vec![sub_id.into()],
                        sub_moes: vec![sub],
                        norm_tensors: Vec::new(),
                        tokenizer: TokenizerBlock {
                            tokenizer_json: "{}".into(),
                            bos_id: Some(1),
                            eos_ids: vec![2],
                            chat_template: None,
                        },
                    },
                    tensors: vec![
                        TensorEntry {
                            name: "e0_l0".into(),
                            role: TensorRole::ExpertWeight,
                            shape: vec![16, dim],
                            source_native: Precision::Q4,
                            tiers: t0,
                        },
                        TensorEntry {
                            name: "e1_l0".into(),
                            role: TensorRole::ExpertWeight,
                            shape: vec![8, dim],
                            source_native: Precision::Q4,
                            tiers: t1,
                        },
                    ],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .expect("write test .mummu");
    }

    #[test]
    fn capsule_extraction_and_runtime_overlay_mount_modes_with_atomic_rollback() {
        let dir = std::env::temp_dir().join(format!("mummu-7b-overlay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let probe_id = mummu_format::canonical_v1_id();
        let dim = 4usize;
        let anchor_vals: Vec<f32> = (0..32).map(|i| ((i + 1) as f32 * 0.31).sin()).collect();

        let base_path = dir.join("base.mummu");
        let donor_path = dir.join("donor.mummu");
        let bad_state_path = dir.join("bad_state.mummu");
        write_test_mummu_base(
            &base_path,
            "moe_0",
            dim,
            probe_id,
            &anchor_vals,
            0x11,
            0x22,
            mummu_format::StateSpec::Stateless,
        );
        write_test_mummu_base(
            &donor_path,
            "moe_0",
            dim,
            probe_id,
            &anchor_vals,
            0xAA,
            0xBB,
            mummu_format::StateSpec::Stateless,
        );
        write_test_mummu_base(
            &bad_state_path,
            "moe_0",
            dim,
            probe_id,
            &anchor_vals,
            0xCC,
            0xDD,
            mummu_format::StateSpec::Recurrent { state_shape: vec![4] },
        );

        // 1. Extract single expert capsule AND full SubMoE capsule.
        let donor = MummuFile::open(&donor_path).unwrap();
        let expert_cap_path = dir.join("expert0.capsule.mummu");
        let submoe_cap_path = dir.join("submoe.capsule.mummu");
        extract_expert_capsule(
            &donor,
            "moe_0",
            0,
            vec![RouterPrototype { expert_id: 0, direction: vec![3.0, 4.0, 0.0, 0.0], concentration: 0.9 }],
            vec!["code".into()],
            &expert_cap_path,
        )
        .expect("extract expert capsule");
        extract_sub_moe_capsule(
            &donor,
            "moe_0",
            vec![
                RouterPrototype { expert_id: 0, direction: vec![1.0, 0.0, 0.0, 0.0], concentration: 0.8 },
                RouterPrototype { expert_id: 1, direction: vec![0.0, 1.0, 0.0, 0.0], concentration: 0.7 },
            ],
            vec!["math".into()],
            &submoe_cap_path,
        )
        .expect("extract sub_moe capsule");

        let bad_donor = MummuFile::open(&bad_state_path).unwrap();
        let bad_cap_path = dir.join("bad.capsule.mummu");
        extract_expert_capsule(
            &bad_donor,
            "moe_0",
            0,
            vec![RouterPrototype { expert_id: 0, direction: vec![1.0, 0.0, 0.0, 0.0], concentration: 0.9 }],
            vec![],
            &bad_cap_path,
        )
        .expect("extract bad-state capsule");

        // 2. Open base in RuntimeOverlayManager and verify Replace, Add, Remove, and rollback.
        let base = MummuFile::open(&base_path).unwrap();
        let mut mgr = RuntimeOverlayManager::new(base);
        assert_eq!(mgr.resolve_tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0x11; 256][..]);

        // Missing bridge must be refused atomically.
        let cap_missing = MummuFile::open(&expert_cap_path).unwrap();
        let err = mgr
            .mount_capsule(cap_missing, "moe_0", OverlayMode::Replace, None)
            .unwrap_err();
        assert!(err.contains("missing required Bridge"), "{err}");
        assert!(mgr.mounts().is_empty());

        // Valid Replace mount with identity bridge.
        let cap_replace = MummuFile::open(&expert_cap_path).unwrap();
        let info = mgr
            .mount_capsule(
                cap_replace,
                "moe_0",
                OverlayMode::Replace,
                Some(fit_bridge_identity(dim, dim).unwrap()),
            )
            .expect("mount Replace capsule");
        assert_eq!(mgr.mounts().len(), 1);
        assert_eq!(info.synthesized_routers.len(), 1);
        assert!((info.synthesized_routers[0].row[0] - 0.6).abs() < 1e-5);
        assert!((info.synthesized_routers[0].row[1] - 0.8).abs() < 1e-5);
        assert_eq!(mgr.resolve_tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0xAA; 256][..]);

        // Incompatible state_spec mount must be refused with atomic rollback (previous mount intact!).
        let bad_cap = MummuFile::open(&bad_cap_path).unwrap();
        let err = mgr
            .mount_capsule(
                bad_cap,
                "moe_0",
                OverlayMode::Add,
                Some(fit_bridge_identity(dim, dim).unwrap()),
            )
            .unwrap_err();
        assert!(err.contains("state_spec"), "{err}");
        assert_eq!(mgr.mounts().len(), 1);
        assert_eq!(mgr.resolve_tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0xAA; 256][..]);

        // Valid Add mount of full SubMoE capsule via auto-bridge.
        let sub_cap = MummuFile::open(&submoe_cap_path).unwrap();
        let sub_info = mgr
            .mount_capsule_auto_bridge(sub_cap, "moe_0", OverlayMode::Add, 4, 1e-6)
            .expect("mount SubMoE Add");
        assert_eq!(mgr.mounts().len(), 2);
        assert_eq!(sub_info.synthesized_routers.len(), 2);
        assert_eq!(mgr.resolve_tensor_bytes("e1_l0", Precision::Q4).unwrap(), &vec![0xBB; 256][..]);

        // Valid Remove mount hides e0_l0.
        let rem_cap = MummuFile::open(&expert_cap_path).unwrap();
        mgr.mount_capsule(
            rem_cap,
            "moe_0",
            OverlayMode::Remove,
            Some(fit_bridge_identity(dim, dim).unwrap()),
        )
        .expect("mount Remove");
        assert!(mgr.resolve_tensor_bytes("e0_l0", Precision::Q4).is_err());

        // Unmount expert capsule restores base e0_l0 (sub_cap still provides e0_l0=0xAA until unmounted).
        assert!(mgr.unmount_capsule(&info.capsule_id));
        assert!(mgr.unmount_capsule(&sub_info.capsule_id));
        assert!(mgr.mounts().is_empty());
        assert_eq!(mgr.resolve_tensor_bytes("e0_l0", Precision::Q4).unwrap(), &vec![0x11; 256][..]);

        // Also verify legacy LoRA hot-swap through RuntimeOverlayManager + atomic rollback.
        let linear = toy_linear();
        mgr.bind_lora("model.layers.0.self_attn.q_proj", Arc::clone(&linear));
        mgr.mount_lora("a", toy_adapter(2.0)).unwrap();
        assert_eq!(mgr.active_lora(), Some("a"));
        assert_eq!(run(&linear), vec![38.0, 47.0]);
        let mut stray = toy_adapter(1.0);
        stray.deltas[0].module = "model.layers.0.self_attn.v_proj".into();
        assert!(mgr.mount_lora("stray", stray).is_err());
        assert_eq!(mgr.active_lora(), Some("a"));
        assert!(mgr.unmount_lora("a"));
        assert_eq!(run(&linear), vec![4.0, 5.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
