//! A graph and where its weights came from: one loader for every model a
//! server keeps. [`Stored`] is an onboarded [`Graph`] that frees what it
//! holds when it goes.
//!
//! Three sources, one result:
//! - [`Stored::open_gguf`]: the file's own blocks ([`crate::onboard`]);
//! - [`Stored::open_pack`]: a `.mummu` pack, each weight read at the
//!   precision and onto the device its placement picks;
//! - [`Stored::open_dir`]: a safetensors checkpoint.
//!
//! The first two are placed by the same call ([`crate::onboard::place`]),
//! which also moves them. [`Stored::read_pack`] reads a pack as it is told,
//! for comparisons.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::gguf::{GgufFile, GgufTensorInfo, GgufValue};
use crate::gguf::GgufMap;
use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights, kquant};
use crate::onboard::source::Sources;
use crate::onboard::{Block, Graph};
use crate::pack::{ImportAction, Pack, Precision, Role, TensorEntry};
use crate::tier::Tier;

/// What of a pack's FFNs does not live in the trunk.
#[derive(Default)]
pub enum Remote<'a> {
    /// Nothing: every FFN is whole in its layer.
    #[default]
    None,
    /// Of a partitioned dense FFN, layer `l` keeps the clusters `local(l)`
    /// and `far[l]` runs the others.
    Clusters { local: &'a dyn Fn(usize) -> Vec<usize>, far: Vec<Vec<Arc<dyn ExpertExec>>> },
}

/// A resident model.
pub struct Stored {
    pub graph: Graph,
}

impl From<Graph> for Stored {
    fn from(graph: Graph) -> Self {
        Self { graph }
    }
}

impl Stored {
    /// A GGUF, on `device`, in the file's own blocks where they run.
    ///
    /// # Errors
    /// As [`crate::onboard::onboard_gguf`].
    pub fn open_gguf(path: &Path, device: &Device) -> Result<Self, String> {
        taking(device);
        Ok(crate::onboard::onboard_gguf(path, device, crate::onboard::Options::default())?.graph.into())
    }

    /// A safetensors checkpoint directory, by its `config.json`.
    ///
    /// # Errors
    /// An unreadable or unknown `config.json`, or a load failure.
    pub fn open_dir(dir: &Path, device: &Device) -> Result<Self, String> {
        use crate::models::{lfm2, olmoe, qwen2, qwen3};
        use crate::onboard::ingest;
        taking(device);
        let config = std::fs::read(dir.join("config.json")).map_err(|e| format!("config.json: {e}"))?;
        let config: serde_json::Value = serde_json::from_slice(&config).map_err(|e| format!("config.json: {e}"))?;
        let graph = match config["model_type"].as_str() {
            Some("qwen2") => ingest::qwen2(&qwen2::load_from_dir(dir, device).map_err(|e| e.to_string())?),
            Some("qwen3") => ingest::qwen3(&qwen3::load_from_dir(dir, device).map_err(|e| e.to_string())?),
            Some("lfm2") => ingest::lfm2(&lfm2::load_from_dir(dir, device).map_err(|e| e.to_string())?),
            Some("olmoe") => ingest::olmoe(&olmoe::load_from_dir(dir, device).map_err(|e| e.to_string())?),
            other => return Err(format!("no safetensors loader for model type {other:?}")),
        };
        Ok(graph.into())
    }

    /// A `.mummu` pack to run on `device`, placed as a GGUF is: what the
    /// device does not take stays on the host, and each weight is read
    /// straight to where it goes. `id` is the weights' ([`crate::auto::file_id`]
    /// of the GGUF the pack was made from).
    ///
    /// # Errors
    /// A pack that does not open or read, an architecture without a
    /// skeleton, a parameter the pack does not supply, or an entry no
    /// parameter takes.
    pub fn open_pack(dir: &Path, id: &str, device: &Device) -> Result<Self, String> {
        crate::backend::configure_runtime();
        taking(device);
        let mut out = Self::unplaced(dir)?;
        crate::onboard::place::place(&mut out.graph, id, device)?;
        Ok(out)
    }

    /// The model of a pack with its matrices as shapes, for placement to read.
    fn unplaced(dir: &Path) -> Result<Self, String> {
        let pack = Pack::open(dir)?;
        let header = pack.header()?;
        let experts = expert_shape(&pack).map(|shape| Ok::<_, String>((shape, Experts::new(Pack::open(dir)?)?))).transpose()?;
        // The rows' homes, read when placed.
        let pool = experts.as_ref().map(|((layers, per), x)| empty_rows(x, *layers, *per)).transpose()?;
        let mut fill = Fill::new(&pack, None, None)?;
        let graph = skeleton(&header, &mut fill, pool)?;
        let entries = fill.finish()?;
        let at: HashMap<&str, usize> = pack.manifest.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
        let entries = entries.into_iter().map(|(p, name)| (p, at[name.as_str()])).collect();
        let mut out = Self { graph };
        out.graph.sources = Some(Arc::new(Sources::new(pack, entries, experts.map(|e| e.1))));
        Ok(out)
    }

    /// A pack read as it is told: every tensor on `device` at the level
    /// `choose` names (one the pack lacks falls back to its best), never
    /// placed. For comparing levels and layouts.
    ///
    /// # Errors
    /// As [`Self::open_pack`].
    pub fn read_pack(dir: &Path, device: &Device, choose: &dyn Fn(&TensorEntry) -> Precision, remote: Remote<'_>) -> Result<Self, String> {
        taking(device);
        let pack = Pack::open(dir)?;
        let header = pack.header()?;
        let local = match &remote {
            Remote::Clusters { local, .. } => Some(*local),
            Remote::None => None,
        };
        let pool = match expert_shape(&pack) {
            Some((layers, per)) => {
                let x = Experts::new(Pack::open(dir)?)?;
                // Experts are at home on the host, wherever the trunk is.
                let level = pack.manifest.tensors.iter().find(|t| matches!(t.role, Role::Expert { .. })).map_or(Precision::F32, choose);
                Some(expert_rows(&x, layers, per, level)?)
            }
            None => None,
        };
        let mut fill = Fill::new(&pack, Some((device, choose)), local)?;
        let mut graph = skeleton(&header, &mut fill, pool)?;
        fill.finish()?;
        if let Remote::Clusters { far, .. } = remote {
            crate::onboard::moe::attach_far(&mut graph, &far);
        }
        graph.nodes.iter_mut().for_each(|n| n.device = Some(device.clone()));
        Ok(Self { graph })
    }

    /// Answer a prompt: the one decode driver of a served model.
    ///
    /// The step is captured and replayed ([`crate::capture`]) where auto
    /// kept it and the graph is capturable as placed; everywhere else (the
    /// host, whose fused kernels have no launches to save, and a split
    /// model) the ordinary runner decodes, with whatever speculation auto
    /// chose. A prompt that shares a prefix with a state in `reuse` resumes
    /// from it. `placed` rows (image patches) stand in for their tokens.
    ///
    /// Every device call runs on the stream the weights were loaded on,
    /// whichever thread polls ([`crate::home`]).
    ///
    /// # Errors
    /// As [`crate::models::generate_constrained`].
    #[allow(clippy::too_many_arguments)]
    pub async fn generate(
        &self,
        prompt_ids: &[u32],
        placed: &[crate::vision::Placed],
        max_tokens: usize,
        opts: &SamplerOptions,
        device: &Device,
        reuse: Option<&crate::reuse::Store>,
        on_token: impl OnToken,
        constraint: Option<&mut dyn crate::constrain::Constraint>,
    ) -> Result<Generated, String> {
        use crate::capture::{self, DecodeRequest, applies, step_mode};
        let g = &self.graph;
        crate::home::HOME
            .poll_on(async {
                if !placed.is_empty() {
                    let prompt = crate::models::MultimodalPrompt { ids: prompt_ids, placed, max_tokens, opts, device };
                    return crate::models::generate_multimodal(g, &prompt, on_token, constraint).await;
                }
                let req = DecodeRequest { prompt_ids, max_tokens, opts, device, mode: step_mode() };
                if crate::backend::is_flex(device) || !applies(g, &req) {
                    return crate::models::generate_reusing(g, reuse, prompt_ids, max_tokens, opts, device, on_token, constraint).await;
                }
                // Boxed: the captured driver's state would otherwise sit
                // inline in every request's future.
                capture::on_this_thread(Box::pin(capture::generate_reusing(g, req, reuse, on_token, constraint))).await
            })
            .await
    }

    /// Every expert pool the graph runs on, each once.
    #[must_use]
    pub fn pools(&self) -> Vec<Arc<ExpertPool>> {
        let mut out: Vec<Arc<ExpertPool>> = Vec::new();
        for n in &self.graph.nodes {
            let p = match &n.block {
                Block::Ffn(p) => &p.pool,
                Block::Routed(r) => &r.pool,
                _ => continue,
            };
            if !out.iter().any(|q| Arc::ptr_eq(p, q)) {
                out.push(Arc::clone(p));
            }
        }
        out
    }
}

/// Weights are going onto `device`: a card is then the served model's.
fn taking(device: &Device) {
    if !crate::backend::is_flex(device) {
        crate::home::take_card();
    }
}

/// A model that leaves takes its native blocks with it: they are reached
/// through a registry, which would keep them (and the card's copy) for good.
impl Drop for Stored {
    fn drop(&mut self) {
        struct Ids(Vec<ParamId>);
        impl burn::module::ModuleVisitor for Ids {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0.push(param.id);
            }
        }
        // What placement put on a card goes first: the home weights come back.
        let placed = crate::onboard::place::withdraw(&mut self.graph);
        let mut ids = Ids(Vec::new());
        for n in self.graph.nodes.iter().chain(self.graph.mtp.iter().flat_map(|m| &m.nodes)) {
            crate::onboard::rehome::visit(&n.block, &mut ids);
        }
        for pool in self.pools() {
            for l in 0..pool.num_layers() {
                if let Some(w) = pool.whole_weights(l) {
                    w.visit(&mut ids);
                }
                for e in 0..pool.row_len(l) {
                    ids.0.extend(pool.home(l, e).param_ids());
                }
            }
        }
        crate::nn::precision::unregister(&ids.0);
        kquant::unregister(ids.0);
        // Then every weight, before the card's pages are handed back.
        self.graph.decode_session.clear();
        self.graph.nodes.clear();
        self.graph.mtp = None;
        drop(placed);
    }
}

/// The empty model a pack's `header` describes, filled by `fill` and made a
/// graph. One line per architecture: its config, its names, its ingest.
fn skeleton(header: &GgufFile, fill: &mut Fill<'_>, experts: Option<Arc<ExpertPool>>) -> Result<Graph, String> {
    use crate::models::{lfm2, olmoe, qwen2, qwen3, qwen35};
    use crate::onboard::ingest;
    // Lazy parameters: nothing is allocated for one that is filled.
    let host = crate::backend::cpu_device();
    Ok(match header.architecture() {
        Some("qwen2") => {
            let mut m = qwen2::skeleton(header, &host)?;
            m.model = fill.module(m.model, header, &qwen2::gguf_param)?;
            ingest::qwen2(&m)
        }
        Some("qwen3") => {
            let mut m = qwen3::skeleton(header, &host)?;
            m.model = fill.module(m.model, header, &qwen3::gguf_param)?;
            ingest::qwen3(&m)
        }
        Some("lfm2") => {
            let mut m = lfm2::skeleton(header, &host)?;
            m.model = fill.module(m.model, header, &lfm2::gguf_param)?;
            ingest::lfm2(&m)
        }
        Some("olmoe") => {
            let mut m = olmoe::skeleton(header, &host)?;
            m.model = fill.module(m.model, header, &olmoe::gguf_param)?;
            ingest::olmoe(&m.with_pool(experts.ok_or("this pack's experts need a pool")?))
        }
        Some("qwen35") => {
            let mut m = qwen35::skeleton(header, &host)?;
            let trunk = m.config.num_layers;
            m.model = fill.module(m.model, header, &|t| qwen35::gguf_param(t, trunk))?;
            ingest::qwen35(&m)
        }
        other => return Err(format!("no pack loader for architecture {other:?}")),
    })
}

/// The rows the trunk reads for `ids`, `[1, t, hidden]` on `device`: the
/// token table's, restored to the primal basis where it is stored rotated.
/// What image rows are spliced into ([`crate::vision::splice`]).
///
/// # Panics
/// A graph without a token table, or an id past `i32`.
#[must_use]
pub fn token_rows(g: &Graph, ids: &[u32], device: &Device) -> Tensor<3> {
    let mut nodes = g.nodes.iter();
    let table = nodes
        .find_map(|n| if let Block::Embed(e) = &n.block { Some(e) } else { None })
        .expect("a language model has a token table");
    let td = table.weight.val().device();
    let ids: Vec<i32> = ids.iter().map(|&i| i32::try_from(i).expect("token id fits i32")).collect();
    let n = ids.len();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), (&td, crate::backend::int_dtype(&td))).reshape([1, n]);
    let x = kquant::embed(table, ids);
    let x = match nodes.next().map(|n| &n.block) {
        Some(Block::Rotate { rot, inverse: true }) => rot.on(&td).inverse(x),
        _ => x,
    };
    x.to_device(device)
}

/// `t` as the rank its parameter has: `D` is 2 whenever this is called.
fn same_rank<const D: usize>(t: Tensor<2>) -> Option<Tensor<D>> {
    (Box::new(t) as Box<dyn Any>).downcast::<Tensor<D>>().ok().map(|b| *b)
}

/// The level `choose` picks for `entry` when the pack stores it, else its
/// best; `None` for an entry that stores none.
fn stored_level(entry: &TensorEntry, choose: &dyn Fn(&TensorEntry) -> Precision) -> Option<Precision> {
    // A router decides which experts run: it is never rounded.
    let wanted = if entry.name.contains("ffn_gate_inp") { Precision::F32 } else { choose(entry) };
    if entry.precisions.contains_key(&wanted) { Some(wanted) } else { entry.precisions.keys().max().copied() }
}

/// The trunk layer a GGUF tensor name belongs to (`blk.7.x` → 7).
#[must_use]
pub fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// The device and the level of every tensor read now.
type Now<'a> = (&'a Device, &'a dyn Fn(&TensorEntry) -> Precision);

/// A module's parameters read from a pack, by the family's name table.
struct Fill<'a> {
    pack: &'a Pack,
    /// `None`: placement reads the matrices, and has their shapes until then.
    now: Option<Now<'a>>,
    local: Option<&'a dyn Fn(usize) -> Vec<usize>>,
    /// Entries of the partitioned FFNs → `(layer, projection)`.
    partitioned: HashMap<&'a str, (usize, usize)>,
    /// Parameter path → entry.
    table: HashMap<String, &'a TensorEntry>,
    path: Vec<String>,
    entries: HashMap<ParamId, String>,
    done: u64,
    error: Option<String>,
}

impl<'a> Fill<'a> {
    fn new(pack: &'a Pack, now: Option<Now<'a>>, local: Option<&'a dyn Fn(usize) -> Vec<usize>>) -> Result<Self, String> {
        let mut partitioned = HashMap::new();
        if local.is_some() {
            // The down-projection's input transform spans the whole FFN
            // axis; a cluster of it alone would be transformed wrongly.
            if crate::partition::pack_is_hadamard_folded(pack)? {
                return Err("a Hadamard-folded checkpoint cannot be split into FFN clusters".into());
            }
            let part = pack.manifest.ffn_partition.as_ref().ok_or("the pack has no FFN partition")?;
            for (l, names) in part.names.iter().enumerate() {
                partitioned.extend(names.iter().enumerate().map(|(p, n)| (n.as_str(), (l, p))));
            }
        }
        Ok(Self {
            pack,
            now,
            local,
            partitioned,
            table: HashMap::new(),
            path: Vec::new(),
            entries: HashMap::new(),
            done: 0,
            error: None,
        })
    }

    /// Fill `module`: `name` maps a GGUF tensor to its parameter's path
    /// (`weight` for a norm's scale too).
    fn module<M: Module>(&mut self, module: M, header: &GgufFile, name: &dyn Fn(&GgufTensorInfo) -> Option<String>) -> Result<M, String> {
        for t in &header.tensors {
            // Not in the pack: a bank (its members are), a block the import
            // skipped.
            let Some(entry) = self.pack.entry(&t.name) else { continue };
            let path = name(t).ok_or_else(|| format!("unmapped tensor name '{}'", t.name))?;
            self.table.insert(path, entry);
        }
        crate::progress::begin(crate::progress::Phase::Loading, self.table.len() as u64, crate::progress::Unit::Tensors);
        eprintln!("[mummu] load: {} tensors from the pack", self.table.len());
        let module = module.map(self);
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(module),
        }
    }

    /// The map of what was filled, when nothing in the pack was left over.
    fn finish(self) -> Result<HashMap<ParamId, String>, String> {
        let used: HashSet<&str> = self.entries.values().map(String::as_str).collect();
        match self.table.values().find(|e| !used.contains(e.name.as_str())) {
            Some(e) => Err(format!("no parameter takes '{}'", e.name)),
            None => Ok(self.entries),
        }
    }

    fn read<const D: usize>(&self, entry: &TensorEntry, shape: [usize; D]) -> Result<Tensor<D>, String> {
        let host = crate::backend::cpu_device();
        let matrix = D == 2 && !matches!(entry.role, Role::Vector | Role::Conv);
        let Some((device, choose)) = self.now else {
            if matrix {
                if entry.shape != shape {
                    return Err(format!("'{}' is {:?}, the model wants {shape:?}", entry.name, entry.shape));
                }
                return Ok(kquant::blank::<D>(&host).expand(shape));
            }
            return self.values(entry, shape, &host);
        };
        let level = stored_level(entry, choose).ok_or_else(|| format!("'{}' has no stored level", entry.name))?;
        if matrix {
            let slot = self.partitioned.get(entry.name.as_str());
            let t = if let (Some(local), Some(&(l, p))) = (self.local, slot) {
                cluster_slice(self.pack, l, p, &local(l), level, device)?
            } else {
                crate::backend::persistent(device, || self.pack.tensor::<2>(entry, level, device))?
            };
            if slot.is_none() && t.dims().as_slice() != shape.as_slice() {
                return Err(format!("'{}' is {:?}, the model wants {shape:?}", entry.name, t.dims()));
            }
            return same_rank(t).ok_or_else(|| format!("'{}': not a matrix parameter", entry.name));
        }
        self.values(entry, shape, device)
    }

    fn values<const D: usize>(&self, entry: &TensorEntry, shape: [usize; D], device: &Device) -> Result<Tensor<D>, String> {
        let values = self.pack.read_f32(entry)?;
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("'{}' holds {} values, the model wants {shape:?}", entry.name, values.len()));
        }
        let dtype = crate::backend::float_dtype(device);
        Ok(crate::backend::persistent(device, || Tensor::from_data(TensorData::new(values, shape), (device, dtype))))
    }
}

impl ModuleMapper for Fill<'_> {
    fn enter_module(&mut self, name: &str, container: &str) {
        // An enum's variant is not a segment of any checkpoint's path.
        self.path.push(if container.starts_with("Enum:") { String::new() } else { name.to_string() });
    }

    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        // The pool serves the experts; the trunk's are placeholders.
        if self.error.is_some() || self.path.iter().any(|p| p == "experts") {
            return param;
        }
        let mut path = self.path.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join(".");
        if let Some(norm) = path.strip_suffix(".gamma") {
            path = format!("{norm}.weight");
        }
        let Some(&entry) = self.table.get(&path) else {
            self.error = Some(format!("the pack supplies nothing for '{path}'"));
            return param;
        };
        let id = param.id;
        let shape: [usize; D] = param.lazy_shape().dims();
        drop(param);
        match self.read(entry, shape) {
            Ok(t) => {
                self.entries.insert(id, entry.name.clone());
                self.done += 1;
                if self.now.is_some() {
                    crate::progress::advance(self.done, self.pack.bytes_read());
                }
                Param::initialized(id, t)
            }
            Err(e) => {
                self.error = Some(e);
                Param::initialized(id, Tensor::zeros([1; D], &crate::backend::cpu_device()))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The parts of a pack a pool holds
// ---------------------------------------------------------------------------

/// Projection `proj` (gate, up, down) of layer `layer`'s partitioned FFN,
/// restricted to `clusters`: columns of gate and up, rows of down.
fn cluster_slice(pack: &Pack, layer: usize, proj: usize, clusters: &[usize], level: Precision, device: &Device) -> Result<Tensor<2>, String> {
    let part = pack.manifest.ffn_partition.as_ref().ok_or("the pack has no FFN partition")?;
    let spans = part.layers.get(layer).ok_or("layer out of range")?;
    if clusters.is_empty() {
        return Err(format!("layer {layer}: empty cluster set"));
    }
    let ranges = clusters
        .iter()
        .map(|&c| spans.get(c).map(|s| (s.start, s.len)).ok_or_else(|| format!("layer {layer}: cluster {c} out of range")))
        .collect::<Result<Vec<_>, _>>()?;
    let name = &part.names[layer][proj];
    let entry = pack.entry(name).ok_or_else(|| format!("missing {name}"))?;
    let level = stored_level(entry, &|_| level).ok_or_else(|| format!("'{name}' has no stored level"))?;
    if proj == 2 { pack.tensor_rows(entry, level, &ranges, device) } else { pack.tensor_cols(entry, level, &ranges, device) }
}

/// Clusters `clusters` of layer `layer`'s partitioned FFN as one executor's
/// weights, sliced from the stored bytes (nothing is rounded again).
///
/// # Errors
/// A pack without the partition, an unknown layer or cluster, an empty set,
/// or a read that fails.
pub fn clusters(pack: &Pack, layer: usize, clusters: &[usize], level: Precision, device: &Device) -> Result<ExpertWeights, String> {
    let proj = |p| cluster_slice(pack, layer, p, clusters, level, device).map(Param::from_tensor);
    Ok(ExpertWeights { gate: proj(0)?, up: proj(1)?, down: proj(2)? })
}

/// `(layers, experts per layer)` of a pack that stores experts.
#[must_use]
pub fn expert_shape(pack: &Pack) -> Option<(usize, usize)> {
    pack.manifest.tensors.iter().fold(None, |acc, t| match t.role {
        Role::Expert { layer, index, .. } => {
            let (l, e) = acc.unwrap_or((0, 0));
            Some((l.max(layer + 1), e.max(index + 1)))
        }
        _ => acc,
    })
}

/// Bytes a blob takes resident at `p`: its stored bytes when packed, f32
/// when float (what a float backend holds).
fn resident(entry: &TensorEntry, p: Precision) -> u64 {
    match p {
        Precision::Q2 | Precision::Q4 | Precision::Q8 => entry.precisions.get(&p).map_or(0, |b| b.values_len + b.scales_len),
        Precision::F16 | Precision::F32 => entry.shape.iter().product::<usize>() as u64 * 4,
    }
}

/// The pool of a pack's experts, `layers` rows of `per`, all on the host at
/// `level`.
fn expert_rows(x: &Experts, layers: usize, per: usize, level: Precision) -> Result<Arc<ExpertPool>, String> {
    let (host, tier) = (crate::backend::cpu_device(), Tier { device: 0, precision: level });
    let row = |l| (0..per).map(|e| Ok(Arc::new(x.load(l, e, tier, &host)?) as Arc<dyn ExpertExec>)).collect::<Result<Vec<_>, String>>();
    Ok(Arc::new(ExpertPool::new((0..layers).map(row).collect::<Result<_, _>>()?)))
}

/// [`expert_rows`] as shapes alone, until placement reads them.
fn empty_rows(x: &Experts, layers: usize, per: usize) -> Result<Arc<ExpertPool>, String> {
    let host = crate::backend::cpu_device();
    let blank = |l: usize, e: usize| -> Result<Arc<dyn ExpertExec>, String> {
        let at = x.at.get(&(l, e)).ok_or_else(|| format!("the pack has no expert ({l}, {e})"))?;
        let w = |i: usize| {
            let &[inp, out] = x.pack.manifest.tensors[at[i]].shape.as_slice() else { return Err("an expert that is no matrix".to_string()) };
            Ok(Param::from_tensor(kquant::blank::<2>(&host).expand([inp, out])))
        };
        let weights = ExpertWeights { gate: w(0)?, up: w(1)?, down: w(2)? };
        Ok(Arc::new(DeviceExpert::new(weights, host.clone(), Tier { device: 0, precision: Precision::F32 }, 0)))
    };
    let rows = (0..layers).map(|l| (0..per).map(|e| blank(l, e)).collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?;
    Ok(Arc::new(ExpertPool::new(rows)))
}

/// A pack's experts by position, so one can be read without a scan of the
/// manifest for each.
pub struct Experts {
    pack: Pack,
    /// `(layer, index)` → its gate, up and down entries.
    at: HashMap<(usize, usize), [usize; 3]>,
}

impl Experts {
    /// # Errors
    /// An expert with an unknown or missing projection.
    pub fn new(pack: Pack) -> Result<Self, String> {
        let mut seen: HashMap<(usize, usize), [Option<usize>; 3]> = HashMap::new();
        for (i, t) in pack.manifest.tensors.iter().enumerate() {
            if let Role::Expert { layer, index, proj } = &t.role {
                let p = ["gate", "up", "down"].iter().position(|p| p == proj).ok_or_else(|| format!("unknown expert projection '{proj}'"))?;
                seen.entry((*layer, *index)).or_default()[p] = Some(i);
            }
        }
        let at = seen
            .into_iter()
            .map(|(k, v)| match v {
                [Some(g), Some(u), Some(d)] => Ok((k, [g, u, d])),
                _ => Err(format!("the pack is missing projections of expert {k:?}")),
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { pack, at })
    }

    #[must_use]
    pub const fn pack(&self) -> &Pack {
        &self.pack
    }

    /// Expert `(layer, index)` on `device` at `tier`.
    ///
    /// # Errors
    /// An expert the pack does not have, or a read that fails.
    pub fn load(&self, layer: usize, index: usize, tier: Tier, device: &Device) -> Result<DeviceExpert, String> {
        let at = self.at.get(&(layer, index)).ok_or_else(|| format!("the pack has no expert ({layer}, {index})"))?;
        let mut bytes = 0;
        let mut proj = |i: usize| -> Result<Param<Tensor<2>>, String> {
            let entry = &self.pack.manifest.tensors[at[i]];
            let level = stored_level(entry, &|_| tier.precision).ok_or_else(|| format!("'{}' has no stored level", entry.name))?;
            bytes += resident(entry, level);
            Ok(Param::from_tensor(self.pack.tensor::<2>(entry, level, device)?))
        };
        let weights = ExpertWeights { gate: proj(0)?, up: proj(1)?, down: proj(2)? };
        Ok(DeviceExpert::new(weights, device.clone(), tier, bytes))
    }
}

// ---------------------------------------------------------------------------
// The header's view of a model
// ---------------------------------------------------------------------------

/// Trunk layers of a GGUF: its blocks less the prediction heads after them.
///
/// # Errors
/// A header without `<arch>.block_count`.
pub fn trunk_layers(f: &GgufFile) -> Result<usize, String> {
    let blocks = meta(f, "block_count").ok_or("the header has no block_count")?;
    Ok(blocks.saturating_sub(meta(f, "nextn_predict_layers").unwrap_or(0)))
}

fn meta(f: &GgufFile, key: &str) -> Option<usize> {
    let arch = f.architecture()?;
    f.get(&format!("{arch}.{key}")).and_then(GgufValue::as_u64).and_then(|v| usize::try_from(v).ok())
}

/// How a tensor enters a pack, by its name's role and its rank: every GGUF
/// follows the same scheme, so no family has a table of its own.
#[must_use]
pub fn import_action(t: &GgufTensorInfo, trunk: usize) -> Option<ImportAction> {
    use ImportAction as A;
    if t.name == "token_embd.weight" {
        return Some(A::Embedding);
    }
    if let Some(layer) = layer_of(&t.name) {
        if layer >= trunk {
            return Some(A::Skip);
        }
        for proj in ["gate", "up", "down"] {
            if t.name.ends_with(&format!(".ffn_{proj}_exps.weight")) {
                return Some(A::ExpertBank { layer, proj: proj.into() });
            }
        }
        // A depthwise kernel is stored squeezed to two dimensions.
        if t.name.contains("conv1d") || t.name.ends_with(".conv.weight") {
            return Some(A::Conv);
        }
    }
    match t.dims.iter().filter(|&&d| d != 1).count() {
        0 | 1 => Some(A::Vector),
        2 => Some(A::Linear),
        _ => None,
    }
}

/// Whether a GGUF is served from a pack: some matrix worth packing is not
/// in blocks the kernels run as stored (a float or ternary source). A file
/// with expert banks never is: [`crate::onboard::bank`] reads those whatever
/// their format, and [`crate::onboard::place`] decides where they run.
#[must_use]
pub fn wants_pack(f: &GgufFile) -> bool {
    let trunk = || f.tensors.iter().filter(|t| layer_of(&t.name).is_some());
    !trunk().any(|t| t.dims.len() == 3 && t.name.contains("_exps."))
        && trunk().any(|t| {
            let &[inp, out] = t.dims.as_slice() else { return false };
            let dims = [inp, out].map(|d| usize::try_from(d).unwrap_or(usize::MAX));
            kquant::Kind::of(t.dtype).is_none() && crate::quant::QuantPolicy::Q8.eligible(&dims)
        })
}

/// The width of a model's hidden rows, by its header.
#[must_use]
pub fn hidden_width(f: &GgufFile) -> Option<usize> {
    meta(f, "embedding_length")
}

/// A family's GGUF name table as [`Fill`] reads it: the tensor's parameter
/// path, without the store's `model.` prefix.
pub(crate) fn param_path(map: Option<GgufMap>) -> Option<String> {
    match map? {
        GgufMap::Rename(n) | GgufMap::Reshape(n, _) => Some(n.strip_prefix("model.").unwrap_or(&n).to_string()),
        GgufMap::Skip => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::TestGguf;
    use crate::models::CausalLm as _;
    use std::path::PathBuf;

    const H: u64 = 64;
    const VOCAB: u64 = 96;
    /// Wide enough that its matrices are worth packing.
    const FFN: u64 = 1024;

    /// How a toy file stores its matrices.
    #[derive(Clone, Copy, PartialEq)]
    enum Store {
        F32,
        /// `Q8_0`: blocks the host kernels run as stored.
        Blocks,
    }

    /// The tensors of a two-layer toy of `arch`, GGUF dimensions.
    fn tensors(arch: &str) -> Vec<(String, Vec<u64>)> {
        let mut out: Vec<(String, Vec<u64>)> = vec![("token_embd.weight".into(), vec![H, VOCAB])];
        out.push((if arch == "lfm2" { "token_embd_norm.weight" } else { "output_norm.weight" }.into(), vec![H]));
        if arch != "lfm2" {
            out.push(("output.weight".into(), vec![H, VOCAB]));
        }
        for l in 0..2 {
            let mut t = |n: &str, d: &[u64]| out.push((format!("blk.{l}.{n}"), d.to_vec()));
            t("attn_norm.weight", &[H]);
            t(if arch == "qwen35" { "post_attention_norm.weight" } else { "ffn_norm.weight" }, &[H]);
            let gated = if arch == "qwen35" { 2 } else { 1 };
            match (arch, l) {
                ("lfm2", 0) => {
                    t("shortconv.conv.weight", &[3, H]);
                    t("shortconv.in_proj.weight", &[H, 3 * H]);
                    t("shortconv.out_proj.weight", &[H, H]);
                }
                ("qwen35", 0) => {
                    // Two heads of 32: q, k and v of 64 each.
                    t("attn_qkv.weight", &[H, 192]);
                    t("attn_gate.weight", &[H, 64]);
                    t("ssm_beta.weight", &[H, 2]);
                    t("ssm_alpha.weight", &[H, 2]);
                    t("ssm_dt.bias", &[2]);
                    t("ssm_a", &[2]);
                    t("ssm_conv1d.weight", &[4, 192]);
                    t("ssm_norm.weight", &[32]);
                    t("ssm_out.weight", &[64, H]);
                }
                _ => {
                    t("attn_q.weight", &[H, gated * H]);
                    t("attn_k.weight", &[H, 32]);
                    t("attn_v.weight", &[H, 32]);
                    t("attn_output.weight", &[H, H]);
                    if arch == "qwen2" {
                        t("attn_q.bias", &[H]);
                        t("attn_k.bias", &[32]);
                        t("attn_v.bias", &[32]);
                    } else {
                        // OLMoE's norms span the projection, the others a head.
                        let (q, k) = if arch == "olmoe" { (H, 32) } else { (32, 32) };
                        t("attn_q_norm.weight", &[q]);
                        t("attn_k_norm.weight", &[k]);
                    }
                }
            }
            if arch == "olmoe" {
                t("ffn_gate_inp.weight", &[H, 4]);
                t("ffn_gate_exps.weight", &[H, FFN, 4]);
                t("ffn_up_exps.weight", &[H, FFN, 4]);
                t("ffn_down_exps.weight", &[FFN, H, 4]);
            } else {
                t("ffn_gate.weight", &[H, FFN]);
                t("ffn_up.weight", &[H, FFN]);
                t("ffn_down.weight", &[FFN, H]);
            }
        }
        out
    }

    /// A random-weight toy of `arch` as a GGUF in a directory of its own.
    fn toy(arch: &str, store: Store) -> PathBuf {
        let k = |s: &str| format!("{arch}.{s}");
        let mut g = TestGguf::new()
            .kv_str("general.architecture", arch)
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .kv_u32(&k("block_count"), 2)
            .kv_u32(&k("embedding_length"), H as u32)
            .kv_u32(&k("feed_forward_length"), FFN as u32)
            .kv_u32(&k("attention.head_count"), 2)
            .kv_u32(&k("context_length"), 512)
            .kv_f32(&k("attention.layer_norm_rms_epsilon"), 1e-6)
            .kv_f32(&k("rope.freq_base"), 1e4);
        g = if arch == "lfm2" { g.kv_i32_array(&k("attention.head_count_kv"), &[0, 1]) } else { g.kv_u32(&k("attention.head_count_kv"), 1) };
        if arch == "olmoe" {
            g = g.kv_u32(&k("expert_count"), 4).kv_u32(&k("expert_used_count"), 2);
        }
        if arch == "lfm2" {
            g = g.kv_u32(&k("shortconv.l_cache"), 3).kv_u32(&k("vocab_size"), VOCAB as u32);
        }
        if arch == "qwen35" {
            for (key, v) in [
                ("attention.key_length", 32),
                ("attention.value_length", 32),
                ("rope.dimension_count", 16),
                ("full_attention_interval", 2),
                ("ssm.conv_kernel", 4),
                ("ssm.inner_size", 64),
                ("ssm.state_size", 32),
                ("ssm.group_count", 2),
                ("ssm.time_step_rank", 2),
            ] {
                g = g.kv_u32(&k(key), v);
            }
        }
        let mut payload: Vec<u8> = Vec::new();
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        for (name, dims) in tensors(arch) {
            payload.resize(payload.len().next_multiple_of(32), 0);
            let n: u64 = dims.iter().product();
            let blocks = store == Store::Blocks && dims.len() == 2 && dims[0] % 32 == 0 && dims[1] % 32 == 0;
            g = g.tensor(&name, &dims, if blocks { 8 } else { 0 }, payload.len() as u64);
            if blocks {
                for _ in 0..n / 32 {
                    payload.extend_from_slice(&half::f16::from_f32(0.004).to_bits().to_le_bytes());
                    payload.extend((0..32).map(|_| (next() * 127.0) as i8 as u8));
                }
            } else {
                for _ in 0..n {
                    // Vectors near one: a norm's scale.
                    let v = if dims.len() == 1 { 1.0 + 0.1 * next() } else { 0.2 * next() };
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("mummu-disk-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("toy.gguf");
        std::fs::write(&path, g.build_with_payload(&payload)).unwrap();
        path
    }

    fn logits(g: &Graph) -> Vec<f32> {
        let d = crate::backend::cpu_device();
        let mut c = g.new_cache();
        let first = g.forward(&[5, 17, 40, 3], 0, &mut c, &d);
        let next = g.forward(&[9], 4, &mut c, &d);
        [first, next].into_iter().flat_map(|t| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()).collect()
    }

    fn apart(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    fn import(path: &Path) -> PathBuf {
        let f = GgufFile::open(path).unwrap();
        let trunk = trunk_layers(&f).unwrap();
        let dir = path.parent().unwrap().join("pack");
        crate::pack::import_gguf(path, &dir, &Precision::ALL, &|t| import_action(t, trunk), |_, _, _| {}).expect("import");
        dir
    }

    fn open(dir: &Path, choose: &dyn Fn(&TensorEntry) -> Precision) -> Stored {
        Stored::read_pack(dir, &crate::backend::cpu_device(), choose, Remote::None).expect("pack reads")
    }

    const ARCHS: [&str; 4] = ["qwen2", "lfm2", "olmoe", "qwen35"];

    /// Every architecture's pack is its GGUF: the one loader fills each
    /// parameter with its own tensor.
    #[test]
    fn a_pack_opens_as_the_model_its_gguf_holds() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for arch in ARCHS {
            let path = toy(arch, Store::F32);
            assert_eq!(wants_pack(&GgufFile::open(&path).unwrap()), arch != "olmoe", "{arch}: float matrices, unless there are expert banks");
            let want = logits(&Stored::open_gguf(&path, &crate::backend::cpu_device()).unwrap().graph);
            let got = open(&import(&path), &|_| Precision::F32);
            let d = apart(&want, &logits(&got.graph));
            assert!(d < 1e-3, "{arch}: {d}");
        }
    }

    /// A served pack is its GGUF: the same graph, given the same parts of a
    /// card by the same plan, and with its exact level the same answers. A
    /// lower level is read from the pack, not made from the one before it,
    /// and going back restores every bit.
    #[test]
    fn a_pack_is_placed_as_its_gguf_is() {
        use crate::onboard::place;
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        for arch in ARCHS {
            let path = toy(arch, Store::F32);
            let dir = import(&path);
            let id = format!("disk-pack-{arch}-{}", std::process::id());
            let gguf = Stored::open_gguf(&path, &host).unwrap();
            let mut pack = Stored::open_pack(&dir, &id, &host).unwrap();
            assert_eq!(pack.graph.describe(), gguf.graph.describe(), "{arch}: one graph");
            place::set_level(&mut pack.graph, 0);
            let exact = logits(&pack.graph);
            let d = apart(&logits(&gguf.graph), &exact);
            assert!(d < 1e-3, "{arch}: {d}");
            assert_eq!(place::levels(&pack.graph).map(|l| l.0), Some(3), "{arch}: exact, Q8 and Q4 to race");
            for (level, p) in [(1, Precision::Q8), (2, Precision::Q4)] {
                // The level itself: which one a part gets there is timed.
                place::set_level(&mut pack.graph, level);
                place::read_all_at(&mut pack.graph, level as u16);
                let want = logits(&open(&dir, &|_| p).graph);
                assert_eq!(logits(&pack.graph), want, "{arch}: at {p:?}");
                assert!(apart(&want, &exact) > 0.0, "{arch}: another level");
            }
            place::set_level(&mut pack.graph, 0);
            assert_eq!(logits(&pack.graph), exact, "{arch}: and back");
        }
    }

    /// [`a_pack_is_placed_as_its_gguf_is`] on a card: all of it, part of it,
    /// none of it, and all of it again.
    #[test]
    #[ignore = "needs a card no other test is filling: --ignored --test-threads 1 gpu_"]
    fn gpu_a_pack_and_its_gguf_share_a_card_alike() {
        use crate::onboard::place;
        if !crate::backend::inventory().has_gpu() || crate::vram::memory().is_none() {
            return;
        }
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (host, card) = (crate::backend::cpu_device(), crate::backend::gpu_device());
        let run = |g: &Graph| -> Vec<f32> {
            let mut c = g.new_cache();
            let first = g.forward(&[5, 17, 40, 3], 0, &mut c, &card);
            let next = g.forward(&[9], 4, &mut c, &card);
            [first, next].into_iter().flat_map(|t| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()).collect()
        };
        for arch in ARCHS {
            let path = toy(arch, Store::F32);
            let dir = import(&path);
            let id = |kind: &str| format!("disk-card-{kind}-{arch}-{}", std::process::id());
            let mut gguf = Stored::open_gguf(&path, &host).unwrap();
            let want = logits(&gguf.graph);
            place::place(&mut gguf.graph, &id("gguf"), &card).unwrap();
            let mut pack = Stored::open_pack(&dir, &id("pack"), &card).unwrap();
            place::set_level(&mut pack.graph, 0);
            let near = |g: &Graph, what: &str| {
                let d = apart(&run(g), &want);
                assert!(d < 1e-2, "{arch}, {what}: {d}");
            };
            let all = place::held(&gguf.graph).unwrap();
            assert!(all > 0, "{arch}");
            assert_eq!(place::held(&pack.graph), Some(all), "{arch}: all of it");
            for part in 1..8 {
                let room = all * part / 8;
                assert_eq!(place::plan_by_size(&pack.graph, room), place::plan_by_size(&gguf.graph, room), "{arch}: {room} of {all} bytes");
            }
            for (name, m) in [("gguf", &mut gguf), ("pack", &mut pack)] {
                near(&m.graph, name);
                for most in [all / 2, 0] {
                    place::limit(&mut m.graph, most);
                    place::idle(&mut m.graph);
                    assert!(place::held(&m.graph).unwrap() <= most, "{arch} {name}");
                    near(&m.graph, &format!("{name} in {most} bytes"));
                }
                place::limit(&mut m.graph, u64::MAX);
                place::idle(&mut m.graph);
                near(&m.graph, &format!("{name} back"));
                assert!(place::held(&m.graph).unwrap() > 0, "{arch} {name}: the card was given back to it");
            }
        }
    }

    /// A file's own blocks leave with the model.
    #[test]
    fn native_blocks_leave_with_their_model() {
        let host = crate::backend::cpu_device();
        for arch in ["qwen2", "lfm2", "qwen35"] {
            let path = toy(arch, Store::Blocks);
            assert!(!wants_pack(&GgufFile::open(&path).unwrap()), "{arch}: blocks run as stored");
            let m = Stored::open_gguf(&path, &host).unwrap();
            let id = m.graph.nodes.iter().find_map(|n| if let Block::Attn { attn, .. } = &n.block { Some(attn.o_proj.weight.id) } else { None }).unwrap();
            assert!(kquant::site(&id).is_some(), "{arch}: native");
            drop(m);
            assert!(kquant::site(&id).is_none(), "{arch}: its blocks stayed behind");
        }
    }

    fn answer(m: &Stored, prompt: &[u32], placed: &[crate::vision::Placed], reuse: Option<&crate::reuse::Store>) -> Vec<u32> {
        let host = crate::backend::cpu_device();
        let greedy = SamplerOptions::greedy();
        let on_token = |_| std::ops::ControlFlow::Continue(());
        pollster::block_on(m.generate(prompt, placed, 8, &greedy, &host, reuse, on_token, None)).expect("answers").ids
    }

    /// Rows placed over a prompt's tokens are what the trunk reads there:
    /// the tokens' own rows change nothing, other rows are another prompt.
    #[test]
    fn image_rows_stand_in_for_their_tokens_on_any_graph() {
        let host = crate::backend::cpu_device();
        let prompt = [5u32, 17, 40, 3, 22, 9];
        for arch in ARCHS {
            let m = Stored::open_gguf(&toy(arch, Store::F32), &host).unwrap();
            let rows = |ids: &[u32]| vec![crate::vision::Placed { at: 2, rows: token_rows(&m.graph, ids, &host).reshape([2, H as usize]) }];
            assert_eq!(answer(&m, &prompt, &rows(&[40, 3]), None), answer(&m, &prompt, &[], None), "{arch}");
            let other = answer(&m, &[5, 17, 61, 80, 22, 9], &[], None);
            assert_eq!(answer(&m, &prompt, &rows(&[61, 80]), None), other, "{arch}");
        }
    }

    /// Requests one after another, from any thread, each get what a fresh
    /// model answers, whatever the one before left behind.
    #[test]
    fn different_requests_in_a_row_answer_as_a_fresh_model() {
        let host = crate::backend::cpu_device();
        let prompts: [&[u32]; 6] = [&[5, 17, 40], &[9, 3, 22, 61, 7], &[5, 17, 40, 8, 80], &[33], &[5, 17, 40, 8, 80, 2, 4], &[9, 3, 22, 61, 7]];
        for arch in ARCHS {
            let path = toy(arch, Store::Blocks);
            let load = || Stored::open_gguf(&path, &host).unwrap();
            let m = load();
            let store = crate::reuse::Store::new(&host);
            for (i, p) in prompts.iter().enumerate() {
                let got = std::thread::scope(|s| s.spawn(|| answer(&m, p, &[], Some(&store))).join().unwrap());
                assert_eq!(got, answer(&load(), p, &[], None), "{arch}: request {i}");
            }
        }
    }

    /// Whatever the model, serving it queues the full tune once, and the
    /// next load has it applied to the graph it decodes with.
    #[test]
    fn a_served_graph_is_tuned_whatever_the_model() {
        let host = crate::backend::cpu_device();
        crate::persist::set_dir(std::env::temp_dir().join(format!("mummu-disk-tune-{}", std::process::id())));
        let prompt = vec![3u32, 14, 15, 9, 26, 5];
        for arch in ARCHS {
            let path = toy(arch, Store::F32);
            let id = format!("disk-toy-{arch}-{}", std::process::id());
            let load = || Stored::open_gguf(&path, &host).unwrap();
            let mut m = load();
            let mut queued = false;
            crate::auto::tune_served(&mut m.graph, &id, prompt.clone(), &host, || queued = true).unwrap();
            assert!(queued && m.graph.pool.read().unwrap().is_none(), "{arch}: queued, and exact meanwhile");
            crate::auto::tune_graph(&mut m.graph, &id, prompt.clone(), &host).unwrap();
            let mut next = load();
            crate::auto::tune_served(&mut next.graph, &id, prompt.clone(), &host, || panic!("{arch}: already tuned")).unwrap();
            assert!(next.graph.pool.read().unwrap().is_some(), "{arch}: applied to the served graph");
        }
    }
}
