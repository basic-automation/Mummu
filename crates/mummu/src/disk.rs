//! A graph and where its weights came from: one loader for every model a
//! server keeps, and the one way to move part of a resident model.
//!
//! [`Stored`] is an onboarded [`Graph`] plus, for weights read from a
//! `.mummu` pack, which pack entry each parameter is. That is all a move
//! needs: [`Stored::relocate`] re-reads a layer's packed weights at the
//! precision asked for, re-registers the file's own blocks of a native one
//! ([`crate::nn::kquant`]), and copies what is plain float. No model has a
//! mover of its own.
//!
//! Three sources, one result:
//! - [`Stored::open_gguf`]: the file's own blocks ([`crate::onboard`]);
//! - [`Stored::open_pack`]: a pack, every tensor at the level and on the
//!   device a [`Layout`] names, its experts (or part of its dense FFNs) in a
//!   pool the caller placed;
//! - [`Stored::open_dir`]: a safetensors checkpoint.
//!
//! What a planner needs before anything is loaded is in [`Facts`], read off
//! the header's tensor inventory.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::gguf::{GgufFile, GgufTensorInfo, GgufValue};
use crate::gguf::GgufMap;
use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights, kquant};
use crate::onboard::{Block, Graph, Head};
use crate::pack::{ImportAction, Pack, Precision, Role, TensorEntry};
use crate::tier::{ExpertCost, Tier};

/// Where a pack's tensors go, and at what level.
pub struct Layout<'a> {
    /// The device of trunk layer `l`.
    pub layer: Box<dyn Fn(usize) -> Device + 'a>,
    /// The token table's. A gather, read once a token; the head too when the
    /// checkpoint ties them.
    pub embed: Device,
    /// The final norm's and the head's.
    pub head: Device,
    /// Each tensor's level; one the pack lacks falls back to its best.
    pub choose: &'a dyn Fn(&TensorEntry) -> Precision,
}

impl<'a> Layout<'a> {
    /// All of it on `device`.
    #[must_use]
    pub fn on(device: &Device, choose: &'a dyn Fn(&TensorEntry) -> Precision) -> Self {
        let d = device.clone();
        Self { layer: Box::new(move |_| d.clone()), embed: device.clone(), head: device.clone(), choose }
    }
}

/// What of a pack's FFNs does not live in the trunk.
#[derive(Default)]
pub enum Remote<'a> {
    /// Nothing: every FFN is whole in its layer.
    #[default]
    None,
    /// The pack's experts, already placed: `[layer][expert]`.
    Experts(Arc<ExpertPool>),
    /// Of a partitioned dense FFN, layer `l` keeps the clusters `local(l)`
    /// and `far[l]` runs the others.
    Clusters { local: &'a dyn Fn(usize) -> Vec<usize>, far: Vec<Vec<Arc<dyn ExpertExec>>> },
}

/// A resident model: its graph, and where its weights can be read again.
pub struct Stored {
    pub graph: Graph,
    pack: Option<PathBuf>,
    /// Parameter → pack entry, for the weights a pack supplied.
    entries: HashMap<ParamId, String>,
}

/// `graph`, all of it on `device`.
fn whole(graph: Graph, device: &Device) -> Stored {
    let mut m = Stored { graph, pack: None, entries: HashMap::new() };
    // Said on every node: one left to follow the run's device would look for
    // its weights there once other layers have moved.
    set_devices(&mut m.graph, &Layout::on(device, &|_| Precision::F32));
    m
}

impl Stored {
    /// A GGUF, on `device`, in the file's own blocks where they run.
    ///
    /// # Errors
    /// As [`crate::onboard::onboard_gguf`].
    pub fn open_gguf(path: &Path, device: &Device) -> Result<Self, String> {
        taking(device);
        Ok(whole(crate::onboard::onboard_gguf(path, device, crate::onboard::Options::default())?.graph, device))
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
        Ok(whole(graph, device))
    }

    /// A `.mummu` pack laid out as `layout` says.
    ///
    /// # Errors
    /// A pack that does not open or read, an architecture without a
    /// skeleton, a parameter the pack does not supply, or an entry no
    /// parameter takes.
    pub fn open_pack(dir: &Path, layout: &Layout<'_>, remote: Remote<'_>) -> Result<Self, String> {
        let pack = Pack::open(dir)?;
        let header = pack.header()?;
        let local = match &remote {
            Remote::Clusters { local, .. } => Some(*local),
            _ => None,
        };
        let experts = match &remote {
            Remote::Experts(pool) => Some(Arc::clone(pool)),
            _ => None,
        };
        let mut fill = Fill::new(&pack, layout, local)?;
        let mut graph = skeleton(&header, &mut fill, experts)?;
        let entries = fill.finish()?;
        if let Remote::Clusters { far, .. } = remote {
            crate::onboard::moe::attach_far(&mut graph, &far);
        }
        set_devices(&mut graph, layout);
        Ok(Self { graph, pack: Some(dir.to_path_buf()), entries })
    }

    /// The pack the weights came from, if one did.
    #[must_use]
    pub fn pack_dir(&self) -> Option<&Path> {
        self.pack.as_deref()
    }

    /// Trunk layers.
    #[must_use]
    pub fn layers(&self) -> usize {
        layer_nodes(&self.graph).len()
    }

    /// The device layer `l` runs on; `None` past the trunk.
    #[must_use]
    pub fn layer_device(&self, l: usize) -> Option<Device> {
        self.graph.nodes[layer_nodes(&self.graph).get(l)?.start].device.clone()
    }

    /// Move layer `l` to `device`, its packed weights re-read at the levels
    /// `choose` names; returns the bytes read off the pack.
    ///
    /// Each tensor lands before its old copy is released, so the peak is one
    /// tensor over the two layers' own bytes. Tensors are re-read rather
    /// than converted because the two homes keep different levels, and a
    /// requantized copy compounds two roundings where the pack's blob has
    /// one (0.0997 against 0.1090 on the ladder probe).
    ///
    /// `&mut` says no generation is in flight; a decode state kept from an
    /// earlier one is the caller's to drop ([`crate::reuse::Store::forget`]).
    /// The captured step is dropped here: it recorded the old buffers.
    ///
    /// # Errors
    /// A layer past the trunk, a pack read that fails, or a packed weight
    /// with no source to read again. The layer is then partly moved: reload.
    pub fn relocate(&mut self, l: usize, device: &Device, choose: &dyn Fn(&TensorEntry) -> Precision) -> Result<u64, String> {
        taking(device);
        let nodes = layer_nodes(&self.graph).get(l).cloned().ok_or_else(|| format!("layer {l} is past the trunk"))?;
        let pack = self.pack.as_deref().map(Pack::open).transpose()?;
        self.graph.decode_session = crate::capture::SessionSlot::default();
        let mut mv = Move { pack: pack.as_ref(), entries: &self.entries, device, choose, error: None };
        // The layer's folded projections, for an FFN whose weights carry them.
        let folds = self.graph.nodes[nodes.clone()].iter().find_map(|n| match &n.block {
            Block::Attn { had, .. } | Block::Delta { had, .. } => had.as_ref().map(|h| h.on(device)),
            _ => None,
        });
        for n in &mut self.graph.nodes[nodes] {
            map_block(&mut n.block, &mut mv);
            let row = match &n.block {
                Block::Ffn(p) => Some((Arc::clone(&p.pool), p.layer)),
                Block::Routed(r) => Some((Arc::clone(&r.pool), r.layer)),
                _ => None,
            };
            if let Some((pool, row)) = row
                && let Some(whole) = pool.whole_weights(row)
            {
                crate::onboard::moe::replace_whole(&pool, row, whole.map(&mut mv), folds.clone());
            }
            n.device = Some(device.clone());
        }
        if let Some(e) = mv.error {
            return Err(format!("moving layer {l}: {e}"));
        }
        Ok(pack.map_or(0, |p| p.bytes_read()))
    }

    /// Move what follows the last layer (the final norm and an untied head)
    /// to `device`; as [`Self::relocate`].
    ///
    /// # Errors
    /// As [`Self::relocate`].
    pub fn relocate_head(&mut self, device: &Device, choose: &dyn Fn(&TensorEntry) -> Precision) -> Result<(), String> {
        let tail = layer_nodes(&self.graph).last().map_or(0, |r| r.end);
        let pack = self.pack.as_deref().map(Pack::open).transpose()?;
        self.graph.decode_session = crate::capture::SessionSlot::default();
        let mut mv = Move { pack: pack.as_ref(), entries: &self.entries, device, choose, error: None };
        for n in &mut self.graph.nodes[tail..] {
            map_block(&mut n.block, &mut mv);
            n.device = Some(device.clone());
        }
        mv.error.map_or(Ok(()), |e| Err(format!("moving the head: {e}")))
    }

    /// Build what the host kernels keep beside each packed projection (its
    /// VNNI twin, a bounded head's row norms) now rather than on the first
    /// token; returns how many projections had one to build.
    pub fn warm_host(&mut self) -> usize {
        if !crate::flex::registry::enabled() {
            return 0;
        }
        let mut warm = Warm { built: 0 };
        for n in &mut self.graph.nodes {
            if let Block::Head(Head::Linear(h)) = &n.block
                && crate::flex::head::enabled()
            {
                let w = h.weight.val();
                if warm.packed(&w) {
                    let _ = crate::nn::try_q4s_head(&Tensor::<2>::zeros([1, w.dims()[0]], &w.device()), &w);
                }
            }
            map_block(&mut n.block, &mut warm);
            if let Block::Ffn(p) = &n.block
                && let Some(w) = p.pool.whole_weights(p.layer)
            {
                let _ = w.map(&mut warm);
            }
        }
        warm.built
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
                Block::Moe { pool: Some((p, _)), .. } => p,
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
        let mut ids = Ids(Vec::new());
        for n in self.graph.nodes.iter().chain(self.graph.mtp.iter().flat_map(|m| &m.nodes)) {
            visit_block(&n.block, &mut ids);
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
        kquant::unregister(ids.0);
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

/// The nodes of each trunk layer: up to and including the one tagged as the
/// layer's output.
fn layer_nodes(g: &Graph) -> Vec<Range<usize>> {
    let mut start = g
        .nodes
        .iter()
        .position(|n| !matches!(n.block, Block::Embed(_) | Block::PosEmbed { .. } | Block::Rotate { .. } | Block::HcExpand { .. }))
        .unwrap_or(0);
    let mut out = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if n.tag.as_ref().is_some_and(|t| t.name.starts_with("l_out-") || t.name.starts_with("l_last-")) {
            out.push(start..i + 1);
            start = i + 1;
        }
    }
    out
}

fn set_devices(g: &mut Graph, layout: &Layout<'_>) {
    let layers = layer_nodes(g);
    for (l, nodes) in layers.iter().enumerate() {
        let d = (layout.layer)(l);
        for n in &mut g.nodes[nodes.clone()] {
            n.device = Some(d.clone());
        }
    }
    let tail = layers.last().map_or(0, |r| r.end);
    for n in &mut g.nodes[tail..] {
        n.device = Some(layout.head.clone());
    }
}

/// Run `m` over every weight a block holds itself (a pool's are the pool's).
fn map_block<M: ModuleMapper>(b: &mut Block, m: &mut M) {
    fn on<T: Module, M: ModuleMapper>(t: &mut T, m: &mut M) {
        *t = t.clone().map(m);
    }
    match b {
        Block::RmsNorm(x) => on(x, m),
        Block::LayerNorm(x) => on(x, m),
        Block::Linear(x) | Block::Head(Head::Linear(x)) => on(x, m),
        Block::Attn { attn, .. } => on(attn, m),
        Block::Delta { net, .. } => on(net, m),
        Block::ShortConv { conv, .. } => on(conv, m),
        Block::Moe { ffn, .. } => on(ffn, m),
        Block::Routed(r) => {
            on(&mut r.router, m);
            on(&mut r.shared_gate, m);
        }
        _ => {}
    }
}

fn visit_block<V: burn::module::ModuleVisitor>(b: &Block, v: &mut V) {
    match b {
        Block::Embed(x) => x.visit(v),
        Block::Linear(x) | Block::Head(Head::Linear(x)) => x.visit(v),
        Block::Attn { attn, .. } => attn.visit(v),
        Block::Delta { net, .. } => net.visit(v),
        Block::ShortConv { conv, .. } => conv.visit(v),
        Block::Moe { ffn, .. } => ffn.visit(v),
        Block::Routed(r) => r.router.visit(v),
        _ => {}
    }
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

/// A module's parameters read from a pack, by the family's name table.
struct Fill<'a> {
    pack: &'a Pack,
    layout: &'a Layout<'a>,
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
    fn new(pack: &'a Pack, layout: &'a Layout<'a>, local: Option<&'a dyn Fn(usize) -> Vec<usize>>) -> Result<Self, String> {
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
            layout,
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
        let device = match (&entry.role, layer_of(&entry.name)) {
            (Role::Embedding, _) => self.layout.embed.clone(),
            (_, Some(l)) => (self.layout.layer)(l),
            _ => self.layout.head.clone(),
        };
        taking(&device);
        let level = stored_level(entry, self.layout.choose).ok_or_else(|| format!("'{}' has no stored level", entry.name))?;
        if D == 2 && !matches!(entry.role, Role::Vector | Role::Conv) {
            let slot = self.partitioned.get(entry.name.as_str());
            let t = if let (Some(local), Some(&(l, p))) = (self.local, slot) {
                cluster_slice(self.pack, l, p, &local(l), level, &device)?
            } else {
                crate::backend::persistent(&device, || self.pack.tensor::<2>(entry, level, &device))?
            };
            if slot.is_none() && t.dims().as_slice() != shape.as_slice() {
                return Err(format!("'{}' is {:?}, the model wants {shape:?}", entry.name, t.dims()));
            }
            return same_rank(t).ok_or_else(|| format!("'{}': not a matrix parameter", entry.name));
        }
        let values = self.pack.read_f32(entry)?;
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("'{}' holds {} values, the model wants {shape:?}", entry.name, values.len()));
        }
        let dtype = crate::backend::float_dtype(&device);
        Ok(crate::backend::persistent(&device, || Tensor::from_data(TensorData::new(values, shape), (&device, dtype))))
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
                crate::progress::advance(self.done, self.pack.bytes_read());
                Param::initialized(id, t)
            }
            Err(e) => {
                self.error = Some(e);
                Param::initialized(id, Tensor::zeros([1; D], &crate::backend::cpu_device()))
            }
        }
    }
}

/// A layer on its way to another device.
struct Move<'a> {
    pack: Option<&'a Pack>,
    entries: &'a HashMap<ParamId, String>,
    device: &'a Device,
    choose: &'a dyn Fn(&TensorEntry) -> Precision,
    error: Option<String>,
}

impl Move<'_> {
    /// A matrix parameter's value on the device, when it is not plain float
    /// there already: the file's blocks, or its pack entry at a new level.
    fn matrix(&self, param: &Param<Tensor<2>>) -> Result<Option<Tensor<2>>, String> {
        if let Some(site) = kquant::site(&param.id) {
            return Ok(Some(site.registered_on(param.id, self.device)));
        }
        if let (Some(pack), Some(name)) = (self.pack, self.entries.get(&param.id)) {
            let entry = pack.entry(name).ok_or_else(|| format!("the pack lost '{name}'"))?;
            let level = stored_level(entry, self.choose).ok_or_else(|| format!("'{name}' has no stored level"))?;
            return crate::backend::persistent(self.device, || pack.tensor::<2>(entry, level, self.device)).map(Some);
        }
        if matches!(param.val().dtype(), DType::QFloat(_)) {
            // A packed tensor's layout is its device's own.
            return Err(format!("a packed weight ({:?}) has no source to read again", param.val().dims()));
        }
        Ok(None)
    }
}

impl ModuleMapper for Move<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if self.error.is_some() {
            return param;
        }
        let id = param.id;
        if let Some(m) = (&param as &dyn Any).downcast_ref::<Param<Tensor<2>>>() {
            match self.matrix(m) {
                Ok(Some(t)) => return Param::initialized(id, same_rank(t).expect("a matrix")),
                Ok(None) => {}
                Err(e) => {
                    self.error = Some(e);
                    return param;
                }
            }
        }
        let t = param.val();
        if t.device() == *self.device {
            return param;
        }
        let dtype = crate::backend::float_dtype(self.device);
        Param::initialized(id, crate::backend::persistent(self.device, || t.to_device(self.device).cast(dtype)))
    }
}

/// Counts the packed host projections it warms; changes nothing.
struct Warm {
    built: usize,
}

impl Warm {
    /// Is `w` a packed host projection with a twin to build?
    fn packed(&self, w: &Tensor<2>) -> bool {
        matches!(w.dtype(), DType::QFloat(_)) && crate::backend::is_flex(&w.device()) && w.dims()[0].is_multiple_of(32)
    }
}

impl ModuleMapper for Warm {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if let Some(p) = (&param as &dyn Any).downcast_ref::<Param<Tensor<2>>>() {
            let w = p.val();
            // One zero GEMV: the flex path builds and registers the twin.
            if self.packed(&w) && crate::nn::try_q4s_gemv(&Tensor::<2>::zeros([1, w.dims()[0]], &w.device()), &w).is_some() {
                self.built += 1;
            }
        }
        param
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

/// Resident bytes of every expert per stored level, `layer * per_layer +
/// index`; empty for a pack without experts.
#[must_use]
pub fn expert_costs(pack: &Pack) -> Vec<ExpertCost> {
    let Some((layers, per)) = expert_shape(pack) else { return Vec::new() };
    let mut costs = vec![ExpertCost::default(); layers * per];
    for entry in &pack.manifest.tensors {
        if let Role::Expert { layer, index, .. } = entry.role {
            for &p in entry.precisions.keys() {
                *costs[layer * per + index].bytes.entry(p).or_insert(0) += resident(entry, p);
            }
        }
    }
    costs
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

/// Whether a GGUF should be served from a pack: some matrix worth packing is
/// not in blocks the kernels run as stored (a float or ternary source), or
/// it has expert banks to place one by one.
#[must_use]
pub fn wants_pack(f: &GgufFile) -> bool {
    f.tensors.iter().filter(|t| layer_of(&t.name).is_some()).any(|t| match t.dims.as_slice() {
        [_, _, _] => t.name.contains("_exps."),
        &[inp, out] => {
            let dims = [inp, out].map(|d| usize::try_from(d).unwrap_or(usize::MAX));
            kquant::Kind::of(t.dtype).is_none() && crate::quant::QuantPolicy::Q8.eligible(&dims)
        }
        _ => false,
    })
}

/// What one layer keeps for a sequence, in elements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerState {
    /// Attention keys and values, per token of context.
    pub per_token: u64,
    /// Conv windows and recurrent state, whatever the context.
    pub fixed: u64,
}

/// The sizes a placement prices a model by.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Facts {
    pub hidden: usize,
    pub heads: usize,
    /// The widest FFN.
    pub ffn: usize,
    /// Elements of the largest projection of any layer.
    pub widest: u64,
    pub layers: Vec<LayerState>,
}

impl Facts {
    /// From a GGUF header's metadata and tensor shapes.
    ///
    /// # Errors
    /// A header without the block count, width or head count.
    pub fn of(f: &GgufFile) -> Result<Self, String> {
        let mut out = Self {
            hidden: meta(f, "embedding_length").ok_or("the header has no embedding_length")?,
            heads: meta(f, "attention.head_count").ok_or("the header has no attention.head_count")?,
            layers: vec![LayerState::default(); trunk_layers(f)?],
            ..Self::default()
        };
        // Recurrent state: `heads · width²`, its two factors on two tensors.
        let mut delta: Vec<(u64, u64)> = vec![(0, 0); out.layers.len()];
        for t in &f.tensors {
            let Some(l) = layer_of(&t.name).filter(|&l| l < out.layers.len()) else { continue };
            let field = t.name.splitn(3, '.').nth(2).unwrap_or("");
            let dim = |i: usize| t.dims.get(i).copied().unwrap_or(1);
            match field {
                "attn_k.weight" | "attn_v.weight" => out.layers[l].per_token += dim(1),
                "ssm_conv1d.weight" | "shortconv.conv.weight" => {
                    out.layers[l].fixed += dim(0).saturating_sub(1) * t.dims[1..].iter().product::<u64>();
                }
                "ssm_a" => delta[l].0 = dim(0),
                "ssm_norm.weight" => delta[l].1 = dim(0),
                _ => {}
            }
            if t.dims.len() >= 2 && field.ends_with(".weight") && !field.contains("conv") {
                out.widest = out.widest.max(dim(0) * dim(1));
                if field.starts_with("ffn_up") || field.starts_with("ffn_gate.") {
                    out.ffn = out.ffn.max(usize::try_from(dim(1)).unwrap_or(usize::MAX));
                }
            }
        }
        for (s, (heads, width)) in out.layers.iter_mut().zip(delta) {
            s.fixed += heads * width * width;
        }
        Ok(out)
    }
}

/// A GGUF's tensors as a pack would list them, each at the one level the
/// file holds: what lets one planner place either.
#[must_use]
pub fn inventory(f: &GgufFile) -> Vec<TensorEntry> {
    f.tensors
        .iter()
        .map(|t| {
            let dims: Vec<usize> = t.dims.iter().map(|&d| usize::try_from(d).unwrap_or(usize::MAX)).collect();
            let linear = t.dims.len() == 2 && t.name != "token_embd.weight" && kquant::Kind::of(t.dtype).is_some();
            let role = match t.dims.len() {
                _ if t.name == "token_embd.weight" => Role::Embedding,
                2 if linear => Role::Linear,
                _ => Role::Vector,
            };
            let level = if linear { Precision::Q4 } else { Precision::F32 };
            let blob = crate::pack::Blob { values_offset: 0, values_len: if linear { t.byte_len() } else { t.element_count() * 4 }, scales_offset: 0, scales_len: 0 };
            // A linear is listed `[in, out]`, as the pack stores it.
            let shape = if role == Role::Linear { dims } else { dims.into_iter().rev().collect() };
            TensorEntry { name: t.name.clone(), role, shape, precisions: BTreeMap::from([(level, blob)]) }
        })
        .collect()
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
        let host = crate::backend::cpu_device();
        let pack = Pack::open(dir).unwrap();
        let remote = match expert_shape(&pack) {
            None => Remote::None,
            Some((layers, per)) => {
                let x = Experts::new(pack).unwrap();
                let tier = Tier { device: 0, precision: Precision::F32 };
                let row = |l| (0..per).map(|e| Arc::new(x.load(l, e, tier, &host).unwrap()) as Arc<dyn ExpertExec>).collect();
                Remote::Experts(Arc::new(ExpertPool::new((0..layers).map(row).collect())))
            }
        };
        Stored::open_pack(dir, &Layout::on(&host, choose), remote).expect("pack opens")
    }

    const ARCHS: [&str; 4] = ["qwen2", "lfm2", "olmoe", "qwen35"];

    /// Every architecture's pack is its GGUF: the one loader fills each
    /// parameter with its own tensor.
    #[test]
    fn a_pack_opens_as_the_model_its_gguf_holds() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for arch in ARCHS {
            let path = toy(arch, Store::F32);
            assert!(wants_pack(&GgufFile::open(&path).unwrap()), "{arch}: float matrices");
            let want = logits(&Stored::open_gguf(&path, &crate::backend::cpu_device()).unwrap().graph);
            let got = open(&import(&path), &|_| Precision::F32);
            assert_eq!(got.layers(), 2, "{arch}");
            let d = apart(&want, &logits(&got.graph));
            assert!(d < 1e-3, "{arch}: {d}");
        }
    }

    /// A moved layer is a load of the target placement, whatever the model,
    /// and moving it back restores the first.
    #[test]
    fn a_moved_layer_is_a_load_of_the_target() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        let full = |_: &TensorEntry| Precision::F32;
        let second_at_q8 = |e: &TensorEntry| if layer_of(&e.name) == Some(1) { Precision::Q8 } else { Precision::F32 };
        for arch in ARCHS {
            let dir = import(&toy(arch, Store::F32));
            let (a, b) = (logits(&open(&dir, &full).graph), logits(&open(&dir, &second_at_q8).graph));
            // A routed toy has nothing large enough to pack outside its pool.
            assert!(arch == "olmoe" || apart(&a, &b) > 0.0, "{arch}: the placements differ");
            let mut m = open(&dir, &full);
            let read = m.relocate(1, &host, &second_at_q8).unwrap();
            assert!(read > 0 || arch == "olmoe", "{arch}: its weights were re-read");
            assert_eq!(logits(&m.graph), b, "{arch}: moved");
            m.relocate(1, &host, &full).unwrap();
            assert_eq!(logits(&m.graph), a, "{arch}: moved back");
            assert!(m.relocate(2, &host, &full).is_err(), "{arch}: past the trunk");
        }
    }

    /// A file's own blocks move without a pack, answer the same after, and
    /// leave with the model.
    #[test]
    fn native_blocks_move_and_leave_with_their_model() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        for arch in ["qwen2", "lfm2", "qwen35"] {
            let path = toy(arch, Store::Blocks);
            assert!(!wants_pack(&GgufFile::open(&path).unwrap()), "{arch}: blocks run as stored");
            let mut m = Stored::open_gguf(&path, &host).unwrap();
            let id = m.graph.nodes.iter().find_map(|n| if let Block::Attn { attn, .. } = &n.block { Some(attn.o_proj.weight.id) } else { None }).unwrap();
            assert!(kquant::site(&id).is_some(), "{arch}: native");
            let before = logits(&m.graph);
            for l in 0..2 {
                m.relocate(l, &host, &|_| Precision::Q4).unwrap();
            }
            m.relocate_head(&host, &|_| Precision::Q4).unwrap();
            assert_eq!(logits(&m.graph), before, "{arch}");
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

    /// What a planner prices a model by follows from its tensors.
    #[test]
    fn facts_come_from_the_tensors() {
        let of = |arch| Facts::of(&GgufFile::open(&toy(arch, Store::F32)).unwrap()).unwrap();
        let kv = LayerState { per_token: 64, fixed: 0 };
        let q = of("qwen2");
        assert_eq!((q.hidden, q.heads, q.ffn, q.widest), (64, 2, 1024, 64 * 1024));
        assert_eq!(q.layers, [kv, kv]);
        assert_eq!(of("lfm2").layers, [LayerState { per_token: 0, fixed: 2 * 64 }, kv]);
        // The conv's three taps, and two heads of 32².
        assert_eq!(of("qwen35").layers, [LayerState { per_token: 0, fixed: 3 * 192 + 2 * 32 * 32 }, kv]);
        assert_eq!(of("olmoe").ffn, 1024);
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
