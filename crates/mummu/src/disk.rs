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
//!   device a [`Layout`] names, part of its dense FFNs in a pool the
//!   caller placed;
//! - [`Stored::open_dir`]: a safetensors checkpoint.
//!
//! What a planner needs before anything is loaded is in [`Facts`], read off
//! the header's tensor inventory.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, Param, ParamId};
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::gguf::{GgufFile, GgufTensorInfo, GgufValue};
use crate::nn::ple::PleInput;
use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights, kquant};
use crate::onboard::features::Features;
use crate::onboard::source::{Rows, Source};
use crate::onboard::{Block, Graph, Head};
use crate::pack::{ImportAction, Pack, Precision, Role, TensorEntry};
use crate::tier::Tier;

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

impl From<Graph> for Stored {
    fn from(graph: Graph) -> Self {
        Self { graph, pack: None, entries: HashMap::new() }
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
        taking(device);
        Ok(crate::onboard::onboard_dir(dir, device).map_err(|e| e.to_string())?.into())
    }

    /// A `.mummu` pack laid out as `layout` says.
    ///
    /// # Errors
    /// A pack that does not open or read, a header no features match
    /// ([`Features::of`]), or a weight the pack does not supply.
    pub fn open_pack(dir: &Path, layout: &Layout<'_>, remote: Remote<'_>) -> Result<Self, String> {
        let pack = Pack::open(dir)?;
        let header = pack.header()?;
        let local = match &remote {
            Remote::Clusters { local, .. } => Some(*local),
            Remote::None => None,
        };
        let mut x = Features::of(&header)?;
        // The import leaves draft layers out.
        x.draft = None;
        let mut fill = Fill::new(&pack, layout, local, &x)?;
        let mut graph = crate::onboard::build::build(&x, &mut fill)?;
        let entries = fill.entries;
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

    /// The device layer `l` runs on; `None` past the trunk, or when the
    /// layer simply follows the run's device.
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
        stay(&mut self.graph);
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
        stay(&mut self.graph);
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
        crate::onboard::place::withdraw(&mut self.graph);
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
        kquant::unregister(ids.0);
    }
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

/// Name the device of every node that follows the run's: part of the graph is
/// about to leave, and the run will be on that part's device while the
/// weights left behind are where they were.
fn stay(g: &mut Graph) {
    let home = g.nodes.iter().find_map(|n| match &n.block {
        Block::RmsNorm(m) if n.device.is_none() => Some(m.gamma.val().device()),
        _ => None,
    });
    if let Some(home) = home {
        g.nodes.iter_mut().filter(|n| n.device.is_none()).for_each(|n| n.device = Some(home.clone()));
    }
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
        Block::Routed(r) => {
            on(&mut r.router, m);
            on(&mut r.shared_gate, m);
        }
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

/// A pack as a [`Source`]: each tensor at the level and on the device the
/// layout names.
struct Fill<'a> {
    pack: &'a Pack,
    layout: &'a Layout<'a>,
    local: Option<&'a dyn Fn(usize) -> Vec<usize>>,
    /// Entries of the partitioned FFNs → `(layer, projection)`.
    partitioned: HashMap<&'a str, (usize, usize)>,
    entries: HashMap<ParamId, String>,
    done: u64,
}

impl<'a> Fill<'a> {
    fn new(
        pack: &'a Pack,
        layout: &'a Layout<'a>,
        local: Option<&'a dyn Fn(usize) -> Vec<usize>>,
        x: &Features,
    ) -> Result<Self, String> {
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
        let tensors = x.tensors().len();
        crate::progress::begin(crate::progress::Phase::Loading, tensors as u64, crate::progress::Unit::Tensors);
        eprintln!("[mummu] load: {tensors} tensors from the pack");
        Ok(Self { pack, layout, local, partitioned, entries: HashMap::new(), done: 0 })
    }

    fn entry(&self, name: &str) -> Result<&'a TensorEntry, String> {
        self.pack.entry(name).ok_or_else(|| format!("the pack supplies nothing for '{name}'"))
    }

    fn device(&self, entry: &TensorEntry) -> Device {
        match (&entry.role, layer_of(&entry.name)) {
            (Role::Embedding, _) => self.layout.embed.clone(),
            (_, Some(l)) => (self.layout.layer)(l),
            _ => self.layout.head.clone(),
        }
    }

    fn step(&mut self) {
        self.done += 1;
        crate::progress::advance(self.done, self.pack.bytes_read());
    }
}

impl Source for Fill<'_> {
    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        let entry = self.entry(name)?;
        let device = self.device(entry);
        taking(&device);
        let level = stored_level(entry, self.layout.choose).ok_or_else(|| format!("'{name}' has no stored level"))?;
        let t = if let (Some(local), Some(&(l, p))) = (self.local, self.partitioned.get(name)) {
            cluster_slice(self.pack, l, p, &local(l), level, &device)?
        } else {
            crate::backend::persistent(&device, || self.pack.tensor::<2>(entry, level, &device))?
        };
        let p = Param::from_tensor(t);
        self.entries.insert(p.id, name.to_string());
        self.step();
        Ok(p)
    }

    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        self.matrix(name)
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        let entry = self.entry(name)?;
        let device = self.device(entry);
        taking(&device);
        let values = self.pack.read_f32(entry)?;
        let (n, dtype) = (values.len(), crate::backend::float_dtype(&device));
        self.step();
        Ok(crate::backend::persistent(&device, || Tensor::from_data(TensorData::new(values, [n]), (&device, dtype))))
    }

    fn experts(&mut self, layers: &[usize], n: usize) -> Result<Rows, String> {
        let experts = Experts::new(Pack::open(&self.pack.dir)?)?;
        let one = |l: usize, e: usize| -> Result<Arc<dyn ExpertExec>, String> {
            let gate = experts.entry(l, e)?;
            let level = stored_level(gate, self.layout.choose).ok_or_else(|| format!("'{}' has no stored level", gate.name))?;
            let device = (self.layout.layer)(l);
            taking(&device);
            Ok(Arc::new(experts.load(l, e, Tier { device: 0, precision: level }, &device)?))
        };
        layers.iter().map(|&l| (0..n).map(|e| one(l, e)).collect()).collect()
    }

    fn ngram(&mut self, _: usize) -> Result<PleInput, String> {
        Err("a pack holds no n-gram rows".into())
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

    /// The gate entry of expert `(layer, index)`.
    fn entry(&self, layer: usize, index: usize) -> Result<&TensorEntry, String> {
        let at = self.at.get(&(layer, index)).ok_or_else(|| format!("the pack has no expert ({layer}, {index})"))?;
        Ok(&self.pack.manifest.tensors[at[0]])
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::CausalLm as _;
    use crate::onboard::features::FeedForward;
    use crate::onboard::toys::{HIDDEN, Toy};

    /// One toy a kind of layer, and one that mixes them.
    fn all() -> Vec<Toy> {
        [Toy::plain(), Toy::conv(), Toy::routed(), Toy::delta(), Toy::delta_draft(), Toy::mixture()].map(Toy::wide).to_vec()
    }

    /// Has it a layer that routes?
    fn routes(t: &Toy) -> bool {
        t.x.layers.iter().any(|l| matches!(l.ffn, FeedForward::Routed { .. }))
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
        Stored::open_pack(dir, &Layout::on(&crate::backend::cpu_device(), choose), Remote::None).expect("pack opens")
    }

    /// Every architecture's pack is its GGUF: the one loader fills each
    /// parameter with its own tensor.
    #[test]
    fn a_pack_opens_as_the_model_its_gguf_holds() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for t in all() {
            let arch = t.arch;
            let path = t.file(false);
            // Expert banks run from the file, whatever their format.
            assert_eq!(wants_pack(&GgufFile::open(&path).unwrap()), !routes(&t), "{arch}: float matrices");
            let want = logits(&Stored::open_gguf(&path, &crate::backend::cpu_device()).unwrap().graph);
            let got = open(&import(&path), &|_| Precision::F32);
            assert_eq!(got.layers(), t.x.layers.len(), "{arch}");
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
        for t in all() {
            let arch = t.arch;
            let dir = import(&t.file(false));
            let (a, b) = (logits(&open(&dir, &full).graph), logits(&open(&dir, &second_at_q8).graph));
            // A routed toy has nothing large enough to pack outside its pool.
            assert!(routes(&t) || apart(&a, &b) > 0.0, "{arch}: the placements differ");
            let mut m = open(&dir, &full);
            let read = m.relocate(1, &host, &second_at_q8).unwrap();
            assert!(read > 0 || routes(&t), "{arch}: its weights were re-read");
            assert_eq!(logits(&m.graph), b, "{arch}: moved");
            m.relocate(1, &host, &full).unwrap();
            assert_eq!(logits(&m.graph), a, "{arch}: moved back");
            assert!(m.relocate(t.x.layers.len(), &host, &full).is_err(), "{arch}: past the trunk");
        }
    }

    /// A file's own blocks move without a pack, answer the same after, and
    /// leave with the model.
    #[test]
    fn native_blocks_move_and_leave_with_their_model() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        for t in all().into_iter().filter(|t| !routes(t)) {
            let arch = t.arch;
            let path = t.file(true);
            assert!(!wants_pack(&GgufFile::open(&path).unwrap()), "{arch}: blocks run as stored");
            let mut m = Stored::open_gguf(&path, &host).unwrap();
            let id = m.graph.nodes.iter().find_map(|n| if let Block::Attn { attn, .. } = &n.block { Some(attn.o_proj.weight.id) } else { None }).unwrap();
            assert!(kquant::site(&id).is_some(), "{arch}: native");
            let before = logits(&m.graph);
            for l in 0..t.x.layers.len() {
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
        for t in all() {
            let arch = t.arch;
            let m = Stored::open_gguf(&t.file(false), &host).unwrap();
            let rows = |ids: &[u32]| vec![crate::vision::Placed { at: 2, rows: token_rows(&m.graph, ids, &host).reshape([2, HIDDEN]) }];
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
        for t in all() {
            let arch = t.arch;
            let path = t.file(true);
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
        let of = |t: Toy| Facts::of(&GgufFile::open(&t.wide().file(false)).unwrap()).unwrap();
        let kv = LayerState { per_token: 64, fixed: 0 };
        let q = of(Toy::plain());
        assert_eq!((q.hidden, q.heads, q.ffn, q.widest), (64, 2, 1024, 64 * 1024));
        assert_eq!(q.layers, [kv, kv]);
        assert_eq!(of(Toy::conv()).layers, [LayerState { per_token: 0, fixed: 2 * 64 }, kv]);
        // The conv's three taps, and four heads of 32².
        assert_eq!(of(Toy::delta()).layers, [LayerState { per_token: 0, fixed: 3 * 256 + 4 * 32 * 32 }, kv]);
        assert_eq!(of(Toy::routed()).ffn, 1024);
    }

    /// Whatever the model, serving it queues the full tune once, and the
    /// next load has it applied to the graph it decodes with.
    #[test]
    fn a_served_graph_is_tuned_whatever_the_model() {
        let host = crate::backend::cpu_device();
        crate::persist::set_dir(std::env::temp_dir().join(format!("mummu-disk-tune-{}", std::process::id())));
        let prompt = vec![3u32, 14, 15, 9, 26, 5];
        for t in all() {
            let arch = t.arch;
            let path = t.file(false);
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
