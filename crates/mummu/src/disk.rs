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

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use burn::module::{Param, ParamId};
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::gguf::{GgufFile, GgufTensorInfo, GgufValue};
use crate::nn::{DeviceExpert, ExpertExec, ExpertPool, ExpertWeights, kquant};
use crate::nn::ple::PleInput;
use crate::onboard::features::{Features, Kind};
use crate::onboard::source::Sources;
use crate::onboard::weights::{End, Rows, Weights};
use crate::onboard::ir::ExpertLayer;
use crate::onboard::{Block, Graph};
use crate::pack::{ImportAction, Pack, Precision, Role, TensorEntry};
use crate::tier::Tier;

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
        taking(device);
        Ok(crate::onboard::onboard_dir(dir, device).map_err(|e| e.to_string())?.into())
    }

    /// A `.mummu` pack to run on `device`, placed as a GGUF is: what the
    /// device does not take stays on the host, and each weight is read
    /// straight to where it goes. `id` is the weights' ([`crate::auto::file_id`]
    /// of the GGUF the pack was made from).
    ///
    /// # Errors
    /// A pack that does not open or read, a model that is not a mixture of
    /// experts, a header no features match ([`Features::of`]), or a weight the pack does not supply.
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
        let experts = expert_shape(&pack).map(|_| Experts::new(Pack::open(dir)?)).transpose()?;
        let (graph, entries) = build(&pack, None, experts.as_ref())?;
        let at: HashMap<&str, usize> = pack.manifest.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
        let entries = entries.into_iter().map(|(p, name)| (p, at[name.as_str()])).collect();
        let mut out = Self { graph };
        out.graph.sources = Some(Arc::new(Sources::new(pack, entries, experts)));
        Ok(out)
    }

    /// A pack read as it is told: every tensor on `device` at the level
    /// `choose` names (one the pack lacks falls back to its best), never
    /// placed. For comparing levels and layouts.
    ///
    /// # Errors
    /// As [`Self::open_pack`].
    pub fn read_pack(dir: &Path, device: &Device, choose: &dyn Fn(&TensorEntry) -> Precision) -> Result<Self, String> {
        taking(device);
        let pack = Pack::open(dir)?;
        let experts = expert_shape(&pack).map(|_| Experts::new(Pack::open(dir)?)).transpose()?;
        let (mut graph, _) = build(&pack, Some((device, choose)), experts.as_ref())?;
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
                let req = DecodeRequest { prompt_ids, max_tokens, opts, device, mode: step_mode() };
                if !placed.is_empty() {
                    // Only the prefill differs: splice, seed, then the
                    // recorded step decodes plain tokens as usual. A model
                    // with rows per layer still refuses pictures outright.
                    if !crate::backend::is_flex(device) && !g.has_layer_rows() && applies(g, &req) {
                        return capture::on_this_thread(Box::pin(capture::generate_placed(g, req, placed, on_token, constraint))).await;
                    }
                    let prompt = crate::models::MultimodalPrompt { ids: prompt_ids, placed, max_tokens, opts, device };
                    return crate::models::generate_multimodal(g, &prompt, on_token, constraint).await;
                }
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
            let Block::Experts(ExpertLayer { pool: p, .. }) = &n.block else { continue };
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
                pool.always(l).iter().for_each(|a| a.visit(&mut ids));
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

/// The graph of `pack`'s model, and which entry each matrix is.
fn build<'a>(
    pack: &'a Pack,
    now: Option<Now<'a>>,
    experts: Option<&'a Experts>,
) -> Result<(Graph, HashMap<ParamId, String>), String> {
    crate::onboard::check_pack(pack)?;
    let mut x = Features::of(&pack.header()?)?;
    // The import leaves draft layers out.
    x.draft = None;
    // A pack's matrices; its vectors are read on the way.
    let matrices = x.tensors().iter().filter(|w| matches!(w.kind, Kind::Matrix | Kind::Table)).count();
    let mut fill = Fill::new(pack, now, experts, matrices)?;
    let graph = crate::onboard::build::build(&x, &mut fill)?;
    Ok((graph, fill.entries))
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

/// A pack as [`Weights`].
struct Fill<'a> {
    pack: &'a Pack,
    /// `None`: placement reads the matrices, and has their shapes until then.
    now: Option<Now<'a>>,
    experts: Option<&'a Experts>,
    entries: HashMap<ParamId, String>,
    done: u64,
    #[cfg(test)]
    _turn: Option<std::sync::MutexGuard<'static, ()>>,
}

impl<'a> Fill<'a> {
    fn new(
        pack: &'a Pack,
        now: Option<Now<'a>>,
        experts: Option<&'a Experts>,
        matrices: usize,
    ) -> Result<Self, String> {
        #[cfg(test)]
        let turn = crate::progress::test_turn();
        #[cfg(test)]
        let counts = turn.is_some();
        #[cfg(not(test))]
        let counts = true;
        if counts {
            crate::progress::begin(crate::progress::Phase::Loading, matrices as u64, crate::progress::Unit::Tensors);
        }
        eprintln!("[mummu] load: {matrices} matrices from the pack");
        Ok(Self {
            pack,
            now,
            experts,
            entries: HashMap::new(),
            done: 0,
            #[cfg(test)]
            _turn: turn,
        })
    }

    fn entry(&self, name: &str) -> Result<&'a TensorEntry, String> {
        self.pack.entry(name).ok_or_else(|| format!("the pack supplies nothing for '{name}'"))
    }

    /// `id` is the entry `name`; count it when it was read.
    fn note(&mut self, id: ParamId, name: &str) {
        self.entries.insert(id, name.to_string());
        self.done += 1;
        #[cfg(test)]
        if self._turn.is_none() {
            return;
        }
        if self.now.is_some() {
            crate::progress::advance(self.done, self.pack.bytes_read());
        }
    }
}

/// A matrix entry as its shape alone.
fn blank(entry: &TensorEntry) -> Result<Param<Tensor<2>>, String> {
    let &[inp, out] = entry.shape.as_slice() else { return Err(format!("'{}' is {:?}, not a matrix", entry.name, entry.shape)) };
    Ok(Param::from_tensor(kquant::blank::<2>(&crate::backend::cpu_device()).expand([inp, out])))
}

impl Weights for Fill<'_> {
    fn whose(&self) -> String {
        crate::onboard::named_pack(self.pack)
    }

    /// A pack's matrices are `[in, out]`.
    fn router(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let entry = self.entry(name)?;
        let v = self.pack.read_f32(entry)?;
        let out = entry.shape.last().copied().unwrap_or(1).max(1);
        Ok((0..out).flat_map(|e| v.iter().copied().skip(e).step_by(out)).collect())
    }

    fn matrix(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        let entry = self.entry(name)?;
        let p = match self.now {
            None => blank(entry)?,
            Some((device, choose)) => {
                let level = stored_level(entry, choose).ok_or_else(|| format!("'{name}' has no stored level"))?;
                Param::from_tensor(crate::backend::persistent(device, || self.pack.tensor::<2>(entry, level, device))?)
            }
        };
        self.note(p.id, name);
        Ok(p)
    }

    fn table(&mut self, name: &str) -> Result<Param<Tensor<2>>, String> {
        // A pack made before tables were told from linears holds this one
        // transposed; say so instead of indexing past its width.
        if matches!(self.entry(name)?.role, Role::Linear) {
            return Err(format!("the pack holds '{name}' transposed, as a linear: remake the pack from its GGUF"));
        }
        self.matrix(name)
    }

    /// Read at once: small, float, and stored at one level.
    fn vector(&mut self, name: &str) -> Result<Tensor<1>, String> {
        let host = crate::backend::cpu_device();
        let device = self.now.map_or(&host, |(d, _)| d);
        let values = self.pack.read_f32(self.entry(name)?)?;
        let (n, dtype) = (values.len(), crate::backend::float_dtype(device));
        Ok(crate::backend::persistent(device, || Tensor::from_data(TensorData::new(values, [n]), (device, dtype))))
    }

    fn experts(&mut self, layers: &[usize], n: usize, act: crate::nn::Activation) -> Result<Rows, String> {
        let x = self.experts.ok_or("the pack stores no experts")?;
        let host = crate::backend::cpu_device();
        let one = |l: usize, e: usize| -> Result<Arc<dyn ExpertExec>, String> {
            let at = x.at.get(&(l, e)).ok_or_else(|| format!("the pack has no expert ({l}, {e})"))?;
            let entry = |i: usize| &x.pack.manifest.tensors[at[i]];
            Ok(Arc::new(match self.now {
                // Experts are at home on the host, wherever the trunk is.
                Some((_, choose)) => {
                    let precision = stored_level(entry(0), choose).ok_or_else(|| format!("'{}' has no stored level", entry(0).name))?;
                    x.load(l, e, act, Tier { device: 0, precision }, &host)?
                }
                None => {
                    let weights = ExpertWeights { gate: blank(entry(0))?, up: blank(entry(1))?, down: blank(entry(2))?, act };
                    DeviceExpert::new(weights, host.clone(), Tier { device: 0, precision: Precision::F32 }, 0)
                }
            }))
        };
        layers.iter().map(|&l| (0..n).map(|e| one(l, e)).collect()).collect()
    }

    /// Experts end to end in the file are members of their own in the pack
    /// (cut at their widths on import), so they are read as a bank's are.
    /// The always-on expert beside them is three linears, its down matrix
    /// holding whole blocks of units: only its first `width` rows are its.
    fn packed_experts(&mut self, l: usize, part: &str, widths: &[usize], of: End) -> Result<Vec<Arc<dyn ExpertExec>>, String> {
        if !of.gated || of.bias {
            return Err(format!("{} cannot give blk.{l}'s '{part}' without a gate", self.whose()));
        }
        match part {
            "exps" => {
                let x = self.experts.ok_or("the pack stores no experts")?;
                for (e, &w) in widths.iter().enumerate() {
                    let at = x.at.get(&(l, e)).ok_or_else(|| format!("the pack has no expert ({l}, {e})"))?;
                    let shape = |i: usize| x.pack.manifest.tensors[at[i]].shape.clone();
                    if shape(0).get(1) != Some(&w) || shape(1).get(1) != Some(&w) || shape(2).first() != Some(&w) {
                        return Err(format!("the pack's expert ({l}, {e}) is not {w} wide: gate {:?}, up {:?}, down {:?}", shape(0), shape(1), shape(2)));
                    }
                }
                Ok(self.experts(&[l], widths.len(), of.act)?.into_iter().next().expect("one row"))
            }
            "shexp" => {
                let &[width] = widths else { return Err(format!("blk.{l}'s shared expert is {widths:?} wide")) };
                let host = crate::backend::cpu_device();
                let mut proj = |p: &str| -> Result<Param<Tensor<2>>, String> {
                    let name = format!("blk.{l}.ffn_{p}_shexp.weight");
                    let entry = self.entry(&name)?;
                    let &[inp, out] = entry.shape.as_slice() else { return Err(format!("'{name}' is {:?}, not a matrix", entry.shape)) };
                    // Down's rows are its units, rounded up to whole blocks.
                    let rows = if p == "down" { width } else { inp };
                    if rows > inp {
                        return Err(format!("'{name}' holds {inp} units, the shared expert is {width} wide"));
                    }
                    let param = match self.now {
                        None => Param::from_tensor(kquant::blank::<2>(&host).expand([rows, out])),
                        Some((device, choose)) => {
                            let level = stored_level(entry, choose).ok_or_else(|| format!("'{name}' has no stored level"))?;
                            let t = crate::backend::persistent(device, || self.pack.tensor::<2>(entry, level, device))?;
                            Param::from_tensor(if rows == inp { t } else { t.narrow(0, 0, rows) })
                        }
                    };
                    self.note(param.id, &name);
                    Ok(param)
                };
                let weights = ExpertWeights { gate: proj("gate")?, up: proj("up")?, down: proj("down")?, act: of.act };
                let bytes = weights.device_bytes().unwrap_or(0);
                Ok(vec![Arc::new(DeviceExpert::new(weights, host, Tier { device: 0, precision: Precision::F32 }, bytes))])
            }
            _ => Err(format!("{} cannot give blk.{l}'s '{part}' end to end", self.whose())),
        }
    }

    /// A matrix with columns of zeros behind it up to `rows` units: stored
    /// `[in, out]`, so the zeros are columns. Placement reads it back at
    /// the filled shape ([`crate::onboard::source::Sources`]).
    fn matrix_filled(&mut self, name: &str, rows: usize) -> Result<Param<Tensor<2>>, String> {
        let entry = self.entry(name)?;
        let &[inp, out] = entry.shape.as_slice() else { return Err(format!("'{name}' is {:?}, not a matrix", entry.shape)) };
        if rows < out {
            return Err(format!("'{name}' has {out} units, more than {rows}"));
        }
        let p = match self.now {
            None => Param::from_tensor(kquant::blank::<2>(&crate::backend::cpu_device()).expand([inp, rows])),
            Some((device, choose)) => {
                let level = stored_level(entry, choose).ok_or_else(|| format!("'{name}' has no stored level"))?;
                let t = crate::backend::persistent(device, || self.pack.tensor::<2>(entry, level, device))?;
                Param::from_tensor(if rows == out { t } else { Tensor::cat(vec![t.clone(), Tensor::<2>::zeros([inp, rows - out], device).cast(t.dtype())], 1) })
            }
        };
        self.note(p.id, name);
        Ok(p)
    }

    fn ngram(&mut self, _: usize) -> Result<PleInput, String> {
        Err("a pack holds no n-gram rows".into())
    }
}

// ---------------------------------------------------------------------------
// The parts of a pack a pool holds
// ---------------------------------------------------------------------------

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
    /// The layers that route, in order: the rows of their pool.
    layers: Vec<usize>,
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
            .collect::<Result<HashMap<(usize, usize), _>, String>>()?;
        let layers = at.keys().map(|k| k.0).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        Ok(Self { pack, at, layers })
    }

    /// The layer of row `row` of the experts' pool.
    #[must_use]
    pub fn layer(&self, row: usize) -> Option<usize> {
        self.layers.get(row).copied()
    }

    #[must_use]
    pub const fn pack(&self) -> &Pack {
        &self.pack
    }

    /// Expert `(layer, index)` on `device` at `tier`, `act` on its gate: a
    /// pack's header says which, its tensors do not.
    ///
    /// # Errors
    /// An expert the pack does not have, or a read that fails.
    pub fn load(&self, layer: usize, index: usize, act: crate::nn::Activation, tier: Tier, device: &Device) -> Result<DeviceExpert, String> {
        let at = self.at.get(&(layer, index)).ok_or_else(|| format!("the pack has no expert ({layer}, {index})"))?;
        let mut bytes = 0;
        let mut proj = |i: usize| -> Result<Param<Tensor<2>>, String> {
            let entry = &self.pack.manifest.tensors[at[i]];
            let level = stored_level(entry, &|_| tier.precision).ok_or_else(|| format!("'{}' has no stored level", entry.name))?;
            bytes += resident(entry, level);
            Ok(Param::from_tensor(self.pack.tensor::<2>(entry, level, device)?))
        };
        let weights = ExpertWeights { gate: proj(0)?, up: proj(1)?, down: proj(2)?, act };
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
    // Tables a token or a position indexes into are stored as they lie,
    // a row each: transposing one as a linear swaps its rows for its
    // columns, and the first index past the width is out of bounds
    // (per-layer token rows, Gemma 4 E2B, found 2026-12-26).
    if matches!(t.name.as_str(), "token_embd.weight" | "per_layer_token_embd.weight" | "position_embd.weight" | "token_types.weight") {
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

/// The width of a model's hidden rows, by its header.
#[must_use]
pub fn hidden_width(f: &GgufFile) -> Option<usize> {
    meta(f, "embedding_length")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::CausalLm as _;
    use crate::onboard::toys::{HIDDEN, Toy};
    use std::path::PathBuf;

    /// One toy a kind of layer, and one that mixes them.
    fn all() -> Vec<Toy> {
        // A pack holds no draft layer.
        Toy::all().into_iter().filter(|t| ["plain", "conv", "routed", "delta", "mixture", "borrowing"].contains(&t.name)).map(Toy::wide).collect()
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
        Stored::read_pack(dir, &crate::backend::cpu_device(), choose).expect("pack reads")
    }

    /// A table indexed by token or position enters a pack untransposed:
    /// as a linear its rows and columns swap, and a token id past the
    /// table's width indexes out of bounds.
    #[test]
    fn indexed_tables_are_not_linears_in_a_pack() {
        let info = |name: &str| GgufTensorInfo { name: name.into(), dims: vec![48, 256], dtype: crate::gguf::GgmlType::F32, offset: 0 };
        for name in ["token_embd.weight", "per_layer_token_embd.weight", "position_embd.weight", "token_types.weight"] {
            assert!(matches!(import_action(&info(name), 2), Some(ImportAction::Embedding)), "{name}");
        }
        assert!(matches!(import_action(&info("per_layer_model_proj.weight"), 2), Some(ImportAction::Linear)));
    }

    /// Every architecture's pack is its GGUF: the one loader fills each
    /// parameter with its own tensor.
    #[test]
    fn a_pack_opens_as_the_model_its_gguf_holds() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for t in all() {
            let arch = t.name;
            let path = t.file(false);
            let want = logits(&Stored::open_gguf(&path, &crate::backend::cpu_device()).unwrap().graph);
            let got = open(&import(&path), &|_| Precision::F32);
            let d = apart(&want, &logits(&got.graph));
            assert!(d < 1e-3, "{arch}: {d}");
        }
    }

    /// A layout v3 file (experts end to end at widths of their own, an
    /// always-on expert beside them) packs and loads with the same answers:
    /// cut at their widths on import, read back as members.
    #[test]
    fn a_v3_pack_opens_as_its_gguf_does() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let path = Toy::end_to_end().file(false);
        let want = logits(&Stored::open_gguf(&path, &crate::backend::cpu_device()).unwrap().graph);
        let dir = import(&path);
        let pack = Pack::open(&dir).unwrap();
        let widths: Vec<Vec<usize>> = (0..2).map(|l| (0..4).map(|e| pack.entry(&format!("blk.{l}.ffn_gate_exps.weight/e{e}")).expect("a member").shape[1]).collect()).collect();
        assert_eq!(widths, [[8, 16, 24, 16], [24, 8, 4, 28]]);
        let got = open(&dir, &|_| Precision::F32);
        let d = apart(&want, &logits(&got.graph));
        assert!(d < 1e-3, "read as told: {d}");
        let placed = Stored::open_pack(&dir, "v3-pack", &crate::backend::cpu_device()).expect("a v3 pack places");
        let d = apart(&want, &logits(&placed.graph));
        assert!(d < 1e-3, "placed: {d}");
    }

    /// A pack of a dense model is refused, and so is one of neuron clusters,
    /// which has no router: neither way of reading one runs it whole.
    #[test]
    fn a_pack_without_routers_is_refused() {
        let host = crate::backend::cpu_device();
        let refused = |dir: &Path, clusters: bool| {
            let mut why = vec![Stored::open_pack(dir, "dense-pack", &host).err()];
            why.push(Stored::read_pack(dir, &host, &|_| Precision::F32).err());
            for e in why {
                let e = e.expect("refused");
                assert!(e.contains("is a dense model") && e.contains("must be converted to a mixture of experts first"), "{e}");
                assert_eq!(e.contains("neuron clusters"), clusters, "{e}");
            }
        };
        let t = Toy::plain().dense();
        let file = t.file(false);
        let dir = import(&file);
        refused(&dir, false);
        let mut pack = Pack::open(&dir).unwrap();
        crate::partition::partition_pack(&mut pack, &crate::partition::ffn_names(t.x.layers.len()), 2, |_, _| {}).expect("partitions");
        assert!(Pack::open(&dir).unwrap().manifest.ffn_partition.is_some());
        refused(&dir, true);
        // The clusters taken out of the manifest by hand: still the dense
        // tensors the header names.
        pack.manifest.ffn_partition = None;
        pack.save_manifest().unwrap();
        refused(&dir, false);
        // The header of a mixture over them: no expert has a weight.
        std::fs::copy(import(&Toy::plain().file(false)).join("header.gguf"), dir.join("header.gguf")).unwrap();
        assert!(Stored::open_pack(&dir, "dense-pack", &host).is_err());
        assert!(Stored::read_pack(&dir, &host, &|_| Precision::F32).is_err());

        // A router that runs every expert, in a pack: no limit on how many run.
        let mut t = Toy::routed();
        for l in &mut t.x.layers {
            if let crate::onboard::features::FeedForward::Routed { experts, top_k, .. } = &mut l.ffn {
                *top_k = *experts;
            }
        }
        let file = t.file(false);
        let dir = import(&file);
        Stored::open_pack(&dir, "all-on-pack", &host).expect("every expert on opens");
        // A real mixture opens until spans without a router are put on it.
        let file = Toy::routed().file(false);
        let dir = import(&file);
        Stored::open_pack(&dir, "routed-pack", &host).expect("a mixture opens");
        let mut pack = Pack::open(&dir).unwrap();
        pack.manifest.ffn_partition = Some(crate::pack::FfnPartition::default());
        pack.save_manifest().unwrap();
        refused(&dir, true);
    }

    /// `g` gives `reference`'s logits bit for bit. The host's kernels race
    /// each other while they run, and a race that settles between two
    /// forwards changes the last bits of the second: a comparison counts
    /// only when neither graph's own answer moved around it.
    fn same_bits(g: &Graph, reference: &Graph, what: &str) {
        for _ in 0..64 {
            let (want, got) = (logits(reference), logits(g));
            if want == logits(reference) && got == logits(g) {
                assert_eq!(got, want, "{what}");
                return;
            }
        }
        panic!("{what}: the same forward never gave the same bits twice");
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
        for t in all() {
            let arch = t.name;
            let path = t.file(false);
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
                let want = open(&dir, &|_| p);
                same_bits(&pack.graph, &want.graph, &format!("{arch}: at {p:?}"));
                assert!(apart(&logits(&want.graph), &exact) > 0.0, "{arch}: another level");
            }
            place::set_level(&mut pack.graph, 0);
            same_bits(&pack.graph, &open(&dir, &|_| Precision::F32).graph, &format!("{arch}: and back"));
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
        // The two are placed one after the other: what is free must not
        // change between them, and other processes change it.
        let free = crate::vram::memory().map_or(0, |m| m.free >> 20);
        assert!(free >= 2048, "{free} MiB are free on the card; the allocator's first pages alone need more here");
        let _same = crate::vram::pretend(8 << 30);
        let (host, card) = (crate::backend::cpu_device(), crate::backend::gpu_device());
        let run = |g: &Graph| -> Vec<f32> {
            let mut c = g.new_cache();
            let first = g.forward(&[5, 17, 40, 3], 0, &mut c, &card);
            let next = g.forward(&[9], 4, &mut c, &card);
            [first, next].into_iter().flat_map(|t| t.into_data().convert::<f32>().try_into_vec::<f32>().unwrap()).collect()
        };
        for t in all() {
            let arch = t.name;
            let path = t.file(false);
            let dir = import(&path);
            let id = |kind: &str| format!("disk-card-{kind}-{arch}-{}", std::process::id());
            let mut gguf = Stored::open_gguf(&path, &host).unwrap();
            let want = logits(&gguf.graph);
            place::place(&mut gguf.graph, &id("gguf"), &card).unwrap();
            let mut pack = Stored::open_pack(&dir, &id("pack"), &card).unwrap();
            place::set_level(&mut pack.graph, 0);
            let near = |g: &Graph, what: &str| {
                // A card's matmul may round to 10 bits: near by the largest logit.
                let (d, peak) = (apart(&run(g), &want), want.iter().fold(0f32, |m, v| m.max(v.abs())));
                assert!(d < 2e-3 * peak, "{arch}, {what}: {d} (peak {peak})");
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
        for t in all() {
            let arch = t.name;
            let path = t.file(true);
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
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        let prompt = [5u32, 17, 40, 3, 22, 9];
        for t in all() {
            if t.x.layer_rows.is_some() {
                continue;
            }
            let arch = t.name;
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
            let arch = t.name;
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

    fn vocab_of(g: &crate::onboard::Graph, device: &burn::tensor::Device) -> usize {
        use crate::models::CausalLm as _;
        g.forward(&[3], 0, &mut g.new_cache(), device).dims()[1]
    }

    /// Whatever the model, serving it queues the full tune once, and the
    /// next load has it applied to the graph it decodes with.
    #[test]
    fn a_served_graph_is_tuned_whatever_the_model() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let host = crate::backend::cpu_device();
        crate::persist::set_dir(std::env::temp_dir().join(format!("mummu-disk-tune-{}", std::process::id())));
        let prompt = vec![3u32, 14, 15, 9, 26, 5];
        for t in all() {
            let arch = t.name;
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
            // And a load after it races nothing, on whatever load it was
            // tuned: a race on this quiet machine would drop the mark.
            crate::auto::LOAD.set(Some(0.0));
            let driver = crate::decode::spec_key(&next.graph, vocab_of(&next.graph, &host), &host);
            let saved = || -> Vec<(String, String)> {
                let mut all: Vec<_> = std::fs::read_dir(crate::persist::dir())
                    .unwrap()
                    .map(|e| e.unwrap().file_name().into_string().unwrap())
                    .filter(|n| n.contains(&id) && ["threads-", "decode-team-", "draft-steps-", "kv-cache-", "knobs-", "prompt-batch-", "specdec-"].iter().any(|k| n.starts_with(k)))
                    .chain([format!("{driver}-lazyhead")])
                    .filter_map(|n| Some((n.clone(), crate::persist::read(&n)?)))
                    .collect();
                all.sort();
                all
            };
            let marked = |v: &str| v.contains("\"busy\":true") || v.contains(" busy");
            for (name, v) in saved().into_iter().filter(|(_, v)| !marked(v)) {
                let v = if v.starts_with('{') { v.replace("\"busy\":false", "\"busy\":true") } else { format!("{v} busy") };
                crate::persist::write(&name, &v);
            }
            let before = saved();
            assert!(before.len() >= 8, "{arch}: {before:?}");
            crate::auto::tune_graph(&mut load().graph, &id, prompt.clone(), &host).unwrap();
            assert_eq!(saved(), before, "{arch}: nothing is raced twice");
            // An idle server goes over them; stopped, it is as it was.
            let mut idle = load();
            let races = crate::auto::tune_served(&mut idle.graph, &id, prompt.clone(), &host, || panic!("{arch}: tuned")).unwrap();
            let again = races.knobs.expect("choices from a busy machine");
            assert!(again.ready());
            assert!(again.run(&mut idle.graph, || true).unwrap().is_none());
            assert_eq!(saved(), before, "{arch}: stopped before it settled anything");
            assert!(idle.graph.pool.read().unwrap().is_some(), "{arch}: serves with what it had");
            // In the middle of it too, wherever that is.
            static ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            for after in [50, 500, 5000] {
                let found = |g: &crate::onboard::Graph| {
                    let pool = |s: &std::sync::RwLock<Option<std::sync::Arc<rayon::ThreadPool>>>| s.read().unwrap().as_ref().map(std::sync::Arc::as_ptr);
                    let h = &g.host;
                    (pool(&g.pool), pool(&g.prefill_pool), pool(&g.draft_pool), pool(&g.wide_draft_pool), h.ways().map(|w| std::sync::Arc::as_ptr(&w)), h.draft_ways().map(|w| std::sync::Arc::as_ptr(&w)), h.wide_draft_ways().map(|w| std::sync::Arc::as_ptr(&w)), (h.team(), h.draft_team(), h.wide_draft_team()), h.kv_half_from(), h.two_pass_head(), h.bounded_head())
                };
                let was = found(&idle.graph);
                ASKED.store(after, std::sync::atomic::Ordering::SeqCst);
                let stop = || ASKED.fetch_update(std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst, |n| Some(n.saturating_sub(1))) == Ok(0);
                if again.run(&mut idle.graph, stop).unwrap().is_some() {
                    break;
                }
                assert_eq!(found(&idle.graph), was, "{arch}: stopped after {after} looks");
            }
            // Busy again before it was through: that is raced once more.
            crate::auto::LOAD.set(Some(1.0));
            assert!(again.run(&mut idle.graph, || false).unwrap().is_some());
            assert!(again.again() && saved().iter().any(|(_, v)| marked(v)), "{arch}: not final");
            crate::auto::LOAD.set(Some(0.0));
            assert!(again.run(&mut idle.graph, || false).unwrap().is_some());
            assert!(!again.again(), "{arch}: nothing left");
            let done = saved();
            // The prompt batch has an idle race of its own.
            assert!(done.iter().all(|(n, v)| n.starts_with("prompt-batch-") || !marked(v)), "{arch}: {done:?}");
            let races = crate::auto::tune_served(&mut load().graph, &id, prompt.clone(), &host, || panic!("{arch}: tuned")).unwrap();
            assert!(races.knobs.is_none(), "{arch}: final");
            assert_eq!(saved(), done, "{arch}");
            crate::persist::remove(&format!("{driver}-accept"));
            crate::auto::LOAD.set(None);
        }
    }
}
