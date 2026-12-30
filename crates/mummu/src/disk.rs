//! A graph and its lifecycle: one handle ([`Stored`]) for every model a
//! server keeps, freeing what it holds when dropped.
//!
//! Legacy v1 directory packs and direct GGUF / safetensors / PyTorch runtime
//! loading paths have been removed (Phase 1, zero backward compatibility).
//! Phase 2 wires `.mummu` v2 single-file zero-copy loading via
//! `mummu-format::MummuFile`.

use std::path::Path;
use std::sync::Arc;

use burn::module::{Param, ParamId};
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::decode::{Generated, OnToken, SamplerOptions};
use crate::gguf::{GgufFile, GgufValue};
use crate::nn::{ExpertPool, kquant};
use crate::onboard::ir::ExpertLayer;
use crate::onboard::{Block, Graph};

/// A resident model.
pub struct Stored {
    pub graph: Graph,
    /// Resident `.mummu` v2 kind-less graph when opened via [`Stored::open_mummu`].
    pub v2: Option<Arc<crate::onboard::v2::V2Graph>>,
}

impl From<Graph> for Stored {
    fn from(graph: Graph) -> Self {
        Self { graph, v2: None }
    }
}

impl Stored {
    /// Open a single-file `.mummu` v2 model via zero-copy `mmap`
    /// (`mummu_format::MummuFile`).
    ///
    /// # Errors
    /// Returns a clear error if `path` is not `.mummu` v2, fails SHA-256 or
    /// 4 KiB page-alignment validation, lacks required curve metadata, or is a
    /// dense model.
    pub fn open_mummu(path: &Path, device: &Device) -> Result<Self, String> {
        let v2 = crate::onboard::open_mummu(path, device)?;
        let graph = v2.shell_graph();
        Ok(Self { graph, v2: Some(Arc::new(v2)) })
    }

    /// The loaded `.mummu` v2 kind-less graph, if opened via [`Self::open_mummu`].
    #[must_use]
    pub fn v2(&self) -> Option<&crate::onboard::v2::V2Graph> {
        self.v2.as_deref()
    }
    /// Direct GGUF runtime loading has been removed; convert to `.mummu` v2 first.
    ///
    /// # Errors
    /// Always returns an error directing callers to convert to `.mummu` v2.
    pub fn open_gguf(path: &Path, _device: &Device) -> Result<Self, String> {
        Err(format!(
            "direct GGUF runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
            path.display()
        ))
    }

    /// Direct safetensors/PyTorch checkpoint directory runtime loading has been
    /// removed; convert to `.mummu` v2 first.
    ///
    /// # Errors
    /// Always returns an error directing callers to convert to `.mummu` v2.
    pub fn open_dir(dir: &Path, _device: &Device) -> Result<Self, String> {
        Err(format!(
            "direct checkpoint directory runtime loading of '{}' is removed; convert the model to `.mummu` v2 single-file format first",
            dir.display()
        ))
    }

    /// Legacy v1 directory pack loading has been removed; use `.mummu` v2
    /// single-file format (`mummu-format::MummuFile`, wired in Phase 2).
    ///
    /// # Errors
    /// Always returns an error refusing legacy v1 directory packs and directing
    /// callers to `.mummu` v2.
    pub fn open_pack(dir: &Path, _id: &str, _device: &Device) -> Result<Self, String> {
        let _ = crate::pack::Pack::open(dir)?;
        Err(format!(
            "legacy v1 directory pack '{}' is not supported; use `.mummu` v2 single-file format",
            dir.display()
        ))
    }

    /// Answer a prompt: the one decode driver of a served model.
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
                    if !crate::backend::is_flex(device) && !g.has_layer_rows() && applies(g, &req) {
                        return capture::on_this_thread(Box::pin(capture::generate_placed(g, req, placed, on_token, constraint))).await;
                    }
                    let prompt = crate::models::MultimodalPrompt { ids: prompt_ids, placed, max_tokens, opts, device };
                    return crate::models::generate_multimodal(g, &prompt, on_token, constraint).await;
                }
                if crate::backend::is_flex(device) || !applies(g, &req) {
                    return crate::models::generate_reusing(g, reuse, prompt_ids, max_tokens, opts, device, on_token, constraint).await;
                }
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
        self.graph.decode_session.clear();
        self.graph.nodes.clear();
        self.graph.mtp = None;
        drop(placed);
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

/// The trunk layer a tensor name belongs to (`blk.7.x` → 7).
#[must_use]
pub fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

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

/// The width of a model's hidden rows, by its header.
#[must_use]
pub fn hidden_width(f: &GgufFile) -> Option<usize> {
    meta(f, "embedding_length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_and_v1_runtime_loaders_are_refused() {
        let host = crate::backend::cpu_device();
        let e1 = Stored::open_gguf(Path::new("model.gguf"), &host).err().expect("refused");
        assert!(e1.contains(".mummu"), "{e1}");
        let e2 = Stored::open_dir(Path::new("hf-dir"), &host).err().expect("refused");
        assert!(e2.contains(".mummu"), "{e2}");
        let e3 = Stored::open_pack(&std::env::temp_dir(), "id", &host).err().expect("refused");
        assert!(e3.contains(".mummu"), "{e3}");
    }
}
