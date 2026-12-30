//! Zero-copy `.mummu` v2 runtime loader and kind-less `V2Graph` IR backed by
//! [`mummu_format::MummuFile`].
//!
//! No semantic `kind` tags (`Ffn`, `Attention`, `Vision`, `Audio`, `Vocab`) and
//! no per-model switchboards exist anywhere in this module: execution, routing,
//! ragged $2^a / 2^a + 2^b$ buddy-packed expert banks, canonical norms, and
//! generalized $N$-D lookup tables are driven purely by structural metadata in
//! the `.mummu` v2 manifest.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use burn::tensor::{Device, Tensor, TensorData};
use mummu_format::{
    ActivationKind, AdaptiveBlock, AlignmentAnchor, ByteSpan, CurveSection, ElementwiseKind,
    ExpertWidth, FORMAT_VERSION, MAGIC, MummuFile, NormKind, Op, PAGE_ALIGN, Precision, RouteRate,
    RouterSpec, StateSpec, SubMoE, TensorEntry, TensorRole, TokenizerBlock,
};

use super::ir::{Graph, Modality};
use super::source::{Sources, decode_bytes_to_f32, decode_tensor_from_bytes};

/// Zero-copy `mmap` byte view into a `.mummu` v2 file payload.
#[derive(Clone)]
pub struct ZeroCopySlice {
    file: Arc<MummuFile>,
    pub span: ByteSpan,
    pub precision: Precision,
    pub shape: Vec<usize>,
}

impl std::fmt::Debug for ZeroCopySlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroCopySlice")
            .field("span", &self.span)
            .field("precision", &self.precision)
            .field("shape", &self.shape)
            .finish()
    }
}

impl ZeroCopySlice {
    /// Return the underlying zero-copy `mmap` byte slice without copying.
    ///
    /// # Errors
    /// Returns an error if the span exceeds the mapped payload bounds.
    pub fn as_bytes(&self) -> Result<&[u8], String> {
        self.file
            .slice(self.span)
            .map_err(|e| format!("zero-copy slice error: {e}"))
    }

    /// Whether the mapped byte range begins on a 4 KiB page boundary.
    #[must_use]
    pub fn is_page_aligned(&self) -> bool {
        let abs_offset = self.file.header().payload_offset.saturating_add(self.span.offset);
        abs_offset.is_multiple_of(PAGE_ALIGN)
    }

    /// Total number of logical elements described by `self.shape`.
    #[must_use]
    pub fn elem_count(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Decode this zero-copy byte slice into `f32` values.
    ///
    /// # Errors
    /// Returns an error if the byte slice cannot be decoded at `self.precision`.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
        let bytes = self.as_bytes()?;
        decode_bytes_to_f32(bytes, self.precision, self.elem_count())
    }

    /// Materialize this zero-copy byte slice as a Burn [`Tensor`] on `device`.
    ///
    /// # Errors
    /// Returns an error if `self.shape` does not have rank `D` or decoding fails.
    pub fn to_tensor<const D: usize>(&self, device: &Device) -> Result<Tensor<D>, String> {
        let shape: [usize; D] = self.shape.clone().try_into().map_err(|v: Vec<usize>| {
            format!("tensor rank mismatch: expected {D}-D, got {}D ({v:?})", v.len())
        })?;
        let bytes = self.as_bytes()?;
        decode_tensor_from_bytes(bytes, self.precision, shape, device)
    }
}

/// Zero-copy tensor views for one tensor inside an expert slot, across all stored
/// precision tiers (`<= source_native`).
#[derive(Debug, Clone)]
pub struct ExpertTensorView {
    pub name: String,
    pub shape: Vec<usize>,
    pub source_native: Precision,
    pub tiers: BTreeMap<Precision, ZeroCopySlice>,
}

impl ExpertTensorView {
    /// Return the zero-copy view at `precision`, or fall back to the highest
    /// available tier `<= source_native` if `precision` is `None`.
    #[must_use]
    pub fn tier(&self, precision: Option<Precision>) -> Option<&ZeroCopySlice> {
        match precision {
            Some(p) => self.tiers.get(&p),
            None => self
                .tiers
                .get(&self.source_native)
                .or_else(|| self.tiers.values().next_back()),
        }
    }
}

/// One expert entry `(layer, expert_id)` inside a buddy-packed ragged
/// $2^a / 2^a + 2^b$ [`ExpertBank`].
#[derive(Debug, Clone)]
pub struct ExpertSlot {
    pub layer: usize,
    pub expert_id: usize,
    pub width: ExpertWidth,
    /// Exact power-of-2 tile decomposition `(high, low)` where `high + low == width.get()`.
    pub tiles: (usize, usize),
    /// Zero-copy `mmap` views for every tensor owned by this expert at `layer`.
    pub tensors: Vec<ExpertTensorView>,
}

impl ExpertSlot {
    /// Whether this expert is active at `self.layer` (`width > 0`).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.width.get() > 0
    }
}

/// Buddy-packed ragged $2^a / 2^a + 2^b$ expert bank for a [`V2SubMoE`].
#[derive(Debug, Clone)]
pub struct ExpertBank {
    pub layers: Vec<Vec<ExpertSlot>>,
}

impl ExpertBank {
    /// Number of layers in this bank.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Number of routed expert slots per layer.
    #[must_use]
    pub fn num_experts(&self) -> usize {
        self.layers.first().map_or(0, Vec::len)
    }

    /// Retrieve slot `(layer, expert_id)`.
    #[must_use]
    pub fn slot(&self, layer: usize, expert_id: usize) -> Option<&ExpertSlot> {
        self.layers.get(layer)?.get(expert_id)
    }

    /// Number of active (`width > 0`) experts in `layer`.
    #[must_use]
    pub fn active_experts(&self, layer: usize) -> usize {
        self.layers
            .get(layer)
            .map_or(0, |row| row.iter().filter(|s| s.is_active()).count())
    }

    /// Total neuron/unit count summed across all layers and experts.
    #[must_use]
    pub fn total_units(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|row| row.iter())
            .map(|s| s.width.get())
            .sum()
    }
}

/// Universal kind-less structural `SubMoE` runtime node.
#[derive(Debug, Clone)]
pub struct V2SubMoE {
    pub id: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub route_rate: RouteRate,
    pub op_graph: Vec<Op>,
    pub router: RouterSpec,
    pub blocks: Vec<AdaptiveBlock>,
    /// Zero-copy `mmap` router weight views, one per entry in `blocks`.
    pub router_weights: Vec<ZeroCopySlice>,
    pub expert_bank: ExpertBank,
    pub state_spec: StateSpec,
    pub alignment_anchor: AlignmentAnchor,
    pub anchor_basis: ZeroCopySlice,
    pub curve_metadata: CurveSection,
}

impl V2SubMoE {
    /// Find the adaptive routing block covering `layer`.
    #[must_use]
    pub fn block_for_layer(&self, layer: usize) -> Option<usize> {
        self.blocks
            .iter()
            .position(|b| layer >= b.start_layer && layer < b.end_layer)
    }

    /// Select the top-`k` expert indices for `input` using `self.router`.
    ///
    /// - `RouterSpec::Linear`: computes `r_e · x` over the zero-copy router weight
    ///   matrix `[expert_count, in_dim]` and returns the `top_k` highest-scoring
    ///   expert indices in descending score order.
    /// - `RouterSpec::DiscreteIndex`: maps integer indices in `input[0]` directly
    ///   to `idx % expert_count`.
    ///
    /// # Errors
    /// Returns an error if dimensions, block index, or router weights are invalid.
    pub fn route_top_k(
        &self,
        input: &[f32],
        block_idx: usize,
        top_k: usize,
    ) -> Result<Vec<usize>, String> {
        if top_k == 0 {
            return Ok(Vec::new());
        }
        match self.router {
            RouterSpec::Linear { in_dim, expert_count, .. } => {
                if input.len() != in_dim {
                    return Err(format!(
                        "SubMoE '{}' router input length {} != in_dim {in_dim}",
                        self.id,
                        input.len()
                    ));
                }
                let rw = self.router_weights.get(block_idx).ok_or_else(|| {
                    format!(
                        "SubMoE '{}' has no router weight for block {block_idx}",
                        self.id
                    )
                })?;
                let weights = rw.to_f32_vec()?;
                let expected = expert_count.checked_mul(in_dim).ok_or("router size overflow")?;
                if weights.len() != expected {
                    return Err(format!(
                        "SubMoE '{}' router weight length {} != {expert_count} * {in_dim}",
                        self.id,
                        weights.len()
                    ));
                }
                let mut scores: Vec<(usize, f32)> = (0..expert_count)
                    .map(|e| {
                        let row = &weights[e * in_dim..(e + 1) * in_dim];
                        let dot: f32 = row.iter().zip(input).map(|(&w, &x)| w * x).sum();
                        (e, dot)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let k = top_k.min(expert_count);
                Ok(scores.into_iter().take(k).map(|(idx, _)| idx).collect())
            }
            RouterSpec::DiscreteIndex { table_size, expert_count } => {
                if input.is_empty() {
                    return Err(format!(
                        "SubMoE '{}' discrete router requires at least one index",
                        self.id
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let raw_idx = input[0].max(0.0) as usize;
                if raw_idx >= table_size {
                    return Err(format!(
                        "SubMoE '{}' discrete index {raw_idx} >= table_size {table_size}",
                        self.id
                    ));
                }
                Ok(vec![raw_idx % expert_count])
            }
        }
    }

    /// Structurally execute `self.op_graph` at `layer` over `input` by routing to
    /// `top_k` active experts and summing their unscaled outputs (weight `1.0` per
    /// active expert when `selection_only = true`).
    ///
    /// Zero semantic `kind` tags are consulted: execution is driven purely by
    /// `self.op_graph` and the expert's zero-copy tensors.
    ///
    /// # Errors
    /// Returns an error if `layer`, `input`, routing, or any op fails.
    pub fn execute_layer_f32(
        &self,
        layer: usize,
        input: &[f32],
        top_k: usize,
    ) -> Result<Vec<f32>, String> {
        let block_idx = self.block_for_layer(layer).unwrap_or(0);
        let chosen = self.route_top_k(input, block_idx, top_k)?;
        let mut acc = vec![0.0f32; self.out_dim];
        for expert_id in chosen {
            let Some(slot) = self.expert_bank.slot(layer, expert_id) else {
                continue;
            };
            if !slot.is_active() {
                continue;
            }
            let out = run_op_graph_f32(&self.op_graph, slot, input)?;
            if out.len() != self.out_dim {
                return Err(format!(
                    "SubMoE '{}' expert ({layer}, {expert_id}) produced {} elements, expected out_dim {}",
                    self.id,
                    out.len(),
                    self.out_dim
                ));
            }
            for (dst, src) in acc.iter_mut().zip(out) {
                *dst += src;
            }
        }
        Ok(acc)
    }

    /// Execute `layer` on a batched Burn 2D tensor `[batch, in_dim] -> [batch, out_dim]`.
    ///
    /// # Errors
    /// Returns an error if tensor extraction or structural layer execution fails.
    pub fn execute_layer_tensor(
        &self,
        layer: usize,
        input: Tensor<2>,
        top_k: usize,
        device: &Device,
    ) -> Result<Tensor<2>, String> {
        let [batch, in_dim] = input.dims();
        let flat = input
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| format!("failed to read input tensor: {e:?}"))?;
        let mut out = Vec::with_capacity(batch * self.out_dim);
        for row in flat.chunks_exact(in_dim) {
            out.extend(self.execute_layer_f32(layer, row, top_k)?);
        }
        Ok(Tensor::from_data(TensorData::new(out, [batch, self.out_dim]), device))
    }
}

fn run_op_graph_f32(
    ops: &[Op],
    slot: &ExpertSlot,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    let mut state = input.to_vec();
    let mut tensor_cursor = 0usize;

    for op in ops {
        match op {
            Op::Linear { bias, .. } => {
                let weight_view = slot.tensors.get(tensor_cursor).ok_or_else(|| {
                    format!(
                        "expert ({}, {}) missing linear weight at tensor index {tensor_cursor}",
                        slot.layer, slot.expert_id
                    )
                })?;
                tensor_cursor += 1;
                let w_slice = weight_view.tier(None).ok_or_else(|| {
                    format!("expert tensor '{}' has no stored precision tier", weight_view.name)
                })?;
                if weight_view.shape.len() != 2 {
                    return Err(format!(
                        "linear weight '{}' expected 2D shape [out, in], got {:?}",
                        weight_view.name, weight_view.shape
                    ));
                }
                let out_dim = weight_view.shape[0];
                let in_dim = weight_view.shape[1];
                if state.len() != in_dim {
                    return Err(format!(
                        "linear weight '{}' expects in_dim {in_dim}, got {}",
                        weight_view.name,
                        state.len()
                    ));
                }
                let w = w_slice.to_f32_vec()?;
                let mut next = vec![0.0f32; out_dim];
                for (o, dst) in next.iter_mut().enumerate() {
                    let row = &w[o * in_dim..(o + 1) * in_dim];
                    *dst = row.iter().zip(&state).map(|(&a, &b)| a * b).sum();
                }
                if *bias {
                    let bias_view = slot.tensors.get(tensor_cursor).ok_or_else(|| {
                        format!(
                            "expert ({}, {}) missing linear bias at tensor index {tensor_cursor}",
                            slot.layer, slot.expert_id
                        )
                    })?;
                    tensor_cursor += 1;
                    let b_slice = bias_view.tier(None).ok_or_else(|| {
                        format!("bias tensor '{}' has no stored precision tier", bias_view.name)
                    })?;
                    let b = b_slice.to_f32_vec()?;
                    if b.len() != out_dim {
                        return Err(format!(
                            "linear bias '{}' length {} != out_dim {out_dim}",
                            bias_view.name,
                            b.len()
                        ));
                    }
                    for (dst, bv) in next.iter_mut().zip(b) {
                        *dst += bv;
                    }
                }
                state = next;
            }
            Op::Activation { name } => {
                for v in &mut state {
                    *v = apply_activation(*name, *v);
                }
            }
            Op::Norm { kind, eps_bits } => {
                let eps = f32::from_bits(*eps_bits);
                let norm_view = slot.tensors.get(tensor_cursor).ok_or_else(|| {
                    format!(
                        "expert ({}, {}) missing norm weight at tensor index {tensor_cursor}",
                        slot.layer, slot.expert_id
                    )
                })?;
                tensor_cursor += 1;
                let w = norm_view
                    .tier(None)
                    .ok_or_else(|| format!("norm tensor '{}' has no tier", norm_view.name))?
                    .to_f32_vec()?;
                state = apply_norm_f32(*kind, eps, &w, &state)?;
            }
            Op::Elementwise { name } => match name {
                ElementwiseKind::Add => {
                    for (a, &b) in state.iter_mut().zip(input.iter()) {
                        *a += b;
                    }
                }
                ElementwiseKind::Mul => {
                    for (a, &b) in state.iter_mut().zip(input.iter()) {
                        *a *= b;
                    }
                }
                ElementwiseKind::SoftCap => {
                    const CAP: f32 = 30.0;
                    for v in &mut state {
                        *v = CAP * (*v / CAP).tanh();
                    }
                }
            },
            Op::Reshape { .. } => {
                // Flat row representation is preserved across rank-only reshapes.
            }
            Op::Lookup { ndim } => {
                let table_view = slot.tensors.get(tensor_cursor).ok_or_else(|| {
                    format!(
                        "expert ({}, {}) missing lookup table at tensor index {tensor_cursor}",
                        slot.layer, slot.expert_id
                    )
                })?;
                tensor_cursor += 1;
                let slice = table_view
                    .tier(None)
                    .ok_or_else(|| format!("lookup tensor '{}' has no tier", table_view.name))?;
                let lookup = V2Lookup {
                    name: table_view.name.clone(),
                    ndim: *ndim,
                    shape: table_view.shape.clone(),
                    data: slice.clone(),
                };
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let indices: Vec<usize> = state.iter().map(|&v| v.max(0.0) as usize).collect();
                state = lookup.gather_f32(&indices)?;
            }
            Op::Attention { .. } | Op::Conv1d { .. } | Op::Recurrence { .. } => {
                return Err(format!(
                    "structural scalar interpreter does not directly execute {op:?}; dispatch via stateful block runner"
                ));
            }
        }
    }
    Ok(state)
}

fn apply_activation(kind: ActivationKind, x: f32) -> f32 {
    match kind {
        ActivationKind::Silu => x / (1.0 + (-x).exp()),
        ActivationKind::Gelu | ActivationKind::GeluTanh => {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
        }
        ActivationKind::Relu => x.max(0.0),
        ActivationKind::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        ActivationKind::Tanh => x.tanh(),
        ActivationKind::Snake => x + x.sin().powi(2),
        ActivationKind::Linear => x,
    }
}

fn apply_norm_f32(
    kind: NormKind,
    eps: f32,
    weight: &[f32],
    input: &[f32],
) -> Result<Vec<f32>, String> {
    if weight.len() != input.len() {
        return Err(format!(
            "norm weight length {} != input length {}",
            weight.len(),
            input.len()
        ));
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    #[allow(clippy::cast_precision_loss)]
    let n = input.len() as f32;
    match kind {
        NormKind::Rms => {
            let ms: f32 = input.iter().map(|&x| x * x).sum::<f32>() / n;
            let inv = 1.0 / (ms + eps).sqrt();
            Ok(input
                .iter()
                .zip(weight)
                .map(|(&x, &w)| x * inv * w)
                .collect())
        }
        NormKind::Layer | NormKind::AdaIn => {
            let mean: f32 = input.iter().sum::<f32>() / n;
            let var: f32 = input.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + eps).sqrt();
            Ok(input
                .iter()
                .zip(weight)
                .map(|(&x, &w)| (x - mean) * inv * w)
                .collect())
        }
    }
}

/// Canonical skeleton normalization node (1D gain vector).
#[derive(Debug, Clone)]
pub struct V2Norm {
    pub name: String,
    pub kind: NormKind,
    pub eps: f32,
    pub weight: ZeroCopySlice,
}

impl V2Norm {
    /// Apply this norm to `input`.
    ///
    /// # Errors
    /// Returns an error if the weight cannot be decoded or lengths mismatch.
    pub fn apply_f32(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        let w = self.weight.to_f32_vec()?;
        apply_norm_f32(self.kind, self.eps, &w, input)
    }
}

/// Generalized $N$-dimensional indexed lookup table (`TensorRole::Lookup { ndim }`):
/// covers 2D token/pos/type embeddings, 3D per-layer embeddings, and arbitrary
/// $N$-D indexed tables with zero semantic `kind` tags.
#[derive(Debug, Clone)]
pub struct V2Lookup {
    pub name: String,
    pub ndim: usize,
    pub shape: Vec<usize>,
    pub data: ZeroCopySlice,
}

impl V2Lookup {
    /// Gather the trailing slice addressed by prefix `indices` (`1 <= indices.len() < self.ndim`).
    ///
    /// For example:
    /// - 2D `[vocab, dim]` with `&[token_id]` -> `[dim]`
    /// - 3D `[vocab, layers, dim]` with `&[token_id, layer]` -> `[dim]`
    /// - 4D `[d0, d1, d2, d3]` with `&[i0, i1, i2]` -> `[d3]`
    ///
    /// # Errors
    /// Returns an error if `indices` is empty, `>= self.ndim`, or out of bounds.
    pub fn gather_f32(&self, indices: &[usize]) -> Result<Vec<f32>, String> {
        if indices.is_empty() || indices.len() >= self.ndim {
            return Err(format!(
                "lookup '{}' (ndim={}) requires 1..{} prefix indices, got {}",
                self.name,
                self.ndim,
                self.ndim,
                indices.len()
            ));
        }
        if self.shape.len() != self.ndim {
            return Err(format!(
                "lookup '{}' shape {:?} does not match ndim {}",
                self.name, self.shape, self.ndim
            ));
        }
        let mut flat_prefix = 0usize;
        for (axis, &idx) in indices.iter().enumerate() {
            let dim = self.shape[axis];
            if idx >= dim {
                return Err(format!(
                    "lookup '{}' axis {axis} index {idx} out of bounds (dim {dim})",
                    self.name
                ));
            }
            flat_prefix = flat_prefix * dim + idx;
        }
        let row_elems: usize = self.shape[indices.len()..].iter().copied().product();
        let all = self.data.to_f32_vec()?;
        let start = flat_prefix
            .checked_mul(row_elems)
            .ok_or("lookup offset overflow")?;
        let end = start
            .checked_add(row_elems)
            .ok_or("lookup end overflow")?;
        if end > all.len() {
            return Err(format!(
                "lookup '{}' slice [{start}..{end}) exceeds table length {}",
                self.name,
                all.len()
            ));
        }
        Ok(all[start..end].to_vec())
    }

    /// Gather the trailing slice addressed by `indices` as a 1D Burn [`Tensor`] on `device`.
    ///
    /// # Errors
    /// Returns an error if [`Self::gather_f32`] fails.
    pub fn gather_tensor(&self, indices: &[usize], device: &Device) -> Result<Tensor<1>, String> {
        let vals = self.gather_f32(indices)?;
        let len = vals.len();
        Ok(Tensor::from_data(TensorData::new(vals, [len]), device))
    }
}

/// Complete kind-less `.mummu` v2 runtime graph backed by a zero-copy `mmap`
/// [`MummuFile`].
pub struct V2Graph {
    file: Arc<MummuFile>,
    pub model_name: String,
    pub execution_order: Vec<String>,
    pub sub_moes: Vec<V2SubMoE>,
    pub norms: Vec<V2Norm>,
    pub lookups: Vec<V2Lookup>,
    pub tokenizer: TokenizerBlock,
    pub sources: Arc<Sources>,
    pub device: Device,
}

impl std::fmt::Debug for V2Graph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V2Graph")
            .field("model_name", &self.model_name)
            .field("execution_order", &self.execution_order)
            .field("sub_moes", &self.sub_moes.len())
            .field("norms", &self.norms.len())
            .field("lookups", &self.lookups.len())
            .finish()
    }
}

impl V2Graph {
    /// Open, validate, and build a kind-less [`V2Graph`] from a single-file
    /// `.mummu` v2 artifact via zero-copy `mmap`.
    ///
    /// Enforces:
    /// - Magic `MUMMU\0\0\0` and format version `2` (refuses v1 / GGUF / safetensors)
    /// - 4 KiB page alignment on the payload region and page-aligned blobs
    /// - Full SHA-256 `content_id` verification over `(manifest || payload)`
    /// - Required `CurveSection` on every `SubMoE`
    /// - Native-plus-lower-only precision tiers (forbids redundant up-cast blobs)
    /// - Strict MoE-only execution (refuses dense models: 0 routed experts or unrouted FFN)
    ///
    /// # Errors
    /// Returns a clear diagnostic error message if any invariant fails.
    pub fn open(path: &Path, device: &Device) -> Result<Self, String> {
        if path.is_dir() {
            return Err(format!(
                "'{}' is a directory: legacy v1 directory packs and checkpoint directories are not supported; open a single-file `.mummu` v2 model instead",
                path.display()
            ));
        }
        let file = MummuFile::open(path).map_err(|e| {
            format!(
                "failed to open `.mummu` v2 file '{}' (expected magic {:?}, version {FORMAT_VERSION}): {e}",
                path.display(),
                std::str::from_utf8(&MAGIC[..5]).unwrap_or("MUMMU")
            )
        })?;
        file.verify_checksum().map_err(|e| {
            format!(
                "SHA-256 content_id verification failed for '{}': {e}",
                path.display()
            )
        })?;
        Self::from_file(Arc::new(file), device)
    }

    /// Build a kind-less [`V2Graph`] from an already-opened [`MummuFile`].
    ///
    /// # Errors
    /// Returns a descriptive error if the file violates v2 alignment, precision,
    /// curve, or strict MoE-only invariants.
    pub fn from_file(file: Arc<MummuFile>, device: &Device) -> Result<Self, String> {
        let hdr = file.header();
        if hdr.version != FORMAT_VERSION {
            return Err(format!(
                "unsupported `.mummu` version {} (expected v{FORMAT_VERSION})",
                hdr.version
            ));
        }
        if !hdr.payload_offset.is_multiple_of(PAGE_ALIGN) {
            return Err(format!(
                "payload offset {} is not 4 KiB page-aligned",
                hdr.payload_offset
            ));
        }

        let manifest = file.manifest();
        if manifest.topology.sub_moes.is_empty() {
            return Err(format!(
                "model '{}' has no SubMoE nodes: dense models and empty graphs are refused (only routed MoE^2 models run in `.mummu` v2)",
                manifest.model_name
            ));
        }

        // Index manifest tensors by name and validate native-plus-lower-only precision tiers
        // plus 4 KiB page alignment for page-sized blobs.
        let mut tensor_map: HashMap<&str, &TensorEntry> =
            HashMap::with_capacity(manifest.tensors.len());
        for entry in &manifest.tensors {
            if entry.tiers.is_empty() {
                return Err(format!("tensor '{}' has no stored precision tiers", entry.name));
            }
            for (&prec, &span) in &entry.tiers {
                prec.check_not_upcast(entry.source_native).map_err(|e| {
                    format!("tensor '{}' violates native-plus-lower-only precision rule: {e}", entry.name)
                })?;
                if span.len >= PAGE_ALIGN && !span.offset.is_multiple_of(PAGE_ALIGN) {
                    return Err(format!(
                        "tensor '{}' ({prec:?}) span offset {} is not 4 KiB page-aligned",
                        entry.name, span.offset
                    ));
                }
            }
            tensor_map.insert(entry.name.as_str(), entry);
        }

        let mut sub_moes = Vec::with_capacity(manifest.topology.sub_moes.len());
        for sub in &manifest.topology.sub_moes {
            sub_moes.push(build_sub_moe(&file, sub, &tensor_map, &manifest.model_name)?);
        }

        let mut norms = Vec::new();
        for norm_name in &manifest.topology.norm_tensors {
            let entry = tensor_map.get(norm_name.as_str()).ok_or_else(|| {
                format!("skeleton norm tensor '{norm_name}' missing from manifest")
            })?;
            if entry.role != TensorRole::Norm {
                return Err(format!(
                    "skeleton norm tensor '{norm_name}' has role {:?}, expected Norm",
                    entry.role
                ));
            }
            let (prec, span) = native_or_highest_tier(entry)?;
            norms.push(V2Norm {
                name: entry.name.clone(),
                kind: NormKind::Rms,
                eps: 1e-5,
                weight: ZeroCopySlice {
                    file: Arc::clone(&file),
                    span,
                    precision: prec,
                    shape: entry.shape.clone(),
                },
            });
        }

        let mut lookups = Vec::new();
        for entry in &manifest.tensors {
            if let TensorRole::Lookup { ndim } = entry.role {
                if ndim < 2 {
                    return Err(format!(
                        "lookup tensor '{}' must have ndim >= 2, got {ndim}",
                        entry.name
                    ));
                }
                if entry.shape.len() != ndim {
                    return Err(format!(
                        "lookup tensor '{}' shape {:?} does not match declared ndim {ndim}",
                        entry.name, entry.shape
                    ));
                }
                let (prec, span) = native_or_highest_tier(entry)?;
                lookups.push(V2Lookup {
                    name: entry.name.clone(),
                    ndim,
                    shape: entry.shape.clone(),
                    data: ZeroCopySlice {
                        file: Arc::clone(&file),
                        span,
                        precision: prec,
                        shape: entry.shape.clone(),
                    },
                });
            }
        }

        let sources = Arc::new(Sources::from_mummu(Arc::clone(&file), HashMap::new()));

        Ok(Self {
            model_name: manifest.model_name.clone(),
            execution_order: manifest.topology.execution_order.clone(),
            sub_moes,
            norms,
            lookups,
            tokenizer: manifest.topology.tokenizer.clone(),
            sources,
            device: device.clone(),
            file,
        })
    }

    /// Underlying zero-copy `mmap` [`MummuFile`].
    #[must_use]
    pub const fn file(&self) -> &Arc<MummuFile> {
        &self.file
    }

    /// Verified SHA-256 content ID of this `.mummu` v2 file.
    #[must_use]
    pub fn content_id(&self) -> [u8; 32] {
        self.file.header().content_id
    }

    /// Look up a `SubMoE` node by its structural `id`.
    #[must_use]
    pub fn sub_moe(&self, id: &str) -> Option<&V2SubMoE> {
        self.sub_moes.iter().find(|s| s.id == id)
    }

    /// Look up a canonical skeleton norm by tensor name.
    #[must_use]
    pub fn norm(&self, name: &str) -> Option<&V2Norm> {
        self.norms.iter().find(|n| n.name == name)
    }

    /// Look up a generalized $N$-D lookup table by tensor name.
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<&V2Lookup> {
        self.lookups.iter().find(|l| l.name == name)
    }

    /// Zero-copy [`Sources`] handle backing multi-precision reads.
    #[must_use]
    pub const fn sources(&self) -> &Arc<Sources> {
        &self.sources
    }

    /// Build a lightweight [`Graph`] shell carrying this model's metadata and
    /// [`Sources`] handle for lifecycle integration with [`crate::disk::Stored`].
    #[must_use]
    pub(crate) fn shell_graph(&self) -> Graph {
        let hidden = self.sub_moes.first().map_or(0, |s| s.in_dim);
        let vocab = self
            .lookups
            .iter()
            .find(|l| l.ndim == 2)
            .and_then(|l| l.shape.first().copied())
            .unwrap_or(0);
        let mut g = Graph::new(Modality::CausalLm, hidden, vocab, self.tokenizer.eos_ids.clone());
        g.sources = Some(Arc::clone(&self.sources));
        g
    }
}

/// Encoder–decoder composition built from two standard kind-less [`V2Graph`]s
/// with zero special-case encoder/decoder wrapper types.
#[derive(Debug)]
pub struct V2Pair {
    pub encoder: V2Graph,
    pub decoder: V2Graph,
}

impl V2Pair {
    /// Open an encoder–decoder pair from two standard `.mummu` v2 files.
    ///
    /// # Errors
    /// Returns an error if either file fails `.mummu` v2 loading or validation.
    pub fn open(encoder_path: &Path, decoder_path: &Path, device: &Device) -> Result<Self, String> {
        let encoder = V2Graph::open(encoder_path, device)
            .map_err(|e| format!("encoder `.mummu` v2 load failed: {e}"))?;
        let decoder = V2Graph::open(decoder_path, device)
            .map_err(|e| format!("decoder `.mummu` v2 load failed: {e}"))?;
        Ok(Self { encoder, decoder })
    }

    /// Compose two already-loaded [`V2Graph`]s into an encoder–decoder pair.
    #[must_use]
    pub const fn from_graphs(encoder: V2Graph, decoder: V2Graph) -> Self {
        Self { encoder, decoder }
    }
}

/// Canonical `.mummu` v2 entry point: open a single-file `.mummu` v2 model via
/// zero-copy `mmap`.
///
/// # Errors
/// Returns a clear error if the file is not `.mummu` v2, fails SHA-256 or 4 KiB
/// alignment checks, lacks required curve metadata, or is a dense model.
pub fn open_mummu(path: &Path, device: &Device) -> Result<V2Graph, String> {
    V2Graph::open(path, device)
}

/// Canonical `.mummu` v2 encoder–decoder entry point: open two standard `.mummu`
/// v2 graphs as a [`V2Pair`].
///
/// # Errors
/// Returns an error if either graph fails `.mummu` v2 loading or validation.
pub fn open_mummu_pair(
    encoder_path: &Path,
    decoder_path: &Path,
    device: &Device,
) -> Result<V2Pair, String> {
    V2Pair::open(encoder_path, decoder_path, device)
}

fn native_or_highest_tier(entry: &TensorEntry) -> Result<(Precision, ByteSpan), String> {
    if let Some(&span) = entry.tiers.get(&entry.source_native) {
        return Ok((entry.source_native, span));
    }
    entry
        .tiers
        .iter()
        .next_back()
        .map(|(&p, &s)| (p, s))
        .ok_or_else(|| format!("tensor '{}' has no stored precision tiers", entry.name))
}

fn build_sub_moe(
    file: &Arc<MummuFile>,
    sub: &SubMoE,
    tensors: &HashMap<&str, &TensorEntry>,
    model_name: &str,
) -> Result<V2SubMoE, String> {
    sub.validate()?;

    // Strict MoE-only gate: refuse dense models (0 routed experts or unrouted FFN).
    let expert_count = match sub.router {
        RouterSpec::Linear { expert_count, .. } => {
            if expert_count < 2 {
                return Err(format!(
                    "model '{model_name}' SubMoE '{}' is a dense/unrouted FFN ({expert_count} routed experts); only routed MoE^2 models with >= 2 experts run here",
                    sub.id
                ));
            }
            if sub.blocks.is_empty() {
                return Err(format!(
                    "model '{model_name}' SubMoE '{}' is unrouted (no adaptive routing blocks)",
                    sub.id
                ));
            }
            expert_count
        }
        RouterSpec::DiscreteIndex { expert_count, table_size } => {
            if expert_count == 0 || table_size == 0 {
                return Err(format!(
                    "model '{model_name}' SubMoE '{}' is a dense/empty discrete router (expert_count={expert_count}, table_size={table_size})",
                    sub.id
                ));
            }
            expert_count
        }
    };

    if sub.expert_tensors.len() != sub.expert_widths.len() {
        return Err(format!(
            "SubMoE '{}' expert_tensors layer count {} != expert_widths layer count {}",
            sub.id,
            sub.expert_tensors.len(),
            sub.expert_widths.len()
        ));
    }

    let mut router_weights = Vec::with_capacity(sub.blocks.len());
    for block in &sub.blocks {
        let entry = tensors.get(block.router_tensor.as_str()).ok_or_else(|| {
            format!(
                "SubMoE '{}' router tensor '{}' missing from manifest",
                sub.id, block.router_tensor
            )
        })?;
        let (prec, span) = native_or_highest_tier(entry)?;
        router_weights.push(ZeroCopySlice {
            file: Arc::clone(file),
            span,
            precision: prec,
            shape: entry.shape.clone(),
        });
    }

    let mut layers = Vec::with_capacity(sub.expert_widths.len());
    for (layer_idx, (widths, layer_tensors)) in sub
        .expert_widths
        .iter()
        .zip(&sub.expert_tensors)
        .enumerate()
    {
        if layer_tensors.len() != expert_count {
            return Err(format!(
                "SubMoE '{}' layer {layer_idx} has {} expert tensor lists, expected {expert_count}",
                sub.id,
                layer_tensors.len()
            ));
        }
        let mut active_in_layer = 0usize;
        let mut slots = Vec::with_capacity(expert_count);
        for (expert_id, (&width, tensor_names)) in widths.iter().zip(layer_tensors).enumerate() {
            if !ExpertWidth::is_valid(width.get()) {
                return Err(format!(
                    "SubMoE '{}' layer {layer_idx} expert {expert_id} has invalid ragged width {} (must be 0 or 2^a / 2^a + 2^b)",
                    sub.id,
                    width.get()
                ));
            }
            if width.get() > 0 {
                active_in_layer += 1;
            }
            let mut views = Vec::with_capacity(tensor_names.len());
            for name in tensor_names {
                let entry = tensors.get(name.as_str()).ok_or_else(|| {
                    format!(
                        "SubMoE '{}' expert ({layer_idx}, {expert_id}) tensor '{name}' missing from manifest",
                        sub.id
                    )
                })?;
                let mut tier_slices = BTreeMap::new();
                for (&prec, &span) in &entry.tiers {
                    tier_slices.insert(
                        prec,
                        ZeroCopySlice {
                            file: Arc::clone(file),
                            span,
                            precision: prec,
                            shape: entry.shape.clone(),
                        },
                    );
                }
                views.push(ExpertTensorView {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                    source_native: entry.source_native,
                    tiers: tier_slices,
                });
            }
            slots.push(ExpertSlot {
                layer: layer_idx,
                expert_id,
                width,
                tiles: width.tiles(),
                tensors: views,
            });
        }
        if active_in_layer == 0 {
            return Err(format!(
                "SubMoE '{}' layer {layer_idx} has 0 active routed experts",
                sub.id
            ));
        }
        layers.push(slots);
    }

    let anchor_basis = ZeroCopySlice {
        file: Arc::clone(file),
        span: sub.alignment_anchor.basis_span,
        precision: Precision::F32,
        shape: vec![sub.alignment_anchor.basis_dim],
    };

    Ok(V2SubMoE {
        id: sub.id.clone(),
        in_dim: sub.in_dim,
        out_dim: sub.out_dim,
        route_rate: sub.route_rate,
        op_graph: sub.op_graph.clone(),
        router: sub.router.clone(),
        blocks: sub.blocks.clone(),
        router_weights,
        expert_bank: ExpertBank { layers },
        state_spec: sub.state_spec.clone(),
        alignment_anchor: sub.alignment_anchor.clone(),
        anchor_basis,
        curve_metadata: sub.curve.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use mummu_format::{
        AdjustLevel, CouplingHint, CurveFamily, CurveMissEntry, GraphTopology, Manifest,
        MummuWriter,
    };

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_mummu_path(label: &str) -> PathBuf {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mummu-v2-test-{}-{label}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir.join("model.mummu")
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_sample_v2_model(path: &Path, name: &str) {
        let mut writer = MummuWriter::new();

        // Router weight [3 experts, 4 in_dim]:
        // expert 0 prefers +x[0], expert 1 prefers +x[1], expert 2 prefers +x[2].
        let router_w = vec![
            1.0, 0.0, 0.0, 0.0, // expert 0
            0.0, 1.0, 0.0, 0.0, // expert 1
            0.0, 0.0, 1.0, 0.0, // expert 2
        ];
        let h_router = writer.push_blob(f32_bytes(&router_w), false);

        // Layer 0 ragged widths: e0 = 6 (4+2), e1 = 4 (4+0), e2 = 0 (SKIP).
        // e0_l0_up [6, 4], e0_l0_down [4, 6]
        let e0_l0_up: Vec<f32> = (0..24).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        let e0_l0_down: Vec<f32> = (0..24).map(|i| if i % 7 == 0 { 1.0 } else { 0.0 }).collect();
        let h_e0_l0_up = writer.push_blob(f32_bytes(&e0_l0_up), true);
        let h_e0_l0_down = writer.push_blob(f32_bytes(&e0_l0_down), false);

        // e1_l0_up [4, 4] (identity), e1_l0_down [4, 4] (2 * identity)
        let e1_l0_up = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let e1_l0_down = vec![
            2.0, 0.0, 0.0, 0.0,
            0.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0,
            0.0, 0.0, 0.0, 2.0,
        ];
        let h_e1_l0_up = writer.push_blob(f32_bytes(&e1_l0_up), false);
        let h_e1_l0_down = writer.push_blob(f32_bytes(&e1_l0_down), false);

        // Layer 1 ragged widths: e0 = 48 (32+16), e1 = 24 (16+8), e2 = 8 (8+0).
        let h_e0_l1_up = writer.push_blob(f32_bytes(&vec![0.1; 48 * 4]), true);
        let h_e0_l1_down = writer.push_blob(f32_bytes(&vec![0.1; 4 * 48]), true);
        let h_e1_l1_up = writer.push_blob(f32_bytes(&vec![0.2; 24 * 4]), false);
        let h_e1_l1_down = writer.push_blob(f32_bytes(&vec![0.2; 4 * 24]), false);
        let h_e2_l1_up = writer.push_blob(f32_bytes(&vec![0.3; 8 * 4]), false);
        let h_e2_l1_down = writer.push_blob(f32_bytes(&vec![0.3; 4 * 8]), false);

        // Also store a lower precision tier (F16) alongside F32 for e1_l0_up to test multi-tier.
        let e1_l0_up_f16: Vec<u8> = e1_l0_up
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let h_e1_l0_up_f16 = writer.push_blob(e1_l0_up_f16, false);

        // Canonical 1D norm weight [4].
        let h_norm = writer.push_blob(f32_bytes(&[1.0, 2.0, 3.0, 4.0]), false);

        // 2D token embedding lookup [4, 3].
        let emb_2d: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let h_emb_2d = writer.push_blob(f32_bytes(&emb_2d), false);

        // 3D per-layer embedding lookup [3, 2, 4].
        let ple_3d: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5).collect();
        let h_ple_3d = writer.push_blob(f32_bytes(&ple_3d), false);

        // 4D generalized lookup table [2, 2, 2, 3].
        let nd_4d: Vec<f32> = (0..24).map(|i| (i as f32) + 100.0).collect();
        let h_nd_4d = writer.push_blob(f32_bytes(&nd_4d), false);

        // Alignment anchor basis (8 f32s).
        let h_anchor = writer.push_blob(f32_bytes(&[0.5; 8]), false);

        writer
            .write_to(path, |at| {
                let mut mk_f32 = |name: &str, role: TensorRole, shape: Vec<usize>, h| {
                    let mut tiers = BTreeMap::new();
                    tiers.insert(Precision::F32, at(h));
                    TensorEntry {
                        name: name.into(),
                        role,
                        shape,
                        source_native: Precision::F32,
                        tiers,
                    }
                };
                let mut e1_up_tiers = BTreeMap::new();
                e1_up_tiers.insert(Precision::F32, at(h_e1_l0_up));
                e1_up_tiers.insert(Precision::F16, at(h_e1_l0_up_f16));

                let sub = SubMoE {
                    id: "sub_0".into(),
                    in_dim: 4,
                    out_dim: 4,
                    route_rate: RouteRate::Token,
                    op_graph: vec![
                        Op::Linear { in_dim: 4, out_dim: 4, bias: false },
                        Op::Activation { name: ActivationKind::Relu },
                        Op::Linear { in_dim: 4, out_dim: 4, bias: false },
                    ],
                    router: RouterSpec::Linear { in_dim: 4, expert_count: 3, selection_only: true },
                    state_spec: StateSpec::Stateless,
                    blocks: vec![AdaptiveBlock {
                        start_layer: 0,
                        end_layer: 2,
                        router_tensor: "router_0".into(),
                    }],
                    expert_widths: vec![
                        vec![
                            ExpertWidth::new(6).unwrap(),
                            ExpertWidth::new(4).unwrap(),
                            ExpertWidth::SKIP,
                        ],
                        vec![
                            ExpertWidth::new(48).unwrap(),
                            ExpertWidth::new(24).unwrap(),
                            ExpertWidth::new(8).unwrap(),
                        ],
                    ],
                    expert_tensors: vec![
                        vec![
                            vec!["e0_l0_up".into(), "e0_l0_down".into()],
                            vec!["e1_l0_up".into(), "e1_l0_down".into()],
                            vec![],
                        ],
                        vec![
                            vec!["e0_l1_up".into(), "e0_l1_down".into()],
                            vec!["e1_l1_up".into(), "e1_l1_down".into()],
                            vec!["e2_l1_up".into(), "e2_l1_down".into()],
                        ],
                    ],
                    alignment_anchor: AlignmentAnchor {
                        probe_set_id: mummu_format::canonical_v1_id(),
                        basis_dim: 8,
                        basis_span: at(h_anchor),
                    },
                    curve: CurveSection {
                        family: CurveFamily::CubicHermite,
                        tangent_dim: 4,
                        hierarchy: vec![
                            CurveMissEntry {
                                expert_id: 2,
                                worst_miss: 0.01,
                                unit_count: 8,
                                native_bytes: 256,
                                tangent_summary: vec![0.1; 4],
                            },
                            CurveMissEntry {
                                expert_id: 1,
                                worst_miss: 0.05,
                                unit_count: 28,
                                native_bytes: 1024,
                                tangent_summary: vec![0.2; 4],
                            },
                            CurveMissEntry {
                                expert_id: 0,
                                worst_miss: 0.12,
                                unit_count: 54,
                                native_bytes: 2048,
                                tangent_summary: vec![0.3; 4],
                            },
                        ],
                        adjust_levels: vec![AdjustLevel {
                            miss_threshold: 0.05,
                            deltas: Vec::new(),
                        }],
                        coupling_hints: vec![CouplingHint {
                            from_sub_moe: "sub_0".into(),
                            to_sub_moe: "sub_0".into(),
                            strength: 0.5,
                        }],
                    },
                };

                Manifest {
                    version: FORMAT_VERSION,
                    model_name: name.into(),
                    topology: GraphTopology {
                        execution_order: vec!["norm_0".into(), "sub_0".into()],
                        sub_moes: vec![sub],
                        norm_tensors: vec!["norm_0".into()],
                        tokenizer: TokenizerBlock {
                            tokenizer_json: "{}".into(),
                            bos_id: Some(1),
                            eos_ids: vec![2],
                            chat_template: None,
                        },
                    },
                    tensors: vec![
                        mk_f32("router_0", TensorRole::Router, vec![3, 4], h_router),
                        mk_f32("e0_l0_up", TensorRole::ExpertWeight, vec![6, 4], h_e0_l0_up),
                        mk_f32("e0_l0_down", TensorRole::ExpertWeight, vec![4, 6], h_e0_l0_down),
                        TensorEntry {
                            name: "e1_l0_up".into(),
                            role: TensorRole::ExpertWeight,
                            shape: vec![4, 4],
                            source_native: Precision::F32,
                            tiers: e1_up_tiers,
                        },
                        mk_f32("e1_l0_down", TensorRole::ExpertWeight, vec![4, 4], h_e1_l0_down),
                        mk_f32("e0_l1_up", TensorRole::ExpertWeight, vec![48, 4], h_e0_l1_up),
                        mk_f32("e0_l1_down", TensorRole::ExpertWeight, vec![4, 48], h_e0_l1_down),
                        mk_f32("e1_l1_up", TensorRole::ExpertWeight, vec![24, 4], h_e1_l1_up),
                        mk_f32("e1_l1_down", TensorRole::ExpertWeight, vec![4, 24], h_e1_l1_down),
                        mk_f32("e2_l1_up", TensorRole::ExpertWeight, vec![8, 4], h_e2_l1_up),
                        mk_f32("e2_l1_down", TensorRole::ExpertWeight, vec![4, 8], h_e2_l1_down),
                        mk_f32("norm_0", TensorRole::Norm, vec![4], h_norm),
                        mk_f32("tok_emb", TensorRole::Lookup { ndim: 2 }, vec![4, 3], h_emb_2d),
                        mk_f32("ple_emb", TensorRole::Lookup { ndim: 3 }, vec![3, 2, 4], h_ple_3d),
                        mk_f32("nd_table", TensorRole::Lookup { ndim: 4 }, vec![2, 2, 2, 3], h_nd_4d),
                    ],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .expect("write sample v2 .mummu");
    }

    #[test]
    fn open_v2_verifies_alignment_sha256_ragged_bank_and_executes_sub_moe() {
        let path = temp_mummu_path("full");
        write_sample_v2_model(&path, "toy-v2");
        let dev = crate::backend::cpu_device();

        let graph = open_mummu(&path, &dev).expect("open_mummu succeeds");
        assert_eq!(graph.model_name, "toy-v2");
        assert_eq!(graph.file().header().version, FORMAT_VERSION);
        assert_eq!(graph.file().header().payload_offset % PAGE_ALIGN, 0);
        assert_ne!(graph.content_id(), [0u8; 32]);

        // Ragged 2^a / 2^a + 2^b expert bank verification.
        let sub = graph.sub_moe("sub_0").expect("sub_0 present");
        assert_eq!(sub.expert_bank.num_layers(), 2);
        assert_eq!(sub.expert_bank.num_experts(), 3);
        assert_eq!(sub.expert_bank.active_experts(0), 2); // e2 is SKIP
        assert_eq!(sub.expert_bank.active_experts(1), 3);
        assert_eq!(sub.expert_bank.slot(0, 0).unwrap().tiles, (4, 2)); // 6 = 4 + 2
        assert_eq!(sub.expert_bank.slot(0, 2).unwrap().tiles, (0, 0)); // SKIP
        assert_eq!(sub.expert_bank.slot(1, 0).unwrap().tiles, (32, 16)); // 48 = 32 + 16
        assert_eq!(sub.expert_bank.slot(1, 1).unwrap().tiles, (16, 8)); // 24 = 16 + 8
        assert_eq!(sub.expert_bank.slot(1, 2).unwrap().tiles, (8, 0)); // 8 = 8 + 0
        assert!(sub.expert_bank.slot(0, 0).unwrap().tensors[0].tier(Some(Precision::F32)).unwrap().is_page_aligned());

        // Structural SubMoE execution: input activates expert 1 (identity -> relu -> 2*identity).
        let input = [0.0f32, 3.0, -1.0, 2.0];
        let chosen = sub.route_top_k(&input, 0, 1).expect("route");
        assert_eq!(chosen, vec![1]);
        let out = sub.execute_layer_f32(0, &input, 1).expect("execute layer");
        assert_eq!(out, vec![0.0, 6.0, 0.0, 4.0]);

        // Batched Burn tensor execution.
        let t_in = Tensor::<2>::from_data(TensorData::new(input.to_vec(), [1, 4]), &dev);
        let t_out = sub
            .execute_layer_tensor(0, t_in, 1, &dev)
            .expect("tensor exec")
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(t_out, vec![0.0, 6.0, 0.0, 4.0]);

        // Canonical norm verification.
        let norm = graph.norm("norm_0").expect("norm_0 present");
        let normed = norm.apply_f32(&[2.0, 2.0, 2.0, 2.0]).expect("rms norm");
        for (i, &val) in normed.iter().enumerate() {
            let expected = (i + 1) as f32;
            assert!((val - expected).abs() < 1e-4, "norm[{i}]: {val} vs {expected}");
        }

        // Stored::open_mummu & Pack::open entry points.
        let stored = crate::disk::Stored::open_mummu(&path, &dev).expect("Stored::open_mummu");
        assert_eq!(stored.v2().unwrap().model_name, "toy-v2");
        let pack = crate::pack::Pack::open(&path).expect("Pack::open v2");
        assert_eq!(pack.manifest.model_name, "toy-v2");
        assert_eq!(pack.tensor_bytes("e1_l0_up", Precision::F16).unwrap().len(), 32);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn generalized_nd_lookup_gather_2d_3d_4d() {
        let path = temp_mummu_path("lookup");
        write_sample_v2_model(&path, "lookup-v2");
        let dev = crate::backend::cpu_device();

        let graph = open_mummu(&path, &dev).expect("open");

        // 2D token embedding [4, 3]: row 2 -> [6.0, 7.0, 8.0]
        let tok = graph.lookup("tok_emb").expect("2D lookup");
        assert_eq!(tok.gather_f32(&[2]).unwrap(), vec![6.0, 7.0, 8.0]);

        // 3D per-layer embedding [3, 2, 4]: (tok=2, layer=1) -> flat index 2*2+1 = 5 -> elems [20..24] * 0.5
        let ple = graph.lookup("ple_emb").expect("3D lookup");
        assert_eq!(ple.gather_f32(&[2, 1]).unwrap(), vec![10.0, 10.5, 11.0, 11.5]);
        // Partial prefix gather on 3D table: (tok=0) -> all 2*4 = 8 values.
        assert_eq!(ple.gather_f32(&[0]).unwrap().len(), 8);

        // 4D generalized lookup [2, 2, 2, 3]: (1, 0, 1) -> flat prefix 5 -> [115.0, 116.0, 117.0]
        let nd4 = graph.lookup("nd_table").expect("4D lookup");
        let gathered = nd4.gather_tensor(&[1, 0, 1], &dev).unwrap();
        assert_eq!(
            gathered.into_data().try_to_vec::<f32>().unwrap(),
            vec![115.0, 116.0, 117.0]
        );
        assert!(nd4.gather_f32(&[2, 0, 0]).is_err());

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn encoder_decoder_pair_composes_two_standard_v2_graphs() {
        let enc_path = temp_mummu_path("enc");
        let dec_path = temp_mummu_path("dec");
        write_sample_v2_model(&enc_path, "whisper-enc-v2");
        write_sample_v2_model(&dec_path, "whisper-dec-v2");
        let dev = crate::backend::cpu_device();

        let pair = open_mummu_pair(&enc_path, &dec_path, &dev).expect("open_mummu_pair");
        assert_eq!(pair.encoder.model_name, "whisper-enc-v2");
        assert_eq!(pair.decoder.model_name, "whisper-dec-v2");
        assert_ne!(pair.encoder.content_id(), pair.decoder.content_id());

        let _ = std::fs::remove_dir_all(enc_path.parent().unwrap());
        let _ = std::fs::remove_dir_all(dec_path.parent().unwrap());
    }

    #[test]
    fn sources_zero_copy_reads_from_mummu_file() {
        let path = temp_mummu_path("sources");
        write_sample_v2_model(&path, "sources-v2");
        let dev = crate::backend::cpu_device();
        let file = Arc::new(MummuFile::open(&path).expect("open"));

        let param_id = burn::module::ParamId::new();
        let mut params = HashMap::new();
        params.insert(param_id, "e1_l0_up".to_string());
        let sources = Sources::from_mummu(file, params);

        assert!(sources.has(&param_id));
        assert!(sources.has_experts());
        assert_eq!(sources.bytes(&param_id, super::super::source::EXACT, &dev), Some(64));
        let t = sources
            .read::<2>(&param_id, super::super::source::EXACT, [4, 4], &dev)
            .expect("present")
            .expect("decoded");
        assert_eq!(t.dims(), [4, 4]);

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn refuses_corrupted_non_v2_and_dense_models() {
        let dev = crate::backend::cpu_device();

        // 1. Refuse legacy directory pack.
        let dir_err = open_mummu(&std::env::temp_dir(), &dev).expect_err("dir refused");
        assert!(dir_err.contains(".mummu"), "{dir_err}");

        // 2. Refuse non-v2 / bad magic file.
        let bad_magic = temp_mummu_path("bad-magic");
        std::fs::write(&bad_magic, b"GGUF\x03\x00\x00\x00not-mummu-v2-padding-bytes-01234567890123456789012345678901234567890123456789").unwrap();
        let magic_err = open_mummu(&bad_magic, &dev).expect_err("non-v2 refused");
        assert!(magic_err.contains("MUMMU"), "{magic_err}");
        let _ = std::fs::remove_dir_all(bad_magic.parent().unwrap());

        // 3. Refuse corrupted payload (SHA-256 mismatch).
        let corrupt = temp_mummu_path("corrupt");
        write_sample_v2_model(&corrupt, "corrupt-v2");
        let mut bytes = std::fs::read(&corrupt).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&corrupt, bytes).unwrap();
        let sha_err = open_mummu(&corrupt, &dev).expect_err("corrupted refused");
        assert!(sha_err.contains("SHA-256"), "{sha_err}");
        let _ = std::fs::remove_dir_all(corrupt.parent().unwrap());

        // 4. Refuse dense model (1-expert unrouted linear FFN).
        let dense_path = temp_mummu_path("dense");
        let mut writer = MummuWriter::new();
        let h_w = writer.push_blob(f32_bytes(&[1.0; 16]), false);
        let h_r = writer.push_blob(f32_bytes(&[1.0; 4]), false);
        let h_a = writer.push_blob(f32_bytes(&[0.5; 4]), false);
        writer
            .write_to(&dense_path, |at| {
                let mut wt = BTreeMap::new();
                wt.insert(Precision::F32, at(h_w));
                let mut rt = BTreeMap::new();
                rt.insert(Precision::F32, at(h_r));
                Manifest {
                    version: FORMAT_VERSION,
                    model_name: "dense-ffn".into(),
                    topology: GraphTopology {
                        execution_order: vec!["dense_0".into()],
                        sub_moes: vec![SubMoE {
                            id: "dense_0".into(),
                            in_dim: 4,
                            out_dim: 4,
                            route_rate: RouteRate::Token,
                            op_graph: vec![Op::Linear { in_dim: 4, out_dim: 4, bias: false }],
                            router: RouterSpec::Linear { in_dim: 4, expert_count: 1, selection_only: true },
                            state_spec: StateSpec::Stateless,
                            blocks: vec![AdaptiveBlock {
                                start_layer: 0,
                                end_layer: 1,
                                router_tensor: "r0".into(),
                            }],
                            expert_widths: vec![vec![ExpertWidth::new(4).unwrap()]],
                            expert_tensors: vec![vec![vec!["w0".into()]]],
                            alignment_anchor: AlignmentAnchor {
                                probe_set_id: mummu_format::canonical_v1_id(),
                                basis_dim: 4,
                                basis_span: at(h_a),
                            },
                            curve: CurveSection {
                                family: CurveFamily::CubicHermite,
                                tangent_dim: 2,
                                hierarchy: vec![CurveMissEntry {
                                    expert_id: 0,
                                    worst_miss: 0.1,
                                    unit_count: 4,
                                    native_bytes: 64,
                                    tangent_summary: vec![0.1, 0.2],
                                }],
                                adjust_levels: vec![AdjustLevel {
                                    miss_threshold: 0.0,
                                    deltas: Vec::new(),
                                }],
                                coupling_hints: Vec::new(),
                            },
                        }],
                        norm_tensors: Vec::new(),
                        tokenizer: TokenizerBlock {
                            tokenizer_json: String::new(),
                            bos_id: None,
                            eos_ids: Vec::new(),
                            chat_template: None,
                        },
                    },
                    tensors: vec![
                        TensorEntry {
                            name: "w0".into(),
                            role: TensorRole::ExpertWeight,
                            shape: vec![4, 4],
                            source_native: Precision::F32,
                            tiers: wt,
                        },
                        TensorEntry {
                            name: "r0".into(),
                            role: TensorRole::Router,
                            shape: vec![1, 4],
                            source_native: Precision::F32,
                            tiers: rt,
                        },
                    ],
                    capsules: Vec::new(),
                    overlays: Vec::new(),
                }
            })
            .expect("write dense test artifact");
        let dense_err = open_mummu(&dense_path, &dev).expect_err("dense model must be refused");
        assert!(dense_err.contains("dense") || dense_err.contains("unrouted"), "{dense_err}");
        let _ = std::fs::remove_dir_all(dense_path.parent().unwrap());
    }
}
