//! The Qwen3-VL vision tower: a `ViT` plus the `qwen3vl_merger` projector,
//! loaded from the companion `mmproj-*.gguf` and producing embeddings in the
//! language model's hidden space.
//!
//! **Where the weights come from.** llama.cpp-style VLM packaging splits the
//! model in two: the language model in the main GGUF, the vision tower in a
//! separate `mmproj` file under `general.architecture = "clip"`. Loading one
//! without the other is the normal state — mummu served the 27B as a
//! text-only model for weeks — so the tower is optional and loaded lazily,
//! the first time a request actually carries an image.
//!
//! **What the checkpoint says.** The geometry is read from the file rather
//! than hardcoded, and anything this module cannot honour is refused loudly
//! at load time instead of being approximated. That matters more here than
//! in most places: a vision tower with a subtly wrong patch order or
//! position interpolation does not error, it produces embeddings that are
//! merely *wrong*, and the language model then describes a meal that was
//! never in the photo. There is no downstream check that catches it.
//!
//! Qwen3.8-27B's tower, for orientation: 27 blocks, hidden 1152, 16 heads
//! (`head_dim` 72), FFN 4304, patch 16, reference image 768 (a 48x48 patch
//! grid), 2x2 spatial merge, GELU, LN eps 1e-6, projecting to 5120.

use burn::tensor::{Device, Tensor, TensorData};
use mummu_num::{f32_from_usize, f64_from_usize, trunc_usize};

use crate::gguf::{GgufFile, GgufValue};
use crate::nn::{Activation, kquant};
use crate::onboard::Graph;

/// Geometry read from an mmproj checkpoint.
#[derive(Debug, Clone)]
pub struct VisionConfig {
    /// Reference square image the position table was trained at.
    pub image_size: usize,
    pub patch: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub blocks: usize,
    pub heads: usize,
    /// Patches folded per side by the projector (2 => 2x2 => 4 per token).
    pub merge: usize,
    pub eps: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Width of the language model's embedding space.
    pub out_dim: usize,
}

impl VisionConfig {
    /// Patches per side in the position table.
    const fn pos_grid(&self) -> usize {
        self.image_size / self.patch
    }

    const fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// Read the geometry, refusing anything this module does not implement.
    ///
    /// # Errors
    ///
    /// Returns a message when `general.architecture` is not `"clip"`, the
    /// projector is not `qwen3vl_merger`, the file has no vision encoder,
    /// any `clip.vision.is_deepstack_layers` flag is set, a required
    /// `clip.vision.*` size key is missing or does not fit a `usize`, the
    /// hidden width is not a multiple of the head count (or a patch/head
    /// count is zero), or `image_size` is not a multiple of `patch_size`.
    pub fn from_gguf(f: &GgufFile) -> Result<Self, String> {
        let arch = f.architecture().unwrap_or_default();
        if arch != "clip" {
            return Err(format!(
                "not an mmproj file: general.architecture is {arch:?}, expected \"clip\""
            ));
        }
        let projector = f
            .get("clip.projector_type")
            .and_then(crate::gguf::GgufValue::as_str)
            .unwrap_or_default();
        if projector != "qwen3vl_merger" {
            return Err(format!(
                "unsupported projector {projector:?} — this build implements \"qwen3vl_merger\""
            ));
        }
        if f.get("clip.has_vision_encoder")
            .and_then(crate::gguf::GgufValue::as_bool)
            != Some(true)
        {
            return Err("mmproj has no vision encoder".into());
        }
        // DeepStack feeds selected ViT layers into the language model at
        // several depths. Qwen3.8-27B's mmproj has it off for every layer,
        // and a checkpoint that turns it on needs code this module does not
        // have — so refuse rather than silently drop the extra features.
        if let Some(flags) = f.get("clip.vision.is_deepstack_layers")
            && let Some(items) = flags.as_array()
            && items.iter().any(|v| v.as_bool() == Some(true))
        {
            return Err(
                "this mmproj enables DeepStack layers, which this build does not implement — \
                 the extra vision features would be silently dropped and the answer would be \
                 about the wrong image"
                    .into(),
            );
        }

        let u = |k: &str| -> Result<usize, String> {
            let v = f
                .get(k)
                .and_then(crate::gguf::GgufValue::as_u64)
                .ok_or_else(|| format!("mmproj is missing {k}"))?;
            usize::try_from(v).map_err(|_| format!("mmproj {k} = {v} does not fit usize"))
        };
        let rgb = |k: &str| -> [f32; 3] {
            f.get(k)
                .and_then(crate::gguf::GgufValue::as_array)
                .map_or([0.5; 3], |a| {
                    let mut out = [0.5f32; 3];
                    for (slot, v) in out.iter_mut().zip(a) {
                        if let Some(x) = v.as_f32() {
                            *slot = x;
                        }
                    }
                    out
                })
        };

        let cfg = Self {
            image_size: u("clip.vision.image_size")?,
            patch: u("clip.vision.patch_size")?,
            hidden: u("clip.vision.embedding_length")?,
            ffn: u("clip.vision.feed_forward_length")?,
            blocks: u("clip.vision.block_count")?,
            heads: u("clip.vision.attention.head_count")?,
            merge: u("clip.vision.spatial_merge_size").unwrap_or(2),
            eps: f64::from(
                f.get("clip.vision.attention.layer_norm_epsilon")
                    .and_then(crate::gguf::GgufValue::as_f32)
                    .unwrap_or(1e-6),
            ),
            mean: rgb("clip.vision.image_mean"),
            std: rgb("clip.vision.image_std"),
            out_dim: u("clip.vision.projection_dim")?,
        };
        if cfg.patch == 0 || cfg.heads == 0 || !cfg.hidden.is_multiple_of(cfg.heads) {
            return Err(format!(
                "inconsistent vision geometry: hidden {} over {} heads, patch {}",
                cfg.hidden, cfg.heads, cfg.patch
            ));
        }
        if !cfg.image_size.is_multiple_of(cfg.patch) {
            return Err(format!(
                "image_size {} is not a multiple of patch {}",
                cfg.image_size, cfg.patch
            ));
        }
        Ok(cfg)
    }
}

/// A 2-D weight as GGUF stores it. GGML's `ne` is fastest-varying first, so
/// a `[in, out]` header describes a row-major `[out, in]` matrix — the usual
/// orientation for `y = x · Wᵀ`.
fn weight_2d(
    f: &GgufFile,
    name: &str,
    out: usize,
    inp: usize,
    device: &Device,
) -> Result<Tensor<2>, String> {
    let data = f
        .read_tensor_f32(name)
        .map_err(|e| format!("{name}: {e:?}"))?;
    if data.len() != out * inp {
        return Err(format!(
            "{name}: expected {out}x{inp} = {} values, got {}",
            out * inp,
            data.len()
        ));
    }
    Ok(Tensor::<2>::from_data(TensorData::new(data, [out, inp]), device))
}

fn vector(f: &GgufFile, name: &str, n: usize, device: &Device) -> Result<Tensor<1>, String> {
    let data = f
        .read_tensor_f32(name)
        .map_err(|e| format!("{name}: {e:?}"))?;
    if data.len() != n {
        return Err(format!("{name}: expected {n} values, got {}", data.len()));
    }
    Ok(Tensor::<1>::from_data(TensorData::new(data, [n]), device))
}

/// `y = x · Wᵀ + b` for `[tokens, in] · [out, in]ᵀ`.
fn linear(x: Tensor<2>, w: &Tensor<2>, b: &Tensor<1>) -> Tensor<2> {
    let out = w.dims()[0];
    crate::nn::product(x, w.clone().swap_dims(0, 1)) + b.clone().reshape([1, out])
}

/// `from * (1 - w) + to * w`, as two products and a sum.
///
/// Two roundings on purpose: this is the arithmetic the reference bilinear
/// resampler performs, and the position grid it produces was measured
/// against that — a fused form would move the table by an ulp per cell.
const fn lerp(from: f32, to: f32, w: f32) -> f32 {
    let keep = from * (1.0 - w);
    let take = to * w;
    keep + take
}

/// Base for the vision tower's rotary frequencies. Not stored in the
/// checkpoint (`RoPE` has no weights), so it is the architecture's constant.
const VISION_ROPE_THETA: f32 = 10_000.0;

/// 2-D rotary tables for a `gh x gw` patch grid: `[n, head_dim]` cos and
/// sin, in the same row-major patch order the tower is fed in.
///
/// **Why this exists.** The learned table added before the blocks is an
/// *absolute* signal; Qwen3-VL's encoder also rotates queries and keys by
/// each patch's (y, x) inside attention, which is what carries *relative*
/// geometry. Without it the tower aggregates colour and texture correctly
/// and loses spatial structure: measured 2026-09-20, two hot dogs on a
/// plate came back as "a single long strip of nachos" — condiment right,
/// shape and count wrong.
///
/// The head splits in half: the low half rotates by the row, the high half
/// by the column, each laid out as the pairs
/// [`crate::nn::rotate_half`] expects.
fn rope_2d(gh: usize, gw: usize, head_dim: usize, device: &Device) -> [Tensor<3>; 2] {
    let half = head_dim / 2;
    let pairs = half / 2;
    let n = gh * gw;
    let mut cos = vec![0f32; n * head_dim];
    let mut sin = vec![0f32; n * head_dim];
    for y in 0..gh {
        for x in 0..gw {
            let row = (y * gw + x) * head_dim;
            for i in 0..pairs {
                let inv =
                    1.0 / VISION_ROPE_THETA.powf(2.0 * f32_from_usize(i) / f32_from_usize(half));
                let angles = [
                    (0usize, f32_from_usize(y) * inv),
                    (pairs, f32_from_usize(x) * inv),
                ];
                // Layout is [h, w, h, w]: the reference builds
                // `freqs = cat(h_freqs, w_freqs)` — `pairs` of each — and
                // then `emb = cat(freqs, freqs)`, so the second copy sits a
                // whole `half` away, not a `pairs` away.
                //
                // Writing each axis into its own contiguous half instead
                // ([h, h, w, w]) is self-consistent and therefore compiles
                // and answers fluently — while rotating dims 0..half by the
                // ROW that the weights expect to carry the column. Measured
                // 2026-09-20: that made the tower amplify a 0.1% input
                // change into a 12% change in the projected tokens.
                for (base, angle) in angles {
                    let (c, sn) = (angle.cos(), angle.sin());
                    cos[row + base + i] = c;
                    cos[row + half + base + i] = c;
                    sin[row + base + i] = sn;
                    sin[row + half + base + i] = sn;
                }
            }
        }
    }
    [cos, sin].map(|v| Tensor::from_data(TensorData::new(v, [1, n, head_dim]), device))
}

/// One stage's activation, read back to the host by
/// [`VisionTower::forward_staged`].
pub struct Stage {
    pub name: String,
    pub values: Vec<f32>,
}

impl Stage {
    fn capture<const D: usize>(name: String, t: &Tensor<D>) -> Self {
        // A readback failure is reported, not turned into an empty stage: an
        // empty stage makes every cosine `None`, which prints as "n/a" and
        // reads like "not comparable" rather than "broken".
        let values = t
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap_or_else(|e| panic!("vision stage {name}: readback failed: {e:?}"));
        Self { name, values }
    }

    /// Mean, standard deviation, L2 norm and largest magnitude.
    #[must_use]
    pub fn summary(&self) -> (f64, f64, f64, f32) {
        let n = f64_from_usize(self.values.len().max(1));
        let mean = self.values.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = self
            .values
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let l2 = self
            .values
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        let maxabs = self.values.iter().fold(0f32, |m, &v| m.max(v.abs()));
        (mean, var.sqrt(), l2, maxabs)
    }

    /// Cosine similarity with the same stage of another run, or `None` when
    /// the shapes differ (a different grid is a different sequence length,
    /// not a different answer).
    #[must_use]
    pub fn cosine(&self, other: &Self) -> Option<f64> {
        if self.values.len() != other.values.len() || self.values.is_empty() {
            return None;
        }
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&a, &b) in self.values.iter().zip(&other.values) {
            let (a, b) = (f64::from(a), f64::from(b));
            // Two roundings on purpose: the products are formed and then
            // accumulated, so the figure stays comparable across runs that
            // were logged before any fused form existed.
            let ab = a * b;
            dot += ab;
            let aa = a * a;
            na += aa;
            let bb = b * b;
            nb += bb;
        }
        Some(dot / (na.sqrt() * nb.sqrt()).max(1e-12))
    }
}

/// The loaded tower.
pub struct VisionTower {
    pub cfg: VisionConfig,
    /// `[hidden, 3 * patch * patch]` — the two temporal kernels summed; see
    /// [`VisionTower::load`].
    patch_w: Tensor<2>,
    patch_b: Tensor<1>,
    /// `[pos_grid², hidden]`, interpolated per image.
    pos: Tensor<2>,
    /// The layers and the norm after them: patch rows in, side inputs the
    /// cosines and sines of [`rope_2d`].
    layers: Graph,
    /// Folded patches → the language model's rows.
    projector: Projector,
}

/// Folded patches into the language model's rows: a `GELU` between two
/// projections.
struct Projector {
    up: burn::nn::Linear,
    down: burn::nn::Linear,
}

impl Projector {
    /// `[n, d]` → `[n, d']`.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let [n, d] = x.dims();
        let y = crate::nn::linear(&self.down, Activation::Gelu.apply(crate::nn::linear(&self.up, x.reshape([1, n, d]))));
        let out = y.dims()[2];
        y.reshape([n, out])
    }
}

/// A `clip` file's layers as the one builder reads them: their GGUF names in
/// a language model, and metadata to go with them.
fn layers_header(f: &GgufFile, cfg: &VisionConfig) -> GgufFile {
    let size = |v: usize| GgufValue::U64(v as u64);
    let metadata = vec![
        ("general.architecture".to_string(), GgufValue::Str("clip".into())),
        ("clip.rows_given".into(), GgufValue::Bool(true)),
        ("clip.attention.causal".into(), GgufValue::Bool(false)),
        ("clip.feed_forward.activation".into(), GgufValue::Str("gelu".into())),
        ("clip.embedding_length".into(), size(cfg.hidden)),
        ("clip.block_count".into(), size(cfg.blocks)),
        ("clip.attention.head_count".into(), size(cfg.heads)),
        #[allow(clippy::cast_possible_truncation)]
        ("clip.attention.layer_norm_epsilon".into(), GgufValue::F32(cfg.eps as f32)),
    ];
    let named = |n: &str| -> Option<String> {
        if let Some(kind) = n.strip_prefix("v.post_ln.") {
            return Some(format!("output_norm.{kind}"));
        }
        let field = n.strip_prefix("v.")?;
        field.starts_with("blk.").then(|| field.replace(".ln1.", ".attn_norm.").replace(".ln2.", ".ffn_norm.").replace(".attn_out.", ".attn_output."))
    };
    let tensors: Vec<_> = f.tensors.iter().filter_map(|t| Some(crate::gguf::GgufTensorInfo { name: named(&t.name)?, ..t.clone() })).collect();
    GgufFile { path: f.path.clone(), version: f.version, metadata, tensors, alignment: f.alignment, data_offset: f.data_offset, shards: Vec::new() }
}

impl VisionTower {
    /// Load from an mmproj GGUF onto `device`.
    ///
    /// **The two patch kernels.** Qwen3-VL's patch embedding is a 3-D
    /// convolution with temporal extent 2, stored as two 2-D kernels
    /// (`v.patch_embd.weight` and `.weight.1`) for the two frames. A still
    /// image is fed as both frames — that is what the reference
    /// implementations do — so the convolution reduces to `(W₀ + W₁) · patch`
    /// and the two kernels are summed once here rather than per image.
    ///
    /// # Errors
    ///
    /// Returns a message when the file cannot be opened or parsed as GGUF,
    /// when its geometry is refused (see [`VisionConfig::from_gguf`]), or
    /// when any tower weight, bias, norm or projector tensor is missing,
    /// unreadable, or holds a different number of values than the geometry
    /// says it should. The second temporal patch kernel is the one tensor
    /// allowed to be absent.
    pub fn load(path: &std::path::Path, device: &Device) -> Result<Self, String> {
        let f =
            GgufFile::open(path).map_err(|e| format!("open mmproj {}: {e:?}", path.display()))?;
        let cfg = VisionConfig::from_gguf(&f)?;
        let (h, p) = (cfg.hidden, cfg.patch);
        let patch_in = 3 * p * p;

        let w0 = weight_2d(&f, "v.patch_embd.weight", h, patch_in, device)?;
        let patch_w = match weight_2d(&f, "v.patch_embd.weight.1", h, patch_in, device) {
            Ok(w1) => w0 + w1,
            // A tower with temporal extent 1 has only the one kernel.
            Err(_) => w0,
        };
        let patch_b = vector(&f, "v.patch_embd.bias", h, device)?;

        let positions = cfg.pos_grid() * cfg.pos_grid();
        let pos = weight_2d(&f, "v.position_embd.weight", positions, h, device)?;

        let own = layers_header(&f, &cfg);
        // The layers' matrices stay in the file's half precision where it
        // has one, widened only for each product: they are most of the
        // tower, and widening them at load doubled it on the card.
        let layers = crate::onboard::load(&own, &crate::onboard::features::Features::of_tower(&own)?, device, crate::onboard::Options { keep_half: true, ..Default::default() })?;
        let merged = h * cfg.merge * cfg.merge;
        let projection = |n: &str, out: usize| -> Result<burn::nn::Linear, String> {
            // In the file's own form where a kernel runs it, else as floats.
            let name = format!("mm.{n}.weight");
            let own = f.tensor(&name).and_then(|t| crate::nn::kquant::Kind::of(t.dtype)).filter(|_| kquant::supported(device));
            let blocks = own.zip(f.tensor_blocks(&name).map_err(|e| e.to_string())?).and_then(|(kind, b)| kquant::KQuantWeight::new(kind, out, merged, b));
            // Half precision kept as the layers keep it; the patch kernel
            // and the position table stay floats (small, and the patch
            // kernels are summed).
            let half = f.tensor(&name).and_then(|t| match t.dtype {
                crate::gguf::GgmlType::F16 => Some(burn::tensor::DType::F16),
                crate::gguf::GgmlType::BF16 => Some(burn::tensor::DType::BF16),
                _ => None,
            });
            let weight = match (blocks, half) {
                (Some(w), _) => kquant::param(w, device, &crate::auto::file_id(&f.path)),
                (None, Some(dtype)) => {
                    let raw = f.read_tensor_raw(&name).map_err(|e| format!("{name}: {e:?}"))?;
                    if raw.len() != out * merged * 2 {
                        return Err(format!("{name}: {} bytes for {out}x{merged} half values", raw.len()));
                    }
                    let data = TensorData::from_bytes_vec(raw, [out, merged], dtype);
                    burn::module::Param::from_tensor(Tensor::<2>::from_data(data, (device, dtype)).swap_dims(0, 1))
                }
                (None, None) => burn::module::Param::from_tensor(weight_2d(&f, &name, out, merged, device)?.swap_dims(0, 1)),
            };
            Ok(burn::nn::Linear { weight, bias: Some(burn::module::Param::from_tensor(vector(&f, &format!("mm.{n}.bias"), out, device)?)) })
        };
        let projector = Projector { up: projection("0", merged)?, down: projection("2", cfg.out_dim)? };
        Ok(Self { cfg, patch_w, patch_b, pos, layers, projector })
    }

    /// Bytes [`Self::load`] puts on `device` for the mmproj at `path`, from
    /// its header alone: what to keep free for a tower that is not there yet.
    /// Blocks a native kernel runs keep their size, half-precision matrices
    /// keep theirs; the rest (biases, norms, the patch kernel, the position
    /// table) becomes floats of the device's own width.
    ///
    /// # Errors
    ///
    /// Returns a message when the file cannot be opened or its geometry is
    /// refused, as [`Self::load`] does.
    pub fn device_bytes(path: &std::path::Path, device: &Device) -> Result<u64, String> {
        use crate::onboard::weights::{device_bytes, float_bytes, native_bytes};
        let f = GgufFile::open(path).map_err(|e| format!("open mmproj {}: {e:?}", path.display()))?;
        let layers = layers_header(&f, &VisionConfig::from_gguf(&f)?);
        let own = f.tensors.iter().filter_map(|t| match t.name.as_str() {
            "mm.0.weight" | "mm.2.weight" => Some(native_bytes(t, device).unwrap_or_else(|| match t.dtype {
                crate::gguf::GgmlType::F16 | crate::gguf::GgmlType::BF16 => t.element_count() * 2,
                _ => float_bytes(t, device),
            })),
            "mm.0.bias" | "mm.2.bias" => Some(float_bytes(t, device)),
            n if n.starts_with("v.patch_embd.") || n.starts_with("v.position_embd.") => Some(float_bytes(t, device)),
            _ => None,
        });
        Ok(layers.tensors.iter().map(|t| device_bytes(t, device, true)).chain(own).sum())
    }

    /// Bilinearly resample the learned `[g, g]` position grid to `[gh, gw]`.
    ///
    /// The table is trained at one resolution (48x48 here) and images arrive
    /// at whatever the client sent, so every grid but the reference one needs
    /// this. Done on the host in f32: it is a few hundred KiB and once per
    /// image, against a `ViT` that is about to run 27 blocks.
    fn positions_for(&self, gh: usize, gw: usize, device: &Device) -> Tensor<2> {
        let grid = self.cfg.pos_grid();
        let hidden = self.cfg.hidden;
        if gh == grid && gw == grid {
            return self.pos.clone();
        }
        let table = self
            .pos
            .clone()
            .into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .expect("position table readback");
        let mut out = vec![0f32; gh * gw * hidden];
        // `align_corners = False`, which is what `F.interpolate` does by
        // default and therefore what the reference resampler does: an output
        // cell maps to the CENTRE of its source footprint, `(i + 0.5) *
        // g / n - 0.5`, not to a corner-anchored fraction.
        //
        // The distinction is not academic. Corner-anchored interpolation
        // agrees closely when the target grid is near the table's native
        // 48x48 and drifts as the scale factor moves away — measured
        // 2026-09-20, the same photo read correctly at 40x50 patches and
        // came back as "three crepes" at 24x32 and "12 tacos" at 50x40.
        let scale = |i: usize, n: usize| -> f32 {
            // Two roundings on purpose (scale, then shift): the reference
            // resampler's arithmetic, kept unfused so the grid it picks is
            // the grid that was measured working.
            let centred = (f32_from_usize(i) + 0.5) * (f32_from_usize(grid) / f32_from_usize(n));
            let src = centred - 0.5;
            src.clamp(0.0, f32_from_usize(grid - 1))
        };
        for y in 0..gh {
            let fy = scale(y, gh);
            let (y0, wy) = (trunc_usize(fy.floor()), fy - fy.floor());
            let y1 = (y0 + 1).min(grid - 1);
            for x in 0..gw {
                let fx = scale(x, gw);
                let (x0, wx) = (trunc_usize(fx.floor()), fx - fx.floor());
                let x1 = (x0 + 1).min(grid - 1);
                let (tl, tr, bl, br) = (
                    (y0 * grid + x0) * hidden,
                    (y0 * grid + x1) * hidden,
                    (y1 * grid + x0) * hidden,
                    (y1 * grid + x1) * hidden,
                );
                let dst = (y * gw + x) * hidden;
                for k in 0..hidden {
                    let top = lerp(table[tl + k], table[tr + k], wx);
                    let bot = lerp(table[bl + k], table[br + k], wx);
                    out[dst + k] = lerp(top, bot, wy);
                }
            }
        }
        Tensor::<2>::from_data(TensorData::new(out, [gh * gw, hidden]), device)
    }

    /// Run the tower over one preprocessed image.
    ///
    /// `patches` is `[gh * gw, 3 * patch * patch]` in row-major patch order
    /// (top-left to bottom-right), each patch laid out channel-major —
    /// `(c, y, x)` — to match how the convolution kernel is stored.
    /// Returns `[gh/merge * gw/merge, out_dim]`: the tokens to splice into
    /// the language model's embedding sequence.
    ///
    /// # Errors
    ///
    /// Returns a message when `gh` or `gw` is not a multiple of the
    /// checkpoint's spatial merge size, since a partial merge block has no
    /// meaning.
    pub fn forward(
        &self,
        patches: Tensor<2>,
        gh: usize,
        gw: usize,
        device: &Device,
    ) -> Result<Tensor<2>, String> {
        self.forward_inner(patches, gh, gw, device, None)
    }

    /// [`Self::forward`], also returning the activation after every stage.
    ///
    /// The encoder's output drifts between near-identical inputs, and the
    /// output alone cannot say *where* the drift enters: 27 blocks, a merge
    /// and a projector are all suspects. Comparing two inputs stage by stage
    /// finds the first stage where they separate, which turns "somewhere in
    /// the tower" into one operation to inspect.
    ///
    /// Every stage is read back to the host, a full device sync each — so
    /// this is a diagnostic path, never the serving one.
    ///
    /// # Errors
    ///
    /// The same as [`Self::forward`]: the patch grid is not a multiple of
    /// the spatial merge size.
    pub fn forward_staged(
        &self,
        patches: Tensor<2>,
        gh: usize,
        gw: usize,
        device: &Device,
    ) -> Result<(Tensor<2>, Vec<Stage>), String> {
        let mut stages = Vec::new();
        let out = self.forward_inner(patches, gh, gw, device, Some(&mut stages))?;
        Ok((out, stages))
    }

    fn forward_inner(
        &self,
        patches: Tensor<2>,
        gh: usize,
        gw: usize,
        device: &Device,
        mut stages: Option<&mut Vec<Stage>>,
    ) -> Result<Tensor<2>, String> {
        let staged = stages.is_some();
        let mut record = |name: String, t: &Tensor<2>| {
            if let Some(s) = stages.as_deref_mut() {
                s.push(Stage::capture(name, t));
            }
        };
        let merge = self.cfg.merge;
        if !gh.is_multiple_of(merge) || !gw.is_multiple_of(merge) {
            return Err(format!(
                "patch grid {gh}x{gw} is not a multiple of the {merge}x{merge} spatial merge"
            ));
        }
        let (n, width) = (gh * gw, self.cfg.hidden);

        let embedded = linear(patches, &self.patch_w, &self.patch_b);
        record("patch_embed".into(), &embedded);
        let x = embedded + self.positions_for(gh, gw, device);
        record("pos_add".into(), &x);
        let turns = rope_2d(gh, gw, self.cfg.head_dim(), device);
        // Every layer's output, when asked for.
        let blocks = std::sync::Mutex::new(Vec::new());
        let seen = |name: &str, y: &Tensor<3>| {
            if let Some(i) = name.strip_prefix("l_out-").and_then(|i| i.parse::<usize>().ok()) {
                blocks.lock().expect("stages").push((i, y.clone()));
            }
        };
        let x = self.layers.encode_with(x.reshape([1, n, width]), &turns, device, staged.then_some(&seen)).reshape([n, width]);
        for (i, y) in blocks.into_inner().expect("stages") {
            record(format!("block_{i:02}"), &y.reshape([n, width]));
        }
        record("post_ln".into(), &x);

        // Spatial merge: fold each m x m block of neighbouring patches into
        // one token by concatenating their features. Row-major patch order
        // makes this a reshape-and-permute rather than a gather.
        let (mh, mw) = (gh / merge, gw / merge);
        let merged = x
            .reshape([mh, merge, mw, merge, width])
            .swap_dims(1, 2)
            .reshape([mh * mw, merge * merge * width]);
        record("merge".into(), &merged);

        let projected = self.projector.forward(merged);
        record("mm2_out".into(), &projected);
        Ok(projected)
    }

    /// How many language-model tokens an image of this patch grid becomes.
    #[must_use]
    pub const fn token_count(&self, gh: usize, gw: usize) -> usize {
        (gh / self.cfg.merge) * (gw / self.cfg.merge)
    }
}

// ---------------------------------------------------------------------------
// Preprocessing
// ---------------------------------------------------------------------------

/// Upper bound on merged image tokens per image.
///
/// Each one costs a position in the language model's context and a slice of
/// prefill. Qwen3-VL will happily take thousands from a big photo; on a 27B
/// decoding at sub-token-per-second that turns a meal snapshot into minutes
/// of prefill before the first word. 512 merged tokens is enough to keep a
/// 4:3 photo at roughly 26x19 cells, which preserves the shape of what is
/// in it; the whole tower measured ~22 s against 0.83 s per decoded token,
/// so the budget belongs on detail, not on prefill thrift.
pub const MAX_IMAGE_TOKENS: usize = 512;

/// Floor on merged tokens per image, for the same reason there is a cap.
///
/// The position table is fitted at one grid; too far below it and the
/// encoder's spatial signal degrades just as it does too far above. 480 is
/// just under the cap, so every image lands in a narrow band around the
/// grid that was measured working, whatever size it arrived at.
pub const MIN_IMAGE_TOKENS: usize = 480;

/// An image, preprocessed into the tower's input.
pub struct Patches {
    /// `[gh * gw, 3 * patch * patch]`, each row one patch in `(c, y, x)`.
    pub data: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl VisionConfig {
    /// The patch grid to resample an image of `(w, h)` onto.
    ///
    /// Both sides land on a multiple of `patch * merge`, because a partial
    /// merge block has no meaning, and the total is capped at
    /// [`MAX_IMAGE_TOKENS`] merged tokens.
    ///
    /// **Both axes scale by the same factor.** An earlier version shrank the
    /// longer side one cell at a time until the budget was met, which
    /// converges on a square: a 1500x1125 photo became a 16x16 grid, and the
    /// model read two hot dogs as "slices stacked in a row" and reported the
    /// image as rotated. Aspect ratio is not cosmetic here — it is most of
    /// what distinguishes one food from another.
    fn grid_for(&self, w: u32, h: u32) -> (usize, usize) {
        let step = self.patch * self.merge;
        // Work in merged cells; the patch grid is this times `merge`.
        let cells = |px: u32| ((px as usize).div_ceil(step)).max(1);
        let (mut mh, mut mw) = (cells(h), cells(w));
        // Scale UP as well as down. The learned position table is trained at
        // one grid (48x48 here) and the encoder reads a grid far from it
        // poorly: measured 2026-09-20 on one photo of two hot dogs, a 40x50
        // patch grid described it correctly and a 24x32 grid called it
        // "three crepes". A small image is therefore enlarged to land near
        // the same working range rather than passed through at its own tiny
        // grid — upsampling invents no detail, but it keeps the position
        // signal in the regime the table was fitted for.
        if mh * mw < MIN_IMAGE_TOKENS {
            let scale = (f64_from_usize(MIN_IMAGE_TOKENS) / f64_from_usize(mh * mw)).sqrt();
            mh = trunc_usize((f64_from_usize(mh) * scale).round()).max(1);
            mw = trunc_usize((f64_from_usize(mw) * scale).round()).max(1);
        }
        if mh * mw > MAX_IMAGE_TOKENS {
            let scale = (f64_from_usize(MAX_IMAGE_TOKENS) / f64_from_usize(mh * mw)).sqrt();
            mh = trunc_usize((f64_from_usize(mh) * scale).floor()).max(1);
            mw = trunc_usize((f64_from_usize(mw) * scale).floor()).max(1);
            // Flooring both can leave budget on the table; spend it on the
            // longer side, which is the one carrying the shape.
            while (mh + 1) * mw <= MAX_IMAGE_TOKENS && mh <= mw {
                mh += 1;
            }
            while mh * (mw + 1) <= MAX_IMAGE_TOKENS && mw <= mh {
                mw += 1;
            }
        }
        (mh * self.merge, mw * self.merge)
    }

    /// Decode `bytes` and lay it out as patches for [`VisionTower::forward`].
    ///
    /// The format is sniffed from the content, never from a filename or a
    /// client-supplied MIME type — those are attacker-controlled on this
    /// path, and `image` is perfectly able to tell a PNG from a JPEG itself.
    ///
    /// # Errors
    ///
    /// Returns a message when `bytes` is not an image the `image` crate can
    /// decode, or when the decoded image has a zero width or height.
    ///
    /// # Panics
    ///
    /// Only on an internal invariant that cannot fail: the resampled pixel
    /// size is converted to `u32` for the `image` crate, and the grid it
    /// derives from is capped at [`MAX_IMAGE_TOKENS`] merged cells.
    pub fn preprocess(&self, bytes: &[u8]) -> Result<Patches, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("could not decode the image: {e}"))?;
        let (w, h) = (img.width(), img.height());
        if w == 0 || h == 0 {
            return Err("image has a zero dimension".into());
        }
        let (grid_h, grid_w) = self.grid_for(w, h);
        let (px_h, px_w) = (grid_h * self.patch, grid_w * self.patch);
        // The grid is capped at `MAX_IMAGE_TOKENS` merged cells per side, so
        // the resampled size is a few thousand pixels at most.
        let to_u32 = |v: usize| u32::try_from(v).expect("resized image coordinate fits u32");

        // Triangle filter: a plain nearest-neighbour resize aliases badly on
        // photographs, and the tower was trained on smoothly resampled input.
        let scaled = image::imageops::resize(
            &img.to_rgb8(),
            to_u32(px_w),
            to_u32(px_h),
            image::imageops::FilterType::Triangle,
        );

        let p = self.patch;
        let mut data = vec![0f32; grid_h * grid_w * 3 * p * p];
        let stride = 3 * p * p;
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                let row = (gy * grid_w + gx) * stride;
                for c in 0..3 {
                    for y in 0..p {
                        for x in 0..p {
                            let px = scaled.get_pixel(to_u32(gx * p + x), to_u32(gy * p + y));
                            // Normalize with the checkpoint's own statistics.
                            let v = f32::from(px.0[c]) / 255.0;
                            data[row + c * p * p + y * p + x] = (v - self.mean[c]) / self.std[c];
                        }
                    }
                }
            }
        }
        let p = Patches {
            data,
            grid_h,
            grid_w,
        };
        // One line per image, because the arithmetic and the behaviour
        // disagree: 900x675 and 1500x1125 compute to the same grid and the
        // same post-resize size, and the model describes them differently.
        // Printing what actually happened — rather than what `grid_for` is
        // believed to do — is the only way to find where they diverge.
        if std::env::var("MUMMU_VISION_TRACE").is_ok_and(|v| v != "0") {
            eprintln!(
                "[mummu] vision trace: in {w}x{h} -> grid {grid_h}x{grid_w} patches \
                 ({} tokens) -> resized {px_w}x{px_h} -> {} floats, {}",
                (grid_h / self.merge) * (grid_w / self.merge),
                p.data.len(),
                p.fingerprint(),
            );
        }
        Ok(p)
    }
}

impl Patches {
    /// A summary of the patch tensor: enough to tell two preprocessings
    /// apart without printing a million floats.
    ///
    /// Deliberately more than a hash. A hash answers "are these the same",
    /// which is the question already known to be interesting; the mean and
    /// the extremes also answer "and if not, how" — a normalization or
    /// channel-order mistake moves the mean, a resampling one moves the
    /// range, and a reordering moves neither.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let n = f64_from_usize(self.data.len().max(1));
        let sum: f64 = self.data.iter().map(|&v| f64::from(v)).sum();
        let mean = sum / n;
        let var = self
            .data
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / n;
        let (lo, hi) = self
            .data
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        // Order-sensitive checksum: two tensors with identical contents in a
        // different patch order must NOT look alike here, since a wrong
        // ordering is one of the live suspects.
        let mut ck: u64 = 0xcbf2_9ce4_8422_2325;
        for (i, &v) in self.data.iter().enumerate() {
            ck ^= u64::from(v.to_bits()).wrapping_mul(i as u64 | 1);
            ck = ck.wrapping_mul(0x0100_0000_01b3);
        }
        format!(
            "mean {mean:+.5} sd {:.5} range [{lo:+.3}, {hi:+.3}] ck {ck:016x}",
            var.sqrt()
        )
    }

    /// Upload as `[grid_h * grid_w, 3 * patch * patch]`.
    #[must_use]
    pub fn to_tensor(&self, device: &Device) -> Tensor<2> {
        let rows = self.grid_h * self.grid_w;
        let cols = self.data.len() / rows;
        Tensor::<2>::from_data(TensorData::new(self.data.clone(), [rows, cols]), device)
    }
}

// ---------------------------------------------------------------------------
// Splicing images into a prompt
// ---------------------------------------------------------------------------

/// How a family spells its image placeholders: a start token, one pad
/// token per merged image row, an end token. The spelling is the model's
/// own, read from its tokenizer — Qwen-VL's was once used for every model,
/// which spliced nothing (or the wrong tokens) for any other family.
///
/// The ids are looked up by name at load time rather than hardcoded: they
/// are tokenizer facts, not architecture facts, and a checkpoint that
/// renumbers them would otherwise splice image rows over whatever text
/// happened to land on the old id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placeholder {
    pub start: &'static str,
    pub pad: &'static str,
    pub end: &'static str,
}

/// The spellings in use, in the order they are tried. A model takes images
/// only when its tokenizer holds one whole set; a partial set is another
/// family's tokens, not this model's.
pub const PLACEHOLDERS: &[Placeholder] = &[
    Placeholder { start: "<|vision_start|>", pad: "<|image_pad|>", end: "<|vision_end|>" },
    Placeholder { start: "<img>", pad: "<IMG_CONTEXT>", end: "</img>" },
    Placeholder { start: "<start_of_image>", pad: "<image_soft_token>", end: "<end_of_image>" },
];

/// The spelling whose whole set `has` answers for, if any.
#[must_use]
pub fn spelling(has: impl Fn(&str) -> bool) -> Option<Placeholder> {
    PLACEHOLDERS.iter().copied().find(|p| has(p.start) && has(p.pad) && has(p.end))
}

/// The placeholder ids this tokenizer uses.
#[derive(Debug, Clone, Copy)]
pub struct VisionTokens {
    pub start: u32,
    pub end: u32,
    pub pad: u32,
    pub spelling: Placeholder,
}

impl VisionTokens {
    /// Resolve the ids of the spelling this tokenizer holds whole.
    ///
    /// # Errors
    ///
    /// Returns a message when no known spelling is whole in it.
    pub fn resolve(tok: &tokenizers::Tokenizer) -> Result<Self, String> {
        let spelling = spelling(|s| tok.token_to_id(s).is_some())
            .ok_or("this tokenizer holds no whole set of image placeholder tokens, so it cannot take images")?;
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| format!("this tokenizer has no {s} token, so it cannot take images"));
        Ok(Self { start: id(spelling.start)?, end: id(spelling.end)?, pad: id(spelling.pad)?, spelling })
    }
}

/// The text that reserves `count` positions for one image, in `spelling`.
///
/// Free rather than a method on [`VisionTokens`] because it is needed
/// *before* the model (and so the tokenizer) is loaded: the number of
/// placeholders depends on the image's patch grid, and the prompt has to
/// carry them before it can be rendered and tokenized. The caller reads
/// the spelling from the model's own token list (see [`spelling`]).
#[must_use]
pub fn placeholder_text(count: usize, spelling: Placeholder) -> String {
    let mut s = String::with_capacity(spelling.start.len() + count * spelling.pad.len() + spelling.end.len());
    s.push_str(spelling.start);
    for _ in 0..count {
        s.push_str(spelling.pad);
    }
    s.push_str(spelling.end);
    s
}

/// Merged token count for a preprocessed image.
#[must_use]
pub const fn token_count(p: &Patches, merge: usize) -> usize {
    (p.grid_h / merge) * (p.grid_w / merge)
}

/// One image's projected tokens, and where they belong in the prompt.
pub struct Placed {
    /// `[count, hidden]` in the language model's embedding space.
    pub rows: Tensor<2>,
    /// Absolute index of the first row in the prompt's token sequence.
    pub at: usize,
}

/// Match each run of `pad` ids in `prompt_ids` to one image's rows, in order.
///
/// Refuses on a mismatch rather than splicing what it can: a prompt whose
/// placeholder count disagrees with the tower's output means the two were
/// built from different assumptions, and the resulting sequence would be
/// silently misaligned — every image row landing one position off reads as
/// a different picture, with no error anywhere.
///
/// # Errors
///
/// Returns a message when the number of placeholder runs in `prompt_ids`
/// differs from the number of `images`, or when a run reserves a different
/// number of positions than the matching image has rows.
pub fn place(prompt_ids: &[u32], pad: u32, images: Vec<Tensor<2>>) -> Result<Vec<Placed>, String> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < prompt_ids.len() {
        if prompt_ids[i] == pad {
            let start = i;
            while i < prompt_ids.len() && prompt_ids[i] == pad {
                i += 1;
            }
            runs.push((start, i - start));
        } else {
            i += 1;
        }
    }
    if runs.len() != images.len() {
        return Err(format!(
            "prompt has {} image placeholder run(s) but {} image(s) were encoded",
            runs.len(),
            images.len()
        ));
    }
    runs.iter()
        .zip(images)
        .map(|(&(at, len), rows)| {
            let n = rows.dims()[0];
            if n != len {
                return Err(format!(
                    "image placeholder run at {at} reserves {len} positions but the vision \
                     tower produced {n} tokens"
                ));
            }
            Ok(Placed { rows, at })
        })
        .collect()
}

/// Overwrite the rows of `x` (`[1, t, hidden]`, covering absolute positions
/// `past..past + t`) that belong to images.
///
/// Called per prefill chunk, so an image that straddles a chunk boundary is
/// spliced in the pieces that land in each — which is why the overlap is
/// computed rather than assumed to be whole.
#[must_use]
pub fn splice(x: Tensor<3>, past: usize, placed: &[Placed]) -> Tensor<3> {
    let [_, t, hidden] = x.dims();
    let mut x = x;
    for p in placed {
        let n = p.rows.dims()[0];
        let (lo, hi) = (p.at.max(past), (p.at + n).min(past + t));
        if lo >= hi {
            continue;
        }
        let src = p
            .rows
            .clone()
            .slice([lo - p.at..hi - p.at, 0..hidden])
            .reshape([1, hi - lo, hidden]);
        x = x.slice_assign([0..1, lo - past..hi - past, 0..hidden], src);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::TestGguf;

    /// An mmproj of two layers, 64 wide, of tensor type `kind` where a row
    /// can be: 1 (F16) or 8 (`Q8_0`).
    fn mmproj(kind: u32) -> (Vec<u8>, u64) {
        let (h, ffn, patch, merged) = (64u64, 128u64, 4u64, 256u64);
        let mut f = TestGguf::new().kv_str("general.architecture", "clip").kv_str("clip.projector_type", "qwen3vl_merger").kv_bool("clip.has_vision_encoder", true);
        for (k, v) in [("image_size", 16), ("patch_size", 4), ("embedding_length", 64), ("feed_forward_length", 128), ("block_count", 2), ("attention.head_count", 2), ("projection_dim", 32)] {
            f = f.kv_u32(&format!("clip.vision.{k}"), v);
        }
        let mut payload: Vec<u8> = Vec::new();
        let mut size = 0;
        let mut add = |f: TestGguf, name: &str, dims: &[u64]| {
            let n = dims.iter().product::<u64>();
            // Convolutions and vectors are never in blocks.
            let kind = if kind == 8 && dims.len() != 2 { 1 } else { kind };
            let bytes = if kind == 8 { n / 32 * 34 } else { 2 * n };
            payload.resize(payload.len().next_multiple_of(32), 0);
            let f = f.tensor(name, dims, kind, payload.len() as u64);
            payload.resize(payload.len() + usize::try_from(bytes).unwrap(), 0);
            size += bytes;
            f
        };
        f = add(f, "v.patch_embd.weight", &[patch, patch, 3, h]);
        f = add(f, "v.patch_embd.weight.1", &[patch, patch, 3, h]);
        f = add(f, "v.patch_embd.bias", &[h]);
        f = add(f, "v.position_embd.weight", &[h, 16]);
        for l in 0..2 {
            for (n, inp, out) in [("attn_qkv", h, 3 * h), ("attn_out", h, h), ("ffn_up", h, ffn), ("ffn_down", ffn, h)] {
                f = add(f, &format!("v.blk.{l}.{n}.weight"), &[inp, out]);
                f = add(f, &format!("v.blk.{l}.{n}.bias"), &[out]);
            }
            for n in ["ln1", "ln2"] {
                f = add(f, &format!("v.blk.{l}.{n}.weight"), &[h]);
                f = add(f, &format!("v.blk.{l}.{n}.bias"), &[h]);
            }
        }
        f = add(f, "v.post_ln.weight", &[h]);
        f = add(f, "v.post_ln.bias", &[h]);
        for (n, out) in [("0", merged), ("2", 32)] {
            f = add(f, &format!("mm.{n}.weight"), &[merged, out]);
            f = add(f, &format!("mm.{n}.bias"), &[out]);
        }
        (f.build_with_payload(&payload), size)
    }

    /// What is kept free for a tower is what its load then holds, whichever
    /// form its file is in.
    #[test]
    fn the_reserve_of_a_tower_is_what_it_loads_as() {
        use crate::onboard::rehome;
        let device = crate::backend::cpu_device();
        let dir = std::env::temp_dir().join(format!("mummu-tower-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (kind, name) in [(1u32, "f16"), (8, "q8")] {
            let path = dir.join(format!("{name}.gguf"));
            let (bytes, stored) = mmproj(kind);
            std::fs::write(&path, bytes).unwrap();
            let tower = VisionTower::load(&path, &device).unwrap();
            let floats = |n: usize| 4 * n as u64;
            let mut held = floats(tower.patch_w.dims().iter().product()) + floats(tower.patch_b.dims()[0]) + floats(tower.pos.dims().iter().product());
            for l in [&tower.projector.up, &tower.projector.down] {
                let w = kquant::site(&l.weight.id).map_or_else(|| l.weight.val().dims().iter().product::<usize>() as u64 * l.weight.val().dtype().size() as u64, |s| s.device_bytes());
                held += w + floats(l.bias.as_ref().unwrap().val().dims()[0]);
            }
            held += rehome::parts(&tower.layers).iter().map(|p| rehome::bytes(&tower.layers, p, &device)).sum::<u64>();
            // The second patch kernel is there until it is added to the first.
            let second = floats(4 * 4 * 3 * 64);
            let reserved = VisionTower::device_bytes(&path, &device).unwrap();
            assert_eq!(reserved, held + second, "{name}");
            // An f16 tower's matrices stay f16: what is held is the file's
            // size plus only the small tensors widened to floats (patch,
            // position, biases, norms), nowhere near twice the file.
            assert!(stored > 0 && (kind != 1 || (stored < reserved && reserved * 2 < 3 * stored)), "{name}: f16 matrices kept half: {reserved} of {stored}");
            if kind == 1 {
                assert_eq!(tower.projector.up.weight.val().dtype(), burn::tensor::DType::F16, "projector kept half");
                // And it still answers: patches in, merged tokens out.
                let patches = Tensor::<2>::zeros([16, 48], &device);
                let out = tower.forward(patches, 4, 4, &device).unwrap();
                assert_eq!(out.dims(), [4, 32]);
                assert!(out.into_data().convert::<f32>().try_into_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn placeholders_are_spelled_as_the_models_own_tokenizer_spells_them() {
        let qwen = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
        assert_eq!(spelling(|t| qwen.contains(&t)).unwrap().pad, "<|image_pad|>");
        let intern = ["<img>", "<IMG_CONTEXT>", "</img>"];
        let found = spelling(|t| intern.contains(&t)).unwrap();
        assert_eq!(placeholder_text(2, found), "<img><IMG_CONTEXT><IMG_CONTEXT></img>");
        // A partial set is no set: two of Qwen's and one of another's.
        assert_eq!(spelling(|t| ["<|vision_start|>", "<|image_pad|>", "</img>"].contains(&t)), None);
        assert_eq!(spelling(|_| false), None);
    }
}
