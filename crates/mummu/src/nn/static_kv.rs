//! Fixed-shape decode state: what a captured decode step replays against.
//!
//! A captured graph ([`burn::tensor::capture`]) replays the exact kernels it
//! recorded, against the exact buffers they touched, with every shape and
//! every scalar baked in. The ordinary decode path cannot be captured: its KV
//! cache grows by a `cat` every token (a new buffer, a new shape), its `RoPE`
//! tables and causal mask are uploaded from the host per step, and its
//! attention spans `past + 1` keys. This module is the same arithmetic laid
//! out so that **nothing a step touches changes shape or address**:
//!
//! - the KV cache is preallocated, `[slots, kv_heads, max_ctx, head_dim]`
//!   per layer, and each step's k/v row is written **in place** with an
//!   index-driven `scatter_nd` assignment — the row index is computed on the device
//!   from a positions buffer, so it moves without the graph changing;
//! - attention spans a fixed **bucket** of `len` keys (`narrow`, a view),
//!   with the keys past each slot's position masked out by a mask built on
//!   the device from the same positions buffer (`-1e4`, as
//!   [`super::causal_mask`]: `exp(-1e4)` is exactly 0 after softmax, f16
//!   included). A graph is captured per bucket; a longer context moves to the
//!   next bucket and captures once more;
//! - `RoPE` rows are gathered from full tables uploaded once.
//!
//! `slots` is the batch: every slot is an independent sequence with its own
//! position, which is what lets one dispatch decode several requests (the
//! batching half of the same change).
//!
//! The only inputs a step reads are two small buffers — the tokens and the
//! positions — which the driver refreshes in place between replays. Every
//! constant the step needs (the tables, the row bases, the key-index ramp)
//! is created here, outside any capture window: an upload inside one is
//! refused by the backend.

use burn::tensor::{DType, Device, IndexingUpdateOp, Int, Tensor, TensorData};

pub use super::attention::AttentionPolicy;
pub use super::rope::YarnConfig;
use super::rope::Rope;

/// Runtime KV-cache storage precision policy, toggleable per layer or per
/// model by auto-tune / the joint optimizer without model-specific switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvPrecision {
    /// Device ambient float precision (`f32` on host/flex, `f16`/`f32` on GPU)
    /// or the active host profile switches in dynamic caches.
    #[default]
    Auto,
    /// Explicit 32-bit float storage (4 bytes/element).
    F32,
    /// Half-precision (`f16`) KV storage (2 bytes/element).
    F16,
    /// 8-bit FP8 E4M3 quantized KV storage with per-head scales (1 byte/element).
    E4M3,
}

impl KvPrecision {
    /// Storage element [`DType`] on `device`.
    #[must_use]
    pub fn dtype(self, device: &Device) -> DType {
        match self {
            Self::Auto => kv_dtype(device),
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::E4M3 => if crate::backend::is_flex(device) { DType::U8 } else { DType::F16 },
        }
    }

    /// Bytes per cached element on `device`.
    #[must_use]
    pub fn bytes_per_elem(self, device: &Device) -> usize {
        dtype_width(self.dtype(device))
    }

    /// Dynamic-cache `(half_from, e4m3_from)` row thresholds for
    /// [`super::kv_append_as`].
    #[must_use]
    pub fn kv_thresholds(self) -> (usize, usize) {
        match self {
            Self::Auto => (crate::flex::switches::kv_half_from(), crate::flex::switches::kv_e4m3_from()),
            Self::F32 => (usize::MAX, usize::MAX),
            Self::F16 => (0, usize::MAX),
            Self::E4M3 => (usize::MAX, 0),
        }
    }
}

/// Geometry of a static decode state.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticKvConfig {
    /// Independent sequences decoded per step.
    pub slots: usize,
    /// Positions each slot can hold (prompt + generation).
    pub max_ctx: usize,
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Leading dims of each head `RoPE` rotates (`head_dim` for a full
    /// rotation; qwen35 rotates a prefix and passes the rest through).
    pub rope: Rope,
    /// A step sees the last so many keys only, its own among them.
    pub window: Option<usize>,
}

/// The smallest bucket, keys.
///
/// Small enough that a short chat attends to few masked keys (the cost of a
/// bucket is its masked tail); buckets above it double (see [`bucket`]).
pub const BUCKET: usize = 256;

/// An input only the ops that stand in for a missing fused kernel read:
/// made at once where those run, and where the fused attention does
/// ([`super::step_gpu::attention_supported`]) by whoever asks after all. Not
/// kept: a step recorded in parts must not find a tensor of another step.
#[derive(Clone)]
pub enum Late<T> {
    Made(T),
    Ask(std::sync::Arc<dyn Fn() -> T + Send + Sync>),
}

impl<T: Clone> Late<T> {
    fn new(now: bool, make: impl Fn() -> T + Send + Sync + 'static) -> Self {
        if now { Self::Made(make()) } else { Self::Ask(std::sync::Arc::new(make)) }
    }

    #[must_use]
    pub fn get(&self) -> T {
        match self {
            Self::Made(t) => t.clone(),
            Self::Ask(make) => make(),
        }
    }
}

/// Per-step tensors every layer shares, derived on the device from the
/// positions buffer (see [`StaticKv::step_inputs`]).
#[derive(Clone)]
pub struct StepInputs {
    /// `RoPE` rows at each slot's position, `[slots, 1, 1, rope_dim]`.
    pub cos: Tensor<4>,
    pub sin: Tensor<4>,
    /// The queries' rows when the model scales them by position
    /// ([`super::QueryTemp`]); `None` turns queries by `cos`/`sin`.
    pub qcos: Option<Tensor<4>>,
    pub qsin: Option<Tensor<4>>,
    /// Flattened cache row each slot's new k/v lands in, `[slots * kv_heads]`.
    pub write_rows: Late<Tensor<1, Int>>,
    /// Additive mask over the bucket, `[slots, 1, 1, len]`: 0 for keys at or
    /// before the slot's position (within the window), `-1e4` for the rest.
    pub mask: Late<Tensor<4>>,
    /// Keys attended this step (the bucket).
    pub len: usize,
    /// Each stepped slot's position, `[slots]`.
    pub positions: Tensor<1, Int>,
    /// `mask` hides exactly the keys past each slot's position (false: a
    /// sparse indexer dropped others too, and only `mask` says which).
    pub causal: bool,
    /// The window, where it can hide a key of the bucket.
    pub window: Option<usize>,
}

/// The preallocated cache and constants of a static decode.
pub struct StaticKv {
    cfg: StaticKvConfig,
    /// Per layer, an entry at `[slots, kv_heads, max_ctx, head_dim]`
    /// (never e4m3: the static cache is the accelerator's shape). An
    /// `Option` so a step can move it out, write it in place (a
    /// uniquely-held buffer), and put it back.
    layers: Vec<super::LayerKv>,
    /// Full `RoPE` tables, `[max_ctx, rope_dim]`.
    cos: Tensor<2>,
    sin: Tensor<2>,
    /// The queries' tables, when they differ from the keys'.
    qcos: Option<Tensor<2>>,
    qsin: Option<Tensor<2>>,
    /// `(slot * kv_heads + h) * max_ctx` for every (slot, head), the flat row
    /// a slot's position offsets.
    row_base: Tensor<1, Int>,
    /// `0..max_ctx` as one row, `[1, max_ctx]` — narrowed to a bucket per step.
    key_index: Tensor<2, Int>,
    /// Float compute/mask dtype for step inputs.
    dtype: DType,
    /// Runtime KV-cache storage precision policy.
    precision: KvPrecision,
}

impl StaticKv {
    /// Allocate the cache (zeroed) and upload the constants using
    /// [`KvPrecision::Auto`].
    ///
    /// # Panics
    ///
    /// When a dimension is zero, `max_ctx` exceeds
    /// [`super::MAX_CONTEXT_TOKENS`], or `rope.dim` is odd or wider than
    /// `head_dim`.
    #[must_use]
    pub fn new(cfg: StaticKvConfig, device: &Device) -> Self {
        Self::new_with_precision(cfg, KvPrecision::Auto, device)
    }

    /// Allocate the cache (zeroed) with an explicit [`KvPrecision`] storage
    /// policy (`Auto`, `F32`, `F16`, or `E4M3`).
    ///
    /// # Panics
    ///
    /// As [`Self::new`].
    #[must_use]
    pub fn new_with_precision(cfg: StaticKvConfig, precision: KvPrecision, device: &Device) -> Self {
        assert!(
            cfg.slots >= 1 && cfg.max_ctx >= 1 && cfg.layers >= 1 && cfg.kv_heads >= 1,
            "StaticKv: degenerate geometry {cfg:?}"
        );
        assert!(
            cfg.max_ctx <= super::MAX_CONTEXT_TOKENS,
            "StaticKv: max_ctx {} exceeds MAX_CONTEXT_TOKENS",
            cfg.max_ctx
        );
        assert!(
            cfg.rope.dim >= 2 && cfg.rope.dim.is_multiple_of(2) && cfg.rope.dim <= cfg.head_dim,
            "StaticKv: rope_dim {} must be even and within head_dim {}",
            cfg.rope.dim,
            cfg.head_dim
        );
        let store_dtype = precision.dtype(device);
        let dtype = match store_dtype {
            DType::U8 => kv_dtype(device),
            d => d,
        };
        let shape = [cfg.slots, cfg.kv_heads, cfg.max_ctx, cfg.head_dim];
        let rows = cfg.slots * cfg.kv_heads;
        let layers = (0..cfg.layers)
            .map(|_| {
                if store_dtype == DType::U8 {
                    let empty = Tensor::<4>::zeros([cfg.slots, cfg.kv_heads, 0, cfg.head_dim], (device, dtype));
                    let kc = Tensor::<4, Int>::zeros(shape, (device, DType::U8));
                    let vc = Tensor::<4, Int>::zeros(shape, (device, DType::U8));
                    Some(super::KvEntry {
                        k: empty.clone(),
                        v: empty,
                        codes: Some((kc, vc)),
                        scales: Some((vec![0.0; rows], vec![0.0; rows])),
                    })
                } else {
                    Some(super::KvEntry::plain(
                        Tensor::<4>::zeros(shape, (device, store_dtype)),
                        Tensor::<4>::zeros(shape, (device, store_dtype)),
                    ))
                }
            })
            .collect();
        // The very tables the dynamic path builds, for every position at
        // once — same formula per position, so the same values.
        let (cos, sin) = cfg.rope.tables(cfg.max_ctx, 0, device);
        let cos = cos.reshape([cfg.max_ctx, cfg.rope.dim]);
        let sin = sin.reshape([cfg.max_ctx, cfg.rope.dim]);
        let (qcos, qsin) = if cfg.rope.query_temp.is_some() {
            let (c, s) = cfg.rope.query_tables(cfg.max_ctx, 0, device);
            (Some(c.reshape([cfg.max_ctx, cfg.rope.dim])), Some(s.reshape([cfg.max_ctx, cfg.rope.dim])))
        } else {
            (None, None)
        };
        let base: Vec<i32> = (0..rows)
            .map(|r| i32::try_from(r * cfg.max_ctx).expect("cache rows fit i32"))
            .collect();
        let int = crate::backend::int_dtype(device);
        let row_base = Tensor::<1, Int>::from_data(TensorData::new(base, [rows]), (device, int));
        let ramp: Vec<i32> = (0..cfg.max_ctx)
            .map(|j| i32::try_from(j).expect("positions fit i32"))
            .collect();
        let key_index =
            Tensor::<1, Int>::from_data(TensorData::new(ramp, [cfg.max_ctx]), (device, int))
                .reshape([1, cfg.max_ctx]);
        Self {
            cfg,
            layers,
            cos,
            sin,
            qcos,
            qsin,
            row_base,
            key_index,
            dtype,
            precision,
        }
    }

    /// The bytes a cache of `cfg` holds on `device` under [`KvPrecision::Auto`]:
    /// keys and values, and the `RoPE` tables.
    #[must_use]
    pub fn bytes(cfg: StaticKvConfig, device: &Device) -> u64 {
        Self::bytes_with_precision(cfg, KvPrecision::Auto, device)
    }

    /// The bytes a cache of `cfg` holds on `device` under `precision`.
    #[must_use]
    pub fn bytes_with_precision(cfg: StaticKvConfig, precision: KvPrecision, device: &Device) -> u64 {
        let kv = [
            2,
            cfg.layers,
            cfg.slots,
            cfg.kv_heads,
            cfg.max_ctx,
            cfg.head_dim,
        ]
        .into_iter()
        .fold(precision.bytes_per_elem(device), usize::saturating_mul);
        let scales = if precision.dtype(device) == DType::U8 {
            2 * cfg.layers * cfg.slots * cfg.kv_heads * 4
        } else {
            0
        };
        let tables = (if cfg.rope.query_temp.is_some() { 4 } else { 2 }) * cfg.max_ctx * cfg.rope.dim * 4;
        kv.saturating_add(scales).saturating_add(tables) as u64
    }

    #[must_use]
    pub const fn config(&self) -> &StaticKvConfig {
        &self.cfg
    }

    /// Active KV-cache precision policy.
    #[must_use]
    pub const fn precision(&self) -> KvPrecision {
        self.precision
    }

    /// The bucket a step needs when the highest position written this step
    /// is `max_pos` (see [`bucket`]).
    ///
    /// # Panics
    ///
    /// When `max_pos` is outside the cache.
    #[must_use]
    pub fn bucket_for(&self, max_pos: usize) -> usize {
        bucket(max_pos, self.cfg.max_ctx)
    }

    /// The per-step tensors, from a `[k]` positions buffer — the first `k`
    /// slots step — for a bucket of `len` keys. Device-side only: safe
    /// inside a capture window.
    ///
    /// # Panics
    ///
    /// When `len` is 0 or past `max_ctx`, or `k` is 0 or more than the
    /// cache's slots.
    #[must_use]
    pub fn step_inputs(&self, positions: &Tensor<1, Int>, len: usize) -> StepInputs {
        self.step_inputs_with_window(positions, len, self.cfg.window)
    }

    /// [`Self::step_inputs`] with an explicit sliding-window override (e.g.
    /// from [`AttentionPolicy::sliding_window`]).
    ///
    /// # Panics
    ///
    /// As [`Self::step_inputs`].
    #[must_use]
    pub fn step_inputs_with_window(
        &self,
        positions: &Tensor<1, Int>,
        len: usize,
        window: Option<usize>,
    ) -> StepInputs {
        let StaticKvConfig {
            kv_heads,
            max_ctx,
            ..
        } = self.cfg;
        let rope_dim = self.cfg.rope.dim;
        assert!(
            len >= 1 && len <= max_ctx,
            "bucket {len} outside 1..={max_ctx}"
        );
        // A step may run the first `slots` of the cache's slots: a batch
        // whose later slots are idle pays only for the ones in use.
        let [slots] = positions.dims();
        assert!(
            slots >= 1 && slots <= self.cfg.slots,
            "positions for {slots} slots, the cache has {}",
            self.cfg.slots
        );
        let cos = self
            .cos
            .clone()
            .select(0, positions.clone())
            .reshape([slots, 1, 1, rope_dim]);
        let sin = self
            .sin
            .clone()
            .select(0, positions.clone())
            .reshape([slots, 1, 1, rope_dim]);
        let row = |t: &Option<Tensor<2>>| t.as_ref().map(|t| t.clone().select(0, positions.clone()).reshape([slots, 1, 1, rope_dim]));
        let (qcos, qsin) = (row(&self.qcos), row(&self.qsin));
        let now = !super::step_gpu::attention_supported(&positions.device(), self.cfg.head_dim, 1, self.dtype);
        let (at, base) = (positions.clone(), self.row_base.clone());
        let write_rows = Late::new(now, move || {
            at.clone()
                .reshape([slots, 1])
                .repeat_dim(1, kv_heads)
                .reshape([slots * kv_heads])
                .add(base.clone().narrow(0, 0, slots * kv_heads))
        });
        let (at, keys, dtype) = (positions.clone(), self.key_index.clone(), self.dtype);
        let window = window.filter(|w| len > *w);
        let mask = Late::new(now, move || {
            let after = keys
                .clone()
                .narrow(1, 0, len)
                .repeat_dim(0, slots)
                .greater(at.clone().reshape([slots, 1]).repeat_dim(1, len));
            let hidden = match window {
                // Behind it: `key + w <= position`.
                Some(w) => {
                    let w = i32::try_from(w).expect("a window under the context fits i32");
                    let keys = keys.clone().narrow(1, 0, len).repeat_dim(0, slots);
                    let reach = at.clone().sub_scalar(w).reshape([slots, 1]).repeat_dim(1, len);
                    after.bool_or(keys.lower_equal(reach))
                }
                None => after,
            };
            hidden.float().cast(dtype).mul_scalar(-1e4).reshape([slots, 1, 1, len])
        });
        StepInputs {
            cos,
            sin,
            qcos,
            qsin,
            write_rows,
            mask,
            len,
            positions: positions.clone(),
            causal: true,
            window,
        }
    }

    /// Reshape to `slots` slots of `max_ctx` positions, keeping the keys and
    /// values of every slot and position both shapes have: new buffers (a
    /// captured graph over the old ones must be dropped first) and the
    /// tables for the new range.
    ///
    /// # Panics
    ///
    /// When `max_ctx` is smaller than the current size, or a layer's pair
    /// is checked out.
    pub fn resize(&mut self, slots: usize, max_ctx: usize) {
        let old = self.cfg.clone();
        assert!(
            max_ctx >= old.max_ctx,
            "resize: {max_ctx} positions is smaller than {}",
            old.max_ctx
        );
        if slots == old.slots && max_ctx == old.max_ctx {
            return;
        }
        let device = self.cos.device();
        let mut bigger = Self::new_with_precision(
            StaticKvConfig {
                slots,
                max_ctx,
                ..old
            },
            self.precision,
            &device,
        );
        let kept = slots.min(old.slots);
        for (pair, room) in self.layers.iter_mut().zip(&mut bigger.layers) {
            let old_entry = pair.take().expect("resize: layer checked out");
            let mut new_entry = room.take().expect("a fresh cache");
            let at = [0..kept, 0..old.kv_heads, 0..old.max_ctx, 0..old.head_dim];
            if let (Some((okc, ovc)), Some((oks, ovs)), Some((nkc, nvc)), Some((nks, nvs))) = (
                old_entry.codes,
                old_entry.scales,
                new_entry.codes.take(),
                new_entry.scales.as_mut(),
            ) {
                let (okc, ovc) = if kept < old.slots {
                    (okc.narrow(0, 0, kept), ovc.narrow(0, 0, kept))
                } else {
                    (okc, ovc)
                };
                new_entry.codes = Some((nkc.slice_assign(at.clone(), okc), nvc.slice_assign(at, ovc)));
                let copy_heads = kept * old.kv_heads;
                nks[..copy_heads].copy_from_slice(&oks[..copy_heads]);
                nvs[..copy_heads].copy_from_slice(&ovs[..copy_heads]);
                *room = Some(new_entry);
            } else {
                let (k, v) = (old_entry.k, old_entry.v);
                let (kb, vb) = (new_entry.k, new_entry.v);
                let (k, v) = if kept < old.slots {
                    (k.narrow(0, 0, kept), v.narrow(0, 0, kept))
                } else {
                    (k, v)
                };
                *room = Some(super::KvEntry::plain(kb.slice_assign(at.clone(), k), vb.slice_assign(at, v)));
            }
        }
        *self = bigger;
    }

    /// Room for `max_ctx` positions in every slot (see [`Self::resize`]).
    ///
    /// # Panics
    ///
    /// As [`Self::resize`].
    pub fn grow(&mut self, max_ctx: usize) {
        self.resize(self.cfg.slots, max_ctx);
    }

    /// Copy slot `from`'s keys and values over slot `to`'s, in place (the
    /// buffers a captured graph recorded stay the ones it reads).
    ///
    /// # Panics
    ///
    /// When a slot is out of range or a layer's pair is checked out.
    pub fn move_slot(&mut self, from: usize, to: usize) {
        let slots = self.cfg.slots;
        assert!(
            from < slots && to < slots,
            "move_slot {from} -> {to} of {slots}"
        );
        if from == to {
            return;
        }
        let kv_heads = self.cfg.kv_heads;
        for pair in &mut self.layers {
            let entry = pair.as_mut().expect("move_slot: layer checked out");
            if let (Some((kc, vc)), Some((ks, vs))) = (entry.codes.as_mut(), entry.scales.as_mut()) {
                move_int_row(kc, from, to);
                move_int_row(vc, from, to);
                for h in 0..kv_heads {
                    ks[to * kv_heads + h] = ks[from * kv_heads + h];
                    vs[to * kv_heads + h] = vs[from * kv_heads + h];
                }
            } else {
                move_row(&mut entry.k, from, to);
                move_row(&mut entry.v, from, to);
            }
        }
    }

    /// Layer `l`'s cache (immutable borrow, e.g. for cross-layer KV sharing).
    ///
    /// # Panics
    ///
    /// When `l` is not a layer.
    #[must_use]
    pub fn layer(&self, l: usize) -> &super::LayerKv {
        &self.layers[l]
    }

    /// Layer `l`'s cache, for a step to take, write and put back.
    ///
    /// # Panics
    ///
    /// When `l` is not a layer.
    pub fn layer_mut(&mut self, l: usize) -> &mut super::LayerKv {
        &mut self.layers[l]
    }

    /// Copy a prefill's k/v (`[1, kv_heads, t, head_dim]`, from the dynamic
    /// path's cache) into `slot` at positions `0..t`. Outside any capture.
    ///
    /// # Panics
    ///
    /// When the shapes disagree with the cache, the prefill is longer than
    /// the cache, or the layer's pair is checked out.
    pub fn seed(&mut self, layer: usize, slot: usize, keys: Tensor<4>, values: Tensor<4>) {
        let StaticKvConfig {
            kv_heads,
            head_dim,
            max_ctx,
            slots,
            ..
        } = self.cfg;
        let [one, heads, len, width] = keys.dims();
        assert!(
            one == 1 && heads == kv_heads && width == head_dim && len <= max_ctx && slot < slots,
            "seed: keys {:?} do not fit slot {slot} of {:?}",
            keys.dims(),
            self.cfg
        );
        assert_eq!(keys.dims(), values.dims(), "seed: k/v shapes differ");
        let entry = self.layers[layer].as_mut().expect("seed: layer checked out");
        if let (Some((kc, vc)), Some((ks, vs))) = (entry.codes.as_mut(), entry.scales.as_mut()) {
            let slot_ks = head_scales(&keys);
            let slot_vs = head_scales(&values);
            ks[slot * kv_heads..(slot + 1) * kv_heads].copy_from_slice(&slot_ks);
            vs[slot * kv_heads..(slot + 1) * kv_heads].copy_from_slice(&slot_vs);
            let k_codes = super::attn_host::quantized(keys, &slot_ks, len);
            let v_codes = super::attn_host::quantized(values, &slot_vs, len);
            let at = [slot..slot + 1, 0..kv_heads, 0..len, 0..head_dim];
            kc.inplace(|t| t.slice_assign(at.clone(), k_codes));
            vc.inplace(|t| t.slice_assign(at, v_codes));
        } else {
            overwrite_slot(&mut entry.k, slot, keys);
            overwrite_slot(&mut entry.v, slot, values);
        }
    }
}

/// The dtype a static cache stores keys and values in on `device`: the
/// compute dtype, as the dynamic cache does on an accelerator.
fn kv_dtype(device: &Device) -> DType {
    crate::backend::float_dtype(device)
}

/// Bytes per element of a stored `dtype`.
#[must_use]
pub const fn dtype_width(dtype: DType) -> usize {
    match dtype {
        DType::U8 | DType::I8 => 1,
        DType::F16 | DType::BF16 => 2,
        DType::F64 => 8,
        _ => 4,
    }
}

/// Per-head E4M3 scales for `x [b, nkv, seq, hd]`: `peak / 448.0`, or `1.0`
/// for an all-zero head.
fn head_scales(x: &Tensor<4>) -> Vec<f32> {
    let [b, n, seq, hd] = x.dims();
    let data = x.clone().cast(DType::F32).into_data().try_into_vec::<f32>().expect("e4m3 static kv reads back");
    (0..b * n)
        .map(|h| {
            let peak = data[h * seq * hd..][..seq * hd].iter().fold(0f32, |p, &v| p.max(v.abs()));
            if peak > 0.0 && peak.is_finite() { peak / 448.0 } else { 1.0 }
        })
        .collect()
}

/// Copy row `from` of an int tensor `t` (along dim 0) over row `to`, in place.
fn move_int_row<const D: usize>(t: &mut Tensor<D, Int>, from: usize, to: usize) {
    let shape = t.dims();
    let row = t.clone().narrow(0, from, 1).add_scalar(0);
    let _ = Device::sync(&row.device());
    assert!(
        t.can_mut(),
        "a static state buffer is shared, so it cannot be written in place"
    );
    let at: [std::ops::Range<usize>; D] =
        core::array::from_fn(|d| if d == 0 { to..to + 1 } else { 0..shape[d] });
    t.inplace(|x| x.slice_assign(at, row));
}

/// The bucket a step needs when the highest position written is `max_pos`.
///
/// In a cache of `max_ctx` positions: the smallest power of two of at least
/// [`BUCKET`] keys that holds keys `0..=max_pos`, capped at `max_ctx`.
/// Powers of two, not multiples of [`BUCKET`]: every bucket is a graph to
/// capture and hold (on the 2B, ~210 MiB per batch slot), so a long
/// generation should pass through a handful — five to 4096 keys — not one
/// per 256.
///
/// # Panics
///
/// When `max_pos` is outside the cache.
#[must_use]
pub fn bucket(max_pos: usize, max_ctx: usize) -> usize {
    assert!(
        max_pos < max_ctx,
        "position {max_pos} is outside a {max_ctx}-position static cache"
    );
    (max_pos + 1).next_power_of_two().max(BUCKET).min(max_ctx)
}

/// A copy of `t` in a buffer of its own (a clone shares the buffer), for a
/// state that must survive the step running again. Synced, so the copy
/// reads `t` before anything later writes it in place.
#[must_use]
pub fn copy_of<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    let copy = t.clone().add_scalar(0.0);
    let _ = Device::sync(&copy.device());
    copy
}

/// `t` in a buffer of its own size, for a view that outlives what it was cut
/// from. Written into a new buffer, not multiplied by one: a fused step may
/// put its result where its input was, and a joined window laid out column by
/// column let it, so the "copy" kept the whole joined buffer (2026-12-25).
#[must_use]
pub fn own<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    let dims = t.dims();
    Tensor::zeros(dims, (&t.device(), t.dtype())).slice_assign(dims.map(|n| 0..n), t)
}

/// Overwrite the leading rows of `dst` (along dim 0) with `src`, in place.
///
/// `dst` keeps its buffer, which is what a captured graph recorded and reads
/// on every replay. A step over the first `k` slots writes their `k` rows.
///
/// # Panics
///
/// When `dst` is shared (it could not be written in place — a replay would
/// keep reading the stale buffer), or `src` is not `dst`'s shape with at
/// most as many rows.
pub fn overwrite<const D: usize>(dst: &mut Tensor<D>, src: Tensor<D>) {
    assert!(
        dst.can_mut(),
        "a static state buffer is shared, so it cannot be written in place"
    );
    let (shape, rows) = (dst.dims(), src.dims());
    assert!(
        rows[0] <= shape[0] && rows[1..] == shape[1..],
        "overwrite: {rows:?} does not fit {shape:?}"
    );
    let at: [std::ops::Range<usize>; D] = core::array::from_fn(|d| 0..rows[d]);
    let store = dst.dtype();
    dst.inplace(|t| t.slice_assign(at, src.cast(store)));
}

/// Write `src` (one row) over the start of slot `slot` (dim 0) of `dst`, in
/// place: the one way any per-request state (attention keys and values,
/// short-conv windows, `DeltaNet` state) enters a static buffer.
///
/// `src` may be shorter than the slot along the other dims, as a prefilled
/// key block is; the rest of the slot keeps what it held.
///
/// In place is what a parked session needs: its graphs replay on the buffer
/// they recorded, so a seed that made a new one would leave them reading the
/// previous request's state.
///
/// # Panics
///
/// As [`overwrite`]: when `dst` is shared, or when `src` does not fit.
pub fn overwrite_slot<const D: usize>(dst: &mut Tensor<D>, slot: usize, src: Tensor<D>) {
    assert!(
        dst.can_mut(),
        "a static state buffer is shared, so it cannot be written in place"
    );
    let (shape, one) = (dst.dims(), src.dims());
    assert!(
        one[0] == 1 && slot < shape[0] && (1..D).all(|d| one[d] <= shape[d]),
        "overwrite_slot: {one:?} does not fit slot {slot} of {shape:?}"
    );
    let at: [std::ops::Range<usize>; D] =
        core::array::from_fn(|d| if d == 0 { slot..slot + 1 } else { 0..one[d] });
    let store = dst.dtype();
    let src = src.to_device(&dst.device()).cast(store);
    dst.inplace(|t| t.slice_assign(at, src));
}

/// Copy row `from` of `t` (along dim 0) over row `to`, in place.
///
/// # Panics
///
/// As [`overwrite`]: when `t` is shared.
pub fn move_row<const D: usize>(t: &mut Tensor<D>, from: usize, to: usize) {
    let shape = t.dims();
    // A copy first: the source row is a view of the very buffer being written.
    let row = copy_of(&t.clone().narrow(0, from, 1));
    assert!(
        t.can_mut(),
        "a static state buffer is shared, so it cannot be written in place"
    );
    let at: [std::ops::Range<usize>; D] =
        core::array::from_fn(|d| if d == 0 { to..to + 1 } else { 0..shape[d] });
    t.inplace(|x| x.slice_assign(at, row));
}

/// Write one step's k/v into the cache and return the bucket's keys and
/// values.
///
/// The new k/v are `[k, kv_heads, 1, head_dim]` for the cache's first `k`
/// slots, written at `rows`; the bucket's are `[k, kv_heads, len, head_dim]`,
/// views of the cache. The write is in place when the cache pair is uniquely
/// held, which the step guarantees by moving it out of the [`StaticKv`] for
/// the duration.
///
/// # Panics
///
/// When the layer's pair is checked out (a step that did not put it back).
pub fn write_and_view(
    kv: &mut super::LayerKv,
    k_new: Tensor<4>,
    v_new: Tensor<4>,
    rows: &Tensor<1, Int>,
    len: usize,
) -> (Tensor<4>, Tensor<4>) {
    let mut entry = kv.take().expect("static cache layer checked out twice");
    if let (Some((kc, vc)), Some((mut ks, mut vs))) = (entry.codes.take(), entry.scales.take()) {
        let [slots, kv_heads, cap, head_dim] = kc.dims();
        let [k, ..] = k_new.dims();
        let flat = k * kv_heads;
        // Calibrate any uninitialized (slot, head) scales from this write.
        if ks[..flat].iter().any(|&s| s == 0.0) {
            let new_ks = head_scales(&k_new);
            for (dst, src) in ks[..flat].iter_mut().zip(new_ks) {
                if *dst == 0.0 {
                    *dst = src;
                }
            }
        }
        if vs[..flat].iter().any(|&s| s == 0.0) {
            let new_vs = head_scales(&v_new);
            for (dst, src) in vs[..flat].iter_mut().zip(new_vs) {
                if *dst == 0.0 {
                    *dst = src;
                }
            }
        }
        let k_codes = super::attn_host::quantized(k_new, &ks[..flat], 1);
        let v_codes = super::attn_host::quantized(v_new, &vs[..flat], 1);
        let index = rows.clone().reshape([flat, 1]);
        let put = |cache: Tensor<4, Int>, new_codes: Tensor<4, Int>| {
            cache
                .reshape([slots * kv_heads * cap, head_dim])
                .scatter_nd::<2, 2>(
                    index.clone(),
                    new_codes.reshape([flat, head_dim]),
                    IndexingUpdateOp::Assign,
                )
                .reshape([slots, kv_heads, cap, head_dim])
        };
        let kc = put(kc, k_codes);
        let vc = put(vc, v_codes);
        let keys = super::attn_host::dequantized(kc.clone().narrow(0, 0, k).narrow(2, 0, len), &ks[..flat]);
        let values = super::attn_host::dequantized(vc.clone().narrow(0, 0, k).narrow(2, 0, len), &vs[..flat]);
        *kv = Some(super::KvEntry {
            k: entry.k,
            v: entry.v,
            codes: Some((kc, vc)),
            scales: Some((ks, vs)),
        });
        return (keys, values);
    }
    let (kc, vc) = (entry.k, entry.v);
    let [slots, kv_heads, cap, head_dim] = kc.dims();
    // The step's slots: the cache's first `k`.
    let [k, ..] = k_new.dims();
    let flat = k * kv_heads;
    let store = kc.dtype();
    // `scatter_nd` with `Assign`: the one indexed write both backends
    // implement as an assignment (`select_assign` only adds on flex), and
    // the cubecl kernel writes in place when the cache is uniquely held.
    // An assignment is also idempotent — the capture warm-up runs the step
    // three times on the same inputs, and three adds would not be.
    let index = rows.clone().reshape([flat, 1]);
    let put = |cache: Tensor<4>, new: Tensor<4>| {
        cache
            .reshape([slots * kv_heads * cap, head_dim])
            .scatter_nd::<2, 2>(
                index.clone(),
                new.reshape([flat, head_dim]).cast(store),
                IndexingUpdateOp::Assign,
            )
            .reshape([slots, kv_heads, cap, head_dim])
    };
    let kc = put(kc, k_new);
    let vc = put(vc, v_new);
    let keys = kc.clone().narrow(0, 0, k).narrow(2, 0, len);
    let values = vc.clone().narrow(0, 0, k).narrow(2, 0, len);
    *kv = Some(super::KvEntry::plain(kc, vc));
    (keys, values)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(slots: usize) -> StaticKvConfig {
        StaticKvConfig {
            slots,
            max_ctx: 600,
            layers: 1,
            kv_heads: 2,
            head_dim: 4,
            rope: Rope::plain(4, 1e4),
            window: None,
        }
    }

    fn ints(v: &[i32], device: &Device) -> Tensor<1, Int> {
        Tensor::<1, Int>::from_data(
            TensorData::new(v.to_vec(), [v.len()]),
            (device, crate::backend::int_dtype(device)),
        )
    }

    fn vec4(t: Tensor<4>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn buckets_round_up_and_cap() {
        let device = crate::backend::cpu_device();
        let kv = StaticKv::new(cfg(1), &device);
        assert_eq!(kv.bucket_for(0), 256);
        assert_eq!(kv.bucket_for(255), 256);
        assert_eq!(kv.bucket_for(256), 512);
        assert_eq!(kv.bucket_for(599), 600, "capped at max_ctx");
    }

    /// The mask lets each slot see exactly keys `0..=pos`, and the `RoPE` rows
    /// are the dynamic path's rows at that position.
    #[test]
    fn step_inputs_mask_and_rope_follow_each_slots_position() {
        let device = crate::backend::cpu_device();
        let kv = StaticKv::new(cfg(2), &device);
        let step = kv.step_inputs(&ints(&[3, 0], &device), 8);
        let mask = vec4(step.mask.get());
        let open = |slot: usize| (0..8).filter(|&j| mask[slot * 8 + j] == 0.0).count();
        assert_eq!((open(0), open(1)), (4, 1));
        assert!(mask[4] <= -1e4 + 1.0, "key 4 is after slot 0's position");
        let (want_cos, want_sin) = Rope::plain(4, 1e4).tables(1, 3, &device);
        let cos = vec4(step.cos);
        let sin = vec4(step.sin);
        assert_eq!(&cos[..4], &vec4(want_cos)[..]);
        assert_eq!(&sin[..4], &vec4(want_sin)[..]);
        let rows = step
            .write_rows
            .get()
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .unwrap();
        // (slot*kv_heads + h) * max_ctx + pos
        assert_eq!(rows, vec![3, 603, 1200, 1800]);
    }

    /// A write lands at the slot's position, and only there.
    #[test]
    fn write_and_view_writes_one_row_per_slot_and_head() {
        let device = crate::backend::cpu_device();
        let mut kv = StaticKv::new(cfg(2), &device);
        let positions = ints(&[2, 5], &device);
        let step = kv.step_inputs(&positions, 8);
        let dtype = crate::backend::float_dtype(&device);
        let new = Tensor::<4>::ones([2, 2, 1, 4], (&device, dtype));
        let (keys, _values) = write_and_view(
            kv.layer_mut(0),
            new.clone(),
            new.mul_scalar(2.0),
            &step.write_rows.get(),
            8,
        );
        let k = vec4(keys);
        // keys: [slot, head, len=8, hd=4]
        let at = |s: usize, h: usize, j: usize| k[((s * 2 + h) * 8 + j) * 4];
        for h in 0..2 {
            assert_eq!(at(0, h, 2), 1.0);
            assert_eq!(at(1, h, 5), 1.0);
            assert_eq!(at(0, h, 5), 0.0);
            assert_eq!(at(1, h, 2), 0.0);
        }
        assert_eq!(k.iter().filter(|&&x| x > 0.5).count(), 2 * 2 * 4);
    }

    /// Growing keeps every written row where it was and leaves the new
    /// positions zero.
    #[test]
    fn grow_keeps_every_row() {
        let device = crate::backend::cpu_device();
        let mut kv = StaticKv::new(cfg(2), &device);
        let step = kv.step_inputs(&ints(&[2, 599], &device), 600);
        let dtype = crate::backend::float_dtype(&device);
        let new = Tensor::<4>::ones([2, 2, 1, 4], (&device, dtype));
        let _ = write_and_view(kv.layer_mut(0), new.clone(), new, &step.write_rows.get(), 600);
        kv.grow(1000);
        assert_eq!(kv.config().max_ctx, 1000);
        let (k, _) = kv.layer_mut(0).clone().expect("in place").dequantized();
        assert_eq!(k.dims(), [2, 2, 1000, 4]);
        let k = vec4(k);
        let at = |s: usize, h: usize, j: usize| k[((s * 2 + h) * 1000 + j) * 4];
        for h in 0..2 {
            assert_eq!((at(0, h, 2), at(1, h, 599)), (1.0, 1.0));
            assert_eq!((at(0, h, 600), at(1, h, 999)), (0.0, 0.0));
        }
        assert_eq!(k.iter().filter(|&&x| x > 0.5).count(), 2 * 2 * 4);
        let step = kv.step_inputs(&ints(&[999, 0], &device), 1000);
        assert_eq!(step.cos.dims(), [2, 1, 1, 4], "tables cover the new range");
    }

    /// One slot is written, from its start, and nothing else moves: the
    /// other slots and the rest of this one keep their values.
    #[test]
    fn overwrite_slot_writes_one_slots_prefix() {
        let device = crate::backend::cpu_device();
        let mut dst = Tensor::<3>::zeros([3, 2, 4], &device);
        overwrite_slot(&mut dst, 1, Tensor::<3>::ones([1, 2, 3], &device));
        overwrite_slot(&mut dst, 1, Tensor::<3>::ones([1, 2, 1], &device) * 5.0);
        let v = dst.into_data().convert::<f32>().try_into_vec::<f32>().unwrap();
        let row = [5.0, 1.0, 1.0, 0.0];
        let want: Vec<f32> = [[0.0; 4]; 2].into_iter().chain([row, row]).chain([[0.0; 4]; 2]).flatten().collect();
        assert_eq!(v, want);
    }

    /// `KvPrecision::F16` and `KvPrecision::E4M3` round-trip through
    /// `StaticKv::seed`, `write_and_view`, `move_slot`, and `grow`, and
    /// report proportionally smaller byte footprints.
    #[test]
    fn kv_precision_f16_and_e4m3_round_trip() {
        let device = crate::backend::cpu_device();
        let c = cfg(2);
        let b_f32 = StaticKv::bytes_with_precision(c.clone(), KvPrecision::F32, &device);
        let b_f16 = StaticKv::bytes_with_precision(c.clone(), KvPrecision::F16, &device);
        let b_e4m3 = StaticKv::bytes_with_precision(c.clone(), KvPrecision::E4M3, &device);
        assert!(b_f16 < b_f32 && b_e4m3 < b_f16, "bytes: f32={b_f32} f16={b_f16} e4m3={b_e4m3}");

        // F16 static KV round-trip.
        let mut kv_f16 = StaticKv::new_with_precision(c.clone(), KvPrecision::F16, &device);
        assert_eq!(kv_f16.precision(), KvPrecision::F16);
        assert_eq!(kv_f16.layer(0).as_ref().unwrap().stored_dtype(), DType::F16);
        let prefill_k = Tensor::<1>::from_floats(
            [0.25, -0.5, 0.75, 1.0, -0.25, 0.5, -0.75, -1.0, 0.125, 0.25, 0.375, 0.5, -0.125, -0.25, -0.375, -0.5].as_slice(),
            &device,
        )
        .reshape([1, 2, 2, 4]);
        let prefill_v = prefill_k.clone().mul_scalar(-1.0);
        kv_f16.seed(0, 0, prefill_k.clone(), prefill_v.clone());
        let step = kv_f16.step_inputs(&ints(&[2, 0], &device), 4);
        let new_k = Tensor::<4>::ones([2, 2, 1, 4], &device).mul_scalar(0.5);
        let new_v = new_k.clone().mul_scalar(2.0);
        let (k_view, v_view) = write_and_view(kv_f16.layer_mut(0), new_k.clone(), new_v.clone(), &step.write_rows.get(), 4);
        assert_eq!(k_view.dtype(), DType::F16);
        let kv_data = vec4(k_view);
        // Slot 0, head 0, pos 0 matches prefill_k[0,0,0,:]; pos 2 matches 0.5.
        assert_eq!(&kv_data[0..4], &[0.25, -0.5, 0.75, 1.0]);
        assert_eq!(&kv_data[8..12], &[0.5, 0.5, 0.5, 0.5]);
        let vv_data = vec4(v_view);
        assert_eq!(&vv_data[0..4], &[-0.25, 0.5, -0.75, -1.0]);
        assert_eq!(&vv_data[8..12], &[1.0, 1.0, 1.0, 1.0]);

        // E4M3 static KV round-trip (seed + write_and_view + move_slot + grow).
        let mut kv_e4m3 = StaticKv::new_with_precision(c, KvPrecision::E4M3, &device);
        assert_eq!(kv_e4m3.precision(), KvPrecision::E4M3);
        assert_eq!(kv_e4m3.layer(0).as_ref().unwrap().stored_dtype(), DType::U8);
        kv_e4m3.seed(0, 0, prefill_k.clone(), prefill_v.clone());
        let step = kv_e4m3.step_inputs(&ints(&[2, 0], &device), 4);
        let (k_view, v_view) = write_and_view(kv_e4m3.layer_mut(0), new_k, new_v, &step.write_rows.get(), 4);
        assert_eq!(kv_e4m3.layer(0).as_ref().unwrap().stored_dtype(), DType::U8);
        let kd = vec4(k_view);
        let vd = vec4(v_view);
        for (got, want) in kd[0..4].iter().zip(&[0.25f32, -0.5, 0.75, 1.0]) {
            assert!((got - want).abs() <= want.abs() * 0.07 + 1e-3, "e4m3 k {got} vs {want}");
        }
        for (got, want) in kd[8..12].iter().zip(&[0.5f32; 4]) {
            assert!((got - want).abs() <= want.abs() * 0.07 + 1e-3, "e4m3 new k {got} vs {want}");
        }
        for (got, want) in vd[0..4].iter().zip(&[-0.25f32, 0.5, -0.75, -1.0]) {
            assert!((got - want).abs() <= want.abs() * 0.07 + 1e-3, "e4m3 v {got} vs {want}");
        }
        // move_slot + grow preserve E4M3 codes and scales.
        kv_e4m3.move_slot(0, 1);
        kv_e4m3.grow(800);
        assert_eq!(kv_e4m3.layer(0).as_ref().unwrap().stored_dtype(), DType::U8);
        let (dk, _) = kv_e4m3.layer(0).as_ref().unwrap().dequantized();
        let dkv = vec4(dk);
        // Slot 1, head 0, pos 0 should match slot 0's seeded values.
        let s1_h0_p0 = (2 * 800) * 4;
        for (got, want) in dkv[s1_h0_p0..s1_h0_p0 + 4].iter().zip(&[0.25f32, -0.5, 0.75, 1.0]) {
            assert!((got - want).abs() <= want.abs() * 0.07 + 1e-3, "moved+grown e4m3 {got} vs {want}");
        }
    }

    /// Sliding-window decode mask in `StaticKv::step_inputs_with_window` hides
    /// both future keys (`key > pos`) and stale keys (`key + window <= pos`).
    #[test]
    fn step_inputs_with_window_enforces_sliding_window_bounds() {
        let device = crate::backend::cpu_device();
        let kv = StaticKv::new(cfg(2), &device);
        // Slot 0 at pos 5 with window 3 sees keys {3, 4, 5};
        // Slot 1 at pos 1 with window 3 sees keys {0, 1}.
        let step = kv.step_inputs_with_window(&ints(&[5, 1], &device), 8, Some(3));
        assert_eq!(step.window, Some(3));
        let mask = vec4(step.mask.get());
        let visible = |slot: usize| -> Vec<usize> {
            (0..8).filter(|&j| mask[slot * 8 + j] == 0.0).collect()
        };
        assert_eq!(visible(0), vec![3, 4, 5]);
        assert_eq!(visible(1), vec![0, 1]);
    }
}
