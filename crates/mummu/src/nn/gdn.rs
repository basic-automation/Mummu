//! **Gated `DeltaNet`** linear attention — the one implementation every
//! hybrid model (qwen35, qwen4exp) runs.
//!
//! One projection mixes q/k/v, a second emits the gate `z`; the mix runs
//! through a depthwise causal conv (kernel `conv_kernel`, rolling state —
//! the same op as [`super::ShortConv`]'s, [`super::conv::causal_conv`]) +
//! `SiLU`; q/k are L2-normalized per head ([`GdnL2`]) and tiled from
//! `n_k_heads` to `n_v_heads`; the recurrence per head with state
//! `S ∈ R^{d_k×d_v}`:
//! `S ← S·exp(g);  v̂ = Sᵀk;  S += k(β(v − v̂))ᵀ;  o = Sᵀ(q/√d_k)` with
//! `β = σ(x·Wβ)` and `g = softplus(x·Wα + dt_bias)·a` (`a` holds
//! `-exp(A_log)`, negative); the output is gated-RMS-normed
//! (`RMS(o)·gate(z)` per head, [`GdnGate`]) and projected back.
//!
//! Three evaluations of the same recurrence, chosen inside the layer: the
//! fused host step (`flex::gdn`, on the flex host — one sequence or a
//! batch of them, each sequence's own step), the sequential tensor loop,
//! and the chunkwise-parallel form for prefill spans, the last two raced
//! per shape ([`recurrence_raced`]).

use super::linear::product;
use burn::module::{Module, Param};
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig1d, RmsNorm};
use burn::tensor::{Bool, DType, Device, Tensor, TensorData, activation};
use mummu_num::{f32_from_usize, narrow};

pub use crate::flex::gdn::{GdnGate, GdnL2};

use super::hadamard::{Fold, LayerFolds, LayerHadamard, pick};

/// Shape and numerics of one [`GatedDeltaNet`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    pub hidden_size: usize,
    /// Depthwise conv kernel length in the mix path.
    pub conv_kernel: usize,
    /// Value width (`n_v_heads · d_state`).
    pub d_inner: usize,
    /// Per-head key/value width.
    pub d_state: usize,
    /// Key/query heads.
    pub n_k_heads: usize,
    /// Value heads (a multiple of `n_k_heads`).
    pub n_v_heads: usize,
    /// Epsilon of the q/k L2 norms and the gated output `RMSNorm`.
    pub eps: f64,
    /// Activation on `z` in the gated output norm.
    pub gate: GdnGate,
    /// Where `eps` enters the q/k L2 norms.
    pub l2: GdnL2,
}

impl GatedDeltaNetConfig {
    /// q/k projection width in the mix (`n_k_heads · d_state`).
    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.n_k_heads * self.d_state
    }

    /// Channels through the conv: q + k + v concatenated.
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.d_inner
    }

    /// The layout invariants the block relies on.
    ///
    /// # Errors
    ///
    /// `d_inner` is not `n_v_heads · d_state`, `n_v_heads` is not a multiple
    /// of `n_k_heads`, or the conv kernel is below 2.
    pub fn validate(&self) -> Result<(), String> {
        if self.d_inner != self.n_v_heads * self.d_state {
            return Err(format!(
                "ssm.inner_size ({}) != n_v_heads ({}) · d_state ({}) — layout not implemented",
                self.d_inner, self.n_v_heads, self.d_state
            ));
        }
        if self.n_k_heads == 0 || !self.n_v_heads.is_multiple_of(self.n_k_heads) {
            return Err(format!(
                "n_v_heads ({}) must be a multiple of n_k_heads ({})",
                self.n_v_heads, self.n_k_heads
            ));
        }
        if self.conv_kernel < 2 {
            return Err("degenerate conv_kernel".into());
        }
        Ok(())
    }
}

/// A bias-free `Linear`.
fn bias_free_linear(inp: usize, out: usize, device: &Device) -> Linear {
    LinearConfig::new(inp, out).with_bias(false).init(device)
}

/// Gated `DeltaNet` linear attention (see the module docs).
#[derive(Module, Debug)]
pub struct GatedDeltaNet {
    /// Mixes q/k/v: `hidden → 2·key_dim + d_inner`.
    pub qkv_proj: Linear,
    /// The gate `z`: `hidden → d_inner`.
    pub z_proj: Linear,
    /// Per-value-head β logits: `hidden → n_v_heads`.
    pub beta_proj: Linear,
    /// Per-value-head decay logits: `hidden → n_v_heads`.
    pub alpha_proj: Linear,
    /// Decay bias added to the α logits before softplus.
    pub dt_bias: Param<Tensor<1>>,
    /// `-exp(A_log)` — negative per-head decay magnitudes.
    pub a: Param<Tensor<1>>,
    /// Depthwise causal conv over the q/k/v mix, kernel `conv_kernel`.
    pub conv1d: Conv1d,
    /// Gated output `RMSNorm` over `d_state` (per value head).
    pub norm: RmsNorm,
    pub out_proj: Linear,
}

/// `DeltaNet` decode state: the rolling conv window and the recurrent memory.
///
/// The state lives in exactly one of two worlds at a time: the tensor
/// fields (prefill and the tensor decode path) or the host fields (the
/// fused decode path, SPEC P3) — each path converts the other's fields on
/// entry and leaves its own. The host twins hold ONE sequence: a fused
/// batch (`b > 1`) reads and leaves the tensor fields, so a batch cache
/// and a single-sequence cache never share a shape. `middle` caches the
/// layer's extracted small weights for the fused kernel; per-request
/// rebuild costs microseconds and avoids any global keyed on tensor
/// storage.
pub struct DeltaState {
    /// Last `conv_kernel - 1` mix columns, `[b, conv_dim, k-1]`.
    pub conv: Option<Tensor<3>>,
    /// Per-head associative memory `[b, n_v_heads, d_state, d_state]`.
    pub state: Option<Tensor<4>>,
    /// Host twin of `conv` for the fused decode step (batch 1),
    /// `[conv_dim * (k-1)]` channel-major, oldest first.
    pub host_conv: Option<Vec<f32>>,
    /// Host twin of `state`, `[n_v_heads * d_state * d_state]` head-major.
    pub host_state: Option<Vec<f32>>,
    /// The fused kernel's per-layer constants, extracted at first use.
    pub middle: Option<std::sync::Arc<crate::flex::gdn::GdnMiddle>>,
}

impl DeltaState {
    /// An empty state (fresh generation).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            conv: None,
            state: None,
            host_conv: None,
            host_state: None,
            middle: None,
        }
    }
}

impl GatedDeltaNet {
    /// A block shaped by `cfg`, with placeholder weights until a loader
    /// assigns the real ones. Build `DeltaNets` through here rather than a
    /// struct literal: the conv carries `conv_kernel - 1` explicit padding
    /// on both sides, and [`Self::forward`]'s fresh-prefill branch reads
    /// outputs `0..t` of exactly that padded conv as the causal alignment —
    /// any other padding computes a shifted conv with no error.
    #[must_use]
    pub fn init(cfg: &GatedDeltaNetConfig, device: &Device) -> Self {
        Self {
            qkv_proj: bias_free_linear(cfg.hidden_size, cfg.conv_dim(), device),
            z_proj: bias_free_linear(cfg.hidden_size, cfg.d_inner, device),
            beta_proj: bias_free_linear(cfg.hidden_size, cfg.n_v_heads, device),
            alpha_proj: bias_free_linear(cfg.hidden_size, cfg.n_v_heads, device),
            dt_bias: Param::from_tensor(Tensor::zeros([cfg.n_v_heads], device)),
            a: Param::from_tensor(Tensor::zeros([cfg.n_v_heads], device)),
            conv1d: Conv1dConfig::new(cfg.conv_dim(), cfg.conv_dim(), cfg.conv_kernel)
                .with_groups(cfg.conv_dim())
                .with_padding(PaddingConfig1d::Explicit(
                    cfg.conv_kernel - 1,
                    cfg.conv_kernel - 1,
                ))
                .with_bias(false)
                .init(device),
            norm: super::rms_norm(cfg.d_state, cfg.eps, device),
            out_proj: bias_free_linear(cfg.d_inner, cfg.hidden_size, device),
        }
    }

    /// One Gated `DeltaNet` block over `x` `[b, t, hidden]`, advancing
    /// `cache` (conv window + recurrent state) by `t` tokens.
    pub fn forward(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        cache: &mut DeltaState,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let [b, t, _] = x.dims();
        let (hv, ds) = (cfg.n_v_heads, cfg.d_state);
        let device = x.device();

        // The fused host step (SPEC P3): one function replaces the ~9
        // small-tensor ops between the projections, with the state kept as
        // plain host memory across tokens. Any span takes it, decode and
        // prompt alike, and lands on the bits of as many single steps,
        // with each projection batched across the rows. A batch of
        // several sequences takes it too — each sequence's own step over
        // its own ring and memory, the projections still one call each
        // for the whole batch — where the cache is a batch cache: no
        // host twins (those hold one sequence) and tensor state of this
        // batch's width or none yet. A cache that does not fit that
        // shape keeps the tensor path below, as it always has.
        let batch_fits = b == 1
            || (cache.host_conv.is_none()
                && cache.host_state.is_none()
                && cache.conv.as_ref().is_none_or(|c| c.dims()[0] == b)
                && cache.state.as_ref().is_none_or(|s| s.dims()[0] == b));
        if batch_fits && crate::flex::gdn::enabled() && crate::backend::is_flex(&device) {
            return self.forward_fused(x, cfg, cache, &device, had);
        }
        materialize_host_state(cache, cfg, &device);

        let prof_proj = crate::prof::scope("delta.proj");
        let DeltaProjections {
            mixed,
            gate: gate_z,
            beta,
            decay,
        } = self.project(x, cfg, had);
        drop(prof_proj);
        // Depthwise causal conv over the sequence, rolling the decode state —
        // the same op as nn::ShortConv's (one implementation, `conv::causal_conv`).
        let prof_conv = crate::prof::scope("delta.conv");
        let conv_out =
            super::conv::causal_conv(&self.conv1d, mixed.swap_dims(1, 2), cfg.conv_kernel, &mut cache.conv);
        let conv_out = activation::silu(conv_out.swap_dims(1, 2)); // [b, t, conv_dim]
        super::trace_tensor("gdn.conv_silu", &conv_out);
        drop(prof_conv);
        let prof_split = crate::prof::scope("delta.split");
        let (query, keys, values) = split_qkv(conv_out, cfg);
        drop(prof_split);
        let prof_recur = crate::prof::scope("delta.recur");

        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let s0 = cache
            .state
            .take()
            .unwrap_or_else(|| Tensor::<4>::zeros([b, hv, ds, ds], &device));
        // Prefill spans beyond a few tokens take the chunkwise-parallel
        // form — algebraically exact, an evaluation-order change and not an
        // approximation (the derivation lives on `gdn_recurrence_chunked`),
        // at roughly C-fold fewer kernel launches. The old threshold was
        // one full chunk (t > 64), which left every 2..=64-token prompt on
        // the sequential loop at ~9 launches per token — the exact cliff
        // SPEC P5.2 names. A partial chunk is handled exactly (`chunk.min`
        // in `gdn_recurrence_chunked`), so the crossover is a cost question
        // that a timed race answers per shape (`recurrence_raced`); decode
        // (t == 1) stays sequential by construction.
        let inputs = RecurrenceInputs {
            q: &query,
            k: &keys,
            v: &values,
            g: &decay,
            beta: &beta,
        };
        let (out_heads, s_new) = if super::gdn_gpu::supported(&inputs, &s0) {
            super::gdn_gpu::recurrence(&inputs, s0, scale)
        } else {
            recurrence_raced(&inputs, s0, scale)
        };
        cache.state = Some(s_new); // [b, hv, ds, ds]; out_heads is [b, hv, t, ds]
        drop(prof_recur);
        let _s = crate::prof::scope("delta.out");
        self.gated_output(out_heads, gate_z, cfg, had)
    }

    /// [`Self::forward`]'s decode step (`t == 1`, the tensor path) for every
    /// slot at once, over a state whose buffers it advances **in place**:
    /// a captured graph reads and writes the buffers it recorded.
    pub(crate) fn forward_static(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        st: &mut DeltaStatic,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        assert_eq!(x.dims()[1], 1, "forward_static: one token per slot");
        let kk = cfg.conv_kernel;
        let DeltaProjections {
            mixed,
            gate: gate_z,
            beta,
            decay,
        } = self.project(x, cfg, had);
        // The dynamic decode branch of `causal_conv`: the window is the
        // cached `kk - 1` columns plus this one, and the new cache is its
        // last `kk - 1`.
        let mix_cm = mixed.swap_dims(1, 2); // [k, conv_dim, 1]
        // The step's slots are the state's first `k`.
        let [k, conv_dim, _] = mix_cm.dims();
        let window = Tensor::cat(vec![st.conv.clone().narrow(0, 0, k), mix_cm], 2);
        let taps = self.conv1d.weight.val().reshape([1, conv_dim, kk]);
        let conv_out = window.clone().mul(taps).sum_dim(2);
        super::static_kv::overwrite(&mut st.conv, window.narrow(2, 1, kk - 1));
        let conv_out = activation::silu(conv_out.swap_dims(1, 2)); // [slots, 1, conv_dim]
        let (query, keys, values) = split_qkv(conv_out, cfg);
        let inputs = RecurrenceInputs {
            q: &query,
            k: &keys,
            v: &values,
            g: &decay,
            beta: &beta,
        };
        let scale = 1.0 / f32_from_usize(cfg.d_state).sqrt();
        let out_heads = if super::gdn_gpu::supported(&inputs, &st.state) {
            // One kernel, the memory advanced in place.
            assert!(st.state.can_mut(), "a static state buffer is shared, so it cannot be written in place");
            let mut out = None;
            st.state.inplace(|s| {
                let (o, s) = super::gdn_gpu::recurrence(&inputs, s, scale);
                out = Some(o);
                s
            });
            out.expect("the step ran")
        } else {
            let (out, s_new) = gdn_recurrence_sequential(&inputs, st.state.clone().narrow(0, 0, k), scale);
            super::static_kv::overwrite(&mut st.state, s_new);
            out
        };
        self.gated_output(out_heads, gate_z, cfg, had)
    }

    /// The four projections of the block input `x` `[b, t, hidden]`.
    fn project(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        had: Option<&LayerHadamard>,
    ) -> DeltaProjections {
        let hv = cfg.n_v_heads;
        // The mix and the gate may be folded; β/α stay in the plain basis
        // (the fork keeps the recurrent-state path at full precision,
        // unrotated).
        let xr = had.and_then(|layer_had| layer_had.input_pair(&x));
        let folds = had.map_or_else(LayerFolds::default, |layer_had| layer_had.folds);
        if let Some(rot) = &xr {
            super::trace_tensor("gdn.x_rot", rot);
        }
        super::trace_tensor("gdn.x", &x);
        let mixed = super::linear(&self.qkv_proj, pick(folds.has(Fold::Qkv), xr.as_ref(), &x)); // [b, t, conv_dim]
        let gate = super::linear(&self.z_proj, pick(folds.has(Fold::Z), xr.as_ref(), &x)); // [b, t, d_inner]
        drop(xr);
        super::trace_tensor("gdn.qkv", &mixed);
        super::trace_tensor("gdn.z", &gate);
        let beta = activation::sigmoid(super::linear(&self.beta_proj, x.clone())); // [b, t, hv]
        // g = softplus(α + dt_bias) · a, with a = -exp(A_log) < 0.
        let alpha = super::linear(&self.alpha_proj, x).add(self.dt_bias.val().reshape([1, 1, hv]));
        let decay = activation::softplus(alpha, 1.0).mul(self.a.val().reshape([1, 1, hv]));
        DeltaProjections {
            mixed,
            gate,
            beta,
            decay,
        }
    }

    /// The gated `RMSNorm` per value head over the recurrence output
    /// `out_heads` `[b, hv, t, ds]`, the family's gate on `z`, and the
    /// out-projection.
    fn gated_output(
        &self,
        out_heads: Tensor<4>,
        gate_z: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let [b, hv, t, ds] = out_heads.dims();
        let hk = cfg.n_k_heads;
        // Gated RMSNorm per value head, then flatten and project out. The
        // gate activation is the family's (silu for qwen35, sigmoid for
        // qwen4exp); the fused host step applies the same choice.
        let normed = self.norm.forward(out_heads.swap_dims(1, 2)); // [b, t, hv, ds]
        let gate_z = gate_z.reshape([b, t, hv, ds]);
        let gate = match cfg.gate {
            GdnGate::Silu => activation::silu(gate_z),
            GdnGate::Sigmoid => activation::sigmoid(gate_z),
        };
        let gated = normed.mul(gate).reshape([b, t, cfg.d_inner]);
        super::trace_tensor("gdn.gated", &gated);
        // A folded out-projection was rotated over HF's grouped value
        // heads; this port's tiled order is permuted to match first.
        let gated = match had {
            Some(layer_had) if layer_had.folds.has(Fold::Out) => {
                let grouped = if layer_had.consts.spec().gdn_v_grouped {
                    super::hadamard::tiled_to_grouped(gated, hk, hv, ds)
                } else {
                    gated
                };
                super::trace_tensor("gdn.gated_grouped", &grouped);
                let rot = layer_had.consts.forward(grouped);
                super::trace_tensor("gdn.gated_rot", &rot);
                rot
            }
            _ => gated,
        };
        let out = super::linear(&self.out_proj, gated);
        super::trace_tensor("gdn.out", &out);
        out
    }

    /// The fused host step over `b` sequences of `t` tokens (SPEC P3):
    /// projections stay tensor ops (they are single packed-GEMV dispatches
    /// on the twin path), everything between them runs as one host
    /// function per sequence over the state kept in plain memory. The
    /// rows arrive sequence after sequence, so each sequence's inputs,
    /// ring, memory and gated rows are one contiguous slice — a batch is
    /// exactly the single-sequence steps, sharing only the projections.
    /// See `flex::gdn` for the pass structure and the algebra.
    fn forward_fused(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        cache: &mut DeltaState,
        device: &Device,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let [b, t, hidden] = x.dims();
        let FusedInputs {
            mixed,
            z: gate_z,
            beta,
            alpha,
        } = self.fused_inputs(x.reshape([b * t, 1, hidden]), cfg, device, had);

        let prof_fused = crate::prof::scope("delta.fused");
        let middle = if let Some(mid) = &cache.middle {
            std::sync::Arc::clone(mid)
        } else {
            let mid = std::sync::Arc::new(self.fused_middle(cfg));
            cache.middle = Some(std::sync::Arc::clone(&mid));
            mid
        };

        // Every sequence's ring and memory, sequence after sequence:
        // from the host twins (one sequence), converted from tensors on
        // first use (prefill ran the tensor path), or zero-initialized
        // (no prefix). A batch's caller has checked the cache is a batch
        // cache, so the tensors it holds are this batch's width.
        let (ring, memory) = (middle.ring_len(), middle.state_len());
        let mut conv = cache.host_conv.take().unwrap_or_else(|| {
            cache.conv.take().map_or_else(
                || vec![0f32; b * ring],
                |tc| tc.into_data().try_to_vec::<f32>().expect("conv window is f32"),
            )
        });
        let mut state = cache.host_state.take().unwrap_or_else(|| {
            cache.state.take().map_or_else(
                || vec![0f32; b * memory],
                |ts| ts.into_data().try_to_vec::<f32>().expect("state is f32"),
            )
        });
        debug_assert_eq!(conv.len(), b * ring, "conv window width");
        debug_assert_eq!(state.len(), b * memory, "state width");

        let (cd, di, hv) = (cfg.conv_dim(), cfg.d_inner, cfg.n_v_heads);
        let mut gated = vec![0f32; b * t * di];
        for seq in 0..b {
            crate::flex::gdn::gdn_step(
                &middle,
                crate::flex::gdn::GdnInputs {
                    mixed: &mixed[seq * t * cd..(seq + 1) * t * cd],
                    z: &gate_z[seq * t * di..(seq + 1) * t * di],
                    beta_logits: &beta[seq * t * hv..(seq + 1) * t * hv],
                    alpha_logits: &alpha[seq * t * hv..(seq + 1) * t * hv],
                },
                &mut conv[seq * ring..(seq + 1) * ring],
                &mut state[seq * memory..(seq + 1) * memory],
                &mut gated[seq * t * di..(seq + 1) * t * di],
            );
        }
        // One sequence keeps its state in the host twins, as ever; a
        // batch leaves tensor state of its own width (the twins hold one
        // sequence — see [`DeltaState`]).
        if b == 1 {
            cache.host_conv = Some(conv);
            cache.host_state = Some(state);
        } else {
            cache.conv = Some(Tensor::<3>::from_data(
                TensorData::new(conv, [b, cd, cfg.conv_kernel - 1]),
                device,
            ));
            cache.state = Some(Tensor::<4>::from_data(
                TensorData::new(state, [b, hv, cfg.d_state, cfg.d_state]),
                device,
            ));
        }
        drop(prof_fused);
        let y = self.fused_output(gated, b * t, cfg, device, had);
        let out = y.dims()[2];
        y.reshape([b, t, out])
    }

    /// [`Self::forward_fused`] for every slot of a static step at
    /// once, over the host state `st` (see [`DeltaHost`]): the projections
    /// of all `k` slots in one call each (the packed GEMM streams the
    /// weights once for the whole batch), then each slot's fused middle over
    /// its own conv ring and memory, then one output projection. One slot is
    /// exactly the dynamic step's calls.
    pub(crate) fn forward_static_host(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        st: &mut DeltaHost,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let [k, one, _] = x.dims();
        assert_eq!(one, 1, "forward_static_host: one token per slot");
        let device = x.device();
        let FusedInputs {
            mixed,
            z,
            beta,
            alpha,
        } = self.fused_inputs(x, cfg, &device, had);
        let prof_fused = crate::prof::scope("delta.fused");
        let (ring, memory) = (st.middle.ring_len(), st.middle.state_len());
        let (cd, di, hv) = (cfg.conv_dim(), cfg.d_inner, cfg.n_v_heads);
        let mut gated = vec![0f32; k * di];
        for slot in 0..k {
            crate::flex::gdn::gdn_step(
                &st.middle,
                crate::flex::gdn::GdnInputs {
                    mixed: &mixed[slot * cd..(slot + 1) * cd],
                    z: &z[slot * di..(slot + 1) * di],
                    beta_logits: &beta[slot * hv..(slot + 1) * hv],
                    alpha_logits: &alpha[slot * hv..(slot + 1) * hv],
                },
                &mut st.conv[slot * ring..(slot + 1) * ring],
                &mut st.state[slot * memory..(slot + 1) * memory],
                &mut gated[slot * di..(slot + 1) * di],
            );
        }
        drop(prof_fused);
        self.fused_output(gated, k, cfg, &device, had)
    }

    /// The fused step's projections of `x` `[k, 1, hidden]`, read back to
    /// the host, rows in slot order. The folded basis's transform runs on
    /// the host (O(n log n) butterflies), row by row: this path is
    /// flex-only by construction, and the tensor matmul against the block
    /// matrix would cost more than the step it decorates.
    fn fused_inputs(
        &self,
        x: Tensor<3>,
        cfg: &GatedDeltaNetConfig,
        device: &Device,
        had: Option<&LayerHadamard>,
    ) -> FusedInputs {
        let _prof = crate::prof::scope("delta.proj");
        let k = x.dims()[0];
        let folds = had.map_or_else(LayerFolds::default, |layer_had| layer_had.folds);
        let xr = had.filter(|_| folds.any_input()).map(|layer_had| {
            let mut vals = x
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .expect("flex activations are f32");
            for row in vals.chunks_mut(cfg.hidden_size) {
                layer_had
                    .consts
                    .spec()
                    .forward_host(row)
                    .expect("folded widths were checked at load");
            }
            Tensor::<3>::from_data(TensorData::new(vals, [k, 1, cfg.hidden_size]), device)
        });
        let mixed_t = super::linear(&self.qkv_proj, pick(folds.has(Fold::Qkv), xr.as_ref(), &x)); // [k, 1, conv_dim]
        let z_t = super::linear(&self.z_proj, pick(folds.has(Fold::Z), xr.as_ref(), &x)); // [k, 1, d_inner]
        drop(xr);
        let beta_t = super::linear(&self.beta_proj, x.clone()); // [k, 1, hv]
        let alpha_t = super::linear(&self.alpha_proj, x); // [k, 1, hv]
        let host = |tensor: Tensor<3>| -> Vec<f32> {
            tensor
                .into_data()
                .try_to_vec::<f32>()
                .expect("flex activations are f32")
        };
        FusedInputs {
            mixed: host(mixed_t),
            z: host(z_t),
            beta: host(beta_t),
            alpha: host(alpha_t),
        }
    }

    /// The fused step's output projection of the gated rows (`k` of
    /// `d_inner`, slot order), through the folded basis's transform when
    /// the projection is folded.
    fn fused_output(
        &self,
        gated: Vec<f32>,
        k: usize,
        cfg: &GatedDeltaNetConfig,
        device: &Device,
        had: Option<&LayerHadamard>,
    ) -> Tensor<3> {
        let _s_out = crate::prof::scope("delta.out");
        let gated = match had {
            Some(layer_had) if layer_had.folds.has(Fold::Out) => {
                let spec = layer_had.consts.spec();
                let mut out = Vec::with_capacity(gated.len());
                for row in gated.chunks(cfg.d_inner) {
                    let mut grouped = if spec.gdn_v_grouped {
                        super::hadamard::tiled_to_grouped_host(
                            row,
                            cfg.n_k_heads,
                            cfg.n_v_heads,
                            cfg.d_state,
                        )
                    } else {
                        row.to_vec()
                    };
                    spec.forward_host(&mut grouped)
                        .expect("folded widths were checked at load");
                    out.extend(grouped);
                }
                out
            }
            _ => gated,
        };
        let gated_t = Tensor::<3>::from_data(TensorData::new(gated, [k, 1, cfg.d_inner]), device);
        super::linear(&self.out_proj, gated_t)
    }

    /// Extract the fused kernel's per-layer constants (conv taps, gates'
    /// bias/decay, the norm gain). A few hundred KB, once per request per
    /// layer — cached on the [`DeltaState`].
    pub(crate) fn fused_middle(&self, cfg: &GatedDeltaNetConfig) -> crate::flex::gdn::GdnMiddle {
        let host = |t: Tensor<1>| -> Vec<f32> {
            t.into_data().try_to_vec::<f32>().expect("params are f32")
        };
        // Conv1d weight is [conv_dim, 1, kk] row-major: channel-major with
        // the taps fastest — exactly the [c][tap] layout the FIR reads.
        let conv_w = self
            .conv1d
            .weight
            .val()
            .reshape([cfg.conv_dim() * cfg.conv_kernel]);
        crate::flex::gdn::GdnMiddle {
            hk: cfg.n_k_heads,
            hv: cfg.n_v_heads,
            ds: cfg.d_state,
            kk: cfg.conv_kernel,
            conv_dim: cfg.conv_dim(),
            key_dim: cfg.key_dim(),
            d_inner: cfg.d_inner,
            l2_eps: narrow(cfg.eps),
            l2: cfg.l2,
            norm_eps: narrow(cfg.eps),
            scale: 1.0 / f32_from_usize(cfg.d_state).sqrt(),
            conv_w: host(conv_w),
            dt_bias: host(self.dt_bias.val()),
            a: host(self.a.val()),
            gamma: host(self.norm.gamma.val()),
            gate: cfg.gate,
        }
    }
}

/// The fused step's four projections, read back to the host: `k` rows
/// each, in slot order.
struct FusedInputs {
    mixed: Vec<f32>,
    z: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

/// The `DeltaNet` block's four projections of one input span.
struct DeltaProjections {
    /// The q/k/v mix, `[b, t, conv_dim]`.
    mixed: Tensor<3>,
    /// The gate `z`, `[b, t, d_inner]`.
    gate: Tensor<3>,
    /// `β = σ(x·Wβ)`, `[b, t, hv]`.
    beta: Tensor<3>,
    /// The decay logits `g = softplus(x·Wα + dt_bias)·a`, `[b, t, hv]`.
    decay: Tensor<3>,
}

/// Entering the tensor path with host-resident state (a prefill after
/// fused decode steps — the multi-turn shape): materialize the tensors the
/// tensor path reads, and drop the host twins.
pub(crate) fn materialize_host_state(cache: &mut DeltaState, cfg: &GatedDeltaNetConfig, device: &Device) {
    let (hv, ds) = (cfg.n_v_heads, cfg.d_state);
    let conv_dim = cfg.conv_dim();
    let kk = cfg.conv_kernel;
    if let Some(hc) = cache.host_conv.take() {
        debug_assert_eq!(hc.len(), conv_dim * (kk - 1));
        cache.conv =
            Some(
                Tensor::<1>::from_data(TensorData::new(hc, [conv_dim * (kk - 1)]), device)
                    .reshape([1, conv_dim, kk - 1]),
            );
    }
    if let Some(hs) = cache.host_state.take() {
        debug_assert_eq!(hs.len(), hv * ds * ds);
        cache.state = Some(
            Tensor::<1>::from_data(TensorData::new(hs, [hv * ds * ds]), device)
                .reshape([1, hv, ds, ds]),
        );
    }
}

/// Split the conv output `[b, t, conv_dim]` into `(q, k, v)`, each
/// `[b, hv, t, ds]`: q/k L2-normalized per head in the family's form
/// (`x / max(‖x‖, ε)` or `x / sqrt(‖x‖² + ε)`) and tiled from `n_k_heads`
/// to `n_v_heads` (llama.cpp's `ggml_repeat`: value head `h_v` reads
/// key head `h_v % n_k_heads`).
pub(crate) fn split_qkv(conv_out: Tensor<3>, cfg: &GatedDeltaNetConfig) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
    let [b, t, _] = conv_out.dims();
    let (hk, hv, ds) = (cfg.n_k_heads, cfg.n_v_heads, cfg.d_state);
    let key_dim = cfg.key_dim();
    let eps = narrow(cfg.eps);
    let l2_form = cfg.l2;
    let l2 = |heads: Tensor<4>| -> Tensor<4> {
        let sum_sq = heads.clone().powi_scalar(2).sum_dim(3);
        let norm = match l2_form {
            GdnL2::ClampNorm => sum_sq.sqrt().clamp_min(eps),
            GdnL2::AddEps => sum_sq.add_scalar(eps).sqrt(),
        };
        heads.div(norm)
    };
    let query = l2(conv_out
        .clone()
        .narrow(2, 0, key_dim)
        .reshape([b, t, hk, ds]));
    let keys = l2(conv_out
        .clone()
        .narrow(2, key_dim, key_dim)
        .reshape([b, t, hk, ds]));
    let values = conv_out
        .narrow(2, 2 * key_dim, cfg.d_inner)
        .reshape([b, t, hv, ds]);

    // Tile k-heads across the value heads (llama.cpp's ggml_repeat:
    // head h_v reads k-head h_v % n_k_heads).
    let tile = hv / hk;
    let expand = |heads: Tensor<4>| -> Tensor<4> {
        if tile == 1 {
            heads
        } else {
            // [b, t, hk, ds] → [b, t, tile·hk, ds] tiling whole blocks.
            heads.repeat_dim(2, tile)
        }
    };
    let query = expand(query).swap_dims(1, 2); // [b, hv, t, ds]
    let keys = expand(keys).swap_dims(1, 2);
    let values = values.swap_dims(1, 2);
    (query, keys, values)
}


/// The recurrence over a span, by whichever evaluation this machine runs
/// faster at the shape: the sequential loop, or the chunkwise-parallel
/// form at one of [`CHUNKS`]' lengths. Raced once per machine, device and
/// shape like the kernel launches ([`super::launch`]): a span without a
/// pick yet runs the measured default ([`default_plan`]) and the race
/// waits for idle time where the process offers it.
///
/// Both are exact (the chunked form is an evaluation-order change, see
/// [`gdn_recurrence_chunked`]), so this is purely a cost choice, and it
/// used to be a hand threshold from one machine: on a busy processor
/// chunks were about 3x faster at 3 to 6 tokens and 2x at 64, with noisy
/// reversals at 8 and 16, so the sequential threshold stayed at 4 and the
/// chunk at 64. Which side of those reversals a machine falls on, and
/// whether a shorter or longer chunk beats 64 there, is what the race
/// settles. Decode (`t == 1`) is always sequential, and the flex host
/// takes neither: it runs `flex::gdn` over any span, one sequence or a
/// batch of them.
/// Reference arithmetic keeps the default plan unraced, so its rounding
/// does not depend on the machine.
pub(crate) fn recurrence_raced(inputs: &RecurrenceInputs<'_>, s0: Tensor<4>, scale: f32) -> (Tensor<4>, Tensor<4>) {
    let [b, hv, t, ds] = inputs.q.dims();
    if t <= 1 || super::refarith::enabled() {
        return run_plan(inputs, s0, scale, default_plan(t));
    }
    let bucket = t.next_power_of_two();
    let device = inputs.q.device();
    let shape = super::launch::Shape {
        kernel: "gdn-recurrence-v1",
        device: format!("{device:?}/{:?}", inputs.q.dtype()),
        dims: [b, hv, ds, bucket, 0, 0, 0, 0],
    };
    // The caller's own buffers, held by handle: a race here re-runs the
    // recurrence over them and keeps only the timing.
    let owned = OwnedInputs::of(inputs, &s0);
    let (c, _) = super::launch::pick(
        &shape,
        || config(default_plan(t)),
        &|timer| race(&owned, scale, bucket, timer),
        || {
            // A waiting race holds no model buffers: its own zeros at the
            // bucket span (values do not change what a launch costs).
            let (b, hv, ds, dtype) = (b, hv, ds, inputs.q.dtype());
            let bytes = race_bytes(b, hv, ds, bucket);
            super::launch::Later {
                bytes,
                // One variant is a whole span's tensor ops, compiled and
                // tuned by the backend on its first run.
                long: true,
                race: Box::new(move |timer| {
                    let owned = OwnedInputs::zeros(b, hv, ds, bucket, &device, dtype);
                    race(&owned, scale, bucket, timer)
                }),
            }
        },
    );
    run_plan(inputs, s0, scale, plan(c))
}

/// One evaluation of the recurrence: `Some(chunk)` chunkwise at that
/// length, `None` one token at a time.
fn run_plan(inputs: &RecurrenceInputs<'_>, s0: Tensor<4>, scale: f32, plan: Option<usize>) -> (Tensor<4>, Tensor<4>) {
    match plan {
        Some(chunk) => gdn_recurrence_chunked(inputs, s0, scale, chunk),
        None => gdn_recurrence_sequential(inputs, s0, scale),
    }
}

/// The plan a span runs before its shape is raced: the old hand threshold,
/// sequential to [`SEQ_MAX`] tokens, then chunks of [`DEFAULT_CHUNK`].
fn default_plan(t: usize) -> Option<usize> {
    (t > SEQ_MAX).then_some(DEFAULT_CHUNK)
}

/// Chunk length of the chunkwise-parallel prefill, before a race.
const DEFAULT_CHUNK: usize = 64;
/// Longest span the default plan evaluates sequentially.
const SEQ_MAX: usize = 4;
/// Chunk lengths a race may pick. The cap bounds a chunk's `c x c` decay
/// and inverse matrices per head; 64 is the measured length the race has
/// to beat, not a bound it is trusted under.
const CHUNKS: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];
/// Longest span bucket whose race still times the sequential loop. Above
/// it the loop's ~9 launches a token against a chunk's ~56 launches per
/// 64 tokens is not a race worth its own cost: timing the loop over a
/// long prompt costs more than the pick can repay.
const SEQ_RACED_TO: usize = 64;

/// A plan as a launch-race config: 0 sequential, else the chunk length.
fn config(plan: Option<usize>) -> super::launch::Config {
    [plan.map_or(0, |c| u32::try_from(c).expect("a chunk length fits")), 0, 0]
}

/// The plan a race config names.
fn plan(c: super::launch::Config) -> Option<usize> {
    (c[0] > 0).then(|| c[0] as usize)
}

/// The plans worth timing at span bucket `bucket`: the sequential loop
/// while it can plausibly win ([`SEQ_RACED_TO`]), and every chunk length
/// that splits the span differently — one covering it whole included,
/// longer ones being the same partial chunk again.
fn candidates(bucket: usize) -> Vec<super::launch::Config> {
    let mut plans: Vec<Option<usize>> = Vec::new();
    if bucket <= SEQ_RACED_TO {
        plans.push(None);
    }
    plans.extend(CHUNKS.into_iter().filter(|&c| c < 2 * bucket).map(Some));
    plans.into_iter().map(config).collect()
}

/// Device bytes a waiting race's own buffers and chunk matrices take, at
/// the bucket span: q/k/v and the output, the state, and the largest
/// chunk's decay and inverse per head, all f32.
fn race_bytes(b: usize, hv: usize, ds: usize, bucket: usize) -> u64 {
    let chunk = CHUNKS.into_iter().filter(|&c| c < 2 * bucket).max().unwrap_or(0);
    (4 * b * hv * (4 * bucket * ds + ds * ds + 2 * chunk * chunk)) as u64
}

/// Recurrence inputs a race owns, so a waiting race holds no model's
/// buffers and a race here keeps the caller's by handle.
struct OwnedInputs {
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    state: Tensor<4>,
}

impl OwnedInputs {
    fn of(inputs: &RecurrenceInputs<'_>, s0: &Tensor<4>) -> Self {
        Self {
            q: inputs.q.clone(),
            k: inputs.k.clone(),
            v: inputs.v.clone(),
            g: inputs.g.clone(),
            beta: inputs.beta.clone(),
            state: s0.clone(),
        }
    }

    fn zeros(b: usize, hv: usize, ds: usize, t: usize, device: &Device, dtype: DType) -> Self {
        Self {
            q: Tensor::<4>::zeros([b, hv, t, ds], (device, dtype)),
            k: Tensor::<4>::zeros([b, hv, t, ds], (device, dtype)),
            v: Tensor::<4>::zeros([b, hv, t, ds], (device, dtype)),
            g: Tensor::<3>::zeros([b, t, hv], (device, dtype)),
            beta: Tensor::<3>::zeros([b, t, hv], (device, dtype)),
            state: Tensor::<4>::zeros([b, hv, ds, ds], (device, dtype)),
        }
    }

    fn inputs(&self) -> RecurrenceInputs<'_> {
        RecurrenceInputs { q: &self.q, k: &self.k, v: &self.v, g: &self.g, beta: &self.beta }
    }
}

/// Time [`candidates`] over `owned` at span bucket `bucket`.
fn race(owned: &OwnedInputs, scale: f32, bucket: usize, timer: &super::launch::Timer<'_>) -> Option<(super::launch::Config, f64)> {
    // Held until after the sync: a fusion backend may drop work whose
    // result nobody has.
    let held = std::cell::RefCell::new(None);
    let device = owned.q.device();
    // Short spans are launch-bound and over in microseconds: run each a
    // few times a batch so the timing is not all noise.
    let reps = if bucket <= 16 { 4 } else { 1 };
    let run = |c| *held.borrow_mut() = Some(run_plan(&owned.inputs(), owned.state.clone(), scale, plan(c)));
    let best = timer.fastest(candidates(bucket), reps, &run, &|| {
        let _ = Device::sync(&device);
    })?;
    if crate::auto::trace_on() {
        let [b, hv, _, ds] = owned.q.dims();
        let won = plan(best.0).map_or_else(|| "sequential".into(), |c| format!("chunk {c}"));
        eprintln!("[mummu] gdn recurrence b={b} heads={hv} ds={ds} t~{bucket}: {won} at {:.3} ms", best.1);
    }
    Some(best)
}

/// The per-token inputs of the `DeltaNet` recurrence: `q`/`k`/`v` are
/// `[b, hv, t, ds]` (already conv'd, `SiLU`'d, L2-normed and tiled),
/// `g`/`beta` are `[b, t, hv]` (per-head decay logits and update gates).
#[derive(Clone, Copy)]
pub(crate) struct RecurrenceInputs<'a> {
    pub(crate) q: &'a Tensor<4>,
    pub(crate) k: &'a Tensor<4>,
    pub(crate) v: &'a Tensor<4>,
    pub(crate) g: &'a Tensor<3>,
    pub(crate) beta: &'a Tensor<3>,
}

/// The `DeltaNet` recurrence, one token at a time — decode's path (`t == 1`)
/// and the exactness reference the chunked form is tested against. State
/// `S[b, h, i, j]`: `i` indexes the key dim, `j` the value dim.
///
/// `s0` is the carried state `[b, hv, ds, ds]`. Returns the per-token
/// outputs `[b, hv, t, ds]` and the final state.
pub(crate) fn gdn_recurrence_sequential(
    inputs: &RecurrenceInputs<'_>,
    s0: Tensor<4>,
    scale: f32,
) -> (Tensor<4>, Tensor<4>) {
    let [batch, hv, t, _ds] = inputs.q.dims();
    let mut state = s0;
    let mut outs: Vec<Tensor<4>> = Vec::with_capacity(t);
    for tau in 0..t {
        let q_t = inputs.q.clone().narrow(2, tau, 1).mul_scalar(scale); // [b, hv, 1, ds]
        let k_t = inputs.k.clone().narrow(2, tau, 1); // [b, hv, 1, ds]
        let v_t = inputs.v.clone().narrow(2, tau, 1); // [b, hv, 1, ds]
        let g_t = inputs
            .g
            .clone()
            .narrow(1, tau, 1)
            .reshape([batch, hv, 1, 1]); // per-head decay logit
        let b_t = inputs
            .beta
            .clone()
            .narrow(1, tau, 1)
            .reshape([batch, hv, 1, 1]);

        state = state.mul(g_t.exp());
        // v̂[j] = Σ_i S[i, j]·k[i]  — k over the key axis.
        let v_hat = state.clone().mul(k_t.clone().swap_dims(2, 3)).sum_dim(2); // [b, hv, 1, ds]
        let delta = v_t.sub(v_hat).mul(b_t); // [b, hv, 1, ds]
        // S += k ⊗ d  (outer product over [key, value]).
        state = state.add(product(k_t.swap_dims(2, 3), delta));
        // o[j] = Σ_i S[i, j]·q[i].
        let out_t = state.clone().mul(q_t.swap_dims(2, 3)).sum_dim(2); // [b, hv, 1, ds]
        outs.push(out_t);
    }
    (Tensor::cat(outs, 2), state) // [b, hv, t, ds]
}

/// `(I + A)⁻¹` for the chunk system `A[t, j] = β_t·exp(L_t − L_j)·(k_t·k_j)`
/// (`j < t`, else 0), from `k [b, h, c, ds]`, `l [b, h, c, 1]` (cumulative
/// log-decay) and `beta [b, h, c, 1]`, by block recursion: with
/// `I + A = [[L₁₁, 0], [A₂₁, L₂₂]]`,
///
/// ```text
/// (I + A)⁻¹ = [[L₁₁⁻¹, 0], [−L₂₂⁻¹·A₂₁·L₁₁⁻¹, L₂₂⁻¹]]
/// ```
///
/// evaluated bottom-up for every diagonal block of size 1, 2, 4, … at once.
/// Why not a power series: every intermediate here is itself the inverse
/// of a contiguous sub-span's system, whose entries are delta-rule
/// sensitivities bounded by `β ≤ 1` (products of `γ(I − βkkᵀ)`
/// contractions), so f32 never cancels large terms.
///
/// Each level builds its `A₂₁` blocks straight from the factors (the rows of
/// the second half of a pair against the columns of the first), so there is
/// no gather and no index upload on a GPU: reshapes, narrows, three matmuls
/// and three concats per level, `⌈log₂c⌉` levels. `c` is padded to a power
/// of two with `β = 0` rows (zero `A` rows, identity inverse rows) and the
/// last `L` repeated (so padded exponents stay `≤ 0`); the leading `c × c`
/// block of the padded inverse is the answer.
pub(crate) fn unit_lower_inverse(
    keys: Tensor<4>,
    logdecay: Tensor<4>,
    beta: Tensor<4>,
    device: &Device,
) -> Tensor<4> {
    // Against the doc's symbols: `len` is c, `padded` its power-of-two pad,
    // `size` the diagonal block size s, `pairs` the (batch·head, pair) rows.
    let [batch, heads, len, ds] = keys.dims();
    let padded = len.next_power_of_two();
    let bh = batch * heads;
    let dtype = keys.dtype();
    let (mut keys, mut logdecay, mut beta) = (keys, logdecay, beta);
    if padded > len {
        let pad = padded - len;
        let zeros =
            |width: usize| Tensor::<4>::zeros([batch, heads, pad, width], device).cast(dtype);
        keys = Tensor::cat(vec![keys, zeros(ds)], 2);
        beta = Tensor::cat(vec![beta, zeros(1)], 2);
        let last = logdecay.clone().narrow(2, len - 1, 1).repeat_dim(2, pad);
        logdecay = Tensor::cat(vec![logdecay, last], 2);
    }
    let (keys, logdecay, beta) = (
        keys.reshape([bh, padded, ds]),
        logdecay.reshape([bh, padded, 1]),
        beta.reshape([bh, padded, 1]),
    );
    // Diagonal-block inverses of size s, one row per (batch·head, block).
    let mut inv = Tensor::<3>::ones([bh * padded, 1, 1], device).cast(dtype);
    let mut size = 1usize;
    while size < padded {
        let pairs = bh * (padded / (2 * size)); // (batch·head, pair) rows
        let halves = |x: &Tensor<3>, width: usize| {
            let x = x.clone().reshape([pairs, 2 * size, width]);
            (x.clone().narrow(1, 0, size), x.narrow(1, size, size))
        };
        let (k1, k2) = halves(&keys, ds);
        let (l1, l2) = halves(&logdecay, 1);
        let (_, b2) = halves(&beta, 1);
        // Every row of the second half comes after every column of the
        // first, so these exponents are ≤ 0 and need no causal mask.
        let a21 = product(k2, k1.swap_dims(1, 2))
            .mul(l2.sub(l1.swap_dims(1, 2)).exp())
            .mul(b2); // [n, s, s]
        let pair = inv.reshape([pairs, 2, size, size]);
        let inv11 = pair.clone().narrow(1, 0, 1).reshape([pairs, size, size]);
        let inv22 = pair.narrow(1, 1, 1).reshape([pairs, size, size]);
        let m21 = product(product(inv22.clone(), a21), inv11.clone()).neg();
        let zeros = Tensor::<3>::zeros([pairs, size, size], device).cast(dtype);
        let top = Tensor::cat(vec![inv11, zeros], 2);
        let bottom = Tensor::cat(vec![m21, inv22], 2);
        inv = Tensor::cat(vec![top, bottom], 1); // [n, 2s, 2s]
        size *= 2;
    }
    inv.reshape([bh, padded, padded])
        .narrow(1, 0, len)
        .narrow(2, 0, len)
        .reshape([batch, heads, len, len])
}

/// Chunkwise-parallel evaluation of the same recurrence — the Gated
/// `DeltaNet` / `DeltaNet` WY form (Yang et al.), specialised to this
/// parameterization's **scalar** per-head decay. Same signature as
/// [`gdn_recurrence_sequential`] plus the chunk length.
///
/// Within a chunk of length `C` starting from state `S₀`, write
/// `L_t = Σ_{j≤t} g_j` (cumulative log-decay) and `P_t = exp(L_t)`, so
/// `P_t/P_j` is the decay applied between tokens `j` and `t`. Unrolling
/// `S_t = γ_t·S_{t−1} + k_t d_tᵀ` with `d_t = β_t(v_t − γ_t·S_{t−1}ᵀk_t)`
/// gives, by induction on `t`,
///
/// ```text
/// S_t = P_t·S₀ + Σ_{τ≤t} (P_t/P_τ)·k_τ d_τᵀ
/// ```
///
/// and substituting that back into `d_t` makes the `d`s the solution of a
/// unit lower-triangular system:
///
/// ```text
/// (I + A)·D = B,   A[t,τ] = β_t·(P_t/P_τ)·(k_t·k_τ)      (τ < t, else 0)
///                  B[t]   = β_t·v_t − β_t·P_t·(S₀ᵀ k_t)
/// ```
///
/// With `D` solved, the outputs and the chunk-final state are plain
/// batched matmuls:
///
/// ```text
/// o_t = scale·(P_t·S₀ᵀq_t + Σ_{j≤t} (P_t/P_j)·(q_t·k_j)·d_j)
/// S_C = P_C·S₀ + Σ_τ (P_C/P_τ)·k_τ d_τᵀ
/// ```
///
/// The output sum is INCLUSIVE (`j ≤ t`): the sequential order updates `S`
/// with token `t` before reading `o_t`. Hand-checked against two unrolled
/// steps of the sequential recurrence at `C = 2` (both `d₂ = b₂ − A[2,1]d₁`
/// and the `o`/`S` reads land on the same expressions).
///
/// Exactness of the solve: `(I + A)⁻¹` is formed by [`unit_lower_inverse`]
/// (block recursion over halves, nothing truncated), so the chunked path is
/// an evaluation-order change, not an approximation. It used to be the
/// finite Neumann sum `Σ_{k<C} N^k` of `N = −A` in doubling stages, which is
/// algebraically exact too but numerically unusable when keys repeat: with
/// `k_t·k_j ≈ 1`, `β ≈ 1` and little decay, `N^k` holds binomials up to
/// C(62, 31) ≈ 5e17 whose sum cancels to O(1), and f32 turned that into
/// garbage and then NaN (Flash-Next layer 45 on a repetitive 285-token
/// prompt; `chunked_recurrence_survives_repeated_keys`).
///
/// Numerical safety: every decay ratio `P_t/P_j` is `exp(L_t − L_j)` — a
/// difference of cumulative logs, never a ratio of products (γ^64 reaches
/// ~1e-19 at half-life decay per step; the products underflow f32 where
/// the log differences stay O(10)). Non-causal entries are masked to −∞
/// BEFORE the exp — their raw exponents are positive and would overflow
/// under strong decay. The whole chunk runs on an f32 island (the same
/// guard attention uses for its scores) and casts back to the
/// ambient dtype on the way out.
///
/// Launch economics: the sequential loop issues ~9 small ops per token;
/// a chunk issues ~20 chunk-level ops plus ~6 per level of the inverse
/// (6 levels at C = 64) — ~56 launches per 64 tokens, the heavy ones
/// batched over all heads, against ~576 for the same span sequentially.
pub(crate) fn gdn_recurrence_chunked(
    inputs: &RecurrenceInputs<'_>,
    s0: Tensor<4>,
    scale: f32,
    chunk: usize,
) -> (Tensor<4>, Tensor<4>) {
    let [batch, hv, t, _ds] = inputs.q.dims();
    let device = inputs.q.device();
    let ambient = inputs.q.dtype();

    // The f32 island. q is pre-scaled once — equivalent to the sequential
    // per-token mul_scalar, which commutes through everything q touches.
    let qf = inputs.q.clone().cast(DType::F32).mul_scalar(scale);
    let kf = inputs.k.clone().cast(DType::F32);
    let vf = inputs.v.clone().cast(DType::F32);
    // [b, t, hv] → [b, hv, t, 1], ready to broadcast over ds and columns.
    let gf = inputs
        .g
        .clone()
        .cast(DType::F32)
        .swap_dims(1, 2)
        .reshape([batch, hv, t, 1]);
    let bf = inputs
        .beta
        .clone()
        .cast(DType::F32)
        .swap_dims(1, 2)
        .reshape([batch, hv, t, 1]);

    let mut state = s0.cast(DType::F32); // [b, hv, ds(key), ds(value)]
    let mut outs: Vec<Tensor<4>> = Vec::with_capacity(t.div_ceil(chunk));
    let mut start = 0;
    while start < t {
        let len = chunk.min(t - start); // the final chunk may be partial
        let qc = qf.clone().narrow(2, start, len); // [b, hv, c, ds]
        let kc = kf.clone().narrow(2, start, len);
        let vc = vf.clone().narrow(2, start, len);
        let gc = gf.clone().narrow(2, start, len); // [b, hv, c, 1]
        let bc = bf.clone().narrow(2, start, len);

        // Cumulative log-decay L_t and its exponential P_t, both within
        // the chunk (g ≤ 0, so L is non-increasing and P ∈ (0, 1]).
        let l_cum = gc.cumsum(2); // [b, hv, c, 1]
        let p_t = l_cum.clone().exp();
        // decay[t, j] = P_t/P_j = exp(L_t − L_j) for j ≤ t, unit diagonal.
        let noncausal = Tensor::<2, Bool>::tril_mask([len, len], 0, &device).unsqueeze::<4>();
        let decay = l_cum
            .clone()
            .sub(l_cum.clone().swap_dims(2, 3))
            .mask_fill(noncausal, f32::NEG_INFINITY)
            .exp(); // [b, hv, c, c], causal-inclusive

        // D = (I + A)⁻¹·B with A[t, j] = β_t·(P_t/P_j)·(k_t·k_j) strictly
        // lower; the inverse is built by stable block recursion.
        let inv = unit_lower_inverse(kc.clone(), l_cum.clone(), bc.clone(), &device);

        // RHS rows: B[t] = β_t·v_t − β_t·P_t·(S₀ᵀ k_t).
        let u0 = bc
            .clone()
            .mul(vc)
            .sub(product(bc.mul(p_t.clone()).mul(kc.clone()), state.clone()));
        let pseudo = product(inv, u0); // the solved pseudo-values, [b, hv, c, ds]

        // o_t = P_t·S₀ᵀq_t + Σ_{j≤t} (P_t/P_j)·(q_t·k_j)·u_j — inclusive
        // j ≤ t is exactly the unit diagonal of `decay`.
        let qk = product(qc.clone(), kc.clone().swap_dims(2, 3)).mul(decay);
        let o_c = product(p_t.mul(qc), state.clone())
            .add(product(qk, pseudo.clone()));
        outs.push(o_c);

        // S_C = P_C·S₀ + Σ_j (P_C/P_j)·k_j u_jᵀ, again via log differences.
        let l_last = l_cum.clone().narrow(2, len - 1, 1); // [b, hv, 1, 1] = L_C
        let to_end = l_last.clone().sub(l_cum).exp(); // (P_C/P_j) ∈ (0, 1]
        state = state
            .mul(l_last.exp())
            .add(product(kc.mul(to_end).swap_dims(2, 3), pseudo));

        start += len;
    }
    (Tensor::cat(outs, 2).cast(ambient), state.cast(ambient))
}

/// One `DeltaNet` layer's decode state at a fixed shape, for the static step:
/// the conv window `[slots, conv_dim, conv_kernel - 1]` and the recurrent
/// memory `[slots, n_v_heads, d_state, d_state]`.
pub struct DeltaStatic {
    pub(crate) conv: Tensor<3>,
    pub(crate) state: Tensor<4>,
}

/// A host-resident `DeltaNet` layer's decode state for the static step.
///
/// The fused host step's flat twins (see [`DeltaState`]), slot after slot:
/// `slots` conv rings of [`crate::flex::gdn::GdnMiddle::ring_len`] and as
/// many memories of `state_len`. A split model's host layers decode through
/// [`GatedDeltaNet::forward_static_host`], so a batch of one runs exactly
/// the ordinary path's fused step.
pub struct DeltaHost {
    pub(crate) conv: Vec<f32>,
    pub(crate) state: Vec<f32>,
    pub(crate) middle: std::sync::Arc<crate::flex::gdn::GdnMiddle>,
}

impl DeltaHost {
    pub(crate) fn new(middle: std::sync::Arc<crate::flex::gdn::GdnMiddle>, slots: usize) -> Self {
        Self {
            conv: vec![0.0; slots * middle.ring_len()],
            state: vec![0.0; slots * middle.state_len()],
            middle,
        }
    }

    /// Keep the first `slots.min(old)` slots; new ones start zeroed.
    pub(crate) fn resize(&mut self, slots: usize) {
        self.conv.resize(slots * self.middle.ring_len(), 0.0);
        self.state.resize(slots * self.middle.state_len(), 0.0);
    }

    pub(crate) fn move_slot(&mut self, from: usize, to: usize) {
        for (buf, len) in [
            (&mut self.conv, self.middle.ring_len()),
            (&mut self.state, self.middle.state_len()),
        ] {
            buf.copy_within(from * len..(from + 1) * len, to * len);
        }
    }

    /// Write one slot's ring and memory.
    pub(crate) fn seed(&mut self, slot: usize, conv: &[f32], memory: &[f32]) {
        let (ring, len) = (self.middle.ring_len(), self.middle.state_len());
        self.conv[slot * ring..(slot + 1) * ring].copy_from_slice(conv);
        self.state[slot * len..(slot + 1) * len].copy_from_slice(memory);
    }
}


#[cfg(test)]
mod tests {
    use burn::tensor::Distribution;

    use super::*;

    /// Max |a − b| across two same-shape tensors, read back on the host.
    fn max_abs_diff<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> f32 {
        a.sub(b)
            .abs()
            .max()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()[0]
    }

    /// Random recurrence inputs shaped like the post-conv/norm/tile tensors:
    /// q/k/v `[b, hv, t, ds]`, decay logits g ≤ 0 (softplus·a with a < 0
    /// guarantees that in the real model), β ∈ (0, 1) (a sigmoid). q and k
    /// are L2-normalized per position like the model's are — unit ‖k‖ is
    /// what keeps the delta-rule map `γ(I − βkkᵀ)` contractive, so long
    /// test sequences stay O(1) instead of drifting past an abs tolerance.
    fn random_recurrence_inputs(
        t: usize,
        g_range: (f64, f64),
        device: &Device,
    ) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>, Tensor<3>) {
        let (b, hv, ds) = (1, 3, 4);
        let dims = [b, hv, t, ds];
        let uni = Distribution::Uniform(-1.0, 1.0);
        let l2 = |x: Tensor<4>| {
            let norm = x.clone().powi_scalar(2).sum_dim(3).sqrt().clamp_min(1e-6);
            x.div(norm)
        };
        (
            l2(Tensor::<4>::random(dims, uni, device)),
            l2(Tensor::<4>::random(dims, uni, device)),
            Tensor::<4>::random(dims, uni, device),
            Tensor::<3>::random(
                [b, t, hv],
                Distribution::Uniform(g_range.0, g_range.1),
                device,
            ),
            Tensor::<3>::random([b, t, hv], Distribution::Uniform(0.05, 0.95), device),
        )
    }

    /// The chunked evaluation is exact: identical inputs and initial state
    /// must reproduce the sequential recurrence's outputs AND final state.
    /// Lengths cross the chunk boundaries of C = 64 (5 < C; 64 = exactly
    /// one chunk; 100 = one full + one partial; 129 = two full + a final
    /// chunk of ONE token), each from both a zero and a random carried
    /// state (`None` vs `Some(S)` in the cache).
    /// The five recurrence inputs as the borrowed bundle the kernels take.
    fn inputs_of(
        (q, k, v, g, beta): &(Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>, Tensor<3>),
    ) -> RecurrenceInputs<'_> {
        RecurrenceInputs { q, k, v, g, beta }
    }

    #[test]
    fn chunked_recurrence_matches_sequential() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds) = (1, 3, 4);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        for &len in &[5usize, 64, 100, 129] {
            for random_state in [false, true] {
                let inputs = random_recurrence_inputs(len, (-1.0, 0.0), &device);
                let inputs = inputs_of(&inputs);
                let s0 = if random_state {
                    Tensor::<4>::random(
                        [batch, hv, ds, ds],
                        Distribution::Uniform(-1.0, 1.0),
                        &device,
                    )
                } else {
                    Tensor::<4>::zeros([batch, hv, ds, ds], &device)
                };
                let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
                let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
                let od = max_abs_diff(o_seq, o_chk);
                let sd = max_abs_diff(s_seq, s_chk);
                assert!(
                    od < 1e-4,
                    "outputs diverge at t={len} (random_state={random_state}): {od}"
                );
                assert!(
                    sd < 1e-4,
                    "final state diverges at t={len} (random_state={random_state}): {sd}"
                );
            }
        }
    }

    /// The race's candidate set: the sequential loop only where it can
    /// plausibly win, chunk lengths that split the bucket differently
    /// (one covering it whole, none longer), and the old hand threshold
    /// as the unraced default. Every candidate round-trips its config,
    /// and every plan the race can pick evaluates the same recurrence.
    #[test]
    fn the_chunk_race_times_the_plans_that_can_win() {
        let plans = |bucket: usize| candidates(bucket).into_iter().map(plan).collect::<Vec<_>>();
        assert_eq!(plans(2), [None, Some(2)]);
        assert_eq!(plans(8), [None, Some(2), Some(4), Some(8)]);
        assert_eq!(plans(64), [None, Some(2), Some(4), Some(8), Some(16), Some(32), Some(64)]);
        // Past the sequential cap only chunk lengths race, capped at 128
        // however long the span.
        assert_eq!(plans(128), [Some(2), Some(4), Some(8), Some(16), Some(32), Some(64), Some(128)]);
        assert_eq!(plans(4096), plans(128));
        for bucket in [2, 8, 64, 128, 4096] {
            for c in candidates(bucket) {
                assert_eq!(config(plan(c)), c, "bucket {bucket}");
            }
        }
        assert_eq!(default_plan(1), None);
        assert_eq!(default_plan(SEQ_MAX), None);
        assert_eq!(default_plan(SEQ_MAX + 1), Some(DEFAULT_CHUNK));

        // Whichever plan wins, the answer is the sequential one.
        let device = crate::backend::cpu_device();
        let (batch, hv, ds) = (1, 3, 4);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let inputs = random_recurrence_inputs(37, (-1.0, 0.0), &device);
        let inputs = inputs_of(&inputs);
        let s0 = Tensor::<4>::zeros([batch, hv, ds, ds], &device);
        let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
        for c in candidates(64) {
            let (o, s) = run_plan(&inputs, s0.clone(), scale, plan(c));
            assert!(max_abs_diff(o_seq.clone(), o) < 1e-4, "plan {:?}", plan(c));
            assert!(max_abs_diff(s_seq.clone(), s) < 1e-4, "plan {:?}", plan(c));
        }
    }

    /// γ-underflow stress: decay near 0.5/step over t = 128 puts the raw
    /// cumulative product at ~0.5¹²⁸ ≈ 3e-39 — below f32's smallest
    /// normal — so any `P_t/P_j` formed as a ratio of products dies. The
    /// exp-of-cumsum-difference form must keep the chunked path on top of
    /// the sequential reference anyway.
    #[test]
    fn chunked_recurrence_survives_gamma_underflow() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds) = (1, 3, 4);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let inputs = random_recurrence_inputs(128, (-0.8, -0.6), &device);
        let inputs = inputs_of(&inputs);
        let s0 = Tensor::<4>::random(
            [batch, hv, ds, ds],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        );
        let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
        let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
        let od = max_abs_diff(o_seq, o_chk);
        let sd = max_abs_diff(s_seq, s_chk);
        assert!(od < 1e-4, "outputs diverge under strong decay: {od}");
        assert!(sd < 1e-4, "final state diverges under strong decay: {sd}");
    }

    /// Repeated-key stress, the failure the real Flash-Next weights hit on a
    /// repetitive 285-token prompt (layer 45 went NaN at token 192, the
    /// first token of a later full chunk): with (nearly) parallel keys,
    /// β near 1 and almost no decay, `A[t, j] ≈ 1` below the diagonal. The
    /// true `(I + A)⁻¹` stays bounded (its entries are delta-rule
    /// sensitivities, at most 1), but its power-series terms `N^k` are
    /// binomials up to C(62, 31) ≈ 5e17 at C = 64, so any evaluation that
    /// forms them cancels catastrophically in f32. The chunked path must
    /// still track the sequential reference.
    #[test]
    fn chunked_recurrence_survives_repeated_keys() {
        let device = crate::backend::cpu_device();
        let (batch, hv, ds, len) = (1, 3, 4, 192);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let (query, _, values, _, _) = random_recurrence_inputs(len, (-1.0, 0.0), &device);
        // One unit key per head, repeated at every position, with a tiny
        // per-token wobble so the keys are parallel but not bit-identical.
        let base = Tensor::<4>::random(
            [batch, hv, 1, ds],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        )
        .repeat_dim(2, len)
        .add(Tensor::<4>::random(
            [batch, hv, len, ds],
            Distribution::Uniform(-1e-3, 1e-3),
            &device,
        ));
        let keys = base
            .clone()
            .div(base.powi_scalar(2).sum_dim(3).sqrt().clamp_min(1e-6));
        let decay =
            Tensor::<3>::random([batch, len, hv], Distribution::Uniform(-1e-3, 0.0), &device);
        let beta = Tensor::<3>::random([batch, len, hv], Distribution::Uniform(0.9, 0.99), &device);
        let inputs = RecurrenceInputs {
            q: &query,
            k: &keys,
            v: &values,
            g: &decay,
            beta: &beta,
        };
        let s0 = Tensor::<4>::zeros([batch, hv, ds, ds], &device);
        let (o_seq, s_seq) = gdn_recurrence_sequential(&inputs, s0.clone(), scale);
        let (o_chk, s_chk) = gdn_recurrence_chunked(&inputs, s0, scale, 64);
        let od = max_abs_diff(o_seq, o_chk);
        let sd = max_abs_diff(s_seq, s_chk);
        assert!(od < 1e-3, "outputs diverge under repeated keys: {od}");
        assert!(sd < 1e-3, "final state diverges under repeated keys: {sd}");
    }

    /// A prompt span through the chunked tensor form and through the fused
    /// host step, which also does the conv, the norms and the gated output.
    /// Timing, not a check: run with
    /// `cargo test --release -p mummu --lib host_span_bench -- --ignored --nocapture`
    /// on a quiet machine. Real head geometry (16 value heads of 128).
    #[test]
    #[ignore = "timing measurement"]
    fn host_span_bench() {
        use crate::flex::gdn::{GdnInputs, GdnMiddle, gdn_step};
        let device = crate::backend::cpu_device();
        let (b, hv, ds, kk) = (1, 16, 128, 4);
        let (key_dim, d_inner, conv_dim) = (hv * ds, hv * ds, 3 * hv * ds);
        let scale = 1.0 / f32_from_usize(ds).sqrt();
        let wave = |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (f32_from_usize(i) * f).sin()).collect() };
        let mid = GdnMiddle {
            hk: hv,
            hv,
            ds,
            kk,
            conv_dim,
            key_dim,
            d_inner,
            l2_eps: 1e-6,
            l2: GdnL2::AddEps,
            norm_eps: 1e-6,
            scale,
            conv_w: wave(conv_dim * kk, 0.13),
            dt_bias: wave(hv, 0.7),
            a: wave(hv, 0.3).iter().map(|v| -v.abs() - 0.1).collect(),
            gamma: wave(ds, 0.11),
            gate: GdnGate::Silu,
        };
        let median = |f: &mut dyn FnMut()| {
            f();
            let mut ms: Vec<f64> = (0..15)
                .map(|_| {
                    let start = std::time::Instant::now();
                    f();
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            ms[7]
        };
        for t in [1usize, 4, 16, 64, 512] {
            let q = Tensor::<4>::random([b, hv, t, ds], Distribution::Normal(0.0, 0.1), &device);
            let k = Tensor::<4>::random([b, hv, t, ds], Distribution::Normal(0.0, 0.1), &device);
            let v = Tensor::<4>::random([b, hv, t, ds], Distribution::Normal(0.0, 1.0), &device);
            let g = Tensor::<3>::random([b, t, hv], Distribution::Uniform(-1.0, 0.0), &device);
            let beta = Tensor::<3>::random([b, t, hv], Distribution::Uniform(0.05, 0.95), &device);
            let inputs = RecurrenceInputs {
                q: &q,
                k: &k,
                v: &v,
                g: &g,
                beta: &beta,
            };
            let s0 = Tensor::<4>::zeros([b, hv, ds, ds], &device);
            let chunked = median(&mut || {
                let (o, s) = gdn_recurrence_chunked(&inputs, s0.clone(), scale, DEFAULT_CHUNK);
                let _ = (o.into_data(), s.into_data());
            });
            let (mixed, z) = (wave(t * conv_dim, 0.019), wave(t * d_inner, 0.023));
            let (beta, alpha) = (wave(t * hv, 0.5), wave(t * hv, 0.9));
            let (mut ring, mut state) = (vec![0f32; mid.ring_len()], vec![0f32; mid.state_len()]);
            let mut out = vec![0f32; t * d_inner];
            let fused = median(&mut || {
                let input = GdnInputs { mixed: &mixed, z: &z, beta_logits: &beta, alpha_logits: &alpha };
                gdn_step(&mid, input, &mut ring, &mut state, &mut out);
            });
            eprintln!("t={t:3}  chunked {chunked:8.3} ms   fused {fused:8.3} ms");
        }
    }

    /// Several prompts in one pass take the fused step, sequence by
    /// sequence, and land on the very bits of the same prompts run one
    /// at a time: every output row, and the ring and memory the next
    /// span reads — checked over a first span from fresh caches and a
    /// second span continuing both (the batch cache carrying tensor
    /// state, the single caches their host twins). Bit equality, not a
    /// tolerance: the batch shares only the projections, whose rows do
    /// not depend on how many rows ride along.
    #[test]
    fn a_fused_batch_equals_the_single_prompts_bit_for_bit() {
        let _serial = crate::flex::gdn::TOGGLE_LOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::flex::gdn::force_disable(false);
        struct RestoreFused;
        impl Drop for RestoreFused {
            fn drop(&mut self) {
                crate::flex::gdn::force_disable(false);
            }
        }
        let _restore = RestoreFused;
        let device = crate::backend::cpu_device();
        let cfg = GatedDeltaNetConfig {
            hidden_size: 24,
            conv_kernel: 4,
            d_inner: 32,
            d_state: 8,
            n_k_heads: 2,
            n_v_heads: 4,
            eps: 1e-6,
            gate: GdnGate::Silu,
            l2: GdnL2::AddEps,
        };
        let mut net = GatedDeltaNet::init(&cfg, &device);
        // A real decay magnitude (`a` holds `-exp(A_log)`); init's zeros
        // would never decay.
        net.a = Param::from_tensor(Tensor::<1>::ones([cfg.n_v_heads], &device).mul_scalar(-0.5));
        let (b, t) = (3, 37);
        let bits = |x: Tensor<3>| -> Vec<u32> {
            x.into_data()
                .try_to_vec::<f32>()
                .expect("flex activations are f32")
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let mut batch_cache = DeltaState::empty();
        let mut single_caches: Vec<DeltaState> = (0..b).map(|_| DeltaState::empty()).collect();
        for span in [t, 5] {
            let x = Tensor::<3>::random([b, span, cfg.hidden_size], Distribution::Normal(0.0, 0.5), &device);
            let batched = bits(net.forward(x.clone(), &cfg, &mut batch_cache, None));
            // The batch leaves tensor state of its own width, no twins.
            assert!(batch_cache.host_conv.is_none() && batch_cache.host_state.is_none());
            assert_eq!(batch_cache.state.as_ref().expect("batch state").dims()[0], b);
            let row = span * cfg.hidden_size;
            for seq in 0..b {
                let one = x.clone().narrow(0, seq, 1);
                let single = bits(net.forward(one, &cfg, &mut single_caches[seq], None));
                assert_eq!(batched[seq * row..(seq + 1) * row], single[..], "span {span}, sequence {seq}");
            }
        }
        // The state each form carries into a next span, bit for bit: the
        // batch's tensor ring/memory against the singles' host twins.
        let host = |v: &[f32]| -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() };
        let batch_conv = batch_cache.conv.take().expect("batch conv").into_data().try_to_vec::<f32>().expect("conv is f32");
        let batch_state = batch_cache.state.take().expect("batch state").into_data().try_to_vec::<f32>().expect("state is f32");
        let (ring, memory) = (cfg.conv_dim() * (cfg.conv_kernel - 1), cfg.n_v_heads * cfg.d_state * cfg.d_state);
        for seq in 0..b {
            let ring_of = single_caches[seq].host_conv.as_ref().expect("single ring");
            assert_eq!(host(&batch_conv[seq * ring..(seq + 1) * ring]), host(ring_of), "ring, sequence {seq}");
            let memory_of = single_caches[seq].host_state.as_ref().expect("single memory");
            assert_eq!(host(&batch_state[seq * memory..(seq + 1) * memory]), host(memory_of), "memory, sequence {seq}");
        }
    }
}
