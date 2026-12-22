//! Sparse mixture-of-experts `SwiGLU` feed-forward (OLMoE-style): a softmax
//! top-k router over a bank of `SwiGLU` experts stored as **fused 3-D tensors**
//! — exactly the GGUF `ffn_{gate,up,down}_exps` layout, so a checkpoint's
//! expert bank loads as one tensor per projection instead of `num_experts`
//! separate matrices.
//!
//! First cut is **dense-mask compute**: every expert processes every token and
//! the router's sparse weight row (zero for the unrouted experts) scales the
//! results away. That wastes `1 - k/E` of the FLOPs but keeps the whole
//! forward on-device (no data-dependent gather, no host readback of routing
//! decisions) and is numerically identical to the sparse formulation. A
//! gather-based path is a perf follow-up, not a correctness one.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::{DType, Device, Distribution, Int, Tensor, TensorData, activation};
use mummu_num::{f64_from_u64, f64_from_usize, trunc_u64};

/// The expert bank: `num_experts` `SwiGLU` MLPs as three fused params in
/// `[experts, out, in]` layout (the row-major twin of ggml's
/// `ffn_*_exps.weight`). Forward transposes lazily; no per-expert modules.
#[derive(Module, Debug)]
pub struct MoeExperts {
    /// `[num_experts, intermediate, hidden]` — `SiLU` branch.
    pub gate: Param<Tensor<3>>,
    /// `[num_experts, intermediate, hidden]` — multiplicative branch.
    pub up: Param<Tensor<3>>,
    /// `[num_experts, hidden, intermediate]` — back to the model width.
    pub down: Param<Tensor<3>>,
}

/// Router + expert bank. Field names follow the HF `Olmoe` checkpoint layout
/// (`mlp.gate` is the router Linear, `mlp.experts` the bank).
#[derive(Module, Debug)]
pub struct SparseMoe {
    /// The routing projection: `hidden -> num_experts`, no bias.
    pub gate: Linear,
    pub experts: MoeExperts,
}

/// Shape config for [`SparseMoe`].
#[derive(Debug, Clone)]
pub struct SparseMoeConfig {
    pub hidden_size: usize,
    /// Per-expert `SwiGLU` intermediate width (`OLMoE`: 1024 — each expert is
    /// narrow; capacity comes from the count).
    pub expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
}

impl SparseMoeConfig {
    /// Initialize the module (random weights; real weights come from import).
    ///
    /// # Panics
    ///
    /// Panics if `num_experts < 2`, if `num_experts_per_tok` is not in
    /// `1..=num_experts`, or if `hidden_size` or `expert_intermediate_size`
    /// is 0.
    #[must_use]
    pub fn init(&self, device: &Device) -> SparseMoe {
        assert!(
            self.num_experts >= 2,
            "MoE: num_experts must be >= 2 (got {}); use SwiGluMlp for a dense FFN",
            self.num_experts
        );
        assert!(
            (1..=self.num_experts).contains(&self.num_experts_per_tok),
            "MoE: num_experts_per_tok ({}) must be in 1..=num_experts ({})",
            self.num_experts_per_tok,
            self.num_experts
        );
        assert!(
            self.hidden_size >= 1 && self.expert_intermediate_size >= 1,
            "MoE: hidden_size and expert_intermediate_size must be >= 1"
        );
        let (e, h, inter) = (
            self.num_experts,
            self.hidden_size,
            self.expert_intermediate_size,
        );
        // Linear-style uniform init, bound by each projection's fan-in.
        let init = |out: usize, inp: usize, dev: &Device| {
            let bound = 1.0 / f64_from_usize(inp).sqrt();
            Param::from_tensor(Tensor::random(
                [e, out, inp],
                Distribution::Uniform(-bound, bound),
                dev,
            ))
        };
        SparseMoe {
            gate: LinearConfig::new(h, e).with_bias(false).init(device),
            experts: MoeExperts {
                gate: init(inter, h, device),
                up: init(inter, h, device),
                down: init(h, inter, device),
            },
        }
    }
}

impl SparseMoe {
    /// `[b, t, hidden]` → `[b, t, hidden]`.
    ///
    /// Router math mirrors HF `OlmoeSparseMoeBlock`: softmax over **all**
    /// experts in f32, keep the top-`top_k` probabilities as the mixture
    /// weights (renormalized to sum 1 iff `norm_topk_prob` — `OLMoE` ships
    /// `false`). The f32 island matters on f16 backends (softmax of wide
    /// logits); every cast is a no-op on f32.
    ///
    /// # Panics
    ///
    /// Panics if `top_k` is not in `1..=num_experts`, or if `x`'s hidden
    /// width differs from the experts' input width.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>, top_k: usize, norm_topk_prob: bool) -> Tensor<3> {
        let [b, t, h] = x.dims();
        let [n_experts, _inter, h_in] = self.experts.gate.dims();
        assert!(
            (1..=n_experts).contains(&top_k),
            "MoE forward: top_k ({top_k}) must be in 1..=num_experts ({n_experts})"
        );
        assert!(
            h == h_in,
            "MoE forward: input hidden {h} does not match expert hidden {h_in}"
        );
        debug_assert!(
            self.experts.down.dims()[1] == h,
            "MoE forward: down projection must return to the model width"
        );
        let ambient = x.dtype();
        let bt = b * t;
        let xt = x.reshape([bt, h]);

        // Router → dense per-token weight rows [bt, e]: softmax probabilities
        // where an expert is in the token's top-k, exact zero elsewhere. The
        // scatter is an on-device arange-compare — burn's `one_hot` reads the
        // indices back to the host, which would sync every layer.
        let logits = super::linear2(&self.gate, xt.clone()); // [bt, e]
        debug_assert!(
            logits.dims() == [bt, n_experts],
            "router width must be num_experts"
        );
        let probs = activation::softmax(logits.cast(DType::F32), 1);
        let (vals, idx) = probs.topk_with_indices(top_k, 1); // both [bt, k]
        let vals = if norm_topk_prob {
            vals.clone().div(vals.sum_dim(1)) // [bt, k] / [bt, 1]
        } else {
            vals
        };
        let class_end = i64::try_from(n_experts).expect("expert count fits i64");
        let classes =
            Tensor::<1, Int>::arange(0..class_end, &xt.device()).reshape([1, 1, n_experts]);
        let hit = idx
            .reshape([bt, top_k, 1])
            .equal(classes.expand([bt, top_k, n_experts])); // [bt, k, e]
        let weights = hit
            .float()
            .cast(DType::F32)
            .mul(vals.reshape([bt, top_k, 1]))
            .sum_dim(1) // [bt, 1, e]
            .reshape([bt, n_experts])
            .cast(ambient);

        // Dense expert compute: one batched matmul per projection across the
        // whole bank ([1, bt, h] broadcast against [e, h, *]), then the weight
        // rows zero out the unrouted experts in the reduction.
        let xb = xt.reshape([1, bt, h]);
        let bank = super::linear::project_bank;
        let gate = bank(xb.clone(), self.experts.gate.val()); // [e, bt, inter]
        let up = bank(xb, self.experts.up.val());
        let acts = activation::silu(gate).mul(up);
        let out = bank(acts, self.experts.down.val()); // [e, bt, h]
        let w_per_expert = weights.swap_dims(0, 1).reshape([n_experts, bt, 1]);
        out.mul(w_per_expert)
            .sum_dim(0) // [1, bt, h]
            .reshape([b, t, h])
    }
}

/// One expert's `SwiGLU` weights stored **separately** in Linear layout
/// (`[in, out]`), so each expert quantizes independently (its own block
/// scales) and only routed experts are touched at all.
#[derive(Module, Debug)]
pub struct ExpertWeights {
    /// `[hidden, intermediate]` — `SiLU` branch.
    pub gate: Param<Tensor<2>>,
    /// `[hidden, intermediate]` — multiplicative branch.
    pub up: Param<Tensor<2>>,
    /// `[intermediate, hidden]` — back to the model width.
    pub down: Param<Tensor<2>>,
}

impl ExpertWeights {
    /// `SwiGLU` over `x [rows, hidden]` → `[rows, hidden]`, every projection
    /// through the one linear path ([`super::linear::project`]): packed Q4
    /// GEMV/GEMM for quantized experts, a plain matmul for float ones.
    #[must_use]
    pub fn swiglu(&self, x: Tensor<2>) -> Tensor<2> {
        use super::linear::project_param;
        let acts = super::linear::swiglu_param(x, &self.gate, &self.up);
        project_param(acts, &self.down)
    }

    /// [`Self::swiglu`] with each weight prepared by `prep` first (the
    /// dequantize-first fallback after a native-kernel panic).
    fn swiglu_with(&self, x: Tensor<2>, prep: &dyn Fn(&Param<Tensor<2>>) -> Tensor<2>) -> Tensor<2> {
        use super::linear::project;
        let acts = activation::silu(project(x.clone(), prep(&self.gate))).mul(project(x, prep(&self.up)));
        project(acts, prep(&self.down))
    }

    /// Per-row `sum(silu(x · gate)²)`: the router's energy proxy.
    fn gate_energy(&self, x: Tensor<2>) -> Tensor<1> {
        let [rows, _] = x.dims();
        activation::silu(super::linear::project_param(x, &self.gate))
            .powf_scalar(2.0)
            .sum_dim(1)
            .reshape([rows])
    }
}

/// The P9 `MoE` variant of [`SparseMoe`]: the same router, but experts as
/// separate (typically quantized) weight triples and **routed** compute.
///
/// Per token only its top-k experts run, so exactly `n` experts are in
/// service at a time instead of the dense-mask path's all-of-them. Routing
/// indices are read back to the host (small: `[tokens, k]` ints); the
/// dense path's no-readback rationale trades away here for the k/E FLOPs
/// and the per-expert weight independence quantization needs.
#[derive(Module, Debug)]
pub struct SparseMoePerExpert {
    /// The routing projection: `hidden -> num_experts`, no bias, float.
    pub gate: Linear,
    pub experts: Vec<ExpertWeights>,
}

impl SparseMoePerExpert {
    /// `[b, t, hidden]` → `[b, t, hidden]`. Router math identical to
    /// [`SparseMoe::forward`]; expert compute is gather → three 2-D
    /// matmuls (never reshaping the possibly-packed weights) →
    /// scatter-add of the weighted outputs.
    #[must_use]
    pub fn forward(&self, x: Tensor<3>, top_k: usize, norm_topk_prob: bool) -> Tensor<3> {
        let [b, t, h] = x.dims();
        let xt = x.reshape([b * t, h]);
        let routing = self.route(xt.clone(), top_k, norm_topk_prob);
        self.run_local(&xt, &routing).reshape([b, t, h])
    }

    /// The same layer with the experts executed by an [`ExpertPool`] — each
    /// expert wherever and at whatever precision the tier plan put it (P9
    /// stage 3b). Router math stays here on `B`; `layer` indexes the pool.
    pub fn forward_pooled(
        &self,
        x: Tensor<3>,
        top_k: usize,
        norm_topk_prob: bool,
        pool: &ExpertPool,
        layer: usize,
    ) -> Tensor<3> {
        let [b, t, h] = x.dims();
        let xt = x.reshape([b * t, h]);
        let routing = self.route(xt.clone(), top_k, norm_topk_prob);
        pool.run_layer(layer, xt, &routing).reshape([b, t, h])
    }

    /// [`Self::forward_pooled`] plus router lookahead: after routing this
    /// layer, `next`'s router runs on the same hidden state and the pool
    /// stages its likely experts for `layer + 1` (when prefetch is on);
    /// this layer's routing scores the previous prediction.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pooled_lookahead(
        &self,
        x: Tensor<3>,
        top_k: usize,
        norm_topk_prob: bool,
        pool: &ExpertPool,
        layer: usize,
        next: Option<&Self>,
        budget_bytes: u64,
    ) -> Tensor<3> {
        let [b, t, h] = x.dims();
        let xt = x.reshape([b * t, h]);
        let routing = self.route(xt.clone(), top_k, norm_topk_prob);
        pool.score_prediction(layer, &routing);
        if let Some(nx) = next.filter(|_| pool.prefetching()) {
            let device = xt.device();
            let logits = super::linear2(&nx.gate, xt.clone()).cast(DType::F32);
            let scores: Vec<f32> = activation::softmax(logits, 1)
                .sum_dim(0)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            pool.predict_and_stage(layer + 1, &scores, pool.top_k(top_k), budget_bytes, &device);
        }
        pool.run_layer(layer, xt, &routing).reshape([b, t, h])
    }

    /// Router: softmax → top-k → (optionally renormalized) weights, read back
    /// to the host as per-expert (token rows, weights) lists.
    ///
    /// # Panics
    ///
    /// Panics if `top_k` is not in `1..=num_experts`, if the routing
    /// indices or weights fail to read back from the device, or if the
    /// router produced an index outside `0..num_experts`.
    #[must_use]
    pub fn route(&self, xt: Tensor<2>, top_k: usize, norm_topk_prob: bool) -> Routing {
        softmax_route(&self.gate, xt, self.experts.len(), top_k, norm_topk_prob)
    }

    /// The decode step (one token) of [`Self::run_local`] with every active
    /// expert in one call per stage: their `gate`/`up` GEMVs in one parallel
    /// region, their `down` GEMVs in another
    /// ([`crate::flex::kernels::gemv_q4n_auto_multi`]), the weighted sum in
    /// expert order. Each expert's arithmetic is the loop's (same twin, same
    /// activation quantization, same activation ops), so the result is the
    /// same bits; only the many small calls are gone. `None` when not a
    /// single host token over packed experts (or under the check hook).
    fn run_local_grouped(&self, xt: &Tensor<2>, routing: &Routing) -> Option<Tensor<2>> {
        let [bt, h] = xt.dims();
        if bt != 1 || experts_only() || super::refarith::enabled() {
            return None;
        }
        type Twins = [std::sync::Arc<crate::flex::kernels::PackedQ4>; 3];
        let active: Vec<(usize, f32)> = routing
            .per_expert
            .iter()
            .enumerate()
            .filter(|(_, (rows, _))| !rows.is_empty())
            .map(|(e, (_, w))| (e, w[0]))
            .collect();
        if active.is_empty() {
            return None;
        }
        let twins: Vec<Twins> = active
            .iter()
            .map(|&(e, _)| {
                let w = &self.experts[e];
                let t = |p: &Param<Tensor<2>>| super::packed_gemv::host_twin(&p.val());
                Some([t(&w.gate)?, t(&w.up)?, t(&w.down)?])
            })
            .collect::<Option<_>>()?;
        let device = xt.device();
        let x: Vec<f32> = xt.clone().into_data().convert::<f32>().try_to_vec::<f32>().ok()?;
        let jobs: Vec<(&crate::flex::kernels::PackedQ4, &[f32])> =
            twins.iter().flat_map(|t| [(&*t[0], &x[..]), (&*t[1], &x[..])]).collect();
        let gu = crate::flex::kernels::gemv_q4n_auto_multi(&jobs);
        let up1 = |v: &[f32]| Tensor::<2>::from_data(burn::tensor::TensorData::new(v.to_vec(), [1, v.len()]), (&device, crate::backend::float_dtype(&device)));
        // The loop's activation ops, on the same tensors.
        let acts: Vec<Vec<f32>> = gu
            .chunks(2)
            .map(|p| {
                activation::silu(up1(&p[0])).mul(up1(&p[1])).into_data().convert::<f32>().try_to_vec::<f32>().expect("act")
            })
            .collect();
        let jobs: Vec<(&crate::flex::kernels::PackedQ4, &[f32])> =
            twins.iter().zip(&acts).map(|(t, a)| (&*t[2], &a[..])).collect();
        let ys = crate::flex::kernels::gemv_q4n_auto_multi(&jobs);
        let mut out = vec![0f32; h];
        for ((_, w), y) in active.iter().zip(&ys) {
            for (d, &v) in out.iter_mut().zip(y) {
                // Two roundings, as the loop's scale-then-scatter-add.
                let scaled = v * w;
                *d += scaled;
            }
        }
        Some(Tensor::<2>::from_data(burn::tensor::TensorData::new(out, [1, h]), (&device, crate::backend::float_dtype(&device))))
    }

    /// Expert compute on this module's own (same-backend) experts: gather →
    /// three 2-D matmuls (never reshaping the possibly-packed weights) →
    /// scatter-add of the weighted outputs. `[bt, h]` → `[bt, h]`.
    #[must_use]
    pub fn run_local(&self, xt: &Tensor<2>, routing: &Routing) -> Tensor<2> {
        if let Some(y) = self.run_local_grouped(xt, routing) {
            return y;
        }
        let [bt, h] = xt.dims();
        let ambient = xt.dtype();
        let device = xt.device();
        let mut out = Tensor::<2>::zeros([bt, h], &device);
        for (expert, (rows, weights)) in routing.per_expert.iter().enumerate() {
            if rows.is_empty() {
                continue; // not in service this batch
            }
            let n = rows.len();
            let rows = rows.clone();
            let weights = weights.clone();
            let rows_t = Tensor::<1, Int>::from_data(
                burn::tensor::TensorData::new(rows, [n]),
                (&device, crate::backend::int_dtype(&device)),
            );
            let x_e = xt.clone().select(0, rows_t.clone()); // [n, h]
            let y = self.experts[expert].swiglu(x_e); // [n, h]
            let scale = Tensor::<1>::from_data(
                burn::tensor::TensorData::new(weights, [n]),
                (&device, crate::backend::float_dtype(&device)),
            )
            .reshape([n, 1])
            .cast(ambient);
            // select_assign accumulates (scatter-add) — a token served by
            // several experts sums their weighted outputs.
            out = out.select_assign(0, rows_t, y.mul(scale), burn::tensor::IndexingUpdateOp::Add);
        }
        out
    }
}

/// A sparse `MoE` feed-forward whose expert weights are either one fused
/// float bank ([`SparseMoe`], dense-mask compute) or separate, possibly
/// quantized, triples ([`SparseMoePerExpert`], routed compute — optionally
/// through an [`ExpertPool`]). A model holds this and never branches on the
/// storage itself: the import decides the variant, the forward is one call.
#[derive(Module, Debug)]
pub enum MoeFfn {
    Fused(SparseMoe),
    PerExpert(SparseMoePerExpert),
}

impl MoeFfn {
    /// `[b, t, hidden]` → `[b, t, hidden]`. With `pool = Some((pool, layer))`
    /// a per-expert layer's experts execute in the pool (its own experts are
    /// placeholders then); a fused layer ignores the pool.
    #[must_use]
    pub fn forward(
        &self,
        x: Tensor<3>,
        top_k: usize,
        norm_topk_prob: bool,
        pool: Option<(&ExpertPool, usize)>,
    ) -> Tensor<3> {
        self.forward_next(x, top_k, norm_topk_prob, pool, None)
    }

    /// [`Self::forward`] with the next layer's `MoE` (when there is one):
    /// a pooled per-expert layer takes the pool's (auto-tuned) top-k cap and
    /// runs [`SparseMoePerExpert::forward_pooled_lookahead`], so with
    /// prefetch on the next layer's likely experts are staged meanwhile.
    #[must_use]
    pub fn forward_next(
        &self,
        x: Tensor<3>,
        top_k: usize,
        norm_topk_prob: bool,
        pool: Option<(&ExpertPool, usize)>,
        next: Option<&Self>,
    ) -> Tensor<3> {
        match (self, pool) {
            (Self::Fused(m), _) => m.forward(x, top_k, norm_topk_prob),
            (Self::PerExpert(m), Some((pool, layer))) => {
                let next = match next {
                    Some(Self::PerExpert(n)) => Some(n),
                    _ => None,
                };
                m.forward_pooled_lookahead(
                    x,
                    pool.top_k(top_k),
                    norm_topk_prob,
                    pool,
                    layer,
                    next,
                    pool.prefetch_budget(),
                )
            }
            (Self::PerExpert(m), None) => m.forward(x, top_k, norm_topk_prob),
        }
    }

    /// The routing projection, whichever way the experts are stored.
    #[must_use]
    pub fn router(&self) -> &Linear {
        match self {
            Self::Fused(m) => &m.gate,
            Self::PerExpert(m) => &m.gate,
        }
    }

    /// Mutable [`Self::router`], for importers.
    pub fn router_mut(&mut self) -> &mut Linear {
        match self {
            Self::Fused(m) => &mut m.gate,
            Self::PerExpert(m) => &mut m.gate,
        }
    }

    /// The per-expert triples, `None` for a fused bank.
    pub fn experts_mut(&mut self) -> Option<&mut Vec<ExpertWeights>> {
        match self {
            Self::Fused(_) => None,
            Self::PerExpert(m) => Some(&mut m.experts),
        }
    }
}

/// The softmax router of a native `MoE`: `gate` (`hidden → e`) through the
/// shared linear path, softmax → top-k → (optionally renormalized) weights,
/// read back as per-expert (token rows, weights) lists.
///
/// # Panics
/// `top_k` outside `1..=e`, or a readback failure.
#[must_use]
pub fn softmax_route(gate: &Linear, xt: Tensor<2>, e: usize, top_k: usize, norm_topk_prob: bool) -> Routing {
    let [bt, _h] = xt.dims();
    assert!(
        (1..=e).contains(&top_k),
        "MoE forward: top_k ({top_k}) must be in 1..=num_experts ({e})"
    );

    let logits = super::linear2(gate, xt); // [bt, e]
    let probs = activation::softmax(logits.cast(DType::F32), 1);
    let (vals, idx) = probs.topk_with_indices(top_k, 1); // both [bt, k]
    let vals = if norm_topk_prob {
        vals.clone().div(vals.sum_dim(1))
    } else {
        vals
    };

    // Host routing: which tokens each expert serves, with what weight.
    let idx_host: Vec<i64> = idx
        .into_data()
        .convert::<i64>()
        .try_to_vec::<i64>()
        .expect("routing indices read back");
    let vals_host: Vec<f32> = vals
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .expect("routing weights read back");
    let mut routed: Vec<(Vec<i32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); e];
    for token in 0..bt {
        for slot in 0..top_k {
            let expert = usize::try_from(idx_host[token * top_k + slot])
                .expect("router indices are in 0..e");
            routed[expert]
                .0
                .push(i32::try_from(token).expect("token row fits i32"));
            routed[expert].1.push(vals_host[token * top_k + slot]);
        }
    }
    Routing {
        tokens: bt,
        per_expert: routed,
    }
}

/// One batch's routing decision, host-side: for every expert, the token
/// rows (into the flattened `[b·t, h]` input) it serves and their weights.
#[derive(Debug, Clone)]
pub struct Routing {
    pub tokens: usize,
    pub per_expert: Vec<(Vec<i32>, Vec<f32>)>,
}

// ===========================================================================
// P9 stage 3(b): tiered expert execution. An expert lives on *some* device
// at *some* stored precision behind `ExpertExec`; the pool holds one per
// (layer, expert), swaps them at runtime, and counts routing hits for the
// tier planner (`crate::tier`). Data crosses devices through host f32 —
// per step only the routed rows (decode: one row per active expert).
// ===========================================================================

/// One expert, resident somewhere, runnable from the host.
pub trait ExpertExec: Send + Sync {
    /// Where/how this expert is resident.
    fn tier(&self) -> crate::tier::Tier;
    /// Bytes it holds on its device.
    fn resident_bytes(&self) -> u64;
    /// `SwiGLU` on `rows × hidden` f32 (row-major) → `rows × hidden`.
    ///
    /// The host-buffer form. Prefer [`Self::run_tensor`], which keeps the
    /// data on-device when the caller is already on this expert's device.
    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32>;

    /// Like [`Self::run_tensor`], but the result stays wherever this expert
    /// computed it — the caller moves it later, batched with every other
    /// partial, so the enqueue returns without waiting on the device.
    ///
    /// Default: `run_tensor`, whose result is already caller-resident — the
    /// later move is then a no-op. Device-pinned executors override to skip
    /// their trailing move.
    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.run_tensor(x)
    }

    /// Stop handing this executor's packed weights to the native quantized
    /// matmul — dequantize before every multiply instead. Called after a
    /// caught kernel-gap panic; default is a no-op for executors that never
    /// take the native path.
    fn disable_native(&self) {}

    /// Bring this expert's weights onto `device` (the working set's
    /// prefetch). Default: nothing — an executor pinned to one device is
    /// already where it will run, so staging it is a no-op rather than an
    /// error.
    /// Does [`Self::stage`] do anything (a host-backed copy that can be
    /// brought to a device, or a file-backed bank that can be read ahead)?
    /// Lookahead prefetch, the miss split and stage-based hot placement are
    /// offered only for pools that hold such executors.
    fn stageable(&self) -> bool {
        false
    }

    /// Device bytes staging this executor would take (what lookahead and
    /// hot placement budget against), staged or not.
    fn stage_bytes(&self) -> u64 {
        self.resident_bytes()
    }
    fn stage(&self, _device: &Device) {}

    /// Does [`Self::stage`] stage in place (read-ahead of a file-backed
    /// bank) rather than through a copy? Default: no.
    fn stages_in_place(&self) -> bool {
        false
    }

    /// A copy of this expert on `device` — same weights, same arithmetic —
    /// that the pool serves in its place while staged
    /// ([`ExpertPool::stage_unit`]). `None`: this kind cannot be copied
    /// there. Every expert kind that can move implements this, so staging,
    /// lookahead, the miss split and placement work for every model.
    fn copy_to(&self, _device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        None
    }

    /// Release a staged device copy (the working set's eviction). Default:
    /// nothing, for the same reason.
    fn evict(&self) {}

    /// Is a device copy currently held? Pinned executors answer `true` —
    /// they are always "resident" on their own device.
    fn is_staged(&self) -> bool {
        true
    }

    /// Does this executor compute on the host CPU right now? Host work is
    /// what the row split spreads across cores. Default: no.
    fn on_host(&self) -> bool {
        false
    }
    /// Do this expert's weights live on `device`, so that
    /// [`Self::run_tensor_resident`] moves nothing? Default: unknown, no.
    fn resident_on(&self, _device: &Device) -> bool {
        false
    }

    /// The host-packed Q4 twins of `[gate, up, down]` when this expert runs
    /// on the host over packed weights: the pool's one-token decode then
    /// runs every such active expert in one grouped call per stage.
    fn host_twins(&self) -> Option<[std::sync::Arc<crate::flex::kernels::PackedQ4>; 3]> {
        None
    }

    /// The native k-quant sites of `[gate, up, down]` when this expert's
    /// weights are file blocks on an accelerator: the pool's device-routed
    /// path stacks a layer's sites into banks one launch indexes by id.
    fn kquant_sites(&self) -> Option<[std::sync::Arc<super::kquant::Site>; 3]> {
        None
    }

    /// `SwiGLU` on `[rows, hidden]` **as a tensor**: burn 0.22 has one tensor
    /// type across devices, so this moves data only when the caller's device
    /// differs from the expert's — and not at all when they match, which is
    /// the difference between a per-layer host round trip and none.
    ///
    /// The default keeps the old behavior for executors that only implement
    /// the host form.
    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let [rows, hidden] = x.dims();
        let device = x.device();
        let host = x
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("expert input read back");
        let out = self.run(&host, rows, hidden);
        Tensor::<2>::from_data(
            burn::tensor::TensorData::new(out, [rows, hidden]),
            (&device, crate::backend::float_dtype(&device)),
        )
    }
    /// Per-row energy of this expert's gate activations, `Σ silu(x·g)²` —
    /// the training-free router signal for skipping (P9 stage 3c). Costs
    /// the gate matmul only. The default never skips.
    fn gate_energy(&self, _x: &[f32], rows: usize, _hidden: usize) -> Vec<f32> {
        vec![f32::INFINITY; rows]
    }
    /// A view expert's neuron ranges in its layer's whole weights
    /// ([`ExpertPool::set_whole`]), ascending: what the grouped path gathers
    /// to run every active expert of a layer in one call. `None` for an
    /// expert that holds weights of its own (or a staged copy).
    /// The pool's router gate sample stride, for a unit that computes its
    /// own gate energy ([`ExpertPool::set_probe_stride`]).
    fn set_probe_stride(&self, _stride: usize) {}

    fn view_ranges(&self) -> Option<&[std::ops::Range<usize>]> {
        None
    }

    /// Sequence form: the output channels (indices into the layer's output)
    /// this expert writes, in the order [`Self::run_seq`] emits them. Empty
    /// for a row expert of a pool that never runs sequences.
    fn out_channels(&self) -> &[usize] {
        &[]
    }

    /// Time steps of input this expert reads left / right of an output step
    /// (a conv's receptive field; recurrent and row experts: none).
    fn halo(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Sequence form: run on the whole input `x` of a sequence layer and
    /// return this expert's channels. `expert` is its index in the layer,
    /// the key of its carried state. Default: a row expert over `[b, t, c]`.
    fn run_seq(&self, x: Tensor<3>, _expert: usize, _state: &mut SeqState) -> Tensor<3> {
        let [b, t, c] = x.dims();
        let y = self.run_tensor(x.reshape([b * t, c]));
        let o = y.dims()[1];
        y.reshape([b, t, o])
    }

    /// Router signal of a sequence expert for input `x` (higher: more
    /// output). Default: always run.
    fn seq_energy(&self, _x: &Tensor<3>) -> f32 {
        f32::INFINITY
    }

    /// Int8 form: the output lane groups (bit `g` = channels
    /// `g·LANE..(g+1)·LANE`) this expert owns in its layer's int8 kernel
    /// ([`ExpertPool::run_int8`]). 0: not an int8 expert.
    fn int8_groups(&self) -> u64 {
        0
    }
}

/// A staged copy ([`ExpertExec::copy_to`]) as the pool serves it: operands
/// move to the copy's device and results back to the caller's, so a copy
/// whose own run paths assume caller-resident operands (a layer view's
/// conv or projection) still runs when the miss split or a placement tier
/// puts it on another device. `move_to` is a no-op when the devices match.
struct OnDevice {
    inner: std::sync::Arc<dyn ExpertExec>,
    device: Device,
}

impl ExpertExec for OnDevice {
    fn tier(&self) -> crate::tier::Tier {
        self.inner.tier()
    }
    fn resident_bytes(&self) -> u64 {
        self.inner.resident_bytes()
    }
    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        self.inner.run(x, rows, hidden)
    }
    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.inner.run_tensor_resident(crate::backend::move_to(x, &self.device))
    }
    fn disable_native(&self) {
        self.inner.disable_native();
    }
    fn stageable(&self) -> bool {
        self.inner.stageable()
    }
    fn stage_bytes(&self) -> u64 {
        self.inner.stage_bytes()
    }
    fn stage(&self, device: &Device) {
        self.inner.stage(device);
    }
    fn stages_in_place(&self) -> bool {
        self.inner.stages_in_place()
    }
    fn copy_to(&self, device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        self.inner.copy_to(device)
    }
    fn evict(&self) {
        self.inner.evict();
    }
    fn is_staged(&self) -> bool {
        self.inner.is_staged()
    }
    fn on_host(&self) -> bool {
        self.inner.on_host()
    }
    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let caller = x.device();
        crate::backend::move_to(self.inner.run_tensor(crate::backend::move_to(x, &self.device)), &caller)
    }
    fn gate_energy(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        self.inner.gate_energy(x, rows, hidden)
    }
    fn set_probe_stride(&self, stride: usize) {
        self.inner.set_probe_stride(stride);
    }
    fn view_ranges(&self) -> Option<&[std::ops::Range<usize>]> {
        self.inner.view_ranges()
    }
    fn out_channels(&self) -> &[usize] {
        self.inner.out_channels()
    }
    fn halo(&self) -> (usize, usize) {
        self.inner.halo()
    }
    fn run_seq(&self, x: Tensor<3>, expert: usize, state: &mut SeqState) -> Tensor<3> {
        let caller = x.device();
        crate::backend::move_to(self.inner.run_seq(crate::backend::move_to(x, &self.device), expert, state), &caller)
    }
    fn seq_energy(&self, x: &Tensor<3>) -> f32 {
        self.inner.seq_energy(&crate::backend::move_to(x.clone(), &self.device))
    }
    fn int8_groups(&self) -> u64 {
        self.inner.int8_groups()
    }
}

/// [`ExpertWeights`] on a concrete backend's device, exposed as an
/// [`ExpertExec`]. Generic over `B`, so a pool can mix CPU, wgpu and CUDA
/// experts — each at its own precision — behind one trait object.
pub struct DeviceExpert {
    pub weights: ExpertWeights,
    pub device: Device,
    pub tier: crate::tier::Tier,
    pub bytes: u64,
    /// Cleared the first time this group's native quantized matmul panics
    /// (the width-dependent cubecl kernel gap); afterwards every multiply
    /// dequantizes first. Per GROUP, because the gap is per shape.
    pub native_ok: std::sync::atomic::AtomicBool,
    /// Native sites this expert alone holds (a staged copy's blocks), freed
    /// with it.
    pub sites: super::kquant::SiteGuard,
}

impl DeviceExpert {
    /// `weights` resident on `device` at `tier`, holding `bytes`.
    #[must_use]
    pub fn new(weights: ExpertWeights, device: Device, tier: crate::tier::Tier, bytes: u64) -> Self {
        Self { weights, device, tier, bytes, native_ok: std::sync::atomic::AtomicBool::new(true), sites: super::kquant::SiteGuard::default() }
    }
}

impl ExpertWeights {
    /// Bytes a staged copy holds: a native k-quant site keeps its file
    /// blocks ([`Self::copied_native`]); any other native weight (a site at
    /// another precision, a burn-quantized tensor) is dequantized to f32 by
    /// [`Self::copied_to`]; `None`: the copy keeps the tensors' own storage.
    #[must_use]
    pub fn staged_bytes(&self) -> Option<u64> {
        let ws = [&self.gate, &self.up, &self.down];
        if let Some(b) = ws.iter().map(|p| super::kquant::copy_site_bytes(p)).sum::<Option<u64>>() {
            return Some(b);
        }
        ws.iter().any(|p| super::kquant::site(&p.id).is_some() || matches!(p.val().dtype(), DType::QFloat(_))).then(|| {
            ws.iter().map(|p| p.val().dims().iter().product::<usize>() as u64 * 4).sum()
        })
    }

    /// These weights' own k-quant blocks on `device`, when all three are
    /// native sites it has kernels for; the copies live until the guard
    /// drops.
    #[must_use]
    pub fn copied_native(&self, device: &Device) -> Option<(Self, super::kquant::SiteGuard)> {
        let mut g = super::kquant::SiteGuard::default();
        let gate = super::kquant::copy_site(&self.gate, device, &mut g)?;
        let up = super::kquant::copy_site(&self.up, device, &mut g)?;
        let down = super::kquant::copy_site(&self.down, device, &mut g)?;
        Some((Self { gate, up, down }, g))
    }

    /// These weights moved onto `device` (handles, no re-rounding).
    #[must_use]
    pub fn copied_to(&self, device: &Device) -> Self {
        let mv = |p: &Param<Tensor<2>>| burn::module::Param::from_tensor(move_weight(super::kquant::value(p), device));
        Self { gate: mv(&self.gate), up: mv(&self.up), down: mv(&self.down) }
    }
}

/// `w` on `device`, the same values. A quantized (`QFloat`) tensor is
/// dequantized before it moves: `to_device` of host Q8 storage onto CUDA
/// (and rebuilding it there from its packed `TensorData`) computed garbage
/// — a staged OLMoE expert returned ~1e-29 and the miss split made every
/// logit NaN. The f32 values are exactly the host's dequantized ones, so
/// the copy computes what the host computes (max diff ~1e-9).
pub(crate) fn move_weight(w: Tensor<2>, device: &Device) -> Tensor<2> {
    if w.device() == *device {
        return w;
    }
    match w.dtype() {
        DType::QFloat(_) => crate::backend::move_to(w.dequantize(), device),
        _ => crate::backend::move_to(w, device),
    }
}

impl ExpertExec for DeviceExpert
where
    ExpertWeights: Send + Sync,
    Device: Send + Sync,
{
    fn tier(&self) -> crate::tier::Tier {
        self.tier
    }

    /// A host-resident expert can be brought to a device; one already on
    /// an accelerator is where it runs fastest.
    fn stageable(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn is_staged(&self) -> bool {
        !crate::backend::is_flex(&self.device)
    }

    /// A copy holds the weights as [`ExpertWeights::copied_to`] makes them:
    /// a natively held (k-quant) weight is dequantized to f32 there, four
    /// bytes a parameter, not its file bytes.
    fn stage_bytes(&self) -> u64 {
        self.weights.staged_bytes().unwrap_or(self.bytes)
    }

    fn copy_to(&self, device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        let bytes = self.weights.staged_bytes().unwrap_or(self.bytes);
        if let Some((w, sites)) = self.weights.copied_native(device) {
            let mut copy = Self::new(w, device.clone(), self.tier, bytes);
            copy.sites = sites;
            return Some(std::sync::Arc::new(copy));
        }
        Some(std::sync::Arc::new(Self::new(self.weights.copied_to(device), device.clone(), self.tier, bytes)))
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let xt = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(x.to_vec(), [rows, hidden]),
            (&self.device, crate::backend::float_dtype(&self.device)),
        );
        self.weights
            .swiglu(xt)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        // `to_device` is a no-op when the tensor is already here, so a
        // cluster group living on the caller's device costs zero transfers.
        let caller = x.device();
        crate::backend::move_to(self.run_tensor_resident(x), &caller)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        let xt = crate::backend::move_to(x, &self.device);
        // After a caught kernel-gap panic, `native_ok` is false and packed
        // weights are dequantized up front — the path that is correct at
        // every width, at measured-identical speed for a single group.
        // Otherwise the one linear path: at decode shape with a Q4S weight
        // the packed GEMV reads the stored nibbles directly; its launch
        // errors surface at the caller's readback, inside the same catch
        // that guards q_matmul, so the downgrade contract is unchanged.
        if self.native_ok.load(std::sync::atomic::Ordering::Relaxed) {
            self.weights.swiglu(xt)
        } else {
            self.weights.swiglu_with(xt, &|p| {
                let t = super::kquant::value(p);
                match t.dtype() {
                    DType::QFloat(_) => t.dequantize(),
                    _ => t,
                }
            })
        }
    }

    fn on_host(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.device == *device
    }

    fn host_twins(&self) -> Option<[std::sync::Arc<crate::flex::kernels::PackedQ4>; 3]> {
        if !self.on_host() {
            return None;
        }
        let t = |p: &Param<Tensor<2>>| super::packed_gemv::host_twin(&p.val());
        Some([t(&self.weights.gate)?, t(&self.weights.up)?, t(&self.weights.down)?])
    }

    fn kquant_sites(&self) -> Option<[std::sync::Arc<super::kquant::Site>; 3]> {
        if self.on_host() {
            return None;
        }
        let s = |p: &Param<Tensor<2>>| super::kquant::site(&p.id);
        Some([s(&self.weights.gate)?, s(&self.weights.up)?, s(&self.weights.down)?])
    }

    fn disable_native(&self) {
        self.native_ok
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    fn gate_energy(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        let xt = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(x.to_vec(), [rows, hidden]),
            (&self.device, crate::backend::float_dtype(&self.device)),
        );
        self.weights
            .gate_energy(xt)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("gate energy read back")
    }
}

/// A pooled expert's weight, ready to multiply (see
/// [`crate::nn::linear::matmul_ready`]).
#[cfg(test)]
fn compute_weight(w: &Param<Tensor<2>>) -> Tensor<2> {
    super::linear::matmul_ready(w.val())
}

#[cfg(test)]
fn is_wgpu(device: &Device) -> bool {
    super::linear::is_wgpu(device)
}

/// The tiered expert bank of one model: `[layer][expert]` executors,
/// hot-swappable, with routing hit counters. Shared (`Arc`) between the
/// model that runs it and the planner that re-tiers it.
pub struct ExpertPool {
    slots: Vec<Vec<std::sync::RwLock<std::sync::Arc<dyn ExpertExec>>>>,
    /// Per unit, a staged copy on another device (placement or lookahead),
    /// served in place of the home executor while held.
    pub(super) staged: Vec<Vec<std::sync::RwLock<Option<std::sync::Arc<dyn ExpertExec>>>>>,
    /// The placement controller ([`super::placement`]), when one is attached.
    pub(super) placement: std::sync::Mutex<Option<super::placement::Placement>>,
    hits: Vec<Vec<std::sync::atomic::AtomicU64>>,
    /// Output energy per executor (milli-units), for calibration hotness.
    energy: Vec<Vec<std::sync::atomic::AtomicU64>>,
    /// Dense-path rows offered / computed (skip accounting).
    dense_rows: [std::sync::atomic::AtomicU64; 2],
    /// Per layer, the layer's whole (unsplit) `SwiGLU` weights when its
    /// units are views into them (a converted dense FFN): keep-all then
    /// runs them as ONE matmul per projection — bit-exact with the dense
    /// FFN (same weights, same summation order), no routing. `None` for
    /// pools of separately stored experts.
    whole: Vec<std::sync::RwLock<Option<(ExpertWeights, Option<super::hadamard::LayerHadamard>)>>>,
    /// Per layer, how many leading units the whole weights cover (the near
    /// tier); the units after them are the far tier: clusters held on other
    /// devices (a partitioned pack's remote share), run beside the whole
    /// layer and summed onto it.
    near: Vec<std::sync::atomic::AtomicUsize>,
    /// The router's keep-fraction (f32 bits): per row, the remote units
    /// whose gate energy covers this share of the row's total run, the rest
    /// are skipped. `1.0` = every unit runs (the exact path).
    keep: std::sync::atomic::AtomicU32,
    /// The router's gate sample stride ([`probe_ranges`]): 1 = whole gate.
    probe_stride: std::sync::atomic::AtomicUsize,
    /// Cap on a routed MoE's top-k (0 = the model's own k).
    k_cap: std::sync::atomic::AtomicUsize,
    /// Hot/cold placement: `hot[layer][e]` marks units in the fast tier.
    hot: Vec<Vec<std::sync::atomic::AtomicBool>>,
    /// Where cold units run (the slow-core pool); `None` = with the hot ones.
    cold_pool: std::sync::RwLock<Option<std::sync::Arc<rayon::ThreadPool>>>,
    /// Router-lookahead prefetch: on/off, and per layer the experts staged
    /// on prediction (scored against the real routing).
    prefetch: std::sync::atomic::AtomicBool,
    predicted: std::sync::Mutex<std::collections::HashMap<usize, Vec<usize>>>,
    /// Prediction (hits, predicted) since enable — self-disable input.
    predict_score: [std::sync::atomic::AtomicU64; 2],
    /// Bytes one lookahead may stage (`u64::MAX`: only `k` bounds it).
    prefetch_budget: std::sync::atomic::AtomicU64,
    /// Per layer, the experts a prediction staged (not already resident):
    /// evicted again once that layer has run, unless placement made them
    /// hot — lookahead never grows residency beyond one layer ahead.
    transient: std::sync::Mutex<std::collections::HashMap<usize, Vec<usize>>>,
    /// Miss split target: `Some(device)` sends a tuned share of a routed
    /// layer's non-resident experts there (staged for the call) while the
    /// host computes the rest; `None` = every miss computes on the host.
    miss_device: std::sync::RwLock<Option<Device>>,
    /// Per layer, the AIMD controller over that share (per-mille).
    miss_ctl: std::sync::Mutex<std::collections::HashMap<usize, crate::adapt::Controller>>,
    /// Per layer and kept-fraction quarter: measured ns of a partial
    /// sequence layer gathered / whole-then-picked, and calls so far.
    seq_cost: Vec<[[std::sync::atomic::AtomicU64; 5]; 8]>,
    /// Per layer, its experts' native accelerator blocks stacked into one
    /// bank per projection ([`Self::run_routed_device`]); `None` once found
    /// not to apply (host experts, mixed kinds, no room).
    banks: Vec<std::sync::OnceLock<Option<std::sync::Arc<[super::kquant_gpu::GpuBank; 3]>>>>,
    /// The device-routed race ([`Self::run_routed_device`]).
    grouped: GroupedRace,
}

/// The device-routed path's race against the per-expert path, decided once
/// per pool: 0 racing, 1 device-routed, 2 per-expert.
#[derive(Default)]
struct GroupedRace {
    verdict: std::sync::atomic::AtomicU8,
    /// (per-expert ns, device-routed ns, relative L2 difference) per raced call.
    samples: std::sync::Mutex<Vec<(u64, u64, f32)>>,
}

/// Calls the device-routed race samples before it decides.
const GROUPED_RACE_CALLS: usize = 48;

impl ExpertPool {
    /// Build from `[layer][expert]` executors (every layer the same width).
    #[must_use]
    pub fn new(slots: Vec<Vec<std::sync::Arc<dyn ExpertExec>>>) -> Self {
        let counters = || -> Vec<Vec<std::sync::atomic::AtomicU64>> {
            slots
                .iter()
                .map(|l| {
                    (0..l.len())
                        .map(|_| std::sync::atomic::AtomicU64::new(0))
                        .collect()
                })
                .collect()
        };
        let hits = counters();
        let energy = counters();
        let hot = slots
            .iter()
            .map(|l| (0..l.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect())
            .collect();
        let whole = (0..slots.len()).map(|_| std::sync::RwLock::new(None)).collect();
        let near = slots.iter().map(|l| std::sync::atomic::AtomicUsize::new(l.len())).collect();
        let staged = slots.iter().map(|l| (0..l.len()).map(|_| std::sync::RwLock::new(None)).collect()).collect();
        Self {
            staged,
            placement: std::sync::Mutex::new(None),
            whole,
            near,
            keep: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            probe_stride: std::sync::atomic::AtomicUsize::new(1),
            k_cap: std::sync::atomic::AtomicUsize::new(0),
            hot,
            cold_pool: std::sync::RwLock::new(None),
            prefetch: std::sync::atomic::AtomicBool::new(false),
            predicted: std::sync::Mutex::new(std::collections::HashMap::new()),
            predict_score: [
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
            ],
            prefetch_budget: std::sync::atomic::AtomicU64::new(u64::MAX),
            transient: std::sync::Mutex::new(std::collections::HashMap::new()),
            miss_device: std::sync::RwLock::new(None),
            miss_ctl: std::sync::Mutex::new(std::collections::HashMap::new()),
            seq_cost: (0..slots.len()).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)))).collect(),
            banks: (0..slots.len()).map(|_| std::sync::OnceLock::new()).collect(),
            grouped: GroupedRace::default(),
            slots: slots
                .into_iter()
                .map(|l| l.into_iter().map(std::sync::RwLock::new).collect())
                .collect(),
            hits,
            energy,
            dense_rows: [
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
            ],
        }
    }

    /// Units of `layer` the whole weights cover (the near tier; the rest
    /// are the far tier).
    #[must_use]
    pub fn near(&self, layer: usize) -> usize {
        self.near[layer].load(std::sync::atomic::Ordering::Relaxed).min(self.row_len(layer))
    }

    /// Mark the first `n` units of `layer` as the near tier (what its whole
    /// weights cover).
    pub fn set_near(&self, layer: usize, n: usize) {
        self.near[layer].store(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Does `layer` have far-tier units?
    #[must_use]
    pub fn has_far(&self, layer: usize) -> bool {
        self.near(layer) < self.row_len(layer)
    }

    /// The far-tier units of `layer`.
    #[must_use]
    pub fn far_units(&self, layer: usize) -> Vec<std::sync::Arc<dyn ExpertExec>> {
        (self.near(layer)..self.row_len(layer)).map(|e| self.home(layer, e)).collect()
    }

    /// Give `layer` its whole `SwiGLU` weights (its units being views into
    /// them): keep-all then runs one fused matmul per projection.
    pub fn set_whole(&self, layer: usize, weights: ExpertWeights) {
        self.set_whole_folded(layer, weights, None);
    }

    /// [`Self::set_whole`] for weights stored partly in a folded Hadamard
    /// basis: the fused run transforms each folded projection's input, as
    /// [`super::SwiGluMlp::forward_parts`] does.
    pub fn set_whole_folded(&self, layer: usize, weights: ExpertWeights, had: Option<super::hadamard::LayerHadamard>) {
        *self.whole[layer]
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((weights, had));
    }

    /// `layer`'s fold argument, when its whole weights are folded.
    #[must_use]
    pub fn whole_folds(&self, layer: usize) -> Option<super::hadamard::LayerHadamard> {
        self.whole[layer]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|(_, h)| h.clone())
    }

    /// `layer`'s whole weights, when its units are views into them.
    #[must_use]
    pub fn whole_weights(&self, layer: usize) -> Option<ExpertWeights> {
        self.whole[layer]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(w, _)| w.clone())
    }

    /// The near tier of `layer` at keep-all: its whole weights, fused
    /// (`None` without whole weights).
    #[must_use]
    pub fn run_near(&self, layer: usize, xt: Tensor<2>) -> Option<Tensor<2>> {
        let guard = self.whole[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (w, had) = guard.as_ref()?;
        let _s = crate::prof::scope("dense.whole");
        Some(match had {
            None => w.swiglu(xt),
            Some(h) => {
                use super::hadamard::Fold;
                use super::linear::project_param as project;
                let f = h.folds;
                let xr = (f.has(Fold::Gate) || f.has(Fold::Up)).then(|| h.consts.forward(xt.clone()));
                let pick = |on: bool| if on { xr.clone().expect("rotated input") } else { xt.clone() };
                let g = activation::silu(project(pick(f.has(Fold::Gate)), &w.gate));
                let act = g.mul(project(pick(f.has(Fold::Up)), &w.up));
                let act = if f.has(Fold::Down) { h.consts.forward(act) } else { act };
                project(act, &w.down)
            }
        })
    }

    /// Does `layer` run fused at keep-all?
    #[must_use]
    pub fn has_whole(&self, layer: usize) -> bool {
        self.whole[layer]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Output energy accumulated per executor since the last call (flat,
    /// layer-major, ragged rows concatenated); resets.
    pub fn take_energy(&self) -> Vec<f64> {
        self.energy
            .iter()
            .flat_map(|l| {
                l.iter()
                    .map(|e| f64_from_u64(e.swap(0, std::sync::atomic::Ordering::Relaxed)) / 1e3)
            })
            .collect()
    }

    /// Dense-path skip accounting since the last call: (rows computed, rows
    /// offered) summed over executors; resets.
    pub fn take_dense_rows(&self) -> (u64, u64) {
        (
            self.dense_rows[0].swap(0, std::sync::atomic::Ordering::Relaxed),
            self.dense_rows[1].swap(0, std::sync::atomic::Ordering::Relaxed),
        )
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn experts_per_layer(&self) -> usize {
        self.slots.first().map_or(0, Vec::len)
    }

    /// Flat index of `(layer, expert)` — the tier planner's expert order.
    #[must_use]
    pub fn flat(&self, layer: usize, expert: usize) -> usize {
        layer * self.experts_per_layer() + expert
    }

    /// The executor serving `(layer, expert)`: its staged copy when one is
    /// held (see [`Self::stage_unit`]), else its home executor.
    pub fn get(&self, layer: usize, expert: usize) -> std::sync::Arc<dyn ExpertExec> {
        if let Some(c) = self.staged[layer][expert].read().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            return std::sync::Arc::clone(c);
        }
        self.home(layer, expert)
    }

    /// Bytes of staged copies the pool holds (what placement and lookahead
    /// add on top of each unit's home residency).
    #[must_use]
    pub fn staged_bytes(&self) -> u64 {
        self.staged
            .iter()
            .flatten()
            .filter_map(|c| c.read().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|x| x.stage_bytes()))
            .sum()
    }

    /// Replace one expert's executor (the hot-swap). The old one is
    /// returned so the caller controls when its device memory is freed.
    /// Any staged copy of the old one is dropped with it.
    pub fn swap(
        &self,
        layer: usize,
        expert: usize,
        next: std::sync::Arc<dyn ExpertExec>,
    ) -> std::sync::Arc<dyn ExpertExec> {
        *self.staged[layer][expert].write().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let mut slot = self.slots[layer][expert]
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::replace(&mut *slot, next)
    }

    /// The unit's home executor (ignoring any staged copy).
    #[must_use]
    pub fn home(&self, layer: usize, expert: usize) -> std::sync::Arc<dyn ExpertExec> {
        self.slots[layer][expert]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Bring unit `(layer, expert)` onto `device`: one staging mechanism for
    /// every expert kind. A unit that stages in place (a file-backed bank's
    /// read-ahead) is told to; any other is copied there
    /// ([`ExpertExec::copy_to`]) and the copy runs in its place until
    /// [`Self::evict_unit`]. `keep`: placement (a lasting copy even for an
    /// in-place stager, e.g. a bank dequantized into RAM) rather than a
    /// transient lookahead. Returns the executor that now serves the unit.
    pub fn stage_unit(&self, layer: usize, expert: usize, device: &Device, keep: bool) -> std::sync::Arc<dyn ExpertExec> {
        let home = self.home(layer, expert);
        let in_place = home.stages_in_place();
        if in_place {
            home.stage(device);
        }
        if !in_place || keep {
            let cell = &self.staged[layer][expert];
            let held = cell.read().unwrap_or_else(std::sync::PoisonError::into_inner).is_some();
            if !held && let Some(copy) = home.copy_to(device) {
                let copy: std::sync::Arc<dyn ExpertExec> = std::sync::Arc::new(OnDevice { inner: copy, device: device.clone() });
                *cell.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(copy);
            }
        }
        self.get(layer, expert)
    }

    /// Drop unit `(layer, expert)`'s staged copy (and any in-place stage).
    pub fn evict_unit(&self, layer: usize, expert: usize) {
        *self.staged[layer][expert].write().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.home(layer, expert).evict();
    }

    /// Is unit `(layer, expert)` resident where it runs fastest (a staged
    /// copy, or a home that needs no staging)?
    #[must_use]
    pub fn unit_staged(&self, layer: usize, expert: usize) -> bool {
        self.staged[layer][expert].read().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
            || self.home(layer, expert).is_staged()
    }

    /// Experts in `layer` (rows may be ragged — a dense model's remote
    /// clusters differ per layer).
    #[must_use]
    pub fn row_len(&self, layer: usize) -> usize {
        self.slots.get(layer).map_or(0, Vec::len)
    }

    /// Every expert's tier, flat layer-major (ragged rows concatenated).
    #[must_use]
    pub fn tiers(&self) -> Vec<crate::tier::Tier> {
        (0..self.num_layers())
            .flat_map(|l| (0..self.row_len(l)).map(move |e| (l, e)))
            .map(|(l, e)| self.get(l, e).tier())
            .collect()
    }

    /// Resident bytes per device index.
    #[must_use]
    pub fn used_bytes(&self, num_devices: usize) -> Vec<u64> {
        let mut used = vec![0u64; num_devices];
        for l in 0..self.num_layers() {
            for e in 0..self.row_len(l) {
                let x = self.get(l, e);
                if let Some(u) = used.get_mut(x.tier().device) {
                    *u += x.resident_bytes();
                }
            }
        }
        used
    }
}

/// Wall-clock in µs since first use, for the layer timeline trace.
pub fn trace_us() -> u128 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros()
}

/// Which layer (if any) the timeline trace follows (`MUMMU_TRACE=timeline=<layer>`).
pub fn trace_layer() -> Option<usize> {
    crate::trace::value("timeline").and_then(|v| v.parse().ok())
}

/// Raise the calling worker thread above the trunk's gemm pool. The pool
/// saturates every core through the local slab, and a default-priority
/// worker measurably could not win a core even to SUBMIT its GPU work
/// until the caller reached the join — zero overlap, the full device time
/// exposed (merge.join 27.1 ms/layer with enqueue-first ordering in
/// place). The worker needs microseconds of CPU to submit, then blocks on
/// the fence; above-normal priority preempts one pool thread for exactly
/// that sliver.
const fn boost_worker_priority() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32.dll", kind = "raw-dylib", modifiers = "+verbatim")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(handle: isize, priority: i32) -> i32;
        }
        // SAFETY: plain kernel32 calls on the current thread's pseudo
        // handle; 1 = THREAD_PRIORITY_ABOVE_NORMAL.
        unsafe {
            SetThreadPriority(GetCurrentThread(), 1);
        }
    }
}

/// Run one dense executor resident and read its result back as plain
/// bytes, with the same catch-once-downgrade-retry contract as
/// [`run_with_native_fallback`]. The catch MUST span the readback: on the
/// wgpu path the native quantized matmul only enqueues at the op call —
/// kernel expansion happens at the blocking read, where the device server
/// re-raises its panic on the reading thread — so a catch around the
/// compute alone can never see the width-dependent kernel-gap panic
/// (`num_quants 4`/`8`) this fallback exists for. Any second panic — a
/// genuine failure, OOM included — propagates loudly as ever.
fn run_readback_with_fallback(exec: &std::sync::Arc<dyn ExpertExec>, xt: &Tensor<2>) -> TensorData {
    let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        exec.run_tensor_resident(xt.clone()).into_data()
    }));
    attempt.unwrap_or_else(|_payload| {
        eprintln!(
            "[mummu] native quantized matmul panicked for one expert group \
             (cubecl kernel gap; width-dependent) — group switched to \
             dequantize-first and retried"
        );
        exec.disable_native();
        exec.run_tensor_resident(xt.clone()).into_data()
    })
}

/// Run one dense executor with the adaptive native fallback: a panic from
/// the width-dependent cubecl kernel gap (quant/view vector-size assert,
/// `num_quants 4`/`8`) is caught ONCE, the group is switched to
/// dequantize-first, and the same input is retried. Any second panic — a
/// genuine failure, OOM included — propagates loudly as ever.
///
/// The catch is sound here for the same reason `native_qmatmul_ok` could
/// probe this panic: it fires at kernel expand on the calling thread, before
/// submission, and the device server measurably survives it.
fn run_with_native_fallback(exec: &std::sync::Arc<dyn ExpertExec>, xt: &Tensor<2>) -> Tensor<2> {
    let attempt =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exec.run_tensor(xt.clone())));
    attempt.unwrap_or_else(|_payload| {
        eprintln!(
            "[mummu] native quantized matmul panicked for one expert group \
             (cubecl kernel gap; width-dependent) — group switched to \
             dequantize-first and retried"
        );
        exec.disable_native();
        exec.run_tensor(xt.clone())
    })
}

/// One layer's remote FFN, in flight: each device's worker thread is
/// computing AND draining its own device — concurrently, exactly as the old
/// synchronous path did — and only the JOIN is deferred, so the caller's
/// local slab runs while the devices chew.
///
/// This is the third design. The first deferred the device sync itself
/// into [`Self::resolve`], and adversarial review proved against the
/// burn-fusion sources that nothing executes at enqueue — the worker
/// streams' queued IR first ran inside resolve's drain, and resolving
/// partials one at a time serialized the devices where the old workers
/// drained them in parallel (wall `local + T_a + T_b` instead of
/// `local + max(T_a, T_b)`). The second deferred only the join, with each
/// worker building the caller-device result tensor from its readback — and
/// every layer still paid ~27 ms SOMEWHERE, migrating between scopes as
/// the code moved (worker build, join, a main-thread touch), because
/// wgpu's `into_data` returns deferred-mapped bytes: it comes back in
/// low ms while the FIRST CPU TOUCH of the bytes blocks on the GPU fence
/// (`examples/mapped-wait-probe.rs` reproduces it standalone: `into_data`
/// 1-4 ms, first touch 27.0-27.5 ms behind a queued GPU chain). The cost
/// was never queues, scheduling, or allocation — it is the remote FFN's
/// real GPU time surfacing at first byte access. So the third design
/// makes the WORKER touch the bytes (`to_vec` in the accumulate): the
/// fence wait lands here, concurrent with whatever the caller still has
/// to do. The layer timeline (`MUMMU_TRACE=timeline=<layer>`) then showed how little
/// that is: remote-heavy layers keep ~1 local cluster, so the caller
/// reaches the join ~1 ms after the enqueue and ~26 ms of GPU time is
/// exposed with nothing to overlap against. Measured per cluster at m=1:
/// dGPU 0.91 ms vs CPU 0.40 ms — the GPU is 2.3x SLOWER than the host it
/// is meant to relieve, because the quantized matmul dequantizes to f32.
/// Shrinking that is a kernel problem (packed m=1 GEMV), not a
/// scheduling one; every scheduling fix here is already in place.
pub struct PendingRemote {
    handles: Vec<std::thread::JoinHandle<Option<TensorData>>>,
    /// The caller's device, captured at enqueue: partials come home to
    /// wherever the trunk lives (wgpu-trunk placements exist), never to a
    /// hardcoded CPU device.
    home: Device,
}

impl PendingRemote {
    /// Join the workers, then build and sum their partials on the CALLER's
    /// thread, on the caller's own device, with each readback's own dtype.
    /// The workers hand back plain FULLY-MATERIALIZED bytes: wgpu readback
    /// bytes are deferred-mapped, and their first CPU touch blocks on the
    /// GPU fence (~27 ms measured; see `mapped-wait-probe`), so the worker
    /// touches them in its accumulate — concurrent with the local slab —
    /// and everything on this thread is microseconds.
    #[must_use]
    pub fn resolve(self) -> Option<Tensor<2>> {
        let mut out: Option<Tensor<2>> = None;
        for handle in self.handles {
            let partial = {
                let _s = crate::prof::scope("merge.join");
                match handle.join() {
                    Ok(p) => p,
                    // Same rule as everywhere in this pool: a dead worker is
                    // a dead generation, never a silently smaller sum.
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            };
            if let Some(data) = partial {
                let _s = crate::prof::scope("merge.sum");
                let dtype = data.dtype;
                let p = Tensor::from_data(data, (&self.home, dtype));
                out = Some(match out {
                    Some(acc) => acc.add(p),
                    None => p,
                });
            }
        }
        out
    }
}

impl ExpertPool {
    /// The exact dense remote FFN with a deferred join: spawn one worker per
    /// device (the bounded-stream rule), each running its members and moving
    /// its accumulated partial to the caller — the drain — on its own
    /// thread, then return without joining. Skip-mode (tau > 0) stays on
    /// [`Self::run_dense`]: it needs host energies up front.
    ///
    /// Plain `std::thread::spawn`, not a scope: the whole point is that the
    /// threads outlive this call. Everything moved in is `Arc`s and owned
    /// tensors. ~2 spawns per layer is microseconds against multi-ms drains;
    /// a persistent pool is the upgrade if a profile ever says otherwise.
    ///
    /// # Panics
    ///
    /// The workers (re-raised on the caller by [`PendingRemote::resolve`])
    /// panic if an executor's partial does not read back as f32, or if an
    /// executor's native matmul fails again after the one-shot downgrade.
    pub fn run_dense_pending(&self, layer: usize, xt: &Tensor<2>) -> Option<PendingRemote> {
        self.run_units_pending(layer, xt, 0)
    }

    /// The far tier of `layer` (units `near..`) at keep-all, enqueued as
    /// [`Self::run_dense_pending`] does: what overlaps the near tier's whole
    /// layer. `None` without far units or while the router skips.
    pub fn far_pending(&self, layer: usize, xt: &Tensor<2>) -> Option<PendingRemote> {
        (self.has_far(layer) && !self.routed()).then(|| self.run_units_pending(layer, xt, self.near(layer))).flatten()
    }

    fn run_units_pending(&self, layer: usize, xt: &Tensor<2>, from: usize) -> Option<PendingRemote> {
        // Every cluster runs: a staged prediction for this layer was used.
        // The previous layer has resolved by now, so its lookahead staging
        // can go (this layer's stays until the next call).
        self.score_ran(layer, &|_| true);
        if let Some(prev) = layer.checked_sub(1) {
            self.release_transient(prev);
        }
        let n = self.row_len(layer);
        if n <= from {
            return None;
        }
        let [bt, _h] = xt.dims();
        let execs: Vec<std::sync::Arc<dyn ExpertExec>> =
            (from..n).map(|e| self.get(layer, e)).collect();

        let mut by_device: Vec<(String, Vec<std::sync::Arc<dyn ExpertExec>>)> = Vec::new();
        for exec in &execs {
            let key = format!("{:?}", exec.tier().device);
            match by_device.iter_mut().find(|(k, _)| *k == key) {
                Some((_, list)) => list.push(exec.clone()),
                None => by_device.push((key, vec![exec.clone()])),
            }
        }
        for (e, _) in execs.iter().enumerate() {
            self.hits[layer][from + e].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.dense_rows[0].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        self.dense_rows[1].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);

        let handles: Vec<std::thread::JoinHandle<Option<TensorData>>> = by_device
            .into_iter()
            .map(|(key, members)| {
                let xt = xt.clone();
                let traced = trace_layer() == Some(layer);
                std::thread::spawn(move || {
                    boost_worker_priority();
                    if traced {
                        eprintln!("[tl] worker-run {}", trace_us());
                    }
                    let _w = crate::prof::scope("ffn_worker");
                    let _d = crate::prof::scope(key);
                    // Bytes only on this thread: per executor, one
                    // compute-and-readback (the catch spans both — the
                    // kernel-gap panic surfaces at the READ, see
                    // run_readback_with_fallback) and a plain-f32
                    // accumulate that needs no backend at all. The
                    // accumulate's `to_vec` is deliberate: wgpu readback
                    // bytes are deferred-mapped and their first CPU touch
                    // blocks on the GPU fence (~27 ms measured), so THIS
                    // thread absorbs that wait concurrent with the
                    // caller's local slab instead of leaking it into the
                    // merge. The caller rebuilds the tensor in resolve().
                    let mut acc: Option<(Vec<f32>, burn::tensor::Shape)> = None;
                    for exec in &members {
                        let data = {
                            let _s = crate::prof::scope("compute");
                            run_readback_with_fallback(exec, &xt)
                        };
                        if traced {
                            eprintln!("[tl] readback-done {}", trace_us());
                        }
                        let shape = data.shape.clone();
                        let vals = data
                            .convert::<f32>()
                            .try_to_vec::<f32>()
                            .expect("remote FFN partial reads back as f32");
                        match &mut acc {
                            Some((a, s)) => {
                                debug_assert_eq!(*s, shape);
                                for (d, v) in a.iter_mut().zip(&vals) {
                                    *d += v;
                                }
                            }
                            None => acc = Some((vals, shape)),
                        }
                    }
                    if traced {
                        eprintln!("[tl] touch-done {}", trace_us());
                    }
                    acc.map(|(vals, shape)| TensorData::new(vals, shape))
                })
            })
            .collect();
        Some(PendingRemote {
            handles,
            home: xt.device(),
        })
    }
}

impl ExpertPool {
    /// Dense-model FFN path (P9 stage 3c): run **every** executor of
    /// `layer` on every row and sum — the remote clusters' share of a
    /// partitioned `SwiGLU` (the local slab runs on the model's own device).
    /// `None` when the layer has no remote clusters. With `skip`
    /// (`Some((tau, local_energy))`), a cluster is skipped for a row when its
    /// gate energy is below `tau` × the row's total energy (local + all
    /// remote) — the opt-in lossy mode; hit counters accumulate energy so
    /// the re-tier planner sees hot clusters.
    ///
    /// # Panics
    ///
    /// Panics if the input fails to read back as f32 (skip mode), if an
    /// executor's native matmul fails again after the one-shot downgrade,
    /// or if a per-device worker thread panicked (re-raised here so a
    /// missing partial never becomes a silently wrong sum).
    pub fn run_dense(
        &self,
        layer: usize,
        xt: Tensor<2>,
        skip: Option<(f32, &[f32])>,
    ) -> Option<Tensor<2>> {
        let n = self.row_len(layer);
        if n == 0 {
            return None;
        }
        let [bt, h] = xt.dims();
        let device = xt.device();
        let execs: Vec<std::sync::Arc<dyn ExpertExec>> =
            (0..n).map(|e| self.get(layer, e)).collect();

        // Exact mode (no skipping): every cluster runs on every row, so there
        // is nothing to gather — sum the groups as tensors and never touch
        // the host. This is the path a dense model takes, and it removes the
        // per-layer round trip that dominated the 27B's decode.
        let keep = self.keep_fraction();
        if skip.is_none() && keep >= 1.0 && self.has_far(layer) && self.has_whole(layer) {
            // Keep-all with a far tier: the far units go to their devices
            // first, the near tier's whole layer runs meanwhile, and the
            // far share is summed onto it.
            let far = self.far_pending(layer, &xt);
            let near = self.run_near(layer, xt)?;
            return Some(match far.and_then(PendingRemote::resolve) {
                Some(more) => {
                    let d = near.device();
                    near.add(more.to_device(&d))
                }
                None => near,
            });
        }
        if skip.is_none() && keep >= 1.0 {
            // Keep-all over a converted dense FFN: the whole layer, fused.
            if let Some((w, had)) = self.whole[layer]
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
            {
                let _s = crate::prof::scope("dense.whole");
                return Some(match had {
                    None => w.swiglu(xt),
                    Some(h) => {
                        use super::hadamard::Fold;
                        use super::linear::project_param as project;
                        let f = h.folds;
                        let xr = (f.has(Fold::Gate) || f.has(Fold::Up)).then(|| h.consts.forward(xt.clone()));
                        let pick = |on: bool| if on { xr.clone().expect("rotated input") } else { xt.clone() };
                        let g = activation::silu(project(pick(f.has(Fold::Gate)), &w.gate));
                        let act = g.mul(project(pick(f.has(Fold::Up)), &w.up));
                        let act = if f.has(Fold::Down) { h.consts.forward(act) } else { act };
                        project(act, &w.down)
                    }
                });
            }
            let _s = crate::prof::scope("dense.exact");
            return self.run_dense_exact(layer, &execs, &xt);
        }
        let _s = crate::prof::scope("dense.skip");

        // Under the `set_experts_only` check hook the units run one by one
        // below (the reference loop).
        if !experts_only()
            && let Some(y) = self.run_dense_grouped(layer, &execs, &xt, skip, keep)
        {
            return Some(y);
        }

        let host: Vec<f32> = xt
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("FFN input read back");
        // Which rows each executor runs: all, or the rows where it matters.
        let rows_per_exec: Vec<Vec<i32>> = match skip {
            // The router alone (no measured tau): coverage over the remote
            // units, the local slab's share unknown (counted as zero).
            None => Self::skip_rows(&execs, &host, bt, h, 0.0, &[], keep),
            Some((tau, local_energy)) => {
                Self::skip_rows(&execs, &host, bt, h, tau, local_energy, keep)
            }
        };
        // Sequential per executor (see `skip_rows`): threads here would each
        // open a CUDA stream and OOM the device over 64 layers.
        let outputs: Vec<Vec<f32>> = execs
            .iter()
            .zip(&rows_per_exec)
            .map(|(exec, rows)| {
                if rows.is_empty() {
                    return Vec::new();
                }
                let mut x = Vec::with_capacity(rows.len() * h);
                for &r in rows {
                    let r = usize::try_from(r).expect("token row is non-negative");
                    x.extend_from_slice(&host[r * h..(r + 1) * h]);
                }
                exec.run(&x, rows.len(), h)
            })
            .collect();
        let mut out = vec![0f32; bt * h];
        for ((e, rows), y) in rows_per_exec.iter().enumerate().zip(&outputs) {
            let mut energy = 0f32;
            for (i, &r) in rows.iter().enumerate() {
                let r = usize::try_from(r).expect("token row is non-negative");
                let dst = &mut out[r * h..(r + 1) * h];
                for (d, &v) in dst.iter_mut().zip(&y[i * h..(i + 1) * h]) {
                    *d += v;
                    // Two roundings on purpose (no fused multiply-add): the
                    // energy is the same sum the calibration path reads.
                    let sq = v * v;
                    energy += sq;
                }
            }
            // Energy-weighted "hits": what the planner treats as hotness.
            let milli_energy = trunc_u64(energy * 1e3);
            self.hits[layer][e].fetch_add(
                milli_energy + rows.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.energy[layer][e].fetch_add(milli_energy, std::sync::atomic::Ordering::Relaxed);
            self.dense_rows[0].fetch_add(rows.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.dense_rows[1].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.score_ran(layer, &|e| rows_per_exec.get(e).is_some_and(|r| !r.is_empty()));
        self.release_transient(layer);
        Some(Tensor::<2>::from_data(
            burn::tensor::TensorData::new(out, [bt, h]),
            (&device, crate::backend::float_dtype(&device)),
        ))
    }

    /// The grouped partial path of [`Self::run_dense`]: when every unit is
    /// a view into the layer's whole weights (no Hadamard folds, nothing
    /// staged elsewhere), the active units of all rows run as ONE call per
    /// projection over their coalesced neuron ranges. The gate runs once
    /// for the whole layer (the router needs every unit's gate energy
    /// anyway) and its active columns are reused; `up` and `down` touch only
    /// the active ranges, so the cost follows the kept fraction. A row's
    /// skipped units are masked to zero before `down`, and `down` sums every
    /// kept neuron of a row in one accumulation: one final rounding, never a
    /// sum of per-unit partials. `None` when the layer is not all views.
    fn run_dense_grouped(
        &self,
        layer: usize,
        execs: &[std::sync::Arc<dyn ExpertExec>],
        xt: &Tensor<2>,
        skip: Option<(f32, &[f32])>,
        keep: f32,
    ) -> Option<Tensor<2>> {
        let (w, had) = self.whole[layer]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()?;
        if had.is_some() {
            return None;
        }
        let views: Vec<Vec<std::ops::Range<usize>>> =
            execs.iter().map(|e| e.view_ranges().map(<[_]>::to_vec)).collect::<Option<_>>()?;
        if views.iter().flatten().map(std::ops::Range::len).sum::<usize>() != w.gate.val().dims()[1] {
            return None; // the views must partition the layer's neurons
        }
        let [bt, h] = xt.dims();
        let device = xt.device();
        // The router reads a sample of each unit's gate ([`probe_ranges`]),
        // not the whole gate projection: the same per-column kernel a unit
        // run alone reads ([`probe_energy`]), so both see the same energies.
        let inter = w.gate.val().dims()[1];
        // Per unit and row: the sampled gate energy; with it, the activated
        // gate itself when the sample is the whole gate (reused below).
        let energies_at = |stride: usize| -> (Vec<Vec<f32>>, Option<Tensor<2>>) {
            let probes: Vec<Vec<std::ops::Range<usize>>> = views.iter().map(|v| probe_ranges(v, stride)).collect();
            let all: Vec<std::ops::Range<usize>> = {
                let mut v: Vec<_> = probes.iter().flatten().cloned().collect();
                v.sort_by_key(|r| r.start);
                v
            };
            let gp = activation::silu(super::packed_gemv::project_ranges_param(xt.clone(), &w.gate, &all, false));
            let width = gp.dims()[1];
            let whole = (width == inter).then(|| gp.clone());
            let gh: Vec<f32> = gp.into_data().convert::<f32>().try_to_vec::<f32>().expect("gate reads back");
            let mut col = std::collections::HashMap::new();
            let mut at = 0;
            for r in &all {
                col.insert(r.start, at);
                at += r.len();
            }
            // Per unit and row: the sampled gate energy, scaled to the unit.
            let energies = views
                .iter()
                .zip(&probes)
                .map(|(v, p)| {
                    let scale = probe_scale(v, p);
                    (0..bt)
                        .map(|r| {
                            let row = &gh[r * width..(r + 1) * width];
                            let e: f32 = p.iter().flat_map(|rg| row[col[&rg.start]..col[&rg.start] + rg.len()].iter()).map(|x| x * x).sum();
                            e * scale
                        })
                        .collect()
                })
                .collect();
            (energies, whole)
        };
        let stride = self.probe_stride();
        let (energies, whole_gate) = energies_at(stride);
        let rows_per_exec = Self::rows_from_energies(&energies, bt, skip.map_or(0.0, |s| s.0), skip.map_or(&[][..], |s| s.1), keep);
        if route_check() && stride > 1 {
            // Check hook: the units the whole gate would pick on this input.
            let exact = Self::rows_from_energies(&energies_at(1).0, bt, skip.map_or(0.0, |s| s.0), skip.map_or(&[][..], |s| s.1), keep);
            for (a, b) in rows_per_exec.iter().zip(&exact) {
                let both = a.iter().filter(|r| b.contains(r)).count() as u64;
                let c = &ROUTE_AGREE;
                c[0].fetch_add(both, std::sync::atomic::Ordering::Relaxed);
                c[1].fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
                c[2].fetch_add(a.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // The active units, their ranges coalesced (adjacent views merge).
        let mut active: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
        for (e, v) in views.iter().enumerate() {
            if !rows_per_exec[e].is_empty() {
                active.extend(v.iter().map(|r| (r.clone(), e)));
            }
        }
        active.sort_by_key(|(r, _)| r.start);
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
        for (r, _) in &active {
            match ranges.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => ranges.push(r.clone()),
            }
        }
        for (e, rows) in rows_per_exec.iter().enumerate() {
            let energy: f32 = rows.iter().map(|&r| energies[e][usize::try_from(r).expect("row")]).sum();
            let milli = trunc_u64(energy * 1e3);
            self.hits[layer][e].fetch_add(milli + rows.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.energy[layer][e].fetch_add(milli, std::sync::atomic::Ordering::Relaxed);
            self.dense_rows[0].fetch_add(rows.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.dense_rows[1].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.score_ran(layer, &|e| rows_per_exec.get(e).is_some_and(|r| !r.is_empty()));
        self.release_transient(layer);
        let sel: usize = ranges.iter().map(std::ops::Range::len).sum();
        if sel == 0 {
            // Nothing kept: skip the work entirely.
            return Some(Tensor::<2>::zeros([bt, h], (&device, crate::backend::float_dtype(&device))));
        }
        let partial_rows = active.iter().any(|(_, e)| rows_per_exec[*e].len() < bt);
        // Per row, 1 on the neurons it keeps, over `cols` ranges laid end to end.
        let mask_over = |cols: &[std::ops::Range<usize>]| {
            let width: usize = cols.iter().map(std::ops::Range::len).sum();
            let mut mask = vec![0f32; bt * width];
            let mut base = std::collections::HashMap::new();
            let mut at = 0;
            for c in cols {
                base.insert(c.start, at);
                at += c.len();
            }
            for (r, e) in &active {
                // The coalesced range holding `r`.
                let c = cols.iter().find(|c| c.start <= r.start && r.end <= c.end).expect("kept range");
                let off = base[&c.start] + r.start - c.start;
                for &row in &rows_per_exec[*e] {
                    let row = usize::try_from(row).expect("row");
                    mask[row * width + off..row * width + off + r.len()].fill(1.0);
                }
            }
            Tensor::<2>::from_data(burn::tensor::TensorData::new(mask, [bt, width]), (&device, crate::backend::float_dtype(&device)))
        };
        // Two ways: the kept neurons gathered from the whole weights, or
        // the whole layer with the skipped neurons masked (cheaper when the
        // rows together keep most of it, or when the gathered kernel is
        // slower per row than the whole-layer GEMM). Fastest by measurement.
        // The activated gate over `cols`: picked from the router's whole gate
        // when it read all of it, else computed for just those neurons.
        let gate_over = |cols: &[std::ops::Range<usize>]| match &whole_gate {
            Some(g) if cols.len() == 1 && cols[0] == (0..inter) => g.clone(),
            Some(g) => Tensor::cat(cols.iter().map(|r| g.clone().narrow(1, r.start, r.len())).collect(), 1),
            None => activation::silu(super::packed_gemv::project_ranges_param(xt.clone(), &w.gate, cols, false)),
        };
        let gather = || {
            let gsel = gate_over(&ranges);
            let up = super::packed_gemv::project_ranges_param(xt.clone(), &w.up, &ranges, false);
            let mut act = gsel.mul(up);
            if partial_rows {
                act = act.mul(mask_over(&ranges));
            }
            super::packed_gemv::project_ranges_param(act, &w.down, &ranges, true)
        };
        let dense = || {
            use super::linear::project_param;
            let g = whole_gate.clone().unwrap_or_else(|| activation::silu(project_param(xt.clone(), &w.gate)));
            let act = g.mul(project_param(xt.clone(), &w.up));
            project_param(act.mul(mask_over(&[0..inter])), &w.down)
        };
        let force = |t: Tensor<2>| {
            let _ = t.into_data();
        };
        // Third: the whole layer unmasked (keep-all). Partial keep is a
        // speed setting, so where it cannot beat keep-all the layer runs
        // keep-all: never slower, and exact.
        let keep_all = || w.swiglu(xt.clone());
        let way = self.fastest(
            layer,
            sel * 4 / inter.max(1) + if bt > 1 { 4 } else { 0 },
            &[&|| force(gather()), &|| force(dense()), &|| force(keep_all())],
        );
        Some(match way {
            0 => gather(),
            1 => dense(),
            _ => keep_all(),
        })
    }

    /// Per unit, the rows it runs from its gate `energies` (`[unit][row]`):
    /// the coverage router at `keep < 1`, else the `tau` share of each row's
    /// total (`local` + every unit).
    fn rows_from_energies(energies: &[Vec<f32>], bt: usize, tau: f32, local: &[f32], keep: f32) -> Vec<Vec<i32>> {
        if keep < 1.0 {
            return coverage_route(energies, local, bt, keep);
        }
        let mut total: Vec<f32> = local.to_vec();
        total.resize(bt, 0.0);
        for energy in energies {
            for (tot, &val) in total.iter_mut().zip(energy) {
                *tot += val;
            }
        }
        energies
            .iter()
            .map(|energy| {
                (0..bt).filter(|&r| energy[r] >= tau * total[r]).map(|r| i32::try_from(r).expect("token row fits i32")).collect()
            })
            .collect()
    }

    /// The exact (no-skip) path of [`Self::run_dense`]: every executor of
    /// `layer` runs on every row and the per-device partials are summed on
    /// the caller's device.
    fn run_dense_exact(
        &self,
        layer: usize,
        execs: &[std::sync::Arc<dyn ExpertExec>],
        xt: &Tensor<2>,
    ) -> Option<Tensor<2>> {
        // Every cluster runs in exact mode: any staged prediction was used.
        self.score_ran(layer, &|_| true);
        let out = self.run_dense_exact_inner(layer, execs, xt);
        self.release_transient(layer);
        out
    }

    fn run_dense_exact_inner(
        &self,
        layer: usize,
        execs: &[std::sync::Arc<dyn ExpertExec>],
        xt: &Tensor<2>,
    ) -> Option<Tensor<2>> {
        let [bt, _h] = xt.dims();
        let device = xt.device();
        // Run the devices CONCURRENTLY, one thread per device, and sum
        // what comes back. Sequentially the layer costs the SUM of every
        // device's share, so adding a second GPU bought nothing: 885
        // clusters moved from the CPU to the integrated GPU and decode
        // measured 4.72 s/tok against 4.32 before, because an iGPU
        // cluster (14.15 ms) is no faster than the CPU cluster it
        // replaced (13.82 ms) and the move added a transfer. Run in
        // parallel the layer costs the MAX instead, which is the entire
        // reason to spread work across devices at all.
        //
        // One thread per DEVICE, never per executor. Thread-per-executor
        // is what made cubecl-cuda open a stream per thread until a
        // 64-layer forward exhausted VRAM (`CUDA_ERROR_OUT_OF_MEMORY`,
        // "Can create a new stream"). Devices are bounded — three on this
        // box — so the stream count is bounded with them.
        let mut by_device: Vec<(String, Vec<usize>)> = Vec::new();
        for (e, exec) in execs.iter().enumerate() {
            let key = format!("{:?}", exec.tier().device);
            match by_device.iter_mut().find(|(k, _)| *k == key) {
                Some((_, list)) => list.push(e),
                None => by_device.push((key, vec![e])),
            }
        }
        for (e, _) in execs.iter().enumerate() {
            self.hits[layer][e].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.dense_rows[0].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);
        self.dense_rows[1].fetch_add(bt as u64, std::sync::atomic::Ordering::Relaxed);

        // One device: no threads, no join, exactly the old path.
        if by_device.len() < 2 {
            let mut out: Option<Tensor<2>> = None;
            for exec in execs {
                let y = run_with_native_fallback(exec, xt);
                out = Some(match out {
                    Some(acc) => acc.add(y),
                    None => y,
                });
            }
            return out;
        }

        let partials: Vec<Tensor<2>> = std::thread::scope(|scope| {
            // Spawn every device's worker BEFORE joining any: the collect is
            // what keeps the devices running concurrently.
            let handles: Vec<_> = by_device
                .iter()
                .map(|(key, members)| {
                    let xt = xt.clone();
                    scope.spawn(move || {
                        // A worker thread's stack starts empty, so this
                        // is a new flame-graph ROOT beside the forward's
                        // — read the widths as parallel wall time.
                        let _w = crate::prof::scope("ffn_worker");
                        let _d = crate::prof::scope(key.clone());
                        let mut acc: Option<Tensor<2>> = None;
                        for &e in members {
                            let y = execs[e].run_tensor(xt.clone());
                            acc = Some(match acc {
                                Some(a) => a.add(y),
                                None => y,
                            });
                        }
                        acc
                    })
                })
                .collect();
            let mut partials = Vec::with_capacity(handles.len());
            for handle in handles {
                match handle.join() {
                    Ok(Some(partial)) => partials.push(partial),
                    Ok(None) => {}
                    // A worker panic must never become a silently missing
                    // partial: dropping one device's clusters from the
                    // FFN sum produces a WRONG answer that still reads
                    // fluently — observed in production when the iGPU's
                    // workers OOM'd and `.ok()` discarded their share.
                    // Re-raise on the caller so the generation fails
                    // loudly instead of lying.
                    Err(payload) => std::panic::resume_unwind(payload),
                }
            }
            partials
        });

        // Sum the per-device partials on the caller's device.
        let mut out: Option<Tensor<2>> = None;
        for p in partials {
            let p = crate::backend::move_to(p, &device);
            out = Some(match out {
                Some(acc) => acc.add(p),
                None => p,
            });
        }
        out
    }

    /// Skip mode's row selection for [`Self::run_dense`]: per executor, the
    /// rows whose gate energy is at least `tau` × the row's total energy
    /// (local + every remote).
    ///
    /// Sequential, not one thread per executor: a fresh OS thread makes
    /// cubecl-cuda open a new CUDA stream, and a 64-layer forward would
    /// exhaust VRAM creating them (`CUDA_ERROR_OUT_OF_MEMORY` "Can create a
    /// new stream"). The calling thread already owns a stream; reuse it.
    fn skip_rows(
        execs: &[std::sync::Arc<dyn ExpertExec>],
        host: &[f32],
        bt: usize,
        h: usize,
        tau: f32,
        local_energy: &[f32],
        keep: f32,
    ) -> Vec<Vec<i32>> {
        let energies: Vec<Vec<f32>> = execs
            .iter()
            .map(|exec| exec.gate_energy(host, bt, h))
            .collect();
        Self::rows_from_energies(&energies, bt, tau, local_energy, keep)
    }

    /// Routing hits since the last call (token-rows served per expert),
    /// flat layer-major; resets the counters.
    /// Count `n` routed rows on `(layer, e)` (what a run records).
    pub fn hits_add(&self, layer: usize, e: usize, n: u64) {
        self.hits[layer][e].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn take_hits(&self) -> Vec<u64> {
        self.hits
            .iter()
            .flat_map(|l| {
                l.iter()
                    .map(|h| h.swap(0, std::sync::atomic::Ordering::Relaxed))
            })
            .collect()
    }

    /// `layer`'s expert banks ([`Self::banks`]), stacked on first use.
    fn device_banks(&self, layer: usize) -> Option<std::sync::Arc<[super::kquant_gpu::GpuBank; 3]>> {
        self.banks[layer]
            .get_or_init(|| {
                // The routed units only: a shared expert joined to the row
                // is a view of its whole weights and never routed to.
                let routed = (0..self.row_len(layer)).map(|e| self.home(layer, e)).take_while(|u| u.view_ranges().is_none());
                let sites: Vec<[std::sync::Arc<super::kquant::Site>; 3]> = routed.map(|u| u.kquant_sites()).collect::<Option<_>>()?;
                let of = |p: usize| super::kquant_gpu::GpuBank::of(&sites.iter().map(|s| s[p].gpu_native()).collect::<Option<Vec<_>>>()?);
                // Loaded as banks already ([`super::kquant::bank_params`]).
                if let (Some(g), Some(u), Some(d)) = (of(0), of(1), of(2)) {
                    return Some(std::sync::Arc::new([g, u, d]));
                }
                let need: u64 = sites.iter().flat_map(|s| s.iter().map(|x| x.bytes() as u64)).sum();
                // Stacking frees each expert's own upload (the weights become
                // views into the bank), so the peak is one layer twice over:
                // only when the card has that room transiently.
                if crate::vram::memory().is_some_and(|m| need > m.free / 2) {
                    return None;
                }
                let bank = |p: usize| {
                    let ws: Vec<&super::kquant_gpu::GpuWeight> = sites.iter().map(|s| s[p].gpu_native()).collect::<Option<_>>()?;
                    // No room for the stack: the row keeps its per-expert path.
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::kquant_gpu::GpuBank::stack(&ws))).ok().flatten()
                };
                Some(std::sync::Arc::new([bank(0)?, bank(1)?, bank(2)?]))
            })
            .clone()
            .filter(|_| self.home(layer, 0).kquant_sites().is_some_and(|s| s.iter().all(|x| x.gpu_native().is_some())))
    }

    /// A routed layer the llama.cpp way, when its experts are native
    /// k-quant blocks on the accelerator: router logits → one fused
    /// softmax/top-k/renorm kernel → grouped gate+up GEMV over the device
    /// ids → grouped down GEMV with the weighted combine fused. Nothing is
    /// read back to the host, so the step can be captured. `per_expert` is
    /// the pool's host-routed path: the two race (time, and the relative
    /// difference of their outputs) over the first calls, which answer
    /// with `per_expert`; the faster wins when it agrees.
    ///
    /// # Panics
    /// A readback failure while racing.
    pub fn run_routed_device(
        &self,
        layer: usize,
        router: &burn::nn::Linear,
        xt: Tensor<2>,
        k: usize,
        norm_topk_prob: bool,
        per_expert: &dyn Fn(Tensor<2>) -> Tensor<2>,
    ) -> Tensor<2> {
        use std::sync::atomic::Ordering;
        let verdict = self.grouped.verdict.load(Ordering::Relaxed);
        let [bt, _] = xt.dims();
        if verdict == 2 || bt != 1 || super::refarith::enabled() {
            return per_expert(xt);
        }
        let Some(banks) = self.device_banks(layer) else { return per_expert(xt) };
        let device_routed = |x: Tensor<2>| {
            let logits = super::linear2(router, x.clone());
            let route = super::kquant_gpu::moe_route(logits, k, norm_topk_prob);
            super::kquant_gpu::moe_swiglu(&banks[0], &banks[1], &banks[2], x, &route, k)
        };
        if verdict == 1 {
            return device_routed(xt.clone()).unwrap_or_else(|| per_expert(xt));
        }
        let host = |t: Tensor<2>| t.into_data().convert::<f32>().try_to_vec::<f32>().expect("race readback");
        let t0 = std::time::Instant::now();
        let a = per_expert(xt.clone());
        let av = host(a.clone());
        let ta = t0.elapsed();
        let t1 = std::time::Instant::now();
        // An arm that cannot run here (no room for its scratch, a launch
        // the device rejects) loses the race instead of aborting.
        let fv = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| device_routed(xt).map(host)));
        let Ok(Some(fv)) = fv else {
            self.grouped.verdict.store(2, Ordering::Relaxed);
            return a;
        };
        let tf = t1.elapsed();
        let num: f32 = av.iter().zip(&fv).map(|(p, q)| (p - q) * (p - q)).sum();
        let den: f32 = av.iter().map(|p| p * p).sum::<f32>().max(f32::MIN_POSITIVE);
        let rel = (num / den).sqrt();
        let mut s = self.grouped.samples.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        s.push((u64::try_from(ta.as_nanos()).unwrap_or(u64::MAX), u64::try_from(tf.as_nanos()).unwrap_or(u64::MAX), if rel.is_finite() { rel } else { f32::INFINITY }));
        if s.len() >= GROUPED_RACE_CALLS && self.grouped.verdict.load(Ordering::Relaxed) == 0 {
            let med = |mut v: Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let ma = med(s.iter().map(|x| x.0 as f64).collect());
            let mf = med(s.iter().map(|x| x.1 as f64).collect());
            let me = med(s.iter().map(|x| f64::from(x.2)).collect());
            // Correctness check, not a quality trade: both arms compute the
            // same math (they differ only in summation order and, on a
            // near-tie router row, in which expert is picked), so the median
            // call must agree to 1e-3, the kernels' own parity tolerance. A
            // disagreement means a broken kernel and the arm is rejected;
            // lossy choices go through the paired quality judge instead.
            let wins = mf < ma && me <= 1e-3;
            eprintln!(
                "[mummu] routed experts: per-expert {:.3} ms, device-routed {:.3} ms, median rel diff {me:.2e} -> {}",
                ma / 1e6,
                mf / 1e6,
                if wins { "device-routed" } else { "per-expert" }
            );
            self.grouped.verdict.store(if wins { 1 } else { 2 }, Ordering::Relaxed);
        }
        a
    }

    /// The routed experts of one layer where every active one lives on
    /// `xt`'s device: one gather of all routed rows (grouped by expert),
    /// each expert over its slice, one regroup by token and a weighted sum
    /// over the slots. Two small uploads per layer, no read-back.
    ///
    /// On the calling thread: a cubecl stream (and its memory pool) belongs
    /// to an OS thread, so one task per expert on a worker pool made every
    /// worker hold its own pool of transient weights, which ran `OLMoE` out
    /// of a 16 GB card, and the device runs them one after another anyway.
    /// `None` when tokens do not all have the same number of experts.
    fn run_layer_resident(
        xt: &Tensor<2>,
        active: &[(usize, &(Vec<i32>, Vec<f32>))],
        execs: &[std::sync::Arc<dyn ExpertExec>],
    ) -> Option<Tensor<2>> {
        use burn::tensor::{Int, TensorData};
        let [bt, h] = xt.dims();
        let device = xt.device();
        let total: usize = active.iter().map(|(_, (rows, _))| rows.len()).sum();
        let k = total / bt.max(1);
        // Position of (token, slot) among the rows grouped by expert, and
        // its weight; slots fill in expert order (the host path's sum order).
        let mut rows_by_expert = Vec::with_capacity(total);
        let mut at = vec![0i32; bt * k];
        let mut w = vec![0f32; bt * k];
        let mut filled = vec![0usize; bt];
        for (_, (rows, weights)) in active {
            for (&r, &v) in rows.iter().zip(weights) {
                let t = usize::try_from(r).ok()?;
                let s = *filled.get(t)?;
                if s >= k {
                    return None;
                }
                at[t * k + s] = i32::try_from(rows_by_expert.len()).ok()?;
                w[t * k + s] = v;
                filled[t] = s + 1;
                rows_by_expert.push(r);
            }
        }
        if k == 0 || filled.iter().any(|&f| f != k) {
            return None;
        }
        let ints = |v: Vec<i32>| Tensor::<1, Int>::from_data(TensorData::new(v, [total]), (&device, crate::backend::int_dtype(&device)));
        let xs = xt.clone().select(0, ints(rows_by_expert));
        let mut from = 0;
        let ys: Vec<Tensor<2>> = active
            .iter()
            .zip(execs)
            .map(|((_, (rows, _)), exec)| {
                let x = xs.clone().narrow(0, from, rows.len());
                from += rows.len();
                exec.run_tensor_resident(x)
            })
            .collect();
        let y = Tensor::cat(ys, 0).select(0, ints(at)).reshape([bt, k, h]);
        let w = Tensor::<3>::from_data(TensorData::new(w, [bt, k, 1]), (&device, y.dtype()));
        Some(y.mul(w).sum_dim(1).reshape([bt, h]))
    }

    /// Run one layer's routed experts: gather the routed rows on the host,
    /// execute every in-service expert concurrently on its own device,
    /// scatter-add the weighted outputs, upload once. `[bt, h]` → `[bt, h]`.
    ///
    /// # Panics
    ///
    /// Panics if the input fails to read back as f32, or if an expert's
    /// worker thread panicked.
    pub fn run_layer(&self, layer: usize, xt: Tensor<2>, routing: &Routing) -> Tensor<2> {
        type Routed<'a> = (usize, &'a (Vec<i32>, Vec<f32>));
        let [bt, h] = xt.dims();
        let device = xt.device();
        let active: Vec<Routed<'_>> = routing
            .per_expert
            .iter()
            .enumerate()
            .filter(|(_, (rows, _))| !rows.is_empty())
            .collect();
        let execs: Vec<std::sync::Arc<dyn ExpertExec>> =
            active.iter().map(|(e, _)| self.get(layer, *e)).collect();
        for (e, (rows, _)) in &active {
            self.hits[layer][*e].fetch_add(rows.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // Every active expert already lives on the caller's accelerator:
        // nothing needs to come to the host.
        if !crate::backend::is_flex(&device)
            && !experts_only()
            && execs.iter().all(|e| e.resident_on(&device))
            && let Some(y) = Self::run_layer_resident(&xt, &active, &execs)
        {
            self.release_transient(layer);
            return y;
        }
        let host: Vec<f32> = xt
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("MoE input read back");
        // Resident-first: staged / pinned executors are queued ahead of
        // host-overflow ones, so device work starts before host work
        // occupies the pool. Outputs are put back in expert order, so the
        // scatter (and the sum) is unchanged.
        // Miss split: a tuned share of the non-resident experts (the ones
        // serving the most rows first) is staged onto the split device
        // inside its own task, so those transfers + device runs overlap the
        // host computing the rest. They go back after the layer.
        // One-token decode over host-packed experts: every active expert's
        // gate/up GEMVs in one grouped call, then their down GEMVs in one —
        // the per-expert `swiglu`'s kernels and activation ops, so the same
        // bits (the `set_experts_only` hook runs them one by one instead).
        if bt == 1
            && !experts_only()
            && !super::refarith::enabled()
            && self.miss_device().is_none()
            && let Some(twins) = execs.iter().map(|e| e.host_twins()).collect::<Option<Vec<_>>>()
        {
            let jobs: Vec<(&crate::flex::kernels::PackedQ4, &[f32])> =
                twins.iter().flat_map(|t| [(&*t[0], &host[..]), (&*t[1], &host[..])]).collect();
            let gu = crate::flex::kernels::gemv_q4n_auto_multi(&jobs);
            let up1 = |v: &[f32]| Tensor::<2>::from_data(burn::tensor::TensorData::new(v.to_vec(), [1, v.len()]), (&device, crate::backend::float_dtype(&device)));
            let acts: Vec<Vec<f32>> = gu
                .chunks(2)
                .map(|p| activation::silu(up1(&p[0])).mul(up1(&p[1])).into_data().convert::<f32>().try_to_vec::<f32>().expect("act"))
                .collect();
            let jobs: Vec<(&crate::flex::kernels::PackedQ4, &[f32])> = twins.iter().zip(&acts).map(|(t, a)| (&*t[2], &a[..])).collect();
            let ys = crate::flex::kernels::gemv_q4n_auto_multi(&jobs);
            let mut out = vec![0f32; h];
            for ((_, (_, weights)), y) in active.iter().zip(&ys) {
                for (d, &v) in out.iter_mut().zip(y) {
                    // Two roundings, as the scatter below.
                    let scaled = weights[0] * v;
                    *d += scaled;
                }
            }
            self.release_transient(layer);
            return Tensor::<2>::from_data(burn::tensor::TensorData::new(out, [1, h]), (&device, crate::backend::float_dtype(&device)));
        }
        let started = std::time::Instant::now();
        let split_dev = self.miss_device();
        let mut send = vec![false; active.len()];
        if split_dev.is_some() {
            let mut misses: Vec<usize> = (0..active.len())
                .filter(|&i| execs[i].stageable() && !self.unit_staged(layer, active[i].0))
                .collect();
            misses.sort_by_key(|&i| std::cmp::Reverse(active[i].1.0.len()));
            let n = miss_count(misses.len(), self.miss_fraction(layer));
            misses.into_iter().take(n).for_each(|i| send[i] = true);
        }
        let mut order: Vec<usize> = (0..active.len()).collect();
        order.sort_by_key(|&i| !(self.unit_staged(layer, active[i].0) || send[i]));
        // One pinned rayon pool of the fastest CPUs instead of a thread per
        // expert; when experts are fewer than cores, each host expert's rows
        // are split across threads (a row's result does not depend on its
        // neighbours, so the split is exact).
        let threads = expert_cpu_pool().current_num_threads();
        let split = threads / active.len().max(1);
        // Workers run the experts under the calling model's host picks.
        let prof = crate::flex::switches::current();
        let ran: Vec<Vec<f32>> = expert_cpu_pool().install(|| {
            use rayon::prelude::*;
            order
                .par_iter()
                .map(|&i| crate::flex::switches::scoped(prof.clone(), || {
                    let rows = &active[i].1.0;
                    let exec = match (&split_dev, send[i]) {
                        (Some(dev), true) => self.stage_unit(layer, active[i].0, dev, false),
                        _ => std::sync::Arc::clone(&execs[i]),
                    };
                    let gather = |rs: &[i32]| {
                        let mut x = Vec::with_capacity(rs.len() * h);
                        for &r in rs {
                            let r = usize::try_from(r).expect("token row is non-negative");
                            x.extend_from_slice(&host[r * h..(r + 1) * h]);
                        }
                        x
                    };
                    if split > 1 && rows.len() >= 2 * split && exec.on_host() {
                        let per = rows.len().div_ceil(split);
                        rows.par_chunks(per)
                            .map(|rs| crate::flex::switches::scoped(prof.clone(), || exec.run(&gather(rs), rs.len(), h)))
                            .collect::<Vec<_>>()
                            .concat()
                    } else {
                        exec.run(&gather(rows), rows.len(), h)
                    }
                }))
                .collect()
        });
        let mut slots: Vec<Option<Vec<f32>>> = vec![None; active.len()];
        for (i, y) in order.into_iter().zip(ran) {
            slots[i] = Some(y);
        }
        let outputs: Vec<Vec<f32>> = slots.into_iter().map(|y| y.expect("every expert ran")).collect();
        for (i, (e, _)) in active.iter().enumerate() {
            if send[i] && !self.is_hot(layer, *e) {
                self.evict_unit(layer, *e);
            }
        }
        if split_dev.is_some() {
            self.observe_miss_split(layer, bt, started.elapsed());
        }
        self.release_transient(layer);
        let mut out = vec![0f32; bt * h];
        for ((_, (rows, weights)), y) in active.iter().zip(&outputs) {
            for (i, &r) in rows.iter().enumerate() {
                let w = weights[i];
                let r = usize::try_from(r).expect("token row is non-negative");
                let dst = &mut out[r * h..(r + 1) * h];
                for (d, &v) in dst.iter_mut().zip(&y[i * h..(i + 1) * h]) {
                    // Two roundings on purpose (no fused multiply-add): the
                    // pooled path must match the local scatter-add.
                    let scaled = w * v;
                    *d += scaled;
                }
            }
        }
        Tensor::<2>::from_data(
            burn::tensor::TensorData::new(out, [bt, h]),
            (&device, crate::backend::float_dtype(&device)),
        )
    }
}

/// The pinned CPU pool expert work runs on: one worker per CPU, fastest
/// first ([`crate::backend::cpus_ranked`]), built once.
fn expert_cpu_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        crate::backend::pinned_pool(crate::backend::cpus_ranked(), n)
            .or_else(|_| rayon::ThreadPoolBuilder::new().num_threads(n).build())
            .expect("expert CPU pool")
    })
}

/// The router of the shared MoE path: per row, keep the units with the
/// highest gate energy until the kept energy (plus `local`, the share that
/// always runs) covers `frac` of the row's total; skip the rest. Returns,
/// per unit, its kept rows ascending. `frac >= 1` keeps every unit.
#[must_use]
pub fn coverage_route(energies: &[Vec<f32>], local: &[f32], rows: usize, frac: f32) -> Vec<Vec<i32>> {
    let n = energies.len();
    let mut out = vec![Vec::new(); n];
    let mut order: Vec<usize> = (0..n).collect();
    for r in 0..rows {
        let row = i32::try_from(r).expect("token row fits i32");
        if frac >= 1.0 {
            out.iter_mut().for_each(|o: &mut Vec<i32>| o.push(row));
            continue;
        }
        let loc = local.get(r).copied().unwrap_or(0.0).max(0.0);
        let total: f32 = loc + energies.iter().map(|e| e[r].max(0.0)).sum::<f32>();
        let target = frac * total;
        order.sort_by(|&a, &b| energies[b][r].total_cmp(&energies[a][r]).then(a.cmp(&b)));
        let mut covered = loc;
        for &e in &order {
            if covered >= target {
                break;
            }
            out[e].push(row);
            covered += energies[e][r].max(0.0);
        }
    }
    out
}

impl std::fmt::Debug for ExpertPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertPool")
            .field("layers", &self.num_layers())
            .field("keep", &self.keep_fraction())
            .finish_non_exhaustive()
    }
}

impl ExpertPool {
    /// The router's keep-fraction (`1.0` = exact).
    #[must_use]
    pub fn keep_fraction(&self) -> f32 {
        f32::from_bits(self.keep.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The router's gate sample stride (1: the whole gate).
    #[must_use]
    pub fn probe_stride(&self) -> usize {
        self.probe_stride.load(std::sync::atomic::Ordering::Relaxed).max(1)
    }

    /// Set the router's gate sample stride (every `stride`-th 32-neuron
    /// block of each unit's gate estimates its energy): what
    /// [`crate::auto`]'s router-sample knob turns. Units read it too, so a
    /// unit run alone routes the same.
    pub fn set_probe_stride(&self, stride: usize) {
        self.probe_stride.store(stride.max(1), std::sync::atomic::Ordering::Relaxed);
        for l in 0..self.num_layers() {
            for e in 0..self.row_len(l) {
                self.get(l, e).set_probe_stride(stride.max(1));
            }
        }
    }

    /// Set the router's keep-fraction (clamped to `(0, 1]`): what
    /// [`crate::auto`]'s knob search turns.
    pub fn set_keep_fraction(&self, frac: f32) {
        let f = if frac.is_finite() { frac.clamp(1e-3, 1.0) } else { 1.0 };
        self.keep.store(f.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Is the router skipping (keep-fraction below 1)?
    #[must_use]
    pub fn routed(&self) -> bool {
        self.keep_fraction() < 1.0
    }

    /// The top-k a routed MoE should use given its own `k`.
    #[must_use]
    pub fn top_k(&self, k: usize) -> usize {
        match self.k_cap.load(std::sync::atomic::Ordering::Relaxed) {
            0 => k,
            cap => k.min(cap).max(1),
        }
    }

    /// Cap the routed top-k (`0` = none).
    pub fn set_top_k_cap(&self, cap: usize) {
        self.k_cap.store(cap, std::sync::atomic::Ordering::Relaxed);
    }

    /// Is `(layer, e)` in the fast tier?
    #[must_use]
    pub fn is_hot(&self, layer: usize, e: usize) -> bool {
        self.hot
            .get(layer)
            .and_then(|l| l.get(e))
            .is_some_and(|h| h.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Run cold units on `pool` (`None`: alongside the hot ones).
    pub fn set_cold_pool(&self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        *self
            .cold_pool
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = pool;
    }

    /// Mark `(layer, e)` as placed in the fast tier (or not): lookahead and
    /// the miss split leave placed units staged.
    pub fn set_hot(&self, layer: usize, e: usize, hot: bool) {
        if let Some(f) = self.hot.get(layer).and_then(|l| l.get(e)) {
            f.store(hot, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Host-side routed experts: `members[e]` lists `(row, weight)` for
    /// expert `e` of `layer`; `xs` is `[n, h]`. Every hit expert runs once on
    /// its gathered rows (rayon), cold ones on the cold pool when one is set
    /// (concurrently with the hot ones); outputs are scatter-added in
    /// ascending expert id, so the sum does not depend on placement.
    ///
    /// # Panics
    /// An expert's executor panics (I/O on a streamed bank).
    pub fn run_routed_host(
        &self,
        layer: usize,
        xs: &[f32],
        n: usize,
        h: usize,
        members: &[Vec<(usize, f32)>],
    ) -> Vec<f32> {
        use rayon::prelude::*;
        let hit: Vec<usize> = (0..members.len()).filter(|&e| !members[e].is_empty()).collect();
        for &e in &hit {
            self.hits[layer][e].fetch_add(members[e].len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let prof = crate::flex::switches::current();
        let run = |e: usize| -> Vec<f32> {
            let rows = &members[e];
            let mut x = Vec::with_capacity(rows.len() * h);
            for &(t, _) in rows {
                x.extend_from_slice(&xs[t * h..(t + 1) * h]);
            }
            crate::flex::switches::scoped(prof.clone(), || self.get(layer, e).run(&x, rows.len(), h))
        };
        let cold_pool = self
            .cold_pool
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let mut outs: Vec<Option<Vec<f32>>> = vec![None; members.len()];
        match cold_pool {
            Some(cp) => {
                let (hot, cold): (Vec<usize>, Vec<usize>) =
                    hit.iter().partition(|&&e| self.is_hot(layer, e));
                let (ho, co) = rayon::join(
                    || hot.par_iter().map(|&e| run(e)).collect::<Vec<_>>(),
                    || cp.install(|| cold.par_iter().map(|&e| run(e)).collect::<Vec<_>>()),
                );
                for (e, y) in hot.into_iter().zip(ho).chain(cold.into_iter().zip(co)) {
                    outs[e] = Some(y);
                }
            }
            None => {
                let ys: Vec<Vec<f32>> = hit.par_iter().map(|&e| run(e)).collect();
                for (e, y) in hit.iter().zip(ys) {
                    outs[*e] = Some(y);
                }
            }
        }
        let mut out = vec![0f32; n * h];
        for &e in &hit {
            let y = outs[e].as_ref().expect("every hit expert ran");
            for (i, &(t, w)) in members[e].iter().enumerate() {
                let dst = &mut out[t * h..(t + 1) * h];
                for (o, &v) in dst.iter_mut().zip(&y[i * h..(i + 1) * h]) {
                    // Two roundings on purpose (no mul_add).
                    let weighted = w * v;
                    *o += weighted;
                }
            }
        }
        out
    }
}

/// Hit rate below which router-lookahead prefetch turns itself off (after
/// [`PREFETCH_MIN_SAMPLES`] predictions): staging misses costs transfers.
pub const PREFETCH_MIN_HIT_RATE: f64 = 0.5;
/// Predictions scored before the self-disable rule applies.
pub const PREFETCH_MIN_SAMPLES: u64 = 256;

impl ExpertPool {
    /// Turn router-lookahead prefetch on or off (resets its score).
    pub fn set_prefetch(&self, on: bool) {
        self.prefetch.store(on, std::sync::atomic::Ordering::Relaxed);
        self.predict_score.iter().for_each(|c| c.store(0, std::sync::atomic::Ordering::Relaxed));
    }

    /// Is prefetch on?
    #[must_use]
    pub fn prefetching(&self) -> bool {
        self.prefetch.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// (hits, predicted) since prefetch was last turned on.
    #[must_use]
    pub fn prediction_score(&self) -> (u64, u64) {
        (
            self.predict_score[0].load(std::sync::atomic::Ordering::Relaxed),
            self.predict_score[1].load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Router lookahead: `scores[e]` is the predicted weight of `layer`'s
    /// expert `e` (the next layer's router — or, for a partitioned dense
    /// FFN, its `gate_energy` — run on the current hidden state). Stages
    /// the highest-scoring experts not yet resident, up to `k` of them and
    /// `budget_bytes`, onto `device`. Returns how many were staged.
    pub fn predict_and_stage(
        &self,
        layer: usize,
        scores: &[f32],
        k: usize,
        budget_bytes: u64,
        device: &Device,
    ) -> usize {
        if !self.prefetching() || layer >= self.num_layers() {
            return 0;
        }
        let mut order: Vec<usize> = (0..scores.len().min(self.row_len(layer))).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(k);
        let mut used = 0u64;
        let mut staged = 0;
        let mut newly = Vec::new();
        for &e in &order {
            if self.unit_staged(layer, e) {
                continue;
            }
            let b = self.home(layer, e).stage_bytes().max(1);
            if used + b > budget_bytes && staged > 0 {
                break;
            }
            self.stage_unit(layer, e, device, false);
            newly.push(e);
            used += b;
            staged += 1;
        }
        self.transient
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(layer)
            .or_default()
            .extend(newly);
        self.predicted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(layer, order);
        staged
    }

    /// Score `layer`'s last prediction against the experts that actually
    /// ran; turns prefetch off when it has stopped paying.
    pub fn score_prediction(&self, layer: usize, routing: &Routing) {
        self.score_ran(layer, &|e| routing.per_expert.get(e).is_some_and(|(r, _)| !r.is_empty()));
    }

    /// [`Self::score_prediction`] over any notion of "ran": `ran(e)` says
    /// whether unit `e` of `layer` was used.
    pub fn score_ran(&self, layer: usize, ran: &dyn Fn(usize) -> bool) {
        let Some(pred) = self
            .predicted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&layer)
        else {
            return;
        };
        let hits = pred.iter().filter(|&&e| ran(e)).count() as u64;
        let h = self.predict_score[0].fetch_add(hits, std::sync::atomic::Ordering::Relaxed) + hits;
        let n = self.predict_score[1].fetch_add(pred.len() as u64, std::sync::atomic::Ordering::Relaxed)
            + pred.len() as u64;
        if n >= PREFETCH_MIN_SAMPLES && (h as f64) < PREFETCH_MIN_HIT_RATE * n as f64 {
            self.prefetch.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Re-tier hysteresis: swap only when the predicted gain is at least
    /// `RETIER_MIN_GAIN` (cost before / cost after).
    #[must_use]
    pub fn worth_retier(cost_now: f64, cost_next: f64) -> bool {
        cost_next > 0.0 && cost_now / cost_next >= RETIER_MIN_GAIN
    }

    /// Persist the routing hotness under `id` (merged into what was saved)
    /// so the next load seeds placement from it. Returns the merged vector.
    #[must_use]
    pub fn persist_hotness(&self, id: &str) -> Vec<u64> {
        Self::persist_hits(id, &self.take_hits())
    }

    /// Merge `fresh` hits into what is persisted under `id`; returns the
    /// merged vector.
    #[must_use]
    pub fn persist_hits(id: &str, fresh: &[u64]) -> Vec<u64> {
        let key = format!("hotness-{id}");
        let mut saved: Vec<u64> = crate::persist::read(&key)
            .and_then(|j| serde_json::from_str(&j).ok())
            .filter(|v: &Vec<u64>| v.len() == fresh.len())
            .unwrap_or_else(|| vec![0; fresh.len()]);
        saved.iter_mut().zip(fresh).for_each(|(s, f)| *s = s.saturating_add(*f));
        if let Ok(j) = serde_json::to_string(&saved) {
            crate::persist::write(&key, &j);
        }
        saved
    }

    /// The hotness last persisted under `id` (`None`: none, or another shape).
    #[must_use]
    pub fn saved_hotness(&self, id: &str) -> Option<Vec<u64>> {
        let n: usize = (0..self.num_layers()).map(|l| self.row_len(l)).sum();
        crate::persist::read(&format!("hotness-{id}"))
            .and_then(|j| serde_json::from_str::<Vec<u64>>(&j).ok())
            .filter(|v| v.len() == n)
    }
}

impl ExpertPool {
    /// Does any executor stage (see [`ExpertExec::stageable`])?
    #[must_use]
    pub fn stageable(&self) -> bool {
        (0..self.num_layers()).any(|l| (0..self.row_len(l)).any(|e| self.home(l, e).stageable()))
    }

    /// Is this a sequence pool (units with output channels, run as views
    /// by the layer's own grouped executor on its device)? Its staged
    /// copies give that executor's bits only on the same kind of device,
    /// and keep-all never serves them, so a tier on another device buys
    /// nothing and costs exactness.
    #[must_use]
    pub fn sequence_form(&self) -> bool {
        (0..self.num_layers()).any(|l| (0..self.row_len(l)).any(|e| !self.home(l, e).out_channels().is_empty()))
    }

    /// Bytes one lookahead may stage.
    #[must_use]
    pub fn prefetch_budget(&self) -> u64 {
        self.prefetch_budget.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Bound what one lookahead stages (`u64::MAX`: only its `k`).
    pub fn set_prefetch_budget(&self, bytes: u64) {
        self.prefetch_budget.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Partitioned dense FFN lookahead: `layer + 1`'s clusters scored by
    /// their `gate_energy` on the current hidden state `xt` (summed over
    /// rows), the best staged onto `device` within the prefetch budget —
    /// so their transfers overlap this layer. No-op unless prefetch is on.
    /// Returns how many were staged.
    ///
    /// # Panics
    /// The hidden state fails to read back as f32.
    pub fn lookahead_dense(&self, layer: usize, xt: &Tensor<2>, device: &Device) -> usize {
        let next = layer + 1;
        if !self.prefetching() || next >= self.num_layers() || self.row_len(next) == 0 {
            return 0;
        }
        let [bt, h] = xt.dims();
        let host: Vec<f32> = xt
            .clone()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("lookahead input read back");
        let scores: Vec<f32> = (0..self.row_len(next))
            .map(|e| self.get(next, e).gate_energy(&host, bt, h).iter().sum())
            .collect();
        self.predict_and_stage(next, &scores, scores.len(), self.prefetch_budget(), device)
    }

    /// Evict what a prediction staged for `layer` (now that it ran), except
    /// units placement made hot.
    fn release_transient(&self, layer: usize) {
        let staged = self
            .transient
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&layer);
        for e in staged.into_iter().flatten() {
            if !self.is_hot(layer, e) {
                self.evict_unit(layer, e);
            }
        }
    }

    /// Turn the miss split on (`Some(device)`: where the sent share runs)
    /// or off. Resets the per-layer controllers.
    pub fn set_miss_split(&self, device: Option<Device>) {
        *self
            .miss_device
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = device;
        self.miss_ctl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn miss_device(&self) -> Option<Device> {
        self.miss_device
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// The share of `layer`'s non-resident experts the miss split sends to
    /// the device right now, in `[0, 1]`.
    #[must_use]
    pub fn miss_fraction(&self, layer: usize) -> f32 {
        let per_mille = self
            .miss_ctl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&layer)
            .map_or(0, crate::adapt::Controller::budget);
        (f64_from_u64(per_mille) / MISS_SCALE as f64) as f32
    }

    /// Feed one timed layer (`rows` token rows in `took`) to `layer`'s
    /// AIMD controller: the share grows while throughput improves, falls
    /// back to the best share when it regresses.
    pub fn observe_miss_split(&self, layer: usize, rows: usize, took: std::time::Duration) {
        let secs = took.as_secs_f64().max(1e-9);
        let mut ctl = self
            .miss_ctl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let c = ctl
            .entry(layer)
            .or_insert_with(|| crate::adapt::Controller::new(miss_policy(), 0));
        let _ = c.observe(
            &crate::adapt::Sample {
                tokens_per_sec: f64_from_usize(rows) / secs,
                device_alloc_failed: false,
                host_available_bytes: None,
                device_bytes_in_use: c.budget(),
            },
            std::time::Instant::now(),
        );
    }
}

/// Fixed-point scale of the miss-split share (the controller's "bytes").
const MISS_SCALE: u64 = 1000;

/// The miss split's AIMD policy: share in per-mille, 10 % steps up, halve
/// on regression, judged every layer call (the timing is per layer).
fn miss_policy() -> crate::adapt::Policy {
    crate::adapt::Policy {
        floor_bytes: 0,
        ceiling_bytes: MISS_SCALE,
        grow_step_bytes: MISS_SCALE / 10,
        shrink_factor: 0.5,
        dwell: std::time::Duration::ZERO,
        deadband: 0.05,
    }
}

/// How many of `misses` a share `frac` sends.
fn miss_count(misses: usize, frac: f32) -> usize {
    let n = (f64_from_usize(misses) * f64::from(frac.clamp(0.0, 1.0))).round();
    (n as usize).min(misses)
}

/// Minimum predicted speed-up before a re-tier moves anything.
pub const RETIER_MIN_GAIN: f64 = 1.5;

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use mummu_num::f32_from_usize;

    /// A host Q8 expert staged onto the GPU (the miss split, placement)
    /// computes what the host computes. Moving the packed Q8 tensor across
    /// backends returned garbage (~1e-29) and made OLMoE's logits NaN.
    #[test]
    fn q8_expert_copy_to_gpu_matches_host() {
        let host = crate::backend::cpu_device();
        let Some(gpu) = crate::auto::accelerator(&host) else { return };
        let (h, inter) = (256usize, 128usize);
        let det = |n: usize, seed: u32| -> Vec<f32> {
            let mut s = 0x9E37_79B9u32 ^ seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (f32_from_usize((s >> 8) as usize) / 16_777_216.0 - 0.5) * 0.2
                })
                .collect()
        };
        let q = |d: Vec<f32>, dims: [usize; 2]| {
            Param::from_tensor(crate::quant::quantize_weight(
                crate::quant::QuantPolicy::Q8,
                Tensor::<2>::from_data(TensorData::new(d, dims), &host),
            ))
        };
        let w = ExpertWeights { gate: q(det(h * inter, 1), [h, inter]), up: q(det(h * inter, 2), [h, inter]), down: q(det(inter * h, 3), [inter, h]) };
        assert!(matches!(w.gate.val().dtype(), DType::QFloat(_)));
        let tier = crate::tier::Tier { device: 0, precision: crate::pack::Precision::Q8 };
        let x = DeviceExpert::new(w, host, tier, 0);
        let y = x.copy_to(&gpu).expect("a host expert copies to the GPU");
        let inp = det(3 * h, 4);
        let (a, b) = (x.run(&inp, 3, h), y.run(&inp, 3, h));
        let m = a.iter().map(|v| v.abs()).fold(0f32, f32::max);
        let d = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(m > 0.0 && d <= m * 1e-3, "GPU copy diverges: max diff {d} vs max |y| {m}");
    }

    /// The judge scores non-finite candidate logits as unacceptable
    /// (`NaN.max(0.0)` used to make them a perfect 0).
    #[test]
    fn judge_rejects_non_finite_logits() {
        let base = crate::auto::Output::Logits { rows: vec![1.0, 2.0, 3.0, 0.5, 0.1, 0.2], vocab: 3 };
        let nan = crate::auto::Output::Logits { rows: vec![f32::NAN; 6], vocab: 3 };
        assert!(!nan.acceptable(&base));
        assert!(base.acceptable(&base));
    }

    type Dev = burn::tensor::Device;

    const HIDDEN: usize = 4;
    const INTER: usize = 3;
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;

    /// Deterministic weights: expert `e`'s matrices are small distinct
    /// sinusoids so every expert computes something different.
    fn moe(device: &Dev) -> SparseMoe {
        let fill = |seed: f32, dims: [usize; 3]| {
            let n = dims[0] * dims[1] * dims[2];
            let data: Vec<f32> = (0..n)
                .map(|i| f32_from_usize(i).mul_add(0.37, seed).sin() * 0.5)
                .collect();
            Param::from_tensor(Tensor::<3>::from_data(TensorData::new(data, dims), device))
        };
        let router_data: Vec<f32> = (0..HIDDEN * EXPERTS)
            .map(|i| f32_from_usize(i).mul_add(0.61, 1.0).cos() * 0.5)
            .collect();
        let mut m = SparseMoeConfig {
            hidden_size: HIDDEN,
            expert_intermediate_size: INTER,
            num_experts: EXPERTS,
            num_experts_per_tok: TOP_K,
        }
        .init(device);
        // Burn Linear stores weight as [in, out].
        m.gate.weight = Param::from_tensor(Tensor::<2>::from_data(
            TensorData::new(router_data, [HIDDEN, EXPERTS]),
            device,
        ));
        m.experts.gate = fill(0.1, [EXPERTS, INTER, HIDDEN]);
        m.experts.up = fill(1.7, [EXPERTS, INTER, HIDDEN]);
        m.experts.down = fill(3.3, [EXPERTS, HIDDEN, INTER]);
        m
    }

    /// The per-expert routed path must equal the dense-mask path exactly
    /// (same math, different data movement) — the P9 `MoE` gate.
    #[test]
    fn per_expert_routed_matches_dense_mask() {
        let device = crate::backend::cpu_device();
        let dense = moe(&device);
        // Split the fused banks into per-expert Linear-layout triples.
        let experts: Vec<ExpertWeights> = (0..EXPERTS)
            .map(|e| {
                let slice = |bank: &Param<Tensor<3>>| -> Tensor<2> {
                    let [_, out, inp] = bank.val().dims();
                    bank.val()
                        .narrow(0, e, 1)
                        .reshape([out, inp])
                        .swap_dims(0, 1) // [in, out] Linear layout
                };
                ExpertWeights {
                    gate: Param::from_tensor(slice(&dense.experts.gate)),
                    up: Param::from_tensor(slice(&dense.experts.up)),
                    down: Param::from_tensor(slice(&dense.experts.down)),
                }
            })
            .collect();
        let per_expert = SparseMoePerExpert {
            gate: dense.gate.clone(),
            experts,
        };

        for (t, seed, norm) in [(1usize, 2.0f32, false), (5, 7.0, false), (5, 7.0, true)] {
            let x = input(t, seed, &device);
            let a = dense
                .forward(x.clone(), TOP_K, norm)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let b = per_expert
                .forward(x, TOP_K, norm)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (i, (da, db)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (da - db).abs() < 1e-5,
                    "t={t} norm={norm} elem {i}: dense {da} vs routed {db}"
                );
            }
        }
    }

    /// The working set end to end: a scheduler plan drives real staging and
    /// eviction in the pool, the device budget is respected, and the layer
    /// still computes the right answer whether its experts were staged or
    /// overflowed to the host.
    #[test]
    fn pooled_experts_match_local_and_hot_swap() {
        use crate::tier::{Precision, Tier};
        use std::sync::Arc;
        let device = crate::backend::cpu_device();
        let dense = moe(&device);
        let split = |e: usize| -> ExpertWeights {
            let slice = |bank: &Param<Tensor<3>>| -> Tensor<2> {
                let [_, out, inp] = bank.val().dims();
                bank.val()
                    .narrow(0, e, 1)
                    .reshape([out, inp])
                    .swap_dims(0, 1)
            };
            ExpertWeights {
                gate: Param::from_tensor(slice(&dense.experts.gate)),
                up: Param::from_tensor(slice(&dense.experts.up)),
                down: Param::from_tensor(slice(&dense.experts.down)),
            }
        };
        let local = SparseMoePerExpert {
            gate: dense.gate.clone(),
            experts: (0..EXPERTS).map(split).collect(),
        };
        // `Device` is a clonable runtime value in burn 0.22 (not a `Copy`
        // marker type), so the closure clones per expert instead of copying.
        let exec = |e: usize, tier: Tier| -> Arc<dyn ExpertExec> {
            Arc::new(DeviceExpert {
                native_ok: std::sync::atomic::AtomicBool::new(true),
                sites: super::super::kquant::SiteGuard::default(),
                weights: split(e),
                device: device.clone(),
                tier,
                bytes: 0,
            })
        };
        let f32_tier = Tier {
            device: 0,
            precision: Precision::F32,
        };
        let pool = ExpertPool::new(vec![(0..EXPERTS).map(|e| exec(e, f32_tier)).collect()]);
        assert_eq!((pool.num_layers(), pool.experts_per_layer()), (1, EXPERTS));

        for (t, seed, norm) in [(1usize, 2.0f32, false), (5, 7.0, true)] {
            let x = input(t, seed, &device);
            let a = local
                .forward(x.clone(), TOP_K, norm)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let b = local
                .forward_pooled(x, TOP_K, norm, &pool, 0)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (i, (da, db)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (da - db).abs() < 1e-5,
                    "t={t} elem {i}: local {da} vs pooled {db}"
                );
            }
        }
        // Hits were counted: t=1 and t=5 with top-2 → 12 routed rows total.
        let hits = pool.take_hits();
        assert_eq!(hits.iter().sum::<u64>(), 12, "{hits:?}");
        assert_eq!(pool.take_hits().iter().sum::<u64>(), 0);

        // Hot-swap expert 1 onto a different tier (same weights): output
        // unchanged, tier bookkeeping updated, old executor handed back.
        let q_tier = Tier {
            device: 1,
            precision: Precision::Q8,
        };
        let old = pool.swap(0, 1, exec(1, q_tier));
        assert_eq!(old.tier(), f32_tier);
        assert_eq!(pool.tiers()[1], q_tier);
        let x = input(5, 7.0, &device);
        let a = local
            .forward(x.clone(), TOP_K, true)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = local
            .forward_pooled(x, TOP_K, true, &pool, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (da, db)) in a.iter().zip(&b).enumerate() {
            assert!((da - db).abs() < 1e-5, "after swap elem {i}: {da} vs {db}");
        }
    }

    /// `compute_weight` hands `matmul` something that produces the RIGHT
    /// ANSWER — either the quantized weight itself (where the backend
    /// multiplies it natively) or a dequantized copy (where it does not).
    ///
    /// The test asserts the invariant, not the mechanism: which branch runs
    /// depends on the backend, the burn version and the dtype, and is probed
    /// at runtime. Asserting "it always dequantizes" would have to be
    /// rewritten every time a backend gains a working kernel — and would
    /// have failed the moment burn 0.22 fixed CUDA.
    #[test]
    fn compute_weight_yields_a_matmul_ready_weight() {
        use crate::quant::{QuantPolicy, quantize_weight};
        use burn::tensor::TensorData;
        let device = crate::backend::cpu_device();
        let vals: Vec<f32> = (0..32 * 64usize)
            .map(|i| (f32_from_usize(i) * 0.05).sin())
            .collect();
        let t = Tensor::<2>::from_data(TensorData::new(vals, [32, 64]), &device);

        // Float param: returned as-is (still float, never re-quantized).
        let out_f32 = compute_weight(&Param::from_tensor(t.clone()));
        assert!(
            !matches!(out_f32.dtype(), DType::QFloat(_)),
            "float weight must stay float"
        );

        // Quantized param: whatever comes back must MULTIPLY correctly.
        let q = quantize_weight(QuantPolicy::Q8, t.clone());
        assert!(
            matches!(q.dtype(), DType::QFloat(_)),
            "weight should be quantized"
        );
        let ready = compute_weight(&Param::from_tensor(q));

        let x = Tensor::<2>::from_data(
            TensorData::new(vec![0.25f32; 32], [1, 32]),
            (&device, crate::backend::float_dtype(&device)),
        );
        let want = x.clone().matmul(t).into_data().try_to_vec::<f32>().unwrap();
        let got = x.matmul(ready).into_data().try_to_vec::<f32>().unwrap();
        let scale = want.iter().map(|v| v.abs()).fold(1e-3, f32::max);
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 0.05 * scale,
                "elem {i}: quantized path gave {b}, f32 gave {a}"
            );
        }
    }

    /// On wgpu a quantized weight must come back float from
    /// `compute_weight`: the native `q_matmul` panics on shapes the tier
    /// planner routinely produces (m=1 decode x some group widths), so the
    /// packed tensor must never reach `matmul`. Storage stays quantized;
    /// only the multiply dequantizes. Skips without a wgpu device.
    #[test]
    fn wgpu_weights_are_dequantized_before_matmul() {
        if !crate::backend::inventory().has_gpu() {
            return;
        }
        let device = crate::backend::gpu_device();
        if !is_wgpu(&device) {
            return;
        }
        let vals: Vec<f32> = (0..64 * 64usize)
            .map(|i| (f32_from_usize(i) * 0.03).sin())
            .collect();
        let t = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(vals, [64, 64]),
            (&device, crate::backend::float_dtype(&device)),
        );
        let q = crate::quant::quantize_weight(crate::quant::QuantPolicy::Q8, t);
        assert!(
            matches!(q.dtype(), DType::QFloat(_)),
            "setup: weight quantized"
        );
        let ready = compute_weight(&Param::from_tensor(q));
        assert!(
            !matches!(ready.dtype(), DType::QFloat(_)),
            "a packed weight must never reach matmul on wgpu"
        );
    }

    fn input(t: usize, seed: f32, device: &Dev) -> Tensor<3> {
        let data: Vec<f32> = (0..t * HIDDEN)
            .map(|i| ((f32_from_usize(i) + seed) * 0.9).sin())
            .collect();
        Tensor::<1>::from_data(TensorData::new(data, [t * HIDDEN]), device).reshape([1, t, HIDDEN])
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Hand-rolled f32 reference of the whole block (per token: router
    /// softmax, top-k, sparse weighted sum of per-expert `SwiGLUs`).
    fn reference(model: &SparseMoe, xs: &[f32], t: usize, norm: bool) -> Vec<f32> {
        let rw = model
            .gate
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(); // [h, e]
        let gw = model
            .experts
            .gate
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(); // [e, inter, h]
        let uw = model
            .experts
            .up
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let dw = model
            .experts
            .down
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(); // [e, h, inter]
        let mut out = vec![0f32; t * HIDDEN];
        for tok in 0..t {
            let xrow = &xs[tok * HIDDEN..][..HIDDEN];
            // Router logits then softmax over all experts.
            let mut logits = [0f32; EXPERTS];
            for (e, logit) in logits.iter_mut().enumerate() {
                *logit = (0..HIDDEN).map(|i| xrow[i] * rw[i * EXPERTS + e]).sum();
            }
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|v| v / total).collect();
            // Top-k expert ids by probability.
            let mut order: Vec<usize> = (0..EXPERTS).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            let picked = &order[..TOP_K];
            let denom: f32 = if norm {
                picked.iter().map(|&e| probs[e]).sum()
            } else {
                1.0
            };
            for &e in picked {
                let weight = probs[e] / denom;
                // SwiGLU of expert e.
                let mut act = [0f32; INTER];
                for (j, slot) in act.iter_mut().enumerate() {
                    let gate_v: f32 = (0..HIDDEN)
                        .map(|i| xrow[i] * gw[(e * INTER + j) * HIDDEN + i])
                        .sum();
                    let up_v: f32 = (0..HIDDEN)
                        .map(|i| xrow[i] * uw[(e * INTER + j) * HIDDEN + i])
                        .sum();
                    *slot = silu(gate_v) * up_v;
                }
                for i in 0..HIDDEN {
                    let down_v: f32 = (0..INTER)
                        .map(|j| act[j] * dw[(e * HIDDEN + i) * INTER + j])
                        .sum();
                    // Two roundings, like the tensor path it checks.
                    let scaled = weight * down_v;
                    out[tok * HIDDEN + i] += scaled;
                }
            }
        }
        out
    }

    #[test]
    fn forward_matches_the_hand_rolled_sparse_reference() {
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        // Both shapes the decoder actually runs: a multi-token prefill and
        // the single-token decode step.
        for t in [5, 1] {
            for norm in [false, true] {
                let x = input(t, 2.0, &device);
                let xv = x.clone().into_data().try_to_vec::<f32>().unwrap();
                let got = m
                    .forward(x, TOP_K, norm)
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let want = reference(&m, &xv, t, norm);
                assert_eq!(got.len(), want.len());
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() < 1e-5,
                        "t={t} norm={norm} elem {i}: got {g} vs reference {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn top_k_equal_to_num_experts_uses_every_expert() {
        // With k == E and renorm the block degenerates to a full softmax
        // mixture — the reference covers it; this pins the k=E edge.
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        let x = input(3, 0.5, &device);
        let xv = x.clone().into_data().try_to_vec::<f32>().unwrap();
        let got = m
            .forward(x, EXPERTS, false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        // Reference with TOP_K replaced by all experts: weights are the full
        // softmax row, every expert contributes.
        let mut want = vec![0f32; 3 * HIDDEN];
        {
            let full = reference_all_experts(&m, &xv, 3);
            want.copy_from_slice(&full);
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "elem {i}: got {g} vs full-mixture {w}"
            );
        }
    }

    /// Full-mixture reference (every expert, softmax-weighted) for the k=E edge.
    fn reference_all_experts(model: &SparseMoe, xs: &[f32], t: usize) -> Vec<f32> {
        let rw = model
            .gate
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let gw = model
            .experts
            .gate
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let uw = model
            .experts
            .up
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let dw = model
            .experts
            .down
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut out = vec![0f32; t * HIDDEN];
        for tok in 0..t {
            let xrow = &xs[tok * HIDDEN..][..HIDDEN];
            let mut logits = [0f32; EXPERTS];
            for (e, logit) in logits.iter_mut().enumerate() {
                *logit = (0..HIDDEN).map(|i| xrow[i] * rw[i * EXPERTS + e]).sum();
            }
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            for e in 0..EXPERTS {
                let weight = exps[e] / total;
                let mut act = [0f32; INTER];
                for (j, slot) in act.iter_mut().enumerate() {
                    let gate_v: f32 = (0..HIDDEN)
                        .map(|i| xrow[i] * gw[(e * INTER + j) * HIDDEN + i])
                        .sum();
                    let up_v: f32 = (0..HIDDEN)
                        .map(|i| xrow[i] * uw[(e * INTER + j) * HIDDEN + i])
                        .sum();
                    *slot = silu(gate_v) * up_v;
                }
                for i in 0..HIDDEN {
                    let down_v: f32 = (0..INTER)
                        .map(|j| act[j] * dw[(e * HIDDEN + i) * INTER + j])
                        .sum();
                    // Two roundings, like the tensor path it checks.
                    let scaled = weight * down_v;
                    out[tok * HIDDEN + i] += scaled;
                }
            }
        }
        out
    }

    #[test]
    fn norm_topk_weights_change_the_mixture() {
        // norm_topk_prob renormalizes the k weights to sum 1 — unless the
        // top-k already captured all the mass, outputs must differ.
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        let x = input(4, 7.0, &device);
        let a = m
            .forward(x.clone(), TOP_K, false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = m
            .forward(x, TOP_K, true)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let differs = a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-7);
        assert!(differs, "renormalized weights should scale the output");
    }

    #[test]
    fn forward_is_position_independent() {
        // MoE acts per-token: the same row in different positions/batches
        // routes and computes identically.
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        let row = input(1, 11.0, &device);
        let double = Tensor::cat(vec![row.clone(), row.clone()], 1);
        let s = m
            .forward(row, TOP_K, false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let d = m
            .forward(double, TOP_K, false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(s.as_slice(), &d[..HIDDEN]);
        assert_eq!(s.as_slice(), &d[HIDDEN..]);
    }

    #[test]
    fn zero_input_gives_zero_output() {
        // Bias-free SwiGLU experts map 0 to 0 regardless of routing.
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        let x = Tensor::<3>::zeros([1, 2, HIDDEN], &device);
        let out = m
            .forward(x, TOP_K, false)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    #[should_panic(expected = "top_k")]
    fn forward_rejects_top_k_above_num_experts() {
        let device = crate::backend::cpu_device();
        let m = moe(&device);
        let x = input(1, 0.0, &device);
        let _ = m.forward(x, EXPERTS + 1, false);
    }

    #[test]
    #[should_panic(expected = "num_experts_per_tok")]
    fn config_rejects_zero_top_k() {
        let device = crate::backend::cpu_device();
        let _ = SparseMoeConfig {
            hidden_size: 4,
            expert_intermediate_size: 3,
            num_experts: 4,
            num_experts_per_tok: 0,
        }
        .init(&device);
    }
    /// Float experts through the one linear path compute exactly the math
    /// the hand-written matmuls did: bit-identical.
    #[test]
    fn float_experts_through_the_linear_path_are_unchanged() {
        let device = crate::backend::cpu_device();
        let dense = moe(&device);
        let x = input(5, 4.0, &device);
        let [b, t, h] = x.dims();
        let xt = x.reshape([b * t, h]);
        for e in 0..EXPERTS {
            let w = |bank: &Param<Tensor<3>>| {
                let [_, out, inp] = bank.val().dims();
                bank.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1)
            };
            let ew = ExpertWeights {
                gate: Param::from_tensor(w(&dense.experts.gate)),
                up: Param::from_tensor(w(&dense.experts.up)),
                down: Param::from_tensor(w(&dense.experts.down)),
            };
            let manual = activation::silu(xt.clone().matmul(ew.gate.val()))
                .mul(xt.clone().matmul(ew.up.val()))
                .matmul(ew.down.val());
            assert_eq!(vec2(ew.swiglu(xt.clone())), vec2(manual), "expert {e}");
        }
        // The fused bank's batched path: unchanged too.
        let bank = super::super::linear::project_bank(
            xt.clone().reshape([1, b * t, h]),
            dense.experts.gate.val(),
        );
        let manual = xt.reshape([1, b * t, h]).matmul(dense.experts.gate.val().swap_dims(1, 2));
        let flat = |t: Tensor<3>| t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
        assert_eq!(flat(bank), flat(manual));
    }

    /// Q4 experts through the one linear path (packed GEMV at decode, the
    /// packed GEMM / native path at prefill) give an acceptable output —
    /// judged by quality (`auto::Output`), not closeness to the float run.
    #[test]
    fn quantized_experts_through_the_linear_path_match_the_old_path() {
        use crate::quant::{QuantPolicy, quantize_weight};
        let device = crate::backend::cpu_device();
        let (h, inter, n_exp, vocab) = (64usize, 64usize, 4usize, 32usize);
        let det = |n: usize, seed: f32| -> Vec<f32> {
            // Pseudo-random (an LCG), so projections do not cancel the way
            // a smooth sinusoid does and Q4 noise is judged on real signal.
            let mut s = 0x9E37_79B9u32 ^ seed.to_bits();
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (f32_from_usize((s >> 8) as usize) / 16_777_216.0 - 0.5) * 0.6
                })
                .collect()
        };
        let t2 = |d: Vec<f32>, dims: [usize; 2]| Tensor::<2>::from_data(TensorData::new(d, dims), &device);
        let float: Vec<ExpertWeights> = (0..n_exp)
            .map(|e| {
                let s = f32_from_usize(e) * 3.1;
                ExpertWeights {
                    gate: Param::from_tensor(t2(det(h * inter, s + 0.1), [h, inter])),
                    up: Param::from_tensor(t2(det(h * inter, s + 1.3), [h, inter])),
                    down: Param::from_tensor(t2(det(inter * h, s + 2.7), [inter, h])),
                }
            })
            .collect();
        let q = |p: &Param<Tensor<2>>| Param::from_tensor(quantize_weight(QuantPolicy::Q4, p.val()));
        let quant: Vec<ExpertWeights> = float
            .iter()
            .map(|w| ExpertWeights { gate: q(&w.gate), up: q(&w.up), down: q(&w.down) })
            .collect();
        let router = crate::nn::linear_from(t2(det(h * n_exp, 5.0), [h, n_exp]), None);
        let head = t2(det(h * vocab, 9.0), [h, vocab]);
        let a = SparseMoePerExpert { gate: router.clone(), experts: float };
        let bq = SparseMoePerExpert { gate: router, experts: quant };
        let logits = |m: &SparseMoePerExpert, rows: usize| -> Vec<f32> {
            let mut out = Vec::new();
            // Decode-shape rows (GEMV) and one prefill batch (GEMM).
            for (r, n) in [(0usize, 1usize), (1, rows - 1)] {
                let x = t2(det(n * h, 11.0 + f32_from_usize(r)), [n, h]).reshape([1, n, h]);
                let y = m.forward(x, 2, false).reshape([n, h]);
                out.extend(vec2(y.matmul(head.clone())));
            }
            out
        };
        // Q4 against float on this synthetic bank (uniform weights, no
        // trained structure) is reported, not gated: the output-quality bar
        // is for real checkpoints. What is gated is that the one linear path
        // computes what the old quantized path (dequantize, then matmul)
        // did — so a checkpoint's quality is what it was before the move.
        let top1 = crate::auto::Output::Logits { rows: logits(&bq, 50), vocab }
            .distance(&crate::auto::Output::Logits { rows: logits(&a, 50), vocab });
        let x = t2(det(50 * h, 11.0), [50, h]);
        let routing = bq.route(x.clone(), 2, false);
        let deq = SparseMoePerExpert {
            gate: bq.gate.clone(),
            experts: bq
                .experts
                .iter()
                .map(|w| {
                    let d = |p: &Param<Tensor<2>>| Param::from_tensor(p.val().dequantize());
                    ExpertWeights { gate: d(&w.gate), up: d(&w.up), down: d(&w.down) }
                })
                .collect(),
        };
        let emb = |m: &SparseMoePerExpert, x: &Tensor<2>| crate::auto::Output::Embeddings {
            rows: vec2(m.run_local(x, &routing)),
            dim: h,
        };
        let vs_float = emb(&bq, &x).distance(&emb(&a, &x));
        let vs_old = emb(&bq, &x).distance(&emb(&deq, &x));
        eprintln!("q4 experts: top-1 distance {top1:.2}, cosine distance vs float {vs_float:.2}, vs dequantized path {vs_old:.4}");
        // Prefill rows take the host packed GEMM, which rounds activations
        // to i8 (measured cosine ~0.997 to the dequantized path here): a
        // change accepted by the output bar, not bit-equality.
        assert!(vs_old <= 1.0, "linear path is not acceptable against the dequantized path: {vs_old}");
        // Single decode rows take the packed GEMV: held to the same bar.
        let one = x.clone().narrow(0, 0, 1);
        let r1 = bq.route(one.clone(), 2, false);
        let e1 = |m: &SparseMoePerExpert| crate::auto::Output::Embeddings { rows: vec2(m.run_local(&one, &r1)), dim: h };
        let d1 = e1(&bq).distance(&e1(&deq));
        eprintln!("q4 experts: decode-row cosine distance vs dequantized path {d1:.4}");
        assert!(d1 <= 1.0, "decode GEMV vs dequantized path: {d1}");
    }

    /// The decode step with every routed expert in one call per stage is
    /// the per-expert loop, bit for bit.
    #[test]
    fn routed_decode_grouped_is_the_loop() {
        // The grouped path needs the VNNI twin on: hold off the tests that
        // force it off.
        let _twin = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        use crate::quant::{QuantPolicy, quantize_weight};
        use burn::tensor::Distribution;
        let device = crate::backend::cpu_device();
        let (h, inter, n_exp) = (64usize, 128usize, 8usize);
        let r = |a: usize, b: usize| Tensor::<2>::random([a, b], Distribution::Uniform(-0.5, 0.5), &device);
        let q = |t: Tensor<2>| Param::from_tensor(quantize_weight(QuantPolicy::Q4, t));
        let m = SparseMoePerExpert {
            gate: crate::nn::linear_from(r(h, n_exp), None),
            experts: (0..n_exp).map(|_| ExpertWeights { gate: q(r(h, inter)), up: q(r(h, inter)), down: q(r(inter, h)) }).collect(),
        };
        for seed in 0..4 {
            let x = Tensor::<2>::random([1, h], Distribution::Uniform(-1.0, 1.0 + seed as f64), &device);
            for k in [1, 4, 8] {
                let _hook = experts_only_lock();
                let routing = m.route(x.clone(), k, true);
                assert!(m.run_local_grouped(&x, &routing).is_some(), "grouped path engages");
                let g = vec2(m.run_local(&x, &routing));
                set_experts_only(true);
                let a = vec2(m.run_local(&x, &routing));
                set_experts_only(false);
                assert_eq!(g, a, "top-{k}");
            }
        }
    }

    /// A one-layer pool of host-backed [`DeviceExpert`]s over `moe`'s
    /// experts (two layers when `layers == 2`), plus the per-expert module.
    fn staged_pool(device: &Dev, layers: usize) -> (ExpertPool, SparseMoePerExpert) {
        use crate::tier::{Precision, Tier};
        use std::sync::Arc;
        let dense = moe(device);
        let split = |e: usize| -> ExpertWeights {
            let slice = |bank: &Param<Tensor<3>>| -> Tensor<2> {
                let [_, out, inp] = bank.val().dims();
                bank.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1)
            };
            ExpertWeights {
                gate: Param::from_tensor(slice(&dense.experts.gate)),
                up: Param::from_tensor(slice(&dense.experts.up)),
                down: Param::from_tensor(slice(&dense.experts.down)),
            }
        };
        let tier = Tier { device: 0, precision: Precision::F32 };
        let rows: Vec<Vec<Arc<dyn ExpertExec>>> = (0..layers)
            .map(|_| {
                (0..EXPERTS)
                    .map(|e| Arc::new(DeviceExpert::new(split(e), device.clone(), tier, 10)) as Arc<dyn ExpertExec>)
                    .collect()
            })
            .collect();
        let local = SparseMoePerExpert { gate: dense.gate.clone(), experts: (0..EXPERTS).map(split).collect() };
        (ExpertPool::new(rows), local)
    }

    /// The all-resident device path (one gather, one regroup, a weighted
    /// slot sum) equals the per-expert reference; uneven routing declines.
    #[test]
    fn resident_layer_matches_the_reference() {
        let device = crate::backend::cpu_device();
        let (pool, local) = staged_pool(&device, 1);
        for bt in [1usize, 5, 33] {
            let x = input(bt, 7.0, &device);
            let want = vec2(local.forward(x.clone(), TOP_K, true).reshape([bt, HIDDEN]));
            let xt = x.reshape([bt, HIDDEN]);
            let mut routing = softmax_route(&local.gate, xt.clone(), EXPERTS, TOP_K, true);
            let run = |r: &Routing| {
                let active: Vec<_> = r.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()).collect();
                let execs: Vec<_> = active.iter().map(|(e, _)| pool.get(0, *e)).collect();
                assert!(execs.iter().all(|e| e.resident_on(&device)));
                ExpertPool::run_layer_resident(&xt, &active, &execs)
            };
            let got = vec2(run(&routing).expect("every token has k experts"));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < 1e-5, "bt {bt}: {a} vs {b}");
            }
            if bt > 1 {
                let r = routing.per_expert.iter_mut().find(|(r, _)| !r.is_empty()).unwrap();
                r.0.pop();
                r.1.pop();
                assert!(run(&routing).is_none());
            }
        }
    }

    #[test]
    fn miss_split_never_changes_the_result_and_the_controller_moves() {
        // The flex switches (VNNI twin, bounded head) and the experts-only
        // hook are process-wide; tests that flip them hold these locks, so
        // a flip never lands between this test's two runs.
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let device = crate::backend::cpu_device();
        let (pool, local) = staged_pool(&device, 1);
        assert!(pool.stageable());
        let x = input(5, 7.0, &device);
        let want = vec2(local.forward(x.clone(), TOP_K, true).reshape([5, HIDDEN]));
        pool.set_miss_split(Some(device.clone()));
        assert_eq!(pool.miss_fraction(0), 0.0);
        for i in 0..4 {
            let got = vec2(local.forward_pooled(x.clone(), TOP_K, true, &pool, 0).reshape([5, HIDDEN]));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
            // The first observation always counts as an improvement: grown.
            // (Later ones are timed: a slower run may fall back to the best
            // share, which can be 0, so only the first is deterministic.)
            if i == 0 {
                assert!(pool.miss_fraction(0) > 0.0);
            }
        }
        // Sent experts went back after the layer (none are hot).
        assert_eq!(pool.staged_bytes(), 0);
        assert_eq!(miss_count(7, 0.3), 2);
        assert_eq!(miss_count(3, 1.5), 3);
        pool.set_miss_split(None);
        assert_eq!(pool.miss_fraction(0), 0.0);
    }

    #[test]
    fn olmoe_style_lookahead_stages_then_releases() {
        let device = crate::backend::cpu_device();
        let (pool, local) = staged_pool(&device, 2);
        pool.set_prefetch(true);
        let x = input(1, 3.0, &device);
        let want = vec2(local.forward(x.clone(), TOP_K, false).reshape([1, HIDDEN]));
        let got = local.forward_pooled_lookahead(x, TOP_K, false, &pool, 0, Some(&local), u64::MAX);
        assert_eq!(want, vec2(got.reshape([1, HIDDEN])));
        // Layer 1's predicted experts are staged, ahead of its run.
        assert_eq!(pool.staged_bytes(), 10 * TOP_K as u64);
        let x = input(1, 3.0, &device);
        let _ = local.forward_pooled_lookahead(x, TOP_K, false, &pool, 1, None, u64::MAX);
        assert_eq!(pool.staged_bytes(), 0, "released after layer 1 ran");
        assert_eq!(pool.prediction_score().1, TOP_K as u64);
    }

    #[test]
    fn dense_lookahead_ranks_by_next_gate_energy() {
        let device = crate::backend::cpu_device();
        let (pool, _) = staged_pool(&device, 2);
        let (_, xt) = router_pool(&device);
        assert_eq!(pool.lookahead_dense(0, &xt, &device), 0, "off by default");
        pool.set_prefetch(true);
        pool.set_prefetch_budget(20);
        assert_eq!(pool.lookahead_dense(0, &xt, &device), 2, "the budget bounds it");
        assert_eq!(pool.lookahead_dense(1, &xt, &device), 0, "no layer after the last");
        let out = pool.run_dense(1, xt, None);
        assert!(out.is_some());
        assert_eq!(pool.staged_bytes(), 0);
        let (hit, predicted) = pool.prediction_score();
        assert!(predicted > 0 && hit == predicted, "dense: every cluster runs");
    }

    fn router_pool(device: &Dev) -> (ExpertPool, Tensor<2>) {
        use crate::tier::{Precision, Tier};
        use std::sync::Arc;
        let dense = moe(device);
        let split = |e: usize| -> ExpertWeights {
            let slice = |bank: &Param<Tensor<3>>| -> Tensor<2> {
                let [_, out, inp] = bank.val().dims();
                bank.val().narrow(0, e, 1).reshape([out, inp]).swap_dims(0, 1)
            };
            ExpertWeights {
                gate: Param::from_tensor(slice(&dense.experts.gate)),
                up: Param::from_tensor(slice(&dense.experts.up)),
                down: Param::from_tensor(slice(&dense.experts.down)),
            }
        };
        let tier = Tier { device: 0, precision: Precision::F32 };
        let row: Vec<Arc<dyn ExpertExec>> = (0..EXPERTS)
            .map(|e| {
                Arc::new(DeviceExpert {
                    native_ok: std::sync::atomic::AtomicBool::new(true),
                    sites: super::super::kquant::SiteGuard::default(),
                    weights: split(e),
                    device: device.clone(),
                    tier,
                    bytes: 0,
                }) as Arc<dyn ExpertExec>
            })
            .collect();
        let x = input(5, 3.0, device);
        let [b, t, h] = x.dims();
        (ExpertPool::new(vec![row]), x.reshape([b * t, h]))
    }

    fn vec2(t: Tensor<2>) -> Vec<f32> {
        t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
    }

    /// Keep-fraction 1.0 is the dense path, bit for bit — through the
    /// exact path and through the router's host path alike.
    #[test]
    fn router_keep_one_is_bit_identical_to_dense() {
        let device = crate::backend::cpu_device();
        let (pool, x) = router_pool(&device);
        let dense = vec2(pool.run_dense(0, x.clone(), None).unwrap());
        pool.set_keep_fraction(1.0);
        assert!(!pool.routed());
        assert_eq!(vec2(pool.run_dense(0, x.clone(), None).unwrap()), dense);
        // Host path (tau 0 keeps every unit) with the router at 1.0.
        let routed = vec2(pool.run_dense(0, x, Some((0.0, &[]))).unwrap());
        assert_eq!(routed, dense);
        let (kept, offered) = pool.take_dense_rows();
        assert!(kept > 0 && offered > 0);
    }

    /// Below 1.0 the router skips units, and the result moves.
    #[test]
    fn router_below_one_skips_units() {
        let device = crate::backend::cpu_device();
        let (pool, x) = router_pool(&device);
        let dense = vec2(pool.run_dense(0, x.clone(), None).unwrap());
        let _ = pool.take_dense_rows();
        pool.set_keep_fraction(0.3);
        assert!(pool.routed());
        let skipped = vec2(pool.run_dense(0, x, None).unwrap());
        let (kept, offered) = pool.take_dense_rows();
        assert!(kept < offered, "{kept} of {offered}");
        assert_ne!(skipped, dense);
    }

    #[test]
    fn coverage_route_keeps_the_fewest_units_covering_the_target() {
        // One row; energies 5, 3, 1, 1 (total 10).
        let e = vec![vec![5.0], vec![3.0], vec![1.0], vec![1.0]];
        let keep = |f| coverage_route(&e, &[], 1, f).iter().map(|r| r.len()).collect::<Vec<_>>();
        assert_eq!(keep(0.5), vec![1, 0, 0, 0]);
        assert_eq!(keep(0.8), vec![1, 1, 0, 0]);
        assert_eq!(keep(0.9), vec![1, 1, 1, 0]);
        assert_eq!(keep(1.0), vec![1, 1, 1, 1]);
        // A local share that already covers the target skips every unit.
        assert_eq!(coverage_route(&e, &[90.0], 1, 0.9).iter().map(Vec::len).sum::<usize>(), 0);
    }

    #[test]
    fn prefetch_self_disables_when_predictions_miss() {
        let device = crate::backend::cpu_device();
        let (pool, _) = router_pool(&device);
        pool.set_prefetch(true);
        let miss = Routing { tokens: 1, per_expert: vec![(vec![0], vec![1.0]), (vec![], vec![]), (vec![], vec![]), (vec![], vec![])] };
        for _ in 0..PREFETCH_MIN_SAMPLES {
            pool.predict_and_stage(0, &[0.0, 0.0, 1.0, 0.5], 1, 0, &device);
            pool.score_prediction(0, &miss);
        }
        assert!(!pool.prefetching());
    }

    #[test]
    fn retier_needs_the_hysteresis_gain() {
        assert!(!ExpertPool::worth_retier(1.4, 1.0));
        assert!(ExpertPool::worth_retier(1.5, 1.0));
    }

}

// ===========================================================================
// Sequence experts. An expert of a sequence layer is a slice of that layer's
// output channels computed over the whole time axis: a shifted-GEMM conv
// (it reads a time halo around every output step), a recurrent cell (it
// carries state across calls), or a row FFN / projection. The pool runs the
// active ones and scatters their channels into the layer's output; with
// every expert active that is the dense layer, exactly. Executors that only
// implement the row form are row experts here (halo 0, no state).
// ===========================================================================

/// Channel axis of a sequence layer's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqLayout {
    /// `[b, c, t]` (convs).
    Channels,
    /// `[b, t, c]` (projections, recurrent cells).
    Rows,
}

impl SeqLayout {
    /// The channel dimension.
    #[must_use]
    pub const fn dim(self) -> usize {
        match self {
            Self::Channels => 1,
            Self::Rows => 2,
        }
    }
}

/// State a sequence layer carries between calls, per expert (recurrent
/// `(h, c)`, a streaming conv's halo tail). Empty and not carrying: every
/// call is a whole sequence.
#[derive(Default)]
pub struct SeqState {
    slots: std::collections::HashMap<usize, Box<dyn std::any::Any + Send>>,
    carry: bool,
}

impl SeqState {
    /// Whole-sequence calls: nothing is kept.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Streaming calls: experts keep their state here between calls.
    #[must_use]
    pub fn carrying() -> Self {
        Self { carry: true, ..Self::default() }
    }

    /// Does this state carry across calls?
    #[must_use]
    pub const fn carries(&self) -> bool {
        self.carry
    }

    /// Expert `e`'s state, taken out (put it back with [`Self::put`]).
    pub fn take<T: 'static>(&mut self, e: usize) -> Option<T> {
        let b = self.slots.remove(&e)?;
        b.downcast::<T>().ok().map(|b| *b)
    }

    /// Keep expert `e`'s state (only when carrying).
    pub fn put<T: Send + 'static>(&mut self, e: usize, v: T) {
        if self.carry {
            self.slots.insert(e, Box::new(v));
        }
    }

    /// Forget everything (a new stream).
    pub fn clear(&mut self) {
        self.slots.clear();
    }
}

/// The router's sample of a unit's neurons (`view`, 32-aligned ranges):
/// every `stride`-th 32-neuron block, in the view's order, at least one.
/// `1/stride` of the gate projection estimates each unit's gate energy
/// ([`probe_scale`] scales it back), so routing costs a fraction of the
/// layer. Stride 1 is the whole gate (the exact router); the stride is an
/// auto knob ([`ExpertPool::set_probe_stride`]), judged and timed.
#[must_use]
pub(crate) fn probe_ranges(view: &[std::ops::Range<usize>], stride: usize) -> Vec<std::ops::Range<usize>> {
    let stride = stride.max(1);
    const BLOCK: usize = 32;
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut i = 0;
    for r in view {
        let mut s = r.start;
        while s < r.end {
            let e = (s + BLOCK).min(r.end);
            if i % stride == 0 {
                match out.last_mut() {
                    Some(l) if l.end == s => l.end = e,
                    _ => out.push(s..e),
                }
            }
            i += 1;
            s = e;
        }
    }
    out
}

/// The factor from a unit's sampled gate energy to its whole one.
#[must_use]
pub(crate) fn probe_scale(view: &[std::ops::Range<usize>], probe: &[std::ops::Range<usize>]) -> f32 {
    let n: usize = view.iter().map(std::ops::Range::len).sum();
    let p: usize = probe.iter().map(std::ops::Range::len).sum();
    n as f32 / p.max(1) as f32
}

static ROUTE_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ROUTE_AGREE: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn route_check() -> bool {
    ROUTE_CHECK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Check hook, not a setting: while on, every sampled-gate routing decision
/// is compared with the whole gate's on the same input. Turning it on
/// clears the tally.
#[doc(hidden)]
pub fn set_route_check(on: bool) {
    for c in &ROUTE_AGREE {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    ROUTE_CHECK.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The route check's tally: (unit-row picks both made, picks the whole gate
/// made, picks the sample made).
#[doc(hidden)]
#[must_use]
pub fn route_check_tally() -> (u64, u64, u64) {
    let l = |i: usize| ROUTE_AGREE[i].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2))
}

static EXPERTS_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Check hook, not a setting: run every expert alone (no grouped executor:
/// sequence layers expert by expert even with every expert active, a dense
/// FFN's kept units one call each), so a test or a benchmark can compare
/// the experts alone with the grouped path. Off in normal use.
#[doc(hidden)]
pub fn set_experts_only(on: bool) {
    EXPERTS_ONLY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Tests that flip [`set_experts_only`] hold this, so a parallel test's
/// grouped run never sees the hook on (or its alone run off).
#[cfg(test)]
pub(crate) fn experts_only_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn experts_only() -> bool {
    EXPERTS_ONLY.load(std::sync::atomic::Ordering::Relaxed)
}


impl ExpertPool {
    /// Run sequence layer `layer` on `x` (`layout`), output `out_dim`
    /// channels. `grouped` is the layer's grouped executor: any set of its
    /// output channel ranges in ONE call over the layer's whole weights (all
    /// of them: the dense layer). The active experts (all at keep 1; by the
    /// coverage router over [`ExpertExec::seq_energy`] below that) have
    /// their channels coalesced into contiguous ranges and run in that one
    /// call; channels of skipped experts are zero, and nothing runs when no
    /// expert is kept. With carried state (recurrent experts), or under
    /// [`set_experts_only`], each active expert runs alone
    /// ([`ExpertExec::run_seq`]); experts are views run by the same grouped
    /// executor over their own channels, so the result is the same bits.
    ///
    /// # Panics
    /// An expert's output disagrees with its channel list.
    pub fn run_seq(
        &self,
        layer: usize,
        x: Tensor<3>,
        layout: SeqLayout,
        out_dim: usize,
        grouped: Option<&dyn Fn(Tensor<3>, &[std::ops::Range<usize>]) -> Tensor<3>>,
        state: &mut SeqState,
    ) -> Tensor<3> {
        let n = self.row_len(layer);
        let keep = self.keep_fraction();
        let count = |e: usize| {
            self.hits[layer][e].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        };
        let full = [0..out_dim];
        let alone = experts_only();
        if keep >= 1.0
            && !state.carries()
            && !alone
            && let Some(g) = grouped
        {
            (0..n).for_each(count);
            return g(x, &full);
        }
        let execs: Vec<std::sync::Arc<dyn ExpertExec>> = (0..n).map(|e| self.get(layer, e)).collect();
        let active: Vec<usize> = if keep >= 1.0 {
            (0..n).collect()
        } else {
            let energies: Vec<Vec<f32>> = execs.iter().map(|e| vec![e.seq_energy(&x)]).collect();
            let rows = coverage_route(&energies, &[], 1, keep);
            (0..n).filter(|&e| !rows[e].is_empty()).collect()
        };
        active.iter().for_each(|&e| count(e));
        let dim = layout.dim();
        let device = x.device();
        let src = vec![usize::MAX; out_dim];
        // Each way of running the active experts: (output block, where each
        // output channel sits in it, block width). All give the same bits
        // (experts are views run by the grouped executor).
        let per_expert = |state: &mut SeqState| {
            let mut src = vec![usize::MAX; out_dim];
            let mut parts = Vec::with_capacity(active.len());
            let mut at = 0;
            for &e in &active {
                let y = execs[e].run_seq(x.clone(), e, state);
                let chans = execs[e].out_channels();
                assert_eq!(y.dims()[dim], chans.len(), "expert {e}: output vs channel list");
                for &c in chans {
                    src[c] = at;
                    at += 1;
                }
                parts.push(y);
            }
            let y = match parts.len() {
                0 => None,
                1 => parts.pop(),
                _ => Some(Tensor::cat(parts, dim)),
            };
            (y, src, at)
        };
        let (y, src, at) = if let Some(g) = grouped.filter(|_| !state.carries() && !alone) {
            // The active experts' channels, ascending and coalesced.
            let mut chans: Vec<usize> = active.iter().flat_map(|&e| execs[e].out_channels().iter().copied()).collect();
            chans.sort_unstable();
            let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
            for &c in &chans {
                match ranges.last_mut() {
                    Some(r) if r.end == c => r.end += 1,
                    _ => ranges.push(c..c + 1),
                }
            }
            if chans.is_empty() {
                (None, src, 0)
            } else if ranges == full {
                return g(x, &full);
            } else {
                // Three ways, the fastest by measurement per layer and kept
                // quarter: one gathered call over the kept channels; the
                // whole layer once, its kept channels picked; each active
                // expert alone (many small calls can beat one gather of
                // scattered weights).
                let gather = || {
                    let mut src = vec![usize::MAX; out_dim];
                    for (i, &c) in chans.iter().enumerate() {
                        src[c] = i;
                    }
                    (Some(g(x.clone(), &ranges)), src, chans.len())
                };
                let dense = || {
                    let mut src = vec![usize::MAX; out_dim];
                    for &c in &chans {
                        src[c] = c;
                    }
                    (Some(g(x.clone(), &full)), src, out_dim)
                };
                let force = |r: (Option<Tensor<3>>, Vec<usize>, usize)| {
                    let _ = r.0.map(Tensor::into_data);
                };
                let way = self.fastest(
                    layer,
                    chans.len() * 4 / out_dim.max(1),
                    &[
                        &|| force(gather()),
                        &|| force(dense()),
                        &|| force(per_expert(&mut SeqState::new())),
                        &|| {
                            let _ = g(x.clone(), &full).into_data();
                        },
                    ],
                );
                match way {
                    0 => gather(),
                    1 => dense(),
                    2 => per_expert(state),
                    // Keep-all: partial keep never runs slower than it.
                    _ => return g(x, &full),
                }
            }
        } else {
            per_expert(state)
        };
        if y.is_some() && at == out_dim && src.iter().enumerate().all(|(c, &s)| s == c) {
            return y.expect("checked");
        }
        let Some(y) = y else {
            // Nothing kept (a silent input): zeros. A row layer keeps the
            // input's length; a conv's may differ, so the rare channel-major
            // case asks one expert for it.
            let mut shape = x.dims();
            if matches!(layout, SeqLayout::Channels) && n > 0 {
                shape = execs[0].run_seq(x.clone(), 0, &mut SeqState::new()).dims();
            }
            shape[dim] = out_dim;
            return Tensor::<3>::zeros(shape, (&device, x.dtype()));
        };
        // Scatter: one zero channel stands in for every skipped one.
        let mut shape = y.dims();
        shape[dim] = 1;
        let zero = Tensor::<3>::zeros(shape, (&device, y.dtype()));
        let idx: Vec<i64> = src
            .iter()
            .map(|&s| i64::try_from(if s == usize::MAX { at } else { s }).expect("channel fits i64"))
            .collect();
        let idx = Tensor::<1, burn::tensor::Int>::from_data(burn::tensor::TensorData::new(idx, [out_dim]), &device);
        Tensor::cat(vec![y, zero], dim).select(dim, idx)
    }
}

impl ExpertPool {
    /// For a partial layer: which of the `ways` (at most 4) is
    /// fastest, decided by measurement per layer and `bucket` (kept quarter,
    /// plus 4 for multi-row calls): each way is timed on its first calls
    /// (the probe forces its result, which is dropped), then the fastest is
    /// used and the others re-timed every [`SEQ_RETIME`] calls, so a change
    /// of machine load or input size moves the choice. No threshold, no flag.
    fn fastest(&self, layer: usize, bucket: usize, ways: &[&dyn Fn()]) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let cell = &self.seq_cost[layer][bucket.min(7)];
        let calls = cell[4].fetch_add(1, Relaxed);
        let best = |cell: &[std::sync::atomic::AtomicU64; 5]| {
            (0..ways.len()).min_by_key(|&w| cell[w].load(Relaxed)).unwrap_or(0)
        };
        let winner = best(cell);
        for (w, f) in ways.iter().enumerate() {
            let c = cell[w].load(Relaxed);
            if c == 0 || (calls % SEQ_RETIME == 0 && w != winner) {
                // Best of two: one noisy run on a shared machine must not
                // settle the choice.
                let ns = (0..2)
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f();
                        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX).max(1)
                    })
                    .min()
                    .unwrap_or(1);
                cell[w].store(ns, Relaxed);
            }
        }
        best(cell)
    }
}

/// Calls between re-timing the losing way of a partial sequence layer.
const SEQ_RETIME: u64 = 64;

impl ExpertPool {
    /// Int8 sequence layer `layer` on pre-quantised time-major input: the
    /// host vocoder path. Every expert of the layer is a set of output lane
    /// groups of the layer's int8 kernel `q` ([`ExpertExec::int8_groups`]),
    /// and the caller's [`crate::flex::conv_i8::Plan`] carries the per-chunk
    /// routing (frame gate, channel experts, magnitude masks). Normally all
    /// active experts run as one grouped kernel call; under
    /// [`set_experts_only`] each runs on its own and owns its lanes of `out`.
    /// Returns the output moments as [`crate::flex::conv_i8::QConv1d::conv_plan`].
    ///
    /// # Panics
    /// The plan's output groups are not lane groups.
    #[allow(clippy::too_many_arguments)]
    pub fn run_int8(
        &self,
        layer: usize,
        q: &crate::flex::conv_i8::QConv1d,
        xq: &[i8],
        xs: &[f32],
        t: usize,
        out: &mut [f32],
        accumulate: bool,
        plan: &crate::flex::conv_i8::Plan<'_>,
    ) -> crate::flex::conv_i8::Moments {
        use crate::flex::conv_i8::{CHUNK, LANE, Moments, Plan};
        let n = self.row_len(layer);
        let masks: Vec<u64> = (0..n).map(|e| self.get(layer, e).int8_groups()).collect();
        assert!(plan.out_groups.is_none() || plan.out_group == LANE, "int8 experts: lane-group plan");
        for (e, &m) in masks.iter().enumerate() {
            if plan.out_groups.is_none_or(|g| g.iter().any(|g| g & m != 0)) {
                self.hits[layer][e].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if masks.iter().any(|&m| m == 0) {
            return q.conv_plan(xq, xs, t, out, accumulate, plan);
        }
        let (rows, cop, co) = (q.out_len(t), q.co_padded(), q.co());
        let chunks = rows.div_ceil(CHUNK);
        // Each expert alone over its own lane groups, owning them in `out`.
        let alone = |out: &mut [f32]| {
            let base = out.to_vec();
            for &m in &masks {
                let em: Vec<u64> = (0..chunks).map(|b| plan.out_groups.map_or(m, |g| g[b] & m)).collect();
                if em.iter().all(|&g| g == 0) {
                    continue; // inactive everywhere: nothing to run
                }
                let mut tmp = if accumulate { base.clone() } else { vec![0.0f32; base.len()] };
                let pe = Plan { out_groups: Some(&em), out_group: LANE, ..*plan };
                let _ = q.conv_plan(xq, xs, t, &mut tmp, accumulate, &pe);
                for r in 0..rows {
                    for g in 0..cop.div_ceil(LANE) {
                        if m >> g & 1 == 1 {
                            let (lo, hi) = (r * cop + g * LANE, r * cop + ((g + 1) * LANE).min(cop));
                            out[lo..hi].copy_from_slice(&tmp[lo..hi]);
                        }
                    }
                }
            }
        };
        if !experts_only() {
            let Some(groups) = plan.out_groups else {
                return q.conv_plan(xq, xs, t, out, accumulate, plan);
            };
            // Partial: one grouped call over the kept lane groups, or each
            // kept expert alone (many small calls can beat one call over
            // scattered lanes), the faster by measurement.
            let lanes = cop.div_ceil(LANE).max(1);
            let kept: usize = groups.iter().map(|g| g.count_ones() as usize).sum();
            let bucket = kept * 4 / (lanes * groups.len()).max(1);
            let way = self.fastest(
                layer,
                bucket,
                &[
                    &|| {
                        let mut o = out.to_vec();
                        let _ = q.conv_plan(xq, xs, t, &mut o, accumulate, plan);
                    },
                    &|| alone(&mut out.to_vec()),
                    &|| {
                        let mut o = out.to_vec();
                        let _ = q.conv_plan(xq, xs, t, &mut o, accumulate, &Plan { out_groups: None, ..*plan });
                    },
                ],
            );
            match way {
                0 => return q.conv_plan(xq, xs, t, out, accumulate, plan),
                1 => {}
                // Keep-all: every lane group (partial keep never slower).
                _ => return q.conv_plan(xq, xs, t, out, accumulate, &Plan { out_groups: None, ..*plan }),
            }
        }
        alone(out);
        let parts = (0..chunks)
            .filter(|&b| accumulate || plan.run.is_none_or(|r| r[b]))
            .map(|b| {
                let steps = CHUNK.min(rows - b * CHUNK);
                Moments::of(&out[b * CHUNK * cop..], cop, co, steps)
            })
            .collect();
        Moments::merge(parts, co)
    }
}
