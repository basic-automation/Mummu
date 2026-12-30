//! The expert pool: what every feed-forward part runs through. A routed
//! layer's experts and a dense layer's clusters are units of its rows, each
//! wherever placement put it; [`route_logits`] says which tokens run which.
//!
//! The dense-mask mixture at the top (`SparseMoe`, every expert over every
//! token) and the one over separate experts exist for the tests: the
//! arithmetic the pool is held to.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::{DType, Device, Tensor, TensorData, activation};
#[cfg(test)]
use burn::{nn::LinearConfig, tensor::{Distribution, Int}};
#[cfg(test)]
use mummu_num::f64_from_usize;

#[cfg(test)]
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

#[cfg(test)]
/// Router + expert bank. Field names follow the HF `Olmoe` checkpoint layout
/// (`mlp.gate` is the router Linear, `mlp.experts` the bank).
#[derive(Module, Debug)]
pub struct SparseMoe {
    /// The routing projection: `hidden -> num_experts`, no bias.
    pub gate: Linear,
    pub experts: MoeExperts,
}

#[cfg(test)]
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

#[cfg(test)]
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
            "MoE: num_experts must be >= 2 (got {})",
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

#[cfg(test)]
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

/// An expert every token of a layer runs, shared beside the routed ones.
#[derive(Clone)]
pub struct AlwaysOn {
    pub weights: ExpertWeights,
    /// `[hidden]`: scales the output per token by `sigmoid(x · gate)`.
    pub gate: Option<Param<Tensor<1>>>,
}

impl From<ExpertWeights> for AlwaysOn {
    fn from(weights: ExpertWeights) -> Self {
        Self { weights, gate: None }
    }
}

impl AlwaysOn {
    /// Its output over the rows `xt [n, hidden]`.
    #[must_use]
    pub fn run(&self, xt: Tensor<2>) -> Tensor<2> {
        let y = self.weights.swiglu(xt.clone());
        let Some(gate) = &self.gate else { return y };
        let e = xt.dims()[1];
        y.mul(activation::sigmoid(xt.matmul(gate.val().reshape([e, 1]))))
    }

    /// Is all of it on `device`?
    #[must_use]
    pub fn on(&self, device: &Device) -> bool {
        self.weights.gate.val().device() == *device && self.gate.as_ref().is_none_or(|g| g.val().device() == *device)
    }

    /// Its weights through `m`.
    #[must_use]
    pub fn map<M: burn::module::ModuleMapper>(&self, m: &mut M) -> Self {
        use burn::module::Module as _;
        Self { weights: self.weights.clone().map(m), gate: self.gate.clone().map(|g| m.map_float(g)) }
    }

    pub fn visit<V: burn::module::ModuleVisitor>(&self, v: &mut V) {
        use burn::module::Module as _;
        self.weights.visit(v);
        if let Some(g) = &self.gate {
            v.visit_float(g);
        }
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
    /// On the gate branch.
    #[module(skip)]
    pub act: super::Activation,
}

impl ExpertWeights {
    /// `SwiGLU` over `x [rows, hidden]` → `[rows, hidden]`, every projection
    /// through the one linear path ([`super::linear::project`]): packed Q4
    /// GEMV/GEMM for quantized experts, a plain matmul for float ones.
    #[must_use]
    pub fn swiglu(&self, x: Tensor<2>) -> Tensor<2> {
        super::linear::swiglu_layer(x, [&self.gate, &self.up, &self.down], self.act)
    }
}

#[cfg(test)]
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

#[cfg(test)]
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
            .zip(&active)
            .map(|(p, &(e, _))| {
                self.experts[e].act.gate(up1(&p[0]), up1(&p[1])).into_data().convert::<f32>().try_to_vec::<f32>().expect("act")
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

/// How a router's logits score the experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    /// Against each other.
    Softmax,
    /// Each on its own.
    Sigmoid,
}

impl Score {
    /// As the routing kernels are told it.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// What weights the experts a router chose get.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shares {
    /// Their probabilities.
    Scores,
    /// Those, summing to one again.
    Renormalized,
    /// One each: the router only chooses, and what it chose is added plainly.
    Ones,
}

impl Shares {
    /// As the routing kernels are told it.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// How a routed mixture turns its router's logits into a choice of experts
/// and their weights.
#[derive(Debug, Clone)]
pub struct Gate {
    pub score: Score,
    /// The chosen experts' weights sum to one again.
    pub renormalize: bool,
    /// Added to the scores for the choice alone, `[e]`: the weights are the
    /// bare scores.
    pub bias: Option<burn::module::Param<Tensor<1>>>,
    /// The chosen experts' outputs are multiplied by their scores. `false`:
    /// they are plainly added, every weight one, and the scores only choose
    /// (a split layer, whose parts sum to the whole with every expert on).
    pub weighted: bool,
    /// Experts taken out of the choice, `[e]`, empty for none: a selection
    /// that emptied an expert at a level (`onboard::skip_experts`) removes
    /// it here, so the router picks the next best instead and the expert
    /// costs nothing — it is never chosen, loaded or run.
    pub off: Vec<bool>,
}

impl Gate {
    #[must_use]
    pub const fn softmax(renormalize: bool) -> Self {
        Self { score: Score::Softmax, renormalize, bias: None, weighted: true, off: Vec::new() }
    }

    /// The weights its choice gets, as the routing kernels on a device are
    /// told them: every score and bias a gate can have is one they compute.
    #[must_use]
    pub const fn shares(&self) -> Shares {
        match (self.weighted, self.renormalize) {
            (false, _) => Shares::Ones,
            (true, true) => Shares::Renormalized,
            (true, false) => Shares::Scores,
        }
    }

    /// Can the routing kernels on a device make this gate's choice: every
    /// score and bias they compute, but an expert taken out of the choice
    /// is masked on the host ([`picked`]), which they do not know.
    #[must_use]
    pub fn on_card(&self) -> bool {
        self.off.iter().all(|&o| !o)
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
    route_logits(super::linear2(gate, xt), e, top_k, norm_topk_prob)
}

/// [`softmax_route`] from the router's logits `[bt, e]`.
///
/// # Panics
/// `top_k` outside `1..=e`, or a readback failure.
#[must_use]
pub fn route_logits(logits: Tensor<2>, e: usize, top_k: usize, norm_topk_prob: bool) -> Routing {
    route_by(&Gate::softmax(norm_topk_prob), logits, e, top_k)
}

/// The top-k experts of each token by `gate` from the router's logits
/// `[bt, e]`.
///
/// # Panics
/// `top_k` outside `1..=e`, or a readback failure.
#[must_use]
pub fn route_by(gate: &Gate, logits: Tensor<2>, e: usize, top_k: usize) -> Routing {
    let [bt, _] = logits.dims();
    let (vals, idx) = picked(gate, logits, e, top_k);

    // Host routing: which tokens each expert serves, with what weight (one
    // read for both: on an accelerator each read waits for the device).
    let [idx, vals]: [burn::tensor::TensorData; 2] = burn::tensor::Transaction::default()
        .register(idx)
        .register(vals)
        .execute()
        .try_into()
        .expect("two tensors were registered");
    let idx_host = idx.convert::<i64>().try_to_vec::<i64>().expect("routing indices read back");
    let vals_host = vals.convert::<f32>().try_to_vec::<f32>().expect("routing weights read back");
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

/// The weights `[bt, k]` and the ids `[bt, k]` of the experts `gate` picks.
fn picked(gate: &Gate, logits: Tensor<2>, e: usize, top_k: usize) -> (Tensor<2>, Tensor<2, burn::tensor::Int>) {
    assert!(
        (1..=e).contains(&top_k),
        "MoE forward: top_k ({top_k}) must be in 1..=num_experts ({e})"
    );
    assert!(gate.off.is_empty() || gate.off.len() == e, "MoE forward: {} experts marked off of {e}", gate.off.len());
    let live = e - gate.off.iter().filter(|&&o| o).count();
    assert!(top_k <= live, "MoE forward: top_k ({top_k}) over the {live} experts still on");

    let logits = logits.cast(DType::F32);
    // An expert that is off is masked before scoring and again before the
    // choice, so neither its score nor a choice bias can bring it back:
    // the router picks the next best instead, and the weights are the
    // scores of a choice it was never in.
    let mask = gate.off.iter().any(|&o| o).then(|| {
        let m: Vec<f32> = gate.off.iter().map(|&o| if o { f32::NEG_INFINITY } else { 0.0 }).collect();
        Tensor::<2>::from_data(TensorData::new(m, [1, e]), &logits.device())
    });
    let logits = match &mask {
        Some(m) => logits.add(m.clone()),
        None => logits,
    };
    let probs = match gate.score {
        Score::Softmax => activation::softmax(logits, 1),
        Score::Sigmoid => activation::sigmoid(logits),
    };
    let (vals, idx) = match &gate.bias {
        None => probs.topk_with_indices(top_k, 1), // both [bt, k]
        Some(b) => {
            let b = b.val().to_device(&probs.device()).cast(DType::F32).reshape([1, e]);
            let choice = probs.clone().add(b);
            let choice = match &mask {
                Some(m) => choice.add(m.clone()),
                None => choice,
            };
            let (_, idx) = choice.topk_with_indices(top_k, 1);
            (probs.gather(1, idx.clone()), idx)
        }
    };
    let vals = if !gate.weighted {
        vals.ones_like()
    } else if gate.renormalize {
        vals.clone().div(vals.sum_dim(1))
    } else {
        vals
    };
    (vals, idx)
}

/// The choice of `gate` for the rows `xt` as a tensor on their device, for
/// layers that run it without choosing themselves ([`Choice::Made`]):
/// `[rows, 2k]` f32, the weights, then the ids.
#[must_use]
pub fn route_rows(router: &Linear, gate: &Gate, xt: Tensor<2>, e: usize, top_k: usize) -> Tensor<2> {
    let device = xt.device();
    let logits = super::linear2(router, xt);
    if gate.on_card() && super::kquant::supported(&device) && !crate::backend::is_flex(&device) && !super::refarith::enabled() {
        super::kquant_gpu::moe_route(logits, top_k, gate.shares(), gate.score, gate.bias.as_ref().map(Param::val))
    } else {
        let (vals, idx) = picked(gate, logits, e, top_k);
        Tensor::cat(vec![vals, idx.float().cast(DType::F32)], 1)
    }
}

/// Which experts the rows of one call run.
#[derive(Clone, Debug)]
pub enum Choice<'a> {
    /// The best `k` by this router, scored as `score` says with `bias`
    /// added for the choice alone, weighed as `shares` says.
    Router { router: &'a Linear, k: usize, shares: Shares, score: Score, bias: Option<Tensor<1>> },
    /// Chosen already, for these very rows, by the layer this one follows:
    /// `[rows, 2k]`, the weights, then the ids ([`route_rows`]).
    Made(&'a Tensor<2>),
}

impl Choice<'_> {
    /// Experts a row.
    #[must_use]
    pub fn k(&self) -> usize {
        match self {
            Self::Router { k, .. } => *k,
            Self::Made(route) => route.dims()[1] / 2,
        }
    }

    /// For the rows `xt` on their card, `[rows, 2k]`.
    pub(crate) fn on_card(&self, xt: &Tensor<2>) -> Tensor<2> {
        match self {
            Self::Router { router, k, shares, score, bias } => super::kquant_gpu::moe_route(super::linear2(router, xt.clone()), *k, *shares, *score, bias.clone()),
            Self::Made(route) => {
                assert_eq!(route.dims()[0], xt.dims()[0], "a choice is of the rows it was made for");
                (*route).clone()
            }
        }
    }

    /// Read back, over a layer of `n` experts.
    #[must_use]
    pub fn read(&self, xt: &Tensor<2>, n: usize) -> Routing {
        match self {
            Self::Router { router, k, shares, score, bias } => {
                let gate = Gate { score: *score, renormalize: *shares == Shares::Renormalized, bias: bias.clone().map(Param::from_tensor), weighted: *shares != Shares::Ones, off: Vec::new() };
                route_by(&gate, super::linear2(router, xt.clone()), n, *k)
            },
            Self::Made(route) => {
                assert_eq!(route.dims()[0], xt.dims()[0], "a choice is of the rows it was made for");
                Routing::of((*route).clone(), n)
            }
        }
    }
}

/// One batch's routing decision, host-side: for every expert, the token
/// rows (into the flattened `[b·t, h]` input) it serves and their weights.
#[derive(Debug, Clone)]
pub struct Routing {
    pub tokens: usize,
    pub per_expert: Vec<(Vec<i32>, Vec<f32>)>,
}

impl Routing {
    /// `route` ([`route_rows`]) over a layer of `n` experts, read back.
    ///
    /// # Panics
    /// A readback failure, or a choice that names no expert: what the router
    /// read was no number. A prompt that does runs again
    /// ([`crate::onboard::place`]).
    #[must_use]
    pub fn of(route: Tensor<2>, n: usize) -> Self {
        let [tokens, wide] = route.dims();
        let v = route.into_data().convert::<f32>().try_into_vec::<f32>().expect("the route reads back");
        let k = wide / 2;
        // An id is exact in f32.
        #[allow(clippy::cast_precision_loss)]
        let named = v.chunks_exact(wide).all(|row| row[..k].iter().all(|w| w.is_finite()) && row[k..].iter().all(|id| (0.0..n as f32).contains(id)));
        assert!(named, "a choice of experts that names none of the {n}");
        Self::from_rows(&v, tokens, k, n)
    }

    /// `route` as numbers: a row each of `k` weights and `k` ids.
    fn from_rows(route: &[f32], tokens: usize, k: usize, n: usize) -> Self {
        let mut per_expert = vec![(Vec::new(), Vec::new()); n];
        for (t, row) in route.chunks_exact(2 * k).enumerate() {
            for (&w, &id) in row[..k].iter().zip(&row[k..]) {
                // An id is exact in f32; a NaN row's is out of range and the
                // caller's logits say so.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                if let Some((rows, ws)) = per_expert.get_mut(id as usize) {
                    rows.push(i32::try_from(t).expect("token row fits i32"));
                    ws.push(w);
                }
            }
        }
        Self { tokens, per_expert }
    }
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
    /// The parameters it owns (a view owns none): what a native site is
    /// registered under, so its model can take it along when it leaves.
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        Vec::new()
    }
    /// Rebuild this expert with its matrix parameters mapped by `f` (used when
    /// materializing plain always-on experts from a `.mummu` pack).
    fn map_params(
        &self,
        _f: &mut dyn FnMut(burn::module::Param<Tensor<2>>) -> burn::module::Param<Tensor<2>>,
        _device: &Device,
    ) -> Option<std::sync::Arc<dyn ExpertExec>> {
        None
    }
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

    /// Bytes [`Self::copy_to`] (or a row bank, [`super::residency`]) takes
    /// on an accelerator.
    fn device_bytes(&self) -> u64 {
        self.resident_bytes()
    }

    /// A copy of this expert on `device`: same weights, same arithmetic,
    /// what a row bank holds of an expert without native device kernels.
    /// `None`: this kind cannot be copied there.
    fn copy_to(&self, _device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        None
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

    /// The activation of its gate, for whoever runs its weights beside
    /// others' in one kernel. `None`: it has no gate, or only runs itself.
    fn act(&self) -> Option<super::Activation> {
        None
    }

    /// The native k-quant sites of `[gate, up, down]` when this expert's
    /// weights are file blocks: what a row bank uploads and stacks.
    fn kquant_sites(&self) -> Option<[std::sync::Arc<super::kquant::Site>; 3]> {
        None
    }

    /// The bank on a card it is run from, where its experts lie end to end.
    fn bank(&self) -> Option<&std::sync::Arc<super::packed_gpu::PackedBank>> {
        None
    }

    /// The layer's experts end to end, when this is one of those, and which:
    /// neighbours of one row run together ([`super::packed`]).
    fn packed(&self) -> Option<(&std::sync::Arc<super::packed::PackedRow>, usize)> {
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

    /// Read this expert's weights in ahead of use where they live on
    /// disk as a mapped file's pages (the third tier's read-ahead:
    /// [`super::kquant::Blocks::prefetch`]). Bytes advised; the default
    /// expert is already resident and advises nothing.
    fn prefetch(&self) -> u64 {
        0
    }

    /// Int8 form: the output lane groups (bit `g` = channels
    /// `g·LANE..(g+1)·LANE`) this expert owns in its layer's int8 kernel
    /// ([`ExpertPool::run_int8`]). 0: not an int8 expert.
    fn int8_groups(&self) -> u64 {
        0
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
    /// Its native sites (shared by a bank's members), freed with it.
    pub sites: std::sync::Arc<super::kquant::SiteGuard>,
}

impl DeviceExpert {
    /// `weights` resident on `device` at `tier`, holding `bytes`.
    #[must_use]
    pub fn new(weights: ExpertWeights, device: Device, tier: crate::tier::Tier, bytes: u64) -> Self {
        Self { weights, device, tier, bytes, sites: std::sync::Arc::default() }
    }
}

impl ExpertWeights {
    /// Bytes these weights take on an accelerator: a native k-quant site
    /// its blocks, a quantized tensor f32 (what [`Self::copied_to`] makes
    /// of it); `None`: the tensors' own storage.
    #[must_use]
    pub fn device_bytes(&self) -> Option<u64> {
        let ws = [&self.gate, &self.up, &self.down];
        if let Some(b) = ws.iter().map(|p| super::kquant::site(&p.id).map(|s| s.device_bytes())).sum::<Option<u64>>() {
            return Some(b);
        }
        ws.iter().any(|p| super::kquant::site(&p.id).is_some() || matches!(p.val().dtype(), DType::QFloat(_))).then(|| {
            ws.iter().map(|p| p.val().dims().iter().product::<usize>() as u64 * 4).sum()
        })
    }

    /// These weights moved onto `device` (handles, no re-rounding).
    #[must_use]
    pub fn copied_to(&self, device: &Device) -> Self {
        let mv = |p: &Param<Tensor<2>>| burn::module::Param::from_tensor(move_weight(super::kquant::value(p), device));
        Self { gate: mv(&self.gate), up: mv(&self.up), down: mv(&self.down), act: self.act }
    }
}

/// `w` on `device`, the same values. A quantized (`QFloat`) tensor is
/// dequantized before it moves: `to_device` of host Q8 storage onto CUDA
/// (and rebuilding it there from its packed `TensorData`) computed garbage
/// (an OLMoE expert returned ~1e-29 there, and every logit was NaN). The f32 values are exactly the host's dequantized ones, so
/// the copy computes what the host computes (max diff ~1e-9).
pub(crate) fn move_weight(w: Tensor<2>, device: &Device) -> Tensor<2> {
    if w.device() == *device {
        return w;
    }
    let w = match w.dtype() {
        DType::QFloat(_) => crate::backend::move_to(w.dequantize(), device),
        _ => crate::backend::move_to(w, device),
    };
    // A card that computes in f16 multiplies f16 rows: by an f32 weight they
    // gave no numbers at all.
    match (w.dtype(), crate::backend::float_dtype(device)) {
        (DType::F32, DType::F16) => w.cast(DType::F16),
        _ => w,
    }
}

impl ExpertExec for DeviceExpert
where
    ExpertWeights: Send + Sync,
    Device: Send + Sync,
{
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        vec![self.weights.gate.id, self.weights.up.id, self.weights.down.id]
    }
    fn map_params(
        &self,
        f: &mut dyn FnMut(burn::module::Param<Tensor<2>>) -> burn::module::Param<Tensor<2>>,
        device: &Device,
    ) -> Option<std::sync::Arc<dyn ExpertExec>> {
        let weights = ExpertWeights {
            gate: f(self.weights.gate.clone()),
            up: f(self.weights.up.clone()),
            down: f(self.weights.down.clone()),
            act: self.weights.act,
        };
        let bytes = self.resident_bytes();
        Some(std::sync::Arc::new(DeviceExpert::new(weights, device.clone(), self.tier, bytes)))
    }

    fn tier(&self) -> crate::tier::Tier {
        // Shown precision is read live, not frozen at construction: a
        // native expert's placeholder tensor is F32 whatever its blocks
        // are (roadmap M-590), the weights-precision knob can move its
        // site between native, f32 and Q8, and a device copy holds the
        // materialized float its tier was not made for. The gate names
        // the expert's precision, as at construction ([`super::kquant::precision_of`]).
        crate::tier::Tier { device: self.tier.device, precision: super::kquant::precision_of(&self.weights.gate) }
    }

    fn device_bytes(&self) -> u64 {
        self.weights.device_bytes().unwrap_or(self.bytes)
    }

    fn copy_to(&self, device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        Some(std::sync::Arc::new(Self::new(self.weights.copied_to(device), device.clone(), self.tier, self.device_bytes())))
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
        self.weights.swiglu(xt)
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

    fn act(&self) -> Option<super::Activation> {
        Some(self.weights.act)
    }

    fn kquant_sites(&self) -> Option<[std::sync::Arc<super::kquant::Site>; 3]> {
        let s = |p: &Param<Tensor<2>>| super::kquant::site(&p.id);
        Some([s(&self.weights.gate)?, s(&self.weights.up)?, s(&self.weights.down)?])
    }
}

/// An expert without a gate: `act(x·up + up_bias)·down`, its units a slice
/// of a layer whose feed-forward part was split as it is, with no gate
/// (Whisper's, ALBERT's). The layer's down bias belongs to its output, not to
/// an expert ([`ExpertPool::set_bias`]).
///
/// Plain tensor products on its device, in that device's float type: no
/// kernel that runs several experts at once takes it ([`ExpertExec::act`]
/// is `None`), so the pool runs it by itself.
pub struct PlainExpert {
    /// `[hidden, width]`.
    pub up: Param<Tensor<2>>,
    /// `[width]`.
    pub up_bias: Option<Tensor<1>>,
    /// `[width, hidden]`.
    pub down: Param<Tensor<2>>,
    pub act: super::Activation,
    pub device: Device,
    pub tier: crate::tier::Tier,
}

impl PlainExpert {
    /// From GGUF-order values on `device`: `up` `width` rows of `hidden`,
    /// `down` `hidden` rows of `width` (each row an output's).
    ///
    /// # Panics
    /// Values that do not make those shapes.
    #[must_use]
    pub fn from_rows(up: &[f32], up_bias: Option<&[f32]>, down: &[f32], [hidden, width]: [usize; 2], act: super::Activation, device: &Device, tier: crate::tier::Tier) -> Self {
        assert_eq!(up.len(), hidden * width, "up is width rows of hidden");
        assert_eq!(down.len(), hidden * width, "down is hidden rows of width");
        assert!(up_bias.is_none_or(|b| b.len() == width), "a bias a unit");
        // Rows of outputs, `[out, in]`, turned to `[in, out]`.
        let t = |v: &[f32], [out, inp]: [usize; 2]| -> Tensor<2> { crate::import::device_tensor(v.to_vec(), [out, inp], device).transpose() };
        Self {
            up: Param::from_tensor(t(up, [width, hidden])),
            up_bias: up_bias.map(|b| crate::import::device_tensor(b.to_vec(), [width], device)),
            down: Param::from_tensor(t(down, [hidden, width])),
            act,
            device: device.clone(),
            tier,
        }
    }

    /// Units it has.
    #[must_use]
    pub fn width(&self) -> usize {
        self.up.val().dims()[1]
    }

    /// Over `x [rows, hidden]` already on its device.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let up = self.up.val();
        let mut h = x.cast(up.dtype()).matmul(up);
        if let Some(b) = &self.up_bias {
            let w = b.dims()[0];
            h = h.add(b.clone().reshape([1, w]));
        }
        self.act.apply(h).matmul(self.down.val())
    }
}

impl ExpertExec for PlainExpert {
    fn param_ids(&self) -> Vec<burn::module::ParamId> {
        vec![self.up.id, self.down.id]
    }

    fn tier(&self) -> crate::tier::Tier {
        // Live, like `DeviceExpert`'s: the up tensor's own precision
        // (half on a card), not the tier it was handed (roadmap M-590).
        crate::tier::Tier { device: self.tier.device, precision: super::kquant::precision_of(&self.up) }
    }

    fn resident_bytes(&self) -> u64 {
        let n = |d: &[usize]| d.iter().product::<usize>() as u64;
        let width = super::static_kv::dtype_width(self.up.val().dtype()) as u64;
        width * (n(&self.up.val().dims()) + n(&self.down.val().dims()) + self.up_bias.as_ref().map_or(0, |b| n(&b.dims())))
    }

    fn run(&self, x: &[f32], rows: usize, hidden: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * hidden);
        let xt = crate::import::device_tensor(x.to_vec(), [rows, hidden], &self.device);
        self.forward(xt).into_data().convert::<f32>().try_to_vec::<f32>().expect("expert output read back")
    }

    fn run_tensor(&self, x: Tensor<2>) -> Tensor<2> {
        let caller = x.device();
        let dtype = x.dtype();
        crate::backend::move_to(self.run_tensor_resident(x), &caller).cast(dtype)
    }

    fn run_tensor_resident(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(crate::backend::move_to(x, &self.device))
    }

    fn copy_to(&self, device: &Device) -> Option<std::sync::Arc<dyn ExpertExec>> {
        let dtype = crate::backend::float_dtype(device);
        let mv = |p: &Param<Tensor<2>>| Param::from_tensor(crate::backend::move_to(p.val(), device).cast(dtype));
        Some(std::sync::Arc::new(Self {
            up: mv(&self.up),
            up_bias: self.up_bias.clone().map(|b| crate::backend::move_to(b, device).cast(dtype)),
            down: mv(&self.down),
            act: self.act,
            device: device.clone(),
            tier: self.tier,
        }))
    }

    fn on_host(&self) -> bool {
        crate::backend::is_flex(&self.device)
    }

    fn resident_on(&self, device: &Device) -> bool {
        self.device == *device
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

/// An expert every token of a layer runs, of either kind a file holds:
/// gated ([`AlwaysOn`], scaled by its own sigmoid where it has one) or
/// plain (an executor added as it stands). One pool row holds both.
#[derive(Clone)]
enum Shared {
    Gated(AlwaysOn),
    Plain(std::sync::Arc<dyn ExpertExec>),
}

/// The tiered expert bank of one model: `[layer][expert]` executors,
/// hot-swappable, with routing hit counters. Shared (`Arc`) between the
/// model that runs it and the planner that re-tiers it.
pub struct ExpertPool {
    /// Per layer, its experts; a row is replaced whole when a sequence
    /// layer is rebuilt at another expert count ([`Self::replace_row`]).
    slots: Vec<std::sync::RwLock<Vec<std::sync::RwLock<std::sync::Arc<dyn ExpertExec>>>>>,
    /// Per row, the copies of its experts on a device ([`super::residency`]).
    pub(super) banks: Vec<std::sync::RwLock<Option<std::sync::Arc<super::residency::RowBank>>>>,
    pub(super) hits: Vec<std::sync::RwLock<Vec<std::sync::atomic::AtomicU64>>>,
    /// Per row, the tokens `hits` was counted over.
    pub(super) counted: Vec<std::sync::atomic::AtomicU64>,
    /// Per layer, the experts every token runs beside the routed ones, of
    /// either kind in the one list ([`Shared`]).
    always: Vec<std::sync::RwLock<Vec<Shared>>>,
    /// Per layer, what is added to its output whichever experts ran
    /// (`[hidden]`): the down bias of a feed-forward part split without a
    /// gate, which belongs to no expert ([`PlainExpert`]).
    biases: Vec<std::sync::RwLock<Option<Tensor<1>>>>,
    /// The launches the race of the recorded step picked ([`Self::set_framed`]).
    apart: std::sync::atomic::AtomicBool,
    /// A sequence layer's keep-fraction (f32 bits, [`Self::run_seq`]): the
    /// share of the energy its active experts cover. `1.0`: every one runs.
    keep: std::sync::atomic::AtomicU32,
    /// Cap on a routed MoE's top-k (0 = the model's own k).
    k_cap: std::sync::atomic::AtomicUsize,
    /// Per layer and kept-fraction quarter: measured ns of a partial
    /// sequence layer gathered / whole-then-picked, and calls so far.
    seq_cost: Vec<[[std::sync::atomic::AtomicU64; 5]; 8]>,
    /// The device-routed race ([`Self::run_routed_device`]).
    grouped: GroupedRace,
    /// See [`Self::set_lend`].
    lend: std::sync::atomic::AtomicUsize,
    /// Which way a prompt's experts that are not on its card go
    /// ([`Self::lend_by_clock`]).
    lending: std::sync::Mutex<LendRace>,
    /// Was what earlier processes learned read?
    lending_read: std::sync::atomic::AtomicBool,
    /// See [`Self::keep_for_prompts`].
    pub(super) kept: std::sync::atomic::AtomicU64,
    /// See [`Self::moves`].
    pub(super) moves: std::sync::atomic::AtomicU64,
    /// Per row, the rows its experts got from prompts routed on a card, there,
    /// and those prompts' tokens: not yet in `hits` and `counted`.
    pub(super) card_uses: std::sync::Mutex<std::collections::BTreeMap<usize, (Tensor<1, burn::tensor::Int>, u64)>>,
    /// Disk-tier read-ahead ([`Self::prefetch_ahead`]): experts advised
    /// and bytes advised, over the pool's life.
    prefetched: [std::sync::atomic::AtomicU64; 2],
    /// Decode pieces queued against this pool's banks, while the host is
    /// still queueing the step ([`super::residency::QueuedPieces`]).
    pub(super) queued: super::residency::QueuedPieces,
}

/// The device-routed path's race against the per-expert path: 0 racing,
/// 1 device-routed, 2 per-expert. A pool races over its first calls, unless
/// auto saved a pick for it ([`crate::auto::moe_route_knob`]).
#[derive(Default)]
struct GroupedRace {
    /// What the pool's own race said.
    raced: std::sync::atomic::AtomicU8,
    /// Auto's pick, which goes before it; 0: none.
    picked: std::sync::atomic::AtomicU8,
    /// (per-expert ns, device-routed ns, relative L2 difference) per raced call.
    samples: std::sync::Mutex<Vec<(u64, u64, f32)>>,
}

impl GroupedRace {
    fn verdict(&self) -> u8 {
        use std::sync::atomic::Ordering::Relaxed;
        match self.picked.load(Relaxed) {
            0 => self.raced.load(Relaxed),
            v => v,
        }
    }
}

/// Calls the device-routed race samples before it decides.
const GROUPED_RACE_CALLS: usize = 48;

/// One layer's disk-tier read-ahead budget: enough for a routed set of
/// experts at keep-quantized sizes, small enough that a wrong guess
/// cannot evict a working set worth more than it stages.
const PREFETCH_BUDGET_BYTES: u64 = 256 << 20;
/// And at most this many experts a layer, hottest first.
const PREFETCH_EXPERTS: usize = 8;

/// A layer's learned hot set for read-ahead: experts with routing hits,
/// hottest first (ties by expert), skipping device-resident ones, until
/// `budget` bytes or `most` experts. An expert larger than the whole
/// budget is still taken when it is the hottest — staging part of the
/// likeliest expert beats staging none of it — and then nothing else.
fn hot_set(hits: &[u64], sizes: &[u64], resident: &[bool], budget: u64, most: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..hits.len()).filter(|&e| hits[e] > 0 && !resident.get(e).copied().unwrap_or(false)).collect();
    order.sort_by(|&a, &b| hits[b].cmp(&hits[a]).then(a.cmp(&b)));
    let mut out = Vec::new();
    let mut spent = 0u64;
    for e in order {
        if out.len() >= most || (!out.is_empty() && spent + sizes[e] > budget) {
            continue;
        }
        spent += sizes[e];
        out.push(e);
        if spent >= budget {
            break;
        }
    }
    out
}

impl ExpertPool {
    /// Build from `[layer][expert]` executors (every layer the same width).
    #[must_use]
    pub fn new(slots: Vec<Vec<std::sync::Arc<dyn ExpertExec>>>) -> Self {
        let counters = || -> Vec<std::sync::RwLock<Vec<std::sync::atomic::AtomicU64>>> {
            slots
                .iter()
                .map(|l| {
                    std::sync::RwLock::new(
                        (0..l.len())
                            .map(|_| std::sync::atomic::AtomicU64::new(0))
                            .collect(),
                    )
                })
                .collect()
        };
        let hits = counters();
        let always = (0..slots.len()).map(|_| std::sync::RwLock::default()).collect();
        Self {
            counted: (0..slots.len()).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            always,
            biases: (0..slots.len()).map(|_| std::sync::RwLock::default()).collect(),
            apart: std::sync::atomic::AtomicBool::new(false),
            keep: std::sync::atomic::AtomicU32::new(1.0f32.to_bits()),
            k_cap: std::sync::atomic::AtomicUsize::new(0),
            seq_cost: (0..slots.len()).map(|_| std::array::from_fn(|_| std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)))).collect(),
            banks: (0..slots.len()).map(|_| std::sync::RwLock::new(None)).collect(),
            grouped: GroupedRace::default(),
            lend: std::sync::atomic::AtomicUsize::new(0),
            lending: std::sync::Mutex::default(),
            lending_read: std::sync::atomic::AtomicBool::new(false),
            kept: std::sync::atomic::AtomicU64::new(0),
            card_uses: std::sync::Mutex::default(),
            prefetched: Default::default(),
            queued: Default::default(),
            moves: std::sync::atomic::AtomicU64::new(0),
            slots: slots
                .into_iter()
                .map(|l| std::sync::RwLock::new(l.into_iter().map(std::sync::RwLock::new).collect()))
                .collect(),
            hits,
        }
    }

    /// The gated experts every token of `layer` runs.
    #[must_use]
    pub fn always(&self, layer: usize) -> Vec<AlwaysOn> {
        self.always[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().filter_map(|x| if let Shared::Gated(a) = x { Some(a.clone()) } else { None }).collect()
    }

    /// Has `layer` a gated expert every token runs?
    #[must_use]
    pub fn has_always(&self, layer: usize) -> bool {
        self.always[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|x| matches!(x, Shared::Gated(_)))
    }

    /// Every token of `layer` runs `experts` beside those it is routed to,
    /// in place of the gated ones it had; its plain ones stand.
    pub fn set_always(&self, layer: usize, experts: Vec<AlwaysOn>) {
        let mut held = self.always[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner);
        held.retain(|x| matches!(x, Shared::Plain(_)));
        held.extend(experts.into_iter().map(Shared::Gated));
    }

    /// Every output row of `layer` gets `bias` added, whichever experts ran.
    pub fn set_bias(&self, layer: usize, bias: Option<Tensor<1>>) {
        *self.biases[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner) = bias;
    }

    /// What [`Self::set_bias`] gave `layer`.
    #[must_use]
    pub fn bias(&self, layer: usize) -> Option<Tensor<1>> {
        self.biases[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Every token of `layer` runs `experts`, which have no gate, beside the
    /// routed ones: their outputs are added plainly, with no router weight,
    /// in place of the plain ones it had; its gated ones stand.
    pub fn set_plain_always(&self, layer: usize, experts: Vec<std::sync::Arc<dyn ExpertExec>>) {
        let mut held = self.always[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner);
        held.retain(|x| matches!(x, Shared::Gated(_)));
        held.extend(experts.into_iter().map(Shared::Plain));
    }

    /// What [`Self::set_plain_always`] gave `layer`.
    #[must_use]
    pub fn plain_always(&self, layer: usize) -> Vec<std::sync::Arc<dyn ExpertExec>> {
        self.always[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().filter_map(|x| if let Shared::Plain(a) = x { Some(std::sync::Arc::clone(a)) } else { None }).collect()
    }

    /// `sum [rows, hidden]` with what `layer` adds whichever experts ran:
    /// its bias and its experts without a gate that every row of `xt` runs,
    /// on `sum`'s device and in its float type.
    #[must_use]
    pub fn with_plain(&self, layer: usize, xt: &Tensor<2>, sum: Tensor<2>) -> Tensor<2> {
        let (device, dtype) = (sum.device(), sum.dtype());
        let mut sum = self.with_bias(layer, sum);
        for x in self.plain_always(layer) {
            sum = sum.add(crate::backend::move_to(x.run_tensor(xt.clone()), &device).cast(dtype));
        }
        sum
    }

    /// `sum [rows, hidden]` with `layer`'s bias, where it has one.
    pub(crate) fn with_bias(&self, layer: usize, sum: Tensor<2>) -> Tensor<2> {
        let Some(b) = self.bias(layer) else { return sum };
        let (w, device, dtype) = (b.dims()[0], sum.device(), sum.dtype());
        sum.add(crate::backend::move_to(b, &device).cast(dtype).reshape([1, w]))
    }

    /// The sum of `layer`'s always-on experts over `xt` (`None`: it has
    /// none).
    #[must_use]
    pub(crate) fn run_always(&self, layer: usize, xt: &Tensor<2>) -> Option<Tensor<2>> {
        let _s = crate::prof::scope("moe.always");
        self.always(layer).iter().map(|a| a.run(xt.clone())).reduce(Tensor::add)
    }

    /// A decode step's experts on a card in framed launches, the work of
    /// their neighbours in them ([`super::framed_gpu`]), or in separate ones:
    /// the same sums. A step recorded with the other does not hold after it.
    pub fn set_framed(&self, on: bool) {
        if self.apart.swap(!on, std::sync::atomic::Ordering::Relaxed) == on {
            self.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// See [`Self::set_framed`]; framed until auto says otherwise.
    #[must_use]
    pub fn framed(&self) -> bool {
        !self.apart.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub fn experts_per_layer(&self) -> usize {
        self.slots.first().map_or(0, |r| r.read().unwrap_or_else(std::sync::PoisonError::into_inner).len())
    }

    /// Flat index of `(layer, expert)` — the tier planner's expert order.
    #[must_use]
    pub fn flat(&self, layer: usize, expert: usize) -> usize {
        layer * self.experts_per_layer() + expert
    }

    /// The executor serving `(layer, expert)`: its copy on a device when
    /// the row holds one ([`super::residency`]), else its home executor.
    pub fn get(&self, layer: usize, expert: usize) -> std::sync::Arc<dyn ExpertExec> {
        self.bank(layer).and_then(|b| b.get(expert)).unwrap_or_else(|| self.home(layer, expert))
    }

    /// Replace one expert's home executor (the hot-swap). The old one is
    /// returned so the caller controls when its device memory is freed. The
    /// row's device copies are of the old one and dropped with it.
    pub fn swap(
        &self,
        layer: usize,
        expert: usize,
        next: std::sync::Arc<dyn ExpertExec>,
    ) -> std::sync::Arc<dyn ExpertExec> {
        self.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        *self.banks[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let row = self.slots[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut slot = row[expert]
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::replace(&mut *slot, next)
    }

    /// The unit's home executor (ignoring any device copy).
    #[must_use]
    pub fn home(&self, layer: usize, expert: usize) -> std::sync::Arc<dyn ExpertExec> {
        self.slots[layer]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[expert]
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Experts in `layer` (rows may differ in length).
    #[must_use]
    pub fn row_len(&self, layer: usize) -> usize {
        self.slots.get(layer).map_or(0, |r| r.read().unwrap_or_else(std::sync::PoisonError::into_inner).len())
    }

    /// Replace `layer`'s experts whole, at whatever count `experts` has:
    /// a sequence layer rebuilt in another form (its int8 lane groups for
    /// its float channels, or back) keeps its row in the model's one pool
    /// instead of leaving it for a pool of its own. The old experts are
    /// returned so the caller controls when their device memory is freed;
    /// the row's device copies and hit counters go with them.
    pub fn replace_row(
        &self,
        layer: usize,
        experts: Vec<std::sync::Arc<dyn ExpertExec>>,
    ) -> Vec<std::sync::Arc<dyn ExpertExec>> {
        self.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        *self.banks[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.hits[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner) =
            (0..experts.len()).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
        let row = std::mem::replace(
            &mut *self.slots[layer].write().unwrap_or_else(std::sync::PoisonError::into_inner),
            experts.into_iter().map(std::sync::RwLock::new).collect(),
        );
        row.into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner))
            .collect()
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

impl ExpertPool {
    /// Route on the device where a layer's experts are all there (`true`),
    /// or on the host (auto's pick; goes before the pool's own race).
    pub fn set_device_routed(&self, on: bool) {
        self.settle_route(&self.grouped.picked, if on { 1 } else { 2 });
    }

    /// Route where the pool's own race says, or is about to.
    pub fn race_device_routed(&self) {
        self.settle_route(&self.grouped.picked, 0);
    }

    /// A step recorded while rows routed on the host is cut at each of them,
    /// and one recorded while they did on the device reads no route back:
    /// neither holds once that changes ([`Self::moves`]).
    fn settle_route(&self, which: &std::sync::atomic::AtomicU8, to: u8) {
        let before = self.grouped.verdict();
        which.store(to, std::sync::atomic::Ordering::Relaxed);
        if (before == 1) != (self.grouped.verdict() == 1) {
            self.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    /// Is it still open whether a decode step routes on the device?
    #[must_use]
    pub fn route_undecided(&self) -> bool {
        self.grouped.verdict() == 0
    }

    /// Where the rows route now: 0 still racing, 1 on the device, 2 on the
    /// host.
    #[must_use]
    pub fn route_verdict(&self) -> u8 {
        self.grouped.verdict()
    }

    /// One token through a row whose experts are not all on `xt`'s
    /// accelerator: routed there by the one fused kernel, the route and `xt`
    /// read back together, so the layer waits for the device once.
    ///
    /// `None`: not one token, or no accelerator that has the kernel.
    #[must_use]
    pub fn run_routed_split(&self, layer: usize, choice: Choice<'_>, xt: &Tensor<2>) -> Option<Tensor<2>> {
        if xt.dims()[0] != 1 || !super::kquant::supported(&xt.device()) || crate::backend::is_flex(&xt.device()) || super::refarith::enabled() || experts_only() {
            return None;
        }
        let read = {
            let _s = crate::prof::scope("moe.route");
            burn::tensor::Transaction::default().register(choice.on_card(xt)).register(xt.clone()).execute()
        };
        let mut read = read.into_iter().map(|d| d.convert::<f32>().try_into_vec::<f32>().expect("the route and its input read back"));
        let (route, x) = (read.next()?, read.next()?);
        let routing = Routing::from_rows(&route, 1, choice.k(), self.row_len(layer));
        Some(self.run_layer_read(layer, xt.clone(), &routing, Some(x)))
    }

    /// The experts of one token's `route` (`k` weights, then `k` ids) whose
    /// home is not covered by the row's bank, run at home over `x`: their
    /// weighted sum, `None` when there are none. Counts the token's use of
    /// the row.
    #[must_use]
    pub fn run_away(&self, layer: usize, x: &[f32], route: &[f32]) -> Option<Vec<f32>> {
        use std::sync::atomic::Ordering;
        let k = route.len() / 2;
        let bank = self.bank(layer);
        // Ascending ids: the order every path sums in.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut picked: Vec<(usize, (Vec<i32>, Vec<f32>))> = route[k..].iter().zip(&route[..k]).map(|(&id, &w)| (id as usize, (vec![0], vec![w]))).filter(|(e, _)| *e < self.row_len(layer)).collect();
        picked.sort_unstable_by_key(|p| p.0);
        for (e, _) in &picked {
            self.hits_add(layer, *e, 1);
        }
        self.counted[layer].fetch_add(1, Ordering::Relaxed);
        let away: Vec<super::residency::Routed<'_>> = picked.iter().filter(|(e, _)| bank.as_ref().is_none_or(|b| b.slot(*e).is_none())).map(|(e, r)| (*e, r)).collect();
        if away.is_empty() {
            return None;
        }
        let homes: Vec<std::sync::Arc<dyn ExpertExec>> = away.iter().map(|(e, _)| self.home(layer, *e)).collect();
        let _s = crate::prof::scope("moe.home");
        Some(Self::run_homes(x, [1, x.len()], &away, &homes, &crate::backend::cpu_device()))
    }

    /// Counts every change of what a row holds on a device, of how many of its
    /// experts run, and of where the rows wholly there route: a recording made before one reads weights that
    /// may be gone, or is cut where it need not be.
    #[must_use]
    pub fn moves(&self) -> u64 {
        self.moves.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Does a decode step of `layer` run without the host: every expert in
    /// one bank on `device` that takes a device-made route
    /// ([`super::residency::RowBank::launches`]), and the device-made route chosen? Then
    /// the step can be recorded.
    #[must_use]
    pub fn routes_on_device(&self, layer: usize, device: &Device) -> bool {
        self.grouped.verdict() == 1
            && self.bank(layer).is_some_and(|b| b.whole() && b.device() == device && b.launches())
    }

    /// Has [`Self::run_routed_framed`] kernels for how `layer`'s experts lie
    /// on their device?
    #[must_use]
    pub fn frames(&self, layer: usize) -> bool {
        self.bank(layer).is_some_and(|b| b.packed().map_or_else(|| b.native().is_some(), |p| p.frames()))
    }

    /// Everything `layer` runs for one row but its always-on experts with a
    /// gate, in framed launches, where [`Self::routes_on_device`] and
    /// [`Self::frames`] say so: what `choice` names, or with `every` all its
    /// experts, weight one, whoever would choose; its bias; and the experts
    /// every token runs, one of them in the same launches.
    #[must_use]
    pub fn run_framed(&self, layer: usize, choice: Choice<'_>, every: bool, x: Tensor<2>, around: super::Around<'_>) -> Tensor<2> {
        let bank = self.bank(layer).expect("routes on the device");
        let plain = self.plain_always(layer);
        let normed = |x: Tensor<2>| around.norm.map_or_else(|| x.clone(), |n| super::kquant_gpu::rms_norm(n, x.clone()));
        let rest: Vec<usize> = (0..plain.len()).collect();
        let (mut sum, rest) = if let Some(p) = bank.packed() {
            let with = p.beside(&plain);
            let rest = rest.into_iter().filter(|i| with.is_none_or(|w| w.0 != *i)).collect();
            (p.framed((!every).then_some(choice), with.map(|w| &**w.1), x.clone(), around.clone()), rest)
        } else {
            (self.run_routed_framed(layer, choice, x.clone(), around.clone()), rest)
        };
        sum = self.with_bias(layer, sum);
        if !rest.is_empty() {
            let x = normed(x);
            for i in rest {
                sum = sum.add(plain[i].run_tensor(x.clone()));
            }
        }
        sum
    }

    /// The routed experts of a layer that [`Self::routes_on_device`] for one
    /// row `x [1, in]`, with what stands `around` them.
    #[must_use]
    fn run_routed_framed(&self, layer: usize, choice: Choice<'_>, x: Tensor<2>, around: super::Around<'_>) -> Tensor<2> {
        let bank = self.bank(layer).expect("routes on the device");
        let [g, u, d] = bank.native().expect("routes on the device");
        super::framed_gpu::experts(choice, [g, u, d], bank.act(), x, around).expect("a bank's shapes fit")
    }

    /// Count `n` routed rows on `(layer, e)` (what a run records).
    pub fn hits_add(&self, layer: usize, e: usize, n: u64) {
        let hits = self.hits[layer].read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(h) = hits.get(e) {
            h.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Routing hits since the last call (token-rows served per expert),
    /// flat layer-major; resets the counters.
    pub fn take_hits(&self) -> Vec<u64> {
        self.hits
            .iter()
            .flat_map(|l| {
                l.read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .iter()
                    .map(|h| h.swap(0, std::sync::atomic::Ordering::Relaxed))
                    .collect::<Vec<_>>()
            })
            .collect()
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
    /// `step`: this is one step of a decode, however many sequences `xt`
    /// holds, which nothing may read back from when the choice is the device
    /// ([`Self::routes_on_device`]). Else more than one row is a prompt,
    /// which races on its own ([`super::residency::prompt_on_card`]).
    ///
    /// # Panics
    /// A readback failure while racing.
    pub fn run_routed_device(
        &self,
        layer: usize,
        choice: Choice<'_>,
        xt: Tensor<2>,
        step: bool,
        per_expert: &dyn Fn(Tensor<2>) -> Tensor<2>,
    ) -> Tensor<2> {
        let verdict = self.grouped.verdict();
        let [bt, _] = xt.dims();
        if bt > 1 && !step && !experts_only() && !super::refarith::enabled() {
            return self.run_prompt_on_card(layer, choice, &xt).unwrap_or_else(|| per_expert(xt));
        }
        if verdict == 2 || (bt != 1 && !(step && verdict == 1)) || super::refarith::enabled() {
            return per_expert(xt);
        }
        let Some(bank) = self.bank(layer).filter(|b| b.whole() && *b.device() == xt.device()) else { return per_expert(xt) };
        if !bank.launches() {
            return per_expert(xt);
        }
        let device_routed = |x: Tensor<2>| {
            let route = choice.on_card(&x);
            bank.launch(x, &route, choice.k())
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
            self.settle_route(&self.grouped.raced, 2);
            return a;
        };
        let tf = t1.elapsed();
        let num: f32 = av.iter().zip(&fv).map(|(p, q)| (p - q) * (p - q)).sum();
        let den: f32 = av.iter().map(|p| p * p).sum::<f32>().max(f32::MIN_POSITIVE);
        let rel = (num / den).sqrt();
        let mut s = self.grouped.samples.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        s.push((u64::try_from(ta.as_nanos()).unwrap_or(u64::MAX), u64::try_from(tf.as_nanos()).unwrap_or(u64::MAX), if rel.is_finite() { rel } else { f32::INFINITY }));
        if s.len() >= GROUPED_RACE_CALLS && self.route_undecided() {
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
            self.settle_route(&self.grouped.raced, if wins { 1 } else { 2 });
        }
        a
    }

    /// The routed experts of one layer that live on `xt`'s device: one
    /// gather of all routed rows (grouped by expert), each expert over its
    /// slice, one regroup by token and a weighted sum over the slots. Two
    /// small uploads per layer, no read-back. A token with fewer experts
    /// here than another (the rest run at home) fills up with weight 0.
    ///
    /// On the calling thread: a cubecl stream (and its memory pool) belongs
    /// to an OS thread, so one task per expert on a worker pool made every
    /// worker hold its own pool of transient weights, which ran `OLMoE` out
    /// of a 16 GB card, and the device runs them one after another anyway.
    ///
    /// Where the experts are one native stack, all of them may run in one
    /// launch per product instead ([`super::residency::prompt_rows`]).
    pub(super) fn run_each_resident(xt: &Tensor<2>, active: &[super::residency::Routed<'_>], execs: &[std::sync::Arc<dyn ExpertExec>]) -> Tensor<2> {
        use burn::tensor::TensorData;
        let [bt, h] = xt.dims();
        let device = xt.device();
        let total: usize = active.iter().map(|(_, (rows, _))| rows.len()).sum();
        let mut filled = vec![0usize; bt];
        for (_, (rows, _)) in active {
            rows.iter().for_each(|&r| filled[usize::try_from(r).expect("token row is non-negative")] += 1);
        }
        let k = filled.iter().copied().max().unwrap_or(0).max(1);
        // Position of (token, slot) among the rows grouped by expert, and
        // its weight; slots fill in expert order (the host path's sum order).
        let mut rows_by_expert = Vec::with_capacity(total);
        let mut at = vec![0i32; bt * k];
        let mut w = vec![0f32; bt * k];
        filled.fill(0);
        for (_, (rows, weights)) in active {
            for (&r, &v) in rows.iter().zip(weights) {
                let t = usize::try_from(r).expect("token row is non-negative");
                at[t * k + filled[t]] = i32::try_from(rows_by_expert.len()).expect("routed rows fit i32");
                w[t * k + filled[t]] = v;
                filled[t] += 1;
                rows_by_expert.push(r);
            }
        }
        // The gather upload expand repeats rows with: one code path.
        let ints = |v: Vec<i32>| super::expand::index_upload(&device, v);
        let xs = xt.clone().select(0, ints(rows_by_expert));
        let mut from = 0;
        let ys = execs.iter().zip(active).map(|(x, (_, (rows, _)))| {
            from += rows.len();
            x.run_tensor_resident(xs.clone().narrow(0, from - rows.len(), rows.len()))
        });
        let ys = Tensor::cat(ys.collect(), 0);
        let y = ys.select(0, ints(at)).reshape([bt, k, h]);
        let w = Tensor::<3>::from_data(TensorData::new(w, [bt, k, 1]), (&device, y.dtype()));
        y.mul(w).sum_dim(1).reshape([bt, h])
    }

    /// Run one layer's routed experts, each where it lives: the ones the
    /// row holds on a device start there in one launch, the host computes
    /// the others meanwhile, and the two weighted sums are added on the
    /// caller's device. `[bt, h]` → `[bt, h]`.
    ///
    /// # Panics
    ///
    /// Panics if the input fails to read back as f32, or if an expert's
    /// worker thread panicked.
    pub fn run_layer(&self, layer: usize, xt: Tensor<2>, routing: &Routing) -> Tensor<2> {
        self.run_layer_read(layer, xt, routing, None)
    }

    /// The disk tier's read-ahead, one layer ahead: while `layer`
    /// computes, ask the kernel to page in the next layer's likeliest
    /// experts — its learned hot set, the routing hits this pool has
    /// counted — where their weights are a mapped file's pages and no
    /// device copy already holds them. Bounded by
    /// [`PREFETCH_BUDGET_BYTES`] and [`PREFETCH_EXPERTS`] a layer, so a
    /// cold pool (no history) and a resident one advise nothing, and a
    /// wrong guess costs bounded readahead, never correctness:
    /// placement only affects speed. `MUMMU_NO_PREFETCH` turns it off.
    /// Returns the bytes advised.
    pub fn prefetch_ahead(&self, layer: usize) -> u64 {
        use std::sync::atomic::Ordering;
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("MUMMU_NO_PREFETCH").is_some()) {
            return 0;
        }
        let next = layer + 1;
        if next >= self.num_layers() || self.counted[next].load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let bank = self.bank(next);
        let hits: Vec<u64> = self.hits[next].read().unwrap().iter().map(|h| h.load(Ordering::Relaxed)).collect();
        let sizes: Vec<u64> = (0..self.row_len(next)).map(|e| self.home(next, e).resident_bytes()).collect();
        let resident: Vec<bool> = (0..self.row_len(next)).map(|e| bank.as_ref().is_some_and(|b| b.slot(e).is_some())).collect();
        let mut advised = 0u64;
        for e in hot_set(&hits, &sizes, &resident, PREFETCH_BUDGET_BYTES, PREFETCH_EXPERTS) {
            let bytes = self.home(next, e).prefetch();
            if bytes > 0 {
                self.prefetched[0].fetch_add(1, Ordering::Relaxed);
                advised += bytes;
            }
        }
        self.prefetched[1].fetch_add(advised, Ordering::Relaxed);
        advised
    }

    /// Disk-tier read-ahead so far: `(experts advised, bytes advised)`.
    #[must_use]
    pub fn prefetch_stats(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering;
        (self.prefetched[0].load(Ordering::Relaxed), self.prefetched[1].load(Ordering::Relaxed))
    }

    /// [`Self::run_layer`], `host` being `xt`'s values when the caller read
    /// them along with the routing.
    fn run_layer_read(&self, layer: usize, xt: Tensor<2>, routing: &Routing, host: Option<Vec<f32>>) -> Tensor<2> {
        use std::sync::atomic::Ordering;
        // Stage the next layer's hot experts from disk while this one
        // computes (the third tier); a no-op without history or mapped
        // weights.
        self.prefetch_ahead(layer);
        let [bt, _] = xt.dims();
        for (e, (rows, _)) in routing.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()) {
            self.hits_add(layer, e, rows.len() as u64);
        }
        self.counted[layer].fetch_add(bt as u64, Ordering::Relaxed);
        let device = xt.device();
        let least = match self.lend.load(Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        };
        let lends = bt > 1 && super::kquant_gpu::supported(&device) && !experts_only() && !super::refarith::enabled() && self.can_lend(layer);
        self.run_layer_lending(layer, xt, routing, host, least.filter(|_| lends))
    }

    /// The experts of `xt`'s tokens together with what every token runs, where
    /// all of them are the file's blocks on the host: their products have the
    /// same input, and one pair of parallel jobs does the work of two (a
    /// prompt's: where 8 bits of it are enough). On the calling pool. `None`: they run apart, nothing ran.
    pub fn run_step_whole(&self, layer: usize, xt: &Tensor<2>, routing: &dyn Fn() -> Routing) -> Option<(Tensor<2>, bool)> {
        use std::sync::atomic::Ordering;
        let [bt, h] = xt.dims();
        let device = xt.device();
        // A GPU that helps the host with a prompt does so one product at a
        // time; auto times a whole sample with it against one without.
        let prompts = crate::flex::switches::int_prefill_on() && !crate::flex::switches::gpu_share_on();
        if (bt != 1 && !prompts) || !crate::backend::is_flex(&device) || experts_only() || super::refarith::enabled() || self.bank(layer).is_some() || self.row_len(layer) == 0 {
            return None;
        }
        let first = self.home(layer, 0);
        first.packed()?;
        let routing = routing();
        self.prefetch_ahead(layer);
        let active: Vec<super::residency::Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()).collect();
        let homes: Vec<std::sync::Arc<dyn ExpertExec>> = active.iter().map(|(e, _)| self.home(layer, *e)).collect();
        let host = xt.clone().into_data().convert::<f32>().try_into_vec::<f32>().expect("host values");
        let whole = super::packed::row_of(&homes).and_then(|row| {
            let _s = crate::prof::scope("moe.whole");
            if bt == 1 { row.step_with(&self.always(layer), &self.plain_always(layer), &host, &active) } else { row.prompt_with(&self.always(layer), &self.plain_always(layer), &host, bt, &active) }
        });
        let Some(y) = whole else {
            return Some((self.run_layer(layer, xt.clone(), &routing), false));
        };
        active.iter().for_each(|(e, (rows, _))| self.hits_add(layer, *e, rows.len() as u64));
        self.counted[layer].fetch_add(bt as u64, Ordering::Relaxed);
        Some((Tensor::from_data(burn::tensor::TensorData::new(y, [bt, h]), (&device, xt.dtype())), true))
    }

    /// [`Self::run_layer_read`] with the experts that are not resident and
    /// have `least` rows or more on copies lent to the card (`None`: all of
    /// them where they are).
    pub(super) fn run_layer_lending(&self, layer: usize, xt: Tensor<2>, routing: &Routing, host: Option<Vec<f32>>, least: Option<usize>) -> Tensor<2> {
        use super::residency::Routed;
        let [bt, h] = xt.dims();
        let device = xt.device();
        let active: Vec<Routed<'_>> = routing.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()).collect();
        let bank = self.bank(layer);
        let away: Vec<Routed<'_>> = active.iter().filter(|(e, _)| bank.as_ref().is_none_or(|b| b.slot(*e).is_none())).copied().collect();
        if away.is_empty()
            && let Some(y) = bank.as_ref().and_then(|b| Self::start_residents(b, &xt, &active))
        {
            return crate::backend::move_to(y, &device);
        }
        let (guests, stay): (Vec<Routed<'_>>, Vec<Routed<'_>>) = away.iter().partition(|(_, (rows, _))| least.is_some_and(|n| rows.len() >= n));
        // Nothing for the host to do: its copy of the input is not needed.
        if stay.is_empty()
            && !guests.is_empty()
            && let Some(there) = {
                let here = bank.as_ref().and_then(|b| Self::start_residents(b, &xt, &active));
                self.run_lent(layer, &xt, &guests).map(|y| here.into_iter().fold(y, |y, r| y.add(crate::backend::move_to(r, &device))))
            }
        {
            return there;
        }
        let homes: Vec<std::sync::Arc<dyn ExpertExec>> = away.iter().map(|(e, _)| self.home(layer, *e)).collect();
        // Homes on the caller's own accelerator: nothing comes to the host.
        if bank.is_none() && !crate::backend::is_flex(&device) && !experts_only() && homes.iter().all(|e| e.resident_on(&device)) {
            return Self::run_each_resident(&xt, &away, &homes);
        }
        // The input first: the routing was just read back, so the device is
        // idle and this waits for nothing. Read after the residents' launch
        // it would wait for them, and nothing would overlap.
        let host: Vec<f32> = host.unwrap_or_else(|| {
            let _s = crate::prof::scope("moe.read");
            xt.clone().into_data().convert::<f32>().try_to_vec::<f32>().expect("MoE input read back")
        });
        let on_device = bank.as_ref().and_then(|b| Self::start_residents(b, &xt, &active));
        let lent = (!guests.is_empty()).then(|| self.run_lent(layer, &xt, &guests)).flatten();
        let (away, homes) = if lent.is_some() {
            let homes = stay.iter().map(|(e, _)| self.home(layer, *e)).collect();
            (stay, homes)
        } else {
            (away, homes)
        };
        let on_device = match (on_device, lent) {
            (Some(r), Some(y)) => Some(y.add(crate::backend::move_to(r, &device))),
            (r, y) => y.or(r),
        };
        let out = {
            let _s = crate::prof::scope("moe.home");
            Self::run_homes(&host, [bt, h], &away, &homes, &device)
        };
        let out = |d: &Device| Tensor::<2>::from_data(burn::tensor::TensorData::new(out, [bt, h]), (d, crate::backend::float_dtype(d)));
        match on_device {
            Some(y) => {
                let d = y.device();
                crate::backend::move_to(y.add(out(&d)), &device)
            }
            None => out(&device),
        }
    }

    /// `Σ w·expert(x)` over host-side experts (`execs[i]` runs `active[i]`),
    /// `[bt, h]` row-major. `device` only decides the activation's backend.
    fn run_homes(host: &[f32], [bt, h]: [usize; 2], active: &[super::residency::Routed<'_>], execs: &[std::sync::Arc<dyn ExpertExec>], device: &Device) -> Vec<f32> {
        // Experts end to end: neighbours in one product.
        if !experts_only()
            && let Some(row) = super::packed::row_of(execs)
        {
            let run = || row.run(host, bt, active);
            return if rayon::current_thread_index().is_some() { run() } else { expert_cpu_pool().install(run) };
        }
        // One-token decode over host-packed experts: every active expert's
        // gate/up GEMVs in one grouped call, then their down GEMVs in one —
        // the per-expert `swiglu`'s kernels and activation ops, so the same
        // bits (the `set_experts_only` hook runs them one by one instead).
        // The kernels of a whole step gate all of its experts alike.
        let act = execs.first().and_then(|e| e.act()).filter(|a| execs.iter().all(|e| e.act() == Some(*a)));
        if bt == 1
            && !experts_only()
            && !super::refarith::enabled()
            && let Some(act) = act
            && let Some(twins) = execs.iter().map(|e| e.host_twins()).collect::<Option<Vec<_>>>()
        {
            // The activation on the host too: an accelerator caller's
            // device would cost a round trip per expert.
            let cpu = if crate::backend::is_flex(device) { device.clone() } else { crate::backend::cpu_device() };
            let jobs: Vec<(&crate::flex::kernels::PackedQ4, &[f32])> = twins.iter().flat_map(|t| [(&*t[0], host), (&*t[1], host)]).collect();
            let gu = crate::flex::kernels::gemv_q4n_auto_multi(&jobs);
            let up1 = |v: &[f32]| Tensor::<2>::from_data(burn::tensor::TensorData::new(v.to_vec(), [1, v.len()]), (&cpu, crate::backend::float_dtype(&cpu)));
            let acts: Vec<Vec<f32>> = gu
                .chunks(2)
                .map(|p| act.gate(up1(&p[0]), up1(&p[1])).into_data().convert::<f32>().try_to_vec::<f32>().expect("act"))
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
            return out;
        }
        // The same for native k-quant blocks, on the pool the step runs on,
        // unless one expert to a thread is measured faster.
        if bt == 1
            && !experts_only()
            && !super::refarith::enabled()
            && let Some(act) = act
            && let Some(sites) = execs.iter().map(|e| e.kquant_sites()).collect::<Option<Vec<_>>>()
        {
            let weights: Vec<f32> = active.iter().map(|(_, (_, w))| w[0]).collect();
            let step = || super::kquant::experts_step(&sites, &weights, host, act);
            let run = || if rayon::current_thread_index().is_some() { step() } else { expert_cpu_pool().install(step) };
            let y = HOME_STEP.pick(active.len(), |way| {
                (way == 0).then(run).flatten().unwrap_or_else(|| Self::run_homes_each(host, [bt, h], active, execs))
            });
            return y;
        }
        Self::run_homes_each(host, [bt, h], active, execs)
    }

    /// [`Self::run_homes`], an expert at a time to each thread, or a part of
    /// one that has more than its share of a batch's rows.
    fn run_homes_each(host: &[f32], [bt, h]: [usize; 2], active: &[super::residency::Routed<'_>], execs: &[std::sync::Arc<dyn ExpertExec>]) -> Vec<f32> {
        use rayon::prelude::*;
        let _s = crate::prof::scope("moe.each");
        // One pinned rayon pool of the fastest CPUs instead of a thread per
        // expert. Rows are routed unevenly: without splitting, a prompt waits
        // for its most used expert. A row's result does not depend on its
        // neighbours, so the split is exact.
        let threads = expert_cpu_pool().current_num_threads();
        let all: usize = active.iter().map(|(_, (rows, _))| rows.len()).sum();
        let share = all.div_ceil(2 * threads).next_multiple_of(8);
        let jobs: Vec<(usize, std::ops::Range<usize>)> = active
            .iter()
            .enumerate()
            .flat_map(|(i, (_, (rows, _)))| {
                let per = if execs[i].on_host() { share } else { rows.len().max(1) };
                (0..rows.len()).step_by(per).map(move |from| (i, from..(from + per).min(rows.len())))
            })
            .collect();
        let row = |r: i32| usize::try_from(r).expect("token row is non-negative");
        // Workers run the experts under the calling model's host picks.
        let prof = crate::flex::switches::current();
        let run = |(i, part): &(usize, std::ops::Range<usize>)| -> Vec<f32> {
            crate::flex::switches::scoped(prof.clone(), || {
                let rows = &active[*i].1.0[part.clone()];
                let mut x = Vec::with_capacity(rows.len() * h);
                rows.iter().map(|&r| row(r) * h).for_each(|at| x.extend_from_slice(&host[at..at + h]));
                execs[*i].run(&x, rows.len(), h)
            })
        };
        let add = |first: usize, out: &mut [f32], outputs: &[Vec<f32>]| {
            let last = first + out.len() / h;
            for ((i, part), y) in jobs.iter().zip(outputs) {
                let (rows, weights) = active[*i].1;
                let (rows, weights) = (&rows[part.clone()], &weights[part.clone()]);
                for (i, r) in rows.iter().map(|&r| row(r)).enumerate().filter(|(_, r)| (first..last).contains(r)) {
                    let w = weights[i];
                    for (d, &v) in out[(r - first) * h..(r - first + 1) * h].iter_mut().zip(&y[i * h..(i + 1) * h]) {
                        // Two roundings on purpose (no fused multiply-add): the
                        // pooled path must match the local scatter-add.
                        let scaled = w * v;
                        *d += scaled;
                    }
                }
            }
        };
        let mut out = vec![0f32; bt * h];
        expert_cpu_pool().install(|| {
            let outputs: Vec<Vec<f32>> = jobs.par_iter().map(run).collect();
            // Every thread adds up its own tokens, over the experts in order.
            let tokens = bt.div_ceil(threads).max(16);
            out.par_chunks_mut(tokens * h).enumerate().for_each(|(i, out)| add(i * tokens, out, &outputs));
        });
        out
    }
}

/// How a step's experts at home run, per number of them: all in one step
/// ([`super::kquant::experts_step`]) or one to a thread.
static HOME_STEP: Quicker = Quicker::new(8);

/// The fastest of some ways to the same answer, by the work itself: each call
/// is answered by one way and timed, the ways take turns first, then the
/// fastest answers and the others get a call now and then, so the choice
/// follows the machine's load. How often depends on what that call costs: the
/// time lost to it stays under one part in [`Self::SHARE`] of the work (at one
/// call in 64, a way three times as slow cost OLMoE's decode 4%). Nothing is
/// computed twice.
struct Quicker<const WAYS: usize = 2> {
    sizes: [Timed<WAYS>; 8],
    /// Rounds of taking turns, at least two: a way's first call faults pages
    /// in and builds kernels and does not count.
    rounds: u64,
}

/// What a [`Quicker`] knows of calls of one size (log2, the last one and
/// above).
struct Timed<const WAYS: usize> {
    /// The ways' faded nanoseconds, 0: not timed.
    ns: [std::sync::atomic::AtomicU64; WAYS],
    calls: std::sync::atomic::AtomicU64,
    /// Calls since one of a slower way, and how many of those there were.
    since: std::sync::atomic::AtomicU64,
    retimed: std::sync::atomic::AtomicU64,
}

impl<const WAYS: usize> Quicker<WAYS> {
    /// Fewest calls between two of a slower way.
    const RETIME: u64 = 64;
    /// The slower ways' calls may cost one part in this many of the time.
    const SHARE: u64 = 100;

    const fn new(rounds: u64) -> Self {
        use std::sync::atomic::AtomicU64;
        Self {
            sizes: [const { Timed { ns: [const { AtomicU64::new(0) }; WAYS], calls: AtomicU64::new(0), since: AtomicU64::new(0), retimed: AtomicU64::new(0) } }; 8],
            rounds,
        }
    }

    fn pick<R>(&self, size: usize, f: impl FnOnce(usize) -> R) -> R {
        let mut out = None;
        self.pick_timed(size, |way| {
            let t = std::time::Instant::now();
            out = Some(f(way));
            u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
        });
        out.expect("one way ran")
    }

    /// [`Self::pick`] of a call that says how long it took, in nanoseconds.
    fn pick_timed(&self, size: usize, f: impl FnOnce(usize) -> u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let ways = WAYS as u64;
        let cell = &self.sizes[(size.max(1).ilog2() as usize).min(self.sizes.len() - 1)];
        let n = cell.calls.fetch_add(1, Relaxed);
        let way = if n < self.rounds * ways {
            usize::try_from(n % ways).unwrap_or(0)
        } else {
            let took = |w: usize| cell.ns[w].load(Relaxed);
            let fastest = (0..WAYS).min_by_key(|&w| took(w)).unwrap_or(0);
            // The others by turns.
            let turn = usize::try_from(cell.retimed.load(Relaxed) % (ways - 1)).unwrap_or(0);
            let other = turn + usize::from(turn >= fastest);
            let since = cell.since.fetch_add(1, Relaxed) + 1;
            let lost = took(other) - took(fastest);
            if since >= Self::RETIME && since.saturating_mul(took(fastest)) >= lost.saturating_mul(Self::SHARE) {
                cell.since.store(0, Relaxed);
                cell.retimed.fetch_add(1, Relaxed);
                other
            } else {
                fastest
            }
        };
        let ns = f(way).max(1);
        let old = if n < 2 * ways { 0 } else { cell.ns[way].load(Relaxed) };
        cell.ns[way].store(if old == 0 { ns } else { old - old / 8 + ns / 8 }, Relaxed);
    }
}

/// The ways a prompt's experts that are not on its card go, by the fewest rows
/// an expert is copied to the card for; `None`: all work at home.
const LENT_FROM: [Option<usize>; 3] = [None, Some(16), Some(1)];

thread_local! {
    /// The way of [`LENT_FROM`] this thread's last prompt went, and the one
    /// its prompts have to go ([`lent_as`]).
    static WENT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static GO: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The way the experts of the prompt this thread just read went, for
/// [`lent_as`]. `None`: no prompt since the last call had a choice.
pub(crate) fn way_lent() -> Option<usize> {
    WENT.take()
}

/// Run `f` with the experts of its prompts going `way`, not the race's pick
/// (`None`: the pick). The ways round differently, so what is to be compared
/// with a prompt read before has to go as that one went.
pub(crate) fn lent_as<R>(way: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Back(Option<usize>);
    impl Drop for Back {
        fn drop(&mut self) {
            GO.set(self.0);
        }
    }
    let _back = Back(GO.replace(way));
    f()
}

/// The race of [`LENT_FROM`], on the prompts themselves and by the time a
/// token takes. A long prompt takes half a minute, so a race costs as few of
/// them as it can: one way has all its turns first, one that is then far
/// behind it after a single turn is out, and it is saved after every prompt
/// ([`ExpertPool::lend_by_clock`]) with the turns it has had. A process's
/// first prompt, which pays for things no way is to blame for, tries nothing.
#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct LendRace {
    /// By log2 of the length in [`Self::SHORT`] tokens, the last one and
    /// above.
    sizes: [LendSize; 8],
}

/// What a [`LendRace`] knows of prompts of one size.
#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct LendSize {
    /// The ways' faded nanoseconds a token.
    ns: [u64; LENT_FROM.len()],
    /// Turns they had, at most [`LendRace::TURNS`].
    turns: [u64; LENT_FROM.len()],
    /// Prompts since one went a slower way to look at it again, and how many
    /// did.
    since: u64,
    again: u64,
}

impl LendSize {
    /// The fastest of the ways that had `turns` turns.
    fn fastest(&self, turns: u64) -> Option<usize> {
        (0..self.ns.len()).filter(|&w| self.turns[w] >= turns).min_by_key(|&w| self.ns[w])
    }

    /// Does way `w` need no (further) turn?
    fn done(&self, w: usize) -> bool {
        self.turns[w] >= LendRace::TURNS
            || self.turns[w] > 0 && self.fastest(LendRace::TURNS).is_some_and(|f| self.ns[w] > self.ns[f].saturating_mul(LendRace::FAR))
    }

    fn settled(&self) -> bool {
        (0..self.ns.len()).all(|w| self.done(w))
    }
}

impl LendRace {
    /// Prompts under twice this are of the first size.
    const SHORT: usize = 16;
    /// A way's first turn copies and builds things and is forgotten after its
    /// second.
    const TURNS: u64 = 2;
    /// A way that takes this many times as long as the fastest is out.
    const FAR: u64 = 2;

    fn size(tokens: usize) -> usize {
        ((tokens / Self::SHORT).max(1).ilog2() as usize).min(7)
    }

    /// The way of the next prompt of `tokens`; `first`: this process's first.
    fn way(&self, tokens: usize, first: bool) -> usize {
        let at = Self::size(tokens);
        let s = &self.sizes[at];
        if s.settled() {
            let fastest = s.fastest(1).unwrap_or(0);
            // The others by turns, for a small share of the time.
            let n = usize::try_from(s.again).unwrap_or(0) % (s.ns.len() - 1);
            let other = n + usize::from(n >= fastest);
            let lost = s.ns[other] - s.ns[fastest];
            let due = s.since >= Quicker::<2>::RETIME && s.since.saturating_mul(s.ns[fastest]) >= lost.saturating_mul(Quicker::<2>::SHARE);
            return if due && !first { other } else { fastest };
        }
        // The way that leads: the one that began here, else what is fastest
        // on prompts of the nearest size.
        let near = || (0..self.sizes.len()).filter(|&i| self.sizes[i].settled()).min_by_key(|&i| i.abs_diff(at)).and_then(|i| self.sizes[i].fastest(1)).unwrap_or(0);
        let lead = (0..s.ns.len()).rev().max_by_key(|&w| s.turns[w]).filter(|&w| s.turns[w] > 0).unwrap_or_else(near);
        if first || s.turns[lead] < Self::TURNS {
            return lead;
        }
        (0..s.ns.len()).filter(|&w| !s.done(w)).min_by_key(|&w| s.turns[w]).unwrap_or(lead)
    }

    /// A prompt of `tokens` went `way` and took `ns` a token.
    fn took(&mut self, tokens: usize, first: bool, way: usize, ns: u64) {
        let s = &mut self.sizes[Self::size(tokens)];
        if first && s.turns[way] >= Self::TURNS {
            return;
        }
        if s.settled() {
            if s.fastest(1) == Some(way) {
                s.since += 1;
            } else {
                (s.since, s.again) = (0, s.again + 1);
            }
        }
        let ns = ns.max(1);
        // A slower way's times are far apart: the last one says the most.
        let share = if s.fastest(1) == Some(way) { 8 } else { 2 };
        s.ns[way] = if s.turns[way] < Self::TURNS { ns } else { s.ns[way] - s.ns[way] / share + ns / share };
        s.turns[way] = (s.turns[way] + 1).min(Self::TURNS);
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
    /// A sequence layer's keep-fraction (`1.0` = exact).
    #[must_use]
    pub fn keep_fraction(&self) -> f32 {
        f32::from_bits(self.keep.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Set the keep-fraction (clamped to `(0, 1]`): what
    /// [`crate::auto`]'s knob search turns.
    pub fn set_keep_fraction(&self, frac: f32) {
        let f = if frac.is_finite() { frac.clamp(1e-3, 1.0) } else { 1.0 };
        self.keep.store(f.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// The top-k a routed MoE should use given its own `k`.
    #[must_use]
    pub fn top_k(&self, k: usize) -> usize {
        match self.k_cap.load(std::sync::atomic::Ordering::Relaxed) {
            0 => k,
            cap => k.min(cap).max(1),
        }
    }

    /// Run a prompt of `tokens`, `f`, whose experts that are not on the card
    /// all work at home, or are copied to it for a batch: those with some rows
    /// there, or every one. Whichever took the least a token on prompts of
    /// about this size (whole ones: layer by layer a copy looked faster than
    /// it was). `f` returns when its work is done; nothing is lent after it,
    /// however it ends. What is learned is saved under `key`.
    pub(crate) fn lend_by_clock<R>(&self, tokens: usize, key: &str, f: impl FnOnce() -> R) -> R {
        struct Back<'a>(&'a ExpertPool);
        impl Drop for Back<'_> {
            fn drop(&mut self) {
                self.0.set_lend(None);
            }
        }
        let race = || self.lending.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let first = !self.lending_read.swap(true, std::sync::atomic::Ordering::Relaxed);
        if first && let Some(known) = crate::persist::read(key).and_then(|j| serde_json::from_str(&j).ok()) {
            *race() = known;
        }
        let way = GO.get().unwrap_or_else(|| race().way(tokens, first));
        WENT.set(Some(way));
        let back = Back(self);
        self.set_lend(LENT_FROM[way]);
        let t = std::time::Instant::now();
        let y = f();
        let took = t.elapsed();
        drop(back);
        // Prompts of one size differ up to twofold in length.
        let ns = u64::try_from(took.as_nanos() / tokens.max(1) as u128).unwrap_or(u64::MAX);
        let known = {
            let mut race = race();
            race.took(tokens, first, way, ns);
            race.clone()
        };
        if crate::auto::trace_on() {
            let s = known.sizes[LendRace::size(tokens)];
            eprintln!(
                "[mummu] {tokens} tokens in {:.1} ms, experts lent from {:?} rows on{}; of {:?}: {:?} us a token after {:?} turns",
                took.as_secs_f64() * 1e3,
                LENT_FROM[way],
                if first { " (this process's first)" } else { "" },
                LENT_FROM,
                s.ns.map(|v| v / 1000),
                s.turns
            );
        }
        if let Ok(j) = serde_json::to_string(&known) {
            crate::persist::write(key, &j);
        }
        y
    }

    /// Are experts lent to the card just now?
    pub(crate) fn lends(&self) -> bool {
        self.lend.load(std::sync::atomic::Ordering::Relaxed) > 0
    }

    /// Copy an expert that is not resident to the card for a prompt batch that
    /// has `least` rows or more for it; `None`: none is
    /// ([`Self::lend_by_clock`] sets it).
    pub fn set_lend(&self, least: Option<usize>) {
        self.lend.store(least.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    }

    /// Can experts of `layer` go to a card for one batch of rows? Those end to
    /// end run at home when they are not resident: no copy of them is made for
    /// a prompt yet.
    fn can_lend(&self, layer: usize) -> bool {
        self.row_len(layer) > 0 && self.home(layer, 0).packed().is_none()
    }

    /// Are some of layer `layer`'s experts not on `device`?
    pub(crate) fn away(&self, layer: usize, device: &Device) -> bool {
        let bank = self.bank(layer);
        (0..self.row_len(layer)).any(|e| bank.as_ref().is_none_or(|b| b.slot(e).is_none()) && !self.home(layer, e).resident_on(device))
    }

    /// Cap the routed top-k (`0` = none). A step recorded with another does
    /// not hold after it ([`Self::moves`]).
    pub fn set_top_k_cap(&self, cap: usize) {
        if self.k_cap.swap(cap, std::sync::atomic::Ordering::Relaxed) != cap {
            self.moves.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use mummu_num::f32_from_usize;

    /// Shown precision of a native expert is its blocks', not its
    /// placeholder tensor's F32 (roadmap M-590); it follows the
    /// weights-precision knob, and a half expert is F16, not F32.
    #[test]
    fn a_native_experts_shown_precision_is_its_blocks_not_its_placeholder() {
        use crate::nn::kquant::{Kind, KQuantWeight, bank_params, site};
        use crate::pack::Precision;
        let host = crate::backend::cpu_device();
        let (hidden, mid) = (256usize, 256usize);
        let bank = |kind: Kind, out: usize, inp: usize| {
            let w = KQuantWeight::new(kind, out, inp, crate::nn::kquant::tests::blocks(kind, out, inp)).unwrap();
            bank_params(&w, 1, "shown-precision-test").into_iter().next().unwrap()
        };
        let weights = ExpertWeights { gate: bank(Kind::Q5K, mid, hidden), up: bank(Kind::Q5K, mid, hidden), down: bank(Kind::Q6K, hidden, mid), act: crate::nn::Activation::Silu };
        // The placeholder really is F32; the label must not read it. Even
        // a tier frozen wrong at construction is corrected live.
        assert_eq!(weights.gate.val().dtype(), DType::F32);
        let wrong = crate::tier::Tier { device: 0, precision: Precision::F32 };
        let x = DeviceExpert::new(weights, host.clone(), wrong, 0);
        assert_eq!(x.tier().precision, Precision::Q4, "native Q5_K blocks, not the placeholder");
        // The knob moving the site to f32 moves the label with it.
        let gate_site = site(&x.weights.gate.id).expect("a native site");
        gate_site.set_mode(crate::nn::kquant::F32);
        assert_eq!(x.tier().precision, Precision::F32);
        gate_site.set_mode(crate::nn::kquant::NATIVE);
        assert_eq!(x.tier().precision, Precision::Q4);
        // Half weights are shown as F16.
        let half = |dims: [usize; 2]| Param::from_tensor(Tensor::<2>::zeros(dims, (&host, DType::F16)));
        let weights = ExpertWeights { gate: half([hidden, mid]), up: half([hidden, mid]), down: half([mid, hidden]), act: crate::nn::Activation::Silu };
        let x = DeviceExpert::new(weights, host, wrong, 0);
        assert_eq!(x.tier().precision, Precision::F16);
    }

    #[test]
    fn the_hot_set_is_hottest_first_bounded_and_skips_residents() {
        // Hits: e1 hottest but resident, then e3, e0; e2 never routed.
        let (hits, sizes, resident) = ([5u64, 9, 0, 7], [100u64; 4], [false, true, false, false]);
        assert_eq!(hot_set(&hits, &sizes, &resident, 1_000, 8), [3, 0]);
        // Budget binds after the first that fits; a too-big later expert
        // is skipped, a smaller hotter-than-rest one still stages.
        let (hits, sizes) = ([9u64, 8, 7], [60u64, 60, 30]);
        assert_eq!(hot_set(&hits, &sizes, &[false; 3], 100, 8), [0, 2]);
        // Count binds.
        assert_eq!(hot_set(&hits, &sizes, &[false; 3], 1_000, 2), [0, 1]);
        // The hottest alone over budget still stages, and only it.
        assert_eq!(hot_set(&[3u64, 2], &[500u64, 10], &[false; 2], 100, 8), [0]);
        // No history, no read-ahead.
        assert!(hot_set(&[0u64, 0], &[10u64, 10], &[false; 2], 100, 8).is_empty());
    }

    /// A host Q8 expert copied onto the GPU (a row bank)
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
        let w = ExpertWeights { gate: q(det(h * inter, 1), [h, inter]), up: q(det(h * inter, 2), [h, inter]), down: q(det(inter * h, 3), [inter, h]), act: crate::nn::Activation::Silu };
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
                    act: crate::nn::Activation::Silu,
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
                act: crate::nn::Activation::Silu,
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
                sites: Arc::default(),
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
        assert_eq!(pool.tiers()[1].device, q_tier.device);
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
        crate::flex::assert_same(&s, &d[..HIDDEN], "first row");
        crate::flex::assert_same(&s, &d[HIDDEN..], "second row");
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
                act: crate::nn::Activation::Silu,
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
                    act: crate::nn::Activation::Silu,
                }
            })
            .collect();
        let q = |p: &Param<Tensor<2>>| Param::from_tensor(quantize_weight(QuantPolicy::Q4, p.val()));
        let quant: Vec<ExpertWeights> = float
            .iter()
            .map(|w| ExpertWeights { gate: q(&w.gate), up: q(&w.up), down: q(&w.down), act: crate::nn::Activation::Silu })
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
                    ExpertWeights { gate: d(&w.gate), up: d(&w.up), down: d(&w.down), act: crate::nn::Activation::Silu }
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
        let _twin = crate::flex::registry::enabled_here();
        use crate::quant::{QuantPolicy, quantize_weight};
        use burn::tensor::Distribution;
        let device = crate::backend::cpu_device();
        let (h, inter, n_exp) = (64usize, 128usize, 8usize);
        let r = |a: usize, b: usize| Tensor::<2>::random([a, b], Distribution::Uniform(-0.5, 0.5), &device);
        let q = |t: Tensor<2>| Param::from_tensor(quantize_weight(QuantPolicy::Q4, t));
        let m = SparseMoePerExpert {
            gate: crate::nn::linear_from(r(h, n_exp), None),
            experts: (0..n_exp).map(|_| ExpertWeights { gate: q(r(h, inter)), up: q(r(h, inter)), down: q(r(inter, h)), act: crate::nn::Activation::Silu }).collect(),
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
    fn home_pool(device: &Dev, layers: usize) -> (ExpertPool, SparseMoePerExpert) {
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
                act: crate::nn::Activation::Silu,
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
    /// slot sum) equals the per-expert reference; a token with fewer experts
    /// here fills up with weight 0.
    #[test]
    fn resident_layer_matches_the_reference() {
        let device = crate::backend::cpu_device();
        let (pool, local) = home_pool(&device, 1);
        for bt in [1usize, 5, 33] {
            let x = input(bt, 7.0, &device);
            let want = vec2(local.forward(x.clone(), TOP_K, true).reshape([bt, HIDDEN]));
            let xt = x.reshape([bt, HIDDEN]);
            let mut routing = softmax_route(&local.gate, xt.clone(), EXPERTS, TOP_K, true);
            let all = routing.per_expert.clone();
            let run = |r: &Routing| {
                let active: Vec<_> = r.per_expert.iter().enumerate().filter(|(_, (rows, _))| !rows.is_empty()).collect();
                let execs: Vec<_> = active.iter().map(|(e, _)| pool.get(0, *e)).collect();
                assert!(execs.iter().all(|e| e.resident_on(&device)));
                ExpertPool::run_each_resident(&xt, &active, &execs)
            };
            let got = vec2(run(&routing));
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < 1e-5, "bt {bt}: {a} vs {b}");
            }
            if bt > 1 {
                let r = routing.per_expert.iter_mut().find(|(r, _)| !r.is_empty()).unwrap();
                let (row, w) = (r.0.pop().unwrap(), r.1.pop().unwrap());
                let e = routing.per_expert.iter().zip(&all).position(|(a, b)| a.0.len() < b.0.len()).unwrap();
                let less = vec2(run(&routing));
                let x1 = xt.clone().narrow(0, usize::try_from(row).unwrap(), 1);
                let lost = vec2(pool.get(0, e).run_tensor(x1));
                let at = usize::try_from(row).unwrap() * HIDDEN;
                for i in 0..HIDDEN {
                    assert!((got[at + i] - w * lost[i] - less[at + i]).abs() < 1e-5);
                }
            }
        }
    }

    /// The faster way ends up answering, and still does when they swap.
    #[test]
    fn the_quicker_way_wins_and_can_lose_again() {
        let q = Quicker::<2>::new(8);
        let wins = |ns: [u64; 2], calls: usize| -> usize {
            let mut n = 0;
            for _ in 0..calls {
                q.pick_timed(3, |w| {
                    n += w;
                    ns[w]
                });
            }
            n
        };
        wins([20_000, 400_000], 16);
        assert!(wins([20_000, 400_000], 64) <= 1, "way 0 is faster");
        wins([400_000, 20_000], 128);
        assert!(wins([400_000, 20_000], 64) >= 63, "way 1 became faster");
        // The slower way is tried again, for a hundredth of the time.
        let slow = 20_000 - wins([400_000, 20_000], 20_000);
        assert!((5..=11).contains(&slow), "{slow} calls at 20 times the cost");
    }

    /// The ways of `n` prompts of `tokens` that take `ns` a token.
    fn lend(race: &mut LendRace, tokens: usize, n: usize, ns: [u64; 3]) -> Vec<usize> {
        (0..n)
            .map(|_| {
                let way = race.way(tokens, false);
                race.took(tokens, false, way, ns[way]);
                way
            })
            .collect()
    }

    /// Experts at home first, twice; a way far behind gets one turn, one that
    /// is not gets two, and none is judged by its first turn alone.
    #[test]
    fn a_race_of_lending_costs_few_slow_prompts() {
        let mut far = LendRace::default();
        assert_eq!(lend(&mut far, 4096, 6, [20_000, 60_000, 90_000]), [0, 0, 1, 2, 0, 0]);
        let mut near = LendRace::default();
        assert_eq!(lend(&mut near, 4096, 5, [20_000, 30_000, 90_000]), [0, 0, 1, 2, 1]);
        assert_eq!(lend(&mut near, 4096, 2, [20_000, 15_000, 90_000]), [0, 0], "its second turn was slower too");
        let mut cold = LendRace::default();
        assert_eq!(lend(&mut cold, 4096, 4, [20_000, 30_000, 90_000]), [0, 0, 1, 2]);
        assert_eq!(lend(&mut cold, 4096, 2, [20_000, 10_000, 90_000]), [1, 1], "the first turn was its copies");
    }

    /// The slower ways are looked at again for a hundredth of the time, one
    /// that was out after a single turn too.
    #[test]
    fn a_way_to_lend_that_became_faster_wins() {
        let mut race = LendRace::default();
        let ways = lend(&mut race, 4096, 4000, [20_000, 60_000, 90_000]);
        let slow = ways.iter().filter(|w| **w != 0).count();
        assert!((6..=20).contains(&slow), "{slow} slow prompts of 4000");
        assert!(lend(&mut race, 4096, 4000, [20_000, 5_000, 90_000]).ends_with(&[1; 60]));
    }

    /// A size nobody timed begins with what is fastest on its neighbour.
    #[test]
    fn a_new_size_begins_with_its_neighbours_way() {
        let mut race = LendRace::default();
        assert_eq!(race.way(2048, false), 0);
        lend(&mut race, 4096, 10, [90_000, 60_000, 20_000]);
        lend(&mut race, 64, 10, [20_000, 60_000, 90_000]);
        assert_eq!((race.way(1024, false), race.way(20, false)), (2, 0));
    }

    /// A process's first prompt goes the way that leads and does not spoil
    /// what is known of it.
    #[test]
    fn a_processs_first_prompt_tries_nothing() {
        let mut race = LendRace::default();
        lend(&mut race, 4096, 2, [20_000, 30_000, 90_000]);
        assert_eq!((race.way(4096, true), race.way(4096, false)), (0, 1));
        race.took(4096, true, 0, 900_000);
        assert_eq!(race.sizes[LendRace::size(4096)].ns[0], 20_000);
    }

    /// A row with some experts resident computes what the row at home
    /// computes, whichever they are and however the tokens fall.
    #[test]
    fn a_partly_resident_row_matches_the_reference() {
        let _flex = crate::flex::registry::TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _hook = crate::nn::moe::experts_only_lock();
        let host = crate::backend::cpu_device();
        // Without a GPU the same paths run with a copy on the host.
        let device = crate::auto::accelerator(&host).unwrap_or_else(|| host.clone());
        let (pool, local) = home_pool(&host, 1);
        for bt in [1usize, 5, 33] {
            let x = input(bt, 7.0, &host);
            let want = vec2(local.forward(x.clone(), TOP_K, true).reshape([bt, HIDDEN]));
            // Every set of experts there is: an all-host row and a mixed
            // row agree within 1e-3 whichever experts moved.
            for mask in 0..1u16 << EXPERTS {
                let set: Vec<u16> = (0..EXPERTS as u16).filter(|e| mask >> e & 1 == 1).collect();
                pool.set_resident(0, &set, &device).unwrap();
                assert_eq!(pool.bank(0).map_or(0, |b| b.len()), set.len());
                let got = vec2(local.forward_pooled(x.clone(), TOP_K, true, &pool, 0).reshape([bt, HIDDEN]));
                for (a, b) in want.iter().zip(&got) {
                    assert!((a - b).abs() < 1e-3, "bt {bt}, {set:?} resident: {a} vs {b}");
                }
            }
        }
        let (runs, tokens) = pool.take_uses();
        assert_eq!(tokens, vec![(1 << EXPERTS) * (1 + 5 + 33)]);
        assert_eq!(runs[0].iter().sum::<u64>(), tokens[0] * TOP_K as u64, "every run is counted, wherever it was");
        pool.set_resident(0, &[], &device).unwrap();
        assert_eq!(pool.resident_bytes(), 0);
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
                act: crate::nn::Activation::Silu,
            }
        };
        let tier = Tier { device: 0, precision: Precision::F32 };
        let row: Vec<Arc<dyn ExpertExec>> = (0..EXPERTS)
            .map(|e| {
                Arc::new(DeviceExpert {
                    sites: Arc::default(),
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

    /// No cap makes a router pick more than the model's own k, which is less
    /// than its experts ([`crate::onboard`] refuses any other model): neither
    /// one set by hand nor any setting of auto's knob, saved ones out of range
    /// included.
    #[test]
    fn nothing_raises_the_models_own_top_k() {
        let device = crate::backend::cpu_device();
        let pool = std::sync::Arc::new(router_pool(&device).0);
        for k in 1..EXPERTS {
            for cap in [0, 1, k, k + 1, EXPERTS, usize::MAX] {
                pool.set_top_k_cap(cap);
                assert!((1..=k).contains(&pool.top_k(k)), "k {k} cap {cap}");
            }
            let (knob, set) = crate::auto::moe_top_k_knob(std::sync::Arc::clone(&pool), k);
            for s in 0..knob.settings {
                set(s);
                assert!((1..=k).contains(&pool.top_k(k)), "k {k} setting {s}");
            }
        }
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

static EXPERTS_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Check hook, not a setting: run every expert alone (no grouped executor:
/// sequence layers expert by expert even with every expert active), so a test or a benchmark can compare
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
    /// executor over their own channels. On the processor that is the same
    /// bits; on a card the grouped product's tiles differ from an expert's
    /// own, so the two agree only to rounding — that is the rule, and the
    /// card test states the tolerance
    /// (`gpu_experts_alone_agree_with_grouped_to_rounding`).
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
        let count = |e: usize| self.hits_add(layer, e, 1);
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
        // output channel sits in it, block width). The same bits on the
        // processor; on a card, the same to rounding (see above).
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
                self.hits_add(layer, e, 1);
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
