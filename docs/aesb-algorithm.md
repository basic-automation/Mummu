# AESB: Angle-Encoded Spline Paths with Backpropagation

Formal algorithmic specification for converting any dense neural network (or re-splitting coarse native MoE models) into a fine-grained, starting-state-neutral `.mummu` Mixture-of-Experts model.

---

## 1. Problem Statement & Design Invariants

Given a source model $\mathcal{M}$ with $L$ neuron-bearing sites ("layers") $l \in \{0, \dots, L-1\}$ (gated FFNs, ungated FFNs, conv channel pairs, or directional LSTMs), where site $l$ has $U_l$ units (neurons), AESB produces:

1. A partition of each site's units into $E$ **fine-grained routed experts** with ragged widths
   $$w_{l,e} \in \{0\} \cup \left\{2^a,\; 2^a + 2^b \;\middle|\; a, b \in \mathbb{Z}_{\ge 1},\; b < a\right\}, \qquad \sum_{e=0}^{E-1} w_{l,e} = U_l$$
   (no mandatory `ALWAYS` shared expert, no BOS-giant hardcoding; width `0` is allowed where a pathway skips site $l$).
2. An **adaptive block-routing schedule** partitioning $\{0, \dots, L-1\}$ into contiguous blocks $\mathcal{B}_0, \dots, \mathcal{B}_{M-1}$, each with a linear router $R_m \in \mathbb{R}^{E \times d}$.
3. A **curve-miss removal hierarchy** $\mathcal{H} = \{(e, x_{\text{miss}}(e))\}$ ordering whole experts (and neurons) by held-out curve-simplification error $x$, plus optional multi-level weight corrections $\Delta W^{\text{down}}$ absorbed via backpropagation.
4. A **starting-state-neutral** single-file `.mummu` artifact containing all experts with **no baked-in active-expert preference** — auto-tuning from all-on, all-off, or any partial mask must converge to the same active configuration for a given machine and intelligence budget.

---

## 2. Stage 1 — Convergence-Driven Streaming Trace & Zero-Probe Backprop

Instead of fixing a passage count or a hardcoded 75%/25% split, AESB streams a **mixed calibration corpus** (prose + code + math/QA) in small batches $b = 1, 2, \dots$ (e.g., 8–16 passages per batch), plus a separate precision-sized validation stream $\mathcal{V}$ used strictly for early stopping and held-out curve-miss evaluation.

### 2.1 Zero-Probe Sensitivity
For each passage $p$ in batch $b$, attach a differentiable zero tensor $z_l = \mathbf{0}$ to every site's post-activation firing $f_l$:

$$\tilde{f}_l = f_l + z_l, \qquad \gamma_{l,i,s} = \left.\frac{\partial \mathcal{L}(p)}{\partial z_{l,i,s}}\right|_{z_l = 0} = \frac{\partial \mathcal{L}(p)}{\partial f_{l,i,s}}$$

where $\mathcal{L}(p)$ is the task objective (`NextToken` log-likelihood for causal LMs, `Readout` ranking loss for encoders/embedders/rerankers, transcript/acoustic loss for Whisper/Kokoro). Define each neuron's per-token **backpropagated importance**:

$$I_{l,i,s} = \left|f_{l,i,s} \cdot \gamma_{l,i,s}\right|$$

### 2.2 Streaming Sufficient Statistics ($O(N \cdot d)$ Memory)
For each neuron $(l, i)$ and each candidate block-entry normalized hidden state $\hat{x}_{l_0, s} = x_{l_0, s} / \|x_{l_0, s}\|_2$ (starting with $l_0 = l$, and tracked at ancestor layers as needed for adaptive block boundaries):

$$\mu_{l,i} \leftarrow \mu_{l,i} + \sum_{s \in b} I_{l,i,s} \, \sigma_{l,i,s} \, \hat{x}_{l_0, s} \in \mathbb{R}^d, \qquad S_{l,i} \leftarrow S_{l,i} + \sum_{s \in b} I_{l,i,s}$$

where $\sigma_{l,i,s} = +1$ for one-sided gated activations (SiLU/GeGLU) and $\sigma_{l,i,s} = \text{sign}(u_{l,i,s})$ for symmetric ungated activations so antipodal firings do not cancel.

From $(\mu_{l,i}, S_{l,i})$, derive:
- **Mean active input direction:** $\bar{x}_{l,i} = \mu_{l,i} / \|\mu_{l,i}\|_2 \in S^{d-1}$
- **Angular concentration (von Mises–Fisher resultant length):** $\kappa_{l,i} = \|\mu_{l,i}\|_2 / S_{l,i} \in [0, 1]$

### 2.3 Natural Convergence Stop
After each batch $b$, compute the median angular drift across active neurons:

$$\delta^{(b)} = \operatorname{median}_{l,i} \arccos\!\left(\operatorname{clip}\!\left(\langle \bar{x}_{l,i}^{(b)}, \bar{x}_{l,i}^{(b-1)} \rangle, -1, 1\right)\right)$$

Stop streaming once $\delta^{(b)} < \epsilon_{\theta}$ and the tentative expert assignment flip rate falls below $\epsilon_{\text{flip}}$ (e.g., $< 0.2\%$) for two consecutive batches.

---

## 3. Stage 2 — $N$-Dimensional Spline / Curve Paths & Fine-Grained Grouping

### 3.1 Norm-Aware Pathway Graph (with Residual Skip Hops)
Because a neuron's output $f_{l,i,s} w^{\text{down}}_{l,i}$ persists in the residual stream across subsequent layers, AESB builds a directed weighted DAG $\mathcal{G} = (V, E_{\text{path}})$ over all neurons across layers $l_1 < l_2$:

1. For neuron $i$ at layer $l_1$ and neuron $j$ at layer $l_2 > l_1$ (allowing both adjacent $l_2 = l_1 + 1$ and residual skip hops $l_2 \in \{l_1 + 2, \dots, \min(L-1, l_1 + H_{\max})\}$), compute the **norm-aware leaving-to-entering directional alignment**:
   $$c(l_1, i \to l_2, j) = \max\!\left(\left|\left\langle \widehat{w^{\text{down}}_{l_1,i} \odot \gamma^{\text{norm}}_{l_2}},\; \hat{w}^{\text{gate}}_{l_2,j} \right\rangle\right|,\; \left|\left\langle \widehat{w^{\text{down}}_{l_1,i} \odot \gamma^{\text{norm}}_{l_2}},\; \hat{w}^{\text{up}}_{l_2,j} \right\rangle\right|\right)$$
   where $\gamma^{\text{norm}}_{l_2}$ is layer $l_2$'s pre-FFN norm gain vector (if present; $\mathbf{1}$ otherwise), and direction-only normalization prevents high-norm hubs from capturing all paths.
2. Weight edges by neuron importance $(S_{l_1,i}, S_{l_2,j})$ and trace maximal-alignment chains $P = ((l_0, i_0), (l_1, i_1), \dots, (l_{m-1}, i_{m-1}))$ forward and backward from every neuron, deduplicating identical chains. Each chain $P$ is a **neural pathway** with non-uniform knot positions $t_k = l_k$.

### 3.2 $N$-Dimensional Residual-Subspace Curve Representation
For each pathway $P = \{(t_k, i_k)\}_{k=0}^{m-1}$:

1. **Adaptive subspace dimension $D$:** Form the weighted matrix of output write vectors $W_P = [S_{l_k, i_k}\, w^{\text{down}}_{l_k, i_k}]_{k=0}^{m-1} \in \mathbb{R}^{d \times m}$ (augmented with the active input directions $\bar{x}_{l_k, i_k}$). Compute its thin SVD $W_P = U_P \Sigma_P V_P^\top$ and choose $D$ automatically as the smallest rank capturing $\ge (1 - \tau)$ of pathway energy (or minimizing held-out curve miss). *(Scalar height $f_{i,s}\|w^{\text{down}}_i\|_2$ is the $D = 1$ special case.)*
2. **Control points:** On token $s$, neuron $i_k$ defines the $D$-dimensional control point
   $$\mathbf{p}_k(s) = U_{P, :D}^\top \left(f_{l_k, i_k, s} \, w^{\text{down}}_{l_k, i_k}\right) \in \mathbb{R}^D$$
3. **Entering and leaving $N$-D angles (tangents):** At each control point $k$, the curve carries separate **$D$-dimensional entering and leaving tangents** $\mathbf{m}_k^{\text{in}}(s), \mathbf{m}_k^{\text{out}}(s) \in \mathbb{R}^D$, parameterized as linear/ridge maps over local input-angle and neighboring-point features $\phi_k(s)$:
   $$\mathbf{m}_k^{\text{in}}(s) = \Theta_k^{\text{in}} \phi_k(s), \qquad \mathbf{m}_k^{\text{out}}(s) = \Theta_k^{\text{out}} \phi_k(s)$$
4. **Pluggable curve family $\mathcal{C}$:** Between consecutive knots $t_k < t_{k+1}$ ($\Delta t_k = t_{k+1} - t_k$, normalized $\tau = (t - t_k)/\Delta t_k \in [0, 1]$), evaluate $\mathbf{c}(\tau) \in \mathbb{R}^D$ using whichever curve family wins empirically on held-out path-fit error and downstream ARC/MMLU:
   - **Cubic Hermite / Catmull-Rom (default baseline):**
     $$\mathbf{c}(\tau) = h_{00}(\tau)\mathbf{p}_k + h_{10}(\tau)\Delta t_k \mathbf{m}_k^{\text{out}} + h_{01}(\tau)\mathbf{p}_{k+1} + h_{11}(\tau)\Delta t_k \mathbf{m}_{k+1}^{\text{in}}$$
   - **Quadratic B-spline / Bézier** (lower parameter count on noisy paths)
   - **Piecewise polynomial / Chebyshev** (multi-knot spans)
   - **NURBS / importance-weighted rational spline** (weighting control points directly by $I_{l_k, i_k, s}$)
   - **General best-fit parametric curve** (least-squares / ridge basis)

### 3.3 Fine-Grained Expert Grouping (Pathways + $N$-D Angles + Routability)
1. **Affinity graph:** Combine pathway co-membership (weighted by curve-fit fidelity and backpropagated importance $S$) with within-layer $N$-D angle similarity $\langle \bar{x}_{l,i}, \bar{x}_{l,j} \rangle$ and tangent similarity $\langle \Theta_i, \Theta_j \rangle$.
2. **Natural expert count $E$:** Discover the natural number of fine-grained clusters $E$ via community detection / hierarchical clustering on the affinity graph (no hardcoded $E = 16$). Experts may have **width `0`** in layers that their pathways skip.
3. **Router-coupled differentiable refinement (early-stopped on validation $\mathcal{V}$):**
   Initialize soft assignment logits $Z \in \mathbb{R}^{N \times E}$ from the cluster labels; set $A = \text{softmax}(Z, \text{dim}=1)$. For each expert $e$ in block $b$, form its closed-form linear router prototype:
   $$r_{b,e} = \frac{\sum_{(l,i) \in b} A_{l,i,e} \, \mu_{l,i}}{\left\|\sum_{(l,i) \in b} A_{l,i,e} \, \mu_{l,i}\right\|_2}$$
   Optimize $Z$ with Adam to minimize:
   $$\mathcal{L}_{\text{group}} = \mathcal{L}_{\text{route-top-}k}(A, r) + \lambda_{\text{cone}} \mathcal{L}_{\text{cone}}(A, r) + \lambda_{\text{path}} \mathcal{L}_{\text{path}}(A, \mathcal{G})$$
   - $\mathcal{L}_{\text{route-top-}k}$: fraction of token importance $I_{l,i,s}$ left outside the **router-predicted** top-$k$ experts (scored by $\hat{x}_{l_0,s} \cdot r_{b,e}$), closing the oracle-vs-router gap.
   - $\mathcal{L}_{\text{cone}} = -\sum_{l,i,e} A_{l,i,e} S_{l,i} \langle \bar{x}_{l,i}, r_{b,e} \rangle$: keeps each expert's input cone tight and linearly separable.
   - $\mathcal{L}_{\text{path}}$: pulls spline-connected neurons across layers into the same expert path $e$.
   Stop when held-out router-predicted outside-importance on $\mathcal{V}$ stops improving, keeping the best $Z$.
4. **Power-of-2 / sum-of-two-powers-of-2 width snapping:** Discretize $Z$ per layer and snap each non-zero expert width $w_{l,e}$ to the nearest $2^a$ or $2^a + 2^b$ ($\ge 2$, no upper cap) preserving $\sum_e w_{l,e} = U_l$.
5. **Optional native MoE re-splitting:** For models that are already MoE (e.g. OLMoE, Qwen3-MoE), AESB may optionally run Stages 1–2 inside each layer (or within coarse native experts) to re-split coarse experts into finer-grained power-of-2 experts.

---

## 4. Stage 3 — Adaptive Block Routers, Curve-Guided Fine-Tuning & Starting-State Neutrality

### 4.1 Adaptive `expert_route_block` Selection & Router Fit
Instead of hardcoding per-layer ($B=1$) or whole-model ($B=L$) routing:
1. Start block $m$ at layer $l_0 = 0$.
2. For each subsequent layer $l > l_0$, fit a closed-form ridge router $R_m$ on $\hat{x}_{l_0, s}$ predicting centered log L2 expert output norms at layer $l$, and measure router-predicted importance capture on $\mathcal{V}$ relative to a local router on $\hat{x}_{l, s}$.
3. Keep layer $l$ in block $m$ while the predictability gap stays below tolerance $\epsilon_{\text{block}}$ (enabling multi-layer prefetching and amortized routing); once it exceeds $\epsilon_{\text{block}}$, close block $m$ and start block $m+1$ at layer $l$.
4. Refit each block's final router $R_m \in \mathbb{R}^{E \times d}$ via ridge regression over all layers in block $m$, warm-started from $r_{m,e}$.

### 4.2 Whole-Expert Curve Simplification (Path Splines with Gap Refitting)
To build the **curve-miss removal hierarchy** $\mathcal{H}$ across whole fine-grained experts:
1. For each candidate expert $e$ (or neuron) and every pathway $P$ passing through it, temporarily remove its control point(s) from $P$.
2. **Gap refitting:** Refit the entering and leaving $N$-D tangents $\mathbf{m}^{\text{out}}_{k_-}, \mathbf{m}^{\text{in}}_{k_+}$ at the nearest **surviving** control points $(t_{k_-}, t_{k_+})$ spanning the entire gap (including adjacent already-removed points, so removals never artificially block their neighbors).
3. Compute the held-out relative curve miss on $\mathcal{V}$ over the affected span:
   $$\text{miss}_P(e) = \frac{\sum_{s \in \mathcal{V}} \sum_{k \in \text{span}} \left\|\tilde{\mathbf{c}}_P(t_k; s) - \mathbf{p}_k(s)\right\|_2^2}{\sum_{s \in \mathcal{V}} \sum_{k \in \text{span}} \left\|\mathbf{p}_k(s)\right\|_2^2}$$
4. Define the expert's curve miss as its **worst-case miss across all pathways through it**: $x_{\text{miss}}(e) = \max_{P \ni e} \text{miss}_P(e)$ (no per-layer caps or target removal counts). Iteratively record experts from smallest $x_{\text{miss}}$ upward to form the nested hierarchy $\mathcal{H}$.

### 4.3 Multi-Level Fine-Tuning / Weight Correction (`adjust.rs`)
To ensure the model stays sharp across *every* sparsity level the runtime auto-tuner may pick:
1. Sample active-expert masks $M(x)$ across multiple thresholds $x$ along the curve-miss hierarchy $\mathcal{H}$.
2. Optimize surviving `down` weights (or full expert weights) against the unmodified teacher $\mathcal{M}$ using:
   $$\mathcal{L}_{\text{adj}} = \mathbb{E}_{x \sim \mathcal{H}}\!\left[\operatorname{KL}\!\left(p_{\mathcal{M}} \,\|\, p_{\text{moe}}(M(x))\right) + \frac{1}{L}\sum_{l=0}^{L-1} \frac{\|h^{\text{moe}}_l(M(x)) - h^{\mathcal{M}}_l\|_2^2}{\|h^{\mathcal{M}}_l\|_2^2}\right]$$
   early-stopped on held-out KL over $\mathcal{V}$, keeping the best checkpoint.
3. Empirically compare **one shared multi-level weight set** vs. **lightweight per-level correction deltas** stored in `.mummu`.
4. **Starting-state neutrality:** Store all experts unscaled with `expert_selection_only = true` (weight `1.0` per active expert) and **no baked-in active-expert preference**.

---

## 5. Stage 4 — Direct Single-File `.mummu` Emission

Write a single self-contained `model.mummu` file with **zero model-specific code or `header.gguf` dependency**:

1. **Fixed Binary Header + Native Graph/Topology Manifest:** Architecture-agnostic Mummu graph blocks, generalized $N$-D `Role::Lookup` tables, tokenizer block, adaptive `expert_route_block` schedule, `expert_feed_forward_lengths`, curve-miss hierarchy $\mathcal{H}$, and optional multi-level `adjust` correction deltas.
2. **Precision-Preserving Tiers:** Store only the source's native precision plus *lower* precision tiers (never redundant up-cast `f16`/`f32` blobs for Q4/Q8 sources). Copy untrained `gate`/`up` rows bit-exact; re-quantize `down` only where regrouping cuts quantized blocks, picking the smallest passing type.
3. **Buddy-Packed Zero-Copy `mmap` Payload:** Permute units once into expert order at their true $2^a$ / $2^a + 2^b$ widths (zero padding, no runtime index table) and pack experts by size onto 64B cache-line / 4 KiB page boundaries for direct `mmap` into RAM/VRAM.

---

## 6. Stage 5 — Intelligence-at-Sparsity Verification

Measure sparsity $S$ by **fraction of FFN neurons (or active FFN bytes) turned off**, never raw expert count. Evaluate strictly on task intelligence (full 17,590-question ARC-Easy + ARC-Challenge + MMLU with bidirectional flips; retrieval Top-1/MRR; Whisper / Kokoro-via-Whisper WER):

- **Pass ("Good"):** $\ge 97\%$ of original intelligence at $S_{\text{knee}} > S_{\min}$ (past hardware speed break-even vs. the unmodified dense model, typically $S_{\min} \approx 35\text{–}50\%$), plus $\ge 97\%$ all-on fidelity.
- **Target ("Great"):** $\ge 97\%$ intelligence at $\ge 50\%$ FFN neurons off, and strictly smarter than the next smaller dense model at $\ge 75\%$ off.
