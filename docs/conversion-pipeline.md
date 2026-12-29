# Mummu Model Conversion Pipeline & AESB

Mummu is an MIT-licensed local AI runner dedicated exclusively to **Mixture-of-Experts (MoE)** models and its `.mummu` artifact format. Every feed-forward layer executed by the runtime must be routed across experts; dense checkpoints are refused at load time (`crates/mummu/src/onboard/mixture.rs`) and must first pass through the conversion pipeline (`crates/mummu/src/convert/`).

This document describes the end-to-end model conversion pipeline and its core grouping algorithm: **Angle-Encoded Spline Paths with Backpropagation (AESB)**.

---

## 1. Pipeline Overview

Converting a dense model into a routed MoE model follows five stages:

```mermaid
flowchart TD
    A["Source Checkpoint<br/>(GGUF / Safetensors / PyTorch)"] --> B["Stage 1: Trace & Backprop Sensitivity<br/>(convert/trace.rs)"]
    B --> C["Stage 2: AESB Grouping<br/>(angles.rs → splines.rs → group.rs → learn.rs)"]
    C --> D["Stage 3: Router Fit & Optional Distillation<br/>(convert/train.rs)"]
    D --> E["Stage 4: Export Layout v3 & .mummu Pack<br/>(convert/write.rs → pack.rs)"]
    E --> F["Stage 5: Question-Based Verification<br/>(convert/judge.rs / rank.rs / whisper.rs)"]
```

### Supported Model Families

Every model family routes through the same `trace::Traced` → `split_traced` (AESB) core, differing only in how it traces activations, computes task gradients, and serializes weights:

| Model Family | Module | Conversion Sites ("Layers") | Backprop Objective | Evaluation Metric |
|---|---|---|---|---|
| **Causal LMs** (Qwen, Gemma, LFM, etc.) | `convert/teacher.rs` | Every Transformer FFN (`gate`/`up`/`down`) | Next-token log-likelihood (`Objective::NextToken`) | Multiple-choice accuracy (ARC-Easy, ARC-Challenge, MMLU) |
| **BERT Encoders** (MiniLM, etc.) | `convert/encoder.rs`, `rank.rs` | Every ungated FFN (`up`/`down` + biases) | Ranking log-softmax (`Objective::Readout`) | Retrieval Top-1 & MRR |
| **Decoder Embedders & Rerankers** (Qwen3) | `convert/teacher.rs`, `rank.rs` | Every Transformer FFN | Ranking log-softmax (`Objective::Readout`) | Retrieval Top-1 & MRR |
| **Speech-to-Text** (Whisper) | `convert/whisper.rs` | Encoder FFNs (`0..enc`) followed by decoder FFNs (`enc..enc+dec`) | Transcript log-likelihood | Word Error Rate (WER) |
| **Text-to-Speech** (Kokoro-82M) | `convert/kokoro.rs` | ALBERT FFN depths (12), conv/deconv channels, directional LSTM units | Waveform / acoustic readout | Whisper-transcribed WER against input text (using converted MoE Whisper) |

> **Runtime Gate (`onboard/mixture.rs`):** Every entry point checks that every feed-forward layer has a router (or follows a block leader's router over matching expert counts) and that router rows are non-degenerate. Native MoE models skip dense-to-MoE splitting and proceed directly to `.mummu` packing.

---

## 2. Stage 1: Tracing & Backpropagated Sensitivity (`convert/trace.rs`)

Before grouping neurons, the converter runs a calibration corpus through the unmodified **teacher** model to record both **what each neuron does** and **how much it moves the model's answers**.

### Sampling Layout

From tokenized calibration text (`ids`), `util::passages` extracts `passages` sequences (default **96**) of length `seq` (default **512**), each prefixed with BOS. For each passage, `at` random non-BOS token positions (default **128**) are sampled. By default, **every 4th passage** (`i % 4 == 3`) is held out for validation (`held`), while the remaining 75% form the fitting set (`fit`).

For every neuron $i$ across all $L$ layers (total $N = \sum_{l=0}^{L-1} U_l$ neurons), `trace_with` records:

- **`fit`, `held`** — post-activation neuron firings $f_{i,s}$ on fit and held-out tokens.
- **`first`** — mean absolute firing on passage-initial (BOS) tokens.
- **`down`** — L2 norm of each neuron's output weight column, $\|w^{\text{down}}_i\|_2$.
- **Input geometry (for angle encoding):**
  - `gate_fit`, `gate_held` — gate pre-activations $g_{i,s} = x_{l,s} \cdot w^{\text{gate}}_i$.
  - `up_fit`, `up_held` — up pre-activations $u_{i,s} = x_{l,s} \cdot w^{\text{up}}_i$.
  - `xlen_fit`, `xlen_held` — L2 norm of the normed input hidden state $\|x_{l,s}\|_2$ per layer and token.
  - `gate_len`, `up_len` — L2 norms $\|w^{\text{gate}}_i\|_2$ and $\|w^{\text{up}}_i\|_2$ per neuron.

### Zero-Probe Backpropagation (`Probe`)

When `plan.backprop` is enabled (the default), a second autodiff pass attaches a differentiable zero tensor $z_l = 0$ to every layer's FFN firing via `Watch::nudge`:

$$\tilde{f}_l = f_l + z_l, \qquad \left.\frac{\partial \mathcal{L}}{\partial z_l}\right|_{z_l = 0} = \frac{\partial \mathcal{L}}{\partial f_l}$$

This yields per-neuron, per-token answer sensitivity `gfit` and `gheld` without altering the forward pass:

- **`Objective::NextToken`:** Computes the gradient of next-token log-likelihood at the final hidden state in **64-position chunks** (avoiding full-sequence `[t, vocab]` OOM), then backpropagates through the entire body in one pass.
- **`Objective::Readout`:** When the model implements `embed_ids` and `one_layer`, gradients are computed **one layer at a time** (activation checkpointing): forward states between layers are stored without a graph, then each layer is re-run with a graph in reverse order so peak GPU memory holds only one layer's autodiff graph.

Memory pools are explicitly returned after each passage (`backend::return_memory`), and `Traced::save` / `Traced::load` (`TRACE_ONLY=1`) allow tracing and grouping to run in separate processes on memory-constrained GPUs.

---

## 3. Stage 2: Angle-Encoded Spline Paths with Backpropagation (AESB)

AESB partitions each layer's neurons into:
1. One **always-on shared expert** (`group::ALWAYS = -1`, width `core`), and
2. $E$ **routed expert paths** (`0..E`) spanning all layers, such that expert $e$ in layer $l$ connects to expert $e$ in every other layer along coherent computational paths.

```mermaid
flowchart LR
    T["Traced Activations +<br/>Backprop Gradients"] --> FG["1. Pin BOS Giants<br/>& Initial Firing Groups<br/>(group::by_firing)"]
    T --> AE["2. 3D Angle Encoding +<br/>Chain-Rule Grad Weights<br/>(angles::with_angles)"]
    AE --> SP["3. Gradient-Weighted<br/>Sparse Spline OMP<br/>(splines::Patterns)"]
    FG --> BS["4. Regroup Along<br/>Bidirectional Splines<br/>(group::by_splines)"]
    SP --> BS
    BS --> LN["5. Backprop Grouping<br/>Refinement (Adam)<br/>(learn::learn)"]
    LN --> G["Final Neuron Assignment<br/>group[layer][neuron]"]
```

### 3.1 First-Token Giants & Initial Firing Grouping (`group::by_firing`)

First, AESB identifies **first-token giants** (`never`): any neuron whose mean absolute BOS firing exceeds $4\times$ its RMS firing across fit tokens:

$$\text{first}_i > 4 \cdot \sqrt{\frac{1}{T_{\text{fit}}} \sum_{s=1}^{T_{\text{fit}}} f_{i,s}^2}$$

Left to a router, missing a first-token giant corrupts the passage's initial hidden state and every subsequent token via attention. These neurons are therefore **never** used as spline helpers for other neurons and are pinned first into the always-on shared expert (`ALWAYS`).

Remaining `core` slots (default `Plan::for_width(inter)`: $E = 16$, `core` $\ge \text{inter}/8$ rounded to a multiple of 16 so $(U_l - \text{core})$ divides cleanly) are filled by neuron **strength**—mean squared output contribution $\frac{1}{T}\sum_s (|f_{i,s}| \|w^{\text{down}}_i\|_2)^2$ (or L1 mean via `CORE_BY=l1`).

The remaining routed neurons are assigned to $E$ equal-width paths via up to 12 iterations of balanced spherical k-means over unit-normalized firing profiles $|f_{i,s}| \|w^{\text{down}}_i\|_2$, stopping when fewer than 0.2% of neurons move.

### 3.2 Angle Encoding & Chain-Rule Sensitivity (`angles::with_angles`)

Matching neurons by scalar firing alone misses *why* they fired—two neurons can activate on overlapping tokens while reading orthogonal subspaces of the residual stream. AESB expands every neuron's 1D trace over $T$ tokens into a **3-block ($3T$-dimensional) representation**:

| Block | Token Slice | Feature Definition | Weight |
|---|---|---|---|
| **0: Scaled Firing** | $[0, T)$ | $v^{(0)}_{i,s} = f_{i,s} \cdot \|w^{\text{down}}_i\|_2$ | $w_0 = 1.0$ |
| **1: Gate Angle of Attack** | $[T, 2T)$ | $v^{(1)}_{i,s} = \cos\theta^{\text{gate}}_{i,s} = \dfrac{g_{i,s}}{\|x_{l,s}\|_2 \, \|w^{\text{gate}}_i\|_2}$ | $w_1 = \alpha$ (`plan.angles`, default `1.0`) |
| **2: Up Angle of Attack** | $[2T, 3T)$ | $v^{(2)}_{i,s} = \cos\theta^{\text{up}}_{i,s} = \dfrac{u_{i,s}}{\|x_{l,s}\|_2 \, \|w^{\text{up}}_i\|_2}$ | $w_2 = \alpha$ (`plan.angles`, default `1.0`) |

Each block is L2-normalized per neuron and scaled by $w_b$. Setting `ANGLES=0` disables angle encoding and falls back to 1D firing splines.

When `plan.backprop` is enabled, the backpropagated firing gradient $\gamma_{i,s} = \frac{\partial \mathcal{L}}{\partial f_{i,s}}$ is propagated through the neuron's own gate/activation to produce matching sensitivity weights for all three blocks:

- **Firing block:**
  $$m^{(0)}_{i,s} = \left|\gamma_{i,s}\right|$$
- **Gated FFN** ($f_{i,s} = \sigma(g_{i,s}) \cdot u_{i,s}$, where $\sigma \in \{\text{SiLU}, \text{GELU}, \text{GELU-tanh}, \text{Tanh}, \text{Linear}\}$):
  $$m^{(1)}_{i,s} = \left|\gamma_{i,s} \cdot u_{i,s} \cdot \sigma'(g_{i,s})\right| \cdot \|x_{l,s}\|_2 \, \|w^{\text{gate}}_i\|_2$$
  $$m^{(2)}_{i,s} = \left|\gamma_{i,s} \cdot \sigma(g_{i,s})\right| \cdot \|x_{l,s}\|_2 \, \|w^{\text{up}}_i\|_2$$
- **Ungated FFN** ($f_{i,s} = \sigma(u_{i,s})$):
  $$m^{(1)}_{i,s} = m^{(2)}_{i,s} = \left|\gamma_{i,s} \cdot \sigma'(u_{i,s})\right| \cdot \|x_{l,s}\|_2 \, \|w^{\text{up}}_i\|_2$$

Each block's sensitivity row is RMS-normalized per neuron ($\sqrt{\frac{1}{T}\sum_s (m^{(b)}_{i,s})^2} = 1$) so all three dimensions contribute on a comparable scale.

### 3.3 Gradient-Weighted Sparse Spline Fitting (`splines::Patterns`)

For every neuron $i \in \{0, \dots, N-1\}$, AESB fits a sparse linear curve expressing neuron $i$'s $3T$-dimensional angle-encoded trajectory as a combination of up to $k$ helper neurons (`plan.helpers`, default **16**) drawn from **any layer** (before, at, or after layer $l$):

1. **Candidate Neighborhood (`Patterns::near`):**
   Pattern rows are stored on the host in `f16` (scaled by $\sqrt{3T_{\text{fit}}}$ to preserve dynamic range) and streamed to the GPU in chunks bounded by `MAX_BUF` (1 GB). For each neuron $i$, the `near` (default **64**) non-giant neurons with the highest absolute cosine similarity $|\langle \hat{v}_i, \hat{v}_j \rangle|$ ($j \ne i$) are selected as candidates.

2. **Weighted Orthogonal Matching Pursuit (`Patterns::fitted` & `curve`):**
   In chunks of `SPLINE_CHUNK` neurons (default **256**), the converter forms the weighted Gram matrix $G = X_w X_w^\top \in \mathbb{R}^{m \times m}$ and target inner products $xy = X_w y_w \in \mathbb{R}^m$, where every token dimension is multiplied by the neuron's backpropagated sensitivity weight $m_{i,s}$.
   
   On the host (parallelized with Rayon), `curve` runs up to `helpers` (16) steps of Orthogonal Matching Pursuit:
   - At each step, pick the remaining open candidate $p$ maximizing squared residual reduction $\frac{r_p^2}{\text{left}_p}$ (skipping collinear candidates with $\text{left}_p \le 10^{-3} G_{p,p}$).
   - Gram-Schmidt orthogonalize $G_{p,\cdot}$ against previously selected rows and update residuals.
   - Back-substitute the resulting upper-triangular system to obtain exact least-squares helper shares $w_{i,j}$.

3. **Held-Out Validation:**
   On the held-out passages (also weighted by `gheld`), AESB computes the fraction of variance explained:
   $$R^2_{\text{held}}(i) = 1 - \frac{\|y^{\text{held}}_i - \sum_j w_{i,j} x^{\text{held}}_j\|_2^2}{\|y^{\text{held}}_i\|_2^2}$$
   and logs the median and 90th-percentile held-out capture across all neurons.

### 3.4 Regrouping Along Spline Paths (`group::by_splines`)

Starting from the initial firing grouping, `by_splines` iteratively reassigns routed neurons across up to **30 turns** (stopping at $<0.2\%$ moved). For each neuron $i$, helper shares are normalized to $\tilde{w}_{i,j} = |w_{i,j}| / \sum_{j'} |w_{i,j'}|$.

Each neuron $i$'s affinity for expert path $e$ accumulates **bidirectional** spline weight plus a small firing tie-breaker:

$$S(i, e) = \underbrace{\sum_{j \in \text{near}(i),\, g_j = e} \tilde{w}_{i,j}}_{\text{helpers of } i \text{ on path } e} + \underbrace{\sum_{j:\, i \in \text{near}(j),\, g_j = e} \tilde{w}_{j,i}}_{\text{neurons } i \text{ helps on path } e} + 0.1 \cdot \text{firing\_sim}(i, e)$$

Each layer's routed neurons are then assigned to equal-width experts via greedy balanced assignment (`balanced`), maximizing $S(i, e)$ subject to per-layer expert capacity.

### 3.5 Backpropagation Grouping Refinement (`learn::learn`)

When `plan.backprop && plan.learn > 0` (default **300 steps**), the spline-grouped assignment is directly optimized by backpropagation so that each token's **gradient-weighted importance** concentrates into as few experts as possible while preserving spline path coherence.

- **Neuron Importance Matrix:** For each layer $l$ and routed neuron $i$, token-level importance is defined as $I_{s,i} = |f_{i,s} \cdot \gamma_{i,s}|$ (stored in `bf16` on device, cast to `f32` at use).
- **Soft Assignment:** Learnable logits $Z \in \mathbb{R}^{N_{\text{routed}} \times E}$ (initialized from the spline grouping) produce soft expert memberships $A = \text{softmax}(Z, \text{dim}=1)$.
- **Expert Importance Share:** For each layer $l$ and token $s$, the normalized importance captured by each expert is $M_l = \text{row\_norm}(I_l A_l)$.
- **Objective Function:**
  $$\mathcal{L}_{\text{group}} = \mathcal{L}_{\text{outside}} + \lambda_b \, \mathcal{L}_{\text{balance}} + \lambda_c \, \mathcal{L}_{\text{coherence}}$$
  - **Outside Importance ($\mathcal{L}_{\text{outside}}$):** Mean fraction of token importance left outside the top-$k$ experts, averaged across $k \in \{2, 4, 8\}$ (or budget-based importance-per-neuron selection across $k \in \{4, 8\}$ when ragged expert widths are enabled).
  - **Balance ($\mathcal{L}_{\text{balance}}$):** $\frac{1}{L_{\text{act}}}\sum_l \text{mean}_e \left(\frac{\sum_i A_{l,i,e}}{\text{cap}_l} - 1\right)^2$.
  - **Spline Coherence ($\mathcal{L}_{\text{coherence}}$):** Weighted squared L2 distance between soft assignments of spline-linked pairs $(i, j)$ across all layers:
    $$\mathcal{L}_{\text{coherence}} = \frac{\sum_{(i,j)} \tilde{w}_{i,j} \|A_i - A_j\|_2^2}{\sum_{(i,j)} \tilde{w}_{i,j}}$$

`Z` is updated with Adam ($\beta_1 = 0.9, \beta_2 = 0.999$) while tracking held-out importance outside the top-4 hard experts. After optimization, `Z` is discretized into hard assignments (`balanced`), and in ragged mode (`fill_min` + `pow2_widths`) expert widths are snapped to powers of two or sums of two powers of two (minimum `LEARN_MIN`, default 2) for clean hardware packing, folding any small remainder into `ALWAYS`.

---

## 4. Stage 3: Router Fit & Joint Distillation (`convert/train.rs`)

Given `group[layer][neuron]`, `Moe::new` slices each dense layer's `gate`, `up`, and `down` matrices into:
- Shared expert weights `[core, width]` (padded to a multiple of 8 for 16-byte alignment),
- Routed expert banks `[E, h, width]` (ragged experts zero-padded to the widest expert $h$), and
- Block routers `[E, width]`—one router every `block` layers (`expert_route_block`, defaulting to `m.layers()` so a single routing choice selects a path across the entire model).

### Least-Squares Router Initialization (`train::fit_router`)

Before any gradient step (and sufficient on its own for `INIT_ONLY` / untrained layout v3 exports), `fit_router` fits each block's router in closed form via ridge regression ($\lambda = 10^{-2}$):

- **Inputs:** Normed hidden states $x$ entering the first layer of block $b$.
- **Targets:** Centered log L2 output norm of each expert path summed across all layers in block $b$:
  $$y_{s,e} = \log\!\left(\max\!\left(10^{-6},\, \sum_{l \in \text{block } b} \|y^{(l)}_{s,e}\|_2\right)\right) - \frac{1}{E}\sum_{e'} \log(\dots)$$

### Optional Joint Autodiff Distillation (`train::step`)

When further recovery at low active expert counts $k$ is desired, `convert-train` jointly trains the routers and expert FFN weights against the frozen dense teacher:

- **Routing:** Top-$k$ selection is detached (`no_grad`), with softmax weights applied over the $k$ chosen experts. During training, all experts compute gradients, but only the $k$ chosen experts contribute to the forward output.
- **Composite Loss:**
  $$\mathcal{L} = \underbrace{\text{KL}\!\left(p_{\text{teacher}} \,\|\, p_{\text{moe}}\right)}_{\text{chunked 64 tokens at a time}} + \underbrace{\frac{1}{L}\sum_{l=0}^{L-1} \frac{\|h^{\text{moe}}_l - h^{\text{teacher}}_l\|_2^2}{\|h^{\text{teacher}}_l\|_2^2}}_{\text{per-layer state shape loss}} + \lambda_{\text{bal}} \sum_{\text{blocks}} \frac{E}{k} \sum_{e=1}^E \text{share}_e \cdot \bar{p}_e$$
- **Optimization (`Schedule` defaults):** 4,000 steps, Adam ($\beta_1 = 0.9, \beta_2 = 0.99$, global norm clip `1.0`), cosine decay to 5% with 100-step linear warmup, expert LR `3e-5`, router LR `1e-3`, balance weight `0.01`. Optimizer moments automatically store in `bf16` when parameter f32 size exceeds 1 GiB.
- **Staged Training & Rescaling:** Checkpoints save to `going/`, `best/` (gated on `MMLU-stop` every `JUDGE_EVERY` steps), and `final/`. `START_FROM` + `TRAINED_K` rescale expert `down` weights by $k_{\text{new}} / k_{\text{trained}}$ for staged reductions in active experts.

---

## 5. Stage 4: Direct Conversion, Layout v3 & `.mummu` Pack (`convert/write.rs`, `pack.rs`)

### Direct Conversion & All-On Design Rules

Mummu's conversion pipeline follows a strict **direct-conversion** policy:

1. **Preserve Source Precision:** Every tensor keeps its source type (`bf16`/`f16`/`f32` sources stay in their native float type; quantized `Q4_K`/`Q6_K` `gate` and `up` rows are copied byte-for-byte without re-quantizing).
2. **Smallest Passing `down` Type (3% Question Rule):** Only where neuron regrouping cuts across quantized blocks (`ffn_down` in `Q4_K`/`Q6_K` sources) is re-quantization needed. The pipeline evaluates `down` types from smallest upward—`Q4_0`, `Q5_0` (with error-minimizing `make_qx_quants` search and per-layer mixes via `DOWN_LAYERS`), and `Q8_0`—and selects the **smallest file** whose all-on answers keep **$\ge 97\%$ of the original model's right answers on every full question set** (17,590 total questions across MMLU-test-full, ARC-Easy-test-full, and ARC-Challenge-test-full), reporting flips in both directions (`right → wrong` and `wrong → right`).
3. **All-On at Conversion, Pruning at Tune Time:** Converted files ship with every expert active (`expert_used_count = expert_count`) and `expert_selection_only = true` (`expert_weights_norm = false`, unscaled `down`, weight `1.0` per chosen expert). With all experts on, the converted model reproduces the dense layer exactly (up to `down` re-quantization). Turning experts or neurons off is delegated to the hardware auto-tuner.
4. **Immutable Output Files:** The writer refuses to overwrite an existing path; every new conversion version gets a distinct filename (e.g., `-v3b`).
5. **Unified Voice & Non-LLM Layout:** Whisper, ALBERT/PL-BERT, and Kokoro conv/LSTM sites use the same `P.ffn_gate_inp` / `*_exps` / `expert_feed_forward_lengths` / `expert_route_block` schema, permuting units once at conversion so experts sit end-to-end at their true widths with no runtime index table.

### Layout v3 MoE GGUF (`convert/write.rs`)

`write` emits a self-contained MoE GGUF (layout v3) preserving every non-FFN tensor and header entry from the source checkpoint:

- **Untrained Gate & Up Rows (Bit-Exact Copy):** `ffn_gate_exps`, `ffn_up_exps`, `ffn_gate_shexp`, and `ffn_up_shexp` copy raw row bytes directly from the source tensor in its native dtype/quantization (refusing modified gate/up weights so source quantization is never degraded).
- **Down Projections:**
  - Float sources (`block_size == 1`): copied directly in the source's float type.
  - Quantized sources: regrouping neurons cuts across quantized blocks along the intermediate axis, so `ffn_down_exps` and `ffn_down_shexp` are re-quantized (default `Q8_0`, or error-minimizing searched `Q4_0`/`Q5_0` via `make_qx_quants`, configurable per layer via `DOWN_LAYERS`). Each expert's down width is rounded to the quantization block size (e.g., 32 for `Q8_0`).
- **Selection-Only Routing (`expert_selection_only = true`):** Down weights are written unscaled and `expert_weights_norm = false`, so every chosen expert is added with weight `1.0`. Turning all $E$ experts on reproduces the original dense FFN exactly (up to `down` re-quantization).
- **Emitted Metadata Keys (`{arch}.*`):**
  - `expert_count`, `expert_used_count`, `expert_route_block`
  - `expert_feed_forward_length` (max width) & `expert_feed_forward_lengths` (per-layer, per-expert exact widths)
  - `expert_shared_count`, `expert_shared_feed_forward_length`
  - `expert_weights_norm = false`, `expert_gating_func = 1`, `expert_selection_only = true`
  - `feed_forward.activation`

### `.mummu` Multi-Precision Pack (`pack.rs`)

On import into the runtime, a MoE checkpoint (converted or native) is packed once into a `<model>.mummu/` directory:

- `manifest.json` — format version (`PACK_VERSION = 1`), source metadata, per-tensor roles, shapes, and `{values, scales}` byte offsets per precision.
- `header.gguf` — metadata and tensor table only (zero payload), reusing existing config and tokenizer parsers.
- `q2.bin`, `q4.bin`, `q8.bin`, `f16.bin`, `f32.bin` — contiguous per-precision blobs stored in Burn's canonical `TensorData::quantized` layout (block-32 symmetric scales for `Q4`/`Q8`; input-axis `KBLOCK` scales for ternary `Q2`), pre-transposed to `[in, out]` and split into per-expert members so the heterogeneous scheduler can tier individual experts across GPUs and CPU via zero-copy reads.

---

## 6. Stage 5: Evaluation & Path Splines Pruning

### Question-Driven Judging (`convert/judge.rs`)

Converted models are evaluated strictly on task questions—never perplexity or token-gap metrics alone (which can hide broken models):

- **Causal LMs:** Multiple-choice benchmarks in the model's native chat template—1,200-question screening sets followed by the full 17,590-question test suites (MMLU-test-full: 14,042; ARC-Easy-test-full: 2,376; ARC-Challenge-test-full: 1,172). Pass criterion: $\ge 97\%$ of the original model's right answers on each set, with bidirectional flip counts reported. When comparing against `llama.cpp`, compare against its `f32`/`f16` path rather than Q4 CPU (which adds 8-bit activation rounding noise on outlier rows).
- **Search / Retrieval:** Top-1 accuracy and MRR on question-derived retrieval sets (`convert-rank-judge`).
- **Whisper:** Word Error Rate (WER) on LibriSpeech `test-clean` (`convert-whisper-judge`).
- **Kokoro TTS:** End-to-end WER of the converted MoE Whisper's transcript of Kokoro's synthesized audio against the original input text.

### Post-Conversion Path Splines (`docs/path-splines.md`, `tools/path-splines/paths.py`)

While **conversion-time AESB** uses 3D angle-encoded splines + backpropagation to *group* dense neurons into cross-layer expert paths (producing an all-on MoE checkpoint), **Path Splines** is the companion method for *simplifying/pruning* neurons and experts during hardware auto-tuning:

- **One Spline Per Path:** Each spline is a chain of neurons running from the first layer to the last (one neuron per layer, linked by weight-direction alignment rather than magnitude). Each neuron is a point on the spline whose height on a given token is its output contribution.
- **Simplification via Entering & Leaving Angles:** Removing a neuron removes its point from every spline passing through it and adjusts the **entering and leaving angles** at its neighboring points—with as many input-dependent angular dimensions as needed—so the simplified Catmull-Rom curve still passes where the removed point was. Backpropagation against the unpruned model stands in for (and ultimately absorbs) the angle adjustment into weights.
- **The One Rule:** A removal is kept **only if every spline through that neuron stays within $x\%$ of its original curve on held-out tokens**. There are **no per-layer limits** and **no target removal counts**—the number of removed neurons/experts is an outcome of the fit threshold $x$, not a target.
- **Always-On Protected:** The shared always-on expert is never pruned.

---

## 7. CLI Entrypoints & Environment Controls

All pipeline stages are exposed as runnable Cargo examples in `crates/mummu/examples/`:

| Stage | Example Binary | Typical Invocation |
|---|---|---|
| Split (AESB) | `convert-split` | `convert-split <src.gguf> <tokens.npy> <group.bin> [cpu\|cuda] [passages]` |
| Train / Router Fit | `convert-train` | `convert-train <src.gguf> <group.bin> <text.npy> <qa.npy> <out_dir> <steps> [k] [block]` |
| Write Layout v3 | `convert-write` | `convert-write <src.gguf> <group.bin> <moe_dir> <out.gguf> [k] [block]` |
| Judge | `convert-judge` | `convert-judge <src.gguf> <questions.json> [<group.bin> <moe_dir> [k] [block]]` |
| Search / Rank | `convert-rank-split`, `convert-search-write`, `convert-rank-judge` | Encoder, embedder, and reranker conversion & MRR judging |
| Whisper / Kokoro | `convert-whisper-{split,write,judge}`, `convert-kokoro-{split,write,check}` | Speech-to-text and TTS conversion pipelines |

### Key Environment Knobs

- **AESB / Split:** `EXPERTS`, `CORE`, `ANGLES` (default `1.0`; `0` disables angle encoding), `BACKPROP` (`0` disables sensitivity weighting), `SPLINES` (`0` skips spline regrouping), `LEARN` (default `300` backprop grouping steps), `CORE_BY=l1`, `LEARN_MIN` (default `2`), `SPLINE_CHUNK` (default `256`), `TRACE_ONLY=1`.
- **Memory & Precision:** `CONVERT_WEIGHTS=bf16`, `CONVERT_MATMUL=bf16`, `DOWN_LAYERS=q8_0,q5_0,...`.
- **Training & Judging:** `INIT_ONLY=1`, `START_FROM=<dir>`, `TRAINED_K=<k>`, `MINUTES=<m>`, `QUESTIONS=<json>`, `JUDGE_EVERY=<n>`, `FILE=<v3.gguf>`, `ORACLE=neuron|budget|expert`.
