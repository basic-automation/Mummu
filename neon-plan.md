# Neon Plan — Mummu End-to-End Architecture & Roadmap

> Living plan starting from the beginning (model conversion & `.mummu` format) and working through to the end (MoE-only `.mummu` runner beating Strata and llama.cpp).

---

## Core Thesis

Mummu is an MIT-licensed local AI runner built around four strict principles:
1. **MoE-only runtime:** Every feed-forward layer executed by Mummu must be routed across experts. Dense models are refused at load time and must be converted first.
2. **`.mummu`-only runtime format:** Every model (whether originally dense or natively MoE) is converted/packed into the proprietary `.mummu` format before serving, enabling per-expert multi-precision tiering, zero-copy device placement, and hardware-tuned execution.
3. **Strip model-specific code and generalize into Mummu:** During import/conversion, any model-specific code, architecture hacks, or bespoke runtime paths are stripped from the model and generalized into composable Mummu graph primitives or auto-tune options that **any** model can utilize to improve.
4. **Intelligence — not byte-for-byte agreement — is the guiding benchmark:** Models are judged on real task intelligence (ARC, MMLU, retrieval MRR, speech WER), never bit-for-bit parity with `llama.cpp` or reference runtimes.

---

## Part 1: Model Conversion Pipeline (Dense → MoE → `.mummu`)

*Current status: Part 1 (Converter / Importer — feature-gated inside `mummu`, e.g. `mummu convert`) locked; moving to Part 2 (MoE-Only `.mummu` Runner & Auto-Tuner).*

### 1.1 Stage 1 — Convergence-Driven Streaming Trace & Zero-Probe Backprop
- **Mixed calibration stream (no hardcoded 96-passage or 75%/25% split):** Stream a mixed calibration corpus (**prose + code + math/QA**) in small batches (e.g., 8–16 passages per batch) through the unmodified dense teacher with zero-probe autodiff ($z_l = 0$ on every FFN firing) to obtain $I_{i,s} = |f_{i,s} \cdot \gamma_{i,s}|$, so specialist neurons (reasoning, code, formatting) are never under-traced.
- **Compact streaming sufficient statistics ($O(N \cdot d)$ instead of $O(N \cdot 3T)$):** For each neuron $i$ and its block-entry normalized hidden state $\hat{x}_{l_0, s}$:
  - Accumulate $\mu_i = \sum_s I_{i,s} \, \hat{x}_{l_0, s} \in \mathbb{R}^d$, $S_i = \sum_s I_{i,s}$, and `down` norms (sign-aligning $\hat{x}$ by $\text{sign}(u_{i,s})$ for ungated symmetric activations).
  - Derive mean active direction $\bar{x}_i = \mu_i / \|\mu_i\|_2$ and angular concentration $\kappa_i = \|\mu_i\|_2 / S_i \in [0, 1]$ (mean resultant length on $S^{d-1}$).
- **Natural stopping criterion:** Stop streaming once neuron importance and angular directions stabilize (e.g., median angular drift $\arccos\langle \bar{x}_i^{(t)}, \bar{x}_i^{(t-1)} \rangle < \epsilon$ and $< 0.2\%$ of neurons change assignment between batches).
- **Validation as a real control loop:** Keep a small, precision-sized validation stream solely to drive **early stopping and best-checkpoint selection** in grouping (`learn.rs`) and weight correction (`adjust.rs`), never as a log-only constant.

### 1.2 Stage 2 — $N$-Dimensional Spline / Curve Paths & Fine-Grained Expert Grouping (AESB)
*(Full formal specification in [`docs/aesb-algorithm.md`](docs/aesb-algorithm.md).)*
- **Core geometric model:**
  - As input cascades through layers $0 \to 1 \to \dots \to L-1$, trace **non-uniform parametric curves / splines** along neural pathways through the model — **allowing residual skip hops** ($l \to l+2, l+3, \dots$) when a neuron's strongest downstream reader lies several layers ahead, and accounting for inter-layer norm gains $\gamma^{\text{norm}}$.
  - Each neuron on a pathway is a **control point** $\mathbf{p}_k(s) \in \mathbb{R}^D$ directly in the pathway's **$N$-dimensional residual subspace** (with $D$ selected adaptively by explained variance / held-out curve miss; scalar height is the $D = 1$ special case).
  - The curve's **entering and leaving angles/tangents** $\mathbf{m}_k^{\text{in}}, \mathbf{m}_k^{\text{out}} \in \mathbb{R}^D$ encode the neuron's functional properties (input reading geometry, gate/up response, output write direction, and backpropagated sensitivity).
  - Keep the curve family pluggable and empirically benchmarked: **cubic Hermite / Catmull-Rom, quadratic splines, piecewise polynomials, NURBS / importance-weighted rational curves, and general best-fit curves**.
- **Natural fine-grained expert grouping (no hardcoded $E$, no forced `ALWAYS`):**
  - Let expert count $E$ emerge naturally from spline/angle clustering (allowing an expert to have **width `0`** in layers a pathway skips), snapping non-zero expert widths to **powers of 2 or sums of two powers of 2** ($2^a$ or $2^a + 2^b$, min 2 neurons, no upper cap).
  - Do **not** hardcode a BOS-giant heuristic (`first > 4 * RMS`) or force unrelated neurons into a mandatory `ALWAYS` shared expert.
  - Couple grouping to linear routability ($r_e$ prototype directions) and allow AESB to optionally **re-split coarse native MoE experts** (e.g. OLMoE, Qwen3-MoE) into finer-grained power-of-2 experts on import.
- **Open Validation Experiments (before replacing legacy `splines.rs`):**
  1. **Streaming convergence curve:** Measure median $N$-D angular drift and assignment stability across streamed batches on Gemma 3 1B and Qwen3 to set the natural stopping threshold $\epsilon$.
  2. **Purely routed vs. forced `ALWAYS` A/B:** Test removing the forced BOS-giant/`ALWAYS` bucket on full ARC-Easy, ARC-Challenge, and MMLU.
  3. **Natural expert granularity ($E$) & skip-hop sweep:** Compare coarse fixed $E = 16$ vs. natural fine-grained spline-cluster $E$ (with width-0 layer skips and residual skip hops) on downstream intelligence-at-sparsity.
  4. **Curve family & adaptive dimensionality $D$ sweep:** Compare cubic Hermite/Catmull-Rom, quadratic, piecewise polynomial, NURBS, and best-fit curves alongside $D = 1$ vs. adaptive $N$-D residual subspace on held-out curve miss and ARC/MMLU.

### 1.3 Stage 3 — Adaptive Block Router Fit, Curve-Guided Fine-Tuning & Starting-State-Neutral Artifact (`convert/{train,adjust,write}.rs`)
- **Adaptive block routing (`expert_route_block`):** Instead of hardcoding per-layer ($B=1$) or whole-model ($B=L$) routing, grow each routed block from its entry layer $l_0$ as long as downstream layers remain linearly predictable from $\hat{x}_{l_0}$ within tolerance; start a new routed block wherever predictability drops (giving multi-layer expert prefetching where pathways stay coherent, and fresh routing after heavy attention mixing). Fit each block router via closed-form ridge regression (warm-started from $r_e$).
- **Curve-guided fine-tuning / weight correction (nailing down the sparsity process at conversion time):**
  - **Whole-expert curve simplification (Path Splines):** Trace full-depth pathways across layers (accounting for inter-layer norms) using the pluggable $N$-D curve families (cubic Hermite/Catmull-Rom, quadratic, polynomial, NURBS, best-fit). Evaluate whole fine-grained experts (and neurons) by held-out curve miss $x\%$ after adjusting entering/leaving angles, **with gap refitting** (so adjacent removals refit across gaps rather than blocking) and no per-layer caps or target counts. This produces a **curve-miss removal hierarchy** across thresholds $x$.
  - **Multi-level fine-tuning / `adjust.rs` weight correction:** Rather than training against random dropout, fine-tune/re-train the experts (or surviving `down` columns via `adjust.rs`, optimizing KL + per-layer residual distance against the unmodified teacher, early-stopped on held-out KL) across masks sampled from the curve-miss hierarchy so the angle adjustments are absorbed into weights across *every* sparsity level.
  - **Open experiment (shared vs. per-level corrections):** Measure on ARC/MMLU whether **one shared multi-level fine-tuned weight set** holds $\ge 97\%$ intelligence across all $x$, or whether **lightweight per-level correction deltas** (stored inside `.mummu`) unlock meaningfully higher sparsity.
  - **No baked-in active-expert preference (starting-state invariance):** The `.mummu` artifact holds all experts + curve-miss metadata with **no preference** for how many should be on. Whether Mummu's runtime auto-tuner starts from all-on, all-off, or any intermediate state, it must converge to the **same** active expert configuration for a given machine and quality budget (enforced as a test invariant).
- **Direct precision-preserving export:**
  - Copy `gate` and `up` rows bit-exact in source precision (for untrained direct conversion); re-quantize `down` only where regrouping cuts across quantized blocks, choosing the smallest type (`Q4_0` / `Q5_0` / `Q8_0` / per-layer mix) that keeps $\ge 97\%$ of the original model's correct answers across the full question suites (17,590 questions: MMLU, ARC-Easy, ARC-Challenge).
  - Store unscaled `down` weights with `expert_selection_only = true` (weight `1.0` per active expert) so the full expert set reproduces the dense model and any subset selected by the auto-tuner composes cleanly without rescaling hacks.

### 1.4 Stage 4 — `.mummu` Format (`pack.rs`)
- **Arbitrary ragged expert widths (power of 2 or sum of two powers of 2):**
  - Experts within a layer are **not** restricted to equal widths; each expert can take any width that is a power of 2 or the sum of two powers of 2 ($2^a$ or $2^a + 2^b$, e.g., `2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, ...`, minimum 2 neurons, no upper cap).
  - Because every width decomposes into **at most two exact power-of-2 tiles** ($2^a$ and $2^b$), experts pack cleanly into SIMD lanes, quantized block sizes, 64B cache lines, and 4 KiB pages (buddy-style packing by size) with **zero padding** and **no separate logical-vs-stride workaround** (for sub-32 experts, quant blocks scale to the power-of-2 tile size or stay in native `f16`/`bf16`).
  - Units are permuted once at conversion into expert order so experts sit end-to-end at their true widths (`expert_feed_forward_lengths`) with no runtime index table.
- **Unified expert schema across all model parts:**
  - Every neuron-bearing site — gated FFNs, ungated FFNs, conv channel pairs, and directional LSTMs — uses the same `ffn_gate_inp` / `*_exps` / `expert_feed_forward_lengths` / `expert_route_block` layout.
- **Planned `.mummu` format upgrades:**
  - **Eliminate `header.gguf` & all model-specific coupling:** Replace the zero-payload `header.gguf` and `{arch}.*` key dispatch with a native, architecture-agnostic Mummu graph/topology descriptor + tokenizer block so conversion writes `.mummu` directly with zero model-specific code paths.
  - **Drop redundant up-cast precision blobs:** Store only the source's native precision plus *lower* precision tiers (or generate lower tiers lazily on demand) — never bloat disk with `f16.bin`/`f32.bin` for weights born in Q4/Q8.
  - **Include spline/curve metadata & optional multi-level `adjust` corrections:** Store pathway/curve metadata and any fine-tuned `down` corrections inside `.mummu` so the runtime auto-tuner can turn experts on/off immediately without re-tracing.
  - **Generalized $N$-dimensional lookup-table role (`Role::Lookup`):** Support any $N$-dimensional indexed lookup table (2D token/position/type embeddings, 3D per-layer token embeddings like Gemma 4 PLE, or arbitrary $N$-D lookup tables) as a single generic tensor role in `.mummu` instead of assuming only one 2D `Embed` table exists.
  - **Single self-contained `.mummu` file (`model.mummu`) & clean cutover:** Fixed binary header + architecture-agnostic manifest/graph descriptor + tokenizer + curve-miss metadata + buddy-packed, 4 KiB-aligned `mmap` payload in one file for clean sharing, atomic updates, and zero-copy loading. Cut over cleanly and **remove all legacy v1 directory pack and direct GGUF/safetensors runtime loader code** (those remain strictly in the converter/importer).

### 1.5 Stage 5 — Intelligence-Driven Conversion Verification (`convert/judge.rs`)
- **Sparsity unit:** Measure $S$ by **fraction of FFN neurons (or active FFN bytes) turned off**, not raw expert count (because experts have ragged power-of-2 / sum-of-two-powers-of-2 widths).
- **Naturally driven intelligence-at-sparsity gate:**
  - **Natural $I$ anchors:**
    1. *Next-model-down bound:* At sparsity $S$, the converted model must beat a dense model of the same active parameter size.
    2. *Quantization-noise bound:* Hold **$\ge 97\%$** of the original model's intelligence (comparable to Q4 vs. BF16 drift), reporting bidirectional flips (`right → wrong` and `wrong → right`).
  - **Natural $S$ anchors:**
    1. *Hardware break-even ($S_{\min}$):* Enough FFN neurons off that end-to-end tok/s and active memory bandwidth strictly beat the unmodified dense model after routing/dispatch overhead (typically $S_{\min} \approx 35\text{–}50\%$).
    2. *Pareto knee ($S_{\text{knee}}$):* The natural elbow on the $(S\%, I\%)$ curve before intelligence drops steeply.
  - **Pass / Target criteria:**
    - **Pass ("Good"):** $\ge 97\%$ intelligence at $S_{\text{knee}} > S_{\min}$ (strictly faster/leaner than dense with no meaningful intelligence loss), plus $\ge 97\%$ all-on fidelity.
    - **Target ("Great"):** $\ge 97\%$ intelligence at $\ge 50\%$ FFN neurons off, and strictly smarter than the next smaller dense model at $\ge 75\%$ off.
- **Task intelligence benchmarks (never perplexity or byte-for-byte parity):**
  - **Causal LMs:** Full multiple-choice question suites (17,590 questions across MMLU-test-full, ARC-Easy-test-full, ARC-Challenge-test-full) in the model's native prompt format across sparsity levels $S\%$.
  - **Search / Retrieval (encoders, embedders, rerankers):** Top-1 accuracy and MRR on question-derived retrieval sets across sparsity levels $S\%$.
  - **Speech-to-Text (Whisper):** Word Error Rate (WER) on LibriSpeech `test-clean` across sparsity levels $S\%$.
  - **Text-to-Speech (Kokoro):** End-to-end WER of converted MoE Whisper transcribing Kokoro's synthesized audio against the input text across sparsity levels $S\%$.

---

## Part 2: Unified MoE-Only `.mummu` Runner & Auto-Tuner (Beating Strata & `llama.cpp`)

*Current status: Full unified model pipeline enumerated from `ROADMAP.md`, codebase, and Claude optimization studies — ready for morning review.*

### 2.1 End-to-End Unified Model Pipeline (One Path for Every Model)

Every model — Causal LMs, Vision-Language models, Embedders, Rerankers, Whisper (STT), and Kokoro (TTS) — moves through the **same** 8-stage pipeline with zero per-model loaders, forward passes, placements, or tuners:

```mermaid
flowchart TD
    A["Stage A: Discover / Acquire / Convert<br/>(hub, discover, convert, mixture gate)"] --> B["Stage B: Open .mummu & Build Graph IR<br/>(pack, disk, onboard/build + ir + bank)"]
    B --> C["Stage C: Hardware Probe, Mix & Place<br/>(backend, vram, mummu-schedule, mummu-mix, place)"]
    C --> D["Stage D: Unified Background Auto-Tuner<br/>(init, auto, persist, knobs, skip*/Path Splines)"]
    D --> E["Stage E: Graph Execution & Fused Kernels<br/>(onboard/run + moe + pieces, nn/*, flex/*)"]
    E --> F["Stage F: Decode, Batch, Capture, Spec & Reuse<br/>(decode, capture, batch, spec, mtp, reuse, constrain)"]
    F --> G["Stage G: Task & Modality Surfaces<br/>(chat, vision, embed, rerank, rag, audio, lora)"]
    G --> H["Stage H: Serve, App, Telemetry & Gates<br/>(mummu-serve, mummu-app, prof, progress, gates)"]
```

#### Stage A — Acquisition, Discovery & Conversion Gate
- **Model management (`hub.rs`, `discover.rs`, `registry.rs`, `manage.rs`, `source.rs`, `release.rs`):** Download with streaming SHA-256 verification, content-addressed `SourceId` identity (so replacing a file never silently serves a stale pack), and local discovery.
- **MoE-only & `.mummu`-only gate (`onboard/mixture.rs`, `convert/`):** Runtime refuses dense models and legacy formats; dense checkpoints (and optionally coarse native MoE models) run through **Phase 1 (AESB)** into a single-file `.mummu` artifact.

#### Stage B — Single-File `.mummu` Load & Architecture-Agnostic Graph IR
- **Pack & graph construction (`pack.rs`, `disk.rs`, `onboard/{ir,build,weights,bank,layers,parts,speech,voice,styled}.rs`):**
  - Open single-file `.mummu` via zero-copy `mmap` (removing legacy v1 directory / `header.gguf` / GGUF runtime loaders).
  - Build a uniform `Graph` of canonical `Block` nodes: `Embed` / $N$-D `Lookup` (`LayerRows`), `RmsNorm`/`LayerNorm`, `Attn` (GQA, sliding window, bidirectional, borrowed KV, QK-norm, output gate, QSA sparse indexer, NoPE), `DeltaNet` (GDN), `ShortConv`, `Hyper` (multi-stream HC), `Route`, `Experts` (one `ExpertPool` per graph with ragged $2^a / 2^a + 2^b$ widths across FFNs, conv channel pairs, and directional LSTMs), and `Head`.
  - Encoder-decoder models (`parts.rs`) compose two standard `Graph`s.
- **Tokenizer & prompt rendering (`tokenizer.rs`, `tok_config.rs`, `chat.rs`, optional `template.rs`):** Built-in BPE/SentencePiece/WordPiece tokenizers and native prompt/tool-call formatting.

#### Stage C — Hardware Probe, Precision Mixing & Unified Placement
- **Hardware & memory probe (`backend.rs`, `vram.rs`, `plan.rs`, `home.rs`):**
  - Probe CUDA, Vulkan (SPIR-V/WGSL), Metal/ROCm, and CPU SIMD (AVX-512 VNNI, AVX2, NEON/i8mm), L2 cache size (`CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` / sysfs), free VRAM, and RAM headroom.
  - Execute every model's load, decode, batch, and layer migration on a **single fixed device stream (`home.rs`)** to prevent cross-stream CUDA graph capture invalidations.
  - **Integrated GPU policy (measured in `all-devices.md`):** Never used for 1-token decode or expert placement (shares RAM bandwidth with CPU and slows decode); raced only for large prompt GEMM shares (`kquant_shared.rs`) when idle.
- **Unified scheduler & placement (`mummu-schedule`, `mummu-mix`, `onboard/{place,rehome,pool,cold_experts}.rs`, `tier.rs`, `nn/placement.rs`):**
  - `mummu-schedule` divides work across heterogeneous devices; `mummu-mix` assigns per-tensor / per-expert precision tiers under byte budgets.
  - `onboard/place.rs` is the **single placement path** for every model (trunk parts + whole expert rows + individual hot experts on card, cold experts at home in RAM), with live hot-expert migration (`follow()` / `after_request`) and OOM recovery / reservation tracking.

#### Stage D — Unified Background Auto-Tuner & Hardware-Adaptive Sparsity
- **Non-blocking startup (`init.rs`, `auto.rs`, `persist.rs`, `known.rs`, `tune.rs`, `ledger.rs`):**
  - `mummu::init` runs uncached per-machine tunes on a background thread at idle priority on slow cores; live requests immediately preempt background tuning, serve on safe defaults, and hot-swap once tunes land.
  - **Zero optimisation env vars (`tests/env_policy.rs`):** Every kernel, chunk size, thread count, and placement decision is measured/raced or derived from hardware — persisted per machine × model fingerprint.
- **What auto-tune races & controls (`onboard/knobs.rs`, `flex/switches.rs`, `attrib.rs`, `sdf.rs`):**
  - CPU decode/prefill/draft thread pools & decode teams; integer vs. dequantized host GEMV; two-pass vs. bounded output head; prompt-batch chunking; GDN sequential-vs-chunked recurrence; KV cache precision (f16 / e4m3); GPU kernel split/rows; speculative acceptance & lazy verify head.
- **Hardware-adaptive expert deactivation (`onboard/{skip*,spline,watch}.rs`):**
  - Consumes `.mummu`'s curve-miss hierarchy $\mathcal{H}$ (and optional per-level `adjust` corrections) from Phase 1 to dial fine-grained experts on and off for the host hardware and intelligence budget.
  - Enforces **starting-state invariance** (all-on, all-off, or partial converges to the same active expert set).

#### Stage E — Unified Graph Execution & Fused Kernels
- **Graph runner (`onboard/{run,moe,static_step,pieces}.rs`):**
  - Dynamic prefill/decode (`run.rs`), fixed-shape static decode step (`static_step.rs`), and piecewise CUDA graph recording (`pieces.rs`) for models split between GPU and CPU.
  - Overlaps GPU-resident expert launches with CPU cold-expert execution within split layers.
- **Custom kernels (`nn/*`, `flex/*`):**
  - Native K-quant (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`, `Mxfp4`) and packed-nibble Q4/Q2 kernels on CPU (SIMD / AVX-512 VNNI panels + GEMV) and GPU (CubeCL CUDA / Vulkan SPIR-V: `kquant_gpu.rs`, `framed_gpu.rs`, `packed_gpu.rs`, `packed_gemv.rs`).
  - Fused GPU kernels for Gated DeltaNet (`gdn.rs`), Hyper-Connections (`hyper_gpu.rs`), QSA sparse attention (`qsa.rs`), static KV (`static_kv.rs` with f16/e4m3 `cell.rs`), and convolutions (`conv.rs`).

#### Stage F — Decode, Batching, Capture, Speculation & Prompt Reuse
- **Decode & sampling (`decode.rs`, `constrain.rs`):** Async token loop, greedy/top-k/top-p/temperature/logit-bias sampling, and structured JSON/grammar constraints.
- **CUDA graph capture & continuous batching (`capture.rs`, `batch.rs`):** Recorded decode steps (including spliced multimodal prefills) and multi-slot static batching with bucketed KV capacities.
- **Speculative decoding (`spec.rs`, `onboard/mtp.rs`):** Online multi-arm bandit racing native MTP draft heads (full + frequency-trimmed vocabularies) and n-gram prompt lookup, with KV/recurrent rollback and auto-tuned acceptance + lazy verify head.
- **Prompt reuse (`reuse.rs`, `cache.rs`, `diskcache.rs`):** Prefix KV truncation and recurrent-state (DeltaNet/Conv) checkpoint snapshots with quality-budgeted resume across chat turns and restarts.

#### Stage G — Modality & Task Surfaces (All Built on the Same `Graph`)
- **Text & Vision-Language (`models/`, `vision.rs`):** Spliced image-tower embeddings into prefill + recorded decode.
- **Embeddings, Reranking & RAG (`embed.rs`, `rerank.rs`, `rag.rs`):** Same placed `Graph` for BERT/Qwen3 embedders & cross-encoder rerankers + built-in chunking & exact vector index.
- **Speech (`audio/`, `onboard/{speech,voice}.rs`, `models/kokoro.rs`):** Converted MoE Whisper STT and Kokoro TTS (ALBERT + conv pairs + directional LSTMs) on the same expert pool.
- **Adapters & on-device fine-tuning (`onboard/lora.rs`, `onboard/finetune.rs`):** Hot-swappable LoRA adapters (`M-057`) and on-device Burn training loop (`M-058`).

#### Stage H — Serving, Desktop App, Observability & Gates
- **Server (`mummu-serve`):** Axum HTTP/WebSocket/SSE server with OpenAI + Ollama-compatible APIs, document attachment extraction (PDF/DOCX), automatic supervisor recovery on GPU poison/OOM (`M-520`, exit code 75), live status/sysmon telemetry, and structured load progress (`progress.rs`).
- **Desktop & Benchmarks (`mummu-app`, `mummu-bench`, `prof.rs`, `trace.rs`, `eval.rs`, `tools/gates.sh`):** Tauri tray app, SDF/Shapley profiler, compile-only CI leg (`M-049`), and perf parity harness (`M-051`) against Strata and `llama.cpp`.

---

### 2.2 Key Bottlenecks & Open Decisions for Morning Review (Beating Strata & `llama.cpp`)

1. **Split-35B Host–GPU Sync Cuts (the #1 throughput gap vs. Strata ~55–103 tok/s and `llama.cpp` ~45 tok/s):**
   - Current Mummu 35B decode (~18–26 tok/s) spends **~0.40–0.46 ms per partly-resident layer (~17–18 ms/token)** waiting on host–GPU round-trips for routing + hidden state on split rows, leaving both CPU and GPU idle ~40% of the step (`35b-writing-gap-2026-12-24.md`, `all-devices.md`).
   - **How Strata & `llama.cpp` avoid it:** Strata pins all experts in `cudaHostRegister` RAM and streams cold experts over PCIe or overlaps without per-layer stalls; `llama.cpp` puts whole early layers on CPU (only 0.44 GB/token read) for decode and uploads active experts from pinned RAM to GPU for prefill (`ubatch >= 32`).
   - **Mummu's structural advantage to exploit:** Adaptive `expert_route_block` gives multi-layer lookahead for async PCIe/pinned-RAM prefetching + whole-graph capture without per-layer host sync cuts, PLUS fine-grained $2^a / 2^a + 2^b$ experts let the auto-tuner turn off unused experts to fit more hot experts directly in VRAM.
2. **Vision tower still runs dense FFNs (`ROADMAP.md:8338`):** Decide whether to convert vision-tower FFNs to MoE via AESB too, enforcing 100% MoE across all sub-models.
3. **Ternary-Bonsai 27B (`Precision::Q2`, `ROADMAP.md:8329`):** Decide whether to convert it to MoE + fold `Q2` into a standard `nn::kquant` block kind, or drop legacy `Q2` special-casing.
4. **CUDA prefill (~0.45×) & Kokoro on CUDA:** Close the remaining CUDA prefill gap (pinned-RAM GPU upload of active experts on large prompts, like `llama.cpp`) and fix Kokoro's CUDA crash.
5. **First-launch tuning latency on phones (23 min on Pixel 10a) & RAM growth over long sessions:** Bound background tuning time/memory on mobile devices and cap kept-chat VRAM growth.
6. **Zero-copy `mmap` vs. `cudaHostRegister` pinned RAM:** Note from `all-devices.md` that GPU drivers refuse file-backed `mmap` pages directly as GPU buffers; decide the clean tiering boundary (file `mmap` for CPU-only / cold storage vs. pinned staging pool for GPU-streamed experts).
