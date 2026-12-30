# Neon Plan — Mummu End-to-End Architecture & Roadmap

> Living plan starting from the beginning (model conversion & `.mummu` format) and working through to the end (MoE-only `.mummu` runner beating Strata and llama.cpp).

---

## Core Thesis

Mummu is an MIT-licensed local AI runner built around four strict principles:
1. **MoE-only runtime:** Every feed-forward layer executed by Mummu must be routed across experts. Dense models are refused at load time and must be converted first.
2. **`.mummu`-only runtime format:** Every model (whether originally dense or natively MoE) is converted/packed into the proprietary `.mummu` format before serving, enabling per-expert multi-precision tiering, zero-copy device placement, and hardware-tuned execution.
3. **Strip model-specific code and generalize into Mummu:** During import/conversion, any model-specific code, architecture hacks, or bespoke runtime paths are stripped from the model and generalized into composable Mummu graph primitives or auto-tune options that **any** model can utilize to improve.
4. **Intelligence — not byte-for-byte agreement — is the guiding benchmark:** Models are judged on real task intelligence (ARC, MMLU, retrieval MRR, speech WER), never bit-for-bit parity with `llama.cpp` or reference runtimes.
5. **As smart as the system (hardware + current conditions) allows:** The runtime elastically adapts precision, placement, and active experts in *both* directions — shedding experts under contention/pressure and turning them **back on** the moment resources free up to recover maximum intelligence.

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
  - **Include required curve/spline metadata, multi-level `adjust` corrections, and coupling hints:** Every `.mummu` file requires its $N$-D curve-miss hierarchy $\mathcal{H}$, multi-level `adjust` correction deltas, and cross-subsystem coupling hints so the runtime auto-tuner can turn experts on/off immediately without re-tracing or missing-field fallback branches.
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

### 1.6 "Everything is an Expert" & Kind-Less Recursive $\text{MoE}^2$ (MoMoE) Architecture
- **Target:** Push >99.5% of `.mummu` weight bytes into uniform ragged ($2^a$ / $2^a + 2^b$) experts — leaving only tiny 1D norms, routers, manifest, and tokenizer as non-expert skeleton bytes.
- **Zero semantic `kind` tags — one universal structural `SubMoE` primitive:** Do **not** tag sub-MoEs as `Ffn`, `Attention`, `Vision`, `Audio`, or `Vocab`. Every sub-MoE in `.mummu` is defined purely by its structure:
  - `op_graph` (primitive ops each expert executes: `Linear`, `Act`, `Norm`, `Attn`, `Conv`, `Recurrence`, `Lookup`, etc.),
  - `expert_bank` (buddy-packed $2^a / 2^a + 2^b$ ragged weight tensors),
  - `router` (linear hidden-state router, discrete index lookup, etc.),
  - `state_spec` (stateless, KV cache, or recurrent state), and
  - `alignment_anchor` + `curve_metadata`.
- **Runtime derivation:** Kernel fusion (compiler-style pattern matching on `op_graph`), KV/recurrent rollback (`state_spec`), and cross-model composability (shape + `state_spec` + anchor compatibility) are all derived structurally at runtime — no `kind` enum or model-specific switchboard.
- **Subsystem independence & runtime coupling:** Keep each sub-MoE's internal spline path traces **independent** for clean extraction and cross-model portability; derive live cross-subsystem coupling cheaply at **runtime / auto-tune** (operating at the expert/sub-MoE level rather than individual neurons), seeded by required **coupling hints** stored in `.mummu`.
- **Schema-first rollout:** Design the single-file `.mummu` v2 binary schema upfront for the universal structural `SubMoE` + capsules, while staging converter implementation (**1A:** FFNs + Vocab/Head/Lookup → **1B:** Attention heads, DeltaNet/Conv/LSTM, Vision towers, and Capsule overlays).

### 1.7 Portable & Composable Experts / Sub-MoEs in `.mummu`
To let individual experts or entire sub-MoEs be extracted from one model and cleanly composed into another, `.mummu` v2 includes six lightweight features:
1. **Self-contained content-addressed capsules:** Every expert and sub-MoE has a content-addressed ID (SHA-256) and self-describing manifest slice so it can be extracted into a standalone `.mummu` capsule and mounted onto another `.mummu` model without rewriting the base file.
2. **Structural I/O & geometry contract (`InterfaceSpec`):** Purely structural (`op_graph`, `in_dim`, `out_dim`, ragged width $2^a / 2^a + 2^b$, `state_spec`, `precision_tiers`, `route_rate`) — zero semantic `kind` labels.
3. **Canonical alignment anchors (`probe_set_id`) & first-class `Bridge` adapters:** Bundle a small, versioned canonical probe set in Mummu (`probe_set_id` recorded in the manifest) and store a few KiB of probe-set residual basis per sub-MoE. Every mounted capsule carries a first-class `Bridge` transform ($P_{\text{in}}, P_{\text{out}}$): identity for same-base zero-shot composition, or a Procrustes / low-rank bridge fitted from the anchors (refined via `adjust.rs`) for cross-base or cross-dimension ($d_A \ne d_B$) composition.
4. **Self-routing via portable $N$-D angular prototypes ($\bar{x}_e, \kappa_e$):** Each expert capsule ships its own active input-cone prototype so a host router can synthesize its router row ($P_{\text{in}}^\top \bar{x}_e$) immediately on mount without full router retraining.
5. **Portable curve/spline metadata & optional capability hints:** Carry the expert's $N$-D entering/leaving tangent summary, curve-miss score, and optional non-binding hints so the host auto-tuner folds it straight into its curve-miss hierarchy $\mathcal{H}$.
6. **Runtime overlay mounts (generalized beyond LoRA):** Hot-mount/unmount external expert or sub-MoE `.mummu` capsules on top of an immutable base `.mummu` file with add/replace/remove semantics (unifying LoRA hot-swap and expert composition).

### 1.8 Standalone `crates/mummu-format` Crate (Burn-Free Foundation)
Build a standalone, zero-Burn `crates/mummu-format` crate (`serde` + `sha2` + `mmap`) as the single source of truth shared by `mummu convert` and the runtime:
- `header` — fixed binary magic (`MUMMU\0`), format version (`2`), manifest offset/length, SHA-256 content ID, and 4 KiB page alignment.
- `graph` — architecture-agnostic `Graph` & universal structural `SubMoE` (`op_graph`, `router`, `state_spec`, $N$-D `Role::Lookup`, tokenizer block — zero semantic `kind` tags).
- `layout` — $2^a$ / $2^a + 2^b$ ragged expert validator & buddy-packing allocator (64B cache-line / 4 KiB page aligned, zero padding, native + lower precision tiers only).
- `curve` — **required** $N$-D spline/curve-miss hierarchy $\mathcal{H}$, multi-level `adjust` correction deltas, and cross-subsystem coupling hints.
- `capsule` — content-addressed SHA-256 expert/sub-MoE extraction, structural `InterfaceSpec`, versioned `probe_set_id` alignment anchors, Procrustes/low-rank `Bridge`, and runtime `Overlay` mounting.
- `io` — streaming single-file writer (`MummuWriter`) and zero-copy `mmap` reader (`MummuFile`) with round-trip and alignment verification tests.

---

## Part 2: Unified MoE-Only `.mummu` Runner & Auto-Tuner (Beating Strata & `llama.cpp`)

*Current status: Part 1 & Part 2 fully locked — beginning implementation with `crates/mummu-format`.*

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
- **Two-timescale hardware-adaptive sparsity (`onboard/{skip*,spline,watch}.rs`):**
  - **Conversion time (offline):** Trace $N$-D spline paths through **neurons** to group them into fine-grained experts.
  - **Session-init (one-time per machine/session):** Run a one-time neuron-level simplification pass at init (cached per hardware profile) to turn off redundant neurons permanently for the session so the model's base footprint fits available system resources (VRAM, RAM, cores).
  - **Live periodic tuning (runtime):** Trace $N$-D spline paths **through experts** (orders of magnitude cheaper than neuron-level splines) and run curve simplification periodically while serving to turn **whole experts on and off dynamically** as live conditions change (GPU/CPU contention, memory pressure, thermal state, workload shifts).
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

### 2.2 Runner Architecture Pillars (Beating Strata & `llama.cpp`)

#### Pillar 1 — $\text{MoE}^2$ Split Execution, Unified Expert Cache & Zero Host–GPU Sync Cuts *(locked)*
- **No dense trunk vs. experts split:** Every SubMoE's experts (FFN, Attention/KV-heads, DeltaNet/SSM, Vocab/Head, Lookup/PLE, Vision) compete for **one unified VRAM cache** under a single value-per-byte score (`hit_rate × latency_saved / bytes`), freeing ~1.5–2.5 GiB of VRAM on 35B models before turning a single FFN expert off.
- **State-derived residency priority:** Derived automatically from `state_spec` (zero `kind` tags) — stateless experts stream/evict freely per token; active stateful experts (KV-groups, DeltaNet/LSTM channels) hold higher VRAM residency priority and only add/drop cleanly at session init, between turns, or via state migration.
- **Eliminate per-layer host–GPU sync cuts (two auto-raced modes):**
  - **Mode A (Async PCIe prefetch into GPU scratch ring, unbroken CUDA graph):** Discrete-router SubMoEs (Embeddings/PLE) prefetch all needed layers in one async DMA batch before layer 0; hidden-state-router SubMoEs use adaptive `expert_route_block` lookahead to prefetch cold experts from a **`cudaHostRegister` pinned staging pool** into a shared GPU scratch ring without stopping the GPU.
  - **Mode B (Contiguous CPU segment + GPU prefill upload):** When PCIe loses to CPU DRAM on 1-token decode, group cold layers into **at most one contiguous host segment** (1 handoff total, not 31), and upload active experts from pinned RAM to GPU on large prefills (`ubatch >= 32`).
- **Host memory tiering & `mummu-format` layout:** Store uniform SubMoE Expert Banks buddy-packed into 4 KiB pages by $2^a / 2^a + 2^b$ size (ordered by adaptive block + curve-miss rank). Use file `mmap` for cold/CPU-only storage and promote warm GPU-streamed experts into the bounded `cudaHostRegister` pinned staging pool.

#### Pillar 2 — Unified Elastic Auto-Tuner & Two-Timescale Sparsity *(locked)*
- **"As smart as the system (hardware + current conditions) allows" (bidirectional elasticity):**
  - **Session-init neuron loading — universal bottom-up from all-off (one boot path for every device):** Every device (phones, laptops, workstations) boots **all-off** (loading only the <0.5% skeleton + routers) and progressively mounts neurons/experts **bottom-up** from most critical along `.mummu`'s precomputed curve-miss hierarchy $\mathcal{H}$ (+ `adjust` corrections) until fixed hardware resources (VRAM, RAM, cores) are filled (on warm restarts with a cached hardware profile, the known target set $A^*$ mounts in one parallel batch). Eliminates OOM kills on every device class, gives instant startup, and eliminates the 23-min mobile first-launch tune.
  - **Live periodic expert tuning — top-down expert-spline simplification + elastic recovery:** Triggered by real condition changes (VRAM headroom, GPU/CPU load, thermal throttling, decode latency drift, workload shifts) — never a hardcoded timer. Traces $N$-D spline paths **through the active experts** and runs **top-down spline simplification** to turn whole stateless experts **off** under pressure, and turns them **back on** as soon as resources free up to recover maximum intelligence.
  - **Starting-state invariance:** Enforced as a test invariant — bottom-up from all-off and top-down from all-on converge to the same active configuration for a given hardware + load state.
- **Joint optimizer (`mummu-mix` + `mummu-schedule` + Sparsity):** Optimizes active experts, precision tiers, and device placement jointly under one objective — maximizing intelligence subject to interactive tok/s and VRAM/RAM headroom — rather than three separate greedy passes.
- **Safe mobile tuning & bounded kept-chat VRAM:** Background kernel races run in bounded idle slices under a hard RAM ceiling (preventing mobile OOM kills). Prompt-reuse KV/recurrent caches (`reuse.rs`) share the same VRAM budget as the unified `ExpertPool`, spilling old chat snapshots to host RAM/disk before evicting hot experts.

#### Pillar 3 — Fused Power-of-2 Kernels, Structural Fusion & Device-Agnostic Recorded Capture *(locked)*
- **Compiler-style `op_graph` fusion (zero `kind` tags):** Pattern-match canonical primitive op subgraphs inside each `SubMoE` (`Linear+Act+Linear` → fused SwiGLU/GeGLU, `Attn` → fused GQA/QSA, `Conv1d+Recurrence` → fused DeltaNet, `Linear(vocab)` → fused Vocab expert, `Lookup` → zero-copy gather) and lower to the best raced backend kernel across CUDA, Vulkan SPIR-V, Metal, ROCm, and CPU SIMD (AVX-512 VNNI / AVX2 / NEON).
- **Fused ragged $2^a / 2^a + 2^b$ expert kernels:** Every active expert decomposes into at most two exact power-of-2 tiles; dispatch all active experts in **one grouped kernel launch** (and one Rayon parallel region on CPU) via an indirect `(offset, tile_a, tile_b)` table — zero padding bytes, zero per-expert launch gaps, clean `expert_selection_only = true` accumulation.
- **Universal device-agnostic recorded-step capture & speculation:** Abstract recorded-step replay (`capture.rs`), continuous static batching (`batch.rs`), and online bandit speculation (`spec.rs` + `mtp.rs`) across **every device and every `.mummu` v2 model** — CUDA Graphs on NVIDIA, pre-recorded `VkCommandBuffer` on Vulkan, Indirect Command Buffers on Metal, HIP Graphs on ROCm, and static pre-planned op tapes on CPU.
- **Closing remaining kernel gaps:** Pinned-RAM active-expert upload + tiled grouped GEMM for prefill (`ubatch >= 32`); Kokoro on GPU via the unified `.mummu` v2 graph; fold 2-bit ternary (`Q2`) into a standard `nn::kquant` / `.mummu` precision tier (no bespoke legacy upgrade path).

#### Pillar 4 — Consumer-First Reliability, Composable Overlays & Intelligence/Perf Gates *(locked)*
- **Invisible good citizen + full hardware utilization (top priority on consumer hardware):**
  - **Zero OOMs & sub-second yield:** Continuous `sysmon` / `vram` telemetry reacts immediately when another app claims VRAM, RAM, or CPU/GPU — instantly shedding stateless experts along $\mathcal{H}$, spilling cold prompt-reuse snapshots, and pausing background tuning so the user never feels stutter or OOMs.
  - **Full utilization when resources are free:** Immediately scales back up — turning experts back ON, refilling VRAM with hot experts, and saturating hardware bandwidth to compete head-to-head with Strata and `llama.cpp`.
- **Runtime capsule overlays (`mummu` API & `mummu-serve`):** Hot-mount/unmount external expert or sub-MoE `.mummu` capsules (with their first-class `Bridge` and self-routing prototypes) onto an immutable base `.mummu` file — unifying LoRA hot-swap and expert composition.
- **Supervisor & APIs (`mummu-serve`):** Automatic supervisor recovery (exit code 75 on device poison/OOM as last-resort backstop), live status/sysmon telemetry, and OpenAI + Ollama APIs on top of the single `.mummu` runner.
- **Automated intelligence + throughput gates (`mummu-bench`, `tools/gates.sh`):** Side-by-side matrix against Strata and `llama.cpp` measuring both speed (TTFT 128/512/4096, decode tok/s, peak VRAM/RAM, load time) and intelligence (full ARC-Easy/Challenge/MMLU, retrieval MRR, Whisper/Kokoro WER) across desktop GPU (fit + split-35B), CPU-only, and phone/Apple Silicon.

---

### 2.3 Clean-Slate v1 → v2 Feature Triage (Zero Backward Compatibility)

v2 carries zero v1 backward compatibility. Every legacy v1 feature is either scrapped, upgraded for universal $\text{MoE}^2$ use, or kept as-is:

- **SCRAP (delete cleanly):**
  - `host-head-two-pass` & `host-head-bounded` (`flex/head.rs`) → replaced by Vocabulary `SubMoE`.
  - `ffn-keep` & `moe-top-k-{k}` (`auto.rs`) → replaced by two-timescale sparsity auto-tuner.
  - `moe-device-route` & `residency.rs` per-layer split-cut hacks → replaced by Pillar 1 (Mode A unbroken recorded graph + async DMA prefetch / Mode B single-handoff contiguous host segment).
  - Legacy `pack.rs` v1 (`manifest.json`, `header.gguf`, redundant up-cast blobs, `add_ternary_level`) & direct GGUF/safetensors/PyTorch runtime loaders → replaced by `crates/mummu-format` v2.
  - Dense vision-tower exemption (`vision.rs`, `FeedForward::Tower`/`Unrouted`) & forced shared-expert/`ALWAYS` special cases (`_shexp`, `ffn_gate_inp_shexp`, `beside` dense-beside-routed).
  - Model-quirk scalar/scale flags (`Scales::table/part/logits`, `layer_output_scale`, `Route::scaled`) → folded directly into adjacent `Linear`/`Norm` weights at conversion time.
- **UPGRADE FOR V2 (generalize so *every* model benefits):**
  - **Self-drafting speculative decoding via $\mathcal{H}$ (`spec.rs`, `mtp.rs`):** Every `.mummu` v2 model drafts with itself at zero extra VRAM using a fast sparse subset (top ~15–25% of experts along $\mathcal{H}$), verified by the full active expert set.
  - **Universal Hadamard rotation (`nn/hadamard`):** General conversion-time pass for *any* model to spread outlier channels, boost `Q4`/`Q2` accuracy, and tighten $N$-D angular cones.
  - **Sparse KV / Attention `SubMoE` (`QSA` + borrowed KV):** Generalized inside Attention `SubMoE` so any model cuts long-context KV VRAM.
  - **Unified `SubMoE` kernel race table:** Collapse 14 scattered `nn/launch.rs` race sites into one table keyed by fused `op_graph` pattern + $2^a / 2^a + 2^b$ tile size + precision + device, seeded by hardware priors.
  - **Joint Optimizer (`host-kv-half`, `float-linears`, `mummu-mix`, `mummu-schedule`, Sparsity, `reuse.rs`):** Co-optimize KV precision, expert precision, placement, active experts, and bounded prompt-reuse VRAM under one objective.
  - **Capsule Overlays (`onboard/lora.rs`, `onboard/finetune.rs`):** Unify LoRA hot-swap into `.mummu` capsule overlays with first-class `Bridge`; on-device fine-tuning exports portable expert capsules directly.
- **KEEP AS-IS:**
  - Zero optimization env vars CI gate (`tests/env_policy.rs`), single fixed device stream (`home.rs`), hardware/L2/VRAM/sysmon telemetry + no-iGPU-for-1-token-decode, fast-core CPU thread pools & Rayon grain races (`flex/grain.rs`), `gdn.rs` `recurrence_raced`, prompt-piece chunking, grammar/JSON constraints (`constrain.rs`), continuous static batching (`batch.rs`), RAG (`rag.rs`), and `mummu-serve` APIs + supervisor backstop.

### 2.4 Shared Crate Stack (Avoiding Double Work)
- **`splimes` (`basic-automation/splimes`, `1.3`, MIT, `wgpu 30` + `rayon`, behind `convert`):** Irregularly sampled linear, quadratic, cubic, and polynomial (degree 1–8) spline interpolation on CPU & GPU — directly powers non-uniform skip-hop pathway curves and gap refitting.
- **`curvo` (`0.5`, behind `convert`):** Pure-Rust NURBS and B-spline curve fitting/evaluation.
- **`faer` (`0.24`, behind `convert`):** Pure-Rust SIMD SVD, ridge regression, and Procrustes/low-rank `Bridge` fitting (zero BLAS/Fortran).
- **`petgraph` (`0.8`):** Norm-aware pathway DAGs (with residual skip hops), natural expert clustering ($E$), and compiler-style `op_graph` fusion.
- **`sysinfo` (`0.39`) + `nvml-wrapper` (`0.13`):** Cross-platform RAM/swap/CPU/thermal and safe NVIDIA GPU telemetry for sub-second consumer-first yield.
- **Already in `Cargo.lock`:** `bytemuck`, `memmap2`, `gemm`, `rayon`, `sha2`.
