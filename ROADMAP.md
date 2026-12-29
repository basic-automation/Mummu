# Mummu — Roadmap

- [x] **This roadmap is a checklist and only a checklist** (owner, 2026-12-28): every entry is a `- [ ]` (open) or `- [x]` (done, decided or recorded) item written as detailed prose; headings only group items. Notes that used to stand as plain paragraphs (pin watches, North Star, provenance, scans, rules, the branch table) were turned into items without dropping any text.

- [x] The single source of truth for Mummu — a from-scratch **Burn** model runner shared by
      [laurelane](https://github.com/physics515/laurelane) and [Nanna](https://github.com/physics515/Nanna).
      The only docs are this file + [README.md](README.md): shipped capability becomes a FEATURE in the
      README (perf claims link a benchmark artifact); everything not-done / discovered / next is a `[ ]`
      here; git history + PRs are the record. Edit surgically; never rewrite wholesale.

- [x] **Stack:** Rust 2024 · **Burn 0.22.0-pre.3** (`wgpu` 30 + `burn-flex` CPU, `fusion` + `autotune`,
      multi-device) · `burn-store` · HF `tokenizers` · runs on **any hardware** — CPU, one GPU, or several
      (multi-GPU + CPU offload). Reference dev machine: Ryzen 9 7950X3D · 128 GB · RTX 4070 Ti SUPER 16 GB.
      *(2026-09-23) Pin watch: `cargo update` brought 30 transitive deps current (793 lib tests green,
      and **numerically inert against both reference gates that can run on this host**: `parity_qwen2`'s
      Candle leg top-5 ids exact with max |Δlogit| 7.43866e-5, and `parity_qwen4exp` reproducing its
      recorded llama.cpp deltas to the digit — primes 0.8791688539675455 (the 0.879 FAIL this roadmap
      already records, unmoved), moon 4.9252595444553826e-1 PASS, greedy text byte-identical on both.
      The qwen2 *ollama* leg fails with `curl exit Some(7)` — connection refused, there is no ollama on
      this Linux host; that is the separate open item in P7, not a regression.);
      **`pliron` is held at 0.17.0 and `pliron-derive` with it**, because `pliron-llvm 0.17.0` asks for
      `pliron = "^0"` and the update floated it to 0.18.0, whose `=0.18.0` derive pin then got compiled
      against the `pliron 0.17.0` that `cubecl-core 0.11.0-pre.3` actually uses — 40+ `cannot find `ident`
      in `pliron`` errors out of `pliron_attr`. Nothing of ours to fix; it unsticks when cubecl moves.
      **`burn 0.22.0-pre.4` (2026-09-22) is NOT taken** — see the P0 migration item; it is a wide breaking
      change, not a version bump. Still no stable 0.22.*
      *(2026-08-21) Pin watch: **burn 0.21.0 is still the latest STABLE release** (crates.io, checked
      2026-08-21) — the workspace is already on the newest burn there is; a `cargo update` pass brought
      transitive deps current (7 patch/minor bumps, 243 lib tests green). 0.22 exists only as pre-releases
      (`0.22.0-pre.2`, 2026-08-10). The wgpu-30 unblock below therefore waits on **stable 0.22** — the
      parity-pinned stack does not ride pre-releases; when 0.22.0 lands, budget a full parity re-run (rope,
      quantization API churn, wgpu 30's f16-in-WGSL win noted below).*
      *(2026-07-16) Pin watch: wgpu 30 and tokenizers 0.23.1 are out; both held (burn 0.21 resolves wgpu 29,
      and the tokenizers 0.23 change relevant to us — `add_tokens` normalizing content at insertion — touches
      exactly the added-token path `tokenizer_from_gguf` rides, so the bump waits for a parity re-run) —
      https://github.com/huggingface/tokenizers/releases.* *(2026-07-16, later run) **tokenizers 0.23.1 is
      now IN** — the parity re-run that pin was waiting on happened and it is clean. Migration was two API
      shifts: `add_tokens`/`add_special_tokens` take `impl IntoIterator<Item = AddedToken>` (not a slice),
      and they plus `with_normalizer` now return `Result` — all three are handled loudly rather than
      `let _ =`'d, so a rejected added token is an error instead of a silently-missing id. The feared
      normalization-at-insertion change is a non-event for us because `tokenizer_from_gguf` already
      verifies every added token's id post-build. Evidence: both GGUF tokenizer byte-identity batteries
      still pass, and every parity number is **bit-identical to 0.22** — LFM2.5-1.2B 1.4879674843625068e-2,
      230M 3.244355439983515e-2, GGUF-vs-llama.cpp 2.6617605580289094e-1 (qwen2) / 2.5971455430462065e-1
      (lfm2), Qwen2-vs-Candle 2.29e-5 with the Ollama greedy leg exact; both tool-call emissions
      unchanged; budgets 105.5 ms / 12.2 tok/s GPU, 11.74 tok/s CPU. **wgpu 30 stays held** — it is not
      ours to pick, burn 0.21 resolves wgpu 29 transitively, so it unblocks with a burn bump, not a
      `cargo upgrade`.* *(2026-07-22) Pin watch re-checked: burn is still 0.21 (no 0.22), tokenizers still
      0.23.1 — the pinned combo is current. Worth knowing for the eventual burn bump: wgpu 30's changelog
      lifts `SHADER_F16` to **all** shader kinds (WGSL included — previously SPIR-V passthrough only) and
      adds the Vulkan f16 IO polyfill (PR #7884, already confirmed live here) — so when burn moves to
      wgpu 30, f16 stops being SPIR-V-only and the WGSL fallback path (non-Vulkan APIs) can run f16 too —
      https://github.com/gfx-rs/wgpu/blob/trunk/CHANGELOG.md.* *(2026-07-30) Pin watch: **burn
      v0.22.0-pre.1 tagged 2026-07-29** — 0.21 is still the latest stable and stays pinned, but the pre-release
      telegraphs a MAJOR migration (see the new P0 item below): the `Tensor` backend generic is removed in
      favor of a high-level `Device` struct, and backends **lose their associated element types** in favor of
      device defaults — the exact `B::FloatElem` seam Mummu's dtype pinning and `GpuF16` alias ride. Also
      upstream: a `FloatCastAdapter` in burn-store (our `CastFloatAdapter`'s role), burnpack split into
      `burn-pack`, BitNet `Calibration::AbsMean` ternary quant, quant fallbacks for slice/gather/select/expand,
      and a remote multi-device backend (iroh). tokenizers 0.23.1 remains current —
      https://github.com/Tracel-AI/burn/releases* *(2026-08-03) Pin watch: burn 0.22 is **still pre-release**
      (0.22.0-pre.1 remains the newest tag; 0.21.0 the latest stable) — the P0 migration item stays gated.
      CubeCL tagged **0.11.0-pre.1** the same day (2026-07-29): a frontend mega-refactor (references), a
      **Metal backend**, a new CPU runtime, tiled layouts, and CUDA stream priority hints — all of which
      arrive with the burn bump, not before — https://github.com/tracel-ai/cubecl/releases*
      *(2026-08-09) Pin watch: **burn 0.22 is still pre-release** (0.22.0-pre.1 remains the newest tag,
      0.21.0 the latest stable) and cubecl still 0.11.0-pre.1, so the P0 migration stays gated; tokenizers
      0.23.1 and every other direct dep are already current, and `cargo upgrade --incompatible` offers only
      the standing wgpu 29→30 pin. Two cubecl-0.11 changelog entries matter to this run's autotune work and
      are folded into the items below: **#1423 "Disable persistent tune cache option"** (a
      `CUBECL_AUTOTUNE_CACHE` env var that bypasses persistent cache read/write and keeps tuning
      in-memory-per-process) and **#1422 "Feat/autotune throughput"** (throughput-based autotuning, beside
      #1408 "Peak device throughput") — https://github.com/tracel-ai/cubecl/releases ·
      https://github.com/tracel-ai/cubecl/pull/1423*
      *(2026-08-28) Pin watch — the stack moved to **burn 0.22.0-pre.3 / cubecl 0.11.0-pre.3** this run
      (0.21.0 is still the newest STABLE burn; the tree has ridden the 0.22 pre-release line since
      2026-08-25, so this is ordinary freshness inside a line already adopted, not a new gate). Three
      consequences worth knowing. **(1) wgpu 30 is IN** — burn 0.22 resolves it transitively (30.0.1 in the
      graph), so the long-standing "not ours to pick" pin resolved itself exactly as the note above
      predicted; the `SHADER_F16`-in-WGSL win it unlocks is still unmeasured here (we run the SPIR-V path).
      **(2) `fusion` runs parity again** — the 2026-08-25 blocker (burn-fusion
      `stream/execution/ordering.rs:49`, "Ordering is bigger than operations", which made the DEFAULT
      feature set unable to complete a single forward) is fixed upstream; both feature sets now pass the
      GGUF gate byte-for-byte, numbers in the P7 item below. **(3) The migration cost was four API deltas,
      all mechanical**: `QuantScheme`'s `level`/`param` fields collapsed into the private
      `tensor`/`block` pair reached through `per_tensor(dtype)` / `per_block(block, dtype)` +
      `block_size()` / `scale_dtype()` (two-level scales are the feature this bought);
      `burn::store::TensorSnapshot` became `burn_pack::Tensor` and `ModuleAdapter::adapt` gained a
      `ModuleContext` — which cost us nothing because burn-store now ships **`FloatCastAdapter`**, the
      exact thing Mummu's `CastFloatAdapter` was, so ours was deleted rather than ported; `CubeDim` became
      a tuple struct over `Dim3` (`CubeDim::new_2d(x, y)`); and `TensorData::{to_vec,into_vec}` are
      deprecated for `try_{to,into}_vec` (~140 call sites, a pure rename). Newly available and NOT yet
      evaluated: a **graph-capture backend producing `GraphIr`** — the named lever for the dispatch-bound
      decode item above — and the deprecation of `burn-ndarray` (we are on `burn-flex`, unaffected).
      — https://github.com/tracel-ai/burn/releases/tag/v0.22.0-pre.3*
      *(2026-09-13) Pin watch: still **burn 0.22.0-pre.3 / cubecl 0.11.0-pre.3** — no pre.4 and still no
      stable 0.22 on crates.io, and `cargo upgrade --incompatible` offers nothing at all (32 packages
      already latest, 4 local). The freshness sweep was therefore a pure `cargo update`: ~45 transitive
      patch/minor bumps, of which the ones worth naming are **tokenizers 0.23.1 -> 0.23.2**, `reqwest`
      0.13.5, `rustls` 0.23.44, `wasm-bindgen` 0.2.128 and `zstd-sys` 2.1.0. tokenizers' own notes call
      0.23.2 **the last v0 release** — a 1.0 is the next major, so budget a tokenizer byte-gate + full
      parity re-run for that bump rather than taking it as a drive-by. 0.23.2 itself adds an opt-in
      "parity-aware BPE" variant and touches no normalizer / pre-tokenizer / Unigram path we ride. Five
      crates stay behind latest and are NOT ours to move — `generic-array` 0.14.7, `matchit` 0.8.4, `toml`
      0.8.2, `toml_datetime` 0.6.3, `toml_edit` 0.20.2 — each held by a transitive dependant's own
      requirement, not by a pin of ours. — https://github.com/huggingface/tokenizers/releases*

## North Star

- [ ] One binary that **imports any open model**, **quantizes it to fit**, and runs it — LLM, embeddings, and
      (later) vision — **natively in Rust across all the hardware the user has**: CPU, one GPU, or several GPUs
      together with CPU offload, used **to the fullest**. From-scratch and parity-verified, fast enough to run a
      real agent loop offline. **Burn is the core** — the one inference *and* training engine; every model and
      backend is built from scratch on Burn (via CubeCL), never a second runtime. Two apps (laurelane, Nanna)
      build on it; Mummu is the runner, they keep the domain glue. Every run moves one phase toward that end
      state — depth over breadth.

## Provenance

- [x] The core is **proven in laurelane** (from-scratch Qwen2 / LFM2.5 / all-MiniLM in Burn, GPU + CPU, KV
      cache, byte-identical parity vs Candle, validated on a 4070 Ti SUPER). Mummu **extracts and generalizes**
      that work into a standalone, app-agnostic crate, then advances it (f16, quant, LoRA, training, vision).
      Items marked *(ex-laurelane)* have a working reference implementation to port + generalize; the rest is
      forward work distilled from Nanna's P12.

## Performance & Benchmarking

- [x] Performance is a **gate**, not a phase. Governing metric: **task throughput @ budget** — decode tok/s and
      TTFT while fitting the *target device set's* VRAM/RAM (one GPU, several, or CPU): the biggest useful model
      that fits, run as fast as the hardware allows, every device busy. A change ships only when parity holds and
      a benchmark holds/improves its budget; README perf claims link an artifact.
- [x] `mummu-bench` (criterion) — TTFT, decode tok/s, VRAM per model × device-set (1 GPU / N GPUs / CPU / hybrid).
      *(2026-07-09) Crate + harness wired (smoke bench); real model benches land with P5.* *(2026-07-10)
      Real Qwen2.5-1.5B GPU benches live: TTFT 100.5 ms, decode 13.3 tok/s (f32, criterion). More
      model × device-set combos accrete as those paths land (CPU, f16, multi-GPU).*
- [x] `bench/BASELINE.md` budgets (VRAM ceiling, min decode tok/s, max TTFT) + a `cargo test` gate that fails a regression.
      *(2026-07-10) Baseline recorded (TTFT ≤ 150 ms, ≥ 10 tok/s, ≤ 13 GiB whole-card; measured 100.5 ms /
      13.3 tok/s / 11.9 GiB peak incl. ~4 GiB ambient); gate = `mummu-bench/tests/budget.rs` (ignored,
      weights + GPU) passing at 110.4 ms / 11.8 tok/s.*
- [ ] Decode is dispatch-bound, not bandwidth-bound: 75 ms/token streams ~6.2 GB of f32 weights at only
      ~83 GB/s vs the 4070 Ti SUPER's ~672 GB/s — the SPIR-V compiler feature (P6 item) and f16 are the
      levers to chase; re-baseline after each. *(2026-07-11) Confirmed empirically: f16 (half the weight
      traffic) decodes at exactly f32's speed — 70.9 vs 70.7 ms/token — so bandwidth isn't the limiter;
      SPIR-V (TensorCores at f16) is the remaining lever.* *(2026-07-12) SPIR-V pulled: decode
      70.7 → 54.3 ms/token (+30% tok/s) on BOTH dtypes — and f16 still exactly matches f32, so the path
      stays dispatch-bound (~114 GB/s effective vs ~672). Next levers: whatever closes the remaining
      per-token dispatch gap (fewer kernels per step — deeper fusion of the decode step, or CubeCL
      graph/megakernel work) rather than bandwidth.* *(2026-07-16) Third, accidental corroboration: the
      budget gate run while a cargo compile was still busy on the CPU measured **9.2 tok/s**, and the
      same gate on an idle machine measured **13.0 tok/s** — a ~30% swing from *host* CPU load alone,
      on an otherwise-idle GPU (5% util). Decode throughput tracking CPU availability is what a
      dispatch-bound path looks like. Operationally: **run the budget gates on a quiet machine** or
      they report contention as a regression.*
      *(2026-08-06)* Two updates. **(1) The 2026-07-11 f16 leg of this argument is RETRACTED — it was
      never an f16 measurement.** "f16 (half the weight traffic) decodes at exactly f32's speed" came
      from a bench that builds `Gpu` then `GpuF16` in one process; the f32 leg locked the per-device
      default dtype policy, so the f16 model ran in f32 and of course matched to a tenth of a
      millisecond. Bisected this run (see the closed item above): real f16 decodes at **20.5 ms/token
      against f32's 60.0**. So the dispatch-bound reading holds for the **f32** path — which the
      independent evidence still supports (the ~30 % swing from *host CPU* load on an idle GPU; SPIR-V's
      +30 %) — and the open question becomes whether f32 is the right default at all rather than why f16
      is not faster. **(2) The next lever is named: graph capture.** The industry
      framing matches our numbers exactly — a kernel launch costs ~5–10 µs of CPU time, an LLM forward
      dispatches hundreds of them, and on batch-1 decode that CPU-side sequencing is 20–40 % of total
      inference time; the standard fix is to capture the decode step's whole launch sequence once and
      replay it, which keeps per-token overhead flat instead of paying it per kernel. burn **0.22 ships
      graph capture** for this purpose (P0 item), which is a far better bet than shaving kernels one at a
      time — this run's flash-attention A/B is the evidence that per-kernel substitution does not move
      this number. — https://gigagpu.com/cuda-graph-optimization-inference/
- [x] Evaluate Burn 0.21's `burn.toml` project config — per-subsystem tuning + a CubeCL kernel-validation
      layer without recompiling; useful as a debug switch for kernel-level parity hunts —
      https://burn.dev/blog/release-0.21.0/ *(2026-07-17 research)* Concretely, a `burn.toml` dropped at
      the project root parameterizes every internal subsystem with no code change / no recompile:
      **fusion's beam search**, **autotune aggressiveness**, **compilation-cache + validation modes**,
      **streaming concurrency**, and **memory-pool persistence**. The load-bearing one for us is the new
      **CubeCL kernel-validation layer** — it catches kernels that generate **out-of-bounds memory
      accesses** (the exact failure class behind a silent wrong-logits parity drift or a
      `STATUS_STACK_OVERFLOW`-adjacent GPU crash). Action when picked up: commit a checked-in
      `burn.toml` with validation ON for the parity/real-model test profiles (catch OOB in CI) and OFF
      for the benchmark profile (no validation overhead in the budget numbers), and re-confirm the
      budgets are unmoved by its presence.
      *(2026-07-21 research)* **Caveat found — `burn.toml` has no per-profile mechanism.** The documented
      schema is a single, global project-root file with flat sections (verified against the release notes):
      `[fusion.beam_search] max_blocks`; `[cubecl.autotune] level = "minimal"|"balanced"|"extensive"|"full"`,
      `cache = "local"|"target"|"global"|{file=…}`; `[cubecl.compilation] check_mode =
      "enforce"|"validate"|"auto"`, `cache`; `[cubecl.streaming] max_streams`; `[cubecl.memory]
      persistent_memory = "enabled"|"disabled"|"enforced"`. Validation is the `[cubecl.compilation]
      check_mode` knob (`"validate"` = the OOB-catching layer). So the item's "ON for test / OFF for bench
      **profiles**" premise isn't directly expressible in ONE file — the open question was whether the
      discovery rule allows a per-directory split.
      *(2026-07-24)* **Shipped — the per-directory split works.** The discovery rule read from
      cubecl-runtime 0.10 source answers the 07-21 question: `RuntimeConfig::from_current_dir` walks UP
      from the process CWD, `cubecl.toml` checked before `burn.toml` at each level, first hit wins — and
      cargo runs each crate's tests/benches with CWD = the package dir. So a repo-root **`burn.toml`**
      sets `[cubecl.compilation] check_mode = "validate"` (bounds-check every launch AND validate
      explicitly-unchecked kernels for OOB) arming the `crates/mummu` parity/real-model suites, while
      **`crates/mummu-bench/cubecl.toml`** opts the budget/bench crate back to the `auto` default so
      recorded numbers never carry validation overhead. Consumers run from their own CWD — untouched.
      Verified live: an A/B with a malformed root burn.toml makes a GPU test fail at config load naming
      the bad key (proof of discovery + parse, from BOTH crates' CWDs), the real-model GPU suite passes
      with validation armed (no OOB found — clean bill), and the budget gates hold their numbers from
      the opted-out bench crate (12.4 tok/s with the files ≈ 12.1 without; first run after a config
      change can read ~30% low while autotune re-tunes — re-run before believing a regression).
- [x] Evaluate **CubeCL's now-complete flash-attention kernel** for the decode/prefill attention step —
      the releases page reports a full implementation (causal **masking**, partitions, row-wise
      reductions, multi-plane ops). Mummu currently materializes attention explicitly (q·kᵀ → f32 softmax
      island → ·v); a fused flash-attention kernel collapses those into one dispatch, which is squarely
      the **fewer-kernels-per-step** lever the dispatch-bound decode note above is chasing (and it drops
      the O(t²) scores tensor at prefill). Gate strictly: the f32-softmax island is the whole reason the
      f16 parity holds, so any flash path must re-pass the parity harness (both legs) AND hold/beat
      `bench/BASELINE.md` before adoption. — https://github.com/tracel-ai/cubecl/releases *(2026-07-17 research)*
      *(2026-08-06) **Evaluated end to end, and rejected on measurement — the numbers are in
      `bench/BASELINE.md`.** It reaches Mummu as burn 0.21's `tensor::module::attention`, which the
      wgpu backend routes to `cubek`'s flash kernel through an autotune set (flash-blackbox-accelerated
      variants vs an unfused fallback). It is a genuine drop-in: `scale: None` asks for the op's own
      `1/sqrt(head_dim)` default — the same factor, and passing it explicitly would silently
      *disqualify* the flash kernel (burn-cubecl routes any custom scale to the fallback) — `is_causal:
      true` reproduces our mask exactly (its causal boundary aligns bottom-right, `col > row + (seq_k −
      seq_q)`, which IS the KV cache's rule at every `past`), and **the f32 island survives inside the
      kernel** (`AccumulatorPrecision::Strict(F32)`), so the whole reason f16 attention doesn't NaN is
      preserved rather than discarded. Implemented, proven equivalent by a new unit test against the
      explicit formulation written out longhand, then A/B'd (criterion, idle card, two runs per arm) —
      and reverted: f16 prefill @2048 −22 % and f16 TTFT −18 % (real wins, the accelerated plane
      matmuls have tiles to fill), but f16 decode **+11 %**, f32 decode +1.8 %, f32 prefill @2048
      **+6.0 %**. Decode is `seq_q = 1`, a matvec with no tile reuse where flash is pure overhead and
      (leading hypothesis) an opaque node the Fusion backend can't absorb the way it absorbs the
      explicit chain's scale/mask/softmax/cast. Adopting only the winning quadrant means a
      dtype-conditional fork in the hottest leaf function on a path **no strict parity gate covers**
      (the gates run f32 and GGUF-dequant-to-f32) — see the split item below. Kept from the work: a
      permanent **`ttft_prefill_2048` row** in the criterion bench and the budget gate (593 ms f32 /
      210 ms f16 recorded, ≤ 900 ms budget), the row where the attention formulation is visible at all —
      the ~36-token bench prompt makes a 62 KiB scores tensor, 2048 tokens makes 201 MiB.*
- [x] **Adopt flash attention for f16 prefill only, once f16 has parity coverage** — the winning
      quadrant of the 2026-08-06 evaluation above: `t > 1` (prefill) on an f16 ambient dtype is
      −22 % prefill @2048 and −18 % TTFT, and it drops the O(t²) scores tensor (201 MiB at 2048 × 12
      heads today, and it is the term that ends long-context prefill on a 16 GB card — a P6 fit lever,
      not only a latency one). Two prerequisites, both deliberate: (a) an **f16 parity leg** — every
      strict gate today runs f32 or GGUF-dequant-to-f32, so an f16-only numeric fork would ship
      unverified; the cheap shape is an in-process f16-vs-f32 first-forward agreement assert (the
      dtype-pinning work makes both aliases coexist — `real_mixed_dtype.rs` already does exactly this
      for one token) and the honest shape is llama.cpp at f16 on the `llama_ref` harness; (b) accept a
      dtype- **and** length-conditional branch in `GqaAttention::forward`, or find a formulation that
      isn't conditional. Re-measure first: the numbers are burn-0.21/wgpu-29-specific.
      *(2026-08-09)* **Prerequisite (a) is DONE — the honest shape, and it passed first run on both
      architectures.** New `tests/parity_f16.rs` (own binary: `GpuF16` locks the per-device dtype
      policy) runs the SAME strict comparison every other port passes, with our side loaded onto
      `GpuF16`: **Qwen2.5-1.5B Q4_K_M** — top-5 ids match llama.cpp **exactly in order**
      (785, 32, 16, 1249, 8420), 24-token greedy **byte-identical**, max |Δlogprob|
      **2.5284926197284596e-1**; **Qwen3-0.6B Q4_K_M** — top-5 exact in order
      (151667, 151644, 151645, 99966, 131545), greedy byte-identical incl. the `<think>` tokens, max
      |Δlogprob| **3.938617118639698e-1**. Both f16 numbers are *below* their f32 twins (2.66e-1 /
      4.02e-1), i.e. f16 adds nothing measurable on top of the reference's own Q8_K activation-quant
      noise — the f32-softmax island is doing its job. Enabling this cost only a refactor: the
      comparator moved out of `parity_gguf.rs` into a shared `tests/gguf_compare/` module (beside
      `llama_ref`, which `parity_lfm2.rs` still uses for transport only) and gained explicit `port` +
      `tolerance` parameters; the f32 legs re-passed unchanged (qwen3 bit-identical at
      4.015608155114805e-1).
      *(2026-08-09, same run) **Item CLOSED — rejected on correctness, and the parity leg built two
      hours earlier is what caught it.** With (a) in hand, (b) was implemented exactly as scoped: a
      `use_fused_attention(t, ambient, masked)` gate (`t > 1 && f16 && masked` — the measured
      quadrant, nothing wider) picking between a new `attend_fused` and the existing chain, extracted
      as `attend_explicit`; plus a CPU-backend unit test holding the two formulations to each other at
      four `(past, t)` pairs (they agree to 1e-5, so the bottom-right causal alignment and the implicit
      `1/sqrt(head_dim)` scale are right) and a gate test pinning the quadrant. **The A/B reproduced
      the win** — two runs per arm, same session, idle-ish card, f32 rows as an untouched control:
      f16 TTFT 24.9/24.6 → **21.0/20.8 ms (−15.6 %)**, f16 prefill@2048 240.6/239.5 → **224.2/221.3 ms
      (−7.2 %)**, f16 decode unchanged within noise (830.8 → 806.7 ms, and it cannot take the path by
      construction), f32 TTFT 98.2 → 98.0 ms / prefill 597.3 → 598.5 ms. **Then the f16 parity gate
      failed: Qwen2.5-1.5B Q4_K_M on `GpuF16` returns NON-FINITE logits through the fused kernel**
      (`logprobs_at`'s finiteness assert), while the same weights through the explicit chain are fine
      and llama.cpp-identical. So the 2026-08-06 reading that "the f32 island survives inside the
      kernel (`AccumulatorPrecision::Strict(F32)`)" does **not** hold in practice for the very model
      whose q·kᵀ overflow motivated the island — the fused path reproduces the pre-island 2026-07-11
      NaN. It is also model-dependent: **Qwen3-0.6B passed** through the same fused path (top-3 exact,
      greedy byte-identical, max |Δlogprob| 3.9386004209988457e-1 vs the explicit 3.938617118639698e-1
      — only the 5th tail id reshuffled), which is exactly what makes it unshippable as a rule in a
      shared leaf function: it would be correct for narrow models and silently NaN for wide ones.
      Reverted; the tree keeps the explicit chain. What would reopen this: burn 0.22 / wgpu 30 (the P0
      item — wgpu 30 lifts `SHADER_F16` to WGSL, changing which kernels are candidates at all), or an
      upstream fix that makes the kernel's score accumulation genuinely f32 for f16 inputs. Re-run
      `tests/parity_f16.rs` FIRST next time; the measurement was never the hard part.*
- [x] **Bisect the f32 decode drift: 54.3 → 60.0 ms/token since 2026-07-12** — the 2026-08-06
      re-measure found the f32 decode row 10 % slower than recorded while f16 read **2.7× faster**.
      *(2026-08-06, closed the same run — and it turned up something bigger than the drift.)* The
      2026-07-12 tree (`e44debf`) and the pre-dtype-pinning tree (`c1826e7`) were checked out and
      benched on the same idle machine: f32 reads **60.1 / 60.0 / 60.0 ms/token** across all three
      trees, so **f32 never regressed** — the 54.3 recorded on 2026-07-12 is not reproducible from
      that same code today, i.e. it was machine state (driver/OS/background), never a Mummu change.
      The f16 finding is the real one: `c1826e7` **panics `DTypeMismatch`** on the f16 bench leg, and
      `e44debf` reports f16 at 60.2 ms/token — a tenth of a millisecond from its own f32 row. That is
      the one-alias-per-process hazard (root-caused 2026-07-23, fixed 2026-07-30): this bench builds
      `Gpu` then `GpuF16` in ONE process, the f32 leg locked the per-device default dtype policy, and
      **the "f16" rows recorded on 2026-07-11 and 2026-07-12 were f32 runs wearing an f16 label** —
      which is exactly why they matched f32 so implausibly closely (70.9 vs 70.7, then 54.5 vs 54.3).
      Real f16 decode is **20.5 ms/token, 2.9× faster than f32**, and always was; the harness could
      not see it. Consequences folded above: the dispatch-bound item's f16 leg is retracted, and
      `bench/BASELINE.md` carries the three-tree table. The f16 *VRAM* figures are unaffected — they
      come from `real_f16.rs`, one alias per process, always genuinely f16. Standing lesson for the
      perf suite: **a measurement that agrees with its control to a tenth of a percent is evidence of
      a wiring bug, not of a null result.**
      *(2026-08-06, same run)* Guard added so this class of bug cannot recur silently:
      **`mummu-bench/tests/budget_f16.rs`**, an f16 budget gate in its OWN test binary (one dtype alias
      per process) that asserts `logits.dtype() == F16` before it believes a single number. Recorded
      21 ms TTFT / 16.9 tok/s, budgets 60 ms / 12 tok/s.
- [x] **Close the f16 autotune warm-up gap: 16.9 tok/s cold vs 48.8 steady** — building the f16 gate
      surfaced it. The gate prefills twice, then times 32 decode steps once, and gets 16.9 tok/s
      (~59 ms/token); criterion, which runs the same 32 steps across many samples, gets 48.8 (20.5
      ms/token). So an f16 session's **first ~32 tokens run at roughly f32 speed** and only then does the
      2.9× appear — the f16 path has many more autotune variants to try than f32 (whose same-harness gap
      is only 13.2 vs 16.7 tok/s). That is a real user-facing cost for a runner whose consumers open
      short-lived agent turns, and it is not a perf mystery so much as a caching question: CubeCL's
      autotune cache is configurable (`[cubecl.autotune] cache = "local"|"target"|"global"|{file=…}`,
      already in the repo-root `burn.toml`'s vocabulary) and a persisted, per-machine cache should let a
      cold process start warm. Route: measure whether a `global`/file-backed autotune cache carries the
      tuning across processes, and if so ship it as the default for consumers; if not, consider a
      warm-up prefill at model install. Gate on the budget rows like everything else.
      *(2026-08-09) **Measured, and the caching premise was wrong — shipped the warm-up instead.** The
      route's first branch is a non-question: CubeCL **already** persists autotune across processes by
      default (`[cubecl.autotune] cache` defaults to `target`; this repo's live cache is
      `crates/mummu-bench/target/autotune/`, written and re-loaded on every run), so a `global`/file
      location changes *where* the cache lives, never *whether* tuning carries. What the cold process
      still pays is **kernel compilation + pipeline creation**, which the wgpu runtime caches nowhere —
      cubecl 0.10 wires `CompilationCache` for the CUDA and HIP runtimes only, so the
      `[cubecl.compilation] cache` knob is inert on our path. No configuration can carry it; only
      spending it earlier can. New harness `mummu-bench/tests/warmup_f16.rs` measures the whole curve in
      one process (8 bursts × 32 decode steps, each burst a fresh cache + untimed prefill so KV length
      stays constant): **the first 32 tokens run at 12.5–16.3 tok/s, burst 2 onward is flat at
      37–41**, i.e. the cold tax is 2.5–3.0× and exactly ONE burst deep — nothing beyond it is
      recoverable in-process. So `budget_f16.rs`'s 16.9 tok/s is not a mystery, it IS the first burst.
      Shipped: **`CausalLm::warm_up(probe_ids, steps, device)`** — one prefill plus `steps` greedy decode
      steps on a throwaway cache, every step's argmax read back (an unsynchronized warm-up returns before
      the GPU runs anything), bounded by `MAX_WARM_UP_STEPS = 256`, default-implemented so every zoo model
      inherits it beside `sanity_check`. REAL-GPU proof (`mummu-bench/tests/warmup_api_f16.rs`, own binary
      because warm-up is a once-per-process effect): after a 4.21 s `warm_up(&ids, 32)`, a cold process's
      FIRST 32-token burst runs at **41.9 tok/s** vs the next burst's 41.0 — ratio 1.02× where un-warmed
      it is 0.33×. Warms the decode step (shape-stable at `t == 1`); prefill kernels key on prompt length,
      documented on the fn. The other half of the gap's premise — "48.8 steady" — did not survive:
      criterion measures 36.8 tok/s today and the same numbers come back on the pre-`cargo update`
      lockfile, so it is machine state, not a regression (see `bench/BASELINE.md`, incl. the measured
      f16-vs-f32 host-CPU sensitivity, +9.8 % vs +3.2 % for the same added load).*
      *(2026-08-09 research, to re-check when burn 0.22 lands)* The "no configuration can carry it"
      finding is a **cubecl-0.10-on-wgpu** statement, not a permanent one, and there are two routes to
      removing the residual cost rather than paying it earlier. (1) wgpu itself ships
      `Device::create_pipeline_cache` / `PipelineCacheDescriptor` (gfx-rs/wgpu #5293) — a driver-blob
      pipeline cache explicitly for "reducing program startup time" — so a cubecl-wgpu compilation
      cache is buildable upstream and is the thing to look for on the 0.22 / wgpu-30 bump. (2) CubeCL's
      documentation already describes **shipping a warm compilation + autotune cache with the binary**
      for a known deployment target, which for a consumer like Nanna (fixed Tauri build, known GPU
      classes) converts the cold start into a build-time cost. Verify the wiring before believing
      either: at cubecl 0.10 `CompilationCache` is constructed in the **cuda and hip** runtimes only
      (read from source this run), which is exactly why `[cubecl.compilation] cache` is inert on our
      path. — https://github.com/gfx-rs/wgpu/issues/5293 ·
      https://docs.rs/wgpu/latest/wgpu/struct.PipelineCache.html
      *(2026-08-28) **Route (1) landed upstream — read from cubecl-wgpu 0.11.0-pre.3's source, now
      in the tree.** The 2026-08-09 finding that `CompilationCache` is "constructed in the cuda and
      hip runtimes only" is no longer true: `cubecl-wgpu/src/compute/server.rs` builds a **persistent
      SPIR-V compilation store** — `compilation_store("vulkan", format!("spirv_{vendor}_{device}"))`,
      keyed per adapter — with an in-process pipeline cache mirroring it
      (`CompilationCache::mirroring(&spirv_cache)`), and the source says why the other arm is
      different: "WGSL is compiled by the driver on every run, so without the SPIR-V store there is
      nothing persisted for a switch to invalidate" (`CompilationCache::unbound()`). Two consequences
      worth acting on. **(a) It is gated on cubecl's `spirv` feature, which is exactly what Mummu's
      `vulkan-spirv` turns on** — so the default build is on the arm that now persists, and the
      non-Vulkan fallback is not. **(b) It caches the SPIR-V module, NOT the wgpu pipeline**: the
      `ComputePipeline` is still created per process, so this should shave the compile-to-SPIR-V half
      of the cold tax and leave pipeline creation. That is a measurable prediction, and the harness to
      test it already exists — `mummu-bench/tests/warmup_f16.rs` measured the whole curve (first burst
      12.5-16.3 tok/s, flat 37-41 from burst 2). Re-run it on pre.3 across TWO processes: if the
      SECOND process's first burst is faster than the first process's was, the store is carrying, and
      `CausalLm::warm_up`'s cost should drop rather than its need disappearing. Do this before
      touching route (2) (shipping a warm cache with the binary) — it changes what there is left to
      ship.*
- [ ] **A stale autotune cache is permanent, silent, and cost 21–27 % of f16 decode** — found while
      closing the item above, and it is the reason "just persist the autotune cache" is not a free win
      for consumers. This run's FIRST budget run happened on a contended machine (9.1 tok/s f32, failing
      its own gate before recovering to 13.1); autotune tuned under that contention, wrote its picks to
      `crates/mummu-bench/target/autotune/`, and **every later process loaded them and never re-tuned**.
      Deleting the directory and re-running the same code on the same machine: f16
      `decode_32_tokens` 1.0279 s → 0.8109 / 0.8371 s, while f32 was unmoved (1.9646 → 1.9797 s). CubeCL
      offers no invalidation, no re-tune trigger, and no confidence signal — the cache is keyed by
      (device, kernel, checksum), and a pick made under load is indistinguishable from a good one. That
      is a real hazard for a runner whose consumers ship a persisted cache to end users' machines, where
      the tune may happen during install (busy) and be believed forever. Routes: (a) re-tune on demand —
      an API to clear the cache root (Mummu knows where it is; `CacheConfig::root()` is public) plus a
      documented "re-tune" action in the consumer's settings; (b) pin the cache to a Mummu-owned location
      via `RuntimeConfig::set` (cubecl exposes a one-shot programmatic setter that must run before the
      first `get()`) so the runner controls invalidation rather than inheriting the CWD walk-up; (c)
      validate on load — time one warm-up burst against a recorded expectation and clear the cache when
      it reads far low, which the `warm_up` API already has the shape for. Gate any of them on
      `bench/BASELINE.md` like everything else. *(2026-08-09, measured this run.)*
      *(2026-08-09, same run) **Route (a) shipped: `mummu::tune`.*** `autotune_cache_dir()` reports
      where CubeCL will persist picks — read out of the very config CubeCL discovers
      (`CubeClRuntimeConfig::get().autotune.cache.root()` joined with the `autotune` segment
      `CacheOption::name` adds), so the path is right by construction rather than by a hardcoded copy
      of the discovery rule; `autotune_cache_report()` measures it (files + bytes, absent = empty, not
      an error); `clear_autotune_cache()` removes it and returns what it removed, which is the
      "re-tune GPU kernels" action a consumer's settings UI needs. Bounded and fail-loud throughout —
      a tree deeper than 8 levels or wider than 65 536 files is `TuneError::Implausible` rather than a
      long walk or a wide delete, and every path this module touches ends in the `autotune` segment by
      construction (asserted), so a misconfigured root cannot widen the delete. Documented honestly:
      it takes effect on the **next** process (a running one has already loaded the cache into memory).
      One new direct dep, `cubecl-runtime 0.10`, the same version burn 0.21 already resolves through
      burn-cubecl — feature-unified, zero compile-time cost, the `burn-store`/`wgpu` precedent.
      5 unit tests + a REAL-GPU proof (`tests/real_autotune_cache.rs`): it clears the cache, runs four
      512² matmuls with readbacks, and finds **3 files / 8 303 bytes** written to exactly the reported
      directory, then clears them again and confirms empty. That test deliberately touches
      `crates/mummu/target/autotune` and never the bench crate's — CubeCL's root is the walk-up from
      the process CWD, so the recorded benchmark numbers keep their own tuning. Still open here:
      (b) pinning the cache to a Mummu-owned location via `RuntimeConfig::set`, and (c) detecting a
      bad tune automatically rather than exposing the repair.
      *(2026-08-09 research)* **Upstream is moving on both halves, and it arrives with the burn 0.22
      bump — re-scope (b)/(c) then, don't hand-roll them now.** cubecl 0.11 adds
      **`CUBECL_AUTOTUNE_CACHE`** (PR #1423, "Disable persistent tune cache option"): an env var that
      bypasses persistent read *and* write and keeps tuning `in_memory_cache` per process. That is a
      cleaner (c) than anything we would build — a consumer that suspects a bad tune can run once with
      persistence off and compare, and a *test* harness can opt out entirely so a benchmark never
      inherits another run's picks (worth adopting for `mummu-bench` the moment it lands: this run's
      21–27 % f16 swing came from exactly that inheritance). Also in 0.11: **#1422 "Feat/autotune
      throughput"** + **#1408 "Peak device throughput"**, i.e. autotune scoring moves from latency to
      throughput against a measured device peak — plausibly *more* noise-robust, so re-measure the
      hazard's magnitude after the bump rather than assuming it persists. And CubeCL's own
      documentation frames the persisted caches as a **shipping** artifact — "ship a warm cache with
      your binary when you know the deployment target, so the cold-start cost is paid once at build
      time" — which is the mirror image of this item and worth evaluating for consumers with a fixed
      target (Nanna's Tauri build): a *good* tune shipped deliberately, rather than whatever the user's
      first busy minute produced. — https://github.com/tracel-ai/cubecl/pull/1423 ·
      https://github.com/tracel-ai/cubecl
      *(2026-09-23 research) **cubecl pre.4 closes two cache-poisoning routes, and one of them
      contradicts "warm every probe".**
      (i) https://github.com/tracel-ai/cubecl/pull/1621 adds `TunableSet::with_eviction`, a cache
      eviction the tuner runs **before every measured sample**, because a warm operand that fits in
      LLC is served from cache from the second launch on: a memory-bound kernel then reads at several
      times bus bandwidth, hits the set's throughput bound on the first candidate, and the round ends
      with a winner chosen on a read no real call ever gets. Measured upstream on a Radeon 8060S — a
      21 MB weight streaming at 124 GB/s cold was **tuned at over 400 GB/s warm, with only two rows
      ever compiled.** This is the exact inverse of the warm-probe rule we run every perf probe by,
      and both are right in their own place: warm for *measuring a decode we will really serve*, cold
      for *choosing between kernels*. Worth stating that distinction wherever the warm rule is
      written down.
      (ii) https://github.com/tracel-ai/cubecl/pull/1659: a throughput probe that failed to allocate
      used to fail **invisibly** — `initialize_memory` panicked on the device thread while
      `check`/`sync_buffers`/`sync` all answered `Ok`, the probe timed an empty pass, and
      `measure_peak_throughput` **cached that timing as the device's peak**. Probes now allocate in a
      persistent window outside the workload budget, failed reservations fail `check`, and errors are
      not cached. Since we install custom pools, this is a failure mode we were exposed to.
      Consequence for us either way: **a cache written by pre.3 should be distrusted and
      re-measured** after the port, not carried over. Also in pre.4, cubecl #1677 swaps `rusqlite`
      for Turso in the tune-cache persistence layer (pure Rust, no libsqlite3-sys, no `links`
      conflict) — with the caveat from its own issue that Turso is WAL-only, so `journal_mode =
      DELETE` silently does nothing and a shipped bundle keeps a WAL-mode header even after
      `wal_checkpoint(TRUNCATE)`. That matters precisely for the "ship a warm cache with the binary"
      route above.*

- [ ] **The 27B decode gap is still unexplained — but it is NOT a broken quantized matmul.**
      *(2026-08-23)* Measured against native Windows ollama on the same box and checkpoint: ollama
      **16.0 tok/s**, mummu **0.21 tok/s** (~76x). Five hypotheses tried, all **falsified**: host round
      trips (fixed, no effect), trunk-on-GPU (24.7 s/tok, worse), layer-granular `n_gpu_layers`-style
      placement (40.7 s/tok, worse), autotune-per-shape (`CUBECL_AUTOTUNE_LEVEL=minimal`, 31.8 s/tok),
      and a suspected upstream defect in wgpu quantized matmul (**retracted, see below**).
      **Retraction.** An earlier version of this entry claimed burn 0.22's wgpu quantized matmul was
      nondeterministically wrong at k=n=8192. That was an artifact of the probe, not the runtime: the
      probe **quantized GB-scale synthetic tensors on the device**, which production never does, and
      ran the card out of memory — and OOM panics were read as kernel unreliability. Re-probed along
      the real path (`examples/pack-precision-probe.rs`: packed bytes from `q4.bin`/`q8.bin` -> device
      -> matmul) at this model's true dimensions (hidden 5120, FFN 17408), **both Q4 and Q8 are correct
      and bit-identical across repeated rounds, native and dequantized alike, at 2.5-3 ms warm**:
      Q4 relative error 0.062, Q8 0.0057 against the pack's own f32 bytes. The lesson is the same one
      that cost this run four wrong turns — *a probe only proves what it measures*, and a synthetic
      probe that does not reproduce the production path proves nothing about it.
      What IS real from the server logs: under `fusion`, a fused autotune key
      (`FusedMatmulAutotuneKey { m: 16, n: 32768, k: 8192, elem_rhs: U32, num_ops: 16 }`) has **all 17
      candidate kernels fail to launch** — Cmma/Mma variants with "No tile size is available for the
      problem" (the packed weight is `U32`, so no tensor-core tile applies), unit fallbacks with
      "Shared memory budget exceeded: kernel requests 294912 bytes, hardware allows 49152". cubecl then
      cannot pick a winner and panics. Those n=32768/k=8192 shapes are **mummu's own fused expert
      slabs**, not the model's tensors. Related upstream: tracel-ai/burn#4949 (same "No tile size"
      family, unfixed). Avoided today by building without `fusion` (below).
      **Consequence:** the planner's `if policy == Q4 && backend == Wgpu { continue }` rule is a burn
      0.21-era exclusion with no current evidence behind it, and it is what forces this model to Q8
      (~13 GiB, which does not fit a 16 GiB card with activation headroom) when Q4 would be ~7.5 GiB
      and fit whole. Lift it; then place precisions per tensor rather than per model (next item).
- [ ] **`fusion` is a net negative on this path.** *(2026-08-23)* Built `mummu-serve` with
      `--no-default-features --features vulkan-spirv`: **4.32 s/tok vs 4.80** with fusion, and fusion
      additionally *killed whole requests* with `burn-fusion .../stream/execution/ordering.rs: Ordering
      is bigger than operations: ordering len 10, operations len 0`. The host install is now the
      no-fusion build. Fusion remains a default cargo feature for the library; revisit after the
      quantized-matmul defect above is resolved, since fusion is what turns 16 separate ops into the
      unlaunchable fused key.
      *(2026-08-25) Sharper, and it is now a **correctness** statement, not a perf one: with `fusion`
      on — mummu's DEFAULT feature set — the Qwen2.5-1.5B parity gate cannot run at all. The first
      forward dies on the same defect, `burn-fusion 0.22.0-pre.2
      stream/execution/ordering.rs:49 — Ordering is bigger than operations: ordering len 3,
      operations len 0, num_executed 0, optimization len 3`, raised on the `DSU-4-0` device runner and
      surfacing on the caller as `client.rs:200` unwrapping a `CallError`. The SAME gate on the SAME
      weights with `--no-default-features --features vulkan-spirv` passes: top-5 ids exact in order
      (785, 16, 32, 1249, 8420) against the committed Candle fixture, max |Δlogit| **1.0681152e-4**
      (bound 1e-3). So `fusion` in the default set is currently shipping a configuration whose parity
      is **unverifiable**, and every recorded parity number in this file was measured on a stack that
      no longer runs it. Two follow-ups, both `[ ]` below: decide whether `fusion` stays a default
      before 0.22 stabilizes, and run the gates on BOTH feature sets so this cannot hide again.
- [x] **The persistent autotune cache never worked on the host — a TOML escaping bug.** *(2026-08-23)*
      `cubecl.toml` wrote the cache root as a TOML **basic** string containing a Windows path
      (`"D:\Docker Containers\..."`), where backslashes are escape sequences. cubecl's response to a
      parse error is to *ignore the file silently*: `Ignoring "...\CubeCL.toml", which doesn't have the
      right format => TOML parse error at line 10, column 26`. The cache directory had **zero** entries.
      Fixed by using a TOML *literal* string (single quotes, no escapes). Worth generalizing: any
      Windows path in a config file needs `'...'`, and a config loader that ignores malformed input
      without failing loudly will hide this class of bug indefinitely.
- [x] **Mixed-precision residency: per-tensor Q8/Q4/Q2 on one device, sized to live VRAM.**
      *(2026-08-23)* The fit planner used to pick ONE precision for a whole model, which is the coarsest
      possible answer: this 27B needs ~13 GiB at Q8 (does not fit a 16 GiB card with headroom) and ~7 GiB
      at Q4 (leaves ~6 GiB of budget unspent). New [`mummu::mix`] assigns a precision **per tensor**,
      greedily demoting whichever tensor has the lowest `sensitivity x error-increase` per byte freed, so
      attention projections, the LM head and the edge layers hold Q8 while the bulk FFN slabs sit at Q4.
      The error model is measured, not assumed (`examples/ladder-probe.rs`, on a real 89 M-param pack
      tensor against the pack's own f32 bytes): **Q8 0.0058, Q4 0.0997, Q2 0.6226** relative. That
      steepness is why the planner spends budget keeping tensors off Q2 rather than spreading pain
      evenly. Block scales are counted — at Q2 an f32 scale per 32 values is **37%** of the tensor, so
      ignoring them overstates headroom by a third. 7 unit tests, including monotonicity (tightening the
      budget must never *raise* a tensor's precision, or the rebalancer oscillates).
      **`QuantPolicy` gained `Q2`** plus `demote`/`promote`/`LADDER`. Q2 is the bottom rung burn can hold
      packed in VRAM (cubecl has `Q2S`; there is no 1-bit type, so **Q1 would need a custom CubeCL
      kernel** and is not on this stack). No pack stores Q2 either — it is reachable only by requantizing
      a tensor that is already resident, which is exactly the pressure response.
      **Budget now tracks live VRAM.** New [`mummu::vram`] loads NVML at runtime (a missing DLL degrades
      to `None`, never a failed process start) and reports the card's *global* used/free — verified
      against nvidia-smi (16376/859/15516 vs 16376/541/15521, the delta being the probe's own
      allocation). `MUMMU_GPU_BUDGET_GB` became a **ceiling**, capped by what is actually free. This
      matters on a real desktop: Firefox, Discord, Steam, Docker and two driver overlays held enough of
      this card that a 9.8 GiB placement well inside its configured budget died with `out of device
      memory` mid-generation. Also added `backend::video_memory()` (DXGI `QueryVideoMemoryInfo`) —
      useful as a per-process ceiling but **not** as a free-memory reading: Windows permits
      oversubscription and reported a ~15 GiB budget while another process held 9 GiB of the card.
- [ ] **Blocked: the layered GPU path OOMs well inside its budget, and it is the allocator, not the
      weights.** *(2026-08-23)* With 10.03 GiB of weights planned onto a card with 15.2 GiB free and a
      3 GiB activation reserve, generation dies with `failed to reserve 19660800 bytes ... out of device
      memory allocating 263143424 bytes`. Tracing nvidia-smi through the load shows VRAM going
      **451 -> 15958 MiB within 3 seconds** — before the 52 s load finishes — so that is cubecl
      reserving its pool up front, not weights accumulating, and the failure is *inside* the pool.
      Ruled out: dequantize-per-matmul (the native quantized path is active; the "no usable native
      quantized matmul" line never appears). Next step is cubecl's memory-pool configuration
      (chunk sizing / fragmentation), not another placement or precision change.
- [ ] **Wire the mix to the running controller.** The pieces exist and are tested separately —
      `mix::plan` (what precision each tensor should be), `vram::memory` (what changed), and
      `adapt::Controller` (when to react, with its dwell and alloc-failure handling). Joining them is a
      rebalance step that requantizes resident tensors down a rung under pressure and re-reads them from
      the pack on the way back up. Note from the ladder probe: **promotion should re-read the pack, not
      invert a demotion** — the pack's Q4 measured 0.0997 against 0.1090 for Q8-then-requantize, because
      the pack quantized from the original f32 while a demotion compounds two roundings.
- [x] **Use every device that helps: the integrated GPU joins the placement, and the CPU stops being
      given quantized weights.** *(2026-08-23)* Measured first, on the decode shape with a real pack
      weight (`examples/device-throughput.rs`, warm, 89 M params):

- [x]       | device | ms | GB/s of weights |
      |---|---|---|
      | dGPU (RTX 4070 Ti SUPER, wgpu) | 1.59 | 35.1 |
      | iGPU (Radeon, wgpu) | 14.15 | 3.9 |
      | CPU (flex, f32) | 13.82 | 4.0 |
      | CPU (flex, Q8 native) | 244 | 0.2 |
      | CPU (flex, Q4 native) | 268 | 0.2 |
      | CPU (flex, F16 from pack) | 13.26 | 4.2 |

- [x]       Three findings, each of which changed the code. **(1) On burn-flex a quantized matmul is 18x
      slower than a float one.** Quantization exists to fit a device short of memory; the host has
      96 GiB and is short of speed. The CPU tier's ladder started at `Q8`, so a host given a large share
      of the clusters was pushed into its slowest mode exactly when it had the most work — now
      `[F32, Q8, Q4]`. Host-resident weights on the layered path load at **F16 straight from the pack**
      (the pack already stores `f16.bin`), which is the same speed as f32 at half the bytes.
      **(2) The iGPU is level with the CPU, not above it** — its value is that it is an *additional*
      worker. Run concurrently it held 14.3 ms while the CPU ran flat out, so there is no measurable
      contention for the memory controller. It now appears as `BackendChoice::IntegratedGpu` with a
      bounded slice of system RAM **subtracted from the CPU tier's budget**, since it allocates from the
      same pool. Placement on the 27B went from `996 dGPU + 1052 CPU` to **`996 dGPU + 885 iGPU +
      167 CPU`** — 885 clusters moved off the slow path.
      **(3) cubecl has no peer-to-peer transfer for wgpu**: `comm_init` and `send` on its server trait
      are `unimplemented!()`, so a direct dGPU -> iGPU move panics with a bare "not implemented". Added
      `backend::move_to`, which stages through host memory when both ends are accelerators and is a
      no-op otherwise. Without it a two-GPU placement cannot run at all.
- [x] **When the FFN is tiered, the trunk belongs on the host.** *(2026-08-23)* Lifting the stale Q4
      exclusion let the fit planner put the trunk on the card, which *starved the clusters of the only
      fast device*: a trunk on the GPU took 7.8 of its 9 GiB and left room for 302 of 2048 clusters,
      against 996 when the trunk stayed on the host. Measured 6.2 s/tok against 4.32. This is the same
      result as the earlier trunk-on-GPU experiment (24.7 against 4.8), now with a mechanism rather than
      a mystery: every cluster runs on every token, so the card holding more of them beats the card
      holding the trunk. The candidate order in the fit planner now tries the host first **when and only
      when the FFN will be tiered** — without tiering the whole model goes to one device and the fastest
      one that fits is simply right.
- [x] **Chat over a WebSocket, so a cold load survives Cloudflare.** *(2026-08-23)* Behind Cloudflare an
      HTTP response that produces no bytes for 100 seconds is cut with a 524 — and a cold `/api/chat`
      produces none for **minutes** while a 27B is read from disk and placed across devices. SSE does not
      help: the clock runs from the request and there is nothing to stream yet. Cloudflare does not apply
      that timeout to WebSockets, so `GET /api/chat/ws` carries exactly the frames `POST /api/chat` sends
      (`start_chat` is shared, so the two cannot drift) and the UI prefers it, falling back to POST+SSE
      only if the socket never opens. Verified end to end: `101 Switching Protocols` with
      `Server: cloudflare` and a `CF-RAY` header, deltas and a `done` frame.
      **The upgrade alone was not the fix.** An idle WebSocket is reaped too, so the server pings every
      15 s through the load — and the first implementation of that *did not work*: the heartbeat task was
      not polled **once in 557 seconds**, then fired 38 missed pings in a burst when the load finished, by
      which point the connection would already be gone. The load is minutes of CPU-bound work with no
      await in it, and as a plain async task it starved the runtime. Fixed narrowly, in `mummu::cache`,
      by wrapping **just the load** in `block_in_place` (guarded on a multi-thread runtime, since it
      panics on the current-thread flavor the tests use) — not by pushing the whole generation onto the
      blocking pool, which would have turned the async decode loop back into blocking work. Pings then
      arrive at 16/31/46 s and hold a 544-second connection. `MissedTickBehavior::Delay` on the interval,
      because a burst of late pings proves nothing to a proxy that already timed out.
- [x] **A server that says what it is doing: a merged log feed, a load bar, and RAM/VRAM gauges.**
      *(2026-09-17, v0.3.0)* The 27B answered in 121 seconds and the browser showed an empty bubble for
      every one of them. mummu-serve was printing `[mummu] load: 673/851 tensors — 14.46 GiB off the
      pack in 91s (162 MB/s)` the whole time — to stderr, where only `docker logs` could see it.
      **Capture is fd-level, so not one existing print had to change.** `logs.rs` dups fds 1 and 2, puts
      a pipe over them, and writes every chunk BACK to the original fd before classifying it: `docker
      logs` stays byte-identical, and a panic — which the runtime writes straight to fd 2 — lands in the
      ring like anything else. That last part is not hypothetical: the CUDA failure earlier the same day
      showed up ONLY as a panic on stderr, while `/api/health` still said `ok`. Request logging on both
      listeners shares the ring and one seq space, so `/logs` is a true chronological merge of server
      output and API calls; the middleware sits outermost, so it also records what the layers below
      reject. Docker's 30 s health probe and the ollama client's polling are recorded but flagged quiet,
      which hides them on the page — **and, as shipped, did not stop them taking slots in the one ring,
      so they could and did evict the load progress the page exists to show** (measured, and fixed in
      v0.3.1: see the end of this entry). **The page is public** (owner's call, 2026-09-18) —
      `mummu.basicautomation.io/logs`, no auth, so one response is capped at 512 KiB rather than
      rate-limited.
      **The bar reads atomics, not log text.** The loader prints once every 15 s — right for `docker
      logs`, hopeless for a bar that would freeze for a quarter of a minute at a time — so
      `mummu::progress` keeps the counts in relaxed atomics, updated once per tensor beside work that
      dequantizes a whole tensor, and `/api/logs` carries a `status` object beside the lines. **The
      phases that take the longest are counted too**, which took two passes to get right: a first-ever
      load spends ~58 s importing the pack and ~115 s partitioning FFNs (measured on qwen3.5-2b-q8)
      before the tensor count starts, and both of those reported `done 0, total 0` until `Importing`
      and `Partitioning` became counted phases of their own. The count carries its unit and its pass,
      because the tiered and partitioned paths count experts and layers rather than tensors: a bar that
      silently restarts at 0 reads as a hang. Published from the shared GGUF dequant pass, so Qwen2,
      Qwen3, Lfm2 and OLMoE get it too instead of a spinner.
      **NVML on linux — and deliberately NOT in the planner.** `vram::memory()` was Windows-only, so
      every GPU load in the container printed `residency: no VRAM reading — placement unverified`. It is
      `dlopen`'d now (`libnvidia-ml.so.1`, mirroring the Windows module including its cache-only-a-success
      rule), which feeds the gauges and makes the residency certificate real. But wiring it up also
      changes what `backend_budget` returns on linux — from the configured ceiling to
      `min(configured, free − margin)`, bringing the watermark/alloc-failed machinery alive on a shared
      16 GiB card — and that path had executed exactly zero times, since every test run is
      `MUMMU_BACKEND=cpu`. **A display change must not be a placement change**: the planner's use of the
      live reading sits behind `MUMMU_VRAM_LIVE_BUDGET`, default off, so v0.3.0 places exactly what
      v0.2.0 placed.
      **Build identity, because "is the new release deployed?" had no answer.** `/api/health` reported no
      version at all, and the workspace version had sat at `0.1.0` through v0.1.0, v0.1.1 and v0.2.0. It
      now reports `version` and the short sha — handed in through a docker `ARG`, because
      `.dockerignore` excludes `.git/` and a build script inside the image finds no repository to ask.
      The sha must carry its own `-dirty`: the build context is a copy of the working tree and the stamp
      is taken verbatim.
      **What the review rounds were actually for.** Five passes, and the findings that mattered were all
      the same species — *a panel that states something untrue is worse than no panel*. A retraction
      that raced a load and blanked its model name; a load that succeeded without a first token and
      reported `idle` while answering warm; a residency baseline that lost its freshness bound and would
      have printed a red `RESIDENCY SUSPECT` about a healthy load; a wedged NVML freezing the gauge not
      for a while but forever; and twice, a regression pin that could not fail — one searching a source
      file for a needle the test itself quoted, one exercising a primitive beside the rule it named.
      **v0.3.1 (2026-09-18): the quiet flag hid the polling but did not stop it evicting.** Six hours
      after the v0.3.0 deploy the live ring held exactly four hours (05:03 to 09:03), 97% of it polling:
      720 × `GET /api/health` and 245 × shim `GET /` (both quiet), plus 243 × `GET /` and 242 ×
      `GET /api/models` from a Glance monitor and a Kestra flow (both loud). The cold 27B load had
      already been evicted. Quiet requests now have a 500-line ring of their own (~80 minutes of
      that traffic) in the same seq space, so a read is still one chronological merge and nothing on a
      timer can take a slot from server output; `dropped` counts main-ring losses only, and everything
      `/api/logs` gained is a new field. Quiet is now a rule pinned by a table — a *successful* `GET` or
      `HEAD` of a page or listing (`/`, `/logs`, `/api/models`, `/favicon.ico` — now a 204 — the probe,
      the shim's four) — and every POST, the WebSocket upgrade and every non-2xx/3xx stays loud: the
      same window held scanners probing the public shim for `/.env` and `/.git/config`. Measured
      locally: after 13,440 quiet requests the startup lines, both chats and the scanner 404s were all
      still held, `dropped` was 0, and `/logs` had polled through all of it without drawing a single gap
      marker; a deliberate overrun of the main ring then drew exactly one, for exactly the 100 lost.
      **v0.3.2 (2026-09-18): a crashed GPU backend recovers by itself, and every surface says so.** The
      first cold load after the v0.3.1 deploy ran while deepseek-ocr held most of the shared 16 GiB card;
      with the live VRAM reading still off the planner placed `33/64 on GPU (cuda) (7.35 of 14.26 GiB)`
      anyway, and cubecl's device thread `DSD-0-0` panicked 30 times in six seconds with `failed to
      reserve 22020096 bytes of device memory: out of device memory allocating 261319680 bytes`. cubecl
      catches those panics on its own thread, so the loader returned `Ok` (`RESIDENCY SUSPECT: … card
      grew 0.00 GiB`) and every later chat panicked on its first read — `bytes: host access failed:
      Read("The server is in an invalid state … couldn't find resource for that handle: Memory locat…`
      — which reached the client as an HTTP 200 with an empty stream in 0.3 s, while the status object
      said `ready` and `/api/health` said `ok`, until a manual `docker restart mummu`. **Read from the
      cubecl source, that state is not sticky**: `ServerUnhealthy` is a per-stream error queue that the
      read reporting it drains (`mem::take`); what kept failing was the resident model, whose weights
      carried handles the device never bound. So the recovery is **unload and reload in-process** first
      (`mummu-serve/src/recovery.rs` has the evidence, line by line): a device failure — cubecl's failure
      text in a panic anywhere (a panic hook sees the ones cubecl swallows on its `DSD-*`/`DSU-*`
      threads, whose name says which device) or in a request's error; a kernel-gap panic mummu itself
      catches and retries (`nn/moe.rs`) is not one — drops the model and its residency note; a load
      counts only once the device has synced its uploads with no device failure under it, so an OOM
      fails as a load and never leaves a half-placed model in the slot; and a model loaded before the
      latest device failure is never served again, whether the failure arrived as a panic or as an
      `Err`: each is decided, and the model evicted, while the failing request still holds the model
      slot, so a queued request finds an empty slot or a refusal. **A process restart only when the
      reload did not hold** — a second failure on the same device with no token there in between (the
      poison, what clears it and that count are kept per device: a CPU load or token vouches for
      nothing on the card) — because a sticky CUDA error cannot be cleared in-process: exit 75 into
      Docker's `restart: unless-stopped`, at most once per 30 minutes, under a 20 s watchdog that
      `_exit`s a stuck exit, the history carried across the restart, so a co-tenant that still holds
      the card costs one restart, not a loop. Every
      client hears the truth: an `error` frame with a `recovery` field on SSE and WebSocket (and one
      even if a worker ends without a final frame), ollama's `{"error": …}` line when streaming and a
      503 body when not, an `error` phase in red on both pages — whose label renders what recovery is
      actually doing (`reload`, `restart`, `cooldown`, ...), never a fixed promise — and a 503 from
      `/api/health` saying why, which marks the container unhealthy and restarts nothing (no `autoheal`
      label). The chat page shows the error in the bubble, and a stream that ends with neither `done`
      nor `error` as a dropped connection. Before a self-restart the process leaves the restart history
      and its last log lines (header first, capped at 512 KiB) in a private dir in its own temp dir —
      the container layer, which a restart of the same container keeps — and only then, best effort
      with a 2 s bound, in `/models/.mummu-serve/` (the failing array must not be able to stall the
      exit); the next one replays the newer into `/logs`, marked `[previous process]`.
      `--features fault-injection` (never in the image; a test pins the Dockerfile) replays the
      incident on a CPU box, and did, under a shell loop standing in for Docker's restart policy: an
      injected load OOM answered the SSE chat with one `error` frame (`"recovery":"reload"`) in 2.1 s,
      `/api/health` went 503 and the phase `error`; the next WebSocket chat reloaded and answered,
      clearing both; two injected invalid-state reads in a row — a shim stream, then a WebSocket chat
      right after a clean reload — ended on ollama's `{"error": …}` line and a `"recovery":"restart"`
      frame, a chat during the exit got a 503, and the process exited 75 and was serving again 1 s later
      with the previous failure in its status and 62 replayed lines on `/logs`; two more failed loads
      inside the cooldown drew "will not restart again before 18:06:07Z" and no exit. After review, the
      production wiring is guarded by tests that drive the real engine (handler → `plan_fit` → `drive`
      → loader → generation) on a two-layer Qwen2 written per test: 30 one-line mutations of it — the
      stale-model predicate, the load check's mark, the per-device resets, the evictions, the
      refusals, the latch, the in-flight hold, the drain, the watchdog, the evidence cap — each fail
      at least one test. Live again on 127.0.0.1:18130 (release, 0.5B on the CPU, the same shell
      loop): an `Err`-path readback failure moved the epoch 0 → 1 and the next chat reloaded; a handled
      kernel-gap panic on `DSD-0-0` left the epoch, the model and a 200 alone; an idle OOM on `DSD-0-0`
      made the resident model stale and the CPU reload that answered did NOT clear the card's 503; two
      card load failures exited 75 2.4 s after the restart frame with a FIFO blocking the models-root
      copy, and the next process replayed 95 lines from its local copy and answered two more failures
      with `cooldown`, not a restart; an exit armed to hang was ended by the watchdog at 20.0 s, code
      75.
- [x] **Measure `MUMMU_VRAM_LIVE_BUDGET` on the 27B — measured, and ON in production.** *(2026-09-18,
      v0.3.2, DeepStack `mummu`)* The co-tenant was a throwaway container from the deepseek-ocr image
      holding a fixed amount of VRAM with torch, so the pressure was controlled rather than waited for.
      Every cold load read ~17 GiB off the array (126-171 MB/s; the page cache did not serve repeats).

- [x]       | flag | card | placement | resident | warm decode | outcome |
      |---|---|---|---|---|---|
      | off | free | 33/64 layers, 7.35 GiB | 113-141 s | 1.90-2.10 tok/s | ok |
      | off | 13 GiB held | planned 7.35 GiB anyway | — | — | **OOM; backend poisoned** (v0.3.2 recovers: error frame, 503, in-process reload once the card freed) |
      | on | free | 33/64 layers, 7.35 GiB | 113 s | 2.00-2.10 tok/s | ok — identical to off |
      | on | 10 GiB held | `budget 9.0 -> 3.1 GiB`, **8/64 layers, 1.78 GiB** | 58 s | 1.10 tok/s | ok — no OOM, residency certified |

- [x]       So the flag costs nothing when the card is free, and turns the day's crash into a model that runs
      at about half speed. That is the trade the owner wanted, so it is set in the live compose
      (`compose-linux/ai.yaml`, with the reasoning beside it; backup `ai.yaml.bak.20260918-vram-live-budget`).
      The code default stays OFF: this box's co-tenant pattern is what was measured, and a different
      host should get its own measurement before the default moves.
- [x] **A placement made under pressure never recovers when the pressure goes — and no budget is
      static any more.** *(2026-09-21)* Layer placement AND per-part precision are now one live
      decision, `mummu::mix::joint`: a multiple-choice knapsack across devices whose inputs are all
      measured — every device's seconds-per-pack-byte at every level it can run (a real projection
      timed at load, under the machine's contention; the host clamped to its DRAM floor), the
      activation-crossing cost, each layer's state at the context actually being served, and the card's
      capacity `K = total − Watermark(used − our reserved)`. The allocator residual the analytic terms
      miss is measured after every generation (vLLM's profile-then-budget), not reserved as a
      constant. Throughput is the objective; precision is bought only with capacity that can no longer
      buy a layer, within 1% of token time — so the host picks whatever level its kernels stream
      fastest (a float for one part, int4 for another if that is what it measures) and the card's
      leftovers go to the parts whose error costs most. `serve::placement` re-plans **before every
      request** (a long context or an image repairs the placement first, cheapest relief per byte —
      precision before layers) and **every 5 s at idle** (repair now; improve only when the saving over
      the last hour's tokens pays for re-reading the moved bytes, wanted three ticks running, two layers
      per tick). Moves re-read single layers from the pack (`qwen35::relocate_layers`), releases before
      arrivals with the freed pages returned to the driver in between. The vision tower is charged only
      when a request brings an image and is dropped after 10 idle minutes. Removed:
      `MUMMU_GPU_BUDGET_GB` (reported as ignored), `MUMMU_ACTIVATION_RESERVE_GB`, `MUMMU_VRAM_GUARD_GB`,
      `MUMMU_CTX`, `MUMMU_LAYER_PREFIX`, `MUMMU_HOST_LAYERS`, the `MUMMU_VRAM_LIVE_BUDGET` gate. Levels
      are what packs store and kernels run (f32, f16, int8, int4); f64 is never worth its bytes over a
      4.55-bit source, and f8 / 1-bit need a pack level and a kernel before the solver can pick them.
      The motivating case: v0.3.2 put 27/64 layers of the 27B on the card from a fixed 9 GiB cap less a
      1.36 GiB vision reserve held for text traffic, 0.62-1.9 tok/s.

- [x]       **Verified** *(2026-09-21, the serve image on the real card beside production, qwen3.5-2b)*:
      moving four layers to another device and precision and back matches fresh loads of each
      placement with max |Δlogit| = 0 (`tests/real_qwen35_relocate.rs`, host; the card leg needs the
      CUDA toolkit, which only the image carries). Cold load with production's 9.6 GiB as ambient:
      capacity 5.9 GiB, 24/24 layers on the card, residency 1.41 of 1.44 GiB, 11.4 tok/s warm. Cold
      load with a 4 GiB co-tenant: 15/24, then one repair (1 layer, 0.4 s) once the first generation
      measured its working set. With production grown to 11 GiB plus a 1.5 GiB co-tenant: 0/24 (capacity
      0.4 GiB); after the co-tenant left, the hold said why (`4.9 ms/token × 300 tokens < 2.3 s of
      re-reading`), and once traffic raised the horizon the idle watch moved 10 layers back in 2-layer
      steps of 0.4-1.8 s. That run also showed 10 -> 9 -> 10 churn at the boundary (a placed layer
      holds more than its plan), fixed by the dead band: improve only with one layer's room spare.
      Honest limits found: (1) the predicted ms/token counts weight streaming only — on the 2B, whose
      248k-vocab head outweighs all its layers and sits on the host, moving 10 layers predicted
      21.2 -> 16.6 ms and measured 5.1 -> 4.2-5.7 tok/s, i.e. nothing; (2) the card's probe measured
      Q8 at 490 GB/s against Q4 at 86 GB/s (the packed Q4 GEMV is the slow kernel there), so a roomy
      card now prefers Q8 — worth a kernel look; (3) the 2B all-host at Q4 (VNNI twins lazily
      repacked from the i8 slab, a second 4-bit rounding) ignores `think: false` and reasons at length.
      Follow-ups are the open items below. **v0.4.0 OOMed on its first production load** (1 GiB
      working-set prior; head and embedding at f32) and v0.4.1 fixed both — see the first item.
- [ ] **The pre.4 upload fix is for integrated adapters — this box does not get it, and that is the
      point of writing it down.** *(2026-09-23 research)* https://github.com/tracel-ai/cubecl/pull/1651
      makes Vulkan uploads write **straight into mapped storage** instead of going through a staging
      buffer and a queue submit: measured upstream at 256 MiB on an Iris Xe, 85.3 ms -> 31.7 ms
      (~2.7 -> ~7.5 GiB/s). Reading only the headline, it looks like the answer to the upload path
      this section has measured at ~4.2-4.4 GB/s. It is not, on this hardware: the direct copy is
      taken only where host memory *is* device memory, discrete GPUs keep `DEVICE_LOCAL` and the queue
      path unchanged, and it additionally needs an already-idle queue (non-blocking poll, never a
      stall). An RTX 4070 Ti SUPER is discrete, so the expected delta here is **zero** — do not spend
      a run A/B'ing it after the pre.4 port, and do not read a post-port upload change as caused by
      it. It DOES matter for consumers: a Nanna or laurelane build on an integrated Vulkan adapter is
      exactly the case it helps, so it belongs in the consumer-hardware story rather than in this
      box's numbers.
- [ ] **Placement follow-ups from v0.4.0/v0.4.1** *(2026-09-21)* — what the live runs and the incident
      left open, most consequential first.
      - [ ] **Verify placement changes on the 27B, and make that a gate.** v0.4.0 passed every test and
        a 2B end-to-end on the card, then OOMed on the 27B's first load: the 2B's working set is tiny
        and its head outweighs its layers, so neither bug (the 1 GiB prior, the f32 head) could show.
        Wants a scripted 27B cold-load check (placement line, residency, one coherent answer) run before
        any placement change ships, and a rollback image kept per deploy (none of v0.3.3 existed).
      - [ ] **The head is placed once, at load, and never moves.** It follows the last layer (reserved
        in the solve when it goes to the card) but is not a part in `joint`, so re-plans cannot move it
        and its time is not in the model. On the 27B it is 1.27 G params (~0.7 GiB at Q4); on the 2B it
        is larger than every layer together.
      - [ ] **The time model counts weight streaming only.** Predicted ms/token omits the head, fixed
        per-token overhead (dispatch, sampling, attention/recurrence compute) and host contention between
        probes: the 27B predicted 242.7 ms/token and ran ~550 (1.81 tok/s); the 2B's 10-layer move
        predicted 21.2 -> 16.6 ms and measured no change. Decisions compare placements, so a constant
        error mostly cancels, but the improve gate (4) multiplies the *predicted* saving by the horizon
        and so over-credits moves. Calibrate the model against measured decode (per-request ms/token vs
        predicted) and scale the saving by the ratio.
      - [ ] **Card resident overhead is under-modelled.** The prior is 5% (11.28 vs 10.82 GiB on
        v0.4.0's load); v0.4.1's first load planned 7.10 GiB and the card grew 8.94 (+26%, probe and
        pool pages included). Calibrate the card's resident multiplier from `in_use` after each load and
        move instead of a constant.
      - [ ] **The working-set prior is a constant fraction** (card/4). It is what makes a cold load fit,
        and it is replaced by the measurement — but it is still one number for every model. Derive a
        prior from the model's shapes (the analytic act/KV terms plus a measured per-architecture pool
        factor) and keep the persisted per-model value as the first source.
      - [x] **An idle server holds improvements.** The horizon `H` is tokens served in the last hour
        (floor 256), so after a co-tenant leaves a quiet server keeps its degraded placement until
        traffic returns (live: `30 -> 36 layers would save 33.5 ms/token, 8.6 s over the 256-token
        horizon — less than re-reading 1.35 GiB (13.5 s at 107 MB/s)`). Right by (4) as written, but the
        first request after the quiet pays it. Consider pricing idle re-reads only by the disk
        contention they cause, not by request latency they do not add.
        *(2026-10-01) Fixed by the system scheduler: idle improvements are priced over a 65 536-token
        horizon (`IDLE_HORIZON_TOKENS`), so a free card is taken back two layers a tick. It was costing
        production the whole card: the 27B slid to 0/64 layers on 2026-09-30 after a co-tenant took
        VRAM, and every regrowth after was held against re-reads priced at 9 MB/s (`2 -> 8 layers would
        save 39.2 ms/token … less than re-reading 2.36 GiB (288.8s at 9 MB/s)`).*
      - [ ] **Card Q4 is the slow kernel.** The CUDA probe measured Q8 at 450-490 GB/s against Q4 at
        86-290 GB/s, so the packed Q4 GEMV on the card is slower per byte than Q8; a roomy card now
        prefers Q8, and a tight one pays for Q4's slowness. A kernel look (and a warm-cache re-probe:
        the 86 GB/s runs had a cold autotune cache).
      - [ ] **Host Q4 quality on small models.** The 2B entirely on the host at Q4 ignores
        `think: false` and reasons at length; on the card at Q8 it answers directly. The host twins are
        lazily repacked from the i8 slab (a second 4-bit rounding, logged at every load) — register them
        from the float level at load, and give the solver a quality floor per model size rather than one
        Q4 floor.
      - [ ] **MoE tiers and the other planners still use `free_for_new`.** OLMoE's expert tiers, the fit
        planner and the non-layered qwen35 path budget from the live card but are not joint-solved and do
        not re-plan; the integrated GPU keeps its `MUMMU_IGPU_BUDGET_GB` default (8 GiB).
      - [ ] **The card leg of `real_qwen35_relocate` has never run.** The host has no CUDA toolkit for
        NVRTC (only the image does), so moves onto the card were verified only through the serve image's
        end-to-end run, not the logit-equality test. Run it in the image, or install the toolkit.
      - [ ] **Moves read the pack, never the host copy.** Promoting a host layer to the card re-reads
        it from the array (~107 MB/s here) even when the same precision is already in host RAM; a
        host->card copy at PCIe speed would make improvements ~50x cheaper and change what (4) admits.
      - [ ] **A `placement` view on `/logs`/status.** Placement is only visible as log lines; the status
        object should carry layers-per-device, the parts histogram, capacity/guard/residual, and the last
        hold reason.
- [ ] **What v0.3.1's review left open on `/logs`** *(2026-09-18)* — none blocked the deploy; each is
      a way the page can still lose or misstate history. (1) **A LOUD flood still evicts the load**: 404s
      stay loud by design, so one scanner sweep of more than 2000 paths on the public shim pushes the
      cold-load lines out of the main ring — the thing v0.3.1 fixed for polling, still open for probing.
      A third ring for error responses, or a small reserved share for server output, would close it.
      (2) An open tab that trims loud rows after a main-ring overrun also drops the quiet rows in front of
      them, so its "show health/poll traffic" view loses its probe history until a reload
      (`logs.html` `trim`). (3) `dropped` counts main evictions after `since` including those past the
      page's own last line, so an API client paging with a small `limit` is told about the same loss
      twice; the embedded pages page with the full limit and never see it. (4) Two guards are missing:
      nothing pins `oldest` as the minimum over BOTH rings (the restart replay depends on it), and
      nothing checks that the middleware hands `quiet_request` the real response status. Also worth
      knowing: the quiet rule ignores latency, so a successful `/api/models` that takes 30 s under a cold
      load's seek storm is hidden by default.
- [ ] **What v0.3.2's review left open on self-recovery** *(2026-09-18)* — two reviewers said ship;
      none of these blocked it. (1) **Guards still missing** at five production sites: deleting drive's
      `Ok(Err(e)) if e.needs_decision()` arm (an Err-path failure is then decided only AFTER the slot is
      released); the in-flight hold on the WebSocket and both ollama-shim paths (only native SSE is
      tested); the `recovery::supervised(&root)` call in `main.rs` and `serve_on`'s
      `install_panic_hook()` (delete either and the suite stays green while production loses the
      self-restart); which device drive charges a request-path failure to; and the rule that ANY epoch
      movement fails a load. (2) **A stale reload of a tiered model keeps the old tier runtime** —
      `likely_cold` is false for the same key, so `clear_tiers_if_slot` is skipped and the old
      `ExpertPool` keeps its GPU experts while the loader builds a new one (the production 27B is
      layered, not tiered, so it is unaffected; OLMoE-style models are not). (3) The evidence header
      stamps `exited_at_ms` when it is rendered, and the watchdog's own line is never persisted, so a
      hung exit looks ~20 s earlier and clean on `/logs`. (4) The pages' red label still says "GPU"
      for a failure charged to the host, and a `[previous process]` note can outlive a load on another
      device. (5) Any device panic evicts the resident model even when its weights are intact (a
      transient activation OOM after a verified load) — a conscious trade-off that costs one ~2-minute
      reload; worth revisiting once `MUMMU_VRAM_LIVE_BUDGET` makes such OOMs rare. Closed before the
      tag: the exit no longer writes to the models root when the local copy is on disk (the array's
      failing sda could hold `_exit` in uninterruptible I/O), and the client sentence no longer says
      "unloaded the model" after a load that never finished.
- [ ] **The gap to a fused runtime is a KERNEL problem, not a placement one — measured, and the reason
      scheduler tuning stops here.** *(2026-08-24)* Five measured iterations took the 27B from 4.88 to
      **3.91 s/token** and moved the discrete GPU from 996 to **1784 of 2048 clusters**. Then the
      measurements said to stop. `examples/cluster-overhead.rs`, one full-width FFN matmul on the 4070
      Ti SUPER, warm:

- [x]       | rung | ms | vs f32 |
      |---|---|---|
      | f32 | 1.68 | 1.00 |
      | Q8 | 1.60 | 0.95 |
      | Q4 | 1.64 | 0.98 |
      | **F16** | **1.09** | **0.65** |

- [x]       **Quantization buys capacity and no speed.** Decode is bandwidth-bound, so a 4-bit weight moving an
      eighth of the bytes should be ~8x faster; it is not, because burn's quantized matmul materializes
      f32 regardless. Effective bandwidth makes it plain: **221 GB/s** counting f32 bytes against
      **34.6 GB/s** counting the Q4 bytes actually stored, on a 672 GB/s card.
      That reproduces both sides of the comparison exactly. mummu moves 108 GB/token of f32-equivalent
      traffic (~489 ms at 221 GB/s); ollama moves 16.9 GB/token of 4-bit traffic (~62 ms at 272 GB/s),
      and 62 ms is what ollama measures. **So the entire model on the fast card with zero transfers is
      still 7.7x short of ollama before placement enters the picture.** Scheduling was optimizing a term
      that is not the bottleneck.
      **F16 is faster but not exploitable while capacity binds**: 1.55x per matmul against 3.2x the
      bytes, so all-Q4 (2048 clusters resident, 264 ms) beats all-F16 (1811 resident, 237 spilled,
      272 ms). The scheduler already lands on the right side of that, and `mix`'s phase 2 promotes into
      F16 automatically once a model fits — no change needed.
      **What is left, ranked by measured size.** (1) A CubeCL matmul that reads packed weights directly,
      the way llama.cpp's Q4_K kernels do — worth the 6.4x traffic ratio, and the only route to parity.
      (2) Wider FFN clusters: 2 x 8704 costs 1.33x fused against 32 x 544's 2.36x, so ~1.8x, but cluster
      width is a pack-time choice and needs a repack. (3) Everything else measures under 1.2x.
- [x] **The ~28 ms/layer merge wait was the GPU's real compute time, hidden behind wgpu's
      deferred-mapped readbacks — found after seven falsified theories, and it re-ranks nothing:
      the packed kernel was already the answer.** *(2026-08-25)* wgpu's `into_data` returns in 1-4 ms
      while the FIRST CPU TOUCH of the returned bytes blocks on the GPU fence
      (`examples/mapped-wait-probe.rs`: first touch 27.0-27.5 ms behind a queued GPU chain, three
      rounds). So every drain design paid the remote FFN's device time at whatever op first read the
      bytes — which is why the cost was thread-agnostic, migrated between profiler scopes as code
      moved, and ignored VRAM budgets (13 vs 15 GiB both churn and both stall), timer resolution,
      thread priorities, and every queue theory. Falsified along the way, each by measurement or
      source reading: GPU-wait-at-join (worker clocks), lazy cross-backend moves (`read_sync` in
      dispatch), flex laziness (type-level), stderr/backtrace locks (quiet run), pool-panic churn
      (zero-panic run stalls identically), Windows timer quanta (`timeBeginPeriod(1)` changed
      nothing), cubecl's bounded 32-slot device queue (burn-flex has no cubecl channel — its ops are
      inline on the calling thread), and worker core starvation (an above-normal-priority worker
      submits at +0.5 ms and the join still waits the full fence).
      The layer timeline (`MUMMU_TRACE_LAYER`) closed it: on remote-heavy layers the planner keeps
      ~1 local cluster, the caller reaches the join at **+1.2 ms**, and the GPU needs **~26.5 ms**
      for its 28-29 clusters — nothing exists to overlap against. Per-cluster at m=1: **dGPU
      0.91 ms vs host 0.40 ms** — the discrete GPU is 2.3x SLOWER per cluster than the CPU it
      relieves, the latency-side face of the 7.7x bandwidth measurement above. Scheduling is DONE:
      enqueue-first ordering, deferred join, fence absorbed on the worker, priority boost — all in
      place, all correct, all irrelevant next to the kernel. What ships from the hunt: the
      third-design drain in `nn/moe.rs` (per-executor readback INSIDE the kernel-gap catch — the
      panic surfaces at the read, so the old catch around the compute could never see it; plain-f32
      accumulate on the worker; bytes built on the caller's captured device with the readback's
      dtype), `mapped-wait-probe` + the timeline trace as permanent instruments, and a corrected
      account in the drain's design doc. The radial-lookahead alternative (start layer L+1 on the
      known prefix during L's drain; exact for the parallel component under RMSNorm's radial split)
      was built flag-gated in verify mode and retired on its own kill criterion: acceptance 0% at
      1e-2, worst rel err 0.71, ||b_perp||/||a|| 0.17-0.75 against a ~0.05 viability bar. Interim
      lever worth a planner experiment: clusters on the HOST are 2.3x cheaper than on the dGPU at
      m=1, so shifting remote clusters host-ward wins latency wherever host memory allows (Q4-on-host
      would clear the F16 budget wall); the real fix stays (1) in the ranked list above.
- [x] **The packed m=1 GEMV shipped — on every backend — and it un-hid two more starved service
      threads. Warm decode 4.03 -> 3.19 s/token; the pool churn is dead.** *(2026-08-25)*
      `nn/packed_gemv.rs`: a `#[backend_extension]` op reading the stored quantization directly —
      a `#[cube]` wgpu kernel (one unit per packed u32 word: one word + one shared scale + one x[k]
      broadcast -> eight FMAs, no cross-unit reduction; parity 4e-7 against dequantize-then-matmul
      at production shapes), a rayon i8 GEMV over flex's unpacked storage, and a Fusion CustomOpIr
      wrapper. Wired into the cluster executor and `qlinear` under the existing downgrade contract
      (`MUMMU_PACKED_GEMV=0/off/false` reverts). Prefill runs row-by-row through the same exact op,
      so the dequantize-first fallback's ~260 MB transients never exist — VRAM pool panics went
      505-710 per run -> **0**.
      With real GPU work sub-millisecond, the residual ~26 ms fence decomposed into thread-priority
      bugs, not device time: cubecl's `DSD-*` device server AND cubecl-wgpu's unnamed poll thread
      (the one that signals readback-map completions) both starved at normal priority behind the
      trunk's spinning gemm herd. `backend::boost_device_server_threads()` raises the named servers
      after load; mummu-serve starts the global rayon pool with every gemm worker at BELOW_NORMAL,
      so microsecond-scale service threads always preempt spinners. Fence 26.5 -> 8.7 ms/group.
      Then the host slab flipped to Q4 (i8-resident, 3.6x less RAM than the F16-widened slab;
      `MUMMU_HOST_SLAB=f16` reverts) with the planner pricing flex residency at its true 9/5 of
      packed bytes. Measured sum on the 27B, same session, quiet box: warm **3.19-3.25 s/token**
      from a 4.03 baseline, cold request **139 s** wall (from ~450), host RAM **-14 GiB**, plan 552
      host + 1496 wgpu clusters.
      **Read that pair as a within-session RATIO, not an absolute.** Re-measuring the identical
      commit hours later on an idle box gave **3.46-3.57**, and merged main gave **3.65-3.77** —
      the same binaries, drifting ~10% between sessions. Worse, the first run after a 20 GB cold
      load measured **4.70-7.66** while the machine was still settling, a 2.4x spread that would
      read as a catastrophic regression to anyone comparing it against a number from another day.
      This box's decode gate is only meaningful as (quiet, warm, >=3 runs, same session), and a
      cross-session absolute is worth about +/-10% at best. A bisect against the pre-merge commit
      cleared the 2026-08-25 nightly of the apparent 13% loss: the residual ~5% does not separate
      from noise at this sample size. Standing figure for main: **~3.5-3.8 s/token**, ~59x off
      ollama's measured 16.0 tok/s on this box and checkpoint.
      Next, ranked: (1) the residual ~8.5 ms/group fence — suspected polling handoff, worth a
      timeline pass now that priorities are clean; (2) SIMD the flex i8 inner loop (mlp.* is
      ~3.3 ms/call, still ~4x off the traffic bound); (3) a real m<=64 packed GEMM for prefill;
      (4) the CPU trunk (delta.proj 13.8 ms/call is now the top scope) — relocation or Q8+GEMV;
      (5) MTP/NextN. The 62 ms/token ollama wall still requires the trunk off the host.
- [x] **The 16.0 tok/s ollama baseline was stale, and the real gap is ~28x, not ~59x — plus ollama's
      own placement is now measured, and it is the whole ballgame.** *(2026-08-25)* Re-ran ollama
      0.32.15 on the SAME checkpoint it serves (`hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_S`, 15 GB
      resident) with mummu stopped so the box was uncontended. Decode, three warm runs off
      `eval_count/eval_duration`: **7.81 / 8.15 / 8.23 tok/s = 128.0 / 122.6 / 121.5 ms/token** —
      HALF the 16.0 tok/s this roadmap has quoted since 2026-08-23 and used as the denominator in
      every gap calculation since. Against mummu's ~3.5-3.8 s/token that is **~28x, not the ~59x
      reported earlier today**. The lesson is the one recorded two entries up, applied to the other
      side of the comparison: a cross-session absolute is not evidence, and quoting a two-day-old
      opponent number while carefully re-measuring your own is how a gap gets overstated 2x.
      **`ollama ps` reports `13%/87% CPU/GPU` at 4096 context, holding 15161 MiB of the card's
      16376.** Two structural facts fall out. (1) **ollama fills the card to 92.6%; mummu reaches
      46%.** Our budget is `min(configured, live_headroom(2 GiB)) - ACTIVATION_RESERVE(3 GiB)` =
      7.5 GiB of weights where ollama places ~11.2 GiB — we reserve 5 GiB of a 16 GiB card that
      ollama runs on 1.2 GiB of headroom. The 3 GiB reserve was sized for dequantize transients the
      packed GEMV deleted (pool panics 505-710/run -> 0), so it now guards nothing. (2) **ollama
      splits by LAYER; mummu splits by tensor ROLE.** ollama runs 87% of whole layers on the GPU and
      13% on the CPU. mummu puts the entire trunk — attention + delta-net, all 64 layers — on the
      host and only tiers the FFN, so it pays host latency 64 times per token no matter how many
      clusters land on the card. That is exactly the measured shape: trunk 58% of the token.
      **Consequence: re-try layer-granular placement.** This roadmap records it as tried and worse
      (40.7 s/tok, 2026-08-23) — but that was measured when every quantized matmul dequantized to
      f32 (0.91 ms/cluster), before the packed GEMV, before the readback-fence and thread-priority
      fixes, and before VRAM churn hit zero. The verdict was earned in a regime that no longer
      exists, and it is now the single highest-value experiment on the list, ahead of the
      `ACTIVATION_RESERVE` cut (which it also subsumes).
      Also worth noting for both engines: available VRAM drives everything here. The 2026-08-23
      ollama reading of 16.0 tok/s is plausibly a run where the desktop left it enough card to place
      100% of layers; today it had to spill 13% to the host and halved.
- [x] **Layer-granular placement was never actually tried, and it is ~2x the cluster path — but for a
      reason that indicts the clustered decomposition rather than crediting the GPU.**
      *(2026-08-25)* The 2026-08-23 verdict (40.7 s/tok, "worse") measured a degenerate
      configuration: `plan_fit` prefers a HOST main whenever tiering is on — a rule earned by real
      measurement, but one that prices the card in FFN CLUSTERS, which is the other path's currency.
      Handed a CPU main, `build_layered_qwen35` places all 64 layers on the host: 90.72 GiB of f32
      and an OOM on the embedding. Fixed by planning layered placement onto the accelerator (it
      spills by construction, so "does the trunk fit?" was the wrong gate), plus a tunable
      activation reserve (1.5 GiB default, `MUMMU_ACTIVATION_RESERVE_GB`), no float fallback rung on
      an accelerator, and a quantized on-card ceiling.
      Measured, same quiet box, 3 warm runs each: **layered 1.72-2.12 s/tok against cluster
      3.35-3.77** — the fastest this model has decoded. **Read the mechanism carefully: the card is
      still EMPTY during those runs** (VRAM flat at the desktop baseline). The win is therefore one
      full-width 17408 matmul per projection on the host, instead of 32 narrow 544-wide cluster
      matmuls plus cross-device merges. **The clustered decomposition currently costs more than it
      buys**, which is the standing warning in the item below, now with a number against it.
      **Also closed: a host-Q8 landmine.** A `Cpu @ Q8` fit plan decoded at **82-90 s/tok**, because
      Q8 declined the Q4S-only packed GEMV and fell into burn-flex's dequantize-per-op path. The
      packed GEMV now covers Q8S too (one comptime switch over values-per-word; GPU parity 3.7e-7
      and 3.9e-7 at production shapes).
      **OPEN, precisely characterized.** The layered load emits ~1000 identical
      `failed to reserve 356515840 bytes` panics and the card ends up holding nothing while the
      planner reports 44/64 layers placed. 356515840 = 5120*17408*4 — ONE FFN weight at f32, which
      exceeds **wgpu's 256 MiB max buffer size**. So it is a buffer-size ceiling, not memory
      exhaustion, and no budget tuning will move it. Ruled out by measurement, in order: the mix
      ceiling (`Kind::Fixed` pins 353 tensors at Off regardless), the `unwrap_or(level)` float
      fallback, and residency accounting (`pack_layer_bytes` already charges numel*4 for floats).
      Remaining suspect is the loader materializing f32 on-device before quantizing — the failure
      mode this roadmap already records twice — which wants the pre-quantized pack bytes
      (`tensor_cols`/`tensor_rows`) the cluster path uses. Until then production stays on the
      cluster path, because the layered cold request still returns zero tokens.
      **What that implies for the ollama gap.** ollama runs 87% of layers on the card at
      121.5-128 ms/token. Layered placement is the same shape and is already 2x our best hybrid
      while using NO GPU at all. Getting its layers actually resident is the highest-value item on
      this list by a wide margin.
- [x] **Layer-granular placement now works and is the fastest valid configuration: 2.25 s/tok
      against the cluster path's 3.35.** *(2026-08-26)* The loader was asking ONE device for the
      whole model at f32 before placing anything — 100.20 GiB by manifest arithmetic against ~13
      GiB usable, a 7.7x overshoot, so ~1000 allocations failed and the card held nothing while the
      planner reported 44/64 layers placed. Building the skeleton on the host and letting
      `assign_param` place each tensor (they are dead allocations: every one is overwritten before
      any reader sees it) fixes it. Card now holds 10.66 GiB against 9.36 planned, zero panics.
      Measured, quiet box, 3 warm runs each, counting ONLY runs whose residency certificate passed
      and whose decoded text was inspected:

- [x]       | configuration | s/token |
      |---|---|
      | **42 layers on GPU, host Q4** | **2.25-2.40** |
      | 42 layers on GPU, host F16 | 2.45-2.60 |
      | 39 layers on GPU | 2.89-3.08 |
      | cluster hybrid | 3.35-3.77 |
      | 0 on GPU, host Q4 | 4.18-4.21 |
      | 0 on GPU, host F16 | 4.86-5.76 |

- [x]       Monotone in card occupancy. Host RAM 63.5 -> 48.4 GiB. Gap to ollama on this box
      (121.5-128 ms/tok) is now **~18x**, from ~28x when this work started and 76x as first logged.
      **Three corrections worth keeping.** (1) The "340 MB exceeds wgpu's 256 MiB max buffer size"
      diagnosis was WRONG — cubecl's Vulkan path sets that limit to u64::MAX and the error is a
      memory-pool OOM. Two peer reviews inherited that premise from this log and built tiling
      machinery (`k*`, TILEGUARD) on it; none was needed and none was written. (2) Host layers
      belong at Q4, not F16: 4.18 against 4.86-5.76 at 1.125 B/param instead of 4. The standing
      "quantized on flex is 18x slower" rule described the dequantize-per-op path that
      `nn::packed_gemv` replaced. (3) **A run measuring 1.72-2.12 s/tok with the card empty was
      believed for three cycles and used to justify defaulting layers OFF the accelerator. It was
      producing EMPTY completions.** Timing a model whose output nobody checks is not timing
      anything. The residency certificate and the output check both exist because of that, and the
      placement default now follows a probe that prices each device at the precision it will
      actually hold.
      Next, ranked: (1) the cost probe should price a whole LAYER rather than one projection — the
      DeltaNet trunk profiles worse on the card (delta.proj 5.83 -> 10.41 ms) and the current probe
      cannot see that; (2) chunk prefill, whose unchunked activation peak is ~855 MB of the
      computed reserve and therefore several layers of card space; (3) the packed GEMV is still
      0.6-0.7x on the gate/up shape (1496 units each walking 5120 k-steps serially) — a k-split
      with plane reduction is the obvious fix and would move the whole ranking.
- [ ] **Dense -> MoE on import, a third (nested) axis, and the maximum useful nesting depth — answered
      with this repo's own measurements.** *(2026-08-26 research)* Framing: layers are rows, each
      depending on the last; MoE experts are columns, independent within a row, so striping columns
      across devices avoids waiting on a slow peer. All three questions are well posed and mummu is
      further along than it looks.
      **(1) Dense -> MoE is already half-built, and the exact-identity version is the only one that
      passes the parity gate.** `partition.rs` does balanced k-means over FFN columns into 32
      clusters/layer with an exact permutation split — that IS MoEfication (Zhang et al. 2022): a
      permutation `P` with `PP^T = I` makes the all-experts sum reproduce the dense FFN bit-exactly,
      which is why the pack survives parity today. What is missing is only the ROUTER: every cluster
      currently runs on every token (dense mode). The scaffolding for a lossy router already exists —
      `ExpertExec::gate_energy` plus `ffn_skip_tau` in `nn/moe.rs` are precisely the activation-norm
      score and threshold that MoEfication and D2DMoE (NeurIPS 2024) prescribe. Wiring it is the
      cheap increment; it must stay opt-in and quality-gated, because it is the first lossy thing in
      the pack.
      **(2) The third axis is the shape mummu already has, minus one router.** Remote clusters are
      fused per (layer, device) into ONE bank, so the outer axis (device group) and inner axis
      (clusters within the bank) both exist; inner work never crosses a device. Adding
      `p(e|x) = p(g|x) p(e|x,g)` (Hi-MoE style) means an outer router on the host and an inner
      router per device, with cross-device traffic of K_out activations rather than K_out*K_in.
      Worth recording as research: SVD-block conversion that is born device-striped (experts cut
      from the singular basis, widths set by each device's residual capacity, so no second placement
      pass), and Kronecker/CP factorization where the group factor is device-resident and the small
      factor is the movable cell. Both are gated behind the kernel floor below.
      **(3) Maximum nesting depth on THIS runtime: D* = 2, sometimes 3, never 4 — and we can prove
      it from measured constants rather than theory.** The binding constraint is not memory or
      communication volume, it is the dispatch and host-staging floor. Measured here: 32x544 narrow
      matmuls cost **2.36x** one fused 17408-wide matmul; the cluster hybrid (3.35-3.77 s/tok) loses
      to whole-layer placement (2.25); the merge fence was 26.5 ms/group before the thread-priority
      fixes and 8.7 ms after, against a GPU FFN of ~0.1 ms; and cubecl has no peer-to-peer for wgpu,
      so every cross-device hop stages through the host. A level is worth adding only if its units
      are fat enough that one local matmul hides a staging hop — which caps the useful leaf at a few
      hundred columns wide, i.e. depth 3 only when the inner unit is a single fat matmul, and never
      depth 4. **The cluster path already ran the experiment this analogy proposes and lost**, not
      because independence is worthless but because a cell below ~500 columns costs more in launches
      and fences than it saves in parallelism.
      **What this implies for now.** Today's profile puts the GPU FFN at ~14 ms of a 2250 ms token;
      the gap lives in the layers still on the host and in the trunk. So NMoE striping optimizes a
      term that is not currently binding. It becomes the right tool when a model cannot fit even at
      Q4 across the available devices — the multi-box case — and the depth bound above will already
      be written down when that arrives. Implement `plan::pick_depth` (a pure function of the device
      inventory and these constants, with unit tests) before any expert-axis work, so the bound is
      enforced rather than rediscovered.
- [ ] **Ship kernels against a token-share gate, not a microbenchmark ratio — the rule that would
      have saved a whole session.** *(2026-08-26)* Peer review supplied the arithmetic and it is
      damning: before writing the split-K kernel, the predicted end-to-end gain was
      `dt_tok = n_device_layers * (t_S1 - t_S*) = (0.118 - 0.109) ms * ~20 layers ~= 0.18 ms`
      against a 4579 ms token — **0.004%**. Every one of those numbers was already in hand. The
      controlled A/B afterwards measured exactly that null (4.591 vs 4.579 s/tok at pinned
      placement). **Gate: ship a kernel change only when `dt_tok / t_tok > ~0.5%`.** A
      microbenchmark ratio is evidence about a term, never a target; the term's SHARE decides.
      This is the same failure as trusting a 1.72 s/tok run that returned empty completions, one
      level up — optimizing the measurement instead of the thing it predicts.
      Also: record `backend_budget`'s live-VRAM read with every benchmark and REFUSE cross-session
      comparisons when the baseline moved more than ~512 MiB. This box drifted 1.9 -> 8.9 GiB in one
      session, which moved placement 42 -> 20 layers and decode 2.25 -> 6 s/tok with no code change.
      The log line already exists (`VRAM: X free of Y ... budget A -> B`); the discipline is to
      treat a drifted baseline as a rejected measurement rather than a result.
- [ ] **Deferred neurons: overlap the host FFN with the NEXT layer's GPU attention.** *(2026-08-26,
      peer review, novel synthesis)* The profile says the GPU FFN is ~14 ms of a 2250 ms token, so
      kernel work is subordinate to the placement/overlap question — the 22-44 layers still on the
      host are what binds. Generalize KTransformers' Expert Deferral (SOSP'25) from routed experts
      to activation-partitioned DENSE FFN, using pieces mummu already has: `gate_energy` is the
      hot/cold statistic PowerInfer needs, `ffn_skip_tau` is the threshold, and `partition.rs`'s
      permutation split gives the exact dense<->partition mapping. Hot/shared clusters run on the
      GPU immediately; cold clusters run on the host CONCURRENTLY with layer l+1's attention
      instead of serialized before it:
      `y_l = A_l(x_l) + sum_c CPU_c(x_l)` with `CPU_{C,l} || A_{l+1}`.
      **Two honest caveats before anyone builds it.** (1) Deferral changes numerics — layer l's
      residual completes after l+1's attention begins, so it needs its own parity story;
      KTransformers reports <=0.5% accuracy drop, which is non-zero and this repo's gate is
      byte-exact. (2) mummu's deferred-join machinery already exists and measured ZERO overlap
      earlier today, because the flex thread pool saturates every core — deferral only pays if the
      host has slack for the GPU work to hide behind, which is what the thread-priority fixes were
      about. Measure the available slack BEFORE building the schedule.
- [ ] **The suffix plan, gated: overlay floor first, deferral last, and every schedule priced
      against measured hide windows.** *(2026-08-26, two peer reviews synthesized)* Standing facts
      the plan is built on: the split-K join is DETERMINISTIC by construction (no atomics — partials
      to shared memory, one barrier, one lane sums in declared index order; verified in
      `packed_gemv.rs`, answering the atomicAdd/nondeterminism concern the Thinking Machines work
      raises); KTransformers-style "defer cold FFN into next-layer attention" is DEAD on this box by
      its own arithmetic (hide window ~1 ms of decode attention against a multi-ms host FFN —
      min(t_D, W)/t_tok ~ 0.02%, the same class as the 0.004% split-K null); and the flex pool
      saturates every core, so any plan that ADDS host work is illegal until the slack probe says
      otherwise.
      **Corrected arithmetic on the overlay floor.** The review's "0.92 s vs 5.9 s (~6x)" used the
      DEGRADED box's 134 ms/FFN. Healthy-box numbers: host-Q4 full-width FFN ~36 ms/layer against a
      PCIe-streamed Q4 overlay ~6 ms/layer (134 MB/layer over ~25 GB/s + sub-ms compute), x22
      overflow layers ~ **0.66 s on a 2.25 s token, ~29%** — not 6x, but far past the 0.5% ship
      gate. FlexGen-on-the-suffix, byte-exact, no host slack needed, double-buffered through the
      existing `move_to` + executor. THIS is the next big item.
      **MEASURED 2026-08-26, and it is the green light:** `probe_contention` on the real pack gives
      **dGPU 0.71 -> 0.72 ms paired (C=1.01)** and **host 7.62 -> 8.21 ms paired (C=1.08)**. The
      dGPU and the host barely contend — effectively private memory systems for this workload, which
      is the assumption FlexGen/KTransformers make and this box now VERIFIES rather than inherits.
      Hide windows that pair GPU work with host work are therefore real, and the overlay floor is
      legal. (The iGPU/flex pair, which shares DDR5, is still unmeasured and must not be assumed
      free.) Same load also vindicated the measured split: four production shapes chose THREE
      different factors — [5120x17408] -> 16, [5120x10240] -> 8, [5120x6144] -> 16, [6144x5120] ->
      32. One global constant would have been wrong for most of them.
      **Order, each step with a kill:** (1) clean-boot 42-layer baseline (the 42->20 regression was
      environment; comparisons against a drifted baseline are rejected, not explained); (2) the
      slack/contention probe — `probe_contention` now logs `C = t_paired/t_alone` per device pair at
      load, and any pair with C >> 1 contributes ZERO to a hide window; (3) operator-granular
      placement (attention/KV pinned to dGPU, FFN placed by measured cost) — but NOTE the in-profile
      counterevidence: the DeltaNet trunk measured WORSE on the card (delta.proj 5.83 -> 10.41 ms),
      so "pin all attention on dGPU" needs a whole-KIND probe before it is believed; (4) the overlay
      floor; (5) exact same-layer hot/cold join (identical to today at tau=0; `PP^T = I` keeps it
      byte-exact); (6) the auction + LOGIT-LENS CREDIT (novel): a tail cluster that cannot finish
      before the lm-head contributes `alpha_l * W_U * LN_f(F_D)` at the LOGITS — one ridge-fitted
      scalar per layer, residual rho_l certified in the header, opt-in, dropped-if-late bounded by
      the existing energy inequality — instead of KTransformers' add-at-l+2 whose window this box
      does not have; (7) certified deferral LAST, default |D|=0, legal only under the Lipschitz sum
      `sum_l Lip(Psi_{l+1}) E||F_D||` inside the parity slack.
      **Declared numerics, so schedule freedom never breaks the gate:** the manifest grows (a) a
      reduction contract per join (accumulation precision, declared order, fma allowed/forbidden —
      the CPU/GPU fma-contraction trap), (b) NAMED numeric variants per layer (`dense_exact`,
      `hotcold_exact`, `hotcold_skip`) each carrying its own parity certificate and calibration
      check, with the runtime COMMITTING to one variant set at load from the same snapshot that
      reads live VRAM — so a degraded box becomes a declared mode switch in run metadata instead of
      an unattributed 2x drift. Order-invariant joins, if ever needed, use f64 accumulation of f32
      partials (products of f32 are exact in f64; final round-half-even cast) or ReproBLAS-style
      binned accumulators — not atomics.
- [ ] **Do NOT make the clustered path universal until a fits-on-one-device fast path exists.**
      *(2026-08-24)* Partitioning earns its keep only when a model must span devices. Measured, the
      split costs **2.4x** in dispatch (32 cluster matmuls 4.13 ms against 1.68 ms fused), so imposing it
      on a model that fits one card would make every small model 2.4x slower to buy placement
      flexibility it never uses. The generalization is right; it needs the planner to skip partitioning
      when scheduler A puts everything on one device.
- [x] **The placement-dependent decode panic, root-caused: burn's wgpu q_matmul cannot launch some
      m=1 x Q8 shapes — so wgpu now always dequantizes before the multiply.** *(2026-08-24)* The
      symptom seen twice (iteration 4, and again after the drill-down deploy): prefill works, the first
      single-token decode step kills the generation, and whether it happens depends on the tier plan.
      Reproduced with a captured backtrace: `cubecl-std quant/view.rs:223 — quantized view float vector
      size 1 must be a positive multiple of num_quants 4`, on the enqueue thread. `num_quants 4` is
      Q8S; the kernel chosen for an m=1 matmul vectorizes the float side at 1 for some weight widths,
      and the cluster grouping decides the widths — which is why iteration 5's placement "fixed" it and
      a later plan brought it back. NOT the retracted probe-artifact claim: this one has a backtrace
      from production and a deterministic reproduction.
      Fix in `nn::compute_weight`: on wgpu (discrete and integrated), a quantized weight is always
      dequantized before `matmul`. Measured cost: none — 1.61 ms native vs 1.61 ms dequantized for a
      full-width FFN matmul, bit-identical results. Storage stays packed, so capacity is untouched;
      CUDA keeps its probed native path. Known remaining exposure, deliberately not patched yet:
      `qwen35::qlinear` multiplies `Param` weights raw, so a future whole-model-on-wgpu load at Q8
      (the layered path) would hit the same kernel gap — route it through the same guard when that
      path comes back into use.
- [x] **Surviving memory pressure: bounded dequantize transients, an unquantized iGPU, and partials
      that fail loudly.** *(2026-08-24)* The wgpu dequantize guard (previous entry) traded a panic for
      an OOM: per-call dequantize of a ~19-cluster group is a ~210 MB f32 transient, cubecl's pool
      allocates ~1 GiB chunks to hold those, and with other apps holding 5 GiB of the card the discrete
      GPU died around the 8th token. Three changes, each earning its place the hard way:
      **(1) Accelerator executor groups cap at 8 clusters** (`WGPU_GROUP_MAX_CLUSTERS`): transients drop
      to ~90 MB, and uniform widths let the pool and autotune converge on a handful of shapes instead of
      one per layer. Dispatch cost is noise — the full per-cluster split measured 2.4x, so ~3 groups
      instead of 1 is a few percent. The host keeps whole groups; flex has no pool chunking.
      **(2) The integrated GPU never touches a quantized weight** — its ladder is F32-only. Both packed
      options broke on it in production (the m=1 kernel panic; the dequantize churn), its memory is
      system RAM where f32 residency is the cheap resource, and f32 is what its 14.15 ms/cluster rating
      was measured on. Two follow-on bugs from this change, both caught before merge: the
      source-precision cap emptied an [F32] ladder and the empty-ladder fallback pushed a hardcoded Q4 —
      silently re-arming the exact kernels the ladder was narrowed to avoid (fallback now keeps the
      device's own coarsest rung); and with F32 the expensive slot, phase-1 placement's "strictly
      faster only" gate made the iGPU **unreachable** — admission parks everything on the cheap host
      slot, and 71 &lt; 72 meant zero clusters ever moved to it (found by adversarial review, verified
      line-by-line against `plan_tiers`). Phase 1 now trusts scheduler A's quota as the arbiter: an
      equal-speed idle device relieves a holder that is past its balanced share, which the
      trunk-preloaded host always is. Pinned by `an_equal_speed_idle_device_relieves_an_overloaded_one`.
      **(3) A panicking FFN worker now fails the generation instead of the answer.** `run_dense`'s
      parallel path collected partials with `h.join().ok()`, so a worker that died from the iGPU OOM
      had its device's entire cluster contribution silently dropped from the FFN sum — producing a
      fluent, wrong reply ("Blue, red, and green." with 562 clusters missing from every layer). Worker
      panics now `resume_unwind` on the caller. A wrong answer that parses is strictly worse than an
      error.
      **(4) The dequantize guard narrowed to the family that actually breaks.** Every `quant/view`
      panic in every log says `num_quants 4` — four values per u32, the 8-BIT schemes. Q4S packs eight
      and never produced the panic; blanket-dequantizing it was pure OOM fuel (44 device-memory panics
      in one three-request run, zero of them quantized-view). Now on wgpu only Q8S/Q8F/E4M3/E5M2
      dequantize — small groups, tiny transients — while Q4S runs native with zero transients, at
      measured-identical speed either way. The lesson generalizes: when a workaround's blast radius is
      bigger than the bug's, narrow the workaround until the logs say the bug's family and nothing else.
      **(5) ...and the transient cap turned out to be its own width bug.** With Q4 native again, three
      fresh panics appeared reading `num_quants 8` — Q4S's variant of the same vector-size assert. The
      8-cluster cap (added to bound dequantize transients) had forced native Q4 groups to width 4352,
      inside the kernel's bad regime, while the organic 17-27-cluster widths had run dozens of tokens
      across four loads without incident. The width rule lives inside cubecl's kernel selection and is
      not knowable from outside, so the cap now applies ONLY to groups that actually dequantize (the
      Q8 family), and native groups keep their proven organic widths. Upstream issue to file against
      burn: wgpu q_matmul, m=1, both `num_quants 4` and `num_quants 8` reproduced with exact shapes.
- [x] **The host GEMV reaches the DRAM roofline: packed-nibble AVX-512 VNNI kernel, 3.4–6.3x per
      projection in the streaming regime.** *(2026-08-27)* `mummu::flex::kernels` — the SIMD-of-the-
      i8-inner-loop item above, done properly: host weights get their OWN packed representation
      (`PackedQ4`: 4-bit offset-binary nibbles grouped along **K**, f16 scales — 0.5625 B/param
      streamed vs the i8 slab's 1.125), activations quantize per-32-group to i8 (`Q8Acts`), and the
      dot is two `vpdpbusd` integer dots subtracted **in i32** (the offset part is ~1000x the true
      dot; subtracting it in f32 measurably cost 5e-4 of the answer — first cut of the kernel did).
      Measured on the 7950X3D (quiet, `examples/vnni-gemv-probe.rs`): DRAM-regime (cache-defeating
      round-robin) **46.4–48.2 GB/s effective** against a 42.2 GB/s measured threaded-read roofline —
      the kernel out-streams a scalar reference read, so βeff ≈ βDRAM and the game is over on
      bandwidth; L3-warm single-tensor calls hit 91–108 GB/s (the 27B's 50 MB gate/up fits the 128 MB
      L3). Per projection vs the incumbent i8 path: gate/up 3.66→1.07 ms (3.4x), down 6.77→1.08
      (6.3x), qkv 2.10→0.38 (5.5x), out 2.22→0.37 (6.0x). Integration: the flex `q4s_gemv` impl
      consults a sidecar registry (`flex::registry`, ptr-keyed + content-tag-verified) and serve
      builds every host layer's twin at load (`warm_host_twins`); `MUMMU_VNNI_GEMV=0` restores the
      i8 slab path. **Numerics note:** the twin is its own quantization grid (groups along K, and a
      second 4-bit rounding when repacked lazily from the i8 slab), so host-layer logits move within
      quant noise — accepted deliberately this run (owner's call: speed over byte-parity), gated by
      per-row activation-ε error bounds in `flex::kernels` tests and the real-weights coherence gate
      `tests/real_vnni_q4.rs`. Follow-ups: source twins from the pack's F16 blob at load (one
      rounding), drop the i8 slab once prefill also runs packed (the second 2x of host RAM), and a
      real m>1 packed GEMM.
- [x] **Two consequences wired into placement, or the kernel would have broken it.** *(2026-08-27)*
      (1) `probe_projection_ms` now measures **amortized** throughput (one sync per batch, not per
      call) — production pays one readback per token, and the per-call fence was ~1.5 ms of pure
      probe artifact that the now-fast host would have beaten, flipping `choose_prefix` to an empty
      card. (2) The host probe is clamped to a measured DRAM floor (`host_probe_floor_ms`): the probe
      tensor goes L3-warm while production streams every host layer per token — the
      probe-the-production-path lesson, again.
- [x] **The decode step has a computed floor: T\* = 1391 ms/token at the 42/22 placement — the
      2.25–2.40 s measured token is 62–73% orchestration.** *(2026-08-27)* `mummu::sdf` models the
      step as a priced dataflow graph (nodes = layer work, edges = crossings/readback with
      token-delays) and computes the max cycle ratio by parametric search;
      `mummu::attrib` adds exact Shapley attribution over togglable components with per-replicate
      CIs (`examples/orchestration-attribution.rs` prints the table). The floor is from recorded
      per-piece numbers, so it moves when the VNNI kernel's numbers land in the cost table —
      recompute per placement; `sdf::regression_gate(measured, t_star)` is the 1.05x check. Graph
      capture stays the framework-side lever (burn 0.22 stable), but the bound now exists to say
      whether capture alone closes the gap.
- [x] **Chunked prefill: the ~816 MiB activation reserve term is now ~214 MiB.** *(2026-08-27)*
      `generate_loop` feeds the prompt in `MUMMU_PREFILL_CHUNK`-sized slices (default 1024; `off`
      restores one-shot) — exact by the same cached-decode ≡ full-forward invariant every cache
      already passes, GDN state and conv window included. `computed_reserve_bytes` prices the
      activation peak at the chunk, not the context, so the reserve frees two-to-three more GPU
      layers at ctx 4096 (the 27B
      case: peak 816→272 MiB for +6.5% prefill time). Cost: each non-final chunk computes one
      throwaway lm_head projection — a skip-head forward flag is the follow-up.
      *(2026-08-28) **CORRECTION: the "conv window included" claim was wrong.** Both causal-conv
      decode paths (qwen35's DeltaNet mix conv and `nn::ShortConv`) computed every `t > 1` span
      from ZERO history even when the rolling cache held the real previous columns — the `t > 1`
      branch never read the cache. So every chunk boundary (prompts past `MUMMU_PREFILL_CHUNK` =
      1024) and every prompt-after-decode continuation convolved its first K−1 positions against
      zeros. The invariant tests all passed because none of them crossed a boundary with `t > 1`
      on BOTH sides (single-call prefills and t = 1 decodes were always correct). Found by a new
      multi-call equivalence test (`forward_advance_then_forward_matches_full`, toy logits off by
      0.2 — not noise); fixed by convolving `[cached | new]` and taking the outputs aligned to the
      new span; `chunked_prefill_matches_one_shot` (ShortConv) and the model-level test now pin
      it. The skip-head follow-up itself also closed this run — see the entries below.*
- [x] **The GDN prefill is chunkwise-parallel and exact: ~14x fewer launches per 64 tokens.**
      *(2026-08-27)* `GatedDeltaNet` evaluates prefill in C=64 chunks (`MUMMU_GDN_CHUNK`) via the
      delta-rule WY/UT form — strictly-lower-triangular system solved by a finite Neumann doubling
      (exact, no truncation), decay ratios as `exp(cumsum-log differences)` (never ratios of
      products; survives γ^128 ≈ 3e-39), f32 island like the attention scores. Sequential recurrence
      kept verbatim for decode and as the test reference; equivalence pinned at t ∈ {5, 64, 100,
      129} with random initial state, plus an underflow stress test and a chunked-prefill→decode
      handoff gate. A 2048-token prefill drops from ~18k launches to ~1.3k per GDN layer.
      *(2026-09-16) **CORRECTION: "exact, no truncation" was true algebraically and false in f32 —
      the Neumann doubling returned NaN on ordinary prompts, on every backend, for three weeks.** With
      repeated keys inside a chunk (`k_t·k_j ≈ 1`, `β ≈ 1`, weak decay) the powers of `N = -A` hold
      binomials up to C(62, 31) ≈ 5e17 whose sum cancels to O(1), so f32 returns garbage, then NaN.
      Found while porting Qwen3.8-Flash-Next (a repetitive 285-token prompt turned a GDN layer NaN at
      the first token of a later full chunk), then measured on the qwen35 family itself with the
      Qwen3.5-2B BF16 fixture against llama.cpp b10991, main vs fixed, same session:
      **main returns all-NaN logits (every decode step NaN, greedy emits token 0) on a realistic
      324-token code-review chat prompt and on 256-, 360- and 1024-token prompts, on wgpu AND on flex**;
      it is finite but far off at 64 prose tokens (max |Δlogprob| 0.78 at the reference top-5), 200
      repeated tokens (3.09) and a 239-token chat prompt (1.74, greedy diverges at token 9). The
      15-token parity prompt never fills a chunk, which is why no gate saw it. Every production qwen35
      prompt longer than 4 tokens takes this path (default `MUMMU_GDN_CHUNK` 64).
      Fix: `unit_lower_inverse` builds the inverse by block recursion `[[L11⁻¹, 0], [-L22⁻¹A21L11⁻¹,
      L22⁻¹]]` bottom-up over power-of-two blocks; every intermediate is the inverse of a contiguous
      sub-span, bounded by β ≤ 1. Unit repro `chunked_recurrence_survives_repeated_keys` (the old code
      diverged by 4e29). With the fix, all 9 probe prompts are finite, match llama.cpp's top-5 order
      and 17-token greedy output, and sit at 1.3e-2–7.6e-2 max |Δlogprob|; the 15-token parity legs
      move by < 1e-4 and stay green against the ollama-bundled llama.cpp (5.0238e-2, unchanged).
      Cost on wgpu (2B, warm, alternating processes, 15 timings each): prefill +3.5% at 64 tokens,
      +5.9% at 256, +4-6% on 239-324-token chat prompts, **+20.8% at 1024** — worth a profile, not a
      reason to keep a NaN. Follow-up: the qwen35 gate needs a leg longer than one chunk.*
- [x] **VRAM guard is now a tracked quantile, not a constant: chance-constrained placement.**
      *(2026-08-27)* `mummu-schedule` gains P² online quantile estimation (Jain–Chlamtac),
      a `Watermark` guard (envelope semantics: rises immediately on any spike, shrinks only after a
      quiet window; breach events force it up), the contiguous-run placement DP (`placement::place`,
      brute-force-pinned) and the prefill chunk solver. serve's `backend_budget` replaces the fixed
      2 GiB desktop reserve with `vram_margin_bytes` — quantile-of-ambient headroom (floor 1 GiB +
      512 MiB slack, so a quiet box gets ~1 GiB back ≈ 4 layers, and the session where ambient
      drifted 1.9→8.9 GiB is exactly what the quantile would have tracked). `MUMMU_VRAM_GUARD_GB`
      pins the old behavior.
- [x] **First production measurement of the branch: 0.75 s/token warm — 3× on the old branch, and
      the same-session gap to ollama is 3.4×, down from ~18×.** *(2026-08-27, evening run; artifact:
      the "750-Millisecond Token" flamegraph page.)* Protocol: this branch's serve on port 8097,
      deployed launcher's env (RAYON 8, GPU budget 15, warm cubecl cache), layered path, 64-token
      greedy, warm, back-to-back with ollama 0.32.15 on the same GGUF — ambient 4.3–5.4 GiB held
      elsewhere all session (recorded; the old branch's 2.25–2.40 was a QUIETER session, so the 3×
      is conservative). Numbers: mummu decode **750 ms/token** (folded self-times sum to 749 —
      accounting closes; NOTE `elapsed_ms` in the done event includes prefill), prefill 359 ms/tok
      at 36 prompt tokens; ollama **223 ms/token** decode (its own quiet record is ~125 — same
      ambient tax). Placement: 41/64 layers (watermark margin left 10.9 GiB of an 11.4 free), twins
      144 packed in 6.7 s, residency certified 10.51 GiB. Token anatomy (decode, per token): host
      SwiGLU FFN 359 ms (48%), host GDN mixers 229 (31%), lm_head-on-host 68 (9%), full attention
      64 (9%), norms+boundary fence 25, argmax readback **0.18 ms** — orchestration is ~7% over the
      cost floor; the token is cost-bound on the 23 host layers now. Found and fixed live: the
      activation-quality dispatch limit (0.02, synthetic-calibrated) sent EVERY production host
      GEMV down the exact-f32 path — real activations measure 0.022–0.043; limit now 0.12
      (`MUMMU_VNNI_QUALITY`), same-session effect 1172 → 750 ms/token, host `mlp.down` 13.1 → 5.2
      ms/call (2.5×). Open: in-situ host GEMV runs ~5.2 ms/call vs 1.1–1.6 quiet microbench (live
      ~2–3× inflation, unexplained); 8-vs-16 rayon threads is now a NULL (60.75 vs 60.98 s — the
      old 8-thread rule's penalty died with the old kernel); lm_head on host at 68 ms/tok is the
      new #3 line item (pin-to-GPU A/B ≈ break-even at ~0.7 GiB, row-split is the better shape).
- [ ] **The overlay floor is built, measured — and NOT wired into serve, by its own arithmetic.**
      *(2026-08-27)* `mummu::overlay` implements the three-state planner (resident/host/stream), the
      R-slot ring executor with a farthest-ahead prefetch thread, the row-block pipelining model,
      and the capacity theorem (min VRAM = ring + activations + KV, independent of depth — proven on
      a 4x-oversubscribed synthetic model), 21 tests green. But the planner's own decision rule,
      fed the measured numbers, now picks **Host** for every layer: staging measured 4.2 GB/s
      (`examples/overlay-floor-probe.rs`, round-trip-conservative — re-measure with a cleaner
      one-way probe before trusting) ⇒ ~32 ms/layer streamed, vs the VNNI host at ~6–10 ms/layer.
      Streaming becomes live the day a model's host path is slower than its transfer again (bigger
      layers, weaker host) — the planner flips on its inputs, which is the point. Wiring into the
      qwen35 forward stays open behind that measurement.
- [x] **The host GDN middle is one fused function: the ~9 small-tensor ops between the projections
      are gone from the decode step.** *(2026-08-28, the P3 slice of the optimization specs.)*
      `mummu::flex::gdn::gdn_step` evaluates everything between a host GDN layer's projections —
      FIR conv + ring roll + SiLU + split in one sweep, gates in scalar registers, the recurrence
      as TWO passes over the per-head state via the output-correction identity
      `S_t^T q = γ·(S_{t−1}^T q) + (q·k)·Δv` (one read pass yields both `S^T q` and `S^T k`; the
      naive order takes three passes), gated RMSNorm fused into the head epilogue, heads across
      the rayon pool. Wired into `GatedDeltaNet` at `t == 1`/batch 1 on flex (`MUMMU_FUSED_GDN=0`
      reverts); the recurrent state lives as plain host memory between tokens (`DeltaState` host
      twins, converted at the tensor/fused boundary in both directions — a later prefill
      re-materializes tensors exactly). The projections stay tensor ops on purpose: they are
      single packed-GEMV dispatches already, and the fused middle composes with any weight format.
      Oracle: fused ≡ tensor decode to 1e-4 across carried-state steps; the multi-turn
      prefill→fused→prefill round trip is pinned; the pre-existing cache-equivalence gates now run
      THROUGH the fused path by default. Measured at 27B-shaped dims (hk 16, hv 48, ds 128,
      conv_dim 10240; `examples/fused-middle-probe.rs`, this box, release): **0.24 ms/layer/token
      against the ~10 ms/layer the tensor middle costs in the production flamegraph — ~42× on the
      middle**, which prices the 229 ms/token of host GDN mixers at ~6 ms + projections once the
      serve A/B confirms in-situ.
- [x] **Prefill runs a real packed GEMM on the host: the weight streams once per batch, not once
      per row.** *(2026-08-28, the P5 slice.)* `flex::kernels::gemm_q4n_{auto,vnni,scalar,f32}`:
      64-column weight panels stay L2-resident across 8-row register blocks (17 zmm live), so
      DRAM sees the packed bytes once for the whole chunk while activations stream once —
      the row-looped `m <= 64` path re-streamed the WEIGHT per row, which was the entire host
      prefill gap (359 ms/prompt-token vs ollama's 5.3 at m=36: 36 re-streams). Activation rows
      quantize on the same per-row grids as m = 1, so the GEMM is the GEMV stacked
      (bit-identical at the scalar level, 1e-5 fold-order at VNNI); a batch with one adversarial
      row dispatches wholesale to the exact-f32 path, which is ALSO weight-stream-once now.
      Routed via a Flex-only `Q4GemmOps` extension for m ∈ 2..=1024 (`backend::is_flex` gates;
      accelerators keep their exact row loop and split-K GEMV). Also: the GDN chunkwise prefill
      now engages from `t > 4` instead of `t > 64` (`MUMMU_GDN_SEQ_MAX`) — a partial chunk was
      already exact, and the old gate left every 2..=64-token prompt on the ~9-launches-per-token
      sequential loop. Measured (`examples/fused-middle-probe.rs`, gate/up shape, this box):
      m=36 **8.9 ms vs the row loop's 23.2 = 2.6×**, rising to 2.8× at m=256 — and that baseline
      flatters the row loop, whose "re-streams" came from a 128 MB L3 holding the ONE probe
      tensor; a production prefill chunk walks 23 host layers, so the row loop pays DRAM per
      re-stream while the GEMM's single pass amortizes. First cut measured only 1.5×: the
      per-(row-block × column) f16→f32 scale conversion (scalar, no f16c) dominated — hoisted to
      once per panel, which is the kind of thing only a measurement finds.
- [x] **The host lm_head stopped streaming rows it can prove irrelevant: norm-bounded exact
      top-k.** *(2026-08-28, the P4 slice.)* `mummu::flex::head`: greedy reads the argmax and
      `sample_id` consults only its top-k candidates (renormalizing inside them), so the head
      evaluates by tile-bounded branch and bound — per row,
      `y ≤ ‖w′‖₂·‖x‖₂ + (max_g sx)/2 · Σ_g sw·L1_g` (Cauchy–Schwarz on the packed dot plus the
      activation-quantization aggregate, one f32 per row built in one offline pass); 32-row tiles
      sort by bound per token and the walk stops at the first tile that cannot beat the running
      k-th logit. Every consulted coordinate equals the dense head's value under the same
      dispatch; skipped rows never stream; worst case degrades to the full GEMV, never to
      wrongness (tie order among exactly-equal logits is the one documented difference — the
      sentinel-dense output carries every tied candidate). A temporal hot set (previous winners
      first, rotating remainder) seeds the threshold — ordering only, exactness never depends on
      it. OFF in the library (the parity legs read full-vocab logprobs, which the −1e30 sentinels
      would perturb); serve opts in at load (`MUMMU_HEAD_BOUND` overrides both ways,
      `MUMMU_HEAD_TOPK` default 1024 = the sampler's own candidate cap — the exactness boundary
      for sampling). serve also finally WARMS the head twin (it was the one host projection
      `warm_host_twins` skipped: ~700 MiB packed lazily on the first token, with a second
      rounding) and gained `MUMMU_HEAD_DEVICE=gpu|host` for the pin A/B, with
      `mummu_schedule::choices::admit_head` as the density calculus for that decision.
- [x] **Non-final prefill chunks skip the head: `CausalLm::forward_advance`.** *(2026-08-28)* The
      chunked-prefill follow-up, closed: `generate_loop`'s step closure carries `need_logits`, the
      qwen35 forward body is shared through `forward_impl`, and non-final chunks advance every
      cache without the final norm + lm_head (~68 ms of host head per chunk on the 27B; a
      4096-token prompt has three such chunks). Other models keep the default (full forward,
      discarded), so nothing changes until an architecture overrides it.
- [x] **f16 KV cache, storage-only, env-gated.** *(2026-08-28, the P2.1 slice.)* `nn::kv_append`
      can store k/v in f16 (`MUMMU_KV_F16` removed in WS-C: off until a per-session auto setting replaces it) while the scores keep their f32 island and the value
      matmul upcasts — persistent KV at ctx 4096 on the 27B goes 2.1 → 1.05 GiB (~4 more resident
      layers) for one rounding on stored entries (SPEC P2.1's bound:
      `|Δlogit| ≤ ‖q‖·‖δk‖/√d_h`). Both attention paths (GqaAttention and qwen35's gated
      attention) ride the shared helper; a cache never mixes dtypes (the seeded dtype rules
      appends); `computed_reserve_bytes` prices KV at the storage dtype so the halving actually
      buys layers. Default OFF — flipping it is a parity-gated A/B on the real checkpoint
      (llama.cpp leg), not a unit-test call; the mechanism and the pricing are in.
- [x] **The in-situ bandwidth instrument exists: β̂ = bytes/dt on the production path, plus the
      ANOVA that decomposes the live 2–3× inflation.** *(2026-08-28, the P1.1 slice.)*
      `mummu::flex::insitu` records every packed host GEMV/GEMM call's actually-streamed bytes
      and wall time (per-shape mean/p50/best-call GB/s — the best call is the in-process ceiling
      proxy); serve prints and resets the table per request under `MUMMU_INSITU_REPORT=1`.
      `examples/insitu-anova.rs` runs the SAME kernel under (threads 4/8/16 × priority
      below/normal × memory-contender off/on), 30 reps per cell, medians with 5–95 bands, the
      three main-effect contrasts, and SPEC P1.1's decision rule (kernel innocent iff quiet ≥ 85%
      of the measured roofline; the largest |contrast| is the first code change). The gemm herd's
      BELOW_NORMAL demotion — one of the sweep's suspects — became runtime-selectable
      (`MUMMU_GEMM_PRIORITY=normal`) so the A/B needs no rebuild.
      **First sweep, run this session (ambient not controlled — read within-session):** roofline
      38.9 GB/s, quiet 16-thread cell **37.4 GB/s = 96% of roofline → kernel INNOCENT**; priority
      contrast +0.10 ms and memory-contender contrast +0.13 ms both WITHIN NOISE — neither the
      demotion nor raw DRAM contention explains a 2–3× live inflation. The one CLEAR effect is
      **threads: +0.71 ms from 4→16** (4 th 26.3 GB/s, 8 th ~30, 16 th 37.4) — and the deployed
      launcher pins `RAYON 8`, a ~20% bandwidth tax at these kernel speeds. The old "8-vs-16 is a
      null" verdict was measured through the pre-VNNI path (60.75 vs 60.98 s end-to-end); at
      roofline speeds the width matters again. Next: lift the launcher's pin (auto races thread counts), then re-run `MUMMU_INSITU_REPORT=1` under real serve — with
      priority, contention and width ruled out or fixed, the remaining suspects for live 5.2 ms
      vs quiet 1.4-1.6 are wgpu-interleave effects the contender thread does not model.
- [ ] **The scheduling/allocation library grew five planned-but-unwired solvers; wiring is
      measurement-gated.** *(2026-12-21: the user chose to use (2) `choices` in the one expert
      placement, with `prefill`'s memory formula moved into it, and to delete `governor`,
      `placement` and `prefill`, so (1) and (5) below are gone; auto measures thread counts and
      chunk sizes instead. The code is in git history.)* *(2026-08-28, the planning half of the specs — every solver is
      brute-force- or KKT-pinned, dependency-free, and waiting on serve numbers, not on code.)*
      (1) `mummu-schedule::governor` (P1.5): proportionally-fair waterfilling
      (`x_j = B·√W_j/Σ√W_k`, the KKT optimum), the online shadow-price dual, least-squares
      dynamics fit + DARE/LQR gain for between-token control, the per-step byte `Ledger`
      (admission over priority — the TDMA-lite answer to staging-vs-stream contention), and a
      `ThreadTuner` that walks a measured unimodal T(n) with hysteresis and re-opens its search on
      regime change (the retired 8-thread rule, as a mechanism instead of a constant). Wire after
      the ANOVA names the dominant effect. (2) `mummu-schedule::choices` (P2.4/P2.5/P4.1): the
      exact multiple-choice residency knapsack over MiB granules — per item (layer, head, KV
      pool) one option per (device × precision) — with `admit_head` as the named special case.
      Subsumes `choose_prefix` the day serve feeds it real per-option costs. (3)
      `mummu-mix::bits` (P2.4): reverse water-filling with the closed form
      `b_l* = b̄ + ½log₂(c_l/gm)` and clamp-and-rewater, greedy integer allocation (optimal at
      uniform counts, gap-bounded otherwise), and the AM/GM predictor with the skip-below-1.2
      checklist. (4) `mummu-mix::scales` (P2.3, novel): low-rank factorization of the block-scale
      matrix itself — truncated SVD of the log-scales (ALS was tried and REJECTED: its error was
      not monotone in rank), positive reconstructions by construction, ~97% scale-metadata
      reduction at r=4 on a 4096²/g=32 tensor, `calibrate_rank` sweeping on worst multiplicative
      error. Composable with narrower scale dtypes; the device-side consumer needs a custom
      dequant epilogue, which is the wiring gate. (5) `mummu-schedule::prefill::best_gdn_chunk`
      (P5.5): the chunk cost model (launch + linear + quadratic + Neumann-cubic·log terms) and
      its argmin — feed it three timed chunk sizes and let it replace the fixed C=64 when the
      measurement disagrees.
- [x] **Parity legs re-run on the merged optimization branch: all six runnable legs green,
      byte-for-byte.** *(2026-08-28, gating PR #42's merge.)* `parity_qwen35` ×2 (top-5 exact in
      order, 24-token greedy byte-identical, max |Δlogprob| 5.018e-2 — the recorded 5.02e-2 to
      the digit), `parity_f16` ×2 (ids exact, greedy byte-identical, 2.677e-1 / 3.782e-1),
      `parity_gguf` qwen2+qwen3 (2.6616e-1 / 4.0151e-1 vs recorded 2.6618e-1 / 4.0156e-1 — the
      shared attention/decode refactors moved nothing). lfm2 leg: no local fixture (standing);
      OLMoE leg skipped (30 GB commit, untouched paths). All `--no-default-features --features
      vulkan-spirv` per the fusion-cannot-parity rule.
- [x] **Same-session 27B benchmark, merged build vs ollama: ~3.3×.** *(2026-08-28, back-to-back
      on the box, ambient ~3.0-3.4 GiB, 47/64 layers, warm, 64-token greedy.)* mummu warm
      0.71–0.76 s/token best runs (elapsed incl. a ~25-token prefill; three runs per config,
      third-request warm — the first burst after a load still runs 2-3× slow, the standing
      warm-up curve). ollama 0.32.15 same GGUF, same session: **205–212 ms/token decode** at a
      32%/68% CPU/GPU split (its ctx 65536 config inflates KV and spills more than the recorded
      13%/87% @ 4096, whose quiet record is 121-128 ms). Prefill: ollama ~200 prompt-tok/s;
      mummu's host prefill rides the new packed GEMM (m=21 rows at 4.7-5.5 GB/s effective
      per the in-situ ledger — one weight stream per batch where the row loop paid one per row).
- [x] **The RAYON=8 pin is lifted: 16 threads, by the re-sweep the pin's own comment asked
      for.** *(2026-08-28)* The ANOVA (kernel innocent at 96% of roofline; priority and memory
      contention within noise) measured the packed GEMV at 26.3/~30/37.4 GB/s at 4/8/16 threads —
      the 8-pin was a ~20% host-bandwidth tax whose SMT rationale described the dead pre-VNNI
      kernel. End-to-end 8-vs-16 on the 27B: within noise at n=3 (host work is ~1/3 of the token;
      +20% host bandwidth predicts ~7% end-to-end — below this box's session variance), so the
      launcher ships 16: microbench-clear, end-to-end neutral-or-better. `RUST_BACKTRACE=1` is
      now standing in the launcher (see the OOM entry below — it names the asker for free).
- [x] **The bounded head is OFF in serve, by its own ledger — the instrument caught its first
      regression and its own fix's limits in one day.** *(2026-08-28)* First live run: 469
      ms/call, ~91% of rows evaluated (serial walk + k=1024 threshold too deep to prune). PR #43
      fixed both mechanisms (parallel batched bound walk; per-request k — greedy k=1 where the
      threshold is the running max)… and the ledger then showed **~92% of rows STILL evaluated at
      k=1** (0.67 GiB, ~98 ms/call vs the dense head's 68): this model's near-uniform row norms
      swamp the logit margins, so Cauchy–Schwarz tile bounds prune nothing on real head geometry
      at any k. Serve keeps the dense head; the machinery stays behind `MUMMU_HEAD_BOUND=1` for
      cooperative geometries; the real head win on this model remains GPU pinning when VRAM opens
      (`choices::admit_head`). Also fixed en route: `warm_host_twins` now warms the head twin —
      it was the one host projection the warm skipped, so every fresh process lazily repacked
      ~700 MiB on its FIRST token.
- [ ] **The 512 MiB pool-dead-zone OOM: fully decoded, shape-conditional, self-healing —
      requester still unnamed.** *(2026-08-28, found during the benchmark; a 14-agent source hunt
      decoded every constant.)* Post-merge builds intermittently panic-loop on `DSD-4-0`:
      `failed to reserve 536870912 bytes ... allocating 4210294784`. Decoded: 536,870,912 = 2^29
      is the TRUE byte size of one recurring client-side tensor create (no rounding — cubecl's
      ContiguousMemoryLayoutPolicy sums descriptor sizes); it exceeds the largest sliced-pool
      max_slice (526,286,848 = heap/4/8) by 10.1 MiB, and `reserve` tries exactly ONE pool, so
      the ask can only be served by the terminal pool — whose page = heap/4 = 4,210,294,784
      (this card's device-local heap is exactly 4× that: 16,841,179,136). A 3.92 GiB page next
      to ~10.5 GiB of resident weights can never fit → panic per attempt, recovered each time at
      ~10× decode cost. Both constants are structural, which is why they never varied with
      placement. The trigger is SHAPE-CONDITIONAL: fresh prompt lengths re-fire it, runs on a
      warm autotune cache stay clean — consistent with an autotune-workspace candidate paying
      the dead zone once per new (kernel-checksum, shape) key, then persisting a winner (the
      autotune-cache-is-first-suspect lesson, in a new costume). Falsified along the way, each
      by measurement or source: the kv_append same-dtype cast (burn short-circuits it above the
      backend — cast.rs:26-31), the chunked-GDN threshold (panics with it restored to t>64), the
      bounded head (panics with it off), per-thread pool init (constants don't fit), and CWD/
      cache-discovery (all runs shared the pinned cache). Release binaries strip panic frames,
      so naming the asker needs the client-side capture: `RUST_BACKTRACE=1` is now standing in
      the launcher (cubecl embeds the alloc-site backtrace in the error Display), and the next
      cold-tune firing names the op in the log. Follow-ups: (a) a `[patch.crates-io]`
      cubecl-runtime capture at the four `initialize_memory` callers for sizes in the dead zone
      (526,286,849..=3.4G) — one debug-build repro names it deterministically; (b) upstream: the
      pool ladder has a 10 MiB dead zone at exactly 2^29 on 16 GiB cards — worth an issue with
      today's arithmetic; (c) deploy protocol: warm every fresh binary through one request per
      shape class before calling it live (the panics self-heal once tuned).
- [ ] **What the specs asked for and this box refuses, with reasons.** *(2026-08-28)* NUMA
      first-touch/interleave and transparent huge pages (P1.4): the reference machine is a
      single-socket 7950X3D on Windows — no second NUMA domain to interleave across, no THP (and
      Windows large pages need `SeLockMemoryPrivilege` plus a locked-memory design the 96 GiB
      host half should not adopt for an unmeasured win). Software prefetch: the packed layout was
      built so the HARDWARE prefetcher sees pure sequential streams, and the kernel already
      out-streams a threaded read — a `_mm_prefetch` sweep is only worth revisiting if the ANOVA
      clears the environment and the kernel still misses the roofline. Device-side 4.5 bpw
      (P2.2): burn's stored quant format is `QuantParam::F32` per 32-block; f16/e8m0 scales on
      the DEVICE need either upstream burn support or a second custom storage beside
      `packed_gemv`'s — deferred to the burn 0.22-stable bump, where the quant API is already
      moving. The host side already ships 4.5 bpw (the twins' f16 scales). Deferred-correction
      factored GDN state (P3.2's rank-r window): it amortizes state passes for a DRAM-bound
      state, and this model's per-head state is 64 KB — L2-resident, already at two passes; the
      window would add non-commutative bookkeeping to relieve pressure the memory system never
      exposes (the LUT-plane lesson). RMSNorm/permutation weight folds (P3.3): folding
      `diag(gamma)` into a QUANTIZED weight means requantizing on a different grid and desyncs
      the twin from the tensor path the downgrade contract reverts to; the fused kernel computes
      the norm scalar inline for less than the fold would save. Minimax gate polynomials (P3.5):
      the fused kernel's exact transcendentals are arithmetic under the state passes' memory
      time — the spec's own conclusion once a bound exists. CPU↔GPU vocab row-split (P4.2 of the
      second set): the shape to reach for when VRAM opens PARTIALLY; the bounded head made the
      host head cheap enough that `admit_head` should price the split against whole layers
      first. KIVI-class 2-bit KV and per-head KV bit allocation: approximate levers, held per
      the specs' own gate ("no approximate spec on the default serve path until the exact ones
      hold the budget gates") — `mummu-mix::bits` is the allocator ready for that day.

## Phases

### Vision (qwen3-vl tower) — shipped and answering; one measured gap left

- [x] **Instrument the image pipeline before touching it again.** *(2026-09-20, done same day)*
      `examples/vision-trace.rs` preprocesses images and prints grid, post-resize size and a
      fingerprint (mean / sd / range / order-sensitive checksum), then optionally runs the tower and
      reports **pairwise cosine similarity of the projected tokens** — no language model in the loop.
      It found the bug in one iteration after four rebuild-and-ask-the-27B cycles had found nothing:
      two images preprocessing to statistically identical tensors produced embeddings 12% apart, and
      embedding similarity predicted answer agreement exactly. A correct encoder contracts
      perturbation; that one amplified it ~12x.
      **The bug:** the rotary table was built [h, h, w, w] with `rotate_half` pairing inside each
      half, where the reference is `cat(h_freqs, w_freqs)` then `cat(freqs, freqs)` — [h, w, h, w]
      with pairing i ↔ i + half. Both are self-consistent, so it compiled and answered fluently while
      half of every head rotated on the wrong axis. Fixed: worst pair 0.8825 → 0.9526, control
      (same photo re-encoded) 0.9978, and the behavioural gate went from 2/7 to 5/5 across
      1500x1125, 1200x900, 900x675, 512x384 and a rotated portrait.
      **Method note worth keeping:** the 1500x1125 image passed *reproducibly* while the encoder was
      broken. Reproducible is not robust, and "it works" after one image was the worst claim made
      during that run.

- [ ] **Close the residual drift: 0.95, not 0.99.** *(2026-09-20; localized 2026-09-21)*
      **Where it enters, measured** (`MUMMU_VISION_STAGES=1` in `examples/vision-trace.rs`, two
      near-identical inputs): agreement is 0.9970 at `pos_add`, so the inputs enter the tower
      essentially identical and the drift is amplification, *not* different pixels. It falls first at
      blocks 1-2 (0.989 -> 0.938). Activations spike 52x at block 9 (maxabs 11 -> 585) and reach 6164
      at block 26, which `post_ln` normalizes back to 18 — and `post_ln` is where agreement bottoms out
      (0.81) before the projector recovers it to 0.95. SigLIP-family encoders are known to carry
      massive activations in a few channels, so the spikes may be normal; blocks 1-2 are the
      stronger lead. The tower runs end to
      end — mmproj loads, the ViT encodes, the merger projects, the rows splice into the prefill — and
      The encoder answers correctly across resolutions now, but it still drifts: two resamplings of
      one photo give projected tokens at cos 0.95, where the control (same photo, re-encoded) sits at
      0.998. Roughly 5x amplification of a ~0.1% input change — better than the 12x the axis bug
      caused, and not yet the contraction a correct encoder shows. Some of the gap is legitimate
      (those really are different pixels); the rest is probably another small convention mismatch.
      **The real gate is numerical**, not behavioural: dump the projected image tokens for a fixed
      input and compare against the HF reference (or llama.cpp's mtmd) by cosine similarity — the
      llama.cpp port reaches ~0.999. `examples/vision-trace.rs` already does the comparison; it needs
      a reference vector to compare *against* instead of a sibling resampling. Everything concluded
      behaviourally rests on asking a 27B what it sees, which cannot separate "the embeddings are
      subtly wrong" from "the model miscounted".
      **Disproved, so do not re-try blind:** `positions_for` with `align_corners=False` (what
      `F.interpolate` does) changed the three-resolution results *not at all*; JPEG encoding is not
      the variable; and neither is input resolution — identical grids gave opposite answers.
      **Also fixed getting here, both real:** `grid_for` converged toward a square and destroyed the
      aspect ratio, and there was no floor on the patch grid (kept — it makes prefill cost
      predictable regardless of camera resolution).

- [x] **Load the vision tower at f16.** *(2026-09-21, done; undone by the shared loader, which
      computes F16 matrices as f32. The reserve counts them so since 2026-12-24; keeping them f16 on
      the card belongs in the shared linear path.)* Weights are stored at the checkpoint's
      own precision and widened to f32 at each use, so the reserve is one mmproj file rather than two:
      the 27B went from 23/64 to 27/64 GPU layers at a 9 GiB budget, and decode measured ~1.4 tok/s
      where the f32 tower had it near 0.43 (not a same-session comparison — see the decode-drift note;
      direction certain, magnitude indicative). Projected tokens are **bit-for-bit as accurate** as the
      f32 tower: cos 0.9526 against a sibling image either way.
      **Two corrections for the record.** This item was previously marked *blocked*, on the claim that
      burn sets a float dtype per device so an f16 tower would force an f16 language model. That was
      never checked and was false — `Tensor::cast(FloatDType::F16)` is per tensor. And the first f16
      build cast the *weights* and not the *operations*: burn refuses mixed-dtype matmuls
      (`matmul: dtype mismatch, left: F32, right: F16`), so it panicked on its first image. It had
      been deployed after checking that it compiled and that the layer count rose — never with an
      image, the one input it changes.

- [ ] **Cut image-request prefill.** *(2026-09-21)* The per-request traces (`GET /api/requests`)
      put a warm image request at ~36 s to first token, of which the vision tower is **0.4-1.0 s** and
      **prefill is 31-35 s** — the language model reading ~500 image tokens at ~16 tok/s with 37 of 64
      layers on the host. The tower was never the cost. Levers, cheapest first: fewer image tokens
      (`MIN/MAX_IMAGE_TOKENS`, currently 480/512 — 256 would roughly halve prefill, at a detail cost
      that needs measuring on real photos, since the budget was raised specifically to preserve the
      shape that the "eggplant slices" misreading lost); more layers on the GPU; and a batched host
      prefill path, which is compute-bound where decode is bandwidth-bound and so is a different
      optimization problem.

### P0 — Workspace scaffold
- [ ] **Prepare the burn 0.22 migration** — v0.22.0-pre.1 (2026-07-29) is a breaking release aimed right
      at Mummu's core seams: (a) the `Tensor` **backend generic is removed** (a high-level `Device`
      struct replaces it) and (b) backends **lose associated element types** (`B::FloatElem` /
      `B::IntElem`) in favor of per-device defaults — which dissolves the `Gpu`/`GpuF16` alias split AND
      the type-level dtype pinning shipped 2026-07-30 (`backend::{float_dtype,int_dtype}` read
      `B::FloatElem`; under 0.22 the explicit-dtype path becomes the only correct one, likely
      simplifying the P6 mixed-precision story since dtype stops being a type parameter at all). Also
      relevant: burn-store ships its own `FloatCastAdapter` (evaluate replacing our `CastFloatAdapter`),
      burnpack moves to a `burn-pack` crate, and wgpu 30 lands with it (f16 beyond SPIR-V — the P6 note).
      Do NOT adopt a pre-release; when 0.22.0 stabilizes: migrate on a branch, re-run every parity gate +
      budget, and expect the backend aliases + dtype helpers + all loaders' `target_float` derivation to
      change shape. *(2026-07-30 research)* — https://github.com/Tracel-AI/burn/releases
      *(2026-08-06 research)* Still pre-release (0.22.0-pre.1 is the newest tag; 0.21.0 the latest stable),
      so this stays gated — but reading the pre-release notes properly turns it from a migration *cost*
      into the run's most valuable pending item, because **0.22 ships graph capture, explicitly to cut
      CPU-side launch overhead**. That is the exact bottleneck the dispatch-bound decode item has been
      chasing since 2026-07-11 (an f16-matches-f32 measurement, then SPIR-V, then this run's flash-attention
      A/B all pointing at per-dispatch cost rather than bandwidth), and it is the one lever that attacks it
      *generically* rather than one kernel at a time. Three more items arrive with it: **LoRA/QLoRA** land
      in-framework (P10 becomes wiring, not implementation), the **remote backend** gains multi-device +
      client-side operation-graph caching + async reads (P6 multi-GPU), and quantization gains
      dequant→op→quant fallbacks for slice/gather/select/expand plus BitNet b1.58 calibration (P9). Plan the
      migration around measuring graph capture on the decode loop first — if it lands the dispatch win, it
      reorders everything below it in the perf section.
      *(2026-08-20)* Still gated: crates.io now serves **0.22.0-pre.2**, so 0.21.0 remains the newest
      stable and the do-not-adopt-a-pre-release rule holds for another run. Checked as part of the
      dependency sweep, which is also why **wgpu 30 stays held**: `cargo upgrade --incompatible`
      offers it, but `cargo tree -i wgpu` shows exactly one wgpu in the graph (29.0.4, reached via
      `cubecl-wgpu 0.10`), so bumping our direct handle alone would put a second, non-Burn wgpu in
      the tree and the startup adapter probe would stop describing the device Burn actually runs on.
      wgpu 30 unblocks with the burn bump, exactly as the Stack note says — not before.
      *(2026-08-20 research)* One refinement to the migration shape: the associated element types are
      not simply deleted — they move off `Backend` onto a new **`BackendTypes`** trait, and the release
      notes steer callers to the **type aliases** (`Device<B>`, `FloatTensor<B>`) instead of naming
      associated types directly, specifically to dodge resolution problems. That is actionable now, at
      zero migration risk: every place we write `B::FloatElem` / `B::IntElem` by hand (`backend::
      {float_dtype,int_dtype}` and each loader's `target_float` derivation) is a place the 0.22 diff will
      land, so preferring the alias form where one already exists shrinks that diff before the bump.
      — https://github.com/tracel-ai/burn/releases
      *(2026-08-20, second run)* Two corrections and one addition, all from reading what is actually
      published rather than the migration note's summary. (1) **`burn-store` 0.21 does NOT ship a
      `FloatCastAdapter`** — its adapter set is `PyTorchToBurnAdapter` / `BurnToPyTorchAdapter` /
      `HalfPrecisionAdapter` / `ChainAdapter` / `IdentityAdapter`, and `HalfPrecisionAdapter` is
      f32<->f16 only, not the arbitrary target-dtype cast `CastFloatAdapter` does. So "evaluate
      replacing our `CastFloatAdapter`" is a 0.22 task, not something already available and skipped.
      (2) **wgpu 30's f16 story is bigger than "f16 beyond SPIR-V"**: `SHADER_F16` now works in WGSL
      and GLSL as well as SPIR-V passthrough (add `enable f16;` at the top of the shader), which
      matters because it means the f16 win stops being Vulkan-only — the `vulkan` feature's SPIR-V
      path is currently the only way we get f16 kernels, so a DX12/Metal consumer gets f32 today and
      would not after the bump. (3) wgpu 30 also lands **cooperative matrix load/store** (WGSL in;
      SPIR-V/Metal/WGSL out), gated on `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` and
      currently **8x8 f32 only** — too narrow to be the decode lever yet, but it is the seam a
      tensor-core matmul would eventually ride, so watch the supported configurations grow.
      — https://docs.rs/burn-store/latest/burn_store/ · https://github.com/gfx-rs/wgpu/releases
      *(2026-08-28) Three of this item's named sub-questions are now ANSWERED, on 0.22.0-pre.3.
      (a) **`FloatCastAdapter`: adopted, ours deleted.** burn-store now ships it, and it is the same
      thing `CastFloatAdapter` was — arbitrary float target, non-float and already-target tensors pass
      through, the cast composed lazily onto the byte source rather than run at adapt time. The 40-line
      local copy is gone and every loader's `PyTorchToBurnAdapter.chain(...)` now names upstream's; the
      `should_panic` guard on a non-float target survives because upstream asserts the same thing.
      (b) **`TensorSnapshot` is `burn_pack::Tensor`** and `ModuleAdapter::adapt` takes it BY VALUE plus
      a `ModuleContext<'_>` (the container stack at that point in the traversal) — a real redesign, but
      it cost Mummu nothing precisely because (a) deleted our only implementor. An adapter that changes
      dtype or shape must now go through `burn_store::bridge::map_data` so the writer can reserve
      `byte_len` before any provider runs; note that for whatever adapter comes next.
      (c) **wgpu 30 arrived with the bump**, as this item predicted — no separate action, and no second
      wgpu in the graph. Still open here: the dtype-pinning / alias story (the `Gpu`/`GpuF16` seam) and
      the graph-capture measurement, which pre-3 now makes possible — see the new item below.*
      *(2026-09-23 research) **pre.4 is out (2026-09-22) and is NOT a version bump — budget a port.**
      Read before touching it: https://github.com/tracel-ai/burn/compare/v0.22.0-pre.3...v0.22.0-pre.4
      and the migration guide that is itself new in pre.4,
      https://github.com/tracel-ai/burn/blob/v0.22.0-pre.4/burn-book/src/migrating-to-0.22.md (a
      migration guide appearing IS release prep — 0.21 went pre.5 to stable in two days, 0.20 pre.6 to
      stable in four weeks; there is still no milestone and no maintainer date, so do not plan around
      one). The bump is all-or-nothing: pre.4 pins `cubecl = "=0.11.0-pre.4"` and `cubek =
      "=0.3.0-pre.4"`, so every `=`-pinned crate in our manifest moves together or none do. What lands
      on us, worst first:
      - [ ] **CubeCL runtime erasure** (cubecl #1590/#1603/#1604): `CubeTensor<R>` becomes `CubeTensor`,
        the `CubeRuntime` trait is gone, `ComputeClient`->`Client`, `empty_device::<R, E>` ->
        `empty_device::<E>`, `R::client(device)` -> `device.client()`. Every file naming a CubeCL
        runtime type is touched — mechanical, but wide, and the packed Q4 GEMV lives right in it.
      - [ ] **`#[backend_extension(Wgpu, ...)]` no longer compiles.** The selector catalog is now
        `Cube, Flex, NdArray, LibTorch, Remote, Capture`; `Cube` covers every CubeCL runtime and
        `Wgpu`/`Cuda` are not selectors. No deprecation path. Upside: a new `Fusion` selector
        (burn #5673) generates the `Fusion<B>` impl we hand-wrote — but read its caveat first, it
        returns the metadata callback's non-tensor fields WITHOUT waiting for execution and discards
        the backend's, unchecked even in debug.
      - [ ] **`CubeTensor` shape/rank now go through `logical_shape()`/`logical_rank()`** because of
        storage tiling (a tiled tensor's physical dims split each matrix dim in two), and
        `From<CubeTensor> for TensorHandle` must use `from_metadata` or the tiling is lost. Anything
        of ours that rebuilds a handle from shape+strides is wrong after the bump.
      - [ ] **No implicit backend fallback** (burn #5722): `Device::default()` panics unless a backend
        feature is named. Our feature list must become explicit.
      - [ ] `burn_store::nested` -> `burn_store::pytorch_reader::nested` (the reader is its own
        burn-free crate now, #5656), `Tensor::into_primitive` -> `try_into_primitive::<B>()`,
        `TensorData::to_vec`/`into_vec` -> `try_to_vec`/`try_into_vec`, `AutodiffModule` merged into
        `Module` (#5721), quant scheme `with_level`/`with_param` -> `per_tensor`/`per_block`.
      - [ ] Unchanged and therefore cheap: `Device::flex()`, `into_data_async`, `CustomOpIr`'s fields,
        the memory-pool API (`memory_pool_usage` and friends), and `burn-capture` is byte-identical,
        so the graph-capture item below does not move.
      Two reasons to want it anyway, both measured upstream rather than promised: cubecl #1659 and
      #1621 are **autotune-cache poisoning fixes** (a failed probe allocation used to be cached as the
      device's peak throughput; and warm-cache tuning measured a 21 MB weight at >400 GB/s when its
      cold rate was 124 GB/s, picking a winner on a read no real call gets) — which means a cache
      written by pre.3 should be distrusted and re-measured, and it cuts against "warm every perf
      probe" for autotune specifically. And cubecl #1672 adds `MemoryDeviceProperties::max_memory`,
      the card's total capacity from the runtime — a number the live-placement item has been deriving
      from NVML. Also relevant: burn #5678 fixes cross-device tensor moves that silently never wrote
      the destination on wgpu/ROCm/Metal, and left the scales behind on a quantized same-runtime move.*
- [x] **Measure burn 0.22's graph capture on the decode step — the named lever for dispatch-bound
      decode.** 0.22.0-pre.3 ships a **graph-capture backend producing `GraphIr`** (plus a fix to
      preserve initializers across capture scopes), and it is now in the tree rather than a
      release-note promise, so the measurement the perf section has been deferring since 2026-08-06 is
      finally runnable. The argument for it is unchanged and still the strongest one on the board: a
      kernel launch costs ~5-10 µs of CPU time, a forward dispatches hundreds, batch-1 decode is where
      that sequencing dominates — and every per-kernel substitution tried instead (SPIR-V aside) has
      failed to move the number, most recently the flash-attention A/B. Shape of the work: capture ONE
      decode step (`t == 1`, shape-stable — the same property `CausalLm::warm_up` already relies on),
      replay it per token, and A/B against the recorded f32 60.0 ms/token and f16 20.5. Gate exactly
      like every other numeric change: `tests/parity_gguf.rs` on BOTH feature sets and
      `bench/BASELINE.md` budgets, because a captured graph that skips a readback is precisely the
      shape of a fast wrong answer. Prefill is NOT a candidate (kernels key on prompt length).
      *(2026-08-28 research.)* — https://github.com/tracel-ai/burn/releases/tag/v0.22.0-pre.3
      *(2026-09-13) MEASURED, and this item named the WRONG mechanism.* Two different things ship
      under "graph capture" in 0.22.0-pre.3, and the `GraphIr` one above is not the lever.
      **(1) `Device::capture()` / `Device::capture_scope`** (burn-tensor, feature `capture`) is a
      **non-executing recorder**: it produces a `CapturedGraph`/`GraphIr` by recording ops instead of
      running them. Its only executing consumer is `burn-remote`'s server worker, and that path's
      `Graph::replay` hands each bound op to `TensorInterpreter::register_op` **one at a time**
      (`burn-router/src/graph.rs`) — it saves re-serializing the op graph across the wire, not kernel
      launches. On a local wgpu device there is no wire, so it buys nothing.
      **(2) `burn::tensor::capture(device, closure) -> Graph::replay()`** (NOT feature-gated) is the
      real lever, and it reaches wgpu: `Backend::graph_{prepare,start_capture,stop_capture,replay}`
      are implemented by burn-cubecl over cubecl's `ComputeClient::{start,stop}_capture`, and
      `cubecl-wgpu` implements them as a **software graph** (`WgpuGraph`) — WebGPU has no
      re-submittable command buffer, so replay stays O(n) in dispatches and only the per-launch
      constant shrinks: pipeline lookup, binding resolution, info-uniform upload and bind-group
      creation all happen once at record time.
      **The number, on this card (RTX 4070 Ti SUPER, Vulkan/SPIR-V, `fusion` on):** a dependent
      32-matmul chain, 50 timed iterations with a device sync after each (the honest decode shape —
      every token ends in a readback), swept over square side. Capture **is supported** — every row
      took the graph path, not the fallback, which contradicts burn-tensor's own doc claim that
      hardware graphs are "CUDA/HIP" and everything else "simply re-executes the closure".
      | side | uncaptured us/dispatch | replayed us/dispatch | saved | share |
      |-----:|-----------------------:|---------------------:|------:|------:|
      |   64 |                  36.45 |                 7.15 | 29.30 |   80% |
      |  128 |                  30.42 |                14.23 | 16.19 |   53% |
      |  256 |                  46.66 |                32.22 | 14.44 |   31% |
      |  512 |                  82.54 |                69.19 | 13.35 |   16% |
      | 1024 |                 199.16 |               183.64 | 15.52 |  7.8% |
      The saving is **a constant ~13-16 us per dispatch** — flat across a 16x span of GPU work, which
      is what a launch-overhead win must look like — and it is 80% of the pass in the small-tensor
      regime batch-1 decode actually lives in, vanishing into the GPU-bound rows as the control
      predicted. This also **refines the "~84 us/launch" figure** from the 2026-09-11 Flash-Next
      assessment: the *removable CPU-side* part of a launch is ~14 us, not the whole 84.
      Probe: `crates/mummu/examples/graph-capture-probe.rs`
      (`cargo run -p mummu --example graph-capture-probe`).
      **Confirmed in `--release`, on a quiet box** (load 8.7, GPU idle) — us per dispatch:
      | side | uncaptured | replayed | saved | share |
      |-----:|-----------:|---------:|------:|------:|
      |   64 |      22.85 |     6.32 | 16.53 |   72% |
      |  128 |      21.94 |    13.62 |  8.32 |   38% |
      |  256 |      41.90 |    31.87 | 10.04 |   24% |
      |  512 |      81.73 |    69.16 | 12.57 |   15% |
      | 1024 |     194.86 |   183.25 | 11.61 |  6.0% |
      The strongest evidence that this measures what it claims: the **replayed column is
      profile-independent** — 6.32/13.62/31.87/69.16/183.25 in release against
      7.15/14.23/32.22/68.95/183.64 in dev, i.e. within noise at every size. That is what must happen
      if the replay path runs entirely in optimized dependency code, and it is why the dev numbers
      were trustworthy in the first place (`[profile.dev.package."*"] opt-level = 2` covers
      burn/cubecl/wgpu; only the probe's own driver is -O0). The *uncaptured* arm does shrink in
      release at the small sizes (22.85 vs 36.45 at side 64), so the honest headline across both
      profiles and both load conditions is **a constant ~8-17 us/dispatch saved**, not a single
      figure — and the shape (flat in absolute terms, large share when small, negligible when
      GPU-bound) reproduces in both.
      **(2026-09-13, same run) The dispatch count is now MEASURED too, so the us/dispatch above
      converts into ms/token.** `crates/mummu/examples/decode-dispatch-count.rs` counts CubeCL's own
      execution log (`[profiling.logger] level = "minimal"`, which logs exactly the kernels that run
      and no timing) across two token counts and subtracts, so the model load, the warm-up and the
      prefill cancel instead of having to be modelled. Qwen2.5-1.5B-Instruct, f32, release:
      **1289 GPU dispatches per decode token** — 6343 at 4 tokens, 8921 at 6, 12788 at 9, i.e. a
      slope of exactly **1289.0 over every interval**, with the 6-token point predicted to the
      dispatch before it was run. That is ~46 dispatches per layer over 28 layers.
      Two confounds had to be removed first and are worth recording, because both make the count
      non-linear and neither is obvious: **autotune** executes candidate kernels that the log counts
      as real dispatches (the first, cold, run read 7000 where the warm run reads 6343, and slopes
      swung between 17 and 726 per token), and **EOS** silently caps generation, so a run asking for
      20 tokens returned 9 and the requested count is the wrong denominator. Warm the cache and use
      tokens *returned* and the measurement becomes bit-reproducible — two independent runs at each
      point returned identical counts.
      **What that buys, stated as a bound rather than a promise.** Against `bench/BASELINE.md` for
      this exact model: f32 decode 60.0 ms/token is **46.5 us per dispatch**, f16 20.5 ms/token is
      **15.9 us per dispatch**. The capture probe's removable constant is ~8-17 us/dispatch. So on
      **f32** the ceiling is roughly **10-22 ms/token (17-37%)** — the single largest lever measured
      on this path to date. On **f16** the entire per-dispatch budget (15.9 us) is already inside the
      probe's removable band, which says f16 decode is close to purely launch-bound and that the
      constant cannot be subtracted in full there; the realizable f16 win is however much of that
      15.9 us is CPU-side, and bounding it needs the applied experiment, not arithmetic. Note also
      that #1504's info-uniform caching overlaps this saving, so the two must be measured together.
      **What this still does NOT say** is what an applied decode step actually wins, because the
      applied work is gated on a hard constraint both probes sidestep: a
      captured graph replays against **the exact device buffers captured**, so a decode step can only
      be captured once its KV cache, token buffer and logits buffer are *pinned* across steps and
      refreshed in place on the capture stream. Mummu's caches grow per step today. Next, in order:
      (a) DONE — 1289 dispatches/token, above; (b) pin the
      decode step's buffers; (c) capture and A/B against the recorded f32 60.0 / f16 20.5 ms/token,
      gated on `tests/parity_gguf.rs` on BOTH feature sets — a captured graph that skips a readback is
      exactly the shape of a fast wrong answer.
      — https://docs.rs/burn-tensor/0.22.0-pre.3/burn_tensor/fn.capture.html
      *(2026-09-13 research)* The upstream changelog corroborates the mechanism split measured above
      and names two more wgpu launch-cost levers landing in the SAME pinned cubecl 0.11.0-pre.3, so
      they are available now rather than pending a bump. **#1505 "wgpu graph capture"** is the
      software graph this run measured (CUDA's is #1469, HIP's #1415 — separate implementations, which
      is why burn-tensor's "CUDA/HIP only" doc comment is merely stale rather than describing a
      missing wgpu path). **#1504 "metadata info uniforms caching"** is the per-dispatch info-uniform
      upload being cached — i.e. part of the ~14 us this probe measures as *removable* is already
      being attacked outside capture, so the two overlap and should be re-measured together rather
      than summed. Two autotune entries bear directly on the warmup discipline this probe needed and
      on the standing stale-cache hazard: **#1449** adaptive autotune scheduling with early
      elimination and **#1462** roofline bounds (scoring candidates against a measured device
      ceiling). Also worth tracking but NOT yet evaluated here: the tree already carries **`cubek`
      0.3.0-pre.3** (a whole kernel family — `cubek-matmul`, `cubek-attention`, `cubek-convolution`,
      …), whose stated aim is to move hardware specialization and error handling OUT of every launch
      and into JIT compile time, caching kernel specializations on first compile. That is the same
      dispatch-cost target from a different direction, and nothing in Mummu currently measures it.
      — https://github.com/tracel-ai/cubecl/releases
      *(2026-10-01) APPLIED — `mummu::capture`, on by default in serve.* Steps (b) and (c) above,
      for Qwen3 and the production qwen35 family. The decode step is re-laid out so nothing it
      touches moves: `nn::static_kv` preallocates the KV cache per slot, writes each step's row in
      place with an index computed on the device from a positions buffer (`scatter_nd` Assign — an
      assignment, so the capture warm-up's repeated runs are idempotent), attends over a 256-key
      **bucket** masked per slot, and gathers `RoPE` rows from tables uploaded once. qwen35's
      `DeltaNet` conv window and recurrent state advance in place (`static_kv::overwrite`), and
      because they are NOT idempotent the driver copies them before a capture and writes them back
      after (`StaticState::{mark,rewind}`) — capturing runs the step ~6 times. Token and position
      are two device buffers rewritten in place between replays (a copying write would leave the
      graph reading the stale buffer: a replay that repeats a token forever, silently — asserted
      `can_mut` instead). One graph per bucket; the static state starts at prompt + 512 positions
      and doubles on demand (graphs dropped first), so memory follows use. cubecl streams are per
      thread, so a generation runs on one thread (`capture::on_this_thread`: `block_in_place` +
      `pollster` on tokio's multi-thread runtime). **Gate:** `tests/real_capture.rs` — dynamic,
      static and captured decodes identical over 160 greedy tokens in **f32** on both models; in
      **f16** a different reduction order tips a near-tie eventually (the 2B at token 74, a ship's
      name — and the dynamic path itself flipped between "Gull" and "Siren's Keep" across runs), so
      f16 is gated on a 48-token shared prefix. CPU legs: toy Qwen3 and toy qwen35 (both block
      kinds, GQA groups, a 1,100-token decode that grows the state twice) exact in every mode.
      **The numbers (RTX 4070 Ti SUPER, Vulkan, quiet, warm, `check_mode = "auto"`):**
      | model, precision | dynamic ms/token | static | captured | speedup |
      |---|---:|---:|---:|---:|
      | Qwen3.5-2B f16 (gguf) | 17.1 | 16.6 | 11.7 | 1.46x |
      | Qwen3.5-2B f32 (gguf) | 20.6 | 18.4 | 16.6 | 1.24x |
      | Qwen3-0.6B f16 | 14.2-22.8 | 14.8 | 10.1-10.2 | 1.4-2.3x |
      | Qwen3-0.6B f32 | 35.5 | 34.1 | 33.3 | 1.07x |
      f32 is kernel-bound (single-row matmuls at ~70 GB/s effective), so capture moves it least;
      f16 is launch-bound and moves most — the prediction above, now measured. **Through serve**
      (the 2B from its layered pack, Q8 on the card, 200 tokens via the ollama shim): 24-30
      ms/token with `MUMMU_GRAPH=off`, **13.0-13.4 captured** (75-77 tok/s), the same text. Two
      traps found on the way, both in the persistent pool a capture window allocates from: every
      slice there is exact-fit and is reused only by an allocation of the same size until an
      explicit cleanup, so (1) a `repeat_kv` copy of the cache per layer per warm-up run made a
      16-slot graph ~5.6 GB — the static attention now groups each kv head's query heads as the
      rows of one matmul instead — and (2) a process that sees many batch shapes held every shape's
      working set (16 GB card OOM at 16 slots) — graphs are dropped with an explicit
      `memory_cleanup`. `MUMMU_GRAPH=off|static` are the A/B arms.
- [x] Silence the pre-existing `LNK4098` (LIBCMT defaultlib conflict) the 2026-07 nightly toolchain's
      new `linker_messages` lint now surfaces when linking the `mummu` lib-test binary — find which
      native dep object embeds the static-CRT directive (tokenizers' C++ deps are the suspects) and
      align it, rather than allowing the lint. *(2026-07-16, predates this run's changes — verified by
      an A/B build at HEAD.)* *(2026-07-16, later run) **Fixed at the source, no lint allow.** The
      culprit is `esaxx-rs`: its build.rs hardcodes `.static_crt(true)`, so `esaxx.lib` embeds
      `/DEFAULTLIB:LIBCMT` + `/FAILIFMISMATCH:RuntimeLibrary=MT_StaticRelease` while rustc-msvc links
      the dynamic CRT (`dumpbin -directives` confirmed; the sibling `onig.lib` correctly carries
      `/DEFAULTLIB:MSVCRT`). Upstream is aware and stalled — Narsil/esaxx-rs#11 open, its PR #19
      (`static_crt(false)`) unmerged — so the fix is ours: tokenizers now resolves with
      `default-features = false, features = ["onig", "progressbar"]`, dropping only `esaxx_fast`.
      That feature exists solely to accelerate the Unigram **trainer** (`models/unigram/trainer.rs`
      picks `esaxx_rs::suffix` over the pure-Rust `suffix_rs`), which a runner never runs; `onig` is
      load-bearing (`SysRegex`) and stays pinned. `cargo tree -e features` now resolves `esaxx-rs`
      with **no features** — its build.rs compiles nothing, so the C++ object is gone rather than
      merely tolerated. A/B proof: LNK4098 1 → 0 on a forced relink, zero warnings. Behaviour proof:
      BOTH GGUF tokenizer byte-identity tests still pass (`real_{qwen2,lfm2}_gguf_tokenizer_matches_the_hf_tokenizer`),
      and all three parity gates re-passed — Qwen2 max |Δlogit| 2.29e-5 + Ollama greedy byte-identical,
      LFM2 top-5 exact at 1.4879674843625068e-2, GGUF quantized leg unchanged.
      https://github.com/Narsil/esaxx-rs/issues/11 · https://github.com/Narsil/esaxx-rs/pull/19
- [x] The real-weights **GPU tests overflow the stack in the `dev` profile** — `real_gguf`'s
      `real_{lfm2,qwen2}_gguf_loads_and_decodes_on_gpu` die with `STATUS_STACK_OVERFLOW` on a CubeCL
      worker thread (`DSD-4-0`), while the identical tests pass in `--release` (7/7 in 76.9 s). Verified
      **pre-existing** by an A/B at unmodified HEAD, so it is not the tokenizers-feature change. Until
      it is root-caused, the real-model suites must be run `--release`; the fix is likely a bigger
      spawn-time stack for the CubeCL worker (or a debug-profile `opt-level` bump for the burn stack).
      *(2026-07-16)* *(2026-07-16, same run) **Fixed** — it was the `opt-level`, not the stack size:
      `[profile.dev.package."*"] opt-level = 2` optimizes **dependencies only**, so burn/CubeCL's deep
      generic tensor call chains stop keeping every inlinable frame live at once, while our own crates
      stay `-O0` and fully debuggable. The whole real-model suite now runs in `dev`: `real_gguf` 7/7
      (262 s vs 76.9 s in release — slower, but no longer impossible) and `real_inference` 4/4.
      `[profile.release]` is untouched, so parity and the perf budgets are unaffected by construction.
      Dropping `--release` from the real-model suites is now a choice, not a workaround.*
- [x] Cargo workspace: `crates/mummu` (the library), model code generic over `B: Backend`. `.gitignore`
      (Rust); commit `Cargo.lock` for reproducible builds/benchmarks. *(2026-07-09) Workspace + both
      crates; pinned combo burn 0.21 / wgpu 29 / tokenizers 0.22 / criterion 0.7; release profile fat-LTO.*
- [x] `cargo build` / `test` / `clippy --all-targets` green baseline; `mummu-bench` (criterion) crate stub.
      *(2026-07-09) All green; criterion harness wired via a smoke bench.*
- [x] The **`candle-core` entries in the workspace `Cargo.lock`** are correct and not prunable — root
      cause was misdiagnosed. They are NOT `tools/candle-probe` orphans (that is a separate workspace with
      its own lock); they come from **`burn`'s optional `burn-candle` backend**: `burn` declares
      `burn-candle` as a feature-gated optional dependency, `burn-candle → candle-core → tokenizers 0.22.2`,
      and Cargo.lock records a package's full *optional*-dependency closure regardless of which features are
      enabled. `cargo tree -i candle-core` prints "nothing to print" (nothing reaches it under our enabled
      features) precisely because it is an unenabled optional — that is expected, not an orphan. Proof it is
      inherent: a from-scratch `rm Cargo.lock && cargo generate-lockfile` re-adds candle-core (and the
      0.22.2 tokenizers it pulls). Nothing to fix — it is a normal, harmless artifact of Burn shipping a
      Candle backend behind a feature we never turn on; it costs zero compile time (never built) and would
      only disappear if Burn stopped declaring the optional dep. *(2026-07-17)*
- [x] **The Windows -> Linux migration left the working tree CRLF against LF blobs — 181 files of pure
      line-ending noise, and it was also the "never run a bare `cargo fmt` here" hazard.** `git status`
      in the main checkout reported 181 modified files, **91,840 insertions + 91,840 deletions**, modes
      unchanged (`100644 -> 100644`); `git diff --ignore-cr-at-eol --stat` came back **empty**, proving
      the whole diff was line endings and zero content. Cause: the tree was checked out on the Windows
      host under `core.autocrlf=true` (CRLF in the working tree, LF in the blobs) and copied verbatim
      onto the btrfs volume, where `core.autocrlf` is unset — so every CRLF line reads as a change. A
      fresh `git clone` on this host was clean, which is the control. Fixed both ways: the main checkout
      was restored from the blobs (lossless, per the `--ignore-cr-at-eol` proof) and `.gitattributes`
      now pins `* text=auto eol=lf` (plus `binary` for png/ico/icns), so a checkout is deterministic
      regardless of anyone's local `core.autocrlf`. Second-order win: this was ALSO why a bare
      `cargo fmt` buried small changes under thousands of noise lines — rustfmt was rewriting every line
      ending, not the code. With LF restored `cargo fmt --check` reports **0 diffs**; the repo is
      rustfmt-clean and `cargo fmt` is safe again. *(2026-09-07)*
- [x] **Clippy back to zero: 61 warnings cleared, and five of them were real defects, not lint noise.**
      The tree was clippy-clean when written; rustc 1.100.0-nightly (2026-08-29) moved the lint set under
      it. Four were genuine bugs. (1) **`flex/kernels.rs` module docs rendered as a blockquote** — a
      wrapped line began `>> 4`, so rustdoc swallowed the rest of the packing explanation into a quote;
      `vnni-gemv-probe.rs` had the same shape with a line starting `+ f32 scales…` becoming a markdown
      list. Both fixed by reflowing so the operator is not line-initial. (2) **`prefill.rs` carried a
      statement that did nothing** — `4096f64.div_euclid(cf).max(0.0);` under a "silence" comment.
      (3) **`engine.rs::layers_that_fit` was dead but still documented as live** — superseded by
      `layer_prefix_that_fits` (the actual caller) and orphaned in that refactor, while a doc link and a
      design comment still named it; deleted and both references repointed. (4) **`kernels.rs`'s
      `overflow_budget_holds` asserted a compile-time tautology** (`4 * 15 * 127 < i32::MAX / 1024`),
      testing nothing; it now derives the worst-case lane sum at runtime and names the budget it checks.
      Two were clippy false positives and were NOT papered over: `qwen2.rs`'s `let _ = warm_up(..)` only
      looks like a dropped future — `warm_up` validates eagerly *outside* the future precisely so a
      `should_panic` test sees the panic (its own comment says so), so only the binding was renamed; and
      `redundant_field_names` fired inside `derive_new`'s expansion pointing at a struct field
      *declaration* with a suggestion that is not valid Rust, so the derive was replaced with a
      hand-written `new`. The rest were mechanical (`is_multiple_of`, `is_none_or`, `clamp`,
      `checked_div`, iterator-over-index in the AVX-512 kernels, four `type` aliases, a 9-argument
      signature folded into a `GemvShape`, and both `HybridKv` variants boxed — boxing only the larger
      one merely inverts the imbalance). One `#[allow(dead_code)]` was necessary: `llama_ref`'s
      `Completion::content` is read by `parity_lfm2` but not by the other three parity binaries that
      include the module, and `#[expect]` would fire "unfulfilled" in the one that does read it. Gate
      after: `clippy --all-targets` 0 warnings, `fmt --check` 0 diffs, **397 tests passed / 0 failed**
      across 43 binaries. *(2026-09-07)*
- [x] **`burn-candle` is gone in 0.22, and with it the `candle-core` lock entries** — retiring the
      2026-07-17 item above, which correctly explained those entries as the closure of burn's *optional*
      `burn-candle` backend. burn 0.22 removed that backend outright, so
      `grep -c 'name = "candle-core"' Cargo.lock` is now **0**. Nothing to do: that item predicted the
      entries "would only disappear if Burn stopped declaring the optional dep", and it did.
      *(2026-09-07 research)* — https://github.com/tracel-ai/burn/releases/tag/v0.22.0-pre.3
- [ ] **The model fixture cache did not survive the migration.** `~/.cache/mummu-models/` did not exist
      on this host and no `.gguf` file existed anywhere on the volume, so every `#[ignore]` real-model
      test and the whole `bench/BASELINE.md` suite was unrunnable. **Qwen2.5-1.5B-Instruct was refetched
      this run** (2.9 GB — `model.safetensors` 3,087,467,144 B plus tokenizer/config/merges), restoring
      `MUMMU_QWEN2_DIR`: the `parity_qwen2` legs, `real_inference`, `budget.rs` and the criterion bench.
      Still missing, each blocking its own gate until refetched: `qwen3-0.6b` + `Qwen3-0.6B-Q4_K_M.gguf`,
      `qwen2.5-0.5b-instruct`, `lfm2.5-1.2b`, `qwen3-4b-q4km`, `flan-t5-small-tok`, `tinyllama-tok`,
      `olmoe-1b-7b-0125-instruct` (both the 4.21 GB GGUF and the 13.84 GB safetensors twin), `olmoe-tok`
      and `qwen2.5-1.5b-instruct-q4km`. The fixture-backed parity tests are unaffected — their reference
      logits are committed under `crates/mummu/tests/fixtures/`, which is exactly the property that
      design was chosen for. *(2026-09-07)*
      *(2026-09-13) Mostly RESTORED — this item's "still missing" list is now stale.* An unattended run
      on 2026-09-10 refetched most of the cache but died before committing its roadmap tick, so the
      text above understated what is on disk. Present and verified this run: `qwen3-0.6b` (1.5 GB),
      `Qwen3-0.6B-Q4_K_M.gguf` (379 MB), `qwen2.5-0.5b-instruct` (954 MB), `lfm2.5-1.2b` (2.2 GB,
      safetensors + tokenizer + chat template), `qwen2.5-1.5b-instruct-q4km` (1.1 GB),
      `qwen2.5-1.5b-instruct` (2.9 GB), `flan-t5-small-tok`, `tinyllama-tok` — 8 of the 10 entries,
      which restores the `parity_qwen3`/`parity_lfm2`/GGUF legs and the CPU budget gate alongside the
      qwen2 ones. **Still missing, each still blocking its own gate: `qwen3-4b-q4km`,
      `olmoe-1b-7b-0125-instruct` (the 4.21 GB GGUF and its 13.84 GB safetensors twin), and
      `olmoe-tok`** — i.e. the MoE gates specifically. Also still absent and tracked separately: the
      qwen3.5-2b BF16 fixture `parity_qwen35` wants. Refetching the OLMoE pair costs ~18 GB against
      8.5 TB free, so it is bandwidth, not space, that gates it.
      *(2026-09-23) **The MoE gates are back, and so is qwen3.5-2b.*** Fetched this run:
      `olmoe-1b-7b-0125-instruct-q4km/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (4,213,512,192 B, from
      `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`) and `olmoe-tok/` (`tokenizer.json` 3.57 MB plus
      `tokenizer_config.json` and `config.json`, from the non-GGUF repo — the GGUF repo does not ship
      them). Three gates that were unrunnable now pass on this host, run `--release`:
      `real_olmoe_quant::olmoe_per_expert_q8_agrees_with_f32_and_answers` (362 s),
      `real_olmoe::olmoe_gguf_tokenizer_matches_the_hf_tokenizer` (byte-identical on 8 prompts) and
      `real_olmoe::olmoe_gguf_loads_and_decodes_on_cpu` (16 layers x 64 experts loaded in 117.1 s,
      6 tokens in 6.5 s = 1.09 s/token, "2 + 2 equals 4."). `qwen3.5-2b` is present too
      (`Qwen3.5-2B-BF16.gguf`, 3,775,709,216 B) — the separately-tracked absence above is stale.
      **Still missing: `qwen3-4b-q4km`, and OLMoE's 13.84 GB safetensors twin**
      (`allenai/OLMoE-1B-7B-0125-Instruct`, which `load_from_dir` fuses into `[experts, out, in]`
      banks) — the GGUF leg is what the three gates above needed, the safetensors leg is its own.
      `budget_moe::olmoe_moe_cpu_decode_stays_inside_its_budget` was NOT run: it wants ~30 GB of
      commit and the live `mummu-serve` deployment was holding 54-68 GB of this 124 GB box all run.
- [ ] **Linking is the memory peak of this build, and the linker is `rust-lld`, not `ld`.** Worth
      writing down because it cost this run three failed gates and two wrong diagnoses. `cc` execs
      GCC's `collect2` (a ~2.6 MB wrapper) which execs
      `~/.rustup/toolchains/*/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld/ld` -> **`rust-lld`**, so
      any monitor grepping for `ld`/`collect2` measures nothing and silently reports the *compile*
      phase instead. Measured: **6.9–7.2 GB RSS for one link**, ~14.9 GB across four concurrent links,
      against 80–97 GB MemAvailable — so `-j` should be chosen against ~7 GB per concurrent link, not
      against compile RSS. Three runs died with `collect2: fatal error: ld terminated with signal 9`,
      on a **different example each time** (`packed-gemv-probe`, `pack-import`, `fromdata-probe`),
      including at `-j 1` with a single linker and ~88 GB free. Not memory and not a resource limit:
      **zero** kernel OOM records for the whole boot and **zero** `systemd-oomd` kills since it started
      2026-09-05, and a later `cargo build --examples -j 6` completed clean (`EXIT=0`, 0 kills, peak
      6.9 GB). The open question is what sends the SIGKILL; the leading candidate is cross-session
      interference — this box runs 17 scheduled routines, a sibling (`nanna-nightly`) was building
      throughout, every agent session shares the one `app-com.anthropic.Claude-*.scope` cgroup as the
      same user, and a broad `pkill` from any of them takes out another's linker (this run demonstrated
      the reverse: its own `pkill -9 rustc` killed the Nanna build's compiles). Until it is pinned down,
      treat a lone `signal: 9` at link as transient and retry before believing it. *(2026-09-07)*
      *(2026-09-13) The default `-j` is the actual hazard, and it is self-inflicted — no co-tenant
      needed.* A plain `cargo build --workspace --all-targets` in a fresh worktree reached the example
      link phase and spawned **16 concurrent `rust-lld`** (this workspace has ~30 example targets, and
      cargo sizes `-j` from the 7950X3D's thread count, not from link RSS). Measured here at
      **~4.2-4.9 GB RSS each**, that is ~58 GB of linkers at once; with the box at 124 GB total but
      only ~48 GB available behind the household-server co-tenants, the build went to swap and the
      load average reached **258**, where it sat making almost no progress for ~25 minutes. Capping to
      `-j 6` — the same figure the 2026-09-07 note arrived at from the ~7 GB/link measurement — linked
      the whole thing without swapping. So the standing advice should be stronger than "choose `-j`
      against ~7 GB per link": **this workspace's example count makes the DEFAULT `-j` unsafe on this
      host**, and an unattended run should pass `-j 6` rather than discover it. Worth a `[build] jobs`
      entry in the workspace `.cargo/config.toml` so no future run has to rediscover it — filed as its
      own to-do below. One more operational note, since a killed build leaves debris: `rust-lld`
      children **survive** their `cargo` parent's death (16 orphans still held ~58 GB after cargo
      exited), so a run that aborts a build must reap them by PID — and per the never-broad-`pkill`
      rule above, by PID filtered on this worktree's path, never by name.
      *(2026-09-13, same run — the REAL root cause, and it is not `-j`.)* Capping to `-j 6` did not
      fix it: the six remaining linkers then sat for **50+ minutes at 2-3% CPU each**, main thread in
      `futex_do_wait`, while `vmstat` read **64-71% iowait with ~99 blocked**. They were not CPU-bound
      and not memory-bound — they were starved on disk. `/mnt/deepmem` is a **4-device btrfs spanning
      `sda`+`sdb`+`sdc`+`sdd`, and all four are SPINNING DISKS** (`lsblk -o NAME,ROTA` reports
      `ROTA=1`; `btrfs filesystem show` reports the span). So every household co-tenant on that volume
      — qbittorrent, Plex, duplicati all live there — contends with the build at the *filesystem*
      level, and a saturated `sdb` stalls a build whose files sit on `sdd`. That is the same
      113-194 MB/s-collapses-to-1-5 MB/s signature already recorded for cold model loads; it applies
      to **linking** just as hard, and 30 example targets plus 30 integration-test binaries is the
      most link-heavy phase this workspace has.
      **The fix is the target directory, not the job count.** `/` is NVMe (`omarchy_root`, 559 GB
      free). Re-running the identical `cargo test --workspace` with
      `CARGO_TARGET_DIR=/var/tmp/mummu-nightly-target` flipped the machine from 64-71% iowait to
      **73% user / 1% iowait**, and compiled 96 crates in ~3 minutes against ~25 minutes for the same
      work on the array. An unattended run should put the target dir on NVMe and remove it at the end
      (the routine's own "never leave a multi-GB target behind" rule then applies to `/var/tmp`, where
      33 GB matters more than it does on a 15 TB array). Filed as a to-do below.
- [x] **`crates/mummu/examples/src/` was a 25,984-line dead duplicate of `crates/mummu/src/` — deleted.**
      Added by commit `769d218` ("stuff", 2026-08-31), which landed on `main` outside the PR process.
      Cargo never built it: a subdirectory of `examples/` is only a target when it contains `main.rs`,
      and `find crates/mummu/examples/src -name main.rs` returned **0**. It had already diverged from the
      real source (`diff crates/mummu/src/gguf.rs crates/mummu/examples/src/gguf.rs` reported a
      difference), so it was stale weight that silently polluted every `grep`/`rg` over the crate — it
      cost the 2026-09-07 run a wrong read of where `TensorSnapshot` is used and doubled the apparent
      site count when auditing `HybridKv`/`ParamSrc`. Proof the delete is inert: no `[[example]]` entry
      anywhere (auto-discovery only), no `include!`/`#[path]` reference from outside the tree, and
      `cargo metadata` reports the **same 30 example targets before and after**, none named `src`.
      40 files, 25,984 deletions. *(2026-09-07)*
- [x] **Pin `-j` for this workspace in `.cargo/config.toml`.** Following from the linker note above:
      add a `[build] jobs = 6` (or a documented host-specific override) so the default parallelism
      cannot spawn ~16 concurrent `rust-lld` at ~4.5 GB each and swap the box. Needs a check that it
      does not throttle the *compile* phase unacceptably — compiles are ~0.5 GB each and happily run
      at full width, so the honest fix may be per-phase rather than a blanket cap, in which case
      record why a blanket cap was chosen anyway. *(2026-09-13)*
      *(2026-09-23) Measured, and `-j` alone does not bound it.* A `cargo build --workspace
      --all-targets -j 6` on this box still had **five concurrent `rust-lld` at 4.3-5.7 GiB RSS**
      (~25 GiB) at the tail of the build, because cargo's `-j` counts *units* and at the tail every
      remaining unit is a link — `-j 6` is a cap of six linkers, not of one. That ran while
      `mummu-serve` held 54 GiB of the 124 GiB box, i.e. inside ~5 GiB of the commit-charge limit.
      The `line-tables-only` change in the item below is the bigger lever on the same number (it is
      DWARF that makes a 5 GiB linker), so re-measure the link peak on top of it before choosing a
      `jobs` value — a cap picked against the old 4.5-5.7 GiB peak will throttle compiles for
      nothing. Whatever is chosen, record it as host-specific: 16 cores and 124 GiB is this box.
      *(2026-09-23, same run, after the `line-tables-only` change) **Decided: NO blanket cap, and
      here is the evidence.** Re-measured on top of it, sampling `rust-lld` once a second through a
      full `--all-targets` relink: **max 5 concurrent, 11.8 GiB combined, 4.19 GiB the largest single
      linker** (that one is `mummu-app`, which keeps full DWARF because it is ours). Against the
      2026-09-13 datum of 4.5-5.7 GiB each, and against the ~25 GiB combined measured earlier in this
      same run before the debuginfo change, the link phase now peaks at under half what it did — on a
      124 GiB box. There is nothing left for a `jobs` cap to defend against that the debuginfo change
      has not already defended, and a blanket cap in `.cargo/config.toml` would throttle the compile
      phase of every build, for every consumer and any CI, to buy that nothing. **Guidance instead of
      a pin: pass `-j 6` from the nightly routine's own commands** (it does), which is where the
      host-specific knowledge belongs, and revisit only if a link peak is measured above ~20 GiB.
      **Read this before trusting any concurrency number from this box:** the first measurement this
      run said "19 concurrent linkers under `-j 6`", which would have been a spectacular finding and
      was entirely false — the extra 14 belonged to other routines linking into
      `.claude/worktrees/*/target/agent-N`. `-j` bounds cargo's units and it does so correctly. Any
      `ps`-based count here MUST filter `rust-lld` by the target directory it is writing into, or it
      measures the whole box. Same trap as the `pkill` rule: this machine runs many routines in one
      cgroup.*
- [ ] **Put the build's target directory on NVMe, not the HDD array.** Following from the iowait
      finding above: `/mnt/deepmem` is four spinning disks shared with the household server stack, and
      the link phase starves on it (50+ min/link at 2-3% CPU), while the same build on
      `/var/tmp/mummu-nightly-target` (NVMe) runs CPU-bound. Decide the durable form — a
      `CARGO_TARGET_DIR` in the nightly routine, a `[build] target-dir` in `.cargo/config.toml`, or a
      symlink — and make it clean up after itself so a 33 GB target does not accumulate on the root
      filesystem. Note the tradeoff this trades INTO: a target dir off the worktree is shared state
      again, so if it is made global it re-creates the concurrent-routine collision the per-worktree
      layout was chosen to avoid; per-worktree-under-NVMe keeps both properties. *(2026-09-13)*
      *(2026-09-23) **33 GB was an underestimate by 4x, and that is the finding.** A cold
      `cargo build --workspace --all-targets` on NVMe reached **147 GiB** and took this box's 1.1 TB
      root from 84% to 98% before it was stopped — not 33 GB. The shape: ~70 test and bench binaries
      under `debug/build/<pkg>/<hash>/out/` at **2.0-2.2 GiB each**, which is the whole burn / wgpu /
      tauri graph statically linked into every one of them at `-C debuginfo=2`. Our own five crates
      are a rounding error beside it. So the target dir is not a placement problem first; it is a
      *size* problem, and moving 147 GiB to a faster disk only moves it. Shipped this run:
      `debug = "line-tables-only"` on `[profile.dev.package."*"]` — **147 GiB -> 74 GiB** measured on
      the same build, per binary 2.0-2.2 -> 0.87-1.1 GiB, with file and line still in every panic and
      backtrace (only our own crates keep full DWARF, and they are the ones actually stepped
      through). Release is untouched, so bench/BASELINE.md is unaffected by construction. What is
      still open: 74 GiB per worktree is *still* too much to keep several of on a 160 GB-free root,
      so the durable form is undecided — the honest candidates now are (a) per-worktree on NVMe plus
      a hard rule that the routine removes it with the worktree, (b) `--all-targets` only when a
      run actually needs every test binary, or (c) one shared `build-dir` (nightly cargo's
      `build.build-dir`, which splits intermediates from the final artifacts) so ~70 binaries stop
      being ~70 copies. Measure (c) before choosing it.

### P1 — Backends & device *(ex-laurelane)*
- [x] Backend abstraction generic over `B: Backend`; one binary compiling BOTH `Wgpu` (Vulkan/DX12/Metal,
      no CUDA toolchain) and `NdArray` (CPU). *(2026-07-09) `backend::{Gpu, GpuF16, Cpu}` aliases; no
      feature splits.*
- [x] Runtime `use_gpu()` probe (`wgpu` adapter enumerate; `pollster::block_on` for the async probe),
      cached in a `OnceCell`; pick GPU else CPU. No feature-split builds. *(2026-07-09) `backend::inventory()`
      also records per-adapter/per-API `SHADER_F16` for the P6 planner; on the dev box: 4070 Ti SUPER
      f16=true on Vulkan, false on DX12, + an integrated AMD GPU (a real second adapter for multi-GPU).*
- [x] `fusion` + `autotune` on (`Wgpu` becomes `Fusion<Wgpu>`; needs `recursion_limit = 512`).
      *(2026-07-09) Workspace features + crate-level `recursion_limit`.*
- [x] Evaluate **burn-flex** (Burn 0.21's new pure-Rust CPU backend; `burn-ndarray` is now on a
      deprecation path) as the `Cpu` alias replacement — SIMD + gemm, no_std, and built-in per-tensor/
      per-block quantization (~40 quantized ops) that P9 could ride on. Gate on parity + a CPU decode
      bench — https://github.com/antimora/burn-flex · https://burn.dev/blog/release-0.21.0/
      *(2026-07-10) **Swapped in** (`Cpu = burn_flex::Flex<f32, i32>`, ndarray feature dropped): the
      MiniLM Candle-parity gate passes on Flex (cosine 0.99999994, max |Δcomponent| 1.3e-7 — equivalent
      to ndarray's 1.2e-7) and all 80 unit tests are green, incl. the cache-equivalence proofs that run
      on the CPU backend. A dedicated CPU decode tok/s bench still wants a CPU-tier model (0.5B) — next
      item.*
- [x] CPU decode bench for `bench/BASELINE.md`: pull Qwen2.5-0.5B (catalog entry exists) and record
      decode tok/s on the Flex backend, so CPU-only machines get a budget row and Flex regressions are
      caught like GPU ones. *(2026-07-10) 0.5B fetched through the registry/hub path (988 MB in ~13 s),
      decodes coherently on Flex at **11.7 tok/s** (7950X3D, f32); budget ≥ 6 tok/s gated by
      `mummu-bench/tests/budget_cpu.rs`.*

### P2 — Model zoo (from scratch, generic over `B`) *(ex-laurelane)*
- [x] Shared blocks: RmsNorm, GQA attention, RoPE (manual rotate-half), SwiGLU MLP, tied lm-head,
      depthwise causal conv (for hybrids). *(2026-07-09) `mummu::nn`: cache-aware `GqaAttention`
      (optional per-head q/k RMSNorm covers Qwen2 AND LFM2), `SwiGluMlp`, `ShortConv` (LIV) with rolling
      state, RoPE + causal mask; 18 unit tests incl. the prefill+decode ≡ full-forward equivalence for
      both the KV cache and the conv state. RmsNorm/tied-head come from burn::nn / the model files.*
- [x] **Qwen2 / Qwen2.5** decoder (1.5B / 0.5B tiers). *(2026-07-09) Ported (`models::qwen2`,
      config-driven, checked safetensors load); REAL GPU inference verified — Qwen2.5-1.5B on the 4070 Ti
      SUPER greedy-decoded "2+2 equals 4.", top-5 probe led by id 9707 "Hello"; toy-model cache-equivalence
      unit test.* *(2026-07-10) **Parity gate PASSED** (`tests/parity_qwen2.rs`): top-5 logits match the
      Candle f32 reference exactly by id with max |Δlogit| 2.7e-5 (bound 1e-3), and a 24-token greedy
      sequence matches `ollama qwen2.5:1.5b-instruct-fp16` byte-for-byte on the 4070 Ti SUPER.*
- [x] **LFM2.5-1.2B** hybrid (6 GQA-attention w/ per-head q/k RMSNorm + 10 double-gated short-conv "LIV"
      blocks, SwiGLU, tied head, conv-state cache; ChatML, EOS `<|im_end|>`). *(2026-07-09) Ported
      (`models::lfm2`, hybrid cache, LFM2→shared-block key remap); toy hybrid cache-equivalence test;
      greedy-vs-Ollama parity test written (`tests/parity_lfm2.rs`). REAL GPU inference verified — the
      1.2B greedy-decoded a correct, coherent primes list on the 4070 Ti SUPER. Stays `[ ]` until the
      gate passes: the local `ollama lfm2.5:latest` tag now resolves to the 8.5B **MoE** Q4 w/ thinking
      (verified via `ollama show` 2026-07-09) — not the same weights, so no valid local reference exists;
      see the P7 reference item.* *(2026-07-16) **Parity gate PASSED** (`tests/parity_lfm2.rs`, both
      legs) vs the llama.cpp same-weights reference the P7 item stood up: top-5 first-forward ids match
      exactly in order (max |Δlogprob| 1.49e-2 — the reference's own bf16-activation rounding; our Qwen2
      f32-vs-f32 comparison sits at 2.7e-5) and a 24-token greedy sequence is byte-identical on the
      4070 Ti SUPER.*
- [x] **all-MiniLM** BERT sentence-embedder (6-layer post-LN bidirectional attention + GeLU FFN,
      masked-mean-pool + L2-normalize). *(2026-07-09) Ported (`models::minilm`, ids+mask in → L2-normalized
      embedding out; tokenization stays caller-side); unit tests incl. padding-invisibility; real-weights
      semantic test (`tests/real_minilm.rs`).* *(2026-07-10) **Parity PASSED**: embedding matches the
      Candle f32 reference (`minilm-probe` fixture) at cosine 0.99999994 with max |Δcomponent| 1.2e-7
      (bound 1e-4); semantic sanity re-verified on real weights (paraphrase 0.556 vs cross-topic ≈ 0).*
- [x] **Qwen3.5 small tier** as the next zoo port: released Feb 2026 in 0.8B / 2B / 4B / 9B, with
      2026 GGUF re-releases specifically improving tool-calling (chat-template fixes) — the 4B/9B are
      the function-calling sweet spot BFCL identified (9B 66.1%), and unsloth ships ready GGUFs for the
      P3 import path to chew on; parity reference = Ollama `qwen3.5:9b` (already pulled locally) —
      https://unsloth.ai/docs/models/qwen3.5 · https://huggingface.co/unsloth/Qwen3.5-9B-GGUF
      *(2026-07-12 research)* *(2026-07-16 research)* Two refinements when this is picked up: the
      tool-calling chat-template fix landed across **all** quant uploaders (it improved nested-object
      parsing — re-pull any GGUF cached before it, ours included), and unsloth ships separate
      `-MTP-GGUF` repos for the 4B/9B whose **MTP speculative decoding** claims ~1.5–2× decode; MTP
      needs a draft-token verify loop our `decode` driver does not have, so treat it as a distinct
      P5 item rather than a free win of the port. *(2026-07-17) **Qwen3 dense architecture shipped**
      (`models::qwen3`) — the arch the Qwen3 AND Qwen3.5 dense tiers share, so this is the load-bearing
      half of this item. It reuses the shared `nn` blocks verbatim: the three deltas from Qwen2 (per-head
      q/k RMSNorm over `head_dim`, no q/k/v bias, a **decoupled** `head_dim` where `num_heads·head_dim`
      need not equal `hidden`) were all already covered by `GqaAttention`'s `qk_norm_eps` path + the
      independent `head_dim` in `GqaAttentionConfig` — HF Qwen3 orders qk-norm identically to the LFM2
      path we validated (`q_norm(q_proj(x).view(b,t,nh,hd)).transpose(1,2)`), so ZERO nn changes. Config
      (json + `qwen3.*` GGUF metadata, `key_length`→head_dim), safetensors + GGUF loaders (q_norm/k_norm
      key remaps, tied/untied head), `CausalLm` impl, 10 unit tests (decoupled-head_dim path,
      cache≡full-forward, gguf name map incl. qk-norms). Catalog: `qwen3-0.6b`, `qwen3-4b` (+ Q4_K_M
      GGUF specs). **REAL-GPU verified** on Qwen3-0.6B (28 layers, hidden 1024, 16h/8kv, head_dim 128
      decoupled, tied — `tests/real_qwen3.rs`): loads + greedy-decodes a correct answer from BOTH the
      bf16 safetensors AND the Q4_K_M GGUF alone (tokenizer-from-GGUF byte-identical to `tokenizer.json`
      on the prompt); the GGUF vs bf16 builds agree on the top first-token id (151667) at logit cosine
      0.989. **The arch is now parity-verified** (strict `[x]` leg below — byte-identical greedy vs
      llama.cpp on the same Q4_K_M). Stays `[ ]` only for the specific Qwen3.5-4B/9B **FC** target: a
      catalog run on those larger weights + tool-calling validation (the Hermes template machinery Qwen2.5
      already proved covers Qwen3, so this is a download + FC decode, not new architecture work).*
      *(2026-07-18) **The FC path is now real-GPU-proven on the Qwen3 dense arch** — the "download + FC
      decode" the target needs, demonstrated on the 0.6B tier so the only remaining variable is the larger
      weights. `tests/real_toolcall_qwen3.rs`: the checkpoint's imported `tokenizer_config.json` template is
      detected **Hermes** (`tok_config::tool_call_convention`), that selects `ChatMl::qwen2().render_with_tools`,
      and Qwen3-0.6B greedy-decodes (on the 4070 Ti SUPER) a `<think>…</think>` block followed by a clean
      `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>` which `parse_tool_calls`
      round-trips — end to end from the model's own template metadata. What is left for the item proper is a
      catalog run on the 4B/9B weights (a download + the same decode).*
      Qwen3.6 (35B-A3B) is also out now but is MoE and
      well past the single-card tier this zoo targets —
      https://huggingface.co/unsloth/Qwen3.5-4B-GGUF · https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks
      *(2026-07-30)* **Premise correction — Qwen3.5 is NOT the qwen3 dense arch.** A header probe of
      `unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (HTTP-range fetch, metadata keys read directly)
      shows `general.architecture = "qwen35"` with `qwen35.ssm.{conv_kernel, state_size, group_count,
      time_step_rank, inner_size}`, `qwen35.full_attention_interval`, and `qwen35.rope.dimension_sections`
      — a **hybrid linear-attention/SSM + periodic full-attention architecture** (Qwen3-Next-style), not a
      dense decoder. So "a download + the same decode" does NOT cover Qwen3.5: it needs its own from-scratch
      port (new SSM/gated-delta blocks + the hybrid cache machinery the LFM2 port pioneered, plus the
      `qwen35.*` config/name maps) and a fresh parity gate. Re-scoped: the *FC-tier-at-4B* half of this item
      rides **Qwen3-4B dense** (catalog entry existed; FC decode proven this run — see below), and the
      Qwen3.5 hybrid port is now its own P2 architecture item beside the MoE one.
      *(2026-07-30, same run)* **FC tier at 4B PROVEN — item closed on the dense arch.**
      `tests/real_f16.rs::qwen3_4b_gguf_downloads_and_emits_a_tool_call_in_f16`: the catalog's
      `qwen3-4b-q4km` spec downloaded `Qwen3-4B-Q4_K_M.gguf` (2.50 GB) through the registry's
      resumable/hash-verified fetch, the header asserts arch `qwen3`, the one file loaded on **GpuF16**
      (the only precision a 16 GB card fits — ~8 GB resident), and from a `ChatMl::qwen3()` tools
      prompt it greedy-emitted a `<think>` block + a clean
      `<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>` that
      `parse_tool_calls` round-tripped — on the 4070 Ti SUPER, under heavy VRAM contention (15.7/16 GiB
      in use). The 9B tier stays out of reach on this card (18 GB in f16) until P9 keep-quantized or a
      P6 placement plan makes it fit.
      *(2026-07-22 research)* The mid-2026 function-calling field guides converge on the same picture: for
      ≤ 8 GB cards **Qwen3.5-9B** is the general-purpose FC pick and **Qwen3.5-4B** the CPU-only pick
      (reinforces the 4B/9B target of this item); the Qwen3.6 tier (27B dense / 35B-A3B MoE) ships a new
      `qwen3_coder` tool-call parser in vLLM/SGLang — if its emission format differs from Hermes ChatML,
      a Qwen3.6-class port would need a new `chat` convention entry, so check the template's markers before
      assuming Hermes covers it — https://insiderllm.com/guides/function-calling-local-llms/ ·
      https://www.popularai.org/p/best-cpu-only-local-llm-2026
- [x] **Qwen3 strict parity gate PASSED** — the Qwen3 dense arch is now through the P7 trust gate.
      `tests/parity_gguf.rs` gained a `qwen3` leg on the `llama_ref` harness: `llama-server` (Ollama's
      bundled binary) runs the SAME local Qwen3-0.6B Q4_K_M our loader loads, RAW `/completion` with
      token-id prompts + `n_probs`. On the 4070 Ti SUPER: top-5 first-forward ids match **exactly in
      order** (all 5: 151667, 151644, 151645, 99966, 131545) and the 24-token greedy sequence is
      **byte-identical** to llama.cpp — reproducing the `<think>…` reasoning tokens verbatim (both sides
      get the identical prompt-id array and greedy-decode, so thinking mode is irrelevant to parity; no
      template stack on either side per the LFM2 caveat). max |Δlogprob| **4.02e-1**, inside the shared
      7.5e-1 tolerance (a touch above Qwen2's 2.66e-1 / LFM2's 2.60e-1 — the reference's Q8_K
      activation-quant noise is proportionally larger for the narrow 0.6B). Run with
      `MUMMU_QWEN3_GGUF_PATH` + `MUMMU_LLAMA_SERVER`. *(2026-07-17)*
- [x] **LFM2.5-230M** as the CPU-tier hybrid zoo entry: shipped June 2026 with llama.cpp / GGUF support
      from day one — same `lfm2` architecture our loader + parity harness already cover, so this is a
      registry manifest entry + a run of the P3 quantized-reference leg (and a candidate to replace or
      join Qwen2.5-0.5B in the CPU decode budget row) —
      https://www.marktechpost.com/2026/06/27/liquid-ai-ships-lfm2-5-230m-with-llama-cpp-mlx-vllm-sglang-and-onnx-support-for-on-device-inference/
      *(2026-07-16 research)* *(2026-07-16, same run) Catalog entry + end-to-end proof landed
      (`real_hub.rs::hub_fetches_and_runs_lfm2_230m_on_cpu`): fetched through the registry (467 MB),
      checked-loads, greedy-decodes "2 + 2 equals 4." on the CPU backend. Its `config.json` uses the
      newer nested `rope_parameters` convention — `Lfm2Config` now reads both spellings (non-`default`
      rope types fail loudly; the 1.2B parity gate re-passed bit-identically after the change, max
      |Δlogprob| 1.4879674843625068e-2 unchanged).* *(2026-07-16, later run) **Parity gate PASSED**,
      both legs — the tier is now trusted. LiquidAI publishes `LFM2.5-230M-BF16.gguf`
      (`LiquidAI/LFM2.5-230M-GGUF`, 462 MB), the same-weights artifact the leg needed; `parity_lfm2.rs`
      is now written once and **parameterized by tier** (a `Tier` = tag + weights-dir env + BF16-GGUF
      env), so the 1.2B and 230M share both legs — the same hybrid loader covers both, which is the
      point of the architecture being config-driven. On the 4070 Ti SUPER: top-5 ids match the
      llama.cpp reference **exactly in order** and the 24-token greedy sequence is byte-identical, at
      max |Δlogprob| **3.244355439983515e-2**. That is ~2x the 1.2B's 1.49e-2 — expected, since a
      narrower model (1024 vs 2048 hidden) accumulates over fewer terms per dot product and so hides
      less of the reference's own per-dot bf16 activation rounding; it sits inside the existing 5e-2
      tolerance with ~1.5x headroom (tolerance unchanged, and the strict-order id match remains the
      real assert). Run legs with `MUMMU_LFM2_230M_DIR` + `MUMMU_LFM2_230M_BF16_GGUF`.*
- [x] **First MoE architecture** *(colibri parity)* — the zoo is dense-only and has so far deferred MoE
      ("Qwen3.6 35B-A3B … well past the single-card tier"), but colibri demonstrates the counter-thesis
      on our exact hardware class: frontier MoE (GLM-5.2 744B-A40B, Kimi K3 2.8T-A104B) on consumer
      boxes, because only the ~40B *active* params compute per token — dense parts (~10 GB at int4) stay
      resident and the 19k routed experts stream from NVMe on demand. The entry ticket for Mummu is a
      *small* MoE as a from-scratch Burn port — **OLMoE-7B-A1B** (colibri's own dev-tier model) or
      **Qwen3-30B-A3B** — new blocks: top-k router/gating + per-layer expert FFN banks, the GGUF
      `*.ffn_{gate,down,up}_exps` fused 3-D expert tensors in the name map, and the P7 parity gate vs
      llama.cpp like every port. This is the architecture prerequisite for the P6 expert-streaming item;
      resident-everything (no streaming) is a valid first cut for the small tier. *(2026-07-30 research)* —
      https://github.com/JustVugg/colibri
      *(2026-07-30, same run)* Port groundwork made concrete: **OLMoE-1B-7B** (64 experts, top-8 routing,
      1B active / 7B total) is the right first target — allenai publishes an official
      **`OLMoE-1B-7B-0125-Instruct-GGUF`** (Q2_K 2.6 GB … Q4_K_M **4.21 GB** … F16 13.8 GB, chat template
      in-metadata), llama.cpp runs it (arch `olmoe` — the parity reference leg is free), and the expert
      tensors follow the standard fused-3-D naming (`blk.N.ffn_{gate,down,up}_exps.weight`) our GGUF
      reader already parses structurally. Fit math for the first resident-everything cut: f32 dequant is
      28 GB — CPU-only (fits 128 GB RAM, slow) or **GpuF16 at ~14 GB** (marginal on the 16 GB card with
      ambient; the keep-quantized P9 leg or expert-CPU-offload makes it comfortable — expert tensors are
      the textbook offload candidates since only 8/64 fire per token) —
      https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF ·
      https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
      *(2026-08-03) **SHIPPED and parity-verified on the first run — the zoo is no longer dense-only.**
      New shared block `nn::SparseMoe`: a softmax top-k router (f32 island, HF `OlmoeSparseMoeBlock`
      math) over a **fused 3-D expert bank** `[experts, out, in]` — the exact row-major twin of ggml's
      `ffn_{gate,up,down}_exps`, so the 64 experts load as three tensors per layer rather than 192.
      Compute is **dense-mask**: every expert processes every token and the router's weight row (exactly
      zero off the top-k) scales the rest away — numerically identical to the sparse formulation, and it
      keeps the whole forward on-device with no data-dependent gather (see the measured follow-up below).
      `GqaAttention` gained OLMoE's q/k-norm placement — RMSNorm over the **whole projection** before the
      head split — inferred from the loaded gamma's width (`head_dim` = per-head, `n·head_dim` =
      projection), so the module shape is unchanged and every existing checkpoint loads identically.
      `models::olmoe` is config-driven off `olmoe.*` GGUF metadata (expert counts, either
      `feed_forward_length` spelling, `expert_weights_norm`), GGUF-only by design (HF ships the experts
      **unfused** as `mlp.experts.{i}.*` — a 64-way concat-on-import is the split item below); the
      tokenizer registry gained the `olmo` pre (stock GPT-2 regex + NFC). **Parity gate PASSED**
      (`parity_gguf.rs`, new `olmoe` leg — the harness is now generic over the backend): llama.cpp on the
      SAME allenai Q4_K_M file, top-5 first-forward ids match **exactly in order**
      (1992, 17833, 11202, 4943, 1394), the 24-token greedy sequence is **byte-identical**, max
      |Δlogprob| **3.687691131310693e-1** (inside the shared 7.5e-1 tolerance, right beside Qwen3's
      4.02e-1). Real-model proof (`real_olmoe.rs`): the registry spec fetched the 4.21 GB GGUF, the ONE
      file loaded 16 layers × 64 experts in 92 s and greedy-decoded "2 + 2 equals 4." at **1.15 s/token**
      on the CPU backend (~28 GB f32 resident — a 16 GB card is out of reach until the P9 keep-quantized
      leg), sanity spread 36.9; its GGUF-built tokenizer is **byte-identical** to the checkpoint's
      `tokenizer.json` across an 8-prompt battery. 202 unit tests; every prior gate re-passed unchanged
      after the attention refactor (Qwen3 GGUF parity bit-identical at 4.015608155114805e-1, Qwen2 both
      legs, template gate 10/10, budgets 104.4 ms / 13.2 tok/s GPU + 15.3 tok/s CPU). Run the legs with
      `MUMMU_OLMOE_GGUF_PATH` / `MUMMU_HUB_DEST` / `MUMMU_OLMOE_TOK_JSON`.*
- [ ] **MoE decode: make routed-expert compute actually pay** — the dense-mask forward computes all 64
      experts per token when only 8 are routed, so decode touches ~7B params instead of ~1B (baseline:
      **0.76 s/token** warm, `mummu-bench/tests/budget_moe.rs` — the number to beat). The obvious fix was
      tried and **measured a regression, so it was reverted, not shipped**: gathering the k routed
      expert slices with a device-side `select` off the router's own index tensor (no host sync, exact
      same math to summation-order rounding — a unit test confirmed the two paths agree to 1e-6) made real
      OLMoE decode **1.58 s/token vs the dense path's 1.15 s** end to end on burn-flex. The gather copies ~200 MB of
      expert weights per layer per token, and that copy costs more than the dense matmul it removes —
      i.e. `select` materializes where the dense path streams. Routes worth trying next, each gated on
      `bench/BASELINE.md` like this one was: (a) a fused dequant/gather matmul kernel that never
      materializes the gathered bank (the P9 keep-quantized kernel work is the natural host); (b) measure
      on the **GPU** backend, where the copy is far cheaper relative to compute — blocked until a MoE fits
      VRAM (P9 keep-quantized, or expert offload); (c) llama.cpp's own answer, `--n-cpu-moe`-style
      placement, which sidesteps the gather entirely by moving whole expert banks rather than slicing
      them. *(2026-08-03, measured this run.)*
      *(2026-08-20 research)* Two findings that sharpen the three routes above. (1) **Route (c) now has
      a measured implementation to copy rather than a slogan**: llama.cpp PR #25294 streams routed
      experts from disk behind a bounded per-layer device-side cache of expert *slabs* — top-k ids are
      remapped to cache slots on the CPU, a miss demand-loads asynchronously through an io thread pool,
      eviction is **decaying route hotness with an LRU tiebreak**, and reads use `O_DIRECT` so the page
      cache cannot thrash against a model far larger than RAM. Reported on GB10 for a ~254 GB model at a
      90-slot cache: **5.3x prefill / 2.4x decode vs `mmap`+`--n-cpu-moe`, at a 79 % cache hit rate**.
      That hit rate is the number that matters to us — it says a *small* resident expert set covers most
      tokens, which is exactly the premise the gather route needs to become cheap. It also ships
      **wave-partitioned prefill** (when a batch needs more experts than slots, run experts in waves of
      `(n_slots - n_expert_used)/2` and sum the masked outputs) — the trick that keeps a bounded cache
      from capping prompt length. (2) **Our gather regression is a batch-size regime, not a dead end**:
      llama.cpp only switches to the copy-experts-to-GPU path above a batch threshold, and ik_llama.cpp
      sets that threshold at `32 * total_experts / active_experts` — **256 tokens for OLMoE's 64/8**.
      Batch-1 decode is the worst possible point for a materializing gather, and prefill is the regime
      where it should win; the 2026-08-03 A/B measured only decode, so re-run it at prefill batch sizes
      before treating the gather as refuted. Both are gated on `bench/BASELINE.md` like the rest —
      https://github.com/ggml-org/llama.cpp/pull/25294 ·
      https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide
      *(2026-08-20, second run)* A fourth route, and the one that answers our specific regression:
      llama.cpp discussion #24528 proposes a **VRAM cache of hot experts with hybrid hit/miss
      execution** — the `MUL_MAT_ID` stays on the CPU, but thread 0 dispatches ONE batched matvec
      over the cached (hit) expert rows to the GPU while the remaining threads compute the miss rows
      exactly as they do today. The property that matters is that **a miss costs nothing extra**:
      performance degrades gracefully to the vanilla dense-CPU path instead of paying a gather that
      may not pay for itself, which is precisely how our 2026-08-03 A/B lost (1.58 s vs 1.15 s — the
      gather was unconditional). Eviction is LRU with an admission threshold, plus a "soft mode" that
      trades ~5-7 % of prefill to avoid evicting during decode; the cache **engages on decode only**.
      Reported: +25 % on GLM-5.1 754B, +7 % on Qwen3.5 397B, +28-46 % decode on 2x RTX 3090 — but a
      GTX 1080 Ti **regressed**, i.e. the win is a function of how much faster the GPU is than the CPU
      at the cached slice, which is exactly the hardware-dependence our own measurement found.
      Status: RFC, CUDA-only, unmerged. For us the shape translates directly — a bounded per-layer
      VRAM slab cache on the `Gpu` backend with the CPU dense path as the miss fallback — and it is
      the first route that does NOT require the whole MoE to fit VRAM first, so it unblocks route (b)
      without waiting on P9. Gate it on `bench/BASELINE.md` and the OLMoE 0.76 s/token warm number.
      — https://github.com/ggml-org/llama.cpp/discussions/24528 ·
      https://github.com/ggml-org/llama.cpp/issues/20757
- [x] **OLMoE from HF safetensors** — the port loads GGUF only because HF stores each expert separately
      (`model.layers.N.mlp.experts.{0..63}.{gate,up,down}_proj.weight`) while `MoeExperts` holds one fused
      `[experts, out, in]` tensor per projection. Needs a concat-on-import step (64 slices → one tensor,
      in expert order) in the safetensors path — mechanical, but it wants its own fixture (the bf16
      checkpoint is ~14 GB) and a byte-equality check against the GGUF-loaded weights. *(2026-08-03, split
      from the MoE item.)*
      *(2026-08-20) Shipped.* `crates/mummu/src/safetensors.rs` is a sharded-safetensors reader plus an
      **N:1 fusing rewriter** — the two things `burn-store` cannot do for us (it finds only a single
      `model.safetensors`, and its remapping is 1:1). It plans the whole output before reading one payload
      byte, so a group that is not exactly `count` members `0..count` is a loud `BadGroup` rather than a
      short bank that loads clean and computes wrong; members are ordered **numerically, not
      lexicographically** (`experts.10` sorts before `experts.2` as text — the trap this whole item exists
      to avoid). `olmoe::load_from_dir` maps `model.layers.N.mlp.experts.{0..63}.{gate,up,down}_proj.weight`
      onto the same fused `[experts, out, in]` banks the GGUF path lands on, then rides the ordinary
      `SafetensorsStore` + adapter-chain + `load_checked` pipeline.
      **REAL-WEIGHTS proof** (`tests/real_olmoe_safetensors.rs`, the 3-shard 13.84 GB bf16 checkpoint):
      the fuse builds `[64, 1024, 2048]` banks over 16 layers, checked-loads in **136.1 s** on the CPU
      backend, and emits a live distribution (sanity top 194, spread 20.6) that greedy-decodes 8 tokens.
      The check a mis-ordering could not survive: layer 5 / expert 37's `gate_proj`, read independently out
      of the raw shard bytes, is **bit-identical to slot 37 of the fused bank — 0 mismatches over 2 097 152
      values** (bf16 -> f32 is an exact 16-bit widening, so this is bit-equality, not a tolerance). Note the
      decode leg uses an arbitrary token probe, not a prompt, so it is a liveness check; the *weight*
      correctness evidence is the bit-exact one. 16 `safetensors` unit tests, incl. one pinning the
      safetensors fuse targets to the SAME module names the GGUF path renames to — both import paths must
      land on the same params or one of them is loading a different model.
      Two things the gate caught that the code did not survive first contact with:
      (a) `checkpoint_shards` planned straight off the index without checking the shards were **on disk**,
      so an interrupted download reported as a complete checkpoint, skipped the resume, and died later with
      a bare `os error 2` from inside the load — it now fails at planning time naming the missing shard, and
      says so explicitly when a `.part` sibling shows the download was interrupted;
      (b) the fuse materialized the payload in RAM **twice** (a `data` buffer, then a `blob` copy), and the
      second 13.8 GB allocation genuinely failed on this 128 GB box —
      `memory allocation of 13838346237 bytes failed`. `fuse_checkpoint_to_file` now streams header +
      payload straight to a temp file through one reusable per-part buffer (~4 MiB, one expert projection),
      so peak drops from ~42 GB (13.8 blob + ~28 model) to the model alone; a `FusedTemp` guard deletes the
      scratch file on every exit path, verified empty after the run. A unit test pins the two fuse paths as
      **byte-identical**, so the big-model path and the small-model path stay one importer.
- [x] **Give the GGUF dequant path the same streaming sink the safetensors fuse just got** — found while
      fixing the OLMoE safetensors OOM (2026-08-20). `gguf::dequant_to_safetensors` has the identical
      double-buffer: it fills a `data` Vec of `total_f32_bytes`, then copies it into a second `blob` Vec of
      `8 + header + data`, so peak is **2x the dequantized f32 payload** before the model is even built.
      For OLMoE-1B-7B that is ~28 GB f32 → ~56 GB peak, which is most of why that model reads as
      "CPU-only, and only on a big box". `safetensors::fuse_into` is the template: plan, then stream header
      + payload into an `impl Write` through one bounded per-tensor buffer, with a `*_to_file` variant for
      `SafetensorsStore::from_file`. Prove it the same way — a unit test pinning the in-memory and
      to-file outputs as byte-identical, then re-run the `real_gguf` + `parity_gguf` legs unchanged.
      *(2026-08-20, second run) Shipped.* `dequant_to_safetensors` is now a thin wrapper over a shared
      `dequant_into<W: Write>`, joined by `dequant_to_safetensors_file`. The double-buffer is gone from
      BOTH forms: the in-memory one writes header-then-payload into a single `Vec` (peak 1x the payload,
      down from 2x), and the file one holds nothing but the current tensor's f32 values plus a fixed
      1 MiB staging buffer. What made streaming possible also made the path stricter — a new
      `plan_dequant` decides every name, shape and offset **before the first payload byte is read**, so
      an unmapped name, a reshape that changes the element count, or a rename collision now fails in
      milliseconds instead of after N tensors have been dequantized (a unit test proves this by
      pointing a tensor's payload past the end of the file and checking the MAP error still surfaces).
      `olmoe::load_from_gguf` takes the file variant, reusing the same `FusedTemp` guard the HF path
      uses, so the scratch file is deleted on every exit path.
      **REAL-WEIGHTS proof**, the OLMoE-1B-7B Q4_K_M leg against llama.cpp on the identical file:
      top-5 ids exact in order, the 24-token greedy sequence **byte-identical**, max |Δlogprob|
      3.687691131310693e-1 (tolerance 7.5e-1), 130.5 s. Measured peak while it ran: **26.5 GB private
      commit** — the model alone — against a 51.7 GB working set, i.e. ~25 GB of the load is now
      file-backed mmap rather than charged to commit, which is the binding limit on this box. The old
      shape was ~28 GB blob + ~28 GB model ≈ 56 GB of commit. Nothing else moved: qwen2 GGUF parity
      2.6614442413586614e-1 and qwen3 **4.015608155114805e-1, bit-identical to the recorded value**,
      both greedy sequences byte-identical; the four `real_qwen2_gguf_*` legs pass (44.1 s). 234 unit
      tests (+2). The stale "~60 GB free RAM" gates on the three OLMoE test legs are corrected to
      ~30 GB free commit + ~28 GB of scratch disk.
- [x] **`gguf.rs` still has `.expect()` on production paths** — `dequant_to_safetensors` and the metadata
      readers carry `usize::try_from(..).expect("bounded above")` (4 sites), the same pattern removed from
      `safetensors.rs` on 2026-08-20 in favour of a fallible `to_usize` that returns `OverBound`. Mechanical,
      and it keeps the no-panic-on-production-paths rule true across the whole import suite rather than in
      the newest module only.
      *(2026-08-20, second run) Done — eight sites, not four.* `gguf::to_usize` mirrors
      `safetensors::to_usize` exactly. The four header readers (`Reader::{string,value,read_file,
      tensor_table}`) go through it — `tensor_table` now converts its count once instead of twice —
      and so does `dequant_to_safetensors`' payload capacity. Three more were hiding outside the
      `try_from` pattern: the tensor-name JSON encode (now reports through `BadTensor`, so it names
      the offending index), and `dequantize`'s two block-geometry casts plus its F32 4-byte block
      cast, all mapped into the `String` error that function already returns. No behaviour change by
      construction — every replaced site was unreachable on a 64-bit target — proven by the four
      `real_qwen2_gguf_*` legs on the Q4_K_M checkpoint (header parse, dequant-vs-true-weights,
      tokenizer byte identity, GPU load + decode).
- [x] **Decide the dequant sink per model, not per code path** — `olmoe::load_from_gguf` takes the new
      streaming `dequant_to_safetensors_file`; qwen2 / qwen3 / lfm2 still take the in-memory
      `dequant_to_safetensors` (which is now 1x the payload rather than 2x, so they already got half the
      win for free). That split is a guess, not a measurement: the file variant trades a spike in commit
      for an f32 write plus mmap-back, which should LOSE on a 1-2 GB model and win on anything that is a
      meaningful fraction of RAM. Measure GGUF load wall-clock both ways on Qwen2.5-1.5B (~2.2 GB f32)
      and Qwen3-0.6B, then either pick per-model or — better — pick automatically from
      `total_f32_bytes` against the device inventory's free-RAM figure (P6 already probes it), so a
      consumer never has to know. *(2026-08-20, discovered shipping the streaming sink.)*
      *(2026-08-21) Measured, and the guess was wrong.* A/B on Qwen2.5-1.5B Q4_K_M (~6 GB of f32),
      the same `real_qwen2_gguf_loads_and_decodes_on_gpu` load each way: **in-memory 33.90 / 35.93 /
      42.15 s vs scratch file 36.58 / 37.14 s** — the scratch numbers sit *inside* the in-memory run's
      own spread, so at any payload of real size the disk round-trip is free and the doubled peak was
      being paid for nothing. (n=2 on the scratch side: a concurrent routine held the shared cargo
      target's lock and the third run never started.) `burn-store` is why it is free —
      `SafetensorsStore::from_file` **mmaps** and materializes tensors lazily
      (`safetensors_to_snapshots_lazy_file`), so the read-back is page faults during a load that was
      already reading, not a second pass. So the choice is automatic, not per model:
      `import::DequantSink` is `Memory` / `Scratch` / `Auto`, `Auto` keeps a payload in RAM only up to
      `MAX_IN_MEMORY_DEQUANT_BYTES` (512 MiB — a ~1 GiB peak, free anywhere) and streams everything
      else, and all four ports pass `Auto` so no consumer sees the knob. Proof the new default changed
      nothing: qwen2 and qwen3 now take the scratch path they did not take before and their parity
      numbers are **bit-identical** to the recorded ones (2.6614442413586614e-1 / 4.015608155114805e-1),
      greedy sequences byte-identical, no scratch files left behind. Note the RAM-aware variant this
      item floated (compare against the device inventory's free-RAM figure) is deliberately NOT built:
      once streaming is free, a size threshold answers the question and a planner dependency would be
      complexity bought for nothing.
- [x] **`FusedTemp` is import-suite machinery living in one model file** — `models/olmoe.rs` owns the
      scratch-file guard (create beside the weights, unique per process + counter, `Drop`-delete on
      every exit path), and it now serves BOTH import paths. Any other model large enough to want a
      streaming sink has to reach into `olmoe` or copy it. Promote it to `import.rs` when a second
      model needs it — not before, since a one-caller abstraction moved early is just churn.
      *(2026-08-20.)* *(2026-08-21) The second caller arrived the same night* — `import::gguf_store`
      needs the guard for every port, not just OLMoE's — so it is now `import::ScratchFile`, with a
      unit test pinning the two properties that matter (two live guards never name the same file;
      `Drop` deletes on every exit path).
- [ ] **The f32 scratch file is a symptom, not the design** — both streaming sinks exist because
      `SafetensorsStore` is the only checked-load pipeline we have, so every import must first become
      f32 safetensors on disk. A GGUF **keep-quantized** load (P9) would skip the temp file entirely:
      no ~28 GB write, no 4x dtype widening, and the 1B-7B would stop being CPU-only. Worth stating
      here so the scratch-file machinery is understood as a bridge with a known end, not a fixture.
      *(2026-08-20.)*
- [ ] **Qwen3.5 hybrid (`qwen35`) architecture port** — split from the Qwen3.5-tier item when the
      2026-07-30 header probe showed Qwen3.5-4B/9B are a hybrid **linear-attention/SSM + periodic
      full-attention** arch (`qwen35.ssm.*` metadata: conv_kernel/state_size/group_count/time_step_rank/
      inner_size; `full_attention_interval`; `rope.dimension_sections` partial-rotary), not qwen3 dense.
      A port needs: the SSM/gated-delta block (recurrent state cache — the LFM2 conv-state machinery
      generalizes), the interval-scheduled full-attention layers, `qwen35.*` config + GGUF name maps, and
      the P7 parity gate vs llama.cpp (which runs it — the GGUFs ship working). Worth it when picked up:
      the 4B/9B are 2026's local-FC sweet spot (BFCL 9B 66.1%) and the 4B ships an `mmproj` vision
      projector (P11 candidate). *(2026-07-30 research)* —
      https://huggingface.co/unsloth/Qwen3.5-4B-GGUF
      *(2026-08-20 research)* The mechanism has a name and a ratio, which makes the port scopeable:
      the linear-attention half is **Gated DeltaNet**, interleaved with periodic full-attention at
      roughly **75 % linear / 25 % full** — so `full_attention_interval` is expected to read 4, and the
      recurrent-state cache (the LFM2 conv-state machinery generalizes) carries three quarters of the
      layers. Two adjacent facts: the family ships **MTP** variants as their own GGUF repos
      (`unsloth/Qwen3.5-{2B,9B,35B-A3B}-MTP-GGUF`), which is the concrete draft-model artifact the P5
      speculative-decoding item needs rather than a hypothetical; and llama.cpp renamed the flag
      `--spec-type mtp` to `--spec-type draft-mtp` (2026-05-13), worth knowing before wiring a
      reference leg against it. —
      https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF · https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/
      *(2026-08-21 ground truth)* Read straight from a real header (`gguf-info`, new `examples/`
      tool, on `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_S` — arch string is literally **`qwen35`** even for
      the 3.8 generation): `full_attention_interval = 4` **confirmed**; the linear-attention side is
      keyed as `ssm.*` (conv_kernel 4, inner_size 6144, state_size 128, group_count 16,
      time_step_rank 48); `nextn_predict_layers = 1` rides IN the main GGUF as an unused 66th block
      (`blk.65` `nextn.*` tensors — llama.cpp logs them "unused", so a port can skip them);
      `rope.dimension_sections = [11, 11, 10, 0]` (MRoPE — the family is multimodal, mmproj sidecar);
      head_count 24 / kv 4, key/value_length 256, embedding 5120, ffn 17408, 65 blocks, vocab
      248320, ctx 262144. Fit reality for the 27B: mummu's dequant-to-f32 path would need ~109 GB —
      the P9 keep-quantized item is a hard prerequisite, not an optimization, for this tier.
      Its UD quant mixes seven formats: Q4_K/Q5_K/Q6_K/Q8_0/Q3_K (have), **IQ4_XS** (shipped
      2026-08-21, 172 of 866 tensors), and small counts of IQ4_NL/IQ3_S/IQ3_XXS/IQ2_XS/IQ2_S
      (29 tensors, still missing — the IQ codebook-grid family).
      *(2026-08-21, later the same day)* **The full IQ family shipped** (IQ4_NL + the
      codebook-grid four, tables regex-extracted verbatim from `ggml-common.h` into
      `gguf_iq_grids.rs`, per-format hand-computed block tests) — `gguf-verify` (new example)
      streams **all 866 tensors of the 27B UD file to finite, plausible f32**. And the
      **`models::qwen35` port landed**: Gated DeltaNet (sequential recurrence, rolling conv
      state) + gated attention with partial RoPE every `full_attention_interval`-th layer,
      GGUF-only import (NextN/MTP tensors explicitly skipped via the new `GgufMap::Skip`),
      catalog entries `qwen3.5-2b` (BF16, the parity build), `qwen3.5-2b-q8`, and
      `qwen3.8-27b-ud-q4ks` (loud-size-error until P9). Toy cache-equivalence tests green;
      the llama.cpp parity gate is `tests/parity_qwen35.rs` (`MUMMU_QWEN35_GGUF` +
      `MUMMU_LLAMA_SERVER`; the local Ollama 0.32.15's bundled llama-server speaks qwen35).
      *(2026-09-22)* **Ternary-Bonsai 2 27B (Prism ML) serves through this port.** The checkpoint is
      Qwen3.8-27B with end-to-end ternary g128 weights — every value one f16 scale per 128 times
      −1/0/+1 — shipped as `PQ2_0` (Prism-private ggml id 142, 2-bit slots, 7.21 GB) or `PTQ1_0`
      (id 143, five base-3 trits per byte, 5.95 GB), and stored in a **blockwise Hadamard basis**: each
      linear's input axis was rotated offline by `R = H·S` (a fixed ±1 sign per position, then the
      normalized 1024-block Sylvester Walsh–Hadamard), so the runtime must feed every folded weight
      `R x` and un-rotate the token table's rows after the gather. Stock llama.cpp loads the
      `Q2_0` variant of these files and produces garbage for exactly that reason. Shipped: (1)
      `gguf.rs` decodes `Q1_0`/`Q2_0` (upstream 41/42), `PQ2_0`/`PTQ1_0` — the PTQ1_0 decoder is pinned
      by a verbatim port of the fork's reference encoder round-tripping every trit position — plus a
      tensor-table **overlap check** (Prism's legacy `*-Q2_0.gguf` stores group-128 blocks under the
      group-64 id; the fork refuses it and now so do we, instead of reading a neighbour's bytes as
      weights); (2) `nn::hadamard` parses and validates the `prism.hadamard.*` v1 contract (block,
      transform, axis, explicit/identity sign mode, sign vectors cut by width, weight names, inverse
      tables, `gdn_v_grouped`) — anything else is a load error naming the field — and holds the
      per-device constants (one 4 MiB block matrix per device, sign vectors on first use); (3)
      `Qwen35Config.hadamard` resolves the contract onto this forward per projection (q/k/v/o,
      qkv/z/out, gate/up/down, head, table), and every path applies it: the tensor blocks, the fused
      host DeltaNet decode step (host FWHT, O(n log n)), the lookahead scratch forward, the head, and
      `embed()`; the DeltaNet out-projection's input is permuted from this port's tiled value-head
      order to HF's grouped order first, the order the fold was computed in (the fork's
      `perm_hd/nk/rep`); the partitioned-FFN and expert-pool paths refuse a folded checkpoint (the
      down-projection transform spans the whole intermediate axis). Pinned by
      `hadamard_folded_weights_reproduce_the_unfolded_logits`: a toy model, its weights folded the way
      Prism's converter folds them (`w'_o = R·P·w_o`, table rows `R·e_v`), declared and compared —
      prefill and fused decode steps match the unfolded model to 1e-4 relative, and the folded weights
      run WITHOUT the contract are wrong by construction. (4) The pack import stores, for a
      ternary-family source, only the integer levels for the projections and the narrowest float
      level for the table; f16/f32 copies of a 2-bit 27B would have been 160 GB written and re-read
      for nothing. **Neither integer level is exact, and that was the first false belief of this
      work**: a pack stores linears transposed with 32-wide scale blocks along the OUTPUT axis, so
      one block mixes rows with different ternary scales — measured on the real `blk.0.attn_qkv`:
      Q4 5.0% mean / 33% max per-value error (95% of values wrong), Q8 0.27% mean / 1.9% max; along
      the input axis both would be exact (max abs error 2e-9). (5) A folded pack is never
      FFN-partitioned: the partition permutes gate/up columns and down rows in place, and the
      down-projection's blockwise input transform runs over the original neuron order — found the
      hard way (layer-0 DeltaNet output matched the reference to three digits, the FFN did not,
      the answer was `::::::`). `partition_pack` refuses, `ensure_partition` and `pack-import`
      skip, and the loader refuses the partitioned/pool paths anyway. Catalog entry
      `ternary-bonsai-2-27b-pq2_0`. **Parity, measured 2026-09-22 on the real 27B** (`examples/bonsai-probe`
      on the CPU against the fork's `llama-eval-callback` dump, same 14 prompt ids, greedy/first token):
      at the pack's Q8 level the embedding row after the inverse, every layer-0 DeltaNet stage
      (qkv, z, gated→permute→signs→H, out-projection) and the layer-0 FFN agree to three digits, the
      residual sums after layers 0/3/63 are within 0.05% / 0.04% / 0.3% (166.83 vs 166.76, 374.56 vs
      374.41, 5609.6 vs 5628.2), and the first-token top-5 is the same set in the same order with
      logprobs within 0.05 (`<think>` −0.0001, `\n` −9.94 vs −9.99, `<|im_end|>` −10.00, `2` −13.33,
      `<|im_start|>` −14.41 vs −14.45). At Q4 (5% weight error, see above) the order still holds with
      logprobs within 0.3 and the final residual sum within 1.8%. The GGUF's own template renders a
      "Reasoning effort is set to xhigh…" system turn plus a `<think>\n` prefix that mummu's ChatML
      renderer does not, and mummu tokenizes the trailing "assistant\n" as two ids (74455, 198) where
      llama.cpp emits one — neither changes the answer, both matter when comparing. Reference for
      parity: the Prism llama.cpp fork
      (`PrismML-Eng/llama.cpp` branch `prism`, commit bdc23b5), CPU build — note `GGML_CPU_REPACK`
      must be OFF on this host (the repacked PQ2_0 path segfaults at load on the 7950X3D, NULL call in
      `libggml-cpu`); the plain vec_dot build loads and decodes at ~370 ms/token on 8 threads.
      **Left open, in order of value:** (a) ~~native ternary rung~~ **LANDED 2026-10-10** (branch
      `claude/native-ternary-rung`): `pack::Precision::Q2` stores a ternary source's own values —
      burn `Q2S` with `[128, 1]` blocks (scales along the INPUT axis, the source's groups), written
      only when `ternary_codes` reproduces every weight bit for bit (all 401 Bonsai projections do);
      its index lives in a `q2.json` sidecar so pre-Q2 binaries still open the pack, and
      `add_ternary_level` upgrades an existing pack in place (7.2 GB appended, no 44 GB re-import —
      `ensure_pack` does it once). `nn::packed_gemv` reads the layout directly (split-K over the
      grid + offset-binary decode: **2.2x Q4's per-GEMV time** in a dependent FFN chain on CUDA,
      exact to ~3e-6), and prefill dequantizes with its own kernel in ≤64 MB column slabs — burn's
      `dequantize` is WRONG for `[128, 1]` blocks on CUDA (83% error), so the ternary route never
      falls back to it. `joint::Part::exact` makes Q2 a zero-error level exempt from the Q4 floor.
      Measured on the real 27B through `mummu-serve` (CUDA, production paused for the test): all 64
      layers + head fit the card at **6.8 GiB**; greedy output **byte-identical** to production's Q4;
      warm decode **4.07 tok/s at 47-51/64 layers vs production's 1.32** (64/64 measured 2.46 under
      `MUMMU_POOL_TRACE`, not comparable); a 1505-token tool prompt prefilled in ~30 s on 64/64
      (63 s at 49/64, 81-311 s for 1040-2304 tokens in production). **Still open — the prefill
      working set, not the rung:** with every layer on the card a 1505-token prompt peaks at 11.4 GiB
      of pool (in use 7.6 -> 9.9 during the first 1024-token span) beside 3.7-3.8 GiB of desktop, so it
      passes or OOMs on a few hundred MB; a ~4k-token prompt OOMs mid-prefill even at 48/64 (prefill
      attention materializes `[24, chunk, ctx]` f32 scores three times, in 1 GiB pool pages). The
      planner's OOM back-off (working-set estimate doubles, the next load places fewer layers) recovers,
      at the cost of the failed request. Next: memory-bounded prefill attention (key-chunked or
      flash-style) and a `transient_bytes` model calibrated on these traces; a packed-ternary prefill
      GEMM would drop the slabs. (b) `PTQ1_0` in the catalog is one entry (the decoder is in); (c)
      Ternary-Bonsai-8B (`prism-ml/Ternary-Bonsai-8B-gguf`, plain Qwen3 + PQ2_0, no Hadamard) is
      blocked only by YaRN rope scaling (factor 4, original 16384), which `attn_config` still refuses;
      (d) the host-side transform on flex layers goes through the 1024×1024 matmul like every device —
      an FWHT op would cut it to O(n log n) (~30 blocks per DeltaNet layer per token); (e) the
      vision `mmproj-Q8_0` sidecar is untested with this checkpoint.
- [ ] **RoPE scaling + sliding-window attention** *(mistral.rs parity)* — *(2026-12-23)* **scaling is
      done**: linear, llama3 and YaRN (header keys, `config.json`, or a stored `rope_freqs.weight`) are
      divisors and a gain on the shared table (`nn::Rope`); checked against llama.cpp on
      DeepSeek-R1-0528-Qwen3-8B (YaRN) and EXAONE-Deep-7.8B (stored factors) at short prompts. Open:
      a long-context comparison, dynamic and longrope, and the sliding window. Before that: the shared blocks compute plain
      RoPE and a full causal mask; there is no `rope_scaling` handling (YaRN / linear / dynamic-NTK /
      `rope_type: llama3`) and no sliding-window mask anywhere in `nn` (grep across `src` is clean).
      Every current zoo model is fine — their configs ship `rope_scaling: null` and no window inside
      native context, which is why this never bit — but it is the **silent-wrong-answer** kind of gap:
      a checkpoint that *does* carry `rope_scaling` (Qwen2.5 past 32k via YaRN) or `sliding_window`
      (Mistral-family; Gemma 2/3 alternating layers) would load cleanly and degrade numerically far
      beyond the parity probes' short prompts. Two halves, the cheap one first: (1) **parse the fields
      and reject unsupported modes loudly** — that alone converts silent degradation into an error
      naming the mode; (2) implement scaled `rope_tables` + a windowed mask as config-driven variants
      of the shared blocks, no new module shapes. Gate: a *long-context* parity leg vs llama.cpp on a
      rope-scaled checkpoint — the short-prompt gates cannot see this by construction. *(2026-08-21,
      mistral.rs scan.)*
      *(2026-08-22)* **Half (1) shipped — `crates/mummu/src/attn_config.rs`.** Every loader
      (qwen2 / qwen3 / olmoe / lfm2, both the `config.json` and the GGUF-header path) now parses the
      fields and refuses the load naming the mode, so the silent-degradation case is gone; half (2)
      is what remains open here. Three things the implementation had to get right, each of which
      would have been a bug: (a) **presence is not enablement** — every Qwen2.5 checkpoint ships
      `"sliding_window": 32768` next to `"use_sliding_window": false`, so refusing on the field would
      have rejected two parity-verified models; each family therefore decides *enabled* by its own
      convention (Qwen reads the flag, OLMoE/LFM2 have none so a declared window is live) and passes
      the answer to `check_sliding_window`, which additionally treats a window ≥ the trained context
      as inert because it can never clip. (b) **transformers renamed the object**: `rope_parameters`
      is the current spelling and `rope_scaling` the old one, so reading only the old name would let
      a freshly-serialized YaRN checkpoint through as unscaled — both are read (serde `alias`), plus
      the pre-4.38 `"type"` key beside `"rope_type"`, and a config naming two *different* modes is
      refused rather than arbitrated. (c) **a per-layer-type RoPE map reads as plain**: transformers
      lets Gemma-3-style configs nest one object per `layer_types` entry
      (`{"full_attention": {…}, "sliding_attention": {…}}`), which deserializes with every named
      field absent — i.e. straight through a naive check. The unknown keys are kept (`serde(flatten)`)
      precisely so the nesting can be seen and refused. 11 unit tests in `attn_config` + 6 across the
      family loaders (the load that must keep working is pinned as its own test), and the negative
      space is covered for each: yarn, legacy-spelling linear, an enabled window, a zero window, a
      disagreeing pair, and the nested map. **Real-file proof, not just unit tests**: all four cached
      checkpoints re-parse through the new validation — qwen3-0.6B `scaling=None window=None
      maxpos=40960`, qwen2.5-1.5B `window=Some(32768) use=false`, LFM2.5-1.2B `maxpos=128000`,
      OLMoE-1B-7B `maxpos=4096` — the Qwen2.5-0.5B CPU budget gate still loads and decodes real
      weights at **13.45 tok/s** (budget ≥ 6; 12.41 on a first, busier pass), and a new header-only leg
      (`real_gguf::real_qwen2_gguf_header_declares_no_rope_scaling_and_no_window`) confirms the
      Q4_K_M GGUF declares no `qwen2.rope.scaling.*` and no `qwen2.attention.sliding_window`, with
      `context_length` 32768 read through the new path.
      *(2026-08-22 research)* Two findings that scope what is left. (1) The mode list is closed and
      short — `['default', 'linear', 'dynamic', 'yarn', 'longrope', 'llama3']` — with per-mode fields
      documented (`factor` for all; `original_max_position_embeddings` for yarn/longrope/llama3;
      `beta_fast` 32 / `beta_slow` 1 / `attention_factor` for yarn; `short_factor`/`long_factor`
      lists of `head_dim/2` for longrope; `low_freq_factor`/`high_freq_factor` for llama3), so half
      (2) is a bounded amount of arithmetic over the same `rope_tables` inputs rather than an
      open-ended surface. (2) **The windowed mask is the cheap half of SWA and the wrong half to stop
      at**: llama.cpp's `llama_kv_cache_unified_iswa` allocates *window-sized* KV for SWA layers
      because KV outside the window is provably unused, which is where the memory actually goes —
      and the documented cost is that a slid-past window cannot be recovered, so prefix cache /
      context shift / context reuse are all off for those layers. Read against P9's KV-cache
      persistence and P5's prompt-prefix reuse items before implementing, because a window-sized
      cache silently invalidates both for the same layers. —
      https://huggingface.co/docs/transformers/main/en/internal/rope_utils ·
      https://github.com/ggml-org/llama.cpp/pull/13194
- [ ] **Qwen3.8-Flash-Next (`qwen4exp`) port — OWNER-REQUESTED 2026-09-14, the headline target.**
      The 2026-09-11/12 assessment measured this model on this box but changed no code and folded
      nothing into this file, so its findings lived only in session memory until now. Restated here as
      the plan, with the parts that are already built called out — the port is NOT from zero.
      **The model as shipped** (unsloth UD-Q4_K_XL, headers parsed): `general.architecture = qwen4exp`,
      48 layers, hidden 2560, **4 shards totalling 111 GB**, 1224 tensors, `tokenizer.ggml.pre = qwen35`,
      eos 248046, **no MTP/nextn and no vision tensors**. Composition: **36 Gated-DeltaNet layers**
      (hk16/hv48/d128/conv4 — the 27B's exact shape), **12 gated-attention layers** (24q/2kv/256, rope
      64, QSA indexer top-k 2048), a **512-expert top-10 MoE plus a sigmoid-gated shared expert in
      EVERY layer**, **4-stream hyper-connections** (low-rank 320; the final mixer is the output norm),
      and a **PLE at layer 1** — `per_layer_token_embd.weight` IQ4_NL [160, 320001536] = **28.8 GB**,
      90-byte rows, 16 hashed rows per token, hash multipliers/primes/offsets in the
      `qwen4exp.ple.*` GGUF KV. Expert storage gate/up Q4_K (47) or Q5_K (1), **down Q5_1 (43) or Q8_0
      (5)** (K=640 cannot be a K-quant); trunk/head/shared/HC Q8_0, router F32, indexer BF16.
      Resident: experts 77.0 / 67.9 GB, GPU trunk+head 4.83 GB Q8_0 (2.8 Q4S), n-gram table 28.8 GB
      on disk. Host floor 28-39 ms at 39-48 GB/s.
      **Already built and reusable — this is why the estimate is weeks, not months:** the GDN layers
      are `qwen35`'s (that port is llama.cpp-parity-PASSED); sparse top-k MoE routing with per-expert
      quantized storage is `olmoe`'s; **every quant type id it uses is already in `gguf.rs`,
      IQ4_NL (id 20) included**, so the 28.8 GB PLE table needs no new decoder; and `pack`/`tier`/
      `partition` already place a model across CPU+GPU, which is the only way 77 GB of experts fits a
      124 GB / 16 GB box.
      **Prerequisites, both hard gates, neither is engineering:**
      - [x] Fetch the model — 111 GB, 4 shards, now at
            `/mnt/deepmem/AI Models/qwen3.8-flash-next` (10,946,624 + 49,859,583,136 + 49,376,141,504
            + 12,087,983,520 B, every shard's size matching the published set). *(2026-09-15.)*
            Operational note for the next big fetch: the transfer STALLED once with the connection
            still open and `--retry` never fired, because a hung transfer is not an error — the fix is
            `--speed-limit`/`--speed-time` so a stall aborts and the retry engages, with `-C -` to
            resume rather than restart 111 GB.
      - [x] **Multi-shard GGUF support** — `GgufFile::open_sharded` joins a `gguf-split` set into one
            tensor namespace, with each tensor's payload resolved against ITS OWN shard's base.
            Verified against the shipped model: 4 shards, **1224 tensors**, `token_embd.weight`
            resolving out of a later shard. Three header facts it had to handle, all confirmed real:
            `split.count`/`split.no` are **U16**, `split.tensors.count` is **I32 (signed)**, and
            shard 1 carries **0 tensors**. *(2026-09-15, PR #55.)*
      - [x] Parity reference **available**: `tools/flash-next-reference.sh` runs ollama 0.34.0's
            bundled `llama-server` from inside the image (the binary needs its libggml/libllama
            siblings, so extracting it is worse than mounting the model in). qwen4exp capability
            confirmed by `grep -c qwen4exp /usr/lib/ollama/libllama.so` -> 3. *(2026-09-15, PR #56.)*
            **RUN 2026-09-15 — it works, and it is I/O-starved, not compute-starved.** First qwen4exp
            inference on this box: `model loaded` at 11m39s, correct greedy output ("2+2 equals 4.")
            — so the parity gate is viable. But **9 tokens took 570 s = 63 s/token**, against the
            assessment's projection of 50-70 ms/token for ollama here. Three measurements explain the
            1000x, and the third is the actionable one:
            (1) The bundled llama-server is **CPU-ONLY** — it logs "no usable GPU found ... compiled
            without GPU support", so `--n-gpu-layers` is ignored and the card is irrelevant to the
            reference.
            (2) A first attempt under a **40 GiB** cgroup cap was **OOM-killed** (`oom_reaper ...
            llama-server`), which also disproves the assumption that mmap makes this safe by itself:
            file-backed pages are reclaimable, but the fault rate outran reclaim. At **48 GiB** with
            `--load-mode mmap` it loaded and sat pinned at 45.9/48 GiB — i.e. hard against the cap,
            with the assessment's ~77 GB expert working set paging continuously.
            (3) **The model lives on the spinning HDD array** (`/mnt/deepmem/AI Models`), so every one
            of those page faults is an HDD seek. That, not CPU, is the 63 s/token.
            **Next, and cheap:** `/` is NVMe with ~530 GB free — enough for the 111 GB set. Moving it
            there (or a copy for reference runs) should move this by orders of magnitude, and it is a
            file copy rather than any engineering. Re-measure before concluding anything about
            qwen4exp throughput on this host.
            Operational note: the cgroup cap did its job — the host floored at 8 GiB and recovered to
            50 GiB on stop, with all 63 containers intact. Running this WITHOUT a cap would have taken
            the stack down.
      **Then, in order, each parity-gated against that reference before the next starts:**
      - [x] `qwen4exp` config parse — `models::qwen4exp::Qwen4expConfig::from_gguf`, every value read
            from the shipped header and gated against it (`tests/real_qwen4exp.rs`). *(2026-09-15,
            PR #56/#57.)* Corrected while gating: the PLE table has **16** head vocabularies, not the
            8 that `heads_per_ngram` suggests — each a distinct prime near 20 M, offsets forming a
            contiguous partition of **320,001,446** rows, and the TENSOR is padded 90 rows beyond that
            (`[160, 320001536]` IQ4_NL, 32-element blocks), so a lookup must bound on the summed
            vocabulary rather than the tensor dim.
      - [x] **Tensor map + loader** — `models::qwen4exp::load_from_gguf` streams every trunk
            tensor to f32 on the device (one tensor at a time), accounts for all **1224** file tensors
            (1031 trunk, 145 served in place — 144 expert banks + the PLE table — and 48 indexer
            tensors explicitly skipped while attention runs dense) and refuses a leftover or a
            mis-shaped tensor. *(2026-09-16.)* The `Architecture::Qwen4Exp` registry/serve dispatch is
            still NOT wired: nothing but the tests can load this model yet.
      - [x] **PLE (per-layer token embedding)** — `qwen4exp::ple`: the 16-head n-gram hash with its
            constants read from the GGUF KV and the reset token `qwen4exp.ple.eos_token_id` = 248044
            (NOT the tokenizer's 248046), row ids cross-checked against an independent numpy port of
            transformers on a 40-token sequence with a mid-stream EOS; 90-byte IQ4_NL rows read by
            positional reads straight from the shard (never loaded: 1.8 ms/token cold, ~0.06 warm, debug build);
            the gated key/value block and the dilation-3 depthwise conv with a carried 9-column
            history. *(2026-09-16.)*
      - [x] **4-stream hyper-connections** — `qwen4exp::hc`: grouped per-stream RMSNorm, the
            `silu(down·x/4)` low-rank gate, mean collapse, `2·sigmoid(inject/4)` combine; the final
            mixer is the output norm. *(2026-09-16.)*
      - [x] **Gated attention, DENSE** — qwen35's block, reused. Refuses loudly past 2051 cached
            tokens, where llama.cpp's QSA indexer stops selecting every cell.
      - [ ] **The QSA indexer** (top-k 2048) — the separate, separately gated change above; needs a
            reference leg longer than 2051 tokens.
      - [x] **512-expert top-10 MoE + sigmoid-gated shared expert per layer** — `qwen4exp::experts`:
            softmax over all 512, top-10 renormalized by the sum (no extra scale — the header carries
            none and llama.cpp applies none), experts computed straight from the GGUF banks (gate/up
            Q4_K or Q5_K, down Q5_1 or Q8_0) by dequantizing rows in chunks, never loading the 77 GB.
            *(2026-09-16.)*
      - [ ] Placement: fit 77 GB of experts + 4.83 GB trunk across 124 GB RAM + 16 GB VRAM via the
            existing tier/pack machinery.
      **MILESTONE 1 (2026-09-16): Flash-Next RUNS in mummu, on the CPU, and matches llama.cpp's
      greedy output — but the parity gate is NOT green.** Branch `claude/qwen-flash-next-ollama-perf-b351c1`.
      Reference: `ghcr.io/ggml-org/llama.cpp:full` build 10991 (930e2fa59) — mainline now loads qwen4exp, so
      the ollama image is no longer the only reference — recorded once into
      `tests/fixtures/qwen4exp_ud_q4kxl_parity.json` (two 15-token legs) because its 111 GB mmap and our
      load cannot share this box. Exact CPU path, gate unchanged (`tests/parity_qwen4exp.rs`):
      | leg | top-3 order | top-5 overlap | max \|Δlogprob\| (bound 0.75) | greedy 24 ids |
      |---|---|---|---:|---|
      | primes | exact | 5/5 | **0.879 — FAIL** | identical |
      | moon | exact | 4/5 | 0.493 — pass | identical |
      A 559-token leg matches all 16 greedy ids, and on the real weights chunked prefill + cached decode
      equals one-shot to 2.7e-5. The primes miss is one tail token: `<|im_end|>` at -14.35 against the
      reference's -15.23, i.e. at ~e^-15 probability.
      **Why the gap is believed to be the reference's arithmetic, not the port — and why that belief was
      tested rather than assumed.** llama.cpp's CPU `mul_mat` quantizes every ACTIVATION (Q8_0/Q8_K/Q8_1)
      before the integer dot; over 48 MoE layers that noise compounds. A cb_eval dumper compiled against the
      reference's own libllama (`tools/qwen4exp_dump_tensors.cpp`) captured every named tensor at full
      precision, and a teacher-forced run (`MUMMU_QWEN4EXP_TEACHER`, each op fed llama.cpp's exact input)
      puts every op within 0.7-2.2e-2 relative on the exact path — the size of that activation rounding —
      and within 1e-7..3.5e-5 under `nn::refarith`, a diagnostic that emulates ggml's activation
      quantization (off by default). llama.cpp's OWN mathematically equivalent settings (`--no-repack`,
      `-fa off`) move these tail logprobs by up to ~1 nat. **Owner decision needed:** keep the 0.75 bound
      (this model cannot pass it deterministically), or gate qwen4exp on top-1 + identical greedy ids plus
      a per-op teacher-forced bound — the tooling for either exists.
      **Two real bugs found by that parity work, both in code the production 27B shares:**
      (1) **DeltaNet q/k L2 norm form.** mummu used `x / max(|x|, eps)`; llama.cpp master and transformers use
      `x / sqrt(|x|^2 + eps)`. Flash-Next's keys reach |k| ~ 1e-3, where the forms differ by up to 40% per head
      and the block output by 1.5e-2. Now a parameter (`GdnL2`), and **both families use AddEps** since
      2026-09-16 (qwen35 kept ClampNorm for one day; the decision and its numbers follow).
      **qwen35 L2 verdict (2026-09-16): switch to AddEps — the form is below noise on every qwen35 checkpoint
      measured, so the tie goes to the one that is right when keys are tiny.**
      *Which form the references use* (source at the exact commits + `--version` of each binary): llama.cpp
      changed every DeltaNet graph (qwen35, qwen35moe, qwen3next, qwen4exp, kimi-linear, ...) from
      `ggml_l2_norm` to `build_gdn_l2_norm` in PR #28068 (merged 2026-09-06, citing FLA/FlashQLA, transformers
      and vLLM, none of which ever clamped). `ghcr.io/ggml-org/llama.cpp:full` b10991 (930e2fa59) is after it:
      **AddEps**. ollama 0.34.0 pins b10760 = 0f3a71be1 (2026-09-02, `LLAMA_CPP_VERSION`), and neither of its
      two llama.cpp patches touches a model graph: its bundled llama-server is **ClampNorm**.
      *Head norms* (`examples/gdn-l2-probe.rs` + the `qwen35::gdn_l2_probe` tap; 6 chat prompts of 15-159
      tokens: primes, arithmetic, Rust code, a 4-turn JSON request, FR/DE translation, a 150-word summary).
      Qwen3.8-27B UD-Q4_K_S at Q8 on flex: min |k| **1.4e-2** (layer 44), min |q| 4.1e-2; worst per-head form
      difference 2.5e-3, no (token, head) of 297,216 at >= 1e-2, 36 at >= 1e-3. Switching moved logprobs by
      2.4e-4..6.4e-4 with top-5 order identical on all 6 prompts and 12/12 greedy ids identical on all 6.
      Qwen3.5-2B BF16 (flex and wgpu give the same table): min |k| 6.4e-3 (layer 9), 6 of 111,456 at >= 1e-2;
      logprobs move <= 2.5e-4, top-5 and 24/24 greedy identical on all 6. Flash-Next's keys are ~14x smaller
      than the 27B's smallest.
      *Parity legs* (2B BF16, wgpu, default features, 15-token prompt):
      | mummu form | reference | leg 1 top-5 | max \|Δlogprob\| | leg 2 greedy |
      |---|---|---|---:|---|
      | ClampNorm | ollama b10760 (ClampNorm) | exact | 5.0230e-2 | 24/24 |
      | ClampNorm | b10991 (AddEps) | **FAIL**, ranks 4/5 swapped | 5.2929e-2 | 24/24 |
      | AddEps | ollama b10760 | exact | 5.0281e-2 | 24/24 |
      | AddEps | b10991 | **FAIL**, same swap | 5.2879e-2 | 24/24 |
      Each form lands ~5e-5 closer to the build that shares it; pass/fail does not move (a repeat on the final
      AddEps tree read 5.0276e-2 / 5.2874e-2, so same-code runs differ by ~6e-6). The b10991 leg-1
      failure is NOT the L2 form: the two llama.cpp builds put id 760 at -18.799 vs -18.924 (0.125 apart) and
      id 16 0.062 apart, while the form moves ours by <= 1.5e-4 and our 248069/760 gap is 0.032. What else
      changed between b10760 and b10991 for this model is open; until it is known, the qwen35 gate's verdict
      is a property of (mummu, reference build), not of mummu alone.
      (2) **The chunked DeltaNet prefill could produce NaN.** `gdn_recurrence_chunked` formed `(I+A)^-1`
      as a finite Neumann sum; with repeated keys and weak decay its terms reach binomials ~5e17 and f32
      cancellation returns garbage (unit repro `chunked_recurrence_survives_repeated_keys`: the old code
      diverged by 4e29). Replaced by a block-recursive unit-lower-triangular inverse whose intermediates
      stay bounded. This path serves every qwen35 prefill longer than 4 tokens, so it changes production
      numbers — and it was re-verified on qwen35 itself (Qwen3.5-2B BF16 fixture, llama.cpp b10991 and the
      ollama-bundled build, main vs branch, same session): **main is broken, not just imprecise** —
      all-NaN logits on a 324-token code-review chat prompt and on 256/360/1024-token prompts, on wgpu and
      flex; the branch is finite everywhere, matches llama.cpp's top-5 order and greedy output on all 9
      probe prompts, and leaves the 15-token parity legs unchanged (5.0238e-2 vs the ollama-bundled
      build). Prefill cost on wgpu: +3.5-6% up to ~320 tokens, +20.8% at 1024. The fix is split out as its
      own branch (`fix/qwen35-gdn-chunked-nan`, one commit + a ROADMAP correction under the P5
      chunked-prefill item) so production need not wait for this port. Same run, on the L2 question:
      switching qwen35 to AddEps moves its logprobs by only 1.6e-4..8.4e-4 against a 1.3e-2..7.6e-2
      residual, in no consistent direction. (That run concluded "keep ClampNorm"; the 27B measurement and
      reference-build check under (1) above reversed it the same day.)
      **Speed on this path (CPU, f32 trunk, warm page cache, box load 8-11 from co-tenants):** load 3.6-4.3 s,
      RSS 19.0 GiB; 15-token prefill 2.1-2.3 s (0.14-0.15 s/token), 559-token prefill 26.5 s (0.047 s/token);
      decode **0.87-0.91 s/token**. The f32 trunk (~20 GB streamed per token) dominates; the experts cost
      ~1 ms each warm. The llama.cpp reference on the same NVMe copy, CPU-only under the 48 GiB cap that keeps
      the host alive: load 136.5 s, decode **11.0-23.2 s/token**, still paging (~360 MB/s block-in) — 2.7-5.7x
      better than the 63 s/token it measured off the HDD array, as predicted.
      **The real bar, measured (2026-09-16, same session):** ollama 0.34.0 (`ollama/ollama:latest`, its llama-server
      runner on cuda_v13) on the same four shards, imported as a directory (`FROM <dir>`; pointing at shard 1 fails),
      80 GiB cgroup cap, `num_ctx` 4096, temperature 0, `think: false`, 64 tokens: **66.7-73.0 ms/token warm
      (13.7-15.0 tok/s)**, 91-97 ms on the first request after an idle gap; cold warm-up request 513 ms/token.
      Placement from its fit log: dense trunk + head + ~2.5 layers of experts on the card (CUDA0 10.45 GiB of
      buffers, 14.3 GiB total VRAM in use), 46 layers of experts `CPU_Mapped` (78.0 GiB) plus the lazily read PLE
      table (27.5 GiB); `ollama ps` 70%/30% CPU/GPU; cgroup peak 60 GiB, no paging once warm. Output coherent and
      deterministic. **mummu's milestone-1 CPU path on the same prompt, same session: 822-834 ms/token — 10.5-12.4x
      behind.** That is the expected shape (f32 trunk streamed on the host, experts dequantized on demand, no GPU),
      and it confirms the assessment's bar (50-70 ms projected) rather than the 11-23 s/token a CPU-only capped
      llama.cpp run suggested. Next is the perf plan above, in order: trunk off the host (GPU, fused kernels), the
      grouped packed expert kernel with a hot pool, then placement.
      **Operational lessons from getting that number:** (1) `ollama create` on a GGUF writes ~3x the model at peak
      (llama-quantize COPY + a hashed blob copy + the source); a first attempt filled `/` and the desktop Chromium
      died of SIGBUS — reflinking the shards into the blob store (`cp --reflink=always`) made the import free.
      (2) `/etc/cdi/nvidia.yaml` on this host is stale (nvidia-uvm major 237, kernel 238 this boot): a `--gpus all`
      container fails `cuInit` (999) unless it adds `--device-cgroup-rule 'c 238:* rmw'`. Production CUDA
      containers may be affected; not verified.
      **Performance is a SEPARATE question from correctness and must not gate the port.** The
      assessment's verdict was "parity plausible; a <= 0.9x win needs ALL FOUR of" (1) an in-situ host
      expert stream at >= 80% of roofline despite 48 GPU gaps/token (needs a spin-then-park expert
      pool — rayon parking plus C3 exit was called the likeliest killer), (2) GPU trunk <= 18 ms
      (launch-COUNT bound: ~65 launches/layer with fusion, 115-185 without), (3) a one-rounding
      PackedQ4 twin's 12% byte advantage passing the existing tolerance gate, (4) two coalesced fences
      per layer. Projected 46-72 ms/token against ollama 0.34.0's expected 50-70 ms here.
      **Already KILLED by verification, do not re-chase:** GPU hot-expert LRU (llama.cpp PR #27861 --
      no exploitable static skew on this model; ~295 MB/token uploads at 4.4 GB/s), a direct-device
      crossing / cubecl fork, MTP as a planned lever (there are no MTP tensors; it is a separate
      GGUF), and IQ1/IQ2 ids on the critical path.
      **Estimate: ~60-80 engineer-days to the parity-band deliverable** — carried over from the
      assessment, unrevised. *(2026-09-14, folding in the 2026-09-11/12 assessment.)*
- [ ] **Live placement overcommits the card and recovery-loops (observed 2026-09-23, both 27Bs).**
      In a fresh CUDA container on the reference box (desktop ambient 3.1–3.3 GiB) the joint planner
      placed 32–37 of 64 layers (7.5–8.8 GiB planned, 9.7–11.1 GiB resident — the pool's slack over
      the plan is a steady +1.7 to +2.4 GiB), the request completed with the RIGHT answer, and then
      `DSD-0-0` panicked with `failed to reserve 536870912 bytes … out of device memory allocating
      ~2.0 GB` 13–50 s after residency; recovery dropped the model and reloaded with 0/64 layers on
      the card ("nothing fits everywhere"), which then repeated. Identical on `qwen3.8-27b-ud-q4ks`
      and `ternary-bonsai-2-27b-pq2_0`, so it is the placement/pool accounting, not a model. Seeding
      a 5 GiB working-set residual (28 layers, 4.7 GiB free at residency) did NOT prevent it — so the
      residual prior is not the lever; something grows the sliced pool by ~2 GB after the first
      forward (the `allocating N` figure in the message walks 1.5→2.0 GB run to run, the shape of a
      pool total rather than one tensor). Three things to pin: (1) what the ~2 GB is (autotune on
      the first shapes? the head's dequantize-first fallback?) via a cubecl memory trace on the
      first request; (2) whether the guard should be `ambient + measured pool slack + working set`
      rather than a fixed 3.6–3.8 GiB; (3) the recovery must not re-plan against the dropped
      model's own still-resident bytes (ambient read 12.1 GiB right after a drop → 0/64 on the
      card). The v0.4.1 production placement (30/64, 8.94 GiB resident, ambient 2.7) sat just under
      the line, which is why this only surfaced now — and it IS live: the first production chat on
      `ternary-bonsai-2-27b-pq2_0` (fe70feb, 32/64 layers, 7.52 planned / 9.52 resident) answered
      byte-identically to the reference and then hit the same panic 13 s after residency. *(2026-09-23,
      Ternary-Bonsai bring-up.)*
      *(2026-09-23, nightly) **(3) is shipped, and it was two ratchets, not one.*** The re-plan after
      a drop is what turns one OOM into a loop, and both mechanisms that did it are now bounded.
      **(a) The post-drop ambient reading.** `A = used − reserved` is right only while our pool and
      the driver agree about what we hold, and for seconds after a drop they do not: the pool reports
      `reserved` down at once, the driver keeps the pages attributed to this process, and every one
      of those bytes then reads as somebody else's — the 12.1 GiB reading on a box whose desktop
      ambient is 3.1. That sample is not merely wrong once: the guard is an envelope over a
      120-sample window, so ONE of them holds the guard above 12 GiB for ten minutes and every reload
      inside that window fits nothing. A fall in `reserved` now opens a 30 s window in which the
      reading is credited back by at most what we released and never below the ambient trusted before
      it, with the credit shrinking as the driver returns pages. Growth beyond
      `ambient_before + released` is still believed immediately, so the watermark keeps its "up at
      once" property, and the placement log line prints the raw reading beside the corrected one
      whenever they differ — that gap IS the window, and an incident is read from there.
      **(b) The working-set estimate had no ceiling.** `note_device_failure` doubled ε̂ on every
      out-of-memory and *persisted* it: from the 4 GiB prior on this 16 GiB card that is 8, then 16,
      and at 16 the working set alone exceeds the card — 0/64 layers, written to
      `.mummu-serve/placement-<model>.json`, so every restart after it serves entirely from the host.
      ε̂ is now clamped to half the card on write AND on read (so a file from an older build, or the
      hand-seeded 5 GiB from this incident, cannot carry a dead card into a fresh process), and at
      the ceiling the escalation stops and says so instead of writing a bigger number.
      Seven tests in `mummu-serve::engine::placement`; the correction is a pure function over its
      state, so the sequences that matter — a drop, a slow reclaim, a co-tenant arriving during one —
      are testable without a card. **Still open: (1) and (2).** What the ~2 GB actually is has NOT
      been identified; this run bounds the *recovery*, it does not stop the first OOM. And the guard
      is still `Watermark(ambient)` rather than `ambient + measured pool slack + working set`. Both
      want the cubecl memory trace on a first request. Not yet verified on a live 27B — see the
      placement gate item above. *(2026-09-24)* **Verified on the live 27B.** Deployed as a8962d0
      into a production that had spent the previous day answering `ternary-bonsai-2-27b-pq2_0` at
      0.6 tok/s with 100–280 s prefills (the host-only regime a post-drop ambient misread leaves
      behind; the persisted residual was 4.15 GiB, not ratcheted). After the deploy: two greedy
      requests byte-identical to the fork's reference, 31/64 layers on the card (7.33 planned /
      9.40 resident, ambient 3.1), one benign precision repair, and **no recovery event** through both
      requests and a two-minute idle window; warm decode 29 s for 48 tokens (1.6 tok/s), prefill
      1.9 s. The first OOM did not recur in that window either, which says nothing about (1) — it
      was never deterministic — only that the loop it fed is closed.
- [ ] **Llama-family decoder port (`llama`)** *(mistral.rs parity)* — the loader that multiplies
      checkpoint coverage most per unit of new surface: Llama 2/3.x and the wide Mistral/TinyLlama-style
      fine-tune space share one architecture shape, and it is strictly a subset of blocks Mummu already
      has (GQA without q/k-norm + SwiGLU + RoPE + RmsNorm + tied-or-untied head — expected zero new `nn`
      code; config + key-remap + chat renderer + parity gate). The zoo grows on consumer demand, not
      breadth-for-breadth — recorded here because when the next port is picked, this one buys the most,
      and Llama 3.x is the natural `rope_type: llama3` test vector for the scaling item above.
      *(2026-08-21, mistral.rs scan.)*
- [x] **Qwen3-Embedding on the existing qwen3 port** *(mistral.rs parity)* — mistral.rs serves
      `Qwen/Qwen3-Embedding-0.6B` through its ordinary Qwen3 loader; the checkpoint IS the qwen3 dense
      arch Mummu already runs and parity-verifies, used as an embedder: last-token (EOS) pooling over
      the final hidden state instead of MiniLM's masked mean, an instruction-prefixed query format,
      L2-normalize. A modern 32k-context multilingual embedder for Nanna's memory `embed_fn` at the
      cost of a pooling fn + a fixture; MiniLM stays as the tiny tier. Gate: cosine parity vs the HF
      reference, same discipline as `real_minilm`. *(2026-08-21, mistral.rs scan.)* —
      https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
      *(2026-10-01) **Shipped as the retrieval tier — embeddings, reranking and RAG** (README "Status").
      The catalog's embedder is not Qwen3-Embedding-0.6B but the same architecture's best checkpoint:
      Microsoft's **harrier-oss-v1-0.6b** (MIT, `Qwen3Model`), MTEB Multilingual v2 69.0 against
      Qwen3-Embedding-0.6B's 64.33 and -4B's 69.45 — the board as of 2026-09: harrier-27b 74.3 (Gemma 3,
      no port), Qwen3-Embedding-8B 70.58 (13x the compute for +1.6, not taken). Qwen3-Embedding-0.6B
      itself loads through the same trunk (`real_retrieval::qwen3_embedding_06b_loads_and_retrieves`)
      despite its config/tokenizer EOS disagreement, which is why encoders get the ids-only tokenizer
      gate (`tokenizer::validate_tokenizer_ids`). Rerankers: **Qwen3-Reranker-4B** (MMTEB-R 72.74, the
      8B's 72.94 at half the weights) and **-0.6B** (66.36) — still the strongest open family; jina v3 /
      v3.5 are CC-BY-NC with a listwise head, mxbai-rerank-v2 trails. Gate against HuggingFace
      `transformers` (torch 2.11 CPU in the llama.cpp `full` image, f32, eager): token ids exact;
      harrier worst cosine 0.99999988, max |Δ| 1.3e-7 CPU / 4.0e-7 GPU (a 1057-token document holds
      the chunked prefill to the one-shot reference); reranker P(yes) within 2.4e-7 (0.6B) / 8.3e-7
      (4B). Two findings on the way, both fixed in this change: a chunk overlap that backs up to a WORD
      boundary hands a reader the tail of the previous record (a 0.6B chat model answered "clerk 2, day
      48" for entry 17 from such a chunk) — overlaps now open on a sentence or not at all; and a
      retrieval model sharing the card with the chat model OOMed the next chat load (the P6 item
      below).*
- [ ] **f16 retrieval weights on the accelerator** — Qwen3-Reranker-4B is the quality pick but at f32
      it is 15 GiB, which a 16 GB card cannot hold beside anything, so on the reference box it only
      ever runs on the host: ~30 s cold load, ~2.2 s per 90-token pair, ~23 s per 1100-token pair —
      fine for a handful of candidates, not for the default 20. At f16 it is 7.5 GiB and fits an idle
      card. The vision tower already keeps its weights at the checkpoint's width per tensor
      (`vision::half_precision`); the qwen3 trunk would need the same plus an f32 attention-score
      island (the GpuF16 recipe). Gate: `real_retrieval` at f16 within a looser, measured bound, and
      the ranking decisions unchanged. Until then the default-model rule picks the 0.6B whenever
      everything would land on the host.
- [ ] **Batched retrieval forwards** — every embedding and every rerank pair is its own batch-1
      prefill. Short inputs are dispatch-bound (a 27-token query costs ~0.24 s on the host, of which
      the arithmetic is a fraction), and RAG ingestion embeds hundreds of chunks. Padded batches with
      a key-padding mask (left-padded for last-token pooling) through the trunk; this is the
      embedding half of the P5 "Batched forward" item. Gate: batch-of-N ≡ N single forwards on the
      `real_retrieval` fixture.
- [ ] **Server-side RAG collections** — deliberately NOT shipped. `/api/rag` is stateless (documents
      ride in the request) because every listener in the live deployment is reachable without
      authentication, and a persistent document store there would be readable by anyone who finds the
      hostname. Needs an auth story first; apps already persist with `rag::Index::{save, load}`.
- [ ] **Text extraction beyond plain text in the chat UI** — 📎 Documents accepts text files only
      (a binary read as text is refused). PDF and DOCX are where most real documents live.
- [x] A `Model` trait so new architectures (Hermes-class function-callers, Gemma, Qwen3, …) slot in.
      *(2026-07-10) `models::CausalLm<B>` — associated `Cache` type; a port supplies `new_cache` /
      `forward` / `is_eos` and inherits `generate` / `greedy_generate` / `first_token` from the shared
      driver (static dispatch, single code path). Both LLMs now implement it; the parity gate re-ran
      green through the trait, and the real-inference suite shares one `ModelSlot` (4 GPU tests, one
      3.1 GB load — found and fixed a 2-models-in-VRAM blowup in the old per-test loads).*

### P3 — Model import suite (any source / any format → a running model)
- [ ] The subsystem that turns "a model on HuggingFace or on disk" into a loaded, parity-checked Mummu model.
      **Data-driven** — adding a model is a manifest entry, not new code. All import is Burn-native (`burn-store` /
      `burn-import`).
- [x] **Sources** — HuggingFace Hub (repo id + revision), local paths, and a bundled resources dir (checked
      first). Streaming download into a per-user cache: resumable (`.part`), integrity-checked, and
      **sharded-checkpoint aware** (read `*.index.json`, fetch + merge shards). *(2026-07-10) `mummu::hub`
      (ureq 3, https-only): `fetch_file` streams through `.part` with HTTP-Range resume + Content-Length
      verification + cache-first; `fetch_model` pulls config/tokenizer/weights with the
      `model.safetensors.index.json` shard fallback; `Progress` callback per chunk (feeds P8). Real-network
      proof: all-MiniLM (90.8 MB) downloaded → checked-load → unit-norm embedding; a half-seeded `.part`
      resumed at byte 249,507/466,247 and finished byte-identical. Local paths are already first-class
      (`load_from_dir`); bundled-resources-dir precedence is app wiring.*
- [x] Stronger download integrity: verify the Hub's LFS sha256 (`X-Linked-ETag`) instead of length-only;
      re-verify on cache hits behind a flag. *(2026-07-11) Every download stream-hashes (sha2, SHA-NI)
      against the sha256 a redirect-stopped HEAD reads from `X-Linked-ETag`; resumes fold the `.part`
      prefix into the hash; a mismatched `.part` is deleted, never resumed. `FetchOptions::verify_cached`
      re-hashes cache hits and self-heals once (delete + verified refetch). Real-network proof on the
      90.8 MB MiniLM weights: a flipped byte mid-file (invisible to the length check) was caught and
      healed; a 45.4 MB-seeded resume re-verified whole. Non-LFS files (no announced sha256) stay
      length-verified.*
- [x] **safetensors** *(ex-laurelane)* — `burn-store` `SafetensorsStore` + `PyTorchToBurnAdapter`; the primary path.
      *(2026-07-09) `import::{CastFloatAdapter, load_checked}`: bf16→backend-float cast + fail-loud load;
      proven by loading the real 3.1 GB Qwen2.5-1.5B and 2.3 GB LFM2.5 checkpoints with zero missing keys.*
- [x] **PyTorch state dicts** (`.pth` / `pytorch_model*.bin`) — for models not shipped as safetensors.
      *(2026-07-11)* `burn-store`'s `PytorchStore` wired through the shared checked-load path:
      `import::weights_file` picks `model.safetensors` first, falls back to `pytorch_model.bin`;
      `load_checked` is now generic over any `ModuleStore`; MiniLM loads either format through one
      remap table. REAL-WEIGHTS proof (`tests/real_pytorch.rs`): the Hub's actual MiniLM
      `pytorch_model.bin` embeds **byte-identically** (max |Δ| = 0) to the safetensors copy of the same
      weights. Remaining follow-ups: sharded `.bin` indexes, a bf16-cast on this path (PytorchStore has
      no adapter chaining; `.bin`-era checkpoints are f32), decoder loaders adopt `weights_file` when a
      real `.pth` decoder checkpoint exists to verify against, and `hub::fetch_model` learning the
      `pytorch_model.bin` fallback. *(2026-07-30)* The fetch-fallback follow-up is **deprioritized after a
      fixture hunt**: the Hub's safetensors-conversion backfill has made "has `tokenizer.json` + only
      `pytorch_model.bin`" repos effectively extinct (every candidate checked — tiny-gpt2,
      hf-internal-testing, cross-encoder — either got safetensors or predates fast tokenizers and lacks
      `tokenizer.json`, which `fetch_model` requires first). A real proof would need relaxing the
      tokenizer.json contract too — do it only if a consumer actually hits such a repo.
- [x] **GGUF** (llama.cpp) — parse the GGUF container (metadata KV + tensor table), map tensors to modules,
      and **dequantize** Q4/Q5/Q8/K-quant blocks into Burn tensors (or hand keep-quantized to P9). GGUF is how
      most small models are distributed — this makes the whole ecosystem importable. *(2026-07-10 research)*
      K-quant superblocks are 256 values: Q4_K = fp16 d + fp16 dmin + 12 B of 6-bit sub-scales/mins + 128 B
      of 4-bit q (144 B total), `x = d·scale_i·q − dmin·min_i`; Q6_K = 128 B low-4 + 64 B high-2 + 16×i8
      sub-scales + fp16 d (210 B). Rust references: llama.cpp ggml-quants + the `rage-quant` crate
      (Q8_0/Q4_K/Q6_K dequant + SIMD dot) — https://haroldbenoit.com/notes/ml/llms/quantization/llama.cpp/k-quants-implementation ·
      https://crates.io/crates/rage-quant
      *(2026-07-11 research)* `pmetal-gguf` 0.5 (May 2026, MIT/Apache-2.0, standalone — no candle/burn
      deps) is the most complete Rust GGUF implementation yet: read/write + dequant for the K-quants
      (Q2K–Q8K) AND IQ-quants, SIMD-optimized, importance-matrix support, HF-compatible config
      generation — evaluate as dependency-or-reference before hand-porting ggml-quants —
      https://docs.rs/pmetal-gguf/latest/pmetal_gguf/
      *(2026-07-12) **Container reader shipped** (`mummu::gguf`, no new deps): magic/version (v2/v3 LE),
      typed+bounded metadata KVs (strings ≤ 1 MiB, arrays ≤ 4M, nesting ≤ 2), tensor table with
      per-entry validation (known dtype, aligned offset, whole blocks, unique names), K-quant block
      layouts recorded (`block_size`/`bytes_per_block` for Q4_0…Q8_K), fail-loud error taxonomy.
      REAL-FILE proof (`tests/real_gguf.rs`): the local Qwen2.5-1.5B **Q4_K_M** parses — v3, 26 kvs,
      339 tensors, Q4_K `token_embd [1536, 151936]`, 198 K-quant tensors, ~1.04 GiB payload located
      (3B file cross-checked: 435 tensors). 7 unit tests over a synthetic-bytes builder.*
      *(2026-07-12, same run) **Dequant shipped** for the Q4_K_M set — F32/F16/BF16, Q8_0, and the
      K-quant superblocks **Q4_K/Q6_K** (exact ports of ggml-quants' reference dequantizers, incl. the
      packed 6-bit scale/min encoding) + `GgufFile::read_tensor_f32`. Proof against the model's TRUE
      weights (`real_gguf.rs` — the same checkpoint exists locally as bf16 safetensors AND Q4_K_M GGUF):
      the GGUF's F32 `output_norm.weight` is **bit-exact** vs the bf16 originals, and dequantized Q4_K
      embedding rows hit cosine **0.9975** vs truth (garbage layout ⇒ ≈ 0) — 5 hand-computed-block unit
      tests (121 total). NEXT slice: remaining dequants (Q4_0/Q5/Q2_K/Q3_K/Q5_K), GGUF→model load
      (name remap + ggml dim-order transpose), tokenizer-from-GGUF-metadata.*
      *(2026-07-13) **GGUF→running model shipped.** Every storage dtype now dequantizes (added
      Q4_0/Q4_1/Q5_0/Q5_1 + K-quants Q2_K/Q3_K/Q5_K, exact ggml ports, hand-computed block tests —
      133 unit tests total; *2026-08-21:* + **IQ4_XS**, the workhorse of unsloth's UD dynamic quants
      — the codebook-grid IQ family IQ4_NL/IQ3_S/IQ3_XXS/IQ2_XS/IQ2_S is still unimplemented and is
      what blocks parsing a UD file end-to-end, see the qwen35 note in P2); `GgufFile::dequant_to_safetensors` bridges a GGUF onto the SAME checked-load
      pipeline as safetensors (dims reversed = row-major HF layout, unmapped tensor names are loud
      errors); `Qwen2Config::from_gguf` reads hyperparameters from `qwen2.*` metadata (vocab from the
      embedding tensor, EOS from tokenizer metadata); `qwen2::load_from_gguf` = one file → running model.
      The Qwen2 module gained an optional **untied lm_head** (llama.cpp GGUFs materialize the tied head
      as a separate higher-precision `output.weight` — the real Q4_K_M carries it as Q6_K; also unlocks
      untied safetensors like Qwen2-7B). REAL-GPU proof (`real_gguf.rs`): the Q4_K_M file alone
      greedy-decodes "2+2 equals 4.", first-token top-1 identical to the bf16 build, top-5 overlap 4/5,
      logit cosine 0.977 (28 layers of Q4_K drift; a layout bug reads ≈ 0). Parity gate re-passed
      byte-identically after the lm_head change (max |Δlogit| 2.670e-5, Ollama greedy exact); f16 +
      budget gates green (GPU 107.4 ms / 13.6 tok/s, CPU 14.8 tok/s).*
- [x] **Tokenizer-from-GGUF metadata** — build the HF `tokenizers` pipeline from `tokenizer.ggml.*`
      (tokens, merges, token types, BPE pre-tokenizer regex) so a GGUF needs no sibling
      `tokenizer.json`; byte-verify token ids against the HF tokenizer of the same checkpoint.
      *(2026-07-13, same run) Shipped (`mummu::tokenizer::tokenizer_from_gguf`): NFC → Split(the
      per-family `tokenizer.ggml.pre` regex, llama.cpp-style registry — unknown ids are loud errors) →
      ByteLevel → BPE; token id = array index; CONTROL(3)/USER_DEFINED(4) types become special/plain
      added tokens with post-build id verification, UNUSED(5) `[PADn]` entries skipped. REAL-FILE
      proof: **byte-identical ids vs the checkpoint's `tokenizer.json` on an 8-prompt battery**
      (ChatML + specials, unicode/CJK/emoji, whitespace runs, contractions, empty) and identical
      decodes; the end-to-end GPU test now runs tokenizer + config + weights from the ONE .gguf file.
      Only `gpt2`-model/`qwen2`-pre is registered so far — new families add a regex entry.*
- [x] **LFM2 GGUF name map** — extend `load_from_gguf` to the LFM2/LFM2.5 hybrid (llama.cpp `lfm2`
      arch: `shortconv.*` tensor names, `lfm2.*` metadata keys) once a same-weights GGUF is validated.
      *(2026-07-13, same run) Shipped (`lfm2::load_from_gguf`): `Lfm2Config::from_gguf` derives
      `layer_types` from llama.cpp's per-layer `head_count_kv` array (0 = conv, nonzero = attention;
      i32 in real files), `feed_forward_length` arrives pre-adjusted; the name map covers the hybrid's
      per-head q/k norms + `shortconv.{conv,in_proj,out_proj}`, with the depthwise conv kernel as the
      one shape special-case (`GgufMap::Reshape` — llama.cpp squeezes `[C,1,K]` to ggml `[K,C]`, same
      bytes). Tokenizer registry gained the `lfm2` pre (digits-≤3 regex, no NFC, BOS post-processor
      from `add_bos_token`; low-id added tokens ride BPE-vocab id reuse). REAL-FILE proof against the
      official LiquidAI Q4_K_M (697 MB, downloaded this run) vs the local bf16 safetensors of the same
      checkpoint: 5 F32 tensors incl. both conv kernels **bit-exact**; tokenizer byte-identical on a
      6-prompt × 2-mode battery; REAL-GPU end-to-end — the one file greedy-decodes "2 + 2 equals 4.",
      first-token top-1 identical to the bf16 build, logit cosine **0.9914**. (Still not the P2/P7
      strict parity gate — that needs the llama.cpp same-quant reference leg.) 138 unit tests; parity
      (2.670e-5, byte-identical) + budget gates re-passed.*
- [x] **Quantized-reference parity leg for GGUF loads** — the end-to-end test compares against the bf16
      build (quantization drift bounded, not exact); a strict leg needs llama.cpp itself running the
      SAME quantized file (`llama-server` raw `/completion`, `n_probs` logprobs — see the P7 LFM2.5
      reference item's caveats) to assert our dequant matches ggml's compute path token-for-token.
      *(2026-07-16) Shipped (`tests/parity_gguf.rs`, on the P7 `llama_ref` harness): llama.cpp runs the
      SAME local Q4_K_M files our loader loads — 23/24-token greedy sequences **byte-identical** for
      BOTH Qwen2.5-1.5B and LFM2.5-1.2B; top-3 first-forward ids exact in order, top-5 overlap ≥ 4/5,
      max |Δlogprob| 2.7e-1 (the reference's own Q8_K *activation* quantization in its integer Q4_K
      kernels — an order above the BF16 leg's 1.5e-2; our f32 path doesn't quantize activations).*
- [x] **`fetch_model` fetches the sibling files the import gates read** — found while installing the OLMoE
      safetensors checkpoint through the registry (2026-08-20). `hub::fetch_model_with` fetched exactly
      `config.json`, `tokenizer.json`, and the weights, so a checkpoint installed through Mummu's OWN
      registry arrived with no `tokenizer_config.json` — and the 2026-07-19/20/21 gates all fail **open**:
      `validate_checkpoint_dir` returns `Ok(None)`, the EOS-agreement + added-token-id + tool-call-convention
      checks silently no-op, and the `tokenizer_config` the loaders surface is always `None`. The gates
      appeared to work only because every locally-cached fixture had been populated by hand. Fixed: both
      `tokenizer_config.json` and `chat_template.jinja` (the standalone-template checkpoints of the
      2026-07-20 item) are now fetched as **optional** files — one HEAD each, and only a 404 counts as
      absent, so a 403 on a gated repo or a 5xx still reaches the real fetch and is reported rather than
      swallowed as "the repo just doesn't ship it". `config.json` / `tokenizer.json` stay required. They are
      fetched BEFORE the weights because the single-file branch returns early — placing them after it would
      have fetched them for sharded checkpoints only, which is exactly the kind of half-fix this item exists
      to avoid. Proof (`tests/real_hub.rs::a_registry_install_arrives_with_the_files_the_import_gates_read`):
      a catalog model installed into a **clean** dir — no hand-populated fixture can satisfy it — now has
      `tokenizer_config.json` on disk AND `validate_checkpoint_dir` returns `Some`, i.e. the gate has
      something to check instead of quietly passing. *(2026-08-20)*
- [ ] **GPTQ / AWQ** (HF safetensors) — import the calibration-quantized int4/int8 layouts most "quantized on
      the Hub" models ship as (a `.safetensors` payload + a quant config), dequant or keep-quant into Burn.
      *(2026-07-13 research)* Both are quantization *algorithms*, not formats — the artifact is ordinary
      safetensors shards (packed int4 `qweight`/`qzeros`/`scales`, group size 128 is the de-facto
      standard) plus `quantization_config` in `config.json`; vLLM's **compressed-tensors** is the
      emerging unified on-disk convention to target (one reader covers GPTQ/AWQ/INT8/FP8 exports) —
      https://github.com/vllm-project/compressed-tensors ·
      https://www.digitalapplied.com/blog/gguf-vs-awq-vs-gptq-vs-mlx-llm-quantization-formats-2026
- [ ] **Architecture auto-detection (any checkpoint by path alone)** *(mistral.rs parity)* — mistral.rs
      dispatches any checkpoint off `config.json`'s `architectures[0]` (HF) or `general.architecture`
      (GGUF) with `--arch` as a rarely-needed override; Mummu *parses* both today but only *dispatches*
      through the curated registry catalog, so a Qwen2/Qwen3/LFM2/OLMoE/MiniLM checkpoint that is not
      one of the 12 catalog entries needs the caller to know its architecture. The North-Star reading
      ("one pathway, no config, it just works") makes this the import suite's missing top:
      `registry::detect(dir_or_gguf) -> Architecture` off the checkpoint's own metadata, so any
      supported-arch checkpoint loads by path alone, and an unknown architecture is a loud, readable
      error naming the arch string it found — never a guess. The catalog keeps its job (a curated,
      parity-verified set with known-good URLs); it just stops being the only door. *(2026-08-21,
      mistral.rs scan.)*
- [ ] **ONNX** (optional) — `burn-import` ONNX→Burn for models distributed as ONNX graphs.
- [x] **Dtype handling** — a `CastFloatAdapter` (bf16→f32/f16); quantized→dequant on import; keep-quantized
      handed to P9. *(2026-07-17)* All three legs are in place and proven across the zoo: `CastFloatAdapter`
      (`import.rs`) casts bf16 (HF's shipping dtype) to the backend's float on load — f32 on the `Gpu`/`Cpu`
      aliases, **f16** on `GpuF16` — chained after `PyTorchToBurnAdapter` on every safetensors AND GGUF
      load path; quantized→dequant-on-import is the `load_from_gguf` pipeline (every storage dtype → f32
      via `dequant_to_safetensors`); keep-quantized-in-VRAM stays a P9 item (the actual fit lever). Newly
      verified on the Qwen3 arch: it loads + decodes coherently on `GpuF16` with the same f32-softmax
      attention island Qwen2/LFM2 use (`tests/real_qwen3.rs::real_qwen3_decodes_coherently_in_f16` — no
      overflow to NaN, sanity-smoke spread 49.4 identical to f32, "2 plus 2 equals 4").
- [x] **Weight-name remapping + checked load** — per-architecture key-remap tables (checkpoint naming →
      Mummu module names); **fail loudly** on missing/unexpected keys with a readable diff, never silently zero-init.
      *(2026-07-09) Remap tables live in each model's `load_from_dir` (Qwen2: strip `model.` + RmsNorm→gamma;
      LFM2: + `out_proj`/`q_layernorm`/`w1-w3` onto the shared blocks); `load_checked` errors carry the
      store's readable report. A declarative table registry lands with the manifest item below.*
- [x] **Config import** — parse `config.json` → model hyperparameters (layers, hidden, heads, kv-heads,
      rope-theta, vocab, tie-word-embeddings, …) so a model is **config-driven**, not hardcoded per checkpoint.
      *(2026-07-09) Per-architecture serde configs with validation (`Qwen2Config`, `Lfm2Config` incl.
      `layer_types` + auto-adjusted ff_dim); both real checkpoints parse and drive the build.*
- [x] **Tokenizer + chat-template import** — HF `tokenizer.json` (fast), SentencePiece `tokenizer.model`, BPE
      merges/vocab; special-tokens map + the chat template from `tokenizer_config.json`. *(2026-07-18)*
      **`tokenizer_config.json` import shipped** (`mummu::tok_config::TokenizerConfig`, no new deps): parses
      the *conventions* HF keeps beside `tokenizer.json` — `add_bos_token`/`add_eos_token`, the BOS/EOS/PAD/UNK
      special-token slots (each `null` | bare string | `{content,special}` object, id resolved from
      `added_tokens_decoder`), the full id-sorted `added_tokens_decoder` map, `model_max_length`, and the raw
      Jinja `chat_template` (string, or the `default`/first entry of a `[{name,template}]` list). Total +
      bounded (4 MiB file cap, 1M added-token cap; malformed key / missing content / duplicate numeric id /
      non-object are loud `ImportError::Parse`, never a panic), `eos_id`/`bos_id`/`pad_id` accessors. It does
      **not** render Jinja — prompt wrapping stays the byte-verified `chat` renderers; the imported template
      is the check-against + tool-style-detect source, the imported ids are a config↔tokenizer cross-check.
      `tool_call_convention()` detects the template's tool-call style from its marker tokens
      (`ToolCallConvention::{Hermes, Lfm}` — LFM's unambiguous `<|tool_call_start|>` checked first, else
      Hermes' `<tool_call>`, else `None`), so an app picks the matching `chat::render_with_tools` style from
      the checkpoint instead of hardcoding it. 10 unit tests + a REAL-FILE gate
      (`tests/real_tokenizer_config.rs`, cached qwen3-0.6b): EOS `<|im_end|>`→151645, PAD
      `<|endoftext|>`→151643, `add_bos_token` false, 4168 B ChatML template detected **Hermes**, and **all 26
      added-token ids agree byte-for-byte with `tokenizer.json`** (`Tokenizer::token_to_id`).
      *(2026-07-18, same run)* **Consistency validators shipped**: `check_ids_against(token_to_id)` promotes
      the config↔tokenizer cross-check to a first-class fn (every `added_tokens_decoder` id must equal the
      real tokenizer's id — resolved BOS/EOS/PAD/UNK slots are subsumed, each carries an id only because its
      content was found in the added map; returns a bounded `Vec<IdMismatch>`), and `check_eos_agrees(&[u32])`
      cross-checks `config.json`'s `eos_token_id` set against the resolved EOS id (catches the repackaging bug
      where the two files disagree on which token ends a turn). Both take plain data (closure / slice), so
      `tok_config` stays free of a models/tokenizer dependency; a loader just calls them. REAL-FILE proof on
      qwen3-0.6b: all 26 ids pass `check_ids_against`, and `config.json` eos 151645 agrees with the resolved
      `<|im_end|>`. Remaining on this item: SentencePiece `tokenizer.model` import, and *calling* these
      validators from `load_from_dir` (config-driven EOS + template-vs-renderer consistency) — split below.
      *(2026-08-21) Closed — every remaining piece it named is `[x]` below, and the whole surface was
      re-verified on real files this run rather than taken on the sub-items' word:*
      `real_tokenizer_config` (qwen3-0.6b config↔tokenizer ids agree), `real_spm` **both** legs
      (Unigram via flan-t5-small and BPE-type via tinyllama, ids byte-matching each checkpoint's own
      `tokenizer.json`), the **10-case template BYTE gate** (qwen2 / qwen3 / lfm2, plain + history +
      tools), and `imported_render` under `--features jinja-template` (the fallback renderer's output
      byte-identical to the family renderer at 142 / 748 / 324 B for qwen3, 157 / 379 B for lfm2, plus
      the no-family-renderer fallback at 57 B). Anything further on tokenizers is its own item, not
      this one.
- [ ] **The real-file gates panic on a missing env var instead of reporting a skip** — already recorded
      operationally for `parity_gguf` (its lfm2 leg has no local GGUF, so the whole binary reports
      FAILED even when every other leg passes); `imported_render` did the same thing this run, failing
      on an unset `MUMMU_LFM2_DIR` while both other legs were byte-identical. The tension is real and
      the current behaviour is the safer half of it — a gate that silently skips is a gate that does
      not exist, which is exactly how a parity suite rots. So the fix is NOT "skip quietly": make the
      missing-fixture case a distinct, *summarized* outcome — collect the unrunnable legs and print
      one "N legs skipped for missing fixtures: …" line, so the run summary distinguishes "no fixture"
      from "wrong answer" without ever letting the second hide inside the first. *(2026-08-21,
      discovered re-verifying the tokenizer gates.)*
- [x] **SentencePiece `tokenizer.model` import** — the `.model` proto tokenizer (Llama/Gemma/T5 family) that
      HF ships instead of a `tokenizer.json`; build the equivalent HF `tokenizers` pipeline (or convert), and
      byte-verify ids against a `tokenizer.json` of the same checkpoint where one exists. *(2026-07-18, split
      from the tokenizer-import item.)* *(2026-07-18 research)* Route: the HF `tokenizers` crate we already
      depend on carries a **Unigram** model (`tokenizers::models::unigram`) — a SentencePiece proto is a
      Unigram vocab + scores + a `precompiled_charsmap` normalizer, so importing it is (a) parse the protobuf
      (`google/sentencepiece`'s `ModelProto` — no serde; a tiny hand-rolled varint reader like `gguf.rs`, or
      the `prost`/`quick-protobuf` crates) into pieces+scores, (b) feed the charsmap through HF's
      **`spm_precompiled`** crate (purpose-built to use `sentencepiece`'s `precompiled_charsmap` inside
      `tokenizers`), (c) assemble a `Unigram` + `Precompiled` normalizer. `guillaume-be/rust-tokenizers` loads
      the same `.model` proto directly and is a reference. No SentencePiece checkpoint is cached locally yet,
      so this needs a fixture fetch (a small Gemma/Llama `.model` + its `tokenizer.json` for the byte-verify) —
      https://github.com/huggingface/spm_precompiled · https://github.com/guillaume-be/rust-tokenizers
      *(2026-07-30)* **Shipped exactly along the researched route, Unigram leg — and the byte gate passed
      first run.** `tokenizer::tokenizer_from_spm(path)`: a bounded hand-rolled protobuf wire reader (the
      `gguf.rs` approach — varint/length-delimited/fixed32, unknown fields skipped, 64 MiB file / 1M piece
      caps, truncation is a loud error) parses `ModelProto` pieces(+scores+types), `trainer_spec.model_type`
      /`unk_id`, and `normalizer_spec.{precompiled_charsmap, add_dummy_prefix, remove_extra_whitespaces}`;
      assembly mirrors HF's `convert_slow_tokenizer`: `Precompiled` charsmap (via the `spm_precompiled` the
      `tokenizers` dep already carries — **zero new dependencies**) + a regex `" {2,}"→" "` collapse →
      Metaspace(`▁`, Always/Never by `add_dummy_prefix`) as pre-tokenizer AND decoder → `Unigram(pieces,
      unk_id, byte_fallback = any BYTE piece)`; CONTROL/UNKNOWN pieces become special added tokens,
      USER_DEFINED plain, every added id verified post-build like the GGUF path. BPE-type protos (Llama-2
      family) are a loud not-yet-supported error (split below). Proof: 4 new unit tests over synthetic proto
      bytes (assembly + metaspace/collapse behavior, BPE/truncation/bad-unk rejection, unknown-field skip),
      and `tests/real_spm.rs` on the real **flan-t5-small** fixture (`spiece.model` vs its shipped
      `tokenizer.json`): a 10-prompt battery — whitespace runs, leading/trailing space, `™`/`½`/ligature/
      fullwidth (the charsmap leg), CJK+emoji, contractions, newlines, empty — is **byte-identical in ids
      AND decode round-trips**, and `<unk>`/`</s>`/`<pad>` resolve to the same ids. Tokens beyond the proto
      (T5's 100 `<extra_id_*>`) are sibling-metadata territory by design (`tokenizer_config.json` /
      `added_tokens_decoder`), documented on the fn.
- [x] **BPE-type SentencePiece protos** (Llama-2 family: `trainer_spec.model_type = BPE`) — the other half
      of the SPM import: same proto reader, but the pieces feed a BPE model (scores encode merge ranks)
      instead of Unigram; needs a byte-verify fixture with both files (TinyLlama ships `tokenizer.model` +
      `tokenizer.json`, non-gated). Currently a loud not-yet-supported error in `tokenizer_from_spm`.
      *(2026-07-30, split from the SentencePiece item.)* *(2026-07-30, same run) **Shipped, byte gate
      passed first run.** `tokenizer_from_spm` now dispatches on `model_type`: the BPE leg reconstructs
      the merge list from vocab + scores exactly as HF's `SentencePieceExtractor` does (every piece's
      valid splits, local `(id_l, id_r)` order, stable global sort by score DESCENDING — higher score =
      earlier merge), builds `BPE { fuse_unk, byte_fallback }`, with the Llama-family pipeline its own
      `tokenizer.json` pins: `Prepend(▁)` + `Replace(" "→"▁")` normalizers (driven by
      `add_dummy_prefix`/`escape_whitespaces`, now parsed), NO pre-tokenizer, and the
      `Replace(▁→" ")`/`ByteFallback`/`Fuse`/`Strip` decoder chain. Proof: a synthetic BPE toy proto
      whose merge chain must fire in score order (unit test, 185 total), and `tests/real_spm.rs` gains a
      TinyLlama-1.1B leg — the reconstructed 61 249-merge tokenizer is **byte-identical in ids and
      decode round-trips** to the checkpoint's shipped `tokenizer.json` across the 10-prompt battery,
      byte-fallback cases included; `<unk>`/`<s>`/`</s>` ids agree. Both SPM legs (Unigram + BPE) now
      cover the `.model`-shipping families end to end.*
- [x] **`tok_config` reads a standalone `chat_template.jinja`** — recent `transformers` `save_pretrained`
      (and the v5 tokenizer split) writes the chat template to a separate **`chat_template.jinja`** file in the
      tokenizer dir rather than the `chat_template` key of `tokenizer_config.json`; some checkpoints ship it
      *only* there (Gemma4 — transformers #45205). Mummu's `TokenizerConfig::from_dir` read the template from
      `tokenizer_config.json` alone, so for such a checkpoint `chat_template` was `None`, `tool_call_convention()`
      `None`, and the load-time convention check (the 2026-07-19 gate) silently no-op'd — a foreign-template
      mismatch went uncaught. *(2026-07-20)* **Fixed:** `from_dir` now falls back to reading
      `dir/chat_template.jinja` when the JSON key is absent (a present JSON key wins, never overridden;
      absent/non-file/empty → `None`; oversized or non-UTF-8 → a loud `ImportError::Parse`, bounded by the same
      4 MiB cap as the JSON). So `has_chat_template()`/`tool_call_convention()` — and thus the loader's
      convention gate — keep working for these checkpoints. 3 new unit tests (fallback picks up the file +
      detects its convention; JSON key wins over the file; a whitespace-only file is treated as absent) and a
      `tests/load_gate.rs` end-to-end case: a Qwen3 dir with an LFM-convention template in `chat_template.jinja`
      (no JSON key) is now rejected `Inconsistent` at load rather than passing silently. — 
      https://github.com/huggingface/transformers/issues/45205 ·
      https://huggingface.co/docs/transformers/chat_templating_writing
- [x] **Wire `tok_config` into `load_from_dir`** — have the safetensors loaders read `tokenizer_config.json`
      for the config-driven EOS/BOS ids (today each model hardcodes `EosIds`) and assert the imported
      `chat_template`'s markers are consistent with the model's byte-verified `chat` renderer, so a
      checkpoint whose template silently disagrees with our renderer fails loudly at load. *(2026-07-18,
      discovered building `tok_config`.)* The validators this needs now exist —
      `TokenizerConfig::check_eos_agrees` (config.json ↔ tokenizer_config EOS) and `check_ids_against` (vs the
      loaded tokenizer); what remains is the loader *calling* them (a behavior-affecting change — the loaders
      don't currently open the tokenizer, and a fail-loud EOS mismatch changes load semantics, so it wants a
      deliberate decision + a re-run of the real-model suite, not a drive-by).
      *(2026-07-19)* **Shipped, tokenizer-free half.** A fail-loud consistency gate now runs inside all three
      safetensors `load_from_dir`s (`qwen2`, `qwen3`, `lfm2`), right after `config.json` parses and **before**
      any weight bytes are read: `tok_config::validate_dir(dir, config_eos_ids, expected_convention)` reads the
      sibling `tokenizer_config.json` **if present** (a GGUF-derived / minimal dir has none → `Ok(None)`, no
      behavior change), a *present-but-malformed* file propagates its parse error, and a well-formed file that
      **disagrees** becomes a new loud `ImportError::Inconsistent`. Two checks, both needing no tokenizer:
      (a) `check_eos_agrees` — the resolved `tokenizer_config` EOS must be in `config.json`'s `eos_token_id`
      set (catches the repackaging bug where the two files name different turn-enders → the model never stops
      or stops wrong); (b) `TokenizerConfig::check_consistency` — if the imported template *declares* a
      tool-call convention (`tool_call_convention()` is `Some`), it must not contradict the family renderer's
      (`Hermes` for Qwen2/Qwen3, `Lfm` for LFM2.5) — catches e.g. an LFM template dropped into a Qwen dir; a
      tool-less base template declares nothing and is not forced to match. `EosIds::to_vec()` feeds the EOS
      set. Proof: 3 new `tok_config` unit tests + a `tests/load_gate.rs` that drives the **real**
      `qwen3::load_from_dir` on a temp dir (zero-byte `model.safetensors` + a mismatched
      `tokenizer_config.json`) and confirms it returns `Inconsistent` *before* touching weights, while an
      agreeing checkpoint clears the gate and fails only later on the empty weights (173 unit + 3 gate tests
      green); the real Qwen3-0.6B safetensors GPU load+decode re-passed unchanged with the gate live (the
      cached checkpoint's `tokenizer_config` EOS `<|im_end|>`→151645 agrees with `config.json` and its ChatML
      template is Hermes). What remains is split to the item below.
- [x] **Loaders open the tokenizer for `check_ids_against` + config-driven BOS** — the 2026-07-19 gate is
      tokenizer-free (it cross-checks `tokenizer_config.json` ↔ `config.json` only). The remaining half of the
      wiring needs the loader to actually *open* the HF `tokenizer.json`: run `check_ids_against(token_to_id)`
      (every added-token id vs the real tokenizer) at load, and *drive* the model's EOS/BOS ids from
      `tokenizer_config.json` instead of only cross-checking the hardcoded `EosIds`. That is a larger change —
      the loaders don't currently construct a `Tokenizer` (tokenization is caller-side by design), so it adds a
      tokenizer dependency to the load path and shifts where the source-of-truth EOS lives; wants its own
      deliberate decision + real-model re-run. *(2026-07-19, split from the wiring item above.)*
      *(2026-07-20)* **`check_ids_against` half shipped — the loaders now open the tokenizer.** New
      `tokenizer::validate_checkpoint_dir` wraps the tokenizer-free 2026-07-19 gate and, when a sibling
      `tokenizer.json` is present, loads it (the `tokenizers` crate the crate already depends on) and runs
      `TokenizerConfig::check_ids_against(|t| tok.token_to_id(t))`: every added-token id `tokenizer_config.json`
      declares must equal the real tokenizer's id, else a loud `ImportError::Inconsistent` naming the
      disagreeing tokens — fired *before* any weight bytes are read. All three safetensors loaders
      (`qwen2`/`qwen3`/`lfm2`) now call it in place of `tok_config::validate_dir`; `tok_config` stays
      tokenizer-free (the closure seam does the opening in `tokenizer.rs`). Both sibling files stay optional —
      a GGUF-derived dir (no `tokenizer.json`) skips the id check, the EOS/convention checks still run. Proof:
      `tests/load_gate.rs` gains a mismatch case (a real `tokenizer.json` built via the `tokenizers` BPE model
      declares `<|extra|>` at id 999 while the config says 6 → rejected, error names `tokenizer.json` + `999`)
      and an agree case (ids match → gate clears, load then fails on the empty weights); 5/5 load-gate tests
      green, and the real Qwen3-0.6B safetensors GPU load re-passed with the id check live (its 26 added-token
      ids all agree). **Remaining (kept `[ ]`): config-driven EOS/BOS** — driving the model's EOS/BOS *from*
      `tokenizer_config.json` rather than the hardcoded `EosIds` was deliberately NOT done here: `config.json`'s
      `eos_token_id` is already the source of truth and is now cross-checked to agree, and BOS/tokenization
      stays caller-side by design; surfacing the parsed `TokenizerConfig` on the `Loaded*` structs for a
      consumer to read is the intended shape, left to a dedicated decision.
      *(2026-07-21)* **Config-driven EOS/BOS shipped — the intended shape, exactly as scoped.**
      `validate_checkpoint_dir` already parsed and *returned* the sibling `TokenizerConfig`, but all three
      safetensors loaders discarded it; they now capture it and surface it as a new public
      `tokenizer_config: Option<TokenizerConfig>` field on `LoadedQwen2`/`LoadedQwen3`/`LoadedLfm2`. A consumer
      reads config-driven EOS/BOS/PAD straight off the loaded model (`m.tokenizer_config.as_ref().and_then(|c|
      c.eos_id())`, `.bos_id()`, `.add_bos_token`) instead of hardcoding. Deliberately *additive*: the model's
      internal `is_eos` still rides `config.json`'s `eos_token_id` (already the cross-checked source of truth per
      the 2026-07-19 gate), so decode/parity behavior is byte-unchanged; a debug-assert in each safetensors
      loader upholds the invariant that any surfaced EOS agrees with `config.json`. GGUF loads surface `None`
      (self-contained — that path reads no sibling `tokenizer_config.json`; EOS rides GGUF metadata). REAL-GPU
      proof (`tests/real_qwen3.rs`): the safetensors leg asserts the surfaced config's `eos_id()` == 151645
      (`<|im_end|>`) and agrees with `config.json`; the GGUF leg asserts `tokenizer_config.is_none()`. 176 unit
      tests + parity + budget gates unmoved (additive field, off every hot path).
- [x] **Evaluate `hf-chat-template` to render the imported `chat_template`** — Mummu's prompt wrapping is
      hardcoded, byte-verified `chat` renderers (one per family); the `hf-chat-template` crate (built on
      **minijinja** + a transformers compatibility layer) renders an arbitrary HF `chat_template` Jinja string
      **byte-identically to `transformers.apply_chat_template`**, tools included. Two payoffs to weigh: (1) a
      test that renders the *imported* template via `hf-chat-template` and asserts it byte-matches our
      hardcoded `ChatMl::{qwen2,lfm2}()` output — turning "template-vs-renderer consistency" into a real gate
      instead of a marker check; (2) a general fallback renderer for a checkpoint whose family has no
      hardcoded renderer yet (any model becomes chat-able from its own template). Gate on: it must reproduce
      the parity-committed prompts byte-for-byte before it is trusted, and it adds a minijinja dep (weigh
      against the from-scratch ethos — likely a dev-dependency for the consistency test first). *(2026-07-18
      research)* — https://docs.rs/hf-chat-template · https://github.com/mitsuhiko/minijinja
      *(2026-07-19 research)* Now concrete: `hf-chat-template` is at **0.2.0** and its `RenderInput` carries
      `tools`/`documents`/the generation-prompt flag with **tool-calls supported** (assistant `tool_calls` +
      `tool` responses), claiming byte-identical output to `transformers.apply_chat_template`. This is the
      natural upgrade to payoff (1): the 2026-07-19 gate above is the *cheap, marker-based* consistency check
      (it only asserts the template's tool-call **convention** matches the family renderer); a dev-dependency
      test that renders the **imported** template via `hf-chat-template::RenderInput` and asserts byte-equality
      with `ChatMl::{qwen2,lfm2}().render_with_tools(...)` on the parity-committed prompts would turn
      "template-vs-renderer consistency" into a true byte gate. Still gate on reproducing the committed prompts
      byte-for-byte before trusting it. — https://lib.rs/crates/hf-chat-template
      *(2026-07-22)* Crate is now at **0.2.1** (June 20, 2026 — a same-day patch over the 0.2.0 evaluated
      above; same `RenderInput` surface). Version to use when this is picked up.
      *(2026-07-23)* **Adopted as a dev-dependency; payoff (1) SHIPPED as `tests/template_gate.rs` — and it
      caught two real divergences.** The gate renders the cached Qwen3-0.6B checkpoint's own imported
      template through `hf-chat-template` 0.2.1 (default features on — real HF templates call minijinja's
      Python-compat string methods, `startswith` included) and byte-compares against `ChatMl::qwen2()`:
      **all four legs are byte-identical** — plain (142 B), multi-turn (201 B), full Hermes tools block
      (748 B), and FC history (`<tool_call>` turn + tool response, 324 B). Getting there surfaced: (a)
      `hf-chat-template` hard-requires `serde_json/preserve_order`, so as a dev-dep it silently flipped
      test builds to insertion-order JSON while production builds stayed alphabetical — prompt bytes would
      have differed between what tests verify and what consumers ship. Resolved by making `preserve_order`
      a first-class workspace feature (insertion order is what Python/transformers renders — the training
      distribution). (b) our tool JSON was serde-compact (`{"a":1}`) where transformers' `tojson` emits
      Python `json.dumps` spacing (`{"a": 1}` — the spacing models emit back in their own tool calls);
      fixed with a ~30-line `python_json` serializer (custom `serde_json::ser::Formatter`) now used for
      every prompt-JSON site (Hermes `<tools>` block, LFM `List of tools:` line, `<tool_call>` history
      blocks). Live re-proof after both changes: Qwen3-0.6B greedy-emitted a clean parseable
      `<tool_call>{"name": "get_weather", ...}</tool_call>` from the new prompt bytes on the 4070 Ti SUPER.
      Payoff (2) — a general fallback renderer for checkpoints without a hardcoded family renderer — is
      split below.
      *(2026-07-24, merged from the parallel nightly)* **Gate coverage extended beyond Qwen3**: the same
      in-process harness now byte-verifies **Qwen2.5-1.5B** (plain / tools / FC history) and **LFM2.5-1.2B**
      (plain±system, tools±system in the LFM bare-JSON convention, history think-stripping, pythonic
      `<|tool_call_start|>` + `tool` role turns — LFM's legs also exercise the standalone
      `chat_template.jinja` import fallback on the real checkpoint, whose template file was fetched into
      the local cache). Known family divergences are PINNED to their exact deltas so any other drift still
      fails: Qwen2.5's no-system branding preamble ("You are Qwen, …") vs our neutral one (with tools AND
      the plain injected default turn), Qwen3's no-system no-preamble, Qwen3's history think-stripping.
- [x] **General fallback chat renderer via `hf-chat-template`** — payoff (2) of the evaluation above: for a
      checkpoint whose family has no hardcoded `chat` renderer, render prompts from its own imported
      `chat_template` (the byte gate proved fidelity on Qwen3). Weigh promoting the dep from dev to optional
      runtime feature vs the from-scratch ethos; needs the P8/consumer-facing API decision of when to prefer
      the imported template over a family renderer. *(2026-07-23, split from the evaluation.)*
      *(2026-08-06) **Shipped as `mummu::template`, behind the non-default feature `jinja-template`.** Both
      open questions decided: **(a) the dep** is promoted from dev-only to an *optional* runtime dependency
      — same crate, same 0.2.1 the byte gate already trusts as the transformers-equivalent reference — so a
      default build still carries no Jinja engine and the from-scratch ethos holds for the zoo, while a
      consumer that must run an un-ported checkpoint opts in. **(b) the selection rule** is a value, not a
      convention: `Renderer::for_checkpoint(family: Option<ChatMl>, dir)` takes the family renderer when the
      caller has one and falls back to `ImportedTemplate` otherwise, and it deliberately does **not**
      second-guess a family renderer by reading the template (the gate pins those bytes; a checkpoint
      repackaged with a foreign template is caught at *load* by the `tokenizer.rs` consistency gate, not
      silently obeyed at render). API mirrors `ChatMl`: `render` / `render_with_tools`, plus
      `render_with_tools_json` because the `tools` shape is genuinely open — the mainstream templates unpack
      the `transformers` `{"type":"function","function":{…}}` wrapper, LFM2.5's wants the signature bare.
      Bounded + fail-loud throughout (`Absent` / `Jinja` / `TooLarge` at 8 MiB / `BadTool`; a runaway
      template trips the byte bound rather than returning an untokenizable prompt — unit-tested with a
      render bomb). The one model change: `chat::Turn` gained an additive `tool_calls: Vec<ToolCall>` field
      that `assistant_tool_calls{,_lfm}` now populate **beside** the rendered content — the family renderers
      never read it (prompt bytes unchanged by construction *and* by the gate), but the imported path passes
      calls as data so the template writes its own markers instead of inheriting Hermes' `<tool_call>`
      wrapping. Proof: 7 unit tests over a toy Jinja template (no fixture needed) + `tests/imported_render.rs`
      on real checkpoints — byte-identical to `ChatMl::qwen3()` on plain 142 B / tools 748 B / FC history
      324 B and to `ChatMl::lfm2()` on plain 157 B / tools 379 B (that leg also exercising the standalone
      `chat_template.jinja` fallback and `bos_token` injection, which the gate had to hand-inject); all 10
      template-gate legs re-passed unchanged, 209 unit tests with the feature (202 without), clippy clean in
      both configurations, and Qwen3-0.6B still greedy-emits a parseable `<tool_call>` on the 4070 Ti SUPER.*
- [x] **`ChatMl::qwen3()` with history think-stripping** — the byte gate documented that Qwen3's template
      strips `<think>…</think>` reasoning from assistant turns at/before the last user query while our
      shared `ChatMl::qwen2()` renderer re-renders history verbatim (fine for fresh prompts + tool loops,
      wrong for long multi-turn chats with a thinking Qwen3). A `qwen3()` constructor wants the LFM-style
      strip (the machinery exists — `turn_content` already does it for `Lfm`) but keyed to Qwen3's
      "at/before the last user query" rule rather than LFM's "every but the last assistant turn"; gate it
      on the template byte gate's think case flipping from documented-divergence to byte-equal.
      *(2026-07-24, found by the byte gate.)* *(2026-07-30) **Shipped, and the gate flipped** — plus the
      other pinned Qwen3 divergence for free. `ChatMl::qwen3()`: think-strip is now a per-family
      `ThinkStrip` policy on `ChatMl` (`Keep` Qwen2.5 / `PastAssistant` LFM / `BeforeLastUserQuery`
      Qwen3), implemented byte-for-byte from the template's Python chain — strip = text after the final
      `</think>` `lstrip('\n')` (newlines only, NOT LFM's full trim), "last user query" excludes
      pre-wrapped `<tool_response>` user turns, and an assistant turn AFTER the last query (mid tool
      loop) keeps its reasoning re-emitted in the normalized `<think>\n…\n</think>\n\n` shape. The
      no-system tools preamble also became per-family (`qwen2()` keeps the neutral default; `qwen3()`
      injects none, per its template). Byte gate: the think case AND the no-preamble case flipped from
      pinned-divergence to **byte-equal** (think-strip 249 B, tools-no-system 724 B, and a new
      think+tool_call normalization leg 361 B — all byte-identical vs the imported template through
      hf-chat-template; every other leg unchanged, qwen2/LFM divergences still pinned exactly). 5 new
      unit tests (181 total). REAL-GPU proof: `real_toolcall_qwen3` now renders with `qwen3()` — from
      the no-preamble prompt, Qwen3-0.6B greedy-emitted `<think>…</think>` + a clean parseable
      `<tool_call>{"name": "get_weather", …}</tool_call>` on the 4070 Ti SUPER.*
- [x] **Model registry / manifest** — a declarative `ModelSpec` (repo, architecture, weight format, dtype,
      tokenizer, chat template, size tier) + a small built-in catalog of known-good models (Qwen2.5, LFM2.5,
      MiniLM, …); adding a model = a manifest entry. *(2026-07-10) `mummu::registry`: `ModelSpec`
      (name/repo/revision/architecture/size, validated incl. traversal-safe names, serde round-trip) +
      `spec.fetch(models_root, progress)` onto the hub downloader; built-in catalog: Qwen2.5-1.5B/0.5B,
      LFM2.5-1.2B, all-MiniLM (repo ids match laurelane's validated constants); the network proof now
      fetches spec-driven. Weight-format/dtype/chat-template fields accrete as those import paths land.*
      *(2026-07-13) **Weight-format field landed**: `ModelSpec.format` (`WeightFormat::Safetensors` |
      `Gguf { file }`, serde-defaulted so old manifests still parse); GGUF specs fetch the one file via
      the resumable hub path, `gguf_path()` names where it lands, validation rejects unsafe file names.
      Catalog gains single-file Q4_K_M entries for Qwen2.5-1.5B and LFM2.5-1.2B (quarter the download of
      the safetensors). REAL-NETWORK proof (`real_hub.rs`): the LFM2.5 GGUF spec installed end-to-end —
      697 MB fetched, header parses as `lfm2` (148 tensors), tokenizer built from its metadata.*
- [x] **Import validation** — checked load + a post-import liveness smoke, with a clear error taxonomy.
      *(2026-07-17)* Two taxonomies now cover the pipeline end to end: **`ImportError`** for the file→module
      stage (missing file, parse, load, `Incomplete` with a per-tensor missing/errored diff — key mismatch
      and unsupported dtype surface here, never a silent zero-init), and a new **`SanityError`** for the
      *runtime* stage a checked load can't see — `NonFinite` (NaN/Inf logits: bad dtype or corrupt bytes
      that still deserialize to the right shape), `WrongVocab` (logits width ≠ tokenizer/config vocab), and
      `Degenerate` (spread < 1e-4: a dead/zero-init forward reported as fully applied). `import::logit_sanity`
      is the pure check (6 unit tests over the taxonomy, incl. the width-before-index-access ordering);
      `CausalLm::sanity_check(probe_ids, expected_vocab, device)` is the model-level gate an app calls right
      after `install`. On real Qwen3-0.6B it reports a healthy live distribution (spread 49.4). The
      *"first-token parity smoke against a reference"* is, for catalog models, the P7 parity gates (Qwen2 /
      Qwen3 / LFM2.5 / MiniLM — all passing); an arbitrary user import has no reference, so the liveness
      smoke is its general trust check.

### P4 — Tokenizer & chat templates *(ex-laurelane)*
- [x] HF `tokenizers` (pinned); explicit chat templates (ChatML + per-model), correct special/EOS tokens.
      *(2026-07-10) `mummu::chat`: `Turn`/`Role` + a `ChatMl` renderer with per-model constructors
      (`qwen2` plain, `lfm2` with `<|startoftext|>` BOS); byte-verified — the Qwen2 parity gate now
      renders its prompt through the template and still matches the Candle fixture and the Ollama fp16
      greedy leg exactly. EOS stays config-driven (`EosIds`); tool-use templates are the next item.*
- [x] Hermes-style tool-use chat template (the format Qwen2.5/Qwen3 ship in `tokenizer_config.json`) —
      function calling is why the apps want a local runner —
      https://qwen.readthedocs.io/en/latest/framework/function_call.html
      *(2026-07-11) `chat`: `ToolSpec` → `render_with_tools` (byte-matches the Qwen template's `# Tools`
      /`<tools>`/`<tool_call>` wording), `Turn::{assistant_tool_calls, tool_response}` (consecutive tool
      results merge into one user turn, per the template), and a bounded `parse_tool_calls` extractor
      (calls + prose, loud error taxonomy). REAL-GPU proof (`tests/real_toolcall.rs`): Qwen2.5-1.5B
      greedy-emitted `<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>`
      from a rendered prompt and the parser round-tripped it. 10 new unit tests.*
- [x] LFM2.5 bracket-notation tool-call template + parser (`<|tool_list_start|>` special tokens,
      Python-ish call syntax) — with Hermes/Qwen2.5 (0.880 agent score) done, LFM2.5-1.2B (same score,
      fastest at ~1.5 s on 2026's 21-model local tool-calling benchmark) is the other target —
      https://mikeveerman.be/blog/github-2026-02-06-tool-calling-benchmark/
      *(2026-07-12) Shipped to LFM**2.5**'s actual wire format (its `chat_template.jinja` + model card —
      NOT the gen-1 `<|tool_list_start|>` wrapping, which 2.5 dropped): tools as bare JSON on a
      `List of tools: […]` system line (no default preamble), tool results as real `tool` role turns,
      `</think>` reasoning stripped from all but the last assistant history turn, calls emitted as a
      Pythonic list in `<|tool_call_start|>…<|tool_call_end|>`. `chat`: style-split `render_with_tools`,
      `Turn::assistant_tool_calls_lfm`, and a bounded recursive-descent parser (`parse_tool_calls_lfm`,
      depth ≤ 8, ≤ 64 calls, Python AND JSON literal spellings, byte-offset error taxonomy). REAL-GPU
      proof (`tests/real_toolcall_lfm.rs`): LFM2.5-1.2B greedy-emitted exactly
      `<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>` from our rendered prompt and the
      parser round-tripped it; the Qwen2 parity gate re-passed both legs after the template refactor
      (max |Δlogit| 2.670e-5, Ollama greedy byte-identical). 16 new unit tests (109 total).*
      *(2026-07-23/24) Template-embedded tool JSON now spells `json.dumps` separators (`python_json` —
      `{"a": 1}`, not compact `{"a":1}`) in BOTH conventions, with insertion-order keys (serde_json
      `preserve_order`, a workspace feature): the P3 template byte gate proved the checkpoints' own
      templates (Jinja `tojson`) and the models' own emissions use that spelling, and the renders are
      now byte-identical to `transformers.apply_chat_template` — see the P3 gate item.*
      *(2026-07-10 research)* 2026 community numbers back the plan: Qwen3-8B keeps tool-calling score
      through Q4_K_M (0.919 quantized vs 0.933 full — quant does NOT cost tool reliability, good news for
      P9); BFCL shows a capability cliff below ~7B (Qwen3.5-9B 66.1% vs 4B 50.3%), so the zoo's
      function-calling tier should target the 7–9B class once quant lands; Hermes 4 (Qwen3-14B fine-tune)
      emits `<tool_call>` tags after an explicit reasoning step — easy to parse with the same template
      machinery — https://www.promptquorum.com/power-local-llm/best-local-models-tool-calling-2026 ·
      https://localaimaster.com/blog/best-ollama-models-for-agents

### P5 — Decode engine *(ex-laurelane)*
- [ ] **Async, multithreaded runtime — retire the fully-sync library surface** — Mummu is sync by
      construction today, deliberately and consistently: `decode::generate_loop` is a blocking driver
      that hands tokens to an `FnMut(u32) -> ControlFlow<()>` callback, `ureq` is blocking HTTP ("sync
      like the rest of the library surface", per its own `Cargo.toml` note), `backend.rs` wraps wgpu's
      async adapter enumeration in `pollster::block_on`, and `ModelSlot::with` serializes every
      inference behind a `Mutex`. The whole crate contains **zero `async fn`, zero `.await`, and one
      `thread::spawn` — in a test**. That was the right first cut; it is now the ceiling on three
      separate things (streaming ergonomics, multi-GPU, concurrent requests), so the transition is
      worth planning properly rather than bolting a runtime on.
      **Why it is a real lever here, and where it is not.** Decode on this stack is **dispatch-bound,
      not bandwidth-bound** — established three independent ways (f16 initially matching f32 exactly;
      ~114 GB/s effective against the card's ~672; a **~30 % swing from host CPU load alone** on an
      otherwise-idle GPU). The host thread submitting kernels *is* the bottleneck, so moving
      tokenization, logits readback, detokenization and the consumer's own per-token work **off the
      submit thread** attacks the measured bottleneck directly, which is unusual — most async wins are
      about hiding I/O latency, and this one is not. State the converse in the same breath so nobody
      expects magic: async makes **no single decode step faster**, and a naive multithreaded executor
      makes things *worse* by scheduling the submit thread onto whichever core is cold.
      **What the type system already permits (probed 2026-08-21, burn 0.21).** The naive expectation is
      backwards. Every model in the zoo — `Qwen2` / `Qwen3` / `Lfm2` / `Olmoe`, on both `Gpu` and `Cpu`
      — is **`Send` AND `Sync`**, and so is the KV cache (`Vec<LayerKv<Gpu>>`); a compile probe with a
      deliberate `Rc<u8>` control confirms the check is real and only the control fails. So inference
      state may cross threads freely, and **one owning worker thread per device** is available today.
      What is *not*: `burn_store::TensorSnapshot` holds an `Rc<dyn Fn() -> Result<TensorData, _>>`
      (`burn-store-0.21.0/src/tensor_snapshot.rs:53`), so the **entire import pipeline is `!Send`** and
      cannot cross a thread boundary or be held across an `.await` on a multithreaded executor. A load
      must run to completion on one thread; a public `async` load can only mean "hand the work to that
      thread and await the result". Consequence for P3: this is a constraint upstream owns, so re-check
      it at the burn 0.22 bump before designing around it.
      **Correct a stale premise first.** `cache.rs`'s header says "Burn's `Param` is not `Sync`, so the
      loaded value lives behind a `Mutex`" — the probe above says `Param` **is** `Sync` at 0.21, so the
      `Mutex` is no longer justified by the type. Serializing work on a single GPU is still a perfectly
      good *policy*, but the comment must say that instead, or the next person reads a type-level
      prohibition that does not exist and designs around a phantom.
      **The app-agnostic constraint is the main design risk.** Mummu is shared by laurelane and Nanna.
      A library that picks `tokio` and spawns its own tasks **imposes that runtime on both apps** — the
      exact app-coupling the North Star forbids, and worse than an app concept leaking in because it is
      unfixable downstream. So: return `impl Future` / `impl Stream` and **never spawn**; keep the sync
      API as the base rather than a wrapper over an async one (sync-over-async deadlocks; async-over-sync
      does not); put any runtime dependency behind a non-default feature, the `jinja-template` precedent.
      Confirm each consumer's runtime before committing to a `Stream` shape (Nanna is Tauri, i.e. tokio;
      laurelane unverified).
      **Slices, smallest first, each shippable alone:**
      (a) fix the stale `cache.rs` premise and land the `Send`/`Sync` facts as compile-time assertions,
      so a burn bump that revokes them fails the build instead of the design;
      (b) give `generate_loop` a pull-based streaming shape (an iterator/`Stream` of tokens) beside the
      `on_token` callback, adopting no runtime — pure API ergonomics, and the piece both apps touch;
      (c) **move each device onto an owning worker thread with a channel API** — the real change, and
      the same shape P6's *Multi-GPU execution* item needs, so build it once and share it;
      (d) async I/O for the P3 downloader, the one genuinely I/O-bound path, where classic async pays;
      (e) concurrent request serving / continuous batching — the only slice that raises *throughput*
      rather than moving latency around, and big enough to be its own item when (c) lands.
      **Gate:** every parity leg byte-identical, `bench/BASELINE.md` held, and specifically that
      **seeded sampling stays reproducible** — a multithreaded executor is exactly where determinism
      dies, and `real_inference`'s `qwen2_sampled_streaming_is_seeded_deterministic_and_cancellable`
      is the test that must not become flaky. *(2026-08-21, requested.)*
- [x] Per-layer KV cache (+ conv-state cache for hybrids); prompt prefilled once, then one token/step.
      *(2026-07-09) `nn::{LayerKv, ConvState}` + per-model `new_cache`/`forward(past)`; prefill+decode ≡
      full-forward proven by unit tests at block AND whole-model level, then by real GPU decode.*
- [x] On-GPU argmax (sync only the winning index); single-token decode skips the causal mask.
      *(2026-07-09) `decode::argmax_id`; `t == 1` builds no mask.*
- [x] Sampling beyond greedy (temperature / top-p); **token streaming** via a callback/channel;
      cooperative interrupt/cancellation between tokens. *(2026-07-10) `decode::{SamplerOptions,
      sample_id, Pcg32, generate_loop}` + per-model `generate(…, on_token)`: temperature/top-k/top-p over
      an O(vocab) partial select, deterministic in-house PCG32 (no rand dep), `ControlFlow` callback =
      streaming AND cancellation; greedy stays on-GPU argmax and re-passed the Qwen2 parity gate; real-GPU
      proof: seeded sampled stream replays identically and cancels at 8 tokens (10 new unit tests).*
- [x] Process-lifetime model + tokenizer cache (per backend; behind a `Mutex` since Burn `Param` isn't `Sync`).
      *(2026-07-10) `cache::ModelSlot<T>` — one static slot per (model, backend); `with(key, load, f)`
      loads once, reuses on key match, drop-then-swap on a different checkpoint dir (the P8
      active-model-switch primitive), `clear()` frees VRAM; real-GPU proof: two decodes through a static
      slot performed exactly one 3.1 GB load (6 unit tests + threaded-static test).*
- [ ] **Speculative decoding (draft-verify loop)** *(colibri parity; promotes the Qwen3.5 MTP note from P2)* —
      the decode driver is strictly one-token-per-forward; a draft-verify loop (draft k tokens cheaply,
      verify in one batched forward, accept the agreeing prefix) is the standard decode-latency lever and
      is byte-identical to greedy *by construction* — exactly the kind of speedup our parity ethos allows.
      Two draft sources, in order of reach: (a) **native MTP heads** — Qwen3.5-4B/9B ship `-MTP-GGUF`
      repos claiming ~1.5–2×, and colibri measures GLM-5.2's built-in MTP head at 2.2–2.8 accepted
      tokens/forward *end-to-end* with a disable switch (`SPEC_PIN=1`/`DRAFT=0`) — the gate discipline to
      copy: measure acceptance end-to-end, keep a kill switch, assert byte-equality vs non-speculative
      greedy; (b) a small same-tokenizer zoo model as drafter (0.5B drafts for 9B). Needs: batched-verify
      forward through the existing KV cache (rollback on reject), driver support in `generate_loop`.
      *(2026-07-30 research)* — https://github.com/JustVugg/colibri
      *(2026-08-06 research)* **Calibration that changes this item's expected value: on consumer GPUs a
      small-draft-model speculation is frequently a net LOSS, not a 1.5–2× win.** The 2026 measurements to
      plan against: a 7B target + 0.5B draft on an RTX 5060 Ti ran at **0.27×** (i.e. ~4× slower) and only
      flipped to 1.4× when the target grew to 14B — the draft's cost only amortizes when the target is
      expensive enough per token; and a public 19-configuration llama.cpp study on Qwen3.6-35B-A3B with a
      vocab-matched Qwen3.5-0.8B drafter found **no variant achieving a net speedup** on a single RTX 3090
      (ngram-cache, ngram-mod and classic draft all lost), while vLLM on the same hardware got +27.5 % —
      i.e. the engine's verify-batching quality, not the idea, decides it. Consequences for Mummu: (a)
      route (a) **native MTP heads** is the one to build — no second model to pay for; (b) route (b) small-
      model drafting must be gated on an end-to-end measurement per (target, draft, hardware) triple, never
      shipped on the literature's headline; (c) the batched-verify forward has to be genuinely batched
      through the KV cache, since that is where the engines that win differ from the ones that lose. Our
      own dispatch-bound decode makes (c) harder and the win smaller: a k-token verify is one forward
      either way, so speculation trades dispatches for compute — which is the right direction here, and
      worth re-checking after graph capture (P0) moves the dispatch baseline. —
      https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090 ·
      https://inventivehq.com/blog/llama-cpp-speculative-decoding-consumer-gpu
      *(2026-08-20, second run)* Route (a) now has a merged reference implementation to read and a
      number to aim at: llama.cpp PR **#22673** landed MTP-head support (tested on Qwen3.6-27B and
      Qwen3.6-35B-A3B, but written for any MTP model), driven by `--spec-type mtp` plus
      `--spec-draft-n-max <k>`. Reported steady-state **acceptance ~75 % at k=3 for >2x end-to-end**,
      rising past 80 % on code/math/reasoning, and the community finding that **k=2 often beats k=3**
      because acceptance falls off as the draft window widens — so `n_draft` is a tunable to measure,
      not a constant to pick. Two things to carry into our design: MTP needs no second model in VRAM
      (the heads ride the target checkpoint), which is what makes it the route worth building on a
      16 GB card; and the flag rename noted above means a reference leg should probe BOTH
      `--spec-type mtp` and `--spec-type draft-mtp` rather than assume either. —
      https://github.com/ggml-org/llama.cpp/pull/22673 ·
      https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
- [ ] **Grammar-constrained decoding** *(colibri parity)* — colibri forces structured output via `.gbnf`
      grammars (llama.cpp's GBNF convention) and even uses grammar-forced *drafts* to speed structured
      generation. Mummu's tool-calling currently *trusts* the model to emit parseable `<tool_call>` JSON
      and catches failure only in `parse_tool_calls`. A constrained-sampler stage — mask invalid next
      tokens against a grammar/JSON-schema automaton before `sample_id` — makes tool-call emission
      *guaranteed*-parseable, which is worth more to the apps (agent loops) than raw tok/s. Rust
      substrates to evaluate before hand-rolling: `llguidance` (the guidance-ai engine, token-level
      masks), GBNF-port crates. Gate: greedy path byte-unchanged when no grammar is armed; masked decode
      re-passes the FC real-GPU tests with the parser's error leg now unreachable. *(2026-07-30 research)*
      *(2026-07-30, same run)* `llguidance` evaluated concretely: **1.7.6** (June 2026), MIT, pure Rust —
      JSON Schema + Lark-variant CFGs, ~50 µs/token masks on a 128k vocab (Earley + derivative-based lazy
      lexer + a tokenizer trie), the engine OpenAI credited for Structured Outputs. Integration shape for
      our driver: build a `TokenParser`/`Constraint` from the grammar + vocabulary (the sibling
      `toktrie_hf_tokenizers` crate bridges HF `tokenizers`, which we already load), then in
      `generate_loop`: `compute_mask()` → mask the logits before `sample_id`/argmax → `commit_token()`.
      Weigh the dep tree (toktrie, derivre, rayon) against a hand-rolled JSON-schema automaton; 2026
      benchmarks note XGrammar edges it on repeated-schema caching, but llguidance's Rust-native API is
      the fit here — https://lib.rs/crates/llguidance · https://github.com/guidance-ai/llguidance
      *(2026-08-21, mistral.rs scan)* Production corroboration for the llguidance pick: mistral.rs ships
      its structured output (JSON Schema, regex, Lark CFGs) AND grammar-enforced tool calling on
      llguidance — the exact integration shape sketched above, running in the closest comparable Rust
      engine. The pick is settled; only the wiring remains. —
      https://github.com/EricLBuehler/mistral.rs
- [ ] **Sampling breadth: min-p, repetition/frequency/presence penalties, logit bias** *(mistral.rs
      parity)* — `SamplerOptions` is temperature/top-k/top-p/seed; the OpenAI-shaped requests the
      consumers will forward (and every llama.cpp / mistral.rs config in the wild) also speak min-p,
      the three penalty families, and per-token logit bias. All are host-side transforms over the
      candidate set that slot between the existing O(vocab) top-k select and `sample_id` — no new
      device code (penalties need a small recent-token ring the driver already implies). Defaults keep
      every one of them off; the gate is that an options struct with the new fields at their defaults
      produces **byte-identical** streams to today (greedy AND seeded-sampled replay), so no existing
      parity leg moves. *(2026-08-21, mistral.rs scan.)*
- [ ] **Batched forward (N sequences, one dispatch)** *(2026-10-01: the decode half done as
      `capture::generate_batch_greedy`; serve does not batch yet — see "A decode thread per GPU
      model")* *(mistral.rs parity — the honest subset)* — the
      decode driver is strictly batch-1. Full continuous batching is a serving-stack feature and stays
      a non-goal (single-user consumers, no request queue to schedule), but a fixed-N batched forward
      through the KV cache is the shared prerequisite for two things already wanted: the
      speculative-decoding **verify** step (item above — "genuinely batched through the KV cache is
      where the engines that win differ from the ones that lose") and **bulk embedding** (Nanna memory
      backfills embed texts one forward at a time today). Our dispatch-bound decode profile makes this
      unusually attractive: N sequences per dispatch amortizes exactly the cost the Performance section
      measures as dominant. Gate: batch-of-1 byte-identical to the unbatched path; batch-of-N equal to
      N independent runs. *(2026-08-21, mistral.rs scan.)*
      *(2026-10-01) The static decode step is batched by construction — every slot its own sequence
      at its own position, its own mask row and KV rows (and `DeltaNet` state) — so N prompts decode
      in one dispatch per step, captured per bucket. Gate held: each slot equal to its solo run,
      exactly in f32 (Qwen3-0.6B and Qwen3.5-2B, 96 greedy tokens), 48-token prefix in f16.
      Aggregate tokens/s at 1/2/4/8/16 slots: **2B f16 54 → 80 → 148 → 289 → 461**, 2B f32
      42 → 68 → 106 → 160 → 218, 0.6B f16 61 → 108 → 210 → 377 → 639 — the step time grows only
      1.3-1.9x across a 16x batch. Bulk embedding and speculative verify still need their own
      batched forwards (prefill-shaped, not decode-shaped).*
- [x] **A decode thread per GPU model: graphs kept across requests, concurrent requests batched**
      *(2026-10-01, done the same day)* — serve captured a fresh graph per request (~0.3-0.55 s)
      because a graph replays on its recording thread's cubecl stream and requests land on whichever
      tokio worker. Now `mummu::batch::Batcher` holds one static state with room for several
      sequences: `admit` prefills a prompt on the ordinary path and seeds it into the next slot,
      `step` advances every live one in one dispatch, and a sequence that stops leaves its slot (the
      last live one moves into it, `StaticState::move_slot`), so a step runs only the first
      `next_power_of_two(live)` slots — one graph per (slot tier, bucket), kept until the weights move
      (`set_epoch`) or the batcher is released. Per-sequence token choice is `decode::Picker`
      (`generate_loop`'s own pick, factored out: sampler, seeded RNG, the grammar constraint, the
      batch's one argmax readback as a hint). Serve's `decoder` thread owns the model slot while a
      session runs: the request that took the slot hands it over with its generation, every request
      for the same model arriving meanwhile joins between steps — including ones already queued on
      the slot, which watch for a session to start — and the slot goes back when the batch empties
      (or after 30 s of admitting, so placement maintenance is never starved). The batcher stays
      cached for the next session on the same load (120 s idle). Failures are decided on the thread
      as `serve_held` decides them. **Gates:** CPU — late arrivals, sequences stopping at different
      lengths (slot moves), a cancel, seeded sampling in a batch, all equal to their solo decodes,
      on Qwen3 and on qwen35 (whose `DeltaNet` state moves with its slot); GPU — the batch test runs
      through the `Batcher`; serve — four concurrent requests decode in one batch with text
      identical to the same four run one at a time (greedy), a JSON-constrained request and a
      seeded sampled one are identical alone and in a batch, and a client that disconnects
      mid-stream leaves the batch while the others finish unchanged. **Measured** (2B, Q8 pack,
      busy box): the second and later requests skip the capture — 12.7-12.9 ms/token against
      23.9 for the first; four concurrent 150-token requests 5.15 s against 8.85 s one after
      another (116 vs 68 tok/s). *(2026-10-02) A joiner is charged before it joins.* The request
      that took the slot had its context planned (`before_request`); a joiner's was not, and the
      batch never asks placement to move layers under it (the static step needs every layer on
      the card). So the decode thread prices each joiner: the batch's state grown to every live
      sequence's last position and the joiner's (`Batcher::charge`, from the model's own
      `static_bytes` — exactly what the batch then allocates, tested), plus the graph of a wider
      slot tier when it would need one, priced per slot from the graphs captured so far (each
      capture logs what it holds: 217 MiB per slot on the 2B — the `DeltaNet` recurrence's
      intermediates, retained by the capture's warm-ups), against placement's free bytes for the
      card. A joiner that does not fit is turned back before its first token and queues for the
      slot like any request. That pricing found the batch's real cost: one 8-slot burst held
      graphs for every tier and bucket it had passed through — 3.2 GB — and ran the card out of
      memory. Now buckets double (256, 512, 1024 … — five graphs to 4096 keys, not sixteen; the
      single-stream driver too), a batch holds one graph for tier 1 and one for the wider tier in
      use, and a shrinking batch keeps its wider tier instead of recapturing at every halving.
      Same burst: 5.8 GB held against 8.4. Verified: Qwen3-0.6B (f32 KV, 2.8 GiB per widening at
      4096 tokens) turned joiners back at 2.23 GiB free and served all six requests in turn.
      *(2026-10-08) …and for the prefill it runs on admission.* Placement's free bytes include the
      working set it held back for the request the batch started with (`W`: page-rounded prefill
      transients + ε̂), so a joiner charged for its state alone spent that room on state and then
      prefilled past the card: production's freshly restarted Bonsai 27B (36/64 layers, planned for
      a 184-token probe) admitted a 1040-token tool request at 1.87 GiB charged / 2.48 free, and
      its first chunk's card half failed to reserve a fresh 1 GiB pool page. A joiner is now
      charged its state plus its own prompt's `W` and card-layer cache
      (`placement::joiner_prefill_bytes`); that one comes to 4.7 GiB and queues for the slot,
      where `before_request` plans its context.
- [x] **Batch memory goes back to the driver** *(2026-10-01)* — after each batch shape the 2B's
      process held 4.3-6.6 GB on the card against 4.0 GB after one, although the allocator had
      returned everything: wgpu frees a dropped buffer only at its next sync. A model load in that
      window ran the card out of memory. `backend::return_memory` (cleanup + sync) is now what every
      release uses — the batcher, the capture driver, serve's evictions, the load planner's reading
      of free memory, and placement's release-before-arrival. Gate: `batch_memory_returns_to_the_driver`
      (4009 MiB after every shape, 1 to 16 slots).
- [x] **Live placement plans on settled readings** *(2026-10-02)* — the whole-system scheduler
      (2026-10-01) scaled placement rates by `sysmon`'s three-second free shares, and an improvement
      applied two layers per tick in a fixed order, every layer leaving the card first. On the
      reference box other routines take 12-15 of 16 cores and give them back every 30-60 s, so the
      best placement flipped every minute, the first step of each swap was a pure eviction (logged
      as predicted *slower* than before), and the target changed before the arrivals came: the
      production Bonsai 27B made 72 layer moves in its first 70 minutes and slid from 25 layers on
      the card to 6, re-reading ~19 GB off the array. Production was stopped. Now moves plan on
      ten minutes (`placement::SETTLE_WINDOW`): the mean slowdown each device suffered, and for an
      improvement the least room the card and the host left (`View::Settled`); a repair still answers
      the live reading, which is the out-of-memory guard. And an improvement steps by
      `joint::step` — the best set of at most two of the target's changes that fits and is faster on
      its own, so a layer leaves the card only together with what it makes room for. Repairs log
      the card's terms (K, guard, non-layer, ε̂), and a hold says which gate held it. **Measured** on
      the Bonsai 27B, 20 minutes of a 14-core load flipping every 30 s, another process taking
      1.5 GiB of VRAM for 4 of them, and three chats: the deployed build repaired on for eight
      minutes after the VRAM came back and ended at **3/64 layers** (14 layer reloads); the fixed
      build repaired 27 → 17 as the guard rose 3.09 → 5.47 GiB, held, and ten minutes after the
      card cleared stepped back to **25/64** in four steps, each predicted faster.
- [x] **The card's working set, measured instead of remembered** *(2026-10-04)* — placement held
      back a flat 5.65 GiB of the 16 GiB card for "the working set": a max over eight requests of
      what the pool kept after each one, persisted across restarts. Measured per layer on the
      Bonsai 27B, it was three things: 1.8 GiB of fragmentation (weights sliced into the pool's
      1 GiB pages, there before any request ran), prefill buffers that grow with the context, and
      pages the pool never hands back, so a short request after a long one read the long one's
      pages as its own. Now weights load as exact-size allocations (`backend::persistent`:
      residency 6.62 GiB planned, 6.50 on the card, against 8.26 and 9.79), prefill is reserved by
      context in whole pool pages (`placement::prefill_reserve`: a chunk's attention scores over
      the context and one dequantized projection, rounded to 1 GiB pages plus one — 3.0 GiB for a
      4786-token prompt, which peaked at 2.96), emptied pages go back after each request without
      reading as a co-tenant, and ε̂ keeps only the rest (0.16 GiB), under a new key so the old
      number is not read back. An idle placement keeps room for at least 4096 tokens. Two
      validations failed on the way and are the reason for the page rounding (live bytes alone ran
      a 4786-token prompt out of device memory) and the exact-size weights (a constant residual
      measured at 32 layers ran 39 out). **Validated** on the Bonsai: 31/64 layers at idle against
      25-27, 169 ms/token predicted against 209, 2.4k- and 4.8k-token prompts served without moving
      a layer, no out-of-memory.
- [x] **`think: false` turns thinking off in the prompt** *(2026-10-02)* — serve suppressed a
      thinking family's `<think>` block on the way out, so the model still reasoned and the
      reasoning still used the request's tokens: a 48-token Bonsai request came back empty, and on
      a 96-token one the previous build reported that the whole budget went to thinking. The
      Qwen3, Qwen3.5 and Qwen3.8 templates switch thinking off by closing an empty block after the
      assistant header (`enable_thinking=false`); serve now renders that (`engine::NO_THINKING`)
      whenever a request does not ask to see the thinking, and keeps the output filter for a model
      that opens a block anyway. Same 48-token request: the answer in 19 tokens.
- [x] **A model split across the card and the host batches** *(2026-10-02)* — the decode thread
      took only models wholly on the card, so production's 27Bs never batched. `StaticDecode` now
      separates `static_supported` (on the device, or partly on the host) from `static_capturable`
      (wholly there, nothing in host memory): qwen35's static state keeps one KV store per device
      and each `DeltaNet` layer's state beside its layer — on the host as the fused step's flat
      twins (`DeltaHost`), stepped by `forward_static_host`, whose projections run once for every
      slot (the packed host GEMM streams each weight once per batch) — and the step moves the
      activations where the layers change device. The batcher steps such a model op by op; a batch
      of one takes the bounded host head as the ordinary path does. Joiners are charged on the host
      too (`Batcher::charge_host`, against `MemAvailable` above the host-pressure floor). **Gates:**
      a host-only model with the fused step and a four-layer toy split across wgpu and the host
      (attention and `DeltaNet` on each side, a tied head across them) both decode every sequence of
      a continuous batch exactly as alone. **Measured** on the Bonsai 27B (Q4): with 22-23 layers on
      the card, four concurrent greedy requests finished in 84 s against 158 s one at a time, each
      text identical to its solo run (three joined the running batch, charged 0.12-0.35 GiB of the
      card each); with 27-28, a request alone decoded at 1.81 tok/s against the previous build's
      1.61 on the ordinary path (same session, interleaved).
- [ ] **In-memory prompt-prefix KV reuse** *(mistral.rs parity; the warm sibling of P9's KV-cache
      persistence)* — agent loops re-send system prompt + growing history every turn and Mummu
      re-prefills from token zero each time. Keep the last (or LRU-few) prefill's KV in the `ModelSlot`
      keyed by prompt-token prefix; on the next generate, longest-common-prefix match resumes prefill
      at the divergence point — the multi-turn case converts each turn's prefill cost from
      O(whole conversation) to O(new tokens). Same gate as persistence: a resumed decode must be
      byte-identical to the uninterrupted one (the cache-equivalence proofs already cover the
      mechanism; this is bookkeeping, not new math). And per the North Star, no knob: it is simply on
      once proven, like the KV cache itself. *(2026-08-21, mistral.rs scan.)*

### P6 — Hardware planner: precision, placement & full utilization
- [ ] The "use all the hardware" phase — inventory the machine, then pick the precision and the device placement
      that fits the model AND uses every device to the fullest.
- [x] **Precision follows the device, not the probe's noise** *(2026-10-01)* — a server started
      right after a heavy test answered every no-thinking request with an endless think block. Its
      load-time probes had met contention (card Q8 90 GB/s against a usual 309, host Q8 1.2 against
      14), Q4 measured faster, the solver put 46 of the 2B's 48 parts at Q4 — and the Q4 2B opens a
      think block when told not to. The decision then held for the model's life. Four changes: the
      card probe batches until a batch outlasts its fence ≥5 ms (a fixed 8 calls of the 2B's 40 µs
      projection timed the fence: Q8 read 90-309 GB/s load to load); the card's rates are floored at
      its memory's peak bandwidth (NVML bus width × clock — the 12 MB probe weight lives in the
      48 MB L2 and read at 1 TB/s); each model remembers the best rate every device has shown per
      level in its placement evidence (a probe is only ever slowed by what it meets), and plans from
      the better of that and the fresh probe; and a load whose probe ran slower than that best, or
      had none to compare with, re-probes each device on a schedule. The precision tolerance widened
      from 1 % to 10 % so that where two levels run within the probes' noise of each other the
      better one wins. Reproduced and fixed: after the same heavy test, a fresh server now plans
      Q8 and answers directly. *(2026-10-02) The re-probe runs on a busy machine.* It first waited
      for a quiet host (≥80 % free), and this box — other routines on 9-15 of 16 cores — never
      gave it one. What a probe needs is narrower: the card's, no co-tenant on the card and two
      idle host cores to launch from (24 spinners on 16 cores made a free card read Q8 at
      14 GB/s; a dozen busy cores do not); the host's, half the host. Each device is re-probed
      15 s after the load, then at doubling intervals up to 10 min, until two tries confirm the
      remembered best or six have run. The card probe is now captured and replayed like the
      decode it prices, its calls chained so a lazy backend cannot skip one, and capped at the
      card's peak bandwidth after the free-share scaling too (it had lifted 672 GB/s to 748). The
      host's DRAM floor is re-measured and keeps its best (measured once per process, a server
      started under a CPU hog floored every later host probe at 1.3 GB/s). Verified end to end:
      loaded under 24 spinners (card Q4 85 / Q8 69 GB/s, 43 parts at Q4), the hog ends, the card
      re-probes at Q8 485 then 552 and settles, idle improvement moves every part back to Q8, and
      the next request answers directly.
- [x] **A tied head takes its table to the card** *(2026-10-01)* — the joint solve reserved card
      room for `output.weight` only, and the token table always loaded on the host as "a gather".
      For a tied checkpoint the table IS the head: a matmul over the whole vocabulary every token.
      Measured on the 2B with all 24 layers on the card: **86 ms/token against a predicted 5.0** —
      a host read of the table per token. `placement::Live::measure` now reserves the table as the
      head when there is no `output.weight` (`head_is_table`), and the load puts the table wherever
      the head lands; residency counts it (`head_bytes_on_card`). Same session, same 200 tokens:
      **24-30 ms/token** dynamic, **13.0-13.4** with the captured step (which needs the whole model
      on one device and so only engaged after this). Still open: neither head nor table follows
      the scheduler's later moves (they stay where the load put them — 1 GB of the 2B's table on
      the card while a game holds it).
- [x] **Whole-system scheduling, stages 1-2: use only the capacity nobody else wants — and all of it**
      *(2026-10-01)*. `serve::sysmon` samples every second what OTHER processes want: host CPU from
      `/proc/stat` less `/proc/self/stat`, GPU compute from NVML utilization scaled by SM clock / max
      (`vram::Utilization::effective` — the raw busy share reads 14-18 % for the idle compositor at
      210 MHz; scaled it is ~1 %), counted only from samples with none of our device work in flight
      (`sysmon::DeviceWork`), plus `MemAvailable` and PSI. Hysteresis per resource (GPU: 60 % for 3 s
      to yield, 25 % for 15 s to take back). On top of it:
      - [x] the compute herd (the global rayon pool flex and gemm run on) is in Linux's **idle scheduling
        class** — it runs only on cycles nothing else wants, preempted at once; the Windows
        BELOW_NORMAL demotion it replaces was a no-op on Linux, and the desktop app never demoted at
        all. Measured: a 16-core throughput hog kept 593 M iter/s beside it (alone 567-585); a
        frame-paced "game" (5 ms of work per 8 ms frame on 16 threads) missed 0.1 % of frames beside
        it — its own baseline — against 0.3 % beside the old normal-priority herd, while mummu kept
        82 % of its solo embedding rate in the leftover cycles;
      - [x] placement rates are **scaled by each device's live free share** (`placement::contended`;
        time-sliced on the card, square-root on the DRAM-bound host — 4/8/16 threads read
        26.3/30/37.4 GB/s) and **probes are normalized to a free device** and **taken at working
        clocks** (a quarter second of ramp: the card probed cold at 210 MHz read 14/30 GB/s, warm
        78-319). So a busy CPU sends layers to the card, a busy GPU sends them to the host: the 2B
        went 0 → 24/24 on the card while a hog held all 16 cores;
      - [x] a co-tenant saturating the GPU **zeroes the card's capacity**: Repair moves every layer to the
        host, retrieval models leave the card, a qwen2/qwen3/lfm2 chat model (no relocation) is
        unloaded to reload on the host, and nothing new is planned onto the card. A torch matmul hog
        holding 6 GiB ran 82-84 TFLOPS throughout — its solo rate;
      - [x] **reclaim**: the tick is 2 s, the ambient guard is fed by time (2 s) with a one-minute window
        and 30 s of quiet before it shrinks (was ten minutes, fed per call), and idle improvements are
        priced over a long horizon (item above). After the GPU hog, the 2B was back to 24/24 two
        layers a tick.
- [ ] **Scheduler stage 3: one problem for every resident model.** `placement::LIVE` holds one
      model; joint's `Problem` should take every tenant's layers (chat, embedder, reranker) with a
      weight from recent demand, sharing one card capacity — which needs the pool-slack item below
      fixed first.
- [ ] **Scheduler stage 4: qwen3 joins** — packs from safetensors (`pack::import_gguf` generalized
      over a tensor source), a layered qwen3 loader with live relocation, quantized linears in the
      shared `nn` blocks (`qlinear` moved out of qwen35). Then the retrieval models and small chat
      models split across devices like the 27B and shrink to host Q4 when idle; Q8/Q4 retrieval
      quality gated against the HF fixture.
- [ ] **A yield onto a busy host is slow.** Moving the 2B's 24 layers card → host took 141.9 s while
      a hog held all 16 cores: every apply re-packs the VNNI twins of EVERY host layer
      (`warm_host_twins(lm, 0)` after `flex::registry::clear()`), on the idle-class herd. Re-pack only
      the moved layers; and when both devices are saturated and the model is idle, unloading is the
      cheaper "almost nothing" than moving.
- [ ] **A game that starts mid-generation is not seen until the generation ends.** GPU samples count
      only when none of our device work is in flight, so a long decode holds the last clean estimate.
      Per-process NVML utilization would attribute it, but inside a container NVML's pids are the
      host's. Also GPU decode crawls when the host is saturated (2B on the card: 9.6 → 2.8 tok/s
      beside a 16-core hog) — the dispatch thread is ours and normal priority, and that is the right
      side of the trade.
- [ ] **The head stays on the card under a GPU yield** — placed once at load (existing P6 item); the
      yield frees every layer but not the 0.7 GiB head.
- [ ] **The card budget counts pool bytes in use, not bytes held** — found by the retrieval tier
      (2026-10-01). `placement::free_for_new` is `capacity − in_use`: pages our pool has freed but still
      reserves read as free. They are not free to a large new allocation: with two 0.6B retrieval
      models resident (4.4 GiB of weights) the process held 7.7 GiB after `memory_cleanup`, the fit
      planner put qwen3-0.6b on the same card, and its load died reserving a 2 GiB page
      (`out of device memory`, recovery reload, measured twice on wgpu). The retrieval tier sidesteps it
      — a retrieval model only takes the card while no chat model holds it, and a chat load evicts it
      first — but the assumption is the planner's: any second tenant of our pool (the vision tower
      included) leaves slack it counts as room. Candidate fix: budget against `reserved` after a
      cleanup, or measure the slack (`reserved − in_use` post-cleanup) as a reserve like
      `VISION_RESERVE`. Gate: retrieval models resident on the card + a chat load on the same card, no
      OOM, on the 27B as well as a small model.
- [ ] **Device inventory** — enumerate every GPU (`wgpu` adapters: name, backend, VRAM) and the CPU (cores,
      RAM); a stable device set cached at startup, reported so the apps can show it in settings.
      *(2026-07-11)* Everything but true VRAM shipped: `DeviceInventory` now carries per-adapter
      `max_buffer_bytes` (the planner's hard per-tensor bound; dev box: 4 GiB Vulkan / 2 GiB DX12) and
      `CpuInfo` (logical cores + total RAM — `GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on
      Linux; dev box: 32 cores / 127 GiB). Remaining: per-adapter VRAM capacity, which wgpu does not
      expose portably — needs per-API `wgpu-hal` queries (Vulkan memory heaps / DXGI) — and a macOS RAM
      sysctl. *(2026-07-16)* **True VRAM shipped on Windows**: `GpuAdapter.vram_bytes` from a DXGI 1.1
      adapter walk (hand-bound frozen COM ABI — `windows-sys` 0.60+ dropped COM bindings and the
      `windows` crate is heavy for two vtable calls), matched to wgpu adapters by name with per-API
      decoration tolerance; wgpu still exposes nothing portable (gfx-rs/wgpu#2447 open). Dev box:
      15.7 GiB reported for the 4070 Ti SUPER on BOTH its Vulkan and DX12 rows. Remaining: Linux
      (Vulkan memory heaps), macOS (+ RAM sysctl).
- [ ] **Precision selection** — pick a per-device dtype (f64 /f32 / **f16** / int8 / int4) that fits: f16 via
      `Wgpu<half::f16, i32>`; drop to int8/int4 (P9) when f16 still won't fit. *(2026-07-11) The f16
      backend itself is now **fully validated** (all 3 claims — see the islands item below); what remains
      here is the *picking* logic, which rides the placement-plan item + P9.*
      *(2026-08-09) **The float half of the picking logic shipped: `mummu::plan`.***
      `pick_precision(&ModelShape, &DeviceBudget) -> Option<Fit>` returns the **highest** precision that
      fits one adapter, or `None` — which is the honest answer "no float tier fits; this needs
      quantization or a multi-device plan", never a silently-worse tier. `ModelShape::from_decoder`
      takes the `config.json` numbers (params, layers, kv heads, head_dim, context) and derives the KV
      geometry itself; `DeviceBudget::from_adapter` reads straight off `backend::inventory()` and
      returns `None` when `vram_bytes` is unknown (every non-Windows adapter today) rather than
      guessing; `Fit` carries the projected and usable byte counts plus `headroom_bytes()`, which is
      already the shape the `plan`/`doctor` introspection item will render. Two constants carry the
      judgement and are calibrated against `bench/BASELINE.md` rather than first principles:
      `OVERHEAD_BYTES` (1 GiB for activations/workspaces/CubeCL pools — the residual between measured
      runner VRAM and weights+KV, ~0.5–1.8 GiB depending on dtype) and `USABLE_VRAM_FRACTION` (0.75,
      because the reference box runs 3.5–6.5 GiB of desktop ambient on the same card and a plan that
      ignores it fails at load). 7 unit tests pin the decisions against real hardware and real models:
      Qwen2.5-1.5B projects 7.0 GiB f32 / 3.9 GiB f16 against the measured 8.0 / 3.6; the 15.7 GiB
      reference card gets f32 and an 8 GiB card gets f16; the dev box's own **DX12 rows (no
      `SHADER_F16`) never get an f16 plan**; a 64k context pushes a 12 GiB card from f32 down to f16;
      and OLMoE-1B-7B on a 16 GiB card returns `None`, matching what `bench/BASELINE.md` records as
      "GPU is out of reach until keep-quantized VRAM (P9)". Item stays `[ ]` for the int8/int4 tiers,
      which extend `Precision` downward once P9 lands.
- [x] **f16 mixed-precision islands** — Qwen2.5-1.5B in pure f16 NaNs out (overflow in the
      softmax/RmsNorm/logit reductions; f16 max is 65 504). Keep weights + matmuls f16 but compute the
      numerically hot reductions (attention softmax, RmsNorm accumulation, final logits) in f32, then
      re-run the f16 gate and the parity harness. *(2026-07-11) **One island sufficed**: the q·kᵀ
      attention scores overflow f16 — scores + mask + softmax now compute in f32 (per-tensor
      `cast(DType::F32)`, Burn 0.21 multi-dtype; llama.cpp pins the same matmul to f32), probs return to
      the ambient dtype; Burn's RmsNorm already reduces in f32 upstream, and the logit path needed
      nothing. The f16 gate passes all 3 claims: no crash, **6.75 GiB whole-card / ~3.6 GiB runner**
      (vs ~7.9 GiB f32), coherent greedy output ("2+2 equals 4."). Casts are no-ops on f32: the parity
      gate re-passed both legs (max |Δlogit| 2.670e-5, unchanged; Ollama greedy byte-identical), and f32
      perf *improved* (TTFT 100.5 → 88.4 ms, decode 13.3 → 14.1 tok/s). f16 benches recorded in
      `bench/BASELINE.md`: 88.0 ms TTFT, 14.1 tok/s — speed parity with f32, VRAM halved.*
      *(2026-08-06 correction)* The islands themselves are unaffected — they were validated by
      `real_f16.rs`, one dtype alias per process, genuinely f16 (no NaN, 6.75 GiB, coherent output). But
      the **"speed parity with f32" bench line above is withdrawn**: that row came from the two-alias
      bench process and was an f32 run mislabelled f16 (bisected this run — see the closed drift item in
      the perf section). Real f16 decode is 20.5 ms/token vs f32's 60.0. The same withdrawal applies to
      the SPIR-V item's "+30 % on BOTH dtypes" — only its f32 half was ever measured.
- [x] Evaluate burn-wgpu's **`spirv` compiler feature** on Vulkan (CubeCL SPIR-V backend instead of
      WGSL/naga): claims significantly faster matmul incl. TensorCores at f16 — could be the cheapest
      decode-tok/s lever on the dev GPU; gate on the parity harness + `bench/BASELINE.md` —
      https://github.com/tracel-ai/burn/blob/main/crates/burn-wgpu/README.md
      *(2026-07-12) **Adopted** (burn `vulkan` feature; runtime reports `fusion<cubecl<wgpu<spirv>>>`,
      auto-selected on Vulkan adapters only — other APIs keep WGSL, no code changes): decode
      **70.7 → 54.3 ms/token (14.1 → 18.4 tok/s, +30%)** on f32 AND f16; TTFT 88.4 → 96.7 ms (well
      under the 150 ms ceiling); VRAM peak unchanged (11.5 GiB whole-card). Parity gate byte-identical
      (max |Δlogit| 2.670e-5, Ollama greedy exact); f16 island + CPU budget gates re-passed
      (108.4 ms / 11.7 tok/s GPU gate, 13.2 tok/s CPU). `bench/BASELINE.md` re-baselined.*
- [x] **Per-device default-dtype policy when mixing precisions in one process** — Burn 0.21 resolves
      unspecified-dtype tensor creation against a per-DEVICE settings policy (`get_device_settings` /
      `set_default_dtypes`), not the backend type alias: a `GpuF16` client and a `Gpu` client sharing the
      same device inside one process flip each other's ambient float dtype. *(2026-07-23, found live)*: with
      the three `real_qwen3` GPU tests in one binary, running the f16 leg before the f32 GGUF leg made the
      GGUF load's zeros-probed `target_float` come back **F16**, so the whole f32 model loaded/ran in f16 and
      the strict f32 logits readback died `TypeMismatch("expected F16, got F32")` — deterministic
      sequentially, racy in parallel; A/B-confirmed pre-existing at f1e547a. Two mitigations landed
      (2026-07-23): every loader now takes `target_float` from the TYPE (`<B::FloatElem as Element>::dtype()`,
      never a probe tensor), and all `GpuF16` legs live in their own test binary (`real_f16.rs`) = separate
      process. What remains for the P6 planner (which will legitimately run f32 and f16 models side by side):
      decide the policy explicitly — call `set_default_dtypes` per device at model-load/planner level (or pin
      every runtime tensor creation site's dtype) so in-process mixed-precision is defined behavior, and add a
      two-alias regression test once it is.
      *(2026-07-30)* **Decided and shipped: pin every runtime creation site; the policy registry is not the
      tool.** Reading burn-backend 0.21 source settled it — `set_default_dtypes` is ONE-SHOT per device
      (`OnceLock` semantics: first tensor touch permanently locks the defaults, later calls error
      `AlreadyInitialized`), and the registry key is the *device* type, which `Gpu`/`GpuF16` share — so a
      runtime per-model policy flip is impossible by design, and pinning is the only correct shape. New
      `backend::{float_dtype, int_dtype}::<B>()` expose the TYPE-level dtypes; all 7 policy-dependent
      runtime creation sites now pass an explicit dtype (`from_data(…, (device, dtype))`): rope cos/sin
      tables, the causal mask, MiniLM's ids+mask, and the three decoders' token-id tensors (the f32-softmax
      island was already input-derived via `q.dtype()`; load paths were type-pinned 2026-07-23). Proof:
      new `tests/real_mixed_dtype.rs` (own binary — its policy pollution is the experiment) runs the
      historically poisonous order on the real GPU: an f16 Qwen3-0.6B forward locks the shared device
      policy to F16, then the f32 model in the SAME process loads, forwards with `logits.dtype() == F32`,
      survives the exact strict-f32 readback that died `TypeMismatch` on 2026-07-23, agrees with the f16
      leg on the greedy top token (151667, spreads 49.4), and greedy-decodes "2 + 2 = 4." coherently.
      Parity unchanged by construction AND by measurement: the Qwen3 GGUF-vs-llama.cpp strict leg re-passed
      bit-identically (top-5 exact in order, max |Δlogprob| 4.015608155114805e-1 unchanged, 24-token greedy
      byte-identical). The one-alias-per-process test convention stays for the OTHER suites (defense in
      depth), but is no longer load-bearing for pinned code paths.
- [ ] **Placement plan** — given model size + KV-cache + display headroom and the device set, choose a
      **fit-and-fill** plan: single GPU when it fits; **shard layers across multiple GPUs** (pipeline/
      layer-parallel over Burn's multi-device tensors — Burn gives the multi-device *primitives*, not automatic
      tensor-parallel, so we place modules on devices ourselves); **spill cold layers to CPU** (GGUF-style
      hybrid) when total VRAM is short. Largest-model-that-fits, every device busy.
      *(2026-07-24, design settled)* **Heterogeneous per-device precision comes from ONE source file —
      no new format.** The checkpoint stores weights once (bf16 safetensors, or a GGUF); each pipeline
      stage *derives* its own in-memory representation at load: cast bf16→f32 for the big GPU and
      bf16→f16 for a SHADER_F16-capable iGPU (both = the existing `CastFloatAdapter` path, quality-free
      casts), and quantize int8/int4 for the CPU stage (the P9 keep-quantized leg; naive round-to-nearest
      from bf16 is worse than a calibrated GPTQ/K-quant artifact, so prefer an on-the-fly *block-wise*
      Q4_K-style quant — llama.cpp's offline K-quants are data-free, same math). The inverse also holds
      and already runs: one Q4_K_M GGUF can serve f32/f16 stages by dequant/upcast (at Q4 quality) and
      the CPU stage keep-quantized — so "one file" is a quality-vs-disk choice (bf16 = quality-max,
      GGUF = size-min), never a format question. The only format-adjacent addition is a later
      **derived-artifact cache** (don't re-quantize 30 layers per launch): a per-user cache dir of
      ordinary safetensors/GGUF shards keyed by (source hash, dtype, layer range) — a cache, not a
      format. The real work is runtime, in dependency order: (1) test the dtype-policy hazard above
      *across* devices first — the flip is per-device, so f32-on-discrete + f16-on-iGPU in one process
      is expected to work but is exactly the unproven experiment; (2) the stage-composed model type —
      `CausalLm<B>` is generic over ONE backend, a GPU+iGPU split can stay one `Wgpu` backend with
      per-tensor dtypes (Burn 0.21 multi-dtype, the f32-softmax island already does per-tensor casts),
      but the CPU stage is a different backend *type* (`burn-flex`), so the GPU→CPU seam is a
      host-memory transfer between two backend generics; (3) activations cast at stage seams (small
      tensors, cheap); (4) per-stage KV-cache shards + the micro-batch schedule (the multi-GPU item).
      Expectation to encode in the planner: pipeline throughput = the slowest stage, so iGPU/CPU stages
      exist to make a model FIT, not to make a fitting model faster — fit-and-fill, per-device precision
      picked by what fits + what the device advertises (`inventory()` already records SHADER_F16 +
      max_buffer_bytes + true VRAM per adapter).
- [ ] **Multi-GPU execution** — run the sharded plan: per-device sub-modules, activations handed across the
      device boundary between stages, KV-cache per shard, and a micro-batch/pipeline schedule so the GPUs
      overlap rather than idle. *(Tensor-parallel within a layer is the stretch goal; layer/pipeline split is
      the tractable first cut.)*
      *(2026-09-23 research) **Burn is building this upstream, in the open, and it is worth reading
      before we build our own:** https://github.com/tracel-ai/burn/pull/5702 — "pipeline trait to
      split a model by layers across devices", opened 2026-09-16, still open, not a draft. A
      `Pipeline` trait (`forward_input` -> `forward_block` per block -> `forward_output`) plus a
      `PipelineLayout` naming each segment's submodules (because a module tree does not say what
      order forward runs in), a `PipelinePlacement` assigning a device per segment, and `place`
      forking each parameter onto its segment's device. The stated point is ours exactly — "the model
      never exists whole on one device", each stage loads straight onto its own device so an
      oversized model can load at all — and it is tested on a four-GPU box with `--features
      cuda,vulkan`. What it explicitly does NOT do, which is why it does not replace this item: no
      scheduling at all (capacity, not speed — overlap needs microbatching), no tensor parallelism,
      and **KV-cached generation does not work** because `forward_block` takes `&self` while cached
      attention wants `&mut MhaCache`. Bare tensors do not follow a module either, so tables like
      `RotaryEncoding` stay put. Decide deliberately: adopt the trait and keep our scheduling, or
      keep ours whole. Two things that DID merge and are usable the moment we are on pre.4:
      `Device::enumerate_physical() -> Vec<PhysicalGpu>` (burn #5688 — one entry per card, so a card
      reachable by both CUDA and Vulkan is listed once rather than twice; see the Device inventory
      item) and burn #5678, which fixes `CubeTensor::to_client` silently never writing the
      destination on wgpu/ROCm/Metal (it always took the collective send/recv path, which only CUDA
      implements) and leaving the scales behind on a quantized same-runtime move. That second one is
      a correctness bug in exactly the operation this item is made of.*
- [ ] **The 27B pack load is NOT I/O-bound — fix the LOADER, not the disk.** Measured 2026-09-15
      A/B'ing `mummu::diskcache` against the 193 GB qwen3.8-27b pack on the spinning array, and the
      result kills the premise the cache was reached for here:
      | run | resident | effective rate |
      |---|---:|---:|
      | baseline, no cache (HDD) | **144 s** | ~118 MB/s |
      | cache populating (HDD read + NVMe write) | 204 s | 89 MB/s |
      | cache WARM (served from NVMe) | **166 s** | ~108 MB/s |
      The warm cache is **SLOWER than the array**. It is not per-file overhead: `cat`-ing the exact
      same 849 cache files off the NVMe measures **1825 MiB/s** (14 GiB in 7 s). Two sources differing
      ~16x in bandwidth producing the same ~110 MB/s effective load rate is the signature of a
      bottleneck that is **not I/O at all** — it is the loader: dequantize, the VNNI repack (the logs
      show "lazy repack ... second 4-bit rounding" on 7 projections plus "195 host projections packed
      in 8.9 s"), and placement. So the ~144 s load has maybe 20 s of disk in it and the rest is CPU.
      Actions this implies, in order: (a) profile the load path with `mummu::prof` to split
      read / dequant / repack / place — the flame graph exists for exactly this and has never been
      pointed at load; (b) the "register the float level at load to avoid it" note the repack itself
      logs is a standing, unactioned fix that this measurement now prices; (c) only then revisit disk.
      **`diskcache` itself is not disproven** — it is disproven FOR THIS WORKLOAD. The case it was
      built for is streaming (MoE expert paging), where bytes are re-read per token instead of once
      per load; that is also the case that produced the 63 s/token Flash-Next figure. Keep it opt-in
      and measure it there. *(2026-09-15.)*
- [ ] **Preload into the NVMe tier (the half `diskcache` does not do yet).** `mummu::diskcache`
      (2026-09-15) makes NVMe a read-through cache in front of a pack on bulk storage, so the model
      no longer has to be MOVED to fast disk. It is read-through ONLY: it populates on miss and never
      prefetches. The access order is known in advance — manifest order, the same property
      `workingset` already exploits for RAM->VRAM — so preload is the natural completion:
      (a) warm the cache along manifest order at load, bounded by capacity and by how much of the
      load is still ahead; (b) for MoE, pin the routed hot set using the router's early output, which
      is the selectivity that makes streaming pay at all; (c) measure hit rate against the existing
      `stats()`/`hit_rate()` before and after, since a preloader that evicts a hot entry to stage a
      cold one is worse than no preloader. Also still open from the research: `O_DIRECT` (the OS page
      cache hurts once the model exceeds RAM) and per-session ownership of the residency pool
      (concurrent decodes sharing one streamed model corrupt each other). *(2026-09-15.)*
- [ ] **Third tier: stream weights from NVMe** *(colibri parity)* — the placement plan above stops at
      GPU→CPU-RAM spill; colibri's core result is that **disk is a usable third tier**: VRAM/RAM/NVMe as
      one hierarchy ("a JIT for weights") with a per-layer LRU residency cache, a *learned* pinned hot
      set driven by recorded routing history (`.coli_usage`), one-layer-ahead prefetch off a lookahead
      thread (71.6 % next-layer predictability measured), and an async I/O pool overlapping reads with
      compute. For dense models the payoff is modest (every layer is touched every token — streaming =
      bandwidth-bound layer paging, only worth it when RAM is also short); the real unlock is **MoE
      expert streaming** (P2 MoE item is the prerequisite), where per-token active weights are a tiny
      fraction of the total so an LRU + prefetch hides most staging latency. Mummu shape: extend
      fit-and-fill with a `Disk` placement class — keep-quantized expert blocks paged into a bounded
      RAM/VRAM pool, residency keyed by routing frequency, prefetch keyed by the router's early output.
      Gate like everything: parity unaffected by placement (colibri's own invariant — "placement only
      affects speed, never precision"), and a bench proving the streamed model beats the
      *(2026-08-20 research — read with the P2 MoE note, which carries the detail)* The colibri-shaped
      design above now has an independent implementation to measure against: llama.cpp PR #25294 does
      per-layer bounded expert-slab caching + async demand-load + hotness/LRU eviction + `O_DIRECT`, and
      reports 5.3x prefill / 2.4x decode over `mmap`+`--n-cpu-moe` at a 79 % hit rate. Two design points
      worth stealing outright when the `Disk` placement class is built: eviction on **decaying route
      hotness with an LRU tiebreak** (not plain LRU — MoE routing is skewed, and plain LRU throws away
      a hot expert after one cold burst), and **`O_DIRECT`/unbuffered reads**, because the OS page cache
      actively hurts once the model exceeds RAM. Its stated limitation is also a design constraint for
      us: single-context only — concurrent decodes sharing one streamed model corrupt each other, so the
      residency pool has to be owned per-session or locked. — https://github.com/ggml-org/llama.cpp/pull/25294
      largest-fitting resident one on task throughput. *(2026-07-30 research)* —
      https://github.com/JustVugg/colibri
      *(2026-08-03 research)* Prior art to mine when this is picked up: llama.cpp's **`--n-cpu-moe N`**
      flag (core algorithm in its PR #15077) keeps attention on-GPU and moves the first N layers'
      expert FFN weights to CPU RAM — community numbers show 12–24 GB cards running 35B-class MoE at
      50–60 tok/s, which calibrates what expert-CPU-offload alone (no NVMe tier) buys; and an open
      llama.cpp feature request (#20757) sketches the **two-tier GPU+RAM expert cache with pluggable
      eviction** — the same LRU-residency design colibri proved, upstreamed. Mummu's OLMoE port
      (2026-08-03) makes both concrete here: expert banks are single fused 3-D tensors per layer, the
      natural offload/eviction unit — https://github.com/ggml-org/llama.cpp/issues/20757 ·
      https://openclawdc.com/blog/llama-cpp-moe-offload-flags-explained/
- [ ] **Planner introspection (`plan` / `doctor`)** *(colibri parity)* — colibri ships `coli plan`
      (print the placement decision without running) and `coli doctor` (readiness checks). Mummu's
      planner should expose the same as *API*, consumer UIs render it: a `Plan` report (per-device
      layers/dtype/VRAM-projection + why) computable without loading weights, and a `doctor`-style
      preflight (weights present + hash-verified, VRAM/RAM headroom vs plan, backend/adapter features
      like SHADER_F16) with a clear error taxonomy. Cheap to build once the placement plan exists —
      it *is* the plan, printed instead of executed. *(2026-07-30 research)*
- [ ] **`[hardware]` config + overrides** — auto by default; explicit overrides (device list, per-device layer
      counts, precision, CPU-offload cap) for power users.

### P7 — Parity & performance harness *(ex-laurelane)*
- [x] Parity gate: single-forward top-k logits + a short greedy sequence must match a reference (Candle,
      or a local Ollama of the same model) — the trust gate every port passes. *(2026-07-09) Greedy leg
      exists (`tests/parity_lfm2.rs`, Ollama raw-mode temperature-0 via curl).* *(2026-07-10) Both legs
      live and passing for Qwen2.5-1.5B (`tests/parity_qwen2.rs`): logits leg vs a committed
      `tools/candle-probe` fixture, greedy leg vs Ollama fp16. LFM2.5 still lacks a same-weights
      reference (see the P2 item); candle-transformers has no LFM2, so its logits leg needs another
      route (llama.cpp logprobs, or an HF transformers dump).*
- [x] Stand up same-weights references: a Candle-based logits probe (dev-dependency or a small side
      harness, as laurelane's Qwen2 validation did) + pull `qwen2.5:1.5b-instruct-fp16` in Ollama for the
      Qwen greedy leg. *(2026-07-10) `tools/candle-probe` (out-of-workspace bin, Candle =0.9.1 CPU f32)
      prints top-k (id, logit) JSON for the fixed prompt; fixture committed under
      `crates/mummu/tests/fixtures/`; fp16 Ollama tag pulled and validated.*
- [x] LFM2.5 same-weights reference for the parity gate: no Candle port exists — candidate routes are
      llama.cpp `logprobs` on the fp16 GGUF, or a one-shot HF `transformers` logits dump matched to the
      safetensors revision. *(2026-07-16) **Shipped** exactly as researched: `tests/llama_ref` spawns a
      user-supplied `llama-server` (`MUMMU_LLAMA_SERVER` — Ollama installs bundle one, no separate
      install) on LiquidAI's official **BF16** GGUF (bit-identical to the local bf16 safetensors), RAW
      `/completion` with prompts as **token-id arrays** (no template stack, no BOS injection —
      `tokens_evaluated` is asserted) and `n_probs` top-logprobs. Both P2 legs pass — see the P2 item.* *(2026-07-11 research)* Liquid officially documents running LFM2.5-1.2B
      GGUFs under `llama-server`; its completion API returns per-token top logprobs via `n_probs`
      (temperature 0 for the greedy leg) — that plus an fp16 GGUF of the same revision is a workable
      logits leg without Python — https://docs.liquid.ai/deployment/on-device/llama-cpp ·
      https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
      *(2026-07-12 research)* Caution for that route: llama.cpp's own chat/tool layer mishandles
      LFM2.5 (issue #23838 — its parser rejects the documented `<|tool_call_start|>[…]` format), so
      drive `llama-server` in RAW completion mode (`/completion`, no chat template) and render prompts
      with our byte-verified `ChatMl::lfm2()` — never through llama.cpp's template stack —
      https://github.com/ggml-org/llama.cpp/issues/23838
      *(2026-07-13 research)* That parser bug is now FIXED upstream (PR #24178 merged ~June 2026 —
      `is_lfm2_template()` detected only the gen-1 `<|tool_list_start|>` tags); raw completion mode
      remains the right choice for the logits leg regardless (no template stack in the loop). Also:
      LiquidAI officially publishes LFM2.5-1.2B GGUFs (incl. F16) — the same-weights reference artifact
      this leg needs — https://github.com/ggml-org/llama.cpp/issues/23838
- [x] **Every gate compiles again: the burn 0.22 migration had left 35 of them behind.**
      *(2026-08-25)* `cargo check --all-targets` was **red on `main`** — the library and
      `mummu-serve` had been migrated off the 0.21 backend generic, but **every parity gate, every
      budget gate, every real-model proof, the load gate and three examples had not**. So the whole
      shipping discipline this file rests on — "parity or it didn't ship", "never ship red", the
      `bench/BASELINE.md` budgets — had been unenforceable since the migration, and nothing said so,
      because a target that does not compile reports nothing at all. Four API shifts, all mechanical
      once named: the `Gpu`/`Cpu`/`GpuF16` aliases became `Device` **values** (`backend::gpu_device()`
      / `cpu_device()`), `Tensor<B, D>` lost its backend parameter, `generate` / `first_token` /
      `sanity_check` / `warm_up` / `decode::argmax_id` became futures (gates are `#[tokio::test]`,
      the library's own idiom), and two structs had grown fields (`DeviceExpert::native_ok`,
      `TierDevice::preload_units`). Three places needed a real decision rather than a rename:
      `ModelSlot::with` takes a *sync* closure and generation is a future, so the gates that held a
      model across a decode moved to the `acquire` guard the cache already exposes for exactly this;
      criterion's closures are sync, so the bench blocks on a runtime built once per group (the wait
      measured is still the device's fence); and `gguf_store` / `compare_against_llama_cpp` now take
      the device explicitly, which is what moved the OLMoE parity leg back onto the host where its
      ~28 GB f32 build actually fits.
      **Both restored gates were then RUN on real weights**, on `--no-default-features --features
      vulkan-spirv` (see the fusion item above for why not the default set): `parity_qwen2`'s logits
      leg matches the committed Candle fixture top-5 **exactly in order** (785, 16, 32, 1249, 8420) at
      max |Δlogit| **1.0681152e-4** against a 1e-3 bound, and `parity_gguf`'s qwen3 leg matches
      llama.cpp on the identical Q4_K_M file — top-5 exact in order (151667, 151644, 151645, 99966,
      131545), the 24-token greedy sequence **byte-identical** including the `<think>` tokens, max
      |Δlogprob| **4.0152457458654034e-1** against the recorded **4.015608155114805e-1**. Those two
      agreeing to four decimals is the evidence that reading the dtype off the device changed nothing
      at F32; the fifth-decimal drift is burn 0.21 -> 0.22, not this change. 312 unit tests green.
      `parity_qwen2`'s Ollama greedy leg could not run — the `qwen2.5:1.5b-instruct-fp16` tag is not
      pulled on this machine (own `[ ]` below).
- [x] **...and the migration had silently dropped f16 — the gates that would have caught it were
      among the 35.** `backend::float_dtype()` returned the constant `DType::F32` and 28
      tensor-creation sites in the library called it, so a device configured for f16 would have been
      overridden back to f32 at every creation site. burn 0.22 keeps the element type on the device
      as a runtime setting (`Device::configure`), so the fix is to read it there:
      **`float_dtype(&device)` / `int_dtype(&device)`**, plus **`backend::gpu_device_f16()`** as the
      `GpuF16` alias's replacement. Device settings lock on first use and cannot be changed, which is
      the 0.21 one-alias-per-process rule now enforced by burn itself — `gpu_device_f16` is therefore
      idempotent within a process, and **returns an error rather than an f32 device wearing an f16
      label**, the exact shape of the 2026-07-11 mislabelling bug. The bench arm carries the same
      guard: it asserts the device's dtype against the row's name before believing a number, and runs
      the f16 arm FIRST because whichever arm runs first locks the process.
      Default behaviour is unchanged by construction (a wgpu device defaults to F32), which is what
      the re-run f32 parity numbers are evidence for.
- [x] **`cargo fmt --check` is red across the tree — ~330 hunks in ~50 files**, concentrated in the
      newest modules (`nn/moe.rs` 41, `pack.rs` 39, `mummu-serve/src/engine.rs` 45, `models/qwen35.rs`
      24). There is no `rustfmt.toml`, so this is default-rustfmt drift accumulated over many runs,
      not a house style. Deliberately NOT bundled into the 2026-08-25 migration commit — a 6 800-line
      reformat would have buried a 57-file semantic change. Land it as its OWN commit, touching
      nothing else, and then the guardrail is checkable again on every later run. *(2026-08-25.)*
      *(2026-08-28) **Done — `cargo fmt --all` on its own commit: 208 rustfmt hunks across 51 files,
      nothing else touched.** The guardrail is green again, so from this run on a red
      `cargo fmt --check` means the current change, not accumulated drift. It really was pure default
      rustfmt: `cargo check --all-targets --keep-going` and all 366 lib tests pass unchanged either
      side of it, which is the only claim a reformat is entitled to make. Still no `rustfmt.toml` and
      deliberately so — adding one would turn future drift into a house-style argument instead of a
      one-command fix.*
- [ ] **The parity and budget gates need a compile-only CI leg.** The 35-target breakage above
      survived several runs precisely because `cargo test` (which compiles only what it runs) and
      `cargo build` (default targets) both stayed green while `--all-targets` was red. A cheap
      `cargo check --all-targets --keep-going` in the run's verify step would have caught it the day
      it landed; it is now the first thing this routine runs. Worth making it a checked-in CI job so
      it does not depend on a routine remembering. *(2026-08-25.)*
- [ ] **Run every gate on BOTH feature sets — `fusion` on and off.** The 2026-08-25 parity re-run
      found the default (`fusion`) build cannot complete a single forward on burn 0.22.0-pre.2 while
      the `--no-default-features --features vulkan-spirv` build passes byte-for-byte. A gate that only
      ever runs one feature set cannot see that, and `fusion` is the set consumers get by default. The
      cheap version is a second invocation of the same gates with the flag flipped; the honest version
      records both numbers in `bench/BASELINE.md` so a divergence between them is itself a regression.
      *(2026-08-25.)*
      *(2026-08-28) **The blocker it was written about is GONE, and the divergence it feared is not
      there.** burn 0.22.0-pre.3 fixes the fusion stream-ordering panic, so the GGUF parity gate was
      run twice this run on the same binary, same fixtures, same idle card — once with the default
      feature set (`fusion`) and once `--no-default-features --features vulkan-spirv`. Both pass with
      top-5 ids exact in order and the 24-token greedy completion byte-identical to llama.cpp; the
      logprob deltas agree to four significant figures across the two sets:
      **qwen2** 2.6619045283301324e-1 (fusion) vs 2.66160628951464e-1 (spirv),
      **qwen3** 4.015074138812089e-1 vs 4.015169464318422e-1 — both within a hair of the 0.22.0-pre.2
      f32 numbers recorded above (2.6617605580289094e-1 / 4.015608155114805e-1), so the bump moved
      nothing numerically either. The item stays OPEN because this was a manual double-run of ONE
      gate: what it asks for is the second invocation wired into the routine's verify step and both
      numbers recorded in `bench/BASELINE.md`, which is still not done. Worth noting for whoever does:
      the fusion arm took 167 s against the SPIR-V arm's 43 s on a warm build — fusion's first-forward
      cost is real and belongs in the recorded numbers, not hidden in a timeout.*
      *(2026-08-28, later the same run) **Half of it is now mechanized; the other half is blocked on
      the card, not on the work.** `mummu-bench` forwards `fusion` / `vulkan-spirv` as its own
      features (default = mummu's own default, so every existing invocation builds unchanged), which
      is what makes `--no-default-features --features vulkan-spirv` reach the gates at all — before
      this they inherited mummu's defaults and the flag flip was unexpressible from that crate. And
      every GPU gate now prints the set it was COMPILED under beside its numbers
      (`[budget/fusion+vulkan-spirv] ...`, `[budget/f16/vulkan-spirv] ...`), from `cfg!` so the label
      cannot drift from the build — the same guard-class as `budget_f16.rs`'s dtype assert, and for
      the same reason: this repo has recorded a mislabeled measurement before. Both feature sets
      compile clean and the label's unit test passes under each. What is still `[ ]`: the budget rows
      themselves on the second set, which could not be measured because a warm-resident production
      model held 15296 of 16376 MiB for the rest of the run — recorded as explicitly **not measured**
      in the new `bench/BASELINE.md` feature-set table rather than left blank, since an empty cell
      reads as "unchanged".*
- [x] **The GPU perf gates need a VRAM precondition that reports a SKIP, not a block or a flake.**
      *(2026-08-28)* This run could not measure the GPU budget rows on the second feature set: the
      production `mummu-serve` on this box now keeps a 27B **warm-resident by design**, so the card
      sits at 10-15 GiB used between requests (measured mid-run: 15014/16376 MiB used, 1048 free,
      72 % util) and the f32 Qwen2.5-1.5B arm wants ~8 GiB runner / 11.5 GiB peak whole-card. That
      turns the routine's existing operational rule — "run the budget gates on a quiet machine" — from
      advice into an unsatisfiable precondition, and the failure mode is the bad one: a gate that
      waits silently is indistinguishable from a gate that passed. Every gate already knows its own
      need (`bench/BASELINE.md` records the runner and peak figures per row), and `mummu::vram`
      already reads live free VRAM through NVML, so the pieces exist: read free VRAM at gate entry,
      run when it clears the row's need, and otherwise print a summarized skip **carrying the
      reading** and return without asserting. Same class as the missing-fixture item above and the
      Ollama-tag one below — a precondition that is absent must say so in a way that cannot be read
      as either a pass or a regression. Do NOT make it wait: a blocking gate inside a 4-hour routine
      spends the run's budget on someone else's model.
      *(2026-08-28, same run) **Shipped, and proven on the busy card that motivated it.**
      `mummu_bench::gpu_has_room_for(need_mib, label)` reads live free VRAM through `mummu::vram`
      (NVML — the card's *global* free, not the per-process DXGI budget that reports plenty while
      someone else holds the card) and either returns `true` or prints one line and returns `false`,
      which the gate treats as "return without asserting". Needs are per row, taken from
      `bench/BASELINE.md` rather than guessed: **8192 MiB** for `budget.rs` (~8.0 GiB runner inside an
      11.5 GiB whole-card peak) and **3686 MiB** for `budget_f16.rs` (~3.6 inside 6.75). Fail-open by
      construction: a machine that cannot report VRAM at all gets `true`, so a box without an NVIDIA
      driver behaves exactly as it did before the check existed. The decision itself is a pure leaf
      (`fits(free, need)`) with a boundary test — inclusive at the need, exclusive one MiB below — so
      it is testable without a particular card on a particular afternoon. REAL proof, unplanned: with
      production holding the card, both gates printed
      `SKIPPED, not a regression: needs 8192 MiB of VRAM, card has 1079 MiB free (15296 of 16376 MiB
      held by every process on this machine)` and returned in **0.05 s** instead of pushing 6 GB of
      weights at a card with 1 GiB free. What is deliberately NOT done: it does not wait, and it does
      not lower the budget to fit — a gate that measures a contended card is worse than one that
      says it did not run.*
- [ ] **The Ollama greedy leg has no fixture on this machine** — `parity_qwen2`'s second leg fails
      with `model 'qwen2.5:1.5b-instruct-fp16' not found` while its logits leg passes. That is the
      missing-fixture-vs-wrong-answer confusion the P3 item above is about, hit in the field: the run
      summary says FAILED for a tag that was never pulled. Pull the tag (`ollama pull
      qwen2.5:1.5b-instruct-fp16`) or let the leg report a summarized skip — but not both silently.
      *(2026-08-25.)*
- [ ] Wire the perf suite (above) into the parity harness so a correctness *or* budget regression fails CI.

### P8 — Model management API
- [x] Download progress · disk usage · switch/remove models — an app-agnostic API the consumers' settings
      UIs call. *(laurelane has disk-usage + remove; add progress + active-model switch.)*
      *(2026-07-09) Disk usage + traversal-safe removal validation shipped as `manage` (5 unit tests).*
      *(2026-07-10) Composed into `manage::ModelManager`: catalog listing, `is_installed`,
      `install(name, on_progress)` (resumable hub fetch with per-chunk progress), traversal-safe
      `remove`, `disk_report`; active-model switch = a consumer `ModelSlot` keyed by
      `manager.model_dir(name)` (drop-then-swap + `clear()` already proven on the real GPU). 4 new
      unit tests.*

### P9 — Quantization (fit any model to the hardware)
- [ ] The VRAM lever the P6 planner pulls to make the largest useful model fit the user's actual devices.
- [ ] **Stage 3 — the native multi-precision pack + tiered multi-device MoE** *(directive 2026-08-22:
      "run any model optimally on any hardware")*. Two parts, in order:
      **(a) `.mummu` pack format.** Import converts ONCE into mummu's own artifact: a directory with
      `manifest.json` (source + sha, architecture, config, tokenizer, per-tensor role/shape/offsets)
      and one blob per precision (`q4.bin`, `q8.bin`, `f16.bin`, `f32.bin`; every tensor — and every
      MoE **expert** separately — at every level), so a device memory-maps only the precision and
      the tensors it needs, and the planner picks precision per tensor group without re-importing.
      f64 is widening, not information: weights born bf16/Q4 gain nothing from f64 storage, so f64
      is a *compute* option derived from f32 where a backend supports it — stored levels stop at f32.
      The quantized blobs carry our own layout (i8 / nibbles + f32 block-32 scales); loaders build
      backend tensors via `q_from_data` where the layout matches, else dequant→quantize per tensor.
      **(b) tiered MoE execution.** Experts as an `ExpertPool` spread across devices (CPU efficiency
      cores / performance cores / iGPU / dGPU), each shard at the precision that device runs best,
      activations crossing devices as `[tokens, hidden]` host copies per layer (a few KB per
      token); a scheduler assigns experts→(device, precision) from the P6 inventory and can
      **hot-swap** precision per expert (the pack makes every level available instantly). v1:
      static assignment by capability; v2: live re-tiering on load/latency/energy signals.
      Status *(2026-08-22)*: **(a) implemented** — `mummu::pack` (manifest + `header.gguf` +
      per-precision blobs; block-32 Q4/Q8 in burn's canonical quantized `TensorData` layout so
      loading is a copy on every backend; nibble-packed Q4 on disk; `quantize_blocks` tested
      incl. the canonical round-trip), `qwen35::{pack_actions, load_from_pack}`,
      `olmoe::{pack_actions, load_from_pack}` (experts as separate pack entries — the per-expert
      tiering hook), and mummu-serve **auto-imports on first use** (`<model dir>/pack`,
      `MUMMU_PACK=off` to disable, `MUMMU_PACK_PRECISIONS` default all four; temp-dir + rename so
      a crash never leaves a half pack) then loads from the pack at the planner's level.
      **Gated** on the 2B BF16 fixture (`tests/real_qwen35_pack.rs`): pack F32 and F16 reproduce
      the GGUF f32 logits with Δ = 0, pack Q8 ≡ streaming Q8 and pack Q4 ≡ streaming Q4 with
      Δ = 0 (same quantizer, stored once). Two importer bugs fell out of the gate: the conv
      kernel's dims order (ggml `ne` vs row-major) and burn 0.21's `TensorData::quantized`, which
      only handles 8-bit values under the default `PackedU32` store (its Q4 reader unpacks nibbles
      the constructor never packs) — the pack now builds the canonical packed-u32 + scales bytes
      itself (`pack::quantized_tensor_data`), which both flex and cubecl ingest. `examples/pack-import`
      pre-imports a GGUF (the 27B's pack is 4 levels ≈ 220 GB — 4.4 TB free on the models drive).
      **(b) implemented** — `mummu::tier` (`plan_tiers`: admission at the cheapest slot so no
      expert is silently dropped, then hottest-first promotion to faster device / higher level
      within budgets; `diff` for hot-swap lists; `smooth_hotness` EMA; 6 tests),
      `nn::{ExpertExec, DeviceExpert<B>, ExpertPool, Routing}` (router on the main backend,
      routed rows cross devices as host f32, every in-service expert runs concurrently on its
      own device, host scatter-add; hit counters; `swap` = atomic per-expert hot-swap; toy test:
      pooled ≡ local, hot-swap preserves outputs), `olmoe::{load_trunk_from_pack,
      load_expert_from_pack, pack_expert_costs, LoadedOlmoeQ::with_pool}`, and mummu-serve's
      tier runtime (`MUMMU_TIERS`, devices = CPU [Q8, Q4] + CUDA [F32, Q8, Q4] or wgpu [F32, Q8];
      budgets = backend budget minus the trunk on the main backend; re-plan after every request
      from routing hits, ≤ 16 moves per pass on a background thread; expert bytes on a backend
      are subtracted from that backend's fit budget). **Gated** on the real OLMoE-1B-7B
      (`tests/real_olmoe_tiered.rs`, 300 s, 2026-08-22): pack import 161 s (1024 experts — Q4 3.9 MB /
      Q8 7.1 MB / F32 25 MB each); all-Q8 pool ≡ same-backend Q8 with Δ = 0; the mixed plan put
      128 experts at f32 on the wgpu GPU + 586 at int8 + 310 at int4 on the CPU (5.0 GiB CPU /
      3.0 GiB GPU resident, loaded in 22 s), first token = f32's, greedy "2 + 2 equals 4." (6 tokens,
      8.0 s — host round trips + CPU dequant fallback; the speed lever is the CUDA/cubecl q_matmul
      tiers); the hit-driven re-plan promoted hot experts (561 moves), 64 hot-swapped live in 1.1 s
      (~17 ms/expert) and the model kept answering. The 27B pack: 851 tensors, 192 GiB, 19.4 min.
      **Deployed** (image rebuilt + `docker compose up -d --no-deps mummu`): the 27B answered from
      its pre-imported pack on the default path (Cpu @ Q4, 24 tokens, 19.3 min wall incl. load);
      OLMoE auto-imported in the container (529 s over the bind mount) and was placed 495 experts
      f32 on CUDA + 529 int8 on CPU — then the **Docker VM's OOM killer** took the process (46 GB
      anon RSS: the 27B still resident in the CPU slot at ~40 GiB + OLMoE trunk/experts + the
      import's dirty page cache). Fixes: the importer `sync_data`s every GiB per blob and
      `sync_all`s at the end (dirty pages no longer pile up against the process); the tier loader
      calls `ensure_host_room` (MemAvailable vs worst-case CPU tier + 6 GiB slack, evicting the CPU
      slot's other model) before placing experts; compose sets `MUMMU_GPU_BUDGET_GB=11` for the
      16 GB card shared with the desktop (lowered to 9 after the re-verified run still showed 15.6 of
      16 GiB in use). **Re-verified after the fix**: OLMoE placed 324 experts f32 + 1 int8 on CUDA
      (7.6 GiB after the trunk) + 699 int8 on the CPU, all 1024 resident in 139 s (cpu 4.61 GiB,
      cuda 7.60 GiB); first request "2+2 equals 4." (47 s incl. prefill — the host-round-trip
      expert path is correct but slow under WSL2 GPU-PV), warm request 32 tokens in 19 s
      (1.7 tok/s), background re-tier moved 16 experts in 6.6 s with 390 queued for later requests.
      Next perf lever: batch a device's in-service experts into one dispatch and keep activations
      on-device when the expert's device is the main backend (no host hop), then the CUDA q_matmul
      int8/int4 tiers.
      **(c) dense models as clusters — implemented and gated (2026-08-22).** `mummu::partition`:
      MoEfication-style *parameter* clustering (balanced k-means on each neuron's gate‖up vector
      under a deterministic JL projection — no calibration data, so it runs on import for any
      size) permutes every layer's FFN intermediate dim so clusters are contiguous and rewrites
      gate/up/down **in place at every stored level** (same bytes, same names: the dense loader is
      unchanged, nothing is duplicated); crash-safe per layer via a journal with pre-rewrite
      fingerprints. `Pack::{tensor_cols, tensor_rows}` slice clusters straight from the quantized
      bytes (block-aligned, no re-quantization); `qwen35::{load_from_pack_partitioned,
      load_ffn_clusters, ffn_names}`; `LoadedQwen35::{with_ffn_pool, with_ffn_skip}`; the layer
      forward = local slab (typed, on the main device) + `ExpertPool::run_dense` (remote clusters,
      host f32, concurrent), exact when everything runs. **Skipping** (stage "MoE-fy for real") is
      a training-free gate-energy router: clusters whose `Σ silu(x·g)²` falls below `tau` × the
      row's total energy are not computed — opt-in only, behind a measured skip table
      (`examples/pack-calibrate`: hotness prior + tau → max |Δ log-prob| / argmax agreement /
      kept fraction, written into the manifest) and `MUMMU_FFN_SKIP_TOLERANCE`. Serve: qwen35
      packs are partitioned on import / first load (`ensure_partition`), `build_partitioned_qwen35`
      plans clusters per-cluster with the calibrated hotness (main device's ladder pinned to the
      trunk level), keeps ≥1 local cluster per layer, then **groups the remote clusters by device**
      into one executor per (layer, device) — in exact mode every cluster runs, so this is one
      matmul per device per layer, not one per cluster (the 27B: ~128 grouped executors, not 2048).
      Placement is static (all clusters always run), so there is no runtime re-tier for dense; the
      fit planner fits only the **trunk** on the preferred backend when units tier out
      (`pack_trunk_bytes`). **GPU tiers are F32/Q8 only** — burn 0.21's CUDA `q_matmul` panics in
      autotune on the pooled f32-input × Q4-weight matmul (`Cast element count must match`) and
      returns garbage, the same GPU-Q4 breakage the wgpu path already refuses; Q4 units run on the
      CPU (flex dequant fallback, correct). Verified in the container: the 27B partitions (64×32
      clusters, 45 min once), the trunk lands on CPU@Q8 (the 27B trunk > the 9 GiB GPU budget),
      FFN clusters group to ~128 executors and load in 837 s (8.7 GiB on CUDA); with the Q4-on-GPU
      fix the mixed CPU-trunk / GPU-cluster plan is exact. Throughput is CPU-trunk bound (~100 s/tok
      for the 65-layer DeltaNet on flex) — the trunk-on-GPU lever needs the trunk to fit VRAM.
      **RUNNING (2026-08-23, commit aacca4e):** the dense 27B now generates coherently through the
      tiered path in the container — trunk on CPU@f32, 1793 FFN clusters on CUDA @ Q4 (8.72 GiB),
      255 on CPU; "2+2 equals…" with a correct `<think>` trace, no panic, no OOM (~29 s/tok,
      CPU-trunk + host-hop bound). Three fixes closed the gap that the 2026-08-22 runs hit: (1)
      `nn::compute_weight` dequantizes a pooled expert's quantized weight **on-device** before the
      matmul — burn 0.21's CUDA `q_matmul` panics on the f32-input × quantized-weight path ("Cast
      element count must match") and wgpu computes it wrong, so we never take it, and storage stays
      Q4 (the GPU holds ~4× more clusters than at F32, which is what makes the model fit VRAM
      instead of spilling to CPU RAM and OOMing); (2) Q4 re-enabled on the CUDA ladder — at F32-only
      the GPU held too few clusters and the planner spilled the model onto the CPU until admission
      failed loudly ("expert N fits no device"); (3) `run_dense` runs a layer's executors
      **sequentially** on the calling thread — a spawned thread makes cubecl-cuda open a new CUDA
      stream/client with its own VRAM pool, and 64 layers of that exhausted the card
      (CUDA_ERROR_OUT_OF_MEMORY "Can create a new stream"). Follow-up perf levers: trunk-on-GPU
      (needs the trunk to fit VRAM), batch grouped clusters, keep activations on-device.
      **MEASURED 6.2x (2026-08-23)**: 29.7 s/tok in the container -> 10.4 cold -> **4.8 s/tok
      warm** running natively on the host, same weights, same correct output. Three causes,
      separated by the cold/warm pair: (1) the container had **no persistent autotune cache at
      all** — CubeCL walks up from CWD (`/` in a runtime image) and defaults its root to the
      Cargo `target/` tree, so every start re-tuned; fixed by shipping `/cubecl.toml` pointing
      at the `/models` bind mount, and the cold->warm gap (10.4 -> 4.8) is that cost amortized
      over 24 tokens. (2) no WSL2 GPU-PV natively. (3) a 45 GiB host budget instead of ~19
      changes placement (1469 CPU clusters at F32 + 579 on GPU at mixed Q8/F32). The native
      server also enumerates the AMD iGPU, invisible inside the container — the iGPU tier is
      only reachable off Docker. **Correction to an earlier entry**: the "GPU is ~25x slower for
      decode (96 ms vs 3.9 ms)" measurement was a COLD autotune cache — autotune running inside
      the timing loop, not throughput. Warm it is 2.5-3.3 ms, on par with the CPU and
      launch-latency bound (44 MB in 2.5 ms), so it amortizes as work per launch grows. Warm
      every probe before believing a number (`examples/sync-probe.rs`).
      Gate on the 2B (`tests/real_qwen35_partition.rs`, 186 s): partition
      61 s (24 layers × 32 clusters of 192 neurons); dense(partitioned) vs dense(original)
      Δ = 2.8e-5; half the clusters remote at f32 Δ = 3.1e-5 (exact up to summation order);
      f32-local / int8-remote Δ = 0.149 logit, same first token, correct answer; skip tau=0.02
      Δ = 4.8 logits on the 2B (SwiGLU is not sparse — skipping is a real trade, which is why it
      is opt-in and measured). `examples/{pack-partition, pack-calibrate}`; `pack-import`
      partitions qwen35 packs automatically. Scope notes: the 27B (`Qwen3.8-27B`) is **dense** (65 layers, no expert
      tensors) — it benefits from the pack's per-tensor level choice, not the expert pool; dense
      multi-device tiering = layer-wise placement with per-device caches (next). CPU core classes
      (efficiency vs performance) are one `Cpu` tier until burn-flex can pin threads; f64 compute
      tiers need an f64-typed backend instance (not wired). Device list comes from the serve
      backends in use, not yet the P6 inventory (iGPU as a separate wgpu adapter).
- [x] **Stage 1 — keep-quantized weights on the single path** *(2026-08-21)*. `mummu::quant`:
      `QuantPolicy::{Off, Q8, Q4}` (burn `Q8S`/`Q4S`, block-32 scales, `MUMMU_QUANT` env), applied by
      the new **streaming GGUF importer** (`qwen35::load_from_gguf_quantized` — one tensor at a time:
      dequant whatever the source stored → device → **re-quantize** → assign; peak = model + one f32
      tensor, never the 109 GB whole-model blob). The SAME modules and forward serve both precisions:
      a quantized `Param` executes through the backend's `q_matmul` (burn-cubecl runs the mixed
      float×quantized matmul natively; flex falls back to per-op dequantize). Embeddings/norms/convs
      stay float deliberately (no `q_select` kernel; precision anchors). **Measured** (`quant-probe`
      example, 2048² matmul): Q8S correct on flex CPU + wgpu + CUDA (~0.04% err); Q4S correct on CPU
      + CUDA (~0.8%) but **wgpu's Q4 kernel returns garbage (~98%)** — consumers refuse Q4-on-wgpu
      loudly (upstream issue to file). Gates: parity_qwen35 re-passed BYTE-IDENTICAL over the
      streaming loader (same 5.02e-2 Δlogprob, same greedy bytes), and the Q8 2B answers the smoke
      correctly with its first-token argmax equal to f32's (real_qwen35). **The 27B tier RAN**
      *(2026-08-21)*: Qwen3.8-27B UD-Q4_K_S → streaming import + Q4 re-quantize in **445.5 s**,
      ~33.7 GB resident (vs ~109 GB f32 — impossible), 24 correct greedy think-stream tokens on
      flex CPU at **73.5 s/token** (the fallback re-dequantizes every weight per matmul — the
      LlamaWeb-style in-kernel path is the throughput follow-up; cubecl's native `q_matmul` already
      does this on CUDA, where the 27B is VRAM-bound instead: ~18 GB > 16 GB). Two burn 0.21 bugs
      found and worked around en route: (a) `Linear::forward`'s weight unsqueeze reshapes packed
      quantized storage and crashes (flex AND wgpu) — qwen35 routes every projection through a
      `qlinear` helper that flattens the FLOAT input instead; (b) block-level `compute_range`
      crashes on rows not divisible by the block width — `QuantPolicy::eligible` now requires
      `dims[1] % 32 == 0` (the 27B's 48-wide β/α projections stay float).
      *(2026-08-22)* **Stage 2 — the default path + MoE.** mummu-serve gained a **fit planner**
      (P6-lite): per request it estimates resident bytes from the GGUF header under each policy
      and picks the first `(backend, quant)` that fits — preferred backend first with the
      `MUMMU_QUANT` ladder Off→Q8→Q4, then the CPU (budget = min(3/4 total, 85% MemAvailable) —
      a shared VM's total lies, learned when a Q8-27B plan wiped the 40-GB-free Docker VM), never
      Q4-on-wgpu; logs every fit check. So `qwen3.8-27b-ud-q4ks` is an ordinary catalog entry
      now: installed in the container's models dir, it plans `Cpu @ Q4` while the 2B stays on
      CUDA f32 — **verified end to end in the deployed container** (2026-08-22): the planner's
      fit log (Cuda@Off 142 GiB … Cpu@Q4 35 GiB vs 42 GiB budget), ~33 GB RSS during import,
      8 streamed tokens through `/api/chat` in 472 s (≈59 s/token on the 12-core VM — the
      flex dequant-fallback bound; the in-kernel path is the throughput follow-up). **MoE:** `nn::SparseMoePerExpert` — experts as independent weight triples,
      each **quantized separately** (own block scales), **routed** compute so only the top-k are
      in service per token (host readback of `[tokens, k]` routing ids; `select` →
      three 2-D matmuls → `select_assign(Add)`), proven EXACTLY equal to the dense-mask path in
      `nn::moe` tests; `olmoe::load_from_gguf_quantized` streams each fused bank once and splits
      it into its 64 members (`LoadedOlmoeQ`, a separate struct so the parity-proven fused path
      is untouched; attention/router/embed/head stay float). **Real-weights gate green**
      (`tests/real_olmoe_quant.rs`, OLMoE-1B-7B Q4_K_M → per-expert Q8 on flex CPU): first-token
      argmax identical to the fused f32 model, greedy answer "2 + 2 equals 4." (234 s incl. both
      loads). Remaining: N-resident expert
      **paging** to disk (needs a fetch-on-demand store; all experts resident-quantized already
      fit everywhere OLMoE runs), other families onto the streaming path, GPTQ/AWQ, the three
      upstream burn reports (wgpu Q4 kernel, packed-weight reshape, block-range on non-divisible
      rows).
- [ ] **Burn-native quant** — Burn's `Quantizer` int8 / int4 (block-wise, ~4–8× weight reduction) on the wgpu
      + CPU paths; quantize on import or on the fly, keyed to the fit target from P6.
- [ ] **Import pre-quantized** — run **GGUF K-quants** (Q2_K–Q8_0, per-layer precision) and **GPTQ / AWQ** int4
      layouts directly (dequant to the compute dtype, or a keep-quantized matmul where the kernel exists), so a
      model already quantized on the Hub loads as-is. *(2026-07-13) The dequant-to-f32 leg of the GGUF
      path shipped in P3 (`load_from_gguf` — every storage dtype); what remains here is **keep-quantized
      in VRAM**, which is the actual fit lever (Q4_K_M currently dequants to the same f32 footprint).*
- [ ] **Steal LlamaWeb's kernel split for the keep-quantized path** — a 2026 paper (LlamaWeb) does
      exactly the P9 target on **WebGPU** (our wgpu substrate) and reports the design that worked:
      keep every format as flat `u32` buffers in VRAM and dequantize *in-kernel*, but split by op —
      matmul/prefill dequants a tile into **shared memory** and reuses it across outputs, while the
      matvec that dominates decode (they measure **80–90 %** of decode time) dequants **straight into
      registers**. One format-agnostic representation carried 21 quant formats without per-format
      kernels. Results: peak memory **−29–33 %** and decode throughput **+45–69 %** vs WebLLM /
      Transformers.js, though prefill lost 21–51 %. Two things to weigh against our own numbers before
      adopting: (a) they conclude decode is **bandwidth**-bound (f16 → q8_0 bought 20–53 %), which is
      the *opposite* of what our f16-exactly-matches-f32 measurement says about our path — so the win
      here may be VRAM-only for us until the dispatch gap closes; (b) their gains lean on subgroup
      matrix ops where available, with portable fallbacks. — https://arxiv.org/html/2605.20706v1
      *(2026-07-16 research)*
      *(2026-08-06 research)* Corroborated from the CUDA side, which matters because it means the design is
      the *general* answer and not a WebGPU workaround: production int4 kernels (Marlin and descendants)
      fuse dequantization into the matmul so the int4 values unpack to f16 **in the register file**, never
      materializing a full-size intermediate — the same "straight into registers" split LlamaWeb measured
      for the decode matvec. Also worth copying from LlamaWeb is its *interface*: a new quantization scheme
      is an **unpacker + a dequant routine**, and every downstream kernel (matmul, attention) stays
      format-agnostic — the shape that let one representation carry 21 formats, and the natural fit for our
      GGUF reader, which already parses every K-quant block layout structurally. One caveat sharpens with
      this run's numbers: LlamaWeb's headline decode win came from being bandwidth-bound, and our f32 path
      is not — but our **f16** path now decodes 2.9× faster than f32, so measure the keep-quantized win
      against f16, not f32, or it will look better than it is. —
      https://www.tensortonic.com/llm-internals/quantization
      *(2026-08-09 research)* Third independent corroboration, this time from a shipped WebGPU product
      rather than a paper: PrismML's 1-bit 27B WebGPU runner describes the same split — hand-written
      WGSL matmul kernels with **fused dequantization in shared memory, weights never materialized as
      fp16 in VRAM**. Three sources (LlamaWeb on WebGPU, Marlin-class CUDA int4 kernels, this) now
      agree on the same shape, so the design question for our P9 kernel is settled and only the
      *substrate* choice is open (hand-written CubeCL kernel vs the CubeCL quantization primitives in
      the item below). Also worth watching for the KV half above: llama.cpp's TurboQuant discussion
      (#20969) is the current state of extreme KV-cache quantization —
      https://essamamdani.com/blog/prismml-bonsai-27b-1-bit-27b-model-runs-phone-webgpu-july-2026 ·
      https://github.com/ggml-org/llama.cpp/discussions/20969
- [ ] Evaluate **CubeCL's quantization primitives** for the keep-quantized matmul: recent CubeCL ships
      block-scaled MMA, global quantization for matmul, quantized tensor views, and FP4/FP2 formats —
      the kernel substrate a Q4-weights × f16-activations decode path would ride (vs hand-writing a
      dequant-fused kernel); gate any adoption on the parity harness + `bench/BASELINE.md` —
      https://github.com/tracel-ai/cubecl/releases · https://burn.dev/blog/release-0.21.0/
      *(2026-09-23 research) The kernels moved OUT of cubecl into `tracel-ai/cubek` (burn pins
      `cubek = "=0.3.0-pre.4"`), and the design doc there —
      https://github.com/tracel-ai/cubek/blob/main/QUANT_PLAN.md — describes almost exactly the shape
      our packed path wants, so re-read this item against it rather than against the cubecl notes.
      The premise is "scales are an operand, folding them in is a verb": instead of a quantization
      *scheme* attached to a tensor, you bind values and scales as separate tiles and call
      `c.mm_scaled(&w, &x, &s, Semiring::SUM_PROD)`. Landed per the doc: coarse scale operands by
      rational projection (`PhysicalAxisMap::of(K).over(block)` is literally block-wise scaling,
      proven at block-equal, finer and coarser cuts), f16 scales on either operand with the side
      inferred from the scales' own axes, and `TileSpec::packed(field)` — packed values with NO
      scheme, served through `PackedView` — with the note that "the q4 kernel the plan was blocked on
      now runs end to end" via `w.tile_packed()` + a scales tensor + `mm_scaled`. Caveat that decides
      whether it is usable here: **Q4S/Q2S need a device whose vector width reaches the packing
      factor; Q8S runs everywhere.** Also in cubecl pre.4: a **`dp4a` intrinsic** (packed int8x4
      dot-and-accumulate — CUDA `__dp4a`, Vulkan/SPIR-V `OpSDot`+add, polyfill elsewhere), added
      explicitly for Q8 MMVQ, which is the same shape as our VNNI host kernel but on the card.
      Sourcing caveat: most cubek PRs have empty bodies and QUANT_PLAN.md is an in-repo design doc,
      not a release note — treat it as intent, and one of its sections is already marked superseded.
      All of this is gated behind the pre.4 port (see the P0 migration item); none of it is reachable
      on pre.3.*
- [ ] **KV-cache quantization (FP8/e4m3)** — quantize the KV cache (and optionally the QK/ScoreV attention
      matmuls) to 8-bit, halving per-token cache footprint — the *other* VRAM lever besides weights, and the
      one that grows with context length. vLLM shipped exactly this (April 2026) and published the lessons
      that transfer: uncalibrated per-head e4m3 scales recover 97%+ on reasoning tasks and 94–98% AUC at
      1M-token contexts; **two-level accumulation is critical** (intermediate f32 writes on long contexts —
      the same failure our f32-softmax island guards); layer-selective beats uniform (sliding-window layers
      pay overhead for no benefit); head_dim 256 loses at prefill (~1.6× register pressure) while 64/128 win.
      For Mummu: our KV cache is f16 on `GpuF16` — an e4m3-quantized cache would halve it again; gate on the
      parity harness + budgets like every numeric change. — https://vllm.ai/blog/2026-04-22-fp8-kvcache
      *(2026-07-24 research)*
- [ ] **KV-cache persistence (warm session reopen)** *(colibri parity)* — colibri persists compressed KV
      state to disk (`.coli_kv`) so reopening a conversation skips the whole prefill; its 57× compression
      comes from MLA, which is architecture-specific (DeepSeek-family latent attention — not our GQA
      models), but the *persistence* transfers as-is and compounds with the FP8 item above (an e4m3
      cache is already half the bytes to write/read). Mummu shape: serialize the per-layer KV (+
      conv-state for hybrids) cache keyed by (model id + revision, dtype, prompt-prefix token hash);
      on reopen, load + verify the key and resume decode at the suffix. For the apps this converts
      long-system-prompt agent restarts from a full prefill (~100 ms/KB-of-prompt and growing with
      context) into a file read. Gate: a resumed decode must be byte-identical to the uninterrupted
      one (the cache-equivalence proofs extend naturally to a serialize/deserialize round-trip).
      *(2026-07-30 research)* — https://github.com/JustVugg/colibri
- [ ] **Auto-quantize-to-fit** — the planner picks the *highest* precision that fits the detected VRAM
      (f16 → int8 → int4), reports the quality/size trade, and never silently ships a worse tier than asked.

### P10 — Training & adapters
- [ ] *(2026-08-21, fleshed out by the mistral.rs scan — was one line.)*
- [ ] **LoRA adapter inference** *(mistral.rs parity)* — load a HF PEFT adapter
      (`adapter_config.json` + `adapter_model.safetensors`) onto a zoo model. Two application modes,
      both wanted: **merge-on-load** (W ← W + (α/r)·B·A at import — zero per-token cost; the default
      "no config" path) and **unmerged** (keep A/B beside the base matmul — a small per-token cost
      that buys instant swap, and it is the representation the fine-tune loop below trains in). Gate:
      merged-load logits byte-identical to a reference `peft` `merge_and_unload` export of the same
      adapter; unmerged ≡ merged to summation-order tolerance.
- [ ] **Adapter hot-swap** *(mistral.rs parity)* — mistral.rs loads/unloads named adapters at runtime
      and routes per-request without dropping the base model. The Mummu shape already exists:
      `ModelSlot`'s drop-then-swap generalizes to swapping only the delta while the base weights stay
      resident — unmerged adapters swap by tensor replacement, merged ones pay a re-merge. Per the
      North Star this is a library call (`with_adapter`), not a server route; per-request LoRA
      *serving* stays consumer glue.
- [ ] On-device fine-tune loop (Burn supports training) — learn-by-format / personalization
      on-device, producing exactly the PEFT-shaped artifacts the two items above consume.

### P11 — Vision & OCR (retire Candle)
- [ ] Port a vision/OCR model (DeepSeek-OCR — currently Candle in laurelane, `physics515/deepseek-ocr.rs`)
      to Burn on the same runner, so Candle can be dropped from consumers entirely.
- [ ] **Qwen3.5-4B is multimodal** — `unsloth/Qwen3.5-4B-GGUF` ships an `mmproj-BF16.gguf` (a CLIP-style
      vision projector) beside the text GGUF, and its text tower is the **`qwen3` dense arch Mummu now
      runs + parity-verifies**. That makes it a strong second vision candidate whose LLM half is already
      done: a P11 port would be the mmproj vision encoder + the projector, feeding embeddings into the
      existing Qwen3 decoder — far less new surface than a from-scratch OCR model. Weigh against
      DeepSeek-OCR once the P3 GGUF-mmproj parse + a vision block land. *(2026-07-17 research)*

## Colibri parity scan *(2026-07-30)*

- [x] [colibri](https://github.com/JustVugg/colibri) is a pure-C, zero-dependency inference engine whose thesis
      is running frontier **MoE** models (GLM-5.2 744B-A40B reference; Kimi K3 2.8T) on consumer hardware by
      treating VRAM/RAM/**NVMe** as one memory hierarchy — int4 dense parts resident, routed experts streamed
      from disk behind an LRU + learned hot-pinning + one-ahead prefetch. Same North-Star hardware class as
      Mummu (a 128 GB box with one consumer GPU), opposite bet: Mummu shrinks the model to fit the fast tiers
      (quantize-to-fit), colibri keeps the model huge and moves the working set. The scan spawned one item per
      gap, each gated by the usual parity + budget discipline:

- [x] **P2 — first MoE architecture** (OLMoE-7B-A1B / Qwen3-30B-A3B): router + expert blocks + GGUF expert
      tensors; the prerequisite for everything expert-shaped. **Closed 2026-08-03** — OLMoE-1B-7B ported and
      parity-verified vs llama.cpp; the expert-streaming and routed-compute items below now have their
      architecture.
- [x] **P5 — speculative decoding** (MTP heads / small-model drafts, the plain output up to near ties that a wider pass rounds the other way) and
      **grammar-constrained decoding** (guaranteed-parseable tool calls — worth more to the apps than tok/s).
- [x] **P6 — NVMe as a third placement tier** (expert streaming; the headline feature) and **planner
      introspection** (`plan`/`doctor` as API).
- [x] **P9 — KV-cache persistence** (warm conversation reopen; MLA's 57× is architecture-specific, the
      persistence isn't).

- [x] **Already at or past parity:** token-exact validation (our P7 gates are the same discipline, run per
      port), quantized import (P3 GGUF dequant covers colibri's int4 tier; keep-quantized is the open P9 half
      on both sides' terms), CPU path (burn-flex ≈ their OpenMP), model-format-agnostic loading (P3 is
      data-driven by design). **Non-goals, deliberately:** the `serve`/`chat`/`web` surfaces (OpenAI-compatible
      server, TUI, dashboard, Tauri wrapper) are consumer glue per the contract below — Nanna/laurelane own the
      app surface, Mummu stays the library; and no C rewrite — parity here means *capabilities on Burn*, never
      a second runtime. Dual-SSD mirroring, `O_DIRECT`, and NUMA interleave are streaming-tier tuning knobs to
      revisit only if/when the P6 disk tier exists and measures I/O-bound.

## mistral.rs parity scan *(2026-08-21)*

- [x] [mistral.rs](https://github.com/EricLBuehler/mistral.rs) (v0.8.2) is the closest Rust analog in ambition —
      "run any HF model, quantized, on whatever hardware" — and the opposite architecture in nearly every
      choice: Candle + per-vendor builds (CUDA/Metal/MKL feature splits, NCCL tensor parallelism) where Mummu is
      Burn/wgpu one-binary; a serving stack (OpenAI **and** Anthropic HTTP APIs, web UI, a server-side agentic
      loop with sandboxed code/shell execution, web search, skills, MCP client + server) where Mummu is a
      library; and a large knob surface (`--arch` overrides, per-layer topology TOML, `tune`/`doctor` CLIs, ISQ
      flags) where Mummu's North Star is **one pathway, no config, auto-optimized for the hardware it lands
      on**. So parity here is *capability* parity, translated: every feature worth having arrives as something
      the importer or the P6 planner decides automatically and the parity harness gates — never as a flag the
      caller must know to pass. mistral.rs's `tune` CLI *recommends* settings; Mummu's planner is the same
      judgement *applied*. The scan spawned one item per gap, each tagged `*(mistral.rs parity)*` in its phase:

- [x] **P2** — **RoPE scaling + sliding-window attention** (the silent-wrong-answer gap: a `rope_scaling` or
      `sliding_window` checkpoint currently loads clean and degrades quietly past the parity probes' reach);
      **Llama-family port** (the loader that multiplies checkpoint coverage most per unit of new surface);
      **Qwen3-Embedding** (a modern 32k embedder that IS the already-ported qwen3 arch + last-token pooling).
- [x] **P3** — **architecture auto-detection** (dispatch off the checkpoint's own `config.json` /
      `general.architecture` so any supported-arch checkpoint runs by path alone — the "no config" door
      mistral.rs opens with auto-detect and Mummu currently gates behind the 12-entry catalog). GPTQ/AWQ
      import was already open; the compressed-tensors reader plan stands.
- [x] **P5** — **sampling breadth** (min-p / penalties / logit bias — the request surface consumers will
      forward); **batched forward** (the honest subset of continuous batching: prerequisite for the
      spec-decode verify step and bulk embedding, and unusually valuable on a dispatch-bound profile);
      **in-memory prompt-prefix KV reuse** (their prefix cache — the warm sibling of P9's persistence item);
      plus a production-corroboration note on the grammar item (mistral.rs ships structured output on
      llguidance, the substrate already picked here).
- [x] **P6 / P9** — nothing new to spawn, which is itself a finding: ISQ ≙ **auto-quantize-to-fit** (P9,
      open), auto device mapping ≙ the **placement plan** (P6, open), FP8 KV cache and keep-quantized
      weights were already the P9 backbone, PagedAttention-class block KV management only earns its
      complexity at batch > 1 and so waits on the P5 batching item, and their MTP-only speculative decoding
      independently confirms the P5 route-(a) conclusion (native heads, never a second model on consumer
      VRAM).
- [x] **P10** — fleshed out from one line into **LoRA inference** (merge-on-load + unmerged), **adapter
      hot-swap**, and the fine-tune loop that produces what those consume.

- [x] **Already at or past parity:** chat-template handling (their auto-detect ≙ `tok_config` detection, and
      the byte-gate vs `transformers.apply_chat_template` is a stronger claim than any engine makes);
      tool-call render + parse (Hermes AND LFM Pythonic, auto-detected from the checkpoint); GGUF import
      breadth (F32/F16/BF16, legacy quants, Q2_K–Q6_K superblocks); tokenizer import (`tokenizer.json`, GGUF
      metadata, both SentencePiece proto types); streaming + cooperative cancellation at the library seam;
      resumable sha256-verified hub fetch; warm-up API; true-VRAM device inventory. **Non-goals,
      deliberately** (the consumer contract below already draws this line): the entire serving surface
      (OpenAI/Anthropic HTTP, web UI, interactive CLI, Prometheus metrics) and the entire server-side agentic
      layer (code/shell sandboxes, approval flows, web search, skills, MCP) — that is Nanna's half of the
      split, powered by Mummu primitives (grammar-guaranteed tool calls, prefix reuse, adapters); UQFF-style
      bespoke artifacts (GGUF + safetensors are the ecosystem; a third format is surface without capability);
      X-LoRA / AnyMoE (no consumer demand — revisit if one appears); image generation and speech (FLUX / Dia /
      Voxtral — a different product); multi-node distribution (the North-Star machine is one box); and every
      config knob whose job the planner can do (`--arch`, topology TOML, per-request quant hints — each exists
      as an item above precisely so the answer can be automatic instead).

## One architecture + optimisation pass *(2026-12-14, PR #112, branch `claude/kokoro-tts`)*

- [x] Rules: every optimisation is generic, lives in Mummu and is chosen by `auto` (timing race + quality judge);
      no model-specific code, no new env vars or user flags; quality must be as good or better (not bit-identical);
      never skip checks. Measurements on the 7950X3D were mostly taken under load (avg 8–50) — treat as noisy.

### Done
- [x] Kokoro-82M ported; parity exact (WER/CER 0 %, NLL 0.110); phone RTF 0.6–0.8 on the 10a (was 3.27 untuned).
- [x] Every model on the one shared graph runner + expert pool (all-MoE onboarding, `docs/onboarding.md`).
- [x] Expert placement (GPU/RAM/disk tiers, hot placement, prefetch, miss split) moved into the shared pool, decided by auto; placement env vars removed.
- [x] Native GGUF k-quant kernels (Q4_K/Q5_K/Q6_K/Q8_0, no re-quantising): 2–6× decode vs f32, lower memory.
- [x] AVX2 multi-row k-quant kernel (2–10× per matvec vs previous) and ARM NEON kernel (sdot; Q4_K 2.07→0.71 ms on the 10a).
- [x] Speculative decoding: auto controller, prompt-lookup drafting, lazy head, seeded draws that match plain decoding; qwen2.5 code 1.16–1.5×; prose ≈1.0× (auto keeps it off).
- [x] `qwen35moe` (Qwen3.6-35B-A3B) onboarded; decode ≈ llama.cpp on CPU (8.0 vs 7.2–8.7 tok/s).
- [x] Static cache for every block type; serving bugs fixed (seeded batch/spec mismatch, packed-weight cache key).
- [x] `knobs-v10`; busy-machine guard (picks tuned under load are not cached).
- [x] Research notes (2025–26 papers): sparse FFN, speculative decoding, DeltaNet, learned router, sparse layouts.

### Tried and parked (not merged)
- [x] Neuron-level FFN skipping, training-free (`claude/neuron-predictor`, `claude/neuron-layout`): best ≈20 % bytes saved at a quality cost; down projection can't skip (96–98 % of groups stay live).
- [x] Learned router: no better than measuring activations.
- [x] Fast voice (pruned vocoder): fails the hard-text speech check; ≈4 % on the 10a.
- [x] LSTM→DeltaNet duration predictor in burn (`claude/burn-distill-duration`): round 1 passes the 86-item judge but fails auto's race (1.99); round 2 worse; 16× slower than the LSTM on CPU.
- [x] K-blocked down-projection layout: not faster without a second copy.

### Paused mid-work (2026-12-14) — resume here
- [ ] **Threading** (`claude/perf-threads`): language models decode on rayon's untuned global pool (32 threads, unpinned) — likely most of the 2–2.5× gap to llama.cpp on qwen2.5/LFM2. Add auto's thread-count/pinning race to `tune_graph`; generic across CCDs, big.LITTLE, Apple P/E. Committed: `54729df` (fix for a real flaky-test race on the fused-GDN switch).
- [ ] **Kernels** (`claude/perf-kernels`): AVX-512 k-quant kernel committed `f33cf48` (lib suite passes; run mummu-serve, parity_kokoro, keep_all gates, then merge). Next: fuse gate+up and q/k/v, Q8_0 AVX-512. Profile: matvecs ≈90 % of decode; in-model calls 2–4× slower than the bench (fork/join overhead). Notes: `perf-profile.md`.
- [ ] **GPU** (`claude/perf-gpu`, uncommitted): CUDA builds (cudarc pinned to the 12.8 API), wgpu-vs-CUDA bench, llama.cpp-CUDA reference built. Next: auto race between wgpu/CUDA (ROCm/Metal compile-checked), native k-quant GPU kernels, GPU spec decoding, DeltaNet on GPU.
- [ ] Fix auto's speculation pick on LFM2 code (auto 1.1× vs fixed k=3 1.5–1.8×).
- [ ] 35B: verify of 3 drafted tokens costs 1.41–1.58 steps (target 1.3).

### Still to do
- [ ] ARM/Mac pass after the above merge: port AVX-512 structure to NEON (dotprod, i8mm), phone benchmark vs llama.cpp on the 10a (CPU + Vulkan GPU), macOS compile check incl. Metal.
- [ ] Re-test DeltaNet and speculative decoding on the optimised CPU and GPU paths.
- [ ] Revisit the faster partial-expert kernels now that bit-identity isn't required.
- [ ] Faster first-time tuning (≈11 min per small model here, 23 min on the 10a).
- [ ] Clean benchmark rerun on a quiet machine; phone qwen2.5 decode number.
- [ ] Update the PR #112 description; Tang PR (`docs/perf.md`, ROADMAP Phase 17, Tang calls `mummu::init`).

### Where the work is (all pushed to origin)
- [x] `claude/kokoro-tts` (PR #112): Kokoro port, one shared architecture, placement in the pool, native k-quant + AVX2 + NEON kernels, spec decoding, qwen35moe, this checklist — state: merged to main (`08c5b9e`), 645 lib tests pass
- [ ] `claude/perf-kernels`: AVX-512 k-quant kernel `f33cf48` — state: lib suite passes; other gates not run
- [ ] `claude/perf-threads`: flaky-test race fix `54729df` + WIP thread-pool work `71f7508` — state: WIP untested
- [ ] `claude/perf-gpu`: WIP: CUDA build fix, gpu-bench, ROCm feature `7101f7f` — state: WIP untested
- [ ] `claude/neuron-predictor`: two-stage neuron predictor experiments — state: parked
- [ ] `claude/neuron-layout`: neuron weight layout + `ffn-neuron-skip` knob (remove before any merge) — state: parked
- [ ] `claude/burn-distill-duration`: DeltaNet duration student, BiLstm replacement fix, distillation in burn — state: parked
- [ ] `claude/opt-distill`: generic distillation module, learned router, DeltaNet v1/v2 — state: parked
- [x] `claude/kquant-neon`: NEON kernel (already merged into the PR) — state: merged

- [x] Scratch results (not in git): `~/Projects/mummu-scratch-keep/` (quiet-rerun-20261214, distill/, neuron/, neuron-layout/).

## Path Splines, neuron and expert selection *(2026-12-26 → 2026-12-28, branch `claude/spline-select`, draft PR #271)*

### Standing rules from the owner for this work
- [x] **Judge by questions, never perplexity.** Every selection is scored with ARC (easy and challenge, 300 questions each) and MMLU (the first set plus the "stop" and "fresh" sets), asked of the unpruned converted model and of each selection, before and after training. Where the unpruned model is stuck on one letter (converted Gemma 3 270M answers "B" on 276 of 300 easy ARC), agreement with the unpruned model's answers and next-token agreement on held-out text are used instead of raw scores.
- [x] **Splines only; weakest-first removal is never ported or offered.** Removing whatever looks weakest was ruled out at the start of the brief and stays out of every version, Python or Rust.
- [x] **The owner's removal rule:** a removal is kept only if the new splines stay within x% of the ORIGINAL splines. No per-layer totals or caps ("per-layer limit is a useless limit"), no comparison with the neuron itself, no strength weighting. The number of neurons removed is an outcome only: "I don't care about how many neurons are removed... The number to look at is how well the new spline fits against the original." Results are therefore reported at fixed x, never tuned to a target size. My own variants may run beside it, clearly labelled as mine, never in its place.
- [x] **MoE only.** Mummu drops dense models; all spline work runs on the converted mixture-of-experts models.
- [x] **The always-on neurons live in one expert.** "The new .mummu files should move all of the always on neurons to one expert." Path Splines never removes from that shared expert. Converted models with every expert switched on (Gemma 3 1B: 16 of 16 on every token) are the input to the expert tuner, not a defect: "we are building a tuner to turn off experts" — and neurons.
- [x] **Run on the Mac by default.** Anything that does not need the NVIDIA card goes to the Mac queue (`gate/mac-run`), which now has no time limit. Testing stayed on the Mac until all models were converted, and the owner later asked for the 1B test to run there too.
- [x] **Commit as you go; the owner decides on pushes.** The brief said not to push or open a PR; the owner later asked to push (`claude/spline-select`) and to open the draft PR (#271).
- [x] **How x is measured.** x is a squared difference relative to the original's squared size (span.py's measure): a 1% limit is roughly a 10% difference in the curve's height. Judged on held-out tokens the fit never saw, so extra freedom in a fit only counts if it holds there.
- [x] **Overlap with other records.** The section "Splines through neurons: smaller, switchable models" below (written by another session over the same work, PRs #192 and #271) and "Path-spline improvements" in the any-model-to-MoE section cover parts of this too; this section is the full record of the 2026-12-26 → 28 run.

### Path Splines — the method (docs/path-splines.md, tools/path-splines/)
- [x] **Define the method in the owner's words and name it.** "There should be one spline per path through the code"; "Neurons would be a point on a spline"; "When you simplify a spline you remove a point and adjust the other points angles to mimic the removed point"; "encode as much as you can in the angles of how the spline enters and leaves the neurons. Add as many angular dimensions as you need." Named **Path Splines** at the owner's request ("Let's give the new method a name").
- [x] **First prototype (`paths.py`).** Paths from every neuron: follow the next-layer neuron it feeds most and the previous-layer neuron feeding it most, first layer to last; duplicates merged (133,864 splines on Gemma 3 1B). A point's height on a token = the neuron's firing × the size of its output vector. Curves are Catmull-Rom per token. Taking a point out gives the two neighbouring points four new angles (entering and leaving apart at each), each a mix of 11 features of the remaining heights (heights, squares, products), fitted by least squares with a little ridge on 1,024 fitting tokens. Kept only if, on 1,024 held-out tokens, every spline through the neuron stays within x of its original over the four layers around it (squared difference / squared size). Greedy from the smallest worst miss; within a pass, a point whose angle changed is not changed again; the always-on expert stays.
- [x] **Planted check (`paths.py test`).** A straight line loses its middle point at almost no cost (miss 2e-8); a middle point that is pure noise is refused on held-out tokens (miss 0.246), so the extra angle dimensions do not just fit noise.
- [x] **Fix: hub neurons.** Joining by link size made one neuron with big input rows the next step of 157,187 of 178,733 paths. Joining by weight direction only: the busiest neuron sits on 18,741 paths, a typical one on 2.
- [x] **Fix: end points leaked their own height.** The first and last layers' windows were padded with the point itself, so ends looked free (41% and 47% of those layers went at x = 5%). Ends now stay (commit 9877e7a0).
- [x] **Scores on Gemma 3 1B, plain removal, no training** (unpruned: easy ARC 197, challenge ARC 139, MMLU 102): x = 5% removes 2.61% → 196 / 119 / 101; x = 10% removes 6.90% → 196 / 137 / 98; x = 20% removes 12.36% → 186 / 136 / 92. For comparison the old per-layer limit at 8.97% gave 180 / 127 / 98 and random removal of 8.97% gave 65 / 59 / 73. At x = 10% the model is almost unchanged with no training.
- [x] **Link test (`pathdiag.py`, 3,000 random points).** Median miss when a point is taken out, with neighbours joined by weights 16.2% (8.8% of points under 5%), random neighbours 18.5% (8.0%), neurons that fire most like the point 7.3% (38.5%). Joining by weights is barely better than random; joining by how neurons fire together halves the miss and quadruples what can go at x = 5%. The weak point was the path tracing, not the angles.
- [x] **Count whole experts emptied.** No selection empties a single expert of the 1B's 416: Path Splines x = 10% takes at most 38.6% of any one expert, the old per-neuron rule at x = 10% at most 68.8% (131 experts over half gone), per-layer at most 82.3%.
- [x] **Forking splines (a spline that branches to many neurons) — proposed and scrapped by the owner:** "The problem we will have is not finding enough experts. We have been down that path before." Do not build it.
- [x] **Document and push.** `docs/path-splines.md` (method, status, limits, the old method's results as reference, next steps) and `tools/path-splines/` (the prototype as it ran: Path Splines, the converted-MoE loader and question scorer, training after removal, Mac job scripts, answers and logs, the earlier per-neuron scripts, the stuck-job check with the Mac's address removed — set `MAC_SSH`). Draft PR #271, not for merging until Path Splines has scores. The 219 MB compiled `expert-pick-card` binary was left out (rebuildable).
- [ ] **Rebuild the paths from firing data.** Join each point to the neurons in the layers around it that fire most like it (the link test's 7.3% median miss against 16.2%), keeping the owner's rule, the in/out angles and the held-out check unchanged. Rerun x = 5%, 10% and 20% on Gemma 3 1B and score them next to the weight-joined runs. Asked of the owner on 2026-12-28; no answer yet.
- [ ] **Whole experts as candidates, for the expert tuner.** Try removing all of an expert's points at once, kept only if every spline through any of them stays within x% of its original. Report experts switched off per x, plus scores. This is the owner's stated main risk ("not finding enough experts"). Asked on 2026-12-28 together with the item above.
- [ ] **Refit across gaps.** Today a point next to an already removed point cannot go (no curve is refitted over a two-point gap), which caps removal. Refit the curve across longer gaps with the angles at the remaining points, so neighbouring points can be removed too.
- [ ] **Write the angles into the model.** The fitted angles are only measured; selections are scored as plain removal. Turn the 44 angle numbers per removal into weights the model runs with — most likely a small set of extra weights per removal, since rewriting the neighbours' own weights failed before (see the 270M angle item) — and check scores with and without them.
- [ ] **End points.** The first and last layers are excluded because an end has only one side. Decide how an end point can be removed (shorten the spline and refit the end angle) and test it.
- [ ] **Hubs.** A few neurons sit on thousands of paths (18,741 for the busiest), so removals around them are often blocked. Measure whether data-joined paths remove the hubs; if not, decide how a hub's paths are weighed under the "every spline within x%" rule.
- [ ] **Norms between layers.** Path links ignore the norms between layers. Include them in the links (or in the heights) and see whether the miss drops.
- [ ] **Train the Path Splines selections and score them after training.** Same procedure as the old runs (300 steps of 2 × 512 tokens, KL + per-layer state loss against the unpruned converted model, Adam 3e-5, answers asked in the same process, weights not kept) for path5, path10 and path20, so they can be compared with the trained old selections below.
- [ ] **Check the x = 5% challenge-ARC dip.** path5 scored 119 on challenge ARC while path10 (which removes more) scored 137. Find out whether it is noise or a real effect (repeat with other token samples or seeds).
- [ ] **Fit-dimension comparison.** On saved patterns only (no model change): how much of a point the curve recovers with heights alone, with more neighbours (32 or 64), with products of neighbours (second order), and with the neuron's own inputs; report the median on held-out tokens. Adopt an option only if it clearly wins, and only where everything it uses still exists after the neuron is removed.
- [ ] **Run Path Splines on the other converted models** once the method settles: all eight converted models are on the PC (Gemma 3 270M and 1B, LFM2.5 350M and 1.2B, Qwen2.5 1.5B, Qwen3.5 2B and the others in the conversion notes). Copy each converted GGUF and reference JSON to the Mac, run `check` against the converter's numbers first, then patterns, Path Splines, scores.
- [ ] **Port Path Splines to Rust** (`onboard/`) only after the owner has seen its scores; until then the Rust code keeps the old per-layer rule.
- [ ] **Share the method with the training session.** The training session should get the angle-encoding idea from `docs/path-splines.md`; this session did not write a separate explanation for it.

### Converted MoE models — tests run this session (old per-neuron curves, reference only)
- [x] **Gemma 3 270M (36,864 neurons), PyTorch on the Mac.** The model copy matches the converter (128/128 top tokens). Each expert is chosen on 16–60% of tokens. Neurons removed by the owner's rule on per-neuron curves: x = 1% 11.15%, 2% 12.33%, 5% 19.17%, 10% 28.50%, 20% 41.38%, 30% 54.73%, 40% 65.13%, 50% 73.19%. With the always-on part kept: 1% 10.82%, 2% 11.88%, 5% 17.40%, 10% 25.68%, 20% 39.53%, 30% 50.36%, 50% 65.58%. The per-layer limit removed 45.34% at 99% held, 53.89% at 98%, 59.15% at 95%, 60.68% at 90% (it means something else on this model than on Qwen, where 95% removed 20.07%).
- [x] **Controls and measures added on the converted models:** a random removal of the same size as a control (it shows whether the questions can tell a good choice from a bad one); next-token agreement with the unpruned model on held-out text (`diag.py`); answer agreement with the unpruned model where raw scores are meaningless. Training speed on the Mac's processor: about 7 s a step on the 270M, 16–19 s on the 1B (about 1.5 hours a selection including questions).
- [x] **270M, after 300 training steps** (text agreement before → after; same answer as unpruned on easy ARC / MMLU): per-layer at 19.89% 84.2% → 92.2%, 97% / 94%; rule x = 5% 39.3% → 78.1%, 18% / 32%; x = 10% 27.4% → 73.3%, 29% / 34%; x = 20% 2.7% → 65.6%, 43% / 26%; always-on kept x = 10% 78.4% → 85.9%, 88% / 85%; always-on kept x = 20% 73.2% → 82.6%, 88% / 82%; random at 19.89% 25.4% → 79.5%, 83% / 75%. Conclusion: the rule as written ended worse than random after training; with the always-on part kept it beat random.
- [x] **Stand-ins (moving a removed neuron's output to other layers) break the model** because Gemma's post-feed-forward norm differs per layer: next-token agreement fell from 84% to 27% for the per-layer selection and from 35% to 5% for the rule at x = 20%. The rescaling fix did not help. Selections are scored with plain removal.
- [x] **Angles on per-neuron curves (`angle.py`).** First-order angle columns raised the median curve from 42% to 57% of its neuron (better for 95% of curves), but writing them into the neighbours' weights did nothing for the model (output lost 2.30% → 2.31% with a quarter turn, 2.68% with a full turn), because a neuron has one set of input weights shared by everything it does.
- [x] **Gemma 3 1B (179,712 neurons; 26 layers, width 1152, 16 experts of 368 + a 1,024-wide always-on expert), PyTorch on the Mac.** Model copy matches the converter (128/128). Unpruned scores: easy ARC 197, challenge ARC 139, MMLU 102. Patterns now collected in bfloat16 (float32 filled the Mac's memory and then its disk). Bug fixed: the always-on width was fixed at 256 (right for 270M only); it is now read from each model file (1,024 on the 1B).
- [x] **1B results, old method** (before → after training; easy ARC / challenge ARC / MMLU): per-layer 99% held, 8.97% removed: 180 / 127 / 98 → 188 / 132 / 94 (text agreement after 81.4%); rule x = 5% with always-on kept, 25.37% removed: 104 / 101 / 78 (not trained); x = 10%, 39.31%: 77 / 80 / 76 → 142 / 86 / 84 (agreement 68.3%); x = 20%, 56.26%: 71 / 73 / 57 (training stopped at step 200 when the owner switched to Path Splines); random 8.97%: 65 / 59 / 73 → 176 / 126 / 87 (agreement 78.5%). The median per-neuron curve captured only 21.5% of its neuron — the original curves were rough copies, which is part of why the method was replaced.
- [ ] **Train the old rule at x = 5% and finish x = 20%** — only if the owner wants the old method's numbers completed; dropped for now in favour of Path Splines.

### Earlier work on this branch (dense Qwen2.5-1.5B, before MoE only)
- [x] **Rust port of span.py's selection** (`crates/mummu/src/onboard/spline.rs`, `watch.rs`): splines only, committed on `claude/spline-select`. Its own search on the processor removed 23.22% at the per-layer 95% hold (span.py: 20.07%), worst layer strength lost 5.00%, median stand-in fit 21.6% (span.py 21.2%), 7,641 s on a loaded machine.
- [x] **Scored on the Mac:** unchanged 82.8 ARC / 54.1 MMLU; span.py per-layer with stand-ins (20.07%) 75.5 / 44.5; Rust per-layer without stand-ins (23.22%) 71.7 / 40.3.
- [x] **Library tests on the Mac** for the branch: mummu 841 tests listed, no failures; mummu-bench 18, no failures; about 6.5 minutes including the build (without the GPU features).
- [ ] **Rust ↔ span.py parity on identical input.** Never ran: span.py's reference job waited two hours for the NVIDIA card, was cut off, then the stop order ended the requeued runs. It would settle whether the 23.22% vs 20.07% gap is input/arithmetic or a fault. Superseded by Path Splines unless the owner wants the old port kept.
- [ ] **Rust parity of the owner's rule (versions A/B/C on per-neuron curves) and my strength-weighted version B** — queued on the card, never ran (stop order); superseded by Path Splines.
- [ ] **GPU-feature tests for the branch.** The Mac ran the library tests without the GPU features; run the full suite with the GPU features on the PC before PR #271 leaves draft, after merging the latest main.
- [ ] **Packing mismatch.** The Mac's packed file of the 20.07% model was not byte-identical to the PC's. Probably rounding between processors, not checked. Pack every model on one machine before comparing scores across machines.
- [x] **Reference numbers from the earlier report (dense Qwen2.5-1.5B), used as the comparison table:** unchanged model ARC 83.0 / MMLU 53.4; span.py per-layer at 95% held removed 20.07% → 76.0 / 44.8; at 90% held removed 34.09% → 67.2 / 35.9. Stand-ins made no measurable difference (ARC 76.0 either way). Margin of error about 1.6 points on ARC and 2.9 on MMLU, so smaller gaps are not called a win. My scoring setup reproduced the unchanged model's report scores exactly; the Mac's own scoring gave 82.8 / 54.1.
- [x] **The owner's rule as first read on dense Qwen (never run):** version A compared each new curve with its own neuron (an earlier per-neuron check at 50% fell to ARC 28.0 with only 4.76% removed); version B (mine, labelled) weighted the miss by how much the neuron adds to the output, as x% of an average neuron's strength across the model; version C compared the new curve with the ORIGINAL curve — the owner's actual rule ("This is literally the only version we have ever discussed"). Shared details: span.py's protection of neurons with extreme first-token spikes and its list of neurons that cannot stand in for others were kept; a neuron with no working curve stays; test runs stopped after 12 minutes of search or above 36% removed (test limits, not part of the rule). Superseded by Path Splines.
- [x] **Dense neighbour-adjusting loop (proposed 2026-12-26, superseded by Path Splines):** remove a neuron, adjust its neighbours' output weights (step 1) or also their gate/up input weights (step 2) so the curves stay within x%, keep the change only if they do, several x values with ARC/MMLU and run time (step 3); noted that knock-on effects between layers need the held-out text re-run every so often, not just stored patterns.
- [ ] **Brief step 3 — a really smaller feed-forward.** Removed neurons must actually shrink the stored weights and the work, not just be masked.
- [ ] **Brief step 4 — auto-tuning.** Opt-in and cached, with a quality check that can refuse the result (and the open question of lowering automatically when it is refused).
- [ ] **Brief step 5 — back-propagation.** Measured above as a report; the owner decides whether it becomes part of the product. If adjusted weights ship, Mummu needs a small extra file beside the original model, and switching levels must swap those weights too.
- [ ] **Open questions to the owner from this branch:** the memory and smaller-file extras; the quality check and automatic lowering; back-propagation in the product.

### Mac queue and tooling changed this session
- [x] **Removed the Mac queue's 30-minute job limit** in `gate/mac-run` (backup `mac-run.bak-30min`); notes updated. Jobs already loaded at the time kept the old limit.
- [x] **Half-hourly stuck-job check** (scheduled 2026-12-26, expires after 30 days): `mac-check/look.sh` is read-only; `mac-check/stop.sh` ends one job only, keeps its log and writes the reason in it. Rules: hung = no processor time, no log growth and no file changes over two looks 25+ minutes apart; endless loop = busy with no progress for about an hour after reading the job's command and taking a stack sample. It has never had to stop a job.
- [x] **Installed on the Mac, inside `~/mummu-test/tools/py` only:** numpy (with pyyaml, tqdm, requests) and PyTorch 2.8.0. Removing that folder removes them.
- [x] **Cleaned the Mac** at the owner's request: deleted the build folders `first350`, `gemma-search`, `kernel`, `known-tunes`, `kokoro-vs`, `smallvec2`, `spline-select` and later `mac`, plus this session's own large files; about 29 GB free afterwards. The queue pauses below 20 GB free and a paused job starts again from the beginning — keep large outputs small (fp16, answers only).
- [x] **Claude Code's longest command time raised to eight hours** (`env.BASH_MAX_TIMEOUT_MS` = 28800000 in the user settings); a watcher ending at that limit does not stop the Mac job, which can be followed again with `mac-run --wait <job>`.
- [ ] **Keep the shared queue notes current** (`gate/notice.txt`): the Mac is the default for non-GPU work and has no time limit.

## Any model to MoE: conversion, loader, releases and Tang's models *(Tang Phase 9 session, 2026-12-24 → 2026-12-28)*

- [x] Every item here comes from the Tang Phase 9 ("The Lowdown") session. That session started as Tang's on-device summary on Mummu, and grew into turning every dense model into a mixture-of-experts model for Mummu. Shared notes: `~/.config/Claude/side-session-notes/local_90b66270-47a8-4dbc-9b8f-e0cecc536e16/any-model-to-moe.md` (layouts, measurements) and `search-conversion-status.md`. Pi's handover list: `~/Projects/mummu-scratch-keep/handoff/PROMPT-pathmoe.md`. Converter code: branch `claude/pathmoe-onboard` (worktree `/mnt/deepmem/Development/mummu-wt-pathmoe`). Scratch outputs: `~/Projects/mummu-scratch-keep/scratch/pathmoe/` and `scratch/rank/`.

### Standing rules (the user's; every item below follows them)
- [x] **Mummu is MoE-only** (user, 2026-12-26): "We do not run dense models on mummu, there should be no way to run dense models." The whole point of Mummu is to optimise MoE models, not to be a general model runner. A dense model is never run in Mummu by any path: not through the loader, a test or an example. It is converted to MoE first, by Mummu's converter, and the converted file is what runs.
- [x] **Convert from the source, host on mummu-models** (user, 2026-12-26): models are downloaded from Hugging Face, converted to MoE in Mummu's format, and published on `basic-automation/mummu-models`. This applies to Tang's models too: Tang may pick any model it likes, but it must be converted for Mummu first (user, 2026-12-28).
- [x] **Grouping is the path-spline method** (user, 2026-12-26 and 2026-12-28 "Also I value the path spline work"): splines traced through all layers of the whole model (not inside one layer), back-propagated, with the angle-of-attack channels on by default. Never swap it for k-means, random or per-layer grouping to save time, and never drop the angle channels or the back-propagation. Judge every change against the whole model and against a random-grouping control.
- [x] **A router is required** (2026-12-26): every converted layer has a router. Without one, every expert runs (dense, refused) or a fixed subset runs (a smaller dense model). The earlier "faster without a router" note compared perplexity only and was withdrawn.
- [x] **Judge by intelligence, never perplexity** (user, 2026-12-26: "Perplexity is a poor guide. Use intelligence instead. Stop using perplexity"): converted models are judged by questions (MMLU, ARC-Easy, ARC-Challenge for text; ranking top-1 and MRR for search models; word error rate for Whisper; Whisper's word error rate on Kokoro's speech for Kokoro). Token gaps and KL are reported as information only.
- [x] **Off means off** (user, 2026-12-26): an expert that isn't chosen runs nothing. No stand-ins or helper splines compute its output.
- [x] **No limit on how many experts are on or off** (user, 2026-12-27): any count from one to all is allowed. A file that hasn't been tuned for comparable hardware runs every expert (all on and all off are equally fine to the user in that case). Turning experts off is tuning work, done later per hardware, by another agent's algorithm.
- [x] **Expert widths** (user, 2026-12-27): experts in one file may each have a different width. Widths are a power of two or the sum of two powers of two, at least 2 neurons each, with no upper cap. Scoring counts importance kept per neuron run and requires at least two experts per token; going over budget is charged.
- [x] **Direct conversion keeps source precision** (user, 2026-12-28: "Why are we lowering precision? Just focus on a direct conversion from dense to MoE."): every tensor keeps its source type. bf16/f16/f32 sources stay as they are. Gate and up rows of Q4_K/Q6_K sources are copied byte for byte.
- [x] **Down weights: smallest within 3%** (user, 2026-12-28: "As small as possible with a 3% limit from the original."): where regrouping cuts a quantized block (down in Q4_K/Q6_K sources), pick the smallest file (down per layer in Q4_0, Q5_0 or Q8_0) whose every-expert-on answers keep at least 97% of the original's right answers on each question set. Flips are reported each way.
- [x] **Fast kernels for every size, loaded natively** (user, 2026-12-28: "Write fast for every size"; "Mummu should load them natively"): every expert type and width a converted file holds gets a fast Mummu kernel on every device. No slow fallback, and no widening of Q4_0/Q5_0 to Q8_0 on load, not even as a stopgap.
- [x] **Never replace a written file** (2026-12-28): every new version gets a new name (a suffix such as `-v3b`, or a new release tag), because other sessions may be reading the old one. The v3 writer refuses an existing output path.
- [x] **Uploads and the release** (user, 2026-12-27): "Upload as soon as they are done" for converted models, and "Cut it when it's ready" for the Mummu release: no further ask is needed for either.
- [x] **Kokoro and Whisper are split like any other model** (user, 2026-12-27): one converter path for every model: trace, cross-layer splines (back-propagated), learned grouping, router, all-on file. Every neuron-bearing part (FFN, conv channels, LSTM units) becomes experts, and nothing stays dense inside a converted Kokoro ("Experts too", for Kokoro's LSTMs).
- [x] **One timing run a day** (user, during this session): finish the current timing run, then at most one timing run a day.
- [x] **Pi hand-off** (user, 2026-12-28): when Claude's weekly usage runs out, the work goes to Pi on Strata, as a single Pi session only. "Pi can do whatever it wants, no limits, and it should never ask permission, only use its best judgement." The quality rules above stay as the definition of good work.

### Dense code removed from Mummu
- [x] Stop all Mummu work until dense running is gone (user, 2026-12-26): the gate queue was stopped and every session was told to hold. Work resumed once the removal merged.
- [x] Remove every way to run a dense model from Mummu: PR #270 merged (main `2963c64d`). The loader refuses any model without experts and a router; a file that only has groups (`ffn_partition` spans) is refused like a dense one.
- [x] The converter reads dense sources only as input, through `onboard::hf::open_dense_source` (feature `convert` only). Test `a_dense_source_does_not_slip_into_the_runtime` (`4a2f09db`) proves the runtime still refuses what it returns.
- [x] Tang's Lowdown summary dropped its Mummu 0.9.0 dependency and dense Gemma GGUF loader (launcher `6c95b2b`): nothing is offered until a converted model exists, and a test refuses a GGUF in the download list.
- [x] Mummu's dense-removal rule saved to memory (`mummu-is-moe-only`) and Pi's prompt.

### Converter (Rust, `crates/mummu/src/convert/`, feature `convert`, branch `claude/pathmoe-onboard`)
- [x] Prove the method in PyTorch first (scratch `pathmoe/`): Gemma 3 270M run in PyTorch matched llama.cpp (92/100 top-1). Untrained groupings were all far outside 3%; paths across layers helped most when one choice covers several layers. Trained with off-means-off and questions: ARC within 3%, MMLU −13 questions (Gemma 270M is near chance).
- [x] Port it to Rust inside Mummu (user, 2026-12-26: "building it into mummu initialization using rust not python"). Training uses burn's autodiff and optimisers; Rig was ruled out (no tensors or autodiff).
- [x] Teachers (the dense source forward, used only inside the converter) for gemma3, qwen2, lfm2 (short conv) and qwen35 (gated DeltaNet). Agreement with llama.cpp on 128 tokens: Qwen2.5 0.5B 123/127, Qwen3.5 0.8B 119/127, LFM2.5 1.2B 122/127, Gemma 3 1B 120/127, Gemma 3 270M 125/127 (127/127 against exact f32).
- [x] Qwen3.5 answer drift fixed: the converter's DeltaNet chunks of 32 drifted on the card; chunks of 8 (`DELTA_CHUNK`, default 8) bring Qwen3.5 0.8B MMLU-stop from 243 to 310.
- [x] Trace firings and fit cross-layer splines (`trace.rs`, `splines.rs`), with curve weights fitted by back-propagation (the gradient of the answers by each neuron's firing).
- [x] Angle-of-attack channels (`angles.rs`): the angle at which the state meets each neuron's gate and up weights, as extra curve dimensions, both in tracing and in back-propagation. On by default (user, 2026-12-27: the goal is to find links between neurons, not to separate them the most).
- [x] Learned grouping by gradient descent (`group.rs`, `learn.rs`): importance concentrated in few experts, curve-joined neurons kept together, widths free within the width rule above. Neurons that fire more than 4× harder on a first token go in the always-on part.
- [x] Router fit and the all-on file: every expert on equals the whole model before rounding. All 8 Lowdown models had all-on files on 2026-12-27 (MMLU-stop whole → all-on: LFM2.5 350M 237→236, Gemma 3 270M 160→161, Qwen2.5 0.5B 259→260, Gemma 3 1B ~same, Qwen3.5 0.8B 310→309, LFM2.5 1.2B 285→285, Qwen2.5 1.5B 344→343, Qwen3.5 2B 297→309).
- [x] Selection-only routers: `{arch}.expert_selection_only` = true. The router only chooses which experts run, each chosen expert is added with weight 1, and down is written unscaled. Refused together with `expert_weights_norm` true. Files without the key keep the old meaning.
- [x] Text layout v3 (`write.rs`): gate/up `[hidden, Σ widths]` in the source type, rows copied byte for byte; down `[Σ widths rounded to the type's block, hidden]`, zero padding, no stored offsets; `expert_feed_forward_lengths` holds the real widths; per-layer `expert_shared_feed_forward_length` arrays; f32 router. LFM2.5 350M: 1,346 MB in v2 → 230 MB at Q5_0 down (original 229 MB).
- [x] Down-type search: `QSEARCH=1` ports llama.cpp's `make_qx_quants` scale search for Q4_0/Q5_0 exactly (`002d22fd`); `DOWN_LAYERS=` writes one down type per layer; ignored test `per_layer_down_loss` measures each layer's KL. The searched Q5_0 scored no better than the plain one on the small sets.
- [x] Comparison test `converted_file_against_the_whole_model` (`eafa242b`, `b71f88a4`).
- [x] Branch merged with main `4d797cb8` (`c3636d22`): builds, 12 convert tests pass, pushed.
- [ ] Merge `claude/pathmoe-onboard` into Mummu main through a PR after a passing shared full run. The converter is not on main yet.
- [ ] Teachers for every remaining family the queue needs (Qwen3.8 27B, Ternary Bonsai 2 27B, and anything Tang picks later), each checked against llama.cpp run with f32/f16 weights.
- [ ] Reference rule kept in tests and docs: when llama.cpp is the reference, run it with f32/f16 weights, never the Q4 file on the processor (its Q4 CPU path rounds inputs to 8 bits, which moved LFM2.5 350M answers by up to ~8.5 log-prob).

### Path-spline improvements (open, valued by the user)
- [ ] Better spline fits: held-out fit is a median ~79% on Kokoro but only 15.6% on harrier at 4 tokens a text, and 16.2% at 32 tokens (so more text alone doesn't fix it).
- [ ] Spline back-propagation through the whole model, end to end, not layer by layer.
- [ ] Use the traced paths to find experts that can be turned off without losing questions: this is what makes MoE pay. Coordinate with the agent building the turn-off algorithm, and judge every change against the whole model and a random-grouping control.
- [ ] LFM2.5 350M finding to resolve: even the best possible choice loses ~20% with a quarter of routed neurons off, because LFM's SiLU-gated activity is spread across groups (Gemma's GeLU holds at 4 of 14). Grouping or longer training must close it; routing work can't.

### Text models: v3 files and the down-type choice
- [x] Small question sets screen (1,200 questions). Full test sets downloaded with the user's OK (MMLU-test 14,042, ARC-Easy-test 2,376, ARC-Challenge-test 1,172 = 17,590) into `handoff-scripts/pathmoe/data/questions-full.json`, split into 37 chunks of at most 500 (`questions-chunks500.json`).
- [x] LFM2.5 350M through Mummu: the Q5_0 file loads on processor and card (placement logged: 34/34 trunk parts, 16/16 expert rows) and gives the converter's answer on 598/600, 300/300 and 300/300 questions.
- [x] LFM2.5 350M small sets: Q4_0 fails (MMLU-stop 225/237); Q5_0 passes (235/237, flips 16 right→wrong and 14 wrong→right; ARC-E 197/200; ARC-C 128/124); Q8_0 252/256 first tokens. Sensitive layers are 0, 1 and 4.
- [ ] **LFM2.5 350M full-set decision**: the converted files' answers are made on all 37 chunks (Q5_0, Q8_0, searched Q5_0); the original's answers are missing. Two attempts died at the 3-hour cutoff (five scorers sharing the processor). Restart with `whole-chunks.sh lfm2.5-350m-q4km card|cpu` (card, or at most two processor lanes), then `v3.sh lfm2.5-350m-q4km status`. The smallest file with each full set ≥ 97% wins.
- [ ] Per-layer down mixes for LFM2.5 350M (`mix100/050/025/010`, built greedily from `layers.txt`): write and score them before deciding, since smaller may pass.
- [ ] Remove `handoff-scripts/hold-low-picks` once a type below Q8_0 holds on the 17,590 questions, which releases low picks for the other models.
- [ ] The other text models, in order, each `v3.sh <model> next` until DONE: gemma-3-270m-it (near chance, so decided on the full-set total; small sets Q5_0 152/160, Q8_0 158/160), qwen2.5-0.5b-instruct (small sets pass at Q4_0: 263/259), qwen3.5-0.8b (Q4_0 fails at 293/310, Q5_0 passes 305/310), lfm2.5-1.2b, gemma-3-1b-it, qwen2.5-1.5b-instruct, qwen3.5-2b (bf16, one candidate, every expert tensor bf16, run on the processor).
- [ ] Larger dense models found on disk (user, 2026-12-26), converted after the Lowdown set: Qwen3.8 27B and Ternary Bonsai 2 27B. (Qwen2.5 1.5B and Qwen3.5 2B are in the set above.)
- [ ] Any file more than 3% bigger than its original (32-unit padding of narrow experts) is noted in the manifest and the Kokoro session told first. So far: LFM 350M Q4_0 −3.8%, Q5_0 +0.4%, Q8_0 +13.0%; Gemma 270M Q5_0 +0.5%, Q8_0 +4.3%; Qwen2.5 0.5B Q4_0 −2.5%.

### Search models
- [x] All four converted with the path-spline method (angles on) and published to `search-moe-v1` on mummu-models: all-MiniLM-L6-v2-v3b, Qwen3-Reranker-0.6B-v3b, harrier-oss-v1-0.6b-v3b, Qwen3-Reranker-4B-v3b (in 5 parts). Every file rebuilds its original bit for bit and tokenizes 0/1001 differently. Ranking top-1 original → converted: 33.0→33.0%, 33.0→34.0%, 32.5→32.5%, 42.0→42.0%.
- [x] Card limits fixed in the converter so the 4B fits: split buffers held on the host, the trace pool returned per passage, the readout's backward one layer at a time, bf16 products (`d1c6d152`, `c14bcc99`, `b8618034`, `d7bf80e1`).
- [ ] Run Qwen3-Reranker-4B as experts in Mummu for the first time (its check so far rebuilt the dense model from the file). A Kokoro-session agent is porting `rank::items` (questions file `scratch/rank/questions.json`, 20 distractors, seed 11, every 4th held out) into a Mummu example and running all four files on the processor.
- [ ] harrier at 32 tokens a text: split done (fit 16.2% vs 15.6%); write and judge pending. Place only as a new folder `harrier-oss-v1-0.6b-v3b-at32`, and upload only if it stays within 3% of whole MRR (0.5733) and its fit beats 15.6%.

### Voice models
- [x] Whisper tiny.en, base.en and small.en converted (gateless GELU experts, always-on part as a shared expert) and published in `voice-moe-v1`, beside `kokoro-82m-moe.tar` (all experts on, from the Kokoro session). Judged on 100 LibriSpeech test-clean clips (downloaded with the user's OK): base.en 3.75% and small.en 2.50% word error in Mummu, exactly the whole model; tiny.en 4.59%, also exact.
- [x] Voice expert layout v1 agreed (FFN without a gate, conv pairs, LSTMs as per-direction sites with their own routers, off rules, AdaIN over frames that ran).
- [x] Kokoro parity bar (`a3f8e3be`, merged): mean SNR at least the teacher's minus 0.3 dB, with Whisper word error as a hard gate.
- [ ] Kokoro fully MoE (Kokoro session's lane): confirm the published `kokoro-82m-moe.tar` has BERT FFN, conv pairs and LSTMs all as experts with nothing dense, and record its score. Judged by feeding text to Kokoro and Kokoro's speech to the converted Whisper, comparing Whisper's words with the input text, for the original and the converted Kokoro.

### Loader, kernels and speed (Mummu runtime)
- [x] Experts of different widths in one layer, and no limit on how many experts a router runs (`claude/loader-converted`, merged).
- [x] Packed experts stored end to end in their own types, selection-only routers, gateless experts and bf16 read correctly on the card, native Q4_0/Q5_0 kernels on every device (PR #272, main `4d797cb8`).
- [ ] Fast kernels for every expert type and width converted files hold (bf16, f16, f32, Q4_0, Q5_0, Q8_0, Q4_K, Q6_K) on processor, card and phone (Kokoro session).
- [ ] Speed against llama.cpp on LFM2.5 350M (Kokoro session, 2026-12-28): card 1,090 vs 1,288 tokens/s writing (0.87×), 10.3 vs 6.4 ms for a 512-token prompt; processor (8 threads) 161 vs 239 tokens/s (0.68×), 254 vs 191 ms. Processor writing is next. That run used the Q8_0-down file; re-measure with the chosen smaller file. The budget is 3% speed against llama.cpp.
- [ ] Mummu's model list still names `lowdown-moe-v2`: update it to v3's names, sizes and sha256 once published.

### Releases (`basic-automation/mummu-models` and Mummu)
- [x] `lowdown-moe-v1` (all experts on, equal widths) and `lowdown-moe-v2` (angle splines, experts of any width) published.
- [x] `search-moe-v1` and `voice-moe-v1` published, with manifests (name, size, sha256) and NOTICE files carrying each source's licence.
- [ ] Publish `lowdown-moe-v3` under a new tag when every chosen file is scored within 3% and loads in Mummu: manifest with each file's name, size, sha256, source model and down types. Then mark v1 and v2 superseded in their release notes, and send the names, sizes and sha256 to the Mummu model-list maintainer.
- [ ] Cut the next Mummu release (after 0.9.0) once the converter merges and a shared full run passes ("Cut it when it's ready").
- [ ] Delete the draft `lowdown-summary-v1` release on `physics515/tang-models`. It was started for the dense Gemma GGUF before the MoE-only rule; the upload was stopped, and Tang's models now come from mummu-models.
- [ ] Merge or close `claude/mummu-ask` (`31a74396`): the checker that asks a converted file the converter judge's questions through Mummu's own forward.

### Tang integration (launcher repo; tracked in Tang's ROADMAP too)
- [x] Mummu is Tang's on-device AI runner (user, 2026-12-24); this closes Tang Phase 17's decision.
- [x] Lowdown summary model chosen: Gemma 3 270M (user, 2026-12-26), from 10a benchmarks of six models on Mummu 0.9.0 (44.7 tokens/s, first word in 0.8 s, 809 MiB peak). Recorded in Tang's DECISIONS.md and docs/perf.md on branch `claude/lowdown-summary`.
- [x] Summary core built on `claude/lowdown-summary` (`755e3fb` … `6c95b2b`, pushed, not merged): typed slots, chat-turn prompt with examples, whole-word fact check, 140-character cap, hourly cache, battery rule, eval harness. The template line stays the fallback.
- [x] Lowdown headline fix and the always-show-weather rule (Tang PR #70).
- [ ] Point Tang's summary at the converted Gemma 3 270M from mummu-models (download with pinned sha256 over Wi-Fi, Remove), run it through Mummu main, show the settings row, check it on the 10a, then merge `claude/lowdown-summary` to Tang's main.
- [ ] Move Tang's smart topics from ort to Mummu with the converted all-MiniLM-L6-v2-v3b, and Tang voice (read-aloud) to the converted Kokoro, each when its own bars are met on the 10a (speed, match to the original, size).

## Splines through neurons: smaller, switchable models *(2026-12-24 to 12-29, PRs #192 and #271)*

### The idea and the rules it works under
- [x] **Write down the idea as its owner stated it.** Connect neurons that fire together with splines. Simplify a spline by taking out midpoints. Adjust the surrounding neurons so that the new spline best fits the original one. If old and new differ by less than x%, keep the new configuration. The theory under test is that a model simplified this way keeps its quality with fewer neurons. The use is auto-tuning which experts and neurons run, then smaller files, for converted dense models first and Qwen4-35B-A3B later.
- [x] **Decided: x is the only dial, and the number removed is an outcome.** x is how lax the difference between old and new splines may be. A level, a file size or a memory setting is named by its x, never by "20% removed". The count is still reported, because it decides memory and work.
- [x] **Decided: always compare with the ORIGINAL splines,** never with the last simplified version, so that small differences cannot add up unseen. Judge the fit on held-out text the fit has not used.
- [x] **Decided: splines run through the whole model, and layer drift does not count.** No per-layer budget decides whether a removal is kept. The older per-layer rule (hold each layer to 95% or 90%) stays only as a reference, because it has scores to compare with.
- [x] **Decided: splines only.** No weakest-first option or fallback in the product. Weakest-first, pivoted QR and random are controls in experiments and nothing else.
- [x] **Decided: perplexity is not used** to choose, gate or report quality in this work. It misled three times: folded cores, single-layer splines, and the 34% whole-model splines. "Same first choice" is no better: a folded core kept about 80% of the model's first choices and fell from 83.0% to 37.7% on ARC. Judge by ARC and MMLU questions beside the unchanged model on the same questions, with the standard error, and read a few free-form answers, since picking a letter does not show that the model can still write.
- [x] **Decided: no quality limit.** Run the best version the device can run, even if degraded. Mummu never refuses because of quality; it says which level is running and that level's scores, or "not measured". A model that fits whole runs unchanged. The feature is off unless turned on.
- [x] **How this section fits with its neighbours.** "Path Splines, neuron and expert selection" holds the owner's exact words and the run-by-run detail of PR #271, and "Any model to MoE" holds the converter. This section records the session that started the idea: its questions, proofs, measurements, decisions, and the plan for running, memory, files and the phone. Where they differ, the owner's rules quoted in those two sections win.
- [x] **Later owner rules that change items below.** Mummu runs mixtures only, so every Qwen2.5 item now means the CONVERTED Qwen2.5, and dense runs belong to llama.cpp or PyTorch as references. An expert that is off runs nothing: no stand-in computes its output while the model runs, so an adjustment must already be in the weights of what stays on. A file not tuned for comparable hardware runs every expert.
- [ ] **Order of work.** (1) Paths joined by firing data, with whole experts as candidates, on Gemma 3 1B. (2) Gaps, end points and angles written into weights. (3) A second and third model, and rivals at equal size. (4) The Rust port with the question check. (5) Switching while running, gate and up first and down second. (6) Dropping from memory, choosing at load, smaller files. (7) Search inside Qwen4's experts and a count-only run. (8) A smaller Qwen4 against converted Qwen2.5 on the phone. Report scores after each step before starting the next.

### Geometry: questions asked and answered
- [x] **How many dimensions?** The spline is a one-dimensional curve living in a space with as many dimensions as there are neurons on it (512 for one Qwen4 expert). More dimensions are empty, and fewer make neurons look removable when they are not: in 3-D almost any neuron is a blend of 3 others. For finding an order cheaply, 16 to 64 dimensions were suggested but not tested.
- [x] **Is a 512-dimensional spline too large to compute?** No. Each coordinate is its own cubic in one parameter, so cost grows linearly: about 1 million numbers for a spline through 512 neurons. All angles, step lengths and misses come from one table of dot products between firing patterns. Only a 512-dimensional surface would explode. Do not extrapolate past the end neurons.
- [x] **Which kind of spline?** A piecewise cubic (centripetal Catmull-Rom), not one polynomial of degree n. Each piece needs two neurons before and two after the one removed.
- [x] **How does a weight relate to the angle?** Input weights set where a neuron's point sits; the turning angle shows how far it departs from its neighbours; output weights set what that departure costs. With straight segments, miss = |u||v|sin(θ)/|u+v| and damage = miss × output size. Scaling firing by output size makes damage equal to miss. A sharp angle alone does not prove that a neuron is needed.
- [x] **What links and orders the neurons inside one expert?** A minimum spanning tree over firing patterns, blind to sign and strength, gives chains with true middles. It replaced the picture of an even 3-D grid pulled together by gravity, since neurons have no natural grid position and raw co-firing counts favour always-on neurons.
- [x] **What does gravity measure?** The cosine between two firing patterns, strength included, blind to sign. Raw counts are wrong: two neurons that each fire on 90% of tokens coincide on 81% by chance, while two that fire on 1% but always together are the redundant pair. An earlier suggestion, "more than chance", was corrected to the cosine by the proofs.
- [x] **Do weights that fire together have similar values?** Not claimed and not needed. Splines go through firing patterns. A spline through the weight VALUES was also looked at: it is a constrained low-rank factorisation, never better than SVD at equal rank on raw error, though about 22 times cheaper per control point across a whole layer (6,144 numbers against 137,216). Not pursued.
- [x] **How to map a mixture without fooling yourself.** Never flatten experts and compare the raw numbers: an expert's neurons can be reordered without changing what it computes, so identical experts can look far apart. Compare outputs on the same inputs, which experts fire together, or weights after matching neurons. Related published work: Sub-MoE (experts clustered by output, then a shared basis) and MoBE (experts rebuilt from shared basis matrices).
- [x] **Fork, or a separate spline per path?** Separate splines keep the neurons before and after a point, which a shared fork loses. On 40 made-up datasets of many-partner blends, fitting all cubics through a neuron beat its best pair of branches in 35, and roughly tied with fitting all direct neighbours at once (15 won, 20 lost, 5 tied). Pivoted QR was still 4 to 5 times better there.
- [ ] **Measure the turning-angle histogram on a real model.** Unrelated, equally spaced points turn by about 120°; many turns near 0° would support the idea directly. Proposed as the first test, then overtaken by the removal runs. Do it on the paths that win the linking work below.
- [ ] **Measure the effective dimension r of a layer's output,** strength included: the number of dimensions holding, say, 99.5% of the energy. No choice of survivors can beat that floor by adjusting output weights alone, so r says how far x can go before input weights must change. The per-expert tool prints it; the whole-model runs do not.
- [ ] **Gravity on groups instead of pairs.** It is proven that a neuron can be fully replaceable by many partners while looking almost unrelated to each one, so pairwise gravity misses joint redundancy. Try attraction between bundles of splines that run along similar routes (edge bundling). Untested, and only worth doing if data-joined paths still miss what pivoted QR finds.
- [ ] **Flow links as a safety check.** What a neuron drives in later layers says what would break without it. Idea: prefer to remove neurons that fire together AND feed the same targets. Untested.
- [ ] **How many neighbours should take over a removed neuron?** The sweep proposed at the start (2, 4, 8, 16, all survivors), judged on held-out text, was never run as a sweep; 16 was simply used. The count costs nothing in the final model, only overfitting. Fold this into the fit-dimension comparison in the Path Splines section.
- [ ] **Neurons that bridge clusters.** The guess was that a neuron on splines of several clusters should go last, because it has several curves to satisfy. The "every path within x%" rule should produce that by itself: check that it does, and that such hubs do not simply block everything around them.

### Proofs (kept in the separate proofs repo, proof 33)
- [x] **Prove what can be proved before building.** In Lean, with no gaps: folding a removed neuron's output into its partners changes the output by exactly its miss × its output size, and a perfect blend costs nothing; a cubic recovers a neuron on a parabola-shaped path where a straight link misses it; in the shortest tree a middle neuron lies between its ends and no turn is sharper than 120°; least squares cannot be beaten on the calibration prompts; pairwise gravity misses joint redundancy; the output spectrum sets a floor on survivors; and the miss on a new token is bounded only when that token resembles recorded ones.
- [x] **Record what cannot be proved:** that quality holds. It depends on the real weights and prompts, so it has to be measured.
- [ ] **Bring the proofs pull request up to date and get it reviewed.** It is a draft and conflicts with its main again. Merge main, run the full Lean check and the hidden-assumption audit, and leave the merge to a person.
- [ ] **Prove something about the Path Splines rule itself:** what "every path within x%" implies for the layer's output when removals are kept one after another. The present proofs cover one expert and one removal rule, not whole-model paths.

### Measuring tools (PR #192, not merged)
- [x] **Build the tools.** `expert-redundancy` (how many neurons an expert could lose), `expert-layers` (whether layers share neurons, and whether one layer's experts foretell the next's), `expert-switching` and `expert-budget` (experts of a converted dense model switched off, dropped or folded), with `onboard/watch.rs` to record what each expert served and `redundancy.rs` and `switching.rs` for the analysis. All find the patterns planted in small made-up models. `expert-redundancy` agrees with the running model to 1e-5 with plain weights and within 3% with the int8 kernels, which round their inputs.
- [ ] **Bring PR #192 up to date with main.** It conflicts since the dense path was deleted (#270). `expert-switching`, `expert-budget` and the dense half of `watch.rs` relied on that path: move them to converted mixtures or drop them. Decide first what #271 already carries, because that branch contains all of #192. Automatic checks do not run on this repository's pull requests, so run the `mummu` and `mummu-bench` tests by hand, and the example tools on the small made-up models. Before the dense path went, 105 onboard and 18 bench tests passed.
- [ ] **Replace perplexity in `expert-switching` and `expert-budget`** with the ARC and MMLU check once that exists in Rust. Until then, do not judge quality by what they print.
- [ ] **Add the first-token guard to `switching.rs`.** In layers 1, 2 and 26 of Qwen2.5-1.5B a passage's first token makes the FFN output 654, 484 and 191 times its usual length, and unweighted fits serve that one token. The PyTorch code leaves first tokens out of the patterns, never removes the 83 giant neurons, and never lets the 1,044 first-token neurons stand in for others.
- [ ] **Correct `bench/NEURON-REMOVAL.md`** in its next version: drop the perplexity columns and any conclusion resting on them, and add the 50% results below.
- [ ] **Check two old CPU timings.** On 12-24 a disk-wide search from this work overlapped a timing session on the dev machine: the CPU warm-ups for Qwen2.5 1.5B and LFM2.5 1.2B, not the measured runs. If those builds' CPU results look odd, redo the warm-ups.
- [x] **Rules for running on shared machines.** Use the build queue at normal priority, stay clear of timing sessions, do a short trial before a full run, touch no other checkout, delete nothing the run did not create, download nothing without asking, use no personal texts, and take the phone's lock before using the phone.
- [x] **Relayed changes need the owner.** The session that planned this work cannot be messaged by the sessions on the dev machine, and those rightly hold a relayed change that contradicts their brief until the owner confirms it there. A plan is not being followed until the working session says so.
- [ ] **Commit or discard the code that is still only on the dev machine:** `expert-core.rs`, `expert-core-save.rs`, `expert-spline.rs`, and the PyTorch scripts not in #271 (`adjust.py`, `weak.py`, `halfway.py`, `why.py` and their tests). The results in the report cannot be reproduced without them. Needs the owner's OK, as does cleaning up leftover worktrees and scratch files.

### Results on Qwen4-35B-A3B
- [x] **Measure redundancy inside single experts.** Nine experts in layers 0, 20 and 39, 65,536 tokens. Splines beat random in 36 of 36 comparisons, but stayed within 0.4 points of simple pairs and 0.84 of pivoted QR. Halving the busiest expert cost 27.0%, 23.5% and 7.5% of its output in those layers; removing a quarter cost 1.6 to 19%. Simple 4-bit rounding cost 1 to 2.5% and 3-bit 10 to 14%. In 6 of 9 experts, all other neurons together still missed at least a third of a typical neuron. These are errors of each expert's own output, not of the model's answers.
- [x] **Test sharing weights through depth.** Not possible on Qwen4: the best matches in the layers either side of layer 20 leave a median 97.4% of a neuron unexplained, against 99.2% by chance (cosine about 0.11 against 0.059).
- [x] **Removing a neuron by giving its job to another layer:** ruled out. The layers in between see the output too early, and on a mixture the token may never visit the partner's expert. It was later confirmed on converted Gemma 3 270M, where it broke the model (next-token agreement 84% to 27%).
- [x] **Test whether routing foretells routing.** A token's experts in one layer foretell 46 to 60% of the next layer's in 8 guesses, against 13 to 26% from always guessing the commonest.
- [ ] **Test the guess that Qwen4 has less to remove because it is already a mixture.** A count-only run: the same x inside each expert, reporting how many neurons go beside Qwen2.5 or Gemma at the same x. It runs 4,096 neurons per token and layer, 2 times its width, where Qwen2.5-1.5B runs 8,960, 5.8 times its width. Training does not remove useless neurons by itself, so the guess needs the measurement.
- [ ] **Find out whether rarely used experts are waste.** Only 28% of the experts in the measured layers saw enough text. The rest may be nearly unused, or may serve languages and topics the text lacked. Needs broad, multilingual text and more tokens. Leave unseen experts whole until then. Aim for 5,000 to 25,000 tokens per measured expert. With fewer than 512, neurons look redundant when they are not. A 200,000-token run was offered and skipped, since it would not have separated cubics from simple pairs; for this question it, or a larger one, is needed.
- [ ] **Follow the late-layer lead.** Two of three experts in layer 39 lost half their neurons at 7.5% and 10.4%, less than simple 3-bit rounding cost. Measure layers 30 to 39 against real 3-bit formats. Proposed and not started.
- [ ] **Make the spline search scale to about 5 million expert neurons.** Searching every pair across the model does not. Work inside each expert first, then across experts that are active on the same tokens, because a neuron in another expert cannot cover for one on tokens where its expert is off.

### Results on Qwen2.5-1.5B (PyTorch, `span.py`)
- [x] **Splines through the whole model, before retraining.** Up to 16 helpers per neuron from any layer; the 64 most alike are candidates. ARC is out of 600 questions (standard error about 1.6 points), MMLU out of 290 (2.9). Unchanged: ARC 83.0, MMLU 53.4. Each layer held to 95%: 20.07% removed, 76.0 and 44.8. Held to 90%: 34.09% removed, 67.2 and 35.9.
- [x] **How far can one neuron be traced from others?** On 1,680 neurons with 16 helpers, held-out text: own layer 24.8% of the pattern (median), one layer either side 26.9%, all earlier layers 27.1%, the whole model 27.9%; with 64 helpers 31.8%. Only 0.4% of neurons reach 90%. The best helpers come from everywhere: 14% from the own layer, about half from earlier ones, the rest from later ones. Tracing through the whole model helps, but a typical neuron is mostly its own.
- [x] **Splines inside one layer, each neuron held to a share of its pattern:** almost nothing can go at strict limits (99%: 0.00%, 90%: 0.01%, 70%: 0.18%, 50%: 0.83%, 30%: 3.23%, 10%: 17.1%). All rival rules tried at their own sizes are tabled in `bench/NEURON-REMOVAL.md`, section 3a.
- [x] **Fair controls at the same count per layer (20.07%).** Splines 76.0 on ARC, weakest-first 63.0, random 54.2. So the splines choose better neurons when there is no retraining.
- [x] **Do the stand-ins help?** Not here: ARC was 76.0 with the removed neurons' output passed to their helpers and 76.0 without. In that run half the removed neurons had 21% or less of their pattern reproduced, so many went because they contribute little, not because a spline replaced them.
- [x] **Each neuron held to 50%, no layer total:** only 4.76% removed, yet ARC fell to 28.0. The limit was loose and ignored strength, so it is not a fair test of the x% rule, but it is a warning about rules that treat strong and weak neurons alike.
- [x] **Folded cores, alone.** ARC 37.7, 28.8 and 25.0 with 25.7%, 48.6% and 60% removed. Folding everything into a small core fails.
- [x] **Withdrawn, because they rested on perplexity:** "folding is the big win", "grouping makes no difference once there is a folded core", and the case for a fast layer with a router. The switched versions, spline groupings included, were never asked questions.
- [x] **One turn of back-propagation on the neurons that stay.** At 20%: splines 77.7, weakest-first 79.0. At 34%: 75.8 each, random 72.5. MMLU stayed at 43 to 44. After retraining the choice of neurons mattered little, and held-out loss showed memorising within one turn.
- [x] **The bar a reduced Qwen2.5-1.5B has to clear:** models that are cheap already. Same questions: OLMoE 7B 68.2 ARC and 44.5 MMLU, LFM2.5 1.2B 64.3 and 43.8. A reduced model below these is not worth running.
- [x] **Collect the 50% result.** Layers held to 80% removed 50.45%. Before retraining (ARC / MMLU): splines 37.8 / 23.8, weakest-first with the same count per layer 48.2 / 27.2 (random was made, never scored): at half the neurons weakest-first beat the layer-held splines, the reverse of the 20% result. The after-training half never ran: the splines' first training turn ran out of card memory on 2026-12-26 13:03 and the stop order followed. Full record and the open rerun: "The 50% comparison" in the DeepThought session section below.
- [ ] **Compare with rounding the weights harder.** Score a 3-bit version of the same model (Qwen2.5-1.5B or converted Gemma 3 1B; the dense one through llama.cpp, never through Mummu) on the same ARC and MMLU questions, at a file size close to a spline-reduced one, and then both together. It needs no training and is the simplest rival: on Qwen4's experts rounding mostly beat removal. Proposed several times, never answered, so it needs a yes.
- [ ] **Fix scoring on the Mac or keep it on one machine per comparison.** The same file gave 18 different answers of 890 (2.0%, 1% allowed) on the Mac and the PC. Never compare a score from one with a score from the other.

### Path Splines, the current method (PR #271, prototype on converted Gemma 3 1B)
- [x] **Build the x% rule as true paths.** A spline is a path from the first layer to the last, one neuron per layer, its height being firing × output size. Removing a neuron takes its point out and refits the neighbours' entering and leaving angles, 11 features per angle. It stays out only if every path through it is within x% of the original on held-out tokens. The always-on expert, and for now the first and last layers, are never touched. Described in `docs/path-splines.md` on that branch.
- [x] **First scores, before any training.** Right answers on 300 easy ARC, 300 hard ARC, and the first MMLU set. Unpruned: 197, 139, 102. x = 5% (2.61% removed): 196, 119, 101. x = 10% (6.90%): 196, 137, 98. x = 20% (12.36%): 186, 136, 92. The older per-layer rule (8.97%): 180, 127, 98. Random (8.97%): 65, 59, 73. The hard-ARC dip at x = 5% is unexplained and may be noise.
- [x] **Find out whether the paths mean anything.** Taking out one of 3,000 random points misses by a median 16.2% with the paths joined by weights, 18.5% with random neighbours, and 7.3% with the neurons that fire most like it. Points under 5%: 8.8%, 8.0% and 38.5%. Joining by weights is barely better than chance.
- [x] **Decided: no forking version of Path Splines.** It was proposed for simpler maths and turned down on 12-28; the expected problem is not finding enough experts to switch off.
- [ ] **Join the paths by how neurons fire together,** keeping the x% rule and the angles as they are, then rerun x = 5%, 10% and 20% on the 1B. The link test says that far more points should pass at the same x. Waiting for the owner's go-ahead.
- [ ] **Make whole experts candidates.** No selection so far empties even one of the 416 experts (at x = 10% the most taken from one is 38.6%), so the tuner has nothing to switch off. Take out all of an expert's points at once, and keep that only if every spline through them stays within x%. Waiting for the same go-ahead.
- [ ] **Refit across gaps,** so that a point beside a removed one can go too. At present that is barred, which caps how much can be removed.
- [ ] **Write the fitted angles into weights.** Today selections are scored as plain removal, so the "adjust the surrounding neurons" half of the idea is measured but not applied. Compare changing output weights only (solved exactly, moves no firing) with changing gate and up weights too (moves the point itself, found step by step). Score the same removals with and without the adjustment, to show that it earns its place. What is known so far: turning the neighbours' gate and up weights did nothing on Gemma 3 270M, because a neuron has one set of input weights shared by everything it does. When several splines pass through a neuron, fit them all together.
- [ ] **Compare what the height of a point should be:** firing alone, firing × output size (what the prototype uses), and firing × effect on the final answer, taken from back-propagation. The owner's rule has no strength weighting, so the other two run beside it as labelled variants and never in its place. All with the same rule, no layer totals, at several x. Check that a closer curve match really gives better scores; if not, matching the curve is not enough and that must be said.
- [ ] **Use what back-propagation taught us.** Two uses: its sensitivity of the final answer as the weight of a neuron in the curve (the item above), and retraining the neurons that stay after removal. One tolerance for the whole model weighted this way was discussed as a rival to a limit per layer; the x% rule on splines has replaced both.
- [ ] **Rerun the model during a long selection.** Patterns are recorded once with every neuron on. As removals add up, later layers see different inputs, so record again now and then and check that the kept configuration still holds against the originals.
- [ ] **One run, many levels.** Loosen x step by step in a single run and record the order of removal and the difference at each step, so that every level is contained in the next. Check that it gives the same sets as separate runs at 5% and 10%.
- [ ] **A second and third model.** Nothing yet shows that the result is not particular to one model. Run the winning version on Qwen2.5-1.5B and one more converted model.
- [ ] **Score against rivals at equal size** once the version is settled: random and weakest-first as controls, and harder rounding. Include answers after training, where weakest-first caught up on Qwen2.5.

### Rust: auto-tuning with splines
- [x] **Port the older per-neuron selection.** `onboard/spline.rs`, `onboard/fires.rs` and the `expert-pick` example are on #271's branch. They implement the replaced method and are kept for reference.
- [ ] **Port Path Splines once its scores justify it.** Same inputs must give the same removals as the PyTorch prototype, or the differences must be explained; then compare ARC and MMLU. Remove or clearly mark the per-neuron code at that point. No PyTorch in the product.
- [ ] **Put the question check into Mummu.** ARC and MMLU with the standard error, beside the unchanged model, plus a few written answers. It only reports and never blocks a level. Settle the licence and size of the questions that ship, and keep them out of all calibration and training text. An earlier brief let the check refuse a result; the owner's "remove the quality limit" replaces that.
- [ ] **Ship a built-in calibration text** with a licence that allows it: questions, conversations, code, prose and several languages. The first text (a novel, Rust and docs) had no questions or conversations and likely hurt the results.
- [ ] **Run it at onboarding, once per model, and cache the result** like other tuned knobs, keyed to the model and the version of the method. Off by default. In PyTorch on the dev card, the older method took 1 to 2 minutes of patterns and 5 to 12 of selection for 1.5B, with about 11.5 GB of card memory; measure the Rust cost and give phones a precomputed result.
- [ ] **Back-propagation in Rust.** First report what it takes: whether Burn's autodiff covers the graph, memory, time, and what to freeze. The PyTorch version trains only the output weights that stay, against the whole model's next-token distribution plus each layer's distance from its residual stream. Stop on held-out text, since memorising starts within one turn. Test whether one set of corrections serves several levels. It runs on a PC, not on the phone.

### Switching neurons off while the model runs
- [ ] **Skip switched-off neurons from the untouched model file.** Load the original, keep the removal order as a small list, and choose a level. Level 0 must be bit for bit the original, and every other level must equal the original with those neurons zeroed. Start with the gate and up rows, where a neuron is its own row: at 20% off that saves about 13% of the feed-forward work, roughly 10% of the model's.
- [ ] **Skip the down weights too.** They are stored across blocks shared with other neurons, so the neurons must be reordered in memory at load, with switched-off ones at the end. That brings the saving at 20% to about 14% of the model's work. A fixed list avoids what parked `claude/neuron-layout`, where 96 to 98% of down groups stayed live because each token wanted different neurons. Look there and in `claude/neuron-predictor` before writing anything new.
- [ ] **Really smaller layers for a fixed level.** When the level will not change (a smaller file, or a phone with no room), cut the stored gate, up and down weights to the neurons that stay, instead of skipping them, and prove the output equal to the skipped version. Layers and experts then have different widths, which the v3 layout already allows.
- [ ] **Whole experts off at a level.** Once a selection empties an expert, take it out of the router's choices so that it costs nothing, and check what the router then picks instead. For converted models this is the main prize, since their files run every expert until tuned.
- [ ] **Change the level between tokens, safely.** Show that switching in the middle of an answer leaves the KV cache valid and that going back to level 0 restores the original computation.
- [ ] **Carry corrections beside the model.** If a level changes weights, keep them in a small file per level next to the unchanged original, and report how large it is.
- [ ] **Measure the speed.** Nothing has been timed. The calculated limits on Qwen2.5-1.5B are about 1.2x at 20% off and 1.3x at 34%, because attention and the rest still run; 60% of the neurons off is about 38% less work at best, not 60%. Time it on a quiet machine, CPU and card. For a fast layer of a folded core plus switched groups at 60% off, the calculation gave about 62% of the work and at most 75 tokens a second against 47, and for a core alone 57% and 83; both designs failed or were never asked questions, so the figures are kept only as arithmetic.
- [ ] **A list per kind of work** (code, chat, prose), chosen at the start of a conversation, might allow a larger x with less damage. Untested.
- [ ] **A choice once per prompt,** made from the prefill and kept for the answer. Splines take minutes, too slow for this, so it needs a cheap rule and is separate from them; the parked `neuron_sparse` harness has a mode like it. Choosing per token with splines is ruled out: they rest on statistics over many tokens.

### Memory and smaller files
- [ ] **Drop switched-off neurons from memory when it runs short,** and read them back from the original file in the background when there is room or the level is raised. It needs the reordering above, since one neuron is smaller than the smallest piece the system can free. Expected on Qwen2.5-1.5B (about 1 GB): 140 MB at 20% off and 240 MB at 34%. Use the memory handling Mummu already has (`tier.rs`, `cache.rs`, `onboard/place.rs`, `onboard/rehome.rs`). Test that a drop and reload gives back the original bit for bit, and handle a model file that was moved or changed. With only gate and up dropped, expect two thirds of that. Reading 140 MB back should take 50 to 100 ms from a fast SSD, a guess to be measured. Dropping saves memory and adds no speed beyond skipping.
- [ ] **Adjust the level to the memory by itself.** Turn more neurons off when memory is short and back on when there is room, with no quality limit. Report every change and the level's scores. Never do it silently.
- [ ] **Choose the version at load, before reading weights.** Either the largest that fits, or start small for a quick first answer and grow in the background. Never load the whole model first and shrink it, because that peak is what fails on a phone. Test it on a PC with memory limited to what a phone has before using a phone.
- [ ] **Write smaller files, one per x.** Only on request and never over the original. Store neurons in removal order, so that the small file is the start of the large one and an add-on can raise the quality later. Check whether `.mummu` packs can already do this, and whether other GGUF programs accept layers of different widths.

### Whole experts: placement and routing
- [ ] **Load experts early from the previous layer's choices.** The 46 to 60% foretold on Qwen4 is the evidence. Compare with simply keeping the commonest experts resident and with Mummu's present prefetch. No loss of quality; the gain is fewer waits.
- [ ] **Drop whole experts a conversation is not using,** and reload one when it is chosen. On Qwen4 nearly all weights are in experts and a token uses 8 of 256 per layer, so this frees more than trimming neurons, at the cost of a wait on a miss.
- [ ] **A map of which experts fire together, per layer,** for placement. Sweep 8 to 128 dimensions and stop where prediction on held-out prompts levels off. Drop it if it cannot beat caching the most used experts.
- [ ] **Regroup neurons into better experts without retraining.** Regrouping changes nothing while every expert is on, so only the switched-off results matter. Two groupings exist, by firing and by when neurons matter. Ask the switched versions ARC and MMLU questions, which was never done, before drawing any conclusion.
- [ ] **Choosing experts without an oracle.** All switching results assumed a perfect choice. Ideas: let the always-on core's firing pick the experts, score an expert by the damage of leaving it out, and run everything when a token looks unlike the calibration text (the leverage bound). Blocked on the item above; an earlier learned router was parked.
- [ ] **An always-on core that the rest lean on.** The idea was to pick the core by which neurons best rebuild the others, keep it on, and group everything else by when it matters. It solves a conflict: neurons that fire together belong in one expert, but a neuron's stand-ins must stay on when it goes off. The folded form failed on questions, and stand-ins at run time are ruled out, so what is left is whether a well-chosen always-on expert makes whole experts easier to switch off. The converter already keeps one always-on expert.
- [ ] **How much may go differs per layer and expert.** In Qwen4, halving cost 7 to 19% in layer 39 and 23 to 40% in layer 20. Do not set budgets by hand: check that the x% rule takes more where it is cheap.

### Qwen4 on the phone
- [ ] **Make a smaller Qwen4 with splines and compare it with the converted Qwen2.5-1.5B on the Pixel 10a:** same ARC and MMLU questions, speed and memory. Use the best level that runs, even if degraded. It comes after the search works inside experts and smaller files can be written.
- [ ] **Work out the sizes first.** The Q5 file is 43.2 GB, nearly all experts, so even half the expert neurons gone leaves more than 20 GB. Splines alone very likely cannot fit it in the phone's memory; say early which x, combined with which rounding, could.
- [ ] **Read the phone's free memory and storage.** A short read-only query, never run: the phone's test lock was held on 2026-12-26, and on 2026-12-28 the lock was free but the phone was not connected. Needs the owner's OK, as does copying any file to the phone. The session that was to do it is stopped and waiting.
- [x] **Dropped: running the unchanged Qwen4 from the phone's storage,** with fewer experts per token or a minimum speed. It was started from a misreading and stopped. The plan is smaller files made with splines. The figures found, for the record: about 1 GB read per token, a guess of 1 to 3 tokens a second, and only about 380 MB of memory free on the phone in one earlier test. Also dropped with it: using an already loaded expert in place of the right one.

#### Record of the Qwen4-on-the-phone session *(2026-12-26 → 2026-12-28)*
- [x] **What this record is.** Everything one session was asked to test or build for running Qwen4-35B-A3B on the owner's Pixel 10a, including the parts later set aside. That session only ran read-only checks: no model was run, no size was calculated, no Mummu code was written, and nothing was built, downloaded, queued or copied to the phone. An open box below therefore means "not started" unless it says otherwise. An item marked "set aside" is kept so that the idea is not lost; do not start it without the owner's word.
- [x] **The goal, as it changed.** It began with the owner's "Run the best quality that runs on the device. If we can run qwen4-35b on the phone let's do it.", first read as streaming the unchanged file's experts from the phone's storage. "Even if it's degraded" was then read as trying lossy versions. The owner's clarification replaced both: make a smaller file from splines, test that Qwen4 on the phone, and compare it with Qwen2.5. Then the work was stopped: it was not meant as a separate project now, and it follows once the spline work can write smaller files.
- [x] **Order of work when it resumes.** (1) The spline search works inside experts and a smaller file can be written, both tracked in the sections above. (2) Read the phone's memory and storage. (3) Work out the sizes. (4) Choose neurons per expert. (5) Score several sizes on the PC. (6) Write and check the best size that should run. (7) Ask the owner, then copy it to the phone and test it there.

#### Facts checked, and what is still unknown
- [x] **The model file.** Qwen4-35B-A3B UD-Q5_K_XL, architecture `qwen4exp`, in two parts of 27,838,636,640 and 15,360,344,256 bytes: 43.2 GB together. It is on the dev PC in `~/Strata-data/models/qwen4-35b-a3b/`. `bench/COMPETE-35B.md` lists 41 blocks and 256 experts per layer; the brief for this work said about 40 layers with 8 experts used per token. Read the exact counts from the file's header before calculating with them.
- [x] **Older PC numbers for this file** (`bench/COMPETE-35B.md`, 2026-12-20). Mummu on the processor: 2.56 tokens/s decode (2.55 to 2.64) and a peak of 13,416 MiB resident. They came from the separate `models::qwen4exp` loader, with its always-used part expanded to f32 and expert banks read on demand. They are not a forecast for the phone, and Mummu has changed much since.
- [ ] **Confirm that the real file runs through the shared expert pool.** On 2026-12-20 it could not: onboarding refused with "architecture qwen4exp not onboarded yet", and the benchmark named that as the prerequisite for any optimisation. Main on 2026-12-28 has a `qwen4exp` entry in `onboard/arch.rs` and a small made-up `qwen4exp` model in `onboard/toys.rs`, so this may be solved, but this session did not load the real 43.2 GB file to find out. Load it, compare its output with the reference, and record speed and peak memory. If it still takes the separate loader, neither the pool's memory handling nor a smaller file in the pool's format will help it.
- [x] **Correction: "380 MB free" is not the phone's idle memory.** The figure in `bench/raw-phone-2026-12-17/results.json` was taken during a tuning run in which Mummu itself held 1.6 GB, with 3.75 of 3.75 GB swap full and a load of 13 to 14. The run did not finish in 80 minutes and the phone then became unreachable. It shows how the phone fails under pressure, not how much a model may use.
- [ ] **Check the "1 GB or more per token" estimate.** The brief guessed that about 1/32 of the expert bytes (8 of 256 experts per layer), 1 GB or more at Q5, are needed for each token. It was marked as an estimate and nobody has worked it out from the tensor sizes. It sets the ceiling for any version whose experts do not all fit in RAM: divide the storage's read speed by the bytes that miss the cache.

#### Reaching the phone
- [x] **Use wireless debugging** (owner, 2026-12-26). No USB cable is needed: the Pixel 10a is paired with the dev PC, and it was connected over Wi-Fi that day. The port changes, so find it with `adb mdns services` instead of writing an address into a script; the scripts in the phone scratch folder already reconnect that way.
- [x] **Why the phone was never read.** The first `adb devices` found no phone. Once it was connected, its test lock was taken: by the small-model speed benchmark, about 20 hours in all until 10:18 on 2026-12-26, then from 10:19 by a hold of up to three hours from a session in the launcher project. On 2026-12-28 at 21:52 the lock was free, but the phone was not connected. The lock was respected each time.
- [ ] **Measure the phone before planning around it.** Hold `flock` on `~/Projects/mummu-scratch-keep/phone/lock`. Record total, free and available memory, swap total and free, free space on `/data`, battery level and charging, load, and what is already in `/data/local/tmp`. Take the memory figures with no test running, and more than once, because this is a phone in daily use. The item on memory and storage above is the same query. It needs wireless debugging switched on and the owner's go-ahead.
- [ ] **Measure the phone's storage read speed.** A small read test, only on a file that is already there, with reads that bypass the page cache or a file larger than free memory; otherwise it measures RAM. Test large sequential reads and reads the size of one expert. It matters for any version that does not fit wholly in RAM.

#### Sizes first
- [ ] **Size table for spline-reduced files.** From the file's own tensor sizes, work out the file with 10, 20, 34, 50 and 75% of the expert neurons removed. Split each total into experts, always-used weights, embeddings and the rest, since only the first shrinks. Say which sizes fit in the phone's free storage and which in its available RAM. No model run is needed, and it should be the first thing reported.
- [ ] **Memory needed while running.** Beside the weights, count the KV cache at a stated context length, the working buffers, and any always-used weights that Mummu expands from the file's format in memory. A file that fits in RAM by its size alone can still fail to run.
- [ ] **Say plainly when a size cannot fit in RAM.** For such a file use whatever Mummu already does for weights that do not fit (`tier.rs`, `cache.rs`, `diskcache.rs`, `onboard/place.rs`, `onboard/rehome.rs`), and build nothing new for it without asking the owner.

#### Choosing neurons inside experts
- [ ] **Apply the spline selection to Qwen4's experts.** Hold each expert to a target on the tokens it actually serves, with its own neurons as the first helpers. Splines are the only way of choosing; there is no weakest-first version. Start from what `claude/spline-select` (PR #271) has by then and follow its current rule: the brief spoke of a hold per expert such as 95%, while the owner's later rule compares new splines with the original splines at x% and has no per-layer totals. Settle which one applies to a routed expert before building.
- [ ] **Report early how many neurons go per expert** at the 95% hold, or at the matching x, before running the whole model. The earlier measurement is a warning: removing a quarter of the neurons cost 1.6 to 19% of an expert's output depending on the expert, and in 6 of 9 experts all the others together missed a third or more of a typical neuron. If few neurons can go, the owner should hear it before days are spent on files.
- [ ] **Experts that see too few tokens.** Leave them whole, count them, and report the count beside every size, because each one limits how small the file can become. Say what number of tokens counts as too few and why.
- [ ] **Make the search fit about 5 million neurons,** and write down what was changed to do so. The whole-model search does not scale to that as written. The approach is described under "Results on Qwen4-35B-A3B" above: inside each expert first, then across experts active on the same tokens.
- [ ] **One removal order, several sizes.** Record a single order of removal so that a size is only a cut-off in it. Every smaller file is then contained in the larger ones, and sizes can be compared without running the selection again.

#### Scoring and writing the file
- [ ] **Score each size on the PC.** ARC and MMLU questions scored as in `bench/NEURON-REMOVAL.md` (branch `claude/gallant-albattani-giwdf6`, PR #192), beside the unchanged Qwen4 and Qwen2.5-1.5B on the same questions, with the standard error, and read a few written answers. No perplexity. A degraded version is acceptable to the owner as long as its scores are shown. The pick for a device is the best-scoring size that runs on it.
- [ ] **Write the chosen size as a file.** Use the format the spline work settles on for smaller files; do not invent a second one. Check the file against the same selection applied to the original model in memory: both must give the same output, or the difference must be explained.
- [ ] **Rehearse on the PC under the phone's memory limit.** Run the file in a memory group with a hard limit near the phone's measured available memory, page cache included (for example `systemd-run --user --scope -p MemoryMax=...`). Measure peak memory, bytes read per token and speed, and check that the output equals a run without the limit. This finds a file that cannot run before it is copied. It came from the first plan and is suggested here as a cheap check for the new one.

#### On the phone
- [ ] **Ask the owner before copying any model to the phone,** in the session that would do it, stating the file's size, the phone's free storage, the expected speed and the scores. Approval for reading the phone's memory is not approval for copying.
- [ ] **Test it beside Qwen2.5-1.5B on the Pixel 10a.** Does it load; peak memory; tokens per second; time to the first word; and the same questions for both. One test at a time under the phone's lock, with the cool-down and temperature readings that `bench/phone.sh` uses.
- [ ] **Compare honestly with a small model wholly in RAM.** A small model may give better answers per second than a cut-down Qwen4 that waits on storage. Present quality lost, speed and memory side by side and let the owner decide what speed is enough; no minimum speed has been set.

#### Set aside: the unchanged file, with experts read from storage
- [ ] **Set aside: always-used weights in RAM, experts from storage when needed.** The original question was whether this gives the unchanged Q5 file a usable speed on the phone. It was to stop at the first cheap step that showed it could not. No step was completed, so the answer is unknown, not "no".
- [ ] **Set aside: the paper estimate for it.** RAM for the always-used part, the KV cache and buffers, and expert bytes per token, at Q5 and at smaller roundings, against the phone's real free RAM, storage and read speed.
- [ ] **Set aside: expert cache hit rates from a routing trace.** Record which experts are chosen over varied text on the PC, then replay the trace through caches of several sizes, with the policies Mummu already has and with reading ahead from the previous layer. The lead is that a layer's experts foretell 46 to 60% of the next layer's within 8 guesses, against 13 to 26% from the commonest alone. The result was to be a range of expected tokens per second on the phone. The general idea of loading experts early stays open under "Whole experts: placement and routing".
- [ ] **Set aside: run it on the PC under a phone-sized memory limit** and fix whatever stops it in Mummu, with peak memory, bytes read per token and speed measured, and the output equal to an unlimited run.

#### Set aside: other ways to a smaller or faster Qwen4
- [ ] **Set aside: a smaller rounding of the whole model.** It could be made on the PC from the local Q5 file, but that rounds a second time, which must be said beside its scores. Downloading a ready-made smaller file needs the owner's yes; none was downloaded. Rounding may come back as a partner to splines if the size table shows that splines alone cannot fit.
- [ ] **Set aside: skip experts that are not in RAM, or use the best loaded one instead.** This trades answers for storage reads. It would need scoring against the unchanged model, since it changes which experts run.
- [ ] **Set aside: fewer experts per token than the 8 the model was trained with.** It cuts both work and storage reads in proportion, at an unknown cost in quality.
- [ ] **Set aside: rank the lossy versions from least to most loss.** Estimate first which save enough reads and RAM, test only those, and score each with ARC and MMLU beside the unchanged model and a small model that fits in RAM.

#### Rules for whoever picks this up
- [x] **Permission.** Ask the owner before copying a model to the phone and before downloading any model file. The original brief also said to commit locally and not to push or open a pull request; the owner asked for this roadmap record to be pushed to main, and that covers this record only.
- [x] **Stay in your own lane.** Work in your own worktree and branch from the latest main; read `claude/spline-select` but change nothing there; delete nothing you did not create; no disk-wide searches and no personal files as test text.
- [x] **Shared machines.** Follow the queue's notes (`~/Projects/mummu-scratch-keep/gate/notice.txt`): normal priority, clear of timing sessions, card jobs of about 15 minutes at most, one phone test at a time under its lock.
- [x] **Evidence.** Keep measured results apart from estimates. Compare outputs for changes that should lose nothing, and use ARC and MMLU for quality. Run the library tests for what you change, and never skip or weaken one.
- [x] **Expert types were renamed.** `claude/shared-experts` merged on 2026-12-26 (PR #259), so older notes and branches that use `Block::Ffn` and `Block::Routed` need `Block::Experts(ExpertLayer)`, and `pool.whole_weights` is now `pool.always`.

## Expert redundancy, neuron removal and back-propagation: full record of the DeepThought session *(2026-12-24 → 12-28, PR #192, `bench/NEURON-REMOVAL.md`)*

### How to read this section
- [x] **What this section is.** The complete record of the session that ran Mummu's expert-measuring tools on the dev machine ("DeepThought") from 2026-12-24 to 2026-12-26 and wrote this list on 2026-12-28: every test it ran, every result, every idea it raised or was given, and every task it left open. It overlaps with "Splines through neurons: smaller, switchable models" and "Path Splines, neuron and expert selection" above, which other sessions wrote partly from this session's reports. Where an item already stands there, this section says so instead of opening a second copy, and the open item there remains the one to tick. Measured numbers are kept apart from readings of them; nothing here rests on perplexity (see the owner's direction below).
- [x] **Status on 2026-12-28: paused, nothing running, nothing queued.** The last job (back-propagation of the 50% spline selection) failed on 2026-12-26 at 13:03 with CUDA out of memory while the card was shared; at 14:05 the owner paused all Mummu work until every model runs on one MoE-only code path, and at 14:15 the queue was stopped. None of this session's jobs were in the stopped-queue list. The dense code path was then removed from main (#270), so the dense Qwen2.5-1.5B tools of this session (`expert-switching`, `expert-budget`, `expert-core`, `expert-core-save`, `expert-spline`) no longer build against main; the PyTorch scripts and the llama.cpp scoring do not depend on Mummu and still work. Resume only on the owner's word.

### The owner's directions given during this session
- [x] **"What I really care about is speed vs intelligence trade-offs", and for each method of turning neurons off, not for an arbitrary number off.** Every method was then scored by questions; speed was calculated, never measured (see the open speed item).
- [x] **"It doesn't matter how many neurons are removed, it's about which neurons"; "Removing 60% of the neurons is useless if it's the wrong 60%"; "Each method should decide for itself how many to remove."** Each method got its own stopping rule at a shared x, and controls removed the same count per layer as the method under test.
- [x] **"You should only remove neurons when we can hold the same curvature by x%."** Implemented first per neuron in one layer, then through the whole model; later the owner's rule was restated by the Path Splines session as "every new spline within x% of its ORIGINAL", with no per-layer totals, which replaces the per-layer rule this session found best (that one stays as a reference result).
- [x] **"Spline should trace patterns through the entire model not just neighbours"; "the whole point of splines is that they are useful across layers"; "if a neuron is removed then it should affect at least the one before and the one after; if the connections back-propagate then so should the splines"; "adjust the remaining neurons to best match the original spline shape".** This session's first splines were single-layer by mistake; the whole-model trace, `span.py` and the back-propagation step followed from these words.
- [x] **Back-propagation: "start with PyTorch, if it works, then build it [in Mummu]".** The PyTorch version works; building it in Mummu is open (see "Back-propagation in Rust" above).
- [x] **"Perplexity is not a good measure, let's stop using it" (relayed 2026-12-26).** Scoring since then: ARC and MMLU next to the unchanged model with the standard error, plus eight free-form answers; perplexity only with `PPL=1`, and not in conclusions.
- [x] **"Recommend the fast layer and finish the final report. We will get numbers when we have a fast layer" (2026-12-24 evening).** The fast-layer recommendation and its report were written; both were later withdrawn when the folded cores failed on questions (items below).
- [x] **"Fix the queue"; "Wait" (for a timing session); "Move it to the front"; "Do your tests"; "Do it"; "Push the report to the repo"; "write a preliminary report to send to the parent agent".** Each was carried out as recorded in the infrastructure items below.
- [x] **"Try splines with even looser constraints."** x down to 5% per neuron in one layer; counts recorded, scoring stopped when the work moved to whole-model splines.
- [x] **"Talk to Tang's Mummu integration agent; the Mac is online for offloading testing."** Its answer: training and spline runs stay on the PC's card; scoring may move to the Mac only after a check; no PyTorch on the Mac.

### Infrastructure, queue and process
- [x] **Worktree and freshness.** All work ran in `/mnt/deepmem/Development/mummu-wt-expert-redundancy` (made by this session), detached at the PR #192 commit, with origin/main merged in and left uncommitted each time the queue required current main (b2d2615, c2cc9c5, 96cce05, ff28244, 8fd9331, ea521a0, ef956ef, 053f451, 0eab5c8, d5cecff, 93ce28d). Builds used `cargo-target-expert-redundancy`. No existing checkout was changed.
- [x] **Mistake recorded: a disk-wide `find` ran during the 2026-12-24 07:37 timing session**, against the queue's notice. It overlapped only the untimed CPU warm-ups of Qwen2.5-1.5B (`ec09fca0c`) and LFM2.5 (`9eaa42abd`); those warm-ups' saved tuning may have been disturbed. Never search the whole disk while `gate-session` holds a live pid.
- [x] **Queue bug: a waiting timing job held builds back.** This session's speed-test timing job (queued 2026-12-24 14:31) made the queue hold other builds, including a freeze fix, on an idle machine; another session changed the rule at 16:25 so that only a timing session holds builds back. The speed test was then withdrawn.
- [x] **Queue bug: `# old-build-ok:` did nothing.** `gate-check` stripped comments before looking for that line, so a Python job using the private interpreter was refused as an outdated program. Found 2026-12-25 15:2x; already fixed by another session at 15:34 (backup `gate-check.bak-oldok`). Tested: a declared reason is accepted, an undeclared old program is refused, a timing run with a reason is still refused.
- [x] **Card-job declarations adopted:** `# gpu-mem: N` on card scripts, `export CUDA_VISIBLE_DEVICES=""` on Python jobs that need no card (they then skip the card queue), one 15-minute card turn at a time, re-queued after each.
- [x] **Priority bump at the owner's request.** "Move it to the front" (2026-12-25 21:49): one line naming only the layer-95% spline run was added to `gate/release-first`, the job re-queued, and the line removed after it ran (22:31). Nothing else was stopped.
- [x] **Private PyTorch.** PyTorch 2.16.0+cu132 with numpy and tokenizers in `scratch/expert-redundancy/torch/env` (5.7 GB, nothing system-wide). `tokenizers` 1.0.1 has no ByteLevel pre-tokenizer, so PyTorch reads token ids made by llama.cpp's own tokenizer (`tokens.py`). PyTorch's Qwen2.5-1.5B (`qwen.py`, weights read from the same GGUF) reproduces Mummu's perplexity exactly (25.28 on 4,096 test tokens, 16.33 on the first 1,024).
- [x] **Messages between sessions failed.** `send_message` to the parent session (PR #192's, "Spline neuron regrouping into experts") was refused three times with `elevated_session_untrusted_device`; `SendMessage` to "Mummu integration" was held and expired twice because the two sessions run in different permission modes. The owner relayed by pasting.
- [ ] **Let sessions reach each other.** Either run the cooperating sessions in the same permission mode, or open the parent session on a trusted device, so reports and questions arrive without the owner pasting them. The owner's call.
- [x] **The Mac as a scoring host (2026-12-25 23:43 onward).** Via `gate/mac-run --lane expert-redundancy`; files in `~/mummu-test/work/expert-redundancy`; `score-mac.sh` saves answers as it goes, gives way after 24 minutes with exit 75, always stops its server, deletes copied models. First attempt asked 0 questions because `--put` of a folder nested it one level deeper; fixed with trailing slashes, and scoring now refuses unless all 890 questions load.
- [x] **Mac check result: does not pass.** Same Qwen2.5-1.5B Q4_K_M file (identical sha256 on both), llama.cpp e1d0e16, processor only, 8 threads. PC: perplexity 25.1043 ± 0.909, ARC-Easy 267, ARC-Challenge 231, MMLU 155, 8 minutes. Mac: 25.0941 ± 0.909, 266, 231, 157, about 6 minutes. 18 of 890 answers differ (2.0%; 1% allowed). Scoring stayed on the PC; the Metal check was skipped because it was to follow a pass.
- [ ] **Decide how the Mac may score, if at all.** Options: keep scoring on the PC (this session's recommendation; scoring is not the bottleneck), or score every row of one comparison on the Mac, unchanged model included, and never mix machines in a table. Optionally run the Metal build check (`$MAC/llama.cpp/build-metal/bin`) to the same limits. Also look at how close the 18 flipped answers were.

### Qwen4-35B-A3B: inside single experts, across layers, routing
- [x] **Run `expert-redundancy` on the real model (first task of the session).** Files `Qwen4-35B-A3B-UD-Q5_K_XL-00001/00002-of-00002.gguf`, 27,838,636,640 + 15,360,344,256 bytes (43.2 GB); experts stored at 5.85 bits a weight (layers 0, 20), 6.56 (layer 39). Texts: *Pride and Prejudice* (Project Gutenberg 1342, 728,713 characters), Mummu's Rust sources (1,000,000 characters, shuffled 16 kB pieces) and its Markdown docs (590,956). Code d24b1f2 + main b2d2615. Trial 8,192 tokens: 351 s, peak 26.8 GB, no expert measurable (expected). Full 65,536 tokens: 2,271 s, peak 28.8 GB; 72, 63 and 77 of 256 experts measurable in layers 0, 20, 39 (28%); nine experts studied.
- [x] **Results inside experts (output error of each expert, not answers).** "All cubics" against pivoted QR: worse in 23 of 36, better in 12, one tie, never more than 0.84 points apart. Every method beat a single random order in 36 of 36, random's error 1.2 to 6.1 times larger. Removal against naive rounding: removal lower in 1 of 9 at 75% kept vs 4 bits (layer 39 expert 94, 2.23% vs 2.29%), 4 of 9 at 50% vs 3 bits (layer 0 experts 63, 224; layer 39 experts 94, 213), 9 of 9 at 25% vs 2 bits, where naive 2-bit errors were 40-118%. The `refarith` "shape is not emulated" lines are a diagnostic that is off by default. Also in "Results on Qwen4-35B-A3B" above.
- [x] **Run `expert-layers`.** Code 39ecbd0 + main c2cc9c5; 1,097 s, peak 26.9 GB (weights-only trial: 32 neurons, 65 s, 4.7 GB). Nearest neuron in layers 19/21 to layer 20's: median cosine 0.107/0.112 against 0.059 by chance; best mix of the neighbours either side leaves a median 97.4% of a neuron (99.2% by chance). Routing: a token's experts in one layer give 46-60% of the next layer's within 8 guesses, against 13-26% from the commonest alone (12,970 tokens fitted, 3,413 held out).
- [ ] **The 200,000-token run on Qwen4 (offered 2026-12-24, never run).** About 1 h 55 min and 5 GB on top of the model; would make more experts measurable and firm up the late-layer result. Part of "Find out whether rarely used experts are waste" above; needs broad, multilingual text.
- [ ] **Fix the tool's weak points before using its numbers for decisions.** Average several random orders instead of one; compute the "Floor" on more held-out rows (with few rows it looks too good); compare removal with real k-quant formats (Q3_K, Q2_K) instead of the naive per-32 rounding, whose 2-bit errors over 100% flatter removal; mark experts with high leverage (layer 39 expert 10: 99th percentile 32.6) as unreliable.
- [ ] **Late layers and routing foretelling** stay as recorded above ("Follow the late-layer lead", "Load experts early from the previous layer's choices"); nothing further was done on them here.

### Qwen2.5-1.5B: switched experts, the fast layer and folded cores (all perplexity-era, withdrawn as evidence)
- [x] **`expert-switching` trial.** Qwen2.5-1.5B Q4_K_M (28 layers × 8,960 neurons), `--fit 4096 --test 1024 --groups 256 --keep 50`, 2,112 s, peak 38.3 GB. Check passed: the model and "its FFNs worked out here" both 16.33. Best neurons one by one 16.42; dropped expert groupings 34.08-44.09; random groups 69.97; folded core variants 61.47-67.54; a folded core alone 119,600.76 (a core of up to 4,736 neurons fitted on 4,096 tokens: underfitted). The parent's full run (`--groups 256,64 --keep 75,50`) was replaced at the owner's word by `expert-budget`.
- [x] **`expert-budget`: each grouping turns off as many experts as a per-layer loss allows.** Code 39ecbd0 + main 96cce05 + local file; 4,986 s, peak 35.1 GB; fit 32,768 tokens, test 1,024, experts of 256, loss 1/5/20%. Off at 1/5/20%: each neuron by itself 50.4/72.2/91.3%; random groups 2.0/13.1/42.5% (three shuffles within 0.4 points); k-means 3.7/16.2/47.4%; spline by firing 4.1/17.4/47.4%; spline by when they matter 3.3/16.5/47.3%; nearest to a seed 5.1/19.3/51.4%; with a core, dropped 4.5-6.0/18.0-21.3/50.2-52.3%; with a core, folded 7.2-8.4/26.2-28.4/59.9-60.6%. Its quality column was perplexity, so "folding wins" and "grouping makes no difference" are withdrawn. The file is on PR #192 as 4b32934.
- [x] **Intelligence of the alternatives on the same questions (2026-12-25).** ARC (600): Qwen2.5-1.5B 83.0%, OLMoE 7B 68.2%, LFM2.5 1.2B 64.3%; MMLU (290): 53.4, 44.5, 43.8. CPU generation in the 2026-12-24 07:37 timing session (cores 0-7, 8 threads): 47.3, 54.9, 65.1 tokens a second.
- [x] **Speed ceilings, calculated, never timed.** In Qwen2.5-1.5B Q4_K_M the FFN is 71.4% of the bytes read per generated token and 88.8% per prompt token (FFN 700 MB, attention 88 MB, head 191 MB, embeddings 131 MB). Limits: 20% off about 1.17x, 34% about 1.3x, 50% about 1.56x for generation; a folded core costs its own work plus about half an expert per group on.
- [x] **The fast-layer recommendation, then its withdrawal.** Written 2026-12-24 (`fast-layer-report.md`): a folded core of a quarter of the neurons plus 26 groups of 256, about 5 on per token, router first. Revised the same evening to "no router, a smaller model" after the core-alone test, then withdrawn on 2026-12-25 03:10 when the folded cores failed on ARC. Also recorded as withdrawn above.
- [x] **Copies built for a speed test that never ran.** `qwen2.5-1.5b-ffn4352` (first 4,352 neurons, 757 MB, timing only), and qwen2moe copies with a random router: `switched` (17 of 35 experts of 256 on), `core-switched` (2,304 shared + 8 of 26), `groups29`, `core17`, `core5`. All loaded and ran in Mummu's `compete`. The speed test was withdrawn twice and dropped by the owner ("We will get numbers when we have a fast layer"). The dense copies cannot run on main any more.
- [x] **Core alone, the parent's last request.** `expert-core ... --fit 32768 --test 4096 --cores 3584,4480,6656 --ridge 1,10,100 --loss 5,20`, code 39ecbd0 + main ff28244 + local file, 4,405 s, peak 34.6 GB; checks: "worked out here" = 25.28, fold equal to `Core::shares` within 4e-6. On 4,096 test tokens: core + switched k-means experts 27.1% off 30.51, 60.8% off 38.90; core alone folded (ridge 0.001/0.01/0.1) 25.7% off 27.91/27.86/27.75, 50% off 33.76/33.67/33.35, 60% off 37.79/37.70/37.53; core alone dropped 35.57/63.44/122.64. Plain answer then: core alone matches switching at 60% and beats it at 26%, on perplexity only.
- [x] **The folded cores as real files fail on questions.** `expert-core-save` (39ecbd0 + main ea521a0, 2,273 s, 34.4 GB) saved cores of 6,656, 4,608 and 3,584 (ridge 0.1); packed with every tensor's original type (`llama-quantize --tensor-type` per tensor, checked by `same.py`): 937, 777 and 697 MB against 1,117 MB. ARC 37.7%, 28.8%, 25.0% against 83.0%. The 6,656 core answers "France is a capital region." and picks "A" on 69 of 100 easy questions where A is right 26 times. This is what ended the perplexity-led work.
- [x] **Two causes found for the failure.** (1) The calibration text (a novel, Rust, Mummu's docs) had no conversations or questions. (2) A passage's first token makes the FFN output 654.3, 483.5 and 190.8 times a typical token's in layers 1, 2 and 26 (16.3 in layer 3), so unweighted least-squares fits served that one token. Fixes in all later work: every token weighted alike, first tokens left out of patterns, 83 "giant" neurons never removed, 1,044 first-token neurons never used as stand-ins. Also "Add the first-token guard to `switching.rs`" above (open).

### Texts, questions and the scoring harness
- [x] **Calibration and test texts built.** `texts/` (book, code, docs); `texts2/calibration.txt` and `test.txt` (passages of about 1,500 characters, 70/30 split per source, book/code/docs taking turns), `quality.txt` (first 60,000 characters of the test text, 16,014 tokens); `texts3/broad.txt` (3,367 ARC training questions, three left out because the test has them, 789 Dolly conversations in Qwen's chat format, 87 pieces of the old text; 499,273 tokens, 12,468 turn starts); `texts3/check-questions.txt` (599 ARC validation questions); `texts3/broad2.txt` (broad + old calibration text + validation questions; 895,878 tokens). ARC, Dolly and MMLU came from the Hugging Face datasets server (some pages hit HTTP 429), the book from Project Gutenberg. No ARC test question is in any calibration or training text.
- [x] **Scoring harness.** `score.sh` makes each removed version a whole-size Q4_K_M file (removed neurons' output weights zero, ffn_down requantized to its original types), asks ARC (first 300 of each test split) and MMLU (290 test questions, 24 subjects) one letter each from llama.cpp e1d0e16 `llama-server` on the CPU, reads the letter from the top-40 log-probabilities, keeps every answer (`.answers`) so machines and methods can be compared question by question, resumes after a stop, and writes eight free-form answers (`free.py`). `table.py` prints ARC and MMLU with the standard error (about 1.6 and 2.9 points); `compare.py` checks two machines. The unchanged model's free-form answers are all correct.
- [ ] **Score the unchanged model through the same pipeline.** Removed versions pass through f16 and requantization of ffn_down; the unchanged model is the original file. Pass the unchanged model through `patched.py` and `llama-quantize` with nothing removed and confirm the same ARC and MMLU, so the pipeline itself is shown not to cost points.
- [ ] **Put the question check into Mummu** — the open item "Put the question check into Mummu" above; this harness and its question lists are the starting point, and the dataset licences (ARC and Dolly CC BY-SA, MMLU MIT) need checking before anything ships ("Ship a built-in calibration text" above).

### Splines in one layer, and every method deciding its own count (`expert-spline.rs`)
- [x] **Methods, all under one rule: a neuron goes only when its own stand-in keeps x% of it.** `spline` (the cubics through it on the shortest tree over firing patterns, batch of 128 a round, one that others lean on may go only if all that lean on it stay held), `pair` (best single partner), `qr` (all kept neurons; as few kept as pivoted QR needs), `least` (nothing stands in; weakest go while the layer keeps x% of its strength); controls `random-as-<m>` (as many per layer as m, any ones, the rest folded in) and `all-as-<m>` (m's neurons, all kept ones standing in). Tested on planted patterns before use.
- [x] **Counts on the old text, every token weighted alike.** Splines: 99% 0.00%, 95% 0.00%, 90% 0.01%, 80% 0.06%, 70% 0.18%, 50% 0.83%; looser at the owner's request 40% 1.66%, 30% 3.23%, 20% 6.67%, 10% 17.11%, 5% 35.56% (mostly from layers 21-27). Pairs: 50% 0.40%. Pivoted QR: 90% 4.20%, 80% 18.76%. Weakest: 99% 4.84%, 95% 18.03%, 90% 30.75%, 80% 50.09%, 70% 64.44%, 50% 83.60% (before the first-token fix it emptied layers 1 and 2).
- [x] **Scores on the old text (ARC / MMLU).** Splines 50%, 0.83% off: 82.3 / 53.4. Weakest 99%, 4.84%: 79.8 / 51.4. Random as splines 50%, 4.93%: 77.0 / 46.2. Pivoted QR 90%, 4.20%: 75.2 / 45.5. Weakest 95%, 18.0%: 58.3 / 38.3. Pivoted QR 80%, 18.8%: 29.2 / 22.1. Random as splines 30%, 21.7%: 34.0 / 27.2. Weakest 90%, 30.8%: 33.2 / 25.2; its neurons with the rest folding in 30.2 / 27.9; random same count 31.0 / 26.9. Weakest 80%, 50.1%: 24.2 / 19.0. The version made before the first-token fix (pivoted QR 80%) answered no question at all. Reading: folding within a layer did not restore intelligence; pivoted QR chose no better than random under the same folding.
- [x] **Loose single-layer splines were never scored.** Scoring of x = 40, 30, 20, 10, 5% was stopped on 2026-12-25 when the owner pointed out that splines must run across layers; the counts above are all that exists.
- [ ] **A fair pivoted-QR control.** Pivoted QR was only ever scored with the rest folding in within the layer, which itself costs points, while weakest-first was scored with nothing standing in. Re-run pivoted QR on the broad text with the same count per layer and nothing standing in, before saying it is worse than weakest-first.

### How far a neuron's pattern can be traced through the model
- [x] **The whole-model trace (`expert-spline trace`).** 12,288 tokens of the broad text, 60 neurons from each of the 28 layers (1,680), helpers picked on 9,198 tokens and judged on 3,066 others, patterns as they are (first token left out); 2,047 s, peak 17.8 GB. Median held by 16 helpers from: own layer 24.8%, one layer before to one after 26.9%, all earlier layers 27.1%, whole model 27.9%; held to 50% or more: 9.2/10.3/10.8/11.5%. 64 helpers from the whole model: median 31.8%, 0.4% of neurons held to 90%. Where the best 16 lie: 23% 5+ layers before, 17% 2-4 before, 10% 1 before, 14% own layer, 9% 1 after, 13% 2-4 after, 14% 5+ after. Layers 25-27 are the hardest to trace (median 16-21%).
- [x] **Reading:** patterns do run through the whole model, as the owner said, but a neuron's best helpers hold under a third of it; most of what a neuron does is its own. A first version of the search took ten minutes a layer and was rewritten to read every pattern once.

### Splines through the whole model (`span.py`, PyTorch on the card)
- [x] **Method.** Patterns from 96 passages × 128 random token positions (first token left out), every fourth passage held out; each neuron's curve uses up to 16 helpers chosen by forward least squares from its 64 most alike neurons anywhere in the model, before or after it; a neuron goes only if its curve through neurons that stay holds its original pattern to x on held-out tokens; every curve that ran through a removed neuron is refitted to its original, or that neuron comes back; the stand-in is added to the helpers' output weights in their own layers, so the result is an ordinary smaller Qwen. A neuron may not be on its own curve (a bug that let one "hold" itself was found on planted data and fixed). Tested on planted data: 138 of 150 mixes removed, none of 20 independent patterns, worst held 0.996.
- [x] **Per-neuron rule results (ARC / MMLU).** Held to 50% with the first-token bug: 4.93% off, 23.2 / 19.0; held to 30%: 21.69%, 10.2 / 10.3; held to 20% (stopped at its 11-minute limit): 26.36%, 19.8 / 20.3; held to 50% with the bug fixed: 4.76%, 28.0 / 19.7. Random with the same count as the 50% version scored 77.0 / 46.2. Diagnosis (`why.py`): the first-token neurons standing in for others made layer 1's first-token output about 1,300 times too large; with that fixed the removals still did as much harm as plain deletion, because the per-neuron rule ignores how much a neuron matters.
- [x] **Layer-held rule (this session's best, now a reference only).** Each layer keeps x of its strength-weighted output: what the curves fail to hold, weighed by each neuron's share, may add up to 1 - x; a neuron no curve holds may go when it gives little. Layer 95%: 20.07% off, worst layer exactly 5.0% lost, curves 52% before / 14% same layer / 34% after, 350 s; ARC 76.0 / MMLU 44.8. Layer 90%: 34.09% off, 67.2 / 35.9. Layer 80% on the wider text: 50.45% off (layers 1, 2 and 26 lose 72-77%), 598 s. The owner's later rule ("every new spline within x% of the original, no per-layer limit") replaces it.
- [x] **Fair controls at the same count per layer, same broad text, nothing standing in (20.07% off).** Splines with their stand-ins 76.0 / 44.8; splines with nothing standing in 76.0 / 44.1; weakest-first 63.0 / 34.5; random 54.2 / 32.1. Weakest-first until each layer loses 5% (16.81% off): 66.5 / 36.9. Layer strength removed: splines 6.7%, weakest 6.2%, random 20.1%. Reading: without retraining the splines chose better neurons (+13 ARC over weakest, +22 over random); their stand-ins added nothing measurable.

### Back-propagation of the neurons that stay (`adjust.py`, PyTorch on the card)
- [x] **Method.** Only the output (down) weights of the neurons that stay are trained; everything else is frozen in bf16. Loss: KL from the whole model's next-token distribution (computed 64 tokens at a time, after the first attempt ran out of card memory on the full 152,000-word vocabulary) plus each layer's relative distance from the whole model's residual stream (first token left out). Adam, learning rate 5e-5 with warm-up and cosine decay, 4 × 512 tokens a step, broad text, 16 passages held out, 3,000 steps planned, 13-minute turns that save and resume (`going.pt`, 3.7 GB). Toy tests: spoiled weights recovered from 0.22 to 1.6e-8; half the neurons removed, nearer (0.35 → 0.25) but never there.
- [x] **Results after one turn (1,480-1,615 of 3,000 steps), ARC / MMLU.** 20.07% off: splines 77.7 / 44.1, weakest-first same count 79.0 / 44.1. 34.09% off: splines 75.8 / 43.1, weakest-first 75.8 / 43.1, random 72.5 / 40.3. Right answers of 890 at 34%: 580, 580, 552; splines and weakest each got 64 the other missed; against random, a split that uneven comes by chance with p 0.057 (splines) and 0.047 (weakest). Held-out KL 0.19-0.34 nats against 0.06-0.12 on training text: memorising within one turn. Reading: after retraining the choice of neurons hardly matters; random stays a little behind.
- [ ] **Finish the training.** No version ever completed its 3,000 steps; all scores above are halfway models (`halfway.py` turns a saved state into a scorable fit). Finish 20% and 34% for splines, weakest-first and random, with early stopping on the held-out text, and score again.
- [ ] **Stop the memorising.** Train on wider and larger text (the 895,878-token `broad2.txt` was built for this), stop on held-out KL, and report whether the after-training scores rise.
- [ ] **Repeat the key comparisons** with other seeds and another sample of questions (for example the next 300 of each ARC split and more MMLU), so that the 3-point gap to random and the ties can be called with confidence.

### The 50% comparison (wider text, 2026-12-26)
- [x] **Before retraining.** Layers held to 80% removed 50.45%; weakest-first with the same count per layer lost 20.2% of layer strength (at most 23.6%), random the same count 47.2% (at most 92.8%). ARC / MMLU: splines 37.8 / 23.8; weakest-first 48.2 / 27.2; random made but never scored. Free-form answers degrade for both: splines repeat themselves on the capital of France and say 17 + 25 is 38, weakest-first rambles about France and says 40; both get the apples question right. Reading: at half the neurons, without retraining, weakest-first beat the layer-held splines by about 10 ARC points, the reverse of the 20% result.
- [ ] **After retraining (never ran).** The splines' first back-propagation turn failed with CUDA out of memory at 2026-12-26 13:03 (another job held 11.4 GB of the card); weakest-first was never trained; then the stop order came. Run both to 3,000 steps, score random too, and record the after-training scores here and in "Collect the 50% result" above.

### What splines can and cannot do in the product (answers given 2026-12-26)
- [x] **At auto-tuning, once per model: feasible.** For 1.5B on the dev card: 1-2 minutes of patterns, 5-12 minutes of selection, about 11.5 GB of card memory in PyTorch; cache it like other tuned knobs; needs a broad built-in calibration text, the first-token guard and a question check. Without a training pass the splines were the best chooser at 20%; at 50% weakest-first did better; with a training pass the choice hardly mattered. The search as written does not scale to Qwen4's roughly 5 million expert neurons. Open work stands above under "Rust: auto-tuning with splines".
- [x] **Per token, while running: not with splines.** They rest on statistics over many tokens, the oracle-switched groups lost to a folded core alone, Mummu's neuron-level skipping is parked (about 20% of bytes at a quality cost; 96-98% of down groups stay live), and a spline holds a median 28% of a neuron, too little for a live stand-in. A choice once per prompt is untested and needs a cheap rule ("A choice once per prompt" above).

### Reports and pushes
- [x] **`fast-layer-report.md`** (local scratch): the Qwen4 results, the fast-layer recommendation, and three correction headers on top (no router; folded cores fail; do not use them).
- [x] **Preliminary report pushed.** `bench/NEURON-REMOVAL.md`, commit 4cebb00 on `claude/gallant-albattani-giwdf6` (PR #192), on top of the parent's 4b32934; local paths and the machine name removed because the repository is public; made in a temporary worktree that was deleted after the push.
- [ ] **Next version of `bench/NEURON-REMOVAL.md`:** no perplexity anywhere, the 50% results, the fair-control and back-propagation tables with standard errors, the Mac check, and the owner's later rule. Same as "Correct `bench/NEURON-REMOVAL.md`" above.

### Left open by this session (decisions and clean-up)
- [ ] **Speed against intelligence, per method, measured.** The owner's real question. Needs a truly smaller FFN in a file (or a loader that skips removed rows), timed on a quiet machine, CPU and card, beside the ARC and MMLU of the same level; now on converted MoE models only. See "Measure the speed" and "Write smaller files, one per x" above.
- [ ] **Compare with harder rounding at equal size** — "Compare with rounding the weights harder" above; proposed by this session several times, never answered.
- [ ] **Commit or discard the code that exists only on the dev machine.** In the worktree: `crates/mummu-bench/examples/expert-core.rs`, `expert-core-save.rs`, `expert-spline.rs` (uncommitted, beside an uncommitted merge of main 93ce28d into 39ecbd0). In `scratch/expert-redundancy/torch/code/`: `qwen.py`, `span.py`, `adjust.py`, `weak.py`, `halfway.py`, `why.py`, `check.py`, `tokens.py`, `span_test.py`, `adjust_test.py`. In `scratch/expert-redundancy/bin/`: the scoring (`score.sh`, `ask3.py`, `free.py`, `table.py`, `compare.py`, `packed_types.py`, `patched.py`, `same.py`), the model makers (`smaller.py`, `switched.py`, `half.py`), the text builders (`texts.py`, `mix.py`, `sets.py`), and the queue drivers; `mac/files/score-mac.sh`. Without them the results cannot be reproduced. Needs the owner's OK; part of "Commit or discard the code..." above.
- [ ] **Clean up what this session left on disk (needs the owner's OK).** About 189 GB in `scratch/expert-redundancy`: `spline/` 172 GB (firing-pattern sums of 8.4 GB each for `old`, `oldeven`, `look`, `texteven`, `questionseven` and others, saved fits of 1.5-3.5 GB each, `going.pt` states), `torch/env` 5.7 GB, `half/` 6.0 GB and `small/` 4.7 GB (test model copies), `tmp/` 1.1 GB; `cargo-target-expert-redundancy` 4.9 GB; the worktree `mummu-wt-expert-redundancy`; on the Mac, `~/mummu-test/work/expert-redundancy`. Keep the scores, answers, texts and reports.
- [ ] **PR #192's future** — "Bring PR #192 up to date with main" above: it conflicts since #270 removed the dense path, and #271 already carries all of it.
- [x] **Ideas raised and closed in this session.** A router for switched experts (Mummu's learned router is parked, and the folded core alone beat oracle switching, then failed on questions); sharing weights between neighbouring layers (nothing to share); single-layer splines (replaced by whole-model splines); the per-neuron rule without strength (failed on questions); folding a removed neuron into all neurons of its layer (no gain on questions); a speed test of copies with a random router (withdrawn).

## Consumer integration contract

- [ ] Each app depends on Mummu (path/git dep) and keeps its own glue:
- [ ] **Nanna** — wire Mummu as `Provider::Local` (top-priority tier in the complexity router); stream tokens
      to channels + Tauri events; use Mummu embeddings for the memory `embed_fn` (`embed::Embedder` over
      harrier-oss-v1-0.6b, with `rerank::Reranker` for recall) and dreaming `summarize_fn`.
- [ ] **laurelane** — replace `src/llm_burn.rs` / `src/lfm2_burn.rs` / `src/categorize_burn.rs` with Mummu;
      keep statement structuring, the reconciliation-gated extraction oracle, and the learning categorizer app-side.

## References

- [x] Burn — https://burn.dev · https://github.com/tracel-ai/burn ; `burn-store` safetensors; CubeCL kernels.
- [x] wgpu f16 `SHADER_F16` polyfill — https://github.com/gfx-rs/wgpu/pull/7884
- [x] laurelane's proven Burn slices (Qwen2 / LFM2.5 / MiniLM, byte-identical parity vs Candle) — the extraction source.
- [x] Function-calling small models (2026): Qwen 3.5-9B / Qwen3-A3B MoE + expert CPU-offload; local tool-call reliability.
- [x] Burn multi-device (thread-safe; CUDA / ROCm / Metal / Vulkan / WebGPU + SIMD CPU — primitives, not automatic
      tensor-parallel), Burn 0.20 — https://www.phoronix.com/news/Burn-0.20-Released
- [x] Quantization formats 2026 (GGUF K-quants Q2_K–Q8_0, GPTQ, AWQ, int4/int8; GGUF CPU+GPU hybrid) —
      https://www.digitalapplied.com/blog/gguf-vs-awq-vs-gptq-vs-mlx-llm-quantization-formats-2026
- [x] Burn 0.21 (May 2026): 8× lower framework overhead, differentiable collectives, burn-dispatch, faster
      GEMV/top-k, per-tensor + per-block int8/int4/int2 quant on some backends — https://burn.dev/blog/release-0.21.0/
- [x] wgpu f16 IO polyfill on Vulkan (SHADER_F16 without storageInputOutput16), wgpu PR #7884 — confirmed
      live on the dev box: Vulkan advertises SHADER_F16 on the 4070 Ti SUPER, DX12 does not (2026-07-09 probe).
- [x] colibri — pure-C MoE weight-streaming engine (VRAM/RAM/NVMe hierarchy, MTP speculation, GBNF grammars,
      persistent compressed KV); the 2026-07-30 parity scan's source — https://github.com/JustVugg/colibri
- [x] mistral.rs v0.8.2 — Candle-based Rust serving stack (~50 archs, ISQ/GGUF/GPTQ/AWQ/FP8, PagedAttention,
      MTP speculation, llguidance structured output, LoRA hot-swap, OpenAI+Anthropic APIs, agentic loop); the
      2026-08-21 parity scan's source — https://github.com/EricLBuehler/mistral.rs · https://ericlbuehler.github.io/mistral.rs/
