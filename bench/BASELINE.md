# Benchmark baseline & budgets

Reference machine: Ryzen 9 7950X3D · 128 GB · **RTX 4070 Ti SUPER 16 GB** (wgpu/Vulkan,
`Fusion<Wgpu>`, **SPIR-V compiler** — `fusion<cubecl<wgpu<spirv>>>` since 2026-07-12).
Bench: `MUMMU_QWEN2_DIR=<qwen2.5-1.5b> cargo bench -p mummu-bench` (criterion, `benches/runner.rs`;
fixed ~36-token ChatML prompt). A change that pushes a budget over its ceiling does not ship; update the
recorded numbers (and this file's date) only on a legitimate improvement.

## Qwen2.5-1.5B-Instruct · single GPU · f32

| Metric | Recorded (2026-08-06) | Budget |
| --- | --- | --- |
| TTFT (fresh cache: full prefill + first token) | 90.9 ms | ≤ 150 ms |
| Prefill @ 2048 tokens (`ttft_prefill_2048`) | **593 ms** | ≤ 900 ms |
| Decode latency (32 greedy tokens, warm KV cache) | 1.921 s → **60.0 ms/token ≈ 16.7 tok/s** | ≥ 10 tok/s |
| Peak GPU memory during the real-inference suite (whole card, ~3.5 GiB desktop ambient → ~8.0 GiB runner) | 11.5 GiB | ≤ 13 GiB whole-card |

## Qwen2.5-1.5B-Instruct · single GPU · **f16** (weights + KV; f32 attention-score island)

| Metric | Recorded (2026-08-06) | Budget |
| --- | --- | --- |
| TTFT (fresh cache: full prefill + first token) | 20.4 ms | ≤ 150 ms |
| Prefill @ 2048 tokens (`ttft_prefill_2048`) | **210 ms** | ≤ 900 ms |
| Decode latency (32 greedy tokens, warm KV cache) | 0.656 s → **20.5 ms/token ≈ 48.8 tok/s** | ≥ 10 tok/s |
| Peak GPU memory during decode (whole card, 3.1 GiB ambient → **~3.6 GiB runner**, 2026-07-11 measure) | 6.75 GiB | ≤ 8 GiB whole-card |

Gated by `mummu-bench/tests/budget_f16.rs`, which lives in its **own test binary** — one dtype alias
per process is what makes the row above real, and the gate asserts `logits.dtype() == F16` so a
policy-poisoned run fails loudly instead of quietly reporting f32 numbers. Its budgets are set
against what *it* measures, not the criterion row: **21 ms TTFT / 16.9 tok/s** (budgets 60 ms /
12 tok/s). The ~3× decode gap against criterion's 48.8 tok/s is warm-up, not contradiction — a single
32-step burst never leaves f16 autotune, so the gate number is roughly what the first 32 tokens of a
cold f16 session cost and criterion's is steady state. Two honest numbers for the same path, recorded
together so the gap is not mistaken for drift (the OLMoE rows below do the same).

**2026-08-09: the warm-up gap is now a curve, not an inference — and it is exactly one burst deep.**
`mummu-bench/tests/warmup_f16.rs` measures what the two rows above could only bracket: a cold f16
process, no warm-up pass, then 8 bursts of 32 decode steps, each burst a fresh cache + untimed
prefill (criterion's `decode_32_tokens` sample, replicated so KV length is constant across bursts —
decoding 256 *consecutive* tokens instead confounds warm-up with attention length and reads ~20 %
low by the last burst). Two runs, same session:

| cumulative tokens | 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| run A, tok/s | 12.5 | 37.4 | 38.8 | 36.7 | 38.1 | 37.4 | 36.8 | 37.6 |
| run B, tok/s | 16.3 | 41.1 | 39.7 | 39.3 | 40.3 | 40.6 | 41.3 | 40.3 |

The first 32 tokens cost **2.5–3.0×** steady state and the curve is flat from token 33 on. That
settles the shape of the gap: `budget_f16.rs`'s number IS the first burst (15.5–16.3 tok/s measured
the same session), and nothing beyond one burst is recoverable in-process. It also names what the
cost is *not*: CubeCL already persists **autotune** choices across processes by default
(`[cubecl.autotune] cache` defaults to `target` — this repo's live cache is
`crates/mummu-bench/target/autotune/`), so what is left is per-process kernel compilation and
pipeline creation, which the wgpu runtime caches nowhere — `CompilationCache` is wired for the CUDA
and HIP runtimes only in cubecl 0.10, and `[cubecl.compilation] cache` is inert on our path. No
configuration carries it; only spending it earlier does, which is what `CausalLm::warm_up` is for.
Proof it works (`mummu-bench/tests/warmup_api_f16.rs`): after one `warm_up(&ids, 32, …)` costing
**4.21 s**, a cold process's FIRST burst runs at **41.9 tok/s** against the next burst's 41.0 —
a ratio of 1.02× where the un-warmed ratio is 0.33×.

**2026-08-09: a stale autotune cache silently cost 21–27 % of f16 decode.** Found while measuring the
above, and it is the reason a persisted cache is not a free win. The day's first budget run happened
on a contended machine (it measured 9.1 tok/s f32 and failed its own gate before recovering to 13.1
on a re-run); autotune tuned under that contention, wrote its picks to
`crates/mummu-bench/target/autotune/`, and **every later process loaded those picks and never
re-tuned**. Deleting the directory and re-running the same code on the same machine:

| criterion `decode_32_tokens` | stale cache | after deleting the cache |
| --- | --- | --- |
| f32 | 1.9646 s | 1.9797 s (unchanged) |
| f16 | 1.0279 s | **0.8109 s / 0.8371 s** (two runs) |

f32's picks were unaffected; f16's were not. The operational rule: **delete the autotune cache before
believing an f16 regression**, the same way the 2026-07-24 note says to re-run after a config change.
The general lesson for the runner — a persistent autotune cache makes a bad tune permanent and
silent, with no invalidation and no re-tune trigger — is a ROADMAP item, not something a benchmark
file can fix.

**2026-08-09 re-measure (context for the rows above, budgets unchanged).** Full criterion run on the
same idle-ish machine (~15 % ambient host CPU from other work), fresh autotune cache: f32 TTFT
98.2 ms / prefill@2048 597 ms / decode 61.8 ms/token, and f16 TTFT 24.9 ms / prefill@2048 241 ms /
decode 27.1 ms/token. The f32 rows reproduce the 2026-08-06 record within 3–8 %; the f16 rows read
15–32 % slower. That asymmetry is the dispatch-bound thesis showing up as *sensitivity*, and it was
measured directly rather than assumed: adding 8 spinning threads (host CPU 15 % → 37 %) costs f32
**+3.2 %** and f16 **+9.8 %** — f16 does ~3× less GPU work per dispatch, so the same host-side
sequencing is ~3× more of its per-token time. The recorded columns are left at 2026-08-06 because
today's machine was not quieter, not because today's numbers are wrong.

**2026-08-06 re-measure, then bisected — and the old f16 rows were never f16.**
Both tables were re-run on an idle card (criterion, three runs each, unchanged shipping code) because
the flash-attention evaluation below needed an honest control, and they came back far from the
2026-07-12 record: f16 decode 54.5 → **20.5 ms/token**, f16 TTFT 97.2 → **20.4 ms**, while f32 decode
went the *other* way, 54.3 → 60.0. Neither move was a mystery for long — the 2026-07-12 tree
(`e44debf`) and the pre-2026-07-30 tree (`c1826e7`) were checked out and benched on the same idle
machine the same day:

| tree | f32 decode | f16 decode |
| --- | --- | --- |
| `e44debf` (2026-07-12, recorded 54.3 / 54.5) | 60.1 ms/token | 60.2 ms/token |
| `c1826e7` (just before the 2026-07-30 dtype pinning) | 60.0 ms/token | **panics `DTypeMismatch`** |
| HEAD (2026-08-06) | 60.0 ms/token | **20.5 ms/token** |

Two conclusions, and the second one retires a standing belief:

1. **f32 never regressed.** The same 2026-07-12 code reads 60.1 ms/token today. The 54.3 recorded then
   is not reproducible from that tree now, so it was machine state (driver, OS, background load),
   never a Mummu change. f32 decode has been ~60 ms/token on this card the whole time.
2. **The old f16 bench rows were f32 runs wearing an f16 label.** This bench instantiates `Gpu` and
   then `GpuF16` in one process; before the dtype pinning, the f32 leg locked the per-device default
   dtype policy and the "f16" model ran in f32 — which is exactly why 2026-07-11 and 2026-07-12
   recorded f16 as *matching f32 to a tenth of a millisecond* (70.9 vs 70.7, then 54.5 vs 54.3). Once
   the loaders started taking `target_float` from the TYPE (2026-07-23) the mismatch became loud
   instead of silent — hence the `DTypeMismatch` panic at `c1826e7` — and the 2026-07-30 pinning of
   every runtime creation site fixed it. **Real f16 decode is 2.9× faster than f32**, and always was;
   the bench simply could not see it. (The f16 VRAM figures below are unaffected: they were measured
   by `real_f16.rs`, which runs one alias per process and so was always genuinely f16.)

The SPIR-V compiler (burn `vulkan` feature) cut decode latency **23%** on both dtypes
(70.7 → 54.3 ms/token) at the cost of ~9 ms TTFT (88.4 → 96.7 ms, still ⅔ under its ceiling); parity
held byte-identically (max |Δlogit| 2.670e-5, Ollama greedy leg exact). **The "f16 buys VRAM, not
speed" reading from that run was wrong, and the bisect above says why** — the f16 row it rested on
was an f32 run. f16 decodes at 20.5 ms/token against f32's 60.0, so f16 is the fast path as well as
the small one. What survives is the *f32* reading: 60 ms/token streams ~6.2 GB of f32 weights at
~103 GB/s against the card's ~672 GB/s, so that path is dispatch-bound, not bandwidth-bound.

## Feature sets: every recorded number now names the one it came from

`fusion` and `vulkan-spirv` change which kernels run and which compiler emits them, so numbers from
the two sets are **not** interchangeable. Since 2026-08-28 `mummu-bench` forwards both as its own
features (`--no-default-features --features vulkan-spirv` against the default `fusion+vulkan-spirv`),
and every GPU gate prints the set it was compiled under beside its numbers —
`[budget/fusion+vulkan-spirv] TTFT ...`, `[budget/f16/vulkan-spirv] ...`. The label comes from
`cfg!`, so it cannot drift from the build. This exists because this file has already recorded a
mislabeled measurement once: the 2026-07-11 and 07-12 "f16" rows were f32 runs wearing an f16 label,
and nothing in the transcript said so.

**Running both sets is one command since 2026-12-29: `tools/gates.sh`.** It discovers the gates
(`parity_*`, `*_gate`, `intelligibility_*`, `budget_*` test binaries — the qwen4exp recorder
excluded, it writes the fixture), runs each arm to completion even if the first fails, counts
fixture skips per arm so a skip cannot read as a pass (`--require-fixtures` makes skips fail, for
release testing), and prints both arms' `[parity...]`/`[budget...]` lines for this table.
`cuda` has since joined mummu's defaults, so the arms hold it equal and flip only `fusion`:
default `fusion+vulkan-spirv+cuda` against `--no-default-features --features vulkan-spirv,cuda`
(`--plain` adds the 2026-08-28 `vulkan-spirv`-only column). `mummu-bench` now forwards `cuda` too
and its label names it — before, a bench "default" number lacked the feature a mummu "default"
number had. The table below is still the 2026-08-28 measurement, under the sets of its day; the
current arms' numbers are **not measured** until the next gate run on the reference card, and the
unmeasured budget cells stay unmeasured until then — wiring is not a measurement.

| Measured 2026-08-28, burn 0.22.0-pre.3 | fusion+vulkan-spirv | vulkan-spirv |
| --- | --- | --- |
| GGUF parity, qwen2 Q4_K_M, max abs delta logprob vs llama.cpp | 2.6619045283301324e-1 | 2.66160628951464e-1 |
| GGUF parity, qwen3 Q4_K_M, same | 4.015074138812089e-1 | 4.015169464318422e-1 |
| GGUF parity, top-5 ids + 24-token greedy | exact / byte-identical | exact / byte-identical |
| `parity_gguf` wall clock, warm build, both qwen legs | 167 s | 43 s |
| f32 budget row (TTFT / decode / prefill@2048) | 86.8 ms / 12.8 tok/s / 605 ms | **not measured** |
| f16 budget row | **not measured** | **not measured** |

The f32 budget row above was taken earlier in the same run, before the label landed, so it is
labelled by invocation (`cargo test -p mummu-bench` with default features) rather than by its own
transcript line — the last row in this file that will be.


The unmeasured cells are unmeasured, not unchanged: the card on this box is shared with a
warm-resident production `mummu-serve` and sat at 15296 of 16376 MiB held (1079 free) for the rest of
the run. That is now a reported skip rather than a silent wait or a flake — the gates read live free
VRAM through `mummu::vram` (NVML) at entry and print e.g. `[budget] SKIPPED, not a regression: needs
8192 MiB of VRAM, card has 1079 MiB free (15296 of 16376 MiB held by every process on this machine)`,
then return without loading weights. A box that cannot report VRAM at all is unaffected: no reading
means run, exactly as before. Needs are per row, from this file: 8192 MiB for the f32 gate (~8.0 GiB
runner inside an 11.5 GiB whole-card peak) and 3686 MiB for the f16 one (~3.6 GiB inside 6.75).

Also settled on 0.22.0-pre.3: the default (`fusion`) set can run a parity gate again. On 0.22.0-pre.2
it could not complete a single forward (`burn-fusion stream/execution/ordering.rs:49`, "Ordering is
bigger than operations"), which is why every number recorded here before this date came from a stack
that would not run the shipping default.

## Qwen2.5-0.5B-Instruct · CPU (burn-flex) · f32

| Metric | Recorded (2026-07-10) | Budget |
| --- | --- | --- |
| Decode (8 greedy tokens, warm KV cache; `mummu-bench/tests/budget_cpu.rs`) | **11.7 tok/s** | ≥ 6 tok/s |

## OLMoE-1B-7B-0125-Instruct · CPU (burn-flex) · f32 from Q4_K_M GGUF

The MoE tier (64 experts, top-8 routing; 1B active / 7B total). Budgeted in **seconds per token**, not
tok/s: the dense-mask expert forward computes every expert for every token, so decode touches all 7B
params rather than the 1B the routing implies — this row is the number the routed-compute work in
ROADMAP P2 has to beat. GPU is out of reach until keep-quantized VRAM (P9): ~28 GB resident in f32.

| Metric | Recorded (2026-08-03) | Budget |
| --- | --- | --- |
| Load (dequantize ~7B params to f32; `mummu-bench/tests/budget_moe.rs`) | **81.9 s** | ≤ 300 s |
| Decode (4 greedy tokens, warm KV cache) | **0.76 s/token** | ≤ 2.0 s/token |

End-to-end (`tests/real_olmoe.rs`, prefill included and amortized over a 6-token answer) reads
1.15 s/token — the same path, measured the way a caller experiences it rather than warm-cache steady
state. Use the 0.76 s/token row for regression comparisons; both are recorded so the gap is not
mistaken for drift.

Notes
- 2026-08-06: **burn 0.21's fused `attention` op (CubeCL flash attention) was measured and rejected.**
  Swapping the explicit q·kᵀ → scale → mask → f32-softmax → ·v chain for one
  `tensor::module::attention(…, is_causal: true)` dispatch is a drop-in — same default `1/sqrt(hd)`
  scale, same bottom-right causal alignment, and the kernel keeps the f32 island itself
  (`AccumulatorPrecision::Strict(F32)`) — and it passed a new equivalence unit test against the
  explicit formulation. It still does not ship, because the A/B (criterion, same session, idle card,
  two runs per arm) says it costs more than it buys on this hardware:

  | metric | explicit (shipping) | fused SDPA | delta |
  | --- | --- | --- | --- |
  | f32 TTFT (36 tok) | 90.9 ms | 91.9 ms | +1.1 % |
  | f32 prefill @ 2048 | 593 ms | 629 ms | **+6.0 %** |
  | f32 decode | 60.0 ms/token | 61.1 ms/token | +1.8 % |
  | f16 TTFT (36 tok) | 20.4 ms | 16.7 ms | **−18 %** |
  | f16 prefill @ 2048 | 210 ms | 164 ms | **−22 %** |
  | f16 decode | 20.5 ms/token | 22.9 ms/token | **+11 %** |

  The one real win is f16 prefill, where the accelerated flash kernel's plane matmuls have tiles to
  fill. Decode is `seq_q = 1` — a matvec with no tile reuse, where flash's machinery is pure overhead
  and (the leading hypothesis) an opaque op the Fusion backend cannot absorb into the surrounding
  stream the way it absorbs the explicit chain's scale/mask/softmax/cast. f32 loses everywhere for
  want of an accelerated path to exploit. Adopting only the winning quadrant would mean a
  dtype-conditional fork in the hottest leaf function, on a path no strict parity gate covers (the
  gates run f32 and GGUF-dequant-to-f32), so it waits for a deliberate decision with f16 parity
  coverage behind it. Re-measure after the burn 0.22 / wgpu 30 bump: wgpu 30 lifts `SHADER_F16` to
  WGSL, which changes which kernels are even candidates here.
- 2026-08-09: **the f16-prefill quadrant was implemented, re-measured, and rejected — this time on
  CORRECTNESS.** With the f16 parity legs in place (`tests/parity_f16.rs`, shipped the same run), the
  conditional was built exactly as scoped (`t > 1 && f16 && masked` picks the fused kernel; every
  other call keeps the explicit chain) and **the win reproduced**, two runs per arm, f32 as an
  untouched control:

  | metric | explicit (control) | fused f16 prefill | delta |
  | --- | --- | --- | --- |
  | f16 TTFT (36 tok) | 24.9 / 24.6 ms | 21.0 / 20.8 ms | **−15.6 %** |
  | f16 prefill @ 2048 | 240.6 / 239.5 ms | 224.2 / 221.3 ms | **−7.2 %** |
  | f16 decode | 868.7 / 792.8 ms | 822.3 / 791.1 ms | noise (path not taken) |
  | f32 TTFT / prefill@2048 / decode | 98.2 ms / 597.3 ms / 1.9787 s | 98.0 ms / 598.5 ms / 1.9877 s | control, unmoved |

  Then the parity gate killed it: **Qwen2.5-1.5B Q4_K_M on `GpuF16` returns non-finite logits through
  the fused kernel**, while the identical weights through the explicit chain are llama.cpp-identical.
  The 2026-08-06 note above assumed the f32 score island survives inside the kernel
  (`AccumulatorPrecision::Strict(F32)`); it does not, for the very model whose q·kᵀ overflow motivated
  that island — the fused path reproduces the pre-island 2026-07-11 NaN. And it is model-dependent:
  **Qwen3-0.6B passed** the same fused path (top-3 exact, greedy byte-identical, max |Δlogprob|
  3.9386e-1 vs the explicit 3.9386e-1), which is precisely what makes it unshippable in a shared leaf —
  correct for narrow models, silently NaN for wide ones. Reverted. The standing lesson: **run
  `tests/parity_f16.rs` before the A/B, not after** — the measurement was never the hard part.
- 2026-07-11: the f32 attention-score island (NaN fix for f16) coincided with an f32 *improvement*
  (TTFT 100.5 → 88.4 ms, decode 13.3 → 14.1 tok/s) — softmax now always runs in f32 with fusion
  re-tuning around it; both budget gates re-passed (`budget.rs` 96.8 ms / 10.2 tok/s, `budget_cpu.rs`
  8.66 tok/s measured concurrently with the GPU bench).
- Effective weight-streaming bandwidth at ~71 ms/token over ~6.2 GB of f32 weights is ~88 GB/s vs the
  card's ~672 GB/s — the decode path is kernel/dispatch-bound, not bandwidth-bound. The CubeCL SPIR-V
  compiler feature (ROADMAP P6) is the identified lever.
- 2026-08-03: a routed-expert **gather** for the single-token decode step (device-side `select` of the
  8 routed slices — numerically the dense path minus its exactly-zero terms) measured **1.58 s/token vs
  the dense path's 1.15** on the end-to-end harness, so it was rejected under this file's rule and
  reverted: the ~200 MB per-layer gather copy costs more than the dense matmul it removes. Routes left
  open are in the ROADMAP P2 item.
- `harness_smoke` (sub-ns) exists only to keep `cargo bench` green without the multi-GB weights.
