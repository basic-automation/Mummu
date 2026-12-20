# CUDA first-request TTFT (WS-T5, 2026-12-19, branch claude/ws-t5)

Probe: `crates/mummu/examples/ttft-profile.rs <gguf> cuda <len,len,...>`:
load + `tune_graph` (as a server does), then each listed prompt length once
through the real driver (`capture::generate_auto`) as the first request of
that length in the process, then the whole list again (steady state).

## What a new prompt length cost on main

On main, the first request at a prompt length the process had not seen yet
paid 0.6-10 s (qwen2.5 300 tokens: 9.1 s; 200: 3.6 s; 256: 2.5 s; 128:
1.0 s), in every process, at every restart. Two causes, both per process and
neither tied to the length's exact value:

1. **Kernel compiles.** CubeCL's compiled-kernel cache (`[compilation]
   cache`) defaults to off, so every process NVRTC-compiles each fused
   kernel it meets; a new prompt length meets new fused kernels.
2. **k-quant prefill route race per site.** Each native k-quant `Site`
   raced its integer vs dequantized prefill arm on first use of a row
   bucket (m rounded up to a power of two), once per site: ~200 sites x 8
   synced runs, ~1-2 s per new bucket, every process.

The earlier fix (warm the driver at 128 and 512 tokens at load) only hid
these at the benchmark's two lengths and added 6-12 s to every accelerator
`tune_graph`. It is removed.

## Fix (generic, no model code, no env var)

- `backend::configure_runtime` (called by every GPU device constructor and
  `onboard_gguf`): settle CubeCL's discovered config with the compiled-kernel
  cache on (`try_set`, so an application's own config still wins). Kernels
  compile once per machine + driver + build.
- `kquant::Site::forward`: the route verdict is keyed by what the race's
  timing depends on (block kind, [in x out], row bucket, machine, device),
  shared by every site of that shape and persisted via `crate::persist`
  (not written when the machine is busy). One race per shape and bucket per
  machine instead of per site per process. The race itself is unchanged.

## Measured (one mummu-time window, 21:13:57-21:19:35, load 11.7 at open)

Fresh process per rep, base (origin/main adc0809 + probe) and branch
alternating, 5 reps each. Rep 1 of the branch is the cold machine (empty
caches for this build); medians are reps 2-5. ms.

| model | len | base first | branch first | base steady | branch steady |
|---|---|---|---|---|---|
| qwen2.5 | 77 | 910 | 62 | 33 | 31 |
| qwen2.5 | 128 | 999 | 40 | 32 | 32 |
| qwen2.5 | 200 | 3566 | 111 | 45 | 43 |
| qwen2.5 | 256 | 2547 | 69 | 45 | 47 |
| qwen2.5 | 300 | 9122 | 211 | 247 | 55 |
| qwen2.5 | 512 | 645 | 83 | 70 | 70 |
| qwen2.5 | 700 | 4832 | 194 | 108 | 105 |
| qwen2.5 | 1000 | 672 | 138 | 125 | 125 |
| LFM2.5 | 77 | 1745 | 92 | 654 | 23 |
| LFM2.5 | 128 | 1763 | 45 | 25 | 25 |
| LFM2.5 | 200 | 2444 | 63 | 183 | 31 |
| LFM2.5 | 256 | 1726 | 49 | 31 | 31 |
| LFM2.5 | 300 | 10276 | 181 | 246 | 42 |
| LFM2.5 | 512 | 600 | 58 | 49 | 49 |
| LFM2.5 | 700 | 3619 | 151 | 72 | 70 |
| LFM2.5 | 1000 | 718 | 97 | 94 | 91 |

Load: onboard qwen 1064 -> 1043 ms, LFM 738 -> 710 ms (unchanged);
`tune_graph` qwen 3031 -> 346 ms, LFM 2294 -> 181 ms (persisted route
verdicts, no driver warm-up). Cold machine (branch rep 1): first requests
0.2-9 s, like base, once per machine and build.

Still open: steady TTFT (qwen 32 ms at 128, 70 at 512; llama.cpp 13.7 / 33)
is prefill kernel time plus the argmax drain; a first request still costs
~10-140 ms over steady (in-process fusion planning and the first captured
step). LFM2 is not statically capturable.

## Quality (window 22:04:25-22:10:44, load 12.2 at open)

`examples/xkl`, CUDA, wikitext-2 test, ctx 512, 40 chunks, 10200 scored
tokens, llama.cpp's own tokens and chunks. Both builds take the dequantized
arm at every site (base: 196 / 92 per-site races, all dequantized; branch: 0
races, persisted verdicts, dequantized), so the math is the same.

| model | base PPL | branch PPL | llama.cpp PPL | KL (branch) | top-1 |
|---|---|---|---|---|---|
| qwen2.5 | 9.567564 | 9.567547 | 9.607528 | 0.006242 | 0.9561 |
| LFM2.5 | 18.364641 | 18.364738 | 18.487044 | 0.004483 | 0.9607 |

Relative PPL change branch vs base: -0.0002% / +0.0005% (run-to-run GPU
reduction order, far inside 1 paired sigma). No lossy or quality-raising
choice is made; the 3%/3% budgets are untouched.
