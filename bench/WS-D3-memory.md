# WS-D3: memory + load (2026-12-18)

Method: `examples/compete <gguf> <dev> ppl slice40k.raw`, one rep per
process, base (origin/main a74e1aa) and branch ALTERNATED per model, 3 rounds.
CPU reps: `flock cpu-bench.lock taskset -c 0-7` (8 threads, bench CCD), cores
0-7 busy % sampled over 1 s before each rep; builds on 8-15. Many CPU reps
had cores 0-7 >15 % busy (other streams) — those are marked; only the
valid ones (<=15 %) are used for speed medians. RSS and load are not
load-sensitive and use all reps. GPU reps alternate, no isolation.

## What was resident

- Host token table: `token_embd` (Q4_K / Q6_K) was dequantized to an f32
  table: 934 MiB (Qwen2.5-1.5B), 537 MiB (LFM2.5-1.2B). LFM2's tied head
  also ran an f32 matmul over that table every token.
- Long-prefill attention materialised `[nh, t, kv]` f32 scores and
  probabilities whole: at t=4096 ~1.6 GiB (Qwen) / ~4.2 GiB (LFM2, 32 heads).
- CUDA: the store dequantized the whole token table to host f32 and copied
  it again on its way to the device (onboard peak 3.7 GiB); mapped blocks
  read for the GPU upload stayed in RSS.

## Changes

1. Host token tables stay in their GGUF blocks (a k-quant site in its own
   group): gathers dequantize only the rows read; a tied head runs the
   native k-quant kernels. Logits bit-identical to main (load-logits, Qwen).
2. Materialised attention runs in query-row slices of <=64 MiB of scores
   (exact: softmax is per row).
3. Accelerator token tables are dequantized from the blocks 32 MiB at a
   time and uploaded as they go; uploaded blocks are madvised out of RSS.

## Results (medians; llama.cpp numbers from bench/COMPETE.md)

| | main | branch | llama.cpp |
|---|---|---|---|
| Qwen CPU peak RSS MiB | 3998-4066 | 1973-1977 | 1912 |
| Qwen CPU load s | 2.21-2.44 | 0.11-0.15 | 0.62 |
| LFM2 CPU peak RSS MiB | 5658-5660 | 1558-1577 | 1343 |
| LFM2 CPU load s | 1.3-2.5 | 0.08-0.09 | — |
| LFM2 CPU tg128 (valid reps) | 24.1, 28.4 | 33.3*, 45.6 | 59.7 |
| Qwen CUDA peak RSS MiB | 4598-4624 | 2282-2293 | 1518 |
| Qwen CUDA load s | 4.06-4.57 | 1.36-1.98 | — |
| LFM2 CUDA peak RSS MiB | 2901-2905 | 2322-2359 | 1117 |
| LFM2 CUDA load s | 2.08-3.15 | 1.12-1.41 | — |

(*busy 50 %, invalid.) PPL: CPU Qwen 9.947-9.976 main vs 9.947-9.989
branch, LFM2 18.786 vs 18.789 — run-to-run spread from tuning choices on
both sides; untuned logits are bit-identical. CUDA PPL identical to 4
digits (9.9234/18.763).
