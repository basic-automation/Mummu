# 35B same-file comparison: Mummu vs llama.cpp vs Strata (2026-12-20)

Model: Qwen4-35B-A3B UD-Q5_K_XL (Unsloth), architecture `qwen4exp`, 41 blocks,
256 experts. Files: `~/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-0000{1,2}-of-00002.gguf`
(43.2 GB). Mummu and llama.cpp load that split pair. Strata loads its own
prepared `trunk40-UD-Q5_K_XL.gguf` (the trunk of the same weights, repacked
by Strata) plus shard 2 for the experts and PLE, with its config's settings:
int8 KV, speculative depth 2, expert cache auto, 2 GiB VRAM reserve.

Machine: Ryzen 9 7950X3D (SMT off), RTX 4070 Ti SUPER 16 GB, 124 GB RAM.
Mummu at `35dbad8` + `examples/q4exp-bench.rs`. llama.cpp `e1d0e16` (CPU and
CUDA builds). Strata engine 0.1.75 via its OpenAI API on :8080.

## Method

Every timing run was inside an exclusive `gate/mummu-time` window. Raw files
and the window scripts are in `bench/raw-35b-2026-12-20/`.

| Window | Opened (load) | Closed | What |
|---|---|---|---|
| w1 | 00:49:13 (13.25) | 01:02:57 | Mummu CPU x3, llama.cpp CUDA (`-ncmoe 32 -t 16`) x3, llama.cpp CPU x3, alternating; Mummu GPU x1 |
| w2 | 01:15:53 (11.37) | 01:16:45 | Strata alone, 3 reps. Reps 2-3 reused the identical prompts, so they hit Strata's prefix cache. Kept only as the warm-cache figure. |
| w3 | 01:36:58 (9.21) | 01:37:31 | llama.cpp CUDA flag sweep (invalid flag, no data); Mummu GPU x2 (both failed, see below) |
| w4 | 01:44:49 (12.85) | 01:47:57 | llama.cpp CUDA fit sweep: `-ncmoe 24/28`, load mode `auto/none`, `-t 16/8` |
| w5 | 02:07:23 (9.83) | 02:08:30 | llama.cpp CUDA, best config `-ngl 99 -ncmoe 24 -lm none -t 8`, 3 reps |
| w6 | 02:19:28 (15.91) | 02:20:33 | Strata alone, 5 reps. Each rep starts every prompt with a unique nonce, so no rep reuses another rep's prefix. |

- CPU reps ran under `taskset -c 0-7` with 8 threads. Cores 0-7 were 0.9-2.3% busy before each rep.
- Mummu uses `examples/q4exp-bench`, which calls `models::qwen4exp::load_from_gguf` and `CausalLm::forward`. It runs synthetic token ids (no GGUF tokenizer in this file). TTFT = prefill plus one decode step. tg = 32 decode steps after a 16-token prefill.
- llama.cpp numbers come from `llama-bench` with `-r 1` per rep. llama.cpp TTFT is derived as pp time plus one tg step.
- Strata is measured end to end over HTTP with streaming. TTFT runs from the request to the first content token. tg = (completion tokens - 1) / (last - first token time). Thinking is disabled per request.
- Strata's prompt token counts include its chat template, so its "128/512/4096" prompts are 141/458/3431 tokens.
- RSS is peak resident memory (`ru_maxrss`; for Strata, cgroup `memory.peak`, which includes page cache). VRAM is the device-wide peak during the run, sampled every 0.5 s; it includes about 0.9 GB held by desktop processes.

## Results (medians; min-max where more than one rep)

| Metric | Mummu CPU | Mummu CUDA | llama.cpp CPU | llama.cpp CUDA (ncmoe 24) | Strata (CUDA + host experts) |
|---|---|---|---|---|---|
| decode tok/s | 2.56 (2.55-2.64) | 4.59 (1 of 3 runs completed) | 10.9 (10.5-11.2) | 44.7 (42.6-46.2) | 54.7 (46.1-69.9), short-prompt tg128 |
| prefill tok/s pp128 | ~26 (from TTFT) | ~9 | 113 (113-114) | 451 (430-455) | n/a (HTTP) |
| prefill tok/s pp512 | ~32 | ~37 | 126 (125-127) | 1333 (1317-1357) | n/a |
| prefill tok/s pp4096 | not run | not run | 111 (110-112) | 1429 (1424-1434) | n/a |
| TTFT 128 ms | 4847 (4732-7661) | 14964 | ~1220 (derived) | ~310 (derived) | 496 (461-937) |
| TTFT 512 ms | 15769 (15743-16993) | 13789 | ~4150 | ~405 | 648 (527-709) |
| TTFT 4096 ms | not run | not run | ~37000 | ~2890 | 1070 (1005-1098) |
| 2nd-turn TTFT ms (prefix reuse, ~500-token history) | no server path | no server path | n/a | n/a | 216 (194-311) |
| load s | 9.15 (9.0-10.2) | 12.3 | ~ (llama-bench, not split out) | ~ | 24 s to ready |
| peak RSS MiB | 13416 | 6567 | 27560 | 21886 | 39200 (cgroup, incl. page cache) |
| peak VRAM MiB (device) | 0 | 15876 (full) | 0 | 14817 | 13893 |

## Findings

1. [Certain] Mummu does not run this file through the shared pool. `onboard::onboard_gguf` has no `qwen4exp` arm. That path refuses with "architecture qwen4exp not onboarded yet". The numbers above come from the separate `models::qwen4exp` loader: an f32 trunk plus on-demand expert banks. That loader is not the shared ExpertPool / IR graph, and `auto` skips tuning ("no GGUF tokenizer, auto-tune skipped"). Onboarding `qwen4exp` into the shared pool is the prerequisite for any optimisation here.
2. [Certain] On CUDA, Mummu's f32 trunk fills the 16 GB card. One of three runs completed, and it panicked with an out-of-device-memory error on exit. The other two died with "activation readback ... Memory location was never initialized" (out of memory). There is no expert offload policy comparable to `--n-cpu-moe`.
3. [Certain] Decode: Mummu reaches 0.23x llama.cpp CPU, 0.10x llama.cpp CUDA and 0.08x Strata.
4. [Certain] Strata beats llama.cpp CUDA on decode (54.7 vs 44.7 tok/s, with speculation on) and on TTFT at 4096 tokens (1070 vs ~2890 ms). It loses at 128 tokens (496 vs ~310 ms); [Likely] that 128-token TTFT is mostly fixed per-request HTTP and server overhead. Strata is the only engine with measured prefix reuse: a second turn costs 216 ms against 664 ms for the first.
5. [Certain] Setting llama.cpp's CUDA thread count matters. With the default `-t 16`, its decode collapsed to 1.4-1.8 tok/s; [Likely] the host expert threads collide with CUDA's host thread. `-t 8` gave 44.7. `-lm none` (read rather than mmap) raised pp512 from 680-745 to 1099-1357.
6. Not measured: perplexity or KL on this file for any engine; Mummu pp4096; llama.cpp load time on its own; Strata prefill tok/s outside TTFT.
