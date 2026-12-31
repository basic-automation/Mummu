# Phase 8D Experiment 8.12 — Desktop Benchmark Summary

## Host & Hardware Profile

- **Host**: `DeepThought`
- **CPU**: AMD Ryzen 9 7950X3D 16-Core Processor (16 logical cores, SIMD tier `Avx512Vnni`)
- **Host RAM**: 124.9 GiB total (68.3 GiB available)
- **Selected device**: `cuda`
- **GPU VRAM (NVML)**: 15.99 GiB total (13.48 GiB free, temp Some(27.0) °C)

## 1. Hardware Break-Even $S_{\min}$ (Grouped Ragged $2^a / 2^a + 2^b$ vs Dense)

### `gemma3_1b_ffn` — cpu (Avx512Vnni) (Q4_0) | `d=1152, inter=6912` | Dense: 0.443 ms | $S_{\min}$: Some(20.0)% (interp Some(20.0)%)

| Sparsity (%) | Active / Total Units | Latency (ms) | Dense-Equiv GFLOP/s | Active GFLOP/s | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|
| 0% | 6912 / 6912 | 0.574 | 83.22 | 83.22 | 0.77x |
| 20% | 5504 / 6912 | 0.364 | 131.29 | 104.55 | 1.22x |
| 35% | 4416 / 6912 | 0.353 | 135.47 | 86.55 | 1.26x |
| 50% | 3456 / 6912 | 0.269 | 177.32 | 88.66 | 1.64x |
| 65% | 2432 / 6912 | 0.202 | 236.44 | 83.19 | 2.19x |
| 75% | 1152 / 6912 | 0.099 | 483.57 | 80.59 | 4.48x |

### `qwen35_2b_ffn` — cpu (Avx512Vnni) (Q4_0) | `d=2048, inter=6144` | Dense: 1.068 ms | $S_{\min}$: Some(20.0)% (interp Some(20.0)%)

| Sparsity (%) | Active / Total Units | Latency (ms) | Dense-Equiv GFLOP/s | Active GFLOP/s | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|
| 0% | 6144 / 6144 | 1.666 | 45.31 | 45.31 | 0.64x |
| 20% | 4864 / 6144 | 0.738 | 102.30 | 80.98 | 1.45x |
| 35% | 3968 / 6144 | 0.656 | 115.08 | 74.32 | 1.63x |
| 50% | 3072 / 6144 | 0.540 | 139.81 | 69.91 | 1.98x |
| 65% | 2112 / 6144 | 0.307 | 246.12 | 84.60 | 3.48x |
| 75% | 1024 / 6144 | 0.170 | 442.94 | 73.82 | 6.26x |

### `gemma3_1b_ffn` — gpu (cuda) (F32_CubeCL) | `d=1152, inter=6912` | Dense: 0.061 ms | $S_{\min}$: Some(20.0)% (interp Some(20.0)%)

| Sparsity (%) | Active / Total Units | Latency (ms) | Dense-Equiv GFLOP/s | Active GFLOP/s | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|
| 0% | 6912 / 6912 | 0.029 | 1665.30 | 1665.30 | 2.12x |
| 20% | 5504 / 6912 | 0.021 | 2241.94 | 1785.25 | 2.85x |
| 35% | 4416 / 6912 | 0.020 | 2353.48 | 1503.62 | 3.00x |
| 50% | 3456 / 6912 | 0.020 | 2367.48 | 1183.74 | 3.01x |
| 65% | 2432 / 6912 | 0.020 | 2348.86 | 826.45 | 2.99x |
| 75% | 1152 / 6912 | 0.020 | 2411.70 | 401.95 | 3.07x |

### `qwen35_2b_ffn` — gpu (cuda) (F32_CubeCL) | `d=2048, inter=6144` | Dense: 0.058 ms | $S_{\min}$: Some(20.0)% (interp Some(20.0)%)

| Sparsity (%) | Active / Total Units | Latency (ms) | Dense-Equiv GFLOP/s | Active GFLOP/s | Speedup vs Dense |
|---:|---:|---:|---:|---:|---:|
| 0% | 6144 / 6144 | 0.021 | 3516.42 | 3516.42 | 2.70x |
| 20% | 4864 / 6144 | 0.022 | 3487.18 | 2760.69 | 2.68x |
| 35% | 3968 / 6144 | 0.021 | 3603.87 | 2327.50 | 2.77x |
| 50% | 3072 / 6144 | 0.022 | 3484.12 | 1742.06 | 2.68x |
| 65% | 2112 / 6144 | 0.021 | 3638.43 | 1250.71 | 2.80x |
| 75% | 1024 / 6144 | 0.022 | 3464.78 | 577.46 | 2.66x |

## 2. Mode A vs Mode B Split-35B Execution

- **Model**: 40 layers (20.0 GiB Q4), PCIe 24.0 GB/s, Host DRAM 60.0 GB/s, GPU scratch ring 16 slots (8.0 MiB)
- **Optimal Mode B → Mode A transition `ubatch` by VRAM ratio**: `{"25%_vram": 3, "50%_vram": 3, "75%_vram": 3}`

| VRAM Ratio | Cold Layers | ubatch | Mode A `sync_cuts` | Mode A DMA (MiB) | Mode A Plan (µs) | Mode B Plan | Mode B `handoff_count` | Pred Mode A (µs) | Pred Mode B (µs) | Selected Mode | GPU Prefill Upload |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| 25% | 30 | 1 | 0 | 30.2 | 2318.0 | HostSegment | 1 | 1310.7 | 549.3 | ModeB | false |
| 25% | 30 | 8 | 0 | 30.2 | 2316.5 | HostSegment | 1 | 1310.7 | 4219.3 | ModeA | false |
| 25% | 30 | 32 | 0 | 30.2 | 2184.4 | GpuPrefillUpload | 0 | 1310.7 | 16802.2 | ModeA | true |
| 25% | 30 | 64 | 0 | 30.2 | 2344.0 | GpuPrefillUpload | 0 | 1310.7 | 33579.4 | ModeA | true |
| 50% | 20 | 1 | 0 | 20.2 | 1573.5 | HostSegment | 1 | 873.8 | 374.5 | ModeB | false |
| 50% | 20 | 8 | 0 | 20.2 | 1382.2 | HostSegment | 1 | 873.8 | 2821.2 | ModeA | false |
| 50% | 20 | 32 | 0 | 20.2 | 1393.2 | GpuPrefillUpload | 0 | 873.8 | 11209.8 | ModeA | true |
| 50% | 20 | 64 | 0 | 20.2 | 1400.3 | GpuPrefillUpload | 0 | 873.8 | 22394.6 | ModeA | true |
| 75% | 10 | 1 | 0 | 10.2 | 332.3 | HostSegment | 1 | 436.9 | 199.8 | ModeB | false |
| 75% | 10 | 8 | 0 | 10.2 | 316.7 | HostSegment | 1 | 436.9 | 1423.1 | ModeA | false |
| 75% | 10 | 32 | 0 | 10.2 | 317.7 | GpuPrefillUpload | 0 | 436.9 | 5617.4 | ModeA | true |
| 75% | 10 | 64 | 0 | 10.2 | 364.4 | GpuPrefillUpload | 0 | 436.9 | 11209.8 | ModeA | true |

## 3. Self-Drafting via $\mathcal{H}$ (15%–25% Active Subset, 0 Extra VRAM)

- **Extra VRAM**: `0 bytes` | **3-tok verify ratio**: `Some(0.9686817515162772)` (meets <=1.3x target: `Some(true)`) | **Best verify rows (α=0.75)**: `Some((9, 3.863981756909059))`

| Target Frac | Actual Frac | Draft / Verify Experts | Miss Threshold | Select (µs) | Draft 1-tok (ms) | Plain 1-tok (ms) | Draft/Plain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15% | 16.7% | 6 / 36 | 0.3145 | 0.73 | 0.132 | 0.468 | 0.28x |
| 20% | 19.4% | 7 / 36 | 0.2940 | 0.29 | 0.131 | 0.468 | 0.28x |
| 25% | 25.0% | 9 / 36 | 0.2551 | 0.20 | 0.147 | 0.468 | 0.31x |

| Verify Rows | Draft Tokens | Verify (ms) | Verify/Plain | Net Speedup (α=0.65) | Net Speedup (α=0.75) | Net Speedup (α=0.85) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.438 | 0.94x | 1.36x | 1.44x | 1.52x |
| 3 | 2 | 0.454 | 0.97x | 1.36x | 1.51x | 1.68x |
| 5 | 4 | 0.454 | 0.97x | 1.21x | 1.46x | 1.77x |
| 7 | 6 | 0.474 | 1.01x | 1.01x | 1.29x | 1.68x |
| 9 | 8 | 0.448 | 0.96x | 0.87x | 1.16x | 1.60x |

## 4. Sub-Second Consumer Yield, Elastic Recovery & Starting-State Invariance

- **Yield reaction latency**: median `0.0389 ms`, p95 `0.0602 ms`, max `0.0791 ms` (sub-second `< 1000 ms`: `true`, `< 5 ms`: `true`)
- **Shed / Recovery**: shed 56 stateless experts (448.0 MiB freed), recovered 56 experts (react `0.0446 ms`, bg `mmap` join `0.0004 ms`)
- **Cache safety**: KV invalidations = `0`, Recurrent invalidations = `0`
- **Starting-state invariance (All-Off == All-On == Partial → $A^*$)**: `true`

| Budget Fraction | Budget (MiB) | Converged $|A^*|$ | Invariance Holds | Check Time (ms) |
|---:|---:|---:|---|---:|
| 25% | 128.0 | 16 | true | 0.240 |
| 50% | 256.0 | 32 | true | 0.209 |
| 75% | 384.0 | 48 | true | 0.248 |
| 100% | 512.0 | 64 | true | 0.216 |

## 5. Cross-Base Procrustes / Low-Rank `Bridge` & Capsule Hot-Mount

| Bridge Kind | Host Dim | Capsule Dim | Rank | Probes | Fit Latency (ms) | In Residual | Out Residual | Router Dot Cos (Mean) | Router Dot Cos (Min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Procrustes | 32 | 32 | - | 64 | 0.156 | 3.19e-8 | 3.19e-8 | 1.000000 | 1.000000 |
| Procrustes | 64 | 64 | - | 128 | 1.964 | 3.25e-8 | 3.25e-8 | 1.000000 | 1.000000 |
| Procrustes | 128 | 128 | - | 192 | 10.885 | 3.17e-8 | 3.17e-8 | 1.000000 | 1.000000 |
| LowRank | 64 | 48 | 24 | 128 | 8.029 | 3.92e-1 | 7.58e-1 | 1.000000 | 1.000000 |
| LowRank | 128 | 64 | 32 | 192 | 102.585 | 4.67e-1 | 8.16e-1 | 1.000000 | 1.000000 |

- **`RuntimeOverlayManager` / `OverlaySession` hot-mount** (15 iters): mount `0.84 µs`, zero-copy resolve `0.04 µs`, unmount `3.10 µs`, auto-bridge mount `154.77 µs`
