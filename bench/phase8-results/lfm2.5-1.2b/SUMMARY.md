# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798693805`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `LFM2.5-1.2B-Instruct-Q4_K_M` (16L x 2048d, inter=8192, 387.05s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 131072 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 131072 | 0.46814 | 0.2850 | 0 |
| 3 | 5 | 160 | 131072 | 0.31746 | 0.1393 | 0 |
| 4 | 5 | 160 | 131072 | 0.23038 | 0.1030 | 0 |
| 5 | 5 | 160 | 131072 | 0.16436 | 0.0767 | 0 |
| 6 | 5 | 160 | 131072 | 0.15827 | 0.0967 | 0 |
| 7 | 5 | 160 | 131072 | 0.11224 | 0.0502 | 0 |
| 8 | 5 | 160 | 131072 | 0.10361 | 0.0461 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 33.4616 | 5.4775 | 6.11x |
| Kurtosis | 4.0236 | 3.0061 | 1.34x |
| Cone kappa | 0.3179 | 0.3494 | — |
| Q4 Rel-RMSE | 0.09861 | 0.09701 | 1.02x |
| Q2 Rel-RMSE | 0.65630 | 0.65777 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.38059 |
| Purely Routed (refined) | 8 | 4 | 0.00000 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.13389 |

### Exp 8.6 — Adaptive `expert_route_block` Tolerance Sweep

| Config | eps_block | Blocks M | Boundaries | Mean Capture Gap | Mean Capture |
|---|---:|---:|---|---:|---:|
| B=1 (eps=0.0) | 0.000 | 1 | `[0]` | 0.00000 | 1.00000 |
| adaptive eps=0.005 | 0.005 | 1 | `[0]` | 0.00000 | 1.00000 |
| adaptive eps=0.01 | 0.010 | 1 | `[0]` | 0.00000 | 1.00000 |
| adaptive eps=0.02 | 0.020 | 1 | `[0]` | 0.00000 | 1.00000 |
| adaptive eps=0.05 | 0.050 | 1 | `[0]` | 0.00000 | 1.00000 |
| adaptive eps=0.10 | 0.100 | 1 | `[0]` | 0.00000 | 1.00000 |
| B=L (eps=1.0) | 1.000 | 1 | `[0]` | 0.00000 | 1.00000 |

### Exp 8.7 — Stage 3C Multi-Level Adjust & `.mummu` v2 Round-Trip

| Mode | Initial KL | Best KL | Initial Residual | Best Residual | Payload Bytes |
|---|---:|---:|---:|---:|---:|
| SharedMultiLevel | 0.00000 | 0.00000 | 0.00019 | 0.00019 | 8388608 |
| PerLevelDeltas | 0.00000 | 0.00000 | 0.00019 | 0.00019 | 25165824 |
| Dense Rival (F16) | — | — | — | — | 16777216 |

- **`.mummu` v2 artifact:** `bench/phase8-results/lfm2.5-1.2b/exp8_7_LFM2_5-1_2B-Instruct-Q4_K_M.mummu` (59371520 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`2048`, fwd L2=`0.24212`)

