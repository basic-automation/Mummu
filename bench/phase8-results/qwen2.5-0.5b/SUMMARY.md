# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798693417`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `qwen2.5-0.5b-instruct-q4_k_m` (24L x 896d, inter=4864, 141.76s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 116736 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 116736 | 0.43922 | 0.2391 | 0 |
| 3 | 5 | 160 | 116736 | 0.26463 | 0.0864 | 0 |
| 4 | 5 | 160 | 116736 | 0.18163 | 0.0466 | 0 |
| 5 | 5 | 160 | 116736 | 0.13013 | 0.0298 | 0 |
| 6 | 5 | 160 | 116736 | 0.12917 | 0.0327 | 0 |
| 7 | 5 | 160 | 116736 | 0.09075 | 0.0148 | 0 |
| 8 | 5 | 160 | 116736 | 0.08277 | 0.0162 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 176.2521 | 21.3090 | 8.27x |
| Kurtosis | 10348.2656 | 86.6340 | 119.45x |
| Cone kappa | 0.2850 | 0.3583 | — |
| Q4 Rel-RMSE | 0.09716 | 0.09695 | 1.00x |
| Q2 Rel-RMSE | 0.64814 | 0.65755 | 0.99x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.49794 |
| Purely Routed (refined) | 8 | 4 | 0.31250 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.33981 |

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
| SharedMultiLevel | 0.00702 | 0.00702 | 0.00571 | 0.00571 | 5505024 |
| PerLevelDeltas | 0.00702 | 0.00702 | 0.00571 | 0.00571 | 16515072 |
| Dense Rival (F16) | — | — | — | — | 11010048 |

- **`.mummu` v2 artifact:** `bench/phase8-results/qwen2.5-0.5b/exp8_7_qwen2_5-0_5b-instruct-q4_k_m.mummu` (39178240 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`3072`, fwd L2=`0.51834`)

