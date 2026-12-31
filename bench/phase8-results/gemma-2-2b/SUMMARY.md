# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798694577`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `gemma-2-2b-it-Q4_K_M` (26L x 2304d, inter=9216, 769.87s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 239616 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 239616 | 0.29636 | 0.1633 | 0 |
| 3 | 5 | 160 | 239616 | 0.20096 | 0.0600 | 0 |
| 4 | 5 | 160 | 239616 | 0.16157 | 0.0337 | 0 |
| 5 | 5 | 160 | 239616 | 0.10265 | 0.0221 | 0 |
| 6 | 5 | 160 | 239616 | 0.09676 | 0.0144 | 0 |
| 7 | 5 | 160 | 239616 | 0.07208 | 0.0093 | 0 |
| 8 | 5 | 160 | 239616 | 0.06740 | 0.0093 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 30.6404 | 6.8130 | 4.50x |
| Kurtosis | 6.5985 | 3.0619 | 2.16x |
| Cone kappa | 0.3957 | 0.4578 | — |
| Q4 Rel-RMSE | 0.09808 | 0.09698 | 1.01x |
| Q2 Rel-RMSE | 0.65482 | 0.65767 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.37388 |
| Purely Routed (refined) | 8 | 4 | 0.01385 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.01204 |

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
| SharedMultiLevel | 0.00003 | 0.00003 | 0.00007 | 0.00007 | 15335424 |
| PerLevelDeltas | 0.00003 | 0.00003 | 0.00007 | 0.00007 | 46006272 |
| Dense Rival (F16) | — | — | — | — | 30670848 |

- **`.mummu` v2 artifact:** `bench/phase8-results/gemma-2-2b/exp8_7_gemma-2-2b-it-Q4_K_M.mummu` (108113920 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`3328`, fwd L2=`1.44205`)

