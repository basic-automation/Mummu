# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798692881`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `Qwen3.5-2B-BF16` (24L x 2048d, inter=6144, 480.97s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 147456 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 147456 | 0.30342 | 0.3035 | 0 |
| 3 | 5 | 160 | 147456 | 0.20273 | 0.1771 | 0 |
| 4 | 5 | 160 | 147456 | 0.13037 | 0.1095 | 0 |
| 5 | 5 | 160 | 147456 | 0.09335 | 0.0653 | 0 |
| 6 | 5 | 160 | 147456 | 0.09587 | 0.0703 | 0 |
| 7 | 5 | 160 | 147456 | 0.06462 | 0.0349 | 0 |
| 8 | 5 | 160 | 147456 | 0.05985 | 0.0302 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 27.7440 | 6.2194 | 4.46x |
| Kurtosis | 3.9339 | 3.0180 | 1.30x |
| Cone kappa | 0.4138 | 0.4835 | — |
| Q4 Rel-RMSE | 0.09869 | 0.09701 | 1.02x |
| Q2 Rel-RMSE | 0.66001 | 0.65778 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.23452 |
| Purely Routed (refined) | 8 | 4 | 0.23452 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.22081 |

### Exp 8.4 — Natural Louvain E, Skip Hops, LinkMode, Turning Angles & Effective Rank

| LinkMode | H_max | DAG Edges | Pathways | Skip-Hop Paths | Natural E | Modularity Q | Width-0 Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| NormAwareWeights | 1 | 11672 | 1976 | 0 | 12 | 0.5120 | 4/288 |
| NormAwareWeights | 2 | 22837 | 2118 | 2116 | 12 | 0.4903 | 18/288 |
| NormAwareWeights | 3 | 33494 | 2165 | 2165 | 14 | 0.4808 | 34/336 |
| NormAwareWeights | 4 | 43655 | 2220 | 2220 | 14 | 0.4631 | 36/336 |
| FiringCorrelation | 1 | 11776 | 2318 | 0 | 9 | 0.2093 | 38/216 |
| FiringCorrelation | 2 | 23039 | 2549 | 2526 | 11 | 0.2687 | 45/264 |
| FiringCorrelation | 3 | 33789 | 2626 | 2618 | 10 | 0.3092 | 56/240 |
| FiringCorrelation | 4 | 44024 | 2691 | 2683 | 13 | 0.3119 | 74/312 |

- **Turning-angle histogram (["0-30", "30-60", "60-90", "90-120", "120-150", "150-180"] deg):** `[0, 11, 73, 280, 264, 104]`
- **Effective output rank (99.5% energy):** `[61, 63, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 62, 62, 62, 62, 61, 53]` (mean `62.21`)

### Exp 8.5 — Pluggable Curve Families & Adaptive SVD Rank D vs. D=1

| Family | Subspace | Mean D | Energy | Median x_miss | Worst x_miss |
|---|---|---:|---:|---:|---:|
| CubicHermite | adaptive_D | 7.91 | 0.8818 | 1.01676 | 2.18086 |
| QuadraticBSpline(curvo) | adaptive_D | 7.91 | 0.8818 | 1.00000 | 1.04780 |
| Nurbs(curvo,deg=2) | adaptive_D | 7.91 | 0.8818 | 1.00000 | 1.05095 |
| RidgeBestFit(faer,deg=3) | adaptive_D | 7.91 | 0.8818 | 1.08900 | 2.28279 |
| PiecewisePoly(splimes,deg=1) | adaptive_D | 7.91 | 0.8818 | 1.08900 | 1.47568 |
| PiecewisePoly(splimes,deg=2) | adaptive_D | 7.91 | 0.8818 | 1.08900 | 2.15921 |
| PiecewisePoly(splimes,deg=3) | adaptive_D | 7.91 | 0.8818 | 1.08900 | 1.80280 |
| PiecewisePoly(splimes,deg=4) | adaptive_D | 7.91 | 0.8818 | 1.12520 | 4.73818 |
| PiecewisePoly(splimes,deg=5) | adaptive_D | 7.91 | 0.8818 | 1.12520 | 4.29276 |
| PiecewisePoly(splimes,deg=6) | adaptive_D | 7.91 | 0.8818 | 1.12520 | 4.29276 |
| PiecewisePoly(splimes,deg=7) | adaptive_D | 7.91 | 0.8818 | 1.12520 | 4.29276 |
| PiecewisePoly(splimes,deg=8) | adaptive_D | 7.91 | 0.8818 | 1.08900 | 4.74921 |
| CubicHermite | fixed_D=1 | 1.00 | 0.4197 | 1.00000 | 5.74105 |
| QuadraticBSpline(curvo) | fixed_D=1 | 1.00 | 0.4197 | 1.00000 | 1.71905 |
| Nurbs(curvo,deg=2) | fixed_D=1 | 1.00 | 0.4197 | 1.00000 | 2.06280 |
| RidgeBestFit(faer,deg=3) | fixed_D=1 | 1.00 | 0.4197 | 1.00000 | 11.38839 |
| PiecewisePoly(splimes,deg=1) | fixed_D=1 | 1.00 | 0.4197 | 1.00000 | 8.75610 |
| PiecewisePoly(splimes,deg=2) | fixed_D=1 | 1.00 | 0.4197 | 1.30701 | 11.12824 |
| PiecewisePoly(splimes,deg=3) | fixed_D=1 | 1.00 | 0.4197 | 1.18341 | 11.38787 |
| PiecewisePoly(splimes,deg=4) | fixed_D=1 | 1.00 | 0.4197 | 1.18341 | 11.38787 |
| PiecewisePoly(splimes,deg=5) | fixed_D=1 | 1.00 | 0.4197 | 1.18341 | 11.38787 |
| PiecewisePoly(splimes,deg=6) | fixed_D=1 | 1.00 | 0.4197 | 1.21387 | 11.38787 |
| PiecewisePoly(splimes,deg=7) | fixed_D=1 | 1.00 | 0.4197 | 1.30701 | 11.38787 |
| PiecewisePoly(splimes,deg=8) | fixed_D=1 | 1.00 | 0.4197 | 1.30701 | 11.38787 |

### Exp 8.6 — Adaptive `expert_route_block` Tolerance Sweep

| Config | eps_block | Blocks M | Boundaries | Mean Capture Gap | Mean Capture |
|---|---:|---:|---|---:|---:|
| B=1 (eps=0.0) | 0.000 | 7 | `[0, 8, 12, 16, 18, 19, 22]` | 0.00779 | 0.89739 |
| adaptive eps=0.005 | 0.005 | 3 | `[0, 12, 18]` | 0.01098 | 0.89664 |
| adaptive eps=0.01 | 0.010 | 2 | `[0, 20]` | 0.01325 | 0.89207 |
| adaptive eps=0.02 | 0.020 | 2 | `[0, 20]` | 0.01325 | 0.89207 |
| adaptive eps=0.05 | 0.050 | 1 | `[0]` | 0.01239 | 0.89234 |
| adaptive eps=0.10 | 0.100 | 1 | `[0]` | 0.01239 | 0.89234 |
| B=L (eps=1.0) | 1.000 | 1 | `[0]` | 0.01239 | 0.89234 |

### Exp 8.7 — Stage 3C Multi-Level Adjust & `.mummu` v2 Round-Trip

| Mode | Initial KL | Best KL | Initial Residual | Best Residual | Payload Bytes |
|---|---:|---:|---:|---:|---:|
| SharedMultiLevel | 0.00044 | 0.00044 | 0.00145 | 0.00145 | 12582912 |
| PerLevelDeltas | 0.00044 | 0.00044 | 0.00145 | 0.00145 | 37748736 |
| Dense Rival (F16) | — | — | — | — | 25165824 |

- **`.mummu` v2 artifact:** `bench/phase8-results/qwen3.5-2b/exp8_7_Qwen3_5-2B-BF16.mummu` (88760320 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`3072`, fwd L2=`0.32171`)

