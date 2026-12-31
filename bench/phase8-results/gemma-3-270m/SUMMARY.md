# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798691386`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `gemma-3-270m-it-Q4_K_M` (18L x 640d, inter=2048, 51.37s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 36864 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 36864 | 0.24029 | 0.2962 | 0 |
| 3 | 5 | 160 | 36864 | 0.13721 | 0.1663 | 0 |
| 4 | 5 | 160 | 36864 | 0.11442 | 0.1595 | 0 |
| 5 | 5 | 160 | 36864 | 0.07704 | 0.1025 | 0 |
| 6 | 5 | 160 | 36864 | 0.06117 | 0.0837 | 0 |
| 7 | 5 | 160 | 36864 | 0.05217 | 0.0729 | 0 |
| 8 | 5 | 160 | 36864 | 0.05246 | 0.0662 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 19.1663 | 5.9905 | 3.20x |
| Kurtosis | 7.9195 | 3.1906 | 2.48x |
| Cone kappa | 0.5640 | 0.6297 | — |
| Q4 Rel-RMSE | 0.10109 | 0.09692 | 1.04x |
| Q2 Rel-RMSE | 0.65785 | 0.65771 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.22910 |
| Purely Routed (refined) | 8 | 4 | 0.15102 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.21017 |

### Exp 8.4 — Natural Louvain E, Skip Hops, LinkMode, Turning Angles & Effective Rank

| LinkMode | H_max | DAG Edges | Pathways | Skip-Hop Paths | Natural E | Modularity Q | Width-0 Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| NormAwareWeights | 1 | 8594 | 1717 | 0 | 9 | 0.4982 | 0/162 |
| NormAwareWeights | 2 | 16703 | 1875 | 1872 | 11 | 0.4229 | 26/198 |
| NormAwareWeights | 3 | 24332 | 1977 | 1977 | 12 | 0.4176 | 51/216 |
| NormAwareWeights | 4 | 31467 | 2035 | 2035 | 14 | 0.4103 | 107/252 |
| FiringCorrelation | 1 | 8702 | 1874 | 0 | 6 | 0.2298 | 15/108 |
| FiringCorrelation | 2 | 16891 | 2032 | 2004 | 8 | 0.2542 | 25/144 |
| FiringCorrelation | 3 | 24571 | 2098 | 2089 | 10 | 0.2937 | 59/180 |
| FiringCorrelation | 4 | 31735 | 2139 | 2136 | 13 | 0.3004 | 111/234 |

- **Turning-angle histogram (["0-30", "30-60", "60-90", "90-120", "120-150", "150-180"] deg):** `[0, 6, 34, 215, 220, 80]`
- **Effective output rank (99.5% energy):** `[54, 55, 52, 55, 57, 57, 57, 57, 57, 57, 55, 56, 55, 53, 52, 50, 48, 51]` (mean `54.33`)

### Exp 8.5 — Pluggable Curve Families & Adaptive SVD Rank D vs. D=1

| Family | Subspace | Mean D | Energy | Median x_miss | Worst x_miss |
|---|---|---:|---:|---:|---:|
| CubicHermite | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| QuadraticBSpline(curvo) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.47919 |
| Nurbs(curvo,deg=2) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.47151 |
| RidgeBestFit(faer,deg=3) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.03030 |
| PiecewisePoly(splimes,deg=1) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=2) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=3) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=4) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=5) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=6) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=7) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| PiecewisePoly(splimes,deg=8) | adaptive_D | 6.34 | 0.9581 | 1.00301 | 2.44341 |
| CubicHermite | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 15.21686 |
| QuadraticBSpline(curvo) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 38.39301 |
| Nurbs(curvo,deg=2) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 52.75077 |
| RidgeBestFit(faer,deg=3) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 13.96068 |
| PiecewisePoly(splimes,deg=1) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 15.21686 |
| PiecewisePoly(splimes,deg=2) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 15.21686 |
| PiecewisePoly(splimes,deg=3) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 15.21686 |
| PiecewisePoly(splimes,deg=4) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 39.13469 |
| PiecewisePoly(splimes,deg=5) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 128.75350 |
| PiecewisePoly(splimes,deg=6) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 128.75350 |
| PiecewisePoly(splimes,deg=7) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 128.75350 |
| PiecewisePoly(splimes,deg=8) | fixed_D=1 | 1.00 | 0.5121 | 1.00000 | 128.75350 |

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
| SharedMultiLevel | 0.00358 | 0.00358 | 0.00861 | 0.00861 | 2949120 |
| PerLevelDeltas | 0.00358 | 0.00358 | 0.00861 | 0.00861 | 8847360 |
| Dense Rival (F16) | — | — | — | — | 5898240 |

- **`.mummu` v2 artifact:** `bench/phase8-results/gemma-3-270m/exp8_7_gemma-3-270m-it-Q4_K_M.mummu` (20930560 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`2304`, fwd L2=`5.18688`)

