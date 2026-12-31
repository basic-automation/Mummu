# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798692008`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `gemma-3-1b-it-Q4_K_M` (26L x 1152d, inter=6912, 399.37s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 179712 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 179712 | 0.23187 | 0.2464 | 0 |
| 3 | 5 | 160 | 179712 | 0.17394 | 0.1088 | 0 |
| 4 | 5 | 160 | 179712 | 0.11896 | 0.0645 | 0 |
| 5 | 5 | 160 | 179712 | 0.08349 | 0.0486 | 0 |
| 6 | 5 | 160 | 179712 | 0.08104 | 0.0361 | 0 |
| 7 | 5 | 160 | 179712 | 0.05637 | 0.0293 | 0 |
| 8 | 5 | 160 | 179712 | 0.05351 | 0.0203 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 18.8924 | 6.6064 | 2.86x |
| Kurtosis | 5.2678 | 3.1152 | 1.69x |
| Cone kappa | 0.6215 | 0.6765 | — |
| Q4 Rel-RMSE | 0.09985 | 0.09694 | 1.03x |
| Q2 Rel-RMSE | 0.65864 | 0.65746 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.28572 |
| Purely Routed (refined) | 8 | 4 | 0.01877 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.39136 |

### Exp 8.4 — Natural Louvain E, Skip Hops, LinkMode, Turning Angles & Effective Rank

| LinkMode | H_max | DAG Edges | Pathways | Skip-Hop Paths | Natural E | Modularity Q | Width-0 Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| NormAwareWeights | 1 | 12696 | 2270 | 0 | 11 | 0.4830 | 18/286 |
| NormAwareWeights | 2 | 24881 | 2483 | 2483 | 11 | 0.4723 | 31/286 |
| NormAwareWeights | 3 | 36578 | 2597 | 2597 | 12 | 0.4429 | 36/312 |
| NormAwareWeights | 4 | 47770 | 2682 | 2682 | 15 | 0.4383 | 169/390 |
| FiringCorrelation | 1 | 12797 | 2538 | 0 | 9 | 0.2303 | 50/234 |
| FiringCorrelation | 2 | 25081 | 2753 | 2739 | 9 | 0.3533 | 25/234 |
| FiringCorrelation | 3 | 36856 | 2877 | 2876 | 10 | 0.3467 | 57/260 |
| FiringCorrelation | 4 | 48114 | 2934 | 2933 | 12 | 0.3426 | 65/312 |

- **Turning-angle histogram (["0-30", "30-60", "60-90", "90-120", "120-150", "150-180"] deg):** `[1, 63, 93, 308, 241, 164]`
- **Effective output rank (99.5% energy):** `[56, 58, 54, 56, 60, 60, 61, 61, 60, 61, 54, 43, 60, 60, 59, 60, 60, 58, 57, 54, 53, 52, 51, 52, 48, 52]` (mean `56.15`)

### Exp 8.5 — Pluggable Curve Families & Adaptive SVD Rank D vs. D=1

| Family | Subspace | Mean D | Energy | Median x_miss | Worst x_miss |
|---|---|---:|---:|---:|---:|
| CubicHermite | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| QuadraticBSpline(curvo) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| Nurbs(curvo,deg=2) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| RidgeBestFit(faer,deg=3) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| PiecewisePoly(splimes,deg=1) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| PiecewisePoly(splimes,deg=2) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| PiecewisePoly(splimes,deg=3) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| PiecewisePoly(splimes,deg=4) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 5.17742 |
| PiecewisePoly(splimes,deg=5) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 6.08747 |
| PiecewisePoly(splimes,deg=6) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 6.08747 |
| PiecewisePoly(splimes,deg=7) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 6.08747 |
| PiecewisePoly(splimes,deg=8) | adaptive_D | 7.78 | 0.9447 | 1.00000 | 6.08747 |
| CubicHermite | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| QuadraticBSpline(curvo) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| Nurbs(curvo,deg=2) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| RidgeBestFit(faer,deg=3) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=1) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=2) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=3) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=4) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=5) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=6) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=7) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |
| PiecewisePoly(splimes,deg=8) | fixed_D=1 | 1.00 | 0.5067 | 1.00000 | 1.09904 |

### Exp 8.6 — Adaptive `expert_route_block` Tolerance Sweep

| Config | eps_block | Blocks M | Boundaries | Mean Capture Gap | Mean Capture |
|---|---:|---:|---|---:|---:|
| B=1 (eps=0.0) | 0.000 | 1 | `[0]` | 0.00438 | 0.99562 |
| adaptive eps=0.005 | 0.005 | 1 | `[0]` | 0.00438 | 0.99562 |
| adaptive eps=0.01 | 0.010 | 1 | `[0]` | 0.00438 | 0.99562 |
| adaptive eps=0.02 | 0.020 | 1 | `[0]` | 0.00438 | 0.99562 |
| adaptive eps=0.05 | 0.050 | 1 | `[0]` | 0.00438 | 0.99562 |
| adaptive eps=0.10 | 0.100 | 1 | `[0]` | 0.00438 | 0.99562 |
| B=L (eps=1.0) | 1.000 | 1 | `[0]` | 0.00438 | 0.99562 |

### Exp 8.7 — Stage 3C Multi-Level Adjust & `.mummu` v2 Round-Trip

| Mode | Initial KL | Best KL | Initial Residual | Best Residual | Payload Bytes |
|---|---:|---:|---:|---:|---:|
| SharedMultiLevel | 0.00052 | 0.00052 | 0.00204 | 0.00204 | 7667712 |
| PerLevelDeltas | 0.00052 | 0.00052 | 0.00204 | 0.00204 | 23003136 |
| Dense Rival (F16) | — | — | — | — | 15335424 |

- **`.mummu` v2 artifact:** `bench/phase8-results/gemma-3-1b/exp8_7_gemma-3-1b-it-Q4_K_M.mummu` (54202368 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`3328`, fwd L2=`2.69048`)

