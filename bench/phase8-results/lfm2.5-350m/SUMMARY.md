# Phase 8B AESB Empirical Sweep Summary

- **Timestamp:** `epoch-1798691608`
- **Device:** `cuda` | **Smoke:** `false`
- **Corpus:** `builtin` (50 passages; domains ["prose", "conversation", "code", "math_qa", "multilingual"]: [10, 10, 10, 10, 10])

## Model: `LFM2.5-350M-Q4_K_M` (16L x 1024d, inter=4608, 221.45s)

### Exp 8.1 — Stage 1 Streaming Convergence

Converged: `false` | Batches: `8` | Passages: `40` | Tokens: `1280` | Val reserved: `10`

| Batch | Passages | Tokens | Active Neurons | Median Drift (rad) | Flip Rate | Consec Below |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 160 | 73728 | 3.14159 | 1.0000 | 0 |
| 2 | 5 | 160 | 73728 | 0.35854 | 0.3633 | 0 |
| 3 | 5 | 160 | 73728 | 0.20444 | 0.2127 | 0 |
| 4 | 5 | 160 | 73728 | 0.14462 | 0.1297 | 0 |
| 5 | 5 | 160 | 73728 | 0.12106 | 0.1168 | 0 |
| 6 | 5 | 160 | 73728 | 0.11297 | 0.1248 | 0 |
| 7 | 5 | 160 | 73728 | 0.07512 | 0.0700 | 0 |
| 8 | 5 | 160 | 73728 | 0.07733 | 0.0566 | 0 |

### Exp 8.2 — Universal Hadamard Rotation

| Metric | Before | After | Reduction |
|---|---:|---:|---:|
| Peak-to-RMS | 23.0334 | 5.6691 | 4.06x |
| Kurtosis | 3.8303 | 3.0261 | 1.27x |
| Cone kappa | 0.3484 | 0.3970 | — |
| Q4 Rel-RMSE | 0.09851 | 0.09697 | 1.02x |
| Q2 Rel-RMSE | 0.65621 | 0.65753 | 1.00x |

### Exp 8.3 — Purely Routed vs. Forced ALWAYS

| Mode | Experts | top-k | Held Outside-Importance |
|---|---:|---:|---:|
| Purely Routed (initial) | 8 | 4 | 0.20741 |
| Purely Routed (refined) | 8 | 4 | 0.00000 |
| Forced ALWAYS (12.5%) | 8 | 4 | 0.03916 |

### Exp 8.4 — Natural Louvain E, Skip Hops, LinkMode, Turning Angles & Effective Rank

| LinkMode | H_max | DAG Edges | Pathways | Skip-Hop Paths | Natural E | Modularity Q | Width-0 Slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| NormAwareWeights | 1 | 7567 | 1531 | 0 | 8 | 0.4894 | 0/128 |
| NormAwareWeights | 2 | 14660 | 1731 | 1719 | 11 | 0.4194 | 34/176 |
| NormAwareWeights | 3 | 21288 | 1782 | 1780 | 13 | 0.4008 | 71/208 |
| NormAwareWeights | 4 | 27410 | 1817 | 1816 | 16 | 0.3995 | 142/256 |
| FiringCorrelation | 1 | 7680 | 1701 | 0 | 8 | 0.2821 | 36/128 |
| FiringCorrelation | 2 | 14846 | 1857 | 1828 | 9 | 0.2842 | 23/144 |
| FiringCorrelation | 3 | 21500 | 1912 | 1898 | 14 | 0.3086 | 81/224 |
| FiringCorrelation | 4 | 27643 | 1935 | 1925 | 15 | 0.3374 | 95/240 |

- **Turning-angle histogram (["0-30", "30-60", "60-90", "90-120", "120-150", "150-180"] deg):** `[0, 1, 21, 246, 167, 41]`
- **Effective output rank (99.5% energy):** `[58, 60, 62, 62, 62, 63, 62, 63, 62, 63, 63, 63, 63, 63, 62, 61]` (mean `62.00`)

### Exp 8.5 — Pluggable Curve Families & Adaptive SVD Rank D vs. D=1

| Family | Subspace | Mean D | Energy | Median x_miss | Worst x_miss |
|---|---|---:|---:|---:|---:|
| CubicHermite | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| QuadraticBSpline(curvo) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| Nurbs(curvo,deg=2) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| RidgeBestFit(faer,deg=3) | adaptive_D | 6.84 | 0.9652 | 1.57461 | 3.10234 |
| PiecewisePoly(splimes,deg=1) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=2) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=3) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=4) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=5) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=6) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=7) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| PiecewisePoly(splimes,deg=8) | adaptive_D | 6.84 | 0.9652 | 1.00000 | 3.10234 |
| CubicHermite | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 224.61428 |
| QuadraticBSpline(curvo) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| Nurbs(curvo,deg=2) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| RidgeBestFit(faer,deg=3) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| PiecewisePoly(splimes,deg=1) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 224.61428 |
| PiecewisePoly(splimes,deg=2) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 224.61428 |
| PiecewisePoly(splimes,deg=3) | fixed_D=1 | 1.00 | 0.3374 | 117.20280 | 410.30805 |
| PiecewisePoly(splimes,deg=4) | fixed_D=1 | 1.00 | 0.3374 | 238.60516 | 410.30805 |
| PiecewisePoly(splimes,deg=5) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| PiecewisePoly(splimes,deg=6) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| PiecewisePoly(splimes,deg=7) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |
| PiecewisePoly(splimes,deg=8) | fixed_D=1 | 1.00 | 0.3374 | 1.00000 | 410.30805 |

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
| SharedMultiLevel | 0.00000 | 0.00000 | 0.00009 | 0.00009 | 4194304 |
| PerLevelDeltas | 0.00000 | 0.00000 | 0.00009 | 0.00009 | 8388608 |
| Dense Rival (F16) | — | — | — | — | 8388608 |

- **`.mummu` v2 artifact:** `bench/phase8-results/lfm2.5-350m/exp8_7_LFM2_5-350M-Q4_K_M.mummu` (29696000 bytes, round-trip `V2Graph::open` ok=`true`, SubMoEs=`1`, units=`2048`, fwd L2=`0.29316`)

