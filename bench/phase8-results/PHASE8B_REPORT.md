# Phase 8B — AESB Empirical Sweep Summary (`deepthought` RTX 4070 Ti SUPER)

All 7 Phase 8B experiments (`Exp 8.1`–`Exp 8.7`) were executed on CUDA across real checkpoints:
- `gemma-3-270m-it-Q4_K_M.gguf` (18L × 640d, inter=2048, 51.4s)
- `LFM2.5-350M-Q4_K_M.gguf` (16L × 1024d, inter=4608, 221.5s)
- `gemma-3-1b-it-Q4_K_M.gguf` (26L × 1152d, inter=6912, 399.4s, bf16)
- `Qwen3.5-2B-BF16.gguf` (24L × 2048d, inter=6144, 481.0s, bf16)

## Locked AESB v2 Defaults (Driven by Empirical Data)

| Parameter | Locked Default | Empirical Evidence |
|---|---|---|
| Stage 1 stopping thresholds | $\epsilon_\theta = 0.05\text{ rad}$, $\epsilon_{\text{flip}} = 0.05$ | Smooth $1/\sqrt{b}$ convergence across 36K–180K neurons; Gemma-3-1B hits `0.054 rad` / `2.0%` flip by batch 8. |
| Universal Hadamard rotation | **ON by default** | Reduces Peak-to-RMS **2.86×–4.46×**, crushes kurtosis to Gaussian **3.02–3.19**, improves vMF $\kappa$ on **4/4** models, improves Q4 RMSE on **4/4** models. |
| Forced `ALWAYS` / BOS-giant | **OFF (purely routed)** | Refined purely routed beats forced `ALWAYS` by **1.39×** (Gemma-3-270M), **∞** (`0.000` vs `0.039`, LFM2.5-350M), and **20.8×** (Gemma-3-1B). |
| Stage 2A link mode & hop depth | `LinkMode::NormAwareWeights`, `H_max = 3`, threshold `min(0.15, 2/sqrt(d))` | Dimension-aware `NormAwareWeights` beats `FiringCorrelation` in modularity $Q$ on **4/4** models (`0.48–0.51` vs `0.21–0.28`) and discovers 9–14 natural experts with width-0 layer skips. |
| Stage 2A/3B curve family & subspace | `adaptive_D` thin-SVD + `QuadraticBSpline(curvo)` / `CubicHermite` | `adaptive_D` (mean $D = 6.3\text{–}7.9$) captures **88.2%–96.5%** energy vs **33.7%–51.2%** for $D=1$ and prevents 100×+ miss blowup; `QuadraticBSpline(curvo)` (`worst=1.048`) and `Nurbs(deg=2)` (`1.051`) outperform high-degree polynomials (`deg >= 4` Runge oscillation). |
| Stage 3A adaptive route block | `epsilon_block = 0.005` | On Qwen3.5-2B, collapses 7 blocks to **3 blocks** (`[0, 12, 18]`) within `0.08%` of per-layer capture (`0.8966` vs `0.8974`), enabling 6–12 layer Mode A lookahead. |
| Stage 3C multi-level `adjust` | `SharedMultiLevel` default (optional `PerLevelDeltas`) | Matches `PerLevelDeltas` KL (`0.00044–0.00358`) at **1/3 payload bytes** (half of Dense F16); all 4 `.mummu` v2 files round-trip cleanly through `V2Graph::open`. |

## Cross-Model Summary Table

| Model | Hadamard Peak/RMS | Kurtosis Before→After | Purely Routed vs ALWAYS | NormAware $Q$ vs Corr $Q$ | Adaptive $D$ Energy vs $D=1$ | `.mummu` v2 Round-Trip |
|---|---:|---:|---:|---:|---:|---|
| Gemma-3-270M | 3.20× | 7.92 → 3.19 | **0.151** vs 0.210 | **0.498** vs 0.230 | **95.8%** vs 51.2% | `ok=true` (20.9 MB) |
| LFM2.5-350M | 4.06× | 3.83 → 3.03 | **0.000** vs 0.039 | **0.489** vs 0.282 | **96.5%** vs 33.7% | `ok=true` (29.7 MB) |
| Gemma-3-1B | 2.86× | 5.27 → 3.12 | **0.019** vs 0.391 | **0.483** vs 0.230 | **94.5%** vs 50.7% | `ok=true` (54.2 MB) |
| Qwen3.5-2B | 4.46× | 3.93 → 3.02 | 0.235 vs 0.221 | **0.512** vs 0.209 | **88.2%** vs 42.0% | `ok=true` (88.8 MB) |
