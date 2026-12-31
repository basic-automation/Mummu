# Phase 8C — Exp 8.8 Small/Medium Causal LM Conversions (`.mummu` v2 on `deepthought`)

All 7 checkpoints were audited via architecture shopping ([PHASE8C_SHOPPING.md](PHASE8C_SHOPPING.md)) and converted through the locked Mummu v2 AESB pipeline (Universal Hadamard → Stage 1 streaming trace → Stage 2A dimension-aware `NormAwareWeights` DAG → Stage 2B purely routed Louvain + Burn refinement → Stage 3A adaptive route block → Stage 3B curve hierarchy → Stage 3C `SharedMultiLevel` adjust → Stage 4 `.mummu` v2 emission + `V2Graph::open` round-trip).

| Model | Arch | Shape | Hadamard Peak/RMS | Kurtosis Before→After | vMF $\kappa$ Before→After | Purely Routed vs ALWAYS | Stage 3C KL | `.mummu` v2 Round-Trip |
|---|---|---|---:|---:|---:|---:|---:|---|
| Gemma-3-270M | `gemma3` | 18L×640d (2048) | **3.20×** | 7.92 → 3.19 | 0.564 → **0.630** | **0.151** vs 0.210 | 0.00358 | `ok=true` (20.9 MB) |
| LFM2.5-350M | `lfm2` | 16L×1024d (4608) | **4.06×** | 3.83 → 3.03 | 0.348 → **0.397** | **0.000** vs 0.039 | 0.00000 | `ok=true` (29.7 MB) |
| Qwen2.5-0.5B | `qwen2` | 24L×896d (4864) | **8.27×** | 10348 → **86.6** (**119.5×**) | 0.285 → **0.358** | **0.313** vs 0.340 | 0.00702 | `ok=true` (39.2 MB) |
| Gemma-3-1B | `gemma3` | 26L×1152d (6912) | **2.86×** | 5.27 → 3.12 | 0.622 → **0.677** | **0.019** vs 0.391 | 0.00052 | `ok=true` (54.2 MB) |
| LFM2.5-1.2B | `lfm2` | 16L×2048d (8192) | **6.11×** | 4.02 → **3.006** | 0.318 → **0.349** | **0.000** vs 0.134 | 0.00000 | `ok=true` (59.4 MB) |
| Qwen3.5-2B | `qwen35` | 24L×2048d (6144) | **4.46×** | 3.93 → **3.018** | 0.414 → **0.484** | 0.235 vs 0.221 | 0.00044 | `ok=true` (88.8 MB) |
| Gemma-2-2B | `gemma2` | 26L×2304d (9216) | **4.50×** | 6.60 → **3.062** | 0.396 → **0.458** | 0.014 vs 0.012 | 0.00003 | `ok=true` (108.1 MB) |
