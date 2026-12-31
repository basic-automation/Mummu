# Phase 8C Intelligence Gate — `LFM2.5-350M-Q4_K_M`

- **Device:** `cuda` | **Questions:** `600` (`limit_per_set=200`) | **Experts:** `E=8` (`selection_only=true`, purely routed, ragged widths `[0..1024]`, zero_slots=`1/128`)
- **Dense Baseline:** `ARC-Challenge-test-full 82/200; ARC-Easy-test-full 135/200; MMLU-test-full 87/200; ` (**Combined: 50.67%**)

| Stage / Sparsity | Active `k/E` | Combined Acc (%) | Relative Intelligence `I_rel` (%) | Flips `R->W` | Flips `W->R` | Per-Dataset Breakdown |
|---|---:|---:|---:|---:|---:|---|
| Zero-Shot 0.0% | 8/8 | 50.50% | **99.67%** | 1 | 0 | `ARC-Challenge-test-full 82/200 (same as whole 100.0%); ARC-Easy-test-full 134/200 (same as whole 99.5%); MMLU-test-full 87/200 (same as whole 100.0%); ` |
| Zero-Shot 25.0% | 6/8 | 27.50% | **54.28%** | 198 | 59 | `ARC-Challenge-test-full 49/200 (same as whole 32.0%); ARC-Easy-test-full 58/200 (same as whole 37.5%); MMLU-test-full 58/200 (same as whole 38.0%); ` |
| Zero-Shot 50.0% | 4/8 | 26.00% | **51.32%** | 237 | 89 | `ARC-Challenge-test-full 58/200 (same as whole 20.5%); ARC-Easy-test-full 53/200 (same as whole 19.0%); MMLU-test-full 45/200 (same as whole 22.0%); ` |
| Zero-Shot 75.0% | 2/8 | 27.33% | **53.95%** | 210 | 70 | `ARC-Challenge-test-full 53/200 (same as whole 27.0%); ARC-Easy-test-full 60/200 (same as whole 30.5%); MMLU-test-full 51/200 (same as whole 23.5%); ` |
| Stage 3C Adjusted 50.0% | 4/8 | 25.83% | **50.99%** | 266 | 117 | `ARC-Challenge-test-full 50/200 (same as whole 5.5%); ARC-Easy-test-full 59/200 (same as whole 13.0%); MMLU-test-full 46/200 (same as whole 5.5%); ` |

- **Total elapsed:** `338.5s`
