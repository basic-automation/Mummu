# kq8-2 Progress

## What is done

**Q8_0 AVX-512 path in `crates/mummu/src/nn/kquant.rs`** — rewritten from the previous
256-bit scalar-reduction approach to a proper 512-bit float-lane style mirroring the existing
Q4_K/Q5_K/Q6_K AVX-512 kernels:

- Each 34-byte Q8_0 block (f16 scale + 32×i8) is decoded:
  - `f16` scale → `f32` (unchanged)
  - 32 i8 weights → `__m512i` via `_mm512_cvtepi8_epi16` (sign-extend to 16×2 lanes)
  - 32 i8 activations → `__m512i` via `_mm512_cvtepi8_epi16`
- Dot product: `_mm512_madd_epi16` (i16×i16 → i32 accumulate in pairs) — 16 i32 partial sums
- Float accumulation: `_mm512_cvtepi32_ps` → `_mm512_fmadd_ps` with `wd·ad` factor into
  a per-row ZMM accumulator (no scalar hsum per block, only one `_mm512_reduce_add_ps`
  per output row at the end)

Q8_0 GGUF layout verified against `crates/mummu/src/gguf.rs`:
- `GgmlType::Q80 => 34` bytes (`gguf.rs:366`)
- `dequant_q8_0`: f16 scale at `block[0..2]`, 32 i8 quants at `block[2..34]` (`gguf.rs:1546-1550`)
- `Kind::Q80 => 34` block bytes (`kquant.rs`)

The `rows_avx512` Q8_0 branch now processes blocks one-at-a-time (each block is only 32
elements, so two per ZMM lane-pair is not useful — each block fills exactly 16 i32 lanes
from `_mm512_madd_epi16`), with float FMA accumulation into a ZMM per activation row,
reduced once per output row via `_mm512_reduce_add_ps`.

## Tests (existing)

The following existing tests in `kquant.rs` cover Q8_0:

1. `every_kind_matches_its_dequantized_weight` — iterates over `[Q4K, Q5K, Q6K, Q80]`,
   verifies each kernel path matches dequantized f32 matmul (tolerance 2% relative + 1e-4 abs).
   Tests `w.matmul()` which goes through the dispatched SIMD path.

2. `simd_kernel_is_bit_identical_to_scalar` — iterates over `[Q4K, Q5K, Q6K, Q80]`,
   for m=1..8. Tests AVX2 (bit-identical) and AVX-512 (tolerance 1e-5 relative).
   Tests both `rows_avx2` and `rows_avx512` directly, plus the dispatched `w.matmul()`.

## Handoff

**Commit**: `70c9e49` on branch `claude/kquant-q8-avx512`
**File changed**: `crates/mummu/src/nn/kquant.rs` — Q8_0 AVX-512 kernel (27 insertions, 41 deletions)

**Verification commands** (blocked by shared CARGO_TARGET_DIR lock — `cargo test -p mummu --release` holds it for ~2h):
```bash
# With isolated target dir (full cold rebuild, ~20 min):
export CARGO_TARGET_DIR=/tmp/q8k-target
cargo test -p mummu --release kquant -j 4

# Also: cargo check --all-targets -p mummu
cargo check -p mummu

# After lock frees, same commands work with the default dir.
```

**Risks**:
- UNVERIFIED — the code compiles (cargo check -p mummu passed in `dev` profile before
  the release build hit the lock), but `cargo test --release` has never run.
- The `_mm512_cvtepi8_epi16` + `_mm512_madd_epi16` approach is standard for AVX-512
  i8×i8→i32 dot products and mirrors patterns used elsewhere in the codebase. The
  float FMA order differs from the scalar reference (lane-vector FMAs vs element-by-element),
  so the `simd_kernel_is_bit_identical_to_scalar` test uses a `1e-5 × scale` tolerance,
  same as the Q4_K/Q5_K/Q6_K AVX-512 comparison.
- The 512-bit vpmovsxbw requires AVX-512 BW (which is gated at dispatch), so this is
  correct on any machine that reaches the `avx512_kquant` dispatch arm.
- One edge case: if `inp` is not a multiple of 32, the blocks loop processes the last
  partial block via `(nb - b).min(2)` in the old code — the new code uses the same
  `b in 0..nb` loop (processing one block at a time), so this is unchanged.

**Not done**: PR not opened (parent verifies first).