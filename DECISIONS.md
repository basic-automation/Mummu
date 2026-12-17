# Decisions

## 2026-12-16: Q8_0 AVX-512 kernel design

**Context**: The existing Q8_0 AVX-512 path used 256-bit vpsignb/vpabsb/maddubs/maddwd
with scalar horizontal reduction (hsum256), processing 2 blocks at a time. This was a
minimal delta over the AVX2 path and did not use 512-bit registers meaningfully.

**Decision**: Rewrote to pure 512-bit float-lane style mirroring Q4_K/Q5_K/Q6_K AVX-512:
`_mm512_cvtepi8_epi16` (sign-extend both weights and activations to i16),
`_mm512_madd_epi16` (i16×i16→i32 pairs), `_mm512_cvtepi32_ps` + `_mm512_fmadd_ps` into
a per-row ZMM accumulator, one `_mm512_reduce_add_ps` per output row.

**Rationale**:
- 512-bit vpmaddwd is 2× throughput vs 256-bit on Ice Lake/Sapphire Rapids
- Float-lane FMA accumulation avoids scalar hsum per block (only one reduction per output row)
- Consistent style with the other k-quant AVX-512 paths (maintainability)
- Q8_0 blocks are only 32 elements, so each block fills exactly 16 i32 lanes from vpmaddwd
  (no need to process 2 blocks at once)

**Risk**: UNVERIFIED — code compiles (cargo check -p mummu passes in dev profile) but
release tests blocked by shared CARGO_TARGET_DIR lock.

## 2026-12-16: Build gate — shared lock

**Context**: `cargo test -p mummu --release` from another process holds the shared
CARGO_TARGET_DIR lock (`/home/physics515/Projects/Cargo Target`). The isolated target
dir `/tmp/q8k-target` requires a full cold rebuild (~20 min) that will not fit in the
remaining window.

**Decision**: Checkpoint with commit + handoff; do not open PR. Parent verifies after
lock frees and opens the PR.