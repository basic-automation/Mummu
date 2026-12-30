# CubeCL faults Mummu works around, ready to report upstream

Mummu pins CubeCL `=0.11.0-pre.3` (workspace `Cargo.toml`; `cubecl-cpu` and
`cubecl-wgpu` resolve to the same version in `Cargo.lock`). Three faults in
that version are known here and, as of 29 December 2026, none has been
reported upstream. This file holds one ready-to-file report per fault so
filing is a paste, not a reconstruction. Nothing here has been filed yet;
delete a section (or mark it with the issue link) once it is.

Before filing each one: re-check it against the then-current CubeCL — a
fault already fixed upstream needs no report — and run the reproduction
sketch, replacing it with the exact code and output that were run. The
sketches below are written from the observed behaviour, not from a run
kept with this file.

## 1. cubecl-cpu: `>>` on a vector of signed integers shifts logically

**Title:** cubecl-cpu: right shift of a signed integer vector is logical,
not arithmetic

**Body:**

In cubecl-cpu 0.11.0-pre.3, `>>` on a `Vector` of signed integers fills
with zeroes instead of sign-extending. The scalar form behaves as Rust
does; the vector form does not, so the same expression gives different
answers depending on whether the value happens to be vectorised — a
silent wrong result, not a compile error.

Expected: `-8i32 >> 2 == -2` elementwise, as in Rust and as the scalar
CubeCL form gives. Observed on cubecl-cpu: the logical result
(`0x3FFF_FFFE` for that input).

Reproduction sketch (verify before filing): a `#[cube]` kernel taking a
`Tensor<Vector<i32, Const<4>>>`, writing `v >> 2u32` (or the shift form
the current API spells) to an output tensor, launched on the CPU runtime
with `[-8, -1, 8, 0]`; compare against the scalar kernel on the same
input and against the same kernel on CUDA/wgpu.

Where it bites: sign-extension idioms such as `(x << 24) >> 24` to widen
a signed byte. Mummu's kernels keep such shifts scalar (for example
`crates/mummu/src/nn/tile_gpu.rs`) for this reason.

## 2. cubecl-wgpu (Radeon): `plane_sum` sums across two workgroup rows

**Title:** cubecl-wgpu on Radeon: `plane_sum` in a 32-wide workgroup sums
two rows (wave64 plane vs `CubeDim` x = 32)

**Body:**

A kernel launched with `CubeDim::new_2d(32, rows)` that treats each
workgroup row (`UNIT_POS_Y`) as one plane and reduces with `plane_sum`
gives, on a Radeon (wave64), each output as the sum of two adjacent
rows. On CUDA (warp 32) the same kernel is correct. It appears the plane
is the hardware wavefront, so a 32-wide row is half a plane and the
reduction crosses into the next row, with no diagnostic that the launch
shape and the plane size disagree.

Expected: either `plane_sum` reduces within the 32-wide row the launch
declared, or CubeCL exposes the plane size so a kernel can size its
workgroup to it (and ideally rejects or warns on a `CubeDim` whose x is
not a multiple of the plane size when plane operations are used).

Reproduction sketch (verify before filing): kernel with
`CubeDim::new_2d(32, 4)`, each unit contributing `UNIT_POS_Y + 1` as f32,
`plane_sum`, lane 0 of each row writing the total. Correct totals are
32, 64, 96, 128; on the Radeon each row instead reported the sum of its
own and the next row's contributions. This is the shape of Mummu's
`kq_gemv_kernel` (`crates/mummu/src/nn/kquant_gpu.rs`, launched
`CubeDim::new_2d(32, rows)`), whose outputs on the Radeon were each the
sum of two rows; Mummu therefore enables that kernel on CUDA only
(`kquant_gpu::supported`).

## 3. cubecl-cpu: the same kernel does not compile

**Title:** cubecl-cpu: kernel using `plane_sum` with a 2D `CubeDim` fails
to compile (error text to attach)

**Body:**

The kernel of report 2 also does not compile on cubecl-cpu
0.11.0-pre.3. The exact compiler error was not kept when this was found;
capture it before filing and attach it here, together with the smallest
kernel that still fails. If plane operations are unsupported on the CPU
runtime by design, the ask is for that to be stated where `plane_sum` is
documented, and for the failure to say so plainly.

## Filing notes

- One issue per fault; reports 2 and 3 concern the same kernel but
  different runtimes and different asks.
- Say which CubeCL version was checked and on what hardware (Radeon
  model and driver for report 2 — not recorded here, fill in from the
  machine that reproduces it).
- Once filed, link the issues from the roadmap item "Report the
  compute-library trap upstream" and from `kquant_gpu::supported`, whose
  CUDA-only gate can be revisited when reports 2 and 3 are fixed.
