# Which kernels run where, and what holds the rest

Card kernels should stay "write once" through CubeCL so that Metal on the
Mac and Vulkan on the phone gain too. A kernel for one maker's card may
exist only as one more option auto can time and pick (standing direction
since 14 Dec 2026). This is the list by API as of 29 Dec 2026, and the
order worth porting in. It is a snapshot: when a kernel moves, move its
line.

## Portable today

These name every accelerator runtime compiled in (`Wgpu`, `Vulkan`,
`Cuda`) in their `backend_extension`, and their `cube_impl` is not
cfg'd to one of them:

- `nn::packed_gemv` — the packed Q4/Q8 products. The template the rest
  follow: extension list, ungated `cube_impl`, `fusion_impl` under
  `feature = "fusion"` alone.
- `nn::full_gpu` — f32 products that keep f32 (ported 29 Dec 2026, the
  first of the list below). Cubek strategies over plain CubeCL: no plane
  of a named width, no `mma`, so nothing in the kernel itself was
  CUDA's; only its gate and extension list said so.
- Everything expressed as burn tensor ops, and the host (`Flex`)
  kernels: `nn::attn_host`, `nn::float_row`, the packed GEMM.

## Held by a 32-lane plane

These launch `CubeDim::new_2d(32, …)` — one row of work per plane — and
reduce with `plane_sum`. A plane is the hardware's subgroup: 32 lanes
on NVIDIA and on Apple, 64 on AMD wave64, and whatever a phone's
Vulkan driver reports. Where it is not 32, `plane_sum` sums across two
rows of work and the answer is wrong, not slow (seen on a Radeon; the
upstream report is a separate roadmap item). Ungating these without
more would trade a missing kernel for a wrong one, so each needs one
of: a reduction that does not assume the plane width (shared memory,
or a shuffle tree over the 32 lanes the launch named), or a gate that
asks the device its subgroup size and admits only 32.

- `nn::heads_gpu` — prompt head shaping (bias, norm, RoPE). Small;
  one `plane_sum`.
- `nn::gdn_gpu` — the DeltaNet recurrence. `LANES = 32` is also in its
  shape gate (`ds` a multiple of 32), so the width is load-bearing in
  two places.
- `nn::framed_gpu` — a decode step's products with the norm, residual
  and convolution around them. The largest of this group, and the one
  a phone decode would gain most from.
- `nn::step_gpu` — the fixed-shape decode step's pieces (attention,
  convolution, norm). With `framed_gpu` this is most of what the
  recorded step replays.
- `nn::attn_gpu`'s plain kernel — fused attention without tensor
  cores. Its `mma` arm is in the next group; the plain arm is this
  group's.
- `nn::kquant_gpu` and `nn::packed_gpu` — the native block products
  and the packed experts. Plain CubeCL over u32 words apart from the
  same plane assumption in their row kernels; making them run on
  wgpu/Vulkan is its own roadmap slice, and the plane question above
  is the part of it a wave64 or phone run has to answer.

## Held by tensor cores

These are written around `cubecl::cmma` `mma` tiles whose operand
layout is one 32-lane plane's registers (16×8×16 f16, 16×8×32 i8).
CubeCL maps `cmma` to other APIs' matrix units where they exist
(Metal simdgroup matrices, Vulkan cooperative matrices), but the tile
shapes, the lane that holds which values, and the shared-memory
staging around them were all chosen for NVIDIA's. These stay what the
standing direction allows: an extra option auto can pick where they
run, beside a portable arm that is judged against them — not the only
arm. Porting one means re-deriving its layout for the other matrix
unit and racing it there, which is worth doing only for a kernel that
has already proved itself and only after the plane group above.

- `nn::tile_gpu` — prefill products over native blocks, unpacked into
  `mma` operands. Its gate also asks the card's compute capability
  through cudarc directly.
- `nn::tile_int_gpu` — the same tiles on integer tensor cores.
- `nn::attn_gpu`'s `mma` arm — f16 `q·kᵀ` and `p·v` tiles.
- `nn::moe_tiles_gpu`'s expert products — the plan and weighted-sum
  kernels are plain CubeCL (1-D launches, no plane ops), but the
  products they feed are `tile_gpu`'s, so the layer ports when the
  tiles do or when it is given a plain product arm.

## Held by the runtime itself

- `nn::early_read` — a readback queued now and waited for later, typed
  on `cubecl::cuda::CudaRuntime`'s client. The recorded step's
  submit-ahead rests on it. A portable form needs the same split
  readback from each runtime's client, or burn's readback to grow one.
- The recorded step as a whole (`capture`, `onboard::static_step`):
  its gate asks `kquant_gpu::supported` (the CUDA card) and it replays
  `framed_gpu`/`step_gpu` launches, so it ports last, after both
  groups above and `early_read`.
- `backend::cuda_client` and the memory reporting built on it —
  accounting, not kernels; each runtime answers differently or not at
  all, and the fallbacks already exist.

## Order worth porting

1. `full_gpu` — done 29 Dec 2026; nothing in it was CUDA's.
2. The block products (`kquant_gpu`, `packed_gpu`) — their own slice;
   a phone or Mac that cannot read blocks as stored pays f32 experts,
   which dwarfs every other gap here.
3. `heads_gpu`, then `gdn_gpu` — small, and the place to prove the
   plane-width fix (shared-memory reduction or a subgroup-size gate)
   on a wave64 card and a phone before it is trusted in the large
   kernels.
4. `framed_gpu`, `step_gpu`, `attn_gpu`'s plain arm — the decode and
   prompt kernels, with the proved fix.
5. `early_read` and the recorded step on top of them.
6. The tensor-core tiles, per API, only where a raced portable arm
   shows they are still worth their layout.

Nothing above the line is measured on a Mac or a phone yet: each port
lands with an ignored test naming the device it needs, and the timing
that says whether auto should pick it there is release testing.
