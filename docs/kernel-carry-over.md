# What carries over: the kernels off CUDA

Many of the newest kernels were built and tested only for CUDA. This is the
audit for the other Vulkan devices — the Pixel's Mali first, but every wgpu
adapter gains the same way: which kernels such a device can run today, what
holds each of the rest, and in what order to repair them. Written 29 Dec
2026 against main `da61a23d`; nothing here has run on Mali yet, so "can run"
means the code admits the device and no known fault stands in the way, not
that an answer has been seen.

## The one fault behind most of it

Nearly every gate funnels through `kquant_gpu::supported`, which is CUDA
only. That is not caution for its own sake: the kernels behind it launch
32-lane rows and reduce with `plane_sum` / `plane_max` / `plane_shuffle`,
and a plane is the device's subgroup — 32 wide on CUDA, 64 on a Radeon,
where `kq_gemv_kernel` already gives wrong sums (each output the sum of two
rows). A subgroup narrower than the row is just as wrong in the other
direction. So ungating a plane kernel without touching its reductions trades
a missing kernel for a wrong one, and the races that pick these kernels time
them; they do not check their answers. The repair that carries is the one
`packed_gemv` already uses: partials meet in shared memory behind
`sync_cube`, which owes nothing to subgroup width. Every unit must reach the
barrier — a row past the end contributes zero rather than skipping it.

## Kernel by kernel

| Module | Runs on wgpu today | What holds it |
| --- | --- | --- |
| `packed_gemv` | yes | Nothing. Shared-memory reductions; the template. |
| Tensor ops (burn) | yes | The fallback everywhere; what Mali runs now. |
| `heads_gpu` | yes, since this audit | Was one `plane_sum` (the norm's sum). Now shared memory; gate admits wgpu, race still decides per shape. |
| `gdn_gpu` | no | Two `plane_sum`s, `LANES = 32` baked into the layout. The next smallest repair. |
| `packed_gpu` | no | One `plane_sum` in the weigh launch; the rest is products. |
| `kquant_gpu` | no | Plane reductions throughout, and the known Radeon wrong-sum. The big one: native k-quant decode. |
| `attn_gpu` (plain) | no | `plane_max`/`plane_sum`/`plane_shuffle` over 32-key tiles; the `mma` arm is tensor cores besides. |
| `step_gpu` | no | Plane reductions in the decode-step spans. |
| `framed_gpu` | no | Plane reductions, and its products are framed for CUDA. |
| `moe_tiles_gpu` | no | No plane ops of its own, but its products are `tile_gpu`'s. |
| `tile_gpu`, `tile_int_gpu` | no | `cmma` tensor-core operands. These stay a raced extra beside a portable arm, never the only path. |
| `full_gpu` | no | Nothing in the kernel: cubek strategies over plain CubeCL, no plane ops. Only the gate (`kquant_gpu::supported`) holds it. |
| `early_read` | no | Typed on `CudaRuntime`'s client. A runtime-shaped hold, not a kernel fault. |
| Recorded steps | no | Sit on top of all of the above. |

## Order of repair

1. `heads_gpu` — done here, as the proof of the pattern: one reduction,
   shared memory, gate widened, parity test written for wgpu beside the CUDA
   one (`wgpu_prompt_heads_match_the_tensor_ops`, ignored until a device is
   at hand). Its race picks by speed only, so the first run on a new device
   should be that test, not a chat.
2. `gdn_gpu`, then `packed_gpu`'s one reduction — same pattern, small.
3. `full_gpu`'s gate — no kernel change; check cubek's strategies launch and
   keep f32 on wgpu, and that the default strategy (chosen by CUDA timings)
   is not a poor pick there.
4. `kquant_gpu` — the prize and the work: every row reduction reworked, then
   the Radeon wrong-sum should be gone by construction and worth re-checking
   there before Mali.
5. `attn_gpu` plain, `step_gpu`, `framed_gpu` — plane shuffles as well as
   sums; each needs its tile exchange rethought, not just its reduction.
6. Tensor-core tiles stay CUDA-only extras. `early_read` waits on a
   runtime-neutral client or stays a CUDA nicety; nothing correctness-shaped
   depends on it.

## What Mali runs meanwhile

The packed GEMV, the tensor-op forms of everything else, and now the prompt
heads kernel where its race wins. Whether any of that is faster than the
processor on the phone is the speed question, still open; this audit only
settles what may run, not what should.
