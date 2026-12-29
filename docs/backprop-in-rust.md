# Back-propagation in Rust: what it takes

Report for the roadmap item "Back-propagation in Rust" (2026-12-28).
The item asked first for a report — whether Burn's autodiff covers the
graph, memory, time, and what to freeze — before building. The short
answer: most of the machinery already exists and runs in production
conversion; the missing piece was the level-correction trainer itself,
which now lands as `crates/mummu/src/convert/adjust.rs`. What remains
is measurement on a card, not machinery.

## The PyTorch version being ported

`adjust.py` (2026-12-26, dev card): only the output (`down`) weights of
the neurons that stay are trained; everything else frozen in bf16.
Loss: KL from the whole model's next-token distribution (computed 64
tokens at a time after the full 152,000-word vocabulary ran out of card
memory) plus each layer's relative distance from the whole model's
residual stream, first token left out. Adam, lr 5e-5 with warm-up and
cosine decay, 4 × 512 tokens a step, 16 passages held out, 3,000 steps
planned in 13-minute turns that save and resume (`going.pt`, 3.7 GB).
One turn (1,480–1,615 steps) already memorised: held-out KL 0.19–0.34
nats against 0.06–0.12 on training text. No run ever finished.

## Does Burn's autodiff cover the graph?

Two graphs, two answers.

**The conversion graph: yes, already proven.** `convert::teacher` is a
plain-tensor reimplementation of the dense model (gemma3, qwen2,
qwen3, lfm2, qwen35 — including sliding-window attention, short
convolutions, and the DeltaNet recurrence, which is written as plain
tensor ops precisely so autodiff differentiates it).
`Teacher::on_autodiff()` puts the same buffers on the autodiff device,
and `convert::train` already back-propagates through every layer
against the whole model with the same loss shape (KL in 64-token
chunks plus per-layer residual distance), hand-rolled Adam, gradient
clipping, bf16 moments past a gibibyte. That code trains every
converted model. `burn-autodiff` 0.22.0-pre.3 is already in the
lockfile through `burn`; no new dependency. (`burn-optim` is also in
the lockfile but unused — the hand Adam in `train.rs` is the house
pattern and `adjust.rs` follows it.)

Known autodiff gaps, none of which block this item:

- **No top-k gradient** (noted in `train.rs`): routing choices are
  made detached. A level's mask is fixed before training, so nothing
  here needs it.
- **The serving graph is not differentiable** — custom CubeCL kernels,
  k-quant weights, fusion. It does not need to be: corrections are
  computed against the teacher graph and applied to weights before
  packing/quantization, exactly as conversion training already does.
  The price is the standing one: the teacher must be a family
  `convert::teacher` knows, and the model must be readable dense
  (a GGUF), not only as a converted pack.

## What to freeze

Everything except the kept neurons' `down` columns:

- **Gate and up frozen** — they move the firing; the PyTorch finding
  (and the spline work's) is that output weights alone recover most of
  the loss, and freezing them keeps the removal itself exact: level 0
  stays bit-for-bit the original, and a level with corrections is the
  original with neurons zeroed plus a delta in kept columns only.
- **Attention, embeddings, norms, head frozen** — they are not what
  removal damaged.
- **Switched-off columns get zero gradient by construction** (the
  firing is masked) and the freeze is also stated explicitly in
  `adjust.rs` (`mask_columns`), so a correction can never resurrect a
  removed neuron.

Trainable count is `layers × width × inter × kept_fraction` — one
third of the feed-forward weights at full keep, less at a level.

## Memory

Per trainable parameter: f32 weight + f32 gradient + Adam moments =
16 bytes (12 with the bf16 moments `train.rs`/`adjust.rs` switch to
past 1 GiB of parameters). The frozen teacher is the whole model in
f32 (4 bytes/parameter), or bf16 for large matrices under
`CONVERT_WEIGHTS=bf16` (exact for a bf16 checkpoint; that is how the
4B reranker conversion fits the card). Activations for the backward
tape scale with batch × sequence × layers × (width + inter); the KL
chunking bounds the vocabulary term at 64 × vocab logits (about
40 MB of f32 at a 152k vocabulary, times the few copies the KL needs)
instead of the full-sequence logits that OOM'd the first PyTorch
attempt. For scale, the PyTorch run's resumable state was 3.7 GB and
the spline selection beside it used about 11.5 GB of card on the 1.5B;
the Rust trainer's footprint is the same order — a PC card, not a
phone, as the item says. Exact card numbers for `adjust` are
unmeasured until a run happens.

## Time

PyTorch: 1,480–1,615 steps per 13-minute turn at 4 × 512 tokens,
about 0.5 s/step; the planned 3,000 steps is roughly 25 minutes, but
memorising within one turn means held-out stopping should cut most
runs well before that. The Rust loss is the same computation
`convert-train` already runs (batch 2 × 512 there); no step timing for
it is recorded in the repo, so the honest statement is same order of
magnitude, to be measured on the first real run. Early stopping is
therefore not a nicety but the main cost control, and `adjust::train`
implements it directly: held-out KL every `eval_every` steps, best
state snapshotted and restored, stop after `patience` stale
measurements.

## One set of corrections, several levels?

Untested — this was an explicit question in the item. The code now
makes it a measurement instead of a project: train at one level,
`Corrections::for_level` drops the columns another level switches
off, `adjust::held_out` reads the KL at each level with and without
the carried corrections. If one set serves, a level file is just a
removal list; if not, corrections are per level and
`Corrections::packed_bytes` says what each costs to carry (kept
columns × width × 4 bytes). The answer needs a real removal order
(the Path Splines port) and a card run; neither is in this change.

## What landed, what remains

Landed: `convert::adjust` — `Level`, `Adjust` (down-only training,
masked gradients, Adam, clipping), `held_out`, `Stopper`, `train`
(held-out early stopping with best-state restore), `Corrections`
(save/load, cross-level carry, packed size), with tests written for
the stopper, the level counting, cross-level column dropping, and a
toy spoiled-weights recovery with a frozen column. No cargo run
(owner rule: testing before release), so compile correctness is
inspection-only; the API surface used is copied from `train.rs`.

Remains open on the roadmap item: a real run (removal order from the
spline port, calibration text, card timing/memory), the cross-level
measurement, and wiring corrections into a level file the loader
reads (the neighbouring "Carry corrections beside the model" item).
