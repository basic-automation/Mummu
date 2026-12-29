# Path Splines

Path Splines is a way to choose which feed-forward neurons a converted mixture-of-experts model can do without. It is
meant to feed the auto-tuner that turns experts and neurons off.

Status: **prototype, in PyTorch, outside the Rust library.** No ARC or MMLU score exists for it yet. The Rust code on
this branch (`onboard/spline.rs`) still implements the older per-neuron method described under "Before Path Splines".

## The idea

- **A spline is a path through the model.** It runs from the first layer to the last.
- **Neurons are the points on a spline**, one per layer. A point's height, for a given input, is what that neuron
  gives: its firing times the size of its output.
- **Removing a neuron simplifies the splines through it.** Its point is taken out, and the points beside it on each of
  those splines get new angles, so the curve still passes where the removed point was.
- **The angles carry as much as they can.** The curve may enter and leave a point at different angles, and each angle
  may vary with the input (several dimensions per angle).
- **The rule:** a removal is kept only if every spline through that neuron stays within x% of its original curve.
  There are no per-layer limits. The number of neurons removed is an outcome, not a target.
- **The always-on expert stays.** Converted models keep all always-on neurons in one shared expert, and Path Splines
  never removes from it.

## How the prototype builds it

**Paths.** For every neuron, follow the neuron in the next layer that its output feeds most, and the neuron in the
layer before that feeds it most, from the first layer to the last. "Feeds most" is read from the weights: how well
the neuron's output direction lines up with the next layer's gate and up rows, by direction only. Joining by size made
one neuron with large input rows the next step of almost every path (157,187 of 178,733 paths on Gemma 3 1B); by
direction, the busiest neuron sits on 18,741 paths and a typical one on 2. Each distinct chain is one spline. The
norms between layers are not yet taken into account.

**Curves.** On each sample token, a spline is a Catmull-Rom curve through its points' heights.

**Taking a point out.** The two neighbouring points get four new angles: entering and leaving at each. Each angle is a
mix of 11 features of the remaining heights around the gap (the heights, their squares and products), so it can
differ per input. The mix is fitted by least squares on fitting tokens (1,024), with a little ridge.

**The check.** On held-out tokens (1,024 others), the miss is the squared difference between the new and the original
curve over the four layers around the point, divided by the original's squared size there. The neuron goes only if
the miss is at most x on every spline through it.

**Order.** Points are taken from the smallest worst miss up. Within one pass, a point whose angle was changed is not
changed again, and nothing next to an already removed point is taken.

**Planted check.** A straight line loses its middle point at almost no cost (miss 2e-8). A middle point that is pure
noise is refused on held-out tokens (miss 0.246), so the extra angle dimensions do not just fit noise.

## Known limits of the first version

1. **Gaps are not refitted.** A point next to a removed one cannot be removed, which caps how much can go.
2. **The new angles are measured, not yet written into weights.** Selections are scored as plain removal, then with
   training (back-propagation against the unpruned model) standing in for the angle change. Turning the fitted angles
   into weights most likely needs a small set of extra weights per removal.
3. **A few neurons lie on thousands of paths.** Removals around them are often blocked.
4. **The links ignore the norms between layers.**

## How results are judged

By questions, never perplexity: ARC (easy and challenge) and MMLU, asked of the unpruned converted model and of each
selection, before and after training. Testing runs on the Mac (Apple Silicon processor) through the queue.

Unpruned converted Gemma 3 1B (all 16 experts on for every token, the input the expert tuner will work on): 197 of 300
easy ARC, 139 of 300 challenge ARC, 102 on the first MMLU set.

## Before Path Splines (reference only)

The earlier method (span.py's, ported to Rust on this branch) fitted **one curve per neuron**: each neuron's firing
rebuilt as a weighted mix of up to 16 similar neurons from any layer, removed if that fit held. On Gemma 3 1B the
median such curve captured only about 21.5% of its neuron, which is part of why it was replaced. Its 1B results, for
comparison only:

| Selection | Removed | Easy ARC before → after training | Challenge ARC | MMLU |
|---|---|---|---|---|
| Unpruned | 0% | 197 | 139 | 102 |
| Per-layer limit, 99% of each layer held | 8.97% | 180 → 188 | 127 → 132 | 98 → 94 |
| Per-neuron curve within 10% of the original | 39.31% | 77 → 142 | 80 → 86 | 76 → 84 |
| Random, same size as per-layer | 8.97% | 65 → 176 | 59 → 126 | 73 → 87 |

Moving outputs between layers to stand in for removed neurons broke the model (next-token agreement fell from 84% to
27% for the per-layer selection on Gemma 3 270M), so selections are scored with plain removal.

## Next

1. Scores for Path Splines on Gemma 3 1B at x = 5%, 10% and 20%.
2. Refitting across gaps, so neighbouring points can go too.
3. Writing the angles into weights.
4. Whole experts as candidates under the same rule, for the expert tuner.
5. A Rust port, once the scores justify it.
