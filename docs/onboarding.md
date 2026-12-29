# Onboarding a model into Mummu

**Mummu runs only mixtures of experts. There is no dense path, and none may be
added:** not behind a flag, not as one expert that always runs, not for a test.
A model whose feed-forward layers have no router that picks among experts is
refused by the one check, `onboard/mixture.rs`, on every way in: a file's
header, a checkpoint's tensors and a pack's manifest all pass it before a
weight is read. Bringing such a model in starts with converting it to a
mixture (`crate::convert`, below); the converted file is what runs. (An image
tower's own layers are the one part without a router.)

Mummu has **one code path** and **one loader**. Every mixture — a GGUF file
(native or converted), a checkpoint directory, a `.mummu` pack — is read by
`crate::onboard` into the same form: a graph of shared blocks whose
feed-forward work runs through one expert pool (`disk::Stored` is the one
door a server keeps models through). No model keeps a private forward pass,
and no optimisation is written for one model only. Where the weights then
run is likewise one decision, `onboard::place`, for every source alike.

This document was written on 12 December 2026 and updated on 29 December.
What no longer holds from the first version: dense models are not onboarded
at all (refused since 26 December, converted first instead); conv and LSTM
layers are not split into experts at load time (the split is written into the
converted file, and the loader only reads it); and a checkpoint directory is
not a way around the mixture check.

This document describes how a new model is brought in, and the rule that makes
the library get better with each one: **every feature a model brings is
generalised so that every other model gets it too.**

## Principles

1. **One runtime path.** Models run on the shared graph runner
   (`crate::onboard`). A model's own code is limited to mapping its weights and
   config onto shared blocks.
2. **Every feed-forward layer is routed.** Its experts are rows of the
   `ExpertPool`, and its router picks among them for each token. How many run
   is not limited: tuning turns experts off for the hardware, and a model not
   yet tuned on comparable hardware runs all of them. Experts every token runs
   may stand beside the routed ones. Layers in a row may share one router when the
   header's `<arch>.expert_route_block` says how many: the first of them
   chooses, the others run its choice, which reaches them as a value of the
   run (`ir::Block::Route`), a row a token. A layer without either cannot be
   written down (`ir::By`), and nothing at load time turns a dense layer into
   experts. Experts may have no gate (a split Whisper or ALBERT part:
   `act(up·x + up_bias)` then `down`): one `ffn_up_exps` `[in, units]` with
   its bias, one `ffn_down_exps` `[units, out]`, the units stored expert after
   expert unpadded at the widths in `<arch>.expert_feed_forward_lengths`, and
   `ffn_down.bias` added to the output once (`features::Ungated`,
   `nn::PlainExpert`). Their outputs are added plainly: the router only
   chooses, so with every expert on the layer is the part it was split from.
   No gate is made up for them; they run expert by expert in plain tensor
   products, not in the kernels that run gated banks. A voice model (Kokoro)
   loads only from its file of experts (`onboard::voice`): the text encoder
   under `bert.` in text-model names, every other part under the
   checkpoint's names, and each part split into experts (a conv pair, a conv,
   an LSTM direction) named by its prefix and found by its router; its
   expert tensors stand in for the checkpoint's, units in the file's order.
   With every expert on, the network is the original; a router that leaves
   units out zeroes them after the norm and activation between a pair's
   convs (the norm counting only the frames they ran), and an LSTM unit left
   out gives 0 and keeps its cell (`voice::Gate`, `ir::Block::Gated`,
   `ir::Block::Masked`, `voice::gated_lstm`).
3. **Generalise, don't keep or drop.** When a model has something no other
   model has, it becomes a shared block, a pool feature or a runner feature,
   so every model can use it. The only things left model-specific are weight
   names and config fields.
4. **Optimise after convergence.** A model is migrated for correctness first.
   Speed work happens once everything is on the shared architecture, so each
   optimisation lands once and helps every model.
5. **Optimisations are automatic.** The user never sets a flag. `mummu::auto`
   tries each candidate setting (mildest first), keeps it only if it is
   measurably faster and output quality holds, and caches the decision per
   weights × machine.
6. **Quality is judged by usefulness, not closeness.** Text is judged with
   probes and perplexity; speech with Whisper (WER, CER and transcript NLL).
   An output may drift from the reference as long as it stays as useful.

## The onboarding steps

### 1. Read the features
A model needs no code of its own to load. `onboard::features` reads
what each layer is made of off the header: the tensors present, their shapes
and the metadata (attention with its bias, q/k norm, output gate and sparse
indexer; short conv; DeltaNet; routed feed-forward, with a shared expert or
not; residual streams; n-gram rows; a draft layer; a tied head).
`onboard::build` turns that into the graph, and `onboard::weights` hands over
the values: native blocks mapped from the file, floats read.

- **An architecture nobody named loads** when it is made of these blocks.
- **Nothing is passed over.** The features say which tensors the file must
  have; one no block takes, one missing or one of another shape is refused by
  name, and so is a metadata key nothing understands.
- **`onboard::arch` is the only place with family names.** An entry holds what
  the file does not state (a rotary order, a gate's activation). A family that
  needs nothing special has none.
- A checkpoint directory is the same thing, safetensors or a PyTorch state
  dict (`crate::pytorch`): `onboard::hf` gives its tensors their GGUF names
  and its `config.json` the GGUF keys. It passes the same mixture check: a
  dense checkpoint is refused before anything else about it can be wrong.
- An encoder is other values of the same features: attention both ways,
  learned positions, norms after each part, frames through a stem of
  convolutions in place of a token table. An encoder-decoder file is two
  models (`onboard::parts`), the decoder with cross-attention.
- Storage tricks are undone here: matrices stacked into one tensor
  (`attn_qkv_gate`, an attention's three in `attn_qkv`, a gate on top of its
  `ffn_up`) are read as their parts, experts in tensors of their own become
  rows, and `Q4_0` and `Q5_0` blocks are written again as the `Q8_0` ones that
  hold the same values.
- Constants a family trains with are data on the same blocks: rotary scaling
  is divisors and a gain on the one table (`nn::Rope`), a factor on attention
  scores is that gain too, and factors on the parts, the token rows and the
  logits become one factor on the rows, one on the last norm and the norms'
  epsilon.
- An image tower in the same file is left alone; text does not run through it. An `mmproj` file's tower goes through the same builder: `vision::VisionTower` turns pixels into patch rows and rotations, and its layers are a graph that takes them as given (`rows_given`).

`cargo run --release -p mummu --example gguf-info -- --check <files>` says for
each file whether it loads, as what, or what it is refused for; `load-logits`
prints numbers to hold against llama.cpp's on the same file.

A new kind of layer is a new variant of `features::Mixer` or `FeedForward`,
its tensors in `Features::tensors`, its module in `build`, and a toy in
`onboard::toys`, which every generic test then runs over.

### 2. Build the graph
Express the model as a list of shared nodes (`onboard::ir`): embedding,
attention (causal, bidirectional, cross, sparse via the QSA indexer),
DeltaNet, short conv, conv / transposed conv, LSTM, norms, hyper-connection
mix, per-layer n-gram embeddings, expand (duration alignment), heads. Each
node records where it came from, its state, and its device.

If the model needs a node that doesn't exist, **write it as a generic node**
in `nn/` (see "Generalising a feature" below), not inside the model's file.

### 3. Convert to experts
Conversion happens before loading, never in it. A dense model is turned into
a mixture by `crate::convert`: neurons are joined into paths through the
whole model (splines fitted to how each neuron's firing follows the others),
one router choice picks a path for every layer of a block, and router and
experts are trained together against the whole model. The result is written
as a new file (next section); the loader reads that file like any native
mixture and splits nothing itself.

Every learned layer of the file is then an expert pool entry:
- Feed-forward: the experts the file has, plus any shared expert, in one pool.
  A layer that is not split into experts is refused.
- Conv / transposed conv and LSTM (speech models): the experts the converted
  file holds, at the widths it states. A voice model loads only from such a
  file of experts.

Experts are views into the layer's weights, not copies, so running experts one
by one is the same arithmetic as running the layer, and with every expert on
a converted model is the model it was split from.

### The converted file: types and layouts

A converted model is a GGUF file in one of three layouts, all read by the one
loader. In each, every tensor outside the feed-forward parts is the source's
own, in the source's own type, and the experts stand end to end at their true
widths (`<arch>.expert_feed_forward_lengths`), never padded to one width.

- **Gated text models (layout v3, `convert::write`).** Per layer: the
  always-on part as a shared expert (`ffn_gate_shexp`, `ffn_up_shexp`,
  `ffn_down_shexp`), the experts end to end (`ffn_gate_exps`, `ffn_up_exps`
  as `[hidden, Σ widths]`; `ffn_down_exps` as `[Σ rounded widths, hidden]`),
  and the router (`ffn_gate_inp`, f32) at the first layer of each block of
  `<arch>.expert_route_block` layers. Gate and up keep the source's type and
  its row bytes — the regrouping only reorders rows. Down keeps a float
  source's type and values; from a quantized source it is written `Q4_0`,
  `Q5_0` or `Q8_0`, because regrouping cuts the source's blocks, each expert
  rounded up to 32 units with zero padding. Search models (embedders,
  rerankers) use the same layout with every expert on and each tensor in the
  checkpoint's own type, bf16 included (`convert::rank`).
- **Ungated parts (Whisper, BERT-class encoders).** One `ffn_up_exps`
  `[in, units]` with its bias and one `ffn_down_exps` `[units, out]`, units
  expert after expert unpadded, a shared expert beside them, `ffn_down.bias`
  added once (principle 2). No gate is made up.
- **Voice models (voice layout v1, `convert::kokoro::write`).** Each expert
  site, named by its tensor prefix, keeps its units in expert order at their
  true widths (`_exps`, `P.expert_feed_forward_lengths`) with its always-on
  units as a shared expert (`_shexp`); the text encoder stands under `bert.`
  in text-model names. Parts that cannot have an order of their own are
  written whole.

A `.mummu` pack is the other converted form: import writes every tensor at
every stored precision (`q4`, `q8`, `f16`, `f32`; `q2` for ternary sources)
beside the source header, and placement picks the level each weight is read
at. A pack of a dense model is refused by the same check as a file.

What the loader keeps as stored, native or converted: the k-quant blocks
`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` and the 32-value blocks `Q4_0`, `Q5_0` run in
their own kernels; floats (`f32`, `f16`, `bf16`) are read as floats. A type
no kernel takes is read as floats or refused by name, never silently
approximated.

### 4. Prove parity
Before the model's old code is deleted, the graph must match it:
- **Lib test model:** bit-identical.
- **Real weights:** prefill plus at least 8 greedy steps; report max|Δ| and
  whether the generated tokens match. For speech, the same transcript on real
  speech.

Results recorded before dense models were refused (2026-12-26), most of them of
dense models: qwen2.5-1.5B, OLMoE-1B-7B, Qwen3.5-2B, LFM2.5-1.2B and
Qwen4 35B were all bit-identical (max|Δ| = 0). Qwen3.6-35B-A3B (`qwen35moe`) had no private path to compare against (it was onboarded straight onto the graph); it is checked by coherent generation, native vs Q8 agreement, and speculative = plain on the toy model. Whisper-tiny.en gave the same
transcript, with differences of about 2e-5. Kokoro was bit-identical at
keep-all.

### 5. Audit and generalise
List every feature the old code had: runtime paths, caches, diagnostics,
prefetching, streaming, threading. For each one:
- if it already exists in the shared code, use it;
- if it is generally useful, move it into the shared code (see the next section);
- only if it is inherently tied to this one model's weights or config does it
  stay as a mapping detail.

No feature may be silently lost. The audit's list goes in the commit or PR.

### 6. Delete the private path
The old forward moves under `#[cfg(test)]` as the parity reference, and is
removed from the runtime.

### 7. Let auto tune it
Nothing model-specific to do: `auto` sees the new model's quant sites, expert
pools and knobs, and tunes them like any other. Every pool gets the same knob
set from `auto::pool_knobs` (top-k or keep-fraction, lookahead prefetch, the
miss split, expert placement), judged by the standard text or speech judge.
A graph-runner language model is tuned by `auto::tune_graph`;
`mummu::init` tunes every registered model kind (`InitModel::Kokoro`,
`InitModel::Lm`) in the background.

## Generalising a feature

A feature is generalised when any model can use it without new code. Ask:

- **What is the operation, stripped of the model's vocabulary?** Kokoro's
  "duration alignment" is "repeat each row N times": a gather from counts, the
  same primitive the expert pool uses to dispatch tokens. Whisper's encoder
  attention is a cross-attention kind any decoder can use.
- **Where does it live?**
  - **Graph node:** a computation, for example hyper-connections, PLE, QSA, expand, STFT.
  - **Pool feature:** how experts are stored, placed or run, for example int8 experts, tiers and placement, staging (`ExpertExec::copy_to`), lookahead, the miss split, remote/local overlap, Hadamard folds.
  - **Runner feature:** how the graph executes, for example static decode, device placement, streaming windows, thread pools, profiling and tracing.
  - **Decode feature:** generation strategy, for example speculative drafters (n-gram, MTP).
- **Does auto decide when it's used?** If it trades speed against anything,
  it becomes a knob that auto measures.

### Examples from the migration

| Came from | Feature | Now shared as |
|---|---|---|
| qwen35 | Hadamard folds | node property |
| qwen35 | remote FFN pool | `ExpertPool`; where whole parts and experts run is `onboard::place`'s call |
| qwen35 | experts staged from the host (`StagedExpert`) | pool staging (`ExpertPool::stage_unit`, `ExpertExec::copy_to`) for every expert kind |
| qwen35 | `ffn_skip_tau` | the keep-fraction of a speech model's sequence layers (`auto::pool_knobs`) |
| olmoe | tier planning | one placement for every graph (`onboard::place` over `nn::placement` and `mummu_schedule::choices`) |
| olmoe | per-request re-tier (`moe_adapt`) | `onboard::place::after_request` |
| qwen4exp | hot/cold placement (f32 hot experts, cold on slow cores) | partly resident rows (`nn::residency`), the `placement` knob for every graph |
| qwen4exp | file-backed bank read-ahead | in-place staging (`stages_in_place`), lookahead for every pool |
| qwen35 | layers split across devices, a precision per layer (packs only) | the one placement (`onboard::place`): a pack's levels are options of its plan (`onboard::source`), raced and judged by the `float-linears` knob |
| qwen35 | pool and layer traces | runner diagnostics under `MUMMU_TRACE` |
| qwen35 | head-skipping `forward_advance` | every graph model |
| qwen3 | embedding pooling, static cache | `onboard::pool`, `static_step` |
| olmoe | next-router prefetch | pool feature, offered for every staging pool |
| qwen4exp | hyper-connections, per-layer n-gram embeddings | `nn/hyper.rs`, `nn/ple.rs` |
| qwen4exp | sparse-attention indexer | `nn/qsa.rs` node |
| qwen4exp | MTP layer | a draft source for speculative decoding, for any model with MTP layers |
| qwen35moe | MTP graph per model | `Graph::mtp`: any graph carrying an MTP graph drafts through it (`CausalLm for Graph`: `last_hidden` from its `Tap`, `mtp_drafter`) — no model wrapper needed |
| qwen35moe | routed experts kept in the file's k-quant blocks | `DeviceExpert` over `nn::kquant` sites, tuned by the `weights-precision` knob; routed + shared experts in one pool (`moe::with_shared`), `Block::Routed` seen by `auto::tune_graph` |
| qwen35moe | the machine's GPU beside a host-run model | `auto::accelerator`: every stageable pool's miss split runs there and a `gpu-placement` knob offers it as a placement tier (raced like `hot-placement`; a native k-quant unit stages as f32, budgeted at f32 bytes) |
| qwen35moe | speculation that is as good, not identical | lossy acceptance (`spec::ACCEPT_STEPS`, `Picker::accept`) for every drafter; `spec::tune_acceptance` races each setting and judges its per-token log-probability shortfall against the text judge's KL budget; run by `tune_graph` |
| spec research (Cascade, Expert Bytes, Limits, KnapSpec) | online speculation controller | `spec::Window` per drafter arm: per-device per-row verify costs, off on the first measured loss, probes with exponential back-off while losing, and an early stop that drafts on only while the chain's expected gain pays for one more row plus the drafter's per-token cost (`Window::worth`, confidence calibrated against measured acceptance) |
| spec research (FR-Spec, VocabTrim) | trimmed draft vocabulary | `Graph::trim_head`: any MTP drafter also drafts over the 32k/16k most frequent tokens (`spec::vocab_rank`: counted from the model's own prompts and outputs per model, BPE id order as the prior), built in the background, each size an arm of the online race; verification keeps the full vocabulary |
| spec research (Lever) | lazy verify head | `CausalLm::forward_rows_hidden` + `head_logits`: the output layer on the first draft's row, the rest only if it is kept; `spec::tune_lazy_head` races it against the eager head (same tokens required), run by `tune_graph` |
| spec research (PLD, suffix decoding) | model-free drafting | `spec::PromptLookup` for every model: longest earlier suffix (≤12 tokens), majority continuation across its occurrences, agreement as confidence for the early stop |
| qwen35moe | NextN on routed files only | any file's NextN block loads into the same `Graph::mtp`, when its feed-forward part is routed too |
| whisper | cross-attention, conv stem | attention kind; shared conv nodes; both read off the header by `onboard::features` |
| minilm | learned positions, norms after each part, a GELU layer without a gate | features of the one builder |
| kokoro | STFT/iSTFT with phase-edge fix | `nn/stft.rs` |
| kokoro | streaming windows | `nn::stream` |
| kokoro | pinned thread pool | `Graph::pool`, one slot shared by its three graphs |
| kokoro | its whole network | three graphs built by `onboard::speech`: the text encoder (an ALBERT: narrow rows, one layer run twelve times) by the one builder, the rest from nodes any graph can hold (LSTM, transposed conv, style-conditioned norms, residual conv stacks, STFT) |
| kokoro | frame gate, branch drop, magnitude threshold, LSTM pruning and low rank | `onboard::knobs`: offered to any graph that holds the blocks, judged by `mummu::auto` |
| kokoro | per-chunk int8 conv plan, silence skip | int8 experts, `ExpertPool::run_int8` |
| kokoro | duration alignment | generic expand node (gather from counts) |
| kokoro | shifted-GEMM conv | `nn/conv.rs`, used by every conv |

## Rules of thumb

- **No user flags.** Debug output goes through the single `MUMMU_TRACE=<list>`. Tuning can be disabled with `MUMMU_AUTO=off|trace`. Placement, packing, caches and skipping have no variables: the planner and auto decide them.
- **One placement planner.** Where a weight lives (GPU VRAM, host RAM, its disk-backed home) and at which precision is decided by `onboard::place` over `nn::placement`, from measured hotness and free memory (`vram`, `MemAvailable`), and re-planned after each request. Every weight's home is the host (the mapped file, for native blocks); what placement puts on a card is a copy, so taking it back needs neither an upload nor an allocation. The trunk and the pool rows are placed by the one plan, and a GGUF, a checkpoint and a pack all go through the same call. A server tells it what a request needs, how busy the machine is and when the card is someone else's; it does not decide placement itself.
- **Every expert kind stages.** A new `ExpertExec` implements `copy_to` (or `stages_in_place`), so lookahead, the miss split and placement work for it without new code.
- **Caches and downloads go under Mummu's managed dirs**, `persist::dir()` / `persist::models_dir()`, sized from free space (`diskcache::managed`, the pack beside the model). Hosted weights are verified by sha256.
- **Auto judges the combination.** Each knob is judged with the earlier picks set, and the final set is judged once more; while it misses the bar, the latest lossy pick goes back to exact.
- **The default path is never slower than the plain one.** A feature that loses on a machine is switched off there by auto.
- **When in doubt, it's general.**
