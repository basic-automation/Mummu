# Removing FFN neurons from Qwen2.5-1.5B: preliminary report (PR #192)

2026-12-26, measured on the dev machine (Ryzen 9 7950X3D, RTX 4070 Ti Super). Preliminary: a 50% run is still going. Paths under `~/Projects/mummu-scratch-keep/` are local scratch, not in git.
Tags: [Certain] measured or read from files; [Likely] strong inference; [Guessing] a gap filled.

## In short

- The core-alone test: on perplexity, a folded core alone matched core plus switched groups at 60% off and beat it at 26% off. [Certain]
- But the folded cores fail on questions: ARC fell from 83.0% to 37.7%, 28.8% and 25.0% (25.7%, 48.6% and 60% removed). Perplexity hid it. [Certain]
- Splines through the whole model, with every LAYER held to 95%, removed 20.1% of the FFN neurons and kept ARC at 76.0%. Weakest-first, with the same count per layer on the same text, got 63.0%; random, 54.2%. [Certain]
- After one turn of back-propagation, weakest-first caught up: 79.0% against the splines' 77.7% at 20%, and 75.8% each at 34%. Random was a little behind, at 72.5%. [Certain]
- Reading: splines pick the best neurons when there is no retraining; with retraining, simple weakest-first does as well. [Likely]

## 1. Core alone

`expert-core <qwen2.5-1.5b-instruct-q4_k_m.gguf> texts2/calibration.txt texts2/test.txt --fit 32768 --test 4096 --cores 3584,4480,6656 --ridge 1,10,100 --loss 5,20`
Code: 39ecbd0 merged with main ff28244, plus the local file `crates/mummu-bench/examples/expert-core.rs`. `switching.rs` is unchanged; not committed. 4,405 s, peak 34.6 GB. Checks: the "worked out here" row equals the model at 25.28, and the fold agrees with `Core::shares` to 4e-6. [Certain]

| What runs | Off | Perplexity (4,096 tokens) | First 1,024 | Same first choice |
|---|---|---|---|---|
| whole | 0% | 25.28 | 16.33 | 100% |
| core 2304 folded + switched k-means experts, 5% loss | 27.1% | 30.51 | 19.53 | 75.9% |
| same, 20% loss | 60.8% | 38.90 | 24.38 | 63.6% |
| core alone folded, 6656 (ridge 0.001 / 0.01 / 0.1) | 25.7% | 27.91 / 27.86 / 27.75 | 18.06 / 18.03 / 17.95 | 79.7-80.3% |
| core alone folded, 4480 | 50.0% | 33.76 / 33.67 / 33.35 | 21.27 / 21.20 / 20.95 | 67.9-68.2% |
| core alone folded, 3584 | 60.0% | 37.79 / 37.70 / 37.53 | 23.95 / 23.92 / 23.91 | 63.1-63.6% |
| core alone dropped, 6656 / 4480 / 3584 | | 35.57 / 63.44 / 122.64 | | |

Plain answer: on perplexity, core alone matches core plus switching at 60% off and beats it at 26% off. The switched rows use oracle choices.

The cores of 6656, 4608 and 3584 (ridge 0.1) were saved as real Q4_K_M files and asked questions [Certain]:

| | Off | ARC (600) | Perplexity, quality.txt (60,000 characters) |
|---|---|---|---|
| whole | 0% | 83.0% | 25.10 |
| core 6656 folded | 25.7% | 37.7% | 27.74 |
| core 4608 folded | 48.6% | 28.8% | 33.23 |
| core 3584 folded | 60.0% | 25.0% | 37.09 |

Asked for the capital of France, core 6656 answers "France is a capital region." The files are sound: their perplexity matches the unpacked cores. [Certain]

## 2. Two causes found

- **Calibration text**: a novel, Rust and Mummu's docs, with no conversations or questions. [Likely] a cause.
- **First-token outliers**: in layers 1, 2 and 26, a passage's first token makes the FFN output 654, 484 and 191 times as long as a typical token's. Unweighted least-squares fits served that one token. Fixed by weighing every token alike, and by never letting neurons that fire over 5 times harder on the first token stand in for others. [Certain]

## 3. Methods compared on ARC and MMLU

How scored, for every row: ARC = the first 300 of each test split (Easy, Challenge); MMLU = 290 test questions from 24 subjects; one letter, greedy, llama.cpp e1d0e16 llama-server on the CPU; perplexity = llama-perplexity -c 512 on quality.txt. Removed versions are whole-size files with zeroed output weights for removed neurons, ffn_down requantized to its original types; the whole model is the original file. Standard error is about 1.6 points on ARC and 2.9 on MMLU. [Certain]

### 3a. Old calibration text, after the first-token fix. Each method decided its own count. [Certain]

| Method (rule) | Removed | ARC | MMLU | Perplexity |
|---|---|---|---|---|
| whole | 0% | 83.0 | 53.4 | 25.1 |
| splines in one layer, each neuron held to 50% | 0.83% | 82.3 | 53.4 | 28.7 |
| weakest-first, layer keeps 99% of strength | 4.84% | 79.8 | 51.4 | 26.4 |
| random, as many as splines at 50% (rest fold in) | 4.93% | 77.0 | 46.2 | 26.8 |
| pivoted QR, every one held to 90% (rest fold in) | 4.20% | 75.2 | 45.5 | 28.0 |
| weakest-first, 95% | 18.0% | 58.3 | 38.3 | 31.6 |
| pivoted QR, 80% | 18.8% | 29.2 | 22.1 | 37.7 |
| random, as many as splines at 30% (rest fold in) | 21.7% | 34.0 | 27.2 | 34.1 |
| weakest-first, 90% / with the rest folding in / random, same count | 30.8% | 33.2 / 30.2 / 31.0 | 25.2 / 27.9 / 26.9 | 39.4 / 32.8 / 47.0 |
| weakest-first, 80% | 50.1% | 24.2 | 19.0 | 83.8 |

Single-layer splines, each neuron held to x%, removed: 99% 0.00%, 90% 0.01%, 70% 0.18%, 50% 0.83%, 30% 3.23%, 20% 6.67%, 10% 17.1%, 5% 35.6%.

### 3b. How far a neuron's firing pattern can be traced. 1,680 neurons; helpers picked on 9,198 tokens and judged on 3,066 others. [Certain]

| 16 helpers taken from | Median held | Held to 50% or more |
|---|---|---|
| own layer | 24.8% | 9.2% |
| one layer before to one after | 26.9% | 10.3% |
| all before it | 27.1% | 10.8% |
| whole model | 27.9% | 11.5% |

64 helpers from the whole model: median 31.8%, and 0.4% of neurons held to 90%. The best 16 lie 23% 5+ layers before, 17% 2-4 before, 10% 1 before, 14% own layer, 9% 1 after, 13% 2-4 after, 14% 5+ after.

### 3c. Splines through the whole model (PyTorch, `span.py`). Broad text: 3,367 ARC training questions, 789 Dolly conversations, 87 pieces of the old text; 499,273 tokens. [Certain]

How it works: patterns from 96 passages x 128 token positions (first token left out), every fourth passage held out. Each neuron's curve uses up to 16 helpers chosen from its 64 most alike anywhere in the model. 83 "giant" first-token neurons are never removed; 1,044 first-token neurons never stand in. Affected curves are refitted to the original after every removal; stand-ins are added to the helpers' output weights.

| Rule | Removed | ARC | MMLU | Perplexity |
|---|---|---|---|---|
| each neuron held to 50%, first-token bug present | 4.93% | 23.2 | 19.0 | 1,444 |
| each neuron held to 50%, bug fixed | 4.76% | 28.0 | 19.7 | 67.6 |
| **each LAYER held to 95%** (strength-weighted) | **20.07%** | **76.0** | **44.8** | 44.2 |
| each layer held to 90% | 34.09% | 67.2 | 35.9 | 78.5 |

### 3d. Fair controls: the same broad text, and the same number removed from each layer as "layer 95%". [Certain]

| Who chose the 20.07% | ARC | MMLU | Perplexity |
|---|---|---|---|
| splines, spline stand-ins | 76.0 | 44.8 | 44.2 |
| splines, nothing stands in | 76.0 | 44.1 | 46.0 |
| weakest-first, nothing stands in | 63.0 | 34.5 | 60.1 |
| random, nothing stands in | 54.2 | 32.1 | 110.7 |
| (weakest-first until each layer loses 5%: 16.81%) | 66.5 | 36.9 | 56.9 |

Of layer strength removed: splines 6.7% on average, weakest 6.2%, random 20.1%.

## 4. Back-propagation (PyTorch 2.16, `adjust.py`)

Setup: only the output weights of the neurons that stay are trained. The loss is KL to the whole model's next-token distribution plus each layer's relative distance from the whole model's residual stream. Adam, lr 5e-5 cosine, 4 x 512 tokens a step, broad text, 16 passages held out, the rest bf16 and frozen. One turn is 13 minutes on the RTX 4070 Ti Super (1,480-1,615 of 3,000 planned steps). PyTorch's Qwen reproduces Mummu's perplexity exactly (25.28 / 16.33). [Certain]

| One turn each | Removed | ARC | MMLU | Perplexity |
|---|---|---|---|---|
| splines (layer 95%) | 20.07% | 77.7 | 44.1 | 29.2 |
| weakest-first, same count per layer | 20.07% | 79.0 | 44.1 | 28.9 |
| splines (layer 90%) | 34.09% | 75.8 | 43.1 | 33.2 |
| weakest-first, same count | 34.09% | 75.8 | 43.1 | 32.2 |
| random, same count | 34.09% | 72.5 | 40.3 | 35.6 |

Per question at 34%, right of 890: splines 580, weakest 580, random 552. Splines vs weakest: 64 right only by one, 64 only by the other. Against random, a split that uneven comes by chance with p 0.057 (splines) and 0.047 (weakest). Held-out KL 0.19-0.34 nats against 0.06-0.12 on training text: it starts to memorise. [Certain]
For comparison: OLMoE 7B 68.2 / 44.5 / 32.3; LFM2.5 1.2B 64.3 / 43.8 / 40.2. [Certain]

## 5. The Mac check (scoring only)

Plain Qwen, same file, llama.cpp e1d0e16 on the CPU. PC: perplexity 25.1043 +/- 0.909, ARC-Easy 267, ARC-Challenge 231, MMLU 155, 8 min. Mac: 25.0941 +/- 0.909, 266, 231, 157, 6 min. Perplexity 0.041% apart (0.2% allowed); 18 of 890 answers differ (2.0%, 1% allowed). It does not pass, so scoring stays on the PC. [Certain]

## 6. Interpretation

- Without retraining, the layer-held spline rule is the best selector measured: +13 ARC over weakest-first and +22 over random at the same count. [Certain] Its stand-ins add nothing (76.0 with or without), so the gain is in WHICH neurons go. [Likely]
- With one turn of back-propagation, the choice matters little: splines and weakest-first tie, and random is about 3 points behind (p about 0.05). [Likely]
- Perplexity misled three times: folded cores, single-layer splines, the 34% splines. Judge with questions. [Certain]
- A third of these neurons can go at about -7 ARC / -10 MMLU after back-propagation. [Certain] Speed is not measured; the limit is about 1.3x for generation at 34% (FFN 71% of bytes read per token). [Likely]

## 7. Feasibility: splines at auto-tune time, or in real time

- **At auto-tuning / onboarding, once per model: feasible.** [Likely] Cost on this card for 1.5B: about 1-2 min of patterns, then 5-12 min of selection, about 11.5 GB of card memory (PyTorch); a CPU path would be slower. The result is a smaller FFN with a real speed-up, cached like other tuned knobs. It needs a broad built-in calibration text, the first-token guard, and a question-based quality check, not perplexity. If a short training pass is affordable at onboarding, weakest-first plus back-propagation is just as good and simpler. For a 35B-A3B MoE, the spline search as written does not scale: about 5 million expert neurons, each expert seeing few tokens. [Likely]
- **In real time, per token: not feasible with splines.** [Likely] The spline rule rests on statistics over many tokens; per token it would need a predictor that knows which neurons matter before computing them. Measured background: the oracle ceiling is high (each neuron by itself: 50% off at perplexity 17.62 against 16.33 on 1,024 tokens), but oracle-switched groups lost to the folded core alone, and Mummu's roadmap records neuron-level skipping as parked (about 20% of bytes saved at a quality cost; 96-98% of down-projection groups stay live). Splines as a per-token stand-in hold a median 28% of a neuron: too little.
- **In between, once per prompt** (choose the FFN from the prefill, decode with it): untested here. Splines are too slow per prompt (minutes); a weakest-per-prompt choice is cheap. Mummu's parked `neuron_sparse` harness has a GRIFFIN-style mode for this. [Guessing] worth a test.

## 8. Running now

50% comparison on wider text (broad + old calibration text + 599 ARC validation questions; 895,878 tokens; ARC test questions excluded): splines with layers held to 80%, and weakest-first with the same count per layer. Both scored before, then after full back-propagation (3,000 steps, about 2-3 turns each). It runs in the dev machine's card queue at normal priority; the spline run may stop at its 11-minute limit below 50%. [Certain]

## 9. Where things are

- Local worktree, not committed: `crates/mummu-bench/examples/expert-core.rs`, `expert-core-save.rs`, `expert-spline.rs` (`expert-budget.rs` is on this branch as 4b32934).
- PyTorch code: `~/Projects/mummu-scratch-keep/scratch/expert-redundancy/torch/code/` (`qwen.py`, `span.py`, `adjust.py`, `weak.py`, `halfway.py`, `why.py`, tests).
- Scores: `.../expert-redundancy/scores/` (json, ppl, answers). Earlier full report: `.../expert-redundancy/fast-layer-report.md`.
- This report is the only file pushed from that work.
