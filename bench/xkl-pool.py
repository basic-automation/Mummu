#!/usr/bin/env python3
"""Pool `XKL_CHUNK` lines (examples/xkl) from split or cut-short runs.

    bench/xkl-pool.py run1.log [run2.log ...]

Prints the summary examples/xkl prints for one whole run: PPL of both
engines, their paired ratio and its standard error (the larger of the
per-token and the per-chunk-cluster one), mean KL and top-1 agreement.
A chunk measured twice counts once (the last).
"""
import json
import math
import sys

chunks = {}
for path in sys.argv[1:]:
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("XKL_CHUNK "):
                c = json.loads(line[len("XKL_CHUNK "):])
                chunks[c["chunk"]] = c
cs = list(chunks.values())
if not cs:
    sys.exit("no XKL_CHUNK lines")
n = sum(c["n"] for c in cs)


def tot(k):
    return sum(c[k] for c in cs)


md = (tot("nll") - tot("nll_llama")) / n
se_tok = math.sqrt(max(tot("d2") - n * md * md, 0) / (n - 1) / n)
means = [(c["nll"] - c["nll_llama"]) / c["n"] for c in cs]
k, mc = len(means), sum(means) / len(means)
se_chunk = math.sqrt(sum((m - mc) ** 2 for m in means) / (k - 1) / k) if k > 1 else float("inf")
ratio, se = math.exp(md), max(se_tok, se_chunk)
print("XKL_POOL " + json.dumps({
    "chunks": k, "scored": n, "ppl_mummu": math.exp(tot("nll") / n), "ppl_llama": math.exp(tot("nll_llama") / n),
    "ppl_ratio": ratio, "ppl_ratio_se": ratio * se, "budget_left": 0.03 - (ratio - 1), "resolved": ratio * se <= 0.01,
    "kld_mean": tot("kld") / n, "top1_same": tot("same") / n,
}))
