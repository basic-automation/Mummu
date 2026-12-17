#!/usr/bin/env bash
# Token-aligned cross-engine quality check: Mummu vs llama.cpp on llama.cpp's
# own token ids and chunk boundaries.
#
#   bench/xkl.sh <gguf> [cpu|cuda] [chunks]
#
# 1. llama-perplexity (CPU build from bench/compete.sh) writes its quantised
#    log-probs for every scored row: --kl-divergence-base (cached per model).
# 2. examples/xkl replays the same tokens through Mummu (prefill + decode) and
#    prints XKL_JSON: Mummu PPL, llama.cpp PPL on the same rows, mean/max
#    KL(llama || mummu), top-1 agreement, and where Mummu's tokenizer first
#    diverges from llama.cpp's ids (null = identical).
# Text: wikitext-2 test first 40 kB (the compete.sh slice), ctx 512.
set -euo pipefail
m=$1; dev=${2:-cuda}; chunks=${3:-4}
tgt=/home/physics515/Projects/cargo-target-ws-m  # where compete.sh builds llama-perplexity
llppl=$tgt/llama-ppl/bin/llama-perplexity
wt=$HOME/.cache/mummu/wikitext/slice40k.raw
[ -f "$wt" ] || { echo "run bench/compete.sh once to fetch $wt" >&2; exit 1; }
[ -x "$llppl" ] || { echo "no llama-perplexity at $llppl (bench/compete.sh builds it)" >&2; exit 1; }
cache=$HOME/.cache/mummu/xkl; mkdir -p "$cache"
base=$cache/$(basename "$m" .gguf).c512.n$chunks.kld
[ -f "$base" ] || "$llppl" -m "$m" -f "$wt" -c 512 --chunks "$chunks" -t 8 --kl-divergence-base "$base" > "$base.log" 2>&1
cargo run --release -q -p mummu --example xkl -- "$m" "$dev" "$base" "$chunks" "$wt" 2>/dev/null | grep XKL_JSON
