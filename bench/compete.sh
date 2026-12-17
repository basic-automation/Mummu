#!/usr/bin/env bash
# Competitor matrix: Mummu vs llama.cpp (CPU + CUDA) vs Strata (read-only, only
# if its HTTP endpoint is already up — never started here).
#
#   bench/compete.sh <model.gguf> [more.gguf ...]
#
# Per model, REPS rounds; inside each round the engines ALTERNATE
# (mummu-cpu, llama-cpu, mummu-cuda, llama-cuda) so machine load lands on all
# alike. Medians across rounds. Output: bench/compete-<date>.json (raw +
# medians, with git SHA, loadavg per run) and a regenerated bench/COMPETE.md.
#
# Inputs (no env knobs beyond paths that already exist on the machine):
#   llama.cpp CPU  ~/Projects/ext/llama.cpp/build/bin
#   llama.cpp CUDA ~/Projects/ext/llama.cpp-cuda/build/bin
#   llama-perplexity (CPU) built from the same source into the cargo target dir
#   wikitext-2 test slice ~/.cache/mummu/wikitext/slice40k.raw (first 40 000
#   bytes of wiki.test.raw, sha256 eba6ee63…; fetched by this script if absent)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
reps=3
tgt=/home/physics515/Projects/cargo-target-ws-m
llcpu=$HOME/Projects/ext/llama.cpp/build/bin
llcuda=$HOME/Projects/ext/llama.cpp-cuda/build/bin
llppl=$tgt/llama-ppl/bin/llama-perplexity
wt=$HOME/.cache/mummu/wikitext/slice40k.raw
date=$(date +%F)
sha=$(git -C "$here" rev-parse --short HEAD)
out=$here/bench/compete-$date.json
raw=$(mktemp -d)

if [ ! -f "$wt" ]; then
	d=$(dirname "$wt"); mkdir -p "$d"
	curl -sSL -o "$d/w.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
	(cd "$d" && unzip -o -q w.zip && head -c 40000 wikitext-2-raw/wiki.test.raw > slice40k.raw)
fi

CARGO_TARGET_DIR=$tgt nice -n 10 cargo build -q --release -p mummu --example compete --manifest-path "$here/Cargo.toml"
mummu=$tgt/release/examples/compete

evict() { python3 -c "import os,sys;fd=os.open(sys.argv[1],os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)" "$1"; }
la() { cut -d' ' -f1 /proc/loadavg; }

run_mummu() { # model dev tag [ppl]
	local extra=()
	[ "${4:-}" = ppl ] && extra=(ppl "$wt")
	python3 "$here/bench/timev.py" "$raw/$3.time" "$mummu" "$1" "$2" "${extra[@]}" 2>"$raw/$3.err" \
		| sed -n 's/^COMPETE_JSON //p' > "$raw/$3.json" || echo '{}' > "$raw/$3.json"
}
run_llama() { # model bin dev tag
	local ngl=0; [ "$3" = cuda ] && ngl=99
	local la0; la0=$(la)
	python3 "$here/bench/timev.py" "$raw/$4.time" "$2/llama-bench" -m "$1" -ngl $ngl -p 128,512,4096 -n 128 -r 1 -o json \
		> "$raw/$4.json" 2>"$raw/$4.err" || echo '[]' > "$raw/$4.json"
	echo "$la0" > "$raw/$4.load"
	# Load (cold/warm alike: whatever the page cache holds) = a 1-token run's wall.
	local t0 t1; t0=$(date +%s.%N)
	"$2/llama-bench" -m "$1" -ngl $ngl -p 1 -n 0 -r 1 -o json >/dev/null 2>&1 || true
	t1=$(date +%s.%N); python3 -c "import sys;print(float(sys.argv[2])-float(sys.argv[1]))" "$t0" "$t1" > "$raw/$4.loadwall"
}

strata=null
if curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
	strata=$(curl -s -m 5 http://127.0.0.1:8080/v1/models | python3 -c 'import json,sys;print(json.dumps(json.load(sys.stdin)))' || echo null)
fi

for m in "$@"; do
	b=$(basename "$m" .gguf)
	for r in $(seq 1 $reps); do
		# Round 1 starts each engine from an evicted page cache: its load is the cold load.
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_mummu "$m" cpu "$b.mummu.cpu.$r" $([ "$r" = 1 ] && echo ppl)
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_llama "$m" "$llcpu" cpu "$b.llama.cpu.$r"
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_mummu "$m" cuda "$b.mummu.cuda.$r" $([ "$r" = 1 ] && echo ppl)
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_llama "$m" "$llcuda" cuda "$b.llama.cuda.$r"
	done
	if [ -x "$llppl" ]; then
		"$llppl" -m "$m" -f "$wt" -c 512 --chunks 4 -t 16 > "$raw/$b.llama.ppl.out" 2>&1 || true
	fi
done

python3 "$here/bench/compete_merge.py" "$raw" "$out" "$here/bench/COMPETE.md" "$sha" "$date" "$strata" "$@"
echo "wrote $out and bench/COMPETE.md (raw: $raw)"
