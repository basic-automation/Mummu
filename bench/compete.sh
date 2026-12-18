#!/usr/bin/env bash
# Competitor matrix: Mummu vs llama.cpp (CPU + CUDA) vs Strata (read-only, only
# if its HTTP endpoint is already up — never started here).
#
#   bench/compete.sh <model.gguf> [more.gguf ...]
#
# Per model, REPS (5) rounds; inside each round the engines ALTERNATE
# (mummu-cpu, llama-cpu, mummu-cuda, llama-cuda). Medians across valid rounds.
#
# CPU method (the box is never quiet, so isolate instead of waiting):
# Ryzen 9 7950X3D, SMT off. CCD0 = cores 0-7 (V-cache) is the BENCH CCD, CCD1 =
# cores 8-15 the BUILD CCD. Every CPU timing run (both engines) holds
# the exclusive cpu-bench lock and runs under `taskset -c 0-7` with 8 threads
# (llama-bench -t 8; Mummu sees 8 cores via its affinity and auto races inside
# it). Cores 0-7 busy % is sampled over 1 s just before and just after each
# CPU rep (bench/busy.py); a rep is valid only if the "before" sample is
# <= 15 %. Before a rep the script waits (up to 10 min) for that. Builds run on
# 8-15 under the shared lock. GPU reps need no isolation (still alternated). Output: bench/compete-<date>.json (raw +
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
reps=5
lock=/tmp/claude-1000/s/517771085589/scratchpad/cpu-bench.lock
bench_cpus=0-7
tgt=/home/physics515/Projects/cargo-target-ws-sync3
llcpu=$HOME/Projects/ext/llama.cpp/build/bin
llcuda=$HOME/Projects/ext/llama.cpp-cuda/build/bin
llppl=/home/physics515/Projects/cargo-target-ws-m/llama-ppl/bin/llama-perplexity
wt=$HOME/.cache/mummu/wikitext/slice40k.raw
date=$(date +%F)
sha=$(git -C "$here" rev-parse --short HEAD)
out=$here/bench/compete-$date.json
raw=$(mktemp -d)
echo "raw: $raw"

if [ ! -f "$wt" ]; then
	d=$(dirname "$wt"); mkdir -p "$d"
	curl -sSL -o "$d/w.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
	(cd "$d" && unzip -o -q w.zip && head -c 40000 wikitext-2-raw/wiki.test.raw > slice40k.raw)
fi

CARGO_TARGET_DIR=$tgt flock -s "$lock" taskset -c 8-15 nice -n 10 cargo build -q -j 8 --release -p mummu --example compete --manifest-path "$here/Cargo.toml"
mummu=$tgt/release/examples/compete

evict() { python3 -c "import os,sys;fd=os.open(sys.argv[1],os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)" "$1"; }
la() { cut -d' ' -f1 /proc/loadavg; }

# CPU timing wrapper: exclusive lock, bench CCD, idle check before + after.
cpu_iso() { # tag cmd...
	local tag=$1; shift
	flock "$lock" bash -c '"$@"' _ "$here/bench/compete_cpu_rep.sh" "$tag" "$raw" "$bench_cpus" "$here" "$@"
}
run_mummu() { # model dev tag [ppl]
	local extra=()
	[ "${4:-}" = ppl ] && extra=(ppl "$wt")
	if [ "$2" = cpu ]; then
		cpu_iso "$3" python3 "$here/bench/timev.py" "$raw/$3.time" taskset -c "$bench_cpus" "$mummu" "$1" "$2" "${extra[@]}"
		sed -n 's/^COMPETE_JSON //p' "$raw/$3.out" > "$raw/$3.json"; [ -s "$raw/$3.json" ] || echo '{}' > "$raw/$3.json"
	else
		python3 "$here/bench/timev.py" "$raw/$3.time" "$mummu" "$1" "$2" "${extra[@]}" 2>"$raw/$3.err" \
			| sed -n 's/^COMPETE_JSON //p' > "$raw/$3.json" || echo '{}' > "$raw/$3.json"
	fi
}
run_llama() { # model bin dev tag
	local ngl=0; [ "$3" = cuda ] && ngl=99
	local la0; la0=$(la)
	if [ "$3" = cpu ]; then
		cpu_iso "$4" python3 "$here/bench/timev.py" "$raw/$4.time" taskset -c "$bench_cpus" "$2/llama-bench" -m "$1" -ngl 0 -t 8 -p 128,512,4096 -n 128 -r 1 -o json
		cp "$raw/$4.out" "$raw/$4.json"
	else
		python3 "$here/bench/timev.py" "$raw/$4.time" "$2/llama-bench" -m "$1" -ngl $ngl -p 128,512,4096 -n 128 -r 1 -o json \
			> "$raw/$4.json" 2>"$raw/$4.err" || echo '[]' > "$raw/$4.json"
		echo "$la0" > "$raw/$4.load"
	fi
	# Load (cold/warm alike: whatever the page cache holds) = a 1-token run's wall.
	local pin=(); [ "$3" = cpu ] && pin=(flock "$lock" taskset -c "$bench_cpus")
	local t0 t1; t0=$(date +%s.%N)
	"${pin[@]}" "$2/llama-bench" -m "$1" -ngl $ngl -t 8 -p 1 -n 0 -r 1 -o json >/dev/null 2>&1 || true
	t1=$(date +%s.%N); python3 -c "import sys;print(float(sys.argv[2])-float(sys.argv[1]))" "$t0" "$t1" > "$raw/$4.loadwall"
}

strata=null
if curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
	strata=$(curl -s -m 5 http://127.0.0.1:8080/v1/models | python3 -c 'import json,sys;print(json.dumps(json.load(sys.stdin)))' || echo null)
fi

# Devices: both by default; a leading --cpu or --cuda restricts the run.
devs="cpu cuda"
case "${1:-}" in --cpu) devs=cpu; shift;; --cuda) devs=cuda; shift;; esac
for m in "$@"; do
	b=$(basename "$m" .gguf)
	for r in $(seq 1 $reps); do
		# Round 1 starts each engine from an evicted page cache: its load is the cold load.
		if [[ $devs == *cpu* ]]; then
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_mummu "$m" cpu "$b.mummu.cpu.$r" $([ "$r" = 1 ] && echo ppl)
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_llama "$m" "$llcpu" cpu "$b.llama.cpu.$r"
		fi
		if [[ $devs == *cuda* ]]; then
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_mummu "$m" cuda "$b.mummu.cuda.$r" $([ "$r" = 1 ] && echo ppl)
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_llama "$m" "$llcuda" cuda "$b.llama.cuda.$r"
		fi
	done
	if [ -x "$llppl" ]; then
		taskset -c 8-15 nice -n 10 "$llppl" -m "$m" -f "$wt" -c 512 --chunks 4 -t 8 > "$raw/$b.llama.ppl.out" 2>&1 || true
	fi
done

python3 "$here/bench/compete_merge.py" "$raw" "$out" "$here/bench/COMPETE.md" "$sha" "$date" "$strata" "$@"
echo "wrote $out and bench/COMPETE.md (raw: $raw)"
