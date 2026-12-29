#!/usr/bin/env bash
# Competitor matrix: Mummu vs llama.cpp (CPU + CUDA) vs Strata (read-only, only
# if its HTTP endpoint is already up — never started here).
#
#   bench/compete.sh <model.gguf> [more.gguf ...] [--rank <search-model-dir> ...]
#
# Quality is scored by what a person gets (11 Dec 2026): round 1 asks each
# text model the question sets (QUESTIONS, default the rank scratch file,
# when it exists) and the table's quality row is right answers; search
# models after --rank are judged by ranking (convert-rank-judge, held-out
# questions) into the same table. Perplexity stays as a diagnostic only.
#
# Medians (min-max) across valid reps.
#
# Timing method (user rule 2026-12-18, SERIALIZE TIMING): builds run in
# parallel, timing runs alone. The build goes through gate/mummu-build (cores
# 8-15, waits while a timing window is pending). Then every (model, device)
# pair is timed in its OWN gate/mummu-time window (exclusive machine-wide, 25
# min cap; nothing is built inside it). Inside a window the engines
# ALTERNATE rep by rep (mummu, llama.cpp, mummu, ...), REPS (5) each.
# CPU reps: Ryzen 9 7950X3D, SMT off; both engines run under `taskset -c 0-7`
# (CCD0, 96 MB V-cache) with 8 threads (llama-bench -t 8; Mummu sees 8 cores
# via its affinity and auto races inside it). Cores 0-7 busy % is sampled
# over 1 s just before and after each rep (bench/busy.py); a rep is valid
# only if the "before" sample is <= 15 % (the rep waits up to ~10 min for it).
# GPU reps alternate inside the same kind of window. A Mummu tune that is not
# cached yet runs in a warm-up window of its own first (its result is cached
# by auto, so timed reps report the cached tune_s). Output:
# bench/compete-<date>.json (rows MERGE: cells this run did not cover keep
# their own sha/date) and a regenerated bench/COMPETE.md.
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
gate=/home/physics515/Projects/mummu-scratch-keep/gate
bench_cpus=0-7
tgt=/home/physics515/Projects/cargo-target-ws-sync4
llcpu=$HOME/Projects/ext/llama.cpp/build/bin
llcuda=$HOME/Projects/ext/llama.cpp-cuda/build/bin
llppl=/home/physics515/Projects/cargo-target-ws-m/llama-ppl/bin/llama-perplexity
wt=$HOME/.cache/mummu/wikitext/slice40k.raw
questions=${QUESTIONS:-/home/physics515/Projects/mummu-scratch-keep/scratch/rank/questions.json}
date=$(date +%F)
sha=$(git -C "$here" rev-parse --short HEAD)
out=$here/bench/compete-$date.json

if [ ! -f "$wt" ]; then
	d=$(dirname "$wt"); mkdir -p "$d"
	curl -sSL -o "$d/w.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
	(cd "$d" && unzip -o -q w.zip && head -c 40000 wikitext-2-raw/wiki.test.raw > slice40k.raw)
fi

[ "${1:-}" = --in-window ] || CARGO_TARGET_DIR=$tgt "$gate/mummu-build" cargo build -q -j 8 --release -p mummu --example compete --manifest-path "$here/Cargo.toml"
mummu=$tgt/release/examples/compete

evict() { python3 -c "import os,sys;fd=os.open(sys.argv[1],os.O_RDONLY);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)" "$1"; }
la() { cut -d' ' -f1 /proc/loadavg; }

# CPU timing wrapper (inside a mummu-time window, which already holds the
# exclusive lock: taking it again here would deadlock): bench CCD, idle check.
cpu_iso() { # tag cmd...
	local tag=$1; shift
	bash "$here/bench/compete_cpu_rep.sh" "$tag" "$raw" "$bench_cpus" "$here" "$@"
}
run_mummu() { # model dev tag [quality]
	local extra=()
	if [ "${4:-}" = quality ]; then
		extra=(ppl "$wt")
		[ -f "$questions" ] && extra+=(questions "$questions")
	fi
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
	local pin=(); [ "$3" = cpu ] && pin=(taskset -c "$bench_cpus")
	local t0 t1; t0=$(date +%s.%N)
	"${pin[@]}" "$2/llama-bench" -m "$1" -ngl $ngl -t 8 -p 1 -n 0 -r 1 -o json >/dev/null 2>&1 || true
	t1=$(date +%s.%N); python3 -c "import sys;print(float(sys.argv[2])-float(sys.argv[1]))" "$t0" "$t1" > "$raw/$4.loadwall"
}

strata=null
if curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
	strata=$(curl -s -m 5 http://127.0.0.1:8080/v1/models | python3 -c 'import json,sys;print(json.dumps(json.load(sys.stdin)))' || echo null)
fi

# Windows: the script re-invokes itself inside a mummu-time window with
# --in-window <dev> <model> <rawdir> <first:last | warm>. Round 1 (cold page
# cache + PPL for both engines) gets a window of its own; rounds 2-5 go two
# alternating rounds per window, so no window nears the 25-min cap.
if [ "${1:-}" = --in-window ]; then
	dev=$2 m=$3 raw=$4 span=$5; b=$(basename "$m" .gguf)
	echo "[compete] $b $dev window: open load=$(la)" >&2
	if [ "$span" = warm ]; then # uncached tune: one untimed Mummu run caches it
		run_mummu "$m" "$dev" "$b.mummu.$dev.warm"; exit 0
	fi
	ll=$llcpu; [ "$dev" = cuda ] && ll=$llcuda
	for r in $(seq "${span%:*}" "${span#*:}"); do
		# Round 1 starts each engine from an evicted page cache: its load is the cold load.
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_mummu "$m" "$dev" "$b.mummu.$dev.$r" $([ "$r" = 1 ] && echo quality)
		{ [ "$r" = 1 ] && evict "$m"; true; }; run_llama "$m" "$ll" "$dev" "$b.llama.$dev.$r"
	done
	if [ "$dev" = cpu ] && [ "${span%:*}" = 1 ] && [ -x "$llppl" ]; then
		taskset -c 0-7 "$llppl" -m "$m" -f "$wt" -c 512 --chunks 4 -t 8 > "$raw/$b.llama.ppl.out" 2>&1 || true
	fi
	exit 0
fi

# Devices: both by default; a leading --cpu or --cuda restricts the run.
# --warm first runs one untimed Mummu tune per (model, device) in its own window.
devs="cpu cuda"; warm=
while :; do case "${1:-}" in --cpu) devs=cpu; shift;; --cuda) devs=cuda; shift;; --warm) warm=1; shift;; *) break;; esac; done
models=(); rank_models=(); seen_rank=
for m in "$@"; do
	if [ "$m" = --rank ]; then seen_rank=1
	elif [ -n "$seen_rank" ]; then rank_models+=("$m")
	else models+=("$m"); fi
done
raw=$(mktemp -d)
echo "raw: $raw"
for m in "${models[@]}"; do
	for d in $devs; do
		[ -n "$warm" ] && "$gate/mummu-time" bash "$0" --in-window "$d" "$m" "$raw" warm
		for span in 1:1 2:3 4:$reps; do
			"$gate/mummu-time" bash "$0" --in-window "$d" "$m" "$raw" "$span" || echo "window $span for $m $d exited $?" >&2
		done
	done
done

# Search models: ranking, not speed — one untimed judge run each in its own
# window (it loads the model; nothing else may share the machine).
if [ "${#rank_models[@]}" -gt 0 ]; then
	CARGO_TARGET_DIR=$tgt "$gate/mummu-build" cargo build -q -j 8 --release -p mummu --example convert-rank-judge --manifest-path "$here/Cargo.toml"
	for m in "${rank_models[@]}"; do
		b=$(basename "$m")
		"$gate/mummu-time" env QUESTIONS="$questions" "$tgt/release/examples/convert-rank-judge" "$m" > "$raw/$b.rank.out" 2> "$raw/$b.rank.err" || echo "rank $m exited $?" >&2
		sed -n 's/^RANK_JSON //p' "$raw/$b.rank.out" > "$raw/$b.rank.json"
		[ -s "$raw/$b.rank.json" ] || echo "rank $m produced no RANK_JSON (see $raw/$b.rank.err)" >&2
	done
fi

python3 "$here/bench/compete_merge.py" "$raw" "$out" "$here/bench/COMPETE.md" "$sha" "$date" "$strata" "${models[@]}" "${rank_models[@]}"
echo "wrote $out and bench/COMPETE.md (raw: $raw)"
