#!/usr/bin/env bash
# Phone competitor run: Mummu (compete) vs llama.cpp (llama-bench) on an
# Android device over adb, binaries + models already in $D.
#
#   bench/phone.sh <raw-dir> <reps> <model.gguf basename>...
#
# Per model and per core set (f0 = the 4 mid/big cores, ff = all 8; the
# engines size their pools from the affinity mask), rep 0 is Mummu's first
# run (cold tune, persisted, + PPL) and llama-perplexity on the same slice;
# then <reps> rounds alternating Mummu and llama-bench, 60 s cool-down before
# every run. Each run logs thermalservice temps and screen state.
set -uo pipefail
raw=$1; reps=$2; shift 2
D=/data/local/tmp/mummu-bench
env="cd $D && export XDG_CACHE_HOME=$D/cache &&"
temps() { adb shell 'dumpsys thermalservice | sed -n "/Current temperatures from HAL/,\$p" | grep -E "mName=(BIG|MID|LITTLE|VIRTUAL-SKIN-LEGACY|soc_therm|battery)," ; dumpsys power | grep -m1 mWakefulness=' 2>/dev/null; }
run() { # tag cmd
	sleep 60
	temps > "$raw/$1.pre"
	local t0; t0=$(date +%s.%N)
	# Detached on the device: a dropped wireless-adb session must not end
	# (or orphan into overlap with) the run. Poll for the done marker.
	adb shell "$env rm -f r.out r.done; (nohup sh -c 'toybox time -v $2 > r.out 2>&1; touch r.done' >/dev/null 2>&1 &)"
	until adb shell "test -f $D/r.done" 2>/dev/null; do sleep 15; adb get-state >/dev/null 2>&1 || adb connect "$(adb devices | sed -n 2p | cut -f1)" >/dev/null 2>&1; done
	adb shell "cat $D/r.out" > "$raw/$1.out"
	echo "wall $(python3 -c "import time,sys;print(time.time()-float(sys.argv[1]))" "$t0")" >> "$raw/$1.out"
	temps > "$raw/$1.post"
	echo "$(date +%T) done $1"
}
for m in "$@"; do b=${m%.gguf}
for cs in f0 ff; do nt=$([ $cs = f0 ] && echo 4 || echo 8)
	run "$b.$cs.mummu.0" "taskset $cs ./compete $m cpu ppl slice40k.raw"
	run "$b.$cs.llppl" "taskset $cs ./llama-perplexity -m $m -f slice40k.raw -c 512 --chunks 4 -t $nt"
	for r in $(seq 1 "$reps"); do
		run "$b.$cs.mummu.$r" "taskset $cs ./compete $m cpu"
		run "$b.$cs.llama.$r" "taskset $cs ./llama-bench -m $m -t $nt -p 128,512,4096 -n 128 -r 1 -o json"
		run "$b.$cs.llload.$r" "taskset $cs ./llama-bench -m $m -t $nt -p 1 -n 0 -r 1 -o json"
	done
done; done
