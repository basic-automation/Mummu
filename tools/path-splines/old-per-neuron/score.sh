#!/bin/bash
# score.sh <name | whole>... : ARC and MMLU as in bench/NEURON-REMOVAL.md (scripts of expert-redundancy, unchanged), and a few answers to read; on the processor
export CUDA_VISIBLE_DEVICES=
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select L=/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy X=/home/physics515/Projects/ext/llama.cpp P=18581
export PYTHONPATH=$X/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0
Q=/home/physics515/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf; T=$S/tmp; mkdir -p $T $S/scores; bad=0
mapfile -t types < <(python3 $L/bin/packed_types.py $Q); [ ${#types[@]} -gt 100 ] || exit 1
for n in "$@"; do
  [ -s $S/scores/$n.json ] && [ -s $S/scores/$n.talk.json ] && continue
  if [ $n = whole ]; then f=$Q; else f=$T/$n.gguf
    [ -s $S/out/$n/down.f32 ] || python3 $S/bin/dropped.py $Q $S/out/$n || { bad=1; continue; }
    python3 $L/bin/patched.py $Q $S/out/$n $T/$n.f16.gguf && $L/llama-build/bin/llama-quantize --allow-requantize "${types[@]}" $T/$n.f16.gguf $f Q4_K_M > $T/pack.log 2>&1 && python3 $L/bin/same.py $Q $f > /dev/null || { echo "$n: PACKING FAILED"; bad=1; rm -f $T/$n.*gguf; continue; }
    rm -f $T/$n.f16.gguf
  fi
  $X/build/bin/llama-server -m $f -t 6 -c 4096 --port $P --jinja > $T/server.log 2>&1 & s=$!
  python3 -I $L/bin/ask3.py $P $n $L/arc $L/sets $S/scores/$n.json && python3 -I $S/bin/talk.py $P $S/scores/$n.talk.json || bad=1
  kill $s; wait $s 2>/dev/null; [ $n = whole ] || rm -f $f
done; exit $bad
