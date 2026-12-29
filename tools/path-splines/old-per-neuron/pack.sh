#!/bin/bash
# pack.sh <name> <folder with stay or down.f32> : tmp/<name>.gguf, the original with that folder's output weights, types as before; on the processor
export CUDA_VISIBLE_DEVICES=
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select L=/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy X=/home/physics515/Projects/ext/llama.cpp
export PYTHONPATH=$X/gguf-py PYTHONDONTWRITEBYTECODE=1; Q=/home/physics515/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf; T=$S/tmp; n=$1; mkdir -p $T
mapfile -t types < <(python3 $L/bin/packed_types.py $Q); [ ${#types[@]} -gt 100 ] || exit 1
[ -s $2/down.f32 ] || python3 $S/bin/dropped.py $Q $2 || exit 1
python3 $L/bin/patched.py $Q $2 $T/$n.f16.gguf && $L/llama-build/bin/llama-quantize --allow-requantize "${types[@]}" $T/$n.f16.gguf $T/$n.gguf Q4_K_M > $T/pack-$n.log 2>&1 && python3 $L/bin/same.py $Q $T/$n.gguf; r=$?
rm -f $T/$n.f16.gguf; [ $r = 0 ] || rm -f $T/$n.gguf; exit $r
