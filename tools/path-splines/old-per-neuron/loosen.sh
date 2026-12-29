#!/bin/bash
# loosen.sh a|b|c : the whole-model rule without layer totals, on the card (cuda), under 15 minutes
# gpu-mem: 11500
# old-build-ok: the only program is the Python interpreter, which is no build of Mummu
L=/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/physics515/Projects/ext/llama.cpp/gguf-py; cd $S || exit 1
bash $S/bin/room.sh 10500 || exit 75
exec $L/torch/env/bin/python $S/bin/loosen.py $1 $S/ref/broad-95 /home/physics515/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf $S/out 12
