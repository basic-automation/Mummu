#!/bin/bash
# reference.sh first|again : span.py's search with its input and result kept, on the card (cuda), under 15 minutes
# gpu-mem: 11500
# old-build-ok: the only program is the Python interpreter, which is no build of Mummu
L=/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1; cd $S/ref || exit 1
if [ "$1" = again ]; then exec $L/torch/env/bin/python $S/bin/reference.py $S/ref/broad-95 again; fi
exec $L/torch/env/bin/python $S/bin/reference.py $S/ref/broad-95 /home/physics515/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf $L/texts3/broad.txt.ids.npy $S/out/python-95 95 --layer
