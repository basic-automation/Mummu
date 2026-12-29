#!/bin/bash
# paths.sh <model> : the user's splines (one per path, neurons its points, simplified by taking points out and turning
# the neighbours' angles), at x = 5, 10, 20%; then the questions for each.
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python; g=$WORK/$1.gguf w=$WORK/$1
set -e; $P $K/paths.py test; $P $K/paths.py $g $w 0.05,0.1,0.2; $P $K/moe.py judge $g $w $K/questions2.pt path5 path10 path20
