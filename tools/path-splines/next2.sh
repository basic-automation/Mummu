#!/bin/bash
# next2.sh <model name> <steps> : random control, back-propagation after removal at equal sizes, questions; then my version, the user's rule without size stops, the rest of the questions
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python; g=$WORK/$1.gguf w=$WORK/$1; J="$P $K/moe.py judge $g $w $K/questions2.pt"
$P $K/ft.py $g $w $2 layer-g20 c-g20 random-g20 && $J && $P $K/ft.py $g $w $2 layer-g35 c-g35 random-g35 && $J && $P $K/moe.py rule $g $w b && $P $K/moe.py free $g $w && $J
