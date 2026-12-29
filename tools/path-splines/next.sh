#!/bin/bash
# next.sh <model name> : angles on the user's rule's selections, the questions, then my version, the rule without size stops, the rest of the questions
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python; g=$WORK/$1.gguf w=$WORK/$1; J="$P $K/moe.py judge $g $w $K/questions2.pt"
$P $K/angle.py $g $w cx5 c-g20 cx10 c-g35 c-99 layer-g20 layer-g35 && $P $K/moe.py random $g $w && $J && $P $K/moe.py rule $g $w b && $P $K/moe.py free $g $w && $J
