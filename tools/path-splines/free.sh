#!/bin/bash
# free.sh <model name> : the user's rule without size stops, then the questions for what is new
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python
$P $K/moe.py free $WORK/$1.gguf $WORK/$1 && $P $K/moe.py judge $WORK/$1.gguf $WORK/$1 $K/questions2.pt
