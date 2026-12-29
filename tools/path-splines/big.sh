#!/bin/bash
# big.sh <model name> <steps> : the whole test on a bigger converted model, in stages, each going on from what is there:
# check, patterns, whole model's answers; per-layer at ~20% (reference); the user's rule at x = 5, 10, 20% with the always-on expert kept
# (the user, 2026-12-27: always-on neurons live in one expert); random at ~20%; answers for all; back-propagation (answers asked in the same process, weights not kept).
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 HOLDS=g20 XS=0.05,0.1,0.2; P=$MAC/tools/py/bin/python; g=$WORK/$1.gguf w=$WORK/$1; Q=$K/questions2.pt; J="$P $K/moe.py judge $g $w $Q"
set -e; echo "== check $(date +%T)"; $P $K/moe.py check $g $w $WORK/$1.reference.json; echo "== patterns $(date +%T)"; $P $K/moe.py patterns $g $w $K/broad.gemma.npy
[ -s $w/answers/whole.json ] || $J whole; echo "== per-layer $(date +%T)"; ls $w/layer-g20.sel >/dev/null 2>&1 || $P $K/moe.py layer $g $w
echo "== rule $(date +%T)"; ls $w/cpx20.sel >/dev/null 2>&1 || $P $K/moe.py free $g $w cp; $P $K/moe.py random $g $w
$J cpx5 cpx10 cpx20 layer-g20 random-g20
echo "== training $(date +%T)"; ASK=$Q $P $K/ft.py $g $w $2 cpx10 layer-g20 random-g20 cpx20 cpx5
