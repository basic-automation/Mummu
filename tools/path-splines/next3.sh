#!/bin/bash
# next3.sh <model name> <steps> : the user's rule at fixed x (no size stops), plain and with the always-on part kept; questions at every x;
# back-propagation after removal for some x; questions again. Per-layer and random only as reference points.
K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python; g=$WORK/$1.gguf w=$WORK/$1; J="$P $K/moe.py judge $g $w $K/questions2.pt"
X="cx1 cx2 cx5 cx10 cu20 cu30 cu40 cu50"; XP="cpx1 cpx2 cpx5 cpx10 cpx20 cpx30 cpx50"; R="layer-g20 layer-g35 random-g20 random-g35"
$P $K/moe.py free $g $w c && $J $X $R && $P $K/moe.py free $g $w cp && $J $XP && $P $K/ft.py $g $w $2 cx5 cx10 cu20 cpx10 cpx20 random-g20 && $J $X $XP $R
