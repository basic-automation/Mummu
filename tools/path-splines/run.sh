#!/bin/bash
# run.sh <model name> <stage>... : stages of moe.py on the Mac, in $WORK
n=$1; shift; K=$WORK/kit; export GGUF_PY=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P=$MAC/tools/py/bin/python; g=$WORK/$n.gguf; w=$WORK/$n
for s in "$@"; do echo "== $s $(date +%T)"
  case $s in
    check) $P $K/moe.py check $g $w $WORK/$n.reference.json ;;
    patterns) $P $K/moe.py patterns $g $w $K/broad.gemma.npy ;;
    layer|random) $P $K/moe.py $s $g $w ;;
    c|b) $P $K/moe.py rule $g $w $s ;;
    judge) $P $K/moe.py judge $g $w $K/questions2.pt ;;
  esac || exit 1
done
