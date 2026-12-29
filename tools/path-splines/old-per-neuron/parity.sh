#!/bin/bash
# parity.sh : the search in Rust on the very patterns span.py was given, neighbours on the card (cuda), under 15 minutes
# gpu-mem: 9000
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; export MUMMU_CACHE_DIR=$S/cache; cd $S || exit 1
bash $S/bin/room.sh 9000 || exit 75
( while sleep 1; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; done > $S/log/parity-card-memory.txt ) & w=$!
time $S/bin/expert-pick-card --patterns $S/ref/broad-95 $S/out/rust-95 --hold 95 --card 0; r=$?; kill $w; exit $r
