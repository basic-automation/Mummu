#!/bin/bash
# reference-both.sh : one queue job after the other
G=/home/physics515/Projects/mummu-scratch-keep/gate S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select
for w in first again; do $G/mummu-build bash $S/bin/reference.sh $w > $S/log/reference-$w.log 2>&1 || { echo "FAILED: $w"; tail -5 $S/log/reference-$w.log; exit 1; }; grep -vE '^\[mummu|^- |^  ' $S/log/reference-$w.log | tail -12; done
