#!/bin/bash
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; until [ -s $S/ref/broad-95/shares.f32 ]; do sleep 5; done; sleep 10; bad=0
for f in a b; do /home/physics515/Projects/mummu-scratch-keep/gate/mummu-build bash $S/bin/loosen.sh $f > $S/log/loosen-$f.log 2>&1 || bad=1; grep -vE '^\[mummu-gate|^- |^  ' $S/log/loosen-$f.log | tail -25; done; exit $bad
