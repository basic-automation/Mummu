#!/bin/bash
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; until [ -s $S/ref/broad-95/shares.f32 ]; do sleep 5; done; sleep 10
/home/physics515/Projects/mummu-scratch-keep/gate/mummu-build bash $S/bin/parity.sh > $S/log/parity.log 2>&1; r=$?; grep -vE '^\[mummu-gate|^- |^  ' $S/log/parity.log | tail -60; echo "rc=$r"; exit $r
