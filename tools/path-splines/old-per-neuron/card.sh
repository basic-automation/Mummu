#!/bin/bash
# card.sh <log name> <script> [args] : a card job through the queue, handed in again while the card is too full for it
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; l=$S/log/$1.log; shift
for i in $(seq 12); do /home/physics515/Projects/mummu-scratch-keep/gate/mummu-build bash "$@" > $l 2>&1; r=$?
  { [ $r = 75 ] || { [ $r != 0 ] && grep -q "out of memory" $l; }; } || break; echo "$(date +%H:%M) no room on the card, again (try $i)"; sleep 60; done
grep -vE '^\[mummu-gate|^- |^  ' $l | tail -45; echo "rc=$r"; exit $r
