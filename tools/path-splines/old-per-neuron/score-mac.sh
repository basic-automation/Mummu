#!/bin/bash
# score-mac.sh <name> [folder] : the Mac packs and asks, results in scores-mac/; without a folder the unchanged model.
# The folder's stay goes there; its down.f32 too if there is one; its curves.npz only for a name that ends in -standin
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select G=/home/physics515/Projects/mummu-scratch-keep/gate; n=$1; W=work/spline-score; mkdir -p $S/scores-mac; f=
if [ -n "$2" ]; then f=pack; files=stay; [[ $n != *-standin ]] || files="stay $(cd $2; ls curves.npz 2>/dev/null || echo down.f32)"
  for x in $files; do $G/mac-run --put $2/$x $W/levels/$n/$x || exit 1; done; fi
$G/mac-run --lane spline-score - "bash kit/bin/ask-mac.sh $n $f" > $S/log/mac-$n.log 2>&1; r=$?
$G/mac-run --get $W/scores/ $S/scores-mac/; tail -3 $S/log/mac-$n.log; echo "$n rc=$r"; exit $r
