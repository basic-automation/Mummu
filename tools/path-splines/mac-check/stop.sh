#!/bin/bash
# stop.sh <job> <reason> : keeps the evidence, writes the reason in the job's log for its owner, then ends the job
D=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select/mac-check; j=$1; [ -n "$2" ] && [[ $j =~ ^[0-9]{4}-[0-9]{6}-[A-Za-z0-9_-]+$ ]] || exit 2
H="ssh -o BatchMode=yes -o ConnectTimeout=10 "${MAC_SSH:?set MAC_SSH to user@host of the Mac}""; $H "cd mummu-test/jobs/$j && [ ! -e exit ] && [ -s pid ]" || { echo "$j does not run"; exit 1; }
printf '[mac-check] stopped as stuck (the user asked for this check, 2026-12-26): %s\n' "$2" | $H "cat >> mummu-test/jobs/$j/log"
$H "cat mummu-test/jobs/$j/log" > $D/$j.log; echo "$(date '+%F %T') $j: $2" >> $D/stopped.log
timeout 120 /home/physics515/Projects/mummu-scratch-keep/gate/mac-run --stop $j; sleep 75; $H "cat mummu-test/jobs/$j/exit"
