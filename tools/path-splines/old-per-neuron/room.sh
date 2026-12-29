#!/bin/bash
# room.sh <MiB> : waits up to 8 minutes until that much of the card is free; 75 if it never is, so that the job goes back to the queue
for _ in $(seq 48); do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$f" -ge "$1" ] && exit 0; sleep 10; done; echo "only $f MiB of the card free, $1 needed"; exit 75
