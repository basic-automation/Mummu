#!/usr/bin/env bash
# One isolated CPU rep (called by compete.sh while it holds the exclusive
# cpu-bench lock): wait for cores to be idle, sample busy % before and after.
#   compete_cpu_rep.sh <tag> <rawdir> <cpus> <repo> cmd...
tag=$1 raw=$2 cpus=$3 here=$4; shift 4
b=100
for i in $(seq 1 150); do
	b=$(python3 "$here/bench/busy.py" "$cpus" 1)
	python3 -c "import sys;sys.exit(float(sys.argv[1])>15)" "$b" && break
	sleep 3
done
echo "$b" > "$raw/$tag.busy0"
cut -d' ' -f1 /proc/loadavg > "$raw/$tag.load"
"$@" > "$raw/$tag.out" 2> "$raw/$tag.err" || true
python3 "$here/bench/busy.py" "$cpus" 1 > "$raw/$tag.busy1"
