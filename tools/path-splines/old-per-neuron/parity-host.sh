#!/bin/bash
# parity-host.sh : the search in Rust on the very patterns span.py was given, all on the processor
export CUDA_VISIBLE_DEVICES=
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; export MUMMU_CACHE_DIR=$S/cache; cd $S || exit 1
exec /home/physics515/Projects/cargo-target-spline-select/release/examples/expert-pick --patterns $S/ref/broad-95 $S/out/rust-95 --hold 95
