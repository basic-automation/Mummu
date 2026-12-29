#!/bin/bash
# host.sh : patterns and search by Mummu alone, on the processor
export CUDA_VISIBLE_DEVICES=
S=/home/physics515/Projects/mummu-scratch-keep/scratch/spline-select; export MUMMU_CACHE_DIR=$S/cache; mkdir -p $S/cache; cd $S || exit 1
exec /home/physics515/Projects/cargo-target-spline-select/release/examples/expert-pick /home/physics515/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf $S/broad.i32 $S/out/mummu-95 --hold 95
