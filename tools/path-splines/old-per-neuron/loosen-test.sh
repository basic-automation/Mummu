#!/bin/bash
# old-build-ok: the only program is the Python interpreter, which is no build of Mummu
export CUDA_VISIBLE_DEVICES=
cd /home/physics515/Projects/mummu-scratch-keep/scratch/spline-select/bin && OMP_NUM_THREADS=2 /home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy/torch/env/bin/python loosen_test.py
