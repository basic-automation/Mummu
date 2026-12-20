set -x
cd /tmp/claude-1000/s/517771085589/scratchpad/b35; M=/home/physics515/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
B=$HOME/Projects/ext/llama.cpp-cuda/build/bin
for r in 1 2 3; do
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > l5_$r.vram & v=$!
  timeout 400 python3 /mnt/deepmem/Development/mummu-wt-ws-sync5/bench/timev.py l5_$r.time $B/llama-bench -m $M -ngl 99 -ncmoe 24 -lm none -t 8 -p 128,512,4096 -n 128 -r 1 -o json > l5_$r.out 2> l5_$r.err; kill $v
done
