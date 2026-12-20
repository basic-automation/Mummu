set -x
cd /tmp/claude-1000/s/517771085589/scratchpad/b35; M=/home/physics515/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
B=$HOME/Projects/ext/llama.cpp-cuda/build/bin
vram(){ ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > $1 & echo $!; }
for cfg in "28 auto 16" "24 auto 16" "28 none 16" "28 auto 8"; do set -- $cfg
  v=$(vram l4_$1_$2_$3.vram)
  timeout 400 python3 /mnt/deepmem/Development/mummu-wt-ws-sync5/bench/timev.py l4_$1_$2_$3.time $B/llama-bench -m $M -ngl 99 -ncmoe $1 -lm $2 -t $3 -p 512,4096 -n 64 -r 1 -o json > l4_$1_$2_$3.out 2> l4_$1_$2_$3.err; kill $v
done
