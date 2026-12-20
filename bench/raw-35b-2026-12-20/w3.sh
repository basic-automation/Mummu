set -x
cd /tmp/claude-1000/s/517771085589/scratchpad/b35; M=/home/physics515/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
B=$HOME/Projects/ext/llama.cpp-cuda/build/bin
vram(){ ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > $1 & echo $!; }
for cfg in "28 1" "24 1" "28 0"; do set -- $cfg
  v=$(vram l3_$1_$2.vram)
  timeout 600 python3 /mnt/deepmem/Development/mummu-wt-ws-sync5/bench/timev.py l3_$1_$2.time $B/llama-bench -m $M -ngl 99 -ncmoe $1 -mmp $2 -t 16 -p 128,512,4096 -n 128 -r 2 -o json > l3_$1_$2.out 2> l3_$1_$2.err; kill $v
done
for r in 2 3; do v=$(vram m_gpu_$r.vram); timeout 600 python3 /mnt/deepmem/Development/mummu-wt-ws-sync5/bench/timev.py m_gpu_$r.time /home/physics515/Projects/cargo-target-ws-sync5/release/examples/q4exp-bench $M gpu 32 > m_gpu_$r.out 2> m_gpu_$r.err; kill $v; done
