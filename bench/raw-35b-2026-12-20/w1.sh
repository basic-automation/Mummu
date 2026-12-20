set -x
cd /tmp/claude-1000/s/517771085589/scratchpad/b35; M=/home/physics515/Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
H=/mnt/deepmem/Development/mummu-wt-ws-sync5
B=$HOME/Projects/ext
busy(){ python3 $H/bench/busy.py 0-7 2>/dev/null || true; }
vram(){ ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done ) > $1 & echo $!; }
for r in 1 2 3; do
  busy > busy_m_cpu_$r.txt
  timeout 900 python3 $H/bench/timev.py m_cpu_$r.time taskset -c 0-7 /home/physics515/Projects/cargo-target-ws-sync5/release/examples/q4exp-bench $M cpu 32 > m_cpu_$r.out 2> m_cpu_$r.err
  v=$(vram l_cuda_$r.vram)
  timeout 900 python3 $H/bench/timev.py l_cuda_$r.time $B/llama.cpp-cuda/build/bin/llama-bench -m $M -ngl 99 -ncmoe 32 -p 128,512,4096 -n 128 -r 1 -o json > l_cuda_$r.out 2> l_cuda_$r.err; kill $v
  busy > busy_l_cpu_$r.txt
  timeout 900 python3 $H/bench/timev.py l_cpu_$r.time taskset -c 0-7 $B/llama.cpp/build/bin/llama-bench -m $M -ngl 0 -t 8 -p 128,512,4096 -n 128 -r 1 -o json > l_cpu_$r.out 2> l_cpu_$r.err
  [ $r = 1 ] && { v=$(vram m_gpu.vram); timeout 600 python3 $H/bench/timev.py m_gpu.time /home/physics515/Projects/cargo-target-ws-sync5/release/examples/q4exp-bench $M gpu 32 > m_gpu.out 2> m_gpu.err; kill $v; }
done
