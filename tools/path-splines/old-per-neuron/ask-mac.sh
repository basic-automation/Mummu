#!/bin/bash
# ask-mac.sh <name> [pack] : runs on the Mac in its lane's folder; packs levels/<name> if asked, then the questions of score.sh, processor only
cd "$WORK" || exit 1; n=$1 q=$HOME/.cache/mummu/models/qwen2.5-1.5b-instruct-q4km/qwen2.5-1.5b-instruct-q4_k_m.gguf; f=$q d=levels/$1; mkdir -p scores; P=18581; s=
trap '[ -z "$s" ] || kill $s 2>/dev/null; [ -z "$2" ] || rm -f $d/down.f32 $n.f16.gguf $n.gguf' EXIT; trap 'exit 143' TERM
if [ -n "$2" ]; then f=$n.gguf; export PYTHONPATH=$MAC/llama.cpp/gguf-py PYTHONDONTWRITEBYTECODE=1; py=$MAC/tools/py/bin/python; types=()
  while read -r t; do types+=("$t"); done < <($py kit/bin/packed_types.py $q); [ ${#types[@]} -gt 100 ] || exit 1
  if [ -s $d/curves.npz ]; then $py kit/bin/standin.py $q $d $d.made && mv $d.made/down.f32 $d/ && rm -r $d.made || exit 1; elif [ ! -s $d/down.f32 ]; then $py kit/bin/dropped.py $q $d || exit 1; fi
  $py kit/bin/patched.py $q $d $n.f16.gguf && llama-quantize --allow-requantize "${types[@]}" $n.f16.gguf $f Q4_K_M > pack-$n.log 2>&1 && $py kit/bin/same.py $q $f || { echo "$n: PACKING FAILED"; tail -5 pack-$n.log; exit 1; }
  rm -f $n.f16.gguf $d/down.f32; shasum -a 256 $f; fi
llama-server -m "$f" -ngl 0 -t 4 -c 4096 --port $P --jinja > server-$n.log 2>&1 & s=$!
/usr/bin/python3 -I kit/bin/ask3.py $P $n kit/arc kit/sets scores/$n.json && /usr/bin/python3 -I kit/bin/talk.py $P scores/$n.talk.json
