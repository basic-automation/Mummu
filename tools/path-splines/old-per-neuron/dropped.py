"""dropped.py <gguf> <folder with stay> : <folder>/down.f32, the original output weights with nothing from those that went"""
import pathlib, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
q, out = sys.argv[1], pathlib.Path(sys.argv[2]); r = GGUFReader(q); f = lambda k: int(r.fields["qwen2." + k].contents()); layers, n, width = f("block_count"), f("feed_forward_length"), f("embedding_length")
t = {x.name: x for x in r.tensors}; lines = (out / "stay").read_text().split("\n"); assert len(lines) == layers
d = np.memmap(out / "down.f32", "<f4", "w+", shape=(layers, n, width)); gone = 0
for l, line in enumerate(lines):
    x = t[f"blk.{l}.ffn_down.weight"]; w = np.array(dequantize(x.data, x.tensor_type), np.float32).T; go = np.ones(n, bool); go[[int(v) for v in line.split()]] = False; w[go] = 0; d[l] = w; gone += go.sum()
d.flush(); print(f"{out.name}: {100 * gone / layers / n:.2f}% give nothing")
