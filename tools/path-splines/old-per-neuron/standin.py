"""standin.py <gguf> <level folder> <out folder>: output weights with what the curves stand in for added to the neurons on them"""
import pathlib, shutil, sys
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
q, a, out = sys.argv[1], *map(pathlib.Path, sys.argv[2:]); r = {x.name: x for x in GGUFReader(q).tensors}; layers = len((a / "stay").read_text().split("\n")); w = np.concatenate([np.array(dequantize(r[f"blk.{l}.ffn_down.weight"].data, r[f"blk.{l}.ffn_down.weight"].tensor_type), np.float32).T for l in range(layers)])
z = np.load(a / "curves.npz"); gone, near, s, long = (z[k] for k in ("gone", "near", "shares", "long")); i, j = np.nonzero(s); add = np.zeros_like(w)
for at in range(0, len(i), 100000): g, k = gone[i[at:at + 100000]], near[i[at:at + 100000], j[at:at + 100000]]; np.add.at(add, k, (s[i[at:at + 100000], j[at:at + 100000]] * long[g] / long[k])[:, None] * w[g])
w += add; w[gone] = 0; out.mkdir(exist_ok=True); w.astype("<f4").tofile(out / "down.f32"); shutil.copy(a / "stay", out / "stay")
