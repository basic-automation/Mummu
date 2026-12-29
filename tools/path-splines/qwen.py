"""Qwen2 in PyTorch, its weights out of the GGUF file Mummu runs, with FFNs that may have fewer neurons."""
import math, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append("/home/physics515/Projects/ext/llama.cpp/gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize

class Qwen(torch.nn.Module):
    """`stay`: for each layer the neurons that stay, or none for all."""
    def __init__(self, path, dtype=torch.float32, device="cpu", share=None):
        super().__init__()
        if share is None:
            r = GGUFReader(path); f = lambda k: r.fields["qwen2." + k].contents()
            self.layers, self.heads, self.kv = f("block_count"), f("attention.head_count"), f("attention.head_count_kv")
            self.eps, self.theta, self.width = f("attention.layer_norm_rms_epsilon"), f("rope.freq_base"), f("embedding_length")
            self.w = {t.name: torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)).to(device, dtype) for t in r.tensors}
        else:
            for k in ("layers", "heads", "kv", "eps", "theta", "width"): setattr(self, k, getattr(share, k))
            self.w = dict(share.w)   # the same tensors; what a fit changes is put in its own place
    def norm(self, name, x):
        return (F.rms_norm(x.float(), (x.shape[-1],), self.w[name].float(), self.eps)).to(x.dtype)
    def ffn(self, l, x):
        b = f"blk.{l}.ffn_"
        return F.linear(F.silu(F.linear(x, self.w[b + "gate.weight"])) * F.linear(x, self.w[b + "up.weight"]), self.w[b + "down.weight"])
    def attention(self, l, x, cos, sin):
        b, (n, t, _), h = f"blk.{l}.attn_", x.shape, self.width // self.heads
        def part(k, heads):
            return F.linear(x, self.w[f"{b}{k}.weight"], self.w[f"{b}{k}.bias"]).view(n, t, heads, h).transpose(1, 2)
        def turn(v):
            a, c = v[..., : h // 2], v[..., h // 2:]
            return v * cos + torch.cat((-c, a), -1) * sin
        q, k, v = turn(part("q", self.heads)), turn(part("k", self.kv)), part("v", self.kv)
        k, v = (y.repeat_interleave(self.heads // self.kv, 1) for y in (k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.linear(y.transpose(1, 2).reshape(n, t, -1), self.w[b + "output.weight"])
    def body(self, ids, each=None):
        """What comes out of the last layer; `each(layer, x)` is told what goes on after every layer."""
        x = F.embedding(ids, self.w["token_embd.weight"]); h = self.width // self.heads
        at = torch.outer(torch.arange(ids.shape[1], device=ids.device).float(), 1.0 / self.theta ** (torch.arange(0, h, 2, device=ids.device).float() / h))
        at = torch.cat((at, at), -1); cos, sin = at.cos().to(x.dtype), at.sin().to(x.dtype)
        for l in range(self.layers):
            x = self.layer(l, x, cos, sin)
            if each is not None: each(l, x)
        return x
    def forward(self, ids, each=None, last=False):
        """Logits."""
        x = self.norm("output_norm.weight", self.body(ids, each))
        return F.linear(x[:, -1:] if last else x, self.w.get("output.weight", self.w["token_embd.weight"]))
    def layer(self, l, x, cos, sin):
        x = x + self.attention(l, self.norm(f"blk.{l}.attn_norm.weight", x), cos, sin)
        return x + self.ffn(l, self.norm(f"blk.{l}.ffn_norm.weight", x))

def ids_of(text):
    """The text's tokens, as llama.cpp split it (tokens.py)."""
    return torch.from_numpy(np.load(text + ".ids.npy")).long()
