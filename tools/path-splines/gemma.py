"""Gemma 3 in PyTorch, its weights out of the GGUF file Mummu and llama.cpp read. Used to trace and train only;
nothing here runs in Mummu."""
import math, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.append("/home/physics515/Projects/ext/llama.cpp/gguf-py")
from gguf import GGUFReader
from gguf.quants import dequantize

class Gemma(torch.nn.Module):
    def __init__(self, path, dtype=torch.float32, device="cpu"):
        super().__init__()
        r = GGUFReader(path); f = lambda k: r.fields["gemma3." + k].contents()
        self.layers, self.heads, self.kv = f("block_count"), f("attention.head_count"), f("attention.head_count_kv")
        self.eps, self.theta, self.width, self.hd = f("attention.layer_norm_rms_epsilon"), f("rope.freq_base"), f("embedding_length"), f("attention.key_length")
        self.window = f("attention.sliding_window"); self.theta_local = 10000.0
        self.w = {t.name: torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)).to(device, dtype) for t in r.tensors}
        self.inter = self.w["blk.0.ffn_gate.weight"].shape[0]
    def is_global(self, l): return (l + 1) % 6 == 0
    def norm(self, name, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.w[name].float(), self.eps).to(x.dtype)
    def fire(self, l, x):
        """The FFN's neuron activations `[.., inter]` for its normed input."""
        b = f"blk.{l}.ffn_"
        return F.gelu(F.linear(x, self.w[b + "gate.weight"]), approximate="tanh") * F.linear(x, self.w[b + "up.weight"])
    def ffn(self, l, x):
        return F.linear(self.fire(l, x), self.w[f"blk.{l}.ffn_down.weight"])
    def rope(self, t, l, device):
        base = self.theta if self.is_global(l) else self.theta_local
        at = torch.outer(torch.arange(t, device=device).float(), 1.0 / base ** (torch.arange(0, self.hd, 2, device=device).float() / self.hd))
        at = torch.cat((at, at), -1); return at.cos(), at.sin()
    def attention(self, l, x):
        b, (n, t, _) = f"blk.{l}.attn_", x.shape
        cos, sin = (v.to(x.dtype) for v in self.rope(t, l, x.device))
        def part(k, heads):
            y = F.linear(x, self.w[f"{b}{k}.weight"]).view(n, t, heads, self.hd)
            return y.transpose(1, 2)
        def turn(v):
            a, c = v[..., : self.hd // 2], v[..., self.hd // 2:]
            return v * cos + torch.cat((-c, a), -1) * sin
        q = turn(self.norm(b + "q_norm.weight", part("q", self.heads)))
        k = turn(self.norm(b + "k_norm.weight", part("k", self.kv)))
        v = part("v", self.kv)
        k, v = (y.repeat_interleave(self.heads // self.kv, 1) for y in (k, v))
        i = torch.arange(t, device=x.device); mask = i[None] <= i[:, None]
        if not self.is_global(l): mask = mask & (i[:, None] - i[None] < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / math.sqrt(self.hd))
        return F.linear(y.transpose(1, 2).reshape(n, t, -1), self.w[b + "output.weight"])
    def layer(self, l, x):
        x = x + self.norm(f"blk.{l}.post_attention_norm.weight", self.attention(l, self.norm(f"blk.{l}.attn_norm.weight", x)))
        return x + self.norm(f"blk.{l}.post_ffw_norm.weight", self.ffn(l, self.norm(f"blk.{l}.ffn_norm.weight", x)))
    def body(self, ids, each=None):
        x = F.embedding(ids, self.w["token_embd.weight"]) * math.sqrt(self.width)
        for l in range(self.layers):
            x = self.layer(l, x)
            if each is not None: each(l, x)
        return x
    def forward(self, ids, each=None):
        return F.linear(self.norm("output_norm.weight", self.body(ids, each)), self.w["token_embd.weight"])
