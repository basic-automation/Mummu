"""ft.py <converted gguf> <work folder> <steps> <selection>... : after a removal, back-propagation. The neurons that stay keep
learning (gate, up and output weights) against the converted model as it was before anything went: its answers (KL) and its
state after every layer, as in the conversion's own training. What went stays gone; the router and everything outside the
feed-forward parts stay as they are. Every selection starts from plain removal: moving a neuron's output to neurons of other layers broke the model (diag.py).
Every selection gets the same steps on the same text. Written: <selection>.ft, judged by moe.py judge."""
import math, os, sys, time, pathlib
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import moe
from moe import Mix, say, SEQ
BATCH, RATE = 2, 3e-5

def passages(path, seed, count):
    ids = torch.from_numpy(np.load(path)).long(); runs = ids[: len(ids) // (SEQ - 1) * (SEQ - 1)].view(-1, SEQ - 1); cut = len(runs) * 9 // 10
    pick = torch.randperm(cut, generator=torch.Generator().manual_seed(seed))[:count]; later = runs[cut:][:8]
    return torch.cat((torch.full((count, 1), 2), runs[pick]), 1), torch.cat((torch.full((len(later), 1), 2), later), 1)

def start(m, work, name):
    """The selection's alive neurons and the weights it starts from: [layers] lists of gate, up and output rows."""
    s = torch.load(work / f"{name}.sel"); down = m.down
    if os.environ.get("START") == "heights" and len(s["gone"]) and (s["shares"] != 0).any():
        long = torch.load(work / "p.pt")["long"]; moved = moe.scales(m, work)[1]; layer = torch.arange(m.layers * m.inter) // m.inter; d = torch.cat(m.down); add = torch.zeros_like(d)
        for g, near, w in zip(s["gone"].split(2048), s["near"].split(2048), s["shares"].split(2048)):
            real = w * long[g][:, None] / long[near]; add.index_put_((near.flatten(),), (real[..., None] * d[g][:, None] * moved[layer[g][:, None], layer[near]]).flatten(0, 1), accumulate=True)
        down = list((d + add).view(m.layers, m.inter, -1))
    return s["alive"], down

def run(m, name, work, steps, text, qa):
    began = time.time(); alive, down = start(m, work, name); keep = [torch.nonzero(a)[:, 0] for a in alive]
    g = [torch.nn.Parameter(m.gate[l][k].clone()) for l, k in enumerate(keep)]; u = [torch.nn.Parameter(m.up[l][k].clone()) for l, k in enumerate(keep)]
    d = [torch.nn.Parameter(down[l][k].clone()) for l, k in enumerate(keep)]; params = g + u + d
    def student(): m.alive = keep; m.cut = [(g[l], u[l], d[l], m.of[k]) for l, k in enumerate(keep)]
    def teacher(): m.alive = None; m.cut = None
    def apart(ids, grad):
        teacher(); kept = []
        with torch.no_grad(): m.body(ids, each=lambda l, x: kept.append(x))
        student(); shape = 0.0; x = F.embedding(ids, m.w["token_embd.weight"]) * math.sqrt(m.width)
        for l in range(m.layers):
            x = m.layer(l, x); a, b = x[:, 1:], kept[l][:, 1:]; shape = shape + ((a - b).pow(2).sum(-1) / b.pow(2).sum(-1)).mean() / m.layers
        def answers(xs, ys):
            head = lambda v: F.linear(m.norm("output_norm.weight", v), m.w["token_embd.weight"]).float().log_softmax(-1); want = head(ys).detach(); got = head(xs)
            return (want.exp() * (want - got)).sum(), (want.argmax(-1) == got.argmax(-1)).sum()
        kl = agree = 0.0
        for i in range(1, SEQ - 1, 64):
            part = (x[:, i:i + 64], kept[-1][:, i:i + 64]); r = checkpoint(answers, *part, use_reentrant=False) if grad else answers(*part); kl, agree = kl + r[0], agree + r[1]
        n = ids.shape[0] * (SEQ - 1); return kl / n, shape, agree / n
    def look():
        with torch.no_grad(): r = [apart(qa[1][i:i + 1], False) for i in range(4)] + [apart(text[1][i:i + 1], False) for i in range(4)]
        return f"held-out KL {np.mean([float(v[0]) for v in r]):.4f}, same top token {100 * np.mean([float(v[2]) for v in r]):.1f}%"
    say(f"{name}: {int(sum(len(k) for k in keep))} neurons stay; before training: {look()}; {time.time() - began:.0f}s")
    train = torch.stack([text[0], qa[0]], 1).flatten(0, 1); opt = torch.optim.Adam(params, lr=RATE, betas=(0.9, 0.99))
    for step in range(steps):
        f = min(1, (step + 1) / 20) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for p_ in opt.param_groups: p_["lr"] = RATE * f
        at = torch.arange(step * BATCH, (step + 1) * BATCH) % len(train)
        with torch.enable_grad(): kl, shape, _ = apart(train[at], True); (kl + shape).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0 or step == 0: say(f"{name} step {step + 1}/{steps}: KL {float(kl):.4f}, layers' state {float(shape):.4f}, {(time.time() - began) / (step + 1):.1f}s a step")
    say(f"{name}: after {steps} steps: {look()}; {time.time() - began:.0f}s")
    if os.environ.get("ASK"):   # the questions now, with the trained weights; only the answers are kept (big models' weights fill the disk)
        qs = torch.load(os.environ["ASK"]); got = {}; student(); began2 = time.time()
        for kind, rows in qs.items(): got[kind] = [int(m.last(torch.tensor([ids]))[letters].argmax()) for ids, letters, _ in rows]
        (work / "answers").mkdir(exist_ok=True); (work / "answers" / f"{name}-trained.json").write_text(__import__("json").dumps(got)); teacher()
        say(f"{name}-trained", {k: sum(a == r[2] for a, r in zip(got[k], rows)) for k, rows in qs.items()}, f"{time.time() - began2:.0f}s")
        if not os.environ.get("KEEP"): return
    put = lambda full, rows: list(torch.stack([f.clone().index_copy_(0, k, r.detach()) for f, k, r in zip(full, keep, rows)]))
    torch.save(dict(down=torch.stack(put(down, d)).half(), gate=torch.stack(put(m.gate, g)).half(), up=torch.stack(put(m.up, u)).half(), steps=steps), work / f"{name}.ft"); teacher()

if __name__ == "__main__":
    torch.set_num_threads(8); torch.manual_seed(1); gguf, work, steps = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]); m = Mix(gguf)
    for v in list(m.w.values()) + m.gate + m.up + m.down: v.requires_grad_(False)
    text, qa = passages(moe.HERE / "broad.gemma.npy", 21, 400), passages(moe.HERE / "qa.gemma.npy", 22, 400)
    with torch.no_grad():
        for name in sys.argv[4:]:
            if (work / f"{name}.ft").exists(): say(name, "is trained"); continue
            if not (work / f"{name}.sel").exists(): say(name, "is not there"); continue
            run(m, name, work, steps, text, qa)
