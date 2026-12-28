"""loosen.py <a|b|c> <patterns folder> <gguf> <out folder> [minutes] : span.py's curves, with no layer totals.
A removal is kept only when the new curve is within x of the original, on the held-out text, and so is every curve that ran
through the one that went, refitted. x loosens step by step; what is gone at each x is kept as a level.
a: the difference as a part of the neuron's own pattern. b: in output strength (pattern times length of the output weights,
squared), as a part of what an average neuron of the whole model gives.
c: the new curve against the ORIGINAL CURVE (fitted while every neuron was there), as a part of that original curve; a neuron
without a curve of its own has nothing to hold to and stays."""
import pathlib, sys, time
sys.dont_write_bytecode = True; sys.path.insert(0, "/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy/torch/code")
import numpy as np, torch, span

def loosen(p, stays0, never, worth, steps, level, k=16, m=64, until=1e18, most_gone=0.36, itself=False, sizes=(), say=print):
    n, dev = len(p.fit), p.fit.device; every = torch.arange(n, device=dev); alive = torch.ones(n, dtype=torch.bool, device=dev); lost = torch.zeros(n, device=dev)
    near, shares = torch.zeros(n, m, dtype=torch.long, device=dev), torch.zeros(n, m, device=dev); drew = -n; fits = torch.zeros(n, device=dev); sizes = [round(s * n) for s in sizes]
    if itself:   # the original curves, to compare with
        may = every[~stays0]; near0, w0 = torch.zeros_like(near), torch.zeros_like(shares); near0[may] = p.near(may, every[~never], m); near[may] = near0[may]; drew = 0
        w, h = p.fitted(may, near0[may], alive & ~never, k); w0[may] = w; stays0 = stays0.clone(); stays0[may[h <= 0]] = True; say(f"{int((h <= 0).sum())} have no curve and stay; the middle original curve holds {100 * float(h.median()):.1f}% of its neuron")
    def off(these, near, w, h):
        if not itself: return (1 - h.clamp_min(0)) * worth[these]
        d = []
        for t, a, s in zip(these.split(384), near.split(384), w.split(384)):
            o = torch.bmm(w0[t][:, None], p.held[near0[t]].float())[:, 0]; d.append((torch.bmm(s[:, None], p.held[a].float())[:, 0] - o).pow(2).sum(1) / o.pow(2).sum(1).clamp_min(1e-12))
        return torch.cat(d) if d else torch.zeros(0, device=dev)
    for x in steps:
        stays = stays0.clone(); whole = False   # one brought back at a tighter x may be tried again
        while time.time() < until:
            may = every[alive & ~stays]; gone = int((~alive).sum())
            if gone - drew > 0.1 * n: near[may] = p.near(may, every[alive & ~never], m); drew = gone
            w, h = p.fitted(may, near[may], alive & ~never, k); w = torch.where((h > 0)[:, None], w, torch.zeros_like(w)); cost = off(may, near[may], w, h)
            fit = cost <= x; cand, w, cost, h = may[fit], w[fit], cost[fit], h[fit]; order = (cost + 1e-3 * (1 - h)).argsort() if itself else cost.argsort(); cand, w, cost, h = cand[order], w[order], cost[order], h[order]
            top = 4 * max(64, n // 40); cand, w, cost, h = cand[:top], w[:top], cost[:top], h[:top]; most = max(64, n // 40)
            if sizes: most = min(most, sizes[0] - int((~alive).sum()))
            c, uses = cand.cpu().numpy(), [r[v] for r, v in zip(near[cand].cpu().numpy(), (w != 0).cpu().numpy())]; go, lean, some = np.zeros(n, bool), np.zeros(n, bool), []
            for i, b in enumerate(c):
                if len(some) >= most: break
                if lean[b] or go[uses[i]].any(): continue
                go[b] = True; lean[uses[i]] = True; some.append(i)
            if not some: whole = True; break
            some = torch.tensor(some, device=dev); leave = cand[some]; shares[leave] = w[some]; lost[leave] = cost[some]; fits[leave] = h[some].clamp_min(0); before = alive.clone(); alive[leave] = False
            while True:   # ends: every round but the last brings one back at least
                old = every[~before]; old = old[((shares[old] != 0) & ~alive[near[old]]).any(1)] if len(old) else old
                if not len(old): break
                fresh = p.near(old, every[alive & ~never], m); w2, h2 = p.fitted(old, fresh, alive & ~never, k); w2 = torch.where((h2 > 0)[:, None], w2, torch.zeros_like(w2)); c2 = off(old, fresh, w2, h2); ok = c2 <= x
                back = old[~ok]; use = near[back][(shares[back] != 0) & ~alive[near[back]]].unique()
                if not len(use): near[old], shares[old], lost[old] = fresh, w2, c2; fits[old] = h2.clamp_min(0); break
                alive[use] = True; stays[use] = True; shares[use] = 0; lost[use] = 0
            went = int((before & ~alive).sum())
            if sizes and int((~alive).sum()) == sizes[0]: level(x, False, alive, near, shares, lost, fits, f"-at-{100 * sizes.pop(0) / n:.0f}"); continue
            if float((~alive).float().mean()) > most_gone: break
            if went < (1 if sizes and sizes[0] - int((~alive).sum()) < n // 200 else 0.002 * int(alive.sum())): whole = True; break
        old = every[~alive]; assert not (len(old) and ((shares[old] != 0) & ~alive[near[old]]).any()), "a curve runs through one that went"
        assert not len(old) or float(lost[old].max()) <= x * 1.0001, "one is further off than x"
        level(x, whole, alive, near, shares, lost, fits, "")
        if not whole or float((~alive).float().mean()) > most_gone: return

def main():
    form, src, q, out = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4]); minutes = float(sys.argv[5]) if len(sys.argv) > 5 else 12; began = time.time()
    from gguf import GGUFReader
    from gguf.quants import dequantize
    n, t, u = (int(v) for v in (src / "shape").read_text().split()[:3]); get = lambda name, kind: torch.from_numpy(np.fromfile(src / name, kind)).cuda()
    p = span.Patterns.__new__(span.Patterns); p.root = t ** 0.5; p.long = get("long.f32", "<f4"); p.fit = get("fit.f16", "<f2").view(n, t); p.held = get("held.f16", "<f2").view(n, u); layer = get("layer.i64", "<i8"); layers = int(layer.max()) + 1
    r = {x.name: x for x in GGUFReader(q).tensors}; size = torch.cat([torch.from_numpy(np.array(dequantize(r[f"blk.{l}.ffn_down.weight"].data, r[f"blk.{l}.ffn_down.weight"].tensor_type), np.float32)).cuda().norm(dim=0) for l in range(layers)]); assert len(size) == n
    strength = (p.long * size) ** 2; worth = torch.ones(n, device="cuda") if form == "a" else strength / strength.mean()
    steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if form == "c" else [0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95] if form == "a" else [0.001 * 1.35 ** i for i in range(40)]
    out.mkdir(parents=True, exist_ok=True); part = strength / torch.zeros(layers, device="cuda").index_add_(0, layer, strength)[layer]
    def level(x, whole, alive, near, shares, lost, fits, tag):
        gone = torch.nonzero(~alive)[:, 0]; name = f"{form}-{100 * x:.3g}{tag}"; d = out / name; d.mkdir(exist_ok=True); s = shares[gone]; live = alive.view(layers, -1)
        (d / "stay").write_text("\n".join(" ".join(map(str, torch.nonzero(v)[:, 0].tolist())) for v in live)); np.savez(d / "curves.npz", gone=gone.cpu().numpy(), near=near[gone].cpu().numpy(), shares=s.cpu().numpy(), long=p.long.cpu().numpy())
        given = torch.zeros(layers, device="cuda").index_add_(0, layer[gone], part[gone])
        print(f"{name}: {100 * len(gone) / n:.2f}% gone{'' if whole else ' (on the way, or stopped by size or time: more could go)'}, {int((s == 0).all(1).sum())} of {len(gone)} by no curve; the middle curve holds {100 * float(fits[gone].median()) if len(gone) else 0:.1f}% of its neuron; layers' strength gone {100 * float(given.mean()):.1f}% on average, {100 * float(given.max()):.1f}% at most; by layer {' '.join(f'{100 * float((~v).float().mean()):.0f}' for v in live)}; {time.time() - began:.0f}s", flush=True)
    with torch.no_grad(): loosen(p, get("stays.u8", "u1").bool(), get("never.u8", "u1").bool(), worth, steps, level, until=began + 60 * minutes, itself=form == "c", sizes=(0.2007, 0.3409))

if __name__ == "__main__": main()
