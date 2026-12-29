"""paths.py <converted gguf> <work folder> <x,x,...> | test : the user's splines (2026-12-28).
"There should be one spline per path through the code"; "Neurons would be a point on a spline"; "When you simplify a
spline you remove a point and adjust the other points angles to mimic the removed point."

Paths: from every neuron, follow the neuron it feeds most in the next layer, and the one feeding it most in the layer
before, from the first layer to the last (read from the weights: how well its output lines up with the next layer's gate and up
rows, directions only, so no neuron becomes a hub; the norms in between are left out). Each distinct chain is one spline; its
points are its neurons, one per layer, at heights = what the neuron gives (firing times the size of its output).
The spline through them, on each token, is a Catmull-Rom curve (each point's angle from its two neighbours).
Simplifying: take a point out; the two points beside it get new angles, entering and leaving apart, each a mix of 11
features of the remaining heights (so the angle can differ per input; fitted on the fitting tokens), so the curve
still passes where the removed point was. Kept only if, on the
held-out tokens, every spline through that neuron stays within x of its original over the four layers around it
(squared difference / squared size there). Taken from the smallest worst miss up; a point whose angle was changed is
not changed again, nor taken, in the same pass, nor one beside a point already taken (gaps are not refitted yet);
the always-on expert and the first and last layers stay (an end point has only one side).
First version, a measurement: the new angles are per spline, not yet written into weights."""
import os, sys, time, pathlib
sys.dont_write_bytecode = True; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import torch
say = lambda *s: print(*s, flush=True)
S = 8   # samples per layer along a curve
CHUNK = 256; TOKENS = int(os.environ.get("TOKENS", 1024))   # splines at a time; tokens to fit on and to judge on (of 9216 and 3072)

def herm(p0, p1, m0, m1, h, t):
    """Hermite curve from p0 to p1 over length h, tangents (per layer) m0 m1, at t in [0, 1]; values [..., len(t)]."""
    t = t.view(*([1] * p0.dim()), -1); t2, t3 = t * t, t * t * t; e = lambda x: x[..., None]
    return (2 * t3 - 3 * t2 + 1) * e(p0) + (t3 - 2 * t2 + t) * h * e(m0) + (-2 * t3 + 3 * t2) * e(p1) + (t3 - t2) * h * e(m1)

def feats(p):
    """What the angles are made of, per token: the heights of the points that remain around the gap, their squares and
    products (the user: "Add as many angular dimensions as you need"). [..., D]"""
    a, b, c, d = p[0], p[1], p[3], p[4]
    return torch.stack([torch.ones_like(a), a, b, c, d, b * b, c * c, b * c, a * d, a * b, c * d], -1)

def basis():
    """The four free angles, as curves over the window [k-2, k+2] (4 S samples), each for a unit tangent: entering
    k-1, leaving k-1, entering k+1, leaving k+1 (entering and leaving are apart: the spline may bend at a point)."""
    t, t2 = torch.arange(S) / S, torch.arange(2 * S) / (2 * S); o = torch.zeros(()); z1, z2 = torch.zeros(S), torch.zeros(2 * S)
    h = lambda m0, m1, w, t: herm(o, o, o + m0, o + m1, w, t)
    return torch.stack([torch.cat([h(0, 1, 1, t), z2, z1]), torch.cat([z1, h(1, 0, 2, t2), z1]), torch.cat([z1, h(0, 1, 2, t2), z1]), torch.cat([z1, z2, h(1, 0, 1, t)])])

def window(v):
    """v [..., 5] = heights at layers k-2 .. k+2 (k the point taken). The original curve over [k-2, k+2] (Catmull-Rom),
    and the new one with the free angles at zero; the free angles add basis() times what they are on each token."""
    t = torch.arange(S) / S; p = v.unbind(-1); m = lambda i: (p[i + 1] - p[i - 1]) / 2
    pm = p[0] - (p[1] - p[0]); pp = p[4] + (p[4] - p[3]); m0 = (p[1] - pm) / 2; m4 = (pp - p[3]) / 2   # ends: straight on
    orig = torch.cat([herm(p[0], p[1], m0, m(1), 1, t), herm(p[1], p[2], m(1), m(2), 1, t), herm(p[2], p[3], m(2), m(3), 1, t), herm(p[3], p[4], m(3), m4, 1, t)], -1)
    z = torch.zeros_like(p[0]); t2 = torch.arange(2 * S) / (2 * S)
    base = torch.cat([herm(p[0], p[1], m0, z, 1, t), herm(p[1], p[3], z, z, 2, t2), herm(p[3], p[4], z, m4, 1, t)], -1)
    return orig, base, feats(p)

def miss(vf, vh):
    """vf, vh [P, tokens, 5]: heights around the point on fitting and held-out tokens. Each of the four free angles is,
    per spline, a mix of the features (fitted on vf, least squares, a little ridge); the held-out miss: squared
    difference / squared size of the original over the window. The curves are basis (in t) times features (per
    token), so the sums split: Gram = (b b') x (f f')."""
    B = basis(); bb = B @ B.T; o, base, f = window(vf); r = o - base; P, T, D = f.shape
    G = torch.einsum("jk,pde->pjdke", bb, f.transpose(1, 2) @ f).reshape(P, 4 * D, 4 * D)
    R = torch.einsum("ptd,pts,js->pjd", f, r, B).reshape(P, 4 * D)
    G = G + 1e-4 * G.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)[:, None, None] * torch.eye(4 * D)
    s = torch.linalg.solve(G, R).view(P, 4, D)
    o, base, f = window(vh); new = base + torch.einsum("ptd,pjd,js->pts", f, s, B)
    return ((new - o).pow(2).flatten(1).sum(1) / o.pow(2).flatten(1).sum(1).clamp_min(1e-12)), s

def chains(nxt, prv, L, n):
    """nxt[l][i]: the neuron of layer l+1 that neuron i of layer l feeds most; prv[l][j]: the neuron of layer l feeding
    neuron j of layer l+1 most. Each neuron's chain, distinct."""
    nxt = [x.tolist() for x in nxt]; prv = [x.tolist() for x in prv]; got = set()
    for l in range(L):
        for i in range(n):
            c = [0] * L; c[l] = i
            for k in range(l, L - 1): c[k + 1] = nxt[k][c[k]]
            for k in range(l, 0, -1): c[k - 1] = prv[k - 1][c[k]]
            got.add(tuple(c))
    return torch.tensor(sorted(got))

def simplify(paths, vf, vh, xs, stays, level):
    """paths [P, L] (neuron numbers within each layer), vf / vh [L, n, tokens]: heights. Greedy at each x (looser x goes
    on from the stricter one's result)."""
    P, L = paths.shape; n = vf.shape[1]; gone = torch.zeros(L, n, dtype=torch.bool); began = time.time()
    on = [[[] for _ in range(n)] for _ in range(L)]
    for q in range(P):
        for l in range(L): on[l][int(paths[q, l])].append(q)
    pad = lambda q: torch.cat([q[:, :1].expand(-1, 2), q, q[:, -1:].expand(-1, 2)], 1)   # ends: the curve stays put
    pp = pad(paths)
    for x in xs:
        locked = gone.clone(); worst = torch.full((L, n), float("inf"))
        for l in range(L):   # beside a point already taken: not this time (its curve has a gap this version does not refit)
            g = gone[l, paths[:, l]]
            if l > 0: locked[l - 1, paths[g, l - 1]] = True
            if l < L - 1: locked[l + 1, paths[g, l + 1]] = True
        for l in range(L):   # every point's worst miss over the splines through it, its neighbours as they are
            lay = torch.arange(l - 2, l + 3).clamp(0, L - 1); e = torch.empty(P)
            for c in range(0, P, CHUNK):
                idx = pp[c: c + CHUNK, l: l + 5]; f = vf[lay[None], idx].permute(0, 2, 1); h = vh[lay[None], idx].permute(0, 2, 1)
                e[c: c + CHUNK] = miss(f.float(), h.float())[0]
            w = torch.zeros(n).index_reduce_(0, paths[:, l], e, "amax", include_self=False); w[torch.bincount(paths[:, l], minlength=n) == 0] = 0
            worst[l] = w
            if l in (0, L - 1): worst[l] = float("inf")   # an end point: its window would hold the point itself (padding), so its own height leaked into the angles; ends stay for now
        order = worst.flatten().argsort(); taken = 0
        for k in order.tolist():
            l, i = divmod(k, n)
            if worst[l, i] > x: break
            if locked[l, i] or stays[l, i]: continue
            near = [(l + d, int(paths[q, l + d])) for q in on[l][i] for d in (-1, 1) if 0 <= l + d < L]
            if any(locked[a, b] for a, b in near): continue
            gone[l, i] = locked[l, i] = True; taken += 1
            for a, b in near: locked[a, b] = True
        level(x, gone.clone(), worst, f"{taken} taken this pass; {time.time() - began:.0f}s")

def main(gguf, work, xs):
    import moe
    work = pathlib.Path(work); m = moe.Mix(gguf); d = torch.load(work / "p.pt"); L, n = m.layers, m.inter; root = d["fit"].shape[1] ** 0.5
    out = torch.stack([w.norm(dim=1) for w in m.down])   # [L, n] size of each neuron's output
    big = (d["long"] / root).view(L, n) * out
    g = torch.Generator().manual_seed(5); tf = torch.randperm(d["fit"].shape[1], generator=g)[:TOKENS]; th = torch.randperm(d["held"].shape[1], generator=g)[:TOKENS]
    vf = (d["fit"][:, tf].view(L, n, -1).float() * big[..., None]).half(); vh = (d["held"][:, th].view(L, n, -1).float() * big[..., None]).half()
    t = time.time(); nxt, prv = [], []
    for l in range(L - 1):
        u = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)   # directions only: by sizes, one neuron with big input rows became the next step of almost every chain
        w = (u(m.gate[l + 1]) @ u(m.down[l]).T).abs() + (u(m.up[l + 1]) @ u(m.down[l]).T).abs(); nxt.append(w.argmax(0)); prv.append(w.argmax(1)); del w
    paths = chains(nxt, prv, L, n)
    hit = torch.zeros(L, n, dtype=torch.long)
    for l in range(L): hit[l] += torch.bincount(paths[:, l], minlength=n)
    say(f"{len(paths)} splines through {L} layers; a neuron is a point on {float(hit.float().median()):.0f} of them in the middle, at most {int(hit.max())}; {time.time() - t:.0f}s")
    stays = torch.arange(n)[None].expand(L, -1) < moe.core_width(work)
    def level(x, gone, worst, more):
        alive = ~gone.flatten(); N = len(alive)
        moe.keep(work, f"path{100 * x:g}", d, alive, torch.zeros(N, 1, dtype=torch.long), torch.zeros(N, 1), f"; the user's splines at x = {100 * x:g}%; the middle point's worst miss {100 * float(worst.median()):.2f}%; {more}")
    simplify(paths, vf, vh, xs, stays, level)

def test():
    """Planted: a straight line through 5 points (the middle one is where the line is): taking it costs nothing; a middle
    point that is noise, unrelated to its neighbours: the angles cannot learn it, and held-out shows that."""
    g = torch.Generator().manual_seed(1); x = torch.randn(1, 400, 1, generator=g); v = x + torch.arange(5.)[None, None] * (1 + 0.3 * x)
    e, _ = miss(v[:, :200], v[:, 200:]); assert float(e) < 1e-4, e
    w = v.clone(); w[..., 2] = 3 * torch.randn(1, 400, generator=g); e2, _ = miss(w[:, :200], w[:, 200:]); assert float(e2) > 0.05, e2
    say("paths test passes:", f"{float(e):.2g}", f"{float(e2):.3f}")

if __name__ == "__main__":
    if sys.argv[1] == "test": test()
    else: main(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")])
