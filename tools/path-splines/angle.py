"""angle.py <converted gguf> <work folder> <selection>... : curves that pass through a neuron at a height AND an angle.
Height: how much of what the neuron gives (its output weights take that on). Angle: how far its input weights turn toward
those of the neuron that went, gate and up apart; to first order that adds act'(g_j x)(g_i x)(u_j x) and act(g_j x)(u_i x).
All are fitted together by least squares on one text and judged on another. One neuron has one set of input weights, so the
turn also moves what it gave before: what is written is the turn that comes nearest to what the curves ask for."""
import sys, pathlib, time
import numpy as np, torch, torch.nn.functional as F
import moe
from moe import Mix, say, SEQ, PASSAGES, AT
act = lambda z: F.gelu(z, approximate="tanh")
def slope(z):
    c = (2 / torch.pi) ** 0.5; i = c * (z + 0.044715 * z ** 3); t = i.tanh(); return 0.5 * (1 + t) + 0.5 * z * (1 - t ** 2) * c * (1 + 3 * 0.044715 * z ** 2)

def solve(cols, y, fit, ridge=1e-3):
    """Shares of `cols [b, c, t]` for `y [b, t]`, fitted on the tokens `fit`; and the part of y held on the others."""
    a, v = cols[..., fit], y[:, fit]; size = a.pow(2).sum(2).sqrt(); ok = size > 1e-6 * v.norm(dim=1, keepdim=True).clamp_min(1e-20); size = torch.where(ok, size, torch.ones_like(size)); a = a / size[..., None] * ok[..., None]
    g = (a @ a.transpose(1, 2)).double(); g += torch.diag_embed(torch.where(ok, ridge, 1.0).double()); w = torch.linalg.solve(g, (a @ v[..., None]).double())[..., 0].float() * ok / size
    held = ~fit; h = y[:, held]; return w, 1 - (h - (w[:, None] @ cols[..., held])[:, 0]).pow(2).sum(1) / h.pow(2).sum(1).clamp_min(1e-20)

def columns(gi, ui, x, z, v, s):
    """Firing of the helpers `z, v, s [b, k, t]` (gate and up before the activation, score) and its two slopes toward `gi, ui [b, d]`; `x [b, k, t, d]`-products given as functions."""
    return act(z) * v * s, slope(z) * x(gi) * v * s, act(z) * x(ui) * s

def record(m, text):
    ids = torch.from_numpy(np.load(text)).long(); runs = ids[: len(ids) // (SEQ - 1) * (SEQ - 1)].view(-1, SEQ - 1); runs = torch.cat((torch.full((PASSAGES, 1), 2), runs[torch.linspace(0, len(runs) - 1, PASSAGES).long()]), 1)
    r = torch.Generator().manual_seed(3); at = [None]; X = [[] for _ in range(m.layers)]; S = []; plain = Mix.ffn
    def ffn(self, l, x):
        y = plain(self, l, x); X[l].append(x[0, at[0]].clone())
        if l == 0: S.append(self.score[0, at[0]].clone())
        return y
    Mix.ffn = ffn; m.thin(None)
    for run in runs: at[0] = 1 + torch.randperm(SEQ - 1, generator=r)[:AT]; m.body(run[None])
    Mix.ffn = plain; return torch.stack([torch.cat(v) for v in X]), torch.cat(S), (torch.arange(PASSAGES) % 4 != 3).repeat_interleave(AT)

def turn(name, m, work, X, S, fit, eff):
    began = time.time(); s = torch.load(work / f"{name}.sel"); gone, k = s["gone"], 16; n = m.inter; L = m.layers; layer = torch.arange(L * n) // n
    G, U, D = torch.cat(m.gate), torch.cat(m.up), torch.cat(m.down) * eff[layer]; of = m.of.repeat(L)
    Z = torch.cat([X[l] @ m.gate[l].T for l in range(L)], 1).T.contiguous(); V = torch.cat([X[l] @ m.up[l].T for l in range(L)], 1).T.contiguous(); W = S.T
    near = torch.zeros(len(gone), k, dtype=torch.long); use = s["shares"] != 0; top = use.float().topk(k, 1); near, has = s["near"].gather(1, top.indices), top.values > 0
    low, high, asks, flat = [], [], [], []
    for g, j, ok in zip(gone.split(48), near.split(48), has.split(48)):
        y = act(Z[g]) * V[g] * W[of[g]]; lj = layer[j]
        def x(w): return torch.einsum("ltd,bd->blt", X, w).gather(1, lj[..., None].expand(-1, -1, X.shape[1]))
        f, a, b = columns(G[g], U[g], x, Z[j], V[j], W[of[j]]); f, a, b = (c * ok[..., None] for c in (f, a, b))
        w, h = solve(f, y, fit); low.append(h); flat.append(torch.where((h > 0)[:, None], w, torch.zeros_like(w))); w, h = solve(torch.cat((f, a, b), 1), y, fit); high.append(h); w = torch.where((h > 0)[:, None], w, torch.zeros_like(w)); asks.append(w.view(len(g), 3, k))
    low, high, asks, flat = torch.cat(low), torch.cat(high), torch.cat(asks), torch.cat(flat); q = lambda t: " / ".join(f"{100 * float(v):.1f}" for v in t.quantile(torch.tensor([.1, .5, .9])))
    say(f"{name}, held of the neuron on the other text, % (tenth / middle / ninetieth): heights only {q(low)}; heights and angles {q(high)}; {100 * float((high > low).float().mean()):.0f}% better with angles; {time.time() - began:.0f}s")
    # Written down. What the whole model's neurons give together, on the inputs as they were: how much of it is lost.
    i, j = gone[:, None].expand(-1, k).flatten(), near.flatten(); alive = s["alive"].flatten(); touched = j[has.flatten()].unique()
    def taken(w):
        d = D.clone()
        for a, b, c in zip(i.split(65536), j.split(65536), w.flatten().split(65536)): d.index_put_((b,), c[:, None] * D[a], accumulate=True)
        return d
    def total(g, u, d, keep, on):
        t = 0
        for l in range(L): a = l * n + torch.nonzero(keep[l * n:(l + 1) * n])[:, 0]; xs = X[l][on]; t = t + (act(xs @ g[a].T) * (xs @ u[a].T) * S[on][:, of[a]]) @ d[a]
        return t
    every = torch.ones_like(alive); some = fit & (torch.arange(len(fit)) % 3 == 0); ref = {c: total(G, U, D, every, on) for c, on in (("fit", some), ("held", ~fit))}
    def lost(g, u, d): return [100 * float((total(g, u, d, alive, on) - ref[c]).pow(2).sum() / ref[c].pow(2).sum()) for c, on in (("fit", some), ("held", ~fit))]
    say(f"{name}, output lost, % (fitted text, other text): plain removal {lost(G, U, D)}; heights {lost(G, U, taken(flat))}")
    # Each helper turns as far as it then points where the one that went gave its output.
    D2 = taken(asks[:, 0]); own = D2.pow(2).sum(1).clamp_min(1e-20); dg, du = torch.zeros_like(G), torch.zeros_like(U)
    for a, b, cg, cu in zip(i.split(65536), j.split(65536), asks[:, 1].flatten().split(65536), asks[:, 2].flatten().split(65536)):
        c = (D[a] * D2[b]).sum(1) / own[b]; dg.index_put_((b,), (c * cg)[:, None] * G[a], accumulate=True); du.index_put_((b,), (c * cu)[:, None] * U[a], accumulate=True)
    big = torch.maximum(dg.norm(dim=1) / G.norm(dim=1), du.norm(dim=1) / U.norm(dim=1)); best = None
    for much in (0.25, 0.5, 1.0):
        most = much * (0.3 / big.clamp_min(0.3))[:, None]; G2, U2 = G + dg * most, U + du * most; w3, held3 = [], []
        # The neurons as they are after the turn: heights fitted once more, to what the one that went gave.
        Z2 = torch.cat([X[l] @ G2[l * n:(l + 1) * n].T for l in range(L)], 1).T.contiguous(); V2 = torch.cat([X[l] @ U2[l * n:(l + 1) * n].T for l in range(L)], 1).T.contiguous()
        for g, jj, ok in zip(gone.split(96), near.split(96), has.split(96)):
            w, h = solve(act(Z2[jj]) * V2[jj] * W[of[jj]] * ok[..., None], act(Z[g]) * V[g] * W[of[g]], fit); held3.append(h); w3.append(torch.where((h > 0)[:, None], w, torch.zeros_like(w)))
        D3 = taken(torch.cat(w3)); o = lost(G2, U2, D3); say(f"{name}, turned {much:g} of the way, heights fitted again: output lost {o}; held of the neuron {q(torch.cat(held3))}")
        if best is None or o[0] < best[0]: best = (o[0], much, G2, U2, D3)
    say(f"{name}: {len(touched)} neurons turned, the middle one by up to {100 * float(big[touched].median()):.2f}%, {int((big > 0.3).sum())} held back at 30%; kept: {best[1]:g} of the way; {time.time() - began:.0f}s"); G2, U2, D2 = best[2:]
    e = eff[layer]; small = 0.1 * eff.pow(2).mean(1).sqrt()[layer][:, None]; back = torch.cat(m.down) + (D2 - D) * e / (e ** 2 + small ** 2)
    torch.save(dict(down=back.view(L, n, -1), gate=G2.view(L, n, -1), up=U2.view(L, n, -1)), work / f"{name}.turn")

def test():
    torch.manual_seed(5); d, T = 32, 4000; x = torch.randn(T, d); g, u = torch.randn(d) / 4, torch.randn(d) / 4; gi, ui = torch.randn(d) / 4, torch.randn(d) / 4; z, v, s = (x @ g)[None, None], (x @ u)[None, None], torch.ones(1, 1, T); by = lambda w: (x @ w[0])[None, None]
    f, a, b = columns(gi[None], ui[None], by, z, v, s); e = 1e-3; num = lambda g2, u2: act(x @ g2) * (x @ u2)
    assert (((num(g + e * gi, u) - num(g - e * gi, u)) / 2 / e - a[0, 0]).abs().max() < 1e-2) and (((num(g, u + e * ui) - num(g, u - e * ui)) / 2 / e - b[0, 0]).abs().max() < 1e-2), "the slopes are wrong"
    y = num(g + 0.1 * gi, u + 0.1 * ui)[None]; fit = torch.arange(T) % 4 != 3; low, high = solve(f, y, fit)[1], solve(torch.cat((f, a, b), 1), y, fit); w = high[0][0]
    say(f"planted turn of 10%: heights hold {100 * float(low):.1f}%, with angles {100 * float(high[1]):.2f}%; found {float(w[0]):.3f}, {float(w[1]):.3f}, {float(w[2]):.3f}"); assert high[1] > 0.99 and high[1] > low and abs(w[1] - 0.1) < 0.02 and abs(w[2] - 0.1) < 0.02

if __name__ == "__main__":
    torch.set_num_threads(8)
    with torch.no_grad():
        test()
        if len(sys.argv) > 1:
            work = pathlib.Path(sys.argv[2]); m = Mix(sys.argv[1]); eff, _ = moe.scales(m, work); X, S, fit = record(m, moe.HERE / "broad.gemma.npy"); p, d = moe.load(work)
            i = torch.arange(0, len(p.long), 37); l = i // m.inter; f = torch.stack([act(X[a] @ m.gate[a][b]) * (X[a] @ m.up[a][b]) * S[:, m.of[b]] for a, b in zip(l.tolist(), (i % m.inter).tolist())])
            off = (f[:, fit] / p.long[i][:, None] * p.root - p.fit[i].float()).abs().max(); say(f"recorded inputs give the stored patterns back within {float(off):.3g}"); assert off < 0.2; del p, d
            for name in sys.argv[3:]:
                if (work / f"{name}.sel").exists(): turn(name, m, work, X, S, fit, eff)
