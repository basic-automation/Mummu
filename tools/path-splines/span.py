"""span.py <qwen gguf> <tokens.npy> <out folder> <percent held> [--helpers 16]
Splines through the whole model. A neuron's firing pattern is traced to neurons of any layer, before and after it, and it
goes only when a curve through those that stay holds its ORIGINAL pattern to the percentage, judged on text the curve was
not fitted on. When a neuron goes, every curve that ran through it is fitted anew to its original. What a neuron gave is
then given by those on its curve, in their own layers: what comes out is an ordinary Qwen with fewer neurons."""
import argparse, pathlib, sys, time
import numpy as np
import torch
from qwen import Qwen

def curves(y, x, may, k):
    """For each target `y [b, t]` up to `k` of its `x [b, m, t]` (where `may`), each the one that adds most, and their
    shares by least squares: `[b, m]`, nothing for the others."""
    b, m, _ = x.shape; g = torch.bmm(x, x.transpose(1, 2)); own = torch.diagonal(g, dim1=1, dim2=2).clone()
    left, with_, open_ = own.clone(), torch.bmm(x, y[..., None])[..., 0], may & (own > 0)
    rows, along, picks = [], [], []; at = torch.arange(b, device=y.device)
    for _ in range(min(k, m)):
        gain = torch.where(open_ & (left > 1e-3 * own), with_ ** 2 / left.clamp_min(1e-12), torch.zeros_like(left))
        p = gain.argmax(1); good = gain[at, p] > 0
        row = g[at, p]
        for r in rows: row = row - r[at, p][:, None] * r
        size = left[at, p].clamp_min(1e-12).sqrt()
        row = torch.where(good[:, None], row / size[:, None], torch.zeros_like(row)); q = torch.where(good, with_[at, p] / size, torch.zeros_like(size))
        with_ = with_ - q[:, None] * row; left = (left - row ** 2).clamp_min(0); open_ = open_.clone(); open_[at, p] = open_[at, p] & ~good
        rows.append(row); along.append(q); picks.append(torch.where(good, p, torch.full_like(p, -1)))
    r, q, p = torch.stack(rows, 1), torch.stack(along, 1), torch.stack(picks, 1); s = p.shape[1]
    u = torch.gather(r, 2, p.clamp_min(0)[:, None].expand(b, s, s)).triu()
    none = p < 0; u = u.masked_fill(none[:, None], 0.0).masked_fill(none[..., None], 0.0) + torch.diag_embed(none.float())
    w = torch.linalg.solve_triangular(u, q[..., None], upper=True)[..., 0].masked_fill(none, 0.0)
    return torch.zeros(b, m, device=y.device).scatter_add_(1, p.clamp_min(0), w)

class Patterns:
    """`fit [n, t]`, `held [n, u]`: patterns of length one on the fitted tokens, and the same scale on the others."""
    def __init__(self, fit, held):
        long = fit.float().norm(dim=1).clamp_min(1e-12) if fit.dtype != torch.float16 else torch.cat([f.float().norm(dim=1) for f in fit.split(8192)]).clamp_min(1e-12)
        self.long, root = long, fit.shape[1] ** 0.5
        # Scaled so that half precision holds them well.
        for i in range(0, len(fit), 8192):
            fit[i:i + 8192] = (fit[i:i + 8192].float() / long[i:i + 8192, None] * root).to(fit.dtype); held[i:i + 8192] = (held[i:i + 8192].float() / long[i:i + 8192, None] * root).to(held.dtype)
        self.fit, self.held, self.root = fit, held, root
    def near(self, these, among, m):
        """The `m` of `among` most like each of `these`, either way round, itself left out."""
        best, who = [], []
        for part in these.split(2048):
            y = self.fit[part]; v = torch.zeros(len(part), 0, device=y.device); w = torch.zeros(len(part), 0, dtype=torch.long, device=y.device)
            for some in among.split(16384):
                c = (y.float() @ self.fit[some].float().T / self.root ** 2).abs(); c[part[:, None] == some[None]] = -1
                a, i = c.topk(min(m, len(some)), 1); v, w = torch.cat((v, a), 1), torch.cat((w, some[i]), 1)
                v, i = v.topk(min(m, v.shape[1]), 1); w = w.gather(1, i)
            # Itself comes in when there is nobody else: the nearest again instead.
            w = torch.where(v < 0, w[:, :1], w); best.append(v); who.append(w)
        # Fewer than `m` are left: one again, which adds nothing the second time.
        who = torch.cat(who); return torch.cat((who, who[:, :1].expand(-1, m - who.shape[1])), 1)
    def fitted(self, these, near, alive, k, batch=384):
        """Curves for `these` through those of `near` that are `alive`: the shares, and the part held on the other text."""
        shares, held = [], []
        for t, n in zip(these.split(batch), near.split(batch)):
            assert not (n == t[:, None]).any(), "a neuron on its own curve"
            y, w = self.fit[t].float() / self.root, curves(self.fit[t].float() / self.root, self.fit[n].float() / self.root, alive[n], k)
            yh = self.held[t].float(); left = yh - torch.bmm(w[:, None], self.held[n].float())[:, 0]
            own = yh.pow(2).sum(1); held.append(torch.where(own > 0, 1 - left.pow(2).sum(1) / own.clamp_min(1e-12), torch.zeros_like(own))); shares.append(w)
        return torch.cat(shares), torch.cat(held)

def thin(p, stays, hold, k, m, say=print, minutes=1e9, never=None, weigh=None, layer=None, cap=None):
    """Which neurons go, and for each its curve: `near [n, m]`, `shares [n, m]`. No curve runs through one of `never`.
    With `weigh` (each neuron's part of its `layer`'s output) it is every LAYER that is held to `hold`, not every
    neuron: what the curves fail to hold, weighed by how much it gives, may add up to the rest. One that no curve
    holds may go too, when it gives so little."""
    n, dev, began = len(p.fit), p.fit.device, time.time(); every = torch.arange(n, device=dev); alive = torch.ones(n, dtype=torch.bool, device=dev); stays = stays.clone(); never = torch.zeros(n, dtype=torch.bool, device=dev) if never is None else never
    kept = torch.ones(n, device=dev); near = p.near(every, every[~never], m); shares = torch.zeros(n, m, device=dev); say(f"neighbours: {time.time() - began:.0f}s"); drew = 0
    for turn in range(1000):
        may = every[alive & ~stays]
        if turn and gone_then / max(1, int(alive.sum()) + gone_then) < 0.002 or time.time() - began > minutes * 60: break
        if cap is not None and int((~alive).sum()) >= cap: break
        if (~alive).sum() - drew > 0.1 * n:
            near[may] = p.near(may, every[alive & ~never], m); drew = int((~alive).sum())
        w, h = p.fitted(may, near[may], alive & ~never, k)
        if weigh is None: fit = h >= hold; cand, w, h = may[fit], w[fit], h[fit]; order = h.argsort(descending=True)
        else:
            w = torch.where((h > 0)[:, None], w, torch.zeros_like(w)); h = h.clamp_min(0); cand = may; cost = (1 - h) * weigh[may]; order = cost.argsort()
            spent = torch.zeros(int(layer.max()) + 1, device=dev).index_add_(0, layer[~alive], ((1 - kept) * weigh)[~alive])
            # No more than a third of what a layer has left in one turn: the curves are drawn anew before the rest.
            room = ((1 - hold) - spent).clamp_min(0); room = torch.where(room > 0.1 * (1 - hold), room / 3, room).cpu().numpy(); cost, of = cost[order].cpu().numpy(), layer[may][order].cpu().numpy()
        cand, w, h = cand[order], w[order], h[order]
        # The best held first; one that another going now leans on stays this turn.
        c, uses = cand.cpu().numpy(), [row[v] for row, v in zip(near[cand].cpu().numpy(), (w != 0).cpu().numpy())]; go, lean = np.zeros(n, bool), np.zeros(n, bool); some, most = [], max(64, n // 40) if cap is None else min(max(64, n // 40), cap - int((~alive).sum()))
        for i, b in enumerate(c):
            if len(some) >= most: break
            if lean[b] or go[uses[i]].any(): continue
            if weigh is not None:
                if cost[i] > room[of[i]]: continue
                room[of[i]] -= cost[i]
            go[b] = True; lean[uses[i]] = True; some.append(i)
        some = torch.tensor(some, dtype=torch.long, device=dev); leave = cand[some]; gone_then = 0
        if not len(leave): break
        shares[leave] = w[some]; kept[leave] = h[some]; before = alive.clone(); alive[leave] = False
        # Curves that ran through one of these: fitted anew to their original, or that one stays after all.
        rounds = 0
        while True:   # ends: every round but the last brings one back at least
            rounds += 1
            old = every[~before]; hit = ((shares[old] != 0) & ~alive[near[old]]).any(1) if len(old) else torch.zeros(0, dtype=torch.bool, device=dev); old = old[hit]
            if not len(old): break
            fresh = p.near(old, every[alive & ~never], m); w2, h2 = p.fitted(old, fresh, alive & ~never, k); ok = h2 >= (hold if weigh is None else 0.9 * kept[old]); good = old[ok]
            back = old[~ok]; use = near[back][(shares[back] != 0) & ~alive[near[back]]].unique()
            if not len(use):
                near[good], shares[good], kept[good] = fresh[ok], w2[ok], h2[ok]; break
            alive[use] = True; stays[use] = True; shares[use] = 0; kept[use] = 1
        old = every[~alive]; wrong = int(((shares[old] != 0) & ~alive[near[old]]).any(1).sum())
        if wrong: raise SystemExit(f"turn {turn}, {rounds} rounds: {wrong} curves run through one that went; of those that went now: {int(((shares[leave] != 0) & ~alive[near[leave]]).any(1).sum())}")
        gone_then = int((before & ~alive).sum()); say(f"turn {turn}: {gone_then} go, {100 * float((~alive).float().mean()):.2f}% gone, {time.time() - began:.0f}s")
    return alive, near, shares

def main():
    a = argparse.ArgumentParser(); a.add_argument("paths", nargs=3); a.add_argument("percent", type=float); a.add_argument("--helpers", type=int, default=16); a.add_argument("--minutes", type=float, default=11); a.add_argument("--layer", action="store_true"); a = a.parse_args()
    q, ids, out = a.paths[0], torch.from_numpy(np.load(a.paths[1])).long(), pathlib.Path(a.paths[2]); began = time.time()
    if (out / "stay").exists(): return print(out.name, "is there")
    m = Qwen(q, torch.bfloat16, "cuda"); layers, width = m.layers, m.width; n = m.w["blk.0.ffn_gate.weight"].shape[0]; whole = torch.stack([m.w[f"blk.{l}.ffn_down.weight"].float().T.cpu() for l in range(layers)])
    # 96 passages from all over the text, 128 tokens of each; every fourth passage is only judged on.
    runs = ids[: len(ids) // 512 * 512].view(-1, 512); runs = runs[torch.linspace(0, len(runs) - 1, 96).long()]; r = torch.Generator().manual_seed(3); kept = [[] for _ in range(layers)]; giant, first = torch.zeros(layers, n), torch.zeros(layers, n)
    plain = Qwen.ffn; at = [None]
    def ffn(self, l, x):
        b = f"blk.{l}.ffn_"; fire = torch.nn.functional.silu(x @ self.w[b + "gate.weight"].T) * (x @ self.w[b + "up.weight"].T); y = fire @ self.w[b + "down.weight"].T
        kept[l].append(fire[0, at[0]].half().cpu()); gives = fire[0, 0].float().abs().cpu() * whole[l].norm(dim=1)
        first[l] += fire[0, 0].float().abs().cpu() / len(runs); long = y[0].float().norm(dim=1)   # only where the first token's output is not like the others'
        if long[0] > 5 * long.median(): giant[l] = torch.maximum(giant[l], gives / long[0].cpu())
        return y
    Qwen.ffn = ffn
    with torch.no_grad():
        for run in runs: at[0] = (1 + torch.randperm(511, generator=r)[:128]).cuda(); m.body(run[None].cuda())
    Qwen.ffn = plain; del m; torch.cuda.empty_cache(); test = torch.arange(96) % 4 == 3
    def some(which): return torch.cat([torch.cat([k for k, t in zip(kept[l], test) if bool(t) == which]).T for l in range(layers)])
    p = Patterns(some(False).cuda(), some(True).cuda()); del kept; usual = p.long / p.root
    # One that fires far harder on a text's first token stands in for nobody: what it is fitted to give elsewhere would be hundreds of times too much there.
    never = first.flatten().cuda() > 5 * usual
    strength = (p.long * whole.flatten(0, 1).norm(dim=1).cuda()) ** 2; layer = torch.arange(layers * n, device="cuda") // n; weigh = strength / torch.zeros(layers, device="cuda").index_add_(0, layer, strength)[layer]
    # Those that make a text's first token what it is are never taken: more than a hundredth of its layer's output there.
    stays = (giant.flatten() > 0.01).cuda(); by = (giant > 0.01).sum(1).tolist(); print("giants by layer:", {l: k for l, k in enumerate(by) if k}); print(f"{int(never.sum())} fire harder on the first token and stand in for nobody; {int(stays.sum())} giants stay; patterns {time.time() - began:.0f}s", flush=True); say = lambda s: print(s, flush=True)
    alive, near, shares = thin(p, stays, a.percent / 100, a.helpers, 64, say, a.minutes, never, *((weigh, layer) if a.layer else (None, None)))
    gone = torch.arange(len(alive), device="cuda")[~alive]; w = shares[gone]; assert alive[near[gone]][w != 0].all(), "a curve runs through one that went"
    assert not never[near[gone]][w != 0].any(), "a curve runs through one that fires harder on the first token"
    held = torch.cat([1 - (p.held[g].float() - torch.bmm(shares[g][:, None], p.held[near[g]].float())[:, 0]).pow(2).sum(1) / p.held[g].float().pow(2).sum(1).clamp_min(1e-12) for g in gone.split(256)]) if len(gone) else torch.ones(1)
    lost = torch.zeros(layers, device="cuda").index_add_(0, layer[gone], (1 - held) * weigh[gone]) if len(gone) else torch.zeros(1)
    if a.layer: assert float(lost.max()) <= 1.15 * (1 - a.percent / 100), f"a layer is held worse than was asked: {float(lost.max())}"
    else: assert float(held.min()) >= a.percent / 100 - 1e-3, "one is held worse than was asked"
    print(f"what the curves fail to hold, as a part of what a layer's neurons give: {100 * float(lost.mean()):.1f}% on average, {100 * float(lost.max()):.1f}% in the worst layer")
    down = whole.flatten(0, 1).cuda().clone(); add = torch.zeros_like(down)
    for g in gone.split(4096):
        real = shares[g] * p.long[g][:, None] / p.long[near[g]]; add.index_put_((near[g].flatten(),), (real[..., None] * down[g][:, None]).flatten(0, 1), accumulate=True)
    down = (down + add); down[gone] = 0; out.mkdir(parents=True, exist_ok=True)
    np.asarray(down.view(layers, n, width).cpu().numpy(), dtype="<f4").tofile(out / "down.f32"); live = alive.view(layers, n).cpu()
    by = [f"{100 * float((~x).float().mean()):.1f}" for x in live]; far = (near[gone] // n - (gone // n)[:, None])[w != 0]
    print(f"splines through the whole model, every {'layer' if a.layer else 'neuron'} held to {a.percent:g}%: {100 * len(gone) / len(alive):.2f}% of the neurons gone, the worst held {100 * float(held.min()):.1f}%, the middle one {100 * float(held.median()):.1f}%; by layer: {' '.join(by)}")
    if len(far): print("their curves run through neurons before / in the same layer / after:", " / ".join(f"{100 * float(v.float().mean()):.0f}%" for v in (far < 0, far == 0, far > 0)))
    (out / "stay").write_text("\n".join(" ".join(map(str, torch.nonzero(x)[:, 0].tolist())) for x in live)); print(f"{time.time() - began:.0f}s")

if __name__ == "__main__":
    main()
