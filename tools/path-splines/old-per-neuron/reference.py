"""reference.py <folder> <span.py's own arguments>: span.py as it is, with what its search is given and what it finds
kept in <folder>; then the same search with the neurons in another order, to see how far it agrees with itself."""
import pathlib, sys, time
CODE = "/home/physics515/Projects/mummu-scratch-keep/scratch/expert-redundancy/torch/code"
sys.path.insert(0, CODE); sys.dont_write_bytecode = True
import numpy as np, torch, span
out = pathlib.Path(sys.argv.pop(1)); out.mkdir(parents=True, exist_ok=True); real = span.thin
def keep(name, t): np.asarray(t.cpu().numpy()).tofile(out / name)
def lines(alive, layer): return "\n".join(" ".join(map(str, torch.nonzero(x)[:, 0].tolist())) for x in alive.view(int(layer.max()) + 1, -1).cpu())
def thin(p, stays, hold, k, m, say, minutes, never, weigh, layer):
    n = len(p.fit); assert p.fit.dtype == torch.float16
    for name, t in (("fit.f16", p.fit), ("held.f16", p.held), ("long.f32", p.long.float()), ("weigh.f32", weigh.float()), ("layer.i64", layer), ("stays.u8", stays.to(torch.uint8)), ("never.u8", never.to(torch.uint8))): keep(name, t)
    (out / "shape").write_text(f"{n} {p.fit.shape[1]} {p.held.shape[1]} {hold} {k} {m}\n")
    torch.cuda.reset_peak_memory_stats(); a = time.time(); found = real(p, stays, hold, k, m, say, minutes, never, weigh, layer); torch.cuda.synchronize()
    say(f"search alone: {time.time() - a:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB at most"); (out / "stay").write_text(lines(found[0], layer)); keep("near.i64", found[1]); keep("shares.f32", found[2]); return found
span.thin = thin
if sys.argv[1] != "again": span.main(); sys.exit()
n, t, u, hold, k, m = (float(v) for v in (out / "shape").read_text().split()); n, t, u, k, m = map(int, (n, t, u, k, m))
get = lambda name, kind: torch.from_numpy(np.fromfile(out / name, kind)); order = torch.randperm(n, generator=torch.Generator().manual_seed(11)); back = order.argsort()
p = span.Patterns.__new__(span.Patterns); p.root = t ** 0.5; p.long = get("long.f32", "<f4")[order].cuda()
p.fit = get("fit.f16", "<f2").view(n, t)[order].cuda(); p.held = get("held.f16", "<f2").view(n, u)[order].cuda(); layer = get("layer.i64", "<i8")
flag = lambda name: get(name, "u1").bool()[order].cuda()
alive, _, _ = real(p, flag("stays.u8"), hold, k, m, lambda s: print(s, flush=True), 11, flag("never.u8"), get("weigh.f32", "<f4")[order].cuda(), layer[order].cuda())
(out / "stay-again").write_text(lines(alive.cpu()[back], layer)); a = flag("stays.u8"); first = torch.ones(n, dtype=torch.bool); 
for l, s in enumerate((out / "stay").read_text().split("\n")): w = n // (int(layer.max()) + 1); first[l * w:(l + 1) * w] = False; first[l * w + torch.tensor([int(v) for v in s.split()])] = True
x, y = ~first, ~alive.cpu()[back]; print(f"gone: {int(x.sum())} and {int(y.sum())}, in both {int((x & y).sum())}: {100 * float((x & y).sum() / (x | y).sum()):.2f}% of either")
