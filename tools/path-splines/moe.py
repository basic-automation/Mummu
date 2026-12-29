"""moe.py <stage> <converted gguf> <work folder> [args] : removing neurons from a converted mixture of experts.
Stages: check <reference.json> | patterns <tokens.npy> | layer | rule <c|b> | random | judge <questions.pt>
A neuron's pattern is what it really gives: its firing times its expert's score, zero on every token its expert is not
chosen for. Curves run through the whole model, across experts and layers. Each stage goes on from what is there."""
import json, math, os, pathlib, sys, time
sys.dont_write_bytecode = True; HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [p for p in (os.path.expanduser(os.environ.get("GGUF_PY", "")),) if p]
import numpy as np, torch, torch.nn.functional as F
import gemma, span, loosen
from gemma import Gemma, GGUFReader, dequantize
SEQ, PASSAGES, AT = 512, 96, 128
say = lambda *s: print(*s, flush=True)

HOLDS = tuple(h if h.startswith("g") else int(h) for h in os.environ["HOLDS"].split(",")) if os.environ.get("HOLDS") else ("g20", "g35", 99, 98, 95)   # the per-layer version: at 20% and 35% gone (on the way to 99% held), then the percent of each layer's strength held; HOLDS=g20 picks some

class Mix(Gemma):
    """Converted Gemma 3. Per layer the neurons in one row: the always-on part, then expert 0, 1, ..."""
    def __init__(self, path, dev="cpu"):
        torch.nn.Module.__init__(self); r = GGUFReader(path); f = lambda k: r.fields["gemma3." + k].contents()
        self.layers, self.heads, self.kv, self.eps = f("block_count"), f("attention.head_count"), f("attention.head_count_kv"), f("attention.layer_norm_rms_epsilon")
        self.theta, self.width, self.hd, self.window, self.theta_local = f("rope.freq_base"), f("embedding_length"), f("attention.key_length"), f("attention.sliding_window"), 10000.0
        self.E, self.k, self.block = f("expert_count"), f("expert_used_count"), f("expert_route_block"); core, h = f("expert_shared_feed_forward_length"), f("expert_feed_forward_length")
        self.w = {t.name: torch.from_numpy(np.array(dequantize(t.data, t.tensor_type), dtype=np.float32)).to(dev) for t in r.tensors}
        self.gate, self.up, self.down = [], [], []
        for l in range(self.layers):
            t = lambda s: self.w.pop(f"blk.{l}.ffn_{s}.weight")
            self.gate.append(torch.cat((t("gate_shexp"), t("gate_exps").flatten(0, 1)))); self.up.append(torch.cat((t("up_shexp"), t("up_exps").flatten(0, 1))))
            self.down.append(torch.cat((t("down_shexp").T, t("down_exps").transpose(1, 2).flatten(0, 1))))
        self.inter = core + self.E * h; assert self.gate[0].shape == (self.inter, self.width) == self.down[0].shape == self.up[0].shape
        self.of = torch.cat((torch.zeros(core, dtype=torch.long), 1 + torch.arange(self.E).repeat_interleave(h))).to(dev); self.alive = None; self.watch = None
    def thin(self, alive, down=None, gate=None, up=None):
        """Only the neurons `alive [layers, inter]` are left (none: all of them), with other output weights if given."""
        self.alive = None if alive is None else [torch.nonzero(a)[:, 0] for a in alive]; at = range(self.layers)
        if alive is None: self.cut = None; return
        d, g, u = down or self.down, gate or self.gate, up or self.up; self.cut = [(g[l][a], u[l][a], d[l][a], self.of[a]) for l, a in zip(at, self.alive)]
    def ffn(self, l, x):
        if l % self.block == 0:
            s = F.linear(x, self.w[f"blk.{l}.ffn_gate_inp.weight"]); top = s.topk(self.k, -1).indices
            p = torch.full_like(s, -float("inf")).scatter(-1, top, s.gather(-1, top)).softmax(-1); self.score = torch.cat((torch.ones_like(p[..., :1]), p), -1)
        g, u, d, of = (self.gate[l], self.up[l], self.down[l], self.of) if self.alive is None else self.cut[l]
        fire = F.gelu(F.linear(x, g), approximate="tanh") * F.linear(x, u) * self.score[..., of]; y = fire @ d
        if self.watch: self.watch(l, fire, y)
        return y
    def last(self, ids): return F.linear(self.norm("output_norm.weight", self.body(ids)[:, -1]), self.w["token_embd.weight"])[0].float()

def scales(m, work, text=HERE / "broad.gemma.npy"):
    """`[layers, width]`: what a layer's own norm makes of its feed-forward output, on average. A neuron's output weights
    mean something else in another layer; `moved[a, b]` takes them from layer a to layer b."""
    f = work / "scales.pt"
    if not f.exists():
        ids = torch.from_numpy(np.load(text)).long(); runs = ids[: len(ids) // (SEQ - 1) * (SEQ - 1)].view(-1, SEQ - 1)[torch.linspace(0, 1200, 16).long()]; got = [[] for _ in range(m.layers)]
        m.thin(None); m.watch = lambda l, fire, y: got[l].append((1 / y[0, 1:].pow(2).mean(1).sqrt()).mean())
        for run in runs: m.body(torch.cat((torch.tensor([2]), run))[None])
        m.watch = None; torch.save(torch.stack([torch.stack(g).mean() * m.w[f"blk.{l}.post_ffw_norm.weight"] for l, g in enumerate(got)]), f)
    e = torch.load(f); small = 0.1 * e.pow(2).mean(1, keepdim=True).sqrt(); return e, e[:, None] * (e / (e ** 2 + small ** 2))[None]

def check(gguf, work, ref):
    m = Mix(gguf); j = json.load(open(ref))
    with torch.no_grad(): got = m(torch.tensor([j["ids"]]))[0].float().log_softmax(-1)
    first = sum(int(got[i].argmax()) == t[0][0] for i, t in enumerate(j["top8_next"])); off = [abs(float(got[i, a]) - b) for i, t in enumerate(j["top8_next"]) for a, b in t]
    say(f"against the converter's numbers: same top token {first} of {len(j['top8_next'])}, log-probabilities {np.mean(off):.4f} apart on average, {max(off):.4f} at most")
    assert first >= 0.97 * len(j["top8_next"]) and np.mean(off) < 0.03, "this is not the converter's model"

def patterns(gguf, work, text):
    if (work / "p.pt").exists(): return say("patterns are there")
    began = time.time(); m = Mix(gguf); L, n = m.layers, m.inter; ids = torch.from_numpy(np.load(text)).long(); runs = ids[: len(ids) // (SEQ - 1) * (SEQ - 1)].view(-1, SEQ - 1)
    runs = torch.cat((torch.full((PASSAGES, 1), 2), runs[torch.linspace(0, len(runs) - 1, PASSAGES).long()]), 1); r = torch.Generator().manual_seed(3); long = torch.stack([d.norm(dim=1) for d in m.down])
    kept = [[] for _ in range(L)]; giant, first, on = torch.zeros(L, n), torch.zeros(L, n), []; at = [None]
    def watch(l, fire, y):
        kept[l].append(fire[0, at[0]].bfloat16()); gives = fire[0, 0].abs() * long[l]; first[l] += fire[0, 0].abs() / PASSAGES; size = y[0].norm(dim=1)   # bfloat16 while collecting: a 1B model's patterns in float32 fill the Mac's memory, then its disk
        if l == 0: on.append((m.score[0, at[0], 1:] > 0).float())
        if size[0] > 5 * size.median(): giant[l] = torch.maximum(giant[l], gives / size[0])
    m.watch = watch
    with torch.no_grad():
        for run in runs: at[0] = 1 + torch.randperm(SEQ - 1, generator=r)[:AT]; m.body(run[None])
    test = torch.arange(PASSAGES) % 4 == 3; some = lambda w: torch.cat([torch.cat([k for k, t in zip(kept[l], test) if bool(t) == w]).T for l in range(L)])
    fit, held = some(False), some(True); kept.clear(); length = torch.cat([c.float().norm(dim=1) for c in fit.split(4096)]).clamp_min(1e-12); root = fit.shape[1] ** 0.5
    norm = lambda x: torch.cat([torch.nan_to_num(c.float() / length[i:i + 4096, None] * root, posinf=6e4, neginf=-6e4).half() for i, c in zip(range(0, len(x), 4096), x.split(4096))])
    fit = norm(fit); held = norm(held); assert fit.isfinite().all(); use = torch.cat(on).mean(0)
    never = first.flatten() > 5 * length / root; stays = giant.flatten() > 0.01; strength = (length * long.flatten()) ** 2; layer = torch.arange(L * n) // n
    dead = int((length <= 1e-12).sum()); weigh = strength / torch.zeros(L).index_add_(0, layer, strength)[layer]
    torch.save(dict(fit=fit, held=held, long=length, never=never, stays=stays, strength=strength, weigh=weigh, layer=layer), work / "p.new"); (work / "p.new").rename(work / "p.pt")
    say(f"{L * n} neurons, {fit.shape[1]} tokens to fit and {held.shape[1]} to judge on; an expert is chosen on {100 * float(use.min()):.1f}% to {100 * float(use.max()):.1f}% of the tokens; {int(stays.sum())} giants stay, {int(never.sum())} stand in for nobody, {dead} never fired; {time.time() - began:.0f}s")

def core_width(work):
    """Width of the always-on part per layer, read from the model next to the work folder (it was fixed at 256, right for 270M only)."""
    from gguf import GGUFReader
    f = GGUFReader(str(work.parent / f"{work.name}.gguf")).fields; k = next(k for k in f if k.endswith("expert_shared_feed_forward_length"))
    return int(f[k].parts[f[k].data[0]][0])

def load(work):
    d = torch.load(work / "p.pt"); p = span.Patterns.__new__(span.Patterns); p.fit, p.held, p.long, p.root = d["fit"], d["held"], d["long"], d["fit"].shape[1] ** 0.5; return p, d

def keep(work, name, d, alive, near, shares, more=""):
    """One selection. `more`: what else is to be said about it."""
    gone = torch.nonzero(~alive)[:, 0]; L = int(d["layer"].max()) + 1; torch.save(dict(alive=alive.view(L, -1), gone=gone, near=near[gone], shares=shares[gone]), work / f"{name}.sel")
    core = torch.arange(len(alive)) % (len(alive) // L) < core_width(work); by = " ".join(f"{100 * float((~v).float().mean()):.0f}" for v in alive.view(L, -1))
    say(f"{name}: {len(gone)} gone, {100 * len(gone) / len(alive):.2f}%; {100 * float((~alive[core]).float().mean()):.1f}% of the always-on part, {100 * float((~alive[~core]).float().mean()):.1f}% of the experts; by layer {by}; {int((shares[gone] == 0).all(1).sum())} by no curve{more}")

def sizes(work): return [int((~torch.load(work / f"layer-{h}.sel")["alive"]).sum()) for h in HOLDS]

def layer(gguf, work):
    p, d = load(work)
    for h in HOLDS:
        if (work / f"layer-{h}.sel").exists(): continue
        began = time.time(); a, near, w = span.thin(p, d["stays"], 0.99 if isinstance(h, str) else h / 100, 16, 64, say, 1e9, d["never"], d["weigh"], d["layer"], cap=round(int(h[1:]) / 100 * len(p.fit)) if isinstance(h, str) else None); keep(work, f"layer-{h}", d, a, near, w, f"; {time.time() - began:.0f}s")

class Enough(Exception): pass
def rule(gguf, work, form):
    """c: the user's rule. cp: the same, but the always-on part is never taken (compared at the first two sizes only). b: mine."""
    layer(gguf, work); holds = HOLDS[:2] if form == "cp" else HOLDS
    if (work / f"{form}-{holds[-1]}.sel").exists(): return say(form, "is there")
    p, d = load(work); m = Mix(gguf); d["strength"] = (p.long * (torch.stack(m.down) * scales(m, work)[0][:, None]).norm(dim=2).flatten()) ** 2; del m
    want = sizes(work)[:len(holds)]; n = len(p.fit); left = list(holds); stays = d["stays"].clone()
    if form == "cp": stays |= torch.arange(n) % (n // (int(d["layer"].max()) + 1)) < core_width(work)
    began = time.time(); assert want == sorted(set(want))
    def level(x, whole, alive, near, shares, lost, fits, tag):
        gone = ~alive; say(f"{form}, x = {100 * x:.3g}%{tag}: {100 * float(gone.float().mean()):.2f}% gone{', nothing more fits' if whole else ''}; {time.time() - began:.0f}s")
        if tag: keep(work, f"{form}-{left.pop(0)}", d, alive, near, shares, f"; reached at x = {100 * x:.3g}%; the furthest is {100 * float(lost[gone].max()):.3g}% off; the middle curve holds {100 * float(fits[gone].median()):.1f}% of its neuron")
        elif form == "c" and whole and gone.any(): keep(work, f"cx{100 * x:g}", d, alive, near, shares, f"; the furthest is {100 * float(lost[gone].max()):.3g}% off; the middle curve holds {100 * float(fits[gone].median()):.1f}% of its neuron")
        if not left: raise Enough
    steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if form in ("c", "cp") else [0.0001 * 1.35 ** i for i in range(50)]
    try: loosen.loosen(p, stays, d["never"], d["strength"] / d["strength"].mean(), steps, level, most_gone=0.95, itself=form in ("c", "cp"), sizes=[s / n for s in want], say=say)
    except Enough: return
    say(f"{form} did not reach {[s for s in want[-len(left):]]} of {n} neurons")

def free(gguf, work, form="c"):
    """The user's rule at fixed x, each at whatever size it reaches: c from x = 20% on (cx1 .. cx10 are there), named cu<x>;
    cp, the same with the always-on part never taken, at every x, named cpx<x>."""
    p, d = load(work); began = time.time(); n = len(p.fit); stays = d["stays"].clone(); name = "cu" if form == "c" else "cpx"
    if form == "cp": stays |= torch.arange(n) % (n // (int(d["layer"].max()) + 1)) < core_width(work)
    def level(x, whole, alive, near, shares, lost, fits, tag):
        gone = ~alive; keep(work, f"{name}{100 * x:g}", d, alive, near, shares, f"; {'nothing more fits' if whole else 'stopped at the most asked for'}; the furthest is {100 * float(lost[gone].max()):.3g}% off; the middle curve holds {100 * float(fits[gone].median()):.1f}% of its neuron; {time.time() - began:.0f}s")
    steps = [float(v) for v in os.environ["XS"].split(",")] if os.environ.get("XS") else [0.2, 0.3, 0.4, 0.5] if form == "c" else [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    loosen.loosen(p, stays, d["never"], d["strength"] / d["strength"].mean(), steps, level, most_gone=0.95, itself=True, say=say)

def random(gguf, work):
    p, d = load(work); n = len(p.fit); may = torch.nonzero(~d["stays"])[:, 0]; may = may[torch.randperm(len(may), generator=torch.Generator().manual_seed(7))]
    for h, s in zip(HOLDS, sizes(work)): a = torch.ones(n, dtype=torch.bool); a[may[:s]] = False; keep(work, f"random-{h}", d, a, torch.zeros(n, 64, dtype=torch.long), torch.zeros(n, 64))

def judge(gguf, work, questions, *names):
    """Questions for `names` in that order (none: every selection there), each plain and, when trained, after training."""
    m = Mix(gguf); qs = torch.load(questions); long = torch.load(work / "p.pt")["long"]; (work / "answers").mkdir(exist_ok=True); moved = scales(m, work)[1]; layer = torch.arange(m.layers * m.inter) // m.inter
    def ask(name):
        f = work / "answers" / f"{name}.json"
        if f.exists(): return
        began = time.time(); got = {}
        with torch.no_grad():
            for kind, rows in qs.items(): got[kind] = [int(m.last(torch.tensor([ids]))[letters].argmax()) for ids, letters, _ in rows]
        f.write_text(json.dumps(got)); say(name, {k: sum(a == r[2] for a, r in zip(got[k], rows)) for k, rows in qs.items()}, f"{time.time() - began:.0f}s")
    m.thin(None); ask("whole")
    for name in names or [f"{v}-{h}" for h in HOLDS for v in ("layer", "c", "cp", "b", "random")] + sorted((f.stem for f in work.glob("c[xu]*.sel")), key=lambda f: float(f[2:])):
        if not (work / f"{name}.sel").exists(): say(name, "is not there"); continue
        s = torch.load(work / f"{name}.sel"); m.thin(s["alive"]); ask(name)
        if (work / f"{name}.ft").exists(): t = torch.load(work / f"{name}.ft"); m.thin(s["alive"], *(list(t[k].float()) for k in ("down", "gate", "up"))); ask(name + "-trained")
        if name.startswith("random") or not os.environ.get("STANDIN"): continue
        down = torch.cat(m.down); add = torch.zeros_like(down)
        for g, near, w in zip(s["gone"].split(2048), s["near"].split(2048), s["shares"].split(2048)):
            real = w * long[g][:, None] / long[near]; add.index_put_((near.flatten(),), (real[..., None] * down[g][:, None] * moved[layer[g][:, None], layer[near]]).flatten(0, 1), accumulate=True)
        m.thin(s["alive"], list((down + add).view(m.layers, m.inter, -1))); ask(name + "-standin")
        if os.environ.get("ANGLES") and (work / f"{name}.turn").exists(): t = torch.load(work / f"{name}.turn"); m.thin(s["alive"], *(list(t[k].float()) for k in ("down", "gate", "up"))); ask(name + "-angle")

if __name__ == "__main__":
    torch.set_num_threads(8); work = pathlib.Path(sys.argv[3]); work.mkdir(parents=True, exist_ok=True)
    with torch.no_grad(): globals()[sys.argv[1]](sys.argv[2], work, *sys.argv[4:])
