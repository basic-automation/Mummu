"""diag.py <gguf> <work> : agreement with the unpruned converted model on held-out text, for no removal and for a few selections."""
import sys, pathlib, torch, torch.nn.functional as F
import moe, ft
from moe import Mix, say
torch.set_num_threads(8); m = Mix(sys.argv[1]); work = pathlib.Path(sys.argv[2]); text, qa = ft.passages(moe.HERE / "broad.gemma.npy", 21, 4), ft.passages(moe.HERE / "qa.gemma.npy", 22, 4)
ids = torch.cat((text[1][:3], qa[1][:3]))
with torch.no_grad():
    m.thin(None); ref = m(ids).float().log_softmax(-1)
    def cmp(tag):
        got = m(ids).float().log_softmax(-1); kl = (ref.exp() * (ref - got)).sum(-1)[:, 1:].mean(); same = (ref.argmax(-1) == got.argmax(-1))[:, 1:].float().mean()
        say(f"{tag}: KL {float(kl):.4f}, same top token {100 * float(same):.1f}%")
    m.thin(torch.ones(m.layers, m.inter, dtype=torch.bool)); cmp("all neurons through the thinned path")
    for name in ("layer-g20", "c-g20", "random-g20"):
        s = torch.load(work / f"{name}.sel"); m.thin(s["alive"]); cmp(name + " plain")
        if name != "random-g20": a, down = ft.start(m, work, name); m.thin(a, down); cmp(name + " heights")
    for l in (0, 9, 17):
        a = torch.ones(m.layers, m.inter, dtype=torch.bool); s = torch.load(work / "layer-g20.sel"); a[l] = s["alive"][l]; m.thin(a); cmp(f"layer-g20 only in layer {l}")
