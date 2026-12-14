# Kokoro fp32 PyTorch golden outputs with the vocoder's noise switched off.
import sys, types, json, numpy as np, torch
mi = types.ModuleType("misaki"); mi.en = mi.espeak = None; sys.modules["misaki"] = mi
from kokoro.model import KModel
hf, ids_path, voice_path, out = sys.argv[1:5]
torch.manual_seed(0)
m = KModel(repo_id='hexgrad/Kokoro-82M', config=f'{hf}/config.json', model=f'{hf}/kokoro-v1_0.pth').eval()
voice = np.fromfile(voice_path, dtype='<f4').reshape(-1, 256)
SEED = 42
G = np.uint64(0x9E3779B97F4A7C15)
class Rng:  # mummu::models::kokoro::Rng (splitmix64), vectorized
    def __init__(self, seed): self.s = np.uint64(seed) ^ G; self.i = 0
    def bits(self, n):
        with np.errstate(over='ignore'):
            z = self.s + (np.arange(self.i + 1, self.i + n + 1, dtype=np.uint64) * G)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        self.i += n
        return z
    def uniform(self, n): return ((self.bits(n) >> np.uint64(40)).astype(np.float32) / np.float32(1 << 24)).astype(np.float32)
    def normal(self, n):
        uv = self.uniform(2 * n).reshape(n, 2)
        u = np.maximum(uv[:, 0], np.float32(1e-7)); v = uv[:, 1]
        return (np.sqrt(np.float32(-2) * np.log(u)) * np.cos(np.float32(2 * np.pi) * v)).astype(np.float32)
rng = None
torch.rand = lambda *a, **k: torch.from_numpy(rng.uniform(int(np.prod(a))).reshape(a))
torch.randn_like = lambda t, **k: torch.from_numpy(rng.normal(t.numel()).reshape(t.shape))
caps = {}
def hook(name):
    def f(mod, inp, outp): caps[name] = (outp[0] if isinstance(outp, tuple) else outp).detach().numpy().astype('<f4')
    return f
m.bert.register_forward_hook(hook('bert'))
m.predictor.text_encoder.register_forward_hook(hook('dur_enc'))
m.text_encoder.register_forward_hook(hook('t_en'))
m.decoder.generator.register_forward_hook(hook('gen'))
m.decoder.encode.register_forward_hook(hook('dec_encode'))
g = m.decoder.generator
_tr = g.stft.transform
def tr(x):
    r = _tr(x); caps['har_src'] = x.numpy().astype('<f4'); caps['mag'] = r[0].numpy().astype('<f4'); caps['ph'] = r[1].numpy().astype('<f4'); return r
g.stft.transform = tr
_inv = g.stft.inverse
def inv(a, b):
    caps['spec'] = a.numpy().astype('<f4'); caps['phase'] = b.numpy().astype('<f4'); return _inv(a, b)
g.stft.inverse = inv
for i, line in enumerate(open(ids_path)):
    w = [int(x) for x in line.split()]
    ids = torch.LongTensor([[0, *w, 0]])
    ref = torch.from_numpy(voice[min(len(w), len(voice)) - 1][None].copy())
    caps.clear()
    rng = Rng(SEED)
    with torch.no_grad():
        F0 = {}
        h = m.predictor.F0_proj.register_forward_hook(lambda mo, a, o: F0.__setitem__('f0', o.numpy()))
        audio, dur = m.forward_with_tokens(ids, ref, 1.0)
        h.remove()
    np.asarray(dur.numpy(), dtype='<i4').tofile(f'{out}/s{i}.dur.i32')
    audio.numpy().astype('<f4').tofile(f'{out}/s{i}.pcm.f32')
    F0['f0'].astype('<f4').tofile(f'{out}/s{i}.f0.f32')
    for k, v in caps.items(): v.tofile(f'{out}/s{i}.{k}.f32')
    print(i, len(w), int(dur.sum()), audio.shape[0], {k: v.shape for k, v in caps.items()})
