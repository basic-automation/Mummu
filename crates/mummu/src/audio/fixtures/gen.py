"""Reference outputs for `post.rs`'s tests, from the numpy prototype the
chain was tuned with by ear (functions copied verbatim from it).

    python3 gen.py SPEECH.wav START_S DUR_S

writes `in.f32` (the excerpt) and, as little-endian f32, each stage alone
on it (`gate`, `deess`, `comp`, `loud`) and the whole chain (`chain`).
"""
import sys, wave, numpy as np
N, H = 1024, 256
win = np.hanning(N).astype(np.float64)

def stft(x):
    pad = np.pad(x, (N, N)); f = 1 + (len(pad) - N) // H
    return np.stack([np.fft.rfft(pad[i*H:i*H+N] * win) for i in range(f)]), len(x)

def istft(S, n):
    f = S.shape[0]; out = np.zeros((f - 1) * H + N); env = np.zeros_like(out)
    for i in range(f):
        out[i*H:i*H+N] += np.fft.irfft(S[i], N) * win; env[i*H:i*H+N] += win ** 2
    out /= np.maximum(env, 1e-8); return out[N:N+n]

def smooth(a, k, axis):
    k = np.ones(k) / k
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'same'), axis, a)

def denoise_strong(x, sr):
    S, n = stft(x); m = np.abs(S)
    floor = np.percentile(m, 35, axis=0, keepdims=True) * 3.0
    g = np.clip(1 - (floor / np.maximum(m, 1e-9)) ** 2, 0.05, 1)
    g = smooth(smooth(g, 7, 0), 5, 1)
    return istft(S * g, n)

def deess(x, sr):
    S, n = stft(x); fr = np.fft.rfftfreq(N, 1 / sr); band = (fr > 4500) & (fr < 10000)
    e_b = (np.abs(S[:, band]) ** 2).sum(1); e_t = (np.abs(S) ** 2).sum(1) + 1e-12
    ratio = e_b / e_t; cut = np.clip((ratio - 0.25) / 0.35, 0, 1) * 0.6
    cut = np.convolve(cut, np.ones(3) / 3, 'same')
    S[:, band] *= (1 - cut)[:, None]
    hf = fr > 10000; S[:, hf] *= np.clip(1 - (fr[hf] - 10000) / 2000, 0.25, 1)
    return istft(S, n)

def compress(x, sr, thr_db=-26, ratio=3.0, att=0.005, rel=0.08):
    a, r = np.exp(-1 / (att * sr)), np.exp(-1 / (rel * sr)); env = 0.0; g = np.ones_like(x)
    lvl = np.abs(x)
    for i, v in enumerate(lvl):
        env = a * env + (1 - a) * v if v > env else r * env + (1 - r) * v
        db = 20 * np.log10(max(env, 1e-9))
        g[i] = 10 ** (-(db - thr_db) * (1 - 1 / ratio) / 20) if db > thr_db else 1.0
    y = x * g
    return y * (np.sqrt((x ** 2).mean()) / max(np.sqrt((y ** 2).mean()), 1e-9))

def loud(x, sr, target_db=-14.0, ceil=0.89):
    fr = sr // 50; rms = [np.sqrt((x[i:i+fr] ** 2).mean()) for i in range(0, len(x) - fr, fr)]
    act = [r for r in rms if r > 10 ** (-50 / 20)] or [1e-3]
    y = x * 10 ** ((target_db - 20 * np.log10(np.sqrt(np.mean(np.square(act))))) / 20)
    la = int(0.005 * sr); peak = np.array([np.abs(y[max(0, i - la):i + la]).max() for i in range(len(y))])
    g = np.minimum(1, ceil / np.maximum(peak, 1e-9))
    rel = np.exp(-1 / (0.05 * sr)); gs = np.empty_like(g); c = 1.0
    for i, v in enumerate(g):
        c = v if v < c else rel * c + (1 - rel) * v; gs[i] = c
    return y * gs

w = wave.open(sys.argv[1]); sr = w.getframerate()
x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float64) / 32768
a = int(float(sys.argv[2]) * sr); x = x[a:a + int(float(sys.argv[3]) * sr)]
save = lambda name, v: np.asarray(v, '<f4').tofile(name + '.f32')
save('in', x)
for name, f in [('gate', denoise_strong), ('deess', deess), ('comp', compress), ('loud', loud)]:
    save(name, f(x, sr))
y = x
for f in [denoise_strong, deess, compress, loud]:
    y = f(y, sr)
save('chain', y)
print(sr, len(x))
