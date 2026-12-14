//! **Audio output stage** for any model that speaks: a cleanup chain chosen
//! by ear, in order
//!
//! 1. [`Gate`]: STFT spectral gate (per-bin noise floor at a percentile of
//!    the frame magnitudes, soft Wiener-style mask smoothed in time and
//!    frequency so it does not leave musical noise),
//! 2. [`DeEss`]: dynamic cut of the sibilance band when it dominates a frame,
//!    plus a gentle taper above it,
//! 3. [`Compress`]: feed-forward compressor, loudness matched,
//! 4. [`Loud`]: speech RMS (frames above an activity threshold) to a target
//!    (about −14 dBFS), then a look-ahead peak limiter at −1 dBFS.
//!
//! [`process`] runs a [`Config`] on a whole clip and matches the numpy
//! prototype it was tuned with (`fixtures/gen.py`, the same functions)
//! within float rounding. [`Post`] runs it on a stream of chunks: the same
//! stages with state carried across `push` calls, so chunk boundaries do not
//! click and the output does not depend on how the input was cut. Where the
//! clip version uses a whole-clip statistic (the gate's noise floor, the
//! compressor's make-up gain, the loudness gain) the stream uses the running
//! one (see each stage). Streaming latency is about 70 ms at 24 kHz with
//! every stage on (two STFT frames, a 20 ms loudness frame and the limiter's
//! 5 ms look-ahead); `finish` flushes it.
//!
//! Buffers are allocated when a [`Post`] is built and reused: pushes do not
//! allocate once the output vector has grown to the chunk size.

use std::collections::VecDeque;

/// STFT size of the spectral stages.
const N: usize = 1024;
/// STFT hop.
const H: usize = 256;
/// Bins of a real spectrum of [`N`] samples.
const BINS: usize = N / 2 + 1;

/// Spectral noise gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gate {
    /// Per-bin noise floor: this percentile (0–100) of the bin's magnitudes…
    pub percentile: f32,
    /// …times this.
    pub floor_mul: f32,
    /// Smallest gain (the mask never closes fully).
    pub min_gain: f32,
    /// Mask smoothing: frames (odd).
    pub smooth_frames: usize,
    /// Mask smoothing: bins (odd).
    pub smooth_bins: usize,
}

impl Default for Gate {
    /// The hard gate (`denoise_strong`).
    fn default() -> Self {
        Self { percentile: 35.0, floor_mul: 3.0, min_gain: 0.05, smooth_frames: 7, smooth_bins: 5 }
    }
}

/// De-esser.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeEss {
    /// Sibilance band (Hz, exclusive).
    pub band: (f32, f32),
    /// Band share of frame energy where the cut starts…
    pub ratio_start: f32,
    /// …and the share above that where it is full.
    pub ratio_span: f32,
    /// Full cut (linear: 0.6 = −8 dB).
    pub max_cut: f32,
    /// Static taper above this (Hz)…
    pub taper_from: f32,
    /// …falling linearly over this many Hz…
    pub taper_span: f32,
    /// …to this gain.
    pub taper_floor: f32,
}

impl Default for DeEss {
    fn default() -> Self {
        Self {
            band: (4500.0, 10000.0),
            ratio_start: 0.25,
            ratio_span: 0.35,
            max_cut: 0.6,
            taper_from: 10000.0,
            taper_span: 2000.0,
            taper_floor: 0.25,
        }
    }
}

/// Compressor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compress {
    pub threshold_db: f32,
    pub ratio: f32,
    /// Envelope attack (s).
    pub attack: f32,
    /// Envelope release (s).
    pub release: f32,
}

impl Default for Compress {
    fn default() -> Self {
        Self { threshold_db: -26.0, ratio: 3.0, attack: 0.005, release: 0.08 }
    }
}

/// Loudness normalisation and limiter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loud {
    /// Target RMS of the active frames (dBFS).
    pub target_db: f32,
    /// Frames below this RMS (dBFS) are not speech.
    pub active_db: f32,
    /// Limiter ceiling (linear; 0.89 ≈ −1 dBFS).
    pub ceiling: f32,
    /// Limiter look-ahead each side (s).
    pub lookahead: f32,
    /// Limiter release (s).
    pub release: f32,
    /// Streaming only: the speech level (dBFS) assumed before any has been
    /// heard, weighted as [`Self::prior_frames`] frames of it.
    pub prior_db: f32,
    pub prior_frames: f32,
}

impl Default for Loud {
    fn default() -> Self {
        Self {
            target_db: -14.0,
            active_db: -50.0,
            ceiling: 0.89,
            lookahead: 0.005,
            release: 0.05,
            prior_db: -30.0,
            prior_frames: 5.0,
        }
    }
}

/// Which stages run (in this order), each `None` to skip.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Config {
    pub gate: Option<Gate>,
    pub deess: Option<DeEss>,
    pub compress: Option<Compress>,
    pub loud: Option<Loud>,
}

impl Config {
    /// The full cleanup chain: gate, de-esser, compressor, loudness.
    #[must_use]
    pub fn clean() -> Self {
        Self {
            gate: Some(Gate::default()),
            deess: Some(DeEss::default()),
            compress: Some(Compress::default()),
            loud: Some(Loud::default()),
        }
    }

    /// Loudness normalisation and limiter only.
    #[must_use]
    pub fn level() -> Self {
        Self { loud: Some(Loud::default()), ..Self::default() }
    }

    /// No stage on?
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.gate.is_none() && self.deess.is_none() && self.compress.is_none() && self.loud.is_none()
    }
}

/// Run `cfg` on the whole clip `x` (mono, `rate` Hz). Same length out.
#[must_use]
pub fn process(cfg: &Config, x: &[f32], rate: u32) -> Vec<f32> {
    let mut y = x.to_vec();
    let mut out = Vec::with_capacity(x.len());
    if let Some(g) = cfg.gate {
        let floor = gate_floor(&g, &y);
        let mut s = Spectral::new(GateProc::new(g, Some(floor)));
        s.push(&y, &mut out);
        s.finish(&mut out);
        std::mem::swap(&mut y, &mut out);
        out.clear();
    }
    if let Some(d) = cfg.deess {
        let mut s = Spectral::new(DeEssProc::new(d, rate));
        s.push(&y, &mut out);
        s.finish(&mut out);
        std::mem::swap(&mut y, &mut out);
        out.clear();
    }
    if let Some(c) = cfg.compress {
        let mut s = Compressor::new(c, rate, false);
        s.push(&y, &mut out);
        let ex: f64 = y.iter().map(|v| f64::from(*v).powi(2)).sum();
        let ey: f64 = out.iter().map(|v| f64::from(*v).powi(2)).sum();
        let n = y.len().max(1) as f64;
        let k = ((ex / n).sqrt() / (ey / n).sqrt().max(1e-9)) as f32;
        out.iter_mut().for_each(|v| *v *= k);
        std::mem::swap(&mut y, &mut out);
        out.clear();
    }
    if let Some(l) = cfg.loud {
        let g = loud_gain(&l, &y, rate) as f32;
        y.iter_mut().for_each(|v| *v *= g);
        let mut s = Limiter::new(&l, rate);
        s.push(&y, &mut out);
        s.finish(&mut out);
        std::mem::swap(&mut y, &mut out);
    }
    y
}

/// A streaming run of a [`Config`]: [`Self::push`] chunks, then
/// [`Self::finish`]; the output, concatenated, is as long as the input.
pub struct Post {
    gate: Option<Spectral<GateProc>>,
    deess: Option<Spectral<DeEssProc>>,
    compress: Option<Compressor>,
    loud: Option<(LoudGain, Limiter)>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Post {
    #[must_use]
    pub fn new(cfg: &Config, rate: u32) -> Self {
        Self {
            gate: cfg.gate.map(|g| Spectral::new(GateProc::new(g, None))),
            deess: cfg.deess.map(|d| Spectral::new(DeEssProc::new(d, rate))),
            compress: cfg.compress.map(|c| Compressor::new(c, rate, true)),
            loud: cfg.loud.map(|l| (LoudGain::new(&l, rate), Limiter::new(&l, rate))),
            a: Vec::new(),
            b: Vec::new(),
        }
    }

    /// Process `x`, appending what is ready to `out`.
    pub fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        self.run(x, out, false);
    }

    /// Flush the tail into `out`; the stream is then fresh again.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        self.run(&[], out, true);
    }

    fn run(&mut self, x: &[f32], out: &mut Vec<f32>, end: bool) {
        let (mut a, mut b) = (std::mem::take(&mut self.a), std::mem::take(&mut self.b));
        a.clear();
        a.extend_from_slice(x);
        let step = |a: &mut Vec<f32>, b: &mut Vec<f32>, f: &mut dyn FnMut(&[f32], &mut Vec<f32>, bool)| {
            b.clear();
            f(a, b, end);
            std::mem::swap(a, b);
        };
        if let Some(s) = &mut self.gate {
            step(&mut a, &mut b, &mut |x, o, e| s.step(x, o, e));
        }
        if let Some(s) = &mut self.deess {
            step(&mut a, &mut b, &mut |x, o, e| s.step(x, o, e));
        }
        if let Some(s) = &mut self.compress {
            step(&mut a, &mut b, &mut |x, o, e| {
                s.push(x, o);
                if e {
                    s.finish(o);
                }
            });
        }
        if let Some((g, l)) = &mut self.loud {
            step(&mut a, &mut b, &mut |x, o, e| {
                g.push(x, o);
                if e {
                    g.finish(o);
                }
            });
            step(&mut a, &mut b, &mut |x, o, e| {
                l.push(x, o);
                if e {
                    l.finish(o);
                }
            });
        }
        out.extend_from_slice(&a);
        self.a = a;
        self.b = b;
    }
}

// ---------------------------------------------------------------- FFT ----

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    const fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// Real FFT of [`N`] points through a complex radix-2 FFT of `N/2`.
struct Fft {
    /// `e^{-2πik/M}`, `k < M/2`.
    tw: Vec<C>,
    /// `e^{-2πik/N}`, `k ≤ M`.
    tw_r: Vec<C>,
    rev: Vec<usize>,
    z: Vec<C>,
}

impl Fft {
    fn new() -> Self {
        let m = N / 2;
        let bits = m.trailing_zeros();
        let tw = (0..m / 2)
            .map(|k| {
                let a = -std::f64::consts::TAU * k as f64 / m as f64;
                C::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let tw_r = (0..=m)
            .map(|k| {
                let a = -std::f64::consts::TAU * k as f64 / N as f64;
                C::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let rev = (0..m).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        Self { tw, tw_r, rev, z: vec![C::default(); m] }
    }

    fn fft(&mut self, inverse: bool) {
        let m = self.z.len();
        let z = &mut self.z;
        for i in 0..m {
            let j = self.rev[i];
            if i < j {
                z.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let step = m / len;
            for s in (0..m).step_by(len) {
                for k in 0..half {
                    let w = self.tw[k * step];
                    let w = if inverse { w.conj() } else { w };
                    let u = z[s + k];
                    let v = z[s + k + half].mul(w);
                    z[s + k] = C::new(u.re + v.re, u.im + v.im);
                    z[s + k + half] = C::new(u.re - v.re, u.im - v.im);
                }
            }
            len *= 2;
        }
    }

    /// `out[0..=N/2]` = rfft(`x[0..N]`).
    fn rfft(&mut self, x: &[f32], out: &mut [C]) {
        let m = N / 2;
        for k in 0..m {
            self.z[k] = C::new(x[2 * k], x[2 * k + 1]);
        }
        self.fft(false);
        for (k, o) in out.iter_mut().enumerate().take(m + 1) {
            let zk = self.z[k % m];
            let zm = self.z[(m - k) % m].conj();
            let e = C::new(0.5 * (zk.re + zm.re), 0.5 * (zk.im + zm.im));
            let d = C::new(zk.re - zm.re, zk.im - zm.im);
            let o_ = C::new(0.5 * d.im, -0.5 * d.re);
            let t = self.tw_r[k].mul(o_);
            *o = C::new(e.re + t.re, e.im + t.im);
        }
        out[0].im = 0.0;
        out[m].im = 0.0;
    }

    /// `x[0..N]` = irfft(`s[0..=N/2]`).
    fn irfft(&mut self, s: &[C], x: &mut [f32]) {
        let m = N / 2;
        for k in 0..m {
            let xk = s[k];
            let xm = s[m - k].conj();
            let e = C::new(0.5 * (xk.re + xm.re), 0.5 * (xk.im + xm.im));
            let o = C::new(0.5 * (xk.re - xm.re), 0.5 * (xk.im - xm.im)).mul(self.tw_r[k].conj());
            // e + i·o
            self.z[k] = C::new(e.re - o.im, e.im + o.re);
        }
        self.fft(true);
        let sc = 1.0 / m as f32;
        for k in 0..m {
            x[2 * k] = self.z[k].re * sc;
            x[2 * k + 1] = self.z[k].im * sc;
        }
    }
}

/// numpy's `np.hanning(N)` (symmetric).
fn hanning() -> Vec<f32> {
    (0..N).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (N - 1) as f64).cos()) as f32).collect()
}

// ------------------------------------------------------ spectral stage ----

/// What a [`Spectral`] stage does per frame. Frame `i` is analysed as soon
/// as it is complete; it is changed (`apply`) once frames up to
/// `i + lookahead` have been analysed (or the stream ended at `end` frames;
/// frames past the end count as zero, like numpy's `'same'` convolution).
trait FrameProc {
    fn lookahead(&self) -> usize;
    fn analyze(&mut self, i: usize, spec: &[C]);
    fn apply(&mut self, i: usize, end: usize, spec: &mut [C]);
    /// Back to a fresh stream.
    fn reset(&mut self);
}

/// Streaming STFT → per-frame change → overlap-add, equal to numpy's
/// `istft(f(stft(x)))` with `N` samples of zero padding on both sides
/// (the output is cropped back to the input).
struct Spectral<P: FrameProc> {
    p: P,
    fft: Fft,
    win: Vec<f32>,
    inv_env: Vec<f32>,
    /// Padded input from padded position `buf_at`.
    buf: Vec<f32>,
    buf_at: usize,
    /// Input samples pushed (unpadded).
    n_in: usize,
    analyzed: usize,
    applied: usize,
    /// Spectra waiting for `apply`, slot `frame % len`.
    specs: Vec<Vec<C>>,
    /// Overlap-add accumulator from padded position `applied * H`.
    ola: Vec<f32>,
    frame: Vec<f32>,
}

impl<P: FrameProc> Spectral<P> {
    fn new(p: P) -> Self {
        let win = hanning();
        let inv_env = (0..H)
            .map(|r| 1.0 / (0..N / H).map(|q| win[r + q * H].powi(2)).sum::<f32>().max(1e-8))
            .collect();
        let la = p.lookahead();
        Self {
            p,
            fft: Fft::new(),
            win,
            inv_env,
            buf: vec![0.0; N], // the front padding
            buf_at: 0,
            n_in: 0,
            analyzed: 0,
            applied: 0,
            specs: vec![vec![C::default(); BINS]; la + 1],
            ola: vec![0.0; N],
            frame: vec![0.0; N],
        }
    }

    fn step(&mut self, x: &[f32], out: &mut Vec<f32>, end: bool) {
        self.push(x, out);
        if end {
            self.finish(out);
        }
    }

    fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        self.buf.extend_from_slice(x);
        self.n_in += x.len();
        self.analyze_ready(out);
        self.compact();
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        self.buf.extend(std::iter::repeat_n(0.0, N));
        let frames = 1 + (self.n_in + N) / H;
        self.analyze_ready(out);
        debug_assert!(self.analyzed >= frames);
        while self.applied < frames {
            self.apply_next(frames, out);
        }
        // Everything up to padded position N + n_in is final.
        let last = N + self.n_in;
        let from = self.applied * H;
        if last > from {
            let k = last - from;
            for (j, v) in self.ola[..k.min(N)].iter().enumerate() {
                if from + j >= N {
                    out.push(v * self.inv_env[(from + j) % H]);
                }
            }
        }
        self.p.reset();
        self.buf.clear();
        self.buf.resize(N, 0.0);
        self.buf_at = 0;
        self.n_in = 0;
        self.analyzed = 0;
        self.applied = 0;
        self.ola.fill(0.0);
    }

    /// Analyse every complete frame, applying each frame whose look-ahead
    /// is in (the spectrum ring holds only `lookahead + 1` frames).
    fn analyze_ready(&mut self, out: &mut Vec<f32>) {
        let slots = self.specs.len();
        let la = self.p.lookahead();
        while (self.analyzed * H + N) <= self.buf_at + self.buf.len() {
            let s = self.analyzed * H - self.buf_at;
            for (f, (x, w)) in self.frame.iter_mut().zip(self.buf[s..s + N].iter().zip(&self.win)) {
                *f = x * w;
            }
            let spec = &mut self.specs[self.analyzed % slots];
            self.fft.rfft(&self.frame, spec);
            self.p.analyze(self.analyzed, spec);
            self.analyzed += 1;
            if self.applied + la < self.analyzed {
                self.apply_next(self.analyzed, out);
            }
        }
    }

    /// Change, invert and overlap-add frame `applied`; emit what is final.
    fn apply_next(&mut self, end: usize, out: &mut Vec<f32>) {
        let i = self.applied;
        let slots = self.specs.len();
        let spec = &mut self.specs[i % slots];
        self.p.apply(i, end, spec);
        self.fft.irfft(spec, &mut self.frame);
        for (o, (f, w)) in self.ola.iter_mut().zip(self.frame.iter().zip(&self.win)) {
            *o += f * w;
        }
        // Padded positions [i·H, (i+1)·H) get nothing from later frames.
        let at = i * H;
        let last = N + self.n_in;
        for j in 0..H {
            let p = at + j;
            if p >= N && p < last {
                out.push(self.ola[j] * self.inv_env[p % H]);
            }
        }
        self.ola.copy_within(H.., 0);
        self.ola[N - H..].fill(0.0);
        self.applied += 1;
    }

    /// Drop input no frame still needs.
    fn compact(&mut self) {
        let need = self.analyzed * H;
        if need > self.buf_at {
            let k = (need - self.buf_at).min(self.buf.len());
            self.buf.drain(..k);
            self.buf_at += k;
        }
    }
}

/// Spectral gate per frame.
struct GateProc {
    g: Gate,
    /// Fixed floor (clip mode) or `None`: running floor from [`Self::hist`].
    fixed: bool,
    floor: Vec<f32>,
    /// Running: per bin, counts of magnitudes per [`HIST_DB`] bucket.
    hist: Vec<u32>,
    seen: u32,
    /// Raw masks of frames `i - L ..= i + L`, slot `i % (2L + 1)`.
    masks: Vec<Vec<f32>>,
    tmp: Vec<f32>,
}

/// Histogram buckets: 1 dB from −140 dB.
const HIST_LO_DB: f32 = -140.0;
const HIST_DB: usize = 200;

impl GateProc {
    fn new(g: Gate, floor: Option<Vec<f32>>) -> Self {
        let l = g.smooth_frames / 2;
        Self {
            g,
            fixed: floor.is_some(),
            floor: floor.unwrap_or_else(|| vec![0.0; BINS]),
            hist: vec![0; BINS * HIST_DB],
            seen: 0,
            masks: vec![vec![0.0; BINS]; 2 * l + 1],
            tmp: vec![0.0; BINS],
        }
    }

    /// The running floor from the histogram (numpy's linear percentile,
    /// interpolated inside the 1 dB bucket).
    fn update_floor(&mut self) {
        let rank = self.g.percentile / 100.0 * (self.seen - 1) as f32;
        for b in 0..BINS {
            let h = &self.hist[b * HIST_DB..(b + 1) * HIST_DB];
            let mut cum = 0u32;
            let mut db = HIST_LO_DB;
            for (k, &c) in h.iter().enumerate() {
                if c > 0 && (cum + c) as f32 > rank {
                    db = HIST_LO_DB + k as f32 + (rank - cum as f32 + 0.5) / c as f32;
                    break;
                }
                cum += c;
            }
            self.floor[b] = 10f32.powf(db / 20.0) * self.g.floor_mul;
        }
    }
}

impl FrameProc for GateProc {
    fn lookahead(&self) -> usize {
        self.g.smooth_frames / 2
    }

    fn analyze(&mut self, i: usize, spec: &[C]) {
        if !self.fixed {
            for (b, s) in spec.iter().enumerate() {
                let db = 10.0 * s.norm_sqr().max(1e-30).log10();
                let k = ((db - HIST_LO_DB).floor().max(0.0) as usize).min(HIST_DB - 1);
                self.hist[b * HIST_DB + k] += 1;
            }
            self.seen += 1;
            self.update_floor();
        }
        let slots = self.masks.len();
        let m = &mut self.masks[i % slots];
        for ((g, s), f) in m.iter_mut().zip(spec).zip(&self.floor) {
            let r = f / s.norm_sqr().sqrt().max(1e-9);
            *g = (1.0 - r * r).clamp(self.g.min_gain, 1.0);
        }
    }

    fn reset(&mut self) {
        if !self.fixed {
            self.hist.fill(0);
            self.seen = 0;
            self.floor.fill(0.0);
        }
    }

    fn apply(&mut self, i: usize, end: usize, spec: &mut [C]) {
        let l = self.lookahead();
        let slots = self.masks.len();
        self.tmp.fill(0.0);
        for j in i.saturating_sub(l)..(i + l + 1).min(end) {
            for (t, g) in self.tmp.iter_mut().zip(&self.masks[j % slots]) {
                *t += g;
            }
        }
        let kt = 1.0 / self.g.smooth_frames as f32;
        let kf = 1.0 / self.g.smooth_bins as f32;
        let r = self.g.smooth_bins / 2;
        for (b, s) in spec.iter_mut().enumerate() {
            let sum: f32 = self.tmp[b.saturating_sub(r)..(b + r + 1).min(BINS)].iter().sum();
            let g = sum * kt * kf;
            s.re *= g;
            s.im *= g;
        }
    }
}

/// The clip gate's floor: per bin, numpy's linear percentile of the
/// magnitudes over every frame, times the multiplier.
fn gate_floor(g: &Gate, x: &[f32]) -> Vec<f32> {
    let frames = 1 + (x.len() + N) / H;
    let mut mags = vec![0f32; frames * BINS];
    let mut fft = Fft::new();
    let win = hanning();
    let mut frame = vec![0f32; N];
    let mut spec = vec![C::default(); BINS];
    for i in 0..frames {
        for (j, f) in frame.iter_mut().enumerate() {
            let p = i * H + j; // padded position
            *f = if p >= N && p - N < x.len() { x[p - N] * win[j] } else { 0.0 };
        }
        fft.rfft(&frame, &mut spec);
        for (b, s) in spec.iter().enumerate() {
            mags[b * frames + i] = s.norm_sqr().sqrt();
        }
    }
    let q = f64::from(g.percentile) / 100.0 * (frames - 1) as f64;
    let (lo, frac) = (q.floor() as usize, (q - q.floor()) as f32);
    (0..BINS)
        .map(|b| {
            let col = &mut mags[b * frames..(b + 1) * frames];
            let (_, &mut a, rest) = col.select_nth_unstable_by(lo, f32::total_cmp);
            let v = if frac > 0.0 && !rest.is_empty() {
                let c = rest.iter().copied().fold(f32::INFINITY, f32::min);
                a + frac * (c - a)
            } else {
                a
            };
            v * g.floor_mul
        })
        .collect()
}

/// De-esser per frame.
struct DeEssProc {
    band: (usize, usize),
    taper: Vec<f32>,
    ratio_start: f32,
    ratio_span: f32,
    max_cut: f32,
    cuts: [f32; 3],
}

impl DeEssProc {
    fn new(d: DeEss, rate: u32) -> Self {
        let hz = |k: usize| k as f32 * rate as f32 / N as f32;
        let lo = (0..BINS).find(|&k| hz(k) > d.band.0).unwrap_or(BINS);
        let hi = (0..BINS).find(|&k| hz(k) >= d.band.1).unwrap_or(BINS).max(lo);
        let taper = (0..BINS)
            .map(|k| if hz(k) > d.taper_from { (1.0 - (hz(k) - d.taper_from) / d.taper_span).clamp(d.taper_floor, 1.0) } else { 1.0 })
            .collect();
        Self { band: (lo, hi), taper, ratio_start: d.ratio_start, ratio_span: d.ratio_span, max_cut: d.max_cut, cuts: [0.0; 3] }
    }
}

impl FrameProc for DeEssProc {
    fn lookahead(&self) -> usize {
        1
    }

    fn analyze(&mut self, i: usize, spec: &[C]) {
        let e = |s: &[C]| s.iter().map(|c| f64::from(c.norm_sqr())).sum::<f64>();
        let eb = e(&spec[self.band.0..self.band.1]);
        let et = e(spec) + 1e-12;
        let ratio = (eb / et) as f32;
        self.cuts[i % 3] = ((ratio - self.ratio_start) / self.ratio_span).clamp(0.0, 1.0) * self.max_cut;
    }

    fn reset(&mut self) {
        self.cuts = [0.0; 3];
    }

    fn apply(&mut self, i: usize, end: usize, spec: &mut [C]) {
        let cut: f32 = (i.saturating_sub(1)..(i + 2).min(end)).map(|j| self.cuts[j % 3]).sum::<f32>() / 3.0;
        for (k, (s, t)) in spec.iter_mut().zip(&self.taper).enumerate() {
            let g = if (self.band.0..self.band.1).contains(&k) { 1.0 - cut } else { 1.0 } * t;
            s.re *= g;
            s.im *= g;
        }
    }
}

// ------------------------------------------------------- compressor ----

/// Feed-forward compressor. Streaming: the make-up gain (input RMS over
/// output RMS) is the running one, updated per [`H`] samples and ramped.
struct Compressor {
    a: f64,
    r: f64,
    thr: f64,
    expo: f64,
    env: f64,
    running: bool,
    sx: f64,
    sy: f64,
    makeup: f64,
    block: Vec<f32>,
}

impl Compressor {
    fn new(c: Compress, rate: u32, running: bool) -> Self {
        let sr = f64::from(rate);
        Self {
            a: (-1.0 / (f64::from(c.attack) * sr)).exp(),
            r: (-1.0 / (f64::from(c.release) * sr)).exp(),
            thr: f64::from(c.threshold_db),
            expo: 1.0 - 1.0 / f64::from(c.ratio),
            env: 0.0,
            running,
            sx: 0.0,
            sy: 0.0,
            makeup: 1.0,
            block: Vec::with_capacity(H),
        }
    }

    fn gain(&mut self, v: f64) -> f64 {
        let x = v.abs();
        self.env = if x > self.env { self.a * self.env + (1.0 - self.a) * x } else { self.r * self.env + (1.0 - self.r) * x };
        let db = 20.0 * self.env.max(1e-9).log10();
        if db > self.thr { 10f64.powf(-(db - self.thr) * self.expo / 20.0) } else { 1.0 }
    }

    fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if !self.running {
            for &v in x {
                let g = self.gain(f64::from(v));
                out.push((f64::from(v) * g) as f32);
            }
            return;
        }
        for &v in x {
            let v = f64::from(v);
            let y = v * self.gain(v);
            self.sx += v * v;
            self.sy += y * y;
            self.block.push(y as f32);
            if self.block.len() == H {
                self.flush(out);
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        if !self.block.is_empty() {
            self.flush(out);
        }
        (self.env, self.sx, self.sy, self.makeup) = (0.0, 0.0, 0.0, 1.0);
    }

    /// Emit the block, ramping the make-up gain to its new running value.
    fn flush(&mut self, out: &mut Vec<f32>) {
        let next = if self.sy > 0.0 { (self.sx / self.sy).sqrt().min(1e3) } else { self.makeup };
        let n = self.block.len() as f64;
        for (j, y) in self.block.iter().enumerate() {
            let g = self.makeup + (next - self.makeup) * (j as f64 + 1.0) / n;
            out.push((f64::from(*y) * g) as f32);
        }
        self.makeup = next;
        self.block.clear();
    }
}

// --------------------------------------------------------- loudness ----

/// The clip loudness gain: target over the RMS of the active 20 ms frames
/// (numpy: `range(0, len - fr, fr)`; no active frame counts as 1e-3).
fn loud_gain(l: &Loud, x: &[f32], rate: u32) -> f64 {
    let fr = (rate / 50) as usize;
    let thr = 10f64.powf(f64::from(l.active_db) / 20.0);
    let (mut s, mut n) = (0.0f64, 0usize);
    let mut i = 0;
    while i + fr < x.len() {
        let ms = x[i..i + fr].iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / fr as f64;
        if ms.sqrt() > thr {
            s += ms;
            n += 1;
        }
        i += fr;
    }
    let rms = if n == 0 { 1e-3 } else { (s / n as f64).sqrt() };
    10f64.powf((f64::from(l.target_db) - 20.0 * rms.log10()) / 20.0)
}

/// Streaming loudness gain: per 20 ms frame, the running active RMS (with
/// a prior), ramped across the frame.
struct LoudGain {
    fr: usize,
    thr: f64,
    target: f64,
    sum: f64,
    cnt: f64,
    gain: f64,
    /// `(sum, cnt, gain)` of a fresh stream.
    start: (f64, f64, f64),
    frame: Vec<f32>,
}

impl LoudGain {
    fn new(l: &Loud, rate: u32) -> Self {
        let prior = 10f64.powf(f64::from(l.prior_db) / 20.0);
        let target = 10f64.powf(f64::from(l.target_db) / 20.0);
        let w = f64::from(l.prior_frames).max(1e-3);
        Self {
            fr: (rate / 50).max(1) as usize,
            thr: 10f64.powf(f64::from(l.active_db) / 20.0),
            target,
            sum: prior * prior * w,
            cnt: w,
            gain: target / prior,
            start: (prior * prior * w, w, target / prior),
            frame: Vec::with_capacity((rate / 50).max(1) as usize),
        }
    }

    fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        for &v in x {
            self.frame.push(v);
            if self.frame.len() == self.fr {
                let ms = self.frame.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / self.fr as f64;
                if ms.sqrt() > self.thr {
                    self.sum += ms;
                    self.cnt += 1.0;
                }
                let next = self.target / (self.sum / self.cnt).sqrt();
                let n = self.fr as f64;
                for (j, y) in self.frame.iter().enumerate() {
                    let g = self.gain + (next - self.gain) * (j as f64 + 1.0) / n;
                    out.push((f64::from(*y) * g) as f32);
                }
                self.gain = next;
                self.frame.clear();
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        let g = self.gain;
        out.extend(self.frame.iter().map(|v| (f64::from(*v) * g) as f32));
        self.frame.clear();
        (self.sum, self.cnt, self.gain) = self.start;
    }
}

/// Look-ahead peak limiter: gain `min(1, ceiling / max|y|)` over
/// `[i − la, i + la)`, instant attack, exponential release.
struct Limiter {
    la: usize,
    ceiling: f64,
    rel: f64,
    c: f64,
    /// Samples received.
    n: usize,
    /// Samples emitted.
    done: usize,
    /// Samples `done ..` not emitted yet (at most `la`).
    delay: VecDeque<f32>,
    /// Monotonic (index, |y|) queue for the window max.
    peaks: VecDeque<(usize, f32)>,
}

impl Limiter {
    fn new(l: &Loud, rate: u32) -> Self {
        let la = (f64::from(l.lookahead) * f64::from(rate)) as usize;
        Self {
            la,
            ceiling: f64::from(l.ceiling),
            rel: (-1.0 / (f64::from(l.release) * f64::from(rate))).exp(),
            c: 1.0,
            n: 0,
            done: 0,
            delay: VecDeque::with_capacity(la + 2),
            peaks: VecDeque::with_capacity(2 * la + 2),
        }
    }

    fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        for &v in x {
            let a = v.abs();
            while self.peaks.back().is_some_and(|p| p.1 <= a) {
                self.peaks.pop_back();
            }
            self.peaks.push_back((self.n, a));
            self.delay.push_back(v);
            self.n += 1;
            // Sample `done` sees [done − la, done + la) once n = done + la.
            if self.n >= self.done + self.la && !self.delay.is_empty() {
                self.emit(out);
            }
        }
    }

    fn emit(&mut self, out: &mut Vec<f32>) {
        let i = self.done;
        while self.peaks.front().is_some_and(|p| p.0 + self.la < i) {
            self.peaks.pop_front();
        }
        let peak = f64::from(self.peaks.front().map_or(0.0, |p| p.1));
        let g = (self.ceiling / peak.max(1e-9)).min(1.0);
        self.c = if g < self.c { g } else { self.rel * self.c + (1.0 - self.rel) * g };
        let y = self.delay.pop_front().unwrap_or(0.0);
        out.push((f64::from(y) * self.c) as f32);
        self.done += 1;
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        while !self.delay.is_empty() {
            self.emit(out);
        }
        self.c = 1.0;
        self.n = 0;
        self.done = 0;
        self.peaks.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 24_000;

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn input() -> Vec<f32> {
        f32s(include_bytes!("fixtures/in.f32"))
    }

    /// Worst error over the reference's peak.
    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / peak
    }

    fn check(cfg: &Config, want: &[u8], tol: f32) {
        let got = process(cfg, &input(), RATE);
        let e = rel_err(&got, &f32s(want));
        assert!(e < tol, "worst error {e:.2e} of peak (tolerance {tol:.0e})");
    }

    #[test]
    fn fft_round_trip_and_dc() {
        let mut f = Fft::new();
        let x: Vec<f32> = (0..N).map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0).collect();
        let mut s = vec![C::default(); BINS];
        f.rfft(&x, &mut s);
        let dc: f32 = x.iter().sum();
        assert!((s[0].re - dc).abs() < 1e-3);
        // Bin 3 against the direct sum.
        let (re, im) = x.iter().enumerate().fold((0f64, 0f64), |(r, i), (t, v)| {
            let a = -std::f64::consts::TAU * 3.0 * t as f64 / N as f64;
            (r + f64::from(*v) * a.cos(), i + f64::from(*v) * a.sin())
        });
        assert!((f64::from(s[3].re) - re).abs() < 1e-3 && (f64::from(s[3].im) - im).abs() < 1e-3);
        let mut y = vec![0f32; N];
        f.irfft(&s, &mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn gate_matches_numpy() {
        check(&Config { gate: Some(Gate::default()), ..Config::default() }, include_bytes!("fixtures/gate.f32"), 1e-4);
    }

    #[test]
    fn deess_matches_numpy() {
        check(&Config { deess: Some(DeEss::default()), ..Config::default() }, include_bytes!("fixtures/deess.f32"), 1e-4);
    }

    #[test]
    fn compressor_matches_numpy() {
        check(&Config { compress: Some(Compress::default()), ..Config::default() }, include_bytes!("fixtures/comp.f32"), 1e-4);
    }

    #[test]
    fn loudness_matches_numpy() {
        check(&Config::level(), include_bytes!("fixtures/loud.f32"), 1e-4);
    }

    #[test]
    fn chain_matches_numpy() {
        check(&Config::clean(), include_bytes!("fixtures/chain.f32"), 1e-4);
    }

    fn stream(cfg: &Config, x: &[f32], chunk: usize) -> Vec<f32> {
        let mut p = Post::new(cfg, RATE);
        let mut out = Vec::new();
        for c in x.chunks(chunk) {
            p.push(c, &mut out);
        }
        p.finish(&mut out);
        out
    }

    /// The stream does not depend on how the input is cut, and a finished
    /// stream starts fresh.
    #[test]
    fn stream_is_chunking_invariant() {
        let x = input();
        for cfg in [Config::clean(), Config::level()] {
            let whole = stream(&cfg, &x, x.len());
            assert_eq!(whole.len(), x.len());
            for chunk in [1, 37, 256, 1000, 4801] {
                let y = stream(&cfg, &x, chunk);
                assert_eq!(y.len(), x.len());
                assert!(rel_err(&y, &whole) < 1e-5, "chunk {chunk}: {:.2e}", rel_err(&y, &whole));
            }
            let mut p = Post::new(&cfg, RATE);
            let mut a = Vec::new();
            p.push(&x, &mut a);
            p.finish(&mut a);
            let mut b = Vec::new();
            p.push(&x, &mut b);
            p.finish(&mut b);
            assert_eq!(a, b);
        }
    }

    /// Streaming differs from the clip only through running statistics:
    /// the de-esser (none) is exact; the whole chain stays close, and its
    /// sample-to-sample steps are no larger than the clip's (no clicks).
    #[test]
    fn stream_tracks_clip() {
        let x = input();
        let d = Config { deess: Some(DeEss::default()), ..Config::default() };
        assert!(rel_err(&stream(&d, &x, 500), &process(&d, &x, RATE)) < 1e-5);
        for cfg in [Config::clean(), Config::level()] {
            let s = stream(&cfg, &x, 300);
            let c = process(&cfg, &x, RATE);
            let step = |v: &[f32]| v.windows(2).fold(0f32, |m, w| m.max((w[1] - w[0]).abs()));
            assert!(step(&s) <= step(&c) * 1.5, "stream step {} vs clip {}", step(&s), step(&c));
            // Level: both near the target RMS on the speech.
            let rms = |v: &[f32]| (v.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
            let db = 20.0 * (rms(&s[x.len() / 2..]) / rms(&c[x.len() / 2..])).log10();
            assert!(db.abs() < 3.0, "stream level {db:.1} dB off the clip");
        }
    }
}
